from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal

import anndata as ad
import dask
import numpy as np
import pandas as pd
import zarr
from anndata.experimental import read_elem_lazy
from dask.array import Array as DaskArray
from dask.utils import parse_bytes
from zarr.buffer import gpu
from zarr.registry import get_ndbuffer_class

from ._check import _CUPY_SPARSE_DTYPES, _describe_X, _open_X, _read_lazy_problem
from ._config import _SKIP, _ZARR_CONFIG_LOCK, PIPELINE_PATH

if TYPE_CHECKING:
    from zarr.storage import StoreLike

# Chunk sizes (in observations) measured best for reading an 11.4M-cell atlas on 2 GPUs:
# GPU reads favour few large chunks (fixed costs per chunk), as long as every GPU gets enough of them;
# CPU reads favour smaller ones.
_GPU_CHUNKS_PER_GPU = 55
_GPU_CHUNK_RANGE = (20_000, 200_000)
_CPU_CHUNK = 20_000


def read_lazy(path: StoreLike, *, chunks: int | Literal["auto"] = "auto") -> ad.AnnData:
    """Lazily read an AnnData zarr store for out-of-core analysis on the GPU.

    Reads the full object with :func:`anndata.experimental.read_lazy`, loads `obs` and `var`
    as pandas DataFrames, and presents `X` as a Dask array of GPU (CuPy) chunks.
    Other matrices, including `layers`, `raw.X`, `obsm`, and `obsp`, retain AnnData's lazy
    representation. When worker GPU reads are enabled, computing those lazy Zarr matrices on the
    cluster also decodes them on the GPU, so sparse layers and `raw.X` require CuPy-supported
    dtypes (or `start_cluster(gpu_reads=False)` to decode on the CPU).

    By default, chunks are decompressed on the CPU and copied to the GPU.
    With `zarr_kvikio.enable()` (or in a cluster from :func:`rapids_singlecell.dask.start_cluster`),
    eligible local chunks use KvikIO and nvCOMP. Other stores use zarr's standard GPU-buffer pipeline.

    Parameters
    ----------
    path
        The AnnData zarr store. Its `X` must be a CuPy-supported numeric or boolean dense
        array, or a CSR matrix with bool, float32, float64, complex64 or complex128 values.
    chunks
        Observations per chunk. Use a positive integer or `-1` for one block containing all rows.
        `"auto"` picks a size that worked best in benchmarks:
        ~55 chunks per GPU (Dask worker, else visible GPU; 20,000 to 200,000 observations) for GPU reads,
        20,000 observations otherwise. Dense chunks are also limited by Dask's `array.chunk-size`
        (at least one complete row). Automatic CSR chunks avoid a one-row tail when possible.
        Explicit sizes are used as requested. With AnnData 0.13.4 and GPU decoding, choose a size
        that gives every CSR chunk at least two observations, or use CPU decoding for a single observation.

    Returns
    -------
    An :class:`~anndata.AnnData` with in-memory `obs` and `var` and a lazy GPU-backed `X`.
    """
    from rapids_singlecell.get import X_to_GPU

    if isinstance(chunks, int | np.integer) and not isinstance(chunks, bool) and (chunks > 0 or chunks == -1):
        chunks = int(chunks)
    elif not isinstance(chunks, str) or chunks != "auto":
        msg = '`chunks` must be "auto", a positive integer, or -1 for all rows.'
        raise ValueError(msg)

    with _ZARR_CONFIG_LOCK:
        g = zarr.open_group(path, mode="r")
        x = _open_X(g)
        if (problem := _read_lazy_problem(x)) is not None:
            raise ValueError(problem)

        with zarr.config.set({"buffer": "zarr.buffer.cpu.Buffer", "ndbuffer": "zarr.buffer.cpu.NDBuffer"}):
            adata = ad.experimental.read_lazy(g)
            obs, var = ad.io.read_elem(g["obs"]), ad.io.read_elem(g["var"])
            assert isinstance(obs, pd.DataFrame) and isinstance(var, pd.DataFrame)
            adata.obs, adata.var = obs, var

        _warn_unsupported_sparse_slots(g)

        if chunks == "auto":
            n_gpus = None
            if zarr.config.get("codec_pipeline.path") == PIPELINE_PATH:
                client = _client()
                gpu_buffers = (
                    _worker_gpu_reads(client) if client is not None else issubclass(get_ndbuffer_class(), gpu.NDBuffer)
                )
                if gpu_buffers and _describe_X(x)["local_fast_path"]:
                    n_gpus = _n_gpus(client)
            rows = _chunk_size(
                adata.n_obs,
                n_gpus=n_gpus,
                row_bytes=adata.n_vars * x.dtype.itemsize if isinstance(x, zarr.Array) else None,
            )
        else:
            rows = chunks
        matrix = read_elem_lazy(x, chunks=(rows, -1))
    assert isinstance(matrix, DaskArray)
    adata.X = X_to_GPU(matrix)
    return adata


def _client() -> Any:
    """The current Dask client, if any."""
    try:
        from distributed import get_client

        return get_client()
    except (ImportError, ValueError):  # no distributed, or no client
        return None


def _gpu_reads_active() -> bool:
    return zarr.config.get("codec_pipeline.path") == PIPELINE_PATH or issubclass(get_ndbuffer_class(), gpu.NDBuffer)


def _warn_unsupported_sparse_slots(group: zarr.Group) -> None:
    if not _gpu_reads_active():
        return
    unsupported: list[str] = []
    for slot in ("layers", "obsp", "varp", "obsm", "varm"):
        if slot in group and isinstance(mapping := group[slot], zarr.Group):
            for name in mapping:
                elem = mapping[name]
                if (
                    isinstance(elem, zarr.Group)
                    and elem.attrs.get("encoding-type") in {"csr_matrix", "csc_matrix"}
                    and isinstance(data := elem.get("data"), zarr.Array)
                    and data.dtype.name not in _CUPY_SPARSE_DTYPES
                ):
                    unsupported.append(f"{slot}[{name!r}] ({data.dtype})")
    if "raw" in group and isinstance(raw := group["raw"], zarr.Group) and "X" in raw:
        raw_x = raw["X"]
        if (
            isinstance(raw_x, zarr.Group)
            and raw_x.attrs.get("encoding-type") in {"csr_matrix", "csc_matrix"}
            and isinstance(data := raw_x.get("data"), zarr.Array)
            and data.dtype.name not in _CUPY_SPARSE_DTYPES
        ):
            unsupported.append(f"raw.X ({data.dtype})")
    if unsupported:
        slots = ", ".join(unsupported)
        warnings.warn(
            f"GPU reads are enabled, so computing sparse slots with unsupported CuPy dtypes "
            f"({slots}) on the cluster will fail. CuPy sparse matrices support "
            f"{', '.join(_CUPY_SPARSE_DTYPES)}; use `start_cluster(gpu_reads=False)` to decode on the CPU.",
            UserWarning,
            skip_file_prefixes=_SKIP,
        )


def _worker_gpu_reads(client: Any) -> bool:
    """Whether ``client``'s workers have the zarr-kvikio GPU read plugin registered."""
    plugins = client.run_on_scheduler(lambda dask_scheduler: tuple(dask_scheduler.worker_plugins))
    return any(name == "zarr-kvikio" or name.startswith("zarr-kvikio-") for name in plugins)


def _n_gpus(client: Any) -> int:
    """GPUs computing the chunks: the workers of the current Dask cluster, else the visible GPUs."""
    import cupy as cp

    if client is not None:
        return max(1, len(client.nthreads()))
    return max(1, cp.cuda.runtime.getDeviceCount())  # type: ignore[attr-defined]  # cupy-stubs lacks cuda.runtime


def _chunk_size(n_obs: int, *, n_gpus: int | None, row_bytes: int | None = None) -> int:
    if n_gpus is not None:
        lo, hi = _GPU_CHUNK_RANGE
        rows = int(np.clip(n_obs / (_GPU_CHUNKS_PER_GPU * n_gpus), lo, hi))
        rows = -(-rows // 1_000) * 1_000  # round up to whole thousands
    else:
        rows = _CPU_CHUNK
    rows = max(1, min(rows, n_obs))
    if row_bytes is not None:
        budget = parse_bytes(dask.config.get("array.chunk-size"))
        return max(1, min(rows, budget // max(1, row_bytes)))
    # AnnData 0.13.4 cannot slice a single CSR row with GPU buffers.
    while rows < n_obs and n_obs % rows == 1:
        rows += 1
    return rows

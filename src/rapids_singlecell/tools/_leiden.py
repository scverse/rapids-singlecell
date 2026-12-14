from __future__ import annotations

import atexit
import math
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, suppress
from numbers import Integral, Real
from pathlib import Path
from threading import Lock, RLock
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal

import cupy as cp
import numpy as np
import pandas as pd
import scverse_misc
from cupyx.scipy import sparse as cpx_sparse
from natsort import natsorted
from scanpy import logging as logg
from scipy import sparse
from scverse_misc import deprecated_arg

import rapids_singlecell
from rapids_singlecell._compat import DaskArray
from rapids_singlecell._cuda import _leiden_cuda as _ld
from rapids_singlecell._utils._multi_gpu import _copy_to_device as _copy_to_gpu

if hasattr(_ld, "set_nccl_lib_path"):
    with suppress(ImportError, OSError):
        import nvidia.nccl

        for _nccl_dir in getattr(nvidia.nccl, "__path__", ()):
            _nccl_so = Path(_nccl_dir) / "lib" / "libnccl.so.2"
            if _nccl_so.is_file():
                _ld.set_nccl_lib_path(str(_nccl_so))
                break
from rapids_singlecell._utils._multi_gpu import (
    _peer_copies_work,
    resolve_stream_devices,
)
from rapids_singlecell._utils._random import (
    _accepts_legacy_random_state,
    _LegacyRng,
    _seed_from_rng,
)
from rapids_singlecell.get import X_to_GPU
from rapids_singlecell.get._out import DEPR_KEY_ADDED, DEPR_NEIGHBORS_KEY, DEPR_OBSP, _out_key, deprecated_copy

from ._clustering import (
    _DEPR_ADJACENCY,
    _check_dtype,
    _cluster_labels,
    _create_graph,
    _create_graph_dask,
    _import_cugraph,
    _rename_groups,
    _restrict_adjacency,
)
from ._utils import _use_graph

if TYPE_CHECKING:
    from collections.abc import Sequence

    from anndata import AnnData

    from rapids_singlecell._utils._random import RNGLike, SeedLike
    from rapids_singlecell.get._utils import AdRef, GraphAcc

# Host input is read in place on GPUs with ATS (e.g. GB10); elsewhere it is
# copied to the device in chunks through pinned buffers.
_HOST_ZERO_COPY = True
_H2D_CHUNK_BYTES = 1 << 23
_WORKSPACE_CACHE_BYTES = 1 << 31  # see `_WORKSPACE_CACHE`; 0 disables it
_N_ITER_WARN = 20  # above this: warn and run the -1 rule
_SINGLE_GPU_VRAM_FRACTION = 0.80  # proactive multi_gpu=True dispatch threshold
# Test knobs: `_N_PARTITIONS` forces the number of partitions (round-robin
# over the devices, several per device); `_MAX_REPLICAS` caps the replicas of
# small graphs (1: none, which partitioned runs require).
_N_PARTITIONS: int | None = None
_MAX_REPLICAS: int | None = None
_MAX_RESOLUTION = 2.0**20  # bound of the integer no-overflow proof
# cuGraph returns the refined partition when it hits `max_iter` levels, so
# `n_iterations` is not forwarded and the cap stays well above what it needs.
_CUGRAPH_MAX_ITER = 100
# The native implementation is the default; this also starts the deprecation
# of flavor="cugraph" and use_dask (FutureWarning).
_DEFAULT_FLAVOR: Literal["rsc", "cugraph"] = "rsc"

# Point warnings at the caller outside the public API's deprecation wrappers.
_SKIP = tuple(str(Path(m.__file__).parent) for m in (rapids_singlecell, scverse_misc))

_CLUSTERING_ARGS = {
    "rsc": frozenset({"beta", "initial_membership", "objective_function"}),
    "cugraph": frozenset({"max_iter", "objective_function"}),
}


@_accepts_legacy_random_state(0)
@deprecated_arg("key_added", DEPR_KEY_ADDED)
@deprecated_arg("adjacency", _DEPR_ADJACENCY)
@deprecated_arg("neighbors_key", DEPR_NEIGHBORS_KEY)
@deprecated_arg("obsp", DEPR_OBSP)
@deprecated_copy
def leiden(
    adata: AnnData,
    resolution: float | Sequence[float] = 1.0,
    *,
    restrict_to: tuple[str, Sequence[str]] | None = None,
    rng: SeedLike | RNGLike | None = None,
    directed: bool | None = None,
    use_weights: bool = True,
    n_iterations: int = 2,
    flavor: Literal["rsc", "cugraph"] = _DEFAULT_FLAVOR,
    theta: float | None = None,
    dtype: str | np.dtype = np.float32,
    use_dask: bool = False,
    multi_gpu: bool | int | list[int] | str | None = None,
    use: GraphAcc | str | None = None,
    out: AdRef | str | bool = False,
    # deprecated
    key_added: str | None = None,
    adjacency: sparse.spmatrix | sparse.sparray | cpx_sparse.spmatrix | None = None,
    neighbors_key: str | None = None,
    obsp: str | None = None,
    copy: bool = False,
    **clustering_args,
) -> AnnData | pd.Categorical | dict[float, pd.Categorical] | None:
    """Cluster cells into subgroups using the Leiden algorithm :cite:p:`Traag2019`.

    Leiden is an improved version of the Louvain algorithm :cite:p:`Blondel2008`
    that yields connected communities. This requires having run
    :func:`~rapids_singlecell.pp.neighbors` first.

    Parameters
    ----------
    adata
        Annotated data matrix.
    resolution
        A parameter value controlling the coarseness of the clustering (called
        gamma in the modularity formula). Higher values lead to more clusters.
        If a list of values is given, the clustering runs for each of them and
        writes one column per value. Each value must be finite and in
        ``[0, 2**20]``, and no two values may name the same column.
    restrict_to
        Restrict the clustering to the categories within the key for sample
        annotation, tuple needs to contain ``(obs_key, list_of_categories)``.
    rng
        Random seed or :class:`~numpy.random.Generator` changing the
        initialization of the optimization. Defaults to 0.
        The superseded ``random_state`` argument is still accepted.
    use
        Neighborhood graph to cluster, e.g. ``A.obsp['k']`` or ``'obsp.k'``.
        Defaults to the connectivities written by :func:`~rapids_singlecell.pp.neighbors`.
        ``flavor='rsc'`` sums duplicate entries, clusters
        an asymmetric matrix as A + A.T (with a warning) and ignores the
        diagonal (self-loops; stored diagonal weights are still validated when
        ``use_weights=True``).
    directed
        Must not be ``True``: the graph is treated as undirected.
    use_weights
        If ``True``, use the graph's edge weights. Native Leiden requires every
        stored weight to be finite and non-negative in this mode. If ``False``,
        native Leiden counts each nonzero off-diagonal entry as a unit-weight edge.
    n_iterations
        How many iterations of the Leiden algorithm to perform, as in
        ``scanpy.tl.leiden``; each iteration restarts from the partition of the
        previous one :cite:p:`Traag2019`. ``-1`` iterates until an iteration
        moves no cell or improves the modularity by less than 1e-6, then runs
        a last one (at most 20 in all). Values above 20 behave like ``-1``,
        with a warning.
        ``flavor='cugraph'`` ignores it and runs up to 100 levels.
    flavor
        Which implementation to use. ``'rsc'`` (default) is the native CUDA
        implementation of rapids-singlecell, bitwise reproducible for a given
        seed; ``'cugraph'`` (deprecated) uses :func:`cugraph.leiden` and,
        if it runs out of memory on one GPU, reruns in CUDA managed memory
        (slower, with a warning). ``'rsc'`` needs about 140 bytes of
        device memory per cell plus what its coarser levels hold, allocated
        as they need it: on k-NN graphs 14-18 bytes per stored entry at the
        peak (about 22 at 100M cells), in all 2.5-3.5x the float32 CSR.
        GPUs that cannot read host memory directly also need a device copy
        of host input. If that does not fit,
        it raises :class:`MemoryError` (RMM managed memory can exceed the
        GPU). Under an allocator that does not pool (the default of
        rapids-singlecell), it keeps the per-cell workspace for the next call
        if it is at most 2 GiB and 1/16 of the GPU memory.
    out
        Where to write the cluster labels, e.g. ``A.obs['clusters']``. The
        parameters and modularity go to ``.uns`` under the same key.
        ``False`` writes to the default key ``'leiden'`` (``'leiden_R'`` with
        ``restrict_to``). ``True`` returns the labels, as a dict keyed by
        numeric resolution when several are requested.
    theta
        Deprecated. cuGraph's refinement randomness, only used by
        ``flavor='cugraph'`` (``None`` means 1.0). ``flavor='rsc'`` ignores
        it with a warning; see ``beta``.
    dtype
        Weight dtype of the cuGraph graph (``'float32'`` or ``'float64'``).
        Only used by the deprecated ``flavor='cugraph'``; the native
        implementation reads float32 or float64 weights and rounds them to one
        64-bit fixed-point grid.
    use_dask
        Deprecated. If ``True``, run cuGraph's Dask implementation on all GPUs
        (this implies ``flavor='cugraph'``).
    multi_gpu
        GPUs of ``flavor='rsc'`` (not supported by ``flavor='cugraph'``):

        - ``None`` or ``False`` (default): the current GPU.
        - ``True``: all GPUs, used automatically when the estimated working set
          exceeds 80% of free VRAM on the current GPU or when a single-GPU run
          runs out of memory.
        - positive ``int`` (e.g. ``2``), ``list[int]``, or comma-separated
          ``str`` (e.g. ``"0,2"``): these GPUs, always split (one GPU: run on
          it).

        A split run gives each GPU a contiguous range of rows balanced by
        stored entries, with local-only row offsets uploaded in parallel across
        GPUs. Coarse levels stay distributed across GPUs while their edge count
        exceeds a dynamic single-GPU handoff threshold, then gather onto the
        root GPU for the remaining small levels. Labels and modularity are
        bitwise identical to the single-GPU result. Graphs with at most
        ``2**16`` cells and ``2**18`` counted entries run as replicas on one
        GPU and issue a warning when a split is requested.
    key_added
        Base key for the cluster labels in ``.obs`` and clustering parameters
        in ``.uns``.
    adjacency
        Adjacency matrix to cluster.
    neighbors_key
        Key of the neighbors metadata in ``.uns`` that identifies the
        connectivities matrix in ``.obsp``.
    obsp
        Key of the adjacency matrix in ``.obsp``. For example,
        ``obsp='graph'`` selects ``use=A.obsp['graph']``.
    copy
        If ``True``, return a modified copy of ``adata``.
    **clustering_args
        Further arguments for the clustering. ``flavor='rsc'`` accepts
        ``beta`` (randomness of the refinement, theta in :cite:t:`Traag2019`;
        only the default 0, which merges along the best edge, is supported),
        ``initial_membership`` (1-D integer ids of length ``n_obs``; when
        ``restrict_to`` is set, either length ``n_obs`` or the restricted
        subset length) and
        ``objective_function='modularity'``.
        ``flavor='cugraph'`` accepts ``max_iter`` (maximum number of levels,
        default 100) and ``objective_function='modularity'``.

    Returns
    -------
    With ``out=True``, returns the categorical labels or a dict of them by
    resolution. Otherwise writes the following fields and returns ``None``
    (``copy=True`` returns a copy of ``adata``):

    ``adata.obs['leiden' | key_added]`` : :class:`pandas.Series` (dtype ``category``)
        Array of dim (number of samples) that stores the subgroup id
        (``'0'``, ``'1'``, ...) for each cell. Cluster ``'0'`` is the largest;
        clusters of equal size are ordered by their first cell. With several
        resolutions, the keys are ``f'{key_added}_{resolution}'``. With
        ``restrict_to`` and the default key, the key is ``'leiden_R'``.
    ``adata.uns['leiden' | key_added]['params']`` : :class:`dict`
        A dict with the values for the parameters ``resolution``,
        ``n_iterations``, and ``random_state`` (if applicable).
    ``adata.uns['leiden' | key_added]['modularity']`` : :class:`float`
        The modularity of the returned clustering with the resolution as
        gamma (a list for several resolutions), computed exactly without
        self-loops and with the weights rounded to one 64-bit fixed-point
        grid, which differs from float64 sums only for weights spanning many
        orders of magnitude or a resolution near ``2**20``
        (``flavor='cugraph'``: cuGraph's value). Use
        :func:`scanpy.metrics.modularity` for the score with gamma = 1 (it
        counts self-loops).
    """
    if directed and multi_gpu is not None and multi_gpu is not False:
        msg = f"Cannot use multi_gpu={multi_gpu!r} with a directed graph."
        raise ValueError(msg)
    flavor = _validate_flavor(
        flavor,
        directed=directed,
        use_dask=use_dask,
        theta=theta,
        clustering_args=clustering_args,
    )
    if flavor == "cugraph" and multi_gpu is not None and multi_gpu is not False:
        msg = "multi_gpu is supported by flavor='rsc'; flavor='cugraph' runs on all GPUs with use_dask=True."
        raise ValueError(msg)
    dtype = _check_dtype(dtype)
    use_weights = bool(use_weights)  # the bindings take a Python bool
    _validate_n_iterations(n_iterations, flavor=flavor)
    resolutions = _validate_resolutions(resolution)
    if out is True and len(set(resolutions)) != len(resolutions):
        msg = "out=True requires distinct numeric resolutions for the returned dict."
        raise ValueError(msg)
    rng = np.random.default_rng(rng)
    meta_random_state = {"random_state": rng.arg} if isinstance(rng, _LegacyRng) else {}

    start = logg.info("running Leiden clustering")
    key = _out_key(out, key_added, kind="obs", default="leiden")
    if restrict_to is not None and out is False and key == "leiden":
        key = "leiden_R"
    adjacency = _use_graph(adata, use, adjacency=adjacency, obsp=obsp, neighbors_key=neighbors_key)
    if adata is not None:
        shape = getattr(adjacency, "shape", None)
        if shape is not None and (len(shape) != 2 or shape[0] != shape[1]):
            msg = f"adjacency must be square, but has shape {shape}."
            raise ValueError(msg)
        expected_shape = (adata.n_obs, adata.n_obs)
        if shape != expected_shape:
            msg = f"adjacency must have shape {expected_shape} to match adata.n_obs, got {shape}."
            raise ValueError(msg)
    if restrict_to is not None:
        restrict_key, restrict_categories = restrict_to
        if flavor == "rsc" and isinstance(adjacency, DaskArray):
            msg = "flavor='rsc' does not support Dask arrays as adjacency input."
            raise TypeError(msg)
        is_sparse = cpx_sparse.issparse(adjacency) or sparse.issparse(adjacency)
        if flavor == "rsc" and is_sparse and adjacency.format not in ("csr", "csc"):
            msg = f"flavor='rsc' only supports CSR and CSC sparse matrices, got '{adjacency.format}'."
            raise ValueError(msg)
        if is_sparse and adjacency.format in ("csr", "csc"):
            _validate_compressed_sparse(adjacency)
            if cpx_sparse.issparse(adjacency):
                with cp.cuda.Device(adjacency.data.device.id):
                    adjacency = _as_contiguous_cupy_sparse(adjacency, match_index_dtype=True, use_weights=use_weights)
                    if adjacency.format == "csc":
                        adjacency = adjacency.tocsr()
            elif adjacency.format == "csc":
                adjacency = adjacency.tocsr()
        elif isinstance(adjacency, cp.ndarray):
            adjacency = _as_aligned_contiguous_cupy(adjacency)
        source = _input_device(adjacency)
        with cp.cuda.Device(source) if source is not None else nullcontext():
            adjacency, restrict_indices = _restrict_adjacency(
                adata,
                restrict_key,
                restrict_categories=restrict_categories,
                adjacency=adjacency,
            )
    try:
        if flavor == "rsc":
            if restrict_to is not None and (init := clustering_args.get("initial_membership")) is not None:
                init_arr = init if isinstance(init, cp.ndarray) else np.asarray(init)
                if init_arr.ndim == 1 and init_arr.shape[0] == adata.n_obs and adjacency.shape[0] != adata.n_obs:
                    if isinstance(init_arr, cp.ndarray):
                        init_arr = _as_aligned_contiguous_cupy(init_arr)
                        with cp.cuda.Device(init_arr.device.id):
                            clustering_args["initial_membership"] = init_arr[cp.asarray(restrict_indices)]
                    else:
                        clustering_args["initial_membership"] = init_arr[restrict_indices]
            parts = _leiden_rsc(
                adjacency,
                resolutions,
                rng=rng,
                n_iterations=n_iterations,
                use_weights=use_weights,
                directed=bool(directed),
                multi_gpu=multi_gpu,
                **clustering_args,
            )
        else:
            parts = _leiden_cugraph(
                adjacency,
                resolutions,
                rng=rng,
                theta=theta,
                dtype=dtype,
                use_dask=use_dask,
                use_weights=use_weights,
                **clustering_args,
            )
    except BaseException as err:  # a kept traceback (e.g. IPython's) must not hold the graph copies
        traceback.clear_frames(err.__traceback__)
        del adjacency
        raise
    labels = {}
    for res, part in zip(resolutions, parts, strict=True):
        if restrict_to is not None:
            groups = _rename_groups(
                adata,
                restrict_key=restrict_key,
                restrict_categories=restrict_categories,
                restrict_indices=restrict_indices,
                groups=part.membership,
            )
            cat = pd.Categorical(values=groups.astype("U"), categories=natsorted(map(str, np.unique(groups))))
        else:
            # The codes are size-ordered, so this equals the natsorted strings.
            cat = pd.Categorical.from_codes(part.membership, categories=[str(i) for i in range(part.n_clusters)])
        # Column names preserve the spelling of a resolution (e.g. 1 and 1.0).
        labels[res if out is True else f"{res}"] = cat
    params = {"n_iterations": n_iterations, **meta_random_state}
    if flavor == "cugraph":
        params["max_iter"] = clustering_args.get("max_iter", _CUGRAPH_MAX_ITER)
    logg.info(
        "    finished",
        time=start,
        deep=f"found {', '.join(str(p.n_clusters) for p in parts)} clusters",
    )
    return _cluster_labels(
        (key, key), resolutions, labels, out=out, adata=adata, params=params, modularities=[p.modularity for p in parts]
    )


def _validate_flavor(
    flavor: str,
    *,
    directed: bool | None,
    use_dask: bool,
    theta: float | None,
    clustering_args: dict,
) -> Literal["rsc", "cugraph"]:
    deprecate_cugraph = _DEFAULT_FLAVOR == "rsc"
    match flavor:
        case "rsc" | "cugraph" if use_dask:
            if deprecate_cugraph or flavor == "rsc":
                msg = "use_dask is deprecated and runs the legacy cuGraph implementation, which will be removed in 0.20; use flavor='rsc' instead."
                warnings.warn(msg, FutureWarning, skip_file_prefixes=_SKIP)
            flavor = "cugraph"
        case "cugraph":
            if deprecate_cugraph:
                msg = "flavor='cugraph' is deprecated and will be removed in 0.20."
                warnings.warn(msg, FutureWarning, skip_file_prefixes=_SKIP)
        case "rsc":
            if theta is not None:
                msg = "theta is a deprecated cuGraph parameter (it had no effect there) and is ignored by flavor='rsc'; see beta."
                warnings.warn(msg, FutureWarning, skip_file_prefixes=_SKIP)
        case _:
            msg = f"flavor must be either 'rsc' or 'cugraph', but {flavor!r} was passed."
            raise ValueError(msg)
    if directed:
        msg = f"Cannot use flavor={flavor!r} with a directed graph."
        raise ValueError(msg)
    if clustering_args.pop("partition_type", None) is not None:
        msg = f"Do not pass in partition_type argument when using flavor={flavor!r}."
        raise ValueError(msg)
    if unknown := set(clustering_args) - _CLUSTERING_ARGS[flavor]:
        msg = f"leiden() got unexpected keyword arguments {sorted(unknown)} for flavor={flavor!r}."
        raise TypeError(msg)
    if flavor == "rsc" and (_ld is None or not hasattr(_ld, "leiden")):
        msg = "flavor='rsc' is not available: this build of rapids-singlecell does not include the native Leiden extension (`_leiden_cuda`). To use flavor='cugraph', install the optional cuGraph dependency."
        raise NotImplementedError(msg)
    return flavor


def _validate_n_iterations(n_iterations: int, *, flavor: Literal["rsc", "cugraph"]) -> None:
    if (
        isinstance(n_iterations, bool)
        or not isinstance(n_iterations, Integral)
        or n_iterations == 0
        or n_iterations < -1
    ):
        msg = f"n_iterations must be a positive integer or -1, but {n_iterations!r} was passed."
        raise ValueError(msg)
    # flavor="cugraph" ignores n_iterations (see _CUGRAPH_MAX_ITER)
    if flavor == "rsc" and n_iterations > _N_ITER_WARN:
        msg = f"n_iterations counts Leiden iterations, not cuGraph levels; values above {_N_ITER_WARN} run until stable (as -1); 2 is recommended."
        warnings.warn(msg, UserWarning, skip_file_prefixes=_SKIP)


def _validate_resolutions(resolution: float | Sequence[float]) -> list[float]:
    resolutions = [resolution] if isinstance(resolution, Real) else list(resolution)
    if not resolutions:
        msg = "resolution must be a number or a non-empty sequence of numbers."
        raise ValueError(msg)
    if not all(
        isinstance(res, Real) and not isinstance(res, bool) and math.isfinite(res) and 0 <= res <= _MAX_RESOLUTION
        for res in resolutions
    ):
        msg = f"resolution must be finite and in [0, 2**20], but {resolution!r} was passed."
        raise ValueError(msg)
    if len({f"{res}" for res in resolutions}) < len(resolutions):  # each writes the obs column f"{key}_{res}"
        msg = f"resolution must not repeat a value, but {resolution!r} was passed."
        raise ValueError(msg)
    return resolutions


def _resolve_leiden_devices(*, multi_gpu: bool | int | list[int] | str | None) -> tuple[list[int], bool]:
    """Return ``(devices, explicit)`` for native Leiden's ``multi_gpu`` argument."""
    if isinstance(multi_gpu, Integral) and not isinstance(multi_gpu, bool):
        n_available = cp.cuda.runtime.getDeviceCount()
        count = int(multi_gpu)
        if count < 1 or count > n_available:
            msg = f"multi_gpu integer must be between 1 and {n_available}, got {multi_gpu}."
            raise ValueError(msg)
        return list(range(count)), True
    devices = resolve_stream_devices(multi_gpu=multi_gpu)
    explicit = isinstance(multi_gpu, list | str)
    return devices, explicit


def _estimate_graph_size(adjacency) -> tuple[int, int] | None:
    """Cheap ``(n, nnz)`` estimate before uploading host input, or ``None``."""
    if sparse.issparse(adjacency) or cpx_sparse.issparse(adjacency):
        return int(adjacency.shape[0]), int(adjacency.nnz)
    return None


def _py_cached_bytes_on(device: int) -> int:
    """Bytes currently held in Python workspace/arena caches on ``device``."""
    with _CACHE_LOCK:
        total = 0
        ws = _WORKSPACE_CACHE.get(device)
        if ws is not None:
            total += ws.nbytes
        for blk in _ARENA_CACHE.get(device, ()):
            total += blk.nbytes
        for blocks in _MG_WORKSPACE_CACHE.values():
            for blk in blocks:
                if blk.device.id == device:
                    total += blk.nbytes
        for blocks in _MG_ARENA_CACHE.values():
            for blk in blocks:
                if blk.device.id == device:
                    total += blk.nbytes
        return total


def _mg_cache_bytes_on(device: int) -> int:
    """Estimated bytes currently held in idle native MG resource pools on ``device``."""
    if _ld is not None and hasattr(_ld, "mg_cache_bytes"):
        return int(_ld.mg_cache_bytes(device))
    return 0


def _cached_bytes_on(device: int) -> int:
    """Bytes currently held in our caches (Python + idle native MG pool) on ``device``."""
    return _py_cached_bytes_on(device) + _mg_cache_bytes_on(device)


def _cupy_pool_free_bytes(device: int) -> int:
    """Reclaimable free bytes currently held in CuPy's default memory pool on ``device``."""
    with cp.cuda.Device(device):
        return int(cp.get_default_memory_pool().free_bytes())


def _exceeds_single_gpu_vram(n: int, nnz: int, device: int) -> bool:
    """True when the estimated 1-GPU peak working set (16*E + 110*N) exceeds 80% of free VRAM."""
    est_bytes = 16 * nnz + 110 * n
    free_bytes = int(cp.cuda.Device(device).mem_info[0])
    py_cached = _py_cached_bytes_on(device)
    cupy_free = _cupy_pool_free_bytes(device)
    mg_cached = _mg_cache_bytes_on(device)
    avail_no_mg = free_bytes + py_cached + cupy_free
    if est_bytes <= _SINGLE_GPU_VRAM_FRACTION * avail_no_mg:
        return False
    if mg_cached <= 0 or est_bytes > _SINGLE_GPU_VRAM_FRACTION * (avail_no_mg + mg_cached):
        return True
    if _ld is not None and hasattr(_ld, "clear_idle_mg_cache") and _ld.clear_idle_mg_cache(device):
        free_bytes = int(cp.cuda.Device(device).mem_info[0])
        return est_bytes > _SINGLE_GPU_VRAM_FRACTION * (free_bytes + py_cached + cupy_free)
    return True


def _leiden_rsc(
    adjacency,
    resolutions: list[float],
    *,
    rng: np.random.Generator,
    n_iterations: int,
    use_weights: bool,
    directed: bool = False,
    multi_gpu: bool | int | list[int] | str | None = None,
    beta: float = 0.0,
    initial_membership=None,
    objective_function: str = "modularity",
) -> list[SimpleNamespace]:
    """Run every resolution in one native call (`_leiden_cuda.leiden`, or `leiden_mg` split over GPUs)."""
    if directed and multi_gpu is not None and multi_gpu is not False:
        msg = f"Cannot use multi_gpu={multi_gpu!r} with a directed graph."
        raise ValueError(msg)
    if objective_function.lower() != "modularity":
        msg = "flavor='rsc' supports objective_function='modularity' (CPM: planned)."
        raise NotImplementedError(msg)
    if not (math.isfinite(beta) and beta >= 0):
        msg = f"beta must be finite and >= 0, but {beta!r} was passed."
        raise ValueError(msg)
    if beta > 0:
        msg = "flavor='rsc' merges along the best edge (beta=0); randomized refinement (beta > 0) is planned."
        raise NotImplementedError(msg)
    if n_iterations > _N_ITER_WARN:  # warned about in `leiden`
        n_iterations = -1
    devices, explicit = _resolve_leiden_devices(multi_gpu=multi_gpu)
    # An explicit multi-device selection splits directly (1 GPU: early return).
    # True splits proactively when estimated 1-GPU peak exceeds 80% of free VRAM,
    # or on fallback if a single-GPU run runs out of memory.
    home = devices[0] if explicit else cp.cuda.Device().id
    source = _input_device(adjacency)
    n_parts = _N_PARTITIONS if _N_PARTITIONS is not None else (len(devices) if explicit else 1)
    max_replicas = 4 if _MAX_REPLICAS is None else _MAX_REPLICAS
    proactive_mg = False
    if n_parts == 1 and multi_gpu is True and len(devices) > 1:
        est = _estimate_graph_size(adjacency)
        if (
            est is not None
            and est[1] > 0
            and _ld.n_replicas(2 * est[1], est[0], max_replicas) == 1
            and _exceeds_single_gpu_vram(est[0], est[1], home)
        ):
            n_parts = len(devices)
            proactive_mg = True
    seeds: list[int] = []
    single_ingest_oom = False

    def prepare(n_parts: int, devices: list[int], *, input_device: int | None, oom: MemoryError | None):
        read_only = n_parts > 1 and input_device is not None and input_device not in devices
        if read_only and (
            getattr(adjacency, "format", None) != "csr"
            or adjacency.dtype not in (np.float32, np.float64)
            or not all(a.dtype in (np.int32, np.int64) for a in (adjacency.indptr, adjacency.indices))
        ):
            return None
        if input_device is None and source is not None:
            with cp.cuda.Device(source):
                if getattr(adjacency, "format", None) == "csr":
                    _check_csr_storage(adjacency)
                original = adjacency.get()
        else:
            original = adjacency
        with cp.cuda.Device(home if input_device is None else input_device):
            if read_only:
                _check_csr_storage(original)
            csr = _as_csr(original, use_weights=use_weights)
        del original
        n, stored = csr.shape[0], csr.nnz
        # A + A.T can at most double the counted entries. Small replica runs
        # can go straight to one GPU even when a device list was requested.
        shard = (
            input_device is None
            and n_parts > 1
            and (source is not None or oom is not None or _ld.n_replicas(2 * stored, n, max_replicas) == 1)
        )
        ingest_device = input_device if n_parts > 1 and input_device is not None else home
        weights = use_weights
        graph, info = None, {"nnz_counted": 0}
        with cp.cuda.Device(ingest_device):
            if input_device not in (None, ingest_device):
                csr = X_to_GPU(csr, device=ingest_device)
            if stored:
                host_input = (
                    _HOST_ZERO_COPY and input_device is None and not shard and _reads_host_memory(ingest_device)
                )
                graph, info, weights = _ingest(
                    csr,
                    use_weights=weights,
                    host_input=host_input,
                    split=(n_parts, devices) if shard else None,
                    read_only=read_only,
                )
                if graph is None:
                    return None
        del csr
        if info["nnz_counted"] == 0:
            return n, graph, info, weights, n_parts
        if n_parts > 1 and _ld.n_replicas(info["nnz_counted"], n, max_replicas) > 1:
            prepared_replica = shard and (graph.nnz < stored or (single_ingest_oom and source is not None))
            if oom is not None and not prepared_replica:
                return None
            msg = "multi_gpu: graphs this small run as replicas, which split runs do not have; running on one GPU."
            warnings.warn(msg, UserWarning, skip_file_prefixes=_SKIP)
            if shard and not (_HOST_ZERO_COPY and _reads_host_memory(home)):
                csr = sparse.csr_matrix((graph.data, graph.indices, graph.indptr), shape=(n, n))
                graph = _to_device(csr)
                graph.nnz = csr.nnz
                del csr
            elif ingest_device != home:
                graph.indptr = _copy_to_gpu(graph.indptr, home)
                graph.indices = _copy_to_gpu(graph.indices, home)
                graph.data = _copy_to_gpu(graph.data, home)
            n_parts = 1
        elif n_parts > 1 and not shard:
            owned = (
                cpx_sparse.issparse(adjacency)
                and graph.indices is getattr(adjacency, "indices", None)
                and graph.data is adjacency.data
            )
            with cp.cuda.Device(ingest_device):
                graph = _split_rows(graph, n_parts, devices, owned=owned)
        return n, graph, info, weights, n_parts

    def run(n_parts: int, devices: list[int], *, oom: MemoryError | None = None):
        nonlocal single_ingest_oom
        locations = (source,)
        if n_parts > 1 and source is not None:
            # Use resident device rows when possible. Repairs and copies can need
            # temporary space on the source or destination even when its shard fits.
            locations = (source, None) if not single_ingest_oom else (None,)
        for location in locations:
            try:
                with _cuda_memory_errors():
                    prepared = prepare(n_parts, devices, input_device=location, oom=oom)
                if prepared is None:
                    continue
                n, graph, info, weights, n_parts = prepared
                del prepared
                break
            except MemoryError:
                if n_parts == 1:
                    single_ingest_oom = True
                    raise
                if location is None:
                    raise
        else:
            raise oom  # the graph still requires replicas after staging it on the host
        with cp.cuda.Device(home if n_parts == 1 else devices[0]), _cuda_memory_errors():
            membership = _compact_initial_membership(initial_membership, n)
        if info["nnz_counted"] == 0:
            return [
                SimpleNamespace(membership=np.arange(n, dtype=np.int32), modularity=0.0, n_clusters=n)
                for _ in resolutions
            ]
        if not seeds:  # a split retry uses exactly the seeds of the original attempt
            seeds.extend(_seed_from_rng(rng, allow_none=False) & 0xFFFFFFFF for _ in resolutions)
        if n_parts == 1:
            args = {
                "indices": graph.indices,
                "data": graph.data,
                "use_weights": weights,
                "check": info,
                "resolutions": [float(res) for res in resolutions],
                "seeds": seeds,
                "n_iterations": int(n_iterations),
                "initial_membership": membership,
                "max_replicas": max_replicas,
                "stream": cp.cuda.get_current_stream().ptr,
            }
            return _leiden_single(graph, args, n)
        return _leiden_partitioned(
            graph,
            info,
            n=n,
            use_weights=weights,
            resolutions=resolutions,
            seeds=seeds,
            n_iterations=n_iterations,
            membership=membership,
        )

    with cp.cuda.Device(home):
        oom = None
        if n_parts == 1:
            try:
                return run(n_parts, devices)
            except MemoryError as err:
                if multi_gpu is not True or len(devices) == 1:
                    raise
                # Keep the error message without retaining the failed workspace.
                oom = MemoryError(str(err))
            n_parts = len(devices)
        if oom is not None or proactive_mg:
            for device in devices:
                _evict_device_caches(device)
        if oom is None and not proactive_mg:
            if len(devices) > 1 and devices[0] == source:
                devices = devices[1:] + devices[:1]
            return run(n_parts, devices)
        # Driver free bytes exclude memory reserved by the caller's allocator.
        devices = sorted(devices, key=lambda d: (cp.cuda.Device(d).mem_info[0], d != source), reverse=True)
        last_root = devices[-1]
        while True:
            try:
                return run(n_parts, devices, oom=oom)
            except MemoryError as err:
                if (oom is not None and err is oom) or devices[0] == last_root:
                    raise
            devices = devices[1:] + devices[:1]


@contextmanager
def _cuda_memory_errors():
    try:
        yield
    except cp.cuda.runtime.CUDARuntimeError as err:
        if err.status != 2:  # cudaErrorMemoryAllocation
            raise
        raise MemoryError(str(err)) from err
    except RuntimeError as err:
        low = str(err).lower()
        if "out of memory" in low or "memory allocation" in low:
            raise MemoryError(str(err)) from err
        raise


def _is_oom_error(exc: BaseException) -> bool:
    """True for memory allocation errors that may recover after cache eviction."""
    return isinstance(exc, MemoryError) or (isinstance(exc, cp.cuda.runtime.CUDARuntimeError) and exc.status == 2)


class _ArenaBlocks:
    """Device blocks of the native engine's level arena, allocated as levels need them and freed as they end.

    Reuses freed blocks within a call (and optionally across calls under non-pooling allocators).
    With ``ready``, a newly allocated block is synchronized on the allocator's stream before it
    is handed to ``leiden_mg``'s non-blocking streams.
    Leaving the context frees what a failed call left and raises the engine's own CUDA
    out-of-memory errors (RuntimeError) as MemoryError, as the allocators do.
    """

    def __init__(
        self,
        cached: list[cp.ndarray] | None = None,
        *,
        ready: bool = False,
        tight: bool = False,
        evict_mg_pool: bool = True,
    ) -> None:
        self.live: dict[int, cp.ndarray] = {}
        if cached is not None:
            self.free_list: list[cp.ndarray] = list(cached)
            cached.clear()
        else:
            self.free_list = []
        self.ready = ready
        self.tight = tight
        self.evict_mg_pool = evict_mg_pool
        self._allocator = cp.cuda.get_allocator()
        self._lock = Lock()
        self._evict_gen = 0

    def __enter__(self) -> _ArenaBlocks:
        return self

    def __exit__(self, kind, err, tb) -> None:
        with self._lock:
            self.live.clear()  # the call is done with them: it synchronises before it raises
            if err is not None:
                self.free_list.clear()
                self._evict_gen += 1
        if isinstance(err, RuntimeError):
            low = str(err).lower()
            if "out of memory" in low or "memory allocation" in low:
                raise MemoryError(str(err)) from err

    def alloc(self, nbytes: int, device: int) -> int:
        max_fit = nbytes + max(nbytes // 8, 1 << 18) if self.tight else max(nbytes * 2, nbytes + (1 << 18))
        with self._lock:
            best_i = -1
            best_sz = max_fit + 1
            for i, blk in enumerate(self.free_list):
                sz = blk.nbytes
                if blk.device.id == device and nbytes <= sz < best_sz:
                    best_i = i
                    best_sz = sz
            blk = None
            if best_i >= 0:
                block = self.free_list.pop(best_i)
                self.live[block.data.ptr] = block
                return block.data.ptr
            gen = self._evict_gen
        with cp.cuda.using_allocator(self._allocator), cp.cuda.Device(device):
            try:
                block = cp.empty(nbytes, dtype=cp.uint8)
            except (MemoryError, cp.cuda.runtime.CUDARuntimeError) as err:
                if not _is_oom_error(err):
                    raise
                with self._lock:
                    evicted = self._evict_gen != gen
                    if self.free_list:
                        to_free = self.free_list
                        self.free_list = []
                        del to_free
                        self._evict_gen += 1
                        evicted = True
                    if _evict_device_caches(device, mg_pool=self.evict_mg_pool):
                        evicted = True
                if not evicted:
                    raise
                cp.get_default_memory_pool().free_all_blocks()
                block = cp.empty(nbytes, dtype=cp.uint8)
            if self.ready:
                cp.cuda.get_current_stream().synchronize()
        with self._lock:
            self.live[block.data.ptr] = block
        return block.data.ptr

    def free(self, ptr: int) -> None:
        with self._lock:
            block = self.live.pop(ptr)
            self.free_list.append(block)

    def take_free(self) -> list[cp.ndarray]:
        blocks = self.free_list
        self.free_list = []
        return blocks


def _alloc_workspace(nbytes: int, device: int, blocks: _ArenaBlocks) -> cp.ndarray:
    """Allocate a workspace buffer, dropping idle arena blocks and caches once on OOM."""
    with cp.cuda.Device(device):
        try:
            return cp.empty(nbytes, dtype=cp.uint8)
        except (MemoryError, cp.cuda.runtime.CUDARuntimeError) as err:
            if not _is_oom_error(err):
                raise
            had_blocks = bool(blocks.free_list)
            blocks.free_list.clear()
            evicted = _evict_device_caches(device)
            if not (had_blocks or evicted):
                raise
            cp.get_default_memory_pool().free_all_blocks()
            return cp.empty(nbytes, dtype=cp.uint8)


@_cuda_memory_errors()
def _leiden_single(graph: SimpleNamespace, args: dict, n: int) -> list[SimpleNamespace]:
    """One GPU: size the workspace and run; the level arena grows by blocks of exactly what a level needs."""
    device = cp.cuda.Device().id
    # the memory kind of the call's other device arrays, which the workspace must share
    arrays = (graph.indptr, args["initial_membership"])
    kind = next((_memory_kind(a) for a in arrays if isinstance(a, cp.ndarray)), None)
    eff_kind = _current_memory_kind() if kind is None else kind
    codes = _host_labels((len(args["resolutions"]), n))
    workspace = _pop_cached_workspace(device, eff_kind)
    with _lease_pinned(device) as pinned, _ArenaBlocks(_pop_cached_arena(device, eff_kind)) as blocks:
        out = None
        if workspace is not None:
            out = _ld.leiden(
                graph.indptr,
                **args,
                workspace=workspace,
                pinned=pinned.ptr,
                labels_out=codes,
                arena_alloc=blocks.alloc,
                arena_free=blocks.free,
                size_if_small=True,
            )
            if out["status"] == "size":
                nbytes = out["required_bytes"]
                workspace = None  # free the undersized cached buffer first
                workspace = _alloc_workspace(nbytes, device, blocks)
                out = None
        if out is None:
            if workspace is None:
                nbytes = _ld.leiden(graph.indptr, **args)["required_bytes"]
                workspace = _alloc_workspace(nbytes, device, blocks)
            out = _ld.leiden(
                graph.indptr,
                **args,
                workspace=workspace,
                pinned=pinned.ptr,
                labels_out=codes,
                arena_alloc=blocks.alloc,
                arena_free=blocks.free,
            )
        free_arena = blocks.take_free()
    _cache_workspace(workspace)
    _cache_arena(device, free_arena)
    return _results(codes, out)


def _row_bounds(indptr: np.ndarray, n_parts: int) -> list[int]:
    """Row bounds of the partitions, balanced by stored entries.

    Every bound but n is a multiple of 32, so each word of an activity bitmap
    has one owner; a 32-row block of hubs can leave partitions empty.
    """
    n, nnz = indptr.shape[0] - 1, int(indptr[-1])
    targets = np.arange(1, n_parts, dtype=np.float64) * nnz / n_parts
    inner = -(-np.searchsorted(indptr, targets, side="left") // 32) * 32
    return [0, *np.maximum.accumulate(np.minimum(inner, n)).tolist(), n]


def _split_rows(
    graph: SimpleNamespace,
    n_parts: int,
    devices: list[int],
    *,
    owned: bool,
    check_weights: bool | None = None,
) -> SimpleNamespace | tuple[SimpleNamespace, list[dict]]:
    """The rows of each partition (`_row_bounds`) on its device (`leiden_mg`'s level 0).

    Partition p holds local-only int64 indptr offsets of length
    ``bounds[p + 1] - bounds[p] + 1`` (starting at 0), int32 indices and the
    data of its rows; it views user-owned device input on its device, else
    holds copies, so the caller can free the fixed-up graph. Partitions go
    round-robin over ``devices``. Host inputs upload (and optionally run
    ``ingest_check``) concurrently across distinct GPUs.
    """
    host = isinstance(graph.indptr, np.ndarray)
    indptr = np.asarray(graph.indptr if host else cp.asnumpy(graph.indptr), dtype=np.int64)
    n = indptr.size - 1
    bounds = _row_bounds(indptr, n_parts)
    devs = [devices[p % len(devices)] for p in range(n_parts)]
    for p in range(n_parts):
        r0, r1 = bounds[p], bounds[p + 1]
        e0, e1 = int(indptr[r0]), int(indptr[r1])
        if not 0 <= e0 <= e1 <= graph.indices.size:
            msg = "leiden: indptr must start at 0, be non-decreasing and end at nnz"
            raise ValueError(msg)

    by_device: dict[int, list[int]] = {}
    for p, device in enumerate(devs):
        by_device.setdefault(device, []).append(p)
    parallel = host and len(by_device) > 1

    caller_alloc = cp.cuda.get_allocator()

    def upload_device(device: int, part_ids: list[int]):
        out = []
        with cp.cuda.using_allocator(caller_alloc), cp.cuda.Device(device):
            for p in part_ids:
                r0, r1 = bounds[p], bounds[p + 1]
                e0, e1 = int(indptr[r0]), int(indptr[r1])
                local_ip = np.ascontiguousarray(indptr[r0 : r1 + 1] - e0, dtype=np.int64)
                offsets = cp.empty(local_ip.size, dtype=cp.int64)
                _copy_to_device(local_ip, offsets)
                target_mem_type = _cuda_memory_type(offsets)
                columns = graph.indices[e0:e1]
                if not host and columns.device.id not in devices and columns.dtype == np.int64:
                    columns = _copy_to_gpu(columns, device)
                idx = _rows_on(columns, device, view=owned, narrow_n=n, mem_type=target_mem_type)
                dat = _rows_on(graph.data[e0:e1], device, view=owned, mem_type=target_mem_type)
                chk = None
                if check_weights is not None:
                    chk = _ld.ingest_check(
                        offsets,
                        indices=idx,
                        data=dat,
                        use_weights=check_weights,
                        stream=cp.cuda.get_current_stream().ptr,
                        row_offset=r0,
                        n_vertices=n,
                    )
                out.append((p, offsets, idx, dat, chk))
            if parallel:
                cp.cuda.get_current_stream().synchronize()
        return out

    indptrs: list[cp.ndarray | None] = [None] * n_parts
    indices: list[cp.ndarray | None] = [None] * n_parts
    data: list[cp.ndarray | None] = [None] * n_parts
    checks: list[dict | None] = [None] * n_parts

    if parallel:
        with ThreadPoolExecutor(max_workers=len(by_device)) as pool:
            # map releases each future before propagating its error. Holding
            # it here would create a traceback cycle retaining all uploaded
            # arrays just when a retry needs to reclaim their memory.
            for result in pool.map(upload_device, by_device, by_device.values()):
                for p, offsets, idx, dat, chk in result:
                    indptrs[p], indices[p], data[p], checks[p] = offsets, idx, dat, chk
    else:
        for dev, pids in by_device.items():
            for p, offsets, idx, dat, chk in upload_device(dev, pids):
                indptrs[p], indices[p], data[p], checks[p] = offsets, idx, dat, chk

    parts = SimpleNamespace(bounds=bounds, devices=devs, indptrs=indptrs, indices=indices, data=data)
    if check_weights is not None:
        return parts, checks
    return parts


def _ingest_host_parts(graph, n, n_parts, devices, *, use_weights):
    # Offsets at the ends are rebased when split; interior offsets, narrowed
    # columns and weights are validated by each device's scan in parallel.
    ip = graph.indptr
    if len(ip) != n + 1 or ip[0] != 0 or ip[-1] != graph.nnz:
        msg = "leiden: indptr must start at 0, be non-decreasing and end at nnz"
        raise ValueError(msg)
    if graph.data.size != graph.nnz:
        msg = "data and indices must have equal length"
        raise ValueError(msg)
    parts, checks = _split_rows(graph, n_parts, devices, owned=False, check_weights=use_weights)
    parts.counted = [int(c["nnz_counted"]) for c in checks]
    info = _ld.merge_ingest_checks(checks)
    if (
        info["symmetric"]
        and info["canonical"]
        and not info["neg"]
        and not info["nonfinite"]
        and info["nnz_counted"] > 0
        and not _ld.verify_sym_parts(
            parts.indptrs,
            indices=parts.indices,
            data=parts.data,
            devices=parts.devices,
            bounds=parts.bounds,
            use_weights=use_weights,
            peer=_peer_copies_work(sorted(set(parts.devices))),
            validated=True,
        )
    ):
        info["symmetric"] = False
        info["flags"] = int(info["flags"]) | (1 << 3)
    return parts, info


def _cuda_memory_type(array: cp.ndarray) -> int | None:
    """CUDA pointer memory type of a non-empty CuPy array, or None if empty/null."""
    if array.size == 0 or array.data.ptr == 0:
        return None
    return cp.cuda.runtime.pointerGetAttributes(array.data.ptr).type


def _rows_on(
    array,
    device: int,
    *,
    view: bool,
    narrow_n=None,
    mem_type: int | None = None,
) -> cp.ndarray:
    """A partition's entries on its device: a view of user-owned device input there, else a copy."""
    dtype = np.int32 if narrow_n is not None else array.dtype
    if array.shape[0] == 0:  # a slice: new empty arrays report CUDA memory also under a managed allocator
        with cp.cuda.Device(device):
            return cp.empty(1, dtype=dtype)[:0]
    if isinstance(array, np.ndarray):
        with cp.cuda.Device(device):
            if array.dtype != dtype or array.nbytes >= 1 << 20:
                result = cp.empty(array.size, dtype=dtype)
                _copy_to_device(array, result, narrow_n=narrow_n if array.dtype != dtype else None)
                return result
            return cp.asarray(np.ascontiguousarray(array, dtype=dtype))
    with cp.cuda.Device(array.device.id):
        if array.dtype != dtype:
            array, view = array.astype(dtype), True  # a fresh copy
        if array.device.id == device:
            if view and (mem_type is None or _cuda_memory_type(array) == mem_type):
                return array
            return array.copy()
    return _copy_to_gpu(array, device)


@_cuda_memory_errors()
def _leiden_partitioned(
    parts: SimpleNamespace,
    info: dict,
    *,
    n: int,
    use_weights: bool,
    resolutions: list[float],
    seeds: list[int],
    n_iterations: int,
    membership: cp.ndarray | None,
) -> list[SimpleNamespace]:
    """Every resolution in one `_leiden_cuda.leiden_mg` call over the partitions of `_split_rows`."""
    root = parts.devices[0]
    if membership is not None and membership.device.id != root:
        membership = _copy_to_gpu(membership, root)
    input_arrays = (*parts.indptrs, *parts.indices, *parts.data)
    if membership is not None:
        input_arrays = (*input_arrays, membership)
    kinds = {_memory_kind(a) for a in input_arrays}
    if len(kinds) > 1:
        msg = "multi_gpu needs one kind of memory on all its GPUs, e.g. RMM managed memory on each: rmm.reinitialize(managed_memory=True, devices=[0, 1])."
        raise ValueError(msg)
    kind = next(iter(kinds))
    peer = _peer_copies_work(sorted(set(parts.devices)))
    args = {
        "indices": parts.indices,
        "data": parts.data,
        "devices": parts.devices,
        "bounds": parts.bounds,
        "use_weights": use_weights,
        "check": info,
        "peer": peer,
        "resolutions": [float(res) for res in resolutions],
        "seeds": seeds,
        "n_iterations": int(n_iterations),
        "initial_membership": membership,
        "validated": True,
    }

    sizes = _ld.leiden_mg(parts.indptrs, **args, workspaces=[])["required_bytes"]
    key = tuple(parts.devices)
    workspaces = _allocate_mg_workspaces(key, parts.devices, sizes, kind)
    if any(_memory_kind(w) != kind for w in workspaces):
        msg = "multi_gpu needs one kind of memory on all its GPUs, e.g. RMM managed memory on each: rmm.reinitialize(managed_memory=True, devices=[0, 1])."
        raise ValueError(msg)
    cached_arena = _pop_cached_mg_arena(key, kind)
    codes = _host_labels((len(resolutions), n))
    # leiden_mg runs on its own streams: the inputs and buffers must be ready
    for device in {*parts.devices, cp.cuda.Device().id}:
        with cp.cuda.Device(device):
            cp.cuda.get_current_stream().synchronize()
    for low_memory in (False, True):
        try:
            with (
                _cuda_memory_errors(),
                _ArenaBlocks(cached_arena, ready=True, tight=low_memory, evict_mg_pool=False) as blocks,
            ):
                out = _ld.leiden_mg(
                    parts.indptrs,
                    **args,
                    workspaces=workspaces,
                    labels_out=codes,
                    arena_alloc=blocks.alloc,
                    arena_free=blocks.free,
                    low_memory=low_memory,
                )
                free_arena = blocks.take_free()
            break
        except MemoryError as err:
            cached_arena = []
            if low_memory:
                raise
            # The driver synchronizes on failure. Drop the failed arena, evict
            # idle caches (including idle native MgResourcePool entries), and
            # reuse the fixed workspaces and seeds for the two-pass contraction.
            traceback.clear_frames(err.__traceback__)
            for device in set(parts.devices):
                _evict_device_caches(device, mg_pool=True, idle_only=True)
                with cp.cuda.Device(device):
                    cp.get_default_memory_pool().free_all_blocks()
    _cache_mg_workspaces(key, workspaces)
    _cache_mg_arena(key, free_arena)
    return _results(codes, out)


def _results(codes, out):
    return [
        SimpleNamespace(membership=c, modularity=float(q), n_clusters=int(k))
        for c, q, k in zip(codes, out["modularity"], out["n_clusters"], strict=True)
    ]


def _input_device(adjacency) -> int | None:
    """The GPU that device input (CuPy / cupyx) lives on; None for host input."""
    if isinstance(adjacency, cp.ndarray):
        return adjacency.device.id
    if cpx_sparse.issparse(adjacency):
        data = getattr(adjacency, "data", None)
        return data.device.id if isinstance(data, cp.ndarray) else None
    return None


def _is_aligned_contiguous_cupy(arr: cp.ndarray) -> bool:
    """True if ``arr`` is C-contiguous and naturally aligned for its dtype."""
    return arr.flags.c_contiguous and (arr.size == 0 or arr.data.ptr % arr.dtype.itemsize == 0)


def _as_aligned_contiguous_cupy(arr: cp.ndarray) -> cp.ndarray:
    """Return a C-contiguous, dtype-aligned CuPy array on ``arr.device`` without misaligned typed reads."""
    itemsize = arr.dtype.itemsize
    if arr.flags.c_contiguous and (arr.size == 0 or arr.data.ptr % itemsize == 0):
        return arr
    with cp.cuda.Device(arr.device.id):
        if arr.size == 0:
            return cp.empty(arr.shape, dtype=arr.dtype)
        if arr.data.ptr % itemsize == 0 and all(s % itemsize == 0 for s in arr.strides):
            return cp.ascontiguousarray(arr)
        if arr.flags.c_contiguous:
            out_bytes = cp.empty(arr.nbytes, dtype=cp.uint8)
            cp.cuda.runtime.memcpyAsync(
                out_bytes.data.ptr,
                arr.data.ptr,
                arr.nbytes,
                cp.cuda.runtime.memcpyDeviceToDevice,
                cp.cuda.get_current_stream().ptr,
            )
            return out_bytes.view(arr.dtype).reshape(arr.shape)
        byte_view = cp.ndarray(
            (*arr.shape, itemsize),
            dtype=cp.uint8,
            memptr=arr.data,
            strides=(*arr.strides, 1),
        )
        return cp.ascontiguousarray(byte_view).view(arr.dtype).reshape(arr.shape)


def _check_csr_storage(csr):
    indptr, indices, data = csr.indptr, csr.indices, csr.data
    is_gpu = cpx_sparse.issparse(csr)
    if is_gpu:
        if not all(isinstance(a, cp.ndarray) for a in (indptr, indices, data)):
            msg = "leiden: GPU sparse arrays must be CuPy arrays"
            raise ValueError(msg)
        dev = data.device.id
        if indptr.device.id != dev or indices.device.id != dev:
            msg = "leiden: sparse matrix arrays must reside on the same device"
            raise ValueError(msg)
    if indptr.ndim != 1 or indices.ndim != 1 or data.ndim != 1:
        msg = "leiden: sparse indptr, indices, and data must be 1-D"
        raise ValueError(msg)
    if data.size != indices.size:
        msg = "data and indices must have equal length"
        raise ValueError(msg)
    if indptr.dtype not in (np.int32, np.int64) or indices.dtype not in (np.int32, np.int64):
        msg = "leiden: indptr and indices must have int32 or int64 dtype"
        raise ValueError(msg)
    if data.dtype.kind not in "biuf":
        msg = "leiden: sparse data must have real numeric or boolean dtype"
        raise ValueError(msg)
    if indptr.shape != (csr.shape[0] + 1,):
        msg = "leiden: indptr must end at nnz and have n + 1 entries"
        raise ValueError(msg)
    ctx = cp.cuda.Device(data.device.id) if is_gpu else nullcontext()
    with ctx:
        if is_gpu:
            indptr = _as_aligned_contiguous_cupy(indptr)
        if int(indptr[-1]) != indices.size:
            msg = "leiden: indptr must end at nnz"
            raise ValueError(msg)


def _validate_compressed_sparse(mat) -> None:
    """Validate CSR/CSC backing arrays before SciPy/CuPy conversion or slicing."""
    if len(mat.shape) != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 0:
        msg = f"adjacency must be square, but has shape {mat.shape}."
        raise ValueError(msg)
    major, minor = (mat.shape[0], mat.shape[1]) if mat.format == "csr" else (mat.shape[1], mat.shape[0])
    indptr, indices, data = mat.indptr, mat.indices, mat.data
    is_gpu = cpx_sparse.issparse(mat)
    if is_gpu:
        if not all(isinstance(a, cp.ndarray) for a in (indptr, indices, data)):
            msg = "leiden: GPU sparse arrays must be CuPy arrays"
            raise ValueError(msg)
        dev = data.device.id
        if indptr.device.id != dev or indices.device.id != dev:
            msg = "leiden: sparse matrix arrays must reside on the same device"
            raise ValueError(msg)
    if indptr.ndim != 1 or indices.ndim != 1 or data.ndim != 1:
        msg = "leiden: sparse indptr, indices, and data must be 1-D"
        raise ValueError(msg)
    if indptr.shape != (major + 1,):
        msg = "leiden: indptr must end at nnz and have n + 1 entries"
        raise ValueError(msg)
    if data.size != indices.size:
        msg = "data and indices must have equal length"
        raise ValueError(msg)
    if indptr.dtype not in (np.int32, np.int64) or indices.dtype not in (np.int32, np.int64):
        msg = "leiden: indptr and indices must have int32 or int64 dtype"
        raise ValueError(msg)
    if data.dtype.kind not in "biuf":
        msg = "leiden: sparse data must have real numeric or boolean dtype"
        raise ValueError(msg)
    xp = cp if is_gpu else np
    ctx = cp.cuda.Device(data.device.id) if is_gpu else nullcontext()
    nnz = int(indices.size)
    with ctx:
        if is_gpu:
            indptr = _as_aligned_contiguous_cupy(indptr)
            indices = _as_aligned_contiguous_cupy(indices)
        if int(indptr[0]) != 0 or int(indptr[-1]) != nnz:
            msg = "leiden: indptr must start at 0, be non-decreasing and end at nnz"
            raise ValueError(msg)
        if indptr.size > 1 and bool(xp.any(indptr[1:] < indptr[:-1])):
            msg = "leiden: indptr must start at 0, be non-decreasing and end at nnz"
            raise ValueError(msg)
        if nnz > 0 and (minor == 0 or int(indices.min()) < 0 or int(indices.max()) >= minor):
            msg = "leiden: index out of range [0, n)"
            raise ValueError(msg)


def _target_float_dtype(dtype, *, use_weights: bool, xp):
    """Choose float64 for integer weights that float32 cannot represent exactly."""
    dtype = np.dtype(dtype)
    if use_weights and dtype.kind in ("i", "u") and not np.can_cast(dtype, np.float32):
        return xp.float64
    return xp.float32


def _as_contiguous_cupy_sparse(mat, *, match_index_dtype: bool = False, use_weights: bool = True):
    """Ensure a CuPy CSR/CSC matrix has aligned, C-contiguous backing arrays on its owning device."""
    with cp.cuda.Device(mat.data.device.id):
        data = _as_aligned_contiguous_cupy(mat.data)
        if data.dtype not in (cp.float32, cp.float64):
            data = data.astype(_target_float_dtype(data.dtype, use_weights=use_weights, xp=cp))
        indices = _as_aligned_contiguous_cupy(mat.indices)
        indptr = _as_aligned_contiguous_cupy(mat.indptr)
        if match_index_dtype and indptr.dtype != indices.dtype:
            indices = cp.ascontiguousarray(indices, dtype=cp.int64)
            indptr = cp.ascontiguousarray(indptr, dtype=cp.int64)
        if data is mat.data and indices is mat.indices and indptr is mat.indptr:
            return mat
        cls = type(mat)
        if hasattr(cls, "_from_parts") and indptr.dtype == indices.dtype:
            return cls._from_parts(data, indices, indptr, mat.shape)
        out = cls((data, indices, indptr), shape=mat.shape)
        if out.indptr.dtype != indptr.dtype or out.indices.dtype != indices.dtype:
            out.indptr = indptr
            out.indices = indices
        return out


def _as_csr(adjacency, *, use_weights: bool = True):
    """CSR with float weights, kept on the host or device it lives on."""
    if isinstance(adjacency, DaskArray):
        msg = "flavor='rsc' does not support Dask arrays as adjacency input."
        raise TypeError(msg)
    if cpx_sparse.issparse(adjacency) or sparse.issparse(adjacency):
        if adjacency.format not in ("csr", "csc"):
            msg = f"flavor='rsc' only supports CSR and CSC sparse matrices, got '{adjacency.format}'."
            raise ValueError(msg)
        if adjacency.format == "csc":
            _validate_compressed_sparse(adjacency)
            if cpx_sparse.issparse(adjacency):
                with cp.cuda.Device(adjacency.data.device.id):
                    csr = _as_contiguous_cupy_sparse(adjacency, match_index_dtype=True, use_weights=use_weights).tocsr()
            else:
                csr = adjacency.tocsr()
        else:
            csr = adjacency
    elif isinstance(adjacency, cp.ndarray):
        adjacency = _as_aligned_contiguous_cupy(adjacency)
        csr = cpx_sparse.csr_matrix(
            adjacency
            if adjacency.dtype.kind in "fc"
            else adjacency.astype(_target_float_dtype(adjacency.dtype, use_weights=use_weights, xp=cp))
        )
    else:
        csr = sparse.csr_matrix(np.asarray(adjacency))
    if len(csr.shape) != 2 or csr.shape[0] != csr.shape[1]:
        msg = f"adjacency must be square, but has shape {csr.shape}."
        raise ValueError(msg)
    _check_csr_storage(csr)
    if cpx_sparse.issparse(csr) and (
        csr.dtype not in (np.float32, np.float64)
        or not (
            _is_aligned_contiguous_cupy(csr.indptr)
            and _is_aligned_contiguous_cupy(csr.indices)
            and _is_aligned_contiguous_cupy(csr.data)
        )
    ):
        csr = _as_contiguous_cupy_sparse(csr, match_index_dtype=True, use_weights=use_weights)
    if not csr.indices.size and (csr.data.size or csr.indptr.any()):
        msg = "leiden: an empty CSR must have no stored entries and an all-zero indptr"
        raise ValueError(msg)
    if csr.dtype not in (np.float32, np.float64):
        data = csr.data
        if data.dtype.kind == "f" and data.dtype.itemsize > 4:
            if use_weights:
                if np.any(~np.isfinite(data)) or np.any(data < 0):
                    msg = "adjacency weights must be finite and non-negative."
                    raise ValueError(msg)
                with np.errstate(over="ignore", under="ignore"):
                    cast_data = data.astype(np.float64)
                if np.any((data > 0) & (cast_data == 0)):
                    msg = (
                        "Extended-precision graph weights underflowed to zero when "
                        "converted to float64 (outside float64 range)."
                    )
                    raise ValueError(msg)
                if np.any(~np.isfinite(cast_data)):
                    msg = "Extended-precision graph weights overflowed float64 range when converted to float64."
                    raise ValueError(msg)
                data = cast_data
            else:
                data = (data != 0).astype(np.float32)
        else:
            data = data.astype(_target_float_dtype(data.dtype, use_weights=use_weights, xp=np))
        # Sparse astype may coalesce duplicates before we validate or count them.
        csr = type(csr)((data, csr.indices, csr.indptr), shape=csr.shape)
    return csr


def _ingest(csr, *, use_weights: bool, host_input: bool, split=None, read_only: bool = False):
    """Check the input natively and fix it up (before sizing the workspace).

    Returns the arrays the driver reads, their global ingest check and
    the weight mode. With ``split``, row owners validate host input directly
    and replica-eligible graphs stay on the host until their single-GPU run.
    """
    n = csr.shape[0]
    if cpx_sparse.issparse(csr):
        arrays = (csr.indptr, csr.indices, csr.data)
        # Each binding takes contiguous arrays of a single memory kind.
        if read_only:
            kind = _memory_kind(csr.indptr)
            if not all(_is_aligned_contiguous_cupy(a) and _memory_kind(a) == kind for a in arrays):
                return None, None, use_weights
        else:
            kind = _current_memory_kind()
            if kind is None:
                kind = (
                    _memory_kind(arrays[0])
                    if isinstance(arrays[0], cp.ndarray)
                    else _memory_kind(cp.empty(1, dtype=cp.uint8))
                )
        arrays = tuple(
            a
            if _is_aligned_contiguous_cupy(a) and _memory_kind(a) == kind
            else _as_aligned_contiguous_cupy(a).copy(order="C")
            for a in arrays
        )
        graph = SimpleNamespace(indptr=arrays[0], indices=arrays[1], data=arrays[2], host=False)
    elif host_input or split is not None:
        graph = SimpleNamespace(
            indptr=np.require(csr.indptr, requirements=("C", "A")),
            indices=np.require(csr.indices, requirements=("C", "A")),
            data=np.require(csr.data, requirements=("C", "A")),
            host=True,
        )
    else:
        graph = _to_device(csr)
    with _lease_pinned(cp.cuda.Device().id) as pinned:
        fixed = set()
        asymmetric_underflow = False
        while True:
            graph.nnz = int(graph.indices.shape[0])
            parts = None
            if split is None:
                info = _ld.ingest_check(
                    graph.indptr,
                    indices=graph.indices,
                    data=graph.data,
                    use_weights=use_weights,
                    pinned=pinned.ptr,
                    stream=cp.cuda.get_current_stream().ptr,
                )
            else:
                parts, info = _ingest_host_parts(graph, n, *split, use_weights=use_weights)
            if info["neg"] or info["nonfinite"]:
                msg = "adjacency weights must be finite and non-negative."
                raise ValueError(msg)
            problem = next((p for p in ("canonical", "symmetric") if not info[p]), None)
            if problem is None and asymmetric_underflow:
                problem = "symmetric"
            if problem is None:
                counted = info["nnz_counted"]
                cap = 4 if _MAX_REPLICAS is None else _MAX_REPLICAS
                if parts is not None and _ld.n_replicas(counted, n, cap) == 1:
                    return parts, info, use_weights
                if 0 < counted < graph.nnz and _ld.n_replicas(graph.nnz, n, cap) < _ld.n_replicas(counted, n, cap):
                    if read_only:
                        return None, info, use_weights
                    graph = _drop_ignored_entries(graph, counted)
                    continue
                return graph, info, use_weights
            if read_only:
                return None, info, use_weights
            if problem in fixed:  # each fix-up runs at most once
                msg = f"The adjacency is still not {problem} after fixing it."
                raise RuntimeError(msg)
            fixed.add(problem)
            units = not use_weights
            if not use_weights:
                # Duplicates and A + A.T must add up unit weights (multiplicities),
                # so the fix-ups and the driver read the unit values as weights.
                graph.data = _nonzero_mask(graph.data).astype(np.float32)
                use_weights = True
            if problem == "canonical":
                # Strip ignored diagonal/zero entries after validation so
                # duplicate large self-loops cannot overflow fp64 sums.
                if parts is None:
                    if info["nnz_counted"] < graph.nnz:
                        graph = _drop_ignored_entries(graph, info["nnz_counted"])
                        graph.nnz = int(graph.indices.shape[0])
                    if graph.nnz:
                        graph, asymmetric_underflow = _canonicalize(graph, info["wmax"], pinned_ptr=pinned.ptr)
                else:
                    graph, asymmetric_underflow = _canonicalize_host_parts(
                        graph,
                        parts,
                        n,
                        units=units,
                        drop_ignored=info["nnz_counted"] < graph.nnz,
                        max_weight=info["wmax"],
                    )
            else:
                asymmetric_underflow = False
                msg = "adjacency is not symmetric; clustering A + A.T instead."
                warnings.warn(msg, UserWarning, skip_file_prefixes=_SKIP)
                # Strip ignored diagonal/zero entries after validation so large
                # self-loops cannot overflow A + A.T.
                if info["nnz_counted"] < graph.nnz:
                    graph = _drop_ignored_entries(graph, info["nnz_counted"])
                    graph.nnz = int(graph.indices.shape[0])
                graph = _symmetrize(graph, n, info["wmax"])
            del parts


def _nonzero_mask(data: np.ndarray | cp.ndarray) -> np.ndarray | cp.ndarray:
    """True for every IEEE-754 nonzero float, preserving FP32 subnormals on GPU."""
    xp = np if isinstance(data, np.ndarray) else cp
    if data.dtype == np.float32:
        return (data.view(xp.uint32) & np.uint32(0x7FFFFFFF)) != 0
    if data.dtype == np.float64:
        return (data.view(xp.uint64) & np.uint64(0x7FFFFFFFFFFFFFFF)) != 0
    return data != 0


def _drop_ignored_entries(graph: SimpleNamespace, counted: int, *, row_offset: int = 0) -> SimpleNamespace:
    """Strip ignored diagonal and zero entries in bounded chunks."""
    xp = np if graph.host else cp
    n = graph.indptr.shape[0] - 1
    indptr = xp.zeros(n + 1, dtype=graph.indptr.dtype)
    indices = xp.empty(counted, dtype=graph.indices.dtype)
    data = xp.empty(counted, dtype=graph.data.dtype)
    if counted:
        # Filter inside <= 2**20-element chunks so CuPy's int32 boolean-mask
        # count cannot overflow at nnz >= 2**31 and no full-length index vector
        # is retained.
        step = 1 << 20
        pos = 0
        for i in range(0, graph.nnz, step):
            end = min(i + step, graph.nnz)
            data_chunk = graph.data[i:end]
            nz = xp.flatnonzero(_nonzero_mask(data_chunk))
            if nz.size:
                rows = xp.searchsorted(graph.indptr, nz + i, side="right") - 1
                cols = graph.indices[i:end][nz]
                mask = cols != rows + row_offset
                kept_cols = cols[mask]
                if kept_cols.size:
                    kept_rows = rows[mask]
                    k = int(kept_cols.size)
                    indices[pos : pos + k] = kept_cols
                    data[pos : pos + k] = data_chunk[nz[mask]]
                    # `kept_rows` is monotonically non-decreasing; count occupied runs
                    # in O(k) scratch without allocating an O(n) bincount buffer.
                    change = xp.flatnonzero(kept_rows[1:] != kept_rows[:-1]) + 1
                    starts = xp.empty(change.size + 1, dtype=xp.int64)
                    starts[0] = 0
                    starts[1:] = change
                    ends = xp.empty_like(starts)
                    ends[:-1] = change
                    ends[-1] = k
                    indptr[kept_rows[starts] + 1] += (ends - starts).astype(indptr.dtype, copy=False)
                    pos += k
        if pos != counted:
            msg = f"leiden: expected {counted} counted entries, got {pos}"
            raise RuntimeError(msg)
        xp.cumsum(indptr, out=indptr)
    return SimpleNamespace(
        indptr=indptr,
        indices=indices,
        data=data,
        host=graph.host,
    )


def _to_device(csr) -> SimpleNamespace:
    """Copy host input to the device (GPUs that cannot read it in place).

    int64 column indices are narrowed to int32 on the device chunk by chunk;
    values outside ``[0, n)`` become -1, which `_ld.ingest_check` rejects.
    """
    narrow = csr.indices.dtype == np.int64
    indices = cp.empty(csr.indices.shape[0], dtype=cp.int32 if narrow else csr.indices.dtype)
    data = cp.empty(csr.data.shape[0], dtype=csr.data.dtype)
    _copy_to_device(csr.indices, indices, narrow_n=csr.shape[0] if narrow else None)
    _copy_to_device(csr.data, data)
    return SimpleNamespace(indptr=cp.asarray(csr.indptr), indices=indices, data=data, host=False)


def _copy_to_device(src: np.ndarray, dst: cp.ndarray, *, narrow_n=None) -> None:
    """Copy ``src`` into ``dst`` through two pinned buffers.

    The copies overlap. With ``narrow_n``, the int64 ``src`` is narrowed into the int32 ``dst``.
    """
    stream = cp.cuda.get_current_stream()
    src = np.ascontiguousarray(src)
    count = src.shape[0]
    step = max(1, min(count, _H2D_CHUNK_BYTES // src.itemsize))
    n_buffers = min(2, -(-count // step))
    pinned = [cp.cuda.alloc_pinned_memory(step * src.itemsize) for _ in range(n_buffers)]
    staging = [cp.empty(step, dtype=src.dtype) for _ in range(n_buffers)] if narrow_n is not None else None
    copied = [None] * n_buffers  # event: the copy out of pinned[b] is done
    try:
        for i, lo in enumerate(range(0, count, step)):
            hi, b = min(lo + step, count), i % n_buffers
            if copied[b] is not None:
                copied[b].synchronize()
            host = np.frombuffer(pinned[b], dtype=src.dtype, count=hi - lo)
            host[...] = src[lo:hi]
            target = dst[lo:hi] if staging is None else staging[b][: hi - lo]
            cp.cuda.runtime.memcpyAsync(
                target.data.ptr,
                host.ctypes.data,
                host.nbytes,
                cp.cuda.runtime.memcpyHostToDevice,
                stream.ptr,
            )
            if staging is not None:
                _ld.narrow_indices(target, dst=dst[lo:hi], n=narrow_n, stream=stream.ptr)
            copied[b] = stream.record()
    finally:
        stream.synchronize()


def _canonicalize_host_parts(
    graph, parts, n, *, units, drop_ignored: bool = False, max_weight: float = 0.0
) -> tuple[SimpleNamespace, bool]:
    """Sort each owner's rows on its GPU and join them on the host for the next global check."""
    scale = None
    lossy_threshold = 0.0
    has_lossy = False
    if (
        not units
        and graph.data.dtype == np.float64
        and graph.nnz > 1
        and max_weight >= np.finfo(np.float64).max / (4.0 * graph.nnz)
    ):
        shift = int(graph.nnz).bit_length() + 2
        scale = float(np.ldexp(1.0, -shift))
        lossy_threshold = float(np.ldexp(np.finfo(np.float64).tiny, shift))
        for p, device in enumerate(parts.devices):
            with cp.cuda.Device(device):
                d = parts.data[p]
                if d.size and bool(cp.any((d > 0.0) & (d < lossy_threshold))):
                    has_lossy = True
                    break
    ip = np.empty(n + 1, dtype=np.int64)
    indices = np.empty(graph.nnz, dtype=np.int32)
    data = np.empty(graph.nnz, dtype=graph.data.dtype)
    s_data = np.empty(graph.nnz, dtype=np.float64) if has_lossy else None
    total = 0
    for p, device in enumerate(parts.devices):
        r0, r1 = parts.bounds[p : p + 2]
        e0, e1 = graph.indptr[[r0, r1]]
        local = SimpleNamespace(indptr=parts.indptrs[p], indices=parts.indices[p], nnz=e1 - e0, host=False)
        s_vals = None
        with cp.cuda.Device(device):
            try:
                with _cuda_memory_errors():
                    local.data = _nonzero_mask(parts.data[p]).astype(cp.float32) if units else parts.data[p]
                    if drop_ignored and local.nnz:
                        local = _drop_ignored_entries(local, parts.counted[p], row_offset=r0)
                        local.nnz = int(local.indices.shape[0])
                    if not local.nnz:
                        result = local
                        if has_lossy:
                            s_vals = np.empty(0, dtype=np.float64)
                    elif scale is not None and local.data.dtype == np.float64:
                        stream = cp.cuda.get_current_stream().ptr
                        eff_lossy = lossy_threshold if has_lossy else 0.0
                        res = _ld.canonicalize(
                            local.indptr,
                            indices=local.indices,
                            data=local.data,
                            scale=scale,
                            lossy_threshold=eff_lossy,
                            stream=stream,
                        )
                        if has_lossy:
                            indptr_p, indices_p, out_data, s_vals = res
                        else:
                            indptr_p, indices_p, out_data = res
                        result = SimpleNamespace(indptr=indptr_p, indices=indices_p, data=out_data, host=False)
                    else:
                        result = _canonicalize(local)[0]
            except MemoryError:
                # A long row can require more sort scratch than the owner's free memory.
                local = SimpleNamespace(
                    indptr=graph.indptr[r0 : r1 + 1] - e0,
                    indices=graph.indices[e0:e1],
                    data=graph.data[e0:e1],
                    nnz=e1 - e0,
                    host=True,
                )
                if drop_ignored and local.nnz:
                    local = _drop_ignored_entries(local, parts.counted[p], row_offset=r0)
                    local.nnz = int(local.indices.shape[0])
                if local.nnz:
                    result, s_vals = _canonicalize_host(
                        local, n, scale=scale, lossy_threshold=lossy_threshold, has_lossy=has_lossy
                    )
                else:
                    result = local
                    if has_lossy:
                        s_vals = np.empty(0, dtype=np.float64)
            end = total + result.indices.size
            np.add(cp.asnumpy(result.indptr), total, dtype=np.int64, out=ip[r0 : r1 + 1])
            indices[total:end] = cp.asnumpy(result.indices)
            if result.data.dtype == np.float64 and data.dtype == np.float32:
                wide = np.empty(end + (graph.nnz - int(e1)), dtype=np.float64)
                wide[:total] = data[:total]
                data = wide
            data[total:end] = cp.asnumpy(result.data)
            if s_data is not None:
                s_data[total:end] = cp.asnumpy(s_vals)
            total = end
            del result, local, s_vals
    out_graph = SimpleNamespace(indptr=ip, indices=indices[:total], data=data[:total], host=True)
    asymmetric_underflow = False
    if s_data is not None and total > 0:
        small_graph = SimpleNamespace(
            indptr=ip,
            indices=indices[:total],
            data=s_data[:total],
            nnz=total,
            host=True,
        )
        _, small_info = _ingest_host_parts(
            small_graph,
            n,
            len(parts.devices),
            parts.devices,
            use_weights=True,
        )
        asymmetric_underflow = not small_info["symmetric"]
    return out_graph, asymmetric_underflow


def _canonicalize_host(
    graph,
    n_cols,
    *,
    scale: float | None = None,
    lossy_threshold: float = 0.0,
    has_lossy: bool = False,
) -> tuple[SimpleNamespace, np.ndarray | None]:
    """Stable column order and sequential fp64 duplicate sums without a whole-graph device allocation."""
    n_rows = len(graph.indptr) - 1
    rows = np.repeat(np.arange(n_rows, dtype=np.int32), np.diff(graph.indptr))
    order = np.lexsort((graph.indices, rows))
    cols_sorted = graph.indices[order]
    raw_data = graph.data[order]
    if scale is not None and raw_data.dtype == np.float64:
        a = sparse.csr_matrix(
            (raw_data.copy(), cols_sorted.copy(), graph.indptr.copy()),
            shape=(n_rows, n_cols),
        )
        a.has_sorted_indices = True
        a.sum_duplicates()
        unscaled = a.data
        inf_mask = np.isinf(unscaled)
        min_pos = float(np.nextafter(0.0, 1.0))
        scaled = np.where(unscaled > 0.0, np.maximum(unscaled * scale, min_pos), 0.0)
        if np.any(inf_mask):
            b = sparse.csr_matrix(
                (raw_data * scale, cols_sorted, graph.indptr.copy()),
                shape=(n_rows, n_cols),
            )
            b.has_sorted_indices = True
            b.sum_duplicates()
            out_data = np.where(inf_mask, b.data, scaled)
        else:
            out_data = scaled
        s_vals = np.where((~inf_mask) & (unscaled < 2.0 * lossy_threshold), unscaled, 0.0) if has_lossy else None
        return SimpleNamespace(indptr=a.indptr, indices=a.indices, data=out_data, host=True), s_vals
    a = sparse.csr_matrix(
        (raw_data, cols_sorted, graph.indptr.copy()),
        shape=(n_rows, n_cols),
    )
    a.has_sorted_indices = True
    if not a.has_canonical_format:
        a.data = a.data.astype(np.float64, copy=False)
        a.sum_duplicates()
        if graph.data.dtype == np.float32:
            with np.errstate(over="ignore"):
                compact = a.data.astype(np.float32)
            if np.array_equal(compact, a.data):
                a.data = compact
    return SimpleNamespace(indptr=a.indptr, indices=a.indices, data=a.data, host=True), None


def _canonicalize(
    graph: SimpleNamespace,
    max_weight: float = 0.0,
    *,
    pinned_ptr: int = 0,
) -> tuple[SimpleNamespace, bool]:
    """Sort rows and sum duplicates (fp64, stored order) on the device."""
    stream = cp.cuda.get_current_stream().ptr
    indptr_in = cp.asarray(graph.indptr)
    indices_in = cp.asarray(graph.indices)
    raw_data = cp.asarray(graph.data)
    eff_scale = 1.0
    lossy_threshold = 0.0
    if raw_data.dtype == np.float64 and graph.nnz > 1 and max_weight >= np.finfo(np.float64).max / (4.0 * graph.nnz):
        # Power-of-two scaling with conservative headroom keeps counted FP64
        # duplicate sums finite under sequential rounding without altering
        # modularity or fixed-point quantization.
        shift = int(graph.nnz).bit_length() + 2
        eff_scale = float(np.ldexp(1.0, -shift))
        candidate = float(np.ldexp(np.finfo(np.float64).tiny, shift))
        if bool(cp.any((raw_data > 0.0) & (raw_data < candidate))):
            lossy_threshold = candidate
    res = _ld.canonicalize(
        indptr_in,
        indices=indices_in,
        data=raw_data,
        scale=eff_scale,
        lossy_threshold=lossy_threshold,
        stream=stream,
    )
    if lossy_threshold > 0.0:
        indptr, indices, out_data, small_vals = res
        small_info = _ld.ingest_check(
            indptr,
            indices=indices,
            data=small_vals,
            use_weights=True,
            pinned=pinned_ptr,
            stream=stream,
        )
        asymmetric_underflow = not small_info["symmetric"]
    else:
        indptr, indices, out_data = res
        asymmetric_underflow = False
    return SimpleNamespace(indptr=indptr, indices=indices, data=out_data, host=False), asymmetric_underflow


def _symmetrize(graph: SimpleNamespace, n: int, max_weight: float) -> SimpleNamespace:
    """A + A.T (two-operand sums: deterministic) on the device, or on the host for host input and graphs too large for cupyx."""
    host = graph.host or 2 * graph.nnz >= 2**31  # cupyx indexes up to 2 * nnz entries with int32
    if host:
        xp, sp = np, sparse
        data, indices, indptr = (cp.asnumpy(a) for a in (graph.data, graph.indices, graph.indptr))
    else:
        xp, sp = cp, cpx_sparse
        data = graph.data
        indices, indptr = (x.astype(cp.int32, copy=False) for x in (graph.indices, graph.indptr))
    if data.dtype == np.float32:
        if max_weight > np.finfo(np.float32).max / 2:
            data = data.astype(np.float64)
    elif data.dtype == np.float64 and max_weight > np.finfo(np.float64).max / 2:
        # Halving keeps reciprocal sums finite and preserves modularity and
        # power-of-two fixed-point quantization (shifting s0 by +1).
        min_pos = float(np.nextafter(0.0, 1.0))
        data = xp.maximum(data * 0.5, min_pos)
    a = sp.csr_matrix((data, indices, indptr), shape=(n, n))
    a = (a + a.T).tocsr()
    if host and not graph.host:
        return _to_device(a)
    return SimpleNamespace(
        indptr=xp.ascontiguousarray(a.indptr),
        indices=xp.ascontiguousarray(a.indices),
        data=xp.ascontiguousarray(a.data),
        host=graph.host,
    )


# One workspace buffer per device, kept between calls. Under an allocator that
# does not pool (rsc's default), every workspace costs a cudaMalloc and a
# cudaFree (on the GB10 about 50 ms per GB). A call takes the cached buffer if
# it is large enough and leaves its own if it is at most
# `_WORKSPACE_CACHE_BYTES` and 1/16 of the device memory. The driver never
# reads workspace bytes the call has not written, so reuse cannot change a
# result.
_WORKSPACE_CACHE: dict[int, cp.ndarray] = {}
_ARENA_CACHE: dict[int, list[cp.ndarray]] = {}
_MG_WORKSPACE_CACHE: dict[tuple[int, ...], list[cp.ndarray]] = {}
_MG_ARENA_CACHE: dict[tuple[int, ...], list[cp.ndarray]] = {}
_CACHE_LOCK = RLock()
_PINNED_CACHE: dict[int, list[cp.cuda.PinnedMemoryPointer]] = {}
_PINNED_LOCK = Lock()
_TOTAL_MEM: dict[int, int] = {}
_READS_HOST_MEM: dict[int, bool] = {}
_MAX_ARENA_CACHE_BLOCKS = 16


def _has_cached_device_mem(device: int, *, mg_pool: bool = True) -> bool:
    with _CACHE_LOCK:
        has_py = (
            device in _WORKSPACE_CACHE
            or device in _ARENA_CACHE
            or any(device in key for key in _MG_WORKSPACE_CACHE)
            or any(device in key for key in _MG_ARENA_CACHE)
        )
    return has_py or (mg_pool and _ld is not None and hasattr(_ld, "has_mg_cache") and _ld.has_mg_cache(device))


def _evict_device_caches(device: int, *, mg_pool: bool = True, idle_only: bool = False) -> bool:
    with _CACHE_LOCK:
        evicted = _WORKSPACE_CACHE.pop(device, None) is not None
        evicted = bool(_ARENA_CACHE.pop(device, None)) or evicted
        for key in [k for k in _MG_WORKSPACE_CACHE if device in k]:
            if _MG_WORKSPACE_CACHE.pop(key, None) is not None:
                evicted = True
        for key in [k for k in _MG_ARENA_CACHE if device in k]:
            if _MG_ARENA_CACHE.pop(key, None):
                evicted = True
    if mg_pool and _ld is not None:
        if idle_only and hasattr(_ld, "clear_idle_mg_cache"):
            if _ld.clear_idle_mg_cache(device):
                evicted = True
        elif hasattr(_ld, "clear_mg_cache"):
            if hasattr(_ld, "has_mg_cache") and _ld.has_mg_cache(device):
                evicted = True
            _ld.clear_mg_cache(device)
    return evicted


def _clear_device_caches() -> None:
    with _CACHE_LOCK:
        _WORKSPACE_CACHE.clear()
        _ARENA_CACHE.clear()
        _MG_WORKSPACE_CACHE.clear()
        _MG_ARENA_CACHE.clear()
    if _ld is not None and hasattr(_ld, "clear_mg_cache"):
        _ld.clear_mg_cache()


def _clear_all_caches() -> None:
    _clear_device_caches()
    with _PINNED_LOCK:
        _PINNED_CACHE.clear()


atexit.register(_clear_all_caches)
with suppress(ImportError):
    from rmm import register_reinitialize_hook

    register_reinitialize_hook(_clear_device_caches)


def _device_total_mem(device: int) -> int:
    total = _TOTAL_MEM.get(device)
    if total is None:
        total = cp.cuda.Device(device).mem_info[1]
        _TOTAL_MEM[device] = total
    return total


@contextmanager
def _lease_pinned(device: int):
    """Exclusively lease one pinned readback buffer for ``device``."""
    with _PINNED_LOCK:
        pool = _PINNED_CACHE.get(device)
        buf = pool.pop() if pool else None
    if buf is None:
        with cp.cuda.Device(device):
            buf = cp.cuda.alloc_pinned_memory(_ld.PINNED_BYTES)
    try:
        yield buf
    finally:
        with _PINNED_LOCK:
            _PINNED_CACHE.setdefault(device, []).append(buf)


def _workspace_cache_applies() -> bool:
    """True if the current CuPy allocator makes a cudaMalloc per allocation."""
    return _WORKSPACE_CACHE_BYTES > 0 and _current_memory_kind() is not None


_DLPACK_CUDA = 2
_DLPACK_CUDA_MANAGED = 13


def _current_memory_kind() -> int | None:
    """DLPack device type of RMM's active non-pooling resource, if in use."""
    try:
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
    except ImportError:
        return None
    if cp.cuda.get_allocator() is not rmm_cupy_allocator:
        return None
    resource = type(rmm.mr.get_current_device_resource())
    if resource is rmm.mr.CudaMemoryResource:
        return _DLPACK_CUDA
    if resource is rmm.mr.ManagedMemoryResource:
        return _DLPACK_CUDA_MANAGED
    return None


def _pop_cached_workspace(device: int, kind: int | None) -> cp.ndarray | None:
    with _CACHE_LOCK:
        buffer = _WORKSPACE_CACHE.pop(device, None)
    if buffer is not None and _workspace_cache_applies() and kind in (None, _memory_kind(buffer)):
        return buffer
    return None


def _pop_cached_arena(device: int, kind: int | None) -> list[cp.ndarray]:
    with _CACHE_LOCK:
        blocks = _ARENA_CACHE.pop(device, None)
    if not blocks or not _workspace_cache_applies():
        return []
    return [b for b in blocks if kind in (None, _memory_kind(b))]


def _make_cache_room(
    device: int,
    needed: int,
    limit: int,
    *,
    replacing_bytes: int = 0,
    keep_single_ws: bool = False,
    keep_single_arena: bool = False,
    keep_mg_ws: tuple[int, ...] | None = None,
    keep_mg_arena: tuple[int, ...] | None = None,
) -> int:
    """Evict other-key cache entries touching ``device`` (arenas first) until ``used + needed <= limit``."""
    with _CACHE_LOCK:
        used = _py_cached_bytes_on(device) - replacing_bytes
        if needed > limit or used + needed <= limit:
            return used
        if not keep_single_arena and device in _ARENA_CACHE:
            used -= sum(b.nbytes for b in _ARENA_CACHE.pop(device))
            if used + needed <= limit:
                return used
        for k in [k for k in _MG_ARENA_CACHE if device in k and k != keep_mg_arena]:
            used -= sum(b.nbytes for b in _MG_ARENA_CACHE.pop(k) if b.device.id == device)
            if used + needed <= limit:
                return used
        if not keep_single_ws and device in _WORKSPACE_CACHE:
            used -= _WORKSPACE_CACHE.pop(device).nbytes
            if used + needed <= limit:
                return used
        for k in [k for k in _MG_WORKSPACE_CACHE if device in k and k != keep_mg_ws]:
            used -= sum(b.nbytes for b in _MG_WORKSPACE_CACHE.pop(k) if b.device.id == device)
            if used + needed <= limit:
                return used
        return used


def _cache_workspace(buffer: cp.ndarray) -> None:
    if not _workspace_cache_applies():
        return
    device = buffer.device.id
    limit = min(_WORKSPACE_CACHE_BYTES, _device_total_mem(device) // 16)
    if buffer.nbytes > limit:
        return
    with _CACHE_LOCK:
        existing = _WORKSPACE_CACHE.get(device)
        replacing = existing.nbytes if existing is not None else 0
        used = _make_cache_room(device, buffer.nbytes, limit, replacing_bytes=replacing, keep_single_ws=True)
        if used + buffer.nbytes <= limit:
            _WORKSPACE_CACHE[device] = buffer


def _cache_arena(device: int, blocks: list[cp.ndarray]) -> None:
    if not blocks or not _workspace_cache_applies():
        return
    limit = min(_WORKSPACE_CACHE_BYTES, _device_total_mem(device) // 16)
    with _CACHE_LOCK:
        ws_bytes = _WORKSPACE_CACHE[device].nbytes if device in _WORKSPACE_CACHE else 0
        kept: list[cp.ndarray] = []
        kept_bytes = 0
        for blk in sorted(blocks, key=lambda b: b.nbytes, reverse=True):
            if (
                blk.device.id == device
                and ws_bytes + kept_bytes + blk.nbytes <= limit
                and len(kept) < _MAX_ARENA_CACHE_BLOCKS
            ):
                kept.append(blk)
                kept_bytes += blk.nbytes
        if not kept:
            return
        existing = sum(blk.nbytes for blk in _ARENA_CACHE.get(device, ()))
        used = _make_cache_room(
            device,
            kept_bytes,
            limit,
            replacing_bytes=existing,
            keep_single_ws=True,
            keep_single_arena=True,
        )
        if used + kept_bytes <= limit:
            _ARENA_CACHE[device] = kept


def _allocate_mg_workspaces(
    key: tuple[int, ...],
    devices: list[int],
    sizes: list[int],
    kind: int,
) -> list[cp.ndarray]:
    """Allocate (or reuse cached) per-partition workspaces for a multi-GPU run."""
    with _CACHE_LOCK:
        cached = _MG_WORKSPACE_CACHE.pop(key, None)
    if (
        cached is not None
        and _workspace_cache_applies()
        and len(cached) == len(sizes)
        and all(
            blk.device.id == dev and blk.nbytes >= sz and _memory_kind(blk) == kind
            for blk, dev, sz in zip(cached, devices, sizes, strict=True)
        )
    ):
        return cached
    cached = None
    workspaces: list[cp.ndarray] = []
    for device, nbytes in zip(devices, sizes, strict=True):
        with cp.cuda.Device(device):
            try:
                workspaces.append(cp.empty(nbytes, dtype=cp.uint8))
            except (MemoryError, cp.cuda.runtime.CUDARuntimeError) as err:
                if not _is_oom_error(err) or not _evict_device_caches(device):
                    raise
                cp.get_default_memory_pool().free_all_blocks()
                workspaces.append(cp.empty(nbytes, dtype=cp.uint8))
    return workspaces


def _pop_cached_mg_arena(key: tuple[int, ...], kind: int) -> list[cp.ndarray]:
    with _CACHE_LOCK:
        blocks = _MG_ARENA_CACHE.pop(key, None)
    if not blocks or not _workspace_cache_applies():
        return []
    return [b for b in blocks if _memory_kind(b) == kind]


def _cache_mg_workspaces(key: tuple[int, ...], workspaces: list[cp.ndarray]) -> None:
    """Cache multi-GPU workspaces, evicting other-key entries on each device if needed."""
    if not workspaces or not _workspace_cache_applies():
        return
    per_dev: dict[int, int] = {}
    for ws in workspaces:
        dev = ws.device.id
        per_dev[dev] = per_dev.get(dev, 0) + ws.nbytes
    limits = {dev: min(_WORKSPACE_CACHE_BYTES, _device_total_mem(dev) // 16) for dev in per_dev}
    if any(nbytes > limits[dev] for dev, nbytes in per_dev.items()):
        return
    with _CACHE_LOCK:
        old_dev: dict[int, int] = {}
        for ws in _MG_WORKSPACE_CACHE.get(key, ()):
            dev = ws.device.id
            old_dev[dev] = old_dev.get(dev, 0) + ws.nbytes
        for dev, nbytes in per_dev.items():
            _make_cache_room(dev, nbytes, limits[dev], replacing_bytes=old_dev.get(dev, 0), keep_mg_ws=key)
        if all(
            _py_cached_bytes_on(dev) - old_dev.get(dev, 0) + nbytes <= limits[dev] for dev, nbytes in per_dev.items()
        ):
            _MG_WORKSPACE_CACHE[key] = workspaces


def _cache_mg_arena(key: tuple[int, ...], blocks: list[cp.ndarray]) -> None:
    if not blocks or not _workspace_cache_applies():
        return
    limits = {blk.device.id: min(_WORKSPACE_CACHE_BYTES, _device_total_mem(blk.device.id) // 16) for blk in blocks}
    with _CACHE_LOCK:
        ws_dev: dict[int, int] = {}
        for ws in _MG_WORKSPACE_CACHE.get(key, ()):
            dev = ws.device.id
            ws_dev[dev] = ws_dev.get(dev, 0) + ws.nbytes
        kept: list[cp.ndarray] = []
        kept_dev: dict[int, int] = {}
        max_blocks = _MAX_ARENA_CACHE_BLOCKS * len(set(key))
        for blk in sorted(blocks, key=lambda b: b.nbytes, reverse=True):
            dev = blk.device.id
            limit = limits[dev]
            if ws_dev.get(dev, 0) + kept_dev.get(dev, 0) + blk.nbytes <= limit and len(kept) < max_blocks:
                kept.append(blk)
                kept_dev[dev] = kept_dev.get(dev, 0) + blk.nbytes
        if not kept:
            return
        old_dev: dict[int, int] = {}
        for blk in _MG_ARENA_CACHE.get(key, ()):
            dev = blk.device.id
            old_dev[dev] = old_dev.get(dev, 0) + blk.nbytes
        for dev, nbytes in kept_dev.items():
            _make_cache_room(
                dev,
                nbytes,
                limits[dev],
                replacing_bytes=old_dev.get(dev, 0),
                keep_mg_ws=key,
                keep_mg_arena=key,
            )
        if all(
            _py_cached_bytes_on(dev) - old_dev.get(dev, 0) + nbytes <= limits[dev] for dev, nbytes in kept_dev.items()
        ):
            _MG_ARENA_CACHE[key] = kept


def _memory_kind(array: cp.ndarray) -> int:
    """DLPack device type of a device array: CUDA or CUDA managed memory."""
    return array.__dlpack_device__()[0]


def _reads_host_memory(device: int) -> bool:
    """Whether the GPU reads pageable host memory directly.

    True through the host page tables (ATS, e.g. GB10); HMM-only systems and discrete GPUs get a device copy.
    """
    reads = _READS_HOST_MEM.get(device)
    if reads is None:
        rt = cp.cuda.runtime
        reads = all(
            rt.deviceGetAttribute(attr, device)
            for attr in (
                rt.cudaDevAttrPageableMemoryAccess,
                rt.cudaDevAttrPageableMemoryAccessUsesHostPageTables,
            )
        )
        _READS_HOST_MEM[device] = reads
    return reads


def _host_labels(shape: tuple[int, int]) -> np.ndarray:
    """int32 labels the native call copies each resolution into, in pages touched first (on the GB10 up to 50x faster)."""
    codes = np.empty(shape, dtype=np.int32)
    codes.reshape(-1).view(np.uint8)[::4096] = 0
    return codes


def _compact_initial_membership(initial_membership, n: int) -> cp.ndarray | None:
    """Validate and rank the ids (order-preserving, as the driver's COMPACT)."""
    if initial_membership is None:
        return None
    if isinstance(initial_membership, cp.ndarray):
        membership = _copy_to_gpu(_as_aligned_contiguous_cupy(initial_membership), cp.cuda.Device().id)
    else:
        membership = cp.asarray(np.asarray(initial_membership))
    if membership.shape != (n,) or membership.dtype.kind not in "iu":
        msg = f"initial_membership must hold one integer cluster id for each of the {n} cells."
        raise ValueError(msg)
    if n and int(membership.min()) < 0:
        msg = "initial_membership must not contain negative cluster ids."
        raise ValueError(msg)
    _, ranks = cp.unique(membership, return_inverse=True)
    return cp.ascontiguousarray(ranks.ravel(), dtype=cp.int32)


def _leiden_cugraph(
    adjacency,
    resolutions: list[float],
    *,
    rng: np.random.Generator,
    theta: float | None,
    dtype: str | np.dtype,
    use_dask: bool,
    use_weights: bool,
    max_iter: int = _CUGRAPH_MAX_ITER,
    objective_function: str = "modularity",
) -> list[SimpleNamespace]:
    """Run :func:`cugraph.leiden` once per resolution."""
    if objective_function.lower() != "modularity":
        msg = "flavor='cugraph' only supports objective_function='modularity'."
        raise NotImplementedError(msg)
    # cuGraph's leiden is seeded: one seed per resolution, kept for a retry
    seeds = [_seed_from_rng(rng) for _ in resolutions]
    kw = {"seeds": seeds, "theta": theta, "dtype": dtype, "use_weights": use_weights, "max_iter": max_iter}
    if use_dask:  # an out-of-memory worker leaves the others hanging: no retry
        groups = _cugraph_groups(adjacency, resolutions, **kw, use_dask=True)
    else:
        try:
            groups = _cugraph_groups(adjacency, resolutions, **kw, use_dask=False)
        except (MemoryError, RuntimeError) as err:
            is_oom = (
                isinstance(err, MemoryError)
                or (isinstance(err, cp.cuda.runtime.CUDARuntimeError) and err.status == 2)
                or "out_of_memory" in str(err)
                or "out of memory" in str(err).lower()
            )
            if not is_oom or _current_memory_kind() == _DLPACK_CUDA_MANAGED:
                raise
            groups = None  # the retry starts after the failed call has been freed
        if groups is None:
            msg = "cuGraph ran out of GPU memory; retrying in CUDA managed memory (slower)."
            warnings.warn(msg, UserWarning, skip_file_prefixes=_SKIP)
            with _managed_memory():
                groups = _cugraph_groups(adjacency, resolutions, **kw, use_dask=False)
    parts = []
    for group, modularity in groups:
        membership, n_clusters = _size_ordered_codes(group)
        # cuGraph's modularity (not always that of the returned partition)
        parts.append(SimpleNamespace(membership=membership, modularity=float(modularity), n_clusters=n_clusters))
    return parts


def _cugraph_groups(
    adjacency, resolutions, *, seeds, theta, dtype, use_weights, max_iter, use_dask
) -> list[tuple[np.ndarray, float]]:
    """Communities and cuGraph's modularity of every resolution; cuGraph's graph is freed on return."""
    culeiden = _import_cugraph(use_dask=use_dask).leiden
    create_graph = _create_graph_dask if use_dask else _create_graph
    g = create_graph(adjacency, dtype, use_weights=use_weights)
    groups = []
    try:
        for resolution, seed in zip(resolutions, seeds, strict=True):
            leiden_parts, modularity = culeiden(
                g,
                resolution=resolution,
                random_state=seed,
                theta=1.0 if theta is None else theta,
                max_iter=max_iter,
            )
            if use_dask:
                leiden_parts = leiden_parts.to_backend("pandas").compute()
            else:
                leiden_parts = leiden_parts.to_pandas()
            groups.append((_vertex_groups(leiden_parts, adjacency.shape[0]), modularity))
    finally:
        # tear down the comms even on failure: later Dask calls would fail
        if use_dask:
            import cugraph.dask.comms.comms as Comms

            Comms.destroy()
    return groups


_MANAGED_MEMORY_USERS: dict[int, tuple] = {}
_MANAGED_MEMORY_LOCK = Lock()


@contextmanager
def _managed_memory():
    """Route cuGraph's and CuPy's allocations through RMM to CUDA managed memory, which can exceed the GPU."""
    import rmm
    from rmm.allocators.cupy import rmm_cupy_allocator

    # Concurrent retries share one managed resource per device until the last one leaves.
    device = cp.cuda.Device().id
    with _MANAGED_MEMORY_LOCK:
        previous, users = _MANAGED_MEMORY_USERS.get(device, (None, 0))
        if not users:
            previous = rmm.mr.get_per_device_resource(device)
            rmm.mr.set_per_device_resource(device, rmm.mr.ManagedMemoryResource())
        _MANAGED_MEMORY_USERS[device] = previous, users + 1
    try:
        with cp.cuda.using_allocator(rmm_cupy_allocator):
            yield
    finally:
        with _MANAGED_MEMORY_LOCK:
            _, users = _MANAGED_MEMORY_USERS[device]
            if users == 1:
                rmm.mr.set_per_device_resource(device, previous)
                del _MANAGED_MEMORY_USERS[device]
            else:
                _MANAGED_MEMORY_USERS[device] = previous, users - 1


def _vertex_groups(leiden_parts: pd.DataFrame, n: int) -> np.ndarray:
    """Community of each vertex from cuGraph's (vertex, partition) frame."""
    partition = leiden_parts["partition"].to_numpy().astype(np.int64)
    # vertices missing from the frame (isolated ones in a Dask graph) stay alone
    offset = int(partition.max()) + 1 if partition.size else 0
    groups = np.arange(n, dtype=np.int64) + offset
    groups[leiden_parts["vertex"].to_numpy()] = partition
    return groups


def _size_ordered_codes(groups: np.ndarray) -> tuple[np.ndarray, int]:
    """Relabel to 0..C-1 by decreasing size; equal sizes by their first vertex."""
    _, first, inverse, counts = np.unique(groups, return_index=True, return_inverse=True, return_counts=True)
    order = np.lexsort((first, -counts))
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    return rank[inverse].astype(np.int32), int(order.size)

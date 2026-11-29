from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

import zarr
from zarr.storage import LocalStore

from ._config import zarr_kvikio_or_none

if TYPE_CHECKING:
    from zarr.storage import StoreLike


def check(path: StoreLike, *, verbose: bool = True) -> dict[str, Any]:
    """Inspect the layout of `X` in an AnnData Zarr store.

    Parameters
    ----------
    path
        The AnnData Zarr store to inspect.
    verbose
        Print the report.

    Returns
    -------
    A dictionary with the ``encoding`` of `X` and whether its layout is
    ``read_lazy_compatible`` (dense or CSR, which can be read by observations).
    ``local_fast_path`` reports whether its arrays support KvikIO/nvCOMP reads from a local store.
    This can be true for a CSC matrix, whose columns are stored together.
    ``arrays`` describes each array and ``problems`` lists issues with the chunk layout.
    Use :func:`~rapids_singlecell.io.convert_zarr` to optimize an existing AnnData store.
    Without zarr-kvikio, local chunk eligibility is unknown (``None``).
    """
    report = _describe_X(zarr.open_group(path, mode="r")["X"])
    if verbose:
        print(f"X ({report['encoding']}):")
        if not report["read_lazy_compatible"]:
            print("  read_lazy needs a dense two-dimensional array or a CSR matrix for row-wise reads.")
        for name, d in report["arrays"].items():
            print(
                f"  {name}: {d['dtype']}, zarr v{d['zarr_format']}, {', '.join(d['codecs'])}, "
                f"chunks of {d['chunk_bytes'] / 2**10:,.0f} KiB, {'sharded' if d['sharded'] else 'not sharded'}"
            )
        for problem in report["problems"]:
            print(f"  - {problem}")
        if report["arrays"] and report["problems"]:
            print("  → write an optimized local store with rapids_singlecell.io.convert_zarr(src, dst)")
        elif report["local_fast_path"]:
            print("The arrays are laid out for fast local GPU reads.")
    return report


def _is_row_readable(x: zarr.Array | zarr.Group) -> bool:
    encoding = x.attrs.get("encoding-type")
    return (encoding == "csr_matrix" and isinstance(x, zarr.Group)) or (
        encoding == "array" and isinstance(x, zarr.Array) and x.ndim == 2
    )


def _describe_X(x: zarr.Array | zarr.Group) -> dict[str, Any]:
    encoding = x.attrs.get("encoding-type")
    local = type(x.store) is LocalStore
    arrays: dict[str, Any] = {}
    problems: list[str] = []
    local_fast_path = None if local else False
    if not local:
        problems.append(f"{type(x.store).__name__} uses Zarr's GPU-buffer pipeline. Use a LocalStore for KvikIO.")
    zk = zarr_kvikio_or_none()
    if zk is None:
        problems.append("Checking chunk layout needs zarr-kvikio (`pip install zarr-kvikio`).")
    else:
        elems: dict[str, zarr.Array | zarr.Group]
        if isinstance(x, zarr.Array):
            elems = {"X": x}
        elif encoding in {"csr_matrix", "csc_matrix"}:
            elems = {k: x[k] for k in ("data", "indices", "indptr")}
        else:
            elems = {}
            problems.append(f"Unsupported X encoding: {encoding!r}.")
        for name, arr in elems.items():
            assert isinstance(arr, zarr.Array)
            desc = zk.describe(arr)
            if not local:
                desc.update(gpu_readable=False, problems=[])
            arrays[name] = desc
            problems.extend(f"`{name}`: {p}" for p in desc["problems"])
        local_fast_path = bool(arrays) and all(d["gpu_readable"] for d in arrays.values())
    return {
        "encoding": encoding,
        "read_lazy_compatible": _is_row_readable(x),
        "local_fast_path": local_fast_path,
        "arrays": arrays,
        "problems": problems,
    }


def _zarr_kvikio() -> Any:
    if find_spec("zarr_kvikio") is None:
        msg = "This needs zarr-kvikio: `pip install zarr-kvikio` (with its `cuda13` or `cuda12` extra for GPU reads)."
        raise ImportError(msg)
    import zarr_kvikio

    return zarr_kvikio

from __future__ import annotations

import importlib.metadata
import warnings
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

from packaging.version import Version

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from distributed import Client

# the codec pipeline of zarr-kvikio (installed by the `io` extras)
PIPELINE_PATH = "zarr_kvikio.KvikioCodecPipeline"
# warnings point at the caller of rapids_singlecell
_SKIP = (str(Path(__file__).parents[1]),)
_MIN_ANNDATA_FOR_GPU_READS = Version("0.13")
_ZARR_CONFIG_LOCK = Lock()


def _zarr_kvikio() -> Any:
    if find_spec("zarr_kvikio") is None:
        msg = "This needs zarr-kvikio: `pip install zarr-kvikio` (with its `cuda13` or `cuda12` extra for GPU reads)."
        raise ImportError(msg)
    import zarr_kvikio

    return zarr_kvikio


def zarr_kvikio_or_none() -> Any:
    """zarr-kvikio, or None if it isn't installed or fails to import (e.g. with an untested zarr)."""
    if find_spec("zarr_kvikio") is None:
        return None
    try:
        import zarr_kvikio
    except Exception as e:  # noqa: BLE001  (it subclasses zarr internals, which zarr may move)
        warnings.warn(
            f"zarr-kvikio failed to import, so zarr decodes chunks on the CPU: {e!r}", skip_file_prefixes=_SKIP
        )
        return None
    return zarr_kvikio


def enable_worker_gpu_reads(client: Client, *, required: bool) -> AbstractContextManager[object] | None:
    """Configure the workers with zarr-kvikio, letting automatic mode fall back to CPU decoding."""
    if not required and zarr_kvikio_or_none() is None:
        return None
    anndata_version = Version(importlib.metadata.version("anndata"))
    if anndata_version < _MIN_ANNDATA_FOR_GPU_READS:
        msg = f"GPU reads require anndata>={_MIN_ANNDATA_FOR_GPU_READS}, but anndata {anndata_version} is installed."
        if required:
            raise ImportError(msg)
        warnings.warn(f"{msg} The workers will decode chunks on the CPU.", skip_file_prefixes=_SKIP)
        return None
    if required and find_spec("zarr_kvikio") is None:
        msg = "GPU reads require zarr-kvikio on the client. Install it with `pip install zarr-kvikio`."
        raise ImportError(msg)
    try:
        from zarr_kvikio.dask import enable

        return enable(client)
    except ImportError as exc:
        if required:
            raise
        warnings.warn(f"{exc} The workers will decode chunks on the CPU.", skip_file_prefixes=_SKIP)
        return None

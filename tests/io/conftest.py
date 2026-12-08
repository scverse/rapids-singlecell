from __future__ import annotations

import pytest
import zarr

_MISSING = object()
_KEYS = ("codec_pipeline.path", "buffer", "ndbuffer")


@pytest.fixture(autouse=True)
def restore_zarr_config():
    """Restore the process-wide buffer and pipeline settings after each test."""
    before = {k: zarr.config.get(k) for k in _KEYS}
    host_pipeline = zarr.config.get("kvikio.host_pipeline", _MISSING)
    yield
    zarr.config.set(before)
    if host_pipeline is _MISSING:
        if isinstance(kvikio := zarr.config.config.get("kvikio"), dict):
            kvikio.pop("host_pipeline", None)
    else:
        zarr.config.set({"kvikio.host_pipeline": host_pipeline})

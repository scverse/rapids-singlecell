"""Reading data for out-of-core analysis on the GPU.

With `zarr-kvikio <https://github.com/scverse/zarr-kvikio>`_, KvikIO and nvCOMP installed,
eligible local chunks are read and decompressed in GPU memory. See the :ref:`GPU I/O installation
instructions <gpu-io-install>` for the CUDA-specific extras. Other stores use zarr's standard GPU-buffer pipeline.
"""

from __future__ import annotations

from ._check import check
from ._convert import convert_zarr
from ._read import read_lazy

__all__ = ["check", "convert_zarr", "read_lazy"]

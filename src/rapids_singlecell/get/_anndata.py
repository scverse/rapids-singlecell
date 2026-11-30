from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Union

import cupy as cp
import numpy as np
from cupyx.scipy.sparse import coo_matrix as coo_matrix_gpu
from cupyx.scipy.sparse import csc_matrix as csc_matrix_gpu
from cupyx.scipy.sparse import csr_matrix as csr_matrix_gpu
from dask.array import Array as DaskArray
from scipy.sparse import csc_array as csc_array_cpu
from scipy.sparse import csc_matrix as csc_matrix_cpu
from scipy.sparse import csr_array as csr_array_cpu
from scipy.sparse import csr_matrix as csr_matrix_cpu

from rapids_singlecell._compat import (
    _meta_dense,
    _meta_dense_cpu,
    _meta_sparse,
    _meta_sparse_csc_cpu,
    _meta_sparse_csr_cpu,
)
from rapids_singlecell._utils import _copy_to_device

from ._utils import _get_obs_rep, _set_obs_rep

if TYPE_CHECKING:
    from anndata import AnnData

GPU_ARRAY_TYPE = Union[cp.ndarray, csr_matrix_gpu, csc_matrix_gpu, coo_matrix_gpu]  # noqa: UP007
CPU_ARRAY_TYPE = Union[np.ndarray, csr_matrix_cpu, csr_array_cpu, csc_matrix_cpu, csc_array_cpu]  # noqa: UP007


def anndata_to_GPU(
    adata: AnnData,
    layer: str | None = None,
    *,
    convert_all: bool = False,
    copy: bool = False,
) -> AnnData | None:
    """
    Transfers matrices and arrays to the GPU

    Parameters
    ----------
    adata
        AnnData object

    layer
        Layer to use as input instead of `X`. If `None`, `X` is used.

    convert_all
        If True, move all supported arrays and matrices on the GPU

    copy
        Whether to return a copy or update `adata`.

    Returns
    -------
    Updates `adata` inplace or returns an updated copy
    """
    if copy:
        adata = adata.copy()

    if convert_all:
        anndata_to_GPU(adata)
        if adata.layers is not None:
            for key in adata.layers:
                anndata_to_GPU(adata, layer=key)
    else:
        X = _get_obs_rep(adata, layer=layer)
        error = layer if layer is not None else "X"
        X = X_to_GPU(X, warning=error)
        _set_obs_rep(adata, X, layer=layer)

    if copy:
        return adata
    return None


def _device_sparse_from_arrays(X, data, indices, indptr, shape):
    """Build compressed GPU storage with the source's known canonicality and GPU index width."""
    compressed = csr_matrix_gpu if X.format == "csr" else csc_matrix_gpu
    result = compressed((data, indices, indptr), shape=shape, copy=False)
    wide_indices = indices.dtype == indptr.dtype == np.int64
    if isinstance(X.data, cp.ndarray) and wide_indices and result.indices.dtype != np.int64:
        # CuPyX can narrow int64 metadata when the values fit in int32.
        result.indices = indices[: result.data.size]
        result.indptr = indptr
    if getattr(X, "_has_canonical_format", False) and X.has_canonical_format:
        result.has_canonical_format = True
    return result


def X_to_GPU(
    X: CPU_ARRAY_TYPE | GPU_ARRAY_TYPE | DaskArray,
    warning: str = "X",
    *,
    device: int | None = None,
    dtype: np.dtype | None = None,
) -> GPU_ARRAY_TYPE | DaskArray:
    """
    Transfers matrices and arrays to the GPU

    Parameters
    ----------
    X
        Matrix or array to transfer to the GPU
    warning
        Warning message to display if the input is not supported
    device
        Destination GPU. By default, host inputs use the current GPU and GPU inputs stay on their device.
        Applies to in-memory inputs.
    dtype
        Value dtype for in-memory inputs. The default preserves the input dtype.
    """
    if isinstance(X, DaskArray):
        if device is not None or dtype is not None:
            raise TypeError("The device and dtype arguments require an in-memory array.")
        if isinstance(X._meta, csr_matrix_cpu | csr_array_cpu | np.ndarray):
            meta = _meta_sparse if isinstance(X._meta, csr_matrix_cpu | csr_array_cpu) else _meta_dense
            X = X.map_blocks(X_to_GPU, meta=meta(X.dtype))
        return X

    if isinstance(X, GPU_ARRAY_TYPE):
        owner = X.device.id if isinstance(X, cp.ndarray) else X.data.device.id
        device = owner if device is None else device
        if device == owner and (dtype is None or dtype == X.dtype):
            return X
        if isinstance(X, cp.ndarray):
            with X.device:
                values = X.astype(dtype) if dtype is not None and dtype != X.dtype else X
            return _copy_to_device(values, device)
    elif isinstance(X, np.ndarray):
        with cp.cuda.Device(device):
            return cp.array(X, dtype=dtype)
    elif not isinstance(X, csr_matrix_cpu | csr_array_cpu | csc_matrix_cpu | csc_array_cpu):
        warnings.warn(f"{warning} not supported for GPU conversion returning {warning}", Warning, stacklevel=2)
        return X

    data = X_to_GPU(X.data, device=device, dtype=dtype)
    with cp.cuda.Device(device):
        if isinstance(X, coo_matrix_gpu):
            coords = (X_to_GPU(X.row, device=device), X_to_GPU(X.col, device=device))
            result = coo_matrix_gpu((data, coords), shape=X.shape)
            result.has_canonical_format = X.has_canonical_format
            return result
        indices = X_to_GPU(X.indices, device=device)
        indptr = X_to_GPU(X.indptr, device=device)
        return _device_sparse_from_arrays(X, data, indices, indptr, X.shape)


def anndata_to_CPU(
    adata: AnnData,
    layer: str | None = None,
    *,
    convert_all: bool = False,
    copy: bool = False,
) -> AnnData | None:
    """
    Transfers matrices and arrays from the GPU

    Parameters
    ----------
    adata
        AnnData object

    layer
        Layer to use as input instead of `X`. If `None`, `X` is used.

    convert_all
        If True, move all GPU based arrays and matrices to the host memory

    copy
        Whether to return a copy or update `adata`.

    Returns
    -------
    Updates `adata` inplace or returns an updated copy
    """
    if copy:
        adata = adata.copy()

    if convert_all:
        anndata_to_CPU(adata)
        if adata.layers is not None:
            for key in adata.layers:
                anndata_to_CPU(adata, layer=key)
    else:
        X = _get_obs_rep(adata, layer=layer)
        X = X_to_CPU(X)
        _set_obs_rep(adata, X, layer=layer)

    if copy:
        return adata
    return None


def X_to_CPU(X: GPU_ARRAY_TYPE | DaskArray) -> CPU_ARRAY_TYPE | DaskArray:
    """
    Transfers matrices and arrays from the GPU

    Parameters
    ----------
    X
        Matrix or array to transfer to the host memory
    """
    if isinstance(X, DaskArray):
        if isinstance(X._meta, csr_matrix_gpu):
            meta = _meta_sparse_csr_cpu
        elif isinstance(X._meta, csc_matrix_gpu):
            meta = _meta_sparse_csc_cpu
        elif isinstance(X._meta, cp.ndarray):
            meta = _meta_dense_cpu
        else:
            meta = None
        if meta is not None:
            X = X.map_blocks(X_to_CPU, meta=meta(X.dtype))
        else:
            pass
    if isinstance(X, GPU_ARRAY_TYPE):
        X = X.get()
    else:
        pass
    return X

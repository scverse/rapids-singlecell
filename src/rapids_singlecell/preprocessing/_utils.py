from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import cupy as cp
import numpy as np
import pandas as pd
from cupyx.scipy.sparse import issparse, isspmatrix_csc, isspmatrix_csr, spmatrix
from natsort import natsorted
from pandas.api.types import infer_dtype

from rapids_singlecell._compat import DaskArray

if TYPE_CHECKING:
    from anndata import AnnData


def _sparse_to_dense(X: spmatrix, order: Literal["C", "F"] | None = None) -> cp.ndarray:
    if order is None:
        order = "C"
    from rapids_singlecell._cuda import _sparse2dense_cuda as _s2d

    if isspmatrix_csr(X):
        major, minor = X.shape[0], X.shape[1]
        switcher = order == "C"
    elif isspmatrix_csc(X):
        major, minor = X.shape[1], X.shape[0]
        switcher = order != "C"
    else:
        raise ValueError("Input matrix must be a sparse `csc` or `csr` matrix")

    dense = cp.zeros(X.shape, order=order, dtype=X.dtype)
    if X.nnz == 0:
        return dense
    max_nnz = int(cp.diff(X.indptr).max())
    _s2d.sparse2dense(
        X.indptr,
        X.indices,
        X.data,
        out=dense,
        major=major,
        minor=minor,
        c_switch=switcher,
        max_nnz=max_nnz,
        stream=cp.cuda.get_current_stream().ptr,
    )
    return dense


def _sanitize_column(adata: AnnData, column: str):
    dont_sanitize = adata.is_view or adata.isbacked
    if infer_dtype(adata.obs[column]) == "string":
        c = pd.Categorical(adata.obs[column])
        sorted_categories = natsorted(c.categories)
        if not np.array_equal(c.categories, sorted_categories):
            c = c.reorder_categories(sorted_categories)
        if dont_sanitize:
            msg = (
                "Please call `.strings_to_categoricals()` on full "
                "AnnData, not on this view. You might encounter this"
                "error message while copying or writing to disk."
            )
            raise RuntimeError(msg)
        adata.obs[column] = c


def _as_float_counts(X, dtype=cp.float64):
    """Promote integral or boolean counts for floating-point kernels."""
    if X.dtype.kind not in "biu":
        return X
    if isinstance(X, DaskArray):
        return X.map_blocks(_as_float_counts, dtype, meta=X._meta.astype(dtype))
    return X.astype(dtype)


def _sparse_reduction_arrays(X):
    """Return contiguous CSR or CSC buffers with a common index dtype."""
    # If any input needs conversion, nanobind can select the first FP32
    # overload even for FP64 data. Match the signature before dispatch.
    index_dtype = X.indptr.dtype if X.indptr.dtype == X.indices.dtype else cp.int64
    return (
        cp.ascontiguousarray(X.indptr, dtype=index_dtype),
        cp.ascontiguousarray(X.indices, dtype=index_dtype),
        cp.ascontiguousarray(_as_float_counts(X.data)),
    )


def _sparse_sums(X, axis):
    """Sum values and squared values along one axis of a CSR or CSC matrix."""
    from rapids_singlecell._cuda import _mean_var_cuda as _mv

    length = X.shape[1 - axis]
    sums = cp.zeros((2, length), dtype=cp.float64)
    if X.nnz == 0 or 0 in X.shape:
        return sums

    indptr, indices, data = _sparse_reduction_arrays(X)
    compressed_axis = 0 if isspmatrix_csr(X) else 1
    if axis != compressed_axis:
        _mv.mean_var_major(
            indptr,
            indices,
            data,
            sums[0],
            sums[1],
            major=length,
            minor=X.shape[axis],
            stream=cp.cuda.get_current_stream().ptr,
        )
    else:
        _mv.mean_var_minor(
            indices,
            data,
            sums[0],
            sums[1],
            indptr=indptr,
            nnz=X.nnz,
            stream=cp.cuda.get_current_stream().ptr,
        )
    return sums


def _sum_dask_partials(X, axis, block_sums, *args, n_sums=2, dtype=cp.float64):
    """Sum arrays of shape (n_sums, block.shape[1 - axis]) across chunks of the reduced axis."""

    def with_reduced_axis(block, *args):
        return cp.expand_dims(block_sums(block, *args), axis=axis + 1)

    chunks = list(X.chunks)
    chunks[axis] = (1,) * X.numblocks[axis]
    partials = X.map_blocks(
        with_reduced_axis,
        *args,
        new_axis=0,
        chunks=((n_sums,), *chunks),
        meta=cp.empty((0, 0, 0), dtype=dtype),
    )
    if X.numblocks[axis] == 1:
        return partials.squeeze(axis=axis + 1)
    import dask.array as da

    def add(parts, **kwargs):
        return sum(parts[1:], parts[0]) if isinstance(parts, list) else parts

    # Combine two partials directly without a concatenated copy of the inputs.
    return da.reduction(
        partials,
        add,
        add,
        axis=axis + 1,
        keepdims=True,
        split_every=2,
        concatenate=False,
        dtype=dtype,
        meta=partials._meta,
    ).squeeze(axis=axis + 1)


def _mean_var_dense_dask(X, axis, *, correction=1):
    from ._kernels._mean_var_kernel import mean_sum, sq_sum

    def block_sums(block):
        return cp.stack((mean_sum(block, axis=axis), sq_sum(block, axis=axis)))

    sums, squared_sums = _sum_dask_partials(X, axis, block_sums)
    n = X.shape[axis]
    mean = sums / n
    var = squared_sums / n - mean**2
    if correction and n != 1:
        var *= n / (n - correction)
    return mean, var


def _mean_var_dense(X, axis, *, correction=1):
    from ._kernels._mean_var_kernel import mean_sum, sq_sum

    var = sq_sum(X, axis=axis)
    mean = mean_sum(X, axis=axis)
    mean = mean / X.shape[axis]
    var = var / X.shape[axis]
    var -= cp.power(mean, 2)
    if correction and X.shape[axis] != 1:
        var *= X.shape[axis] / (X.shape[axis] - correction)
    return mean, var


def _get_mean_var(X, axis=0, *, correction=1):
    is_dask = isinstance(X, DaskArray)
    meta = X._meta if is_dask else X
    if isspmatrix_csr(meta) or isspmatrix_csc(meta):
        if axis not in (0, 1):
            raise ValueError("axis must be either 0 or 1")
        n = X.shape[axis]
        if is_dask:
            sums, squared = _sum_dask_partials(X, axis, _sparse_sums, axis)
        else:
            sums, squared = _sparse_sums(X, axis)
        mean = sums / n
        var = squared / n - mean**2
        if correction and n != 1:
            var *= n / (n - correction)
        return mean, var
    if is_dask:
        if isinstance(meta, cp.ndarray):
            return _mean_var_dense_dask(X, axis, correction=correction)
        raise ValueError(
            "Type not supported. Please provide a CuPy ndarray or a CuPy sparse matrix. Or a Dask array with a CuPy ndarray or a CuPy sparse matrix as meta."
        )
    return _mean_var_dense(X, axis, correction=correction)


def _check_nonnegative_integers(X):
    if issparse(X):
        data = X.data
    else:
        data = X
    """Checks values of data to ensure it is count data"""
    # Check no negatives
    if cp.signbit(data).any():
        return False
    elif cp.any(~cp.equal(cp.mod(data, 1), 0)):
        return False
    else:
        return True


def _check_gpu_X(X, *, require_cf=False, allow_dask=False, allow_dense_gene_chunks=False):
    if isinstance(X, DaskArray):
        if allow_dask:
            # CSC chunks hold all observations of their variables, other chunks all variables of their observations.
            axis = 0 if isspmatrix_csc(X._meta) else 1
            dense_gene_chunks = allow_dense_gene_chunks and isinstance(X._meta, cp.ndarray) and X.numblocks[0] == 1
            if X.numblocks[axis] != 1 and not dense_gene_chunks:
                along = "variables" if axis == 0 else "observations"
                raise ValueError(
                    f"Dask arrays must be chunked only along {along}. Rechunk with `X.rechunk({{{axis}: -1}})`."
                )
            return _check_gpu_X(X._meta)
        else:
            raise TypeError(
                "The input is a DaskArray. "
                "Rapids-singlecell doesn't support DaskArray in this function, "
                "so your input must be a CuPy ndarray or a CuPy sparse matrix. "
            )
    elif isinstance(X, cp.ndarray):
        return True
    elif isspmatrix_csc(X) or isspmatrix_csr(X):
        if not require_cf:
            return True
        elif X.has_canonical_format:
            return True
        else:
            X.sort_indices()
            X.sum_duplicates()
            return True
    else:
        raise TypeError(
            "The input is not a CuPy ndarray or CuPy sparse matrix. "
            "Rapids-singlecell only supports GPU matrices in this function, "
            "so your input must be either a CuPy ndarray or a CuPy sparse matrix. "
            "Please checkout `rapids_singlecell.get.anndata_to_GPU` to convert your data to GPU. "
            "If you're working with CPU-based matrices, please consider using Scanpy instead."
        )


def _check_use_raw(adata: AnnData, layer: str | None, *, use_raw: None | bool) -> bool:
    """
    Normalize checking `use_raw`.

    My intentention here is to also provide a single place to throw a deprecation warning from in future.
    """
    if use_raw is not None:
        return use_raw
    if layer is not None:
        return False
    return adata.raw is not None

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

_DUPLICATE_BITMAP_MAX_WORDS = (8 << 20) // 4
_DUPLICATE_MAX_BLOCKS = 1024
_DUPLICATE_SORT_BATCH_NNZ = 1 << 18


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
    X = _sum_sparse_duplicates(X)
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


def _has_canonical_format(X):
    same_index_dtype = X.indptr.dtype == X.indices.dtype
    if issparse(X):
        if not same_index_dtype and X.nnz > 0 and not hasattr(X, "_has_canonical_format"):
            return False
    elif (
        not hasattr(X, "_has_canonical_format")
        and same_index_dtype
        and X.indptr.dtype in (np.int32, np.int64)
        and X.indptr.flags.c_contiguous
        and X.indices.flags.c_contiguous
    ):
        # Cache the same flag as SciPy, using the parallel host scan for atlas-sized inputs.
        from rapids_singlecell._cuda import _wilcoxon_cuda as _wc

        X.has_canonical_format = _wc.has_canonical_format_host(X.indptr, X.indices)
    return X.has_canonical_format


def _canonicalize_sparse_block(X):
    if not X.has_canonical_format:
        if X.dtype == cp.bool_ and issparse(X):
            out = X.astype(cp.float32)
            out.sum_duplicates()
            return out.astype(cp.bool_)
        X = X.copy()
        X.sum_duplicates()
    return X


def _has_sparse_duplicates(X):
    """Check compressed segments for repeated indices without changing their order."""
    if X.nnz < 2 or _has_canonical_format(X):
        return False
    from rapids_singlecell._cuda import _mean_var_cuda as _mv

    major, minor = X.shape if X.format == "csr" else X.shape[::-1]
    words = (minor + 31) // 32
    if words <= _DUPLICATE_BITMAP_MAX_WORDS and X.indptr.dtype == X.indices.dtype:
        if not issparse(X):
            return _mv.duplicate_indices_host(X.indptr, X.indices, words)
        blocks = min(major, _DUPLICATE_MAX_BLOCKS, _DUPLICATE_BITMAP_MAX_WORDS // words)
        seen = cp.zeros((blocks, words), dtype=cp.uint32)
        duplicate = cp.zeros(1, dtype=cp.int32)
        _mv.duplicate_indices(X.indptr, X.indices, seen, duplicate, cp.cuda.get_current_stream().ptr)
        return bool(duplicate[0])

    # Very wide axes or mixed index dtypes use batches of complete segments.
    # Only indices are sorted. Scratch scales with the batch or the longest segment.
    xp = cp if issparse(X) else np
    start = 0
    while start < X.nnz:
        stop = min(start + _DUPLICATE_SORT_BATCH_NNZ, X.nnz)
        if stop < X.nnz:
            stop = int(X.indptr[xp.searchsorted(X.indptr, stop)])
        segments = xp.searchsorted(X.indptr, xp.arange(start, stop), side="right")
        indices = X.indices[start:stop]
        order = xp.lexsort(xp.stack((indices, segments)))
        if bool(xp.any((segments[order[1:]] == segments[order[:-1]]) & (indices[order[1:]] == indices[order[:-1]]))):
            return True
        start = stop
    return False


def _sum_sparse_duplicates(X):
    """Sum duplicate coordinates on a copy, preserving unsorted unique input."""
    return _canonicalize_sparse_block(X) if _has_sparse_duplicates(X) else X


def _as_float_counts(X, dtype=cp.float64):
    """Promote integral counts for floating-point kernels, preserving boolean duplicate semantics."""
    if X.dtype.kind not in "biu":
        return X
    if isinstance(X, DaskArray):
        return X.map_blocks(_as_float_counts, dtype, meta=X._meta.astype(dtype))
    out = X.astype(dtype)
    if X.dtype == cp.bool_ and issparse(X) and _has_sparse_duplicates(X):
        # Repeated boolean coordinates combine by logical OR. Coalesce in numeric storage.
        out.sum_duplicates()
        cp.minimum(out.data, 1, out=out.data)
    return out


def _sparse_sums(X, axis, *, center=None, counts=None):
    """Sum values and squared values along one axis of a CSR or CSC matrix."""
    from rapids_singlecell._cuda import _mean_var_cuda as _mv

    length = X.shape[1 - axis]
    sums = cp.zeros((2, length), dtype=cp.float64)
    if X.nnz == 0:
        return sums

    compressed_axis = 0 if isspmatrix_csr(X) else 1
    if axis != compressed_axis:
        _mv.mean_var_major(
            X.indptr,
            X.indices,
            X.data,
            sums[0],
            sums[1],
            major=length,
            minor=X.shape[axis],
            stream=cp.cuda.get_current_stream().ptr,
            center=center,
            counts=counts,
        )
    else:
        _mv.mean_var_minor(
            X.indices,
            X.data,
            sums[0],
            sums[1],
            nnz=X.nnz,
            stream=cp.cuda.get_current_stream().ptr,
            center=center,
            counts=counts,
        )
    return sums


def _sparse_moments(X, axis, *, keepdims=True, computing_meta=False):
    """Return count, origin, and the sums of deviations and squared deviations from it."""
    if computing_meta:
        return cp.empty((0, 0), dtype=cp.float64)
    axis = axis[0]
    if X.dtype.kind in "biu":
        X = _as_float_counts(X)
    elif X.dtype.kind == "f" and X.dtype not in (cp.float32, cp.float64):
        X = X.astype(cp.float64)
    X = _sum_sparse_duplicates(X)
    n = X.shape[axis]
    sums, squared = _sparse_sums(X, axis)
    origin = None
    if n == 1 and X.nnz:
        finite = cp.isfinite(sums)
        origin = cp.where(finite, sums, 0)
        sums = cp.where(finite, 0, sums)
        squared = cp.where(finite, 0, squared)
    elif n > 1 and X.nnz:
        # Keep raw sums for ordinary features. Shift near-constant ones around
        # an observed value before subtracting almost equal second moments.
        mean = sums / n
        near = (squared > 0) & (squared - sums * mean <= 8 * n * np.finfo(np.float64).eps * squared)
        if bool(near.any()):
            if (axis == 0) == isspmatrix_csc(X):
                first = X.data[cp.minimum(X.indptr[:-1], X.nnz - 1)]
            else:
                stop = int(X.indptr[1])
                first = cp.zeros_like(sums)
                first[X.indices[:stop]] = X.data[:stop]
            origin = cp.where(near, cp.where(first != 0, first, mean), 0)
            counts = cp.zeros_like(sums)
            shifts, squared_shifts = _sparse_sums(X, axis, center=origin, counts=counts)
            missing = n - counts
            sums = cp.where(near, shifts - missing * origin, sums)
            squared = cp.where(near, squared_shifts + missing * origin**2, squared)
    return n, origin, sums, squared


def _merge_sparse_moments(blocks, axis, *, keepdims=True):
    if not isinstance(blocks, list):
        return blocks
    non_empty = [block for block in blocks if block[0] > 0]
    if not non_empty:
        return blocks[0]
    if len(non_empty) == 1:
        return non_empty[0]
    n = sum(block[0] for block in non_empty)
    ref = None
    for _, other, _, _ in non_empty:
        if other is not None:
            ref = other if ref is None else cp.where(ref != 0, ref, other)
    origin = None
    if ref is not None:
        # A shared nearby origin retains sub-ULP differences between chunk means.
        tolerance = np.sqrt(8 * n * np.finfo(np.float64).eps) * cp.abs(ref)
        close = ref != 0
        for count, other, partial, _ in non_empty:
            mean_shift = partial / count
            diff = mean_shift - ref if other is None else (other - ref) + mean_shift
            close &= cp.abs(diff) <= tolerance
        if bool(close.any()):
            origin = cp.where(close, ref, 0)
    sums = cp.zeros_like(non_empty[0][2])
    squared = cp.zeros_like(sums)
    for count, other, partial, squared_partial in non_empty:
        sums += partial
        squared += squared_partial
        if other is not None or origin is not None:
            if other is None:
                delta = -origin
            elif origin is None:
                delta = other
            else:
                delta = other - origin
            sums += count * delta
            squared += cp.where(delta != 0, delta * (2 * partial + count * delta), 0)
    return n, origin, sums, squared


def _finish_sparse_moments(moments, correction):
    n, origin, sums, squared = moments
    mean = sums / n
    var = cp.maximum(squared - sums * mean, 0) / (n - correction)
    if origin is not None:
        mean += origin
    return mean, var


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
    return mean, (squared_sums / n - mean**2) * (n / (n - correction))


def _mean_var_dense(X, axis, *, correction=1):
    from ._kernels._mean_var_kernel import mean_sum, sq_sum

    var = sq_sum(X, axis=axis)
    mean = mean_sum(X, axis=axis)
    mean = mean / X.shape[axis]
    var = var / X.shape[axis]
    var -= cp.power(mean, 2)
    var *= X.shape[axis] / (X.shape[axis] - correction)
    return mean, var


def _get_mean_var(X, axis=0, *, correction=1):
    is_dask = isinstance(X, DaskArray)
    meta = X._meta if is_dask else X
    if isspmatrix_csr(meta) or isspmatrix_csc(meta):
        if axis not in (0, 1):
            raise ValueError("axis must be either 0 or 1")
        if not is_dask:
            return _finish_sparse_moments(_sparse_moments(X, (axis,)), correction)
        import dask.array as da

        def aggregate(blocks, axis, keepdims):
            moments = _merge_sparse_moments(blocks, axis, keepdims=keepdims)
            return cp.stack(_finish_sparse_moments(moments, correction), axis=axis[0])

        result = da.reduction(
            X,
            _sparse_moments,
            aggregate,
            combine=_merge_sparse_moments,
            axis=axis,
            keepdims=True,
            output_size=2,
            concatenate=False,
            dtype=np.float64,
            meta=cp.empty((0, 0), dtype=cp.float64),
        )
        mean, var = result if axis == 0 else result.T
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

"""Stable canonicalization for sparse SVD, with bounded sort workspace."""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from functools import cache

import cupy as cp
import numpy as np
from cupyx.scipy.sparse import csr_matrix

from . import _helper


@contextmanager
def _ignore_oom(*, when=None):
    """Skip optional workspace on allocation failures from the pool or CUDA libraries."""
    try:
        yield
    except (
        MemoryError,
        cp.cuda.runtime.CUDARuntimeError,
        cp.cuda.driver.CUDADriverError,
        cp.cuda.cublas.CUBLASError,
        cp.cuda.cusolver.CUSOLVERError,
        cp.cuda.cusparse.CuSparseError,
    ) as error:
        if not isinstance(error, MemoryError):
            # CUBLAS_STATUS_ALLOC_FAILED is 3. The other APIs use 2.
            allocation_failure = 3 if isinstance(error, cp.cuda.cublas.CUBLASError) else 2
            if error.status != allocation_failure:
                raise
        if when is not None and not when():
            raise
        # Older CPython versions can keep the generator's traceback in a
        # cycle with contextlib.__exit__. Release GPU buffers before retrying.
        error.__traceback__ = None


@dataclass
class _CompactCSR:
    """Private buffers for SVD kernels only. Never expose mixed indices to cuSPARSE."""

    data: cp.ndarray
    indices: cp.ndarray
    indptr: cp.ndarray
    shape: tuple[int, int]
    low: cp.ndarray | None = None
    bounds: cp.ndarray | None = None
    format = "csr"
    ndim = 2

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def nnz(self):
        return self.data.size


def _long_rows(X):
    """Use a full thread block when a row averages at least two entries per thread."""
    return X.nnz >= 512 * X.shape[0]


def _use_tile_bounds(X):
    """Use feature tiles for long rows averaging at least eight entries per tile."""
    nrows, ncols = X.shape
    return ncols <= np.iinfo(np.uint16).max and _long_rows(X) and X.nnz >= 8 * nrows * ((ncols + 255) // 256)


def _compact_dtype(X):
    """Choose the column type independently of the row offsets and total nnz."""
    if not X.nnz or X.dtype.char not in "fdFD":
        return None
    ncols = X.shape[1]
    if ncols > np.iinfo(np.int32).max:
        return None
    dtype = np.dtype(np.uint16 if ncols <= np.iinfo(np.uint16).max else np.int32)
    return dtype if dtype.itemsize < X.indices.itemsize else None


_encode_tiles = cp.ElementwiseKernel(  # type: ignore[attr-defined]  # cupy-stubs
    "raw I rows, raw J cols, int64 nrows, int32 ntiles",
    "raw uint8 low, raw uint16 bounds",
    """
    const ptrdiff_t r = i / blockDim.x, start = rows[r];
    const int length = rows[r + 1] - start;
    for (int k = threadIdx.x; k <= length; k += blockDim.x) {
        const ptrdiff_t j = start + k;
        const int col = k < length ? int(cols[j]) : (ntiles - 1) * 256;
        if (k < length) low[j] = col & 255;
        // Sorted columns give each boundary exactly one writer. Include
        // skipped tiles and use the final iteration to close empty rows.
        const int prev = k ? int(cols[j-1]) / 256 : 0;
        for (int t = prev; t < col / 256; ++t) bounds[t * nrows + r] = k;
    }
    """,
    "svd_encode_tiles",
)


def _compact_csr(X):
    """Narrow only the gene IDs of an already canonical GPU CSR for repeated products."""
    ids = X.indices
    with _ignore_oom():
        # Long rows share the adjoint's lookup table for the high byte,
        # even when the SciPy upload has already narrowed the IDs to uint16.
        # Keep the original IDs for random access and the energy reduction.
        if X.nnz and _use_tile_bounds(X):
            if isinstance(X, _CompactCSR) and X.low is not None:
                return X
            nrows, ncols = X.shape
            ntiles = (ncols + 255) // 256
            low = cp.empty(X.nnz, dtype=cp.uint8)
            bounds = cp.empty((ntiles - 1, nrows), dtype=cp.uint16)
            _encode_tiles(X.indptr, ids, nrows, ntiles, low, bounds, size=nrows * 256, block_size=256)
            return _CompactCSR(X.data, ids, X.indptr, X.shape, low, bounds)
        dtype = _compact_dtype(X)
        if dtype is not None:
            # Match the physical order of the values for the flat energy reduction.
            ids = ids[::-1].astype(dtype)[::-1] if ids.strides[0] < 0 else ids.astype(dtype)
            return _CompactCSR(X.data, ids, X.indptr, X.shape)
    return X


def _upload_csr(X):
    """Transfer SciPy CSR, narrowing column indices before they reach the GPU."""
    from rapids_singlecell.get import X_to_GPU

    dtype = _compact_dtype(X)
    if dtype is None:
        return X_to_GPU(_helper._trim_capacity(X, X.nnz))

    def upload(array, dtype):
        # Bound host staging too, even when the file uses 64-bit indices.
        out = cp.empty(array.shape, dtype=dtype)
        step = (16 << 20) // dtype.itemsize
        for start in range(0, array.size, step):
            block = slice(start, start + step)
            out[block].set(np.ascontiguousarray(array[block], dtype=dtype))
        return out

    # ndarray.set copies bytes directly. Convert non-native file dtypes in
    # the staging block and skip any unused capacity after the last row.
    nnz = X.nnz
    data = upload(X.data[:nnz], X.dtype.newbyteorder("="))
    return _CompactCSR(data, upload(X.indices[:nnz], dtype), cp.asarray(X.indptr), X.shape)


@cache
def _sort_rows(items):
    return cp.ElementwiseKernel(
        "raw I ptr, raw J cols, raw T data, int32 bits",
        "raw J ordered, raw T values",
        """
        using Key = cuda::std::make_unsigned_t<J>;
        using Sort = cub::BlockRadixSort<Key, 128, ITEMS, int>;
        __shared__ typename Sort::TempStorage storage;
        const ptrdiff_t row = i / 128;
        const I start = ptr[row], len = ptr[row + 1] - start;
        Key keys[ITEMS];
        int offsets[ITEMS];
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) {
            const int pos = threadIdx.x * ITEMS + k;
            offsets[k] = pos;
            keys[k] = pos < len ? Key(cols[start + pos]) : ~Key(0);
        }
        Sort(storage).SortBlockedToStriped(keys, offsets, 0, bits);
        #pragma unroll
        for (int k = 0; k < ITEMS; ++k) {
            const int pos = threadIdx.x + 128 * k;
            if (pos < len) {
                ordered[start + pos] = J(keys[k]);
                values[start + pos] = data[start + offsets[k]];
            }
        }
        __syncthreads();
        """,
        f"svd_sort_rows_{items}",
        preamble=f"#include <cuda/std/type_traits>\n#include <cub/block/block_radix_sort.cuh>\n#define ITEMS {items}\n",
        options=("-std=c++17",),
    )


_row_order = cp.ElementwiseKernel(  # type: ignore[attr-defined]  # cupy-stubs
    "raw I ptr, raw J cols",
    "raw bool asc, raw bool desc",
    """
    const ptrdiff_t row = i / 32, lane = i % 32;
    bool ascending = true, descending = true;
    for (ptrdiff_t j = ptrdiff_t(ptr[row]) + lane + 1; j < ptr[row + 1]; j += 32) {
        ascending &= cols[j-1] < cols[j];
        descending &= cols[j-1] > cols[j];
    }
    ascending = __all_sync(0xffffffff, ascending);
    descending = __all_sync(0xffffffff, descending);
    if (!lane) {
        asc[row] = ascending;
        desc[row] = descending;
    }
    """,
    "svd_row_order",
)


def _sort_svd_rows(X, order):
    """Sort short rows on chip. Share PCA's stable sort for oversized rows or duplicates."""
    longest = int(cp.diff(X.indptr).max())
    if longest <= 2048:
        out = copy(X)
        out.indices, out.data = cp.empty_like(X.indices), cp.empty_like(X.data)
        items = max(1, (1 << (longest - 1).bit_length()) // 128)
        bits, size = int(X.shape[1]).bit_length(), X.shape[0] * 128
        _sort_rows(items)(X.indptr, X.indices, X.data, bits, out.indices, out.data, size=size, block_size=128)
        _row_order(out.indptr, out.indices, order[0], order[1], size=X.shape[0] * 32)
        if order[0].all():
            out.has_canonical_format = True
            return out
        del out
    return _helper._sort_csr(X)


def _prepare_svd_csr(X):
    """Return canonical CSR and whether its physical rows are in reverse order."""
    if X.dtype.char not in "fdFD":
        raise ValueError("Sparse SVD requires float32, float64, complex64 or complex128 values.")
    if X.format == "coo" and X.nnz:
        # Keep equal coordinates in input order until the shared CSR sort.
        # CuPy's direct conversion would already sum duplicates.
        order = cp.argsort(X.row)
        ptr = cp.searchsorted(X.row[order], cp.arange(X.shape[0] + 1))
        X = csr_matrix((X.data[order], X.col[order], ptr), shape=X.shape)
        del order
    elif X.format != "csr":
        # cuSPARSE requires contiguous CSC arrays with matching index types.
        if X.format == "csc":
            X = _helper._prepare_csr(_helper._trim_capacity(X, int(X.indptr[-1])))
        X = X.tocsr()
    # Byte-sized IDs are reserved for the tile encoding in the matvec kernel.
    if X.indices.itemsize == 1:
        X = copy(X)
        X.indices = X.indices.astype(cp.uint16)
    # CuPy invalidates its cached canonical flag lazily when callers
    # clear has_sorted_indices. Respect both without changing the source.
    if not X.nnz or (getattr(X, "_has_canonical_format", False) and getattr(X, "_has_sorted_indices", True)):
        return _helper._trim_capacity(X, int(X.indptr[-1])), False
    # Check both directions together. A single equal pair rules out both
    # fast paths because coalescing must preserve the order of duplicates.
    order = cp.empty((2, X.shape[0]), dtype=cp.bool_)
    _row_order(X.indptr, X.indices, order[0], order[1], size=X.shape[0] * 32)
    # Read the logical length with the order flags in a single synchronization.
    nnz, ascending, descending = cp.concatenate((X.indptr[-1:], order.all(axis=1))).get()
    X = _helper._trim_capacity(X, nnz)
    if not ascending and not descending:
        return _sort_svd_rows(X, order), False

    view = copy(X)
    if not ascending:
        # Reversing the entire flat buffers sorts each row and reverses the
        # observations. The operator undoes the row permutation on products.
        view.indices = X.indices[::-1]
        view.data = X.data[::-1]
        view.indptr = X.nnz - X.indptr[::-1]
    view.has_canonical_format = True
    return view, not ascending

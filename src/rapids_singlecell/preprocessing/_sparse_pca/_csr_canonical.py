"""Stable canonicalization for sparse SVD, with bounded sort workspace."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from functools import cache

import cupy as cp
import numpy as np
from cupyx.scipy.sparse import csr_matrix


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
    has_sorted_indices = False
    has_canonical_format = False

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def nnz(self):
        return self.data.size


def _long_rows(X):
    """Use a full thread block when a row averages at least two entries per thread."""
    return X.nnz >= 512 * X.shape[0]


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
    dtype = _compact_dtype(X)
    if dtype is None:
        return X
    nrows, ncols = X.shape
    ntiles = (ncols + 255) // 256
    # On long rows the adjoint's lookup table can supply the high byte.
    # Keep the caller's full IDs for infrequent random-access operations.
    tiled = dtype == cp.uint16 and _long_rows(X) and X.nnz >= 8 * nrows * ntiles
    ids = X.indices
    try:
        if tiled:
            low = cp.empty(X.nnz, dtype=cp.uint8)
            bounds = cp.empty((ntiles - 1, nrows), dtype=cp.uint16)
            _encode_tiles(X.indptr, ids, nrows, ntiles, low, bounds, size=nrows * 256, block_size=256)
            view = _CompactCSR(X.data, ids, X.indptr, X.shape, low, bounds)
        else:
            # Match the physical order of the values for the flat energy reduction.
            ids = ids[::-1].astype(dtype)[::-1] if ids.strides[0] < 0 else ids.astype(dtype)
            view = _CompactCSR(X.data, ids, X.indptr, X.shape)
    except MemoryError:
        # If the temporary index cannot be allocated, the original CSR is still usable.
        return X
    view.has_sorted_indices = view.has_canonical_format = True
    return view


def _upload_csr(X):
    """Transfer SciPy CSR, narrowing column indices before they reach the GPU."""
    from rapids_singlecell.get import X_to_GPU

    dtype = _compact_dtype(X)
    if dtype is None:
        return X_to_GPU(X)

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


def _prepare_csr(X):
    """Return canonical CSR and whether its physical rows are in reverse order."""
    if X.format != "csr" or not X.nnz:
        return _canonical_csr(X), False
    if getattr(X, "_has_canonical_format", False):
        return X, False
    # Check both directions together. A single equal pair rules out both
    # fast paths because coalescing must preserve the order of duplicates.
    order = cp.empty((2, X.shape[0]), dtype=cp.bool_)
    _row_order(X.indptr, X.indices, order[0], order[1], size=X.shape[0] * 32)
    ascending, descending = order.all(axis=1).get()
    if ascending:
        view = copy(X)
        view.has_canonical_format = True
        return view, False
    if descending:
        # Reversing the entire flat buffers sorts each row and reverses the
        # observations. The operator undoes the row permutation on products.
        view = copy(X)
        view.indices = X.indices[::-1]
        view.data = X.data[::-1]
        view.indptr = X.nnz - X.indptr[::-1]
        view.has_canonical_format = True
        return view, True
    return _canonical_csr(X), False


# Small and medium rows sort entirely on chip. CUB's stable sort keeps tied
# columns in input order. Only the column and the row-local offset are sorted.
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


# Warp-wide prefix sums assign consecutive output positions to the first
# entries of runs. Each run has one writer, even across a warp boundary.
_count_unique = cp.ElementwiseKernel(  # type: ignore[attr-defined]  # cupy-stubs
    "raw I ptr, raw J cols",
    "raw I counts",
    """
    const ptrdiff_t row = i / 32;
    const I start = ptr[row], stop = ptr[row + 1];
    I count = 0;
    for (ptrdiff_t j = ptrdiff_t(start) + (i % 32); j < stop; j += 32)
        count += j == start || cols[j] != cols[j - 1];
    for (int d = 16; d; d /= 2) count += __shfl_down_sync(0xffffffff, count, d);
    if ((i % 32) == 0) counts[row + 1] = count;
    """,
    "svd_row_count",
)
_sum_runs = cp.ElementwiseKernel(  # type: ignore[attr-defined]  # cupy-stubs
    "raw I ptr, raw J cols, raw T data, raw I outptr",
    "raw J outcols, raw T outdata",
    """
    const ptrdiff_t row = i / 32, lane = i % 32;
    const I start = ptr[row], stop = ptr[row + 1];
    I offset = outptr[row];
    for (ptrdiff_t base = start; base < stop; base += 32) {
        const ptrdiff_t j = base + lane;
        const bool first = j < stop && (j == start || cols[j] != cols[j - 1]);
        const unsigned mask = __ballot_sync(0xffffffff, first);
        if (first) {
            const I k = offset + __popc(mask & ((1u << lane) - 1));
            const J col = cols[j];
            T total = data[j];
            for (ptrdiff_t pos = j + 1; pos < stop && cols[pos] == col; ++pos) total += data[pos];
            outcols[k] = col;
            outdata[k] = total;
        }
        offset += __popc(mask);
    }
    """,
    "svd_row_sum",
)


# Round batch boundaries down to row starts so equal coordinates stay
# together. Each sort handles at most the batch target plus one whole row.
_BATCH_NNZ = 1 << 20


def _sort_batches(X, out):
    batch = min(_BATCH_NNZ, max(1 << 14, X.nnz // 8))
    targets = cp.arange(batch, X.nnz, batch, dtype=X.indptr.dtype)
    cuts = cp.searchsorted(X.indptr, targets, side="right") - 1
    ends = cp.stack((cuts, X.indptr[cuts]), axis=1).get().tolist()
    ends.append((X.shape[0], X.nnz))
    row = start = 0
    for next_row, stop in ends:
        if start == stop:
            continue
        ptr = X.indptr[row + 1 : next_row + 1]
        rows = cp.searchsorted(ptr, cp.arange(start, stop, dtype=ptr.dtype), side="right")
        cols = X.indices[start:stop]
        # A packed 32-bit key avoids a second sort for ordinary batches.
        if (next_row - row) * X.shape[1] < 2**32:
            order = cp.argsort(rows.astype(cp.uint32) * X.shape[1] + cols.astype(cp.uint32, copy=False))
        else:
            order = cp.lexsort(cp.stack((cols, rows)))
        out.indices[start:stop] = cols[order]
        out.data[start:stop] = X.data[start:stop][order]
        del order, rows
        row, start = next_row, stop


def _sorted_csr(X):
    if X.has_sorted_indices:
        return X
    out = copy(X)
    out.indices = cp.empty_like(X.indices)
    out.data = cp.empty_like(X.data)
    longest = int(cp.diff(X.indptr).max())
    if longest > 2048:
        _sort_batches(X, out)
    else:
        items = max(1, (1 << (longest - 1).bit_length()) // 128)
        _sort_rows(items)(
            X.indptr,
            X.indices,
            X.data,
            int(X.shape[1]).bit_length(),
            out.indices,
            out.data,
            size=X.shape[0] * 128,
            block_size=128,
        )
    return out


def _canonical_csr(X):
    """Sort and sum duplicate entries in input order without modifying the source."""
    if isinstance(X, _CompactCSR):
        if X.has_canonical_format or not X.nnz:
            return X
        X = _sorted_csr(X)
    elif X.format == "coo" and X.nnz:
        # CuPy's COO-to-CSR conversion would sum duplicates during conversion.
        order = cp.lexsort(cp.stack((X.col, X.row)))
        ptr = cp.searchsorted(X.row[order], cp.arange(X.shape[0] + 1))
        X = csr_matrix((X.data[order], X.col[order], ptr), shape=X.shape)
        del order
    else:
        if X.format in ("csr", "csc") and X.indices.dtype != X.indptr.dtype:
            # CuPy's canonical-format check expects one common index type.
            X = copy(X)
            dtype = cp.promote_types(X.indices.dtype, X.indptr.dtype)
            X.indices = X.indices.astype(dtype, copy=False)
            X.indptr = X.indptr.astype(dtype, copy=False)
        X = X.tocsr()
        if X.has_canonical_format or not X.nnz:
            return X
        X = _sorted_csr(X)

    ptr = cp.empty_like(X.indptr)
    ptr[0] = 0
    _count_unique(X.indptr, X.indices, ptr, size=X.shape[0] * 32)
    cp.cumsum(ptr, dtype=ptr.dtype, out=ptr)
    count = int(ptr[-1])
    if count != X.nnz:
        out = copy(X)
        out.indptr = ptr
        out.indices = cp.empty(count, dtype=X.indices.dtype)
        out.data = cp.empty(count, dtype=X.dtype)
        _sum_runs(X.indptr, X.indices, X.data, ptr, out.indices, out.data, size=X.shape[0] * 32)
        X = out
    X.has_canonical_format = True
    return X

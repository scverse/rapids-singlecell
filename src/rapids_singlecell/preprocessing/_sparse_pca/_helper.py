from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

import cupy as cp
from cupyx.scipy.sparse import csr_matrix

if TYPE_CHECKING:
    from cupyx.scipy.sparse import spmatrix
from rapids_singlecell._cuda import _spca_cuda as _spca


def _copy_gram(gram_matrix: cp.ndarray, n_cols: int) -> cp.ndarray:
    _spca.copy_upper_to_lower(
        out=gram_matrix,
        ncols=n_cols,
        stream=cp.cuda.get_current_stream().ptr,
    )
    return gram_matrix


def _compute_cov(cov_result: cp.ndarray, gram_matrix: cp.ndarray, mean_x: cp.ndarray) -> cp.ndarray:
    _spca.cov_from_gram(
        gram_matrix,
        mean_x,
        mean_x,
        cov=cov_result,
        ncols=gram_matrix.shape[0],
        stream=cp.cuda.get_current_stream().ptr,
    )
    return cov_result


_mark_genes = cp.ElementwiseKernel(  # type: ignore[attr-defined]  # cupy-stubs
    "I gene", "raw int32 genes", "if (gene >= 0 && gene < genes.size()) atomicExch(&genes[gene], 1);", "svd_mark_genes"
)


def _check_matrix_for_zero_genes(X: spmatrix) -> None:
    gene_ex = cp.zeros(X.shape[1], dtype=cp.int32)
    indices = X.indices[::-1] if X.indices.strides[0] < 0 else X.indices
    if indices.dtype == cp.uint16 or not indices.flags.c_contiguous:
        _mark_genes(indices, gene_ex)
    elif X.nnz > 0:
        _spca.check_zero_genes(
            indices,
            out=gene_ex,
            nnz=X.nnz,
            num_genes=X.shape[1],
            stream=cp.cuda.get_current_stream().ptr,
        )
    _check_gene_counts(gene_ex)


def _check_gene_counts(counts: cp.ndarray) -> None:
    if cp.any(counts == 0):
        raise ValueError("There are genes with zero expression. Please remove them before running PCA.")


_sum_csr_duplicates = cp.ElementwiseKernel(  # type: ignore[attr-defined]
    "int64 start, int64 stop, raw int64 order, raw T data",
    "T total",
    """
    using Acc = typename PcaAccumulator<T>::type;
    Acc sum = 0;
    for (long long j = start; j < stop; ++j) sum += Acc(data[order[j]]);
    total = sum;
    """,
    "pca_sum_csr_duplicates",
    preamble="""
    template <typename T> struct PcaAccumulator { using type = double; };
    template <typename T> struct PcaAccumulator<complex<T>> { using type = complex<double>; };
    """,
)

_CSR_SORT_BATCH_NNZ = 1 << 20


def _canonical_csr_rows(ptr, cols, data, out_cols, out_data):
    # Lexsort is stable, so duplicate values are summed in input order.
    rows = cp.searchsorted(ptr[1:], cp.arange(cols.size, dtype=ptr.dtype), side="right")
    order = cp.lexsort(cp.stack((cols, rows)))
    sorted_cols = cols[order]
    boundary = cp.empty(cols.size + 1, dtype=cp.bool_)
    boundary[1:-1] = sorted_cols[1:] != sorted_cols[:-1]
    boundary[ptr] = True
    bounds = cp.flatnonzero(boundary)
    count = bounds.size - 1
    if count == cols.size:
        out_cols[:count] = sorted_cols
        out_data[:count] = data[order]
        return ptr, count
    starts = bounds[:-1]
    out_cols[:count] = sorted_cols[starts]
    _sum_csr_duplicates(starts, bounds[1:], order, data, out_data[:count])
    return cp.searchsorted(starts, ptr).astype(ptr.dtype, copy=False), count


def _trim_capacity(X, nnz):
    """CuPy counts allocated slots, but only indptr[-1] entries belong to rows."""
    if nnz == X.data.size == X.indices.size:
        return X
    X = copy(X)
    X.data, X.indices = X.data[:nnz], X.indices[:nnz]
    return X


def _prepare_csr(X):
    """CuPy column slicing and the PCA kernels use contiguous buffers and a common index type."""
    arrays = X.indices, X.indptr, X.data
    if X.indices.dtype == X.indptr.dtype and all(a.flags.c_contiguous for a in arrays):
        return X
    index_dtype = cp.promote_types(X.indices.dtype, X.indptr.dtype)
    X = copy(X)
    X.indices = cp.ascontiguousarray(X.indices, dtype=index_dtype)
    X.indptr = cp.ascontiguousarray(X.indptr, dtype=index_dtype)
    X.data = cp.ascontiguousarray(X.data)
    return X


def _to_csr(X):
    """Convert CuPy sparse input without coalescing duplicates or reading unused slots."""
    if X.format == "coo" and X.nnz:
        # Keep equal coordinates in input order until the shared CSR sort.
        # CuPy's direct conversion would already sum duplicates.
        order = cp.argsort(X.row)
        ptr = cp.searchsorted(X.row[order], cp.arange(X.shape[0] + 1))
        return csr_matrix((X.data[order], X.col[order], ptr), shape=X.shape)
    # cuSPARSE reads the allocated length as nnz, including unused CSC slots.
    if X.format == "csc":
        X = _prepare_csr(_trim_capacity(X, int(X.indptr[-1])))
    return X.tocsr()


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


def _csr_order(X):
    """Trim unused slots and check row order, retaining the workspace for SVD sorting."""
    # CuPy can retain both ordering flags after indices are replaced.
    # The Gram and SVD kernels require strictly increasing columns in every row.
    if not X.nnz:
        return _trim_capacity(X, int(X.indptr[-1])), None, True, True
    # Check both directions together. A single equal pair rules out both
    # fast paths because coalescing must preserve the order of duplicates.
    order = cp.empty((2, X.shape[0]), dtype=cp.bool_)
    _row_order(X.indptr, X.indices, order[0], order[1], size=X.shape[0] * 32)
    # Read the logical length with the order flags in a single synchronization.
    nnz, ascending, descending = cp.concatenate((X.indptr[-1:], order.all(axis=1))).get()
    return _trim_capacity(X, nnz), order, ascending, descending


def _canonical_csr(X):
    X, _, ascending, _ = _csr_order(X)
    X = _prepare_csr(X)
    if not ascending:
        return _sort_csr(X)
    view = copy(X)
    view.has_canonical_format = True
    return view


def _sort_csr(X):
    """Stable sort and coalesce CSR rows, including SVD's compact column indices."""
    # Bound sort scratch by processing whole rows, including any oversized row.
    nnz = X.nnz
    batch = min(_CSR_SORT_BATCH_NNZ, max(1 << 14, nnz // 8))
    targets = cp.arange(batch, nnz, batch, dtype=X.indptr.dtype)
    cuts = cp.searchsorted(X.indptr, targets, side="right") - 1
    ends = cp.stack((cuts, X.indptr[cuts]), axis=1).get().tolist()
    ends.append((X.shape[0], nnz))
    result = copy(X)
    result.indices = cp.empty_like(X.indices)
    result.data = cp.empty_like(X.data)
    result.indptr = cp.empty_like(X.indptr)
    row = start = written = 0
    for next_row, stop in ends:
        if start == stop:
            continue
        rows = slice(row, next_row + 1)
        ptr, count = _canonical_csr_rows(
            X.indptr[rows] - start,
            X.indices[start:stop],
            X.data[start:stop],
            result.indices[written:],
            result.data[written:],
        )
        result.indptr[rows] = ptr + written
        written += count
        row, start = next_row, stop
    if written < nnz:
        result.indices = result.indices[:written].copy()
        result.data = result.data[:written].copy()
    result.has_canonical_format = True
    return result


def _csr_mean(x):
    rows, cols = x.shape
    partial = cp.empty((min(1024, rows), cols), dtype=cp.float64)
    _spca.pca_column_sums(x.indptr, x.indices, x.data, partial, cp.cuda.get_current_stream().ptr)
    return partial.sum(axis=0) / rows

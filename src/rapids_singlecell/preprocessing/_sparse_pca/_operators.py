"""Sparse products for SVD with optional implicit mean centering."""

from __future__ import annotations

from functools import cache

import cupy as cp
from cupyx.scipy.sparse import issparse
from cupyx.scipy.sparse.linalg import LinearOperator

from ._csr_adjoint import _centered_panel, _CSRAdjoint, _shift_entry
from ._csr_canonical import _CompactCSR, _long_rows, _prepare_svd_csr

_accumulator = """
template <typename T> struct SvdAccumulator { using type = T; };
template <> struct SvdAccumulator<float> { using type = double; };
template <> struct SvdAccumulator<complex<float>> { using type = complex<double>; };
template <typename T> __device__ bool needs_wide_sum(T) { return false; }
__device__ bool needs_wide_sum(complex<float> x) { return !isfinite(x.real()) || !isfinite(x.imag()); }
__device__ bool needs_wide_sum(float x) { return !isfinite(x); }
"""

_squared_magnitude = """
__device__ double squared_magnitude(double x, double scale = 1) { return (x * scale) * x; }
template <typename T> __device__ double squared_magnitude(complex<T> x, double scale = 1) {
    return squared_magnitude(double(x.real()), scale) + squared_magnitude(double(x.imag()), scale);
}
"""
_sum_squares = cp.ReductionKernel(
    "T x, float64 scale",
    "float64 out",
    "squared_magnitude(x, scale)",
    "a + b",
    "out = a",
    "0",
    "svd_sum_squares",
    preamble=_squared_magnitude,
)
_column_norm_single = cp.ReductionKernel(
    "T x",
    "R out",
    "squared_magnitude(x)",
    "a + b",
    "out = sqrt(a)",
    "0",
    "svd_column_norm",
    reduce_type="double",
    preamble=_squared_magnitude,
)


# Widening before squaring is sufficient for single precision. A double
# singular value may fit even when its square exceeds the float64 range.
_column_norm_double = cp.ReductionKernel(
    "T x",
    "float64 out",
    "abs(x)",
    "hypot(a, b)",
    "out = a",
    "0",
    "svd_column_norm_double",
)


def _column_norm(scores, *, out):
    kernel = _column_norm_double if out.dtype == cp.float64 else _column_norm_single
    return kernel(scores, axis=0, out=out)


def _adjoint_dot(A):
    """Apply the adjoint without requiring a transpose operator to implement conj()."""
    if isinstance(A, LinearOperator):
        return A.H.dot
    transpose = A.T
    dot = transpose.dot if hasattr(transpose, "dot") else transpose.__matmul__
    if A.dtype.kind == "c":
        return lambda x: dot(x.conj()).conj()
    return dot


def _svd_flip(U, Vh):
    """Make the largest entry in each left singular vector real and nonnegative."""
    pivots = U[cp.argmax(cp.abs(U), axis=0), cp.arange(U.shape[1])]
    pivots[pivots == 0] = 1
    phases = pivots / cp.abs(pivots) if U.dtype.kind == "c" else cp.sign(pivots)
    U *= phases.conj()
    Vh *= phases[:, None]


# Short rows share a warp. Long rows use a full block. For byte IDs the
# row offsets identify which 256-feature tile each entry belongs to.
_csr_matvec = cp.ElementwiseKernel(
    "raw I rows, raw J cols, raw B bounds, raw X data, raw V rhs, int32 threads, raw S shifts, raw O offset",
    "raw T out",
    """
    const ptrdiff_t row = i / threads, start = rows[row], stop = rows[row + 1];
    const int lane = threadIdx.x % 32;
    // Keep the small shifted terms separate until the rank-one offset
    // has been subtracted, even when the ordinary dot product is huge.
    double sum = 0, centered = 0;
    auto add = [&](ptrdiff_t j, ptrdiff_t col) {
        if (shifts.ndim == 2 && shifts[2*col] != 0)
            centered += shift_entry(double(data[j]), col, shifts) * double(rhs[col]);
        else
            sum += double(data[j]) * double(rhs[col]);
    };
    auto write = [&]() {
        out[row] = shifts.ndim == 2 ? (T(sum) - T(offset[0])) + centered : sum;
    };
    if (sizeof(J) == 1) {
        const int tid = threadIdx.x;
        __shared__ int ends[256];
        ends[tid] = tid < bounds.shape()[0] ? bounds[tid * (rows.size()-1) + row] : stop - start;
        __syncthreads();
        // Look up four feature IDs concurrently and preserve accumulation order.
        #pragma unroll 4
        for (int k = tid; k < stop - start; k += 256) {
            int tile = 0;
            #pragma unroll
            for (int step = 128; step; step /= 2)
                if (k >= ends[tile + step - 1]) tile += step;
            add(start + k, 256 * tile + cols[start + k]);
        }
    } else {
        for (ptrdiff_t j = start + i % threads; j < stop; j += threads) add(j, cols[j]);
    }
    const int width = min(threads, 32);
    const unsigned mask = width == 8 ? 0xffu << (lane / 8 * 8) : 0xffffffffu;
    for (int delta = width / 2; delta; delta /= 2) {
        sum += __shfl_down_sync(mask, sum, delta, width);
        if (shifts.ndim == 2) centered += __shfl_down_sync(mask, centered, delta, width);
    }
    if (threads <= 32) {
        if (lane % threads == 0) write();
    } else {
        __shared__ double partial[8], shifted[8];
        if (!lane) {
            partial[threadIdx.x / 32] = sum;
            if (shifts.ndim == 2) shifted[threadIdx.x / 32] = centered;
        }
        __syncthreads();
        if (!threadIdx.x) {
            sum = centered = 0;
            for (int w = 0; w < 8; ++w) {
                sum += partial[w];
                if (shifts.ndim == 2) centered += shifted[w];
            }
            write();
        }
        __syncthreads();
    }
    """,
    "svd_csr_matvec",
    preamble=_shift_entry,
)


# Lanes read adjacent RHS columns. With two columns per lane, a single CSR
# index and value serve up to 64 RHS columns.
@cache
def _csr_matmat(columns_per_lane, *, shuffle):
    return cp.ElementwiseKernel(
        "raw I indptr, raw J indices, raw X data, raw V rhs, int64 width, int64 tiles",
        "raw T out",
        """
        using Acc = typename SvdAccumulator<T>::type;
        const ptrdiff_t tile = i / blockDim.x, row = tile / tiles;
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;
        const ptrdiff_t col = (tile % tiles) * (32 * COLS) + lane;
        const ptrdiff_t stop = indptr[row + 1];
        Acc sums[COLS] = {};
        // Each of the four warps handles every fourth entry. Long real
        // rows use coalesced reads and broadcast each pair within the warp.
        for (ptrdiff_t base = indptr[row]; base < stop; base += 32) {
            #if SHUFFLE
            const ptrdiff_t pos = base + lane;
            const auto idx = pos < stop ? indices[pos] : J(0);
            const X val = pos < stop ? data[pos] : X(0);
            #endif
            T group[COLS] = {};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int src = k * 4 + warp;
                #if SHUFFLE
                const ptrdiff_t off = ptrdiff_t(__shfl_sync(0xffffffff, idx, src)) * width + col;
                const T value = __shfl_sync(0xffffffff, val, src);
                #else
                if (base + src >= stop || col >= width) continue;
                const ptrdiff_t off = ptrdiff_t(indices[base + src]) * width + col;
                const T value = T(data[base + src]);
                #endif
                #pragma unroll
                for (int c = 0; c < COLS; ++c)
                    if (col + 32 * c < width && base + src < stop)
                        group[c] += value * T(rhs[off + 32 * c]);
            }
            #pragma unroll
            for (int c = 0; c < COLS; ++c) sums[c] += group[c];
        }
        __shared__ Acc partial[COLS][4][32];
        #pragma unroll
        for (int c = 0; c < COLS; ++c) partial[c][warp][lane] = sums[c];
        __syncthreads();
        if (warp == 0) {
            #pragma unroll
            for (int c = 0; c < COLS; ++c) {
                if (col + 32 * c < width) {
                    Acc total = 0;
                    for (int w = 0; w < warps; ++w) total += partial[c][w][lane];
                    // A float32 group can overflow before opposite-signed terms cancel.
                    if (needs_wide_sum(T(total))) {
                        total = 0;
                        for (ptrdiff_t j = indptr[row]; j < stop; ++j)
                            total += Acc(data[j]) * Acc(rhs[ptrdiff_t(indices[j]) * width + col + 32 * c]);
                    }
                    out[row * width + col + 32 * c] = total;
                }
            }
        }
        __syncthreads();
        """,
        f"svd_csr_matmat_{columns_per_lane}_{int(shuffle)}",
        preamble=_accumulator + f"#define COLS {columns_per_lane}\n#define SHUFFLE {int(shuffle)}\n",
    )


def _csr_dot(X, V, *, reverse_output=False, shifts=None, offset=None):
    """Compute a bitwise reproducible CSR vector or block product."""
    if V.ndim not in (1, 2) or V.shape[0] != X.shape[1]:
        raise ValueError("dimension mismatch")
    dtype = cp.result_type(X.dtype, V.dtype)
    out = cp.empty((X.shape[0], *V.shape[1:]), dtype=dtype)
    # Write directly to logical order so the caller can undo the view
    # without copying a tall score matrix or QR input.
    if reverse_output:
        out = out[::-1]
    width = 1 if V.ndim == 1 else V.shape[1]
    V = cp.ascontiguousarray(V)
    long_rows = _long_rows(X)
    if width == 1 and dtype in (cp.float32, cp.float64):
        threads = 256 if long_rows else (8 if X.nnz <= 16 * X.shape[0] else 32)
        # Full-width IDs need no lookup. Pass an existing array for the unused argument.
        cols, bounds = (X.low, X.bounds) if isinstance(X, _CompactCSR) and X.low is not None else (X.indices, X.indptr)
        if shifts is None:
            shifts = offset = X.indptr
        _csr_matvec(
            X.indptr, cols, bounds, X.data, V, threads, shifts, offset, out, size=X.shape[0] * threads, block_size=256
        )
    else:
        columns_per_lane = 2 if width > 32 else 1
        tile_width = 32 * columns_per_lane
        tiles = (width + tile_width - 1) // tile_width
        threads = 128
        _csr_matmat(columns_per_lane, shuffle=long_rows and dtype.kind == "f")(
            X.indptr, X.indices, X.data, V, width, tiles, out, size=X.shape[0] * tiles * threads, block_size=threads
        )
    return out


_PANEL_CAPACITY = 1 << 18  # 2 MiB of float64 entries


def _centered_tile(X, sel, hi, lo, *, start, stop):
    if not (issparse(X) or isinstance(X, _CompactCSR)):
        return (X[start:stop, sel] - hi) - lo
    panel = cp.empty((stop - start, sel.size), dtype=cp.result_type(X.dtype, cp.float64))
    _centered_panel(X.indptr, X.indices, X.data, sel, hi, lo, start, sel.size, panel)
    return panel


def _add_centered_columns(X, V, out, precise_center, *, adjoint, cached=None):
    """Multiply sensitive columns after centering individual values in bounded tiles."""
    columns, mean, low = precise_center
    if cached is not None:
        if adjoint:
            out[columns] = cached.T @ V
        else:
            out += cached @ V[columns]
        return
    capacity = _PANEL_CAPACITY
    for col in range(0, columns.size, capacity):
        sel = columns[col : col + capacity]
        hi, lo = mean[col : col + capacity], low[col : col + capacity]
        step = max(1, capacity // sel.size)
        if adjoint:
            total = cp.zeros((sel.size, *V.shape[1:]), dtype=cp.result_type(out.dtype, cp.float64))
        else:
            weights = V[sel]
        for start in range(0, X.shape[0], step):
            stop = min(start + step, X.shape[0])
            panel = _centered_tile(X, sel, hi, lo, start=start, stop=stop)
            if adjoint:
                total += panel.T @ V[start:stop]
            else:
                out[start:stop] += panel @ weights
        if adjoint:
            out[sel] = total


def _centered_dot(X, V, mean, precise_center, *, excluded=None, cached=None, rows_reversed=False):
    rhs = V
    if excluded is None and precise_center is not None:
        excluded = precise_center[0]
    if excluded is not None:
        rhs = V.copy()
        rhs[excluded] = 0
    out = _csr_dot(X, rhs, reverse_output=rows_reversed) if issparse(X) or isinstance(X, _CompactCSR) else X.dot(rhs)
    if mean is not None:
        offset = mean @ rhs
        if offset.dtype == out.dtype:
            out -= offset
        else:
            out = out - offset
    if precise_center is not None:
        _add_centered_columns(X, V, out, precise_center, adjoint=False, cached=cached)
    return out[::-1] if rows_reversed else out


def mean_centered_operator(
    X, mean: cp.ndarray | None = None, *, adjoint=None, precise_center=None, training_center=None, rows_reversed=False
) -> LinearOperator:
    """Apply X and its adjoint from the same CSR data, optionally subtracting the column means.

    Pass ``rows_reversed=True`` when X stores observations in reverse order.
    Columns in ``training_center`` are centered directly or constant and
    therefore excluded from the rank-one mean correction.
    """
    if adjoint is None:
        X, reversed_by_sort = _prepare_svd_csr(X)
        rows_reversed ^= reversed_by_sort
        adjoint = _CSRAdjoint(X)
    excluded = training_center[0] if training_center is not None else None
    cached = shifts = None
    # Both directions reuse the same panel throughout the fit if it fits
    # in the existing tile budget. Held-out rows are never cached.
    if precise_center is not None and X.shape[0] * precise_center[0].size <= _PANEL_CAPACITY:
        cached = _centered_tile(X, *precise_center, start=0, stop=X.shape[0])
    elif (
        precise_center is not None
        and training_center is not None
        and mean is not None
        and X.shape[1] > 1
        and adjoint.index is None
    ):
        # Multi-feature training columns selected for precise centering
        # are fully stored. Center each entry in the Lanczos vector kernels
        # instead of rebuilding a large panel on every iteration.
        columns, hi, lo = training_center
        shifts = cp.zeros((X.shape[1], 2), dtype=cp.float64)
        shifts[columns, 0] = hi
        shifts[columns, 1] = lo
        # The fused vector products use the full RHS. Exclude columns
        # already centered in the kernel from both mean corrections.
        mean = mean.copy()
        mean[columns] = 0

    adjoint_mean = mean.conj() if mean is not None else None

    def matmat(V):
        if shifts is not None and V.ndim == 1 and V.dtype.kind != "c":
            out = _csr_dot(X, V, reverse_output=rows_reversed, shifts=shifts, offset=mean @ V)
            return out[::-1] if rows_reversed else out
        return _centered_dot(X, V, mean, precise_center, excluded=excluded, cached=cached, rows_reversed=rows_reversed)

    def rmatmat(V):
        physical = V[::-1] if rows_reversed else V
        vector_shifts = shifts if V.ndim == 1 else None
        result = adjoint.dot(physical, shifts=vector_shifts)
        if adjoint_mean is not None:
            offset = adjoint_mean[:, None] if V.ndim == 2 else adjoint_mean
            sum_dtype = cp.float64 if V.dtype == cp.float32 else None
            sums = V.sum(axis=0, dtype=sum_dtype).astype(result.dtype, copy=False)
            result = result - offset * sums
        if vector_shifts is not None:
            return result
        if excluded is not None:
            result[excluded] = 0
        if precise_center is not None:
            _add_centered_columns(X, physical, result, precise_center, adjoint=True, cached=cached)
        return result

    return LinearOperator(
        shape=X.shape,
        matvec=matmat,
        rmatvec=rmatmat,
        matmat=matmat,
        rmatmat=rmatmat,
        dtype=X.dtype,
    )

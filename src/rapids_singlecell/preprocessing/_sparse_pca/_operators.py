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
def _csr_matmat(columns_per_lane, *, shuffle, lanes):
    return cp.ElementwiseKernel(
        "raw I indptr, raw J indices, raw X data, raw V rhs, int64 width, int64 tiles, raw S shifts, raw O offset",
        "raw T out",
        """
        using Acc = typename SvdAccumulator<T>::type;
        const ptrdiff_t tile = i / blockDim.x, row = tile / tiles;
        const int lane = threadIdx.x % LANES, group_id = threadIdx.x / LANES;
        const ptrdiff_t col = (tile % tiles) * (32 * COLS) + lane;
        const ptrdiff_t stop = indptr[row + 1];
        Acc sums[COLS] = {}, centered[COLS] = {};
        // Each of the four groups handles every fourth entry. Long real
        // rows use coalesced reads and broadcast each pair within the warp.
        for (ptrdiff_t base = indptr[row]; base < stop; base += 32) {
            #if SHUFFLE
            // Half warps still cooperate on the same 32-entry load.
            const ptrdiff_t pos = base + threadIdx.x % 32;
            const auto idx = pos < stop ? indices[pos] : J(0);
            // The dense RHS often fits 32-bit indexing even when the CSR has
            // billions of entries. Broadcast its row offset once per entry.
            using Index = typename decltype(rhs)::index_t;
            const Index rhs_row = Index(idx) * Index(width);
            // Subtract the two-part mean once before broadcasting an entry to all RHS columns.
            using Entry = cuda::std::conditional_t<shifts.ndim == 2, Acc, T>;
            const Entry val = pos < stop ? shift_entry(Entry(data[pos]), idx, shifts) : Entry(0);
            const unsigned direct_mask = shifts.ndim == 2 ? __ballot_sync(0xffffffff, shifts[2*idx] != 0) : 0;
            if (direct_mask == 0xffffffffu && base + 32 <= stop) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const ptrdiff_t off = __shfl_sync(0xffffffff, rhs_row, 4*k + group_id);
                    const Acc value = __shfl_sync(0xffffffff, val, 4*k + group_id);
                    #pragma unroll
                    for (int c = 0; c < COLS; ++c)
                        if (col + 32*c < width)
                            centered[c] += value * Acc(rhs[off + col + 32*c]);
                }
                continue;
            }
            #endif
            T group[COLS] = {};
            Acc direct_group[COLS] = {};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int src = k * 4 + group_id;
                #if SHUFFLE
                const ptrdiff_t off = __shfl_sync(0xffffffff, rhs_row, src) + col;
                const Entry value = __shfl_sync(0xffffffff, val, src);
                const bool direct = direct_mask & (1u << src);
                #else
                if (base + src >= stop || col >= width) continue;
                const ptrdiff_t feature = indices[base + src];
                const Acc value = shift_entry(Acc(data[base + src]), feature, shifts);
                const bool direct = shifts.ndim == 2 && shifts[2*feature] != 0;
                const ptrdiff_t off = feature * width + col;
                #endif
                #pragma unroll
                for (int c = 0; c < COLS; ++c) {
                    if (col + 32 * c >= width || base + src >= stop) continue;
                    const T weight = rhs[off + 32 * c];
                    if (direct) direct_group[c] += value * Acc(weight);
                    else group[c] += T(value) * weight;
                }
            }
            #pragma unroll
            for (int c = 0; c < COLS; ++c) {
                sums[c] += group[c];
                if (shifts.ndim == 2) centered[c] += direct_group[c];
            }
        }
        __shared__ Acc partial[COLS][4][LANES], shifted[COLS][4][LANES];
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            partial[c][group_id][lane] = sums[c];
            if (shifts.ndim == 2) shifted[c][group_id][lane] = centered[c];
        }
        __syncthreads();
        if (group_id == 0) {
            #pragma unroll
            for (int c = 0; c < COLS; ++c) {
                if (col + 32 * c < width) {
                    Acc total = 0;
                    for (int w = 0; w < 4; ++w) total += partial[c][w][lane];
                    Acc delta = 0;
                    if (shifts.ndim == 2)
                        for (int w = 0; w < 4; ++w) delta += shifted[c][w][lane];
                    // A float32 group can overflow before opposite-signed terms cancel.
                    if (needs_wide_sum(T(total))) {
                        total = delta = 0;
                        for (ptrdiff_t j = indptr[row]; j < stop; ++j) {
                            const ptrdiff_t f = indices[j];
                            const Acc weight = rhs[f * width + col + 32 * c];
                            if (shifts.ndim == 2 && shifts[2*f] != 0)
                                delta += shift_entry(Acc(data[j]), f, shifts) * weight;
                            else total += Acc(data[j]) * weight;
                        }
                    }
                    // As in matvec, cancel the ordinary mean before adding small centered terms.
                    if (shifts.ndim == 2) total = Acc(T(total) - T(offset[col + 32 * c])) + delta;
                    out[row * width + col + 32 * c] = total;
                }
            }
        }
        __syncthreads();
        """,
        f"svd_csr_matmat_{columns_per_lane}_{int(shuffle)}",
        preamble="#include <cuda/std/type_traits>\n"
        + _accumulator
        + _shift_entry
        + f"#define COLS {columns_per_lane}\n#define LANES {lanes}\n#define SHUFFLE {int(shuffle)}\n",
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
    if shifts is None:
        shifts = offset = X.indptr
    if width == 1 and dtype in (cp.float32, cp.float64):
        threads = 256 if long_rows else (8 if X.nnz <= 16 * X.shape[0] else 32)
        # Full-width IDs need no lookup. Pass an existing array for the unused argument.
        cols, bounds = (X.low, X.bounds) if isinstance(X, _CompactCSR) and X.low is not None else (X.indices, X.indptr)
        _csr_matvec(
            X.indptr, cols, bounds, X.data, V, threads, shifts, offset, out, size=X.shape[0] * threads, block_size=256
        )
    else:
        columns_per_lane = 2 if width > 32 else 1
        tile_width = 32 * columns_per_lane
        tiles = (width + tile_width - 1) // tile_width
        shuffle = long_rows and dtype.kind == "f"
        lanes = 16 if shuffle and width <= 16 else 32
        threads = 4 * lanes
        _csr_matmat(columns_per_lane, shuffle=shuffle, lanes=lanes)(
            X.indptr,
            X.indices,
            X.data,
            V,
            width,
            tiles,
            shifts,
            offset,
            out,
            size=X.shape[0] * tiles * threads,
            block_size=threads,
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
    elif precise_center is not None and training_center is not None and mean is not None and X.shape[1] > 1:
        # Multi-feature training columns selected for precise centering
        # are fully stored. Center each entry in the sparse product kernels
        # instead of rebuilding a large panel on every iteration.
        columns, hi, lo = training_center
        shifts = cp.zeros((X.shape[1], 2), dtype=cp.float64)
        shifts[columns, 0] = hi
        shifts[columns, 1] = lo
        # The fused products use the full RHS. Exclude columns
        # already centered in the kernel from both mean corrections.
        mean = mean.copy()
        mean[columns] = 0

    adjoint_mean = mean.conj() if mean is not None else None

    def matmat(V):
        if shifts is not None and V.dtype.kind != "c":
            out = _csr_dot(X, V, reverse_output=rows_reversed, shifts=shifts, offset=mean @ V)
            return out[::-1] if rows_reversed else out
        return _centered_dot(X, V, mean, precise_center, excluded=excluded, cached=cached, rows_reversed=rows_reversed)

    def rmatmat(V):
        physical = V[::-1] if rows_reversed else V
        result = adjoint.dot(physical, shifts=shifts)
        if adjoint_mean is not None:
            offset = adjoint_mean[:, None] if V.ndim == 2 else adjoint_mean
            sum_dtype = cp.float64 if V.dtype == cp.float32 else None
            sums = V.sum(axis=0, dtype=sum_dtype).astype(result.dtype, copy=False)
            result = result - offset * sums
        if shifts is not None:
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

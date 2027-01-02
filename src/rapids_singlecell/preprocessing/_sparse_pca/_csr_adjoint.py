"""Deterministic adjoint products directly from canonical CSR rows."""

from __future__ import annotations

from functools import cache

import cupy as cp

from . import _csr_column_index
from ._csr_adjoint_block import _block_adjoint
from ._csr_canonical import _CompactCSR, _ignore_oom, _long_rows, _use_tile_bounds

_TILE = 256
_LONG_TILE = 1024
_THREADS = 64
_PARTIAL_BYTES = 128 << 20
_BLOCK_ROWS = 2048

_lower_bound = """
template <typename Columns, typename I>
__device__ I gene_lower_bound(const Columns& cols, I lo, I hi, ptrdiff_t key) {
    while (lo < hi) {
        const I mid = lo + (hi - lo) / 2;
        if (cols[mid] < key) lo = mid + 1; else hi = mid;
    }
    return lo;
}
"""

# The search table contains row-relative positions, never matrix values.
_bounds_kernel = cp.ElementwiseKernel(  # type: ignore[attr-defined]  # cupy-stubs
    "raw I rows, raw J cols, int64 n_bounds, int64 interval",
    "B bound",
    """
    const ptrdiff_t row = i / n_bounds, col = (i % n_bounds) * interval;
    const I start = rows[row], stop = rows[row + 1];
    bound = gene_lower_bound(cols, start, stop, col + interval) - start;
    """,
    "svd_csr_gene_bounds",
    preamble=_lower_bound,
)


_span_lookup = (
    _lower_bound
    + """
// With exact=false the caller stops scanning at col1 within the enclosing interval.
template <bool exact, typename Rows, typename Columns, typename Bounds, typename I>
__device__ void gene_tile_span(const Rows& rows, const Columns& cols, const Bounds& bounds,
        ptrdiff_t r, ptrdiff_t nrows, ptrdiff_t ncols, ptrdiff_t col0, ptrdiff_t col1,
        ptrdiff_t interval, I& a, I& b) {
    const I start = rows[r], stop = rows[r + 1];
    const ptrdiff_t bucket = col0 / interval;
    a = bucket ? start + bounds[(bucket - 1)*nrows + r] : start;
    b = (bucket + 1)*interval < ncols ? start + bounds[bucket*nrows + r] : stop;
    // Byte columns restart at zero in each 256-feature interval.
    if (col0 % interval) a = gene_lower_bound(cols, a, b, sizeof(cols[a]) == 1 ? col0 % 256 : col0);
    if (exact && col1 % interval && col1 < ncols) b = gene_lower_bound(cols, a, b, col1);
}
"""
)


_reference_row = cp.ElementwiseKernel(  # type: ignore[attr-defined]  # cupy-stubs
    "raw I rows, raw J cols, raw X data, int64 row",
    "X reference",
    """
    const I stop = rows[row+1], j = gene_lower_bound(cols, rows[row], stop, i);
    reference = j < stop && cols[j] == i ? data[j] : X(0);
    """,
    "svd_csr_reference_row",
    preamble=_lower_bound,
)

_column_mean = cp.ElementwiseKernel(  # type: ignore[attr-defined]  # cupy-stubs
    "raw float64 sums, raw float64 counts, raw float64 magnitudes, raw X refs, int64 nrows, "
    "raw I starts, raw J keys, raw R rows, raw X data, float64 scale, int64 ncols, int32 groups, int32 pos_bits, "
    "int32 workers",
    "raw float64 means, raw float64 lows, raw float64 zeros, raw int32 sensitive",
    """
    const ptrdiff_t col = i / workers;
    const int lane = threadIdx.x % workers;
    const double count = counts[col], shifted_sum = sums[col], reference = refs[col];
    const double missing = nrows - count;
    const double shifted = fma(-missing, reference, shifted_sum);
    const double offset = shifted / nrows;
    double total = fma(count, reference, shifted_sum);
    // Shifting a column with opposite signs can erase a small net sum.
    // Only rescan columns with severe cancellation, using Neumaier summation.
    const double bound = magnitudes[col] + fabs(reference) * count;
    // An overflowing bound can flag even a constant column, whose shifted sum is exact.
    const bool cancelled = isfinite(bound) && bound > 0 && fabs(total) <= 0x1p-26 * bound;
    if (cancelled) {
        double sum = 0, correction = 0;
        if (groups) {
            // Occupied positions are already in row order within each group.
            const auto mask = (1ULL << pos_bits) - 1;
            for (int g = 0; g < groups; ++g) {
                const ptrdiff_t bucket = g * ncols + col;
                const I end = starts[bucket + 1];
                for (ptrdiff_t j = ptrdiff_t(starts[bucket]) + lane; j < end; j += workers) {
                    const auto key = keys[j];
                    const auto pos = (key & mask) + (sizeof(J) == 4 ? rows[key >> pos_bits] : 0);
                    neumaier_add(data[pos], sum, correction);
                }
            }
        } else {
            for (ptrdiff_t r = lane; r < nrows; r += workers) {
                const I stop = starts[r + 1], j = gene_lower_bound(keys, starts[r], stop, col);
                if (j < stop && keys[j] == col) neumaier_add(data[j], sum, correction);
            }
        }
        // Tall inputs assign a full block to the column. Preserve the low
        // terms when joining thread-local sums in a fixed reduction tree.
        if (workers > 1) {
            __shared__ double2 parts[256];
            parts[lane] = make_double2(sum, correction);
            __syncthreads();
            for (int step = workers / 2; step; step /= 2) {
                if (lane < step) {
                    const auto other = parts[lane + step];
                    neumaier_add(other.x, sum, correction);
                    neumaier_add(other.y, sum, correction);
                    parts[lane] = make_double2(sum, correction);
                }
                __syncthreads();
            }
        }
        total = sum + correction;
    }
    if (lane) continue;
    double mean, low;
    if (cancelled || missing > count) {
        mean = total / nrows;
        low = fma(-double(nrows), mean, total) / nrows;
    } else {
        mean = reference + offset;
        const double y = mean - reference;
        // Recover the rounding errors in both the addition and the division.
        low = (reference - (mean - y)) + (offset - y) + fma(-double(nrows), offset, shifted) / nrows;
    }
    means[col] = mean;
    lows[col] = low;
    zeros[col] = (missing * scale * mean) * mean;
    // A missing zero is a full-scale deviation. With a single feature,
    // centering directly also preserves residuals below one ulp of its mean.
    // Start candidates at 2 (constant). Any deviation lowers this to 1
    // (center directly) or 0 (ordinary projection) in the energy pass.
    sensitive[col] = missing == 0 && mean != 0 ? 2 : 0;
    if (ncols == 1) sensitive[col] = missing && mean != 0 ? 1 : 2;
    """,
    "svd_csr_column_mean",
    preamble=_lower_bound
    + """
    __device__ void neumaier_add(double x, double& sum, double& correction) {
        const double t = sum + x;
        correction += fabs(sum) >= fabs(x) ? (sum - t) + x : (x - t) + sum;
        sum = t;
    }
    """,
)

_centered_energy = cp.ElementwiseKernel(  # type: ignore[attr-defined]  # cupy-stubs
    "raw X data, raw I cols, raw float64 mean, raw float64 low, raw float64 zeros, "
    "int64 nnz, int64 ncols, int64 stride, float64 scale",
    "float64 partial, raw int32 sensitive",
    """
    double energy = 0;
    for (ptrdiff_t col = i; col < ncols; col += stride) energy += zeros[col];
    for (ptrdiff_t j = i; j < nnz; j += stride) {
        const I col = cols[j];
        const double delta = (double(data[j]) - mean[col]) - low[col];
        // Bound cancellation by the largest centered deviation, independent of
        // row order. Use a panel when projection would lose over a third of
        // the significand. Sparse columns have already been ruled out above.
        constexpr double tol = sizeof(X) == 4 ? 0x1p-8 : 0x1p-18;
        if (delta != 0 && (ncols == 1 || (zeros[col] == 0 && mean[col] != 0)))
            atomicMin(&sensitive[col], ncols > 1 && fabs(delta) > tol * fabs(mean[col]) ? 0 : 1);
        energy += (delta * scale) * delta;
    }
    partial = energy;
    """,
    "svd_csr_centered_energy",
)

_centered_panel = cp.ElementwiseKernel(  # type: ignore[attr-defined]  # cupy-stubs
    "raw I rows, raw J cols, raw X data, raw K selected, raw float64 mean, raw float64 low, int64 row0, int64 width",
    "T value",
    """
    const ptrdiff_t row = row0 + i / width, k = i % width;
    const K col = selected[k];
    const I end = rows[row + 1], j = gene_lower_bound(cols, rows[row], end, col);
    const T x = j < end && cols[j] == col ? T(data[j]) : T(0);
    value = (x - T(mean[k])) - T(low[k]);
    """,
    "svd_centered_panel",
    preamble=_lower_bound,
)


def _select_center(sensitive, mean, low):
    selected = cp.flatnonzero(sensitive)
    if not selected.size:
        return None, None
    # Training constants may vary in held-out rows. Keep their precise
    # centers for transform, but never materialize them in a fit panel.
    center = selected, mean[selected], low[selected]
    varying = cp.flatnonzero(sensitive[selected] == 1)
    if varying.size == selected.size:
        return center, center
    return center, tuple(values[varying] for values in center) if varying.size else None


# CuPy specializes raw arguments by rank. A 1-D placeholder (indptr)
# compiles out the shifts entirely for ordinary sparse products.
_shift_entry = """
template <typename Acc, typename Shifts>
__device__ Acc shift_entry(Acc x, ptrdiff_t col, const Shifts& shifts) {
    if (Shifts::ndim == 2) return (x - Acc(shifts[2*col])) - Acc(shifts[2*col+1]);
    return x;
}
"""


# Each warp owns its counters and resolves write conflicts in lane order.
@cache
def _adjoint_kernel(width, lanes, *, moments, wide_block, tile):
    return cp.ElementwiseKernel(
        "raw I rows, raw J cols, raw X data, raw B bounds, raw V rhs, int64 nrows, int64 ncols, "
        "int64 ntiles, int64 interval, int64 groups, int64 rhs_width, int64 rhs_start, "
        "int64 row_start, int64 row_stop, raw S shifts",
        "raw A out",
        _block_adjoint
        if wide_block
        else """
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        const ptrdiff_t block = i / blockDim.x, group = block / ntiles, tile = block % ntiles;
        const ptrdiff_t col0 = tile * TILE, col1 = min(col0 + TILE, ptrdiff_t(ncols));
        const ptrdiff_t start = nrows * group / groups, stop = nrows * (group + 1) / groups;
        __shared__ A sums[WARPS][TILE][WIDTH];
        for (int f = lane; f < TILE; f += 32)
            for (int k = 0; k < WIDTH; ++k) sums[warp][f][k] = A(0);
        __syncwarp();
        for (ptrdiff_t first = start + warp * 32; first < stop; first += WARPS * 32) {
            const ptrdiff_t r = first + lane;
            I a = 0, b = 0;
            if (r < stop) {
                gene_tile_span<true>(rows, cols, bounds, r, nrows, ncols, col0, col1, interval, a, b);
            }
            // Pack occupied row spans so a cluster of features in a few
            // rows doesn't leave most of the warp idle.
            int count = min(ptrdiff_t(32), stop - first);
            #if LANES < 32 && WIDTH == 1
            __shared__ int slots[WARPS][32];
            const unsigned active = __ballot_sync(0xffffffff, a < b);
            count = __popc(active);
            if (a < b) slots[warp][__popc(active & ((1u << lane) - 1))] = lane;
            __syncwarp();
            #endif
            for (int t = 0; t < count; t += 32 / LANES) {
                const int row = t + lane / LANES;
                int slot = row;
                #if LANES < 32 && WIDTH == 1
                slot = row < count ? slots[warp][row] : 0;
                #endif
                const ptrdiff_t begin = __shfl_sync(0xffffffff, a, slot);
                ptrdiff_t end = __shfl_sync(0xffffffff, b, slot);
                if (row >= count) end = begin;
                A weights[WIDTH];
                if (LANES < 32 && !MOMENTS && row < count)
                    for (int k = 0; k < WIDTH; ++k)
                        weights[k] = rhs_start+k < rhs_width ? A(rhs[(first+slot)*rhs_width+rhs_start+k]) : A(0);
                auto add = [&](int f, A value) {
                    #if MOMENTS
                    sums[warp][f][0] += value - A(rhs[col0 + f]);
                    sums[warp][f][1] += A(1);
                    sums[warp][f][2] += abs(value);
                    #else
                    value = shift_entry(value, col0 + f, shifts);
                    #pragma unroll
                    for (int k = 0; k < WIDTH; ++k)
                        if (rhs_start+k < rhs_width)
                            sums[warp][f][k] += value * (LANES < 32 ? weights[k] :
                                                          A(rhs[(first+slot)*rhs_width+rhs_start+k]));
                    #endif
                };
                if (LANES == 32) {
                    for (ptrdiff_t j = begin + lane; j < end; j += 32)
                        add(cols[j] - J(col0), A(data[j]));
                } else {
                    // On collision only the first lane advances. The others
                    // retry the same entry in the next deterministic round.
                    ptrdiff_t j = begin + lane % LANES;
                    while (__any_sync(0xffffffff, j < end)) {
                        const int f = j < end ? int(cols[j] - J(col0)) : TILE;
                        const A value = j < end ? A(data[j]) : A(0);
                        const unsigned peers = __match_any_sync(0xffffffff, f);
                        if (j < end && lane == __ffs(peers) - 1) {
                            add(f, value);
                            j += LANES;
                        }
                        __syncwarp();
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();
        for (int f = threadIdx.x; f < col1 - col0; f += blockDim.x)
            for (int k = 0; k < WIDTH; ++k) {
                A sum = 0;
                for (int w=0; w<WARPS; ++w) sum += sums[w][f][k];
                out[(group*ncols+col0+f)*WIDTH+k] = sum;
            }
        __syncthreads();
        """,
        f"svd_csr_adjoint_{tile}_{width}_{lanes}_{int(moments)}_{int(wide_block)}",
        preamble=_span_lookup
        + _shift_entry
        + f"#define TILE {tile}\n#define WIDTH {width}\n#define LANES {lanes}\n"
        + f"#define WARPS {_THREADS // 32}\n#define MOMENTS {int(moments)}",
    )


class _CSRAdjoint:
    """Apply the conjugate transpose and compute column moments from canonical CSR."""

    def __init__(self, X, *, use_index=True):
        self.X = X
        self._vector_cache = None
        self._use_index = use_index
        nrows, ncols = X.shape
        self.columns = X.indices
        if isinstance(X, _CompactCSR) and X.low is not None:
            self.columns = X.low
            self.bounds = X.bounds
            self.interval = _TILE
            self.index = None
            return
        # With few entries per tile, indexing only occupied positions avoids
        # searching every row for every feature tile on each iteration.
        # Indexed and tiled reductions each have a fixed summation order,
        # but switching between them on a memory retry can change rounding.
        self.index = None
        if use_index and not _use_tile_bounds(X):
            with _ignore_oom():
                self.index = _csr_column_index._ColumnIndex.build(X)
        if self.index is not None:
            return
        # Longer rows amortize one lookup over a wider span. Vector products
        # can use the full span while blocks search within it as needed.
        self.interval = _LONG_TILE if ncols > _LONG_TILE and _use_tile_bounds(X) else _TILE
        # Limit the lookup table independently of index compaction. A binary
        # search handles subdivisions of wider intervals on demand.
        max_offset = int(cp.diff(X.indptr).max()) if ncols > 65535 and nrows else max(ncols, 1)
        offset_dtype = cp.min_scalar_type(max_offset)
        limit = min(1 << 30, X.data.nbytes // 8)
        while nrows * ((ncols - 1) // self.interval) * offset_dtype.itemsize > limit:
            self.interval *= 2
        n_bounds = max(0, (ncols - 1) // self.interval)
        self.bounds = cp.empty((n_bounds, nrows), dtype=offset_dtype)
        if self.bounds.size:
            # Search adjacent boundaries of the same CSR row together.
            # Keep the table contiguous by row for the product kernels.
            _bounds_kernel(X.indptr, X.indices, n_bounds, self.interval, self.bounds.T)

    @property
    def has_optional_index(self):
        """Whether disabling indexing would release a column index or cached byte IDs."""
        return self.index is not None or (self._vector_cache is not None and self._vector_cache[1] is not self.columns)

    def _vector_workspace(self, shape, dtype):
        """Reuse Lanczos partial sums on the same stream to avoid synchronizing allocators."""
        stream = cp.cuda.get_current_stream()
        if self._vector_cache is not None:
            owner, columns, parts = self._vector_cache
            if stream == owner and parts.dtype == dtype and parts.shape == shape:
                return columns, parts
            return self.columns, cp.empty(shape, dtype=dtype)

        parts = cp.empty(shape, dtype=dtype)
        columns = self.columns
        # Wide matrices retain 32-bit feature IDs for the forward product.
        # With exact 256-column spans, the adjoint needs only the low byte.
        if self._use_index and self.interval == _TILE and columns.itemsize >= 4 and self.X.shape[1] > 65535:
            if self.bounds.nbytes + columns.size <= _csr_column_index._INDEX_BYTES:
                with _ignore_oom():
                    columns = columns.astype(cp.uint8)
        self._vector_cache = stream, columns, parts
        return columns, parts

    def _run(self, rhs, *, moments, shifts=None):
        X = self.X
        nrows, ncols = X.shape
        cols = 3 if moments else (1 if rhs.ndim == 1 else rhs.shape[1])
        dtype = cp.dtype(cp.float64) if moments else cp.result_type(X.dtype, rhs.dtype)
        acc_dtype = cp.dtype(cp.complex128 if dtype.kind == "c" else cp.float64)
        out = cp.empty((ncols, cols), dtype=dtype)
        if not out.size or not nrows:
            out.fill(0)
            return out
        if self.index is not None:
            return self.index.product(X, rhs, out, moments=moments, shifts=shifts)
        # Limit partial sums to half the size of the values buffer (1 MiB
        # minimum budget) or a single group. Choose both block width and row
        # splits from the input to keep the tiled reduction independent of
        # whether column IDs were encoded as bytes.
        budget = min(_PARTIAL_BYTES, max(1 << 20, X.data.nbytes // 2))
        max_width = budget // (ncols * acc_dtype.itemsize)
        row_tiles = nrows * ((ncols + _TILE - 1) // _TILE)
        sparse_tiles = X.nnz < 8 * row_tiles
        # On long rows, stage even narrow randomized panels to avoid
        # rescanning the original column IDs for every four vectors.
        wide_block = dtype.kind == "f" and (
            cols >= 24 or (cols >= 16 and 8 * X.nnz >= nrows * ncols) or (cols >= 10 and _use_tile_bounds(X))
        )
        if wide_block:
            width = 16 if cols <= 16 else 32 if cols <= 32 else 64
            tile, threads = 32, 128
        else:
            width = 3 if moments else min(4, cols, max(1, max_width))
            tile, threads = _TILE, _THREADS
            if width == 1 and sparse_tiles:
                # Match the lookup interval so sparse vectors need no binary
                # searches. Keep enough row groups to fill the device.
                tile = min(self.interval, 512)
                max_width = min(max_width, max(1, 4096 * tile // ncols))
            elif (width == 1 or moments) and _long_rows(X) and ncols > _LONG_TILE:
                # Three double accumulators per feature would consume
                # 48 KiB of shared memory per block on a 1024-feature tile.
                if not moments:
                    tile = min(self.interval, _LONG_TILE)
                # A few thousand blocks saturate the device. Further row splits
                # just add partial outputs and reduction traffic.
                max_width = min(max_width, max(1, (16 << 20) // (ncols * acc_dtype.itemsize)))
        groups = min((nrows + 63) // 64, max(1, max_width // width))
        ntiles = (ncols + tile - 1) // tile
        if wide_block:
            # Tall Lanczos panels need more row groups to distribute work
            # evenly. Keep their partial sums within one panel and the
            # input-based budget above. Use at least four groups if possible.
            target = 16 << 20
            if cols == 32:
                target = max(target, rhs.nbytes)
            group_bytes = ncols * min(width, cols) * acc_dtype.itemsize
            groups = min(groups, max(4, target // group_bytes))
        shape = (groups, ncols, min(width, cols))
        if wide_block and groups == 1:
            # One group accumulates in double on chip. Write the final values
            # directly, even when a panel of partial sums would exceed the budget.
            columns, parts = self.columns, out
        elif rhs.ndim == 1 and not moments:
            columns, parts = self._vector_workspace(shape, acc_dtype)
        else:
            columns, parts = self.columns, cp.empty(shape, dtype=acc_dtype)
        if rhs.ndim == 2 and rhs.strides[1] != rhs.itemsize:
            rhs = cp.ascontiguousarray(rhs)
        # Share a warp across rows when a tile has few entries per row.
        # Narrow blocks that revisit each tile benefit up to eight entries.
        lanes = 32
        if sparse_tiles and width == 1:
            lanes = 8
        elif X.nnz <= 4 * row_tiles or (sparse_tiles and cols > width):
            lanes = 1
        kernel = _adjoint_kernel(width, lanes, moments=moments, wide_block=wide_block, tile=tile)
        # Keep feature tiles on nearby rows so they reuse the same RHS
        # and CSR cache lines. Multiple groups already have double partial
        # sums to carry across launches without changing the reduction.
        rows = (nrows + groups - 1) // groups
        step = _BLOCK_ROWS if wide_block and groups > 1 and _long_rows(X) else rows
        for start in range(0, cols, width):
            for row in range(0, rows, step):
                kernel(
                    X.indptr,
                    columns,
                    X.data,
                    self.bounds,
                    rhs,
                    nrows,
                    ncols,
                    ntiles,
                    self.interval,
                    groups,
                    cols,
                    start,
                    row,
                    row + step,
                    X.indptr if shifts is None else shifts,
                    parts,
                    size=groups * ntiles * threads,
                    block_size=threads,
                )
            if parts is out:
                continue
            count = min(width, cols - start)
            if groups == 1:
                out[:, start : start + count] = parts[0, :, :count]
            elif cols <= width:
                parts.sum(axis=0, dtype=acc_dtype, out=out)
            else:
                out[:, start : start + count] = parts.sum(axis=0)[:, :count]
        return out

    def dot(self, V, *, shifts=None):
        if V.ndim not in (1, 2) or V.shape[0] != self.X.shape[0]:
            raise ValueError("dimension mismatch")
        if self.X.dtype.kind == "c":
            out = self._run(V.conj(), moments=False).conj()
        else:
            out = self._run(V, moments=False, shifts=shifts)
        return out[:, 0] if V.ndim == 1 else out

    def centered_stats(self, *, scale=1.0, reference_row=0, check_genes=False):
        """Return column means and the centered sum of squares scaled before reduction."""
        X = self.X
        nrows, ncols = X.shape
        self.precise_center = self.fit_center = None
        if not nrows:
            return cp.full(ncols, cp.nan, dtype=cp.float64), cp.asarray(0, dtype=cp.float64)
        # Center relative to an observed row to retain small differences even
        # when a column's mean lies between two representable values.
        reference = _reference_row(X.indptr, X.indices, X.data, reference_row, size=ncols)
        sums, counts, magnitude = self._run(reference, moments=True).T
        if check_genes:
            from ._helper import _check_gene_counts

            _check_gene_counts(counts)
        # A zero group count selects ordinary CSR row searches. When a column
        # index exists, revisit only its stored entries to resolve cancellation.
        index = self.index
        if index is None or index.sparse:
            starts, keys, groups, pos_bits = X.indptr, X.indices, 0, 0
        else:
            starts, keys, groups, pos_bits = index.starts, index.keys, index.groups, index.pos_bits
        # Only tall columns need a cooperative rescan. Keep one thread per
        # column for short indexed lists on very wide matrices.
        workers = 256 if nrows >= 4096 and (not groups or X.nnz >= 64 * ncols) else 1
        mean = cp.empty(ncols, dtype=cp.float64)
        low, zeros = cp.empty((2, ncols), dtype=cp.float64)
        sensitive = cp.empty(ncols, dtype=cp.int32)
        _column_mean(
            sums,
            counts,
            magnitude,
            reference,
            nrows,
            starts,
            keys,
            X.indptr,
            X.data,
            scale,
            ncols,
            groups,
            pos_bits,
            workers,
            mean,
            low,
            zeros,
            sensitive,
            size=ncols * workers,
            block_size=256,
        )
        # Coalesced partial sums bound the reduction workspace to 2 MiB.
        stride = min(1 << 18, (max(X.nnz, ncols) + 15) // 16)
        energy = cp.empty(stride, dtype=cp.float64)
        # No row boundaries enter this reduction. Traverse the original
        # buffers contiguously even when CSR rows are viewed in reverse.
        data, indices = X.data, X.indices
        if data.strides[0] < 0:
            data, indices = data[::-1], indices[::-1]
        _centered_energy(data, indices, mean, low, zeros, X.nnz, ncols, stride, scale, energy, sensitive)
        self.precise_center, self.fit_center = _select_center(sensitive, mean, low)
        return mean, energy.sum()

"""Index occupied entries by feature for repeated products with very sparse CSR matrices."""

from __future__ import annotations

import cupy as cp

_INDEX_BYTES = 128 << 20
_GROUP_BITS = 21

# Order entries in each row group by (column, row, position in CSR data).
# The values stay in CSR so both directions read the same data.
_pack = cp.ElementwiseKernel(  # type: ignore[attr-defined]  # cupy-stubs
    "raw I rows, raw J cols, int32 row_bits, int32 pos_bits, int64 ncols, bool compact",
    "raw uint64 keys",
    """
    const ptrdiff_t r = i / 32;
    for (ptrdiff_t j = ptrdiff_t(rows[r]) + i % 32; j < rows[r+1]; j += 32) {
        const auto col = static_cast<unsigned long long>(cols[j]);
        const auto bucket = (r >> row_bits) * ncols + col;
        const auto local_row = r & ((1ULL << row_bits) - 1);
        const auto pos = compact ? j - rows[r] : j;
        keys[j] = (((bucket << row_bits) | local_row) << pos_bits) | pos;
    }
    """,
    "svd_pack_csr_positions",
)

# Lanes split a column in a fixed reduction tree. For a block, adjacent
# lanes handle adjacent right-hand sides.
_product = cp.ElementwiseKernel(  # type: ignore[attr-defined]  # cupy-stubs
    "raw K keys, raw int32 starts, raw I rows, raw X data, raw V rhs, int32 row_bits, int32 pos_bits, bool sparse, "
    "int64 width, int32 tile, int32 lanes, bool moments, int64 ncols, int32 groups, raw S shifts",
    "raw T out",
    """
    const ptrdiff_t tiles = (width + tile - 1) / tile;
    const ptrdiff_t slot = (i / lanes) / tiles;
    const ptrdiff_t col = sparse ? static_cast<unsigned long long>(keys[starts[slot]]) >> (pos_bits + row_bits) : slot;
    const int lane = threadIdx.x % lanes;
    const ptrdiff_t k = ((i / lanes) % tiles) * tile + lane % tile;
    const ptrdiff_t row0 = (col / ncols) << row_bits;
    const auto row_mask = (1ULL << row_bits) - 1, pos_mask = (1ULL << pos_bits) - 1;
    using Acc = typename Wide<T>::type;
    Acc hi = 0, lo = 0;
    if (shifts.ndim == 2) {
        // Split vector products write a separate copy of each column per
        // row group. All groups use the same two-part column mean.
        const ptrdiff_t offset = 2 * (col % ncols);
        hi = Acc(shifts[offset]);
        lo = Acc(shifts[offset + 1]);
    }
    Acc sum = 0;
    double magnitude = 0;
    ptrdiff_t count = 0;
    if (k < width) {
        for (int g = 0; g < groups; ++g) {
            const ptrdiff_t bucket = slot + g * ncols;
            const ptrdiff_t begin = starts[bucket], end = starts[bucket + 1];
            count += end - begin;
            const ptrdiff_t base = row0 + (ptrdiff_t(g) << row_bits);
            for (ptrdiff_t j = begin + lane / tile; j < end; j += lanes / tile) {
                const auto key = keys[j];
                const auto r = base + ((key >> pos_bits) & row_mask);
                const auto pos = (key & pos_mask) + (sizeof(K) == 4 ? rows[r] : 0);
                Acc x = data[pos];
                if (moments) {
                    sum += x - Acc(rhs[col]);
                    magnitude += abs(x);
                } else {
                    if (shifts.ndim == 2) x = (x - hi) - lo;
                    sum += x * Acc(rhs[r * width + k]);
                }
            }
        }
    }
    // A final warp may contain fewer than eight four-lane columns.
    const unsigned mask = lanes == 4 ? 0xfu << (threadIdx.x % 32 - lane) : 0xffffffffu;
    for (int delta = lanes / 2; delta >= tile; delta /= 2) {
        sum += shift_down(sum, delta, mask, lanes);
        if (moments) magnitude += shift_down(magnitude, delta, mask, lanes);
    }
    if (lane < tile && k < width) {
        if (moments) {
            out[3 * col] = sum;
            out[3 * col + 1] = count;
            out[3 * col + 2] = magnitude;
        } else {
            out[col * width + k] = sum;
        }
    }
    """,
    "svd_indexed_csr_adjoint",
    preamble="""
    template <typename T> struct Wide { using type = double; };
    template <typename T> struct Wide<complex<T>> { using type = complex<double>; };
    __device__ double shift_down(double x, int d, unsigned mask, int width) {
        return __shfl_down_sync(mask, x, d, width);
    }
    __device__ complex<double> shift_down(complex<double> x, int d, unsigned mask, int width) {
        return {shift_down(x.real(), d, mask, width), shift_down(x.imag(), d, mask, width)};
    }
    """,
)


class _ColumnIndex:
    """Group occupied CSR positions in deterministic column and row order."""

    @classmethod
    def build(cls, X):
        nrows, ncols = map(int, X.shape)
        nnz = int(X.nnz)
        # Amortize sorting for small panels or sparsely occupied 256-column tiles.
        # Cap the permanent index, including its column boundaries, at 128 MiB.
        if not nnz or ncols < 256:
            return None
        if (8 if nnz <= 1 << 20 else 64) * nnz > nrows * ncols:
            return None
        row_bits, pos_bits = (nrows - 1).bit_length(), (nnz - 1).bit_length()
        # Keep each vector product's scattered reads local to a slice of CSR
        # data. About two million entries per group fit the working set in L2.
        if nnz >= 64 * ncols:
            row_bits -= min(row_bits, max(0, pos_bits - _GROUP_BITS))
        groups = ((nrows - 1) >> row_bits) + 1
        buckets = groups * ncols
        # Even the largest allowed position fits in int32. If most columns
        # are empty, store boundaries for occupied columns only.
        boundaries = 4 * (min(nnz, buckets) + 1)
        compact = 8 * nnz + boundaries > _INDEX_BYTES or buckets.bit_length() + row_bits + pos_bits > 64
        if compact:
            # The column occupies the high 32 bits until we build starts.
            # Keep just the row and its local offset, using indptr on reads.
            if nnz < ncols or 4 * (nnz + ncols + 1) > _INDEX_BYTES:
                return None
            groups = 1
            row_bits = (nrows - 1).bit_length()
            pos_bits = 32 - row_bits
            if pos_bits < 0 or int(cp.diff(X.indptr).max()) > 1 << pos_bits:
                return None
        return cls(X, row_bits, pos_bits, groups, compact=compact)

    def __init__(self, X, row_bits, pos_bits, groups, *, compact):
        nrows, ncols = X.shape
        self.groups = groups
        self.row_bits = row_bits
        self.pos_bits = pos_bits
        self.keys = cp.empty(X.nnz, dtype=cp.uint64)
        _pack(X.indptr, X.indices, self.row_bits, self.pos_bits, ncols, compact, self.keys, size=nrows * 32)
        self.keys.sort()
        shift = cp.uint64(self.row_bits + self.pos_bits)
        self.sparse = X.nnz < ncols  # Always a single row group.
        if self.sparse:
            boundary = cp.empty(X.nnz + 1, dtype=cp.bool_)
            boundary[0] = boundary[-1] = True
            boundary[1:-1] = (self.keys[1:] >> shift) != (self.keys[:-1] >> shift)
            self.starts = cp.flatnonzero(boundary).astype(cp.int32)
        else:
            edges = cp.arange(ncols * groups + 1, dtype=cp.uint64) << shift
            self.starts = cp.searchsorted(self.keys, edges).astype(cp.int32)
            if compact:
                del edges
                self.keys = self.keys.astype(cp.uint32)

    def product(self, X, rhs, out, *, moments, shifts=None):
        width = 1 if moments else out.shape[1]
        # On smaller feature panels, use more warps to split long columns.
        ncols = out.shape[0]
        max_tile = 4 if ncols <= 4096 and self.keys.size >= 64 * ncols else 32
        tile = min(max_tile, 1 << (width - 1).bit_length())
        # Block products loop over groups to keep workspace independent of
        # the number of right-hand sides. Vector products reduce in two stages.
        split = self.groups > 1 and width == 1 and not moments
        if split:
            dtype = cp.complex128 if out.dtype.kind == "c" else cp.float64
            parts = cp.empty((self.groups, ncols, 1), dtype=dtype)
        else:
            parts = out
        slots = ncols
        if self.sparse:
            out.fill(0)
            slots = self.starts.size - 1
        # A full warp wastes most lanes on very short columns.
        lanes = 4 if width == 1 and self.keys.size <= 16 * slots else 32
        _product(
            self.keys,
            self.starts,
            X.indptr,
            X.data,
            rhs,
            self.row_bits,
            self.pos_bits,
            self.sparse,
            width,
            tile,
            lanes,
            moments,
            ncols,
            1 if split else self.groups,
            X.indptr if shifts is None else shifts,
            parts,
            size=(self.groups if split else 1) * slots * ((width + tile - 1) // tile) * lanes,
        )
        if split:
            parts.sum(axis=0, dtype=dtype, out=out)
        return out

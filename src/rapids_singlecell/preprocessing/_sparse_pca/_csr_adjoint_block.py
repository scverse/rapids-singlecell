"""CSR adjoint kernel for a block of 32 or 64 real right-hand sides."""

from __future__ import annotations

# A CTA stages a 32-cell by 32-feature CSR tile. Each bit records one
# cell for a feature, so warps visit only occupied entries in fixed order.
# Widen once during staging so all lanes reuse the same double value.
_block_adjoint = """
    const ptrdiff_t block = i / blockDim.x, tile = block % ntiles, group = block / ntiles;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int local_row = threadIdx.x / 4, sublane = threadIdx.x % 4;
    const ptrdiff_t first = nrows * group / groups, last = nrows * (group + 1) / groups;
    const ptrdiff_t col0 = tile * 32, col1 = min(col0 + 32, ptrdiff_t(ncols));
    __shared__ unsigned int active[32];
    __shared__ double values[32][32];
    double sums[8][(WIDTH / 32)] = {};
    for (ptrdiff_t row0 = first; row0 < last; row0 += 32) {
        if (!warp) active[lane] = 0;
        __syncthreads();
        const ptrdiff_t row = row0 + local_row;
        I begin = 0, end = 0;
        if (row < last && sublane == 0) {
            gene_tile_span<false>(rows, cols, bounds, row, nrows, ncols, col0, col1, interval, begin, end);
        }
        begin = __shfl_sync(0xffffffff, begin, lane - sublane);
        end = __shfl_sync(0xffffffff, end, lane - sublane);
        for (ptrdiff_t j = ptrdiff_t(begin) + sublane; j < end; j += 4) {
            const ptrdiff_t f = cols[j] - J(col0);
            if (f >= col1 - col0) break;
            values[f][local_row] = shift_entry(double(data[j]), col0 + f, shifts);
            atomicOr(&active[f], 1u << local_row);
        }
        __syncthreads();
        // A warp can reuse each RHS load for all eight features in a full tile.
        unsigned full = 0xffffffffu;
        #pragma unroll
        for (int k = 0; k < 8; ++k) full &= active[4 * k + warp];
        if (full == 0xffffffffu) {
            #pragma unroll 4
            for (int r = 0; r < 32; ++r) {
                #pragma unroll
                for (int q = 0; q < (WIDTH / 32); ++q) {
                    const ptrdiff_t col = rhs_start + 32 * q + lane;
                    if (col >= rhs_width) continue;
                    const ptrdiff_t pos[2] = {row0 + r, col};
                    const double weight = rhs[pos];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) sums[k][q] += values[4 * k + warp][r] * weight;
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int f = 4 * k + warp;
                for (unsigned mask = active[f]; mask; mask &= mask - 1) {
                    const int r = __ffs(mask) - 1;
                    const double value = values[f][r];
                    #pragma unroll
                    for (int q = 0; q < (WIDTH / 32); ++q) {
                        const ptrdiff_t col = rhs_start + 32 * q + lane;
                        if (col < rhs_width) {
                            const ptrdiff_t pos[2] = {row0 + r, col};
                            sums[k][q] += value * double(rhs[pos]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const ptrdiff_t f = col0 + 4 * k + warp;
        if (f < ncols) {
            #pragma unroll
            for (int q = 0; q < (WIDTH / 32); ++q) {
                const ptrdiff_t stride = groups == 1 ? rhs_width : min(ptrdiff_t(WIDTH), ptrdiff_t(rhs_width));
                const ptrdiff_t col = (groups == 1 ? rhs_start : 0) + 32 * q + lane;
                if (col < stride) out[(group * ncols + f) * stride + col] = sums[k][q];
            }
        }
    }
    __syncthreads();
"""

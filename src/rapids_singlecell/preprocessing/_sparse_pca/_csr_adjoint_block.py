"""CSR adjoint kernel for a block of up to 64 real right-hand sides."""

from __future__ import annotations

# A CTA stages a 32-cell by 32-feature CSR tile. Each bit records one
# cell for a feature, so warps visit only occupied entries in fixed order.
# Widen once during staging so all lanes reuse the same double value.
_block_adjoint = """
    const ptrdiff_t block = i / blockDim.x, tile = block % ntiles, group = block / ntiles;
    // A half warp handles four features for narrow panels, a full warp eight.
    constexpr int lanes = WIDTH < 32 ? 16 : 32;
    constexpr int teams = 128 / lanes, features = 32 / teams;
    const int lane = threadIdx.x % lanes, team = threadIdx.x / lanes;
    const int local_row = threadIdx.x / 4, sublane = threadIdx.x % 4;
    const ptrdiff_t origin = nrows * group / groups, first = origin + row_start;
    const ptrdiff_t last = min(origin + row_stop, nrows * (group + 1) / groups);
    const ptrdiff_t col0 = tile * 32, col1 = min(col0 + 32, ptrdiff_t(ncols));
    __shared__ unsigned int active[32];
    __shared__ double values[32][32];
    double sums[features][WIDTH / lanes] = {};
    // Resume exactly where the previous launch stopped, in double precision.
    auto transfer = [&](bool load) {
        #pragma unroll
        for (int k = 0; k < features; ++k) {
            const ptrdiff_t f = col0 + teams * k + team;
            if (f < ncols) {
                #pragma unroll
                for (int q = 0; q < WIDTH / lanes; ++q) {
                    const ptrdiff_t stride = groups == 1 ? rhs_width : min(ptrdiff_t(WIDTH), ptrdiff_t(rhs_width));
                    const ptrdiff_t col = (groups == 1 ? rhs_start : 0) + lanes * q + lane;
                    if (col >= stride) continue;
                    const ptrdiff_t pos = (group * ncols + f) * stride + col;
                    if (load) sums[k][q] = out[pos];
                    else out[pos] = sums[k][q];
                }
            }
        }
    };
    if (row_start) transfer(true);
    for (ptrdiff_t row0 = first; row0 < last; row0 += 32) {
        if (threadIdx.x < 32) active[threadIdx.x] = 0;
        __syncthreads();
        const ptrdiff_t row = row0 + local_row;
        I begin = 0, end = 0;
        if (row < last && sublane == 0) {
            gene_tile_span<false>(rows, cols, bounds, row, nrows, ncols, col0, col1, interval, begin, end);
        }
        begin = __shfl_sync(0xffffffff, begin, threadIdx.x % 32 - sublane);
        end = __shfl_sync(0xffffffff, end, threadIdx.x % 32 - sublane);
        for (ptrdiff_t j = ptrdiff_t(begin) + sublane; j < end; j += 4) {
            const ptrdiff_t f = cols[j] - J(col0);
            if (f >= col1 - col0) break;
            values[f][local_row] = shift_entry(double(data[j]), col0 + f, shifts);
            atomicOr(&active[f], 1u << local_row);
        }
        __syncthreads();
        // Reuse a single RHS load across the features in a full tile.
        unsigned full = 0xffffffffu;
        #pragma unroll
        for (int k = 0; k < features; ++k) full &= active[teams * k + team];
        if (full == 0xffffffffu) {
            #pragma unroll 4
            for (int r = 0; r < 32; ++r) {
                #pragma unroll
                for (int q = 0; q < WIDTH / lanes; ++q) {
                    const ptrdiff_t col = rhs_start + lanes * q + lane;
                    if (col >= rhs_width) continue;
                    const ptrdiff_t pos[2] = {row0 + r, col};
                    const double weight = rhs[pos];
                    #pragma unroll
                    for (int k = 0; k < features; ++k) sums[k][q] += values[teams * k + team][r] * weight;
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < features; ++k) {
                const int f = teams * k + team;
                for (unsigned mask = active[f]; mask; mask &= mask - 1) {
                    const int r = __ffs(mask) - 1;
                    const double value = values[f][r];
                    #pragma unroll
                    for (int q = 0; q < WIDTH / lanes; ++q) {
                        const ptrdiff_t col = rhs_start + lanes * q + lane;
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
    transfer(false);
    __syncthreads();
"""

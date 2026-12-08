#pragma once

#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>

// CUDA's 64-bit integer atomicAdd overload is for unsigned long long.
using cooc_count_t = unsigned long long;

constexpr int COOC_TILE_WIDTH = 32;
constexpr int COOC_WARP_SIZE = 32;
constexpr int COOC_KEY_THREADS = 256;
constexpr int COOC_COUNT_WARPS = 4;
constexpr int COOC_COUNT_THREADS = COOC_COUNT_WARPS * COOC_WARP_SIZE;
constexpr int COOC_SUPER_SHIFT = 5;
constexpr int COOC_SUPER_SIZE = 1 << COOC_SUPER_SHIFT;
constexpr int COOC_WINDOW_HIST_SIZE = 64;
// Flush per-warp uint32 histograms before they could overflow (2^20 * 1024 =
// 2^30 < 2^32).
constexpr int COOC_MAX_TILES_BEFORE_FLUSH = 1 << 20;

// One warp per radius, with the same FP32 reduction order for every category
// count.
__global__ void cooc_normalize(const cooc_count_t* counts, const int64_t* order,
                               float* marginals, float* out, int k, int bins) {
    int r = blockIdx.x, lane = threadIdx.x;
    size_t cells = static_cast<size_t>(k) * k;
    float* y = out + order[r];
    marginals += static_cast<size_t>(r) * k;

    float total = 0;
    for (size_t idx = lane; idx < cells; idx += COOC_WARP_SIZE) {
        int i = idx / k, j = idx % k;
        size_t pair = static_cast<size_t>(min(i, j)) * k + max(i, j);
        float count = static_cast<float>(counts[pair * bins + r]);
        if (i == j) count += count;  // Both directions of a same-category pair.
        y[idx * bins] = count;
        total += count;
    }
    for (int offset = 16; offset; offset >>= 1)
        total += __shfl_down_sync(0xffffffff, total, offset);
    total = __shfl_sync(0xffffffff, total, 0);
    if (total == 0) return;
    __syncwarp();

    for (int i = lane; i < k; i += COOC_WARP_SIZE) {
        float* row = y + static_cast<size_t>(i) * k * bins;
        float sum = 0;
        for (int j = 0; j < k; ++j) {
            float& value = row[static_cast<size_t>(j) * bins];
            value /= total;
            sum += value;
        }
        marginals[i] = sum;
    }
    __syncwarp();
    for (size_t idx = lane; idx < cells; idx += COOC_WARP_SIZE) {
        float a = marginals[idx / k], b = marginals[idx % k];
        y[idx * bins] = a && b ? (y[idx * bins] / a) / b : 0.0f;
    }
}

__device__ __forceinline__ int cooc_distance_bin(const float* thresholds,
                                                 float d, int lo, int hi) {
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (d <= thresholds[mid])
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo;
}

__device__ __forceinline__ void cooc_warp_minmax(
    float& lo, float& hi, int start_offset = COOC_WARP_SIZE / 2) {
    for (int offset = start_offset; offset > 0; offset >>= 1) {
        lo = fminf(lo, __shfl_down_sync(0xffffffff, lo, offset));
        hi = fmaxf(hi, __shfl_down_sync(0xffffffff, hi, offset));
    }
}

__device__ __forceinline__ float cooc_bbox_near(float2 a, float2 b) {
    return fmaxf(0.0f, fmaxf(a.x - b.y, b.x - a.y));
}

__device__ __forceinline__ float cooc_bbox_far(float2 a, float2 b) {
    return fmaxf(a.y - b.x, b.y - a.x);
}

__device__ __forceinline__ float2 cooc_load_float2(const float* p, size_t idx) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u)
        return reinterpret_cast<const float2*>(p)[idx];
    return make_float2(p[idx * 2], p[idx * 2 + 1]);
}

// One block per dimension computes finite coordinate bounds in a single pass.
__global__ void cooc_spatial_bounds(const float* __restrict__ points, int n,
                                    int dims, float* __restrict__ lower,
                                    float* __restrict__ upper) {
    int d = blockIdx.x;
    if (d >= dims) return;
    float lo = FLT_MAX;
    float hi = -FLT_MAX;
    for (size_t i = threadIdx.x; i < static_cast<size_t>(n); i += blockDim.x) {
        float v = points[i * dims + d];
        if (isfinite(v)) {
            lo = fminf(lo, v);
            hi = fmaxf(hi, v);
        }
    }
    cooc_warp_minmax(lo, hi);
    __shared__ float s_lo[COOC_KEY_THREADS / COOC_WARP_SIZE];
    __shared__ float s_hi[COOC_KEY_THREADS / COOC_WARP_SIZE];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_lo[warp] = lo;
        s_hi[warp] = hi;
    }
    __syncthreads();
    if (warp == 0) {
        constexpr int n_warps = COOC_KEY_THREADS / COOC_WARP_SIZE;
        lo = lane < n_warps ? s_lo[lane] : FLT_MAX;
        hi = lane < n_warps ? s_hi[lane] : -FLT_MAX;
        cooc_warp_minmax(lo, hi, n_warps / 2);
        if (lane == 0) {
            if (lo > hi) {
                lo = 0.0f;
                hi = 0.0f;
            }
            lower[d] = lo;
            upper[d] = hi;
        }
    }
}

// 16-bit x 16-bit -> 32-bit 2D Hilbert curve index for tight spatial tiles.
__device__ __forceinline__ unsigned int cooc_hilbert_2d(unsigned int x,
                                                        unsigned int y) {
    unsigned int d = 0;
#pragma unroll
    for (unsigned int s = 1u << 15; s > 0; s >>= 1) {
        unsigned int rx = (x & s) != 0;
        unsigned int ry = (y & s) != 0;
        d += s * s * ((3u * rx) ^ ry);
        if (ry == 0) {
            if (rx == 1) {
                x = 65535u - x;
                y = 65535u - y;
            }
            unsigned int t = x;
            x = y;
            y = t;
        }
    }
    return d;
}

// Spread 10 bits across 30 bits (positions 0, 3, 6, ..., 27) for 3D Morton
// keys.
__device__ __forceinline__ unsigned int cooc_spread_bits_3d(unsigned int x) {
    x = (x | (x << 16)) & 0x030000ffu;
    x = (x | (x << 8)) & 0x0300f00fu;
    x = (x | (x << 4)) & 0x030c30c3u;
    return (x | (x << 2)) & 0x09249249u;
}

__global__ void cooc_spatial_keys(const float* points, const int* labels,
                                  const float* lower, const float* upper,
                                  unsigned long long* keys, int n, int dims) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(n)) return;
    const float* p = points + i * dims;
    auto quant = [&](int d, float scale) __attribute__((always_inline)) {
        return __float2uint_rz(
            __saturatef((p[d] - lower[d]) / (upper[d] - lower[d])) * scale);
    };
    unsigned int spatial_code;
    if (dims == 1) {
        spatial_code = quant(0, 65535.0f);
    } else if (dims == 2) {
        spatial_code = cooc_hilbert_2d(quant(0, 65535.0f), quant(1, 65535.0f));
    } else {
        spatial_code = cooc_spread_bits_3d(quant(0, 1023.0f)) |
                       (cooc_spread_bits_3d(quant(1, 1023.0f)) << 1) |
                       (cooc_spread_bits_3d(quant(2, 1023.0f)) << 2);
    }
    keys[i] = (static_cast<unsigned long long>(labels[i]) << 32) | spatial_code;
}

struct CoocSpatialTile {
    int begin, category, cat_end;
    unsigned char size;
    bool finite;
};
static_assert(sizeof(CoocSpatialTile) == 16,
              "CoocSpatialTile must remain 16 bytes");

// Each warp describes up to 32 consecutive, spatially sorted cells of one
// category. Bounds hold a (minimum, maximum) pair per coordinate.
__global__ void cooc_build_tiles(const float* points, int dims,
                                 const int* offsets, const int* tile_offsets,
                                 int k, CoocSpatialTile* tiles,
                                 float2* bounds) {
    int tile = blockIdx.x, lane = threadIdx.x;
    int lo = 0, hi = k;
    while (lo + 1 < hi) {
        int mid = lo + (hi - lo) / 2;
        if (tile < tile_offsets[mid])
            hi = mid;
        else
            lo = mid;
    }
    int begin = offsets[lo] + (tile - tile_offsets[lo]) * COOC_TILE_WIDTH;
    int size = min(COOC_TILE_WIDTH, offsets[lo + 1] - begin);
    size_t cell = begin + min(lane, size - 1);
    bool finite = true;
    for (int d = 0; d < dims; ++d) {
        float p = points[cell * dims + d];
        finite = finite && isfinite(p);
        float lower = p, upper = p;
        cooc_warp_minmax(lower, upper);
        if (lane == 0)
            bounds[static_cast<size_t>(tile) * dims + d] =
                make_float2(lower, upper);
    }
    bool all_finite = __all_sync(0xffffffff, finite);
    if (lane == 0)
        tiles[tile] = {begin, lo, tile_offsets[lo + 1],
                       static_cast<unsigned char>(size), all_finite};
}

// Each warp summarizes up to 32 consecutive tiles into one super-tile bounding
// box. If any constituent tile has non-finite coordinates, super_bounds[sup,
// 0].x is stored as NaN so the super-tile is never pruned.
__global__ void cooc_build_super_bounds(
    const CoocSpatialTile* __restrict__ tiles,
    const float2* __restrict__ bounds, int n_tiles, int dims,
    float2* __restrict__ super_bounds) {
    int sup = blockIdx.x;
    int lane = threadIdx.x;
    int base = sup << COOC_SUPER_SHIFT;
    int c = min(base + lane, n_tiles - 1);
    bool all_finite = __all_sync(0xffffffff, tiles[c].finite);
    for (int d = 0; d < dims; ++d) {
        float2 b = bounds[static_cast<size_t>(c) * dims + d];
        float lo = b.x, hi = b.y;
        cooc_warp_minmax(lo, hi);
        if (lane == 0) {
            if (d == 0 && !all_finite) lo = __int_as_float(0x7fc00000);
            super_bounds[static_cast<size_t>(sup) * dims + d] =
                make_float2(lo, hi);
        }
    }
}

__device__ __forceinline__ void cooc_reduce_add_4bytes(unsigned int packed,
                                                       int base_bin,
                                                       int limit_bin, int lane,
                                                       unsigned int* hist) {
    unsigned int even = packed & 0x00ff00ffu;
    unsigned int odd = (packed >> 8) & 0x00ff00ffu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        even += __shfl_down_sync(0xffffffff, even, offset);
        odd += __shfl_down_sync(0xffffffff, odd, offset);
    }
    if (lane == 0) {
        if (base_bin + 0 < limit_bin) hist[base_bin + 0] += (even & 0xffffu);
        if (base_bin + 1 < limit_bin) hist[base_bin + 1] += (odd & 0xffffu);
        if (base_bin + 2 < limit_bin) hist[base_bin + 2] += (even >> 16);
        if (base_bin + 3 < limit_bin) hist[base_bin + 3] += (odd >> 16);
    }
}

// Register-accumulated narrow-span 2D full-tile counter (1 <= S <= 8):
// zero shared-memory atomics inside the 32x32 pair loop.
template <int S>
__device__ __forceinline__ void cooc_count_2d_narrow(
    float ax, float ay, const float4* __restrict__ sb4,
    const float* __restrict__ thresh, int col_lo, int bins, int lane,
    unsigned int* __restrict__ hist) {
    float t[S];
    int c[S];
#pragma unroll
    for (int r = 0; r < S; ++r) {
        t[r] = thresh[col_lo + r];
        c[r] = 0;
    }
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
        float4 bp = sb4[j];
        float dx0 = ax - bp.x, dy0 = ay - bp.y;
        float d20 = fmaf(dx0, dx0, dy0 * dy0);
        float dx1 = ax - bp.z, dy1 = ay - bp.w;
        float d21 = fmaf(dx1, dx1, dy1 * dy1);
#pragma unroll
        for (int r = 0; r < S; ++r) {
            c[r] += (d20 <= t[r]);
            c[r] += (d21 <= t[r]);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < S; ++r)
            c[r] += __shfl_down_sync(0xffffffff, c[r], offset);
    }
    if (lane == 0) {
        int prev = 0;
#pragma unroll
        for (int r = 0; r < S; ++r) {
            hist[col_lo + r] += static_cast<unsigned int>(c[r] - prev);
            prev = c[r];
        }
        if (col_lo + S < bins)
            hist[col_lo + S] += static_cast<unsigned int>(1024 - prev);
    }
}

template <int S>
__device__ __forceinline__ void cooc_count_2d_narrow_dispatch(
    int s, float ax, float ay, const float4* __restrict__ sb4,
    const float* __restrict__ thresh, int col_lo, int bins, int lane,
    unsigned int* __restrict__ hist) {
    if (s == S) {
        cooc_count_2d_narrow<S>(ax, ay, sb4, thresh, col_lo, bins, lane, hist);
    } else if constexpr (S < 8) {
        cooc_count_2d_narrow_dispatch<S + 1>(s, ax, ay, sb4, thresh, col_lo,
                                             bins, lane, hist);
    }
}

// Packed 8-bit register histogram for medium spans (9 <= s <= 15) on full 2D
// tiles: 4-step branchless binary search, zero shared-memory atomics.
__device__ __forceinline__ void cooc_count_2d_packed16(
    float ax, float ay, const float4* __restrict__ sb4,
    const float* __restrict__ thresh, int col_lo, int s, int bins, int lane,
    unsigned int* __restrict__ hist) {
    unsigned int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    const float* th = thresh + col_lo;
    auto tally = [&](float d2) __attribute__((always_inline)) {
        int b = 0;
        if (8 <= s && d2 > th[7]) b = 8;
        if (b + 4 <= s && d2 > th[b + 3]) b += 4;
        if (b + 2 <= s && d2 > th[b + 1]) b += 2;
        if (b + 1 <= s && d2 > th[b]) b += 1;
        unsigned int inc = 1u << ((b & 3) << 3);
        if (b < 8) {
            if (b < 4)
                c0 += inc;
            else
                c1 += inc;
        } else {
            if (b < 12)
                c2 += inc;
            else
                c3 += inc;
        }
    };
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
        float4 bp = sb4[j];
        float dx0 = ax - bp.x, dy0 = ay - bp.y;
        float d20 = fmaf(dx0, dx0, dy0 * dy0);
        float dx1 = ax - bp.z, dy1 = ay - bp.w;
        float d21 = fmaf(dx1, dx1, dy1 * dy1);
        tally(d20);
        tally(d21);
    }
    int lim = min(bins, col_lo + s + 1);
    cooc_reduce_add_4bytes(c0, col_lo + 0, lim, lane, hist);
    cooc_reduce_add_4bytes(c1, col_lo + 4, lim, lane, hist);
    cooc_reduce_add_4bytes(c2, col_lo + 8, lim, lane, hist);
    cooc_reduce_add_4bytes(c3, col_lo + 12, lim, lane, hist);
}

// Fast full-tile 2D loop when col_hi == bins (short-range queries where most
// pairs exceed max_th): float4 broadcast + warp-level early skip.
__device__ __forceinline__ void cooc_count_2d_maxth(
    float ax, float ay, const float4* __restrict__ sb4,
    const float* __restrict__ thresh, int col_lo, int bins, float max_th,
    unsigned int* __restrict__ hist) {
    auto count_one = [&](float bx, float by) __attribute__((always_inline)) {
        float dx = ax - bx, dy = ay - by;
        float d2 = fmaf(dx, dx, dy * dy);
        if (__any_sync(0xffffffff, d2 <= max_th)) {
            if (d2 <= max_th)
                atomicAdd(
                    hist + cooc_distance_bin(thresh, d2, col_lo, bins - 1), 1u);
        }
    };
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
        float4 bp = sb4[j];
        count_one(bp.x, bp.y);
        count_one(bp.z, bp.w);
    }
}

template <int FixedDims, bool FullHist>
__global__ void cooc_count_tiles(const float* __restrict__ points, int n_dims,
                                 const CoocSpatialTile* __restrict__ tiles,
                                 const float2* __restrict__ bounds,
                                 const float2* __restrict__ super_bounds,
                                 int n_tiles,
                                 const float* __restrict__ thresholds, int bins,
                                 int k, bool within_categories,
                                 cooc_count_t* __restrict__ counts, int rank,
                                 int n_devices) {
    int row = rank + blockIdx.x * n_devices;
    if (row >= n_tiles) return;

    CoocSpatialTile a = tiles[row];
    int col_limit = within_categories ? a.cat_end : n_tiles;
    int first_super = row >> COOC_SUPER_SHIFT;
    int last_super = (col_limit + COOC_SUPER_SIZE - 1) >> COOC_SUPER_SHIFT;
    int n_super = last_super - first_super;
    if (static_cast<int>(blockIdx.y) * COOC_COUNT_WARPS >= n_super) return;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int dims = FixedDims ? FixedDims : n_dims;

    // Dynamic shared memory layout:
    //   [FullHist] s_thresh: ((bins + 3) & ~3) floats (16-byte aligned)
    //   [FixedDims == 2] s_b: COOC_COUNT_WARPS * 32 float2s (16-byte aligned)
    //   s_hist: COOC_COUNT_WARPS * hist_stride uint32s
    extern __shared__ unsigned int smem[];
    const float* thresh = thresholds;
    unsigned int* cursor = smem;
    if constexpr (FullHist) {
        float* s_thresh = reinterpret_cast<float*>(cursor);
        for (int b = threadIdx.x; b < bins; b += blockDim.x)
            s_thresh[b] = thresholds[b];
        thresh = s_thresh;
        cursor += (bins + 3) & ~3;
    }
    [[maybe_unused]] float2* sb = nullptr;
    [[maybe_unused]] float4* sb4 = nullptr;
    if constexpr (FixedDims == 2) {
        float2* s_b_all = reinterpret_cast<float2*>(cursor);
        sb = s_b_all + warp * COOC_TILE_WIDTH;
        sb4 = reinterpret_cast<float4*>(sb);
        cursor = reinterpret_cast<unsigned int*>(s_b_all + COOC_COUNT_WARPS *
                                                               COOC_TILE_WIDTH);
    }
    int hist_stride = FullHist ? bins : COOC_WINDOW_HIST_SIZE;
    unsigned int* hist = cursor + warp * hist_stride;
    if constexpr (FullHist) {
        for (int b = lane; b < bins; b += COOC_WARP_SIZE) hist[b] = 0;
        __syncthreads();
    }

    int a_size = a.size;
    size_t i = static_cast<size_t>(a.begin) + min(lane, a_size - 1);
    const float* pa = points + i * dims;

    [[maybe_unused]] float ax = 0.0f, ay = 0.0f, az = 0.0f;
    [[maybe_unused]] float2 abx{}, aby{}, abz{};
    if constexpr (FixedDims == 2) {
        float2 p2 = cooc_load_float2(points, i);
        ax = p2.x;
        ay = p2.y;
        abx = bounds[static_cast<size_t>(row) * 2 + 0];
        aby = bounds[static_cast<size_t>(row) * 2 + 1];
    } else if constexpr (FixedDims == 3) {
        ax = pa[0];
        ay = pa[1];
        az = pa[2];
        abx = bounds[static_cast<size_t>(row) * 3 + 0];
        aby = bounds[static_cast<size_t>(row) * 3 + 1];
        abz = bounds[static_cast<size_t>(row) * 3 + 2];
    }
    float max_th = thresh[bins - 1];

    int n_warps = gridDim.y * COOC_COUNT_WARPS;
    int wid = blockIdx.y * COOC_COUNT_WARPS + warp;
    int base = n_super / n_warps;
    int rem = n_super % n_warps;
    int s_start = first_super + wid * base + min(wid, rem);
    int s_stop = s_start + base + (wid < rem ? 1 : 0);

    auto pair_counts = [&](int col_cat) {
        size_t pair = within_categories
                          ? static_cast<size_t>(a.category)
                          : static_cast<size_t>(a.category) * k + col_cat;
        return counts + pair * bins;
    };

    int cur_cat = -1;
    int cat_tiles = 0;
    auto flush_hist = [&]() {
        if constexpr (FullHist) {
            if (cat_tiles > 0) {
                __syncwarp();
                cooc_count_t* out = pair_counts(cur_cat);
                for (int b = lane; b < bins; b += COOC_WARP_SIZE) {
                    unsigned int v = hist[b];
                    if (v) {
                        atomicAdd(out + b, static_cast<cooc_count_t>(v));
                        hist[b] = 0;
                    }
                }
                cat_tiles = 0;
                __syncwarp();
            }
        }
    };
    auto prepare_cat = [&](int col_cat) {
        if constexpr (FullHist) {
            if (col_cat != cur_cat ||
                cat_tiles >= COOC_MAX_TILES_BEFORE_FLUSH) {
                flush_hist();
                cur_cat = col_cat;
            }
            ++cat_tiles;
        }
    };

    for (int sup_base = s_start; sup_base < s_stop;
         sup_base += COOC_WARP_SIZE) {
        int s_idx = sup_base + lane;
        bool sup_pass = false;
        if (s_idx < s_stop) {
            if (super_bounds == nullptr || !a.finite) {
                sup_pass = true;
            } else if constexpr (FixedDims == 2) {
                float2 sbx = super_bounds[static_cast<size_t>(s_idx) * 2 + 0];
                float2 sby = super_bounds[static_cast<size_t>(s_idx) * 2 + 1];
                if (!isfinite(sbx.x)) {
                    sup_pass = true;
                } else {
                    float nx = cooc_bbox_near(abx, sbx);
                    float ny = cooc_bbox_near(aby, sby);
                    sup_pass = !(fmaf(nx, nx, ny * ny) > max_th);
                }
            } else if constexpr (FixedDims == 3) {
                float2 sbx = super_bounds[static_cast<size_t>(s_idx) * 3 + 0];
                if (!isfinite(sbx.x)) {
                    sup_pass = true;
                } else {
                    float2 sby =
                        super_bounds[static_cast<size_t>(s_idx) * 3 + 1];
                    float2 sbz =
                        super_bounds[static_cast<size_t>(s_idx) * 3 + 2];
                    float nx = cooc_bbox_near(abx, sbx);
                    float ny = cooc_bbox_near(aby, sby);
                    float nz = cooc_bbox_near(abz, sbz);
                    sup_pass = !(fmaf(nx, nx, fmaf(ny, ny, nz * nz)) > max_th);
                }
            } else {
                float2 sb0 =
                    super_bounds[static_cast<size_t>(s_idx) * dims + 0];
                if (!isfinite(sb0.x)) {
                    sup_pass = true;
                } else {
                    float dmin = 0.0f;
                    for (int d = dims - 1; d >= 1; --d) {
                        float2 ab = bounds[static_cast<size_t>(row) * dims + d];
                        float2 sbd =
                            super_bounds[static_cast<size_t>(s_idx) * dims + d];
                        float near = cooc_bbox_near(ab, sbd);
                        dmin = fmaf(near, near, dmin);
                    }
                    float near0 = cooc_bbox_near(
                        bounds[static_cast<size_t>(row) * dims + 0], sb0);
                    dmin = fmaf(near0, near0, dmin);
                    sup_pass = !(dmin > max_th);
                }
            }
        }
        unsigned sup_mask = __ballot_sync(0xffffffff, sup_pass);
        while (sup_mask) {
            int sbit = __ffs(sup_mask) - 1;
            sup_mask &= sup_mask - 1;
            int sup = sup_base + sbit;

            int col_base = sup << COOC_SUPER_SHIFT;
            int c = col_base + lane;
            bool in_range = (c >= row) && (c < col_limit);
            bool pass = false;
            bool exact = false;
            int lo = 0, hi = bins;
            CoocSpatialTile b_tile{};
            if (in_range) {
                b_tile = tiles[c];
                if (a.finite && b_tile.finite) {
                    float dmin = 0.0f, dmax = 0.0f;
                    if constexpr (FixedDims == 2) {
                        float2 bbx = bounds[static_cast<size_t>(c) * 2 + 0];
                        float2 bby = bounds[static_cast<size_t>(c) * 2 + 1];
                        float nx = cooc_bbox_near(abx, bbx);
                        float fx = cooc_bbox_far(abx, bbx);
                        float ny = cooc_bbox_near(aby, bby);
                        float fy = cooc_bbox_far(aby, bby);
                        dmin = fmaf(nx, nx, ny * ny);
                        dmax = fmaf(fx, fx, fy * fy);
                    } else if constexpr (FixedDims == 3) {
                        float2 bbx = bounds[static_cast<size_t>(c) * 3 + 0];
                        float2 bby = bounds[static_cast<size_t>(c) * 3 + 1];
                        float2 bbz = bounds[static_cast<size_t>(c) * 3 + 2];
                        float nx = cooc_bbox_near(abx, bbx);
                        float fx = cooc_bbox_far(abx, bbx);
                        float ny = cooc_bbox_near(aby, bby);
                        float fy = cooc_bbox_far(aby, bby);
                        float nz = cooc_bbox_near(abz, bbz);
                        float fz = cooc_bbox_far(abz, bbz);
                        dmin = fmaf(nx, nx, fmaf(ny, ny, nz * nz));
                        dmax = fmaf(fx, fx, fmaf(fy, fy, fz * fz));
                    } else {
                        for (int d = dims - 1; d >= 0; --d) {
                            float2 ab =
                                bounds[static_cast<size_t>(row) * dims + d];
                            float2 bb =
                                bounds[static_cast<size_t>(c) * dims + d];
                            float near = cooc_bbox_near(ab, bb);
                            float far = cooc_bbox_far(ab, bb);
                            dmin = fmaf(near, near, dmin);
                            dmax = fmaf(far, far, dmax);
                        }
                    }
                    if (!(dmin > max_th)) {
                        pass = true;
                        lo = cooc_distance_bin(thresh, dmin, 0, bins - 1);
                        hi = cooc_distance_bin(thresh, dmax, lo, bins);
                        exact = (lo == hi);
                    }
                } else {
                    pass = true;
                }
            }

            unsigned exact_mask = __ballot_sync(0xffffffff, exact);
            while (exact_mask) {
                int bit = __ffs(exact_mask) - 1;
                exact_mask &= exact_mask - 1;
                int col = col_base + bit;
                int col_lo = __shfl_sync(0xffffffff, lo, bit);
                int col_size =
                    __shfl_sync(0xffffffff, static_cast<int>(b_tile.size), bit);
                int col_cat = __shfl_sync(0xffffffff, b_tile.category, bit);
                int pairs = (row == col) ? (a_size * (a_size - 1) / 2)
                                         : (a_size * col_size);
                if constexpr (FullHist) {
                    prepare_cat(col_cat);
                    if (lane == 0)
                        hist[col_lo] += static_cast<unsigned int>(pairs);
                } else {
                    if (lane == 0)
                        atomicAdd(pair_counts(col_cat) + col_lo,
                                  static_cast<cooc_count_t>(pairs));
                }
            }

            unsigned partial_mask = __ballot_sync(0xffffffff, pass && !exact);
            while (partial_mask) {
                int bit = __ffs(partial_mask) - 1;
                partial_mask &= partial_mask - 1;
                int col = col_base + bit;
                int col_lo = __shfl_sync(0xffffffff, lo, bit);
                int col_hi = __shfl_sync(0xffffffff, hi, bit);
                int col_begin = __shfl_sync(0xffffffff, b_tile.begin, bit);
                int col_size =
                    __shfl_sync(0xffffffff, static_cast<int>(b_tile.size), bit);
                int col_cat = __shfl_sync(0xffffffff, b_tile.category, bit);
                prepare_cat(col_cat);

                size_t ib =
                    static_cast<size_t>(col_begin) + min(lane, col_size - 1);
                [[maybe_unused]] const float* pb = nullptr;
                [[maybe_unused]] float bx = 0.0f, by = 0.0f, bz = 0.0f;
                if constexpr (FixedDims == 2) {
                    sb[lane] = cooc_load_float2(points, ib);
                    __syncwarp();

                    if constexpr (FullHist) {
                        int col_fin =
                            __shfl_sync(0xffffffff, b_tile.finite ? 1 : 0, bit);
                        int s = col_hi - col_lo;
                        bool full = (a_size == COOC_TILE_WIDTH &&
                                     col_size == COOC_TILE_WIDTH &&
                                     row != col && a.finite && col_fin);
                        if (full) {
                            if (col_hi == bins && s > 8 && !isnan(max_th)) {
                                cooc_count_2d_maxth(ax, ay, sb4, thresh, col_lo,
                                                    bins, max_th, hist);
                                continue;
                            }
                            if (s <= 8) {
                                cooc_count_2d_narrow_dispatch<1>(
                                    s, ax, ay, sb4, thresh, col_lo, bins, lane,
                                    hist);
                                continue;
                            }
                            if (s <= 15) {
                                cooc_count_2d_packed16(ax, ay, sb4, thresh,
                                                       col_lo, s, bins, lane,
                                                       hist);
                                continue;
                            }
                        }
                    }
                } else {
                    pb = points + ib * dims;
                    if constexpr (FixedDims == 3) {
                        bx = pb[0];
                        by = pb[1];
                        bz = pb[2];
                    }
                }

                auto pair_dist = [&](int j) __attribute__((always_inline)) {
                    if constexpr (FixedDims == 2) {
                        float2 bp = sb[j];
                        float dx = ax - bp.x;
                        float dy = ay - bp.y;
                        return fmaf(dx, dx, dy * dy);
                    } else if constexpr (FixedDims == 3) {
                        float dx = ax - __shfl_sync(0xffffffff, bx, j);
                        float dy = ay - __shfl_sync(0xffffffff, by, j);
                        float dz = az - __shfl_sync(0xffffffff, bz, j);
                        return fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                    } else {
                        float distance = 0.0f;
                        for (int d = dims - 1; d >= 0; --d) {
                            float delta =
                                pa[d] - __shfl_sync(0xffffffff, pb[d], j);
                            distance = fmaf(delta, delta, distance);
                        }
                        return distance;
                    }
                };

                bool a_valid = lane < a_size;
                if constexpr (FullHist && FixedDims == 3) {
                    if (col_hi == bins && !isnan(max_th)) {
                        for (int j = 0; j < col_size; ++j) {
                            float d2 = pair_dist(j);
                            bool hit = a_valid && (row != col || lane < j) &&
                                       (d2 <= max_th);
                            if (__any_sync(0xffffffff, hit)) {
                                if (hit)
                                    atomicAdd(hist + cooc_distance_bin(
                                                         thresh, d2, col_lo,
                                                         bins - 1),
                                              1u);
                            }
                        }
                        continue;
                    }
                }

                [[maybe_unused]] cooc_count_t* out = nullptr;
                [[maybe_unused]] int width = 0;
                if constexpr (!FullHist) {
                    out = pair_counts(col_cat);
                    width = min(COOC_WINDOW_HIST_SIZE,
                                min(col_hi, bins - 1) - col_lo + 1);
                    for (int b = lane; b < width; b += COOC_WARP_SIZE)
                        hist[b] = 0;
                    __syncwarp();
                }
                for (int j = 0; j < col_size; ++j) {
                    float d2 = pair_dist(j);
                    if (a_valid && (row != col || lane < j)) {
                        int bin = cooc_distance_bin(thresh, d2, col_lo, col_hi);
                        if constexpr (FullHist) {
                            if (bin < bins) atomicAdd(hist + bin, 1u);
                        } else {
                            if (bin - col_lo < width)
                                atomicAdd(hist + (bin - col_lo), 1u);
                            else if (bin < bins)
                                atomicAdd(out + bin, 1ULL);
                        }
                    }
                }
                if constexpr (!FullHist) {
                    __syncwarp();
                    for (int b = lane; b < width; b += COOC_WARP_SIZE) {
                        if (hist[b])
                            atomicAdd(out + col_lo + b,
                                      static_cast<cooc_count_t>(hist[b]));
                    }
                    __syncwarp();
                }
            }
        }
    }
    flush_hist();
}

#pragma once

#include "../minor_cache.cuh"
#include "../minor_workspace.cuh"
#include "kernels_aggr.cuh"

static __device__ int group_workspace[3 + (1 << 19)];

// Pack integers in [-511, 511] into a 12-bit count, a 22-bit biased sum and
// a 30-bit sum of squares. A count wrap forces a retry before publication.
template <int Lanes, typename T, typename IdxT, int MASK>
__global__ void compact_moments_kernel(const IdxT* ptr, const IdxT* idx,
                                       AggrOp<T, MASK> op, MinorRows labels,
                                       int cols, int nnz, int rows,
                                       int* invalid, const float* scale) {
    const int row = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
    if (row >= rows || invalid[0] || (labels.mask && !labels.mask[row])) return;
    const int g = labels.groups[row];
    if (g < 0 || g >= labels.count) return;
    const IdxT start = ptr[row], end = ptr[row + 1];
    if (start < 0 || start >= end || end > nnz) return;
    const bool integral = *scale == 0.f;
    auto* sums = reinterpret_cast<PackedSum*>(op.out_sum);
    auto* squares = reinterpret_cast<PackedSum*>(op.out_sqsum);
    auto* carries = reinterpret_cast<PackedSum*>(op.out_count);
    constexpr bool count = MASK & AGGR_COUNT;
    const int size = cols * labels.count;
    bool bad = false;
    for (int p = (int(start) & ~31) + threadIdx.x % Lanes; p < end;
         p += Lanes) {
        if (p < start) continue;
        const IdxT col = __ldcs(idx + p);
        if (col < 0 || col >= cols) {
            bad = true;
            continue;
        }
        const int k = g * cols + int(col);
        const T v0 = __ldcs(op.data + p);
        if (v0 == 0.) continue;
        const T x = integral ? v0 : v0 * *scale;
        if (integral) {
            if (!(x >= -511 && x <= 511 && x == int(x))) {
                bad = true;
                continue;
            }
            const int v = int(x);
            const auto prior =
                atomicAdd(sums + k, 1ull | (PackedSum(v + 511) << 12) |
                                        (PackedSum(v * v) << 34));
            if ((prior & 4095) == 4095) bad = true;
            continue;
        }
        // Keep both atomics for one bin in the same cache sector. Even
        // bins occupy adjacent slots in sums, odd bins in squares. Leave
        // the last bin in place if its neighbor is outside the arrays.
        auto* sum = ((k & 1) ? squares : sums) + (k & ~1);
        auto* square = (k | 1) < size ? sum + 1 : squares + k;
        if constexpr (sizeof(T) == sizeof(float) && !count) {
            // The 48-bit sum leaves 16 bits for carries from the square.
            // A 26-bit fractional part is exact for FP32 values >= 1/8.
            const float scaled = x * 0x1p26f;
            if (!(x > 0 && x < 4096 && scaled == truncf(scaled))) {
                bad = true;
                continue;
            }
            const auto j = __float2ull_rz(scaled);
            const auto b = j * j;
            const auto q = atomicAdd(square, b);
            const PackedSum hi = __umul64hi(j, j) + (q + b < q);
            const auto a = j | (hi << 48);
            const auto prev = atomicAdd(sum, a);
            if ((prev & ((1ull << 48) - 1)) + j >= (1ull << 48) ||
                prev + a < prev)
                bad = true;
        } else {
            // x and its rounded square need at most 55 and 58
            // fractional bits. Track overflows separately from low words.
            if (!(x >= 0.125 && x < 4096.)) {
                bad = true;
                continue;
            }
            const double sq = __dmul_rn(x, x);
            const PackedSum a =
                count ? (moment_low<3>(x) << 4) | 1 : moment_low<3>(x);
            const PackedSum b = moment_low<6>(sq);
            const auto s = atomicAdd(sum, a);
            const auto q = atomicAdd(square, b);
            const unsigned ha =
                __double2uint_rz(x * (count ? 0x1p-5 : 0x1p-9)) + (s + a < s);
            const unsigned hb = __double2uint_rz(sq * 0x1p-6) + (q + b < q);
            if constexpr (count) {
                // The sum holds four low count bits. The count plane
                // stores 16 sum, 16 count and 32 square carry bits.
                const bool wrap = (s & 15) == 15;
                const PackedSum extra =
                    ha | (PackedSum(wrap) << 16) | (PackedSum(hb) << 32);
                if (extra) {
                    const auto prev = atomicAdd(carries + k, extra);
                    if ((prev & 65535) + ha > 65535 || prev + extra < prev ||
                        (wrap && ((prev >> 16) & 65535) == 65535))
                        bad = true;
                }
            } else {
                // Without a count plane use one scratch word per bin.
                const unsigned extra = ha | (hb << 9);
                if (extra) {
                    const auto prev = atomicAdd(
                        reinterpret_cast<unsigned*>(invalid + 2) + k, extra);
                    if ((prev & 511) + ha > 511 || prev + extra < prev)
                        bad = true;
                }
            }
        }
    }
    if (__any_sync(0xffffffffu, bad) && threadIdx.x % 32 == 0)
        atomicExch(invalid + 1, 1);
}

template <typename T, int MASK>
__global__ void finish_compact_moments(AggrOp<T, MASK> op, int size,
                                       const int* invalid, int* status,
                                       const float* scale) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k == 0 && status) {
        status[0] = invalid[0];
        status[1] = invalid[1];
    }
    const auto active = __ballot_sync(0xffffffffu, k < size);
    if (k >= size || invalid[0] || invalid[1]) return;
    PackedSum a = __double_as_longlong(op.out_sum[k]);
    if (*scale == 0.f) {
        const unsigned n = a & 4095;
        if constexpr (MASK & AGGR_COUNT) op.out_count[k] = n;
        op.out_sum[k] = int((a >> 12) & ((1u << 22) - 1)) - 511 * int(n);
        op.out_sqsum[k] = a >> 34;
        return;
    }
    // All scales are powers of two. Undo the scaling exactly after rounding.
    const double unit = __frcp_rn(*scale);
    const double sq_unit = unit * unit;
    // Exchange one word per lane to restore the requested output planes.
    PackedSum b = __double_as_longlong(op.out_sqsum[k]);
    const PackedSum swap =
        __shfl_xor_sync(active, (k & 1) ? a : b, (k | 1) < size ? 1 : 0);
    if (k & 1)
        a = swap;
    else
        b = swap;
    if constexpr (sizeof(T) == sizeof(float) && !(MASK & AGGR_COUNT)) {
        op.out_sum[k] = double(a & ((1ull << 48) - 1)) * (unit * 0x1p-26);
        op.out_sqsum[k] = wide_square(b, a >> 48) * (sq_unit * 0x1p-52);
    } else if constexpr (!(MASK & AGGR_COUNT)) {
        const unsigned extra = invalid[2 + k];
        op.out_sum[k] = wide_square(a, extra & 511) * (unit * 0x1p-55);
        op.out_sqsum[k] = wide_square(b, extra >> 9) * (sq_unit * 0x1p-58);
    } else {
        const PackedSum extra = __double_as_longlong(op.out_count[k]);
        // Each count wrap incremented the sum by one unit of 2^-55.
        const unsigned wraps = (extra >> 16) & 65535;
        const PackedSum low = (a >> 4) | (extra << 60);
        const unsigned high = ((extra & 65535) >> 4) - (low < wraps);
        op.out_count[k] = (a & 15) + (wraps << 4);
        op.out_sum[k] = wide_square(low - wraps, high) * (unit * 0x1p-55);
        op.out_sqsum[k] = wide_square(b, extra >> 32) * (sq_unit * 0x1p-58);
    }
}

// A strictly ordered row contributes at most once to each column.
// Keep FP32 partial sums exact in FP64: 2^12 terms of magnitude
// <= 2^41, or 2^21 terms of magnitude <= 2^31, after scaling.
// In FP64 use a 64-bit fixed-point sum and a byte for overflow. Check
// each byte on increment, since repeated columns can exceed the limit.
template <int Lanes, bool Cached, typename T, typename IdxT>
__global__ void __launch_bounds__(1024)
    direct_sum_kernel(const IdxT* ptr, const IdxT* idx, AggrOp<T, AGGR_SUM> op,
                      MinorRows labels, int cols, long long nnz, int rows,
                      RowGroups groups, int* invalid,
                      const float* normalization) {
    if (*invalid) return;
    constexpr bool single = sizeof(T) == sizeof(float);
    __shared__ MinorCache<1> cache;
    if constexpr (Cached) cache.clear();
    const float scale =
        *normalization == 0.f ? 1.f : *normalization * (single ? 0x1p27f : 1.f);
    const float limit = rows <= 4096 ? 0x1p41f : 0x1p31f;
    bool bad = false;
    const int n = Cached ? groups.offsets[groups.count] : rows;
    const int lo = Cached ? int((long long)n * blockIdx.x / gridDim.x)
                          : int(blockIdx.x) * (blockDim.x / Lanes);
    const int hi = Cached ? int((long long)n * (blockIdx.x + 1) / gridDim.x)
                          : min(n, lo + int(blockDim.x / Lanes));
    for (int r = lo + threadIdx.x / Lanes; r < hi; r += blockDim.x / Lanes) {
        const int row = Cached ? groups.order[r] : r;
        if (!Cached && labels.mask && !labels.mask[row]) continue;
        const int g = labels.groups[row];
        if (g < 0 || g >= labels.count) continue;
        const IdxT start = ptr[row], end = ptr[row + 1];
        if (start < 0 || start >= end || end > nnz) continue;
        const bool asc = single && idx[start] < idx[end - 1];
        using Position = std::make_unsigned_t<IdxT>;
        // Align long scans to a warp. Evict streamed inputs before
        // the scattered totals that other rows will update.
        const Position begin = Cached || nnz < rows * 64LL
                                   ? Position(start)
                                   : Position(start) & ~Position(31);
        const auto add = [&](Position p, IdxT col, T v) {
            if (p < Position(start)) return;
            if (col < 0 || col >= cols) {
                bad = true;
                return;
            }
            if (single && p > Position(start) &&
                (asc ? idx[p - 1] >= col : idx[p - 1] <= col))
                bad = true;
            const int k = g * cols + int(col);
            if constexpr (single) {
                const float y = v * scale;
                if ((y == 0.f && v != 0.f) ||
                    !(y >= -limit && y <= limit && y == truncf(y))) {
                    bad = true;
                    return;
                }
                if constexpr (Cached) {
                    const int slot = cache.claim(k);
                    if (slot >= 0) {
                        atomicAdd(cache.values[0] + slot,
                                  PackedSum(__float2ll_rz(y)));
                        return;
                    }
                }
                atomicAdd(op.out_sum + k, double(v));
            } else {
                const double x = v * scale;
                if (!(x >= 0.125 && x < 4096.)) {
                    if (v != 0.) bad = true;
                    return;
                }
                const auto delta = moment_low<3>(x);
                auto* sums = reinterpret_cast<PackedSum*>(op.out_sum);
                const auto prior = atomicAdd(sums + k, delta);
                unsigned carry =
                    __double2uint_rz(x * 0x1p-9) + (prior + delta < prior);
                if (carry) {
                    const int bit = (k & 3) * 8;
                    auto* bytes = reinterpret_cast<unsigned*>(invalid + 2);
                    const auto old = atomicAdd(bytes + (k >> 2), carry << bit);
                    if (((old >> bit) & 255) + carry > 255) bad = true;
                }
            }
        };
        // Pair adjacent reads on long FP64 rows. Sliced arrays and
        // incomplete pairs use scalar loads.
        constexpr int width = !single && Lanes >= 128 ? 2 : 1;
#pragma unroll 1
        for (Position p = begin + width * (threadIdx.x % Lanes);
             p < Position(end); p += Lanes * width) {
            if constexpr (width == 2) {
                using Pair =
                    std::conditional_t<sizeof(IdxT) == 4, int2, longlong2>;
                if (p + 1 < Position(end) &&
                    uintptr_t(idx + p) % alignof(Pair) == 0 &&
                    uintptr_t(op.data + p) % alignof(double2) == 0) {
                    const Pair c =
                        __ldcs(reinterpret_cast<const Pair*>(idx + p));
                    const double2 x =
                        __ldcs(reinterpret_cast<const double2*>(op.data + p));
                    add(p, c.x, x.x);
                    add(p + 1, c.y, x.y);
                    continue;
                }
            }
#pragma unroll
            for (int j = 0; j < width; ++j)
                if (p + j < Position(end))
                    add(p + j, __ldcs(idx + p + j), __ldcs(op.data + p + j));
        }
    }
    if constexpr (Cached && single)
        cache.flush([&](int k, int slot) {
            const PackedSum delta = cache.values[0][slot];
            atomicAdd(op.out_sum + k,
                      double((long long)delta) * __frcp_rn(scale));
        });
    if (__any_sync(0xffffffffu, bad) && !(threadIdx.x % 32))
        atomicExch(invalid + 1, 1);
}

// Clear carry words in the same pass that checks the additive outputs.
template <typename T, int MASK>
__global__ void check_direct_outputs(AggrOp<T, MASK> op, int size, int* invalid,
                                     int carry_words) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    PackedSum bits = 0;
    if (k < size) {
        bits = __double_as_longlong(op.out_sum[k]);
        if constexpr (MASK & AGGR_SQSUM)
            bits |= __double_as_longlong(op.out_sqsum[k]);
        if constexpr (MASK & AGGR_COUNT)
            bits |= __double_as_longlong(op.out_count[k]);
    }
    if (k < carry_words) invalid[2 + k] = 0;
    if (__any_sync(0xffffffffu, bits != 0) && !(threadIdx.x % 32))
        atomicExch(invalid, 1);
}

static __global__ void finish_direct_sum(double* sums, int size,
                                         const int* invalid, int* status,
                                         const float* scale) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k == 0 && status) {
        status[0] = invalid[0];
        status[1] = invalid[1];
    }
    if (k >= size || invalid[0] || invalid[1]) return;
    const auto high = reinterpret_cast<const unsigned char*>(invalid + 2)[k];
    const PackedSum low = __double_as_longlong(sums[k]);
    const double unit = *scale == 0.f ? 1. : __frcp_rn(*scale);
    if (high || low) sums[k] = wide_square(low, high) * (unit * 0x1p-55);
}

// A nonempty destination must stay untouched (flag 0). A failed
// speculative update (flag 1) can be discarded before retrying.
static inline bool check_group_status(MinorSync& guard, bool& reset,
                                      int (&status)[2], const int* invalid) {
    if (invalid)
        cuda_check(cudaMemcpyAsync(status, invalid, sizeof(status),
                                   cudaMemcpyDeviceToHost, guard.stream),
                   "read group status");
    guard.finish();
    if (status[0]) return false;
    reset = true;
    return !status[1];
}

template <typename IdxT, typename T, int MASK>
bool try_direct_aggr(const IdxT* ptr, const IdxT* idx, AggrOp<T, MASK> op,
                     int rows, int cols, long long nnz, MinorRows labels,
                     bool& reset, cudaStream_t stream) {
    const int size = cols * labels.count;
    constexpr bool fixed = MASK == AGGR_SUM && sizeof(T) == sizeof(double);
    // Grouping trades a row permutation for better cache locality. It
    // pays off for long rows, especially when outputs exceed 4 MiB.
    const bool grouped =
        MASK == AGGR_SUM && !fixed && labels.count <= 64 &&
        ((rows <= 8192 && nnz >= rows * 256LL) ||
         (rows <= 65536 && size > (1 << 19) && nnz >= rows * 512LL));
    constexpr bool pair =
        MASK == (AGGR_SUM | AGGR_SQSUM) && sizeof(T) == sizeof(double);
    const int carry_words = pair ? size : fixed ? (size + 3) / 4 : 0;
    const int aux = grouped ? rows + 2 * labels.count + 1 : carry_words;
    MinorWorkspace<int> flags(group_workspace, 3 + aux, stream);
    int* invalid = flags.data;
    auto* scale = reinterpret_cast<float*>(invalid + 2 + aux);
    const int blocks = device_smem_limits().n_sms * 2;
    // Hardware-coherent systems can publish both flags in the final
    // kernel. Keep the stack storage alive through the stream guard,
    // including the exceptional path. Other GPUs copy the two words.
    alignas(8) int status[2]{};
    const bool direct =
        (fixed || MASK != AGGR_SUM) &&
        device_attribute(cudaDevAttrPageableMemoryAccessUsesHostPageTables) &&
        device_attribute(cudaDevAttrPageableMemoryAccess) &&
        device_attribute(cudaDevAttrConcurrentManagedAccess);
    nb::gil_scoped_release release;
    MinorSync guard{stream};
    cuda_check(
        cudaMemsetAsync(invalid, 0,
                        (2 + (reset ? carry_words : 0)) * sizeof(int), stream),
        "clear direct status");
    if (!reset) {
        check_direct_outputs<<<strided_grid(size, 256), 256, 0, stream>>>(
            op, size, invalid, carry_words);
        CUDA_CHECK_LAST_ERROR(check_direct_outputs);
    }
    const int max_exponent =
        MASK == AGGR_SUM && !fixed ? (rows <= 4096 ? 14 : 4) : 12;
    choose_moment_scale<<<1, 256, 0, stream>>>(op.data, nnz, scale,
                                               max_exponent);
    CUDA_CHECK_LAST_ERROR(choose_moment_scale);
    if constexpr (MASK == AGGR_SUM) {
        RowGroups groups{};
        if (grouped) {
            int* cursor = invalid + 2;
            int* offsets = cursor + labels.count;
            groups =
                group_rows(labels.groups, labels.mask, rows, labels.count,
                           cursor, offsets, offsets + labels.count + 1, stream);
            direct_sum_kernel<128, true><<<blocks, 1024, 0, stream>>>(
                ptr, idx, op, labels, cols, nnz, rows, groups, invalid, scale);
        } else if (nnz < rows * 192LL) {
            direct_sum_kernel<32, false><<<(rows + 3) / 4, 128, 0, stream>>>(
                ptr, idx, op, labels, cols, nnz, rows, groups, invalid, scale);
        } else {
            constexpr int lanes = fixed ? 128 : 256;
            direct_sum_kernel<lanes, false><<<rows, lanes, 0, stream>>>(
                ptr, idx, op, labels, cols, nnz, rows, groups, invalid, scale);
        }
        CUDA_CHECK_LAST_ERROR(direct_sum_kernel);
        if constexpr (sizeof(T) == sizeof(double)) {
            finish_direct_sum<<<strided_grid(size, 256), 256, 0, stream>>>(
                op.out_sum, size, invalid, direct ? status : nullptr, scale);
            CUDA_CHECK_LAST_ERROR(finish_direct_sum);
        }
    } else {
        if (nnz < rows * 64LL) {
            compact_moments_kernel<32><<<(rows + 7) / 8, 256, 0, stream>>>(
                ptr, idx, op, labels, cols, int(nnz), rows, invalid, scale);
        } else {
            compact_moments_kernel<512><<<rows, 512, 0, stream>>>(
                ptr, idx, op, labels, cols, int(nnz), rows, invalid, scale);
        }
        CUDA_CHECK_LAST_ERROR(compact_moments_kernel);
        finish_compact_moments<<<strided_grid(size, 256), 256, 0, stream>>>(
            op, size, invalid, direct ? status : nullptr, scale);
        CUDA_CHECK_LAST_ERROR(finish_compact_moments);
    }
    return check_group_status(guard, reset, status, direct ? nullptr : invalid);
}

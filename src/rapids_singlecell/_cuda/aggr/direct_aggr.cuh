#pragma once

#include "../minor_cache.cuh"
#include "../minor_workspace.cuh"
#include "kernels_aggr.cuh"

static __device__ int group_workspace[2 + (1 << 17)];

// Strict ordering limits each bin to one contribution per row. Pack
// integers in [-511, 511] into a 12-bit count, a 22-bit biased sum and
// a 30-bit sum of squares. A count wrap forces a retry before publication.
template <int Lanes, typename T, typename IdxT>
__global__ void compact_triple_kernel(const IdxT* ptr, const IdxT* idx,
                                      AggrOp<T, 7> op, MinorRows labels,
                                      int cols, int nnz, int rows,
                                      int* invalid) {
    const int row = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
    if (row >= rows || invalid[0] || (labels.mask && !labels.mask[row])) return;
    const int g = labels.groups[row];
    if (g < 0 || g >= labels.count) return;
    const IdxT start = ptr[row], end = ptr[row + 1];
    if (start < 0 || start >= end || end > nnz) return;
    const bool asc = idx[start] < idx[end - 1];
    const bool integral = op.data[0] == trunc(double(op.data[0]));
    auto* sums = reinterpret_cast<PackedSum*>(op.out_sum);
    auto* squares = reinterpret_cast<PackedSum*>(op.out_sqsum);
    auto* carries = reinterpret_cast<PackedSum*>(op.out_count);
    bool bad = false;
    for (int p = int(start) + threadIdx.x % Lanes; p < end; p += Lanes) {
        const IdxT col = __ldcs(idx + p);
        if (col < 0 || col >= cols ||
            (p > start && (asc ? idx[p - 1] >= col : idx[p - 1] <= col))) {
            bad = true;
            continue;
        }
        const int k = g * cols + int(col);
        const double x = __ldcs(op.data + p);
        if (x == 0.) continue;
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
        } else {
            // Both FP64 values are exact multiples of 2^-55 in [1/8, 256).
            // Reserve four low sum bits for the count. Only wraps need
            // a third atomic. With at most 65536 rows the sum and square
            // wrap at most 32767 times and the count at most 4096.
            const double sq = __dmul_rn(x, x);
            if (!(x > 0. && x < 16. && sq >= 0.125)) {
                bad = true;
                continue;
            }
            const PackedSum a = (__double2ull_rz(x * 0x1p55) << 4) | 1;
            const PackedSum b = __double2ull_rz(sq * 0x1p55);
            const PackedSum s = atomicAdd(sums + k, a);
            const PackedSum q = atomicAdd(squares + k, b);
            const PackedSum extra = (s + a < s) |
                                    (PackedSum((s & 15) == 15) << 16) |
                                    (PackedSum(q + b < q) << 32);
            if (extra) atomicAdd(carries + k, extra);
        }
    }
    if (__any_sync(0xffffffffu, bad) && threadIdx.x % 32 == 0)
        atomicExch(invalid + 1, 1);
}

template <typename T>
__global__ void finish_triple_kernel(AggrOp<T, 7> op, int size,
                                     const int* invalid) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= size || invalid[0] || invalid[1]) return;
    const PackedSum a = __double_as_longlong(op.out_sum[k]);
    if (op.data[0] == trunc(double(op.data[0]))) {
        const unsigned n = a & 4095;
        op.out_count[k] = n;
        op.out_sum[k] = int((a >> 12) & ((1u << 22) - 1)) - 511 * int(n);
        op.out_sqsum[k] = a >> 34;
    } else {
        const PackedSum b = __double_as_longlong(op.out_sqsum[k]);
        const PackedSum extra = __double_as_longlong(op.out_count[k]);
        // Each count wrap incremented the sum by one unit of 2^-55.
        const unsigned wraps = (extra >> 16) & 65535;
        const PackedSum low = (a >> 4) | (extra << 60);
        const unsigned high = ((extra & 65535) >> 4) - (low < wraps);
        op.out_count[k] = (a & 15) + (wraps << 4);
        op.out_sum[k] = wide_square(low - wraps, high) * 0x1p-55;
        op.out_sqsum[k] = wide_square(b, extra >> 32) * 0x1p-55;
    }
}

// A strictly ordered row contributes at most once to each column.
// Every partial sum of up to 2^21 scaled FP32 inputs with 31-bit
// magnitudes is exact in FP64.
// In FP64 use a 64-bit fixed-point sum and a byte for overflow. Check
// each byte on increment, since repeated columns can exceed the limit.
template <int Lanes, bool Cached, typename T, typename IdxT>
__global__ void __launch_bounds__(1024)
    direct_sum_kernel(const IdxT* ptr, const IdxT* idx, AggrOp<T, AGGR_SUM> op,
                      MinorRows labels, int cols, long long nnz, int rows,
                      RowGroups groups, int* invalid) {
    if (*invalid) return;
    constexpr bool single = sizeof(T) == sizeof(float);
    __shared__ MinorCache<1> cache;
    if constexpr (Cached) cache.clear();
    const float scale = single ? moment_scale(op.data[0]) : 1.f;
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
                if (!(y >= -0x1p31f && y <= 0x1p31f && y == truncf(y))) {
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
                const PackedSum raw = __double_as_longlong(v);
                const unsigned shift = unsigned(raw >> 52) - (1023 - 2);
                // The significand represents an exact multiple of 2^-54.
                if (shift >= 12) {
                    if (v != 0.) bad = true;
                    return;
                }
                const auto delta = ((raw & ((1ull << 52) - 1)) | (1ull << 52))
                                   << shift;
                auto* sums = reinterpret_cast<PackedSum*>(op.out_sum);
                const auto prior = atomicAdd(sums + k, delta);
                if (prior + delta < prior) {
                    const int bit = (k & 3) * 8;
                    auto* bytes = reinterpret_cast<unsigned*>(invalid + 2);
                    const auto old = atomicAdd(bytes + (k >> 2), 1u << bit);
                    if (((old >> bit) & 255) == 255) bad = true;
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
                      double((long long)delta) * (scale == 1.f ? 1. : 0x1p-27));
        });
    if (__any_sync(0xffffffffu, bad) && !(threadIdx.x % 32))
        atomicExch(invalid + 1, 1);
}

// Clear carry bytes in the same pass that checks the additive output.
static __global__ void check_direct_sum(const double* sums, int size,
                                        int* invalid) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const bool bad = k < size && __double_as_longlong(sums[k]) != 0;
    if (k < (size + 3) / 4) invalid[2 + k] = 0;
    if (__any_sync(0xffffffffu, bad) && !(threadIdx.x % 32))
        atomicExch(invalid, 1);
}

static __global__ void finish_direct_sum(double* sums, int size,
                                         const int* invalid, int* status) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k == 0 && status) {
        status[0] = invalid[0];
        status[1] = invalid[1];
    }
    if (k >= size || invalid[0] || invalid[1]) return;
    const auto high = reinterpret_cast<const unsigned char*>(invalid + 2)[k];
    const PackedSum low = __double_as_longlong(sums[k]);
    if (high || low) sums[k] = wide_square(low, high) * 0x1p-54;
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
    const int aux =
        fixed ? (size + 3) / 4 : (grouped ? rows + 2 * labels.count + 1 : 0);
    MinorWorkspace<int> flags(group_workspace, 2 + aux);
    int* invalid = flags.data;
    const int blocks = device_smem_limits().n_sms * 2;
    // Hardware-coherent systems can publish both flags in the final
    // kernel. Keep the stack storage alive through the stream guard,
    // including the exceptional path. Other GPUs copy the two words.
    alignas(8) int status[2]{};
    const bool direct =
        fixed &&
        device_attribute(cudaDevAttrPageableMemoryAccessUsesHostPageTables) &&
        device_attribute(cudaDevAttrPageableMemoryAccess) &&
        device_attribute(cudaDevAttrConcurrentManagedAccess);
    nb::gil_scoped_release release;
    MinorSync guard{stream};
    cuda_check(
        cudaMemsetAsync(invalid, 0,
                        (fixed && reset ? 2 + aux : 2) * sizeof(int), stream),
        "clear direct status");
    if (!reset) {
        if constexpr (fixed) {
            check_direct_sum<<<strided_grid(size, 256), 256, 0, stream>>>(
                op.out_sum, size, invalid);
            CUDA_CHECK_LAST_ERROR(check_direct_sum);
        } else {
            check_aggr_kernel<<<strided_grid(size, 256), 256, 0, stream>>>(
                ptr, 0, op, 0, size, invalid);
            CUDA_CHECK_LAST_ERROR(check_aggr_kernel);
        }
    }
    if constexpr (MASK == AGGR_SUM) {
        RowGroups groups{};
        if (grouped) {
            int* cursor = invalid + 2;
            int* offsets = cursor + labels.count;
            groups =
                group_rows(labels.groups, labels.mask, rows, labels.count,
                           cursor, offsets, offsets + labels.count + 1, stream);
            direct_sum_kernel<128, true><<<blocks, 1024, 0, stream>>>(
                ptr, idx, op, labels, cols, nnz, rows, groups, invalid);
        } else if (nnz < rows * 192LL) {
            direct_sum_kernel<32, false><<<(rows + 3) / 4, 128, 0, stream>>>(
                ptr, idx, op, labels, cols, nnz, rows, groups, invalid);
        } else {
            direct_sum_kernel<256, false><<<rows, 256, 0, stream>>>(
                ptr, idx, op, labels, cols, nnz, rows, groups, invalid);
        }
        CUDA_CHECK_LAST_ERROR(direct_sum_kernel);
        if constexpr (sizeof(T) == sizeof(double)) {
            finish_direct_sum<<<strided_grid(size, 256), 256, 0, stream>>>(
                op.out_sum, size, invalid, direct ? status : nullptr);
            CUDA_CHECK_LAST_ERROR(finish_direct_sum);
        }
    } else {
        if (nnz < rows * 64LL) {
            compact_triple_kernel<32><<<(rows + 7) / 8, 256, 0, stream>>>(
                ptr, idx, op, labels, cols, int(nnz), rows, invalid);
        } else {
            compact_triple_kernel<256><<<rows, 256, 0, stream>>>(
                ptr, idx, op, labels, cols, int(nnz), rows, invalid);
        }
        CUDA_CHECK_LAST_ERROR(compact_triple_kernel);
        finish_triple_kernel<<<strided_grid(size, 256), 256, 0, stream>>>(
            op, size, invalid);
        CUDA_CHECK_LAST_ERROR(finish_triple_kernel);
    }
    return check_group_status(guard, reset, status, direct ? nullptr : invalid);
}

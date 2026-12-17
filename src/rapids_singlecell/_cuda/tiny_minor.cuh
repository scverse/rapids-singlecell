#pragma once

#include <type_traits>

#include "ordered_minor.cuh"
#include "packed_minor.cuh"

constexpr int TINY_FLAT_COLS = 64;
constexpr int TINY_COUNT_LIMIT = 1 << 14;
inline bool tiny_flat(int cols, long long nnz) {
    return nnz && nnz <= 8192 && cols >= 32 && cols <= 1024;
}

// One lane per column. Broadcast only entries for this warp's slice, in
// input order. This also handles arbitrary duplicates and extreme values.
template <bool Grouped, typename IdxT, typename Op>
__device__ void replay_minor(const IdxT* ptr, const IdxT* idx, Op op, int rows,
                             int cols, int nnz, MinorRows labels, int lo) {
    constexpr unsigned full = 0xffffffffu;
    const int lane = threadIdx.x % 32;
    const int first = lo + threadIdx.x - lane;
    if (first >= cols) return;
    const int group = blockIdx.y;
    double sum = 0., sq = 0.;
    int n = 0;
    for (int r = 0; r < (Grouped ? rows : 1); r += 32) {
        const int row = r + lane;
        bool active = lane == 0;
        if constexpr (Grouped)
            active = row < rows && labels.groups[row] == group &&
                     (!labels.mask || labels.mask[row]);
        for (unsigned members = __ballot_sync(full, active); members;
             members &= members - 1) {
            const int j = r + __ffs(members) - 1;
            const IdxT start = Grouped ? ptr[j] : 0,
                       end = Grouped ? ptr[j + 1] : nnz;
            if (start < 0 || start >= end || end > nnz) continue;
            for (int p = int(start); p < end; p += 32) {
                const IdxT col = p + lane < end ? idx[p + lane] : -1;
                const bool valid = col >= first && col < min(first + 32, cols);
                for (unsigned bits = __ballot_sync(full, valid); bits;
                     bits &= bits - 1) {
                    const int src = __ffs(bits) - 1;
                    if (__shfl_sync(full, int(col), src) != first + lane)
                        continue;
                    const double v = op.value(p + src, first + lane);
                    sum += minor_summand(op, v);
                    if constexpr (Op::squares) sq += __dmul_rn(v, v);
                    if constexpr (Op::counts) n += op.count(v);
                }
            }
        }
    }
    if (first + lane < cols) op.finish(group * cols + first + lane, sum, sq, n);
}

template <int N>
struct TinyBatch {
    static constexpr int value = N;
};

// Convert a small count without FP64 arithmetic in the inner loop.
// Return a sentinel for non-integral or out-of-range values.
template <typename T>
__device__ int tiny_count(T v) {
    constexpr int miss = TINY_COUNT_LIMIT;
    if constexpr (sizeof(T) == sizeof(float)) {
        const int x = __float2int_rz(v);
        return x == v && x > -miss && x < miss ? x : miss;
    } else {
        // A 14-bit integer has no low mantissa word. Reconstruct the
        // top 21 significand bits after truncation to reject fractions.
        const unsigned hi = __double2hiint(v);
        const unsigned mag = hi & 0x7fffffffu;
        const unsigned exponent = (mag >> 20) - 1023;
        const unsigned bits = (mag & 0xfffffu) | (1u << 20);
        const int shift = 20 - (exponent & 15);
        const int x = bits >> shift;
        const bool ok = exponent < 14 && (unsigned(x) << shift) == bits;
        const int signed_x = hi >> 31 ? -x : x;
        return __double2loint(v) ? miss : !mag ? 0 : ok ? signed_x : miss;
    }
}

// Each block owns a small slice of a single group. On small inputs it is
// cheaper to reread the indices than to allocate and synchronize scratch.
template <bool Grouped, int width, bool Fast, bool Integer = false,
          typename IdxT, typename Op>
__device__ __forceinline__ bool tiny_pass(const IdxT* ptr, const IdxT* idx,
                                          Op op, int rows, int cols, int nnz,
                                          MinorRows labels, int2* segments,
                                          int* counts) {
    const int group = blockIdx.y;
    const int lo = blockIdx.x * width;
    const int hi = min(lo + width, cols);
    const int tid = threadIdx.x;
    __shared__ unsigned digits[Op::squares ? 6 : 2][width];
    // A sum-only retry also handles large whole parts mixed with
    // fractions. At most 2^17 values fit in 41 magnitude bits.
    constexpr bool wide_sum = !Integer && !Op::squares;
    using Whole = std::conditional_t<wide_sum, PackedSum, int>;
    __shared__ Whole sums[width];
    __shared__ unsigned squares[width];
    __shared__ PackedSum frac[width * (Op::squares ? 2 : 1)];
    if (tid < width) {
        if constexpr (Fast) {
#pragma unroll
            for (int j = 0; j < (Op::squares ? 6 : 2); j++) digits[j][tid] = 0;
        } else {
            sums[tid] = 0;
            if constexpr (!Integer) frac[tid] = 0;
            if constexpr (Op::squares) {
                squares[tid] = 0;
                if constexpr (!Integer) frac[width + tid] = 0;
            }
        }
        if constexpr (Op::counts) counts[tid] = 0;
    }
    bool retry = false;
    using Value = decltype(op.value(0, 0));
    // At most 2^17 magnitudes below 2^14 fit a signed 32-bit sum.
    // Squares are nonnegative, so any overflow is independent of order.
    const auto add_square = [&](int i, unsigned delta) {
        const unsigned old = atomicAdd(squares + i, delta);
        if (old + delta < old) retry = true;
    };
    const auto add = [&](int i, Value v) {
        if constexpr (Integer) {
            const int x = tiny_count(v);
            if (x == TINY_COUNT_LIMIT) {
                retry = true;
                return;
            }
            atomicAdd(sums + i, x);
            if constexpr (Op::squares) add_square(i, x * x);
            if constexpr (Op::counts)
                if (x) atomicAdd(counts + i, 1);
            return;
        } else if constexpr (Fast) {
            // Exact Q25 values below 16 use a signed 30-bit integer.
            // Each of its two digits and all four square digits can
            // accumulate 2^17 times in a 32-bit shared atomic.
            const float q = v * 0x1p25f;
            if (!(fabsf(q) < 0x1p29f && q == truncf(q))) {
                retry = true;
                return;
            }
            const int x = __float2int_rz(q);
            atomicAdd(digits[0] + i, unsigned(x) & 32767u);
            atomicAdd(digits[1] + i, unsigned(x >> 15));
            if constexpr (Op::squares) {
                const PackedSum sq = PackedSum(x) * PackedSum(x);
#pragma unroll
                for (int j = 0; j < 4; j++)
                    atomicAdd(digits[2 + j] + i,
                              unsigned(sq >> (15 * j)) & 32767u);
            }
        } else {
            constexpr int limit = wide_sum ? 1 << 24 : TINY_COUNT_LIMIT - 1;
            if (!(v >= -limit && v <= limit)) {
                retry = true;
                return;
            }
            const int x = int(v);
            if (x == v) {
                atomicAdd(sums + i, Whole(x));
                if constexpr (Op::squares) add_square(i, x * x);
            } else {
                unsigned whole;
                if (v < 0 || !minor_fraction(v, frac + i, whole)) {
                    retry = true;
                    return;
                }
                if (whole) atomicAdd(sums + i, Whole(whole));
                if constexpr (Op::squares) {
                    if (!minor_fraction(__dmul_rn(v, v), frac + width + i,
                                        whole)) {
                        retry = true;
                        return;
                    }
                    if (whole) add_square(i, whole);
                }
            }
        }
        if constexpr (Op::counts)
            if (op.count(v)) atomicAdd(counts + i, 1);
    };
    // Load consecutive stripes before issuing atomics. Each lane
    // consumes at most eight entries per batch.
    const auto visit = [&](auto batch, int start, int end, int stride) {
        constexpr int B = decltype(batch)::value;
        for (int base = start; base < end; base += B * stride) {
            int columns[B];
            Value values[B];
#pragma unroll
            for (int i = 0; i < B; i++) {
                const int p = base + i * stride;
                const IdxT col = p < end ? idx[p] : -1;
                columns[i] = col >= lo && col < hi ? int(col) - lo : -1;
                values[i] = columns[i] >= 0 ? op.value(p, columns[i] + lo) : 0;
            }
#pragma unroll
            for (int i = 0; i < B; i++)
                if (columns[i] >= 0) add(columns[i], values[i]);
        }
    };
    bool flat = !Grouped;
    if constexpr (Grouped) {
        // Check each row once. A single fully selected group can use
        // the same coalesced scan as the ungrouped reduction.
        int2 pairs[2];
        bool all = true;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int row = tid + 1024 * j;
            const IdxT start = row < rows ? ptr[row] : 0,
                       end = row < rows ? ptr[row + 1] : 0;
            const bool member = row < rows && labels.groups[row] == group &&
                                (!labels.mask || labels.mask[row]);
            if (start > end) retry = true;
            if (row < rows && !member) all = false;
            pairs[j] = member && start >= 0 && start < end && end <= nnz
                           ? make_int2(int(start), int(end))
                           : make_int2(-1, -1);
        }
        __shared__ int size;
        if (tid == 0) size = 0;
        if constexpr (width <= 64) {
            if (tid == 0) all = all && ptr[0] == 0 && ptr[rows] == nnz;
            flat = __syncthreads_and(all && !retry);
        } else
            __syncthreads();
        if (!flat) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                if (pairs[j].x >= 0) {
                    const int slot = atomicAdd(&size, 1);
                    segments[slot] = pairs[j];
                }
            }
            __syncthreads();
            for (int i = tid / 32; i < size; i += 32) {
                const int2 seg = segments[i];
                visit(TinyBatch<2>{}, seg.x + tid % 32, seg.y, 32);
            }
        }
    } else
        __syncthreads();
    if (flat) visit(TinyBatch<8>{}, tid, nnz, 1024);

    if (__syncthreads_or(retry)) {
        if constexpr (Fast || Integer) return false;
        if (tid < width)
            replay_minor<Grouped>(ptr, idx, op, rows, cols, nnz, labels, lo);
    } else if (lo + tid < hi) {
        if constexpr (Fast) {
            const auto v =
                (long long)int(digits[1][tid]) * 32768 + digits[0][tid];
            double sq = 0;
            if constexpr (Op::squares) {
                // Only the last digit can carry past bit 63.
                const PackedSum low = digits[2][tid] +
                                      (PackedSum(digits[3][tid]) << 15) +
                                      (PackedSum(digits[4][tid]) << 30);
                const PackedSum top = digits[5][tid];
                const PackedSum bits = low + (top << 45);
                sq = wide_square(bits, unsigned(top >> 19) + (bits < low)) *
                     0x1p-50;
            }
            op.finish(group * cols + lo + tid, double(v) * 0x1p-25, sq,
                      Op::counts ? counts[tid] : 0);
        } else {
            const long long whole = (long long)sums[tid];
            const PackedSum low = Integer ? 0 : frac[tid],
                            sq =
                                Op::squares && !Integer ? frac[width + tid] : 0;
            const unsigned high = Op::squares ? squares[tid] : 0;
            const int n = Op::counts ? counts[tid] : 0;
            if (!low && !sq)
                op.finish(group * cols + lo + tid, whole, high, n);
            else
                finish_minor(op, group * cols + lo + tid, whole, high, n, low,
                             sq);
        }
    }
    return true;
}

template <bool Grouped, int width, typename IdxT, typename Op>
__device__ __forceinline__ void tiny_minor(const IdxT* ptr, const IdxT* idx,
                                           Op op, int rows, int cols, int nnz,
                                           MinorRows labels) {
    __shared__ int2 segments[Grouped ? 2048 : 1];
    __shared__ int counts[Op::counts ? width : 1];
    if constexpr (Grouped) {
        // Raw counts need fewer atomics and can exceed the Q25 range.
        // On a miss, still try the signed fractional path before replay.
        const auto v = threadIdx.x < nnz ? op.data[threadIdx.x] : 0;
        if (__syncthreads_and(tiny_count(v) != TINY_COUNT_LIMIT) &&
            tiny_pass<Grouped, width, false, true>(
                ptr, idx, op, rows, cols, nnz, labels, segments, counts))
            return;
    }
    if constexpr (sizeof(decltype(op.value(0, 0))) == sizeof(float))
        if (tiny_pass<Grouped, width, true>(ptr, idx, op, rows, cols, nnz,
                                            labels, segments, counts))
            return;
    tiny_pass<Grouped, width, false>(ptr, idx, op, rows, cols, nnz, labels,
                                     segments, counts);
}

template <bool Grouped, int width, typename IdxT, typename Op>
__global__ void __launch_bounds__(1024)
    tiny_minor_kernel(const IdxT* ptr, const IdxT* idx, Op op, int rows,
                      int cols, int nnz, MinorRows labels) {
    tiny_minor<Grouped, width>(ptr, idx, op, rows, cols, nnz, labels);
}

template <bool Grouped, typename IdxT, typename Op>
void launch_tiny_minor(const IdxT* ptr, const IdxT* idx, Op op, int rows,
                       int cols, int nnz, MinorRows labels,
                       cudaStream_t stream) {
    constexpr int width = Grouped ? 512 : TINY_FLAT_COLS;
    if constexpr (Grouped) {
        if (labels.count <= 2) {
            dim3 grid((cols + 31) / 32, labels.count);
            tiny_minor_kernel<true, 32><<<grid, 1024, 0, stream>>>(
                ptr, idx, op, rows, cols, nnz, labels);
            CUDA_CHECK_LAST_ERROR(tiny_minor_kernel);
            return;
        }
    }
    dim3 grid((cols + width - 1) / width, labels.count);
    tiny_minor_kernel<Grouped, width>
        <<<grid, 1024, 0, stream>>>(ptr, idx, op, rows, cols, nnz, labels);
    CUDA_CHECK_LAST_ERROR(tiny_minor_kernel);
}

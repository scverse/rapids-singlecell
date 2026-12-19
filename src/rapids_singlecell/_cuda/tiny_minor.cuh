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
template <typename IdxT, typename Op>
__device__ void replay_minor(const IdxT* idx, Op op, int cols, int nnz,
                             int lo) {
    constexpr unsigned full = 0xffffffffu;
    const int lane = threadIdx.x % 32;
    const int first = lo + threadIdx.x - lane;
    if (first >= cols) return;
    double sum = 0., sq = 0.;
    int n = 0;
    for (int p = 0; p < nnz; p += 32) {
        const IdxT col = p + lane < nnz ? idx[p + lane] : -1;
        const bool valid = col >= first && col < min(first + 32, cols);
        for (unsigned bits = __ballot_sync(full, valid); bits;
             bits &= bits - 1) {
            const int src = __ffs(bits) - 1;
            if (__shfl_sync(full, int(col), src) != first + lane) continue;
            const double v = op.value(p + src, first + lane);
            sum += minor_summand(op, v);
            if constexpr (Op::squares) sq += __dmul_rn(v, v);
            if constexpr (Op::counts) n += op.count(v);
        }
    }
    if (first + lane < cols) op.finish(first + lane, sum, sq, n);
}

// Each block owns a small slice of columns. On small inputs it is
// cheaper to reread the indices than to allocate and synchronize scratch.
template <bool Fast, typename IdxT, typename Op>
__device__ __forceinline__ bool tiny_pass(const IdxT* idx, Op op, int cols,
                                          int nnz, int* counts) {
    constexpr int width = TINY_FLAT_COLS;
    const int lo = blockIdx.x * width;
    const int hi = min(lo + width, cols);
    const int tid = threadIdx.x;
    __shared__ unsigned digits[Op::squares ? 6 : 2][width];
    // A sum-only retry also handles large whole parts mixed with
    // fractions. The magnitude is bounded by 2^13 entries of at most 2^24.
    constexpr bool wide_sum = !Op::squares;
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
            frac[tid] = 0;
            if constexpr (Op::squares) {
                squares[tid] = 0;
                frac[width + tid] = 0;
            }
        }
        if constexpr (Op::counts) counts[tid] = 0;
    }
    bool retry = false;
    using Value = decltype(op.value(0, 0));
    // At most 2^13 magnitudes below 2^14 fit a signed 32-bit sum.
    // Squares are nonnegative, so any overflow is independent of order.
    const auto add_square = [&](int i, unsigned delta) {
        const unsigned old = atomicAdd(squares + i, delta);
        if (old + delta < old) retry = true;
    };
    const auto add = [&](int i, Value v) {
        if constexpr (Fast) {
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
    __syncthreads();
    constexpr int B = 8, stride = 1024;
    for (int base = tid; base < nnz; base += B * stride) {
        int columns[B];
        Value values[B];
#pragma unroll
        for (int i = 0; i < B; i++) {
            const int p = base + i * stride;
            const IdxT col = p < nnz ? idx[p] : -1;
            columns[i] = col >= lo && col < hi ? int(col) - lo : -1;
            values[i] = columns[i] >= 0 ? op.value(p, columns[i] + lo) : 0;
        }
#pragma unroll
        for (int i = 0; i < B; i++)
            if (columns[i] >= 0) add(columns[i], values[i]);
    }

    if (__syncthreads_or(retry)) {
        if constexpr (Fast) return false;
        if (tid < width) replay_minor(idx, op, cols, nnz, lo);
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
            op.finish(lo + tid, double(v) * 0x1p-25, sq,
                      Op::counts ? counts[tid] : 0);
        } else {
            const long long whole = (long long)sums[tid];
            const PackedSum low = frac[tid],
                            sq = Op::squares ? frac[width + tid] : 0;
            const unsigned high = Op::squares ? squares[tid] : 0;
            const int n = Op::counts ? counts[tid] : 0;
            if (!low && !sq)
                op.finish(lo + tid, whole, high, n);
            else
                finish_minor(op, lo + tid, whole, high, n, low, sq);
        }
    }
    return true;
}

template <typename IdxT, typename Op>
__device__ __forceinline__ void tiny_minor(const IdxT* idx, Op op, int cols,
                                           int nnz) {
    __shared__ int counts[Op::counts ? TINY_FLAT_COLS : 1];
    if constexpr (sizeof(decltype(op.value(0, 0))) == sizeof(float))
        if (tiny_pass<true>(idx, op, cols, nnz, counts)) return;
    tiny_pass<false>(idx, op, cols, nnz, counts);
}

template <typename IdxT, typename Op>
__global__ void __launch_bounds__(1024)
    tiny_minor_kernel(const IdxT* idx, Op op, int cols, int nnz) {
    tiny_minor(idx, op, cols, nnz);
}

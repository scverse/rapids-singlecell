#pragma once

#include <cuda_runtime.h>
#include "../minor_tiles.cuh"
#include "../minor_cache.cuh"
#include "../minor_workspace.cuh"

static __device__ PackedSum moment_workspace[3 * 32768 + 1];

constexpr int BLOCK_SIZE_MAJOR = 64;

template <typename T, typename IdxT>
__global__ void mean_var_major_kernel(const IdxT* __restrict__ indptr,
                                      const IdxT* __restrict__ indices,
                                      const T* __restrict__ data,
                                      double* __restrict__ means,
                                      double* __restrict__ vars, int major,
                                      int /*minor*/) {
    int major_idx = blockIdx.x;
    if (major_idx >= major) return;

    IdxT start_idx = indptr[major_idx];
    IdxT stop_idx = indptr[major_idx + 1];

    __shared__ double mean_place[BLOCK_SIZE_MAJOR];
    __shared__ double var_place[BLOCK_SIZE_MAJOR];

    mean_place[threadIdx.x] = 0.0;
    var_place[threadIdx.x] = 0.0;
    __syncthreads();

    for (IdxT minor_idx = start_idx + threadIdx.x; minor_idx < stop_idx;
         minor_idx += blockDim.x) {
        double value = static_cast<double>(data[minor_idx]);
        mean_place[threadIdx.x] += value;
        var_place[threadIdx.x] += value * value;
    }
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            mean_place[threadIdx.x] += mean_place[threadIdx.x + s];
            var_place[threadIdx.x] += var_place[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        means[major_idx] = mean_place[0];
        vars[major_idx] = var_place[0];
    }
}

template <typename T>
struct MeanVarOp {
    const T* data;
    double* means;
    double* vars;
    static constexpr bool squares = true, counts = false;
    __device__ T value(long long q, int) const {
        return data[q];
    }
    __device__ void finish(size_t k, double sum, double sq, int) const {
        means[k] += sum;
        vars[k] += sq;
    }
};

// Use a single atomic for most raw counts. Fractional inputs use separate
// fixed-point totals. Check both 32-bit high words on every increment,
// including carries generated when the per-block cache is flushed.
template <typename T, typename IdxT>
__global__ void sum_moments(const IdxT* idx, const T* data, long long nnz,
                            int cols, PackedSum* sums, PackedSum* squares,
                            PackedSum* carries, int* invalid) {
    const float scale = __int_as_float(invalid[1]);
    const bool integral = scale == 0.f;
    __shared__ MinorCache<2> cache;
    cache.clear();
    bool bad = false;
    const auto add = [&](int col, int slot, PackedSum a, PackedSum b,
                         bool negative, PackedSum upper) {
        const auto prev = cache.add(slot, 0, sums + col, a);
        const auto next = prev + a;
        if (integral) {
            // Keep the low 32 bits of each total together, and count
            // overflows of each lane separately, including on flush.
            const PackedSum delta =
                (unsigned(next) < unsigned(prev)) | (PackedSum(negative) << 32);
            if (delta) atomicAdd(carries + col, delta);
            const auto upper = b + (next < prev);
            if (upper) atomicAdd(squares + col, upper);
        } else {
            const auto sq = cache.add(slot, 1, squares + col, b);
            const PackedSum overflow =
                PackedSum(next < prev) | (PackedSum(sq + b < sq) << 32);
            const auto extra = upper + overflow;
            if (extra) {
                const auto old = atomicAdd(carries + col, extra);
                if (old + extra < old || unsigned(old + extra) < unsigned(old))
                    bad = true;
            }
        }
    };
    for (long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         p < nnz; p += (long long)gridDim.x * blockDim.x) {
        const IdxT col = idx[p];
        if (col < 0 || col >= cols) continue;
        const T x = data[p];
        PackedSum a, b, upper = 0;
        if (integral) {
            if (!(x >= -0x1p31 && x <= 0x1p31 && x == trunc(double(x)))) {
                bad = true;
                continue;
            }
            // The low lane holds unsigned residues. Each negative term
            // contributes an extra 2^32, counted in the unused high lane
            // of carries. Both counts are bounded by nnz.
            const PackedSum mag = unsigned(fabs(x)), sq = mag * mag;
            const unsigned j = x < 0 ? 0u - unsigned(mag) : unsigned(mag);
            a = (sq << 32) | j;
            b = sq >> 32;
        } else if constexpr (sizeof(T) == sizeof(float)) {
            if (x == 0.f) continue;
            const float scaled = x * (scale * 0x1p27f);
            // Up to 46 bits per input leaves room for a square and
            // a carry. Reject any underflow of a nonzero input.
            if (!(scaled >= 1 && scaled <= 0x1p46f &&
                  scaled == truncf(scaled))) {
                bad = true;
                continue;
            }
            a = __float2ull_rz(scaled);
            b = a * a;
            upper = __umul64hi(a, a) << 32;
        } else {
            if (x == 0.) continue;
            const double scaled = x * scale;
            if (!(scaled >= 0.125 && scaled < 0x1p18)) {
                bad = true;
                continue;
            }
            // The scaled input needs at most 55 fractional bits and
            // its rounded square at most 58. The upper square word
            // stays below 2^30 before adding the carry.
            const double sq = __dmul_rn(scaled, scaled);
            a = moment_low<3>(scaled);
            b = moment_low<6>(sq);
            upper = __double2uint_rz(scaled * 0x1p-9) |
                    (PackedSum(__double2uint_rz(sq * 0x1p-6)) << 32);
        }
        add(int(col), cache.claim(int(col)), a, b, x < 0, upper);
    }
    cache.flush([&](int col, int slot) {
        add(col, -1, cache.values[0][slot], cache.values[1][slot], false, 0);
    });
    if (__any_sync(0xffffffffu, bad) && threadIdx.x % 32 == 0)
        atomicExch(invalid, 1);
}

template <typename T>
__global__ void finish_moments(MeanVarOp<T> op, int cols, const PackedSum* sums,
                               const PackedSum* squares,
                               const PackedSum* carries, const int* invalid) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols || *invalid) return;
    const PackedSum sum = sums[col], sq = squares[col], counts = carries[col];
    const unsigned carry = counts;
    if (invalid[1]) {
        constexpr bool single = sizeof(T) == sizeof(float);
        const double unit = __frcp_rn(__int_as_float(invalid[1]));
        const double sum_scale = (single ? 0x1p-27 : 0x1p-55) * unit;
        const double sq_scale = (single ? 0x1p-54 : 0x1p-58) * unit * unit;
        op.finish(col, wide_square(sum, carry) * sum_scale,
                  wide_square(sq, counts >> 32) * sq_scale, 0);
    } else {
        const PackedSum low = (sq << 32) | (sum >> 32);
        const unsigned high = (sq >> 32) - (low < carry);
        // With at most UINT_MAX terms of magnitude <= 2^31, the
        // corrected sum fits in a signed 64-bit integer.
        const long long negatives = counts >> 32;
        const long long value =
            (carry - negatives) * (1LL << 32) + unsigned(sum);
        op.finish(col, double(value), wide_square(low - carry, high), 0);
    }
}

template <typename T, typename IdxT>
bool try_wide_moments(const IdxT* idx, MeanVarOp<T> op, long long nnz, int cols,
                      cudaStream_t stream) {
    if (!cols || cols > (1 << 21) || nnz < (1 << 20) || nnz < 32LL * cols ||
        nnz > UINT_MAX)
        return false;
    const size_t words = size_t(cols) * 3 + 1;
    MinorWorkspace<PackedSum> workspace(moment_workspace, words, stream);
    auto* sums = workspace.data;
    auto* squares = sums + cols;
    auto* carries = squares + cols;
    auto* invalid = reinterpret_cast<int*>(carries + cols);
    const int blocks = device_smem_limits().n_sms * 2;
    nb::gil_scoped_release release;
    MinorSync guard{stream};
    cuda_check(cudaMemsetAsync(sums, 0, words * sizeof(PackedSum), stream),
               "clear column moments");
    choose_moment_scale<<<1, 256, 0, stream>>>(
        op.data, nnz, reinterpret_cast<float*>(invalid + 1),
        sizeof(T) == sizeof(float) ? 19 : 18);
    CUDA_CHECK_LAST_ERROR(choose_moment_scale);
    sum_moments<<<blocks, 512, 0, stream>>>(idx, op.data, nnz, cols, sums,
                                            squares, carries, invalid);
    CUDA_CHECK_LAST_ERROR(sum_moments);
    finish_moments<<<strided_grid(cols, 256), 256, 0, stream>>>(
        op, cols, sums, squares, carries, invalid);
    CUDA_CHECK_LAST_ERROR(finish_moments);
    int status;
    cuda_check(cudaMemcpyAsync(&status, invalid, sizeof(int),
                               cudaMemcpyDeviceToHost, stream),
               "read moment status");
    guard.finish();
    return status == 0;
}

#pragma once

#include <cuda_runtime.h>
#include "../minor_tiles.cuh"
#include "../wide_moments.cuh"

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

// The packed 32-bit square lane can overflow on a single large count.
// Use contiguous reads and two 64-bit totals per column. For at most
// UINT_MAX terms in [0, 2^31] the sum fits in 63 bits and the number
// of carries from the square total fits in 30 bits, even with duplicates.
template <typename IdxT>
__global__ void sum_moments(const IdxT* idx, const float* data, long long nnz,
                            int cols, PackedSum* sums, PackedSum* squares,
                            unsigned* carries, int* invalid) {
    // If the scale hint itself is invalid, go straight to the signed
    // reduction without scanning the rest of the matrix twice.
    const float first = data[0];
    if (!(first >= 0.f && first <= 0x1p31f)) {
        if (!blockIdx.x && !threadIdx.x) *invalid = 1;
        return;
    }
    const float scale = moment_scale(first);
    // Save the scale before publishing to potentially aliased outputs.
    if (!blockIdx.x && !threadIdx.x) invalid[1] = scale != 1.f;
    bool bad = false;
    for (long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         p < nnz; p += (long long)gridDim.x * blockDim.x) {
        const IdxT col = idx[p];
        if (col < 0 || col >= cols) continue;
        const float x = data[p] * scale;
        if (!(x >= 0 && x <= 0x1p31f && x == truncf(x))) {
            bad = true;
            continue;
        }
        const PackedSum j = __float2uint_rz(x);
        const PackedSum sq = j * j;
        if (scale == 1.f) {
            // Small raw counts usually need just one atomic. Count wraps
            // of each 32-bit lane and undo the cross-lane carry at the end.
            const PackedSum both = (sq << 32) | j;
            const PackedSum prev = atomicAdd(sums + col, both);
            const PackedSum next = prev + both;
            if (unsigned(next) < unsigned(prev)) atomicAdd(carries + col, 1u);
            const PackedSum high = (sq >> 32) + (next < prev);
            if (high) atomicAdd(squares + col, high);
        } else {
            atomicAdd(sums + col, j);
            const PackedSum prev = atomicAdd(squares + col, sq);
            if (prev + sq < prev) atomicAdd(carries + col, 1u);
        }
    }
    if (__any_sync(0xffffffffu, bad) && threadIdx.x % 32 == 0)
        atomicExch(invalid, 1);
}

static __global__ void finish_moments(MeanVarOp<float> op, int cols,
                                      const PackedSum* sums,
                                      const PackedSum* squares,
                                      const unsigned* carries,
                                      const int* invalid) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols || *invalid) return;
    const PackedSum sum = sums[col], sq = squares[col];
    const unsigned carry = carries[col];
    if (invalid[1]) {
        op.finish(col, double(sum) * 0x1p-27, wide_square(sq, carry) * 0x1p-54,
                  0);
    } else {
        const PackedSum total = (PackedSum(carry) << 32) | unsigned(sum);
        const PackedSum low = (sq << 32) | (sum >> 32);
        const unsigned high = (sq >> 32) - (low < carry);
        op.finish(col, double(total), wide_square(low - carry, high), 0);
    }
}

template <typename IdxT>
bool try_wide_moments(const IdxT* idx, MeanVarOp<float> op, long long nnz,
                      int cols, cudaStream_t stream) {
    if (!cols || cols > (1 << 21) || nnz < (1 << 20) || nnz < 32LL * cols ||
        nnz > UINT_MAX)
        return false;
    RmmScratchPool pool;
    // Separate the two hot atomic planes by an extra 64 KiB to reduce
    // contention when the same columns receive most of the updates.
    constexpr size_t padding = 64 * 1024;
    const size_t bytes =
        padding + size_t(cols) * (2 * sizeof(PackedSum) + sizeof(unsigned)) +
        2 * sizeof(int);
    auto* sums = pool.alloc<PackedSum>((bytes + 7) / 8);
    auto* squares = sums + cols + padding / sizeof(PackedSum);
    auto* carries = reinterpret_cast<unsigned*>(squares + cols);
    auto* invalid = reinterpret_cast<int*>(carries + cols);
    nb::gil_scoped_release release;
    MinorSync guard{stream};
    cuda_check(cudaMemsetAsync(sums, 0, bytes, stream), "clear column moments");
    sum_moments<<<strided_grid(nnz, 256), 256, 0, stream>>>(
        idx, op.data, nnz, cols, sums, squares, carries, invalid);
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

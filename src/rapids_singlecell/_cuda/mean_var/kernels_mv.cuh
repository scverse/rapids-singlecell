#pragma once

#include <cuda_runtime.h>

constexpr int BLOCK_SIZE_MAJOR = 64;

template <typename T, typename IdxT>
__global__ void mean_var_major_kernel(const IdxT* __restrict__ indptr,
                                      const IdxT* __restrict__ indices,
                                      const T* __restrict__ data,
                                      double* __restrict__ means,
                                      double* __restrict__ vars, int major,
                                      int /*minor*/, const double* center,
                                      double* counts) {
    int major_idx = blockIdx.x;
    if (major_idx >= major) return;

    const double origin = center ? center[major_idx] : 0.0;
    if (center && origin == 0.0) return;
    IdxT start_idx = indptr[major_idx];
    IdxT stop_idx = indptr[major_idx + 1];

    __shared__ double mean_place[BLOCK_SIZE_MAJOR];
    __shared__ double var_place[BLOCK_SIZE_MAJOR];

    mean_place[threadIdx.x] = 0.0;
    var_place[threadIdx.x] = 0.0;
    __syncthreads();

    for (IdxT minor_idx = start_idx + threadIdx.x; minor_idx < stop_idx;
         minor_idx += blockDim.x) {
        double value = static_cast<double>(data[minor_idx]) - origin;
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
        if (counts) counts[major_idx] = stop_idx - start_idx;
        means[major_idx] = mean_place[0];
        vars[major_idx] = var_place[0];
    }
}

template <typename T, typename IdxT>
__global__ void mean_var_minor_kernel(const IdxT* __restrict__ indices,
                                      const T* __restrict__ data,
                                      double* __restrict__ means,
                                      double* __restrict__ vars, long long nnz,
                                      const double* center, double* counts) {
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
         idx < nnz; idx += stride) {
        IdxT minor_pos = indices[idx];
        const double origin = center ? center[minor_pos] : 0.0;
        if (center && origin == 0.0) continue;
        double value = static_cast<double>(data[idx]) - origin;
        if (counts) atomicAdd(&counts[minor_pos], 1.0);
        atomicAdd(&means[minor_pos], value);
        atomicAdd(&vars[minor_pos], value * value);
    }
}

// Each block owns a bitmap and reuses it across compressed segments. Only
// touched words need clearing, so even very sparse segments take O(nnz) work.
template <typename Index>
__global__ void duplicate_indices_kernel(const Index* indptr,
                                         const Index* indices,
                                         unsigned int* seen, int* duplicate,
                                         long long major, size_t words,
                                         long long ptr_stride,
                                         long long idx_stride) {
    seen += blockIdx.x * words;
    for (long long row = blockIdx.x; row < major; row += gridDim.x) {
        const Index start = indptr[row * ptr_stride],
                    stop = indptr[(row + 1) * ptr_stride];
        for (long long p = (long long)start + threadIdx.x; p < stop;
             p += blockDim.x) {
            const Index col = indices[p * idx_stride];
            const unsigned int bit = 1u << (col & 31);
            if (atomicOr(&seen[col >> 5], bit) & bit) atomicExch(duplicate, 1);
        }
        __syncthreads();
        for (long long p = (long long)start + threadIdx.x; p < stop;
             p += blockDim.x)
            atomicExch(&seen[indices[p * idx_stride] >> 5], 0u);
        __syncthreads();
    }
}

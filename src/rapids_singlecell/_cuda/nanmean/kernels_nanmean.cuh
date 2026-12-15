#pragma once

#include <cuda_runtime.h>
#include "../minor_tiles.cuh"

template <typename T, typename IdxT>
__global__ void nan_mean_major_kernel(const IdxT* __restrict__ indptr,
                                      const IdxT* __restrict__ index,
                                      const T* __restrict__ data,
                                      double* __restrict__ means,
                                      int* __restrict__ nans,
                                      const bool* __restrict__ mask, int major,
                                      int minor) {
    int major_idx = blockIdx.x;
    if (major_idx >= major) {
        return;
    }
    IdxT start_idx = indptr[major_idx];
    IdxT stop_idx = indptr[major_idx + 1];

    __shared__ double mean_place[64];
    __shared__ int nan_place[64];

    mean_place[threadIdx.x] = 0.0;
    nan_place[threadIdx.x] = 0;
    __syncthreads();

    for (IdxT minor_idx = start_idx + threadIdx.x; minor_idx < stop_idx;
         minor_idx += blockDim.x) {
        IdxT gene_number = index[minor_idx];
        if (mask[gene_number]) {
            T v = data[minor_idx];
            if (isnan((double)v)) {
                nan_place[threadIdx.x] += 1;
            } else {
                mean_place[threadIdx.x] += (double)v;
            }
        }
    }
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            mean_place[threadIdx.x] += mean_place[threadIdx.x + s];
            nan_place[threadIdx.x] += nan_place[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        means[major_idx] = mean_place[0];
        nans[major_idx] = nan_place[0];
    }
}

/// Minor-axis NaN-aware sum and NaN count per masked column (see
/// minor_tiles.cuh).
template <typename T>
struct NanMeanOp {
    const T* data;
    double* means;
    int* nans;
    const bool* mask;
    static constexpr bool squares = false, counts = true;
    __device__ T value(long long q, int col) const {
        return mask[col] ? data[q] : T(0);
    }
    __device__ bool count(double v) const {
        return isnan(v);
    }
    __device__ void finish(size_t k, double sum, double, int n) const {
        means[k] += sum;
        nans[k] += n;
    }
};

template <typename T>
__device__ double minor_summand(NanMeanOp<T>, double v) {
    return isnan(v) ? 0. : v;
}

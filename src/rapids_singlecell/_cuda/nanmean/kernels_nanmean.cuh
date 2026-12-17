#pragma once

#include <cuda_runtime.h>
#include "../minor_tiles.cuh"
#include "../minor_cache.cuh"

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

// [2^-2, 2^10) scales exactly by 2^25 for float or 2^54 for double.
// A NaN updates only the count. Unsupported values trigger a retry before
// any results are published. Apply the column mask once in the final pass.
template <typename T, typename IdxT>
__global__ void __launch_bounds__(1024)
    sum_nanmean(const IdxT* idx, const T* data, int nnz, int cols,
                PackedSum* sums, int* nans, unsigned* carries, int* invalid) {
    constexpr bool single = sizeof(T) == sizeof(float);
    constexpr int bits = single ? 23 : 52;
    constexpr unsigned bias = single ? 127 : 1023;
    constexpr PackedSum leading = 1ull << bits;
    __shared__ MinorCache<1> cache;
    cache.clear();
    bool bad = false;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < nnz;
         p += blockDim.x * gridDim.x) {
        const IdxT col = idx[p];
        if (col < 0 || col >= cols) continue;
        const T x = data[p];
        const PackedSum raw =
            single ? __float_as_uint(x) : __double_as_longlong(x);
        const unsigned shift = unsigned(raw >> bits) - (bias - 2);
        if (shift < 12) {
            const PackedSum value = ((raw & (leading - 1)) | leading) << shift;
            const PackedSum prev =
                cache.add(cache.claim(col), 0, sums + col, value);
            if constexpr (!single)
                if (prev + value < prev) atomicAdd(carries + col, 1u);
        } else if (isnan(x)) {
            atomicAdd(nans + col, 1);
        } else if (x != 0) {
            bad = true;
            break;
        }
    }
    cache.flush([&](int col, int slot) {
        const PackedSum value = cache.values[0][slot];
        const PackedSum prev = atomicAdd(sums + col, value);
        if constexpr (!single)
            if (prev + value < prev) atomicAdd(carries + col, 1u);
    });
    if (__any_sync(0xffffffffu, bad) && threadIdx.x % 32 == 0)
        atomicExch(invalid, 1);
}

template <typename T>
__global__ void finish_nanmean(NanMeanOp<T> op, int cols, const PackedSum* sums,
                               const int* nans, const unsigned* carries,
                               const int* invalid) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols || *invalid || !op.mask[c]) return;
    double sum;
    if constexpr (sizeof(T) == sizeof(float))
        sum = double(sums[c]) * 0x1p-25;
    else
        sum = wide_square(sums[c], carries[c]) * 0x1p-54;
    if (sum || nans[c]) op.finish(c, sum, 0, nans[c]);
}

template <typename T, typename IdxT>
bool try_fixed_nanmean(const IdxT* idx, NanMeanOp<T> op, int cols,
                       long long nnz, cudaStream_t stream) {
    // At most 2^28 terms below 2^35 fit in a single word for float.
    // For double, each update can contribute at most one carry.
    if (!cols || cols > (1 << 21) || nnz < (1 << 18) || nnz > (1 << 28) ||
        nnz < 8LL * cols)
        return false;
    RmmScratchPool pool(stream);
    const size_t bytes =
        size_t(cols) * (sizeof(T) == sizeof(float) ? 12 : 16) + sizeof(int);
    auto* sums = pool.alloc<PackedSum>((bytes + 7) / 8);
    auto* nans = reinterpret_cast<int*>(sums + cols);
    auto* invalid = nans + cols;
    auto* carries = reinterpret_cast<unsigned*>(invalid + 1);
    nb::gil_scoped_release release;
    MinorSync guard{stream};
    cuda_check(cudaMemsetAsync(sums, 0, bytes, stream), "clear NaN sums");
    constexpr int threads = sizeof(T) == sizeof(float) ? 512 : 1024;
    sum_nanmean<<<2 * device_smem_limits().n_sms, threads, 0, stream>>>(
        idx, op.data, int(nnz), cols, sums, nans, carries, invalid);
    CUDA_CHECK_LAST_ERROR(sum_nanmean);
    finish_nanmean<<<strided_grid(cols, 256), 256, 0, stream>>>(
        op, cols, sums, nans, carries, invalid);
    CUDA_CHECK_LAST_ERROR(finish_nanmean);
    int status;
    cuda_check(cudaMemcpyAsync(&status, invalid, sizeof(int),
                               cudaMemcpyDeviceToHost, stream),
               "read NaN sum status");
    guard.finish();
    return status == 0;
}

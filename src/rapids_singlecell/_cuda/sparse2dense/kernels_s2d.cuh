#pragma once

#include <cuda_runtime.h>

namespace sparse2dense_detail {

constexpr int BLOCK_THREADS = 256;
constexpr int ITEMS_PER_THREAD = 8;
constexpr int TILE_NNZ = BLOCK_THREADS * ITEMS_PER_THREAD;
constexpr int SMEM_ROWS = 256;

template <typename IdxT>
__device__ __forceinline__ long long upper_bound_indptr(
    const IdxT* __restrict__ arr, long long lo, long long hi,
    long long target) {
    while (lo < hi) {
        long long mid = lo + ((hi - lo) >> 1);
        if (static_cast<long long>(arr[mid]) <= target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

}  // namespace sparse2dense_detail

// 1D Merge-Path CSR/CSC scatter into dense output.
// - Coalesced loads of `index` and `data` across warp lanes.
// - Perfectly load-balanced across skewed row/column lengths (e.g. CSC
//   housekeeping genes vs rare genes).
// - Eliminates host `max_nnz` reduction and GPU-CPU sync.
// - Uses plain store/add when `CANONICAL` is true (no duplicate indices),
//   falling back to `atomicAdd` only for non-canonical inputs.
template <typename T, typename IdxT, bool C_ORDER, bool CANONICAL>
__global__ void sparse2dense_kernel(const IdxT* __restrict__ indptr,
                                    const IdxT* __restrict__ index,
                                    const T* __restrict__ data,
                                    T* __restrict__ out, long long major,
                                    long long minor) {
    using namespace sparse2dense_detail;

    const long long total_nnz = static_cast<long long>(indptr[major]);
    if (total_nnz <= 0) return;

    const long long n_tiles = (total_nnz + TILE_NNZ - 1) / TILE_NNZ;

    __shared__ long long s_row_begin;
    __shared__ long long s_row_end;
    __shared__ IdxT s_indptr[SMEM_ROWS + 2];

    for (long long tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const long long nz_begin = tile * TILE_NNZ;
        const long long nz_end = min(nz_begin + TILE_NNZ, total_nnz);

        if (threadIdx.x == 0) {
            s_row_begin = upper_bound_indptr(indptr, 0, major, nz_begin) - 1;
            s_row_end =
                upper_bound_indptr(indptr, s_row_begin, major, nz_end - 1) - 1;
        }
        __syncthreads();

        const long long row_begin = s_row_begin;
        const long long row_end = s_row_end;
        const long long span = row_end - row_begin;
        const bool use_smem = (span > 0 && span <= SMEM_ROWS);

        if (use_smem) {
            for (long long i = threadIdx.x; i <= span + 1; i += BLOCK_THREADS) {
                s_indptr[i] = indptr[row_begin + i];
            }
            __syncthreads();
        }

        for (long long k = nz_begin + threadIdx.x; k < nz_end;
             k += BLOCK_THREADS) {
            long long row;
            if (span == 0) {
                row = row_begin;
            } else if (use_smem) {
                row = row_begin + upper_bound_indptr(s_indptr, 0, span + 1, k) -
                      1;
            } else {
                row = upper_bound_indptr(indptr, row_begin, row_end + 1, k) - 1;
            }

            const long long idx = static_cast<long long>(index[k]);
            if (idx < 0 || idx >= minor) {
                continue;
            }

            const long long res_index =
                C_ORDER ? (row * minor + idx) : (row + idx * major);
            const T val = data[k];

            if constexpr (CANONICAL) {
                if constexpr (C_ORDER) {
                    out[res_index] = val;
                } else {
                    __stcs(&out[res_index], val);
                }
            } else {
                atomicAdd(&out[res_index], val);
            }
        }
        __syncthreads();
    }
}

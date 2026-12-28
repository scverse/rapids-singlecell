#pragma once

#include <cuda_runtime.h>
#include <math.h>

namespace regress_out_detail {

constexpr int S2D_BLOCK_THREADS = 256;
constexpr int S2D_ITEMS_PER_THREAD = 8;
constexpr int S2D_TILE_NNZ = S2D_BLOCK_THREADS * S2D_ITEMS_PER_THREAD;

template <typename IdxT>
__device__ __forceinline__ long long upper_bound_indptr(
    const IdxT* __restrict__ indptr, long long lo, long long hi,
    long long target) {
    while (lo < hi) {
        const long long mid = lo + ((hi - lo) >> 1);
        if (static_cast<long long>(indptr[mid]) <= target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

}  // namespace regress_out_detail

// Subtract (FILL_NEG=false) or write negated (FILL_NEG=true) per-category
// means into a C-contiguous (n_obs, n_genes) matrix.
template <typename T, bool FILL_NEG>
__global__ void cat_means_kernel(T* __restrict__ X, const T* __restrict__ means,
                                 const int* __restrict__ codes, long long n_obs,
                                 long long n_genes, long long n_cats) {
    const long long col_stride =
        static_cast<long long>(blockDim.x) * static_cast<long long>(gridDim.x);
    const long long row_stride = static_cast<long long>(gridDim.y);

    for (long long row = blockIdx.y; row < n_obs; row += row_stride) {
        const int c = codes[row];
        if (c < 0 || static_cast<long long>(c) >= n_cats) continue;
        const T* mean_row = means + static_cast<long long>(c) * n_genes;
        T* x_row = X + row * n_genes;
        for (long long col =
                 static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             col < n_genes; col += col_stride) {
            if constexpr (FILL_NEG) {
                x_row[col] = -mean_row[col];
            } else {
                x_row[col] -= mean_row[col];
            }
        }
    }
}

// Deterministic 1-block-per-gene Q^T @ X for CSC sparse X.
// Q is C-contiguous (n_obs, r); out is C-contiguous (r, n_genes) float64.
template <typename T, typename IdxT>
__global__ void csc_qtx_kernel(const IdxT* __restrict__ indptr,
                               const IdxT* __restrict__ indices,
                               const T* __restrict__ data,
                               const T* __restrict__ Q,
                               double* __restrict__ out, int r, long long n_obs,
                               long long n_genes) {
    constexpr int N_WARPS = 8;  // blockDim.x == 256
    __shared__ double warp_buf[4][N_WARPS];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    for (long long gene = blockIdx.x; gene < n_genes; gene += gridDim.x) {
        const long long start = static_cast<long long>(indptr[gene]);
        const long long stop = static_cast<long long>(indptr[gene + 1]);

        for (int j0 = 0; j0 < r; j0 += 4) {
            const int nj = (r - j0 < 4) ? (r - j0) : 4;
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            for (long long p = start + threadIdx.x; p < stop; p += 256) {
                const long long row = static_cast<long long>(indices[p]);
                if (row < 0 || row >= n_obs) continue;
                const double v = static_cast<double>(data[p]);
                const T* qrow = Q + row * r + j0;
                a0 = fma(v, static_cast<double>(qrow[0]), a0);
                if (nj > 1) a1 = fma(v, static_cast<double>(qrow[1]), a1);
                if (nj > 2) a2 = fma(v, static_cast<double>(qrow[2]), a2);
                if (nj > 3) a3 = fma(v, static_cast<double>(qrow[3]), a3);
            }
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xffffffffu, a0, off);
                if (nj > 1) a1 += __shfl_down_sync(0xffffffffu, a1, off);
                if (nj > 2) a2 += __shfl_down_sync(0xffffffffu, a2, off);
                if (nj > 3) a3 += __shfl_down_sync(0xffffffffu, a3, off);
            }
            if (lane == 0) {
                warp_buf[0][warp] = a0;
                if (nj > 1) warp_buf[1][warp] = a1;
                if (nj > 2) warp_buf[2][warp] = a2;
                if (nj > 3) warp_buf[3][warp] = a3;
            }
            __syncthreads();
            if (warp == 0) {
                double v0 = (lane < N_WARPS) ? warp_buf[0][lane] : 0.0;
                double v1 =
                    (nj > 1 && lane < N_WARPS) ? warp_buf[1][lane] : 0.0;
                double v2 =
                    (nj > 2 && lane < N_WARPS) ? warp_buf[2][lane] : 0.0;
                double v3 =
                    (nj > 3 && lane < N_WARPS) ? warp_buf[3][lane] : 0.0;
                for (int off = 16; off > 0; off >>= 1) {
                    v0 += __shfl_down_sync(0xffffffffu, v0, off);
                    if (nj > 1) v1 += __shfl_down_sync(0xffffffffu, v1, off);
                    if (nj > 2) v2 += __shfl_down_sync(0xffffffffu, v2, off);
                    if (nj > 3) v3 += __shfl_down_sync(0xffffffffu, v3, off);
                }
                if (lane == 0) {
                    out[static_cast<long long>(j0 + 0) * n_genes + gene] = v0;
                    if (nj > 1)
                        out[static_cast<long long>(j0 + 1) * n_genes + gene] =
                            v1;
                    if (nj > 2)
                        out[static_cast<long long>(j0 + 2) * n_genes + gene] =
                            v2;
                    if (nj > 3)
                        out[static_cast<long long>(j0 + 3) * n_genes + gene] =
                            v3;
                }
            }
            __syncthreads();
        }
    }
}

// Balanced 1D-nnz scatter-add of CSR (IS_CSC=false) or CSC (IS_CSC=true)
// nonzeros onto a pre-filled C-contiguous (n_obs, n_genes) dense matrix.
template <typename T, typename IdxT, bool IS_CSC, bool CANONICAL>
__global__ void sparse_add_to_dense_kernel(const IdxT* __restrict__ indptr,
                                           const IdxT* __restrict__ index,
                                           const T* __restrict__ data,
                                           T* __restrict__ out, long long major,
                                           long long minor) {
    using namespace regress_out_detail;

    const long long nnz = static_cast<long long>(indptr[major]);
    if (nnz <= 0) return;

    __shared__ long long s_major_lo;
    __shared__ long long s_major_hi;

    const long long tile_stride =
        static_cast<long long>(gridDim.x) * S2D_TILE_NNZ;

    for (long long tile_start =
             static_cast<long long>(blockIdx.x) * S2D_TILE_NNZ;
         tile_start < nnz; tile_start += tile_stride) {
        const long long tile_end = (tile_start + S2D_TILE_NNZ < nnz)
                                       ? (tile_start + S2D_TILE_NNZ)
                                       : nnz;

        if (threadIdx.x == 0) {
            s_major_lo =
                upper_bound_indptr(indptr, 1, major + 1, tile_start) - 1;
        } else if (threadIdx.x == 1) {
            s_major_hi =
                upper_bound_indptr(indptr, 1, major + 1, tile_end - 1) - 1;
        }
        __syncthreads();

        const long long m_lo = s_major_lo;
        const long long m_hi = s_major_hi;

        const long long thr_start =
            tile_start +
            static_cast<long long>(threadIdx.x) * S2D_ITEMS_PER_THREAD;
        if (thr_start < tile_end) {
            const long long thr_end =
                (thr_start + S2D_ITEMS_PER_THREAD < tile_end)
                    ? (thr_start + S2D_ITEMS_PER_THREAD)
                    : tile_end;

            long long m = (m_lo == m_hi)
                              ? m_lo
                              : (upper_bound_indptr(indptr, m_lo + 1, m_hi + 1,
                                                    thr_start) -
                                 1);
            long long m_end = static_cast<long long>(indptr[m + 1]);

            for (long long p = thr_start; p < thr_end; ++p) {
                while (p >= m_end) {
                    ++m;
                    m_end = static_cast<long long>(indptr[m + 1]);
                }
                const long long idx = static_cast<long long>(index[p]);
                const T val = data[p];
                long long out_idx;
                if constexpr (!IS_CSC) {
                    // CSR: major = n_obs (row = m), minor = n_genes (col = idx)
                    out_idx = m * minor + idx;
                } else {
                    // CSC: major = n_genes (col = m), minor = n_obs (row = idx)
                    out_idx = idx * major + m;
                }
                if constexpr (CANONICAL) {
                    out[out_idx] += val;
                } else {
                    atomicAdd(&out[out_idx], val);
                }
            }
        }
        __syncthreads();
    }
}

#pragma once

#include <cuda_runtime.h>

namespace pr_detail {

constexpr int NORM_BLOCK_SIZE = 256;
constexpr int ITEMS_PER_THREAD = 8;
constexpr int TILE_NNZ = NORM_BLOCK_SIZE * ITEMS_PER_THREAD;
constexpr int SMEM_ROWS = 256;

template <typename T>
__device__ __forceinline__ T pr_clamp(T r, T clip) {
    if (r < -clip) r = -clip;
    if (r > clip) r = clip;
    return r;
}

template <typename T>
__device__ __forceinline__ T pr_residual(T val, T mu, T inv_theta, T clip) {
    T r = (val - mu) * rsqrt(mu + mu * mu * inv_theta);
    return pr_clamp(r, clip);
}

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

}  // namespace pr_detail

// Coalesced fill of zero-count Pearson residuals across the full dense
// (n_cells, n_genes) C-order output matrix.
template <typename T>
__global__ void fill_zero_norm_res_kernel(const T* __restrict__ sums_cells,
                                          const T* __restrict__ sums_genes,
                                          T* __restrict__ residuals,
                                          const T inv_sum_total, const T clip,
                                          const T inv_theta, int n_cells,
                                          int n_genes) {
    const long long col_stride = static_cast<long long>(blockDim.x) * gridDim.x;
    const long long row_stride = static_cast<long long>(gridDim.y);
    for (long long cell = blockIdx.y; cell < n_cells; cell += row_stride) {
        const T cell_scale = sums_cells[cell] * inv_sum_total;
        T* out_row = residuals + cell * n_genes;
        for (long long gene =
                 static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             gene < n_genes; gene += col_stride) {
            const T mu = cell_scale * sums_genes[gene];
            out_row[gene] = pr_detail::pr_residual((T)0, mu, inv_theta, clip);
        }
    }
}

// Merge-Path scatter of canonical CSC nonzeros onto pre-filled C-order
// residuals matrix with streaming non-allocating stores.
template <typename T, typename IdxT>
__global__ void sparse_norm_res_csc_scatter_kernel(
    const IdxT* __restrict__ indptr, const IdxT* __restrict__ index,
    const T* __restrict__ data, const T* __restrict__ sums_cells,
    const T* __restrict__ sums_genes, T* __restrict__ residuals,
    const T inv_sum_total, const T clip, const T inv_theta, int n_cells,
    int n_genes) {
    using namespace pr_detail;

    const long long total_nnz = static_cast<long long>(indptr[n_genes]);
    if (total_nnz <= 0) return;

    const long long n_tiles = (total_nnz + TILE_NNZ - 1) / TILE_NNZ;

    __shared__ long long s_gene_begin;
    __shared__ long long s_gene_end;
    __shared__ IdxT s_indptr[SMEM_ROWS + 2];

    for (long long tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const long long nz_begin = tile * TILE_NNZ;
        const long long nz_end = min(nz_begin + TILE_NNZ, total_nnz);

        if (threadIdx.x == 0) {
            s_gene_begin = upper_bound_indptr(indptr, 0, n_genes, nz_begin) - 1;
            s_gene_end =
                upper_bound_indptr(indptr, s_gene_begin, n_genes, nz_end - 1) -
                1;
        }
        __syncthreads();

        const long long g_begin = s_gene_begin;
        const long long g_end = s_gene_end;
        const long long span = g_end - g_begin;
        const bool use_smem = (span > 0 && span <= SMEM_ROWS);

        if (use_smem) {
            for (long long i = threadIdx.x; i <= span + 1;
                 i += NORM_BLOCK_SIZE) {
                s_indptr[i] = indptr[g_begin + i];
            }
            __syncthreads();
        }

        for (long long k = nz_begin + threadIdx.x; k < nz_end;
             k += NORM_BLOCK_SIZE) {
            long long gene;
            if (span == 0) {
                gene = g_begin;
            } else if (use_smem) {
                gene =
                    g_begin + upper_bound_indptr(s_indptr, 0, span + 1, k) - 1;
            } else {
                gene = upper_bound_indptr(indptr, g_begin, g_end + 1, k) - 1;
            }
            const long long cell = static_cast<long long>(index[k]);
            if (cell < 0 || cell >= n_cells) continue;
            const T mu = sums_genes[gene] * sums_cells[cell] * inv_sum_total;
            __stcs(&residuals[cell * n_genes + gene],
                   pr_residual(data[k], mu, inv_theta, clip));
        }
        __syncthreads();
    }
}

// Two-phase block-per-cell CSR Pearson residuals:
// Phase 1 writes zero-count residuals coalesced across n_genes.
// Phase 2 overwrites canonical nonzero entries coalesced across the row.
template <typename T, typename IdxT>
__global__ void sparse_norm_res_csr_kernel(
    const IdxT* __restrict__ indptr, const IdxT* __restrict__ index,
    const T* __restrict__ data, const T* __restrict__ sums_cells,
    const T* __restrict__ sums_genes, T* __restrict__ residuals,
    const T inv_sum_total, const T clip, const T inv_theta, int n_cells,
    int n_genes) {
    for (long long cell = blockIdx.x; cell < n_cells; cell += gridDim.x) {
        const T cell_scale = sums_cells[cell] * inv_sum_total;
        T* out_row = residuals + cell * n_genes;

        for (int gene = threadIdx.x; gene < n_genes; gene += blockDim.x) {
            const T mu = cell_scale * sums_genes[gene];
            out_row[gene] = pr_detail::pr_residual((T)0, mu, inv_theta, clip);
        }
        __syncthreads();

        const IdxT start = indptr[cell];
        const IdxT stop = indptr[cell + 1];
        for (IdxT i = start + threadIdx.x; i < stop; i += blockDim.x) {
            const long long gene = static_cast<long long>(index[i]);
            if (gene < 0 || gene >= n_genes) continue;
            const T mu = cell_scale * sums_genes[gene];
            out_row[gene] =
                pr_detail::pr_residual(data[i], mu, inv_theta, clip);
        }
        __syncthreads();
    }
}

// Coalesced dense Pearson residuals: threadIdx.x spans contiguous genes,
// blockIdx.y spans cells.
template <typename T>
__global__ void dense_norm_res_kernel(const T* __restrict__ X,
                                      T* __restrict__ residuals,
                                      const T* __restrict__ sums_cells,
                                      const T* __restrict__ sums_genes,
                                      const T inv_sum_total, const T clip,
                                      const T inv_theta, int n_cells,
                                      int n_genes) {
    const long long col_stride = static_cast<long long>(blockDim.x) * gridDim.x;
    const long long row_stride = static_cast<long long>(gridDim.y);
    for (long long cell = blockIdx.y; cell < n_cells; cell += row_stride) {
        const T cell_scale = sums_cells[cell] * inv_sum_total;
        const T* x_row = X + cell * n_genes;
        T* out_row = residuals + cell * n_genes;
        for (long long gene =
                 static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             gene < n_genes; gene += col_stride) {
            const T mu = cell_scale * sums_genes[gene];
            out_row[gene] =
                pr_detail::pr_residual(x_row[gene], mu, inv_theta, clip);
        }
    }
}

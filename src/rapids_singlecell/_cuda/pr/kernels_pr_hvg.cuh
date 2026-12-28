#pragma once

#include <cuda_runtime.h>

namespace pr_hvg_detail {

constexpr int SUM_BLOCK_SIZE = 128;
constexpr int HVG_BLOCK_SIZE = 256;

template <typename T>
__device__ __forceinline__ T hvg_residual(T val, T mu, T inv_theta, T clip) {
    T diff = val - mu;
    return fmin(fmax(diff * rsqrt(mu + mu * mu * inv_theta), -clip), clip);
}

__device__ __forceinline__ void chan_merge(int& n_a, double& mean_a,
                                           double& m2_a, int n_b, double mean_b,
                                           double m2_b) {
    if (n_b == 0) return;
    if (n_a == 0) {
        n_a = n_b;
        mean_a = mean_b;
        m2_a = m2_b;
        return;
    }
    const int n = n_a + n_b;
    const double delta = mean_b - mean_a;
    mean_a += delta * (static_cast<double>(n_b) / static_cast<double>(n));
    m2_a += m2_b + delta * delta *
                       (static_cast<double>(n_a) * static_cast<double>(n_b) /
                        static_cast<double>(n));
    n_a = n;
}

}  // namespace pr_hvg_detail

// Compute column sums (sums_genes) and row sums (sums_cells) from CSC sparse
// matrix. One block per gene with coalesced nonzero reads and warp/block
// reduction for sums_genes.
template <typename T, typename IdxT>
__global__ void sparse_sum_csc_kernel(const IdxT* __restrict__ indptr,
                                      const IdxT* __restrict__ index,
                                      const T* __restrict__ data,
                                      T* __restrict__ sums_genes,
                                      T* __restrict__ sums_cells, int n_genes) {
    int gene = blockIdx.x;
    if (gene >= n_genes) return;

    IdxT start = indptr[gene];
    IdxT stop = indptr[gene + 1];
    T col_sum = (T)0;
    for (IdxT i = start + threadIdx.x; i < stop; i += blockDim.x) {
        T val = data[i];
        col_sum += val;
        atomicAdd(&sums_cells[index[i]], val);
    }

    // Warp reduction
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        col_sum += __shfl_down_sync(0xffffffffu, col_sum, offset);
    }

    constexpr int MAX_WARPS = pr_hvg_detail::SUM_BLOCK_SIZE / 32;
    __shared__ T warp_sums[MAX_WARPS];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = col_sum;
    __syncthreads();

    if (warp == 0) {
        T v = (lane < MAX_WARPS) ? warp_sums[lane] : (T)0;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (lane == 0) sums_genes[gene] = v;
    }
}

// Parallel block-per-gene variance of clipped Pearson residuals (CSC sparse).
// Phase 1 accumulates shifted zero-count residuals coalesced over all cells.
// Phase 2 applies exact delta corrections coalesced over the gene's nonzeros.
template <typename T, typename IdxT>
__global__ void csc_hvg_res_kernel(
    const IdxT* __restrict__ indptr, const IdxT* __restrict__ index,
    const T* __restrict__ data, const T* __restrict__ sums_genes,
    const T* __restrict__ sums_cells, T* __restrict__ residuals,
    const T inv_sum_total, const T clip, const T inv_theta, int n_genes,
    int n_cells) {
    const int gene = blockIdx.x;
    if (gene >= n_genes) return;

    const IdxT start = indptr[gene];
    const IdxT stop = indptr[gene + 1];
    const T gene_sum = sums_genes[gene];
    if (n_cells <= 0 || start == stop || gene_sum == (T)0) {
        if (threadIdx.x == 0) residuals[gene] = (T)0;
        return;
    }

    const T gene_scale = gene_sum * inv_sum_total;
    double ref = 0.0;
    if (sums_cells[0] > (T)0) {
        const double r0 = static_cast<double>(pr_hvg_detail::hvg_residual(
            (T)0, gene_scale * sums_cells[0], inv_theta, clip));
        if (isfinite(r0)) ref = r0;
    }

    double s1 = 0.0;
    double s2 = 0.0;

    // Phase 1: zero-count baseline across all cells (100% coalesced).
    for (int cell = threadIdx.x; cell < n_cells; cell += blockDim.x) {
        const T mu = gene_scale * sums_cells[cell];
        const double d0 = static_cast<double>(pr_hvg_detail::hvg_residual(
                              (T)0, mu, inv_theta, clip)) -
                          ref;
        s1 += d0;
        s2 = fma(d0, d0, s2);
    }

    // Phase 2: delta correction for canonical nonzeros (100% coalesced).
    for (IdxT i = start + threadIdx.x; i < stop; i += blockDim.x) {
        const int cell = static_cast<int>(index[i]);
        const T mu = gene_scale * sums_cells[cell];
        const double d0 = static_cast<double>(pr_hvg_detail::hvg_residual(
                              (T)0, mu, inv_theta, clip)) -
                          ref;
        const double d1 = static_cast<double>(pr_hvg_detail::hvg_residual(
                              data[i], mu, inv_theta, clip)) -
                          ref;
        const double dd = d1 - d0;
        s1 += dd;
        s2 = fma(dd, d1 + d0, s2);
    }

    // Warp reduction
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        s1 += __shfl_down_sync(0xffffffffu, s1, offset);
        s2 += __shfl_down_sync(0xffffffffu, s2, offset);
    }

    constexpr int N_WARPS = pr_hvg_detail::HVG_BLOCK_SIZE / 32;
    __shared__ double warp_s1[N_WARPS];
    __shared__ double warp_s2[N_WARPS];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        warp_s1[warp] = s1;
        warp_s2[warp] = s2;
    }
    __syncthreads();

    if (warp == 0) {
        double v1 = (lane < N_WARPS) ? warp_s1[lane] : 0.0;
        double v2 = (lane < N_WARPS) ? warp_s2[lane] : 0.0;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            v1 += __shfl_down_sync(0xffffffffu, v1, offset);
            v2 += __shfl_down_sync(0xffffffffu, v2, offset);
        }
        if (lane == 0) {
            const double inv_n = 1.0 / static_cast<double>(n_cells);
            const double var = (v2 - (v1 * v1) * inv_n) * inv_n;
            residuals[gene] = static_cast<T>(var > 0.0 ? var : 0.0);
        }
    }
}

// Parallel block-per-gene variance of clipped Pearson residuals
// (dense, column-major / F-order) using Chan's parallel Welford merge.
template <typename T>
__global__ void dense_hvg_res_kernel(const T* __restrict__ data,
                                     const T* __restrict__ sums_genes,
                                     const T* __restrict__ sums_cells,
                                     T* __restrict__ residuals,
                                     const T inv_sum_total, const T clip,
                                     const T inv_theta, int n_genes,
                                     int n_cells) {
    const int gene = blockIdx.x;
    if (gene >= n_genes) return;

    const T gene_sum = sums_genes[gene];
    if (n_cells <= 0 || gene_sum == (T)0) {
        if (threadIdx.x == 0) residuals[gene] = (T)0;
        return;
    }

    const T gene_scale = gene_sum * inv_sum_total;
    const T* col_ptr = data + static_cast<long long>(gene) * n_cells;

    int count = 0;
    double mean = 0.0;
    double m2 = 0.0;

    for (int cell = threadIdx.x; cell < n_cells; cell += blockDim.x) {
        const T mu = gene_scale * sums_cells[cell];
        const double x = static_cast<double>(
            pr_hvg_detail::hvg_residual(col_ptr[cell], mu, inv_theta, clip));
        ++count;
        const double delta = x - mean;
        mean += delta / static_cast<double>(count);
        const double delta2 = x - mean;
        m2 = fma(delta, delta2, m2);
    }

    // Warp-level Chan merge
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        const int other_n = __shfl_down_sync(0xffffffffu, count, offset);
        const double other_m = __shfl_down_sync(0xffffffffu, mean, offset);
        const double other_m2 = __shfl_down_sync(0xffffffffu, m2, offset);
        pr_hvg_detail::chan_merge(count, mean, m2, other_n, other_m, other_m2);
    }

    constexpr int N_WARPS = pr_hvg_detail::HVG_BLOCK_SIZE / 32;
    __shared__ int warp_n[N_WARPS];
    __shared__ double warp_mean[N_WARPS];
    __shared__ double warp_m2[N_WARPS];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        warp_n[warp] = count;
        warp_mean[warp] = mean;
        warp_m2[warp] = m2;
    }
    __syncthreads();

    if (warp == 0) {
        int c = (lane < N_WARPS) ? warp_n[lane] : 0;
        double m = (lane < N_WARPS) ? warp_mean[lane] : 0.0;
        double s = (lane < N_WARPS) ? warp_m2[lane] : 0.0;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            const int other_n = __shfl_down_sync(0xffffffffu, c, offset);
            const double other_m = __shfl_down_sync(0xffffffffu, m, offset);
            const double other_m2 = __shfl_down_sync(0xffffffffu, s, offset);
            pr_hvg_detail::chan_merge(c, m, s, other_n, other_m, other_m2);
        }
        if (lane == 0) {
            residuals[gene] = static_cast<T>(s / static_cast<double>(n_cells));
        }
    }
}

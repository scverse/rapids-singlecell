#pragma once

#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>

// Permuting the rows of W permutes its spatial lag z and row sums r.
// Moran uses sum_i x_i (z_pi(i) - z_i) with z = W (x - mean).
// Geary uses the uncentered lag and also needs sum_i x_i^2 (r_pi(i) - r_i)
// for nonuniform row sums.

constexpr int AUTOCORR_BLOCK = 256;
constexpr int AUTOCORR_ROUNDS = 6;
constexpr int AUTOCORR_BATCH = 16;

__device__ __forceinline__ unsigned int autocorr_fmix32(unsigned int h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h ^ (h >> 16);
}

// A bijection of [0, size), size >= 2: a Feistel network on the bits covering
// size (halves of unequal width when odd; widths swap every round, an even
// number of rounds restores them), cycle-walked into range.
__device__ __forceinline__ unsigned int autocorr_permute(
    unsigned int x, unsigned int size, const unsigned int* keys) {
    const int bits = 32 - __clz(size - 1);
    const int w_right = bits / 2;
    do {
        int wl = bits - w_right;
        int wr = w_right;
        unsigned int l = x >> wr;
        unsigned int r = x & ((1u << wr) - 1u);
        for (int round = 0; round < AUTOCORR_ROUNDS; ++round) {
            const unsigned int f =
                autocorr_fmix32(r ^ keys[round]) & ((1u << wl) - 1u);
            const unsigned int next = l ^ f;
            l = r;
            r = next;
            const int w = wl;
            wl = wr;
            wr = w;
        }
        x = (l << wr) | r;
    } while (x >= size);
    return x;
}

__global__ void autocorr_permutation_kernel(const unsigned int* keys, int n,
                                            int* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = autocorr_permute(i, n, keys);
}

// Each grid row scores up to BATCH permutations with their own round keys.
template <typename T, bool GEARY, bool UNIFORM, int BATCH>
__global__ void autocorr_sums_kernel(const T* __restrict__ x,
                                     const double* __restrict__ z,
                                     const double* __restrict__ r,
                                     const T* __restrict__ offsets, int n,
                                     int n_genes, const unsigned int* keys,
                                     const int* permutation, int n_scores,
                                     int start, double* __restrict__ out) {
    constexpr int terms = UNIFORM ? 1 : 2;
    constexpr int stride = terms * 32;
    __shared__ double block_sums[BATCH * stride];
    const int first = start + blockIdx.y * BATCH;
    const int batch = BATCH == 1 ? 1 : min(n_scores - first, BATCH);
    for (int t = threadIdx.x; t < batch * stride; t += blockDim.x)
        block_sums[t] = 0.0;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int gene = blockIdx.z * 32 + lane;
    const double offset = gene < n_genes ? offsets[gene] : 0;
    double a[BATCH] = {}, b[BATCH] = {};
    const int warps = (gridDim.x * blockDim.x) >> 5;
    for (long long i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; i < n;
         i += warps) {
        const double xv = gene < n_genes ? x[i * n_genes + gene] - offset : 0;
        if (!__any_sync(0xFFFFFFFFu, xv != 0)) continue;
        const double zi = xv != 0 ? z[i * n_genes + gene] : 0;
        const double ri = UNIFORM ? 0 : r[i];
        int mine = i;
        if constexpr (BATCH == 1) {
            mine = permutation[i];
        } else if (lane < batch) {
            // Lane p computes a source row shared by every gene in the warp.
            const long long score = (long long)first + lane;
            mine = autocorr_permute(i, n, keys + score * AUTOCORR_ROUNDS);
        }
#pragma unroll
        for (int p = 0; p < BATCH; ++p) {
            const int j = BATCH == 1 ? mine : __shfl_sync(0xFFFFFFFFu, mine, p);
            if (p < batch && xv != 0) {
                a[p] += xv * (z[(long long)j * n_genes + gene] - zi);
                if constexpr (!UNIFORM)
                    b[p] += (GEARY ? xv * xv : xv) * (r[j] - ri);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < BATCH; ++p) {
        if (p < batch && gene < n_genes) {
            atomicAdd(&block_sums[p * stride + lane], a[p]);
            if constexpr (!UNIFORM)
                atomicAdd(&block_sums[p * stride + 32 + lane], b[p]);
        }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < batch * stride; t += blockDim.x) {
        const int g = blockIdx.z * 32 + t % 32;
        if (g < n_genes)
            atomicAdd(&out[((long long)first * terms + t / 32) * n_genes + g],
                      block_sums[t]);
    }
}

// A warp scatters one CSR row into blocks of selected genes.
template <typename T, typename P>
__global__ void autocorr_csr_blocks_kernel(const P* indptr, const int* indices,
                                           const T* data, int n, int first,
                                           int blocks, int width,
                                           const int* gene_offsets, T* out,
                                           bool canonical) {
    const long long row =
        ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const P end = indptr[row + 1];
    P lo = indptr[row];
    if (canonical && lane == 0 && first) {
        P hi = end;
        while (lo < hi) {
            const P mid = lo + (hi - lo) / 2;
            const int col = indices[mid];
            if ((gene_offsets ? gene_offsets[col] : col) < first)
                lo = mid + 1;
            else
                hi = mid;
        }
    }
    lo = __shfl_sync(0xFFFFFFFFu, lo, 0);
    for (long long k = (long long)lo + lane; k < end; k += 32) {
        const int col = indices[k];
        const int rank = gene_offsets ? gene_offsets[col] : col;
        const int g = rank - first;
        if (g < 0 || g >= (long long)blocks * width) {
            if (canonical) break;
            continue;
        }
        if (gene_offsets && rank == gene_offsets[col + 1]) continue;
        const int block = width == 32 ? g >> 5 : g / width;
        T* dest =
            out + ((long long)block * n + row) * width + (g - block * width);
        if (canonical)
            *dest = data[k];
        else
            atomicAdd(dest, data[k]);
    }
}

template <typename T, typename P>
__global__ void autocorr_normalize_kernel(const P* indptr, const T* weights,
                                          int n, T* normalized) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        const P begin = indptr[i], end = indptr[i + 1];
        double sum = 0;
        for (P e = begin; e < end; ++e) sum += weights[e];
        const double scale = sum == 0 ? 0 : 1.0 / sum;
        for (P e = begin; e < end; ++e) normalized[e] = weights[e] * scale;
    }
}

// Sum the translated expression in a fixed order for Moran permutations.
// TwoSum carries the rounding error through both local and block reductions.
struct AutocorrAdd {
    __device__ double2 operator()(double2 a, double2 b) const {
        const double sum = a.x + b.x;
        const double v = sum - a.x;
        const double error = (a.x - (sum - v)) + (b.x - v);
        return make_double2(sum, (a.y + b.y) + error);
    }
};

// Preserve structural zeros. Fully nonzero genes use the first value as
// origin to retain small variations on large expression offsets.
template <typename T>
__global__ void autocorr_offsets_kernel(const T* x, int n, int n_genes, T* out,
                                        double* center_sums) {
    const int g = blockIdx.x;
    T offset = x[g];
    for (long long start = 0; offset != 0 && start < n; start += blockDim.x) {
        const long long i = start + threadIdx.x;
        if (__syncthreads_or(i < n && x[i * n_genes + g] == 0)) offset = 0;
    }
    if (threadIdx.x == 0) out[g] = offset;
    if (!center_sums) return;

    using Reduce = cub::BlockReduce<double2, AUTOCORR_BLOCK>;
    __shared__ Reduce::TempStorage temp;
    double2 sum = {};
    for (long long i = threadIdx.x; i < n; i += blockDim.x) {
        const double v = (double)x[i * n_genes + g] - offset;
        sum = AutocorrAdd{}(sum, make_double2(v, 0));
    }
    sum = Reduce(temp).Reduce(sum, AutocorrAdd{});
    if (threadIdx.x == 0) {
        // Renormalize the pair so its first component is the rounded sum.
        sum = AutocorrAdd{}(make_double2(sum.x, 0), make_double2(sum.y, 0));
        center_sums[g] = sum.x;
        center_sums[n_genes + g] = sum.y;
    }
}

// A warp spans 32 genes of one cell. Compute the observed numerator
// directly from the edges. Only permutation tests need a stored spatial lag.
template <typename T, typename P, bool GEARY, bool SAVE_LAG,
          bool CENTER = false>
__global__ void autocorr_observed_kernel(
    const P* __restrict__ indptr, const int* __restrict__ indices,
    const T* __restrict__ weights, const T* __restrict__ x,
    const double* __restrict__ row, const double* __restrict__ col,
    const T* __restrict__ offsets, int n, int n_genes, double* __restrict__ z,
    double* __restrict__ stats) {
    const int lane = threadIdx.x & 31;
    const int gene = blockIdx.z * 32 + lane;
    const int warps = (gridDim.x * blockDim.x) >> 5;
    double s[4] = {};
    if (gene < n_genes) {
        const double offset = offsets[gene];
        const double sum_x = CENTER ? stats[4 * n_genes + gene] : 0;
        const double sum_err = CENTER ? stats[5 * n_genes + gene] : 0;
        for (long long i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; i < n;
             i += warps) {
            const double v = x[i * n_genes + gene] - offset;
            const auto score_neighbors = [&](double origin) {
                double lag = 0, centered = 0;
                for (P e = indptr[i]; e < indptr[i + 1]; ++e) {
                    const double other =
                        x[(long long)indices[e] * n_genes + gene] - origin;
                    const double w = weights[e];
                    if constexpr (SAVE_LAG || !GEARY) lag += w * other;
                    if constexpr (CENTER) {
                        // Compute n*x - sum(x) before dividing, retaining the
                        // rounding errors of both the product and the sum.
                        const double scaled = __dmul_rn(n, other);
                        const double err = __fma_rn(n, other, -scaled);
                        const double delta = (scaled - sum_x) + (err - sum_err);
                        // Rounding before addition lets opposite terms cancel.
                        centered += __dmul_rn(w, delta);
                    }
                    if constexpr (GEARY)
                        s[3] += w * ((v - other) * (v - other));
                }
                if constexpr (SAVE_LAG)
                    z[i * n_genes + gene] = CENTER ? centered / n : lag;
                return lag;
            };
            // A zero origin skips an FP64 subtraction on every edge.
            const double lag =
                offset == 0 ? score_neighbors(0.0) : score_neighbors(offset);
            s[0] += v;
            s[1] += v * v;
            if constexpr (!GEARY) {
                s[2] += (row[i] + col[i]) * v;
                s[3] += v * lag;
            }
        }
    }
    __shared__ double block_sums[4 * 32];
    if (threadIdx.x < 4 * 32) block_sums[threadIdx.x] = 0.0;
    __syncthreads();
    if (gene < n_genes)
        for (int t = 0; t < 4; ++t) atomicAdd(&block_sums[t * 32 + lane], s[t]);
    __syncthreads();
    if (threadIdx.x < 4 * 32 && gene < n_genes)
        atomicAdd(&stats[(threadIdx.x / 32) * n_genes + gene],
                  block_sums[threadIdx.x]);
}

// sum w, sum w^2 and sum_ij w_ij w_ji of a canonical CSR matrix (sorted,
// unique columns per row): each edge looks for its mirror in the target row.
template <typename T, typename P>
__global__ void autocorr_moments_kernel(const P* __restrict__ indptr,
                                        const int* __restrict__ indices,
                                        const T* __restrict__ data, int n,
                                        double* __restrict__ row,
                                        double* __restrict__ col,
                                        double* __restrict__ out) {
    double s[3] = {0.0, 0.0, 0.0};
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        double sum = 0.0;
        for (P e = indptr[i]; e < indptr[i + 1]; ++e) {
            const double w = data[e];
            const int j = indices[e];
            sum += w;
            atomicAdd(&col[j], w);
            s[1] += w * w;
            P lo = indptr[j], hi = indptr[j + 1];
            while (lo < hi) {  // first column >= i in row j
                const P mid = lo + (hi - lo) / 2;
                if (indices[mid] < i)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            if (lo < indptr[j + 1] && indices[lo] == i) s[2] += w * data[lo];
        }
        row[i] = sum;
        s[0] += sum;
    }
    for (int t = 0; t < 3; ++t) {
        double v = s[t];
        for (int o = 16; o > 0; o >>= 1)
            v += __shfl_down_sync(0xFFFFFFFFu, v, o);
        if ((threadIdx.x & 31) == 0) atomicAdd(&out[t], v);
    }
}

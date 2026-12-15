#pragma once

#include <cuda_runtime.h>
#include <climits>
#include "../minor_tiles.cuh"

template <typename T>
__global__ void qc_dense_kernel(const T* __restrict__ data,
                                T* __restrict__ sums_cells,
                                T* __restrict__ sums_genes,
                                int* __restrict__ cell_ex,
                                int* __restrict__ gene_ex, int n_cells,
                                int n_genes) {
    int cell = blockDim.x * blockIdx.x + threadIdx.x;
    int gene = blockDim.y * blockIdx.y + threadIdx.y;
    if (cell >= n_cells || gene >= n_genes) return;
    long long idx = (long long)cell * n_genes + gene;
    T v = data[idx];
    if (v != T(0)) {
        atomicAdd(&sums_genes[gene], v);
        atomicAdd(&sums_cells[cell], v);
        atomicAdd(&gene_ex[gene], 1);
        atomicAdd(&cell_ex[cell], 1);
    }
}

template <typename T>
__global__ void qc_dense_sub_kernel(const T* __restrict__ data,
                                    T* __restrict__ sums_cells,
                                    const bool* __restrict__ mask, int n_cells,
                                    int n_genes) {
    int cell = blockDim.x * blockIdx.x + threadIdx.x;
    int gene = blockDim.y * blockIdx.y + threadIdx.y;
    if (cell >= n_cells || gene >= n_genes) return;
    if (!mask[gene]) return;
    long long idx = (long long)cell * n_genes + gene;
    atomicAdd(&sums_cells[cell], data[idx]);
}

// A compressed matrix and its transpose use the same pair of output buffers
// per axis. The minor dimension is inferred from the length of these buffers.
template <typename Sums, typename Counts>
inline int qc_length(const Sums& sums, const Counts& counts) {
    nb_require(sums.ndim() == 1 && counts.ndim() == 1 &&
                   sums.shape(0) == counts.shape(0) && sums.shape(0) <= INT_MAX,
               "sparse_qc: sums and counts must be equal-length vectors");
    return static_cast<int>(sums.shape(0));
}

/// Minor-axis totals and detection counts. Filters count positive values,
/// while QC metrics count all nonzero values, including negative values.
template <typename T>
struct QcOp {
    const T* data;
    T* sums;
    int* counts;
    bool positive_only;
    int tile_size;
    static constexpr size_t bytes_per_col = sizeof(double) + sizeof(int);
    static constexpr bool needs_rows = false;

    __device__ bool detected(T v) const {
        return positive_only ? v > T(0) : v != T(0);
    }
    __device__ bool row_active(int) const {
        return true;
    }
    __device__ void zero_col(char* pad, int g, int) const {
        auto* s = reinterpret_cast<double*>(pad);
        s[g] = 0.0;
        reinterpret_cast<int*>(s + tile_size)[g] = 0;
    }
    __device__ void add(char* pad, long long q, int g) const {
        auto* s = reinterpret_cast<double*>(pad);
        const T v = data[q];
        atomicAdd(&s[g], static_cast<double>(v));
        if (detected(v))
            atomicAdd(&reinterpret_cast<int*>(s + tile_size)[g], 1);
    }
    __device__ void flush_col(const char* pad, int, int col, int g) const {
        const auto* s = reinterpret_cast<const double*>(pad);
        const int c = reinterpret_cast<const int*>(s + tile_size)[g];
        if (s[g] != 0.0) atomicAdd(&sums[col], static_cast<T>(s[g]));
        if (c != 0) atomicAdd(&counts[col], c);
    }
    __device__ void add_global(long long q, int col, int) const {
        const T v = data[q];
        atomicAdd(&sums[col], v);
        if (detected(v)) atomicAdd(&counts[col], 1);
    }
};

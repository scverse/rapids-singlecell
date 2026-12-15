#pragma once

#include <cuda_runtime.h>
#include "../minor_tiles.cuh"

// Compile-time selector for which raw accumulators a kernel writes. Combined as
// a bitmask so each kernel instantiation emits only the atomicAdds (and only
// touches the output buffers) that the caller actually requested. A null buffer
// pointer is never dereferenced because its bit is absent from MASK.
constexpr int AGGR_SUM = 1;    // sum of values
constexpr int AGGR_COUNT = 2;  // count of nonzero entries
constexpr int AGGR_SQSUM = 4;  // sum of squared values

template <typename T, int MASK>
struct AggrOp {
    const T* data;
    double* out_sum;
    double* out_count;
    double* out_sqsum;
    static constexpr bool squares = MASK & AGGR_SQSUM,
                          counts = MASK & AGGR_COUNT;
    __device__ T value(long long q, int) const {
        return data[q];
    }
    __device__ bool count(double v) const {
        return v != 0.;
    }
    __device__ void finish(size_t k, double sum, double sq, int n) const {
        if constexpr (MASK & AGGR_SUM) out_sum[k] += sum;
        if constexpr (counts) out_count[k] += n;
        if constexpr (squares) out_sqsum[k] += sq;
    }
};

// sparse -> dense aggregate (CSR by cells), mask per cell, cats per cell.
// Kept for the host-streaming path (rank_stream.cu): it stages row blocks and
// overlaps copies with compute, so the per-block sync of the tile sweep would
// cost it more than the atomics do.
template <typename T, typename IdxT, int MASK>
__global__ void csr_aggr_kernel(
    const IdxT* __restrict__ indptr, const IdxT* __restrict__ index,
    const T* __restrict__ data, double* __restrict__ out_sum,
    double* __restrict__ out_count, double* __restrict__ out_sqsum,
    const int* __restrict__ cats, const bool* __restrict__ mask, size_t n_cells,
    size_t n_genes) {
    size_t cell = blockIdx.x;
    if (cell >= n_cells || !mask[cell]) return;
    IdxT cell_start = indptr[cell];
    IdxT cell_end = indptr[cell + 1];
    size_t group = static_cast<size_t>(cats[cell]);
    for (IdxT p = cell_start + threadIdx.x; p < cell_end; p += blockDim.x) {
        size_t idx = group * n_genes + static_cast<size_t>(index[p]);
        double v = static_cast<double>(data[p]);
        if constexpr (MASK & AGGR_SUM) atomicAdd(&out_sum[idx], v);
        if constexpr (MASK & AGGR_COUNT) {
            if (v != 0.0) atomicAdd(&out_count[idx], 1.0);
        }
        if constexpr (MASK & AGGR_SQSUM) atomicAdd(&out_sqsum[idx], v * v);
    }
}

// The host-streaming rank kernels launch one block per staged column.
template <typename T, typename IdxT, int MASK>
__global__ void csc_aggr_kernel(
    const IdxT* __restrict__ indptr, const IdxT* __restrict__ index,
    const T* __restrict__ data, double* __restrict__ out_sum,
    double* __restrict__ out_count, double* __restrict__ out_sqsum,
    const int* __restrict__ cats, const bool* __restrict__ mask, size_t n_cells,
    size_t n_genes) {
    size_t gene = blockIdx.x;
    if (gene >= n_genes) return;
    const long long gene_start = indptr[gene];
    const long long gene_end = indptr[gene + 1];
    if (gene_start < 0 || gene_start >= gene_end) return;
    for (long long p = gene_start + threadIdx.x; p < gene_end;
         p += blockDim.x) {
        size_t cell = static_cast<size_t>(index[p]);
        if (cell >= n_cells || !mask[cell] || cats[cell] < 0) continue;
        size_t group = static_cast<size_t>(cats[cell]);
        size_t idx = group * n_genes + gene;
        double v = static_cast<double>(data[p]);
        if constexpr (MASK & AGGR_SUM) atomicAdd(&out_sum[idx], v);
        if constexpr (MASK & AGGR_COUNT) {
            if (v != 0.0) atomicAdd(&out_count[idx], 1.0);
        }
        if constexpr (MASK & AGGR_SQSUM) atomicAdd(&out_sqsum[idx], v * v);
    }
}

template <int MASK>
constexpr int csc_planes =
    !!(MASK & AGGR_SUM) + !!(MASK & AGGR_COUNT) + !!(MASK & AGGR_SQSUM);

template <int MASK>
__device__ inline void add_csc_totals(double* sums, double* counts,
                                      double* squares, size_t i, double s,
                                      double c, double sq) {
    if constexpr (MASK & AGGR_SUM) sums[i] += s;
    if constexpr (MASK & AGGR_COUNT) counts[i] += c;
    if constexpr (MASK & AGGR_SQSUM) squares[i] += sq;
}

// One warp owns a gene. Each group has 2^shift adjacent bins, so lanes
// processing a common group can accumulate independently. Large histograms
// (slots == 0) use the output directly, with no scratch or extra passes.
template <typename T, typename IdxT, int MASK>
__global__ void csc_aggr_warp_kernel(const IdxT* indptr, const IdxT* index,
                                     const T* data, double* out_sum,
                                     double* out_count, double* out_sqsum,
                                     const int* cats, const bool* mask,
                                     size_t n_cells, size_t n_genes,
                                     int n_groups, long long nnz, int slots,
                                     int shift) {
    constexpr unsigned full = 0xffffffffu;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const size_t gene = blockIdx.x * (blockDim.x / 32) + warp;
    if (gene >= n_genes) return;
    const long long start = indptr[gene], end = indptr[gene + 1];
    if (start < 0 || start >= end || end > nnz) return;

    extern __shared__ double csc_bins[];
    double* sums = csc_bins + warp * csc_planes<MASK> * slots;
    double* counts = sums + ((MASK & AGGR_SUM) ? slots : 0);
    double* squares = counts + ((MASK & AGGR_COUNT) ? slots : 0);
    for (int i = lane; i < slots; i += 32) {
        if constexpr (MASK & AGGR_SUM) sums[i] = 0.;
        if constexpr (MASK & AGGR_COUNT) counts[i] = 0.;
        if constexpr (MASK & AGGR_SQSUM) squares[i] = 0.;
    }
    __syncwarp();

    const int shard = lane & ((1 << shift) - 1);
    for (long long base = start; base < end; base += 32) {
        const long long p = base + lane;
        const size_t cell = p < end ? static_cast<size_t>(index[p]) : n_cells;
        const int group = cell < n_cells && mask[cell] ? cats[cell] : -1;
        const double v = p < end ? static_cast<double>(data[p]) : 0.;
        const int key = group >= 0 && group < n_groups && v != 0.
                            ? (group << shift) + shard
                            : -1;
        if (shift == 5) {
            // Each lane owns its bins throughout the entire column.
            if (key >= 0)
                add_csc_totals<MASK>(sums, counts, squares, key, v, 1., v * v);
            continue;
        }
        const unsigned peers = __match_any_sync(full, key);
        if (key >= 0) {
            // Only the first peer writes. Gather the remaining values in
            // increasing lane order, even when the cells are unsorted.
            double s = v, sq = v * v;
            if constexpr (MASK & (AGGR_SUM | AGGR_SQSUM)) {
                for (unsigned m = peers & (peers - 1); m; m &= m - 1) {
                    const double x = __shfl_sync(peers, v, __ffs(m) - 1);
                    s += x;
                    sq += x * x;
                }
            }
            if (lane == __ffs(peers) - 1) {
                const double c = __popc(peers);
                if (slots)
                    add_csc_totals<MASK>(sums, counts, squares, key, s, c, sq);
                else
                    add_csc_totals<MASK>(out_sum, out_count, out_sqsum,
                                         group * n_genes + gene, s, c, sq);
            }
        }
        // A different lane may own this bin in the next chunk.
        __syncwarp();
    }

    for (int base = 0; base < slots; base += 32) {
        const int i = base + lane;
        double s = i < slots && (MASK & AGGR_SUM) ? sums[i] : 0.;
        double c = i < slots && (MASK & AGGR_COUNT) ? counts[i] : 0.;
        double sq = i < slots && (MASK & AGGR_SQSUM) ? squares[i] : 0.;
        for (int step = (1 << shift) / 2; step; step /= 2) {
            s += __shfl_down_sync(full, s, step);
            c += __shfl_down_sync(full, c, step);
            sq += __shfl_down_sync(full, sq, step);
        }
        if (i < slots && shard == 0)
            add_csc_totals<MASK>(out_sum, out_count, out_sqsum,
                                 (i >> shift) * n_genes + gene, s, c, sq);
    }
}

// sparse -> sparse copy (CSR by cells) row/col/value from one to another by
// cats/mask
template <typename T, typename IdxT, typename OutIdxT>
__global__ void csr_to_coo_kernel(
    const IdxT* __restrict__ indptr, const IdxT* __restrict__ index,
    const T* __restrict__ data, OutIdxT* __restrict__ row,
    OutIdxT* __restrict__ col, double* __restrict__ ndata,
    const int* __restrict__ cats, const bool* __restrict__ mask, int n_cells) {
    int cell = blockIdx.x;
    if (cell >= n_cells || !mask[cell]) return;
    IdxT start = indptr[cell];
    IdxT end = indptr[cell + 1];
    int group = cats[cell];
    for (IdxT p = start + threadIdx.x; p < end; p += blockDim.x) {
        ndata[p] = static_cast<double>(data[p]);
        row[p] = static_cast<OutIdxT>(group);
        col[p] = static_cast<OutIdxT>(index[p]);
    }
}

// variance adjust per group (CSR-like segment)
template <typename IdxT>
__global__ void sparse_var_kernel(const IdxT* __restrict__ indptr,
                                  const IdxT* __restrict__ index,
                                  double* __restrict__ data,
                                  const double* __restrict__ mean_data,
                                  double* __restrict__ n_cells, int dof,
                                  int n_groups) {
    int group = blockIdx.x;
    if (group >= n_groups) return;
    IdxT start = indptr[group];
    IdxT end = indptr[group + 1];
    double doffer =
        n_cells[group] / (n_cells[group] - static_cast<double>(dof));
    for (IdxT p = start + threadIdx.x; p < end; p += blockDim.x) {
        double var = data[p];
        double mean_sq = mean_data[p] * mean_data[p];
        var = var - mean_sq;
        data[p] = var * doffer;
    }
}

// dense C-order aggregator
template <typename T, int MASK>
__global__ void dense_aggr_kernel_C(const T* __restrict__ data,
                                    double* __restrict__ out_sum,
                                    double* __restrict__ out_count,
                                    double* __restrict__ out_sqsum,
                                    const int* __restrict__ cats,
                                    const bool* __restrict__ mask,
                                    size_t n_cells, size_t n_genes) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t N = n_cells * n_genes;
    while (i < N) {
        size_t cell = i / n_genes;
        size_t gene = i % n_genes;
        if (mask[cell]) {
            size_t group = static_cast<size_t>(cats[cell]);
            double v = static_cast<double>(data[cell * n_genes + gene]);
            if (v != 0.0) {
                size_t idx = group * n_genes + gene;
                if constexpr (MASK & AGGR_SUM) atomicAdd(&out_sum[idx], v);
                if constexpr (MASK & AGGR_COUNT)
                    atomicAdd(&out_count[idx], 1.0);
                if constexpr (MASK & AGGR_SQSUM)
                    atomicAdd(&out_sqsum[idx], v * v);
            }
        }
        i += stride;
    }
}

// dense F-order aggregator
template <typename T, int MASK>
__global__ void dense_aggr_kernel_F(const T* __restrict__ data,
                                    double* __restrict__ out_sum,
                                    double* __restrict__ out_count,
                                    double* __restrict__ out_sqsum,
                                    const int* __restrict__ cats,
                                    const bool* __restrict__ mask,
                                    size_t n_cells, size_t n_genes) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t N = n_cells * n_genes;
    while (i < N) {
        size_t cell = i % n_cells;
        size_t gene = i / n_cells;
        if (mask[cell]) {
            size_t group = static_cast<size_t>(cats[cell]);
            double v = static_cast<double>(data[gene * n_cells + cell]);
            if (v != 0.0) {
                size_t idx = group * n_genes + gene;
                if constexpr (MASK & AGGR_SUM) atomicAdd(&out_sum[idx], v);
                if constexpr (MASK & AGGR_COUNT)
                    atomicAdd(&out_count[idx], 1.0);
                if constexpr (MASK & AGGR_SQSUM)
                    atomicAdd(&out_sqsum[idx], v * v);
            }
        }
        i += stride;
    }
}

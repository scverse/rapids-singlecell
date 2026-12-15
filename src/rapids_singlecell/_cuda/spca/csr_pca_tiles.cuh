#pragma once

#include <cub/thread/thread_search.cuh>

// Each warp sums disjoint sorted CSR rows. Its private histogram is updated in
// row order, then the warp histograms are combined in a fixed order.
constexpr int PCA_COL_BLOCK = 512;

template <typename T, typename I>
__global__ void pca_column_sums(const I* indptr, const I* columns,
                                const T* data, double* partial, int genes,
                                size_t nrows) {
    constexpr int warps = 4;
    __shared__ double sums[warps][PCA_COL_BLOCK];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int col_base = blockIdx.y * PCA_COL_BLOCK;
    for (int i = lane; i < PCA_COL_BLOCK; i += 32) sums[warp][i] = 0;
    __syncwarp();
    const size_t rows_per_block = (nrows + gridDim.x - 1) / gridDim.x;
    const size_t start_row = size_t(blockIdx.x) * rows_per_block;
    for (size_t r = start_row + warp;
         r < nrows && r < start_row + rows_per_block; r += warps) {
        I first = indptr[r], last = indptr[r + 1];
        if (lane == 0 && col_base)
            first +=
                cub::LowerBound(columns + first, last - first, I(col_base));
        first = __shfl_sync(0xffffffff, first, 0);
        for (size_t i = size_t(first) + lane; i < size_t(last); i += 32) {
            I col = columns[i] - col_base;
            if (col >= PCA_COL_BLOCK) break;
            if (col >= 0) sums[warp][col] += double(data[i]);
        }
        __syncwarp();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < PCA_COL_BLOCK && col_base + i < genes;
         i += blockDim.x) {
        double sum = 0;
#pragma unroll
        for (int w = 0; w < warps; ++w) sum += sums[w][i];
        partial[size_t(blockIdx.x) * genes + col_base + i] = sum;
    }
}

template <typename T, typename I>
__global__ void pca_center_csr(const I* indptr, const I* columns, const T* data,
                               const double* mean, T* out, int genes) {
    const int row = blockIdx.x;
    T* dst = out + size_t(row) * genes;
    for (int j = threadIdx.x; j < genes; j += blockDim.x) dst[j] = T(-mean[j]);
    __syncthreads();
    for (size_t i = size_t(indptr[row]) + threadIdx.x;
         i < size_t(indptr[row + 1]); i += blockDim.x) {
        auto j = columns[i];
        dst[j] = T(double(data[i]) - mean[j]);
    }
}

// A warp projects one row onto a group of PCs. Lanes assigned to the same
// PC visit disjoint entries and combine them in a fixed order.
template <typename T, typename I>
__global__ void pca_project_csr(const I* indptr, const I* columns,
                                const T* data, const T* weights,
                                const T* offset, T* scores, size_t nrows,
                                int pcs) {
    size_t row = size_t(blockIdx.x) * blockDim.z + threadIdx.z;
    if (row >= nrows) return;
    unsigned pc = blockIdx.y * blockDim.x + threadIdx.x;
    T sum = 0;
    if (pc < pcs) {
        size_t end = indptr[row + 1];
        for (size_t i = size_t(indptr[row]) + threadIdx.y; i < end;
             i += blockDim.y) {
            sum = fma(data[i], weights[size_t(columns[i]) * pcs + pc], sum);
        }
    }
    for (int stride = 16; stride >= int(blockDim.x); stride /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, stride);
    if (threadIdx.y == 0 && pc < pcs) scores[row * pcs + pc] = sum - offset[pc];
}

template <typename T, typename I, typename Device>
void register_pca_tiles(nb::module_& m) {
    using namespace nb::literals;
    using Index = gpu_array_c<const I, Device>;
    using Values = gpu_array_c<const T, Device>;
    using Output = gpu_array_c<T, Device>;
    auto valid = [](const Index& ptr, const Index& columns,
                    const Values& data) {
        return ptr.ndim() == 1 && ptr.size() > 0 && columns.ndim() == 1 &&
               data.ndim() == 1 && columns.size() == data.size();
    };
    m.def(
        "pca_project_csr",
        [valid](Index indptr, Index columns, Values data, Values weights,
                Values offset, Output scores, std::uintptr_t stream) {
            nb_require(
                valid(indptr, columns, data) && scores.ndim() == 2 &&
                    weights.ndim() == 2 && offset.ndim() == 1 &&
                    indptr.size() == scores.shape(0) + 1 &&
                    weights.shape(1) == scores.shape(1) &&
                    offset.size() == scores.shape(1),
                "pca_project_csr: incompatible input and score dimensions");
            size_t rows = scores.shape(0);
            int pcs = scores.shape(1);
            if (!rows || !pcs) return;
            int width = pcs == 1 ? 1 : pcs <= 8 ? 4 : pcs <= 32 ? 8 : 16;
            dim3 block(width, 32 / width, 8);
            dim3 grid((rows + 7) / 8, (pcs + width - 1) / width);
            pca_project_csr<<<grid, block, 0, (cudaStream_t)stream>>>(
                indptr.data(), columns.data(), data.data(), weights.data(),
                offset.data(), scores.data(), rows, pcs);
            CUDA_CHECK_LAST_ERROR(pca_project_csr);
        },
        "indptr"_a.noconvert(), "columns"_a.noconvert(), "data"_a.noconvert(),
        "weights"_a.noconvert(), "offset"_a.noconvert(), "scores"_a.noconvert(),
        "stream"_a);
    m.def(
        "pca_column_sums",
        [valid](Index indptr, Index columns, Values data,
                gpu_array_c<double, Device> partial, std::uintptr_t stream) {
            nb_require(valid(indptr, columns, data) && partial.ndim() == 2,
                       "pca_column_sums: invalid CSR arrays or workspace");
            if (!partial.size()) return;
            size_t n = indptr.size() - 1;
            int genes = partial.shape(1);
            dim3 grid(partial.shape(0),
                      (genes + PCA_COL_BLOCK - 1) / PCA_COL_BLOCK);
            pca_column_sums<<<grid, 128, 0, (cudaStream_t)stream>>>(
                indptr.data(), columns.data(), data.data(), partial.data(),
                genes, n);
            CUDA_CHECK_LAST_ERROR(pca_column_sums);
        },
        "indptr"_a.noconvert(), "columns"_a.noconvert(), "data"_a.noconvert(),
        "partial"_a.noconvert(), "stream"_a);
    m.def(
        "pca_center_csr",
        [valid](Index indptr, Index columns, Values data,
                gpu_array_c<const double, Device> mean, Output out,
                std::uintptr_t stream) {
            nb_require(
                valid(indptr, columns, data) && mean.ndim() == 1 &&
                    out.ndim() == 2 && indptr.size() == out.shape(0) + 1 &&
                    mean.size() == out.shape(1),
                "pca_center_csr: incompatible input and tile dimensions");
            if (!out.size()) return;
            pca_center_csr<<<out.shape(0), 128, 0, (cudaStream_t)stream>>>(
                indptr.data(), columns.data(), data.data(), mean.data(),
                out.data(), out.shape(1));
            CUDA_CHECK_LAST_ERROR(pca_center_csr);
        },
        "indptr"_a.noconvert(), "columns"_a.noconvert(), "data"_a.noconvert(),
        "mean"_a.noconvert(), "out"_a.noconvert(), "stream"_a);
}

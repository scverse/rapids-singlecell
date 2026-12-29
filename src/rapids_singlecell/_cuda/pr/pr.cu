#include <cuda_runtime.h>
#include "../nb_types.h"

#include "kernels_pr.cuh"
#include "kernels_pr_hvg.cuh"

using namespace nb::literals;

template <typename T, typename IdxT>
static inline void launch_sparse_norm_res_csc(
    const IdxT* indptr, const IdxT* index, const T* data, const T* sums_cells,
    const T* sums_genes, T* residuals, T inv_sum_total, T clip, T inv_theta,
    int n_cells, int n_genes, long long nnz, cudaStream_t stream) {
    if (n_cells <= 0 || n_genes <= 0) return;

    dim3 block(pr_detail::NORM_BLOCK_SIZE);
    dim3 fill_grid(strided_grid(n_genes, block.x), strided_grid_y(n_cells, 1));
    fill_zero_norm_res_kernel<T><<<fill_grid, block, 0, stream>>>(
        sums_cells, sums_genes, residuals, inv_sum_total, clip, inv_theta,
        n_cells, n_genes);
    CUDA_CHECK_LAST_ERROR(fill_zero_norm_res_kernel);

    if (nnz > 0) {
        unsigned int sgrid = strided_grid(nnz, pr_detail::TILE_NNZ);
        sparse_norm_res_csc_scatter_kernel<T, IdxT>
            <<<sgrid, block, 0, stream>>>(indptr, index, data, sums_cells,
                                          sums_genes, residuals, inv_sum_total,
                                          clip, inv_theta, n_cells, n_genes);
        CUDA_CHECK_LAST_ERROR(sparse_norm_res_csc_scatter_kernel);
    }
}

template <typename T, typename IdxT>
static inline void launch_sparse_norm_res_csr(
    const IdxT* indptr, const IdxT* index, const T* data, const T* sums_cells,
    const T* sums_genes, T* residuals, T inv_sum_total, T clip, T inv_theta,
    int n_cells, int n_genes, cudaStream_t stream) {
    if (n_cells <= 0 || n_genes <= 0) return;
    dim3 block(pr_detail::NORM_BLOCK_SIZE);
    dim3 grid(strided_grid(n_cells, 1));
    sparse_norm_res_csr_kernel<T, IdxT><<<grid, block, 0, stream>>>(
        indptr, index, data, sums_cells, sums_genes, residuals, inv_sum_total,
        clip, inv_theta, n_cells, n_genes);
    CUDA_CHECK_LAST_ERROR(sparse_norm_res_csr_kernel);
}

template <typename T>
static inline void launch_dense_norm_res(const T* X, T* residuals,
                                         const T* sums_cells,
                                         const T* sums_genes, T inv_sum_total,
                                         T clip, T inv_theta, int n_cells,
                                         int n_genes, cudaStream_t stream) {
    if (n_cells <= 0 || n_genes <= 0) return;
    dim3 block(pr_detail::NORM_BLOCK_SIZE);
    dim3 grid(strided_grid(n_genes, block.x), strided_grid_y(n_cells, 1));
    dense_norm_res_kernel<T><<<grid, block, 0, stream>>>(
        X, residuals, sums_cells, sums_genes, inv_sum_total, clip, inv_theta,
        n_cells, n_genes);
    CUDA_CHECK_LAST_ERROR(dense_norm_res_kernel);
}

template <typename T, typename IdxT>
static inline void launch_sparse_sum_csc(const IdxT* indptr, const IdxT* index,
                                         const T* data, T* sums_genes,
                                         T* sums_cells, int n_genes,
                                         cudaStream_t stream) {
    if (n_genes <= 0) return;
    dim3 block(pr_hvg_detail::SUM_BLOCK_SIZE);
    dim3 grid(static_cast<unsigned int>(n_genes));
    sparse_sum_csc_kernel<T, IdxT><<<grid, block, 0, stream>>>(
        indptr, index, data, sums_genes, sums_cells, n_genes);
    CUDA_CHECK_LAST_ERROR(sparse_sum_csc_kernel);
}

template <typename T, typename IdxT>
static inline void launch_csc_hvg_res(const IdxT* indptr, const IdxT* index,
                                      const T* data, const T* sums_genes,
                                      const T* sums_cells, T* residuals,
                                      T inv_sum_total, T clip, T inv_theta,
                                      int n_genes, int n_cells,
                                      cudaStream_t stream) {
    if (n_genes <= 0) return;
    dim3 block(pr_hvg_detail::HVG_BLOCK_SIZE);
    dim3 grid(static_cast<unsigned int>(n_genes));
    csc_hvg_res_kernel<T, IdxT><<<grid, block, 0, stream>>>(
        indptr, index, data, sums_genes, sums_cells, residuals, inv_sum_total,
        clip, inv_theta, n_genes, n_cells);
    CUDA_CHECK_LAST_ERROR(csc_hvg_res_kernel);
}

template <typename T>
static inline void launch_dense_hvg_res(const T* data, const T* sums_genes,
                                        const T* sums_cells, T* residuals,
                                        T inv_sum_total, T clip, T inv_theta,
                                        int n_genes, int n_cells,
                                        cudaStream_t stream) {
    if (n_genes <= 0) return;
    dim3 block(pr_hvg_detail::HVG_BLOCK_SIZE);
    dim3 grid(static_cast<unsigned int>(n_genes));
    dense_hvg_res_kernel<T><<<grid, block, 0, stream>>>(
        data, sums_genes, sums_cells, residuals, inv_sum_total, clip, inv_theta,
        n_genes, n_cells);
    CUDA_CHECK_LAST_ERROR(dense_hvg_res_kernel);
}

template <typename T, typename IdxT, typename Device>
void def_sparse_norm_res_csc(nb::module_& m) {
    m.def(
        "sparse_norm_res_csc",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data,
           gpu_array_c<const T, Device> sums_cells,
           gpu_array_c<const T, Device> sums_genes,
           gpu_array_c<T, Device> residuals, T inv_sum_total, T clip,
           T inv_theta, int n_cells, int n_genes, std::uintptr_t stream) {
            const long long nnz = static_cast<long long>(data.shape(0));
            launch_sparse_norm_res_csc<T, IdxT>(
                indptr.data(), index.data(), data.data(), sums_cells.data(),
                sums_genes.data(), residuals.data(), inv_sum_total, clip,
                inv_theta, n_cells, n_genes, nnz, (cudaStream_t)stream);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(), "sums_cells"_a,
        "sums_genes"_a, "residuals"_a, "inv_sum_total"_a, "clip"_a,
        "inv_theta"_a, "n_cells"_a, "n_genes"_a, "stream"_a = 0);
}

template <typename T, typename IdxT, typename Device>
void def_sparse_norm_res_csr(nb::module_& m) {
    m.def(
        "sparse_norm_res_csr",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data,
           gpu_array_c<const T, Device> sums_cells,
           gpu_array_c<const T, Device> sums_genes,
           gpu_array_c<T, Device> residuals, T inv_sum_total, T clip,
           T inv_theta, int n_cells, int n_genes, std::uintptr_t stream) {
            launch_sparse_norm_res_csr<T, IdxT>(
                indptr.data(), index.data(), data.data(), sums_cells.data(),
                sums_genes.data(), residuals.data(), inv_sum_total, clip,
                inv_theta, n_cells, n_genes, (cudaStream_t)stream);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(), "sums_cells"_a,
        "sums_genes"_a, "residuals"_a, "inv_sum_total"_a, "clip"_a,
        "inv_theta"_a, "n_cells"_a, "n_genes"_a, "stream"_a = 0);
}

template <typename T, typename Device>
void def_dense_norm_res(nb::module_& m) {
    m.def(
        "dense_norm_res",
        [](gpu_array_c<const T, Device> X, gpu_array_c<T, Device> residuals,
           gpu_array_c<const T, Device> sums_cells,
           gpu_array_c<const T, Device> sums_genes, T inv_sum_total, T clip,
           T inv_theta, int n_cells, int n_genes, std::uintptr_t stream) {
            launch_dense_norm_res<T>(X.data(), residuals.data(),
                                     sums_cells.data(), sums_genes.data(),
                                     inv_sum_total, clip, inv_theta, n_cells,
                                     n_genes, (cudaStream_t)stream);
        },
        "X"_a, nb::kw_only(), "residuals"_a, "sums_cells"_a, "sums_genes"_a,
        "inv_sum_total"_a, "clip"_a, "inv_theta"_a, "n_cells"_a, "n_genes"_a,
        "stream"_a = 0);
}

template <typename T, typename IdxT, typename Device>
void def_sparse_sum_csc(nb::module_& m) {
    m.def(
        "sparse_sum_csc",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data, gpu_array_c<T, Device> sums_genes,
           gpu_array_c<T, Device> sums_cells, int n_genes,
           std::uintptr_t stream) {
            launch_sparse_sum_csc<T, IdxT>(
                indptr.data(), index.data(), data.data(), sums_genes.data(),
                sums_cells.data(), n_genes, (cudaStream_t)stream);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(), "sums_genes"_a,
        "sums_cells"_a, "n_genes"_a, "stream"_a = 0);
}

template <typename T, typename IdxT, typename Device>
void def_csc_hvg_res(nb::module_& m) {
    m.def(
        "csc_hvg_res",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data,
           gpu_array_c<const T, Device> sums_genes,
           gpu_array_c<const T, Device> sums_cells,
           gpu_array_c<T, Device> residuals, T inv_sum_total, T clip,
           T inv_theta, int n_genes, int n_cells, std::uintptr_t stream) {
            launch_csc_hvg_res<T, IdxT>(
                indptr.data(), index.data(), data.data(), sums_genes.data(),
                sums_cells.data(), residuals.data(), inv_sum_total, clip,
                inv_theta, n_genes, n_cells, (cudaStream_t)stream);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(), "sums_genes"_a,
        "sums_cells"_a, "residuals"_a, "inv_sum_total"_a, "clip"_a,
        "inv_theta"_a, "n_genes"_a, "n_cells"_a, "stream"_a = 0);
}

template <typename T, typename Device>
void def_dense_hvg_res(nb::module_& m) {
    m.def(
        "dense_hvg_res",
        [](gpu_array_contig<const T, Device, nb::f_contig> data,
           gpu_array_c<const T, Device> sums_genes,
           gpu_array_c<const T, Device> sums_cells,
           gpu_array_c<T, Device> residuals, T inv_sum_total, T clip,
           T inv_theta, int n_genes, int n_cells, std::uintptr_t stream) {
            launch_dense_hvg_res<T>(data.data(), sums_genes.data(),
                                    sums_cells.data(), residuals.data(),
                                    inv_sum_total, clip, inv_theta, n_genes,
                                    n_cells, (cudaStream_t)stream);
        },
        "data"_a, nb::kw_only(), "sums_genes"_a, "sums_cells"_a, "residuals"_a,
        "inv_sum_total"_a, "clip"_a, "inv_theta"_a, "n_genes"_a, "n_cells"_a,
        "stream"_a = 0);
}

template <typename Device>
void register_bindings(nb::module_& m) {
    def_sparse_norm_res_csc<float, int, Device>(m);
    def_sparse_norm_res_csc<double, int, Device>(m);
    def_sparse_norm_res_csc<float, long long, Device>(m);
    def_sparse_norm_res_csc<double, long long, Device>(m);

    def_sparse_norm_res_csr<float, int, Device>(m);
    def_sparse_norm_res_csr<double, int, Device>(m);
    def_sparse_norm_res_csr<float, long long, Device>(m);
    def_sparse_norm_res_csr<double, long long, Device>(m);

    def_dense_norm_res<float, Device>(m);
    def_dense_norm_res<double, Device>(m);

    def_sparse_sum_csc<float, int, Device>(m);
    def_sparse_sum_csc<double, int, Device>(m);
    def_sparse_sum_csc<float, long long, Device>(m);
    def_sparse_sum_csc<double, long long, Device>(m);

    def_csc_hvg_res<float, int, Device>(m);
    def_csc_hvg_res<double, int, Device>(m);
    def_csc_hvg_res<float, long long, Device>(m);
    def_csc_hvg_res<double, long long, Device>(m);

    def_dense_hvg_res<float, Device>(m);
    def_dense_hvg_res<double, Device>(m);
}

NB_MODULE(_pr_cuda, m) {
    REGISTER_GPU_BINDINGS(register_bindings, m);
}

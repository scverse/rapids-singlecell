#include <cuda_runtime.h>
#include <nanobind/stl/optional.h>

#include <optional>

#include "../nb_types.h"
#include "../rmm_scratch.h"

#include "../qc/kernels_qc.cuh"
#include "kernels_qcd.cuh"

using namespace nb::literals;

constexpr int DENSE_BLOCK_DIM = 16;

template <typename T>
static inline void launch_qc_dense_cells(const T* data, T* sums_cells,
                                         int* cell_ex, int n_cells, int n_genes,
                                         bool positive_only,
                                         cudaStream_t stream) {
    dim3 block(DENSE_BLOCK_DIM, DENSE_BLOCK_DIM);
    dim3 grid((n_cells + DENSE_BLOCK_DIM - 1) / DENSE_BLOCK_DIM,
              (n_genes + DENSE_BLOCK_DIM - 1) / DENSE_BLOCK_DIM);
    qc_dense_cells_kernel<T><<<grid, block, 0, stream>>>(
        data, sums_cells, cell_ex, n_cells, n_genes, positive_only);
    CUDA_CHECK_LAST_ERROR(qc_dense_cells_kernel);
}

template <typename T>
static inline void launch_qc_dense_genes(const T* data, T* sums_genes,
                                         int* gene_ex, int n_cells, int n_genes,
                                         bool positive_only,
                                         cudaStream_t stream) {
    dim3 block(DENSE_BLOCK_DIM, DENSE_BLOCK_DIM);
    dim3 grid((n_cells + DENSE_BLOCK_DIM - 1) / DENSE_BLOCK_DIM,
              (n_genes + DENSE_BLOCK_DIM - 1) / DENSE_BLOCK_DIM);
    qc_dense_genes_kernel<T><<<grid, block, 0, stream>>>(
        data, sums_genes, gene_ex, n_cells, n_genes, positive_only);
    CUDA_CHECK_LAST_ERROR(qc_dense_genes_kernel);
}

template <typename T, typename IdxT, typename Device>
void def_sparse_qc_csr_cells(nb::module_& m) {
    m.def(
        "sparse_qc_csr_cells",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data, gpu_array_c<T, Device> sums_cells,
           gpu_array_c<int, Device> cell_ex, int n_cells, bool positive_only,
           std::uintptr_t stream) {
            require_csr_arrays("sparse_qc_csr_cells", indptr, index, data);
            nb_require(qc_length(sums_cells, cell_ex) == n_cells &&
                           indptr.shape(0) == (size_t)n_cells + 1,
                       "sparse_qc_csr_cells: inconsistent n_cells");
            require_separate(sums_cells, cell_ex, indptr, index, data);
            require_separate(cell_ex, indptr, index, data);
            row_reduce<T, IdxT>(indptr.data(), index.data(), data.data(),
                                nullptr, sums_cells.data(), cell_ex.data(),
                                n_cells, data.size(), (cudaStream_t)stream,
                                positive_only);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(),
        "sums_cells"_a.noconvert(), "cell_ex"_a.noconvert(), "n_cells"_a,
        "positive_only"_a = false, "stream"_a = 0);
}

template <typename T, typename IdxT, typename Device>
void def_sparse_qc_csr_genes(nb::module_& m) {
    m.def(
        "sparse_qc_csr_genes",
        [](gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data, gpu_array_c<T, Device> sums_genes,
           gpu_array_c<int, Device> gene_ex, long long nnz, bool positive_only,
           std::optional<gpu_array_c<const IdxT, Device>> indptr,
           std::uintptr_t stream) {
            const int rows =
                minor_rows(indptr, index, data, nnz, sums_genes, gene_ex);
            nb_require(index.size() == data.size(),
                       "sparse_qc_csr_genes: invalid index or data length");
            const int minor = qc_length(sums_genes, gene_ex);
            QcOp<T> op{data.data(), sums_genes.data(), gene_ex.data(),
                       positive_only};
            minor_reduce<IdxT>(indptr ? indptr->data() : nullptr, index.data(),
                               op, rows, minor, nnz, (cudaStream_t)stream);
        },
        "index"_a.noconvert(), "data"_a.noconvert(), nb::kw_only(),
        "sums_genes"_a.noconvert(), "gene_ex"_a.noconvert(), "nnz"_a,
        "positive_only"_a = false, "indptr"_a.noconvert() = nb::none(),
        "stream"_a = 0);
}

template <typename T, typename Device>
void def_sparse_qc_dense_cells(nb::module_& m) {
    m.def(
        "sparse_qc_dense_cells",
        [](gpu_array_c<const T, Device> data, gpu_array_c<T, Device> sums_cells,
           gpu_array_c<int, Device> cell_ex, int n_cells, int n_genes,
           bool positive_only, std::uintptr_t stream) {
            launch_qc_dense_cells<T>(data.data(), sums_cells.data(),
                                     cell_ex.data(), n_cells, n_genes,
                                     positive_only, (cudaStream_t)stream);
        },
        "data"_a, nb::kw_only(), "sums_cells"_a, "cell_ex"_a, "n_cells"_a,
        "n_genes"_a, "positive_only"_a = false, "stream"_a = 0);
}

template <typename T, typename Device>
void def_sparse_qc_dense_genes(nb::module_& m) {
    m.def(
        "sparse_qc_dense_genes",
        [](gpu_array_c<const T, Device> data, gpu_array_c<T, Device> sums_genes,
           gpu_array_c<int, Device> gene_ex, int n_cells, int n_genes,
           bool positive_only, std::uintptr_t stream) {
            launch_qc_dense_genes<T>(data.data(), sums_genes.data(),
                                     gene_ex.data(), n_cells, n_genes,
                                     positive_only, (cudaStream_t)stream);
        },
        "data"_a, nb::kw_only(), "sums_genes"_a, "gene_ex"_a, "n_cells"_a,
        "n_genes"_a, "positive_only"_a = false, "stream"_a = 0);
}

template <typename Device>
void register_bindings(nb::module_& m) {
    def_sparse_qc_csr_cells<float, int, Device>(m);
    def_sparse_qc_csr_cells<float, long long, Device>(m);
    def_sparse_qc_csr_cells<double, int, Device>(m);
    def_sparse_qc_csr_cells<double, long long, Device>(m);

    def_sparse_qc_csr_genes<float, int, Device>(m);
    def_sparse_qc_csr_genes<float, long long, Device>(m);
    def_sparse_qc_csr_genes<double, int, Device>(m);
    def_sparse_qc_csr_genes<double, long long, Device>(m);

    def_sparse_qc_dense_cells<float, Device>(m);
    def_sparse_qc_dense_cells<double, Device>(m);

    def_sparse_qc_dense_genes<float, Device>(m);
    def_sparse_qc_dense_genes<double, Device>(m);
}

NB_MODULE(_qc_dask_cuda, m) {
    REGISTER_GPU_BINDINGS(register_bindings, m);
    register_scratch_allocator(m);
}

#include <cuda_runtime.h>
#include "../nb_types.h"
#include "../rmm_scratch.h"

#include "kernels_qc.cuh"

using namespace nb::literals;

constexpr int DENSE_BLOCK_DIM = 16;

// CSR and CSC swap the two axes of the same pair of reductions.
template <typename T, typename IdxT, typename Device>
static inline void launch_qc_sparse(
    const gpu_array_c<const IdxT, Device>& indptr,
    const gpu_array_c<const IdxT, Device>& index,
    const gpu_array_c<const T, Device>& data,
    const gpu_array_c<T, Device>& sums_major,
    const gpu_array_c<int, Device>& ex_major,
    const gpu_array_c<T, Device>& sums_minor,
    const gpu_array_c<int, Device>& ex_minor, int major, bool assume_unsorted,
    cudaStream_t stream) {
    require_csr_arrays("sparse_qc", indptr, index, data);
    nb_require(qc_length(sums_major, ex_major) == major &&
                   indptr.shape(0) == (size_t)major + 1,
               "sparse_qc: inconsistent compressed dimension");
    const int minor = qc_length(sums_minor, ex_minor);
    row_reduce<T, IdxT>(indptr.data(), index.data(), data.data(), nullptr,
                        sums_major.data(), ex_major.data(), major, data.size(),
                        stream);
    QcOp<T> op{data.data(), sums_minor.data(), ex_minor.data(), false};
    minor_reduce<IdxT>(indptr.data(), index.data(), op, major, minor,
                       data.shape(0), assume_unsorted, stream);
}

template <typename T>
static inline void launch_qc_dense(const T* data, T* sums_cells, T* sums_genes,
                                   int* cell_ex, int* gene_ex, int n_cells,
                                   int n_genes, cudaStream_t stream) {
    dim3 block(DENSE_BLOCK_DIM, DENSE_BLOCK_DIM);
    dim3 grid((n_cells + DENSE_BLOCK_DIM - 1) / DENSE_BLOCK_DIM,
              (n_genes + DENSE_BLOCK_DIM - 1) / DENSE_BLOCK_DIM);
    qc_dense_kernel<T><<<grid, block, 0, stream>>>(
        data, sums_cells, sums_genes, cell_ex, gene_ex, n_cells, n_genes);
    CUDA_CHECK_LAST_ERROR(qc_dense_kernel);
}

template <typename T>
static inline void launch_qc_dense_sub(const T* data, T* sums_cells,
                                       const bool* mask, int n_cells,
                                       int n_genes, cudaStream_t stream) {
    dim3 block(DENSE_BLOCK_DIM, DENSE_BLOCK_DIM);
    dim3 grid((n_cells + DENSE_BLOCK_DIM - 1) / DENSE_BLOCK_DIM,
              (n_genes + DENSE_BLOCK_DIM - 1) / DENSE_BLOCK_DIM);
    qc_dense_sub_kernel<T>
        <<<grid, block, 0, stream>>>(data, sums_cells, mask, n_cells, n_genes);
    CUDA_CHECK_LAST_ERROR(qc_dense_sub_kernel);
}

template <typename T, typename IdxT, typename Device>
void def_sparse_qc_csc(nb::module_& m) {
    m.def(
        "sparse_qc_csc",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data, gpu_array_c<T, Device> sums_cells,
           gpu_array_c<T, Device> sums_genes, gpu_array_c<int, Device> cell_ex,
           gpu_array_c<int, Device> gene_ex, int n_genes, bool assume_unsorted,
           std::uintptr_t stream) {
            launch_qc_sparse<T, IdxT, Device>(
                indptr, index, data, sums_genes, gene_ex, sums_cells, cell_ex,
                n_genes, assume_unsorted, (cudaStream_t)stream);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(),
        "sums_cells"_a.noconvert(), "sums_genes"_a.noconvert(),
        "cell_ex"_a.noconvert(), "gene_ex"_a.noconvert(), "n_genes"_a,
        "assume_unsorted"_a = false, "stream"_a = 0);
}

template <typename T, typename IdxT, typename Device>
void def_sparse_qc_csr(nb::module_& m) {
    m.def(
        "sparse_qc_csr",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data, gpu_array_c<T, Device> sums_cells,
           gpu_array_c<T, Device> sums_genes, gpu_array_c<int, Device> cell_ex,
           gpu_array_c<int, Device> gene_ex, int n_cells, bool assume_unsorted,
           std::uintptr_t stream) {
            launch_qc_sparse<T, IdxT, Device>(
                indptr, index, data, sums_cells, cell_ex, sums_genes, gene_ex,
                n_cells, assume_unsorted, (cudaStream_t)stream);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(),
        "sums_cells"_a.noconvert(), "sums_genes"_a.noconvert(),
        "cell_ex"_a.noconvert(), "gene_ex"_a.noconvert(), "n_cells"_a,
        "assume_unsorted"_a = false, "stream"_a = 0);
}

// Single-axis reductions for CSR genes or CSC cells.
template <typename T, typename IdxT, typename Device>
void def_sparse_qc_genes(nb::module_& m) {
    m.def(
        "sparse_qc_genes",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data, gpu_array_c<T, Device> sums_genes,
           gpu_array_c<int, Device> gene_ex, bool assume_unsorted,
           bool positive_only, std::uintptr_t stream) {
            require_csr_arrays("sparse_qc_genes", indptr, index, data);
            const int minor = qc_length(sums_genes, gene_ex);
            QcOp<T> op{data.data(), sums_genes.data(), gene_ex.data(),
                       positive_only};
            minor_reduce<IdxT>(indptr.data(), index.data(), op,
                               (int)(indptr.shape(0) - 1), minor, data.shape(0),
                               assume_unsorted, (cudaStream_t)stream);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(),
        "sums_genes"_a.noconvert(), "gene_ex"_a.noconvert(),
        "assume_unsorted"_a = false, "positive_only"_a = false, "stream"_a = 0);
}

template <typename T, typename Device>
void def_sparse_qc_dense(nb::module_& m) {
    m.def(
        "sparse_qc_dense",
        [](gpu_array_c<const T, Device> data, gpu_array_c<T, Device> sums_cells,
           gpu_array_c<T, Device> sums_genes, gpu_array_c<int, Device> cell_ex,
           gpu_array_c<int, Device> gene_ex, int n_cells, int n_genes,
           std::uintptr_t stream) {
            launch_qc_dense<T>(data.data(), sums_cells.data(),
                               sums_genes.data(), cell_ex.data(),
                               gene_ex.data(), n_cells, n_genes,
                               (cudaStream_t)stream);
        },
        "data"_a, nb::kw_only(), "sums_cells"_a, "sums_genes"_a, "cell_ex"_a,
        "gene_ex"_a, "n_cells"_a, "n_genes"_a, "stream"_a = 0);
}

// Masked genes (rows of the CSC) summed per cell (minor axis).
template <typename T, typename IdxT, typename Device>
void def_sparse_qc_csc_sub(nb::module_& m) {
    m.def(
        "sparse_qc_csc_sub",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data, gpu_array_c<T, Device> sums_cells,
           gpu_array_c<const bool, Device> mask, int n_genes,
           bool assume_unsorted, std::uintptr_t stream) {
            require_csr_arrays("sparse_qc_csc_sub", indptr, index, data);
            nb_require(
                n_genes >= 0 && indptr.shape(0) == (size_t)n_genes + 1 &&
                    mask.ndim() == 1 && mask.shape(0) == (size_t)n_genes &&
                    sums_cells.ndim() == 1 && sums_cells.shape(0) <= INT_MAX,
                "sparse_qc_csc_sub: invalid sums or gene mask length");
            MinorSumOp<T> op{data.data(), sums_cells.data(), mask.data()};
            minor_reduce<IdxT>(indptr.data(), index.data(), op, n_genes,
                               (int)sums_cells.shape(0),
                               (long long)data.shape(0), assume_unsorted,
                               (cudaStream_t)stream);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(),
        "sums_cells"_a.noconvert(), "mask"_a, "n_genes"_a,
        "assume_unsorted"_a = false, "stream"_a = 0);
}

// Masked genes summed per cell (major axis of the CSR); no atomics.
template <typename T, typename IdxT, typename Device>
void def_sparse_qc_csr_sub(nb::module_& m) {
    m.def(
        "sparse_qc_csr_sub",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data, gpu_array_c<T, Device> sums_cells,
           gpu_array_c<const bool, Device> mask, int n_cells,
           std::uintptr_t stream) {
            require_csr_arrays("sparse_qc_csr_sub", indptr, index, data);
            nb_require(n_cells >= 0 && indptr.shape(0) == (size_t)n_cells + 1 &&
                           sums_cells.ndim() == 1 &&
                           sums_cells.shape(0) == (size_t)n_cells &&
                           mask.ndim() == 1 && mask.shape(0) <= INT_MAX &&
                           (data.shape(0) == 0 || mask.shape(0) > 0),
                       "sparse_qc_csr_sub: invalid sums or gene mask length");
            row_reduce<T, IdxT>(indptr.data(), index.data(), data.data(),
                                mask.data(), sums_cells.data(), nullptr,
                                n_cells, data.size(), (cudaStream_t)stream,
                                false, (int)mask.shape(0));
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(),
        "sums_cells"_a.noconvert(), "mask"_a, "n_cells"_a, "stream"_a = 0);
}

template <typename T, typename Device>
void def_sparse_qc_dense_sub(nb::module_& m) {
    m.def(
        "sparse_qc_dense_sub",
        [](gpu_array_c<const T, Device> data, gpu_array_c<T, Device> sums_cells,
           gpu_array_c<const bool, Device> mask, int n_cells, int n_genes,
           std::uintptr_t stream) {
            launch_qc_dense_sub<T>(data.data(), sums_cells.data(), mask.data(),
                                   n_cells, n_genes, (cudaStream_t)stream);
        },
        "data"_a, nb::kw_only(), "sums_cells"_a, "mask"_a, "n_cells"_a,
        "n_genes"_a, "stream"_a = 0);
}

template <typename Device>
void register_bindings(nb::module_& m) {
    def_sparse_qc_csc<float, int, Device>(m);
    def_sparse_qc_csc<float, long long, Device>(m);
    def_sparse_qc_csc<double, int, Device>(m);
    def_sparse_qc_csc<double, long long, Device>(m);

    def_sparse_qc_csr<float, int, Device>(m);
    def_sparse_qc_csr<float, long long, Device>(m);
    def_sparse_qc_csr<double, int, Device>(m);
    def_sparse_qc_csr<double, long long, Device>(m);

    def_sparse_qc_genes<float, int, Device>(m);
    def_sparse_qc_genes<float, long long, Device>(m);
    def_sparse_qc_genes<double, int, Device>(m);
    def_sparse_qc_genes<double, long long, Device>(m);

    def_sparse_qc_csc_sub<float, int, Device>(m);
    def_sparse_qc_csc_sub<float, long long, Device>(m);
    def_sparse_qc_csc_sub<double, int, Device>(m);
    def_sparse_qc_csc_sub<double, long long, Device>(m);

    def_sparse_qc_csr_sub<float, int, Device>(m);
    def_sparse_qc_csr_sub<float, long long, Device>(m);
    def_sparse_qc_csr_sub<double, int, Device>(m);
    def_sparse_qc_csr_sub<double, long long, Device>(m);

    def_sparse_qc_dense<float, Device>(m);
    def_sparse_qc_dense<double, Device>(m);
    def_sparse_qc_dense_sub<float, Device>(m);
    def_sparse_qc_dense_sub<double, Device>(m);
}

NB_MODULE(_qc_cuda, m) {
    REGISTER_GPU_BINDINGS(register_bindings, m);
    register_scratch_allocator(m);
}

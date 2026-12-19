#include <cuda_runtime.h>
#include "../nb_types.h"
#include "../rmm_scratch.h"
#include "../sparse_array.h"

#include "kernels_qc.cuh"

using namespace nb::literals;

constexpr int DENSE_BLOCK_DIM = 16;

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

// The last blocks handle compressed rows in the same launch. Each warp
// uses the standard row reduction, so its summation order is unchanged.
template <typename T, typename IdxT>
__global__ void __launch_bounds__(1024)
    tiny_qc_kernel(const IdxT* ptr, const IdxT* idx, QcOp<T> op, T* sums,
                   int* counts, int rows, int cols, int nnz, int tiles) {
    if (blockIdx.x < tiles) {
        tiny_minor<false, TINY_FLAT_COLS>(ptr, idx, op, rows, cols, nnz, {});
        return;
    }
    const int row = (blockIdx.x - tiles) * 32 + threadIdx.x / 32;
    if (row >= rows) return;
    const IdxT start = ptr[row], end = ptr[row + 1];
    if (start >= 0 && start <= end && end <= nnz)
        reduce_row<32>(idx, op.data, nullptr, sums, counts, row, start, end,
                       false, 0);
}

// In CSC, genes are the compressed axis and cells are the minor axis.
template <typename T, typename IdxT, typename Device, bool CSC>
void def_sparse_qc(nb::module_& m) {
    m.def(
        CSC ? "sparse_qc_csc" : "sparse_qc_csr",
        [owner = cupy_fields()](SparseArray<const IdxT, Device> indptr,
                                SparseArray<const IdxT, Device> index,
                                SparseArray<const T, Device> data,
                                SparseArray<T, Device> sums_cells,
                                SparseArray<T, Device> sums_genes,
                                SparseArray<int, Device> cell_ex,
                                SparseArray<int, Device> gene_ex, int major,
                                std::uintptr_t stream) {
            const auto& sums_major = CSC ? sums_genes : sums_cells;
            const auto& ex_major = CSC ? gene_ex : cell_ex;
            const auto& sums_minor = CSC ? sums_cells : sums_genes;
            const auto& ex_minor = CSC ? cell_ex : gene_ex;
            require_csr_arrays("sparse_qc", indptr, index, data);
            nb_require(
                minor_length("sparse_qc", sums_major, ex_major) == major &&
                    indptr.size() == (size_t)major + 1,
                "sparse_qc: inconsistent compressed dimension");
            const int minor = minor_length("sparse_qc", sums_minor, ex_minor);
            require_separate<4>(sums_minor, ex_minor, sums_major, ex_major,
                                indptr, index, data);
            auto s = sparse_stream(owner, stream);
            QcOp<T> op{data.data(), sums_minor.data(), ex_minor.data(), false};
            if (major && major <= 4096 && tiny_flat(minor, data.size())) {
                const int tiles = (minor + TINY_FLAT_COLS - 1) / TINY_FLAT_COLS;
                tiny_qc_kernel<<<tiles + (major + 31) / 32, 1024, 0, s>>>(
                    indptr.data(), index.data(), op, sums_major.data(),
                    ex_major.data(), major, minor, int(data.size()), tiles);
                CUDA_CHECK_LAST_ERROR(tiny_qc_kernel);
                return;
            }
            row_reduce<T, IdxT>(indptr.data(), index.data(), data.data(),
                                nullptr, sums_major.data(), ex_major.data(),
                                major, data.size(), s);
            minor_reduce<IdxT>(indptr.data(), index.data(), op, major, minor,
                               data.size(), s);
        },
        "indptr"_a.noconvert(), "index"_a.noconvert(), "data"_a.noconvert(),
        nb::kw_only(), "sums_cells"_a.noconvert(), "sums_genes"_a.noconvert(),
        "cell_ex"_a.noconvert(), "gene_ex"_a.noconvert(),
        CSC ? "n_genes"_a : "n_cells"_a, "stream"_a = 0);

    // The mask always selects genes. Cells are the minor axis only for CSC.
    auto input = [](nb::arg arg) {
        if constexpr (CSC)
            return arg.noconvert();
        else
            return arg;
    };
    constexpr auto name = CSC ? "sparse_qc_csc_sub" : "sparse_qc_csr_sub";
    m.def(
        name,
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data, gpu_array_c<T, Device> sums_cells,
           gpu_array_c<const bool, Device> mask, int major,
           std::uintptr_t stream) {
            require_csr_arrays(name, indptr, index, data);
            const size_t cells = sums_cells.size(), genes = mask.size();
            nb_require(major >= 0 && indptr.size() == size_t(major) + 1 &&
                           sums_cells.ndim() == 1 && cells <= INT_MAX &&
                           mask.ndim() == 1 && genes <= INT_MAX &&
                           (CSC ? genes : cells) == size_t(major) &&
                           (CSC || !data.size() || genes),
                       "sparse_qc_sub: invalid sums or gene mask length");
            require_separate(sums_cells, indptr, index, data, mask);
            auto s = reinterpret_cast<cudaStream_t>(stream);
            if constexpr (CSC) {
                MinorSumOp<T> op{data.data(), sums_cells.data()};
                minor_reduce<IdxT>(indptr.data(), index.data(), op, major,
                                   int(cells), data.size(), s,
                                   {nullptr, mask.data(), 1});
            } else {
                row_reduce<T, IdxT>(indptr.data(), index.data(), data.data(),
                                    mask.data(), sums_cells.data(), nullptr,
                                    major, data.size(), s, false, int(genes));
            }
        },
        input("indptr"_a), input("index"_a), input("data"_a), nb::kw_only(),
        "sums_cells"_a.noconvert(), input("mask"_a),
        CSC ? "n_genes"_a : "n_cells"_a, "stream"_a = 0);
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
    def_sparse_qc<float, int, Device, false>(m);
    def_sparse_qc<float, long long, Device, false>(m);
    def_sparse_qc<double, int, Device, false>(m);
    def_sparse_qc<double, long long, Device, false>(m);

    def_sparse_qc<float, int, Device, true>(m);
    def_sparse_qc<float, long long, Device, true>(m);
    def_sparse_qc<double, int, Device, true>(m);
    def_sparse_qc<double, long long, Device, true>(m);

    def_sparse_qc_dense<float, Device>(m);
    def_sparse_qc_dense<double, Device>(m);
    def_sparse_qc_dense_sub<float, Device>(m);
    def_sparse_qc_dense_sub<double, Device>(m);
}

NB_MODULE(_qc_cuda, m) {
    REGISTER_GPU_BINDINGS(register_bindings, m);
    register_scratch_allocator(m);
}

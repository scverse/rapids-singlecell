#include <cuda_runtime.h>
#include "../nb_types.h"

#include "kernels_regress_out.cuh"

using namespace nb::literals;

template <typename T, typename Device>
void def_apply_cat_means(nb::module_& m) {
    m.def(
        "apply_cat_means",
        [](gpu_array_c<T, Device> X, gpu_array_c<const T, Device> means,
           gpu_array_c<const int, Device> codes, bool fill_neg,
           std::uintptr_t stream) {
            nb_require(X.ndim() == 2, "X must be 2D");
            nb_require(means.ndim() == 2, "means must be 2D");
            nb_require(codes.ndim() == 1, "codes must be 1D");
            const long long n_obs = static_cast<long long>(X.shape(0));
            const long long n_genes = static_cast<long long>(X.shape(1));
            const long long n_cats = static_cast<long long>(means.shape(0));
            nb_require(static_cast<long long>(means.shape(1)) == n_genes,
                       "means.shape[1] must match X.shape[1]");
            nb_require(static_cast<long long>(codes.shape(0)) == n_obs,
                       "codes length must match X.shape[0]");
            if (n_obs <= 0 || n_genes <= 0 || n_cats <= 0) return;

            constexpr int BLOCK = 256;
            dim3 grid(strided_grid(n_genes, BLOCK), strided_grid_y(n_obs, 1),
                      1);
            if (fill_neg) {
                cat_means_kernel<T, true>
                    <<<grid, BLOCK, 0, (cudaStream_t)stream>>>(
                        X.data(), means.data(), codes.data(), n_obs, n_genes,
                        n_cats);
            } else {
                cat_means_kernel<T, false>
                    <<<grid, BLOCK, 0, (cudaStream_t)stream>>>(
                        X.data(), means.data(), codes.data(), n_obs, n_genes,
                        n_cats);
            }
            CUDA_CHECK_LAST_ERROR(cat_means_kernel);
        },
        "X"_a, "means"_a, "codes"_a, nb::kw_only(), "fill_neg"_a = false,
        "stream"_a = 0);
}

template <typename T, typename IdxT, typename Device>
void def_csc_qtx(nb::module_& m) {
    m.def(
        "csc_qtx",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> indices,
           gpu_array_c<const T, Device> data, gpu_array_c<const T, Device> Q,
           gpu_array_c<double, Device> out, std::uintptr_t stream) {
            nb_require(indptr.ndim() == 1, "indptr must be 1D");
            nb_require(indices.ndim() == 1, "indices must be 1D");
            nb_require(data.ndim() == 1, "data must be 1D");
            nb_require(Q.ndim() == 2, "Q must be 2D");
            nb_require(out.ndim() == 2, "out must be 2D");
            const long long n_obs = static_cast<long long>(Q.shape(0));
            const int r = static_cast<int>(Q.shape(1));
            const long long n_genes = static_cast<long long>(out.shape(1));
            nb_require(static_cast<long long>(out.shape(0)) == r,
                       "out.shape[0] must match Q.shape[1]");
            nb_require(static_cast<long long>(indptr.shape(0)) == n_genes + 1,
                       "indptr length must match n_genes + 1");
            if (n_obs <= 0 || n_genes <= 0 || r <= 0 || data.shape(0) == 0)
                return;

            unsigned int grid = strided_grid(n_genes, 1);
            csc_qtx_kernel<T, IdxT><<<grid, 256, 0, (cudaStream_t)stream>>>(
                indptr.data(), indices.data(), data.data(), Q.data(),
                out.data(), r, n_obs, n_genes);
            CUDA_CHECK_LAST_ERROR(csc_qtx_kernel);
        },
        "indptr"_a, "indices"_a, "data"_a, "Q"_a, nb::kw_only(), "out"_a,
        "stream"_a = 0);
}

template <typename T, typename IdxT, bool IS_CSC, bool CANONICAL>
static inline void launch_sparse_add_to_dense(const IdxT* indptr,
                                              const IdxT* index, const T* data,
                                              T* out, long long major,
                                              long long minor, long long nnz,
                                              cudaStream_t stream) {
    if (nnz <= 0 || major <= 0 || minor <= 0) return;

    using namespace regress_out_detail;
    unsigned int grid = strided_grid(nnz, S2D_TILE_NNZ);
    sparse_add_to_dense_kernel<T, IdxT, IS_CSC, CANONICAL>
        <<<grid, S2D_BLOCK_THREADS, 0, stream>>>(indptr, index, data, out,
                                                 major, minor);
    CUDA_CHECK_LAST_ERROR(sparse_add_to_dense_kernel);
}

template <typename T, typename IdxT, typename Device>
void def_sparse_add_to_dense(nb::module_& m) {
    m.def(
        "sparse_add_to_dense",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data, gpu_array_c<T, Device> out,
           bool is_csc, bool canonical, std::uintptr_t stream) {
            nb_require(indptr.ndim() == 1, "indptr must be 1D");
            nb_require(index.ndim() == 1, "index must be 1D");
            nb_require(data.ndim() == 1, "data must be 1D");
            nb_require(out.ndim() == 2, "out must be 2D");
            const long long n_obs = static_cast<long long>(out.shape(0));
            const long long n_genes = static_cast<long long>(out.shape(1));
            const long long major = is_csc ? n_genes : n_obs;
            const long long minor = is_csc ? n_obs : n_genes;
            nb_require(static_cast<long long>(indptr.shape(0)) == major + 1,
                       "indptr length must match major + 1");
            const long long nnz = static_cast<long long>(data.shape(0));
            auto s = (cudaStream_t)stream;

            if (is_csc) {
                if (canonical) {
                    launch_sparse_add_to_dense<T, IdxT, true, true>(
                        indptr.data(), index.data(), data.data(), out.data(),
                        major, minor, nnz, s);
                } else {
                    launch_sparse_add_to_dense<T, IdxT, true, false>(
                        indptr.data(), index.data(), data.data(), out.data(),
                        major, minor, nnz, s);
                }
            } else {
                if (canonical) {
                    launch_sparse_add_to_dense<T, IdxT, false, true>(
                        indptr.data(), index.data(), data.data(), out.data(),
                        major, minor, nnz, s);
                } else {
                    launch_sparse_add_to_dense<T, IdxT, false, false>(
                        indptr.data(), index.data(), data.data(), out.data(),
                        major, minor, nnz, s);
                }
            }
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(), "out"_a, "is_csc"_a,
        "canonical"_a = false, "stream"_a = 0);
}

template <typename Device>
void register_bindings(nb::module_& m) {
    def_apply_cat_means<float, Device>(m);
    def_apply_cat_means<double, Device>(m);

    def_csc_qtx<float, int, Device>(m);
    def_csc_qtx<float, long long, Device>(m);
    def_csc_qtx<double, int, Device>(m);
    def_csc_qtx<double, long long, Device>(m);

    def_sparse_add_to_dense<float, int, Device>(m);
    def_sparse_add_to_dense<float, long long, Device>(m);
    def_sparse_add_to_dense<double, int, Device>(m);
    def_sparse_add_to_dense<double, long long, Device>(m);
}

NB_MODULE(_regress_out_cuda, m) {
    REGISTER_GPU_BINDINGS(register_bindings, m);
}

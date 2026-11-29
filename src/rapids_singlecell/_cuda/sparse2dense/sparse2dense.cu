#include <cuda_runtime.h>
#include "../nb_types.h"

#include "kernels_s2d.cuh"

using namespace nb::literals;

template <typename T, typename IdxT>
static inline void launch_sparse2dense(const IdxT* indptr, const IdxT* index,
                                       const T* data, T* out, long long major,
                                       long long minor, long long stride_major,
                                       long long stride_minor,
                                       long long max_nnz, cudaStream_t stream) {
    if (max_nnz == 0 || major == 0) return;  // nothing to scatter

    constexpr int BLOCK_DIM = 32;
    dim3 block(BLOCK_DIM, BLOCK_DIM);
    unsigned grid_x = (unsigned)((major + BLOCK_DIM - 1) / BLOCK_DIM);
    // Cap grid Y via shared helper (y-axis has lower limit than x);
    // the kernel grid-strides internally to cover any remaining work.
    unsigned grid_y = strided_grid_y(max_nnz, BLOCK_DIM);
    dim3 grid(grid_x, grid_y);
    sparse2dense_kernel<T, IdxT><<<grid, block, 0, stream>>>(
        indptr, index, data, out, major, minor, stride_major, stride_minor);
    CUDA_CHECK_LAST_ERROR(sparse2dense_kernel);
}

template <typename T, typename IdxT, typename Device>
void def_sparse2dense(nb::module_& m) {
    m.def(
        "sparse2dense",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data,
           nb::ndarray<T, Device, nb::ndim<2>> out, long long max_nnz,
           std::uintptr_t stream) {
            launch_sparse2dense<T, IdxT>(
                indptr.data(), index.data(), data.data(), out.data(),
                out.shape(0), out.shape(1), out.stride(0), out.stride(1),
                max_nnz, (cudaStream_t)stream);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(), "out"_a, "max_nnz"_a,
        "stream"_a = 0);
}

template <typename Device>
void register_bindings(nb::module_& m) {
    def_sparse2dense<float, int, Device>(m);
    def_sparse2dense<double, int, Device>(m);
    def_sparse2dense<float, long long, Device>(m);
    def_sparse2dense<double, long long, Device>(m);
}

NB_MODULE(_sparse2dense_cuda, m) {
    REGISTER_GPU_BINDINGS(register_bindings, m);
}

#include <cuda_runtime.h>
#include <nanobind/stl/optional.h>

#include <limits>
#include <optional>

#include "../nb_types.h"

#include "kernels_scale.cuh"

using namespace nb::literals;

template <typename T, typename IdxT>
static inline void launch_csc_scale_diff(const IdxT* indptr, T* data,
                                         const T* std, T clipper, int ncols,
                                         cudaStream_t stream) {
    if (ncols <= 0) return;
    dim3 block(scale_detail::BLOCK_SIZE_CSC);
    dim3 grid(static_cast<unsigned int>(ncols));
    csc_scale_diff_kernel<T, IdxT>
        <<<grid, block, 0, stream>>>(indptr, data, std, clipper, ncols);
    CUDA_CHECK_LAST_ERROR(csc_scale_diff_kernel);
}

template <typename T, typename IdxT>
static inline void launch_csr_scale_diff(const IdxT* indptr,
                                         const IdxT* indices, T* data,
                                         const T* std, const int* mask,
                                         T clipper, int nrows,
                                         cudaStream_t stream) {
    if (nrows <= 0) return;
    dim3 block(scale_detail::BLOCK_SIZE_CSR);
    dim3 grid(static_cast<unsigned int>(nrows));
    if (mask != nullptr) {
        csr_scale_diff_kernel<T, IdxT, true><<<grid, block, 0, stream>>>(
            indptr, indices, data, std, mask, clipper, nrows);
    } else {
        csr_scale_diff_kernel<T, IdxT, false><<<grid, block, 0, stream>>>(
            indptr, indices, data, std, nullptr, clipper, nrows);
    }
    CUDA_CHECK_LAST_ERROR(csr_scale_diff_kernel);
}

template <typename T, bool CENTER>
static inline void launch_dense_scale(T* data, const T* mean, const T* std,
                                      const int* mask, T clipper,
                                      long long nrows, long long ncols,
                                      cudaStream_t stream) {
    if (nrows <= 0 || ncols <= 0) return;

    constexpr int W = scale_detail::VecType<T>::width;
    const bool aligned =
        (ncols % W == 0) &&
        (reinterpret_cast<std::uintptr_t>(data) % 16 == 0) &&
        (reinterpret_cast<std::uintptr_t>(std) % 16 == 0) &&
        (!CENTER || reinterpret_cast<std::uintptr_t>(mean) % 16 == 0);

    dim3 block(scale_detail::BLOCK_SIZE_DENSE);
    if (aligned) {
        const long long nvecs = ncols / W;
        dim3 grid(strided_grid(nvecs, block.x), strided_grid_y(nrows, 1));
        if (mask != nullptr) {
            dense_scale_vec_kernel<T, CENTER, true><<<grid, block, 0, stream>>>(
                data, mean, std, mask, clipper, nrows, nvecs);
        } else {
            dense_scale_vec_kernel<T, CENTER, false>
                <<<grid, block, 0, stream>>>(data, mean, std, nullptr, clipper,
                                             nrows, nvecs);
        }
        CUDA_CHECK_LAST_ERROR(dense_scale_vec_kernel);
    } else {
        dim3 grid(strided_grid(ncols, block.x), strided_grid_y(nrows, 1));
        if (mask != nullptr) {
            dense_scale_scalar_kernel<T, CENTER, true>
                <<<grid, block, 0, stream>>>(data, mean, std, mask, clipper,
                                             nrows, ncols);
        } else {
            dense_scale_scalar_kernel<T, CENTER, false>
                <<<grid, block, 0, stream>>>(data, mean, std, nullptr, clipper,
                                             nrows, ncols);
        }
        CUDA_CHECK_LAST_ERROR(dense_scale_scalar_kernel);
    }
}

template <typename T, typename IdxT, bool IS_CSR>
static inline void launch_sparse_scale_center_dense(
    const IdxT* indptr, const IdxT* indices, const T* data, const T* mean,
    const T* std, T* out, T clipper, long long nrows, long long ncols,
    long long nnz, cudaStream_t stream) {
    if (nrows <= 0 || ncols <= 0) return;

    constexpr int W = scale_detail::VecType<T>::width;
    const bool aligned = (ncols % W == 0) &&
                         (reinterpret_cast<std::uintptr_t>(out) % 16 == 0) &&
                         (reinterpret_cast<std::uintptr_t>(mean) % 16 == 0) &&
                         (reinterpret_cast<std::uintptr_t>(std) % 16 == 0);

    dim3 block(scale_detail::BLOCK_SIZE_DENSE);
    if (aligned) {
        const long long nvecs = ncols / W;
        dim3 grid(strided_grid(nvecs, block.x), strided_grid_y(nrows, 1));
        fill_scaled_zeros_vec_kernel<T>
            <<<grid, block, 0, stream>>>(out, mean, std, clipper, nrows, nvecs);
        CUDA_CHECK_LAST_ERROR(fill_scaled_zeros_vec_kernel);
    } else {
        dim3 grid(strided_grid(ncols, block.x), strided_grid_y(nrows, 1));
        fill_scaled_zeros_scalar_kernel<T>
            <<<grid, block, 0, stream>>>(out, mean, std, clipper, nrows, ncols);
        CUDA_CHECK_LAST_ERROR(fill_scaled_zeros_scalar_kernel);
    }

    if (nnz > 0) {
        unsigned int sgrid = strided_grid(nnz, scale_detail::TILE_NNZ);
        sparse_scale_center_scatter_kernel<T, IdxT, IS_CSR>
            <<<sgrid, block, 0, stream>>>(indptr, indices, data, mean, std, out,
                                          clipper, nrows, ncols);
        CUDA_CHECK_LAST_ERROR(sparse_scale_center_scatter_kernel);
    }
}

template <typename T, typename IdxT, typename Device>
void def_csc_scale_diff(nb::module_& m) {
    m.def(
        "csc_scale_diff",
        [](gpu_array_c<const IdxT, Device> indptr, gpu_array_c<T, Device> data,
           gpu_array_c<const T, Device> std, T clipper, int ncols,
           std::uintptr_t stream) {
            launch_csc_scale_diff<T, IdxT>(indptr.data(), data.data(),
                                           std.data(), clipper, ncols,
                                           (cudaStream_t)stream);
        },
        "indptr"_a, "data"_a, "std"_a, nb::kw_only(),
        "clipper"_a = std::numeric_limits<T>::infinity(), "ncols"_a,
        "stream"_a = 0);
}

template <typename T, typename IdxT, typename Device>
void def_csr_scale_diff(nb::module_& m) {
    m.def(
        "csr_scale_diff",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> indices, gpu_array_c<T, Device> data,
           gpu_array_c<const T, Device> std,
           std::optional<gpu_array_c<const int, Device>> mask, T clipper,
           int nrows, std::uintptr_t stream) {
            const int* mask_ptr = mask ? mask->data() : nullptr;
            launch_csr_scale_diff<T, IdxT>(
                indptr.data(), indices.data(), data.data(), std.data(),
                mask_ptr, clipper, nrows, (cudaStream_t)stream);
        },
        "indptr"_a, "indices"_a, "data"_a, "std"_a, "mask"_a, nb::kw_only(),
        "clipper"_a, "nrows"_a, "stream"_a = 0);
}

template <typename T, typename Device>
void def_dense_scale_center_diff(nb::module_& m) {
    m.def(
        "dense_scale_center_diff",
        [](gpu_array_c<T, Device> data, gpu_array_c<const T, Device> mean,
           gpu_array_c<const T, Device> std,
           std::optional<gpu_array_c<const int, Device>> mask, T clipper,
           long long nrows, long long ncols, std::uintptr_t stream) {
            const int* mask_ptr = mask ? mask->data() : nullptr;
            launch_dense_scale<T, true>(data.data(), mean.data(), std.data(),
                                        mask_ptr, clipper, nrows, ncols,
                                        (cudaStream_t)stream);
        },
        "data"_a, "mean"_a, "std"_a, "mask"_a, nb::kw_only(), "clipper"_a,
        "nrows"_a, "ncols"_a, "stream"_a = 0);
}

template <typename T, typename Device>
void def_dense_scale_diff(nb::module_& m) {
    m.def(
        "dense_scale_diff",
        [](gpu_array_c<T, Device> data, gpu_array_c<const T, Device> std,
           std::optional<gpu_array_c<const int, Device>> mask, T clipper,
           long long nrows, long long ncols, std::uintptr_t stream) {
            const int* mask_ptr = mask ? mask->data() : nullptr;
            launch_dense_scale<T, false>(data.data(), nullptr, std.data(),
                                         mask_ptr, clipper, nrows, ncols,
                                         (cudaStream_t)stream);
        },
        "data"_a, "std"_a, "mask"_a, nb::kw_only(), "clipper"_a, "nrows"_a,
        "ncols"_a, "stream"_a = 0);
}

template <typename T, typename IdxT, typename Device>
void def_sparse_scale_center_dense(nb::module_& m) {
    m.def(
        "sparse_scale_center_dense",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> indices,
           gpu_array_c<const T, Device> data, gpu_array_c<const T, Device> mean,
           gpu_array_c<const T, Device> std, gpu_array_c<T, Device> out,
           T clipper, long long nrows, long long ncols, bool is_csr,
           std::uintptr_t stream) {
            const long long nnz = static_cast<long long>(data.shape(0));
            if (is_csr) {
                launch_sparse_scale_center_dense<T, IdxT, true>(
                    indptr.data(), indices.data(), data.data(), mean.data(),
                    std.data(), out.data(), clipper, nrows, ncols, nnz,
                    (cudaStream_t)stream);
            } else {
                launch_sparse_scale_center_dense<T, IdxT, false>(
                    indptr.data(), indices.data(), data.data(), mean.data(),
                    std.data(), out.data(), clipper, nrows, ncols, nnz,
                    (cudaStream_t)stream);
            }
        },
        "indptr"_a, "indices"_a, "data"_a, "mean"_a, "std"_a, "out"_a,
        nb::kw_only(), "clipper"_a, "nrows"_a, "ncols"_a, "is_csr"_a,
        "stream"_a = 0);
}

template <typename Device>
void register_bindings(nb::module_& m) {
    def_csc_scale_diff<float, int, Device>(m);
    def_csc_scale_diff<double, int, Device>(m);
    def_csc_scale_diff<float, long long, Device>(m);
    def_csc_scale_diff<double, long long, Device>(m);

    def_csr_scale_diff<float, int, Device>(m);
    def_csr_scale_diff<double, int, Device>(m);
    def_csr_scale_diff<float, long long, Device>(m);
    def_csr_scale_diff<double, long long, Device>(m);

    def_dense_scale_center_diff<float, Device>(m);
    def_dense_scale_center_diff<double, Device>(m);

    def_dense_scale_diff<float, Device>(m);
    def_dense_scale_diff<double, Device>(m);

    def_sparse_scale_center_dense<float, int, Device>(m);
    def_sparse_scale_center_dense<double, int, Device>(m);
    def_sparse_scale_center_dense<float, long long, Device>(m);
    def_sparse_scale_center_dense<double, long long, Device>(m);
}

NB_MODULE(_scale_cuda, m) {
    REGISTER_GPU_BINDINGS(register_bindings, m);
}

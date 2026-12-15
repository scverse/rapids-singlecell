#include <cuda_runtime.h>
#include "../nb_types.h"
#include "../rmm_scratch.h"

#include "kernels_nanmean.cuh"

using namespace nb::literals;

constexpr int BLOCK_SIZE_MAJOR = 64;

template <typename T, typename IdxT>
static inline void launch_nan_mean_major(const IdxT* indptr, const IdxT* index,
                                         const T* data, double* means,
                                         int* nans, const bool* mask, int major,
                                         int minor, cudaStream_t stream) {
    dim3 block(BLOCK_SIZE_MAJOR);
    dim3 grid(major);
    nan_mean_major_kernel<T, IdxT><<<grid, block, 0, stream>>>(
        indptr, index, data, means, nans, mask, major, minor);
    CUDA_CHECK_LAST_ERROR(nan_mean_major_kernel);
}

// Minor-axis sums given just the index and data vectors.
template <typename T, typename IdxT, typename Device>
void def_nan_mean_minor(nb::module_& m) {
    m.def(
        "nan_mean_minor",
        [](gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data, gpu_array_c<double, Device> means,
           gpu_array_c<int, Device> nans, gpu_array_c<const bool, Device> mask,
           long long nnz, std::uintptr_t stream) {
            nb_require(
                means.ndim() == 1 && nans.ndim() == 1 &&
                    means.size() == nans.size() && mask.ndim() == 1 &&
                    mask.size() == means.size(),
                "nanmean: expected equal-length output and mask vectors");
            nb_require(index.ndim() == 1 && data.ndim() == 1 && nnz >= 0 &&
                           (size_t)nnz <= index.size() &&
                           (size_t)nnz <= data.size() &&
                           means.size() <= INT_MAX,
                       "nanmean: inconsistent input lengths");
            NanMeanOp<T> op{data.data(), means.data(), nans.data(),
                            mask.data()};
            minor_reduce_flat<IdxT>(index.data(), op, nnz, (cudaStream_t)stream,
                                    (int)means.size());
        },
        "index"_a, "data"_a, nb::kw_only(), "means"_a.noconvert(),
        "nans"_a.noconvert(), "mask"_a, "nnz"_a, "stream"_a = 0);
}

// Minor-axis reduction with CSR row metadata for the shared-memory path.
template <typename T, typename IdxT, typename Device>
void def_nan_mean_minor_tiled(nb::module_& m) {
    m.def(
        "nan_mean_minor_tiled",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data, gpu_array_c<double, Device> means,
           gpu_array_c<int, Device> nans, gpu_array_c<const bool, Device> mask,
           int major, int minor, long long nnz, bool assume_unsorted,
           std::uintptr_t stream) {
            require_csr_arrays("nanmean", indptr, index, data);
            nb_require(
                means.ndim() == 1 && nans.ndim() == 1 &&
                    means.size() == nans.size() && mask.ndim() == 1 &&
                    mask.size() == means.size(),
                "nanmean: expected equal-length output and mask vectors");
            nb_require(major >= 0 && minor >= 0 &&
                           indptr.size() == (size_t)major + 1 &&
                           means.size() == (size_t)minor && nnz >= 0 &&
                           (size_t)nnz == data.size(),
                       "nanmean: inconsistent major, minor or nnz");
            NanMeanOp<T> op{data.data(), means.data(), nans.data(),
                            mask.data()};
            minor_reduce<IdxT>(indptr.data(), index.data(), op, major, minor,
                               nnz, assume_unsorted, (cudaStream_t)stream);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(), "means"_a.noconvert(),
        "nans"_a.noconvert(), "mask"_a, "major"_a, "minor"_a, "nnz"_a,
        "assume_unsorted"_a = false, "stream"_a = 0);
}

template <typename T, typename IdxT, typename Device>
void def_nan_mean_major(nb::module_& m) {
    m.def(
        "nan_mean_major",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data, gpu_array_c<double, Device> means,
           gpu_array_c<int, Device> nans, gpu_array_c<const bool, Device> mask,
           int major, int minor, std::uintptr_t stream) {
            launch_nan_mean_major<T, IdxT>(
                indptr.data(), index.data(), data.data(), means.data(),
                nans.data(), mask.data(), major, minor, (cudaStream_t)stream);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(), "means"_a, "nans"_a,
        "mask"_a, "major"_a, "minor"_a, "stream"_a = 0);
}

template <typename Device>
void register_bindings(nb::module_& m) {
    def_nan_mean_minor<float, int, Device>(m);
    def_nan_mean_minor<double, int, Device>(m);
    def_nan_mean_minor<float, long long, Device>(m);
    def_nan_mean_minor<double, long long, Device>(m);

    def_nan_mean_minor_tiled<float, int, Device>(m);
    def_nan_mean_minor_tiled<double, int, Device>(m);
    def_nan_mean_minor_tiled<float, long long, Device>(m);
    def_nan_mean_minor_tiled<double, long long, Device>(m);

    def_nan_mean_major<float, int, Device>(m);
    def_nan_mean_major<double, int, Device>(m);
    def_nan_mean_major<float, long long, Device>(m);
    def_nan_mean_major<double, long long, Device>(m);
}

NB_MODULE(_nanmean_cuda, m) {
    REGISTER_GPU_BINDINGS(register_bindings, m);
    register_scratch_allocator(m);
}

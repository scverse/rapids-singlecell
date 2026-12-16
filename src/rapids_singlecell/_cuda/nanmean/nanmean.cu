#include <cuda_runtime.h>
#include <nanobind/stl/optional.h>

#include <optional>

#include "../nb_types.h"
#include "../sparse_array.h"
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

template <typename T, typename IdxT, typename Device>
void def_nan_mean_minor(nb::module_& m) {
    m.def(
        "nan_mean_minor",
        [owner = cupy_fields()](
            SparseArray<const IdxT, Device> index,
            SparseArray<const T, Device> data,
            SparseArray<double, Device> means, SparseArray<int, Device> nans,
            SparseArray<const bool, Device> mask, long long nnz,
            std::optional<SparseArray<const IdxT, Device>> indptr,
            std::uintptr_t stream) {
            const int rows =
                minor_rows(indptr, index, data, nnz, means, nans, mask);
            nb_require(
                means.ndim() == 1 && nans.ndim() == 1 &&
                    means.size() == nans.size() && mask.ndim() == 1 &&
                    mask.size() == means.size() && means.size() <= INT_MAX,
                "nanmean: expected equal-length output and mask vectors");
            if (owner && (stream == 0 || stream == uintptr_t(cudaStreamLegacy)))
                owner->wait_for_producer();
            NanMeanOp<T> op{data.data(), means.data(), nans.data(),
                            mask.data()};
            if (!minor_capturing((cudaStream_t)stream) &&
                try_fixed_nanmean(index.data(), op,
                                  static_cast<int>(means.size()), nnz,
                                  (cudaStream_t)stream))
                return;
            minor_reduce<IdxT>(indptr ? indptr->data() : nullptr, index.data(),
                               op, rows, static_cast<int>(means.size()), nnz,
                               (cudaStream_t)stream);
        },
        "index"_a.noconvert(), "data"_a.noconvert(), nb::kw_only(),
        "means"_a.noconvert(), "nans"_a.noconvert(), "mask"_a.noconvert(),
        "nnz"_a, "indptr"_a.noconvert() = nb::none(), "stream"_a = 0);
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
        "indptr"_a.noconvert(), "index"_a.noconvert(), "data"_a.noconvert(),
        nb::kw_only(), "means"_a, "nans"_a, "mask"_a, "major"_a, "minor"_a,
        "stream"_a = 0);
}

template <typename Device>
void register_bindings(nb::module_& m) {
    def_nan_mean_minor<float, int, Device>(m);
    def_nan_mean_minor<double, int, Device>(m);
    def_nan_mean_minor<float, long long, Device>(m);
    def_nan_mean_minor<double, long long, Device>(m);

    def_nan_mean_major<float, int, Device>(m);
    def_nan_mean_major<double, int, Device>(m);
    def_nan_mean_major<float, long long, Device>(m);
    def_nan_mean_major<double, long long, Device>(m);
}

NB_MODULE(_nanmean_cuda, m) {
    REGISTER_GPU_BINDINGS(register_bindings, m);
    register_scratch_allocator(m);
}

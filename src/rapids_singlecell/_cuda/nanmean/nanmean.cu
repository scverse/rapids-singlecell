#include <cuda_runtime.h>
#include <nanobind/stl/optional.h>

#include <optional>

#include "../nb_types.h"
#include "../sparse_array.h"
#include "../rmm_scratch.h"

#include "kernels_nanmean.cuh"

using namespace nb::literals;

constexpr int BLOCK_SIZE_MAJOR = 64;

template <typename T, typename IdxT, typename Device>
void def_nan_mean(nb::module_& m) {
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
            const int cols = minor_length("nanmean", means, nans, mask);
            auto s = sparse_stream(owner, stream);
            NanMeanOp<T> op{data.data(), means.data(), nans.data(),
                            mask.data()};
            if (!minor_capturing(s) &&
                try_fixed_nanmean(index.data(), op, cols, nnz, s))
                return;
            minor_reduce<IdxT>(indptr ? indptr->data() : nullptr, index.data(),
                               op, rows, cols, nnz, s);
        },
        "index"_a.noconvert(), "data"_a.noconvert(), nb::kw_only(),
        "means"_a.noconvert(), "nans"_a.noconvert(), "mask"_a.noconvert(),
        "nnz"_a, "indptr"_a.noconvert() = nb::none(), "stream"_a = 0);

    m.def(
        "nan_mean_major",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data, gpu_array_c<double, Device> means,
           gpu_array_c<int, Device> nans, gpu_array_c<const bool, Device> mask,
           int major, int minor, std::uintptr_t stream) {
            nan_mean_major_kernel<<<major, BLOCK_SIZE_MAJOR, 0,
                                    (cudaStream_t)stream>>>(
                indptr.data(), index.data(), data.data(), means.data(),
                nans.data(), mask.data(), major, minor);
            CUDA_CHECK_LAST_ERROR(nan_mean_major_kernel);
        },
        "indptr"_a.noconvert(), "index"_a.noconvert(), "data"_a.noconvert(),
        nb::kw_only(), "means"_a, "nans"_a, "mask"_a, "major"_a, "minor"_a,
        "stream"_a = 0);
}

template <typename Device>
void register_bindings(nb::module_& m) {
    def_nan_mean<float, int, Device>(m);
    def_nan_mean<double, int, Device>(m);
    def_nan_mean<float, long long, Device>(m);
    def_nan_mean<double, long long, Device>(m);
}

NB_MODULE(_nanmean_cuda, m) {
    REGISTER_GPU_BINDINGS(register_bindings, m);
    register_scratch_allocator(m);
}

#include <cuda_runtime.h>
#include <nanobind/stl/optional.h>
#include <vector>
#include "../nb_types.h"

#include "kernels_mv.cuh"

using namespace nb::literals;

constexpr int BLOCK_SIZE_MINOR = 256;

template <typename T, typename IdxT>
static inline void launch_mean_var_major(const IdxT* indptr,
                                         const IdxT* indices, const T* data,
                                         double* means, double* vars, int major,
                                         int minor, cudaStream_t stream,
                                         const double* center, double* counts) {
    dim3 block(BLOCK_SIZE_MAJOR);
    dim3 grid(major);
    mean_var_major_kernel<T, IdxT><<<grid, block, 0, stream>>>(
        indptr, indices, data, means, vars, major, minor, center, counts);
    CUDA_CHECK_LAST_ERROR(mean_var_major_kernel);
}

template <typename T, typename IdxT>
static inline void launch_mean_var_minor(const IdxT* indices, const T* data,
                                         double* means, double* vars,
                                         long long nnz, cudaStream_t stream,
                                         const double* center, double* counts) {
    int block = BLOCK_SIZE_MINOR;
    unsigned int grid = strided_grid(nnz, block);
    mean_var_minor_kernel<T, IdxT><<<grid, block, 0, stream>>>(
        indices, data, means, vars, nnz, center, counts);
    CUDA_CHECK_LAST_ERROR(mean_var_minor_kernel);
}

template <typename T, typename IdxT, typename Device>
void def_mean_var_major(nb::module_& m) {
    m.def(
        "mean_var_major",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> indices,
           gpu_array_c<const T, Device> data, gpu_array_c<double, Device> means,
           gpu_array_c<double, Device> vars, int major, int minor,
           std::uintptr_t stream,
           std::optional<gpu_array_c<const double, Device>> center,
           std::optional<gpu_array_c<double, Device>> counts) {
            launch_mean_var_major<T, IdxT>(
                indptr.data(), indices.data(), data.data(), means.data(),
                vars.data(), major, minor, (cudaStream_t)stream,
                center ? center->data() : nullptr,
                counts ? counts->data() : nullptr);
        },
        "indptr"_a, "indices"_a, "data"_a, "means"_a, "vars"_a, nb::kw_only(),
        "major"_a, "minor"_a, "stream"_a = 0, "center"_a = nb::none(),
        "counts"_a = nb::none());
}

template <typename T, typename IdxT, typename Device>
void def_mean_var_minor(nb::module_& m) {
    m.def(
        "mean_var_minor",
        [](gpu_array_c<const IdxT, Device> indices,
           gpu_array_c<const T, Device> data, gpu_array_c<double, Device> means,
           gpu_array_c<double, Device> vars, long long nnz,
           std::uintptr_t stream,
           std::optional<gpu_array_c<const double, Device>> center,
           std::optional<gpu_array_c<double, Device>> counts) {
            launch_mean_var_minor<T, IdxT>(
                indices.data(), data.data(), means.data(), vars.data(), nnz,
                (cudaStream_t)stream, center ? center->data() : nullptr,
                counts ? counts->data() : nullptr);
        },
        "indices"_a, "data"_a, "means"_a, "vars"_a, nb::kw_only(), "nnz"_a,
        "stream"_a = 0, "center"_a = nb::none(), "counts"_a = nb::none());
}

template <typename Index, typename Device>
void def_duplicate_indices(nb::module_& m) {
    m.def(
        "duplicate_indices",
        [](gpu_array<const Index, Device> indptr,
           gpu_array<const Index, Device> indices,
           gpu_array_c<unsigned int, Device> seen,
           gpu_array_c<int, Device> duplicate, std::uintptr_t stream) {
            duplicate_indices_kernel<<<seen.shape(0), 128, 0,
                                       (cudaStream_t)stream>>>(
                indptr.data(), indices.data(), seen.data(), duplicate.data(),
                indptr.shape(0) - 1, seen.shape(1), indptr.stride(0),
                indices.stride(0));
            CUDA_CHECK_LAST_ERROR(duplicate_indices_kernel);
        },
        "indptr"_a.noconvert(), "indices"_a.noconvert(), "seen"_a.noconvert(),
        "duplicate"_a.noconvert(), "stream"_a);
}

template <typename Index>
void def_duplicate_indices_host(nb::module_& m) {
    m.def(
        "duplicate_indices_host",
        [](host_array<const Index> indptr, host_array<const Index> indices,
           size_t words) {
            const auto ptr = indptr.view();
            const auto idx = indices.view();
            std::vector<unsigned int> seen(words);
            for (size_t row = 0; row + 1 < indptr.shape(0); row++) {
                for (Index p = ptr(row); p < ptr(row + 1); p++) {
                    const auto col = idx(p);
                    const unsigned int bit = 1u << (col & 31);
                    auto& word = seen[col >> 5];
                    if (word & bit) return true;
                    word |= bit;
                }
                for (Index p = ptr(row); p < ptr(row + 1); p++)
                    seen[idx(p) >> 5] = 0;
            }
            return false;
        },
        "indptr"_a.noconvert(), "indices"_a.noconvert(), "words"_a,
        nb::call_guard<nb::gil_scoped_release>());
}

template <typename Device>
void register_bindings(nb::module_& m) {
    def_duplicate_indices<int, Device>(m);
    def_duplicate_indices<long long, Device>(m);

    def_mean_var_major<float, int, Device>(m);
    def_mean_var_major<float, long long, Device>(m);
    def_mean_var_major<double, int, Device>(m);
    def_mean_var_major<double, long long, Device>(m);

    def_mean_var_minor<float, int, Device>(m);
    def_mean_var_minor<float, long long, Device>(m);
    def_mean_var_minor<double, int, Device>(m);
    def_mean_var_minor<double, long long, Device>(m);
}

NB_MODULE(_mean_var_cuda, m) {
    def_duplicate_indices_host<int>(m);
    def_duplicate_indices_host<long long>(m);
    REGISTER_GPU_BINDINGS(register_bindings, m);
}

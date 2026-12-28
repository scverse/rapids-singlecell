#include <cuda_runtime.h>
#include "../nb_types.h"

#include "kernels_s2d.cuh"

using namespace nb::literals;

template <typename T, typename IdxT, bool C_ORDER, bool CANONICAL>
static inline void launch_sparse2dense(const IdxT* indptr, const IdxT* index,
                                       const T* data, T* out, long long major,
                                       long long minor, long long nnz,
                                       cudaStream_t stream) {
    if (nnz <= 0 || major <= 0 || minor <= 0) return;

    using namespace sparse2dense_detail;
    unsigned int grid = strided_grid(nnz, TILE_NNZ);
    sparse2dense_kernel<T, IdxT, C_ORDER, CANONICAL>
        <<<grid, BLOCK_THREADS, 0, stream>>>(indptr, index, data, out, major,
                                             minor);
    CUDA_CHECK_LAST_ERROR(sparse2dense_kernel);
}

template <typename T, typename IdxT, bool C_ORDER>
static inline void dispatch_canonical(const IdxT* indptr, const IdxT* index,
                                      const T* data, T* out, long long major,
                                      long long minor, long long nnz,
                                      bool canonical, cudaStream_t stream) {
    if (canonical) {
        launch_sparse2dense<T, IdxT, C_ORDER, true>(indptr, index, data, out,
                                                    major, minor, nnz, stream);
    } else {
        launch_sparse2dense<T, IdxT, C_ORDER, false>(indptr, index, data, out,
                                                     major, minor, nnz, stream);
    }
}

template <typename T, typename IdxT>
static inline void dispatch_sparse2dense(const IdxT* indptr, const IdxT* index,
                                         const T* data, T* out, long long major,
                                         long long minor, bool c_switch,
                                         long long nnz, bool canonical,
                                         cudaStream_t stream) {
    if (c_switch) {
        dispatch_canonical<T, IdxT, true>(indptr, index, data, out, major,
                                          minor, nnz, canonical, stream);
    } else {
        dispatch_canonical<T, IdxT, false>(indptr, index, data, out, major,
                                           minor, nnz, canonical, stream);
    }
}

template <typename T, typename IdxT, typename OutContig, typename Device>
void def_sparse2dense(nb::module_& m) {
    m.def(
        "sparse2dense",
        [](gpu_array_contig<const IdxT, Device, nb::c_contig> indptr,
           gpu_array_contig<const IdxT, Device, nb::c_contig> index,
           gpu_array_contig<const T, Device, nb::c_contig> data,
           gpu_array_contig<T, Device, OutContig> out, long long major,
           long long minor, bool c_switch, long long max_nnz, bool canonical,
           std::uintptr_t stream) {
            if (max_nnz == 0) return;
            const long long nnz = static_cast<long long>(data.shape(0));
            dispatch_sparse2dense<T, IdxT>(
                indptr.data(), index.data(), data.data(), out.data(), major,
                minor, c_switch, nnz, canonical, (cudaStream_t)stream);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(), "out"_a, "major"_a,
        "minor"_a, "c_switch"_a, "max_nnz"_a = -1, "canonical"_a = false,
        "stream"_a = 0);
}

template <typename Device>
void register_bindings(nb::module_& m) {
    // F-order output must come before C-order for proper dispatch
    def_sparse2dense<float, int, nb::f_contig, Device>(m);
    def_sparse2dense<float, int, nb::c_contig, Device>(m);
    def_sparse2dense<double, int, nb::f_contig, Device>(m);
    def_sparse2dense<double, int, nb::c_contig, Device>(m);
    def_sparse2dense<float, long long, nb::f_contig, Device>(m);
    def_sparse2dense<float, long long, nb::c_contig, Device>(m);
    def_sparse2dense<double, long long, nb::f_contig, Device>(m);
    def_sparse2dense<double, long long, nb::c_contig, Device>(m);
}

NB_MODULE(_sparse2dense_cuda, m) {
    REGISTER_GPU_BINDINGS(register_bindings, m);
}

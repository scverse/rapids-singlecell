#pragma once

#include <climits>

#include "nb_types.h"
#include "ordered_minor.cuh"
#include "rmm_scratch.h"

// Check the compressed offsets, including when there are no entries. Monotone
// offsets with the prescribed endpoints are all within [0, nnz].
template <typename IdxT>
__global__ void check_offsets_kernel(const IdxT* indptr, long long major,
                                     long long nnz, int* invalid) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i > major) return;
    const IdxT offset = indptr[i];
    if ((i == 0 && offset != 0) || (i == major && offset != nnz) ||
        (i < major && offset > indptr[i + 1])) {
        atomicExch(invalid, 1);
    }
}

template <typename Array>
inline int validate_offsets(const Array& indptr, long long nnz,
                            cudaStream_t stream) {
    nb_require(indptr.ndim() == 1 && indptr.size() >= 1 &&
                   indptr.size() - 1 <= INT_MAX,
               "indptr must be a non-empty 1-D array with at most INT_MAX "
               "compressed segments");
    // Validity is reported synchronously to Python before touching outputs.
    nb_require(!minor_capturing(stream),
               "indptr validation cannot run during stream capture");
    const int major = static_cast<int>(indptr.size() - 1);
    RmmScratchPool pool(stream);
    int* invalid = pool.alloc<int>(1);
    nb::gil_scoped_release release;
    MinorSync guard{stream};
    cuda_check(cudaMemsetAsync(invalid, 0, sizeof(int), stream),
               "clear indptr validation flag");
    constexpr int threads = 256;
    check_offsets_kernel<<<strided_grid(indptr.size(), threads), threads, 0,
                           stream>>>(indptr.data(), major, nnz, invalid);
    CUDA_CHECK_LAST_ERROR(check_offsets_kernel);
    int status;
    cuda_check(cudaMemcpyAsync(&status, invalid, sizeof(int),
                               cudaMemcpyDeviceToHost, stream),
               "copy indptr validation flag");
    guard.finish();
    nb_require(!status,
               "indptr must start at zero, be nondecreasing and end at nnz");
    return major;
}

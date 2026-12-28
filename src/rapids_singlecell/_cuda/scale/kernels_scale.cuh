#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

// All scale kernels assume std[col] > 0, guaranteed by the Python caller
// (_scale.py clips std to a minimum value before invoking these kernels).

namespace scale_detail {

constexpr int BLOCK_SIZE_CSC = 256;
constexpr int BLOCK_SIZE_CSR = 128;
constexpr int BLOCK_SIZE_DENSE = 256;
constexpr int ITEMS_PER_THREAD = 8;
constexpr int TILE_NNZ = BLOCK_SIZE_DENSE * ITEMS_PER_THREAD;
constexpr int SMEM_ROWS = 256;

template <typename T>
__device__ __forceinline__ T clamp_sym(T res, T clipper) {
    if (res > clipper) res = clipper;
    if (res < -clipper) res = -clipper;
    return res;
}

template <typename T>
__device__ __forceinline__ T clamp_hi(T res, T clipper) {
    if (res > clipper) res = clipper;
    return res;
}

template <typename IdxT>
__device__ __forceinline__ long long upper_bound_indptr(
    const IdxT* __restrict__ arr, long long lo, long long hi,
    long long target) {
    while (lo < hi) {
        long long mid = lo + ((hi - lo) >> 1);
        if (static_cast<long long>(arr[mid]) <= target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

template <typename T>
struct VecType;

template <>
struct VecType<float> {
    using type = float4;
    static constexpr int width = 4;
};

template <>
struct VecType<double> {
    using type = double2;
    static constexpr int width = 2;
};

}  // namespace scale_detail

template <typename T, typename IdxT>
__global__ void csc_scale_diff_kernel(const IdxT* __restrict__ indptr,
                                      T* __restrict__ data,
                                      const T* __restrict__ std, T clipper,
                                      int ncols) {
    int col = blockIdx.x;
    if (col >= ncols) return;
    long long start_idx = (long long)indptr[col];
    long long stop_idx = (long long)indptr[col + 1];
    T diver = T(1) / std[col];
    for (long long i = start_idx + threadIdx.x; i < stop_idx; i += blockDim.x) {
        T res = data[i] * diver;
        data[i] = scale_detail::clamp_hi(res, clipper);
    }
}

template <typename T, typename IdxT, bool HAS_MASK>
__global__ void csr_scale_diff_kernel(const IdxT* __restrict__ indptr,
                                      const IdxT* __restrict__ indices,
                                      T* __restrict__ data,
                                      const T* __restrict__ std,
                                      const int* __restrict__ mask, T clipper,
                                      int nrows) {
    int row = blockIdx.x;
    if (row >= nrows) return;
    if constexpr (HAS_MASK) {
        if (!mask[row]) return;
    }
    long long start_idx = (long long)indptr[row];
    long long stop_idx = (long long)indptr[row + 1];
    for (long long i = start_idx + threadIdx.x; i < stop_idx; i += blockDim.x) {
        long long idx = (long long)indices[i];
        T res = data[i] / std[idx];
        data[i] = scale_detail::clamp_hi(res, clipper);
    }
}

// Coalesced dense scaling: threadIdx.x spans contiguous columns, blockIdx.y
// spans rows (uniform mask check per block).
template <typename T, bool CENTER, bool HAS_MASK>
__global__ void dense_scale_scalar_kernel(
    T* __restrict__ data, const T* __restrict__ mean, const T* __restrict__ std,
    const int* __restrict__ mask, T clipper, long long nrows, long long ncols) {
    const long long col_stride = (long long)blockDim.x * gridDim.x;
    const long long row_stride = (long long)gridDim.y;
    for (long long row = blockIdx.y; row < nrows; row += row_stride) {
        if constexpr (HAS_MASK) {
            if (!mask[row]) continue;
        }
        T* row_ptr = data + row * ncols;
        for (long long col = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             col < ncols; col += col_stride) {
            if constexpr (CENTER) {
                T res = (row_ptr[col] - mean[col]) / std[col];
                row_ptr[col] = scale_detail::clamp_sym(res, clipper);
            } else {
                T res = row_ptr[col] / std[col];
                row_ptr[col] = scale_detail::clamp_hi(res, clipper);
            }
        }
    }
}

// 128-bit vectorized coalesced dense scaling (float4 / double2).
template <typename T, bool CENTER, bool HAS_MASK>
__global__ void dense_scale_vec_kernel(T* __restrict__ data,
                                       const T* __restrict__ mean,
                                       const T* __restrict__ std,
                                       const int* __restrict__ mask, T clipper,
                                       long long nrows, long long nvecs) {
    using Vec = typename scale_detail::VecType<T>::type;
    auto* data_v = reinterpret_cast<Vec*>(data);
    const auto* mean_v = reinterpret_cast<const Vec*>(mean);
    const auto* std_v = reinterpret_cast<const Vec*>(std);

    const long long col_stride = (long long)blockDim.x * gridDim.x;
    const long long row_stride = (long long)gridDim.y;
    for (long long row = blockIdx.y; row < nrows; row += row_stride) {
        if constexpr (HAS_MASK) {
            if (!mask[row]) continue;
        }
        Vec* row_ptr = data_v + row * nvecs;
        for (long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             c < nvecs; c += col_stride) {
            Vec v = row_ptr[c];
            Vec s = std_v[c];
            if constexpr (CENTER) {
                Vec m = mean_v[c];
                if constexpr (std::is_same_v<T, float>) {
                    v.x = scale_detail::clamp_sym((v.x - m.x) / s.x, clipper);
                    v.y = scale_detail::clamp_sym((v.y - m.y) / s.y, clipper);
                    v.z = scale_detail::clamp_sym((v.z - m.z) / s.z, clipper);
                    v.w = scale_detail::clamp_sym((v.w - m.w) / s.w, clipper);
                } else {
                    v.x = scale_detail::clamp_sym((v.x - m.x) / s.x, clipper);
                    v.y = scale_detail::clamp_sym((v.y - m.y) / s.y, clipper);
                }
            } else {
                if constexpr (std::is_same_v<T, float>) {
                    v.x = scale_detail::clamp_hi(v.x / s.x, clipper);
                    v.y = scale_detail::clamp_hi(v.y / s.y, clipper);
                    v.z = scale_detail::clamp_hi(v.z / s.z, clipper);
                    v.w = scale_detail::clamp_hi(v.w / s.w, clipper);
                } else {
                    v.x = scale_detail::clamp_hi(v.x / s.x, clipper);
                    v.y = scale_detail::clamp_hi(v.y / s.y, clipper);
                }
            }
            row_ptr[c] = v;
        }
    }
}

// Fill C-order dense output with scaled zero values:
// clamp(-mean[col]/std[col]).
template <typename T>
__global__ void fill_scaled_zeros_scalar_kernel(T* __restrict__ out,
                                                const T* __restrict__ mean,
                                                const T* __restrict__ std,
                                                T clipper, long long nrows,
                                                long long ncols) {
    const long long col_stride = (long long)blockDim.x * gridDim.x;
    const long long row_stride = (long long)gridDim.y;
    for (long long col = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         col < ncols; col += col_stride) {
        T z = scale_detail::clamp_sym(-mean[col] / std[col], clipper);
        for (long long row = blockIdx.y; row < nrows; row += row_stride) {
            out[row * ncols + col] = z;
        }
    }
}

template <typename T>
__global__ void fill_scaled_zeros_vec_kernel(T* __restrict__ out,
                                             const T* __restrict__ mean,
                                             const T* __restrict__ std,
                                             T clipper, long long nrows,
                                             long long nvecs) {
    using Vec = typename scale_detail::VecType<T>::type;
    auto* out_v = reinterpret_cast<Vec*>(out);
    const auto* mean_v = reinterpret_cast<const Vec*>(mean);
    const auto* std_v = reinterpret_cast<const Vec*>(std);

    const long long col_stride = (long long)blockDim.x * gridDim.x;
    const long long row_stride = (long long)gridDim.y;
    for (long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         c < nvecs; c += col_stride) {
        Vec m = mean_v[c];
        Vec s = std_v[c];
        Vec z;
        if constexpr (std::is_same_v<T, float>) {
            z.x = scale_detail::clamp_sym(-m.x / s.x, clipper);
            z.y = scale_detail::clamp_sym(-m.y / s.y, clipper);
            z.z = scale_detail::clamp_sym(-m.z / s.z, clipper);
            z.w = scale_detail::clamp_sym(-m.w / s.w, clipper);
        } else {
            z.x = scale_detail::clamp_sym(-m.x / s.x, clipper);
            z.y = scale_detail::clamp_sym(-m.y / s.y, clipper);
        }
        for (long long row = blockIdx.y; row < nrows; row += row_stride) {
            out_v[row * nvecs + c] = z;
        }
    }
}

// Merge-Path scatter of canonical CSR/CSC nonzeros onto pre-filled C-order
// dense output, writing clamp((val - mean[col]) / std[col], -clipper, clipper).
template <typename T, typename IdxT, bool IS_CSR>
__global__ void sparse_scale_center_scatter_kernel(
    const IdxT* __restrict__ indptr, const IdxT* __restrict__ index,
    const T* __restrict__ data, const T* __restrict__ mean,
    const T* __restrict__ std, T* __restrict__ out, T clipper, long long nrows,
    long long ncols) {
    using namespace scale_detail;

    const long long major = IS_CSR ? nrows : ncols;
    const long long total_nnz = static_cast<long long>(indptr[major]);
    if (total_nnz <= 0) return;

    const long long n_tiles = (total_nnz + TILE_NNZ - 1) / TILE_NNZ;

    __shared__ long long s_major_begin;
    __shared__ long long s_major_end;
    __shared__ IdxT s_indptr[SMEM_ROWS + 2];

    for (long long tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const long long nz_begin = tile * TILE_NNZ;
        const long long nz_end = min(nz_begin + TILE_NNZ, total_nnz);

        if (threadIdx.x == 0) {
            s_major_begin = upper_bound_indptr(indptr, 0, major, nz_begin) - 1;
            s_major_end =
                upper_bound_indptr(indptr, s_major_begin, major, nz_end - 1) -
                1;
        }
        __syncthreads();

        const long long m_begin = s_major_begin;
        const long long m_end = s_major_end;
        const long long span = m_end - m_begin;
        const bool use_smem = (span > 0 && span <= SMEM_ROWS);

        if (use_smem) {
            for (long long i = threadIdx.x; i <= span + 1;
                 i += BLOCK_SIZE_DENSE) {
                s_indptr[i] = indptr[m_begin + i];
            }
            __syncthreads();
        }

        for (long long k = nz_begin + threadIdx.x; k < nz_end;
             k += BLOCK_SIZE_DENSE) {
            long long m_idx;
            if (span == 0) {
                m_idx = m_begin;
            } else if (use_smem) {
                m_idx =
                    m_begin + upper_bound_indptr(s_indptr, 0, span + 1, k) - 1;
            } else {
                m_idx = upper_bound_indptr(indptr, m_begin, m_end + 1, k) - 1;
            }

            const long long row =
                IS_CSR ? m_idx : static_cast<long long>(index[k]);
            const long long col =
                IS_CSR ? static_cast<long long>(index[k]) : m_idx;
            if (row < 0 || row >= nrows || col < 0 || col >= ncols) continue;

            T res = clamp_sym((data[k] - mean[col]) / std[col], clipper);
            if constexpr (IS_CSR) {
                out[row * ncols + col] = res;
            } else {
                __stcs(&out[row * ncols + col], res);
            }
        }
        __syncthreads();
    }
}

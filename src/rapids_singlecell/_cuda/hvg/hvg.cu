#include <cuda_runtime.h>
#include "../minor_tiles.cuh"
#include "../nb_types.h"
#include "../validate_offsets.cuh"

using namespace nb::literals;

template <typename T>
__global__ void expected_zeros_kernel(const T* __restrict__ scaled_means,
                                      const T* __restrict__ total_counts,
                                      T* __restrict__ expected, int n_genes,
                                      int n_cells) {
    int gene = blockDim.x * blockIdx.x + threadIdx.x;
    if (gene >= n_genes) return;

    T sm = scaled_means[gene];
    T sum = T(0.0);

    for (int c = 0; c < n_cells; c++) {
        sum += exp(-sm * total_counts[c]);
    }

    expected[gene] = sum / T(n_cells);
}

template <typename T>
static void launch_expected_zeros(const T* scaled_means, const T* total_counts,
                                  T* expected, int n_genes, int n_cells,
                                  cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    int grid_size = (n_genes + BLOCK_SIZE - 1) / BLOCK_SIZE;
    expected_zeros_kernel<T><<<grid_size, BLOCK_SIZE, 0, stream>>>(
        scaled_means, total_counts, expected, n_genes, n_cells);
    CUDA_CHECK_LAST_ERROR(expected_zeros_kernel);
}

/// min(value, clip) that propagates NaN like cupy.minimum on the dense path
/// (fmin would return the finite operand). Branch-free: a NaN value fails
/// `value < clip` but passes `value != value`; a NaN clip fails both and is
/// selected as is.
__device__ inline double clip_min(double value, double clip) {
    return (value < clip || value != value) ? value : clip;
}

/// Per-column sum and sum-of-squares of min(value, clip[col]) for seurat_v3
/// (see minor_tiles.cuh). Layout: double sq-sums, double sums, double clips.
template <typename T>
struct ClipSumOp {
    const T* data;
    const double* clip;
    double* sq_sum;
    double* sum;
    int tile_size;
    static constexpr size_t bytes_per_col = 3 * sizeof(double);
    static constexpr bool needs_rows = false;
    __device__ bool row_active(int) const {
        return true;
    }
    __device__ void zero_col(char* acc, int g, int col) const {
        double* s = reinterpret_cast<double*>(acc);
        s[g] = 0.0;
        s[tile_size + g] = 0.0;
        s[2 * tile_size + g] = clip[col];
    }
    __device__ void add(char* acc, long long q, int g) const {
        double* s = reinterpret_cast<double*>(acc);
        const double e =
            clip_min(static_cast<double>(data[q]), s[2 * tile_size + g]);
        atomicAdd(&s[g], e * e);
        atomicAdd(&s[tile_size + g], e);
    }
    __device__ void flush_col(const char* acc, int, int col, int g) const {
        const double* s = reinterpret_cast<const double*>(acc);
        if (s[g] != 0.0 || s[tile_size + g] != 0.0) {
            atomicAdd(&sq_sum[col], s[g]);
            atomicAdd(&sum[col], s[tile_size + g]);
        }
    }
    __device__ void add_global(long long q, int col, int) const {
        const double e = clip_min(static_cast<double>(data[q]), clip[col]);
        atomicAdd(&sq_sum[col], e * e);
        atomicAdd(&sum[col], e);
    }
};

// Initialize both CSR output vectors in one pass. Even a gene without stored
// counts has a NaN sum if its clipping limit is NaN.
__global__ void init_clip_sums(const double* clip, double* sq_sum, double* sum,
                               int genes, int cells) {
    const int gene = blockIdx.x * blockDim.x + threadIdx.x;
    if (gene >= genes) return;
    const double limit = clip[gene];
    sq_sum[gene] = sum[gene] = cells && isnan(limit) ? limit : 0.;
}

// CSC has one contiguous segment per gene. A warp can read it directly,
// without expanding the gene indices or scattering to global memory.
template <typename T, typename IdxT>
__global__ void clip_csc_kernel(const IdxT* indptr, const T* data,
                                const double* clip, double* sq_sum, double* sum,
                                int genes) {
    const int gene = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (gene >= genes) return;
    const int lane = threadIdx.x % 32;
    const double limit = clip[gene];
    const long long end = indptr[gene + 1];
    double s = 0., sq = 0.;
    for (long long i = (long long)indptr[gene] + lane; i < end; i += 32) {
        const double e = clip_min(data[i], limit);
        s += e;
        sq += e * e;
    }
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        s += __shfl_down_sync(0xffffffff, s, step);
        sq += __shfl_down_sync(0xffffffff, sq, step);
    }
    if (lane == 0) {
        sum[gene] = isnan(limit) ? limit : s;
        sq_sum[gene] = isnan(limit) ? limit : sq;
    }
}

template <typename T, typename IdxT, typename Device>
void def_clip_square_sum(nb::module_& m) {
    m.def(
        "clip_square_sum",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> indices,
           gpu_array_c<const T, Device> data,
           gpu_array_c<const double, Device> clip_val,
           gpu_array_c<double, Device> sq_sum, gpu_array_c<double, Device> sum,
           bool is_csc, bool assume_unsorted, std::uintptr_t stream) {
            require_csr_arrays("clip_square_sum", indptr, indices, data);
            nb_require(
                clip_val.ndim() == 1 && sum.ndim() == 1 && sq_sum.ndim() == 1 &&
                    clip_val.size() == sum.size() &&
                    sq_sum.size() == sum.size() && sum.size() <= INT_MAX &&
                    (!is_csc || indptr.size() == sum.size() + 1),
                "clip_square_sum: clip_val, sq_sum and sum must have "
                "one entry per column");
            auto s = reinterpret_cast<cudaStream_t>(stream);
            const int major = validate_offsets(indptr, data.size(), s);
            const int genes = static_cast<int>(sum.size());
            if (!genes) return;
            constexpr int threads = 256;
            if (is_csc) {
                clip_csc_kernel<<<strided_grid(genes, threads / 32), threads, 0,
                                  s>>>(indptr.data(), data.data(),
                                       clip_val.data(), sq_sum.data(),
                                       sum.data(), genes);
                CUDA_CHECK_LAST_ERROR(clip_csc_kernel);
                return;
            }
            init_clip_sums<<<strided_grid(genes, threads), threads, 0, s>>>(
                clip_val.data(), sq_sum.data(), sum.data(), genes, major);
            CUDA_CHECK_LAST_ERROR(init_clip_sums);
            ClipSumOp<T> op{data.data(), clip_val.data(), sq_sum.data(),
                            sum.data(), 0};
            minor_reduce<IdxT>(indptr.data(), indices.data(), op, major, genes,
                               data.size(), assume_unsorted, s);
        },
        "indptr"_a, "indices"_a, "data"_a, nb::kw_only(), "clip_val"_a,
        "sq_sum"_a.noconvert(), "sum"_a.noconvert(), "is_csc"_a = false,
        "assume_unsorted"_a = false, "stream"_a = 0);
}

template <typename T, typename Device>
void def_expected_zeros(nb::module_& m) {
    m.def(
        "expected_zeros",
        [](gpu_array_c<const T, Device> scaled_means,
           gpu_array_c<const T, Device> total_counts,
           gpu_array_c<T, Device> expected, int n_genes, int n_cells,
           std::uintptr_t stream) {
            launch_expected_zeros<T>(scaled_means.data(), total_counts.data(),
                                     expected.data(), n_genes, n_cells,
                                     reinterpret_cast<cudaStream_t>(stream));
        },
        "scaled_means"_a, "total_counts"_a, "expected"_a, "n_genes"_a,
        "n_cells"_a, "stream"_a = 0);
}

template <typename Device>
void register_bindings(nb::module_& m) {
    def_expected_zeros<float, Device>(m);
    def_expected_zeros<double, Device>(m);

    def_clip_square_sum<float, int, Device>(m);
    def_clip_square_sum<float, long long, Device>(m);
    def_clip_square_sum<double, int, Device>(m);
    def_clip_square_sum<double, long long, Device>(m);
}

NB_MODULE(_hvg_cuda, m) {
    REGISTER_GPU_BINDINGS(register_bindings, m);
    register_scratch_allocator(m);
}

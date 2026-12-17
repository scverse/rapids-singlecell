#pragma once

#include <cuda_runtime.h>
#include <type_traits>
#include "../minor_tiles.cuh"
#include "../wide_moments.cuh"

// Compile-time selector for which raw accumulators a kernel writes. Combined as
// a bitmask so each kernel instantiation emits only the atomicAdds (and only
// touches the output buffers) that the caller actually requested. A null buffer
// pointer is never dereferenced because its bit is absent from MASK.
constexpr int AGGR_SUM = 1;    // sum of values
constexpr int AGGR_COUNT = 2;  // count of nonzero entries
constexpr int AGGR_SQSUM = 4;  // sum of squared values

template <typename T, int MASK>
struct AggrOp {
    const T* data;
    double* out_sum;
    double* out_count;
    double* out_sqsum;
    static constexpr bool squares = MASK & AGGR_SQSUM,
                          counts = MASK & AGGR_COUNT;
    __device__ T value(long long q, int) const {
        return data[q];
    }
    __device__ bool count(double v) const {
        return v != 0.;
    }
    __device__ void finish(size_t k, double sum, double sq, int n) const {
        if constexpr (MASK & AGGR_SUM) out_sum[k] += sum;
        if constexpr (counts) out_count[k] += n;
        if constexpr (squares) out_sqsum[k] += sq;
    }
};

// When there are enough independent groups, each block can own its
// entire output row. Require unique columns within a row, and keep very
// unbalanced groups on the parallel reduction path.
template <typename IdxT>
__global__ void check_group_rows(const IdxT* ptr, const IdxT* idx, int rows,
                                 long long nnz, MinorRows labels, int* status) {
    const int row = blockIdx.x * (blockDim.x / WARP) + threadIdx.x / WARP;
    if (row >= rows || (labels.mask && !labels.mask[row])) return;
    const int group = labels.groups[row];
    if (group < 0 || group >= labels.count) return;
    const long long start = ptr[row], end = ptr[row + 1];
    if (start < 0 || start >= end || end > nnz) return;
    const int lane = threadIdx.x % WARP;
    bool bad = lane == 0 && atomicAdd(status + 1 + group, 1) >= 512;
    for (long long q = start + lane + 1; q < end; q += WARP)
        bad |= idx[q - 1] >= idx[q];
    if (__any_sync(0xffffffffu, bad) && !lane) atomicExch(status, 1);
}

// All warps enumerate the same group members in ascending row order.
// Strictly increasing indices give each column a single writer per row.
// A block barrier completes every update before the next row begins.
template <typename T, typename IdxT>
__global__ void __launch_bounds__(1024)
    grouped_sum_kernel(const IdxT* ptr, const IdxT* idx, const T* data,
                       double* out, int rows, int cols, long long nnz,
                       MinorRows labels) {
    const int group = blockIdx.x;
    const int lane = threadIdx.x % WARP;
    double* sums = out + size_t(group) * cols;
    for (int base = 0; base < rows; base += WARP) {
        const int r = base + lane;
        unsigned active =
            __ballot_sync(0xffffffffu, r < rows && labels.groups[r] == group &&
                                           (!labels.mask || labels.mask[r]));
        while (active) {
            const int row = base + __ffs(active) - 1;
            active &= active - 1;
            const long long start = ptr[row], end = ptr[row + 1];
            if (start < 0 || start >= end || end > nnz) continue;
            for (long long q = start + threadIdx.x; q < end; q += blockDim.x) {
                const IdxT col = idx[q];
                if (col >= 0 && col < cols) sums[col] += double(data[q]);
            }
            __syncthreads();
        }
    }
}

// A strictly ordered row contributes at most once to each column. With
// fewer than 2^16 rows per group and scaled values in [0, 2^31], each sum
// is below 2^47 and the sum of squares is below 2^78. Use the high 16 bits
// of the sum for carries from the low 64 bits of the sum of squares.
template <typename IdxT, int MASK>
__global__ void wide_aggr_kernel(const IdxT* ptr, const IdxT* idx,
                                 AggrOp<float, MASK> op, const int* cats,
                                 RowGroups groups, int cols, long long nnz,
                                 int* invalid, const float* normalization) {
    if (invalid[0] || blockIdx.x >= groups.offsets[groups.count]) return;
    const int row = groups.order[blockIdx.x];
    const int g = cats[row];
    const long long start = ptr[row], end = ptr[row + 1];
    if (start < 0 || start >= end || end > nnz) return;
    if constexpr (MASK & AGGR_SQSUM) {
        if (groups.offsets[g + 1] - groups.offsets[g] >= (1 << 16)) {
            if (!threadIdx.x) atomicExch(invalid + 1, 1);
            return;
        }
    }
    const size_t base = size_t(g) * cols;
    const bool asc = idx[start] < idx[end - 1];
    const float scale = *normalization == 0.f ? 1.f : *normalization * 0x1p27f;
    bool bad = false;
    for (long long p = start + threadIdx.x; p < end; p += blockDim.x) {
        const IdxT col = idx[p];
        const float v = op.data[p];
        const float x = v * scale;
        if (col < 0 || col >= cols || (x == 0.f && v != 0.f) ||
            !(x >= 0 && x <= 0x1p31f && x == truncf(x))) {
            bad = true;
            continue;
        }
        if (p > start && (asc ? idx[p - 1] >= col : idx[p - 1] <= col))
            bad = true;
        const size_t k = base + col;
        if constexpr (MASK & AGGR_SQSUM) {
            auto* sums = reinterpret_cast<PackedSum*>(op.out_sum);
            auto* squares = reinterpret_cast<PackedSum*>(op.out_sqsum);
            const PackedSum j = __float2uint_rz(x);
            const PackedSum sq = j * j;
            atomicAdd(sums + k, j);
            const PackedSum prev = atomicAdd(squares + k, sq);
            if (prev + sq < prev) atomicAdd(sums + k, 1ull << 48);
        } else {
            // Even 2^21 rows in one group need at most 53 bits.
            atomicAdd(op.out_sum + k, double(v));
        }
        if constexpr (MASK & AGGR_COUNT)
            if (v != 0.f) atomicAdd(op.out_count + k, 1.);
    }
    if (__any_sync(0xffffffffu, bad) && threadIdx.x % 32 == 0)
        atomicExch(invalid + 1, 1);
}

static __global__ void finish_wide_squares(const float* normalization,
                                           double* sums, double* squares,
                                           size_t size, const int* invalid) {
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size || invalid[0] || invalid[1]) return;
    const double unit =
        *normalization == 0.f ? 1. : __frcp_rn(*normalization) * 0x1p-27;
    const PackedSum packed = __double_as_longlong(sums[k]);
    const PackedSum low = __double_as_longlong(squares[k]);
    sums[k] = double(packed & ((1ull << 48) - 1)) * unit;
    squares[k] = wide_square(low, packed >> 48) * (unit * unit);
}

// Atomic double additions are order-independent if every partial sum is
// exact. With <= 2^24 contributions, integers up to 2^14 and their squares
// fit in 53 bits. Sums of multiples of 2^-25 with |x| <= 16 also fit.
// Verify the segment bound and initial outputs (the binding is additive).
enum class AggrMode { general, exact, fixed, grouped };
template <typename T, typename IdxT, int MASK>
__global__ void check_aggr_kernel(const IdxT* ptr, size_t rows,
                                  AggrOp<T, MASK> op, size_t nnz, size_t size,
                                  int* invalid) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int bad = 0;
    if (i < nnz) {
        const T x = op.data[i];
        if (!(x >= -16384 && x <= 16384 && x == int(x))) bad = 1;
        const T scaled = x * 0x1p25f;
        if (!(x >= -16 && x <= 16 && scaled == int(scaled))) bad |= 2;
    }
    if (i < rows && ptr[i] > ptr[i + 1]) bad = 3;
    if (i < size) {
        if constexpr (MASK & AGGR_SUM)
            if (__double_as_longlong(op.out_sum[i]) != 0) bad = 3;
        if constexpr (MASK & AGGR_SQSUM)
            if (__double_as_longlong(op.out_sqsum[i]) != 0) bad = 3;
        if constexpr (MASK & AGGR_COUNT)
            if (__double_as_longlong(op.out_count[i]) != 0) bad = 3;
    }
    const unsigned integer = __ballot_sync(0xffffffffu, bad & 1);
    const unsigned fixed = __ballot_sync(0xffffffffu, bad & 2);
    if (threadIdx.x % 32 == 0 && (integer || fixed))
        atomicOr(invalid, int(integer != 0) | (int(fixed != 0) << 1));
}

template <typename T, typename IdxT, int MASK>
AggrMode aggr_mode(const IdxT* ptr, size_t rows, AggrOp<T, MASK> op, size_t nnz,
                   size_t size, size_t cols, bool reset, const IdxT* idx,
                   MinorRows labels, cudaStream_t stream) {
    // Count-only updates add the same unit, independent of input magnitude.
    if constexpr (MASK == AGGR_COUNT) return AggrMode::exact;
    if (rows > nnz || nnz > INT_MAX) return AggrMode::general;
    // Bound the row-label scan per group. With only a few groups or
    // short rows the available block parallelism is too low.
    const bool grouped =
        MASK == AGGR_SUM && labels.groups &&
        labels.count >= (sizeof(T) > sizeof(float) ? 16 : 64) &&
        labels.count <= 1024 && rows <= size_t(labels.count) * 256 &&
        nnz >= rows * 128;
    const bool check_range =
        sizeof(T) == sizeof(float) &&
        (MASK == AGGR_SUM
             ? (reset || size <= 32 * nnz) && (cols < 32768 || nnz <= size * 12)
             : nnz <= (1u << 24) && nnz <= size * 12 && nnz >= size * 3);
    if (!grouped && !check_range) return AggrMode::general;
    const size_t words = grouped ? labels.count + 1 : 1;
    RmmScratchPool pool(stream);
    auto* invalid = pool.alloc<int>(words);
    nb::gil_scoped_release release;
    MinorSync guard{stream};
    cuda_check(cudaMemsetAsync(invalid, 0, words * sizeof(int), stream),
               "clear sparse range flag");
    const auto read_status = [&]() {
        int status;
        cuda_check(cudaMemcpyAsync(&status, invalid, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream),
                   "read sparse range flag");
        guard.finish();
        return status;
    };
    if (grouped) {
        check_group_rows<<<strided_grid(rows * WARP, 256), 256, 0, stream>>>(
            ptr, idx, rows, nnz, labels, invalid);
        CUDA_CHECK_LAST_ERROR(check_group_rows);
        if (!read_status()) return AggrMode::grouped;
        // An unsorted row need not force an integer sum through a sort.
        if (!check_range) return AggrMode::general;
        guard.pending = true;
        cuda_check(cudaMemsetAsync(invalid, 0, sizeof(int), stream),
                   "reset sparse range flag");
    }
    const size_t initial = reset ? 0 : size;
    check_aggr_kernel<<<strided_grid(std::max(nnz, initial), 256), 256, 0,
                        stream>>>(ptr, rows, op, nnz, initial, invalid);
    CUDA_CHECK_LAST_ERROR(check_aggr_kernel);
    const int status = read_status();
    if (!(status & 1)) return AggrMode::exact;
    if (!(status & 2) && nnz <= (1u << 24)) return AggrMode::fixed;
    return AggrMode::general;
}

// An exact square has 50 fractional bits. Each wrap contributes 2^14.
// A count occupies at most 25 bits. When requested we can store carries
// above it and use the zeroed square output for the fixed-point low word.
constexpr PackedSum AGGR_COUNT_BASE = 1ull << 25;
template <bool Counts>
__global__ void finish_squares(double* out, double* counts,
                               const PackedSum* low, size_t size) {
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= size) return;
    unsigned wraps;
    if constexpr (Counts) {
        const PackedSum packed = counts[k];
        counts[k] = packed % AGGR_COUNT_BASE;
        wraps = packed / AGGR_COUNT_BASE;
    } else {
        wraps = unsigned(out[k] * 0x1p-14);
    }
    out[k] = wide_square(low[k], wraps) * 0x1p-50;
}

template <typename T, typename IdxT, int MASK>
__global__ void sparse_exact_kernel(const IdxT* indptr, const IdxT* index,
                                    AggrOp<T, MASK> op, const int* cats,
                                    const bool* mask, size_t n_cells,
                                    size_t n_genes, int n_groups, long long nnz,
                                    bool is_csc, PackedSum* low) {
    const size_t major = blockIdx.x;
    const long long start = indptr[major], end = indptr[major + 1];
    if (start < 0 || start >= end || end > nnz) return;
    const int group = is_csc ? 0 : (!mask || mask[major] ? cats[major] : -1);
    if (group < 0 || group >= n_groups) return;
    for (long long p = start + threadIdx.x; p < end; p += blockDim.x) {
        const size_t minor = index[p];
        const size_t gene = is_csc ? major : minor;
        const int g =
            is_csc
                ? (minor < n_cells && (!mask || mask[minor]) ? cats[minor] : -1)
                : group;
        if (g < 0 || g >= n_groups || gene >= n_genes) continue;
        const size_t k = g * n_genes + gene;
        const double v = op.data[p];
        if constexpr (MASK & AGGR_SUM) atomicAdd(op.out_sum + k, v);
        if constexpr (MASK & AGGR_COUNT)
            if (v != 0.) atomicAdd(op.out_count + k, 1.);
        if constexpr (MASK & AGGR_SQSUM) {
            if (low) {
                const auto x = (long long)(v * 0x1p25);
                const PackedSum sq = x * x;
                const PackedSum prev = atomicAdd(low + k, sq);
                if (prev + sq < prev) {
                    if constexpr (MASK & AGGR_COUNT)
                        atomicAdd(op.out_count + k, double(AGGR_COUNT_BASE));
                    else
                        atomicAdd(op.out_sqsum + k, 0x1p14);
                }
            } else {
                atomicAdd(op.out_sqsum + k, v * v);
            }
        }
    }
}

// sparse -> dense aggregate (CSR by cells), mask per cell, cats per cell.
// Kept for the host-streaming path (rank_stream.cu): it stages row blocks and
// overlaps copies with compute, so the per-block sync of the tile sweep would
// cost it more than the atomics do.
template <typename T, typename IdxT, int MASK>
__global__ void csr_aggr_kernel(
    const IdxT* __restrict__ indptr, const IdxT* __restrict__ index,
    const T* __restrict__ data, double* __restrict__ out_sum,
    double* __restrict__ out_count, double* __restrict__ out_sqsum,
    const int* __restrict__ cats, const bool* __restrict__ mask, size_t n_cells,
    size_t n_genes) {
    size_t cell = blockIdx.x;
    if (cell >= n_cells || !mask[cell]) return;
    IdxT cell_start = indptr[cell];
    IdxT cell_end = indptr[cell + 1];
    size_t group = static_cast<size_t>(cats[cell]);
    for (IdxT p = cell_start + threadIdx.x; p < cell_end; p += blockDim.x) {
        size_t idx = group * n_genes + static_cast<size_t>(index[p]);
        double v = static_cast<double>(data[p]);
        if constexpr (MASK & AGGR_SUM) atomicAdd(&out_sum[idx], v);
        if constexpr (MASK & AGGR_COUNT) {
            if (v != 0.0) atomicAdd(&out_count[idx], 1.0);
        }
        if constexpr (MASK & AGGR_SQSUM) atomicAdd(&out_sqsum[idx], v * v);
    }
}

// The host-streaming rank kernels launch one block per staged column.
template <typename T, typename IdxT, int MASK>
__global__ void csc_aggr_kernel(
    const IdxT* __restrict__ indptr, const IdxT* __restrict__ index,
    const T* __restrict__ data, double* __restrict__ out_sum,
    double* __restrict__ out_count, double* __restrict__ out_sqsum,
    const int* __restrict__ cats, const bool* __restrict__ mask, size_t n_cells,
    size_t n_genes) {
    size_t gene = blockIdx.x;
    if (gene >= n_genes) return;
    const long long gene_start = indptr[gene];
    const long long gene_end = indptr[gene + 1];
    if (gene_start < 0 || gene_start >= gene_end) return;
    for (long long p = gene_start + threadIdx.x; p < gene_end;
         p += blockDim.x) {
        size_t cell = static_cast<size_t>(index[p]);
        if (cell >= n_cells || !mask[cell] || cats[cell] < 0) continue;
        size_t group = static_cast<size_t>(cats[cell]);
        size_t idx = group * n_genes + gene;
        double v = static_cast<double>(data[p]);
        if constexpr (MASK & AGGR_SUM) atomicAdd(&out_sum[idx], v);
        if constexpr (MASK & AGGR_COUNT) {
            if (v != 0.0) atomicAdd(&out_count[idx], 1.0);
        }
        if constexpr (MASK & AGGR_SQSUM) atomicAdd(&out_sqsum[idx], v * v);
    }
}

template <int MASK>
constexpr int csc_planes =
    !!(MASK & AGGR_SUM) + !!(MASK & AGGR_COUNT) + !!(MASK & AGGR_SQSUM);

template <int MASK>
__device__ inline void add_csc_totals(double* sums, double* counts,
                                      double* squares, size_t i, double s,
                                      double c, double sq) {
    if constexpr (MASK & AGGR_SUM) sums[i] += s;
    if constexpr (MASK & AGGR_COUNT) counts[i] += c;
    if constexpr (MASK & AGGR_SQSUM) squares[i] += sq;
}

// Pool adjacent genes to balance uneven column lengths. Each warp
// keeps the end offsets of its 16 genes in its first 16 lanes.
constexpr int CSC_SUM_TILE = 16;

template <typename T, typename IdxT>
__device__ __forceinline__ bool csc_sum_tile(const IdxT* ptr, const IdxT* index,
                                             const T* data, const int* cats,
                                             const bool* mask, int cells,
                                             int genes, int groups,
                                             long long nnz, double* out,
                                             double* storage) {
    constexpr int width = CSC_SUM_TILE;
    const int tid = threadIdx.x, lane = tid % 32;
    const int first = blockIdx.x * width;
    const int n = min(genes - first, width);
    const IdxT begin = ptr[first], end = ptr[first + n];
    const int j = min(lane, n);
    const IdxT start = ptr[first + j], stop = ptr[first + min(j + 1, n)];

    // A group holds a signed fixed-point sum in two or three words.
    constexpr bool wide = std::is_same_v<T, double>;
    constexpr T scale = wide ? 0x1p54 : 0x1p27;
    constexpr T bound = wide ? 0x1p63 : 0x1p44;
    // Rotate rows to spread the transposed reads across shared banks.
    const auto bin = [](int c, int g) { return c * 32 + ((c + g) & 31); };
    auto* low = reinterpret_cast<unsigned*>(storage);
    auto* high = low + 32 * width;
    auto* extra = high + 32 * width;
    low[tid] = high[tid] = 0;
    if constexpr (wide) extra[tid] = 0;
    bool bad = start < 0 || stop < start || stop > nnz || stop - start > 65535;
    if (__syncthreads_or(bad)) return false;

    using Pos = std::make_unsigned_t<IdxT>;
    for (Pos base = Pos(begin) + (tid - lane); base < Pos(end);
         base += blockDim.x) {
        const Pos p = base + lane;
        const IdxT cell = p < Pos(end) ? index[p] : IdxT(-1);
        const T x = p < Pos(end) ? data[p] * scale : 0;
        int col = 0;
#pragma unroll
        for (int step = width / 2; step; step >>= 1)
            if (p >= Pos(__shfl_sync(0xffffffffu, stop, col + step - 1)))
                col += step;
        if (cell < 0 || cell >= cells) continue;
        const int group = cats[cell];
        if ((mask && !mask[cell]) || group < 0 || group >= groups) continue;

        if (!(x > -bound && x < bound && x == (long long)x)) {
            bad = true;
            continue;
        }
        const unsigned long long value = (long long)x;
        const int k = bin(col, group);
        const unsigned lo = unsigned(value);
        const unsigned old = atomicAdd(low + k, lo);
        const unsigned hi = unsigned(value >> 32) + (old > ~lo);
        const unsigned prev = atomicAdd(high + k, hi);
        if constexpr (wide) {
            // The carry into the middle word may already have canceled
            // the sign extension when a negative term has hi == 0.
            const int carry = int(prev > ~hi) - int(x < 0 && hi);
            if (carry) atomicAdd(extra + k, unsigned(carry));
        }
    }

    // Only publish after validating the whole tile. On failure each
    // warp recomputes its gene in the usual fixed order.
    if (__syncthreads_or(bad)) return false;
    const int group = tid / width, col = tid % width;
    const int k = bin(col, group);
    // At most 65,535 terms below 2^63 keep the upper words below
    // 2^47. Only the final addition can round.
    double upper = int(high[k]);
    if constexpr (wide) upper = int(extra[k]) * 0x1p32 + high[k];
    const double total = upper * 0x1p32 + low[k];
    if (total && col < n && group < groups)
        atomicAdd(out + size_t(group) * genes + first + col, total / scale);
    return true;
}

// One warp owns a gene. Each group has 2^shift adjacent bins, so lanes
// processing a common group can accumulate independently. Large histograms
// (slots == 0) use the output directly, with no scratch or extra passes.
template <typename T, typename IdxT, int MASK>
__global__ void csc_aggr_warp_kernel(const IdxT* indptr, const IdxT* index,
                                     const T* data, double* out_sum,
                                     double* out_count, double* out_sqsum,
                                     const int* cats, const bool* mask,
                                     size_t n_cells, size_t n_genes,
                                     int n_groups, long long nnz, int slots,
                                     int shift) {
    constexpr unsigned full = 0xffffffffu;
    const int lane = threadIdx.x % 32;
    extern __shared__ double csc_bins[];
    if constexpr (MASK == AGGR_SUM) {
        if (n_groups <= 32 &&
            csc_sum_tile(indptr, index, data, cats, mask, int(n_cells),
                         int(n_genes), n_groups, nnz, out_sum, csc_bins))
            return;
    }
    const int part = threadIdx.x / 32;
    const size_t gene = blockIdx.x * (blockDim.x / 32) + part;
    if (gene >= n_genes) return;
    const long long start = indptr[gene], end = indptr[gene + 1];
    if (start < 0 || start >= end || end > nnz) return;
    double* sums = csc_bins + part * csc_planes<MASK> * slots;
    double* counts = sums + ((MASK & AGGR_SUM) ? slots : 0);
    double* squares = counts + ((MASK & AGGR_COUNT) ? slots : 0);
    for (int i = lane; i < slots; i += 32) {
        if constexpr (MASK & AGGR_SUM) sums[i] = 0.;
        if constexpr (MASK & AGGR_COUNT) counts[i] = 0.;
        if constexpr (MASK & AGGR_SQSUM) squares[i] = 0.;
    }
    __syncwarp();

    const int shard = lane & ((1 << shift) - 1);
    for (long long base = start; base < end; base += 32) {
        const long long p = base + lane;
        const size_t cell = p < end ? static_cast<size_t>(index[p]) : n_cells;
        const int group =
            cell < n_cells && (!mask || mask[cell]) ? cats[cell] : -1;
        const double v = p < end ? static_cast<double>(data[p]) : 0.;
        const int key = group >= 0 && group < n_groups && v != 0.
                            ? (group << shift) + shard
                            : -1;
        if (shift == 5) {
            // Each lane owns its bins throughout the entire column.
            if (key >= 0)
                add_csc_totals<MASK>(sums, counts, squares, key, v, 1., v * v);
            continue;
        }
        const unsigned peers = __match_any_sync(full, key);
        if (key >= 0) {
            // Only the first peer writes. Gather the remaining values in
            // increasing lane order, even when the cells are unsorted.
            double s = v, sq = v * v;
            if constexpr (MASK & (AGGR_SUM | AGGR_SQSUM)) {
                for (unsigned m = peers & (peers - 1); m; m &= m - 1) {
                    const double x = __shfl_sync(peers, v, __ffs(m) - 1);
                    s += x;
                    sq += x * x;
                }
            }
            if (lane == __ffs(peers) - 1) {
                const double c = __popc(peers);
                if (slots)
                    add_csc_totals<MASK>(sums, counts, squares, key, s, c, sq);
                else
                    add_csc_totals<MASK>(out_sum, out_count, out_sqsum,
                                         group * n_genes + gene, s, c, sq);
            }
        }
        // A different lane may own this bin in the next chunk.
        __syncwarp();
    }

    for (int base = 0; base < slots; base += 32) {
        const int i = base + lane;
        double s = i < slots && (MASK & AGGR_SUM) ? sums[i] : 0.;
        double c = i < slots && (MASK & AGGR_COUNT) ? counts[i] : 0.;
        double sq = i < slots && (MASK & AGGR_SQSUM) ? squares[i] : 0.;
        for (int step = (1 << shift) / 2; step; step /= 2) {
            s += __shfl_down_sync(full, s, step);
            c += __shfl_down_sync(full, c, step);
            sq += __shfl_down_sync(full, sq, step);
        }
        // Exactly one lane owns each (group, gene). A reduction store avoids
        // waiting for a strided global load and skips empty bins entirely.
        if (i < slots && shard == 0) {
            const size_t k = (i >> shift) * n_genes + gene;
            if constexpr (MASK & AGGR_SUM)
                if (s) atomicAdd(out_sum + k, s);
            if constexpr (MASK & AGGR_COUNT)
                if (c) atomicAdd(out_count + k, c);
            if constexpr (MASK & AGGR_SQSUM)
                if (sq) atomicAdd(out_sqsum + k, sq);
        }
    }
}

// sparse -> sparse copy (CSR by cells) row/col/value from one to another by
// cats/mask
template <typename T, typename IdxT, typename OutIdxT>
__global__ void csr_to_coo_kernel(
    const IdxT* __restrict__ indptr, const IdxT* __restrict__ index,
    const T* __restrict__ data, OutIdxT* __restrict__ row,
    OutIdxT* __restrict__ col, double* __restrict__ ndata,
    const int* __restrict__ cats, const bool* __restrict__ mask, int n_cells) {
    int cell = blockIdx.x;
    if (cell >= n_cells || !mask[cell]) return;
    IdxT start = indptr[cell];
    IdxT end = indptr[cell + 1];
    int group = cats[cell];
    for (IdxT p = start + threadIdx.x; p < end; p += blockDim.x) {
        ndata[p] = static_cast<double>(data[p]);
        row[p] = static_cast<OutIdxT>(group);
        col[p] = static_cast<OutIdxT>(index[p]);
    }
}

// variance adjust per group (CSR-like segment)
template <typename IdxT>
__global__ void sparse_var_kernel(const IdxT* __restrict__ indptr,
                                  const IdxT* __restrict__ index,
                                  double* __restrict__ data,
                                  const double* __restrict__ mean_data,
                                  double* __restrict__ n_cells, int dof,
                                  int n_groups) {
    int group = blockIdx.x;
    if (group >= n_groups) return;
    IdxT start = indptr[group];
    IdxT end = indptr[group + 1];
    double doffer =
        n_cells[group] / (n_cells[group] - static_cast<double>(dof));
    for (IdxT p = start + threadIdx.x; p < end; p += blockDim.x) {
        double var = data[p];
        double mean_sq = mean_data[p] * mean_data[p];
        var = var - mean_sq;
        data[p] = var * doffer;
    }
}

// dense C-order aggregator
template <typename T, int MASK>
__global__ void dense_aggr_kernel_C(const T* __restrict__ data,
                                    double* __restrict__ out_sum,
                                    double* __restrict__ out_count,
                                    double* __restrict__ out_sqsum,
                                    const int* __restrict__ cats,
                                    const bool* __restrict__ mask,
                                    size_t n_cells, size_t n_genes) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t N = n_cells * n_genes;
    while (i < N) {
        size_t cell = i / n_genes;
        size_t gene = i % n_genes;
        if (mask[cell]) {
            size_t group = static_cast<size_t>(cats[cell]);
            double v = static_cast<double>(data[cell * n_genes + gene]);
            if (v != 0.0) {
                size_t idx = group * n_genes + gene;
                if constexpr (MASK & AGGR_SUM) atomicAdd(&out_sum[idx], v);
                if constexpr (MASK & AGGR_COUNT)
                    atomicAdd(&out_count[idx], 1.0);
                if constexpr (MASK & AGGR_SQSUM)
                    atomicAdd(&out_sqsum[idx], v * v);
            }
        }
        i += stride;
    }
}

// dense F-order aggregator
template <typename T, int MASK>
__global__ void dense_aggr_kernel_F(const T* __restrict__ data,
                                    double* __restrict__ out_sum,
                                    double* __restrict__ out_count,
                                    double* __restrict__ out_sqsum,
                                    const int* __restrict__ cats,
                                    const bool* __restrict__ mask,
                                    size_t n_cells, size_t n_genes) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t N = n_cells * n_genes;
    while (i < N) {
        size_t cell = i % n_cells;
        size_t gene = i / n_cells;
        if (mask[cell]) {
            size_t group = static_cast<size_t>(cats[cell]);
            double v = static_cast<double>(data[gene * n_cells + cell]);
            if (v != 0.0) {
                size_t idx = group * n_genes + gene;
                if constexpr (MASK & AGGR_SUM) atomicAdd(&out_sum[idx], v);
                if constexpr (MASK & AGGR_COUNT)
                    atomicAdd(&out_count[idx], 1.0);
                if constexpr (MASK & AGGR_SQSUM)
                    atomicAdd(&out_sqsum[idx], v * v);
            }
        }
        i += stride;
    }
}

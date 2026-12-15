#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>

#include "nb_types.h"

// Minor-axis reductions over CSR (or CSC with the axes exchanged). A block
// owns a set of rows. For each tile of columns it accumulates in shared memory,
// then flushes one subtotal per column. Each Op defines the layout of its pad,
// the per-entry update and its equivalent global update.

template <typename IndptrArr, typename IdxArr, typename DataArr>
inline void require_csr_arrays(const char* what, const IndptrArr& indptr,
                               const IdxArr& indices, const DataArr& data) {
    if (indptr.ndim() != 1 || indptr.size() == 0 || indptr.size() - 1 > INT_MAX)
        throw std::invalid_argument(std::string(what) +
                                    ": invalid indptr length or rank");
    if (indices.ndim() != 1 || data.ndim() != 1 ||
        indices.size() != data.size())
        throw std::invalid_argument(
            std::string(what) +
            ": indices and data must be equal-length vectors");
}

// ---- tunables --------------------------------------------------------------

constexpr int WARP = 32;
// Two 512-thread blocks share an SM for a regular sweep. Grouped
// reductions use wider tiles to amortize looking up the row permutation.
constexpr int SWEEP_THREADS = 512;
constexpr int GROUPED_THREADS = 1024;
constexpr int SWEEP_MAX_ROWS_PER_BLOCK = 1024;  // bookmark array size
// Below this many nonzeros per slice the per-tile bookkeeping dominates and the
// atomic kernel is faster (measured crossover between 10 and 20).
constexpr long long SWEEP_MIN_NNZ_PER_SLICE = 16;
// A second pass over the indices is cheap. Wider unsorted matrices
// benefit more from a single pass with global atomics.
constexpr int SWEEP_MAX_RESCAN_TILES = 2;
// Above this, dynamic shared memory needs an explicit per-kernel opt-in.
constexpr size_t SMEM_DEFAULT_LIMIT = 48 * 1024;
constexpr int ATOMIC_BLOCK_THREADS = 256;
constexpr int FLAT_TILE_THREADS = 1024;

// ---- plan ------------------------------------------------------------------

struct TilePlan {
    bool use_tiled;  // false: run the atomic fallback instead
    int tile_size;   // columns per tile
    int n_tiles;
    int rows_per_block;
    size_t smem_bytes;  // scratch pad + bookmarks
};

/// Scratch-pad bytes for a tile, padded so the bookmarks behind it stay
/// aligned.
__host__ __device__ inline size_t pad_bytes(int tile_size,
                                            size_t bytes_per_col) {
    return ((size_t)tile_size * bytes_per_col + 7) / 8 * 8;
}

/// Size the tile from the per-SM shared memory at the target occupancy, capped
/// by the per-block opt-in limit, so it adapts from a T4 (64 KB per SM) to
/// datacenter parts without hardcoding either.
inline TilePlan plan_tiles(long long nnz, int n_rows, int n_cols,
                           size_t bytes_per_col, int n_groups = 0) {
    const DeviceSmemLimits& lim = device_smem_limits();
    // Round up to whole warps of rows. Rounding down can leave a final
    // wave of just a few blocks after all other SMs finish their work.
    const int threads = n_groups ? GROUPED_THREADS : SWEEP_THREADS;
    const int warps = threads / WARP;
    // More blocks balance dense work better. On wide or sparse matrices,
    // limiting the number of blocks avoids flushing mostly empty tiles.
    const int target =
        lim.n_sms * (!n_groups && nnz / n_cols >= 8 * lim.n_sms ? 4 : 2);
    // Allow one partial block per group for the grouped grid.
    const int blocks = std::max(target / 2, target - n_groups);
    const int rows = (n_rows - 1) / blocks + 1;
    const int rows_per_block =
        std::min(SWEEP_MAX_ROWS_PER_BLOCK, ((rows - 1) / warps + 1) * warps);
    const size_t bookmark_bytes = (size_t)rows_per_block * sizeof(long long);
    TilePlan plan{false, 0, 0, rows_per_block, 0};
    // When all columns fit, use the whole block budget and no bookmarks.
    // Otherwise reserve space for each resident block and its bookmarks.
    if (!bytes_per_col) return plan;
    if ((size_t)n_cols <= lim.per_block_optin / bytes_per_col)
        return {true, n_cols, 1, rows_per_block,
                pad_bytes(n_cols, bytes_per_col)};
    const size_t budget = lim.per_sm / (1024 / threads);
    if (budget <= lim.reserved_per_block + bookmark_bytes) return plan;
    const size_t available =
        std::min(budget - lim.reserved_per_block, lim.per_block_optin);
    if (available <= bookmark_bytes) return plan;
    plan.tile_size = (int)((available - bookmark_bytes) / bytes_per_col);
    if (!plan.tile_size) return plan;
    plan.n_tiles = (n_cols - 1) / plan.tile_size + 1;
    const long long nnz_per_slice = nnz / ((long long)n_rows * plan.n_tiles);
    if (nnz_per_slice < SWEEP_MIN_NNZ_PER_SLICE) return plan;

    plan.smem_bytes = pad_bytes(plan.tile_size, bytes_per_col) + bookmark_bytes;
    plan.use_tiled = true;
    return plan;
}

/// Opt a kernel into dynamic shared memory above the 48 KB default.
template <typename Kernel>
inline void opt_in_dynamic_smem(Kernel kernel, size_t bytes, const char* what) {
    if (bytes > SMEM_DEFAULT_LIMIT) {
        cuda_check(cudaFuncSetAttribute(
                       kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       (int)device_smem_limits().per_block_optin),
                   what);
    }
}

// ---- device: one block, one tile -------------------------------------------

// Grouped reductions provide a row permutation and contiguous offsets for
// each group. Group g starts at block floor(offset[g] / rows_per_block) + g.
// The extra block allows for a partial block at each group boundary.
struct RowGroups {
    const int* order = nullptr;
    const int* offsets = nullptr;
    int count = 0;
};

struct BlockRows {
    int first;
    int last;
    int group;
};

__device__ inline BlockRows block_rows(RowGroups groups, int rows_per_block,
                                       int n_rows) {
    int group = 0;
    int first = 0;
    int end = n_rows;
    int block = blockIdx.x;
    if (groups.offsets) {
        int hi = groups.count;
        while (group + 1 < hi) {
            const int mid = group + (hi - group) / 2;
            if (groups.offsets[mid] / rows_per_block + mid <= block)
                group = mid;
            else
                hi = mid;
        }
        first = groups.offsets[group];
        end = groups.offsets[group + 1];
        block -= first / rows_per_block + group;
        if (block > (end - first) / rows_per_block) return {0, 0, group};
    }
    first += block * rows_per_block;
    return {first, first + min(rows_per_block, end - first), group};
}

template <typename Op>
__device__ inline void zero_tile(const Op& op, char* pad, int tile_begin,
                                 int width) {
    for (int tile_col = threadIdx.x; tile_col < width; tile_col += blockDim.x) {
        op.zero_col(pad, tile_col, tile_begin + tile_col);
    }
}

template <typename Op>
__device__ inline void flush_tile(const Op& op, const char* pad, int tile_begin,
                                  int width, int group) {
    for (int tile_col = threadIdx.x; tile_col < width; tile_col += blockDim.x) {
        op.flush_col(pad, group, tile_begin + tile_col, tile_col);
    }
}

// Each warp consumes exactly the prefix before the first column in a later
// tile. On unsorted input, a subsequent slice can include earlier columns.
// Send those entries straight to the output, without a flag, host sync or
// restart. In particular, never count a low lane after a high lane twice.
template <typename IdxT, typename Op>
__device__ inline long long sweep_slice(const IdxT* indices, long long pos,
                                        long long end, int lo, int hi,
                                        int group, const Op& op, char* pad) {
    const int lane = threadIdx.x % WARP;
    while (pos < end) {
        const long long q = pos + lane;
        const IdxT col = q < end ? indices[q] : hi;
        const unsigned past = __ballot_sync(0xffffffffu, col >= hi);
        const int stop = __clz(__brev(past));
        if (lane < stop) {
            if (col >= lo)
                op.add(pad, q, static_cast<int>(col) - lo);
            else if (col >= 0)
                op.add_global(q, static_cast<int>(col), group);
        }
        if (past) return pos + stop;
        pos += WARP;
    }
    return end;
}

template <int Threads, typename IdxT, typename Op>
__global__ void __launch_bounds__(Threads, 1024 / Threads)
    tile_sweep_kernel(const IdxT* __restrict__ indptr,
                      const IdxT* __restrict__ indices, RowGroups groups, Op op,
                      int n_rows, int n_cols, long long nnz, int rows_per_block,
                      bool rescan) {
    extern __shared__ __align__(16) char pad[];
    auto* bookmarks = reinterpret_cast<long long*>(
        pad + pad_bytes(op.tile_size, Op::bytes_per_col));
    const BlockRows rows = block_rows(groups, rows_per_block, n_rows);
    if (rows.first >= rows.last) return;
    const int lane = threadIdx.x % WARP;
    const int warp = threadIdx.x / WARP;

    for (int lo = 0; lo < n_cols;) {
        const int width = min(op.tile_size, n_cols - lo);
        const int hi = lo + width;
        zero_tile(op, pad, lo, width);
        __syncthreads();
        for (int i = warp; i < rows.last - rows.first; i += Threads / WARP) {
            const int row =
                groups.order ? groups.order[rows.first + i] : rows.first + i;
            if (!op.row_active(row)) continue;
            const long long end = indptr[row + 1];
            const long long start =
                (rescan || lo == 0) ? indptr[row] : bookmarks[i];
            // Check the full interval before adding a lane to a 64-bit offset.
            if (start < 0 || start >= end || end > nnz) {
                if (lane == 0 && !rescan && lo == 0 && hi < n_cols)
                    bookmarks[i] = -1;
                continue;
            }
            if (rescan || op.tile_size == n_cols) {
                for (long long q = start + lane; q < end; q += WARP) {
                    const IdxT col = indices[q];
                    if (col >= lo && col < hi)
                        op.add(pad, q, static_cast<int>(col) - lo);
                }
            } else {
                const long long next = sweep_slice(indices, start, end, lo, hi,
                                                   rows.group, op, pad);
                if (lane == 0 && hi < n_cols) bookmarks[i] = next;
            }
        }
        __syncthreads();
        flush_tile(op, pad, lo, width, rows.group);
        lo = hi;
        if (lo < n_cols) __syncthreads();
    }
}

template <int Threads, typename IdxT, typename Op>
inline void launch_tiles(const IdxT* indptr, const IdxT* indices, Op op,
                         int n_rows, int n_cols, long long nnz, bool rescan,
                         cudaStream_t stream, const TilePlan& plan,
                         RowGroups groups = {}) {
    op.tile_size = plan.tile_size;
    const int n_blocks = groups.count
                             ? n_rows / plan.rows_per_block + groups.count
                             : (n_rows - 1) / plan.rows_per_block + 1;
    opt_in_dynamic_smem(tile_sweep_kernel<Threads, IdxT, Op>, plan.smem_bytes,
                        "cudaFuncSetAttribute(tile_sweep_kernel)");
    tile_sweep_kernel<Threads, IdxT, Op>
        <<<n_blocks, Threads, plan.smem_bytes, stream>>>(
            indptr, indices, groups, op, n_rows, n_cols, nnz,
            plan.rows_per_block, rescan);
    CUDA_CHECK_LAST_ERROR(tile_sweep_kernel);
}

// A single tile needs no row metadata.
// Assign consecutive entries to the whole block instead of one row per warp,
// so empty and very long rows do not skew the work distribution.
template <typename IdxT, typename Op>
__global__ void __launch_bounds__(FLAT_TILE_THREADS)
    flat_tile_kernel(const IdxT* indices, Op op, long long nnz, int n_cols) {
    extern __shared__ __align__(16) char pad[];
    zero_tile(op, pad, 0, n_cols);
    __syncthreads();
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         q < nnz; q += stride) {
        const IdxT col = indices[q];
        if (col >= 0 && col < n_cols) op.add(pad, q, static_cast<int>(col));
    }
    __syncthreads();
    flush_tile(op, pad, 0, n_cols, 0);
}

template <typename IdxT, typename Op>
__global__ void atomic_per_nonzero_kernel(const IdxT* __restrict__ indices,
                                          Op op, long long nnz, int n_cols) {
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         q < nnz; q += stride) {
        const IdxT col = indices[q];
        if (col >= 0 && col < n_cols)
            op.add_global(q, static_cast<int>(col), 0);
    }
}

template <typename IdxT, typename Op>
void minor_reduce_flat(const IdxT* indices, Op op, long long nnz,
                       cudaStream_t stream, int n_cols) {
    if (nnz <= 0) return;
    atomic_per_nonzero_kernel<IdxT, Op>
        <<<strided_grid(nnz, ATOMIC_BLOCK_THREADS), ATOMIC_BLOCK_THREADS, 0,
           stream>>>(indices, op, nnz, n_cols);
    CUDA_CHECK_LAST_ERROR(atomic_per_nonzero_kernel);
}

template <typename IdxT, typename Op>
__global__ void atomic_per_row_kernel(const IdxT* __restrict__ indptr,
                                      const IdxT* __restrict__ indices, Op op,
                                      int n_rows, int n_cols, long long nnz,
                                      const int* cats, const bool* mask,
                                      int n_groups, RowGroups groups) {
    const int i =
        blockIdx.x * (ATOMIC_BLOCK_THREADS / WARP) + threadIdx.x / WARP;
    if (i >= (groups.order ? groups.offsets[n_groups] : n_rows)) return;
    const int row = groups.order ? groups.order[i] : i;
    if (!op.row_active(row) || (mask && !mask[row])) return;
    const int group = cats ? cats[row] : 0;
    if (group < 0 || group >= n_groups) return;
    const long long start = indptr[row];
    const long long end = indptr[row + 1];
    if (start < 0 || start > end || end > nnz) return;
    for (long long q = start + threadIdx.x % WARP; q < end; q += WARP) {
        const IdxT col = indices[q];
        if (col >= 0 && col < n_cols)
            op.add_global(q, static_cast<int>(col), group);
    }
}

template <typename IdxT, typename Op>
inline void launch_atomic_rows(const IdxT* indptr, const IdxT* indices, Op op,
                               int n_rows, int n_cols, long long nnz,
                               cudaStream_t stream, const int* cats = nullptr,
                               const bool* mask = nullptr, int n_groups = 1,
                               RowGroups groups = {}) {
    atomic_per_row_kernel<<<strided_grid((long long)n_rows * WARP,
                                         ATOMIC_BLOCK_THREADS),
                            ATOMIC_BLOCK_THREADS, 0, stream>>>(
        indptr, indices, op, n_rows, n_cols, nnz, cats, mask, n_groups, groups);
    CUDA_CHECK_LAST_ERROR(atomic_per_row_kernel);
}

template <typename IdxT, typename Op>
void minor_reduce(const IdxT* indptr, const IdxT* indices, Op op, int n_rows,
                  int n_cols, long long nnz, bool assume_unsorted,
                  cudaStream_t stream) {
    if (n_rows <= 0 || n_cols <= 0 || nnz <= 0) return;
    const TilePlan plan = plan_tiles(nnz, n_rows, n_cols, Op::bytes_per_col);
    if (plan.use_tiled &&
        (!assume_unsorted || plan.n_tiles <= SWEEP_MAX_RESCAN_TILES)) {
        if constexpr (!Op::needs_rows) {
            if (plan.n_tiles == 1) {
                op.tile_size = plan.tile_size;
                const int blocks = std::min<long long>(
                    device_smem_limits().n_sms * 2,
                    (nnz - 1) / (2 * FLAT_TILE_THREADS) + 1);
                const size_t bytes = pad_bytes(op.tile_size, Op::bytes_per_col);
                opt_in_dynamic_smem(flat_tile_kernel<IdxT, Op>, bytes,
                                    "cudaFuncSetAttribute(flat_tile_kernel)");
                flat_tile_kernel<<<blocks, FLAT_TILE_THREADS, bytes, stream>>>(
                    indices, op, nnz, n_cols);
                CUDA_CHECK_LAST_ERROR(flat_tile_kernel);
                return;
            }
        }
        launch_tiles<SWEEP_THREADS>(indptr, indices, op, n_rows, n_cols, nnz,
                                    assume_unsorted, stream, plan);
    } else if constexpr (Op::needs_rows) {
        launch_atomic_rows(indptr, indices, op, n_rows, n_cols, nnz, stream);
    } else {
        minor_reduce_flat(indices, op, nnz, stream, n_cols);
    }
}

// ---- major-axis companion --------------------------------------------------

/// Per compressed row: the sum (optionally over masked columns only) and the
/// detection count. Warp per row, no atomics.
template <typename T, typename IdxT>
__global__ void row_reduce_kernel(
    const IdxT* __restrict__ indptr, const IdxT* __restrict__ indices,
    const T* __restrict__ data, const bool* __restrict__ col_mask,
    T* __restrict__ sums, int* __restrict__ counts, int n_rows, long long nnz,
    bool positive_only, int mask_size) {
    const int lane = threadIdx.x % WARP;
    const int row =
        blockIdx.x * (ATOMIC_BLOCK_THREADS / WARP) + threadIdx.x / WARP;
    if (row >= n_rows) return;
    const long long start = indptr[row];
    const long long end = indptr[row + 1];
    if (start < 0 || start > end || end > nnz) return;
    double acc = 0.0;
    int cnt = 0;
    for (long long q = start + lane; q < end; q += WARP) {
        if (col_mask && (indices[q] < 0 || indices[q] >= mask_size ||
                         !col_mask[indices[q]]))
            continue;
        const T v = data[q];
        acc += static_cast<double>(v);
        if (counts) cnt += positive_only ? v > T(0) : v != T(0);
    }
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (counts) cnt += __shfl_down_sync(0xffffffffu, cnt, o);
    }
    if (lane == 0) {
        sums[row] = static_cast<T>(acc);
        if (counts) counts[row] = cnt;
    }
}

template <typename T, typename IdxT>
inline void row_reduce(const IdxT* indptr, const IdxT* indices, const T* data,
                       const bool* col_mask, T* sums, int* counts, int n_rows,
                       long long nnz, cudaStream_t stream,
                       bool positive_only = false, int mask_size = 0) {
    if (n_rows <= 0) return;
    row_reduce_kernel<T, IdxT>
        <<<strided_grid((long long)n_rows * WARP, ATOMIC_BLOCK_THREADS),
           ATOMIC_BLOCK_THREADS, 0, stream>>>(indptr, indices, data, col_mask,
                                              sums, counts, n_rows, nnz,
                                              positive_only, mask_size);
    CUDA_CHECK_LAST_ERROR(row_reduce_kernel);
}

// ---- Ops shared by several modules -----------------------------------------

/// Sum of values per column, optionally restricted to active rows.
template <typename T>
struct MinorSumOp {
    const T* data;
    T* out;
    const bool* row_mask;  // nullable
    int tile_size;
    static constexpr size_t bytes_per_col = sizeof(double);
    static constexpr bool needs_rows = true;
    __device__ bool row_active(int row) const {
        return row_mask == nullptr || row_mask[row];
    }
    __device__ void zero_col(char* pad, int tile_col, int) const {
        reinterpret_cast<double*>(pad)[tile_col] = 0.0;
    }
    __device__ void add(char* pad, long long nnz_pos, int tile_col) const {
        atomicAdd(&reinterpret_cast<double*>(pad)[tile_col],
                  static_cast<double>(data[nnz_pos]));
    }
    __device__ void flush_col(const char* pad, int, int col,
                              int tile_col) const {
        const double s = reinterpret_cast<const double*>(pad)[tile_col];
        if (s != 0.0) atomicAdd(&out[col], static_cast<T>(s));
    }
    __device__ void add_global(long long nnz_pos, int col, int) const {
        atomicAdd(&out[col], data[nnz_pos]);
    }
};

/// Number of stored entries per column.
struct MinorCountOp {
    int* out;
    int tile_size;
    static constexpr size_t bytes_per_col = sizeof(int);
    static constexpr bool needs_rows = false;
    __device__ bool row_active(int) const {
        return true;
    }
    __device__ void zero_col(char* pad, int tile_col, int) const {
        reinterpret_cast<int*>(pad)[tile_col] = 0;
    }
    __device__ void add(char* pad, long long, int tile_col) const {
        atomicAdd(&reinterpret_cast<int*>(pad)[tile_col], 1);
    }
    __device__ void flush_col(const char* pad, int, int col,
                              int tile_col) const {
        const int c = reinterpret_cast<const int*>(pad)[tile_col];
        if (c != 0) atomicAdd(&out[col], c);
    }
    __device__ void add_global(long long, int col, int) const {
        atomicAdd(&out[col], 1);
    }
};

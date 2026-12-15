#pragma once

#include "minor_tiles.cuh"
#include "rmm_scratch.h"

// Counting sort for dense group IDs. The two passes use the same predicate
// so masked and missing categories never occupy a slot in the permutation.
template <bool Scatter>
__global__ void group_rows_kernel(const int* cats, const bool* mask, int n_rows,
                                  int n_groups, int* cursor, int* order) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows || (mask && !mask[row])) return;
    const int group = cats[row];
    if (group < 0 || group >= n_groups) return;
    const int pos = atomicAdd(&cursor[group], 1);
    if constexpr (Scatter) order[pos] = row;
}

// Only small group counts use the tiled path.
static __global__ void group_offsets_kernel(int* cursor, int* offsets,
                                            int n_groups) {
    int pos = 0;
    for (int g = 0; g < n_groups; ++g) {
        const int count = cursor[g];
        cursor[g] = offsets[g] = pos;
        pos += count;
    }
    offsets[n_groups] = pos;
}

template <typename IdxT, typename Op>
void grouped_minor_reduce(const IdxT* indptr, const IdxT* indices, Op op,
                          int n_rows, int n_cols, long long nnz,
                          bool assume_unsorted, cudaStream_t stream,
                          const int* cats, const bool* mask, int n_groups) {
    if (!n_rows || !n_cols || !nnz || !n_groups) return;

    // On small inputs the grouping overhead outweighs better output locality.
    if (n_groups > 256 || nnz < 262144) {
        launch_atomic_rows(indptr, indices, op, n_rows, n_cols, nnz, stream,
                           cats, mask, n_groups);
        return;
    }

    const TilePlan plan =
        plan_tiles(nnz, n_rows, n_cols, Op::bytes_per_col, n_groups);
    RmmScratchPool pool;
    int *cursor, *offsets, *order;
    pool.alloc_all(cursor, n_groups, offsets, n_groups + 1, order, n_rows);
    // The allocator can recycle scratch as soon as the binding returns.
    // Finish the stream before freeing it, including on launch errors.
    struct SyncOnError {
        cudaStream_t stream;
        bool armed = true;
        ~SyncOnError() {
            if (armed) cudaStreamSynchronize(stream);
        }
    };
    nb::gil_scoped_release release;
    SyncOnError guard{stream};
    cuda_check(
        cudaMemsetAsync(cursor, 0, (size_t)n_groups * sizeof(int), stream),
        "clear group counts");
    const auto blocks = strided_grid(n_rows, ATOMIC_BLOCK_THREADS);
    group_rows_kernel<false><<<blocks, ATOMIC_BLOCK_THREADS, 0, stream>>>(
        cats, mask, n_rows, n_groups, cursor, nullptr);
    CUDA_CHECK_LAST_ERROR(group_rows_kernel);
    group_offsets_kernel<<<1, 1, 0, stream>>>(cursor, offsets, n_groups);
    CUDA_CHECK_LAST_ERROR(group_offsets_kernel);
    group_rows_kernel<true><<<blocks, ATOMIC_BLOCK_THREADS, 0, stream>>>(
        cats, mask, n_rows, n_groups, cursor, order);
    CUDA_CHECK_LAST_ERROR(group_rows_kernel);

    const RowGroups groups{order, offsets, n_groups};
    if (plan.use_tiled &&
        (!assume_unsorted || plan.n_tiles <= SWEEP_MAX_RESCAN_TILES)) {
        launch_tiles<GROUPED_THREADS>(indptr, indices, op, n_rows, n_cols, nnz,
                                      assume_unsorted, stream, plan, groups);
    } else {
        launch_atomic_rows(indptr, indices, op, n_rows, n_cols, nnz, stream,
                           cats, nullptr, n_groups, groups);
    }
    cuda_check(cudaStreamSynchronize(stream), "wait for grouped reduction");
    guard.armed = false;
}

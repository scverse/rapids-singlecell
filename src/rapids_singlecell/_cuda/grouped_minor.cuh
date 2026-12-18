#pragma once
#include "nb_types.h"

// Grouped reductions provide a row permutation and contiguous offsets for
// each group. Group g starts at block floor(offset[g] / rows_per_block) + g.
// The extra block allows for a partial block at each group boundary.
struct RowGroups {
    const int* order = nullptr;
    const int* offsets = nullptr;
    int count = 0;
};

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

inline size_t group_workspace_size(int rows, int groups) {
    // Per-group cursors, offsets with an end sentinel, then the row order.
    return 2 * size_t(groups) + 1 + rows;
}

inline RowGroups group_rows(const int* cats, const bool* mask, int n_rows,
                            int n_groups, int* cursor, cudaStream_t stream) {
    int* offsets = cursor + n_groups;
    int* order = offsets + n_groups + 1;
    cuda_check(
        cudaMemsetAsync(cursor, 0, (size_t)n_groups * sizeof(int), stream),
        "clear group counts");
    const auto blocks = strided_grid(n_rows, 256);
    group_rows_kernel<false><<<blocks, 256, 0, stream>>>(
        cats, mask, n_rows, n_groups, cursor, nullptr);
    CUDA_CHECK_LAST_ERROR(group_rows_kernel);
    group_offsets_kernel<<<1, 1, 0, stream>>>(cursor, offsets, n_groups);
    CUDA_CHECK_LAST_ERROR(group_offsets_kernel);
    group_rows_kernel<true><<<blocks, 256, 0, stream>>>(
        cats, mask, n_rows, n_groups, cursor, order);
    CUDA_CHECK_LAST_ERROR(group_rows_kernel);

    return {order, offsets, n_groups};
}

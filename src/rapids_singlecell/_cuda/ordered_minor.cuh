#pragma once

#include <algorithm>
#include <memory>

#include "nb_types.h"
#include "rmm_scratch.h"

// Each key is a column (or group * n_cols + column). Always use the input
// position to break ties, including when a CSR row contains duplicate indices.
template <class Key>
cudaError_t minor_sort(void* scratch, size_t& bytes, Key*& keys, Key* other,
                       int*& order, int* alternate, int n, int bits,
                       cudaStream_t stream);

struct MinorRows {
    const int* groups = nullptr;
    const bool* mask = nullptr;
    int count = 1;
    __device__ int group(int row) const {
        return mask && !mask[row] ? -1 : groups ? groups[row] : 0;
    }
};

// Divide long rows among warps without changing any input positions.
constexpr int KEYS_PER_WARP = 256;

template <typename IdxT>
__device__ int minor_row_at(const IdxT* indptr, int first, int last,
                            long long pos) {
    while (first < last) {
        const int mid = first + (last - first) / 2;
        if (indptr[mid + 1] <= pos)
            first = mid + 1;
        else
            last = mid;
    }
    return first;
}

template <typename Key, typename IdxT, bool Rows>
__global__ void minor_keys_kernel(const IdxT* indptr, const IdxT* indices,
                                  int rows, int cols, long long nnz,
                                  MinorRows labels, long long offset, int n,
                                  Key* keys, int* order) {
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const Key invalid = Key(cols) * labels.count;
    if constexpr (!Rows) {
        if (tid >= n) return;
        auto col = indices[offset + tid];
        keys[tid] = col >= 0 && col < cols ? Key(col) : invalid;
        order[tid] = tid;
    } else {
        // Each warp owns consecutive positions in the chunk. A binary
        // search finds its first row even if it starts inside a long row.
        const long long start = offset + (tid / 32) * KEYS_PER_WARP;
        const long long stop = min(start + KEYS_PER_WARP, offset + n);
        if (start >= stop) return;
        const int first = minor_row_at(indptr, 0, rows, start);
        for (int row = first; row < rows; ++row) {
            const long long begin = indptr[row], end = indptr[row + 1];
            if (begin >= stop) break;
            // Do not strand one warp scanning a long gap of empty rows.
            if (begin == end && rows - row >= 32 && indptr[row + 32] == end) {
                row = minor_row_at(indptr, row + 32, rows, end) - 1;
                continue;
            }
            if (begin < 0 || begin >= end || end > nnz || end <= start)
                continue;
            const int group = labels.group(row);
            if (group < 0 || group >= labels.count) continue;
            const Key base = Key(group) * cols;
            for (long long p = max(begin, start) + tid % 32; p < min(end, stop);
                 p += 32) {
                auto col = indices[p];
                if (col >= 0 && col < cols) {
                    keys[p - offset] = base + Key(col);
                    order[p - offset] = int(p - offset);
                }
            }
        }
    }
}

template <typename Op>
__device__ double minor_summand(Op, double v) {
    return v;
}

template <int stride, typename Key, typename Op>
__device__ void reduce_minor_run(const Key* keys, const int* order, int n,
                                 long long offset, int cols, Op op, Key key,
                                 int start) {
    double sum = 0., sq = 0.;
    int count = 0;
    for (int p = start; p < n && keys[p] == key; p += stride) {
        const double v = op.value(offset + order[p], int(key % cols));
        sum += minor_summand(op, v);
        if constexpr (Op::squares) sq += __dmul_rn(v, v);
        if constexpr (Op::counts) count += op.count(v);
    }
#pragma unroll
    for (int delta = stride / 2; delta; delta >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, delta);
        if constexpr (Op::squares)
            sq += __shfl_down_sync(0xffffffff, sq, delta);
        if constexpr (Op::counts)
            count += __shfl_down_sync(0xffffffff, count, delta);
    }
    if (stride == 1 || threadIdx.x % 32 == 0) op.finish(key, sum, sq, count);
}

// A warp examines 32 sorted keys and owns every run that starts there.
// Each run has exactly one writer. Lanes consume it in fixed strides and
// merge their partial sums with a fixed binary tree.
template <typename Key, typename Op>
__global__ void minor_runs_kernel(const Key* keys, const int* order, int n,
                                  long long offset, Key invalid, int cols,
                                  Op op) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const Key k = i < n ? keys[i] : invalid;
    const bool first = k < invalid && (i == 0 || keys[i - 1] != k);
    // Sparse groups often have a single value. Handle short runs in
    // parallel without serializing up to 32 warp reductions.
    const bool short_run = first && (i + 8 >= n || keys[i + 8] != k);
    if (short_run) reduce_minor_run<1>(keys, order, n, offset, cols, op, k, i);
    unsigned heads = __ballot_sync(0xffffffff, first && !short_run);
    while (heads) {
        const int head = __ffs(heads) - 1;
        heads &= heads - 1;
        reduce_minor_run<32>(keys, order, n, offset, cols, op,
                             __shfl_sync(0xffffffff, k, head), i + head);
    }
}

// Only explicit and per-thread streams can be captured. Avoid a legacy
// stream query while another stream on this device is being captured.
inline bool minor_capturing(cudaStream_t stream) {
    if (!stream || stream == cudaStreamLegacy) return false;
    cudaStreamCaptureStatus state;
    cuda_check(cudaStreamIsCapturing(stream, &state), "query sparse capture");
    return state != cudaStreamCaptureStatusNone;
}

// Scratch must outlive the stream work even when a checked launch throws.
struct MinorSync {
    cudaStream_t stream;
    bool pending = true;
    ~MinorSync() {
        if (pending) cudaStreamSynchronize(stream);
    }
    void finish() {
        cuda_check(cudaStreamSynchronize(stream), "wait for sparse reduction");
        pending = false;
    }
    int read(const int* flag) {
        int status;
        cuda_check(cudaMemcpyAsync(&status, flag, sizeof(status),
                                   cudaMemcpyDeviceToHost, stream),
                   "read sparse reduction status");
        finish();
        return status;
    }
};

template <typename Key, typename IdxT, typename Op>
void ordered_minor(const IdxT* ptr, const IdxT* idx, Op op, int rows, int cols,
                   long long nnz, cudaStream_t stream, MinorRows labels,
                   bool capture) {
    const Key invalid = Key(cols) * labels.count;
    int bits = 1;
    while (((unsigned long long)invalid >> bits) != 0) ++bits;
    // The chunk size is fixed independently of allocator state and GPU model.
    constexpr int chunk = 1 << 22;
    const int capacity = (int)std::min<long long>(chunk, nnz);
    size_t bytes = 0;
    Key* keys = nullptr;
    int* pos = nullptr;
    cuda_check(minor_sort<Key>(nullptr, bytes, keys, nullptr, pos, nullptr,
                               capacity, bits, stream),
               "size sparse radix sort");

    // Keep each of the four sort arrays 256-byte aligned. In a capture,
    // the graph must own the workspace for every replay. Record matching
    // allocation and free nodes, including a free if a later launch throws.
    const size_t pitch = (capacity + 63) / 64 * 64;
    const size_t total = bytes + 2 * pitch * (sizeof(Key) + sizeof(int));
    RmmScratchPool pool(stream);
    const auto release_async = [stream](Key* p) { cudaFreeAsync(p, stream); };
    std::unique_ptr<Key, decltype(release_async)> graph(nullptr, release_async);
    Key* in;
    if (capture) {
        cuda_check(cudaMallocAsync(&in, total, stream), "allocate graph sort");
        graph.reset(in);
    } else {
        in = reinterpret_cast<Key*>(pool.alloc<char>(total));
    }
    Key* alt = in + pitch;
    auto* order = reinterpret_cast<int*>(alt + pitch);
    int* temp = order + pitch;
    void* scratch = temp + pitch;
    nb::gil_scoped_release release;
    MinorSync guard{stream, !capture};
    for (long long base = 0; base < nnz; base += capacity) {
        const int n = (int)std::min<long long>(capacity, nnz - base);
        keys = in;
        pos = order;
        const int grid = strided_grid(n, 256);
        if (labels.groups || labels.mask) {
            cuda_check(cudaMemsetAsync(keys, 0xff, n * sizeof(Key), stream),
                       "clear masked sparse keys");
            cuda_check(cudaMemsetAsync(pos, 0, n * sizeof(int), stream),
                       "clear masked sparse positions");
            constexpr int threads = 256;
            const unsigned blocks =
                strided_grid(n, threads / 32 * KEYS_PER_WARP);
            minor_keys_kernel<Key, IdxT, true><<<blocks, threads, 0, stream>>>(
                ptr, idx, rows, cols, nnz, labels, base, n, keys, pos);
        } else {
            minor_keys_kernel<Key, IdxT, false><<<grid, 256, 0, stream>>>(
                ptr, idx, rows, cols, nnz, labels, base, n, keys, pos);
        }
        CUDA_CHECK_LAST_ERROR(minor_keys_kernel);
        size_t available = bytes;
        cuda_check(minor_sort(scratch, available, keys, alt, pos, temp, n, bits,
                              stream),
                   "sort sparse keys");
        minor_runs_kernel<<<grid, 256, 0, stream>>>(keys, pos, n, base, invalid,
                                                    cols, op);
        CUDA_CHECK_LAST_ERROR(minor_runs_kernel);
    }
    if (capture)
        cuda_check(cudaFreeAsync(graph.release(), stream), "free graph sort");
    else
        guard.finish();
}

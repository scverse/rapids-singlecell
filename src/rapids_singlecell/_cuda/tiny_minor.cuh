#pragma once

#include "ordered_minor.cuh"
#include "packed_minor.cuh"

constexpr int TINY_FLAT_COLS = 64;
inline bool tiny_flat(int cols, long long nnz) {
    return nnz && nnz <= 8192 && cols >= 32 && cols <= 1024;
}

// One lane per column. Broadcast only entries for this warp's slice, in
// input order. This also handles arbitrary duplicates and extreme values.
template <bool Grouped, typename IdxT, typename Op>
__device__ void replay_minor(const IdxT* ptr, const IdxT* idx, Op op, int rows,
                             int cols, int nnz, MinorRows labels, int lo) {
    constexpr unsigned full = 0xffffffffu;
    const int lane = threadIdx.x % 32;
    const int first = lo + threadIdx.x - lane;
    if (first >= cols) return;
    const int group = blockIdx.y;
    double sum = 0., sq = 0.;
    int n = 0;
    for (int r = 0; r < (Grouped ? rows : 1); r += 32) {
        const int row = r + lane;
        bool active = lane == 0;
        if constexpr (Grouped)
            active = row < rows && labels.groups[row] == group &&
                     (!labels.mask || labels.mask[row]);
        for (unsigned members = __ballot_sync(full, active); members;
             members &= members - 1) {
            const int j = r + __ffs(members) - 1;
            const IdxT start = Grouped ? ptr[j] : 0,
                       end = Grouped ? ptr[j + 1] : nnz;
            if (start < 0 || start >= end || end > nnz) continue;
            for (int p = int(start); p < end; p += 32) {
                const IdxT col = p + lane < end ? idx[p + lane] : -1;
                const bool valid = col >= first && col < min(first + 32, cols);
                for (unsigned bits = __ballot_sync(full, valid); bits;
                     bits &= bits - 1) {
                    const int src = __ffs(bits) - 1;
                    if (__shfl_sync(full, int(col), src) != first + lane)
                        continue;
                    const double v = op.value(p + src, first + lane);
                    sum += minor_summand(op, v);
                    if constexpr (Op::squares) sq += __dmul_rn(v, v);
                    if constexpr (Op::counts) n += op.count(v);
                }
            }
        }
    }
    if (first + lane < cols) op.finish(group * cols + first + lane, sum, sq, n);
}

// Each block owns a small slice of a single group. On small inputs it is
// cheaper to reread the indices than to allocate and synchronize scratch.
template <bool Grouped, int width, typename IdxT, typename Op>
__device__ __forceinline__ void tiny_minor(const IdxT* ptr, const IdxT* idx,
                                           Op op, int rows, int cols, int nnz,
                                           MinorRows labels) {
    const int group = blockIdx.y;
    const int lo = blockIdx.x * width;
    const int hi = min(lo + width, cols);
    const int tid = threadIdx.x;
    __shared__ int sums[width], squares[width], counts[width];
    __shared__ PackedSum frac[width * (Op::squares ? 2 : 1)];
    if (tid < width) {
        sums[tid] = 0;
        frac[tid] = 0;
        if constexpr (Op::squares) {
            squares[tid] = 0;
            frac[width + tid] = 0;
        }
        if constexpr (Op::counts) counts[tid] = 0;
    }
    if constexpr (!Grouped) __syncthreads();
    bool retry = false;
    using Value = decltype(op.value(0, 0));
    // With at most 2^17 values per key, even the sum of squares is
    // below INT_MAX. Fractional wraps contribute units of 512.
    const auto add = [&](int i, Value v) {
        if (!(v >= -127 && v <= 127)) {
            retry = true;
            return;
        }
        const int x = int(v);
        if (x == v) {
            atomicAdd(sums + i, x);
            if constexpr (Op::squares) atomicAdd(squares + i, x * x);
        } else {
            unsigned whole;
            if (v < 0 || !minor_fraction(v, frac + i, whole)) {
                retry = true;
                return;
            }
            if (whole) atomicAdd(sums + i, int(whole));
            if constexpr (Op::squares) {
                if (!minor_fraction(__dmul_rn(v, v), frac + width + i, whole)) {
                    retry = true;
                    return;
                }
                if (whole) atomicAdd(squares + i, int(whole));
            }
        }
        if constexpr (Op::counts)
            if (op.count(v)) atomicAdd(counts + i, 1);
    };
    if constexpr (Grouped) {
        // A warp can consume any member of the group because the shared
        // totals are exact. The fallback always visits the original CSR.
        __shared__ int2 segments[2048];
        __shared__ int size;
        if (tid == 0) size = 0;
        __syncthreads();
        for (int row = tid; row < rows; row += blockDim.x) {
            const IdxT start = ptr[row], end = ptr[row + 1];
            // Non-monotone pointers can violate the bound on terms per bin.
            if (start > end) retry = true;
            if (start >= 0 && start < end && end <= nnz &&
                labels.groups[row] == group &&
                (!labels.mask || labels.mask[row])) {
                const int slot = atomicAdd(&size, 1);
                segments[slot] = make_int2(int(start), int(end));
            }
        }
        __syncthreads();
        for (int i = tid / 32; i < size; i += blockDim.x / 32) {
            const int2 seg = segments[i];
            for (int p = seg.x + tid % 32; p < seg.y; p += 32) {
                const IdxT col = idx[p];
                if (col >= lo && col < hi)
                    add(int(col) - lo, op.value(p, int(col)));
            }
        }
    } else {
        // Prefetch up to eight entries per lane so the loads can overlap.
        int columns[8];
        Value values[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int p = tid + i * 1024;
            const IdxT col = p < nnz ? idx[p] : -1;
            columns[i] = col >= 0 && col < cols ? int(col) : -1;
            values[i] = p < nnz ? op.value(p, max(0, columns[i])) : 0;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (columns[i] >= lo && columns[i] < hi)
                add(columns[i] - lo, values[i]);
        }
    }

    if (__syncthreads_or(retry)) {
        if (tid < width)
            replay_minor<Grouped>(ptr, idx, op, rows, cols, nnz, labels, lo);
    } else if (lo + tid < hi) {
        const int whole = sums[tid];
        const PackedSum low = frac[tid],
                        sq = Op::squares ? frac[width + tid] : 0;
        const int high = Op::squares ? squares[tid] : 0,
                  n = Op::counts ? counts[tid] : 0;
        if (!low && !sq)
            op.finish(group * cols + lo + tid, whole, high, n);
        else
            finish_minor(op, group * cols + lo + tid, max(whole, 0), high, n,
                         max(-whole, 0), low, sq);
    }
}

template <bool Grouped, int width, typename IdxT, typename Op>
__global__ void __launch_bounds__(1024)
    tiny_minor_kernel(const IdxT* ptr, const IdxT* idx, Op op, int rows,
                      int cols, int nnz, MinorRows labels) {
    tiny_minor<Grouped, width>(ptr, idx, op, rows, cols, nnz, labels);
}

template <bool Grouped, typename IdxT, typename Op>
void launch_tiny_minor(const IdxT* ptr, const IdxT* idx, Op op, int rows,
                       int cols, int nnz, MinorRows labels,
                       cudaStream_t stream) {
    constexpr int width = Grouped ? 512 : TINY_FLAT_COLS;
    if constexpr (Grouped) {
        if (labels.count <= 2) {
            dim3 grid((cols + 63) / 64, labels.count);
            tiny_minor_kernel<true, 64><<<grid, 1024, 0, stream>>>(
                ptr, idx, op, rows, cols, nnz, labels);
            CUDA_CHECK_LAST_ERROR(tiny_minor_kernel);
            return;
        }
    }
    dim3 grid((cols + width - 1) / width, labels.count);
    tiny_minor_kernel<Grouped, width>
        <<<grid, 1024, 0, stream>>>(ptr, idx, op, rows, cols, nnz, labels);
    CUDA_CHECK_LAST_ERROR(tiny_minor_kernel);
}

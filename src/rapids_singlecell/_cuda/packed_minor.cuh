#pragma once
#include <cuda_runtime.h>

using PackedSum = unsigned long long;

// Sum nonnegative inputs and their rounded squares as fixed-point numbers
// with 32 whole and 64 fractional bits. The two whole parts share a single
// global atomic. Raw counts never touch the fractional accumulators.
// Integer additions commute, including carries. A failed conversion or
// overflow discards all scratch before any output is updated.
template <typename Op>
struct PackedMinor {
    Op op;
    PackedSum* sums;
    unsigned* counts;
    PackedSum* remainder;
    size_t size;
    int* invalid;
    int cols;

    int tile_size = 0;
    size_t base = 0;
    int begin = 0;
    __device__ void start_tile(int group, int lo) {
        begin = lo;
        base = size_t(group) * cols + lo;
    }
    static constexpr bool extra = Op::squares && Op::counts;
    static constexpr size_t bytes_per_col = (extra ? 3 : 2) * sizeof(unsigned);
    __device__ void reject() const {
        // Negative or nonfinite inputs can invalidate every lane. One
        // signal per active warp avoids hammering the same global word.
        const unsigned lanes = __activemask();
        if (threadIdx.x % 32 == __ffs(lanes) - 1) atomicExch(invalid, 1);
    }
    __device__ void zero_col(char* pad, int i, int) const {
        auto* p = reinterpret_cast<unsigned*>(pad);
        p[i] = p[tile_size + i] = 0;
        if constexpr (extra) p[2 * tile_size + i] = 0;
    }
    // Accumulate the fractional part as a binary fraction in [0,2^64).
    // An overflow contributes one to the whole part. Require a lossless
    // conversion so very small values take the ordered FP64 path.
    __device__ bool fraction(double v, size_t key, unsigned& whole) const {
        whole = static_cast<unsigned>(v);
        const double scaled = (v - whole) * 0x1p64;
        const PackedSum bits = __double2ull_rz(scaled);
        if (double(bits) != scaled) return false;
        const PackedSum old = atomicAdd(remainder + key, bits);
        whole += old + bits < old;
        return true;
    }
    __device__ bool convert(long long q, int col, size_t key, unsigned& value,
                            unsigned& high, bool& nonzero) const {
        const auto v = op.value(q, col);
        if (!(v >= 0 && v <= 65535)) return false;
        value = static_cast<unsigned>(v);
        nonzero = v != 0;
        if constexpr (Op::squares)
            high = value * value;
        else if constexpr (Op::counts)
            high = op.count(v);
        else
            high = 0;
        if (v == value) return true;
        if (!fraction(v, key, value)) return false;
        if constexpr (Op::squares)
            return fraction(__dmul_rn(v, v), size + key, high);
        return true;
    }
    __device__ void add(char* pad, long long q, int i) const {
        unsigned v, hi;
        bool nz;
        if (!convert(q, begin + i, base + i, v, hi, nz)) {
            reject();
            return;
        }
        auto* p = reinterpret_cast<unsigned*>(pad);
        unsigned a = atomicAdd(p + i, v);
        unsigned b = atomicAdd(p + tile_size + i, hi);
        if (a + v < a || b + hi < b) atomicExch(invalid, 1);
        if constexpr (extra)
            if (nz) atomicAdd(p + 2 * tile_size + i, 1u);
    }
    __device__ void merge(size_t key, unsigned v, unsigned hi,
                          unsigned count) const {
        const PackedSum addend = (PackedSum(hi) << 32) | v;
        const PackedSum prev = atomicAdd(sums + key, addend);
        if constexpr (extra)
            if (count) atomicAdd(counts + key, count);
        const PackedSum next = prev + addend;
        if (next < prev || unsigned(next) < unsigned(prev))
            atomicExch(invalid, 1);
    }
    __device__ void flush_col(const char* pad, int group, int col,
                              int i) const {
        auto* p = reinterpret_cast<const unsigned*>(pad);
        const unsigned v = p[i], hi = p[tile_size + i];
        if (v || hi || (extra && p[2 * tile_size + i]))
            merge(size_t(group) * cols + col, v, hi,
                  extra ? p[2 * tile_size + i] : 0);
    }
    __device__ void add_global(long long q, int col, int group) const {
        unsigned v, hi;
        bool nz;
        if (convert(q, col, size_t(group) * cols + col, v, hi, nz))
            merge(size_t(group) * cols + col, v, hi, nz);
        else
            reject();
    }
};
template <typename Op>
__global__ void finish_packed_kernel(PackedMinor<Op> op, size_t size) {
    if (*op.invalid) return;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const PackedSum v = op.sums[i];
    const unsigned high = v >> 32;
    unsigned count = Op::counts ? high : 0;
    if constexpr (Op::counts && Op::squares) count = op.counts[i];
    const double sum = unsigned(v) + double(op.remainder[i]) * 0x1p-64;
    double sq = 0.;
    if constexpr (Op::squares)
        sq = high + double(op.remainder[size + i]) * 0x1p-64;
    if (sum || sq || count) op.op.finish(i, sum, sq, count);
}

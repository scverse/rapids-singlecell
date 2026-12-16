#pragma once
#include <cuda_runtime.h>

#include "wide_moments.cuh"

__device__ inline bool minor_fraction(double v, PackedSum* remainder,
                                      unsigned& whole) {
    // For [2^-3, 2^9), place the significand directly in the
    // 55-bit fractional format. The exponent bias is 1023.
    const PackedSum raw = __double_as_longlong(v);
    const unsigned shift = unsigned(raw >> 52) - (1023 - 3);
    PackedSum bits;
    if (shift < 12) {
        whole = 0;
        bits = ((raw & ((1ull << 52) - 1)) | (1ull << 52)) << shift;
    } else {
        whole = unsigned(v) & ~511u;
        const double scaled = (v - whole) * 0x1p55;
        bits = __double2ull_rz(scaled);
        if (double(bits) != scaled) return false;
    }
    const PackedSum old = atomicAdd(remainder, bits);
    if (old + bits < old) whole += 512;
    return true;
}

// Keep a pair of integer totals in one atomic word. Fractional entries
// use separate fixed-point words. A carry transfers 512 units to the
// integer totals. Track negative magnitudes separately so cancellation
// cannot make overflow detection depend on the order of the updates.
template <typename Op>
struct PackedMinor {
    Op op;
    PackedSum* sums;
    unsigned* counts;
    unsigned* negatives;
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
        // Out-of-range inputs can invalidate every lane. One
        // signal per active warp avoids hammering the same global word.
        const unsigned lanes = __activemask();
        if (threadIdx.x % 32 == __ffs(lanes) - 1) atomicExch(invalid, 1);
    }
    __device__ void zero_col(char* pad, int i, int) const {
        auto* p = reinterpret_cast<unsigned*>(pad);
        p[i] = p[tile_size + i] = 0;
        if constexpr (extra) p[2 * tile_size + i] = 0;
    }
    __device__ bool convert(long long q, int col, size_t key, unsigned& value,
                            unsigned& high, bool& nonzero) const {
        const auto v = op.value(q, col);
        const auto x = static_cast<decltype(v)>(minor_summand(op, v));
        // Only a square needs to fit the 32-bit upper lane. QC can accept
        // larger counts directly, subject to the same checked additions.
        constexpr int limit = Op::squares ? 65535 : (1 << 24);
        if (!(x >= -65535 && x <= limit)) return false;
        const int integer = int(x);
        nonzero = v != 0;
        value = integer;
        if constexpr (Op::squares)
            high = value * value;
        else if constexpr (Op::counts)
            high = op.count(v);
        else
            high = 0;
        if (x != integer) {
            if (x < 0 || !minor_fraction(x, remainder + key, value))
                return false;
            if constexpr (Op::squares)
                return minor_fraction(__dmul_rn(x, x), remainder + size + key,
                                      high);
        } else if (integer < 0) {
            const unsigned n = -integer;
            const unsigned old = atomicAdd(negatives + key, n);
            if (old + n < old) return false;
            value = 0;
        }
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
        if (!v && !hi && !(extra && nz)) return;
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
        // Count outputs are signed even when the CSR has 64-bit offsets.
        const bool count_overflow = Op::counts && !Op::squares && (next >> 63);
        if (count_overflow || next < prev || unsigned(next) < unsigned(prev))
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
        if (!convert(q, col, size_t(group) * cols + col, v, hi, nz)) {
            reject();
            return;
        }
        if (v || hi)
            merge(size_t(group) * cols + col, v, hi, nz);
        else if constexpr (extra) {
            if (nz) atomicAdd(counts + size_t(group) * cols + col, 1u);
        }
    }
};
template <typename Op>
__device__ void finish_minor(Op op, size_t i, unsigned v, unsigned high,
                             unsigned count, unsigned negative, PackedSum low,
                             PackedSum frac) {
    // Combine the signed whole and the 55 fractional bits before
    // rounding. Converting either limb first can lose the tie breaker.
    const long long whole = (long long)v - negative;
    double sum = double(whole);
    if (low) {
        const PackedSum bits = (PackedSum(whole) << 55) + low;
        const int hi = int(whole >> 9) + (bits < low);
        sum = (hi < 0 ? -wide_square(-bits, -hi - (bits != 0))
                      : wide_square(bits, hi)) *
              0x1p-55;
    }
    double sq = 0.;
    if constexpr (Op::squares) {
        // Combine the whole and fractional words before rounding. Rounding
        // the fractional part first can erase a bit that breaks a tie.
        const PackedSum bits = (PackedSum(high) << 55) + frac;
        sq = wide_square(bits, (high >> 9) + (bits < frac)) * 0x1p-55;
    }
    if (sum || sq || count) op.finish(i, sum, sq, count);
}

template <typename Op>
__global__ void finish_packed_kernel(PackedMinor<Op> op, size_t size) {
    if (*op.invalid) return;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const PackedSum v = op.sums[i];
    const unsigned high = v >> 32;
    unsigned count = Op::counts ? high : 0;
    if constexpr (Op::counts && Op::squares) count = op.counts[i];
    finish_minor(op.op, i, unsigned(v), high, count, op.negatives[i],
                 op.remainder[i], Op::squares ? op.remainder[size + i] : 0);
}

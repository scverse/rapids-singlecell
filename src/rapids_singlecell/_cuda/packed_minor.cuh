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
        bits = moment_low<3>(v);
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
    unsigned* negatives;
    PackedSum* remainder;
    size_t size;
    int* invalid;
    int tile_size = 0;
    int begin = 0;
    static_assert(!(Op::squares && Op::counts));
    static constexpr int planes = 2;
    static constexpr size_t bytes_per_col = planes * sizeof(unsigned);
    __device__ void reject() const {
        // Out-of-range inputs can invalidate every lane. One
        // signal per active warp avoids hammering the same global word.
        const unsigned lanes = __activemask();
        if (threadIdx.x % 32 == __ffs(lanes) - 1) atomicExch(invalid, 1);
    }
    __device__ bool convert(long long q, int col, unsigned& value,
                            unsigned& high) const {
        const auto v = op.value(q, col);
        const auto x = static_cast<decltype(v)>(minor_summand(op, v));
        // Only a square needs to fit the 32-bit upper lane. QC can accept
        // larger counts directly, subject to the same checked additions.
        constexpr int limit = Op::squares ? 65535 : (1 << 24);
        if (!(x >= -65535 && x <= limit)) return false;
        const int integer = int(x);
        value = integer;
        if constexpr (Op::squares)
            high = value * value;
        else if constexpr (Op::counts)
            high = op.count(v);
        else
            high = 0;
        if (x != integer) {
            if (x < 0 || !minor_fraction(x, remainder + col, value))
                return false;
            if constexpr (Op::squares)
                return minor_fraction(__dmul_rn(x, x), remainder + size + col,
                                      high);
        } else if (integer < 0) {
            const unsigned n = -integer;
            const unsigned old = atomicAdd(negatives + col, n);
            if (old + n < old) return false;
            value = 0;
        }
        return true;
    }
    __device__ void add(char* pad, long long q, int i) const {
        unsigned v, hi;
        if (!convert(q, begin + i, v, hi)) {
            reject();
            return;
        }
        auto* p = reinterpret_cast<unsigned*>(pad);
        if (!v && !hi) return;
        unsigned a = atomicAdd(p + i, v);
        unsigned b = atomicAdd(p + tile_size + i, hi);
        if (a + v < a || b + hi < b) atomicExch(invalid, 1);
    }
    __device__ void merge(int col, unsigned v, unsigned hi) const {
        const PackedSum addend = (PackedSum(hi) << 32) | v;
        const PackedSum prev = atomicAdd(sums + col, addend);
        const PackedSum next = prev + addend;
        // Count outputs are signed even when the CSR has 64-bit offsets.
        const bool count_overflow = Op::counts && (next >> 63);
        if (count_overflow || next < prev || unsigned(next) < unsigned(prev))
            atomicExch(invalid, 1);
    }
    __device__ void flush_col(const char* pad, int col, int i) const {
        auto* p = reinterpret_cast<const unsigned*>(pad);
        const unsigned v = p[i], hi = p[tile_size + i];
        if (v || hi) merge(col, v, hi);
    }
    __device__ void add_global(long long q, int col) const {
        unsigned v, hi;
        if (!convert(q, col, v, hi)) {
            reject();
            return;
        }
        if (v || hi) merge(col, v, hi);
    }
};
// Round the combined signed whole and 55 fractional bits once. Rounding
// either part separately can lose the bit that breaks a tie.
__device__ inline double minor_total(long long whole, PackedSum fraction) {
    if (!fraction) return double(whole);
    const PackedSum low = (PackedSum(whole) << 55) + fraction;
    const long long high = (whole >> 9) + (low < fraction);
    return (high < 0 ? -wide_square(-low, -high - (low != 0))
                     : wide_square(low, high)) *
           0x1p-55;
}

template <typename Op>
__device__ void finish_minor(Op op, size_t i, long long whole, unsigned high,
                             unsigned count, PackedSum low, PackedSum frac) {
    const double sum = minor_total(whole, low);
    const double sq = Op::squares ? minor_total(high, frac) : 0.;
    if (sum || sq || count) op.finish(i, sum, sq, count);
}

template <typename Op>
__global__ void finish_packed_kernel(PackedMinor<Op> op, size_t size) {
    if (*op.invalid) return;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const PackedSum v = op.sums[i];
    const unsigned high = v >> 32;
    const unsigned count = Op::counts ? high : 0;
    finish_minor(op.op, i, (long long)unsigned(v) - op.negatives[i], high,
                 count, op.remainder[i],
                 Op::squares ? op.remainder[size + i] : 0);
}

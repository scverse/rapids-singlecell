#pragma once

#include <cuda_runtime.h>

using PackedSum = unsigned long long;

// Sample 64 stripes across the input, so an integer first row need not
// force a retry on normalized data. Launch one block of 256 threads on
// inputs with at least 65536 entries. The accumulator checks every value.
template <typename T>
__global__ void choose_moment_scale(const T* data, long long nnz, float* scale,
                                    int max_exponent) {
    const int tid = threadIdx.x;
    __shared__ int smallest, largest;
    if (!tid) {
        smallest = 0x7f800000;
        largest = 0;
    }
    bool integral = true;
    float low = 0x1p120f, high = 0.f;
#pragma unroll
    for (int stripe = tid / 32; stripe < 64; stripe += 8) {
        // Vary the starting column even for equal-length power-of-two rows.
        const int offset = ((stripe * 5) & 31) * 32;
        const T x = data[(nnz * stripe >> 6) + offset + tid % 32];
        integral &= x == trunc(double(x));
        const float mag = __double2float_rz(fabs(double(x)));
        if (mag > 0) low = fminf(low, mag);
        high = fmaxf(high, mag);
    }
    __syncthreads();
    atomicMin(&smallest, __float_as_int(low));
    atomicMax(&largest, __float_as_int(high));
    const bool counts = __syncthreads_and(integral);
    if (!tid) {
        // Aim for a minimum in [0.5, 2) with room for smaller unsampled
        // values. Cap the shift so the largest sample still fits. Q27
        // accumulators accept their upper bound, other formats exclude it.
        const int exponent = (smallest >> 23) - 127;
        const bool inclusive =
            max_exponent == 4 || max_exponent == 14 || max_exponent == 19;
        const int upper = ((largest - inclusive) >> 23) - 126;
        int target = -2 * ((exponent + 1) >> 1);
        // Fewer square carries for normalized counts above eight. With
        // a sampled minimum >= 1, reserve one bit for unsampled entries.
        if (max_exponent == 12 && exponent == 0 && upper > 3) target = -2;
        const int shift = max(-60, min(60, min(target, max_exponent - upper)));
        *scale = counts ? 0.f : __int_as_float((127 + shift) << 23);
    }
}

// Convert a 96-bit unsigned integer to double with a single rounding.
// Keep its leading 64 bits and fold any discarded bits into the low bit.
__device__ inline double wide_square(PackedSum low, unsigned high) {
    if (!high) return double(low);
    const int shift = 32 - __clz(high);
    const PackedSum top = (PackedSum(high) << (64 - shift)) | (low >> shift);
    const bool sticky = (low << (64 - shift)) != 0;
    return ldexp(double(top | sticky), shift);
}

// Low word of value * 2^(52 + Bias) for a positive normal double
// in [2^-Bias, 2^(64-Bias)). A left shift discards any whole upper words.
template <int Bias>
__device__ inline PackedSum moment_low(double value) {
    const PackedSum raw = __double_as_longlong(value);
    const unsigned shift = unsigned(raw >> 52) - (1023 - Bias);
    return ((raw & ((1ull << 52) - 1)) | (1ull << 52)) << shift;
}

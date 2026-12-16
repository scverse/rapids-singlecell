#pragma once

#include <cuda_runtime.h>

using PackedSum = unsigned long long;

// The first element is a hint only. Check every contribution before
// publishing any results, including when the hint suggests integer data.
__device__ inline float moment_scale(float first) {
    return first == truncf(first) ? 1.f : 0x1p27f;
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

#pragma once

#include <cuda_runtime.h>

#include "wide_moments.cuh"

// A block caches one column per slot. Collisions go straight to global
// memory. Only integer additions can be split this way: the winning
// column may differ between runs. Count wraps on both add and flush.
template <int Planes, int Slots = Planes == 1 ? 4096 : 2048>
struct MinorCache {
    static_assert(Slots > 0 && (Slots & (Slots - 1)) == 0);
    static_assert(Slots * (sizeof(int) + Planes * sizeof(PackedSum)) <=
                  48 * 1024);
    PackedSum values[Planes][Slots];
    int keys[Slots];

    __device__ void clear() {
        for (int i = threadIdx.x; i < Slots; i += blockDim.x) {
            keys[i] = -1;
#pragma unroll
            for (int j = 0; j < Planes; ++j) values[j][i] = 0;
        }
        __syncthreads();
    }

    __device__ int claim(int col) {
        const int slot = col & (Slots - 1);
        const int owner = atomicCAS(keys + slot, -1, col);
        return owner == -1 || owner == col ? slot : -1;
    }

    __device__ PackedSum add(int slot, int plane, PackedSum* global,
                             PackedSum value) {
        return slot < 0 ? atomicAdd(global, value)
                        : atomicAdd(&values[plane][slot], value);
    }

    template <class F>
    __device__ void flush(F merge) const {
        __syncthreads();
        for (int i = threadIdx.x; i < Slots; i += blockDim.x) {
            const int col = keys[i];
            if (col >= 0) merge(col, i);
        }
    }
};

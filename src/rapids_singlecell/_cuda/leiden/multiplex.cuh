#pragma once

#include "numerics.cuh"

namespace leiden {

__global__ void multiplex_segment_sum(const double* values, const i64* starts,
                                      double* out, const double* tiles,
                                      int tile, i64 groups, i64 entries) {
    const int lane = threadIdx.x % 32;
    for (i64 warp = (i64(blockIdx.x) * blockDim.x + threadIdx.x - lane);
         warp < groups; warp += i64(gridDim.x) * blockDim.x) {
        const i64 g = warp + lane;
        const i64 begin = g < groups ? starts[g] : entries;
        const i64 end = g + 1 < groups ? starts[g + 1] : entries;
        // Most edge groups contain only a few values. Neighboring lanes
        // read neighboring groups; longer groups share all lanes of the warp.
        if (g < groups && (begin < 0 || end < begin || end > entries)) {
            out[g] = NAN;
        } else if (g < groups && end - begin <= 16) {
            double sum = 0;
            for (i64 i = begin; i < end; ++i) sum += values[i];
            out[g] = sum;
        }
        unsigned pending =
            __ballot_sync(0xffffffffu, begin >= 0 && end <= entries &&
                                           end >= begin && end - begin > 16);
        while (pending) {
            const int leader = __ffs(pending) - 1;
            i64 first = __shfl_sync(0xffffffffu, begin, leader);
            const i64 last = __shfl_sync(0xffffffffu, end, leader);
            double sum = 0;
            if (tiles && last - first >= 2LL * tile) {
                const i64 first_tile = (first + tile - 1) / tile;
                const i64 last_tile = last / tile;
                for (i64 i = first + lane; i < first_tile * tile; i += 32)
                    sum += values[i];
                for (i64 i = first_tile + lane; i < last_tile; i += 32)
                    sum += tiles[i];
                first = last_tile * tile;
            }
            for (i64 i = first + lane; i < last; i += 32) sum += values[i];
            for (int offset = 16; offset; offset /= 2)
                sum += __shfl_down_sync(0xffffffffu, sum, offset);
            if (lane == 0) out[warp + leader] = sum;
            pending &= pending - 1;
        }
    }
}

__global__ void multiplex_widen(const float* values, i64 stride, double* out,
                                i64 n) {
    for (i64 i = i64(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += i64(gridDim.x) * blockDim.x)
        out[i] = static_cast<double>(values[i * stride]);
}

template <typename Device>
void register_multiplex(nb::module_& m) {
    using namespace nb::literals;
    m.def(
        "multiplex_segment_sum",
        [](gpu_array_c<const double, Device> values,
           gpu_array_c<const i64, Device> starts,
           gpu_array_c<double, Device> out,
           gpu_array_c<const double, Device> tiles, int tile,
           std::uintptr_t stream) {
            nb_require(tile > 0 && (tiles.size() == 0 ||
                                    tiles.size() == values.size() / tile),
                       "invalid reduction tile size");
            nb_require(starts.size() == out.size(),
                       "expected one sum per group");
            if (out.size()) {
                multiplex_segment_sum<<<strided_grid(out.size(), 128), 128, 0,
                                        (cudaStream_t)stream>>>(
                    values.data(), starts.data(), out.data(),
                    tiles.size() ? tiles.data() : nullptr, tile, out.size(),
                    values.size());
                CUDA_CHECK_LAST_ERROR(multiplex_segment_sum);
            }
        },
        "values"_a.noconvert(), "starts"_a.noconvert(), "out"_a.noconvert(),
        "tiles"_a.noconvert(), "tile"_a, "stream"_a);
    m.def(
        "multiplex_widen",
        [](nb::ndarray<const float, nb::ndim<1>> values,
           gpu_array_c<double, Device> out, std::uintptr_t stream) {
            nb_require(
                values.device_type() == nb::device::cuda::value ||
                    values.device_type() == nb::device::cuda_managed::value,
                "expected device weights");
            nb_require(values.size() == out.size(), "weight arrays must match");
            if (out.size()) {
                multiplex_widen<<<strided_grid(out.size(), 256), 256, 0,
                                  (cudaStream_t)stream>>>(
                    values.data(), values.stride(0), out.data(), out.size());
                CUDA_CHECK_LAST_ERROR(multiplex_widen);
            }
        },
        "values"_a.noconvert(), "out"_a.noconvert(), "stream"_a);
}
}  // namespace leiden

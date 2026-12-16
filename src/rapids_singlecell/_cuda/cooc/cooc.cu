#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <initializer_list>
#include "../nb_types.h"

#include "kernels_cooc.cuh"

constexpr size_t COOC_MIN_GRID_Y = 4;
constexpr size_t COOC_MAX_GRID_Y = 128;
constexpr size_t COOC_TARGET_BLOCKS = 65536;
constexpr size_t COOC_MAX_FULL_HIST_BINS = 768;

static constexpr size_t ceil_div(size_t a, size_t b) {
    return (a + b - 1) / b;
}

static constexpr bool fits_int(size_t value) {
    return value <= static_cast<size_t>(INT_MAX);
}

template <typename T>
static bool is_aligned(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) % alignof(T)) == 0;
}

template <typename Array>
static bool has_shape(const Array& array, std::initializer_list<size_t> shape) {
    return array.ndim() == shape.size() &&
           std::equal(shape.begin(), shape.end(), array.shape_ptr());
}

static size_t max_shared_memory_per_block() {
    static thread_local int cached_dev = -1;
    static thread_local size_t cached_smem = 0;
    int device = 0;
    cuda_check(cudaGetDevice(&device), "cudaGetDevice");
    if (device != cached_dev) {
        cached_smem = static_cast<size_t>(
            device_attribute(cudaDevAttrMaxSharedMemoryPerBlock));
        cached_dev = device;
    }
    return cached_smem;
}

template <typename Device>
void register_bindings(nb::module_& m) {
    m.def(
        "spatial_bounds",
        [](gpu_array_c<const float, Device> spatial,
           gpu_array_c<float, Device> lower, gpu_array_c<float, Device> upper,
           std::uintptr_t stream) {
            nb_require(spatial.ndim() == 2 && spatial.shape(0) > 0 &&
                           spatial.shape(1) == COOC_DIMS &&
                           fits_int(spatial.shape(0)) &&
                           has_shape(lower, {COOC_DIMS}) &&
                           has_shape(upper, {COOC_DIMS}),
                       "spatial_bounds: expected nonempty (cells, 2) "
                       "coordinates and bounds of shape (2,)");
            cooc_spatial_bounds<<<COOC_DIMS, COOC_KEY_THREADS, 0,
                                  reinterpret_cast<cudaStream_t>(stream)>>>(
                spatial.data(), spatial.shape(0), lower.data(), upper.data());
            CUDA_CHECK_LAST_ERROR(cooc_spatial_bounds);
        },
        nb::arg("spatial"), nb::arg("lower").noconvert(),
        nb::arg("upper").noconvert(), nb::arg("stream"));
    m.def(
        "spatial_keys",
        [](gpu_array_c<const float, Device> spatial,
           gpu_array_c<const int, Device> labels,
           gpu_array_c<const float, Device> lower,
           gpu_array_c<const float, Device> upper,
           gpu_array_c<unsigned long long, Device> keys,
           std::uintptr_t stream) {
            nb_require(spatial.ndim() == 2 && spatial.shape(0) > 0 &&
                           spatial.shape(1) == COOC_DIMS &&
                           fits_int(spatial.shape(0)) &&
                           has_shape(labels, {spatial.shape(0)}) &&
                           has_shape(keys, {spatial.shape(0)}) &&
                           has_shape(lower, {COOC_DIMS}) &&
                           has_shape(upper, {COOC_DIMS}),
                       "spatial_keys: expected nonempty (cells, 2) "
                       "coordinates, one label and key per cell, and bounds "
                       "of shape (2,)");
            int n = keys.size();
            cooc_spatial_keys<<<ceil_div(keys.size(), COOC_KEY_THREADS),
                                COOC_KEY_THREADS, 0,
                                reinterpret_cast<cudaStream_t>(stream)>>>(
                spatial.data(), labels.data(), lower.data(), upper.data(),
                keys.data(), n);
            CUDA_CHECK_LAST_ERROR(cooc_spatial_keys);
        },
        nb::arg("spatial"), nb::arg("labels"), nb::arg("lower"),
        nb::arg("upper"), nb::arg("keys").noconvert(), nb::arg("stream"));
    m.def(
        "build_tiles",
        [](gpu_array_c<const float, Device> spatial,
           gpu_array_c<const int, Device> offsets,
           gpu_array_c<const int, Device> tile_offsets,
           gpu_array_c<unsigned char, Device> tiles,
           gpu_array_c<float, Device> bounds, std::uintptr_t stream) {
            nb_require(
                spatial.ndim() == 2 && spatial.shape(0) > 0 &&
                    spatial.shape(1) == COOC_DIMS &&
                    fits_int(spatial.shape(0)) && offsets.ndim() == 1 &&
                    offsets.size() >= 2 && fits_int(offsets.size() - 1) &&
                    has_shape(tile_offsets, {offsets.size()}) &&
                    tiles.ndim() == 2 && tiles.shape(0) > 0 &&
                    fits_int(tiles.shape(0)) &&
                    tiles.shape(1) == sizeof(CoocSpatialTile) &&
                    has_shape(bounds, {tiles.shape(0), COOC_DIMS, 2}) &&
                    is_aligned<CoocSpatialTile>(tiles.data()) &&
                    is_aligned<float2>(bounds.data()),
                "build_tiles: expected nonempty (cells, 2) coordinates, "
                "aligned tiles (n_tiles, TILE_BYTES), bounds (n_tiles, 2, 2), "
                "and matching offsets");
            cooc_build_tiles<<<tiles.shape(0), COOC_TILE_WIDTH, 0,
                               reinterpret_cast<cudaStream_t>(stream)>>>(
                spatial.data(), offsets.data(), tile_offsets.data(),
                offsets.size() - 1,
                reinterpret_cast<CoocSpatialTile*>(tiles.data()),
                reinterpret_cast<float2*>(bounds.data()));
            CUDA_CHECK_LAST_ERROR(cooc_build_tiles);
        },
        nb::arg("spatial"), nb::arg("offsets"), nb::arg("tile_offsets"),
        nb::arg("tiles").noconvert(), nb::arg("bounds").noconvert(),
        nb::arg("stream"));
    m.def(
        "build_super_bounds",
        [](gpu_array_c<const unsigned char, Device> tiles,
           gpu_array_c<const float, Device> bounds,
           gpu_array_c<float, Device> super_bounds, std::uintptr_t stream) {
            nb_require(
                bounds.ndim() == 3 && bounds.shape(0) > 0 &&
                    fits_int(bounds.shape(0)) && bounds.shape(1) == COOC_DIMS &&
                    bounds.shape(2) == 2 &&
                    has_shape(tiles,
                              {bounds.shape(0), sizeof(CoocSpatialTile)}) &&
                    is_aligned<CoocSpatialTile>(tiles.data()) &&
                    is_aligned<float2>(bounds.data()),
                "build_super_bounds: expected aligned tiles (n_tiles, "
                "TILE_BYTES) and bounds (n_tiles, 2, 2)");
            const size_t n_tiles = bounds.shape(0);
            const size_t n_super = ceil_div(n_tiles, COOC_SUPER_SIZE);
            nb_require(has_shape(super_bounds, {n_super, COOC_DIMS, 2}) &&
                           is_aligned<float2>(super_bounds.data()),
                       "build_super_bounds: expected aligned super_bounds "
                       "(n_super, 2, 2)");
            cooc_build_super_bounds<<<n_super, COOC_SUPER_SIZE, 0,
                                      reinterpret_cast<cudaStream_t>(stream)>>>(
                reinterpret_cast<const CoocSpatialTile*>(tiles.data()),
                reinterpret_cast<const float2*>(bounds.data()), n_tiles,
                reinterpret_cast<float2*>(super_bounds.data()));
            CUDA_CHECK_LAST_ERROR(cooc_build_super_bounds);
        },
        nb::arg("tiles"), nb::arg("bounds"),
        nb::arg("super_bounds").noconvert(), nb::arg("stream"));
    m.def(
        "count_tiles",
        [](gpu_array_c<const float, Device> spatial,
           gpu_array_c<const unsigned char, Device> tiles,
           gpu_array_c<const float, Device> bounds,
           gpu_array_c<const float, Device> super_bounds,
           gpu_array_c<const float, Device> thresholds,
           gpu_array_c<cooc_count_t, Device> counts, int rank, int n_devices,
           std::uintptr_t stream, int max_cat_tiles) {
            const bool within = counts.ndim() == 2;
            nb_require(
                spatial.ndim() == 2 && spatial.shape(0) > 0 &&
                    spatial.shape(1) == COOC_DIMS &&
                    fits_int(spatial.shape(0)) && tiles.ndim() == 2 &&
                    tiles.shape(0) > 0 && fits_int(tiles.shape(0)) &&
                    tiles.shape(1) == sizeof(CoocSpatialTile) &&
                    has_shape(bounds, {tiles.shape(0), COOC_DIMS, 2}) &&
                    is_aligned<CoocSpatialTile>(tiles.data()) &&
                    is_aligned<float2>(bounds.data()) &&
                    thresholds.ndim() == 1 && thresholds.size() > 0 &&
                    fits_int(thresholds.size()) &&
                    (within || counts.ndim() == 3) && counts.shape(0) > 0 &&
                    fits_int(counts.shape(0)) &&
                    counts.shape(counts.ndim() - 1) == thresholds.size() &&
                    (within || counts.shape(0) == counts.shape(1)) &&
                    n_devices > 0 && rank >= 0 && rank < n_devices,
                "count_tiles: expected nonempty (cells, 2) coordinates, "
                "aligned tiles and bounds, nonempty thresholds, device rank, "
                "and counts shaped (k, bins) or (k, k, bins)");
            const size_t n_tiles = tiles.shape(0);
            const size_t bins = thresholds.size();
            const size_t n_super = ceil_div(n_tiles, COOC_SUPER_SIZE);
            nb_require(has_shape(super_bounds, {n_super, COOC_DIMS, 2}) &&
                           is_aligned<float2>(super_bounds.data()),
                       "count_tiles: expected aligned super_bounds "
                       "(n_super, 2, 2)");

            const size_t n_rows =
                ceil_div(n_tiles, static_cast<size_t>(n_devices));
            const size_t max_cols =
                (within && max_cat_tiles > 0)
                    ? std::min(n_tiles, static_cast<size_t>(max_cat_tiles))
                    : n_tiles;
            const size_t max_supers = ceil_div(max_cols, COOC_SUPER_SIZE);
            const size_t max_super_blocks =
                ceil_div(max_supers, COOC_COUNT_WARPS);
            const size_t target_gy =
                std::max(COOC_MIN_GRID_Y, ceil_div(COOC_TARGET_BLOCKS, n_rows));
            const size_t grid_y =
                std::min({COOC_MAX_GRID_Y, max_super_blocks, target_gy});
            dim3 grid(static_cast<unsigned int>(n_rows),
                      static_cast<unsigned int>(grid_y));

            constexpr size_t sb_bytes =
                COOC_COUNT_WARPS * COOC_TILE_WIDTH * sizeof(float2);
            const size_t thresh_words = (bins + 3) & ~size_t(3);
            const size_t full_smem =
                thresh_words * sizeof(float) + sb_bytes +
                COOC_COUNT_WARPS * bins * sizeof(unsigned int);
            const size_t window_smem = sb_bytes + COOC_COUNT_WARPS *
                                                      COOC_WINDOW_HIST_SIZE *
                                                      sizeof(unsigned int);
            const size_t max_smem = max_shared_memory_per_block();
            const bool use_full_hist =
                (bins <= COOC_MAX_FULL_HIST_BINS && full_smem <= max_smem);
            const size_t smem_bytes = use_full_hist ? full_smem : window_smem;
            nb_require(smem_bytes <= max_smem,
                       "count_tiles: insufficient shared memory on device");

            auto kernel = use_full_hist ? cooc_count_tiles<true>
                                        : cooc_count_tiles<false>;
            kernel<<<grid, COOC_COUNT_THREADS, smem_bytes,
                     reinterpret_cast<cudaStream_t>(stream)>>>(
                spatial.data(),
                reinterpret_cast<const CoocSpatialTile*>(tiles.data()),
                reinterpret_cast<const float2*>(bounds.data()),
                reinterpret_cast<const float2*>(super_bounds.data()), n_tiles,
                thresholds.data(), bins, counts.shape(0), within, counts.data(),
                rank, n_devices);
            CUDA_CHECK_LAST_ERROR(cooc_count_tiles);
        },
        nb::arg("spatial"), nb::arg("tiles"), nb::arg("bounds"),
        nb::arg("super_bounds"), nb::arg("thresholds"),
        nb::arg("counts").noconvert(), nb::arg("rank"), nb::arg("n_devices"),
        nb::arg("stream"), nb::arg("max_cat_tiles") = 0);
    m.def(
        "normalize",
        [](gpu_array_c<const cooc_count_t, Device> counts,
           gpu_array_c<const int64_t, Device> order,
           gpu_array_c<float, Device> marginals, gpu_array_c<float, Device> out,
           std::uintptr_t stream) {
            nb_require(
                order.ndim() == 1 && order.size() > 0 &&
                    fits_int(order.size()) && counts.ndim() == 3 &&
                    counts.shape(0) > 0 && fits_int(counts.shape(0)),
                "normalize: expected a nonempty order vector and 3-D counts");
            const size_t k = counts.shape(0), bins = order.size();
            nb_require(has_shape(counts, {k, k, bins}) &&
                           has_shape(out, {k, k, bins}) &&
                           has_shape(marginals, {bins, k}),
                       "normalize: expected counts and output (k, k, bins) "
                       "and marginals (bins, k)");
            cooc_normalize<<<bins, COOC_WARP_SIZE, 0,
                             reinterpret_cast<cudaStream_t>(stream)>>>(
                counts.data(), order.data(), marginals.data(), out.data(), k,
                bins);
            CUDA_CHECK_LAST_ERROR(cooc_normalize);
        },
        nb::arg("counts"), nb::arg("order"), nb::arg("marginals").noconvert(),
        nb::arg("out").noconvert(), nb::arg("stream"));
}

NB_MODULE(_cooc_cuda, m) {
    m.attr("TILE_BYTES") = sizeof(CoocSpatialTile);
    m.attr("TILE_WIDTH") = COOC_TILE_WIDTH;
    m.attr("SUPER_SIZE") = COOC_SUPER_SIZE;
    REGISTER_GPU_BINDINGS(register_bindings, m);
}

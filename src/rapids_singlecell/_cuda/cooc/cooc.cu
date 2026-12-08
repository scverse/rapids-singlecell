#include <cuda_runtime.h>
#include <algorithm>
#include <initializer_list>
#include <optional>
#include <nanobind/stl/optional.h>
#include "../nb_types.h"

#include "kernels_cooc.cuh"

constexpr size_t COOC_MIN_GRID_Y = 4;
constexpr size_t COOC_MAX_GRID_Y = 128;
constexpr size_t COOC_TARGET_BLOCKS = 65536;

static constexpr size_t ceil_div(size_t a, size_t b) {
    return (a + b - 1) / b;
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
        int attr = 0;
        cuda_check(cudaDeviceGetAttribute(
                       &attr, cudaDevAttrMaxSharedMemoryPerBlock, device),
                   "cudaDeviceGetAttribute");
        cached_smem = static_cast<size_t>(attr);
        cached_dev = device;
    }
    return cached_smem;
}

template <typename Device>
void register_bindings(nb::module_& m) {
    m.def("spatial_bounds",
          [](gpu_array_c<const float, Device> spatial,
             gpu_array_c<float, Device> lower, gpu_array_c<float, Device> upper,
             std::uintptr_t stream) {
              nb_require(spatial.ndim() == 2 && spatial.size() > 0 &&
                             has_shape(lower, {spatial.shape(1)}) &&
                             has_shape(upper, {spatial.shape(1)}),
                         "spatial_bounds: expected nonempty (cells, dims) "
                         "coordinates and bounds per dimension");
              cooc_spatial_bounds<<<spatial.shape(1), COOC_KEY_THREADS, 0,
                                    reinterpret_cast<cudaStream_t>(stream)>>>(
                  spatial.data(), spatial.shape(0), spatial.shape(1),
                  lower.data(), upper.data());
              CUDA_CHECK_LAST_ERROR(cooc_spatial_bounds);
          });
    m.def("spatial_keys", [](gpu_array_c<const float, Device> spatial,
                             gpu_array_c<const int, Device> labels,
                             gpu_array_c<const float, Device> lower,
                             gpu_array_c<const float, Device> upper,
                             gpu_array_c<unsigned long long, Device> keys,
                             std::uintptr_t stream) {
        nb_require(spatial.ndim() == 2 && spatial.size() > 0 &&
                       has_shape(labels, {spatial.shape(0)}) &&
                       has_shape(keys, {spatial.shape(0)}) &&
                       has_shape(lower, {spatial.shape(1)}) &&
                       has_shape(upper, {spatial.shape(1)}),
                   "spatial_keys: expected nonempty (cells, dims) coordinates, "
                   "one label and key per cell, and bounds per dimension");
        int n = keys.size();
        cooc_spatial_keys<<<ceil_div(keys.size(), COOC_KEY_THREADS),
                            COOC_KEY_THREADS, 0,
                            reinterpret_cast<cudaStream_t>(stream)>>>(
            spatial.data(), labels.data(), lower.data(), upper.data(),
            keys.data(), n, spatial.shape(1));
        CUDA_CHECK_LAST_ERROR(cooc_spatial_keys);
    });
    m.def("build_tiles", [](gpu_array_c<const float, Device> spatial,
                            gpu_array_c<const int, Device> offsets,
                            gpu_array_c<const int, Device> tile_offsets,
                            gpu_array_c<unsigned char, Device> tiles,
                            gpu_array_c<float, Device> bounds,
                            std::uintptr_t stream) {
        nb_require(spatial.ndim() == 2 && spatial.shape(1) > 0 &&
                       offsets.ndim() == 1 && offsets.size() >= 2 &&
                       has_shape(tile_offsets, {offsets.size()}) &&
                       tiles.ndim() == 2 && tiles.shape(0) > 0 &&
                       tiles.shape(1) == sizeof(CoocSpatialTile) &&
                       has_shape(bounds, {tiles.shape(0), spatial.shape(1), 2}),
                   "build_tiles: expected tiles (n_tiles, TILE_BYTES), "
                   "bounds (n_tiles, dims, 2), and matching offsets");
        cooc_build_tiles<<<tiles.shape(0), COOC_TILE_WIDTH, 0,
                           reinterpret_cast<cudaStream_t>(stream)>>>(
            spatial.data(), spatial.shape(1), offsets.data(),
            tile_offsets.data(), offsets.size() - 1,
            reinterpret_cast<CoocSpatialTile*>(tiles.data()),
            reinterpret_cast<float2*>(bounds.data()));
        CUDA_CHECK_LAST_ERROR(cooc_build_tiles);
    });
    m.def(
        "build_super_bounds",
        [](gpu_array_c<const unsigned char, Device> tiles,
           gpu_array_c<const float, Device> bounds,
           gpu_array_c<float, Device> super_bounds, std::uintptr_t stream) {
            nb_require(bounds.ndim() == 3 && bounds.shape(0) > 0 &&
                           bounds.shape(1) > 0 && bounds.shape(2) == 2 &&
                           has_shape(tiles, {bounds.shape(0),
                                             sizeof(CoocSpatialTile)}),
                       "build_super_bounds: expected tiles (n_tiles, "
                       "TILE_BYTES) and bounds (n_tiles, dims, 2)");
            const size_t n_tiles = bounds.shape(0);
            const size_t dims = bounds.shape(1);
            const size_t n_super = ceil_div(n_tiles, COOC_SUPER_SIZE);
            nb_require(has_shape(super_bounds, {n_super, dims, 2}),
                       "build_super_bounds: expected super_bounds "
                       "(n_super, dims, 2)");
            cooc_build_super_bounds<<<n_super, COOC_SUPER_SIZE, 0,
                                      reinterpret_cast<cudaStream_t>(stream)>>>(
                reinterpret_cast<const CoocSpatialTile*>(tiles.data()),
                reinterpret_cast<const float2*>(bounds.data()), n_tiles, dims,
                reinterpret_cast<float2*>(super_bounds.data()));
            CUDA_CHECK_LAST_ERROR(cooc_build_super_bounds);
        });
    m.def(
        "count_tiles",
        [](gpu_array_c<const float, Device> spatial,
           gpu_array_c<const unsigned char, Device> tiles,
           gpu_array_c<const float, Device> bounds,
           gpu_array_c<const float, Device> thresholds,
           gpu_array_c<cooc_count_t, Device> counts, int rank, int n_devices,
           std::uintptr_t stream,
           std::optional<gpu_array_c<const float, Device>> super_bounds,
           int max_cat_tiles) {
            const bool within = counts.ndim() == 2;
            nb_require(
                spatial.ndim() == 2 && spatial.shape(1) > 0 &&
                    tiles.ndim() == 2 && tiles.shape(0) > 0 &&
                    tiles.shape(1) == sizeof(CoocSpatialTile) &&
                    has_shape(bounds, {tiles.shape(0), spatial.shape(1), 2}) &&
                    thresholds.ndim() == 1 && thresholds.size() > 0 &&
                    (within || counts.ndim() == 3) && counts.shape(0) > 0 &&
                    counts.shape(counts.ndim() - 1) == thresholds.size() &&
                    (within || counts.shape(0) == counts.shape(1)) &&
                    n_devices > 0 && rank >= 0 && rank < n_devices,
                "count_tiles: expected valid tiles, bounds, nonempty "
                "thresholds, device rank, and counts shaped (k, bins) or "
                "(k, k, bins)");
            const size_t n_tiles = tiles.shape(0);
            const size_t dims = spatial.shape(1);
            const size_t bins = thresholds.size();
            const float2* super_ptr = nullptr;
            if (super_bounds.has_value()) {
                const size_t n_super = ceil_div(n_tiles, COOC_SUPER_SIZE);
                nb_require(has_shape(*super_bounds, {n_super, dims, 2}),
                           "count_tiles: expected super_bounds (n_super, "
                           "dims, 2)");
                super_ptr =
                    reinterpret_cast<const float2*>(super_bounds->data());
            }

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

            const bool is_2d = (dims == 2);
            const size_t sb_bytes =
                is_2d ? COOC_COUNT_WARPS * COOC_TILE_WIDTH * sizeof(float2) : 0;
            const size_t thresh_words = (bins + 3) & ~size_t(3);
            const size_t full_smem =
                thresh_words * sizeof(float) + sb_bytes +
                COOC_COUNT_WARPS * bins * sizeof(unsigned int);
            const size_t window_smem = sb_bytes + COOC_COUNT_WARPS *
                                                      COOC_WINDOW_HIST_SIZE *
                                                      sizeof(unsigned int);
            const size_t max_smem = max_shared_memory_per_block();
            const bool use_full_hist = (full_smem <= max_smem);
            const size_t smem_bytes = use_full_hist ? full_smem : window_smem;
            nb_require(smem_bytes <= max_smem,
                       "count_tiles: insufficient shared memory on device");

            using count_kernel_t =
                void (*)(const float*, int, const CoocSpatialTile*,
                         const float2*, const float2*, int, const float*, int,
                         int, bool, cooc_count_t*, int, int);
            static constexpr count_kernel_t k_kernels[3][2] = {
                {cooc_count_tiles<0, false>, cooc_count_tiles<0, true>},
                {cooc_count_tiles<2, false>, cooc_count_tiles<2, true>},
                {cooc_count_tiles<3, false>, cooc_count_tiles<3, true>},
            };
            const int dim_idx = (dims == 2) ? 1 : (dims == 3 ? 2 : 0);
            k_kernels
                [dim_idx]
                [use_full_hist]<<<grid, COOC_COUNT_THREADS, smem_bytes,
                                  reinterpret_cast<cudaStream_t>(stream)>>>(
                    spatial.data(), dims,
                    reinterpret_cast<const CoocSpatialTile*>(tiles.data()),
                    reinterpret_cast<const float2*>(bounds.data()), super_ptr,
                    n_tiles, thresholds.data(), bins, counts.shape(0), within,
                    counts.data(), rank, n_devices);
            CUDA_CHECK_LAST_ERROR(cooc_count_tiles);
        },
        nb::arg("spatial"), nb::arg("tiles"), nb::arg("bounds"),
        nb::arg("thresholds"), nb::arg("counts"), nb::arg("rank"),
        nb::arg("n_devices"), nb::arg("stream"),
        nb::arg("super_bounds") = nb::none(), nb::arg("max_cat_tiles") = 0);
    m.def("normalize", [](gpu_array_c<const cooc_count_t, Device> counts,
                          gpu_array_c<const int64_t, Device> order,
                          gpu_array_c<float, Device> marginals,
                          gpu_array_c<float, Device> out,
                          std::uintptr_t stream) {
        nb_require(
            order.ndim() == 1 && order.size() > 0 && counts.ndim() == 3 &&
                counts.shape(0) > 0,
            "normalize: expected a nonempty order vector and 3-D counts");
        const size_t k = counts.shape(0), bins = order.size();
        nb_require(has_shape(counts, {k, k, bins}) &&
                       has_shape(out, {k, k, bins}) &&
                       has_shape(marginals, {bins, k}),
                   "normalize: expected counts and output (k, k, bins) "
                   "and marginals (bins, k)");
        cooc_normalize<<<bins, COOC_WARP_SIZE, 0,
                         reinterpret_cast<cudaStream_t>(stream)>>>(
            counts.data(), order.data(), marginals.data(), out.data(), k, bins);
        CUDA_CHECK_LAST_ERROR(cooc_normalize);
    });
}

NB_MODULE(_cooc_cuda, m) {
    m.attr("TILE_BYTES") = sizeof(CoocSpatialTile);
    m.attr("TILE_WIDTH") = COOC_TILE_WIDTH;
    m.attr("SUPER_SIZE") = COOC_SUPER_SIZE;
    REGISTER_GPU_BINDINGS(register_bindings, m);
}

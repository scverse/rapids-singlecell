#include <cuda_runtime.h>
#include <nanobind/stl/optional.h>

#include <atomic>
#include <cstdint>
#include <optional>

#include "../nb_types.h"
#include "kernels_sinkhorn.cuh"

using namespace nb::literals;

namespace {
constexpr int WARP_SIZE = 32;
constexpr int SINKHORN_BLOCK = 256;
constexpr int SINKHORN_FUSED_BLOCK = 512;
constexpr int MAX_CACHED_DEVICES = 64;

constexpr int DEFAULT_OPTIN_SMEM_BYTES = 48 * 1024;
constexpr int DEFAULT_L2_BYTES = 4 * 1024 * 1024;
constexpr int DEFAULT_BLOCK_FG_SMEM_F32_BYTES = 40 * 1024;
constexpr int DEFAULT_BLOCK_FG_SMEM_F64_BYTES = 36 * 1024;
constexpr int FALLBACK_STATIC_SMEM_BYTES = 10240;

constexpr int MIN_TC_CC_MAJOR = 7;
constexpr int MIN_TC_CC_MINOR = 5;

constexpr int AUTO_EPS_MAX_BLOCKS_PER_PAIR = 65535;
constexpr int AUTO_EPS_PARTIAL_FIELDS = 3;
constexpr int AUTO_EPS_FINALIZE_BLOCK = 64;

constexpr int G_COL_TILE_F32_NARROW = 16;
constexpr int G_ROW_THREADS_F32_NARROW = 32;
constexpr int G_COL_TILE_F32_WIDE = 32;
constexpr int G_ROW_THREADS_F32_WIDE = 8;
constexpr int G_BLOCK_F32_NARROW =
    G_COL_TILE_F32_NARROW * G_ROW_THREADS_F32_NARROW;

constexpr int G_COL_TILE_F64_NARROW = 8;
constexpr int G_ROW_THREADS_F64_NARROW = 32;
constexpr int G_COL_TILE_F64_WIDE = 16;
constexpr int G_ROW_THREADS_F64_WIDE = 16;

constexpr int F_ROW_THREADS_WARP = WARP_SIZE;
constexpr int F_ROW_THREADS_WIDE = SINKHORN_FUSED_BLOCK;

constexpr int COST_TILE_SMALL = 16;
constexpr int COST_TILE_LARGE = 64;
constexpr int COST64_K_TILE_F32 = 32;
constexpr int COST64_K_TILE_F64 = 16;
constexpr int COST16_FEAT_TILE = 128;

struct DeviceLimits {
    int optin_smem = DEFAULT_OPTIN_SMEM_BYTES;
    int sm_count = 1;
    int l2_bytes = DEFAULT_L2_BYTES;
    int block_fg_smem_f32 = DEFAULT_BLOCK_FG_SMEM_F32_BYTES;
    int block_fg_smem_f64 = DEFAULT_BLOCK_FG_SMEM_F64_BYTES;
    int cc_major = 0;
    int cc_minor = 0;
};

constexpr unsigned int ceil_div_u32(int64_t n, int d) {
    return static_cast<unsigned int>((n + d - 1) / d);
}

constexpr unsigned int warp_grid(int64_t n_rows) {
    return ceil_div_u32(n_rows, SINKHORN_BLOCK / WARP_SIZE);
}

template <typename KernelT>
int max_dyn_smem_for(KernelT kernel, int optin_smem, bool check_error = false) {
    cudaFuncAttributes attr{};
    const cudaError_t err = cudaFuncGetAttributes(&attr, kernel);
    if (err != cudaSuccess) {
        if (check_error) cuda_check(err, "cudaFuncGetAttributes");
        return optin_smem > FALLBACK_STATIC_SMEM_BYTES
                   ? optin_smem - FALLBACK_STATIC_SMEM_BYTES
                   : 0;
    }
    const size_t used = attr.sharedSizeBytes;
    const size_t avail =
        static_cast<size_t>(optin_smem) > used ? optin_smem - used : 0;
    return static_cast<int>(avail);
}

DeviceLimits get_device_limits(int dev) {
    static DeviceLimits cache[MAX_CACHED_DEVICES];
    static std::atomic<bool> ready[MAX_CACHED_DEVICES]{};
    if (dev >= 0 && dev < MAX_CACHED_DEVICES &&
        ready[dev].load(std::memory_order_acquire)) {
        return cache[dev];
    }
    DeviceLimits lim;
    auto attr = [dev](cudaDeviceAttr a, int fallback) {
        int v = 0;
        return (cudaDeviceGetAttribute(&v, a, dev) == cudaSuccess && v > 0)
                   ? v
                   : fallback;
    };
    const int opt_in = attr(cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    lim.optin_smem =
        opt_in ? opt_in
               : attr(cudaDevAttrMaxSharedMemoryPerBlock, lim.optin_smem);
    lim.sm_count = attr(cudaDevAttrMultiProcessorCount, lim.sm_count);
    lim.l2_bytes = attr(cudaDevAttrL2CacheSize, lim.l2_bytes);
    lim.cc_major = attr(cudaDevAttrComputeCapabilityMajor, 0);
    lim.cc_minor = attr(cudaDevAttrComputeCapabilityMinor, 0);
    int orig_dev = -1;
    cudaGetDevice(&orig_dev);
    if (orig_dev != dev) cudaSetDevice(dev);
    lim.block_fg_smem_f32 = max_dyn_smem_for(
        sinkhorn::sinkhorn_block_fg_kernel<float, SINKHORN_FUSED_BLOCK>,
        lim.optin_smem);
    lim.block_fg_smem_f64 = max_dyn_smem_for(
        sinkhorn::sinkhorn_block_fg_kernel<double, SINKHORN_FUSED_BLOCK>,
        lim.optin_smem);
    if (orig_dev >= 0 && orig_dev != dev) cudaSetDevice(orig_dev);
    if (dev >= 0 && dev < MAX_CACHED_DEVICES) {
        cache[dev] = lim;
        ready[dev].store(true, std::memory_order_release);
    }
    return lim;
}

template <typename KernelT>
void ensure_dynamic_smem(KernelT kernel, size_t smem_bytes,
                         std::atomic<size_t>* configured) {
    int dev = 0;
    cuda_check(cudaGetDevice(&dev), "cudaGetDevice");
    if (dev >= 0 && dev < MAX_CACHED_DEVICES) {
        const size_t prev = configured[dev].load(std::memory_order_acquire);
        if (prev >= smem_bytes) return;
    }
    cudaFuncAttributes attr{};
    cuda_check(cudaFuncGetAttributes(&attr, kernel), "cudaFuncGetAttributes");
    const size_t cur_max = static_cast<size_t>(attr.maxDynamicSharedSizeBytes);
    auto update_cache = [&](size_t val) {
        if (dev >= 0 && dev < MAX_CACHED_DEVICES) {
            size_t expected = configured[dev].load(std::memory_order_relaxed);
            while (expected < val &&
                   !configured[dev].compare_exchange_weak(
                       expected, val, std::memory_order_release,
                       std::memory_order_relaxed)) {
            }
        }
    };
    if (smem_bytes <= cur_max) {
        update_cache(cur_max);
        return;
    }
    const DeviceLimits lim = get_device_limits(dev);
    const size_t used = attr.sharedSizeBytes;
    const size_t max_dyn =
        static_cast<size_t>(lim.optin_smem) > used ? lim.optin_smem - used : 0;
    nb_require(smem_bytes <= max_dyn,
               "requested dynamic shared memory exceeds device opt-in limit");
    cuda_check(cudaFuncSetAttribute(kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(max_dyn)),
               "cudaFuncSetAttribute");
    update_cache(max_dyn);
}

void require_tensor_cores() {
    int dev = 0;
    cuda_check(cudaGetDevice(&dev), "cudaGetDevice");
    const DeviceLimits lim = get_device_limits(dev);
    nb_require(
        lim.cc_major > MIN_TC_CC_MAJOR || (lim.cc_major == MIN_TC_CC_MAJOR &&
                                           lim.cc_minor >= MIN_TC_CC_MINOR),
        "precision='float16' needs compute capability 7.5 or newer; "
        "use precision='float32'.");
}

}  // namespace

template <typename Device>
struct Bindings {
    template <typename U>
    using Arr = gpu_array_c<U, Device>;
    template <typename U>
    using CArr = gpu_array_c<const U, Device>;

    template <typename T>
    static void def_kernels(nb::module_& m) {
        constexpr int BLOCK = SINKHORN_BLOCK;

        m.def(
            "row_valid",
            [](CArr<T> emb, Arr<bool> valid, std::uintptr_t stream_ptr) {
                nb_require(emb.ndim() == 2 && valid.size() == emb.shape(0),
                           "incompatible row_valid array shapes");
                const int64_t n_rows = (int64_t)emb.shape(0);
                if (n_rows == 0) return;
                auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                sinkhorn::row_valid_kernel<T>
                    <<<warp_grid(n_rows), BLOCK, 0, stream>>>(
                        emb.data(), valid.data(), n_rows,
                        (int64_t)emb.shape(1));
                CUDA_CHECK_LAST_ERROR(row_valid_kernel);
            },
            "emb"_a, "valid"_a, "stream"_a = 0);

        m.def(
            "scale_half_inputs",
            [](CArr<T> emb, CArr<T> center, CArr<bool> valid, int exponent,
               Arr<uint16_t> emb_half, Arr<float> row_norms, Arr<int> overflow,
               std::uintptr_t stream_ptr) {
                nb_require(emb.ndim() == 2 && center.size() == emb.shape(1) &&
                               valid.size() == emb.shape(0) &&
                               emb_half.size() == emb.size() &&
                               row_norms.size() == emb.shape(0) &&
                               overflow.size() == 1,
                           "incompatible FP16 scaling array shapes");
                const int64_t n_rows = (int64_t)emb.shape(0);
                if (n_rows == 0) return;
                auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                sinkhorn::scale_half_inputs_kernel<T>
                    <<<warp_grid(n_rows), BLOCK, 0, stream>>>(
                        emb.data(), center.data(), valid.data(), exponent,
                        reinterpret_cast<__half*>(emb_half.data()),
                        row_norms.data(), overflow.data(), n_rows,
                        (int64_t)emb.shape(1));
                CUDA_CHECK_LAST_ERROR(scale_half_inputs_kernel);
            },
            "emb"_a, "center"_a, "valid"_a, "exponent"_a, "emb_half"_a,
            "row_norms"_a, "overflow"_a, "stream"_a = 0);

        m.def(
            "auto_eps",
            [](CArr<T> cost, CArr<int64_t> cost_off, CArr<int> n, CArr<int> m,
               double scale, double floor, Arr<T> eps, Arr<T> log_a,
               Arr<T> log_b, Arr<int> conv, std::optional<Arr<double>> partials,
               int blocks_per_pair, std::uintptr_t stream_ptr) {
                const int B = (int)n.shape(0);
                if (B == 0) return;
                nb_require(blocks_per_pair >= 1 &&
                               blocks_per_pair <= AUTO_EPS_MAX_BLOCKS_PER_PAIR,
                           "blocks_per_pair must be in [1, 65535]");
                auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                if (blocks_per_pair > 1) {
                    const size_t need =
                        (size_t)AUTO_EPS_PARTIAL_FIELDS * B * blocks_per_pair;
                    nb_require(partials.has_value() && partials->size() >= need,
                               "partials must have >= 3 * B * blocks_per_pair "
                               "elements");
                    const dim3 grid((unsigned int)B,
                                    (unsigned int)blocks_per_pair);
                    sinkhorn::auto_eps_partial_kernel<T, BLOCK>
                        <<<grid, BLOCK, 0, stream>>>(
                            cost.data(), cost_off.data(), n.data(), m.data(),
                            blocks_per_pair, partials->data());
                    CUDA_CHECK_LAST_ERROR(auto_eps_partial_kernel);
                    sinkhorn::auto_eps_finalize_kernel<T>
                        <<<ceil_div_u32(B, AUTO_EPS_FINALIZE_BLOCK),
                           AUTO_EPS_FINALIZE_BLOCK, 0, stream>>>(
                            cost.data(), cost_off.data(), partials->data(),
                            n.data(), m.data(), blocks_per_pair,
                            static_cast<T>(scale), static_cast<T>(floor),
                            eps.data(), log_a.data(), log_b.data(), conv.data(),
                            B);
                    CUDA_CHECK_LAST_ERROR(auto_eps_finalize_kernel);
                } else {
                    sinkhorn::auto_eps_kernel<T, BLOCK>
                        <<<B, BLOCK, 0, stream>>>(
                            cost.data(), cost_off.data(), n.data(), m.data(),
                            static_cast<T>(scale), static_cast<T>(floor),
                            eps.data(), log_a.data(), log_b.data(),
                            conv.data());
                    CUDA_CHECK_LAST_ERROR(auto_eps_kernel);
                }
            },
            "cost"_a, "cost_off"_a, "n"_a, "m"_a, "scale"_a, "floor"_a, "eps"_a,
            "log_a"_a, "log_b"_a, "conv"_a, "partials"_a = nb::none(),
            "blocks_per_pair"_a = 1, "stream"_a = 0);

        m.def(
            "solve_block_fg",
            [](CArr<int> pair_ids, Arr<int> counter, CArr<T> cost,
               CArr<int64_t> cost_off, CArr<int> n, CArr<int> m, Arr<T> f,
               CArr<int64_t> f_off, Arr<T> g, CArr<int64_t> g_off, CArr<T> eps,
               CArr<T> log_a, CArr<T> log_b, Arr<int> conv, int steps,
               int check_every, double tol, double omega, size_t smem_bytes,
               int grid_blocks, std::uintptr_t stream_ptr) {
                const int K = (int)pair_ids.shape(0);
                if (K == 0 || steps <= 0) return;
                nb_require(check_every >= 1, "check_every must be >= 1");
                nb_require(counter.size() >= 1,
                           "counter must have >= 1 element");
                auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                cuda_check(
                    cudaMemsetAsync(counter.data(), 0, sizeof(int), stream),
                    "cudaMemsetAsync");
                static std::atomic<size_t> cfg_fg[MAX_CACHED_DEVICES]{};
                auto kernel =
                    sinkhorn::sinkhorn_block_fg_kernel<T, SINKHORN_FUSED_BLOCK>;
                ensure_dynamic_smem(kernel, smem_bytes, cfg_fg);
                const unsigned int grid =
                    (unsigned int)(grid_blocks > 0 && grid_blocks < K
                                       ? grid_blocks
                                       : K);
                kernel<<<grid, SINKHORN_FUSED_BLOCK, smem_bytes, stream>>>(
                    pair_ids.data(), K, counter.data(), cost.data(),
                    cost_off.data(), n.data(), m.data(), f.data(), f_off.data(),
                    g.data(), g_off.data(), eps.data(), log_a.data(),
                    log_b.data(), conv.data(), steps, check_every,
                    static_cast<T>(tol), static_cast<T>(omega));
                CUDA_CHECK_LAST_ERROR(sinkhorn_block_fg_kernel);
            },
            "pair_ids"_a, "counter"_a, "cost"_a, "cost_off"_a, "n"_a, "m"_a,
            "f"_a, "f_off"_a, "g"_a, "g_off"_a, "eps"_a, "log_a"_a, "log_b"_a,
            "conv"_a, "steps"_a, "check_every"_a, "tol"_a, "omega"_a,
            "smem_bytes"_a, "grid_blocks"_a, "stream"_a = 0);

        m.def(
            "solve_compacted",
            [](CArr<int> active_pairs, CArr<int> g_tile_pair,
               CArr<int> g_tile_j0, CArr<int> f_row_pair, CArr<int> f_row_idx,
               CArr<T> cost, CArr<int64_t> cost_off, CArr<int> n, CArr<int> m,
               Arr<T> f, CArr<int64_t> f_off, Arr<T> g, CArr<int64_t> g_off,
               CArr<T> eps, CArr<T> log_a, CArr<T> log_b, Arr<int> conv,
               Arr<T> f_prev, Arr<T> g_prev, int steps, double tol,
               double omega, int g_col_tile, int f_row_threads,
               std::uintptr_t stream_ptr) {
                const int K = (int)active_pairs.shape(0);
                const unsigned int g_tiles = (unsigned int)g_tile_pair.shape(0);
                const int64_t n_rows = (int64_t)f_row_pair.shape(0);
                if (K == 0 || g_tiles == 0 || n_rows == 0 || steps <= 0) return;
                auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                const unsigned int f_grid =
                    (f_row_threads == F_ROW_THREADS_WARP)
                        ? warp_grid(n_rows)
                        : static_cast<unsigned int>(n_rows);

                auto g_kernel = [&] {
                    if constexpr (std::is_same_v<T, float>) {
                        return (g_col_tile == G_COL_TILE_F32_NARROW)
                                   ? sinkhorn::update_g_2d_kernel<
                                         float, G_COL_TILE_F32_NARROW,
                                         G_ROW_THREADS_F32_NARROW>
                                   : sinkhorn::update_g_2d_kernel<
                                         float, G_COL_TILE_F32_WIDE,
                                         G_ROW_THREADS_F32_WIDE>;
                    } else {
                        return (g_col_tile == G_COL_TILE_F64_NARROW)
                                   ? sinkhorn::update_g_2d_kernel<
                                         double, G_COL_TILE_F64_NARROW,
                                         G_ROW_THREADS_F64_NARROW>
                                   : sinkhorn::update_g_2d_kernel<
                                         double, G_COL_TILE_F64_WIDE,
                                         G_ROW_THREADS_F64_WIDE>;
                    }
                }();
                const unsigned int g_block =
                    (std::is_same_v<T, float> &&
                     g_col_tile == G_COL_TILE_F32_NARROW)
                        ? G_BLOCK_F32_NARROW
                        : BLOCK;

                auto f_kernel =
                    (f_row_threads == F_ROW_THREADS_WARP)
                        ? sinkhorn::update_f_compacted_kernel<
                              T, F_ROW_THREADS_WARP>
                    : (f_row_threads == F_ROW_THREADS_WIDE)
                        ? sinkhorn::update_f_compacted_kernel<
                              T, F_ROW_THREADS_WIDE>
                        : sinkhorn::update_f_compacted_kernel<T, BLOCK>;
                const unsigned int f_block =
                    (f_row_threads == F_ROW_THREADS_WIDE) ? F_ROW_THREADS_WIDE
                                                          : BLOCK;

                for (int i = 0; i < steps; ++i) {
                    const bool check = (i == steps - 1);
                    g_kernel<<<g_tiles, g_block, 0, stream>>>(
                        cost.data(), cost_off.data(), n.data(), m.data(),
                        f.data(), f_off.data(), g.data(), g_off.data(),
                        g_tile_pair.data(), g_tile_j0.data(), eps.data(),
                        log_b.data(), conv.data(), static_cast<T>(omega),
                        check ? g_prev.data() : nullptr);
                    CUDA_CHECK_LAST_ERROR(update_g_2d_kernel);
                    f_kernel<<<f_grid, f_block, 0, stream>>>(
                        cost.data(), cost_off.data(), m.data(), g.data(),
                        g_off.data(), f.data(), f_off.data(), f_row_pair.data(),
                        f_row_idx.data(), eps.data(), log_a.data(), conv.data(),
                        static_cast<T>(omega), n_rows,
                        check ? f_prev.data() : nullptr);
                    CUDA_CHECK_LAST_ERROR(update_f_compacted_kernel);
                }
                sinkhorn::converged_compacted_kernel<T, BLOCK>
                    <<<(unsigned int)K, BLOCK, 0, stream>>>(
                        active_pairs.data(), f.data(), f_prev.data(),
                        f_off.data(), n.data(), g.data(), g_prev.data(),
                        g_off.data(), m.data(), static_cast<T>(tol),
                        conv.data());
                CUDA_CHECK_LAST_ERROR(converged_compacted_kernel);
            },
            "active_pairs"_a, "g_tile_pair"_a, "g_tile_j0"_a, "f_row_pair"_a,
            "f_row_idx"_a, "cost"_a, "cost_off"_a, "n"_a, "m"_a, "f"_a,
            "f_off"_a, "g"_a, "g_off"_a, "eps"_a, "log_a"_a, "log_b"_a,
            "conv"_a, "f_prev"_a, "g_prev"_a, "steps"_a, "tol"_a, "omega"_a,
            "g_col_tile"_a, "f_row_threads"_a, "stream"_a = 0);

        m.def(
            "finalize",
            [](CArr<T> f, CArr<int64_t> f_off, CArr<int> n, CArr<T> g,
               CArr<int64_t> g_off, CArr<int> m, CArr<T> eps, Arr<T> reg,
               std::uintptr_t stream_ptr) {
                const int B = (int)n.shape(0);
                if (B == 0) return;
                auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                sinkhorn::finalize_kernel<T, BLOCK><<<B, BLOCK, 0, stream>>>(
                    f.data(), f_off.data(), n.data(), g.data(), g_off.data(),
                    m.data(), eps.data(), reg.data());
                CUDA_CHECK_LAST_ERROR(finalize_kernel);
            },
            "f"_a, "f_off"_a, "n"_a, "g"_a, "g_off"_a, "m"_a, "eps"_a, "reg"_a,
            "stream"_a = 0);
    }

    template <typename T, typename Out>
    static void def_build_cost(nb::module_& m) {
        m.def(
            "build_cost",
            [](CArr<T> emb, CArr<int> cidx_l, CArr<int64_t> f_off,
               CArr<int> cidx_r, CArr<int64_t> g_off, CArr<int> n, CArr<int> m,
               CArr<int64_t> cost_off, CArr<int> tile_pair, CArr<int> tile_i0,
               CArr<int> tile_j0, Arr<Out> cost, int cost_tile,
               std::uintptr_t stream_ptr) {
                const int num_tiles = (int)tile_pair.shape(0);
                if (num_tiles == 0) return;
                const int D = (int)emb.shape(1);
                auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                nb_require(cost_tile == COST_TILE_LARGE ||
                               cost_tile == COST_TILE_SMALL,
                           "cost_tile must be 16 or 64");
                constexpr int K_TILE = std::is_same_v<T, float>
                                           ? COST64_K_TILE_F32
                                           : COST64_K_TILE_F64;
                auto kernel =
                    (cost_tile == COST_TILE_LARGE)
                        ? sinkhorn::pairwise_cost_64_kernel<T, Out, K_TILE>
                        : sinkhorn::pairwise_cost_16_kernel<T, Out,
                                                            COST16_FEAT_TILE>;
                kernel<<<(unsigned int)num_tiles, SINKHORN_BLOCK, 0, stream>>>(
                    emb.data(), cidx_l.data(), f_off.data(), cidx_r.data(),
                    g_off.data(), n.data(), m.data(), cost_off.data(),
                    tile_pair.data(), tile_i0.data(), tile_j0.data(),
                    cost.data(), D);
                CUDA_CHECK_LAST_ERROR(pairwise_cost_kernel);
            },
            "emb"_a, "cidx_l"_a, "f_off"_a, "cidx_r"_a, "g_off"_a, "n"_a, "m"_a,
            "cost_off"_a, "tile_pair"_a, "tile_i0"_a, "tile_j0"_a, "cost"_a,
            "cost_tile"_a = COST_TILE_LARGE, "stream"_a = 0);

        m.def(
            "build_cost_tc",
            [](CArr<uint16_t> emb_half, CArr<float> row_norms, CArr<T> emb_orig,
               CArr<int> cidx_l, CArr<int64_t> f_off, CArr<int> cidx_r,
               CArr<int64_t> g_off, CArr<int> n, CArr<int> m,
               CArr<int64_t> cost_off, CArr<int> tile_pair, CArr<int> tile_i0,
               CArr<int> tile_j0, Arr<Out> cost, int cost_tile,
               int scale_exponent, std::uintptr_t stream_ptr) {
                require_tensor_cores();
                const int num_tiles = (int)tile_pair.shape(0);
                if (num_tiles == 0) return;
                const int D = (int)emb_orig.shape(1);
                auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                nb_require(cost_tile == COST_TILE_LARGE ||
                               cost_tile == COST_TILE_SMALL,
                           "cost_tile must be 16 or 64");
                const auto* eh =
                    reinterpret_cast<const __half*>(emb_half.data());
                auto kernel = (cost_tile == COST_TILE_LARGE)
                                  ? sinkhorn::pairwise_cost_tc64_kernel<T, Out>
                                  : sinkhorn::pairwise_cost_tc16_kernel<T, Out>;
                kernel<<<(unsigned int)num_tiles, SINKHORN_BLOCK, 0, stream>>>(
                    eh, row_norms.data(), emb_orig.data(), cidx_l.data(),
                    f_off.data(), cidx_r.data(), g_off.data(), n.data(),
                    m.data(), cost_off.data(), tile_pair.data(), tile_i0.data(),
                    tile_j0.data(), cost.data(), D, scale_exponent);
                CUDA_CHECK_LAST_ERROR(pairwise_cost_tc_kernel);
            },
            "emb_half"_a, "row_norms"_a, "emb_orig"_a, "cidx_l"_a, "f_off"_a,
            "cidx_r"_a, "g_off"_a, "n"_a, "m"_a, "cost_off"_a, "tile_pair"_a,
            "tile_i0"_a, "tile_j0"_a, "cost"_a, "cost_tile"_a = COST_TILE_LARGE,
            "scale_exponent"_a = 0, "stream"_a = 0);
    }

    static void def_layout(nb::module_& m) {
        constexpr int BLOCK = SINKHORN_BLOCK;

        m.def(
            "build_layout",
            [](CArr<int> cat_offsets, CArr<int> cell_indices,
               CArr<int> rows_grp, CArr<int> cols_grp, CArr<int> n, CArr<int> m,
               CArr<int64_t> f_off, CArr<int64_t> g_off, CArr<int64_t> tile_off,
               CArr<int> ntn, CArr<int> ntm, Arr<int> cidx_l, Arr<int> cidx_r,
               Arr<int> tile_pair, Arr<int> tile_i0, Arr<int> tile_j0,
               int cost_tile, CArr<int64_t> loc_r, CArr<int64_t> loc_c,
               std::uintptr_t stream_ptr) {
                const int B = (int)n.shape(0);
                if (B == 0) return;
                auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                sinkhorn::build_layout_kernel<BLOCK><<<B, BLOCK, 0, stream>>>(
                    cat_offsets.data(), cell_indices.data(), rows_grp.data(),
                    cols_grp.data(), n.data(), m.data(), f_off.data(),
                    g_off.data(), tile_off.data(), ntn.data(), ntm.data(),
                    loc_r.size() ? loc_r.data() : nullptr,
                    loc_c.size() ? loc_c.data() : nullptr, cidx_l.data(),
                    cidx_r.data(), tile_pair.data(), tile_i0.data(),
                    tile_j0.data(), cost_tile);
                CUDA_CHECK_LAST_ERROR(build_layout_kernel);
            },
            "cat_offsets"_a, "cell_indices"_a, "rows_grp"_a, "cols_grp"_a,
            "n"_a, "m"_a, "f_off"_a, "g_off"_a, "tile_off"_a, "ntn"_a, "ntm"_a,
            "cidx_l"_a, "cidx_r"_a, "tile_pair"_a, "tile_i0"_a, "tile_j0"_a,
            "cost_tile"_a, "loc_r"_a, "loc_c"_a, "stream"_a = 0);
    }
};

template <typename Device>
void register_bindings(nb::module_& m) {
    using B = Bindings<Device>;
    B::template def_kernels<double>(m);
    B::template def_kernels<float>(m);
    B::template def_build_cost<float, float>(m);
    B::template def_build_cost<float, double>(m);
    B::template def_build_cost<double, float>(m);
    B::template def_build_cost<double, double>(m);
    B::def_layout(m);
}

NB_MODULE(_sinkhorn_cuda, m) {
    m.def(
        "device_limits",
        [](int dev) {
            const DeviceLimits lim = get_device_limits(dev);
            return nb::make_tuple(lim.sm_count, lim.l2_bytes,
                                  lim.block_fg_smem_f32, lim.block_fg_smem_f64);
        },
        "dev"_a);
    REGISTER_GPU_BINDINGS(register_bindings, m);
}

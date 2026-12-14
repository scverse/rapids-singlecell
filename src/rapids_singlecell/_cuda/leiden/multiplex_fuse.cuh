#pragma once

// Multiplex layer statistics, canonical k-way fusion, per-layer exact float64
// modularity, and the deterministic segmented reduction helper.

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "arena.cuh"
#include "kernels_ingest.cuh"

namespace leiden {

using namespace nb::literals;

// ---------------------------------------------------------------------------
// Deterministic segmented sum (also exposed for _leiden_multiplex_moves)
// ---------------------------------------------------------------------------

__global__ void multiplex_segment_sum_kernel(const double* values,
                                             const i64* starts, double* out,
                                             const double* tiles, int tile,
                                             i64 groups, i64 entries) {
    const int lane = threadIdx.x % 32;
    for (i64 warp = (i64(blockIdx.x) * blockDim.x + threadIdx.x - lane);
         warp < groups; warp += i64(gridDim.x) * blockDim.x) {
        const i64 g = warp + lane;
        const i64 begin = g < groups ? starts[g] : entries;
        const i64 end = g + 1 < groups ? starts[g + 1] : entries;
        if (g < groups && (begin < 0 || end < begin || end > entries)) {
            out[g] = NAN;
        } else if (g < groups && end - begin <= 16) {
            double sum = 0.0;
            for (i64 i = begin; i < end; ++i) sum = __dadd_rn(sum, values[i]);
            out[g] = sum;
        }
        unsigned pending =
            __ballot_sync(kFullMask, begin >= 0 && end <= entries &&
                                         end >= begin && end - begin > 16);
        while (pending) {
            const int leader = __ffs(pending) - 1;
            i64 first = __shfl_sync(kFullMask, begin, leader);
            const i64 last = __shfl_sync(kFullMask, end, leader);
            double sum = 0.0;
            if (tiles && last - first >= 2LL * tile) {
                const i64 first_tile = (first + tile - 1) / tile;
                const i64 last_tile = last / tile;
                for (i64 i = first + lane; i < first_tile * tile; i += 32)
                    sum = __dadd_rn(sum, values[i]);
                for (i64 i = first_tile + lane; i < last_tile; i += 32)
                    sum = __dadd_rn(sum, tiles[i]);
                first = last_tile * tile;
            }
            for (i64 i = first + lane; i < last; i += 32)
                sum = __dadd_rn(sum, values[i]);
            for (int offset = 16; offset; offset /= 2)
                sum = __dadd_rn(sum, __shfl_down_sync(kFullMask, sum, offset));
            if (lane == 0) out[warp + leader] = sum;
            pending &= pending - 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Type-erased canonical CSR layer view (device or ATS-host)
// ---------------------------------------------------------------------------

struct MpxLayerView {
    const void* indptr = nullptr;
    const void* indices = nullptr;
    const void* data = nullptr;
    i64 n = 0;
    i64 nnz = 0;
    double scale = 1.0;
    int val_shift = 0;
    bool ip64 = false;
    bool ix64 = false;
    bool wf64 = false;
    bool weighted = true;

    __device__ __forceinline__ i64 get_indptr(i64 i) const {
        return ip64 ? static_cast<const i64*>(indptr)[i]
                    : static_cast<i64>(static_cast<const int*>(indptr)[i]);
    }
    __device__ __forceinline__ int get_col(i64 j) const {
        return ix64 ? static_cast<int>(static_cast<const i64*>(indices)[j])
                    : static_cast<const int*>(indices)[j];
    }
    __device__ __forceinline__ i64 get_col_i64(i64 j) const {
        return ix64 ? static_cast<const i64*>(indices)[j]
                    : static_cast<i64>(static_cast<const int*>(indices)[j]);
    }
    __device__ __forceinline__ double get_raw_val(i64 j) const {
        return wf64 ? static_cast<const double*>(data)[j]
                    : static_cast<double>(static_cast<const float*>(data)[j]);
    }
    __device__ __forceinline__ double get_val(i64 j) const {
        if (!weighted) {
            const bool nz = wf64 ? (static_cast<const double*>(data)[j] != 0.0)
                                 : (static_cast<const float*>(data)[j] != 0.0f);
            return nz ? 1.0 : 0.0;
        }
        const double w = get_raw_val(j);
        if (!(w > 0.0)) return 0.0;
        if (val_shift == 0) return w;
        const double sw = scalbn(w, val_shift);
        return sw > 0.0 ? sw : __longlong_as_double(1ll);
    }
};

constexpr u32 kMpxErrIndptr = 1u << 0;
constexpr u32 kMpxErrIndices = 1u << 1;
constexpr u32 kMpxErrData = 1u << 2;
constexpr u32 kMpxErrKnorm = 1u << 3;
constexpr u32 kMpxErrAlpha = 1u << 4;
constexpr u32 kMpxErrLabels = 1u << 5;
constexpr u32 kMpxErrKraw = 1u << 6;

template <typename Arr>
inline void mpx_require_current_device(const Arr& arr, int cur_dev,
                                       const char* name) {
    const int dt = arr.device_type();
    if (dt != nb::device::cuda::value &&
        dt != nb::device::cuda_managed::value) {
        throw std::invalid_argument(
            std::string("leiden: ") + name +
            " must be a CUDA array on the current device");
    }
    if (dt == nb::device::cuda::value && arr.device_id() != cur_dev) {
        throw std::invalid_argument(
            std::string("leiden: ") + name + " is on CUDA device " +
            std::to_string(arr.device_id()) + ", expected current device " +
            std::to_string(cur_dev));
    }
}

template <typename Arr>
inline void mpx_require_cpu_or_current_device(const Arr& arr, int cur_dev,
                                              const char* name) {
    if (arr.device_type() == nb::device::cpu::value) return;
    mpx_require_current_device(arr, cur_dev, name);
}

inline void mpx_throw_validation_error(u32 err, const char* fn) {
    if (!err) return;
    if (err & kMpxErrIndptr) {
        throw std::invalid_argument(
            std::string(fn) +
            ": invalid CSR indptr (must satisfy indptr[0] == 0, "
            "indptr[n] == nnz, and 0 <= indptr[v] <= indptr[v+1] <= nnz)");
    }
    if (err & kMpxErrIndices) {
        throw std::invalid_argument(
            std::string(fn) +
            ": invalid CSR indices (must satisfy 0 <= indices[j] < n)");
    }
    if (err & kMpxErrData) {
        throw std::invalid_argument(
            std::string(fn) +
            ": invalid CSR data (weights must be finite and non-negative)");
    }
    if (err & kMpxErrKnorm) {
        throw std::invalid_argument(
            std::string(fn) +
            ": invalid k_norm (values must be finite and non-negative)");
    }
    if (err & kMpxErrAlpha) {
        throw std::invalid_argument(
            std::string(fn) +
            ": invalid alpha (values must be finite and non-negative)");
    }
    if (err & kMpxErrLabels) {
        throw std::invalid_argument(
            std::string(fn) +
            ": invalid labels (must satisfy 0 <= labels[v] < C)");
    }
    if (err & kMpxErrKraw) {
        throw std::invalid_argument(
            std::string(fn) +
            ": invalid k_raw (values must be finite and non-negative)");
    }
}

__global__ void mpx_validate_layer_view_kernel(
    MpxLayerView g, const int* __restrict__ labels, i64 C,
    const double* __restrict__ k_raw, u32* __restrict__ err_flags,
    const double* __restrict__ k_in_raw = nullptr) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    const i64 tid0 = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u32 local_err = 0u;
    if (tid0 == 0) {
        if (g.get_indptr(0) != 0 || g.get_indptr(g.n) != g.nnz)
            local_err |= kMpxErrIndptr;
    }
    for (i64 v = tid0; v < g.n; v += stride) {
        const i64 b = g.get_indptr(v);
        const i64 e = g.get_indptr(v + 1);
        if (b < 0 || e < b || e > g.nnz) local_err |= kMpxErrIndptr;
        if (labels != nullptr) {
            const int c = labels[v];
            if (c < 0 || static_cast<i64>(c) >= C) local_err |= kMpxErrLabels;
        }
        if (k_raw != nullptr) {
            const double kv = k_raw[v];
            if (!isfinite(kv) || kv < 0.0) local_err |= kMpxErrKraw;
        }
        if (k_in_raw != nullptr) {
            const double kv = k_in_raw[v];
            if (!isfinite(kv) || kv < 0.0) local_err |= kMpxErrKraw;
        }
    }
    for (i64 j = tid0; j < g.nnz; j += stride) {
        const i64 u = g.get_col_i64(j);
        if (u < 0 || u >= g.n) local_err |= kMpxErrIndices;
        if (g.weighted) {
            const double w = g.get_raw_val(j);
            if (!isfinite(w) || w < 0.0) local_err |= kMpxErrData;
        }
    }
    if (local_err) atomicOr(err_flags, local_err);
}

inline MpxLayerView make_layer_view(const any_ro_array& indptr,
                                    const any_ro_array& indices,
                                    const any_ro_array& data, bool weighted,
                                    double scale = 1.0, int val_shift = 0) {
    nb_require(indptr.ndim() == 1 && indptr.size() >= 1,
               "indptr must be 1-D with n + 1 entries");
    nb_require(indices.ndim() == 1 && data.ndim() == 1 &&
                   indices.size() == data.size(),
               "indices and data must be 1-D with equal length");
    nb_require(std::isfinite(scale) && scale >= 0.0,
               "scale must be finite and non-negative");
    const int cur_dev = current_cuda_device();
    auto check_dev = [&](const any_ro_array& a, const char* name) {
        if (a.device_type() == nb::device::cpu::value) {
            require_pageable_access();
        } else {
            mpx_require_current_device(a, cur_dev, name);
        }
    };
    check_dev(indptr, "indptr");
    check_dev(indices, "indices");
    check_dev(data, "data");

    MpxLayerView v;
    v.indptr = indptr.data();
    v.indices = indices.data();
    v.data = data.data();
    v.n = static_cast<i64>(indptr.size()) - 1;
    nb_require(v.n < kMaxVertices, "graph too large: n must be < 2^30");
    v.nnz = static_cast<i64>(indices.size());
    v.scale = scale;
    v.val_shift = val_shift;
    v.weighted = weighted;

    if (indptr.dtype() == nb::dtype<int32_t>()) {
        v.ip64 = false;
        check_ptr_alignment(v.indptr, alignof(int32_t), "indptr");
    } else if (indptr.dtype() == nb::dtype<int64_t>()) {
        v.ip64 = true;
        check_ptr_alignment(v.indptr, alignof(int64_t), "indptr");
    } else {
        throw std::invalid_argument("leiden: indptr must be int32 or int64");
    }

    if (indices.dtype() == nb::dtype<int32_t>()) {
        v.ix64 = false;
        if (v.nnz > 0)
            check_ptr_alignment(v.indices, alignof(int32_t), "indices");
    } else if (indices.dtype() == nb::dtype<int64_t>()) {
        v.ix64 = true;
        if (v.nnz > 0)
            check_ptr_alignment(v.indices, alignof(int64_t), "indices");
    } else {
        throw std::invalid_argument("leiden: indices must be int32 or int64");
    }

    if (data.dtype() == nb::dtype<float>()) {
        v.wf64 = false;
        if (v.nnz > 0) check_ptr_alignment(v.data, alignof(float), "data");
    } else if (data.dtype() == nb::dtype<double>()) {
        v.wf64 = true;
        if (v.nnz > 0) check_ptr_alignment(v.data, alignof(double), "data");
    } else {
        throw std::invalid_argument("leiden: data must be float32 or float64");
    }

    return v;
}

// ---------------------------------------------------------------------------
// Deterministic double warp reductions (with explicit _rn)
// ---------------------------------------------------------------------------

__device__ __forceinline__ double warp_sum_rn(double x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1)
        x = __dadd_rn(x, __shfl_xor_sync(kFullMask, x, o));
    return x;
}

__device__ __forceinline__ double warp_min_pos(double x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) {
        const double y = __shfl_xor_sync(kFullMask, x, o);
        if (y < x) x = y;
    }
    return x;
}

// ---------------------------------------------------------------------------
// Layer stats: k_raw[v], volume (TREE1024), min_edge, min_k, heavy rows
// ---------------------------------------------------------------------------

struct MpxStatsOut {
    double volume;
    double min_edge;
    double min_k;
    int n_heavy;
    int pad;
};

__global__ void mpx_layer_stats_normal_kernel(MpxLayerView g,
                                              double* __restrict__ k_out,
                                              double* __restrict__ row_min,
                                              int* __restrict__ heavy_rows,
                                              int* __restrict__ n_heavy) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 v = warp0; v < g.n; v += nwarps) {
        const i64 b = g.get_indptr(v);
        const i64 e = g.get_indptr(v + 1);
        if (e - b > kHeavyRowDeg) {
            if (lane == 0) {
                const int pos = atomicAdd(n_heavy, 1);
                heavy_rows[pos] = static_cast<int>(v);
                k_out[v] = 0.0;
                row_min[v] = DBL_MAX;
            }
            continue;
        }
        double sum = 0.0;
        double mn = DBL_MAX;
        for (i64 j = b + lane; j < e; j += kWarp) {
            const int u = g.get_col(j);
            if (u == v) continue;
            const double w = g.get_val(j);
            if (w > 0.0) {
                sum = __dadd_rn(sum, w);
                if (w < mn) mn = w;
            }
        }
        sum = warp_sum_rn(sum);
        mn = warp_min_pos(mn);
        if (lane == 0) {
            k_out[v] = sum;
            row_min[v] = mn;
        }
    }
}

__global__ void __launch_bounds__(kTreeThreads)
    mpx_layer_stats_heavy_kernel(MpxLayerView g,
                                 const int* __restrict__ heavy_rows,
                                 int n_heavy, double* __restrict__ k_out,
                                 double* __restrict__ row_min) {
    __shared__ double smem[kTreeThreads];
    __shared__ double smin[kTreeThreads];
    const int tid = threadIdx.x;
    for (int hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
        const i64 v = heavy_rows[hi];
        const i64 b = g.get_indptr(v);
        const i64 e = g.get_indptr(v + 1);
        double acc = 0.0;
        double mn = DBL_MAX;
        for (i64 j = b + tid; j < e; j += kTreeThreads) {
            const int u = g.get_col(j);
            if (u == v) continue;
            const double w = g.get_val(j);
            if (w > 0.0) {
                acc = __dadd_rn(acc, w);
                if (w < mn) mn = w;
            }
        }
        const double sum = tree1024_finish(acc, smem);
        smin[tid] = mn;
        __syncthreads();
#pragma unroll 1
        for (int w = kTreeThreads / 2; w >= 1; w >>= 1) {
            if (tid < w && smin[tid + w] < smin[tid]) smin[tid] = smin[tid + w];
            __syncthreads();
        }
        if (tid == 0) {
            k_out[v] = sum;
            row_min[v] = smin[0];
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kTreeThreads)
    mpx_layer_stats_reduce_kernel(const double* __restrict__ k_out,
                                  const double* __restrict__ row_min, i64 n,
                                  MpxStatsOut* out) {
    __shared__ double smem[kTreeThreads];
    __shared__ double smin_e[kTreeThreads];
    __shared__ double smin_k[kTreeThreads];
    const int tid = threadIdx.x;
    double acc = 0.0;
    double mne = DBL_MAX;
    double mnk = DBL_MAX;
    for (i64 v = tid; v < n; v += kTreeThreads) {
        const double kv = k_out[v];
        acc = __dadd_rn(acc, kv);
        if (kv > 0.0 && kv < mnk) mnk = kv;
        const double rm = row_min[v];
        if (rm < mne) mne = rm;
    }
    const double vol = tree1024_finish(acc, smem);
    smin_e[tid] = mne;
    smin_k[tid] = mnk;
    __syncthreads();
#pragma unroll 1
    for (int w = kTreeThreads / 2; w >= 1; w >>= 1) {
        if (tid < w) {
            if (smin_e[tid + w] < smin_e[tid]) smin_e[tid] = smin_e[tid + w];
            if (smin_k[tid + w] < smin_k[tid]) smin_k[tid] = smin_k[tid + w];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out->volume = vol;
        out->min_edge = smin_e[0] < DBL_MAX ? smin_e[0] : 0.0;
        out->min_k = smin_k[0] < DBL_MAX ? smin_k[0] : 0.0;
    }
}

// ---------------------------------------------------------------------------
// Layer fusion: k-way merge (normal rows) + stable CUB radix sort (heavy rows)
// ---------------------------------------------------------------------------

constexpr int kFuseMaxInlineLayers = 16;
constexpr i64 kFuseHeavyDeg = 1024;
constexpr i64 kFuseMinChunkEdges = 65536;
constexpr i64 kFuseHeavyChunkEdges = 1000000;
constexpr i64 kFuseMaxChunkSegs = 1000000;

struct MpxAllocBudgetInfo {
    std::size_t pool_free = 0;
    std::size_t pool_limit = 0;
    std::size_t pool_used = 0;
    bool is_memory_pool = false;
};

inline MpxAllocBudgetInfo mpx_active_allocator_info() {
    MpxAllocBudgetInfo info;
    try {
        nb::object cuda_mod = nb::module_::import_("cupy").attr("cuda");
        nb::object alloc = cuda_mod.attr("get_allocator")();
        nb::object owner = nb::getattr(alloc, "__self__", nb::none());
        nb::object mp_cls = cuda_mod.attr("MemoryPool");
        const int is_mp = PyObject_IsInstance(owner.ptr(), mp_cls.ptr());
        if (is_mp < 0) {
            PyErr_Clear();
        } else if (is_mp == 1) {
            info.is_memory_pool = true;
            info.pool_free = nb::cast<std::size_t>(owner.attr("free_bytes")());
            info.pool_limit = nb::cast<std::size_t>(owner.attr("get_limit")());
            info.pool_used = nb::cast<std::size_t>(owner.attr("used_bytes")());
        }
    } catch (...) {
        return MpxAllocBudgetInfo{};
    }
    return info;
}

inline i64 mpx_fuse_chunk_edge_budget(const MpxAllocBudgetInfo& alloc_info) {
    std::size_t driver_free = 0, total_vram = 0;
    i64 budget = kFuseHeavyChunkEdges;
    if (cudaMemGetInfo(&driver_free, &total_vram) == cudaSuccess) {
        std::size_t avail_b = driver_free;
        if (alloc_info.is_memory_pool) {
            const std::size_t pool_free = alloc_info.pool_free;
            const std::size_t sum_b =
                (pool_free >
                 std::numeric_limits<std::size_t>::max() - driver_free)
                    ? std::numeric_limits<std::size_t>::max()
                    : (driver_free + pool_free);
            if (alloc_info.pool_limit > 0) {
                const std::size_t limit_rem =
                    (alloc_info.pool_limit > alloc_info.pool_used)
                        ? (alloc_info.pool_limit - alloc_info.pool_used)
                        : 0;
                avail_b = std::min(sum_b, limit_rem);
            } else {
                avail_b = std::min(total_vram, sum_b);
            }
        }
        // Cap temporary scratch (~64 B/edge including CUB) to <= 1/8 of
        // effective available bytes for the active allocator.
        const i64 vram_cap = static_cast<i64>(avail_b / (8ull * 64ull));
        budget = std::min(budget, std::max<i64>(kFuseMinChunkEdges, vram_cap));
    }
    return budget;
}

inline std::size_t mpx_parse_typestr_itemsize(nb::handle iface,
                                              nb::handle obj) {
    if (nb::isinstance<nb::dict>(iface)) {
        nb::dict d = nb::borrow<nb::dict>(iface);
        if (d.contains("typestr")) {
            nb::object ts_obj = d["typestr"];
            if (nb::isinstance<nb::str>(ts_obj)) {
                const std::string ts = nb::cast<std::string>(ts_obj);
                if (ts.size() >= 3) {
                    std::size_t val = 0;
                    bool ok = true;
                    for (std::size_t i = 2; i < ts.size(); ++i) {
                        if (ts[i] < '0' || ts[i] > '9') {
                            ok = false;
                            break;
                        }
                        val = val * 10 + static_cast<std::size_t>(ts[i] - '0');
                    }
                    if (ok && val > 0) return val;
                }
            }
        }
    }
    if (nb::hasattr(obj, "dtype")) {
        nb::object dt = obj.attr("dtype");
        if (nb::hasattr(dt, "itemsize")) {
            return nb::cast<std::size_t>(dt.attr("itemsize"));
        }
    }
    return 0;
}

inline void mpx_validate_array_interface(nb::dict iface, nb::handle obj,
                                         const char* name) {
    if (!iface.contains("shape") || !iface.contains("data")) return;
    nb::object shape_obj = iface["shape"];
    nb::object data_obj = iface["data"];
    if (shape_obj.is_none() || data_obj.is_none()) return;

    i64 total_size = 1;
    for (nb::handle dim_h : shape_obj) {
        const i64 d = nb::cast<i64>(dim_h);
        if (d < 0) {
            throw nb::value_error(
                (std::string("leiden: ") + name + " has negative dimension")
                    .c_str());
        }
        if (d == 0) {
            total_size = 0;
        } else if (total_size > 0 &&
                   total_size <= std::numeric_limits<i64>::max() / d) {
            total_size *= d;
        }
    }
    if (total_size == 0) return;

    const std::size_t itemsize = mpx_parse_typestr_itemsize(iface, obj);
    if (itemsize <= 1) return;

    if (nb::isinstance<nb::tuple>(data_obj) ||
        nb::isinstance<nb::list>(data_obj)) {
        nb::sequence data_seq = nb::borrow<nb::sequence>(data_obj);
        if (nb::len(data_seq) >= 1 && !data_seq[0].is_none()) {
            const auto ptr = nb::cast<std::uintptr_t>(data_seq[0]);
            if ((ptr % itemsize) != 0) {
                throw nb::value_error(
                    (std::string("leiden: ") + name +
                     " buffer must be aligned to its element size (" +
                     std::to_string(itemsize) + " bytes)")
                        .c_str());
            }
        }
    }

    if (iface.contains("strides")) {
        nb::object strides_obj = iface["strides"];
        if (!strides_obj.is_none()) {
            for (nb::handle st_h : strides_obj) {
                const i64 st = nb::cast<i64>(st_h);
                if (st % static_cast<i64>(itemsize) != 0) {
                    throw nb::value_error(
                        (std::string("leiden: ") + name +
                         " byte strides must be multiples of its element size "
                         "(" +
                         std::to_string(itemsize) + " bytes)")
                            .c_str());
                }
            }
        }
    }
}

inline void mpx_validate_raw_array_layout(nb::handle obj, const char* name) {
    if (obj.is_none()) return;
    nb::object sys_modules = nb::module_::import_("sys").attr("modules");
    if (nb::isinstance<nb::dict>(sys_modules)) {
        nb::dict mods = nb::borrow<nb::dict>(sys_modules);
        if (mods.contains("torch")) {
            nb::object torch_mod = mods["torch"];
            if (!torch_mod.is_none() && nb::hasattr(torch_mod, "Tensor") &&
                nb::isinstance(obj, torch_mod.attr("Tensor"))) {
                const i64 numel = nb::cast<i64>(obj.attr("numel")());
                const std::size_t elem_size =
                    nb::cast<std::size_t>(obj.attr("element_size")());
                if (numel > 0 && elem_size > 1) {
                    const auto ptr =
                        nb::cast<std::uintptr_t>(obj.attr("data_ptr")());
                    if ((ptr % elem_size) != 0) {
                        throw nb::value_error(
                            (std::string("leiden: ") + name +
                             " buffer must be aligned to its element size (" +
                             std::to_string(elem_size) + " bytes)")
                                .c_str());
                    }
                }
                return;
            }
        }
    }
    if (nb::hasattr(obj, "__cuda_array_interface__")) {
        nb::object iface = obj.attr("__cuda_array_interface__");
        if (nb::isinstance<nb::dict>(iface)) {
            mpx_validate_array_interface(nb::borrow<nb::dict>(iface), obj,
                                         name);
        }
        return;
    }
    if (nb::hasattr(obj, "__array_interface__")) {
        nb::object iface = obj.attr("__array_interface__");
        if (nb::isinstance<nb::dict>(iface)) {
            mpx_validate_array_interface(nb::borrow<nb::dict>(iface), obj,
                                         name);
        }
        return;
    }
}

template <typename NdArrayT>
inline NdArrayT mpx_cast_ndarray_noconvert(nb::handle obj, const char* name) {
    mpx_validate_raw_array_layout(obj, name);
    NdArrayT out;
    if (!nb::try_cast<NdArrayT>(obj, out, /*convert=*/false)) {
        throw nb::type_error(
            (std::string("leiden: ") + name +
             " must be a C-contiguous array of the expected dtype")
                .c_str());
    }
    return out;
}

inline cudaStream_t mpx_producer_stream_for_obj(nb::handle obj, int dev) {
    nb::object cp_mod = nb::module_::import_("cupy");
    if (nb::isinstance(obj, cp_mod.attr("ndarray"))) {
        const auto ptr = nb::cast<std::uintptr_t>(
            cp_mod.attr("cuda").attr("get_current_stream")().attr("ptr"));
        return reinterpret_cast<cudaStream_t>(ptr);
    }
    nb::object sys_modules = nb::module_::import_("sys").attr("modules");
    if (nb::isinstance<nb::dict>(sys_modules)) {
        nb::dict mods = nb::borrow<nb::dict>(sys_modules);
        if (mods.contains("torch")) {
            nb::object torch_mod = mods["torch"];
            if (!torch_mod.is_none() && nb::hasattr(torch_mod, "Tensor") &&
                nb::isinstance(obj, torch_mod.attr("Tensor"))) {
                const auto ptr = nb::cast<std::uintptr_t>(
                    torch_mod.attr("cuda").attr("current_stream")(dev).attr(
                        "cuda_stream"));
                return reinterpret_cast<cudaStream_t>(ptr);
            }
        }
    }
    throw nb::value_error(
        "Cannot determine producer CUDA stream for implicit GPU conversion; "
        "pass a contiguous CuPy array or torch.Tensor.");
}

inline void mpx_record_producer_stream(std::vector<cudaStream_t>& streams,
                                       cudaStream_t prod_s) {
    if (std::find(streams.begin(), streams.end(), prod_s) == streams.end()) {
        streams.push_back(prod_s);
    }
}

template <typename NdArrayT>
inline NdArrayT mpx_cast_ndarray_track_gpu_convert(
    nb::handle obj, int cur_dev, std::vector<cudaStream_t>& producer_streams,
    const char* name) {
    mpx_validate_raw_array_layout(obj, name);
    NdArrayT out;
    if (nb::try_cast<NdArrayT>(obj, out, /*convert=*/false)) {
        return out;
    }

    bool src_is_gpu = false;
    int src_dev_type = 0;
    int src_dev_id = cur_dev;
    {
        nb::ndarray<nb::ro> raw_view;
        if (nb::try_cast<nb::ndarray<nb::ro>>(obj, raw_view,
                                              /*convert=*/false)) {
            const int rdt = raw_view.device_type();
            if (is_gpu_device_type(rdt)) {
                src_is_gpu = true;
                src_dev_type = rdt;
                src_dev_id = raw_view.device_id();
            }
        }
    }
    if (!src_is_gpu && nb::hasattr(obj, "__dlpack_device__")) {
        nb::object dev_obj = obj.attr("__dlpack_device__")();
        if (nb::isinstance<nb::tuple>(dev_obj) ||
            nb::isinstance<nb::list>(dev_obj)) {
            nb::sequence dev_seq = nb::borrow<nb::sequence>(dev_obj);
            int rdt = 0;
            int rid = cur_dev;
            if (nb::len(dev_seq) >= 2 && nb::try_cast<int>(dev_seq[0], rdt) &&
                nb::try_cast<int>(dev_seq[1], rid) && is_gpu_device_type(rdt)) {
                src_is_gpu = true;
                src_dev_type = rdt;
                src_dev_id = rid;
            }
        }
    }
    if (!src_is_gpu && nb::hasattr(obj, "__cuda_array_interface__")) {
        src_is_gpu = true;
        src_dev_type = nb::device::cuda::value;
        src_dev_id = cur_dev;
    }

    bool has_pre_stream = false;
    cudaStream_t pre_stream = nullptr;
    if (src_is_gpu) {
        const int query_dev =
            (src_dev_type == nb::device::cuda::value && src_dev_id >= 0)
                ? src_dev_id
                : cur_dev;
        pre_stream = mpx_producer_stream_for_obj(obj, query_dev);
        has_pre_stream = true;
        if (src_dev_type == nb::device::cuda::value && src_dev_id != cur_dev) {
            throw std::invalid_argument(
                std::string("leiden: ") + name + " is on CUDA device " +
                std::to_string(src_dev_id) + ", expected current device " +
                std::to_string(cur_dev));
        }
    }

    out = nb::cast<NdArrayT>(obj);
    const int dt = out.device_type();
    if (is_gpu_device_type(dt)) {
        if (dt == nb::device::cuda::value && out.device_id() != cur_dev) {
            return out;
        }
        const cudaStream_t prod_s =
            has_pre_stream ? pre_stream
                           : mpx_producer_stream_for_obj(obj, cur_dev);
        mpx_record_producer_stream(producer_streams, prod_s);
    }
    return out;
}

inline void mpx_order_stream_before(cudaStream_t prod_s, cudaStream_t exec_s) {
    if (prod_s == exec_s) return;
    cudaEvent_t ev = nullptr;
    cuda_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming),
               "multiplex: create stream order event");
    cudaError_t rec_err = cudaEventRecord(ev, prod_s);
    cudaError_t wait_err =
        (rec_err == cudaSuccess) ? cudaStreamWaitEvent(exec_s, ev, 0) : rec_err;
    cudaError_t destroy_err = cudaEventDestroy(ev);
    cuda_check(rec_err, "multiplex: record producer stream event");
    cuda_check(wait_err, "multiplex: wait producer stream event");
    cuda_check(destroy_err, "multiplex: destroy stream order event");
}

inline void mpx_order_streams_before(
    const std::vector<cudaStream_t>& producer_streams, cudaStream_t exec_s) {
    for (cudaStream_t prod_s : producer_streams) {
        mpx_order_stream_before(prod_s, exec_s);
    }
}

template <bool kWrite>
__device__ __forceinline__ i64 mpx_kway_merge_row(
    const MpxLayerView* __restrict__ layers, int L, i64 v, i64 out_off,
    int* __restrict__ out_idx, double* __restrict__ out_w) {
    i64 pos[kFuseMaxInlineLayers];
    i64 end[kFuseMaxInlineLayers];
    int col[kFuseMaxInlineLayers];
    double val[kFuseMaxInlineLayers];

    auto advance = [&](int l) {
        i64 p = pos[l];
        const i64 e = end[l];
        while (p < e) {
            const int u = layers[l].get_col(p);
            if (u != v) {
                const double w = layers[l].get_val(p);
                if (w > 0.0) {
                    pos[l] = p;
                    col[l] = u;
                    val[l] = w;
                    return;
                }
            }
            ++p;
        }
        pos[l] = e;
        col[l] = INT_MAX;
        val[l] = 0.0;
    };

    for (int l = 0; l < L; ++l) {
        pos[l] = layers[l].get_indptr(v);
        end[l] = layers[l].get_indptr(v + 1);
        advance(l);
    }

    i64 cnt = 0;
    while (true) {
        int mn = INT_MAX;
        for (int l = 0; l < L; ++l) {
            if (col[l] < mn) mn = col[l];
        }
        if (mn == INT_MAX) break;
        double sum = 0.0;
        for (int l = 0; l < L; ++l) {
            if (col[l] == mn) {
                if constexpr (kWrite)
                    sum = __dadd_rn(sum, __dmul_rn(layers[l].scale, val[l]));
                ++pos[l];
                advance(l);
            }
        }
        if constexpr (kWrite) {
            out_idx[out_off + cnt] = mn;
            out_w[out_off + cnt] = sum;
        }
        ++cnt;
    }
    return cnt;
}

__global__ void mpx_fuse_count_normal_kernel(
    const MpxLayerView* __restrict__ layers, int L, i64 n,
    i64* __restrict__ deg_out, int* __restrict__ heavy_rows,
    int* __restrict__ n_heavy) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        i64 tot = 0;
        for (int l = 0; l < L; ++l)
            tot += layers[l].get_indptr(v + 1) - layers[l].get_indptr(v);
        if (tot == 0) {
            deg_out[v] = 0;
            continue;
        }
        if (L > kFuseMaxInlineLayers || tot > kFuseHeavyDeg) {
            const int p = atomicAdd(n_heavy, 1);
            heavy_rows[p] = static_cast<int>(v);
            deg_out[v] = 0;
            continue;
        }
        deg_out[v] =
            mpx_kway_merge_row<false>(layers, L, v, 0, nullptr, nullptr);
    }
}

__global__ void mpx_fuse_fill_normal_kernel(
    const MpxLayerView* __restrict__ layers, int L, i64 n,
    const i64* __restrict__ indptr_out, int* __restrict__ indices_out,
    double* __restrict__ weights_out) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        i64 tot = 0;
        for (int l = 0; l < L; ++l)
            tot += layers[l].get_indptr(v + 1) - layers[l].get_indptr(v);
        if (tot == 0 || L > kFuseMaxInlineLayers || tot > kFuseHeavyDeg)
            continue;
        mpx_kway_merge_row<true>(layers, L, v, indptr_out[v], indices_out,
                                 weights_out);
    }
}

// Heavy-row emission in exact ascending (local_row, layer, edge_idx) order so
// stable CUB DeviceRadixSort by (local_row << 30 | col) keeps equal edges in
// exact ascending layer order.
__global__ void mpx_fuse_heavy_emit_kernel(
    const MpxLayerView* __restrict__ layers, int L,
    const int* __restrict__ chunk_rows, int n_chunk,
    const i64* __restrict__ seg_off,  // [n_chunk * L + 1]
    u64* __restrict__ keys, double* __restrict__ vals) {
    const i64 total_segs = static_cast<i64>(n_chunk) * L;
    for (i64 s = blockIdx.x; s < total_segs; s += gridDim.x) {
        const int lr = static_cast<int>(s / L);
        const int l = static_cast<int>(s % L);
        const i64 v = chunk_rows[lr];
        const i64 b = layers[l].get_indptr(v);
        const i64 e = layers[l].get_indptr(v + 1);
        const i64 dst0 = seg_off[s];
        const i64 len = e - b;
        const double sc = layers[l].scale;
        for (i64 i = threadIdx.x; i < len; i += blockDim.x) {
            const int u = layers[l].get_col(b + i);
            const double w = (u != v) ? layers[l].get_val(b + i) : 0.0;
            if (w > 0.0) {
                keys[dst0 + i] = (static_cast<u64>(lr) << 30) |
                                 static_cast<u64>(static_cast<u32>(u));
                vals[dst0 + i] = __dmul_rn(sc, w);
            } else {
                keys[dst0 + i] = ~0ull;
                vals[dst0 + i] = 0.0;
            }
        }
    }
}

__global__ void mpx_mark_unique_u64_kernel(const u64* __restrict__ keys,
                                           i64 count, int* __restrict__ flags) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const u64 k = keys[i];
        flags[i] = (k != ~0ull && (i == 0 || k != keys[i - 1])) ? 1 : 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) flags[count] = 0;
}

__global__ void mpx_scatter_starts_kernel(const int* __restrict__ flags,
                                          const i64* __restrict__ rank,
                                          i64 count, i64* __restrict__ starts) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        if (flags[i]) starts[rank[i]] = i;
    }
}

__global__ void mpx_fuse_heavy_reduce_kernel(const u64* __restrict__ keys,
                                             const double* __restrict__ vals,
                                             const i64* __restrict__ starts,
                                             i64 n_uniq, i64 valid_end,
                                             int* __restrict__ out_lr,
                                             int* __restrict__ out_col,
                                             double* __restrict__ out_w) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 g = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         g < n_uniq; g += stride) {
        const i64 b = starts[g];
        const i64 e = (g + 1 < n_uniq) ? starts[g + 1] : valid_end;
        double sum = 0.0;
        for (i64 i = b; i < e; ++i) sum = __dadd_rn(sum, vals[i]);
        const u64 k = keys[b];
        out_lr[g] = static_cast<int>(k >> 30);
        out_col[g] = static_cast<int>(k & ((1ull << 30) - 1ull));
        out_w[g] = sum;
    }
}

__global__ void mpx_fuse_heavy_count_per_row_kernel(
    const int* __restrict__ out_lr, i64 n_uniq,
    const int* __restrict__ chunk_rows, i64* __restrict__ deg_out) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_uniq; i += stride) {
        const int lr = out_lr[i];
        if (i == 0 || out_lr[i - 1] != lr) {
            // Binary search for end of lr run
            i64 lo = i, hi = n_uniq;
            while (lo + 1 < hi) {
                const i64 mid = lo + ((hi - lo) >> 1);
                if (out_lr[mid] == lr)
                    lo = mid;
                else
                    hi = mid;
            }
            deg_out[chunk_rows[lr]] = hi - i;
        }
    }
}

__global__ void mpx_fuse_heavy_scatter_kernel(
    const int* __restrict__ out_lr, const int* __restrict__ out_col,
    const double* __restrict__ out_w, i64 n_uniq,
    const int* __restrict__ chunk_rows, const i64* __restrict__ row_start_in_u,
    const i64* __restrict__ indptr_out, int* __restrict__ indices_out,
    double* __restrict__ weights_out) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_uniq; i += stride) {
        const int lr = out_lr[i];
        const i64 v = chunk_rows[lr];
        const i64 pos = indptr_out[v] + (i - row_start_in_u[lr]);
        indices_out[pos] = out_col[i];
        weights_out[pos] = out_w[i];
    }
}

__global__ void mpx_fuse_heavy_find_starts_kernel(
    const int* __restrict__ out_lr, i64 n_uniq,
    i64* __restrict__ row_start_in_u) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_uniq; i += stride) {
        const int lr = out_lr[i];
        if (i == 0 || out_lr[i - 1] != lr) row_start_in_u[lr] = i;
    }
}

// Find first ~0ull key (valid_end) in sorted u64 array
__global__ void mpx_find_valid_end_kernel(const u64* __restrict__ keys,
                                          i64 count, i64* __restrict__ out) {
    i64 lo = 0, hi = count;
    while (lo < hi) {
        const i64 mid = lo + ((hi - lo) >> 1);
        if (keys[mid] == ~0ull)
            hi = mid;
        else
            lo = mid + 1;
    }
    *out = lo;
}

// ---------------------------------------------------------------------------
// Single oversized heavy-row tiling & bit-exact sorted-run merging
// ---------------------------------------------------------------------------

struct MpxTileSeg {
    int layer;
    int pad;
    i64 src_off;
    i64 dst_off;
    i64 len;
};

__global__ void mpx_fuse_tile_emit_kernel(
    const MpxLayerView* __restrict__ layers, i64 v,
    const MpxTileSeg* __restrict__ segs, int n_segs, i64 tile_edges,
    u32* __restrict__ keys, double* __restrict__ vals) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < tile_edges; idx += stride) {
        int lo = 0, hi = n_segs - 1;
        while (lo < hi) {
            const int mid = lo + ((hi - lo + 1) >> 1);
            if (segs[mid].dst_off <= idx)
                lo = mid;
            else
                hi = mid - 1;
        }
        const MpxTileSeg& seg = segs[lo];
        const MpxLayerView& g = layers[seg.layer];
        const i64 j = g.get_indptr(v) + seg.src_off + (idx - seg.dst_off);
        const int u = g.get_col(j);
        const double w = (u != v) ? g.get_val(j) : 0.0;
        if (w > 0.0) {
            keys[idx] = static_cast<u32>(u);
            vals[idx] = __dmul_rn(g.scale, w);
        } else {
            keys[idx] = ~0u;
            vals[idx] = 0.0;
        }
    }
}

__global__ void mpx_mark_unique_u32_kernel(const u32* __restrict__ keys,
                                           i64 count, int* __restrict__ flags) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const u32 k = keys[i];
        flags[i] = (k != ~0u && (i == 0 || k != keys[i - 1])) ? 1 : 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) flags[count] = 0;
}

__global__ void mpx_find_valid_end_u32_kernel(const u32* __restrict__ keys,
                                              i64 count,
                                              i64* __restrict__ out) {
    i64 lo = 0, hi = count;
    while (lo < hi) {
        const i64 mid = lo + ((hi - lo) >> 1);
        if (keys[mid] == ~0u)
            hi = mid;
        else
            lo = mid + 1;
    }
    *out = lo;
}

__device__ __forceinline__ i64 mpx_lower_bound_i32(const int* __restrict__ a,
                                                   i64 n, int target) {
    i64 lo = 0, hi = n;
    while (lo < hi) {
        const i64 mid = lo + ((hi - lo) >> 1);
        if (a[mid] < target)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

__global__ void mpx_fuse_tile_reduce_first_kernel(
    const u32* __restrict__ keys, const double* __restrict__ vals,
    const i64* __restrict__ starts, i64 n_uniq, i64 valid_end,
    int* __restrict__ out_col, double* __restrict__ out_w) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 g = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         g < n_uniq; g += stride) {
        const i64 b = starts[g];
        const i64 e = (g + 1 < n_uniq) ? starts[g + 1] : valid_end;
        double sum = 0.0;
        for (i64 i = b; i < e; ++i) sum = __dadd_rn(sum, vals[i]);
        out_col[g] = static_cast<int>(keys[b]);
        out_w[g] = sum;
    }
}

__global__ void mpx_fuse_tile_update_acc_kernel(
    const u32* __restrict__ keys, const double* __restrict__ vals,
    const i64* __restrict__ starts, i64 n_uniq, i64 valid_end,
    const int* __restrict__ acc_col, i64 acc_len, double* __restrict__ acc_w,
    int* __restrict__ is_new) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 g = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         g < n_uniq; g += stride) {
        const i64 b = starts[g];
        const i64 e = (g + 1 < n_uniq) ? starts[g + 1] : valid_end;
        const int col = static_cast<int>(keys[b]);
        const i64 pos = mpx_lower_bound_i32(acc_col, acc_len, col);
        if (pos < acc_len && acc_col[pos] == col) {
            double sum = acc_w[pos];
            for (i64 i = b; i < e; ++i) sum = __dadd_rn(sum, vals[i]);
            acc_w[pos] = sum;
            is_new[g] = 0;
        } else {
            is_new[g] = 1;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) is_new[n_uniq] = 0;
}

__global__ void mpx_fuse_tile_extract_new_kernel(
    const u32* __restrict__ keys, const double* __restrict__ vals,
    const i64* __restrict__ starts, const int* __restrict__ is_new,
    const i64* __restrict__ new_rank, i64 n_uniq, i64 valid_end,
    int* __restrict__ new_col, double* __restrict__ new_w) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 g = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         g < n_uniq; g += stride) {
        if (!is_new[g]) continue;
        const i64 b = starts[g];
        const i64 e = (g + 1 < n_uniq) ? starts[g + 1] : valid_end;
        double sum = 0.0;
        for (i64 i = b; i < e; ++i) sum = __dadd_rn(sum, vals[i]);
        const i64 out_i = new_rank[g];
        new_col[out_i] = static_cast<int>(keys[b]);
        new_w[out_i] = sum;
    }
}

__global__ void mpx_fuse_merge_disjoint_kernel(
    const int* __restrict__ a_col, const double* __restrict__ a_w, i64 a_len,
    const int* __restrict__ b_col, const double* __restrict__ b_w, i64 b_len,
    int* __restrict__ out_col, double* __restrict__ out_w) {
    const i64 total = a_len + b_len;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 tid = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         tid < total; tid += stride) {
        if (tid < a_len) {
            const int c = a_col[tid];
            const i64 pos = tid + mpx_lower_bound_i32(b_col, b_len, c);
            out_col[pos] = c;
            out_w[pos] = a_w[tid];
        } else {
            const i64 j = tid - a_len;
            const int c = b_col[j];
            const i64 pos = j + mpx_lower_bound_i32(a_col, a_len, c);
            out_col[pos] = c;
            out_w[pos] = b_w[j];
        }
    }
}

__global__ void mpx_fuse_heavy_scatter_single_kernel(
    const int* __restrict__ out_col, const double* __restrict__ out_w,
    i64 n_uniq, int row, const i64* __restrict__ indptr_out,
    int* __restrict__ indices_out, double* __restrict__ weights_out) {
    const i64 base = indptr_out[row];
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_uniq; i += stride) {
        indices_out[base + i] = out_col[i];
        weights_out[base + i] = out_w[i];
    }
}

// ---------------------------------------------------------------------------
// Per-layer exact float64 normalized RB modularity
// ---------------------------------------------------------------------------

__global__ void mpx_layer_mod_rows_normal_kernel(MpxLayerView g,
                                                 const int* __restrict__ P,
                                                 double* __restrict__ row_l,
                                                 int* __restrict__ heavy_rows,
                                                 int* __restrict__ n_heavy) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 v = warp0; v < g.n; v += nwarps) {
        const i64 b = g.get_indptr(v);
        const i64 e = g.get_indptr(v + 1);
        if (e - b > kHeavyRowDeg) {
            if (lane == 0) {
                const int pos = atomicAdd(n_heavy, 1);
                heavy_rows[pos] = static_cast<int>(v);
                row_l[v] = 0.0;
            }
            continue;
        }
        const int pv = P[v];
        double acc = 0.0;
        for (i64 j = b + lane; j < e; j += kWarp) {
            const int u = g.get_col(j);
            if (u == v || P[u] != pv) continue;
            const double w = g.get_val(j);
            if (w > 0.0) acc = __dadd_rn(acc, w);
        }
        acc = warp_sum_rn(acc);
        if (lane == 0) row_l[v] = acc;
    }
}

__global__ void __launch_bounds__(kTreeThreads)
    mpx_layer_mod_rows_heavy_kernel(MpxLayerView g, const int* __restrict__ P,
                                    const int* __restrict__ heavy_rows,
                                    int n_heavy, double* __restrict__ row_l) {
    __shared__ double smem[kTreeThreads];
    const int tid = threadIdx.x;
    for (int hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
        const i64 v = heavy_rows[hi];
        const int pv = P[v];
        const i64 b = g.get_indptr(v);
        const i64 e = g.get_indptr(v + 1);
        double acc = 0.0;
        for (i64 j = b + tid; j < e; j += kTreeThreads) {
            const int u = g.get_col(j);
            if (u == v || P[u] != pv) continue;
            const double w = g.get_val(j);
            if (w > 0.0) acc = __dadd_rn(acc, w);
        }
        const double sum = tree1024_finish(acc, smem);
        if (tid == 0) row_l[v] = sum;
        __syncthreads();
    }
}

__global__ void mpx_pack_comm_v_kernel(const int* __restrict__ P, i64 n,
                                       u64* __restrict__ keys) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        keys[v] = (static_cast<u64>(static_cast<u32>(P[v])) << 32) |
                  static_cast<u64>(static_cast<u32>(v));
    }
}

__global__ void mpx_find_comm_bounds_kernel(const u64* __restrict__ sorted_keys,
                                            i64 n, i64* __restrict__ cstart,
                                            i64* __restrict__ cend) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const int c = static_cast<int>(sorted_keys[i] >> 32);
        if (i == 0 || static_cast<int>(sorted_keys[i - 1] >> 32) != c)
            cstart[c] = i;
        if (i + 1 == n || static_cast<int>(sorted_keys[i + 1] >> 32) != c)
            cend[c] = i + 1;
    }
}

__global__ void mpx_layer_comm_terms_kernel(const u64* __restrict__ sorted_keys,
                                            const i64* __restrict__ cstart,
                                            const i64* __restrict__ cend,
                                            const double* __restrict__ k_raw,
                                            const double* __restrict__ k_in_raw,
                                            i64 C, double volume,
                                            double* __restrict__ terms) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 c = warp0; c < C; c += nwarps) {
        const i64 b = cstart[c], e = cend[c];
        double sum_out = 0.0;
        double sum_in = 0.0;
        for (i64 i = b + lane; i < e; i += kWarp) {
            const int v = static_cast<int>(sorted_keys[i] & 0xffffffffull);
            sum_out = __dadd_rn(sum_out, k_raw[v]);
            if (k_in_raw != nullptr) sum_in = __dadd_rn(sum_in, k_in_raw[v]);
        }
        sum_out = warp_sum_rn(sum_out);
        if (k_in_raw != nullptr) sum_in = warp_sum_rn(sum_in);
        if (lane == 0 && (sum_out > 0.0 || sum_in > 0.0)) {
            const double x = __ddiv_rn(sum_out, volume);
            const double y =
                (k_in_raw != nullptr) ? __ddiv_rn(sum_in, volume) : x;
            // Key the reduction by minimum vertex, independent of community
            // numbering. The sign bit marks active communities even when
            // their penalty is zero (e.g. a directed source or sink).
            const int first = static_cast<int>(sorted_keys[b] & 0xffffffffull);
            terms[first] = -__dmul_rn(x, y);
        }
    }
}

__global__ void __launch_bounds__(kTreeThreads)
    mpx_layer_penalty_sum_kernel(const double* __restrict__ terms, i64 n,
                                 double* __restrict__ out) {
    __shared__ double smem[kTreeThreads];
    double acc = 0.0;
    int active = 0;
    for (i64 i = threadIdx.x; i < n; i += kTreeThreads) {
        const double term = terms[i];
        if (signbit(term)) {
            acc = __dadd_rn(acc, -term);
            ++active;
        }
    }
    const int occupied = __syncthreads_count(active > 0);
    const int multiple = __syncthreads_or(active > 1);
    const double sum = tree1024_finish(acc, smem);
    if (threadIdx.x == 0) {
        out[0] = sum;
        out[1] = occupied == 1 && !multiple;
    }
}

__global__ void __launch_bounds__(kTreeThreads)
    mpx_tree1024_sum_kernel(const double* __restrict__ a, i64 n,
                            double* __restrict__ out) {
    __shared__ double smem[kTreeThreads];
    double acc = 0.0;
    for (i64 i = threadIdx.x; i < n; i += kTreeThreads)
        acc = __dadd_rn(acc, a[i]);
    const double sum = tree1024_finish(acc, smem);
    if (threadIdx.x == 0) *out = sum;
}

__global__ void mpx_fill_k_norm_kernel(const double* __restrict__ k_raw, i64 n,
                                       int L, int l, double volume,
                                       double* __restrict__ k_norm) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        k_norm[v * L + l] = __ddiv_rn(k_raw[v], volume);
    }
}

// ---------------------------------------------------------------------------
// Host helpers for stats, fusion, and per-layer modularity
// ---------------------------------------------------------------------------

inline nb::dict run_multiplex_layer_stats(nb::handle indptr_obj,
                                          nb::handle indices_obj,
                                          nb::handle data_obj, bool use_weights,
                                          nb::handle k_out_obj,
                                          std::uintptr_t stream,
                                          int val_shift = 0) {
    auto indptr =
        mpx_cast_ndarray_noconvert<any_ro_array>(indptr_obj, "indptr");
    auto indices =
        mpx_cast_ndarray_noconvert<any_ro_array>(indices_obj, "indices");
    auto data = mpx_cast_ndarray_noconvert<any_ro_array>(data_obj, "data");
    auto k_out = mpx_cast_ndarray_noconvert<nb::ndarray<double, nb::c_contig>>(
        k_out_obj, "k_out");
    MpxLayerView g =
        make_layer_view(indptr, indices, data, use_weights, 1.0, val_shift);
    nb_require(k_out.ndim() == 1 && static_cast<i64>(k_out.size()) == g.n,
               "k_out must be 1-D of length n");
    const int cur_dev = current_cuda_device();
    mpx_require_current_device(k_out, cur_dev, "k_out");
    if (g.n > 0) {
        check_ptr_alignment(k_out.data(), alignof(double), "k_out");
        const auto dst = reinterpret_cast<std::uintptr_t>(k_out.data());
        auto overlaps = [&](const any_ro_array& input) {
            if (!input.size()) return false;
            const auto src = reinterpret_cast<std::uintptr_t>(input.data());
            return dst <= src ? src - dst < k_out.nbytes()
                              : dst - src < input.nbytes();
        };
        nb_require(!overlaps(indptr) && !overlaps(indices) && !overlaps(data),
                   "k_out must not overlap indptr, indices or data");
    }

    const auto s = (cudaStream_t)stream;
    CupyStreamScope stream_scope(s);
    auto empty = nb::module_::import_("cupy").attr("empty");
    nb::object err_o = empty(1, "uint32");
    auto err_buf = nb::cast<nb::ndarray<u32, nb::c_contig>>(err_o);
    u32 h_err = 0u;
    {
        nb::gil_scoped_release release;
        run_synced(s, [&] {
            cuda_check(cudaMemsetAsync(err_buf.data(), 0, sizeof(u32), s),
                       "multiplex_layer_stats: clear err");
            const i64 n_chk = std::max<i64>(std::max<i64>(g.n, g.nnz), 1);
            mpx_validate_layer_view_kernel<<<grid_items(n_chk), kBlock, 0, s>>>(
                g, nullptr, 0, nullptr, err_buf.data());
            CUDA_CHECK_LAST_ERROR(mpx_validate_layer_view_kernel);
            cuda_check(cudaMemcpyAsync(&h_err, err_buf.data(), sizeof(u32),
                                       cudaMemcpyDeviceToHost, s),
                       "multiplex_layer_stats: read err");
            cuda_check(cudaStreamSynchronize(s),
                       "multiplex_layer_stats: sync err");
        });
    }
    mpx_throw_validation_error(h_err, "multiplex_layer_stats");

    nb::dict res;
    if (g.n == 0 || g.nnz == 0) {
        if (g.n > 0) {
            nb::gil_scoped_release release;
            run_synced(s, [&] {
                cuda_check(
                    cudaMemsetAsync(
                        k_out.data(), 0,
                        static_cast<std::size_t>(g.n) * sizeof(double), s),
                    "multiplex_layer_stats: zero k_out");
                cuda_check(cudaStreamSynchronize(s),
                           "multiplex_layer_stats: sync empty");
            });
        }
        res["volume"] = 0.0;
        res["min_edge"] = 0.0;
        res["min_k"] = 0.0;
        res["has_heavy"] = false;
        return res;
    }

    nb::object row_min_o = empty(g.n, "float64");
    nb::object heavy_o = empty(g.n, "int32");
    nb::object out_o = empty(sizeof(MpxStatsOut), "uint8");
    auto row_min = nb::cast<nb::ndarray<double, nb::c_contig>>(row_min_o);
    auto heavy = nb::cast<nb::ndarray<int, nb::c_contig>>(heavy_o);
    auto out_buf = nb::cast<nb::ndarray<std::uint8_t, nb::c_contig>>(out_o);
    auto* d_out = reinterpret_cast<MpxStatsOut*>(out_buf.data());

    MpxStatsOut h{};
    {
        nb::gil_scoped_release release;
        run_synced(s, [&] {
            cuda_check(cudaMemsetAsync(d_out, 0, sizeof(MpxStatsOut), s),
                       "multiplex_layer_stats: clear out");
            mpx_layer_stats_normal_kernel<<<grid_rows(g.n), kBlock, 0, s>>>(
                g, k_out.data(), row_min.data(), heavy.data(), &d_out->n_heavy);
            CUDA_CHECK_LAST_ERROR(mpx_layer_stats_normal_kernel);
            cuda_check(cudaMemcpyAsync(&h.n_heavy, &d_out->n_heavy, sizeof(int),
                                       cudaMemcpyDeviceToHost, s),
                       "multiplex_layer_stats: copy n_heavy");
            cuda_check(cudaStreamSynchronize(s),
                       "multiplex_layer_stats: sync heavy");
            if (h.n_heavy > 0) {
                const unsigned gh = grid_resident(h.n_heavy, 1, 1);
                mpx_layer_stats_heavy_kernel<<<gh, kTreeThreads, 0, s>>>(
                    g, heavy.data(), h.n_heavy, k_out.data(), row_min.data());
                CUDA_CHECK_LAST_ERROR(mpx_layer_stats_heavy_kernel);
            }
            mpx_layer_stats_reduce_kernel<<<1, kTreeThreads, 0, s>>>(
                k_out.data(), row_min.data(), g.n, d_out);
            CUDA_CHECK_LAST_ERROR(mpx_layer_stats_reduce_kernel);
            cuda_check(cudaMemcpyAsync(&h, d_out, sizeof(MpxStatsOut),
                                       cudaMemcpyDeviceToHost, s),
                       "multiplex_layer_stats: copy out");
            cuda_check(cudaStreamSynchronize(s),
                       "multiplex_layer_stats: final sync");
        });
    }
    res["volume"] = h.volume;
    res["min_edge"] = h.min_edge;
    res["min_k"] = h.min_k;
    res["has_heavy"] = h.n_heavy > 0;
    return res;
}

__global__ void mpx_heavy_layer_degs_kernel(
    const MpxLayerView* __restrict__ layers, int L,
    const int* __restrict__ heavy_rows, int n_heavy,
    i64* __restrict__ degs_out) {
    const i64 total = static_cast<i64>(n_heavy) * L;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int hi = static_cast<int>(idx / L);
        const int l = static_cast<int>(idx % L);
        const i64 v = heavy_rows[hi];
        degs_out[idx] = layers[l].get_indptr(v + 1) - layers[l].get_indptr(v);
    }
}

inline nb::tuple run_multiplex_fuse_impl(const nb::list& layer_tuples, i64 n,
                                         std::uintptr_t stream) {
    const int L = static_cast<int>(layer_tuples.size());
    nb_require(L >= 1, "multiplex_fuse requires at least 1 active layer");
    nb_require(n >= 0 && n < kMaxVertices, "n must be in [0, 2^30)");
    const int cur_dev = current_cuda_device();
    std::vector<MpxLayerView> h_layers(static_cast<std::size_t>(L));
    std::vector<any_ro_array> kept_arrays;
    kept_arrays.reserve(static_cast<std::size_t>(L) * 3);
    std::vector<cudaStream_t> producer_streams;
    for (int l = 0; l < L; ++l) {
        nb::tuple tup = nb::cast<nb::tuple>(layer_tuples[l]);
        nb_require(tup.size() == 5 || tup.size() == 6,
                   "layer tuple must be (indptr, indices, data, weighted, "
                   "scale[, val_shift])");
        auto ip = mpx_cast_ndarray_track_gpu_convert<any_ro_array>(
            tup[0], cur_dev, producer_streams, "indptr");
        auto ix = mpx_cast_ndarray_track_gpu_convert<any_ro_array>(
            tup[1], cur_dev, producer_streams, "indices");
        auto da = mpx_cast_ndarray_track_gpu_convert<any_ro_array>(
            tup[2], cur_dev, producer_streams, "data");
        bool weighted = nb::cast<bool>(tup[3]);
        double scale = nb::cast<double>(tup[4]);
        int val_shift = tup.size() == 6 ? nb::cast<int>(tup[5]) : 0;
        h_layers[l] = make_layer_view(ip, ix, da, weighted, scale, val_shift);
        nb_require(h_layers[l].n == n, "all layers must have shape (n, n)");
        kept_arrays.push_back(std::move(ip));
        kept_arrays.push_back(std::move(ix));
        kept_arrays.push_back(std::move(da));
    }

    const auto s = (cudaStream_t)stream;
    if (!producer_streams.empty()) {
        mpx_order_streams_before(producer_streams, s);
    }

    CupyStreamScope stream_scope(s);
    auto empty = nb::module_::import_("cupy").attr("empty");

    nb::object err_o = empty(1, "uint32");
    auto err_buf = nb::cast<nb::ndarray<u32, nb::c_contig>>(err_o);
    u32 h_err = 0u;
    {
        nb::gil_scoped_release release;
        run_synced(s, [&] {
            cuda_check(cudaMemsetAsync(err_buf.data(), 0, sizeof(u32), s),
                       "multiplex_fuse: clear err");
            for (int l = 0; l < L; ++l) {
                const MpxLayerView& g = h_layers[static_cast<std::size_t>(l)];
                const i64 n_chk = std::max<i64>(std::max<i64>(g.n, g.nnz), 1);
                mpx_validate_layer_view_kernel<<<grid_items(n_chk), kBlock, 0,
                                                 s>>>(g, nullptr, 0, nullptr,
                                                      err_buf.data());
                CUDA_CHECK_LAST_ERROR(mpx_validate_layer_view_kernel);
            }
            cuda_check(cudaMemcpyAsync(&h_err, err_buf.data(), sizeof(u32),
                                       cudaMemcpyDeviceToHost, s),
                       "multiplex_fuse: read err");
            cuda_check(cudaStreamSynchronize(s), "multiplex_fuse: sync err");
        });
    }
    mpx_throw_validation_error(h_err, "multiplex_fuse");

    if (n == 0) {
        nb::object ip_o = empty(1, "int64");
        auto ip_arr = nb::cast<nb::ndarray<i64, nb::c_contig>>(ip_o);
        {
            nb::gil_scoped_release release;
            run_synced(s, [&] {
                cuda_check(cudaMemsetAsync(ip_arr.data(), 0, sizeof(i64), s),
                           "multiplex_fuse: zero empty indptr");
                cuda_check(cudaStreamSynchronize(s),
                           "multiplex_fuse: sync empty");
            });
        }
        return nb::make_tuple(ip_o, empty(0, "int32"), empty(0, "float64"));
    }

    nb::object d_layers_o =
        empty(static_cast<std::size_t>(L) * sizeof(MpxLayerView), "uint8");
    auto* d_layers = reinterpret_cast<MpxLayerView*>(
        nb::cast<nb::ndarray<std::uint8_t, nb::c_contig>>(d_layers_o).data());
    nb::object deg_o = empty(n + 1, "int64");
    nb::object indptr_o = empty(n + 1, "int64");
    nb::object heavy_o = empty(n, "int32");
    nb::object n_heavy_o = empty(1, "int32");
    auto deg = nb::cast<nb::ndarray<i64, nb::c_contig>>(deg_o);
    auto indptr_out = nb::cast<nb::ndarray<i64, nb::c_contig>>(indptr_o);
    auto heavy = nb::cast<nb::ndarray<int, nb::c_contig>>(heavy_o);
    auto n_heavy_arr = nb::cast<nb::ndarray<int, nb::c_contig>>(n_heavy_o);

    int h_n_heavy = 0;
    {
        nb::gil_scoped_release release;
        run_synced(s, [&] {
            cuda_check(cudaMemcpyAsync(
                           d_layers, h_layers.data(),
                           static_cast<std::size_t>(L) * sizeof(MpxLayerView),
                           cudaMemcpyHostToDevice, s),
                       "multiplex_fuse: copy layer descriptors");
            cuda_check(cudaMemsetAsync(n_heavy_arr.data(), 0, sizeof(int), s),
                       "multiplex_fuse: clear n_heavy");
            cuda_check(cudaMemsetAsync(deg.data() + n, 0, sizeof(i64), s),
                       "multiplex_fuse: clear deg sentinel");
            mpx_fuse_count_normal_kernel<<<grid_items(n), kBlock, 0, s>>>(
                d_layers, L, n, deg.data(), heavy.data(), n_heavy_arr.data());
            CUDA_CHECK_LAST_ERROR(mpx_fuse_count_normal_kernel);
            cuda_check(cudaMemcpyAsync(&h_n_heavy, n_heavy_arr.data(),
                                       sizeof(int), cudaMemcpyDeviceToHost, s),
                       "multiplex_fuse: read n_heavy");
            cuda_check(cudaStreamSynchronize(s), "multiplex_fuse: sync count");
        });
    }

    struct HeavyChunk {
        nb::object d_rows_o;
        nb::object d_lr_o;
        nb::object d_col_o;
        nb::object d_w_o;
        nb::object d_rstart_o;
        int* d_rows = nullptr;
        int* d_lr = nullptr;
        int* d_col = nullptr;
        double* d_w = nullptr;
        i64* d_rstart = nullptr;
        i64 n_uniq = 0;
        int single_row = -1;
    };
    std::vector<HeavyChunk> chunks;

    if (h_n_heavy > 0) {
        std::vector<int> h_heavy(static_cast<std::size_t>(h_n_heavy));
        {
            nb::gil_scoped_release release;
            run_synced(s, [&] {
                cuda_check(cudaMemcpyAsync(h_heavy.data(), heavy.data(),
                                           static_cast<std::size_t>(h_n_heavy) *
                                               sizeof(int),
                                           cudaMemcpyDeviceToHost, s),
                           "multiplex_fuse: copy heavy_rows");
                cuda_check(cudaStreamSynchronize(s),
                           "multiplex_fuse: sync heavy_rows");
            });
        }
        std::sort(h_heavy.begin(), h_heavy.end());

        const i64 max_chunk_edges =
            mpx_fuse_chunk_edge_budget(mpx_active_allocator_info());
        const i64 max_chunk_segs = std::min(max_chunk_edges, kFuseMaxChunkSegs);
        const int deg_batch_rows = std::max<int>(
            1, static_cast<int>(std::min<i64>(
                   h_n_heavy, std::max<i64>(1, max_chunk_segs / L))));

        nb::object d_hrows_batch_o = empty(deg_batch_rows, "int32");
        nb::object d_hdegs_o =
            empty(static_cast<i64>(deg_batch_rows) * L, "int64");
        auto d_hrows_batch =
            nb::cast<nb::ndarray<int, nb::c_contig>>(d_hrows_batch_o);
        auto d_hdegs = nb::cast<nb::ndarray<i64, nb::c_contig>>(d_hdegs_o);
        std::vector<i64> h_degs(static_cast<std::size_t>(deg_batch_rows) * L);

        for (int batch_lo = 0; batch_lo < h_n_heavy;
             batch_lo += deg_batch_rows) {
            const int batch_n = std::min(deg_batch_rows, h_n_heavy - batch_lo);
            {
                nb::gil_scoped_release release;
                run_synced(s, [&] {
                    cuda_check(
                        cudaMemcpyAsync(
                            d_hrows_batch.data(), h_heavy.data() + batch_lo,
                            static_cast<std::size_t>(batch_n) * sizeof(int),
                            cudaMemcpyHostToDevice, s),
                        "multiplex_fuse: upload heavy_rows");
                    const i64 tot = static_cast<i64>(batch_n) * L;
                    mpx_heavy_layer_degs_kernel<<<grid_items(tot), kBlock, 0,
                                                  s>>>(d_layers, L,
                                                       d_hrows_batch.data(),
                                                       batch_n, d_hdegs.data());
                    CUDA_CHECK_LAST_ERROR(mpx_heavy_layer_degs_kernel);
                    cuda_check(cudaMemcpyAsync(
                                   h_degs.data(), d_hdegs.data(),
                                   static_cast<std::size_t>(tot) * sizeof(i64),
                                   cudaMemcpyDeviceToHost, s),
                               "multiplex_fuse: read heavy degs");
                    cuda_check(cudaStreamSynchronize(s),
                               "multiplex_fuse: sync heavy degs");
                });
            }

            // Partition heavy rows into bounded-edge and bounded-segment
            // chunks.
            int bi = 0;
            while (bi < batch_n) {
                i64 first_row_edges = 0;
                for (int l = 0; l < L; ++l)
                    first_row_edges +=
                        h_degs[static_cast<std::size_t>(bi) * L + l];
                if (first_row_edges == 0) {
                    ++bi;
                    continue;
                }

                // Single oversized row (or huge L): tile into bounded sorted
                // runs and merge into a single sorted-unique accumulator.
                if (first_row_edges > max_chunk_edges ||
                    static_cast<i64>(L) > max_chunk_segs) {
                    const int row_v = h_heavy[batch_lo + bi];
                    struct RowTile {
                        std::vector<MpxTileSeg> segs;
                        i64 edges = 0;
                    };
                    std::vector<RowTile> tiles;
                    RowTile cur_tile;
                    for (int l = 0; l < L; ++l) {
                        i64 rem = h_degs[static_cast<std::size_t>(bi) * L + l];
                        if (rem == 0) continue;
                        if (cur_tile.edges > 0 &&
                            (cur_tile.edges + rem > max_chunk_edges ||
                             static_cast<i64>(cur_tile.segs.size()) >=
                                 max_chunk_segs)) {
                            tiles.push_back(std::move(cur_tile));
                            cur_tile = RowTile{};
                        }
                        i64 src_off = 0;
                        while (rem > 0) {
                            const i64 avail = max_chunk_edges - cur_tile.edges;
                            const i64 take = std::min(rem, avail);
                            cur_tile.segs.push_back(MpxTileSeg{
                                l, 0, src_off, cur_tile.edges, take});
                            cur_tile.edges += take;
                            src_off += take;
                            rem -= take;
                            if (cur_tile.edges >= max_chunk_edges ||
                                static_cast<i64>(cur_tile.segs.size()) >=
                                    max_chunk_segs) {
                                tiles.push_back(std::move(cur_tile));
                                cur_tile = RowTile{};
                            }
                        }
                    }
                    if (cur_tile.edges > 0)
                        tiles.push_back(std::move(cur_tile));

                    i64 max_tile_edges = 0;
                    std::size_t max_tile_segs = 0;
                    for (const RowTile& t : tiles) {
                        max_tile_edges = std::max(max_tile_edges, t.edges);
                        max_tile_segs = std::max(max_tile_segs, t.segs.size());
                    }

                    nb::object d_segs_o =
                        empty(max_tile_segs * sizeof(MpxTileSeg), "uint8");
                    auto* d_segs = reinterpret_cast<MpxTileSeg*>(
                        nb::cast<nb::ndarray<std::uint8_t, nb::c_contig>>(
                            d_segs_o)
                            .data());
                    nb::object ka_o = empty(max_tile_edges, "uint32");
                    nb::object kb_o = empty(max_tile_edges, "uint32");
                    nb::object va_o = empty(max_tile_edges, "float64");
                    nb::object vb_o = empty(max_tile_edges, "float64");
                    nb::object flg_o = empty(max_tile_edges + 1, "int32");
                    nb::object rnk_o = empty(max_tile_edges + 1, "int64");
                    nb::object st_o = empty(max_tile_edges, "int64");
                    nb::object ve_o = empty(1, "int64");
                    auto ka = nb::cast<nb::ndarray<u32, nb::c_contig>>(ka_o);
                    auto kb = nb::cast<nb::ndarray<u32, nb::c_contig>>(kb_o);
                    auto va = nb::cast<nb::ndarray<double, nb::c_contig>>(va_o);
                    auto vb = nb::cast<nb::ndarray<double, nb::c_contig>>(vb_o);
                    auto flg = nb::cast<nb::ndarray<int, nb::c_contig>>(flg_o);
                    auto rnk = nb::cast<nb::ndarray<i64, nb::c_contig>>(rnk_o);
                    auto st = nb::cast<nb::ndarray<i64, nb::c_contig>>(st_o);
                    auto ve = nb::cast<nb::ndarray<i64, nb::c_contig>>(ve_o);

                    std::size_t cub_cap = 0;
                    nb::object cub_o;
                    std::uint8_t* cub_ptr = nullptr;
                    auto ensure_cub = [&](std::size_t need) {
                        if (need > cub_cap || cub_ptr == nullptr) {
                            cub_cap = std::max<std::size_t>(need, 1);
                            cub_o = empty(cub_cap, "uint8");
                            cub_ptr =
                                nb::cast<
                                    nb::ndarray<std::uint8_t, nb::c_contig>>(
                                    cub_o)
                                    .data();
                        }
                    };

                    nb::object acc_col_o;
                    nb::object acc_w_o;
                    int* acc_col = nullptr;
                    double* acc_w = nullptr;
                    i64 acc_len = 0;

                    for (const RowTile& tile : tiles) {
                        const i64 tile_e = tile.edges;
                        const int n_segs = static_cast<int>(tile.segs.size());
                        std::size_t tb_sort = 0, tb_scan = 0;
                        {
                            u32* kp = nullptr;
                            double* vp = nullptr;
                            cub::DoubleBuffer<u32> dk(kp, kp);
                            cub::DoubleBuffer<double> dv(vp, vp);
                            cuda_check(
                                cub::DeviceRadixSort::SortPairs(
                                    nullptr, tb_sort, dk, dv,
                                    cub_items(tile_e, "fuse tile sort"), 0, 32),
                                "multiplex_fuse: tile sort query");
                            int* fp = nullptr;
                            i64* rp = nullptr;
                            cuda_check(
                                cub::DeviceScan::ExclusiveSum(
                                    nullptr, tb_scan, fp, rp,
                                    cub_items(tile_e + 1, "fuse tile scan")),
                                "multiplex_fuse: tile scan query");
                        }
                        ensure_cub(std::max(tb_sort, tb_scan));

                        u32* sorted_k = nullptr;
                        double* sorted_v = nullptr;
                        i64 h_tile_uniq = 0;
                        i64 h_valid_end = 0;
                        {
                            nb::gil_scoped_release release;
                            run_synced(s, [&] {
                                cuda_check(
                                    cudaMemcpyAsync(
                                        d_segs, tile.segs.data(),
                                        tile.segs.size() * sizeof(MpxTileSeg),
                                        cudaMemcpyHostToDevice, s),
                                    "multiplex_fuse: upload tile segs");
                                mpx_fuse_tile_emit_kernel<<<grid_items(tile_e),
                                                            kBlock, 0, s>>>(
                                    d_layers, row_v, d_segs, n_segs, tile_e,
                                    ka.data(), va.data());
                                CUDA_CHECK_LAST_ERROR(
                                    mpx_fuse_tile_emit_kernel);

                                cub::DoubleBuffer<u32> d_keys(ka.data(),
                                                              kb.data());
                                cub::DoubleBuffer<double> d_vals(va.data(),
                                                                 vb.data());
                                std::size_t tmp_b = cub_cap;
                                cuda_check(
                                    cub::DeviceRadixSort::SortPairs(
                                        cub_ptr, tmp_b, d_keys, d_vals,
                                        cub_items(tile_e, "fuse tile sort"), 0,
                                        32, s),
                                    "multiplex_fuse: tile sort");
                                sorted_k = d_keys.Current();
                                sorted_v = d_vals.Current();

                                mpx_mark_unique_u32_kernel<<<grid_items(tile_e),
                                                             kBlock, 0, s>>>(
                                    sorted_k, tile_e, flg.data());
                                CUDA_CHECK_LAST_ERROR(
                                    mpx_mark_unique_u32_kernel);
                                tmp_b = cub_cap;
                                cuda_check(
                                    cub::DeviceScan::ExclusiveSum(
                                        cub_ptr, tmp_b, flg.data(), rnk.data(),
                                        cub_items(tile_e + 1, "fuse tile scan"),
                                        s),
                                    "multiplex_fuse: tile unique scan");
                                mpx_find_valid_end_u32_kernel<<<1, 1, 0, s>>>(
                                    sorted_k, tile_e, ve.data());
                                CUDA_CHECK_LAST_ERROR(
                                    mpx_find_valid_end_u32_kernel);
                                cuda_check(
                                    cudaMemcpyAsync(
                                        &h_tile_uniq, rnk.data() + tile_e,
                                        sizeof(i64), cudaMemcpyDeviceToHost, s),
                                    "multiplex_fuse: read tile uniq");
                                cuda_check(
                                    cudaMemcpyAsync(&h_valid_end, ve.data(),
                                                    sizeof(i64),
                                                    cudaMemcpyDeviceToHost, s),
                                    "multiplex_fuse: read tile valid_end");
                                cuda_check(cudaStreamSynchronize(s),
                                           "multiplex_fuse: sync tile uniq");
                            });
                        }

                        if (h_tile_uniq == 0) continue;

                        if (acc_len == 0) {
                            acc_col_o = empty(h_tile_uniq, "int32");
                            acc_w_o = empty(h_tile_uniq, "float64");
                            acc_col = nb::cast<nb::ndarray<int, nb::c_contig>>(
                                          acc_col_o)
                                          .data();
                            acc_w = nb::cast<nb::ndarray<double, nb::c_contig>>(
                                        acc_w_o)
                                        .data();
                            {
                                nb::gil_scoped_release release;
                                run_synced(s, [&] {
                                    mpx_scatter_starts_kernel<<<
                                        grid_items(tile_e), kBlock, 0, s>>>(
                                        flg.data(), rnk.data(), tile_e,
                                        st.data());
                                    CUDA_CHECK_LAST_ERROR(
                                        mpx_scatter_starts_kernel);
                                    mpx_fuse_tile_reduce_first_kernel<<<
                                        grid_items(h_tile_uniq), kBlock, 0,
                                        s>>>(sorted_k, sorted_v, st.data(),
                                             h_tile_uniq, h_valid_end, acc_col,
                                             acc_w);
                                    CUDA_CHECK_LAST_ERROR(
                                        mpx_fuse_tile_reduce_first_kernel);
                                    cuda_check(
                                        cudaStreamSynchronize(s),
                                        "multiplex_fuse: sync tile first");
                                });
                            }
                            acc_len = h_tile_uniq;
                        } else {
                            std::size_t tb_new = 0;
                            {
                                int* fp = nullptr;
                                i64* rp = nullptr;
                                cuda_check(
                                    cub::DeviceScan::ExclusiveSum(
                                        nullptr, tb_new, fp, rp,
                                        cub_items(h_tile_uniq + 1,
                                                  "fuse tile new scan")),
                                    "multiplex_fuse: tile new scan query");
                            }
                            ensure_cub(tb_new);

                            i64 h_n_new = 0;
                            {
                                nb::gil_scoped_release release;
                                run_synced(s, [&] {
                                    mpx_scatter_starts_kernel<<<
                                        grid_items(tile_e), kBlock, 0, s>>>(
                                        flg.data(), rnk.data(), tile_e,
                                        st.data());
                                    CUDA_CHECK_LAST_ERROR(
                                        mpx_scatter_starts_kernel);
                                    mpx_fuse_tile_update_acc_kernel<<<
                                        grid_items(h_tile_uniq), kBlock, 0,
                                        s>>>(sorted_k, sorted_v, st.data(),
                                             h_tile_uniq, h_valid_end, acc_col,
                                             acc_len, acc_w, flg.data());
                                    CUDA_CHECK_LAST_ERROR(
                                        mpx_fuse_tile_update_acc_kernel);
                                    std::size_t tmp_b = cub_cap;
                                    cuda_check(
                                        cub::DeviceScan::ExclusiveSum(
                                            cub_ptr, tmp_b, flg.data(),
                                            rnk.data(),
                                            cub_items(h_tile_uniq + 1,
                                                      "fuse tile new scan"),
                                            s),
                                        "multiplex_fuse: tile new scan");
                                    cuda_check(
                                        cudaMemcpyAsync(
                                            &h_n_new, rnk.data() + h_tile_uniq,
                                            sizeof(i64), cudaMemcpyDeviceToHost,
                                            s),
                                        "multiplex_fuse: read tile n_new");
                                    cuda_check(
                                        cudaStreamSynchronize(s),
                                        "multiplex_fuse: sync tile update");
                                });
                            }

                            if (h_n_new > 0) {
                                nb::object new_col_o = empty(h_n_new, "int32");
                                nb::object new_w_o = empty(h_n_new, "float64");
                                nb::object mrg_col_o =
                                    empty(acc_len + h_n_new, "int32");
                                nb::object mrg_w_o =
                                    empty(acc_len + h_n_new, "float64");
                                auto new_col =
                                    nb::cast<nb::ndarray<int, nb::c_contig>>(
                                        new_col_o);
                                auto new_w =
                                    nb::cast<nb::ndarray<double, nb::c_contig>>(
                                        new_w_o);
                                auto mrg_col =
                                    nb::cast<nb::ndarray<int, nb::c_contig>>(
                                        mrg_col_o);
                                auto mrg_w =
                                    nb::cast<nb::ndarray<double, nb::c_contig>>(
                                        mrg_w_o);
                                {
                                    nb::gil_scoped_release release;
                                    run_synced(s, [&] {
                                        mpx_fuse_tile_extract_new_kernel<<<
                                            grid_items(h_tile_uniq), kBlock, 0,
                                            s>>>(sorted_k, sorted_v, st.data(),
                                                 flg.data(), rnk.data(),
                                                 h_tile_uniq, h_valid_end,
                                                 new_col.data(), new_w.data());
                                        CUDA_CHECK_LAST_ERROR(
                                            mpx_fuse_tile_extract_new_kernel);
                                        mpx_fuse_merge_disjoint_kernel<<<
                                            grid_items(acc_len + h_n_new),
                                            kBlock, 0, s>>>(
                                            acc_col, acc_w, acc_len,
                                            new_col.data(), new_w.data(),
                                            h_n_new, mrg_col.data(),
                                            mrg_w.data());
                                        CUDA_CHECK_LAST_ERROR(
                                            mpx_fuse_merge_disjoint_kernel);
                                        cuda_check(
                                            cudaStreamSynchronize(s),
                                            "multiplex_fuse: sync tile merge");
                                    });
                                }
                                acc_col_o = std::move(mrg_col_o);
                                acc_w_o = std::move(mrg_w_o);
                                acc_col = mrg_col.data();
                                acc_w = mrg_w.data();
                                acc_len += h_n_new;
                            }
                        }
                    }

                    if (acc_len > 0) {
                        {
                            nb::gil_scoped_release release;
                            run_synced(s, [&] {
                                cuda_check(
                                    cudaMemcpyAsync(deg.data() + row_v,
                                                    &acc_len, sizeof(i64),
                                                    cudaMemcpyHostToDevice, s),
                                    "multiplex_fuse: write tiled row deg");
                                cuda_check(
                                    cudaStreamSynchronize(s),
                                    "multiplex_fuse: sync tiled row deg");
                            });
                        }
                        HeavyChunk hc;
                        hc.d_col_o = std::move(acc_col_o);
                        hc.d_w_o = std::move(acc_w_o);
                        hc.d_col = acc_col;
                        hc.d_w = acc_w;
                        hc.n_uniq = acc_len;
                        hc.single_row = row_v;
                        chunks.push_back(std::move(hc));
                    }
                    ++bi;
                    continue;
                }

                // Multi-row chunk bounded by both max_chunk_edges and
                // max_chunk_segs.
                int bj = bi + 1;
                i64 chunk_edges = first_row_edges;
                while (bj < batch_n) {
                    if (static_cast<i64>(bj - bi + 1) * L > max_chunk_segs)
                        break;
                    i64 row_edges = 0;
                    for (int l = 0; l < L; ++l)
                        row_edges +=
                            h_degs[static_cast<std::size_t>(bj) * L + l];
                    if (chunk_edges + row_edges > max_chunk_edges) break;
                    chunk_edges += row_edges;
                    ++bj;
                }
                const int n_chunk = bj - bi;
                std::vector<i64> h_segoff(
                    static_cast<std::size_t>(n_chunk) * L + 1, 0);
                for (int r = 0; r < n_chunk; ++r) {
                    for (int l = 0; l < L; ++l) {
                        const std::size_t idx =
                            static_cast<std::size_t>(r) * L + l;
                        h_segoff[idx + 1] =
                            h_segoff[idx] +
                            h_degs[static_cast<std::size_t>(bi + r) * L + l];
                    }
                }

                HeavyChunk hc;
                hc.d_rows_o = empty(n_chunk, "int32");
                auto d_crows =
                    nb::cast<nb::ndarray<int, nb::c_contig>>(hc.d_rows_o);
                hc.d_rows = d_crows.data();
                nb::object d_segoff_o = empty(h_segoff.size(), "int64");
                auto d_segoff =
                    nb::cast<nb::ndarray<i64, nb::c_contig>>(d_segoff_o);

                nb::object ka_o = empty(chunk_edges, "uint64");
                nb::object kb_o = empty(chunk_edges, "uint64");
                nb::object va_o = empty(chunk_edges, "float64");
                nb::object vb_o = empty(chunk_edges, "float64");
                nb::object flg_o = empty(chunk_edges + 1, "int32");
                nb::object rnk_o = empty(chunk_edges + 1, "int64");
                nb::object ve_o = empty(1, "int64");
                auto ka = nb::cast<nb::ndarray<u64, nb::c_contig>>(ka_o);
                auto kb = nb::cast<nb::ndarray<u64, nb::c_contig>>(kb_o);
                auto va = nb::cast<nb::ndarray<double, nb::c_contig>>(va_o);
                auto vb = nb::cast<nb::ndarray<double, nb::c_contig>>(vb_o);
                auto flg = nb::cast<nb::ndarray<int, nb::c_contig>>(flg_o);
                auto rnk = nb::cast<nb::ndarray<i64, nb::c_contig>>(rnk_o);
                auto ve = nb::cast<nb::ndarray<i64, nb::c_contig>>(ve_o);

                std::size_t tb_sort = 0, tb_scan = 0;
                {
                    u64* kp = nullptr;
                    double* vp = nullptr;
                    cub::DoubleBuffer<u64> d_keys(kp, kp);
                    cub::DoubleBuffer<double> d_vals(vp, vp);
                    cuda_check(
                        cub::DeviceRadixSort::SortPairs(
                            nullptr, tb_sort, d_keys, d_vals,
                            cub_items(chunk_edges, "fuse heavy sort"), 0, 64),
                        "multiplex_fuse: sort query");
                    int* fp = nullptr;
                    i64* rp = nullptr;
                    cuda_check(
                        cub::DeviceScan::ExclusiveSum(
                            nullptr, tb_scan, fp, rp,
                            cub_items(chunk_edges + 1, "fuse heavy scan")),
                        "multiplex_fuse: scan query");
                }
                const std::size_t tb = std::max(tb_sort, tb_scan);
                nb::object cub_o = empty(std::max<std::size_t>(tb, 1), "uint8");
                auto cub_buf =
                    nb::cast<nb::ndarray<std::uint8_t, nb::c_contig>>(cub_o);

                u64* sorted_k = nullptr;
                double* sorted_v = nullptr;
                i64 h_n_uniq = 0;
                i64 h_valid_end = 0;
                {
                    nb::gil_scoped_release release;
                    run_synced(s, [&] {
                        cuda_check(
                            cudaMemcpyAsync(
                                d_crows.data(), h_heavy.data() + batch_lo + bi,
                                static_cast<std::size_t>(n_chunk) * sizeof(int),
                                cudaMemcpyHostToDevice, s),
                            "multiplex_fuse: upload chunk rows");
                        cuda_check(
                            cudaMemcpyAsync(d_segoff.data(), h_segoff.data(),
                                            h_segoff.size() * sizeof(i64),
                                            cudaMemcpyHostToDevice, s),
                            "multiplex_fuse: upload segoff");
                        const unsigned ge =
                            grid_resident(static_cast<i64>(n_chunk) * L, 1, 2);
                        mpx_fuse_heavy_emit_kernel<<<ge, kBlock, 0, s>>>(
                            d_layers, L, d_crows.data(), n_chunk,
                            d_segoff.data(), ka.data(), va.data());
                        CUDA_CHECK_LAST_ERROR(mpx_fuse_heavy_emit_kernel);

                        cub::DoubleBuffer<u64> d_keys(ka.data(), kb.data());
                        cub::DoubleBuffer<double> d_vals(va.data(), vb.data());
                        std::size_t tmp_b = tb;
                        cuda_check(
                            cub::DeviceRadixSort::SortPairs(
                                cub_buf.data(), tmp_b, d_keys, d_vals,
                                cub_items(chunk_edges, "fuse heavy sort"), 0,
                                64, s),
                            "multiplex_fuse: heavy sort");
                        sorted_k = d_keys.Current();
                        sorted_v = d_vals.Current();

                        mpx_mark_unique_u64_kernel<<<grid_items(chunk_edges),
                                                     kBlock, 0, s>>>(
                            sorted_k, chunk_edges, flg.data());
                        CUDA_CHECK_LAST_ERROR(mpx_mark_unique_u64_kernel);
                        tmp_b = tb;
                        cuda_check(
                            cub::DeviceScan::ExclusiveSum(
                                cub_buf.data(), tmp_b, flg.data(), rnk.data(),
                                cub_items(chunk_edges + 1, "fuse heavy scan"),
                                s),
                            "multiplex_fuse: heavy unique scan");
                        mpx_find_valid_end_kernel<<<1, 1, 0, s>>>(
                            sorted_k, chunk_edges, ve.data());
                        CUDA_CHECK_LAST_ERROR(mpx_find_valid_end_kernel);
                        cuda_check(cudaMemcpyAsync(
                                       &h_n_uniq, rnk.data() + chunk_edges,
                                       sizeof(i64), cudaMemcpyDeviceToHost, s),
                                   "multiplex_fuse: read n_uniq");
                        cuda_check(cudaMemcpyAsync(&h_valid_end, ve.data(),
                                                   sizeof(i64),
                                                   cudaMemcpyDeviceToHost, s),
                                   "multiplex_fuse: read valid_end");
                        cuda_check(cudaStreamSynchronize(s),
                                   "multiplex_fuse: sync heavy unique");
                    });
                }

                hc.n_uniq = h_n_uniq;
                if (h_n_uniq > 0) {
                    nb::object st_o = empty(h_n_uniq, "int64");
                    hc.d_lr_o = empty(h_n_uniq, "int32");
                    hc.d_col_o = empty(h_n_uniq, "int32");
                    hc.d_w_o = empty(h_n_uniq, "float64");
                    hc.d_rstart_o = empty(n_chunk, "int64");
                    auto st = nb::cast<nb::ndarray<i64, nb::c_contig>>(st_o);
                    auto d_lr =
                        nb::cast<nb::ndarray<int, nb::c_contig>>(hc.d_lr_o);
                    auto d_col =
                        nb::cast<nb::ndarray<int, nb::c_contig>>(hc.d_col_o);
                    auto d_w =
                        nb::cast<nb::ndarray<double, nb::c_contig>>(hc.d_w_o);
                    auto d_rstart =
                        nb::cast<nb::ndarray<i64, nb::c_contig>>(hc.d_rstart_o);
                    hc.d_lr = d_lr.data();
                    hc.d_col = d_col.data();
                    hc.d_w = d_w.data();
                    hc.d_rstart = d_rstart.data();
                    {
                        nb::gil_scoped_release release;
                        run_synced(s, [&] {
                            mpx_scatter_starts_kernel<<<grid_items(chunk_edges),
                                                        kBlock, 0, s>>>(
                                flg.data(), rnk.data(), chunk_edges, st.data());
                            CUDA_CHECK_LAST_ERROR(mpx_scatter_starts_kernel);
                            mpx_fuse_heavy_reduce_kernel<<<grid_items(h_n_uniq),
                                                           kBlock, 0, s>>>(
                                sorted_k, sorted_v, st.data(), h_n_uniq,
                                h_valid_end, d_lr.data(), d_col.data(),
                                d_w.data());
                            CUDA_CHECK_LAST_ERROR(mpx_fuse_heavy_reduce_kernel);
                            mpx_fuse_heavy_count_per_row_kernel<<<
                                grid_items(h_n_uniq), kBlock, 0, s>>>(
                                d_lr.data(), h_n_uniq, d_crows.data(),
                                deg.data());
                            CUDA_CHECK_LAST_ERROR(
                                mpx_fuse_heavy_count_per_row_kernel);
                            mpx_fuse_heavy_find_starts_kernel<<<
                                grid_items(h_n_uniq), kBlock, 0, s>>>(
                                d_lr.data(), h_n_uniq, d_rstart.data());
                            CUDA_CHECK_LAST_ERROR(
                                mpx_fuse_heavy_find_starts_kernel);
                            cuda_check(cudaStreamSynchronize(s),
                                       "multiplex_fuse: sync heavy reduce");
                        });
                    }
                    chunks.push_back(std::move(hc));
                }
                bi = bj;
            }
        }
    }

    // Exclusive scan deg[0..n] -> indptr_out[0..n], read nnz_u = indptr_out[n].
    std::size_t tb_scan = 0;
    {
        i64* p = nullptr;
        cuda_check(cub::DeviceScan::ExclusiveSum(nullptr, tb_scan, p, p,
                                                 cub_items(n + 1, "fuse scan")),
                   "multiplex_fuse: indptr scan query");
    }
    nb::object scan_tmp_o = empty(std::max<std::size_t>(tb_scan, 1), "uint8");
    auto scan_tmp =
        nb::cast<nb::ndarray<std::uint8_t, nb::c_contig>>(scan_tmp_o);
    i64 nnz_u = 0;
    {
        nb::gil_scoped_release release;
        run_synced(s, [&] {
            std::size_t tb = tb_scan;
            cuda_check(cub::DeviceScan::ExclusiveSum(
                           scan_tmp.data(), tb, deg.data(), indptr_out.data(),
                           cub_items(n + 1, "fuse scan"), s),
                       "multiplex_fuse: indptr scan");
            cuda_check(cudaMemcpyAsync(&nnz_u, indptr_out.data() + n,
                                       sizeof(i64), cudaMemcpyDeviceToHost, s),
                       "multiplex_fuse: read nnz_u");
            cuda_check(cudaStreamSynchronize(s), "multiplex_fuse: sync nnz_u");
        });
    }

    nb::object indices_o = empty(nnz_u, "int32");
    nb::object weights_o = empty(nnz_u, "float64");
    auto indices_out = nb::cast<nb::ndarray<int, nb::c_contig>>(indices_o);
    auto weights_out = nb::cast<nb::ndarray<double, nb::c_contig>>(weights_o);

    if (nnz_u > 0) {
        nb::gil_scoped_release release;
        run_synced(s, [&] {
            mpx_fuse_fill_normal_kernel<<<grid_items(n), kBlock, 0, s>>>(
                d_layers, L, n, indptr_out.data(), indices_out.data(),
                weights_out.data());
            CUDA_CHECK_LAST_ERROR(mpx_fuse_fill_normal_kernel);
            for (const HeavyChunk& hc : chunks) {
                if (hc.single_row >= 0) {
                    mpx_fuse_heavy_scatter_single_kernel<<<
                        grid_items(hc.n_uniq), kBlock, 0, s>>>(
                        hc.d_col, hc.d_w, hc.n_uniq, hc.single_row,
                        indptr_out.data(), indices_out.data(),
                        weights_out.data());
                    CUDA_CHECK_LAST_ERROR(mpx_fuse_heavy_scatter_single_kernel);
                } else {
                    mpx_fuse_heavy_scatter_kernel<<<grid_items(hc.n_uniq),
                                                    kBlock, 0, s>>>(
                        hc.d_lr, hc.d_col, hc.d_w, hc.n_uniq, hc.d_rows,
                        hc.d_rstart, indptr_out.data(), indices_out.data(),
                        weights_out.data());
                    CUDA_CHECK_LAST_ERROR(mpx_fuse_heavy_scatter_kernel);
                }
            }
            cuda_check(cudaStreamSynchronize(s), "multiplex_fuse: final sync");
        });
    }

    return nb::make_tuple(indptr_o, indices_o, weights_o);
}

// Compute exact float64 normalized RB modularity for one layer given sorted
// community-vertex keys `sorted_comm_v` (`(P[v] << 32) | v`) and bounds
// `cstart[0..C), cend[0..C)`.
inline double run_multiplex_layer_modularity(
    nb::handle indptr_obj, nb::handle indices_obj, nb::handle data_obj,
    bool use_weights, nb::handle labels_obj, i64 C, nb::handle k_raw_obj,
    double volume, double gamma, std::uintptr_t stream, int val_shift = 0,
    nb::object k_in_raw_obj = nb::none()) {
    auto indptr =
        mpx_cast_ndarray_noconvert<any_ro_array>(indptr_obj, "indptr");
    auto indices =
        mpx_cast_ndarray_noconvert<any_ro_array>(indices_obj, "indices");
    auto data = mpx_cast_ndarray_noconvert<any_ro_array>(data_obj, "data");
    auto labels =
        mpx_cast_ndarray_noconvert<nb::ndarray<const int, nb::c_contig>>(
            labels_obj, "labels");
    auto k_raw =
        mpx_cast_ndarray_noconvert<nb::ndarray<const double, nb::c_contig>>(
            k_raw_obj, "k_raw");
    MpxLayerView g =
        make_layer_view(indptr, indices, data, use_weights, 1.0, val_shift);
    nb_require(labels.ndim() == 1 && static_cast<i64>(labels.size()) == g.n,
               "labels must be 1-D of length n");
    nb_require(k_raw.ndim() == 1 && static_cast<i64>(k_raw.size()) == g.n,
               "k_raw must be 1-D of length n");
    nb_require(C >= 0 && (g.n == 0 || C >= 1),
               "C must be >= 1 when n > 0 (and >= 0 when n == 0)");
    nb_require(std::isfinite(volume) && volume >= 0.0,
               "volume must be finite and non-negative");
    nb_require(std::isfinite(gamma), "gamma must be finite");
    const int cur_dev = current_cuda_device();
    mpx_require_current_device(labels, cur_dev, "labels");
    mpx_require_current_device(k_raw, cur_dev, "k_raw");
    if (g.n > 0) {
        check_ptr_alignment(labels.data(), alignof(int), "labels");
        check_ptr_alignment(k_raw.data(), alignof(double), "k_raw");
    }
    std::optional<nb::ndarray<const double, nb::c_contig>> k_in_owner;
    const double* k_in_ptr = nullptr;
    if (!k_in_raw_obj.is_none()) {
        k_in_owner.emplace(
            mpx_cast_ndarray_noconvert<nb::ndarray<const double, nb::c_contig>>(
                k_in_raw_obj, "k_in_raw"));
        nb_require(k_in_owner->ndim() == 1 &&
                       static_cast<i64>(k_in_owner->size()) == g.n,
                   "k_in_raw must be 1-D of length n");
        mpx_require_current_device(*k_in_owner, cur_dev, "k_in_raw");
        if (g.n > 0) {
            check_ptr_alignment(k_in_owner->data(), alignof(double),
                                "k_in_raw");
            k_in_ptr = k_in_owner->data();
        }
    }

    const auto s = (cudaStream_t)stream;
    CupyStreamScope stream_scope(s);
    auto empty = nb::module_::import_("cupy").attr("empty");

    nb::object err_o = empty(1, "uint32");
    auto err_buf = nb::cast<nb::ndarray<u32, nb::c_contig>>(err_o);
    u32 h_err = 0u;
    {
        nb::gil_scoped_release release;
        run_synced(s, [&] {
            cuda_check(cudaMemsetAsync(err_buf.data(), 0, sizeof(u32), s),
                       "multiplex_layer_modularity: clear err");
            const i64 n_chk = std::max<i64>(std::max<i64>(g.n, g.nnz), 1);
            mpx_validate_layer_view_kernel<<<grid_items(n_chk), kBlock, 0, s>>>(
                g, g.n > 0 ? labels.data() : nullptr, C,
                g.n > 0 ? k_raw.data() : nullptr, err_buf.data(), k_in_ptr);
            CUDA_CHECK_LAST_ERROR(mpx_validate_layer_view_kernel);
            cuda_check(cudaMemcpyAsync(&h_err, err_buf.data(), sizeof(u32),
                                       cudaMemcpyDeviceToHost, s),
                       "multiplex_layer_modularity: read err");
            cuda_check(cudaStreamSynchronize(s),
                       "multiplex_layer_modularity: sync err");
        });
    }
    mpx_throw_validation_error(h_err, "multiplex_layer_modularity");

    if (g.n == 0 || g.nnz == 0 || volume <= 0.0) return 0.0;

    nb::object row_l_o = empty(g.n, "float64");
    nb::object heavy_o = empty(g.n, "int32");
    nb::object n_heavy_o = empty(1, "int32");
    nb::object keys_a_o = empty(g.n, "uint64");
    nb::object keys_b_o = empty(g.n, "uint64");
    nb::object cstart_o = empty(C, "int64");
    nb::object cend_o = empty(C, "int64");
    nb::object out_o = empty(3, "float64");

    auto row_l = nb::cast<nb::ndarray<double, nb::c_contig>>(row_l_o);
    auto heavy = nb::cast<nb::ndarray<int, nb::c_contig>>(heavy_o);
    auto n_heavy_arr = nb::cast<nb::ndarray<int, nb::c_contig>>(n_heavy_o);
    auto ka = nb::cast<nb::ndarray<u64, nb::c_contig>>(keys_a_o);
    auto kb = nb::cast<nb::ndarray<u64, nb::c_contig>>(keys_b_o);
    auto cstart = nb::cast<nb::ndarray<i64, nb::c_contig>>(cstart_o);
    auto cend = nb::cast<nb::ndarray<i64, nb::c_contig>>(cend_o);
    auto out_buf = nb::cast<nb::ndarray<double, nb::c_contig>>(out_o);

    std::size_t tb = 0;
    {
        u64* kp = nullptr;
        cub::DoubleBuffer<u64> dk(kp, kp);
        cuda_check(
            cub::DeviceRadixSort::SortKeys(
                nullptr, tb, dk, cub_items(g.n, "modularity sort"), 0, 64),
            "multiplex_layer_modularity: sort query");
    }
    nb::object cub_o = empty(std::max<std::size_t>(tb, 1), "uint8");
    auto cub_buf = nb::cast<nb::ndarray<std::uint8_t, nb::c_contig>>(cub_o);

    double h_out[3] = {};
    {
        nb::gil_scoped_release release;
        run_synced(s, [&] {
            cuda_check(cudaMemsetAsync(n_heavy_arr.data(), 0, sizeof(int), s),
                       "multiplex_layer_modularity: clear n_heavy");
            mpx_layer_mod_rows_normal_kernel<<<grid_rows(g.n), kBlock, 0, s>>>(
                g, labels.data(), row_l.data(), heavy.data(),
                n_heavy_arr.data());
            CUDA_CHECK_LAST_ERROR(mpx_layer_mod_rows_normal_kernel);

            int h_nh = 0;
            cuda_check(cudaMemcpyAsync(&h_nh, n_heavy_arr.data(), sizeof(int),
                                       cudaMemcpyDeviceToHost, s),
                       "multiplex_layer_modularity: read n_heavy");
            cuda_check(cudaStreamSynchronize(s),
                       "multiplex_layer_modularity: sync heavy");
            if (h_nh > 0) {
                const unsigned gh = grid_resident(h_nh, 1, 1);
                mpx_layer_mod_rows_heavy_kernel<<<gh, kTreeThreads, 0, s>>>(
                    g, labels.data(), heavy.data(), h_nh, row_l.data());
                CUDA_CHECK_LAST_ERROR(mpx_layer_mod_rows_heavy_kernel);
            }
            mpx_tree1024_sum_kernel<<<1, kTreeThreads, 0, s>>>(
                row_l.data(), g.n, out_buf.data());
            CUDA_CHECK_LAST_ERROR(mpx_tree1024_sum_kernel);

            // Deterministic K_c via sorted (P[v] << 32 | v)
            mpx_pack_comm_v_kernel<<<grid_items(g.n), kBlock, 0, s>>>(
                labels.data(), g.n, ka.data());
            CUDA_CHECK_LAST_ERROR(mpx_pack_comm_v_kernel);
            cub::DoubleBuffer<u64> dk(ka.data(), kb.data());
            std::size_t tmp_b = tb;
            cuda_check(cub::DeviceRadixSort::SortKeys(
                           cub_buf.data(), tmp_b, dk,
                           cub_items(g.n, "modularity sort"), 0, 64, s),
                       "multiplex_layer_modularity: sort keys");
            cuda_check(
                cudaMemsetAsync(cstart.data(), 0,
                                static_cast<std::size_t>(C) * sizeof(i64), s),
                "multiplex_layer_modularity: clear cstart");
            cuda_check(
                cudaMemsetAsync(cend.data(), 0,
                                static_cast<std::size_t>(C) * sizeof(i64), s),
                "multiplex_layer_modularity: clear cend");
            mpx_find_comm_bounds_kernel<<<grid_items(g.n), kBlock, 0, s>>>(
                dk.Current(), g.n, cstart.data(), cend.data());
            CUDA_CHECK_LAST_ERROR(mpx_find_comm_bounds_kernel);
            // The edge sum is complete. Reuse its scratch for penalties.
            cuda_check(cudaMemsetAsync(row_l.data(), 0, row_l.nbytes(), s),
                       "multiplex_layer_modularity: clear penalties");
            mpx_layer_comm_terms_kernel<<<grid_rows(C), kBlock, 0, s>>>(
                dk.Current(), cstart.data(), cend.data(), k_raw.data(),
                k_in_ptr, C, volume, row_l.data());
            CUDA_CHECK_LAST_ERROR(mpx_layer_comm_terms_kernel);
            mpx_layer_penalty_sum_kernel<<<1, kTreeThreads, 0, s>>>(
                row_l.data(), g.n, out_buf.data() + 1);
            CUDA_CHECK_LAST_ERROR(mpx_layer_penalty_sum_kernel);

            cuda_check(cudaMemcpyAsync(h_out, out_buf.data(), sizeof(h_out),
                                       cudaMemcpyDeviceToHost, s),
                       "multiplex_layer_modularity: read sums");
            cuda_check(cudaStreamSynchronize(s),
                       "multiplex_layer_modularity: final sync");
        });
    }
    // If all strength is in one community, both normalized terms are
    // exactly one. Do not amplify reduction roundoff by the layer weight.
    if (h_out[2] != 0.0) return 1.0 - gamma;
    return (h_out[0] / volume) - gamma * h_out[1];
}

__global__ void mpx_layer_cpm_terms_kernel(const i64* __restrict__ cstart,
                                           const i64* __restrict__ cend, i64 C,
                                           double* __restrict__ terms) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 c = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; c < C;
         c += stride) {
        const i64 sz = cend[c] - cstart[c];
        terms[c] = (sz > 1) ? __ll2double_rn(sz * (sz - 1)) : 0.0;
    }
}

// Compute exact float64 Constant Potts Model quality for one layer:
//   undirected: 0.5 * (sum_{u!=v, P(u)=P(v)} A_uv - gamma * sum_c n_c*(n_c-1))
//   directed:   1.0 * (sum_{u!=v, P(u)=P(v)} A_uv - gamma * sum_c n_c*(n_c-1))
inline double run_multiplex_layer_cpm(
    nb::handle indptr_obj, nb::handle indices_obj, nb::handle data_obj,
    bool use_weights, nb::handle labels_obj, i64 C, double gamma, bool directed,
    std::uintptr_t stream, int val_shift = 0, int scale_exp = 0) {
    auto indptr =
        mpx_cast_ndarray_noconvert<any_ro_array>(indptr_obj, "indptr");
    auto indices =
        mpx_cast_ndarray_noconvert<any_ro_array>(indices_obj, "indices");
    auto data = mpx_cast_ndarray_noconvert<any_ro_array>(data_obj, "data");
    auto labels =
        mpx_cast_ndarray_noconvert<nb::ndarray<const int, nb::c_contig>>(
            labels_obj, "labels");
    MpxLayerView g =
        make_layer_view(indptr, indices, data, use_weights, 1.0, val_shift);
    nb_require(labels.ndim() == 1 && static_cast<i64>(labels.size()) == g.n,
               "labels must be 1-D of length n");
    nb_require(C >= 0 && (g.n == 0 || C >= 1),
               "C must be >= 1 when n > 0 (and >= 0 when n == 0)");
    nb_require(std::isfinite(gamma) && gamma >= 0.0,
               "gamma must be finite and non-negative");
    const int cur_dev = current_cuda_device();
    mpx_require_current_device(labels, cur_dev, "labels");
    if (g.n > 0) {
        check_ptr_alignment(labels.data(), alignof(int), "labels");
    }

    const auto s = (cudaStream_t)stream;
    CupyStreamScope stream_scope(s);
    auto empty = nb::module_::import_("cupy").attr("empty");

    nb::object err_o = empty(1, "uint32");
    auto err_buf = nb::cast<nb::ndarray<u32, nb::c_contig>>(err_o);
    u32 h_err = 0u;
    {
        nb::gil_scoped_release release;
        run_synced(s, [&] {
            cuda_check(cudaMemsetAsync(err_buf.data(), 0, sizeof(u32), s),
                       "multiplex_layer_cpm: clear err");
            const i64 n_chk = std::max<i64>(std::max<i64>(g.n, g.nnz), 1);
            mpx_validate_layer_view_kernel<<<grid_items(n_chk), kBlock, 0, s>>>(
                g, g.n > 0 ? labels.data() : nullptr, C, nullptr,
                err_buf.data(), nullptr);
            CUDA_CHECK_LAST_ERROR(mpx_validate_layer_view_kernel);
            cuda_check(cudaMemcpyAsync(&h_err, err_buf.data(), sizeof(u32),
                                       cudaMemcpyDeviceToHost, s),
                       "multiplex_layer_cpm: read err");
            cuda_check(cudaStreamSynchronize(s),
                       "multiplex_layer_cpm: sync err");
        });
    }
    mpx_throw_validation_error(h_err, "multiplex_layer_cpm");

    if (g.n == 0) return 0.0;

    nb::object row_l_o = empty(g.n, "float64");
    nb::object heavy_o = empty(g.n, "int32");
    nb::object n_heavy_o = empty(1, "int32");
    nb::object keys_a_o = empty(g.n, "uint64");
    nb::object keys_b_o = empty(g.n, "uint64");
    nb::object cstart_o = empty(C, "int64");
    nb::object cend_o = empty(C, "int64");
    nb::object terms_o = empty(C, "float64");
    nb::object out_o = empty(2, "float64");

    auto row_l = nb::cast<nb::ndarray<double, nb::c_contig>>(row_l_o);
    auto heavy = nb::cast<nb::ndarray<int, nb::c_contig>>(heavy_o);
    auto n_heavy_arr = nb::cast<nb::ndarray<int, nb::c_contig>>(n_heavy_o);
    auto ka = nb::cast<nb::ndarray<u64, nb::c_contig>>(keys_a_o);
    auto kb = nb::cast<nb::ndarray<u64, nb::c_contig>>(keys_b_o);
    auto cstart = nb::cast<nb::ndarray<i64, nb::c_contig>>(cstart_o);
    auto cend = nb::cast<nb::ndarray<i64, nb::c_contig>>(cend_o);
    auto terms = nb::cast<nb::ndarray<double, nb::c_contig>>(terms_o);
    auto out_buf = nb::cast<nb::ndarray<double, nb::c_contig>>(out_o);

    std::size_t tb = 0;
    {
        u64* kp = nullptr;
        cub::DoubleBuffer<u64> dk(kp, kp);
        cuda_check(cub::DeviceRadixSort::SortKeys(
                       nullptr, tb, dk, cub_items(g.n, "cpm sort"), 0, 64),
                   "multiplex_layer_cpm: sort query");
    }
    nb::object cub_o = empty(std::max<std::size_t>(tb, 1), "uint8");
    auto cub_buf = nb::cast<nb::ndarray<std::uint8_t, nb::c_contig>>(cub_o);

    double h_out[2] = {0.0, 0.0};
    {
        nb::gil_scoped_release release;
        run_synced(s, [&] {
            if (g.nnz > 0) {
                cuda_check(
                    cudaMemsetAsync(n_heavy_arr.data(), 0, sizeof(int), s),
                    "multiplex_layer_cpm: clear n_heavy");
                mpx_layer_mod_rows_normal_kernel<<<grid_rows(g.n), kBlock, 0,
                                                   s>>>(
                    g, labels.data(), row_l.data(), heavy.data(),
                    n_heavy_arr.data());
                CUDA_CHECK_LAST_ERROR(mpx_layer_mod_rows_normal_kernel);

                int h_nh = 0;
                cuda_check(
                    cudaMemcpyAsync(&h_nh, n_heavy_arr.data(), sizeof(int),
                                    cudaMemcpyDeviceToHost, s),
                    "multiplex_layer_cpm: read n_heavy");
                cuda_check(cudaStreamSynchronize(s),
                           "multiplex_layer_cpm: sync heavy");
                if (h_nh > 0) {
                    const unsigned gh = grid_resident(h_nh, 1, 1);
                    mpx_layer_mod_rows_heavy_kernel<<<gh, kTreeThreads, 0, s>>>(
                        g, labels.data(), heavy.data(), h_nh, row_l.data());
                    CUDA_CHECK_LAST_ERROR(mpx_layer_mod_rows_heavy_kernel);
                }
                mpx_tree1024_sum_kernel<<<1, kTreeThreads, 0, s>>>(
                    row_l.data(), g.n, out_buf.data());
                CUDA_CHECK_LAST_ERROR(mpx_tree1024_sum_kernel);
            } else {
                cuda_check(
                    cudaMemsetAsync(out_buf.data(), 0, sizeof(double), s),
                    "multiplex_layer_cpm: zero observed");
            }

            mpx_pack_comm_v_kernel<<<grid_items(g.n), kBlock, 0, s>>>(
                labels.data(), g.n, ka.data());
            CUDA_CHECK_LAST_ERROR(mpx_pack_comm_v_kernel);
            cub::DoubleBuffer<u64> dk(ka.data(), kb.data());
            std::size_t tmp_b = tb;
            cuda_check(cub::DeviceRadixSort::SortKeys(
                           cub_buf.data(), tmp_b, dk,
                           cub_items(g.n, "cpm sort"), 0, 64, s),
                       "multiplex_layer_cpm: sort keys");
            cuda_check(
                cudaMemsetAsync(cstart.data(), 0,
                                static_cast<std::size_t>(C) * sizeof(i64), s),
                "multiplex_layer_cpm: clear cstart");
            cuda_check(
                cudaMemsetAsync(cend.data(), 0,
                                static_cast<std::size_t>(C) * sizeof(i64), s),
                "multiplex_layer_cpm: clear cend");
            mpx_find_comm_bounds_kernel<<<grid_items(g.n), kBlock, 0, s>>>(
                dk.Current(), g.n, cstart.data(), cend.data());
            CUDA_CHECK_LAST_ERROR(mpx_find_comm_bounds_kernel);
            mpx_layer_cpm_terms_kernel<<<grid_items(C), kBlock, 0, s>>>(
                cstart.data(), cend.data(), C, terms.data());
            CUDA_CHECK_LAST_ERROR(mpx_layer_cpm_terms_kernel);
            mpx_tree1024_sum_kernel<<<1, kTreeThreads, 0, s>>>(
                terms.data(), C, out_buf.data() + 1);
            CUDA_CHECK_LAST_ERROR(mpx_tree1024_sum_kernel);

            cuda_check(
                cudaMemcpyAsync(h_out, out_buf.data(), 2 * sizeof(double),
                                cudaMemcpyDeviceToHost, s),
                "multiplex_layer_cpm: read sums");
            cuda_check(cudaStreamSynchronize(s),
                       "multiplex_layer_cpm: final sync");
        });
    }
    // Undirected edges occur twice. Undo that factor in the exponent so a
    // representable score never requires forming twice its edge mass.
    const int shift = scale_exp - val_shift - (directed ? 0 : 1);
    const double pairs = directed ? h_out[1] : 0.5 * h_out[1];
    return std::ldexp(h_out[0], shift) - gamma * pairs;
}

}  // namespace leiden

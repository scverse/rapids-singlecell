#pragma once

// Native CUDA multiplex Leiden local-moving phase (float64, arbitrary L >= 1),
// bitwise deterministic and hub-safe across all degree distributions.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

#include "multiplex_fuse.cuh"

namespace leiden {

constexpr int kMpxWarpMaxDeg = 128;
constexpr int kMpxWideMaxDeg = 256;
constexpr int kMpxWarpSlots = 256;  // load <= 0.50 for deg <= 128
constexpr int kMpxWideSlots = 512;  // load <= 0.50 for deg <= 256
constexpr int kMpxWideBlock = 128;  // 4 warps/block -> 24 KB smem
constexpr i64 kMpxHubChunkEdges = 2000000;
constexpr i64 kMpxHeavyRunLen = 4096;
constexpr int kMpxMoveSubrounds = 4;

// ---------------------------------------------------------------------------
// Reusable CuPy-backed device buffer (keeps VRAM inside CuPy's memory pool)
// ---------------------------------------------------------------------------

struct MpxDevBuf {
    nb::object obj;
    void* ptr = nullptr;
    std::size_t cap = 0;
    cudaStream_t stream = nullptr;

    static cudaError_t sync_stream_nogil(cudaStream_t s) noexcept {
        if (Py_IsInitialized()) {
            // Limited-API-safe GIL release regardless of whether the caller
            // currently holds the GIL (PyGILState_Check is not in abi3).
            nb::gil_scoped_acquire acq;
            nb::gil_scoped_release rel;
            return cudaStreamSynchronize(s);
        }
        return cudaStreamSynchronize(s);
    }

    MpxDevBuf() = default;
    explicit MpxDevBuf(cudaStream_t s) : stream(s) {
    }
    MpxDevBuf(const MpxDevBuf&) = delete;
    MpxDevBuf& operator=(const MpxDevBuf&) = delete;
    MpxDevBuf(MpxDevBuf&& o) noexcept
        : obj(std::move(o.obj)), ptr(o.ptr), cap(o.cap), stream(o.stream) {
        o.ptr = nullptr;
        o.cap = 0;
    }
    MpxDevBuf& operator=(MpxDevBuf&& o) noexcept {
        if (this != &o) {
            if (obj.is_valid()) (void)sync_stream_nogil(stream);
            release();
            obj = std::move(o.obj);
            ptr = o.ptr;
            cap = o.cap;
            stream = o.stream;
            o.ptr = nullptr;
            o.cap = 0;
        }
        return *this;
    }
    ~MpxDevBuf() {
        if (obj.is_valid()) (void)sync_stream_nogil(stream);
        release();
    }

    void release() noexcept {
        if (obj.is_valid()) {
            if (Py_IsInitialized()) {
                try {
                    nb::gil_scoped_acquire gil;
                    try {
                        CupyStreamScope stream_scope(stream);
                        obj.reset();
                    } catch (...) {
                        obj.reset();
                    }
                } catch (...) {
                    (void)obj.release();
                }
            } else {
                (void)obj.release();
            }
        }
        ptr = nullptr;
        cap = 0;
    }

    void reserve(std::size_t bytes, cudaStream_t s = nullptr) {
        if (s != nullptr) stream = s;
        if (bytes <= cap && ptr != nullptr) return;
        const std::size_t alloc_bytes = std::max<std::size_t>(bytes, 1);
        if (obj.is_valid()) {
            cuda_check(sync_stream_nogil(stream),
                       "MpxDevBuf: sync before regrow");
        }
        nb::gil_scoped_acquire gil;
        CupyStreamScope stream_scope(stream);
        obj.reset();
        ptr = nullptr;
        cap = 0;
        auto empty = nb::module_::import_("cupy").attr("empty");
        obj = empty(alloc_bytes, "uint8");
        auto arr = nb::cast<nb::ndarray<std::uint8_t, nb::c_contig>>(obj);
        ptr = arr.data();
        cap = alloc_bytes;
    }

    template <typename T>
    T* as(std::size_t count, cudaStream_t s = nullptr) {
        reserve(count * sizeof(T), s);
        return reinterpret_cast<T*>(ptr);
    }

    template <typename T>
    T* data() const {
        return reinterpret_cast<T*>(ptr);
    }
};

__global__ void mpx_iota_kernel(int* __restrict__ out, i64 n) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride)
        out[v] = static_cast<int>(v);
}

struct MpxWorkspace {
    MpxDevBuf K;             // [2*n * L] MpxKAcc
    MpxDevBuf K_f64;         // [2*n * L] double (when sub-floor k_norm exists)
    MpxDevBuf K_top_v_p1;    // [2*n * L] int (when sub-floor k_norm exists)
    MpxDevBuf K_top_val;     // [2*n * L] double (when sub-floor k_norm exists)
    MpxDevBuf K_rest_f64;    // [2*n * L] double (when sub-floor k_norm exists)
    MpxDevBuf K_parent;      // [n * L] MpxKAcc (refinement)
    MpxDevBuf K_parent_f64;  // packed parent_top_val/rest/top_c slab
                             // (refinement, sub-floor)
    MpxDevBuf cut_sub;       // [n] double (refinement)
    MpxDevBuf ext_v;         // [n] double (refinement)
    MpxDevBuf csize;         // [2*n] int
    MpxDevBuf round_slab;    // single-memset slab for per-subround/refine state
    MpxDevBuf active;        // [n] uint8
    MpxDevBuf prop;          // [n] int
    MpxDevBuf prop_gain;     // [n] double
    MpxDevBuf prop_mag;      // [n] double
    MpxDevBuf normal_list;   // [n] int
    MpxDevBuf wide_list;     // [n] int
    MpxDevBuf hub_list;      // [n] int
    MpxDevBuf movers;        // [n] int
    MpxDevBuf old_c;         // [n] int
    MpxDevBuf new_c;         // [n] int
    MpxDevBuf counters;      // [8] int
    MpxDevBuf u64_a;
    MpxDevBuf u64_b;
    MpxDevBuf f64_a;
    MpxDevBuf f64_b;
    MpxDevBuf i64_a;
    MpxDevBuf i64_b;
    MpxDevBuf i32_a;
    MpxDevBuf i32_b;
    MpxDevBuf i32_c;
    MpxDevBuf cub_tmp;

    explicit MpxWorkspace(cudaStream_t s = nullptr) {
        set_stream(s);
    }

    void set_stream(cudaStream_t s) {
        MpxDevBuf* all[] = {
            &K,           &K_f64,        &K_top_v_p1, &K_top_val, &K_rest_f64,
            &K_parent,    &K_parent_f64, &cut_sub,    &ext_v,     &csize,
            &round_slab,  &active,       &prop,       &prop_gain, &prop_mag,
            &normal_list, &wide_list,    &hub_list,   &movers,    &old_c,
            &new_c,       &counters,     &u64_a,      &u64_b,     &f64_a,
            &f64_b,       &i64_a,        &i64_b,      &i32_a,     &i32_b,
            &i32_c,       &cub_tmp};
        for (MpxDevBuf* b : all) b->stream = s;
    }
};

__device__ __forceinline__ void mpx_store_relaxed_u8(std::uint8_t* p,
                                                     std::uint8_t v) {
    asm volatile("st.relaxed.gpu.global.b8 [%0], %1;" ::"l"(p),
                 "r"(static_cast<unsigned>(v)));
}

__device__ __forceinline__ u64 mpx_pack_winner(double gain, int v) {
    // Full-range positive IEEE-754 float64 exponent + top 20 mantissa bits;
    // tie-break deterministically by smallest vertex ID.
    const u32 gbits =
        static_cast<u32>(static_cast<u64>(__double_as_longlong(gain)) >> 32);
    return (static_cast<u64>(gbits) << 32) |
           static_cast<u64>(~static_cast<u32>(v));
}

__device__ __forceinline__ int mpx_winner_vertex(u64 packed) {
    return packed == 0ull ? -1 : static_cast<int>(~static_cast<u32>(packed));
}

// ---------------------------------------------------------------------------
// Bounded per-layer signed 128-bit fixed-point strength accumulator (scale
// 2^125: 1.0 == {1ll << 61, 0ull}). Total normalized volume per layer is <= 1,
// so community sums never overflow and signed delta updates cannot suffer
// float64 cancellation (e.g. 0.5 + 2^-60 - 0.5 == 2^-60 exactly).
// ---------------------------------------------------------------------------

struct alignas(16) MpxKAcc {
    i64 hi;
    u64 lo;
};

__device__ __forceinline__ MpxKAcc mpx_acc_add(MpxKAcc a, MpxKAcc b) {
    const u64 lo = a.lo + b.lo;
    const i64 carry = (lo < a.lo) ? 1ll : 0ll;
    return {a.hi + b.hi + carry, lo};
}

__device__ __forceinline__ MpxKAcc mpx_acc_sub(MpxKAcc a, MpxKAcc b) {
    const u64 lo = a.lo - b.lo;
    const i64 borrow = (a.lo < b.lo) ? 1ll : 0ll;
    return {a.hi - b.hi - borrow, lo};
}

__device__ __forceinline__ MpxKAcc mpx_acc_neg(MpxKAcc v) {
    if (v.lo == 0ull) return {-v.hi, 0ull};
    return {-v.hi - 1ll, 0ull - v.lo};
}

__device__ __forceinline__ void mpx_acc_atomic_add_signed(MpxKAcc* dst,
                                                          MpxKAcc v) {
    if (v.lo != 0ull) {
        const u64 old_lo = atomicAdd(&dst->lo, v.lo);
        const i64 carry = (old_lo + v.lo < old_lo) ? 1ll : 0ll;
        const i64 hi_inc = v.hi + carry;
        if (hi_inc != 0ll) {
            atomicAdd(reinterpret_cast<u64*>(&dst->hi),
                      static_cast<u64>(hi_inc));
        }
    } else if (v.hi != 0ll) {
        atomicAdd(reinterpret_cast<u64*>(&dst->hi), static_cast<u64>(v.hi));
    }
}

__device__ __forceinline__ void mpx_acc_atomic_add_nonneg(MpxKAcc* dst,
                                                          MpxKAcc v) {
    mpx_acc_atomic_add_signed(dst, v);
}

__device__ __forceinline__ MpxKAcc warp_sum_acc(MpxKAcc x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) {
        MpxKAcc y;
        y.hi = __shfl_xor_sync(kFullMask, x.hi, o);
        y.lo = __shfl_xor_sync(kFullMask, x.lo, o);
        x = mpx_acc_add(x, y);
    }
    return x;
}

__device__ __forceinline__ MpxKAcc tree1024_finish_acc(MpxKAcc v,
                                                       MpxKAcc* smem) {
    const int tid = threadIdx.x;
    smem[tid] = v;
    __syncthreads();
#pragma unroll 1
    for (int step = kTreeThreads / 2; step > 0; step >>= 1) {
        if (tid < step) smem[tid] = mpx_acc_add(smem[tid], smem[tid + step]);
        __syncthreads();
    }
    const MpxKAcc r = smem[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ void warp_argmax_f64_min_id(double& val, int& id) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) {
        const double ov = __shfl_xor_sync(kFullMask, val, o);
        const int oid = __shfl_xor_sync(kFullMask, id, o);
        if (oid >= 0 && (id < 0 || ov > val || (ov == val && oid < id))) {
            val = ov;
            id = oid;
        }
    }
}

__device__ __forceinline__ void tree1024_finish_argmax_f64_min_id(
    double v, int id, double* smem_v, int* smem_id, double& out_v,
    int& out_id) {
    const int tid = threadIdx.x;
    smem_v[tid] = v;
    smem_id[tid] = id;
    __syncthreads();
#pragma unroll 1
    for (int step = kTreeThreads / 2; step > 0; step >>= 1) {
        if (tid < step) {
            const int oid = smem_id[tid + step];
            const double ov = smem_v[tid + step];
            const int cid = smem_id[tid];
            const double cv = smem_v[tid];
            if (oid >= 0 && (cid < 0 || ov > cv || (ov == cv && oid < cid))) {
                smem_v[tid] = ov;
                smem_id[tid] = oid;
            }
        }
        __syncthreads();
    }
    out_v = smem_v[0];
    out_id = smem_id[0];
    __syncthreads();
}

__device__ __forceinline__ MpxKAcc mpx_f64_to_acc(double x) {
    if (!(x > 0.0)) return {0ll, 0ull};
    const u64 bits = static_cast<u64>(__double_as_longlong(x));
    const int biased_exp = static_cast<int>((bits >> 52) & 0x7ffull);
    const u64 frac = bits & 0x000fffffffffffffull;
    if (biased_exp == 0) return {0ll, 0ull};
    const int exp = biased_exp - 1023;
    const u64 mant = (1ull << 52) | frac;
    const int shift = exp + 73;  // exact mant * 2^(exp - 52 + 125)
    // Any value < 2^-73 cannot be represented bit-exact in 128-bit scale 2^125
    // without rounding; route it to K_f64 at full 53-bit float64 precision.
    if (shift < 0) return {0ll, 0ull};
    if (shift >= 74) return {1ll << 62, 0ull};
    if (shift >= 64) return {static_cast<i64>(mant << (shift - 64)), 0ull};
    if (shift > 0) {
        return {static_cast<i64>(mant >> (64 - shift)), mant << shift};
    }
    return {0ll, mant};
}

__device__ __forceinline__ double mpx_acc_to_f64(MpxKAcc a) {
    if (a.hi == 0ll && a.lo == 0ull) return 0.0;
    const bool neg = a.hi < 0ll;
    u64 hi, lo;
    if (neg) {
        lo = 0ull - a.lo;
        hi = static_cast<u64>(-a.hi - (a.lo != 0ull ? 1ll : 0ll));
    } else {
        hi = static_cast<u64>(a.hi);
        lo = a.lo;
    }
    double mag;
    if (hi != 0ull) {
        const int lz = __clzll(static_cast<long long>(hi));
        const u64 top = (lz == 0) ? hi : ((hi << lz) | (lo >> (64 - lz)));
        const u64 rem = (lz == 0) ? lo : (lo << lz);
        const u64 mant = top >> 11;
        const u64 round_bits = (top & 0x7ffull) | (rem != 0ull ? 1ull : 0ull);
        const u64 rounded = mant + ((round_bits > 0x400ull ||
                                     (round_bits == 0x400ull && (mant & 1ull)))
                                        ? 1ull
                                        : 0ull);
        mag = ldexp(static_cast<double>(rounded), -50 - lz);
    } else {
        mag = ldexp(__ull2double_rn(lo), -125);
    }
    return neg ? -mag : mag;
}

__global__ void mpx_quantize_k_norm_kernel(
    const double* __restrict__ k_norm, i64 count, MpxKAcc* __restrict__ k_acc,
    int* __restrict__ has_subfloor, u32* __restrict__ err_flags = nullptr) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    int local_sub = 0;
    int local_bad = 0;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const double x = k_norm[i];
        if (!isfinite(x) || x < 0.0) {
            local_bad = 1;
            k_acc[i] = {0ll, 0ull};
            continue;
        }
        const MpxKAcc q = mpx_f64_to_acc(x);
        k_acc[i] = q;
        if (x > 0.0 && q.hi == 0ll && q.lo == 0ull) local_sub = 1;
    }
    if (local_sub && has_subfloor) atomicOr(has_subfloor, 1);
    if (local_bad && err_flags) atomicOr(err_flags, kMpxErrKnorm);
}

__global__ void mpx_init_k_sub_kernel(const double* __restrict__ k_norm,
                                      const MpxKAcc* __restrict__ k_acc,
                                      i64 count, double* __restrict__ k_sub) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const MpxKAcc q = k_acc[i];
        k_sub[i] = (q.hi == 0ll && q.lo == 0ull) ? k_norm[i] : 0.0;
    }
}

// ---------------------------------------------------------------------------
// Deterministic community sums K[c, l] and delta updates (exact 128-bit int)
// ---------------------------------------------------------------------------

__global__ void mpx_init_csize_bounds_kernel(const i64* __restrict__ cstart,
                                             const i64* __restrict__ cend,
                                             i64 C, int* __restrict__ csize) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 c = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; c < C;
         c += stride) {
        csize[c] = static_cast<int>(cend[c] - cstart[c]);
    }
}

__global__ void mpx_sum_k_from_sorted_normal_kernel(
    const u64* __restrict__ sorted_keys, const i64* __restrict__ cstart,
    const i64* __restrict__ cend, const MpxKAcc* __restrict__ k_acc,
    const double* __restrict__ k_sub, i64 C, int L, MpxKAcc* __restrict__ K_out,
    double* __restrict__ K_f64_out, double* __restrict__ kn_out,
    bool carry_subfloor, int* __restrict__ heavy_comms,
    int* __restrict__ n_heavy, int* __restrict__ K_top_v_p1_out = nullptr,
    double* __restrict__ K_top_val_out = nullptr,
    double* __restrict__ K_rest_f64_out = nullptr) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    const bool do_acc = (K_out != nullptr && k_acc != nullptr);
    const bool do_top = (k_sub != nullptr && K_top_v_p1_out != nullptr &&
                         K_top_val_out != nullptr && K_rest_f64_out != nullptr);
    const bool sum_sub = (k_sub != nullptr && (K_f64_out != nullptr ||
                                               kn_out != nullptr || do_top));
    for (i64 c = warp0; c < C; c += nwarps) {
        const i64 b = cstart[c];
        const i64 e = cend[c];
        if (e - b > kMpxHeavyRunLen) {
            if (lane == 0) {
                const int pos = atomicAdd(n_heavy, 1);
                heavy_comms[pos] = static_cast<int>(c);
            }
            continue;
        }
        for (int l = 0; l < L; ++l) {
            MpxKAcc acc{0ll, 0ull};
            if (do_top) {
                double best_v = 0.0;
                int best_id = -1;
                for (i64 i = b + lane; i < e; i += kWarp) {
                    const int v =
                        static_cast<int>(sorted_keys[i] & 0xffffffffull);
                    const i64 idx = static_cast<i64>(v) * L + l;
                    if (do_acc) acc = mpx_acc_add(acc, k_acc[idx]);
                    const double kv = k_sub[idx];
                    if (kv > 0.0 && (best_id < 0 || kv > best_v ||
                                     (kv == best_v && v < best_id))) {
                        best_v = kv;
                        best_id = v;
                    }
                }
                if (do_acc) acc = warp_sum_acc(acc);
                warp_argmax_f64_min_id(best_v, best_id);
                double rest = 0.0;
                if (best_id >= 0) {
                    for (i64 i = b + lane; i < e; i += kWarp) {
                        const int v =
                            static_cast<int>(sorted_keys[i] & 0xffffffffull);
                        if (v != best_id) {
                            rest = __dadd_rn(
                                rest, k_sub[static_cast<i64>(v) * L + l]);
                        }
                    }
                    rest = warp_sum_rn(rest);
                }
                if (lane == 0) {
                    const i64 cl = c * L + l;
                    double total_sub = __dadd_rn(best_v, rest);
                    if (carry_subfloor && do_acc && total_sub > 0.0) {
                        const MpxKAcc q = mpx_f64_to_acc(total_sub);
                        if (q.hi != 0ll || q.lo != 0ull) {
                            acc = mpx_acc_add(acc, q);
                            best_id = -1;
                            best_v = 0.0;
                            rest = 0.0;
                            total_sub = 0.0;
                        }
                    }
                    if (do_acc) K_out[cl] = acc;
                    K_top_v_p1_out[cl] = best_id + 1;
                    K_top_val_out[cl] = best_v;
                    K_rest_f64_out[cl] = rest;
                    if (K_f64_out != nullptr) K_f64_out[cl] = total_sub;
                    if (kn_out != nullptr) {
                        kn_out[cl] = __dadd_rn(mpx_acc_to_f64(acc), total_sub);
                    }
                }
                continue;
            }
            double acc_f = 0.0;
            for (i64 i = b + lane; i < e; i += kWarp) {
                const int v = static_cast<int>(sorted_keys[i] & 0xffffffffull);
                const i64 idx = static_cast<i64>(v) * L + l;
                if (do_acc) acc = mpx_acc_add(acc, k_acc[idx]);
                if (sum_sub) acc_f = __dadd_rn(acc_f, k_sub[idx]);
            }
            if (do_acc) acc = warp_sum_acc(acc);
            if (sum_sub) acc_f = warp_sum_rn(acc_f);
            if (lane == 0) {
                if (carry_subfloor && do_acc && sum_sub && acc_f > 0.0) {
                    const MpxKAcc q = mpx_f64_to_acc(acc_f);
                    if (q.hi != 0ll || q.lo != 0ull) {
                        acc = mpx_acc_add(acc, q);
                        acc_f = 0.0;
                    }
                }
                if (do_acc) K_out[c * L + l] = acc;
                if (K_f64_out != nullptr) K_f64_out[c * L + l] = acc_f;
                if (kn_out != nullptr) {
                    kn_out[c * L + l] = __dadd_rn(mpx_acc_to_f64(acc), acc_f);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(kTreeThreads)
    mpx_sum_k_from_sorted_heavy_kernel(
        const u64* __restrict__ sorted_keys, const i64* __restrict__ cstart,
        const i64* __restrict__ cend, const MpxKAcc* __restrict__ k_acc,
        const double* __restrict__ k_sub, const int* __restrict__ heavy_comms,
        int n_heavy, int L, MpxKAcc* __restrict__ K_out,
        double* __restrict__ K_f64_out, double* __restrict__ kn_out,
        bool carry_subfloor, int* __restrict__ K_top_v_p1_out = nullptr,
        double* __restrict__ K_top_val_out = nullptr,
        double* __restrict__ K_rest_f64_out = nullptr) {
    __shared__ MpxKAcc smem[kTreeThreads];
    __shared__ double smem_f[kTreeThreads];
    __shared__ int smem_id[kTreeThreads];
    const int tid = threadIdx.x;
    const bool do_acc = (K_out != nullptr && k_acc != nullptr);
    const bool do_top = (k_sub != nullptr && K_top_v_p1_out != nullptr &&
                         K_top_val_out != nullptr && K_rest_f64_out != nullptr);
    const bool sum_sub = (k_sub != nullptr && (K_f64_out != nullptr ||
                                               kn_out != nullptr || do_top));
    for (int hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
        const i64 c = heavy_comms[hi];
        const i64 b = cstart[c];
        const i64 e = cend[c];
        for (int l = 0; l < L; ++l) {
            MpxKAcc acc{0ll, 0ull};
            if (do_top) {
                double loc_v = 0.0;
                int loc_id = -1;
                for (i64 i = b + tid; i < e; i += kTreeThreads) {
                    const int v =
                        static_cast<int>(sorted_keys[i] & 0xffffffffull);
                    const i64 idx = static_cast<i64>(v) * L + l;
                    if (do_acc) acc = mpx_acc_add(acc, k_acc[idx]);
                    const double kv = k_sub[idx];
                    if (kv > 0.0 && (loc_id < 0 || kv > loc_v ||
                                     (kv == loc_v && v < loc_id))) {
                        loc_v = kv;
                        loc_id = v;
                    }
                }
                MpxKAcc sum{0ll, 0ull};
                if (do_acc) sum = tree1024_finish_acc(acc, smem);
                double best_v = 0.0;
                int best_id = -1;
                tree1024_finish_argmax_f64_min_id(loc_v, loc_id, smem_f,
                                                  smem_id, best_v, best_id);
                double rest = 0.0;
                if (best_id >= 0) {
                    double acc_r = 0.0;
                    for (i64 i = b + tid; i < e; i += kTreeThreads) {
                        const int v =
                            static_cast<int>(sorted_keys[i] & 0xffffffffull);
                        if (v != best_id) {
                            acc_r = __dadd_rn(
                                acc_r, k_sub[static_cast<i64>(v) * L + l]);
                        }
                    }
                    rest = tree1024_finish(acc_r, smem_f);
                }
                if (tid == 0) {
                    const i64 cl = c * L + l;
                    double total_sub = __dadd_rn(best_v, rest);
                    if (carry_subfloor && do_acc && total_sub > 0.0) {
                        const MpxKAcc q = mpx_f64_to_acc(total_sub);
                        if (q.hi != 0ll || q.lo != 0ull) {
                            sum = mpx_acc_add(sum, q);
                            best_id = -1;
                            best_v = 0.0;
                            rest = 0.0;
                            total_sub = 0.0;
                        }
                    }
                    if (do_acc) K_out[cl] = sum;
                    K_top_v_p1_out[cl] = best_id + 1;
                    K_top_val_out[cl] = best_v;
                    K_rest_f64_out[cl] = rest;
                    if (K_f64_out != nullptr) K_f64_out[cl] = total_sub;
                    if (kn_out != nullptr) {
                        kn_out[cl] = __dadd_rn(mpx_acc_to_f64(sum), total_sub);
                    }
                }
                __syncthreads();
                continue;
            }
            double acc_f = 0.0;
            for (i64 i = b + tid; i < e; i += kTreeThreads) {
                const int v = static_cast<int>(sorted_keys[i] & 0xffffffffull);
                const i64 idx = static_cast<i64>(v) * L + l;
                if (do_acc) acc = mpx_acc_add(acc, k_acc[idx]);
                if (sum_sub) acc_f = __dadd_rn(acc_f, k_sub[idx]);
            }
            MpxKAcc sum{0ll, 0ull};
            if (do_acc) sum = tree1024_finish_acc(acc, smem);
            double sum_f = 0.0;
            if (sum_sub) sum_f = tree1024_finish(acc_f, smem_f);
            if (tid == 0) {
                if (carry_subfloor && do_acc && sum_sub && sum_f > 0.0) {
                    const MpxKAcc q = mpx_f64_to_acc(sum_f);
                    if (q.hi != 0ll || q.lo != 0ull) {
                        sum = mpx_acc_add(sum, q);
                        sum_f = 0.0;
                    }
                }
                if (do_acc) K_out[c * L + l] = sum;
                if (K_f64_out != nullptr) K_f64_out[c * L + l] = sum_f;
                if (kn_out != nullptr) {
                    kn_out[c * L + l] = __dadd_rn(mpx_acc_to_f64(sum), sum_f);
                }
            }
            __syncthreads();
        }
    }
}

// Compute K_out[0..C, 0..L) and optional csize[0..C) / K_f64_out[0..C, 0..L) /
// kn_out[0..C, 0..L) / K_top_{v_p1,val,rest_f64}_out[0..C, 0..L) from P[0..n)
// in [0, C). Also leaves sorted (P[v]<<32|v) in *sorted_out and bounds in
// cstart/cend.
inline void mpx_compute_K_from_P(
    i64 n, int L, i64 C, const int* P, const MpxKAcc* k_acc, MpxKAcc* K_out,
    int* csize_out, MpxWorkspace& ws, cudaStream_t s,
    u64** sorted_out = nullptr, i64** cstart_out = nullptr,
    i64** cend_out = nullptr, const double* k_sub = nullptr,
    double* K_f64_out = nullptr, double* kn_out = nullptr,
    bool carry_subfloor = false, int* K_top_v_p1_out = nullptr,
    double* K_top_val_out = nullptr, double* K_rest_f64_out = nullptr) {
    if (n == 0 || C == 0) return;
    u64* ka = ws.u64_a.as<u64>(static_cast<std::size_t>(n));
    u64* kb = ws.u64_b.as<u64>(static_cast<std::size_t>(n));
    i64* cstart = ws.i64_a.as<i64>(static_cast<std::size_t>(C));
    i64* cend = ws.i64_b.as<i64>(static_cast<std::size_t>(C));
    int* heavy = ws.i32_a.as<int>(static_cast<std::size_t>(C));
    int* n_heavy = ws.counters.as<int>(8);

    std::size_t tb = 0;
    {
        cub::DoubleBuffer<u64> dk(ka, kb);
        cuda_check(cub::DeviceRadixSort::SortKeys(
                       nullptr, tb, dk, cub_items(n, "mpx K sort"), 0, 64),
                   "mpx_compute_K_from_P: sort query");
    }
    void* cub_p = ws.cub_tmp.as<std::uint8_t>(std::max<std::size_t>(tb, 1));

    mpx_pack_comm_v_kernel<<<grid_items(n), kBlock, 0, s>>>(P, n, ka);
    CUDA_CHECK_LAST_ERROR(mpx_pack_comm_v_kernel);
    cub::DoubleBuffer<u64> dk(ka, kb);
    std::size_t tmp_b = tb;
    cuda_check(cub::DeviceRadixSort::SortKeys(
                   cub_p, tmp_b, dk, cub_items(n, "mpx K sort"), 0, 64, s),
               "mpx_compute_K_from_P: sort keys");

    cuda_check(cudaMemsetAsync(cstart, 0,
                               static_cast<std::size_t>(C) * sizeof(i64), s),
               "mpx_compute_K_from_P: clear cstart");
    cuda_check(
        cudaMemsetAsync(cend, 0, static_cast<std::size_t>(C) * sizeof(i64), s),
        "mpx_compute_K_from_P: clear cend");
    cuda_check(cudaMemsetAsync(n_heavy, 0, sizeof(int), s),
               "mpx_compute_K_from_P: clear n_heavy");

    mpx_find_comm_bounds_kernel<<<grid_items(n), kBlock, 0, s>>>(
        dk.Current(), n, cstart, cend);
    CUDA_CHECK_LAST_ERROR(mpx_find_comm_bounds_kernel);

    if (csize_out) {
        mpx_init_csize_bounds_kernel<<<grid_items(C), kBlock, 0, s>>>(
            cstart, cend, C, csize_out);
        CUDA_CHECK_LAST_ERROR(mpx_init_csize_bounds_kernel);
    }

    mpx_sum_k_from_sorted_normal_kernel<<<grid_rows(C), kBlock, 0, s>>>(
        dk.Current(), cstart, cend, k_acc, k_sub, C, L, K_out, K_f64_out,
        kn_out, carry_subfloor, heavy, n_heavy, K_top_v_p1_out, K_top_val_out,
        K_rest_f64_out);
    CUDA_CHECK_LAST_ERROR(mpx_sum_k_from_sorted_normal_kernel);

    int h_nh = 0;
    cuda_check(
        cudaMemcpyAsync(&h_nh, n_heavy, sizeof(int), cudaMemcpyDeviceToHost, s),
        "mpx_compute_K_from_P: read n_heavy");
    cuda_check(cudaStreamSynchronize(s), "mpx_compute_K_from_P: sync heavy");
    if (h_nh > 0) {
        const unsigned gh = grid_resident(h_nh, 1, 1);
        mpx_sum_k_from_sorted_heavy_kernel<<<gh, kTreeThreads, 0, s>>>(
            dk.Current(), cstart, cend, k_acc, k_sub, heavy, h_nh, L, K_out,
            K_f64_out, kn_out, carry_subfloor, K_top_v_p1_out, K_top_val_out,
            K_rest_f64_out);
        CUDA_CHECK_LAST_ERROR(mpx_sum_k_from_sorted_heavy_kernel);
    }

    if (sorted_out) *sorted_out = dk.Current();
    if (cstart_out) *cstart_out = cstart;
    if (cend_out) *cend_out = cend;
}

// Deterministic delta updates to K[c, l] for `m` moved vertices.
__global__ void mpx_emit_k_deltas_kernel(const int* __restrict__ movers,
                                         const int* __restrict__ old_c,
                                         const int* __restrict__ new_c, i64 m,
                                         u64* __restrict__ keys) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; i < m;
         i += stride) {
        const u64 v = static_cast<u64>(static_cast<u32>(movers[i]));
        keys[2 * i] = (static_cast<u64>(static_cast<u32>(old_c[i])) << 32) |
                      (v << 1) | 0ull;
        keys[2 * i + 1] = (static_cast<u64>(static_cast<u32>(new_c[i])) << 32) |
                          (v << 1) | 1ull;
    }
}

__global__ void mpx_mark_delta_runs_kernel(const u64* __restrict__ keys,
                                           i64 count, int* __restrict__ flags) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        flags[i] = (i == 0 || (keys[i] >> 32) != (keys[i - 1] >> 32)) ? 1 : 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) flags[count] = 0;
}

__global__ void mpx_apply_k_deltas_normal_kernel(
    const u64* __restrict__ keys, const i64* __restrict__ starts, i64 n_runs,
    i64 total, const int* __restrict__ csize, const MpxKAcc* __restrict__ k_acc,
    const double* __restrict__ k_sub, int L, MpxKAcc* __restrict__ K,
    double* __restrict__ K_f64, int* __restrict__ heavy_runs,
    int* __restrict__ n_heavy) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    const bool do_f64 = (K_f64 != nullptr && k_sub != nullptr);
    for (i64 r = warp0; r < n_runs; r += nwarps) {
        const i64 b = starts[r];
        const i64 e = (r + 1 < n_runs) ? starts[r + 1] : total;
        const i64 c = static_cast<i64>(keys[b] >> 32);
        if (csize[c] == 0) {
            for (int l = lane; l < L; l += kWarp) {
                K[c * L + l] = {0ll, 0ull};
                if (do_f64) K_f64[c * L + l] = 0.0;
            }
            continue;
        }
        if (e - b > kMpxHeavyRunLen) {
            if (lane == 0) {
                const int pos = atomicAdd(n_heavy, 1);
                heavy_runs[pos] = static_cast<int>(r);
            }
            continue;
        }
        for (int l = 0; l < L; ++l) {
            MpxKAcc acc{0ll, 0ull};
            double acc_f = 0.0;
            for (i64 i = b + lane; i < e; i += kWarp) {
                const u64 k = keys[i];
                const i64 v = static_cast<i64>((k >> 1) & 0x7fffffffull);
                const MpxKAcc kv = k_acc[v * L + l];
                acc = (k & 1ull) ? mpx_acc_add(acc, kv) : mpx_acc_sub(acc, kv);
                if (do_f64) {
                    const double kv_f = k_sub[v * L + l];
                    acc_f = (k & 1ull) ? __dadd_rn(acc_f, kv_f)
                                       : __dsub_rn(acc_f, kv_f);
                }
            }
            acc = warp_sum_acc(acc);
            if (do_f64) acc_f = warp_sum_rn(acc_f);
            if (lane == 0) {
                K[c * L + l] = mpx_acc_add(K[c * L + l], acc);
                if (do_f64)
                    K_f64[c * L + l] = __dadd_rn(K_f64[c * L + l], acc_f);
            }
        }
    }
}

__global__ void __launch_bounds__(kTreeThreads) mpx_apply_k_deltas_heavy_kernel(
    const u64* __restrict__ keys, const i64* __restrict__ starts, i64 n_runs,
    i64 total, const MpxKAcc* __restrict__ k_acc,
    const double* __restrict__ k_sub, const int* __restrict__ heavy_runs,
    int n_heavy, int L, MpxKAcc* __restrict__ K, double* __restrict__ K_f64) {
    __shared__ MpxKAcc smem[kTreeThreads];
    __shared__ double smem_f[kTreeThreads];
    const int tid = threadIdx.x;
    const bool do_f64 = (K_f64 != nullptr && k_sub != nullptr);
    for (int hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
        const i64 r = heavy_runs[hi];
        const i64 b = starts[r];
        const i64 e = (r + 1 < n_runs) ? starts[r + 1] : total;
        const i64 c = static_cast<i64>(keys[b] >> 32);
        for (int l = 0; l < L; ++l) {
            MpxKAcc acc{0ll, 0ull};
            double acc_f = 0.0;
            for (i64 i = b + tid; i < e; i += kTreeThreads) {
                const u64 k = keys[i];
                const i64 v = static_cast<i64>((k >> 1) & 0x7fffffffull);
                const MpxKAcc kv = k_acc[v * L + l];
                acc = (k & 1ull) ? mpx_acc_add(acc, kv) : mpx_acc_sub(acc, kv);
                if (do_f64) {
                    const double kv_f = k_sub[v * L + l];
                    acc_f = (k & 1ull) ? __dadd_rn(acc_f, kv_f)
                                       : __dsub_rn(acc_f, kv_f);
                }
            }
            const MpxKAcc sum = tree1024_finish_acc(acc, smem);
            double sum_f = 0.0;
            if (do_f64) sum_f = tree1024_finish(acc_f, smem_f);
            if (tid == 0) {
                K[c * L + l] = mpx_acc_add(K[c * L + l], sum);
                if (do_f64)
                    K_f64[c * L + l] = __dadd_rn(K_f64[c * L + l], sum_f);
            }
            __syncthreads();
        }
    }
}

// Exact deterministic 128-bit integer atomic delta update to K[c, l] when
// K_f64 is not needed (two's-complement 128-bit addition is associative and
// commutative, so results are bit-identical regardless of thread scheduling).
__global__ void mpx_apply_k_deltas_atomic_kernel(
    const int* __restrict__ movers, const int* __restrict__ old_c,
    const int* __restrict__ new_c, i64 m, int L,
    const MpxKAcc* __restrict__ k_acc, MpxKAcc* __restrict__ K) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; i < m;
         i += stride) {
        const i64 v = movers[i];
        const i64 oc = old_c[i];
        const i64 nc = new_c[i];
        const MpxKAcc* kv_ptr = k_acc + v * L;
        MpxKAcc* ko_ptr = K + oc * L;
        MpxKAcc* kn_ptr = K + nc * L;
#pragma unroll 4
        for (int l = 0; l < L; ++l) {
            const MpxKAcc kv = kv_ptr[l];
            if (kv.hi == 0ll && kv.lo == 0ull) continue;
            mpx_acc_atomic_add_signed(&ko_ptr[l], mpx_acc_neg(kv));
            mpx_acc_atomic_add_signed(&kn_ptr[l], kv);
        }
    }
}

inline void mpx_apply_K_deltas(i64 m, int L, const int* movers,
                               const int* old_c, const int* new_c,
                               const int* csize, const MpxKAcc* k_acc,
                               MpxKAcc* K, MpxWorkspace& ws, cudaStream_t s,
                               const double* k_sub = nullptr,
                               double* K_f64 = nullptr,
                               bool force_sorted = false) {
    if (m <= 0) return;
    if (K_f64 == nullptr && !force_sorted) {
        mpx_apply_k_deltas_atomic_kernel<<<grid_items(m), kBlock, 0, s>>>(
            movers, old_c, new_c, m, L, k_acc, K);
        CUDA_CHECK_LAST_ERROR(mpx_apply_k_deltas_atomic_kernel);
        return;
    }
    const i64 cnt = 2 * m;
    u64* ka = ws.u64_a.as<u64>(static_cast<std::size_t>(cnt));
    u64* kb = ws.u64_b.as<u64>(static_cast<std::size_t>(cnt));
    int* flg = ws.i32_a.as<int>(static_cast<std::size_t>(cnt + 1));
    i64* rnk = ws.i64_a.as<i64>(static_cast<std::size_t>(cnt + 1));
    i64* st = ws.i64_b.as<i64>(static_cast<std::size_t>(cnt));
    int* heavy = ws.i32_b.as<int>(static_cast<std::size_t>(cnt));
    int* n_heavy = ws.counters.as<int>(8);

    std::size_t tb_sort = 0, tb_scan = 0;
    {
        cub::DoubleBuffer<u64> dk(ka, kb);
        cuda_check(
            cub::DeviceRadixSort::SortKeys(nullptr, tb_sort, dk,
                                           cub_items(cnt, "delta sort"), 0, 64),
            "mpx_apply_K_deltas: sort query");
        cuda_check(
            cub::DeviceScan::ExclusiveSum(nullptr, tb_scan, flg, rnk,
                                          cub_items(cnt + 1, "delta scan")),
            "mpx_apply_K_deltas: scan query");
    }
    const std::size_t tb = std::max(tb_sort, tb_scan);
    void* cub_p = ws.cub_tmp.as<std::uint8_t>(std::max<std::size_t>(tb, 1));

    mpx_emit_k_deltas_kernel<<<grid_items(m), kBlock, 0, s>>>(movers, old_c,
                                                              new_c, m, ka);
    CUDA_CHECK_LAST_ERROR(mpx_emit_k_deltas_kernel);

    cub::DoubleBuffer<u64> dk(ka, kb);
    std::size_t tmp_b = tb;
    cuda_check(cub::DeviceRadixSort::SortKeys(
                   cub_p, tmp_b, dk, cub_items(cnt, "delta sort"), 0, 64, s),
               "mpx_apply_K_deltas: sort keys");

    mpx_mark_delta_runs_kernel<<<grid_items(cnt), kBlock, 0, s>>>(dk.Current(),
                                                                  cnt, flg);
    CUDA_CHECK_LAST_ERROR(mpx_mark_delta_runs_kernel);

    tmp_b = tb;
    cuda_check(cub::DeviceScan::ExclusiveSum(
                   cub_p, tmp_b, flg, rnk, cub_items(cnt + 1, "delta scan"), s),
               "mpx_apply_K_deltas: scan runs");

    i64 n_runs = 0;
    cuda_check(cudaMemcpyAsync(&n_runs, rnk + cnt, sizeof(i64),
                               cudaMemcpyDeviceToHost, s),
               "mpx_apply_K_deltas: read n_runs");
    cuda_check(cudaStreamSynchronize(s), "mpx_apply_K_deltas: sync n_runs");
    if (n_runs == 0) return;

    mpx_scatter_starts_kernel<<<grid_items(cnt), kBlock, 0, s>>>(flg, rnk, cnt,
                                                                 st);
    CUDA_CHECK_LAST_ERROR(mpx_scatter_starts_kernel);

    cuda_check(cudaMemsetAsync(n_heavy, 0, sizeof(int), s),
               "mpx_apply_K_deltas: clear n_heavy");
    mpx_apply_k_deltas_normal_kernel<<<grid_rows(n_runs), kBlock, 0, s>>>(
        dk.Current(), st, n_runs, cnt, csize, k_acc, k_sub, L, K, K_f64, heavy,
        n_heavy);
    CUDA_CHECK_LAST_ERROR(mpx_apply_k_deltas_normal_kernel);

    int h_nh = 0;
    cuda_check(
        cudaMemcpyAsync(&h_nh, n_heavy, sizeof(int), cudaMemcpyDeviceToHost, s),
        "mpx_apply_K_deltas: read n_heavy");
    cuda_check(cudaStreamSynchronize(s), "mpx_apply_K_deltas: sync heavy");
    if (h_nh > 0) {
        const unsigned gh = grid_resident(h_nh, 1, 1);
        mpx_apply_k_deltas_heavy_kernel<<<gh, kTreeThreads, 0, s>>>(
            dk.Current(), st, n_runs, cnt, k_acc, k_sub, heavy, h_nh, L, K,
            K_f64);
        CUDA_CHECK_LAST_ERROR(mpx_apply_k_deltas_heavy_kernel);
    }
}

// ---------------------------------------------------------------------------
// Deterministic order-preserving label compaction P[0..n) in [0, max_c) -> [0,
// C)
// ---------------------------------------------------------------------------

__global__ void mpx_mark_used_kernel(const int* __restrict__ P, i64 n,
                                     int* __restrict__ used) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        global_store_relaxed(&used[P[v]], 1);
    }
}

__global__ void mpx_remap_labels_kernel(int* __restrict__ P, i64 n,
                                        const int* __restrict__ rank) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        P[v] = rank[P[v]];
    }
}

inline i64 mpx_compact_labels(i64 n, i64 max_c, int* P, MpxWorkspace& ws,
                              cudaStream_t s) {
    if (n == 0 || max_c <= 0) return 0;
    int* used = ws.i32_a.as<int>(static_cast<std::size_t>(max_c + 1));
    int* rank = ws.i32_b.as<int>(static_cast<std::size_t>(max_c + 1));
    std::size_t tb = 0;
    cuda_check(
        cub::DeviceScan::ExclusiveSum(nullptr, tb, used, rank,
                                      cub_items(max_c + 1, "mpx compact")),
        "mpx_compact_labels: scan query");
    void* cub_p = ws.cub_tmp.as<std::uint8_t>(std::max<std::size_t>(tb, 1));

    cuda_check(
        cudaMemsetAsync(used, 0,
                        static_cast<std::size_t>(max_c + 1) * sizeof(int), s),
        "mpx_compact_labels: clear used");
    mpx_mark_used_kernel<<<grid_items(n), kBlock, 0, s>>>(P, n, used);
    CUDA_CHECK_LAST_ERROR(mpx_mark_used_kernel);

    std::size_t tmp_b = tb;
    cuda_check(
        cub::DeviceScan::ExclusiveSum(cub_p, tmp_b, used, rank,
                                      cub_items(max_c + 1, "mpx compact"), s),
        "mpx_compact_labels: scan");

    mpx_remap_labels_kernel<<<grid_items(n), kBlock, 0, s>>>(P, n, rank);
    CUDA_CHECK_LAST_ERROR(mpx_remap_labels_kernel);

    int h_C = 0;
    cuda_check(cudaMemcpyAsync(&h_C, rank + max_c, sizeof(int),
                               cudaMemcpyDeviceToHost, s),
               "mpx_compact_labels: read C");
    cuda_check(cudaStreamSynchronize(s), "mpx_compact_labels: sync C");
    return static_cast<i64>(h_C);
}

// ---------------------------------------------------------------------------
// Local moving kernels (3-tier hub-safe DECIDE + conflict-free parallel commit)
// ---------------------------------------------------------------------------

__device__ __forceinline__ int mpx_subround(u64 sweep_ctx, int v, int S) {
    return static_cast<int>(
        static_cast<u32>(mix64(sweep_ctx ^ static_cast<u64>(v)) >> 32) %
        static_cast<u32>(S));
}

__device__ __forceinline__ int mpx_comm_role(u64 round_ctx, int c) {
    return static_cast<int>(
        fmix32(static_cast<u32>(c) ^ static_cast<u32>(round_ctx)) & 1u);
}

// Both edge weights and null penalties can involve a serial sum over
// layers. Its roundoff bound grows with the number of terms (two per
// directed layer). Keep the usual safety margin for short sums.
__host__ __device__ __forceinline__ double mpx_gain_rtol(int L) {
    return static_cast<double>(L > 64 ? L : 64) * DBL_EPSILON;
}

__device__ __forceinline__ bool mpx_gain_better(double d1, int c1, double d2,
                                                int c2) {
    if (d1 != d2) return d1 > d2;
    return c1 < c2;
}

__device__ __forceinline__ void mpx_warp_table_add_f64(int* keys, double* vals,
                                                       u32 mask, int key,
                                                       double sum) {
    u32 h = fmix32(static_cast<u32>(key)) & mask;
    while (true) {
        const int cur = shared_load_relaxed(&keys[h]);
        if (cur == key) {
            vals[h] = __dadd_rn(vals[h], sum);
            return;
        }
        if (cur == -1) {
            if (atomicCAS_block(&keys[h], -1, key) == -1) {
                vals[h] = sum;
                return;
            }
            continue;
        }
        h = (h + 1) & mask;
    }
}

__device__ __forceinline__ double mpx_warp_table_get_f64(const int* keys,
                                                         const double* vals,
                                                         u32 mask, int key) {
    u32 h = fmix32(static_cast<u32>(key)) & mask;
    while (true) {
        const int cur = keys[h];
        if (cur == key) return vals[h];
        if (cur == -1) return 0.0;
        h = (h + 1) & mask;
    }
}

__device__ __forceinline__ double mpx_move_delta(
    double e_t, double e_s, i64 v, int s, int t, int csize_s, int L,
    const MpxKAcc* __restrict__ k_acc, const double* __restrict__ k_norm,
    const double* __restrict__ k_sub, const MpxKAcc* __restrict__ K,
    const double* __restrict__ K_f64, const int* __restrict__ K_top_v_p1,
    const double* __restrict__ K_top_val, const double* __restrict__ K_rest_f64,
    const double* __restrict__ alpha, double& mag_out, bool directed = false) {
    const MpxKAcc* kv_ptr = k_acc + v * L;
    const MpxKAcc* ks_ptr = K + static_cast<i64>(s) * L;
    const MpxKAcc* kt_ptr = (t >= 0) ? (K + static_cast<i64>(t) * L) : nullptr;
    double pen = 0.0;
    double pmag = 0.0;
    if (directed) {
        const int n_alpha = L >> 1;
        if (K_f64 == nullptr) {
#pragma unroll 4
            for (int l = 0; l < n_alpha; ++l) {
                const int lo = 2 * l;
                const int li = lo + 1;
                const MpxKAcc av_q = kv_ptr[lo];
                const MpxKAcc bv_q = kv_ptr[li];
                if (av_q.hi == 0ll && av_q.lo == 0ull && bv_q.hi == 0ll &&
                    bv_q.lo == 0ull) {
                    continue;
                }
                const MpxKAcc as_q = ks_ptr[lo];
                const MpxKAcc bs_q = ks_ptr[li];
                const MpxKAcc at_q = kt_ptr ? kt_ptr[lo] : MpxKAcc{0ll, 0ull};
                const MpxKAcc bt_q = kt_ptr ? kt_ptr[li] : MpxKAcc{0ll, 0ull};
                const double av = mpx_acc_to_f64(av_q);
                const double bv = mpx_acc_to_f64(bv_q);
                const double at = kt_ptr ? mpx_acc_to_f64(at_q) : 0.0;
                const double bt = kt_ptr ? mpx_acc_to_f64(bt_q) : 0.0;
                const double as_v = (csize_s <= 1) ? av : mpx_acc_to_f64(as_q);
                const double bs_v = (csize_s <= 1) ? bv : mpx_acc_to_f64(bs_q);
                const double diff_a = (csize_s <= 1)
                                          ? at
                                          : mpx_acc_to_f64(mpx_acc_sub(
                                                at_q, mpx_acc_sub(as_q, av_q)));
                const double diff_b = (csize_s <= 1)
                                          ? bt
                                          : mpx_acc_to_f64(mpx_acc_sub(
                                                bt_q, mpx_acc_sub(bs_q, bv_q)));
                const double half_al = __dmul_rn(0.5, alpha[l]);
                const double term =
                    __dadd_rn(__dmul_rn(av, diff_b), __dmul_rn(bv, diff_a));
                pen = __dadd_rn(pen, __dmul_rn(half_al, term));
                const double m_term = __dadd_rn(
                    __dmul_rn(av, __dadd_rn(bt, __dadd_rn(bs_v, bv))),
                    __dmul_rn(bv, __dadd_rn(at, __dadd_rn(as_v, av))));
                pmag = __dadd_rn(pmag, __dmul_rn(fabs(half_al), m_term));
            }
            mag_out = __dadd_rn(__dadd_rn(e_t, e_s), pmag);
            return __dsub_rn(__dsub_rn(e_t, e_s), pen);
        }
        const double* kvn_ptr = k_norm + v * L;
        const double* kvs_ptr = k_sub + v * L;
#pragma unroll 4
        for (int l = 0; l < n_alpha; ++l) {
            const int lo = 2 * l;
            const int li = lo + 1;
            const double av = kvn_ptr[lo];
            const double bv = kvn_ptr[li];
            if (!(av > 0.0) && !(bv > 0.0)) continue;
            const MpxKAcc av_q = kv_ptr[lo];
            const MpxKAcc bv_q = kv_ptr[li];
            const double av_sub = kvs_ptr[lo];
            const double bv_sub = kvs_ptr[li];
            const MpxKAcc as_q = ks_ptr[lo];
            const MpxKAcc bs_q = ks_ptr[li];
            const MpxKAcc at_q = kt_ptr ? kt_ptr[lo] : MpxKAcc{0ll, 0ull};
            const MpxKAcc bt_q = kt_ptr ? kt_ptr[li] : MpxKAcc{0ll, 0ull};
            const double at_sub =
                (t >= 0) ? fmax(K_f64[static_cast<i64>(t) * L + lo], 0.0) : 0.0;
            const double bt_sub =
                (t >= 0) ? fmax(K_f64[static_cast<i64>(t) * L + li], 0.0) : 0.0;
            const double as_sub =
                fmax(K_f64[static_cast<i64>(s) * L + lo], 0.0);
            const double bs_sub =
                fmax(K_f64[static_cast<i64>(s) * L + li], 0.0);
            const double at = __dadd_rn(mpx_acc_to_f64(at_q), at_sub);
            const double bt = __dadd_rn(mpx_acc_to_f64(bt_q), bt_sub);
            const double as_v =
                (csize_s <= 1) ? av : __dadd_rn(mpx_acc_to_f64(as_q), as_sub);
            const double bs_v =
                (csize_s <= 1) ? bv : __dadd_rn(mpx_acc_to_f64(bs_q), bs_sub);
            double diff_a;
            double diff_b;
            if (csize_s <= 1) {
                diff_a = at;
                diff_b = bt;
            } else {
                const MpxKAcc rem_as_q = mpx_acc_sub(as_q, av_q);
                const MpxKAcc rem_bs_q = mpx_acc_sub(bs_q, bv_q);
                const i64 slo = static_cast<i64>(s) * L + lo;
                const i64 sli = static_cast<i64>(s) * L + li;
                const double rem_as_sub =
                    (static_cast<int>(v) == K_top_v_p1[slo] - 1)
                        ? K_rest_f64[slo]
                        : __dadd_rn(
                              K_top_val[slo],
                              fmax(__dsub_rn(K_rest_f64[slo], av_sub), 0.0));
                const double rem_bs_sub =
                    (static_cast<int>(v) == K_top_v_p1[sli] - 1)
                        ? K_rest_f64[sli]
                        : __dadd_rn(
                              K_top_val[sli],
                              fmax(__dsub_rn(K_rest_f64[sli], bv_sub), 0.0));
                diff_a = __dadd_rn(mpx_acc_to_f64(mpx_acc_sub(at_q, rem_as_q)),
                                   __dsub_rn(at_sub, rem_as_sub));
                diff_b = __dadd_rn(mpx_acc_to_f64(mpx_acc_sub(bt_q, rem_bs_q)),
                                   __dsub_rn(bt_sub, rem_bs_sub));
            }
            const double half_al = __dmul_rn(0.5, alpha[l]);
            const double term =
                __dadd_rn(__dmul_rn(av, diff_b), __dmul_rn(bv, diff_a));
            pen = __dadd_rn(pen, __dmul_rn(half_al, term));
            const double m_term =
                __dadd_rn(__dmul_rn(av, __dadd_rn(bt, __dadd_rn(bs_v, bv))),
                          __dmul_rn(bv, __dadd_rn(at, __dadd_rn(as_v, av))));
            pmag = __dadd_rn(pmag, __dmul_rn(fabs(half_al), m_term));
        }
        mag_out = __dadd_rn(__dadd_rn(e_t, e_s), pmag);
        return __dsub_rn(__dsub_rn(e_t, e_s), pen);
    }
    if (K_f64 == nullptr) {
#pragma unroll 4
        for (int l = 0; l < L; ++l) {
            const MpxKAcc kv_q = kv_ptr[l];
            if (kv_q.hi == 0ll && kv_q.lo == 0ull) continue;
            const MpxKAcc ks_q = ks_ptr[l];
            const MpxKAcc kt_q = kt_ptr ? kt_ptr[l] : MpxKAcc{0ll, 0ull};
            const double kv = mpx_acc_to_f64(kv_q);
            const double kt = kt_ptr ? mpx_acc_to_f64(kt_q) : 0.0;
            const double ks = (csize_s <= 1) ? kv : mpx_acc_to_f64(ks_q);
            const double diff = (csize_s <= 1)
                                    ? kt
                                    : mpx_acc_to_f64(mpx_acc_sub(
                                          kt_q, mpx_acc_sub(ks_q, kv_q)));
            const double al = alpha[l];
            pen = __dadd_rn(pen, __dmul_rn(__dmul_rn(al, kv), diff));
            pmag = __dadd_rn(pmag, __dmul_rn(__dmul_rn(fabs(al), kv),
                                             __dadd_rn(kt, __dadd_rn(ks, kv))));
        }
        mag_out = __dadd_rn(__dadd_rn(e_t, e_s), pmag);
        return __dsub_rn(__dsub_rn(e_t, e_s), pen);
    }
    const double* kvn_ptr = k_norm + v * L;
    const double* kvs_ptr = k_sub + v * L;
#pragma unroll 4
    for (int l = 0; l < L; ++l) {
        const double kv = kvn_ptr[l];
        if (!(kv > 0.0)) continue;
        const MpxKAcc kv_q = kv_ptr[l];
        const double kv_sub = kvs_ptr[l];
        const MpxKAcc ks_q = ks_ptr[l];
        const MpxKAcc kt_q = kt_ptr ? kt_ptr[l] : MpxKAcc{0ll, 0ull};
        const double kt_sub =
            (t >= 0) ? fmax(K_f64[static_cast<i64>(t) * L + l], 0.0) : 0.0;
        const double ks_sub = fmax(K_f64[static_cast<i64>(s) * L + l], 0.0);
        const double kt = __dadd_rn(mpx_acc_to_f64(kt_q), kt_sub);
        const double ks =
            (csize_s <= 1) ? kv : __dadd_rn(mpx_acc_to_f64(ks_q), ks_sub);
        double diff;
        if (csize_s <= 1) {
            diff = kt;
        } else {
            const MpxKAcc rem_s_q = mpx_acc_sub(ks_q, kv_q);
            const i64 sl = static_cast<i64>(s) * L + l;
            const int top_v = K_top_v_p1[sl] - 1;
            const double rem_s_sub =
                (static_cast<int>(v) == top_v)
                    ? K_rest_f64[sl]
                    : __dadd_rn(K_top_val[sl],
                                fmax(__dsub_rn(K_rest_f64[sl], kv_sub), 0.0));
            const double diff_q = mpx_acc_to_f64(mpx_acc_sub(kt_q, rem_s_q));
            const double diff_sub = __dsub_rn(kt_sub, rem_s_sub);
            diff = __dadd_rn(diff_q, diff_sub);
        }
        const double al = alpha[l];
        pen = __dadd_rn(pen, __dmul_rn(__dmul_rn(al, kv), diff));
        pmag = __dadd_rn(pmag, __dmul_rn(__dmul_rn(fabs(al), kv),
                                         __dadd_rn(kt, __dadd_rn(ks, kv))));
    }
    mag_out = __dadd_rn(__dadd_rn(e_t, e_s), pmag);
    return __dsub_rn(__dsub_rn(e_t, e_s), pen);
}

__global__ void mpx_move_bucket_kernel(const i64* __restrict__ indptr,
                                       std::uint8_t* __restrict__ active, i64 n,
                                       u64 sweep_ctx, int sr, int S,
                                       int* __restrict__ normal_list,
                                       int* __restrict__ wide_list,
                                       int* __restrict__ hub_list,
                                       int* __restrict__ counts) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        if (!active[v]) continue;
        if (mpx_subround(sweep_ctx, static_cast<int>(v), S) != sr) continue;
        active[v] = 0;
        const i64 deg = indptr[v + 1] - indptr[v];
        if (deg <= kMpxWarpMaxDeg) {
            const int p = atomicAdd(&counts[0], 1);
            normal_list[p] = static_cast<int>(v);
        } else if (deg <= kMpxWideMaxDeg) {
            const int p = atomicAdd(&counts[1], 1);
            wide_list[p] = static_cast<int>(v);
        } else {
            const int p = atomicAdd(&counts[2], 1);
            hub_list[p] = static_cast<int>(v);
        }
    }
}

inline std::size_t mpx_align16(std::size_t bytes) {
    return (bytes + 15u) & ~std::size_t{15u};
}

__global__ void mpx_clear_prop_list_kernel(const int* __restrict__ list,
                                           int n_list, int* __restrict__ prop) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_list; i += stride) {
        prop[list[i]] = -1;
    }
}

__device__ __forceinline__ void mpx_batch_comm_penalty(
    i64 v, int c, int L, double scale, const MpxKAcc* __restrict__ k_acc,
    const double* __restrict__ k_norm, const double* __restrict__ k_sub,
    const MpxKAcc* __restrict__ batch_k, const int* __restrict__ batch_top_v_p1,
    const double* __restrict__ batch_top_val,
    const double* __restrict__ batch_rest_f64, const double* __restrict__ alpha,
    double& extra_pen, double& extra_mag, bool directed = false) {
    const MpxKAcc* kv_ptr = k_acc + v * L;
    const double* kvn_ptr = k_norm + v * L;
    const double* kvs_ptr = k_sub ? (k_sub + v * L) : nullptr;
    const MpxKAcc* bk_ptr = batch_k + static_cast<i64>(c) * L;
    const i64 c_off = static_cast<i64>(c) * L;
    const int* btv_ptr = batch_top_v_p1 ? (batch_top_v_p1 + c_off) : nullptr;
    const double* btvv_ptr = batch_top_val ? (batch_top_val + c_off) : nullptr;
    const double* brf_ptr = batch_rest_f64 ? (batch_rest_f64 + c_off) : nullptr;
    double pen = 0.0;
    double mag = 0.0;
    if (directed) {
        const int n_alpha = L >> 1;
#pragma unroll 4
        for (int l = 0; l < n_alpha; ++l) {
            const int lo = 2 * l;
            const int li = lo + 1;
            const double av = kvn_ptr[lo];
            const double bv = kvn_ptr[li];
            if (!(av > 0.0) && !(bv > 0.0)) continue;
            const MpxKAcc other_aq = mpx_acc_sub(bk_ptr[lo], kv_ptr[lo]);
            const MpxKAcc other_bq = mpx_acc_sub(bk_ptr[li], kv_ptr[li]);
            const double av_sub = kvs_ptr ? kvs_ptr[lo] : 0.0;
            const double bv_sub = kvs_ptr ? kvs_ptr[li] : 0.0;
            double other_asub = 0.0;
            double other_bsub = 0.0;
            if (btv_ptr != nullptr) {
                other_asub =
                    (static_cast<int>(v) == btv_ptr[lo] - 1)
                        ? brf_ptr[lo]
                        : __dadd_rn(btvv_ptr[lo],
                                    fmax(__dsub_rn(brf_ptr[lo], av_sub), 0.0));
                other_bsub =
                    (static_cast<int>(v) == btv_ptr[li] - 1)
                        ? brf_ptr[li]
                        : __dadd_rn(btvv_ptr[li],
                                    fmax(__dsub_rn(brf_ptr[li], bv_sub), 0.0));
            }
            const double other_a =
                __dadd_rn(mpx_acc_to_f64(other_aq), other_asub);
            const double other_b =
                __dadd_rn(mpx_acc_to_f64(other_bq), other_bsub);
            if (!(other_a > 0.0) && !(other_b > 0.0)) continue;
            const double half_al = __dmul_rn(0.5, alpha[l]);
            const double term = __dmul_rn(
                half_al,
                __dadd_rn(__dmul_rn(av, other_b), __dmul_rn(bv, other_a)));
            pen = __dadd_rn(pen, term);
            mag = __dadd_rn(mag, fabs(term));
        }
        extra_pen = __dadd_rn(extra_pen, __dmul_rn(scale, pen));
        extra_mag = __dadd_rn(extra_mag, __dmul_rn(scale, mag));
        return;
    }
#pragma unroll 4
    for (int l = 0; l < L; ++l) {
        const double kv = kvn_ptr[l];
        if (!(kv > 0.0)) continue;
        const MpxKAcc kv_q = kv_ptr[l];
        const MpxKAcc other_q = mpx_acc_sub(bk_ptr[l], kv_q);
        const double kv_sub = kvs_ptr ? kvs_ptr[l] : 0.0;
        double other_sub = 0.0;
        if (btv_ptr != nullptr) {
            const int top_v = btv_ptr[l] - 1;
            if (static_cast<int>(v) == top_v) {
                other_sub = brf_ptr[l];
            } else {
                other_sub = __dadd_rn(btvv_ptr[l],
                                      fmax(__dsub_rn(brf_ptr[l], kv_sub), 0.0));
            }
        }
        const double other = __dadd_rn(mpx_acc_to_f64(other_q), other_sub);
        if (!(other > 0.0)) continue;
        const double al = alpha[l];
        const double term = __dmul_rn(__dmul_rn(al, kv), other);
        pen = __dadd_rn(pen, term);
        mag = __dadd_rn(mag, fabs(term));
    }
    extra_pen = __dadd_rn(extra_pen, __dmul_rn(scale, pen));
    extra_mag = __dadd_rn(extra_mag, __dmul_rn(scale, mag));
}

__device__ __forceinline__ bool mpx_batch_receiver_pass_scale(
    i64 v, int t, int L, double gain, double mag, double scale,
    const MpxKAcc* __restrict__ k_acc, const double* __restrict__ k_norm,
    const double* __restrict__ k_sub, const MpxKAcc* __restrict__ incoming_k,
    const int* __restrict__ incoming_top_v_p1,
    const double* __restrict__ incoming_top_val,
    const double* __restrict__ incoming_rest_f64,
    const double* __restrict__ alpha, bool directed = false) {
    double extra_pen = 0.0;
    double extra_mag = 0.0;
    mpx_batch_comm_penalty(v, t, L, scale, k_acc, k_norm, k_sub, incoming_k,
                           incoming_top_v_p1, incoming_top_val,
                           incoming_rest_f64, alpha, extra_pen, extra_mag,
                           directed);
    const double adj_d = __dsub_rn(gain, extra_pen);
    const double adj_mag = __dadd_rn(mag, extra_mag);
    return adj_d > mpx_gain_rtol(L) * adj_mag;
}

// Conservative exact-monotonic batch receiver check for non-winner donor v ->
// t. Pairwise receiver cross-penalty is 0.5 * sum_v alpha * k_v * (I'_t - k_v):
//   - If v passes with scale 1.0: safe even if winner failed scale 0.5.
//   - If v passes with scale 0.5 AND winner also passes with scale 0.5:
//     every accepted donor satisfies scale 0.5, so joint delta-Q > 0.
__device__ __forceinline__ bool mpx_batch_receiver_pass(
    i64 v, int win, int t, int L, const double* __restrict__ prop_gain,
    const double* __restrict__ prop_mag, const MpxKAcc* __restrict__ k_acc,
    const double* __restrict__ k_norm, const double* __restrict__ k_sub,
    const MpxKAcc* __restrict__ incoming_k,
    const int* __restrict__ incoming_top_v_p1,
    const double* __restrict__ incoming_top_val,
    const double* __restrict__ incoming_rest_f64,
    const double* __restrict__ alpha, bool directed = false) {
    const double g = prop_gain[v];
    const double m = prop_mag[v];
    if (mpx_batch_receiver_pass_scale(v, t, L, g, m, 1.0, k_acc, k_norm, k_sub,
                                      incoming_k, incoming_top_v_p1,
                                      incoming_top_val, incoming_rest_f64,
                                      alpha, directed)) {
        return true;
    }
    if (!mpx_batch_receiver_pass_scale(v, t, L, g, m, 0.5, k_acc, k_norm, k_sub,
                                       incoming_k, incoming_top_v_p1,
                                       incoming_top_val, incoming_rest_f64,
                                       alpha, directed)) {
        return false;
    }
    return win >= 0 &&
           mpx_batch_receiver_pass_scale(
               win, t, L, prop_gain[win], prop_mag[win], 0.5, k_acc, k_norm,
               k_sub, incoming_k, incoming_top_v_p1, incoming_top_val,
               incoming_rest_f64, alpha, directed);
}

__device__ __forceinline__ bool mpx_batch_move_pass_scales(
    i64 v, int s, int t, double s_scale, double t_scale, int L,
    const double* __restrict__ prop_gain, const double* __restrict__ prop_mag,
    const MpxKAcc* __restrict__ k_acc, const double* __restrict__ k_norm,
    const double* __restrict__ k_sub, const MpxKAcc* __restrict__ batch_k,
    const int* __restrict__ batch_top_v_p1,
    const double* __restrict__ batch_top_val,
    const double* __restrict__ batch_rest_f64, const double* __restrict__ alpha,
    bool directed = false) {
    double extra_pen = 0.0;
    double extra_mag = 0.0;
    if (s_scale > 0.0) {
        mpx_batch_comm_penalty(v, s, L, s_scale, k_acc, k_norm, k_sub, batch_k,
                               batch_top_v_p1, batch_top_val, batch_rest_f64,
                               alpha, extra_pen, extra_mag, directed);
    }
    if (t_scale > 0.0) {
        mpx_batch_comm_penalty(v, t, L, t_scale, k_acc, k_norm, k_sub, batch_k,
                               batch_top_v_p1, batch_top_val, batch_rest_f64,
                               alpha, extra_pen, extra_mag, directed);
    }
    const double adj_d = __dsub_rn(prop_gain[v], extra_pen);
    const double adj_mag = __dadd_rn(prop_mag[v], extra_mag);
    return adj_d > mpx_gain_rtol(L) * adj_mag;
}

__device__ __forceinline__ bool mpx_batch_winner_half_ok(
    int w, int L, const int* __restrict__ P, const int* __restrict__ prop,
    const int* __restrict__ csize, const int* __restrict__ elig_cnt,
    const u64* __restrict__ comm_winner, const double* __restrict__ prop_gain,
    const double* __restrict__ prop_mag, const MpxKAcc* __restrict__ k_acc,
    const double* __restrict__ k_norm, const double* __restrict__ k_sub,
    const MpxKAcc* __restrict__ batch_k, const int* __restrict__ batch_top_v_p1,
    const double* __restrict__ batch_top_val,
    const double* __restrict__ batch_rest_f64, const double* __restrict__ alpha,
    bool directed = false) {
    if (w < 0) return false;
    const int ws = P[w];
    const int wt = prop[w];
    const bool w_src_m = (elig_cnt[ws] > 1);
    const bool w_dst_m = (csize[wt] > 0) && (elig_cnt[wt] > 1);
    const double w_s_scale =
        w_src_m ? ((mpx_winner_vertex(comm_winner[ws]) == w) ? 0.5 : 1.0) : 0.0;
    const double w_t_scale =
        w_dst_m ? ((mpx_winner_vertex(comm_winner[wt]) == w) ? 0.5 : 1.0) : 0.0;
    return mpx_batch_move_pass_scales(w, ws, wt, w_s_scale, w_t_scale, L,
                                      prop_gain, prop_mag, k_acc, k_norm, k_sub,
                                      batch_k, batch_top_v_p1, batch_top_val,
                                      batch_rest_f64, alpha, directed);
}

template <int kSlots, int kWarps>
__global__ void __launch_bounds__(kWarps* kWarp) mpx_move_decide_warp_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    const double* __restrict__ data, const MpxKAcc* __restrict__ k_acc,
    const double* __restrict__ k_norm, const double* __restrict__ k_sub,
    const double* __restrict__ alpha, const int* __restrict__ P,
    const MpxKAcc* __restrict__ K, const double* __restrict__ K_f64,
    const int* __restrict__ K_top_v_p1, const double* __restrict__ K_top_val,
    const double* __restrict__ K_rest_f64, const int* __restrict__ csize, i64 n,
    int L, double gain_rtol, const int* __restrict__ vlist, int n_list,
    int* __restrict__ prop, double* __restrict__ prop_gain,
    double* __restrict__ prop_mag, int* __restrict__ leaving_cnt,
    int* __restrict__ incoming_cnt, int* __restrict__ touched,
    bool directed = false) {
    __shared__ int s_keys[kWarps][kSlots];
    __shared__ double s_vals[kWarps][kSlots];
    __shared__ double s_w[kWarps][kWarp];

    const int lane = threadIdx.x & (kWarp - 1);
    const int wib = threadIdx.x / kWarp;
    const i64 warp0 = static_cast<i64>(blockIdx.x) * kWarps + wib;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarps;
    constexpr u32 kMask = static_cast<u32>(kSlots - 1);
    int* keys = s_keys[wib];
    double* vals = s_vals[wib];

    for (i64 idx = warp0; idx < n_list; idx += nwarps) {
        const i64 v = vlist[idx];
        const int s = P[v];
        const int cs = csize[s];
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];

        for (int i = lane; i < kSlots; i += kWarp) keys[i] = -1;
        __syncwarp();

        for (i64 j0 = b; j0 < e; j0 += kWarp) {
            const i64 j = j0 + lane;
            int c = -1;
            double w = 0.0;
            if (j < e) {
                const int u = __ldcs(&indices[j]);
                if (u != v) {
                    const double wj = __ldcs(&data[j]);
                    if (wj > 0.0) {
                        c = P[u];
                        w = wj;
                    }
                }
            }
            s_w[wib][lane] = w;
            const unsigned m = __match_any_sync(kFullMask, c);
            __syncwarp();
            if (c >= 0 && lane == __ffs(m) - 1) {
                double sum = 0.0;
                for (unsigned mm = m; mm; mm &= mm - 1)
                    sum = __dadd_rn(sum, s_w[wib][__ffs(mm) - 1]);
                mpx_warp_table_add_f64(keys, vals, kMask, c, sum);
            }
            __syncwarp();
        }

        const double e_s = mpx_warp_table_get_f64(keys, vals, kMask, s);
        double best_d = 0.0;
        double best_mag = 0.0;
        int best_t = -1;

        for (int slot = lane; slot < kSlots; slot += kWarp) {
            const int t = keys[slot];
            if (t >= 0 && t != s) {
                double mag = 0.0;
                const double d =
                    mpx_move_delta(vals[slot], e_s, v, s, t, cs, L, k_acc,
                                   k_norm, k_sub, K, K_f64, K_top_v_p1,
                                   K_top_val, K_rest_f64, alpha, mag, directed);
                if (d > gain_rtol * mag &&
                    (best_t < 0 || mpx_gain_better(d, t, best_d, best_t))) {
                    best_d = d;
                    best_mag = mag;
                    best_t = t;
                }
            }
        }

#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            const double od = __shfl_xor_sync(kFullMask, best_d, o);
            const double om = __shfl_xor_sync(kFullMask, best_mag, o);
            const int ot = __shfl_xor_sync(kFullMask, best_t, o);
            if (ot >= 0 &&
                (best_t < 0 || mpx_gain_better(od, ot, best_d, best_t))) {
                best_d = od;
                best_mag = om;
                best_t = ot;
            }
        }

        if (lane == 0) {
            if (cs > 1) {
                double mag = 0.0;
                const double d_emp = mpx_move_delta(
                    0.0, e_s, v, s, -1, cs, L, k_acc, k_norm, k_sub, K, K_f64,
                    K_top_v_p1, K_top_val, K_rest_f64, alpha, mag, directed);
                if (d_emp > gain_rtol * mag && (best_t < 0 || d_emp > best_d)) {
                    int t_emp = -1;
                    if (csize[v] == 0)
                        t_emp = static_cast<int>(v);
                    else if (csize[n + v] == 0)
                        t_emp = static_cast<int>(n + v);
                    if (t_emp >= 0) {
                        best_d = d_emp;
                        best_mag = mag;
                        best_t = t_emp;
                    }
                }
            }
            prop[v] = best_t;
            if (best_t >= 0) {
                prop_gain[v] = best_d;
                prop_mag[v] = best_mag;
                if (atomicAdd(&leaving_cnt[s], 1) == 0)
                    atomicExch(&touched[s], 1);
                if (csize[best_t] > 0) {
                    if (atomicAdd(&incoming_cnt[best_t], 1) == 0)
                        atomicExch(&touched[best_t], 1);
                }
            }
        }
    }
}

// Hub-tier helpers (chunked batched CUB RadixSort for deg > 256)
__global__ void mpx_hub_emit_edges_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    const double* __restrict__ data, const int* __restrict__ P,
    const int* __restrict__ chunk_hubs, int n_chunk,
    const i64* __restrict__ hub_off, u64* __restrict__ keys,
    double* __restrict__ vals) {
    for (int lh = blockIdx.x; lh < n_chunk; lh += gridDim.x) {
        const i64 v = chunk_hubs[lh];
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];
        const i64 dst0 = hub_off[lh];
        const i64 len = e - b;
        for (i64 i = threadIdx.x; i < len; i += blockDim.x) {
            const int u = __ldcs(&indices[b + i]);
            const double w = (u != v) ? __ldcs(&data[b + i]) : 0.0;
            if (w > 0.0) {
                keys[dst0 + i] =
                    (static_cast<u64>(static_cast<u32>(lh)) << 32) |
                    static_cast<u64>(static_cast<u32>(P[u]));
                vals[dst0 + i] = w;
            } else {
                keys[dst0 + i] = ~0ull;
                vals[dst0 + i] = 0.0;
            }
        }
    }
}

__global__ void mpx_hub_reduce_normal_kernel(
    const u64* __restrict__ keys, const double* __restrict__ vals,
    const i64* __restrict__ starts, i64 n_uniq, i64 valid_end,
    int* __restrict__ out_lh, int* __restrict__ out_c,
    double* __restrict__ out_w, int* __restrict__ heavy_runs,
    int* __restrict__ n_heavy) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 g = warp0; g < n_uniq; g += nwarps) {
        const i64 b = starts[g];
        const i64 e = (g + 1 < n_uniq) ? starts[g + 1] : valid_end;
        if (e - b > kMpxHeavyRunLen) {
            if (lane == 0) {
                const int p = atomicAdd(n_heavy, 1);
                heavy_runs[p] = static_cast<int>(g);
            }
            continue;
        }
        double acc = 0.0;
        for (i64 i = b + lane; i < e; i += kWarp) acc = __dadd_rn(acc, vals[i]);
        acc = warp_sum_rn(acc);
        if (lane == 0) {
            const u64 k = keys[b];
            out_lh[g] = static_cast<int>(k >> 32);
            out_c[g] = static_cast<int>(k & 0xffffffffull);
            out_w[g] = acc;
        }
    }
}

__global__ void __launch_bounds__(kTreeThreads) mpx_hub_reduce_heavy_kernel(
    const u64* __restrict__ keys, const double* __restrict__ vals,
    const i64* __restrict__ starts, i64 n_uniq, i64 valid_end,
    const int* __restrict__ heavy_runs, int n_heavy, int* __restrict__ out_lh,
    int* __restrict__ out_c, double* __restrict__ out_w) {
    __shared__ double smem[kTreeThreads];
    const int tid = threadIdx.x;
    for (int hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
        const i64 g = heavy_runs[hi];
        const i64 b = starts[g];
        const i64 e = (g + 1 < n_uniq) ? starts[g + 1] : valid_end;
        double acc = 0.0;
        for (i64 i = b + tid; i < e; i += kTreeThreads)
            acc = __dadd_rn(acc, vals[i]);
        const double sum = tree1024_finish(acc, smem);
        if (tid == 0) {
            const u64 k = keys[b];
            out_lh[g] = static_cast<int>(k >> 32);
            out_c[g] = static_cast<int>(k & 0xffffffffull);
            out_w[g] = sum;
        }
        __syncthreads();
    }
}

__global__ void mpx_find_lh_bounds_kernel(const int* __restrict__ out_lh,
                                          i64 n_uniq, i64* __restrict__ hstart,
                                          i64* __restrict__ hend) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_uniq; i += stride) {
        const int lh = out_lh[i];
        if (i == 0 || out_lh[i - 1] != lh) hstart[lh] = i;
        if (i + 1 == n_uniq || out_lh[i + 1] != lh) hend[lh] = i + 1;
    }
}

__global__ void mpx_move_decide_hub_block_kernel(
    const int* __restrict__ chunk_hubs, int n_chunk,
    const i64* __restrict__ hstart, const i64* __restrict__ hend,
    const int* __restrict__ u_c, const double* __restrict__ u_w,
    const MpxKAcc* __restrict__ k_acc, const double* __restrict__ k_norm,
    const double* __restrict__ k_sub, const double* __restrict__ alpha,
    const int* __restrict__ P, const MpxKAcc* __restrict__ K,
    const double* __restrict__ K_f64, const int* __restrict__ K_top_v_p1,
    const double* __restrict__ K_top_val, const double* __restrict__ K_rest_f64,
    const int* __restrict__ csize, i64 n, int L, int* __restrict__ prop,
    double* __restrict__ prop_gain, double* __restrict__ prop_mag,
    int* __restrict__ leaving_cnt, int* __restrict__ incoming_cnt,
    int* __restrict__ touched, bool directed = false) {
    __shared__ double s_d[kBlock];
    __shared__ double s_mag[kBlock];
    __shared__ int s_t[kBlock];
    __shared__ double s_es;
    const int tid = threadIdx.x;

    for (int lh = blockIdx.x; lh < n_chunk; lh += gridDim.x) {
        const i64 v = chunk_hubs[lh];
        const int s = P[v];
        const int cs = csize[s];
        const i64 b = hstart[lh];
        const i64 e = hend[lh];

        if (tid == 0) {
            double es = 0.0;
            i64 lo = b, hi = e;
            while (lo < hi) {
                const i64 mid = lo + ((hi - lo) >> 1);
                const int cm = u_c[mid];
                if (cm == s) {
                    es = u_w[mid];
                    break;
                }
                if (cm < s)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            s_es = es;
        }
        __syncthreads();
        const double e_s = s_es;

        double best_d = 0.0;
        double best_mag = 0.0;
        int best_t = -1;
        for (i64 i = b + tid; i < e; i += kBlock) {
            const int t = u_c[i];
            if (t == s) continue;
            double mag = 0.0;
            const double d = mpx_move_delta(
                u_w[i], e_s, v, s, t, cs, L, k_acc, k_norm, k_sub, K, K_f64,
                K_top_v_p1, K_top_val, K_rest_f64, alpha, mag, directed);
            if (d > mpx_gain_rtol(L) * mag &&
                (best_t < 0 || mpx_gain_better(d, t, best_d, best_t))) {
                best_d = d;
                best_mag = mag;
                best_t = t;
            }
        }
        s_d[tid] = best_d;
        s_mag[tid] = best_mag;
        s_t[tid] = best_t;
        __syncthreads();

#pragma unroll 1
        for (int w = kBlock / 2; w >= 1; w >>= 1) {
            if (tid < w) {
                const int ot = s_t[tid + w];
                const double od = s_d[tid + w];
                if (ot >= 0 && (s_t[tid] < 0 ||
                                mpx_gain_better(od, ot, s_d[tid], s_t[tid]))) {
                    s_d[tid] = od;
                    s_mag[tid] = s_mag[tid + w];
                    s_t[tid] = ot;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            best_d = s_d[0];
            best_mag = s_mag[0];
            best_t = s_t[0];
            if (cs > 1) {
                double mag = 0.0;
                const double d_emp = mpx_move_delta(
                    0.0, e_s, v, s, -1, cs, L, k_acc, k_norm, k_sub, K, K_f64,
                    K_top_v_p1, K_top_val, K_rest_f64, alpha, mag, directed);
                if (d_emp > mpx_gain_rtol(L) * mag &&
                    (best_t < 0 || d_emp > best_d)) {
                    int t_emp = -1;
                    if (csize[v] == 0)
                        t_emp = static_cast<int>(v);
                    else if (csize[n + v] == 0)
                        t_emp = static_cast<int>(n + v);
                    if (t_emp >= 0) {
                        best_d = d_emp;
                        best_mag = mag;
                        best_t = t_emp;
                    }
                }
            }
            prop[v] = best_t;
            if (best_t >= 0) {
                prop_gain[v] = best_d;
                prop_mag[v] = best_mag;
                if (atomicAdd(&leaving_cnt[s], 1) == 0)
                    atomicExch(&touched[s], 1);
                if (csize[best_t] > 0) {
                    if (atomicAdd(&incoming_cnt[best_t], 1) == 0)
                        atomicExch(&touched[best_t], 1);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void mpx_gather_degs_kernel(const i64* __restrict__ indptr,
                                       const int* __restrict__ list, int n_list,
                                       i64* __restrict__ degs) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_list; i += stride) {
        const i64 v = list[i];
        degs[i] = indptr[v + 1] - indptr[v];
    }
}

inline void mpx_move_decide_hubs(
    const i64* indptr, const int* indices, const double* data,
    const MpxKAcc* k_acc, const double* k_norm, const double* k_sub,
    const double* alpha, const int* P, const MpxKAcc* K, const double* K_f64,
    const int* K_top_v_p1, const double* K_top_val, const double* K_rest_f64,
    const int* csize, i64 n, int L, const int* hub_list, int n_hubs, int* prop,
    double* prop_gain, double* prop_mag, int* leaving_cnt, int* incoming_cnt,
    int* touched, MpxWorkspace& ws, cudaStream_t s, bool directed = false) {
    if (n_hubs <= 0) return;

    i64* d_degs = ws.i64_a.as<i64>(static_cast<std::size_t>(n_hubs));
    mpx_gather_degs_kernel<<<grid_items(n_hubs), kBlock, 0, s>>>(
        indptr, hub_list, n_hubs, d_degs);
    CUDA_CHECK_LAST_ERROR(mpx_gather_degs_kernel);

    std::vector<i64> h_degs(static_cast<std::size_t>(n_hubs));
    cuda_check(cudaMemcpyAsync(h_degs.data(), d_degs,
                               static_cast<std::size_t>(n_hubs) * sizeof(i64),
                               cudaMemcpyDeviceToHost, s),
               "mpx_move_decide_hubs: copy degs");
    cuda_check(cudaStreamSynchronize(s), "mpx_move_decide_hubs: sync degs");

    int hi = 0;
    while (hi < n_hubs) {
        int hj = hi;
        i64 chunk_edges = 0;
        while (hj < n_hubs) {
            const i64 d = h_degs[static_cast<std::size_t>(hj)];
            if (hj > hi && chunk_edges + d > kMpxHubChunkEdges) break;
            chunk_edges += d;
            ++hj;
        }
        const int n_ch = hj - hi;
        if (chunk_edges == 0) {
            mpx_clear_prop_list_kernel<<<grid_items(n_ch), kBlock, 0, s>>>(
                hub_list + hi, n_ch, prop);
            CUDA_CHECK_LAST_ERROR(mpx_clear_prop_list_kernel);
            hi = hj;
            continue;
        }
        std::vector<i64> h_off(static_cast<std::size_t>(n_ch) + 1, 0);
        for (int i = 0; i < n_ch; ++i)
            h_off[static_cast<std::size_t>(i) + 1] =
                h_off[static_cast<std::size_t>(i)] +
                h_degs[static_cast<std::size_t>(hi + i)];

        u64* ka = ws.u64_a.as<u64>(static_cast<std::size_t>(chunk_edges));
        u64* kb = ws.u64_b.as<u64>(static_cast<std::size_t>(chunk_edges));
        double* va = ws.f64_a.as<double>(static_cast<std::size_t>(chunk_edges));
        double* vb = ws.f64_b.as<double>(static_cast<std::size_t>(chunk_edges));
        i64* d_off =
            ws.i64_a.as<i64>(static_cast<std::size_t>(chunk_edges + 1));
        i64* d_st = ws.i64_b.as<i64>(static_cast<std::size_t>(chunk_edges + 1));
        int* d_flg =
            ws.i32_a.as<int>(static_cast<std::size_t>(chunk_edges + 1));
        int* d_ulh = ws.i32_b.as<int>(static_cast<std::size_t>(chunk_edges));
        int* d_uc = ws.i32_c.as<int>(static_cast<std::size_t>(chunk_edges));
        int* cnts = ws.counters.as<int>(8);

        std::size_t tb_sort = 0, tb_scan = 0;
        {
            cub::DoubleBuffer<u64> dk(ka, kb);
            cub::DoubleBuffer<double> dv(va, vb);
            cuda_check(cub::DeviceRadixSort::SortPairs(
                           nullptr, tb_sort, dk, dv,
                           cub_items(chunk_edges, "mpx hub sort"), 0, 64),
                       "mpx_move_decide_hubs: sort query");
            cuda_check(cub::DeviceScan::ExclusiveSum(
                           nullptr, tb_scan, d_flg, d_off,
                           cub_items(chunk_edges + 1, "mpx hub scan")),
                       "mpx_move_decide_hubs: scan query");
        }
        const std::size_t tb = std::max(tb_sort, tb_scan);
        void* cub_p = ws.cub_tmp.as<std::uint8_t>(std::max<std::size_t>(tb, 1));

        cuda_check(
            cudaMemcpyAsync(d_off, h_off.data(), h_off.size() * sizeof(i64),
                            cudaMemcpyHostToDevice, s),
            "mpx_move_decide_hubs: upload off");
        mpx_hub_emit_edges_kernel<<<grid_resident(n_ch, 1, 2), kBlock, 0, s>>>(
            indptr, indices, data, P, hub_list + hi, n_ch, d_off, ka, va);
        CUDA_CHECK_LAST_ERROR(mpx_hub_emit_edges_kernel);

        cub::DoubleBuffer<u64> dk(ka, kb);
        cub::DoubleBuffer<double> dv(va, vb);
        std::size_t tmp_b = tb;
        cuda_check(cub::DeviceRadixSort::SortPairs(
                       cub_p, tmp_b, dk, dv,
                       cub_items(chunk_edges, "mpx hub sort"), 0, 64, s),
                   "mpx_move_decide_hubs: sort");

        mpx_mark_unique_u64_kernel<<<grid_items(chunk_edges), kBlock, 0, s>>>(
            dk.Current(), chunk_edges, d_flg);
        CUDA_CHECK_LAST_ERROR(mpx_mark_unique_u64_kernel);

        tmp_b = tb;
        cuda_check(cub::DeviceScan::ExclusiveSum(
                       cub_p, tmp_b, d_flg, d_off,
                       cub_items(chunk_edges + 1, "mpx hub scan"), s),
                   "mpx_move_decide_hubs: scan");

        mpx_find_valid_end_kernel<<<1, 1, 0, s>>>(dk.Current(), chunk_edges,
                                                  d_st);
        CUDA_CHECK_LAST_ERROR(mpx_find_valid_end_kernel);

        i64 h_n_uniq = 0, h_valid_end = 0;
        cuda_check(cudaMemcpyAsync(&h_n_uniq, d_off + chunk_edges, sizeof(i64),
                                   cudaMemcpyDeviceToHost, s),
                   "mpx_move_decide_hubs: read n_uniq");
        cuda_check(cudaMemcpyAsync(&h_valid_end, d_st, sizeof(i64),
                                   cudaMemcpyDeviceToHost, s),
                   "mpx_move_decide_hubs: read valid_end");
        cuda_check(cudaStreamSynchronize(s),
                   "mpx_move_decide_hubs: sync unique");

        if (h_n_uniq > 0) {
            mpx_scatter_starts_kernel<<<grid_items(chunk_edges), kBlock, 0,
                                        s>>>(d_flg, d_off, chunk_edges, d_st);
            CUDA_CHECK_LAST_ERROR(mpx_scatter_starts_kernel);

            double* d_uw = (dv.Current() == va) ? vb : va;
            cuda_check(cudaMemsetAsync(cnts + 6, 0, sizeof(int), s),
                       "mpx_move_decide_hubs: clear n_heavy");
            mpx_hub_reduce_normal_kernel<<<grid_rows(h_n_uniq), kBlock, 0, s>>>(
                dk.Current(), dv.Current(), d_st, h_n_uniq, h_valid_end, d_ulh,
                d_uc, d_uw, d_flg, cnts + 6);
            CUDA_CHECK_LAST_ERROR(mpx_hub_reduce_normal_kernel);

            int h_nh = 0;
            cuda_check(cudaMemcpyAsync(&h_nh, cnts + 6, sizeof(int),
                                       cudaMemcpyDeviceToHost, s),
                       "mpx_move_decide_hubs: read n_heavy");
            cuda_check(cudaStreamSynchronize(s),
                       "mpx_move_decide_hubs: sync heavy");
            if (h_nh > 0) {
                const unsigned gh = grid_resident(h_nh, 1, 1);
                mpx_hub_reduce_heavy_kernel<<<gh, kTreeThreads, 0, s>>>(
                    dk.Current(), dv.Current(), d_st, h_n_uniq, h_valid_end,
                    d_flg, h_nh, d_ulh, d_uc, d_uw);
                CUDA_CHECK_LAST_ERROR(mpx_hub_reduce_heavy_kernel);
            }

            i64* hstart = d_off;
            i64* hend = d_st;
            cuda_check(
                cudaMemsetAsync(
                    hstart, 0, static_cast<std::size_t>(n_ch) * sizeof(i64), s),
                "mpx_move_decide_hubs: clear hstart");
            cuda_check(
                cudaMemsetAsync(
                    hend, 0, static_cast<std::size_t>(n_ch) * sizeof(i64), s),
                "mpx_move_decide_hubs: clear hend");
            mpx_find_lh_bounds_kernel<<<grid_items(h_n_uniq), kBlock, 0, s>>>(
                d_ulh, h_n_uniq, hstart, hend);
            CUDA_CHECK_LAST_ERROR(mpx_find_lh_bounds_kernel);

            mpx_move_decide_hub_block_kernel<<<grid_resident(n_ch, 1, 2),
                                               kBlock, 0, s>>>(
                hub_list + hi, n_ch, hstart, hend, d_uc, d_uw, k_acc, k_norm,
                k_sub, alpha, P, K, K_f64, K_top_v_p1, K_top_val, K_rest_f64,
                csize, n, L, prop, prop_gain, prop_mag, leaving_cnt,
                incoming_cnt, touched, directed);
            CUDA_CHECK_LAST_ERROR(mpx_move_decide_hub_block_kernel);
        } else {
            mpx_clear_prop_list_kernel<<<grid_items(n_ch), kBlock, 0, s>>>(
                hub_list + hi, n_ch, prop);
            CUDA_CHECK_LAST_ERROR(mpx_clear_prop_list_kernel);
        }
        hi = hj;
    }
}

__device__ __forceinline__ int mpx_tri_list_get(
    i64 i, const int* __restrict__ l0, int n0, const int* __restrict__ l1,
    int n1, const int* __restrict__ l2) {
    if (i < n0) return l0[i];
    if (i < n0 + n1) return l1[i - n0];
    return l2[i - n0 - n1];
}

__global__ void mpx_move_filter_kernel(
    const int* __restrict__ l0, int n0, const int* __restrict__ l1, int n1,
    const int* __restrict__ l2, int n2, int* __restrict__ prop,
    const double* __restrict__ prop_gain, const int* __restrict__ leaving_cnt,
    const int* __restrict__ incoming_cnt, u64 round_ctx,
    const int* __restrict__ P, const int* __restrict__ csize,
    const MpxKAcc* __restrict__ k_acc, int L, std::uint8_t* __restrict__ active,
    int* __restrict__ elig_cnt, u64* __restrict__ comm_winner,
    MpxKAcc* __restrict__ batch_k, int* __restrict__ n_deferred) {
    const i64 total = static_cast<i64>(n0) + n1 + n2;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const int v = mpx_tri_list_get(i, l0, n0, l1, n1, l2);
        const int t = prop[v];
        if (t < 0) continue;
        const int s = P[v];
        if (t == s) {
            prop[v] = -(t + 2);
            continue;
        }
        const bool is_fresh = (csize[t] == 0);
        const bool s_conflict = (incoming_cnt[s] > 0);
        const bool t_conflict = (!is_fresh) && (leaving_cnt[t] > 0);
        if ((s_conflict && mpx_comm_role(round_ctx, s) == 1) ||
            (t_conflict && mpx_comm_role(round_ctx, t) == 0)) {
            prop[v] = -(t + 2);
            active[v] = 1;
            atomicAdd(n_deferred, 1);
            continue;
        }
        // Eligible source and non-fresh receiver sets are disjoint after role
        // filtering, so both sides share elig_cnt / comm_winner / batch_k.
        const bool track_s = (leaving_cnt[s] > 1);
        const bool track_t = (!is_fresh) && (incoming_cnt[t] > 1);
        if (track_s || track_t) {
            const u64 packed = mpx_pack_winner(prop_gain[v], v);
            const MpxKAcc* kv_ptr = k_acc + static_cast<i64>(v) * L;
            if (track_s) {
                atomicAdd(&elig_cnt[s], 1);
                atomicMax(&comm_winner[s], packed);
                MpxKAcc* bk_ptr = batch_k + static_cast<i64>(s) * L;
#pragma unroll 4
                for (int l = 0; l < L; ++l) {
                    mpx_acc_atomic_add_nonneg(&bk_ptr[l], kv_ptr[l]);
                }
            }
            if (track_t) {
                atomicAdd(&elig_cnt[t], 1);
                atomicMax(&comm_winner[t], packed);
                MpxKAcc* bk_ptr = batch_k + static_cast<i64>(t) * L;
#pragma unroll 4
                for (int l = 0; l < L; ++l) {
                    mpx_acc_atomic_add_nonneg(&bk_ptr[l], kv_ptr[l]);
                }
            }
        }
    }
}

// Deterministic sorted segmented reduction for sub-floor top-1 + rest
// batch/incoming strength terms (only launched when has_subfloor == true;
// zero overhead on normal graphs).
__global__ void mpx_emit_batch_f64_pairs_kernel(
    const int* __restrict__ l0, int n0, const int* __restrict__ l1, int n1,
    const int* __restrict__ l2, int n2, const int* __restrict__ prop,
    const int* __restrict__ P, const int* __restrict__ csize,
    const int* __restrict__ comm_cnt, bool is_move, u64* __restrict__ keys,
    int* __restrict__ n_pairs) {
    const i64 total = static_cast<i64>(n0) + n1 + n2;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const int v = mpx_tri_list_get(i, l0, n0, l1, n1, l2);
        const int t = prop[v];
        if (t < 0) continue;
        if (is_move) {
            const int s = P[v];
            if (comm_cnt[s] > 1) {
                const int p = atomicAdd(n_pairs, 1);
                keys[p] = (static_cast<u64>(static_cast<u32>(s)) << 32) |
                          static_cast<u64>(static_cast<u32>(v));
            }
            if (csize[t] > 0 && comm_cnt[t] > 1) {
                const int p = atomicAdd(n_pairs, 1);
                keys[p] = (static_cast<u64>(static_cast<u32>(t)) << 32) |
                          static_cast<u64>(static_cast<u32>(v));
            }
        } else {
            if (comm_cnt[t] > 1) {
                const int p = atomicAdd(n_pairs, 1);
                keys[p] = (static_cast<u64>(static_cast<u32>(t)) << 32) |
                          static_cast<u64>(static_cast<u32>(v));
            }
        }
    }
}

__global__ void mpx_sum_batch_f64_normal_kernel(
    const u64* __restrict__ keys, const i64* __restrict__ starts, i64 n_runs,
    i64 total, const double* __restrict__ k_sub, int L,
    int* __restrict__ out_top_v_p1, double* __restrict__ out_top_val,
    double* __restrict__ out_rest_f64, int* __restrict__ heavy_runs,
    int* __restrict__ n_heavy) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 r = warp0; r < n_runs; r += nwarps) {
        const i64 b = starts[r];
        const i64 e = (r + 1 < n_runs) ? starts[r + 1] : total;
        if (e - b > kMpxHeavyRunLen) {
            if (lane == 0) {
                const int pos = atomicAdd(n_heavy, 1);
                heavy_runs[pos] = static_cast<int>(r);
            }
            continue;
        }
        const i64 c = static_cast<i64>(keys[b] >> 32);
        for (int l = 0; l < L; ++l) {
            double best_v = 0.0;
            int best_id = -1;
            for (i64 i = b + lane; i < e; i += kWarp) {
                const int v = static_cast<int>(keys[i] & 0xffffffffull);
                const double kv = k_sub[static_cast<i64>(v) * L + l];
                if (kv > 0.0 && (best_id < 0 || kv > best_v ||
                                 (kv == best_v && v < best_id))) {
                    best_v = kv;
                    best_id = v;
                }
            }
            warp_argmax_f64_min_id(best_v, best_id);
            double rest = 0.0;
            if (best_id >= 0) {
                for (i64 i = b + lane; i < e; i += kWarp) {
                    const int v = static_cast<int>(keys[i] & 0xffffffffull);
                    if (v != best_id) {
                        rest =
                            __dadd_rn(rest, k_sub[static_cast<i64>(v) * L + l]);
                    }
                }
                rest = warp_sum_rn(rest);
            }
            if (lane == 0) {
                const i64 slot = c * L + l;
                out_top_v_p1[slot] = best_id + 1;
                out_top_val[slot] = best_v;
                out_rest_f64[slot] = rest;
            }
        }
    }
}

__global__ void __launch_bounds__(kTreeThreads) mpx_sum_batch_f64_heavy_kernel(
    const u64* __restrict__ keys, const i64* __restrict__ starts, i64 n_runs,
    i64 total, const double* __restrict__ k_sub,
    const int* __restrict__ heavy_runs, int n_heavy, int L,
    int* __restrict__ out_top_v_p1, double* __restrict__ out_top_val,
    double* __restrict__ out_rest_f64) {
    __shared__ double smem_v[kTreeThreads];
    __shared__ int smem_id[kTreeThreads];
    const int tid = threadIdx.x;
    for (int hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
        const i64 r = heavy_runs[hi];
        const i64 b = starts[r];
        const i64 e = (r + 1 < n_runs) ? starts[r + 1] : total;
        const i64 c = static_cast<i64>(keys[b] >> 32);
        for (int l = 0; l < L; ++l) {
            double loc_v = 0.0;
            int loc_id = -1;
            for (i64 i = b + tid; i < e; i += kTreeThreads) {
                const int v = static_cast<int>(keys[i] & 0xffffffffull);
                const double kv = k_sub[static_cast<i64>(v) * L + l];
                if (kv > 0.0 &&
                    (loc_id < 0 || kv > loc_v || (kv == loc_v && v < loc_id))) {
                    loc_v = kv;
                    loc_id = v;
                }
            }
            double best_v = 0.0;
            int best_id = -1;
            tree1024_finish_argmax_f64_min_id(loc_v, loc_id, smem_v, smem_id,
                                              best_v, best_id);
            double rest = 0.0;
            if (best_id >= 0) {
                double acc = 0.0;
                for (i64 i = b + tid; i < e; i += kTreeThreads) {
                    const int v = static_cast<int>(keys[i] & 0xffffffffull);
                    if (v != best_id) {
                        acc =
                            __dadd_rn(acc, k_sub[static_cast<i64>(v) * L + l]);
                    }
                }
                rest = tree1024_finish(acc, smem_v);
            }
            if (tid == 0) {
                const i64 slot = c * L + l;
                out_top_v_p1[slot] = best_id + 1;
                out_top_val[slot] = best_v;
                out_rest_f64[slot] = rest;
            }
            __syncthreads();
        }
    }
}

inline void mpx_fill_batch_k_f64_deterministic(
    const int* l0, int n0, const int* l1, int n1, const int* l2, int n2,
    const int* prop, const int* P, const int* csize, const int* comm_cnt,
    bool is_move, const double* k_sub, int L, int* out_top_v_p1,
    double* out_top_val, double* out_rest_f64, MpxWorkspace& ws,
    cudaStream_t s) {
    const i64 n_tot = static_cast<i64>(n0) + n1 + n2;
    if (n_tot <= 0 || out_top_v_p1 == nullptr || k_sub == nullptr) return;
    const i64 max_pairs = is_move ? (2 * n_tot) : n_tot;
    u64* ka = ws.u64_a.as<u64>(static_cast<std::size_t>(max_pairs));
    int* cnts = ws.counters.as<int>(8);
    cuda_check(cudaMemsetAsync(cnts + 6, 0, sizeof(int), s),
               "mpx_fill_batch_k_f64: clear n_pairs");
    mpx_emit_batch_f64_pairs_kernel<<<grid_items(n_tot), kBlock, 0, s>>>(
        l0, n0, l1, n1, l2, n2, prop, P, csize, comm_cnt, is_move, ka,
        cnts + 6);
    CUDA_CHECK_LAST_ERROR(mpx_emit_batch_f64_pairs_kernel);

    int h_np = 0;
    cuda_check(cudaMemcpyAsync(&h_np, cnts + 6, sizeof(int),
                               cudaMemcpyDeviceToHost, s),
               "mpx_fill_batch_k_f64: read n_pairs");
    cuda_check(cudaStreamSynchronize(s), "mpx_fill_batch_k_f64: sync n_pairs");
    if (h_np <= 0) return;

    const i64 cnt = static_cast<i64>(h_np);
    u64* kb = ws.u64_b.as<u64>(static_cast<std::size_t>(cnt));
    int* flg = ws.i32_a.as<int>(static_cast<std::size_t>(cnt + 1));
    i64* rnk = ws.i64_a.as<i64>(static_cast<std::size_t>(cnt + 1));
    i64* st = ws.i64_b.as<i64>(static_cast<std::size_t>(cnt));
    int* heavy = ws.i32_b.as<int>(static_cast<std::size_t>(cnt));

    std::size_t tb_sort = 0, tb_scan = 0;
    {
        cub::DoubleBuffer<u64> dk(ka, kb);
        cuda_check(
            cub::DeviceRadixSort::SortKeys(
                nullptr, tb_sort, dk, cub_items(cnt, "batch f64 sort"), 0, 64),
            "mpx_fill_batch_k_f64: sort query");
        cuda_check(
            cub::DeviceScan::ExclusiveSum(nullptr, tb_scan, flg, rnk,
                                          cub_items(cnt + 1, "batch f64 scan")),
            "mpx_fill_batch_k_f64: scan query");
    }
    const std::size_t tb = std::max(tb_sort, tb_scan);
    void* cub_p = ws.cub_tmp.as<std::uint8_t>(std::max<std::size_t>(tb, 1));

    cub::DoubleBuffer<u64> dk(ka, kb);
    std::size_t tmp_b = tb;
    cuda_check(
        cub::DeviceRadixSort::SortKeys(
            cub_p, tmp_b, dk, cub_items(cnt, "batch f64 sort"), 0, 64, s),
        "mpx_fill_batch_k_f64: sort");
    mpx_mark_delta_runs_kernel<<<grid_items(cnt), kBlock, 0, s>>>(dk.Current(),
                                                                  cnt, flg);
    CUDA_CHECK_LAST_ERROR(mpx_mark_delta_runs_kernel);

    tmp_b = tb;
    cuda_check(
        cub::DeviceScan::ExclusiveSum(cub_p, tmp_b, flg, rnk,
                                      cub_items(cnt + 1, "batch f64 scan"), s),
        "mpx_fill_batch_k_f64: scan");
    i64 n_runs = 0;
    cuda_check(cudaMemcpyAsync(&n_runs, rnk + cnt, sizeof(i64),
                               cudaMemcpyDeviceToHost, s),
               "mpx_fill_batch_k_f64: read n_runs");
    cuda_check(cudaStreamSynchronize(s), "mpx_fill_batch_k_f64: sync n_runs");
    if (n_runs <= 0) return;

    mpx_scatter_starts_kernel<<<grid_items(cnt), kBlock, 0, s>>>(flg, rnk, cnt,
                                                                 st);
    CUDA_CHECK_LAST_ERROR(mpx_scatter_starts_kernel);
    cuda_check(cudaMemsetAsync(cnts + 7, 0, sizeof(int), s),
               "mpx_fill_batch_k_f64: clear n_heavy");
    mpx_sum_batch_f64_normal_kernel<<<grid_rows(n_runs), kBlock, 0, s>>>(
        dk.Current(), st, n_runs, cnt, k_sub, L, out_top_v_p1, out_top_val,
        out_rest_f64, heavy, cnts + 7);
    CUDA_CHECK_LAST_ERROR(mpx_sum_batch_f64_normal_kernel);

    int h_nh = 0;
    cuda_check(cudaMemcpyAsync(&h_nh, cnts + 7, sizeof(int),
                               cudaMemcpyDeviceToHost, s),
               "mpx_fill_batch_k_f64: read n_heavy");
    cuda_check(cudaStreamSynchronize(s), "mpx_fill_batch_k_f64: sync heavy");
    if (h_nh > 0) {
        const unsigned gh = grid_resident(h_nh, 1, 1);
        mpx_sum_batch_f64_heavy_kernel<<<gh, kTreeThreads, 0, s>>>(
            dk.Current(), st, n_runs, cnt, k_sub, heavy, h_nh, L, out_top_v_p1,
            out_top_val, out_rest_f64);
        CUDA_CHECK_LAST_ERROR(mpx_sum_batch_f64_heavy_kernel);
    }
}

__device__ __forceinline__ void mpx_clear_one_move_comm(
    int c, int L, int* __restrict__ leaving_cnt, int* __restrict__ incoming_cnt,
    int* __restrict__ elig_cnt, u64* __restrict__ comm_winner,
    MpxKAcc* __restrict__ batch_k, int* __restrict__ batch_top_v_p1,
    double* __restrict__ batch_top_val, double* __restrict__ batch_rest_f64) {
    leaving_cnt[c] = 0;
    incoming_cnt[c] = 0;
    if (elig_cnt[c] != 0) {
        elig_cnt[c] = 0;
        comm_winner[c] = 0ull;
        MpxKAcc* bkc = batch_k + static_cast<i64>(c) * L;
#pragma unroll 4
        for (int l = 0; l < L; ++l) {
            bkc[l].hi = 0ll;
            bkc[l].lo = 0ull;
        }
        if (batch_top_v_p1) {
            const i64 off = static_cast<i64>(c) * L;
            int* btv = batch_top_v_p1 + off;
            double* btvv = batch_top_val + off;
            double* brf = batch_rest_f64 + off;
#pragma unroll 4
            for (int l = 0; l < L; ++l) {
                btv[l] = 0;
                btvv[l] = 0.0;
                brf[l] = 0.0;
            }
        }
    }
}

// Clear only communities touched by the active sub-round vertices in round_slab
// (runs after mpx_move_accept_kernel and BEFORE mpx_move_commit_p_kernel so
// P[v] still holds source s and prop[v] encodes target t). atomicExch on
// touched[c] elects strictly one thread across the grid per touched community.
__global__ void mpx_clear_touched_comm_slab_kernel(
    const int* __restrict__ l0, int n0, const int* __restrict__ l1, int n1,
    const int* __restrict__ l2, int n2, const int* __restrict__ prop,
    const int* __restrict__ P, int L, int* __restrict__ leaving_cnt,
    int* __restrict__ incoming_cnt, int* __restrict__ elig_cnt,
    u64* __restrict__ comm_winner, MpxKAcc* __restrict__ batch_k,
    int* __restrict__ batch_top_v_p1, double* __restrict__ batch_top_val,
    double* __restrict__ batch_rest_f64, int* __restrict__ touched) {
    const i64 total = static_cast<i64>(n0) + n1 + n2;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const int v = mpx_tri_list_get(i, l0, n0, l1, n1, l2);
        const int pv = prop[v];
        if (pv == -1) continue;
        const int s = P[v];
        const int t = (pv >= 0) ? pv : (-pv - 2);
        if (atomicExch(&touched[s], 0) != 0) {
            mpx_clear_one_move_comm(s, L, leaving_cnt, incoming_cnt, elig_cnt,
                                    comm_winner, batch_k, batch_top_v_p1,
                                    batch_top_val, batch_rest_f64);
        }
        if (atomicExch(&touched[t], 0) != 0) {
            mpx_clear_one_move_comm(t, L, leaving_cnt, incoming_cnt, elig_cnt,
                                    comm_winner, batch_k, batch_top_v_p1,
                                    batch_top_val, batch_rest_f64);
        }
    }
}

__global__ void mpx_move_accept_kernel(
    const int* __restrict__ l0, int n0, const int* __restrict__ l1, int n1,
    const int* __restrict__ l2, int n2, const int* __restrict__ prop,
    const double* __restrict__ prop_gain, const double* __restrict__ prop_mag,
    const int* __restrict__ elig_cnt, const u64* __restrict__ comm_winner,
    const MpxKAcc* __restrict__ batch_k, const int* __restrict__ batch_top_v_p1,
    const double* __restrict__ batch_top_val,
    const double* __restrict__ batch_rest_f64,
    const MpxKAcc* __restrict__ k_acc, const double* __restrict__ k_norm,
    const double* __restrict__ k_sub, const double* __restrict__ alpha, int L,
    const int* __restrict__ P, const int* __restrict__ csize,
    std::uint8_t* __restrict__ active, int* __restrict__ movers,
    int* __restrict__ old_c, int* __restrict__ new_c,
    int* __restrict__ n_movers, int* __restrict__ n_deferred,
    bool directed = false) {
    const i64 total = static_cast<i64>(n0) + n1 + n2;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const int v = mpx_tri_list_get(i, l0, n0, l1, n1, l2);
        const int t = prop[v];
        if (t < 0) continue;
        const int s = P[v];
        const bool is_fresh = (csize[t] == 0);
        const bool src_m = (elig_cnt[s] > 1);
        const bool dst_m = (!is_fresh) && (elig_cnt[t] > 1);

        if (src_m || dst_m) {
            const int win_s = src_m ? mpx_winner_vertex(comm_winner[s]) : -1;
            const int win_t = dst_m ? mpx_winner_vertex(comm_winner[t]) : -1;
            const bool is_sw = (!src_m) || (win_s == v);
            const bool is_dw = (!dst_m) || (win_t == v);
            if (!(is_sw && is_dw)) {
                const double fast_s = src_m ? (is_sw ? 0.5 : 1.0) : 0.0;
                const double fast_t = dst_m ? (is_dw ? 0.5 : 1.0) : 0.0;
                bool ok = mpx_batch_move_pass_scales(
                    v, s, t, fast_s, fast_t, L, prop_gain, prop_mag, k_acc,
                    k_norm, k_sub, batch_k, batch_top_v_p1, batch_top_val,
                    batch_rest_f64, alpha, directed);
                if (!ok) {
                    const bool s_half =
                        src_m && !is_sw &&
                        mpx_batch_winner_half_ok(
                            win_s, L, P, prop, csize, elig_cnt, comm_winner,
                            prop_gain, prop_mag, k_acc, k_norm, k_sub, batch_k,
                            batch_top_v_p1, batch_top_val, batch_rest_f64,
                            alpha, directed);
                    const bool t_half =
                        dst_m && !is_dw &&
                        mpx_batch_winner_half_ok(
                            win_t, L, P, prop, csize, elig_cnt, comm_winner,
                            prop_gain, prop_mag, k_acc, k_norm, k_sub, batch_k,
                            batch_top_v_p1, batch_top_val, batch_rest_f64,
                            alpha, directed);
                    const double exact_s =
                        (!src_m || is_sw) ? 0.0 : (s_half ? 0.5 : 1.0);
                    const double exact_t =
                        (!dst_m || is_dw) ? 0.0 : (t_half ? 0.5 : 1.0);
                    ok = (exact_s != fast_s || exact_t != fast_t) &&
                         mpx_batch_move_pass_scales(
                             v, s, t, exact_s, exact_t, L, prop_gain, prop_mag,
                             k_acc, k_norm, k_sub, batch_k, batch_top_v_p1,
                             batch_top_val, batch_rest_f64, alpha, directed);
                }
                if (!ok) {
                    active[v] = 1;
                    atomicAdd(n_deferred, 1);
                    continue;
                }
            }
        }
        const int idx = atomicAdd(n_movers, 1);
        movers[idx] = v;
        old_c[idx] = s;
        new_c[idx] = t;
    }
}

__global__ void mpx_move_commit_p_kernel(const int* __restrict__ movers,
                                         const int* __restrict__ old_c,
                                         const int* __restrict__ new_c, int m,
                                         int* __restrict__ P,
                                         int* __restrict__ csize) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; i < m;
         i += stride) {
        const int v = movers[i];
        P[v] = new_c[i];
        atomicSub(&csize[old_c[i]], 1);
        atomicAdd(&csize[new_c[i]], 1);
    }
}

__global__ void mpx_activate_neighbors_normal_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    const int* __restrict__ movers, int m, std::uint8_t* __restrict__ active,
    int* __restrict__ heavy_movers, int* __restrict__ n_heavy) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 i = warp0; i < m; i += nwarps) {
        const i64 v = movers[i];
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];
        if (e - b > kHeavyRowDeg) {
            if (lane == 0) {
                const int p = atomicAdd(n_heavy, 1);
                heavy_movers[p] = static_cast<int>(v);
            }
            continue;
        }
        for (i64 j = b + lane; j < e; j += kWarp) {
            const int u = __ldcs(&indices[j]);
            if (u != v) mpx_store_relaxed_u8(&active[u], 1);
        }
    }
}

__global__ void mpx_activate_neighbors_heavy_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    const int* __restrict__ heavy_movers, int n_heavy,
    std::uint8_t* __restrict__ active) {
    for (int hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
        const i64 v = heavy_movers[hi];
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];
        for (i64 j = b + threadIdx.x; j < e; j += blockDim.x) {
            const int u = __ldcs(&indices[j]);
            if (u != v) mpx_store_relaxed_u8(&active[u], 1);
        }
    }
}

// Run multiplex local moving on (indptr, indices, data, k_acc, k_norm, k_sub,
// alpha), updating compact P[0..n) in-place and returning (C, total_moves).
inline std::pair<i64, i64> mpx_local_move(
    const i64* indptr, const int* indices, const double* data,
    const MpxKAcc* k_acc, const double* k_norm, const double* k_sub,
    bool has_subfloor, const double* alpha, i64 n, int L, int* P, i64 C_in,
    u64 seed64_val, u32 iter, u32 lvl, u32 phase, int max_sweeps,
    MpxWorkspace& ws, cudaStream_t s, bool directed = false) {
    if (n <= 1) return {n, 0};

    const i64 cap_c = 2 * n;
    MpxKAcc* K = ws.K.as<MpxKAcc>(static_cast<std::size_t>(cap_c) * L);
    double* K_f64 =
        has_subfloor ? ws.K_f64.as<double>(static_cast<std::size_t>(cap_c) * L)
                     : nullptr;
    int* K_top_v_p1 =
        has_subfloor
            ? ws.K_top_v_p1.as<int>(static_cast<std::size_t>(cap_c) * L)
            : nullptr;
    double* K_top_val =
        has_subfloor
            ? ws.K_top_val.as<double>(static_cast<std::size_t>(cap_c) * L)
            : nullptr;
    double* K_rest_f64 =
        has_subfloor
            ? ws.K_rest_f64.as<double>(static_cast<std::size_t>(cap_c) * L)
            : nullptr;
    int* csize = ws.csize.as<int>(static_cast<std::size_t>(cap_c));
    const std::size_t off_ik = 0;
    const std::size_t off_rw = mpx_align16(
        off_ik + static_cast<std::size_t>(cap_c) * L * sizeof(MpxKAcc));
    const std::size_t off_btvv =
        mpx_align16(off_rw + static_cast<std::size_t>(cap_c) * sizeof(u64));
    const std::size_t off_brf =
        has_subfloor ? mpx_align16(off_btvv + static_cast<std::size_t>(cap_c) *
                                                  L * sizeof(double))
                     : off_btvv;
    const std::size_t off_btv =
        has_subfloor ? mpx_align16(off_brf + static_cast<std::size_t>(cap_c) *
                                                 L * sizeof(double))
                     : off_btvv;
    const std::size_t off_lc =
        has_subfloor ? mpx_align16(off_btv + static_cast<std::size_t>(cap_c) *
                                                 L * sizeof(int))
                     : off_btvv;
    const std::size_t off_ic =
        mpx_align16(off_lc + static_cast<std::size_t>(cap_c) * sizeof(int));
    const std::size_t off_ec =
        mpx_align16(off_ic + static_cast<std::size_t>(cap_c) * sizeof(int));
    const std::size_t off_tc =
        mpx_align16(off_ec + static_cast<std::size_t>(cap_c) * sizeof(int));
    const std::size_t slab_bytes =
        off_tc + static_cast<std::size_t>(cap_c) * sizeof(int);
    std::uint8_t* slab = ws.round_slab.as<std::uint8_t>(slab_bytes);
    MpxKAcc* batch_k = reinterpret_cast<MpxKAcc*>(slab + off_ik);
    u64* comm_winner = reinterpret_cast<u64*>(slab + off_rw);
    double* batch_top_val =
        has_subfloor ? reinterpret_cast<double*>(slab + off_btvv) : nullptr;
    double* batch_rest_f64 =
        has_subfloor ? reinterpret_cast<double*>(slab + off_brf) : nullptr;
    int* batch_top_v_p1 =
        has_subfloor ? reinterpret_cast<int*>(slab + off_btv) : nullptr;
    int* leaving_cnt = reinterpret_cast<int*>(slab + off_lc);
    int* incoming_cnt = reinterpret_cast<int*>(slab + off_ic);
    int* elig_cnt = reinterpret_cast<int*>(slab + off_ec);
    int* touched = reinterpret_cast<int*>(slab + off_tc);
    std::uint8_t* active =
        ws.active.as<std::uint8_t>(static_cast<std::size_t>(n));
    int* prop = ws.prop.as<int>(static_cast<std::size_t>(n));
    double* prop_gain = ws.prop_gain.as<double>(static_cast<std::size_t>(n));
    double* prop_mag = ws.prop_mag.as<double>(static_cast<std::size_t>(n));
    int* normal_list = ws.normal_list.as<int>(static_cast<std::size_t>(n));
    int* wide_list = ws.wide_list.as<int>(static_cast<std::size_t>(n));
    int* hub_list = ws.hub_list.as<int>(static_cast<std::size_t>(n));
    int* movers = ws.movers.as<int>(static_cast<std::size_t>(n));
    int* old_c = ws.old_c.as<int>(static_cast<std::size_t>(n));
    int* new_c = ws.new_c.as<int>(static_cast<std::size_t>(n));
    int* cnts = ws.counters.as<int>(8);

    cuda_check(
        cudaMemsetAsync(
            K, 0, static_cast<std::size_t>(cap_c) * L * sizeof(MpxKAcc), s),
        "mpx_local_move: clear K");
    if (K_f64) {
        cuda_check(cudaMemsetAsync(
                       K_f64, 0,
                       static_cast<std::size_t>(cap_c) * L * sizeof(double), s),
                   "mpx_local_move: clear K_f64");
        cuda_check(cudaMemsetAsync(
                       K_top_v_p1, 0,
                       static_cast<std::size_t>(cap_c) * L * sizeof(int), s),
                   "mpx_local_move: clear K_top_v_p1");
        cuda_check(cudaMemsetAsync(
                       K_top_val, 0,
                       static_cast<std::size_t>(cap_c) * L * sizeof(double), s),
                   "mpx_local_move: clear K_top_val");
        cuda_check(cudaMemsetAsync(
                       K_rest_f64, 0,
                       static_cast<std::size_t>(cap_c) * L * sizeof(double), s),
                   "mpx_local_move: clear K_rest_f64");
    }
    cuda_check(cudaMemsetAsync(
                   csize, 0, static_cast<std::size_t>(cap_c) * sizeof(int), s),
               "mpx_local_move: clear csize");
    mpx_compute_K_from_P(n, L, C_in, P, k_acc, K, csize, ws, s, nullptr,
                         nullptr, nullptr, k_sub, K_f64, nullptr, false,
                         K_top_v_p1, K_top_val, K_rest_f64);

    cuda_check(cudaMemsetAsync(active, 1, static_cast<std::size_t>(n), s),
               "mpx_local_move: set active");
    cuda_check(cudaMemsetAsync(slab, 0, slab_bytes, s),
               "mpx_local_move: clear round slab");

    i64 total_moves = 0;
    for (int sw = 0; sw < max_sweeps; ++sw) {
        const u64 sweep_ctx =
            ctx(seed64_val, kTagMove, iter, lvl, phase, static_cast<u32>(sw));
        i64 sweep_moves = 0;
        i64 sweep_deferred = 0;

        for (int sr = 0; sr < kMpxMoveSubrounds; ++sr) {
            cuda_check(cudaMemsetAsync(cnts, 0, 6 * sizeof(int), s),
                       "mpx_local_move: clear cnts");
            mpx_move_bucket_kernel<<<grid_items(n), kBlock, 0, s>>>(
                indptr, active, n, sweep_ctx, sr, kMpxMoveSubrounds,
                normal_list, wide_list, hub_list, cnts);
            CUDA_CHECK_LAST_ERROR(mpx_move_bucket_kernel);

            int h_cnt[3] = {0, 0, 0};
            cuda_check(cudaMemcpyAsync(h_cnt, cnts, 3 * sizeof(int),
                                       cudaMemcpyDeviceToHost, s),
                       "mpx_local_move: read bucket counts");
            cuda_check(cudaStreamSynchronize(s),
                       "mpx_local_move: sync bucket counts");

            const int n_norm = h_cnt[0], n_wide = h_cnt[1], n_hub = h_cnt[2];
            if (n_norm + n_wide + n_hub == 0) continue;

            if (n_norm > 0) {
                mpx_move_decide_warp_kernel<kMpxWarpSlots, kWarpsPerBlock>
                    <<<grid_rows(n_norm), kBlock, 0, s>>>(
                        indptr, indices, data, k_acc, k_norm, k_sub, alpha, P,
                        K, K_f64, K_top_v_p1, K_top_val, K_rest_f64, csize, n,
                        L, mpx_gain_rtol(L), normal_list, n_norm, prop,
                        prop_gain, prop_mag, leaving_cnt, incoming_cnt, touched,
                        directed);
                CUDA_CHECK_LAST_ERROR(mpx_move_decide_warp_kernel);
            }
            if (n_wide > 0) {
                constexpr int kWideWarps = kMpxWideBlock / kWarp;
                mpx_move_decide_warp_kernel<kMpxWideSlots, kWideWarps>
                    <<<grid_for(n_wide, kWideWarps, kMpxWideBlock),
                       kMpxWideBlock, 0, s>>>(
                        indptr, indices, data, k_acc, k_norm, k_sub, alpha, P,
                        K, K_f64, K_top_v_p1, K_top_val, K_rest_f64, csize, n,
                        L, mpx_gain_rtol(L), wide_list, n_wide, prop, prop_gain,
                        prop_mag, leaving_cnt, incoming_cnt, touched, directed);
                CUDA_CHECK_LAST_ERROR(mpx_move_decide_warp_kernel);
            }
            if (n_hub > 0) {
                mpx_move_decide_hubs(
                    indptr, indices, data, k_acc, k_norm, k_sub, alpha, P, K,
                    K_f64, K_top_v_p1, K_top_val, K_rest_f64, csize, n, L,
                    hub_list, n_hub, prop, prop_gain, prop_mag, leaving_cnt,
                    incoming_cnt, touched, ws, s, directed);
            }

            const u64 round_ctx = mix64(sweep_ctx ^ static_cast<u64>(sr + 1));
            const i64 n_tot = static_cast<i64>(n_norm) + n_wide + n_hub;
            mpx_move_filter_kernel<<<grid_items(n_tot), kBlock, 0, s>>>(
                normal_list, n_norm, wide_list, n_wide, hub_list, n_hub, prop,
                prop_gain, leaving_cnt, incoming_cnt, round_ctx, P, csize,
                k_acc, L, active, elig_cnt, comm_winner, batch_k, cnts + 4);
            CUDA_CHECK_LAST_ERROR(mpx_move_filter_kernel);

            if (has_subfloor) {
                mpx_fill_batch_k_f64_deterministic(
                    normal_list, n_norm, wide_list, n_wide, hub_list, n_hub,
                    prop, P, csize, elig_cnt, true, k_sub, L, batch_top_v_p1,
                    batch_top_val, batch_rest_f64, ws, s);
            }

            mpx_move_accept_kernel<<<grid_items(n_tot), kBlock, 0, s>>>(
                normal_list, n_norm, wide_list, n_wide, hub_list, n_hub, prop,
                prop_gain, prop_mag, elig_cnt, comm_winner, batch_k,
                batch_top_v_p1, batch_top_val, batch_rest_f64, k_acc, k_norm,
                k_sub, alpha, L, P, csize, active, movers, old_c, new_c,
                cnts + 3, cnts + 4, directed);
            CUDA_CHECK_LAST_ERROR(mpx_move_accept_kernel);

            mpx_clear_touched_comm_slab_kernel<<<grid_items(n_tot), kBlock, 0,
                                                 s>>>(
                normal_list, n_norm, wide_list, n_wide, hub_list, n_hub, prop,
                P, L, leaving_cnt, incoming_cnt, elig_cnt, comm_winner, batch_k,
                batch_top_v_p1, batch_top_val, batch_rest_f64, touched);
            CUDA_CHECK_LAST_ERROR(mpx_clear_touched_comm_slab_kernel);

            int h_res[2] = {0, 0};
            cuda_check(cudaMemcpyAsync(h_res, cnts + 3, 2 * sizeof(int),
                                       cudaMemcpyDeviceToHost, s),
                       "mpx_local_move: read move counts");
            cuda_check(cudaStreamSynchronize(s),
                       "mpx_local_move: sync move counts");
            const int n_mov = h_res[0];
            sweep_deferred += h_res[1];
            if (n_mov <= 0) continue;

            sweep_moves += n_mov;
            mpx_move_commit_p_kernel<<<grid_items(n_mov), kBlock, 0, s>>>(
                movers, old_c, new_c, n_mov, P, csize);
            CUDA_CHECK_LAST_ERROR(mpx_move_commit_p_kernel);

            mpx_apply_K_deltas(n_mov, L, movers, old_c, new_c, csize, k_acc, K,
                               ws, s, nullptr, nullptr, false);
            if (has_subfloor) {
                // Recompute K_f64 and top-1/rest sub-floor state from
                // surviving members in P so removing a larger sub-floor member
                // (e.g. 2^-80) cannot erase a smaller surviving member
                // (e.g. 2^-160) via float64 subtraction.
                mpx_compute_K_from_P(n, L, cap_c, P, nullptr, nullptr, nullptr,
                                     ws, s, nullptr, nullptr, nullptr, k_sub,
                                     K_f64, nullptr, false, K_top_v_p1,
                                     K_top_val, K_rest_f64);
            }

            int* heavy_mov = ws.i32_a.as<int>(static_cast<std::size_t>(n_mov));
            cuda_check(cudaMemsetAsync(cnts + 5, 0, sizeof(int), s),
                       "mpx_local_move: clear n_heavy_mov");
            mpx_activate_neighbors_normal_kernel<<<grid_rows(n_mov), kBlock, 0,
                                                   s>>>(
                indptr, indices, movers, n_mov, active, heavy_mov, cnts + 5);
            CUDA_CHECK_LAST_ERROR(mpx_activate_neighbors_normal_kernel);

            int h_hm = 0;
            cuda_check(cudaMemcpyAsync(&h_hm, cnts + 5, sizeof(int),
                                       cudaMemcpyDeviceToHost, s),
                       "mpx_local_move: read n_heavy_mov");
            cuda_check(cudaStreamSynchronize(s),
                       "mpx_local_move: sync n_heavy_mov");
            if (h_hm > 0) {
                mpx_activate_neighbors_heavy_kernel<<<grid_resident(h_hm, 1, 2),
                                                      kBlock, 0, s>>>(
                    indptr, indices, heavy_mov, h_hm, active);
                CUDA_CHECK_LAST_ERROR(mpx_activate_neighbors_heavy_kernel);
            }
        }

        total_moves += sweep_moves;
        if (sweep_moves == 0 && sweep_deferred == 0) break;
    }

    const i64 C_out = mpx_compact_labels(n, cap_c, P, ws, s);
    return {C_out, total_moves};
}

}  // namespace leiden

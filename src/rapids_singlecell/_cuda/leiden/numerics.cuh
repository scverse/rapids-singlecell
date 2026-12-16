#pragma once

// Shared numerics. Everything that feeds a decision or an output is an exact
// integer or an explicitly rounded (`_rn`) operation: binary64, or the one fp32
// rounding of each coarse edge weight (kernels_aggregate.cuh), so results do
// not depend on thread order, launch geometry or contraction choices.

#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "../nb_types.h"

namespace leiden {

using i64 = long long;
using u64 = unsigned long long;
using u32 = unsigned int;

constexpr int kWarp = 32;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kBlock = 256;
constexpr int kWarpsPerBlock = kBlock / kWarp;
constexpr int kTreeThreads = 1024;  // TREE1024
constexpr int kMaxReplicas = 4;
constexpr int kMaxLevels = 64;
constexpr i64 kMaxVertices = 1ll << 30;  // R * n < 2^30
constexpr int kNumSubrounds = 4;

// Level-0 weights. F32: fp32 input quantised on the fly (or exact fp32
// materialised sums with scale 1). I64: materialised W0q (fp64 input, an fp32
// scale outside [-126, 127], or unit weights with explicit zeros; uncounted
// entries hold 0). UNIT: the quantised 1.0 (no weights). U32: 4-byte
// materialised uint32 weights when max(q) <= UINT32_MAX.
enum class WKind : int { F32 = 0, I64 = 1, UNIT = 2, U32 = 3 };

// max(1, rint(w 2^s)) of the exact product, half to even; 0 if w <= 0. The
// fp32 product is exact for -126 <= s <= 127 (smaller results map to 1).
__device__ __forceinline__ i64 quantize_f32(float w, float scale) {
    if (!(w > 0.0f)) return 0;
    const i64 q = __float2ll_rn(__fmul_rn(w, scale));
    return q > 0 ? q : 1;
}

// Exact for any s; the result is <= 2^58.
__device__ __forceinline__ i64 quantize_scaled(double w, int s) {
    if (!(w > 0.0)) return 0;
    const i64 q = __double2ll_rn(scalbn(w, s));
    return q > 0 ? q : 1;
}

// Quantised weight of entry j (0: not counted); cs(j) is a streaming load.
template <WKind K>
struct EdgeW;

template <>
struct EdgeW<WKind::F32> {
    const float* w;
    float scale;
    __device__ __forceinline__ i64 operator()(i64 j) const {
        return quantize_f32(w[j], scale);
    }
    __device__ __forceinline__ i64 cs(i64 j) const {
        return quantize_f32(__ldcs(&w[j]), scale);
    }
};

template <>
struct EdgeW<WKind::I64> {
    const i64* w;
    __device__ __forceinline__ i64 operator()(i64 j) const {
        const i64 x = w[j];
        return x > 0 ? x : 0;
    }
    __device__ __forceinline__ i64 cs(i64 j) const {
        const i64 x = __ldcs(&w[j]);
        return x > 0 ? x : 0;
    }
};

template <>
struct EdgeW<WKind::UNIT> {
    i64 q;
    __device__ __forceinline__ i64 operator()(i64) const {
        return q;
    }
    __device__ __forceinline__ i64 cs(i64) const {
        return q;
    }
};

template <>
struct EdgeW<WKind::U32> {
    const u32* w;
    __device__ __forceinline__ i64 operator()(i64 j) const {
        return static_cast<i64>(w[j]);
    }
    __device__ __forceinline__ i64 cs(i64 j) const {
        return static_cast<i64>(__ldcs(&w[j]));
    }
};

// Runtime-dispatched edge weight reader for cold/heavy/fallback kernels
// (avoids multiplying kernel instantiations by WKind).
struct RuntimeEdgeW {
    WKind kind = WKind::UNIT;
    const float* wf = nullptr;
    const u32* wu = nullptr;
    const i64* wq = nullptr;
    float scale = 1.0f;
    i64 unit_q = 0;

    __device__ __forceinline__ i64 operator()(i64 j) const {
        if (kind == WKind::F32) return quantize_f32(wf[j], scale);
        if (kind == WKind::U32) return static_cast<i64>(wu[j]);
        if (kind == WKind::I64) {
            const i64 x = wq[j];
            return x > 0 ? x : 0;
        }
        return unit_q;
    }
    __device__ __forceinline__ i64 cs(i64 j) const {
        if (kind == WKind::F32) return quantize_f32(__ldcs(&wf[j]), scale);
        if (kind == WKind::U32) return static_cast<i64>(__ldcs(&wu[j]));
        if (kind == WKind::I64) {
            const i64 x = __ldcs(&wq[j]);
            return x > 0 ? x : 0;
        }
        return unit_q;
    }
};

inline RuntimeEdgeW make_runtime_edge_w(const float* wf, const u32* wu,
                                        const i64* wq, double scale,
                                        i64 unit_q) {
    if (wf)
        return RuntimeEdgeW{
            WKind::F32, wf, nullptr, nullptr, static_cast<float>(scale), 0};
    if (wu) return RuntimeEdgeW{WKind::U32, nullptr, wu, nullptr, 1.0f, 0};
    if (wq) return RuntimeEdgeW{WKind::I64, nullptr, nullptr, wq, 1.0f, 0};
    return RuntimeEdgeW{WKind::UNIT, nullptr, nullptr, nullptr, 1.0f, unit_q};
}

inline RuntimeEdgeW to_runtime_edge_w(EdgeW<WKind::F32> e) {
    return RuntimeEdgeW{WKind::F32, e.w, nullptr, nullptr, e.scale, 0};
}
inline RuntimeEdgeW to_runtime_edge_w(EdgeW<WKind::U32> e) {
    return RuntimeEdgeW{WKind::U32, nullptr, e.w, nullptr, 1.0f, 0};
}
inline RuntimeEdgeW to_runtime_edge_w(EdgeW<WKind::I64> e) {
    return RuntimeEdgeW{WKind::I64, nullptr, nullptr, e.w, 1.0f, 0};
}
inline RuntimeEdgeW to_runtime_edge_w(EdgeW<WKind::UNIT> e) {
    return RuntimeEdgeW{WKind::UNIT, nullptr, nullptr, nullptr, 1.0f, e.q};
}

// Runtime int32/int64 CSR offset or index reader (eliminates IP x IX kernel
// template blowup on ingest and canonicalization).
struct IdxPtr {
    const void* p = nullptr;
    bool is64 = false;

    __host__ __device__ __forceinline__ i64 operator[](i64 i) const {
        return is64 ? static_cast<const i64*>(p)[i]
                    : static_cast<i64>(static_cast<const int*>(p)[i]);
    }
};

constexpr int kScaleBudgetLog2 = 58;  // 2m_hat <= 2^58 + nnz_c (max(1, rint))
constexpr int kF32ScaleMin = -126;
constexpr int kF32ScaleMax = 127;
constexpr double kGammaHeadroom = 16.0;
constexpr double kGammaMax = 1048576.0;  // gamma <= 2^20
constexpr i64 kMaxCountedEntries = 1ll << 40;

// s0 = e - 1 with (f, e) = frexp(2^58 / (nnz_c wmax)); split exponents keep
// nnz_c wmax = f_w 2^(e_w + e_m) and its inverse from overflowing.
inline int scale_s0(i64 nnz_c, double wmax) {
    if (!(nnz_c > 0 && wmax > 0.0)) return 0;
    int e_m = 0, e_w = 0, e_q = 0;
    const double f_m = std::frexp(wmax, &e_m);
    const double f_w = std::frexp(static_cast<double>(nnz_c) * f_m, &e_w);
    std::frexp(1.0 / f_w, &e_q);  // 1 / f_w in (1, 2]: e_q in {1, 2}
    return kScaleBudgetLog2 - (e_w + e_m) + (e_q - 1);
}

// h(gamma) = ceil(log2(gamma / 16)) for gamma > 16, else 0; s = s0 - h keeps
// every penalty below 2^63.
inline int scale_headroom(double gamma) {
    if (!(gamma > kGammaHeadroom)) return 0;
    int e = 0;
    const double f = std::frexp(gamma / kGammaHeadroom, &e);
    return (f == 0.5) ? e - 1 : e;
}

inline int scale_for_gamma(int s0, double gamma) {
    return s0 - scale_headroom(gamma);
}

// CPM quantization scale: keeps both 2m_hat <= 2^58 (scale_s0) and the maximum
// pairwise penalty gamma * 2^s * (n^2 / 4) < 2^60 so every int64 score and
// shift fits with headroom.
inline int scale_for_cpm(i64 nnz_c, double wmax, i64 n, double gamma) {
    const int s0 = scale_s0(nnz_c, wmax);
    if (!(gamma > 0.0) || n <= 1) return s0;
    int e_g = 0, e_n = 0, e_p = 0;
    const double f_g = std::frexp(gamma, &e_g);
    const double f_n = std::frexp(static_cast<double>(n), &e_n);
    std::frexp(f_g * f_n * f_n, &e_p);
    const int s_pen = 62 - (e_g + 2 * e_n + e_p);
    return std::min(s0, s_pen);
}

// max(1, rint(2^s)); s <= 58 for unit weights.
inline i64 unit_weight(int s) {
    return s >= 0 ? (1ll << (s < 62 ? s : 62)) : 1;
}

// Integer penalty pen(A, B) = floor(B c(A)) with c(A) = lam A.

struct Mult {
    u64 M;  // c(A) = M * 2^-(64 + sh); M in [2^63, 2^64) or 0
    int sh;
};

__host__ __device__ __forceinline__ Mult make_mult(i64 a, double lam) {
    Mult m{0ull, 0};
#ifdef __CUDA_ARCH__
    const double c = __dmul_rn(lam, __ll2double_rn(a));
    const u64 bits = static_cast<u64>(__double_as_longlong(c));
#else
    const double c = lam * static_cast<double>(a);
    u64 bits = 0;
    std::memcpy(&bits, &c, sizeof(bits));
#endif
    if ((bits & 0x7fffffffffffffffull) == 0ull) return m;
    const int exp_bits = static_cast<int>(bits >> 52);
    const u64 mant = bits & ((1ull << 52) - 1ull);
    if (exp_bits > 0) {
        m.M = (1ull << 63) | (mant << 11);
        m.sh = 1022 - exp_bits;
    } else {
#ifdef __CUDA_ARCH__
        const int lz = __clzll(static_cast<long long>(mant));
#else
        const int lz = __builtin_clzll(mant);
#endif
        m.M = mant << lz;
        m.sh = 1010 + lz;
    }
    return m;
}

// floor(B * M / 2^(64 + sh)) from the exact 128-bit product.
__host__ __device__ __forceinline__ i64 pen(i64 b, Mult m) {
    const u64 ub = static_cast<u64>(b);
#ifdef __CUDA_ARCH__
    const u64 hi = __umul64hi(ub, m.M);
#else
    const u64 hi =
        static_cast<u64>((static_cast<unsigned __int128>(ub) * m.M) >> 64);
#endif
    if (m.sh >= 0) return m.sh >= 64 ? 0 : static_cast<i64>(hi >> m.sh);
    const u64 lo = ub * m.M;
    const int l = -m.sh;  // 0 < l < 64 by the headroom bound
    return static_cast<i64>((hi << l) | (lo >> (64 - l)));
}

// A directed vertex contributes its outgoing strength against incoming
// community strength, and vice versa. The traversed CSR holds A + A.T,
// so lam = gamma / (2m) while each cross term uses gamma / m.
struct DirectedMult {
    Mult out, in;
};

__device__ __forceinline__ Mult warp_broadcast(Mult m, int lane) {
    return {__shfl_sync(kFullMask, m.M, lane),
            __shfl_sync(kFullMask, m.sh, lane)};
}

__device__ __forceinline__ DirectedMult warp_broadcast(DirectedMult m,
                                                       int lane) {
    return {warp_broadcast(m.out, lane), warp_broadcast(m.in, lane)};
}

struct alignas(16) Strength {
    i64 total, out;

    __device__ Strength operator-(Strength b) const {
        return {total - b.total, out - b.out};
    }
};

template <bool Directed>
__device__ __forceinline__ Strength load_strength(const i64* k,
                                                  const Strength* ks, i64 i) {
    if constexpr (Directed)
        return ks[i];
    else
        return {k[i], 0};
}

template <bool Directed>
using PenaltyMult = std::conditional_t<Directed, DirectedMult, Mult>;

template <bool Directed>
__device__ __forceinline__ PenaltyMult<Directed> make_mult(Strength a,
                                                           double lam) {
    if constexpr (Directed)
        return {make_mult(a.out, 2 * lam), make_mult(a.total - a.out, 2 * lam)};
    else
        return make_mult(a.total, lam);
}

__device__ __forceinline__ i64 pen(Strength b, DirectedMult mu) {
    return pen(b.total - b.out, mu.out) + pen(b.out, mu.in);
}

__device__ __forceinline__ i64 pen(Strength b, Mult mu) {
    return pen(b.total, mu);
}

__host__ __device__ __forceinline__ u64 mix64(u64 x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
}

__host__ __device__ __forceinline__ u32 fmix32(u32 x) {
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

enum : u32 { kTagMove = 1, kTagOrder = 2 };
enum : u32 { kPhaseDown = 0, kPhaseUp = 1, kPhaseTop = 2 };

__host__ __device__ __forceinline__ u64 seed64(u32 seed) {
    return mix64(static_cast<u64>(seed) + 0x9E3779B97F4A7C15ull);
}

// Field widths: it < 2^16, l < 2^8, phase < 2^8, sweep < 2^24.
__host__ __device__ __forceinline__ u64 ctx(u64 s64, u32 tag, u32 it, u32 l,
                                            u32 phase, u32 sweep) {
    return mix64(s64 ^
                 ((static_cast<u64>(tag) << 56) | (static_cast<u64>(it) << 40) |
                  (static_cast<u64>(l) << 32) |
                  (static_cast<u64>(phase) << 24) | static_cast<u64>(sweep)));
}

// Bijective order hash of v (ctx_order = ctx(seed64, ORDER, it, l, 0, 0)).
__host__ __device__ __forceinline__ u32 order_f(u64 ctx_order, int v) {
    return fmix32(static_cast<u32>(v) ^ static_cast<u32>(ctx_order));
}

__host__ __device__ __forceinline__ i64 order_key(u32 f, bool flipped) {
    return flipped ? (1ll << 33) - static_cast<i64>(f) : static_cast<i64>(f);
}

__device__ __forceinline__ u64 weight_bits(float w) {
    return static_cast<u64>(__float_as_uint(w));
}
__device__ __forceinline__ u64 weight_bits(double w) {
    return static_cast<u64>(__double_as_longlong(w));
}
__device__ __forceinline__ u64 weight_bits(i64 w) {
    return static_cast<u64>(w);
}

// Order-free symmetry fingerprint terms of counted entry (v, u, bits).
__device__ __forceinline__ void fingerprint_terms(i64 v, i64 u, u64 bits,
                                                  u64& fwd, u64& rev) {
    const u64 hb = mix64(bits);
    fwd += mix64(((static_cast<u64>(v) << 32) | static_cast<u64>(u)) ^ hb);
    rev += mix64(((static_cast<u64>(u) << 32) | static_cast<u64>(v)) ^ hb);
}

// TREE1024, the fixed-order fp64 sum of Q: thread j's ascending strided partial
// ((0 + t_j) + t_{j+1024}) + ..., then a pairwise tree; every thread gets it.
__device__ __forceinline__ double tree1024_finish(double acc, double* smem) {
    const int j = threadIdx.x;
    smem[j] = acc;
    __syncthreads();
#pragma unroll 1
    for (int w = kTreeThreads / 2; w >= 1; w >>= 1) {
        if (j < w) smem[j] = __dadd_rn(smem[j], smem[j + w]);
        __syncthreads();
    }
    const double r = smem[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ double volume_term(i64 k, i64 two_m) {
    const double x = __ddiv_rn(__ll2double_rn(k), __ll2double_rn(two_m));
    return __dmul_rn(x, x);
}

__device__ __forceinline__ double cpm_pair_term(i64 k) {
    return k > 1 ? __ll2double_rn((k * (k - 1)) >> 1) : 0.0;
}

// Degree classes select the kernel mapping only, never a result.

enum : int { kClassLight = 0, kClassMid = 1, kClassBlock = 2, kClassHub = 3 };
constexpr int kNumClasses = 4;

struct ClassThresholds {  // degrees above `mid`: block; above `hub`: multi-CTA
    int light = 32;       // <= 32 (one entry per lane): warp, registers only
    int mid = 128;        // <= 128 (table load <= 0.5): warp, shared table
    int hub = 8192;       // > 8192: multi-CTA hub tier
};

__host__ __device__ __forceinline__ int degree_class(i64 deg,
                                                     const ClassThresholds& t) {
    return deg <= t.light ? kClassLight
           : deg <= t.mid ? kClassMid
           : deg <= t.hub ? kClassBlock
                          : kClassHub;
}

// Heavy-row threshold and tile size for edge-partitioned 2-tier row kernels.
// Since 2 * (kHeavyRowDeg + 1) > kHeavyTile, any kHeavyTile-edge tile contains
// at most 3 heavy rows: left boundary, right boundary, and <= 1 interior row.
constexpr i64 kHeavyRowDeg = 1024;
constexpr i64 kHeavyTile = 2048;

template <typename Indptr>
__device__ __forceinline__ i64 csr_find_row(Indptr indptr, i64 n, i64 e) {
    i64 lo = 0, hi = n;
    while (lo + 1 < hi) {
        const i64 mid = lo + ((hi - lo) >> 1);
        if (static_cast<i64>(indptr[mid]) <= e)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

// Finds the (at most 3) rows with degree > kHeavyRowDeg overlapping edge tile
// [e0, e1) (e1 - e0 <= kHeavyTile) and invokes fn(v, rb, re, sb, se)
// block-uniformly for each. `s_rows` must be __shared__ i64[3].
template <typename Indptr, typename Fn>
__device__ __forceinline__ void for_each_heavy_row_in_tile(Indptr indptr, i64 n,
                                                           i64 e0, i64 e1,
                                                           i64* s_rows,
                                                           Fn&& fn) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_rows[0] = csr_find_row(indptr, n, e0);
        s_rows[1] = csr_find_row(indptr, n, e1 - 1);
        s_rows[2] = -1;
    }
    __syncthreads();
    const i64 r0 = s_rows[0];
    const i64 r1 = s_rows[1];
    if (r1 - r0 > 1) {
        for (i64 v = r0 + 1 + tid; v < r1; v += blockDim.x) {
            if (static_cast<i64>(indptr[v + 1]) - static_cast<i64>(indptr[v]) >
                kHeavyRowDeg)
                s_rows[2] = v;
        }
        __syncthreads();
    }
    const i64 mid = s_rows[2];
    auto process = [&](i64 v) {
        const i64 rb = static_cast<i64>(indptr[v]);
        const i64 re = static_cast<i64>(indptr[v + 1]);
        if (re - rb <= kHeavyRowDeg) return;
        const i64 sb = rb > e0 ? rb : e0;
        const i64 se = re < e1 ? re : e1;
        if (sb < se) fn(v, rb, re, sb, se);
    };
    process(r0);
    if (mid >= 0) process(mid);
    if (r1 != r0) process(r1);
    __syncthreads();
}

template <typename T>
__device__ __forceinline__ T warp_sum(T x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1)
        x += __shfl_xor_sync(kFullMask, x, o);
    return x;
}

template <typename T>
__device__ __forceinline__ T warp_max(T x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) {
        const T y = __shfl_xor_sync(kFullMask, x, o);
        x = y > x ? y : x;
    }
    return x;
}

template <typename T>
__device__ __forceinline__ T warp_min(T x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) {
        const T y = __shfl_xor_sync(kFullMask, x, o);
        x = y < x ? y : x;
    }
    return x;
}

__device__ __forceinline__ u32 warp_or(u32 x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1)
        x |= __shfl_xor_sync(kFullMask, x, o);
    return x;
}

// Sum `x` across lanes in match mask `m` (all lanes in `m` receive the sum).
template <typename T>
__device__ __forceinline__ T warp_group_sum(T x, unsigned m) {
    T s = 0;
    for (unsigned mm = m; mm; mm &= mm - 1)
        s += __shfl_sync(m, x, __ffs(mm) - 1);
    return s;
}

// Warp-aggregated append to `*counter` for lanes with `pred`; returns the
// lane's slot index or -1 if `!pred`.
__device__ __forceinline__ int warp_append(bool pred, int* counter) {
    const unsigned m = __ballot_sync(kFullMask, pred);
    if (!m) return -1;
    const int lane = threadIdx.x & (kWarp - 1);
    const int leader = __ffs(m) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(counter, __popc(m));
    base = __shfl_sync(kFullMask, base, leader);
    return pred ? base + __popc(m & ((1u << lane) - 1u)) : -1;
}

// Warp-aggregated reverse-countdown scatter into per-key buckets (`key < 0`
// skipped): decrements `counters[key]` once per matching key group and returns
// this lane's slot within `key`'s bucket (or -1 if `key < 0`).
__device__ __forceinline__ int warp_group_scatter(int key, int* counters) {
    const int lane = threadIdx.x & (kWarp - 1);
    const unsigned gm = __match_any_sync(kFullMask, key);
    const int leader = __ffs(gm) - 1;
    int end = 0;
    if (key >= 0 && lane == leader) end = atomicSub(&counters[key], __popc(gm));
    end = __shfl_sync(kFullMask, end, leader);
    return key >= 0 ? end - 1 - __popc(gm & ((1u << lane) - 1u)) : -1;
}

// Native state-space relaxed atomic helpers: unlike libcu++ cuda::atomic_ref,
// these preserve the shared/global state space so ptxas emits LDS/LDG/STG
// instead of generic-address LD.E.STRONG instructions.
__device__ __forceinline__ int shared_load_relaxed(const int* p) {
    int v;
    asm volatile("ld.relaxed.cta.shared::cta.b32 %0, [%1];"
                 : "=r"(v)
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p)))
                 : "memory");
    return v;
}

__device__ __forceinline__ u32 global_load_relaxed(const u32* p) {
    u32 v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];"
                 : "=r"(v)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ void global_store_relaxed(int* p, int v) {
    asm volatile("st.relaxed.gpu.global.b32 [%0], %1;"
                 :
                 : "l"(p), "r"(v)
                 : "memory");
}

// Shared-memory hash tables: int keys (-1 = free) probed linearly from
// fmix32(key), int64 values, emptied by their reader after each row. Warp
// table: one pre-aggregated sum per key and 32-entry chunk (plain adds).
__device__ __forceinline__ void warp_table_add(int* keys, i64* vals, u32 mask,
                                               int key, i64 sum) {
    u32 h = fmix32(static_cast<u32>(key)) & mask;
    while (true) {
        const int cur = shared_load_relaxed(&keys[h]);
        if (cur == key) {
            vals[h] += sum;
            return;
        }
        if (cur == -1) {
            if (atomicCAS_block(&keys[h], -1, key) == -1) {
                vals[h] = sum;
                return;
            }
            continue;  // claimed meanwhile: re-read slot h
        }
        h = (h + 1) & mask;
    }
}

// Hash-range pass of a key among npass passes (passes nest under doubling and
// under any multiple: pass p of m * nb lies in pass p / m of nb).
__device__ __forceinline__ u64 table_pass(int key, u64 npass) {
    return (static_cast<u64>(fmix32(static_cast<u32>(key))) * npass) >> 32;
}

// Multi-CTA hub & bucketed gather scratch (rows > kHubMinRow): per-level
// bump-allocated int scratch for multi-CTA hub move and bucketed gather.
constexpr i64 kHubMinRow = 4096;   // rows above this may bucket in AGGREGATE
constexpr int kHubRowCap = 1536;   // distinct keys per pass of a block row
constexpr int kHubBuckets = 2048;  // most buckets of a row (shared counters)

struct HubScratch {
    int* base = nullptr;                 // null: none
    i64 cap = 0;                         // ints
    unsigned long long* next = nullptr;  // bump counter, zeroed per sweep and
                                         // per AGGREGATE (Control::hub_next)
};

__host__ __device__ __forceinline__ i64 hub_buckets(i64 entries, i64 per) {
    const i64 b = (entries + per - 1) / per;
    return b < kHubBuckets ? b : kHubBuckets;
}

// Scratch ints of a level for a row of `deg` entries: covers multi-CTA hub
// move (2 * deg + 5 * nb + meta/pad) and bucketed gather (2 * win + nb + 2).
__host__ __device__ __forceinline__ i64 hub_ints(i64 deg) {
    return deg > kHubMinRow ? 3 * deg + (deg + kHubRowCap - 1) / kHubRowCap + 1
                            : 0;
}

// `need` ints of scratch for one row (thread-wise); -1: none left.
__device__ __forceinline__ i64 hub_reserve(const HubScratch& hs, i64 need) {
    if (!hs.base) return -1;
    const i64 at = static_cast<i64>(
        atomicAdd(hs.next, static_cast<unsigned long long>(need)));
    return at + need <= hs.cap ? at : -1;
}

struct DeviceInfo {
    int device = -1;
    int sm_count = 1;
    int max_threads_per_sm = 2048;
    bool pageable_access = false;
};

// Cache the hardware properties of each CUDA device.
inline const DeviceInfo& device_info() {
    constexpr int kCachedDevices = 64;
    static thread_local DeviceInfo cache[kCachedDevices];
    static thread_local DeviceInfo other;
    int dev = 0;
    cuda_check(cudaGetDevice(&dev), "leiden: cudaGetDevice");
    DeviceInfo& cached = dev < kCachedDevices ? cache[dev] : other;
    if (dev != cached.device) {
        DeviceInfo d;
        d.device = dev;
        int v = 0;
        cuda_check(
            cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev),
            "leiden: SM count");
        d.sm_count = v;
        cuda_check(cudaDeviceGetAttribute(
                       &v, cudaDevAttrMaxThreadsPerMultiProcessor, dev),
                   "leiden: threads per SM");
        d.max_threads_per_sm = v;
        cuda_check(
            cudaDeviceGetAttribute(&v, cudaDevAttrPageableMemoryAccess, dev),
            "leiden: pageable memory access");
        // Match _reads_host_memory(): HMM alone is not the direct host
        // access path. Require host page tables before reading NumPy buffers.
        int host_page_tables = 0;
        cuda_check(cudaDeviceGetAttribute(
                       &host_page_tables,
                       cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev),
                   "leiden: host page table access");
        d.pageable_access = v != 0 && host_page_tables != 0;
        cached = d;
    }
    return cached;
}

// min(resident blocks, ceil(work / items_per_block)); kernels are grid-stride.
inline unsigned grid_for(i64 work, i64 items_per_block, int block = kBlock) {
    const DeviceInfo& d = device_info();
    const i64 resident = static_cast<i64>(d.sm_count) *
                         static_cast<i64>(d.max_threads_per_sm / block > 0
                                              ? d.max_threads_per_sm / block
                                              : 1);
    i64 g = (work + items_per_block - 1) / items_per_block;
    if (g > resident) g = resident;
    if (g < 1) g = 1;
    return static_cast<unsigned>(g);
}

inline unsigned grid_resident(i64 work, i64 items_per_block,
                              int blocks_per_sm) {
    const i64 resident = static_cast<i64>(device_info().sm_count) *
                         (blocks_per_sm > 0 ? blocks_per_sm : 1);
    i64 g = (work + items_per_block - 1) / items_per_block;
    if (g > resident) g = resident;
    if (g < 1) g = 1;
    return static_cast<unsigned>(g);
}

// Resident blocks per SM of `kernel` (cached); grids are capped at residency.
template <typename Kernel>
inline int blocks_per_sm(Kernel kernel, int block, std::size_t smem = 0) {
    struct Entry {
        int device;
        const void* f;
        int block;
        std::size_t smem;
        int nb;
    };
    static thread_local std::vector<Entry> cache;
    const int dev = device_info().device;
    const void* f = reinterpret_cast<const void*>(kernel);
    for (const Entry& e : cache)
        if (e.device == dev && e.f == f && e.block == block && e.smem == smem)
            return e.nb;
    int nb = 0;
    cuda_check(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, block, smem),
        "leiden: occupancy query");
    if (nb < 1) nb = 1;
    cache.push_back(Entry{dev, f, block, smem, nb});
    return nb;
}

template <typename Kernel>
inline unsigned grid_occ(Kernel kernel, i64 work, i64 items_per_block,
                         int block = kBlock, std::size_t smem = 0) {
    return grid_resident(work, items_per_block,
                         blocks_per_sm(kernel, block, smem));
}

inline unsigned grid_rows(i64 rows) {  // warp per row
    return grid_for(rows, kWarpsPerBlock);
}
inline unsigned grid_items(i64 items) {
    return grid_for(items, kBlock);
}

}  // namespace leiden

#pragma once

#include <cmath>
#include <cstdint>
#include <type_traits>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

// Batched log-domain Sinkhorn kernels over flat ragged per-pair layouts.
// Per-pair conv[b] short-circuits converged pairs across both solver tiers.

namespace sinkhorn {

template <typename T>
__device__ __forceinline__ T sk_neg() {
    return -static_cast<T>(INFINITY);
}

template <typename T>
__device__ __forceinline__ T sk_exp(T x) {
    if constexpr (std::is_same_v<T, float>) {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    } else {
        return exp(x);
    }
}

template <typename T>
__device__ __forceinline__ T sk_log(T x) {
    if constexpr (std::is_same_v<T, float>) {
        return log2f(x);
    } else {
        return log(x);
    }
}

template <typename T>
__device__ __forceinline__ T sk_inv_scale(T eps_b) {
    if constexpr (std::is_same_v<T, float>) {
        return 1.4426950408889634074f / eps_b;
    } else {
        return 1.0 / eps_b;
    }
}

template <typename T>
__device__ __forceinline__ T sk_out_scale(T eps_b) {
    if constexpr (std::is_same_v<T, float>) {
        return eps_b * 0.69314718055994530942f;
    } else {
        return eps_b;
    }
}

template <typename T>
__device__ __forceinline__ T sk_log_scale(T log_val) {
    if constexpr (std::is_same_v<T, float>) {
        return log_val * 1.4426950408889634074f;
    } else {
        return log_val;
    }
}

template <typename T>
__device__ __forceinline__ T warp_reduce_sum(T v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

template <typename T>
__device__ __forceinline__ T warp_reduce_max(T v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmax(v, __shfl_xor_sync(0xffffffff, v, offset));
    return v;
}

template <typename Acc, int BLOCK>
__device__ __forceinline__ bool block_reduce_sum2(Acc& v1, Acc& v2) {
    constexpr int nwarps = BLOCK / 32;
    v1 = warp_reduce_sum(v1);
    v2 = warp_reduce_sum(v2);
    __shared__ Acc r1[nwarps];
    __shared__ Acc r2[nwarps];
    if ((threadIdx.x & 31) == 0) {
        r1[threadIdx.x >> 5] = v1;
        r2[threadIdx.x >> 5] = v2;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        v1 = (threadIdx.x < nwarps) ? r1[threadIdx.x] : Acc(0);
        v2 = (threadIdx.x < nwarps) ? r2[threadIdx.x] : Acc(0);
        v1 = warp_reduce_sum(v1);
        v2 = warp_reduce_sum(v2);
    }
    return threadIdx.x == 0;
}

struct Welford {
    double count;
    double mean;
    double std;
};

template <typename T>
__device__ __forceinline__ Welford
welford_from_strided(const T* __restrict__ Cb, int64_t size, int64_t k0,
                     int64_t stride, double ref) {
    double s1 = 0.0;
    double s2 = 0.0;
    int64_t count = 0;
    for (int64_t k = k0; k < size; k += stride) {
        const double d = static_cast<double>(Cb[k]) - ref;
        s1 += d;
        s2 = fma(d, d, s2);
        ++count;
    }
    if (count == 0) return {0.0, 0.0, 0.0};
    const double cnt = static_cast<double>(count);
    if (isfinite(s1) && isfinite(s2)) {
        const double md = s1 / cnt;
        const double var_num = s2 - s1 * md;
        if (s2 > 0.0 && var_num < 1e-6 * s2) {
            const double ref2 = ref + md;
            double c1 = 0.0;
            double c2 = 0.0;
            for (int64_t k = k0; k < size; k += stride) {
                const double d2 = static_cast<double>(Cb[k]) - ref2;
                c1 += d2;
                c2 = fma(d2, d2, c2);
            }
            const double md2 = c1 / cnt;
            const double var2 = fmax(0.0, c2 / cnt - md2 * md2);
            return {cnt, (ref2 - ref) + md2, sqrt(var2)};
        }
        return {cnt, md, sqrt(fmax(0.0, var_num / cnt))};
    }
    double max_abs = 0.0;
    for (int64_t k = k0; k < size; k += stride) {
        const double v = static_cast<double>(Cb[k]);
        if (!isfinite(v)) return {cnt, NAN, NAN};
        max_abs = fmax(max_abs, fabs(v - ref));
    }
    if (!isfinite(max_abs)) return {cnt, NAN, NAN};
    if (max_abs == 0.0) return {cnt, 0.0, 0.0};
    const double inv_scale = 1.0 / max_abs;
    double ss1 = 0.0;
    for (int64_t k = k0; k < size; k += stride) {
        ss1 += (static_cast<double>(Cb[k]) - ref) * inv_scale;
    }
    const double md_s = ss1 / cnt;
    double c1 = 0.0;
    double c2 = 0.0;
    for (int64_t k = k0; k < size; k += stride) {
        const double ds2 =
            (static_cast<double>(Cb[k]) - ref) * inv_scale - md_s;
        c1 += ds2;
        c2 = fma(ds2, ds2, c2);
    }
    const double md2_s = c1 / cnt;
    const double var2_s = fmax(0.0, c2 / cnt - md2_s * md2_s);
    return {cnt, (md_s + md2_s) * max_abs, max_abs * sqrt(var2_s)};
}

__device__ __forceinline__ Welford welford_merge(Welford a, Welford b) {
    if (b.count == 0.0) return a;
    if (a.count == 0.0) return b;
    const double n = a.count + b.count;
    if (!isfinite(a.mean) || !isfinite(a.std) || !isfinite(b.mean) ||
        !isfinite(b.std)) {
        return {n, NAN, NAN};
    }
    const double wa = a.count / n;
    const double wb = b.count / n;
    const double d = b.mean - a.mean;
    if (!isfinite(d)) return {n, NAN, NAN};
    const double scale = fmax(fmax(a.std, b.std), fabs(d));
    double out_std = 0.0;
    if (scale > 0.0) {
        const double inv = 1.0 / scale;
        const double sa = a.std * inv;
        const double sb = b.std * inv;
        const double sd = d * inv;
        out_std =
            scale *
            sqrt(fmax(0.0, wa * sa * sa + wb * sb * sb + (wa * wb) * sd * sd));
    }
    return {n, a.mean + d * wb, out_std};
}

__device__ __forceinline__ Welford warp_reduce_welford(Welford s) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        Welford other;
        other.count = __shfl_down_sync(0xffffffff, s.count, offset);
        other.mean = __shfl_down_sync(0xffffffff, s.mean, offset);
        other.std = __shfl_down_sync(0xffffffff, s.std, offset);
        s = welford_merge(s, other);
    }
    return s;
}

template <int BLOCK>
__device__ __forceinline__ bool block_reduce_welford(Welford& s) {
    constexpr int nwarps = BLOCK / 32;
    s = warp_reduce_welford(s);
    __shared__ double sc[nwarps];
    __shared__ double sm[nwarps];
    __shared__ double ss[nwarps];
    if ((threadIdx.x & 31) == 0) {
        const int w = threadIdx.x >> 5;
        sc[w] = s.count;
        sm[w] = s.mean;
        ss[w] = s.std;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        if (threadIdx.x < nwarps) {
            s = {sc[threadIdx.x], sm[threadIdx.x], ss[threadIdx.x]};
        } else {
            s = {0.0, 0.0, 0.0};
        }
        s = warp_reduce_welford(s);
    }
    return threadIdx.x == 0;
}

template <typename T>
__device__ __forceinline__ void sk_write_auto_eps(Welford s, double ref,
                                                  int n_b, int m_b, T scale,
                                                  T floor, T* eps, T* log_a,
                                                  T* log_b, int* conv, int b) {
    // A non-finite ground cost makes only this pair's objective undefined.
    // Guard non-finite explicitly because CUDA fmax(NAN, floor) returns floor.
    T e;
    if (!isfinite(s.mean) || !isfinite(s.std)) {
        e = static_cast<T>(NAN);
    } else {
        const double std_val = (s.count > 0.0) ? fmax(s.std, 0.0) : 0.0;
        const T raw = static_cast<T>(static_cast<double>(scale) * std_val);
        if (!isfinite(raw)) {
            e = static_cast<T>(NAN);
        } else if (std_val == 0.0) {
            // For a constant finite cost matrix C == c, the Sinkhorn solution
            // is independent of eps > 0. Scale the floor only when |c| / floor
            // would overflow before the LSE shift.
            const double c = ref + s.mean;
            constexpr double c_thresh = std::is_same_v<T, float> ? 1e18 : 1e150;
            const T eff_floor =
                (isfinite(c) && fabs(c) > c_thresh)
                    ? fmax(floor, static_cast<T>(fabs(c) * 1e-6))
                    : floor;
            e = fmax(raw, eff_floor);
        } else {
            e = fmax(raw, floor);
        }
    }
    eps[b] = e;
    log_a[b] = -log(static_cast<T>(n_b > 0 ? n_b : 1));
    log_b[b] = -log(static_cast<T>(m_b > 0 ? m_b : 1));
    conv[b] = isfinite(e) ? 0 : 1;
}

// Mark rows with no NaN coordinates (one warp per row).
template <typename T>
__global__ void row_valid_kernel(const T* __restrict__ emb,
                                 bool* __restrict__ valid, int64_t n_rows,
                                 int64_t features) {
    const int64_t row = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    const T* row_ptr = emb + row * features;
    bool has_nan = false;
    for (int64_t d = lane; d < features; d += 32) {
        if (isnan(row_ptr[d])) has_nan = true;
    }
    const bool any_nan = __any_sync(0xffffffff, has_nan);
    if (lane == 0) valid[row] = !any_nan;
}

// Center, scale by 2^exponent, convert to __half, compute exact half row norms,
// and check float16 range for valid rows (one warp per row, zero 64-bit div).
template <typename T>
__global__ void scale_half_inputs_kernel(
    const T* __restrict__ emb, const T* __restrict__ center,
    const bool* __restrict__ valid, int exponent, __half* __restrict__ emb_half,
    float* __restrict__ row_norms, int* __restrict__ overflow, int64_t n_rows,
    int64_t features) {
    const int64_t row = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    bool is_valid = false;
    if (lane == 0) is_valid = valid[row];
    is_valid = __shfl_sync(0xffffffff, is_valid, 0);

    const T* src = emb + row * features;
    __half* dst = emb_half + row * features;
    float norm_acc = 0.f;
    bool bad_range = false;
    for (int64_t d = lane; d < features; d += 32) {
        const float value =
            static_cast<float>(ldexp(src[d] - center[d], exponent));
        if (is_valid && !(fabsf(value) <= 65504.f)) bad_range = true;
        const __half h = __float2half_rn(value);
        dst[d] = h;
        const float hf = __half2float(h);
        norm_acc += hf * hf;
    }
    norm_acc = warp_reduce_sum(norm_acc);
    const bool any_bad = __any_sync(0xffffffff, bad_range);
    if (lane == 0) {
        row_norms[row] = norm_acc;
        if (any_bad) atomicExch(overflow, 1);
    }
}

// Fused ragged layout construction: one block per pair fills cidx_l, cidx_r,
// tile_pair, tile_i0, tile_j0 with O(1) indexing.
template <int BLOCK>
__global__ void build_layout_kernel(
    const int* __restrict__ cat_offsets, const int* __restrict__ cell_indices,
    const int* __restrict__ rows_grp, const int* __restrict__ cols_grp,
    const int* __restrict__ n, const int* __restrict__ m,
    const int64_t* __restrict__ f_off, const int64_t* __restrict__ g_off,
    const int64_t* __restrict__ tile_off, const int* __restrict__ ntn,
    const int* __restrict__ ntm, const int64_t* __restrict__ loc_r,
    const int64_t* __restrict__ loc_c, int* __restrict__ cidx_l,
    int* __restrict__ cidx_r, int* __restrict__ tile_pair,
    int* __restrict__ tile_i0, int* __restrict__ tile_j0, int cost_tile) {
    const int b = blockIdx.x;
    const int n_b = n[b], m_b = m[b];
    const int64_t fo = f_off[b], go = g_off[b];
    const int64_t off_r = cat_offsets[rows_grp[b]];
    const int64_t off_c = cat_offsets[cols_grp[b]];

    for (int64_t i = threadIdx.x; i < n_b; i += BLOCK) {
        const int64_t pos = loc_r ? (loc_r[fo + i] % n_b) : i;
        cidx_l[fo + i] = cell_indices[off_r + pos];
    }
    for (int64_t j = threadIdx.x; j < m_b; j += BLOCK) {
        const int64_t pos = loc_c ? (loc_c[go + j] % m_b) : j;
        cidx_r[go + j] = cell_indices[off_c + pos];
    }
    const int64_t ntm_b = ntm[b];
    const int64_t n_tiles = (int64_t)ntn[b] * ntm_b;
    const int64_t to = tile_off[b];
    for (int64_t t = threadIdx.x; t < n_tiles; t += BLOCK) {
        const int64_t ti = t / ntm_b;
        const int64_t tj = t - ti * ntm_b;
        tile_pair[to + t] = b;
        tile_i0[to + t] = static_cast<int>(ti * cost_tile);
        tile_j0[to + t] = static_cast<int>(tj * cost_tile);
    }
}

// Safe exp(v - ref) when ref is +-inf (avoids (+-inf) - (+-inf) = NaN).
template <typename T>
__device__ __forceinline__ T sk_exp_diff(T v, T ref) {
    if (v == ref && !isfinite(ref)) return (ref > T(0)) ? ref : T(0);
    return sk_exp<T>(v - ref);
}

// Update one running (max, sum) log-sum-exp state with a new term ``v``.
template <typename T>
__device__ __forceinline__ void lse_acc(T v, T& rmax, T& rsum) {
    if (v == sk_neg<T>()) return;
    if (v > rmax) {
        rsum = rsum * sk_exp<T>(rmax - v) + T(1);
        rmax = v;
    } else {
        rsum += sk_exp<T>(v - rmax);
    }
}

// Update one running (max, sum) log-sum-exp state with four terms.
template <typename T>
__device__ __forceinline__ void lse_acc4(T v0, T v1, T v2, T v3, T& rmax,
                                         T& rsum) {
    if constexpr (std::is_same_v<T, float>) {
        const T nmax = fmax(fmax(rmax, fmax(v0, v1)), fmax(v2, v3));
        const T shift = (nmax == sk_neg<T>()) ? T(0) : nmax;
        rsum = rsum * sk_exp<T>(rmax - shift) + sk_exp<T>(v0 - shift) +
               sk_exp<T>(v1 - shift) + sk_exp<T>(v2 - shift) +
               sk_exp<T>(v3 - shift);
        rmax = nmax;
    } else {
        const T m4 = fmax(fmax(v0, v1), fmax(v2, v3));
        if (m4 == sk_neg<T>()) {
            if (isnan(v0) || isnan(v1) || isnan(v2) || isnan(v3)) {
                rsum = NAN;
            }
            return;
        }
        if (m4 > rmax) {
            if (rsum > T(0)) {
                rsum *= sk_exp<T>(rmax - m4);
            }
            rmax = m4;
        }
        rsum += sk_exp<T>(v0 - rmax) + sk_exp<T>(v1 - rmax) +
                sk_exp<T>(v2 - rmax) + sk_exp<T>(v3 - rmax);
    }
}

// Normalize lane sums to the warp maximum, then sum into lane zero.
template <typename T>
__device__ __forceinline__ void warp_lse(T& rmax, T& rsum) {
    const T warp_max = warp_reduce_max(rmax);
    if (rsum > T(0) && rmax != warp_max) {
        rsum *= sk_exp<T>(rmax - warp_max);
    }
    rmax = warp_max;
    rsum = warp_reduce_sum(rsum);
}

template <typename T>
__device__ __forceinline__ T sk_lse(T rmax, T rsum) {
    return (rsum == T(0)) ? sk_neg<T>() : sk_log<T>(rsum) + rmax;
}

template <typename T>
__device__ __forceinline__ void sk_track_change(T v, T vp, T& change, T& scale,
                                                bool& any_nan) {
    if (!isfinite(v) || !isfinite(vp) || !isfinite(v - vp)) any_nan = true;
    change = fmax(change, fabs(v - vp));
    scale = fmax(scale, fabs(v));
}

template <typename T>
__device__ __forceinline__ void sk_update_potential_checked(
    T& slot, T rmax, T rsum, T log_marg, T omega, bool do_check, T& t_change,
    T& t_scale, bool& any_nan) {
    const T new_val = log_marg - sk_lse<T>(rmax, rsum);
    const T old_val = slot;
    const T upd =
        (omega == T(1)) ? new_val : (T(1) - omega) * old_val + omega * new_val;
    slot = upd;
    if (do_check) sk_track_change<T>(upd, old_val, t_change, t_scale, any_nan);
}

template <typename T>
__device__ __forceinline__ void sk_update_potential_global(T* vec, T* prev,
                                                           int64_t idx, T rmax,
                                                           T rsum, T log_marg,
                                                           T out_s, T omega) {
    const T new_val =
        out_s * (sk_log_scale<T>(log_marg) - sk_lse<T>(rmax, rsum));
    if (prev) prev[idx] = vec[idx];
    vec[idx] =
        (omega == T(1)) ? new_val : (T(1) - omega) * vec[idx] + omega * new_val;
}

template <int N>
struct IntConst {
    __device__ __forceinline__ constexpr operator int() const {
        return N;
    }
};

template <typename T, int COLS, int FIXED_K = 0>
__device__ __forceinline__ void sk_combine_lse_col(const T (*smax)[COLS],
                                                   const T (*ssum)[COLS],
                                                   int base, int count, int col,
                                                   T& mx, T& sm) {
    auto run = [&](auto n_iters) {
        mx = smax[base][col];
#pragma unroll
        for (int k = 1; k < n_iters; ++k) mx = fmax(mx, smax[base + k][col]);
        sm = T(0);
#pragma unroll
        for (int k = 0; k < n_iters; ++k) {
            const T s = ssum[base + k][col];
            if (s > T(0)) {
                const T mk = smax[base + k][col];
                sm += (mk == mx) ? s : s * sk_exp<T>(mk - mx);
            } else if (isnan(s)) {
                sm = s;
            }
        }
    };
    if constexpr (FIXED_K > 0) {
        run(IntConst<FIXED_K>{});
    } else {
        run(count);
    }
}

template <typename T, bool PRE_SCALED, int FIXED_STRIDE = 0>
__device__ __forceinline__ void sk_lse_col_strided(const T* __restrict__ Cb,
                                                   const T* __restrict__ f_vec,
                                                   int n_b, int m_b, int col,
                                                   int start, int stride_arg,
                                                   T scale, T& rmax, T& rsum) {
    rmax = sk_neg<T>();
    rsum = T(0);
    auto term = [&](int64_t row) -> T {
        const T c = Cb[row * m_b + col];
        if constexpr (PRE_SCALED) {
            return fma(c, scale, f_vec[row]);
        } else {
            return (f_vec[row] - c) * scale;
        }
    };
    auto run = [&](auto step) {
        const int64_t s = static_cast<int64_t>(step);
        int64_t i = start;
        for (; i + 3 * s < n_b; i += 4 * s) {
            lse_acc4<T>(term(i), term(i + s), term(i + 2 * s), term(i + 3 * s),
                        rmax, rsum);
        }
        for (; i < n_b; i += s) {
            lse_acc<T>(term(i), rmax, rsum);
        }
    };
    if constexpr (FIXED_STRIDE > 0) {
        run(IntConst<FIXED_STRIDE>{});
    } else {
        run(stride_arg);
    }
}

template <typename T, int K, int NWARPS>
__device__ __forceinline__ void sk_warp_f_reg_cached(
    const T* __restrict__ C, const T* __restrict__ g_s, T* __restrict__ f_s,
    int n_b, int m_b, int warp, int lane, T neg_inv_s, T log_a_val, T omega,
    bool do_check, T& t_change, T& t_scale, bool& any_nan) {
    for (int i = warp; i < n_b; i += NWARPS) {
        const T* Ci = C + (int64_t)i * m_b;
        T vals[K];
        T rmax = sk_neg<T>();
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const int j = lane + k * 32;
            const T v = (j < m_b) ? fma(Ci[j], neg_inv_s, g_s[j]) : sk_neg<T>();
            vals[k] = v;
            rmax = fmax(rmax, v);
        }
        rmax = warp_reduce_max(rmax);
        T rsum = T(0);
        if (isfinite(rmax)) {
#pragma unroll
            for (int k = 0; k < K; ++k) {
                if (lane + k * 32 < m_b) rsum += sk_exp<T>(vals[k] - rmax);
            }
        } else {
#pragma unroll
            for (int k = 0; k < K; ++k) {
                if (lane + k * 32 < m_b) rsum += sk_exp_diff<T>(vals[k], rmax);
            }
        }
        rsum = warp_reduce_sum(rsum);
        if (lane == 0) {
            sk_update_potential_checked<T>(f_s[i], rmax, rsum, log_a_val, omega,
                                           do_check, t_change, t_scale,
                                           any_nan);
        }
    }
}

template <typename T, int NWARPS>
__device__ __forceinline__ bool sk_block_check_converged(
    T t_change, T t_scale, bool any_nan, T out_s, T tol, int tid, int warp,
    int lane, T (&s_chg)[NWARPS], T (&s_scl)[NWARPS], int& s_done,
    int* __restrict__ conv, int b) {
    const int block_nan = __syncthreads_or(any_nan ? 1 : 0);
    t_change = warp_reduce_max(t_change);
    t_scale = warp_reduce_max(t_scale);
    if (lane == 0) {
        s_chg[warp] = t_change;
        s_scl[warp] = t_scale;
    }
    __syncthreads();
    if (tid == 0) {
        T c = s_chg[0], s = s_scl[0];
#pragma unroll
        for (int w = 1; w < NWARPS; ++w) {
            c = fmax(c, s_chg[w]);
            s = fmax(s, s_scl[w]);
        }
        const T sc = out_s * c;
        const T ss = out_s * s;
        const int done = (!block_nan && isfinite(sc) && isfinite(ss) &&
                          sc / (ss + T(1)) < tol)
                             ? 1
                             : 0;
        s_done = done;
        if (done) conv[b] = 1;
    }
    __syncthreads();
    return s_done != 0;
}

// eps[b] = scale * std(C) over pair b's contiguous cost block; floored.
// Also initializes log_a[b], log_b[b], and conv[b].
template <typename T, int BLOCK>
__global__ void auto_eps_kernel(const T* __restrict__ cost,
                                const int64_t* __restrict__ cost_off,
                                const int* __restrict__ n,
                                const int* __restrict__ m, T scale, T floor,
                                T* __restrict__ eps, T* __restrict__ log_a,
                                T* __restrict__ log_b, int* __restrict__ conv) {
    const int b = blockIdx.x;
    const T* Cb = cost + cost_off[b];
    const int n_b = n[b], m_b = m[b];
    const int64_t size = (int64_t)n_b * m_b;
    double ref = (size > 0) ? static_cast<double>(Cb[0]) : 0.0;
    if (!isfinite(ref)) ref = 0.0;
    Welford s = welford_from_strided<T>(Cb, size, threadIdx.x, BLOCK, ref);
    if (block_reduce_welford<BLOCK>(s)) {
        sk_write_auto_eps<T>(s, ref, n_b, m_b, scale, floor, eps, log_a, log_b,
                             conv, b);
    }
}

// Multi-block auto_eps for low-B / large-cost batches (deterministic Chan
// Welford summaries, zero atomicAdd).
template <typename T, int BLOCK>
__global__ void auto_eps_partial_kernel(const T* __restrict__ cost,
                                        const int64_t* __restrict__ cost_off,
                                        const int* __restrict__ n,
                                        const int* __restrict__ m,
                                        int blocks_per_pair,
                                        double* __restrict__ partials) {
    const int b = blockIdx.x;
    const int sub = blockIdx.y;
    const T* Cb = cost + cost_off[b];
    const int64_t size = (int64_t)n[b] * m[b];
    double ref = (size > 0) ? static_cast<double>(Cb[0]) : 0.0;
    if (!isfinite(ref)) ref = 0.0;
    const int64_t stride = (int64_t)blocks_per_pair * BLOCK;
    Welford s = welford_from_strided<T>(
        Cb, size, (int64_t)sub * BLOCK + threadIdx.x, stride, ref);
    if (block_reduce_welford<BLOCK>(s)) {
        const int64_t slot = ((int64_t)b * blocks_per_pair + sub) * 3;
        partials[slot] = s.count;
        partials[slot + 1] = s.mean;
        partials[slot + 2] = s.std;
    }
}

template <typename T>
__global__ void auto_eps_finalize_kernel(
    const T* __restrict__ cost, const int64_t* __restrict__ cost_off,
    const double* __restrict__ partials, const int* __restrict__ n,
    const int* __restrict__ m, int blocks_per_pair, T scale, T floor,
    T* __restrict__ eps, T* __restrict__ log_a, T* __restrict__ log_b,
    int* __restrict__ conv, int B) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int n_b = n[b], m_b = m[b];
    const int64_t size = (int64_t)n_b * m_b;
    double ref = (size > 0) ? static_cast<double>(cost[cost_off[b]]) : 0.0;
    if (!isfinite(ref)) ref = 0.0;
    const double* base = partials + (int64_t)b * blocks_per_pair * 3;
    Welford acc = {0.0, 0.0, 0.0};
    for (int sub = 0; sub < blocks_per_pair; ++sub) {
        const Welford part = {base[3 * sub], base[3 * sub + 1],
                              base[3 * sub + 2]};
        acc = welford_merge(acc, part);
    }
    sk_write_auto_eps<T>(acc, ref, n_b, m_b, scale, floor, eps, log_a, log_b,
                         conv, b);
}

// Tier 1: Persistent L2-resident block-per-pair solver (f & g in SMEM).
template <typename T, int BLOCK>
__global__ void sinkhorn_block_fg_kernel(
    const int* __restrict__ pair_ids, int num_pairs, int* __restrict__ counter,
    const T* __restrict__ cost, const int64_t* __restrict__ cost_off,
    const int* __restrict__ n, const int* __restrict__ m, T* __restrict__ f,
    const int64_t* __restrict__ f_off, T* __restrict__ g,
    const int64_t* __restrict__ g_off, const T* __restrict__ eps,
    const T* __restrict__ log_a, const T* __restrict__ log_b,
    int* __restrict__ conv, int steps, int check_every, T tol, T omega) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int nwarps = BLOCK / 32;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ T s_max[nwarps][32];
    __shared__ T s_sum[nwarps][32];
    __shared__ T s_chg[nwarps];
    __shared__ T s_scl[nwarps];
    __shared__ int s_done;
    __shared__ int s_idx;
    __shared__ int s_skip;

    while (true) {
        if (tid == 0) s_idx = atomicAdd(counter, 1);
        __syncthreads();
        const int idx = s_idx;
        if (idx >= num_pairs) break;

        const int b = pair_ids[idx];
        const int n_b = n[b], m_b = m[b];
        const T eps_b = eps[b];
        if (tid == 0) {
            const bool bad_eps = !isfinite(eps_b) || eps_b <= T(0);
            if (bad_eps) conv[b] = 1;
            s_skip = (conv[b] != 0 || n_b <= 0 || m_b <= 0 || bad_eps) ? 1 : 0;
        }
        __syncthreads();
        if (s_skip) continue;

        const T inv_s = sk_inv_scale<T>(eps_b);
        const T neg_inv_s = -inv_s;
        const T out_s = sk_out_scale<T>(eps_b);
        const T log_a_val = sk_log_scale<T>(log_a[b]);
        const T log_b_val = sk_log_scale<T>(log_b[b]);

        T* f_s = reinterpret_cast<T*>(smem_raw);
        T* g_s = f_s + n_b;

        const T* Cb = cost + cost_off[b];
        T* fb = f + f_off[b];
        T* gb = g + g_off[b];

        for (int i = tid; i < n_b; i += BLOCK) f_s[i] = fb[i] * inv_s;
        for (int j = tid; j < m_b; j += BLOCK) g_s[j] = gb[j] * inv_s;
        __syncthreads();

        const int col_tiles = (m_b + 31) >> 5;
        const bool coop_g = (col_tiles <= nwarps);
        const int wpt = coop_g ? (nwarps / col_tiles) : 1;
        const int my_tile = coop_g ? (warp / wpt) : 0;
        const int my_sub = coop_g ? (warp - my_tile * wpt) : 0;
        const int my_j = (my_tile << 5) + lane;

        for (int it = 0; it < steps; ++it) {
            const bool do_check =
                ((it + 1) % check_every == 0) || (it + 1 == steps);
            T t_change = T(0), t_scale = T(0);
            bool any_nan = false;

            // g-update: coalesced across columns, 4-way unrolled online LSE.
            if (coop_g) {
                if (my_tile < col_tiles && my_j < m_b) {
                    T rmax, rsum;
                    sk_lse_col_strided<T, true>(Cb, f_s, n_b, m_b, my_j, my_sub,
                                                wpt, neg_inv_s, rmax, rsum);
                    if (wpt == 1) {
                        sk_update_potential_checked<T>(
                            g_s[my_j], rmax, rsum, log_b_val, omega, do_check,
                            t_change, t_scale, any_nan);
                    } else {
                        s_max[warp][lane] = rmax;
                        s_sum[warp][lane] = rsum;
                    }
                }
                if (wpt > 1) {
                    __syncthreads();
                    if (my_sub == 0 && my_tile < col_tiles && my_j < m_b) {
                        T mx, sm;
                        sk_combine_lse_col<T, 32>(s_max, s_sum, my_tile * wpt,
                                                  wpt, lane, mx, sm);
                        sk_update_potential_checked<T>(
                            g_s[my_j], mx, sm, log_b_val, omega, do_check,
                            t_change, t_scale, any_nan);
                    }
                }
            } else {
                for (int j0 = 0; j0 < m_b; j0 += BLOCK) {
                    const int j = j0 + tid;
                    if (j < m_b) {
                        T rmax, rsum;
                        sk_lse_col_strided<T, true, 1>(
                            Cb, f_s, n_b, m_b, j, 0, 1, neg_inv_s, rmax, rsum);
                        sk_update_potential_checked<T>(
                            g_s[j], rmax, rsum, log_b_val, omega, do_check,
                            t_change, t_scale, any_nan);
                    }
                }
            }
            __syncthreads();

            // f-update: one warp per row, compile-time unrolled register cache
            // (zero local-memory spills) for m_b <= 256 and <= 384 (float).
            if (m_b <= 256) {
                sk_warp_f_reg_cached<T, 8, nwarps>(
                    Cb, g_s, f_s, n_b, m_b, warp, lane, neg_inv_s, log_a_val,
                    omega, do_check, t_change, t_scale, any_nan);
            } else if (std::is_same_v<T, float> && m_b <= 384) {
                sk_warp_f_reg_cached<T, 12, nwarps>(
                    Cb, g_s, f_s, n_b, m_b, warp, lane, neg_inv_s, log_a_val,
                    omega, do_check, t_change, t_scale, any_nan);
            } else {
                for (int i = warp; i < n_b; i += nwarps) {
                    const T* Cbi = Cb + (int64_t)i * m_b;
                    T rmax = sk_neg<T>(), rsum = T(0);
                    int j = lane;
                    for (; j + 96 < m_b; j += 128) {
                        lse_acc4<T>(fma(Cbi[j], neg_inv_s, g_s[j]),
                                    fma(Cbi[j + 32], neg_inv_s, g_s[j + 32]),
                                    fma(Cbi[j + 64], neg_inv_s, g_s[j + 64]),
                                    fma(Cbi[j + 96], neg_inv_s, g_s[j + 96]),
                                    rmax, rsum);
                    }
                    for (; j < m_b; j += 32) {
                        lse_acc<T>(fma(Cbi[j], neg_inv_s, g_s[j]), rmax, rsum);
                    }
                    warp_lse(rmax, rsum);
                    if (lane == 0) {
                        sk_update_potential_checked<T>(
                            f_s[i], rmax, rsum, log_a_val, omega, do_check,
                            t_change, t_scale, any_nan);
                    }
                }
            }
            __syncthreads();

            if (do_check && sk_block_check_converged<T, nwarps>(
                                t_change, t_scale, any_nan, out_s, tol, tid,
                                warp, lane, s_chg, s_scl, s_done, conv, b)) {
                break;
            }
        }

        for (int i = tid; i < n_b; i += BLOCK) fb[i] = f_s[i] * out_s;
        for (int j = tid; j < m_b; j += BLOCK) gb[j] = g_s[j] * out_s;
        __syncthreads();
    }
}

// Tier 2 g-update: 2D coalesced COL_TILE x ROW_THREADS over active column
// tiles.
template <typename T, int COL_TILE, int ROW_THREADS>
__global__ void update_g_2d_kernel(
    const T* __restrict__ cost, const int64_t* __restrict__ cost_off,
    const int* __restrict__ n, const int* __restrict__ m,
    const T* __restrict__ f, const int64_t* __restrict__ f_off,
    T* __restrict__ g, const int64_t* __restrict__ g_off,
    const int* __restrict__ tile_pair, const int* __restrict__ tile_j0,
    const T* __restrict__ eps, const T* __restrict__ log_b,
    const int* __restrict__ conv, T omega, T* __restrict__ g_prev) {
    const int t = blockIdx.x;
    const int b = tile_pair[t];
    if (conv[b]) return;
    const int j = tile_j0[t] + (threadIdx.x % COL_TILE);
    const int ty = threadIdx.x / COL_TILE;
    const int tx = threadIdx.x % COL_TILE;
    const int n_b = n[b], m_b = m[b];
    const T* Cb = cost + cost_off[b];
    const T* fb = f + f_off[b];
    const T eps_b = eps[b];
    const T inv_s = sk_inv_scale<T>(eps_b);
    const T out_s = sk_out_scale<T>(eps_b);

    T rmax = sk_neg<T>(), rsum = T(0);
    if (j < m_b) {
        sk_lse_col_strided<T, false, ROW_THREADS>(
            Cb, fb, n_b, m_b, j, ty, ROW_THREADS, inv_s, rmax, rsum);
    }

    __shared__ T smax[ROW_THREADS][COL_TILE];
    __shared__ T ssum[ROW_THREADS][COL_TILE];
    smax[ty][tx] = rmax;
    ssum[ty][tx] = rsum;
    __syncthreads();

    if (ty == 0 && j < m_b) {
        T mx, sm;
        sk_combine_lse_col<T, COL_TILE, ROW_THREADS>(smax, ssum, 0, ROW_THREADS,
                                                     tx, mx, sm);
        sk_update_potential_global<T>(g, g_prev, g_off[b] + j, mx, sm, log_b[b],
                                      out_s, omega);
    }
}

// Tier 2 f-update over active rows (register-cached for m_b <= 8*ROW_THREADS).
template <typename T, int ROW_THREADS>
__global__ void update_f_compacted_kernel(
    const T* __restrict__ cost, const int64_t* __restrict__ cost_off,
    const int* __restrict__ m, const T* __restrict__ g,
    const int64_t* __restrict__ g_off, T* __restrict__ f,
    const int64_t* __restrict__ f_off, const int* __restrict__ row_pair,
    const int* __restrict__ row_idx, const T* __restrict__ eps,
    const T* __restrict__ log_a, const int* __restrict__ conv, T omega,
    int64_t n_rows, T* __restrict__ f_prev) {
    const int64_t slot =
        ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) / ROW_THREADS;
    if (slot >= n_rows) return;
    const int b = row_pair[slot];
    if (conv[b]) return;
    const int i = row_idx[slot];
    const int m_b = m[b];
    const T* Cbi = cost + cost_off[b] + (int64_t)i * m_b;
    const T* gb = g + g_off[b];
    const T eps_b = eps[b];
    const T inv_s = sk_inv_scale<T>(eps_b);
    const T out_s = sk_out_scale<T>(eps_b);
    const int lane = threadIdx.x % ROW_THREADS;

    if (m_b <= 8 * ROW_THREADS) {
        T vals[8];
        T rmax = sk_neg<T>();
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int j = lane + k * ROW_THREADS;
            const T v = (j < m_b) ? (gb[j] - Cbi[j]) * inv_s : sk_neg<T>();
            vals[k] = v;
            rmax = fmax(rmax, v);
        }
        rmax = warp_reduce_max(rmax);

        T bmax = rmax;
        if constexpr (ROW_THREADS > 32) {
            constexpr int nwarps = ROW_THREADS / 32;
            __shared__ T wmax[nwarps];
            if ((lane & 31) == 0) wmax[lane >> 5] = rmax;
            __syncthreads();
            bmax = wmax[0];
#pragma unroll
            for (int w = 1; w < nwarps; ++w) bmax = fmax(bmax, wmax[w]);
        }

        T rsum = T(0);
        if (isfinite(bmax)) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (lane + k * ROW_THREADS < m_b)
                    rsum += sk_exp<T>(vals[k] - bmax);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (lane + k * ROW_THREADS < m_b)
                    rsum += sk_exp_diff<T>(vals[k], bmax);
            }
        }
        rsum = warp_reduce_sum(rsum);

        T bsum = rsum;
        if constexpr (ROW_THREADS > 32) {
            constexpr int nwarps = ROW_THREADS / 32;
            __shared__ T wsum[nwarps];
            if ((lane & 31) == 0) wsum[lane >> 5] = rsum;
            __syncthreads();
            if (lane == 0) {
                bsum = T(0);
#pragma unroll
                for (int w = 0; w < nwarps; ++w) bsum += wsum[w];
            }
        }
        if (lane == 0) {
            sk_update_potential_global<T>(f, f_prev, f_off[b] + i, bmax, bsum,
                                          log_a[b], out_s, omega);
        }
        return;
    }

    T rmax = sk_neg<T>(), rsum = T(0);
    int64_t j = lane;
    constexpr int64_t row_stride = ROW_THREADS;
    constexpr int64_t step4 = 4 * row_stride;
    for (; j + 3 * row_stride < m_b; j += step4) {
        const int64_t j1 = j + row_stride;
        const int64_t j2 = j + 2 * row_stride;
        const int64_t j3 = j + 3 * row_stride;
        lse_acc4<T>((gb[j] - Cbi[j]) * inv_s, (gb[j1] - Cbi[j1]) * inv_s,
                    (gb[j2] - Cbi[j2]) * inv_s, (gb[j3] - Cbi[j3]) * inv_s,
                    rmax, rsum);
    }
    for (; j < m_b; j += row_stride) {
        lse_acc<T>((gb[j] - Cbi[j]) * inv_s, rmax, rsum);
    }

    warp_lse(rmax, rsum);
    if constexpr (ROW_THREADS > 32) {
        constexpr int nwarps = ROW_THREADS / 32;
        __shared__ T wmax[nwarps], wsum[nwarps];
        if ((lane & 31) == 0) {
            wmax[lane >> 5] = rmax;
            wsum[lane >> 5] = rsum;
        }
        __syncthreads();
        if (lane >= 32) return;
        rmax = lane < nwarps ? wmax[lane] : sk_neg<T>();
        rsum = lane < nwarps ? wsum[lane] : T(0);
        warp_lse(rmax, rsum);
    }
    if (lane == 0) {
        sk_update_potential_global<T>(f, f_prev, f_off[b] + i, rmax, rsum,
                                      log_a[b], out_s, omega);
    }
}

// Per-pair convergence over compacted active pairs (NaN/Inf-safe).
template <typename T, int BLOCK>
__global__ void converged_compacted_kernel(
    const int* __restrict__ pair_ids, const T* __restrict__ f,
    const T* __restrict__ f_prev, const int64_t* __restrict__ f_off,
    const int* __restrict__ n, const T* __restrict__ g,
    const T* __restrict__ g_prev, const int64_t* __restrict__ g_off,
    const int* __restrict__ m, T tol, int* __restrict__ conv) {
    const int b = pair_ids[blockIdx.x];
    if (conv[b]) return;
    const int n_b = n[b], m_b = m[b];
    const T* fb = f + f_off[b];
    const T* fp = f_prev + f_off[b];
    const T* gb = g + g_off[b];
    const T* gp = g_prev + g_off[b];
    T change = 0, scale = 0;
    bool any_nan = false;
    for (int64_t i = threadIdx.x; i < n_b; i += BLOCK) {
        sk_track_change<T>(fb[i], fp[i], change, scale, any_nan);
    }
    for (int64_t j = threadIdx.x; j < m_b; j += BLOCK) {
        sk_track_change<T>(gb[j], gp[j], change, scale, any_nan);
    }
    constexpr int nwarps = BLOCK / 32;
    __shared__ T sc[nwarps], ss[nwarps];
    __shared__ int s_done;
    sk_block_check_converged<T, nwarps>(
        change, scale, any_nan, T(1), tol, threadIdx.x, threadIdx.x >> 5,
        threadIdx.x & 31, sc, ss, s_done, conv, b);
}

// Deterministic float64-accumulated reg_ot_cost finalization (one block/pair).
template <typename T, int BLOCK>
__global__ void finalize_kernel(
    const T* __restrict__ f, const int64_t* __restrict__ f_off,
    const int* __restrict__ n, const T* __restrict__ g,
    const int64_t* __restrict__ g_off, const int* __restrict__ m,
    const T* __restrict__ eps, T* __restrict__ reg) {
    const int b = blockIdx.x;
    const int n_b = n[b], m_b = m[b];
    const T* fb = f + f_off[b];
    const T* gb = g + g_off[b];
    const double na = static_cast<double>(n_b > 0 ? n_b : 1);
    const double nb = static_cast<double>(m_b > 0 ? m_b : 1);
    const double inv_na = 1.0 / na;
    const double inv_nb = 1.0 / nb;
    double sf = 0.0, sg = 0.0;
    for (int64_t i = threadIdx.x; i < n_b; i += BLOCK)
        sf += static_cast<double>(fb[i]) * inv_na;
    for (int64_t j = threadIdx.x; j < m_b; j += BLOCK)
        sg += static_cast<double>(gb[j]) * inv_nb;
    if (block_reduce_sum2<double, BLOCK>(sf, sg)) {
        const double e = static_cast<double>(eps[b]);
        reg[b] = static_cast<T>(sf + sg + e * (log(na) + log(nb)));
    }
}

template <typename T, int K_TILE>
__device__ __forceinline__ void cost64_accum_step(const T (&Xs)[K_TILE][65],
                                                  const T (&Ys)[K_TILE][65],
                                                  int k, int ty, int tx,
                                                  T (&acc)[4][4]) {
    T xv[4], yv[4];
#pragma unroll
    for (int a = 0; a < 4; ++a) xv[a] = Xs[k][ty + a * 16];
#pragma unroll
    for (int b_i = 0; b_i < 4; ++b_i) yv[b_i] = Ys[k][tx + b_i * 16];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
#pragma unroll
        for (int b_i = 0; b_i < 4; ++b_i) {
            const T diff = xv[a] - yv[b_i];
            acc[a][b_i] += diff * diff;
        }
    }
}

// Register-blocked 64x64 squared-Euclidean cost kernel (exact (x - y)^2, zero
// cancellation). 256 threads (16x16), each computes a 4x4 output sub-tile.
template <typename T, typename Out, int K_TILE>
__global__ void pairwise_cost_64_kernel(
    const T* __restrict__ emb, const int* __restrict__ cidx_l,
    const int64_t* __restrict__ f_off, const int* __restrict__ cidx_r,
    const int64_t* __restrict__ g_off, const int* __restrict__ n,
    const int* __restrict__ m, const int64_t* __restrict__ cost_off,
    const int* __restrict__ tile_pair, const int* __restrict__ tile_i0,
    const int* __restrict__ tile_j0, Out* __restrict__ cost, int D) {
    const int t = blockIdx.x;
    const int b = tile_pair[t];
    const int i0 = tile_i0[t];
    const int j0 = tile_j0[t];
    const int n_b = n[b], m_b = m[b];
    const int* cl = cidx_l + f_off[b];
    const int* cr = cidx_r + g_off[b];
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;

    __shared__ T Xs[K_TILE][65];
    __shared__ T Ys[K_TILE][65];
    __shared__ int cl_s[64];
    __shared__ int cr_s[64];

    if (tid < 64) {
        cl_s[tid] = cl[i0 + tid < n_b ? i0 + tid : n_b - 1];
        cr_s[tid] = cr[j0 + tid < m_b ? j0 + tid : m_b - 1];
    }
    __syncthreads();

    T acc[4][4] = {};
    const bool vec4 = std::is_same_v<T, float> && (D & 3) == 0 &&
                      ((reinterpret_cast<uintptr_t>(emb) & 15) == 0);

    for (int f0 = 0; f0 < D; f0 += K_TILE) {
        const int fcount = D - f0 < K_TILE ? D - f0 : K_TILE;
        if constexpr (std::is_same_v<T, float> && K_TILE == 32) {
            const int r_base = tid >> 3;
            const int c_base = (tid & 7) << 2;
            if (vec4 && fcount == 32) {
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int r = r_base + p * 32;
                    const float4 vx = *reinterpret_cast<const float4*>(
                        emb + (int64_t)cl_s[r] * D + f0 + c_base);
                    Xs[c_base + 0][r] = vx.x;
                    Xs[c_base + 1][r] = vx.y;
                    Xs[c_base + 2][r] = vx.z;
                    Xs[c_base + 3][r] = vx.w;
                    const float4 vy = *reinterpret_cast<const float4*>(
                        emb + (int64_t)cr_s[r] * D + f0 + c_base);
                    Ys[c_base + 0][r] = vy.x;
                    Ys[c_base + 1][r] = vy.y;
                    Ys[c_base + 2][r] = vy.z;
                    Ys[c_base + 3][r] = vy.w;
                }
            } else {
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int r = r_base + p * 32;
                    const T* xp = emb + (int64_t)cl_s[r] * D + f0;
                    const T* yp = emb + (int64_t)cr_s[r] * D + f0;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int c = c_base + q;
                        Xs[c][r] = c < fcount ? xp[c] : T(0);
                        Ys[c][r] = c < fcount ? yp[c] : T(0);
                    }
                }
            }
        } else {
            const int r_base = tid >> 4;
            const int c = tid & 15;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = r_base + p * 16;
                Xs[c][r] =
                    c < fcount ? emb[(int64_t)cl_s[r] * D + f0 + c] : T(0);
                Ys[c][r] =
                    c < fcount ? emb[(int64_t)cr_s[r] * D + f0 + c] : T(0);
            }
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < K_TILE; ++k) {
            cost64_accum_step<T, K_TILE>(Xs, Ys, k, ty, tx, acc);
        }
        __syncthreads();
    }

    Out* Cb = cost + cost_off[b];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        const int gi = i0 + ty + a * 16;
        if (gi < n_b) {
#pragma unroll
            for (int b_i = 0; b_i < 4; ++b_i) {
                const int gj = j0 + tx + b_i * 16;
                if (gj < m_b)
                    Cb[(int64_t)gi * m_b + gj] = static_cast<Out>(acc[a][b_i]);
            }
        }
    }
}

// 16x16 squared-Euclidean cost kernel for small pairs (fully utilized
// 256-thread parallel load across all 16 rows).
template <typename T, typename Out, int FEAT_TILE>
__global__ void pairwise_cost_16_kernel(
    const T* __restrict__ emb, const int* __restrict__ cidx_l,
    const int64_t* __restrict__ f_off, const int* __restrict__ cidx_r,
    const int64_t* __restrict__ g_off, const int* __restrict__ n,
    const int* __restrict__ m, const int64_t* __restrict__ cost_off,
    const int* __restrict__ tile_pair, const int* __restrict__ tile_i0,
    const int* __restrict__ tile_j0, Out* __restrict__ cost, int D) {
    const int t = blockIdx.x;
    const int b = tile_pair[t];
    const int i0 = tile_i0[t];
    const int j0 = tile_j0[t];
    const int n_b = n[b], m_b = m[b];
    const int* cl = cidx_l + f_off[b];
    const int* cr = cidx_r + g_off[b];
    const int tid = threadIdx.x;
    const int ti = tid >> 4;
    const int tj = tid & 15;
    constexpr int FS = FEAT_TILE + 1;

    __shared__ T Xs[16 * FS];
    __shared__ T Ys[16 * FS];
    __shared__ int cl_s[16];
    __shared__ int cr_s[16];
    if (tid < 16) {
        cl_s[tid] = cl[i0 + tid < n_b ? i0 + tid : n_b - 1];
        cr_s[tid] = cr[j0 + tid < m_b ? j0 + tid : m_b - 1];
    }
    __syncthreads();

    const int gi = i0 + ti, gj = j0 + tj;
    T s = T(0);
    for (int f0 = 0; f0 < D; f0 += FEAT_TILE) {
        const int fcount = D - f0 < FEAT_TILE ? D - f0 : FEAT_TILE;
        // All 256 threads load 16 rows in parallel (16 threads per row).
        for (int d = tj; d < fcount; d += 16) {
            Xs[ti * FS + d] = emb[(int64_t)cl_s[ti] * D + f0 + d];
            Ys[ti * FS + d] = emb[(int64_t)cr_s[ti] * D + f0 + d];
        }
        __syncthreads();
        if (gi < n_b && gj < m_b) {
            for (int d = 0; d < fcount; ++d) {
                const T diff = Xs[ti * FS + d] - Ys[tj * FS + d];
                s += diff * diff;
            }
        }
        __syncthreads();
    }
    if (gi < n_b && gj < m_b) {
        cost[cost_off[b] + (int64_t)gi * m_b + gj] = static_cast<Out>(s);
    }
}

template <typename T, typename Out>
__device__ __forceinline__ Out tc_finalize_dist(float norm, float xy,
                                                float min_val,
                                                const T* __restrict__ emb_orig,
                                                int row_l, int row_r, int D,
                                                int scale_exponent) {
    const float value = norm - 2.f * xy;
    if (value > fmaxf(0.05f * norm, min_val) && isfinite(value)) {
        return ldexp(static_cast<Out>(value), -2 * scale_exponent);
    }
    T exact = T(0);
    const T* xp = emb_orig + (int64_t)row_l * D;
    const T* yp = emb_orig + (int64_t)row_r * D;
    for (int d = 0; d < D; ++d) {
        const T diff = xp[d] - yp[d];
        exact += diff * diff;
    }
    return static_cast<Out>(exact);
}

// 64x64 WMMA FP16->FP32 cost kernel (4x2 warps), with exact fallback on
// cancellation, overflow, or near-subnormal values.
template <typename T, typename Out>
__global__ void pairwise_cost_tc64_kernel(
    const __half* __restrict__ emb_half, const float* __restrict__ row_norms,
    const T* __restrict__ emb_orig, const int* __restrict__ cidx_l,
    const int64_t* __restrict__ f_off, const int* __restrict__ cidx_r,
    const int64_t* __restrict__ g_off, const int* __restrict__ n,
    const int* __restrict__ m, const int64_t* __restrict__ cost_off,
    const int* __restrict__ tile_pair, const int* __restrict__ tile_i0,
    const int* __restrict__ tile_j0, Out* __restrict__ cost, int D,
    int scale_exponent) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    namespace wmma = nvcuda::wmma;
    const int t = blockIdx.x;
    const int b = tile_pair[t];
    const int i0 = tile_i0[t];
    const int j0 = tile_j0[t];
    const int n_b = n[b], m_b = m[b];
    const int* cl = cidx_l + f_off[b];
    const int* cr = cidx_r + g_off[b];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp >> 1;  // 0..3
    const int wn = warp & 1;   // 0..1

    constexpr int K_TILE = 64;
    constexpr int LD = K_TILE + 8;  // 72 halves = 144 bytes (16-byte aligned)

    alignas(32) __shared__ union {
        struct {
            __half A[64][LD];
            __half B[64][LD];
        } ab;
        float C[64][64];
    } smem;
    __shared__ int cl_s[64];
    __shared__ int cr_s[64];
    __shared__ float nx_s[64];
    __shared__ float ny_s[64];

    if (tid < 64) {
        const int rl = cl[i0 + tid < n_b ? i0 + tid : n_b - 1];
        const int rr = cr[j0 + tid < m_b ? j0 + tid : m_b - 1];
        cl_s[tid] = rl;
        cr_s[tid] = rr;
        nx_s[tid] = row_norms[rl];
        ny_s[tid] = row_norms[rr];
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dot0, dot1;
    wmma::fill_fragment(dot0, 0.f);
    wmma::fill_fragment(dot1, 0.f);

    const bool vec8 =
        (D & 7) == 0 && ((reinterpret_cast<uintptr_t>(emb_half) & 15) == 0);
    const int row0 = tid >> 3;       // 0..31
    const int col = (tid & 7) << 3;  // 0, 8, ..., 56

    for (int f0 = 0; f0 < D; f0 += K_TILE) {
        if (vec8 && f0 + K_TILE <= D) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = row0 + p * 32;
                *reinterpret_cast<int4*>(&smem.ab.A[r][col]) =
                    *reinterpret_cast<const int4*>(
                        emb_half + (int64_t)cl_s[r] * D + f0 + col);
                *reinterpret_cast<int4*>(&smem.ab.B[r][col]) =
                    *reinterpret_cast<const int4*>(
                        emb_half + (int64_t)cr_s[r] * D + f0 + col);
            }
        } else {
            const __half hzero = __float2half(0.f);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = row0 + p * 32;
                const __half* xp = emb_half + (int64_t)cl_s[r] * D + f0;
                const __half* yp = emb_half + (int64_t)cr_s[r] * D + f0;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int c = col + q;
                    smem.ab.A[r][c] = (f0 + c < D) ? xp[c] : hzero;
                    smem.ab.B[r][c] = (f0 + c < D) ? yp[c] : hzero;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < K_TILE; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>
                a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>
                b0, b1;
            wmma::load_matrix_sync(a, &smem.ab.A[wm * 16][k], LD);
            wmma::load_matrix_sync(b0, &smem.ab.B[wn * 32][k], LD);
            wmma::load_matrix_sync(b1, &smem.ab.B[wn * 32 + 16][k], LD);
            wmma::mma_sync(dot0, a, b0, dot0);
            wmma::mma_sync(dot1, a, b1, dot1);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&smem.C[wm * 16][wn * 32], dot0, 64,
                            wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.C[wm * 16][wn * 32 + 16], dot1, 64,
                            wmma::mem_row_major);
    __syncthreads();

    Out* Cb = cost + cost_off[b];
    const int lj = tid & 63;
    const float min_val = D * 0x1p-28f;
    for (int li = tid >> 6; li < 64; li += 4) {
        const int gi = i0 + li, gj = j0 + lj;
        if (gi < n_b && gj < m_b) {
            Cb[(int64_t)gi * m_b + gj] = tc_finalize_dist<T, Out>(
                nx_s[li] + ny_s[lj], smem.C[li][lj], min_val, emb_orig,
                cl_s[li], cr_s[lj], D, scale_exponent);
        }
    }
#endif
}

// 16x16 Tensor Core cost kernel for small pairs (8 warps split features).
template <typename T, typename Out>
__global__ void pairwise_cost_tc16_kernel(
    const __half* __restrict__ emb_half, const float* __restrict__ row_norms,
    const T* __restrict__ emb_orig, const int* __restrict__ cidx_l,
    const int64_t* __restrict__ f_off, const int* __restrict__ cidx_r,
    const int64_t* __restrict__ g_off, const int* __restrict__ n,
    const int* __restrict__ m, const int64_t* __restrict__ cost_off,
    const int* __restrict__ tile_pair, const int* __restrict__ tile_i0,
    const int* __restrict__ tile_j0, Out* __restrict__ cost, int D,
    int scale_exponent) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    namespace wmma = nvcuda::wmma;
    const int t = blockIdx.x;
    const int b = tile_pair[t];
    const int i0 = tile_i0[t];
    const int j0 = tile_j0[t];
    const int n_b = n[b], m_b = m[b];
    const int* cl = cidx_l + f_off[b];
    const int* cr = cidx_r + g_off[b];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    alignas(32) __shared__ float scratch[8 * 256];
    __shared__ int cl_s[16];
    __shared__ int cr_s[16];
    __shared__ float nx_s[16];
    __shared__ float ny_s[16];

    if (tid < 16) {
        const int rl = cl[i0 + tid < n_b ? i0 + tid : n_b - 1];
        const int rr = cr[j0 + tid < m_b ? j0 + tid : m_b - 1];
        cl_s[tid] = rl;
        cr_s[tid] = rr;
        nx_s[tid] = row_norms[rl];
        ny_s[tid] = row_norms[rr];
    }
    __syncthreads();

    float* tile = scratch + warp * 256;
    auto* operands = reinterpret_cast<__half*>(tile);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dot;
    wmma::fill_fragment(dot, 0.f);
    const __half hzero = __float2half(0.f);

    for (int k = 16 * warp; k < D; k += 128) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = 4 * r + (lane >> 3);
            const __half* xp = emb_half + (int64_t)cl_s[row] * D;
            const __half* yp = emb_half + (int64_t)cr_s[row] * D;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int d = k + 2 * (lane & 7) + h;
                operands[2 * (32 * r + lane) + h] = (d < D) ? xp[d] : hzero;
                operands[256 + 2 * (32 * r + lane) + h] =
                    (d < D) ? yp[d] : hzero;
            }
        }
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_f;
        wmma::load_matrix_sync(a, operands, 16);
        wmma::load_matrix_sync(b_f, operands + 256, 16);
        wmma::mma_sync(dot, a, b_f, dot);
        __syncwarp();
    }
    wmma::store_matrix_sync(tile, dot, 16, wmma::mem_row_major);
    __syncthreads();

    const int i = tid >> 4, j = tid & 15;
    const int gi = i0 + i, gj = j0 + j;
    if (gi >= n_b || gj >= m_b) return;
    float xy = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) xy += scratch[256 * w + tid];
    cost[cost_off[b] + (int64_t)gi * m_b + gj] =
        tc_finalize_dist<T, Out>(nx_s[i] + ny_s[j], xy, D * 0x1p-28f, emb_orig,
                                 cl_s[i], cr_s[j], D, scale_exponent);
#endif
}

}  // namespace sinkhorn

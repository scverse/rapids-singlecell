#pragma once

// Native CUDA multiplex Leiden refinement phase (float64, arbitrary L >= 1),
// bitwise deterministic and hub-safe across all degree distributions.

#include "multiplex_move.cuh"

namespace leiden {

constexpr int kMpxMaxRefineRounds = 8;
constexpr u32 kMpxPhaseRefine = 3;

__device__ __forceinline__ bool mpx_refine_is_donor(u64 round_ctx, int v) {
    return (fmix32(static_cast<u32>(v) ^ static_cast<u32>(round_ctx)) & 1u) ==
           0u;
}

__device__ __forceinline__ bool mpx_ref_better(double d1, int t1, double d2,
                                               int t2, u32 ctx32) {
    if (d1 != d2) return d1 > d2;
    const u32 h1 = fmix32(static_cast<u32>(t1) ^ ctx32);
    const u32 h2 = fmix32(static_cast<u32>(t2) ^ ctx32);
    if (h1 != h2) return h1 < h2;
    return t1 < t2;
}

__device__ __forceinline__ double mpx_refine_delta(
    double e_t, i64 v, int t, int sz_t, int L,
    const double* __restrict__ k_norm, const MpxKAcc* __restrict__ K_sub,
    const double* __restrict__ K_sub_f64, const double* __restrict__ alpha,
    double& mag_out, bool directed = false) {
    const double* kvn_ptr = k_norm + v * L;
    const MpxKAcc* kt_ptr = K_sub + static_cast<i64>(t) * L;
    double pen = 0.0;
    double pmag = 0.0;
    if (directed) {
        const int n_alpha = L >> 1;
#pragma unroll 4
        for (int l = 0; l < n_alpha; ++l) {
            const int lo = 2 * l;
            const int li = lo + 1;
            const double av = kvn_ptr[lo];
            const double bv = kvn_ptr[li];
            if (!(av > 0.0) && !(bv > 0.0)) continue;
            double at;
            double bt;
            if (sz_t == 1) {
                at = k_norm[static_cast<i64>(t) * L + lo];
                bt = k_norm[static_cast<i64>(t) * L + li];
            } else {
                const double at_sub =
                    (K_sub_f64 != nullptr)
                        ? fmax(K_sub_f64[static_cast<i64>(t) * L + lo], 0.0)
                        : 0.0;
                const double bt_sub =
                    (K_sub_f64 != nullptr)
                        ? fmax(K_sub_f64[static_cast<i64>(t) * L + li], 0.0)
                        : 0.0;
                at = __dadd_rn(mpx_acc_to_f64(kt_ptr[lo]), at_sub);
                bt = __dadd_rn(mpx_acc_to_f64(kt_ptr[li]), bt_sub);
            }
            const double half_al = __dmul_rn(0.5, alpha[l]);
            const double prod = __dadd_rn(__dmul_rn(av, bt), __dmul_rn(bv, at));
            pen = __dadd_rn(pen, __dmul_rn(half_al, prod));
            pmag = __dadd_rn(pmag, __dmul_rn(fabs(half_al), prod));
        }
        mag_out = __dadd_rn(e_t, pmag);
        return __dsub_rn(e_t, pen);
    }
#pragma unroll 4
    for (int l = 0; l < L; ++l) {
        const double kv = kvn_ptr[l];
        if (!(kv > 0.0)) continue;
        const MpxKAcc kt_q = kt_ptr[l];
        double kt;
        if (sz_t == 1) {
            kt = k_norm[static_cast<i64>(t) * L + l];
        } else {
            const double kt_sub =
                (K_sub_f64 != nullptr)
                    ? fmax(K_sub_f64[static_cast<i64>(t) * L + l], 0.0)
                    : 0.0;
            kt = __dadd_rn(mpx_acc_to_f64(kt_q), kt_sub);
        }
        const double al = alpha[l];
        pen = __dadd_rn(pen, __dmul_rn(__dmul_rn(al, kv), kt));
        pmag = __dadd_rn(pmag, __dmul_rn(__dmul_rn(fabs(al), kv), kt));
    }
    mag_out = __dadd_rn(e_t, pmag);
    return __dsub_rn(e_t, pen);
}

__global__ void mpx_refine_init_kernel(i64 n, int L,
                                       const MpxKAcc* __restrict__ k_acc,
                                       const double* __restrict__ k_sub,
                                       int* __restrict__ R,
                                       int* __restrict__ sub_size,
                                       MpxKAcc* __restrict__ K_sub,
                                       double* __restrict__ K_sub_f64) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        R[v] = static_cast<int>(v);
        sub_size[v] = 1;
        for (int l = 0; l < L; ++l) {
            K_sub[v * L + l] = k_acc[v * L + l];
            if (K_sub_f64) K_sub_f64[v * L + l] = k_sub[v * L + l];
        }
    }
}

__global__ void mpx_refine_ext_rows_normal_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    const double* __restrict__ data, const int* __restrict__ P,
    const int* __restrict__ R, i64 n, double* __restrict__ ext_v,
    int* __restrict__ heavy_rows, int* __restrict__ n_heavy) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 v = warp0; v < n; v += nwarps) {
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];
        if (e - b > kHeavyRowDeg) {
            if (lane == 0) {
                const int p = atomicAdd(n_heavy, 1);
                heavy_rows[p] = static_cast<int>(v);
                ext_v[v] = 0.0;
            }
            continue;
        }
        const int pv = P[v];
        const int rv = R[v];
        double acc = 0.0;
        for (i64 j = b + lane; j < e; j += kWarp) {
            const int u = __ldcs(&indices[j]);
            if (u == v || P[u] != pv || R[u] == rv) continue;
            const double w = __ldcs(&data[j]);
            if (w > 0.0) acc = __dadd_rn(acc, w);
        }
        acc = warp_sum_rn(acc);
        if (lane == 0) ext_v[v] = acc;
    }
}

__global__ void __launch_bounds__(kTreeThreads)
    mpx_refine_ext_rows_heavy_kernel(const i64* __restrict__ indptr,
                                     const int* __restrict__ indices,
                                     const double* __restrict__ data,
                                     const int* __restrict__ P,
                                     const int* __restrict__ R,
                                     const int* __restrict__ heavy_rows,
                                     int n_heavy, double* __restrict__ ext_v) {
    __shared__ double smem[kTreeThreads];
    const int tid = threadIdx.x;
    for (int hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
        const i64 v = heavy_rows[hi];
        const int pv = P[v];
        const int rv = R[v];
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];
        double acc = 0.0;
        for (i64 j = b + tid; j < e; j += kTreeThreads) {
            const int u = __ldcs(&indices[j]);
            if (u == v || P[u] != pv || R[u] == rv) continue;
            const double w = __ldcs(&data[j]);
            if (w > 0.0) acc = __dadd_rn(acc, w);
        }
        const double sum = tree1024_finish(acc, smem);
        if (tid == 0) ext_v[v] = sum;
        __syncthreads();
    }
}

__global__ void mpx_refine_sum_cut_normal_kernel(
    const u64* __restrict__ sorted_keys, const i64* __restrict__ starts,
    i64 n_runs, i64 n, const double* __restrict__ ext_v,
    double* __restrict__ cut_sub, int* __restrict__ heavy_runs,
    int* __restrict__ n_heavy) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 r = warp0; r < n_runs; r += nwarps) {
        const i64 b = starts[r];
        const i64 e = (r + 1 < n_runs) ? starts[r + 1] : n;
        if (e - b > kMpxHeavyRunLen) {
            if (lane == 0) {
                const int p = atomicAdd(n_heavy, 1);
                heavy_runs[p] = static_cast<int>(r);
            }
            continue;
        }
        double acc = 0.0;
        for (i64 i = b + lane; i < e; i += kWarp) {
            const int v = static_cast<int>(sorted_keys[i] & 0xffffffffull);
            acc = __dadd_rn(acc, ext_v[v]);
        }
        acc = warp_sum_rn(acc);
        if (lane == 0) {
            const int c = static_cast<int>(sorted_keys[b] >> 32);
            cut_sub[c] = acc;
        }
    }
}

__global__ void __launch_bounds__(kTreeThreads)
    mpx_refine_sum_cut_heavy_kernel(const u64* __restrict__ sorted_keys,
                                    const i64* __restrict__ starts, i64 n_runs,
                                    i64 n, const double* __restrict__ ext_v,
                                    const int* __restrict__ heavy_runs,
                                    int n_heavy, double* __restrict__ cut_sub) {
    __shared__ double smem[kTreeThreads];
    const int tid = threadIdx.x;
    for (int hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
        const i64 r = heavy_runs[hi];
        const i64 b = starts[r];
        const i64 e = (r + 1 < n_runs) ? starts[r + 1] : n;
        double acc = 0.0;
        for (i64 i = b + tid; i < e; i += kTreeThreads) {
            const int v = static_cast<int>(sorted_keys[i] & 0xffffffffull);
            acc = __dadd_rn(acc, ext_v[v]);
        }
        const double sum = tree1024_finish(acc, smem);
        if (tid == 0) {
            const int c = static_cast<int>(sorted_keys[b] >> 32);
            cut_sub[c] = sum;
        }
        __syncthreads();
    }
}

inline void mpx_refine_compute_cuts(const i64* indptr, const int* indices,
                                    const double* data, const int* P,
                                    const int* R, i64 n, bool is_singleton_init,
                                    double* ext_v, double* cut_sub,
                                    MpxWorkspace& ws, cudaStream_t s) {
    int* heavy = ws.i32_a.as<int>(static_cast<std::size_t>(n));
    int* cnts = ws.counters.as<int>(8);
    cuda_check(cudaMemsetAsync(cnts, 0, sizeof(int), s),
               "mpx_refine_compute_cuts: clear n_heavy");

    double* row_dst = is_singleton_init ? cut_sub : ext_v;
    mpx_refine_ext_rows_normal_kernel<<<grid_rows(n), kBlock, 0, s>>>(
        indptr, indices, data, P, R, n, row_dst, heavy, cnts);
    CUDA_CHECK_LAST_ERROR(mpx_refine_ext_rows_normal_kernel);

    int h_nh = 0;
    cuda_check(
        cudaMemcpyAsync(&h_nh, cnts, sizeof(int), cudaMemcpyDeviceToHost, s),
        "mpx_refine_compute_cuts: read n_heavy");
    cuda_check(cudaStreamSynchronize(s), "mpx_refine_compute_cuts: sync heavy");
    if (h_nh > 0) {
        const unsigned gh = grid_resident(h_nh, 1, 1);
        mpx_refine_ext_rows_heavy_kernel<<<gh, kTreeThreads, 0, s>>>(
            indptr, indices, data, P, R, heavy, h_nh, row_dst);
        CUDA_CHECK_LAST_ERROR(mpx_refine_ext_rows_heavy_kernel);
    }
    if (is_singleton_init) return;

    // Sum ext_v by c = R[v] deterministically.
    u64* ka = ws.u64_a.as<u64>(static_cast<std::size_t>(n));
    u64* kb = ws.u64_b.as<u64>(static_cast<std::size_t>(n));
    int* flg = ws.i32_a.as<int>(static_cast<std::size_t>(n + 1));
    i64* rnk = ws.i64_a.as<i64>(static_cast<std::size_t>(n + 1));
    i64* st = ws.i64_b.as<i64>(static_cast<std::size_t>(n));
    int* hruns = ws.i32_b.as<int>(static_cast<std::size_t>(n));

    std::size_t tb_sort = 0, tb_scan = 0;
    {
        cub::DoubleBuffer<u64> dk(ka, kb);
        cuda_check(
            cub::DeviceRadixSort::SortKeys(nullptr, tb_sort, dk,
                                           cub_items(n, "ref cut sort"), 0, 64),
            "mpx_refine_compute_cuts: sort query");
        cuda_check(
            cub::DeviceScan::ExclusiveSum(nullptr, tb_scan, flg, rnk,
                                          cub_items(n + 1, "ref cut scan")),
            "mpx_refine_compute_cuts: scan query");
    }
    const std::size_t tb = std::max(tb_sort, tb_scan);
    void* cub_p = ws.cub_tmp.as<std::uint8_t>(std::max<std::size_t>(tb, 1));

    mpx_pack_comm_v_kernel<<<grid_items(n), kBlock, 0, s>>>(R, n, ka);
    CUDA_CHECK_LAST_ERROR(mpx_pack_comm_v_kernel);
    cub::DoubleBuffer<u64> dk(ka, kb);
    std::size_t tmp_b = tb;
    cuda_check(cub::DeviceRadixSort::SortKeys(
                   cub_p, tmp_b, dk, cub_items(n, "ref cut sort"), 0, 64, s),
               "mpx_refine_compute_cuts: sort keys");

    mpx_mark_delta_runs_kernel<<<grid_items(n), kBlock, 0, s>>>(dk.Current(), n,
                                                                flg);
    CUDA_CHECK_LAST_ERROR(mpx_mark_delta_runs_kernel);
    tmp_b = tb;
    cuda_check(cub::DeviceScan::ExclusiveSum(
                   cub_p, tmp_b, flg, rnk, cub_items(n + 1, "ref cut scan"), s),
               "mpx_refine_compute_cuts: scan runs");

    i64 n_runs = 0;
    cuda_check(cudaMemcpyAsync(&n_runs, rnk + n, sizeof(i64),
                               cudaMemcpyDeviceToHost, s),
               "mpx_refine_compute_cuts: read n_runs");
    cuda_check(cudaStreamSynchronize(s),
               "mpx_refine_compute_cuts: sync n_runs");
    if (n_runs <= 0) return;

    mpx_scatter_starts_kernel<<<grid_items(n), kBlock, 0, s>>>(flg, rnk, n, st);
    CUDA_CHECK_LAST_ERROR(mpx_scatter_starts_kernel);

    cuda_check(cudaMemsetAsync(cut_sub, 0,
                               static_cast<std::size_t>(n) * sizeof(double), s),
               "mpx_refine_compute_cuts: clear cut_sub");
    cuda_check(cudaMemsetAsync(cnts, 0, sizeof(int), s),
               "mpx_refine_compute_cuts: clear n_heavy runs");
    mpx_refine_sum_cut_normal_kernel<<<grid_rows(n_runs), kBlock, 0, s>>>(
        dk.Current(), st, n_runs, n, ext_v, cut_sub, hruns, cnts);
    CUDA_CHECK_LAST_ERROR(mpx_refine_sum_cut_normal_kernel);

    h_nh = 0;
    cuda_check(
        cudaMemcpyAsync(&h_nh, cnts, sizeof(int), cudaMemcpyDeviceToHost, s),
        "mpx_refine_compute_cuts: read n_heavy runs");
    cuda_check(cudaStreamSynchronize(s),
               "mpx_refine_compute_cuts: sync heavy runs");
    if (h_nh > 0) {
        const unsigned gh = grid_resident(h_nh, 1, 1);
        mpx_refine_sum_cut_heavy_kernel<<<gh, kTreeThreads, 0, s>>>(
            dk.Current(), st, n_runs, n, ext_v, hruns, h_nh, cut_sub);
        CUDA_CHECK_LAST_ERROR(mpx_refine_sum_cut_heavy_kernel);
    }
}

__global__ void mpx_refine_parent_subfloor_normal_kernel(
    const u64* __restrict__ sorted_keys, const i64* __restrict__ cstart,
    const i64* __restrict__ cend, const int* __restrict__ sub_size,
    const double* __restrict__ K_sub_f64, i64 C, int L,
    int* __restrict__ parent_top_c, double* __restrict__ parent_top_val,
    double* __restrict__ parent_rest_f64, int* __restrict__ heavy_comms,
    int* __restrict__ n_heavy) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 S = warp0; S < C; S += nwarps) {
        const i64 b = cstart[S];
        const i64 e = cend[S];
        if (e - b > kMpxHeavyRunLen) {
            if (lane == 0) {
                const int pos = atomicAdd(n_heavy, 1);
                heavy_comms[pos] = static_cast<int>(S);
            }
            continue;
        }
        for (int l = 0; l < L; ++l) {
            double best_v = 0.0;
            int best_id = -1;
            for (i64 i = b + lane; i < e; i += kWarp) {
                const int c = static_cast<int>(sorted_keys[i] & 0xffffffffull);
                if (sub_size[c] <= 0) continue;
                const double val =
                    fmax(K_sub_f64[static_cast<i64>(c) * L + l], 0.0);
                if (val > 0.0 && (best_id < 0 || val > best_v ||
                                  (val == best_v && c < best_id))) {
                    best_v = val;
                    best_id = c;
                }
            }
            warp_argmax_f64_min_id(best_v, best_id);
            double rest = 0.0;
            if (best_id >= 0) {
                for (i64 i = b + lane; i < e; i += kWarp) {
                    const int c =
                        static_cast<int>(sorted_keys[i] & 0xffffffffull);
                    if (sub_size[c] <= 0 || c == best_id) continue;
                    rest = __dadd_rn(
                        rest,
                        fmax(K_sub_f64[static_cast<i64>(c) * L + l], 0.0));
                }
                rest = warp_sum_rn(rest);
            }
            if (lane == 0) {
                const i64 sl = S * L + l;
                parent_top_c[sl] = best_id;
                parent_top_val[sl] = best_v;
                parent_rest_f64[sl] = rest;
            }
        }
    }
}

__global__ void __launch_bounds__(kTreeThreads)
    mpx_refine_parent_subfloor_heavy_kernel(
        const u64* __restrict__ sorted_keys, const i64* __restrict__ cstart,
        const i64* __restrict__ cend, const int* __restrict__ sub_size,
        const double* __restrict__ K_sub_f64,
        const int* __restrict__ heavy_comms, int n_heavy, int L,
        int* __restrict__ parent_top_c, double* __restrict__ parent_top_val,
        double* __restrict__ parent_rest_f64) {
    __shared__ double smem_v[kTreeThreads];
    __shared__ int smem_id[kTreeThreads];
    const int tid = threadIdx.x;
    for (int hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
        const i64 S = heavy_comms[hi];
        const i64 b = cstart[S];
        const i64 e = cend[S];
        for (int l = 0; l < L; ++l) {
            double loc_v = 0.0;
            int loc_id = -1;
            for (i64 i = b + tid; i < e; i += kTreeThreads) {
                const int c = static_cast<int>(sorted_keys[i] & 0xffffffffull);
                if (sub_size[c] <= 0) continue;
                const double val =
                    fmax(K_sub_f64[static_cast<i64>(c) * L + l], 0.0);
                if (val > 0.0 && (loc_id < 0 || val > loc_v ||
                                  (val == loc_v && c < loc_id))) {
                    loc_v = val;
                    loc_id = c;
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
                    const int c =
                        static_cast<int>(sorted_keys[i] & 0xffffffffull);
                    if (sub_size[c] <= 0 || c == best_id) continue;
                    acc = __dadd_rn(
                        acc, fmax(K_sub_f64[static_cast<i64>(c) * L + l], 0.0));
                }
                rest = tree1024_finish(acc, smem_v);
            }
            if (tid == 0) {
                const i64 sl = S * L + l;
                parent_top_c[sl] = best_id;
                parent_top_val[sl] = best_v;
                parent_rest_f64[sl] = rest;
            }
            __syncthreads();
        }
    }
}

// Compute per-(parent S, layer l) (top_c, top_val, rest_f64) over active
// sub-communities (sub_size[c] > 0) for cancellation-free complement strength
// in mpx_refine_well_conn_kernel (only called when has_subfloor == true).
inline void mpx_refine_compute_parent_subfloor(
    i64 n, int L, i64 C, const int* P, const int* sub_size,
    const double* K_sub_f64, int* parent_top_c, double* parent_top_val,
    double* parent_rest_f64, MpxWorkspace& ws, cudaStream_t s) {
    if (n == 0 || C == 0 || parent_top_c == nullptr) return;
    u64* ka = ws.u64_a.as<u64>(static_cast<std::size_t>(n));
    u64* kb = ws.u64_b.as<u64>(static_cast<std::size_t>(n));
    i64* cstart = ws.i64_a.as<i64>(static_cast<std::size_t>(C));
    i64* cend = ws.i64_b.as<i64>(static_cast<std::size_t>(C));
    int* heavy = ws.i32_a.as<int>(static_cast<std::size_t>(C));
    int* n_heavy = ws.counters.as<int>(8);

    std::size_t tb = 0;
    {
        cub::DoubleBuffer<u64> dk(ka, kb);
        cuda_check(
            cub::DeviceRadixSort::SortKeys(
                nullptr, tb, dk, cub_items(n, "mpx ref subfloor sort"), 0, 64),
            "mpx_refine_compute_parent_subfloor: sort query");
    }
    void* cub_p = ws.cub_tmp.as<std::uint8_t>(std::max<std::size_t>(tb, 1));

    mpx_pack_comm_v_kernel<<<grid_items(n), kBlock, 0, s>>>(P, n, ka);
    CUDA_CHECK_LAST_ERROR(mpx_pack_comm_v_kernel);
    cub::DoubleBuffer<u64> dk(ka, kb);
    std::size_t tmp_b = tb;
    cuda_check(
        cub::DeviceRadixSort::SortKeys(
            cub_p, tmp_b, dk, cub_items(n, "mpx ref subfloor sort"), 0, 64, s),
        "mpx_refine_compute_parent_subfloor: sort keys");

    cuda_check(cudaMemsetAsync(cstart, 0,
                               static_cast<std::size_t>(C) * sizeof(i64), s),
               "mpx_refine_compute_parent_subfloor: clear cstart");
    cuda_check(
        cudaMemsetAsync(cend, 0, static_cast<std::size_t>(C) * sizeof(i64), s),
        "mpx_refine_compute_parent_subfloor: clear cend");
    cuda_check(cudaMemsetAsync(n_heavy, 0, sizeof(int), s),
               "mpx_refine_compute_parent_subfloor: clear n_heavy");

    mpx_find_comm_bounds_kernel<<<grid_items(n), kBlock, 0, s>>>(
        dk.Current(), n, cstart, cend);
    CUDA_CHECK_LAST_ERROR(mpx_find_comm_bounds_kernel);

    mpx_refine_parent_subfloor_normal_kernel<<<grid_rows(C), kBlock, 0, s>>>(
        dk.Current(), cstart, cend, sub_size, K_sub_f64, C, L, parent_top_c,
        parent_top_val, parent_rest_f64, heavy, n_heavy);
    CUDA_CHECK_LAST_ERROR(mpx_refine_parent_subfloor_normal_kernel);

    int h_nh = 0;
    cuda_check(
        cudaMemcpyAsync(&h_nh, n_heavy, sizeof(int), cudaMemcpyDeviceToHost, s),
        "mpx_refine_compute_parent_subfloor: read n_heavy");
    cuda_check(cudaStreamSynchronize(s),
               "mpx_refine_compute_parent_subfloor: sync heavy");
    if (h_nh > 0) {
        const unsigned gh = grid_resident(h_nh, 1, 1);
        mpx_refine_parent_subfloor_heavy_kernel<<<gh, kTreeThreads, 0, s>>>(
            dk.Current(), cstart, cend, sub_size, K_sub_f64, heavy, h_nh, L,
            parent_top_c, parent_top_val, parent_rest_f64);
        CUDA_CHECK_LAST_ERROR(mpx_refine_parent_subfloor_heavy_kernel);
    }
}

__global__ void mpx_refine_well_conn_kernel(
    const int* __restrict__ P, const int* __restrict__ sub_size,
    const MpxKAcc* __restrict__ K_sub, const double* __restrict__ K_sub_f64,
    const MpxKAcc* __restrict__ K_parent, const int* __restrict__ parent_top_c,
    const double* __restrict__ parent_top_val,
    const double* __restrict__ parent_rest_f64,
    const double* __restrict__ alpha, const double* __restrict__ cut_sub, i64 n,
    int L, std::uint8_t* __restrict__ well_conn, bool directed = false) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 c = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; c < n;
         c += stride) {
        if (sub_size[c] <= 0) {
            well_conn[c] = 0;
            continue;
        }
        const i64 S = P[c];
        const MpxKAcc* kc_ptr = K_sub + c * L;
        const MpxKAcc* ks_ptr = K_parent + S * L;
        double rhs = 0.0;
        double rmag = 0.0;
        if (directed) {
            const int n_alpha = L >> 1;
#pragma unroll 4
            for (int l = 0; l < n_alpha; ++l) {
                const int lo = 2 * l;
                const int li = lo + 1;
                const double ac_sub = (K_sub_f64 != nullptr)
                                          ? fmax(K_sub_f64[c * L + lo], 0.0)
                                          : 0.0;
                const double bc_sub = (K_sub_f64 != nullptr)
                                          ? fmax(K_sub_f64[c * L + li], 0.0)
                                          : 0.0;
                const double ac = __dadd_rn(mpx_acc_to_f64(kc_ptr[lo]), ac_sub);
                const double bc = __dadd_rn(mpx_acc_to_f64(kc_ptr[li]), bc_sub);
                const MpxKAcc rem_aq = mpx_acc_sub(ks_ptr[lo], kc_ptr[lo]);
                const MpxKAcc rem_bq = mpx_acc_sub(ks_ptr[li], kc_ptr[li]);
                double rem_asub = 0.0;
                double rem_bsub = 0.0;
                if (parent_top_c != nullptr) {
                    const i64 slo = S * L + lo;
                    const i64 sli = S * L + li;
                    rem_asub =
                        (static_cast<int>(c) == parent_top_c[slo])
                            ? parent_rest_f64[slo]
                            : __dadd_rn(
                                  parent_top_val[slo],
                                  fmax(__dsub_rn(parent_rest_f64[slo], ac_sub),
                                       0.0));
                    rem_bsub =
                        (static_cast<int>(c) == parent_top_c[sli])
                            ? parent_rest_f64[sli]
                            : __dadd_rn(
                                  parent_top_val[sli],
                                  fmax(__dsub_rn(parent_rest_f64[sli], bc_sub),
                                       0.0));
                }
                const double rem_a =
                    __dadd_rn(mpx_acc_to_f64(rem_aq), rem_asub);
                const double rem_b =
                    __dadd_rn(mpx_acc_to_f64(rem_bq), rem_bsub);
                const double half_al = __dmul_rn(0.5, alpha[l]);
                const double term = __dmul_rn(
                    half_al,
                    __dadd_rn(__dmul_rn(ac, rem_b), __dmul_rn(bc, rem_a)));
                rhs = __dadd_rn(rhs, term);
                rmag = __dadd_rn(rmag, fabs(term));
            }
        } else {
#pragma unroll 4
            for (int l = 0; l < L; ++l) {
                const MpxKAcc kc_q = kc_ptr[l];
                const MpxKAcc ks_q = ks_ptr[l];
                const double kc_sub = (K_sub_f64 != nullptr)
                                          ? fmax(K_sub_f64[c * L + l], 0.0)
                                          : 0.0;
                const double kc = __dadd_rn(mpx_acc_to_f64(kc_q), kc_sub);
                const MpxKAcc rem_q = mpx_acc_sub(ks_q, kc_q);
                double rem_sub = 0.0;
                if (parent_top_c != nullptr) {
                    const i64 sl = S * L + l;
                    if (static_cast<int>(c) == parent_top_c[sl]) {
                        rem_sub = parent_rest_f64[sl];
                    } else {
                        rem_sub = __dadd_rn(
                            parent_top_val[sl],
                            fmax(__dsub_rn(parent_rest_f64[sl], kc_sub), 0.0));
                    }
                }
                const double rem = __dadd_rn(mpx_acc_to_f64(rem_q), rem_sub);
                const double al = alpha[l];
                const double term = __dmul_rn(__dmul_rn(al, kc), rem);
                rhs = __dadd_rn(rhs, term);
                rmag = __dadd_rn(rmag, fabs(term));
            }
        }
        const double cut = cut_sub[c];
        const double tol = 64.0 * DBL_EPSILON * __dadd_rn(cut, rmag);
        well_conn[c] = (__dadd_rn(cut, tol) >= rhs) ? 1 : 0;
    }
}

__global__ void mpx_refine_bucket_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ R,
    const int* __restrict__ sub_size,
    const std::uint8_t* __restrict__ well_conn, i64 n, u64 round_ctx,
    int* __restrict__ normal_list, int* __restrict__ wide_list,
    int* __restrict__ hub_list, int* __restrict__ counts) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        if (R[v] != v || sub_size[v] != 1 || !well_conn[v]) continue;
        if (!mpx_refine_is_donor(round_ctx, static_cast<int>(v))) continue;
        const i64 deg = indptr[v + 1] - indptr[v];
        if (deg <= 0) continue;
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

template <int kSlots, int kWarps>
__global__ void __launch_bounds__(kWarps* kWarp) mpx_refine_decide_warp_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    const double* __restrict__ data, const MpxKAcc* __restrict__ k_acc,
    const double* __restrict__ k_norm, const double* __restrict__ alpha,
    const int* __restrict__ P, const int* __restrict__ R,
    const MpxKAcc* __restrict__ K_sub, const double* __restrict__ K_sub_f64,
    const int* __restrict__ sub_size,
    const std::uint8_t* __restrict__ well_conn, int L, u64 round_ctx,
    const int* __restrict__ vlist, int n_list, int* __restrict__ prop,
    double* __restrict__ prop_gain, double* __restrict__ prop_mag,
    int* __restrict__ incoming_cnt, u64* __restrict__ receiver_winner,
    MpxKAcc* __restrict__ incoming_k, int* __restrict__ touched,
    bool directed = false) {
    __shared__ int s_keys[kWarps][kSlots];
    __shared__ double s_vals[kWarps][kSlots];
    __shared__ double s_w[kWarps][kWarp];

    const int lane = threadIdx.x & (kWarp - 1);
    const int wib = threadIdx.x / kWarp;
    const i64 warp0 = static_cast<i64>(blockIdx.x) * kWarps + wib;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarps;
    constexpr u32 kMask = static_cast<u32>(kSlots - 1);
    const u32 ctx32 = static_cast<u32>(round_ctx);
    int* keys = s_keys[wib];
    double* vals = s_vals[wib];

    for (i64 idx = warp0; idx < n_list; idx += nwarps) {
        const i64 v = vlist[idx];
        const int pv = P[v];
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];

        for (int i = lane; i < kSlots; i += kWarp) keys[i] = -1;
        __syncwarp();

        for (i64 j0 = b; j0 < e; j0 += kWarp) {
            const i64 j = j0 + lane;
            int t = -1;
            double w = 0.0;
            if (j < e) {
                const int u = __ldcs(&indices[j]);
                if (u != v && P[u] == pv) {
                    const double wj = __ldcs(&data[j]);
                    if (wj > 0.0) {
                        t = R[u];
                        w = wj;
                    }
                }
            }
            s_w[wib][lane] = w;
            const unsigned m = __match_any_sync(kFullMask, t);
            __syncwarp();
            if (t >= 0 && lane == __ffs(m) - 1) {
                double sum = 0.0;
                for (unsigned mm = m; mm; mm &= mm - 1)
                    sum = __dadd_rn(sum, s_w[wib][__ffs(mm) - 1]);
                mpx_warp_table_add_f64(keys, vals, kMask, t, sum);
            }
            __syncwarp();
        }

        double best_d = 0.0;
        double best_mag = 0.0;
        int best_t = -1;
        for (int slot = lane; slot < kSlots; slot += kWarp) {
            const int t = keys[slot];
            if (t >= 0 && t != v && well_conn[t]) {
                const int sz = sub_size[t];
                if (sz > 1 || (sz == 1 && !mpx_refine_is_donor(round_ctx, t))) {
                    double mag = 0.0;
                    const double d =
                        mpx_refine_delta(vals[slot], v, t, sz, L, k_norm, K_sub,
                                         K_sub_f64, alpha, mag, directed);
                    if (d > 64.0 * DBL_EPSILON * mag &&
                        (best_t < 0 ||
                         mpx_ref_better(d, t, best_d, best_t, ctx32))) {
                        best_d = d;
                        best_mag = mag;
                        best_t = t;
                    }
                }
            }
        }

#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            const double od = __shfl_xor_sync(kFullMask, best_d, o);
            const double om = __shfl_xor_sync(kFullMask, best_mag, o);
            const int ot = __shfl_xor_sync(kFullMask, best_t, o);
            if (ot >= 0 &&
                (best_t < 0 || mpx_ref_better(od, ot, best_d, best_t, ctx32))) {
                best_d = od;
                best_mag = om;
                best_t = ot;
            }
        }
        if (lane == 0) {
            prop[v] = best_t;
            if (best_t >= 0) {
                prop_gain[v] = best_d;
                prop_mag[v] = best_mag;
                if (atomicAdd(&incoming_cnt[best_t], 1) == 0)
                    atomicExch(&touched[best_t], 1);
                atomicMax(&receiver_winner[best_t],
                          mpx_pack_winner(best_d, static_cast<int>(v)));
                const MpxKAcc* kv_ptr = k_acc + v * L;
                MpxKAcc* ik_ptr = incoming_k + static_cast<i64>(best_t) * L;
#pragma unroll 4
                for (int l = 0; l < L; ++l) {
                    mpx_acc_atomic_add_nonneg(&ik_ptr[l], kv_ptr[l]);
                }
            }
        }
    }
}

__global__ void mpx_refine_hub_emit_edges_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    const double* __restrict__ data, const int* __restrict__ P,
    const int* __restrict__ R, const int* __restrict__ chunk_hubs, int n_chunk,
    const i64* __restrict__ hub_off, u64* __restrict__ keys,
    double* __restrict__ vals) {
    for (int lh = blockIdx.x; lh < n_chunk; lh += gridDim.x) {
        const i64 v = chunk_hubs[lh];
        const int pv = P[v];
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];
        const i64 dst0 = hub_off[lh];
        const i64 len = e - b;
        for (i64 i = threadIdx.x; i < len; i += blockDim.x) {
            const int u = __ldcs(&indices[b + i]);
            const double w =
                (u != v && P[u] == pv) ? __ldcs(&data[b + i]) : 0.0;
            if (w > 0.0) {
                keys[dst0 + i] =
                    (static_cast<u64>(static_cast<u32>(lh)) << 32) |
                    static_cast<u64>(static_cast<u32>(R[u]));
                vals[dst0 + i] = w;
            } else {
                keys[dst0 + i] = ~0ull;
                vals[dst0 + i] = 0.0;
            }
        }
    }
}

__global__ void mpx_refine_decide_hub_block_kernel(
    const int* __restrict__ chunk_hubs, int n_chunk,
    const i64* __restrict__ hstart, const i64* __restrict__ hend,
    const int* __restrict__ u_t, const double* __restrict__ u_w,
    const MpxKAcc* __restrict__ k_acc, const double* __restrict__ k_norm,
    const double* __restrict__ alpha, const MpxKAcc* __restrict__ K_sub,
    const double* __restrict__ K_sub_f64, const int* __restrict__ sub_size,
    const std::uint8_t* __restrict__ well_conn, int L, u64 round_ctx,
    int* __restrict__ prop, double* __restrict__ prop_gain,
    double* __restrict__ prop_mag, int* __restrict__ incoming_cnt,
    u64* __restrict__ receiver_winner, MpxKAcc* __restrict__ incoming_k,
    int* __restrict__ touched, bool directed = false) {
    __shared__ double s_d[kBlock];
    __shared__ double s_mag[kBlock];
    __shared__ int s_t[kBlock];
    const int tid = threadIdx.x;
    const u32 ctx32 = static_cast<u32>(round_ctx);

    for (int lh = blockIdx.x; lh < n_chunk; lh += gridDim.x) {
        const i64 v = chunk_hubs[lh];
        const i64 b = hstart[lh];
        const i64 e = hend[lh];
        double best_d = 0.0;
        double best_mag = 0.0;
        int best_t = -1;
        for (i64 i = b + tid; i < e; i += kBlock) {
            const int t = u_t[i];
            if (t == v || !well_conn[t]) continue;
            const int sz = sub_size[t];
            if (sz > 1 || (sz == 1 && !mpx_refine_is_donor(round_ctx, t))) {
                double mag = 0.0;
                const double d =
                    mpx_refine_delta(u_w[i], v, t, sz, L, k_norm, K_sub,
                                     K_sub_f64, alpha, mag, directed);
                if (d > 64.0 * DBL_EPSILON * mag &&
                    (best_t < 0 ||
                     mpx_ref_better(d, t, best_d, best_t, ctx32))) {
                    best_d = d;
                    best_mag = mag;
                    best_t = t;
                }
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
                if (ot >= 0 &&
                    (s_t[tid] < 0 ||
                     mpx_ref_better(od, ot, s_d[tid], s_t[tid], ctx32))) {
                    s_d[tid] = od;
                    s_mag[tid] = s_mag[tid + w];
                    s_t[tid] = ot;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int bt = s_t[0];
            prop[v] = bt;
            if (bt >= 0) {
                prop_gain[v] = s_d[0];
                prop_mag[v] = s_mag[0];
                if (atomicAdd(&incoming_cnt[bt], 1) == 0)
                    atomicExch(&touched[bt], 1);
                atomicMax(&receiver_winner[bt],
                          mpx_pack_winner(s_d[0], static_cast<int>(v)));
                const MpxKAcc* kv_ptr = k_acc + v * L;
                MpxKAcc* ik_ptr = incoming_k + static_cast<i64>(bt) * L;
#pragma unroll 4
                for (int l = 0; l < L; ++l) {
                    mpx_acc_atomic_add_nonneg(&ik_ptr[l], kv_ptr[l]);
                }
            }
        }
        __syncthreads();
    }
}

inline void mpx_refine_decide_hubs(
    const i64* indptr, const int* indices, const double* data,
    const MpxKAcc* k_acc, const double* k_norm, const double* alpha,
    const int* P, const int* R, const MpxKAcc* K_sub, const double* K_sub_f64,
    const int* sub_size, const std::uint8_t* well_conn, int L, u64 round_ctx,
    const int* hub_list, int n_hubs, int* prop, double* prop_gain,
    double* prop_mag, int* incoming_cnt, u64* receiver_winner,
    MpxKAcc* incoming_k, int* touched, MpxWorkspace& ws, cudaStream_t s,
    bool directed = false) {
    if (n_hubs <= 0) return;

    i64* d_degs = ws.i64_a.as<i64>(static_cast<std::size_t>(n_hubs));
    mpx_gather_degs_kernel<<<grid_items(n_hubs), kBlock, 0, s>>>(
        indptr, hub_list, n_hubs, d_degs);
    CUDA_CHECK_LAST_ERROR(mpx_gather_degs_kernel);

    std::vector<i64> h_degs(static_cast<std::size_t>(n_hubs));
    cuda_check(cudaMemcpyAsync(h_degs.data(), d_degs,
                               static_cast<std::size_t>(n_hubs) * sizeof(i64),
                               cudaMemcpyDeviceToHost, s),
               "mpx_refine_decide_hubs: copy degs");
    cuda_check(cudaStreamSynchronize(s), "mpx_refine_decide_hubs: sync degs");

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
        int* d_ut = ws.i32_c.as<int>(static_cast<std::size_t>(chunk_edges));
        int* cnts = ws.counters.as<int>(8);

        std::size_t tb_sort = 0, tb_scan = 0;
        {
            cub::DoubleBuffer<u64> dk(ka, kb);
            cub::DoubleBuffer<double> dv(va, vb);
            cuda_check(cub::DeviceRadixSort::SortPairs(
                           nullptr, tb_sort, dk, dv,
                           cub_items(chunk_edges, "mpx ref hub sort"), 0, 64),
                       "mpx_refine_decide_hubs: sort query");
            cuda_check(cub::DeviceScan::ExclusiveSum(
                           nullptr, tb_scan, d_flg, d_off,
                           cub_items(chunk_edges + 1, "mpx ref hub scan")),
                       "mpx_refine_decide_hubs: scan query");
        }
        const std::size_t tb = std::max(tb_sort, tb_scan);
        void* cub_p = ws.cub_tmp.as<std::uint8_t>(std::max<std::size_t>(tb, 1));

        cuda_check(
            cudaMemcpyAsync(d_off, h_off.data(), h_off.size() * sizeof(i64),
                            cudaMemcpyHostToDevice, s),
            "mpx_refine_decide_hubs: upload off");
        mpx_refine_hub_emit_edges_kernel<<<grid_resident(n_ch, 1, 2), kBlock, 0,
                                           s>>>(
            indptr, indices, data, P, R, hub_list + hi, n_ch, d_off, ka, va);
        CUDA_CHECK_LAST_ERROR(mpx_refine_hub_emit_edges_kernel);

        cub::DoubleBuffer<u64> dk(ka, kb);
        cub::DoubleBuffer<double> dv(va, vb);
        std::size_t tmp_b = tb;
        cuda_check(cub::DeviceRadixSort::SortPairs(
                       cub_p, tmp_b, dk, dv,
                       cub_items(chunk_edges, "mpx ref hub sort"), 0, 64, s),
                   "mpx_refine_decide_hubs: sort");

        mpx_mark_unique_u64_kernel<<<grid_items(chunk_edges), kBlock, 0, s>>>(
            dk.Current(), chunk_edges, d_flg);
        CUDA_CHECK_LAST_ERROR(mpx_mark_unique_u64_kernel);

        tmp_b = tb;
        cuda_check(cub::DeviceScan::ExclusiveSum(
                       cub_p, tmp_b, d_flg, d_off,
                       cub_items(chunk_edges + 1, "mpx ref hub scan"), s),
                   "mpx_refine_decide_hubs: scan");

        mpx_find_valid_end_kernel<<<1, 1, 0, s>>>(dk.Current(), chunk_edges,
                                                  d_st);
        CUDA_CHECK_LAST_ERROR(mpx_find_valid_end_kernel);

        i64 h_n_uniq = 0, h_valid_end = 0;
        cuda_check(cudaMemcpyAsync(&h_n_uniq, d_off + chunk_edges, sizeof(i64),
                                   cudaMemcpyDeviceToHost, s),
                   "mpx_refine_decide_hubs: read n_uniq");
        cuda_check(cudaMemcpyAsync(&h_valid_end, d_st, sizeof(i64),
                                   cudaMemcpyDeviceToHost, s),
                   "mpx_refine_decide_hubs: read valid_end");
        cuda_check(cudaStreamSynchronize(s),
                   "mpx_refine_decide_hubs: sync unique");

        if (h_n_uniq > 0) {
            mpx_scatter_starts_kernel<<<grid_items(chunk_edges), kBlock, 0,
                                        s>>>(d_flg, d_off, chunk_edges, d_st);
            CUDA_CHECK_LAST_ERROR(mpx_scatter_starts_kernel);

            double* d_uw = (dv.Current() == va) ? vb : va;
            cuda_check(cudaMemsetAsync(cnts + 4, 0, sizeof(int), s),
                       "mpx_refine_decide_hubs: clear n_heavy");
            mpx_hub_reduce_normal_kernel<<<grid_rows(h_n_uniq), kBlock, 0, s>>>(
                dk.Current(), dv.Current(), d_st, h_n_uniq, h_valid_end, d_ulh,
                d_ut, d_uw, d_flg, cnts + 4);
            CUDA_CHECK_LAST_ERROR(mpx_hub_reduce_normal_kernel);

            int h_nh = 0;
            cuda_check(cudaMemcpyAsync(&h_nh, cnts + 4, sizeof(int),
                                       cudaMemcpyDeviceToHost, s),
                       "mpx_refine_decide_hubs: read n_heavy");
            cuda_check(cudaStreamSynchronize(s),
                       "mpx_refine_decide_hubs: sync heavy");
            if (h_nh > 0) {
                const unsigned gh = grid_resident(h_nh, 1, 1);
                mpx_hub_reduce_heavy_kernel<<<gh, kTreeThreads, 0, s>>>(
                    dk.Current(), dv.Current(), d_st, h_n_uniq, h_valid_end,
                    d_flg, h_nh, d_ulh, d_ut, d_uw);
                CUDA_CHECK_LAST_ERROR(mpx_hub_reduce_heavy_kernel);
            }

            i64* hstart = d_off;
            i64* hend = d_st;
            cuda_check(
                cudaMemsetAsync(
                    hstart, 0, static_cast<std::size_t>(n_ch) * sizeof(i64), s),
                "mpx_refine_decide_hubs: clear hstart");
            cuda_check(
                cudaMemsetAsync(
                    hend, 0, static_cast<std::size_t>(n_ch) * sizeof(i64), s),
                "mpx_refine_decide_hubs: clear hend");
            mpx_find_lh_bounds_kernel<<<grid_items(h_n_uniq), kBlock, 0, s>>>(
                d_ulh, h_n_uniq, hstart, hend);
            CUDA_CHECK_LAST_ERROR(mpx_find_lh_bounds_kernel);

            mpx_refine_decide_hub_block_kernel<<<grid_resident(n_ch, 1, 2),
                                                 kBlock, 0, s>>>(
                hub_list + hi, n_ch, hstart, hend, d_ut, d_uw, k_acc, k_norm,
                alpha, K_sub, K_sub_f64, sub_size, well_conn, L, round_ctx,
                prop, prop_gain, prop_mag, incoming_cnt, receiver_winner,
                incoming_k, touched, directed);
            CUDA_CHECK_LAST_ERROR(mpx_refine_decide_hub_block_kernel);
        } else {
            mpx_clear_prop_list_kernel<<<grid_items(n_ch), kBlock, 0, s>>>(
                hub_list + hi, n_ch, prop);
            CUDA_CHECK_LAST_ERROR(mpx_clear_prop_list_kernel);
        }
        hi = hj;
    }
}

__global__ void mpx_refine_apply_kernel(
    const int* __restrict__ l0, int n0, const int* __restrict__ l1, int n1,
    const int* __restrict__ l2, int n2, const int* __restrict__ prop,
    const double* __restrict__ prop_gain, const double* __restrict__ prop_mag,
    const int* __restrict__ incoming_cnt,
    const u64* __restrict__ receiver_winner,
    const MpxKAcc* __restrict__ incoming_k,
    const int* __restrict__ incoming_top_v_p1,
    const double* __restrict__ incoming_top_val,
    const double* __restrict__ incoming_rest_f64,
    const MpxKAcc* __restrict__ k_acc, const double* __restrict__ k_norm,
    const double* __restrict__ k_sub, const double* __restrict__ alpha, int L,
    int* __restrict__ R, int* __restrict__ sub_size, int* __restrict__ movers,
    int* __restrict__ old_c, int* __restrict__ new_c,
    int* __restrict__ n_merged, bool directed = false) {
    const i64 total = static_cast<i64>(n0) + n1 + n2;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const int v = mpx_tri_list_get(i, l0, n0, l1, n1, l2);
        const int t = prop[v];
        if (t < 0) continue;
        if (incoming_cnt[t] > 1) {
            const int win = mpx_winner_vertex(receiver_winner[t]);
            if (win != v &&
                !mpx_batch_receiver_pass(v, win, t, L, prop_gain, prop_mag,
                                         k_acc, k_norm, k_sub, incoming_k,
                                         incoming_top_v_p1, incoming_top_val,
                                         incoming_rest_f64, alpha, directed)) {
                continue;
            }
        }
        R[v] = t;
        sub_size[v] = 0;
        atomicAdd(&sub_size[t], 1);
        const int idx = atomicAdd(n_merged, 1);
        movers[idx] = v;
        old_c[idx] = v;
        new_c[idx] = t;
    }
}

__global__ void mpx_refine_clear_touched_slab_kernel(
    const int* __restrict__ l0, int n0, const int* __restrict__ l1, int n1,
    const int* __restrict__ l2, int n2, const int* __restrict__ prop, int L,
    int* __restrict__ incoming_cnt, u64* __restrict__ receiver_winner,
    MpxKAcc* __restrict__ incoming_k, int* __restrict__ incoming_top_v_p1,
    double* __restrict__ incoming_top_val,
    double* __restrict__ incoming_rest_f64, int* __restrict__ touched) {
    const i64 total = static_cast<i64>(n0) + n1 + n2;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += stride) {
        const int v = mpx_tri_list_get(i, l0, n0, l1, n1, l2);
        const int t = prop[v];
        if (t < 0) continue;
        if (atomicExch(&touched[t], 0) != 0) {
            incoming_cnt[t] = 0;
            receiver_winner[t] = 0ull;
            MpxKAcc* ik = incoming_k + static_cast<i64>(t) * L;
#pragma unroll 4
            for (int l = 0; l < L; ++l) {
                ik[l].hi = 0ll;
                ik[l].lo = 0ull;
            }
            if (incoming_top_v_p1) {
                const i64 off = static_cast<i64>(t) * L;
                int* itv = incoming_top_v_p1 + off;
                double* itvv = incoming_top_val + off;
                double* irf = incoming_rest_f64 + off;
#pragma unroll 4
                for (int l = 0; l < L; ++l) {
                    itv[l] = 0;
                    itvv[l] = 0.0;
                    irf[l] = 0.0;
                }
            }
        }
    }
}

// Run multiplex Leiden refinement inside parent partition P[0..n) (compact
// 0..C). Writes compact refined partition R[0..n) in [0, n_next) and returns
// n_next.
inline i64 mpx_refine(const i64* indptr, const int* indices, const double* data,
                      const MpxKAcc* k_acc, const double* k_norm,
                      const double* k_sub, bool has_subfloor,
                      const double* alpha, i64 n, int L, const int* P, i64 C,
                      int* R, u64 seed64_val, u32 iter, u32 lvl,
                      MpxWorkspace& ws, cudaStream_t s, bool directed = false) {
    if (n <= 1 || C >= n) {
        mpx_iota_kernel<<<grid_items(n), kBlock, 0, s>>>(R, n);
        CUDA_CHECK_LAST_ERROR(mpx_iota_kernel);
        return n;
    }

    MpxKAcc* K_parent =
        ws.K_parent.as<MpxKAcc>(static_cast<std::size_t>(C) * L);
    int* parent_top_c = nullptr;
    double* parent_top_val = nullptr;
    double* parent_rest_f64 = nullptr;
    if (has_subfloor) {
        const std::size_t cl = static_cast<std::size_t>(C) * L;
        const std::size_t off_tv = 0;
        const std::size_t off_rf = mpx_align16(off_tv + cl * sizeof(double));
        const std::size_t off_ptc = mpx_align16(off_rf + cl * sizeof(double));
        std::uint8_t* pbuf =
            ws.K_parent_f64.as<std::uint8_t>(off_ptc + cl * sizeof(int));
        parent_top_val = reinterpret_cast<double*>(pbuf + off_tv);
        parent_rest_f64 = reinterpret_cast<double*>(pbuf + off_rf);
        parent_top_c = reinterpret_cast<int*>(pbuf + off_ptc);
    }
    MpxKAcc* K_sub = ws.K.as<MpxKAcc>(static_cast<std::size_t>(n) * L);
    double* K_sub_f64 =
        has_subfloor ? ws.K_f64.as<double>(static_cast<std::size_t>(n) * L)
                     : nullptr;
    int* sub_size = ws.csize.as<int>(static_cast<std::size_t>(n));
    const std::size_t off_ik = 0;
    const std::size_t off_rw =
        mpx_align16(off_ik + static_cast<std::size_t>(n) * L * sizeof(MpxKAcc));
    const std::size_t off_itvv =
        mpx_align16(off_rw + static_cast<std::size_t>(n) * sizeof(u64));
    const std::size_t off_irf =
        has_subfloor ? mpx_align16(off_itvv + static_cast<std::size_t>(n) * L *
                                                  sizeof(double))
                     : off_itvv;
    const std::size_t off_itv =
        has_subfloor ? mpx_align16(off_irf + static_cast<std::size_t>(n) * L *
                                                 sizeof(double))
                     : off_itvv;
    const std::size_t off_ic =
        has_subfloor ? mpx_align16(off_itv + static_cast<std::size_t>(n) * L *
                                                 sizeof(int))
                     : off_itvv;
    const std::size_t off_tc =
        mpx_align16(off_ic + static_cast<std::size_t>(n) * sizeof(int));
    const std::size_t slab_bytes =
        off_tc + static_cast<std::size_t>(n) * sizeof(int);
    std::uint8_t* slab = ws.round_slab.as<std::uint8_t>(slab_bytes);
    MpxKAcc* incoming_k = reinterpret_cast<MpxKAcc*>(slab + off_ik);
    u64* receiver_winner = reinterpret_cast<u64*>(slab + off_rw);
    double* incoming_top_val =
        has_subfloor ? reinterpret_cast<double*>(slab + off_itvv) : nullptr;
    double* incoming_rest_f64 =
        has_subfloor ? reinterpret_cast<double*>(slab + off_irf) : nullptr;
    int* incoming_top_v_p1 =
        has_subfloor ? reinterpret_cast<int*>(slab + off_itv) : nullptr;
    int* incoming_cnt = reinterpret_cast<int*>(slab + off_ic);
    int* touched = reinterpret_cast<int*>(slab + off_tc);
    std::uint8_t* well_conn =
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
    double* cut_sub = ws.cut_sub.as<double>(static_cast<std::size_t>(n));
    double* ext_v = ws.ext_v.as<double>(static_cast<std::size_t>(n));

    mpx_compute_K_from_P(n, L, C, P, k_acc, K_parent, nullptr, ws, s, nullptr,
                         nullptr, nullptr, nullptr, nullptr, nullptr, false);
    mpx_refine_init_kernel<<<grid_items(n), kBlock, 0, s>>>(
        n, L, k_acc, k_sub, R, sub_size, K_sub, K_sub_f64);
    CUDA_CHECK_LAST_ERROR(mpx_refine_init_kernel);

    mpx_refine_compute_cuts(indptr, indices, data, P, R, n, true, ext_v,
                            cut_sub, ws, s);
    if (has_subfloor) {
        mpx_refine_compute_parent_subfloor(n, L, C, P, sub_size, K_sub_f64,
                                           parent_top_c, parent_top_val,
                                           parent_rest_f64, ws, s);
    }
    mpx_refine_well_conn_kernel<<<grid_items(n), kBlock, 0, s>>>(
        P, sub_size, K_sub, K_sub_f64, K_parent, parent_top_c, parent_top_val,
        parent_rest_f64, alpha, cut_sub, n, L, well_conn, directed);
    CUDA_CHECK_LAST_ERROR(mpx_refine_well_conn_kernel);

    cuda_check(cudaMemsetAsync(slab, 0, slab_bytes, s),
               "mpx_refine: clear round slab");

    int consecutive_zero = 0;
    for (int rd = 0; rd < kMpxMaxRefineRounds; ++rd) {
        const u64 round_ctx = ctx(seed64_val, kTagOrder, iter, lvl,
                                  kMpxPhaseRefine, static_cast<u32>(rd));

        cuda_check(cudaMemsetAsync(cnts, 0, 5 * sizeof(int), s),
                   "mpx_refine: clear cnts");
        mpx_refine_bucket_kernel<<<grid_items(n), kBlock, 0, s>>>(
            indptr, R, sub_size, well_conn, n, round_ctx, normal_list,
            wide_list, hub_list, cnts);
        CUDA_CHECK_LAST_ERROR(mpx_refine_bucket_kernel);

        int h_cnt[3] = {0, 0, 0};
        cuda_check(cudaMemcpyAsync(h_cnt, cnts, 3 * sizeof(int),
                                   cudaMemcpyDeviceToHost, s),
                   "mpx_refine: read bucket counts");
        cuda_check(cudaStreamSynchronize(s), "mpx_refine: sync bucket counts");

        const int n_norm = h_cnt[0], n_wide = h_cnt[1], n_hub = h_cnt[2];
        if (n_norm + n_wide + n_hub == 0) {
            if (++consecutive_zero >= 3) break;
            continue;
        }

        if (n_norm > 0) {
            mpx_refine_decide_warp_kernel<kMpxWarpSlots, kWarpsPerBlock>
                <<<grid_rows(n_norm), kBlock, 0, s>>>(
                    indptr, indices, data, k_acc, k_norm, alpha, P, R, K_sub,
                    K_sub_f64, sub_size, well_conn, L, round_ctx, normal_list,
                    n_norm, prop, prop_gain, prop_mag, incoming_cnt,
                    receiver_winner, incoming_k, touched, directed);
            CUDA_CHECK_LAST_ERROR(mpx_refine_decide_warp_kernel);
        }
        if (n_wide > 0) {
            constexpr int kWideWarps = kMpxWideBlock / kWarp;
            mpx_refine_decide_warp_kernel<kMpxWideSlots, kWideWarps>
                <<<grid_for(n_wide, kWideWarps, kMpxWideBlock), kMpxWideBlock,
                   0, s>>>(indptr, indices, data, k_acc, k_norm, alpha, P, R,
                           K_sub, K_sub_f64, sub_size, well_conn, L, round_ctx,
                           wide_list, n_wide, prop, prop_gain, prop_mag,
                           incoming_cnt, receiver_winner, incoming_k, touched,
                           directed);
            CUDA_CHECK_LAST_ERROR(mpx_refine_decide_warp_kernel);
        }
        if (n_hub > 0) {
            mpx_refine_decide_hubs(
                indptr, indices, data, k_acc, k_norm, alpha, P, R, K_sub,
                K_sub_f64, sub_size, well_conn, L, round_ctx, hub_list, n_hub,
                prop, prop_gain, prop_mag, incoming_cnt, receiver_winner,
                incoming_k, touched, ws, s, directed);
        }

        if (has_subfloor) {
            mpx_fill_batch_k_f64_deterministic(
                normal_list, n_norm, wide_list, n_wide, hub_list, n_hub, prop,
                nullptr, nullptr, incoming_cnt, false, k_sub, L,
                incoming_top_v_p1, incoming_top_val, incoming_rest_f64, ws, s);
        }

        const i64 n_tot = static_cast<i64>(n_norm) + n_wide + n_hub;
        mpx_refine_apply_kernel<<<grid_items(n_tot), kBlock, 0, s>>>(
            normal_list, n_norm, wide_list, n_wide, hub_list, n_hub, prop,
            prop_gain, prop_mag, incoming_cnt, receiver_winner, incoming_k,
            incoming_top_v_p1, incoming_top_val, incoming_rest_f64, k_acc,
            k_norm, k_sub, alpha, L, R, sub_size, movers, old_c, new_c,
            cnts + 3, directed);
        CUDA_CHECK_LAST_ERROR(mpx_refine_apply_kernel);

        mpx_refine_clear_touched_slab_kernel<<<grid_items(n_tot), kBlock, 0,
                                               s>>>(
            normal_list, n_norm, wide_list, n_wide, hub_list, n_hub, prop, L,
            incoming_cnt, receiver_winner, incoming_k, incoming_top_v_p1,
            incoming_top_val, incoming_rest_f64, touched);
        CUDA_CHECK_LAST_ERROR(mpx_refine_clear_touched_slab_kernel);

        int h_merged = 0;
        cuda_check(cudaMemcpyAsync(&h_merged, cnts + 3, sizeof(int),
                                   cudaMemcpyDeviceToHost, s),
                   "mpx_refine: read n_merged");
        cuda_check(cudaStreamSynchronize(s), "mpx_refine: sync n_merged");

        if (h_merged <= 0) {
            if (++consecutive_zero >= 3) break;
            continue;
        }
        consecutive_zero = 0;

        if (rd + 1 < kMpxMaxRefineRounds) {
            // Sub-communities only grow monotonically from singletons (every
            // donor becomes empty with sub_size == 0 and receivers only add),
            // so incremental K_sub_f64 updates never subtract from a surviving
            // sub-community.
            mpx_apply_K_deltas(h_merged, L, movers, old_c, new_c, sub_size,
                               k_acc, K_sub, ws, s, k_sub, K_sub_f64, false);
            mpx_refine_compute_cuts(indptr, indices, data, P, R, n, false,
                                    ext_v, cut_sub, ws, s);
            if (has_subfloor) {
                mpx_refine_compute_parent_subfloor(
                    n, L, C, P, sub_size, K_sub_f64, parent_top_c,
                    parent_top_val, parent_rest_f64, ws, s);
            }
            mpx_refine_well_conn_kernel<<<grid_items(n), kBlock, 0, s>>>(
                P, sub_size, K_sub, K_sub_f64, K_parent, parent_top_c,
                parent_top_val, parent_rest_f64, alpha, cut_sub, n, L,
                well_conn, directed);
            CUDA_CHECK_LAST_ERROR(mpx_refine_well_conn_kernel);
        }
    }

    return mpx_compact_labels(n, n, R, ws, s);
}

}  // namespace leiden

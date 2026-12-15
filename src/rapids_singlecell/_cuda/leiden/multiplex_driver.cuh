#pragma once

// Native CUDA multiplex Leiden driver: graph contraction (mpx_aggregate),
// union-connectedness (shared atomic union-find), exact float64 quality,
// deterministic label ranking, and outer coarsening / multi-iteration driver.

#include <cmath>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "kernels_final.cuh"
#include "multiplex_refine.cuh"

namespace leiden {

constexpr int kMpxMaxItersUntilStable = 20;

// ---------------------------------------------------------------------------
// Atomic union-find on fused float64 CSR graph (guarantees union-connectedness)
// ---------------------------------------------------------------------------

__global__ void mpx_cc_hook_normal_kernel(const i64* __restrict__ indptr,
                                          const int* __restrict__ indices,
                                          const double* __restrict__ data,
                                          const int* __restrict__ P, i64 n,
                                          int* parent,
                                          int* __restrict__ has_heavy) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 v = warp0; v < n; v += nwarps) {
        const i64 b = indptr[v], e = indptr[v + 1];
        if (e - b > kHeavyRowDeg) {
            if (lane == 0) atomicOr(has_heavy, 1);
            continue;
        }
        const int pv = P[v];
        for (i64 j0 = b; j0 < e; j0 += kWarp) {
            const i64 j = j0 + lane;
            int u = -1;
            if (j < e) {
                const int x = __ldcs(&indices[j]);
                if (x < v && P[x] == pv && __ldcs(&data[j]) > 0.0) u = x;
            }
            const unsigned any = __ballot_sync(kFullMask, u >= 0);
            if (!any) continue;
            const int vrep = cc_find(static_cast<int>(v), parent);
            const int rep = u >= 0 ? cc_find(u, parent) : INT_MAX;
            int mn = rep < vrep ? rep : vrep;
#pragma unroll
            for (int o = kWarp / 2; o > 0; o >>= 1) {
                const int y = __shfl_xor_sync(kFullMask, mn, o);
                mn = y < mn ? y : mn;
            }
            const unsigned grp = __match_any_sync(kFullMask, rep);
            if (u >= 0 && rep != mn && lane == __ffs(grp) - 1) {
                int expected = rep;
                if (!cc_cas(parent, rep, expected, mn))
                    cc_union(expected, mn, parent);
            }
            if (lane == 0 && vrep != mn) {
                int expected = vrep;
                if (!cc_cas(parent, vrep, expected, mn))
                    cc_union(expected, mn, parent);
            }
        }
    }
}

__global__ void mpx_cc_hook_heavy_kernel(const i64* __restrict__ indptr,
                                         const int* __restrict__ indices,
                                         const double* __restrict__ data,
                                         const int* __restrict__ P, i64 n,
                                         i64 nnz, int* parent) {
    __shared__ i64 s_rows[3];
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1), wib = tid / kWarp;
    const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kHeavyTile;
        const i64 e1 = e0 + kHeavyTile < nnz ? e0 + kHeavyTile : nnz;
        for_each_heavy_row_in_tile(
            indptr, n, e0, e1, s_rows, [&](i64 v, i64, i64, i64 sb, i64 se) {
                const int pv = P[v];
                for (i64 j0 = sb + static_cast<i64>(wib) * kWarp; j0 < se;
                     j0 += blockDim.x) {
                    const i64 j = j0 + lane;
                    int u = -1;
                    if (j < se) {
                        const int x = __ldcs(&indices[j]);
                        if (x < v && P[x] == pv && __ldcs(&data[j]) > 0.0)
                            u = x;
                    }
                    const unsigned any = __ballot_sync(kFullMask, u >= 0);
                    if (!any) continue;
                    const int vrep = cc_find(static_cast<int>(v), parent);
                    const int rep = u >= 0 ? cc_find(u, parent) : INT_MAX;
                    int mn = rep < vrep ? rep : vrep;
#pragma unroll
                    for (int o = kWarp / 2; o > 0; o >>= 1) {
                        const int y = __shfl_xor_sync(kFullMask, mn, o);
                        mn = y < mn ? y : mn;
                    }
                    const unsigned grp = __match_any_sync(kFullMask, rep);
                    if (u >= 0 && rep != mn && lane == __ffs(grp) - 1) {
                        int expected = rep;
                        if (!cc_cas(parent, rep, expected, mn))
                            cc_union(expected, mn, parent);
                    }
                    if (lane == 0 && vrep != mn) {
                        int expected = vrep;
                        if (!cc_cas(parent, vrep, expected, mn))
                            cc_union(expected, mn, parent);
                    }
                }
            });
    }
}

__global__ void mpx_cc_relabel_kernel(i64 n, const int* __restrict__ parent,
                                      const int* __restrict__ rank,
                                      int* __restrict__ P) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride)
        P[v] = rank[parent[v]];
}

inline i64 mpx_cc_split(const i64* indptr, const int* indices,
                        const double* data, i64 n, i64 nnz, int* P,
                        MpxWorkspace& ws, cudaStream_t s) {
    if (n <= 0) return 0;
    int* parent = ws.i32_a.as<int>(static_cast<std::size_t>(n));
    int* flags = ws.i32_b.as<int>(static_cast<std::size_t>(n + 1));
    int* rank = ws.i32_c.as<int>(static_cast<std::size_t>(n + 1));
    int* cnts = ws.counters.as<int>(8);

    const unsigned gi = grid_items(n);
    cc_init_kernel<<<gi, kBlock, 0, s>>>(n, parent);
    CUDA_CHECK_LAST_ERROR(cc_init_kernel);

    if (nnz > 0) {
        cuda_check(cudaMemsetAsync(cnts, 0, sizeof(int), s),
                   "mpx_cc_split: clear has_heavy");
        mpx_cc_hook_normal_kernel<<<grid_rows(n), kBlock, 0, s>>>(
            indptr, indices, data, P, n, parent, cnts);
        CUDA_CHECK_LAST_ERROR(mpx_cc_hook_normal_kernel);
        int h_heavy = 0;
        cuda_check(cudaMemcpyAsync(&h_heavy, cnts, sizeof(int),
                                   cudaMemcpyDeviceToHost, s),
                   "mpx_cc_split: read has_heavy");
        cuda_check(cudaStreamSynchronize(s), "mpx_cc_split: sync has_heavy");
        if (h_heavy && nnz > kHeavyRowDeg) {
            const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
            mpx_cc_hook_heavy_kernel<<<
                grid_occ(mpx_cc_hook_heavy_kernel, ntiles, 1), kBlock, 0, s>>>(
                indptr, indices, data, P, n, nnz, parent);
            CUDA_CHECK_LAST_ERROR(mpx_cc_hook_heavy_kernel);
        }
    }

    cc_flatten_kernel<<<gi, kBlock, 0, s>>>(n, parent, flags);
    CUDA_CHECK_LAST_ERROR(cc_flatten_kernel);

    std::size_t tb = 0;
    cuda_check(cub::DeviceScan::ExclusiveSum(nullptr, tb, flags, rank,
                                             cub_items(n + 1, "mpx cc scan")),
               "mpx_cc_split: scan query");
    void* cub_p = ws.cub_tmp.as<std::uint8_t>(std::max<std::size_t>(tb, 1));
    cuda_check(cub::DeviceScan::ExclusiveSum(
                   cub_p, tb, flags, rank, cub_items(n + 1, "mpx cc scan"), s),
               "mpx_cc_split: scan");

    mpx_cc_relabel_kernel<<<gi, kBlock, 0, s>>>(n, parent, rank, P);
    CUDA_CHECK_LAST_ERROR(mpx_cc_relabel_kernel);

    int h_C = 0;
    cuda_check(
        cudaMemcpyAsync(&h_C, rank + n, sizeof(int), cudaMemcpyDeviceToHost, s),
        "mpx_cc_split: read n_components");
    cuda_check(cudaStreamSynchronize(s), "mpx_cc_split: sync n_components");
    return static_cast<i64>(h_C);
}

// ---------------------------------------------------------------------------
// Deterministic size-descending label ranking
// ---------------------------------------------------------------------------

__global__ void mpx_label_count_kernel(const int* __restrict__ P, i64 n,
                                       int* __restrict__ size,
                                       int* __restrict__ minv) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 base = static_cast<i64>(blockIdx.x) * blockDim.x +
                    (threadIdx.x & ~(kWarp - 1));
         base < n; base += stride) {
        const i64 v = base + lane;
        const int c = v < n ? P[v] : -1;
        const unsigned m = __match_any_sync(kFullMask, c);
        if (c >= 0 && lane == __ffs(m) - 1) {
            atomicAdd(&size[c], __popc(m));
            atomicMin(&minv[c], static_cast<int>(v));
        }
    }
}

inline void mpx_rank_labels(const int* P, i64 n, i64 C, int* labels_out,
                            MpxWorkspace& ws, cudaStream_t s) {
    if (n <= 0 || C <= 0) return;
    int* size = ws.i32_a.as<int>(static_cast<std::size_t>(C));
    int* minv = ws.i32_b.as<int>(static_cast<std::size_t>(C));
    int* vals_a = ws.i32_c.as<int>(static_cast<std::size_t>(C));
    int* vals_b = ws.prop.as<int>(static_cast<std::size_t>(C));
    int* label_of = ws.movers.as<int>(static_cast<std::size_t>(C));
    u64* keys_a = ws.u64_a.as<u64>(static_cast<std::size_t>(C));
    u64* keys_b = ws.u64_b.as<u64>(static_cast<std::size_t>(C));

    cuda_check(
        cudaMemsetAsync(size, 0, static_cast<std::size_t>(C) * sizeof(int), s),
        "mpx_rank_labels: clear size");
    cuda_check(cudaMemsetAsync(minv, 0x7f,
                               static_cast<std::size_t>(C) * sizeof(int), s),
               "mpx_rank_labels: init minv");

    const unsigned gi = grid_items(n);
    mpx_label_count_kernel<<<gi, kBlock, 0, s>>>(P, n, size, minv);
    CUDA_CHECK_LAST_ERROR(mpx_label_count_kernel);

    const unsigned gc = grid_items(C);
    label_keys_kernel<<<gc, kBlock, 0, s>>>(C, size, minv, keys_a, vals_a);
    CUDA_CHECK_LAST_ERROR(label_keys_kernel);

    std::size_t tb = 0;
    cuda_check(cub::DeviceRadixSort::SortPairs(
                   nullptr, tb, keys_a, keys_b, vals_a, vals_b,
                   cub_items(C, "mpx label sort"), 0, 63),
               "mpx_rank_labels: sort query");
    void* cub_p = ws.cub_tmp.as<std::uint8_t>(std::max<std::size_t>(tb, 1));
    cuda_check(cub::DeviceRadixSort::SortPairs(
                   cub_p, tb, keys_a, keys_b, vals_a, vals_b,
                   cub_items(C, "mpx label sort"), 0, 63, s),
               "mpx_rank_labels: sort");

    label_rank_kernel<<<gc, kBlock, 0, s>>>(C, vals_b, label_of);
    CUDA_CHECK_LAST_ERROR(label_rank_kernel);
    label_gather_kernel<<<gi, kBlock, 0, s>>>(P, n, C, label_of, labels_out);
    CUDA_CHECK_LAST_ERROR(label_gather_kernel);
}

// ---------------------------------------------------------------------------
// Exact deterministic multiplex Q_scaled (includes self-loops in E_W(c, c))
// ---------------------------------------------------------------------------

__global__ void mpx_q_rows_normal_kernel(const i64* __restrict__ indptr,
                                         const int* __restrict__ indices,
                                         const double* __restrict__ data,
                                         const int* __restrict__ P, i64 n,
                                         double* __restrict__ row_l,
                                         int* __restrict__ heavy_rows,
                                         int* __restrict__ n_heavy) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 v = warp0; v < n; v += nwarps) {
        const i64 b = indptr[v], e = indptr[v + 1];
        if (e - b > kHeavyRowDeg) {
            if (lane == 0) {
                const int p = atomicAdd(n_heavy, 1);
                heavy_rows[p] = static_cast<int>(v);
                row_l[v] = 0.0;
            }
            continue;
        }
        const int pv = P[v];
        double acc = 0.0;
        for (i64 j = b + lane; j < e; j += kWarp) {
            const int u = __ldcs(&indices[j]);
            if (P[u] != pv) continue;
            const double w = __ldcs(&data[j]);
            if (w > 0.0) acc = __dadd_rn(acc, w);
        }
        acc = warp_sum_rn(acc);
        if (lane == 0) row_l[v] = acc;
    }
}

__global__ void __launch_bounds__(kTreeThreads)
    mpx_q_rows_heavy_kernel(const i64* __restrict__ indptr,
                            const int* __restrict__ indices,
                            const double* __restrict__ data,
                            const int* __restrict__ P,
                            const int* __restrict__ heavy_rows, int n_heavy,
                            double* __restrict__ row_l) {
    __shared__ double smem[kTreeThreads];
    const int tid = threadIdx.x;
    for (int hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
        const i64 v = heavy_rows[hi];
        const int pv = P[v];
        const i64 b = indptr[v], e = indptr[v + 1];
        double acc = 0.0;
        for (i64 j = b + tid; j < e; j += kTreeThreads) {
            const int u = __ldcs(&indices[j]);
            if (P[u] != pv) continue;
            const double w = __ldcs(&data[j]);
            if (w > 0.0) acc = __dadd_rn(acc, w);
        }
        const double sum = tree1024_finish(acc, smem);
        if (tid == 0) row_l[v] = sum;
        __syncthreads();
    }
}

__global__ void mpx_comm_pen_kernel(const MpxKAcc* __restrict__ K,
                                    const double* __restrict__ K_f64,
                                    const double* __restrict__ alpha, i64 C,
                                    int L, const u64* __restrict__ sorted,
                                    const i64* __restrict__ cstart,
                                    double* __restrict__ pen_out,
                                    bool directed = false) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 c = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; c < C;
         c += stride) {
        double acc = 0.0;
        const MpxKAcc* kc = K + c * L;
        if (directed) {
            const int n_alpha = L >> 1;
#pragma unroll 4
            for (int l = 0; l < n_alpha; ++l) {
                const int lo = 2 * l;
                const int li = lo + 1;
                const double al_sub =
                    (K_f64 != nullptr) ? fmax(K_f64[c * L + lo], 0.0) : 0.0;
                const double bl_sub =
                    (K_f64 != nullptr) ? fmax(K_f64[c * L + li], 0.0) : 0.0;
                const double ac = __dadd_rn(mpx_acc_to_f64(kc[lo]), al_sub);
                const double bc = __dadd_rn(mpx_acc_to_f64(kc[li]), bl_sub);
                acc = __dadd_rn(acc, __dmul_rn(alpha[l], __dmul_rn(ac, bc)));
            }
        } else {
#pragma unroll 4
            for (int l = 0; l < L; ++l) {
                const double kl_sub =
                    (K_f64 != nullptr) ? fmax(K_f64[c * L + l], 0.0) : 0.0;
                const double kl = __dadd_rn(mpx_acc_to_f64(kc[l]), kl_sub);
                acc = __dadd_rn(acc, __dmul_rn(alpha[l], __dmul_rn(kl, kl)));
            }
        }
        // A move in another layer can reorder size-ranked labels. Sum
        // unchanged communities in the same order, keyed by first vertex.
        const u32 first = static_cast<u32>(sorted[cstart[c]]);
        pen_out[first] = acc;
    }
}

inline double mpx_compute_quality(const i64* indptr, const int* indices,
                                  const double* data, const MpxKAcc* k_acc,
                                  const double* k_sub, bool has_subfloor,
                                  const double* alpha, i64 n, i64 nnz, int L,
                                  const int* P, i64 C, MpxWorkspace& ws,
                                  cudaStream_t s, bool directed = false) {
    if (n <= 0 || C <= 0) return 0.0;
    double* row_l = ws.f64_a.as<double>(static_cast<std::size_t>(n));
    double* out2 = ws.ext_v.as<double>(2);
    MpxKAcc* K = ws.K.as<MpxKAcc>(static_cast<std::size_t>(C) * L);
    double* K_f64 = has_subfloor
                        ? ws.K_f64.as<double>(static_cast<std::size_t>(C) * L)
                        : nullptr;

    if (nnz > 0) {
        int* heavy = ws.i32_a.as<int>(static_cast<std::size_t>(n));
        int* cnts = ws.counters.as<int>(8);
        cuda_check(cudaMemsetAsync(cnts, 0, sizeof(int), s),
                   "mpx_compute_quality: clear n_heavy");
        mpx_q_rows_normal_kernel<<<grid_rows(n), kBlock, 0, s>>>(
            indptr, indices, data, P, n, row_l, heavy, cnts);
        CUDA_CHECK_LAST_ERROR(mpx_q_rows_normal_kernel);
        int h_nh = 0;
        cuda_check(cudaMemcpyAsync(&h_nh, cnts, sizeof(int),
                                   cudaMemcpyDeviceToHost, s),
                   "mpx_compute_quality: read n_heavy");
        cuda_check(cudaStreamSynchronize(s), "mpx_compute_quality: sync heavy");
        if (h_nh > 0) {
            const unsigned gh = grid_resident(h_nh, 1, 1);
            mpx_q_rows_heavy_kernel<<<gh, kTreeThreads, 0, s>>>(
                indptr, indices, data, P, heavy, h_nh, row_l);
            CUDA_CHECK_LAST_ERROR(mpx_q_rows_heavy_kernel);
        }
        mpx_tree1024_sum_kernel<<<1, kTreeThreads, 0, s>>>(row_l, n, out2);
        CUDA_CHECK_LAST_ERROR(mpx_tree1024_sum_kernel);
    } else {
        cuda_check(cudaMemsetAsync(out2, 0, sizeof(double), s),
                   "mpx_compute_quality: zero E");
    }

    // Reuse the edge buffer once its reduction is queued on this stream.
    cuda_check(cudaMemsetAsync(row_l, 0,
                               static_cast<std::size_t>(n) * sizeof(double), s),
               "mpx_compute_quality: clear penalties");
    u64* sorted = nullptr;
    i64* cstart = nullptr;
    mpx_compute_K_from_P(n, L, C, P, k_acc, K, nullptr, ws, s, &sorted, &cstart,
                         nullptr, has_subfloor ? k_sub : nullptr, K_f64,
                         nullptr, false);
    mpx_comm_pen_kernel<<<grid_items(C), kBlock, 0, s>>>(
        K, K_f64, alpha, C, L, sorted, cstart, row_l, directed);
    CUDA_CHECK_LAST_ERROR(mpx_comm_pen_kernel);
    mpx_tree1024_sum_kernel<<<1, kTreeThreads, 0, s>>>(row_l, n, out2 + 1);
    CUDA_CHECK_LAST_ERROR(mpx_tree1024_sum_kernel);

    double h_out[2] = {0.0, 0.0};
    cuda_check(cudaMemcpyAsync(h_out, out2, 2 * sizeof(double),
                               cudaMemcpyDeviceToHost, s),
               "mpx_compute_quality: read sums");
    cuda_check(cudaStreamSynchronize(s), "mpx_compute_quality: sync sums");
    return h_out[0] - h_out[1];
}

// ---------------------------------------------------------------------------
// Graph contraction (chunked CUB RadixSort, keeps diagonal self-loops (g, g))
// ---------------------------------------------------------------------------

struct MpxCoarseLevel {
    i64 n = 0;
    i64 nnz = 0;
    i64 C = 0;
    MpxDevBuf indptr;
    MpxDevBuf indices;
    MpxDevBuf data;
    MpxDevBuf k_acc;
    MpxDevBuf k_sub;
    MpxDevBuf k_norm;
    MpxDevBuf P;

    explicit MpxCoarseLevel(cudaStream_t s = nullptr)
        : indptr(s), indices(s), data(s), k_acc(s), k_sub(s), k_norm(s), P(s) {
    }
};

__global__ void mpx_agg_project_p_kernel(const u64* __restrict__ sorted_rv,
                                         const i64* __restrict__ cstart,
                                         const int* __restrict__ P_fine,
                                         i64 n_next, int* __restrict__ P_next) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 g = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         g < n_next; g += stride) {
        const int v = static_cast<int>(sorted_rv[cstart[g]] & 0xffffffffull);
        P_next[g] = P_fine[v];
    }
}

__global__ void mpx_agg_windows_kernel(const u64* __restrict__ sorted_rv,
                                       const i64* __restrict__ cstart,
                                       const i64* __restrict__ cend,
                                       const i64* __restrict__ indptr,
                                       i64 n_next, i64* __restrict__ window) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 g = warp0; g < n_next; g += nwarps) {
        const i64 b = cstart[g], e = cend[g];
        i64 acc = 0;
        for (i64 i = b + lane; i < e; i += kWarp) {
            const int v = static_cast<int>(sorted_rv[i] & 0xffffffffull);
            acc += indptr[v + 1] - indptr[v];
        }
        acc = warp_sum(acc);
        if (lane == 0) window[g] = acc;
    }
}

__global__ void mpx_agg_member_degs_kernel(const u64* __restrict__ sorted_rv,
                                           i64 m_lo, i64 n_mem,
                                           const i64* __restrict__ indptr,
                                           i64* __restrict__ degs) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_mem; i += stride) {
        const int v = static_cast<int>(sorted_rv[m_lo + i] & 0xffffffffull);
        degs[i] = indptr[v + 1] - indptr[v];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) degs[n_mem] = 0;
}

__global__ void mpx_agg_emit_normal_kernel(
    const u64* __restrict__ sorted_rv, i64 m_lo, i64 n_mem,
    const i64* __restrict__ m_off, const i64* __restrict__ indptr,
    const int* __restrict__ indices, const double* __restrict__ data,
    const int* __restrict__ R, u64* __restrict__ keys,
    double* __restrict__ vals, int* __restrict__ heavy_idx,
    int* __restrict__ n_heavy) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 i = warp0; i < n_mem; i += nwarps) {
        const u64 rv = sorted_rv[m_lo + i];
        const u64 g = rv >> 32;
        const int v = static_cast<int>(rv & 0xffffffffull);
        const i64 b = indptr[v], e = indptr[v + 1];
        const i64 len = e - b;
        if (len > kHeavyRowDeg) {
            if (lane == 0) {
                const int p = atomicAdd(n_heavy, 1);
                heavy_idx[p] = static_cast<int>(i);
            }
            continue;
        }
        const i64 dst0 = m_off[i];
        for (i64 k = lane; k < len; k += kWarp) {
            const double w = __ldcs(&data[b + k]);
            if (w > 0.0) {
                const int h = R[__ldcs(&indices[b + k])];
                keys[dst0 + k] =
                    (g << 32) | static_cast<u64>(static_cast<u32>(h));
                vals[dst0 + k] = w;
            } else {
                keys[dst0 + k] = ~0ull;
                vals[dst0 + k] = 0.0;
            }
        }
    }
}

__global__ void mpx_agg_emit_heavy_kernel(
    const u64* __restrict__ sorted_rv, i64 m_lo,
    const int* __restrict__ heavy_idx, int n_heavy,
    const i64* __restrict__ m_off, const i64* __restrict__ indptr,
    const int* __restrict__ indices, const double* __restrict__ data,
    const int* __restrict__ R, u64* __restrict__ keys,
    double* __restrict__ vals) {
    for (int hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
        const i64 i = heavy_idx[hi];
        const u64 rv = sorted_rv[m_lo + i];
        const u64 g = rv >> 32;
        const int v = static_cast<int>(rv & 0xffffffffull);
        const i64 b = indptr[v], e = indptr[v + 1];
        const i64 len = e - b;
        const i64 dst0 = m_off[i];
        for (i64 k = threadIdx.x; k < len; k += blockDim.x) {
            const double w = __ldcs(&data[b + k]);
            if (w > 0.0) {
                const int h = R[__ldcs(&indices[b + k])];
                keys[dst0 + k] =
                    (g << 32) | static_cast<u64>(static_cast<u32>(h));
                vals[dst0 + k] = w;
            } else {
                keys[dst0 + k] = ~0ull;
                vals[dst0 + k] = 0.0;
            }
        }
    }
}

__global__ void mpx_agg_emit_edge_slice_kernel(const int* __restrict__ indices,
                                               const double* __restrict__ data,
                                               const int* __restrict__ R,
                                               i64 edge_b, i64 len, u64 g_shift,
                                               u64* __restrict__ keys,
                                               double* __restrict__ vals) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 k = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         k < len; k += stride) {
        const double w = __ldcs(&data[edge_b + k]);
        if (w > 0.0) {
            const int h = R[__ldcs(&indices[edge_b + k])];
            keys[k] = g_shift | static_cast<u64>(static_cast<u32>(h));
            vals[k] = w;
        } else {
            keys[k] = ~0ull;
            vals[k] = 0.0;
        }
    }
}

__global__ void mpx_agg_count_deg_kernel(const int* __restrict__ out_g,
                                         i64 n_uniq, i64* __restrict__ deg) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_uniq; i += stride) {
        const int g = out_g[i];
        if (i == 0 || out_g[i - 1] != g) {
            i64 lo = i, hi = n_uniq;
            while (lo + 1 < hi) {
                const i64 mid = lo + ((hi - lo) >> 1);
                if (out_g[mid] == g)
                    lo = mid;
                else
                    hi = mid;
            }
            deg[g] += hi - i;
        }
    }
}

__global__ void mpx_lower_bound_i32_kernel(const int* __restrict__ arr, i64 lo,
                                           i64 hi, int target,
                                           i64* __restrict__ out) {
    while (lo < hi) {
        const i64 mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < target)
            lo = mid + 1;
        else
            hi = mid;
    }
    *out = lo;
}

struct MpxAggChunkOut {
    MpxDevBuf g_buf;
    MpxDevBuf h_buf;
    MpxDevBuf w_buf;
    i64 n_uniq = 0;

    explicit MpxAggChunkOut(cudaStream_t s = nullptr)
        : g_buf(s), h_buf(s), w_buf(s) {
    }
};

// Sort+reduce (ka[0..count), va[0..count)) into chunk output (g, h, w).
inline MpxAggChunkOut mpx_agg_sort_reduce_chunk(u64* ka, u64* kb, double* va,
                                                double* vb, i64 count,
                                                MpxWorkspace& ws,
                                                cudaStream_t s) {
    MpxAggChunkOut out(s);
    if (count <= 0) return out;

    int* d_flg = ws.i32_a.as<int>(static_cast<std::size_t>(count + 1));
    i64* d_rnk = ws.i64_a.as<i64>(static_cast<std::size_t>(count + 1));
    i64* d_st = ws.i64_b.as<i64>(static_cast<std::size_t>(count + 1));
    int* cnts = ws.counters.as<int>(8);

    std::size_t tb_sort = 0, tb_scan = 0;
    {
        cub::DoubleBuffer<u64> dk(ka, kb);
        cub::DoubleBuffer<double> dv(va, vb);
        cuda_check(
            cub::DeviceRadixSort::SortPairs(
                nullptr, tb_sort, dk, dv, cub_items(count, "agg sort"), 0, 64),
            "mpx_agg_sort_reduce: sort query");
        cuda_check(
            cub::DeviceScan::ExclusiveSum(nullptr, tb_scan, d_flg, d_rnk,
                                          cub_items(count + 1, "agg scan")),
            "mpx_agg_sort_reduce: scan query");
    }
    const std::size_t tb = std::max(tb_sort, tb_scan);
    void* cub_p = ws.cub_tmp.as<std::uint8_t>(std::max<std::size_t>(tb, 1));

    cub::DoubleBuffer<u64> dk(ka, kb);
    cub::DoubleBuffer<double> dv(va, vb);
    std::size_t tmp_b = tb;
    cuda_check(
        cub::DeviceRadixSort::SortPairs(cub_p, tmp_b, dk, dv,
                                        cub_items(count, "agg sort"), 0, 64, s),
        "mpx_agg_sort_reduce: sort");

    mpx_mark_unique_u64_kernel<<<grid_items(count), kBlock, 0, s>>>(
        dk.Current(), count, d_flg);
    CUDA_CHECK_LAST_ERROR(mpx_mark_unique_u64_kernel);

    tmp_b = tb;
    cuda_check(
        cub::DeviceScan::ExclusiveSum(cub_p, tmp_b, d_flg, d_rnk,
                                      cub_items(count + 1, "agg scan"), s),
        "mpx_agg_sort_reduce: scan");

    mpx_find_valid_end_kernel<<<1, 1, 0, s>>>(dk.Current(), count, d_st);
    CUDA_CHECK_LAST_ERROR(mpx_find_valid_end_kernel);

    i64 h_n_uniq = 0, h_valid_end = 0;
    cuda_check(cudaMemcpyAsync(&h_n_uniq, d_rnk + count, sizeof(i64),
                               cudaMemcpyDeviceToHost, s),
               "mpx_agg_sort_reduce: read n_uniq");
    cuda_check(cudaMemcpyAsync(&h_valid_end, d_st, sizeof(i64),
                               cudaMemcpyDeviceToHost, s),
               "mpx_agg_sort_reduce: read valid_end");
    cuda_check(cudaStreamSynchronize(s), "mpx_agg_sort_reduce: sync unique");

    out.n_uniq = h_n_uniq;
    if (h_n_uniq <= 0) return out;

    mpx_scatter_starts_kernel<<<grid_items(count), kBlock, 0, s>>>(d_flg, d_rnk,
                                                                   count, d_st);
    CUDA_CHECK_LAST_ERROR(mpx_scatter_starts_kernel);

    int* out_g = out.g_buf.as<int>(static_cast<std::size_t>(h_n_uniq));
    int* out_h = out.h_buf.as<int>(static_cast<std::size_t>(h_n_uniq));
    double* out_w = out.w_buf.as<double>(static_cast<std::size_t>(h_n_uniq));

    cuda_check(cudaMemsetAsync(cnts, 0, sizeof(int), s),
               "mpx_agg_sort_reduce: clear n_heavy");
    mpx_hub_reduce_normal_kernel<<<grid_rows(h_n_uniq), kBlock, 0, s>>>(
        dk.Current(), dv.Current(), d_st, h_n_uniq, h_valid_end, out_g, out_h,
        out_w, d_flg, cnts);
    CUDA_CHECK_LAST_ERROR(mpx_hub_reduce_normal_kernel);

    int h_nh = 0;
    cuda_check(
        cudaMemcpyAsync(&h_nh, cnts, sizeof(int), cudaMemcpyDeviceToHost, s),
        "mpx_agg_sort_reduce: read n_heavy");
    cuda_check(cudaStreamSynchronize(s), "mpx_agg_sort_reduce: sync heavy");
    if (h_nh > 0) {
        const unsigned gh = grid_resident(h_nh, 1, 1);
        mpx_hub_reduce_heavy_kernel<<<gh, kTreeThreads, 0, s>>>(
            dk.Current(), dv.Current(), d_st, h_n_uniq, h_valid_end, d_flg,
            h_nh, out_g, out_h, out_w);
        CUDA_CHECK_LAST_ERROR(mpx_hub_reduce_heavy_kernel);
    }
    return out;
}

__global__ void mpx_repack_gh_keys_kernel(const int* __restrict__ in_g,
                                          const int* __restrict__ in_h,
                                          i64 count, u64* __restrict__ keys) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        keys[i] = (static_cast<u64>(static_cast<u32>(in_g[i])) << 32) |
                  static_cast<u64>(static_cast<u32>(in_h[i]));
    }
}

// Bounded-VRAM merge of sorted partial chunks for a single giant coarse row
// g_lo. Partitions column range [0, n_next) into windows of width
// kMpxHubChunkEdges / 2 so every CUB sort/reduce processes <= kMpxHubChunkEdges
// items and peak workspace stays strictly bounded.
inline void mpx_merge_giant_partials(std::vector<MpxAggChunkOut>& partials,
                                     i64 n_next,
                                     std::vector<MpxAggChunkOut>& out_chunks,
                                     MpxWorkspace& ws, cudaStream_t s) {
    if (partials.empty()) return;
    if (partials.size() == 1) {
        if (partials[0].n_uniq > 0)
            out_chunks.push_back(std::move(partials[0]));
        partials.clear();
        return;
    }

    constexpr i64 kWin = kMpxHubChunkEdges / 2;
    struct Slice {
        std::size_t p_idx;
        i64 lb;
        i64 len;
    };

    std::vector<i64> p_pos(partials.size(), 0);

    for (i64 h_lo = 0; h_lo < n_next; h_lo += kWin) {
        const i64 h_hi = std::min(h_lo + kWin, n_next);
        i64* d_ub = ws.i64_a.as<i64>(1);
        std::vector<Slice> slices;
        for (std::size_t pi = 0; pi < partials.size(); ++pi) {
            const auto& p = partials[pi];
            const i64 lb = p_pos[pi];
            if (lb >= p.n_uniq) continue;
            i64 ub = p.n_uniq;
            if (h_hi < n_next) {
                mpx_lower_bound_i32_kernel<<<1, 1, 0, s>>>(
                    p.h_buf.data<int>(), lb, p.n_uniq, static_cast<int>(h_hi),
                    d_ub);
                CUDA_CHECK_LAST_ERROR(mpx_lower_bound_i32_kernel);
                cuda_check(cudaMemcpyAsync(&ub, d_ub, sizeof(i64),
                                           cudaMemcpyDeviceToHost, s),
                           "mpx_merge_giant_partials: read ub");
                cuda_check(cudaStreamSynchronize(s),
                           "mpx_merge_giant_partials: sync ub");
            }
            p_pos[pi] = ub;
            if (ub > lb) slices.push_back({pi, lb, ub - lb});
        }
        if (slices.empty()) continue;

        MpxAggChunkOut acc(s);
        std::size_t si = 0;
        while (si < slices.size()) {
            if (acc.n_uniq == 0 && slices.size() - si == 1 &&
                slices[si].lb == 0 &&
                slices[si].len == partials[slices[si].p_idx].n_uniq) {
                acc = std::move(partials[slices[si].p_idx]);
                break;
            }
            i64 batch_tot = acc.n_uniq;
            std::size_t sj = si;
            while (sj < slices.size()) {
                if (sj > si && batch_tot + slices[sj].len > kMpxHubChunkEdges)
                    break;
                batch_tot += slices[sj].len;
                ++sj;
            }
            u64* ka = ws.u64_a.as<u64>(static_cast<std::size_t>(batch_tot));
            u64* kb = ws.u64_b.as<u64>(static_cast<std::size_t>(batch_tot));
            double* va =
                ws.f64_a.as<double>(static_cast<std::size_t>(batch_tot));
            double* vb =
                ws.f64_b.as<double>(static_cast<std::size_t>(batch_tot));

            i64 off = 0;
            if (acc.n_uniq > 0) {
                mpx_repack_gh_keys_kernel<<<grid_items(acc.n_uniq), kBlock, 0,
                                            s>>>(acc.g_buf.data<int>(),
                                                 acc.h_buf.data<int>(),
                                                 acc.n_uniq, ka);
                CUDA_CHECK_LAST_ERROR(mpx_repack_gh_keys_kernel);
                cuda_check(
                    cudaMemcpyAsync(
                        va, acc.w_buf.data<double>(),
                        static_cast<std::size_t>(acc.n_uniq) * sizeof(double),
                        cudaMemcpyDeviceToDevice, s),
                    "mpx_merge_giant_partials: copy acc w");
                off = acc.n_uniq;
            }
            for (std::size_t k = si; k < sj; ++k) {
                const auto& sl = slices[k];
                const auto& p = partials[sl.p_idx];
                mpx_repack_gh_keys_kernel<<<grid_items(sl.len), kBlock, 0, s>>>(
                    p.g_buf.data<int>() + sl.lb, p.h_buf.data<int>() + sl.lb,
                    sl.len, ka + off);
                CUDA_CHECK_LAST_ERROR(mpx_repack_gh_keys_kernel);
                cuda_check(
                    cudaMemcpyAsync(
                        va + off, p.w_buf.data<double>() + sl.lb,
                        static_cast<std::size_t>(sl.len) * sizeof(double),
                        cudaMemcpyDeviceToDevice, s),
                    "mpx_merge_giant_partials: copy slice w");
                off += sl.len;
            }
            acc = mpx_agg_sort_reduce_chunk(ka, kb, va, vb, batch_tot, ws, s);
            si = sj;
        }
        if (acc.n_uniq > 0) out_chunks.push_back(std::move(acc));
    }
    partials.clear();
}

inline MpxCoarseLevel mpx_aggregate(const i64* indptr, const int* indices,
                                    const double* data, const MpxKAcc* k_acc,
                                    const double* k_sub, bool has_subfloor,
                                    const int* P_fine, const int* R, i64 n,
                                    i64 nnz, int L, i64 n_next, i64 C_fine,
                                    MpxWorkspace& ws, cudaStream_t s) {
    MpxCoarseLevel lvl(s);
    lvl.n = n_next;
    lvl.C = C_fine;

    MpxKAcc* k_next =
        lvl.k_acc.as<MpxKAcc>(static_cast<std::size_t>(n_next) * L);
    double* ksub_next =
        has_subfloor
            ? lvl.k_sub.as<double>(static_cast<std::size_t>(n_next) * L)
            : nullptr;
    double* kn_next =
        lvl.k_norm.as<double>(static_cast<std::size_t>(n_next) * L);
    int* p_next = lvl.P.as<int>(static_cast<std::size_t>(n_next));
    i64* ip_next = lvl.indptr.as<i64>(static_cast<std::size_t>(n_next + 1));

    // Step 1: contract (k_acc, k_sub) -> (k_next, ksub_next, kn_next) and
    // preserve grouping.
    u64* tmp_sorted = nullptr;
    i64* tmp_cstart = nullptr;
    i64* tmp_cend = nullptr;
    mpx_compute_K_from_P(n, L, n_next, R, k_acc, k_next, nullptr, ws, s,
                         &tmp_sorted, &tmp_cstart, &tmp_cend,
                         has_subfloor ? k_sub : nullptr, ksub_next, kn_next,
                         has_subfloor);

    MpxDevBuf mem_sorted_buf(s), mem_cstart_buf(s), mem_cend_buf(s);
    u64* mem_sorted = mem_sorted_buf.as<u64>(static_cast<std::size_t>(n));
    i64* mem_cstart = mem_cstart_buf.as<i64>(static_cast<std::size_t>(n_next));
    i64* mem_cend = mem_cend_buf.as<i64>(static_cast<std::size_t>(n_next));
    cuda_check(cudaMemcpyAsync(mem_sorted, tmp_sorted,
                               static_cast<std::size_t>(n) * sizeof(u64),
                               cudaMemcpyDeviceToDevice, s),
               "mpx_aggregate: copy sorted_rv");
    cuda_check(cudaMemcpyAsync(mem_cstart, tmp_cstart,
                               static_cast<std::size_t>(n_next) * sizeof(i64),
                               cudaMemcpyDeviceToDevice, s),
               "mpx_aggregate: copy cstart");
    cuda_check(cudaMemcpyAsync(mem_cend, tmp_cend,
                               static_cast<std::size_t>(n_next) * sizeof(i64),
                               cudaMemcpyDeviceToDevice, s),
               "mpx_aggregate: copy cend");

    mpx_agg_project_p_kernel<<<grid_items(n_next), kBlock, 0, s>>>(
        mem_sorted, mem_cstart, P_fine, n_next, p_next);
    CUDA_CHECK_LAST_ERROR(mpx_agg_project_p_kernel);

    if (nnz == 0) {
        cuda_check(cudaMemsetAsync(
                       ip_next, 0,
                       static_cast<std::size_t>(n_next + 1) * sizeof(i64), s),
                   "mpx_aggregate: zero indptr");
        lvl.nnz = 0;
        return lvl;
    }

    // Step 2: window sizes per coarse vertex g.
    i64* d_win = ws.i64_a.as<i64>(static_cast<std::size_t>(n_next));
    mpx_agg_windows_kernel<<<grid_rows(n_next), kBlock, 0, s>>>(
        mem_sorted, mem_cstart, mem_cend, indptr, n_next, d_win);
    CUDA_CHECK_LAST_ERROR(mpx_agg_windows_kernel);

    std::vector<i64> h_win(static_cast<std::size_t>(n_next));
    std::vector<i64> h_cstart(static_cast<std::size_t>(n_next));
    std::vector<i64> h_cend(static_cast<std::size_t>(n_next));
    cuda_check(cudaMemcpyAsync(h_win.data(), d_win,
                               static_cast<std::size_t>(n_next) * sizeof(i64),
                               cudaMemcpyDeviceToHost, s),
               "mpx_aggregate: copy windows");
    cuda_check(cudaMemcpyAsync(h_cstart.data(), mem_cstart,
                               static_cast<std::size_t>(n_next) * sizeof(i64),
                               cudaMemcpyDeviceToHost, s),
               "mpx_aggregate: copy h_cstart");
    cuda_check(cudaMemcpyAsync(h_cend.data(), mem_cend,
                               static_cast<std::size_t>(n_next) * sizeof(i64),
                               cudaMemcpyDeviceToHost, s),
               "mpx_aggregate: copy h_cend");
    cuda_check(cudaStreamSynchronize(s), "mpx_aggregate: sync windows");

    // Step 3: contract coarse rows in bounded-VRAM chunks.
    std::vector<MpxAggChunkOut> chunks;
    i64 g_lo = 0;
    while (g_lo < n_next) {
        i64 g_hi = g_lo;
        i64 ch_edges = 0;
        while (g_hi < n_next) {
            const i64 w = h_win[static_cast<std::size_t>(g_hi)];
            if (g_hi > g_lo && ch_edges + w > kMpxHubChunkEdges) break;
            ch_edges += w;
            ++g_hi;
        }
        if (ch_edges == 0) {
            g_lo = g_hi;
            continue;
        }

        if (ch_edges <= kMpxHubChunkEdges) {
            const i64 m_lo = h_cstart[static_cast<std::size_t>(g_lo)];
            const i64 m_hi = h_cend[static_cast<std::size_t>(g_hi - 1)];
            const i64 n_mem = m_hi - m_lo;

            i64* d_mdeg = ws.i64_a.as<i64>(static_cast<std::size_t>(n_mem + 1));
            i64* d_moff = ws.i64_b.as<i64>(static_cast<std::size_t>(n_mem + 1));
            std::size_t tb = 0;
            cuda_check(cub::DeviceScan::ExclusiveSum(
                           nullptr, tb, d_mdeg, d_moff,
                           cub_items(n_mem + 1, "agg moff scan")),
                       "mpx_aggregate: moff query");
            void* cub_p =
                ws.cub_tmp.as<std::uint8_t>(std::max<std::size_t>(tb, 1));

            mpx_agg_member_degs_kernel<<<grid_items(n_mem), kBlock, 0, s>>>(
                mem_sorted, m_lo, n_mem, indptr, d_mdeg);
            CUDA_CHECK_LAST_ERROR(mpx_agg_member_degs_kernel);
            cuda_check(cub::DeviceScan::ExclusiveSum(
                           cub_p, tb, d_mdeg, d_moff,
                           cub_items(n_mem + 1, "agg moff scan"), s),
                       "mpx_aggregate: moff scan");

            u64* ka = ws.u64_a.as<u64>(static_cast<std::size_t>(ch_edges));
            u64* kb = ws.u64_b.as<u64>(static_cast<std::size_t>(ch_edges));
            double* va =
                ws.f64_a.as<double>(static_cast<std::size_t>(ch_edges));
            double* vb =
                ws.f64_b.as<double>(static_cast<std::size_t>(ch_edges));
            int* h_idx = ws.i32_a.as<int>(static_cast<std::size_t>(n_mem));
            int* cnts = ws.counters.as<int>(8);

            cuda_check(cudaMemsetAsync(cnts, 0, sizeof(int), s),
                       "mpx_aggregate: clear n_heavy mem");
            mpx_agg_emit_normal_kernel<<<grid_rows(n_mem), kBlock, 0, s>>>(
                mem_sorted, m_lo, n_mem, d_moff, indptr, indices, data, R, ka,
                va, h_idx, cnts);
            CUDA_CHECK_LAST_ERROR(mpx_agg_emit_normal_kernel);

            int h_nh = 0;
            cuda_check(cudaMemcpyAsync(&h_nh, cnts, sizeof(int),
                                       cudaMemcpyDeviceToHost, s),
                       "mpx_aggregate: read n_heavy mem");
            cuda_check(cudaStreamSynchronize(s),
                       "mpx_aggregate: sync n_heavy mem");
            if (h_nh > 0) {
                mpx_agg_emit_heavy_kernel<<<grid_resident(h_nh, 1, 2), kBlock,
                                            0, s>>>(mem_sorted, m_lo, h_idx,
                                                    h_nh, d_moff, indptr,
                                                    indices, data, R, ka, va);
                CUDA_CHECK_LAST_ERROR(mpx_agg_emit_heavy_kernel);
            }

            MpxAggChunkOut co =
                mpx_agg_sort_reduce_chunk(ka, kb, va, vb, ch_edges, ws, s);
            if (co.n_uniq > 0) chunks.push_back(std::move(co));
        } else {
            // Single giant coarse vertex g_lo: sub-chunk its members/edges.
            const i64 m_lo = h_cstart[static_cast<std::size_t>(g_lo)];
            const i64 m_hi = h_cend[static_cast<std::size_t>(g_lo)];
            const i64 n_mem = m_hi - m_lo;
            i64* d_mdeg = ws.i64_a.as<i64>(static_cast<std::size_t>(n_mem + 1));
            mpx_agg_member_degs_kernel<<<grid_items(n_mem), kBlock, 0, s>>>(
                mem_sorted, m_lo, n_mem, indptr, d_mdeg);
            CUDA_CHECK_LAST_ERROR(mpx_agg_member_degs_kernel);

            std::vector<i64> h_mdeg(static_cast<std::size_t>(n_mem));
            cuda_check(
                cudaMemcpyAsync(h_mdeg.data(), d_mdeg,
                                static_cast<std::size_t>(n_mem) * sizeof(i64),
                                cudaMemcpyDeviceToHost, s),
                "mpx_aggregate: copy giant mdeg");
            cuda_check(cudaStreamSynchronize(s),
                       "mpx_aggregate: sync giant mdeg");

            std::vector<MpxAggChunkOut> partials;
            i64 partials_tot = 0;
            i64 next_fold_at = kMpxHubChunkEdges / 2;
            auto push_partial = [&](MpxAggChunkOut&& po) {
                if (po.n_uniq <= 0) return;
                partials_tot += po.n_uniq;
                partials.push_back(std::move(po));
                if (partials.size() >= 2 && partials_tot >= next_fold_at) {
                    std::vector<MpxAggChunkOut> folded;
                    mpx_merge_giant_partials(partials, n_next, folded, ws, s);
                    partials = std::move(folded);
                    partials_tot = 0;
                    for (const auto& f : partials) partials_tot += f.n_uniq;
                    next_fold_at =
                        std::max<i64>(kMpxHubChunkEdges / 2, 2 * partials_tot);
                }
            };
            i64 mi = 0;
            while (mi < n_mem) {
                i64 mj = mi;
                i64 sub_edges = 0;
                while (mj < n_mem) {
                    const i64 d = h_mdeg[static_cast<std::size_t>(mj)];
                    if (mj > mi && sub_edges + d > kMpxHubChunkEdges) break;
                    sub_edges += d;
                    ++mj;
                }
                if (sub_edges == 0) {
                    mi = mj;
                    continue;
                }
                if (sub_edges <= kMpxHubChunkEdges) {
                    const i64 sub_n = mj - mi;
                    std::vector<i64> h_off(static_cast<std::size_t>(sub_n) + 1,
                                           0);
                    for (i64 k = 0; k < sub_n; ++k)
                        h_off[static_cast<std::size_t>(k) + 1] =
                            h_off[static_cast<std::size_t>(k)] +
                            h_mdeg[static_cast<std::size_t>(mi + k)];
                    i64* d_moff =
                        ws.i64_b.as<i64>(static_cast<std::size_t>(sub_n + 1));
                    cuda_check(cudaMemcpyAsync(d_moff, h_off.data(),
                                               h_off.size() * sizeof(i64),
                                               cudaMemcpyHostToDevice, s),
                               "mpx_aggregate: upload sub moff");
                    u64* ka =
                        ws.u64_a.as<u64>(static_cast<std::size_t>(sub_edges));
                    u64* kb =
                        ws.u64_b.as<u64>(static_cast<std::size_t>(sub_edges));
                    double* va = ws.f64_a.as<double>(
                        static_cast<std::size_t>(sub_edges));
                    double* vb = ws.f64_b.as<double>(
                        static_cast<std::size_t>(sub_edges));
                    int* h_idx =
                        ws.i32_a.as<int>(static_cast<std::size_t>(sub_n));
                    int* cnts = ws.counters.as<int>(8);
                    cuda_check(cudaMemsetAsync(cnts, 0, sizeof(int), s),
                               "mpx_aggregate: clear sub heavy");
                    mpx_agg_emit_normal_kernel<<<grid_rows(sub_n), kBlock, 0,
                                                 s>>>(
                        mem_sorted, m_lo + mi, sub_n, d_moff, indptr, indices,
                        data, R, ka, va, h_idx, cnts);
                    CUDA_CHECK_LAST_ERROR(mpx_agg_emit_normal_kernel);
                    int h_nh = 0;
                    cuda_check(cudaMemcpyAsync(&h_nh, cnts, sizeof(int),
                                               cudaMemcpyDeviceToHost, s),
                               "mpx_aggregate: read sub heavy");
                    cuda_check(cudaStreamSynchronize(s),
                               "mpx_aggregate: sync sub heavy");
                    if (h_nh > 0) {
                        mpx_agg_emit_heavy_kernel<<<grid_resident(h_nh, 1, 2),
                                                    kBlock, 0, s>>>(
                            mem_sorted, m_lo + mi, h_idx, h_nh, d_moff, indptr,
                            indices, data, R, ka, va);
                        CUDA_CHECK_LAST_ERROR(mpx_agg_emit_heavy_kernel);
                    }
                    MpxAggChunkOut po = mpx_agg_sort_reduce_chunk(
                        ka, kb, va, vb, sub_edges, ws, s);
                    push_partial(std::move(po));
                } else {
                    // Single mega-hub member v with deg > kMpxHubChunkEdges.
                    u64 h_rv = 0;
                    cuda_check(
                        cudaMemcpyAsync(&h_rv, mem_sorted + m_lo + mi,
                                        sizeof(u64), cudaMemcpyDeviceToHost, s),
                        "mpx_aggregate: read mega rv");
                    cuda_check(cudaStreamSynchronize(s),
                               "mpx_aggregate: sync mega rv");
                    const int v = static_cast<int>(h_rv & 0xffffffffull);
                    i64 h_be[2] = {0, 0};
                    cuda_check(
                        cudaMemcpyAsync(h_be, indptr + v, 2 * sizeof(i64),
                                        cudaMemcpyDeviceToHost, s),
                        "mpx_aggregate: read mega bounds");
                    cuda_check(cudaStreamSynchronize(s),
                               "mpx_aggregate: sync mega bounds");
                    const u64 g_shift = static_cast<u64>(static_cast<u32>(g_lo))
                                        << 32;
                    for (i64 eb = h_be[0]; eb < h_be[1];
                         eb += kMpxHubChunkEdges) {
                        const i64 slen =
                            std::min(kMpxHubChunkEdges, h_be[1] - eb);
                        u64* ka =
                            ws.u64_a.as<u64>(static_cast<std::size_t>(slen));
                        u64* kb =
                            ws.u64_b.as<u64>(static_cast<std::size_t>(slen));
                        double* va =
                            ws.f64_a.as<double>(static_cast<std::size_t>(slen));
                        double* vb =
                            ws.f64_b.as<double>(static_cast<std::size_t>(slen));
                        mpx_agg_emit_edge_slice_kernel<<<grid_items(slen),
                                                         kBlock, 0, s>>>(
                            indices, data, R, eb, slen, g_shift, ka, va);
                        CUDA_CHECK_LAST_ERROR(mpx_agg_emit_edge_slice_kernel);
                        MpxAggChunkOut po = mpx_agg_sort_reduce_chunk(
                            ka, kb, va, vb, slen, ws, s);
                        push_partial(std::move(po));
                    }
                }
                mi = mj;
            }
            mpx_merge_giant_partials(partials, n_next, chunks, ws, s);
        }
        g_lo = g_hi;
    }

    // Step 4: assemble final canonical CSR (indptr_next, indices_next,
    // data_next).
    i64* d_deg = ws.i64_a.as<i64>(static_cast<std::size_t>(n_next + 1));
    cuda_check(
        cudaMemsetAsync(d_deg, 0,
                        static_cast<std::size_t>(n_next + 1) * sizeof(i64), s),
        "mpx_aggregate: clear deg_next");
    i64 nnz_next = 0;
    for (const auto& ch : chunks) {
        mpx_agg_count_deg_kernel<<<grid_items(ch.n_uniq), kBlock, 0, s>>>(
            ch.g_buf.data<int>(), ch.n_uniq, d_deg);
        CUDA_CHECK_LAST_ERROR(mpx_agg_count_deg_kernel);
        nnz_next += ch.n_uniq;
    }

    std::size_t tb = 0;
    cuda_check(
        cub::DeviceScan::ExclusiveSum(nullptr, tb, d_deg, ip_next,
                                      cub_items(n_next + 1, "agg indptr scan")),
        "mpx_aggregate: indptr scan query");
    void* cub_p = ws.cub_tmp.as<std::uint8_t>(std::max<std::size_t>(tb, 1));
    cuda_check(cub::DeviceScan::ExclusiveSum(
                   cub_p, tb, d_deg, ip_next,
                   cub_items(n_next + 1, "agg indptr scan"), s),
               "mpx_aggregate: indptr scan");

    lvl.nnz = nnz_next;
    if (nnz_next == 0) {
        return lvl;
    }

    if (chunks.size() == 1) {
        lvl.indices = std::move(chunks[0].h_buf);
        lvl.data = std::move(chunks[0].w_buf);
    } else {
        int* idx_dst = lvl.indices.as<int>(static_cast<std::size_t>(nnz_next));
        double* w_dst = lvl.data.as<double>(static_cast<std::size_t>(nnz_next));
        i64 off = 0;
        for (const auto& ch : chunks) {
            cuda_check(cudaMemcpyAsync(
                           idx_dst + off, ch.h_buf.data<int>(),
                           static_cast<std::size_t>(ch.n_uniq) * sizeof(int),
                           cudaMemcpyDeviceToDevice, s),
                       "mpx_aggregate: copy chunk indices");
            cuda_check(cudaMemcpyAsync(
                           w_dst + off, ch.w_buf.data<double>(),
                           static_cast<std::size_t>(ch.n_uniq) * sizeof(double),
                           cudaMemcpyDeviceToDevice, s),
                       "mpx_aggregate: copy chunk data");
            off += ch.n_uniq;
        }
    }
    return lvl;
}

// ---------------------------------------------------------------------------
// Utility kernels for projection, init_labels compaction, and equality check
// ---------------------------------------------------------------------------

__global__ void mpx_project_up_kernel(const int* __restrict__ R_lvl,
                                      const int* __restrict__ P_coarse, i64 n,
                                      int* __restrict__ P_fine) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        P_fine[v] = P_coarse[R_lvl[v]];
    }
}

__global__ void mpx_cast_i32_to_i64_kernel(const int* __restrict__ src, i64 len,
                                           i64* __restrict__ dst) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < len; i += stride)
        dst[i] = static_cast<i64>(src[i]);
}

__global__ void mpx_check_init_pack_kernel(const int* __restrict__ init_p,
                                           i64 n, u64* __restrict__ keys,
                                           int* __restrict__ bad_flag) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        const int c = init_p[v];
        if (c < 0) atomicOr(bad_flag, 1);
        keys[v] = (static_cast<u64>(static_cast<u32>(c)) << 32) |
                  static_cast<u64>(static_cast<u32>(v));
    }
}

__global__ void mpx_scatter_compact_init_kernel(
    const u64* __restrict__ sorted_keys, const i64* __restrict__ rnk, i64 n,
    int* __restrict__ P_out) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const int v = static_cast<int>(sorted_keys[i] & 0xffffffffull);
        P_out[v] = static_cast<int>(rnk[i]);
    }
}

__global__ void mpx_mark_label_group_kernel(const u64* __restrict__ keys, i64 n,
                                            int* __restrict__ flags) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        flags[i] = (i > 0 && (keys[i] >> 32) != (keys[i - 1] >> 32)) ? 1 : 0;
    }
}

__global__ void mpx_check_equal_kernel(const int* __restrict__ a,
                                       const int* __restrict__ b, i64 n,
                                       int* __restrict__ diff_flag) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        if (a[v] != b[v]) global_store_relaxed(diff_flag, 1);
    }
}

inline i64 mpx_ingest_init_labels(const int* init_p, i64 n, int* P_out,
                                  MpxWorkspace& ws, cudaStream_t s) {
    if (n <= 0) return 0;
    u64* ka = ws.u64_a.as<u64>(static_cast<std::size_t>(n));
    u64* kb = ws.u64_b.as<u64>(static_cast<std::size_t>(n));
    int* flg = ws.i32_a.as<int>(static_cast<std::size_t>(n));
    i64* rnk = ws.i64_a.as<i64>(static_cast<std::size_t>(n));
    int* cnts = ws.counters.as<int>(8);

    cuda_check(cudaMemsetAsync(cnts, 0, sizeof(int), s),
               "mpx_ingest_init: clear bad_flag");
    mpx_check_init_pack_kernel<<<grid_items(n), kBlock, 0, s>>>(init_p, n, ka,
                                                                cnts);
    CUDA_CHECK_LAST_ERROR(mpx_check_init_pack_kernel);

    int h_bad = 0;
    cuda_check(
        cudaMemcpyAsync(&h_bad, cnts, sizeof(int), cudaMemcpyDeviceToHost, s),
        "mpx_ingest_init: read bad_flag");
    cuda_check(cudaStreamSynchronize(s), "mpx_ingest_init: sync bad_flag");
    if (h_bad)
        throw std::invalid_argument(
            "multiplex_leiden: init_labels must be non-negative");

    std::size_t tb_sort = 0, tb_scan = 0;
    {
        cub::DoubleBuffer<u64> dk(ka, kb);
        cuda_check(
            cub::DeviceRadixSort::SortKeys(
                nullptr, tb_sort, dk, cub_items(n, "init label sort"), 0, 64),
            "mpx_ingest_init: sort query");
        cuda_check(
            cub::DeviceScan::InclusiveSum(nullptr, tb_scan, flg, rnk,
                                          cub_items(n, "init label scan")),
            "mpx_ingest_init: scan query");
    }
    const std::size_t tb = std::max(tb_sort, tb_scan);
    void* cub_p = ws.cub_tmp.as<std::uint8_t>(std::max<std::size_t>(tb, 1));

    cub::DoubleBuffer<u64> dk(ka, kb);
    std::size_t tmp_b = tb;
    cuda_check(cub::DeviceRadixSort::SortKeys(
                   cub_p, tmp_b, dk, cub_items(n, "init label sort"), 0, 64, s),
               "mpx_ingest_init: sort");

    mpx_mark_label_group_kernel<<<grid_items(n), kBlock, 0, s>>>(dk.Current(),
                                                                 n, flg);
    CUDA_CHECK_LAST_ERROR(mpx_mark_label_group_kernel);

    tmp_b = tb;
    cuda_check(cub::DeviceScan::InclusiveSum(
                   cub_p, tmp_b, flg, rnk, cub_items(n, "init label scan"), s),
               "mpx_ingest_init: scan");

    mpx_scatter_compact_init_kernel<<<grid_items(n), kBlock, 0, s>>>(
        dk.Current(), rnk, n, P_out);
    CUDA_CHECK_LAST_ERROR(mpx_scatter_compact_init_kernel);

    i64 h_last = 0;
    cuda_check(cudaMemcpyAsync(&h_last, rnk + (n - 1), sizeof(i64),
                               cudaMemcpyDeviceToHost, s),
               "mpx_ingest_init: read C");
    cuda_check(cudaStreamSynchronize(s), "mpx_ingest_init: sync C");
    return h_last + 1;
}

inline bool mpx_partitions_equal(const int* a, const int* b, i64 n,
                                 MpxWorkspace& ws, cudaStream_t s) {
    if (n <= 0) return true;
    int* cnts = ws.counters.as<int>(8);
    cuda_check(cudaMemsetAsync(cnts, 0, sizeof(int), s),
               "mpx_partitions_equal: clear diff");
    mpx_check_equal_kernel<<<grid_items(n), kBlock, 0, s>>>(a, b, n, cnts);
    CUDA_CHECK_LAST_ERROR(mpx_check_equal_kernel);
    int h_diff = 0;
    cuda_check(
        cudaMemcpyAsync(&h_diff, cnts, sizeof(int), cudaMemcpyDeviceToHost, s),
        "mpx_partitions_equal: read diff");
    cuda_check(cudaStreamSynchronize(s), "mpx_partitions_equal: sync diff");
    return h_diff == 0;
}

// ---------------------------------------------------------------------------
// Public nanobind entrypoint: multiplex_leiden(...)
// ---------------------------------------------------------------------------

__global__ void mpx_validate_fused_inputs_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    const double* __restrict__ data, const double* __restrict__ alpha, i64 n,
    i64 nnz, int L, u32* __restrict__ err_flags) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    const i64 tid0 = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u32 local_err = 0u;
    if (tid0 == 0) {
        if (indptr[0] != 0 || indptr[n] != nnz) local_err |= kMpxErrIndptr;
    }
    for (i64 v = tid0; v < n; v += stride) {
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];
        if (b < 0 || e < b || e > nnz) local_err |= kMpxErrIndptr;
    }
    for (i64 j = tid0; j < nnz; j += stride) {
        const int u = indices[j];
        if (u < 0 || u >= n) local_err |= kMpxErrIndices;
        const double w = data[j];
        if (!isfinite(w) || w < 0.0) local_err |= kMpxErrData;
    }
    for (i64 l = tid0; l < L; l += stride) {
        const double a = alpha[l];
        if (!isfinite(a) || a < 0.0) local_err |= kMpxErrAlpha;
    }
    if (local_err) atomicOr(err_flags, local_err);
}

inline nb::tuple run_multiplex_leiden(
    nb::handle indptr_obj, nb::handle indices_obj, nb::handle data_obj,
    nb::handle k_norm_obj, nb::handle alpha_obj, int n_iterations,
    std::uint64_t seed, nb::object init_labels, nb::handle labels_out_obj,
    std::uintptr_t stream, bool directed = false) {
    auto indptr =
        mpx_cast_ndarray_noconvert<any_ro_array>(indptr_obj, "indptr");
    auto indices =
        mpx_cast_ndarray_noconvert<nb::ndarray<const int32_t, nb::c_contig>>(
            indices_obj, "indices");
    auto data =
        mpx_cast_ndarray_noconvert<nb::ndarray<const double, nb::c_contig>>(
            data_obj, "data");
    auto k_norm =
        mpx_cast_ndarray_noconvert<nb::ndarray<const double, nb::c_contig>>(
            k_norm_obj, "k_norm");
    auto alpha =
        mpx_cast_ndarray_noconvert<nb::ndarray<const double, nb::c_contig>>(
            alpha_obj, "alpha");
    auto labels_out =
        mpx_cast_ndarray_noconvert<nb::ndarray<int32_t, nb::c_contig>>(
            labels_out_obj, "labels_out");
    nb_require(indptr.ndim() == 1 && indptr.size() >= 1,
               "indptr must be 1-D with n + 1 entries");
    const i64 n = static_cast<i64>(indptr.size()) - 1;
    nb_require(n < kMaxVertices, "graph too large: n must be < 2^30");
    nb_require(indices.ndim() == 1 && data.ndim() == 1 &&
                   indices.size() == data.size(),
               "indices and data must be 1-D with equal length");
    const i64 nnz = static_cast<i64>(indices.size());
    nb_require(k_norm.ndim() == 2 && static_cast<i64>(k_norm.shape(0)) == n &&
                   k_norm.shape(1) >= 1,
               "k_norm must have shape (n, L) with L >= 1");
    const int L = static_cast<int>(k_norm.shape(1));
    nb_require(!directed || (L >= 2 && (L & 1) == 0),
               "directed k_norm must have shape (n, 2 * L_layers)");
    const int n_alpha = directed ? (L >> 1) : L;
    nb_require(alpha.ndim() == 1 && static_cast<int>(alpha.shape(0)) == n_alpha,
               "alpha must have shape (L,)");
    nb_require(
        labels_out.ndim() == 1 && static_cast<i64>(labels_out.size()) == n,
        "labels_out must be 1-D of length n");
    nb_require(n_iterations == -1 || n_iterations >= 0,
               "n_iterations must be -1 or >= 0");

    const int cur_dev = current_cuda_device();
    mpx_require_cpu_or_current_device(indptr, cur_dev, "indptr");
    mpx_require_current_device(indices, cur_dev, "indices");
    mpx_require_current_device(data, cur_dev, "data");
    mpx_require_current_device(k_norm, cur_dev, "k_norm");
    mpx_require_cpu_or_current_device(alpha, cur_dev, "alpha");
    mpx_require_current_device(labels_out, cur_dev, "labels_out");

    const bool indptr_is_i64 = (indptr.dtype() == nb::dtype<int64_t>());
    const bool indptr_is_i32 = (indptr.dtype() == nb::dtype<int32_t>());
    if (!indptr_is_i64 && !indptr_is_i32) {
        throw std::invalid_argument(
            "multiplex_leiden: indptr must be int64 or int32");
    }
    check_ptr_alignment(indptr.data(),
                        indptr_is_i64 ? alignof(int64_t) : alignof(int32_t),
                        "indptr");
    if (nnz > 0) {
        check_ptr_alignment(indices.data(), alignof(int32_t), "indices");
        check_ptr_alignment(data.data(), alignof(double), "data");
    }
    if (n > 0) {
        check_ptr_alignment(k_norm.data(), alignof(double), "k_norm");
        check_ptr_alignment(labels_out.data(), alignof(int32_t), "labels_out");
    }
    check_ptr_alignment(alpha.data(), alignof(double), "alpha");

    const auto s = (cudaStream_t)stream;

    // Optional init_labels extraction & device validation while GIL is held.
    // Keep any converted temporary array and host staging vector alive past
    // the final GPU synchronization (destroyed after CupyStreamScope and
    // MpxDevBufs sync stream s).
    std::optional<nb::ndarray<const int32_t, nb::c_contig>> init_arr_owner;
    std::vector<i64> h_ip;
    std::vector<cudaStream_t> init_producer_streams;
    if (!init_labels.is_none()) {
        // Allow strided int32 inputs, but never let a layout conversion
        // narrow distinct labels to the same community.
        nb::ndarray<const int32_t> raw_init;
        nb_require(nb::try_cast(init_labels, raw_init, /*convert=*/false),
                   "init_labels must have dtype int32");
        init_arr_owner.emplace(mpx_cast_ndarray_track_gpu_convert<
                               nb::ndarray<const int32_t, nb::c_contig>>(
            init_labels, cur_dev, init_producer_streams, "init_labels"));
        const auto& init_arr = *init_arr_owner;
        nb_require(
            init_arr.ndim() == 1 && static_cast<i64>(init_arr.size()) == n,
            "init_labels must be 1-D int32 array of length n");
        mpx_require_cpu_or_current_device(init_arr, cur_dev, "init_labels");
        if (n > 0) {
            check_ptr_alignment(init_arr.data(), alignof(int32_t),
                                "init_labels");
        }
    }
    if (n > 0 && !init_producer_streams.empty()) {
        mpx_order_streams_before(init_producer_streams, s);
    }

    CupyStreamScope stream_scope(s);
    MpxDevBuf init_copy_buf(s);
    const int* d_init = nullptr;
    if (init_arr_owner && n > 0) {
        const auto& init_arr = *init_arr_owner;
        if (init_arr.device_type() == nb::device::cpu::value) {
            int* dst = init_copy_buf.as<int>(static_cast<std::size_t>(n));
            cuda_check(
                cudaMemcpyAsync(dst, init_arr.data(),
                                static_cast<std::size_t>(n) * sizeof(int),
                                cudaMemcpyHostToDevice, s),
                "multiplex_leiden: upload init_labels");
            d_init = dst;
        } else {
            d_init = init_arr.data();
        }
    }

    // Prepare indptr as int64 device pointer.
    MpxDevBuf indptr64_buf(s);
    const i64* d_indptr = nullptr;
    if (indptr_is_i64) {
        if (indptr.device_type() == nb::device::cpu::value) {
            i64* dst = indptr64_buf.as<i64>(static_cast<std::size_t>(n + 1));
            cuda_check(
                cudaMemcpyAsync(dst, indptr.data(),
                                static_cast<std::size_t>(n + 1) * sizeof(i64),
                                cudaMemcpyHostToDevice, s),
                "multiplex_leiden: upload indptr");
            d_indptr = dst;
        } else {
            d_indptr = static_cast<const i64*>(indptr.data());
        }
    } else {
        i64* dst = indptr64_buf.as<i64>(static_cast<std::size_t>(n + 1));
        if (indptr.device_type() == nb::device::cpu::value) {
            h_ip.resize(static_cast<std::size_t>(n + 1));
            const auto* src = static_cast<const int32_t*>(indptr.data());
            for (i64 i = 0; i <= n; ++i)
                h_ip[static_cast<std::size_t>(i)] = src[i];
            cuda_check(
                cudaMemcpyAsync(dst, h_ip.data(), h_ip.size() * sizeof(i64),
                                cudaMemcpyHostToDevice, s),
                "multiplex_leiden: upload indptr32");
        } else {
            mpx_cast_i32_to_i64_kernel<<<grid_items(n + 1), kBlock, 0, s>>>(
                static_cast<const int*>(indptr.data()), n + 1, dst);
            CUDA_CHECK_LAST_ERROR(mpx_cast_i32_to_i64_kernel);
        }
        d_indptr = dst;
    }

    // Prepare alpha on device if passed from host.
    MpxDevBuf alpha_buf(s);
    const double* d_alpha = alpha.data();
    if (alpha.device_type() == nb::device::cpu::value) {
        double* dst = alpha_buf.as<double>(static_cast<std::size_t>(n_alpha));
        cuda_check(
            cudaMemcpyAsync(dst, alpha.data(),
                            static_cast<std::size_t>(n_alpha) * sizeof(double),
                            cudaMemcpyHostToDevice, s),
            "multiplex_leiden: upload alpha");
        d_alpha = dst;
    }

    const int* d_indices = indices.data();
    const double* d_data = data.data();
    const double* d_knorm = k_norm.data();
    int* d_labels_out = labels_out.data();

    MpxWorkspace ws(s);
    MpxDevBuf P_cur_buf(s), P_best_buf(s), P_cand_buf(s), k_acc0_buf(s),
        k_sub0_buf(s);
    int* P_cur =
        (n > 0) ? P_cur_buf.as<int>(static_cast<std::size_t>(n)) : nullptr;
    int* P_best =
        (n > 0) ? P_best_buf.as<int>(static_cast<std::size_t>(n)) : nullptr;
    int* P_cand =
        (n > 0) ? P_cand_buf.as<int>(static_cast<std::size_t>(n)) : nullptr;
    MpxKAcc* d_kacc0 =
        (n > 0) ? k_acc0_buf.as<MpxKAcc>(static_cast<std::size_t>(n) * L)
                : nullptr;
    double* d_ksub0 = nullptr;

    i64 best_C = n;
    double best_Q = 0.0;

    {
        nb::gil_scoped_release release;
        run_synced(s, [&] {
            int* d_flags = ws.counters.as<int>(8);
            cuda_check(cudaMemsetAsync(d_flags, 0, 2 * sizeof(int), s),
                       "multiplex_leiden: clear init flags");
            u32* d_err = reinterpret_cast<u32*>(d_flags + 1);
            const i64 n_chk =
                std::max<i64>(std::max<i64>(n, nnz), static_cast<i64>(n_alpha));
            mpx_validate_fused_inputs_kernel<<<grid_items(n_chk), kBlock, 0,
                                               s>>>(
                d_indptr, d_indices, d_data, d_alpha, n, nnz, n_alpha, d_err);
            CUDA_CHECK_LAST_ERROR(mpx_validate_fused_inputs_kernel);

            if (n > 0) {
                mpx_quantize_k_norm_kernel<<<grid_items(n * L), kBlock, 0, s>>>(
                    d_knorm, n * L, d_kacc0, d_flags, d_err);
                CUDA_CHECK_LAST_ERROR(mpx_quantize_k_norm_kernel);
            }

            u32 h_flags[2] = {0u, 0u};
            cuda_check(cudaMemcpyAsync(h_flags, d_flags, 2 * sizeof(u32),
                                       cudaMemcpyDeviceToHost, s),
                       "multiplex_leiden: read init flags");
            cuda_check(cudaStreamSynchronize(s),
                       "multiplex_leiden: sync init flags");
            mpx_throw_validation_error(h_flags[1], "multiplex_leiden");
            if (n == 0) return;
            const bool has_subfloor = (h_flags[0] != 0u);
            if (has_subfloor) {
                d_ksub0 =
                    k_sub0_buf.as<double>(static_cast<std::size_t>(n) * L);
                mpx_init_k_sub_kernel<<<grid_items(n * L), kBlock, 0, s>>>(
                    d_knorm, d_kacc0, n * L, d_ksub0);
                CUDA_CHECK_LAST_ERROR(mpx_init_k_sub_kernel);
            }

            // Isolated graph (nnz == 0): every vertex is its own community.
            if (nnz == 0) {
                mpx_iota_kernel<<<grid_items(n), kBlock, 0, s>>>(d_labels_out,
                                                                 n);
                CUDA_CHECK_LAST_ERROR(mpx_iota_kernel);
                best_C = n;
                best_Q = mpx_compute_quality(
                    d_indptr, d_indices, d_data, d_kacc0, d_ksub0, has_subfloor,
                    d_alpha, n, 0, L, d_labels_out, n, ws, s, directed);
                cuda_check(cudaStreamSynchronize(s),
                           "multiplex_leiden: sync empty");
                return;
            }

            // Initialize P_cur from init_labels or singletons.
            i64 C_cur = n;
            bool has_best = false;
            best_Q = -std::numeric_limits<double>::infinity();

            if (d_init != nullptr) {
                C_cur = mpx_ingest_init_labels(d_init, n, P_cur, ws, s);
                C_cur = mpx_cc_split(d_indptr, d_indices, d_data, n, nnz, P_cur,
                                     ws, s);
                mpx_rank_labels(P_cur, n, C_cur, P_best, ws, s);
                cuda_check(
                    cudaMemcpyAsync(P_cur, P_best,
                                    static_cast<std::size_t>(n) * sizeof(int),
                                    cudaMemcpyDeviceToDevice, s),
                    "multiplex_leiden: copy init P_best");
                best_C = C_cur;
                best_Q = mpx_compute_quality(
                    d_indptr, d_indices, d_data, d_kacc0, d_ksub0, has_subfloor,
                    d_alpha, n, nnz, L, P_best, best_C, ws, s, directed);
                has_best = true;
            } else {
                mpx_iota_kernel<<<grid_items(n), kBlock, 0, s>>>(P_cur, n);
                CUDA_CHECK_LAST_ERROR(mpx_iota_kernel);
            }

            if (n_iterations == 0) {
                if (!has_best) {
                    C_cur = mpx_cc_split(d_indptr, d_indices, d_data, n, nnz,
                                         P_cur, ws, s);
                    mpx_rank_labels(P_cur, n, C_cur, P_best, ws, s);
                    best_C = C_cur;
                    best_Q = mpx_compute_quality(d_indptr, d_indices, d_data,
                                                 d_kacc0, d_ksub0, has_subfloor,
                                                 d_alpha, n, nnz, L, P_best,
                                                 best_C, ws, s, directed);
                }
                cuda_check(
                    cudaMemcpyAsync(d_labels_out, P_best,
                                    static_cast<std::size_t>(n) * sizeof(int),
                                    cudaMemcpyDeviceToDevice, s),
                    "multiplex_leiden: write labels_out (0 iters)");
                cuda_check(cudaStreamSynchronize(s),
                           "multiplex_leiden: sync (0 iters)");
                return;
            }

            const u64 s64 =
                mix64(static_cast<u64>(seed) + 0x9E3779B97F4A7C15ull);
            const int max_iters =
                (n_iterations < 0) ? kMpxMaxItersUntilStable : n_iterations;

            for (int it = 0; it < max_iters; ++it) {
                // Working copy of level-0 partition for this iteration.
                MpxDevBuf P_work_buf(s);
                int* P_work = P_work_buf.as<int>(static_cast<std::size_t>(n));
                cuda_check(
                    cudaMemcpyAsync(P_work, P_cur,
                                    static_cast<std::size_t>(n) * sizeof(int),
                                    cudaMemcpyDeviceToDevice, s),
                    "multiplex_leiden: copy P_work");

                // Coarsening hierarchy: move -> refine -> aggregate.
                std::vector<MpxDevBuf> level_maps;
                std::vector<i64> level_ns;
                MpxCoarseLevel coarse(s);
                bool on_coarse = false;

                const i64* cur_ip = d_indptr;
                const int* cur_ix = d_indices;
                const double* cur_da = d_data;
                const MpxKAcc* cur_kn = d_kacc0;
                const double* cur_kn_f64 = d_knorm;
                const double* cur_ksub = d_ksub0;
                int* cur_P = P_work;
                i64 cur_n = n;
                i64 cur_nnz = nnz;
                i64 cur_C = C_cur;

                for (int lvl = 0; lvl < kMaxLevels; ++lvl) {
                    const int move_sweeps = (lvl == 0) ? 4 : 16;
                    auto [C_after, moves] = mpx_local_move(
                        cur_ip, cur_ix, cur_da, cur_kn, cur_kn_f64, cur_ksub,
                        has_subfloor, d_alpha, cur_n, L, cur_P, cur_C, s64,
                        static_cast<u32>(it), static_cast<u32>(lvl), kPhaseDown,
                        move_sweeps, ws, s, directed);
                    cur_C = C_after;
                    if (cur_C >= cur_n || lvl + 1 >= kMaxLevels) break;

                    MpxDevBuf R_buf(s);
                    int* R_lvl = R_buf.as<int>(static_cast<std::size_t>(cur_n));
                    i64 n_next = mpx_refine(
                        cur_ip, cur_ix, cur_da, cur_kn, cur_kn_f64, cur_ksub,
                        has_subfloor, d_alpha, cur_n, L, cur_P, cur_C, R_lvl,
                        s64, static_cast<u32>(it), static_cast<u32>(lvl), ws, s,
                        directed);

                    if (n_next >= cur_n) {
                        // Fallback: connected components of cur_P.
                        cuda_check(
                            cudaMemcpyAsync(
                                R_lvl, cur_P,
                                static_cast<std::size_t>(cur_n) * sizeof(int),
                                cudaMemcpyDeviceToDevice, s),
                            "multiplex_leiden: cc fallback copy");
                        n_next = mpx_cc_split(cur_ip, cur_ix, cur_da, cur_n,
                                              cur_nnz, R_lvl, ws, s);
                        if (n_next >= cur_n) break;
                    }

                    MpxCoarseLevel next_lvl = mpx_aggregate(
                        cur_ip, cur_ix, cur_da, cur_kn, cur_ksub, has_subfloor,
                        cur_P, R_lvl, cur_n, cur_nnz, L, n_next, cur_C, ws, s);

                    level_maps.push_back(std::move(R_buf));
                    level_ns.push_back(cur_n);

                    coarse = std::move(next_lvl);
                    on_coarse = true;
                    cur_ip = coarse.indptr.data<i64>();
                    cur_ix = coarse.indices.data<int>();
                    cur_da = coarse.data.data<double>();
                    cur_kn = coarse.k_acc.data<MpxKAcc>();
                    cur_kn_f64 = coarse.k_norm.data<double>();
                    cur_ksub =
                        has_subfloor ? coarse.k_sub.data<double>() : nullptr;
                    cur_P = coarse.P.data<int>();
                    cur_n = coarse.n;
                    cur_nnz = coarse.nnz;
                    cur_C = coarse.C;
                }

                // Project top-level partition back down to level 0.
                if (on_coarse) {
                    MpxDevBuf proj_a(s), proj_b(s);
                    const int* src_p = cur_P;
                    for (int l = static_cast<int>(level_maps.size()) - 1;
                         l >= 0; --l) {
                        const i64 fine_n =
                            level_ns[static_cast<std::size_t>(l)];
                        int* dst_p =
                            (l == 0)
                                ? P_work
                                : (((level_maps.size() - l) & 1)
                                       ? proj_a.as<int>(
                                             static_cast<std::size_t>(fine_n))
                                       : proj_b.as<int>(
                                             static_cast<std::size_t>(fine_n)));
                        mpx_project_up_kernel<<<grid_items(fine_n), kBlock, 0,
                                                s>>>(
                            level_maps[static_cast<std::size_t>(l)].data<int>(),
                            src_p, fine_n, dst_p);
                        CUDA_CHECK_LAST_ERROR(mpx_project_up_kernel);
                        src_p = dst_p;
                    }
                    // Free coarse level and maps before level-0 polish.
                    coarse = MpxCoarseLevel(s);
                    level_maps.clear();

                    // Level-0 boundary polish.
                    auto [C_pol, pol_moves] = mpx_local_move(
                        d_indptr, d_indices, d_data, d_kacc0, d_knorm, d_ksub0,
                        has_subfloor, d_alpha, n, L, P_work, cur_C, s64,
                        static_cast<u32>(it), 0u, kPhaseUp, 4, ws, s, directed);
                    cur_C = C_pol;
                }

                // Guarantee union-connectedness and canonical label order.
                const i64 C_new = mpx_cc_split(d_indptr, d_indices, d_data, n,
                                               nnz, P_work, ws, s);
                mpx_rank_labels(P_work, n, C_new, P_cand, ws, s);
                const double Q_new = mpx_compute_quality(
                    d_indptr, d_indices, d_data, d_kacc0, d_ksub0, has_subfloor,
                    d_alpha, n, nnz, L, P_cand, C_new, ws, s, directed);

                const double tol_q = 1e-6 * std::max(std::abs(best_Q), 1e-12);
                const bool improved = (!has_best) || (Q_new > best_Q + tol_q);
                const bool same =
                    has_best && mpx_partitions_equal(P_cand, P_best, n, ws, s);

                // A positive local gain in a small layer can disappear
                // when the global edge and null sums round to a tie.
                // Keep those moves without extending convergence.
                if (!has_best || (!same && Q_new >= best_Q)) {
                    cuda_check(cudaMemcpyAsync(
                                   P_best, P_cand,
                                   static_cast<std::size_t>(n) * sizeof(int),
                                   cudaMemcpyDeviceToDevice, s),
                               "multiplex_leiden: update P_best");
                    best_Q = Q_new;
                    best_C = C_new;
                    has_best = true;
                }

                cuda_check(
                    cudaMemcpyAsync(P_cur, P_best,
                                    static_cast<std::size_t>(n) * sizeof(int),
                                    cudaMemcpyDeviceToDevice, s),
                    "multiplex_leiden: update P_cur");
                C_cur = best_C;

                if (n_iterations < 0 && (same || !improved)) break;
            }

            cuda_check(
                cudaMemcpyAsync(d_labels_out, P_best,
                                static_cast<std::size_t>(n) * sizeof(int),
                                cudaMemcpyDeviceToDevice, s),
                "multiplex_leiden: write labels_out");
            cuda_check(cudaStreamSynchronize(s),
                       "multiplex_leiden: final sync");
        });
    }

    return nb::make_tuple(best_C, best_Q);
}

inline void register_multiplex_api(nb::module_& m) {
    m.def("multiplex_layer_stats", &run_multiplex_layer_stats, "indptr"_a,
          "indices"_a, "data"_a, "use_weights"_a, "k_out"_a, "stream"_a = 0,
          "val_shift"_a = 0);

    m.def("multiplex_fuse", &run_multiplex_fuse_impl, "layer_tuples"_a, "n"_a,
          "stream"_a = 0);

    m.def("multiplex_layer_modularity", &run_multiplex_layer_modularity,
          "indptr"_a, "indices"_a, "data"_a, "use_weights"_a, "labels"_a, "C"_a,
          "k_raw"_a, "volume"_a, "gamma"_a, "stream"_a = 0, "val_shift"_a = 0,
          "k_in_raw"_a = nb::none());

    m.def("multiplex_layer_cpm", &run_multiplex_layer_cpm, "indptr"_a,
          "indices"_a, "data"_a, "use_weights"_a, "labels"_a, "C"_a, "gamma"_a,
          "directed"_a = false, "stream"_a = 0, "val_shift"_a = 0,
          "scale_exp"_a = 0);

    m.def("multiplex_leiden", &run_multiplex_leiden, "indptr"_a, "indices"_a,
          "data"_a, "k_norm"_a, "alpha"_a, "n_iterations"_a, "seed"_a,
          "init_labels"_a.none(), "labels_out"_a, "stream"_a = 0,
          "directed"_a = false);
}

}  // namespace leiden

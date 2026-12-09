#pragma once

// PLEIDEN_R refinement: a spanning forest inside each move community S (every
// vertex picks its heaviest-modularity edge), then the longest valid prefix of
// every tree in ord order is committed. R1 ext_v and the R-test U_v; R2 the
// best U neighbour hn_v; R3 / R4 chases to the roots; R5 members by root; R7
// inner_v; R8 the prefix; R9 coarse ids. Decisions read exact int64 values and
// orders are bijective hashes (no ties), so neither interleaving, launch
// geometry nor the commit class changes a result.

#include <cub/block/block_scan.cuh>

#include "arena.cuh"
#include "kernels_scan.cuh"

namespace leiden {

using namespace nb::literals;

constexpr u32 kFlagForestInvariant = 1u << 24;

struct TreeClasses {
    int thread = 8;  // <= 8 members: thread per tree (sorting network)
    int warp = 32;   // <= 32 members: warp per tree (bitonic sort)
};  // (32, 4096]: segmented sort + block commit; > 4096: device sort +
    // multi-block
// tree_list: thread class from the front, warp class from the back.
// large_list: large class from the front, giant class from the back.
enum : int { kTreeThread = 0, kTreeWarp = 1, kTreeLarge = 2, kTreeGiant = 3 };
constexpr int kGiantTreeSize = 4096;
constexpr int kTinyTree = 8;  // register arrays of the thread class

constexpr int kCommitBlock = 256;          // threads of the large commit kernel
constexpr u64 kOrdPad = (1ull << 34) - 1;  // sorts after every ord (<= 2^33)

__device__ __forceinline__ i64 refine_ord(u64 ctx_order, int v, bool flipped) {
    return order_key(order_f(ctx_order, v), flipped);
}

// refine_vertex_ok: whether v, in move community S, may be merged by the
// refinement (the vertex condition of the refinement). ext_v = W(v, S - v)
// (exact int64), K_S = the summed node weight of S (v included), k_v = v's node
// weight, lam = lambda_hat (pen(K, make_mult(k, lam)) = lambda_hat * k * K).
// Implemented: ext_v >= pen(K_S - k_v, make_mult(k_v, lam)), the set R of
// Traag et al. 2019, Algorithm A.2 line 34 (MergeNodesSubset: E(v, S - v) >=
// gamma ||v|| (||S|| - ||v||), for modularity ||v|| = k_v and gamma rescaled
// by 2m, Appendix A eq. (A5)), as NetworKit ParallelLeiden.cpp:435-436
// (R-Set Condition).
__device__ __forceinline__ bool refine_vertex_ok(i64 ext_v, i64 K_S, i64 k_v,
                                                 double lam) {
    return ext_v >= pen(K_S - k_v, make_mult(k_v, lam));
}

// R1: ext_v and the vertex test U_v (refine_vertex_ok). Strided warp-per-row
// eliminates consecutive-row hub bunching; heavy rows (> kHeavyRowDeg) split
// across CTAs via refine_ext_u_heavy_kernel.
template <WKind K>
__global__ void refine_ext_u_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices, EdgeW<K> w,
    const i64* __restrict__ khat, const int* __restrict__ S,
    const i64* __restrict__ KS, i64 v0, i64 n_local, i64 C_host,
    const i64* __restrict__ C_dev, double lam, bool split_heavy,
    i64* __restrict__ ext, unsigned char* __restrict__ U, int* __restrict__ SU,
    Control* ctl) {
    const i64 C = C_dev ? *C_dev : C_host;
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 lv = warp0; lv < n_local; lv += nwarps) {
        const i64 v = v0 + lv;
        const i64 b = indptr[lv], e = indptr[lv + 1];
        int s = S[v];
        if (s < 0 || s >= C) {
            if (lane == 0) atomicOr(&ctl->flags, kFlagBadLabel);
            s = -1;
        }
        if (split_heavy && e - b > kHeavyRowDeg) {
            if (lane == 0) {
                ext[v] = 0;
                U[v] = 0;
                SU[v] = -1;
            }
            continue;
        }
        i64 acc = 0;
        if (s >= 0) {
            for (i64 j = b + lane; j < e; j += kWarp) {
                const int u = __ldcs(&indices[j]);
                if (u == v) continue;
                const i64 x = w.cs(j);
                if (x > 0 && S[u] == s) acc += x;
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            ext[v] = acc;
            bool u_ok = false;
            if (s >= 0) u_ok = refine_vertex_ok(acc, KS[s], khat[v], lam);
            U[v] = u_ok ? 1 : 0;
            SU[v] = u_ok ? s : -1;  // R2's neighbour test in one gather
        }
    }
}

__global__ void refine_ext_u_heavy_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    RuntimeEdgeW w, const int* __restrict__ S, i64 v0, i64 n_local, i64 nnz,
    i64 C_host, const i64* __restrict__ C_dev, i64* __restrict__ ext) {
    __shared__ i64 s_rows[3];
    __shared__ i64 s_w[kWarpsPerBlock];
    const i64 C = C_dev ? *C_dev : C_host;
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1), wib = tid / kWarp;
    const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kHeavyTile;
        const i64 e1 = e0 + kHeavyTile < nnz ? e0 + kHeavyTile : nnz;
        for_each_heavy_row_in_tile(
            indptr, n_local, e0, e1, s_rows,
            [&](i64 lv, i64, i64, i64 sb, i64 se) {
                const i64 v = v0 + lv;
                const int sv = S[v];
                if (sv < 0 || sv >= C) return;
                i64 acc = 0;
                for (i64 j = sb + tid; j < se; j += blockDim.x) {
                    const int u = __ldcs(&indices[j]);
                    if (u == v) continue;
                    const i64 x = w.cs(j);
                    if (x > 0 && S[u] == sv) acc += x;
                }
                acc = warp_sum(acc);
                if (lane == 0) s_w[wib] = acc;
                __syncthreads();
                if (tid == 0) {
                    i64 sum = 0;
                    for (int q = 0; q < kWarpsPerBlock; ++q) sum += s_w[q];
                    if (sum)
                        atomicAdd(reinterpret_cast<u64*>(&ext[v]),
                                  static_cast<u64>(sum));
                }
                __syncthreads();
            });
    }
}

__global__ void refine_ext_u_heavy_finish_kernel(
    const i64* __restrict__ indptr, const i64* __restrict__ khat,
    const int* __restrict__ S, const i64* __restrict__ KS,
    const i64* __restrict__ ext, i64 v0, i64 n_local, i64 C_host,
    const i64* __restrict__ C_dev, double lam, unsigned char* __restrict__ U,
    int* __restrict__ SU) {
    const i64 C = C_dev ? *C_dev : C_host;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 lv = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         lv < n_local; lv += stride) {
        if (indptr[lv + 1] - indptr[lv] <= kHeavyRowDeg) continue;
        const i64 v = v0 + lv;
        const int s = S[v];
        bool u_ok = false;
        if (s >= 0 && s < C)
            u_ok = refine_vertex_ok(ext[v], KS[s], khat[v], lam);
        U[v] = u_ok ? 1 : 0;
        SU[v] = u_ok ? s : -1;
    }
}

// R2: hn_v = argmax of (key, -u), key = w_vu - pen_v(k_u) >= 0, over counted U
// neighbours u in S_v (SU = U_u ? S_u : -1); v if U_v fails or there is none.
template <WKind K>
__global__ void refine_choose_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices, EdgeW<K> w,
    const i64* __restrict__ khat, const int* __restrict__ S,
    const unsigned char* __restrict__ U, const int* __restrict__ SU, i64 v0,
    i64 n_local, double lam, bool split_heavy, int* __restrict__ hn,
    int* __restrict__ root, i64* __restrict__ best_key,
    int* __restrict__ best_u) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 lv = warp0; lv < n_local; lv += nwarps) {
        const i64 v = v0 + lv;
        if (!U[v]) {
            if (lane == 0) {
                hn[v] = static_cast<int>(v);
                root[v] = static_cast<int>(v);
            }
            continue;
        }
        const i64 b = indptr[lv], e = indptr[lv + 1];
        if (split_heavy && e - b > kHeavyRowDeg) {
            if (lane == 0) {
                hn[v] = static_cast<int>(v);
                root[v] = static_cast<int>(v);
                best_key[v] = -1;
                best_u[v] = INT_MAX;
            }
            continue;
        }
        const int s = S[v];
        const Mult mq = make_mult(khat[v], lam);
        i64 bk = -1;       // best key (valid keys are >= 0)
        int bv = INT_MAX;  // its vertex
        for (i64 j = b + lane; j < e; j += kWarp) {
            const int u = __ldcs(&indices[j]);
            if (u == v || SU[u] != s) continue;  // S_u == S_v, U_u
            const i64 x = w.cs(j);
            if (x <= 0) continue;  // not counted
            const i64 key = x - pen(khat[u], mq);
            if (key > bk || (key == bk && u < bv)) {
                bk = key;
                bv = u;
            }
        }
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            const i64 ok = __shfl_xor_sync(kFullMask, bk, o);
            const int ou = __shfl_xor_sync(kFullMask, bv, o);
            if (ok > bk || (ok == bk && ou < bv)) {
                bk = ok;
                bv = ou;
            }
        }
        if (lane == 0) {
            const int h = bk >= 0 ? bv : static_cast<int>(v);
            hn[v] = h;
            root[v] = h == v ? static_cast<int>(v) : -1;
        }
    }
}

__global__ void refine_choose_heavy_maxkey_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    RuntimeEdgeW w, const i64* __restrict__ khat, const int* __restrict__ S,
    const unsigned char* __restrict__ U, const int* __restrict__ SU, i64 v0,
    i64 n_local, i64 nnz, double lam, i64* __restrict__ best_key) {
    __shared__ i64 s_rows[3];
    __shared__ i64 s_bk[kWarpsPerBlock];
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1), wib = tid / kWarp;
    const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kHeavyTile;
        const i64 e1 = e0 + kHeavyTile < nnz ? e0 + kHeavyTile : nnz;
        for_each_heavy_row_in_tile(
            indptr, n_local, e0, e1, s_rows,
            [&](i64 lv, i64, i64, i64 sb, i64 se) {
                const i64 v = v0 + lv;
                if (!U[v]) return;
                const int sv = S[v];
                const Mult mq = make_mult(khat[v], lam);
                i64 bk = -1;
                for (i64 j = sb + tid; j < se; j += blockDim.x) {
                    const int u = __ldcs(&indices[j]);
                    if (u == v || SU[u] != sv) continue;
                    const i64 x = w.cs(j);
                    if (x <= 0) continue;
                    const i64 key = x - pen(khat[u], mq);
                    if (key > bk) bk = key;
                }
                bk = warp_max(bk);
                if (lane == 0) s_bk[wib] = bk;
                __syncthreads();
                if (tid == 0) {
                    i64 mx = -1;
                    for (int q = 0; q < kWarpsPerBlock; ++q)
                        if (s_bk[q] > mx) mx = s_bk[q];
                    if (mx >= 0) atomicMax(&best_key[v], mx);
                }
                __syncthreads();
            });
    }
}

__global__ void refine_choose_heavy_minu_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    RuntimeEdgeW w, const i64* __restrict__ khat, const int* __restrict__ S,
    const unsigned char* __restrict__ U, const int* __restrict__ SU, i64 v0,
    i64 n_local, i64 nnz, double lam, const i64* __restrict__ best_key,
    int* __restrict__ best_u) {
    __shared__ i64 s_rows[3];
    __shared__ int s_bu[kWarpsPerBlock];
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1), wib = tid / kWarp;
    const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kHeavyTile;
        const i64 e1 = e0 + kHeavyTile < nnz ? e0 + kHeavyTile : nnz;
        for_each_heavy_row_in_tile(
            indptr, n_local, e0, e1, s_rows,
            [&](i64 lv, i64, i64, i64 sb, i64 se) {
                const i64 v = v0 + lv;
                if (!U[v]) return;
                const i64 target = best_key[v];
                if (target < 0) return;
                const int sv = S[v];
                const Mult mq = make_mult(khat[v], lam);
                int bv = INT_MAX;
                for (i64 j = sb + tid; j < se; j += blockDim.x) {
                    const int u = __ldcs(&indices[j]);
                    if (u == v || SU[u] != sv) continue;
                    const i64 x = w.cs(j);
                    if (x <= 0) continue;
                    const i64 key = x - pen(khat[u], mq);
                    if (key == target && u < bv) bv = u;
                }
                bv = warp_min(bv);
                if (lane == 0) s_bu[wib] = bv;
                __syncthreads();
                if (tid == 0) {
                    int mn = INT_MAX;
                    for (int q = 0; q < kWarpsPerBlock; ++q)
                        if (s_bu[q] < mn) mn = s_bu[q];
                    if (mn < INT_MAX) atomicMin(&best_u[v], mn);
                }
                __syncthreads();
            });
    }
}

__global__ void refine_choose_heavy_finish_kernel(
    const i64* __restrict__ indptr, const unsigned char* __restrict__ U, i64 v0,
    i64 n_local, const i64* __restrict__ best_key,
    const int* __restrict__ best_u, int* __restrict__ hn,
    int* __restrict__ root) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 lv = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         lv < n_local; lv += stride) {
        const i64 v = v0 + lv;
        if (indptr[lv + 1] - indptr[lv] <= kHeavyRowDeg || !U[v]) continue;
        if (best_key[v] >= 0) {
            const int h = best_u[v];
            hn[v] = h;
            root[v] = h == v ? static_cast<int>(v) : -1;
        }
    }
}

// R7: inner_v = sum of counted w_vu with root_u = root_v and ord(u) < ord(v);
// rf = root | flipped << 31 makes the test one gather.
template <WKind K>
__global__ void refine_inner_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices, EdgeW<K> w,
    const int* __restrict__ root, const unsigned char* __restrict__ flipped,
    const int* __restrict__ rf, const int* __restrict__ tree_offset, i64 v0,
    i64 n_local, u64 ctx_order, bool split_heavy, i64* __restrict__ inner,
    const unsigned char* __restrict__ multi_flag = nullptr) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 lv = warp0; lv < n_local; lv += nwarps) {
        const i64 v = v0 + lv;
        const int r0 = root[v];
        const bool singleton =
            multi_flag ? (multi_flag[r0] == 0)
                       : (tree_offset[r0 + 1] - tree_offset[r0] <= 1);
        if (singleton) {
            if (lane == 0) inner[v] = 0;
            continue;
        }
        const i64 b = indptr[lv], e = indptr[lv + 1];
        if (split_heavy && e - b > kHeavyRowDeg) {
            if (lane == 0) inner[v] = 0;
            continue;
        }
        const i64 ov =
            refine_ord(ctx_order, static_cast<int>(v), flipped[v] != 0);
        i64 acc = 0;
        for (i64 j = b + lane; j < e; j += kWarp) {
            const int u = __ldcs(&indices[j]);
            if (u == v) continue;
            const int ru = rf[u];
            if ((ru & 0x7fffffff) != r0) continue;
            if (refine_ord(ctx_order, u, ru < 0) >= ov) continue;
            const i64 x = w.cs(j);
            if (x > 0) acc += x;
        }
        acc = warp_sum(acc);
        if (lane == 0) inner[v] = acc;
    }
}

__global__ void refine_inner_heavy_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    RuntimeEdgeW w, const int* __restrict__ root,
    const unsigned char* __restrict__ flipped, const int* __restrict__ rf,
    const int* __restrict__ tree_offset, i64 v0, i64 n_local, i64 nnz,
    u64 ctx_order, i64* __restrict__ inner,
    const unsigned char* __restrict__ multi_flag = nullptr) {
    __shared__ i64 s_rows[3];
    __shared__ i64 s_w[kWarpsPerBlock];
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1), wib = tid / kWarp;
    const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kHeavyTile;
        const i64 e1 = e0 + kHeavyTile < nnz ? e0 + kHeavyTile : nnz;
        for_each_heavy_row_in_tile(
            indptr, n_local, e0, e1, s_rows,
            [&](i64 lv, i64, i64, i64 sb, i64 se) {
                const i64 v = v0 + lv;
                const int r0 = root[v];
                const bool singleton =
                    multi_flag ? (multi_flag[r0] == 0)
                               : (tree_offset[r0 + 1] - tree_offset[r0] <= 1);
                if (singleton) return;
                const i64 ov =
                    refine_ord(ctx_order, static_cast<int>(v), flipped[v] != 0);
                i64 acc = 0;
                for (i64 j = sb + tid; j < se; j += blockDim.x) {
                    const int u = __ldcs(&indices[j]);
                    if (u == v) continue;
                    const int ru = rf[u];
                    if ((ru & 0x7fffffff) != r0) continue;
                    if (refine_ord(ctx_order, u, ru < 0) >= ov) continue;
                    const i64 x = w.cs(j);
                    if (x > 0) acc += x;
                }
                acc = warp_sum(acc);
                if (lane == 0) s_w[wib] = acc;
                __syncthreads();
                if (tid == 0) {
                    i64 sum = 0;
                    for (int q = 0; q < kWarpsPerBlock; ++q) sum += s_w[q];
                    if (sum)
                        atomicAdd(reinterpret_cast<u64*>(&inner[v]),
                                  static_cast<u64>(sum));
                }
                __syncthreads();
            });
    }
}

// Derive initial root from hn after allgather(hn): avoids allgathering root.
__global__ void forest_init_root_kernel(const int* __restrict__ hn, i64 n,
                                        int* __restrict__ root) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const int v = static_cast<int>(i);
        root[v] = hn[v] == v ? v : -1;
    }
}

// R3: for hn_v != v, chase towards lower f; if the chase moved, root_v and
// root_now <- now. Roots are never read and -1 never written, and a chase
// endpoint never moves, so every interleaving gives the same roots.
__global__ void forest_chase1_kernel(const int* __restrict__ hn, i64 n,
                                     u64 ctx_order, int* __restrict__ root) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const int v = static_cast<int>(i);
        int nxt = hn[v];
        if (nxt == v) continue;
        int now = v;
        u32 fnow = order_f(ctx_order, now), fnxt = order_f(ctx_order, nxt);
        while (fnow > fnxt) {
            now = nxt;
            fnow = fnxt;
            nxt = hn[now];
            fnxt = order_f(ctx_order, nxt);
        }
        if (now != v) {
            global_store_relaxed(&root[v], now);
            global_store_relaxed(&root[now], now);
        }
    }
}

// R4a: flipped <- (root == -1) (R4b's snapshot); zeroes the tree counters.
__global__ void forest_flip_kernel(const int* __restrict__ root, i64 n,
                                   unsigned char* __restrict__ flipped,
                                   int* __restrict__ tree_count, Control* ctl) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         v <= n; v += stride) {
        tree_count[v] = 0;
        if (v < n) flipped[v] = root[v] == -1 ? 1 : 0;
    }
    if (blockIdx.x == 0 && threadIdx.x < 4)
        ctl->tree_list_count[threadIdx.x] = 0;
}

// R4b + R5 count: a flipped v chases while the current vertex is flipped and
// ord decreases, to a rooted vertex (final root); tree_count[root_v] += 1
// (warp-aggregated via __match_any_sync).
__global__ void forest_chase2_kernel(const int* __restrict__ hn,
                                     const unsigned char* __restrict__ flipped,
                                     i64 n, u64 ctx_order, int* root,
                                     int* __restrict__ tree_count,
                                     Control* ctl) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 base = static_cast<i64>(blockIdx.x) * blockDim.x +
                    (threadIdx.x & ~(kWarp - 1));
         base < n; base += stride) {
        const i64 i = base + lane;
        int rv = -1;
        if (i < n) {
            const int v = static_cast<int>(i);
            if (flipped[v]) {
                int now = v, nxt = hn[v];
                i64 onow = refine_ord(ctx_order, now, true);
                bool fnow = true;
                while (fnow) {
                    const bool fnxt = flipped[nxt] != 0;
                    const i64 onxt = refine_ord(ctx_order, nxt, fnxt);
                    if (onow <= onxt) break;
                    now = nxt;
                    onow = onxt;
                    fnow = fnxt;
                    nxt = hn[now];
                }
                if (fnow) {  // invariant 1 violated: ended at an unrooted
                             // vertex
                    atomicOr(&ctl->flags, kFlagForestInvariant);
                    rv = v;
                } else {
                    rv = root[now];
                }
                root[v] = rv;
            } else {
                rv = root[v];
            }
        }
        const unsigned gm = __match_any_sync(kFullMask, rv);
        if (rv >= 0 && lane == __ffs(gm) - 1)
            atomicAdd(&tree_count[rv], __popc(gm));
    }
}

// R5: members grouped by root (warp-aggregated atomics), r_v <- v (R8
// overwrites the committed ones), trees of >= 2 members listed by class
// (large and giant trees: sort input).
__global__ void tree_scatter_kernel(
    const int* __restrict__ root, const unsigned char* __restrict__ flipped,
    const int* __restrict__ tree_offset, i64 n, u64 ctx_order, TreeClasses tc,
    int* tree_count, int* __restrict__ members, int* __restrict__ r,
    int* __restrict__ tree_list, int* __restrict__ large_list,
    u64* __restrict__ seg_keys, int* __restrict__ seg_vals,
    int* __restrict__ rf, Control* ctl) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 base = static_cast<i64>(blockIdx.x) * blockDim.x +
                    (threadIdx.x & ~(kWarp - 1));
         base < n; base += stride) {
        const i64 v = base + lane;
        int cls = -1;
        int rv = -1;
        int o = 0, size = 0;
        if (v < n) {
            rv = root[v];
            o = tree_offset[rv];
            size = tree_offset[rv + 1] - o;
        }
        const int slot = warp_group_scatter(rv, tree_count);
        if (v < n) {
            const int pos = o + slot;
            members[pos] = static_cast<int>(v);
            rf[v] = rv | (flipped[v] ? static_cast<int>(0x80000000u) : 0);
            r[v] = static_cast<int>(v);
            if (size > tc.warp) {
                seg_keys[pos] = static_cast<u64>(refine_ord(
                    ctx_order, static_cast<int>(v), flipped[v] != 0));
                seg_vals[pos] = static_cast<int>(v);
            }
            if (rv == v && size >= 2)
                cls = size <= tc.thread        ? kTreeThread
                      : size <= tc.warp        ? kTreeWarp
                      : size <= kGiantTreeSize ? kTreeLarge
                                               : kTreeGiant;
        }
        int* cnt = ctl->tree_list_count;
        const int it = warp_append(cls == kTreeThread, &cnt[kTreeThread]);
        const int iw = warp_append(cls == kTreeWarp, &cnt[kTreeWarp]);
        const int il = warp_append(cls == kTreeLarge, &cnt[kTreeLarge]);
        const int ig = warp_append(cls == kTreeGiant, &cnt[kTreeGiant]);
        if (it >= 0) tree_list[it] = static_cast<int>(v);
        if (iw >= 0) tree_list[n - 1 - iw] = static_cast<int>(v);
        if (il >= 0) large_list[il] = static_cast<int>(v);
        if (ig >= 0) large_list[n - 1 - ig] = static_cast<int>(v);
    }
}

// Partitioned R4a: flipped <- (root == -1), clears multi_flag[0..n),
// tree_count[0..n_local], and tree list counters.
__global__ void forest_flip_part_kernel(const int* __restrict__ root, i64 n,
                                        i64 n_local,
                                        unsigned char* __restrict__ flipped,
                                        unsigned char* __restrict__ multi_flag,
                                        int* __restrict__ tree_count,
                                        Control* ctl) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    const i64 lim = n > n_local + 1 ? n : n_local + 1;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < lim; v += stride) {
        if (v < n) {
            flipped[v] = root[v] == -1 ? 1 : 0;
            multi_flag[v] = 0;
        }
        if (v <= n_local) tree_count[v] = 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int c = 0; c < 4; ++c) ctl->tree_list_count[c] = 0;
        ctl->refine_large_members = 0;
    }
}

// Partitioned R4b + R5 count: chases all flipped vertices, marks multi_flag[rv]
// for every non-root member, and counts sizes only for owned roots in [v0, v1).
__global__ void forest_chase2_part_kernel(
    const int* __restrict__ hn, const unsigned char* __restrict__ flipped,
    i64 n, i64 v0, i64 v1, u64 ctx_order, int* root,
    unsigned char* __restrict__ multi_flag, int* __restrict__ tree_count,
    Control* ctl) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 base = static_cast<i64>(blockIdx.x) * blockDim.x +
                    (threadIdx.x & ~(kWarp - 1));
         base < n; base += stride) {
        const i64 i = base + lane;
        int owned_rv = -1;
        if (i < n) {
            const int v = static_cast<int>(i);
            int rv;
            if (flipped[v]) {
                int now = v, nxt = hn[v];
                i64 onow = refine_ord(ctx_order, now, true);
                bool fnow = true;
                while (fnow) {
                    const bool fnxt = flipped[nxt] != 0;
                    const i64 onxt = refine_ord(ctx_order, nxt, fnxt);
                    if (onow <= onxt) break;
                    now = nxt;
                    onow = onxt;
                    fnow = fnxt;
                    nxt = hn[now];
                }
                if (fnow) {
                    atomicOr(&ctl->flags, kFlagForestInvariant);
                    rv = v;
                } else {
                    rv = root[now];
                }
                root[v] = rv;
            } else {
                rv = root[v];
            }
            if (rv != v) global_store_relaxed_u8(&multi_flag[rv], 1);
            if (rv >= v0 && rv < v1) owned_rv = rv;
        }
        const unsigned gm = __match_any_sync(kFullMask, owned_rv);
        if (owned_rv >= 0 && lane == __ffs(gm) - 1)
            atomicAdd(&tree_count[owned_rv - v0], __popc(gm));
    }
}

// Partitioned R5 scatter: populates rf[0..n), initializes r[v] = owned ? v : 0,
// scatters members & classifies owned trees (root in [v0, v1)) without writing
// a full-N sort buffer.
__global__ void tree_scatter_part_kernel(
    const int* __restrict__ root, const unsigned char* __restrict__ flipped,
    const int* __restrict__ tree_offset, i64 n, i64 v0, i64 v1, TreeClasses tc,
    int* tree_count, int* __restrict__ members, int* __restrict__ r,
    int* __restrict__ tree_list, int* __restrict__ large_list,
    int* __restrict__ rf, Control* ctl) {
    const i64 n_local = v1 - v0;
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 base = static_cast<i64>(blockIdx.x) * blockDim.x +
                    (threadIdx.x & ~(kWarp - 1));
         base < n; base += stride) {
        const i64 v = base + lane;
        int cls = -1;
        int owned_rv = -1;
        int o = 0, size = 0;
        if (v < n) {
            const int rv = root[v];
            rf[v] = rv | (flipped[v] ? static_cast<int>(0x80000000u) : 0);
            if (rv >= v0 && rv < v1) {
                owned_rv = rv;
                const i64 lr = rv - v0;
                o = tree_offset[lr];
                size = tree_offset[lr + 1] - o;
                r[v] = static_cast<int>(v);
            } else {
                r[v] = 0;
            }
        }
        const int slot =
            warp_group_scatter(owned_rv >= 0 ? owned_rv - v0 : -1, tree_count);
        if (slot >= 0) {
            const int pos = o + slot;
            members[pos] = static_cast<int>(v);
            if (owned_rv == v && size >= 2) {
                cls = size <= tc.thread        ? kTreeThread
                      : size <= tc.warp        ? kTreeWarp
                      : size <= kGiantTreeSize ? kTreeLarge
                                               : kTreeGiant;
                if (cls == kTreeLarge)
                    atomicAdd(&ctl->refine_large_members, size);
            }
        }
        int* cnt = ctl->tree_list_count;
        const int it = warp_append(cls == kTreeThread, &cnt[kTreeThread]);
        const int iw = warp_append(cls == kTreeWarp, &cnt[kTreeWarp]);
        const int il = warp_append(cls == kTreeLarge, &cnt[kTreeLarge]);
        const int ig = warp_append(cls == kTreeGiant, &cnt[kTreeGiant]);
        if (it >= 0) tree_list[it] = static_cast<int>(v);
        if (iw >= 0) tree_list[n_local - 1 - iw] = static_cast<int>(v);
        if (il >= 0) large_list[il] = static_cast<int>(v);
        if (ig >= 0) large_list[n_local - 1 - ig] = static_cast<int>(v);
    }
}

// R8: the members of a tree are visited in sorted order; member x at position
// j >= 1 joins the community formed by the members at positions < j (the
// prefix) iff refine_commit_ok holds. kpre = summed node weight of the prefix,
// extpre = W(prefix, S - prefix) (exact; the exclusive prefix sum of
// ext - 2 inner, with inner_x = W(x, members before x) and inner_root = 0),
// ks = K_S, kx = k_x, ix = inner_x = W(x, prefix), lam = lambda_hat.
// Implemented: ix >= pen(kpre, make_mult(kx, lam)) (Delta H(x -> prefix) >= 0,
// Traag et al. 2019, Algorithm A.2 line 38) and extpre >= pen(ks - kpre,
// make_mult(kpre, lam)) (the prefix C is in T: E(C, S - C) >= gamma ||C||
// (||S|| - ||C||), line 37), the two checks of the proof of Lemma 1 of pLeiden
// (Gilbert & Madduri, IPDPS 2026, arXiv:2608.01503: "it verifies w'(v, Cx) >=
// 0 and w'(Cx, B[Cx]) >= 0"); NetworKit ParallelLeiden.cpp:457 and 462-464.
__device__ __forceinline__ bool refine_commit_ok(i64 kpre, i64 extpre, i64 ks,
                                                 i64 kx, i64 ix, double lam) {
    const bool gain = ix >= pen(kpre, make_mult(kx, lam));
    const bool well = extpre >= pen(ks - kpre, make_mult(kpre, lam));
    return gain & well;
}

template <typename T>
__device__ __forceinline__ T refine_warp_scan(T x) {
    const int lane = threadIdx.x & (kWarp - 1);
    T incl = x;
#pragma unroll
    for (int o = 1; o < kWarp; o <<= 1) {
        const T y = __shfl_up_sync(kFullMask, incl, o);
        if (lane >= o) incl += y;
    }
    return incl - x;
}

// Ascending bitonic sort of (key, val) across the lanes (pads carry kOrdPad).
__device__ __forceinline__ void refine_warp_sort(u64& key, int& val) {
    const int lane = threadIdx.x & (kWarp - 1);
#pragma unroll
    for (int k = 2; k <= kWarp; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const u64 ok = __shfl_xor_sync(kFullMask, key, j);
            const int ov = __shfl_xor_sync(kFullMask, val, j);
            const bool keep_min = ((lane & j) == 0) == ((lane & k) == 0);
            if (keep_min ? ok < key : ok > key) {
                key = ok;
                val = ov;
            }
        }
    }
}

// Thread per tree of <= 8 members: odd-even sort in registers, prefix walk.
__global__ void tree_commit_thread_kernel(
    const int* __restrict__ tree_list, const int* __restrict__ tree_offset,
    const int* __restrict__ members, const unsigned char* __restrict__ flipped,
    const i64* __restrict__ khat, const i64* __restrict__ ext,
    const i64* __restrict__ inner, const int* __restrict__ S,
    const i64* __restrict__ KS, double lam, u64 ctx_order, int* __restrict__ r,
    Control* ctl, i64 rv0 = 0) {
    const i64 count = ctl->tree_list_count[kTreeThread];
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const int t = tree_list[i];
        const int o = tree_offset[t - rv0];
        const int size = tree_offset[t - rv0 + 1] - o;
        u64 key[kTinyTree];
        int x[kTinyTree];
#pragma unroll
        for (int k = 0; k < kTinyTree; ++k) {
            key[k] = kOrdPad;
            x[k] = -1;
            if (k < size) {
                x[k] = members[o + k];
                key[k] = static_cast<u64>(
                    refine_ord(ctx_order, x[k], flipped[x[k]] != 0));
            }
        }
#pragma unroll
        for (int rnd = 0; rnd < kTinyTree; ++rnd) {
#pragma unroll
            for (int k = rnd & 1; k + 1 < kTinyTree; k += 2) {
                if (key[k] > key[k + 1]) {
                    const u64 tk = key[k];
                    key[k] = key[k + 1];
                    key[k + 1] = tk;
                    const int tx = x[k];
                    x[k] = x[k + 1];
                    x[k + 1] = tx;
                }
            }
        }
        const int x0 = x[0];
        const i64 ks = KS[S[x0]];
        i64 kpre = khat[x0];
        i64 extpre = ext[x0] - 2 * inner[x0];
        bool open = true;
#pragma unroll
        for (int k = 1; k < kTinyTree; ++k) {
            if (open && k < size) {
                const int xk = x[k];
                const i64 kx = khat[xk], ix = inner[xk];
                if (refine_commit_ok(kpre, extpre, ks, kx, ix, lam)) {
                    r[xk] = x0;
                    kpre += kx;
                    extpre += ext[xk] - 2 * ix;
                } else {
                    open = false;
                }
            }
        }
        if (x0 != t) atomicOr(&ctl->flags, kFlagForestInvariant);
    }
}

__global__ void tree_commit_warp_kernel(
    const int* __restrict__ tree_list, i64 n,
    const int* __restrict__ tree_offset, const int* __restrict__ members,
    const unsigned char* __restrict__ flipped, const i64* __restrict__ khat,
    const i64* __restrict__ ext, const i64* __restrict__ inner,
    const int* __restrict__ S, const i64* __restrict__ KS, double lam,
    u64 ctx_order, int* __restrict__ r, Control* ctl, i64 rv0 = 0) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    const i64 count = ctl->tree_list_count[kTreeWarp];
    for (i64 i = warp0; i < count; i += nwarps) {
        const int t = tree_list[n - 1 - i];
        const int o = tree_offset[t - rv0];
        const int size = tree_offset[t - rv0 + 1] - o;
        u64 key = kOrdPad;
        int x = -1;
        if (lane < size) {
            x = members[o + lane];
            key = static_cast<u64>(refine_ord(ctx_order, x, flipped[x] != 0));
        }
        refine_warp_sort(key, x);
        const bool valid = lane < size;
        i64 kx = 0, dx = 0, ix = 0;
        if (valid) {
            kx = khat[x];
            ix = inner[x];
            dx = ext[x] - 2 * ix;
        }
        const i64 kpre = refine_warp_scan(kx);
        const i64 extpre = refine_warp_scan(dx);
        const int x0 = __shfl_sync(kFullMask, x, 0);
        const i64 ks = KS[S[x0]];
        const bool ok = !valid || lane == 0 ||
                        refine_commit_ok(kpre, extpre, ks, kx, ix, lam);
        const unsigned fail = __ballot_sync(kFullMask, !ok);
        const int p = fail ? __ffs(fail) - 1 : size;
        if (valid && lane >= 1 && lane < p) r[x] = x0;
        if (lane == 0 && x0 != t) atomicOr(&ctl->flags, kFlagForestInvariant);
    }
}

// Block per large tree (members sorted by ord): chunks with carried prefixes.
__global__ void __launch_bounds__(kCommitBlock) tree_commit_large_kernel(
    const int* __restrict__ large_list, const int* __restrict__ tree_offset,
    const int* __restrict__ sorted_vals, const i64* __restrict__ khat,
    const i64* __restrict__ ext, const i64* __restrict__ inner,
    const int* __restrict__ S, const i64* __restrict__ KS, double lam,
    int* __restrict__ r, Control* ctl) {
    using Scan = cub::BlockScan<i64, kCommitBlock>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int s_fail;
    const int tid = threadIdx.x;
    const i64 count = ctl->tree_list_count[kTreeLarge];
    for (i64 i = blockIdx.x; i < count; i += gridDim.x) {
        const int t = large_list[i];
        const int o = tree_offset[t];
        const int size = tree_offset[t + 1] - o;
        const int x0 = sorted_vals[o];
        const i64 ks = KS[S[x0]];
        i64 carry_k = 0, carry_d = 0;
        for (int c0 = 0; c0 < size; c0 += kCommitBlock) {
            const int j = c0 + tid;
            const bool valid = j < size;
            int x = -1;
            i64 kx = 0, dx = 0, ix = 0;
            if (valid) {
                x = sorted_vals[o + j];
                kx = khat[x];
                ix = inner[x];
                dx = ext[x] - 2 * ix;
            }
            if (tid == 0) s_fail = INT_MAX;
            i64 ek, ed, tk, td;
            Scan(tmp).ExclusiveSum(kx, ek, tk);
            __syncthreads();
            Scan(tmp).ExclusiveSum(dx, ed, td);
            const i64 kpre = carry_k + ek, extpre = carry_d + ed;
            if (valid && j >= 1 &&
                !refine_commit_ok(kpre, extpre, ks, kx, ix, lam))
                atomicMin(&s_fail, j);
            __syncthreads();
            const int f = s_fail;
            if (valid && j >= 1 && j < f) r[x] = x0;
            __syncthreads();
            if (f != INT_MAX) break;  // block-uniform
            carry_k += tk;
            carry_d += td;
        }
        if (tid == 0 && x0 != t) atomicOr(&ctl->flags, kFlagForestInvariant);
        __syncthreads();
    }
}

// Multi-block prefix commit for giant trees (size > kGiantTreeSize).
__global__ void giant_tree_meta_kernel(const int* __restrict__ large_list,
                                       i64 n, int n_giant,
                                       const int* __restrict__ tree_offset,
                                       int* __restrict__ meta_out,
                                       i64 rv0 = 0) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_giant; i += stride) {
        const int t = large_list[n - 1 - i];
        const int o = tree_offset[t - rv0];
        meta_out[3 * i + 0] = t;
        meta_out[3 * i + 1] = o;
        meta_out[3 * i + 2] = tree_offset[t - rv0 + 1] - o;
    }
}

// Compact-buffer helpers for partitioned large/giant tree sorting.
__global__ void large_tree_sizes_kernel(const int* __restrict__ large_list,
                                        int n_large,
                                        const int* __restrict__ tree_offset,
                                        i64 rv0, int* __restrict__ sizes) {
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         i <= n_large; i += stride) {
        if (i < n_large) {
            const int t = large_list[i];
            sizes[i] = tree_offset[t - rv0 + 1] - tree_offset[t - rv0];
        } else {
            sizes[i] = 0;
        }
    }
}

__global__ void large_tree_pack_kernel(
    const int* __restrict__ large_list, int n_large,
    const int* __restrict__ tree_offset, i64 rv0,
    const int* __restrict__ compact_offsets, const int* __restrict__ members,
    const unsigned char* __restrict__ flipped, u64 ctx_order,
    u64* __restrict__ keys_out, int* __restrict__ vals_out) {
    for (int i = static_cast<int>(blockIdx.x); i < n_large; i += gridDim.x) {
        const int t = large_list[i];
        const int src = tree_offset[t - rv0];
        const int dst = compact_offsets[i];
        const int size = compact_offsets[i + 1] - dst;
        for (int j = threadIdx.x; j < size; j += blockDim.x) {
            const int v = members[src + j];
            keys_out[dst + j] =
                static_cast<u64>(refine_ord(ctx_order, v, flipped[v] != 0));
            vals_out[dst + j] = v;
        }
    }
}

__global__ void __launch_bounds__(kCommitBlock)
    tree_commit_large_compact_kernel(
        const int* __restrict__ large_list, int n_large,
        const int* __restrict__ compact_offsets,
        const int* __restrict__ sorted_vals, const i64* __restrict__ khat,
        const i64* __restrict__ ext, const i64* __restrict__ inner,
        const int* __restrict__ S, const i64* __restrict__ KS, double lam,
        int* __restrict__ r, Control* ctl) {
    using Scan = cub::BlockScan<i64, kCommitBlock>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int s_fail;
    const int tid = threadIdx.x;
    for (int i = static_cast<int>(blockIdx.x); i < n_large; i += gridDim.x) {
        const int t = large_list[i];
        const int o = compact_offsets[i];
        const int size = compact_offsets[i + 1] - o;
        const int x0 = sorted_vals[o];
        const i64 ks = KS[S[x0]];
        i64 carry_k = 0, carry_d = 0;
        for (int c0 = 0; c0 < size; c0 += kCommitBlock) {
            const int j = c0 + tid;
            const bool valid = j < size;
            int x = -1;
            i64 kx = 0, dx = 0, ix = 0;
            if (valid) {
                x = sorted_vals[o + j];
                kx = khat[x];
                ix = inner[x];
                dx = ext[x] - 2 * ix;
            }
            if (tid == 0) s_fail = INT_MAX;
            i64 ek, ed, tk, td;
            Scan(tmp).ExclusiveSum(kx, ek, tk);
            __syncthreads();
            Scan(tmp).ExclusiveSum(dx, ed, td);
            const i64 kpre = carry_k + ek, extpre = carry_d + ed;
            if (valid && j >= 1 &&
                !refine_commit_ok(kpre, extpre, ks, kx, ix, lam))
                atomicMin(&s_fail, j);
            __syncthreads();
            const int f = s_fail;
            if (valid && j >= 1 && j < f) r[x] = x0;
            __syncthreads();
            if (f != INT_MAX) break;
            carry_k += tk;
            carry_d += td;
        }
        if (tid == 0 && x0 != t) atomicOr(&ctl->flags, kFlagForestInvariant);
        __syncthreads();
    }
}

__global__ void giant_tree_pack_kernel(
    int src, int size, const int* __restrict__ members,
    const unsigned char* __restrict__ flipped, u64 ctx_order,
    u64* __restrict__ keys_out, int* __restrict__ vals_out) {
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         j < size; j += stride) {
        const int v = members[src + j];
        keys_out[j] =
            static_cast<u64>(refine_ord(ctx_order, v, flipped[v] != 0));
        vals_out[j] = v;
    }
}

__global__ void giant_tree_prep_kernel(int t, int o, int size,
                                       const int* __restrict__ sorted_vals,
                                       const i64* __restrict__ khat,
                                       const i64* __restrict__ ext,
                                       const i64* __restrict__ inner,
                                       i64* __restrict__ k_in,
                                       i64* __restrict__ d_in, Control* ctl) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ctl->giant_min_fail = size;
        if (sorted_vals[o] != t) atomicOr(&ctl->flags, kFlagForestInvariant);
    }
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         j < size; j += stride) {
        const int x = sorted_vals[o + j];
        const i64 ix = inner[x];
        k_in[j] = khat[x];
        d_in[j] = ext[x] - 2 * ix;
    }
}

__global__ void giant_tree_find_fail_kernel(
    int o, int size, const int* __restrict__ sorted_vals,
    const i64* __restrict__ kpre, const i64* __restrict__ extpre,
    const i64* __restrict__ khat, const i64* __restrict__ inner,
    const int* __restrict__ S, const i64* __restrict__ KS, double lam,
    Control* ctl) {
    __shared__ int s_min[kWarpsPerBlock];
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1), wib = tid / kWarp;
    const i64 ks = KS[S[sorted_vals[o]]];
    int best = size;
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int j = static_cast<int>(blockIdx.x * blockDim.x + tid); j < size;
         j += stride) {
        if (j < 1) continue;
        const int x = sorted_vals[o + j];
        if (!refine_commit_ok(kpre[j], extpre[j], ks, khat[x], inner[x], lam)) {
            if (j < best) best = j;
        }
    }
    best = warp_min(best);
    if (lane == 0) s_min[wib] = best;
    __syncthreads();
    if (tid == 0) {
        int bmin = size;
        for (int q = 0; q < kWarpsPerBlock; ++q)
            if (s_min[q] < bmin) bmin = s_min[q];
        if (bmin < size) atomicMin(&ctl->giant_min_fail, bmin);
    }
}

__global__ void giant_tree_scatter_kernel(int o,
                                          const int* __restrict__ sorted_vals,
                                          int* __restrict__ r,
                                          const Control* ctl) {
    const int f = ctl->giant_min_fail;
    const int x0 = sorted_vals[o];
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int j = 1 + static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         j < f; j += stride) {
        r[sorted_vals[o + j]] = x0;
    }
}

__global__ void host_flags_kernel(const int* __restrict__ r, i64 n,
                                  int* __restrict__ flags) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         v <= n; v += stride)
        flags[v] = v < n && r[v] == v ? 1 : 0;
}

// R9: cmap_v = cid[r_v]; n_{l+1} = cid[n].
__global__ void cmap_kernel(const int* __restrict__ r,
                            const int* __restrict__ cid, i64 n,
                            int* __restrict__ cmap, Control* ctl) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride)
        cmap[v] = cid[r[v]];
    if (blockIdx.x == 0 && threadIdx.x == 0) ctl->n_next = cid[n];
}

struct RefineParams {
    double lam = 0.0;   // lambda_hat = gamma / 2m_hat
    u64 ctx_order = 0;  // ctx(seed64, ORDER, it, l, 0, 0)
    TreeClasses trees;
};

inline void refine_check_cub(std::size_t need, std::size_t have,
                             const char* what) {
    if (need > have)
        throw std::runtime_error(std::string("leiden: CUB temp storage for ") +
                                 what + " exceeds the carved region");
}

// Appends R1-R8 (small/warp) to `c` and writes section end indices to `ends`:
//   [start,   ends[0]): R1 (ext, U, SU) over owned rows [v0, v1)
//   [ends[0], ends[1]): R2 (hn, root)   over owned rows [v0, v1)
//   [ends[1], ends[2]): R3-R5 + R7      (R7 over owned rows [v0, v1))
//   [ends[2], c.size()): R8 thread/warp commit
template <WKind K>
void refine_calls(const i64* indptr, const int* indices, EdgeW<K> w,
                  const i64* khat, const int* S, const i64* KS, i64 n, i64 C,
                  const RefineParams& rp, const RefineBufs& rb, void* cub,
                  std::size_t cub_bytes, Control* ctl, const i64* C_dev,
                  std::vector<KernelCall>& c, std::size_t (&ends)[3],
                  i64 nnz = 0, bool has_heavy = false, i64 v0 = 0,
                  i64 v1 = -1) {
    if (v1 < 0) v1 = n;
    const i64 n_local = v1 - v0;
    const unsigned gi = grid_items(n);
    const unsigned gi_local = n_local > 0 ? grid_items(n_local) : 1u;
    const TreeClasses& tc = rp.trees;
    const bool split_heavy = has_heavy && nnz > kHeavyRowDeg && n_local > 0;
    const i64 ntiles = split_heavy ? (nnz + kHeavyTile - 1) / kHeavyTile : 0;
    const bool has_rows = n_local > 0;
    std::size_t k = c.size();
    c.resize(k + (split_heavy ? 24 : 16));
    const RuntimeEdgeW rw = to_runtime_edge_w(w);
    // rb.cid (free until R9) carries SU from R1 to R2 and rf from R5 to R7.
    // rb.inner and rb.r (free during R2) carry heavy best_key / best_u.
    c[k++].set(has_rows, refine_ext_u_kernel<K>,
               dim3(has_rows ? grid_occ(refine_ext_u_kernel<K>, n_local,
                                        kWarpsPerBlock)
                             : 1u),
               dim3(kBlock), 0, indptr, indices, w, khat, S, KS, v0, n_local, C,
               C_dev, rp.lam, split_heavy, rb.ext, rb.U, rb.cid, ctl);
    if (split_heavy) {
        c[k++].set(true, refine_ext_u_heavy_kernel,
                   dim3(grid_occ(refine_ext_u_heavy_kernel, ntiles, 1)),
                   dim3(kBlock), 0, indptr, indices, rw, S, v0, n_local, nnz, C,
                   C_dev, rb.ext);
        c[k++].set(true, refine_ext_u_heavy_finish_kernel, dim3(gi_local),
                   dim3(kBlock), 0, indptr, khat, S, KS, rb.ext, v0, n_local, C,
                   C_dev, rp.lam, rb.U, rb.cid);
    }
    ends[0] = k;
    c[k++].set(has_rows, refine_choose_kernel<K>,
               dim3(has_rows ? grid_occ(refine_choose_kernel<K>, n_local,
                                        kWarpsPerBlock)
                             : 1u),
               dim3(kBlock), 0, indptr, indices, w, khat, S, rb.U, rb.cid, v0,
               n_local, rp.lam, split_heavy, rb.hn, rb.root, rb.inner, rb.r);
    if (split_heavy) {
        c[k++].set(true, refine_choose_heavy_maxkey_kernel,
                   dim3(grid_occ(refine_choose_heavy_maxkey_kernel, ntiles, 1)),
                   dim3(kBlock), 0, indptr, indices, rw, khat, S, rb.U, rb.cid,
                   v0, n_local, nnz, rp.lam, rb.inner);
        c[k++].set(true, refine_choose_heavy_minu_kernel,
                   dim3(grid_occ(refine_choose_heavy_minu_kernel, ntiles, 1)),
                   dim3(kBlock), 0, indptr, indices, rw, khat, S, rb.U, rb.cid,
                   v0, n_local, nnz, rp.lam, static_cast<const i64*>(rb.inner),
                   rb.r);
        c[k++].set(true, refine_choose_heavy_finish_kernel, dim3(gi_local),
                   dim3(kBlock), 0, indptr, rb.U, v0, n_local,
                   static_cast<const i64*>(rb.inner),
                   static_cast<const int*>(rb.r), rb.hn, rb.root);
    }
    ends[1] = k;
    c[k++].set(true, forest_chase1_kernel, dim3(gi), dim3(kBlock), 0, rb.hn, n,
               rp.ctx_order, rb.root);
    c[k++].set(true, forest_flip_kernel, dim3(grid_items(n + 1)), dim3(kBlock),
               0, rb.root, n, rb.flipped, rb.tree_count, ctl);
    c[k++].set(true, forest_chase2_kernel, dim3(gi), dim3(kBlock), 0, rb.hn,
               rb.flipped, n, rp.ctx_order, rb.root, rb.tree_count, ctl);
    scan_calls(&c[k], ScanArray<int, int>{rb.tree_count}, rb.tree_offset, n + 1,
               cub, cub_bytes);
    k += 3;
    c[k++].set(true, tree_scatter_kernel, dim3(gi), dim3(kBlock), 0, rb.root,
               rb.flipped, rb.tree_offset, n, rp.ctx_order, rp.trees,
               rb.tree_count, rb.members, rb.r, rb.tree_list, rb.large_list,
               rb.sort_keys_a, rb.sort_vals_a, rb.cid, ctl);
    c[k++].set(has_rows, refine_inner_kernel<K>,
               dim3(has_rows ? grid_occ(refine_inner_kernel<K>, n_local,
                                        kWarpsPerBlock)
                             : 1u),
               dim3(kBlock), 0, indptr, indices, w, rb.root, rb.flipped, rb.cid,
               rb.tree_offset, v0, n_local, rp.ctx_order, split_heavy, rb.inner,
               static_cast<const unsigned char*>(nullptr));
    if (split_heavy) {
        c[k++].set(true, refine_inner_heavy_kernel,
                   dim3(grid_occ(refine_inner_heavy_kernel, ntiles, 1)),
                   dim3(kBlock), 0, indptr, indices, rw, rb.root, rb.flipped,
                   rb.cid, rb.tree_offset, v0, n_local, nnz, rp.ctx_order,
                   rb.inner, static_cast<const unsigned char*>(nullptr));
    }
    ends[2] = k;
    // R8 classes over device-resident counts (impossible classes disabled)
    c[k++].set(n >= 2, tree_commit_thread_kernel,
               dim3(grid_occ(tree_commit_thread_kernel, n / 2 + 1, kBlock)),
               dim3(kBlock), 0, rb.tree_list, rb.tree_offset, rb.members,
               rb.flipped, khat, rb.ext, rb.inner, S, KS, rp.lam, rp.ctx_order,
               rb.r, ctl, i64{0});
    c[k++].set(n > tc.thread, tree_commit_warp_kernel,
               dim3(grid_rows(n / (tc.thread + 1) + 1)), dim3(kBlock), 0,
               rb.tree_list, n, rb.tree_offset, rb.members, rb.flipped, khat,
               rb.ext, rb.inner, S, KS, rp.lam, rp.ctx_order, rb.r, ctl,
               i64{0});
    c.resize(static_cast<std::size_t>(k));
}

inline void refine_large(i64 n, const i64* khat, const int* S, const i64* KS,
                         const RefineParams& rp, const RefineBufs& rb,
                         void* cub, std::size_t cub_bytes, Control* ctl,
                         cudaStream_t s, void* pinned = nullptr) {
    const TreeClasses& tc = rp.trees;
    if (n <= tc.warp) return;  // no trees larger than a warp can exist
    int n_large = -1;
    int n_giant = 0;
    if (n > kGiantTreeSize) {
        int counts[4] = {};
        void* dst = pinned ? pinned : static_cast<void*>(counts);
        cuda_check(cudaMemcpyAsync(dst, ctl->tree_list_count, sizeof(counts),
                                   cudaMemcpyDeviceToHost, s),
                   "leiden: refine tree counts");
        cuda_check(cudaStreamSynchronize(s), "leiden: refine tree sync");
        if (pinned) std::memcpy(counts, pinned, sizeof(counts));
        n_large = counts[kTreeLarge];
        n_giant = counts[kTreeGiant];
    }
    const int seg_count =
        n_large >= 0 ? n_large
                     : static_cast<int>(n / (static_cast<i64>(tc.warp) + 1));
    if (seg_count > 0) {
        const int* cnt = &ctl->tree_list_count[kTreeLarge];
        auto begin = thrust::make_transform_iterator(
            thrust::counting_iterator<int>(0),
            LargeSegmentBegin{rb.large_list, cnt, rb.tree_offset});
        auto end = thrust::make_transform_iterator(
            thrust::counting_iterator<int>(0),
            LargeSegmentEnd{rb.large_list, cnt, rb.tree_offset});
        const int items = cub_items(n, "large-tree sort");
        std::size_t need = 0;
        cuda_check(
            cub::DeviceSegmentedSort::SortPairs(
                nullptr, need, rb.sort_keys_a, rb.sort_keys_b, rb.sort_vals_a,
                rb.sort_vals_b, items, seg_count, begin, end, s),
            "leiden: large-tree sort query");
        refine_check_cub(need, cub_bytes, "the large-tree sort");
        std::size_t tb = cub_bytes;
        cuda_check(cub::DeviceSegmentedSort::SortPairs(
                       cub, tb, rb.sort_keys_a, rb.sort_keys_b, rb.sort_vals_a,
                       rb.sort_vals_b, items, seg_count, begin, end, s),
                   "leiden: large-tree sort");
        tree_commit_large_kernel<<<grid_for(seg_count, 1, kCommitBlock),
                                   kCommitBlock, 0, s>>>(
            rb.large_list, rb.tree_offset, rb.sort_vals_b, khat, rb.ext,
            rb.inner, S, KS, rp.lam, rb.r, ctl);
        CUDA_CHECK_LAST_ERROR(tree_commit_large_kernel);
    }
    if (n_giant > 0) {
        // Gather (t, o, size) into rb.tree_count (free until R9).
        giant_tree_meta_kernel<<<grid_items(n_giant), kBlock, 0, s>>>(
            rb.large_list, n, n_giant, rb.tree_offset, rb.tree_count);
        CUDA_CHECK_LAST_ERROR(giant_tree_meta_kernel);
        std::vector<int> h_meta(static_cast<std::size_t>(n_giant) * 3);
        cuda_check(cudaMemcpyAsync(h_meta.data(), rb.tree_count,
                                   h_meta.size() * sizeof(int),
                                   cudaMemcpyDeviceToHost, s),
                   "leiden: giant tree meta");
        cuda_check(cudaStreamSynchronize(s), "leiden: giant tree meta sync");
        for (int g = 0; g < n_giant; ++g) {
            const int t = h_meta[3 * g + 0];
            const int o = h_meta[3 * g + 1];
            const int size = h_meta[3 * g + 2];
            std::size_t need = 0;
            cuda_check(
                cub::DeviceRadixSort::SortPairs(
                    nullptr, need, rb.sort_keys_a + o, rb.sort_keys_b + o,
                    rb.sort_vals_a + o, rb.sort_vals_b + o, size, 0, 34, s),
                "leiden: giant-tree sort query");
            refine_check_cub(need, cub_bytes, "the giant-tree sort");
            std::size_t tb = cub_bytes;
            cuda_check(
                cub::DeviceRadixSort::SortPairs(
                    cub, tb, rb.sort_keys_a + o, rb.sort_keys_b + o,
                    rb.sort_vals_a + o, rb.sort_vals_b + o, size, 0, 34, s),
                "leiden: giant-tree sort");
            const unsigned gs = grid_items(size);
            i64* k_buf = reinterpret_cast<i64*>(rb.sort_keys_a + o);
            i64* d_buf = reinterpret_cast<i64*>(rb.sort_keys_b + o);
            giant_tree_prep_kernel<<<gs, kBlock, 0, s>>>(
                t, o, size, rb.sort_vals_b, khat, rb.ext, rb.inner, k_buf,
                d_buf, ctl);
            CUDA_CHECK_LAST_ERROR(giant_tree_prep_kernel);
            tb = cub_bytes;
            cuda_check(
                cub::DeviceScan::ExclusiveSum(cub, tb, k_buf, k_buf, size, s),
                "leiden: giant-tree kpre scan");
            tb = cub_bytes;
            cuda_check(
                cub::DeviceScan::ExclusiveSum(cub, tb, d_buf, d_buf, size, s),
                "leiden: giant-tree extpre scan");
            giant_tree_find_fail_kernel<<<gs, kBlock, 0, s>>>(
                o, size, rb.sort_vals_b, k_buf, d_buf, khat, rb.inner, S, KS,
                rp.lam, ctl);
            CUDA_CHECK_LAST_ERROR(giant_tree_find_fail_kernel);
            giant_tree_scatter_kernel<<<gs, kBlock, 0, s>>>(o, rb.sort_vals_b,
                                                            rb.r, ctl);
            CUDA_CHECK_LAST_ERROR(giant_tree_scatter_kernel);
        }
    }
}

// Partitioned large/giant tree commit: only sorts owned trees (root in [v0,
// v1)) using compact temporary buffers (0 permanent N-sized sort workspace).
inline void refine_large_part(i64 n, i64 v0, i64 n_local, const i64* khat,
                              const int* S, const i64* KS,
                              const RefineParams& rp, const RefineBufs& rb,
                              const int* large_list, const int* tree_offset,
                              void* cub, std::size_t cub_bytes, Control* ctl,
                              cudaStream_t s, const ArenaGrower* grow = nullptr,
                              void* pinned = nullptr,
                              const Control* pre_ctl = nullptr) {
    const TreeClasses& tc = rp.trees;
    if (n <= tc.warp || n_local <= 0) return;
    const Control h = pre_ctl ? *pre_ctl : read_control(ctl, s, pinned);
    const int n_large = h.tree_list_count[kTreeLarge];
    const int n_giant = h.tree_list_count[kTreeGiant];
    const int large_members = h.refine_large_members;
    if (n_large > 0 && large_members > 0) {
        const int items = cub_items(large_members, "part large-tree sort");
        std::size_t seg_need = 0;
        cuda_check(
            cub::DeviceSegmentedSort::SortPairs(
                nullptr, seg_need, static_cast<u64*>(nullptr),
                static_cast<u64*>(nullptr), static_cast<int*>(nullptr),
                static_cast<int*>(nullptr), items, n_large,
                static_cast<int*>(nullptr), static_cast<int*>(nullptr), s),
            "leiden: part large-tree sort query");
        std::size_t scan_need = 0;
        cuda_check(cub::DeviceScan::ExclusiveSum(
                       nullptr, scan_need, static_cast<int*>(nullptr),
                       static_cast<int*>(nullptr), n_large + 1, s),
                   "leiden: part large-tree scan query");
        const std::size_t need_cub = std::max(seg_need, scan_need) > cub_bytes
                                         ? std::max(seg_need, scan_need)
                                         : 0;
        const std::size_t off_bytes =
            align_up(static_cast<std::size_t>(n_large + 1) * sizeof(int));
        const std::size_t k_bytes =
            align_up(static_cast<std::size_t>(large_members) * sizeof(u64));
        const std::size_t v_bytes =
            align_up(static_cast<std::size_t>(large_members) * sizeof(int));
        const std::size_t total =
            2 * off_bytes + 2 * k_bytes + 2 * v_bytes + align_up(need_cub);
        GiantTempBlock tmp(grow, total, s);
        char* p = tmp.p;
        int* sizes = reinterpret_cast<int*>(p);
        p += off_bytes;
        int* offsets = reinterpret_cast<int*>(p);
        p += off_bytes;
        u64* keys_a = reinterpret_cast<u64*>(p);
        p += k_bytes;
        u64* keys_b = reinterpret_cast<u64*>(p);
        p += k_bytes;
        int* vals_a = reinterpret_cast<int*>(p);
        p += v_bytes;
        int* vals_b = reinterpret_cast<int*>(p);
        p += v_bytes;
        void* cub_p = need_cub ? static_cast<void*>(p) : cub;
        std::size_t cub_b = need_cub ? need_cub : cub_bytes;

        large_tree_sizes_kernel<<<grid_items(n_large + 1), kBlock, 0, s>>>(
            large_list, n_large, tree_offset, v0, sizes);
        CUDA_CHECK_LAST_ERROR(large_tree_sizes_kernel);
        std::size_t tb = cub_b;
        cuda_check(cub::DeviceScan::ExclusiveSum(cub_p, tb, sizes, offsets,
                                                 n_large + 1, s),
                   "leiden: part large-tree scan");
        large_tree_pack_kernel<<<grid_for(n_large, 1, kBlock), kBlock, 0, s>>>(
            large_list, n_large, tree_offset, v0, offsets, rb.members,
            rb.flipped, rp.ctx_order, keys_a, vals_a);
        CUDA_CHECK_LAST_ERROR(large_tree_pack_kernel);
        tb = cub_b;
        cuda_check(cub::DeviceSegmentedSort::SortPairs(
                       cub_p, tb, keys_a, keys_b, vals_a, vals_b, items,
                       n_large, offsets, offsets + 1, s),
                   "leiden: part large-tree sort");
        tree_commit_large_compact_kernel<<<grid_for(n_large, 1, kCommitBlock),
                                           kCommitBlock, 0, s>>>(
            large_list, n_large, offsets, vals_b, khat, rb.ext, rb.inner, S, KS,
            rp.lam, rb.r, ctl);
        CUDA_CHECK_LAST_ERROR(tree_commit_large_compact_kernel);
        tmp.release();
    }
    if (n_giant > 0) {
        const std::size_t meta_bytes =
            static_cast<std::size_t>(n_giant) * 3 * sizeof(int);
        std::vector<int> h_meta(static_cast<std::size_t>(n_giant) * 3);
        {
            GiantTempBlock meta_dev(grow, meta_bytes, s);
            giant_tree_meta_kernel<<<grid_items(n_giant), kBlock, 0, s>>>(
                large_list, n_local, n_giant, tree_offset,
                reinterpret_cast<int*>(meta_dev.p), v0);
            CUDA_CHECK_LAST_ERROR(giant_tree_meta_kernel);
            cuda_check(cudaMemcpyAsync(h_meta.data(), meta_dev.p, meta_bytes,
                                       cudaMemcpyDeviceToHost, s),
                       "leiden: part giant tree meta");
            cuda_check(cudaStreamSynchronize(s),
                       "leiden: part giant tree meta sync");
            meta_dev.release();
        }
        for (int g = 0; g < n_giant; ++g) {
            const int t = h_meta[3 * g + 0];
            const int o = h_meta[3 * g + 1];
            const int size = h_meta[3 * g + 2];
            std::size_t sort_need = 0;
            cuda_check(
                cub::DeviceRadixSort::SortPairs(
                    nullptr, sort_need, static_cast<u64*>(nullptr),
                    static_cast<u64*>(nullptr), static_cast<int*>(nullptr),
                    static_cast<int*>(nullptr), size, 0, 34, s),
                "leiden: part giant-tree sort query");
            std::size_t scan_need = 0;
            cuda_check(cub::DeviceScan::ExclusiveSum(
                           nullptr, scan_need, static_cast<i64*>(nullptr),
                           static_cast<i64*>(nullptr), size, s),
                       "leiden: part giant-tree scan query");
            const std::size_t need_cub =
                std::max(sort_need, scan_need) > cub_bytes
                    ? std::max(sort_need, scan_need)
                    : 0;
            const std::size_t k_bytes =
                align_up(static_cast<std::size_t>(size) * sizeof(u64));
            const std::size_t v_bytes =
                align_up(static_cast<std::size_t>(size) * sizeof(int));
            GiantTempBlock tmp(
                grow, 2 * k_bytes + 2 * v_bytes + align_up(need_cub), s);
            char* p = tmp.p;
            u64* keys_a = reinterpret_cast<u64*>(p);
            p += k_bytes;
            u64* keys_b = reinterpret_cast<u64*>(p);
            p += k_bytes;
            int* vals_a = reinterpret_cast<int*>(p);
            p += v_bytes;
            int* vals_b = reinterpret_cast<int*>(p);
            p += v_bytes;
            void* cub_p = need_cub ? static_cast<void*>(p) : cub;
            std::size_t cub_b = need_cub ? need_cub : cub_bytes;

            const unsigned gs = grid_items(size);
            giant_tree_pack_kernel<<<gs, kBlock, 0, s>>>(
                o, size, rb.members, rb.flipped, rp.ctx_order, keys_a, vals_a);
            CUDA_CHECK_LAST_ERROR(giant_tree_pack_kernel);
            std::size_t tb = cub_b;
            cuda_check(
                cub::DeviceRadixSort::SortPairs(cub_p, tb, keys_a, keys_b,
                                                vals_a, vals_b, size, 0, 34, s),
                "leiden: part giant-tree sort");
            i64* k_buf = reinterpret_cast<i64*>(keys_a);
            i64* d_buf = reinterpret_cast<i64*>(keys_b);
            giant_tree_prep_kernel<<<gs, kBlock, 0, s>>>(
                t, 0, size, vals_b, khat, rb.ext, rb.inner, k_buf, d_buf, ctl);
            CUDA_CHECK_LAST_ERROR(giant_tree_prep_kernel);
            tb = cub_b;
            cuda_check(
                cub::DeviceScan::ExclusiveSum(cub_p, tb, k_buf, k_buf, size, s),
                "leiden: part giant-tree kpre scan");
            tb = cub_b;
            cuda_check(
                cub::DeviceScan::ExclusiveSum(cub_p, tb, d_buf, d_buf, size, s),
                "leiden: part giant-tree extpre scan");
            giant_tree_find_fail_kernel<<<gs, kBlock, 0, s>>>(
                0, size, vals_b, k_buf, d_buf, khat, rb.inner, S, KS, rp.lam,
                ctl);
            CUDA_CHECK_LAST_ERROR(giant_tree_find_fail_kernel);
            giant_tree_scatter_kernel<<<gs, kBlock, 0, s>>>(0, vals_b, rb.r,
                                                            ctl);
            CUDA_CHECK_LAST_ERROR(giant_tree_scatter_kernel);
            tmp.release();
        }
    }
}

inline void refine_r9_calls(i64 n, const RefineBufs& rb, int* cmap, void* cub,
                            std::size_t cub_bytes, Control* ctl,
                            std::vector<KernelCall>& out,
                            int* flags_buf = nullptr) {
    int* fbuf = flags_buf ? flags_buf : rb.tree_count;
    const std::size_t base = out.size();
    out.resize(base + 5);
    out[base + 0].set(true, host_flags_kernel, dim3(grid_items(n + 1)),
                      dim3(kBlock), 0, rb.r, n, fbuf);
    scan_calls(&out[base + 1], ScanArray<int, int>{fbuf}, rb.cid, n + 1, cub,
               cub_bytes);
    out[base + 4].set(true, cmap_kernel, dim3(grid_items(n)), dim3(kBlock), 0,
                      rb.r, rb.cid, n, cmap, ctl);
}

// PLEIDEN_R of a level with move partition S (ids < C) and volumes KS: cmap
// and ctl->n_next without a host sync (except reading giant-tree counts when
// n > kGiantTreeSize). `pre` (COMPACT) and R1-R8 run as one call list, R9's
// calls go to `tail` (AGGREGATE stage 1) or launch.
template <WKind K>
void run_refine(const i64* indptr, const int* indices, EdgeW<K> w,
                const i64* khat, const int* S, const i64* KS, i64 n, i64 C,
                const RefineParams& rp, const RefineBufs& rb, int* cmap,
                void* cub, std::size_t cub_bytes, Control* ctl, cudaStream_t s,
                const i64* C_dev = nullptr, GraphChain* graph = nullptr,
                std::vector<KernelCall>* tail = nullptr,
                std::vector<KernelCall> pre = {}, i64 nnz = 0,
                bool has_heavy = false, void* pinned = nullptr) {
    if (n == 0) {
        launch_chain(pre, nullptr, s);
        cuda_check(cudaMemsetAsync(&ctl->n_next, 0, sizeof(i64), s),
                   "leiden: refine empty");
        return;
    }
    std::vector<KernelCall> c = std::move(pre);
    std::size_t ends[3] = {};
    refine_calls(indptr, indices, w, khat, S, KS, n, C, rp, rb, cub, cub_bytes,
                 ctl, C_dev, c, ends, nnz, has_heavy);
    launch_chain(c, graph, s);
    refine_large(n, khat, S, KS, rp, rb, cub, cub_bytes, ctl, s, pinned);
    // R9 (the host flags reuse tree_count)
    if (tail) {
        refine_r9_calls(n, rb, cmap, cub, cub_bytes, ctl, *tail);
    } else {
        std::vector<KernelCall> r9;
        refine_r9_calls(n, rb, cmap, cub, cub_bytes, ctl, r9);
        launch_chain(r9, nullptr, s);
    }
}

}  // namespace leiden

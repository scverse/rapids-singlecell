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

// R1: ext_v = W(v, S - v). The vertex may merge when its edges to the
// rest of S meet the null-model expectation (Traag et al., Algorithm A.2).
// Strided warp-per-row eliminates consecutive-row hub bunching; heavy rows
// (> kHeavyRowDeg) split across CTAs via refine_ext_u_heavy_kernel.
template <WKind K>
__global__ void refine_ext_u_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices, EdgeW<K> w,
    const i64* __restrict__ khat, const int* __restrict__ S,
    const i64* __restrict__ KS, const Strength* __restrict__ kstr,
    const Strength* __restrict__ KSstr, i64 n, i64 C_host,
    const i64* __restrict__ C_dev, double lam, bool split_heavy,
    i64* __restrict__ ext, unsigned char* __restrict__ U, int* __restrict__ SU,
    Control* ctl) {
    const i64 C = C_dev ? *C_dev : C_host;
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    const bool directed = kstr != nullptr;
    for (i64 v = warp0; v < n; v += nwarps) {
        int s = S[v];
        if (s < 0 || s >= C) {
            if (lane == 0) {
                atomicOr(&ctl->flags, kFlagBadLabel);
                ext[v] = 0;
                U[v] = 0;
                SU[v] = -1;
            }
            continue;
        }
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];
        if (split_heavy && e - b > kHeavyRowDeg) {
            if (lane == 0) {
                ext[v] = 0;
                U[v] = 0;
                SU[v] = -1;
            }
            continue;
        }
        i64 acc = 0;
        for (i64 j = b + lane; j < e; j += kWarp) {
            const int u = __ldcs(&indices[j]);
            if (u == v) continue;
            const i64 x = w.cs(j);
            if (x > 0 && S[u] == s) acc += x;
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            ext[v] = acc;
            const bool u_ok =
                directed
                    ? acc >= pen(kstr ? KSstr[s] - kstr[v] : Strength{0, 0},
                                 make_mult<true>(kstr[v], lam))
                    : acc >= pen(KS[s] - khat[v], make_mult(khat[v], lam));
            U[v] = u_ok ? 1 : 0;
            SU[v] = u_ok ? s : -1;  // R2's neighbour test in one gather
        }
    }
}

__global__ void refine_ext_u_heavy_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    RuntimeEdgeW w, const int* __restrict__ S, i64 n, i64 nnz, i64 C_host,
    const i64* __restrict__ C_dev, i64* __restrict__ ext) {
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
            indptr, n, e0, e1, s_rows, [&](i64 v, i64, i64, i64 sb, i64 se) {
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
    const Strength* __restrict__ kstr, const Strength* __restrict__ KSstr,
    const i64* __restrict__ ext, i64 n, i64 C_host,
    const i64* __restrict__ C_dev, double lam, unsigned char* __restrict__ U,
    int* __restrict__ SU) {
    const i64 C = C_dev ? *C_dev : C_host;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    const bool directed = kstr != nullptr;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        if (indptr[v + 1] - indptr[v] <= kHeavyRowDeg) continue;
        const int s = S[v];
        bool u_ok = false;
        if (s >= 0 && s < C) {
            u_ok = directed ? ext[v] >= pen(KSstr[s] - kstr[v],
                                            make_mult<true>(kstr[v], lam))
                            : ext[v] >=
                                  pen(KS[s] - khat[v], make_mult(khat[v], lam));
        }
        U[v] = u_ok ? 1 : 0;
        SU[v] = u_ok ? s : -1;
    }
}

// R2: hn_v = argmax of (key, -u), key = w_vu - pen_v(k_u) >= 0, over counted U
// neighbours u in S_v (SU = U_u ? S_u : -1); v if U_v fails or there is none.
template <WKind K, bool Directed>
__global__ void refine_choose_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices, EdgeW<K> w,
    const i64* __restrict__ khat, const Strength* __restrict__ kstr,
    const int* __restrict__ S, const unsigned char* __restrict__ U,
    const int* __restrict__ SU, i64 n, double lam, bool split_heavy,
    int* __restrict__ hn, int* __restrict__ root, i64* __restrict__ best_key,
    int* __restrict__ best_u) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 v = warp0; v < n; v += nwarps) {
        if (!U[v]) {
            if (lane == 0) {
                hn[v] = static_cast<int>(v);
                root[v] = static_cast<int>(v);
            }
            continue;
        }
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];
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
        PenaltyMult<Directed> mv{};
        if (lane == 0)
            mv = make_mult<Directed>(load_strength<Directed>(khat, kstr, v),
                                     lam);
        mv = warp_broadcast(mv, 0);
        i64 bk = -1;       // best key (valid keys are >= 0)
        int bv = INT_MAX;  // its vertex
        for (i64 j = b + lane; j < e; j += kWarp) {
            const int u = __ldcs(&indices[j]);
            if (u == v || SU[u] != s) continue;  // S_u == S_v, U_u
            const i64 x = w.cs(j);
            if (x <= 0) continue;  // not counted
            const i64 key = x - pen(load_strength<Directed>(khat, kstr, u), mv);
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
    RuntimeEdgeW w, const i64* __restrict__ khat,
    const Strength* __restrict__ kstr, const int* __restrict__ S,
    const unsigned char* __restrict__ U, const int* __restrict__ SU, i64 n,
    i64 nnz, double lam, i64* __restrict__ best_key) {
    __shared__ i64 s_rows[3];
    __shared__ i64 s_bk[kWarpsPerBlock];
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1), wib = tid / kWarp;
    const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
    const bool directed = kstr != nullptr;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kHeavyTile;
        const i64 e1 = e0 + kHeavyTile < nnz ? e0 + kHeavyTile : nnz;
        for_each_heavy_row_in_tile(
            indptr, n, e0, e1, s_rows, [&](i64 v, i64, i64, i64 sb, i64 se) {
                if (!U[v]) return;
                const int sv = S[v];
                const DirectedMult md =
                    directed ? make_mult<true>(kstr[v], lam) : DirectedMult{};
                const Mult mu = directed ? Mult{} : make_mult(khat[v], lam);
                i64 bk = -1;
                for (i64 j = sb + tid; j < se; j += blockDim.x) {
                    const int u = __ldcs(&indices[j]);
                    if (u == v || SU[u] != sv) continue;
                    const i64 x = w.cs(j);
                    if (x <= 0) continue;
                    const i64 key =
                        x - (directed ? pen(kstr[u], md) : pen(khat[u], mu));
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
    RuntimeEdgeW w, const i64* __restrict__ khat,
    const Strength* __restrict__ kstr, const int* __restrict__ S,
    const unsigned char* __restrict__ U, const int* __restrict__ SU, i64 n,
    i64 nnz, double lam, const i64* __restrict__ best_key,
    int* __restrict__ best_u) {
    __shared__ i64 s_rows[3];
    __shared__ int s_bu[kWarpsPerBlock];
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1), wib = tid / kWarp;
    const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
    const bool directed = kstr != nullptr;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kHeavyTile;
        const i64 e1 = e0 + kHeavyTile < nnz ? e0 + kHeavyTile : nnz;
        for_each_heavy_row_in_tile(
            indptr, n, e0, e1, s_rows, [&](i64 v, i64, i64, i64 sb, i64 se) {
                if (!U[v]) return;
                const i64 target = best_key[v];
                if (target < 0) return;
                const int sv = S[v];
                const DirectedMult md =
                    directed ? make_mult<true>(kstr[v], lam) : DirectedMult{};
                const Mult mu = directed ? Mult{} : make_mult(khat[v], lam);
                int bv = INT_MAX;
                for (i64 j = sb + tid; j < se; j += blockDim.x) {
                    const int u = __ldcs(&indices[j]);
                    if (u == v || SU[u] != sv) continue;
                    const i64 x = w.cs(j);
                    if (x <= 0) continue;
                    const i64 key =
                        x - (directed ? pen(kstr[u], md) : pen(khat[u], mu));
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
    const i64* __restrict__ indptr, const unsigned char* __restrict__ U, i64 n,
    const i64* __restrict__ best_key, const int* __restrict__ best_u,
    int* __restrict__ hn, int* __restrict__ root) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        if (indptr[v + 1] - indptr[v] <= kHeavyRowDeg || !U[v]) continue;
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
    const int* __restrict__ rf, const int* __restrict__ tree_offset, i64 n,
    u64 ctx_order, bool split_heavy, i64* __restrict__ inner) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 v = warp0; v < n; v += nwarps) {
        const int r0 = root[v];
        if (tree_offset[r0 + 1] - tree_offset[r0] <= 1) {
            if (lane == 0) inner[v] = 0;
            continue;
        }
        const i64 b = indptr[v], e = indptr[v + 1];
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
    const int* __restrict__ tree_offset, i64 n, i64 nnz, u64 ctx_order,
    i64* __restrict__ inner) {
    __shared__ i64 s_rows[3];
    __shared__ i64 s_w[kWarpsPerBlock];
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1), wib = tid / kWarp;
    const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kHeavyTile;
        const i64 e1 = e0 + kHeavyTile < nnz ? e0 + kHeavyTile : nnz;
        for_each_heavy_row_in_tile(
            indptr, n, e0, e1, s_rows, [&](i64 v, i64, i64, i64 sb, i64 se) {
                const int r0 = root[v];
                if (tree_offset[r0 + 1] - tree_offset[r0] <= 1) return;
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
            root[v] = now;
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

// R8: the members of a tree are visited in sorted order; member x at position
// j >= 1 joins the community formed by the members at positions < j (the
// prefix) iff refine_commit_ok holds. kpre = summed node weight of the prefix,
// extpre = W(prefix, S - prefix) (exact; the exclusive prefix sum of
// ext - 2 inner, with inner_x = W(x, members before x) and inner_root = 0),
// ks = K_S, kx = k_x, ix = inner_x = W(x, prefix), lam = lambda_hat.
// The gain of joining the prefix must be nonnegative, and the prefix must
// remain sufficiently connected to the rest of S (Traag et al. 2019,
// Algorithm A.2 lines 37-38; pLeiden, Lemma 1). For a directed graph the
// expected edge mass across each cut uses the strengths in both directions.
template <bool Directed>
__device__ __forceinline__ bool refine_commit_ok(Strength kpre, i64 extpre,
                                                 Strength ks, Strength kx,
                                                 i64 ix, double lam) {
    const bool gain = ix >= pen(kpre, make_mult<Directed>(kx, lam));
    const bool well = extpre >= pen(ks - kpre, make_mult<Directed>(kpre, lam));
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
template <bool Directed>
__global__ void tree_commit_thread_kernel(
    const int* __restrict__ tree_list, const int* __restrict__ tree_offset,
    const int* __restrict__ members, const unsigned char* __restrict__ flipped,
    const i64* __restrict__ khat, const i64* __restrict__ ext,
    const i64* __restrict__ inner, const int* __restrict__ S,
    const i64* __restrict__ KS, const Strength* __restrict__ kstr,
    const Strength* __restrict__ KSstr, double lam, u64 ctx_order,
    int* __restrict__ r, Control* ctl) {
    const i64 count = ctl->tree_list_count[kTreeThread];
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const int t = tree_list[i];
        const int o = tree_offset[t];
        const int size = tree_offset[t + 1] - o;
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
        const auto ks = load_strength<Directed>(KS, KSstr, S[x0]);
        auto kpre = load_strength<Directed>(khat, kstr, x0);
        i64 extpre = ext[x0] - 2 * inner[x0];
        bool open = true;
#pragma unroll
        for (int k = 1; k < kTinyTree; ++k) {
            if (open && k < size) {
                const int xk = x[k];
                const auto kx = load_strength<Directed>(khat, kstr, xk);
                const i64 ix = inner[xk];
                if (refine_commit_ok<Directed>(kpre, extpre, ks, kx, ix, lam)) {
                    r[xk] = x0;
                    kpre.total += kx.total;
                    kpre.out += kx.out;
                    extpre += ext[xk] - 2 * ix;
                } else {
                    open = false;
                }
            }
        }
        if (x0 != t) atomicOr(&ctl->flags, kFlagForestInvariant);
    }
}

template <bool Directed>
__global__ void tree_commit_warp_kernel(
    const int* __restrict__ tree_list, i64 n,
    const int* __restrict__ tree_offset, const int* __restrict__ members,
    const unsigned char* __restrict__ flipped, const i64* __restrict__ khat,
    const i64* __restrict__ ext, const i64* __restrict__ inner,
    const int* __restrict__ S, const i64* __restrict__ KS,
    const Strength* __restrict__ kstr, const Strength* __restrict__ KSstr,
    double lam, u64 ctx_order, int* __restrict__ r, Control* ctl) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    const i64 count = ctl->tree_list_count[kTreeWarp];
    for (i64 i = warp0; i < count; i += nwarps) {
        const int t = tree_list[n - 1 - i];
        const int o = tree_offset[t];
        const int size = tree_offset[t + 1] - o;
        u64 key = kOrdPad;
        int x = -1;
        if (lane < size) {
            x = members[o + lane];
            key = static_cast<u64>(refine_ord(ctx_order, x, flipped[x] != 0));
        }
        refine_warp_sort(key, x);
        const bool valid = lane < size;
        Strength kx{};
        i64 dx = 0, ix = 0;
        if (valid) {
            kx = load_strength<Directed>(khat, kstr, x);
            ix = inner[x];
            dx = ext[x] - 2 * ix;
        }
        Strength kpre{refine_warp_scan(kx.total), 0};
        if constexpr (Directed) kpre.out = refine_warp_scan(kx.out);
        const i64 extpre = refine_warp_scan(dx);
        const int x0 = __shfl_sync(kFullMask, x, 0);
        const auto ks = load_strength<Directed>(KS, KSstr, S[x0]);
        const bool ok =
            !valid || lane == 0 ||
            refine_commit_ok<Directed>(kpre, extpre, ks, kx, ix, lam);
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
    const int* __restrict__ S, const i64* __restrict__ KS,
    const Strength* __restrict__ kstr, const Strength* __restrict__ KSstr,
    double lam, int* __restrict__ r, Control* ctl) {
    using Scan = cub::BlockScan<i64, kCommitBlock>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int s_fail;
    const int tid = threadIdx.x;
    const i64 count = ctl->tree_list_count[kTreeLarge];
    const bool directed = kstr != nullptr;
    for (i64 i = blockIdx.x; i < count; i += gridDim.x) {
        const int t = large_list[i];
        const int o = tree_offset[t];
        const int size = tree_offset[t + 1] - o;
        const int x0 = sorted_vals[o];
        const Strength ks = directed ? KSstr[S[x0]] : Strength{KS[S[x0]], 0};
        Strength carry{};
        i64 carry_d = 0;
        for (int c0 = 0; c0 < size; c0 += kCommitBlock) {
            const int j = c0 + tid;
            const bool valid = j < size;
            int x = -1;
            Strength kx{};
            i64 dx = 0, ix = 0;
            if (valid) {
                x = sorted_vals[o + j];
                kx = directed ? kstr[x] : Strength{khat[x], 0};
                ix = inner[x];
                dx = ext[x] - 2 * ix;
            }
            if (tid == 0) s_fail = INT_MAX;
            Strength es{}, ts{};
            i64 ed, td;
            Scan(tmp).ExclusiveSum(kx.total, es.total, ts.total);
            if (directed) {
                __syncthreads();
                Scan(tmp).ExclusiveSum(kx.out, es.out, ts.out);
            }
            __syncthreads();
            Scan(tmp).ExclusiveSum(dx, ed, td);
            const Strength kpre{carry.total + es.total, carry.out + es.out};
            const i64 extpre = carry_d + ed;
            if (valid && j >= 1) {
                const bool ok = directed ? refine_commit_ok<true>(
                                               kpre, extpre, ks, kx, ix, lam)
                                         : refine_commit_ok<false>(
                                               kpre, extpre, ks, kx, ix, lam);
                if (!ok) atomicMin(&s_fail, j);
            }
            __syncthreads();
            const int f = s_fail;
            if (valid && j >= 1 && j < f) r[x] = x0;
            __syncthreads();
            if (f != INT_MAX) break;  // block-uniform
            carry.total += ts.total;
            carry.out += ts.out;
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
                                       int* __restrict__ meta_out) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_giant; i += stride) {
        const int t = large_list[n - 1 - i];
        const int o = tree_offset[t];
        meta_out[3 * i + 0] = t;
        meta_out[3 * i + 1] = o;
        meta_out[3 * i + 2] = tree_offset[t + 1] - o;
    }
}

__global__ void giant_tree_prep_kernel(
    int t, int o, int size, const int* __restrict__ sorted_vals,
    const i64* __restrict__ khat, const Strength* __restrict__ kstr,
    const i64* __restrict__ ext, const i64* __restrict__ inner,
    i64* __restrict__ k_in, i64* __restrict__ ko_in, i64* __restrict__ d_in,
    Control* ctl) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ctl->giant_min_fail = size;
        if (sorted_vals[o] != t) atomicOr(&ctl->flags, kFlagForestInvariant);
    }
    const bool directed = kstr != nullptr;
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         j < size; j += stride) {
        const int x = sorted_vals[o + j];
        const i64 ix = inner[x];
        if (directed) {
            const Strength kx = kstr[x];
            k_in[j] = kx.total;
            ko_in[j] = kx.out;
        } else {
            k_in[j] = khat[x];
        }
        d_in[j] = ext[x] - 2 * ix;
    }
}

__global__ void giant_tree_find_fail_kernel(
    int o, int size, const int* __restrict__ sorted_vals,
    const i64* __restrict__ kpre, const i64* __restrict__ kpre_out,
    const i64* __restrict__ extpre, const i64* __restrict__ khat,
    const Strength* __restrict__ kstr, const i64* __restrict__ inner,
    const int* __restrict__ S, const i64* __restrict__ KS,
    const Strength* __restrict__ KSstr, double lam, Control* ctl) {
    __shared__ int s_min[kWarpsPerBlock];
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1), wib = tid / kWarp;
    const bool directed = kstr != nullptr;
    const int s0 = S[sorted_vals[o]];
    const Strength ks = directed ? KSstr[s0] : Strength{KS[s0], 0};
    int best = size;
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int j = static_cast<int>(blockIdx.x * blockDim.x + tid); j < size;
         j += stride) {
        if (j < 1) continue;
        const int x = sorted_vals[o + j];
        const Strength kp{kpre[j], directed ? kpre_out[j] : 0};
        const Strength kx = directed ? kstr[x] : Strength{khat[x], 0};
        const bool ok =
            directed
                ? refine_commit_ok<true>(kp, extpre[j], ks, kx, inner[x], lam)
                : refine_commit_ok<false>(kp, extpre[j], ks, kx, inner[x], lam);
        if (!ok) {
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
    const Strength* kstr = nullptr;
    const Strength* KSstr = nullptr;
};

inline void refine_check_cub(std::size_t need, std::size_t have,
                             const char* what) {
    if (need > have)
        throw std::runtime_error(std::string("leiden: CUB temp storage for ") +
                                 what + " exceeds the carved region");
}

// PLEIDEN_R of a level with move partition S (ids < C) and volumes KS: cmap
// and ctl->n_next without a host sync (except reading giant-tree counts when
// n > kGiantTreeSize). `pre` (COMPACT) and R1-R8 run as one call list, R9's
// calls go to `tail` (AGGREGATE stage 1) or launch.
template <bool Directed, WKind K>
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
    const unsigned gi = grid_items(n);
    const TreeClasses& tc = rp.trees;
    const bool split_heavy = has_heavy && nnz > kHeavyRowDeg;
    const i64 ntiles = split_heavy ? (nnz + kHeavyTile - 1) / kHeavyTile : 0;
    std::vector<KernelCall> c = std::move(pre);
    std::size_t k = c.size();
    c.resize(k + (split_heavy ? 24 : 16));
    const RuntimeEdgeW rw = to_runtime_edge_w(w);
    // rb.cid (free until R9) carries SU from R1 to R2 and rf from R5 to R7.
    // rb.inner and rb.r (free during R2) carry heavy best_key / best_u.
    c[k++].set(true, refine_ext_u_kernel<K>,
               dim3(grid_occ(refine_ext_u_kernel<K>, n, kWarpsPerBlock)),
               dim3(kBlock), 0, indptr, indices, w, khat, S, KS, rp.kstr,
               rp.KSstr, n, C, C_dev, rp.lam, split_heavy, rb.ext, rb.U, rb.cid,
               ctl);
    if (split_heavy) {
        c[k++].set(true, refine_ext_u_heavy_kernel,
                   dim3(grid_occ(refine_ext_u_heavy_kernel, ntiles, 1)),
                   dim3(kBlock), 0, indptr, indices, rw, S, n, nnz, C, C_dev,
                   rb.ext);
        c[k++].set(true, refine_ext_u_heavy_finish_kernel, dim3(gi),
                   dim3(kBlock), 0, indptr, khat, S, KS, rp.kstr, rp.KSstr,
                   rb.ext, n, C, C_dev, rp.lam, rb.U, rb.cid);
    }
    c[k++].set(
        true, refine_choose_kernel<K, Directed>,
        dim3(grid_occ(refine_choose_kernel<K, Directed>, n, kWarpsPerBlock)),
        dim3(kBlock), 0, indptr, indices, w, khat, rp.kstr, S, rb.U, rb.cid, n,
        rp.lam, split_heavy, rb.hn, rb.root, rb.inner, rb.r);
    if (split_heavy) {
        c[k++].set(true, refine_choose_heavy_maxkey_kernel,
                   dim3(grid_occ(refine_choose_heavy_maxkey_kernel, ntiles, 1)),
                   dim3(kBlock), 0, indptr, indices, rw, khat, rp.kstr, S, rb.U,
                   rb.cid, n, nnz, rp.lam, rb.inner);
        c[k++].set(true, refine_choose_heavy_minu_kernel,
                   dim3(grid_occ(refine_choose_heavy_minu_kernel, ntiles, 1)),
                   dim3(kBlock), 0, indptr, indices, rw, khat, rp.kstr, S, rb.U,
                   rb.cid, n, nnz, rp.lam, static_cast<const i64*>(rb.inner),
                   rb.r);
        c[k++].set(true, refine_choose_heavy_finish_kernel, dim3(gi),
                   dim3(kBlock), 0, indptr, rb.U, n,
                   static_cast<const i64*>(rb.inner),
                   static_cast<const int*>(rb.r), rb.hn, rb.root);
    }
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
    c[k++].set(true, refine_inner_kernel<K>,
               dim3(grid_occ(refine_inner_kernel<K>, n, kWarpsPerBlock)),
               dim3(kBlock), 0, indptr, indices, w, rb.root, rb.flipped, rb.cid,
               rb.tree_offset, n, rp.ctx_order, split_heavy, rb.inner);
    if (split_heavy) {
        c[k++].set(true, refine_inner_heavy_kernel,
                   dim3(grid_occ(refine_inner_heavy_kernel, ntiles, 1)),
                   dim3(kBlock), 0, indptr, indices, rw, rb.root, rb.flipped,
                   rb.cid, rb.tree_offset, n, nnz, rp.ctx_order, rb.inner);
    }
    // R8 classes over device-resident counts (impossible classes disabled)
    c[k++].set(
        n >= 2, tree_commit_thread_kernel<Directed>,
        dim3(grid_occ(tree_commit_thread_kernel<Directed>, n / 2 + 1, kBlock)),
        dim3(kBlock), 0, rb.tree_list, rb.tree_offset, rb.members, rb.flipped,
        khat, rb.ext, rb.inner, S, KS, rp.kstr, rp.KSstr, rp.lam, rp.ctx_order,
        rb.r, ctl);
    c[k++].set(n > tc.thread, tree_commit_warp_kernel<Directed>,
               dim3(grid_rows(n / (tc.thread + 1) + 1)), dim3(kBlock), 0,
               rb.tree_list, n, rb.tree_offset, rb.members, rb.flipped, khat,
               rb.ext, rb.inner, S, KS, rp.kstr, rp.KSstr, rp.lam, rp.ctx_order,
               rb.r, ctl);
    c.resize(static_cast<std::size_t>(k));
    launch_chain(c, graph, s);
    if (n > tc.warp) {  // trees larger than a warp can exist
        int n_large = -1;
        int n_giant = 0;
        if (n > kGiantTreeSize) {
            int counts[4] = {};
            void* dst = pinned ? pinned : static_cast<void*>(counts);
            cuda_check(
                cudaMemcpyAsync(dst, ctl->tree_list_count, sizeof(counts),
                                cudaMemcpyDeviceToHost, s),
                "leiden: refine tree counts");
            cuda_check(cudaStreamSynchronize(s), "leiden: refine tree sync");
            if (pinned) std::memcpy(counts, pinned, sizeof(counts));
            n_large = counts[kTreeLarge];
            n_giant = counts[kTreeGiant];
        }
        const int seg_count =
            n_large >= 0
                ? n_large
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
            cuda_check(cub::DeviceSegmentedSort::SortPairs(
                           nullptr, need, rb.sort_keys_a, rb.sort_keys_b,
                           rb.sort_vals_a, rb.sort_vals_b, items, seg_count,
                           begin, end, s),
                       "leiden: large-tree sort query");
            refine_check_cub(need, cub_bytes, "the large-tree sort");
            std::size_t tb = cub_bytes;
            cuda_check(
                cub::DeviceSegmentedSort::SortPairs(
                    cub, tb, rb.sort_keys_a, rb.sort_keys_b, rb.sort_vals_a,
                    rb.sort_vals_b, items, seg_count, begin, end, s),
                "leiden: large-tree sort");
            tree_commit_large_kernel<<<grid_for(seg_count, 1, kCommitBlock),
                                       kCommitBlock, 0, s>>>(
                rb.large_list, rb.tree_offset, rb.sort_vals_b, khat, rb.ext,
                rb.inner, S, KS, rp.kstr, rp.KSstr, rp.lam, rb.r, ctl);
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
            cuda_check(cudaStreamSynchronize(s),
                       "leiden: giant tree meta sync");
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
                i64* ko_buf = Directed ? rb.kout_buf + o : nullptr;
                giant_tree_prep_kernel<<<gs, kBlock, 0, s>>>(
                    t, o, size, rb.sort_vals_b, khat, rp.kstr, rb.ext, rb.inner,
                    k_buf, ko_buf, d_buf, ctl);
                CUDA_CHECK_LAST_ERROR(giant_tree_prep_kernel);
                tb = cub_bytes;
                cuda_check(cub::DeviceScan::ExclusiveSum(cub, tb, k_buf, k_buf,
                                                         size, s),
                           "leiden: giant-tree kpre scan");
                if constexpr (Directed) {
                    tb = cub_bytes;
                    cuda_check(cub::DeviceScan::ExclusiveSum(cub, tb, ko_buf,
                                                             ko_buf, size, s),
                               "leiden: giant-tree kpre_out scan");
                }
                tb = cub_bytes;
                cuda_check(cub::DeviceScan::ExclusiveSum(cub, tb, d_buf, d_buf,
                                                         size, s),
                           "leiden: giant-tree extpre scan");
                giant_tree_find_fail_kernel<<<gs, kBlock, 0, s>>>(
                    o, size, rb.sort_vals_b, k_buf, ko_buf, d_buf, khat,
                    rp.kstr, rb.inner, S, KS, rp.KSstr, rp.lam, ctl);
                CUDA_CHECK_LAST_ERROR(giant_tree_find_fail_kernel);
                giant_tree_scatter_kernel<<<gs, kBlock, 0, s>>>(
                    o, rb.sort_vals_b, rb.r, ctl);
                CUDA_CHECK_LAST_ERROR(giant_tree_scatter_kernel);
            }
        }
    }
    // R9 (the host flags reuse tree_count)
    std::vector<KernelCall> r9(5);
    r9[0].set(true, host_flags_kernel, dim3(grid_items(n + 1)), dim3(kBlock), 0,
              rb.r, n, rb.tree_count);
    scan_calls(&r9[1], ScanArray<int, int>{rb.tree_count}, rb.cid, n + 1, cub,
               cub_bytes);
    r9[4].set(true, cmap_kernel, dim3(gi), dim3(kBlock), 0, rb.r, rb.cid, n,
              cmap, ctl);
    if (tail) {
        tail->insert(tail->end(), r9.begin(), r9.end());
    } else {
        launch_chain(r9, nullptr, s);
    }
}

}  // namespace leiden

#pragma once

// AGGREGATE: contraction of level l by the refined partition (cmap). A1 member
// counts and windows (sums of member degrees); A2 members grouped by coarse id,
// listed by gather class; A3 gathers into hash tables; A4 scan, stats and
// compaction of the holey rows into the arena bottom; A6 P_{l+1} and the level
// metadata. A coarse row holds the exact int64 sums of its members' counted
// entries that agg_drop_entry keeps, per coarse neighbour, rounded once to
// fp32 (integers >= 1, up to 2^-24 relative error: the coarse levels decide on
// these), in hash-slot order (which nothing reads).

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>

#include <functional>
#include <initializer_list>

#include "arena.cuh"
#include "kernels_scan.cuh"

namespace leiden {

using namespace nb::literals;

// Gather classes by window, and the distinct keys per multi-pass pass.
struct GatherClasses {
    int warp = 128;            // <= 128: warp, 256-slot table (load <= 0.5)
    int wide = 256;            // <= 256: warp, 512-slot table (load <= 0.5)
    int block = 2048;          // <= 2048: block, one pass
    int pass_capacity = 3072;  // multi-pass: distinct keys per pass (0.75)
};
// clist: warp class from the front, block class from the back; wide: own list.
enum : int { kGatherWarp = 0, kGatherBlock = 1, kGatherWide = 2 };

struct AggregateOptions {
    GatherClasses gather;
    ClassThresholds move;  // degree classes reported for level l + 1 (SL2)
    GraphChain* stage1 = nullptr;  // aggregate_begin as one replay (M7)
    bool low_memory = false;       // two-pass gather: skip holey arena-top copy
};

template <typename OW>
__device__ __forceinline__ OW agg_weight(i64 x) {
    if constexpr (std::is_same_v<OW, float>)
        return __ll2float_rn(x);
    else
        return static_cast<OW>(x);
}

constexpr u32 kFlagGatherInvariant = 1u << 25;

constexpr int kAggWarpSlots = 256;  // warp class: 8 warps per block
constexpr int kAggWideSlots = 512;  // wide-warp class: 4 warps per block
constexpr int kAggWideWarps = 4;
constexpr int kAggBlockSlots = 4096;
constexpr std::size_t kAggBlockSmem =
    kAggBlockSlots * (sizeof(u64) + sizeof(int));  // 48 KB dynamic
constexpr i64 kAggGiantWin = 16384;                // multi-CTA sort+reduce
constexpr i64 kAggGiantChunkWin = 4000000;         // bounded temp VRAM (~128MB)
constexpr i64 kAggGiantChunkMem = 1000000;         // member batch cap (~16MB)
__device__ __forceinline__ int agg_pow2(i64 x) {
    return x <= 1 ? 1 : 1 << (32 - __clz(static_cast<int>(x - 1)));
}

// agg_drop_entry: whether the entry (v, u) of a member v of coarse vertex c,
// with cu = cmap[u], is left out of the coarse row of c. Coarse node weights
// are carried separately (khat_next[c] = the summed k_hat of c's members).
// Implemented: cu == c, the self-loops (C, C) of the multiset E of Traag et
// al. 2019, Algorithm A.2 lines 44-47 (AggregateGraph), whose weight k_hat
// already carries: Gilbert & Madduri 2026 (arXiv:2608.01503), Section IV-B
// ("Edges inducing self-loops in the coarse graph are ignored, as cluster
// sizes are tracked separately") and Algorithm 4 line 11 (C[v] != C[u]).
__device__ __forceinline__ bool agg_drop_entry(int cu, int c) {
    return cu == c;
}

// Zeroes [0, n] of the member counts, windows, row lengths and the counters.
__global__ void agg_init_kernel(i64 n, int* __restrict__ mcnt,
                                i64* __restrict__ win, i64* __restrict__ cdeg,
                                Control* ctl) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i <= n; i += stride) {
        mcnt[i] = 0;
        win[i] = 0;
        cdeg[i] = 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int k = 0; k < 3; ++k) ctl->gather_list_count[k] = 0;
        ctl->nnz_next = 0;
        for (int k = 0; k < kNumClasses; ++k) ctl->coarse_class_count[k] = 0;
        ctl->coarse_hub_ints = 0;
        ctl->hub_next = 0;
        ctl->gather_giant_count = 0;
        ctl->gather_giant_win = 0;
        ctl->coarse_heavy_rows = 0;
    }
}

__global__ void agg_count_kernel(const i64* __restrict__ indptr,
                                 const int* __restrict__ cmap, i64 v0,
                                 i64 n_local, int* __restrict__ mcnt,
                                 i64* __restrict__ win, Control* ctl) {
    __shared__ i64 s_d[kWarpsPerBlock][kWarp];
    const int lane = threadIdx.x & (kWarp - 1);
    const int wib = threadIdx.x / kWarp;
    const i64 nn = ctl->n_next;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 base = static_cast<i64>(blockIdx.x) * blockDim.x +
                    (threadIdx.x & ~(kWarp - 1));
         base < n_local; base += stride) {
        const i64 lv = base + lane;
        int c = -1;
        i64 d = 0;
        if (lv < n_local) {
            const i64 v = v0 + lv;
            const int cv = cmap[v];
            if (cv < 0 || cv >= nn) {
                atomicOr(&ctl->flags, kFlagBadLabel);
            } else {
                c = cv;
                d = indptr[lv + 1] - indptr[lv];
            }
        }
        s_d[wib][lane] = d;
        const unsigned m = __match_any_sync(kFullMask, c);
        __syncwarp();
        if (c >= 0 && lane == __ffs(m) - 1) {
            atomicAdd(&mcnt[c], __popc(m));
            i64 dsum = 0;
            for (unsigned mm = m; mm; mm &= mm - 1)
                dsum += s_d[wib][__ffs(mm) - 1];
            if (dsum)
                atomicAdd(reinterpret_cast<u64*>(&win[c]),
                          static_cast<u64>(dsum));
        }
        __syncwarp();
    }
}

__global__ void agg_scatter_kernel(const int* __restrict__ cmap, i64 n, i64 v0,
                                   i64 n_local, bool skip_empty,
                                   const int* __restrict__ mstart, int* mcnt,
                                   int* __restrict__ members,
                                   const i64* __restrict__ woff,
                                   GatherClasses gc, int* __restrict__ clist,
                                   int* __restrict__ clist_wide, Control* ctl) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 nn = ctl->n_next;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 base = static_cast<i64>(blockIdx.x) * blockDim.x +
                    (threadIdx.x & ~(kWarp - 1));
         base < n; base += stride) {
        const i64 i = base + lane;
        int c = -1;
        int cls = -1;
        if (i < n_local) {
            const int cv = cmap[v0 + i];
            if (cv >= 0 && cv < nn) c = cv;
        }
        if (i < nn) {
            const i64 win = woff[i + 1] - woff[i];
            if (!skip_empty || win > 0) {
                cls = win <= gc.warp   ? kGatherWarp
                      : win <= gc.wide ? kGatherWide
                                       : kGatherBlock;
            }
        }
        const int slot = warp_group_scatter(c, mcnt);
        if (slot >= 0) members[mstart[c] + slot] = static_cast<int>(v0 + i);
        int* cnt = ctl->gather_list_count;
        const int iw = warp_append(cls == kGatherWarp, &cnt[kGatherWarp]);
        const int id = warp_append(cls == kGatherWide, &cnt[kGatherWide]);
        const int ib = warp_append(cls == kGatherBlock, &cnt[kGatherBlock]);
        if (iw >= 0) clist[iw] = static_cast<int>(i);
        if (id >= 0) clist_wide[id] = static_cast<int>(i);
        if (ib >= 0) clist[n - 1 - ib] = static_cast<int>(i);
    }
}

// Warp per coarse vertex: members flattened into 32-edge chunks; match_any
// pre-aggregates equal coarse neighbours, the group leader inserts.
template <WKind K, int kSlots, int kWarps, typename OW = float>
__global__ void __launch_bounds__(kWarps* kWarp) agg_gather_warp_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices, EdgeW<K> w,
    const i64* __restrict__ khat, const int* __restrict__ cmap, i64 v0,
    const int* __restrict__ mstart, const int* __restrict__ members,
    const i64* __restrict__ woff, const int* __restrict__ list, int list_class,
    const i64* __restrict__ out_off, int* __restrict__ out_idx,
    OW* __restrict__ out_w, i64* __restrict__ cdeg, i64* __restrict__ khat_next,
    Control* ctl) {
    // int keys (-1 = free, restored by the output scan): 12 B per slot
    __shared__ int tkey[kWarps][kSlots];
    __shared__ i64 tval[kWarps][kSlots];
    __shared__ i64 wsum[kWarps][kWarp];
    const int wib = threadIdx.x / kWarp, lane = threadIdx.x & (kWarp - 1);
    for (int s = lane; s < kSlots; s += kWarp) tkey[wib][s] = -1;
    __syncwarp();
    const i64 warp0 = static_cast<i64>(blockIdx.x) * kWarps + wib;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarps;
    const i64 count = ctl->gather_list_count[list_class];
    for (i64 i = warp0; i < count; i += nwarps) {
        const int c = list[i];
        const i64 win = woff[c + 1] - woff[c];
        int tsize = agg_pow2(2 * win);
        tsize = tsize < kWarp ? kWarp : (tsize > kSlots ? kSlots : tsize);
        const unsigned tmask = static_cast<unsigned>(tsize - 1);
        const i64 m0 = mstart[c], m1 = mstart[c + 1];
        const i64 ob = out_off ? out_off[c] : 0;
        i64 ks = 0;
        for (i64 mb = m0; mb < m1; mb += kWarp) {
            const int nm = static_cast<int>(m1 - mb < kWarp ? m1 - mb : kWarp);
            int v = -1;
            i64 eb = 0, dg = 0;
            if (lane < nm) {
                v = members[mb + lane];
                const i64 lv = static_cast<i64>(v) - v0;
                eb = indptr[lv];
                dg = indptr[lv + 1] - eb;
                if (khat_next) ks += khat[v];
            }
            i64 incl = dg;
#pragma unroll
            for (int o = 1; o < kWarp; o <<= 1) {
                const i64 y = __shfl_up_sync(kFullMask, incl, o);
                if (lane >= o) incl += y;
            }
            const i64 total = __shfl_sync(kFullMask, incl, kWarp - 1);
            const i64 excl = incl - dg;
            for (i64 t0 = 0; t0 < total; t0 += kWarp) {
                const i64 t = t0 + lane;
                int pos = 0;  // largest member m < nm with excl[m] <= t
#pragma unroll
                for (int step = kWarp / 2; step > 0; step >>= 1) {
                    const int cand = pos + step;
                    const i64 ex =
                        __shfl_sync(kFullMask, excl, cand & (kWarp - 1));
                    if (cand < nm && ex <= t) pos = cand;
                }
                const i64 ebm = __shfl_sync(kFullMask, eb, pos);
                const i64 exm = __shfl_sync(kFullMask, excl, pos);
                const int vm = __shfl_sync(kFullMask, v, pos);
                int cu = -1;
                i64 x = 0;
                if (t < total) {
                    const i64 j = ebm + (t - exm);
                    const int u = __ldcs(&indices[j]);
                    if (u != vm) {
                        x = w.cs(j);
                        if (x > 0) {
                            cu = cmap[u];
                            if (agg_drop_entry(cu, c)) cu = -1;
                        }
                    }
                }
                if (cu < 0) x = 0;
                const unsigned m = __match_any_sync(kFullMask, cu);
                wsum[wib][lane] = x;
                __syncwarp();
                if (cu >= 0 && lane == __ffs(m) - 1) {
                    i64 sum = 0;
                    for (unsigned mm = m; mm; mm &= mm - 1)
                        sum += wsum[wib][__ffs(mm) - 1];
                    warp_table_add(tkey[wib], tval[wib], tmask, cu, sum);
                }
                __syncwarp();
            }
        }
        if (khat_next) ks = warp_sum(ks);
        int out = 0;
        for (int s0 = 0; s0 < tsize; s0 += kWarp) {
            const int s = s0 + lane;
            const int kk = tkey[wib][s];
            const bool f = kk != -1;
            const unsigned bm = __ballot_sync(kFullMask, f);
            if (f) {
                if (out_idx) {
                    const i64 o = ob + out + __popc(bm & ((1u << lane) - 1u));
                    out_idx[o] = kk;
                    out_w[o] = agg_weight<OW>(tval[wib][s]);
                }
                tkey[wib][s] = -1;  // the next coarse vertex starts empty
            }
            out += __popc(bm);
        }
        if (lane == 0) {
            if (cdeg) cdeg[c] = out;
            if (khat_next) khat_next[c] = ks;
        }
        __syncwarp();
    }
}

// Inserts into the block table (values zeroed, inserters add). With a capacity
// (multi-pass) a new key is claimed only while fewer than `cap` are, else *ovf
// is set and the pass discarded; at most one claim per thread passes the check
// (< cap + kBlock keys), so *ovf means > cap keys and npass doubling ends.
__device__ __forceinline__ void agg_block_insert(int* tk, u64* tv,
                                                 unsigned tmask, int key,
                                                 i64 val, int* cnt, int* ovf,
                                                 int cap) {
    const bool capped = cap < INT_MAX;
    unsigned h = fmix32(static_cast<u32>(key)) & tmask;
    while (true) {
        const int cur = shared_load_relaxed(&tk[h]);
        if (cur == key) break;
        if (cur == -1) {
            if (capped && shared_load_relaxed(cnt) >= cap) {
                atomicOr_block(ovf, 1);
                return;
            }
            const int old = atomicCAS_block(&tk[h], -1, key);
            if (old == -1) {
                if (capped) atomicAdd_block(cnt, 1);
                break;
            }
            if (old == key) break;
        }
        h = (h + 1) & tmask;
    }
    atomicAdd_block(&tv[h], static_cast<u64>(val));
}

using AggScan = cub::BlockScan<i64, kBlock>;

// Calls fn(j, cu, x) for the entries of coarse vertex c's window (members
// m0..m1 in batches of kBlock, edges in chunks of kBlock, the owner by binary
// search): every thread for every slot of a chunk, cu = -1 (x = 0) for a slot
// past the window or an entry the coarse row leaves out.
template <WKind K, typename Fn>
__device__ __forceinline__ void agg_window(
    const i64* __restrict__ indptr, const int* __restrict__ indices, EdgeW<K> w,
    const int* __restrict__ cmap, i64 v0, const int* __restrict__ members,
    i64 m0, i64 m1, int c, i64* s_excl, i64* s_eb, int* s_v,
    AggScan::TempStorage& scan, Fn&& fn, int* ovf = nullptr) {
    const int tid = threadIdx.x;
    for (i64 mb = m0; mb < m1; mb += kBlock) {
        if (ovf && shared_load_relaxed(ovf))
            return;  // block-uniform (checked after __syncthreads)
        const int nm = static_cast<int>(m1 - mb < kBlock ? m1 - mb : kBlock);
        int v = -1;
        i64 eb = 0, dg = 0;
        if (tid < nm) {
            v = members[mb + tid];
            const i64 lv = static_cast<i64>(v) - v0;
            eb = indptr[lv];
            dg = indptr[lv + 1] - eb;
        }
        i64 excl, total;
        AggScan(scan).ExclusiveSum(dg, excl, total);
        s_excl[tid] = excl;
        s_eb[tid] = eb;
        s_v[tid] = v;
        __syncthreads();
        for (i64 t0 = 0; t0 < total; t0 += kBlock) {
            if (ovf && __any_sync(kFullMask, shared_load_relaxed(ovf) != 0))
                break;
            const i64 t = t0 + tid;
            int cu = -1;
            i64 x = 0, j = 0;
            if (t < total) {
                int lo = 0, hi = nm - 1;  // largest m: excl <= t
                while (lo < hi) {
                    const int mid = (lo + hi + 1) >> 1;
                    if (s_excl[mid] <= t)
                        lo = mid;
                    else
                        hi = mid - 1;
                }
                j = s_eb[lo] + (t - s_excl[lo]);
                const int u = __ldcs(&indices[j]);
                if (u != s_v[lo]) {
                    x = w.cs(j);
                    if (x > 0) {
                        cu = cmap[u];
                        if (agg_drop_entry(cu, c)) cu = -1;
                    }
                }
            }
            if (cu < 0) x = 0;
            fn(j, cu, x);
        }
        __syncthreads();  // s_excl / s_eb / s_v are rewritten
        if (ovf && shared_load_relaxed(ovf)) return;
    }
}

// Buckets c's window by its kept entries' passes among nb (numerics.cuh: hub
// rows): their int64 entry positions, after the offsets [nb + 1] (`off`), in
// the level's scratch; `cnt` (>= nb ints of the empty table) counts, and is
// emptied again. Every thread calls it; null without room.
template <WKind K>
__device__ const i64* agg_hub_buckets(
    const i64* __restrict__ indptr, const int* __restrict__ indices, EdgeW<K> w,
    const int* __restrict__ cmap, i64 v0, const int* __restrict__ members,
    i64 m0, i64 m1, int c, i64 win, u64 nb, const HubScratch& hs, int* cnt,
    i64* s_at, i64* s_excl, i64* s_eb, int* s_v, AggScan::TempStorage& scan,
    const int*& off) {
    if (threadIdx.x == 0)
        *s_at = hub_reserve(hs, 2 * win + static_cast<i64>(nb) + 2);
    for (u64 k = threadIdx.x; k < nb; k += blockDim.x) cnt[k] = 0;
    __syncthreads();
    const i64 at = *s_at;
    if (at < 0) return nullptr;  // block-uniform
    int* o = hs.base + at;
    i64* pos = reinterpret_cast<i64*>(
        hs.base + ((at + static_cast<i64>(nb) + 2) & ~i64{1}));
    agg_window(indptr, indices, w, cmap, v0, members, m0, m1, c, s_excl, s_eb,
               s_v, scan, [&](i64, int cu, i64) {
                   if (cu >= 0) atomicAdd(&cnt[table_pass(cu, nb)], 1);
               });
    i64 carry = 0;  // exclusive scan of the counts, kBlock at a time
    for (u64 k0 = 0; k0 < nb; k0 += blockDim.x) {
        const u64 k = k0 + threadIdx.x;
        i64 x = k < nb ? cnt[k] : 0, total = 0;
        AggScan(scan).ExclusiveSum(x, x, total);
        if (k < nb) o[k] = cnt[k] = static_cast<int>(carry + x);  // cursors
        carry += total;
        __syncthreads();  // scan is reused
    }
    if (threadIdx.x == 0) o[nb] = static_cast<int>(carry);
    agg_window(indptr, indices, w, cmap, v0, members, m0, m1, c, s_excl, s_eb,
               s_v, scan, [&](i64 j, int cu, i64) {
                   if (cu >= 0) pos[atomicAdd(&cnt[table_pass(cu, nb)], 1)] = j;
               });
    for (u64 k = threadIdx.x; k < nb; k += blockDim.x) cnt[k] = -1;
    __syncthreads();
    off = o;
    return pos;
}

// Block per coarse vertex. Windows <= gc.block run one pass, larger ones
// hash-range passes (table_pass(key, npass) == p), jumping directly to
// ceil(win / safe_cap) on pass-1 overflow; giant overflowing windows
// (> kAggGiantWin) defer to multi-CTA radix-sort + reduce-by-key.
template <WKind K, typename OW = float>
__global__ void __launch_bounds__(kBlock, 4) agg_gather_block_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices, EdgeW<K> w,
    const i64* __restrict__ khat, const int* __restrict__ cmap, i64 v0,
    const int* __restrict__ mstart, const int* __restrict__ members,
    const i64* __restrict__ woff, const int* __restrict__ clist, i64 n_list,
    int* __restrict__ giant_list, GatherClasses gc,
    const i64* __restrict__ out_off, int* __restrict__ out_idx,
    OW* __restrict__ out_w, i64* __restrict__ cdeg, i64* __restrict__ khat_next,
    Control* ctl, int slots, i64 win_lo, i64 win_hi, HubScratch hs) {
    // `slots` entries; this launch takes the windows in [win_lo, win_hi]
    extern __shared__ __align__(16) unsigned char agg_smem[];
    u64* tv = reinterpret_cast<u64*>(agg_smem);
    int* tk = reinterpret_cast<int*>(agg_smem + slots * sizeof(u64));
    using Reduce = cub::BlockReduce<i64, kBlock>;
    __shared__ union {
        typename AggScan::TempStorage scan;
        typename Reduce::TempStorage reduce;
    } tmp;
    __shared__ i64 s_excl[kBlock];
    __shared__ i64 s_eb[kBlock];
    __shared__ int s_v[kBlock];
    __shared__ i64 wsum[kWarpsPerBlock][kWarp];
    __shared__ i64 s_hub;
    __shared__ int s_cnt, s_ovf, s_out;
    const int tid = threadIdx.x, wib = tid / kWarp, lane = tid & (kWarp - 1);
    const i64 count = ctl->gather_list_count[kGatherBlock];
    for (i64 i = blockIdx.x; i < count; i += gridDim.x) {
        const int c = clist[n_list - 1 - i];
        const i64 win = woff[c + 1] - woff[c];
        if (win < win_lo || win > win_hi) continue;  // block-uniform
        const i64 m0 = mstart[c], m1 = mstart[c + 1];
        i64 ks = 0;
        if (khat_next) {
            for (i64 m = m0 + tid; m < m1; m += kBlock) ks += khat[members[m]];
            ks = Reduce(tmp.reduce).Sum(ks);
            __syncthreads();
        }
        const bool single = win <= gc.block;
        const int tsize = single ? agg_pow2(win + 1) : slots;
        const unsigned tmask = static_cast<unsigned>(tsize - 1);
        const int cap = single ? INT_MAX : gc.pass_capacity;
        const int safe_cap =
            single ? INT_MAX : (cap * 3 / 4 > 1 ? cap * 3 / 4 : 1);
        const i64 ob = out_off ? out_off[c] : 0;
        unsigned npass = 1;
        unsigned p = 0;
        u64 nb = 0;                // buckets of a bucketed hub window,
        const int* off = nullptr;  // their offsets into
        const i64* pos = nullptr;  // its entry positions
        // the warp's slots into the table (match_any pre-aggregates keys)
        auto insert = [&](int cu, i64 x) {
            const unsigned m = __match_any_sync(kFullMask, cu);
            wsum[wib][lane] = x;
            __syncwarp();
            if (cu >= 0 && lane == __ffs(m) - 1) {
                i64 sum = 0;
                for (unsigned mm = m; mm; mm &= mm - 1)
                    sum += wsum[wib][__ffs(mm) - 1];
                agg_block_insert(tk, tv, tmask, cu, sum, &s_cnt, &s_ovf, cap);
            }
            __syncwarp();
        };
        if (tid == 0) s_out = 0;
        __syncthreads();
        while (p < npass) {
            for (int s = tid; s < tsize; s += kBlock) {
                tk[s] = -1;
                tv[s] = 0;
            }
            if (tid == 0) {
                s_cnt = 0;
                s_ovf = 0;
            }
            __syncthreads();
            if (nb) {  // the pass's bucket
                const u64 bk = p / (npass / nb);
                const i64 lo = off[bk], hi = off[bk + 1];
                for (i64 t0 = lo; t0 < hi; t0 += kBlock) {
                    if (__any_sync(kFullMask, shared_load_relaxed(&s_ovf) != 0))
                        break;
                    const i64 t = t0 + tid;
                    int cu = -1;
                    i64 x = 0;
                    if (t < hi) {
                        const i64 j = pos[t];
                        cu = cmap[__ldcs(&indices[j])];
                        x = w.cs(j);
                        if (npass > nb && table_pass(cu, npass) != p) {
                            cu = -1;
                            x = 0;
                        }
                    }
                    insert(cu, x);
                }
                __syncthreads();
            } else {
                agg_window(
                    indptr, indices, w, cmap, v0, members, m0, m1, c, s_excl,
                    s_eb, s_v, tmp.scan,
                    [&](i64, int cu, i64 x) {
                        if (npass > 1 && cu >= 0 &&
                            table_pass(cu, npass) != p) {
                            cu = -1;
                            x = 0;
                        }
                        insert(cu, x);
                    },
                    single ? nullptr : &s_ovf);
            }
            if (s_ovf) {  // block-uniform (read after the barrier)
                if (npass == 1) {
                    if (giant_list && win > kAggGiantWin) {
                        if (tid == 0) {
                            const int ig =
                                atomicAdd(&ctl->gather_giant_count, 1);
                            giant_list[ig] = c;
                            atomicAdd(
                                reinterpret_cast<u64*>(&ctl->gather_giant_win),
                                static_cast<u64>(win));
                            s_out = 0;
                        }
                        __syncthreads();
                        break;
                    }
                    if (hs.base && win > kHubMinRow && win < INT_MAX) {
                        __syncthreads();
                        nb = static_cast<u64>(hub_buckets(win, safe_cap));
                        pos = agg_hub_buckets(indptr, indices, w, cmap, v0,
                                              members, m0, m1, c, win, nb, hs,
                                              tk, &s_hub, s_excl, s_eb, s_v,
                                              tmp.scan, off);
                        if (pos) {  // block-uniform
                            npass = static_cast<unsigned>(nb);
                            p = 0;
                            continue;
                        }
                        nb = 0;
                    }
                    const unsigned jump =
                        static_cast<unsigned>(hub_buckets(win, safe_cap));
                    npass = jump > 2u ? jump : 2u;
                    p = 0;
                    __syncthreads();
                    continue;
                }
                if (npass >= (1u << 31)) {  // cannot happen for cap >= 2
                    if (tid == 0) atomicOr(&ctl->flags, kFlagGatherInvariant);
                    break;
                }
                // Passes 0..p-1 are already written; split [p, npass) cleanly.
                npass *= 2;
                p *= 2;
                __syncthreads();
                continue;
            }
            for (int s0 = 0; s0 < tsize; s0 += kBlock) {
                const int s = s0 + tid;
                const bool f = s < tsize && tk[s] != -1;
                const unsigned bm = __ballot_sync(kFullMask, f);
                int base = 0;
                if (lane == 0 && bm) base = atomicAdd(&s_out, __popc(bm));
                base = __shfl_sync(kFullMask, base, 0);
                if (f && out_idx) {
                    const i64 o = ob + base + __popc(bm & ((1u << lane) - 1u));
                    out_idx[o] = tk[s];
                    out_w[o] = agg_weight<OW>(static_cast<i64>(tv[s]));
                }
            }
            __syncthreads();
            ++p;
        }
        if (tid == 0) {
            if (cdeg) cdeg[c] = s_out;
            if (khat_next) khat_next[c] = ks;
        }
        __syncthreads();
    }
}

__global__ void agg_stats_kernel(const i64* __restrict__ cdeg,
                                 const i64* __restrict__ indptr_next,
                                 ClassThresholds th, Control* ctl) {
    // + hub ints + coarse_heavy_rows
    __shared__ i64 s_cls[kWarpsPerBlock][kNumClasses + 2];
    const i64 nn = ctl->n_next;
    i64 cls[kNumClasses + 2] = {};
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 c = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         c < nn; c += stride) {
        const i64 d = cdeg[c];
        cls[degree_class(d, th)] += 1;
        cls[kNumClasses] += hub_ints(d);
        if (d > kHeavyRowDeg) cls[kNumClasses + 1] += 1;
    }
    const int wib = threadIdx.x / kWarp, lane = threadIdx.x & (kWarp - 1);
#pragma unroll
    for (int k = 0; k <= kNumClasses + 1; ++k) cls[k] = warp_sum(cls[k]);
    if (lane == 0)
        for (int k = 0; k <= kNumClasses + 1; ++k) s_cls[wib][k] = cls[k];
    __syncthreads();
    if (threadIdx.x == kNumClasses) {
        i64 t = 0;
        for (int q = 0; q < kWarpsPerBlock; ++q) t += s_cls[q][kNumClasses];
        if (t)
            atomicAdd(reinterpret_cast<u64*>(&ctl->coarse_hub_ints),
                      static_cast<u64>(t));
    }
    if (threadIdx.x == kNumClasses + 1) {
        i64 t = 0;
        for (int q = 0; q < kWarpsPerBlock; ++q) t += s_cls[q][kNumClasses + 1];
        if (t)
            atomicAdd(reinterpret_cast<u64*>(&ctl->coarse_heavy_rows),
                      static_cast<u64>(t));
    }
    if (threadIdx.x < kNumClasses) {
        i64 t = 0;
        for (int q = 0; q < kWarpsPerBlock; ++q) t += s_cls[q][threadIdx.x];
        if (t)
            atomicAdd(
                reinterpret_cast<u64*>(&ctl->coarse_class_count[threadIdx.x]),
                static_cast<u64>(t));
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) ctl->nnz_next = indptr_next[nn];
}

__global__ void agg_reset_stats_kernel(Control* ctl) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ctl->nnz_next = 0;
        for (int k = 0; k < kNumClasses; ++k) ctl->coarse_class_count[k] = 0;
        ctl->coarse_hub_ints = 0;
        ctl->coarse_heavy_rows = 0;
    }
}

// Holey rows (window offsets, arena top) -> compacted rows (arena bottom).
template <typename OW = float>
__global__ void agg_compact_kernel(const i64* __restrict__ woff,
                                   const i64* __restrict__ cdeg,
                                   const i64* __restrict__ indptr_next, i64 nn,
                                   bool split_heavy,
                                   const int* __restrict__ h_idx,
                                   const OW* __restrict__ h_w,
                                   int* __restrict__ idx, OW* __restrict__ wt) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 c = warp0; c < nn; c += nwarps) {
        const i64 nq = cdeg[c];
        if (split_heavy && nq > kHeavyRowDeg) continue;
        const i64 sq = woff[c];
        const i64 dq = indptr_next[c];
        for (i64 t = lane; t < nq; t += kWarp) {
            idx[dq + t] = h_idx[sq + t];
            wt[dq + t] = h_w[sq + t];
        }
    }
}

template <typename OW = float>
__global__ void agg_compact_heavy_kernel(
    const i64* __restrict__ woff, const i64* __restrict__ indptr_next, i64 nn,
    i64 nnz_next, const int* __restrict__ h_idx, const OW* __restrict__ h_w,
    int* __restrict__ idx, OW* __restrict__ wt) {
    __shared__ i64 s_rows[3];
    const int tid = threadIdx.x;
    const i64 ntiles = (nnz_next + kHeavyTile - 1) / kHeavyTile;
    for (i64 tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const i64 e0 = tile * kHeavyTile;
        const i64 e1 = e0 + kHeavyTile < nnz_next ? e0 + kHeavyTile : nnz_next;
        for_each_heavy_row_in_tile(
            indptr_next, nn, e0, e1, s_rows,
            [&](i64 c, i64 rb, i64 /*re*/, i64 sb, i64 se) {
                const i64 sq = woff[c];
                for (i64 j = sb + tid; j < se; j += blockDim.x) {
                    const i64 t = j - rb;
                    idx[j] = h_idx[sq + t];
                    wt[j] = h_w[sq + t];
                }
            });
    }
}

// Replicated-state khat_next + P_next over all fine vertices [0, n) (zero
// comm).
__global__ void agg_khat_p_kernel(const i64* __restrict__ khat,
                                  const int* __restrict__ cmap,
                                  const int* __restrict__ P, i64 n,
                                  i64* __restrict__ khat_next,
                                  int* __restrict__ P_next) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        const int c = cmap[v];
        atomicAdd(reinterpret_cast<u64*>(&khat_next[c]),
                  static_cast<u64>(khat[v]));
        if (P && P_next) global_store_relaxed(&P_next[c], P[v]);
    }
}

__global__ void agg_reset_replay_kernel(Control* ctl) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ctl->hub_next = 0;
        ctl->gather_giant_count = 0;
        ctl->gather_giant_win = 0;
    }
}

// A6: P_{l+1}[c] = P_l[rep(c)] (one writer per coarse vertex c); indptr_{l+1}
// and k_hat_{l+1} into exact-size arena slots.
__global__ void agg_finish_kernel(
    i64 nn, const int* __restrict__ mstart, const int* __restrict__ members,
    const int* __restrict__ P, int* __restrict__ P_next,
    const i64* __restrict__ indptr_scr, const i64* __restrict__ khat_scr,
    i64* __restrict__ indptr_dst, i64* __restrict__ khat_dst) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 c = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         c <= nn; c += stride) {
        indptr_dst[c] = indptr_scr[c];
        if (c < nn) {
            khat_dst[c] = khat_scr[c];
            if (P && mstart[c] < mstart[c + 1])
                P_next[c] = P[members[mstart[c]]];
        }
    }
}

__global__ void agg_set_n_next_kernel(Control* ctl, i64 n_next) {
    ctl->n_next = n_next;
}

inline std::size_t agg_bottom_end(std::size_t bottom,
                                  std::initializer_list<std::size_t> sizes) {
    std::size_t b = bottom;
    for (std::size_t x : sizes) b = align_up(b) + x;
    return b;
}

template <typename OW = float>
struct AggregatePlan {
    int* h_idx = nullptr;  // holey rows at the arena top (nnz_l entries)
    OW* h_w = nullptr;
    bool low_memory = false;
    int n_giant = 0;
    i64 n_next_giant = 0;
    // Two-pass replay: writes dense rows directly into (idx, wt) at `out_off`.
    std::function<void(const i64*, int*, OW*, cudaStream_t)> replay;
    std::function<void(const i64*, int*, OW*, cudaStream_t)> replay_giants;

    void write(const i64* woff, const i64* cdeg, const i64* out_off, i64 n_next,
               i64 nnz_next, int* idx, OW* wt, LevelArena& arena,
               cudaStream_t s, bool has_heavy = false) const {
        if (low_memory) {
            if (n_next > 0 && nnz_next > 0) {
                if (replay) replay(out_off, idx, wt, s);
                if (n_giant > 0 && replay_giants)
                    replay_giants(out_off, idx, wt, s);
            }
            return;
        }
        if (n_next > 0) {
            const bool split_heavy = has_heavy && nnz_next > kHeavyRowDeg;
            agg_compact_kernel<OW><<<grid_rows(n_next), kBlock, 0, s>>>(
                woff, cdeg, out_off, n_next, split_heavy, h_idx, h_w, idx, wt);
            CUDA_CHECK_LAST_ERROR(agg_compact_kernel);
            if (split_heavy) {
                const i64 ntiles = (nnz_next + kHeavyTile - 1) / kHeavyTile;
                agg_compact_heavy_kernel<OW>
                    <<<grid_occ(agg_compact_heavy_kernel<OW>, ntiles, 1),
                       kBlock, 0, s>>>(woff, out_off, n_next, nnz_next, h_idx,
                                       h_w, idx, wt);
                CUDA_CHECK_LAST_ERROR(agg_compact_heavy_kernel);
            }
        }
        arena.release_top();
    }
};

struct CoarseLevel {
    i64* indptr = nullptr;   // [n + 1]
    i64* khat = nullptr;     // [n]
    int* indices = nullptr;  // [nnz]
    float* weights = nullptr;
    HubScratch hub;  // of its hub rows (numerics.cuh)
    i64 n = 0;
    i64 nnz = 0;
};

// Opt in to 48 KB dynamic shared memory once per device.
template <WKind K, typename OW = float>
inline void agg_block_smem_optin() {
    constexpr int kCachedDevices = 64;
    static thread_local bool done[kCachedDevices] = {};
    const int dev = device_info().device;
    if (dev >= 0 && dev < kCachedDevices && done[dev]) return;
    cuda_check(cudaFuncSetAttribute(agg_gather_block_kernel<K, OW>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(kAggBlockSmem)),
               "leiden: gather block shared memory");
    if (dev >= 0 && dev < kCachedDevices) done[dev] = true;
}

// The gather classes over device-resident counts; the block class runs on 1024
// slots (four blocks per SM) below kAggSmallWindow, else 4096. Rows disjoint.
constexpr int kAggSmallSlots = 1024;
constexpr i64 kAggSmallWindow = kAggSmallSlots - 1;  // nextpow2(win + 1) fits

template <WKind K, typename OW = float>
void gather_calls(KernelCall* c, bool on, const i64* indptr, const int* indices,
                  EdgeW<K> w, const i64* khat, i64 n, i64 nnz, const int* cmap,
                  const AggregateBufs& ab, const GatherClasses& gc,
                  const i64* out_off, int* out_idx, OW* out_w, Control* ctl,
                  const HubScratch& hs, i64 v0 = 0,
                  const int* members = nullptr, i64* cdeg_out = nullptr,
                  i64* khat_out = nullptr) {
    const int* mem = members ? members : ab.members;
    i64* cdeg = cdeg_out ? cdeg_out : ab.cdeg;
    // ab.member_count is free after agg_scatter_kernel and never overlaps
    // ab.clist_wide (which kGatherWide reads in both pass 1 and pass 2).
    int* giant_list = ab.member_count;
    c[0].set(on, agg_gather_warp_kernel<K, kAggWarpSlots, kWarpsPerBlock, OW>,
             dim3(grid_occ(
                 agg_gather_warp_kernel<K, kAggWarpSlots, kWarpsPerBlock, OW>,
                 n, kWarpsPerBlock)),
             dim3(kBlock), 0, indptr, indices, w, khat, cmap, v0,
             ab.member_start, mem, ab.window_offset, ab.clist,
             static_cast<int>(kGatherWarp), out_off, out_idx, out_w, cdeg,
             khat_out, ctl);
    // windows > gc.warp are known on the device only; gate on nnz upper bound
    c[1].set(on && gc.wide > gc.warp && nnz > gc.warp,
             agg_gather_warp_kernel<K, kAggWideSlots, kAggWideWarps, OW>,
             dim3(grid_occ(
                 agg_gather_warp_kernel<K, kAggWideSlots, kAggWideWarps, OW>, n,
                 kAggWideWarps, kAggWideWarps * kWarp)),
             dim3(kAggWideWarps * kWarp), 0, indptr, indices, w, khat, cmap, v0,
             ab.member_start, mem, ab.window_offset, ab.clist_wide,
             static_cast<int>(kGatherWide), out_off, out_idx, out_w, cdeg,
             khat_out, ctl);
    const i64 small_hi =
        std::min<i64>(kAggSmallWindow, static_cast<i64>(gc.block));
    const bool need_small = on && nnz > gc.wide;
    const bool need_big = on && nnz > small_hi;
    agg_block_smem_optin<K, OW>();
    const std::size_t small_smem = kAggSmallSlots * (sizeof(u64) + sizeof(int));
    const i64 gs = need_small ? grid_occ(agg_gather_block_kernel<K, OW>, n, 1,
                                         kBlock, small_smem)
                              : 1;
    const i64 gb = need_big ? grid_occ(agg_gather_block_kernel<K, OW>, n, 1,
                                       kBlock, kAggBlockSmem)
                            : 1;
    c[2].set(need_small, agg_gather_block_kernel<K, OW>,
             dim3(static_cast<unsigned>(gs)), dim3(kBlock),
             static_cast<unsigned>(small_smem), indptr, indices, w, khat, cmap,
             v0, ab.member_start, mem, ab.window_offset, ab.clist, n,
             static_cast<int*>(nullptr), gc, out_off, out_idx, out_w, cdeg,
             khat_out, ctl, kAggSmallSlots, i64{0}, small_hi, HubScratch{});
    c[3].set(need_big, agg_gather_block_kernel<K, OW>,
             dim3(static_cast<unsigned>(gb)), dim3(kBlock),
             static_cast<unsigned>(kAggBlockSmem), indptr, indices, w, khat,
             cmap, v0, ab.member_start, mem, ab.window_offset, ab.clist, n,
             giant_list, gc, out_off, out_idx, out_w, cdeg, khat_out, ctl,
             kAggBlockSlots, small_hi + 1, i64{LLONG_MAX}, hs);
}

// Multi-CTA radix-sort + reduce-by-key fallback for giant coarse windows
// (win > kAggGiantWin that overflowed pass 1). Runs across all SMs, preserving
// exact int64 sums and single __ll2float_rn rounding.
struct AggI64Sum {
    __host__ __device__ i64 operator()(i64 a, i64 b) const {
        return a + b;
    }
};

__global__ void agg_giant_meta_kernel(const int* __restrict__ giant_list,
                                      int n_giant,
                                      const int* __restrict__ mstart,
                                      const i64* __restrict__ woff,
                                      i64* __restrict__ meta_out) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_giant; i += stride) {
        const int c = giant_list[i];
        const i64 m0 = mstart[c], m1 = mstart[c + 1];
        const i64 w0 = woff[c], w1 = woff[c + 1];
        meta_out[4 * i + 0] = c;
        meta_out[4 * i + 1] = m0;
        meta_out[4 * i + 2] = m1 - m0;
        meta_out[4 * i + 3] = w1 - w0;
    }
}

__global__ void agg_giant_members_kernel(
    const i64* __restrict__ indptr, i64 v0, const int* __restrict__ members,
    const i64* __restrict__ g_m0, const i64* __restrict__ g_moff, int G, i64 M,
    int* __restrict__ m_v, int* __restrict__ m_g, i64* __restrict__ m_deg) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 k = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; k < M;
         k += stride) {
        const int g = static_cast<int>(csr_find_row(g_moff, G, k));
        const int v = members[g_m0[g] + (k - g_moff[g])];
        const i64 lv = static_cast<i64>(v) - v0;
        m_v[k] = v;
        m_g[k] = g;
        m_deg[k] = indptr[lv + 1] - indptr[lv];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) m_deg[M] = 0;
}

__global__ void agg_giant_extract_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    RuntimeEdgeW w, const int* __restrict__ cmap, i64 v0,
    const int* __restrict__ g_c, const int* __restrict__ m_v,
    const int* __restrict__ m_g, const i64* __restrict__ m_eoff, i64 M,
    i64 e_lo, i64 e_hi, int cu_lo, int cu_hi, int cu_bits,
    u64* __restrict__ keys_out, i64* __restrict__ vals_out,
    int* __restrict__ kept_count) {
    __shared__ i64 s_k0, s_k1;
    const int tid = threadIdx.x;
    const i64 slice_len = e_hi - e_lo;
    const i64 ntiles = (slice_len + kBlock - 1) / kBlock;
    for (i64 tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const i64 t0 = e_lo + tile * kBlock;
        const i64 t1 = t0 + kBlock < e_hi ? t0 + kBlock : e_hi;
        if (tid == 0) {
            s_k0 = csr_find_row(m_eoff, M, t0);
            s_k1 = csr_find_row(m_eoff, M, t1 - 1);
        }
        __syncthreads();
        const i64 k0 = s_k0, k1 = s_k1;
        const i64 t = t0 + tid;
        bool keep = false;
        u64 key = 0;
        i64 val = 0;
        if (t < t1) {
            i64 km = k0;
            if (k0 < k1) {
                i64 lo = k0, hi = k1 + 1;
                while (lo + 1 < hi) {
                    const i64 mid = lo + ((hi - lo) >> 1);
                    if (m_eoff[mid] <= t)
                        lo = mid;
                    else
                        hi = mid;
                }
                km = lo;
            }
            const int v = m_v[km];
            const int g = m_g[km];
            const int c = g_c[g];
            const i64 j = indptr[static_cast<i64>(v) - v0] + (t - m_eoff[km]);
            const int u = __ldcs(&indices[j]);
            if (u != v) {
                const i64 x = w.cs(j);
                if (x > 0) {
                    const int cu = cmap[u];
                    if (!agg_drop_entry(cu, c) && cu >= cu_lo && cu < cu_hi) {
                        keep = true;
                        key = (static_cast<u64>(g) << cu_bits) |
                              static_cast<u64>(cu);
                        val = x;
                    }
                }
            }
        }
        const int pos = warp_append(keep, kept_count);
        if (pos >= 0) {
            keys_out[pos] = key;
            vals_out[pos] = val;
        }
        __syncthreads();
    }
}

__global__ void agg_giant_runs_kernel(const u64* __restrict__ uniq_keys,
                                      int n_unique, int cu_bits,
                                      int* __restrict__ g_start,
                                      int* __restrict__ g_end) {
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         i < n_unique; i += stride) {
        const int g = static_cast<int>(uniq_keys[i] >> cu_bits);
        if (i == 0 || static_cast<int>(uniq_keys[i - 1] >> cu_bits) != g)
            g_start[g] = i;
        if (i + 1 == n_unique ||
            static_cast<int>(uniq_keys[i + 1] >> cu_bits) != g)
            g_end[g] = i + 1;
    }
}

template <typename OW = float>
__global__ void agg_giant_write_kernel(
    const u64* __restrict__ uniq_keys, const i64* __restrict__ uniq_vals,
    int n_unique, int cu_bits, u64 cu_mask, const int* __restrict__ g_c,
    const int* __restrict__ g_start, const int* __restrict__ g_end, int G,
    i64 out_off_add, bool write_cdeg, const i64* __restrict__ out_off,
    int* __restrict__ out_idx, OW* __restrict__ out_w, i64* __restrict__ cdeg) {
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    if (out_idx) {
        for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
             i < n_unique; i += stride) {
            const u64 key = uniq_keys[i];
            const int g = static_cast<int>(key >> cu_bits);
            const int cu = static_cast<int>(key & cu_mask);
            const int c = g_c[g];
            const i64 o = out_off[c] + out_off_add + (i - g_start[g]);
            out_idx[o] = cu;
            out_w[o] = agg_weight<OW>(uniq_vals[i]);
        }
    }
    if (write_cdeg && cdeg) {
        for (int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
             g < G; g += stride) {
            cdeg[g_c[g]] = g_end[g] - g_start[g];
        }
    }
}

// GiantTempBlock is defined in arena.cuh.

// Unified bounded-VRAM sort+reduce pipeline for all deferred giant coarse
// vertices: batches normal giants up to (kAggGiantChunkWin, kAggGiantChunkMem)
// and streams any oversized single giant via disjoint key-range partitioning
// (width <= cap/2) and edge slicing, merging duplicate keys in exact int64
// before a single agg_weight<OW> conversion.
template <typename OW = float>
void aggregate_giants_pass(const i64* indptr, const int* indices,
                           RuntimeEdgeW w, i64 v0, const int* cmap, int n_giant,
                           i64 n_next, const AggregateBufs& ab,
                           const int* members, const i64* out_off, int* out_idx,
                           OW* out_w, i64* cdeg_out, const ArenaGrower* grow,
                           cudaStream_t s) {
    if (n_giant <= 0) return;
    const int* mem = members ? members : ab.members;
    const int* giant_list = ab.member_count;
    std::vector<i64> h_meta(static_cast<std::size_t>(n_giant) * 4);
    {
        GiantTempBlock meta_blk(grow, h_meta.size() * sizeof(i64), s);
        i64* d_meta = reinterpret_cast<i64*>(meta_blk.p);
        agg_giant_meta_kernel<<<grid_items(n_giant), kBlock, 0, s>>>(
            giant_list, n_giant, ab.member_start, ab.window_offset, d_meta);
        CUDA_CHECK_LAST_ERROR(agg_giant_meta_kernel);
        cuda_check(
            cudaMemcpyAsync(h_meta.data(), d_meta, h_meta.size() * sizeof(i64),
                            cudaMemcpyDeviceToHost, s),
            "leiden: giant meta copy");
        cuda_check(cudaStreamSynchronize(s), "leiden: giant meta sync");
        meta_blk.release();
    }
    int cu_bits = 1;
    while ((1ll << cu_bits) < std::max<i64>(2, n_next)) ++cu_bits;
    const u64 cu_mask = (1ull << cu_bits) - 1ull;

    int g0 = 0;
    while (g0 < n_giant) {
        const i64 nm0 = h_meta[4 * g0 + 2];
        const i64 win0 = h_meta[4 * g0 + 3];
        const bool oversized =
            (win0 > kAggGiantChunkWin || nm0 > kAggGiantChunkMem);
        int g1 = g0;
        i64 M_total = 0, W_total = 0;
        if (oversized) {
            g1 = g0 + 1;
            M_total = nm0;
            W_total = win0;
        } else {
            while (g1 < n_giant) {
                const i64 nm = h_meta[4 * g1 + 2];
                const i64 win = h_meta[4 * g1 + 3];
                if (g1 > g0 && (W_total + win > kAggGiantChunkWin ||
                                M_total + nm > kAggGiantChunkMem))
                    break;
                M_total += nm;
                W_total += win;
                ++g1;
            }
        }
        const int G = g1 - g0;
        if (W_total > 0 && M_total > 0) {
            const i64 W_buf = oversized ? kAggGiantChunkWin : W_total;
            const i64 M_buf =
                oversized ? std::min(M_total, kAggGiantChunkMem) : M_total;
            const i64 key_step =
                oversized ? (W_buf / 2) : std::max<i64>(1, n_next);

            std::vector<int> h_gc(G);
            std::vector<i64> h_gm0(G), h_gmoff(G + 1);
            i64 mo = 0;
            for (int g = 0; g < G; ++g) {
                h_gc[g] = static_cast<int>(h_meta[4 * (g0 + g) + 0]);
                h_gm0[g] = h_meta[4 * (g0 + g) + 1];
                h_gmoff[g] = mo;
                mo += h_meta[4 * (g0 + g) + 2];
            }
            h_gmoff[G] = mo;

            int g_bits = 0;
            if (G > 1)
                g_bits = 32 - __builtin_clz(static_cast<unsigned>(G - 1));
            const int end_bit = std::min(64, cu_bits + g_bits);

            const int w_items = cub_items(W_buf, "giant gather");
            const int m_items = cub_items(M_buf + 1, "giant members");
            std::size_t cub_need = 0, tb = 0;
            cuda_check(cub::DeviceScan::ExclusiveSum(
                           nullptr, tb, static_cast<i64*>(nullptr),
                           static_cast<i64*>(nullptr), m_items, s),
                       "leiden: giant scan query");
            cub_need = std::max(cub_need, tb);
            tb = 0;
            cub::DoubleBuffer<u64> dummy_k(nullptr, nullptr);
            cub::DoubleBuffer<i64> dummy_v(nullptr, nullptr);
            cuda_check(
                cub::DeviceRadixSort::SortPairs(nullptr, tb, dummy_k, dummy_v,
                                                w_items, 0, end_bit, s),
                "leiden: giant sort query");
            cub_need = std::max(cub_need, tb);
            tb = 0;
            cuda_check(
                cub::DeviceReduce::ReduceByKey(
                    nullptr, tb, static_cast<u64*>(nullptr),
                    static_cast<u64*>(nullptr), static_cast<i64*>(nullptr),
                    static_cast<i64*>(nullptr), static_cast<int*>(nullptr),
                    AggI64Sum{}, w_items, s),
                "leiden: giant reduce query");
            cub_need = std::max(cub_need, tb);

            Carver cv;
            auto carve_all = [&](Carver& c) {
                struct Ptrs {
                    int* g_c;
                    i64* g_m0;
                    i64* g_moff;
                    int* g_start;
                    int* g_end;
                    int* kept;
                    i64* m_deg;
                    i64* m_eoff;
                    int* m_v;
                    int* m_g;
                    u64* keys_a;
                    u64* keys_b;
                    i64* vals_a;
                    i64* vals_b;
                    char* tmp;
                } p{};
                p.g_c = c.take<int>(G);
                p.g_m0 = c.take<i64>(G);
                p.g_moff = c.take<i64>(G + 1);
                p.g_start = c.take<int>(G);
                p.g_end = c.take<int>(G);
                p.kept = c.take<int>(2);
                p.m_deg = c.take<i64>(M_buf + 1);
                p.m_eoff = c.take<i64>(M_buf + 1);
                p.m_v = c.take<int>(M_buf);
                p.m_g = c.take<int>(M_buf);
                p.keys_a = c.take<u64>(W_buf);
                p.keys_b = c.take<u64>(W_buf);
                p.vals_a = c.take<i64>(W_buf);
                p.vals_b = c.take<i64>(W_buf);
                p.tmp = c.bytes(cub_need);
                return p;
            };
            carve_all(cv);
            GiantTempBlock blk(grow, cv.used(), s);
            Carver c2{blk.p, 0};
            auto p = carve_all(c2);

            cuda_check(cudaMemcpyAsync(p.g_c, h_gc.data(), G * sizeof(int),
                                       cudaMemcpyHostToDevice, s),
                       "leiden: giant g_c");
            cuda_check(cudaMemsetAsync(p.g_start, 0, G * sizeof(int), s),
                       "leiden: giant g_start");
            cuda_check(cudaMemsetAsync(p.g_end, 0, G * sizeof(int), s),
                       "leiden: giant g_end");

            const i64 single_m0 = h_gm0[0];
            auto prepare_members = [&](i64 mb0, i64 mb) -> i64 {
                if (oversized) {
                    const i64 m0_batch = single_m0 + mb0;
                    const i64 moff_batch[2] = {0, mb};
                    cuda_check(cudaMemcpyAsync(p.g_m0, &m0_batch, sizeof(i64),
                                               cudaMemcpyHostToDevice, s),
                               "leiden: giant g_m0");
                    cuda_check(
                        cudaMemcpyAsync(p.g_moff, moff_batch, 2 * sizeof(i64),
                                        cudaMemcpyHostToDevice, s),
                        "leiden: giant g_moff");
                } else {
                    cuda_check(
                        cudaMemcpyAsync(p.g_m0, h_gm0.data(), G * sizeof(i64),
                                        cudaMemcpyHostToDevice, s),
                        "leiden: giant g_m0");
                    cuda_check(cudaMemcpyAsync(p.g_moff, h_gmoff.data(),
                                               (G + 1) * sizeof(i64),
                                               cudaMemcpyHostToDevice, s),
                               "leiden: giant g_moff");
                }
                agg_giant_members_kernel<<<grid_items(mb), kBlock, 0, s>>>(
                    indptr, v0, mem, p.g_m0, p.g_moff, G, mb, p.m_v, p.m_g,
                    p.m_deg);
                CUDA_CHECK_LAST_ERROR(agg_giant_members_kernel);
                tb = cub_need;
                cuda_check(cub::DeviceScan::ExclusiveSum(
                               p.tmp, tb, p.m_deg, p.m_eoff,
                               cub_items(mb + 1, "giant members"), s),
                           "leiden: giant member scan");
                if (!oversized) return W_total;
                i64 w_batch = 0;
                cuda_check(cudaMemcpyAsync(&w_batch, &p.m_eoff[mb], sizeof(i64),
                                           cudaMemcpyDeviceToHost, s),
                           "leiden: giant batch edge count");
                cuda_check(cudaStreamSynchronize(s),
                           "leiden: giant batch sync");
                return w_batch;
            };

            const bool single_member_batch = (M_total <= M_buf);
            const i64 single_batch_W =
                single_member_batch ? prepare_members(0, M_total) : 0;

            i64 out_written = 0;
            for (i64 cu_lo_64 = 0; cu_lo_64 < n_next; cu_lo_64 += key_step) {
                const int cu_lo = static_cast<int>(cu_lo_64);
                const int cu_hi =
                    static_cast<int>(std::min(n_next, cu_lo_64 + key_step));
                int n_acc = 0;
                u64* acc_k = p.keys_a;
                i64* acc_v = p.vals_a;
                u64* alt_k = p.keys_b;
                i64* alt_v = p.vals_b;

                for (i64 mb0 = 0; mb0 < M_total; mb0 += M_buf) {
                    const i64 mb = std::min(M_buf, M_total - mb0);
                    const i64 w_batch = single_member_batch
                                            ? single_batch_W
                                            : prepare_members(mb0, mb);
                    i64 e_lo = 0;
                    while (e_lo < w_batch) {
                        const i64 space = W_buf - n_acc;
                        const i64 e_hi = std::min(w_batch, e_lo + space);
                        cuda_check(
                            cudaMemsetAsync(&p.kept[0], 0, sizeof(int), s),
                            "leiden: giant kept clear");
                        const i64 ntiles = (e_hi - e_lo + kBlock - 1) / kBlock;
                        agg_giant_extract_kernel<<<
                            grid_occ(agg_giant_extract_kernel, ntiles, 1),
                            kBlock, 0, s>>>(
                            indptr, indices, w, cmap, v0, p.g_c, p.m_v, p.m_g,
                            p.m_eoff, mb, e_lo, e_hi, cu_lo, cu_hi, cu_bits,
                            acc_k + n_acc, acc_v + n_acc, &p.kept[0]);
                        CUDA_CHECK_LAST_ERROR(agg_giant_extract_kernel);
                        int k_kept = 0;
                        cuda_check(
                            cudaMemcpyAsync(&k_kept, &p.kept[0], sizeof(int),
                                            cudaMemcpyDeviceToHost, s),
                            "leiden: giant kept read");
                        cuda_check(cudaStreamSynchronize(s),
                                   "leiden: giant kept sync");
                        if (k_kept > 0) {
                            const int total = n_acc + k_kept;
                            cub::DoubleBuffer<u64> d_keys(acc_k, alt_k);
                            cub::DoubleBuffer<i64> d_vals(acc_v, alt_v);
                            tb = cub_need;
                            cuda_check(cub::DeviceRadixSort::SortPairs(
                                           p.tmp, tb, d_keys, d_vals, total, 0,
                                           end_bit, s),
                                       "leiden: giant radix sort");
                            tb = cub_need;
                            cuda_check(cub::DeviceReduce::ReduceByKey(
                                           p.tmp, tb, d_keys.Current(),
                                           d_keys.Alternate(), d_vals.Current(),
                                           d_vals.Alternate(), &p.kept[1],
                                           AggI64Sum{}, total, s),
                                       "leiden: giant reduce by key");
                            int n_unique = 0;
                            cuda_check(cudaMemcpyAsync(
                                           &n_unique, &p.kept[1], sizeof(int),
                                           cudaMemcpyDeviceToHost, s),
                                       "leiden: giant unique read");
                            cuda_check(cudaStreamSynchronize(s),
                                       "leiden: giant unique sync");
                            n_acc = n_unique;
                            acc_k = d_keys.Alternate();
                            acc_v = d_vals.Alternate();
                            alt_k = d_keys.Current();
                            alt_v = d_vals.Current();
                        }
                        e_lo = e_hi;
                    }
                }
                if (n_acc > 0) {
                    if (!oversized) {
                        agg_giant_runs_kernel<<<grid_items(n_acc), kBlock, 0,
                                                s>>>(acc_k, n_acc, cu_bits,
                                                     p.g_start, p.g_end);
                        CUDA_CHECK_LAST_ERROR(agg_giant_runs_kernel);
                    }
                    const int nmax = n_acc > G ? n_acc : G;
                    agg_giant_write_kernel<OW>
                        <<<grid_items(nmax), kBlock, 0, s>>>(
                            acc_k, acc_v, n_acc, cu_bits, cu_mask, p.g_c,
                            p.g_start, p.g_end, G,
                            oversized ? out_written : i64{0}, !oversized,
                            out_off, out_idx, out_w, cdeg_out);
                    CUDA_CHECK_LAST_ERROR(agg_giant_write_kernel);
                    out_written += n_acc;
                }
            }
            if (oversized && cdeg_out) {
                cuda_check(
                    cudaMemcpyAsync(&cdeg_out[h_gc[0]], &out_written,
                                    sizeof(i64), cudaMemcpyHostToDevice, s),
                    "leiden: giant cdeg write");
            }
            blk.release();
        }
        g0 = g1;
    }
}

template <typename OW = float>
void aggregate_finish_giants(
    const i64* indptr, const int* indices, RuntimeEdgeW w, i64 n,
    const int* cmap, AggregatePlan<OW>& plan, const AggregateOptions& opt,
    const AggregateBufs& ab, LevelArena& arena, void* cub,
    std::size_t cub_bytes, Control* d_ctl, Control& h_ctl, cudaStream_t s,
    void* pinned = nullptr, i64 v0 = 0, const int* members = nullptr) {
    const int n_giant = h_ctl.gather_giant_count;
    if (n_giant <= 0) return;
    plan.n_giant = n_giant;
    plan.n_next_giant = h_ctl.n_next;
    aggregate_giants_pass<OW>(indptr, indices, w, v0, cmap, n_giant,
                              h_ctl.n_next, ab, members, ab.window_offset,
                              plan.h_idx, plan.h_w, ab.cdeg, arena.grow, s);
    if (plan.low_memory) {
        const ArenaGrower* grow = arena.grow;
        const i64 n_next_g = h_ctl.n_next;
        plan.replay_giants = [=](const i64* out_off, int* out_idx, OW* out_w,
                                 cudaStream_t st) {
            aggregate_giants_pass<OW>(indptr, indices, w, v0, cmap, n_giant,
                                      n_next_g, ab, members, out_off, out_idx,
                                      out_w, nullptr, grow, st);
        };
    }

    // Recompute indptr_next and coarse stats after updating giant cdeg entries.
    std::vector<KernelCall> c(5);
    c[0].set(true, agg_reset_stats_kernel, dim3(1), dim3(1), 0, d_ctl);
    scan_calls(&c[1], ScanArray<i64, i64>{ab.cdeg}, ab.indptr_next, n + 1, cub,
               cub_bytes);
    c[4].set(true, agg_stats_kernel, dim3(grid_items(n)), dim3(kBlock), 0,
             ab.cdeg, ab.indptr_next, opt.move, d_ctl);
    launch_chain(c, nullptr, s);
    h_ctl = read_control(d_ctl, s, pinned);
}

// Stage 1 (A1-A4a): level l is gathered into the arena top (or counted only
// when opt.low_memory is true). One call list after `pre` (R9); the caller
// reads n_next, nnz_next and the classes at SL2.
template <WKind K, typename OW = float>
AggregatePlan<OW> aggregate_begin(
    const i64* indptr, const int* indices, EdgeW<K> w, const i64* khat, i64 n,
    i64 nnz, const int* cmap, const AggregateOptions& opt,
    const AggregateBufs& ab, LevelArena& arena, void* cub,
    std::size_t cub_bytes, Control* ctl, cudaStream_t s,
    const HubScratch& hub = {}, std::vector<KernelCall> pre = {}, i64 v0 = 0,
    i64 v1 = -1, bool skip_empty = false, int* members_override = nullptr,
    bool write_khat = true) {
    if (v1 < 0) v1 = n;
    const i64 n_local = v1 - v0;
    int* mem = members_override ? members_override : ab.members;
    i64* khat_out = write_khat ? ab.khat_next : nullptr;
    AggregatePlan<OW> plan;
    plan.low_memory = opt.low_memory;
    if (!opt.low_memory) {
        const std::size_t ne = static_cast<std::size_t>(nnz);
        arena.reserve_top(align_up(4 * ne) +
                          align_up(sizeof(OW) * ne));  // one block
        plan.h_idx = arena.push_top<int>(ne);
        plan.h_w = arena.push_top<OW>(ne);
        arena.reserve_top(0);
    }
    const HubScratch hs{hub.base, hub.cap, &ctl->hub_next};
    std::vector<KernelCall> c = std::move(pre);
    std::size_t k = c.size();
    c.resize(k + 18);
    const bool on = n > 0;
    const bool on_local = n_local > 0;
    c[k++].set(true, agg_init_kernel, dim3(grid_items(n + 1)), dim3(kBlock), 0,
               n, ab.member_count, ab.window, ab.cdeg, ctl);
    c[k++].set(on_local, agg_count_kernel,
               dim3(on_local ? grid_items(n_local) : 1u), dim3(kBlock), 0,
               indptr, cmap, v0, n_local, ab.member_count, ab.window, ctl);
    scan_calls(&c[k], ScanArray<int, int>{ab.member_count}, ab.member_start,
               n + 1, cub, cub_bytes);
    k += 3;
    scan_calls(&c[k], ScanArray<i64, i64>{ab.window}, ab.window_offset, n + 1,
               cub, cub_bytes);
    k += 3;
    c[k++].set(on, agg_scatter_kernel, dim3(on ? grid_items(n) : 1u),
               dim3(kBlock), 0, cmap, n, v0, n_local, skip_empty,
               ab.member_start, ab.member_count, mem, ab.window_offset,
               opt.gather, ab.clist, ab.clist_wide, ctl);
    gather_calls<K, OW>(&c[k], on, indptr, indices, w, khat, n, nnz, cmap, ab,
                        opt.gather, opt.low_memory ? nullptr : ab.window_offset,
                        plan.h_idx, plan.h_w, ctl, hs, v0, mem, ab.cdeg,
                        khat_out);
    k += 4;
    scan_calls(&c[k], ScanArray<i64, i64>{ab.cdeg}, ab.indptr_next, n + 1, cub,
               cub_bytes);
    k += 3;
    c[k++].set(true, agg_stats_kernel, dim3(grid_items(n)), dim3(kBlock), 0,
               ab.cdeg, ab.indptr_next, opt.move, ctl);
    c.resize(k);
    launch_chain(c, opt.stage1, s);
    if (opt.low_memory) {
        const GatherClasses gc = opt.gather;
        plan.replay = [=](const i64* out_off, int* out_idx, OW* out_w,
                          cudaStream_t st) {
            std::vector<KernelCall> rc(5);
            rc[0].set(true, agg_reset_replay_kernel, dim3(1), dim3(1), 0, ctl);
            gather_calls<K, OW>(&rc[1], on, indptr, indices, w, khat, n, nnz,
                                cmap, ab, gc, out_off, out_idx, out_w, ctl, hs,
                                v0, mem, nullptr, nullptr);
            launch_chain(rc, nullptr, st);
        };
    }
    return plan;
}

// Stage 2, after SL2: exact metadata and compacted rows (arena bottom, one
// block with the level's hub scratch and room for its cmap), then P_{l+1} if
// P is given.
inline CoarseLevel aggregate_finish(const AggregatePlan<float>& plan,
                                    i64 n_next, i64 nnz_next, i64 hub_ints,
                                    const AggregateBufs& ab, LevelArena& arena,
                                    const int* P, int* P_next, cudaStream_t s,
                                    bool has_heavy = false) {
    CoarseLevel lv;
    lv.n = n_next;
    lv.nnz = nnz_next;
    const std::size_t nn = static_cast<std::size_t>(n_next);
    const std::size_t ne = static_cast<std::size_t>(nnz_next);
    const std::size_t nh = static_cast<std::size_t>(hub_ints);
    const std::size_t end = agg_bottom_end(
        arena.bottom, {8 * (nn + 1), 8 * nn, 4 * ne, 4 * ne, 4 * nh});
    arena.reserve_bottom(end - align_up(arena.bottom) + align_up(4 * nn) +
                         kAlign);
    lv.indptr = arena.push_bottom<i64>(nn + 1);
    lv.khat = arena.push_bottom<i64>(nn);
    lv.indices = arena.push_bottom<int>(ne);
    lv.weights = arena.push_bottom<float>(ne);
    if (nh) lv.hub = HubScratch{arena.push_bottom<int>(nh), hub_ints};
    arena.reserve_bottom(0);
    plan.write(ab.window_offset, ab.cdeg, ab.indptr_next, n_next, nnz_next,
               lv.indices, lv.weights, arena, s, has_heavy);
    agg_finish_kernel<<<grid_items(n_next + 1), kBlock, 0, s>>>(
        n_next, ab.member_start, ab.members, P, P_next, ab.indptr_next,
        ab.khat_next, lv.indptr, lv.khat);
    CUDA_CHECK_LAST_ERROR(agg_finish_kernel);
    return lv;
}

}  // namespace leiden

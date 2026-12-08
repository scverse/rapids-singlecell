#pragma once

// Multi-GPU distributed Leiden driver (Phase 1 + Phase 2):
// - Local-only indptr_local[0..n_local] per GPU (n_local = v1 - v0, v0 a
//   multiple of 32), owned-range [v0, v1) row kernels, and sharded vertex
//   buffers (MoveBufs::buckets, MoveBufs::xbuf, AggregateBufs::members,
//   on-demand PersistBufs::Pa/Pb).
// - Multi-level distributed coarsening with dynamic single-GPU handoff
//   threshold E_handoff = min(16M, floor(0.25 * min_free_bytes / 24)).
// - Proactive two-pass A1, edge-balanced 32-aligned A2 coarse ranges, and
//   slab-tiled direct hash-merge A3+A4 (zero aux copy, bounded receive buffer,
//   exact int64 sums with single __ll2float_rn rounding: 100% bit-exact).

#include <cuda/atomic>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

#include "driver.cuh"

namespace leiden {

// Dynamic handoff speed ceiling (edges): above this (or above VRAM budget)
// stay distributed across all P GPUs; below it gather to root for CUDA-Graph
// single-GPU upper levels.
constexpr i64 kSpeedHandoffEdges = 16'000'000;
constexpr i64 kMinSlabBytes = 4ll << 20;      // 4 MiB
constexpr i64 kLowMemSlabBytes = 16ll << 20;  // 16 MiB (low_memory tight cap)
constexpr i64 kFastSlabBytes = 256ll << 20;   // 256 MiB (fast single-slab path)

// Cacheline-aligned host-mapped slot for zero-sync GPU->host mover count poll.
struct PollSlot {
    alignas(64) u64 value;
};

// Collectives over the P partitions; every process makes the same calls.
// Device arguments: one pointer per local partition (on its device, ordered
// after the work queued on its stream); counts and bounds: global.
class Exchange {
   public:
    struct AllToAllVSpec {
        const void* const* send_ptrs;  // [P * P], entry [p * P + q]
        void* const* recv_ptrs;        // [P]
        const i64* counts;             // [P * P], entry [p * P + q]
        int elem;
    };
    struct PairCopy {
        int src;
        int dst;
    };

    virtual ~Exchange() = default;
    virtual int parts() const = 0;
    virtual int n_local() const = 0;
    virtual int global(int i) const = 0;  // partition of local partition i
    virtual const char* backend_name() const {
        return "custom";
    }
    // Parallel host dispatch across the local partitions (persistent threads
    // bound to each partition's GPU). Default falls back to serial loop.
    virtual void parallel_for(const std::function<void(int)>& fn) {
        for (int i = 0; i < n_local(); ++i) fn(i);
    }
    // partition q's slice [bounds[q], bounds[q + 1]) of `elem`-byte elements
    // into the same slice of every partition's array
    virtual void allgather_slices(void* const* bufs, int elem,
                                  const i64* bounds) = 0;
    // Batched allgather of two slice arrays with the same bounds (1 collective
    // barrier / 1 ncclGroupStart+End).
    virtual void allgather_slices2(void* const* bufs1, int elem1,
                                   void* const* bufs2, int elem2,
                                   const i64* bounds) {
        allgather_slices(bufs1, elem1, bounds);
        allgather_slices(bufs2, elem2, bounds);
    }
    // Out-of-place allgatherv: partition q's send[q] (counts[q] elements) into
    // recv[d] at displ[q] = sum of counts[< q] on every partition d.
    virtual void allgatherv(const void* const* send, void* const* recv,
                            int elem, const i64* counts) = 0;
    // k host values per partition: in (n_local x k) -> out (P x k)
    virtual void allgather_host(const i64* in, int k, i64* out) = 0;
    // out = OR of every partition's in (`words` u32, out may be in);
    // scratch: >= words u32 per local partition (used by PeerRing / NCCL).
    // When on_aux is true and supports_aux_overlap() is true, executes on the
    // dedicated auxiliary stream concurrently with compute/mover exchange.
    virtual void allreduce_or(u32* const* in, u32* const* out,
                              u32* const* scratch, i64 words,
                              bool on_aux = false) = 0;
    // out[i] = disjoint OR / sum of every partition's in[i] (each index i is
    // non-zero on at most one partition). PeerRing uses OR; NCCL uses native
    // ncclAllReduce(ncclUint32, ncclSum).
    virtual void allreduce_disjoint_u32(u32* const* in, u32* const* out,
                                        u32* const* scratch, i64 count) {
        allreduce_or(in, out, scratch, count, false);
    }
    // out = exact int64 sum of every partition's in (`count` i64, out may be
    // in); scratch: >= count i64 per local partition when needs_sum_scratch().
    virtual void allreduce_sum_i64(const i64* const* in, i64* const* out,
                                   i64* const* scratch, i64 count) = 0;
    virtual bool needs_sum_scratch() const {
        return true;
    }
    // root's recv <- counts[q] elements of each partition's send, in order
    virtual void gatherv(int root, const void* const* send, int elem,
                         const i64* counts, void* recv) = 0;
    // Batched all-to-allv of n_specs arrays (e.g. A3 roff/ridx/rw in 1 sync).
    virtual void alltoallv_batch(const AllToAllVSpec* specs, int n_specs) {
        const int P = parts();
        for (int s = 0; s < n_specs; ++s) {
            const AllToAllVSpec& sp = specs[s];
            for (int q = 0; q < P; ++q) {
                std::vector<const void*> sv(static_cast<std::size_t>(P));
                std::vector<i64> cv(static_cast<std::size_t>(P));
                for (int p = 0; p < P; ++p) {
                    sv[static_cast<std::size_t>(p)] =
                        sp.send_ptrs[static_cast<std::size_t>(p) * P + q];
                    cv[static_cast<std::size_t>(p)] =
                        sp.counts[static_cast<std::size_t>(p) * P + q];
                }
                gatherv(q, sv.data(), sp.elem, cv.data(), sp.recv_ptrs[q]);
            }
        }
    }
    // Parallel point-to-point pairs (for tree-reduce cc_split).
    virtual void send_recv_pairs(const PairCopy* pairs, int n_pairs,
                                 const void* const* send, void* const* recv,
                                 i64 bytes) {
        for (int k = 0; k < n_pairs; ++k) {
            std::vector<i64> counts(static_cast<std::size_t>(parts()), 0);
            counts[static_cast<std::size_t>(pairs[k].src)] = bytes;
            gatherv(pairs[k].dst, send, 1, counts.data(), recv[pairs[k].dst]);
        }
    }
    // root's `bytes` into every partition's buffer
    virtual void bcast(int root, void* const* bufs, i64 bytes) = 0;
    // Concurrent aux-stream overlap hooks (used for Ap OR || mover allgatherv).
    virtual bool supports_aux_overlap() const {
        return false;
    }
    virtual void record_compute_to_aux() {
    }
    virtual void wait_aux_on_compute() {
    }
    virtual bool is_nccl() const {
        return false;
    }
    virtual void check_async_error() {
    }
};

// Zero-copy publish of a partition's sub-round mover count to host-mapped
// pinned memory: eliminates per-sub-round cudaStreamSynchronize on the host.
__global__ void part_publish_count_kernel(const int* __restrict__ count_ptr,
                                          u64* __restrict__ d_poll, u32 gen) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const u32 cnt = static_cast<u32>(*count_ptr);
        const u64 val = (static_cast<u64>(gen) << 32) | static_cast<u64>(cnt);
        cuda::atomic_ref<u64, cuda::thread_scope_system>(*d_poll).store(
            val, cuda::memory_order_release);
    }
}

// Exchange 2: the owned vertices of ap_in (OR of every partition's Ap) that
// this partition has not appended yet go to their later sub-round's bucket.
// `indptr` is local [0..v1 - v0].
__global__ void __launch_bounds__(kBlock)
    part_append_kernel(const i64* __restrict__ indptr, i64 v0, i64 v1,
                       MoveAct t, const u32* __restrict__ ap_in) {
    const int k = t.sweep();
    const MoveFlags F = t.flags(k);
    const u64 cm = t.ctx_move(k);
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 base = v0 + static_cast<i64>(blockIdx.x) * blockDim.x +
                    (threadIdx.x & ~(kWarp - 1));
         base < v1; base += stride) {
        const i64 v = base + lane;
        u32 in = 0, mine = 0;
        if (lane == 0) {
            in = ap_in[base >> 5];
            mine = F.Ap[base >> 5];
        }
        in = __shfl_sync(kFullMask, in, 0);
        mine = __shfl_sync(kFullMask, mine, 0);
        int key = -1;
        if (v < v1 && (((in & ~mine) >> lane) & 1u)) {
            const int su = move_sub_round(cm, static_cast<int>(v), t.S);
            const i64 lv = v - v0;
            key = su * kNumClasses +
                  degree_class(indptr[lv + 1] - indptr[lv], t.th);
        }
        move_bucket_append(t.B, key, static_cast<int>(v));
        if (lane == 0) F.Ap[base >> 5] = in | mine;
    }
}

// The sweep's deferred activations, folded into R(k) before Exchange 3:
// slot != idle and (multi or move_activates(P[v], slot)) sets R; slot -> idle.
__global__ void __launch_bounds__(kBlock)
    part_fold_kernel(const int* __restrict__ P, i64 n, MoveAct t) {
    const MoveFlags F = t.flags(t.sweep());
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 base = static_cast<i64>(blockIdx.x) * blockDim.x +
                    (threadIdx.x & ~(kWarp - 1));
         base < n; base += stride) {
        const i64 v = base + lane;
        bool act = false;
        if (v < n) {
            const int sl = t.slot[v];
            if (sl != kDeferIdle) {
                t.slot[v] = kDeferIdle;
                act = sl == kDeferMulti || move_activates(P[v], sl);
            }
        }
        const unsigned m = __ballot_sync(kFullMask, act);
        if (lane == 0 && m) F.R[base >> 5] |= m;  // this warp owns the word
    }
}

// out[w] = in[w] | the OR of `others` pulled copies (scratch[j * words + w]).
__global__ void part_or_kernel(const u32* in, u32* out,
                               const u32* __restrict__ scratch, int others,
                               i64 words) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 w = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         w < words; w += stride) {
        u32 x = in[w];
        for (int j = 0; j < others; ++j) x |= scratch[j * words + w];
        out[w] = x;
    }
}

// out[i] = in[i] + sum_{j=0..others-1} scratch[j * count + i] (exact int64).
__global__ void part_sum_i64_kernel(const i64* __restrict__ in,
                                    i64* __restrict__ out,
                                    const i64* __restrict__ scratch, int others,
                                    i64 count) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        i64 x = in[i];
        for (int j = 0; j < others; ++j) x += scratch[j * count + i];
        out[i] = x;
    }
}

// Edge-balanced A2 coarse ranges [C_q, C_{q+1}) aligned to kWarp (32) so they
// directly serve as level (l+1) owned-row bounds when staying distributed.
// Writes out[0..P] = C_q and out[P+1..2P+1] = indptr_next[C_q].
__global__ void part_edge_ranges_kernel(const i64* __restrict__ edge_prefix,
                                        i64 n1, int P,
                                        const i64* __restrict__ indptr_next,
                                        i64* __restrict__ out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const i64 total_e = edge_prefix[n1];
    for (int q = 0; q <= P; ++q) {
        i64 c = n1;
        if (q == 0) {
            c = 0;
        } else if (q < P) {
            const i64 target = (static_cast<i64>(q) * total_e + P - 1) / P;
            i64 lo = 0, hi = n1;
            while (lo < hi) {
                const i64 mid = (lo + hi) / 2;
                if (edge_prefix[mid] < target)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            c = ((lo + kWarp - 1) / kWarp) * kWarp;
            if (c > n1) c = n1;
            if (c < out[q - 1]) c = out[q - 1];
        }
        out[q] = c;
        out[P + 1 + q] = indptr_next[c];
    }
}

// Splits each range [C[q], C[q+1]) into `n_slabs` edge-balanced sub-ranges
// using `edge_prefix`, writing:
//   out_rows[q * (n_slabs + 1) + k] = S_{q, k}
//   out_offs[q * (n_slabs + 1) + k] = indptr_next[S_{q, k}]
__global__ void part_slab_ranges_kernel(const i64* __restrict__ edge_prefix,
                                        const i64* __restrict__ C_dev, int P,
                                        int n_slabs,
                                        const i64* __restrict__ indptr_next,
                                        i64* __restrict__ out_rows,
                                        i64* __restrict__ out_offs) {
    const int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (q >= P) return;
    const i64 c0 = C_dev[q], c1 = C_dev[q + 1];
    const i64 e0 = edge_prefix[c0], e1 = edge_prefix[c1];
    const i64 tot = e1 - e0;
    const int stride = n_slabs + 1;
    i64* r = out_rows + static_cast<i64>(q) * stride;
    i64* o = out_offs + static_cast<i64>(q) * stride;
    r[0] = c0;
    o[0] = indptr_next[c0];
    for (int k = 1; k < n_slabs; ++k) {
        const i64 target =
            e0 + (tot / n_slabs) * k +
            ((tot % n_slabs) * static_cast<i64>(k) + n_slabs - 1) / n_slabs;
        i64 lo = r[k - 1], hi = c1;
        while (lo < hi) {
            const i64 mid = (lo + hi) / 2;
            if (edge_prefix[mid] < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        if (lo > c1) lo = c1;
        r[k] = lo;
        o[k] = indptr_next[lo];
    }
    r[n_slabs] = c1;
    o[n_slabs] = indptr_next[c1];
}

// Computes base index inside (ridx, rw) for each partition p's slab slice.
__global__ void part_slab_bases_kernel(const i64* __restrict__ roff, int P,
                                       i64 slab_len, i64* __restrict__ p_base) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    i64 acc = 0;
    for (int p = 0; p < P; ++p) {
        p_base[p] = acc;
        const i64* op = roff + static_cast<i64>(p) * (slab_len + 1);
        acc += op[slab_len] - op[0];
    }
}

// Direct A3+A4 classifier for slab [s0, s0 + slab_len): classifies each row
// by total received partial degree across the P partitions.
__global__ void part_merge_classify_kernel(
    const i64* __restrict__ roff, int P, i64 slab_len, i64 s0, GatherClasses gc,
    i64* __restrict__ cdeg, int* __restrict__ row_list,
    int* __restrict__ row_list_wide, Control* ctl) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    const int lane = threadIdx.x & (kWarp - 1);
    for (i64 base = static_cast<i64>(blockIdx.x) * blockDim.x +
                    (threadIdx.x & ~(kWarp - 1));
         base < slab_len; base += stride) {
        const i64 i = base + lane;
        int cls = -1;
        if (i < slab_len) {
            i64 tot = 0;
            for (int p = 0; p < P; ++p) {
                const i64* op = roff + static_cast<i64>(p) * (slab_len + 1);
                tot += op[i + 1] - op[i];
            }
            if (tot == 0) {
                cdeg[s0 + i] = 0;
            } else {
                cls = tot <= gc.warp   ? kGatherWarp
                      : tot <= gc.wide ? kGatherWide
                                       : kGatherBlock;
            }
        }
        int* cnt = ctl->gather_list_count;
        const int iw = warp_append(cls == kGatherWarp, &cnt[kGatherWarp]);
        const int id = warp_append(cls == kGatherWide, &cnt[kGatherWide]);
        const int ib = warp_append(cls == kGatherBlock, &cnt[kGatherBlock]);
        if (iw >= 0) row_list[iw] = static_cast<int>(i);
        if (id >= 0) row_list_wide[id] = static_cast<int>(i);
        if (ib >= 0) row_list[slab_len - 1 - ib] = static_cast<int>(i);
    }
}

// Key-only open-addressing insert for Pass 1 (counting unique neighbors without
// touching edge weights rw or tval). Within a single sender p, all lanes read
// distinct cu values (deduplicated by A1).
__device__ __forceinline__ void part_warp_insert_key(int* keys, u32 mask,
                                                     int key) {
    u32 h = fmix32(static_cast<u32>(key)) & mask;
    while (true) {
        const int cur = shared_load_relaxed(&keys[h]);
        if (cur == key) return;
        if (cur == -1) {
            if (atomicCAS_block(&keys[h], -1, key) == -1) return;
            continue;
        }
        h = (h + 1) & mask;
    }
}

__device__ __forceinline__ void part_block_insert_key(int* tk, unsigned tmask,
                                                      int key, int* cnt,
                                                      int* ovf, int cap) {
    const bool capped = cap < INT_MAX;
    unsigned h = fmix32(static_cast<u32>(key)) & tmask;
    while (true) {
        const int cur = shared_load_relaxed(&tk[h]);
        if (cur == key) return;
        if (cur == -1) {
            if (capped && shared_load_relaxed(cnt) >= cap) {
                atomicOr_block(ovf, 1);
                return;
            }
            const int prev = atomicCAS_block(&tk[h], -1, key);
            if (prev == -1) {
                if (capped) atomicAdd_block(cnt, 1);
                return;
            }
            if (prev == key) return;
        }
        h = (h + 1) & tmask;
    }
}

// Direct hash-merge of P received partial rows per warp (<= 128 or <= 256
// total entries), with single-sender fast path and two-pass support
// (out_idx == nullptr counts into cdeg without reading rw; non-null writes
// (out_idx, out_w)). Within each sender p, A1 already deduplicated cu so all
// 32 lanes have distinct keys (no __match_any_sync needed).
template <int kSlots, int kWarps>
__global__ void __launch_bounds__(kWarps* kWarp)
    part_merge_warp_kernel(const i64* __restrict__ roff,
                           const i64* __restrict__ p_base, int P, i64 slab_len,
                           i64 s0, const int* __restrict__ ridx,
                           const i64* __restrict__ rw,
                           const int* __restrict__ list, int list_class,
                           const i64* __restrict__ out_off,
                           int* __restrict__ out_idx, float* __restrict__ out_w,
                           i64* __restrict__ cdeg, const Control* ctl) {
    __shared__ int tkey[kWarps][kSlots];
    __shared__ i64 tval[kWarps][kSlots];
    const int wib = threadIdx.x / kWarp, lane = threadIdx.x & (kWarp - 1);
    for (int s = lane; s < kSlots; s += kWarp) tkey[wib][s] = -1;
    __syncwarp();
    const i64 warp0 = static_cast<i64>(blockIdx.x) * kWarps + wib;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarps;
    const i64 count = ctl->gather_list_count[list_class];
    for (i64 idx = warp0; idx < count; idx += nwarps) {
        const int i = list[idx];
        i64 tot = 0;
        int senders = 0, only_p = 0;
        for (int p = 0; p < P; ++p) {
            const i64* op = roff + static_cast<i64>(p) * (slab_len + 1);
            const i64 m = op[i + 1] - op[i];
            if (m > 0) {
                tot += m;
                ++senders;
                only_p = p;
            }
        }
        const i64 ob = out_off ? out_off[i] : 0;
        if (senders == 1) {  // already deduplicated by A1
            if (out_idx) {
                const i64* op =
                    roff + static_cast<i64>(only_p) * (slab_len + 1);
                const i64 src = p_base[only_p] + (op[i] - op[0]);
                for (i64 t = lane; t < tot; t += kWarp) {
                    out_idx[ob + t] = ridx[src + t];
                    out_w[ob + t] = __ll2float_rn(rw[src + t]);
                }
            }
            if (lane == 0 && cdeg) cdeg[s0 + i] = tot;
            continue;
        }
        int tsize = agg_pow2(2 * tot);
        tsize = tsize < kWarp ? kWarp : (tsize > kSlots ? kSlots : tsize);
        const unsigned tmask = static_cast<unsigned>(tsize - 1);
        for (int p = 0; p < P; ++p) {
            const i64* op = roff + static_cast<i64>(p) * (slab_len + 1);
            const i64 m = op[i + 1] - op[i];
            if (m == 0) continue;
            const i64 src = p_base[p] + (op[i] - op[0]);
            if (out_idx) {
                for (i64 t0 = 0; t0 < m; t0 += kWarp) {
                    const i64 t = t0 + lane;
                    if (t < m) {
                        const int cu = ridx[src + t];
                        const i64 x = rw[src + t];
                        warp_table_add(tkey[wib], tval[wib], tmask, cu, x);
                    }
                    __syncwarp();
                }
            } else {
                for (i64 t0 = 0; t0 < m; t0 += kWarp) {
                    const i64 t = t0 + lane;
                    if (t < m) {
                        part_warp_insert_key(tkey[wib], tmask, ridx[src + t]);
                    }
                    __syncwarp();
                }
            }
        }
        int out = 0;
        for (int s0k = 0; s0k < tsize; s0k += kWarp) {
            const int s = s0k + lane;
            const int kk = tkey[wib][s];
            const bool f = kk != -1;
            const unsigned bm = __ballot_sync(kFullMask, f);
            if (f) {
                if (out_idx) {
                    const i64 o = ob + out + __popc(bm & ((1u << lane) - 1u));
                    out_idx[o] = kk;
                    out_w[o] = __ll2float_rn(tval[wib][s]);
                }
                tkey[wib][s] = -1;
            }
            out += __popc(bm);
        }
        if (lane == 0 && cdeg) cdeg[s0 + i] = out;
        __syncwarp();
    }
}

// Block-per-row direct hash-merge for rows with total received partial degree
// > gc.wide. Uses single-sender fast path, single-pass smem table (<=
// gc.block), exact multi-pass hash-range partitioning, and giant-row deferral
// (marks deferred rows as -1 in row_list so Pass 2 skips them in 1 cycle).
__global__ void __launch_bounds__(kBlock, 4) part_merge_block_kernel(
    const i64* __restrict__ roff, const i64* __restrict__ p_base, int P,
    i64 slab_len, i64 s0, const int* __restrict__ ridx,
    const i64* __restrict__ rw, int* __restrict__ row_list,
    int* __restrict__ giant_list, GatherClasses gc,
    const i64* __restrict__ out_off, int* __restrict__ out_idx,
    float* __restrict__ out_w, i64* __restrict__ cdeg, Control* ctl, int slots,
    i64 win_lo, i64 win_hi) {
    extern __shared__ __align__(16) unsigned char merge_smem[];
    u64* tv = reinterpret_cast<u64*>(merge_smem);
    int* tk = reinterpret_cast<int*>(merge_smem + slots * sizeof(u64));
    __shared__ int s_cnt, s_ovf, s_out;
    const int tid = threadIdx.x, lane = tid & (kWarp - 1);
    const i64 count = ctl->gather_list_count[kGatherBlock];
    for (i64 idx = blockIdx.x; idx < count; idx += gridDim.x) {
        const int i = row_list[slab_len - 1 - idx];
        if (i < 0) continue;  // deferred to batched giant sort+reduce in Pass 1
        i64 tot = 0;
        int senders = 0, only_p = 0;
        for (int p = 0; p < P; ++p) {
            const i64* op = roff + static_cast<i64>(p) * (slab_len + 1);
            const i64 m = op[i + 1] - op[i];
            if (m > 0) {
                tot += m;
                ++senders;
                only_p = p;
            }
        }
        if (tot < win_lo || tot > win_hi) continue;  // block-uniform
        const i64 ob = out_off ? out_off[i] : 0;
        if (senders == 1) {
            if (out_idx) {
                const i64* op =
                    roff + static_cast<i64>(only_p) * (slab_len + 1);
                const i64 src = p_base[only_p] + (op[i] - op[0]);
                for (i64 t = tid; t < tot; t += kBlock) {
                    out_idx[ob + t] = ridx[src + t];
                    out_w[ob + t] = __ll2float_rn(rw[src + t]);
                }
            }
            if (tid == 0 && cdeg) cdeg[s0 + i] = tot;
            __syncthreads();
            continue;
        }
        const bool single = tot <= gc.block;
        const int tsize = single ? agg_pow2(tot + 1) : slots;
        const unsigned tmask = static_cast<unsigned>(tsize - 1);
        const int cap = single ? INT_MAX : gc.pass_capacity;
        const int safe_cap =
            single ? INT_MAX : (cap * 3 / 4 > 1 ? cap * 3 / 4 : 1);
        unsigned npass = 1;
        unsigned pass = 0;
        if (tid == 0) s_out = 0;
        __syncthreads();
        while (pass < npass) {
            for (int s = tid; s < tsize; s += kBlock) {
                tk[s] = -1;
                if (out_idx) tv[s] = 0;
            }
            if (tid == 0) {
                s_cnt = 0;
                s_ovf = 0;
            }
            __syncthreads();
            for (int p = 0; p < P; ++p) {
                const i64* op = roff + static_cast<i64>(p) * (slab_len + 1);
                const i64 m = op[i + 1] - op[i];
                if (m == 0) continue;
                const i64 src = p_base[p] + (op[i] - op[0]);
                for (i64 t0 = 0; t0 < m; t0 += kBlock) {
                    if (!single &&
                        __any_sync(kFullMask, shared_load_relaxed(&s_ovf) != 0))
                        break;
                    const i64 t = t0 + tid;
                    if (t < m) {
                        const int u = __ldcs(&ridx[src + t]);
                        if (npass == 1 || table_pass(u, npass) == pass) {
                            if (out_idx) {
                                agg_block_insert(tk, tv, tmask, u,
                                                 __ldcs(&rw[src + t]), &s_cnt,
                                                 &s_ovf, cap);
                            } else {
                                part_block_insert_key(tk, tmask, u, &s_cnt,
                                                      &s_ovf, cap);
                            }
                        }
                    }
                }
                if (__syncthreads_or(!single &&
                                     shared_load_relaxed(&s_ovf) != 0))
                    break;
            }
            if (s_ovf) {
                if (npass == 1) {
                    if (giant_list && tot > kAggGiantWin) {
                        if (tid == 0 && cdeg) {
                            const int ig =
                                atomicAdd(&ctl->gather_giant_count, 1);
                            giant_list[ig] = i;
                            row_list[slab_len - 1 - idx] = -1;
                            s_out = 0;
                        }
                        __syncthreads();
                        break;
                    }
                    const unsigned jump =
                        static_cast<unsigned>(hub_buckets(tot, safe_cap));
                    npass = jump > 2u ? jump : 2u;
                    pass = 0;
                    __syncthreads();
                    continue;
                }
                if (npass >= (1u << 31)) {
                    if (tid == 0) atomicOr(&ctl->flags, kFlagGatherInvariant);
                    break;
                }
                npass *= 2;
                pass *= 2;
                __syncthreads();
                continue;
            }
            for (int s0k = 0; s0k < tsize; s0k += kBlock) {
                const int s = s0k + tid;
                const bool f = s < tsize && tk[s] != -1;
                const unsigned bm = __ballot_sync(kFullMask, f);
                int base = 0;
                if (lane == 0 && bm) base = atomicAdd(&s_out, __popc(bm));
                base = __shfl_sync(kFullMask, base, 0);
                if (f && out_idx) {
                    const i64 o = ob + base + __popc(bm & ((1u << lane) - 1u));
                    out_idx[o] = tk[s];
                    out_w[o] = __ll2float_rn(static_cast<i64>(tv[s]));
                }
            }
            __syncthreads();
            ++pass;
        }
        if (tid == 0 && cdeg) cdeg[s0 + i] = s_out;
        __syncthreads();
    }
}

// Batched giant-row merge kernels (bounded CUB SortPairs + ReduceByKey).
__global__ void part_merge_giant_lens_kernel(const i64* __restrict__ roff,
                                             int P, i64 slab_len,
                                             const int* __restrict__ giant_list,
                                             int G, i64* __restrict__ g_len) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 g = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; g < G;
         g += stride) {
        const int row_i = giant_list[g];
        i64 m = 0;
        for (int p = 0; p < P; ++p) {
            const i64* op = roff + static_cast<i64>(p) * (slab_len + 1);
            m += op[row_i + 1] - op[row_i];
        }
        g_len[g] = m;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) g_len[G] = 0;
}

__global__ void part_merge_giant_extract_batch_kernel(
    const i64* __restrict__ roff, const i64* __restrict__ p_base, int P,
    i64 slab_len, const int* __restrict__ ridx, const i64* __restrict__ rw,
    const int* __restrict__ g_row, const i64* __restrict__ g_off, int G, i64 M,
    int cu_bits, u64* __restrict__ keys_out, i64* __restrict__ vals_out) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 t = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; t < M;
         t += stride) {
        const int g = static_cast<int>(csr_find_row(g_off, G, t));
        const int row_i = g_row[g];
        i64 rem = t - g_off[g];
        for (int p = 0; p < P; ++p) {
            const i64* op = roff + static_cast<i64>(p) * (slab_len + 1);
            const i64 m = op[row_i + 1] - op[row_i];
            if (rem < m) {
                const i64 src = p_base[p] + (op[row_i] - op[0]) + rem;
                keys_out[t] = (static_cast<u64>(g) << cu_bits) |
                              static_cast<u64>(static_cast<u32>(ridx[src]));
                vals_out[t] = rw[src];
                break;
            }
            rem -= m;
        }
    }
}

__global__ void part_merge_giant_extract_window_kernel(
    const i64* __restrict__ roff, const i64* __restrict__ p_base, int P,
    i64 slab_len, const int* __restrict__ ridx, const i64* __restrict__ rw,
    int row_i, i64 e_lo, i64 e_hi, int cu_lo, int cu_hi,
    u64* __restrict__ keys_out, i64* __restrict__ vals_out,
    int* __restrict__ kept) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 t = e_lo + static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         t < e_hi; t += stride) {
        i64 rem = t;
        int cu = -1;
        i64 w = 0;
        for (int p = 0; p < P; ++p) {
            const i64* op = roff + static_cast<i64>(p) * (slab_len + 1);
            const i64 m = op[row_i + 1] - op[row_i];
            if (rem < m) {
                const i64 src = p_base[p] + (op[row_i] - op[0]) + rem;
                cu = ridx[src];
                w = rw[src];
                break;
            }
            rem -= m;
        }
        if (cu >= cu_lo && cu < cu_hi) {
            const int o = atomicAdd(kept, 1);
            keys_out[o] = static_cast<u64>(static_cast<u32>(cu));
            vals_out[o] = w;
        }
    }
}

__global__ void part_merge_giant_cdeg_kernel(const int* __restrict__ g_row,
                                             const int* __restrict__ g_start,
                                             const int* __restrict__ g_end,
                                             int G, i64 s0,
                                             i64* __restrict__ cdeg) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 g = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; g < G;
         g += stride)
        cdeg[s0 + g_row[g]] = static_cast<i64>(g_end[g] - g_start[g]);
}

__global__ void part_merge_giant_scatter_batch_kernel(
    const u64* __restrict__ uniq_keys, const i64* __restrict__ uniq_vals,
    int n_unique, int cu_bits, const int* __restrict__ g_row,
    const int* __restrict__ g_start, const i64* __restrict__ slab_off,
    int* __restrict__ out_idx, float* __restrict__ out_w) {
    const u64 cu_mask = (u64{1} << cu_bits) - u64{1};
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         t < n_unique; t += stride) {
        const u64 key = uniq_keys[t];
        const int g = static_cast<int>(key >> cu_bits);
        const int cu = static_cast<int>(key & cu_mask);
        const i64 o = slab_off[g_row[g]] + static_cast<i64>(t - g_start[g]);
        out_idx[o] = cu;
        out_w[o] = __ll2float_rn(uniq_vals[t]);
    }
}

__global__ void part_merge_giant_scatter_window_kernel(
    const u64* __restrict__ uniq_keys, const i64* __restrict__ uniq_vals,
    int n_unique, int row_i, i64 out_written, const i64* __restrict__ slab_off,
    int* __restrict__ out_idx, float* __restrict__ out_w) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    const i64 base = slab_off[row_i] + out_written;
    for (i64 t = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         t < n_unique; t += stride) {
        out_idx[base + t] = static_cast<int>(uniq_keys[t]);
        out_w[base + t] = __ll2float_rn(uniq_vals[t]);
    }
}

// Local degree-class + hub + heavy-row stats over an owned slice
// cdeg[0..n_loc).
__global__ void part_local_stats_kernel(const i64* __restrict__ cdeg_local,
                                        i64 n_local, ClassThresholds th,
                                        Control* ctl) {
    __shared__ i64 s_cls[kWarpsPerBlock][kNumClasses + 2];
    i64 cls[kNumClasses + 2] = {};
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_local; i += stride) {
        const i64 d = cdeg_local[i];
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
}

// The forest of another partition's rows (link: its flattened parents).
__global__ void cc_merge_kernel(const int* __restrict__ link, i64 n,
                                int* parent) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        const int l = link[v];
        if (l != v) cc_union(static_cast<int>(v), l, parent);
    }
}

__global__ void drv_set_i64_kernel(i64* p, i64 v) {
    *p = v;
}

__global__ void part_reset_merge_ctl_kernel(Control* ctl) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int k = 0; k < 3; ++k) ctl->gather_list_count[k] = 0;
        ctl->gather_giant_count = 0;
        ctl->gather_giant_win = 0;
    }
}

inline void part_merge_smem_optin() {
    cuda_check(cudaFuncSetAttribute(part_merge_block_kernel,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(kAggBlockSmem)),
               "leiden: merge block shared memory");
}

// One partition: its rows, workspace, stream and level-0 state.
struct Part {
    int global = 0;  // partition index (0: root)
    int device = 0;
    cudaStream_t s = nullptr;
    void* pinned = nullptr;      // kPinnedBytes for readbacks
    PollSlot* h_poll = nullptr;  // host-mapped pinned mover count slot
    u64* d_poll = nullptr;       // device pointer to h_poll->value
    u32* poll_gen = nullptr;     // shared monotonic generation counter
    Layout L;
    i64 v0 = 0, v1 = 0;  // owned rows at level 0
    i64 nnz = 0;         // stored entries of level 0's owned rows
    QuantizeResult q;
    LevelGraph g0;  // partition CSR: local indptr [0..v1-v0], global col ids
    MoveLaunch ml;
    MoveRun mr;
    // contraction scratch
    std::size_t base = 0;
    i64 e = 0, f = 0;
    std::vector<i64> ranges;
    int* pidx = nullptr;
    i64* pw = nullptr;
    i64* roff = nullptr;
    int* ridx = nullptr;
    i64* rw = nullptr;
    int* fidx = nullptr;
    float* fw = nullptr;
};

// Multi-level distributed Leiden driver with dynamic root handoff.
class PartitionedDriver {
   public:
    using Quantize = std::function<QuantizeResult(Part&, double)>;

    PartitionedDriver(std::vector<Part>& parts, Exchange& ex,
                      const DriverParams& dp, i64 n, std::vector<i64> bounds)
        : parts_(parts), ex_(ex), dp_(dp), n_(n), bounds_(std::move(bounds)) {
        const char* pe = std::getenv("RSC_LEIDEN_MG_PROFILE");
        profile_ = pe && pe[0] == '1';
        for (Part& p : parts_)
            if (p.global == 0) root_ = &p;
        if (root_) {
            use(*root_);
            upper_ = Layout{};
            upper_.ctl = root_->L.ctl;
            upper_.pinned = root_->L.pinned;
            upper_.persist.KS = root_->L.persist.KS;
            root_drv_ = std::make_unique<LeidenDriver>(upper_, dp_, root_->s,
                                                       &root_->L.arena);
        }
    }

    ~PartitionedDriver() noexcept {
        if (root_ && root_drv_) {
            RestoreDevice restore(/*strict=*/false);
            (void)cudaSetDevice(root_->device);
            root_drv_.reset();
        }
    }

    // Every resolution.
    void run(const DriverInput& in, const Quantize& quantize,
             DriverResult& out) {
        const auto t_start = now();
        if (in.init && root_ && n_ > 0) {  // on the root's device
            use(*root_);
            check_initial_membership(in.init, n_, root_->L.ctl, root_->L.pinned,
                                     root_->s);
        }
        int s_prev = INT_MIN;
        for (std::size_t i = 0; i < in.gammas.size(); ++i) {
            const double gamma = in.gammas[i];
            int* labels = in.labels_out  // host
                              ? in.labels_out + static_cast<i64>(i) * n_
                              : nullptr;
            ResolutionResult r;
            const int sg = scale_for_gamma(
                scale_s0(in.info.n_counted, in.info.wmax), gamma);
            if (in.info.n_counted > 0 && sg != s_prev) {
                const auto t0 = now();
                set_level0(gamma, quantize);
                prof_.quantize_ms += elapsed_ms(t0);
                s_prev = sg;
            }
            if (in.info.n_counted == 0 || parts_[0].q.two_m_hat <= 0) {
                r.n_clusters = n_;  // no counted entry: singletons
                if (root_ && labels) std::iota(labels, labels + n_, 0);
            } else {
                run_resolution(gamma, in.seeds[i], in.init, labels, r);
            }
            out.res.push_back(std::move(r));
        }
        if (profile_) {
            const double total_ms = elapsed_ms(t_start);
            std::fprintf(
                stderr,
                "[RSC_LEIDEN_MG_PROFILE] total=%.2f quantize=%.2f "
                "move=%.2f(m2=%.2f poll=%.2f xmv=%.2f xact=%.2f m3=%.2f "
                "fold=%.2f cmp=%.2f subrounds=%lld skipped=%lld) "
                "refine=%.2f agg=%.2f(a1=%.2f a2=%.2f a3=%.2f a4=%.2f "
                "slabs=%d) handoff=%.2f cc=%.2f quality=%.2f rank=%.2f\n",
                total_ms, prof_.quantize_ms, prof_.move_ms, prof_.m2_ms,
                prof_.poll_ms, prof_.xmv_ms, prof_.xact_ms, prof_.m3_ms,
                prof_.fold_ms, prof_.cmp_ms,
                static_cast<long long>(prof_.subrounds),
                static_cast<long long>(prof_.skipped_subrounds),
                prof_.refine_ms, prof_.agg_ms, prof_.a1_ms, prof_.a2_ms,
                prof_.a3_ms, prof_.a4_ms, prof_.total_slabs, prof_.handoff_ms,
                prof_.cc_ms, prof_.quality_ms, prof_.rank_ms);
        }
    }

    int max_slabs() const {
        return max_slabs_;
    }

   private:
    int max_slabs_ = 0;

    struct PhaseResult {
        MoveStats st;
        i64 C = 0;
    };

    struct ProfileStats {
        double quantize_ms = 0.0;
        double move_ms = 0.0;
        double m2_ms = 0.0;
        double poll_ms = 0.0;
        double xmv_ms = 0.0;
        double xact_ms = 0.0;
        double m3_ms = 0.0;
        double fold_ms = 0.0;
        double cmp_ms = 0.0;
        i64 subrounds = 0;
        i64 skipped_subrounds = 0;
        double refine_ms = 0.0;
        double agg_ms = 0.0;
        double a1_ms = 0.0;
        double a2_ms = 0.0;
        double a3_ms = 0.0;
        double a4_ms = 0.0;
        int total_slabs = 0;
        double handoff_ms = 0.0;
        double cc_ms = 0.0;
        double quality_ms = 0.0;
        double rank_ms = 0.0;
    };

    using Clock = std::chrono::steady_clock;
    Clock::time_point now() const {
        return profile_ ? Clock::now() : Clock::time_point{};
    }
    double elapsed_ms(Clock::time_point t0) const {
        if (!profile_) return 0.0;
        return std::chrono::duration<double, std::milli>(Clock::now() - t0)
            .count();
    }

    // One level on the distributed coarsening stack.
    struct DistFrame {
        int lvl = 0;
        i64 n = 0;
        std::vector<i64> bounds;  // [P + 1] owned rows (multiples of 32)
        std::vector<LevelGraph> g;
        std::vector<int*> P;
        std::vector<int*> cmap;
        std::vector<std::size_t> cmap_mark;
    };

    std::vector<Part>& parts_;
    Exchange& ex_;
    DriverParams dp_;
    i64 n_ = 0;
    std::vector<i64> bounds_;  // owned rows of each partition at level 0
    Part* root_ = nullptr;     // the local root partition, if any
    Layout upper_;
    std::unique_ptr<LeidenDriver> root_drv_;
    double lam_ = 0.0, gamma_ = 0.0;
    u32 seed_ = 0;
    u64 s64_ = 0;
    std::vector<std::size_t> cached_free_;
    bool profile_ = false;
    ProfileStats prof_;

    static void use(const Part& p) {
        int cur = -1;
        cuda_check(cudaGetDevice(&cur), "leiden: cudaGetDevice");
        if (cur != p.device)
            cuda_check(cudaSetDevice(p.device), "leiden: cudaSetDevice");
    }
    template <typename F>
    void each(F&& f) {
        for (Part& p : parts_) {
            use(p);
            f(p);
        }
    }
    template <typename F>
    void each_i(F&& f) {
        for (std::size_t i = 0; i < parts_.size(); ++i) {
            use(parts_[i]);
            f(i, parts_[i]);
        }
    }
    // Parallel execution across all local partitions via persistent worker
    // threads (1 thread per GPU, zero serial cudaSetDevice overhead).
    template <typename F>
    void each_par(F&& f) {
        ex_.parallel_for([&](int i) {
            Part& p = parts_[static_cast<std::size_t>(i)];
            use(p);
            f(static_cast<std::size_t>(i), p);
        });
    }
    template <typename F>
    std::vector<void*> ptrs(F&& f) {
        std::vector<void*> v;
        v.reserve(parts_.size());
        for (Part& p : parts_) v.push_back(static_cast<void*>(f(p)));
        return v;
    }
    Part* local(int global) {
        for (Part& p : parts_)
            if (p.global == global) return &p;
        return nullptr;
    }
    template <typename F>
    std::vector<i64> all_values(F&& f) {
        std::vector<i64> in, out(static_cast<std::size_t>(ex_.parts()));
        in.reserve(parts_.size());
        for (Part& p : parts_) in.push_back(f(p));
        ex_.allgather_host(in.data(), 1, out.data());
        return out;
    }
    template <typename F>
    i64 sum_values(F&& f) {
        i64 t = 0;
        for (i64 x : all_values(f)) t += x;
        return t;
    }
    i64 from_root(i64 v) {
        return all_values([&](Part& p) { return p.global == 0 ? v : 0; })[0];
    }

    static std::size_t free_vram(const Part& p) {
        use(p);
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        return free_b;
    }

    void refresh_free_vram() {
        cached_free_.assign(parts_.size(), 0);
        each_par(
            [&](std::size_t i, Part& p) { cached_free_[i] = free_vram(p); });
    }

    static void poll_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
    }

    void sync_stream(Part& p, const char* what) {
        use(p);
        if (!ex_.is_nccl()) {
            cuda_check(cudaStreamSynchronize(p.s), what);
            return;
        }
        for (int spin = 0;; ++spin) {
            const cudaError_t q = cudaStreamQuery(p.s);
            if (q == cudaSuccess) return;
            if (q != cudaErrorNotReady) cuda_check(q, what);
            if ((spin & 63) == 0) ex_.check_async_error();
            if (spin < 64) {
                poll_pause();
            } else if (spin < 512) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    }

    Control read(Part& p) {
        use(p);
        Control c{};
        void* dst = p.pinned ? p.pinned : static_cast<void*>(&c);
        cuda_check(cudaMemcpyAsync(dst, p.L.ctl, sizeof(Control),
                                   cudaMemcpyDeviceToHost, p.s),
                   "leiden: control readback");
        sync_stream(p, "leiden: control sync");
        if (p.pinned) std::memcpy(&c, p.pinned, sizeof(Control));
        check_device_flags(c.flags);
        return c;
    }

    template <typename F>
    void read_values(int k, F&& src, std::vector<std::vector<i64>>& out) {
        out.assign(parts_.size(),
                   std::vector<i64>(static_cast<std::size_t>(k)));
        const std::size_t bytes = static_cast<std::size_t>(k) * sizeof(i64);
        each_par([&](std::size_t i, Part& p) {
            void* dst = bytes <= (kPinnedBytes - kScratchOffset)
                            ? static_cast<void*>(static_cast<char*>(p.pinned) +
                                                 kScratchOffset)
                            : static_cast<void*>(out[i].data());
            cuda_check(cudaMemcpyAsync(dst, src(p), bytes,
                                       cudaMemcpyDeviceToHost, p.s),
                       "leiden: partition readback");
            sync_stream(p, "leiden: partition sync");
            if (dst != out[i].data()) std::memcpy(out[i].data(), dst, bytes);
        });
    }

    // I2 for the scale of gamma, then the k_hat allgather and the 2m_hat sum.
    void set_level0(double gamma, const Quantize& quantize) {
        each_par([&](std::size_t, Part& p) { p.q = quantize(p, gamma); });
        std::vector<void*> kh = ptrs([](Part& p) { return p.L.l0.khat; });
        ex_.allgather_slices(kh.data(), sizeof(i64), bounds_.data());
        const i64 two_m = sum_values([](Part& p) { return p.q.two_m_hat; });
        for (Part& p : parts_) {
            p.q.two_m_hat = two_m;
            LevelGraph& g = p.g0;
            g = LevelGraph{};
            g.indptr = p.q.indptr;
            g.indices = p.q.indices;
            g.wf = p.q.wkind == WKind::F32 ? p.q.wf32 : nullptr;
            g.wq = p.q.wkind == WKind::I64 ? p.q.wq : nullptr;
            g.unit = p.q.wkind == WKind::UNIT ? p.q.unit_q : 1;
            g.scale = std::ldexp(1.0, p.q.s);
            g.khat = p.L.l0.khat;
            g.n = n_;
            g.nnz = p.nnz;
            for (int c = 0; c < kNumClasses; ++c) g.cls[c] = p.q.class_count[c];
            g.hub_ints = p.q.hub_ints;
            g.heavy_rows = p.q.heavy_rows;
        }
    }

    void run_resolution(double gamma, u32 seed, const int* init,
                        int* labels_out, ResolutionResult& out) {
        lam_ = gamma / static_cast<double>(parts_[0].q.two_m_hat);
        gamma_ = gamma;
        seed_ = seed;
        s64_ = seed64(seed);
        if (init) {  // on the root's device
            if (root_) {
                use(*root_);
                cuda_check(
                    cudaMemcpyAsync(root_->L.persist.P0, init, n_ * sizeof(int),
                                    cudaMemcpyDeviceToDevice, root_->s),
                    "leiden: initial membership");
            }
            std::vector<void*> P0 =
                ptrs([](Part& p) { return p.L.persist.P0; });
            ex_.bcast(0, P0.data(), n_ * static_cast<i64>(sizeof(int)));
        } else {
            each_par([&](std::size_t, Part& p) {
                drv_iota_kernel<<<grid_items(n_), kBlock, 0, p.s>>>(
                    p.L.persist.P0, n_);
                CUDA_CHECK_LAST_ERROR(drv_iota_kernel);
            });
        }
        i64 C = n_;  // id bound of P0
        const int T = dp_.n_iterations;
        int it = 0;
        double q_prev = -std::numeric_limits<double>::infinity();
        bool stop = false;
        while (true) {
            const bool final = iteration_final(T, it, stop);
            const bool vcycle = !final || T == 1;
            bool moved = false;
            i64 Cb = 0;
            iteration(C, it, vcycle, moved, Cb);
            // Phase 1 fix: free all iteration arena blocks BEFORE cc_split,
            // quality, and rank_labels.
            each([](Part& p) { p.L.arena.reset(); });
            DistFrame f0 = make_level0_frame();
            C = cc_split(f0, f0.P);
            ++it;
            if (!final && T == -1) {  // is the next iteration final?
                each([](Part& p) { p.L.arena.reset(); });
                const double q = quality(C);
                stop = until_stable_done(moved, q, q_prev, it,
                                         kMaxIterUntilStable);
                q_prev = q;
            }
            if (final) break;
        }
        each([](Part& p) { p.L.arena.reset(); });
        out.modularity = quality(C);
        if (root_ && labels_out) {  // ranked in place, then to the host
            const auto tr0 = now();
            use(*root_);
            root_->L.arena.reset();
            const Layout& L = root_->L;
            run_rank_labels(L.persist.P0, n_, C, L.persist.P0, L.final_, L.cub,
                            L.cub_bytes, L.ctl, root_->s);
            cuda_check(
                cudaMemcpyAsync(labels_out, L.persist.P0, n_ * sizeof(int),
                                cudaMemcpyDeviceToHost, root_->s),
                "leiden: labels to the host");
            read(*root_);
            prof_.rank_ms += elapsed_ms(tr0);
        }
        out.n_clusters = C;
    }

    DistFrame make_level0_frame() {
        DistFrame f;
        f.lvl = 0;
        f.n = n_;
        f.bounds = bounds_;
        f.g.reserve(parts_.size());
        f.P.reserve(parts_.size());
        f.cmap.assign(parts_.size(), nullptr);
        f.cmap_mark.assign(parts_.size(), 0);
        for (Part& p : parts_) {
            f.g.push_back(p.g0);
            f.P.push_back(p.L.persist.P0);
        }
        return f;
    }

    void push_cmap(DistFrame& f) {
        each_i([&](std::size_t i, Part& p) {
            f.cmap_mark[i] = p.L.arena.bottom;
            f.cmap[i] =
                p.L.arena.push_bottom<int>(static_cast<std::size_t>(f.n));
        });
    }

    // One iteration with multi-level distributed coarsening + dynamic root
    // handoff; C_out: communities before the CC split.
    void iteration(i64 id_bound, int it, bool vcycle, bool& moved_out,
                   i64& C_out) {
        refresh_free_vram();
        each([](Part& p) {
            p.L.arena.reset();
            p.g0.hub = {};  // level 0's hub scratch, for the iteration
            if (p.g0.hub_ints > 0)
                p.g0.hub =
                    HubScratch{p.L.arena.push_bottom<int>(
                                   static_cast<std::size_t>(p.g0.hub_ints)),
                               p.g0.hub_ints};
        });
        const u32 uit = static_cast<u32>(it);
        bool moved = false;
        u32 phase = kPhaseDown;
        int reentry = 0;
        u32 top_done = 0;
        i64 idb = id_bound;
        i64 Ccur = id_bound;
        bool need_up_at_back = false;

        std::vector<DistFrame> frames;
        frames.reserve(static_cast<std::size_t>(kMaxLevels) + 1);
        frames.push_back(make_level0_frame());

        while (true) {
            DistFrame& cur = frames.back();
            const i64 n_cur = cur.n;
            const int lvl = cur.lvl;
            const bool top = phase == kPhaseTop;
            const PhaseResult mv =
                local_move(cur, phase, top ? kTopSweeps : kMoveSweeps,
                           top ? top_done : 0, idb, uit);
            const i64 C = mv.C;
            if (top) {
                top_done += static_cast<u32>(mv.st.sweeps);
            }
            moved = moved || mv.st.moves > 0;
            idb = C;
            Ccur = C;
            LevelStep step = level_step(phase, C, n_cur, -1, -1, reentry, lvl);
            if (step == LevelStep::kVerifyTop) {
                phase = kPhaseTop;
                continue;
            }
            if (step == LevelStep::kCertified) {
                break;
            }
            push_cmap(cur);
            const i64 n_next = refine(cur, C, uit);
            i64 n1 = n_next;
            step = level_step(phase, C, n_cur, n_next, -1, reentry, lvl);
            if (step == LevelStep::kReenterTop || step == LevelStep::kPieces) {
                each_i([&](std::size_t i, Part& p) {
                    p.L.arena.restore(cur.cmap_mark[i]);
                    cur.cmap[i] = nullptr;
                });
                if (step == LevelStep::kReenterTop) {
                    ++reentry;
                    phase = kPhaseTop;
                    continue;
                }
                push_cmap(cur);
                each_i([&](std::size_t i, Part& p) {
                    cuda_check(cudaMemcpyAsync(cur.cmap[i], cur.P[i],
                                               n_cur * sizeof(int),
                                               cudaMemcpyDeviceToDevice, p.s),
                               "leiden: fallback pieces");
                });
                const i64 pieces = cc_split(cur, cur.cmap);
                step =
                    level_step(phase, C, n_cur, n_next, pieces, reentry, lvl);
                if (step == LevelStep::kOutputPieces) {  // uncertified
                    each_i([&](std::size_t i, Part& p) {
                        cuda_check(
                            cudaMemcpyAsync(cur.P[i], cur.cmap[i],
                                            n_cur * sizeof(int),
                                            cudaMemcpyDeviceToDevice, p.s),
                            "leiden: fallback partition");
                        p.L.arena.restore(cur.cmap_mark[i]);
                        cur.cmap[i] = nullptr;
                    });
                    idb = n_cur;
                    Ccur = n_cur;
                    break;
                }
                each([&](Part& p) {
                    agg_set_n_next_kernel<<<1, 1, 0, p.s>>>(p.L.ctl, pieces);
                    CUDA_CHECK_LAST_ERROR(agg_set_n_next_kernel);
                });
                n1 = pieces;
            }
            if (step == LevelStep::kAggregateStop) {
                // Maximum depth reached: cur.P already equals projected
                // P_{lvl+1}; free cmap and run UP sweeps while unwinding.
                each_i([&](std::size_t i, Part& p) {
                    p.L.arena.restore(cur.cmap_mark[i]);
                    cur.cmap[i] = nullptr;
                });
                need_up_at_back = vcycle;
                break;
            }

            // Contraction A1 -> Edge-Balanced A2 -> Slab-Tiled Direct A3+A4
            std::vector<i64> C_next;
            std::vector<i64> F_next;
            i64 nnz1 = 0;
            aggregate_distributed(cur, n1, C_next, F_next, nnz1);

            // Dynamic handoff threshold E_handoff: account for root-side vertex
            // allocations (indptr, khat, P_start, P_alt) and any phase buffer
            // spill before sizing the remaining 0.25 * min_free edge budget.
            std::size_t min_free_local =
                std::numeric_limits<std::size_t>::max();
            for (std::size_t fb : cached_free_)
                if (fb < min_free_local) min_free_local = fb;
            const std::vector<i64> free_all = all_values([&](Part&) {
                return static_cast<i64>(
                    min_free_local == std::numeric_limits<std::size_t>::max()
                        ? 0
                        : min_free_local);
            });
            i64 min_free = std::numeric_limits<i64>::max();
            for (i64 fb : free_all)
                if (fb < min_free) min_free = fb;
            if (min_free == std::numeric_limits<i64>::max()) min_free = 0;
            const std::size_t m = static_cast<std::size_t>(n1);
            const std::size_t root_vertex_bytes = align_up(8 * (m + 1)) +
                                                  align_up(8 * m) +
                                                  2 * align_up(4 * m) + kAlign;
            Carver sz;
            Layout probe;
            carve_phase(probe, sz, n1, kNumSubrounds, n1, false);
            const std::size_t phase_need = sz.used();
            const std::size_t root_phase_bytes = static_cast<std::size_t>(
                from_root(root_ ? static_cast<i64>(root_->L.phase_bytes) : 0));
            const std::size_t phase_spill_bytes =
                phase_need > root_phase_bytes ? phase_need : 0;
            const double root_fixed_bytes =
                static_cast<double>(root_vertex_bytes + phase_spill_bytes);
            const double edge_budget_bytes =
                0.25 * static_cast<double>(min_free) - root_fixed_bytes;
            const i64 cap_edges =
                edge_budget_bytes >= 0.0
                    ? static_cast<i64>(edge_budget_bytes / 24.0)
                    : -1;
            const i64 e_handoff =
                dp_.handoff_edges >= 0
                    ? dp_.handoff_edges
                    : std::min<i64>(kSpeedHandoffEdges, cap_edges);

            if (nnz1 > e_handoff && ex_.parts() > 1) {
                // Stay distributed at level lvl + 1!
                DistFrame nxt =
                    build_distributed_level(cur, n1, C_next, F_next);
                frames.push_back(std::move(nxt));
                phase = kPhaseDown;
                reentry = 0;
                top_done = 0;
                continue;
            }

            // Hand off level lvl + 1 to single-GPU root LeidenDriver!
            const auto th0 = now();
            i64 handoff_C = idb;
            bool up_moved = false;
            handoff_to_root(cur, n1, C_next, F_next, nnz1, idb, it, vcycle,
                            handoff_C, up_moved);
            prof_.handoff_ms += elapsed_ms(th0);
            Ccur = handoff_C;
            moved = up_moved || moved;
            // handoff_to_root projected lvl+1 -> cur.P and restored cur.cmap.
            need_up_at_back = vcycle;
            break;
        }

        // Unwind distributed stack: optional UP at top frame (when returning
        // from handoff or kAggregateStop), then project fi+1 -> fi + UP down
        // to level 0.
        if (need_up_at_back) {
            const PhaseResult up = local_move(frames.back(), kPhaseUp,
                                              kVcycleSweeps, 0, Ccur, uit);
            Ccur = up.C;
            moved = moved || up.st.moves > 0;
        }
        for (int fi = static_cast<int>(frames.size()) - 2; fi >= 0; --fi) {
            DistFrame& fine = frames[static_cast<std::size_t>(fi)];
            DistFrame& coarse = frames[static_cast<std::size_t>(fi + 1)];
            each_i([&](std::size_t i, Part& p) {
                run_project(coarse.P[i], fine.cmap[i], fine.n, fine.P[i], p.s);
                p.L.arena.restore(fine.cmap_mark[i]);
                fine.cmap[i] = nullptr;
            });
            if (vcycle) {
                const PhaseResult up =
                    local_move(fine, kPhaseUp, kVcycleSweeps, 0, Ccur, uit);
                Ccur = up.C;
                moved = moved || up.st.moves > 0;
            }
        }
        moved_out = moved;
        C_out = Ccur;
    }

    // Builds level (cur.lvl + 1) distributed across all P GPUs from each GPU's
    // merged coarse shard (p.fidx, p.fw) and ab.cdeg[C_q..C_{q+1}).
    DistFrame build_distributed_level(const DistFrame& cur, i64 n1,
                                      const std::vector<i64>& C_next,
                                      const std::vector<i64>& F_next) {
        DistFrame nxt;
        nxt.lvl = cur.lvl + 1;
        nxt.n = n1;
        nxt.bounds = C_next;
        nxt.g.resize(parts_.size());
        nxt.P.resize(parts_.size());
        nxt.cmap.assign(parts_.size(), nullptr);
        nxt.cmap_mark.assign(parts_.size(), 0);

        each_i([&](std::size_t i, Part& p) {
            const int q = p.global;
            const i64 c0 = C_next[static_cast<std::size_t>(q)];
            const i64 c1 = C_next[static_cast<std::size_t>(q + 1)];
            const i64 n_loc = c1 - c0;
            const i64 f_q = F_next[static_cast<std::size_t>(q)];
            const AggregateBufs& ab = p.L.aggregate;
            LevelArena& a = p.L.arena;

            const std::size_t nl = static_cast<std::size_t>(n_loc);
            const std::size_t m = static_cast<std::size_t>(n1);
            a.reserve_bottom(align_up(8 * (nl + 1)) + align_up(8 * m) +
                             align_up(4 * m));
            i64* ip_loc = a.push_bottom<i64>(nl + 1);
            i64* kh_next = a.push_bottom<i64>(m);
            int* P_next = a.push_bottom<int>(m);
            a.reserve_bottom(0);

            if (n_loc > 0) {
                KernelCall sc[3];
                scan_calls(sc, ScanArray<i64, i64>{ab.cdeg + c0}, ip_loc,
                           n_loc + 1, p.L.cub, p.L.cub_bytes);
                launch_calls(sc, 3, p.s);
            } else {
                cuda_check(cudaMemsetAsync(ip_loc, 0, sizeof(i64), p.s),
                           "leiden: empty coarse indptr");
            }
            cuda_check(cudaMemsetAsync(kh_next, 0, m * sizeof(i64), p.s),
                       "leiden: clear coarse khat");
            if (cur.n > 0) {
                agg_khat_p_kernel<<<grid_items(cur.n), kBlock, 0, p.s>>>(
                    cur.g[i].khat, cur.cmap[i], cur.P[i], cur.n, kh_next,
                    P_next);
                CUDA_CHECK_LAST_ERROR(agg_khat_p_kernel);
            }
            agg_reset_stats_kernel<<<1, 1, 0, p.s>>>(p.L.ctl);
            CUDA_CHECK_LAST_ERROR(agg_reset_stats_kernel);
            if (n_loc > 0) {
                part_local_stats_kernel<<<grid_items(n_loc), kBlock, 0, p.s>>>(
                    ab.cdeg + c0, n_loc, ClassThresholds{}, p.L.ctl);
                CUDA_CHECK_LAST_ERROR(part_local_stats_kernel);
            }

            LevelGraph g;
            g.indptr = ip_loc;
            g.indices = p.fidx;
            g.wf = p.fw;
            g.khat = kh_next;
            g.n = n1;
            g.nnz = f_q;
            nxt.g[i] = g;
            nxt.P[i] = P_next;
        });

        for (std::size_t i = 0; i < parts_.size(); ++i) {
            Part& p = parts_[i];
            const Control c = read(p);
            for (int k = 0; k < kNumClasses; ++k)
                nxt.g[i].cls[k] = c.coarse_class_count[k];
            nxt.g[i].hub_ints = c.coarse_hub_ints;
            nxt.g[i].heavy_rows = c.coarse_heavy_rows;
            if (c.coarse_hub_ints > 0) {
                use(p);
                nxt.g[i].hub =
                    HubScratch{p.L.arena.push_bottom<int>(
                                   static_cast<std::size_t>(c.coarse_hub_ints)),
                               c.coarse_hub_ints};
            }
        }
        return nxt;
    }

    // Gathers coarse level (cur.lvl + 1) onto root, finishes remaining levels
    // in single-GPU LeidenDriver::upper_levels, broadcasts result, and
    // projects into cur.P (restoring arena to cur.cmap_mark).
    void handoff_to_root(DistFrame& cur, i64 n1, const std::vector<i64>& C_next,
                         const std::vector<i64>& F_next, i64 nnz1, i64 idb,
                         int it, bool vcycle, i64& Ccur, bool& up_moved) {
        const int P = ex_.parts();
        std::vector<i64> lens(static_cast<std::size_t>(P));
        for (int q = 0; q < P; ++q)
            lens[static_cast<std::size_t>(q)] =
                C_next[static_cast<std::size_t>(q + 1)] -
                C_next[static_cast<std::size_t>(q)];

        CoarseLevel lv;
        lv.n = n1;
        lv.nnz = nnz1;
        int* P_start = nullptr;
        int* P_alt = nullptr;

        if (root_) {
            Part& r = *root_;
            use(r);
            LevelArena& a = r.L.arena;
            const std::size_t m = static_cast<std::size_t>(n1);
            const std::size_t e = static_cast<std::size_t>(nnz1);
            // Allocate full coarse graph + P_start + P_alt on root arena
            // bottom. Note: r.fidx/r.fw are already on root's arena bottom
            // (from aggregate_distributed), so lv.indices/lv.weights do not
            // overlap r.fidx/r.fw during gatherv!
            a.reserve_bottom(align_up(8 * (m + 1)) + align_up(8 * m) +
                             2 * align_up(4 * e) + 2 * align_up(4 * m) +
                             kAlign);
            lv.indptr = a.push_bottom<i64>(m + 1);
            lv.khat = a.push_bottom<i64>(m);
            lv.indices = a.push_bottom<int>(e);
            lv.weights = a.push_bottom<float>(e);
            P_start = a.push_bottom<int>(m);
            P_alt = a.push_bottom<int>(m);
            a.reserve_bottom(0);
        }

        std::vector<const void*> s_deg, s_idx, s_w;
        s_deg.reserve(parts_.size());
        s_idx.reserve(parts_.size());
        s_w.reserve(parts_.size());
        for (Part& p : parts_) {
            s_deg.push_back(p.L.aggregate.cdeg +
                            C_next[static_cast<std::size_t>(p.global)]);
            s_idx.push_back(p.fidx);
            s_w.push_back(p.fw);
        }
        ex_.gatherv(0, s_deg.data(), sizeof(i64), lens.data(),
                    root_ ? root_->L.aggregate.cdeg : nullptr);
        ex_.gatherv(0, s_idx.data(), sizeof(int), F_next.data(), lv.indices);
        ex_.gatherv(0, s_w.data(), sizeof(float), F_next.data(), lv.weights);

        // Non-root partitions no longer need their merged shards.
        for (Part& p : parts_)
            if (p.global != 0) p.L.arena.restore(p.base);

        if (root_) {
            Part& r = *root_;
            use(r);
            const std::size_t root_idx = [&]() {
                for (std::size_t i = 0; i < parts_.size(); ++i)
                    if (&parts_[i] == root_) return i;
                return std::size_t{0};
            }();
            const AggregateBufs& ab = r.L.aggregate;
            KernelCall sc[3];
            scan_calls(sc, ScanArray<i64, i64>{ab.cdeg}, lv.indptr, n1 + 1,
                       r.L.cub, r.L.cub_bytes);
            launch_calls(sc, 3, r.s);
            agg_set_n_next_kernel<<<1, 1, 0, r.s>>>(r.L.ctl, n1);
            CUDA_CHECK_LAST_ERROR(agg_set_n_next_kernel);
            agg_reset_stats_kernel<<<1, 1, 0, r.s>>>(r.L.ctl);
            CUDA_CHECK_LAST_ERROR(agg_reset_stats_kernel);
            agg_stats_kernel<<<grid_items(n1), kBlock, 0, r.s>>>(
                ab.cdeg, lv.indptr, ClassThresholds{}, r.L.ctl);
            CUDA_CHECK_LAST_ERROR(agg_stats_kernel);
            cuda_check(cudaMemsetAsync(lv.khat, 0, n1 * sizeof(i64), r.s),
                       "leiden: clear root coarse khat");
            if (cur.n > 0) {
                agg_khat_p_kernel<<<grid_items(cur.n), kBlock, 0, r.s>>>(
                    cur.g[root_idx].khat, cur.cmap[root_idx], cur.P[root_idx],
                    cur.n, lv.khat, P_start);
                CUDA_CHECK_LAST_ERROR(agg_khat_p_kernel);
            }
            const Control c = read(r);
            if (c.nnz_next != nnz1 || c.n_next != n1)
                throw std::logic_error(
                    "leiden: partitioned contraction mismatch");

            LevelGraph g_next;
            g_next.indptr = lv.indptr;
            g_next.indices = lv.indices;
            g_next.wf = lv.weights;
            g_next.khat = lv.khat;
            g_next.n = n1;
            g_next.nnz = nnz1;
            g_next.heavy_rows = c.coarse_heavy_rows;
            for (int k = 0; k < kNumClasses; ++k)
                g_next.cls[k] = c.coarse_class_count[k];
            if (c.coarse_hub_ints > 0) {
                g_next.hub =
                    HubScratch{r.L.arena.push_bottom<int>(
                                   static_cast<std::size_t>(c.coarse_hub_ints)),
                               c.coarse_hub_ints};
            }

            // Carve single-GPU phase buffers for upper_levels on root.
            // Reuse root's idle phase_base when it fits; otherwise spill
            // temporarily onto root's arena bottom.
            Carver sz;
            Layout probe;
            carve_phase(probe, sz, n1, kNumSubrounds, n1, false);
            const std::size_t need = sz.used();
            char* phase_mem = nullptr;
            if (need <= r.L.phase_bytes) {
                phase_mem = r.L.phase_base;
            } else {
                phase_mem = r.L.arena.push_bottom<char>(need);
            }
            Carver cv{phase_mem, 0};
            carve_phase(upper_, cv, n1, kNumSubrounds, n1, false);
            const int start_lvl = cur.lvl + 1;
            upper_.p = r.L.p;
            upper_.p.partitioned = false;
            upper_.p.replicas = 1;
            upper_.cub = r.L.cub;
            upper_.cub_bytes = r.L.cub_bytes;
            upper_.ctl = r.L.ctl;
            upper_.pinned = r.L.pinned;
            upper_.persist.KS = r.L.persist.KS;
            upper_.persist.Pa = (start_lvl & 1) ? P_start : P_alt;
            upper_.persist.Pb = (start_lvl & 1) ? P_alt : P_start;

            root_drv_->set_upper_state(lam_, gamma_, seed_, n1, nnz1);
            root_drv_->upper_levels(g_next, start_lvl, P_start, P_alt, idb, it,
                                    vcycle, Ccur, up_moved);
        }

        Ccur = from_root(Ccur);
        up_moved = from_root(up_moved ? 1 : 0) != 0;

        // Broadcast P_start[0..n1) from root to every partition and project to
        // cur.P, then release all level (cur.lvl + 1) + cur.cmap arena storage.
        std::vector<void*> P_bcast(parts_.size());
        each_i([&](std::size_t i, Part& p) {
            if (&p == root_) {
                P_bcast[i] = P_start;
            } else {
                P_bcast[i] =
                    p.L.arena.push_bottom<int>(static_cast<std::size_t>(n1));
            }
        });
        ex_.bcast(0, P_bcast.data(), n1 * static_cast<i64>(sizeof(int)));
        each_i([&](std::size_t i, Part& p) {
            run_project(static_cast<const int*>(P_bcast[i]), cur.cmap[i], cur.n,
                        cur.P[i], p.s);
            p.L.arena.restore(cur.cmap_mark[i]);
            cur.cmap[i] = nullptr;
        });
    }

    // LOCAL_MOVE + COMPACT at distributed frame `f` (any level >= 0).
    PhaseResult local_move(const DistFrame& f, u32 phase, int cap, u32 sweep0,
                           i64 id_bound, u32 it) {
        const auto t_mv0 = now();
        const i64 n = f.n;
        const bool top = phase == kPhaseTop;
        const int S = kNumSubrounds;
        MoveParams prm;
        prm.lam = lam_;
        prm.seed = seed_;
        prm.it = it;
        prm.level = static_cast<u32>(f.lvl);
        prm.phase = phase;
        prm.sweep0 = sweep0;
        prm.cap = cap;
        prm.S = S;
        prm.th = ClassThresholds{};
        prm.id_bound = id_bound;

        // If edge-balanced A2 at a coarse distributed level gave a partition
        // more owned rows than level 0's buckets_cap or packed_send_cap, spill
        // temporarily to arena top for this local_move call.
        std::vector<std::uint8_t> spilled_top(parts_.size(), 0);
        std::vector<u64*> packed_send(parts_.size(), nullptr);
        each_par([&](std::size_t i, Part& p) {
            const i64 v0 = f.bounds[static_cast<std::size_t>(p.global)];
            const i64 v1 = f.bounds[static_cast<std::size_t>(p.global + 1)];
            const i64 n_loc = v1 - v0;
            int* b_ov = nullptr;
            u64* pk_ov = nullptr;
            const bool sp_b = n_loc > p.L.move.buckets_cap;
            const bool sp_p = n_loc > p.L.move.packed_send_cap;
            if (sp_b || sp_p) {
                const std::size_t bytes_b =
                    sp_b ? align_up(static_cast<std::size_t>(S) *
                                    static_cast<std::size_t>(n_loc) *
                                    sizeof(int))
                         : 0;
                const std::size_t bytes_p =
                    sp_p ? align_up(static_cast<std::size_t>(n_loc) *
                                    sizeof(u64))
                         : 0;
                p.L.arena.reserve_top(bytes_b + bytes_p);
                if (sp_b)
                    b_ov = p.L.arena.push_top<int>(
                        static_cast<std::size_t>(S) *
                        static_cast<std::size_t>(n_loc));
                if (sp_p)
                    pk_ov = p.L.arena.push_top<u64>(
                        static_cast<std::size_t>(n_loc));
                p.L.arena.reserve_top(0);
                spilled_top[i] = 1;
            }
            packed_send[i] = pk_ov ? pk_ov : p.L.move.packed_send;
            p.ml.graph = nullptr;
            p.ml.loop = false;
            MoveParams pp = prm;
            pp.hub = f.g[i].hub;
            f.g[i].with_w([&](auto w) {
                p.mr = prepare_local_move(f.g[i].indptr, f.g[i].indices, w,
                                          f.g[i].khat, f.P[i], n, f.g[i].cls,
                                          pp, p.L.move, p.L.ctl, p.ml, p.s, v0,
                                          v1, b_ov, packed_send[i]);
            });
        });

        const i64 words = (n + 31) / 32;
        const bool use_poll = !parts_.empty() && parts_[0].d_poll != nullptr;
        const bool aux_overlap = ex_.supports_aux_overlap();
        std::vector<const void*> send_ptrs(parts_.size());
        std::vector<u32*> Ap_ptrs(parts_.size());
        std::vector<u32*> ap_in_ptrs(parts_.size());
        std::vector<u32*> ap_scr_ptrs(parts_.size());
        for (std::size_t i = 0; i < parts_.size(); ++i) {
            send_ptrs[i] = packed_send[i];
            Ap_ptrs[i] = parts_[i].ml.act.ap;
            u32* bm = parts_[i].L.move.bitmaps;
            ap_in_ptrs[i] = bm + 3 * words;
            ap_scr_ptrs[i] = bm + 4 * words;
        }

        auto launch = [](Part& p, int i) {
            p.ml.calls[static_cast<std::size_t>(i)].launch(p.s);
        };
        PhaseResult res;
        for (int k = 0; k < cap; ++k) {
            each_par([&](std::size_t, Part& p) {
                const MoveAct& t = p.ml.act;
                cuda_check(cudaMemsetAsync((k & 1) ? t.bm1 : t.bm0, 0,
                                           words * sizeof(u32), p.s),
                           "leiden: clear R");
                cuda_check(cudaMemsetAsync(t.ap, 0, words * sizeof(u32), p.s),
                           "leiden: clear Ap");
                move_chunk_kernel<<<1, kBlock, 0, p.s>>>(p.mr.state, k, k + 1,
                                                         p.L.ctl);
                CUDA_CHECK_LAST_ERROR(move_chunk_kernel);
                launch(p, 0);  // bucket counts + hub_next
                launch(p, 1);  // M1 of the owned rows
            });
            i64 moves = 0;
            for (int r = 0; r < S; ++r) {
                ++prof_.subrounds;
                const auto tm2 = now();
                u32 gen = 0;
                if (use_poll) {
                    u32 g = ++(*parts_[0].poll_gen);
                    if (g == 0) g = ++(*parts_[0].poll_gen);
                    gen = g;
                }
                each_par([&](std::size_t, Part& p) {
                    const int per = move_sweep_per_round(p.ml.has_hub);
                    const int c0 = kSweepHead + per * r;
                    for (int i = 0; i < per - 1; ++i)
                        launch(p, c0 + i);  // M2 (+ hub chain if present)
                    if (use_poll) {
                        part_publish_count_kernel<<<1, 1, 0, p.s>>>(
                            &p.L.ctl->sweep_movers[0][r], p.d_poll, gen);
                        CUDA_CHECK_LAST_ERROR(part_publish_count_kernel);
                        // Flush the CUDA command buffer immediately so the GPU
                        // executes M2 + publish without waiting for a poll
                        // kick.
                        const cudaError_t qst = cudaStreamQuery(p.s);
                        if (qst != cudaSuccess && qst != cudaErrorNotReady)
                            cuda_check(qst, "leiden: flush mover publish");
                    }
                });
                prof_.m2_ms += elapsed_ms(tm2);

                const auto tp0 = now();
                const std::vector<i64> counts =
                    use_poll ? poll_mover_counts(gen) : mover_counts_sync(r);
                prof_.poll_ms += elapsed_ms(tp0);

                i64 total = 0;
                for (i64 x : counts) total += x;
                if (total == 0) {
                    ++prof_.skipped_subrounds;
                    continue;
                }

                const bool need_act = !top && k > 0 && r + 1 < S;
                if (need_act && aux_overlap) {
                    const auto ta0 = now();
                    ex_.record_compute_to_aux();
                    ex_.allreduce_or(Ap_ptrs.data(), ap_in_ptrs.data(),
                                     ap_scr_ptrs.data(), words,
                                     /*on_aux=*/true);
                    prof_.xact_ms += elapsed_ms(ta0);
                }

                // Exchange 1: direct packed mover allgatherv -> xbuf (zero
                // pack/unpack kernels).
                const auto tx0 = now();
                const bool need_spill = total > parts_[0].L.move.xbuf_cap;
                std::vector<GiantTempBlock> spill;
                std::vector<void*> recv_ptrs(parts_.size());
                if (need_spill) spill.reserve(parts_.size());
                for (std::size_t i = 0; i < parts_.size(); ++i) {
                    Part& p = parts_[i];
                    if (need_spill) {
                        use(p);
                        spill.emplace_back(
                            p.L.arena.grow,
                            static_cast<std::size_t>(total) * sizeof(u64), p.s);
                        recv_ptrs[i] = spill.back().p;
                    } else {
                        recv_ptrs[i] = p.L.move.xbuf;
                    }
                }
                ex_.allgatherv(send_ptrs.data(), recv_ptrs.data(), sizeof(u64),
                               counts.data());
                prof_.xmv_ms += elapsed_ms(tx0);

                // M3: apply global packed movers directly (no dest[] lookup).
                const auto tm3 = now();
                each_par([&](std::size_t i, Part& p) {
                    move_apply_packed_kernel<<<grid_items(total), kBlock, 0,
                                               p.s>>>(
                        f.g[i].khat, f.P[i], p.L.move.K, p.L.move.csize,
                        static_cast<const u64*>(recv_ptrs[i]), total);
                    CUDA_CHECK_LAST_ERROR(move_apply_packed_kernel);
                });
                prof_.m3_ms += elapsed_ms(tm3);

                if (need_act) {
                    const auto ta1 = now();
                    if (aux_overlap) {
                        ex_.wait_aux_on_compute();
                    } else {
                        ex_.allreduce_or(Ap_ptrs.data(), ap_in_ptrs.data(),
                                         ap_scr_ptrs.data(), words,
                                         /*on_aux=*/false);
                    }
                    each_par([&](std::size_t i, Part& p) {
                        const i64 v0 =
                            f.bounds[static_cast<std::size_t>(p.global)];
                        const i64 v1 =
                            f.bounds[static_cast<std::size_t>(p.global + 1)];
                        if (v1 <= v0) return;
                        part_append_kernel<<<grid_items(v1 - v0), kBlock, 0,
                                             p.s>>>(f.g[i].indptr, v0, v1,
                                                    p.ml.act, ap_in_ptrs[i]);
                        CUDA_CHECK_LAST_ERROR(part_append_kernel);
                    });
                    prof_.xact_ms += elapsed_ms(ta1);
                }
                moves += total;
            }
            res.st.moves += moves;
            res.st.last = moves;
            ++res.st.sweeps;
            if (moves == 0) break;      // converged (TOP: certified)
            if (!top && k + 1 < cap) {  // deferred activations; A(k+1) = R(k)
                const auto tf0 = now();
                each_par([&](std::size_t i, Part& p) {
                    part_fold_kernel<<<grid_items(n), kBlock, 0, p.s>>>(
                        f.P[i], n, p.ml.act);
                    CUDA_CHECK_LAST_ERROR(part_fold_kernel);
                });
                std::vector<u32*> R_ptrs(parts_.size());
                for (std::size_t i = 0; i < parts_.size(); ++i)
                    R_ptrs[i] =
                        (k & 1) ? parts_[i].ml.act.bm1 : parts_[i].ml.act.bm0;
                ex_.allreduce_or(R_ptrs.data(), R_ptrs.data(),
                                 ap_scr_ptrs.data(), words, /*on_aux=*/false);
                prof_.fold_ms += elapsed_ms(tf0);
            }
        }
        const auto tc0 = now();
        std::vector<Control> ctls(parts_.size());
        each_par([&](std::size_t i, Part& p) {
            if (spilled_top[i]) p.L.arena.release_top();
            launch_compact(f.P[i], n, p.L.move, p.L.persist.KS, p.L.cub,
                           p.L.cub_bytes, p.L.ctl, p.s);
            ctls[i] = read(p);
        });
        int err = 0;
        for (const Control& c : ctls) {  // SL1: C is the same everywhere
            err |= c.move_err;
            res.C = c.move_C;
        }
        for (i64 e : all_values([&](Part&) { return static_cast<i64>(err); }))
            err |= static_cast<int>(e);
        if (err) {
            MoveRun none;
            Control h{};
            h.move_err = err;
            move_fold_chunk(none, h);
        }
        prof_.cmp_ms += elapsed_ms(tc0);
        prof_.move_ms += elapsed_ms(t_mv0);
        return res;
    }

    // Zero-sync host polling of mapped pinned mover counters.
    std::vector<i64> poll_mover_counts(u32 gen) {
        const std::size_t np = parts_.size();
        std::vector<i64> local_cnt(np, 0);
        for (int spin = 0;; ++spin) {
            bool done = true;
            for (std::size_t i = 0; i < np; ++i) {
                const u64 v =
                    __atomic_load_n(&parts_[i].h_poll->value, __ATOMIC_ACQUIRE);
                if (static_cast<u32>(v >> 32) != gen) {
                    done = false;
                    break;
                }
                local_cnt[i] = static_cast<i64>(static_cast<u32>(v));
            }
            if (done) break;
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
            if ((spin & 0x3FFF) == 0x3FFF) {
                ex_.check_async_error();
                bool all_idle = true;
                for (Part& p : parts_) {
                    use(p);
                    const cudaError_t st = cudaStreamQuery(p.s);
                    if (st == cudaErrorNotReady) {
                        all_idle = false;
                    } else if (st != cudaSuccess) {
                        cuda_check(st, "leiden: mover count poll");
                    }
                }
                if (all_idle) {
                    bool recheck_done = true;
                    for (std::size_t i = 0; i < np; ++i) {
                        const u64 v = __atomic_load_n(&parts_[i].h_poll->value,
                                                      __ATOMIC_ACQUIRE);
                        if (static_cast<u32>(v >> 32) != gen) {
                            recheck_done = false;
                            break;
                        }
                        local_cnt[i] = static_cast<i64>(static_cast<u32>(v));
                    }
                    if (recheck_done) break;
                    throw std::runtime_error(
                        "leiden: mover count poll stream finished without "
                        "publishing generation");
                }
                std::this_thread::yield();
            }
        }
        std::vector<i64> out(static_cast<std::size_t>(ex_.parts()));
        ex_.allgather_host(local_cnt.data(), 1, out.data());
        return out;
    }

    // Fallback synchronous mover count readback (if host-mapped memory
    // unavailable).
    std::vector<i64> mover_counts_sync(int r) {
        std::vector<i64> local_cnt(parts_.size(), 0);
        each_par([&](std::size_t i, Part& p) {
            cuda_check(
                cudaMemcpyAsync(static_cast<char*>(p.pinned) + kScratchOffset,
                                &p.L.ctl->sweep_movers[0][r], sizeof(int),
                                cudaMemcpyDeviceToHost, p.s),
                "leiden: mover count");
            sync_stream(p, "leiden: mover count sync");
            int c = 0;
            std::memcpy(&c, static_cast<char*>(p.pinned) + kScratchOffset,
                        sizeof(int));
            local_cnt[i] = static_cast<i64>(c);
        });
        std::vector<i64> out(static_cast<std::size_t>(ex_.parts()));
        ex_.allgather_host(local_cnt.data(), 1, out.data());
        return out;
    }

    // PLEIDEN_R at distributed frame `f` (Phase 3 partitioned R4-R8):
    // - Fused cid + ext allgather after R1.
    // - Dropped root allgather after R2 (derived locally from hn).
    // - Partitioned R5/R8 by root in [v0, v1) with compact large/giant sort
    //   buffers (no full-N sort workspace) + 1 disjoint u32 allreduce on r.
    i64 refine(const DistFrame& f, i64 C, u32 it) {
        const auto t_rf0 = now();
        const i64 n = f.n;
        RefineParams rp;
        rp.lam = lam_;
        rp.ctx_order = ctx(s64_, kTagOrder, it, static_cast<u32>(f.lvl), 0, 0);
        rp.trees = TreeClasses{};
        const unsigned gi = grid_items(n);
        const i64* b = f.bounds.data();

        // If a coarse distributed level gave a partition more owned rows than
        // level 0's local_cap, allocate small temporary buffers for the four
        // owned-length arrays (tree_list, large_list, tree_count, tree_offset).
        struct PartTreeBufs {
            std::unique_ptr<GiantTempBlock> spill;
            int* tree_list = nullptr;
            int* large_list = nullptr;
            int* tree_count = nullptr;
            int* tree_offset = nullptr;
        };
        std::vector<PartTreeBufs> ptb(parts_.size());

        // R1: ext, U, SU (in cid) over owned [v0, v1)
        each_par([&](std::size_t i, Part& p) {
            const i64 v0 = f.bounds[static_cast<std::size_t>(p.global)];
            const i64 v1 = f.bounds[static_cast<std::size_t>(p.global + 1)];
            const i64 n_loc = v1 - v0;
            const RefineBufs& rb = p.L.refine;
            if (n_loc > rb.local_cap) {
                const std::size_t nl = static_cast<std::size_t>(n_loc);
                const std::size_t b1 = align_up(nl * sizeof(int));
                const std::size_t b2 = align_up((nl + 2) * sizeof(int));
                ptb[i].spill = std::make_unique<GiantTempBlock>(
                    p.L.arena.grow, 2 * b1 + 2 * b2, p.s);
                char* ptr = ptb[i].spill->p;
                ptb[i].tree_list = reinterpret_cast<int*>(ptr);
                ptr += b1;
                ptb[i].large_list = reinterpret_cast<int*>(ptr);
                ptr += b1;
                ptb[i].tree_count = reinterpret_cast<int*>(ptr);
                ptr += b2;
                ptb[i].tree_offset = reinterpret_cast<int*>(ptr);
            } else {
                ptb[i].tree_list = rb.tree_list;
                ptb[i].large_list = rb.large_list;
                ptb[i].tree_count = rb.tree_count;
                ptb[i].tree_offset = rb.tree_offset;
            }
            if (n_loc <= 0) return;
            const bool split_heavy =
                f.g[i].heavy_rows > 0 && f.g[i].nnz > kHeavyRowDeg;
            const i64 ntiles =
                split_heavy ? (f.g[i].nnz + kHeavyTile - 1) / kHeavyTile : 0;
            const unsigned gi_loc = grid_items(n_loc);
            f.g[i].with_w([&](auto w) {
                constexpr WKind KW = MoveWKindOf<decltype(w)>::value;
                refine_ext_u_kernel<KW>
                    <<<grid_occ(refine_ext_u_kernel<KW>, n_loc, kWarpsPerBlock),
                       kBlock, 0, p.s>>>(
                        f.g[i].indptr, f.g[i].indices, w, f.g[i].khat, f.P[i],
                        p.L.persist.KS, v0, n_loc, C, nullptr, rp.lam,
                        split_heavy, rb.ext, rb.U, rb.cid, p.L.ctl);
                CUDA_CHECK_LAST_ERROR(refine_ext_u_kernel);
            });
            if (split_heavy) {
                refine_ext_u_heavy_kernel<<<grid_occ(refine_ext_u_heavy_kernel,
                                                     ntiles, 1),
                                            kBlock, 0, p.s>>>(
                    f.g[i].indptr, f.g[i].indices, f.g[i].runtime_w(), f.P[i],
                    v0, n_loc, f.g[i].nnz, C, nullptr, rb.ext);
                CUDA_CHECK_LAST_ERROR(refine_ext_u_heavy_kernel);
                refine_ext_u_heavy_finish_kernel<<<gi_loc, kBlock, 0, p.s>>>(
                    f.g[i].indptr, f.g[i].khat, f.P[i], p.L.persist.KS, rb.ext,
                    v0, n_loc, C, nullptr, rp.lam, rb.U, rb.cid);
                CUDA_CHECK_LAST_ERROR(refine_ext_u_heavy_finish_kernel);
            }
        });

        // Fused allgather of SU (in cid, 4B) + ext (8B).
        std::vector<void*> su = ptrs([](Part& p) { return p.L.refine.cid; });
        std::vector<void*> ext = ptrs([](Part& p) { return p.L.refine.ext; });
        ex_.allgather_slices2(su.data(), sizeof(int), ext.data(), sizeof(i64),
                              b);

        // R2: hn over owned [v0, v1)
        each_par([&](std::size_t i, Part& p) {
            const i64 v0 = f.bounds[static_cast<std::size_t>(p.global)];
            const i64 v1 = f.bounds[static_cast<std::size_t>(p.global + 1)];
            const i64 n_loc = v1 - v0;
            if (n_loc <= 0) return;
            const RefineBufs& rb = p.L.refine;
            const bool split_heavy =
                f.g[i].heavy_rows > 0 && f.g[i].nnz > kHeavyRowDeg;
            const i64 ntiles =
                split_heavy ? (f.g[i].nnz + kHeavyTile - 1) / kHeavyTile : 0;
            const unsigned gi_loc = grid_items(n_loc);
            f.g[i].with_w([&](auto w) {
                constexpr WKind KW = MoveWKindOf<decltype(w)>::value;
                refine_choose_kernel<KW><<<grid_occ(refine_choose_kernel<KW>,
                                                    n_loc, kWarpsPerBlock),
                                           kBlock, 0, p.s>>>(
                    f.g[i].indptr, f.g[i].indices, w, f.g[i].khat, f.P[i], rb.U,
                    rb.cid, v0, n_loc, rp.lam, split_heavy, rb.hn, rb.root,
                    rb.inner, rb.r);
                CUDA_CHECK_LAST_ERROR(refine_choose_kernel);
            });
            if (split_heavy) {
                const RuntimeEdgeW rw = f.g[i].runtime_w();
                refine_choose_heavy_maxkey_kernel<<<
                    grid_occ(refine_choose_heavy_maxkey_kernel, ntiles, 1),
                    kBlock, 0, p.s>>>(f.g[i].indptr, f.g[i].indices, rw,
                                      f.g[i].khat, f.P[i], rb.U, rb.cid, v0,
                                      n_loc, f.g[i].nnz, rp.lam, rb.inner);
                CUDA_CHECK_LAST_ERROR(refine_choose_heavy_maxkey_kernel);
                refine_choose_heavy_minu_kernel<<<
                    grid_occ(refine_choose_heavy_minu_kernel, ntiles, 1),
                    kBlock, 0, p.s>>>(f.g[i].indptr, f.g[i].indices, rw,
                                      f.g[i].khat, f.P[i], rb.U, rb.cid, v0,
                                      n_loc, f.g[i].nnz, rp.lam,
                                      static_cast<const i64*>(rb.inner), rb.r);
                CUDA_CHECK_LAST_ERROR(refine_choose_heavy_minu_kernel);
                refine_choose_heavy_finish_kernel<<<gi_loc, kBlock, 0, p.s>>>(
                    f.g[i].indptr, rb.U, v0, n_loc,
                    static_cast<const i64*>(rb.inner),
                    static_cast<const int*>(rb.r), rb.hn, rb.root);
                CUDA_CHECK_LAST_ERROR(refine_choose_heavy_finish_kernel);
            }
        });

        // Allgather hn ONLY; derive root locally (saves 4N bytes + 1 barrier).
        std::vector<void*> hn = ptrs([](Part& p) { return p.L.refine.hn; });
        ex_.allgather_slices(hn.data(), sizeof(int), b);

        // R3-R5 (partitioned by owned roots [v0, v1)) + R7 over owned [v0, v1).
        each_par([&](std::size_t i, Part& p) {
            const i64 v0 = f.bounds[static_cast<std::size_t>(p.global)];
            const i64 v1 = f.bounds[static_cast<std::size_t>(p.global + 1)];
            const i64 n_loc = v1 - v0;
            const RefineBufs& rb = p.L.refine;
            forest_init_root_kernel<<<gi, kBlock, 0, p.s>>>(rb.hn, n, rb.root);
            CUDA_CHECK_LAST_ERROR(forest_init_root_kernel);
            forest_chase1_kernel<<<gi, kBlock, 0, p.s>>>(rb.hn, n, rp.ctx_order,
                                                         rb.root);
            CUDA_CHECK_LAST_ERROR(forest_chase1_kernel);
            forest_flip_part_kernel<<<grid_items(std::max(n, n_loc + 1)),
                                      kBlock, 0, p.s>>>(
                rb.root, n, n_loc, rb.flipped, rb.U, ptb[i].tree_count,
                p.L.ctl);
            CUDA_CHECK_LAST_ERROR(forest_flip_part_kernel);
            forest_chase2_part_kernel<<<gi, kBlock, 0, p.s>>>(
                rb.hn, rb.flipped, n, v0, v1, rp.ctx_order, rb.root, rb.U,
                ptb[i].tree_count, p.L.ctl);
            CUDA_CHECK_LAST_ERROR(forest_chase2_part_kernel);
            if (n_loc > 0) {
                KernelCall sc[3];
                scan_calls(sc, ScanArray<int, int>{ptb[i].tree_count},
                           ptb[i].tree_offset, n_loc + 1, p.L.cub,
                           p.L.cub_bytes);
                launch_calls(sc, 3, p.s);
            }
            tree_scatter_part_kernel<<<gi, kBlock, 0, p.s>>>(
                rb.root, rb.flipped, ptb[i].tree_offset, n, v0, v1, rp.trees,
                ptb[i].tree_count, rb.members, rb.r, ptb[i].tree_list,
                ptb[i].large_list, rb.cid, p.L.ctl);
            CUDA_CHECK_LAST_ERROR(tree_scatter_part_kernel);
            if (n_loc <= 0) return;
            const bool split_heavy =
                f.g[i].heavy_rows > 0 && f.g[i].nnz > kHeavyRowDeg;
            const i64 ntiles =
                split_heavy ? (f.g[i].nnz + kHeavyTile - 1) / kHeavyTile : 0;
            f.g[i].with_w([&](auto w) {
                constexpr WKind KW = MoveWKindOf<decltype(w)>::value;
                refine_inner_kernel<KW>
                    <<<grid_occ(refine_inner_kernel<KW>, n_loc, kWarpsPerBlock),
                       kBlock, 0, p.s>>>(f.g[i].indptr, f.g[i].indices, w,
                                         rb.root, rb.flipped, rb.cid, nullptr,
                                         v0, n_loc, rp.ctx_order, split_heavy,
                                         rb.inner, rb.U);
                CUDA_CHECK_LAST_ERROR(refine_inner_kernel);
            });
            if (split_heavy) {
                refine_inner_heavy_kernel<<<grid_occ(refine_inner_heavy_kernel,
                                                     ntiles, 1),
                                            kBlock, 0, p.s>>>(
                    f.g[i].indptr, f.g[i].indices, f.g[i].runtime_w(), rb.root,
                    rb.flipped, rb.cid, nullptr, v0, n_loc, f.g[i].nnz,
                    rp.ctx_order, rb.inner, rb.U);
                CUDA_CHECK_LAST_ERROR(refine_inner_heavy_kernel);
            }
        });

        // Allgather inner slices (8N bytes).
        std::vector<void*> in = ptrs([](Part& p) { return p.L.refine.inner; });
        ex_.allgather_slices(in.data(), sizeof(i64), b);

        // Partitioned R8: each GPU commits ONLY its owned trees (root in [v0,
        // v1)).
        const TreeClasses& tc = rp.trees;
        each_par([&](std::size_t i, Part& p) {
            const i64 v0 = f.bounds[static_cast<std::size_t>(p.global)];
            const i64 v1 = f.bounds[static_cast<std::size_t>(p.global + 1)];
            const i64 n_loc = v1 - v0;
            if (n_loc <= 0) return;
            const RefineBufs& rb = p.L.refine;
            if (n >= 2) {
                tree_commit_thread_kernel<<<grid_occ(tree_commit_thread_kernel,
                                                     n_loc / 2 + 1, kBlock),
                                            kBlock, 0, p.s>>>(
                    ptb[i].tree_list, ptb[i].tree_offset, rb.members,
                    rb.flipped, f.g[i].khat, rb.ext, rb.inner, f.P[i],
                    p.L.persist.KS, rp.lam, rp.ctx_order, rb.r, p.L.ctl, v0);
                CUDA_CHECK_LAST_ERROR(tree_commit_thread_kernel);
            }
            if (n > tc.thread) {
                tree_commit_warp_kernel<<<
                    grid_rows(n_loc / (tc.thread + 1) + 1), kBlock, 0, p.s>>>(
                    ptb[i].tree_list, n_loc, ptb[i].tree_offset, rb.members,
                    rb.flipped, f.g[i].khat, rb.ext, rb.inner, f.P[i],
                    p.L.persist.KS, rp.lam, rp.ctx_order, rb.r, p.L.ctl, v0);
                CUDA_CHECK_LAST_ERROR(tree_commit_warp_kernel);
            }
            refine_large_part(n, v0, n_loc, f.g[i].khat, f.P[i], p.L.persist.KS,
                              rp, rb, ptb[i].large_list, ptb[i].tree_offset,
                              p.L.cub, p.L.cub_bytes, p.L.ctl, p.s,
                              p.L.arena.grow, p.pinned);
        });

        // Combine disjoint r[0..n) across all P partitions (reusing dead rb.cid
        // as scratch for PeerRing; native in-place ncclAllReduce(Sum) for
        // NCCL).
        if (n > 0 && ex_.parts() > 1) {
            std::vector<u32*> r_ptrs(parts_.size());
            std::vector<u32*> scr_ptrs(parts_.size());
            for (std::size_t i = 0; i < parts_.size(); ++i) {
                r_ptrs[i] = reinterpret_cast<u32*>(parts_[i].L.refine.r);
                scr_ptrs[i] = reinterpret_cast<u32*>(parts_[i].L.refine.cid);
            }
            ex_.allreduce_disjoint_u32(r_ptrs.data(), r_ptrs.data(),
                                       scr_ptrs.data(), n);
        }

        // R9: dense relabelling -> f.cmap (reusing dead rb.ext as host flags).
        std::vector<i64> next_counts(parts_.size(), 0);
        each_par([&](std::size_t i, Part& p) {
            std::vector<KernelCall> r9;
            refine_r9_calls(n, p.L.refine, f.cmap[i], p.L.cub, p.L.cub_bytes,
                            p.L.ctl, r9,
                            reinterpret_cast<int*>(p.L.refine.ext));
            launch_calls(r9.data(), static_cast<int>(r9.size()), p.s);
            next_counts[i] = read(p).n_next;
        });
        prof_.refine_ms += elapsed_ms(t_rf0);
        return next_counts.empty() ? 0 : next_counts[0];
    }

    // Distributed contraction of frame `f` by `f.cmap` into `n1` coarse rows:
    // 1) A1: exact int64 partial rows per GPU (parallel across all P GPUs).
    // 2) Edge-balanced A2: allreduce_sum_i64 of cdeg_p[0..n1) into
    //    ab.member_start (preserving ab.indptr_next) -> 32-aligned
    //    C_next[0..P].
    // 3) Slab-tiled direct hash-merge A3+A4: single alltoallv_batch per slab +
    //    parallel A4 across all P GPUs (n_slabs = 1 when low_memory=false and
    //    data fits slab budget -> zero SlabChunk alloc/concat!).
    void aggregate_distributed(const DistFrame& f, i64 n1,
                               std::vector<i64>& C_next,
                               std::vector<i64>& F_next, i64& nnz1_out) {
        const auto t_agg0 = now();
        const int P = ex_.parts();
        const std::size_t P1 = static_cast<std::size_t>(P) + 1;
        std::vector<AggregatePlan<i64>> partials(parts_.size());
        std::vector<AggregateOptions> opts(parts_.size());
        std::vector<int*> members_ptr(parts_.size(), nullptr);

        // --- A1: local partial rows (exact int64, parallel across P GPUs) ---
        const auto t_a1 = now();
        each_par([&](std::size_t i, Part& p) {
            p.base = p.L.arena.bottom;
            const i64 v0 = f.bounds[static_cast<std::size_t>(p.global)];
            const i64 v1 = f.bounds[static_cast<std::size_t>(p.global + 1)];
            const i64 n_loc = v1 - v0;
            const AggregateBufs& ab = p.L.aggregate;
            AggregateOptions opt;
            opt.gather = GatherClasses{};
            opt.move = ClassThresholds{};
            const std::size_t holey_bytes =
                static_cast<std::size_t>(f.g[i].nnz) * 12u;
            const std::size_t free_b =
                i < cached_free_.size() ? cached_free_[i] : 0;
            opt.low_memory =
                dp_.low_memory || (free_b > 0 && holey_bytes > free_b / 2);
            opts[i] = opt;
            if (n_loc > ab.members_cap) {
                members_ptr[i] =
                    p.L.arena.push_bottom<int>(static_cast<std::size_t>(n_loc));
            }
            f.g[i].with_w([&](auto w) {
                constexpr WKind KW = MoveWKindOf<decltype(w)>::value;
                partials[i] = aggregate_begin<KW, i64>(
                    f.g[i].indptr, f.g[i].indices, w, f.g[i].khat, f.n,
                    f.g[i].nnz, f.cmap[i], opt, ab, p.L.arena, p.L.cub,
                    p.L.cub_bytes, p.L.ctl, p.s, f.g[i].hub, {}, v0, v1,
                    /*skip_empty=*/true, members_ptr[i],
                    /*write_khat=*/false);
            });
            Control c = read(p);
            if (c.gather_giant_count > 0) {
                aggregate_finish_giants<i64>(
                    f.g[i].indptr, f.g[i].indices, f.g[i].runtime_w(), f.n,
                    f.cmap[i], partials[i], opts[i], p.L.aggregate, p.L.arena,
                    p.L.cub, p.L.cub_bytes, p.L.ctl, c, p.s, p.pinned, v0,
                    members_ptr[i]);
                check_device_flags(c.flags);
            }
            p.e = c.nnz_next;
            const std::size_t e = static_cast<std::size_t>(p.e);
            p.L.arena.reserve_bottom(align_up(4 * e) + align_up(8 * e));
            p.pidx = p.L.arena.push_bottom<int>(e);
            p.pw = p.L.arena.push_bottom<i64>(e);
            p.L.arena.reserve_bottom(0);
            partials[i].write(p.L.aggregate.window_offset, p.L.aggregate.cdeg,
                              p.L.aggregate.indptr_next, n1, p.e, p.pidx, p.pw,
                              p.L.arena, p.s, c.coarse_heavy_rows > 0);
        });
        prof_.a1_ms += elapsed_ms(t_a1);

        // --- Edge-balanced A2: allreduce_sum_i64 of cdeg_p[0..n1) ---
        // Note: ab.window aliases ab.indptr_next in partitioned AggregateBufs,
        // so write the summed cdeg into ab.member_start (dead after A1 write)
        // and scan into ab.window_offset (edge_prefix), keeping ab.indptr_next
        // intact for A3!
        const auto t_a2 = now();
        constexpr i64 kSumChunk = 1ll << 20;  // 8 MiB per GPU
        const i64 chunk_max = std::min<i64>(n1, kSumChunk);
        if (chunk_max > 0 && P > 1) {
            const bool need_scr = ex_.needs_sum_scratch();
            std::vector<GiantTempBlock> scr;
            std::vector<i64*> scr_ptrs(parts_.size(), nullptr);
            if (need_scr) {
                scr.reserve(parts_.size());
                const std::size_t scr_bytes =
                    static_cast<std::size_t>(chunk_max) * sizeof(i64);
                for (std::size_t i = 0; i < parts_.size(); ++i) {
                    use(parts_[i]);
                    scr.emplace_back(parts_[i].L.arena.grow, scr_bytes,
                                     parts_[i].s);
                    scr_ptrs[i] = reinterpret_cast<i64*>(scr.back().p);
                }
            }
            for (i64 c0 = 0; c0 < n1; c0 += chunk_max) {
                const i64 cnt = std::min<i64>(chunk_max, n1 - c0);
                std::vector<const i64*> in_p(parts_.size());
                std::vector<i64*> out_p(parts_.size());
                for (std::size_t i = 0; i < parts_.size(); ++i) {
                    in_p[i] = parts_[i].L.aggregate.cdeg + c0;
                    out_p[i] = parts_[i].L.aggregate.mg_scratch + c0;
                }
                ex_.allreduce_sum_i64(in_p.data(), out_p.data(),
                                      scr_ptrs.data(), cnt);
            }
        } else if (n1 > 0) {
            each_par([&](std::size_t, Part& p) {
                cuda_check(cudaMemcpyAsync(p.L.aggregate.mg_scratch,
                                           p.L.aggregate.cdeg, n1 * sizeof(i64),
                                           cudaMemcpyDeviceToDevice, p.s),
                           "leiden: copy cdeg");
            });
        }
        const std::size_t n_rng = 2 * P1;
        const bool spill_rng = static_cast<int>(n_rng) > kScratchValues;
        std::vector<std::unique_ptr<GiantTempBlock>> rng_spill(parts_.size());
        std::vector<i64*> d_ranges(parts_.size(), nullptr);
        each_par([&](std::size_t i, Part& p) {
            const AggregateBufs& ab = p.L.aggregate;
            cuda_check(cudaMemsetAsync(ab.mg_scratch + n1, 0, sizeof(i64), p.s),
                       "leiden: clear edge_prefix tail");
            KernelCall sc[3];
            scan_calls(sc, ScanArray<i64, i64>{ab.mg_scratch}, ab.window_offset,
                       n1 + 1, p.L.cub, p.L.cub_bytes);
            launch_calls(sc, 3, p.s);
            if (spill_rng) {
                rng_spill[i] = std::make_unique<GiantTempBlock>(
                    p.L.arena.grow, n_rng * sizeof(i64), p.s);
                d_ranges[i] = reinterpret_cast<i64*>(rng_spill[i]->p);
            } else {
                d_ranges[i] = ctl_scratch(p.L.ctl);
            }
            part_edge_ranges_kernel<<<1, 1, 0, p.s>>>(
                ab.window_offset, n1, P, ab.indptr_next, d_ranges[i]);
            CUDA_CHECK_LAST_ERROR(part_edge_ranges_kernel);
        });
        std::vector<std::vector<i64>> rv;
        read_values(
            static_cast<int>(n_rng),
            [&](Part& p) {
                return d_ranges[static_cast<std::size_t>(&p - parts_.data())];
            },
            rv);
        for (std::size_t i = 0; i < parts_.size(); ++i)
            parts_[i].ranges = std::move(rv[i]);
        C_next.assign(parts_[0].ranges.begin(), parts_[0].ranges.begin() + P1);

        // E[p * P + q] = partial entries from partition p to owner q.
        std::vector<i64> mine, E(static_cast<std::size_t>(P) * P);
        mine.reserve(parts_.size() * static_cast<std::size_t>(P));
        for (Part& p : parts_)
            for (int q = 0; q < P; ++q)
                mine.push_back(p.ranges[P1 + q + 1] - p.ranges[P1 + q]);
        ex_.allgather_host(mine.data(), P, E.data());

        i64 total_partial_e = 0;
        std::vector<i64> got_q(static_cast<std::size_t>(P), 0);
        for (int q = 0; q < P; ++q) {
            i64 t = 0;
            for (int p = 0; p < P; ++p)
                t += E[static_cast<std::size_t>(p) * P + q];
            got_q[static_cast<std::size_t>(q)] = t;
            total_partial_e += t;
        }

        // --- Smart slab sizing ---
        // low_memory=false: up to 256 MiB (clamped to min_free/8) -> n_slabs=1
        //   on medium/large graphs (zero SlabChunk alloc/free/concat!).
        // low_memory=true: tight <= 16 MiB slabs for ~1.9-2.0x VRAM scaling.
        i64 min_free_b = std::numeric_limits<i64>::max();
        for (std::size_t fb : cached_free_)
            if (static_cast<i64>(fb) < min_free_b)
                min_free_b = static_cast<i64>(fb);
        if (min_free_b == std::numeric_limits<i64>::max()) min_free_b = 0;
        i64 target_bytes;
        if (dp_.low_memory) {
            target_bytes =
                std::min<i64>(kLowMemSlabBytes,
                              std::max<i64>(kMinSlabBytes, 2 * total_partial_e /
                                                               std::max(1, P)));
        } else {
            i64 cap = kFastSlabBytes;
            if (min_free_b > 0)
                cap = std::min<i64>(
                    cap, std::max<i64>(kMinSlabBytes, min_free_b / 8));
            target_bytes = cap;
        }
        const i64 slab_entries = std::max<i64>(65536, target_bytes / 12);
        i64 max_coarse_rows = 1;
        for (int q = 0; q < P; ++q) {
            const i64 rows_q = C_next[q + 1] - C_next[q];
            if (rows_q > max_coarse_rows) max_coarse_rows = rows_q;
        }
        i64 n_slabs_64 = 1;
        for (int q = 0; q < P; ++q) {
            const i64 gq = got_q[static_cast<std::size_t>(q)];
            if (gq > slab_entries) {
                const i64 ns = (gq + slab_entries - 1) / slab_entries;
                if (ns > n_slabs_64) n_slabs_64 = ns;
            }
        }
        if (n_slabs_64 > max_coarse_rows) n_slabs_64 = max_coarse_rows;
        const int n_slabs = static_cast<int>(n_slabs_64);
        if (n_slabs > max_slabs_) max_slabs_ = n_slabs;
        prof_.total_slabs += n_slabs;

        // Precompute slab boundaries S[q][0..n_slabs] and per-partition offsets
        // local_slab_offs[i][q * (n_slabs + 1) + k].
        const int S1 = n_slabs + 1;
        std::vector<i64> slab_rows(static_cast<std::size_t>(P) * S1);
        std::vector<i64> slab_E(static_cast<std::size_t>(P) * P * n_slabs, 0);
        std::vector<std::vector<i64>> local_slab_offs(
            parts_.size(), std::vector<i64>(static_cast<std::size_t>(P) * S1));

        if (n_slabs == 1) {
            for (int q = 0; q < P; ++q) {
                slab_rows[static_cast<std::size_t>(q) * 2 + 0] = C_next[q];
                slab_rows[static_cast<std::size_t>(q) * 2 + 1] = C_next[q + 1];
            }
            for (std::size_t i = 0; i < parts_.size(); ++i) {
                for (int q = 0; q < P; ++q) {
                    local_slab_offs[i][static_cast<std::size_t>(q) * 2 + 0] =
                        parts_[i].ranges[P1 + q];
                    local_slab_offs[i][static_cast<std::size_t>(q) * 2 + 1] =
                        parts_[i].ranges[P1 + q + 1];
                }
            }
            for (int p = 0; p < P; ++p)
                for (int q = 0; q < P; ++q)
                    slab_E[(static_cast<std::size_t>(p) * P + q) * 1 + 0] =
                        E[static_cast<std::size_t>(p) * P + q];
        } else {
            const std::size_t n_meta = static_cast<std::size_t>(P) * S1;
            std::vector<std::vector<i64>> per_part_counts(parts_.size());
            each_par([&](std::size_t i, Part& p) {
                GiantTempBlock mb(p.L.arena.grow, 2 * n_meta * sizeof(i64),
                                  p.s);
                i64* d_rows = reinterpret_cast<i64*>(mb.p);
                i64* d_offs = d_rows + n_meta;
                part_slab_ranges_kernel<<<grid_items(P), kBlock, 0, p.s>>>(
                    p.L.aggregate.window_offset, d_ranges[i], P, n_slabs,
                    p.L.aggregate.indptr_next, d_rows, d_offs);
                CUDA_CHECK_LAST_ERROR(part_slab_ranges_kernel);
                if (i == 0) {
                    cuda_check(cudaMemcpyAsync(slab_rows.data(), d_rows,
                                               n_meta * sizeof(i64),
                                               cudaMemcpyDeviceToHost, p.s),
                               "leiden: slab rows");
                }
                cuda_check(cudaMemcpyAsync(local_slab_offs[i].data(), d_offs,
                                           n_meta * sizeof(i64),
                                           cudaMemcpyDeviceToHost, p.s),
                           "leiden: slab offs");
                sync_stream(p, "leiden: slab sync");
                auto& mc = per_part_counts[i];
                mc.reserve(static_cast<std::size_t>(P) * n_slabs);
                for (int q = 0; q < P; ++q) {
                    const std::size_t base_q = static_cast<std::size_t>(q) * S1;
                    for (int k = 0; k < n_slabs; ++k) {
                        mc.push_back(local_slab_offs[i][base_q + k + 1] -
                                     local_slab_offs[i][base_q + k]);
                    }
                }
            });
            std::vector<i64> my_counts;
            my_counts.reserve(parts_.size() * static_cast<std::size_t>(P) *
                              n_slabs);
            for (const auto& mc : per_part_counts)
                my_counts.insert(my_counts.end(), mc.begin(), mc.end());
            ex_.allgather_host(my_counts.data(), P * n_slabs, slab_E.data());
        }
        rng_spill.clear();
        prof_.a2_ms += elapsed_ms(t_a2);

        struct SlabChunk {
            std::unique_ptr<GiantTempBlock> blk;
            int* idx = nullptr;
            float* wt = nullptr;
            i64 nnz = 0;
        };
        std::vector<std::vector<SlabChunk>> chunks(parts_.size());
        std::vector<i64> total_f(parts_.size(), 0);

        const std::size_t PP = static_cast<std::size_t>(P) * P;
        std::vector<const void*> s_off(PP), s_idx(PP), s_w(PP);
        std::vector<i64> c_off(PP), c_e(PP);
        std::vector<void*> r_off(static_cast<std::size_t>(P));
        std::vector<void*> r_idx(static_cast<std::size_t>(P));
        std::vector<void*> r_w(static_cast<std::size_t>(P));

        for (int k = 0; k < n_slabs; ++k) {
            auto slab_got = [&](int q) {
                i64 t = 0;
                for (int p = 0; p < P; ++p)
                    t +=
                        slab_E[(static_cast<std::size_t>(p) * P + q) * n_slabs +
                               k];
                return t;
            };

            // Allocate bounded receive buffers on arena top for slab k.
            const auto t_a3 = now();
            each_par([&](std::size_t, Part& p) {
                const int q = p.global;
                const std::size_t base_q = static_cast<std::size_t>(q) * S1;
                const i64 len =
                    slab_rows[base_q + k + 1] - slab_rows[base_q + k];
                const i64 tot = slab_got(q);
                const std::size_t no = static_cast<std::size_t>(P) *
                                       static_cast<std::size_t>(len + 1);
                const std::size_t nt = static_cast<std::size_t>(tot);
                p.L.arena.reserve_top(align_up(8 * no) + align_up(4 * nt) +
                                      align_up(8 * nt));
                p.roff = p.L.arena.push_top<i64>(no);
                p.ridx = p.L.arena.push_top<int>(nt);
                p.rw = p.L.arena.push_top<i64>(nt);
                p.L.arena.reserve_top(0);
            });

            // A3: single batched all-to-allv for all 3 arrays (roff, ridx, rw).
            for (int p = 0; p < P; ++p) {
                for (int q = 0; q < P; ++q) {
                    const std::size_t base_q = static_cast<std::size_t>(q) * S1;
                    const i64 s0 = slab_rows[base_q + k];
                    const i64 len = slab_rows[base_q + k + 1] - s0;
                    const i64 o = local_slab_offs[static_cast<std::size_t>(p)]
                                                 [base_q + k];
                    const std::size_t pq = static_cast<std::size_t>(p) * P + q;
                    s_off[pq] = parts_[static_cast<std::size_t>(p)]
                                    .L.aggregate.indptr_next +
                                s0;
                    s_idx[pq] = parts_[static_cast<std::size_t>(p)].pidx + o;
                    s_w[pq] = parts_[static_cast<std::size_t>(p)].pw + o;
                    c_off[pq] = len + 1;
                    c_e[pq] = slab_E[pq * n_slabs + k];
                }
            }
            for (int q = 0; q < P; ++q) {
                Part* owner = local(q);
                r_off[static_cast<std::size_t>(q)] =
                    owner ? owner->roff : nullptr;
                r_idx[static_cast<std::size_t>(q)] =
                    owner ? owner->ridx : nullptr;
                r_w[static_cast<std::size_t>(q)] = owner ? owner->rw : nullptr;
            }
            Exchange::AllToAllVSpec specs[3] = {
                {s_off.data(), r_off.data(), c_off.data(),
                 static_cast<int>(sizeof(i64))},
                {s_idx.data(), r_idx.data(), c_e.data(),
                 static_cast<int>(sizeof(int))},
                {s_w.data(), r_w.data(), c_e.data(),
                 static_cast<int>(sizeof(i64))},
            };
            ex_.alltoallv_batch(specs, 3);
            prof_.a3_ms += elapsed_ms(t_a3);

            // When n_slabs == 1, (pidx, pw) is dead right after A3! Free it
            // immediately so (fidx, fw) sits directly on arena bottom with ZERO
            // extra copy.
            const auto t_a4 = now();
            if (n_slabs == 1) {
                each_par(
                    [](std::size_t, Part& p) { p.L.arena.restore(p.base); });
            }

            // A4: parallel direct hash-merge across all P GPUs!
            each_par([&](std::size_t i, Part& p) {
                const int q = p.global;
                const std::size_t base_q = static_cast<std::size_t>(q) * S1;
                const i64 s0 = slab_rows[base_q + k];
                const i64 len = slab_rows[base_q + k + 1] - s0;
                const i64 tot = slab_got(q);
                const AggregateBufs& ab = p.L.aggregate;
                std::unique_ptr<GiantTempBlock> pbase_spill;
                i64* p_base = ctl_scratch(p.L.ctl);
                if (P > kScratchValues) {
                    pbase_spill = std::make_unique<GiantTempBlock>(
                        p.L.arena.grow,
                        static_cast<std::size_t>(P) * sizeof(i64), p.s);
                    p_base = reinterpret_cast<i64*>(pbase_spill->p);
                }
                i64* slab_off = ab.mg_scratch;
                int* row_list = ab.clist;
                int* row_list_wide = ab.clist_wide;
                int* giant_list = ab.member_count;

                i64 slab_nnz = 0;
                MergedGiants merged_giants;
                if (len > 0 && tot > 0) {
                    part_slab_bases_kernel<<<1, 1, 0, p.s>>>(p.roff, P, len,
                                                             p_base);
                    CUDA_CHECK_LAST_ERROR(part_slab_bases_kernel);
                    part_reset_merge_ctl_kernel<<<1, 1, 0, p.s>>>(p.L.ctl);
                    CUDA_CHECK_LAST_ERROR(part_reset_merge_ctl_kernel);
                    part_merge_classify_kernel<<<grid_items(len), kBlock, 0,
                                                 p.s>>>(
                        p.roff, P, len, s0, GatherClasses{}, ab.cdeg, row_list,
                        row_list_wide, p.L.ctl);
                    CUDA_CHECK_LAST_ERROR(part_merge_classify_kernel);
                    launch_merge_pass(p, P, len, s0, tot, p_base, row_list,
                                      row_list_wide, giant_list, nullptr,
                                      nullptr, nullptr, ab.cdeg);
                    const Control c1 = read(p);
                    if (c1.gather_giant_count > 0) {
                        merged_giants = prepare_merge_giants(
                            p, P, len, s0, n1, p_base, giant_list,
                            c1.gather_giant_count, ab.cdeg);
                    }
                    KernelCall sc[3];
                    scan_calls(sc, ScanArray<i64, i64>{ab.cdeg + s0}, slab_off,
                               len + 1, p.L.cub, p.L.cub_bytes);
                    launch_calls(sc, 3, p.s);
                    cuda_check(cudaMemcpyAsync(static_cast<char*>(p.pinned) +
                                                   kScratchOffset,
                                               slab_off + len, sizeof(i64),
                                               cudaMemcpyDeviceToHost, p.s),
                               "leiden: slab nnz");
                    sync_stream(p, "leiden: slab nnz sync");
                    std::memcpy(&slab_nnz,
                                static_cast<char*>(p.pinned) + kScratchOffset,
                                sizeof(i64));
                } else if (len > 0) {
                    cuda_check(cudaMemsetAsync(ab.cdeg + s0, 0,
                                               len * sizeof(i64), p.s),
                               "leiden: clear empty slab cdeg");
                }

                int* out_idx = nullptr;
                float* out_w = nullptr;
                if (n_slabs == 1) {
                    const std::size_t f = static_cast<std::size_t>(slab_nnz);
                    p.L.arena.reserve_bottom(2 * align_up(4 * f));
                    p.fidx = p.L.arena.push_bottom<int>(f);
                    p.fw = p.L.arena.push_bottom<float>(f);
                    p.L.arena.reserve_bottom(0);
                    out_idx = p.fidx;
                    out_w = p.fw;
                } else {
                    SlabChunk ch;
                    ch.nnz = slab_nnz;
                    if (slab_nnz > 0) {
                        const std::size_t f =
                            static_cast<std::size_t>(slab_nnz);
                        const std::size_t idx_b = align_up(f * sizeof(int));
                        const std::size_t w_b = align_up(f * sizeof(float));
                        ch.blk = std::make_unique<GiantTempBlock>(
                            p.L.arena.grow, idx_b + w_b, p.s);
                        ch.idx = reinterpret_cast<int*>(ch.blk->p);
                        ch.wt = reinterpret_cast<float*>(ch.blk->p + idx_b);
                        out_idx = ch.idx;
                        out_w = ch.wt;
                    }
                    chunks[i].push_back(std::move(ch));
                }

                if (slab_nnz > 0) {
                    launch_merge_pass(p, P, len, s0, tot, p_base, row_list,
                                      row_list_wide, nullptr, slab_off, out_idx,
                                      out_w, nullptr);
                    if (merged_giants.chunked) {
                        merge_giants_chunked_pass(
                            p, P, len, s0, n1, p_base, giant_list,
                            merged_giants.h_rows, merged_giants.h_lens,
                            slab_off, out_idx, out_w, nullptr);
                    } else if (merged_giants.n_unique > 0) {
                        part_merge_giant_scatter_batch_kernel<<<
                            grid_items(merged_giants.n_unique), kBlock, 0,
                            p.s>>>(
                            merged_giants.uniq_keys, merged_giants.uniq_vals,
                            merged_giants.n_unique, merged_giants.cu_bits,
                            giant_list, merged_giants.g_start, slab_off,
                            out_idx, out_w);
                        CUDA_CHECK_LAST_ERROR(
                            part_merge_giant_scatter_batch_kernel);
                    }
                }
                merged_giants.blk.reset();
                total_f[i] += slab_nnz;
                p.L.arena.release_top();
            });
            prof_.a4_ms += elapsed_ms(t_a4);
        }

        // For n_slabs > 1: parallel concat across all P GPUs.
        if (n_slabs > 1) {
            const auto t_c = now();
            each_par([&](std::size_t i, Part& p) {
                p.L.arena.restore(p.base);
                const std::size_t f = static_cast<std::size_t>(total_f[i]);
                p.L.arena.reserve_bottom(2 * align_up(4 * f));
                p.fidx = p.L.arena.push_bottom<int>(f);
                p.fw = p.L.arena.push_bottom<float>(f);
                p.L.arena.reserve_bottom(0);
                i64 off = 0;
                for (SlabChunk& ch : chunks[i]) {
                    if (ch.nnz > 0) {
                        cuda_check(
                            cudaMemcpyAsync(p.fidx + off, ch.idx,
                                            ch.nnz * sizeof(int),
                                            cudaMemcpyDeviceToDevice, p.s),
                            "leiden: concat slab idx");
                        cuda_check(
                            cudaMemcpyAsync(p.fw + off, ch.wt,
                                            ch.nnz * sizeof(float),
                                            cudaMemcpyDeviceToDevice, p.s),
                            "leiden: concat slab wt");
                        off += ch.nnz;
                    }
                    ch.blk.reset();
                }
            });
            prof_.a4_ms += elapsed_ms(t_c);
        }

        for (std::size_t i = 0; i < parts_.size(); ++i)
            parts_[i].f = total_f[i];
        F_next = all_values([](Part& p) { return p.f; });
        nnz1_out = 0;
        for (i64 x : F_next) nnz1_out += x;
        prof_.agg_ms += elapsed_ms(t_agg0);
    }

    struct MergedGiants {
        std::unique_ptr<GiantTempBlock> blk;
        const u64* uniq_keys = nullptr;
        const i64* uniq_vals = nullptr;
        const int* g_start = nullptr;
        int n_unique = 0;
        int cu_bits = 0;
        bool chunked = false;
        std::vector<int> h_rows;
        std::vector<i64> h_lens;
    };

    // Launches the warp, wide-warp, and block direct-merge kernels for a slab.
    void launch_merge_pass(Part& p, int P, i64 slab_len, i64 s0, i64 tot,
                           const i64* p_base, int* row_list,
                           const int* row_list_wide, int* giant_list,
                           const i64* out_off, int* out_idx, float* out_w,
                           i64* cdeg_out) {
        const GatherClasses gc{};
        part_merge_warp_kernel<kAggWarpSlots, kWarpsPerBlock>
            <<<grid_occ(part_merge_warp_kernel<kAggWarpSlots, kWarpsPerBlock>,
                        slab_len, kWarpsPerBlock),
               kBlock, 0, p.s>>>(p.roff, p_base, P, slab_len, s0, p.ridx, p.rw,
                                 row_list, static_cast<int>(kGatherWarp),
                                 out_off, out_idx, out_w, cdeg_out, p.L.ctl);
        CUDA_CHECK_LAST_ERROR(part_merge_warp_kernel);
        if (gc.wide > gc.warp && tot > gc.warp) {
            part_merge_warp_kernel<kAggWideSlots, kAggWideWarps>
                <<<grid_occ(
                       part_merge_warp_kernel<kAggWideSlots, kAggWideWarps>,
                       slab_len, kAggWideWarps, kAggWideWarps * kWarp),
                   kAggWideWarps * kWarp, 0, p.s>>>(
                    p.roff, p_base, P, slab_len, s0, p.ridx, p.rw,
                    row_list_wide, static_cast<int>(kGatherWide), out_off,
                    out_idx, out_w, cdeg_out, p.L.ctl);
            CUDA_CHECK_LAST_ERROR(part_merge_warp_kernel);
        }
        const i64 small_hi =
            std::min<i64>(kAggSmallWindow, static_cast<i64>(gc.block));
        if (tot > gc.wide) {
            const std::size_t small_smem =
                kAggSmallSlots * (sizeof(u64) + sizeof(int));
            const unsigned gs = static_cast<unsigned>(grid_occ(
                part_merge_block_kernel, slab_len, 1, kBlock, small_smem));
            part_merge_block_kernel<<<gs, kBlock, small_smem, p.s>>>(
                p.roff, p_base, P, slab_len, s0, p.ridx, p.rw, row_list,
                nullptr, gc, out_off, out_idx, out_w, cdeg_out, p.L.ctl,
                kAggSmallSlots, i64{0}, small_hi);
            CUDA_CHECK_LAST_ERROR(part_merge_block_kernel);
        }
        if (tot > small_hi) {
            part_merge_smem_optin();
            const unsigned gb = static_cast<unsigned>(grid_occ(
                part_merge_block_kernel, slab_len, 1, kBlock, kAggBlockSmem));
            part_merge_block_kernel<<<gb, kBlock, kAggBlockSmem, p.s>>>(
                p.roff, p_base, P, slab_len, s0, p.ridx, p.rw, row_list,
                giant_list, gc, out_off, out_idx, out_w, cdeg_out, p.L.ctl,
                kAggBlockSlots, small_hi + 1, i64{LLONG_MAX});
            CUDA_CHECK_LAST_ERROR(part_merge_block_kernel);
        }
    }

    // Bounded chunk/window CUB sort + reduce-by-key for giant rows in a slab.
    // Peak scratch is strictly bounded to kAggGiantChunkWin items (< INT_MAX,
    // ~128 MiB) even when a single giant row has > INT_MAX received entries.
    void merge_giants_chunked_pass(Part& p, int P, i64 slab_len, i64 s0, i64 n1,
                                   const i64* p_base, const int* giant_list,
                                   const std::vector<int>& h_rows,
                                   const std::vector<i64>& h_lens,
                                   const i64* slab_off, int* out_idx,
                                   float* out_w, i64* cdeg_out) {
        const int n_giant = static_cast<int>(h_lens.size());
        if (n_giant <= 0) return;
        int cu_bits = 1;
        while ((1ll << cu_bits) < std::max<i64>(2, n1)) ++cu_bits;

        int g0 = 0;
        while (g0 < n_giant) {
            const i64 len0 = h_lens[static_cast<std::size_t>(g0)];
            const bool oversized = (len0 > kAggGiantChunkWin);
            int g1 = g0;
            i64 M_chunk = 0;
            if (oversized) {
                g1 = g0 + 1;
                M_chunk = len0;
            } else {
                while (g1 < n_giant) {
                    const i64 lm = h_lens[static_cast<std::size_t>(g1)];
                    if (g1 > g0 && M_chunk + lm > kAggGiantChunkWin) break;
                    M_chunk += lm;
                    ++g1;
                }
            }
            const int G = g1 - g0;
            if (M_chunk <= 0) {
                g0 = g1;
                continue;
            }
            if (!oversized) {
                int g_bits = 1;
                while ((1ll << g_bits) < std::max<i64>(2, static_cast<i64>(G)))
                    ++g_bits;
                const int items = cub_items(M_chunk, "giant merge chunk");
                const int key_bits = std::min(64, cu_bits + g_bits);
                std::size_t cub_need = 0, tb = 0;
                cub::DoubleBuffer<u64> dk(nullptr, nullptr);
                cub::DoubleBuffer<i64> dv(nullptr, nullptr);
                cuda_check(cub::DeviceRadixSort::SortPairs(
                               nullptr, tb, dk, dv, items, 0, key_bits, p.s),
                           "leiden: giant merge chunk sort query");
                cub_need = std::max(cub_need, tb);
                tb = 0;
                cuda_check(
                    cub::DeviceReduce::ReduceByKey(
                        nullptr, tb, static_cast<u64*>(nullptr),
                        static_cast<u64*>(nullptr), static_cast<i64*>(nullptr),
                        static_cast<i64*>(nullptr), static_cast<int*>(nullptr),
                        AggI64Sum{}, items, p.s),
                    "leiden: giant merge chunk reduce query");
                cub_need = std::max(cub_need, tb);

                std::vector<i64> h_off(static_cast<std::size_t>(G) + 1, 0);
                for (int g = 0; g < G; ++g)
                    h_off[static_cast<std::size_t>(g + 1)] =
                        h_off[static_cast<std::size_t>(g)] +
                        h_lens[static_cast<std::size_t>(g0 + g)];

                Carver cv;
                auto carve = [&](Carver& c) {
                    struct Buf {
                        i64* g_off;
                        u64* ka;
                        u64* kb;
                        i64* va;
                        i64* vb;
                        int* g_start;
                        int* g_end;
                        int* nu;
                        char* tmp;
                    } b{};
                    b.g_off = c.take<i64>(static_cast<std::size_t>(G) + 1);
                    b.ka = c.take<u64>(static_cast<std::size_t>(M_chunk));
                    b.kb = c.take<u64>(static_cast<std::size_t>(M_chunk));
                    b.va = c.take<i64>(static_cast<std::size_t>(M_chunk));
                    b.vb = c.take<i64>(static_cast<std::size_t>(M_chunk));
                    b.g_start = c.take<int>(static_cast<std::size_t>(G));
                    b.g_end = c.take<int>(static_cast<std::size_t>(G));
                    b.nu = c.take<int>(1);
                    b.tmp = c.bytes(cub_need);
                    return b;
                };
                carve(cv);
                GiantTempBlock blk(p.L.arena.grow, cv.used(), p.s);
                Carver c2{blk.p, 0};
                auto b = carve(c2);
                cuda_check(cudaMemcpyAsync(b.g_off, h_off.data(),
                                           h_off.size() * sizeof(i64),
                                           cudaMemcpyHostToDevice, p.s),
                           "leiden: giant merge chunk off");
                part_merge_giant_extract_batch_kernel<<<grid_items(M_chunk),
                                                        kBlock, 0, p.s>>>(
                    p.roff, p_base, P, slab_len, p.ridx, p.rw, giant_list + g0,
                    b.g_off, G, M_chunk, cu_bits, b.ka, b.va);
                CUDA_CHECK_LAST_ERROR(part_merge_giant_extract_batch_kernel);
                cub::DoubleBuffer<u64> d_keys(b.ka, b.kb);
                cub::DoubleBuffer<i64> d_vals(b.va, b.vb);
                tb = cub_need;
                cuda_check(
                    cub::DeviceRadixSort::SortPairs(b.tmp, tb, d_keys, d_vals,
                                                    items, 0, key_bits, p.s),
                    "leiden: giant merge chunk sort");
                tb = cub_need;
                cuda_check(cub::DeviceReduce::ReduceByKey(
                               b.tmp, tb, d_keys.Current(), d_keys.Alternate(),
                               d_vals.Current(), d_vals.Alternate(), b.nu,
                               AggI64Sum{}, items, p.s),
                           "leiden: giant merge chunk reduce");
                int n_unique = 0;
                cuda_check(cudaMemcpyAsync(
                               static_cast<char*>(p.pinned) + kScratchOffset,
                               b.nu, sizeof(int), cudaMemcpyDeviceToHost, p.s),
                           "leiden: giant merge chunk count");
                sync_stream(p, "leiden: giant merge chunk count sync");
                std::memcpy(&n_unique,
                            static_cast<char*>(p.pinned) + kScratchOffset,
                            sizeof(int));
                cuda_check(cudaMemsetAsync(
                               b.g_start, 0,
                               static_cast<std::size_t>(G) * sizeof(int), p.s),
                           "leiden: giant merge chunk clear start");
                cuda_check(cudaMemsetAsync(
                               b.g_end, 0,
                               static_cast<std::size_t>(G) * sizeof(int), p.s),
                           "leiden: giant merge chunk clear end");
                if (n_unique > 0) {
                    agg_giant_runs_kernel<<<grid_items(n_unique), kBlock, 0,
                                            p.s>>>(d_keys.Alternate(), n_unique,
                                                   cu_bits, b.g_start, b.g_end);
                    CUDA_CHECK_LAST_ERROR(agg_giant_runs_kernel);
                }
                if (cdeg_out) {
                    part_merge_giant_cdeg_kernel<<<grid_items(G), kBlock, 0,
                                                   p.s>>>(
                        giant_list + g0, b.g_start, b.g_end, G, s0, cdeg_out);
                    CUDA_CHECK_LAST_ERROR(part_merge_giant_cdeg_kernel);
                }
                if (out_idx && n_unique > 0) {
                    part_merge_giant_scatter_batch_kernel<<<
                        grid_items(n_unique), kBlock, 0, p.s>>>(
                        d_keys.Alternate(), d_vals.Alternate(), n_unique,
                        cu_bits, giant_list + g0, b.g_start, slab_off, out_idx,
                        out_w);
                    CUDA_CHECK_LAST_ERROR(
                        part_merge_giant_scatter_batch_kernel);
                }
                blk.release();
            } else {
                // Single oversized giant row (> kAggGiantChunkWin entries):
                // partition output keys into windows of size W_buf / 2.
                const int row_i = h_rows[static_cast<std::size_t>(g0)];
                const i64 W_buf = kAggGiantChunkWin;
                const i64 key_step = W_buf / 2;
                const int w_items = cub_items(W_buf, "giant merge window");
                std::size_t cub_need = 0, tb = 0;
                cub::DoubleBuffer<u64> dk(nullptr, nullptr);
                cub::DoubleBuffer<i64> dv(nullptr, nullptr);
                cuda_check(cub::DeviceRadixSort::SortPairs(
                               nullptr, tb, dk, dv, w_items, 0, cu_bits, p.s),
                           "leiden: giant merge window sort query");
                cub_need = std::max(cub_need, tb);
                tb = 0;
                cuda_check(
                    cub::DeviceReduce::ReduceByKey(
                        nullptr, tb, static_cast<u64*>(nullptr),
                        static_cast<u64*>(nullptr), static_cast<i64*>(nullptr),
                        static_cast<i64*>(nullptr), static_cast<int*>(nullptr),
                        AggI64Sum{}, w_items, p.s),
                    "leiden: giant merge window reduce query");
                cub_need = std::max(cub_need, tb);

                Carver cv;
                auto carve = [&](Carver& c) {
                    struct Buf {
                        u64* ka;
                        u64* kb;
                        i64* va;
                        i64* vb;
                        int* kept;
                        char* tmp;
                    } b{};
                    b.ka = c.take<u64>(static_cast<std::size_t>(W_buf));
                    b.kb = c.take<u64>(static_cast<std::size_t>(W_buf));
                    b.va = c.take<i64>(static_cast<std::size_t>(W_buf));
                    b.vb = c.take<i64>(static_cast<std::size_t>(W_buf));
                    b.kept = c.take<int>(2);
                    b.tmp = c.bytes(cub_need);
                    return b;
                };
                carve(cv);
                GiantTempBlock blk(p.L.arena.grow, cv.used(), p.s);
                Carver c2{blk.p, 0};
                auto b = carve(c2);

                i64 out_written = 0;
                for (i64 cu_lo_64 = 0; cu_lo_64 < n1; cu_lo_64 += key_step) {
                    const int cu_lo = static_cast<int>(cu_lo_64);
                    const int cu_hi =
                        static_cast<int>(std::min(n1, cu_lo_64 + key_step));
                    int n_acc = 0;
                    u64* acc_k = b.ka;
                    i64* acc_v = b.va;
                    u64* alt_k = b.kb;
                    i64* alt_v = b.vb;

                    i64 e_lo = 0;
                    while (e_lo < M_chunk) {
                        const i64 space = W_buf - n_acc;
                        const i64 e_hi = std::min(M_chunk, e_lo + space);
                        cuda_check(
                            cudaMemsetAsync(&b.kept[0], 0, sizeof(int), p.s),
                            "leiden: giant merge kept clear");
                        part_merge_giant_extract_window_kernel<<<
                            grid_items(e_hi - e_lo), kBlock, 0, p.s>>>(
                            p.roff, p_base, P, slab_len, p.ridx, p.rw, row_i,
                            e_lo, e_hi, cu_lo, cu_hi, acc_k + n_acc,
                            acc_v + n_acc, &b.kept[0]);
                        CUDA_CHECK_LAST_ERROR(
                            part_merge_giant_extract_window_kernel);
                        int k_kept = 0;
                        cuda_check(
                            cudaMemcpyAsync(
                                static_cast<char*>(p.pinned) + kScratchOffset,
                                &b.kept[0], sizeof(int), cudaMemcpyDeviceToHost,
                                p.s),
                            "leiden: giant merge kept read");
                        sync_stream(p, "leiden: giant merge kept sync");
                        std::memcpy(
                            &k_kept,
                            static_cast<char*>(p.pinned) + kScratchOffset,
                            sizeof(int));
                        if (k_kept > 0) {
                            const int total = n_acc + k_kept;
                            cub::DoubleBuffer<u64> d_keys(acc_k, alt_k);
                            cub::DoubleBuffer<i64> d_vals(acc_v, alt_v);
                            tb = cub_need;
                            cuda_check(cub::DeviceRadixSort::SortPairs(
                                           b.tmp, tb, d_keys, d_vals, total, 0,
                                           cu_bits, p.s),
                                       "leiden: giant merge window sort");
                            tb = cub_need;
                            cuda_check(cub::DeviceReduce::ReduceByKey(
                                           b.tmp, tb, d_keys.Current(),
                                           d_keys.Alternate(), d_vals.Current(),
                                           d_vals.Alternate(), &b.kept[1],
                                           AggI64Sum{}, total, p.s),
                                       "leiden: giant merge window reduce");
                            int n_unique = 0;
                            cuda_check(
                                cudaMemcpyAsync(static_cast<char*>(p.pinned) +
                                                    kScratchOffset,
                                                &b.kept[1], sizeof(int),
                                                cudaMemcpyDeviceToHost, p.s),
                                "leiden: giant merge window count");
                            sync_stream(
                                p, "leiden: giant merge window count sync");
                            std::memcpy(
                                &n_unique,
                                static_cast<char*>(p.pinned) + kScratchOffset,
                                sizeof(int));
                            n_acc = n_unique;
                            acc_k = d_keys.Alternate();
                            acc_v = d_vals.Alternate();
                            alt_k = d_keys.Current();
                            alt_v = d_vals.Current();
                        }
                        e_lo = e_hi;
                    }
                    if (n_acc > 0) {
                        if (out_idx) {
                            part_merge_giant_scatter_window_kernel<<<
                                grid_items(n_acc), kBlock, 0, p.s>>>(
                                acc_k, acc_v, n_acc, row_i, out_written,
                                slab_off, out_idx, out_w);
                            CUDA_CHECK_LAST_ERROR(
                                part_merge_giant_scatter_window_kernel);
                        }
                        out_written += n_acc;
                    }
                }
                if (cdeg_out) {
                    cuda_check(cudaMemcpyAsync(&cdeg_out[s0 + row_i],
                                               &out_written, sizeof(i64),
                                               cudaMemcpyHostToDevice, p.s),
                               "leiden: giant merge window cdeg");
                }
                blk.release();
            }
            g0 = g1;
        }
    }

    // Batched CUB sort + reduce-by-key for giant rows in a slab: single batch
    // when small and not in low_memory, else bounded chunk/window streaming.
    MergedGiants prepare_merge_giants(Part& p, int P, i64 slab_len, i64 s0,
                                      i64 n1, const i64* p_base,
                                      const int* giant_list, int G,
                                      i64* cdeg_out) {
        MergedGiants out;
        if (G <= 0) return out;
        int cu_bits = 1;
        while ((1ll << cu_bits) < std::max<i64>(2, n1)) ++cu_bits;
        int g_bits = 1;
        while ((1ll << g_bits) < std::max<i64>(2, static_cast<i64>(G)))
            ++g_bits;
        out.cu_bits = cu_bits;

        // Compute per-giant lengths + exclusive prefix sum g_off[0..G].
        Carver mcv;
        auto carve_meta = [&](Carver& c) {
            struct M {
                i64* g_len;
                i64* g_off;
            } m{};
            m.g_len = c.take<i64>(static_cast<std::size_t>(G) + 1);
            m.g_off = c.take<i64>(static_cast<std::size_t>(G) + 1);
            return m;
        };
        carve_meta(mcv);
        GiantTempBlock meta_blk(p.L.arena.grow, mcv.used(), p.s);
        Carver mc2{meta_blk.p, 0};
        auto meta = carve_meta(mc2);

        part_merge_giant_lens_kernel<<<grid_items(G), kBlock, 0, p.s>>>(
            p.roff, P, slab_len, giant_list, G, meta.g_len);
        CUDA_CHECK_LAST_ERROR(part_merge_giant_lens_kernel);
        KernelCall sc[3];
        scan_calls(sc, ScanArray<i64, i64>{meta.g_len}, meta.g_off, G + 1,
                   p.L.cub, p.L.cub_bytes);
        launch_calls(sc, 3, p.s);
        i64 M = 0;
        cuda_check(
            cudaMemcpyAsync(static_cast<char*>(p.pinned) + kScratchOffset,
                            meta.g_off + G, sizeof(i64), cudaMemcpyDeviceToHost,
                            p.s),
            "leiden: giant merge total");
        sync_stream(p, "leiden: giant merge total sync");
        std::memcpy(&M, static_cast<char*>(p.pinned) + kScratchOffset,
                    sizeof(i64));
        if (M <= 0) {
            meta_blk.release();
            return out;
        }

        if (dp_.low_memory || M > kAggGiantChunkWin) {
            out.chunked = true;
            out.h_rows.resize(static_cast<std::size_t>(G));
            out.h_lens.resize(static_cast<std::size_t>(G));
            cuda_check(
                cudaMemcpyAsync(out.h_rows.data(), giant_list,
                                static_cast<std::size_t>(G) * sizeof(int),
                                cudaMemcpyDeviceToHost, p.s),
                "leiden: giant merge rows copy");
            cuda_check(
                cudaMemcpyAsync(out.h_lens.data(), meta.g_len,
                                static_cast<std::size_t>(G) * sizeof(i64),
                                cudaMemcpyDeviceToHost, p.s),
                "leiden: giant merge lens copy");
            sync_stream(p, "leiden: giant merge meta sync");
            meta_blk.release();
            merge_giants_chunked_pass(p, P, slab_len, s0, n1, p_base,
                                      giant_list, out.h_rows, out.h_lens,
                                      nullptr, nullptr, nullptr, cdeg_out);
            return out;
        }

        const int items = cub_items(M, "giant merge");
        const int key_bits = std::min(64, cu_bits + g_bits);
        std::size_t cub_need = 0, tb = 0;
        cub::DoubleBuffer<u64> dk(nullptr, nullptr);
        cub::DoubleBuffer<i64> dv(nullptr, nullptr);
        cuda_check(cub::DeviceRadixSort::SortPairs(nullptr, tb, dk, dv, items,
                                                   0, key_bits, p.s),
                   "leiden: giant merge sort query");
        cub_need = std::max(cub_need, tb);
        tb = 0;
        cuda_check(cub::DeviceReduce::ReduceByKey(
                       nullptr, tb, static_cast<u64*>(nullptr),
                       static_cast<u64*>(nullptr), static_cast<i64*>(nullptr),
                       static_cast<i64*>(nullptr), static_cast<int*>(nullptr),
                       AggI64Sum{}, items, p.s),
                   "leiden: giant merge reduce query");
        cub_need = std::max(cub_need, tb);

        Carver cv;
        auto carve = [&](Carver& c) {
            struct Buf {
                u64* ka;
                u64* kb;
                i64* va;
                i64* vb;
                int* g_start;
                int* g_end;
                int* nu;
                char* tmp;
            } b{};
            b.ka = c.take<u64>(static_cast<std::size_t>(M));
            b.kb = c.take<u64>(static_cast<std::size_t>(M));
            b.va = c.take<i64>(static_cast<std::size_t>(M));
            b.vb = c.take<i64>(static_cast<std::size_t>(M));
            b.g_start = c.take<int>(static_cast<std::size_t>(G));
            b.g_end = c.take<int>(static_cast<std::size_t>(G));
            b.nu = c.take<int>(1);
            b.tmp = c.bytes(cub_need);
            return b;
        };
        carve(cv);
        out.blk =
            std::make_unique<GiantTempBlock>(p.L.arena.grow, cv.used(), p.s);
        Carver c2{out.blk->p, 0};
        auto b = carve(c2);

        part_merge_giant_extract_batch_kernel<<<grid_items(M), kBlock, 0,
                                                p.s>>>(
            p.roff, p_base, P, slab_len, p.ridx, p.rw, giant_list, meta.g_off,
            G, M, cu_bits, b.ka, b.va);
        CUDA_CHECK_LAST_ERROR(part_merge_giant_extract_batch_kernel);
        cub::DoubleBuffer<u64> d_keys(b.ka, b.kb);
        cub::DoubleBuffer<i64> d_vals(b.va, b.vb);
        tb = cub_need;
        cuda_check(cub::DeviceRadixSort::SortPairs(b.tmp, tb, d_keys, d_vals,
                                                   items, 0, key_bits, p.s),
                   "leiden: giant merge sort");
        tb = cub_need;
        cuda_check(cub::DeviceReduce::ReduceByKey(
                       b.tmp, tb, d_keys.Current(), d_keys.Alternate(),
                       d_vals.Current(), d_vals.Alternate(), b.nu, AggI64Sum{},
                       items, p.s),
                   "leiden: giant merge reduce");
        int n_unique = 0;
        cuda_check(
            cudaMemcpyAsync(static_cast<char*>(p.pinned) + kScratchOffset, b.nu,
                            sizeof(int), cudaMemcpyDeviceToHost, p.s),
            "leiden: giant merge count");
        sync_stream(p, "leiden: giant merge count sync");
        std::memcpy(&n_unique, static_cast<char*>(p.pinned) + kScratchOffset,
                    sizeof(int));

        cuda_check(
            cudaMemsetAsync(b.g_start, 0,
                            static_cast<std::size_t>(G) * sizeof(int), p.s),
            "leiden: giant merge clear start");
        cuda_check(
            cudaMemsetAsync(b.g_end, 0,
                            static_cast<std::size_t>(G) * sizeof(int), p.s),
            "leiden: giant merge clear end");
        if (n_unique > 0) {
            agg_giant_runs_kernel<<<grid_items(n_unique), kBlock, 0, p.s>>>(
                d_keys.Alternate(), n_unique, cu_bits, b.g_start, b.g_end);
            CUDA_CHECK_LAST_ERROR(agg_giant_runs_kernel);
        }
        part_merge_giant_cdeg_kernel<<<grid_items(G), kBlock, 0, p.s>>>(
            giant_list, b.g_start, b.g_end, G, s0, cdeg_out);
        CUDA_CHECK_LAST_ERROR(part_merge_giant_cdeg_kernel);

        out.uniq_keys = d_keys.Alternate();
        out.uniq_vals = d_vals.Alternate();
        out.g_start = b.g_start;
        out.n_unique = n_unique;
        return out;
    }

    // CC_SPLIT at frame `f` on replicated partition `arr[i]`: each partition's
    // forest of its owned rows [v0, v1), tree-reduced in ceil(log2(P)) parallel
    // rounds onto root, relabelled and broadcast; returns number of pieces.
    i64 cc_split(const DistFrame& f, const std::vector<int*>& arr) {
        const auto t_cc0 = now();
        const i64 n = f.n;
        each_par([&](std::size_t i, Part& p) {
            const i64 v0 = f.bounds[static_cast<std::size_t>(p.global)];
            const i64 v1 = f.bounds[static_cast<std::size_t>(p.global + 1)];
            cc_forest(f.g[i].indptr, f.g[i].indices, f.g[i].runtime_w(), arr[i],
                      n, p.L.final_, p.s, f.g[i].nnz, f.g[i].heavy_rows > 0, v0,
                      v1);
        });
        const int P = ex_.parts();
        if (P > 1 && n > 0) {
            std::vector<const void*> forest_send(parts_.size());
            std::vector<void*> forest_recv(parts_.size());
            for (std::size_t i = 0; i < parts_.size(); ++i) {
                forest_send[i] = parts_[i].L.final_.parent;
                forest_recv[i] = parts_[i].L.final_.keys_in;
            }
            const i64 bytes = n * static_cast<i64>(sizeof(int));
            for (int stride = 1; stride < P; stride <<= 1) {
                std::vector<Exchange::PairCopy> pairs;
                for (int dst = 0; dst < P; dst += 2 * stride) {
                    const int src = dst + stride;
                    if (src < P) pairs.push_back({src, dst});
                }
                ex_.send_recv_pairs(
                    pairs.data(), static_cast<int>(pairs.size()),
                    forest_send.data(), forest_recv.data(), bytes);
                each_par([&](std::size_t, Part& p) {
                    const int r = p.global;
                    if ((r % (2 * stride)) == 0 && r + stride < P) {
                        cc_merge_kernel<<<grid_items(n), kBlock, 0, p.s>>>(
                            reinterpret_cast<const int*>(p.L.final_.keys_in), n,
                            p.L.final_.parent);
                        CUDA_CHECK_LAST_ERROR(cc_merge_kernel);
                    }
                });
            }
        }
        i64 pieces = 0;
        if (root_) {
            Part& r = *root_;
            use(r);
            const std::size_t root_idx = [&]() {
                for (std::size_t i = 0; i < parts_.size(); ++i)
                    if (&parts_[i] == root_) return i;
                return std::size_t{0};
            }();
            const FinalBufs& fb = r.L.final_;
            cc_relabel(arr[root_idx], n, fb, r.L.cub, r.L.cub_bytes, r.L.ctl,
                       r.s, /*flatten=*/true);
            pieces = read(r).n_components;
        }
        std::vector<void*> dst(parts_.size());
        for (std::size_t i = 0; i < parts_.size(); ++i) dst[i] = arr[i];
        ex_.bcast(0, dst.data(), n * static_cast<i64>(sizeof(int)));
        prof_.cc_ms += elapsed_ms(t_cc0);
        return from_root(pieces);
    }

    // Q of P0 (C communities): L_hat summed over each partition's owned rows
    // [v0, v1), volumes computed once on root from replicated (khat, P0),
    // fp64 TREE1024 on root, broadcast via from_root.
    double quality(i64 C) {
        const auto t_q0 = now();
        each_par([&](std::size_t, Part& p) {
            quality_rows(p.g0.indptr, p.g0.indices, p.g0.runtime_w(), p.g0.khat,
                         p.L.persist.P0, n_, 1, C, p.L.final_, p.L.ctl, p.s,
                         p.g0.nnz, p.g0.heavy_rows > 0, p.v0, p.v1,
                         /*accum_k=*/false);
        });
        std::vector<std::vector<i64>> lh;
        read_values(1, [](Part& p) { return &p.L.ctl->l_hat[0]; }, lh);
        std::size_t idx = 0;
        const i64 L = sum_values([&](Part&) { return lh[idx++][0]; });
        u64 q_bits = 0;
        if (root_) {
            Part& r = *root_;
            use(r);
            drv_set_i64_kernel<<<1, 1, 0, r.s>>>(&r.L.ctl->l_hat[0], L);
            CUDA_CHECK_LAST_ERROR(drv_set_i64_kernel);
            quality_volumes(r.g0.khat, r.L.persist.P0, n_, C, r.L.final_,
                            r.L.ctl, r.s);
            quality_tree(C, 1, r.q.two_m_hat, gamma_, r.L.final_, r.L.ctl, r.s);
            const double q = read(r).q[0];
            std::memcpy(&q_bits, &q, sizeof(double));
        }
        const u64 bcast_bits =
            static_cast<u64>(from_root(static_cast<i64>(q_bits)));
        double q_out = 0.0;
        std::memcpy(&q_out, &bcast_bits, sizeof(double));
        prof_.quality_ms += elapsed_ms(t_q0);
        return q_out;
    }
};

}  // namespace leiden

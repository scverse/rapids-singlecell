#pragma once

// Finalize: F1 cc_hook (lock-free atomic union-find over intra-community
// counted edges), F2 cc_flatten (root = component minimum, then COMPACT), F3
// quality_rows (exact L_hat, K_hat), F4 quality_tree (TREE1024 sum and Q), F5
// size-ordered labels.

#include <cub/block/block_scan.cuh>
#include <cuda/atomic>

#include "arena.cuh"

namespace leiden {

using namespace nb::literals;

// Device-scope relaxed atomic accessors for the union-find parent array.
// Every concurrent read, write, and CAS on `parent` uses device-scope atomics
// so there are no CUDA C++ memory-model data races.
__device__ __forceinline__ int cc_load(int* parent, int x) {
    return cuda::atomic_ref<int, cuda::thread_scope_device>(parent[x]).load(
        cuda::memory_order_relaxed);
}

__device__ __forceinline__ void cc_store(int* parent, int x, int val) {
    cuda::atomic_ref<int, cuda::thread_scope_device>(parent[x]).store(
        val, cuda::memory_order_relaxed);
}

__device__ __forceinline__ bool cc_cas(int* parent, int x, int& expected,
                                       int desired) {
    return cuda::atomic_ref<int, cuda::thread_scope_device>(parent[x])
        .compare_exchange_strong(expected, desired, cuda::memory_order_relaxed);
}

// Root lookup with atomic path halving. parent[x] <= x is non-increasing, and
// CAS only shortens x -> p -> gp to x -> gp while parent[x] is still p.
__device__ __forceinline__ int cc_find(int x, int* parent) {
    int p = cc_load(parent, x);
    while (p != x) {
        const int gp = cc_load(parent, p);
        if (gp == p) return p;
        int expected = p;
        cc_cas(parent, x, expected, gp);
        x = gp;
        p = cc_load(parent, x);
    }
    return x;
}

// Lock-free union by minimum vertex id. Only roots are linked (CAS on
// parent[hi] from hi to lo < hi), so non-root links are never detached and
// every failed CAS strictly lowers ra + rb until the trees merge.
__device__ __forceinline__ void cc_union(int a, int b, int* parent) {
    int ra = cc_find(a, parent);
    int rb = cc_find(b, parent);
    while (ra != rb) {
        if (ra < rb) {
            int expected = rb;
            if (cc_cas(parent, rb, expected, ra)) return;
            rb = cc_find(expected, parent);
        } else {
            int expected = ra;
            if (cc_cas(parent, ra, expected, rb)) return;
            ra = cc_find(expected, parent);
        }
    }
}

__global__ void cc_init_kernel(i64 n, int* __restrict__ parent) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride)
        parent[v] = static_cast<int>(v);
}

// Shared warp-chunk hook step for cc_hook_kernel and cc_hook_heavy_kernel:
// every counted intra-community edge is hooked once from its larger endpoint.
// Per 32-entry chunk the minimum mn of the representatives takes every other
// one r by CAS (mn < r keeps parent[x] <= x), else union.
__device__ __forceinline__ void cc_hook_warp_chunk(
    const int* __restrict__ indices, RuntimeEdgeW w, const int* __restrict__ P,
    i64 v, int pv, i64 j0, i64 bound, int lane, int* parent) {
    const i64 j = j0 + lane;
    int u = -1;
    if (j < bound) {
        const int x = __ldcs(&indices[j]);
        if (x < v && P[x] == pv && w.cs(j) > 0) u = x;
    }
    const unsigned any = __ballot_sync(kFullMask, u >= 0);
    if (!any) return;  // warp-uniform
    const int vrep = cc_find(static_cast<int>(v), parent);
    const int rep = u >= 0 ? cc_find(u, parent) : INT_MAX;
    const int mn = warp_min(rep < vrep ? rep : vrep);
    const unsigned grp = __match_any_sync(kFullMask, rep);
    if (u >= 0 && rep != mn && lane == __ffs(grp) - 1) {
        int expected = rep;
        if (!cc_cas(parent, rep, expected, mn)) cc_union(expected, mn, parent);
    }
    if (lane == 0 && vrep != mn) {
        int expected = vrep;
        if (!cc_cas(parent, vrep, expected, mn)) cc_union(expected, mn, parent);
    }
}

// Warp per row: hooks light rows (or all rows when !split_heavy).
__global__ void cc_hook_kernel(const i64* __restrict__ indptr,
                               const int* __restrict__ indices, RuntimeEdgeW w,
                               const int* __restrict__ P, i64 n,
                               bool split_heavy, int* parent) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 v = warp0; v < n; v += nwarps) {
        const i64 b = indptr[v], e = indptr[v + 1];
        if (split_heavy && e - b > kHeavyRowDeg) continue;
        const int pv = P[v];
        for (i64 j0 = b; j0 < e; j0 += kWarp)
            cc_hook_warp_chunk(indices, w, P, v, pv, j0, e, lane, parent);
    }
}

__global__ void cc_hook_heavy_kernel(const i64* __restrict__ indptr,
                                     const int* __restrict__ indices,
                                     RuntimeEdgeW w, const int* __restrict__ P,
                                     i64 n, i64 nnz, int* parent) {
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
                     j0 += blockDim.x)
                    cc_hook_warp_chunk(indices, w, P, v, pv, j0, se, lane,
                                       parent);
            });
    }
}

// flags[v] = 1 iff v is a root (its component's minimum id), flags[n] = 0.
__global__ void cc_flatten_kernel(i64 n, int* parent, int* __restrict__ flags) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        const int vi = static_cast<int>(v);
        const int r = cc_find(vi, parent);
        if (r != cc_load(parent, vi)) cc_store(parent, vi, r);
        flags[v] = r == vi ? 1 : 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) flags[n] = 0;
}

__global__ void cc_relabel_kernel(i64 n, const int* __restrict__ parent,
                                  const int* __restrict__ rank,
                                  int* __restrict__ P, Control* ctl) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride)
        P[v] = rank[parent[v]];
    if (blockIdx.x == 0 && threadIdx.x == 0) ctl->n_components = rank[n];
}

// CC_SPLIT: P <- COMPACT(component minimum).
inline void run_cc_split(const i64* indptr, const int* indices, RuntimeEdgeW w,
                         int* P, i64 n, const FinalBufs& fb, void* cub,
                         std::size_t cub_bytes, Control* ctl, cudaStream_t s,
                         i64 nnz = 0, bool has_heavy = false) {
    if (n == 0) {
        cuda_check(cudaMemsetAsync(&ctl->n_components, 0, sizeof(i64), s),
                   "leiden: cc empty");
        return;
    }
    const unsigned gi = grid_items(n);
    cc_init_kernel<<<gi, kBlock, 0, s>>>(n, fb.parent);
    CUDA_CHECK_LAST_ERROR(cc_init_kernel);
    const bool split_heavy = has_heavy && nnz > kHeavyRowDeg;
    cc_hook_kernel<<<grid_rows(n), kBlock, 0, s>>>(indptr, indices, w, P, n,
                                                   split_heavy, fb.parent);
    CUDA_CHECK_LAST_ERROR(cc_hook_kernel);
    if (split_heavy) {
        const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
        cc_hook_heavy_kernel<<<grid_occ(cc_hook_heavy_kernel, ntiles, 1),
                               kBlock, 0, s>>>(indptr, indices, w, P, n, nnz,
                                               fb.parent);
        CUDA_CHECK_LAST_ERROR(cc_hook_heavy_kernel);
    }
    cc_flatten_kernel<<<gi, kBlock, 0, s>>>(n, fb.parent, fb.flags);
    CUDA_CHECK_LAST_ERROR(cc_flatten_kernel);
    std::size_t tb = cub_bytes;
    cuda_check(cub::DeviceScan::ExclusiveSum(cub, tb, fb.flags, fb.rank,
                                             cub_items(n + 1, "cc compact"), s),
               "leiden: cc compact scan");
    cc_relabel_kernel<<<gi, kBlock, 0, s>>>(n, fb.parent, fb.rank, P, ctl);
    CUDA_CHECK_LAST_ERROR(cc_relabel_kernel);
}

// Score CPM on the input weights. The move grid also has to fit a penalty
// proportional to n^2 and can round two weights on opposite sides of gamma
// to the same value.
struct CpmWeights {
    const void* data = nullptr;
    bool f32 = false;
    bool weighted = false;
    bool all_counted = false;

    __device__ double operator()(i64 j) const {
        const double w = f32 ? static_cast<const float*>(data)[j]
                             : static_cast<const double*>(data)[j];
        return weighted ? w : static_cast<double>(w != 0.0);
    }
};

// Warp per union row x = r n + v of the single-copy graph: L_hat[r] +=
// intra-community counted weight, K[P[x]] += k_hat_v (or Kstr += kstr_v),
// repmask[P[x]] |= 1 << r. Community volumes are warp-aggregated into global
// memory (integer sums are exact and order-free). For CPM, L_hat counts
// internal undirected edges and each row stores the gain over gamma
// for its upper-triangular edges.
template <bool CPM>
__global__ void quality_rows_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    RuntimeEdgeW w, const i64* __restrict__ khat,
    const Strength* __restrict__ kstr, const int* __restrict__ P, i64 n, int R,
    i64 C, bool split_heavy, i64* __restrict__ Kc, Strength* __restrict__ Kstr,
    int* __restrict__ repmask, Control* ctl, CpmWeights input, double gamma,
    double* __restrict__ gains) {
    __shared__ i64 s_l[kWarpsPerBlock][kMaxReplicas];
    __shared__ i64 s_k[kWarpsPerBlock][kWarp];
    __shared__ i64 s_ko[kWarpsPerBlock][kWarp];
    __shared__ int s_r[kWarpsPerBlock][kWarp];
    const int lane = threadIdx.x & (kWarp - 1), wib = threadIdx.x / kWarp;
    const i64 warp0 = static_cast<i64>(blockIdx.x) * kWarpsPerBlock + wib;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    const i64 rows = static_cast<i64>(R) * n;
    const bool directed = !CPM && kstr != nullptr;
    i64 lacc[kMaxReplicas] = {0, 0, 0, 0};
    u32 bad = 0;
    for (i64 base = warp0; base < rows; base += kWarp * nwarps) {
        int my_c = -1, my_r = 0;
        i64 my_k = 0, my_ko = 0;
        for (int i = 0; i < kWarp; ++i) {
            const i64 x = base + static_cast<i64>(i) * nwarps;
            if (x >= rows) break;  // warp-uniform
            const int r = static_cast<int>(x / n);
            const i64 v = x - static_cast<i64>(r) * n;
            const i64 off = static_cast<i64>(r) * n;
            const int pv = P[x];
            const bool valid = pv >= 0 && pv < C;
            const i64 b = indptr[v], e = indptr[v + 1];
            i64 l = 0;
            if constexpr (CPM) {
                // Count each pair once, avoiding an overflow from doubling
                // the observed mass. Subtract gamma before summing near ties.
                double gain = 0.0;
                const i64 stop = split_heavy && e - b > kHeavyRowDeg ? b : e;
                for (i64 j = b + lane; j < stop; j += kWarp) {
                    const int u = __ldcs(&indices[j]);
                    if (u <= v || P[off + u] != pv) continue;
                    const double weight = input(j);
                    if (weight == 0.0) continue;
                    gain += weight - gamma;
                    ++l;
                }
                l = warp_sum(l);
                gain = warp_sum(gain);
                if (lane == 0) gains[x] = gain;
            } else if (!split_heavy || e - b <= kHeavyRowDeg) {
                for (i64 j = b + lane; j < e; j += kWarp) {
                    const int u = __ldcs(&indices[j]);
                    if (u == v || P[off + u] != pv) continue;
                    l += w.cs(j);
                }
                l = warp_sum(l);
            }
            if (!valid) {
                bad = kFlagBadLabel;
            } else {
                if (lane == 0) lacc[r] += l;
                if (lane == i) {
                    my_c = pv;
                    my_r = r;
                    if (directed) {
                        const Strength kv = kstr[v];
                        my_k = kv.total;
                        my_ko = kv.out;
                    } else {
                        my_k = khat[v];
                    }
                }
            }
        }
        const unsigned m = __match_any_sync(kFullMask, my_c);
        s_k[wib][lane] = my_k;
        if (directed) s_ko[wib][lane] = my_ko;
        s_r[wib][lane] = 1 << my_r;
        __syncwarp();
        if (my_c >= 0 && lane == __ffs(m) - 1) {
            i64 sum = 0, sum_o = 0;
            int rmask = 0;
            for (unsigned mm = m; mm; mm &= mm - 1) {
                const int idx = __ffs(mm) - 1;
                sum += s_k[wib][idx];
                if (directed) sum_o += s_ko[wib][idx];
                rmask |= s_r[wib][idx];
            }
            if (directed) {
                atomicAdd(reinterpret_cast<u64*>(&Kstr[my_c].total),
                          static_cast<u64>(sum));
                atomicAdd(reinterpret_cast<u64*>(&Kstr[my_c].out),
                          static_cast<u64>(sum_o));
            } else {
                atomicAdd(reinterpret_cast<u64*>(&Kc[my_c]),
                          static_cast<u64>(sum));
            }
            if (R > 1) atomicOr(&repmask[my_c], rmask);
        }
        __syncwarp();
    }
    if (lane == 0) {
        for (int r = 0; r < kMaxReplicas; ++r) s_l[wib][r] = lacc[r];
        if (bad) atomicOr(&ctl->flags, bad);
    }
    __syncthreads();
    if (threadIdx.x < R) {
        i64 t = 0;
        for (int i = 0; i < kWarpsPerBlock; ++i) t += s_l[i][threadIdx.x];
        if (t)
            atomicAdd(reinterpret_cast<u64*>(&ctl->l_hat[threadIdx.x]),
                      static_cast<u64>(t));
    }
}

template <bool CPM>
__global__ void quality_rows_heavy_kernel(
    const i64* __restrict__ indptr, const int* __restrict__ indices,
    RuntimeEdgeW w, const int* __restrict__ P, i64 n, i64 nnz, int R, i64 C,
    Control* ctl, CpmWeights input, double gamma, double* gains) {
    __shared__ i64 s_rows[3];
    __shared__ double s_gain[kWarpsPerBlock][kMaxReplicas];
    __shared__ i64 s_l[kWarpsPerBlock][kMaxReplicas];
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1), wib = tid / kWarp;
    const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
    i64 lacc[kMaxReplicas] = {0, 0, 0, 0};
    double gain[kMaxReplicas] = {};
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kHeavyTile;
        const i64 e1 = e0 + kHeavyTile < nnz ? e0 + kHeavyTile : nnz;
        for_each_heavy_row_in_tile(
            indptr, n, e0, e1, s_rows, [&](i64 v, i64, i64, i64 sb, i64 se) {
                for (int r = 0; r < R; ++r) {
                    const i64 off = static_cast<i64>(r) * n;
                    const int pv = P[off + v];
                    if (pv < 0 || pv >= C) continue;
                    i64 l = 0;
                    for (i64 j = sb + tid; j < se; j += blockDim.x) {
                        const int u = __ldcs(&indices[j]);
                        if ((CPM ? u <= v : u == v) || P[off + u] != pv)
                            continue;
                        if constexpr (CPM) {
                            const double weight = input(j);
                            if (weight == 0.0) continue;
                            gain[r] += weight - gamma;
                            ++l;
                        } else {
                            l += w.cs(j);
                        }
                    }
                    lacc[r] += l;
                }
            });
    }
    for (int r = 0; r < R; ++r) {
        const i64 ws = warp_sum(lacc[r]);
        if (lane == 0) s_l[wib][r] = ws;
        if constexpr (CPM) {
            const double sum = warp_sum(gain[r]);
            if (lane == 0) s_gain[wib][r] = sum;
        }
    }
    __syncthreads();
    if (tid < R) {
        i64 tot = 0;
        for (int q = 0; q < kWarpsPerBlock; ++q) tot += s_l[q][tid];
        if constexpr (CPM) {
            // Fixed tile order, one slot per block in the row gain buffer.
            // No floating-point atomics or additional allocation.
            double block_gain = 0.0;
            for (int q = 0; q < kWarpsPerBlock; ++q)
                block_gain += s_gain[q][tid];
            gains[tid * n + blockIdx.x] += block_gain;
        }
        if (tot)
            atomicAdd(reinterpret_cast<u64*>(&ctl->l_hat[tid]),
                      static_cast<u64>(tot));
    }
}

// Compute the null-model term of each community outside the reduction block.
__global__ void volume_terms_kernel(const i64* __restrict__ Kc,
                                    const Strength* __restrict__ Kstr, i64 C,
                                    i64 two_m, double* __restrict__ t) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 c = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; c < C;
         c += stride) {
        if (Kstr) {
            // B = A + A.T has total strength two_m, twice the original arc
            // mass.
            const double mass = __ll2double_rn(two_m / 2);
            const Strength ks = Kstr[c];
            t[c] =
                __dmul_rn(__ddiv_rn(__ll2double_rn(ks.out), mass),
                          __ddiv_rn(__ll2double_rn(ks.total - ks.out), mass));
        } else {
            t[c] = volume_term(Kc[c], two_m);
        }
    }
}

// A single final block per replica is sufficient for community counts,
// but summing every row gain in that block serializes large CPM graphs.
// Reduce fixed-size chunks in parallel, in a device-independent order.
template <typename T>
__global__ void __launch_bounds__(kTreeThreads)
    cpm_chunk_sums_kernel(const T* __restrict__ values, i64 n,
                          double* __restrict__ partials, double scale = 1.0) {
    __shared__ double tree[kTreeThreads];
    const i64 r = blockIdx.y;
    const i64 start = static_cast<i64>(blockIdx.x) * kTreeThreads + threadIdx.x;
    double acc = 0.0;
    for (i64 v = start; v < n; v += static_cast<i64>(gridDim.x) * kTreeThreads)
        acc = __dadd_rn(acc, static_cast<double>(values[r * n + v]));
    const double sum = tree1024_finish(acc, tree);
    if (threadIdx.x == 0) partials[r * gridDim.x + blockIdx.x] = sum * scale;
}

// A block per replica: TREE1024 over its communities' t_c, ascending ids.
__global__ void __launch_bounds__(kTreeThreads)
    quality_tree_kernel(const double* __restrict__ t,
                        const int* __restrict__ repmask, i64 C, int R,
                        i64 two_m, double gamma, const i64* __restrict__ sizes,
                        i64 n, Control* ctl) {
    using Scan = cub::BlockScan<int, kTreeThreads>;
    __shared__ typename Scan::TempStorage scan_tmp;
    __shared__ double buf[kTreeThreads];
    __shared__ double tree[kTreeThreads];
    const int r = blockIdx.x;
    const int j = threadIdx.x;
    double acc = 0.0;
    // For CPM, t holds row gains and sizes holds community sizes.
    auto term = [&](i64 c) { return sizes ? cpm_pair_term(sizes[c]) : t[c]; };
    if (sizes || two_m > 0) {
        if (R == 1) {
            for (i64 c = j; c < C; c += kTreeThreads)
                acc = __dadd_rn(acc, term(c));
        } else {
            i64 seq = 0;  // items of replica r before this chunk
            for (i64 c0 = 0; c0 < C; c0 += kTreeThreads) {
                const i64 c = c0 + j;
                const int mask = c < C ? repmask[c] : 0;
                if (r == 0 && __popc(mask) > 1)
                    atomicOr(&ctl->flags, kFlagBadLabel);  // spans replicas
                const int f = (mask & (1 << r)) ? 1 : 0;
                int pos = 0, total = 0;
                Scan(scan_tmp).ExclusiveSum(f, pos, total);
                if (f) buf[pos] = term(c);
                __syncthreads();
                const int k = static_cast<int>(
                    (j - seq % kTreeThreads + kTreeThreads) % kTreeThreads);
                if (k < total) acc = __dadd_rn(acc, buf[k]);
                seq += total;
                __syncthreads();
            }
        }
    }
    const double sum = tree1024_finish(acc, tree);
    double gain = 0.0;
    if (sizes) {
        for (i64 v = j; v < n; v += kTreeThreads)
            gain = __dadd_rn(gain, t[r * n + v]);
        gain = tree1024_finish(gain, tree);
    }
    if (j == 0) {
        const i64 l = ctl->l_hat[r];
        ctl->sum_t[r] = sum;
        if (sizes) {
            // The row gains already include the penalty for present edges.
            const double missing = sum - __ll2double_rn(l);
            ctl->q[r] = __dsub_rn(gain, __dmul_rn(gamma, missing));
        } else {
            ctl->q[r] = two_m > 0 ? __dsub_rn(__ddiv_rn(__ll2double_rn(l),
                                                        __ll2double_rn(two_m)),
                                              __dmul_rn(gamma, sum))
                                  : 0.0;
        }
    }
}

// Singletons have no internal edges. Their community volumes are the
// already quantized vertex degrees, so no edge pass or label array is needed.
inline void singleton_quality(const i64* khat, const Strength* kstr, i64 n,
                              i64 two_m, double gamma, const FinalBufs& fb,
                              Control* ctl, cudaStream_t s) {
    cuda_check(cudaMemsetAsync(ctl->l_hat, 0, sizeof(i64), s),
               "leiden: clear singleton internal weight");
    volume_terms_kernel<<<grid_items(n), kBlock, 0, s>>>(kstr ? nullptr : khat,
                                                         kstr, n, two_m, fb.t);
    CUDA_CHECK_LAST_ERROR(volume_terms_kernel);
    quality_tree_kernel<<<1, kTreeThreads, 0, s>>>(fb.t, nullptr, n, 1, two_m,
                                                   gamma, nullptr, 0, ctl);
    CUDA_CHECK_LAST_ERROR(quality_tree_kernel);
}

// Q of partition P (compact ids < C; R copies of n vertices, the graph and
// k_hat the single copy) with one copy's 2m_hat: ctl->l_hat / sum_t / q [r].
inline void run_quality(const i64* indptr, const int* indices, RuntimeEdgeW w,
                        const i64* khat, const int* P, i64 n, int R, i64 C,
                        i64 two_m, double gamma, const FinalBufs& fb,
                        Control* ctl, cudaStream_t s, i64 nnz = 0,
                        bool has_heavy = false, const Strength* kstr = nullptr,
                        CpmWeights input = {}) {
    const bool cpm = input.data != nullptr;
    if (cpm && gamma == 0.0 && R == 1 && input.f32 && input.weighted &&
        input.all_counted) {
        // At zero resolution every edge is internal. With no ignored
        // entries the entire CSR can be reduced directly. An FP32 input
        // summed in FP64 cannot overflow before halving the reciprocal sum.
        const auto blocks = static_cast<unsigned>(
            std::min(n, (nnz + kTreeThreads - 1) / kTreeThreads));
        cpm_chunk_sums_kernel<<<blocks, kTreeThreads, 0, s>>>(
            static_cast<const float*>(input.data), nnz, fb.t);
        CUDA_CHECK_LAST_ERROR(cpm_chunk_sums_kernel);
        cpm_chunk_sums_kernel<<<1, kTreeThreads, 0, s>>>(fb.t, blocks, ctl->q,
                                                         0.5);
        CUDA_CHECK_LAST_ERROR(cpm_chunk_sums_kernel);
        return;
    }
    cuda_check(cudaMemsetAsync(ctl->l_hat, 0, sizeof(ctl->l_hat), s),
               "leiden: clear L_hat");
    if (C > 0) {
        if (kstr)
            cuda_check(cudaMemsetAsync(fb.Kstr, 0, C * sizeof(Strength), s),
                       "leiden: clear directed K");
        else
            cuda_check(cudaMemsetAsync(fb.K, 0, C * sizeof(i64), s),
                       "leiden: clear K_hat");
        cuda_check(cudaMemsetAsync(fb.rep, 0, C * sizeof(int), s),
                   "leiden: clear replica masks");
    }
    if (n > 0 && C > 0) {
        const i64 rows = static_cast<i64>(R) * n;
        const bool split_heavy = has_heavy && nnz > kHeavyRowDeg;
        auto launch = [&](auto mode) {
            constexpr bool CPM = decltype(mode)::value;
            const auto grid =
                grid_occ(quality_rows_kernel<CPM>, rows, kWarpsPerBlock);
            quality_rows_kernel<CPM><<<grid, kBlock, 0, s>>>(
                indptr, indices, w, kstr ? nullptr : khat, kstr, P, n, R, C,
                split_heavy, kstr ? nullptr : fb.K, kstr ? fb.Kstr : nullptr,
                fb.rep, ctl, input, gamma, CPM ? fb.t : nullptr);
            CUDA_CHECK_LAST_ERROR(quality_rows_kernel);
            if (split_heavy) {
                const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
                // CPM reductions must be independent of device occupancy,
                // and the row gain buffer holds n entries per replica.
                const unsigned blocks =
                    CPM ? static_cast<unsigned>(std::min(n, ntiles))
                        : grid_occ(quality_rows_heavy_kernel<CPM>, ntiles, 1);
                quality_rows_heavy_kernel<CPM>
                    <<<blocks, kBlock, 0, s>>>(indptr, indices, w, P, n, nnz, R,
                                               C, ctl, input, gamma, fb.t);
                CUDA_CHECK_LAST_ERROR(quality_rows_heavy_kernel);
            }
        };
        if (cpm)
            launch(std::true_type{});
        else
            launch(std::false_type{});
    }
    if (!cpm && C > 0 && two_m > 0) {
        volume_terms_kernel<<<grid_items(C), kBlock, 0, s>>>(
            kstr ? nullptr : fb.K, kstr ? fb.Kstr : nullptr, C, two_m, fb.t);
        CUDA_CHECK_LAST_ERROR(volume_terms_kernel);
    }
    double* terms = fb.t;
    i64 count = n;
    if (cpm && n > 32 * kTreeThreads) {
        count = (n + kTreeThreads - 1) / kTreeThreads;
        // The label sort scratch is idle until ranking and holds R*n words.
        terms = reinterpret_cast<double*>(fb.keys_in);
        cpm_chunk_sums_kernel<<<dim3(static_cast<unsigned>(count), R),
                                kTreeThreads, 0, s>>>(fb.t, n, terms);
        CUDA_CHECK_LAST_ERROR(cpm_chunk_sums_kernel);
    }
    quality_tree_kernel<<<R, kTreeThreads, 0, s>>>(
        terms, fb.rep, C, R, two_m, gamma, cpm ? fb.K : nullptr, count, ctl);
    CUDA_CHECK_LAST_ERROR(quality_tree_kernel);
}

constexpr int kSmemLabelCommunities = 4096;

// size_c and minv_c (the group leader, the lowest lane, holds the minimum id).
template <bool kSmem>
__global__ void label_count_kernel(const int* __restrict__ P, i64 n, i64 C,
                                   int* __restrict__ size,
                                   int* __restrict__ minv, Control* ctl) {
    extern __shared__ int s_lab[];  // [2 C]: sizes, minimum ids
    if constexpr (kSmem) {
        for (i64 c = threadIdx.x; c < C; c += blockDim.x) {
            s_lab[c] = 0;
            s_lab[C + c] = INT_MAX;
        }
        __syncthreads();
    }
    u32 bad = 0;
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 base = static_cast<i64>(blockIdx.x) * blockDim.x +
                    (threadIdx.x & ~(kWarp - 1));
         base < n; base += stride) {
        const i64 v = base + lane;
        int c = -1;
        if (v < n) {
            c = P[v];
            if (c < 0 || c >= C) {
                bad = kFlagBadLabel;
                c = -1;
            }
        }
        const unsigned m = __match_any_sync(kFullMask, c);
        if (c >= 0 && lane == __ffs(m) - 1) {
            const int cnt = __popc(m);
            if constexpr (kSmem) {
                atomicAdd(&s_lab[c], cnt);
                atomicMin(&s_lab[C + c], static_cast<int>(v));
            } else {
                atomicAdd(&size[c], cnt);
                atomicMin(&minv[c], static_cast<int>(v));
            }
        }
    }
    if (bad) atomicOr(&ctl->flags, bad);
    if constexpr (kSmem) {
        __syncthreads();
        for (i64 c = threadIdx.x; c < C; c += blockDim.x) {
            if (s_lab[c]) {
                atomicAdd(&size[c], s_lab[c]);
                atomicMin(&minv[c], s_lab[C + c]);
            }
        }
    }
}

// key_c = ((2^31 - 1 - size_c) << 32) | minv_c: ascending = size-descending,
// ties by the smallest vertex id.
__global__ void label_keys_kernel(i64 C, const int* __restrict__ size,
                                  const int* __restrict__ minv,
                                  u64* __restrict__ keys,
                                  int* __restrict__ vals) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 c = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; c < C;
         c += stride) {
        keys[c] =
            (static_cast<u64>(0x7fffffffu - static_cast<u32>(size[c])) << 32) |
            static_cast<u64>(static_cast<u32>(minv[c]));
        vals[c] = static_cast<int>(c);
    }
}

__global__ void label_rank_kernel(i64 C, const int* __restrict__ sorted_vals,
                                  int* __restrict__ label_of) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; i < C;
         i += stride)
        label_of[sorted_vals[i]] = static_cast<int>(i);
}

__global__ void label_gather_kernel(const int* P, i64 n, i64 C,
                                    const int* __restrict__ label_of,
                                    int* labels_out) {  // may be P (in place)
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        const int c = P[v];
        labels_out[v] = (c >= 0 && c < C) ? label_of[c] : -1;  // -1: flagged
    }
}

inline void run_rank_labels(const int* P, i64 n, i64 C, int* labels_out,
                            const FinalBufs& fb, void* cub,
                            std::size_t cub_bytes, Control* ctl,
                            cudaStream_t s) {
    if (n == 0 || C == 0) return;
    cuda_check(cudaMemsetAsync(fb.size, 0, C * sizeof(int), s),
               "leiden: clear sizes");
    cuda_check(cudaMemsetAsync(fb.minv, 0x7f, C * sizeof(int), s),
               "leiden: init min ids");
    const unsigned gi = grid_items(n);
    if (C <= kSmemLabelCommunities) {
        label_count_kernel<true><<<gi, kBlock, 2 * C * sizeof(int), s>>>(
            P, n, C, fb.size, fb.minv, ctl);
    } else {
        label_count_kernel<false>
            <<<gi, kBlock, 0, s>>>(P, n, C, fb.size, fb.minv, ctl);
    }
    CUDA_CHECK_LAST_ERROR(label_count_kernel);
    const unsigned gc = grid_items(C);
    label_keys_kernel<<<gc, kBlock, 0, s>>>(C, fb.size, fb.minv, fb.keys_in,
                                            fb.vals_in);
    CUDA_CHECK_LAST_ERROR(label_keys_kernel);
    std::size_t tb = cub_bytes;
    cuda_check(cub::DeviceRadixSort::SortPairs(
                   cub, tb, fb.keys_in, fb.keys_out, fb.vals_in, fb.vals_out,
                   cub_items(C, "label sort"), 0, 63, s),
               "leiden: label sort");
    label_rank_kernel<<<gc, kBlock, 0, s>>>(C, fb.vals_out, fb.label_of);
    CUDA_CHECK_LAST_ERROR(label_rank_kernel);
    label_gather_kernel<<<gi, kBlock, 0, s>>>(P, n, C, fb.label_of, labels_out);
    CUDA_CHECK_LAST_ERROR(label_gather_kernel);
}

// Calls fn with the EdgeW of fp32 (scaled on the fly), uint32, int64 or unit.
template <typename Fn>
void dispatch_weights(const float* wf, const u32* wu, const i64* wq,
                      double scale, i64 unit_weight, Fn&& fn) {
    if (wf) {
        fn(EdgeW<WKind::F32>{wf, static_cast<float>(scale)});
    } else if (wu) {
        fn(EdgeW<WKind::U32>{wu});
    } else if (wq) {
        fn(EdgeW<WKind::I64>{wq});
    } else {
        fn(EdgeW<WKind::UNIT>{unit_weight});
    }
}

}  // namespace leiden

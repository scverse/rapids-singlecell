#pragma once

// Host driver and the module's API. Python checks and fixes up the input
// (ingest_check) and sizes the workspace; one `leiden()` call then runs:
//   I2 (+ I4) when s(gamma) changes                                    -> S2
//   per iteration, per level: LOCAL_MOVE (DOWN) + COMPACT              -> SL1
//     (level_done: all-active TOP sweeps certify or re-enter), PLEIDEN_R +
//     AGGREGATE stage 1 -> SL2 (nothing merged: re-enter TOP, then the
//     CC-piece last resort), AGGREGATE stage 2; projection to level 0 with
//     V-cycle UP sweeps, the CC split and, with replicas, the best slice
//   exact Q, size-ordered labels
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <limits>
#include <numeric>
#include <optional>
#include <utility>

#include "kernels_aggregate.cuh"
#include "kernels_final.cuh"
#include "kernels_ingest.cuh"
#include "kernels_move.cuh"
#include "kernels_refine.cuh"

namespace leiden {

using namespace nb::literals;

// Q gain threshold of n_iterations = -1 (until_stable_done).
constexpr double kDeltaQStop = 1e-6;

// level_done: after local moving at a level with n vertices produced C
// communities, whether the level loop of the current iteration ends here,
// without refining or aggregating this level. Implemented: C == n, Traag et
// al. 2019, Algorithm A.2 line 4 (done <- |P| = |V(G)|: "Terminate when each
// community consists of only one node"), as NetworKit ParallelLeiden.cpp:37
// (numberOfNodes() == result.numberOfSubsets()).
inline bool level_done(i64 C, i64 n) {
    return C == n;
}

// iteration_final: whether iteration `it` (0-based) is the last one, for
// T = n_iterations (>= 1, or -1) and stop = what until_stable_done returned
// after the previous iteration (false before that). Implemented: T = -1:
// stop; else it + 1 >= T (iteration T - 1 is the T-th), the n_iterations of
// tools/_leiden.py ("How many iterations of the Leiden algorithm to perform";
// "-1 iterates until ..."), each iteration starting from the partition of the
// previous one (Traag et al. 2019, Section II: "using the partition
// identified in one iteration as starting point for the next iteration").
inline bool iteration_final(int T, int it, bool stop) {
    return T < 0 ? stop : it + 1 >= T;
}

// until_stable_done: for n_iterations = -1, after `it` completed iterations,
// whether to stop iterating (the next iteration is then the final one).
// moved = whether the iteration just completed moved any vertex; q / q_prev =
// the modularity after it / after the one before (-inf before the first).
// Implemented: !moved || q - q_prev < kDeltaQStop || it + 1 >= max_it, per
// tools/_leiden.py ("-1 iterates until an iteration moves no cell or improves
// the modularity by less than 1e-6 (at most 20 iterations)"; with the final
// one, at most max_it iterations run). !moved is a stable iteration (Traag et
// al. 2019, Section III-A: "An iteration of the Leiden algorithm in which the
// partition does not change is called a stable iteration"); NetworKit
// ParallelLeiden.cpp:60 iterates "while (changed && numberOfIterations > 0)".
inline bool until_stable_done(bool moved, double q, double q_prev, int it,
                              int max_it, bool cpm = false) {
    const double tol = (cpm && std::isfinite(q_prev))
                           ? kDeltaQStop * std::max(std::abs(q_prev), 1e-12)
                           : kDeltaQStop;
    return !moved || q - q_prev < tol || it + 1 >= max_it;
}

// Driver schedule defaults (fixed for the shipped algorithm).
constexpr int kMoveSweeps = 4;    // DOWN cap
constexpr int kVcycleSweeps = 4;  // UP cap
constexpr int kTopSweeps = 32;    // TOP cap
constexpr int kMaxReentry = 4;  // TOP re-entries when refinement merged nothing
constexpr int kMaxIterUntilStable = 20;
constexpr i64 kReplicaNnzBudget = 1ll << 19;

// Knobs of one call (the shipped binding sets n_iterations and max_replicas).
struct DriverParams {
    int n_iterations = 2;  // >= 1, or -1 (Python maps > 20 to -1)
    int max_replicas = kMaxReplicas;
    bool cpm = false;
};

// The level loop's next step after local moving at level lvl (n vertices) gave
// C communities; n_next: communities after refinement and pieces: CC pieces of
// the move partition (-1 while unknown).
enum class LevelStep {
    kVerifyTop,     // C == n after DOWN: certify with all-active TOP sweeps
    kCertified,     // C == n after TOP: the level loop ends at this level
    kRefine,        // refine (n_next unknown)
    kReenterTop,    // refinement merged nothing: TOP sweeps again
    kPieces,        // ... and the re-entries are used up: the CC pieces of P
    kOutputPieces,  // the pieces are singletons: output them, the loop ends
    kAggregate,     // aggregate to level lvl + 1
    kAggregateStop  // aggregate; level lvl + 1 is the last (max_levels)
};

inline LevelStep level_step(u32 phase, i64 C, i64 n, i64 n_next, i64 pieces,
                            int reentry, int lvl) {
    if (level_done(C, n))
        return phase == kPhaseTop ? LevelStep::kCertified
                                  : LevelStep::kVerifyTop;
    if (n_next < 0) return LevelStep::kRefine;
    if (n_next == n) {  // refinement merged nothing (C < n)
        if (reentry < kMaxReentry) return LevelStep::kReenterTop;
        // last resort (never expected): the connected pieces of P
        if (pieces < 0) return LevelStep::kPieces;
        if (pieces == n) return LevelStep::kOutputPieces;
    }
    return lvl + 1 == kMaxLevels ? LevelStep::kAggregateStop
                                 : LevelStep::kAggregate;
}

// Bound both the union's edge storage and its per-vertex phase buffers.
inline int n_replicas(i64 entries, i64 n, int max_replicas, i64 budget) {
    if (entries <= 0) return 1;
    constexpr i64 vertex_budget = 1ll << 17;
    const i64 r =
        std::min(budget / entries, vertex_budget / std::max<i64>(n, 1));
    return static_cast<int>(std::min<i64>(max_replicas, std::max<i64>(1, r)));
}

inline WKind call_wkind(const IngestInfo& info, bool weighted, bool f32,
                        bool directed, const std::vector<double>& gammas, i64 n,
                        bool cpm) {
    WKind k = directed ? WKind::I64 : WKind::UNIT;
    bool first = true;
    for (double g : gammas) {
        if (cpm && g > info.wmax) continue;
        const int s =
            cpm ? scale_for_cpm(info.n_counted, info.wmax, n, g)
                : scale_for_gamma(scale_s0(info.n_counted, info.wmax), g);
        const WKind kg = directed ? directed_level0_kind(info, s)
                                  : level0_kind(info.flags, weighted, f32, s);
        k = first ? kg : (kg == k ? k : WKind::I64);
        first = false;
    }
    return k;
}

__global__ void drv_iota_kernel(int* __restrict__ P, i64 n) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride)
        P[v] = static_cast<int>(v);
}

__global__ void drv_replicate_partition_kernel(int* __restrict__ P, i64 n,
                                               int R) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        const int p = P[v];
        for (int r = 1; r < R; ++r)
            P[static_cast<i64>(r) * n + v] = p + static_cast<int>(r * n);
    }
}

// COMPACT of one replica slice: flags of its ids (< C), then their ranks.
__global__ void drv_slice_flags_kernel(const int* __restrict__ P, i64 n, i64 C,
                                       int* __restrict__ flags, Control* ctl) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        const int c = P[v];
        if (c < 0 || c >= C)
            atomicOr(&ctl->flags, kFlagBadLabel);
        else
            flags[c] = 1;  // idempotent store
    }
}

__global__ void drv_slice_relabel_kernel(const int* P_in, i64 n, i64 C,
                                         const int* __restrict__ rank,
                                         int* P_out,  // may be P_in
                                         Control* ctl) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        const int c = P_in[v];
        P_out[v] = (c >= 0 && c < C) ? rank[c] : 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) ctl->n_components = rank[C];
}

// initial_membership ids (compacted by the caller) must lie in [0, n): level
// 0 indexes community arrays by them before any flag is read back.
__global__ void drv_check_ids_kernel(const int* __restrict__ ids, i64 n,
                                     Control* ctl) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; v < n;
         v += stride) {
        const int c = ids[v];
        if (c < 0 || c >= n) atomicOr(&ctl->flags, kFlagBadLabel);
    }
}

inline void check_initial_membership(const int* init, i64 n, Control* ctl,
                                     void* pinned, cudaStream_t s) {
    clear_control(ctl, s);
    drv_check_ids_kernel<<<grid_items(n), kBlock, 0, s>>>(init, n, ctl);
    CUDA_CHECK_LAST_ERROR(drv_check_ids_kernel);
    if (read_control(ctl, s, pinned).flags & kFlagBadLabel)
        throw std::invalid_argument(
            "initial_membership ids must lie in [0, n)");
}

// The device invariant checks of a Control readback.
inline void check_device_flags(u32 flags) {
    if (flags & kFlagForestInvariant)
        throw std::runtime_error(
            "leiden: refinement forest invariant violated");
    if (flags & kFlagGatherInvariant)
        throw std::runtime_error("leiden: multi-pass gather failed");
    if (flags & kFlagBadLabel)
        throw std::runtime_error(
            "leiden: internal error: community id out of range");
}

struct ResolutionResult {
    double modularity = 0.0;
    i64 n_clusters = 0;
};

struct DriverResult {
    std::string status = "ok";
    std::size_t required_bytes = 0;
    std::vector<ResolutionResult> res;
};

struct LevelGraph {
    const i64* indptr = nullptr;
    const int* indices = nullptr;
    const float* wf = nullptr;  // fp32: level 0 scaled by 2^s on the fly,
                                // coarse levels integer sums rounded once to
                                // fp32 (scale 1)
    const u32* wu = nullptr;    // uint32 materialised weights (level 0)
    const i64* wq = nullptr;    // int64 W0q (level 0)
    i64 unit = 1;               // UNIT kind: the quantised unit weight
    double scale = 1.0;
    const i64* khat = nullptr;
    const Strength* kstr = nullptr;
    i64 n = 0, nnz = 0;
    i64 cls[kNumClasses] = {};  // vertices per degree class
    int* cmap = nullptr;        // to level l + 1 (arena bottom)
    HubScratch hub;             // of its hub rows (numerics.cuh)
    i64 hub_ints = 0;           // level 0: hub's size, pushed per iteration
    i64 heavy_rows = 0;         // rows with deg > kHeavyRowDeg

    template <typename Fn>
    void with_w(Fn&& fn) const {
        dispatch_weights(wf, wu, wq, scale, unit, std::forward<Fn>(fn));
    }
    RuntimeEdgeW runtime_w() const {
        return make_runtime_edge_w(wf, wu, wq, scale, unit);
    }
};

class LeidenDriver {
   public:
    LeidenDriver(Layout& L, const DriverParams& dp, cudaStream_t s)
        : L_(L), dp_(dp), s_(s) {
    }

    void set_level0(const QuantizeResult& q, i64 n, i64 nnz, CpmWeights input) {
        q_ = q;
        if (dp_.cpm) {
            // Prefer the device copy if quantization already made one.
            cpm_weights_ = input;
            if (q.wf32) cpm_weights_.data = q.wf32;
        }
        n_ = n;
        nnz_ = nnz;
        g0_ = LevelGraph{};
        g0_.indptr = q.indptr;
        g0_.indices = q.indices;
        g0_.wf = q.wkind == WKind::F32 ? q.wf32 : nullptr;
        g0_.wu = q.wkind == WKind::U32 ? q.wu32 : nullptr;
        g0_.wq = q.wkind == WKind::I64 ? q.wq : nullptr;
        g0_.unit = q.wkind == WKind::UNIT ? q.unit_q : 1;
        g0_.scale = std::ldexp(1.0, q.s);
        g0_.khat = L_.l0.khat;
        g0_.kstr = L_.l0.kstr;
        g0_.n = n;
        g0_.nnz = nnz;
        for (int c = 0; c < kNumClasses; ++c) g0_.cls[c] = q.class_count[c];
        g0_.hub_ints = q.hub_ints;
        g0_.heavy_rows = q.heavy_rows;
    }

    void set_resolution(double gamma, u32 seed) {
        if (dp_.cpm) {
            // Compare singleton pairs on the same integer grid as their
            // edge weights. Flooring the penalty alone can turn a losing
            // move into a gain. If the floor already agrees with the
            // rounded weight, keep the fractional part for larger groups.
            const double scaled = std::ldexp(gamma, q_.s);
            lam_ =
                scaled >= 1.0 ? std::max(scaled, std::round(scaled)) : scaled;
        } else {
            lam_ = gamma / static_cast<double>(q_.two_m_hat);
        }
        gamma_ = gamma;
        seed_ = seed;
        s64_ = seed64(seed);
    }

    // One resolution; its labels go to the host array `labels_out` [n].
    void run_resolution(double gamma, u32 seed, const int* init, int R,
                        int* labels_out, ResolutionResult& out) {
        const i64 n = n_;
        const i64 two_m = q_.two_m_hat;
        if (two_m <= 0) {  // no counted entry: every vertex its own cluster
            out.n_clusters = n;
            std::iota(labels_out, labels_out + n, 0);
            return;
        }
        set_resolution(gamma, seed);
        int* P0 = L_.persist.P0;
        int* P_best = L_.persist.P_best;
        bool has_best = false;
        i64 best_C = n;
        double best_Q = -std::numeric_limits<double>::infinity();
        i64 C = n;  // id bound of P0
        double q_prev = -std::numeric_limits<double>::infinity();
        if (gamma == 0.0) {
            // Every positive bridge improves the objective, even when the
            // two scores round to the same double. Components are optimal.
            cuda_check(cudaMemsetAsync(P0, 0, n * sizeof(int), s_),
                       "leiden: initialize connected components");
            C = cc_split(g0_, P0);
        } else if (init) {
            cuda_check(cudaMemcpyAsync(P0, init, n * sizeof(int),
                                       cudaMemcpyDeviceToDevice, s_),
                       "leiden: initial membership");
            best_C = cc_split(g0_, P0);
            cuda_check(cudaMemcpyAsync(P_best, P0, n * sizeof(int),
                                       cudaMemcpyDeviceToDevice, s_),
                       "leiden: save best partition");
            best_Q = eval_quality(P0, best_C);
            has_best = true;
            C = best_C;
            q_prev = best_Q;
        } else {
            drv_iota_kernel<<<grid_items(n), kBlock, 0, s_>>>(P0, n);
            CUDA_CHECK_LAST_ERROR(drv_iota_kernel);
        }
        const int T = dp_.n_iterations;
        int it = 0;
        bool stop = false;
        while (gamma > 0.0) {
            const bool final = iteration_final(T, it, stop);
            const bool vcycle = !final || T == 1;
            bool moved = false;
            bool has_q = false;
            double Q_cur = 0.0;
            if (it == 0 && R > 1) {
                drv_replicate_partition_kernel<<<grid_items(n), kBlock, 0,
                                                 s_>>>(P0, n, R);
                CUDA_CHECK_LAST_ERROR(drv_replicate_partition_kernel);
                const LevelGraph gu = union_level(R);
                leiden_iteration(gu, P0, gu.n, it, vcycle, moved);
                const i64 Cu = cc_split(gu, P0);  // union ranks [0, Cu)
                // Q_r of each replica with one copy's 2m_hat
                run_quality(g0_.indptr, g0_.indices, g0_.runtime_w(), g0_.khat,
                            P0, n, R, Cu, two_m, gamma, L_.final_, L_.ctl, s_,
                            g0_.nnz, g0_.heavy_rows > 0, g0_.kstr,
                            cpm_weights_);
                const Control c = readback();
                int best = 0;
                for (int r = 1; r < R; ++r)
                    if (c.q[r] > c.q[best]) best = r;  // ties -> lowest r
                C = compact_slice(P0 + static_cast<i64>(best) * n, n, Cu, P0);
                Q_cur = c.q[best];
                has_q = true;
            } else {
                leiden_iteration(g0_, P0, C, it, vcycle, moved);
                C = cc_split(g0_, P0);
            }
            ++it;
            if (!has_q && (has_best || T != 1)) {
                Q_cur = eval_quality(P0, C);
                has_q = true;
            }
            if (has_q) {
                if (!has_best || Q_cur > best_Q) {
                    if (!final) {
                        cuda_check(
                            cudaMemcpyAsync(P_best, P0, n * sizeof(int),
                                            cudaMemcpyDeviceToDevice, s_),
                            "leiden: save best partition");
                    }
                    best_C = C;
                    best_Q = Q_cur;
                    has_best = true;
                } else {
                    cuda_check(cudaMemcpyAsync(P0, P_best, n * sizeof(int),
                                               cudaMemcpyDeviceToDevice, s_),
                               "leiden: restore best partition");
                    C = best_C;
                    Q_cur = best_Q;
                }
            }
            if (!final && T == -1) {  // is the next iteration final?
                stop = until_stable_done(moved, best_Q, q_prev, it,
                                         kMaxIterUntilStable, dp_.cpm);
                q_prev = best_Q;
            }
            if (final) break;
        }
        L_.arena.reset();
        if (!has_best) launch_quality(P0, C);
        // ranked in place: P0 is rewritten by the next resolution (stream
        // order)
        run_rank_labels(P0, n, C, P0, L_.final_, L_.cub, L_.cub_bytes, L_.ctl,
                        s_);
        cuda_check(cudaMemcpyAsync(labels_out, P0, n * sizeof(int),
                                   cudaMemcpyDeviceToHost, s_),
                   "leiden: labels to the host");
        const Control c = readback();
        out.modularity = has_best ? best_Q : c.q[0];
        out.n_clusters = C;
        // A batch of individually profitable moves can lose quality. Check
        // the implicit start lazily: its score can never be positive.
        if (!init && C < n && out.modularity < 0.0) {
            double baseline = 0.0;  // CPM has no singleton pair penalty.
            if (!dp_.cpm) {
                singleton_quality(g0_.khat, g0_.kstr, n, two_m, gamma,
                                  L_.final_, L_.ctl, s_);
                baseline = readback().q[0];
            }
            if (baseline > out.modularity) {
                std::iota(labels_out, labels_out + n, 0);
                out.modularity = baseline;
                out.n_clusters = n;
            }
        }
    }

   private:
    Layout& L_;
    DriverParams dp_;
    cudaStream_t s_;
    QuantizeResult q_;
    CpmWeights cpm_weights_;
    LevelGraph g0_;
    i64 n_ = 0, nnz_ = 0;
    double lam_ = 0.0, gamma_ = 0.0;
    u32 seed_ = 0;
    u64 s64_ = 0;
    MoveLaunch ml_;                // sweep calls, reused by every LOCAL_MOVE
    GraphChain graphs_[4];         // one sweep graph per weight kind (WKind)
    GraphChain refine_graphs_[4];  // PLEIDEN_R R1 - R8, per weight kind
    GraphChain stage1_graph_;      // R9 + AGGREGATE stage 1

    // Control readback (one sync) with the device invariant checks.
    Control readback() {
        const Control c = read_control(L_.ctl, s_, L_.pinned);
        check_device_flags(c.flags);
        return c;
    }

    int* level_partition(int l) const {
        if (l == 0) return L_.persist.P0;
        return (l & 1) ? L_.persist.Pa : L_.persist.Pb;
    }

    LevelGraph union_level(int R) const {
        LevelGraph g;
        g.indptr = L_.uni.indptr;
        g.indices = L_.uni.indices;
        g.wf = q_.wkind == WKind::F32 ? L_.uni.wf32 : nullptr;
        g.wu = q_.wkind == WKind::U32 ? L_.uni.wu32 : nullptr;
        g.wq = q_.wkind == WKind::I64 ? L_.uni.wq : nullptr;
        g.unit = g0_.unit;
        g.scale = g0_.scale;
        g.khat = L_.uni.khat;
        g.kstr = L_.uni.kstr;
        g.n = static_cast<i64>(R) * n_;
        g.nnz = static_cast<i64>(R) * nnz_;
        g.hub_ints = R * g0_.hub_ints;
        g.heavy_rows = R * g0_.heavy_rows;
        for (int c = 0; c < kNumClasses; ++c) g.cls[c] = R * g0_.cls[c];
        return g;
    }

    // Launches LOCAL_MOVE on level l and appends COMPACT calls to `compact`
    // (without reading back Control); a TOP phase launches its first chunk and
    // queues a gated COMPACT (continue_move runs the rest).
    MoveRun launch_move(const LevelGraph& g, int* P, int l, u32 phase, int cap,
                        u32 sweep0, i64 id_bound, u32 it,
                        std::vector<KernelCall>& compact) {
        MoveParams prm;
        prm.lam = lam_;
        prm.kstr = g.kstr;
        prm.seed = seed_;
        prm.it = it;
        prm.level = static_cast<u32>(l);
        prm.phase = phase;
        prm.sweep0 = sweep0;
        prm.cap = cap;
        prm.S = kNumSubrounds;
        prm.id_bound = id_bound;
        prm.hub = g.hub;
        MoveRun mr;
        g.with_w([&](auto w) {
            constexpr WKind KW = MoveWKindOf<decltype(w)>::value;
            ml_.graph = &graphs_[static_cast<int>(KW)];
            if (phase == kPhaseTop) {
                // replays would run no-op sweeps after the certifying one
                prm.first_chunk = 1;
                prm.defer_rest = true;
            }
            if (g.kstr) {
                if constexpr (KW != WKind::UNIT) {
                    mr = run_local_move<true>(g.indptr, g.indices, w, g.khat, P,
                                              g.n, g.cls, prm, L_.move, L_.ctl,
                                              ml_, L_.pinned, s_);
                } else {
                    throw std::logic_error(
                        "leiden: directed move cannot use UNIT weights");
                }
            } else {
                if constexpr (KW != WKind::U32) {
                    mr = run_local_move<false>(g.indptr, g.indices, w, g.khat,
                                               P, g.n, g.cls, prm, L_.move,
                                               L_.ctl, ml_, L_.pinned, s_);
                } else {
                    throw std::logic_error(
                        "leiden: undirected move cannot use U32 weights");
                }
            }
        });
        launch_compact(P, g.n, L_.move, L_.persist.KS, L_.cub, L_.cub_bytes,
                       L_.ctl, s_, &compact, mr.gate(), L_.persist.KSstr);
        return mr;
    }

    bool use_aux_graphs() const {
        return !(n_ < 4096 && nnz_ < 65536);
    }

    // The rest of a deferred TOP phase: its chunks, COMPACT, the SL1 readback.
    Control continue_move(const LevelGraph& g, int* P, MoveRun& mr) {
        continue_local_move(mr, ml_, L_.ctl, L_.pinned, s_);
        std::vector<KernelCall> compact;
        launch_compact(P, g.n, L_.move, L_.persist.KS, L_.cub, L_.cub_bytes,
                       L_.ctl, s_, &compact, {}, L_.persist.KSstr);
        launch_chain(compact, nullptr, s_);
        const Control c = readback();  // SL1
        finish_local_move(mr, c);
        return c;
    }

    // PLEIDEN_R + AGGREGATE stage 1 of level l (C on the device; SL2 next).
    void launch_refine_begin(const LevelGraph& g, const int* P, int l, u32 it,
                             int* cmap, const AggregateOptions& opt,
                             AggregatePlan& plan,
                             std::vector<KernelCall> pre = {}) {
        RefineParams rp;
        rp.lam = lam_;
        rp.kstr = g.kstr;
        rp.KSstr = L_.persist.KSstr;
        rp.ctx_order = ctx(s64_, kTagOrder, it, static_cast<u32>(l), 0, 0);
        g.with_w([&](auto w) {
            constexpr WKind KW = MoveWKindOf<decltype(w)>::value;
            GraphChain* rg = use_aux_graphs()
                                 ? &refine_graphs_[static_cast<int>(KW)]
                                 : nullptr;
            std::vector<KernelCall> r9;  // runs with AGGREGATE stage 1
            if (g.kstr) {
                if constexpr (KW != WKind::UNIT) {
                    run_refine<true, KW>(
                        g.indptr, g.indices, w, g.khat, P, L_.persist.KS, g.n,
                        g.n, rp, L_.refine, cmap, L_.cub, L_.cub_bytes, L_.ctl,
                        s_, &L_.ctl->move_C, rg, &r9, std::move(pre), g.nnz,
                        g.heavy_rows > 0, L_.pinned);
                } else {
                    throw std::logic_error(
                        "leiden: directed refine cannot use UNIT weights");
                }
            } else {
                if constexpr (KW != WKind::U32) {
                    run_refine<false, KW>(
                        g.indptr, g.indices, w, g.khat, P, L_.persist.KS, g.n,
                        g.n, rp, L_.refine, cmap, L_.cub, L_.cub_bytes, L_.ctl,
                        s_, &L_.ctl->move_C, rg, &r9, std::move(pre), g.nnz,
                        g.heavy_rows > 0, L_.pinned);
                } else {
                    throw std::logic_error(
                        "leiden: undirected refine cannot use U32 weights");
                }
            }
            plan = aggregate_begin(g.indptr, g.indices, w, g.khat, g.kstr, g.n,
                                   g.nnz, cmap, opt, L_.aggregate, L_.arena,
                                   L_.cub, L_.cub_bytes, L_.ctl, s_, g.hub,
                                   std::move(r9));
        });
    }

    i64 cc_split(const LevelGraph& g, int* P) {
        run_cc_split(g.indptr, g.indices, g.runtime_w(), P, g.n, L_.final_,
                     L_.cub, L_.cub_bytes, L_.ctl, s_, g.nnz, g.heavy_rows > 0);
        return readback().n_components;
    }

    void launch_quality(const int* P, i64 C) {
        run_quality(g0_.indptr, g0_.indices, g0_.runtime_w(), g0_.khat, P, n_,
                    1, C, q_.two_m_hat, gamma_, L_.final_, L_.ctl, s_, g0_.nnz,
                    g0_.heavy_rows > 0, g0_.kstr, cpm_weights_);
    }
    Control quality(const int* P, i64 C) {
        launch_quality(P, C);
        return readback();
    }
    double eval_quality(const int* P, i64 C) {
        if (n_ <= 0 || q_.two_m_hat <= 0) return 0.0;
        return quality(P, C).q[0];
    }

    // Ranks P_in[0, n) among the ids its slice uses into P_out; returns C.
    i64 compact_slice(const int* P_in, i64 n, i64 C, int* P_out) {
        const FinalBufs& fb = L_.final_;
        cuda_check(cudaMemsetAsync(fb.flags, 0, (C + 1) * sizeof(int), s_),
                   "leiden: clear slice flags");
        drv_slice_flags_kernel<<<grid_items(n), kBlock, 0, s_>>>(
            P_in, n, C, fb.flags, L_.ctl);
        CUDA_CHECK_LAST_ERROR(drv_slice_flags_kernel);
        std::size_t tb = L_.cub_bytes;
        cuda_check(cub::DeviceScan::ExclusiveSum(
                       L_.cub, tb, fb.flags, fb.rank,
                       cub_items(C + 1, "slice compact"), s_),
                   "leiden: slice compact scan");
        drv_slice_relabel_kernel<<<grid_items(n), kBlock, 0, s_>>>(
            P_in, n, C, fb.rank, P_out, L_.ctl);
        CUDA_CHECK_LAST_ERROR(drv_slice_relabel_kernel);
        return readback().n_components;
    }

    // One iteration on the level-0 graph g0 with partition P0 (ids < id_bound).
    void leiden_iteration(const LevelGraph& g0, int* P0, i64 id_bound, int it,
                          bool vcycle, bool& moved) {
        L_.arena.reset();
        std::vector<LevelGraph> G;
        G.reserve(static_cast<std::size_t>(kMaxLevels) + 1);
        G.push_back(g0);
        if (g0.hub_ints > 0)  // level 0's hub scratch, for the iteration
            G[0].hub = HubScratch{L_.arena.push_bottom<int>(
                                      static_cast<std::size_t>(g0.hub_ints)),
                                  g0.hub_ints};
        const u32 uit = static_cast<u32>(it);
        int lvl = 0;
        i64 idb = id_bound;
        level_loop(G, lvl, idb, uit, moved);
        i64 Ccur = idb;
        project(G, lvl, vcycle, uit, Ccur, moved);
    }

    // The levels from G[lvl] up (lvl, idb: the last level and its id bound).
    void level_loop(std::vector<LevelGraph>& G, int& lvl, i64& idb, u32 uit,
                    bool& moved) {
        LevelArena& arena = L_.arena;
        u32 phase = kPhaseDown;
        int reentry = 0;
        u32 top_done = 0;  // TOP sweeps run at this level (cumulative)
        AggregateOptions opt;
        opt.stage1 = use_aux_graphs() ? &stage1_graph_ : nullptr;
        while (true) {
            LevelGraph& g = G[lvl];
            int* P = level_partition(lvl);
            const bool top = phase == kPhaseTop;
            std::vector<KernelCall> compact;
            MoveRun mr =
                launch_move(g, P, lvl, phase, top ? kTopSweeps : kMoveSweeps,
                            top ? top_done : 0, idb, uit, compact);
            // Refinement and AGGREGATE stage 1 launch before the host knows C
            // (one readback delivers C and SL2), except where C == n is likely
            // (TOP, singleton levels); C == n or no merge restores the arena.
            const bool speculate = !top && !(lvl > 0 && idb == g.n);
            const std::size_t mark = arena.bottom;
            int* cmap =
                speculate
                    ? arena.push_bottom<int>(static_cast<std::size_t>(g.n))
                    : nullptr;
            AggregatePlan plan;
            if (cmap) {  // COMPACT runs in refinement's graph
                launch_refine_begin(g, P, lvl, uit, cmap, opt, plan,
                                    std::move(compact));
            } else {
                launch_chain(compact, nullptr, s_);
            }
            Control c = readback();  // SL1 (+ SL2)
            finish_local_move(mr, c);
            if (mr.more_sweeps()) {  // TOP only (never speculated)
                if (cmap)
                    throw std::logic_error(
                        "leiden: refinement speculated on a deferred move");
                c = continue_move(g, P, mr);
            }
            if (c.move_C < 0)
                throw std::logic_error("leiden: COMPACT gated off at SL1");
            const MoveStats& st = mr.st;
            const i64 C = c.move_C;
            if (top) top_done += static_cast<u32>(st.sweeps);
            moved = moved || st.moves > 0;
            idb = C;
            LevelStep step = level_step(phase, C, g.n, cmap ? c.n_next : -1, -1,
                                        reentry, lvl);
            if (step == LevelStep::kVerifyTop ||
                step == LevelStep::kCertified) {
                if (cmap) {  // drop the speculative refinement / level
                    arena.release_top();
                    arena.restore(mark);
                }
                if (step == LevelStep::kVerifyTop) {  // all-active verification
                    phase = kPhaseTop;
                    continue;
                }
                break;  // certified gamma-separated top
            }
            if (step == LevelStep::kRefine) {  // not launched: launch it now
                cmap = arena.push_bottom<int>(static_cast<std::size_t>(g.n));
                launch_refine_begin(g, P, lvl, uit, cmap, opt, plan);
                c = readback();  // SL2
                step = level_step(phase, C, g.n, c.n_next, -1, reentry, lvl);
            }
            if (step == LevelStep::kReenterTop || step == LevelStep::kPieces) {
                arena.release_top();
                arena.restore(mark);  // drop the speculative level
                if (step == LevelStep::kReenterTop) {
                    ++reentry;
                    phase = kPhaseTop;
                    continue;
                }
                cmap = arena.push_bottom<int>(static_cast<std::size_t>(g.n));
                cuda_check(cudaMemcpyAsync(cmap, P, g.n * sizeof(int),
                                           cudaMemcpyDeviceToDevice, s_),
                           "leiden: fallback pieces");
                const i64 pieces = cc_split(g, cmap);
                step =
                    level_step(phase, C, g.n, c.n_next, pieces, reentry, lvl);
                if (step == LevelStep::kOutputPieces) {  // uncertified
                    cuda_check(cudaMemcpyAsync(P, cmap, g.n * sizeof(int),
                                               cudaMemcpyDeviceToDevice, s_),
                               "leiden: fallback partition");
                    arena.restore(mark);
                    idb = g.n;
                    break;
                }
                agg_set_n_next_kernel<<<1, 1, 0, s_>>>(L_.ctl, pieces);
                CUDA_CHECK_LAST_ERROR(agg_set_n_next_kernel);
                g.with_w([&](auto w) {
                    plan = aggregate_begin(g.indptr, g.indices, w, g.khat,
                                           g.kstr, g.n, g.nnz, cmap, opt,
                                           L_.aggregate, arena, L_.cub,
                                           L_.cub_bytes, L_.ctl, s_, g.hub);
                });
                c = readback();
            }
            if (c.gather_giant_count > 0) {
                aggregate_finish_giants(g.indptr, g.indices, g.runtime_w(), g.n,
                                        cmap, plan, opt, L_.aggregate, arena,
                                        L_.cub, L_.cub_bytes, L_.ctl, c, s_,
                                        L_.pinned);
                check_device_flags(c.flags);
            }
            const CoarseLevel lv = aggregate_finish(
                plan, c.n_next, c.nnz_next, c.coarse_hub_ints, L_.aggregate,
                arena, P, level_partition(lvl + 1), s_, g.kstr != nullptr,
                c.coarse_heavy_rows > 0);
            g.cmap = cmap;
            LevelGraph ng;
            ng.indptr = lv.indptr;
            ng.indices = lv.indices;
            ng.wf = lv.weights;
            ng.khat = lv.khat;
            ng.kstr = lv.kstr;
            ng.hub = lv.hub;
            ng.n = lv.n;
            ng.nnz = lv.nnz;
            ng.heavy_rows = c.coarse_heavy_rows;
            for (int k = 0; k < kNumClasses; ++k)
                ng.cls[k] = c.coarse_class_count[k];
            G.push_back(ng);  // (invalidates g)
            ++lvl;
            phase = kPhaseDown;
            reentry = 0;
            top_done = 0;
            if (step == LevelStep::kAggregateStop)  // kNN graphs need 5-12
                break;
        }
    }

    // Projection from level lvl down to level 0, with the V-cycle's UP
    // sweeps (Ccur: the id bound of the current level's partition).
    void project(std::vector<LevelGraph>& G, int lvl, bool vcycle, u32 uit,
                 i64& Ccur, bool& moved) {
        for (int lp = lvl - 1; lp >= 0; --lp) {
            const LevelGraph& g = G[lp];
            int* P = level_partition(lp);
            run_project(level_partition(lp + 1), g.cmap, g.n, P, s_);
            if (vcycle) {
                std::vector<KernelCall> compact;
                MoveRun mr = launch_move(g, P, lp, kPhaseUp, kVcycleSweeps, 0,
                                         Ccur, uit, compact);
                launch_chain(compact, nullptr, s_);
                const Control c = readback();  // SL1
                finish_local_move(mr, c);
                Ccur = c.move_C;
                moved = moved || mr.st.moves > 0;
            }
        }
    }
};

struct DriverInput {
    IdxPtr indptr;
    IdxPtr indices;
    const void* data = nullptr;
    const void* incoming = nullptr;
    bool data_f32 = true;
    bool host_input = false;
    i64 n = 0, nnz = 0;
    bool use_weights = true;
    bool directed = false;
    IngestInfo info;
    std::vector<double> gammas;
    std::vector<u32> seeds;
    const int* init = nullptr;  // compacted initial membership or null
    int* labels_out = nullptr;  // host [n_res][n]
    void* workspace = nullptr;  // null: size the workspace only
    std::size_t workspace_bytes = 0;
    bool size_if_small = false;  // return status "size" instead of throwing
    void* pinned = nullptr;
    const ArenaGrower* grow = nullptr;  // arena blocks (a run needs them)
};

// The layout follows from the input; a call without a workspace sizes it.
inline DriverResult run_leiden(const DriverInput& in, const DriverParams& dp,
                               cudaStream_t s) {
    if (in.directed && dp.cpm)
        throw std::invalid_argument(
            "leiden: incoming weights require modularity in the single-graph "
            "driver");
    throw_structure_errors(in.info.flags);
    if (in.info.flags & (kFlagNegative | kFlagNonFinite))
        throw std::invalid_argument(
            "leiden: adjacency weights must be finite and non-negative");
    if ((in.info.flags & kFlagNonCanonical) ||
        (!in.directed && (in.info.flags & kFlagAsymmetric)))
        throw std::invalid_argument(
            "leiden: input must be canonical and symmetric (run canonicalize / "
            "A + A.T first)");
    if (in.info.n_counted < 0 || in.info.n_counted >= kMaxCountedEntries)
        throw std::invalid_argument("leiden: nnz_counted out of range");
    DriverResult out;
    LayoutParams p;
    p.n = in.n;
    p.nnz = in.nnz;
    p.directed = in.directed;
    p.wkind = call_wkind(in.info, in.use_weights, in.data_f32, in.directed,
                         in.gammas, in.n, dp.cpm);
    p.idx64_input = in.indices.is64;
    p.host_input = in.host_input;
    const int R = n_replicas(in.info.n_counted ? in.nnz : 0, in.n,
                             dp.max_replicas, kReplicaNnzBudget);
    p.replicas = R;
    p.subrounds = kNumSubrounds;
    Layout L = make_layout(p, in.workspace);
    out.required_bytes = L.total;
    if (L.total > in.workspace_bytes) {
        if (in.workspace && !in.size_if_small)
            throw std::invalid_argument(
                "leiden: workspace too small for its layout");
        out.status = "size";
        return out;
    }
    L.pinned = in.pinned;
    L.arena.grow = in.grow;
    if (in.init && in.n > 0)
        check_initial_membership(in.init, in.n, L.ctl, L.pinned, s);
    LeidenDriver drv(L, dp, s);
    int s_prev = INT_MIN;
    for (std::size_t i = 0; i < in.gammas.size(); ++i) {
        const double gamma = in.gammas[i];
        int* labels = in.labels_out + static_cast<i64>(i) * in.n;
        ResolutionResult r;
        if (in.info.n_counted == 0 || (dp.cpm && gamma > in.info.wmax)) {
            r.n_clusters = in.n;
            std::iota(labels, labels + in.n, 0);
            out.res.push_back(std::move(r));
            continue;
        }
        const int sg =
            dp.cpm ? scale_for_cpm(in.info.n_counted, in.info.wmax, in.n, gamma)
                   : scale_for_gamma(scale_s0(in.info.n_counted, in.info.wmax),
                                     gamma);
        if (sg != s_prev) {  // I2 (+ I4) for the new scale
            drv.set_level0(
                run_quantize(in.indptr, in.indices, in.data, in.data_f32, in.n,
                             in.nnz, in.use_weights, gamma, in.info, L,
                             ClassThresholds{}, s, in.incoming, dp.cpm),
                in.n, in.nnz,
                CpmWeights{in.data, in.data_f32, in.use_weights,
                           in.info.n_counted == in.nnz});
            s_prev = sg;
        }
        drv.run_resolution(gamma, in.seeds[i], in.init, R, labels, r);
        out.res.push_back(std::move(r));
    }
    return out;
}

template <typename T>
using optional_gpu_array = std::optional<nb::ndarray<T, nb::c_contig>>;
// The labels: host int32 [n_res][n], each row copied as its resolution ends.
using host_labels = std::optional<
    nb::ndarray<int, nb::numpy, nb::ndim<2>, nb::c_contig, nb::device::cpu>>;

struct RestoreDevice {
    int prev = 0;
    bool switched = false;
    ~RestoreDevice() {
        if (switched) cudaSetDevice(prev);
    }
};

// Arena blocks from Python: alloc(nbytes, device) -> pointer, free(pointer),
// called with the GIL; their exceptions (MemoryError, KeyboardInterrupt)
// propagate unchanged. The caller keeps both callbacks alive for the call.
inline ArenaGrower python_grower(nb::handle alloc, nb::handle free, int device,
                                 cudaStream_t sync = nullptr) {
    ArenaGrower g;
    g.alloc = [alloc, free, device](std::size_t bytes) -> void* {
        nb::gil_scoped_acquire gil;
        const std::uintptr_t addr =
            nb::cast<std::uintptr_t>(alloc(bytes, device));
        if (addr == 0 || addr % kAlign != 0) {
            if (addr != 0) free(addr);
            throw std::invalid_argument("leiden: arena block must be " +
                                        std::to_string(kAlign) +
                                        "-byte aligned");
        }
        return reinterpret_cast<void*>(addr);
    };
    g.free = [free, device, sync](void* p) {
        cudaError_t sync_err = cudaSuccess;
        const char* err_what = nullptr;
        if (sync) {
            RestoreDevice restore;
            sync_err = cudaGetDevice(&restore.prev);
            if (sync_err != cudaSuccess) {
                err_what = "leiden: current device";
            } else {
                if (restore.prev != device) {
                    sync_err = cudaSetDevice(device);
                    if (sync_err != cudaSuccess) {
                        err_what = "leiden: set device";
                    } else {
                        restore.switched = true;
                    }
                }
                if (sync_err == cudaSuccess) {
                    sync_err = cudaStreamSynchronize(sync);
                    if (sync_err != cudaSuccess)
                        err_what = "leiden: arena free sync";
                }
            }
        }
        {
            nb::gil_scoped_acquire gil;
            free(reinterpret_cast<std::uintptr_t>(p));
        }
        if (sync_err != cudaSuccess) cuda_check(sync_err, err_what);
    };
    g.free_nothrow = [free, device, sync](void* p) noexcept {
        try {
            if (sync) {
                RestoreDevice restore;
                if (cudaGetDevice(&restore.prev) == cudaSuccess) {
                    if (restore.prev != device &&
                        cudaSetDevice(device) == cudaSuccess) {
                        restore.switched = true;
                    }
                    cudaStreamSynchronize(sync);
                }
                cudaGetLastError();
            }
            nb::gil_scoped_acquire gil;
            nb::error_scope scope;
            try {
                free(reinterpret_cast<std::uintptr_t>(p));
            } catch (nb::python_error& e) {
                e.discard_as_unraisable(free);
            }
        } catch (...) {
        }
    };
    return g;
}

inline int check_max_replicas(int r) {
    if (r < 1 || r > kMaxReplicas)
        throw std::invalid_argument("max_replicas must be in [1, 4]");
    return r;
}

// One `leiden` call with driver parameters `dp` (runtime-dispatched input).
inline DriverResult call_leiden(
    const any_ro_array& indptr, const any_ro_array& indices,
    const any_ro_array& data, bool use_weights, const nb::dict& check,
    optional_gpu_array<std::uint8_t>& workspace, std::uintptr_t pinned,
    host_labels& labels_out, const std::vector<double>& resolutions,
    const std::vector<std::uint32_t>& seeds,
    const optional_gpu_array<const int>& init, const DriverParams& dp,
    std::uintptr_t stream, const nb::object& arena_alloc,
    const nb::object& arena_free, bool size_if_small = false,
    const std::optional<any_ro_array>& incoming = std::nullopt) {
    if (indptr.ndim() != 1 || indptr.size() < 1)
        throw std::invalid_argument("indptr must be 1-D with n + 1 entries");
    const i64 n = static_cast<i64>(indptr.size()) - 1;
    const i64 nnz = static_cast<i64>(indices.size());
    if (static_cast<i64>(data.size()) != nnz)
        throw std::invalid_argument("data and indices must have equal length");
    if (n >= kMaxVertices - 1)
        throw std::invalid_argument("leiden: n must be < 2^30 - 1");
    const bool host = check_csr_devices(indptr, indices, data);
    const int device = current_cuda_device();
    const IdxPtr ip = check_idx_array(indptr, "indptr");
    const IdxPtr ix = check_idx_array(indices, "indices");
    const bool data_f32 = check_data_is_f32(data);
    if (incoming) {
        const bool in_host = incoming->device_type() == nb::device::cpu::value;
        if (incoming->ndim() != 1 ||
            static_cast<i64>(incoming->size()) != nnz ||
            incoming->dtype() != data.dtype())
            throw std::invalid_argument(
                "incoming must match the shape and dtype of data");
        if (host) {
            if (!in_host)
                throw std::invalid_argument(
                    "incoming must match the device of data");
        } else {
            check_gpu_array_device(*incoming, device, "incoming");
        }
        if (incoming->size() > 0)
            check_ptr_alignment(incoming->data(),
                                data_f32 ? alignof(float) : alignof(double),
                                "incoming");
    }
    if (workspace) {
        check_gpu_array_device(*workspace, device, "workspace");
        if (workspace->size() > 0)
            check_ptr_alignment(workspace->data(), kAlign, "workspace");
    }
    if (init) {
        check_gpu_array_device(*init, device, "initial_membership");
        if (init->size() > 0)
            check_ptr_alignment(init->data(), alignof(int),
                                "initial_membership");
    }
    if (pinned != 0)
        check_ptr_alignment(reinterpret_cast<const void*>(pinned),
                            alignof(Control), "pinned");
    const std::size_t n_res = resolutions.size();
    if (n_res == 0 || seeds.size() != n_res)
        throw std::invalid_argument(
            "one seed per resolution (at least one) is required");
    for (double g : resolutions) check_gamma(g);
    if (workspace.has_value() != labels_out.has_value())
        throw std::invalid_argument("workspace and labels_out go together");
    if (labels_out &&
        (labels_out->ndim() != 2 || labels_out->shape(0) != n_res ||
         static_cast<i64>(labels_out->shape(1)) != n))
        throw std::invalid_argument(
            "labels_out must have shape (len(resolutions), n)");
    if (labels_out && labels_out->size() > 0)
        check_ptr_alignment(labels_out->data(), alignof(int), "labels_out");
    if (init && static_cast<i64>(init->size()) != n)
        throw std::invalid_argument("initial_membership must have n entries");
    if (!(dp.n_iterations == -1 ||
          (dp.n_iterations >= 1 && dp.n_iterations < (1 << 16))))
        throw std::invalid_argument(
            "n_iterations must be a positive integer or -1");
    DriverInput in;
    in.indptr = ip;
    in.indices = ix;
    in.data = data.data();
    in.incoming = incoming ? incoming->data() : nullptr;
    in.data_f32 = data_f32;
    in.host_input = host;
    in.n = n;
    in.nnz = nnz;
    in.use_weights = use_weights;
    in.directed = incoming.has_value();
    in.info = info_from_dict(check);
    in.gammas = resolutions;
    in.seeds.assign(seeds.begin(), seeds.end());
    in.init = init ? init->data() : nullptr;
    in.labels_out = labels_out ? labels_out->data() : nullptr;
    in.workspace = workspace ? workspace->data() : nullptr;
    in.workspace_bytes = workspace ? workspace->size() : 0;
    in.size_if_small = size_if_small;
    in.pinned = reinterpret_cast<void*>(pinned);
    if (workspace && (arena_alloc.is_none() || arena_free.is_none()))
        throw std::invalid_argument("a run needs arena_alloc and arena_free");
    const ArenaGrower grower = python_grower(arena_alloc, arena_free, device);
    in.grow = &grower;
    const auto s = (cudaStream_t)stream;
    std::optional<CupyStreamScope> stream_scope;
    if (workspace) stream_scope.emplace(s);
    nb::gil_scoped_release release;
    return run_synced(s, [&] {
        DriverResult r = run_leiden(in, dp, s);
        if (r.status == "ok")
            cuda_check(cudaStreamSynchronize(s), "leiden: final sync");
        return r;
    });
}

inline nb::dict result_dict(const DriverResult& r) {
    nb::dict d;
    d["status"] = r.status;
    if (r.status != "ok") {
        d["required_bytes"] = r.required_bytes;
        return d;
    }
    nb::list q, k;
    for (const ResolutionResult& x : r.res) {
        q.append(x.modularity);
        k.append(x.n_clusters);
    }
    d["modularity"] = q;
    d["n_clusters"] = k;
    return d;
}

inline void register_api(nb::module_& m) {
    register_ingest(m);

    m.attr("PINNED_BYTES") = kPinnedBytes;
    // Replica copies of the first iteration for nnz_counted counted entries
    // among n vertices.
    m.def(
        "n_replicas",
        [](long long nnz_counted, long long n, int max_replicas) {
            return n_replicas(nnz_counted, n, check_max_replicas(max_replicas),
                              kReplicaNnzBudget);
        },
        "nnz_counted"_a, "n"_a, "max_replicas"_a = kMaxReplicas);

    // Every resolution of the call. `check`: ingest_check's result for exactly
    // these arrays; `labels_out`: host (len(resolutions), n) int32. Without
    // `workspace` the call only sizes it (status "size", required_bytes); a run
    // takes arena_alloc(nbytes, device) -> pointer and arena_free(pointer),
    // whose allocator must order the blocks on `stream` (CuPy's: its current
    // stream).
    m.def(
        "leiden",
        [](any_ro_array indptr, any_ro_array indices, any_ro_array data,
           bool use_weights, nb::dict check,
           optional_gpu_array<std::uint8_t> workspace, std::uintptr_t pinned,
           host_labels labels_out, std::vector<double> resolutions,
           std::vector<std::uint32_t> seeds, int n_iterations,
           optional_gpu_array<const int> initial_membership, int max_replicas,
           std::uintptr_t stream, nb::object arena_alloc, nb::object arena_free,
           bool size_if_small, std::optional<any_ro_array> incoming, bool cpm) {
            DriverParams dp;
            dp.n_iterations = n_iterations;
            dp.max_replicas = check_max_replicas(max_replicas);
            dp.cpm = cpm;
            return result_dict(call_leiden(
                indptr, indices, data, use_weights, check, workspace, pinned,
                labels_out, resolutions, seeds, initial_membership, dp, stream,
                arena_alloc, arena_free, size_if_small, incoming));
        },
        "indptr"_a.noconvert(), nb::kw_only(), "indices"_a.noconvert(),
        "data"_a.noconvert(), "use_weights"_a, "check"_a,
        "workspace"_a.noconvert().none() = nb::none(), "pinned"_a = 0,
        "labels_out"_a.noconvert().none() = nb::none(), "resolutions"_a,
        "seeds"_a, "n_iterations"_a,
        "initial_membership"_a.noconvert().none() = nb::none(),
        "max_replicas"_a = kMaxReplicas, "stream"_a = 0,
        "arena_alloc"_a = nb::none(), "arena_free"_a = nb::none(),
        "size_if_small"_a = false, "incoming"_a.noconvert().none() = nb::none(),
        "cpm"_a = false);
}

}  // namespace leiden

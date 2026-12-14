#pragma once

// Workspace layout, carved from one device buffer per call: control, cub,
// phase (Move / Refine / Aggregate / Final buffers, aliased: disjoint
// lifetimes), persist (partitions, K_S), level0 (offsets, index / weight
// copies, W0q, k_hat), union (replicas) and the arena's region (cmap_0); the
// arena grows by device blocks of the caller's allocator (LevelArena).

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "numerics.cuh"

namespace leiden {

constexpr std::size_t kAlign = 256;

inline std::size_t align_up(std::size_t x, std::size_t a = kAlign) {
    return (x + a - 1) / a * a;
}

// Control block, read back through a pinned buffer.
enum : u32 {
    kFlagNegative = 1u << 0,      // w < 0 (use_weights)
    kFlagNonFinite = 1u << 1,     // NaN / Inf (use_weights)
    kFlagNonCanonical = 1u << 2,  // u_j <= u_{j-1} within a row
    kFlagAsymmetric = 1u << 3,    // h_fwd != h_rev
    kFlagBadIndex = 1u << 4,      // column index outside [0, n)
    kFlagBadIndptr = 1u << 5,     // indptr not monotone / wrong ends
    kFlagUnitZero = 1u << 6,      // unit weights with off-diagonal zeros
    kFlagRowTooLong = 1u << 7,    // a row with >= 2^31 stored entries
    kFlagBadLabel = 1u << 8,      // community id out of range
    kFlagHasHeavy = 1u << 26,     // internal: >= 1 row with deg > kHeavyRowDeg
};

constexpr int kMaxSubrounds = kNumSubrounds;
constexpr int kSweepChunk = 4;  // sweeps per launch chunk
constexpr std::size_t kMoveStateBytes = 256;

struct alignas(16) Control {
    u32 flags;
    u32 pad0;
    u64 wmax_bits;  // max counted weight, IEEE bits of the input dtype
    u64 h_fwd;      // order-free symmetry fingerprints (wrapping sums)
    u64 h_rev;
    i64 n_counted;  // nnz_c
    i64 n_upper;    // counted entries with v < u
    i64 two_m_hat;
    i64 class_count[kNumClasses];
    i64 hub_ints;      // level 0: scratch of its hub rows (hub_ints, I2)
    i64 heavy_rows;    // level 0: rows with deg > kHeavyRowDeg
    i64 n_components;  // C after a CC split / compaction
    i64 l_hat[kMaxReplicas];
    double sum_t[kMaxReplicas];
    double q[kMaxReplicas];
    i64 n_next;
    // read back at SL2 with n_next; zeroed by the kernel that starts each
    int tree_list_count[4];    // R5: thread / warp / large / giant trees
    int gather_list_count[3];  // A2: warp / block / wide-warp gathers
    int giant_min_fail;        // R8 giant-tree commit min failing position
    int gather_giant_count;    // A3 giant coarse windows deferred to sort
    i64 gather_giant_win;      // total window edges of deferred giant gathers
    i64 nnz_next;
    i64 coarse_class_count[kNumClasses];
    i64 coarse_hub_ints;    // the next level's hub scratch
    i64 coarse_heavy_rows;  // the next level's rows with deg > kHeavyRowDeg
    // LOCAL_MOVE results of the caller's next readback (no per-sweep sync)
    i64 move_C;                   // C after COMPACT
    int move_err;                 // kMoveErr* bits
    int refine_large_members;     // R5: owned large-tree member count
                                  // (partitioned)
    unsigned long long hub_next;  // HubScratch::next of this Control's level
    // movers per (sweep of the current chunk, sub-round)
    int sweep_movers[kSweepChunk][kMaxSubrounds];
};
static_assert(sizeof(Control) <= 4096, "Control block must fit in 4 KB");
constexpr std::size_t kControlBytes = 4096;
// The rest of the control region: small i64 values a partitioned run reads
// back (partition.cuh).
constexpr std::size_t kScratchOffset = 2048;
constexpr int kScratchValues = (kControlBytes - kScratchOffset) / 8;
static_assert(sizeof(Control) <= kScratchOffset,
              "Control overlaps the scratch");

inline i64* ctl_scratch(Control* ctl) {
    return reinterpret_cast<i64*>(reinterpret_cast<char*>(ctl) +
                                  kScratchOffset);
}

// Python passes a pinned buffer of PINNED_BYTES (null: pageable, slower).
constexpr std::size_t kPinnedBytes = 4096;
static_assert(sizeof(Control) <= kPinnedBytes, "Control must fit PINNED_BYTES");

inline Control read_control(const Control* d_ctl, cudaStream_t s,
                            void* pinned = nullptr) {
    Control h;
    void* dst = pinned ? pinned : static_cast<void*>(&h);
    cuda_check(
        cudaMemcpyAsync(dst, d_ctl, sizeof(Control), cudaMemcpyDeviceToHost, s),
        "leiden: control readback");
    cuda_check(cudaStreamSynchronize(s), "leiden: control sync");
    if (pinned) std::memcpy(&h, pinned, sizeof(Control));
    return h;
}

inline void clear_control(Control* d_ctl, cudaStream_t s) {
    cuda_check(cudaMemsetAsync(d_ctl, 0, sizeof(Control), s),
               "leiden: control clear");
}

// One code path for sizing (base == nullptr) and carving.
struct Carver {
    char* base = nullptr;
    std::size_t off = 0;

    template <typename T>
    T* take(std::size_t count) {
        off = align_up(off);
        T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
        off += count * sizeof(T);
        return p;
    }
    char* bytes(std::size_t n) {
        return take<char>(n);
    }
    std::size_t used() const {
        return align_up(off);
    }
};

struct LayoutParams {
    i64 n = 0;    // level-0 vertices (one copy)
    i64 nnz = 0;  // stored entries of the input
    WKind wkind = WKind::F32;
    bool host_input = false;     // host arrays: level-0 device copies
    bool idx64_input = false;    // int64 indices: int32 level-0 copy
    bool borrow_indptr = false;  // the input already owns device int64 offsets
    bool partitioned = false;    // multi-GPU partitioned run (sharded buffers)
    i64 n_local = -1;            // owned rows of this partition (-1: n_union)
    int replicas = 1;
    int subrounds = kNumSubrounds;

    i64 n_union() const {
        return static_cast<i64>(replicas) * n;
    }
    i64 n_owned() const {
        return n_local >= 0 ? n_local : n_union();
    }
    i64 nnz_union() const {
        return static_cast<i64>(replicas) * nnz;
    }

    void validate() const {
        if (n < 0 || nnz < 0)
            throw std::invalid_argument("n and nnz must be >= 0");
        if (replicas < 1 || replicas > kMaxReplicas)
            throw std::invalid_argument("replicas must be in [1, 4]");
        if (n_union() >= kMaxVertices - 1)
            throw std::invalid_argument(
                "graph too large: replicas * n must be < 2^30 - 1");
        if (n_local > n_union())
            throw std::invalid_argument("n_local must be <= replicas * n");
        if (subrounds < 1 || subrounds > kMaxSubrounds)
            throw std::invalid_argument("subrounds must be in [1, 4]");
    }
};

// Segments of the large trees for DeviceSegmentedSort (shared by cub_temp_bytes
// and kernels_refine.cuh so CUB instantiates only one offset-iterator variant).
struct LargeSegmentBegin {
    const int* list;
    const int* count;
    const int* offset;
    __host__ __device__ int operator()(int i) const {
        return i < *count ? offset[list[i]] : 0;
    }
};
struct LargeSegmentEnd {
    const int* list;
    const int* count;
    const int* offset;
    __host__ __device__ int operator()(int i) const {
        return i < *count ? offset[list[i] + 1] : 0;
    }
};

// CCCL 2.x (cu12 wheels) takes `int num_items` in some algorithms.
inline int cub_items(i64 n, const char* what) {
    if (n < 0 || n >= (1ll << 31))
        throw std::invalid_argument(std::string("leiden: ") + what +
                                    ": CUB item count must be < 2^31");
    return static_cast<int>(n);
}

// Largest temp storage of the CUB calls and the graph-friendly scans' tiles.
inline std::size_t cub_temp_bytes(i64 n_u) {
    const i64 n2 = 2 * n_u + 2;
    std::size_t best = 0, b = 0;
    auto take = [&](cudaError_t e, const char* what) {
        cuda_check(e, what);
        best = std::max(best, b);
        b = 0;
    };
    int* i32 = nullptr;
    i64* i64p = nullptr;
    u64* u64p = nullptr;
    take(cub::DeviceScan::ExclusiveSum(nullptr, b, i32, i32,
                                       cub_items(n2, "scan query")),
         "leiden: cub scan int32 query");
    take(cub::DeviceScan::ExclusiveSum(nullptr, b, i64p, i64p,
                                       cub_items(n_u + 2, "scan query")),
         "leiden: cub scan int64 query");
    if (n_u > 0) {
        const int items = cub_items(n_u, "sort query");
        take(cub::DeviceRadixSort::SortPairs(nullptr, b, u64p, u64p, i32, i32,
                                             items, 0, 64),
             "leiden: cub radix sort query");
        take(cub::DeviceRadixSort::SortPairs(nullptr, b, u64p, u64p, i32, i32,
                                             items, 0, 34),
             "leiden: cub giant-tree radix sort query");
        auto seg_begin = thrust::make_transform_iterator(
            thrust::counting_iterator<int>(0),
            LargeSegmentBegin{nullptr, nullptr, nullptr});
        auto seg_end = thrust::make_transform_iterator(
            thrust::counting_iterator<int>(0),
            LargeSegmentEnd{nullptr, nullptr, nullptr});
        take(cub::DeviceSegmentedSort::SortPairs(nullptr, b, u64p, u64p, i32,
                                                 i32, items, items, seg_begin,
                                                 seg_end),
             "leiden: cub segmented sort query");
    }
    best = std::max(best, static_cast<std::size_t>(8 * (n2 / 4096 + 2)));
    return best;
}

// LOCAL_MOVE + COMPACT; community ids lie in [0, 2 n_U).
struct MoveBufs {
    i64* K = nullptr;      // [2 n_U] community volumes
    int* csize = nullptr;  // [2 n_U] vertices per community
    int* rank = nullptr;   // [2 n_U + 2] COMPACT ranks (/ bitmaps on 1-GPU)
    int* defer_slot = nullptr;  // [n_U] deferred activation target
    i64* dest = nullptr;        // [n_U] (stamp << 32) | community (1-GPU only)
    int* buckets = nullptr;     // [S * n_owned] per sub-round vertex lists
    i64 buckets_cap = 0;        // n_owned per sub-round
    int* bucket_count = nullptr;    // [S * kNumClasses]
    int* movers = nullptr;          // [n_U] (1-GPU only)
    unsigned char* desc = nullptr;  // MoveState
    // Partitioned-mode fused packed-mover & bitmap buffers (null on 1-GPU):
    // - packed_send: [n_owned] local M2 packed (v << 32) | code
    // - xbuf: [xbuf_cap] global packed movers recv buffer (spills if > cap)
    // - bitmaps: [5 * ceil(n_U / 32)] u32 for bm0, bm1, ap, ap_in, ap_scr
    // During COMPACT, `rank` aliases sweep-only buffers (defer_slot..xbuf).
    u64* packed_send = nullptr;
    i64 packed_send_cap = 0;
    u64* xbuf = nullptr;
    i64 xbuf_cap = 0;
    u32* bitmaps = nullptr;
    i64 bitmap_words = 0;

    void carve(Carver& c, i64 n_u, int S, i64 n_owned = -1,
               bool partitioned = false) {
        const i64 nl = n_owned >= 0 ? n_owned : n_u;
        K = c.take<i64>(2 * n_u);
        csize = c.take<int>(2 * n_u);
        if (!partitioned) {
            rank = c.take<int>(2 * n_u + 2);
            defer_slot = c.take<int>(n_u);
            dest = c.take<i64>(n_u);
            buckets = c.take<int>(static_cast<std::size_t>(S) * nl);
            buckets_cap = nl;
            bucket_count =
                c.take<int>(static_cast<std::size_t>(S) * kNumClasses);
            movers = c.take<int>(n_u);
            desc = c.take<unsigned char>(kMoveStateBytes);
            packed_send = nullptr;
            packed_send_cap = 0;
            xbuf_cap = 0;
            xbuf = nullptr;
            bitmaps = nullptr;
            bitmap_words = 0;
            return;
        }
        // Partitioned mode: sweep-only buffers alias COMPACT's `rank`.
        const i64 words = (n_u + 31) / 32;
        bitmap_words = words;
        bitmaps = c.take<u32>(static_cast<std::size_t>(5) *
                              static_cast<std::size_t>(words));
        bucket_count = c.take<int>(static_cast<std::size_t>(S) * kNumClasses);
        desc = c.take<unsigned char>(kMoveStateBytes);
        const std::size_t alias_start = c.used();
        std::size_t alias_end = alias_start;
        {
            Carver sw{c.base, alias_start};
            defer_slot = sw.take<int>(n_u);
            buckets = sw.take<int>(static_cast<std::size_t>(S) * nl);
            buckets_cap = nl;
            packed_send_cap = nl;
            packed_send = sw.take<u64>(static_cast<std::size_t>(nl));
            xbuf_cap = std::min<i64>(n_u, n_u / S + 32);
            xbuf = sw.take<u64>(static_cast<std::size_t>(xbuf_cap));
            alias_end = std::max(alias_end, sw.used());
        }
        {
            Carver cmp{c.base, alias_start};
            rank = cmp.take<int>(2 * n_u + 2);
            alias_end = std::max(alias_end, cmp.used());
        }
        c.off = alias_end;
        dest = nullptr;
        movers = nullptr;
    }
};

// PLEIDEN_R (R9 moves cmap into the level stack: AGGREGATE aliases these).
struct RefineBufs {
    i64* ext = nullptr;  // all [n_U] unless noted
    i64* inner = nullptr;
    unsigned char* U = nullptr;
    unsigned char* flipped = nullptr;
    int* hn = nullptr;
    int* root = nullptr;
    int* tree_count = nullptr;   // [n_U + 2] (partitioned: [n_owned + 2])
    int* tree_offset = nullptr;  // [n_U + 2] (partitioned: [n_owned + 2])
    int* members = nullptr;
    int* r = nullptr;
    int* cid = nullptr;          // [n_U + 2]
    u64* sort_keys_a = nullptr;  // segmented sort of trees > 32 (1-GPU only)
    u64* sort_keys_b = nullptr;  // aliases hn + root (1-GPU only)
    int* sort_vals_a = nullptr;  // (1-GPU only)
    int* sort_vals_b = nullptr;  // aliases members (1-GPU only)
    int* tree_list = nullptr;    // thread class front, warp class back
    int* large_list = nullptr;   // trees > 32
    i64 local_cap = 0;           // capacity of partitioned local arrays

    void carve(Carver& c, i64 n_u, i64 n_owned = -1, bool partitioned = false) {
        if (!partitioned) {
            local_cap = n_u;
            tree_list = c.take<int>(n_u);
            large_list = c.take<int>(n_u);
            ext = c.take<i64>(n_u);
            inner = c.take<i64>(n_u);
            U = c.take<unsigned char>(n_u);
            flipped = c.take<unsigned char>(n_u);
            // hn, root, members are dead once tree_commit_warp finishes and
            // refine_large starts, so sort_keys_b (8 n_u) and sort_vals_b
            // (4 n_u) safely alias that 12 n_u region.
            const std::size_t dead_start = c.used();
            hn = c.take<int>(n_u);
            root = c.take<int>(n_u);
            members = c.take<int>(n_u);
            const std::size_t dead_end = c.used();
            {
                Carver alias{c.base, dead_start};
                sort_keys_b = alias.take<u64>(n_u);
                sort_vals_b = alias.take<int>(n_u);
                c.off = std::max(dead_end, alias.used());
            }
            tree_count = c.take<int>(n_u + 2);
            tree_offset = c.take<int>(n_u + 2);
            r = c.take<int>(n_u);
            cid = c.take<int>(n_u + 2);
            sort_keys_a = c.take<u64>(n_u);
            sort_vals_a = c.take<int>(n_u);
            return;
        }
        // Partitioned mode: R8 is partitioned by root in [v0, v1), so
        // tree_list, large_list, tree_count, tree_offset scale with n_owned,
        // and large/giant sort buffers are allocated dynamically only for the
        // owned large-tree members L_p.
        const i64 nl = n_owned >= 0 ? n_owned : n_u;
        local_cap = nl;
        tree_list = c.take<int>(nl);
        large_list = c.take<int>(nl);
        tree_count = c.take<int>(nl + 2);
        tree_offset = c.take<int>(nl + 2);
        ext = c.take<i64>(n_u);
        inner = c.take<i64>(n_u);
        U = c.take<unsigned char>(n_u);
        flipped = c.take<unsigned char>(n_u);
        hn = c.take<int>(n_u);
        root = c.take<int>(n_u);
        members = c.take<int>(n_u);
        r = c.take<int>(n_u);
        cid = c.take<int>(n_u + 2);
        sort_keys_a = nullptr;
        sort_keys_b = nullptr;
        sort_vals_a = nullptr;
        sort_vals_b = nullptr;
    }
};

struct AggregateBufs {
    int* member_count = nullptr;  // [n_U + 2]
    int* member_start = nullptr;  // [n_U + 2] (aliases mg_scratch when part.)
    i64* mg_scratch = nullptr;    // [n_U + 2] A2/A4 i64 scratch (partitioned)
    int* members = nullptr;       // [n_owned]
    i64 members_cap = 0;
    i64* window = nullptr;         // [n_U + 2] sum of member degrees
    i64* window_offset = nullptr;  // [n_U + 2]
    i64* cdeg = nullptr;           // [n_U + 2] coarse row lengths
    int* clist = nullptr;          // [n_U] warp class front, block class back
    int* clist_wide = nullptr;     // [n_U] wide-warp class
    i64* khat_next = nullptr;      // [n_U + 2] member sums of k_hat (1-GPU)
    i64* indptr_next = nullptr;    // [n_U + 2] scan of cdeg

    void carve(Carver& c, i64 n_u, i64 n_owned = -1, bool partitioned = false) {
        const i64 nl = n_owned >= 0 ? n_owned : n_u;
        member_count = c.take<int>(n_u + 2);
        if (partitioned) {
            mg_scratch = c.take<i64>(n_u + 2);
            member_start = reinterpret_cast<int*>(mg_scratch);
        } else {
            mg_scratch = nullptr;
            member_start = c.take<int>(n_u + 2);
        }
        members = c.take<int>(nl);
        members_cap = nl;
        window = c.take<i64>(n_u + 2);
        window_offset = c.take<i64>(n_u + 2);
        cdeg = c.take<i64>(n_u + 2);
        clist = c.take<int>(n_u);
        clist_wide = c.take<int>(n_u);
        if (partitioned) {
            // Partitioned A1 sets write_khat=false, and `window` is dead once
            // scanned into `window_offset` before `indptr_next` is written.
            khat_next = nullptr;
            indptr_next = window;
        } else {
            khat_next = c.take<i64>(n_u + 2);
            indptr_next = c.take<i64>(n_u + 2);
        }
    }
};

// CC split, Q, labels (sequential stages on the same stream; disjoint sets
// alias cleanly while keeping cc_split's parent/flags/rank disjoint from
// keys_in, which partitioned cc_split uses as merge scratch).
struct FinalBufs {
    int* parent = nullptr;  // all [n_U] unless noted
    int* flags = nullptr;   // [n_U + 2]
    int* rank = nullptr;    // [n_U + 2]
    i64* K = nullptr;
    double* t = nullptr;
    int* rep = nullptr;  // replica mask of each community (R > 1)
    int* size = nullptr;
    int* minv = nullptr;
    u64* keys_in = nullptr;
    u64* keys_out = nullptr;
    int* vals_in = nullptr;
    int* vals_out = nullptr;
    int* label_of = nullptr;

    void carve(Carver& c, i64 n_u) {
        static_assert(
            std::is_same_v<decltype(parent), decltype(size)> &&
                std::is_same_v<decltype(flags), decltype(minv)> &&
                std::is_same_v<decltype(rank), decltype(label_of)>,
            "FinalBufs Stage 1 (parent, flags, rank) and Stage 3 (size, minv, "
            "label_of) must have identical types so keys_in lands at the same "
            "offset");
        const std::size_t start = c.used();
        std::size_t best = start;
        // Stage 1: cc_split (parent, flags, rank, plus keys_in as merge
        // scratch)
        {
            Carver g{c.base, start};
            parent = g.take<int>(n_u);
            flags = g.take<int>(n_u + 2);
            rank = g.take<int>(n_u + 2);
            keys_in = g.take<u64>(n_u);
            best = std::max(best, g.used());
        }
        // Stage 2: quality (K, t, rep)
        {
            Carver g{c.base, start};
            K = g.take<i64>(n_u);
            t = g.take<double>(n_u);
            rep = g.take<int>(n_u);
            best = std::max(best, g.used());
        }
        // Stage 3: rank_labels (size, minv, keys_in, keys_out, vals_in,
        // vals_out, label_of) — keep keys_in at the same offset as Stage 1
        {
            Carver g{c.base, start};
            size = g.take<int>(n_u);
            minv = g.take<int>(n_u + 2);
            label_of = g.take<int>(n_u + 2);
            // keys_in already placed right after 3*int arrays in Stage 1
            u64* keys_in_stage3 = g.take<u64>(n_u);
            if (keys_in_stage3 != keys_in)
                throw std::logic_error(
                    "FinalBufs::carve: Stage 3 keys_in offset mismatch");
            keys_out = g.take<u64>(n_u);
            vals_in = g.take<int>(n_u);
            vals_out = g.take<int>(n_u);
            best = std::max(best, g.used());
        }
        c.off = best;
    }
};

struct PersistBufs {
    int* P0 = nullptr;      // [n_U] partition carried across iterations
    int* P_best = nullptr;  // [n] best connected partition across iterations
    int* Pa = nullptr;  // [n_U] ping-pong partitions of the levels (single-GPU)
    int* Pb = nullptr;
    i64* KS = nullptr;  // [n_U] K_S after COMPACT

    void carve(Carver& c, i64 n_u, i64 n, bool alloc_coarse = true) {
        P0 = c.take<int>(n_u);
        P_best = c.take<int>(n);
        Pa = alloc_coarse ? c.take<int>(n_u) : nullptr;
        Pb = alloc_coarse ? c.take<int>(n_u) : nullptr;
        KS = c.take<i64>(n_u);
    }
};

struct Level0Bufs {
    i64* indptr = nullptr;   // [n_owned + 1]
    int* indices = nullptr;  // [nnz] (null: device int32 input read in place)
    float* wf32 = nullptr;   // [nnz] fp32 copy of host input
    i64* wq = nullptr;       // [nnz] W0q
    i64* khat = nullptr;     // [n]

    void carve(Carver& c, const LayoutParams& p) {
        const bool need_idx = p.idx64_input || p.host_input;
        const i64 n_ip = p.partitioned ? p.n_owned() : p.n;
        indptr = p.borrow_indptr ? nullptr : c.take<i64>(n_ip + 1);
        indices = need_idx ? c.take<int>(p.nnz) : nullptr;
        wf32 = (p.host_input && p.wkind == WKind::F32) ? c.take<float>(p.nnz)
                                                       : nullptr;
        wq = p.wkind == WKind::I64 ? c.take<i64>(p.nnz) : nullptr;
        khat = c.take<i64>(p.n);
    }
};

// Replica union: vertex r n + v, edges shifted by r n. An I64 layout also
// serves F32 resolutions, so its union carries both weight arrays.
struct UnionBufs {
    i64* indptr = nullptr;   // [R n + 1]
    int* indices = nullptr;  // [R nnz]
    float* wf32 = nullptr;   // [R nnz]
    i64* wq = nullptr;       // [R nnz]
    i64* khat = nullptr;     // [R n]

    void carve(Carver& c, const LayoutParams& p) {
        if (p.replicas <= 1) return;
        const i64 nu = p.n_union(), eu = p.nnz_union();
        const bool i64w = p.wkind == WKind::I64;
        indptr = c.take<i64>(nu + 1);
        indices = c.take<int>(eu);
        wf32 = (i64w || p.wkind == WKind::F32) ? c.take<float>(eu) : nullptr;
        wq = i64w ? c.take<i64>(eu) : nullptr;
        khat = c.take<i64>(nu);
    }
};

// The arena's region in the workspace: cmap_0 (written before any block).
inline std::size_t arena_bytes(const LayoutParams& p) {
    return align_up(sizeof(int) * static_cast<std::size_t>(p.n_union())) +
           kAlign;
}

// Device blocks of the caller's allocator (both called with the stream's work
// that used a freed block ordered or finished). `free_nothrow`, when set,
// frees best-effort without letting exceptions escape (used from destructors).
// `on_unwind`, when set, is invoked before stream sync during exception
// unwinding (e.g., to abort active NCCL communicators before syncing).
struct ArenaGrower {
    std::function<void*(std::size_t)> alloc;
    std::function<void(void*)> free;
    std::function<void(void*)> free_nothrow;
    void (*on_unwind)(void*) noexcept = nullptr;
    void* on_unwind_ctx = nullptr;
};

struct GiantTempBlock {
    const ArenaGrower* grow = nullptr;
    char* p = nullptr;
    cudaStream_t s = nullptr;
    GiantTempBlock(const ArenaGrower* g, std::size_t bytes, cudaStream_t st)
        : grow(g), s(st) {
        if (bytes == 0) return;
        if (grow && grow->alloc) {
            p = static_cast<char*>(grow->alloc(bytes));
        } else {
            cuda_check(cudaMalloc(&p, bytes), "leiden: giant temp alloc");
        }
    }
    // Explicit completion on normal return paths so sync errors and Python
    // callback exceptions (MemoryError / KeyboardInterrupt) propagate cleanly.
    void release() {
        if (!p) return;
        char* ptr = p;
        p = nullptr;
        const cudaError_t err = cudaStreamSynchronize(s);
        if (err != cudaSuccess) {
            if (grow && grow->on_unwind) grow->on_unwind(grow->on_unwind_ctx);
            free_nothrow(ptr);
            cuda_check(err, "leiden: giant temp sync");
        }
        if (grow && grow->free) {
            grow->free(ptr);
        } else {
            cudaFree(ptr);
        }
    }
    ~GiantTempBlock() noexcept {
        if (!p) return;
        char* ptr = p;
        p = nullptr;
        if (std::uncaught_exceptions() > 0 && grow && grow->on_unwind) {
            grow->on_unwind(grow->on_unwind_ctx);
        }
        cudaStreamSynchronize(s);
        cudaGetLastError();
        free_nothrow(ptr);
    }
    GiantTempBlock(const GiantTempBlock&) = delete;
    GiantTempBlock& operator=(const GiantTempBlock&) = delete;
    GiantTempBlock(GiantTempBlock&& o) noexcept : grow(o.grow), p(o.p), s(o.s) {
        o.p = nullptr;
    }
    GiantTempBlock& operator=(GiantTempBlock&& o) noexcept {
        if (this != &o) {
            if (p) {
                char* ptr = p;
                p = nullptr;
                if (std::uncaught_exceptions() > 0 && grow && grow->on_unwind) {
                    grow->on_unwind(grow->on_unwind_ctx);
                }
                cudaStreamSynchronize(s);
                cudaGetLastError();
                free_nothrow(ptr);
            }
            p = o.p;
            grow = o.grow;
            s = o.s;
            o.p = nullptr;
        }
        return *this;
    }

   private:
    void free_nothrow(char* ptr) noexcept {
        if (grow && grow->free_nothrow) {
            grow->free_nothrow(ptr);
        } else if (grow && grow->free) {
            try {
                grow->free(ptr);
            } catch (...) {
            }
        } else {
            cudaFree(ptr);
        }
    }
};

// The level stack and the holey contraction output, bump-allocated on the
// host. A bottom carve takes the region while it fits, else a block (at
// offsets >= cap, so marks stay comparable); the top lives in blocks of its
// own. restore / release_top / reset free the blocks above; a reserve_* hint
// sizes the next block for a group of carves (at least kAlign bytes); an empty
// carve takes no space. Every level gets exactly what it needs, whatever the
// graph.
struct LevelArena {
    char* base = nullptr;
    std::size_t cap = 0;
    std::size_t bottom = 0;
    const ArenaGrower* grow = nullptr;

    struct Block {
        std::size_t at, size;  // offsets [at, at + size) (top: bytes used)
        char* p;
    };
    std::vector<Block> bblocks, tblocks;
    std::size_t bnext = 0, tnext = 0;

    void reset() {
        restore(0);
        release_top();
    }
    void reset_nothrow() noexcept {
        bottom = 0;
        bnext = 0;
        tnext = 0;
        auto free_one = [&](char* p) noexcept {
            if (!p) return;
            if (grow && grow->free_nothrow) {
                grow->free_nothrow(p);
            } else if (grow && grow->free) {
                try {
                    grow->free(p);
                } catch (...) {
                }
            }
        };
        while (!bblocks.empty()) {
            char* p = bblocks.back().p;
            bblocks.pop_back();
            free_one(p);
        }
        while (!tblocks.empty()) {
            char* p = tblocks.back().p;
            tblocks.pop_back();
            free_one(p);
        }
    }
    bool has_bottom_spills(std::size_t mark) const noexcept {
        return !bblocks.empty() && bblocks.back().at >= mark;
    }
    bool has_top_spills() const noexcept {
        return !tblocks.empty();
    }
    void restore(std::size_t mark) {
        bottom = mark;
        while (!bblocks.empty() && bblocks.back().at >= mark) {
            char* p = bblocks.back().p;
            bblocks.pop_back();
            grow->free(p);
        }
    }
    void reserve_bottom(std::size_t bytes) {
        bnext = bytes ? align_up(bottom) + bytes : 0;
    }
    void reserve_top(std::size_t bytes) {
        tnext = bytes;
    }

    template <typename T>
    T* push_bottom(std::size_t count) {
        const std::size_t b = align_up(bottom), nb = count * sizeof(T);
        if (nb == 0) return reinterpret_cast<T*>(base);
        if (b + nb <= cap) {
            bottom = b + nb;
            return reinterpret_cast<T*>(base + b);
        }
        if (!bblocks.empty() && b >= bblocks.back().at &&
            b + nb <= bblocks.back().at + bblocks.back().size) {
            bottom = b + nb;
            return reinterpret_cast<T*>(bblocks.back().p +
                                        (b - bblocks.back().at));
        }
        std::size_t at = std::max(b, cap);
        if (!bblocks.empty())
            at =
                std::max(at, align_up(bblocks.back().at + bblocks.back().size));
        const std::size_t size =
            std::max({nb, bnext > b ? bnext - b : 0, kAlign});
        bnext = 0;
        bblocks.push_back({at, size, block(size)});
        bottom = at + nb;
        return reinterpret_cast<T*>(bblocks.back().p);
    }

    template <typename T>
    T* push_top(std::size_t count) {
        const std::size_t nt = align_up(count * sizeof(T));
        if (nt == 0) return reinterpret_cast<T*>(base);
        if (tblocks.empty() || tblocks.back().at + nt > tblocks.back().size) {
            const std::size_t size = std::max({nt, tnext, kAlign});
            tnext = 0;
            tblocks.push_back({0, size, block(size)});
        }
        Block& t = tblocks.back();
        t.at += nt;
        return reinterpret_cast<T*>(t.p + t.at - nt);
    }
    void release_top() {
        while (!tblocks.empty()) {
            char* p = tblocks.back().p;
            tblocks.pop_back();
            grow->free(p);
        }
    }

   private:
    char* block(std::size_t size) {
        if (!grow)
            throw std::logic_error("leiden: the arena needs an allocator");
        return static_cast<char*>(grow->alloc(size));
    }
};

struct Layout {
    LayoutParams p;
    Control* ctl = nullptr;
    void* pinned = nullptr;
    void* cub = nullptr;
    std::size_t cub_bytes = 0;
    char* phase_base = nullptr;   // base of the aliased phase region
    std::size_t phase_bytes = 0;  // size of the aliased phase region
    MoveBufs move;                // the phase groups start at the same address
    RefineBufs refine;
    AggregateBufs aggregate;
    FinalBufs final_;
    PersistBufs persist;
    Level0Bufs l0;
    UnionBufs uni;
    LevelArena arena;
    std::size_t total = 0;
};

inline void carve_phase(Layout& L, Carver& c, i64 n_u, int S, i64 n_owned = -1,
                        bool partitioned = false) {
    const std::size_t start = c.used();
    L.phase_base = c.base ? c.base + start : nullptr;
    std::size_t phase = 0;
    auto group = [&](auto&& fn) {
        Carver g{c.base, start};
        fn(g);
        phase = std::max(phase, g.used() - start);
    };
    group([&](Carver& g) { L.move.carve(g, n_u, S, n_owned, partitioned); });
    group([&](Carver& g) { L.refine.carve(g, n_u, n_owned, partitioned); });
    group([&](Carver& g) { L.aggregate.carve(g, n_u, n_owned, partitioned); });
    group([&](Carver& g) { L.final_.carve(g, n_u); });
    L.phase_bytes = phase;
    c.off = start + phase;
}

// The prefix of every layout (control, cub, phase) for n_u = R * n vertices.
inline void carve_prefix(Layout& L, Carver& c, i64 n_u, int S, i64 n_owned = -1,
                         bool partitioned = false) {
    L.ctl = reinterpret_cast<Control*>(c.bytes(kControlBytes));
    L.cub_bytes = cub_temp_bytes(n_u);
    L.cub = c.bytes(L.cub_bytes);
    carve_phase(L, c, n_u, S, n_owned, partitioned);
}

inline Layout make_layout(const LayoutParams& p, void* base) {
    p.validate();
    Layout L;
    L.p = p;
    Carver c{static_cast<char*>(base), 0};
    carve_prefix(L, c, p.n_union(), p.subrounds, p.n_owned(), p.partitioned);
    L.persist.carve(c, p.n_union(), p.n, !p.partitioned);
    L.l0.carve(c, p);
    L.uni.carve(c, p);
    const std::size_t ab = arena_bytes(p);
    L.arena.base = c.bytes(ab);
    L.arena.cap = ab;
    L.total = c.used();
    return L;
}

// Runs `fn` (device work on `stream`); if it throws, the stream is synchronised
// first, so no queued kernel can touch a workspace Python returns to its pool.
template <typename Fn>
auto run_synced(cudaStream_t stream, Fn&& fn) -> decltype(fn()) {
    try {
        return fn();
    } catch (...) {
        cudaStreamSynchronize(stream);
        cudaGetLastError();  // the original error is the one reported
        throw;
    }
}

}  // namespace leiden

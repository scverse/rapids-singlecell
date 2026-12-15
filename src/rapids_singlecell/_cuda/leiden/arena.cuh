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
#include <vector>

#include "numerics.cuh"

namespace leiden {

constexpr std::size_t kAlign = 256;

inline std::size_t align_up(std::size_t x, std::size_t a = kAlign) {
    return (x + a - 1) / a * a;
}

// Control block, read back through a pinned buffer.
enum : u32 {
    kFlagNegative = 1u << 0,          // w < 0 (use_weights)
    kFlagNonFinite = 1u << 1,         // NaN / Inf (use_weights)
    kFlagNonCanonical = 1u << 2,      // u_j <= u_{j-1} within a row
    kFlagAsymmetric = 1u << 3,        // h_fwd != h_rev
    kFlagBadIndex = 1u << 4,          // column index outside [0, n)
    kFlagBadIndptr = 1u << 5,         // indptr not monotone / wrong ends
    kFlagUnitZero = 1u << 6,          // unit weights with off-diagonal zeros
    kFlagRowTooLong = 1u << 7,        // a row with >= 2^31 stored entries
    kFlagBadLabel = 1u << 8,          // community id out of range
    kFlagDirectedExactF32 = 1u << 9,  // directed sym weights exact in fp32
    kFlagHasHeavy = 1u << 26,  // internal: >= 1 row with deg > kHeavyRowDeg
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
    i64 move_C;    // C after COMPACT
    int move_err;  // kMoveErr* bits
    int pad1;
    unsigned long long hub_next;  // HubScratch::next of this Control's level
    // movers per (sweep of the current chunk, sub-round)
    int sweep_movers[kSweepChunk][kMaxSubrounds];
};
static_assert(sizeof(Control) <= 4096, "Control block must fit in 4 KB");
constexpr std::size_t kControlBytes = 4096;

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
    bool directed = false;
    bool host_input = false;   // host arrays: level-0 device copies
    bool idx64_input = false;  // int64 indices: int32 level-0 copy
    int replicas = 1;
    int subrounds = kNumSubrounds;

    i64 n_union() const {
        return static_cast<i64>(replicas) * n;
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
    i64* K = nullptr;           // [2 n_U] community volumes (undirected)
    Strength* Kstr = nullptr;   // [2 n_U] interleaved {total, out} (directed)
    int* csize = nullptr;       // [2 n_U] vertices per community
    int* rank = nullptr;        // [2 n_U + 2] COMPACT ranks / activity bitmaps
    int* defer_slot = nullptr;  // [n_U] deferred activation target
    i64* dest = nullptr;        // [n_U] (stamp << 32) | community
    int* buckets = nullptr;     // [S * n_U] per sub-round vertex lists
    int* bucket_count = nullptr;    // [S * kNumClasses]
    int* movers = nullptr;          // [n_U]
    unsigned char* desc = nullptr;  // MoveState

    void carve(Carver& c, i64 n_u, int S, bool directed) {
        if (directed)
            Kstr = c.take<Strength>(2 * n_u);
        else
            K = c.take<i64>(2 * n_u);
        csize = c.take<int>(2 * n_u);
        rank = c.take<int>(2 * n_u + 2);
        defer_slot = c.take<int>(n_u);
        dest = c.take<i64>(n_u);
        buckets = c.take<int>(static_cast<std::size_t>(S) * n_u);
        bucket_count = c.take<int>(static_cast<std::size_t>(S) * kNumClasses);
        movers = c.take<int>(n_u);
        desc = c.take<unsigned char>(kMoveStateBytes);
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
    int* tree_count = nullptr;   // [n_U + 2]
    int* tree_offset = nullptr;  // [n_U + 2]
    int* members = nullptr;
    int* r = nullptr;
    int* cid = nullptr;          // [n_U + 2]
    u64* sort_keys_a = nullptr;  // segmented sort of trees > 32
    u64* sort_keys_b = nullptr;
    int* sort_vals_a = nullptr;
    int* sort_vals_b = nullptr;
    i64* kout_buf =
        nullptr;  // aliases tree_list + large_list (giant-tree commit)
    int* tree_list = nullptr;   // thread class front, warp class back
    int* large_list = nullptr;  // trees > 32

    void carve(Carver& c, i64 n_u) {
        kout_buf = c.take<i64>(n_u);
        tree_list = reinterpret_cast<int*>(kout_buf);
        large_list = tree_list ? tree_list + n_u : nullptr;
        ext = c.take<i64>(n_u);
        inner = c.take<i64>(n_u);
        U = c.take<unsigned char>(n_u);
        flipped = c.take<unsigned char>(n_u);
        hn = c.take<int>(n_u);
        root = c.take<int>(n_u);
        tree_count = c.take<int>(n_u + 2);
        tree_offset = c.take<int>(n_u + 2);
        members = c.take<int>(n_u);
        r = c.take<int>(n_u);
        cid = c.take<int>(n_u + 2);
        sort_keys_a = c.take<u64>(n_u);
        sort_keys_b = c.take<u64>(n_u);
        sort_vals_a = c.take<int>(n_u);
        sort_vals_b = c.take<int>(n_u);
    }
};

struct AggregateBufs {
    int* member_count = nullptr;    // [n_U + 2]
    int* member_start = nullptr;    // [n_U + 2]
    int* members = nullptr;         // [n_U]
    i64* window = nullptr;          // [n_U + 2] sum of member degrees
    i64* window_offset = nullptr;   // [n_U + 2]
    i64* cdeg = nullptr;            // [n_U + 2] coarse row lengths
    int* clist = nullptr;           // [n_U] warp class front, block class back
    int* clist_wide = nullptr;      // [n_U] wide-warp class
    i64* khat_next = nullptr;       // [n_U + 2] member sums of k_hat (undir)
    Strength* kstr_next = nullptr;  // [n_U + 2] member sums of Strength (dir)
    i64* indptr_next = nullptr;     // [n_U + 2] scan of cdeg

    void carve(Carver& c, i64 n_u, bool directed) {
        member_count = c.take<int>(n_u + 2);
        member_start = c.take<int>(n_u + 2);
        members = c.take<int>(n_u);
        window = c.take<i64>(n_u + 2);
        window_offset = c.take<i64>(n_u + 2);
        cdeg = c.take<i64>(n_u + 2);
        clist = c.take<int>(n_u);
        clist_wide = c.take<int>(n_u);
        if (directed)
            kstr_next = c.take<Strength>(n_u + 2);
        else
            khat_next = c.take<i64>(n_u + 2);
        indptr_next = c.take<i64>(n_u + 2);
    }
};

// CC split, Q, labels.
struct FinalBufs {
    int* parent = nullptr;  // all [n_U] unless noted
    int* flags = nullptr;   // [n_U + 2]
    int* rank = nullptr;    // [n_U + 2]
    i64* K = nullptr;
    Strength* Kstr = nullptr;
    double* t = nullptr;
    int* rep = nullptr;  // replica mask of each community (R > 1)
    int* size = nullptr;
    int* minv = nullptr;
    u64* keys_in = nullptr;
    u64* keys_out = nullptr;
    int* vals_in = nullptr;
    int* vals_out = nullptr;
    int* label_of = nullptr;

    void carve(Carver& c, i64 n_u, bool directed) {
        parent = c.take<int>(n_u);
        flags = c.take<int>(n_u + 2);
        rank = c.take<int>(n_u + 2);
        if (directed)
            Kstr = c.take<Strength>(n_u);
        else
            K = c.take<i64>(n_u);
        t = c.take<double>(n_u);
        rep = c.take<int>(n_u);
        size = c.take<int>(n_u);
        minv = c.take<int>(n_u);
        keys_in = c.take<u64>(n_u);
        keys_out = c.take<u64>(n_u);
        vals_in = c.take<int>(n_u);
        vals_out = c.take<int>(n_u);
        label_of = c.take<int>(n_u);
    }
};

struct PersistBufs {
    int* P0 = nullptr;      // [n_U] partition carried across iterations
    int* P_best = nullptr;  // [n] best connected partition across iterations
    int* Pa = nullptr;      // [n_U] ping-pong partitions of the levels
    int* Pb = nullptr;
    i64* KS = nullptr;          // [n_U] K_S after COMPACT (undirected)
    Strength* KSstr = nullptr;  // [n_U] interleaved {KS, KSout} (directed)

    void carve(Carver& c, i64 n_u, i64 n, bool directed) {
        P0 = c.take<int>(n_u);
        P_best = c.take<int>(n);
        Pa = c.take<int>(n_u);
        Pb = c.take<int>(n_u);
        if (directed)
            KSstr = c.take<Strength>(n_u);
        else
            KS = c.take<i64>(n_u);
    }
};

struct Level0Bufs {
    i64* indptr = nullptr;     // [n + 1]
    int* indices = nullptr;    // [nnz] (null: device int32 input read in place)
    float* wf32 = nullptr;     // [nnz] fp32 copy (host input or directed exact)
    u32* wu32 = nullptr;       // [nnz] 4-byte uint32 materialised weights
    i64* wq = nullptr;         // [nnz] W0q
    i64* khat = nullptr;       // [n] (undirected)
    Strength* kstr = nullptr;  // [n] (directed)

    void carve(Carver& c, const LayoutParams& p) {
        const bool need_idx = p.idx64_input || p.host_input;
        indptr = c.take<i64>(p.n + 1);
        indices = need_idx ? c.take<int>(p.nnz) : nullptr;
        wf32 = ((p.host_input || p.directed) && p.wkind == WKind::F32)
                   ? c.take<float>(p.nnz)
                   : nullptr;
        wu32 = p.wkind == WKind::U32 ? c.take<u32>(p.nnz) : nullptr;
        wq = p.wkind == WKind::I64 ? c.take<i64>(p.nnz) : nullptr;
        if (p.directed)
            kstr = c.take<Strength>(p.n);
        else
            khat = c.take<i64>(p.n);
    }
};

// Replica union: vertex r n + v, edges shifted by r n. An I64 layout also
// serves F32 resolutions, so its union carries both weight arrays.
struct UnionBufs {
    i64* indptr = nullptr;     // [R n + 1]
    int* indices = nullptr;    // [R nnz]
    float* wf32 = nullptr;     // [R nnz]
    u32* wu32 = nullptr;       // [R nnz]
    i64* wq = nullptr;         // [R nnz]
    i64* khat = nullptr;       // [R n] (undirected)
    Strength* kstr = nullptr;  // [R n] (directed)

    void carve(Carver& c, const LayoutParams& p) {
        if (p.replicas <= 1) return;
        const i64 nu = p.n_union(), eu = p.nnz_union();
        const bool i64w = p.wkind == WKind::I64;
        indptr = c.take<i64>(nu + 1);
        indices = c.take<int>(eu);
        if (p.wkind == WKind::F32 || (!p.directed && i64w))
            wf32 = c.take<float>(eu);
        wu32 = p.wkind == WKind::U32 ? c.take<u32>(eu) : nullptr;
        wq = i64w ? c.take<i64>(eu) : nullptr;
        if (p.directed)
            kstr = c.take<Strength>(nu);
        else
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
struct ArenaGrower {
    std::function<void*(std::size_t)> alloc;
    std::function<void(void*)> free;
    std::function<void(void*)> free_nothrow;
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
    MoveBufs move;  // the phase groups start at the same address
    RefineBufs refine;
    AggregateBufs aggregate;
    FinalBufs final_;
    PersistBufs persist;
    Level0Bufs l0;
    UnionBufs uni;
    LevelArena arena;
    std::size_t total = 0;
};

// The prefix of every layout (control, cub, phase) for n_u = R * n vertices.
inline void carve_prefix(Layout& L, Carver& c, i64 n_u, int S) {
    L.ctl = reinterpret_cast<Control*>(c.bytes(kControlBytes));
    L.cub_bytes = cub_temp_bytes(n_u);
    L.cub = c.bytes(L.cub_bytes);
    const std::size_t start = c.used();
    std::size_t phase = 0;
    auto group = [&](auto&& fn) {
        Carver g{c.base, start};
        fn(g);
        phase = std::max(phase, g.used() - start);
    };
    group([&](Carver& g) { L.move.carve(g, n_u, S, L.p.directed); });
    group([&](Carver& g) { L.refine.carve(g, n_u); });
    group([&](Carver& g) { L.aggregate.carve(g, n_u, L.p.directed); });
    group([&](Carver& g) { L.final_.carve(g, n_u, L.p.directed); });
    c.off = start + phase;
}

inline Layout make_layout(const LayoutParams& p, void* base) {
    p.validate();
    Layout L;
    L.p = p;
    Carver c{static_cast<char*>(base), 0};
    carve_prefix(L, c, p.n_union(), p.subrounds);
    L.persist.carve(c, p.n_union(), p.n, p.directed);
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

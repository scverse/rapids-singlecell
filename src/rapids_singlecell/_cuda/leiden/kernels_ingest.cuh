#pragma once

// Ingest. Before the driver, Python runs I1 ingest_check (error flags, row
// order, nnz_c, wmax, order-free symmetry fingerprints) and, for non-canonical
// input, I1c canonicalize (rows stably sorted, duplicates summed in fp64 in
// stored order). The driver runs per scale I2 quantize_degrees (level-0 device
// copies, W0q where needed, k_hat, 2m_hat, degree classes) and I4 (the replica
// union). An entry (v, u) counts iff u != v and its value (the weight, or 1.0f
// for every entry != 0 without use_weights) is > 0.

#include <mutex>
#include <type_traits>

#include "arena.cuh"

namespace leiden {

using namespace nb::literals;

constexpr u64 kUnitBits = 0x3F800000ull;  // IEEE bits of 1.0f

template <typename WI>
struct EntryValue {
    const WI* data;
    bool weighted;  // use_weights (else every entry != 0 has the value 1.0f)
    __device__ __forceinline__ bool positive(i64 j) const {
        return weighted ? data[j] > WI(0) : data[j] != WI(0);
    }
    __device__ __forceinline__ u64 bits(i64 j) const {
        return weighted ? weight_bits(data[j]) : kUnitBits;
    }
    // max(1, rint(w 2^s)), exact; 0 if the entry is not positive
    __device__ __forceinline__ i64 quantized(i64 j, int s) const {
        if (weighted) return quantize_scaled(static_cast<double>(data[j]), s);
        return positive(j) ? quantize_scaled(1.0, s) : 0;
    }
};

struct ScanPartial {
    u32 flags = 0;
    u64 wmax = 0;
    u64 h_fwd = 0;
    u64 h_rev = 0;
    i64 counted = 0;
    i64 upper = 0;
};

__device__ __forceinline__ void flush_scan_partial(ScanPartial p,
                                                   Control* ctl) {
    __shared__ u32 s_flags[kWarpsPerBlock];
    __shared__ u64 s_wmax[kWarpsPerBlock], s_hf[kWarpsPerBlock],
        s_hr[kWarpsPerBlock];
    __shared__ i64 s_cnt[kWarpsPerBlock], s_up[kWarpsPerBlock];
    p.flags = warp_or(p.flags);
    p.wmax = warp_max(p.wmax);
    p.h_fwd = warp_sum(p.h_fwd);
    p.h_rev = warp_sum(p.h_rev);
    p.counted = warp_sum(p.counted);
    p.upper = warp_sum(p.upper);
    const int lane = threadIdx.x & (kWarp - 1), w = threadIdx.x / kWarp;
    if (lane == 0) {
        s_flags[w] = p.flags;
        s_wmax[w] = p.wmax;
        s_hf[w] = p.h_fwd;
        s_hr[w] = p.h_rev;
        s_cnt[w] = p.counted;
        s_up[w] = p.upper;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        ScanPartial b;
        for (int i = 0; i < kWarpsPerBlock; ++i) {
            b.flags |= s_flags[i];
            b.wmax = s_wmax[i] > b.wmax ? s_wmax[i] : b.wmax;
            b.h_fwd += s_hf[i];
            b.h_rev += s_hr[i];
            b.counted += s_cnt[i];
            b.upper += s_up[i];
        }
        if (b.flags) atomicOr(&ctl->flags, b.flags);
        if (b.wmax) atomicMax(&ctl->wmax_bits, b.wmax);
        atomicAdd(&ctl->h_fwd, b.h_fwd);
        atomicAdd(&ctl->h_rev, b.h_rev);
        atomicAdd(reinterpret_cast<u64*>(&ctl->n_counted),
                  static_cast<u64>(b.counted));
        atomicAdd(reinterpret_cast<u64*>(&ctl->n_upper),
                  static_cast<u64>(b.upper));
    }
}

template <typename WI>
__device__ __forceinline__ void ingest_scan_entry(IdxPtr indices,
                                                  EntryValue<WI> val, i64 v,
                                                  i64 rb, i64 j, i64 n,
                                                  ScanPartial& p) {
    const i64 u = indices[j];
    if (u < 0 || u >= n) {
        p.flags |= kFlagBadIndex;
        return;
    }
    if (j > rb && indices[j - 1] >= u) p.flags |= kFlagNonCanonical;
    if (val.weighted) {
        const WI w = val.data[j];
        if (!isfinite(w))
            p.flags |= kFlagNonFinite;
        else if (w < WI(0))
            p.flags |= kFlagNegative;
    }
    if (u == v) return;
    if (!val.positive(j)) {
        if (!val.weighted) p.flags |= kFlagUnitZero;
        return;
    }
    const u64 bits = val.bits(j);
    if (bits > p.wmax) p.wmax = bits;
    fingerprint_terms(v, u, bits, p.h_fwd, p.h_rev);
    ++p.counted;
    if (v < u) ++p.upper;
}

template <typename WI>
__global__ void ingest_scan_kernel(IdxPtr indptr, IdxPtr indices,
                                   EntryValue<WI> val, i64 n, i64 nnz,
                                   Control* ctl) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    ScanPartial p;
    for (i64 v = warp0; v < n; v += nwarps) {
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];
        if (lane == 0) {
            if (e < b || (v == 0 && b != 0) || (v == n - 1 && e != nnz))
                p.flags |= kFlagBadIndptr;
            if (e - b >= (1ll << 31)) p.flags |= kFlagRowTooLong;
        }
        if (e < b || b < 0 || e > nnz) continue;  // warp-uniform guard
        if (e - b > kHeavyRowDeg) {
            if (lane == 0) p.flags |= kFlagHasHeavy;
            continue;  // handled by edge-partitioned heavy kernel
        }
        for (i64 j = b + lane; j < e; j += kWarp)
            ingest_scan_entry(indices, val, v, b, j, n, p);
    }
    flush_scan_partial(p, ctl);
}

template <typename WI>
__global__ void ingest_scan_heavy_kernel(IdxPtr indptr, IdxPtr indices,
                                         EntryValue<WI> val, i64 n, i64 nnz,
                                         Control* ctl) {
    __shared__ i64 s_rows[3];
    const int tid = threadIdx.x;
    const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
    ScanPartial p;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kHeavyTile;
        const i64 e1 = e0 + kHeavyTile < nnz ? e0 + kHeavyTile : nnz;
        for_each_heavy_row_in_tile(
            indptr, n, e0, e1, s_rows, [&](i64 v, i64 rb, i64, i64 sb, i64 se) {
                for (i64 j = sb + tid; j < se; j += blockDim.x)
                    ingest_scan_entry(indices, val, v, rb, j, n, p);
            });
    }
    flush_scan_partial(p, ctl);
}

struct IngestInfo {
    u32 flags = 0;
    u64 wmax_bits = 0;
    double wmax = 0.0;      // max counted value (1.0 for unit weights)
    double sym_wmax = 0.0;  // max(out + in) over symmetric directed edges
    i64 n_counted = 0;      // nnz_c
    u64 h_fwd = 0, h_rev = 0;
    bool has_heavy = false;
};

inline double value_from_bits(u64 bits, bool fp32) {
    if (fp32) {
        const u32 b = static_cast<u32>(bits);
        float f;
        std::memcpy(&f, &b, sizeof(f));
        return static_cast<double>(f);
    }
    double d;
    std::memcpy(&d, &bits, sizeof(d));
    return d;
}

inline void throw_structure_errors(u32 flags) {
    if (flags & kFlagBadIndptr)
        throw std::invalid_argument(
            "leiden: indptr must start at 0, be non-decreasing and end at nnz");
    if (flags & kFlagRowTooLong)
        throw std::invalid_argument(
            "leiden: rows with >= 2^31 stored entries are not supported");
    if (flags & kFlagBadIndex)
        throw std::invalid_argument("leiden: column index out of range [0, n)");
}

__device__ __forceinline__ i64 find_col_in_row(IdxPtr indices, i64 u_beg,
                                               i64 u_end, i64 target) {
    if (!indices.is64 && u_end < (1ll << 31)) {
        const int* ix = static_cast<const int*>(indices.p);
        const int t32 = static_cast<int>(target);
        int lo = static_cast<int>(u_beg), hi = static_cast<int>(u_end);
        while (lo < hi) {
            const int mid = lo + ((hi - lo) >> 1);
            if (ix[mid] < t32)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }
    i64 lo = u_beg, hi = u_end;
    while (lo < hi) {
        const i64 mid = lo + ((hi - lo) >> 1);
        if (indices[mid] < target)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

template <typename WI>
__device__ __forceinline__ bool verify_reciprocal_entry(IdxPtr indptr,
                                                        IdxPtr indices,
                                                        EntryValue<WI> val,
                                                        i64 v, i64 u, i64 j) {
    const WI w = val.data[j];
    if (val.weighted ? !(w > WI(0)) : (w == WI(0))) return true;
    const i64 u_beg = indptr[u];
    const i64 u_end = indptr[u + 1];
    const i64 lo = find_col_in_row(indices, u_beg, u_end, v);
    if (lo == u_end || indices[lo] != v) return false;
    const WI rw = val.data[lo];
    return val.weighted ? (rw == w) : (rw != WI(0));
}

constexpr i64 kSymTile = 4096;
constexpr int kSymRowCache = 1024;

// Exact reciprocal symmetry check on canonical rows for upper-triangle entries
// (v < u). Combined with 2 * n_upper == n_counted, verifying every counted
// (v, u, bits) with v < u appears in row u proves exact symmetry (bijection).
// Grid-strided edge tiles balance upper-triangle density (which decreases from
// row 0 to row n - 1) evenly across all SMs and handle light and heavy rows in
// one kernel.
template <typename WI>
__global__ void __launch_bounds__(kBlock)
    ingest_verify_sym_kernel(IdxPtr indptr, IdxPtr indices, EntryValue<WI> val,
                             i64 n, i64 nnz, Control* ctl) {
    __shared__ i64 s_r0;
    __shared__ i64 s_r1;
    __shared__ int s_ip32[kSymRowCache + 2];
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1);
    const i64 ntiles = (nnz + kSymTile - 1) / kSymTile;
    const bool fast32 = !indptr.is64 && !indices.is64 && nnz < (1ll << 31);
    u32 asym = 0;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kSymTile;
        const i64 e1 = e0 + kSymTile < nnz ? e0 + kSymTile : nnz;
        if (tid == 0) s_r0 = csr_find_row(indptr, n, e0);
        if (tid == 1) s_r1 = csr_find_row(indptr, n, e1 - 1);
        __syncthreads();
        const i64 r0 = s_r0;
        const i64 r1 = s_r1;
        const i64 span = r1 - r0;
        if (fast32) {
            const int* ip32 = static_cast<const int*>(indptr.p);
            const int* ix32 = static_cast<const int*>(indices.p);
            const int r0_32 = static_cast<int>(r0);
            const int r1_32 = static_cast<int>(r1);
            const bool cached = span > 0 && span <= kSymRowCache;
            if (cached) {
                const int nr = static_cast<int>(span);
                for (int k = tid; k <= nr + 1; k += kBlock)
                    s_ip32[k] = ip32[r0_32 + k];
                __syncthreads();
            }
            int cur_off = 0;
            for (i64 j = e0 + tid; j < e1; j += kBlock) {
                const int u = __ldcs(&ix32[j]);
                if (u <= r0_32) continue;
                int v = r0_32;
                if (r0_32 != r1_32) {
                    if (cached) {
                        int lo = cur_off, hi = static_cast<int>(span) + 1;
                        while (lo + 1 < hi) {
                            const int mid = lo + ((hi - lo) >> 1);
                            if (s_ip32[mid] <= j)
                                lo = mid;
                            else
                                hi = mid;
                        }
                        cur_off = lo;
                        v = r0_32 + lo;
                    } else {
                        int lo = r0_32 + cur_off, hi = r1_32 + 1;
                        while (lo + 1 < hi) {
                            const int mid = lo + ((hi - lo) >> 1);
                            if (ip32[mid] <= j)
                                lo = mid;
                            else
                                hi = mid;
                        }
                        cur_off = lo - r0_32;
                        v = lo;
                    }
                }
                if (u <= v) continue;
                const WI w = __ldcs(&val.data[j]);
                if (val.weighted ? !(w > WI(0)) : (w == WI(0))) continue;
                const int u_beg = ip32[u];
                const int u_end = ip32[u + 1];
                int lo = u_beg, hi = u_end;
                while (lo < hi) {
                    const int mid = lo + ((hi - lo) >> 1);
                    if (ix32[mid] < v)
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                if (lo == u_end || ix32[lo] != v ||
                    !(val.weighted ? (val.data[lo] == w)
                                   : (val.data[lo] != WI(0)))) {
                    asym = 1;
                    break;
                }
            }
        } else {
            i64 cur_v = r0;
            for (i64 j = e0 + tid; j < e1; j += kBlock) {
                const i64 u = indices[j];
                if (u <= r0) continue;
                i64 v = r0;
                if (r0 != r1) {
                    i64 lo = cur_v, hi = r1 + 1;
                    while (lo + 1 < hi) {
                        const i64 mid = lo + ((hi - lo) >> 1);
                        if (indptr[mid] <= j)
                            lo = mid;
                        else
                            hi = mid;
                    }
                    cur_v = lo;
                    v = lo;
                }
                if (u <= v) continue;
                if (!verify_reciprocal_entry(indptr, indices, val, v, u, j)) {
                    asym = 1;
                    break;
                }
            }
        }
        if (__syncthreads_or(asym != 0)) break;
    }
    if (warp_or(asym) && lane == 0) atomicOr(&ctl->flags, kFlagAsymmetric);
}

// I1 (scan, optional heavy-row scan, and exact symmetry check): structural
// errors raise; weight errors and the fix-up conditions come back as flags.
template <typename WI>
IngestInfo run_ingest_check(IdxPtr indptr, IdxPtr indices, const WI* data,
                            i64 n, i64 nnz, bool use_weights, Control* ctl,
                            void* pinned, cudaStream_t s,
                            bool verify_symmetry = true) {
    if (n < 0 || n >= kMaxVertices - 1)  // and its CUB scans fit
        throw std::invalid_argument("leiden: n must be in [0, 2^30 - 1)");
    if (n == 0) {
        if (nnz != 0)
            throw std::invalid_argument("leiden: indptr must end at nnz");
        i64 first = 0;
        if (indptr.is64) {
            cuda_check(cudaMemcpyAsync(&first, indptr.p, sizeof(i64),
                                       cudaMemcpyDefault, s),
                       "leiden: empty indptr check");
            cuda_check(cudaStreamSynchronize(s), "leiden: empty indptr sync");
        } else {
            int first32 = 0;
            cuda_check(cudaMemcpyAsync(&first32, indptr.p, sizeof(int),
                                       cudaMemcpyDefault, s),
                       "leiden: empty indptr check");
            cuda_check(cudaStreamSynchronize(s), "leiden: empty indptr sync");
            first = first32;
        }
        if (first != 0) throw_structure_errors(kFlagBadIndptr);
        return IngestInfo{};
    }
    const EntryValue<WI> val{data, use_weights};
    clear_control(ctl, s);
    ingest_scan_kernel<WI>
        <<<grid_occ(ingest_scan_kernel<WI>, n, kWarpsPerBlock), kBlock, 0, s>>>(
            indptr, indices, val, n, nnz, ctl);
    CUDA_CHECK_LAST_ERROR(ingest_scan_kernel);
    Control h = read_control(ctl, s, pinned);
    const bool has_heavy = (h.flags & kFlagHasHeavy) != 0;
    if (has_heavy && !(h.flags & kFlagBadIndptr) && nnz > 0) {
        const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
        ingest_scan_heavy_kernel<WI>
            <<<grid_occ(ingest_scan_heavy_kernel<WI>, ntiles, 1), kBlock, 0,
               s>>>(indptr, indices, val, n, nnz, ctl);
        CUDA_CHECK_LAST_ERROR(ingest_scan_heavy_kernel);
        h = read_control(ctl, s, pinned);
    }
    IngestInfo info;
    info.flags = h.flags & ~kFlagHasHeavy;
    info.wmax_bits = h.wmax_bits;
    info.n_counted = h.n_counted;
    info.h_fwd = h.h_fwd;
    info.h_rev = h.h_rev;
    info.has_heavy = has_heavy;
    throw_structure_errors(info.flags);
    if (info.n_counted >= kMaxCountedEntries)
        throw std::invalid_argument(
            "leiden: graphs with >= 2^40 counted entries are not supported");
    if (info.h_fwd != info.h_rev || 2 * h.n_upper != info.n_counted) {
        info.flags |= kFlagAsymmetric;
    } else if (verify_symmetry && info.n_counted > 0 &&
               !(info.flags &
                 (kFlagNonCanonical | kFlagNegative | kFlagNonFinite))) {
        const i64 ntiles = (nnz + kSymTile - 1) / kSymTile;
        ingest_verify_sym_kernel<WI>
            <<<grid_occ(ingest_verify_sym_kernel<WI>, ntiles, 1), kBlock, 0,
               s>>>(indptr, indices, val, n, nnz, ctl);
        CUDA_CHECK_LAST_ERROR(ingest_verify_sym_kernel);
        h = read_control(ctl, s, pinned);
        info.flags = h.flags & ~kFlagHasHeavy;
    }
    info.wmax = value_from_bits(info.wmax_bits,
                                !val.weighted || std::is_same_v<WI, float>);
    return info;
}

// I1c: chunks of whole rows (<= kCanonChunk entries, or one longer row) keep
// CUB calls below 2^31 items. A stable radix sort of (local row << 30 | column)
// keeps duplicates in stored order; they are summed in fp64 in that order.
constexpr i64 kCanonChunk = 1ll << 26;
constexpr int kColumnBits = 30;  // n < 2^30

inline i64 canon_chunk_cap(i64 nnz, i64 max_row_nnz, i64 chunk) {
    return std::max<i64>(std::min<i64>(nnz, chunk), max_row_nnz);
}

struct CanonBufs {
    u64* keys_a = nullptr;  // [cap]
    u64* keys_b = nullptr;
    int* vals_a = nullptr;  // [cap] entry index within the chunk
    int* vals_b = nullptr;
    int* needs_fp64 = nullptr;
    void* cub = nullptr;
    std::size_t cub_bytes = 0;

    static std::size_t cub_temp(i64 n, i64 cap) {
        std::size_t b = 0, best = 0;
        if (cap > 0) {
            u64* k = nullptr;
            int* v = nullptr;
            cub::DoubleBuffer<u64> keys(k, k);
            cub::DoubleBuffer<int> vals(v, v);
            cuda_check(cub::DeviceRadixSort::SortPairs(
                           nullptr, b, keys, vals,
                           cub_items(cap, "canonical sort"), 0, 64),
                       "leiden: cub canonical sort query");
            best = b;
        }
        b = 0;
        i64* off = nullptr;
        cuda_check(
            cub::DeviceScan::ExclusiveSum(nullptr, b, off, off,
                                          cub_items(n + 2, "canonical scan")),
            "leiden: cub canonical scan query");
        return std::max(best, b);
    }

    void carve(Carver& c, i64 cap) {
        keys_a = c.take<u64>(cap);
        keys_b = c.take<u64>(cap);
        vals_a = c.take<int>(cap);
        vals_b = c.take<int>(cap);

        needs_fp64 = c.take<int>(1);
        cub = c.bytes(cub_bytes);
    }
};

__global__ void canon_keys_kernel(IdxPtr indptr, IdxPtr indices, i64 r0, i64 r1,
                                  i64 e0, u64* __restrict__ keys,
                                  int* __restrict__ vals) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    constexpr u64 kColMask = (1ull << kColumnBits) - 1ull;
    for (i64 v = r0 + warp0; v < r1; v += nwarps) {
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];
        for (i64 j = b + lane; j < e; j += kWarp) {
            keys[j - e0] = (static_cast<u64>(v - r0) << kColumnBits) |
                           (static_cast<u64>(indices[j]) & kColMask);
            vals[j - e0] = static_cast<int>(j - e0);
        }
    }
}

// Keep a row-local displacement: it fits int32 even for > 2^31 total entries.
template <typename WI>
__global__ void canon_order_kernel(IdxPtr indptr, i64 r0, i64 rows, i64 e0,
                                   const u64* keys, const int* vals,
                                   const WI* data, int* order, i64* counts,
                                   int* needs_fp64) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    bool wide = false;
    for (i64 v = r0 + warp0; v < r0 + rows; v += nwarps) {
        const i64 b = indptr[v] - e0, e = indptr[v + 1] - e0;
        int k = 0;
        for (i64 j = b + lane; j < e; j += kWarp) {
            order[e0 + j] = vals[j] - static_cast<int>(j);
            const bool first = j == b || keys[j] != keys[j - 1];
            k += first;
            if constexpr (std::is_same_v<WI, float>) {
                if (first && !wide && j + 1 < e && keys[j] == keys[j + 1]) {
                    double sum = data[e0 + vals[j]];
                    for (i64 t = j + 1; t < e && keys[t] == keys[j]; ++t)
                        sum = __dadd_rn(
                            sum, static_cast<double>(data[e0 + vals[t]]));
                    wide = static_cast<double>(__double2float_rn(sum)) != sum;
                }
            }
        }
        k = warp_sum(k);
        if (lane == 0) counts[v] = k;
    }
    if constexpr (std::is_same_v<WI, float>) {
        if (__any_sync(kFullMask, wide) && lane == 0) atomicExch(needs_fp64, 1);
    }
}

// With no duplicates, replace the permutation in place by column indices.
template <typename WI>
__global__ void canon_gather_kernel(IdxPtr indices, const WI* data, int* order,
                                    WI* data_out, i64 nnz, double scale = 1.0,
                                    double small_limit = 0.0,
                                    double* small_out = nullptr) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 j = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         j < nnz; j += stride) {
        const i64 src = j + order[j];
        order[j] = static_cast<int>(indices[src]);
        if constexpr (std::is_same_v<WI, double>) {
            const double v = data[src];
            if (scale < 1.0) {
                double scaled = __dmul_rn(v, scale);
                if (v > 0.0 && scaled == 0.0)
                    scaled = __longlong_as_double(1ll);
                data_out[j] = scaled;
                if (small_out != nullptr)
                    small_out[j] = (v < small_limit) ? v : 0.0;
            } else {
                data_out[j] = v;
            }
        } else {
            data_out[j] = data[src];
        }
    }
}

// One lane per group head keeps long hub rows parallel. Each lane adds its
// group's duplicates in stored order, including across warp boundaries.
template <typename WI, typename WO>
__global__ void canon_sum_kernel(IdxPtr indptr, IdxPtr indices, const WI* data,
                                 const int* order, const i64* offsets,
                                 int* indices_out, WO* data_out, i64 n,
                                 double scale = 1.0, double small_limit = 0.0,
                                 double* small_out = nullptr) {
    constexpr int mask = (1u << kColumnBits) - 1;
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    for (i64 v = warp0; v < n; v += nwarps) {
        const i64 b = indptr[v], e = indptr[v + 1];
        i64 out = offsets[v];
        for (i64 tile = b; tile < e; tile += kWarp) {
            const i64 j = tile + lane;
            const int col =
                j < e ? static_cast<int>(indices[j + order[j]]) & mask : -1;
            const bool first =
                j < e &&
                (j == b ||
                 col !=
                     (static_cast<int>(indices[j - 1 + order[j - 1]]) & mask));
            const u32 heads = __ballot_sync(kFullMask, first);
            if (first) {
                double sum = data[j + order[j]];
                i64 end = j + 1;
                for (; end < e &&
                       col ==
                           (static_cast<int>(indices[end + order[end]]) & mask);
                     ++end) {
                    sum = __dadd_rn(
                        sum, static_cast<double>(data[end + order[end]]));
                }
                const i64 dst = out + __popc(heads & ((1u << lane) - 1));
                indices_out[dst] = col;
                if constexpr (std::is_same_v<WI, double> &&
                              std::is_same_v<WO, double>) {
                    if (scale < 1.0) {
                        if (isfinite(sum)) {
                            double scaled = __dmul_rn(sum, scale);
                            if (sum > 0.0 && scaled == 0.0)
                                scaled = __longlong_as_double(1ll);
                            data_out[dst] = scaled;
                            if (small_out != nullptr)
                                small_out[dst] =
                                    (sum < small_limit) ? sum : 0.0;
                        } else {
                            double ssum = __dmul_rn(data[j + order[j]], scale);
                            for (i64 t = j + 1; t < end; ++t) {
                                ssum = __dadd_rn(
                                    ssum, __dmul_rn(data[t + order[t]], scale));
                            }
                            data_out[dst] = ssum;
                            if (small_out != nullptr) small_out[dst] = 0.0;
                        }
                    } else {
                        data_out[dst] = sum;
                    }
                } else {
                    data_out[dst] = static_cast<WO>(sum);
                }
            }
            out += __popc(heads);
        }
    }
}

inline int bit_length(u64 x) {
    int b = 0;
    while (x) {
        ++b;
        x >>= 1;
    }
    return b;
}

// Returns the canonical nnz (`h_indptr`: the input indptr on the host).
template <typename WI>
i64 run_canonicalize_order(IdxPtr indptr, const std::vector<i64>& h_indptr,
                           IdxPtr indices, const WI* data, i64 n,
                           i64* indptr_out, int* order, CanonBufs& b, i64 cap,
                           int& wide, cudaStream_t s) {
    if constexpr (std::is_same_v<WI, float>)
        cuda_check(cudaMemsetAsync(b.needs_fp64, 0, sizeof(int), s),
                   "leiden: canonical precision flag");
    cuda_check(cudaMemsetAsync(indptr_out + n, 0, sizeof(i64), s),
               "leiden: canonicalize last offset");
    i64 r0 = 0;
    while (r0 < n) {
        i64 r1 = r0 + 1;
        while (r1 < n && h_indptr[r1 + 1] - h_indptr[r0] <= cap) ++r1;
        const i64 rows = r1 - r0, e0 = h_indptr[r0], m = h_indptr[r1] - e0;
        if (m > 0) {
            canon_keys_kernel<<<grid_rows(rows), kBlock, 0, s>>>(
                indptr, indices, r0, r1, e0, b.keys_a, b.vals_a);
            CUDA_CHECK_LAST_ERROR(canon_keys_kernel);
        }
        cub::DoubleBuffer<u64> keys(b.keys_a, b.keys_b);
        cub::DoubleBuffer<int> vals(b.vals_a, b.vals_b);
        if (m > 1) {
            const int end_bit =
                kColumnBits + bit_length(static_cast<u64>(rows - 1));
            std::size_t tb = b.cub_bytes;
            cuda_check(cub::DeviceRadixSort::SortPairs(
                           b.cub, tb, keys, vals,
                           cub_items(m, "canonical sort"), 0, end_bit, s),
                       "leiden: canonical row sort");
        }
        canon_order_kernel<<<grid_rows(rows), kBlock, 0, s>>>(
            indptr, r0, rows, e0, keys.Current(), vals.Current(), data, order,
            indptr_out, b.needs_fp64);
        CUDA_CHECK_LAST_ERROR(canon_order_kernel);
        r0 = r1;
    }
    std::size_t tb = b.cub_bytes;
    cuda_check(
        cub::DeviceScan::ExclusiveSum(b.cub, tb, indptr_out, indptr_out,
                                      cub_items(n + 1, "canonical offsets"), s),
        "leiden: canonical offsets");
    if constexpr (std::is_same_v<WI, float>)
        cuda_check(cudaMemcpyAsync(&wide, b.needs_fp64, sizeof(int),
                                   cudaMemcpyDeviceToHost, s),
                   "leiden: canonical precision");
    i64 out = 0;
    cuda_check(cudaMemcpyAsync(&out, indptr_out + n, sizeof(i64),
                               cudaMemcpyDeviceToHost, s),
               "leiden: canonical nnz");
    cuda_check(cudaStreamSynchronize(s), "leiden: canonicalize sync");
    return out;
}

// Sources of level-0 quantised weights; `off` = (u != v).
struct QSrcF32 {  // fp32 on the fly (-126 <= s <= 127)
    const float* w;
    float scale;
    __device__ __forceinline__ i64 operator()(i64 j, bool off) const {
        return off ? quantize_f32(w[j], scale) : 0;
    }
};
// fp32 host input: also writes the value to the level-0 device copy
struct QSrcF32Copy {
    const float* w;
    float scale;
    float* out;
    __device__ __forceinline__ i64 operator()(i64 j, bool off) const {
        const float x = w[j];
        out[j] = x;
        return off ? quantize_f32(x, scale) : 0;
    }
};
template <typename WI>
struct QSrcMat {  // materialises W0q (0 for entries that are not counted)
    EntryValue<WI> val;
    int s;
    i64* out;
    __device__ __forceinline__ i64 operator()(i64 j, bool off) const {
        const i64 q = off ? val.quantized(j, s) : 0;
        out[j] = q;
        return q;
    }
};
struct QSrcUnit {
    i64 q;
    __device__ __forceinline__ i64 operator()(i64, bool off) const {
        return off ? q : 0;
    }
};

template <typename WI, typename WT>
struct QSrcDirected {
    const WI* out;
    const WI* in;
    int scale;
    float scale_f;
    bool fast_f32;
    WT* weights;

    __device__ __forceinline__ i64 operator()(i64 j, bool off,
                                              i64& kout) const {
        i64 qout = 0, qin = 0;
        if (off) {
            if constexpr (std::is_same_v<WI, float>) {
                if (fast_f32) {
                    qout = quantize_f32(out[j], scale_f);
                    qin = quantize_f32(in[j], scale_f);
                } else {
                    qout = quantize_scaled(static_cast<double>(out[j]), scale);
                    qin = quantize_scaled(static_cast<double>(in[j]), scale);
                }
            } else {
                qout = quantize_scaled(static_cast<double>(out[j]), scale);
                qin = quantize_scaled(static_cast<double>(in[j]), scale);
            }
        }
        kout += qout;
        const i64 q = qout + qin;
        weights[j] = static_cast<WT>(q);
        return q;
    }
};

// Directed edges whose positive out/in weights are all 1.0 with s >= 0:
// exact {0, 1, 2} * 2^s stored as fp32 {0.0f, 1.0f, 2.0f} with scale 2^s.
template <typename WI>
struct QSrcDirectedExactF32 {
    const WI* out;
    const WI* in;
    i64 unit_q;
    float* weights;

    __device__ __forceinline__ i64 operator()(i64 j, bool off,
                                              i64& kout) const {
        const int co = (off && out[j] > WI(0)) ? 1 : 0;
        const int ci = (off && in[j] > WI(0)) ? 1 : 0;
        if (co) kout += unit_q;
        const int c = co + ci;
        weights[j] = static_cast<float>(c);
        return static_cast<i64>(c) * unit_q;
    }
};

// I2, warp per row; also writes the int64 offsets and int32 indices copies.
template <typename Src, bool Directed = false>
__global__ void quantize_degrees_kernel(
    IdxPtr indptr, IdxPtr indices, Src src, i64 n, ClassThresholds th,
    bool split_heavy, i64* __restrict__ indptr64, int* __restrict__ idx32,
    i64* __restrict__ khat, Strength* __restrict__ kstr, Control* ctl) {
    __shared__ i64 s_two_m[kWarpsPerBlock];
    __shared__ i64 s_hub[kWarpsPerBlock];
    __shared__ i64 s_heavy[kWarpsPerBlock];
    __shared__ i64 s_cls[kWarpsPerBlock][kNumClasses];
    const int lane = threadIdx.x & (kWarp - 1), wib = threadIdx.x / kWarp;
    const i64 warp0 = static_cast<i64>(blockIdx.x) * kWarpsPerBlock + wib;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    i64 two_m = 0, hub = 0, heavy = 0;
    i64 cls[kNumClasses] = {};
    for (i64 v = warp0; v < n; v += nwarps) {
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];
        const i64 deg = e - b;
        if (split_heavy && deg > kHeavyRowDeg) {
            if (lane == 0) {
                const int c = degree_class(deg, th);
                indptr64[v] = b;
                if (v == n - 1) indptr64[n] = e;
                if constexpr (Directed)
                    kstr[v] = {0, 0};
                else
                    khat[v] = 0;
                hub += hub_ints(deg);
                ++heavy;
                ++cls[c];
            }
            continue;
        }
        i64 k = 0, ko = 0;
        for (i64 j = b + lane; j < e; j += kWarp) {
            const i64 u = indices[j];
            if (idx32) idx32[j] = static_cast<int>(u);
            if constexpr (Directed)
                k += src(j, u != v, ko);
            else
                k += src(j, u != v);
        }
        k = warp_sum(k);
        if constexpr (Directed) ko = warp_sum(ko);
        if (lane == 0) {
            const int c = degree_class(deg, th);
            indptr64[v] = b;
            if (v == n - 1) indptr64[n] = e;
            if constexpr (Directed)
                kstr[v] = {k, ko};
            else
                khat[v] = k;
            two_m += k;
            hub += hub_ints(deg);
            if (deg > kHeavyRowDeg) ++heavy;
            ++cls[c];
        }
    }
    if (lane == 0) {
        s_two_m[wib] = two_m;
        s_hub[wib] = hub;
        s_heavy[wib] = heavy;
        for (int c = 0; c < kNumClasses; ++c) s_cls[wib][c] = cls[c];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        i64 t = 0, h = 0, hv = 0, cc[kNumClasses] = {};
        for (int i = 0; i < kWarpsPerBlock; ++i) {
            t += s_two_m[i];
            h += s_hub[i];
            hv += s_heavy[i];
            for (int c = 0; c < kNumClasses; ++c) cc[c] += s_cls[i][c];
        }
        if (t)
            atomicAdd(reinterpret_cast<u64*>(&ctl->two_m_hat),
                      static_cast<u64>(t));
        if (h)
            atomicAdd(reinterpret_cast<u64*>(&ctl->hub_ints),
                      static_cast<u64>(h));
        if (hv)
            atomicAdd(reinterpret_cast<u64*>(&ctl->heavy_rows),
                      static_cast<u64>(hv));
        for (int c = 0; c < kNumClasses; ++c)
            if (cc[c])
                atomicAdd(reinterpret_cast<u64*>(&ctl->class_count[c]),
                          static_cast<u64>(cc[c]));
    }
}

template <typename Src, bool Directed = false>
__global__ void quantize_degrees_heavy_kernel(IdxPtr indptr, IdxPtr indices,
                                              Src src, i64 n, i64 nnz,
                                              int* __restrict__ idx32,
                                              i64* __restrict__ khat,
                                              Strength* __restrict__ kstr,
                                              Control* ctl) {
    __shared__ i64 s_rows[3];
    __shared__ i64 s_w[kWarpsPerBlock];
    __shared__ i64 s_wo[kWarpsPerBlock];
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1), wib = tid / kWarp;
    const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
    i64 block_two_m = 0;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kHeavyTile;
        const i64 e1 = e0 + kHeavyTile < nnz ? e0 + kHeavyTile : nnz;
        for_each_heavy_row_in_tile(
            indptr, n, e0, e1, s_rows, [&](i64 v, i64, i64, i64 sb, i64 se) {
                i64 k = 0, ko = 0;
                for (i64 j = sb + tid; j < se; j += blockDim.x) {
                    const i64 u = indices[j];
                    if (idx32) idx32[j] = static_cast<int>(u);
                    if constexpr (Directed)
                        k += src(j, u != v, ko);
                    else
                        k += src(j, u != v);
                }
                k = warp_sum(k);
                if constexpr (Directed) ko = warp_sum(ko);
                if (lane == 0) {
                    s_w[wib] = k;
                    if constexpr (Directed) s_wo[wib] = ko;
                }
                __syncthreads();
                if (tid == 0) {
                    i64 sum = 0, sum_o = 0;
                    for (int q = 0; q < kWarpsPerBlock; ++q) {
                        sum += s_w[q];
                        if constexpr (Directed) sum_o += s_wo[q];
                    }
                    if constexpr (Directed) {
                        if (sum)
                            atomicAdd(reinterpret_cast<u64*>(&kstr[v].total),
                                      static_cast<u64>(sum));
                        if (sum_o)
                            atomicAdd(reinterpret_cast<u64*>(&kstr[v].out),
                                      static_cast<u64>(sum_o));
                    } else if (sum) {
                        atomicAdd(reinterpret_cast<u64*>(&khat[v]),
                                  static_cast<u64>(sum));
                    }
                    block_two_m += sum;
                }
                __syncthreads();
            });
    }
    if (tid == 0 && block_two_m)
        atomicAdd(reinterpret_cast<u64*>(&ctl->two_m_hat),
                  static_cast<u64>(block_two_m));
}

__global__ void replicate_union_verts_kernel(const i64* __restrict__ indptr0,
                                             const i64* __restrict__ khat0,
                                             const Strength* __restrict__ kstr0,
                                             i64 n, i64 nnz0, int R,
                                             i64* __restrict__ indptr_u,
                                             i64* __restrict__ khat_u,
                                             Strength* __restrict__ kstr_u) {
    const i64 rows = static_cast<i64>(R) * n;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 x = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         x < rows; x += stride) {
        const i64 r = x / n, v = x - r * n;
        indptr_u[x] = r * nnz0 + indptr0[v];
        if (x == rows - 1) indptr_u[rows] = static_cast<i64>(R) * nnz0;
        if (kstr_u)
            kstr_u[x] = kstr0[v];
        else
            khat_u[x] = khat0[v];
    }
}

__global__ void replicate_union_edges_kernel(
    const int* __restrict__ idx0, const float* __restrict__ wf0,
    const u32* __restrict__ wu0, const i64* __restrict__ wq0, i64 n, i64 nnz0,
    int R, int* __restrict__ idx_u, float* __restrict__ wf_u,
    u32* __restrict__ wu_u, i64* __restrict__ wq_u) {
    const i64 total = static_cast<i64>(R) * nnz0;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 e = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < total; e += stride) {
        const i64 r = e / nnz0, j = e - r * nnz0;
        idx_u[e] = static_cast<int>(r * n) + idx0[j];
        if (wf_u) wf_u[e] = wf0[j];
        if (wu_u) wu_u[e] = wu0[j];
        if (wq_u) wq_u[e] = wq0[j];
    }
}

inline WKind level0_kind(u32 flags, bool weighted, bool data_is_f32, int s) {
    if (!weighted) return (flags & kFlagUnitZero) ? WKind::I64 : WKind::UNIT;
    if (data_is_f32 && s >= kF32ScaleMin && s <= kF32ScaleMax)
        return WKind::F32;
    return WKind::I64;
}

inline bool directed_fits_u32(const IngestInfo& info, int s) {
    // qout + qin <= 2 + ceil(ldexp(sym_wmax, s)) <= 4294967293 <= UINT32_MAX.
    return std::isfinite(info.sym_wmax) &&
           std::ldexp(info.sym_wmax, s) <= 4294967290.0;
}

inline WKind directed_level0_kind(const IngestInfo& info, int s) {
    if ((info.flags & kFlagDirectedExactF32) != 0 && s >= 0 &&
        s <= kF32ScaleMax)
        return WKind::F32;
    if (directed_fits_u32(info, s)) return WKind::U32;
    return WKind::I64;
}

struct QuantizeResult {
    int s = 0;
    i64 unit_q = 0;
    i64 two_m_hat = 0;
    i64 class_count[kNumClasses] = {};
    i64 hub_ints = 0;    // scratch of the hub rows (numerics.cuh)
    i64 heavy_rows = 0;  // rows with deg > kHeavyRowDeg
    WKind wkind = WKind::F32;
    const i64* indptr = nullptr;
    const int* indices = nullptr;
    const float* wf32 = nullptr;
    const u32* wu32 = nullptr;
    const i64* wq = nullptr;
};

inline void check_gamma(double gamma) {
    if (!(gamma >= 0.0 && gamma <= kGammaMax))
        throw std::invalid_argument(
            "leiden: resolution must be finite and in [0, 2**20]");
}

// I2 (+ I4) for one scale; the input passed I1 without a pending fix-up.
inline QuantizeResult run_quantize(IdxPtr indptr, IdxPtr indices,
                                   const void* data, bool data_f32, i64 n,
                                   i64 nnz, bool use_weights, double gamma,
                                   const IngestInfo& info, Layout& L,
                                   const ClassThresholds& th,
                                   cudaStream_t stream,
                                   const void* incoming = nullptr) {
    check_gamma(gamma);
    if ((info.flags & kFlagNonCanonical) ||
        (!incoming && (info.flags & kFlagAsymmetric)))
        throw std::invalid_argument(
            "leiden: input must be canonical and symmetric (run canonicalize / "
            "A + A.T first)");
    if (info.flags & (kFlagNegative | kFlagNonFinite))
        throw std::invalid_argument(
            "leiden: adjacency weights must be finite and non-negative");
    if (info.n_counted < 0 || info.n_counted >= kMaxCountedEntries)
        throw std::invalid_argument("leiden: nnz_counted out of range");
    if (n != L.p.n || nnz != L.p.nnz)
        throw std::invalid_argument("leiden: layout does not match the graph");
    QuantizeResult res;
    const bool idx_is_32 = !indices.is64;
    const bool host = L.p.host_input;
    const bool weighted = use_weights;
    res.s = scale_for_gamma(scale_s0(info.n_counted, info.wmax), gamma);
    res.unit_q = weighted ? 0 : unit_weight(res.s);
    if (incoming) {
        res.wkind = directed_level0_kind(info, res.s);
        if (res.wkind == WKind::F32 && L.l0.wf32 == nullptr) {
            if (L.l0.wu32 != nullptr && directed_fits_u32(info, res.s))
                res.wkind = WKind::U32;
            else if (L.l0.wq != nullptr)
                res.wkind = WKind::I64;
        }
        if (res.wkind == WKind::U32 && L.l0.wu32 == nullptr &&
            L.l0.wq != nullptr)
            res.wkind = WKind::I64;
    } else {
        res.wkind = level0_kind(info.flags, weighted, data_f32, res.s);
        // fp32 host input with resolutions of both kinds has an I64 layout
        // without an fp32 copy: its F32 resolutions read the identical W0q
        if (host && res.wkind == WKind::F32 && L.l0.wf32 == nullptr &&
            L.l0.wq != nullptr)
            res.wkind = WKind::I64;
    }
    const bool ok = (res.wkind != WKind::I64 || L.l0.wq != nullptr) &&
                    (res.wkind != WKind::U32 || L.l0.wu32 != nullptr) &&
                    ((idx_is_32 && !host) || L.l0.indices != nullptr) &&
                    (res.wkind != WKind::F32 || (!host && !incoming) ||
                     L.l0.wf32 != nullptr);
    if (!ok) throw std::logic_error("leiden: the layout lacks a level-0 array");
    Control* ctl = L.ctl;
    clear_control(ctl, stream);
    int* idx32 = idx_is_32 && !host ? nullptr : L.l0.indices;
    float* wf32_copy = (host || incoming) ? L.l0.wf32 : nullptr;
    res.indptr = L.l0.indptr;
    res.indices = idx32 != nullptr ? idx32 : static_cast<const int*>(indices.p);
    res.wf32 = res.wkind != WKind::F32 ? nullptr
               : wf32_copy != nullptr  ? wf32_copy
                                       : static_cast<const float*>(data);
    res.wu32 = res.wkind == WKind::U32 ? L.l0.wu32 : nullptr;
    res.wq = res.wkind == WKind::I64 ? L.l0.wq : nullptr;

    const bool split_heavy = info.has_heavy && nnz > kHeavyRowDeg;
    if (n > 0) {
        auto launch_undir = [&](auto src) {
            using Src = decltype(src);
            const unsigned g = grid_occ(quantize_degrees_kernel<Src, false>, n,
                                        kWarpsPerBlock);
            quantize_degrees_kernel<Src, false><<<g, kBlock, 0, stream>>>(
                indptr, indices, src, n, th, split_heavy, L.l0.indptr, idx32,
                L.l0.khat, nullptr, ctl);
            CUDA_CHECK_LAST_ERROR(quantize_degrees_kernel);
            if (split_heavy) {
                const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
                quantize_degrees_heavy_kernel<Src, false>
                    <<<grid_occ(quantize_degrees_heavy_kernel<Src, false>,
                                ntiles, 1),
                       kBlock, 0, stream>>>(indptr, indices, src, n, nnz, idx32,
                                            L.l0.khat, nullptr, ctl);
                CUDA_CHECK_LAST_ERROR(quantize_degrees_heavy_kernel);
            }
        };
        auto launch_dir = [&](auto src) {
            using Src = decltype(src);
            const unsigned g =
                grid_occ(quantize_degrees_kernel<Src, true>, n, kWarpsPerBlock);
            quantize_degrees_kernel<Src, true><<<g, kBlock, 0, stream>>>(
                indptr, indices, src, n, th, split_heavy, L.l0.indptr, idx32,
                nullptr, L.l0.kstr, ctl);
            CUDA_CHECK_LAST_ERROR(quantize_degrees_kernel);
            if (split_heavy) {
                const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
                quantize_degrees_heavy_kernel<Src, true>
                    <<<grid_occ(quantize_degrees_heavy_kernel<Src, true>,
                                ntiles, 1),
                       kBlock, 0, stream>>>(indptr, indices, src, n, nnz, idx32,
                                            nullptr, L.l0.kstr, ctl);
                CUDA_CHECK_LAST_ERROR(quantize_degrees_heavy_kernel);
            }
        };
        if (incoming) {
            auto dispatch_dir = [&](auto* out_p, auto* in_p) {
                using WI =
                    std::remove_const_t<std::remove_pointer_t<decltype(out_p)>>;
                const bool fast_f32 = std::is_same_v<WI, float> &&
                                      res.s >= kF32ScaleMin &&
                                      res.s <= kF32ScaleMax;
                const float scale_f = fast_f32 ? std::ldexp(1.0f, res.s) : 0.0f;
                if (res.wkind == WKind::F32) {
                    launch_dir(QSrcDirectedExactF32<WI>{
                        out_p, in_p, unit_weight(res.s), L.l0.wf32});
                } else if (res.wkind == WKind::U32) {
                    launch_dir(QSrcDirected<WI, u32>{
                        out_p, in_p, res.s, scale_f, fast_f32, L.l0.wu32});
                } else {
                    launch_dir(QSrcDirected<WI, i64>{
                        out_p, in_p, res.s, scale_f, fast_f32, L.l0.wq});
                }
            };
            if (data_f32)
                dispatch_dir(static_cast<const float*>(data),
                             static_cast<const float*>(incoming));
            else
                dispatch_dir(static_cast<const double*>(data),
                             static_cast<const double*>(incoming));
        } else if (res.wkind == WKind::UNIT) {
            launch_undir(QSrcUnit{res.unit_q});
        } else if (res.wkind == WKind::I64) {
            if (data_f32)
                launch_undir(QSrcMat<float>{
                    EntryValue<float>{static_cast<const float*>(data),
                                      weighted},
                    res.s, L.l0.wq});
            else
                launch_undir(QSrcMat<double>{
                    EntryValue<double>{static_cast<const double*>(data),
                                       weighted},
                    res.s, L.l0.wq});
        } else if (data_f32) {
            const float* wf = static_cast<const float*>(data);
            if (wf32_copy != nullptr)
                launch_undir(
                    QSrcF32Copy{wf, std::ldexp(1.0f, res.s), wf32_copy});
            else
                launch_undir(QSrcF32{wf, std::ldexp(1.0f, res.s)});
        }
    } else {
        cuda_check(cudaMemsetAsync(L.l0.indptr, 0, sizeof(i64), stream),
                   "leiden: empty indptr");
    }

    // I4: replica union (iteration 1; rebuilt when s changes)
    if (L.p.replicas > 1 && n > 0) {
        replicate_union_verts_kernel<<<grid_items(L.p.n_union()), kBlock, 0,
                                       stream>>>(
            L.l0.indptr, L.l0.khat, L.l0.kstr, n, nnz, L.p.replicas,
            L.uni.indptr, L.uni.khat, L.uni.kstr);
        CUDA_CHECK_LAST_ERROR(replicate_union_verts_kernel);
        if (nnz > 0) {
            replicate_union_edges_kernel<<<grid_items(L.p.nnz_union()), kBlock,
                                           0, stream>>>(
                res.indices, res.wf32, res.wu32, res.wq, n, nnz, L.p.replicas,
                L.uni.indices, res.wkind == WKind::F32 ? L.uni.wf32 : nullptr,
                res.wkind == WKind::U32 ? L.uni.wu32 : nullptr,
                res.wkind == WKind::I64 ? L.uni.wq : nullptr);
            CUDA_CHECK_LAST_ERROR(replicate_union_edges_kernel);
        }
    }

    const Control h = read_control(ctl, stream, L.pinned);  // sync S2
    res.two_m_hat = h.two_m_hat;
    for (int c = 0; c < kNumClasses; ++c) res.class_count[c] = h.class_count[c];
    res.hub_ints = h.hub_ints;
    res.heavy_rows = h.heavy_rows;
    return res;
}

inline nb::dict info_dict(const IngestInfo& r, bool idx64) {
    nb::dict d;
    d["neg"] = (r.flags & kFlagNegative) != 0;
    d["nonfinite"] = (r.flags & kFlagNonFinite) != 0;
    d["canonical"] = (r.flags & kFlagNonCanonical) == 0;
    d["symmetric"] = (r.flags & kFlagAsymmetric) == 0;
    d["nnz_counted"] = r.n_counted;
    d["wmax_bits"] = r.wmax_bits;
    d["idx64"] = idx64;
    d["flags"] = r.flags;
    d["unit_zero"] = (r.flags & kFlagUnitZero) != 0;
    d["wmax"] = r.wmax;
    d["h_fwd"] = r.h_fwd;
    d["h_rev"] = r.h_rev;
    d["has_heavy"] = r.has_heavy;
    return d;
}

inline IngestInfo info_from_dict(const nb::dict& d) {
    IngestInfo r;
    r.flags = nb::cast<u32>(d["flags"]);
    r.n_counted = nb::cast<i64>(d["nnz_counted"]);
    r.wmax = nb::cast<double>(d["wmax"]);
    r.has_heavy =
        d.contains("has_heavy") ? nb::cast<bool>(d["has_heavy"]) : true;
    r.sym_wmax =
        d.contains("sym_wmax") ? nb::cast<double>(d["sym_wmax"]) : 2.0 * r.wmax;
    return r;
}

// Device accumulators of ingest_check, serialised by a host mutex.
__device__ Control g_ingest_check_ctl;

inline std::mutex& ingest_check_mutex() {
    static std::mutex m;
    return m;
}

using any_ro_array = nb::ndarray<nb::ro, nb::c_contig>;

inline bool is_gpu_device_type(int dt) {
    return dt == nb::device::cuda::value ||
           dt == nb::device::cuda_managed::value;
}

inline void check_ptr_alignment(const void* ptr, std::size_t align,
                                const char* name) {
    if (ptr != nullptr && reinterpret_cast<std::uintptr_t>(ptr) % align != 0) {
        throw std::invalid_argument(std::string("leiden: ") + name +
                                    " must be " + std::to_string(align) +
                                    "-byte aligned");
    }
}

inline IdxPtr check_idx_array(const any_ro_array& a, const char* name) {
    const auto dt = a.dtype();
    if (dt == nb::dtype<int>()) {
        if (a.size() > 0) check_ptr_alignment(a.data(), alignof(int), name);
        return IdxPtr{a.data(), false};
    }
    if (dt == nb::dtype<i64>()) {
        if (a.size() > 0) check_ptr_alignment(a.data(), alignof(i64), name);
        return IdxPtr{a.data(), true};
    }
    throw std::invalid_argument(std::string("leiden: ") + name +
                                " must have int32 or int64 dtype");
}

inline bool check_data_is_f32(const any_ro_array& data) {
    const auto dt = data.dtype();
    if (dt == nb::dtype<float>()) {
        if (data.size() > 0)
            check_ptr_alignment(data.data(), alignof(float), "data");
        return true;
    }
    if (dt == nb::dtype<double>()) {
        if (data.size() > 0)
            check_ptr_alignment(data.data(), alignof(double), "data");
        return false;
    }
    throw std::invalid_argument(
        "leiden: data must have float32 or float64 dtype");
}

// Host arrays are read in place, which needs pageable memory access.
inline void require_pageable_access() {
    if (!device_info().pageable_access)
        throw std::invalid_argument(
            "leiden: host (NumPy) input arrays need a GPU that reads "
            "pageable host memory; copy the arrays to the device instead");
}

inline int current_cuda_device() {
    int cur_dev = 0;
    cuda_check(cudaGetDevice(&cur_dev), "leiden: cudaGetDevice");
    return cur_dev;
}

template <typename Arr>
inline void check_gpu_array_device(const Arr& arr, int cur_dev,
                                   const char* name) {
    if (!is_gpu_device_type(arr.device_type()))
        throw std::invalid_argument(std::string(name) + " must be a GPU array");
    if (arr.device_type() == nb::device::cuda::value &&
        arr.device_id() != cur_dev)
        throw std::invalid_argument(
            std::string("leiden: ") + name + " is on CUDA device " +
            std::to_string(arr.device_id()) + ", expected current device " +
            std::to_string(cur_dev));
}

inline bool check_csr_devices(const any_ro_array& indptr,
                              const any_ro_array& indices,
                              const any_ro_array& data,
                              bool allow_host = true) {
    const bool h0 = indptr.device_type() == nb::device::cpu::value;
    const bool h1 = indices.device_type() == nb::device::cpu::value;
    const bool h2 = data.device_type() == nb::device::cpu::value;
    if (h0 && h1 && h2) {
        if (!allow_host)
            throw std::invalid_argument("leiden: expected device (GPU) arrays");
        require_pageable_access();
        return true;
    }
    if (is_gpu_device_type(indptr.device_type()) &&
        is_gpu_device_type(indices.device_type()) &&
        is_gpu_device_type(data.device_type())) {
        const int cur_dev = current_cuda_device();
        check_gpu_array_device(indptr, cur_dev, "indptr");
        check_gpu_array_device(indices, cur_dev, "indices");
        check_gpu_array_device(data, cur_dev, "data");
        return false;
    }
    throw std::invalid_argument(
        "leiden: indptr, indices, and data must all live on the host or all on "
        "the GPU");
}

// Scopes CuPy's current thread-local stream to `s` when it differs from
// `cupy.cuda.get_current_stream().ptr` (e.g. so `cp.empty` under
// `MemoryAsyncPool` allocates and frees on `s`). Construct while holding the
// GIL; destruction is noexcept and acquires the GIL if needed.
class CupyStreamScope {
   public:
    explicit CupyStreamScope(cudaStream_t s) {
        const auto target = reinterpret_cast<std::uintptr_t>(s);
        nb::object cuda = nb::module_::import_("cupy").attr("cuda");
        const auto cur = nb::cast<std::uintptr_t>(
            cuda.attr("get_current_stream")().attr("ptr"));
        if (target == cur) return;
        nb::object stream_cls = cuda.attr("Stream");
        nb::object ext;
        if (target == 0) {
            ext = stream_cls.attr("null");
        } else if (nb::hasattr(stream_cls, "from_external")) {
            nb::object ns =
                nb::module_::import_("types").attr("SimpleNamespace");
            nb::object wrap =
                ns("__cuda_stream__"_a = nb::cpp_function(
                       [target]() { return nb::make_tuple(0, target); }));
            ext = stream_cls.attr("from_external")(wrap);
        } else {
            ext = cuda.attr("ExternalStream")(target);
        }
        ext.attr("__enter__")();
        stream_ = std::move(ext);
    }

    ~CupyStreamScope() noexcept {
        if (!stream_.is_valid()) return;
        try {
            nb::gil_scoped_acquire gil;
            nb::error_scope err;
            try {
                stream_.attr("__exit__")(nb::none(), nb::none(), nb::none());
            } catch (nb::python_error& e) {
                e.discard_as_unraisable(stream_);
            }
            stream_.reset();
        } catch (...) {
        }
    }

    CupyStreamScope(const CupyStreamScope&) = delete;
    CupyStreamScope& operator=(const CupyStreamScope&) = delete;

   private:
    nb::object stream_;
};

template <typename WI>
nb::tuple canonicalize_impl(IdxPtr ip, const std::vector<i64>& raw, IdxPtr ix,
                            const WI* wdata, i64 n, i64 nnz, i64 cap,
                            double scale, double lossy_threshold,
                            cudaStream_t s) {
    // Scope internal CuPy allocations/frees (e.g. MemoryAsyncPool) to `s`.
    CupyStreamScope stream_scope(s);
    // The active CuPy allocator may differ from the input (CUDA or CUDA
    // managed). Its output pointers are GPU-accessible.
    auto empty = nb::module_::import_("cupy").attr("empty");
    nb::object indptr_out = empty(n + 1, "int64"), order = empty(nnz, "int32");
    auto offsets = nb::cast<nb::ndarray<i64, nb::c_contig>>(indptr_out);
    auto permutation = nb::cast<nb::ndarray<int, nb::c_contig>>(order);
    i64 unique;
    int wide = std::is_same_v<WI, double>;
    {
        Carver size;
        CanonBufs buf;
        buf.cub_bytes = CanonBufs::cub_temp(n, cap);
        buf.carve(size, cap);
        auto scratch = nb::cast<nb::ndarray<std::uint8_t, nb::c_contig>>(
            empty(size.used(), "uint8"));
        Carver carver{reinterpret_cast<char*>(scratch.data()), 0};
        buf.carve(carver, cap);
        nb::gil_scoped_release release;
        unique = run_synced(s, [&] {
            return run_canonicalize_order<WI>(
                ip, raw, ix, wdata, n, offsets.data(), permutation.data(), buf,
                cap, wide, s);
        });
    }
    const bool track_small =
        std::is_same_v<WI, double> && scale < 1.0 && lossy_threshold > 0.0;
    const double small_limit = track_small ? 2.0 * lossy_threshold : 0.0;
    nb::object indices_out = order;
    nb::object data_out = empty(unique, wide ? "float64" : "float32");
    nb::object small_out = track_small ? empty(unique, "float64") : nb::none();
    if (unique == nnz) {
        if (nnz) {
            auto values = nb::cast<nb::ndarray<WI, nb::c_contig>>(data_out);
            double* small_ptr =
                track_small
                    ? nb::cast<nb::ndarray<double, nb::c_contig>>(small_out)
                          .data()
                    : nullptr;
            canon_gather_kernel<WI><<<grid_items(nnz), kBlock, 0, s>>>(
                ix, wdata, permutation.data(), values.data(), nnz, scale,
                small_limit, small_ptr);
            CUDA_CHECK_LAST_ERROR(canon_gather_kernel);
        }
    } else {
        indices_out = empty(unique, "int32");
        auto cols = nb::cast<nb::ndarray<int, nb::c_contig>>(indices_out);
        if constexpr (std::is_same_v<WI, double>) {
            auto values = nb::cast<nb::ndarray<double, nb::c_contig>>(data_out);
            double* small_ptr =
                track_small
                    ? nb::cast<nb::ndarray<double, nb::c_contig>>(small_out)
                          .data()
                    : nullptr;
            canon_sum_kernel<double, double><<<grid_rows(n), kBlock, 0, s>>>(
                ip, ix, wdata, permutation.data(), offsets.data(), cols.data(),
                values.data(), n, scale, small_limit, small_ptr);
        } else if (wide) {
            auto values = nb::cast<nb::ndarray<double, nb::c_contig>>(data_out);
            canon_sum_kernel<float, double><<<grid_rows(n), kBlock, 0, s>>>(
                ip, ix, wdata, permutation.data(), offsets.data(), cols.data(),
                values.data(), n);
        } else {
            auto values = nb::cast<nb::ndarray<float, nb::c_contig>>(data_out);
            canon_sum_kernel<float, float><<<grid_rows(n), kBlock, 0, s>>>(
                ip, ix, wdata, permutation.data(), offsets.data(), cols.data(),
                values.data(), n);
        }
        CUDA_CHECK_LAST_ERROR(canon_sum_kernel);
    }
    {
        nb::gil_scoped_release release;
        cuda_check(cudaStreamSynchronize(s), "leiden: canonicalize sync");
    }
    if (track_small)
        return nb::make_tuple(indptr_out, indices_out, data_out, small_out);
    return nb::make_tuple(indptr_out, indices_out, data_out);
}

struct SymDirMeta {
    u64 sym_wmax_bits;
    int not_exact;
    int has_heavy;
};

__device__ __forceinline__ i64 sym_dir_lower_bound(IdxPtr arr, i64 lo, i64 hi,
                                                   i64 target) {
    while (lo < hi) {
        const i64 mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < target)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

__device__ __forceinline__ void flush_sym_meta(u64 max_bits, int not_exact,
                                               int has_heavy,
                                               SymDirMeta* meta) {
    __shared__ u64 s_max[kWarpsPerBlock];
    __shared__ int s_flags[kWarpsPerBlock];
    int flags = (not_exact ? 1 : 0) | (has_heavy ? 2 : 0);
    max_bits = warp_max(max_bits);
    flags = warp_or(flags);
    const int lane = threadIdx.x & (kWarp - 1), w = threadIdx.x / kWarp;
    if (lane == 0) {
        s_max[w] = max_bits;
        s_flags[w] = flags;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        u64 bm = 0;
        int bflags = 0;
        for (int i = 0; i < kWarpsPerBlock; ++i) {
            if (s_max[i] > bm) bm = s_max[i];
            bflags |= s_flags[i];
        }
        if (bm) atomicMax(&meta->sym_wmax_bits, bm);
        if (bflags & 1) atomicExch(&meta->not_exact, 1);
        if (bflags & 2) atomicExch(&meta->has_heavy, 1);
    }
}

constexpr i64 kSymTileEdges = kBlock * 8;

__device__ __forceinline__ i64 sym_dir_row_of(IdxPtr indptr, i64 lo, i64 hi,
                                              i64 j) {
    while (lo < hi) {
        const i64 mid = lo + ((hi - lo + 1) >> 1);
        if (indptr[mid] <= j)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

template <typename OutW>
__device__ __forceinline__ bool sym_is_zero_bits(OutW x) {
    if constexpr (std::is_same_v<OutW, float>)
        return (__float_as_uint(x) & 0x7fffffffu) == 0u;
    else
        return (static_cast<u64>(__double_as_longlong(x)) &
                0x7fffffffffffffffllu) == 0llu;
}

template <typename WI, typename OutW>
__global__ void sym_dir_count_lower_kernel(IdxPtr indptr, IdxPtr indices,
                                           EntryValue<WI> val, i64 n, i64 nnz,
                                           int* __restrict__ drop_cnt,
                                           i64* __restrict__ in_cnt,
                                           OutW* __restrict__ rev_w) {
    __shared__ i64 s_vlo, s_vhi;
    const int tid = threadIdx.x;
    const i64 ntiles = (nnz + kSymTileEdges - 1) / kSymTileEdges;
    for (i64 tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const i64 j0 = tile * kSymTileEdges;
        const i64 j1 = j0 + kSymTileEdges < nnz ? j0 + kSymTileEdges : nnz;
        if (tid == 0) s_vlo = sym_dir_row_of(indptr, 0, n - 1, j0);
        if (tid == 1) s_vhi = sym_dir_row_of(indptr, 0, n - 1, j1 - 1);
        __syncthreads();
        const i64 v_lo = s_vlo, v_hi = s_vhi;
        i64 v = v_lo;
        for (i64 j = j0 + tid; j < j1; j += kBlock) {
            if (v_lo != v_hi) {
                if (j == j0 + tid)
                    v = sym_dir_row_of(indptr, v_lo, v_hi, j);
                else if (j >= indptr[v + 1])
                    v = sym_dir_row_of(indptr, v + 1, v_hi, j);
            }
            const i64 u = indices[j];
            if (u == v || !val.positive(j)) {
                rev_w[j] = OutW(-2);
                atomicAdd(&drop_cnt[v], 1);
                continue;
            }
            if (v > u) continue;
            const i64 u_begin = indptr[u];
            const i64 u_end = indptr[u + 1];
            const i64 pos = sym_dir_lower_bound(indices, u_begin, u_end, v);
            if (pos < u_end && indices[pos] == v && val.positive(pos)) {
                rev_w[j] =
                    val.weighted ? static_cast<OutW>(val.data[pos]) : OutW(1);
                rev_w[pos] =
                    val.weighted ? static_cast<OutW>(val.data[j]) : OutW(1);
            } else {
                rev_w[j] = OutW(-1);
                atomicAdd(reinterpret_cast<u64*>(&in_cnt[u]), 1ull);
            }
        }
        __syncthreads();
    }
}

template <typename OutW>
__global__ void sym_dir_count_upper_kernel(IdxPtr indices,
                                           const OutW* __restrict__ rev_w,
                                           i64 nnz, i64* __restrict__ in_cnt) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 j = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         j < nnz; j += stride) {
        if (sym_is_zero_bits(rev_w[j]))
            atomicAdd(reinterpret_cast<u64*>(&in_cnt[indices[j]]), 1ull);
    }
}

__global__ void sym_dir_deg_kernel(IdxPtr indptr,
                                   const int* __restrict__ drop_cnt,
                                   const i64* __restrict__ in_cnt, i64 n,
                                   i64* __restrict__ out_indptr) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 v = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         v <= n; v += stride) {
        if (v < n) {
            const i64 fc =
                indptr[v + 1] - indptr[v] - static_cast<i64>(drop_cnt[v]);
            out_indptr[v] = fc + in_cnt[v];
        } else {
            out_indptr[v] = 0;
        }
    }
}

template <typename WI, typename OutW>
__global__ void sym_dir_scatter_in_kernel(
    IdxPtr indptr, IdxPtr indices, const WI* __restrict__ data, bool weighted,
    const OutW* __restrict__ rev_w, const i64* __restrict__ in_off,
    int* __restrict__ in_cursor, i64 n, i64 nnz, u64* __restrict__ in_pairs,
    int* __restrict__ in_cols, OutW* __restrict__ in_vals) {
    __shared__ i64 s_vlo, s_vhi;
    const int tid = threadIdx.x;
    const i64 ntiles = (nnz + kSymTileEdges - 1) / kSymTileEdges;
    for (i64 tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const i64 j0 = tile * kSymTileEdges;
        const i64 j1 = j0 + kSymTileEdges < nnz ? j0 + kSymTileEdges : nnz;
        if (tid == 0) s_vlo = sym_dir_row_of(indptr, 0, n - 1, j0);
        if (tid == 1) s_vhi = sym_dir_row_of(indptr, 0, n - 1, j1 - 1);
        __syncthreads();
        const i64 v_lo = s_vlo, v_hi = s_vhi;
        i64 v = v_lo;
        for (i64 j = j0 + tid; j < j1; j += kBlock) {
            const OutW rw = rev_w[j];
            if (rw != OutW(-1) && !sym_is_zero_bits(rw)) continue;
            if (v_lo != v_hi) {
                if (j == j0 + tid)
                    v = sym_dir_row_of(indptr, v_lo, v_hi, j);
                else if (j >= indptr[v + 1])
                    v = sym_dir_row_of(indptr, v + 1, v_hi, j);
            }
            const i64 u = indices[j];
            const i64 pos =
                in_off[u] + static_cast<i64>(atomicAdd(&in_cursor[u], 1));
            const OutW wo = weighted ? static_cast<OutW>(data[j]) : OutW(1);
            if constexpr (std::is_same_v<OutW, float>) {
                in_pairs[pos] = static_cast<u64>(static_cast<u32>(v)) |
                                (static_cast<u64>(__float_as_uint(wo)) << 32);
            } else {
                in_cols[pos] = static_cast<int>(v);
                in_vals[pos] = wo;
            }
        }
        __syncthreads();
    }
}

// Emit a symmetric traversal CSR with unique columns per row: diagonal and
// non-positive entries are dropped; surviving outgoing entries remain in sorted
// order, while the appended incoming-only tail (scattered concurrently by
// sym_dir_scatter_in_kernel) carries data_out = 0 and may be unsorted, so
// overall row order is unspecified.
template <typename WI, typename OutW>
__global__ void sym_dir_emit_linear_kernel(
    IdxPtr indptr, IdxPtr indices, const WI* __restrict__ data, bool weighted,
    const int* __restrict__ drop_cnt, const OutW* __restrict__ rev_w,
    const i64* __restrict__ in_off, const u64* __restrict__ in_pairs,
    const int* __restrict__ in_cols, const OutW* __restrict__ in_vals,
    const i64* __restrict__ out_indptr, i64 n, int* __restrict__ idx_out,
    OutW* __restrict__ data_out, OutW* __restrict__ in_out, SymDirMeta* meta) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    u64 max_bits = 0;
    int not_exact = 0;
    int has_heavy = 0;
    auto track = [&](OutW wo, OutW wi) {
        const u64 sb =
            weight_bits(static_cast<double>(wo) + static_cast<double>(wi));
        if (sb > max_bits) max_bits = sb;
        if ((wo != OutW(0) && wo != OutW(1)) ||
            (wi != OutW(0) && wi != OutW(1)))
            not_exact = 1;
    };
    for (i64 v = warp0; v < n; v += nwarps) {
        const i64 b = indptr[v];
        const i64 e = indptr[v + 1];
        const int dc = drop_cnt[v];
        i64 ob = out_indptr[v];
        if (lane == 0 && out_indptr[v + 1] - ob > kHeavyRowDeg) has_heavy = 1;
        if (dc == 0) {
            for (i64 j = b + lane; j < e; j += kWarp) {
                const OutW rw = rev_w[j];
                const OutW wo = weighted ? static_cast<OutW>(data[j]) : OutW(1);
                const OutW wi =
                    (rw != OutW(-1) && !sym_is_zero_bits(rw)) ? rw : OutW(0);
                const i64 dst = ob + (j - b);
                idx_out[dst] = static_cast<int>(indices[j]);
                data_out[dst] = wo;
                in_out[dst] = wi;
                track(wo, wi);
            }
            ob += (e - b);
        } else {
            for (i64 tile = b; tile < e; tile += kWarp) {
                const i64 j = tile + lane;
                const OutW rw = j < e ? rev_w[j] : OutW(-2);
                const bool keep = j < e && rw != OutW(-2);
                const u32 mask = __ballot_sync(kFullMask, keep);
                if (keep) {
                    const OutW wo =
                        weighted ? static_cast<OutW>(data[j]) : OutW(1);
                    const OutW wi = (rw != OutW(-1) && !sym_is_zero_bits(rw))
                                        ? rw
                                        : OutW(0);
                    const i64 dst = ob + __popc(mask & ((1u << lane) - 1));
                    idx_out[dst] = static_cast<int>(indices[j]);
                    data_out[dst] = wo;
                    in_out[dst] = wi;
                    track(wo, wi);
                }
                ob += __popc(mask);
            }
        }
        if (in_off) {
            const i64 ib = in_off[v];
            const i64 ie = in_off[v + 1];
            for (i64 k = ib + lane; k < ie; k += kWarp) {
                int col;
                OutW wi;
                if constexpr (std::is_same_v<OutW, float>) {
                    const u64 p = in_pairs[k];
                    col = static_cast<int>(static_cast<u32>(p));
                    wi = __uint_as_float(static_cast<u32>(p >> 32));
                } else {
                    col = in_cols[k];
                    wi = in_vals[k];
                }
                const i64 dst = ob + (k - ib);
                idx_out[dst] = col;
                data_out[dst] = OutW(0);
                in_out[dst] = wi;
                track(OutW(0), wi);
            }
        }
    }
    flush_sym_meta(max_bits, not_exact, has_heavy, meta);
}

// Build a symmetric traversal CSR with unique columns per row and separate
// outgoing/incoming weight arrays for directed Leiden. Diagonal and
// non-positive entries are dropped; surviving outgoing entries stay sorted,
// while appended incoming-only tail entries carry data = 0 and may be unsorted,
// leaving overall row order unspecified.
template <typename WI, typename OutW>
nb::tuple run_symmetrize_directed(IdxPtr indptr, IdxPtr indices, const WI* data,
                                  i64 n, i64 nnz, bool use_weights,
                                  cudaStream_t s) {
    // Scope internal CuPy allocations/frees (e.g. MemoryAsyncPool) to `s`.
    CupyStreamScope stream_scope(s);
    auto cp = nb::module_::import_("cupy");
    auto empty = cp.attr("empty");
    const char* out_dtype =
        std::is_same_v<OutW, double> ? "float64" : "float32";
    nb::object indptr_out = empty(n + 1, "int64");
    auto d_out_indptr =
        nb::cast<nb::ndarray<i64, nb::c_contig>>(indptr_out).data();
    if (n == 0 || nnz == 0) {
        {
            nb::gil_scoped_release release;
            cuda_check(
                cudaMemsetAsync(d_out_indptr, 0, (n + 1) * sizeof(i64), s),
                "leiden: symmetrize empty indptr");
            cuda_check(cudaStreamSynchronize(s), "leiden: symmetrize sync");
        }
        return nb::make_tuple(indptr_out, empty(0, "int32"),
                              empty(0, out_dtype), empty(0, out_dtype), 0.0,
                              true, false);
    }

    std::size_t scan_bytes = 0;
    {
        i64* p = nullptr;
        cuda_check(
            cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, p, p,
                                          cub_items(n + 1, "symmetrize scan")),
            "leiden: cub symmetrize scan query");
    }
    Carver s1_size;
    s1_size.take<int>(n);         // drop_cnt
    s1_size.take<i64>(n + 1);     // in_cnt -> in_off
    s1_size.take<int>(n);         // in_cursor
    s1_size.take<SymDirMeta>(1);  // meta
    s1_size.take<OutW>(nnz);      // rev_w (zero-initialized!)
    const std::size_t zero_bytes = s1_size.used();
    s1_size.bytes(scan_bytes);  // cub_scan
    nb::object s1_obj = empty(s1_size.used(), "uint8");
    char* s1_base = reinterpret_cast<char*>(
        nb::cast<nb::ndarray<std::uint8_t, nb::c_contig>>(s1_obj).data());
    Carver s1{s1_base, 0};
    int* drop_cnt = s1.take<int>(n);
    i64* in_cnt = s1.take<i64>(n + 1);
    int* in_cursor = s1.take<int>(n);
    SymDirMeta* meta = s1.take<SymDirMeta>(1);
    OutW* rev_w = s1.take<OutW>(nnz);
    void* cub_scan = s1.bytes(scan_bytes);

    const i64 ntiles = (nnz + kSymTileEdges - 1) / kSymTileEdges;
    i64 out_nnz = 0, h_total_in = 0;
    {
        nb::gil_scoped_release release;
        run_synced(s, [&] {
            cuda_check(cudaMemsetAsync(s1_base, 0, zero_bytes, s),
                       "leiden: symmetrize zero");
            const EntryValue<WI> val{data, use_weights};
            sym_dir_count_lower_kernel<WI, OutW>
                <<<grid_occ(sym_dir_count_lower_kernel<WI, OutW>, ntiles, 1),
                   kBlock, 0, s>>>(indptr, indices, val, n, nnz, drop_cnt,
                                   in_cnt, rev_w);
            CUDA_CHECK_LAST_ERROR(sym_dir_count_lower_kernel);
            sym_dir_count_upper_kernel<OutW><<<grid_items(nnz), kBlock, 0, s>>>(
                indices, rev_w, nnz, in_cnt);
            CUDA_CHECK_LAST_ERROR(sym_dir_count_upper_kernel);
            sym_dir_deg_kernel<<<grid_items(n + 1), kBlock, 0, s>>>(
                indptr, drop_cnt, in_cnt, n, d_out_indptr);
            CUDA_CHECK_LAST_ERROR(sym_dir_deg_kernel);
            std::size_t tb = scan_bytes;
            cuda_check(cub::DeviceScan::ExclusiveSum(
                           cub_scan, tb, d_out_indptr, d_out_indptr,
                           cub_items(n + 1, "symmetrize offsets"), s),
                       "leiden: symmetrize offsets");
            tb = scan_bytes;
            cuda_check(cub::DeviceScan::ExclusiveSum(
                           cub_scan, tb, in_cnt, in_cnt,
                           cub_items(n + 1, "symmetrize in_off"), s),
                       "leiden: symmetrize in_off");
            cuda_check(cudaMemcpyAsync(&out_nnz, d_out_indptr + n, sizeof(i64),
                                       cudaMemcpyDeviceToHost, s),
                       "leiden: symmetrize out_nnz");
            cuda_check(cudaMemcpyAsync(&h_total_in, in_cnt + n, sizeof(i64),
                                       cudaMemcpyDeviceToHost, s),
                       "leiden: symmetrize total_in");
            cuda_check(cudaStreamSynchronize(s), "leiden: symmetrize sync");
        });
    }

    nb::object indices_out = empty(out_nnz, "int32");
    nb::object data_out = empty(out_nnz, out_dtype);
    nb::object in_out = empty(out_nnz, out_dtype);
    if (out_nnz == 0)
        return nb::make_tuple(indptr_out, indices_out, data_out, in_out, 0.0,
                              true, false);

    auto d_idx_out =
        nb::cast<nb::ndarray<int, nb::c_contig>>(indices_out).data();
    auto d_data_out =
        nb::cast<nb::ndarray<OutW, nb::c_contig>>(data_out).data();
    auto d_in_out = nb::cast<nb::ndarray<OutW, nb::c_contig>>(in_out).data();

    nb::object s2_obj;
    u64* in_pairs = nullptr;
    int* in_cols = nullptr;
    OutW* in_vals = nullptr;
    if (h_total_in > 0) {
        Carver s2_size;
        if constexpr (std::is_same_v<OutW, float>) {
            s2_size.take<u64>(h_total_in);
        } else {
            s2_size.take<int>(h_total_in);
            s2_size.take<OutW>(h_total_in);
        }
        s2_obj = empty(s2_size.used(), "uint8");
        Carver s2{reinterpret_cast<char*>(
                      nb::cast<nb::ndarray<std::uint8_t, nb::c_contig>>(s2_obj)
                          .data()),
                  0};
        if constexpr (std::is_same_v<OutW, float>) {
            in_pairs = s2.take<u64>(h_total_in);
        } else {
            in_cols = s2.take<int>(h_total_in);
            in_vals = s2.take<OutW>(h_total_in);
        }
    }

    SymDirMeta h_meta{0, 0, 0};
    {
        nb::gil_scoped_release release;
        run_synced(s, [&] {
            if (h_total_in > 0) {
                sym_dir_scatter_in_kernel<WI, OutW>
                    <<<grid_occ(sym_dir_scatter_in_kernel<WI, OutW>, ntiles, 1),
                       kBlock, 0, s>>>(indptr, indices, data, use_weights,
                                       rev_w, in_cnt, in_cursor, n, nnz,
                                       in_pairs, in_cols, in_vals);
                CUDA_CHECK_LAST_ERROR(sym_dir_scatter_in_kernel);
            }
            sym_dir_emit_linear_kernel<WI, OutW>
                <<<grid_occ(sym_dir_emit_linear_kernel<WI, OutW>, n,
                            kWarpsPerBlock),
                   kBlock, 0, s>>>(indptr, indices, data, use_weights, drop_cnt,
                                   rev_w, h_total_in > 0 ? in_cnt : nullptr,
                                   in_pairs, in_cols, in_vals, d_out_indptr, n,
                                   d_idx_out, d_data_out, d_in_out, meta);
            CUDA_CHECK_LAST_ERROR(sym_dir_emit_linear_kernel);
            cuda_check(cudaMemcpyAsync(&h_meta, meta, sizeof(SymDirMeta),
                                       cudaMemcpyDeviceToHost, s),
                       "leiden: symmetrize meta");
            cuda_check(cudaStreamSynchronize(s), "leiden: symmetrize sync");
        });
    }
    const double sym_wmax = value_from_bits(h_meta.sym_wmax_bits, false);
    const bool exact_f32 = h_meta.not_exact == 0;
    const bool has_heavy = h_meta.has_heavy != 0;
    return nb::make_tuple(indptr_out, indices_out, data_out, in_out, sym_wmax,
                          exact_f32, has_heavy);
}

inline void register_ingest_api(nb::module_& m) {
    m.def(
        "symmetrize_directed",
        [](any_ro_array indptr, any_ro_array indices, any_ro_array data,
           bool use_weights, std::uintptr_t stream, bool validated) {
            if (indptr.ndim() != 1 || indptr.size() < 1)
                throw std::invalid_argument(
                    "indptr must be 1-D with n + 1 entries");
            const i64 n = static_cast<i64>(indptr.size()) - 1;
            const i64 nnz = static_cast<i64>(indices.size());
            if (n >= kMaxVertices - 1)
                throw std::invalid_argument(
                    "leiden: n must be in [0, 2^30 - 1)");
            if (indices.ndim() != 1 || data.ndim() != 1 ||
                static_cast<i64>(data.size()) != nnz)
                throw std::invalid_argument(
                    "data and indices must be 1-D with equal length");
            check_csr_devices(indptr, indices, data, /*allow_host=*/true);
            const IdxPtr ip = check_idx_array(indptr, "indptr");
            const IdxPtr ix = check_idx_array(indices, "indices");
            const bool f32 = check_data_is_f32(data);
            const void* wdata = data.data();
            const auto s = (cudaStream_t)stream;
            if (!validated) {
                nb::gil_scoped_release release;
                std::lock_guard<std::mutex> lock(ingest_check_mutex());
                void* ctl = nullptr;
                cuda_check(cudaGetSymbolAddress(&ctl, g_ingest_check_ctl),
                           "leiden: symmetrize_directed check accumulators");
                const IngestInfo info = run_synced(s, [&] {
                    if (f32)
                        return run_ingest_check<float>(
                            ip, ix, static_cast<const float*>(wdata), n, nnz,
                            use_weights, static_cast<Control*>(ctl), nullptr, s,
                            /*verify_symmetry=*/false);
                    return run_ingest_check<double>(
                        ip, ix, static_cast<const double*>(wdata), n, nnz,
                        use_weights, static_cast<Control*>(ctl), nullptr, s,
                        /*verify_symmetry=*/false);
                });
                if (info.flags & kFlagNonCanonical)
                    throw std::invalid_argument(
                        "leiden: symmetrize_directed requires canonical CSR "
                        "rows (strictly increasing column indices)");
                if (info.flags & (kFlagNonFinite | kFlagNegative))
                    throw std::invalid_argument(
                        "leiden: adjacency weights must be finite and "
                        "non-negative");
            }
            if (f32)
                return run_symmetrize_directed<float, float>(
                    ip, ix, static_cast<const float*>(wdata), n, nnz,
                    use_weights, s);
            if (!use_weights)
                return run_symmetrize_directed<double, float>(
                    ip, ix, static_cast<const double*>(wdata), n, nnz, false,
                    s);
            return run_symmetrize_directed<double, double>(
                ip, ix, static_cast<const double*>(wdata), n, nnz, true, s);
        },
        "indptr"_a.noconvert(), nb::kw_only(), "indices"_a.noconvert(),
        "data"_a.noconvert(), "use_weights"_a = true, "stream"_a = 0,
        "validated"_a = false);
    m.def(
        "ingest_check",
        [](any_ro_array indptr, any_ro_array indices, any_ro_array data,
           bool use_weights, std::uintptr_t pinned, std::uintptr_t stream) {
            if (indptr.ndim() != 1 || indptr.size() < 1)
                throw std::invalid_argument(
                    "indptr must be 1-D with n + 1 entries");
            const i64 n = static_cast<i64>(indptr.size()) - 1;
            const i64 nnz = static_cast<i64>(indices.size());
            if (static_cast<i64>(data.size()) != nnz)
                throw std::invalid_argument(
                    "data and indices must have equal length");
            check_csr_devices(indptr, indices, data);
            const IdxPtr ip = check_idx_array(indptr, "indptr");
            const IdxPtr ix = check_idx_array(indices, "indices");
            const bool f32 = check_data_is_f32(data);
            if (pinned != 0)
                check_ptr_alignment(reinterpret_cast<const void*>(pinned),
                                    alignof(Control), "pinned");
            const void* wdata = data.data();
            IngestInfo r;
            {
                nb::gil_scoped_release release;
                const auto s = (cudaStream_t)stream;
                std::lock_guard<std::mutex> lock(ingest_check_mutex());
                void* ctl = nullptr;
                cuda_check(cudaGetSymbolAddress(&ctl, g_ingest_check_ctl),
                           "leiden: ingest_check accumulators");
                r = run_synced(s, [&] {
                    if (f32)
                        return run_ingest_check<float>(
                            ip, ix, static_cast<const float*>(wdata), n, nnz,
                            use_weights, static_cast<Control*>(ctl),
                            reinterpret_cast<void*>(pinned), s);
                    return run_ingest_check<double>(
                        ip, ix, static_cast<const double*>(wdata), n, nnz,
                        use_weights, static_cast<Control*>(ctl),
                        reinterpret_cast<void*>(pinned), s);
                });
            }
            return info_dict(r, ix.is64);
        },
        "indptr"_a.noconvert(), nb::kw_only(), "indices"_a.noconvert(),
        "data"_a.noconvert(), "use_weights"_a, "pinned"_a = 0, "stream"_a = 0);

    m.def(
        "canonicalize",
        [](any_ro_array indptr, any_ro_array indices, any_ro_array data,
           long long chunk_entries, double scale, double lossy_threshold,
           std::uintptr_t stream) {
            if (indptr.ndim() != 1 || indptr.size() < 1)
                throw std::invalid_argument(
                    "indptr must be 1-D with n + 1 entries");
            const i64 n = static_cast<i64>(indptr.size()) - 1;
            const i64 nnz = static_cast<i64>(indices.size());
            if (n >= kMaxVertices || static_cast<i64>(data.size()) != nnz)
                throw std::invalid_argument(
                    "leiden: invalid canonicalization shape");
            if (chunk_entries < 1 || chunk_entries > kCanonChunk)
                throw std::invalid_argument(
                    "chunk_entries must be in [1, 2^26]");
            if (!std::isfinite(scale) || !(scale > 0.0 && scale <= 1.0))
                throw std::invalid_argument(
                    "leiden: scale must be finite and in (0, 1]");
            if (!std::isfinite(lossy_threshold) || lossy_threshold < 0.0)
                throw std::invalid_argument(
                    "leiden: lossy_threshold must be finite and >= 0");
            check_csr_devices(indptr, indices, data, /*allow_host=*/false);
            const IdxPtr ip = check_idx_array(indptr, "indptr");
            const IdxPtr ix = check_idx_array(indices, "indices");
            const bool f32 = check_data_is_f32(data);
            if (f32 && (scale < 1.0 || lossy_threshold > 0.0))
                throw std::invalid_argument(
                    "leiden: prescaling in canonicalize requires float64 data");
            const auto s = (cudaStream_t)stream;
            std::vector<i64> raw(n + 1);
            {
                nb::gil_scoped_release release;
                if (ip.is64) {
                    cuda_check(
                        cudaMemcpyAsync(raw.data(), ip.p, (n + 1) * sizeof(i64),
                                        cudaMemcpyDeviceToHost, s),
                        "leiden: canonicalize indptr");
                    cuda_check(cudaStreamSynchronize(s),
                               "leiden: canonicalize sync");
                } else {
                    std::vector<int> raw32(n + 1);
                    cuda_check(cudaMemcpyAsync(raw32.data(), ip.p,
                                               (n + 1) * sizeof(int),
                                               cudaMemcpyDeviceToHost, s),
                               "leiden: canonicalize indptr");
                    cuda_check(cudaStreamSynchronize(s),
                               "leiden: canonicalize sync");
                    for (i64 v = 0; v <= n; ++v) raw[v] = raw32[v];
                }
            }
            if (raw.front() != 0 || raw.back() != nnz)
                throw std::invalid_argument(
                    "leiden: indptr must start at 0 and end at nnz");
            i64 max_row = 0;
            for (i64 v = 0; v < n; ++v) {
                if (raw[v + 1] < raw[v] || raw[v + 1] > nnz ||
                    raw[v + 1] - raw[v] >= (1ll << 31))
                    throw std::invalid_argument(
                        "leiden: invalid row length in canonicalization");
                max_row = std::max(max_row, raw[v + 1] - raw[v]);
            }
            const i64 cap = canon_chunk_cap(nnz, max_row, chunk_entries);
            if (f32)
                return canonicalize_impl<float>(
                    ip, raw, ix, static_cast<const float*>(data.data()), n, nnz,
                    cap, 1.0, 0.0, s);
            return canonicalize_impl<double>(
                ip, raw, ix, static_cast<const double*>(data.data()), n, nnz,
                cap, scale, lossy_threshold, s);
        },
        "indptr"_a.noconvert(), nb::kw_only(), "indices"_a.noconvert(),
        "data"_a.noconvert(), "chunk_entries"_a = kCanonChunk, "scale"_a = 1.0,
        "lossy_threshold"_a = 0.0, "stream"_a = 0);
}

// int64 column indices -> int32; out-of-range values -> -1, which ingest_check
// rejects (Python's chunked copy on GPUs without pageable access).
__global__ void narrow_indices_kernel(const i64* __restrict__ src, i64 m, i64 n,
                                      int* __restrict__ dst) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 i = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x; i < m;
         i += stride) {
        const i64 u = src[i];
        dst[i] = (u >= 0 && u < n) ? static_cast<int>(u) : -1;
    }
}

template <typename Device>
void register_narrow_indices(nb::module_& m) {
    m.def(
        "narrow_indices",
        [](gpu_array_c<const i64, Device> src, gpu_array_c<int, Device> dst,
           long long n, std::uintptr_t stream) {
            if constexpr (std::is_same_v<Device, nb::device::cuda>) {
                const int cur_dev = current_cuda_device();
                check_gpu_array_device(src, cur_dev, "src");
                check_gpu_array_device(dst, cur_dev, "dst");
            }
            const i64 count = static_cast<i64>(src.size());
            if (static_cast<i64>(dst.size()) != count)
                throw std::invalid_argument("src and dst must match");
            if (n < 0 || n >= kMaxVertices)
                throw std::invalid_argument("leiden: n must be in [0, 2^30)");
            if (count > 0) {
                check_ptr_alignment(src.data(), alignof(i64), "src");
                check_ptr_alignment(dst.data(), alignof(int), "dst");
                narrow_indices_kernel<<<grid_items(count), kBlock, 0,
                                        (cudaStream_t)stream>>>(
                    src.data(), count, n, dst.data());
                CUDA_CHECK_LAST_ERROR(narrow_indices_kernel);
            }
        },
        "src"_a.noconvert(), nb::kw_only(), "dst"_a.noconvert(), "n"_a,
        "stream"_a = 0);
}

inline void register_ingest(nb::module_& m) {
    m.attr("FLAG_DIRECTED_EXACT_F32") = static_cast<u32>(kFlagDirectedExactF32);
    m.attr("HEAVY_ROW_DEG") = kHeavyRowDeg;
    register_ingest_api(m);
    REGISTER_GPU_BINDINGS(register_narrow_indices, m);
}

}  // namespace leiden

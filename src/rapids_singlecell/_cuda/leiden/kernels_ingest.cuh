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
                                                  i64 rb, i64 j, i64 n_global,
                                                  ScanPartial& p) {
    const i64 u = indices[j];
    if (u < 0 || u >= n_global) {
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
                                   EntryValue<WI> val, i64 n_local, i64 nnz,
                                   i64 v0, i64 n_global, Control* ctl) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 warp0 =
        static_cast<i64>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    ScanPartial p;
    for (i64 lv = warp0; lv < n_local; lv += nwarps) {
        const i64 v = v0 + lv;
        const i64 b = indptr[lv];
        const i64 e = indptr[lv + 1];
        if (lane == 0) {
            if (e < b || (lv == 0 && b != 0) || (lv == n_local - 1 && e != nnz))
                p.flags |= kFlagBadIndptr;
            if (e - b >= (1ll << 31)) p.flags |= kFlagRowTooLong;
        }
        if (e < b || b < 0 || e > nnz) continue;  // warp-uniform guard
        if (e - b > kHeavyRowDeg) {
            if (lane == 0) p.flags |= kFlagHasHeavy;
            continue;  // handled by edge-partitioned heavy kernel
        }
        for (i64 j = b + lane; j < e; j += kWarp)
            ingest_scan_entry(indices, val, v, b, j, n_global, p);
    }
    flush_scan_partial(p, ctl);
}

template <typename WI>
__global__ void ingest_scan_heavy_kernel(IdxPtr indptr, IdxPtr indices,
                                         EntryValue<WI> val, i64 n_local,
                                         i64 nnz, i64 v0, i64 n_global,
                                         Control* ctl) {
    __shared__ i64 s_rows[3];
    const int tid = threadIdx.x;
    const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
    ScanPartial p;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kHeavyTile;
        const i64 e1 = e0 + kHeavyTile < nnz ? e0 + kHeavyTile : nnz;
        for_each_heavy_row_in_tile(
            indptr, n_local, e0, e1, s_rows,
            [&](i64 lv, i64 rb, i64, i64 sb, i64 se) {
                const i64 v = v0 + lv;
                for (i64 j = sb + tid; j < se; j += blockDim.x)
                    ingest_scan_entry(indices, val, v, rb, j, n_global, p);
            });
    }
    flush_scan_partial(p, ctl);
}

struct IngestInfo {
    u32 flags = 0;
    u64 wmax_bits = 0;
    double wmax = 0.0;  // max counted value (1.0 for unit weights)
    i64 n_counted = 0;  // nnz_c
    i64 n_upper = 0;    // counted entries with v < u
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
                            i64 n_local, i64 nnz, bool use_weights,
                            Control* ctl, void* pinned, cudaStream_t s,
                            i64 v0 = 0, i64 n_global = -1) {
    if (n_global < 0) n_global = n_local;
    if (n_global < 0 || n_global >= kMaxVertices - 1)  // and its CUB scans fit
        throw std::invalid_argument("leiden: n must be in [0, 2^30 - 1)");
    if (v0 < 0 || n_local < 0 || v0 + n_local > n_global)
        throw std::invalid_argument("leiden: row range out of bounds");
    if (n_local == 0) {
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
        <<<grid_occ(ingest_scan_kernel<WI>, n_local, kWarpsPerBlock), kBlock, 0,
           s>>>(indptr, indices, val, n_local, nnz, v0, n_global, ctl);
    CUDA_CHECK_LAST_ERROR(ingest_scan_kernel);
    Control h = read_control(ctl, s, pinned);
    const bool has_heavy = (h.flags & kFlagHasHeavy) != 0;
    if (has_heavy && !(h.flags & kFlagBadIndptr) && nnz > 0) {
        const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
        ingest_scan_heavy_kernel<WI>
            <<<grid_occ(ingest_scan_heavy_kernel<WI>, ntiles, 1), kBlock, 0,
               s>>>(indptr, indices, val, n_local, nnz, v0, n_global, ctl);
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
    info.n_upper = h.n_upper;
    if (v0 == 0 && n_local == n_global) {
        if (info.h_fwd != info.h_rev || 2 * info.n_upper != info.n_counted) {
            info.flags |= kFlagAsymmetric;
        } else if (info.n_counted > 0 &&
                   !(info.flags &
                     (kFlagNonCanonical | kFlagNegative | kFlagNonFinite))) {
            const i64 ntiles = (nnz + kSymTile - 1) / kSymTile;
            ingest_verify_sym_kernel<WI>
                <<<grid_occ(ingest_verify_sym_kernel<WI>, ntiles, 1), kBlock, 0,
                   s>>>(indptr, indices, val, n_local, nnz, ctl);
            CUDA_CHECK_LAST_ERROR(ingest_verify_sym_kernel);
            h = read_control(ctl, s, pinned);
            info.flags = h.flags & ~kFlagHasHeavy;
        }
    } else if (info.h_fwd != info.h_rev || 2 * info.n_upper != info.n_counted) {
        info.flags |= kFlagAsymmetric;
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

// I2, warp per row; also writes the int64 offsets and int32 indices copies.
template <typename Src>
__global__ void quantize_degrees_kernel(IdxPtr indptr, IdxPtr indices, Src src,
                                        i64 n_local, i64 v0, ClassThresholds th,
                                        bool split_heavy,
                                        i64* __restrict__ indptr64,
                                        int* __restrict__ idx32,
                                        i64* __restrict__ khat, Control* ctl) {
    __shared__ i64 s_two_m[kWarpsPerBlock];
    __shared__ i64 s_hub[kWarpsPerBlock];
    __shared__ i64 s_heavy[kWarpsPerBlock];
    __shared__ i64 s_cls[kWarpsPerBlock][kNumClasses];
    const int lane = threadIdx.x & (kWarp - 1), wib = threadIdx.x / kWarp;
    const i64 warp0 = static_cast<i64>(blockIdx.x) * kWarpsPerBlock + wib;
    const i64 nwarps = static_cast<i64>(gridDim.x) * kWarpsPerBlock;
    i64 two_m = 0, hub = 0, heavy = 0;
    i64 cls[kNumClasses] = {};
    for (i64 lv = warp0; lv < n_local; lv += nwarps) {
        const i64 v = v0 + lv;
        const i64 b = indptr[lv];
        const i64 e = indptr[lv + 1];
        const i64 deg = e - b;
        if (split_heavy && deg > kHeavyRowDeg) {
            if (lane == 0) {
                const int c = degree_class(deg, th);
                if (indptr64) {
                    indptr64[lv] = b;
                    if (lv == n_local - 1) indptr64[n_local] = e;
                }
                khat[v] = 0;
                hub += hub_ints(deg);
                ++heavy;
                ++cls[c];
            }
            continue;
        }
        i64 k = 0;
        for (i64 j = b + lane; j < e; j += kWarp) {
            const i64 u = indices[j];
            if (idx32) idx32[j] = static_cast<int>(u);
            k += src(j, u != v);
        }
        k = warp_sum(k);
        if (lane == 0) {
            const int c = degree_class(deg, th);
            if (indptr64) {
                indptr64[lv] = b;
                if (lv == n_local - 1) indptr64[n_local] = e;
            }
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

template <typename Src>
__global__ void quantize_degrees_heavy_kernel(IdxPtr indptr, IdxPtr indices,
                                              Src src, i64 n_local, i64 v0,
                                              i64 nnz, int* __restrict__ idx32,
                                              i64* __restrict__ khat,
                                              Control* ctl) {
    __shared__ i64 s_rows[3];
    __shared__ i64 s_w[kWarpsPerBlock];
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1), wib = tid / kWarp;
    const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
    i64 block_two_m = 0;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kHeavyTile;
        const i64 e1 = e0 + kHeavyTile < nnz ? e0 + kHeavyTile : nnz;
        for_each_heavy_row_in_tile(
            indptr, n_local, e0, e1, s_rows,
            [&](i64 lv, i64, i64, i64 sb, i64 se) {
                const i64 v = v0 + lv;
                i64 k = 0;
                for (i64 j = sb + tid; j < se; j += blockDim.x) {
                    const i64 u = indices[j];
                    if (idx32) idx32[j] = static_cast<int>(u);
                    k += src(j, u != v);
                }
                k = warp_sum(k);
                if (lane == 0) s_w[wib] = k;
                __syncthreads();
                if (tid == 0) {
                    i64 sum = 0;
                    for (int q = 0; q < kWarpsPerBlock; ++q) sum += s_w[q];
                    if (sum) {
                        atomicAdd(reinterpret_cast<u64*>(&khat[v]),
                                  static_cast<u64>(sum));
                        block_two_m += sum;
                    }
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
                                             i64 n, i64 nnz0, int R,
                                             i64* __restrict__ indptr_u,
                                             i64* __restrict__ khat_u) {
    const i64 rows = static_cast<i64>(R) * n;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 x = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         x < rows; x += stride) {
        const i64 r = x / n, v = x - r * n;
        indptr_u[x] = r * nnz0 + indptr0[v];
        if (x == rows - 1) indptr_u[rows] = static_cast<i64>(R) * nnz0;
        khat_u[x] = khat0[v];
    }
}

__global__ void replicate_union_edges_kernel(
    const int* __restrict__ idx0, const float* __restrict__ wf0,
    const i64* __restrict__ wq0, i64 n, i64 nnz0, int R,
    int* __restrict__ idx_u, float* __restrict__ wf_u, i64* __restrict__ wq_u) {
    const i64 total = static_cast<i64>(R) * nnz0;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 e = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < total; e += stride) {
        const i64 r = e / nnz0, j = e - r * nnz0;
        idx_u[e] = static_cast<int>(r * n) + idx0[j];
        if (wf_u) wf_u[e] = wf0[j];
        if (wq_u) wq_u[e] = wq0[j];
    }
}

inline WKind level0_kind(u32 flags, bool weighted, bool data_is_f32, int s) {
    if (!weighted) return (flags & kFlagUnitZero) ? WKind::I64 : WKind::UNIT;
    if (data_is_f32 && s >= kF32ScaleMin && s <= kF32ScaleMax)
        return WKind::F32;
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
    const i64* wq = nullptr;
};

inline void check_gamma(double gamma) {
    if (!(gamma >= 0.0 && gamma <= kGammaMax))
        throw std::invalid_argument(
            "leiden: resolution must be finite and in [0, 2**20]");
}

// I2 (+ I4) for one scale; the input passed I1 without a pending fix-up.
inline QuantizeResult run_quantize(
    IdxPtr indptr, IdxPtr indices, const void* data, bool data_f32, i64 n,
    i64 nnz, bool use_weights, double gamma, const IngestInfo& info, Layout& L,
    const ClassThresholds& th, cudaStream_t stream, i64 v0 = 0, i64 v1 = -1) {
    if (v1 < 0) v1 = n;
    const i64 n_local = v1 - v0;
    check_gamma(gamma);
    if (info.flags & (kFlagNonCanonical | kFlagAsymmetric))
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
    res.wkind = level0_kind(info.flags, weighted, data_f32, res.s);
    // fp32 host input with resolutions of both kinds has an I64 layout without
    // an fp32 copy: its F32 resolutions read the identical W0q
    if (host && res.wkind == WKind::F32 && L.l0.wf32 == nullptr &&
        L.l0.wq != nullptr)
        res.wkind = WKind::I64;
    const bool ok = (res.wkind != WKind::I64 || L.l0.wq != nullptr) &&
                    ((idx_is_32 && !host) || L.l0.indices != nullptr) &&
                    (res.wkind != WKind::F32 || !host || L.l0.wf32 != nullptr);
    if (!ok) throw std::logic_error("leiden: the layout lacks a level-0 array");
    Control* ctl = L.ctl;
    clear_control(ctl, stream);
    int* idx32 = idx_is_32 && !host ? nullptr : L.l0.indices;
    float* wf32_copy = host ? L.l0.wf32 : nullptr;
    res.indptr = (L.p.borrow_indptr && indptr.is64)
                     ? static_cast<const i64*>(indptr.p)
                     : L.l0.indptr;
    res.indices = idx32 != nullptr ? idx32 : static_cast<const int*>(indices.p);
    res.wf32 = res.wkind != WKind::F32 ? nullptr
               : wf32_copy != nullptr  ? wf32_copy
                                       : static_cast<const float*>(data);
    res.wq = res.wkind == WKind::I64 ? L.l0.wq : nullptr;

    const bool split_heavy = info.has_heavy && nnz > kHeavyRowDeg;
    if (n_local > 0) {
        auto launch = [&](auto src) {
            using Src = decltype(src);
            const unsigned g =
                grid_occ(quantize_degrees_kernel<Src>, n_local, kWarpsPerBlock);
            quantize_degrees_kernel<Src><<<g, kBlock, 0, stream>>>(
                indptr, indices, src, n_local, v0, th, split_heavy, L.l0.indptr,
                idx32, L.l0.khat, ctl);
            CUDA_CHECK_LAST_ERROR(quantize_degrees_kernel);
            if (split_heavy) {
                const i64 ntiles = (nnz + kHeavyTile - 1) / kHeavyTile;
                quantize_degrees_heavy_kernel<Src>
                    <<<grid_occ(quantize_degrees_heavy_kernel<Src>, ntiles, 1),
                       kBlock, 0, stream>>>(indptr, indices, src, n_local, v0,
                                            nnz, idx32, L.l0.khat, ctl);
                CUDA_CHECK_LAST_ERROR(quantize_degrees_heavy_kernel);
            }
        };
        if (res.wkind == WKind::UNIT) {
            launch(QSrcUnit{res.unit_q});
        } else if (res.wkind == WKind::I64) {
            if (data_f32)
                launch(QSrcMat<float>{
                    EntryValue<float>{static_cast<const float*>(data),
                                      weighted},
                    res.s, L.l0.wq});
            else
                launch(QSrcMat<double>{
                    EntryValue<double>{static_cast<const double*>(data),
                                       weighted},
                    res.s, L.l0.wq});
        } else if (data_f32) {
            const float* wf = static_cast<const float*>(data);
            if (wf32_copy != nullptr)
                launch(QSrcF32Copy{wf, std::ldexp(1.0f, res.s), wf32_copy});
            else
                launch(QSrcF32{wf, std::ldexp(1.0f, res.s)});
        }
    } else if (L.l0.indptr) {
        cuda_check(cudaMemsetAsync(L.l0.indptr, 0, sizeof(i64), stream),
                   "leiden: empty indptr");
    }

    // I4: replica union (iteration 1; rebuilt when s changes)
    if (L.p.replicas > 1 && n > 0) {
        replicate_union_verts_kernel<<<grid_items(L.p.n_union()), kBlock, 0,
                                       stream>>>(res.indptr, L.l0.khat, n, nnz,
                                                 L.p.replicas, L.uni.indptr,
                                                 L.uni.khat);
        CUDA_CHECK_LAST_ERROR(replicate_union_verts_kernel);
        if (nnz > 0) {
            replicate_union_edges_kernel<<<grid_items(L.p.nnz_union()), kBlock,
                                           0, stream>>>(
                res.indices, res.wf32, res.wq, n, nnz, L.p.replicas,
                L.uni.indices, res.wkind == WKind::F32 ? L.uni.wf32 : nullptr,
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
    d["n_upper"] = r.n_upper;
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
    return r;
}

// Device accumulators of ingest_check, serialised per device by a host mutex
// so parallel multi-GPU ingest across distinct GPUs runs concurrently.
__device__ Control g_ingest_check_ctl;

inline std::mutex& ingest_check_mutex(int device) {
    static std::mutex m[64];
    return m[static_cast<unsigned>(device) & 63u];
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

inline std::mutex& ingest_check_mutex() {
    return ingest_check_mutex(current_cuda_device());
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

inline void register_ingest_api(nb::module_& m) {
    m.def(
        "ingest_check",
        [](any_ro_array indptr, any_ro_array indices, any_ro_array data,
           bool use_weights, std::uintptr_t pinned, std::uintptr_t stream,
           long long row_offset, long long n_vertices) {
            if (indptr.ndim() != 1 || indptr.size() < 1)
                throw std::invalid_argument(
                    "indptr must be 1-D with n + 1 entries");
            const i64 n_local = static_cast<i64>(indptr.size()) - 1;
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
                int dev = 0;
                cuda_check(cudaGetDevice(&dev), "leiden: current device");
                const auto s = (cudaStream_t)stream;
                std::lock_guard<std::mutex> lock(ingest_check_mutex(dev));
                void* ctl = nullptr;
                cuda_check(cudaGetSymbolAddress(&ctl, g_ingest_check_ctl),
                           "leiden: ingest_check accumulators");
                r = run_synced(s, [&] {
                    if (f32)
                        return run_ingest_check<float>(
                            ip, ix, static_cast<const float*>(wdata), n_local,
                            nnz, use_weights, static_cast<Control*>(ctl),
                            reinterpret_cast<void*>(pinned), s,
                            static_cast<i64>(row_offset),
                            static_cast<i64>(n_vertices));
                    return run_ingest_check<double>(
                        ip, ix, static_cast<const double*>(wdata), n_local, nnz,
                        use_weights, static_cast<Control*>(ctl),
                        reinterpret_cast<void*>(pinned), s,
                        static_cast<i64>(row_offset),
                        static_cast<i64>(n_vertices));
                });
            }
            return info_dict(r, ix.is64);
        },
        "indptr"_a.noconvert(), nb::kw_only(), "indices"_a.noconvert(),
        "data"_a.noconvert(), "use_weights"_a, "pinned"_a = 0, "stream"_a = 0,
        "row_offset"_a = 0ll, "n_vertices"_a = -1ll);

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

constexpr int kMaxInlineSymParts = 32;
constexpr i64 kCrossSymChunk = 1ll << 21;  // 2M entries (~32 MiB max)

__global__ void __launch_bounds__(kBlock)
    validate_shard_csr_kernel(const i64* __restrict__ ip,
                              const int* __restrict__ ix, i64 n_local,
                              i64 nnz_p, i64 n_total, u32* bad_flag) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 tid = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    u32 bad = 0;
    if (tid == 0) {
        if (ip[0] != 0 || ip[n_local] != nnz_p) bad = 1;
    }
    for (i64 v = tid; v < n_local; v += stride) {
        const i64 a = ip[v];
        const i64 b = ip[v + 1];
        if (a < 0 || b < a || b > nnz_p) {
            bad = 1;
            break;
        }
    }
    if (!bad) {
        for (i64 j = tid; j < nnz_p; j += stride) {
            const int u = __ldcs(&ix[j]);
            if (u < 0 || static_cast<i64>(u) >= n_total) {
                bad = 1;
                break;
            }
        }
    }
    if (warp_or(bad) && lane == 0) atomicOr(bad_flag, 1u);
}

__global__ void __launch_bounds__(kBlock)
    validate_shard_strict_cols_kernel(const i64* __restrict__ ip,
                                      const int* __restrict__ ix, i64 n_local,
                                      i64 nnz_p, u32* bad_flag) {
    __shared__ u32 s_bad;
    __shared__ i64 s_r0;
    __shared__ i64 s_r1;
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1);
    if (tid == 0) s_bad = *bad_flag;
    __syncthreads();
    if (s_bad || n_local <= 0 || nnz_p <= 1) return;
    const i64 ntiles = (nnz_p + kSymTile - 1) / kSymTile;
    u32 bad = 0;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kSymTile;
        const i64 e1 = e0 + kSymTile < nnz_p ? e0 + kSymTile : nnz_p;
        if (tid == 0) s_r0 = csr_find_row(IdxPtr{ip, true}, n_local, e0);
        if (tid == 1) s_r1 = csr_find_row(IdxPtr{ip, true}, n_local, e1 - 1);
        __syncthreads();
        if (!bad) {
            const i64 r0 = s_r0;
            const i64 r1 = s_r1;
            i64 cur_lv = r0;
            for (i64 j = e0 + tid; j < e1; j += kBlock) {
                if (j == 0) continue;
                i64 lv = r0;
                if (r0 != r1) {
                    i64 lo = cur_lv, hi = r1 + 1;
                    while (lo + 1 < hi) {
                        const i64 mid = lo + ((hi - lo) >> 1);
                        if (ip[mid] <= j) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    lv = lo;
                    cur_lv = lv;
                }
                if (j > ip[lv] && __ldcs(&ix[j - 1]) >= __ldcs(&ix[j])) {
                    bad = 1;
                    break;
                }
            }
        }
        __syncthreads();
    }
    if (warp_or(bad) && lane == 0) atomicOr(bad_flag, 1u);
}

inline void validate_partition_csr(const std::vector<const i64*>& ip,
                                   const std::vector<const int*>& ix,
                                   const std::vector<int>& devices,
                                   const std::vector<i64>& bounds,
                                   const std::vector<i64>& nnz,
                                   const char* caller) {
    const std::size_t P = ip.size();
    if (P == 0) return;
    const i64 n_total = bounds[P];
    RestoreDevice restore;
    std::vector<u32*> d_bad(P, nullptr);
    std::vector<cudaStream_t> streams(P, nullptr);
    auto cleanup = [&]() noexcept {
        RestoreDevice r(/*strict=*/false);
        for (std::size_t p = 0; p < P; ++p) {
            if (cudaSetDevice(devices[p]) == cudaSuccess) {
                if (streams[p]) {
                    cudaStreamSynchronize(streams[p]);
                    cudaStreamDestroy(streams[p]);
                }
                if (d_bad[p]) cudaFree(d_bad[p]);
            }
        }
        cudaGetLastError();
    };
    bool ok = true;
    try {
        for (std::size_t p = 0; p < P; ++p) {
            cuda_check(cudaSetDevice(devices[p]), "leiden: validate_csr dev");
            cuda_check(
                cudaStreamCreateWithFlags(&streams[p], cudaStreamNonBlocking),
                "leiden: validate_csr stream");
            cuda_check(cudaMalloc(&d_bad[p], sizeof(u32)),
                       "leiden: validate_csr flag");
            cuda_check(cudaMemsetAsync(d_bad[p], 0, sizeof(u32), streams[p]),
                       "leiden: validate_csr clear");
            const i64 n_local = bounds[p + 1] - bounds[p];
            const i64 items = std::max<i64>(1, std::max(n_local, nnz[p]));
            validate_shard_csr_kernel<<<grid_items(items), kBlock, 0,
                                        streams[p]>>>(
                ip[p], ix[p], n_local, nnz[p], n_total, d_bad[p]);
            CUDA_CHECK_LAST_ERROR(validate_shard_csr_kernel);
            if (nnz[p] > 1) {
                const i64 ntiles = (nnz[p] + kSymTile - 1) / kSymTile;
                const int grid =
                    static_cast<int>(std::min<i64>(ntiles, 65535ll));
                validate_shard_strict_cols_kernel<<<grid, kBlock, 0,
                                                    streams[p]>>>(
                    ip[p], ix[p], n_local, nnz[p], d_bad[p]);
                CUDA_CHECK_LAST_ERROR(validate_shard_strict_cols_kernel);
            }
        }
        for (std::size_t p = 0; p < P; ++p) {
            cuda_check(cudaSetDevice(devices[p]), "leiden: validate_csr dev");
            u32 bad = 0;
            cuda_check(cudaMemcpyAsync(&bad, d_bad[p], sizeof(u32),
                                       cudaMemcpyDeviceToHost, streams[p]),
                       "leiden: validate_csr read");
            cuda_check(cudaStreamSynchronize(streams[p]),
                       "leiden: validate_csr sync");
            if (bad != 0) ok = false;
        }
        cleanup();
    } catch (...) {
        cleanup();
        throw;
    }
    if (!ok) {
        throw std::invalid_argument(
            std::string(caller) +
            ": malformed partition CSR (indptr must start at 0, be "
            "non-decreasing, end at nnz, and indices must be strictly "
            "increasing within each row and in [0, n))");
    }
}

template <typename WI>
struct PartSymView {
    int P = 0;
    const i64* indptrs[kMaxInlineSymParts] = {};
    const int* indices[kMaxInlineSymParts] = {};
    const WI* data[kMaxInlineSymParts] = {};
    i64 bounds[kMaxInlineSymParts + 1] = {};
    i64 nnz[kMaxInlineSymParts] = {};
    bool weighted = true;
};

template <typename WI>
__global__ void __launch_bounds__(kBlock)
    ingest_verify_sym_parts_kernel(PartSymView<WI> view, int p, i64 nnz_p,
                                   bool intra_only, u32* asym_flag) {
    __shared__ i64 s_r0;
    __shared__ i64 s_r1;
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1);
    const i64 v0 = view.bounds[p];
    const i64 v1 = view.bounds[p + 1];
    const i64 n_local = v1 - v0;
    if (n_local <= 0 || nnz_p <= 0) return;
    const i64* ip = view.indptrs[p];
    const int* ix = view.indices[p];
    const WI* wd = view.data[p];
    const i64 ntiles = (nnz_p + kSymTile - 1) / kSymTile;
    u32 asym = 0;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kSymTile;
        const i64 e1 = e0 + kSymTile < nnz_p ? e0 + kSymTile : nnz_p;
        if (tid == 0) s_r0 = csr_find_row(IdxPtr{ip, true}, n_local, e0);
        if (tid == 1) s_r1 = csr_find_row(IdxPtr{ip, true}, n_local, e1 - 1);
        __syncthreads();
        const i64 r0 = s_r0;
        const i64 r1 = s_r1;
        i64 cur_lv = r0;
        for (i64 j = e0 + tid; j < e1; j += kBlock) {
            const i64 u = static_cast<i64>(__ldcs(&ix[j]));
            if (u <= v0 + r0) continue;
            i64 lv = r0;
            if (r0 != r1) {
                i64 lo = cur_lv, hi = r1 + 1;
                while (lo + 1 < hi) {
                    const i64 mid = lo + ((hi - lo) >> 1);
                    if (ip[mid] <= j)
                        lo = mid;
                    else
                        hi = mid;
                }
                cur_lv = lo;
                lv = lo;
            }
            const i64 v = v0 + lv;
            if (u <= v) continue;
            if (intra_only && u >= v1) continue;
            const WI w = __ldcs(&wd[j]);
            if (view.weighted ? !(w > WI(0)) : (w == WI(0))) continue;
            if (u >= view.bounds[view.P]) {
                asym = 1;
                break;
            }
            int q = p;
            while (q + 1 < view.P && u >= view.bounds[q + 1]) ++q;
            const i64 lu = u - view.bounds[q];
            const i64 u_beg = view.indptrs[q][lu];
            const i64 u_end = view.indptrs[q][lu + 1];
            if (u_beg < 0 || u_end < u_beg || u_end > view.nnz[q]) {
                asym = 1;
                break;
            }
            const int* q_ix = view.indices[q];
            i64 lo = u_beg, hi = u_end;
            while (lo < hi) {
                const i64 mid = lo + ((hi - lo) >> 1);
                if (static_cast<i64>(q_ix[mid]) < v)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            if (lo == u_end || static_cast<i64>(q_ix[lo]) != v) {
                asym = 1;
                break;
            }
            const WI rw = view.data[q][lo];
            if (!(view.weighted ? (rw == w) : (rw != WI(0)))) {
                asym = 1;
                break;
            }
        }
        if (__syncthreads_or(asym != 0)) break;
    }
    if (warp_or(asym) && lane == 0) atomicOr(asym_flag, 1u);
}

template <typename WI>
__global__ void __launch_bounds__(kBlock) ingest_extract_cross_sym_kernel(
    const i64* __restrict__ ip, const int* __restrict__ ix,
    const WI* __restrict__ wd, bool weighted, i64 v0, i64 n_local, i64 e0,
    i64 e1, i64 q_lo, i64 q_hi, int* __restrict__ out_u,
    int* __restrict__ out_v, WI* __restrict__ out_w, int* __restrict__ count) {
    __shared__ i64 s_r0;
    __shared__ i64 s_r1;
    const int tid = threadIdx.x;
    const i64 ntiles = (e1 - e0 + kSymTile - 1) / kSymTile;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 te0 = e0 + t * kSymTile;
        const i64 te1 = te0 + kSymTile < e1 ? te0 + kSymTile : e1;
        if (tid == 0) s_r0 = csr_find_row(IdxPtr{ip, true}, n_local, te0);
        if (tid == 1) s_r1 = csr_find_row(IdxPtr{ip, true}, n_local, te1 - 1);
        __syncthreads();
        const i64 r0 = s_r0;
        const i64 r1 = s_r1;
        i64 cur_lv = r0;
        for (i64 j = te0 + tid; j < te1; j += kBlock) {
            const i64 u = static_cast<i64>(__ldcs(&ix[j]));
            if (u < q_lo || u >= q_hi) continue;
            i64 lv = r0;
            if (r0 != r1) {
                i64 lo = cur_lv, hi = r1 + 1;
                while (lo + 1 < hi) {
                    const i64 mid = lo + ((hi - lo) >> 1);
                    if (ip[mid] <= j)
                        lo = mid;
                    else
                        hi = mid;
                }
                cur_lv = lo;
                lv = lo;
            }
            const WI w = __ldcs(&wd[j]);
            if (weighted ? !(w > WI(0)) : (w == WI(0))) continue;
            const int o = atomicAdd(count, 1);
            out_u[o] = static_cast<int>(u);
            out_v[o] = static_cast<int>(v0 + lv);
            out_w[o] = w;
        }
        __syncthreads();
    }
}

template <typename WI>
__global__ void __launch_bounds__(kBlock) ingest_extract_cross_sym_multi_kernel(
    const i64* __restrict__ ip, const int* __restrict__ ix,
    const WI* __restrict__ wd, bool weighted, i64 v0, i64 n_local, i64 e0,
    i64 e1, const i64* __restrict__ target_bounds, int n_targets,
    int* __restrict__ out_u, int* __restrict__ out_v, WI* __restrict__ out_w,
    int* __restrict__ out_t, int* __restrict__ bucket_counts,
    int* __restrict__ total_count) {
    __shared__ i64 s_r0;
    __shared__ i64 s_r1;
    const int tid = threadIdx.x;
    const i64 q_lo = target_bounds[0];
    const i64 q_hi = target_bounds[n_targets];
    const i64 ntiles = (e1 - e0 + kSymTile - 1) / kSymTile;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 te0 = e0 + t * kSymTile;
        const i64 te1 = te0 + kSymTile < e1 ? te0 + kSymTile : e1;
        if (tid == 0) s_r0 = csr_find_row(IdxPtr{ip, true}, n_local, te0);
        if (tid == 1) s_r1 = csr_find_row(IdxPtr{ip, true}, n_local, te1 - 1);
        __syncthreads();
        const i64 r0 = s_r0;
        const i64 r1 = s_r1;
        i64 cur_lv = r0;
        for (i64 j = te0 + tid; j < te1; j += kBlock) {
            const i64 u = static_cast<i64>(__ldcs(&ix[j]));
            if (u < q_lo || u >= q_hi) continue;
            i64 lv = r0;
            if (r0 != r1) {
                i64 lo = cur_lv, hi = r1 + 1;
                while (lo + 1 < hi) {
                    const i64 mid = lo + ((hi - lo) >> 1);
                    if (ip[mid] <= j)
                        lo = mid;
                    else
                        hi = mid;
                }
                cur_lv = lo;
                lv = lo;
            }
            const WI w = __ldcs(&wd[j]);
            if (weighted ? !(w > WI(0)) : (w == WI(0))) continue;
            int lo_t = 0, hi_t = n_targets;
            while (lo_t + 1 < hi_t) {
                const int mid = lo_t + ((hi_t - lo_t) >> 1);
                if (target_bounds[mid] <= u)
                    lo_t = mid;
                else
                    hi_t = mid;
            }
            atomicAdd(&bucket_counts[lo_t], 1);
            const int o = atomicAdd(total_count, 1);
            out_u[o] = static_cast<int>(u);
            out_v[o] = static_cast<int>(v0 + lv);
            out_w[o] = w;
            out_t[o] = lo_t;
        }
        __syncthreads();
    }
}

template <typename WI>
__global__ void __launch_bounds__(kBlock) ingest_bucket_scatter_kernel(
    const int* __restrict__ in_u, const int* __restrict__ in_v,
    const WI* __restrict__ in_w, const int* __restrict__ in_t, int m_total,
    int* __restrict__ bucket_offsets, int* __restrict__ dst_u,
    int* __restrict__ dst_v, WI* __restrict__ dst_w) {
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < m_total; idx += stride) {
        const int t = in_t[idx];
        const int dst = atomicAdd(&bucket_offsets[t], 1);
        dst_u[dst] = in_u[idx];
        dst_v[dst] = in_v[idx];
        dst_w[dst] = in_w[idx];
    }
}

template <typename WI>
__global__ void __launch_bounds__(kBlock) ingest_verify_cross_batch_kernel(
    const i64* __restrict__ q_ip, const int* __restrict__ q_ix,
    const WI* __restrict__ q_wd, bool weighted, i64 q_v0, i64 q_v1, i64 q_nnz,
    const int* __restrict__ in_u, const int* __restrict__ in_v,
    const WI* __restrict__ in_w, int m, u32* asym_flag) {
    const int lane = threadIdx.x & (kWarp - 1);
    const i64 stride = static_cast<i64>(gridDim.x) * blockDim.x;
    u32 asym = 0;
    for (i64 idx = static_cast<i64>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < m; idx += stride) {
        const i64 u = static_cast<i64>(in_u[idx]);
        const i64 v = static_cast<i64>(in_v[idx]);
        const WI w = in_w[idx];
        if (u < q_v0 || u >= q_v1) {
            asym = 1;
            break;
        }
        const i64 lu = u - q_v0;
        const i64 u_beg = q_ip[lu];
        const i64 u_end = q_ip[lu + 1];
        if (u_beg < 0 || u_end < u_beg || u_end > q_nnz) {
            asym = 1;
            break;
        }
        i64 lo = u_beg, hi = u_end;
        while (lo < hi) {
            const i64 mid = lo + ((hi - lo) >> 1);
            if (static_cast<i64>(q_ix[mid]) < v)
                lo = mid + 1;
            else
                hi = mid;
        }
        if (lo == u_end || static_cast<i64>(q_ix[lo]) != v) {
            asym = 1;
            break;
        }
        const WI rw = q_wd[lo];
        if (!(weighted ? (rw == w) : (rw != WI(0)))) {
            asym = 1;
            break;
        }
    }
    if (warp_or(asym) && lane == 0) atomicOr(asym_flag, 1u);
}

template <typename WI>
__global__ void __launch_bounds__(kBlock)
    ingest_count_tri_kernel(const i64* __restrict__ ip,
                            const int* __restrict__ ix,
                            const WI* __restrict__ wd, bool weighted, i64 v0,
                            i64 n_local, i64 nnz_p,
                            unsigned long long* __restrict__ counts) {
    __shared__ i64 s_r0;
    __shared__ i64 s_r1;
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1);
    if (n_local <= 0 || nnz_p <= 0) return;
    const i64 ntiles = (nnz_p + kSymTile - 1) / kSymTile;
    i64 upper = 0;
    i64 lower = 0;
    for (i64 t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const i64 e0 = t * kSymTile;
        const i64 e1 = e0 + kSymTile < nnz_p ? e0 + kSymTile : nnz_p;
        if (tid == 0) s_r0 = csr_find_row(IdxPtr{ip, true}, n_local, e0);
        if (tid == 1) s_r1 = csr_find_row(IdxPtr{ip, true}, n_local, e1 - 1);
        __syncthreads();
        const i64 r0 = s_r0;
        const i64 r1 = s_r1;
        i64 cur_lv = r0;
        for (i64 j = e0 + tid; j < e1; j += kBlock) {
            const i64 u = static_cast<i64>(__ldcs(&ix[j]));
            i64 lv = r0;
            if (r0 != r1) {
                i64 lo = cur_lv, hi = r1 + 1;
                while (lo + 1 < hi) {
                    const i64 mid = lo + ((hi - lo) >> 1);
                    if (ip[mid] <= j)
                        lo = mid;
                    else
                        hi = mid;
                }
                cur_lv = lo;
                lv = lo;
            }
            const i64 v = v0 + lv;
            if (u == v) continue;
            const WI w = __ldcs(&wd[j]);
            if (weighted ? !(w > WI(0)) : (w == WI(0))) continue;
            if (u > v)
                ++upper;
            else
                ++lower;
        }
        __syncthreads();
    }
    upper = warp_sum(upper);
    lower = warp_sum(lower);
    if (lane == 0) {
        if (upper)
            atomicAdd(&counts[0], static_cast<unsigned long long>(upper));
        if (lower)
            atomicAdd(&counts[1], static_cast<unsigned long long>(lower));
    }
}

template <typename WI>
bool run_verify_sym_parts(const std::vector<const i64*>& ip,
                          const std::vector<const int*>& ix,
                          const std::vector<const WI*>& wd,
                          const std::vector<i64>& nnz,
                          const std::vector<int>& devices,
                          const std::vector<i64>& bounds, bool use_weights,
                          bool peer, bool check_tri_balance = false) {
    const int P = static_cast<int>(ip.size());
    if (P <= 0) return true;
    RestoreDevice restore;
    bool all_same_dev = true;
    for (int p = 1; p < P; ++p)
        if (devices[p] != devices[0]) all_same_dev = false;
    // Only access other partitions directly inside the kernel when they live on
    // the same GPU; cross-GPU random binary searches over PCIe P2P are ~20x
    // slower than bulk contiguous DMA + local VRAM binary search.
    const bool direct_local = all_same_dev && P <= kMaxInlineSymParts;

    // Step 1: verify intra-partition (or all upper-triangle if direct_local).
    std::vector<u32*> d_flags(P, nullptr);
    std::vector<unsigned long long*> d_tri(P, nullptr);
    std::vector<cudaStream_t> streams(P, nullptr);
    std::vector<int*> q_u(P, nullptr);
    std::vector<int*> q_v(P, nullptr);
    std::vector<WI*> q_w(P, nullptr);
    std::vector<i64> q_cap(P, 0);
    void* h_pinned = nullptr;
    std::size_t h_pinned_cap = 0;
    std::vector<char> h_fallback;
    auto cleanup = [&]() noexcept {
        RestoreDevice r(/*strict=*/false);
        for (int p = 0; p < P; ++p) {
            if (cudaSetDevice(devices[p]) == cudaSuccess) {
                if (streams[p]) {
                    cudaStreamSynchronize(streams[p]);
                    cudaStreamDestroy(streams[p]);
                }
                if (d_flags[p]) cudaFree(d_flags[p]);
                if (d_tri[p]) cudaFree(d_tri[p]);
                if (q_u[p]) cudaFree(q_u[p]);
                if (q_v[p]) cudaFree(q_v[p]);
                if (q_w[p]) cudaFree(q_w[p]);
            }
        }
        if (h_pinned) cudaFreeHost(h_pinned);
        cudaGetLastError();
    };
    auto ensure_host_stage = [&](std::size_t bytes) -> char* {
        if (bytes == 0) return nullptr;
        if (h_pinned_cap >= bytes) return static_cast<char*>(h_pinned);
        if (h_pinned) {
            cudaFreeHost(h_pinned);
            h_pinned = nullptr;
            h_pinned_cap = 0;
        }
        if (cudaMallocHost(&h_pinned, bytes) == cudaSuccess) {
            h_pinned_cap = bytes;
            return static_cast<char*>(h_pinned);
        }
        cudaGetLastError();
        if (h_fallback.size() < bytes) h_fallback.resize(bytes);
        return h_fallback.data();
    };
    auto ensure_q_bufs = [&](int q, i64 need) {
        if (q_cap[q] >= need) return;
        cuda_check(cudaSetDevice(devices[q]), "leiden: verify_sym dev");
        if (q_u[q]) {
            cudaFree(q_u[q]);
            q_u[q] = nullptr;
        }
        if (q_v[q]) {
            cudaFree(q_v[q]);
            q_v[q] = nullptr;
        }
        if (q_w[q]) {
            cudaFree(q_w[q]);
            q_w[q] = nullptr;
        }
        q_cap[q] = 0;
        const std::size_t cap = static_cast<std::size_t>(need);
        cuda_check(cudaMalloc(&q_u[q], cap * sizeof(int)),
                   "leiden: cross sym qu");
        cuda_check(cudaMalloc(&q_v[q], cap * sizeof(int)),
                   "leiden: cross sym qv");
        cuda_check(cudaMalloc(&q_w[q], cap * sizeof(WI)),
                   "leiden: cross sym qw");
        q_cap[q] = need;
    };
    try {
        for (int p = 0; p < P; ++p) {
            cuda_check(cudaSetDevice(devices[p]), "leiden: verify_sym dev");
            cuda_check(
                cudaStreamCreateWithFlags(&streams[p], cudaStreamNonBlocking),
                "leiden: verify_sym stream");
            cuda_check(cudaMalloc(&d_flags[p], sizeof(u32)),
                       "leiden: verify_sym flag");
            cuda_check(cudaMemsetAsync(d_flags[p], 0, sizeof(u32), streams[p]),
                       "leiden: verify_sym clear");
            if (check_tri_balance) {
                cuda_check(
                    cudaMalloc(&d_tri[p], 2 * sizeof(unsigned long long)),
                    "leiden: verify_sym tri");
                cuda_check(
                    cudaMemsetAsync(d_tri[p], 0, 2 * sizeof(unsigned long long),
                                    streams[p]),
                    "leiden: verify_sym tri clear");
                if (nnz[p] > 0) {
                    const i64 n_local = bounds[p + 1] - bounds[p];
                    const i64 ntiles = (nnz[p] + kSymTile - 1) / kSymTile;
                    ingest_count_tri_kernel<WI>
                        <<<grid_occ(ingest_count_tri_kernel<WI>, ntiles, 1),
                           kBlock, 0, streams[p]>>>(ip[p], ix[p], wd[p],
                                                    use_weights, bounds[p],
                                                    n_local, nnz[p], d_tri[p]);
                    CUDA_CHECK_LAST_ERROR(ingest_count_tri_kernel);
                }
            }
        }
        if (direct_local) {
            PartSymView<WI> view;
            view.P = P;
            view.weighted = use_weights;
            for (int p = 0; p < P; ++p) {
                view.indptrs[p] = ip[p];
                view.indices[p] = ix[p];
                view.data[p] = wd[p];
                view.bounds[p] = bounds[p];
                view.nnz[p] = nnz[p];
            }
            view.bounds[P] = bounds[P];
            for (int p = 0; p < P; ++p) {
                if (nnz[p] <= 0) continue;
                cuda_check(cudaSetDevice(devices[p]), "leiden: verify_sym dev");
                const i64 ntiles = (nnz[p] + kSymTile - 1) / kSymTile;
                ingest_verify_sym_parts_kernel<WI>
                    <<<grid_occ(ingest_verify_sym_parts_kernel<WI>, ntiles, 1),
                       kBlock, 0, streams[p]>>>(view, p, nnz[p],
                                                /*intra_only=*/false,
                                                d_flags[p]);
                CUDA_CHECK_LAST_ERROR(ingest_verify_sym_parts_kernel);
            }
        } else {
            // Check intra-partition upper-triangle entries locally on each GPU.
            for (int p = 0; p < P; ++p) {
                if (nnz[p] <= 0) continue;
                cuda_check(cudaSetDevice(devices[p]), "leiden: verify_sym dev");
                PartSymView<WI> view;
                view.P = 1;
                view.weighted = use_weights;
                view.indptrs[0] = ip[p];
                view.indices[0] = ix[p];
                view.data[0] = wd[p];
                view.bounds[0] = bounds[p];
                view.bounds[1] = bounds[p + 1];
                view.nnz[0] = nnz[p];
                const i64 ntiles = (nnz[p] + kSymTile - 1) / kSymTile;
                ingest_verify_sym_parts_kernel<WI>
                    <<<grid_occ(ingest_verify_sym_parts_kernel<WI>, ntiles, 1),
                       kBlock, 0, streams[p]>>>(view, 0, nnz[p],
                                                /*intra_only=*/true,
                                                d_flags[p]);
                CUDA_CHECK_LAST_ERROR(ingest_verify_sym_parts_kernel);
            }
        }
        bool symmetric = true;
        unsigned long long total_upper = 0;
        unsigned long long total_lower = 0;
        for (int p = 0; p < P; ++p) {
            cuda_check(cudaSetDevice(devices[p]), "leiden: verify_sym dev");
            u32 f = 0;
            unsigned long long tri[2] = {0, 0};
            cuda_check(cudaMemcpyAsync(&f, d_flags[p], sizeof(u32),
                                       cudaMemcpyDeviceToHost, streams[p]),
                       "leiden: verify_sym read");
            if (check_tri_balance) {
                cuda_check(cudaMemcpyAsync(tri, d_tri[p],
                                           2 * sizeof(unsigned long long),
                                           cudaMemcpyDeviceToHost, streams[p]),
                           "leiden: verify_sym tri read");
            }
            cuda_check(cudaStreamSynchronize(streams[p]),
                       "leiden: verify_sym sync");
            if (f != 0) symmetric = false;
            if (check_tri_balance) {
                total_upper += tri[0];
                total_lower += tri[1];
            }
        }
        if (check_tri_balance && total_upper != total_lower) symmetric = false;
        if (direct_local || !symmetric) {
            cleanup();
            return symmetric;
        }

        // Step 2 (!direct_local): scan each source shard p ONCE per bounded
        // kCrossSymChunk chunk, bucketing upper-triangle entries by target
        // shard q > p, then bulk-transfer each non-empty slice to devices[q]
        // (via P2P when peer, D2D when same device, or host-staged D2H+H2D when
        // !peer on distinct GPUs) for local VRAM binary search.
        for (int p = 0; p < P - 1 && symmetric; ++p) {
            if (nnz[p] <= 0) continue;
            const i64 n_local = bounds[p + 1] - bounds[p];
            if (n_local <= 0) continue;
            const int n_targets = P - 1 - p;
            const i64 chunk = std::min<i64>(nnz[p], kCrossSymChunk);
            int *pu = nullptr, *pv = nullptr, *pcnt = nullptr;
            WI* pw = nullptr;
            // Extra staging on devices[p] only when n_targets > 1.
            int *tmp_u = nullptr, *tmp_v = nullptr, *tmp_t = nullptr;
            int* d_total = nullptr;
            int* d_offsets = nullptr;
            WI* tmp_w = nullptr;
            i64* d_tbounds = nullptr;
            cuda_check(cudaSetDevice(devices[p]), "leiden: verify_sym dev");
            auto free_p = [&]() noexcept {
                RestoreDevice r(/*strict=*/false);
                if (cudaSetDevice(devices[p]) == cudaSuccess) {
                    if (pu) cudaFree(pu);
                    if (pv) cudaFree(pv);
                    if (pw) cudaFree(pw);
                    if (pcnt) cudaFree(pcnt);
                    if (tmp_u) cudaFree(tmp_u);
                    if (tmp_v) cudaFree(tmp_v);
                    if (tmp_w) cudaFree(tmp_w);
                    if (tmp_t) cudaFree(tmp_t);
                    if (d_total) cudaFree(d_total);
                    if (d_offsets) cudaFree(d_offsets);
                    if (d_tbounds) cudaFree(d_tbounds);
                }
            };
            try {
                const std::size_t cc = static_cast<std::size_t>(chunk);
                cuda_check(cudaMalloc(&pu, cc * sizeof(int)),
                           "leiden: cross sym pu");
                cuda_check(cudaMalloc(&pv, cc * sizeof(int)),
                           "leiden: cross sym pv");
                cuda_check(cudaMalloc(&pw, cc * sizeof(WI)),
                           "leiden: cross sym pw");
                cuda_check(
                    cudaMalloc(&pcnt, static_cast<std::size_t>(n_targets) *
                                          sizeof(int)),
                    "leiden: cross sym pcnt");
                if (n_targets > 1) {
                    cuda_check(cudaMalloc(&tmp_u, cc * sizeof(int)),
                               "leiden: cross sym tmp_u");
                    cuda_check(cudaMalloc(&tmp_v, cc * sizeof(int)),
                               "leiden: cross sym tmp_v");
                    cuda_check(cudaMalloc(&tmp_w, cc * sizeof(WI)),
                               "leiden: cross sym tmp_w");
                    cuda_check(cudaMalloc(&tmp_t, cc * sizeof(int)),
                               "leiden: cross sym tmp_t");
                    cuda_check(cudaMalloc(&d_total, sizeof(int)),
                               "leiden: cross sym total");
                    cuda_check(cudaMalloc(&d_offsets,
                                          static_cast<std::size_t>(n_targets) *
                                              sizeof(int)),
                               "leiden: cross sym offsets");
                    cuda_check(cudaMalloc(&d_tbounds, static_cast<std::size_t>(
                                                          n_targets + 1) *
                                                          sizeof(i64)),
                               "leiden: cross sym tbounds");
                    cuda_check(cudaMemcpyAsync(
                                   d_tbounds, &bounds[p + 1],
                                   static_cast<std::size_t>(n_targets + 1) *
                                       sizeof(i64),
                                   cudaMemcpyHostToDevice, streams[p]),
                               "leiden: cross sym tbounds h2d");
                }
                std::vector<int> h_counts(static_cast<std::size_t>(n_targets),
                                          0);
                std::vector<int> h_offsets(static_cast<std::size_t>(n_targets),
                                           0);
                for (i64 e0 = 0; e0 < nnz[p] && symmetric; e0 += chunk) {
                    const i64 e1 = std::min(nnz[p], e0 + chunk);
                    cuda_check(cudaSetDevice(devices[p]),
                               "leiden: verify_sym dev");
                    cuda_check(
                        cudaMemsetAsync(
                            pcnt, 0,
                            static_cast<std::size_t>(n_targets) * sizeof(int),
                            streams[p]),
                        "leiden: cross sym zero");
                    const i64 ntiles = (e1 - e0 + kSymTile - 1) / kSymTile;
                    if (n_targets == 1) {
                        ingest_extract_cross_sym_kernel<WI>
                            <<<grid_occ(ingest_extract_cross_sym_kernel<WI>,
                                        ntiles, 1),
                               kBlock, 0, streams[p]>>>(
                                ip[p], ix[p], wd[p], use_weights, bounds[p],
                                n_local, e0, e1, bounds[p + 1], bounds[p + 2],
                                pu, pv, pw, pcnt);
                        CUDA_CHECK_LAST_ERROR(ingest_extract_cross_sym_kernel);
                        cuda_check(
                            cudaMemcpyAsync(h_counts.data(), pcnt, sizeof(int),
                                            cudaMemcpyDeviceToHost, streams[p]),
                            "leiden: cross sym cnt");
                        cuda_check(cudaStreamSynchronize(streams[p]),
                                   "leiden: cross sym sync");
                        h_offsets[0] = 0;
                    } else {
                        cuda_check(cudaMemsetAsync(d_total, 0, sizeof(int),
                                                   streams[p]),
                                   "leiden: cross sym zero total");
                        ingest_extract_cross_sym_multi_kernel<WI>
                            <<<grid_occ(
                                   ingest_extract_cross_sym_multi_kernel<WI>,
                                   ntiles, 1),
                               kBlock, 0, streams[p]>>>(
                                ip[p], ix[p], wd[p], use_weights, bounds[p],
                                n_local, e0, e1, d_tbounds, n_targets, tmp_u,
                                tmp_v, tmp_w, tmp_t, pcnt, d_total);
                        CUDA_CHECK_LAST_ERROR(
                            ingest_extract_cross_sym_multi_kernel);
                        int m_total = 0;
                        cuda_check(cudaMemcpyAsync(
                                       h_counts.data(), pcnt,
                                       static_cast<std::size_t>(n_targets) *
                                           sizeof(int),
                                       cudaMemcpyDeviceToHost, streams[p]),
                                   "leiden: cross sym cnts");
                        cuda_check(
                            cudaMemcpyAsync(&m_total, d_total, sizeof(int),
                                            cudaMemcpyDeviceToHost, streams[p]),
                            "leiden: cross sym total");
                        cuda_check(cudaStreamSynchronize(streams[p]),
                                   "leiden: cross sym sync");
                        if (m_total <= 0) continue;
                        int acc = 0;
                        for (int t = 0; t < n_targets; ++t) {
                            h_offsets[static_cast<std::size_t>(t)] = acc;
                            acc += h_counts[static_cast<std::size_t>(t)];
                        }
                        cuda_check(cudaMemcpyAsync(
                                       d_offsets, h_offsets.data(),
                                       static_cast<std::size_t>(n_targets) *
                                           sizeof(int),
                                       cudaMemcpyHostToDevice, streams[p]),
                                   "leiden: cross sym off h2d");
                        ingest_bucket_scatter_kernel<WI>
                            <<<grid_items(m_total), kBlock, 0, streams[p]>>>(
                                tmp_u, tmp_v, tmp_w, tmp_t, m_total, d_offsets,
                                pu, pv, pw);
                        CUDA_CHECK_LAST_ERROR(ingest_bucket_scatter_kernel);
                    }
                    for (int t = 0; t < n_targets && symmetric; ++t) {
                        const int m = h_counts[static_cast<std::size_t>(t)];
                        if (m <= 0) continue;
                        const int q = p + 1 + t;
                        const int off = h_offsets[static_cast<std::size_t>(t)];
                        if (bounds[q + 1] <= bounds[q]) {
                            symmetric = false;
                            break;
                        }
                        ensure_q_bufs(q, m);
                        const std::size_t mc = static_cast<std::size_t>(m);
                        const std::size_t bytes_idx = mc * sizeof(int);
                        const std::size_t bytes_w = mc * sizeof(WI);
                        if (devices[p] == devices[q]) {
                            cuda_check(cudaSetDevice(devices[p]),
                                       "leiden: verify_sym dev");
                            cuda_check(
                                cudaMemcpyAsync(q_u[q], pu + off, bytes_idx,
                                                cudaMemcpyDeviceToDevice,
                                                streams[p]),
                                "leiden: cross sym copy u");
                            cuda_check(
                                cudaMemcpyAsync(q_v[q], pv + off, bytes_idx,
                                                cudaMemcpyDeviceToDevice,
                                                streams[p]),
                                "leiden: cross sym copy v");
                            cuda_check(
                                cudaMemcpyAsync(q_w[q], pw + off, bytes_w,
                                                cudaMemcpyDeviceToDevice,
                                                streams[p]),
                                "leiden: cross sym copy w");
                            cuda_check(cudaStreamSynchronize(streams[p]),
                                       "leiden: cross sym copy sync");
                        } else if (peer) {
                            cuda_check(cudaSetDevice(devices[p]),
                                       "leiden: verify_sym dev");
                            cuda_check(cudaMemcpyPeerAsync(
                                           q_u[q], devices[q], pu + off,
                                           devices[p], bytes_idx, streams[p]),
                                       "leiden: cross sym peer u");
                            cuda_check(cudaMemcpyPeerAsync(
                                           q_v[q], devices[q], pv + off,
                                           devices[p], bytes_idx, streams[p]),
                                       "leiden: cross sym peer v");
                            cuda_check(cudaMemcpyPeerAsync(q_w[q], devices[q],
                                                           pw + off, devices[p],
                                                           bytes_w, streams[p]),
                                       "leiden: cross sym peer w");
                            cuda_check(cudaStreamSynchronize(streams[p]),
                                       "leiden: cross sym peer sync");
                        } else {
                            // Non-peer distinct GPUs: stage D2H on devices[p]
                            // and H2D onto devices[q] via host memory.
                            const std::size_t w_off = align_up(2 * bytes_idx);
                            char* stage = ensure_host_stage(w_off + bytes_w);
                            char* hu = stage;
                            char* hv = stage + bytes_idx;
                            char* hw = stage + w_off;
                            cuda_check(cudaSetDevice(devices[p]),
                                       "leiden: verify_sym dev");
                            cuda_check(cudaMemcpyAsync(hu, pu + off, bytes_idx,
                                                       cudaMemcpyDeviceToHost,
                                                       streams[p]),
                                       "leiden: cross sym d2h u");
                            cuda_check(cudaMemcpyAsync(hv, pv + off, bytes_idx,
                                                       cudaMemcpyDeviceToHost,
                                                       streams[p]),
                                       "leiden: cross sym d2h v");
                            cuda_check(cudaMemcpyAsync(hw, pw + off, bytes_w,
                                                       cudaMemcpyDeviceToHost,
                                                       streams[p]),
                                       "leiden: cross sym d2h w");
                            cuda_check(cudaStreamSynchronize(streams[p]),
                                       "leiden: cross sym d2h sync");
                            cuda_check(cudaSetDevice(devices[q]),
                                       "leiden: verify_sym dev");
                            cuda_check(cudaMemcpyAsync(q_u[q], hu, bytes_idx,
                                                       cudaMemcpyHostToDevice,
                                                       streams[q]),
                                       "leiden: cross sym h2d u");
                            cuda_check(cudaMemcpyAsync(q_v[q], hv, bytes_idx,
                                                       cudaMemcpyHostToDevice,
                                                       streams[q]),
                                       "leiden: cross sym h2d v");
                            cuda_check(cudaMemcpyAsync(q_w[q], hw, bytes_w,
                                                       cudaMemcpyHostToDevice,
                                                       streams[q]),
                                       "leiden: cross sym h2d w");
                        }
                        cuda_check(cudaSetDevice(devices[q]),
                                   "leiden: verify_sym dev");
                        ingest_verify_cross_batch_kernel<WI>
                            <<<grid_items(m), kBlock, 0, streams[q]>>>(
                                ip[q], ix[q], wd[q], use_weights, bounds[q],
                                bounds[q + 1], nnz[q], q_u[q], q_v[q], q_w[q],
                                m, d_flags[q]);
                        CUDA_CHECK_LAST_ERROR(ingest_verify_cross_batch_kernel);
                        u32 f = 0;
                        cuda_check(
                            cudaMemcpyAsync(&f, d_flags[q], sizeof(u32),
                                            cudaMemcpyDeviceToHost, streams[q]),
                            "leiden: cross sym read");
                        cuda_check(cudaStreamSynchronize(streams[q]),
                                   "leiden: cross sym q sync");
                        if (f != 0) symmetric = false;
                    }
                }
            } catch (...) {
                free_p();
                throw;
            }
            free_p();
        }
        cleanup();
        return symmetric;
    } catch (...) {
        cleanup();
        throw;
    }
}

inline void register_ingest(nb::module_& m) {
    register_ingest_api(m);
    REGISTER_GPU_BINDINGS(register_narrow_indices, m);
    m.def(
        "merge_ingest_checks",
        [](const std::vector<nb::dict>& parts) {
            if (parts.empty())
                throw std::invalid_argument(
                    "leiden: merge_ingest_checks needs at least one part");
            IngestInfo r;
            r.has_heavy = false;
            bool idx64 = false;
            for (const nb::dict& d : parts) {
                r.flags |= nb::cast<u32>(d["flags"]) & ~kFlagAsymmetric;
                r.n_counted += nb::cast<i64>(d["nnz_counted"]);
                if (d.contains("n_upper"))
                    r.n_upper += nb::cast<i64>(d["n_upper"]);
                const double w = nb::cast<double>(d["wmax"]);
                if (w > r.wmax) {
                    r.wmax = w;
                    if (d.contains("wmax_bits"))
                        r.wmax_bits = nb::cast<u64>(d["wmax_bits"]);
                }
                r.h_fwd += nb::cast<u64>(d["h_fwd"]);
                r.h_rev += nb::cast<u64>(d["h_rev"]);
                if (d.contains("has_heavy"))
                    r.has_heavy = r.has_heavy || nb::cast<bool>(d["has_heavy"]);
                idx64 = idx64 || nb::cast<bool>(d["idx64"]);
            }
            if (r.n_counted >= kMaxCountedEntries)
                throw std::invalid_argument(
                    "leiden: graphs with >= 2^40 counted entries are not "
                    "supported");
            if (r.h_fwd != r.h_rev || 2 * r.n_upper != r.n_counted)
                r.flags |= kFlagAsymmetric;
            return info_dict(r, idx64);
        },
        "parts"_a);
    m.def(
        "verify_sym_parts",
        [](std::vector<nb::ndarray<const i64, nb::c_contig>> indptrs,
           std::vector<nb::ndarray<const int, nb::c_contig>> indices,
           std::vector<any_ro_array> data, std::vector<int> devices,
           std::vector<long long> bounds, bool use_weights, bool peer,
           bool validated) {
            const std::size_t P = indptrs.size();
            if (P == 0 || indices.size() != P || data.size() != P ||
                devices.size() != P || bounds.size() != P + 1)
                throw std::invalid_argument(
                    "leiden: verify_sym_parts mismatched partition lists");
            int dev_count = 0;
            cuda_check(cudaGetDeviceCount(&dev_count),
                       "leiden: verify_sym_parts cudaGetDeviceCount");
            std::vector<i64> b(bounds.begin(), bounds.end());
            if (b[0] != 0 || b[P] < 0 || b[P] >= kMaxVertices)
                throw std::invalid_argument(
                    "leiden: verify_sym_parts bounds must run from 0 to n < "
                    "2^30");
            const bool f32 = check_data_is_f32(data[0]);
            std::vector<const i64*> ip(P);
            std::vector<const int*> ix(P);
            std::vector<i64> nnz(P);
            for (std::size_t p = 0; p < P; ++p) {
                if (devices[p] < 0 || devices[p] >= dev_count)
                    throw std::invalid_argument(
                        "leiden: verify_sym_parts invalid device id");
                if (b[p + 1] < b[p])
                    throw std::invalid_argument(
                        "leiden: verify_sym_parts bounds must be "
                        "non-decreasing");
                check_gpu_array_device(indptrs[p], devices[p], "indptrs");
                check_gpu_array_device(indices[p], devices[p], "indices");
                check_gpu_array_device(data[p], devices[p], "data");
                if (indptrs[p].size() > 0)
                    check_ptr_alignment(indptrs[p].data(), alignof(i64),
                                        "indptrs");
                if (indices[p].size() > 0)
                    check_ptr_alignment(indices[p].data(), alignof(int),
                                        "indices");
                if (check_data_is_f32(data[p]) != f32)
                    throw std::invalid_argument(
                        "leiden: verify_sym_parts mixed data dtypes");
                const i64 n_local = b[p + 1] - b[p];
                if (indptrs[p].ndim() != 1 ||
                    static_cast<i64>(indptrs[p].size()) != n_local + 1)
                    throw std::invalid_argument(
                        "leiden: verify_sym_parts indptrs[p] must have length "
                        "bounds[p + 1] - bounds[p] + 1");
                if (indices[p].ndim() != 1 || data[p].ndim() != 1 ||
                    indices[p].size() != data[p].size())
                    throw std::invalid_argument(
                        "leiden: verify_sym_parts indices[p] and data[p] must "
                        "be 1-D with equal length");
                ip[p] = indptrs[p].data();
                ix[p] = indices[p].data();
                nnz[p] = static_cast<i64>(indices[p].size());
            }
            if (!validated) {
                nb::gil_scoped_release rel;
                validate_partition_csr(ip, ix, devices, b, nnz,
                                       "leiden: verify_sym_parts");
            }
            if (f32) {
                std::vector<const float*> wd(P);
                for (std::size_t p = 0; p < P; ++p)
                    wd[p] = static_cast<const float*>(data[p].data());
                nb::gil_scoped_release rel;
                return run_verify_sym_parts<float>(
                    ip, ix, wd, nnz, devices, b, use_weights, peer,
                    /*check_tri_balance=*/!validated);
            }
            std::vector<const double*> wd(P);
            for (std::size_t p = 0; p < P; ++p)
                wd[p] = static_cast<const double*>(data[p].data());
            nb::gil_scoped_release rel;
            return run_verify_sym_parts<double>(
                ip, ix, wd, nnz, devices, b, use_weights, peer,
                /*check_tri_balance=*/!validated);
        },
        "indptrs"_a.noconvert(), nb::kw_only(), "indices"_a.noconvert(),
        "data"_a.noconvert(), "devices"_a, "bounds"_a, "use_weights"_a,
        "peer"_a, "validated"_a = false);
}

}  // namespace leiden

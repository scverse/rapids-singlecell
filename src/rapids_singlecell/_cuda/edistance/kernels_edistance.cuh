#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <limits.h>
#include <stdint.h>

#include <cuda/atomic>
#include <type_traits>

// Warp size (threads per warp on NVIDIA GPUs)
static constexpr int WARP_SIZE = 32;

// ---------------------------------------------------------------------------
// Energy-distance pair sums: one kernel for every precision and both layouts.
// A pair-major 1-D grid (a block belongs to one pair): A = the larger group,
// split across the pair's blocks and held in shared memory once per A tile
// when that costs no blocks per SM; B tiles stream through shared memory one
// window at a time. Within-group pairs skip the lower triangle. Sums are Kahan
// per thread with one float64 atomic per block. Distances come from the Gram
// form |a|^2 + |b|^2 - 2 a.b; the arithmetic on a window is a policy (math):
//   EdFma<double>  DFMA                 precision float64
//   EdFma<float>   FFMA                 precision float32
//   EdMma16        fp16 tensor cores    precision float16
// Rows are centered and scaled by a power of 2 as they are loaded:
// x -> M::cvt(x, sc, nm[col]) with nm = -mu * sc. Their norms come from the
// same loader and policy on the same rows (the diagonal of A A^T), so
// duplicate cells are exactly 0 apart and dense input matches CSR bit for bit.
// The cells come in splits, each with a center of its own (a row of nm and
// one sc): split s owns the cells at positions slots[s] up to slots[s + 1]
// of cell_indices, the last split the rest; a pair lies within one split.
// ---------------------------------------------------------------------------
#ifdef __CUDA_ARCH__
#define ED_ARCH __CUDA_ARCH__
#else
#define ED_ARCH 0  // host pass
#endif
// threads; B rows per tile; bytes per row and feature window; smem row pitch:
// 8 rows 144 B apart hit distinct 16-byte bank groups (ldmatrix, LDS.128)
static constexpr int ED_THREADS = 256, ED_TB = 128, ED_WB = 128,
                     ED_PITCH = ED_WB + 16;

// The last i in [lo, hi] with offsets[i] <= x, of ascending offsets
__device__ inline int edistance_last(const int* __restrict__ offsets, int lo,
                                     int hi, int x) {
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (offsets[mid] <= x) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

// Larger group becomes A (split across the pair's blocks); smaller becomes B
// (tiled into shared memory and kept hot in L2 across A tiles).
struct EDistancePairTiles {
    int start_a, end_a, start_b, end_b;
};

__device__ inline EDistancePairTiles edistance_pair_tiles(
    int pair_a, int pair_b, const int* __restrict__ cat_offsets) {
    const int start_pa = cat_offsets[pair_a];
    const int end_pa = cat_offsets[pair_a + 1];
    const int start_pb = cat_offsets[pair_b];
    const int end_pb = cat_offsets[pair_b + 1];
    const bool swap = (end_pa - start_pa) < (end_pb - start_pb);
    EDistancePairTiles t;
    t.start_a = swap ? start_pb : start_pa;
    t.end_a = swap ? end_pb : end_pa;
    t.start_b = swap ? start_pa : start_pb;
    t.end_b = swap ? end_pa : end_pb;
    return t;
}

// Warp-shuffle + block reduction of local_sum, then atomicAdd into
// pairwise_sums[pair_id]. Runs once per block (not hot).
template <typename T>
__device__ inline void edistance_block_reduce_add(T local_sum,
                                                  T* __restrict__ pairwise_sums,
                                                  int pair_id, int thread_id,
                                                  int block_size) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);

    static __shared__ T warp_sums[WARP_SIZE];
    if ((thread_id & (WARP_SIZE - 1)) == 0)
        warp_sums[thread_id / WARP_SIZE] = local_sum;
    __syncthreads();

    if (thread_id < WARP_SIZE) {
        T val = (thread_id < (block_size / WARP_SIZE)) ? warp_sums[thread_id]
                                                       : T(0.0);
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
            val += __shfl_down_sync(0xffffffff, val, offset);

        if (thread_id == 0) {
            atomicAdd(&pairwise_sums[pair_id], val);
        }
    }
}

template <typename T>
struct EDistanceKahan {
    T s = T(0), c = T(0);
    __device__ void add(T x) {
        const T y = x - c, t = s + y;
        c = (t - s) - y;
        s = t;
    }
};

// ---------------------------------------------------------------------------
// Math policies. window() accumulates kn columns of one window: A rows at a
// (pitch pa), B rows at b (pitch ED_PITCH); each() visits the accumulators as
// (A row, B row, slot, value), slot a compile-time index.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float edistance_sqrt_approx(float x) {
    float y;
    asm("sqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// FFMA / DFMA register tile, 8 x 8 floats or 4 x 8 doubles per thread: thread
// (tm, tn) of a 16 x 16 grid owns A rows tm + 16 i and B rows tn + 16 j and
// reads k 16 bytes at a time. float64 is bound by the FP64 rate: of a tile with
// ma x mb real rows a thread skips the products of its padding rows, whose
// sums the kernels drop.
template <typename T>
struct EdFma {
    using E = T;
    using Acc = T;
    using V = std::conditional_t<sizeof(T) == 4, float4, double2>;
    static constexpr int RI = sizeof(T) == 4 ? 8 : 4, TA = 16 * RI;
    static constexpr bool ok = true;
    static constexpr int min_blocks = 1;
    struct Frag {
        T c[RI][8];
    };
    template <typename In, typename W = std::common_type_t<In, T>>
    __device__ static E cvt(In x, W sc, W nm) {
        return E(fma(W(x), sc, nm));
    }
    __device__ static T dist(T v, T nr, T nc) {
        static_assert(sizeof(T) == 8);
        const T d2 = fma(T(-2), v, nr + nc);
        const T c = d2 < T(0) ? T(0) : d2;  // keeps NaN
        return sqrt(c);
    }
    __device__ static void dot(T& c, const float4& a, const float4& b) {
        c = fma(a.x, b.x, c), c = fma(a.y, b.y, c), c = fma(a.z, b.z, c),
        c = fma(a.w, b.w, c);
    }
    __device__ static void dot(T& c, const double2& a, const double2& b) {
        c = fma(a.x, b.x, c), c = fma(a.y, b.y, c);
    }
    __device__ static void zero(Frag& f) {
#pragma unroll
        for (int i = 0; i < RI; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) f.c[i][j] = T(0);
    }
    __device__ static int tm() {
        return 4 * (threadIdx.x >> 5 & 3) + (threadIdx.x >> 3 & 3);
    }
    __device__ static int tn() {
        return 8 * (threadIdx.x >> 7) + (threadIdx.x & 7);
    }
    __device__ static void window(Frag& f, const unsigned char* a, int pa,
                                  const unsigned char* b, int kn, int ma,
                                  int mb) {
        const int r0 = tm(), c0 = tn();
        if (r0 >= ma || c0 >= mb) return;
        a += r0 * pa, b += c0 * ED_PITCH;
#pragma unroll 2
        for (int kb = 0; kb < kn * (int)sizeof(T); kb += 16) {
            V av[RI];
#pragma unroll
            for (int i = 0; i < RI; ++i)
                av[i] = *reinterpret_cast<const V*>(a + 16 * i * pa + kb);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (sizeof(T) == 8 && c0 + 16 * j >= mb) break;
                const V bv =
                    *reinterpret_cast<const V*>(b + 16 * j * ED_PITCH + kb);
#pragma unroll
                for (int i = 0; i < RI; ++i) {
                    if (sizeof(T) == 8 && r0 + 16 * i >= ma) break;
                    dot(f.c[i][j], av[i], bv);
                }
            }
        }
    }
    template <class F>
    __device__ static void each(const Frag& f, F&& fn) {
        const int r0 = tm(), c0 = tn();
#pragma unroll
        for (int i = 0; i < RI; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                fn(r0 + 16 * i, c0 + 16 * j, 8 * i + j, f.c[i][j]);
    }
    template <class F>
    __device__ static void each_norm(const Frag& f, const T* s_norm, F&& fn) {
        const int r0 = tm(), c0 = tn();
        T nc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) nc[j] = s_norm[TA + c0 + 16 * j];
#pragma unroll
        for (int i = 0; i < RI; ++i) {
            const T nr = s_norm[r0 + 16 * i];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                fn(r0 + 16 * i, c0 + 16 * j, 8 * i + j, f.c[i][j], nr, nc[j]);
        }
    }
};

__device__ __forceinline__ void edistance_ldsm4(uint32_t (&r)[4],
                                                const unsigned char* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
// f16 in, f32 accumulate: m16n8k16 on sm_80+, two m16n8k8 (k halves) on sm_75
__device__ __forceinline__ void edistance_mma(float (&c)[4],
                                              const uint32_t (&a)[4],
                                              const uint32_t (&b)[2]) {
#if ED_ARCH >= 800 || ED_ARCH == 0
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
        "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#elif ED_ARCH >= 750
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
        "{%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
        "{%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#endif
}

// Tensor-core Gram on fp16 rows, 8 warps as 2 x 4 of 64 x 32: accumulator
// (i, j, q) holds A row wm + 16 i + g + 8 (q >> 1) and B row
// wn + 8 j + 2 t + (q & 1) (g = lane / 4, t = lane % 4); a k-step is 32 bytes
// (16 halves) of every row. Below sm_75: no kernels (ok = false).
struct EdMma16 {
    using E = __half;
    using Acc = float;
    static constexpr int TA = 128;
    static constexpr bool ok = ED_ARCH == 0 || ED_ARCH >= 750;
    // <= 128 registers for 2 blocks / SM (sm_75 fits 1: no cap)
    static constexpr int min_blocks = ED_ARCH >= 800 || ED_ARCH == 0 ? 2 : 1;
    struct Frag {
        float c[4][4][4];
    };
    // Centered in the input's type, then rounded to fp16
    __device__ static E cvt(float x, float sc, float nm) {
        return __float2half_rn(fmaf(x, sc, nm));
    }
    __device__ static E cvt(double x, double sc, double nm) {
        return __double2half(fma(x, sc, nm));
    }
    __device__ static float dist(float v, float nr, float nc) {
        const float d2 = fmaf(-2.f, v, nr + nc);
        return edistance_sqrt_approx(d2 < 0.f ? 0.f : d2);
    }
    __device__ static void zero(Frag& f) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q) f.c[i][j][q] = 0.f;
    }
    __device__ static int wm() {
        return (threadIdx.x >> 7) * 64;
    }
    __device__ static int wn() {
        return (threadIdx.x >> 5 & 3) * 32;
    }
    __device__ static void window(Frag& f, const unsigned char* a, int pa,
                                  const unsigned char* b, int kn, int ma,
                                  int mb) {
        const int wm0 = wm(), wn0 = wn();
        if (wm0 >= ma || wn0 >= mb) return;
        const int lane = threadIdx.x & 31, nb = kn * (int)sizeof(E);
        a += wm0 * pa + (lane & 15) * pa + (lane >> 4) * 16;
        b += wn0 * ED_PITCH + ((lane & 7) + (lane >> 4 << 3)) * ED_PITCH +
             (lane >> 3 & 1) * 16;
#pragma unroll
        for (int kb = 0; kb < ED_WB; kb += 32) {
            if (kb < nb) {
                uint32_t af[4][4], bf[4][2], r[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    edistance_ldsm4(af[i], a + 16 * i * pa + kb);
#pragma unroll
                for (int j = 0; j < 4; j += 2) {
                    edistance_ldsm4(r, b + 8 * j * ED_PITCH + kb);
                    bf[j][0] = r[0], bf[j][1] = r[1], bf[j + 1][0] = r[2],
                    bf[j + 1][1] = r[3];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        edistance_mma(f.c[i][j], af[i], bf[j]);
            }
        }
    }
    template <class F>
    __device__ static void each(const Frag& f, F&& fn) {
        const int lane = threadIdx.x & 31;
        const int r0 = wm() + (lane >> 2), c0 = wn() + 2 * (lane & 3);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    fn(r0 + 16 * i + 8 * (q >> 1), c0 + 8 * j + (q & 1),
                       16 * i + 4 * j + q, f.c[i][j][q]);
    }
    template <class F>
    __device__ static void each_norm(const Frag& f, const float* s_norm,
                                     F&& fn) {
        const int lane = threadIdx.x & 31;
        const int r0 = wm() + (lane >> 2), c0 = wn() + 2 * (lane & 3);
        float nc[4][2];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            nc[j][0] = s_norm[TA + c0 + 8 * j];
            nc[j][1] = s_norm[TA + c0 + 8 * j + 1];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float nr0 = s_norm[r0 + 16 * i];
            const float nr1 = s_norm[r0 + 16 * i + 8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                fn(r0 + 16 * i, c0 + 8 * j, 16 * i + 4 * j, f.c[i][j][0], nr0,
                   nc[j][0]);
                fn(r0 + 16 * i, c0 + 8 * j + 1, 16 * i + 4 * j + 1,
                   f.c[i][j][1], nr0, nc[j][1]);
                fn(r0 + 16 * i + 8, c0 + 8 * j, 16 * i + 4 * j + 2,
                   f.c[i][j][2], nr1, nc[j][0]);
                fn(r0 + 16 * i + 8, c0 + 8 * j + 1, 16 * i + 4 * j + 3,
                   f.c[i][j][3], nr1, nc[j][1]);
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Row loaders. load() fills window w of tile rows [r0, r0 + nr) (source rows
// rows[r]) into s, row r - r0 at s + (r - r0) * p, as the policy's element
// with zeros past d, and zero-fills padding rows [nr, cap). Dense and CSR
// produce the same bytes.
// ---------------------------------------------------------------------------
// n valid elements of a row at x, 16 / 8 / 4-byte aligned loads where possible
template <typename In, int N>
__device__ __forceinline__ void edistance_ld(In (&v)[N], const In* x, int n,
                                             int align) {
    constexpr int B = N * (int)sizeof(In);
    if (n >= N && align >= 16 && B % 16 == 0) {
#pragma unroll
        for (int i = 0; i < B / 16; ++i)
            reinterpret_cast<uint4*>(v)[i] =
                __ldg(reinterpret_cast<const uint4*>(x) + i);
    } else if (n >= N && align >= 8 && B % 8 == 0) {
#pragma unroll
        for (int i = 0; i < B / 8; ++i)
            reinterpret_cast<uint2*>(v)[i] =
                __ldg(reinterpret_cast<const uint2*>(x) + i);
    } else {
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] = i < n ? __ldg(x + i) : In(0);
    }
}

// Subtract before scaling so nearby input values retain their difference.
// For opposite double extremes, scale first if the subtraction overflowed.
__device__ inline double edistance_scaled_delta(double a, double b, double sc) {
    const double d = a - b;
    return isinf(d) ? a * sc - b * sc : d * sc;
}

template <class M, typename In>
struct EdDenseRows {
    using E = typename M::E;
    const In* X;    // rows of ldx elements
    long long ldx;  // row stride (elements)
    int d, align;   // columns; alignment (bytes) shared by X and its row stride
    using W = std::common_type_t<In, typename M::Acc>;
    const W* nm;   // -mu * sc per column, a row of d per split
    const W* scs;  // sc per split
    W sc;
    __device__ void split(int s) {  // the rows loaded next are those of split s
        nm += (size_t)s * d, sc = scs[s];
    }
    __device__ float direct(int a, int b) const {
        const In* x = X + (size_t)a * ldx;
        const In* y = X + (size_t)b * ldx;
        double sum = 0;
        for (int c = 0; c < d; ++c) {
            const double diff = edistance_scaled_delta(x[c], y[c], sc);
            sum = fma(diff, diff, sum);
        }
        return sqrt(sum);
    }
    __device__ void load(unsigned char* s, int p, const int* rows, int r0,
                         int nr, int cap, int w) {
        constexpr int NE = 16 / sizeof(E), CH = ED_WB / 16;
        static_assert(ED_THREADS % CH == 0 && (CH & (CH - 1)) == 0);
        const int col_lane = threadIdx.x & (CH - 1);
        const int c = w * (ED_WB / (int)sizeof(E)) + col_lane * NE;
        const int byte_off = col_lane * 16;
        if (nr == cap) {
            for (int v = threadIdx.x; v < nr * CH; v += ED_THREADS) {
                const int r = v / CH;
                In x[NE];
                edistance_ld(x, X + (size_t)rows[r0 + r] * ldx + c, d - c,
                             align);
                union {
                    uint4 u;
                    E e[NE];
                } ch;
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    ch.e[i] =
                        c + i < d ? M::cvt(x[i], sc, __ldg(nm + c + i)) : E(0);
                *reinterpret_cast<uint4*>(s + r * p + byte_off) = ch.u;
            }
        } else {
            const int limit = (w == 0 || p != ED_PITCH) ? cap * CH : nr * CH;
            for (int v = threadIdx.x; v < limit; v += ED_THREADS) {
                const int r = v / CH;
                union {
                    uint4 u;
                    E e[NE];
                } ch;
                if (r < nr) {
                    In x[NE];
                    edistance_ld(x, X + (size_t)rows[r0 + r] * ldx + c, d - c,
                                 align);
#pragma unroll
                    for (int i = 0; i < NE; ++i)
                        ch.e[i] = c + i < d
                                      ? M::cvt(x[i], sc, __ldg(nm + c + i))
                                      : E(0);
                } else {
                    ch.u = uint4{0, 0, 0, 0};
                }
                *reinterpret_cast<uint4*>(s + r * p + byte_off) = ch.u;
            }
        }
    }
};

// The entries of window w of a CSR row whose columns may repeat: the (adjacent)
// entries of a column are summed before the conversion. Returns the cursor.
// Not inlined, so the kernels keep the registers of the canonical loop.
template <class M, typename In, typename W, typename IndptrT>
__device__ __noinline__ IndptrT edistance_load_sum(uint4* row, const In* data,
                                                   const int* indices,
                                                   const W* nm, W sc,
                                                   IndptrT cur, IndptrT end,
                                                   int w) {
    using E = typename M::E;
    constexpr int KW = ED_WB / sizeof(E);
    In x = 0;
    int prev = -1;
    for (int col; cur < end && (col = __ldg(indices + cur)) < (w + 1) * KW;
         ++cur) {
        const In v = __ldg(data + cur);
        x = col == prev ? x + v : v;
        prev = col;
        if (col >= w * KW)
            reinterpret_cast<E*>(row)[col - w * KW] =
                M::cvt(x, sc, __ldg(nm + col));
    }
    return cur;
}

// CSR with sorted columns. Thread t owns tile row t and keeps a forward cursor
// through its columns across the windows. Per window: copy the window's
// converted zeros, then scatter the nonzeros converted as the dense loader
// does. Only a matrix with duplicates takes edistance_load_sum.
template <class M, typename In, typename IndptrT>
struct EdCsrRows {
    using E = typename M::E;
    const In* data;
    const int* indices;
    const IndptrT* indptr;
    using W = std::common_type_t<In, typename M::Acc>;
    const W* nm;        // a row of width columns per split
    const W* scs;       // sc per split
    const uint4* zero;  // M::cvt(0, sc, nm[col]) per column, zeros past d
    int width;          // columns of a row of nm and zero: whole windows
    bool duplicates;    // not canonical: a column may have several entries
    W sc;
    IndptrT cur, end;
    __device__ void split(int s) {
        nm += (size_t)s * width, sc = scs[s];
        zero += (size_t)s * width * sizeof(E) / 16;
    }
    __device__ float direct(int a, int b) const {
        IndptrT i = indptr[a], j = indptr[b];
        const IndptrT ie = indptr[a + 1], je = indptr[b + 1];
        double sum = 0;
        while (i < ie || j < je) {
            const int col = min(i < ie ? indices[i] : INT_MAX,
                                j < je ? indices[j] : INT_MAX);
            In x = 0, y = 0;
            while (i < ie && indices[i] == col) x += data[i++];
            while (j < je && indices[j] == col) y += data[j++];
            const double diff = edistance_scaled_delta(x, y, sc);
            sum = fma(diff, diff, sum);
        }
        return sqrt(sum);
    }
    __device__ void load(unsigned char* s, int p, const int* rows, int r0,
                         int nr, int cap, int w) {
        constexpr int KW = ED_WB / sizeof(E);
        const int t = (int)threadIdx.x - r0;
        if (t < 0 || t >= cap) return;
        uint4* row = reinterpret_cast<uint4*>(s + t * p);
        if (t >= nr) {
            if (w == 0 || p != ED_PITCH) {
#pragma unroll
                for (int c = 0; c < ED_WB / 16; ++c) row[c] = uint4{0, 0, 0, 0};
            }
            return;
        }
        if (w == 0)
            cur = __ldg(indptr + rows[threadIdx.x]),
            end = __ldg(indptr + rows[threadIdx.x] + 1);
#pragma unroll
        for (int c = 0; c < ED_WB / 16; ++c)
            row[c] = __ldg(zero + w * (ED_WB / 16) + c);
        if (!duplicates) {
            for (int col;
                 cur < end && (col = __ldg(indices + cur)) < (w + 1) * KW;
                 ++cur)
                // true for sorted input; keeps unsorted columns inside the row
                if (col >= w * KW)
                    reinterpret_cast<E*>(row)[col - w * KW] =
                        M::cvt(__ldg(data + cur), sc, __ldg(nm + col));
            return;
        }
        cur = edistance_load_sum<M>(row, data, indices, nm, sc, cur, end, w);
    }
};

// ---------------------------------------------------------------------------
// One (A tile, B tile): the feature-window loop. With a_loaded the A rows
// of every window already sit in sA (pitch pa); otherwise they stream with B.
// ma x mb of the tile's rows are real, the rest padding.
// ---------------------------------------------------------------------------
template <class M, class L>
__device__ __forceinline__ void edistance_tile(typename M::Frag& f, L& l,
                                               unsigned char* sA, int pa,
                                               unsigned char* sB,
                                               const int* rows, int kp,
                                               bool a_loaded, int ma, int mb) {
    constexpr int KW = ED_WB / sizeof(typename M::E);
    M::zero(f);
    for (int w = 0; w * KW < kp; ++w) {
        if (!a_loaded) l.load(sA, ED_PITCH, rows, 0, ma, M::TA, w);
        l.load(sB, ED_PITCH, rows, M::TA, mb, ED_TB, w);
        __syncthreads();
        M::window(f, a_loaded ? sA + w * ED_WB : sA, pa, sB,
                  min(KW, kp - w * KW), ma, mb);
        __syncthreads();
    }
}

__device__ __forceinline__ bool edistance_overflow_get(
    const unsigned int* __restrict__ bits, int p) {
    return ((bits[p >> 5] >> (p & 31)) & 1u) != 0u;
}
__device__ __forceinline__ bool edistance_overflow_load(
    unsigned int* __restrict__ bits, int p) {
    const unsigned int word =
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(bits[p >> 5])
            .load(cuda::memory_order_relaxed);
    return ((word >> (p & 31)) & 1u) != 0u;
}
__device__ __forceinline__ void edistance_overflow_set(
    unsigned int* __restrict__ bits, int p) {
    cuda::atomic_ref<unsigned int, cuda::thread_scope_device>(bits[p >> 5])
        .fetch_or(1u << (p & 31), cuda::memory_order_relaxed);
}

__device__ __forceinline__ int edistance_block_pair_id(
    const int* __restrict__ block_offsets, int num_pairs, int b) {
    const int extra = block_offsets[num_pairs] - num_pairs;
    // the last pair whose first block is <= b
    return edistance_last(block_offsets, max(0, b - extra),
                          min(b, num_pairs - 1), b);
}

struct EDistancePairWork {
    int block_in_pair, blocks_per_pair;
    bool diag;
    EDistancePairTiles t;
    int n_a, n_b, split_id;
};

__device__ __forceinline__ EDistancePairWork edistance_pair_work(
    int b, int pair_id, const int* __restrict__ block_offsets,
    const int* __restrict__ pair_left, const int* __restrict__ pair_right,
    const int* __restrict__ cat_offsets, const int* __restrict__ slots,
    int n_splits) {
    const int first_block = block_offsets[pair_id];
    const EDistancePairTiles t = edistance_pair_tiles(
        pair_left[pair_id], pair_right[pair_id], cat_offsets);
    // centered as the split of the A cells (any, for a pair without cells)
    return {
        b - first_block,
        block_offsets[pair_id + 1] - first_block,
        pair_left[pair_id] == pair_right[pair_id],
        t,
        t.end_a - t.start_a,
        t.end_b - t.start_b,
        edistance_last(slots, 0, n_splits - 1, t.start_a),
    };
}

// Pair sums: pairwise_sums[p] += the distances of pair p (cross: all i, j;
// within: i < j), in the units of the scaled rows. block_offsets[p] is the
// first block of pair p (prefix sums of per-pair block counts).
// For EdFma<float>, cell pairs at risk of cancellation (or subnormal d2) are
// appended to retry_buf and recomputed in a separate kernel so the main loop
// avoids ABI calls and register spills.
template <class M, class L>
__global__ void __launch_bounds__(ED_THREADS, M::min_blocks) edistance_kernel(
    const L ld, const int* __restrict__ slots, int n_splits,
    const typename M::Acc* __restrict__ norms,
    const int* __restrict__ cat_offsets, const int* __restrict__ cell_indices,
    const int* __restrict__ pair_left, const int* __restrict__ pair_right,
    const int* __restrict__ block_offsets, int num_pairs, int kp,
    bool a_resident, double* __restrict__ pairwise_sums,
    unsigned long long* __restrict__ retry_count, int4* __restrict__ retry_buf,
    unsigned int retry_cap, unsigned int* __restrict__ retry_overflow) {
    if constexpr (M::ok) {
        using T = typename M::Acc;
        constexpr int TA = M::TA, KW = ED_WB / sizeof(typename M::E);
        extern __shared__ __align__(16) unsigned char smem[];
        __shared__ int s_rows[TA + ED_TB];
        __shared__ T s_norm[TA + ED_TB];

        const int pair_id =
            edistance_block_pair_id(block_offsets, num_pairs, blockIdx.x);
        const EDistancePairWork work =
            edistance_pair_work(blockIdx.x, pair_id, block_offsets, pair_left,
                                pair_right, cat_offsets, slots, n_splits);
        // Recompute when the Gram subtraction loses half the float32 digits,
        // approaches the rounding error of kp multiply-adds, or is subnormal.
        const float cancellation_tol =
            fmaxf(sqrtf(FLT_EPSILON), (8 * FLT_EPSILON) * kp);
        const int pa = a_resident ? (kp + KW - 1) / KW * ED_WB + 16 : ED_PITCH;
        unsigned char* sA = smem;
        unsigned char* sB = smem + TA * pa;
        L l = ld;
        l.split(work.split_id);
        typename M::Frag f;
        // float32 / float16 accumulate tiles directly in float64 (53 bits, 2
        // regs); float64 keeps 4 Kahan chains.
        double total = 0.0;
        EDistanceKahan<double> sum64[sizeof(T) == 8 ? 4 : 1];

        for (int ia = work.block_in_pair * TA; ia < work.n_a;
             ia += work.blocks_per_pair * TA) {
            const int ma = min(TA, work.n_a - ia);
            // Within-group pairs: B tiles holding only j <= the tile's first A
            // cell add nothing.
            const int jb_start = work.diag ? (ia + 1) / ED_TB * ED_TB : 0;
            for (int jb = jb_start; jb < work.n_b; jb += ED_TB) {
                const int mb = min(ED_TB, work.n_b - jb);
                // the previous tile's epilogue is done with s_rows / s_norm
                __syncthreads();
                if (jb == jb_start && threadIdx.x < TA) {
                    const int row = cell_indices[work.t.start_a + ia +
                                                 min((int)threadIdx.x, ma - 1)];
                    s_rows[threadIdx.x] = row;
                    s_norm[threadIdx.x] = norms[row];
                } else if (threadIdx.x >= TA && threadIdx.x < TA + ED_TB) {
                    const int row =
                        cell_indices[work.t.start_b + jb +
                                     min((int)threadIdx.x - TA, mb - 1)];
                    s_rows[threadIdx.x] = row;
                    s_norm[threadIdx.x] = norms[row];
                }
                __syncthreads();
                if (a_resident && jb == jb_start) {
                    for (int w = 0; w * KW < kp; ++w)
                        l.load(sA + w * ED_WB, pa, s_rows, 0, ma, TA, w);
                }
                edistance_tile<M>(f, l, sA, pa, sB, s_rows, kp, a_resident, ma,
                                  mb);
                if constexpr (std::is_same_v<M, EdMma16>) {
                    if (M::wm() >= ma || M::wn() >= mb ||
                        (work.diag && ia + M::wm() >= jb + M::wn() + 32))
                        continue;
                }
                T part[4] = {};
                unsigned long long retry = 0;
                M::each_norm(
                    f, s_norm, [&](int i, int j, int k, T v, T nr, T nc) {
                        if (i >= ma || j >= mb ||
                            (work.diag && ia + i >= jb + j))
                            return;
                        if constexpr (std::is_same_v<M, EdFma<float>>) {
                            const float norm = nr + nc;
                            const float d2 = fmaf(-2.f, v, norm);
                            if (d2 <= fmaxf(cancellation_tol * norm, FLT_MIN)) {
                                retry |= 1ULL << k;
                                return;
                            }
                            part[k & 3] += edistance_sqrt_approx(d2);
                        } else {
                            part[k & 3] += M::dist(v, nr, nc);
                        }
                    });
                if constexpr (std::is_same_v<M, EdFma<float>>) {
                    while (retry) {
                        if (edistance_overflow_load(retry_overflow, pair_id))
                            break;
                        const int k = __ffsll(retry) - 1;
                        retry &= retry - 1;
                        const int a = s_rows[M::tm() + 16 * (k / 8)];
                        const int b = s_rows[TA + M::tn() + 16 * (k % 8)];
                        if (a != b) {
                            cuda::atomic_ref<unsigned long long,
                                             cuda::thread_scope_device>
                                retry_counter(*retry_count);
                            unsigned long long idx =
                                retry_counter.load(cuda::memory_order_relaxed);
                            if (idx <= retry_cap)
                                idx = retry_counter.fetch_add(
                                    1ULL, cuda::memory_order_relaxed);
                            if (idx < retry_cap) {
                                retry_buf[idx] =
                                    make_int4(pair_id, a, b, work.split_id);
                            } else {
                                edistance_overflow_set(retry_overflow, pair_id);
                                break;
                            }
                        }
                    }
                }
                if constexpr (sizeof(T) == 4) {
                    total += (double(part[0]) + double(part[1])) +
                             (double(part[2]) + double(part[3]));
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) sum64[q].add(part[q]);
                }
            }
        }
        if constexpr (sizeof(T) == 8) {
#pragma unroll
            for (int q = 0; q < 4; ++q) total += sum64[q].s - sum64[q].c;
        }
        edistance_block_reduce_add(total, pairwise_sums, pair_id, threadIdx.x,
                                   ED_THREADS);
    }
}

// Recompute queued float32 cell pairs via direct double differences.
template <class L>
__global__ void edistance_direct_kernel(
    const L ld, const int4* __restrict__ retry_buf, unsigned int n,
    const unsigned int* __restrict__ retry_overflow,
    double* __restrict__ pairwise_sums) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const int4 e = retry_buf[idx];
    if (retry_overflow && edistance_overflow_get(retry_overflow, e.x)) return;
    L l = ld;
    l.split(e.w);
    atomicAdd(&pairwise_sums[e.x], double(l.direct(e.y, e.z)));
}

// Zero pairwise_sums for any pair whose retries overflowed retry_cap.
static __global__ void edistance_zero_overflow_kernel(
    const unsigned int* __restrict__ retry_overflow, int num_pairs,
    double* __restrict__ pairwise_sums) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < num_pairs && edistance_overflow_get(retry_overflow, p))
        pairwise_sums[p] = 0.0;
}

// Exact fallback for pairs whose float32 retries exceeded retry_cap: recomputes
// every cell pair of flagged pairs directly in double, reusing the pair grid.
template <class L>
__global__ void edistance_direct_overflow_kernel(
    const L ld, const int* __restrict__ slots, int n_splits,
    const int* __restrict__ cat_offsets, const int* __restrict__ cell_indices,
    const int* __restrict__ pair_left, const int* __restrict__ pair_right,
    const int* __restrict__ block_offsets, int num_pairs,
    const unsigned int* __restrict__ retry_overflow,
    double* __restrict__ pairwise_sums) {
    const int pair_id =
        edistance_block_pair_id(block_offsets, num_pairs, blockIdx.x);
    if (!edistance_overflow_get(retry_overflow, pair_id)) return;
    const EDistancePairWork work =
        edistance_pair_work(blockIdx.x, pair_id, block_offsets, pair_left,
                            pair_right, cat_offsets, slots, n_splits);
    L l = ld;
    l.split(work.split_id);
    EDistanceKahan<double> sum;
    for (int i = work.block_in_pair; i < work.n_a; i += work.blocks_per_pair) {
        const int a = cell_indices[work.t.start_a + i];
        const int j0 = work.diag ? i + 1 : 0;
        for (int j = j0 + (int)threadIdx.x; j < work.n_b; j += ED_THREADS) {
            const int b_row = cell_indices[work.t.start_b + j];
            if (a != b_row) sum.add(double(l.direct(a, b_row)));
        }
    }
    edistance_block_reduce_add(sum.s - sum.c, pairwise_sums, pair_id,
                               threadIdx.x, ED_THREADS);
}

// Norms of the cells of the splits, each centered as its split: norms[row] of
// row rows[p] for the cell at position p (null: row p). block_offsets[s] is
// the first block of split s: a block loads TA of its cells once into smem and
// keeps the diagonal of A A^T.
template <class M, class L>
__global__ void __launch_bounds__(ED_THREADS, 1)
    edistance_norms_kernel(const L ld, const int* __restrict__ rows,
                           const int* __restrict__ slots,
                           const int* __restrict__ block_offsets, int n_splits,
                           int kp, typename M::Acc* __restrict__ norms) {
    if constexpr (M::ok) {
        constexpr int TA = M::TA, KW = ED_WB / sizeof(typename M::E);
        extern __shared__ __align__(16) unsigned char smem[];
        __shared__ int s_rows[TA];
        const int b = blockIdx.x;
        const int s = edistance_last(block_offsets, 0, n_splits - 1, b);
        const int p0 = slots[s] + (b - block_offsets[s]) * TA;
        const int m = min(TA, slots[s + 1] - p0);
        if (threadIdx.x < TA) {
            const int p = p0 + min((int)threadIdx.x, m - 1);
            s_rows[threadIdx.x] = rows ? rows[p] : p;
        }
        __syncthreads();
        L l = ld;
        l.split(s);
        typename M::Frag f;
        M::zero(f);
        for (int w = 0; w * KW < kp; ++w) {
            l.load(smem, ED_PITCH, s_rows, 0, m, TA, w);
            __syncthreads();
            M::window(f, smem, ED_PITCH, smem, min(KW, kp - w * KW), m, m);
            __syncthreads();
        }
        bool has_nan = false;
        M::each(f, [&](int i, int j, int, typename M::Acc v) {
            if (i == j && i < m) {
                norms[s_rows[i]] = v;
                if constexpr (std::is_same_v<M, EdMma16>) has_nan |= isnan(v);
            }
        });
        if constexpr (std::is_same_v<M, EdMma16>) {
            // A NaN norm can hide an overflowing feature in the same row.
            if (__syncthreads_or(has_nan)) {
                bool overflow = false;
                for (int w = 0; w * KW < kp; ++w) {
                    const int kn = min(KW, kp - w * KW);
                    l.load(smem, ED_PITCH, s_rows, 0, m, m, w);
                    __syncthreads();
                    if (threadIdx.x < m) {
                        const auto* row = reinterpret_cast<const __half*>(
                            smem + threadIdx.x * ED_PITCH);
                        for (int c = 0; c < kn; ++c)
                            overflow |= __hisinf(row[c]) != 0;
                    }
                    __syncthreads();
                }
                if (overflow) norms[s_rows[threadIdx.x]] = INFINITY;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Center and scale (_center in _edistance.py) of every split from a strided
// sample of its rows, read in place: a thread reduces one window of
// cw = R::CW columns of sampled row i.
//   pass 0: out[i] = the row's largest |x|, compared as bit patterns (a NaN
//           of either sign ranks last)
//   trim:   out[i] = whether the row is kept (edistance_trim_kernel)
//   pass 1: per-feature mean of the kept rows (edistance_mean_kernel)
//   pass 2: largest centered magnitude on the kept sample (float16)
//   pass 3: largest centered magnitude on all read rows (float32/64)
// ---------------------------------------------------------------------------

__device__ __forceinline__ unsigned int edistance_bits(float x) {
    return __float_as_uint(x);
}
__device__ __forceinline__ unsigned long long edistance_bits(double x) {
    return __double_as_longlong(x);
}

template <typename In>
struct EdCenterDense {
    static constexpr int CW = 64;
    const In* X;
    long long ldx;    // row stride (elements)
    const int* rows;  // read cell r is row rows[r] of X; null: row r
    __device__ void fill(In* win, long long row, int c0, int nw) const {
        if (rows) row = rows[row];
        for (int c = 0; c < nw; ++c) win[c] = X[row * ldx + c0 + c];
    }
};

// CSR with sorted columns: a row is searched for the window's first entry,
// and the stored values of a column are summed.
template <typename In, typename P, typename I>
struct EdCenterCsr {
    static constexpr int CW = 64;
    const In* data;
    const I* indices;
    const P* indptr;
    __device__ void fill(In* win, long long row, int c0, int nw) const {
        for (int c = 0; c < nw; ++c) win[c] = In(0);
        P j = indptr[row];
        const P end = indptr[row + 1];
        for (P hi = end; j < hi;) {
            const P mid = j + (hi - j) / 2;
            if (indices[mid] < c0) {
                j = mid + 1;
            } else {
                hi = mid;
            }
        }
        for (; j < end && indices[j] - c0 < nw; ++j)
            // true for sorted input; keeps unsorted columns inside the window
            if (indices[j] >= c0) win[indices[j] - c0] += data[j];
    }
};

// Interpolate without overflowing opposite-sign finite endpoints. Equal values
// stay exact, including when a constant column is far from zero.
__device__ inline double edistance_lerp(double a, double b, double t) {
    return signbit(a) == signbit(b) ? fma(t, b - a, a) : (1 - t) * a + t * b;
}

// One warp computes eight column means in a fixed reduction order for both
// layouts. Each thread averages its own retained rows, then merges by count.
template <typename In, class R>
__global__ void edistance_mean_kernel(R rd, const int* sample, int n, int d,
                                      const In* kept, double* means) {
    constexpr int CW = 8;
    const long long warp = (long long)blockIdx.x * (ED_THREADS / WARP_SIZE) +
                           threadIdx.x / WARP_SIZE;
    const int windows = (d - 1) / CW + 1;
    const long long s = warp / windows;
    if (s >= n) return;
    const int c0 = (int)(warp % windows) * CW, nw = min(CW, d - c0);
    const int* slots = sample + n + 1;
    const int lane = threadIdx.x % WARP_SIZE;
    int count = 0;
    double mean[CW] = {};
    for (int i = sample[s] + lane; i < sample[s + 1]; i += WARP_SIZE) {
        if (!kept[i]) continue;
        In win[CW];
        rd.fill(win, slots[s] + (long long)(i - sample[s]) * slots[n + 1 + s],
                c0, nw);
        const double weight = 1.0 / ++count;
        for (int c = 0; c < nw; ++c)
            mean[c] = count == 1 ? double(win[c])
                                 : edistance_lerp(mean[c], win[c], weight);
    }
    for (int step = WARP_SIZE / 2; step; step >>= 1) {
        const int other = __shfl_down_sync(0xffffffff, count, step);
        const double weight = other ? double(other) / (count + other) : 0;
        for (int c = 0; c < nw; ++c) {
            const double v = __shfl_down_sync(0xffffffff, mean[c], step);
            if (other) mean[c] = count ? edistance_lerp(mean[c], v, weight) : v;
        }
        count += other;
    }
    if (!lane)
        for (int c = 0; c < nw; ++c) means[(size_t)s * d + c0 + c] = mean[c];
}

// sample holds first, slots and step of the n splits, n + 1 values each:
// sampled row i is cell slots[s] + (i - first[s]) * step[s] of split s, the
// last one with first[s] <= i.
template <typename In, class R>
__global__ void edistance_center_kernel(const R rd,
                                        const int* __restrict__ sample, int n,
                                        int m, int d, int cw, int pass,
                                        In* __restrict__ out,
                                        double* __restrict__ sums,
                                        In* __restrict__ top) {
    const long long u = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int i = u % m;
    const long long c0 = u / m * cw;
    if (c0 >= d || (pass == 2 && !out[i])) return;
    const int nw = min((long long)cw, d - c0);
    const int* slots = sample + n + 1;
    const int s = edistance_last(pass == 3 ? slots : sample, 0, n - 1, i);
    In win[R::CW];
    rd.fill(win,
            pass == 3
                ? i
                : slots[s] + (long long)(i - sample[s]) * slots[n + 1 + s],
            (int)c0, nw);
    sums += (long long)s * d + c0;
    auto big = edistance_bits(In(0));
    for (int c = 0; c < nw; ++c) {
        if (pass == 3 && !isfinite(win[c])) continue;
        const In x = pass ? win[c] - In(sums[c]) : win[c];
        big = max(big, edistance_bits(fabs(x)));
    }
    // a plain read first: only a value above the stored one issues an atomic
    auto* to = reinterpret_cast<decltype(big)*>(pass ? top + s : out + i);
    if (big > *to) atomicMax(to, big);
}

// The outlier rows of the sample: block s keeps the rows of split s, out[i]
// for i from first[s] up to first[s + 1] (their largest |x| from pass 0), that
// are finite and at most trim times the median of those in (0, inf) -
// NumPy's, the mean of the two middle ones of an even number. out[i] becomes
// 1 for a kept row and 0 for another, and
// top[s] their largest |x|.
template <typename In>
__global__ void edistance_trim_kernel(const int* __restrict__ first, In trim,
                                      In* __restrict__ out,
                                      In* __restrict__ top) {
    using K = decltype(edistance_bits(In(0)));
    constexpr int n_warps = ED_THREADS / WARP_SIZE;
    static_assert((n_warps & (n_warps - 1)) == 0 && n_warps <= WARP_SIZE);
    constexpr unsigned warp_mask =
        n_warps == 32 ? 0xffffffffu : (1u << n_warps) - 1u;
    const int s = blockIdx.x, m = first[s + 1] - first[s];
    K* key = reinterpret_cast<K*>(out) + first[s];
    const K inf = edistance_bits(In(INFINITY));
    __shared__ int count;
    __shared__ int ws[n_warps];
    // how many of the values in (0, inf) lie below bound
    auto below = [&](K bound) {
        int c = 0;
        for (int i = threadIdx.x; i < m; i += blockDim.x)
            c += key[i] > 0 && key[i] < inf && key[i] < bound;
#pragma unroll
        for (int off = WARP_SIZE / 2; off; off >>= 1)
            c += __shfl_down_sync(0xffffffff, c, off);
        if ((threadIdx.x & (WARP_SIZE - 1)) == 0)
            ws[threadIdx.x / WARP_SIZE] = c;
        __syncthreads();
        if (threadIdx.x < n_warps) {
            c = ws[threadIdx.x];
#pragma unroll
            for (int off = n_warps / 2; off; off >>= 1)
                c += __shfl_down_sync(warp_mask, c, off);
            if (threadIdx.x == 0) count = c;
        }
        __syncthreads();
        return count;
    };
    // the r-th smallest of them: the largest value with at most r below it
    auto nth = [&](int r) {
        K v = 0;
        for (K bit = K(1) << (8 * sizeof(K) - 2); bit; bit >>= 1)
            if (below(v | bit) <= r) v |= bit;
        return *reinterpret_cast<const In*>(&v);
    };
    const int n = below(inf);
    In med = 0;
    if (n) {
        med = nth((n - 1) / 2);
        if (n % 2 == 0) med = med + (nth(n / 2) - med) / 2;
    }
    K big = 0;
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        const K k = key[i];
        const bool keep =
            k < inf && *reinterpret_cast<const In*>(&k) / trim <= med;
        if (keep) big = max(big, k);
        out[first[s] + i] = keep;
    }
    if (big) atomicMax(reinterpret_cast<K*>(top) + s, big);
}

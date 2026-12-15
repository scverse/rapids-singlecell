#pragma once

#include <cub/thread/thread_search.cuh>

#include <cmath>
#include <type_traits>

namespace ordered_gram {
using Word = unsigned long long;
constexpr int width = 256;
constexpr int warps = 8;

template <typename T>
__device__ auto raw_bits(T value) {
    if constexpr (sizeof(T) == 4)
        return __float_as_uint(value);
    else
        return Word(__double_as_longlong(value));
}
template <typename T>
constexpr int fraction = sizeof(T) == 4 ? 23 : 52;

// The maximum exponent and inverted minimum exponent share a zero initializer.
template <typename T>
__global__ void bounds(const T* data, size_t n, unsigned* out) {
    constexpr int mask = sizeof(T) == 4 ? 255 : 2047;
    unsigned hi = 0, inverse = 0;
    for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x; k < n;
         k += size_t(gridDim.x) * blockDim.x) {
        T v = data[k];
        if (!v) continue;
        auto raw = raw_bits(v);
        unsigned e = mask & (raw >> fraction<T>);
        hi = max(hi, e);
        inverse = max(inverse, mask - e);
    }
    for (int s = 16; s > 0; s /= 2) {
        hi = max(hi, __shfl_down_sync(0xffffffff, hi, s));
        inverse = max(inverse, __shfl_down_sync(0xffffffff, inverse, s));
    }
    if (!(threadIdx.x % 32)) {
        atomicMax(out, hi);
        atomicMax(out + 1, inverse);
    }
}

// Canonical CSR stores each gene at most once per row. Pack the offset of
// the first entry in each group of 32 genes alongside its presence bits.
template <typename I>
__global__ void group_index(const I* ptr, const I* cols, size_t rows,
                            int groups, Word* bounds) {
    size_t row = size_t(blockIdx.x) * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    I start = ptr[row], end = ptr[row + 1];
    for (int g = threadIdx.x; g < groups; g += 32) {
        I first = cub::LowerBound(cols + start, end - start, I(g * 32));
        unsigned mask = 0;
        for (I i = start + first; i < end && cols[i] / 32 == g; ++i)
            mask |= 1u << (cols[i] % 32);
        bounds[size_t(g) * rows + row] = (Word(first) << 32) | mask;
    }
}

// A 64-bit product splits into 48 low bits and at most 16 high bits.
// With at most 32,768 rows per batch, the block sums fit in signed
// 64 and 32 bits respectively, even when all products have the same sign.
enum Mode { floating, one_word, split48, split };

// Shared memory uses two narrow bins for wide products. Combine them
// before writing a partial sum so later batches add the full integer.
template <Mode mode, typename T>
using Partial = std::conditional_t<
    mode == floating, T,
    std::conditional_t<mode == one_word, long long, __int128>>;

template <Mode mode>
__device__ size_t row_offset(size_t row, size_t p) {
    if constexpr (mode == floating) return row * p;
    return row * p - row * (row + 1) / 2;
}

__device__ Word shift_mantissa(Word m, int shift) {
    if (shift >= 64 || shift <= -64) return 0;
    return shift < 0 ? m >> -shift : m << shift;
}

// _gram_parameters keeps every nonzero product normal. The implicit
// leading bit is clear only for positive or negative zero.
template <typename T>
__device__ Word mantissa(T v, int unit, int& shift, bool& negative) {
    constexpr int bias = sizeof(T) == 4 ? 127 : 1023;
    constexpr int f = fraction<T>;
    auto raw = raw_bits(v);
    negative = raw >> (8 * sizeof(T) - 1);
    int exponent = (raw >> f) & (2 * bias + 1);
    shift = exponent - bias - f - unit;
    return (raw & ((Word(1) << f) - 1)) | (Word(exponent != 0) << f);
}

template <Mode mode, typename T, typename I>
__global__ void product(const I* ptr, const I* col, const T* data,
                        const Word* index, int rows, unsigned char* storage,
                        size_t entries, int p, int unit, int bits,
                        bool accumulate) {
    using Low = std::conditional_t<mode == floating, T, long long>;
    using High = std::conditional_t<mode == split48, int, long long>;
    extern __shared__ double scratch[];
    auto* low_words = reinterpret_cast<Low(*)[width]>(scratch);
    auto* high_words = reinterpret_cast<High(*)[width]>(low_words + warps);
    int anchor = blockIdx.x, panel = blockIdx.z * width;
    int low = max(anchor, panel), high = min(p, panel + width);
    if (low >= high) return;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    Low* sums = low_words[warp];
    High* high_sums = mode >= split48 ? high_words[warp] : nullptr;
    for (int j = low + lane; j < high; j += 32) {
        sums[j - panel] = 0;
        if constexpr (mode >= split48) high_sums[j - panel] = 0;
    }
    __syncwarp();

    unsigned bit = 1u << (anchor % 32);
    int part = blockIdx.y, serial = part * warps + warp;
    int segments = gridDim.y * warps;
    int begin = size_t(rows) * serial / segments;
    int end = size_t(rows) * (serial + 1) / segments;
    int radix = mode == split48 ? 48 : bits;
    // Visit matching rows in lane order so each warp owns its partial sums.
    for (int packet = begin; packet < end; packet += 32) {
        int row = packet + lane;
        Word info = row < end ? index[size_t(anchor / 32) * rows + row] : 0;
        unsigned hits = __ballot_sync(0xffffffff, (unsigned(info) & bit) != 0);
        I left = 0, right = 0;
        T value = 0;
        if (unsigned(info) & bit) {
            I base = ptr[row];
            I a = base + I(info >> 32) + __popc(unsigned(info) & (bit - 1));
            value = data[a];
            left = anchor >= panel
                       ? a
                       : base + I(index[size_t(panel / 32) * rows + row] >> 32);
            right = high == p
                        ? ptr[row + 1]
                        : base + I(index[size_t(high / 32) * rows + row] >> 32);
        }
        while (hits) {
            int source = __ffs(hits) - 1;
            hits &= hits - 1;
            I a = __shfl_sync(0xffffffff, left, source),
              b = __shfl_sync(0xffffffff, right, source);
            T factor = __shfl_sync(0xffffffff, value, source);
            using U = std::make_unsigned_t<I>;
            for (U k = U(a) + lane; k < U(b); k += 32) {
                int j = col[k] - panel;
                if constexpr (mode == floating) {
                    sums[j] = fma(factor, data[k], sums[j]);
                } else {
                    // Match the correctly rounded product in the input dtype.
                    T val = factor * data[k];
                    int shift;
                    bool negative;
                    Word m = mantissa(val, unit, shift, negative);
                    // FP64 shifts at most 60 bits. FP32 can move entirely
                    // into the upper word. Ignore the shift for zero.
                    Word magnitude = sizeof(T) == 8 ? m << (shift & 63)
                                                    : shift_mantissa(m, shift);
                    if constexpr (mode >= split48) {
                        Word top = shift > radix ? m << ((shift - radix) & 63)
                                                 : m >> ((radix - shift) & 63);
                        high_sums[j] += negative ? -High(top) : High(top);
                        magnitude &= (Word(1) << radix) - 1;
                    }
                    sums[j] += negative ? -Low(magnitude) : Low(magnitude);
                }
            }
            __syncwarp();
        }
    }
    __syncthreads();
    auto* partial = reinterpret_cast<Partial<mode, T>*>(storage);
    size_t base = row_offset<mode>(anchor, p);
    for (int j = low + threadIdx.x; j < high; j += blockDim.x) {
        size_t at = part * entries + base + j;
        Low lo = 0;
        High hi = 0;
#pragma unroll
        for (int w = 0; w < warps; ++w) {
            lo += low_words[w][j - panel];
            if constexpr (mode >= split48) hi += high_words[w][j - panel];
        }
        Partial<mode, T> sum = lo;
        if constexpr (mode >= split48)
            sum += __int128(hi) * (__int128(1) << radix);
        partial[at] = accumulate ? partial[at] + sum : sum;
    }
}

template <Mode mode, typename T>
__global__ void finish(const unsigned char* storage, T* out, size_t entries,
                       int p, int parts, int unit) {
    size_t row = size_t(blockIdx.y) * blockDim.y + threadIdx.y;
    size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= size_t(p)) return;
    for (; row < size_t(p); row += size_t(gridDim.y) * blockDim.y) {
        T result = 0;
        if (row <= col) {
            auto* v = reinterpret_cast<const Partial<mode, T>*>(storage);
            size_t i = row_offset<mode>(row, p) + col;
            Partial<mode, T> total = 0;
            for (int part = 0; part < parts; part++)
                total += v[part * entries + i];
            if constexpr (mode == floating)
                result = total;
            else
                result = ldexp(T(total), unit);
        }
        out[row * p + col] = result;
    }
}

template <typename T, typename I, typename Device>
void bind(nb::module_& m) {
    using namespace nb::literals;
    if constexpr (sizeof(I) == 4) {
        m.def(
            "gram_bounds",
            [](gpu_array_c<const T, Device> data,
               gpu_array_c<unsigned, Device> limits, std::uintptr_t stream) {
                nb_require(limits.ndim() == 1 && limits.size() == 2,
                           "gram_bounds: expected two exponent limits");
                // The kernel updates the caller's zero-initialized maxima.
                if (!data.size()) return;
                int grid = min((data.size() + 255) / 256, size_t(2048));
                bounds<<<grid, 256, 0, (cudaStream_t)stream>>>(
                    data.data(), data.size(), limits.data());
                CUDA_CHECK_LAST_ERROR(bounds);
            },
            "data"_a.noconvert(), "limits"_a.noconvert(), "stream"_a);
    }
    m.def(
        "ordered_gram",
        [](gpu_array_c<const I, Device> ptr, gpu_array_c<const I, Device> col,
           gpu_array_c<const T, Device> data, gpu_array_c<Word, Device> index,
           gpu_array_c<unsigned char, Device> partial,
           gpu_array_c<T, Device> gram, int unit, int bits,
           std::uintptr_t stream) {
            nb_require(ptr.ndim() == 1 && ptr.size() && col.ndim() == 1 &&
                           data.ndim() == 1 && col.size() == data.size() &&
                           gram.ndim() == 2 && gram.shape(0) == gram.shape(1) &&
                           gram.shape(0) <= size_t(INT_MAX),
                       "ordered_gram: invalid CSR arrays or Gram matrix");
            int p = gram.shape(0);
            size_t n = ptr.size() - 1;
            if (!p) return;
            auto s = (cudaStream_t)stream;
            if (!n || !data.size()) {
                cuda_check(cudaMemsetAsync(gram.data(), 0, gram.nbytes(), s),
                           "zero empty Gram");
                return;
            }
            int groups = (p - 1) / 32 + 1;
            size_t entries =
                bits < 0 ? size_t(p) * p : size_t(p) * (p + size_t(1)) / 2;
            size_t item = bits < 0 ? sizeof(T) : (bits ? 16 : 8);
            nb_require(
                ((bits >= -1 && bits <= 52) || bits == 64) && unit >= -4096 &&
                    unit <= 4096 && index.ndim() == 2 &&
                    index.shape(0) == size_t(groups) && index.shape(1) > 0 &&
                    index.shape(1) <= 32768 && partial.ndim() == 2 &&
                    partial.shape(0) > 0 && partial.shape(0) <= 8 &&
                    reinterpret_cast<std::uintptr_t>(partial.data()) % item ==
                        0 &&
                    partial.shape(1) / item == entries &&
                    partial.shape(1) % item == 0,
                "ordered_gram: invalid mode or workspace");
            int chunk = index.shape(1), parts = partial.shape(0);
            auto launch = [&](auto kind) {
                constexpr Mode mode = decltype(kind)::value;
                for (size_t start = 0; start < n; start += chunk) {
                    int rows = min(size_t(chunk), n - start);
                    group_index<<<(rows + 7) / 8, dim3(32, 8), 0, s>>>(
                        ptr.data() + start, col.data(), size_t(rows), groups,
                        index.data());
                    CUDA_CHECK_LAST_ERROR(group_index);
                    constexpr int bytes =
                        mode == split48 ? 12 : sizeof(Partial<mode, T>);
                    product<mode><<<dim3(p, parts, (p - 1) / width + 1),
                                    32 * warps, bytes * warps * width, s>>>(
                        ptr.data() + start, col.data(), data.data(),
                        index.data(), rows, partial.data(), entries, p, unit,
                        bits, start != 0);
                    CUDA_CHECK_LAST_ERROR(product);
                }
                dim3 grid((p - 1) / 32 + 1, min((p - 1) / 8 + 1, 65535));
                finish<mode><<<grid, dim3(32, 8), 0, s>>>(
                    partial.data(), gram.data(), entries, p, parts, unit);
                CUDA_CHECK_LAST_ERROR(finish);
            };
            if (bits < 0)
                launch(std::integral_constant<Mode, floating>{});
            else if (!bits)
                launch(std::integral_constant<Mode, one_word>{});
            else if (bits == 64)
                launch(std::integral_constant<Mode, split48>{});
            else
                launch(std::integral_constant<Mode, split>{});
        },
        "ptr"_a.noconvert(), "col"_a.noconvert(), "data"_a.noconvert(),
        "index"_a.noconvert(), "partial"_a.noconvert(), "gram"_a.noconvert(),
        "unit"_a, "bits"_a, "stream"_a);
}
}  // namespace ordered_gram

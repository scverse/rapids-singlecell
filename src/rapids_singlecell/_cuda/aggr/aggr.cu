#include <cuda_runtime.h>
#include <nanobind/stl/optional.h>

#include <optional>

#include "../nb_types.h"
#include "../minor_tiles.cuh"

#include "direct_aggr.cuh"
#include "sparse_array.h"

using namespace nb::literals;

constexpr int BLOCK_SIZE_SPARSE = 64;
constexpr int BLOCK_SIZE_DENSE = 256;

// Expand a runtime accumulator mask (1..7) into a compile-time MASK template
// argument. Each kernel instantiation emits only the requested atomicAdds, so
// inactive (null) output buffers are never written. Mask 0 means no output
// buffer was provided, which is always a caller bug.
#define AGGR_DISPATCH_MASK(active, LAUNCH)                                   \
    switch (active) {                                                        \
        case 1:                                                              \
            LAUNCH(1);                                                       \
            break;                                                           \
        case 2:                                                              \
            LAUNCH(2);                                                       \
            break;                                                           \
        case 3:                                                              \
            LAUNCH(3);                                                       \
            break;                                                           \
        case 4:                                                              \
            LAUNCH(4);                                                       \
            break;                                                           \
        case 5:                                                              \
            LAUNCH(5);                                                       \
            break;                                                           \
        case 6:                                                              \
            LAUNCH(6);                                                       \
            break;                                                           \
        case 7:                                                              \
            LAUNCH(7);                                                       \
            break;                                                           \
        default:                                                             \
            throw std::runtime_error(                                        \
                "aggr: at least one of out_sum/out_count/out_sqsum must be " \
                "provided");                                                 \
    }

// Only borrow empty planes for exact accumulation. An additive caller may
// supply existing values, in which case we leave them untouched.
template <typename IdxT, int MASK>
bool try_wide_aggr(const IdxT* ptr, const IdxT* idx, AggrOp<float, MASK> op,
                   int rows, int cols, long long nnz, MinorRows labels,
                   bool& reset, cudaStream_t stream) {
    RmmScratchPool pool;
    int *cursor, *offsets, *order, *invalid;
    pool.alloc_all(cursor, labels.count, offsets, labels.count + 1, order, rows,
                   invalid, 1);
    nb::gil_scoped_release release;
    MinorSync guard{stream};
    const size_t size = size_t(cols) * labels.count;
    cuda_check(cudaMemsetAsync(invalid, 0, sizeof(int), stream),
               "clear group status");
    const auto failed = [&]() {
        int status;
        cuda_check(cudaMemcpyAsync(&status, invalid, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream),
                   "read group status");
        guard.finish();
        return status != 0;
    };
    if (!reset) {
        check_aggr_kernel<<<strided_grid(size, 256), 256, 0, stream>>>(
            ptr, 0, op, 0, size, invalid);
        CUDA_CHECK_LAST_ERROR(check_aggr_kernel);
        if (failed()) return false;
        // A retry can safely discard every speculative update.
        reset = true;
        guard.pending = true;
    }
    const auto groups =
        group_rows(labels.groups, labels.mask, rows, labels.count, cursor,
                   offsets, order, stream);
    wide_aggr_kernel<<<rows, BLOCK_SIZE_SPARSE, 0, stream>>>(
        ptr, idx, op, labels.groups, groups, cols, nnz, invalid);
    CUDA_CHECK_LAST_ERROR(wide_aggr_kernel);
    if constexpr (MASK & AGGR_SQSUM) {
        finish_wide_squares<<<strided_grid(size, 256), 256, 0, stream>>>(
            op.data, op.out_sum, op.out_sqsum, size);
        CUDA_CHECK_LAST_ERROR(finish_wide_squares);
    }
    return !failed();
}

// CSC has one contiguous segment per gene. CSR uses the grouped minor axis.
template <typename T, typename IdxT, int MASK>
static inline void launch_sparse_aggr(
    bool is_csc, const IdxT* indptr, const IdxT* index, const T* data,
    double* out_sum, double* out_count, double* out_sqsum, const int* cats,
    const bool* mask, size_t n_cells, size_t n_genes, int n_groups,
    long long nnz, bool reset, cudaStream_t stream) {
    if (!n_genes || !n_groups) return;
    AggrOp<T, MASK> op{data, out_sum, out_count, out_sqsum};
    const size_t size = n_genes * n_groups;
    const MinorRows labels{is_csc ? nullptr : cats, mask, n_groups};
    const auto clear = [&]() {
        for (auto* plane : {out_sum, out_count, out_sqsum}) {
            if (plane)
                cuda_check(
                    cudaMemsetAsync(plane, 0, size * sizeof(double), stream),
                    "clear sparse output");
        }
    };
    if constexpr (MASK & AGGR_SUM) {
        if (!is_csc && n_cells && n_cells <= 2048 && n_genes <= 1024 &&
            (nnz <= 8192LL * std::max(n_groups, 2) ||
             (n_groups == 1 && sizeof(T) == sizeof(float))) &&
            n_groups <= 32 && nnz && nnz <= (1 << 17)) {
            if (reset) clear();
            launch_tiny_minor<true>(indptr, index, op, int(n_cells),
                                    int(n_genes), int(nnz), labels, stream);
            return;
        }
    }
    if constexpr (MASK == AGGR_SUM ||
                  MASK == (AGGR_SUM | AGGR_SQSUM | AGGR_COUNT)) {
        const bool fit = MASK == AGGR_SUM
                             ? (sizeof(T) == sizeof(float)
                                    ? n_cells <= (1u << 21)
                                    : n_cells < 4096 && size <= (1u << 19))
                             : (n_cells <= 65536 && nnz < (1 << 22));
        if (!is_csc && n_cells && fit &&
            !(MASK == AGGR_SUM && n_cells > 65536 &&
              size <= size_t(nnz) / 32) &&
            nnz >= 65536 && size <= (1u << 21) && size <= size_t(nnz) * 2) {
            // The direct path must inspect its status before returning.
            // Reject capture before recording a clear or a stack pointer.
            cudaStreamCaptureStatus capture;
            cuda_check(cudaStreamIsCapturing(stream, &capture),
                       "query sparse capture");
            nb_require(capture == cudaStreamCaptureStatusNone,
                       "sparse_aggr: direct reductions cannot run during "
                       "stream capture");
            if (reset) clear();
            if (try_direct_aggr(indptr, index, op, int(n_cells), int(n_genes),
                                nnz, labels, reset, stream))
                return;
        }
    }
    // Bound the row permutation to 8 MiB and the serial prefix to 8192
    // groups. Skip mostly empty outputs. A failed attempt uses the same
    // dispatch and output reset as any other sparse reduction.
    if constexpr (std::is_same_v<T, float> && (MASK & AGGR_SUM)) {
        const bool wide = size > (1u << 21);
        const bool high_occupancy =
            MASK == AGGR_SUM && nnz >= (1 << 20) && size <= size_t(nnz) / 32;
        if (!is_csc && n_cells && n_cells <= (1u << 21) && n_groups <= 8192 &&
            (wide || high_occupancy) && size <= INT_MAX &&
            size <= size_t(nnz)) {
            if (reset) clear();
            if (try_wide_aggr(indptr, index, op, (int)n_cells, (int)n_genes,
                              nnz, labels, reset, stream))
                return;
        }
    }
    const AggrMode mode =
        !nnz || !n_cells || (is_csc && MASK != AGGR_COUNT)
            ? AggrMode::general
            : aggr_mode(indptr, is_csc ? n_genes : n_cells, op, nnz, size,
                        n_genes, reset, index, labels, stream);
    if (reset) clear();
    if (!n_cells || !nnz) return;
    if (mode == AggrMode::grouped) {
        grouped_sum_kernel<<<n_groups, 1024, 0, stream>>>(
            indptr, index, data, out_sum, n_cells, n_genes, nnz, labels);
        CUDA_CHECK_LAST_ERROR(grouped_sum_kernel);
    } else if (mode != AggrMode::general) {
        constexpr bool counts = MASK & AGGR_COUNT;
        RmmScratchPool pool;
        PackedSum* low = nullptr;
        if ((MASK & AGGR_SQSUM) && mode == AggrMode::fixed) {
            low = counts ? reinterpret_cast<PackedSum*>(out_sqsum)
                         : pool.alloc<PackedSum>(size);
        }
        MinorSync guard{stream, low && !counts};
        if (guard.pending)
            cuda_check(
                cudaMemsetAsync(low, 0, size * sizeof(PackedSum), stream),
                "clear square remainders");
        sparse_exact_kernel<<<is_csc ? n_genes : n_cells, BLOCK_SIZE_SPARSE, 0,
                              stream>>>(indptr, index, op, cats, mask, n_cells,
                                        n_genes, n_groups, nnz, is_csc, low);
        CUDA_CHECK_LAST_ERROR(sparse_exact_kernel);
        if (low) {
            finish_squares<counts><<<strided_grid(size, 256), 256, 0, stream>>>(
                out_sqsum, out_count, low, size);
            CUDA_CHECK_LAST_ERROR(finish_squares);
            if (guard.pending) guard.finish();
        }
    } else if (is_csc) {
        // Replicate small histograms across lanes to avoid contention. Four
        // warps with 512 bins and three doubles per bin fit in 48 KiB.
        const int parts = MASK == AGGR_SUM && n_groups <= 32 ? CSC_SUM_TILE : 4;
        int slots = n_groups <= 512 ? n_groups : 0;
        int shift = 0;
        while (slots && slots < 32 && shift < 5) {
            slots *= 2;
            ++shift;
        }
        // FP64 sum tiles use three 32-bit words per group.
        const int scratch = parts == CSC_SUM_TILE && std::is_same_v<T, double>
                                ? std::max(slots, 48)
                                : slots;
        const size_t bytes =
            parts * csc_planes<MASK> * scratch * sizeof(double);
        csc_aggr_warp_kernel<T, IdxT, MASK>
            <<<strided_grid(n_genes, parts), parts * 32, bytes, stream>>>(
                indptr, index, data, out_sum, out_count, out_sqsum, cats, mask,
                n_cells, n_genes, n_groups, nnz, slots, shift);
        CUDA_CHECK_LAST_ERROR(csc_aggr_warp_kernel);
    } else {
        minor_reduce<IdxT, true>(indptr, index, op, (int)n_cells, (int)n_genes,
                                 nnz, stream, labels);
    }
}

template <typename T, int MASK>
static inline void launch_dense_aggr(bool is_fortran, const T* data,
                                     double* out_sum, double* out_count,
                                     double* out_sqsum, const int* cats,
                                     const bool* mask, size_t n_cells,
                                     size_t n_genes, cudaStream_t stream) {
    dim3 block(BLOCK_SIZE_DENSE);
    dim3 grid(strided_grid((long long)n_cells * n_genes, BLOCK_SIZE_DENSE));
    if (is_fortran) {
        dense_aggr_kernel_F<T, MASK><<<grid, block, 0, stream>>>(
            data, out_sum, out_count, out_sqsum, cats, mask, n_cells, n_genes);
        CUDA_CHECK_LAST_ERROR(dense_aggr_kernel_F);
    } else {
        dense_aggr_kernel_C<T, MASK><<<grid, block, 0, stream>>>(
            data, out_sum, out_count, out_sqsum, cats, mask, n_cells, n_genes);
        CUDA_CHECK_LAST_ERROR(dense_aggr_kernel_C);
    }
}

template <typename T, typename IdxT, typename OutIdxT>
static inline void launch_csr_to_coo(const IdxT* indptr, const IdxT* index,
                                     const T* data, OutIdxT* row, OutIdxT* col,
                                     double* ndata, const int* cats,
                                     const bool* mask, int n_cells,
                                     cudaStream_t stream) {
    dim3 grid((unsigned)n_cells);
    dim3 block(BLOCK_SIZE_SPARSE);
    csr_to_coo_kernel<T, IdxT, OutIdxT><<<grid, block, 0, stream>>>(
        indptr, index, data, row, col, ndata, cats, mask, n_cells);
    CUDA_CHECK_LAST_ERROR(csr_to_coo_kernel);
}

template <typename IdxT>
static inline void launch_sparse_var(const IdxT* indptr, const IdxT* index,
                                     double* data, const double* mean_data,
                                     double* n_cells, int dof, int n_groups,
                                     cudaStream_t stream) {
    dim3 grid((unsigned)n_groups);
    dim3 block(BLOCK_SIZE_SPARSE);
    sparse_var_kernel<IdxT><<<grid, block, 0, stream>>>(
        indptr, index, data, mean_data, n_cells, dof, n_groups);
    CUDA_CHECK_LAST_ERROR(sparse_var_kernel);
}

template <typename T, typename IdxT, typename Device>
void def_sparse_aggr(nb::module_& m) {
    m.def(
        "sparse_aggr",
        [owner = cupy_fields()](
            SparseArray<const IdxT, Device> indptr,
            SparseArray<const IdxT, Device> index,
            SparseArray<const T, Device> data,
            std::optional<SparseArray<double, Device>> out_sum,
            std::optional<SparseArray<double, Device>> out_count,
            std::optional<SparseArray<double, Device>> out_sqsum,
            SparseArray<const int, Device> cats,
            std::optional<SparseArray<const bool, Device>> mask, size_t n_cells,
            size_t n_genes, bool is_csc, bool reset, std::uintptr_t stream) {
            double* ps = out_sum ? out_sum->data() : nullptr;
            double* pc = out_count ? out_count->data() : nullptr;
            double* pq = out_sqsum ? out_sqsum->data() : nullptr;
            int active = (ps ? AGGR_SUM : 0) | (pc ? AGGR_COUNT : 0) |
                         (pq ? AGGR_SQSUM : 0);
            nb_require(n_cells <= INT_MAX && n_genes <= INT_MAX,
                       "sparse_aggr: dimensions exceed INT_MAX");
            int n_groups = -1;
            for (const auto* plane : {&out_sum, &out_count, &out_sqsum}) {
                if (!*plane) continue;
                nb_require((*plane)->ndim() == 2 &&
                               (*plane)->shape(0) <= INT_MAX &&
                               (*plane)->shape(1) == n_genes,
                           "sparse_aggr: outputs must be (n_groups, n_genes)");
                const int g = (int)(*plane)->shape(0);
                nb_require(n_groups < 0 || g == n_groups,
                           "sparse_aggr: outputs must have the same shape");
                n_groups = g;
            }
            // Initialization clears the outputs, and the grouped kernel
            // relies on row labels and indices remaining immutable.
            const size_t bytes = size_t(n_groups) * n_genes * sizeof(double);
            nb_require(!minor_overlap(ps, bytes, pc, bytes) &&
                           !minor_overlap(ps, bytes, pq, bytes) &&
                           !minor_overlap(pc, bytes, pq, bytes),
                       "sparse_aggr: output planes must not overlap");
            for (double* out : {ps, pc, pq}) {
                if (!out) continue;
                const auto aliases = [&](const auto& a) {
                    return minor_overlap(out, bytes, a.data(), a.nbytes());
                };
                nb_require(
                    !aliases(indptr) && !aliases(index) && !aliases(data) &&
                        !aliases(cats) && (!mask || !aliases(*mask)),
                    "sparse_aggr: input and output buffers must not overlap");
            }
            require_csr_arrays("sparse_aggr", indptr, index, data);
            nb_require(indptr.size() == (is_csc ? n_genes : n_cells) + 1,
                       "sparse_aggr: inconsistent indptr length");
            nb_require(
                cats.ndim() == 1 && cats.size() == n_cells &&
                    (!mask || (mask->ndim() == 1 && mask->size() == n_cells)),
                "sparse_aggr: cats and mask must have n_cells entries");
            if (n_groups == 0 || !n_genes) return;
            if (owner && (stream == 0 || stream == uintptr_t(cudaStreamLegacy)))
                owner->wait_for_producer();
#define LAUNCH(M)                                                     \
    launch_sparse_aggr<T, IdxT, M>(                                   \
        is_csc, indptr.data(), index.data(), data.data(), ps, pc, pq, \
        cats.data(), mask ? mask->data() : nullptr, n_cells, n_genes, \
        n_groups, (long long)data.shape(0), reset, (cudaStream_t)stream)
            AGGR_DISPATCH_MASK(active, LAUNCH);
#undef LAUNCH
        },
        "indptr"_a.noconvert(), "index"_a.noconvert(), "data"_a.noconvert(),
        nb::kw_only(), "out_sum"_a.noconvert() = nb::none(),
        "out_count"_a.noconvert() = nb::none(),
        "out_sqsum"_a.noconvert() = nb::none(), "cats"_a, "mask"_a, "n_cells"_a,
        "n_genes"_a, "is_csc"_a, "reset"_a = false, "stream"_a = 0);
}

template <typename T, typename DataContig, typename Device>
void def_dense_aggr(nb::module_& m) {
    m.def(
        "dense_aggr",
        [](gpu_array_contig<const T, Device, DataContig> data,
           std::optional<gpu_array_c<double, Device>> out_sum,
           std::optional<gpu_array_c<double, Device>> out_count,
           std::optional<gpu_array_c<double, Device>> out_sqsum,
           gpu_array_c<const int, Device> cats,
           gpu_array_c<const bool, Device> mask, size_t n_cells, size_t n_genes,
           bool is_fortran, std::uintptr_t stream) {
            double* ps = out_sum ? out_sum->data() : nullptr;
            double* pc = out_count ? out_count->data() : nullptr;
            double* pq = out_sqsum ? out_sqsum->data() : nullptr;
            int active = (ps ? AGGR_SUM : 0) | (pc ? AGGR_COUNT : 0) |
                         (pq ? AGGR_SQSUM : 0);
            constexpr bool is_f = std::is_same_v<DataContig, nb::f_contig>;
#define LAUNCH(M)                                                       \
    launch_dense_aggr<T, M>(is_f, data.data(), ps, pc, pq, cats.data(), \
                            mask.data(), n_cells, n_genes,              \
                            (cudaStream_t)stream)
            AGGR_DISPATCH_MASK(active, LAUNCH);
#undef LAUNCH
        },
        "data"_a, nb::kw_only(), "out_sum"_a = nb::none(),
        "out_count"_a = nb::none(), "out_sqsum"_a = nb::none(), "cats"_a,
        "mask"_a, "n_cells"_a, "n_genes"_a, "is_fortran"_a, "stream"_a = 0);
}

template <typename T, typename IdxT, typename OutIdxT, typename Device>
void def_csr_to_coo(nb::module_& m) {
    m.def(
        "csr_to_coo",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<const T, Device> data,
           gpu_array_c<OutIdxT, Device> out_row,
           gpu_array_c<OutIdxT, Device> out_col,
           gpu_array_c<double, Device> out_data,
           gpu_array_c<const int, Device> cats,
           gpu_array_c<const bool, Device> mask, int n_cells,
           std::uintptr_t stream) {
            launch_csr_to_coo<T, IdxT, OutIdxT>(
                indptr.data(), index.data(), data.data(), out_row.data(),
                out_col.data(), out_data.data(), cats.data(), mask.data(),
                n_cells, (cudaStream_t)stream);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(), "out_row"_a,
        "out_col"_a, "out_data"_a, "cats"_a, "mask"_a, "n_cells"_a,
        "stream"_a = 0);
}

template <typename IdxT, typename Device>
void def_sparse_var(nb::module_& m) {
    m.def(
        "sparse_var",
        [](gpu_array_c<const IdxT, Device> indptr,
           gpu_array_c<const IdxT, Device> index,
           gpu_array_c<double, Device> data,
           gpu_array_c<const double, Device> means,
           gpu_array_c<double, Device> n_cells, int dof, int n_groups,
           std::uintptr_t stream) {
            launch_sparse_var<IdxT>(indptr.data(), index.data(), data.data(),
                                    means.data(), n_cells.data(), dof, n_groups,
                                    (cudaStream_t)stream);
        },
        "indptr"_a, "index"_a, "data"_a, nb::kw_only(), "means"_a, "n_cells"_a,
        "dof"_a, "n_groups"_a, "stream"_a = 0);
}

template <typename Device>
void register_bindings(nb::module_& m) {
    def_sparse_aggr<float, int, Device>(m);
    def_sparse_aggr<float, long long, Device>(m);
    def_sparse_aggr<double, int, Device>(m);
    def_sparse_aggr<double, long long, Device>(m);

    // F-order must come before C-order for proper dispatch
    def_dense_aggr<float, nb::f_contig, Device>(m);
    def_dense_aggr<float, nb::c_contig, Device>(m);
    def_dense_aggr<double, nb::f_contig, Device>(m);
    def_dense_aggr<double, nb::c_contig, Device>(m);

    def_csr_to_coo<float, int, int, Device>(m);
    def_csr_to_coo<float, long long, long long, Device>(m);
    def_csr_to_coo<double, int, int, Device>(m);
    def_csr_to_coo<double, long long, long long, Device>(m);

    def_sparse_var<int, Device>(m);
    def_sparse_var<long long, Device>(m);
}

NB_MODULE(_aggr_cuda, m) {
    REGISTER_GPU_BINDINGS(register_bindings, m);
    register_scratch_allocator(m);
}

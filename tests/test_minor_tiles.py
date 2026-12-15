"""Cross-tile sparse reductions checked against stored entries, including duplicates."""

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest

from rapids_singlecell._cuda import _aggr_cuda, _ligrec_cuda, _mean_var_cuda, _nanmean_cuda, _qc_cuda

# Two uint32 planes need more than 228 KiB, even on large shared-memory devices.
N_ROWS, N_COLS = 1025, 31_997


def _csr(index_dtype=np.int32, *, unsorted=True):
    rng = np.random.default_rng(792)
    # Leave row 17 empty and use a partial warp at the end of each nonempty row.
    indices = rng.integers(5, N_COLS - 1, (N_ROWS - 1, 641), dtype=index_dtype)
    indptr = np.arange(N_ROWS, dtype=index_dtype) * indices.shape[1]
    indptr = np.insert(indptr, 17, indptr[17])
    indices.sort(axis=1)
    indices[:, :6] = [0, 0, 1, 2, 3, 4]
    indices[:, -1] = N_COLS - 1
    if unsorted:
        # Lane 4 reaches the last tile. Lane 5 still belongs to the first tile
        # and must be visited exactly once, including when order is unknown.
        indices[::7, [4, -1]] = N_COLS - 1, 3
    data = rng.integers(-3, 5, size=indices.shape).astype(np.float32)
    data[:, :6] = [2, -1, -3, 0, 4, 5]
    return indptr, indices.ravel(), data.ravel()


@pytest.mark.parametrize(
    ("index_dtype", "unsorted", "assume_unsorted"),
    [(np.int32, False, False), (np.int64, True, False), (np.int32, True, True)],
)
def test_mean_var_minor(index_dtype, unsorted, assume_unsorted):
    ptr, idx, data = _csr(index_dtype, unsorted=unsorted)
    plan = _mean_var_cuda.tile_plan(data.size, N_ROWS, N_COLS)
    assert plan["use_tiled"] and plan["n_tiles"] > 1
    sums, squares = cp.zeros(N_COLS), cp.zeros(N_COLS)
    _mean_var_cuda.mean_var_minor_tiled(
        cp.asarray(ptr),
        cp.asarray(idx),
        cp.asarray(data),
        sums,
        squares,
        major=N_ROWS,
        minor=N_COLS,
        nnz=data.size,
        assume_unsorted=assume_unsorted,
    )
    np.testing.assert_array_equal(sums.get(), np.bincount(idx, data, minlength=N_COLS))
    np.testing.assert_array_equal(squares.get(), np.bincount(idx, data**2, minlength=N_COLS))


def test_packed_tiled_mean_var_skips_only_invalid_column():
    ptr, idx, data = _csr(np.int64)
    # Keep the packed path active. An invalid column must not hide valid
    # entries from earlier or later tiles in the remainder of this row.
    data = np.abs(data)
    idx[2] = np.iinfo(np.int64).max
    plan = _mean_var_cuda.tile_plan(data.size, N_ROWS, N_COLS)
    assert plan["use_tiled"] and plan["n_tiles"] > 1
    sums, squares = cp.zeros(N_COLS), cp.zeros(N_COLS)
    _mean_var_cuda.mean_var_minor_tiled(
        cp.asarray(ptr), cp.asarray(idx), cp.asarray(data), sums, squares, major=N_ROWS, minor=N_COLS, nnz=data.size
    )
    valid = idx < N_COLS
    for out, weights in ((sums, data), (squares, data**2)):
        np.testing.assert_array_equal(out.get(), np.bincount(idx[valid], weights[valid], minlength=N_COLS))


def test_nanmean_minor_mask():
    ptr, idx, data = _csr(np.int64)
    data[::11] = np.nan
    mask = np.arange(N_COLS) % 3 != 0
    sums, nans = cp.zeros(N_COLS), cp.zeros(N_COLS, cp.int32)
    _nanmean_cuda.nan_mean_minor_tiled(
        cp.asarray(ptr),
        cp.asarray(idx),
        cp.asarray(data),
        means=sums,
        nans=nans,
        mask=cp.asarray(mask),
        major=N_ROWS,
        minor=N_COLS,
        nnz=data.size,
    )
    expected = np.bincount(idx, np.nan_to_num(data), minlength=N_COLS)
    expected_nans = np.bincount(idx[np.isnan(data)], minlength=N_COLS)
    np.testing.assert_array_equal(sums.get(), expected * mask)
    np.testing.assert_array_equal(nans.get(), expected_nans * mask)


def test_qc_counts():
    ptr, idx, data = _csr()
    csr = cp.asarray(ptr), cp.asarray(idx), cp.asarray(data)
    sums, counts = cp.zeros(N_COLS, cp.float32), cp.zeros(N_COLS, cp.int32)
    cell_sums, cell_counts = cp.zeros(N_ROWS, cp.float32), cp.zeros(N_ROWS, cp.int32)
    _qc_cuda.sparse_qc_csr(
        *csr,
        sums_cells=cell_sums,
        cell_ex=cell_counts,
        sums_genes=sums,
        gene_ex=counts,
        n_cells=N_ROWS,
    )
    rows = np.repeat(np.arange(N_ROWS), np.diff(ptr))
    expected = np.bincount(idx, data, minlength=N_COLS)
    np.testing.assert_array_equal(cell_sums.get(), np.bincount(rows, data))
    np.testing.assert_array_equal(cell_counts.get(), np.bincount(rows, data != 0))
    np.testing.assert_array_equal(sums.get(), expected)
    np.testing.assert_array_equal(counts.get(), np.bincount(idx, data != 0, minlength=N_COLS))

    # Column 1 is entirely negative. Filtering counts must preserve its sum.
    sums.fill(0)
    counts.fill(0)
    _qc_cuda.sparse_qc_genes(*csr, sums_genes=sums, gene_ex=counts, positive_only=True)
    np.testing.assert_array_equal(sums.get(), expected)
    np.testing.assert_array_equal(counts.get(), np.bincount(idx, data > 0, minlength=N_COLS))


@pytest.mark.parametrize("assume_unsorted", [False, True])
def test_sparse_aggr_masked_rows(assume_unsorted):
    ptr, idx, data = _csr()
    cats = np.arange(N_ROWS, dtype=np.int32) % 3
    mask = np.arange(N_ROWS) % 5 != 0
    shape = (4, N_COLS)  # Include an empty group.
    sums, counts, squares = (cp.zeros(shape) for _ in range(3))
    _aggr_cuda.sparse_aggr(
        cp.asarray(ptr),
        cp.asarray(idx),
        cp.asarray(data),
        out_sum=sums,
        out_count=counts,
        out_sqsum=squares,
        cats=cp.asarray(cats),
        mask=cp.asarray(mask),
        n_cells=N_ROWS,
        n_genes=N_COLS,
        is_csc=False,
        assume_unsorted=assume_unsorted,
    )
    rows = np.repeat(np.arange(N_ROWS), np.diff(ptr))
    active = mask[rows]
    keys = cats[rows[active]] * N_COLS + idx[active]
    for out, weights in ((sums, data), (counts, data != 0), (squares, data**2)):
        expected = np.bincount(keys, weights[active], minlength=out.size).reshape(shape)
        np.testing.assert_array_equal(out.get(), expected)


@pytest.mark.parametrize("args", [(-1, 1, 1, 16), (0, 0, 1, 16), (0, 1, 0, 16), (0, 1, 1, 0)])
def test_invalid_tile_plan(args):
    with pytest.raises(ValueError, match="tile_plan"):
        _mean_var_cuda.tile_plan(*args)


@pytest.mark.parametrize("shape", [(3,), (2, 4), (1, 3), (0, 3)])
def test_aggr_rejects_mismatched_outputs(shape):
    with pytest.raises(ValueError, match="sparse_aggr"):
        _aggr_cuda.sparse_aggr(
            cp.array([0, 1], cp.int32),
            cp.array([1], cp.int32),
            cp.ones(1),
            out_sum=cp.zeros(shape),
            out_count=cp.zeros((2, 3)),
            cats=cp.zeros(1, cp.int32),
            mask=cp.ones(1, cp.bool_),
            n_cells=1,
            n_genes=3,
            is_csc=False,
        )


def test_grouped_positive_sums_on_nondefault_stream():
    ptr, idx, data = _csr()
    clusters = np.arange(N_ROWS, dtype=np.int32) % 4
    clusters[::3] = -1
    clusters[clusters == 2] = 0  # empty group between two nonempty ones
    with cp.cuda.Stream(non_blocking=True) as stream:
        csr = cp.asarray(ptr), cp.asarray(idx), cp.asarray(data)
        args = {"clusters": cp.asarray(clusters), "rows": N_ROWS, "ncls": 4, "stream": stream.ptr}
        sums = cp.zeros((N_COLS, 4), cp.float32)
        counts = cp.zeros((N_COLS, 4), cp.int32)
        g = cp.zeros_like(sums)
        _ligrec_cuda.sum_count_sparse(*csr, sum=sums, count=counts, **args)
        _ligrec_cuda.mean_sparse(*csr, g=g, **args)
        np.testing.assert_array_equal(g.get(), sums.get())
        labels = np.repeat(clusters, np.diff(ptr))
        active = (labels >= 0) & (data > 0)
        keys = idx[active] * 4 + labels[active]
        for out, weights in ((sums, data[active]), (counts, None)):
            expected = np.bincount(keys, weights, minlength=out.size)
            np.testing.assert_array_equal(out.get().ravel(), expected)


def test_minor_vectors_must_match():
    ptr = cp.array([0, 1], cp.int32)
    idx = cp.zeros(1, cp.int32)
    data = cp.ones(1)
    dims = {"major": 1, "minor": 2, "nnz": 1}
    with pytest.raises(ValueError, match="mean_var"):
        _mean_var_cuda.mean_var_minor_tiled(ptr, idx, data, cp.zeros(1), cp.zeros(1), **dims)
    with pytest.raises(ValueError, match="nanmean"):
        _nanmean_cuda.nan_mean_minor_tiled(
            ptr, idx, data, means=cp.zeros(2), nans=cp.zeros(2, cp.int32), mask=cp.ones(1, cp.bool_), **dims
        )
    with pytest.raises(TypeError):
        _mean_var_cuda.mean_var_minor_tiled(ptr, idx, data, cp.zeros(4)[::2], cp.zeros(2), **dims)


@pytest.mark.parametrize("is_csc", [False, True])
def test_skip_overflowing_segment_before_lane_offset(is_csc):
    # The second segment starts at INT64_MAX. Adding a thread offset to
    # that value before validating the bounds would wrap to a negative index.
    ptr = cp.array([0, np.iinfo(np.int64).max, 0, 1], cp.int64)
    idx = cp.array([2], cp.int64)
    data = cp.array([7.0])
    sums = cp.zeros((1, 3))
    _aggr_cuda.sparse_aggr(
        ptr,
        idx,
        data,
        out_sum=sums,
        cats=cp.zeros(3, cp.int32),
        mask=cp.ones(3, cp.bool_),
        n_cells=3,
        n_genes=3,
        is_csc=is_csc,
    )
    np.testing.assert_array_equal(sums.get(), [[0.0, 0.0, 7.0]])


@pytest.fixture(scope="module", params=[False, True], ids=["sorted", "unsorted"])
def fractional_csr(request):
    ptr, idx, _ = _csr(unsorted=request.param)
    # Integer test inputs would hide differences in the order of addition.
    data = np.random.default_rng(42).standard_normal(idx.size)
    return ptr, idx, data


def _repeat(run):
    """Check all output bits on repeated calls and return the first result for the reference check."""
    first = tuple(out.get() for out in run())
    for _ in range(2):
        for expected, out in zip(first, run(), strict=True):
            np.testing.assert_array_equal(out.get().view(np.uint8), expected.view(np.uint8))
    return first


def test_mean_var_repeatable(fractional_csr):
    _, idx, data = fractional_csr
    csr = tuple(map(cp.asarray, fractional_csr))

    def run():
        sums, squares = cp.zeros(N_COLS), cp.zeros(N_COLS)
        _mean_var_cuda.mean_var_minor_tiled(*csr, sums, squares, major=N_ROWS, minor=N_COLS, nnz=data.size)
        return sums, squares

    sums, squares = _repeat(run)
    np.testing.assert_allclose(sums, np.bincount(idx, data, minlength=N_COLS), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(squares, np.bincount(idx, data**2, minlength=N_COLS), rtol=1e-12)


def test_nanmean_repeatable(fractional_csr):
    ptr, idx, values = fractional_csr
    data = values.copy()
    data[::11] = np.nan
    csr = cp.asarray(ptr), cp.asarray(idx), cp.asarray(data)
    mask = np.arange(N_COLS) % 3 != 1
    gpu_mask = cp.asarray(mask)

    def run():
        sums, nans = cp.zeros(N_COLS), cp.zeros(N_COLS, cp.int32)
        _nanmean_cuda.nan_mean_minor_tiled(
            *csr, means=sums, nans=nans, mask=gpu_mask, major=N_ROWS, minor=N_COLS, nnz=data.size
        )
        return sums, nans

    sums, nans = _repeat(run)
    expected = np.bincount(idx, np.nan_to_num(data), minlength=N_COLS)
    np.testing.assert_allclose(sums, expected * mask, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(nans, np.bincount(idx[np.isnan(data)], minlength=N_COLS) * mask)


def test_qc_repeatable(fractional_csr):
    ptr, idx, values = fractional_csr
    data = values.astype(np.float32)
    csr = cp.asarray(ptr), cp.asarray(idx), cp.asarray(data)

    def run():
        sums, counts = cp.zeros(N_COLS, cp.float32), cp.zeros(N_COLS, cp.int32)
        _qc_cuda.sparse_qc_genes(*csr, sums_genes=sums, gene_ex=counts)
        return sums, counts

    sums, counts = _repeat(run)
    np.testing.assert_allclose(sums, np.bincount(idx, data, minlength=N_COLS), rtol=2e-6, atol=2e-5)
    np.testing.assert_array_equal(counts, np.bincount(idx, data != 0, minlength=N_COLS))


@pytest.mark.parametrize(("is_csc", "n_groups"), [(False, 3), (True, 3), (True, 17), (True, 513)])
def test_sparse_aggr_repeatable(fractional_csr, is_csc, n_groups):
    ptr, idx, data = fractional_csr
    compressed = tuple(map(cp.asarray, fractional_csr))
    # Interpret the same compressed arrays as CSC of the transpose.
    major = np.repeat(np.arange(N_ROWS), np.diff(ptr))
    rows, cols = (idx, major) if is_csc else (major, idx)
    n_cells, n_genes = (N_COLS, N_ROWS) if is_csc else (N_ROWS, N_COLS)
    cats = np.arange(n_cells, dtype=np.int32) % n_groups
    if is_csc:
        # Exercise repeated group codes in a warp with and without shared bins.
        cats[::3] = 0
    mask = np.arange(n_cells) % 7 != 0
    gpu_cats, gpu_mask = cp.asarray(cats), cp.asarray(mask)

    def run():
        sums, counts, squares = (cp.zeros((n_groups, n_genes)) for _ in range(3))
        _aggr_cuda.sparse_aggr(
            *compressed,
            out_sum=sums,
            out_count=counts,
            out_sqsum=squares,
            cats=gpu_cats,
            mask=gpu_mask,
            n_cells=n_cells,
            n_genes=n_genes,
            is_csc=is_csc,
        )
        return sums, counts, squares

    active = mask[rows]
    keys = cats[rows[active]] * n_genes + cols[active]
    for out, weights in zip(_repeat(run), (data, data != 0, data**2), strict=True):
        expected = np.bincount(keys, weights[active], minlength=out.size)
        np.testing.assert_allclose(out.ravel(), expected, rtol=1e-12, atol=1e-12)


def test_ligrec_repeatable(fractional_csr):
    ptr, idx, values = fractional_csr
    data = values.astype(np.float32)
    csr = cp.asarray(ptr), cp.asarray(idx), cp.asarray(data)
    clusters = np.arange(N_ROWS, dtype=np.int32) % 3
    gpu_clusters = cp.asarray(clusters)

    def run():
        sums = cp.zeros((N_COLS, 3), cp.float32)
        counts = cp.zeros((N_COLS, 3), cp.int32)
        g = cp.zeros_like(sums)
        _ligrec_cuda.sum_count_sparse(*csr, clusters=gpu_clusters, sum=sums, count=counts, rows=N_ROWS, ncls=3)
        _ligrec_cuda.mean_sparse(*csr, clusters=gpu_clusters, g=g, rows=N_ROWS, ncls=3)
        return sums, counts, g

    sums, counts, g = _repeat(run)
    positive = data > 0
    keys = (idx * 3 + np.repeat(clusters, np.diff(ptr)))[positive]
    expected = np.bincount(keys, data[positive], minlength=sums.size)
    for result in (sums, g):
        np.testing.assert_allclose(result.ravel(), expected, rtol=2e-6)
    np.testing.assert_array_equal(counts.ravel(), np.bincount(keys, minlength=counts.size))


@pytest.mark.parametrize(
    "values",
    [
        [0.75, 0.75, 0.625, 0.875],  # fraction carries in both accumulators
        [65535.0, 65535.0],  # square subtotal exceeds one packed word
        [2.0**-70, 2.0**-75],  # smaller than one unit of the binary fraction
        [0.25, 2.0**-33],  # only the square is too small
        [100_000.0, 0.125],  # a single value exceeds the fast path range
        [-1.25, 0.5, 0.75],
    ],
)
def test_partial_results_never_leak_into_fallback(values):
    data = cp.asarray(values)
    idx = cp.zeros(len(values), cp.int64)
    ptr = cp.arange(len(values) + 1, dtype=cp.int64)

    def run():
        sums, squares = cp.zeros(1), cp.zeros(1)
        _mean_var_cuda.mean_var_minor_tiled(ptr, idx, data, sums, squares, major=data.size, minor=1, nnz=data.size)
        return sums, squares

    total, squared = _repeat(run)
    np.testing.assert_array_equal(total, [sum(values)])
    np.testing.assert_array_equal(squared, [sum(x * x for x in values)])


def test_packed_grouped_fractional_tiled():
    # Keep every entry representable, so both global carries and shared
    # subtotals are exercised even with an unstable group permutation.
    ptr, idx, raw = _csr()
    values = (raw.astype(np.float64) + 4) / 8
    groups = np.arange(N_ROWS, dtype=np.int32) % 3
    keys = np.repeat(groups, np.diff(ptr)) * N_COLS + idx
    csr = tuple(map(cp.asarray, (ptr, idx, values)))
    cats, mask = cp.asarray(groups), cp.ones(N_ROWS, cp.bool_)

    def run():
        sums, counts, squares = (cp.zeros((3, N_COLS)) for _ in range(3))
        _aggr_cuda.sparse_aggr(
            *csr,
            out_sum=sums,
            out_count=counts,
            out_sqsum=squares,
            cats=cats,
            mask=mask,
            n_cells=N_ROWS,
            n_genes=N_COLS,
            is_csc=False,
        )
        return sums, counts, squares

    for out, weights in zip(_repeat(run), (values, values != 0, values**2), strict=True):
        np.testing.assert_array_equal(out.ravel(), np.bincount(keys, weights, minlength=out.size))


def test_ordered_reduction_chunk_tail():
    # Columns cross the fixed chunk boundary. The last chunk has
    # fewer entries than a warp and must accumulate into existing outputs.
    n = 2**22 + 7
    idx = cp.arange(n, dtype=cp.int32) % 1024
    data = cp.full(n, -0.5, cp.float32)

    def run():
        sums, squares = cp.ones(1024), cp.ones(1024)
        _mean_var_cuda.mean_var_minor(idx, data, sums, squares, nnz=n)
        return sums, squares

    counts = np.full(1024, n // 1024)
    counts[: n % 1024] += 1
    total, squared = _repeat(run)
    np.testing.assert_array_equal(total, 1 - counts / 2)
    np.testing.assert_array_equal(squared, 1 + counts / 4)


def test_ordered_grouped_masked_chunk_tail():
    chunk, width = 2**22, 1024
    # Each full row fills all columns once. The last continues into the
    # next chunk, followed by a gap of empty rows, a masked row and an active row.
    full_rows, empty_rows = chunk // width, 65
    ptr = np.arange(full_rows + empty_rows + 3, dtype=np.int32) * width
    ptr[full_rows:-2] = chunk + 3
    ptr[-2:] = [chunk + 5, chunk + 7]
    rows = np.arange(ptr.size - 1, dtype=np.int32)
    cats, mask = rows % 2, rows % 4 != 1
    idx = cp.arange(chunk + 7, dtype=cp.int32) % width
    data = cp.full(idx.size, -0.5, cp.float32)
    sums, counts, squares = (cp.zeros((2, width)) for _ in range(3))
    _aggr_cuda.sparse_aggr(
        cp.asarray(ptr),
        idx,
        data,
        out_sum=sums,
        out_count=counts,
        out_sqsum=squares,
        cats=cp.asarray(cats),
        mask=cp.asarray(mask),
        n_cells=rows.size,
        n_genes=width,
        is_csc=False,
    )
    expected = np.zeros((2, width))
    expected[:] = np.bincount(cats[:full_rows][mask[:full_rows]])[:, None]
    expected[1, :3] += 1
    expected[0, 5:7] += 1
    np.testing.assert_array_equal(counts.get(), expected)
    np.testing.assert_array_equal(sums.get(), -expected / 2)
    np.testing.assert_array_equal(squares.get(), expected / 4)

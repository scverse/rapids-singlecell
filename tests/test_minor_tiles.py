"""Cross-tile sparse reductions checked against stored entries, including duplicates."""

from __future__ import annotations

from contextlib import nullcontext

import cupy as cp
import numpy as np
import pytest

from rapids_singlecell._cuda import _aggr_cuda, _ligrec_cuda, _mean_var_cuda, _nanmean_cuda, _qc_cuda, _qc_dask_cuda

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


def _repeat(run):
    """Check all output bits on repeated calls and return the first result for the reference check."""
    first = tuple(out.get() for out in run())
    for _ in range(2):
        for expected, out in zip(first, run(), strict=True):
            np.testing.assert_array_equal(out.get().view(np.uint8), expected.view(np.uint8))
    return first


def _mean_var(csr, *, n_cols=N_COLS):
    ptr, idx, data = map(cp.asarray, csr)

    def run():
        sums, squares = cp.zeros(n_cols), cp.zeros(n_cols)
        _mean_var_cuda.mean_var_minor(idx, data, sums, squares, indptr=ptr, nnz=data.size)
        return sums, squares

    return _repeat(run)


def _check_nanmean(csr, mask, *, tol=0):
    ptr, idx, values = csr
    data = values.copy()
    data[::11] = np.nan
    offsets, indices, gpu_data, gpu_mask = map(cp.asarray, (ptr, idx, data, mask))

    def run():
        sums, nans = cp.zeros(N_COLS), cp.zeros(N_COLS, cp.int32)
        _nanmean_cuda.nan_mean_minor(
            indices, gpu_data, indptr=offsets, means=sums, nans=nans, mask=gpu_mask, nnz=data.size
        )
        return sums, nans

    sums, nans = _repeat(run)
    expected = np.bincount(idx, np.nan_to_num(data), minlength=N_COLS)
    np.testing.assert_allclose(sums, expected * mask, rtol=tol, atol=tol)
    np.testing.assert_array_equal(nans, np.bincount(idx[np.isnan(data)], minlength=N_COLS) * mask)


def _qc_genes(csr, *, positive_only=False):
    ptr, idx, data = map(cp.asarray, csr)

    def run():
        sums, counts = cp.zeros(N_COLS, cp.float32), cp.zeros(N_COLS, cp.int32)
        _qc_dask_cuda.sparse_qc_csr_genes(
            idx, data, indptr=ptr, nnz=data.size, sums_genes=sums, gene_ex=counts, positive_only=positive_only
        )
        return sums, counts

    return _repeat(run)


def _aggregate(compressed, cats, mask, *, n_groups, n_genes=N_COLS, is_csc=False):
    arrays = tuple(map(cp.asarray, compressed))
    cats, mask = cp.asarray(cats), cp.asarray(mask)

    def run():
        sums, counts, squares = (cp.zeros((n_groups, n_genes)) for _ in range(3))
        _aggr_cuda.sparse_aggr(
            *arrays,
            out_sum=sums,
            out_count=counts,
            out_sqsum=squares,
            cats=cats,
            mask=mask,
            n_cells=cats.size,
            n_genes=n_genes,
            is_csc=is_csc,
        )
        return sums, counts, squares

    return _repeat(run)


def _check_ligrec(csr, clusters, *, ncls, stream=0, rtol=0):
    ptr, idx, data = csr
    arrays = tuple(map(cp.asarray, csr))
    args = {"clusters": cp.asarray(clusters), "rows": clusters.size, "ncls": ncls, "stream": stream}

    def run():
        sums, counts = cp.zeros((N_COLS, ncls), cp.float32), cp.zeros((N_COLS, ncls), cp.int32)
        g = cp.zeros_like(sums)
        _ligrec_cuda.sum_count_sparse(*arrays, sum=sums, count=counts, **args)
        _ligrec_cuda.mean_sparse(*arrays, g=g, **args)
        return sums, counts, g

    sums, counts, g = _repeat(run)
    labels = np.repeat(clusters, np.diff(ptr))
    active = (labels >= 0) & (data > 0)
    keys = idx[active] * ncls + labels[active]
    np.testing.assert_array_equal(g, sums)
    np.testing.assert_allclose(sums.ravel(), np.bincount(keys, data[active], minlength=sums.size), rtol=rtol)
    np.testing.assert_array_equal(counts.ravel(), np.bincount(keys, minlength=counts.size))


@pytest.mark.parametrize(("index_dtype", "unsorted"), [(np.int32, False), (np.int64, True), (np.int32, True)])
def test_mean_var_minor(index_dtype, unsorted):
    ptr, idx, data = _csr(index_dtype, unsorted=unsorted)
    plan = _mean_var_cuda.tile_plan(data.size, N_ROWS, N_COLS)
    assert plan["use_tiled"] and plan["n_tiles"] > 1
    sums, squares = _mean_var((ptr, idx, data))
    np.testing.assert_array_equal(sums, np.bincount(idx, data, minlength=N_COLS))
    np.testing.assert_array_equal(squares, np.bincount(idx, data**2, minlength=N_COLS))


def test_packed_tiled_mean_var_skips_only_invalid_column():
    ptr, idx, data = _csr(np.int64)
    # Keep the packed path active. An invalid column must not hide valid
    # entries from earlier or later tiles in the remainder of this row.
    data = np.abs(data)
    idx[2] = np.iinfo(np.int64).max
    plan = _mean_var_cuda.tile_plan(data.size, N_ROWS, N_COLS)
    assert plan["use_tiled"] and plan["n_tiles"] > 1
    sums, squares = _mean_var((ptr, idx, data))
    valid = idx < N_COLS
    for out, weights in ((sums, data), (squares, data**2)):
        np.testing.assert_array_equal(out, np.bincount(idx[valid], weights[valid], minlength=N_COLS))


def test_nanmean_minor_mask():
    _check_nanmean(_csr(np.int64), np.arange(N_COLS) % 3 != 0)


def test_qc_counts():
    ptr, idx, data = _csr()
    csr = tuple(map(cp.asarray, (ptr, idx, data)))
    sums, counts = cp.zeros(N_COLS, cp.float32), cp.zeros(N_COLS, cp.int32)
    cell_sums, cell_counts = cp.zeros(N_ROWS, cp.float32), cp.zeros(N_ROWS, cp.int32)
    _qc_cuda.sparse_qc_csr(
        *csr, sums_cells=cell_sums, cell_ex=cell_counts, sums_genes=sums, gene_ex=counts, n_cells=N_ROWS
    )
    rows = np.repeat(np.arange(N_ROWS), np.diff(ptr))
    expected = np.bincount(idx, data, minlength=N_COLS)
    np.testing.assert_array_equal(cell_sums.get(), np.bincount(rows, data))
    np.testing.assert_array_equal(cell_counts.get(), np.bincount(rows, data != 0))
    np.testing.assert_array_equal(sums.get(), expected)
    np.testing.assert_array_equal(counts.get(), np.bincount(idx, data != 0, minlength=N_COLS))

    # Column 1 is entirely negative. Filtering counts must preserve its sum.
    sums, counts = _qc_genes(csr, positive_only=True)
    np.testing.assert_array_equal(sums, expected)
    np.testing.assert_array_equal(counts, np.bincount(idx, data > 0, minlength=N_COLS))


@pytest.mark.parametrize(("index_dtype", "reset"), [(np.int32, False), (np.int64, True)])
def test_tiny_minor_tiles(index_dtype, reset):
    # A partial final load and a one-column tile. Only column 512 needs
    # floating-point replay. Other tiles accumulate signed counts directly.
    rows, cols, groups, width = 65, 513, 3, 125
    ptr = np.arange(rows + 1, dtype=index_dtype) * width
    rng = np.random.default_rng(792)
    idx = rng.integers(cols - 1, size=(rows, width), dtype=index_dtype)
    values = rng.integers(-3, 5, size=idx.shape).astype(np.float32)
    idx[:, :7] = [512, 511, -1, 0, np.iinfo(index_dtype).max, 511, 512]
    values[:, :7] = [0.125, -127, 99, 0, 99, 127, 128]
    idx, values = idx.ravel(), values.ravel()
    valid = (idx >= 0) & (idx < cols)
    cats = np.arange(rows, dtype=np.int32) % groups
    cats[::7] = -1
    mask = np.arange(rows) % 4 != 0
    csr = tuple(map(cp.asarray, (ptr, idx, values)))
    codes, keep = cp.asarray(cats), cp.asarray(mask)

    def run():
        sums, counts = cp.zeros(cols, cp.float32), cp.zeros(cols, cp.int32)
        row_sums, row_counts = cp.empty(rows, cp.float32), cp.empty(rows, cp.int32)
        _qc_cuda.sparse_qc_csr(
            *csr, sums_cells=row_sums, cell_ex=row_counts, sums_genes=sums, gene_ex=counts, n_cells=rows
        )
        totals, detected, squares = (cp.full((groups, cols), 7.0) for _ in range(3))
        _aggr_cuda.sparse_aggr(
            *csr,
            out_sum=totals,
            out_count=detected,
            out_sqsum=squares,
            cats=codes,
            mask=keep,
            n_cells=rows,
            n_genes=cols,
            is_csc=False,
            reset=reset,
        )
        return row_sums, row_counts, sums, counts, totals, detected, squares

    row_sums, row_counts, sums, counts, *grouped = _repeat(run)
    np.testing.assert_array_equal(row_sums, values.reshape(rows, width).sum(axis=1))
    np.testing.assert_array_equal(row_counts, np.count_nonzero(values.reshape(rows, width), axis=1))
    mean_sums, squares = _mean_var(csr, n_cols=cols)
    for result, weight in [(sums, values), (counts, values != 0), (mean_sums, values), (squares, values**2)]:
        np.testing.assert_array_equal(result, np.bincount(idx[valid], weight[valid], minlength=cols))

    active = valid & np.repeat(mask & (cats >= 0), width)
    keys = np.repeat(cats, width)[active] * cols + idx[active]
    for result, weight in zip(grouped, (values, values != 0, values**2), strict=True):
        expected = np.bincount(keys, weight[active], minlength=result.size)
        np.testing.assert_array_equal(result.ravel(), expected + (0 if reset else 7))


@pytest.mark.parametrize("cols", [1, 32])
def test_round_packed_square_once(cols):
    # 1264.25 + 2**-43 is halfway between doubles. The last square
    # breaks the tie, but would disappear if the fraction rounded first.
    values = np.array([32, 15.5, 2**-22, 2**-22, 2**-27], np.float32)
    csr = np.array([0, 5], np.int32), np.zeros(5, np.int32), values
    _, squares = _mean_var(csr, n_cols=cols)
    assert squares[0] == np.nextafter(1264.25, np.inf)


@pytest.mark.parametrize(
    "terms",
    [
        # The low word alone rounds down at the halfway point. Its
        # final bit changes rounding once the high word is included.
        [2**31] * 6 + [32, 32, 1],
        # The squares sum to 2**64 - 1. Subtracting the carries from
        # the signed sum must borrow from the square's high word.
        [-(2**31)] * 3 + [-(2**31) + 128, -741455, -529, -25, -3, -1, -1, -1],
    ],
)
def test_round_wide_square_once(terms):
    n = 1 << 20
    values = cp.zeros(n, cp.float32)
    values[: len(terms)] = cp.array(terms, cp.float32)
    csr = cp.array([0, n], cp.int32), cp.zeros(n, cp.int32), values
    sums, squares = _mean_var(csr, n_cols=1)
    assert sums.item() == float(sum(terms))
    assert squares.item() == float(sum(x * x for x in terms))


@pytest.mark.parametrize(("width", "outlier"), [(64, 400_001), (4, 2**23)])
def test_large_integer_minor_totals(width, outlier):
    # The first column exceeds 32 bits for both sums and squares. In the
    # second case its squared sum is exactly 2**64 and must survive overflow of the low word.
    rows = (1 << 20) // width
    ptr = cp.arange(rows + 1, dtype=cp.int32) * width
    idx = cp.arange(rows * width, dtype=cp.int32) % width
    row = np.ones(width, np.float32)
    row[:2] = outlier, 0
    csr = ptr, idx, cp.tile(cp.asarray(row), rows)
    sums, squares = _mean_var(csr, n_cols=width)
    values = row.astype(np.float64)
    np.testing.assert_array_equal(sums, rows * values)
    np.testing.assert_array_equal(squares, rows * values**2)

    def run():
        totals, detected = cp.zeros(width, cp.float32), cp.zeros(width, cp.int32)
        _qc_cuda.sparse_qc_csr(
            *csr,
            sums_cells=cp.empty(rows, cp.float32),
            cell_ex=cp.empty(rows, cp.int32),
            sums_genes=totals,
            gene_ex=detected,
            n_cells=rows,
        )
        return totals, detected

    totals, detected = _repeat(run)
    np.testing.assert_array_equal(totals, (rows * values).astype(np.float32))
    np.testing.assert_array_equal(detected, rows * (values != 0))


@pytest.mark.parametrize(
    ("case", "mode"),
    [
        ("integer", "sum"),
        ("integer", "all"),
        ("fixed", "var"),
        ("fixed", "all"),
        ("integer_first", "var"),
        ("duplicate", "var"),
        ("negative", "var"),
        ("nan", "all"),
        ("add", "all"),
        ("add", "var"),
        ("add", "sum"),
        ("retry", "var"),
    ],
)
def test_wide_grouped_reset(case, mode):
    # More than 2**21 output bins, with enough entries for the wide CSR path.
    # Group 64 stays empty. The others have enough terms for square carries.
    rows, cols, groups, width = 4096, 32769, 65, 576
    cats = np.arange(rows, dtype=np.int32) % (groups - 1)
    idx = np.tile(np.arange(width, dtype=np.int32), rows)
    values = np.random.default_rng(792).integers(128, size=idx.size).astype(np.float32)
    if case == "integer":
        values[-1] = 400_001
    else:
        values /= 8
        values[0] = 1 if case == "integer_first" else 0.0625 + 2**-27
        if case == "duplicate":
            idx[-1] = idx[-2]
        elif case in {"negative", "retry"}:
            values[-1] = -0.5
        elif case == "nan":
            values[-1] = np.nan

    ptr = cp.arange(rows + 1, dtype=cp.int32) * width
    indices, data, codes = map(cp.asarray, (idx, values, cats))

    weights = {"out_sum": values}
    if mode != "sum":
        weights["out_sqsum"] = values.astype(np.float64) ** 2
    if mode == "all":
        weights["out_count"] = values != 0

    reset = case not in {"add", "retry"}
    # A nonempty plane must protect all the others through finalization.
    prefill = {"all": "out_count", "var": "out_sqsum", "sum": "out_sum"}[mode]

    def run():
        outputs = {key: cp.full((groups, cols), 3.0 if reset else 0.0) for key in weights}
        if case == "add":
            outputs[prefill][-1, -1] = 7
        _aggr_cuda.sparse_aggr(
            ptr, indices, data, cats=codes, mask=None, n_cells=rows, n_genes=cols, is_csc=False, reset=reset, **outputs
        )
        return outputs.values()

    keys = np.repeat(cats, width) * cols + idx
    for out, (key, weight) in zip(_repeat(run), weights.items(), strict=True):
        expected = np.bincount(keys, weight, minlength=out.size)
        if case == "add" and key == prefill:
            expected[-1] += 7
        np.testing.assert_array_equal(out.ravel(), expected)


@pytest.mark.parametrize("unsorted", [False, True])
def test_sparse_aggr_masked_rows(unsorted):
    ptr, idx, data = _csr(unsorted=unsorted)
    cats = np.arange(N_ROWS, dtype=np.int32) % 3
    mask = np.arange(N_ROWS) % 5 != 0
    # Include an empty group.
    results = _aggregate((ptr, idx, data), cats, mask, n_groups=4)
    rows = np.repeat(np.arange(N_ROWS), np.diff(ptr))
    active = mask[rows]
    keys = cats[rows[active]] * N_COLS + idx[active]
    for out, weights in zip(results, (data, data != 0, data**2), strict=True):
        np.testing.assert_array_equal(out.ravel(), np.bincount(keys, weights[active], minlength=out.size))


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
    clusters = np.arange(N_ROWS, dtype=np.int32) % 4
    clusters[::3] = -1
    clusters[clusters == 2] = 0  # empty group between two nonempty ones
    with cp.cuda.Stream(non_blocking=True) as stream:
        _check_ligrec(_csr(), clusters, ncls=4, stream=stream.ptr)


def test_minor_vectors_must_match():
    ptr = cp.array([0, 1], cp.int32)
    idx = cp.zeros(1, cp.int32)
    data = cp.ones(1)
    with pytest.raises(ValueError, match="mean_var"):
        _mean_var_cuda.mean_var_minor(idx, data, cp.zeros(1), cp.zeros(2), indptr=ptr, nnz=1)
    with pytest.raises(ValueError, match="nanmean"):
        _nanmean_cuda.nan_mean_minor(
            idx, data, means=cp.zeros(2), nans=cp.zeros(2, cp.int32), mask=cp.ones(1, cp.bool_), indptr=ptr, nnz=1
        )
    with pytest.raises(TypeError):
        _mean_var_cuda.mean_var_minor(idx, data, cp.zeros(4)[::2], cp.zeros(2), indptr=ptr, nnz=1)


def test_minor_prefix_requires_flat_inputs():
    idx = cp.zeros(2, cp.int32)
    data = cp.array([3.0, 7.0])
    sums, squares = cp.zeros(1), cp.zeros(1)
    _mean_var_cuda.mean_var_minor(idx, data, sums, squares, nnz=1)
    with pytest.raises(ValueError, match="nnz"):
        _mean_var_cuda.mean_var_minor(idx, data, sums, squares, indptr=cp.array([0, 2], cp.int32), nnz=1)
    assert sums.item() == 3 and squares.item() == 9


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


def test_mean_var_repeatable(fractional_csr):
    _, idx, data = fractional_csr
    sums, squares = _mean_var(fractional_csr)
    np.testing.assert_allclose(sums, np.bincount(idx, data, minlength=N_COLS), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(squares, np.bincount(idx, data**2, minlength=N_COLS), rtol=1e-12)


def test_nanmean_repeatable(fractional_csr):
    _check_nanmean(fractional_csr, np.arange(N_COLS) % 3 != 1, tol=1e-12)


def test_qc_repeatable(fractional_csr):
    ptr, idx, values = fractional_csr
    data = values.astype(np.float32)
    sums, counts = _qc_genes((ptr, idx, data))
    np.testing.assert_allclose(sums, np.bincount(idx, data, minlength=N_COLS), rtol=2e-6, atol=2e-5)
    np.testing.assert_array_equal(counts, np.bincount(idx, data != 0, minlength=N_COLS))


@pytest.mark.parametrize(("is_csc", "n_groups"), [(False, 3), (True, 3), (True, 17), (True, 513)])
def test_sparse_aggr_repeatable(fractional_csr, is_csc, n_groups):
    ptr, idx, data = fractional_csr
    # Interpret the same compressed arrays as CSC of the transpose.
    major = np.repeat(np.arange(N_ROWS), np.diff(ptr))
    rows, cols = (idx, major) if is_csc else (major, idx)
    n_cells, n_genes = (N_COLS, N_ROWS) if is_csc else (N_ROWS, N_COLS)
    cats = np.arange(n_cells, dtype=np.int32) % n_groups
    if is_csc:
        # Exercise repeated group codes in a warp with and without shared bins.
        cats[::3] = 0
    mask = np.arange(n_cells) % 7 != 0
    results = _aggregate(fractional_csr, cats, mask, n_groups=n_groups, n_genes=n_genes, is_csc=is_csc)
    active = mask[rows]
    keys = cats[rows[active]] * n_genes + cols[active]
    for out, weights in zip(results, (data, data != 0, data**2), strict=True):
        expected = np.bincount(keys, weights[active], minlength=out.size)
        np.testing.assert_allclose(out.ravel(), expected, rtol=1e-12, atol=1e-12)


def test_ligrec_repeatable(fractional_csr):
    ptr, idx, values = fractional_csr
    clusters = np.arange(N_ROWS, dtype=np.int32) % 3
    _check_ligrec((ptr, idx, values.astype(np.float32)), clusters, ncls=3, rtol=2e-6)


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

    total, squared = _mean_var((ptr, idx, data), n_cols=1)
    np.testing.assert_array_equal(total, [sum(values)])
    np.testing.assert_array_equal(squared, [sum(x * x for x in values)])


def test_packed_grouped_fractional_tiled():
    # Keep every entry representable, so both global carries and shared
    # subtotals are exercised even with an unstable group permutation.
    ptr, idx, raw = _csr()
    values = (raw.astype(np.float64) + 4) / 8
    groups = np.arange(N_ROWS, dtype=np.int32) % 3
    keys = np.repeat(groups, np.diff(ptr)) * N_COLS + idx
    results = _aggregate((ptr, idx, values), groups, np.ones(N_ROWS, bool), n_groups=3)
    for out, weights in zip(results, (values, values != 0, values**2), strict=True):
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
    sums, counts, squares = _aggregate((ptr, idx, data), cats, mask, n_groups=2, n_genes=width)
    expected = np.zeros((2, width))
    expected[:] = np.bincount(cats[:full_rows][mask[:full_rows]])[:, None]
    expected[1, :3] += 1
    expected[0, 5:7] += 1
    np.testing.assert_array_equal(counts, expected)
    np.testing.assert_array_equal(sums, -expected / 2)
    np.testing.assert_array_equal(squares, expected / 4)


def test_qc_short_rows_with_long_tail():
    # Two long rows share the final partial warp with an empty and a short row.
    n = 8192 + 4
    widths = np.arange(n) % 7
    widths[-4:] = [257, 0, 3, 513]
    ptr = np.r_[0, widths.cumsum()].astype(np.int32)
    rows = np.repeat(np.arange(n), widths)
    idx = np.arange(rows.size, dtype=np.int32) - ptr[rows]
    values = (np.arange(rows.size) % 9 - 4).astype(np.float32)
    mask = np.arange(513) % 3 != 1
    csr = tuple(map(cp.asarray, (ptr, idx, values)))

    def run():
        sums, masked = cp.full(n, cp.nan, cp.float32), cp.full(n, cp.nan, cp.float32)
        counts = cp.full(n, -1, cp.int32)
        _qc_dask_cuda.sparse_qc_csr_cells(*csr, sums_cells=sums, cell_ex=counts, n_cells=n)
        _qc_cuda.sparse_qc_csr_sub(*csr, sums_cells=masked, mask=cp.asarray(mask), n_cells=n)
        return sums, counts, masked

    sums, counts, masked = _repeat(run)
    np.testing.assert_array_equal(sums, np.bincount(rows, values))
    np.testing.assert_array_equal(counts, np.bincount(rows, values != 0))
    np.testing.assert_array_equal(masked, np.bincount(rows, values * mask[idx]))


def test_signed_cancellation_preserves_low_bits():
    residual = 2.0**-46
    values = np.array([255.5, -256, 0.5 + residual])
    sums, _ = _mean_var((np.arange(4, dtype=np.int32), np.zeros(3, np.int32), values), n_cols=1)
    np.testing.assert_array_equal(sums, [residual])


def test_grouped_default_stream_waits_for_cupy():
    # Deliberately queue a fill on an independent stream before a native
    # call that uses the legacy default stream.
    rows = 256
    ptr = cp.arange(rows + 1, dtype=cp.int32)
    idx = cp.zeros(rows, cp.int32)
    data = cp.ones(rows, cp.float32)
    out = cp.zeros((1, 64))
    cp.cuda.get_current_stream().synchronize()
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        data.fill(2)
        _aggr_cuda.sparse_aggr(ptr, idx, data, cats=idx, mask=None, n_cells=rows, n_genes=64, is_csc=False, out_sum=out)
    cp.cuda.Stream.null.synchronize()
    assert float(out[0, 0]) == 2 * rows


def test_grouped_array_protocols():
    # A non-CuPy producer follows nanobind's DLPack conversion path.
    class Producer:
        def __init__(self, array):
            self.array = array

        def __dlpack__(self, *args, **kwargs):
            return self.array.__dlpack__(*args, **kwargs)

        def __dlpack_device__(self):
            return self.array.__dlpack_device__()

    ptr = cp.arange(3, dtype=cp.int32)
    idx = cp.arange(2, dtype=cp.int32)
    data = cp.array([1.5, 2.5], cp.float32)
    out = cp.zeros((1, 2))
    kwargs = {"cats": cp.zeros(2, cp.int32), "mask": None, "n_cells": 2, "n_genes": 2, "is_csc": False}
    _aggr_cuda.sparse_aggr(Producer(ptr), idx, Producer(data), out_sum=Producer(out), **kwargs)
    np.testing.assert_array_equal(out.get(), [[1.5, 2.5]])
    with pytest.raises(TypeError):
        _aggr_cuda.sparse_aggr(ptr.astype(cp.int64), idx, data, out_sum=out, **kwargs)
    with pytest.raises(TypeError):
        _aggr_cuda.sparse_aggr(ptr, idx, data, out_sum=cp.zeros((1, 4))[:, ::2], **kwargs)


@pytest.mark.parametrize("with_count", [False, True])
def test_grouped_round_square_once(with_count):
    # The low word alone rounds down. Adding its carry after rounding
    # would give a negative variance for this constant column.
    rows, cols = 2049, 256
    value = 3 + 6 * 2.0**-22
    ptr = cp.arange(rows + 1, dtype=cp.int32)
    idx = cp.zeros(rows, cp.int32)
    data = cp.full(rows, value, cp.float32)
    sq = cp.zeros((1, cols))
    count = cp.zeros_like(sq) if with_count else None
    _aggr_cuda.sparse_aggr(
        ptr, idx, data, cats=idx, mask=None, n_cells=rows, n_genes=cols, is_csc=False, out_sqsum=sq, out_count=count
    )
    expected = float(rows * int(value * 2**25) ** 2) * 2.0**-50
    assert float(sq[0, 0]) == expected
    if with_count:
        assert int(count[0, 0]) == rows


@pytest.mark.parametrize(("rows", "width", "value"), [(4096, 16, 511), (65536, 1, 15.875), (2048, 64, -15.875)])
def test_grouped_packed_limits(rows, width, value):
    # Overflow of the 12-bit count must force a full retry. Fractional
    # inputs exercise carries in the direct kernel and the tiny flat scan.
    ptr = cp.arange(rows + 1, dtype=cp.int32) * width
    idx = cp.arange(rows * width, dtype=cp.int32) % width if rows > 2048 else cp.zeros(rows * width, cp.int32)
    data = cp.full(idx.size, value, cp.float32)
    cats = cp.zeros(rows, cp.int32)

    def run():
        sums, counts, squares = (cp.zeros((1, width)) for _ in range(3))
        _aggr_cuda.sparse_aggr(
            ptr,
            idx,
            data,
            cats=cats,
            mask=None,
            n_cells=rows,
            n_genes=width,
            is_csc=False,
            out_sum=sums,
            out_count=counts,
            out_sqsum=squares,
        )
        return sums, counts, squares

    expected = np.bincount(idx.get(), minlength=width)
    for result, factor in zip(_repeat(run), (value, 1, value**2), strict=True):
        np.testing.assert_array_equal(result[0], expected * factor)


@pytest.mark.parametrize("with_count", [False, True])
def test_grouped_fixed_point_square_carries(with_count):
    # Duplicate columns force repeated 2**14 carries. An empty group
    # and zeros exercise both the count and the square output layouts.
    ptr = cp.arange(0, 4097, 256, dtype=cp.int32)
    idx = cp.zeros(4096, cp.int32)
    data = cp.tile(cp.array([16, -16, 0.25, 0, 0.5, 0, -0.75, 4], cp.float32), 512)
    data[0] = 0.25 + 2.0**-25
    kwargs = {"cats": cp.zeros(16, cp.int32), "mask": cp.ones(16, bool), "n_cells": 16, "n_genes": 256, "is_csc": False}

    def run():
        sums, squares = cp.zeros((2, 256)), cp.zeros((2, 256))
        counts = cp.zeros_like(sums) if with_count else None
        _aggr_cuda.sparse_aggr(ptr, idx, data, out_sum=sums, out_sqsum=squares, out_count=counts, **kwargs)
        return (sums, squares, counts) if with_count else (sums, squares)

    result = _repeat(run)
    values = data.get().astype(np.float64)
    for out, expected in zip(result, (values.sum(), values @ values, np.count_nonzero(values)), strict=False):
        np.testing.assert_allclose(out[0, 0], expected, rtol=1e-14)
        assert np.count_nonzero(out) == 1

    # A caller with existing totals must keep them, including on retry.
    sums, squares = cp.ones((2, 256)), cp.ones((2, 256))
    _aggr_cuda.sparse_aggr(ptr, idx, data, out_sum=sums, out_sqsum=squares, **kwargs)
    np.testing.assert_allclose(sums.get(), result[0] + 1, rtol=1e-14)
    np.testing.assert_allclose(squares.get(), result[1] + 1, rtol=1e-14)
    with pytest.raises(ValueError, match="overlap"):
        _aggr_cuda.sparse_aggr(ptr, idx, data, out_count=sums, out_sqsum=sums, **kwargs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layout", ["canonical", "duplicates", "unsorted", "skewed"])
@pytest.mark.parametrize("reset", [True, False])
def test_grouped_sum(dtype, layout, reset):
    # The last warp of rows is partial. A row is wider than a block, so
    # a duplicate in its tail would race a writer in the first warp.
    rows, cols, groups = 577, 1031, 64
    ptr = np.arange(rows + 1, dtype=np.int64) * cols
    idx = np.tile(np.arange(cols, dtype=np.int64), rows)
    data = np.random.default_rng(42).standard_normal(idx.size).astype(dtype)
    cats = np.arange(rows, dtype=np.int32) % groups
    mask = np.arange(rows) % 17 != 0
    if layout == "duplicates":
        idx[2 * cols - 1] = 0
    elif layout == "unsorted":
        idx[cols : 2 * cols] = idx[cols : 2 * cols][::-1]
    elif layout == "skewed":
        cats.fill(0)
    arrays = tuple(map(cp.asarray, (ptr, idx, data)))
    codes, keep = cp.asarray(cats), cp.asarray(mask)

    def run():
        sums = cp.full((groups, cols), 3.0)
        _aggr_cuda.sparse_aggr(
            *arrays, out_sum=sums, cats=codes, mask=keep, n_cells=rows, n_genes=cols, is_csc=False, reset=reset
        )
        return (sums,)

    (sums,) = _repeat(run)
    keys = np.repeat(cats, cols) * cols + idx
    expected = np.bincount(keys, data * np.repeat(mask, cols), minlength=sums.size)
    np.testing.assert_allclose(sums.ravel(), expected + (0 if reset else 3), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("is_csc", [False, True])
def test_empty_sparse_reset(is_csc):
    ptr = cp.zeros(4, cp.int32)
    sums, counts, squares = (cp.full((2, 3), cp.nan) for _ in range(3))
    _aggr_cuda.sparse_aggr(
        ptr,
        cp.empty(0, cp.int32),
        cp.empty(0),
        out_sum=sums,
        out_count=counts,
        out_sqsum=squares,
        cats=cp.zeros(3, cp.int32),
        mask=None,
        n_cells=3,
        n_genes=3,
        is_csc=is_csc,
        reset=True,
    )
    for out in (sums, counts, squares):
        assert not cp.count_nonzero(out)


@pytest.mark.parametrize("n_genes", [32768, 32769])
def test_sparse_grouped_workspace(n_genes):
    # A handful of entries should not need a scratch plane per output.
    n = 64
    ptr = cp.arange(n + 1, dtype=cp.int32)
    idx = cp.zeros(n, cp.int32)
    data = cp.ones(n, cp.float32)
    cats = cp.arange(n, dtype=cp.int32)
    sums, counts, squares = (cp.empty((n, n_genes)) for _ in range(3))
    alloc = cp.cuda.get_allocator()

    def limited(nbytes):
        if nbytes > 4 * 2**20:
            raise MemoryError("excessive scratch for 64 nonzeros")
        return alloc(nbytes)

    with cp.cuda.using_allocator(limited):
        _aggr_cuda.sparse_aggr(
            ptr,
            idx,
            data,
            out_sum=sums,
            out_count=counts,
            out_sqsum=squares,
            cats=cats,
            mask=None,
            n_cells=n,
            n_genes=n_genes,
            is_csc=False,
            reset=True,
        )
    for out in (sums, counts, squares):
        assert cp.count_nonzero(out) == n
        cp.testing.assert_array_equal(out[:, 0], cp.ones(n))


def test_sparse_reset_rejects_input_alias():
    data = cp.array([1.0, 2.0])
    with pytest.raises(ValueError, match="overlap"):
        _aggr_cuda.sparse_aggr(
            cp.array([0, 2], cp.int32),
            cp.arange(2, dtype=cp.int32),
            data,
            out_sum=data.reshape(1, 2),
            cats=cp.zeros(1, cp.int32),
            mask=None,
            n_cells=1,
            n_genes=2,
            is_csc=False,
            reset=True,
        )
    cp.testing.assert_array_equal(data, cp.array([1.0, 2.0]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("retry", [False, True])
def test_nanmean_cache(dtype, retry):
    # Each pair of columns 4096 apart competes for the same cache slot.
    # Duplicates, a masked NaN and FP64 carries exercise both update paths.
    rows, cols = 32768, 4100
    idx = cp.tile(cp.array([0, 4096, 1, 4097, 2, 4098, 2, 4099], cp.int32), rows)
    values = cp.tile(cp.array([1023.75, 512.5, 0.25, cp.nan, cp.nan, 0, 3.5, 1], dtype), rows)
    if retry:
        values[-1] = -0.5
    mask = cp.arange(cols) != 4097
    ptr = cp.arange(rows + 1, dtype=cp.int32) * 8

    def run():
        sums, nans = cp.full(cols, 3.0), cp.full(cols, 2, cp.int32)
        _nanmean_cuda.nan_mean_minor(idx, values, indptr=ptr, means=sums, nans=nans, mask=mask, nnz=idx.size)
        return sums, nans

    sums, nans = _repeat(run)
    expected = np.full(cols, 3.0)
    expected[[0, 4096, 1, 2, 4099]] += np.array([1023.75, 512.5, 0.25, 3.5, 1]) * rows
    if retry:
        expected[4099] -= 1.5
    np.testing.assert_array_equal(sums, expected)
    np.testing.assert_array_equal(nans, 2 + rows * (np.arange(cols) == 2))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["raw", "fixed", "duplicate", "additive"])
@pytest.mark.parametrize("sum_only", [True, False])
def test_direct_grouped_limits(dtype, kind, sum_only):
    # At the row limit all the packed lanes approach their bounds. The
    # fractional case wraps both totals and the low count bits repeatedly.
    rows, cols = 4095, 17
    row = np.full(cols, 511 if kind == "raw" else 15.875, dtype)
    row[:3] = [-511, 0, 1] if kind == "raw" else [0.375, 0, 8]
    ptr = cp.arange(rows + 1, dtype=cp.int32) * cols
    idx = cp.arange(rows * cols, dtype=cp.int32) % cols
    data = cp.tile(cp.asarray(row), rows)
    if kind == "duplicate":
        idx[-1] = idx[-2]
    cats = cp.zeros(rows, dtype=cp.int32)
    expected = {"out_sum": row.astype(np.float64)}
    if not sum_only:
        expected["out_sqsum"] = row.astype(np.float64) ** 2
        expected["out_count"] = (row != 0).astype(np.float64)

    def run():
        outputs = {key: cp.zeros((1, cols)) for key in expected}
        if kind == "additive":
            outputs["out_sum"][0, 0] = 2.5
        _aggr_cuda.sparse_aggr(
            ptr, idx, data, cats=cats, mask=None, n_cells=rows, n_genes=cols, is_csc=False, **outputs
        )
        return outputs.values()

    for out, (key, values) in zip(_repeat(run), expected.items(), strict=True):
        total = values * rows
        if kind == "duplicate":
            total[-2] += values[-1]
            total[-1] -= values[-1]
        if kind == "additive" and key == "out_sum":
            total[0] += 2.5
        np.testing.assert_array_equal(out[0], total)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("fractional", [True, False])
def test_cached_moment_carries(dtype, fractional):
    # All keys compete for one slot. Both a cached subtotal and a direct
    # global update can wrap. The winning column can change on each call.
    n = 1 << 20
    keys = np.arange(4, dtype=np.int32) * 2048
    values = np.array([0.75, 4.5, 15.875, 3.125] if fractional else [2**31, 400_001, 2**23, 1], dtype)
    ptr = cp.array([0, n], cp.int32)
    idx, data = (cp.tile(cp.asarray(a), n // 4) for a in (keys, values))
    sums, sq = _mean_var((ptr, idx, data), n_cols=8192)
    for result, weights in [(sums, values.astype(np.float64)), (sq, values.astype(np.float64) ** 2)]:
        expected = np.zeros(8192)
        expected[keys] = weights * (n // 4)
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cached_signed_moments(dtype):
    # Repeated keys collide in the cache. Cover simultaneous wraps of
    # both lanes, cancellation, and both endpoints of the signed range.
    count = 1 << 17
    keys = [0, 2048, 4096, 6144] * 2
    values = [-(2**31), -1, 2**31, -400_001, 2**31, -2, -1, 400_000]
    ptr = cp.array([0, count * len(keys)], cp.int32)
    idx = cp.tile(cp.array(keys, cp.int32), count)
    data = cp.tile(cp.array(values, dtype), count)
    sums, squares = _mean_var((ptr, idx, data), n_cols=8192)
    for result, power in [(sums, 1), (squares, 2)]:
        expected = np.zeros(8192)
        for i, key in enumerate(keys[:4]):
            expected[key] = (values[i] ** power + values[i + 4] ** power) * count
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [cp.int32, cp.int64])
@pytest.mark.parametrize("index_offset", [0, 1])
@pytest.mark.parametrize("data_offset", [0, 1])
def test_direct_sum_odd_rows(dtype, index_offset, data_offset):
    # Every second row starts at an odd position. Slices can also leave
    # either array unaligned for a paired load. The last row has no padding.
    rows, cols = 257, 257
    n = rows * cols
    ptr = cp.arange(rows + 1, dtype=dtype) * cols
    idx = cp.arange(n + index_offset, dtype=dtype)[index_offset:]
    idx -= index_offset
    idx %= cols
    data = cp.empty(n + data_offset, dtype=cp.float64)[data_offset:]
    data[::2], data[1::2] = 0.25, 1.5
    cats = cp.arange(rows, dtype=cp.int32) % 3

    def run():
        sums = cp.zeros((3, cols))
        _aggr_cuda.sparse_aggr(
            ptr, idx, data, cats=cats, mask=None, n_cells=rows, n_genes=cols, is_csc=False, out_sum=sums
        )
        return (sums,)

    (sums,) = _repeat(run)
    values = data.get().reshape(rows, cols)
    np.testing.assert_array_equal(sums, [values[i::3].sum(axis=0) for i in range(3)])


@pytest.mark.parametrize(("rows", "cols", "dtype"), [(256, 256, cp.float64), (4096, 513, cp.float32)])
def test_direct_sum_capture(rows, cols, dtype):
    with cp.cuda.Stream(non_blocking=True) as stream:
        ptr = cp.arange(rows + 1, dtype=cp.int32) * cols
        idx = cp.arange(rows * cols, dtype=cp.int32) % cols
        data = cp.ones(idx.size, dtype)
        cats = cp.arange(rows, dtype=cp.int32)
        sums = cp.full((rows, cols), 3.0)

        def run():
            _aggr_cuda.sparse_aggr(
                ptr,
                idx,
                data,
                cats=cats,
                mask=None,
                n_cells=rows,
                n_genes=cols,
                is_csc=False,
                out_sum=sums,
                stream=stream.ptr,
                reset=True,
            )

        stream.begin_capture()
        try:
            run()
        finally:
            graph = stream.end_capture()
        for value in (1, -0.125):
            data.fill(value)
            graph.launch(stream)
            np.testing.assert_array_equal(sums.get(), value)


@pytest.mark.parametrize(("width", "cols", "dtype"), [(6, 64, cp.float32), (512, 512, cp.float64), (0, 64, cp.float32)])
@pytest.mark.parametrize("current", [False, True])
def test_sparse_reduction_capture(width, cols, dtype, current):
    # Check both an explicit stream and capture on CuPy's current stream.
    # Neither a DLPack handoff nor a host status read can occur in capture.
    rows = 3000
    ptr = cp.arange(rows + 1, dtype=cp.int32) * width
    idx = cp.arange(rows * width, dtype=cp.int32) % max(width, 1)
    data = cp.ones(idx.size, dtype)
    row = cp.arange(rows, dtype=cp.int32)
    cats, mask = row % 3, row % 5 != 0
    groups = cp.zeros((3, cols))
    nan_sums, nans, gene_mask = cp.zeros(cols), cp.zeros(cols, cp.int32), cp.ones(cols, cp.bool_)
    sums, sq = cp.zeros(cols), cp.zeros(cols)
    cg, cc = cp.zeros(cols, cp.int32), cp.zeros(rows, cp.int32)
    genes, cells = cp.zeros(cols, dtype), cp.zeros(rows, dtype)
    stream = cp.cuda.Stream(non_blocking=True)
    cp.cuda.get_current_stream().synchronize()
    with stream if current else nullcontext():
        stream.begin_capture()
        try:
            _aggr_cuda.sparse_aggr(
                ptr,
                idx,
                data,
                out_sum=groups,
                cats=cats,
                mask=mask,
                n_cells=rows,
                n_genes=cols,
                is_csc=False,
                stream=stream.ptr,
            )
            _mean_var_cuda.mean_var_minor(idx, data, sums, sq, nnz=idx.size, stream=stream.ptr)
            _nanmean_cuda.nan_mean_minor(
                idx, data, means=nan_sums, nans=nans, mask=gene_mask, nnz=idx.size, stream=stream.ptr
            )
            _qc_cuda.sparse_qc_csr(
                ptr,
                idx,
                data,
                sums_cells=cells,
                cell_ex=cc,
                sums_genes=genes,
                gene_ex=cg,
                n_cells=rows,
                stream=stream.ptr,
            )
        finally:
            graph = stream.end_capture()

    active = np.arange(cols) < width
    for value in (1, -0.125, -0.125):
        data.fill(value)
        for out in (groups, sums, sq, cg, cc, genes, cells, nan_sums, nans):
            out.fill(3)
        cp.cuda.get_current_stream().synchronize()
        graph.launch(stream)
        stream.synchronize()
        # The compressed axis overwrites. Other outputs add to existing values.
        np.testing.assert_array_equal(cc.get(), width)
        np.testing.assert_array_equal(cells.get(), width * value)
        np.testing.assert_array_equal(cg.get(), 3 + rows * active)
        np.testing.assert_array_equal(genes.get(), 3 + rows * active * value)
        np.testing.assert_array_equal(sums.get(), 3 + rows * active * value)
        np.testing.assert_array_equal(nan_sums.get(), sums.get())
        np.testing.assert_array_equal(nans.get(), 3)
        np.testing.assert_array_equal(sq.get(), 3 + rows * active * value**2)
        np.testing.assert_array_equal(groups.get(), np.tile(3 + 800 * active * value, (3, 1)))


@pytest.mark.parametrize("second", [-1, 1])
def test_direct_sum_byte_overflow(second):
    # The repeated key wraps the byte-sized FP64 overflow counter exactly.
    n, cols = 65536, 1025
    idx = cp.tile(cp.array([0, second], cp.int32), n // 2)
    idx[-1] = 1

    def run():
        sums = cp.zeros((1, cols))
        _aggr_cuda.sparse_aggr(
            cp.array([0, n], cp.int32),
            idx,
            cp.full(n, 4.0),
            out_sum=sums,
            cats=cp.zeros(1, cp.int32),
            mask=None,
            n_cells=1,
            n_genes=cols,
            is_csc=False,
        )
        return (sums,)

    (sums,) = _repeat(run)
    np.testing.assert_array_equal(sums[0, :2], [2 * n, 4 if second < 0 else 2 * n])
    assert not sums[0, 2:].any()


def test_minor_overlapping_views():
    values = cp.ones(1024)
    indices = cp.zeros(1024, cp.int32)
    with pytest.raises(ValueError, match="overlap"):
        _mean_var_cuda.mean_var_minor(indices, values, values[1:65], cp.zeros(64), nnz=values.size)
    nans = cp.zeros(64, cp.int32)
    with pytest.raises(ValueError, match="overlap"):
        _nanmean_cuda.nan_mean_minor(
            indices, values, means=cp.zeros(64), nans=nans, mask=nans.view(cp.bool_)[:64], nnz=values.size
        )


@pytest.mark.parametrize(("dtype", "index_dtype"), [(np.float32, np.int32), (np.float64, np.int64)])
def test_csc_sum_histogram_limits(dtype, index_dtype):
    # A full and a partial 16-gene tile fit the histogram. The two
    # tiles in between retry on a long gene and a tiny fraction.
    lengths = np.zeros(49, index_dtype)
    lengths[[0, 5, 15, 16, 30, 31, 32, 47, 48]] = [65535, 7, 67, 65536, 1, 3, 513, 1, 257]
    offsets = np.insert(np.cumsum(lengths, dtype=index_dtype), 0, 0)
    ptr = cp.asarray(offsets)
    data = cp.full(int(offsets[-1]), 511.75, dtype)
    data[int(offsets[5]) : int(offsets[6])] = -7.125
    data[int(offsets[15]) : int(offsets[16])] = -(2.0**-24)
    data[int(offsets[47])] = -(2.0**-55)
    idx = cp.zeros(data.size, index_dtype)
    codes = cp.zeros(1, cp.int32)

    def run():
        sums = cp.ones((3, len(lengths)))
        sums[0, 47] = 0
        _aggr_cuda.sparse_aggr(
            ptr, idx, data, cats=codes, mask=None, out_sum=sums, n_cells=1, n_genes=len(lengths), is_csc=True
        )
        return (sums,)

    (sums,) = _repeat(run)
    expected = lengths * 511.75 + 1
    expected[5] = 1 - 7.125 * lengths[5]
    expected[15] = 1 - lengths[15] * 2.0**-24
    expected[47] = -(2.0**-55)
    np.testing.assert_array_equal(sums[0], expected)
    np.testing.assert_array_equal(sums[1:], 1)


@pytest.mark.parametrize("cols", [1, 32])
@pytest.mark.parametrize("sign", [1, -1])
def test_round_fractional_sum_once(cols, sign):
    values = cp.array([float(sign), 0.125, 0.125 + 5 * 2**-55])
    sums = cp.zeros(cols)
    _nanmean_cuda.nan_mean_minor(
        cp.zeros(3, cp.int32), values, means=sums, nans=cp.zeros(cols, cp.int32), mask=cp.ones(cols, cp.bool_), nnz=3
    )
    assert sums[0].item() == float(sign + 0.25 + 5 * 2**-55)

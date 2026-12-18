"""Cross-tile sparse reductions checked against stored entries, including duplicates."""

from __future__ import annotations

from contextlib import nullcontext

import cupy as cp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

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


def _uniform_csr(rows, width=1, *, value=1, dtype=cp.float32):
    """Constant CSR matrix with the same consecutive column indices in each row."""
    ptr = cp.arange(rows + 1, dtype=cp.int32) * width
    idx = cp.arange(rows * width, dtype=cp.int32) % max(width, 1)
    return ptr, idx, cp.full(idx.size, value, dtype)


def _gpu_csr(csr):
    return tuple(cp.asarray(x) if x is not None else None for x in csr)


def _repeat(run):
    """Check all output bits on repeated calls and return the first result for the reference check."""
    first = tuple(out.get() for out in run())
    for _ in range(2):
        for expected, out in zip(first, run(), strict=True):
            assert_array_equal(out.get().view(np.uint8), expected.view(np.uint8))
    return first


def _mean_var(csr, *, n_cols=N_COLS, fill=0.0):
    ptr, idx, data = _gpu_csr(csr)

    def run():
        sums, squares = cp.full(n_cols, fill), cp.full(n_cols, fill)
        _mean_var_cuda.mean_var_minor(idx, data, sums, squares, nnz=data.size, indptr=ptr)
        return sums, squares

    return _repeat(run)


def _nanmean(csr, mask, *, initial=(0.0, 0)):
    ptr, idx, data = _gpu_csr(csr)
    mask = cp.asarray(mask)

    def run():
        sums, nans = cp.full(mask.size, initial[0]), cp.full(mask.size, initial[1], cp.int32)
        _nanmean_cuda.nan_mean_minor(idx, data, means=sums, nans=nans, mask=mask, nnz=data.size, indptr=ptr)
        return sums, nans

    return _repeat(run)


def _check_nanmean(csr, mask, *, tol=0):
    ptr, idx, values = csr
    data = values.copy()
    data[::11] = np.nan
    sums, nans = _nanmean((ptr, idx, data), mask)
    expected = np.bincount(idx, np.nan_to_num(data), minlength=N_COLS)
    assert_allclose(sums, expected * mask, rtol=tol, atol=tol)
    assert_array_equal(nans, np.bincount(idx[np.isnan(data)], minlength=N_COLS) * mask)


def _qc_genes(csr, *, positive_only=False):
    ptr, idx, data = _gpu_csr(csr)

    def run():
        sums, counts = cp.zeros(N_COLS, cp.float32), cp.zeros(N_COLS, cp.int32)
        _qc_dask_cuda.sparse_qc_csr_genes(
            idx, data, indptr=ptr, nnz=data.size, sums_genes=sums, gene_ex=counts, positive_only=positive_only
        )
        return sums, counts

    return _repeat(run)


def _qc(csr, cols):
    rows = csr[0].size - 1

    def run():
        sums, counts = cp.zeros(cols, cp.float32), cp.zeros(cols, cp.int32)
        row_sums, row_counts = cp.full(rows, cp.nan, cp.float32), cp.full(rows, -1, cp.int32)
        _qc_cuda.sparse_qc_csr(
            *csr, sums_cells=row_sums, cell_ex=row_counts, sums_genes=sums, gene_ex=counts, n_cells=rows
        )
        return row_sums, row_counts, sums, counts

    return _repeat(run)


def _aggr_args(cats, cols, *, mask=None, is_csc=False):
    cats = cp.asarray(cats)
    mask = None if mask is None else cp.asarray(mask)
    return {"cats": cats, "mask": mask, "n_cells": cats.size, "n_genes": cols, "is_csc": is_csc}


_PLANES = {"sum": ("out_sum",), "var": ("out_sum", "out_sqsum"), "all": ("out_sum", "out_count", "out_sqsum")}


def _aggregate(compressed, cats, shape, *, mask=None, is_csc=False, mode="all", fill=0.0, reset=False, prefill=None):
    arrays = _gpu_csr(compressed)
    args = _aggr_args(cats, shape[1], mask=mask, is_csc=is_csc)

    def run():
        outputs = {name: cp.full(shape, fill, cp.float64) for name in _PLANES[mode]}
        if prefill:
            name, position, value = prefill
            outputs[name][position] = value
        _aggr_cuda.sparse_aggr(*arrays, **args, **outputs, reset=reset)
        return outputs.values()

    return _repeat(run)


def _check_grouped(
    csr, cats, shape, *, mask=None, is_csc=False, mode="all", tol=0, fill=0.0, reset=False, prefill=None
):
    """Compare every output to a host reduction over stored, unmasked entries."""
    outputs = _aggregate(csr, cats, shape, mask=mask, is_csc=is_csc, mode=mode, fill=fill, reset=reset, prefill=prefill)
    ptr, idx, data = csr
    major = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    rows, cols = (idx, major) if is_csc else (major, idx)
    active = (cats[rows] >= 0) & (cols >= 0) & (cols < shape[1])
    if mask is not None:
        active &= mask[rows]
    keys = cats[rows[active]] * shape[1] + cols[active]
    values = data[active].astype(np.float64, copy=False)
    weights = {"out_sum": values, "out_count": values != 0, "out_sqsum": values**2}
    for name, result in zip(_PLANES[mode], outputs, strict=True):
        expected = np.bincount(keys, weights[name], minlength=result.size).reshape(shape)
        if not reset:
            expected += fill
            if prefill and prefill[0] == name:
                _, position, value = prefill
                expected[position] += value - fill
        if tol:
            assert_allclose(result, expected, rtol=tol, atol=tol)
        else:
            assert_array_equal(result, expected)


def _check_ligrec(csr, clusters, *, ncls, stream=0, rtol=0):
    ptr, idx, data = csr
    arrays = _gpu_csr(csr)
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
    assert_array_equal(g, sums)
    assert_allclose(sums.ravel(), np.bincount(keys, data[active], minlength=sums.size), rtol=rtol)
    assert_array_equal(counts.ravel(), np.bincount(keys, minlength=counts.size))


@pytest.mark.parametrize(("index_dtype", "unsorted"), [(np.int32, False), (np.int64, True), (np.int32, True)])
def test_mean_var_minor(index_dtype, unsorted):
    _check_tiled_moments(*_csr(index_dtype, unsorted=unsorted))


def _check_tiled_moments(ptr, idx, data):
    plan = _mean_var_cuda.tile_plan(data.size, N_ROWS, N_COLS)
    assert plan["use_tiled"] and plan["n_tiles"] > 1
    sums, squares = _mean_var((ptr, idx, data))
    valid = idx < N_COLS
    for out, weights in ((sums, data), (squares, data**2)):
        assert_array_equal(out, np.bincount(idx[valid], weights[valid], minlength=N_COLS))


def test_packed_tiled_mean_var_skips_only_invalid_column():
    ptr, idx, data = _csr(np.int64)
    # Keep the packed path active. An invalid column must not hide valid
    # entries from earlier or later tiles in the remainder of this row.
    idx[2] = np.iinfo(np.int64).max
    _check_tiled_moments(ptr, idx, np.abs(data))


def test_nanmean_minor_mask():
    _check_nanmean(_csr(np.int64), np.arange(N_COLS) % 3 != 0)


def test_qc_counts():
    ptr, idx, data = _csr()
    csr = _gpu_csr((ptr, idx, data))
    cell_sums, cell_counts, sums, counts = _qc(csr, N_COLS)
    rows = np.repeat(np.arange(N_ROWS), np.diff(ptr))
    expected = np.bincount(idx, data, minlength=N_COLS)
    assert_array_equal(cell_sums, np.bincount(rows, data))
    assert_array_equal(cell_counts, np.bincount(rows, data != 0))
    assert_array_equal(sums, expected)
    assert_array_equal(counts, np.bincount(idx, data != 0, minlength=N_COLS))

    # Column 1 is entirely negative. Filtering counts must preserve its sum.
    sums, counts = _qc_genes(csr, positive_only=True)
    assert_array_equal(sums, expected)
    assert_array_equal(counts, np.bincount(idx, data > 0, minlength=N_COLS))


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
    values[:, :7] = [-0.125, -127, 99, 0, 99, 127, 128]
    idx, values = idx.ravel(), values.ravel()
    valid = (idx >= 0) & (idx < cols)
    cats = np.arange(rows, dtype=np.int32) % groups
    cats[::7] = -1
    mask = np.arange(rows) % 4 != 0
    csr = _gpu_csr((ptr, idx, values))
    row_sums, row_counts, sums, counts = _qc(csr, cols)
    assert_array_equal(row_sums, values.reshape(rows, width).sum(axis=1))
    assert_array_equal(row_counts, np.count_nonzero(values.reshape(rows, width), axis=1))
    mean_sums, squares = _mean_var(csr, n_cols=cols)
    for result, weight in [(sums, values), (counts, values != 0), (mean_sums, values), (squares, values**2)]:
        assert_array_equal(result, np.bincount(idx[valid], weight[valid], minlength=cols))

    _check_grouped((ptr, idx, values), cats, (groups, cols), mask=mask, fill=7.0, reset=reset)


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
    values = np.ones(width)
    values[:2] = outlier, 0
    ptr, idx, data = _uniform_csr(rows, width)
    data.reshape(rows, width)[:, :2] = cp.asarray(values[:2])
    csr = ptr, idx, data
    sums, squares = _mean_var(csr, n_cols=width)
    assert_array_equal(sums, rows * values)
    assert_array_equal(squares, rows * values**2)

    _, _, totals, detected = _qc(csr, width)
    assert_array_equal(totals, (rows * values).astype(np.float32))
    assert_array_equal(detected, rows * (values != 0))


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

    ptr = np.arange(rows + 1, dtype=np.int32) * width
    reset = case not in {"add", "retry"}
    # A nonempty plane must protect all the others through finalization.
    plane = {"all": "out_count", "var": "out_sqsum", "sum": "out_sum"}[mode]
    prefill = (plane, (-1, -1), 7) if case == "add" else None
    csr = ptr, idx, values
    _check_grouped(csr, cats, (groups, cols), mode=mode, fill=3.0 if reset else 0.0, reset=reset, prefill=prefill)


@pytest.mark.parametrize("unsorted", [False, True])
def test_sparse_aggr_masked_rows(unsorted):
    rows = np.arange(N_ROWS, dtype=np.int32)
    # Include an empty group.
    _check_grouped(_csr(unsorted=unsorted), rows % 3, (4, N_COLS), mask=rows % 5 != 0)


@pytest.mark.parametrize("args", [(-1, 1, 1, 16), (0, 0, 1, 16), (0, 1, 0, 16), (0, 1, 1, 0)])
def test_invalid_tile_plan(args):
    with pytest.raises(ValueError, match="tile_plan"):
        _mean_var_cuda.tile_plan(*args)


@pytest.mark.parametrize("shape", [(3,), (2, 4), (1, 3), (0, 3)])
def test_aggr_rejects_mismatched_outputs(shape):
    csr = cp.array([0, 1], cp.int32), cp.array([1], cp.int32), cp.ones(1)
    args = _aggr_args(cp.zeros(1, cp.int32), 3, mask=cp.ones(1, cp.bool_))
    with pytest.raises(ValueError, match="sparse_aggr"):
        _aggr_cuda.sparse_aggr(*csr, **args, out_sum=cp.zeros(shape), out_count=cp.zeros((2, 3)))


def test_grouped_positive_sums_on_nondefault_stream():
    clusters = np.arange(N_ROWS, dtype=np.int32) % 4
    clusters[::3] = -1
    clusters[clusters == 2] = 0  # empty group between two nonempty ones
    with cp.cuda.Stream(non_blocking=True) as stream:
        _check_ligrec(_csr(), clusters, ncls=4, stream=stream.ptr)


def test_minor_vectors_must_match():
    ptr, idx, data = _uniform_csr(1, dtype=cp.float64)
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
    cats, mask = cp.zeros(3, cp.int32), cp.ones(3, cp.bool_)
    (sums,) = _aggregate((ptr, idx, data), cats, (1, 3), mask=mask, is_csc=is_csc, mode="sum")
    assert_array_equal(sums, [[0.0, 0.0, 7.0]])


@pytest.fixture(scope="module", params=[False, True], ids=["sorted", "unsorted"])
def fractional_csr(request):
    ptr, idx, _ = _csr(unsorted=request.param)
    # Integer test inputs would hide differences in the order of addition.
    data = np.random.default_rng(42).standard_normal(idx.size)
    return ptr, idx, data


def test_mean_var_repeatable(fractional_csr):
    _, idx, data = fractional_csr
    sums, squares = _mean_var(fractional_csr)
    assert_allclose(sums, np.bincount(idx, data, minlength=N_COLS), rtol=1e-12, atol=1e-12)
    assert_allclose(squares, np.bincount(idx, data**2, minlength=N_COLS), rtol=1e-12)


def test_nanmean_repeatable(fractional_csr):
    _check_nanmean(fractional_csr, np.arange(N_COLS) % 3 != 1, tol=1e-12)


def test_qc_repeatable(fractional_csr):
    ptr, idx, values = fractional_csr
    data = values.astype(np.float32)
    sums, counts = _qc_genes((ptr, idx, data))
    assert_allclose(sums, np.bincount(idx, data, minlength=N_COLS), rtol=2e-6, atol=2e-5)
    assert_array_equal(counts, np.bincount(idx, data != 0, minlength=N_COLS))


@pytest.mark.parametrize(("is_csc", "n_groups"), [(False, 3), (True, 3), (True, 17), (True, 513)])
def test_sparse_aggr_repeatable(fractional_csr, is_csc, n_groups):
    # Interpret the same compressed arrays as CSC of the transpose.
    n_cells, n_genes = (N_COLS, N_ROWS) if is_csc else (N_ROWS, N_COLS)
    rows = np.arange(n_cells, dtype=np.int32)
    cats = rows % n_groups
    if is_csc:
        # Exercise repeated group codes in a warp with and without shared bins.
        cats[::3] = 0
    _check_grouped(fractional_csr, cats, (n_groups, n_genes), mask=rows % 7 != 0, is_csc=is_csc, tol=1e-12)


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
    assert_array_equal(total, [sum(values)])
    assert_array_equal(squared, [sum(x * x for x in values)])


def test_packed_grouped_fractional_tiled():
    ptr, idx, raw = _csr()
    values = (raw.astype(np.float64) + 4) / 8
    # A negative integer forces a retry through packed tiles. Column 1
    # crosses the 512-unit carry boundary in both sums and squares.
    values[0] = -1
    values[idx == 1] = 2.125
    groups = np.arange(N_ROWS, dtype=np.int32) % 3
    _check_grouped((ptr, idx, values), groups, (3, N_COLS), mask=np.ones(N_ROWS, bool))


def test_ordered_reduction_chunk_tail():
    # The last chunk is shorter than a warp and adds to existing outputs.
    n = 2**22 + 7
    idx = cp.arange(n, dtype=cp.int32) % 1024
    data = cp.full(n, -0.5, cp.float32)
    total, squared = _mean_var((None, idx, data), n_cols=1024, fill=1.0)
    counts = np.full(1024, n // 1024)
    counts[: n % 1024] += 1
    assert_array_equal(total, 1 - counts / 2)
    assert_array_equal(squared, 1 + counts / 4)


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
    sums, counts, squares = _aggregate((ptr, idx, data), cats, (2, width), mask=mask)
    expected = np.zeros((2, width))
    expected[:] = np.bincount(cats[:full_rows][mask[:full_rows]])[:, None]
    expected[1, :3] += 1
    expected[0, 5:7] += 1
    assert_array_equal(counts, expected)
    assert_array_equal(sums, -expected / 2)
    assert_array_equal(squares, expected / 4)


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
    csr = _gpu_csr((ptr, idx, values))

    def run():
        sums, masked = cp.full(n, cp.nan, cp.float32), cp.full(n, cp.nan, cp.float32)
        counts = cp.full(n, -1, cp.int32)
        _qc_dask_cuda.sparse_qc_csr_cells(*csr, sums_cells=sums, cell_ex=counts, n_cells=n)
        _qc_cuda.sparse_qc_csr_sub(*csr, sums_cells=masked, mask=cp.asarray(mask), n_cells=n)
        return sums, counts, masked

    sums, counts, masked = _repeat(run)
    assert_array_equal(sums, np.bincount(rows, values))
    assert_array_equal(counts, np.bincount(rows, values != 0))
    assert_array_equal(masked, np.bincount(rows, values * mask[idx]))


def test_signed_cancellation_preserves_low_bits():
    residual = 2.0**-46
    values = np.array([255.5, -256, 0.5 + residual])
    sums, _ = _mean_var((np.arange(4, dtype=np.int32), np.zeros(3, np.int32), values), n_cols=1)
    assert_array_equal(sums, [residual])


def test_grouped_default_stream_waits_for_cupy():
    # Deliberately queue a fill on an independent stream before a native
    # call that uses the legacy default stream.
    rows = 256
    ptr, idx, data = _uniform_csr(rows)
    out = cp.zeros((1, 64))
    cp.cuda.get_current_stream().synchronize()
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        data.fill(2)
        _aggr_cuda.sparse_aggr(ptr, idx, data, **_aggr_args(idx, 64), out_sum=out)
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
    kwargs = _aggr_args(cp.zeros(2, cp.int32), 2)
    _aggr_cuda.sparse_aggr(Producer(ptr), idx, Producer(data), out_sum=Producer(out), **kwargs)
    assert_array_equal(out.get(), [[1.5, 2.5]])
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
    ptr, idx, data = _uniform_csr(rows, value=value)
    sq = cp.zeros((1, cols))
    count = cp.zeros_like(sq) if with_count else None
    _aggr_cuda.sparse_aggr(ptr, idx, data, **_aggr_args(idx, cols), out_sqsum=sq, out_count=count)
    expected = float(rows * int(value * 2**25) ** 2) * 2.0**-50
    assert float(sq[0, 0]) == expected
    if with_count:
        assert int(count[0, 0]) == rows


@pytest.mark.parametrize(("rows", "width", "value"), [(4096, 16, 511), (65536, 1, 15.875), (2048, 64, -15.875)])
def test_grouped_packed_limits(rows, width, value):
    # Overflow of the 12-bit count must force a full retry. Fractional
    # inputs exercise carries in the direct kernel and the tiny flat scan.
    ptr, idx, data = _uniform_csr(rows, width, value=value)
    if rows <= 2048:
        idx.fill(0)
    cats = cp.zeros(rows, cp.int32)
    results = _aggregate((ptr, idx, data), cats, (1, width))
    expected = np.bincount(idx.get(), minlength=width)
    for result, factor in zip(results, (value, 1, value**2), strict=True):
        assert_array_equal(result[0], expected * factor)


@pytest.mark.parametrize("with_count", [False, True])
def test_grouped_fixed_point_square_carries(with_count):
    # Duplicate columns force repeated 2**14 carries. An empty group
    # and zeros exercise both the count and the square output layouts.
    # Keep 4,096 entries and enough empty rows to bypass the tiny kernel.
    rows = 2049
    ptr = cp.minimum(cp.arange(rows + 1, dtype=cp.int32) * 256, 4096)
    idx = cp.zeros(4096, cp.int32)
    data = cp.tile(cp.array([16, -16, 0.25, 0, 0.5, 0, -0.75, 4], cp.float32), 512)
    data[0] = 0.25 + 2.0**-25
    cats, mask = cp.zeros(rows, cp.int32), cp.ones(rows, bool)
    mode = "all" if with_count else "var"
    result = _aggregate((ptr, idx, data), cats, (2, 256), mask=mask, mode=mode)
    values = data.get().astype(np.float64)
    expected = {"out_sum": values.sum(), "out_sqsum": values @ values, "out_count": np.count_nonzero(values)}
    for name, out in zip(_PLANES[mode], result, strict=True):
        assert_allclose(out[0, 0], expected[name], rtol=1e-14)
        assert np.count_nonzero(out) == 1

    # A caller with existing totals must keep them, including on retry.
    kwargs = _aggr_args(cats, 256, mask=mask)
    sums, squares = cp.ones((2, 256)), cp.ones((2, 256))
    _aggr_cuda.sparse_aggr(ptr, idx, data, out_sum=sums, out_sqsum=squares, **kwargs)
    assert_allclose(sums.get(), result[0] + 1, rtol=1e-14)
    assert_allclose(squares.get(), result[-1] + 1, rtol=1e-14)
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
    _check_grouped((ptr, idx, data), cats, (groups, cols), mask=mask, fill=3.0, reset=reset, mode="sum", tol=1e-12)


@pytest.mark.parametrize("is_csc", [False, True])
def test_empty_sparse_reset(is_csc):
    compressed = cp.zeros(4, cp.int32), cp.empty(0, cp.int32), cp.empty(0)
    results = _aggregate(compressed, cp.zeros(3, cp.int32), (2, 3), is_csc=is_csc, fill=cp.nan, reset=True)
    for out in results:
        assert not np.count_nonzero(out)


@pytest.mark.parametrize("n_genes", [32768, 32769])
def test_sparse_grouped_workspace(n_genes):
    # A handful of entries should not need a scratch plane per output.
    n = 64
    csr = _uniform_csr(n)
    cats = cp.arange(n, dtype=cp.int32)
    sums, counts, squares = (cp.empty((n, n_genes)) for _ in range(3))
    alloc = cp.cuda.get_allocator()

    def limited(nbytes):
        if nbytes > 4 * 2**20:
            raise MemoryError("excessive scratch for 64 nonzeros")
        return alloc(nbytes)

    args = _aggr_args(cats, n_genes)
    with cp.cuda.using_allocator(limited):
        _aggr_cuda.sparse_aggr(*csr, **args, out_sum=sums, out_count=counts, out_sqsum=squares, reset=True)
    for out in (sums, counts, squares):
        assert cp.count_nonzero(out) == n
        cp.testing.assert_array_equal(out[:, 0], cp.ones(n))


def test_sparse_reset_rejects_input_alias():
    data = cp.array([1.0, 2.0])
    csr = cp.array([0, 2], cp.int32), cp.arange(2, dtype=cp.int32), data
    args = _aggr_args(cp.zeros(1, cp.int32), 2)
    with pytest.raises(ValueError, match="overlap"):
        _aggr_cuda.sparse_aggr(*csr, **args, out_sum=data.reshape(1, 2), reset=True)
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

    sums, nans = _nanmean((ptr, idx, values), mask, initial=(3.0, 2))
    expected = np.full(cols, 3.0)
    expected[[0, 4096, 1, 2, 4099]] += np.array([1023.75, 512.5, 0.25, 3.5, 1]) * rows
    if retry:
        expected[4099] -= 1.5
    assert_array_equal(sums, expected)
    assert_array_equal(nans, 2 + rows * (np.arange(cols) == 2))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["raw", "fixed", "duplicate", "additive"])
@pytest.mark.parametrize("sum_only", [True, False])
def test_direct_grouped_limits(dtype, kind, sum_only):
    # At the row limit all the packed lanes approach their bounds. The
    # fractional case wraps both totals and the low count bits repeatedly.
    rows, cols = 4095, 17
    row = np.full(cols, 511 if kind == "raw" else 15.875, dtype)
    row[:3] = [-511, 0, 1] if kind == "raw" else [0.375, 0, 8]
    ptr = np.arange(rows + 1, dtype=np.int32) * cols
    idx = np.arange(rows * cols, dtype=np.int32) % cols
    if kind == "duplicate":
        idx[-1] = idx[-2]
    prefill = ("out_sum", (0, 0), 2.5) if kind == "additive" else None
    csr = ptr, idx, np.tile(row, rows)
    _check_grouped(csr, np.zeros(rows, np.int32), (1, cols), mode="sum" if sum_only else "all", prefill=prefill)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("fractional", [True, False])
def test_cached_moment_carries(dtype, fractional):
    # All keys compete for one slot. Both a cached subtotal and a direct
    # global update can wrap. The winning column can change on each call.
    values = [0.75, 4.5, 15.875, 3.125] if fractional else [2**31, 400_001, 2**23, 1]
    _check_cached_moments(dtype, values)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cached_signed_moments(dtype):
    # Repeated keys collide in the cache. Cover simultaneous wraps of
    # both lanes, cancellation, and both endpoints of the signed range.
    _check_cached_moments(dtype, [-(2**31), -1, 2**31, -400_001, 2**31, -2, -1, 400_000])


def _check_cached_moments(dtype, values):
    n = 1 << 20
    keys = np.arange(4, dtype=np.int32) * 2048
    repeats = n // len(values)
    csr = cp.array([0, n], cp.int32), cp.tile(cp.asarray(keys), n // 4), cp.tile(cp.array(values, dtype), repeats)
    for power, result in enumerate(_mean_var(csr, n_cols=8192), 1):
        # Keep integer squares exact until the final rounding to double.
        expected = np.zeros(8192)
        for i, key in enumerate(keys):
            expected[key] = sum(v**power for v in values[i::4]) * repeats
        assert_array_equal(result, expected)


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
    (sums,) = _aggregate((ptr, idx, data), cats, (3, cols), mode="sum")
    values = data.get().reshape(rows, cols)
    assert_array_equal(sums, [values[i::3].sum(axis=0) for i in range(3)])


@pytest.mark.parametrize(("rows", "cols", "dtype"), [(256, 256, cp.float64), (4096, 513, cp.float32)])
def test_direct_sum_capture(rows, cols, dtype):
    with cp.cuda.Stream(non_blocking=True) as stream:
        ptr, idx, data = _uniform_csr(rows, cols, dtype=dtype)
        args = _aggr_args(cp.arange(rows, dtype=cp.int32), cols)
        sums = cp.full((rows, cols), 3.0)
        stream.begin_capture()
        try:
            _aggr_cuda.sparse_aggr(ptr, idx, data, **args, out_sum=sums, stream=stream.ptr, reset=True)
        finally:
            graph = stream.end_capture()
        for value in (1, -0.125):
            data.fill(value)
            graph.launch(stream)
            assert_array_equal(sums.get(), value)


@pytest.mark.parametrize(("width", "cols", "dtype"), [(6, 64, cp.float32), (512, 512, cp.float64), (0, 64, cp.float32)])
@pytest.mark.parametrize("current", [False, True])
def test_sparse_reduction_capture(width, cols, dtype, current):
    # Check both an explicit stream and capture on CuPy's current stream.
    # Neither a DLPack handoff nor a host status read can occur in capture.
    rows = 3000
    csr = _uniform_csr(rows, width, dtype=dtype)
    _, idx, data = csr
    row = cp.arange(rows, dtype=cp.int32)
    cats, mask = row % 3, row % 5 != 0
    args = _aggr_args(cats, cols, mask=mask)
    groups = cp.zeros((3, cols))
    nan_sums, nans, gene_mask = cp.zeros(cols), cp.zeros(cols, cp.int32), cp.ones(cols, cp.bool_)
    sums, sq = cp.zeros(cols), cp.zeros(cols)
    cg, cc = cp.zeros(cols, cp.int32), cp.zeros(rows, cp.int32)
    genes, cells = cp.zeros(cols, dtype), cp.zeros(rows, dtype)
    qc = {"sums_cells": cells, "cell_ex": cc, "sums_genes": genes, "gene_ex": cg}
    stream = cp.cuda.Stream(non_blocking=True)
    cp.cuda.get_current_stream().synchronize()
    with stream if current else nullcontext():
        stream.begin_capture()
        try:
            _aggr_cuda.sparse_aggr(*csr, **args, out_sum=groups, stream=stream.ptr)
            _mean_var_cuda.mean_var_minor(idx, data, sums, sq, nnz=idx.size, stream=stream.ptr)
            _nanmean_cuda.nan_mean_minor(
                idx, data, means=nan_sums, nans=nans, mask=gene_mask, nnz=idx.size, stream=stream.ptr
            )
            _qc_cuda.sparse_qc_csr(*csr, **qc, n_cells=rows, stream=stream.ptr)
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
        assert_array_equal(cc.get(), width)
        assert_array_equal(cells.get(), width * value)
        assert_array_equal(cg.get(), 3 + rows * active)
        assert_array_equal(genes.get(), 3 + rows * active * value)
        assert_array_equal(sums.get(), 3 + rows * active * value)
        assert_array_equal(nan_sums.get(), sums.get())
        assert_array_equal(nans.get(), 3)
        assert_array_equal(sq.get(), 3 + rows * active * value**2)
        assert_array_equal(groups.get(), np.tile(3 + 800 * active * value, (3, 1)))


@pytest.mark.parametrize("second", [-1, 1])
def test_direct_sum_byte_overflow(second):
    # The repeated key wraps the byte-sized FP64 overflow counter exactly.
    n, cols = 65536, 1025
    idx = cp.tile(cp.array([0, second], cp.int32), n // 2)
    idx[-1] = 1
    csr = cp.array([0, n], cp.int32), idx, cp.full(n, 4.0)
    (sums,) = _aggregate(csr, cp.zeros(1, cp.int32), (1, cols), mode="sum")
    assert_array_equal(sums[0, :2], [2 * n, 4 if second < 0 else 2 * n])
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
    csr = ptr, cp.zeros(data.size, index_dtype), data
    prefill = ("out_sum", (0, 47), 0)
    (sums,) = _aggregate(
        csr, cp.zeros(1, cp.int32), (3, len(lengths)), is_csc=True, mode="sum", fill=1.0, prefill=prefill
    )
    expected = lengths * 511.75 + 1
    expected[5] = 1 - 7.125 * lengths[5]
    expected[15] = 1 - lengths[15] * 2.0**-24
    expected[47] = -(2.0**-55)
    assert_array_equal(sums[0], expected)
    assert_array_equal(sums[1:], 1)


@pytest.mark.parametrize("cols", [1, 32])
@pytest.mark.parametrize("sign", [1, -1])
def test_round_fractional_sum_once(cols, sign):
    values = cp.array([float(sign), 0.125, 0.125 + 5 * 2**-55])
    sums, _ = _nanmean((None, cp.zeros(3, cp.int32), values), cp.ones(cols, cp.bool_))
    assert sums[0].item() == float(sign + 0.25 + 5 * 2**-55)

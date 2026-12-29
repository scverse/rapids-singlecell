"""Cross-tile sparse reductions checked against stored entries, including duplicates."""

from __future__ import annotations

from contextlib import nullcontext

import cupy as cp
import numpy as np
import pytest
from cupyx.scipy import sparse
from numpy.testing import assert_allclose, assert_array_equal

from rapids_singlecell._cuda import _mean_var_cuda, _nanmean_cuda, _qc_cuda, _qc_dask_cuda
from rapids_singlecell.preprocessing._utils import _get_mean_var
from rapids_singlecell.tools._utils import _nan_mean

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


@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
def test_tiny_minor_tiles(index_dtype):
    # A partial final load and a one-column tile. Only column 512 needs
    # floating-point replay. Other tiles accumulate signed counts directly.
    rows, cols, width = 65, 513, 125
    ptr = np.arange(rows + 1, dtype=index_dtype) * width
    rng = np.random.default_rng(792)
    idx = rng.integers(cols - 1, size=(rows, width), dtype=index_dtype)
    values = rng.integers(-3, 5, size=idx.shape).astype(np.float32)
    idx[:, :7] = [512, 511, -1, 0, np.iinfo(index_dtype).max, 511, 512]
    values[:, :7] = [-0.125, -127, 99, 0, 99, 127, 128]
    idx, values = idx.ravel(), values.ravel()
    valid = (idx >= 0) & (idx < cols)
    csr = _gpu_csr((ptr, idx, values))
    row_sums, row_counts, sums, counts = _qc(csr, cols)
    assert_array_equal(row_sums, values.reshape(rows, width).sum(axis=1))
    assert_array_equal(row_counts, np.count_nonzero(values.reshape(rows, width), axis=1))
    mean_sums, squares = _mean_var(csr, n_cols=cols)
    for result, weight in [(sums, values), (counts, values != 0), (mean_sums, values), (squares, values**2)]:
        assert_array_equal(result, np.bincount(idx[valid], weight[valid], minlength=cols))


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


@pytest.mark.parametrize("args", [(-1, 1, 1, 16), (0, 0, 1, 16), (0, 1, 0, 16), (0, 1, 1, 0)])
def test_invalid_tile_plan(args):
    with pytest.raises(ValueError, match="tile_plan"):
        _mean_var_cuda.tile_plan(*args)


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


@pytest.mark.parametrize(("width", "cols", "dtype"), [(6, 64, cp.float32), (512, 512, cp.float64), (0, 64, cp.float32)])
@pytest.mark.parametrize("current", [False, True])
def test_sparse_reduction_capture(width, cols, dtype, current):
    # Check both an explicit stream and capture on CuPy's current stream.
    # Neither a DLPack handoff nor a host status read can occur in capture.
    rows = 3000
    csr = _uniform_csr(rows, width, dtype=dtype)
    _, idx, data = csr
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
        for out in (sums, sq, cg, cc, genes, cells, nan_sums, nans):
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


@pytest.mark.parametrize("cols", [1, 32])
@pytest.mark.parametrize("sign", [1, -1])
def test_round_fractional_sum_once(cols, sign):
    values = cp.array([float(sign), 0.125, 0.125 + 5 * 2**-55])
    sums, _ = _nanmean((None, cp.zeros(3, cp.int32), values), cp.ones(cols, cp.bool_))
    assert sums[0].item() == float(sign + 0.25 + 5 * 2**-55)


@pytest.mark.parametrize("storage", [sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize("layout", ["indptr", "indices", "data", "mixed_indices"])
def test_sparse_reductions_preserve_fp64(storage, layout):
    # The two values become identical when rounded to FP32.
    n = 2**24
    dense = cp.array([[n, n + 1], [n + 1, n]], dtype=cp.float64)
    x = storage(dense)
    if layout == "mixed_indices":
        x.indptr = x.indptr.astype(cp.int64)
    else:
        buf = getattr(x, layout)
        strided = cp.empty(buf.size * 2, dtype=buf.dtype)[::2]
        strided[:] = buf
        setattr(x, layout, strided)

    for axis in (0, 1):
        mean, var = _get_mean_var(x, axis=axis)
        cp.testing.assert_array_equal(mean, dense.mean(axis=axis))
        cp.testing.assert_array_equal(var, dense.var(axis=axis, ddof=1))
        cp.testing.assert_array_equal(_nan_mean(x, axis=axis), mean)

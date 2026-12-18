"""Exact reference cases for sparse normalized counts and accumulator retries."""

from __future__ import annotations

from contextlib import nullcontext

import cupy as cp
import numpy as np
import pytest

from rapids_singlecell._cuda import _aggr_cuda, _ligrec_cuda, _mean_var_cuda


def _reject_allocation(size):
    # These cases fit in the static workspace. A retry through the
    # generic reduction would allocate more scratch planes.
    raise AssertionError(f"Unexpected allocation of {size} bytes")


def _check_sums(data, *, groups=1, no_retry=False, **expected):
    """Treat each row as stored CSR entries, cycling through the expected columns."""
    rows, width = data.shape
    cols = np.size(expected["out_sum"])
    ptr = cp.arange(rows + 1, dtype=cp.int32) * width
    data = data.ravel()
    idx = cp.arange(data.size, dtype=cp.int32) % cols
    shape = (cols,) if groups is None else (groups, cols)
    if groups is not None:
        cats = cp.arange(rows, dtype=cp.int32) % groups
    reference = {key: np.broadcast_to(np.asarray(v, dtype=np.float64), shape) for key, v in expected.items()}

    for _ in range(3):
        planes = cp.zeros((len(expected), *shape), cp.float64)
        out = dict(zip(expected, planes, strict=True))
        with cp.cuda.using_allocator(_reject_allocation) if no_retry else nullcontext():
            if groups is None:
                _mean_var_cuda.mean_var_minor(idx, data, out["out_sum"], out["out_sqsum"], indptr=ptr, nnz=data.size)
            else:
                _aggr_cuda.sparse_aggr(
                    ptr, idx, data, cats=cats, mask=None, n_cells=rows, n_genes=cols, is_csc=False, **out
                )
        for key, result in out.items():
            np.testing.assert_array_equal(result.get().view(np.uint8), reference[key].view(np.uint8))


def _check(row, rows, mode, *, groups=1, no_retry=False):
    """Repeat one row so that the exact expected totals need only one multiplication."""
    x = row.astype(np.float64)
    n = rows // groups
    expected = {"out_sum": x * n}
    if mode != "sum":
        expected["out_sqsum"] = x * x * n
    if mode == "triple":
        expected["out_count"] = (x != 0) * n
    data = cp.tile(cp.asarray(row), (rows, 1))
    _check_sums(data, groups=None if mode == "mv" else groups, no_retry=no_retry, **expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["mv", "sum", "pair", "triple"])
def test_normalized_limits(dtype, mode):
    # The smallest square needs extra fractional bits. The largest term
    # contributes multiple whole words and leaves a remainder in each total.
    low = np.nextafter(dtype(0.125), dtype(1))
    high = np.nextafter(dtype(4096), dtype(0))
    row = np.array([low, 0.125, 0, 8.125, 32, 511.75, 1024, high], dtype=dtype)
    # 2**20 entries trigger the wide moments kernel. With 32 terms per
    # group the largest FP64 sum reaches 255 carries and the count wraps twice.
    _check(np.tile(row, 128), 1024, mode, groups=1 if mode == "mv" else 32)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_normalized_square_overflow(dtype):
    # The square exceeds the 96-bit accumulator in either fixed-point format.
    _check(np.array([0.5, 2048.5], dtype=dtype), 1 << 20, "mv")


@pytest.mark.parametrize("mode", ["sum", "pair", "triple"])
def test_normalized_group_overflow(mode):
    # Overflow a carry field with increments larger than one. The retry
    # must also restore the neighboring columns sharing the same word.
    row = np.tile([0.125, 4095.5, 0, 1.25], 8)
    _check(row, 2049, mode)


@pytest.mark.parametrize("width", [16, 256])
def test_short_fp32_group_sums(width):
    # Exactly 2**53 scaled units per group in both direct and cached updates.
    row = np.array([0.125, 16384, -16384, 1751.25], dtype=np.float32)
    _check(np.tile(row, width // row.size), 4096, "sum", no_retry=True)


@pytest.mark.parametrize("rows", [4095, 4096])
def test_integer_pair_count_wrap(rows):
    # Even without an output count the integer encoding uses 12 bits for it.
    _check(np.tile(np.array([511, -511, 1, 0], np.float32), 5), rows, "pair")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["pair", "triple"])
@pytest.mark.parametrize("low", [0.125, 0.5])
def test_odd_grouped_output(dtype, mode, low):
    # Two input ranges, empty neighbors and a last bin without a partner.
    # An empty bin still needs its neighbor's packed bits cleared.
    row = np.linspace(low, 7.875 if low < 0.5 else 15.875, 33, dtype=dtype)
    row[0] = np.nextafter(dtype(low), dtype(1))
    row[[1, 4]] = 0
    # Exercise the direct kernel in both precisions.
    _check(row, 4096, mode, no_retry=True)


def test_duplicate_group_count_wrap():
    # The low four bits and the sixteen carry bits of the count both wrap.
    nnz = 1 << 20
    _check_sums(cp.full((1, nnz), 0.125), out_sum=nnz / 8, out_sqsum=nnz / 64, out_count=nnz)


def test_capture_rejects_temporary_labels():
    # An implicit cast would leave a dangling device pointer on graph replay.
    csr = cp.arange(3, dtype=cp.int32), cp.zeros(2, cp.int32), cp.ones(2)
    cats = cp.zeros(2, cp.int64)
    out = cp.zeros((1, 1))
    stream = cp.cuda.Stream(non_blocking=True)
    stream.begin_capture()
    try:
        with pytest.raises(TypeError):
            _aggr_cuda.sparse_aggr(
                *csr, cats=cats, mask=None, n_cells=2, n_genes=1, is_csc=False, out_sum=out, stream=stream.ptr
            )
        with pytest.raises(TypeError):
            _ligrec_cuda.mean_sparse(*csr, clusters=cats, g=out, rows=2, ncls=1, stream=stream.ptr)
    finally:
        stream.end_capture()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["mv", "sum", "pair", "triple"])
@pytest.mark.parametrize("limits", [(0.061, 5.17), (0.63, 1751.05), (63.11, 175105.49)])
def test_normalized_with_integer_prefix(dtype, mode, limits):
    # Log-normalized, normalized and counts-per-million PBMC3k ranges.
    # A regular sampler that always visits the first 32 columns of
    # these power-of-two rows would select the integer path.
    row = np.geomspace(*limits, 1024, dtype=dtype)
    row[:32] = 12
    row[32], row[33] = limits[0], 0
    _check(row, 1024, mode, groups=1 if mode == "mv" else 32, no_retry=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["sum", "pair", "triple"])
def test_tiny_large_counts(dtype, mode):
    # The last column exceeds the 32-bit square accumulator, forcing
    # a retry. The other columns span the previous 127-count boundary.
    row = np.array([127, 128, -128, 419, -419, 2048], dtype=dtype)
    _check(row, 1024, mode)


def test_tiny_signed_fraction_after_integer_prefix():
    data = cp.ones((2048, 1), cp.float32)
    data[1024:] = -(2.0**-22)
    _check_sums(data, out_sum=1024 - 2**-12, out_sqsum=1024 + 2**-34)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_wide_moments_unsampled_underflow(dtype):
    # A sampled fraction rules out integer mode. The large value forces
    # scaling down far enough that both fractions round to zero, including
    # the unsampled contribution. A retry must recover both.
    n = 1 << 20
    idx = cp.zeros(n, cp.int32)
    data = cp.zeros(n, dtype)
    tiny = np.finfo(dtype).smallest_subnormal
    data[0] = 2.0**60
    idx[1], data[1] = 1, tiny
    idx[97], data[97] = 2, tiny
    sums, sq = cp.zeros(3), cp.zeros(3)
    _mean_var_cuda.mean_var_minor(idx, data, sums, sq, nnz=n)
    np.testing.assert_array_equal(sums.get(), [2.0**60, float(tiny), float(tiny)])
    np.testing.assert_array_equal(sq.get(), [2.0**120, float(tiny) ** 2, float(tiny) ** 2])


def test_tiny_sum_preserves_low_bits_after_cancellation():
    rows, cols = 2048, 64
    data = cp.ones((rows, cols), cp.float64)
    data[:, 0] = 0
    data[:4, 0] = cp.array([16384.0, 1 + 2.0**-52, -16384.0, -1.0])
    _check_sums(data, out_sum=[2.0**-52] + [rows] * (cols - 1))

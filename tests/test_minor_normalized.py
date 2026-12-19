"""Exact reference cases for sparse normalized counts and accumulator retries."""

from __future__ import annotations

from contextlib import nullcontext

import cupy as cp
import numpy as np
import pytest

from rapids_singlecell._cuda import _mean_var_cuda


def _reject_allocation(size):
    # These cases fit in the static workspace. A retry through the
    # generic reduction would allocate more scratch planes.
    raise AssertionError(f"Unexpected allocation of {size} bytes")


def _check(row, rows, *, no_retry=False):
    """Repeat one CSR row and compare the output bits to the exact totals."""
    cols = row.size
    ptr = cp.arange(rows + 1, dtype=cp.int32) * cols
    data = cp.tile(cp.asarray(row), rows)
    idx = cp.arange(data.size, dtype=cp.int32) % cols
    x = row.astype(np.float64)
    for _ in range(3):
        sums, squares = cp.zeros(cols), cp.zeros(cols)
        with cp.cuda.using_allocator(_reject_allocation) if no_retry else nullcontext():
            _mean_var_cuda.mean_var_minor(idx, data, sums, squares, indptr=ptr, nnz=data.size)
        for actual, expected in ((sums, x * rows), (squares, x * x * rows)):
            np.testing.assert_array_equal(actual.get().view(np.uint8), expected.view(np.uint8))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_normalized_limits(dtype):
    # The smallest square needs extra fractional bits. The largest term
    # contributes multiple whole words and leaves a remainder in each total.
    low = np.nextafter(dtype(0.125), dtype(1))
    high = np.nextafter(dtype(4096), dtype(0))
    row = np.array([low, 0.125, 0, 8.125, 32, 511.75, 1024, high], dtype=dtype)
    # 2**20 entries trigger the wide moments kernel.
    _check(np.tile(row, 128), 1024)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_normalized_square_overflow(dtype):
    # The square exceeds the 96-bit accumulator in either fixed-point format.
    _check(np.array([0.5, 2048.5], dtype=dtype), 1 << 20)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("limits", [(0.061, 5.17), (0.63, 1751.05), (63.11, 175105.49)])
def test_normalized_with_integer_prefix(dtype, limits):
    # Log-normalized, normalized and counts-per-million PBMC3k ranges.
    # A regular sampler that always visits the first 32 columns of
    # these power-of-two rows would select the integer path.
    row = np.geomspace(*limits, 1024, dtype=dtype)
    row[:32] = 12
    row[32], row[33] = limits[0], 0
    _check(row, 1024, no_retry=True)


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

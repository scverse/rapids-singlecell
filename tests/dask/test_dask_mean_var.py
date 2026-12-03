from __future__ import annotations

import cupy as cp
import dask
import dask.array as da
import numpy as np
import pytest
from cupyx.scipy import sparse as cusparse
from scanpy.datasets import pbmc3k, pbmc68k_reduced

import rapids_singlecell as rsc
from rapids_singlecell.preprocessing._utils import _get_mean_var, _merge_sparse_moments, _sparse_moments
from rapids_singlecell.tools._utils import _nan_mean
from testing.rapids_singlecell._helper import (
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
)

from ..test_score_genes import _create_sparse_nan_matrix  # noqa: TID252


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", [cp.float32, cp.float64])
@pytest.mark.parametrize("correction", [0, 1])
def test_mean_var(client, data_kind, axis, dtype, correction):
    if data_kind == "dense":
        adata = pbmc68k_reduced()
        adata.X = adata.X.astype(dtype)
        dask_data = adata.copy()
        dask_data.X = as_dense_cupy_dask_array(dask_data.X).persist()
        rsc.get.anndata_to_GPU(adata)
    elif data_kind == "sparse":
        adata = pbmc3k()
        adata.X = adata.X.astype(dtype)
        dask_data = adata.copy()
        dask_data.X = as_sparse_cupy_dask_array(dask_data.X).persist()
        rsc.get.anndata_to_GPU(adata)

    mean, var = _get_mean_var(adata.X, axis=axis, correction=correction)
    dask_mean, dask_var = _get_mean_var(dask_data.X, axis=axis, correction=correction)
    dask_mean, dask_var = dask_mean.compute(), dask_var.compute()

    cp.testing.assert_allclose(mean, dask_mean)
    cp.testing.assert_allclose(var, dask_var)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("correction", [0, 1])
def test_mean_var_csc(client, axis, correction):
    x = np.array([[0, 0, 0, 0, 0], [2, 0, 1, 5, 0], [0, 4, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=np.float32)
    X = da.from_array(cusparse.csc_matrix(cp.asarray(x)), chunks=(-1, 2), asarray=False)

    def fail_on_compute(*args, **kwargs):
        pytest.fail("_get_mean_var computed a Dask array")

    with dask.config.set(scheduler=fail_on_compute):
        mean, var = _get_mean_var(X, axis=axis, correction=correction)
    assert mean.chunks == var.chunks == (X.chunks[1 - axis],)
    assert mean.dtype == var.dtype == np.float64
    mean, var = dask.compute(mean, var)
    cp.testing.assert_allclose(mean, x.mean(axis=axis, dtype=np.float64))
    cp.testing.assert_allclose(var, x.var(axis=axis, ddof=correction, dtype=np.float64))


def test_mean_var_csc_duplicate_entries(client):
    data = cp.array([1.5, 2.0, -0.5, 4.0], dtype=cp.float64)
    indices = cp.array([0, 0, 2, 1], dtype=cp.int32)
    indptr = cp.array([0, 3, 4], dtype=cp.int32)
    block = cusparse.csc_matrix((data, indices, indptr), shape=(3, 2))
    X = da.from_array(block, chunks=block.shape, asarray=False)

    mean, var = dask.compute(*_get_mean_var(X))
    expected = np.array([[3.5, 0], [0, 4], [-0.5, 0]])
    cp.testing.assert_allclose(mean, expected.mean(axis=0))
    cp.testing.assert_allclose(var, expected.var(axis=0, ddof=1))
    assert block.nnz == 4


def test_constant_csc_variance(client):
    values = cp.full((3, 1), 0.7885489358200289, dtype=cp.float64)
    x = cusparse.csc_matrix(values)
    chunked = da.from_array(x, chunks=(-1, 1), asarray=False)
    cp.testing.assert_array_equal(_get_mean_var(x)[1], [0])
    cp.testing.assert_array_equal(_get_mean_var(chunked)[1].compute(), [0])
    cp.testing.assert_allclose(rsc.pp.scale(chunked, zero_center=True).compute(), 0, atol=1e-15)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("axis", [0, 1])
def test_nearly_constant_sparse_variance(client, fmt, axis):
    value = 0.1
    adjacent = np.nextafter(value, np.inf)
    values = np.column_stack(([value] * 5, [value, adjacent, adjacent, adjacent, adjacent], [0, 3, 0, 0, 0]))
    if axis == 1:
        values = values.T
    x = getattr(cusparse, f"{fmt}_matrix")(cp.asarray(values))
    chunked = da.from_array(x, chunks=(2, -1) if fmt == "csr" else (-1, 2), asarray=False)
    expected = (values - np.take(values, [0], axis=axis)).var(axis=axis, ddof=1)
    cp.testing.assert_allclose(_get_mean_var(x, axis=axis)[1], expected, atol=0)
    cp.testing.assert_allclose(_get_mean_var(chunked, axis=axis)[1].compute(), expected, atol=0)
    if axis == 0:
        scaled = rsc.pp.scale(chunked, zero_center=False).compute()
        cp.testing.assert_array_equal(scaled[:, 0].data, values[:, 0])


def test_sparse_row_variance_memory(client):
    n = 1 << 16
    rows = cp.arange(0, n, 4, dtype=cp.int32)
    indptr = cp.arange(17, dtype=cp.int32) * (rows.size // 16)
    parts = []
    for j in range(5):
        data = cp.full(rows.size, j + 1, dtype=cp.float32)
        block = cusparse.csc_matrix((data, rows + j % 4, indptr), shape=(n, 16))
        parts.append(da.from_array(block, chunks=block.shape, asarray=False))
    x = da.concatenate(parts, axis=1)
    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=12 << 20)
    with cp.cuda.using_allocator(pool.malloc):
        mean, var = dask.compute(*_get_mean_var(x, axis=1))
    expected_mean = np.tile([6, 2, 3, 4], n // 4) / 80
    expected_squared = np.tile([26, 4, 9, 16], n // 4)
    cp.testing.assert_allclose(mean, expected_mean)
    cp.testing.assert_allclose(var, (expected_squared - 80 * expected_mean**2) / 79)


@pytest.mark.parametrize("array_type", ["csr", "dense"])
@pytest.mark.parametrize("percent_nan", [0, 0.3])
def test_sparse_nanmean(client, array_type, percent_nan):
    """Needs to be fixed"""
    R, C = 100, 50

    # sparse matrix with nan
    S = _create_sparse_nan_matrix(R, C, percent_zero=0.3, percent_nan=percent_nan)
    S = S.astype(cp.float64)
    A = S.toarray()
    A = rsc.get.X_to_GPU(A)

    if array_type == "dense":
        S = as_dense_cupy_dask_array(A).persist()
    else:
        S = as_sparse_cupy_dask_array(S).persist()

    cp.testing.assert_allclose(_nan_mean(A, 1).ravel(), (_nan_mean(S, 1)).ravel().compute())
    cp.testing.assert_allclose(_nan_mean(A, 0).ravel(), (_nan_mean(S, 0)).ravel().compute())


def test_merge_sparse_moments_empty_and_zero_chunks(client):
    empty_block = _sparse_moments(cusparse.csr_matrix((0, 3), dtype=cp.float64), (0,))
    merged_empty = _merge_sparse_moments([empty_block, empty_block], (0,))
    assert merged_empty[0] == 0
    assert merged_empty[1] is None
    assert merged_empty[2].shape == merged_empty[3].shape == (3,)
    assert merged_empty[2].dtype == merged_empty[3].dtype == cp.float64

    val = 1e8 + 0.1
    x_with_empty = da.concatenate(
        [
            da.from_array(cusparse.csr_matrix((0, 2), dtype=cp.float64), chunks=(0, 2), asarray=False),
            da.from_array(cusparse.csr_matrix(cp.full((5, 2), val, dtype=cp.float64)), chunks=(5, 2), asarray=False),
        ],
        axis=0,
    )
    mean, var = _get_mean_var(x_with_empty, axis=0)
    cp.testing.assert_array_equal(mean.compute(), [val, val])
    cp.testing.assert_array_equal(var.compute(), [0.0, 0.0])

    x_zero_and_const = da.concatenate(
        [
            da.from_array(cusparse.csr_matrix((5, 2), dtype=cp.float64), chunks=(5, 2), asarray=False),
            da.from_array(cusparse.csr_matrix(cp.full((5, 2), 1e8, dtype=cp.float64)), chunks=(5, 2), asarray=False),
        ],
        axis=0,
    )
    mean, var = _get_mean_var(x_zero_and_const, axis=0)
    expected = np.vstack([np.zeros((5, 2)), np.full((5, 2), 1e8)])
    cp.testing.assert_allclose(mean.compute(), expected.mean(axis=0))
    cp.testing.assert_allclose(var.compute(), expected.var(axis=0, ddof=1))

    shifted = cusparse.csr_matrix(cp.full((100_000, 1), 1e8, dtype=cp.float64))
    unshifted = cusparse.csr_matrix(cp.array([[1e8], [1e8 + 100.0]], dtype=cp.float64))
    assert _sparse_moments(unshifted, (0,))[1] is None
    x_mixed_origin = da.concatenate(
        [
            da.from_array(shifted, chunks=shifted.shape, asarray=False),
            da.from_array(unshifted, chunks=unshifted.shape, asarray=False),
        ],
        axis=0,
    )
    mean, var = _get_mean_var(x_mixed_origin, axis=0)
    true_var = (100.0**2 * (1.0 - 1.0 / 100_002.0)) / 100_001.0
    cp.testing.assert_allclose(mean.compute(), [1e8 + 100.0 / 100_002.0])
    cp.testing.assert_allclose(var.compute(), [true_var], rtol=1e-3)


@pytest.mark.parametrize(("fmt", "axis"), [("csr", 0), ("csc", 1)])
def test_merge_sparse_moments_mixed_features(client, fmt, axis):
    next_val = np.nextafter(1e8, np.inf)
    part1 = np.array(
        [
            [1e8, 1e8, 1e8, 1.0, 0.0, np.inf],
            [1e8, next_val, 1e8, 2.0, 0.0, 1.0],
            [1e8, 1e8, 1e8, 3.0, 0.0, 2.0],
        ],
        dtype=np.float64,
    )
    part2 = np.array(
        [
            [1e8, 1e8, 0.0, 4.0, 0.0, 3.0],
            [1e8, next_val, 0.0, 5.0, 0.0, 4.0],
        ],
        dtype=np.float64,
    )
    if axis == 1:
        part1, part2 = part1.T, part2.T
    empty_shape = (0, part1.shape[1]) if axis == 0 else (part1.shape[0], 0)
    cls = cusparse.csr_matrix if fmt == "csr" else cusparse.csc_matrix
    X = da.concatenate(
        [
            da.from_array(cls(empty_shape, dtype=cp.float64), chunks=empty_shape, asarray=False),
            da.from_array(cls(cp.asarray(part1)), chunks=part1.shape, asarray=False),
            da.from_array(cls(cp.asarray(part2)), chunks=part2.shape, asarray=False),
        ],
        axis=axis,
    )
    mean, var = _get_mean_var(X, axis=axis)
    mean, var = mean.compute(), var.compute()
    full = np.concatenate([part1, part2], axis=axis)
    finite = full[:, :5] if axis == 0 else full[:5, :]
    ref_mean = finite.mean(axis=axis)
    ref_var = (finite - np.take(finite, [0], axis=axis)).var(axis=axis, ddof=1)
    cp.testing.assert_allclose(mean[:5], ref_mean)
    cp.testing.assert_allclose(var[:5], ref_var, atol=0)
    assert var[0] == 0.0
    assert cp.isinf(mean[5])

from __future__ import annotations

import cupy as cp
import dask
import dask.array as da
import numpy as np
import pytest
from cupyx.scipy import sparse as cusparse
from scanpy.datasets import pbmc3k, pbmc68k_reduced

import rapids_singlecell as rsc
from rapids_singlecell.preprocessing._utils import _get_mean_var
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


def test_mean_var_empty_chunk_and_bool(client):
    x_bool = np.array([[True, False], [True, True], [False, True]], dtype=bool)
    X_bool = da.from_array(cusparse.csc_matrix(cp.asarray(x_bool)), chunks=(-1, 1), asarray=False)
    mean, var = dask.compute(*_get_mean_var(X_bool, axis=0))
    cp.testing.assert_allclose(mean, x_bool.mean(axis=0, dtype=np.float64))
    cp.testing.assert_allclose(var, x_bool.var(axis=0, ddof=1, dtype=np.float64))

    part = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)
    X_empty = da.concatenate(
        [
            da.from_array(cusparse.csr_matrix((0, 2), dtype=cp.float64), chunks=(0, 2), asarray=False),
            da.from_array(cusparse.csr_matrix(cp.asarray(part)), chunks=(3, 2), asarray=False),
        ],
        axis=0,
    )
    mean, var = dask.compute(*_get_mean_var(X_empty, axis=0))
    cp.testing.assert_allclose(mean, part.mean(axis=0))
    cp.testing.assert_allclose(var, part.var(axis=0, ddof=1))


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
    from rapids_singlecell.tools._utils import _nan_mean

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

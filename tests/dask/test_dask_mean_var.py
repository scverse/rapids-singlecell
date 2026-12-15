from __future__ import annotations

import cupy as cp
import dask
import dask.array as da
import numpy as np
import pytest
from cupyx.scipy import sparse as cusparse
from scanpy.datasets import pbmc3k, pbmc68k_reduced
from scipy.sparse import csc_matrix

import rapids_singlecell as rsc
from rapids_singlecell.preprocessing._utils import _get_mean_var
from testing.rapids_singlecell._helper import (
    as_csc_cupy_dask_array,
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
    forbid_dask_compute,
)

from ..test_score_genes import _create_sparse_nan_matrix  # noqa: TID252


@pytest.mark.parametrize("data_kind", ["sparse", "csc", "dense"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", [cp.float32, cp.float64])
@pytest.mark.parametrize("correction", [0, 1])
def test_mean_var(client, data_kind, axis, dtype, correction):
    if data_kind == "dense":
        adata = pbmc68k_reduced()
        adata.X = adata.X.astype(dtype)
        dask_data = adata.copy()
        dask_data.X = as_dense_cupy_dask_array(dask_data.X).persist()
    else:
        adata = pbmc3k()
        adata.X = adata.X.astype(dtype)
        dask_data = adata.copy()
        to_dask = as_csc_cupy_dask_array if data_kind == "csc" else as_sparse_cupy_dask_array
        dask_data.X = to_dask(dask_data.X).persist()
    rsc.get.anndata_to_GPU(adata)

    mean, var = _get_mean_var(adata.X, axis=axis, correction=correction)
    with forbid_dask_compute("_get_mean_var computed a Dask array"):
        dask_mean, dask_var = _get_mean_var(dask_data.X, axis=axis, correction=correction)
    assert dask_mean.chunks == dask_var.chunks == (dask_data.X.chunks[1 - axis],)
    assert dask_mean.dtype == dask_var.dtype == np.float64
    dask_mean, dask_var = dask.compute(dask_mean, dask_var)

    cp.testing.assert_allclose(mean, dask_mean)
    cp.testing.assert_allclose(var, dask_var)


def test_mean_var_empty_chunk_and_bool(client):
    x_bool = np.array([[True, False], [True, True], [False, True]], dtype=bool)
    # cuSPARSE denseToSparse cannot convert a dense boolean array.
    X_bool = as_csc_cupy_dask_array(csc_matrix(x_bool), chunks=(-1, 1))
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


def test_sparse_row_variance_memory(client, cupy_pool):
    n = 1 << 16
    rows = cp.arange(0, n, 4, dtype=cp.int32)
    indptr = cp.arange(17, dtype=cp.int32) * (rows.size // 16)
    parts = [
        da.from_array(
            cusparse.csc_matrix((cp.full(rows.size, j + 1, dtype=cp.float32), rows + j % 4, indptr), shape=(n, 16)),
            chunks=(n, 16),
            asarray=False,
        )
        for j in range(5)
    ]
    x = da.concatenate(parts, axis=1)
    cupy_pool.set_limit(size=cupy_pool.used_bytes() + (12 << 20))
    mean, var = dask.compute(*_get_mean_var(x, axis=1))
    expected_mean = np.tile([6, 2, 3, 4], n // 4) / 80
    expected_squared = np.tile([26, 4, 9, 16], n // 4)
    cp.testing.assert_allclose(mean, expected_mean)
    cp.testing.assert_allclose(var, (expected_squared - 80 * expected_mean**2) / 79)


@pytest.mark.parametrize("array_type", ["csr", "csc", "dense"])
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
    elif array_type == "csc":
        S = as_csc_cupy_dask_array(S).persist()
    else:
        S = as_sparse_cupy_dask_array(S).persist()

    cp.testing.assert_allclose(_nan_mean(A, 1).ravel(), (_nan_mean(S, 1)).ravel().compute())
    cp.testing.assert_allclose(_nan_mean(A, 0).ravel(), (_nan_mean(S, 0)).ravel().compute())

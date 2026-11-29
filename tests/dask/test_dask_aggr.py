from __future__ import annotations

import cupy as cp
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from cupyx.scipy import sparse as cusparse
from scanpy.datasets import pbmc3k_processed
from scipy import sparse

import rapids_singlecell as rsc
from testing.rapids_singlecell._helper import (
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
)


@pytest.mark.parametrize("axis", ["obs", "var"])
@pytest.mark.parametrize("chunks", [(3, -1), (-1, 2), (3, 2)])
def test_dask_csc_aggregate(client, axis, chunks):
    values = np.arange(56, dtype=np.float32).reshape(8, 7) % 5
    X = sparse.csc_matrix(values)
    adata = AnnData(rsc.get.X_to_GPU(da.from_array(X, chunks=chunks)))
    reference = AnnData(rsc.get.X_to_GPU(X))
    for data in (adata, reference):
        frame = getattr(data, axis)
        frame["group"] = pd.Categorical(np.arange(len(frame)) % 2)
        frame["selected"] = np.arange(len(frame)) % 3 != 0
    opts = {"by": "group", "axis": axis, "func": ["sum", "sq_sum", "count_nonzero", "mean", "var"], "mask": "selected"}
    result = rsc.get.aggregate(adata, **opts, dof=0, split_every=3)
    expected = rsc.get.aggregate(reference, **opts, dof=0)
    for name in opts["func"]:
        cp.testing.assert_allclose(result.layers[name], expected.layers[name])


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("dtype", [np.float64, np.bool_])
@pytest.mark.parametrize("metrics", [("sum", "mean"), ("count_nonzero", "sq_sum")])
def test_sparse_aggregate_duplicates_and_zeros(client, fmt, dtype, metrics, monkeypatch):
    values = np.array([1, 2, -2, 3, 4, 0], dtype=dtype)
    X = sparse.csc_matrix((values, [0, 1, 1, 1, 3, 2], [0, 3, 6]), shape=(4, 2)).asformat(fmt)
    dense = X.toarray().astype(float)
    expected = {
        "sum": dense.sum(axis=0),
        "mean": dense.mean(axis=0),
        "count_nonzero": np.count_nonzero(dense, axis=0),
        "sq_sum": (dense**2).sum(axis=0),
    }
    gpu = rsc.get.X_to_GPU(X)
    distributed = rsc.get.X_to_GPU(da.from_array(X, chunks=(2, 1)))
    if metrics == ("sum", "mean") and dtype != np.bool_:
        monkeypatch.setattr(
            "rapids_singlecell.get._aggregated._sum_sparse_duplicates",
            lambda _: pytest.fail("unnecessary coalescing"),
        )
    for matrix, return_sparse in ((X, False), (gpu, False), (gpu, True), (distributed, False)):
        data = AnnData(matrix)
        data.obs["group"] = pd.Categorical(["a", "a", "a", "a"])
        result = rsc.get.aggregate(data, "group", metrics, return_sparse=return_sparse)
        for key in metrics:
            value = result.layers[key]
            cp.testing.assert_array_equal(value.toarray() if return_sparse else value, expected[key][None, :])
    assert X.nnz == gpu.nnz == 6


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
@pytest.mark.parametrize("use_mask", [True, False])
def test_dask_aggr(client, data_kind, use_mask):
    adata_1 = pbmc3k_processed()
    adata_2 = pbmc3k_processed()

    if data_kind == "sparse":
        adata_1 = adata_1.raw.to_adata()
        adata_2 = adata_2.raw.to_adata()
        adata_1.X = cusparse.csr_matrix(adata_1.X.astype(np.float64))
        adata_2.X = as_sparse_cupy_dask_array(adata_2.X.astype(np.float64))
    elif data_kind == "dense":
        adata_1.X = cp.array(adata_1.X.astype(np.float64))
        adata_2.X = as_dense_cupy_dask_array(adata_2.X.astype(np.float64))
    else:
        raise ValueError(f"Unknown data_kind {data_kind}")
    if use_mask:
        mask = adata_1.obs.louvain == "Megakaryocytes"
    else:
        mask = None

    out_in_memory = rsc.get.aggregate(
        adata_2,
        by="louvain",
        func=["sum", "mean", "var", "count_nonzero"],
        mask=mask,
    )
    out_dask = rsc.get.aggregate(
        adata_1,
        by="louvain",
        func=["sum", "mean", "var", "count_nonzero"],
        mask=mask,
    )
    for i in range(4):
        c = ["sum", "mean", "var", "count_nonzero"][i]
        a = out_in_memory.layers[c]
        b = out_dask.layers[c]
        cp.testing.assert_allclose(a, b)


@pytest.mark.parametrize("as_dask_array", [as_dense_cupy_dask_array, as_sparse_cupy_dask_array])
def test_dask_aggr_masked_mean_var(client, as_dask_array):
    X = np.array(
        [
            [1, 2],
            [3, 6],
            [100, 100],
            [2, 4],
            [4, 8],
            [200, 200],
        ],
        dtype=np.float32,
    )
    obs = pd.DataFrame(
        {
            "group": pd.Categorical(["a", "a", "a", "b", "b", "b"]),
            "mask": [True, True, False, True, True, False],
        },
        index=[str(i) for i in range(6)],
    )
    adata = AnnData(X=as_dask_array(X), obs=obs)

    result = rsc.get.aggregate(adata, by="group", func=["mean", "var"], mask="mask")

    cp.testing.assert_allclose(result.layers["mean"], cp.array([[2, 4], [3, 6]], dtype=cp.float64))
    cp.testing.assert_allclose(result.layers["var"], cp.array([[2, 8], [2, 8]], dtype=cp.float64))

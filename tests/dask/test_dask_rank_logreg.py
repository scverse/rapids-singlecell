from __future__ import annotations

import cupy as cp
import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scanpy.datasets import pbmc3k_processed, pbmc68k_reduced
from scipy import sparse

import rapids_singlecell as rsc
from testing.rapids_singlecell._helper import (
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
)

A = pytest.importorskip("anndata.acc").A


@pytest.mark.parametrize("chunks", [(11, -1), (-1, 3), (11, 3)], ids=["rows", "columns", "tiled"])
def test_logreg_dask_csc(dist_client, chunks, monkeypatch):
    from cuml.dask.linear_model import LogisticRegression

    groups = np.arange(68) % 4
    counts = np.random.default_rng(15).poisson(0.8, size=(len(groups), 13)).astype(np.float64)
    counts[np.arange(len(groups)), groups] += 3
    group_order = ["2", "0", "3"]
    mask = np.arange(counts.shape[1]) % 4 != 1
    fit = LogisticRegression.fit

    def check_partitions(model, X, y):
        assert X.numblocks[0] > 1 and X.numblocks[1] == 1
        assert X.chunks[0] == y.chunks[0]
        return fit(model, X, y)

    monkeypatch.setattr(LogisticRegression, "fit", check_partitions)
    results = []
    for source, layout in [(sparse.csr_matrix(counts), (11, -1)), (sparse.csc_matrix(counts), chunks)]:
        adata = AnnData(rsc.get.X_to_GPU(da.from_array(source, chunks=layout)))
        adata.obs["group"] = pd.Categorical(groups.astype(str))
        with dask.config.set({"array.chunk-size": "768 B"}):
            rsc.tl.rank_genes_groups(adata, "group", groups=group_order, method="logreg", mask=mask, tol=1e-8)
        results.append(adata.uns["rank_genes_groups"])

    expected, actual = results
    assert actual["names"].dtype.names == tuple(group_order)
    for group in group_order:
        np.testing.assert_array_equal(actual["names"][group], expected["names"][group])
        np.testing.assert_allclose(actual["scores"][group], expected["scores"][group], atol=1e-4, rtol=1e-5)


def _compare_top_genes(result1, result2, top_n=10, min_overlap=9):
    """
    Compare top N genes between two rank_genes_groups results.

    Parameters
    ----------
    result1, result2 : dict
        Results from rank_genes_groups with 'names' key
    top_n : int
        Number of top genes to compare
    min_overlap : int
        Minimum number of overlapping genes required

    Returns
    -------
    bool
        True if overlap meets minimum threshold for all groups
    """
    groups1 = result1["names"].dtype.names
    groups2 = result2["names"].dtype.names

    if set(groups1) != set(groups2):
        return False

    for group in groups1:
        top_genes1 = set(result1["names"][group][:top_n])
        top_genes2 = set(result2["names"][group][:top_n])
        overlap = len(top_genes1.intersection(top_genes2))

        if overlap < min_overlap:
            return False

    return True


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
@pytest.mark.parametrize("dtype", [cp.float32, cp.float64])
def test_rank_genes_groups_logreg(dist_client, data_kind, dtype):
    if data_kind == "dense":
        adata = pbmc68k_reduced()
        adata.X = adata.X.astype(dtype)
        dask_data = adata.copy()
        dask_data.X = as_dense_cupy_dask_array(dask_data.X).persist()
        rsc.get.anndata_to_GPU(adata)
        groupby = "bulk_labels"
    elif data_kind == "sparse":
        adata = pbmc3k_processed()
        org_var_names = adata.var_names
        adata = adata.raw.to_adata()
        adata = adata[:, org_var_names].copy()
        adata.X = adata.X.astype(dtype)
        dask_data = adata.copy()
        dask_data.X = as_sparse_cupy_dask_array(dask_data.X).persist()
        rsc.get.anndata_to_GPU(adata)
        groupby = "louvain"

    rsc.tl.rank_genes_groups(adata, groupby=groupby, method="logreg", use=A.X)
    rsc.tl.rank_genes_groups(dask_data, groupby=groupby, method="logreg", use=A.X)

    assert _compare_top_genes(adata.uns["rank_genes_groups"], dask_data.uns["rank_genes_groups"])

from __future__ import annotations

import cupy as cp
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData

import rapids_singlecell as rsc

pytestmark = pytest.mark.filterwarnings("ignore:The function rank_genes_groups_logreg is deprecated:FutureWarning")


def test_rank_genes_groups_with_renamed_categories():
    adata = sc.datasets.blobs(n_variables=4, n_centers=3, n_observations=200)
    assert np.allclose(adata.X[1], [9.214668, -2.6487126, 4.2020774, 0.51076424])
    adata.obs.blobs = adata.obs.blobs.astype("category")
    # for method in ['logreg', 't-test']:

    rsc.tl.rank_genes_groups_logreg(adata, "blobs")
    assert adata.uns["rank_genes_groups"]["names"].dtype.names == ("0", "1", "2")
    assert adata.uns["rank_genes_groups"]["names"][0].tolist() == ("1", "3", "0")

    adata.rename_categories("blobs", ["Zero", "One", "Two"])
    assert adata.uns["rank_genes_groups"]["names"][0].tolist() == ("1", "3", "0")

    rsc.tl.rank_genes_groups_logreg(adata, "blobs")
    assert adata.uns["rank_genes_groups"]["names"][0].tolist() == ("1", "3", "0")
    assert adata.uns["rank_genes_groups"]["names"].dtype.names == ("Zero", "One", "Two")


def test_rank_genes_groups_with_renamed_categories_use_rep():
    adata = sc.datasets.blobs(n_variables=4, n_centers=3, n_observations=200)
    assert np.allclose(adata.X[1], [9.214668, -2.6487126, 4.2020774, 0.51076424])
    adata.obs.blobs = adata.obs.blobs.astype("category")

    adata.layers["to_test"] = adata.X.copy()
    adata.X = adata.X[::-1, :]

    rsc.tl.rank_genes_groups_logreg(adata, "blobs", use="layers.to_test")
    assert adata.uns["rank_genes_groups"]["names"].dtype.names == ("0", "1", "2")
    assert adata.uns["rank_genes_groups"]["names"][0].tolist() == ("1", "3", "0")

    rsc.tl.rank_genes_groups_logreg(adata, "blobs")
    assert not adata.uns["rank_genes_groups"]["names"][0].tolist() == ("3", "1", "0")


def test_rank_genes_groups_with_unsorted_groups():
    adata = sc.datasets.blobs(n_variables=10, n_centers=5, n_observations=200)
    adata._sanitize()
    adata.rename_categories("blobs", ["Zero", "One", "Two", "Three", "Four"])
    bdata = adata.copy()
    rsc.tl.rank_genes_groups_logreg(adata, "blobs", groups=["Zero", "One", "Three"])
    rsc.tl.rank_genes_groups_logreg(bdata, "blobs", groups=["One", "Three", "Zero"])
    array_ad = pd.DataFrame(adata.uns["rank_genes_groups"]["scores"]["Three"]).to_numpy()
    array_bd = pd.DataFrame(bdata.uns["rank_genes_groups"]["scores"]["Three"]).to_numpy()
    np.testing.assert_equal(array_ad, array_bd)


@pytest.mark.parametrize("n_groups", [2, 3])
def test_logreg_as_many_genes_as_groups(n_groups):
    # Gene i marks group i, so a transposed coefficient matrix is visible.
    codes = np.tile(np.arange(n_groups), 40)
    rng = np.random.default_rng(0)
    # Unequal effects keep the coefficient matrix from being symmetric.
    X = np.eye(n_groups, dtype=np.float32)[codes] * (np.arange(n_groups, dtype=np.float32) + 1)
    X += rng.random(X.shape, dtype=np.float32)
    # An uninformative gene gives the same model a nonsquare matrix.
    wide = np.c_[X, np.zeros(len(X), dtype=np.float32)]
    obs = pd.DataFrame({"group": pd.Categorical([f"g{c}" for c in codes])}, index=[str(i) for i in range(len(X))])
    results = []
    for values in (X, wide):
        adata = AnnData(cp.asarray(values), obs=obs)
        rsc.tl.rank_genes_groups(adata, "group", method="logreg")
        res = adata.uns["rank_genes_groups"]
        results.append({g: dict(zip(res["names"][g], res["scores"][g], strict=True)) for g in res["names"].dtype.names})
    square, padded = results
    for group, scores in square.items():
        assert len(scores) == n_groups
        for gene, score in scores.items():
            np.testing.assert_allclose(score, padded[group][gene], rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(("dtype", "n_groups"), [(bool, 3), (np.int8, 130)])
def test_logreg_small_dtype_labels(dtype, n_groups):
    codes = np.tile(np.arange(n_groups), 6)
    X = np.eye(n_groups, dtype=dtype)[codes]
    X = np.c_[X, np.zeros(len(X), dtype=dtype)]
    groups = [f"g{i:03d}" for i in range(n_groups)]
    obs = pd.DataFrame({"group": pd.Categorical([groups[c] for c in codes])}, index=[str(i) for i in range(len(X))])
    adata = AnnData(cp.asarray(X), obs=obs)
    rsc.tl.rank_genes_groups(adata, "group", method="logreg")
    top = adata.uns["rank_genes_groups"]["names"][0].tolist()
    assert list(top) == [str(i) for i in range(n_groups)]

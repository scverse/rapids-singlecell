from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from cupyx.scipy import sparse as cp_sparse
from scanpy.datasets import pbmc68k_reduced
from scipy import sparse

import rapids_singlecell as rsc
from rapids_singlecell.tools._clustering import _create_graph
from testing.rapids_singlecell._helper import (
    as_dense_cupy_dask_array,
    as_dense_dask_array,
    as_sparse_cupy_dask_array,
    as_sparse_dask_array,
)

A = pytest.importorskip("anndata.acc").A

# `tl.louvain` is deprecated; only `test_louvain_deprecated` expects the warning
pytestmark = pytest.mark.filterwarnings("ignore:The function louvain is deprecated:FutureWarning")


@pytest.fixture
def adata_neighbors():
    return pbmc68k_reduced()


def test_louvain_deprecated(adata_neighbors):
    with pytest.warns(FutureWarning, match=r"louvain is deprecated.*tl\.leiden") as record:
        rsc.tl.louvain(adata_neighbors)
    (warning,) = (w for w in record if "louvain is deprecated" in str(w.message))
    # attributed to the caller, so a decorator stacked above `@deprecated` shows up here
    assert Path(warning.filename).samefile(__file__)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32"])
@pytest.mark.parametrize("use_weights", [True, False])
def test_leiden_dtype(adata_neighbors, dtype, use_weights):
    if dtype == "int32":
        with pytest.raises(ValueError):
            rsc.tl.leiden(adata_neighbors, use_weights=use_weights, dtype=dtype)
    else:
        rsc.tl.leiden(adata_neighbors, use_weights=use_weights, dtype=dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32"])
@pytest.mark.parametrize("use_weights", [True, False])
def test_louvain_dtype(adata_neighbors, dtype, use_weights):
    if dtype == "int32":
        with pytest.raises(ValueError):
            rsc.tl.louvain(adata_neighbors, use_weights=use_weights, dtype=dtype)
    else:
        rsc.tl.louvain(adata_neighbors, use_weights=use_weights, dtype=dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_create_graph_dtype(adata_neighbors, dtype):
    g = _create_graph(adata_neighbors.obsp["connectivities"], dtype, use_weights=True)
    df = g.view_edge_list()
    assert df.weight.dtype == dtype


@pytest.mark.parametrize("key", ["leiden", "louvain"])
def test_clustering_subset(adata_neighbors, key):
    if key == "leiden":
        clustering = rsc.tl.leiden
    else:
        clustering = rsc.tl.louvain
    clustering(adata_neighbors, out=A.obs[key])

    for c in adata_neighbors.obs[key].unique():
        cells_in_c = adata_neighbors.obs[key] == c
        ncells_in_c = adata_neighbors.obs[key].value_counts().loc[c]
        key_sub = str(key) + "_sub"
        clustering(
            adata_neighbors,
            restrict_to=(key, [c]),
            out=A.obs[key_sub],
        )
        # Get new clustering labels
        new_partition = adata_neighbors.obs[key_sub]

        cat_counts = new_partition[cells_in_c].value_counts()

        # Only original cluster's cells assigned to new categories
        assert cat_counts.sum() == ncells_in_c

        # Original category's cells assigned only to new categories
        nonzero_cat = cat_counts[cat_counts > 0].index
        common_cat = nonzero_cat.intersection(adata_neighbors.obs[key].cat.categories)
        assert len(common_cat) == 0


@pytest.mark.parametrize("clustering_function", [rsc.tl.leiden, rsc.tl.louvain])
@pytest.mark.parametrize("resolution", [0.1, [0.5, 1.0]])
def test_clustering_resolution(adata_neighbors, clustering_function, resolution):
    adata = adata_neighbors.copy()
    clustering_function(adata, out=A.obs["test_clustering"], resolution=resolution)
    if isinstance(resolution, list):
        for r in resolution:
            assert f"test_clustering_{r}" in adata.obs.columns
        assert isinstance(adata.uns["test_clustering"]["modularity"], list)
        assert len(adata.uns["test_clustering"]["modularity"]) == len(resolution)
        assert adata.uns["test_clustering"]["params"]["resolution"] == resolution
    else:
        assert "test_clustering" in adata.obs.columns
        assert isinstance(adata.uns["test_clustering"]["modularity"], float)
        assert adata.uns["test_clustering"]["params"]["resolution"] == resolution


def test_kmeans_basic(adata_neighbors):
    rsc.tl.kmeans(adata_neighbors)
    assert adata_neighbors.obs["kmeans"].nunique() == 8


@pytest.mark.parametrize(
    "matrix",
    [
        sparse.csr_matrix,
        cp_sparse.csr_matrix,
        as_dense_dask_array,
        as_sparse_dask_array,
        as_dense_cupy_dask_array,
        as_sparse_cupy_dask_array,
    ],
    ids=["scipy", "cupyx", "dask-numpy", "dask-scipy", "dask-cupy", "dask-cupyx"],
)
def test_kmeans_small_panel(matrix):
    values = np.repeat([[0, 0, 1], [0, 20, 1]], 10, axis=0).astype(np.float32)
    x = matrix(sparse.csr_matrix(values))
    adata = AnnData(x)
    labels = rsc.tl.kmeans(adata, n_clusters=2, out=True)

    np.testing.assert_array_equal(labels == labels[0], np.arange(adata.n_obs) < 10)
    assert adata.X is x
    assert "X_pca" not in adata.obsm


@pytest.mark.parametrize("matrix", [sparse.csr_matrix, as_dense_cupy_dask_array, as_sparse_cupy_dask_array])
def test_kmeans_explicit_pcs_on_small_panel(matrix):
    values = np.random.default_rng(42).poisson(1.0, size=(40, 6)).astype(np.float32)
    adata = AnnData(matrix(values))
    rsc.tl.kmeans(adata, n_pcs=2)
    scores = adata.obsm["X_pca"]
    assert scores.shape == (40, 2)
    rsc.tl.kmeans(adata, n_pcs=1)
    assert adata.obsm["X_pca"] is scores


def test_kmeans_sparse_representation_selection():
    raw = np.arange(60, dtype=np.float32).reshape(20, 3)
    embedding = np.arange(1080, dtype=np.float32).reshape(20, 54)
    adata = AnnData(sparse.csr_matrix(raw))
    with patch("cuml.cluster.KMeans") as kmeans:
        fit = kmeans.return_value.fit
        fit.return_value.labels_ = np.zeros(adata.n_obs, dtype=int)
        adata.layers["counts"] = sparse.csr_matrix(raw + 1)
        rsc.tl.kmeans(adata, n_pcs=None)
        rsc.tl.kmeans(adata, use=A.X, n_pcs=1)
        rsc.tl.kmeans(adata, use=A.layers["counts"], n_pcs=1)
        assert "X_pca" not in adata.obsm
        adata.obsm["X_pca"] = sparse.csr_matrix(embedding)
        rsc.tl.kmeans(adata)
        rsc.tl.kmeans(adata, use=A.obsm["X_pca"], n_pcs=2)
        rsc.tl.kmeans(adata, n_pcs=0)
    inputs = [raw, raw, raw + 1, embedding[:, :50], embedding[:, :2], raw]
    for call, expected in zip(fit.call_args_list, inputs, strict=True):
        np.testing.assert_array_equal(call.args[0], expected)
    assert sparse.issparse(adata.obsm["X_pca"])


def test_kmeans_zero_pcs_with_explicit_embedding():
    adata = AnnData(np.eye(10, dtype=np.float32))
    adata.obsm["custom"] = adata.X[:, :3]
    with pytest.raises(ValueError, match=r"n_pcs=0.*obsm"):
        rsc.tl.kmeans(adata, use=A.obsm["custom"], n_pcs=0)


def test_kmeans_use_out(adata_neighbors):
    labels = rsc.tl.kmeans(adata_neighbors, n_clusters=4, use=A.obsm["X_pca"], out=True)
    assert isinstance(labels, pd.Categorical)
    rsc.tl.kmeans(adata_neighbors, n_clusters=4, use="obsm.X_pca", out=A.obs["km"])
    assert (adata_neighbors.obs["km"].to_numpy() == labels).all()
    with pytest.warns(FutureWarning, match="key_added"):
        rsc.tl.kmeans(adata_neighbors, n_clusters=4, key_added="km_old")
    assert "km_old" in adata_neighbors.obs


def test_leiden_deprecated_params(adata_neighbors):
    with pytest.warns(FutureWarning, match="obsp"), pytest.warns(FutureWarning, match="key_added"):
        rsc.tl.leiden(adata_neighbors, obsp="connectivities", key_added="old")
    assert "old" in adata_neighbors.obs
    assert "old" in adata_neighbors.uns
    with pytest.raises(TypeError, match="Pass only one"), pytest.warns(FutureWarning):
        rsc.tl.leiden(adata_neighbors, use=A.obsp["connectivities"], obsp="connectivities")

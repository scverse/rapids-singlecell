from __future__ import annotations

from pathlib import Path

import cupy as cp
import numpy as np
import pytest
import scanpy as sc
from anndata import AnnData

import rapids_singlecell as rsc

HERE = Path(__file__).parent


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(("sparse_format", "density"), [("csr", 0.6), ("csc", 0.05), ("csc", 0.6)])
def test_regress_out_ordinal(dtype, sparse_format, density):
    from scipy.sparse import random

    adata = AnnData(random(1000, 100, density=density, format=sparse_format))
    rsc.get.anndata_to_GPU(adata)
    adata.X = adata.X.astype(dtype)
    adata.obs["percent_mito"] = np.random.rand(adata.X.shape[0])
    adata.obs["n_counts"] = adata.X.sum(axis=1).get()

    X = adata.X.toarray().get()
    result = rsc.pp.regress_out(adata, ["n_counts", "percent_mito"], out=True)
    if sparse_format == "csc" and density == 0.05:
        assert result.flags.f_contiguous
    assert result.dtype == adata.X.dtype
    cp.testing.assert_array_equal(adata.X.toarray(), X)
    design = np.c_[np.ones(adata.n_obs), adata.obs[["n_counts", "percent_mito"]]]
    expected = X - design @ np.linalg.lstsq(design, X, rcond=None)[0]
    cp.testing.assert_allclose(result, expected, atol=1e-5 if dtype == "float32" else 1e-7)

    adata.obs.loc[adata.obs_names[0], "percent_mito"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        rsc.pp.regress_out(adata, "percent_mito")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_regress_out_layer(dtype):
    from scipy.sparse import random

    adata = AnnData(random(1000, 100, density=0.6, format="csr"))
    rsc.get.anndata_to_GPU(adata)
    adata.X = adata.X.astype(dtype)
    adata.obs["percent_mito"] = np.random.rand(adata.X.shape[0])
    adata.obs["n_counts"] = adata.X.sum(axis=1).get()
    adata.layers["counts"] = adata.X.copy()

    single = rsc.pp.regress_out(adata, ["n_counts", "percent_mito"], out=True)
    assert adata.X.shape == single.shape

    with (
        pytest.warns(FutureWarning, match="argument layer"),
        pytest.warns(FutureWarning, match="argument keys"),
        pytest.warns(FutureWarning, match="argument inplace"),
        pytest.warns(FutureWarning, match="argument batchsize"),
    ):
        layer = rsc.pp.regress_out(
            adata,
            layer="counts",
            keys=["n_counts", "percent_mito"],
            batchsize=100,
            inplace=False,
        )
    cp.testing.assert_array_equal(single, layer)

    A = pytest.importorskip("anndata.acc").A

    rsc.pp.regress_out(adata, [A.obs["n_counts"], "percent_mito"], use="layers.counts", out=A.layers["r"])
    cp.testing.assert_array_equal(single, adata.layers["r"])


@pytest.mark.parametrize("container", ["ndarray", "Index"])
def test_regress_out_key_containers(container):
    import pandas as pd

    adata = sc.datasets.pbmc68k_reduced().raw.to_adata()[:200, :50].copy()
    rsc.get.anndata_to_GPU(adata)
    keys = ["n_counts", "percent_mito"]
    covariates = {"ndarray": np.array, "Index": pd.Index}[container](keys)
    expected = rsc.pp.regress_out(adata, keys, out=True)
    cp.testing.assert_array_equal(rsc.pp.regress_out(adata, covariates, out=True), expected)


def test_regress_out_gpu_references():
    A = pytest.importorskip("anndata.acc").A

    adata = sc.datasets.pbmc68k_reduced().raw.to_adata()[:200, :50].copy()
    rsc.get.anndata_to_GPU(adata)
    adata.obsm["X_pca"] = cp.asarray(adata.obsm["X_pca"])
    gene = adata.var_names[3]
    adata.obs["gene"] = adata.X[:, 3].toarray().ravel().get()
    adata.obs["pc"] = adata.obsm["X_pca"][:, 0].get()
    expected = rsc.pp.regress_out(adata, ["gene", "pc"], out=True)
    result = rsc.pp.regress_out(adata, [A.X[:, gene], A.obsm["X_pca"][:, 0]], out=True)
    cp.testing.assert_array_equal(result, expected)


def test_regress_out_rejects_array_reference():
    A = pytest.importorskip("anndata.acc").A

    adata = AnnData(cp.ones((5, 3), dtype=cp.float32), obsm={"X_pca": cp.ones((5, 2), dtype=cp.float32)})
    with pytest.raises(TypeError, match="References must be strings or AdRefs"):
        rsc.pp.regress_out(adata, A.obsm["X_pca"], out=True)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("sparse_format", ["csr", "csc", "dense", "dense_F"])
def test_regress_out_categorical(dtype, sparse_format, monkeypatch):
    import pandas as pd
    from scipy.sparse import random as sp_random

    # Small enough to need several blocks
    monkeypatch.setattr("rapids_singlecell.preprocessing._regress_out._BLOCK_ELEMENTS", 5000)
    if sparse_format.startswith("dense"):
        adata = AnnData(sp_random(1000, 100, density=0.6, format="csr").toarray())
    else:
        adata = AnnData(sp_random(1000, 100, density=0.6, format=sparse_format))
    adata.X = adata.X.astype(dtype)
    adata.obs["batch"] = pd.Categorical(np.random.choice(["a", "b", "c"], size=adata.n_obs))

    # scanpy reference
    adata_sc = adata.copy()
    sc.pp.regress_out(adata_sc, ["batch"])

    # rapids
    rsc.get.anndata_to_GPU(adata)
    if sparse_format == "dense_F":
        adata.X = cp.asfortranarray(adata.X)
    rsc.pp.regress_out(adata, ["batch"])
    if sparse_format == "csc":
        assert adata.X.flags.f_contiguous

    if dtype == "float32":
        cp.testing.assert_allclose(adata.X, cp.array(adata_sc.X), atol=1e-5)
    else:
        cp.testing.assert_allclose(adata.X, cp.array(adata_sc.X), atol=1e-7)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_regress_out_covariate_scale(dtype):
    adata = sc.datasets.pbmc68k_reduced()
    adata = adata.raw.to_adata()[:200, :200].copy()
    adata.obs["n_counts"] = adata.obs["n_counts"].to_numpy() * 100
    adata.obs["dependent"] = adata.obs["n_counts"].to_numpy() * 2
    rsc.get.anndata_to_GPU(adata)
    adata.X = adata.X.astype(dtype)
    rsc.pp.regress_out(adata, ["n_counts", "percent_mito", "dependent"])
    # Same reference as test_regress_out_reproducible: neither scaling nor a dependent covariate changes anything.
    tester = np.load(HERE / "_data/regress_test_small.npy")
    if dtype == "float32":
        cp.testing.assert_allclose(adata.X, tester, atol=1e-5)
    else:
        cp.testing.assert_allclose(adata.X, tester, atol=1e-7)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_regress_out_nearly_collinear(dtype):
    # The difference of the covariates explains z, even though its contribution
    # to the Gram matrix is close to float64 roundoff.
    x = np.tile([1.0, 1.0, -1.0, -1.0], 25_001)
    z = np.tile([1.0, -1.0, 1.0, -1.0], 25_001)
    adata = AnnData(cp.asarray(np.column_stack([1 + z, 2 + x]), dtype=dtype))
    adata.obs["x"] = x
    adata.obs["y"] = x + 2e-7 * z

    rsc.pp.regress_out(adata, ["x", "y"])

    cp.testing.assert_allclose(adata.X, 0, atol=1e-5 if dtype == "float32" else 1e-7)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("order", ["C", "F"])
def test_regress_out_reproducible(dtype, order):
    adata = sc.datasets.pbmc68k_reduced()
    adata = adata.raw.to_adata()[:200, :200].copy()
    rsc.get.anndata_to_GPU(adata)
    adata.X = cp.array(adata.X.toarray(), dtype=dtype, order=order)
    rsc.pp.regress_out(adata, ["n_counts", "percent_mito"])
    # This file was generated for scanpy version 1.10.3
    tester = np.load(HERE / "_data/regress_test_small.npy")
    if dtype == "float32":
        cp.testing.assert_allclose(adata.X, tester, atol=1e-5)
    else:
        cp.testing.assert_allclose(adata.X, tester, atol=1e-7)

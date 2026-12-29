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
def test_regress_out_ordinal(dtype):
    from scipy.sparse import random

    adata = AnnData(random(1000, 100, density=0.6, format="csr"))
    rsc.get.anndata_to_GPU(adata)
    adata.X = adata.X.astype(dtype)
    adata.obs["percent_mito"] = np.random.rand(adata.X.shape[0])
    adata.obs["n_counts"] = adata.X.sum(axis=1).get()

    result = rsc.pp.regress_out(adata, ["n_counts", "percent_mito"], out=True)
    X = adata.X.toarray().get().astype(np.float64)
    design = np.c_[np.ones(adata.n_obs), adata.obs[["n_counts", "percent_mito"]].to_numpy()]
    expected = X - design @ np.linalg.lstsq(design, X, rcond=None)[0]
    cp.testing.assert_allclose(result, expected, atol=1e-5 if dtype == "float32" else 1e-7)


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
    ):
        layer = rsc.pp.regress_out(
            adata,
            layer="counts",
            keys=["n_counts", "percent_mito"],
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
@pytest.mark.parametrize("sparse_format", ["csr", "csc", "dense"])
def test_regress_out_categorical(dtype, sparse_format):
    import pandas as pd
    from scipy.sparse import random as sp_random

    if sparse_format == "dense":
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
    rsc.pp.regress_out(adata, ["batch"])

    if dtype == "float32":
        cp.testing.assert_allclose(adata.X, cp.array(adata_sc.X), atol=1e-5)
    else:
        cp.testing.assert_allclose(adata.X, cp.array(adata_sc.X), atol=1e-7)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_regress_out_covariate_scale(dtype):
    adata = sc.datasets.pbmc68k_reduced()
    adata = adata.raw.to_adata()[:200, :200].copy()
    adata.obs["n_counts"] = adata.obs["n_counts"].to_numpy() * 100
    rsc.get.anndata_to_GPU(adata)
    adata.X = adata.X.astype(dtype)
    rsc.pp.regress_out(adata, ["n_counts", "percent_mito"])
    # Same reference as test_regress_out_reproducible: scaling changes nothing.
    tester = np.load(HERE / "_data/regress_test_small.npy")
    if dtype == "float32":
        cp.testing.assert_allclose(adata.X, tester, atol=1e-5)
    else:
        cp.testing.assert_allclose(adata.X, tester, atol=1e-7)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_regress_out_reproducible(dtype):
    adata = sc.datasets.pbmc68k_reduced()
    adata = adata.raw.to_adata()[:200, :200].copy()
    rsc.get.anndata_to_GPU(adata)
    adata.X = adata.X.astype(dtype)
    rsc.pp.regress_out(adata, ["n_counts", "percent_mito"])
    # This file was generated for scanpy version 1.10.3
    tester = np.load(HERE / "_data/regress_test_small.npy")
    if dtype == "float32":
        cp.testing.assert_allclose(adata.X, tester, atol=1e-5)
    else:
        cp.testing.assert_allclose(adata.X, tester, atol=1e-7)


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("covariates", ["batch", ["a", "b"]])
def test_regress_out_dense_in_place(order, covariates):
    """Neither path may allocate anything close to a second dense X."""
    import pandas as pd

    n_obs, n_genes = 100_001, 200
    rng = np.random.default_rng(0)
    obs = pd.DataFrame(
        {
            "a": rng.normal(size=n_obs) * 1000,
            "b": rng.random(n_obs),
            "batch": pd.Categorical(rng.choice(["x", "y", "z"], size=n_obs)),
        },
        index=np.arange(n_obs).astype(str),
    )
    X = rng.poisson(1.0, (n_obs, n_genes)).astype(np.float32)
    if covariates == "batch":
        design = pd.get_dummies(obs["batch"]).to_numpy(dtype=np.float64)
    else:
        design = np.c_[np.ones(n_obs), obs[covariates].to_numpy()]
    expected = X - design @ np.linalg.lstsq(design, X.astype(np.float64), rcond=None)[0]

    adata = AnnData(cp.array(X, order=order), obs=obs)
    assert adata.X.flags[f"{order}_CONTIGUOUS"]
    source = adata.X
    allocate, sizes = cp.cuda.get_allocator(), []

    def record(size):
        sizes.append(size)
        return allocate(size)

    with cp.cuda.using_allocator(record):
        rsc.pp.regress_out(adata, covariates)
    assert max(sizes) < X.nbytes / 4
    cp.testing.assert_allclose(adata.X, expected, atol=1e-5)
    cp.testing.assert_array_equal(source, adata.X)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_regress_out_dependent_covariates(dtype):
    adata = sc.datasets.pbmc68k_reduced().raw.to_adata()[:200, :50].copy()
    adata.obs["n_counts_2"] = adata.obs["n_counts"].to_numpy() * 2
    adata.obs["constant"] = 0.1
    rsc.get.anndata_to_GPU(adata)
    adata.X = adata.X.astype(dtype)
    expected = rsc.pp.regress_out(adata, ["n_counts", "percent_mito"], out=True)
    result = rsc.pp.regress_out(adata, ["n_counts", "percent_mito", "n_counts_2", "constant"], out=True)
    cp.testing.assert_allclose(result, expected, atol=1e-5 if dtype == "float32" else 1e-7)


def test_regress_out_missing_values():
    import pandas as pd

    obs = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": pd.Categorical(["x", None, "y"])}, index=list("123"))
    adata = AnnData(cp.ones((3, 2), dtype=cp.float32), obs=obs)
    with pytest.raises(ValueError, match="NaN"):
        rsc.pp.regress_out(adata, "a")
    with pytest.raises(ValueError):
        rsc.pp.regress_out(adata, "b")


@pytest.mark.parametrize("batchsize", ["all", 100])
def test_regress_out_batchsize_deprecated(batchsize):
    adata = sc.datasets.pbmc68k_reduced().raw.to_adata()[:200, :50].copy()
    rsc.get.anndata_to_GPU(adata)
    expected = rsc.pp.regress_out(adata, "n_counts", out=True)
    with pytest.warns(FutureWarning, match="argument batchsize"):
        result = rsc.pp.regress_out(adata, "n_counts", batchsize=batchsize, out=True)
    cp.testing.assert_array_equal(result, expected)

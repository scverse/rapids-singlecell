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

    # results using only one processor
    rapids = rsc.pp.regress_out(adata, ["n_counts", "percent_mito"], batchsize=100, out=True)
    assert adata.X.shape == rapids.shape

    # results using 8 processors
    cupy = rsc.pp.regress_out(adata, ["n_counts", "percent_mito"], batchsize="all", out=True)
    if dtype == "float32":
        cp.testing.assert_allclose(cupy, rapids, atol=1e-5)
    else:
        cp.testing.assert_allclose(cupy, rapids, atol=1e-7)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("batchsize", ["all", 100])
def test_regress_out_layer(dtype, batchsize):
    from scipy.sparse import random

    adata = AnnData(random(1000, 100, density=0.6, format="csr"))
    rsc.get.anndata_to_GPU(adata)
    adata.X = adata.X.astype(dtype)
    adata.obs["percent_mito"] = np.random.rand(adata.X.shape[0])
    adata.obs["n_counts"] = adata.X.sum(axis=1).get()
    adata.layers["counts"] = adata.X.copy()

    single = rsc.pp.regress_out(adata, ["n_counts", "percent_mito"], batchsize=batchsize, out=True)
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
            batchsize=batchsize,
            inplace=False,
        )
    cp.testing.assert_array_equal(single, layer)

    A = pytest.importorskip("anndata.acc").A

    rsc.pp.regress_out(
        adata, [A.obs["n_counts"], "percent_mito"], use="layers.counts", out=A.layers["r"], batchsize=batchsize
    )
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
@pytest.mark.parametrize("batchsize", ["all", 100])
def test_regress_out_covariate_scale(dtype, batchsize):
    adata = sc.datasets.pbmc68k_reduced()
    adata = adata.raw.to_adata()[:200, :200].copy()
    adata.obs["n_counts"] = adata.obs["n_counts"].to_numpy() * 100
    rsc.get.anndata_to_GPU(adata)
    adata.X = adata.X.astype(dtype)
    rsc.pp.regress_out(adata, ["n_counts", "percent_mito"], batchsize=batchsize)
    # Same reference as test_regress_out_reproducible: scaling changes nothing.
    tester = np.load(HERE / "_data/regress_test_small.npy")
    if dtype == "float32":
        cp.testing.assert_allclose(adata.X, tester, atol=1e-5)
    else:
        cp.testing.assert_allclose(adata.X, tester, atol=1e-7)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("batchsize", ["all", 100])
def test_regress_out_reproducible(dtype, batchsize):
    adata = sc.datasets.pbmc68k_reduced()
    adata = adata.raw.to_adata()[:200, :200].copy()
    rsc.get.anndata_to_GPU(adata)
    adata.X = adata.X.astype(dtype)
    rsc.pp.regress_out(adata, ["n_counts", "percent_mito"], batchsize=batchsize)
    # This file was generated for scanpy version 1.10.3
    tester = np.load(HERE / "_data/regress_test_small.npy")
    if dtype == "float32":
        cp.testing.assert_allclose(adata.X, tester, atol=1e-5)
    else:
        cp.testing.assert_allclose(adata.X, tester, atol=1e-7)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("sparse_format", ["csr", "csc", "dense"])
def test_regress_out_collinear_and_constant(dtype, sparse_format):
    from scipy.sparse import random as sp_random

    rng = np.random.default_rng(42)
    X_sp = sp_random(300, 64, density=0.35, format="csr", random_state=rng).astype(dtype)
    if sparse_format == "dense":
        X_in = X_sp.toarray()
    else:
        X_in = X_sp.asformat(sparse_format)

    adata = AnnData(X_in)
    c1 = rng.normal(size=adata.n_obs)
    adata.obs["c1"] = c1
    adata.obs["c2_collinear"] = 2.5 * c1 - 1.0
    adata.obs["c3_const"] = 7.0

    # Exact OLS reference using lstsq on [1, c1]
    design = np.column_stack([np.ones(adata.n_obs), c1])
    X_dense64 = X_sp.toarray().astype(np.float64)
    beta, *_ = np.linalg.lstsq(design, X_dense64, rcond=None)
    expected = (X_dense64 - design @ beta).astype(dtype)

    rsc.get.anndata_to_GPU(adata)
    res = rsc.pp.regress_out(adata, ["c1", "c2_collinear", "c3_const"], out=True)
    atol = 1e-5 if dtype == "float32" else 1e-10
    cp.testing.assert_allclose(res, expected, atol=atol)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("sparse_format", ["csr", "csc"])
def test_regress_out_sparse_non_canonical(dtype, sparse_format):
    import pandas as pd
    from cupyx.scipy import sparse as cupy_sparse

    rng = np.random.default_rng(7)
    n_obs, n_genes = 120, 40
    rows = rng.integers(0, n_obs, size=800)
    cols = rng.integers(0, n_genes, size=800)
    vals = rng.normal(size=800).astype(dtype)
    # Force duplicate entries so has_canonical_format is False
    rows = np.concatenate([rows, rows[:50]])
    cols = np.concatenate([cols, cols[:50]])
    vals = np.concatenate([vals, vals[:50]])

    X_coo = cupy_sparse.coo_matrix(
        (cp.asarray(vals), (cp.asarray(rows), cp.asarray(cols))),
        shape=(n_obs, n_genes),
    )
    X_sp = X_coo.tocsr() if sparse_format == "csr" else X_coo.tocsc()
    X_sp.has_canonical_format = False
    X_dense = X_sp.toarray()

    cov = rng.normal(size=(n_obs, 2))
    cats = pd.Categorical(rng.choice(["a", "b", "c"], size=n_obs))
    ad_sp = AnnData(X_sp, obs={"a": cov[:, 0], "b": cov[:, 1], "cat": cats})
    ad_dn = AnnData(X_dense, obs={"a": cov[:, 0], "b": cov[:, 1], "cat": cats})

    atol = 1e-5 if dtype == "float32" else 1e-10
    cp.testing.assert_allclose(
        rsc.pp.regress_out(ad_sp, ["a", "b"], out=True),
        rsc.pp.regress_out(ad_dn, ["a", "b"], out=True),
        atol=atol,
    )
    cp.testing.assert_allclose(
        rsc.pp.regress_out(ad_sp, ["cat"], out=True),
        rsc.pp.regress_out(ad_dn, ["cat"], out=True),
        atol=atol,
    )


@pytest.mark.parametrize("bad_batchsize", [0, -10])
def test_regress_out_invalid_batchsize(bad_batchsize):
    adata = AnnData(
        cp.ones((10, 4), dtype=cp.float32),
        obs={"c": np.arange(10, dtype=np.float32)},
    )
    with pytest.raises(ValueError, match="batchsize must be positive"):
        rsc.pp.regress_out(adata, ["c"], batchsize=bad_batchsize, out=True)

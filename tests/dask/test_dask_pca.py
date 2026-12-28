from __future__ import annotations

import cupy as cp
import dask.array as da
import numpy as np
import pytest
from anndata import AnnData
from cupyx.scipy import sparse as cusparse
from scanpy.datasets import pbmc3k, pbmc3k_processed
from scipy import sparse

import rapids_singlecell as rsc
from testing.rapids_singlecell._helper import (
    as_csc_cupy_dask_array,
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
    forbid_dask_compute,
)


def test_unknown_sparse_dask_solver():
    x = as_sparse_cupy_dask_array(np.eye(6))
    with (
        forbid_dask_compute("PCA read a chunk before validating the solver"),
        pytest.raises(ValueError, match="svd_solver.*lanzcos"),
    ):
        rsc.pp.pca(x, svd_solver="lanzcos")


def test_unknown_dense_dask_solver_without_centering():
    x = as_dense_cupy_dask_array(np.eye(6))
    with pytest.raises(ValueError, match="svd_solver.*lanzcos"):
        rsc.pp.pca(x, svd_solver="lanzcos", zero_center=False)


@pytest.mark.parametrize("use_csc", [True, False], ids=["csc", "dense"])
def test_pca_dask_gene_chunks_raise(client, use_csc):
    X = (
        as_csc_cupy_dask_array(cusparse.csc_matrix((12, 8), dtype=cp.float32), chunks=(-1, 4))
        if use_csc
        else da.from_array(cp.empty((12, 8), dtype=cp.float32), chunks=(-1, 4), asarray=False)
    )
    mask = np.array([True, False, False, False] * 2)
    adata = AnnData(X)
    adata.var["highly_variable"] = mask

    with forbid_dask_compute("PCA read a chunk before checking the layout"):
        with pytest.raises(ValueError, match="CSR or dense chunks along cells"):
            rsc.pp.pca(X, n_comps=2)
        with pytest.raises(ValueError, match="CSR or dense chunks along cells"):
            rsc.pp.pca(X, mask=mask, n_comps=1)
        with pytest.raises(ValueError, match="CSR or dense chunks along cells"):
            rsc.pp.pca(adata, n_comps=1)
        with pytest.raises(ValueError, match="CSR or dense chunks along cells"):
            rsc.pp.pca(adata, mask=da.from_array(mask), n_comps=1)


@pytest.mark.usefixtures("client")
@pytest.mark.parametrize("as_dask", [as_dense_cupy_dask_array, as_sparse_cupy_dask_array], ids=["dense", "csr"])
@pytest.mark.parametrize("zero_center", [True, False])
@pytest.mark.parametrize(("stride", "n_comps", "expected"), [(2, None, 50), (3, None, 39), (3, 5, 5)])
def test_pca_dask_unknown_rows(as_dask, zero_center, stride, n_comps, expected):
    values = np.random.default_rng(42).poisson(1.0, size=(120, 64)).astype(np.float64)
    keep = np.arange(len(values)) % stride == 0
    X = as_dask(values)
    filtered = X[da.from_array(cp.asarray(keep), chunks=X.chunks[0])]
    assert np.isnan(filtered.shape[0])

    kwargs = {"n_comps": n_comps, "zero_center": zero_center, "return_info": True, "dtype": "float64"}
    scores, components, ratio, variance = rsc.pp.pca(filtered, **kwargs)
    ref_scores, _, ref_ratio, ref_variance = rsc.pp.pca(as_dask(values[keep]), **kwargs)

    assert np.isnan(filtered.chunks[0]).all()
    assert scores.shape == (keep.sum(), expected)
    assert components.shape == (expected, values.shape[1])
    cp.testing.assert_allclose(cp.abs(scores.compute()), cp.abs(ref_scores.compute()), atol=1e-10)
    np.testing.assert_allclose(ratio, ref_ratio)
    np.testing.assert_allclose(variance, ref_variance)


@pytest.mark.usefixtures("client")
@pytest.mark.parametrize("as_mask", [False, True])
def test_pca_dask_unknown_genes(as_mask):
    values = np.random.default_rng(42).normal(size=(24, 12))
    keep = np.arange(values.shape[1]) % 2 == 0
    X = as_dense_cupy_dask_array(values)
    mask = da.from_array(cp.asarray(keep), chunks=X.chunks[1])
    if as_mask:
        adata = AnnData(X)
        rsc.pp.pca(adata, mask=mask)
        scores = adata.obsm["X_pca"]
        np.testing.assert_array_equal(adata.varm["PCs"][~keep], 0)
    else:
        filtered = X[:, mask]
        assert np.isnan(filtered.shape[1])
        scores = rsc.pp.pca(filtered)
        assert np.isnan(filtered.shape[1])

    expected = rsc.pp.pca(as_dense_cupy_dask_array(values[:, keep]))
    assert scores.shape == (len(values), keep.sum() - 1)
    cp.testing.assert_allclose(cp.abs(scores.compute()), cp.abs(expected.compute()))


@pytest.mark.usefixtures("client")
@pytest.mark.parametrize("as_dask", [as_dense_cupy_dask_array, as_sparse_cupy_dask_array], ids=["dense", "csr"])
def test_pca_dask_mask_after_lazy_gene_filter(as_dask):
    values = np.random.default_rng(42).poisson(1.0, size=(24, 12)).astype(np.float64)
    keep = np.arange(values.shape[1]) % 2 == 0
    X = as_dask(values)
    filtered = X[:, da.from_array(cp.asarray(keep), chunks=X.chunks[1])]
    mask = np.arange(keep.sum()) % 3 != 0
    with pytest.raises(ValueError, match="shape of the mask"):
        rsc.pp.pca(filtered, mask=keep)
    scores = rsc.pp.pca(filtered, mask=da.from_array(cp.asarray(mask)))
    expected = rsc.pp.pca(as_dask(values[:, keep][:, mask]))
    assert np.isnan(filtered.shape[1])
    assert scores.shape == (len(values), mask.sum() - 1)
    cp.testing.assert_allclose(cp.abs(scores.compute()), cp.abs(expected.compute()))


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
@pytest.mark.parametrize("zero_center", [True, False])
@pytest.mark.flaky(reruns=2, reruns_delay=5)
@pytest.mark.filterwarnings("ignore:Sending large graph:UserWarning")
def test_pca_dask(dist_client, data_kind, zero_center):
    adata_1 = pbmc3k_processed()
    adata_2 = pbmc3k_processed()

    if data_kind == "sparse":
        adata_1.X = sparse.csr_matrix(adata_1.X.astype(np.float64))
        adata_2.X = as_sparse_cupy_dask_array(adata_2.X.astype(np.float64))
    elif data_kind == "dense":
        adata_1.X = cp.array(adata_1.X.astype(np.float64))
        adata_2.X = as_dense_cupy_dask_array(adata_2.X.astype(np.float64))
    else:
        raise ValueError(f"Unknown data_kind {data_kind}")

    rsc.pp.pca(adata_1, svd_solver="full", zero_center=zero_center)
    rsc.pp.pca(adata_2, svd_solver="full", zero_center=zero_center)

    cp.testing.assert_allclose(
        np.abs(adata_1.obsm["X_pca"]),
        cp.abs(adata_2.obsm["X_pca"].compute()),
        rtol=1e-7,
        atol=1e-6,
    )

    cp.testing.assert_allclose(
        np.abs(adata_1.varm["PCs"]),
        np.abs(adata_2.varm["PCs"]),
        rtol=1e-7,
        atol=1e-6,
    )

    cp.testing.assert_allclose(
        np.abs(adata_1.uns["pca"]["variance_ratio"]),
        np.abs(adata_2.uns["pca"]["variance_ratio"]),
        rtol=1e-5,
        atol=1e-5,
    )


# ("full", 1e-7, 1e-6), ("jacobi", 1e-5, 1e-5),
@pytest.mark.parametrize(
    ("svd_solver", "rtol", "atol"),
    [("covariance_eigh", 1e-7, 1e-6)],
)
def test_pca_dask_dense_svd_solver(client, svd_solver, rtol, atol):
    adata_1 = pbmc3k_processed()
    adata_2 = pbmc3k_processed()

    adata_1.X = cp.array(adata_1.X.astype(np.float64))
    adata_2.X = as_dense_cupy_dask_array(adata_2.X.astype(np.float64))

    # Test results of full Dense PCA against DaskDensePCA with different svd solvers
    rsc.pp.pca(adata_1, svd_solver="full", zero_center=True)
    rsc.pp.pca(adata_2, svd_solver=svd_solver, zero_center=True)

    cp.testing.assert_allclose(
        np.abs(adata_1.obsm["X_pca"]),
        cp.abs(adata_2.obsm["X_pca"].compute()),
        rtol=rtol,
        atol=atol,
    )

    cp.testing.assert_allclose(
        np.abs(adata_1.varm["PCs"]),
        np.abs(adata_2.varm["PCs"]),
        rtol=rtol,
        atol=atol,
    )

    cp.testing.assert_allclose(
        np.abs(adata_1.uns["pca"]["variance_ratio"]),
        np.abs(adata_2.uns["pca"]["variance_ratio"]),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
@pytest.mark.flaky(reruns=2, reruns_delay=5)
def test_pca_dask_full_pipeline(client, data_kind):
    adata_1 = pbmc3k()
    adata_2 = pbmc3k()

    if data_kind == "sparse":
        adata_1.X = cusparse.csr_matrix(sparse.csr_matrix(adata_1.X.astype(np.float64)))
        adata_2.X = as_sparse_cupy_dask_array(adata_2.X.astype(np.float64))
    elif data_kind == "dense":
        adata_1.X = cp.array(adata_1.X.astype(np.float64).toarray())
        adata_2.X = as_dense_cupy_dask_array(adata_2.X.astype(np.float64).toarray())
    else:
        raise ValueError(f"Unknown data_kind {data_kind}")

    rsc.pp.filter_genes(adata_1, min_cells=500)
    rsc.pp.filter_genes(adata_2, min_cells=500)

    rsc.pp.normalize_total(adata_1, target_sum=1e4)
    rsc.pp.normalize_total(adata_2, target_sum=1e4)

    rsc.pp.log1p(adata_1)
    rsc.pp.log1p(adata_2)

    rsc.pp.pca(adata_1, svd_solver="full")
    rsc.pp.pca(adata_2, svd_solver="covariance_eigh")

    cp.testing.assert_allclose(
        np.abs(adata_1.obsm["X_pca"]),
        cp.abs(adata_2.obsm["X_pca"].compute()),
        rtol=1e-7,
        atol=1e-6,
    )

    cp.testing.assert_allclose(np.abs(adata_1.varm["PCs"]), np.abs(adata_2.varm["PCs"]), rtol=1e-7, atol=1e-6)

    cp.testing.assert_allclose(
        np.abs(adata_1.uns["pca"]["variance_ratio"]),
        np.abs(adata_2.uns["pca"]["variance_ratio"]),
        rtol=1e-7,
        atol=1e-6,
    )

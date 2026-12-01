from __future__ import annotations

import cupy as cp
import dask.array as da
import numpy as np
import pytest
from cupyx.scipy import sparse as cusparse
from scanpy.datasets import pbmc3k, pbmc3k_processed
from scipy import sparse

import rapids_singlecell as rsc
from testing.rapids_singlecell._helper import (
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
)


@pytest.mark.parametrize("zero_center", [True, False])
@pytest.mark.parametrize("chunks", [(-1, 2), (3, 2), (3, -1)], ids=["columns", "tiled", "rows"])
def test_pca_dask_csc(client, zero_center, chunks):
    counts = np.random.default_rng(7).poisson(0.6, size=(13, 7)).astype(np.float64)
    counts[:3, :2] = 0
    source = cusparse.csc_matrix(cp.asarray(counts))
    X = da.from_array(source, chunks=chunks, asarray=False)
    kwargs = {"n_comps": 3, "zero_center": zero_center, "dtype": "float64", "return_info": True}
    embedding, components, ratio, variance = rsc.pp.pca(X, **kwargs)
    reference, ref_components, ref_ratio, ref_variance = rsc.pp.pca(source, **kwargs)

    assert embedding.chunks == (X.chunks[0], (3,))
    sign = np.sign((components * ref_components).sum(axis=1))
    np.testing.assert_allclose(embedding.compute().get() * sign, reference, atol=1e-10)
    np.testing.assert_allclose(components * sign[:, None], ref_components, atol=1e-10)
    np.testing.assert_allclose(ratio, ref_ratio)
    np.testing.assert_allclose(variance, ref_variance)


@pytest.mark.parametrize("zero_center", [True, False])
@pytest.mark.parametrize("sparse", [True, False], ids=["csc", "dense"])
def test_pca_dask_gene_chunks_row_bands(client, monkeypatch, zero_center, sparse):
    from rapids_singlecell.preprocessing._sparse_pca import _sparse_pca

    # No usable memory: the Gram matrix takes one pass per row.
    monkeypatch.setattr(_sparse_pca, "_BAND_MEMORY_FRACTION", 0)
    counts = cp.asarray(np.random.default_rng(7).poisson(0.6, size=(13, 7)).astype(np.float64))
    source = cusparse.csc_matrix(counts) if sparse else counts
    X = da.from_array(source, chunks=(-1, 2), asarray=False)
    kwargs = {"n_comps": 3, "zero_center": zero_center, "dtype": "float64", "return_info": True}
    with monkeypatch.context() as patch:
        passes = []
        create = _sparse_pca._create_gram_matrix
        patch.setattr(
            _sparse_pca,
            "_create_gram_matrix",
            lambda x: isinstance(x, da.Array) and passes.append(x.shape[0]) or create(x),
        )
        embedding, components, _, variance = rsc.pp.pca(X, **kwargs)
    assert passes == [1] * 13
    reference, ref_components, _, ref_variance = rsc.pp.pca(cusparse.csc_matrix(counts), **kwargs)

    sign = np.sign((components * ref_components).sum(axis=1))
    np.testing.assert_allclose(embedding.compute().get() * sign, reference, atol=1e-10)
    np.testing.assert_allclose(variance, ref_variance)


@pytest.mark.parametrize("solver", ["covariance_eigh", "full"])
def test_pca_after_scaling_column_chunked_csc(dist_client, solver):
    counts = np.random.default_rng(102).poisson(1, size=(17, 7)).astype(np.float64)
    mask = np.array([True, False, True, True, False, True, True])
    source = cusparse.csc_matrix(cp.asarray(counts))
    X = da.from_array(source, chunks=(-1, 2), asarray=False)
    scaled = rsc.pp.scale(X, zero_center=True)
    assert scaled.chunks == X.chunks

    embedding, components, _, _ = rsc.pp.pca(
        scaled, n_comps=3, mask=mask, svd_solver=solver, dtype="float64", return_info=True
    )
    standard = (counts - counts.mean(axis=0)) / counts.std(axis=0, ddof=1)
    u, s, vt = np.linalg.svd(standard[:, mask], full_matrices=False)
    sign = np.sign((cp.asnumpy(components) * vt[:3]).sum(axis=1))
    np.testing.assert_allclose(embedding.compute().get() * sign, u[:, :3] * s[:3], atol=1e-10)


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

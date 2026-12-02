from __future__ import annotations

import cupy as cp
import dask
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
def test_pca_dask_csc(client, zero_center):
    counts = np.random.default_rng(7).poisson(0.6, size=(13, 7)).astype(np.float64)
    counts[:3, :2] = 0
    source = cusparse.csc_matrix(cp.asarray(counts))
    X = da.from_array(source, chunks=(-1, 2), asarray=False)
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

    monkeypatch.setattr(_sparse_pca, "_BAND_MEMORY_FRACTION", 0)
    counts = cp.asarray(np.random.default_rng(7).poisson(0.6, size=(13, 7)).astype(np.float64))
    source = cusparse.csc_matrix(counts) if sparse else counts
    X = da.from_array(source, chunks=(-1, 2), asarray=False)
    kwargs = {"n_comps": 3, "zero_center": zero_center, "dtype": "float64", "return_info": True}
    with monkeypatch.context() as patch:
        passes = []
        create = _sparse_pca._create_gram_matrix

        def gram(band):
            if isinstance(band, da.Array):
                passes.append(band.shape[0])
                if len(passes) == 2:
                    raise MemoryError("band does not fit")
            return create(band)

        patch.setattr(_sparse_pca, "_create_gram_matrix", gram)
        embedding, components, _, variance = rsc.pp.pca(X, **kwargs)
    assert passes == [4, 4, 2, 2, 2, 2, 1]
    reference, ref_components, _, ref_variance = rsc.pp.pca(cusparse.csc_matrix(counts), **kwargs)

    sign = np.sign((components * ref_components).sum(axis=1))
    np.testing.assert_allclose(embedding.compute().get() * sign, reference, atol=1e-10)
    np.testing.assert_allclose(variance, ref_variance)


@pytest.mark.parametrize("limit", [32 << 20, 7 << 18], ids=["one-band", "retry"])
def test_dense_pca_gram_memory(client, monkeypatch, limit):
    from rapids_singlecell.preprocessing._sparse_pca._sparse_pca import _cov_sparse

    rows, width = 8192, 32
    reads = []

    @dask.delayed
    def read(value):
        reads.append(value)
        return cp.full((rows, width), value, dtype=cp.float32)

    meta = cp.empty((0, 0), dtype=cp.float32)
    X = da.concatenate([da.from_delayed(read(i), (rows, width), meta=meta) for i in (1, 2)], axis=1)
    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=limit)
    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (limit, limit))
    with cp.cuda.using_allocator(pool.malloc), dask.config.set(scheduler="synchronous"):
        gram = _cov_sparse(X, return_gram=True).get()

    values = np.repeat([1, 2], width)
    np.testing.assert_array_equal(gram, rows * np.outer(values, values))
    if limit == 32 << 20:
        assert sorted(reads) == [1, 2]


@pytest.mark.parametrize("chunk_width", [2, 4])
def test_sparse_pca_budgets_csr_row_pointers(client, monkeypatch, chunk_width):
    from rapids_singlecell.preprocessing._sparse_pca._sparse_pca import _cov_sparse

    dense = cp.zeros((8192, 4), dtype=cp.float32)
    dense[:4] = cp.eye(4, dtype=dense.dtype)
    X = da.from_array(cusparse.csc_matrix(dense), chunks=(-1, chunk_width), asarray=False)
    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (32768, 32768))
    tocsr = cusparse.csc_matrix.tocsr

    def convert(band, *args, **kwargs):
        assert band.shape[0] < dense.shape[0]
        return tocsr(band, *args, **kwargs)

    monkeypatch.setattr(cusparse.csc_matrix, "tocsr", convert)
    cp.testing.assert_array_equal(_cov_sparse(X, return_gram=True), cp.eye(4, dtype=dense.dtype))


def test_sparse_pca_streams_scores_larger_than_gpu_pool(client, monkeypatch):
    n_rows, n_genes, n_comps = 65536, 16, 8
    values = np.arange(1, n_genes + 1, dtype=np.float32)
    source = sparse.csc_matrix((values, (np.arange(n_genes), np.arange(n_genes))), shape=(n_rows, n_genes))
    X = da.from_array(cusparse.csc_matrix(source), chunks=(-1, 4), asarray=False)
    limit = 1 << 20
    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=limit)
    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (limit, limit))

    with cp.cuda.using_allocator(pool.malloc):
        scores = rsc.pp.pca(X, n_comps=n_comps, zero_center=False)
        assert scores.nbytes > limit
        assert max(scores.chunks[0]) < n_rows
        total = (scores**2).sum().compute()
    np.testing.assert_allclose(float(total), (values[-n_comps:] ** 2).sum())


def test_dense_pca_streams_masked_gene_chunks(client, monkeypatch):
    n_rows, n_genes = 8192, 256
    X = da.from_array(np.ones((n_rows, n_genes), dtype=np.float32), chunks=(-1, 8))
    mask = np.zeros(n_genes, dtype=bool)
    mask[np.random.default_rng(42).choice(n_genes, n_genes // 2, replace=False)] = True
    X = rsc.get.X_to_GPU(X)[:, mask] + 1
    limit = 2 << 20
    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=limit)
    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (limit, limit))

    with cp.cuda.using_allocator(pool.malloc), dask.config.set({"array.chunk-size": "128KiB"}):
        scores = rsc.pp.pca(X, n_comps=16, zero_center=False)
        total = (scores**2).sum().compute()
    np.testing.assert_allclose(float(total), 4 * n_rows * mask.sum(), rtol=1e-6)


@pytest.mark.parametrize("persist", [False, True])
def test_pca_after_scaling_column_chunked_csc(dist_client, monkeypatch, persist):
    counts = np.random.default_rng(102).poisson(1, size=(17, 7)).astype(np.float64)
    mask = np.array([True, False, True, True, False, True, True])
    source = cusparse.csc_matrix(cp.asarray(counts))
    X = da.from_array(source, chunks=(-1, 2), asarray=False)
    scaled = rsc.pp.scale(X, zero_center=True)
    assert scaled.chunks == X.chunks
    if persist:
        scaled = dist_client.persist(scaled)

    with pytest.raises(ValueError, match="covariance_eigh.*chunked along genes"):
        rsc.pp.pca(scaled, n_comps=3, mask=mask, svd_solver="full")
    # Beside one dense gene chunk, four rows of three float64 scores fit five times into the pretended free memory.
    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (752, 752))
    embedding, components, _, _ = rsc.pp.pca(scaled, n_comps=3, mask=mask, dtype="float64", return_info=True)
    monkeypatch.undo()
    assert embedding.chunks[0] == (4, 4, 4, 4, 1)
    standard = (counts - counts.mean(axis=0)) / counts.std(axis=0, ddof=1)
    u, s, vt = np.linalg.svd(standard[:, mask], full_matrices=False)
    sign = np.sign((cp.asnumpy(components) * vt[:3]).sum(axis=1))
    np.testing.assert_allclose(embedding.compute().get() * sign, u[:, :3] * s[:3], atol=1e-10)


@pytest.mark.parametrize(
    ("chunks", "limit", "n_bands"),
    [((5, -1), None, 4), ((-1, 2), None, 1), ((-1, 2), 480, 5)],
    ids=["csr-rows", "csc-genes", "csc-genes-banded"],
)
def test_pca_scores_outlive_persisted_input(dist_client, monkeypatch, chunks, limit, n_bands):
    counts = cp.asarray(np.random.default_rng(3).poisson(1, size=(17, 7)).astype(np.float64))
    source = cusparse.csr_matrix(counts) if chunks[1] == -1 else cusparse.csc_matrix(counts)
    X = dist_client.persist(da.from_array(source, chunks=chunks, asarray=False))
    if limit is not None:
        monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (limit, limit))
    # GPU memory sets the score bands of gene chunks, each of which reads the matrix again.
    with dask.config.set({"array.chunk-size": "96B"}):
        embedding, components, _, _ = rsc.pp.pca(X, n_comps=3, dtype="float64", return_info=True)
    monkeypatch.undo()
    assert embedding.numblocks[0] == n_bands
    del X
    reference, ref_components, _, _ = rsc.pp.pca(source, n_comps=3, dtype="float64", return_info=True)
    sign = np.sign((components * ref_components).sum(axis=1))
    np.testing.assert_allclose(embedding.compute().get() * sign, reference, atol=1e-10)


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

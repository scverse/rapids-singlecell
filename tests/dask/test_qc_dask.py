from __future__ import annotations

import cupy as cp
import dask.array as da
import numpy as np
import pytest
import scanpy as sc
from anndata import AnnData
from cupyx.scipy import sparse as cusparse
from scanpy.datasets import pbmc3k
from scipy import sparse

import rapids_singlecell as rsc
from testing.rapids_singlecell._helper import (
    as_csc_cupy_dask_array,
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
)


@pytest.mark.parametrize("chunks", [(2, -1), (2, 2)], ids=["rows", "tiled"])
def test_csc_requires_gene_chunks(client, chunks):
    X = as_csc_cupy_dask_array(np.eye(4, dtype=np.float32), chunks=chunks)
    with pytest.raises(ValueError, match=r"only along variables.*rechunk\(\{0: -1\}\)"):
        rsc.pp.calculate_qc_metrics(AnnData(X))


@pytest.mark.parametrize("storage", ["dense", "csr", "csc"])
@pytest.mark.parametrize("chunked", [False, True], ids=["eager", "dask"])
def test_signed_qc_detection(client, storage, chunked):
    raw = sparse.csr_matrix(
        ([1.0, -2.0, 0.0, -3.0, 0.0, 2.0, -1.0], [0, 1, 2, 0, 1, 1, 2], [0, 3, 5, 7, 7]), shape=(4, 3)
    )
    counts = raw.toarray() if storage == "dense" else raw.asformat(storage)
    obs, var = sc.pp.calculate_qc_metrics(AnnData(counts.copy()), percent_top=None, log1p=False)
    chunks = (-1, 2) if storage == "csc" else (2, -1)
    X = rsc.get.X_to_GPU(da.from_array(counts, chunks=chunks) if chunked else counts)
    actual = rsc.pp.calculate_qc_metrics(AnnData(X), out=True, log1p=False)

    np.testing.assert_array_equal(actual.obs["total_counts"], obs["total_counts"])
    np.testing.assert_array_equal(actual.obs["n_genes_by_counts"], obs["n_genes_by_counts"])
    np.testing.assert_array_equal(actual.var["total_counts"], var["total_counts"])
    np.testing.assert_array_equal(actual.var["n_cells_by_counts"], var["n_cells_by_counts"])
    for kw in ({"min_genes": 1}, {"min_counts": 0}):
        exp_keep, exp_num = sc.pp.filter_cells(counts.copy(), **kw)
        keep, num = rsc.pp.filter_cells(X, **kw, out=True, verbose=False)
        np.testing.assert_array_equal(num, exp_num)
        np.testing.assert_array_equal(keep, exp_keep)
    for kw in ({"min_cells": 1}, {"min_counts": 0}):
        exp_keep, exp_num = sc.pp.filter_genes(counts.copy(), **kw)
        keep, num = rsc.pp.filter_genes(X, **kw, out=True, verbose=False)
        np.testing.assert_array_equal(num, exp_num)
        np.testing.assert_array_equal(keep, exp_keep)


def test_qc_reduces_gene_chunks_with_bounded_scratch(client, cupy_pool):
    n = 1 << 15
    groups, width = 32, 8
    indices = np.tile(np.arange(0, n, 4, dtype=np.int32), groups)
    indptr = np.arange(groups * width + 1, dtype=np.int32) * (n // (4 * width))
    source = sparse.csc_matrix((np.ones(indices.size, dtype=np.float32), indices, indptr), shape=(n, groups * width))
    x = rsc.get.X_to_GPU(da.from_array(source, chunks=(-1, width), asarray=False))
    cupy_pool.set_limit(size=cupy_pool.used_bytes() + (6 << 20))
    result = rsc.pp.calculate_qc_metrics(AnnData(x), out=True)
    np.testing.assert_array_equal(result.obs["total_counts"], np.tile([groups, 0, 0, 0], n // 4))
    np.testing.assert_array_equal(result.var["total_counts"], n // (4 * width))


@pytest.mark.parametrize("axis", [0, 1])
def test_filter_counts_reduces_only_requested_axis(client, cupy_pool, axis):
    n = 1 << 20
    source = sparse.csc_matrix(([5.0, 3.0], [n - 1, 2], [0, 1, 1, 2]), shape=(n, 3))
    if axis == 1:
        source = source.T
    x = rsc.get.X_to_GPU(da.from_array(source, chunks=(-1, 1) if axis == 0 else (1, -1), asarray=False))
    cupy_pool.set_limit(size=cupy_pool.used_bytes() + (1 << 20))
    filter_counts = rsc.pp.filter_genes if axis == 0 else rsc.pp.filter_cells
    keep, counts = filter_counts(x, min_counts=4, verbose=False)
    np.testing.assert_array_equal(counts, [5, 0, 3])
    np.testing.assert_array_equal(keep, [True, False, False])


def test_filter_counts_accumulates_in_float64(client):
    x = as_csc_cupy_dask_array(np.array([[2**24, 1, 1]], dtype=np.float32), chunks=(-1, 1))
    keep, counts = rsc.pp.filter_cells(x, min_counts=2**24 + 2, verbose=False)
    np.testing.assert_array_equal(keep, [True])
    np.testing.assert_array_equal(counts, [2**24 + 2])


@pytest.mark.parametrize("data_kind", ["sparse", "csc", "dense"])
def test_qc_metrics(client, data_kind):
    adata = pbmc3k()
    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    dask_data = adata.copy()
    if data_kind == "sparse":
        dask_data.X = as_sparse_cupy_dask_array(dask_data.X)
        adata.X = cusparse.csr_matrix(adata.X)
    elif data_kind == "csc":
        dask_data.X = as_csc_cupy_dask_array(dask_data.X)
        adata.X = cusparse.csc_matrix(adata.X)
    elif data_kind == "dense":
        dask_data.X = as_dense_cupy_dask_array(dask_data.X)
        adata.X = cp.array(adata.X.toarray())
    else:
        raise ValueError(f"Unknown data_kind {data_kind}")

    rsc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], log1p=True, out=False)
    rsc.pp.calculate_qc_metrics(dask_data, qc_vars=["mt"], log1p=True, out=False)
    np.testing.assert_allclose(adata.obs["n_genes_by_counts"], dask_data.obs["n_genes_by_counts"])
    np.testing.assert_allclose(adata.obs["total_counts"], dask_data.obs["total_counts"])
    np.testing.assert_allclose(adata.obs["log1p_n_genes_by_counts"], dask_data.obs["log1p_n_genes_by_counts"])
    np.testing.assert_allclose(adata.obs["log1p_total_counts"], dask_data.obs["log1p_total_counts"])
    np.testing.assert_allclose(adata.obs["pct_counts_mt"], dask_data.obs["pct_counts_mt"])
    np.testing.assert_allclose(adata.obs["total_counts_mt"], dask_data.obs["total_counts_mt"])
    np.testing.assert_allclose(adata.obs["log1p_total_counts_mt"], dask_data.obs["log1p_total_counts_mt"])
    np.testing.assert_allclose(adata.var["n_cells_by_counts"], dask_data.var["n_cells_by_counts"])
    np.testing.assert_allclose(adata.var["total_counts"], dask_data.var["total_counts"])
    np.testing.assert_allclose(adata.var["mean_counts"], dask_data.var["mean_counts"])
    np.testing.assert_allclose(adata.var["pct_dropout_by_counts"], dask_data.var["pct_dropout_by_counts"])
    np.testing.assert_allclose(adata.var["log1p_total_counts"], dask_data.var["log1p_total_counts"])
    np.testing.assert_allclose(adata.var["log1p_mean_counts"], dask_data.var["log1p_mean_counts"])

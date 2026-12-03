from __future__ import annotations

import cupy as cp
import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData
from cupyx.scipy import sparse as cusparse
from scanpy.datasets import pbmc3k
from scipy import sparse

import rapids_singlecell as rsc
from rapids_singlecell.preprocessing._normalize import _row_sums
from rapids_singlecell.preprocessing._utils import _get_mean_var
from testing.rapids_singlecell._helper import (
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
)


@pytest.mark.parametrize("chunks", [None, (-1, 2)], ids=["eager", "columns"])
def test_boolean_csc_counts(client, chunks):
    source = sparse.csc_matrix(([True, True, False, True, True, True], [0, 0, 2, 0, 1, 0], [0, 3, 5, 6]), shape=(3, 3))
    values = source.toarray().astype(np.float64)
    X = rsc.get.X_to_GPU(source if chunks is None else da.from_array(source, chunks=chunks))
    adata = AnnData(X)
    reference = AnnData(cp.asarray(values))
    for data in (adata, reference):
        data.var["selected"] = [True, True, False]
    actual = rsc.pp.calculate_qc_metrics(adata, qc_vars="selected", out=True)
    expected = rsc.pp.calculate_qc_metrics(reference, qc_vars="selected", out=True)
    pd.testing.assert_frame_equal(actual.obs, expected.obs)
    pd.testing.assert_frame_equal(actual.var, expected.var)

    for axis, filter_func in [(0, rsc.pp.filter_genes), (1, rsc.pp.filter_cells)]:
        keep, totals = filter_func(X, min_counts=2, out=True, verbose=False)
        np.testing.assert_array_equal(keep, values.sum(axis=axis) >= 2)
        np.testing.assert_array_equal(totals, values.sum(axis=axis))
        mean, var = dask.compute(*_get_mean_var(X, axis))
        cp.testing.assert_allclose(mean, values.mean(axis=axis))
        cp.testing.assert_allclose(var, values.var(axis=axis, ddof=1))

    cp.testing.assert_array_equal(dask.compute(_row_sums(X))[0], values.sum(axis=1))
    normalized, factors = dask.compute(*rsc.pp.normalize_total(adata, target_sum=10, out=True))
    expected_norm = rsc.pp.normalize_total(reference, target_sum=10, out=True)
    assert normalized.dtype == factors.dtype == cp.float32
    cp.testing.assert_allclose(normalized.toarray(), expected_norm.normalized)
    cp.testing.assert_allclose(factors, expected_norm.norm_factor)

    for zero_center in (False, True):
        scaled, mean, std = dask.compute(*rsc.pp.scale(adata, zero_center=zero_center, out=True))
        expected_scale = rsc.pp.scale(reference, zero_center=zero_center, out=True)
        cp.testing.assert_allclose(scaled if zero_center else scaled.toarray(), expected_scale.scaled)
        cp.testing.assert_allclose(mean, expected_scale.mean)
        cp.testing.assert_allclose(std, expected_scale.std)


def test_csc_qc_and_filters(client):
    # A stored zero and duplicate coordinates must not inflate detection counts.
    counts = sparse.csc_matrix(
        (np.array([0, 1, 1, 1, 4, 2, 1], dtype=np.float32), [0, 1, 1, 2, 2, 2, 1], [0, 4, 4, 5, 6, 7]),
        shape=(3, 5),
    )
    adata = AnnData(rsc.get.X_to_GPU(da.from_array(counts, chunks=(-1, 2))))
    reference = AnnData(rsc.get.X_to_GPU(counts))
    for data in (adata, reference):
        data.var["selected"] = [True, False, False, True, True]
        rsc.pp.calculate_qc_metrics(data, qc_vars="selected", out=False)
        np.testing.assert_array_equal(data.obs["n_genes_by_counts"], [0, 2, 3])
        np.testing.assert_array_equal(data.var["n_cells_by_counts"], [2, 0, 1, 1, 1])
        rsc.pp.filter_cells(data, min_genes=2)
        rsc.pp.filter_genes(data, min_cells=1)

    pd.testing.assert_frame_equal(adata.obs, reference.obs)
    pd.testing.assert_frame_equal(adata.var, reference.var)
    np.testing.assert_array_equal(rsc.get.X_to_CPU(adata.X).compute().toarray(), reference.X.get().toarray())


@pytest.mark.parametrize("chunks", [(2, -1), (2, 2)], ids=["rows", "tiled"])
def test_csc_requires_gene_chunks(client, chunks):
    X = rsc.get.X_to_GPU(da.from_array(sparse.csc_matrix(np.eye(4, dtype=np.float32)), chunks=chunks))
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
    for result, expected, field, rsc_filter, sc_filter, thresholds in [
        (
            actual.obs,
            obs,
            "n_genes_by_counts",
            rsc.pp.filter_cells,
            sc.pp.filter_cells,
            ({"min_genes": 1}, {"min_counts": 0}),
        ),
        (
            actual.var,
            var,
            "n_cells_by_counts",
            rsc.pp.filter_genes,
            sc.pp.filter_genes,
            ({"min_cells": 1}, {"min_counts": 0}),
        ),
    ]:
        np.testing.assert_array_equal(result["total_counts"], expected["total_counts"])
        np.testing.assert_array_equal(result[field], expected[field])
        for threshold in thresholds:
            expected_keep, expected_number = sc_filter(counts.copy(), **threshold)
            keep, number = rsc_filter(X, **threshold, out=True, verbose=False)
            np.testing.assert_array_equal(number, expected_number)
            np.testing.assert_array_equal(keep, expected_keep)


def test_qc_reduces_gene_chunks_with_bounded_scratch(client):
    n = 1 << 15
    groups, width = 32, 8
    indices = np.tile(np.arange(0, n, 4, dtype=np.int32), groups)
    indptr = np.arange(groups * width + 1, dtype=np.int32) * (n // (4 * width))
    source = sparse.csc_matrix((np.ones(indices.size, dtype=np.float32), indices, indptr), shape=(n, groups * width))
    x = rsc.get.X_to_GPU(da.from_array(source, chunks=(-1, width), asarray=False))
    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=6 << 20)
    with cp.cuda.using_allocator(pool.malloc):
        result = rsc.pp.calculate_qc_metrics(AnnData(x), out=True)
    np.testing.assert_array_equal(result.obs["total_counts"], np.tile([groups, 0, 0, 0], n // 4))
    np.testing.assert_array_equal(result.var["total_counts"], n // (4 * width))


@pytest.mark.parametrize("axis", [0, 1])
def test_filter_counts_reduces_only_requested_axis(client, axis):
    n = 1 << 20
    source = sparse.csc_matrix(([5.0, 3.0], [n - 1, 2], [0, 1, 1, 2]), shape=(n, 3))
    if axis == 1:
        source = source.T
    x = rsc.get.X_to_GPU(da.from_array(source, chunks=(-1, 1) if axis == 0 else (1, -1), asarray=False))
    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=1 << 20)
    filter_counts = rsc.pp.filter_genes if axis == 0 else rsc.pp.filter_cells
    with cp.cuda.using_allocator(pool.malloc):
        keep, counts = filter_counts(x, min_counts=4, verbose=False)
    np.testing.assert_array_equal(counts, [5, 0, 3])
    np.testing.assert_array_equal(keep, [True, False, False])


def test_filter_counts_accumulates_in_float64(client):
    source = sparse.csc_matrix(np.array([[2**24, 1, 1]], dtype=np.float32))
    x = rsc.get.X_to_GPU(da.from_array(source, chunks=(-1, 1), asarray=False))
    keep, counts = rsc.pp.filter_cells(x, min_counts=2**24 + 2, verbose=False)
    np.testing.assert_array_equal(keep, [True])
    np.testing.assert_array_equal(counts, [2**24 + 2])


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
def test_qc_metrics(client, data_kind):
    adata = pbmc3k()
    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    dask_data = adata.copy()
    if data_kind == "sparse":
        dask_data.X = as_sparse_cupy_dask_array(dask_data.X)
        adata.X = cusparse.csr_matrix(adata.X)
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

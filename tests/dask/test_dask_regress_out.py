from __future__ import annotations

from pathlib import Path

import cupy as cp
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from cupyx.scipy import sparse as cusparse
from scipy.sparse import random as sp_random

import rapids_singlecell as rsc
from testing.rapids_singlecell._helper import (
    as_csc_cupy_dask_array,
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
    count_block_reads,
    forbid_dask_compute,
)


def _make_adata(n_obs=1000, n_genes=100, density=0.6, dtype="float32"):
    from anndata import AnnData

    rng = np.random.default_rng(42)
    X = sp_random(n_obs, n_genes, density=density, format="csr", random_state=rng).astype(dtype)
    adata = AnnData(X)
    adata.obs["percent_mito"] = rng.random(n_obs).astype(dtype)
    adata.obs["n_counts"] = np.array(X.sum(axis=1)).ravel()
    adata.obs["batch"] = pd.Categorical(rng.choice(["a", "b", "c"], size=n_obs))
    return adata


def _as_uneven_dask_array(X):
    """CSR chunks of which one is empty, holding float64 whatever dtype Dask declares."""
    x = da.from_array(cp.asarray(X.toarray()), chunks=((400, 600, 0), -1), asarray=False)
    meta = cusparse.csr_matrix((0, 0), dtype=X.dtype)
    return x.map_blocks(lambda block: cusparse.csr_matrix(block.astype(cp.float64)), dtype=X.dtype, meta=meta)


TO_DASK = {
    "sparse": as_sparse_cupy_dask_array,
    "csc": as_csc_cupy_dask_array,
    "dense": as_dense_cupy_dask_array,
    "uneven": _as_uneven_dask_array,
}


@pytest.mark.parametrize(
    ("storage", "chunks"),
    [("csc", (-1, (2, 4, 1))), ("csr", (-1, -1)), ("dense", (-1, -1))],
    ids=["csc_gene_chunks", "csr_single_chunk", "dense_single_chunk"],
)
@pytest.mark.parametrize("covariates", [["batch"], ["n_counts", "percent_mito"]])
def test_regress_out_lazy_gene_chunks(client, storage, chunks, covariates):
    adata = _make_adata(n_obs=12, n_genes=7)
    x = cp.array(adata.X.toarray())
    adata.X = x
    expected = rsc.pp.regress_out(adata, covariates, out=True)
    source = x if storage == "dense" else getattr(cusparse, f"{storage}_matrix")(x)
    panels = da.from_array(source, chunks=chunks, asarray=False).persist()
    adata.X, reads = count_block_reads(panels)

    with forbid_dask_compute("regress_out computed a lazy Dask array"):
        result = rsc.pp.regress_out(adata, covariates, out=True)
    assert result.chunks == adata.X.chunks
    assert isinstance(result._meta, cp.ndarray)
    if storage == "csc":
        cp.testing.assert_allclose(result.blocks[0, 1].compute(), expected[:, 2:6], atol=1e-6)
        assert reads == [(0, 1)]
        cp.testing.assert_array_equal(panels.compute().toarray(), x)
    cp.testing.assert_allclose(result.compute(), expected, atol=1e-6)


@pytest.mark.parametrize("use_csc", [True, False], ids=["csc", "dense"])
def test_regress_scale_gene_chunks(client, use_csc):
    adata = _make_adata(n_obs=13, n_genes=7, dtype="float64")
    x = cp.asarray(adata.X.toarray())
    adata.X = x
    expected = rsc.pp.scale(rsc.pp.regress_out(adata, "percent_mito", out=True), zero_center=True)

    chunks = ((13,), (2, 4, 1))
    adata.X = as_csc_cupy_dask_array(x, chunks=chunks) if use_csc else da.from_array(x, chunks=chunks, asarray=False)
    rsc.pp.regress_out(adata, "percent_mito")
    rsc.pp.scale(adata, zero_center=True)
    assert adata.X.chunks == chunks
    cp.testing.assert_allclose(adata.X.compute(), expected, atol=1e-10)


@pytest.mark.parametrize("data_kind", ["sparse", "csc", "dense", "uneven"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.flaky(reruns=2, reruns_delay=5)
def test_regress_out_categorical_dask(client, data_kind, dtype):
    adata = _make_adata(dtype=dtype)

    # Non-dask reference
    ref = adata.copy()
    rsc.get.anndata_to_GPU(ref)
    rsc.pp.regress_out(ref, ["batch"])

    # Dask version
    dask_data = adata.copy()
    dask_data.X = TO_DASK[data_kind](dask_data.X)

    rsc.pp.regress_out(dask_data, ["batch"])

    dask_X = dask_data.X.compute()

    atol = 5e-5 if dtype == "float32" else 1e-7
    cp.testing.assert_allclose(dask_X, ref.X, atol=atol)


@pytest.mark.parametrize("data_kind", ["sparse", "csc", "dense", "uneven"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.flaky(reruns=2, reruns_delay=5)
def test_regress_out_continuous_dask(client, data_kind, dtype):
    adata = _make_adata(dtype=dtype)

    # Non-dask reference
    ref = adata.copy()
    rsc.get.anndata_to_GPU(ref)
    rsc.pp.regress_out(ref, ["n_counts", "percent_mito"])

    # Dask version
    dask_data = adata.copy()
    dask_data.X = TO_DASK[data_kind](dask_data.X)

    rsc.pp.regress_out(dask_data, ["n_counts", "percent_mito"])

    dask_X = dask_data.X.compute()

    atol = 5e-5 if dtype == "float32" else 1e-7
    cp.testing.assert_allclose(dask_X, ref.X, atol=atol)


def test_regress_out_zero_sparse_block(client):
    from anndata import AnnData

    # The first chunk has no stored entries, but its groups span both chunks.
    x = cp.array([[0.0, 0.0], [0.0, 0.0], [2.0, 4.0], [6.0, 0.0]])
    adata = AnnData(da.from_array(cusparse.csr_matrix(x), chunks=(2, -1), asarray=False))
    adata.obs["batch"] = pd.Categorical(["a", "b", "a", "b"])
    result = rsc.pp.regress_out(adata, "batch", out=True).compute()

    cp.testing.assert_array_equal(result, cp.array([[-1.0, -2.0], [-3.0, 0.0], [1.0, 2.0], [3.0, 0.0]]))


@pytest.mark.parametrize("covariate", ["batch", "x"])
@pytest.mark.parametrize("storage", ["dense", "csr"])
def test_regress_out_wider_blocks(client, covariate, storage):
    from anndata import AnnData

    # The residuals fit in float32, but rounding the input to float32 loses them.
    residuals = cp.array([[-0.02], [0.02], [-0.02], [0.02]])
    source = da.from_array(1e6 + residuals, chunks=(2, -1), asarray=False)
    if storage == "csr":
        meta = cusparse.csr_matrix((0, 0), dtype=cp.float32)
        X = source.map_blocks(cusparse.csr_matrix, dtype=cp.float32, meta=meta)
    else:
        X = source.map_blocks(lambda block: block, dtype=cp.float32)
    adata = AnnData(X)
    adata.obs["batch"] = pd.Categorical(["a", "a", "b", "b"])
    adata.obs["x"] = [1, 1, -1, -1]

    result = rsc.pp.regress_out(adata, covariate, out=True).compute()

    assert result.dtype == cp.float32
    cp.testing.assert_allclose(result, residuals, atol=1e-7)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
def test_regress_out_reproducible_dask(client, data_kind, dtype):
    import scanpy as sc

    adata = sc.datasets.pbmc68k_reduced()
    adata = adata.raw.to_adata()[:200, :200].copy()
    adata.X = adata.X.astype(dtype)
    if data_kind == "sparse":
        adata.X = as_sparse_cupy_dask_array(adata.X)
    else:
        adata.X = as_dense_cupy_dask_array(adata.X)

    rsc.pp.regress_out(adata, ["n_counts", "percent_mito"])

    # This file was generated for scanpy version 1.10.3
    tester = np.load(Path(__file__).parent.parent / "_data/regress_test_small.npy")
    atol = 1e-5 if dtype == "float32" else 1e-7
    cp.testing.assert_allclose(adata.X.compute(), tester, atol=atol)


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
def test_regress_out_singular_dask(client, data_kind):
    """Linearly dependent regressors have to be reported, not inverted anyway."""
    adata = _make_adata()
    adata.obs["n_counts_copy"] = adata.obs["n_counts"].to_numpy()
    if data_kind == "sparse":
        adata.X = as_sparse_cupy_dask_array(adata.X)
    else:
        adata.X = as_dense_cupy_dask_array(adata.X)

    with pytest.raises(ValueError, match="singular"):
        rsc.pp.regress_out(adata, ["n_counts", "n_counts_copy"])


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
def test_regress_out_inplace_false_dask(client, data_kind):
    adata = _make_adata()

    dask_data = adata.copy()
    if data_kind == "sparse":
        dask_data.X = as_sparse_cupy_dask_array(dask_data.X)
    else:
        dask_data.X = as_dense_cupy_dask_array(dask_data.X)

    result = rsc.pp.regress_out(dask_data, ["n_counts", "percent_mito"], out=True)
    assert result is not None
    # Result should be a DaskArray
    from dask.array import Array as DaskArray

    assert isinstance(result, DaskArray)

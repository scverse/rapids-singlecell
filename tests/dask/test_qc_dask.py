from __future__ import annotations

import cupy as cp
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from cupyx.scipy import sparse as cusparse
from scanpy.datasets import pbmc3k
from scipy import sparse

import rapids_singlecell as rsc
from testing.rapids_singlecell._helper import (
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
)


@pytest.mark.parametrize("chunks", [(-1, 2), (2, 2)])
def test_csc_qc_and_filters(client, chunks):
    counts = sparse.csc_matrix([[0, 0, 0, 0, 0], [2, 0, 0, 0, 1], [1, 0, 4, 2, 0]], dtype=np.float32)
    adata = AnnData(rsc.get.X_to_GPU(da.from_array(counts, chunks=chunks)))
    reference = AnnData(rsc.get.X_to_GPU(counts))
    for data in (adata, reference):
        data.var["selected"] = [True, False, False, True, True]
        rsc.pp.calculate_qc_metrics(data, qc_vars="selected", out=False)
        rsc.pp.filter_cells(data, min_genes=2)
        rsc.pp.filter_genes(data, min_cells=1)

    pd.testing.assert_frame_equal(adata.obs, reference.obs)
    pd.testing.assert_frame_equal(adata.var, reference.var)
    np.testing.assert_array_equal(rsc.get.X_to_CPU(adata.X).compute().toarray(), reference.X.get().toarray())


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

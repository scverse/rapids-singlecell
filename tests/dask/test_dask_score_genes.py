from __future__ import annotations

import cupy as cp
import pytest
from scanpy.datasets import pbmc3k, pbmc68k_reduced

import rapids_singlecell as rsc
from testing.rapids_singlecell._helper import (
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
)


@pytest.mark.parametrize("chunks", [(-1, 5), (4, 5)], ids=["columns", "tiled"])
def test_score_genes_csc(client, chunks):
    import dask.array as da
    import numpy as np
    import pandas as pd
    from anndata import AnnData
    from cupyx.scipy.sparse import csc_matrix

    x = np.random.default_rng(7).poisson(1.5, size=(11, 24)).astype(np.float32)
    x[2, ::4] = np.nan
    eager = AnnData(cp.asarray(x))
    chunked = AnnData(da.from_array(csc_matrix(eager.X), chunks=chunks, asarray=False))
    pool = eager.var_names[::2]
    genes = pool[[0, 3, 8]]
    kwargs = {"gene_list": genes, "n_bins": 3, "ctrl_size": len(pool), "ctrl_as_ref": False, "rng": 42, "out": True}
    expected = rsc.tl.score_genes(eager, gene_pool=pool, **kwargs)
    scores = rsc.tl.score_genes(chunked, gene_pool=pool[::-1], **kwargs)
    pd.testing.assert_series_equal(scores, expected)

    kwargs = {"s_genes": genes, "g2m_genes": pool[[2, 5, 9]], "n_bins": 3, "ctrl_as_ref": False, "rng": 42, "out": True}
    for actual, expected in zip(
        rsc.tl.score_genes_cell_cycle(chunked, **kwargs), rsc.tl.score_genes_cell_cycle(eager, **kwargs), strict=True
    ):
        pd.testing.assert_series_equal(actual, expected)


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
@pytest.mark.parametrize("dtype", [cp.float32, cp.float64])
def test_mean_var(client, data_kind, dtype):
    if data_kind == "dense":
        adata = pbmc68k_reduced()
        adata.X = adata.X.astype(dtype)
        dask_data = adata.copy()
        dask_data.X = as_dense_cupy_dask_array(dask_data.X).persist()
        rsc.get.anndata_to_GPU(adata)
    elif data_kind == "sparse":
        adata = pbmc3k()
        adata.X = adata.X.astype(dtype)
        dask_data = adata.copy()
        dask_data.X = as_sparse_cupy_dask_array(dask_data.X).persist()
        rsc.get.anndata_to_GPU(adata)

    rsc.tl.score_genes(adata, gene_list=adata.var_names[:100], out="obs.Test_gpu")
    rsc.tl.score_genes(dask_data, gene_list=adata.var_names[:100], out="obs.Test_gpu")
    cp.testing.assert_allclose(adata.obs["Test_gpu"], dask_data.obs["Test_gpu"])

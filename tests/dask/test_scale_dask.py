from __future__ import annotations

import cupy as cp
import dask.array as da
import numpy as np
import pytest
import scanpy as sc
from cupyx.scipy import sparse as cusparse
from scanpy.datasets import pbmc3k
from scipy.sparse import csc_matrix

import rapids_singlecell as rsc
from testing.rapids_singlecell._helper import (
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
)


def _get_anndata():
    adata = pbmc3k()
    sc.pp.filter_cells(adata, min_genes=100)
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=1000, subset=True)
    return adata.copy()


def test_scale_csc_no_genes(client):
    source = da.from_array(cusparse.csc_matrix((3, 0), dtype=cp.float32), chunks=(1, -1), asarray=False)
    scaled = rsc.pp.scale(source, zero_center=False).compute()
    assert cusparse.isspmatrix_csc(scaled)
    assert scaled.shape == (3, 0)


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
@pytest.mark.parametrize("zero_center", [True, False])
def test_scale(client, data_kind, zero_center):
    adata = _get_anndata()
    mask = np.random.randint(0, 2, adata.shape[0], dtype=bool)
    dask_data = adata.copy()

    if data_kind == "sparse":
        dask_data.X = as_sparse_cupy_dask_array(dask_data.X.astype(np.float64))
        adata.X = cusparse.csr_matrix(adata.X.astype(np.float64))
    elif data_kind == "dense":
        dask_data.X = as_dense_cupy_dask_array(dask_data.X.astype(np.float64))
        adata.X = cp.array(adata.X.toarray().astype(np.float64))
    else:
        raise ValueError(f"Unknown data_kind {data_kind}")

    rsc.pp.scale(adata, zero_center=zero_center, mask=mask, max_value=10)
    rsc.pp.scale(dask_data, zero_center=zero_center, mask=mask, max_value=10)
    if data_kind == "sparse" and not zero_center:
        adata_X = adata.X.toarray()
        dask_X = dask_data.X.compute().toarray()
    else:
        adata_X = adata.X
        dask_X = dask_data.X.compute()
    cp.testing.assert_allclose(adata_X, dask_X)


@pytest.mark.parametrize("zero_center", [False, True])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("row_chunks", [(5,), (2, 3)])
def test_scale_csc(client, zero_center, masked, row_chunks):
    # The last cell has two stored values at gene 0. Combine them before clipping.
    source = csc_matrix(
        ([4, -4, 3, 4, 3, 2, 2, 6, 1], [1, 3, 4, 4, 0, 2, 0, 1, 3], [0, 4, 6, 6, 9]), shape=(5, 4), dtype=np.float32
    )
    x = cp.asarray(source.toarray())
    X = da.from_array(cusparse.csc_matrix(source), chunks=(row_chunks, (1, 3)), asarray=False).persist()
    mask = np.array([False, False, True, True, True]) if masked else None
    kwargs = {"zero_center": zero_center, "mask": mask, "max_value": 1.1, "out": True}
    expected = rsc.pp.scale(sc.AnnData(x.copy()), **kwargs)
    result = rsc.pp.scale(sc.AnnData(X), **kwargs)

    assert result.scaled.chunks == X.chunks
    assert isinstance(result.scaled._meta, cp.ndarray if zero_center else cusparse.csc_matrix)
    scaled = result.scaled.compute()
    cp.testing.assert_allclose(scaled if zero_center else scaled.toarray(), expected.scaled, atol=1e-6)
    cp.testing.assert_allclose(result.mean, expected.mean, atol=1e-6)
    cp.testing.assert_allclose(result.std, expected.std, atol=1e-6)
    cp.testing.assert_array_equal(X.compute().get().toarray(), x)

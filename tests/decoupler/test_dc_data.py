from __future__ import annotations

import anndata as ad
import cupy as cp
import cupyx.scipy.sparse as csps
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sps

import rapids_singlecell.decoupler_gpu as dc


def test_extract(
    adata,
):
    data = [adata.X, adata.obs_names, adata.var_names]
    X, obs, var = dc._helper._data.extract(data)
    assert X.shape[0] == obs.size
    assert X.shape[1] == var.size
    X, obs, var = dc._helper._data.extract(adata.to_df())
    assert X.shape[0] == obs.size
    assert X.shape[1] == var.size
    X, obs, var = dc._helper._data.extract(adata)
    assert X.shape[0] == obs.size
    assert X.shape[1] == var.size
    adata.layers["counts"] = adata.X.round()
    X, obs, var = dc._helper._data.extract(adata, layer="counts")
    assert float(np.sum(X)).is_integer()
    sadata = adata.copy()
    sadata.X = sps.csc_matrix(sadata.X)
    X, obs, var = dc._helper._data.extract(sadata)
    assert isinstance(X, sps.csr_matrix)
    X, obs, var = dc._helper._data.extract(sadata, pre_load=True)
    assert isinstance(X, csps.csr_matrix)
    sadata.X = da.from_array(sps.csc_matrix(adata.X), chunks=(-1, 7))
    with pytest.raises(ValueError, match="CSC chunks are not supported"):
        dc._helper._data.extract(sadata)
    X, obs, var = dc._helper._data.extract(adata, pre_load=True)
    assert isinstance(X, cp.ndarray)
    eadata = adata.copy()
    eadata.X[5, :] = 0.0
    X, obs, var = dc._helper._data.extract(eadata, empty=True)
    assert X.shape[0] < eadata.shape[0]
    nadata = adata.copy()
    nadata.X = nadata.X * -1
    adata.raw = nadata
    X, obs, var = dc._helper._data.extract(adata, raw=True)
    assert (X < 0).all()


@pytest.mark.parametrize("dtype", [np.float64, np.longdouble])
def test_cpu_sparse_dtypes_preserve_ulm(adata, net, dtype):
    expected = adata.copy()
    expected.X = sps.csr_matrix(expected.X, dtype=np.float32)
    dc.ulm(expected, net, tmin=0, bsize=7)
    adata.X = sps.csr_matrix(np.asarray(adata.X, dtype=dtype))
    dc.ulm(adata, net, tmin=0, bsize=7)
    assert adata.X.dtype == np.dtype(dtype)
    for key in ["score_ulm", "padj_ulm"]:
        pd.testing.assert_frame_equal(adata.obsm[key], expected.obsm[key], rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("kind", ["dataframe", "sparse", "gpu", "dask", "backed", "backed_sparse"])
@pytest.mark.filterwarnings("ignore:Variable names are not unique")
def test_extract_rejects_nonadjacent_duplicate_names(kind, tmp_path):
    frame = pd.DataFrame([[1, 2, 3]], index=["0"], columns=["a", "b", "a"])
    data = frame if kind == "dataframe" else ad.AnnData(frame)
    if kind in ("sparse", "backed_sparse"):
        data.X = sps.csr_matrix(data.X)
    elif kind == "gpu":
        data.X = cp.asarray(data.X)
    elif kind == "dask":
        data.X = da.from_array(data.X, chunks=(1, 2))
    if kind.startswith("backed"):
        data.write_h5ad(tmp_path / "duplicates.h5ad")
        data = ad.read_h5ad(tmp_path / "duplicates.h5ad", backed="r")
    try:
        with pytest.raises(ValueError, match="repeated feature names"):
            dc._helper._data.extract(data, empty=False)
    finally:
        if kind.startswith("backed"):
            data.file.close()


@pytest.mark.parametrize("chunks", [(-1, 7), (9, 7)], ids=["gene_only", "tiled"])
def test_extract_rejects_gene_chunked_cupy_csr(adata, chunks):
    sadata = adata.copy()
    sadata.X = da.from_array(csps.csr_matrix(cp.asarray(adata.X)), chunks=chunks, asarray=False)
    with pytest.raises(ValueError, match="gene-chunked CuPy sparse"):
        dc._helper._data.extract(sadata)


def test_extract_rejects_gene_chunked_dense(adata):
    dadata = adata.copy()
    dadata.X = da.from_array(np.asarray(adata.X), chunks=(-1, 7))
    with pytest.raises(ValueError, match="split along genes"):
        dc._helper._data.extract(dadata, allow_dask=True)

from __future__ import annotations

import cupy as cp
import dask
import pytest
import scanpy as sc
from cupyx.scipy import sparse as cusparse
from scanpy.datasets import pbmc3k

import rapids_singlecell as rsc
from testing.rapids_singlecell._helper import (
    as_csc_cupy_dask_array,
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
    count_block_reads,
    forbid_dask_compute,
)


@pytest.mark.parametrize("data_kind", ["sparse", "csc", "dense"])
def test_normalize_total(client, data_kind):
    adata = pbmc3k()
    sc.pp.filter_cells(adata, min_genes=100)
    sc.pp.filter_genes(adata, min_cells=3)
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

    rsc.pp.normalize_total(adata)
    rsc.pp.normalize_total(dask_data)

    if data_kind in ("sparse", "csc"):
        adata_X = adata.X.toarray()
        dask_X = dask_data.X.compute().toarray()
    else:
        adata_X = adata.X
        dask_X = dask_data.X.compute()

    cp.testing.assert_allclose(adata_X, dask_X)


def _norm_factor_case(data_kind, target_sum):
    """Counts with an empty cell in uneven chunks, and the in-memory result."""
    x = (cp.arange(51 * 20).reshape(51, 20) % 7).astype(cp.float32)
    x[7] = 0
    to_dask = {
        "sparse": as_sparse_cupy_dask_array,
        "csc": as_csc_cupy_dask_array,
        "dense": as_dense_cupy_dask_array,
    }[data_kind]
    expected = rsc.pp.normalize_total(sc.AnnData(x.copy()), target_sum=target_sum, out=True)
    return sc.AnnData(to_dask(x.get())), expected


@pytest.mark.parametrize(("target_sum", "dtype"), [(None, cp.float32), (10, cp.float64)])
def test_normalize_total_csc(client, target_sum, dtype):
    x = cp.array([[0, 0, 0, 0, 0], [1, 0, 0, 1, 0], [0, 2, 6, 0, 0], [0, 0, 4, 0, 0], [0, 0, 1, 2, 3]], dtype=dtype)
    chunks = ((5,), (2, 3))
    source, reads = count_block_reads(as_csc_cupy_dask_array(x, chunks=chunks))
    adata = sc.AnnData(source)

    normalized, factor = rsc.pp.normalize_total(adata, target_sum=target_sum, out=True)
    assert normalized.chunks == chunks
    assert factor.chunks == (chunks[0],)
    assert normalized.dtype == factor.dtype == x.dtype
    assert cusparse.isspmatrix_csc(normalized._meta)
    assert len(reads) == source.npartitions

    # norm_factor reuses the first-pass totals without re-reading X.
    factor_val = factor.compute()
    assert len(reads) == source.npartitions
    normalized_val, block = dask.compute(normalized, normalized.blocks[0, 1])
    assert cusparse.isspmatrix_csc(block)
    assert len(reads) == 2 * source.npartitions

    expected_factor = cp.array([0, 2, 8, 4, 6], dtype=x.dtype) / (5 if target_sum is None else target_sum)
    cp.testing.assert_allclose(factor_val, expected_factor)
    cp.testing.assert_allclose(
        normalized_val.toarray(), x / cp.where(expected_factor == 0, 1, expected_factor)[:, None]
    )
    cp.testing.assert_array_equal(adata.X.compute().toarray(), x)


def test_log1p_sqrt_csc(client):
    values = cp.array([[0, 3, 0, 15, 1], [7, 0, 0, 0, 0]], dtype=cp.float32)
    block = cusparse.csc_matrix(values)
    source = as_csc_cupy_dask_array(block, chunks=(-1, 2))
    adata = sc.AnnData(source)
    with forbid_dask_compute():
        rsc.pp.log1p(adata, base=2)
        result = rsc.pp.sqrt(adata.X)
    assert adata.uns["log1p"]["base"] == 2
    for array in (adata.X, result):
        assert array.chunks == source.chunks
        assert cusparse.isspmatrix_csc(array._meta)
    computed = result.compute()
    assert cusparse.isspmatrix_csc(computed)
    cp.testing.assert_allclose(computed.toarray(), cp.sqrt(cp.log2(1 + values)))
    cp.testing.assert_allclose(rsc.pp.sqrt(source).compute().toarray(), cp.sqrt(values))
    assert block.nnz == cp.count_nonzero(values)


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
@pytest.mark.parametrize("legacy", [False, True], ids=["out", "inplace"])
def test_normalize_total_norm_factor(client, data_kind, legacy):
    adata, expected = _norm_factor_case(data_kind, 100)
    with forbid_dask_compute():  # both outputs stay lazy
        if legacy:
            with pytest.warns(FutureWarning, match="inplace"):
                res = rsc.pp.normalize_total(adata, target_sum=100, inplace=False)
            normalized, norm_factor = res["X"], res["norm_factor"]
        else:
            normalized, norm_factor = rsc.pp.normalize_total(adata, target_sum=100, out=True)
        other = rsc.pp.normalize_total(adata, target_sum=10, out=True)  # a second result from the same blocks
    assert norm_factor.chunks == ((25, 25, 1),)
    assert norm_factor.dtype == cp.float32

    normalized, norm_factor, *other = dask.compute(normalized, norm_factor, *other)
    results = [(normalized, norm_factor, expected), (*other, _norm_factor_case(data_kind, 10)[1])]
    for normalized, norm_factor, expected in results:
        cp.testing.assert_allclose(norm_factor, expected.norm_factor, rtol=1e-5)
        normalized = normalized.toarray() if data_kind == "sparse" else normalized
        cp.testing.assert_allclose(normalized, expected.normalized, rtol=1e-5)


@pytest.mark.parametrize("data_kind", ["sparse", "csc", "dense"])
@pytest.mark.parametrize("target_sum", [None, 100])
def test_normalize_total_norm_factor_obs(client, data_kind, target_sum):
    A = pytest.importorskip("anndata.acc").A
    adata, expected = _norm_factor_case(data_kind, target_sum)
    rsc.pp.normalize_total(adata, target_sum=target_sum, out={"norm_factor": A.obs["nf"]})
    out = {"normalized": A.layers["norm"], "norm_factor": A.obs["nf2"]}
    rsc.pp.normalize_total(adata, target_sum=target_sum, out=out)

    for key in ["nf", "nf2"]:
        assert adata.obs[key].dtype == "float32"
        cp.testing.assert_allclose(adata.obs[key].to_numpy(), expected.norm_factor, rtol=1e-5)
    normalized = adata.layers["norm"].compute()
    normalized = normalized.toarray() if data_kind in ("sparse", "csc") else normalized
    cp.testing.assert_allclose(normalized, expected.normalized, rtol=1e-5)


@pytest.mark.parametrize("data_kind", ["sparse", "csc", "dense"])
def test_normalize_total_keeps_source(client, data_kind):
    """Results that aren't written back to their source leave its blocks alone, also within one compute."""
    A = pytest.importorskip("anndata.acc").A
    adata, expected = _norm_factor_case(data_kind, 100)

    def compute(*arrays):
        return [x.toarray() if data_kind in ("sparse", "csc") else x for x in dask.compute(*arrays)]

    (source,) = compute(adata.X)
    rsc.pp.normalize_total(adata, target_sum=100, out=A.layers["norm"])
    normalized = rsc.pp.normalize_total(adata, target_sum=100, out=True).normalized
    X, layer, normalized = compute(adata.X, adata.layers["norm"], normalized)
    cp.testing.assert_array_equal(X, source)
    cp.testing.assert_allclose(layer, expected.normalized, rtol=1e-5)
    cp.testing.assert_allclose(normalized, expected.normalized, rtol=1e-5)


@pytest.mark.parametrize("data_kind", ["sparse", "csc", "dense"])
def test_log1p(client, data_kind):
    adata = pbmc3k()
    sc.pp.filter_cells(adata, min_genes=100)
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata)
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

    rsc.pp.log1p(adata)
    rsc.pp.log1p(dask_data)

    if data_kind in ("sparse", "csc"):
        adata_X = adata.X.toarray()
        dask_X = dask_data.X.compute().toarray()
    else:
        adata_X = adata.X
        dask_X = dask_data.X.compute()

    cp.testing.assert_allclose(adata_X, dask_X)


@pytest.mark.parametrize("data_kind", ["sparse", "csc", "dense"])
@pytest.mark.parametrize("base", [2, 10])
def test_log1p_base(client, data_kind, base):
    adata = pbmc3k()
    sc.pp.filter_cells(adata, min_genes=100)
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata)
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

    rsc.pp.log1p(adata, base=base)
    rsc.pp.log1p(dask_data, base=base)

    if data_kind in ("sparse", "csc"):
        adata_X = adata.X.toarray()
        dask_X = dask_data.X.compute().toarray()
    else:
        adata_X = adata.X
        dask_X = dask_data.X.compute()

    cp.testing.assert_allclose(adata_X, dask_X)


@pytest.mark.parametrize("to_dask", [as_sparse_cupy_dask_array, as_csc_cupy_dask_array], ids=["csr", "csc"])
def test_normalize_total_exclude_dask_not_implemented(client, to_dask):
    adata = pbmc3k()
    sc.pp.filter_cells(adata, min_genes=100)
    sc.pp.filter_genes(adata, min_cells=3)
    adata.X = to_dask(adata.X)

    with pytest.raises(NotImplementedError, match="`exclude_highly_expressed`"):
        rsc.pp.normalize_total(adata, exclude_highly_expressed=True)

from __future__ import annotations

import cupy as cp
import dask.array as da
import numpy as np
import pytest
from anndata import AnnData
from cupyx.scipy.sparse import csc_matrix as gpu_csc_matrix
from scanpy.datasets import pbmc3k_processed
from scipy import sparse

import rapids_singlecell as rsc
from testing.rapids_singlecell._helper import (
    as_csc_cupy_dask_array,
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
)


@pytest.mark.parametrize("csc_type", [sparse.csc_matrix, sparse.csc_array])
def test_csc_transfer(client, csc_type):
    values = np.array([[0, 2, 0, 0, 3], [1, 0, 0, 0, 0]], dtype=np.float32)
    x = da.from_array(csc_type(values), chunks=(-1, 2))

    gpu = rsc.get.X_to_GPU(x)
    assert gpu.chunks == x.chunks
    assert isinstance(gpu._meta, gpu_csc_matrix)
    assert isinstance(gpu.compute(), gpu_csc_matrix)

    cpu = rsc.get.X_to_CPU(gpu)
    assert cpu.chunks == x.chunks
    assert isinstance(cpu._meta, sparse.csc_matrix)
    result = cpu.compute()
    assert isinstance(result, sparse.csc_matrix)
    np.testing.assert_array_equal(result.toarray(), values, strict=True)


def test_csc_mask_and_concatenate(client):
    values = np.arange(63, dtype=np.float64).reshape(9, 7)
    x = as_csc_cupy_dask_array(values, chunks=(-1, 2))
    mask = np.arange(9) % 2 == 0
    result = x[mask].compute()
    assert isinstance(result, gpu_csc_matrix)
    np.testing.assert_array_equal(result.get().toarray(), values[mask])


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_dense_first_sparse_concatenate(client, axis, fmt):
    values = np.arange(12, dtype=np.float32).reshape(4, 3)
    dense = as_dense_cupy_dask_array(values)
    sparse_block = as_csc_cupy_dask_array(-values) if fmt == "csc" else as_sparse_cupy_dask_array(-values)
    result = da.concatenate([dense, sparse_block], axis=axis).rechunk((-1, -1)).compute()
    assert result.format == fmt
    np.testing.assert_array_equal(result.get().toarray(), np.concatenate([values, -values], axis=axis))


@pytest.mark.parametrize("other", ["gpu-csc", "host-csr", "gpu-dense"])
def test_mixed_sparse_concatenate(client, other):
    values = np.arange(1, 10, dtype=np.float32).reshape(3, 3)
    csr = as_sparse_cupy_dask_array(values)
    if other == "gpu-dense":
        block = cp.asarray(values)
    else:
        block = gpu_csc_matrix(cp.asarray(values)) if other == "gpu-csc" else sparse.csr_matrix(values)
    x = da.concatenate([csr, da.from_array(block, chunks=(-1, -1), asarray=False)])
    # Dask keeps the original chunks. Treating every chunk as CSR silently
    # normalizes CSC columns instead of rows.
    with pytest.raises(TypeError, match="CuPy"):
        rsc.pp.normalize_total(AnnData(x), target_sum=1)
    np.testing.assert_array_equal(x.compute().get().toarray(), np.vstack([values, values]))


@pytest.mark.parametrize("csc_first", [False, True])
def test_mixed_sparse_shuffle(client, csc_first):
    values = np.arange(24, dtype=np.float32).reshape(8, 3)
    blocks = [as_sparse_cupy_dask_array(values[:4]), as_csc_cupy_dask_array(values[4:], chunks=(-1, -1))]
    if csc_first:
        blocks.reverse()
        values = np.roll(values, 4, axis=0)
    x = da.concatenate(blocks)
    for rows in (np.array([4, 1, 7, 0]), np.arange(8) % 3 == 0):
        np.testing.assert_array_equal(x[rows].compute().get().toarray(), values[rows])


@pytest.mark.parametrize("data_kind", ["sparse", "csc", "dense"])
def test_get_anndata(client, data_kind):
    adata = pbmc3k_processed()
    dask_adata = adata.copy()
    if data_kind == "sparse":
        adata.X = rsc.get.X_to_GPU(sparse.csr_matrix(adata.X.astype(np.float64)))
        dask_adata.X = as_sparse_cupy_dask_array(dask_adata.X.astype(np.float64))
    elif data_kind == "csc":
        adata.X = rsc.get.X_to_GPU(sparse.csc_matrix(adata.X.astype(np.float64)))
        dask_adata.X = as_csc_cupy_dask_array(dask_adata.X.astype(np.float64))
    elif data_kind == "dense":
        adata.X = cp.array(adata.X.astype(np.float64))
        dask_adata.X = as_dense_cupy_dask_array(dask_adata.X.astype(np.float64))
    else:
        raise ValueError(f"Unknown data_kind {data_kind}")

    is_sparse = data_kind in ("sparse", "csc")
    assert type(adata.X) is type(dask_adata.X._meta)
    cp.testing.assert_array_equal(
        adata.X.toarray() if is_sparse else adata.X,
        dask_adata.X.compute().toarray() if is_sparse else dask_adata.X.compute(),
    )

    rsc.get.anndata_to_CPU(dask_adata)
    rsc.get.anndata_to_CPU(adata)

    assert type(adata.X) is type(dask_adata.X._meta)
    cp.testing.assert_array_equal(
        adata.X.toarray() if is_sparse else adata.X,
        dask_adata.X.compute().toarray() if is_sparse else dask_adata.X.compute(),
    )

    rsc.get.anndata_to_GPU(dask_adata)
    rsc.get.anndata_to_GPU(adata)

    assert type(adata.X) is type(dask_adata.X._meta)
    cp.testing.assert_array_equal(
        adata.X.toarray() if is_sparse else adata.X,
        dask_adata.X.compute().toarray() if is_sparse else dask_adata.X.compute(),
    )

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest
from cupyx.scipy.sparse import csr_matrix as gpu_csr_matrix
from fast_array_utils.stats import mean_var as sc_get_mean_var
from scanpy.datasets import pbmc3k, pbmc68k_reduced
from scipy import sparse

import rapids_singlecell as rsc
from rapids_singlecell._cuda import _mean_var_cuda as _mv
from rapids_singlecell.preprocessing._utils import _get_mean_var as rsc_get_mean_var
from rapids_singlecell.preprocessing._utils import _has_sparse_duplicates, _sum_sparse_duplicates


@pytest.mark.parametrize("data_kind", ["csc", "csr", "dense"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("correction", [0, 1])
def test_mean_var(data_kind, axis, dtype, correction):
    if data_kind == "dense":
        adata = pbmc68k_reduced()
    else:
        adata = pbmc3k()
        if data_kind == "csc":
            adata.X = adata.X.tocsc()

    adata.X = adata.X.astype(dtype)
    cudata = rsc.get.anndata_to_GPU(adata, copy=True)

    mean, var = sc_get_mean_var(adata.X, axis=axis, correction=correction)
    rsc_mean, rsc_var = rsc_get_mean_var(cudata.X, axis=axis, correction=correction)

    cp.testing.assert_allclose(mean, rsc_mean)
    cp.testing.assert_allclose(var, rsc_var)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("gpu", [False, True])
@pytest.mark.parametrize("width", [16, 2**32 + 16], ids=["bitmap", "wide"])
def test_unsorted_sparse_duplicates(fmt, gpu, width):
    # Far-apart minor indices share a low word on wide matrices. The same
    # index may occur in different segments, and the middle segment is empty.
    indices = np.array([width - 1, 1, 15 if width > 16 else 8, 1], dtype=np.int64)
    indptr = np.array([0, 3, 3, 4], dtype=np.int64)
    shape = (3, width) if fmt == "csr" else (width, 3)
    matrix = sparse.csr_matrix if fmt == "csr" else sparse.csc_matrix
    for repeated in (False, True):
        if repeated:
            indices[2] = indices[0]
        X = matrix((np.array([1.0, 2.0, 4.0, 8.0]), indices.copy(), indptr), shape=shape)
        if gpu:
            X = rsc.get.X_to_GPU(X)
        result = _sum_sparse_duplicates(X)
        if repeated:
            assert result is not X
            assert result.has_canonical_format
            cp.testing.assert_array_equal(result.data, [2, 5, 8])
        else:
            assert result is X
        cp.testing.assert_array_equal(X.indices, indices)
        assert X.nnz == 4


def test_unsorted_unique_sparse_reduction_memory():
    # The input takes over 4 MiB. Mean and variance must fit alongside it
    # without copying its indices/data or allocating a full COO sort.
    n = 4096
    per_row = 128
    indices = cp.tile(cp.arange(per_row - 1, -1, -1, dtype=cp.int32), n)
    indptr = cp.arange(n + 1, dtype=cp.int32) * per_row
    X = gpu_csr_matrix((cp.ones(indices.size, dtype=cp.float32), indices, indptr), shape=(n, n))
    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=2 << 20)
    with cp.cuda.using_allocator(pool.malloc):
        mean, var = rsc_get_mean_var(X, axis=1, correction=0)
    p = per_row / n
    cp.testing.assert_allclose(mean, p)
    cp.testing.assert_allclose(var, p * (1 - p))


@pytest.mark.parametrize("axis", [0, 1])
def test_constant_sparse_reduction_memory(axis):
    x = gpu_csr_matrix(cp.full((1024, 1024), 0.1)).T
    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=1 << 20)
    with cp.cuda.using_allocator(pool.malloc):
        mean, var = rsc_get_mean_var(x, axis=axis)
    cp.testing.assert_array_equal(mean, 0.1)
    cp.testing.assert_array_equal(var, 0)


@pytest.mark.parametrize("dtype", [cp.int32, cp.int64])
def test_duplicate_indices_validation(dtype):
    stream = cp.cuda.get_current_stream().ptr
    indptr = cp.array([0, 2], dtype=dtype)
    indices = cp.array([0, 0], dtype=dtype)
    seen = cp.zeros((1, 1), dtype=cp.uint32)
    duplicate = cp.zeros(1, dtype=cp.int32)

    for bad_args in [
        (indptr.reshape(1, 2), indices, seen, duplicate),
        (indptr, indices.reshape(1, 2), seen, duplicate),
        (cp.empty(0, dtype=dtype), indices, seen, duplicate),
        (indptr, indices, cp.zeros(1, dtype=cp.uint32), duplicate),
        (indptr, indices, cp.zeros((0, 1), dtype=cp.uint32), duplicate),
        (indptr, indices, cp.zeros((1, 0), dtype=cp.uint32), duplicate),
        (indptr, indices, seen, cp.zeros(0, dtype=cp.int32)),
        (indptr, indices, seen, cp.zeros((1, 1), dtype=cp.int32)),
    ]:
        with pytest.raises(ValueError, match="duplicate_indices"):
            _mv.duplicate_indices(*bad_args, stream)

    for empty_ptr in (cp.array([0], dtype=dtype), cp.array([0, 0, 0], dtype=dtype)):
        dup = cp.zeros(1, dtype=cp.int32)
        _mv.duplicate_indices(empty_ptr, cp.empty(0, dtype=dtype), seen, dup, stream)
        assert int(dup[0]) == 0


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_duplicate_indices_host_validation(dtype):
    for indptr, indices, words in [
        (np.empty(0, dtype=dtype), np.empty(0, dtype=dtype), 1),
        (np.array([-1, 0], dtype=dtype), np.empty(0, dtype=dtype), 1),
        (np.array([2, 1], dtype=dtype), np.array([0, 1], dtype=dtype), 1),
        (np.array([0, 3], dtype=dtype), np.array([0, 1], dtype=dtype), 1),
        (np.array([0, 1], dtype=dtype), np.array([-1], dtype=dtype), 1),
        (np.array([0, 1], dtype=dtype), np.array([32], dtype=dtype), 1),
        (np.array([0, 1], dtype=dtype), np.array([0], dtype=dtype), 0),
    ]:
        with pytest.raises(ValueError, match="duplicate_indices_host"):
            _mv.duplicate_indices_host(indptr, indices, words)

    assert _mv.duplicate_indices_host(np.array([0], dtype=dtype), np.empty(0, dtype=dtype), 0) is False
    assert _mv.duplicate_indices_host(np.array([0, 0, 0], dtype=dtype), np.empty(0, dtype=dtype), 0) is False


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("gpu", [False, True])
def test_has_sparse_duplicates_mixed_index_dtypes(fmt, gpu, monkeypatch):
    matrix = sparse.csr_matrix if fmt == "csr" else sparse.csc_matrix
    shape = (2, 4) if fmt == "csr" else (4, 2)
    xp = cp if gpu else np

    def make_mixed(indices):
        X = matrix(
            (np.array([1.0, 2.0, 3.0]), np.array(indices, dtype=np.int32), np.array([0, 2, 3], dtype=np.int64)),
            shape=shape,
        )
        if gpu:
            X = rsc.get.X_to_GPU(X)
        X.indptr = X.indptr.astype(xp.int64)
        X.indices = X.indices.astype(xp.int32)
        if hasattr(X, "_has_canonical_format"):
            del X._has_canonical_format
        return X

    X_canon = make_mixed([0, 2, 1])
    X_canon.has_canonical_format = True

    def fail_lexsort(*args, **kwargs):
        raise AssertionError("batched sort fallback should not run for canonical matrices")

    monkeypatch.setattr(xp, "lexsort", fail_lexsort)
    assert _has_sparse_duplicates(X_canon) is False
    monkeypatch.undo()

    X_dup = make_mixed([1, 1, 0])
    assert _has_sparse_duplicates(X_dup) is True
    X_dup.has_canonical_format = False
    assert _has_sparse_duplicates(X_dup) is True

    X_uniq = make_mixed([2, 0, 1])
    X_uniq.has_canonical_format = False
    assert _has_sparse_duplicates(X_uniq) is False

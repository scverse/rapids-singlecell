"""Sparse Seurat v3 clipping and PCA gene counts."""

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest
from cupyx.scipy import sparse

from rapids_singlecell._cuda import _hvg_cuda, _spca_cuda
from rapids_singlecell.preprocessing._hvg._seurat_v3 import _clip_square_sum_dense, _clip_square_sum_sparse
from rapids_singlecell.preprocessing._utils import _get_mean_var
from rapids_singlecell.tools._utils import _nan_mean


@pytest.mark.parametrize("storage", [sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize("layout", ["indptr", "indices", "data", "mixed_indices"])
def test_sparse_reductions_preserve_fp64(storage, layout):
    # The two values become identical when rounded to FP32.
    n = 2**24
    dense = cp.array([[n, n + 1], [n + 1, n]], dtype=cp.float64)
    x = storage(dense)
    if layout == "mixed_indices":
        x.indptr = x.indptr.astype(cp.int64)
    else:
        buf = getattr(x, layout)
        strided = cp.empty(buf.size * 2, dtype=buf.dtype)[::2]
        strided[:] = buf
        setattr(x, layout, strided)

    for axis in (0, 1):
        mean, var = _get_mean_var(x, axis=axis)
        cp.testing.assert_array_equal(mean, dense.mean(axis=axis))
        cp.testing.assert_array_equal(var, dense.var(axis=axis, ddof=1))
        cp.testing.assert_array_equal(_nan_mean(x, axis=axis), mean)
    sq, total = _clip_square_sum_sparse(x, cp.full(2, cp.inf))
    cp.testing.assert_array_equal(total, dense.sum(axis=0))
    cp.testing.assert_array_equal(sq, (dense**2).sum(axis=0))


@pytest.mark.parametrize("storage", [sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize("dtype", [cp.float32, cp.float64])
def test_clip_sparse(storage, dtype):
    with cp.cuda.Stream(non_blocking=True):
        x = cp.zeros((71, 5), dtype=dtype)
        x[:, 0] = cp.arange(len(x))
        x[7, 1] = cp.nan
        x[9, 2] = 4
        limits = cp.array([20.5, 1, cp.nan, cp.nan, 3])
        actual = _clip_square_sum_sparse(storage(x), limits)
        expected = _clip_square_sum_dense(x, limits)
        for result, target in zip(actual, expected, strict=True):
            cp.testing.assert_array_equal(result, target)


@pytest.mark.parametrize("storage", [sparse.csr_matrix, sparse.csc_matrix])
def test_clip_repeatable(storage):
    x = cp.asarray(np.maximum(np.random.default_rng(792).standard_normal((1933, 73)), 0))
    compressed = storage(x)
    limits = cp.linspace(0.1, 2.5, x.shape[1])
    first = _clip_square_sum_sparse(compressed, limits)
    for result, target in zip(first, _clip_square_sum_dense(x, limits), strict=True):
        cp.testing.assert_allclose(result, target, rtol=1e-12)
    for _ in range(2):
        actual = _clip_square_sum_sparse(compressed, limits)
        for result, target in zip(actual, first, strict=True):
            cp.testing.assert_array_equal(result.view(cp.uint8), target.view(cp.uint8))


@pytest.mark.parametrize("dtype", [cp.int32, cp.int64])
def test_wide_sparse_clipping_and_counts(dtype):
    # Too few entries per tile to amortize a sweep.
    n = 65536
    ptr = cp.array([0, 3, 3, 4], dtype=dtype)
    idx = cp.array([n - 1, 0, 1, 1], dtype=dtype)
    data = cp.array([cp.nan, 4, 9, 1])
    clip = cp.full(n, 2.0)
    clip[0] = cp.nan
    sq, total = cp.empty(n), cp.empty(n)
    _hvg_cuda.clip_square_sum(ptr, idx, data, clip_val=clip, sq_sum=sq, sum=total)
    for result, value in [(sq, 5), (total, 3)]:
        expected = cp.zeros(n)
        expected[0] = expected[-1] = cp.nan
        expected[1] = value
        cp.testing.assert_array_equal(result, expected)
    counts = cp.zeros(n, dtype=cp.int32)
    _spca_cuda.check_zero_genes(idx, out=counts, nnz=4, num_genes=n, indptr=ptr)
    cp.testing.assert_array_equal(counts, cp.bincount(idx, minlength=n))


@pytest.mark.parametrize("offsets", [[], [[0, 2]], [1, 2], [0, -1, 2], [0, 2, 1, 2], [0, 1], [0, 3]])
def test_invalid_offsets_leave_outputs_untouched(offsets):
    ptr = cp.asarray(offsets, dtype=cp.int32)
    idx = cp.arange(2, dtype=cp.int32)
    counts = cp.full(2, 7, dtype=cp.int32)
    sq, total = cp.full(2, 7.0), cp.full(2, 7.0)
    with pytest.raises(ValueError, match="indptr"):
        _spca_cuda.check_zero_genes(idx, out=counts, nnz=2, num_genes=2, indptr=ptr)
    with pytest.raises(ValueError, match="indptr"):
        _hvg_cuda.clip_square_sum(ptr, idx, cp.ones(2), clip_val=cp.ones(2), sq_sum=sq, sum=total)
    for out in (counts, sq, total):
        cp.testing.assert_array_equal(out, cp.full_like(out, 7))


def test_validate_offsets_rejects_capture_before_launch():
    ptr = cp.arange(3, dtype=cp.int32)
    idx = cp.arange(2, dtype=cp.int32)
    out = cp.zeros(2, cp.int32)
    stream = cp.cuda.Stream(non_blocking=True)
    cp.cuda.get_current_stream().synchronize()
    stream.begin_capture()
    try:
        with pytest.raises(ValueError, match="stream capture"):
            _spca_cuda.check_zero_genes(idx, out=out, nnz=2, num_genes=2, indptr=ptr, stream=stream.ptr)
    finally:
        stream.end_capture()


def test_invalid_sparse_shapes():
    ptr = cp.array([0, 2], dtype=cp.int32)
    idx = cp.arange(2, dtype=cp.int32)
    with pytest.raises(ValueError, match="nnz"):
        _spca_cuda.check_zero_genes(idx, out=cp.zeros_like(idx), nnz=3, num_genes=2)
    with pytest.raises(ValueError, match="out"):
        _spca_cuda.check_zero_genes(idx, out=cp.zeros_like(idx[:1]), nnz=2, num_genes=2, indptr=ptr)
    outputs = {"clip_val": cp.ones(2), "sum": cp.empty(2), "sq_sum": cp.empty(2)}
    with pytest.raises(ValueError, match="indices"):
        _hvg_cuda.clip_square_sum(ptr, idx[:1], cp.ones(2), **outputs)
    with pytest.raises(ValueError, match="column"):
        _hvg_cuda.clip_square_sum(ptr, idx, cp.ones(2), is_csc=True, **outputs)
    for name in outputs:
        with pytest.raises(ValueError, match="column"):
            _hvg_cuda.clip_square_sum(ptr, idx, cp.ones(2), **{**outputs, name: cp.ones(1)})


def test_clip_overlapping_views():
    limits = cp.ones(32)
    with pytest.raises(ValueError, match="overlap"):
        _hvg_cuda.clip_square_sum(
            cp.array([0, 1], cp.int32),
            cp.zeros(1, cp.int32),
            cp.ones(1),
            clip_val=limits,
            sq_sum=cp.zeros(32),
            sum=limits,
        )

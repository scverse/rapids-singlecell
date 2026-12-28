from __future__ import annotations

import math
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import cupy as cp
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData
from cupy._core import _routines_linalg
from cupyx.scipy import sparse as cusparse
from scanpy.datasets import pbmc3k, pbmc3k_processed
from scipy import sparse

import rapids_singlecell as rsc
from rapids_singlecell._cuda import _spca_cuda as kernels
from rapids_singlecell.preprocessing._sparse_pca import _csr_column_index, _helper, _sparse_pca
from rapids_singlecell.preprocessing._sparse_pca._block_lanczos import randomized_svd
from rapids_singlecell.preprocessing._sparse_pca._csr_adjoint import _CSRAdjoint
from rapids_singlecell.preprocessing._sparse_pca._operators import mean_centered_operator
from rapids_singlecell.preprocessing._sparse_pca._ordered import _gram_parameters, _ordered_gram
from rapids_singlecell.preprocessing._sparse_pca._svd_lanczos import lanczos_svd

A = pytest.importorskip("anndata.acc").A

# Reference values computed with sklearn PCA
A_list = [
    [0, 0, 7, 0, 0],
    [8, 5, 0, 2, 0],
    [6, 0, 0, 2, 5],
    [0, 0, 0, 1, 0],
    [8, 8, 2, 1, 0],
    [0, 0, 0, 4, 5],
]

A_pca = np.array(
    [
        [-4.4783009, 5.55508466, 1.73111572, -0.06029139, 0.17292555],
        [5.4855141, -0.42651191, -0.74776055, -0.74532146, 0.74633582],
        [0.01161428, -4.0156662, 2.37252748, -1.33122372, -0.29044446],
        [-3.61934397, 0.48525412, -2.96861931, -1.16312545, -0.33230607],
        [7.14050048, 1.86330409, -0.05786325, 1.25045782, -0.50213107],
        [-4.53998399, -3.46146476, -0.32940009, 2.04950419, 0.20562023],
    ]
)

A_svd = np.array(
    [
        [-0.77034038, -2.00750922, 6.64603489, -0.39669256, -0.22212097],
        [-9.47135856, -0.6326006, -1.33787112, -0.24894361, -1.02044665],
        [-5.90007339, 4.99658727, 0.70712592, -2.15188849, 0.30430008],
        [-0.19132409, 0.42172251, 0.11169531, 0.50977966, -0.71637566],
        [-11.1286238, -2.73045559, 0.08040596, 1.06850585, 0.74173764],
        [-1.50180389, 5.56886849, 1.64034442, 2.24476032, -0.05109001],
    ]
)


def _pbmc3k_normalized() -> AnnData:
    pbmc = pbmc3k()
    pbmc.X = pbmc.X.astype("float64")
    sc.pp.filter_genes(pbmc, min_counts=1)
    sc.pp.log1p(pbmc)
    sc.pp.normalize_total(pbmc)
    sc.pp.highly_variable_genes(pbmc)
    return pbmc


# =============================================================================
# Basic PCA correctness tests
# =============================================================================


@pytest.mark.parametrize("use_array", [False, True])
@pytest.mark.parametrize("use_sparse", [True, False])
def test_pca_correctness_zero_center(use_sparse, use_array):
    """Test PCA correctness against reference values (zero_center=True)."""
    A = np.array(A_list).astype("float64")
    if use_sparse:
        A = sparse.csr_matrix(A)

    adata = AnnData(A)
    if use_array:
        # feeding the matrix directly should return the embedding
        X_pca = rsc.pp.pca(adata.X, n_comps=4, zero_center=True)
    else:
        rsc.pp.pca(adata, n_comps=4, zero_center=True)
        X_pca = adata.obsm["X_pca"]

    # Compare absolute values (signs can flip)
    np.testing.assert_allclose(
        np.abs(cp.asnumpy(X_pca)),
        np.abs(A_pca[:, :4]),
        rtol=1e-5,
        atol=1e-5,
    )


def test_pca_return_info_array():
    """`return_info=True` returns the 4-tuple for matrix input (Scanpy parity)."""
    A = np.array(A_list).astype("float64")
    out = rsc.pp.pca(cp.asarray(A), n_comps=4, return_info=True)
    assert isinstance(out, tuple) and len(out) == 4
    X_pca, components, variance_ratio, variance = out
    assert cp.asnumpy(X_pca).shape == (6, 4)
    assert cp.asnumpy(components).shape == (4, 5)
    assert cp.asnumpy(variance_ratio).shape == (4,)
    assert cp.asnumpy(variance).shape == (4,)
    np.testing.assert_allclose(np.abs(cp.asnumpy(X_pca)), np.abs(A_pca[:, :4]), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("use_sparse", [True, False])
def test_pca_correctness_no_center(use_sparse):
    """Test truncated SVD correctness (zero_center=False)."""
    A = np.array(A_list).astype("float64")
    if use_sparse:
        A = sparse.csr_matrix(A)

    adata = AnnData(A)
    rsc.pp.pca(adata, n_comps=4, zero_center=False)

    np.testing.assert_allclose(
        np.abs(adata.obsm["X_pca"]),
        np.abs(A_svd[:, :4]),
        rtol=1e-5,
        atol=1e-5,
    )


# =============================================================================
# Sparse solver correctness tests
# =============================================================================


def _covariance_pca(x, n_comps=2, **kwargs):
    return rsc.pp.pca(x, n_comps=n_comps, svd_solver="covariance_eigh", dtype=x.dtype, return_info=True, **kwargs)


def _gpu_csr(x, ptr_dtype, index_dtype=None):
    gpu = cusparse.csr_matrix(x)
    assert gpu.has_canonical_format
    gpu.indptr = gpu.indptr.astype(ptr_dtype, copy=False)
    gpu.indices = gpu.indices.astype(index_dtype or ptr_dtype, copy=False)
    return gpu


def _assert_repeatable(first, repeated):
    for a, b in zip(first, repeated, strict=True):
        np.testing.assert_array_equal(a, b, strict=True)
        assert a.tobytes() == b.tobytes()


def _check_covariance(result, reference, divisor, *, n_comps, tol=1e-11, atol=1e-12):
    scores, axes, ratio, variance = result
    # The smaller of the two Gram matrices has the same nonzero spectrum.
    tall = reference if reference.shape[0] >= reference.shape[1] else reference.T
    eigen = np.linalg.eigvalsh(tall.T @ tall / divisor)[::-1]
    np.testing.assert_allclose(variance, eigen[:n_comps], rtol=tol)
    np.testing.assert_allclose(ratio, eigen[:n_comps] / eigen.sum(), rtol=tol)
    np.testing.assert_allclose(scores, reference @ axes.T, rtol=tol, atol=atol)


_MIXED_INDICES = [(cp.int32, cp.int64), (cp.int64, cp.int32)]
_COVARIANCE_CASES = pytest.mark.parametrize(
    ("use_csr", "zero_center"), [(False, True), (True, True), (True, False)], ids=["dense", "csr", "uncentered-csr"]
)


@pytest.mark.parametrize(("ptr_dtype", "index_dtype"), [(cp.int32, cp.int32), *_MIXED_INDICES])
@pytest.mark.parametrize(("dtype", "density"), [(np.float32, 0.13), (np.float64, 0.13), (np.float64, 0.70)])
def test_in_memory_sparse_covariance_reproducible(dtype, density, ptr_dtype, index_dtype):
    rng = np.random.default_rng(91)
    x = sparse.random(8193, 97, density=density, format="csr", dtype=dtype, random_state=rng)
    x.data *= (1 + x.indices % 17).astype(dtype)
    x_gpu = _gpu_csr(x, ptr_dtype, index_dtype)
    result = rsc.pp.pca(x_gpu, n_comps=9, dtype=dtype, return_info=True)
    for _ in range(2):
        _assert_repeatable(result, _covariance_pca(x_gpu, n_comps=9))
    assert (x_gpu.indptr.dtype, x_gpu.indices.dtype) == (ptr_dtype, index_dtype)
    dense = x.toarray().astype(np.float64)
    tol = 2e-5 if dtype == np.float32 else 1e-11
    _check_covariance(result, dense - dense.mean(axis=0), len(dense), n_comps=9, tol=tol, atol=tol)


@pytest.mark.parametrize(("ptr_dtype", "index_dtype"), _MIXED_INDICES)
@pytest.mark.parametrize("automatic", [False, True], ids=["array", "anndata"])
@pytest.mark.parametrize("sparse_type", [cusparse.csr_matrix, cusparse.csc_matrix])
def test_sparse_pca_mixed_indices_with_mask(ptr_dtype, index_dtype, automatic, sparse_type):
    data = cp.arange(1, 9, dtype=cp.float64).reshape(4, 2)
    x = sparse_type(cp.column_stack((data, data[:, 0])))
    x.indptr = x.indptr.astype(ptr_dtype, copy=False)
    x.indices = x.indices.astype(index_dtype, copy=False)
    mask = np.array([True, True, False])
    if automatic:
        adata = AnnData(x)
        adata.var["highly_variable"] = mask
        rsc.pp.pca(adata, n_comps=1, dtype="float64")
        variance = adata.uns["pca"]["variance"]
    else:
        _, _, _, variance = _covariance_pca(x, n_comps=1, mask=mask)
    # Both retained columns center to [-3, -1, 1, 3].
    np.testing.assert_allclose(variance, [10.0], rtol=1e-12)
    assert (x.indptr.dtype, x.indices.dtype) == (ptr_dtype, index_dtype)


@pytest.mark.parametrize("zero_center", [True, False])
def test_sparse_pca_strided_data(zero_center):
    data = cp.arange(1, 9, dtype=cp.float64)[::2]
    cols = cp.repeat(cp.arange(4, dtype=cp.int32), 2)[::2]
    ptr = cp.repeat(cp.arange(5, dtype=cp.int32), 2)[::2]
    x = cusparse.csr_matrix((data, cols, ptr), shape=(4, 4))
    assert x.has_canonical_format
    assert not x.data.flags.c_contiguous
    expected = np.diag([1.0, 3.0, 5.0, 7.0])
    if zero_center:
        expected -= expected.mean(axis=0)
    result = _covariance_pca(x, zero_center=zero_center)
    _check_covariance(result, expected, 4 if zero_center else 3, n_comps=2, tol=1e-12)
    assert not x.data.flags.c_contiguous


def test_sparse_pca_binding_dimensions():
    ptr = cp.asarray([0, 1], dtype=cp.int32)
    cols = cp.zeros(1, dtype=cp.int32)
    data = cp.ones(1, dtype=cp.float32)
    stream = cp.cuda.get_current_stream().ptr
    tile = data.reshape(1, 1)
    with pytest.raises(ValueError, match="pca_project_csr"):
        kernels.pca_project_csr(ptr, cols, data, cp.empty((1, 2), data.dtype), data, tile, stream)
    with pytest.raises(ValueError, match="pca_column_sums"):
        kernels.pca_column_sums(ptr, cols, data, cp.empty(1, dtype=cp.float64), stream)
    with pytest.raises(ValueError, match="pca_center_csr"):
        kernels.pca_center_csr(ptr[:1], cols, data, data.astype(cp.float64), tile, stream)
    with pytest.raises(ValueError, match="top_eigenpairs"):
        kernels.top_eigenpairs(cp.empty((3, 3)), cp.empty(2), 1, stream, cp.cuda.device.get_cusolver_handle())
    index = cp.empty((1, 1), dtype=cp.uint64)
    partial = cp.empty((1, data.itemsize), dtype=cp.uint8)
    unaligned = cp.empty((1, 1 + data.itemsize), dtype=cp.uint8)[:, 1:]
    for idx, workspace in [(index, partial[:, :0]), (index[:, :0], partial), (index, unaligned)]:
        with pytest.raises(ValueError, match="ordered_gram"):
            kernels.ordered_gram(ptr, cols, data, idx, workspace, tile, 0, -1, stream)


def test_pca_bindings_reject_temporary_buffers():
    stream = cp.cuda.get_current_stream().ptr
    data = cp.ones(4, dtype=cp.float64)
    for values, dtype in [(data[::2], cp.uint32), (data, cp.uint64)]:
        with pytest.raises(TypeError):
            kernels.gram_bounds(values, cp.zeros(2, dtype=dtype), stream)

    planes = cp.empty(2 * 32 * 64 + 1, dtype=cp.uint16)[1:].reshape(2, 32, 64)
    tile = cp.ones((2, 2), dtype=cp.float32)
    with pytest.raises(ValueError, match="aligned"):
        kernels.gram_tensorcore(tile, planes, cp.empty((2, 2), cp.uint32), cp.zeros((2, 2), cp.float64), stream)


def test_sparse_pca_empty_kernel_inputs():
    ptr = cp.zeros(1, dtype=cp.int32)
    cols = cp.empty(0, dtype=cp.int32)
    data = cp.empty(0, dtype=cp.float32)
    stream = cp.cuda.get_current_stream().ptr
    limits = cp.zeros(2, dtype=cp.uint32)
    kernels.gram_bounds(data, limits, stream)
    cp.testing.assert_array_equal(limits, [0, 0])
    for bits in (-1, 0, 41, 64):
        gram = cp.full((2, 2), cp.nan, dtype=cp.float32)
        kernels.ordered_gram(
            ptr, cols, data, cp.empty((1, 1), cp.uint64), cp.empty((1, 48), cp.uint8), gram, 0, bits, stream
        )
        cp.testing.assert_array_equal(gram, cp.zeros_like(gram))
    kernels.pca_column_sums(ptr, cols, data, cp.empty((0, 2), dtype=cp.float64), stream)
    kernels.pca_center_csr(ptr, cols, data, cp.zeros(2, dtype=cp.float64), cp.empty((0, 2), data.dtype), stream)


def test_tiled_pca_csr_centering():
    rng = np.random.default_rng(7)
    # Cross two 512-column histogram boundaries, with empty rows in every block.
    dense = rng.integers(-8, 9, size=(73, 1025)).astype(np.float32)
    dense[rng.random(dense.shape) < 0.85] = 0
    dense[::4] = 0
    x = cusparse.csr_matrix(cp.asarray(dense))
    x.sort_indices()
    partial = cp.empty((3, x.shape[1]), dtype=cp.float64)
    stream = cp.cuda.get_current_stream().ptr
    kernels.pca_column_sums(x.indptr, x.indices, x.data, partial, stream)
    total = partial.sum(axis=0)
    np.testing.assert_array_equal(total.get(), dense.sum(axis=0, dtype=np.float64))

    mean = total / len(dense)
    tile = cp.empty((17, x.shape[1]), dtype=x.dtype)
    kernels.pca_center_csr(x.indptr[11:29], x.indices, x.data, mean, tile, stream)
    expected = dense[11:28] - dense.mean(axis=0, dtype=np.float64)
    np.testing.assert_array_equal(tile.get(), expected.astype(x.dtype))


def test_unsorted_csr_without_duplicates(monkeypatch):
    monkeypatch.setattr(_helper, "_CSR_SORT_BATCH_NNZ", 8)
    n_cols = 29  # One row exceeds the batch target.
    indices = np.r_[np.arange(n_cols)[::-1], 4, 1, 3].astype(np.int32)
    indptr = np.array([0, 0, n_cols, n_cols, n_cols, len(indices), len(indices)], dtype=np.int32)
    data = -indices.astype(np.float32)  # Includes an explicitly stored zero.
    host = sparse.csr_matrix((data, indices, indptr), shape=(6, n_cols))
    x = cusparse.csr_matrix(host)
    result = _helper._canonical_csr(x)
    expected = host.sorted_indices()
    for key in ("data", "indices", "indptr"):
        np.testing.assert_array_equal(getattr(result, key).get(), getattr(expected, key))
        np.testing.assert_array_equal(getattr(x, key).get(), getattr(host, key))
    assert result.has_canonical_format


@pytest.mark.parametrize("column_offset", [0, 2**31])
def test_tiled_pca_csr_duplicates(column_offset, monkeypatch):
    monkeypatch.setattr(_helper, "_CSR_SORT_BATCH_NNZ", 5)
    # Row 0 requires FP64 accumulation. Row 2 must cancel the large pair before adding 1.
    values = cp.asarray([2**30, 4, 1, 3, -(2**30), 0.125, 2**60, 0.125, -(2**60), 1], dtype=cp.float32)
    cols = cp.asarray([2, 1, 2, 0, 2, 1, 0, 1, 0, 0], dtype=cp.int64) + column_offset
    ptr = cp.asarray([0, 5, 5, 10, 10])
    x = cusparse.csr_matrix((values, cols, ptr), shape=(4, column_offset + 3))
    x.indices, x.indptr = cols.astype(cp.int64), ptr.astype(cp.int64)
    for _ in range(2):
        canonical = _helper._canonical_csr(x)
        indptr, indices, data = canonical.indptr, canonical.indices, canonical.data
        assert indptr.dtype == indices.dtype == cp.int64
        np.testing.assert_array_equal(indptr.get(), [0, 3, 3, 5, 5])
        np.testing.assert_array_equal(indices.get(), np.array([0, 1, 2, 0, 1]) + column_offset)
        np.testing.assert_array_equal(data.get(), [3, 4, 1, 1, 0.25])
    np.testing.assert_array_equal(x.indices.get(), cols.get())
    np.testing.assert_array_equal(x.indptr.get(), ptr.get())


@pytest.mark.parametrize(("dtype", "index_dtype", "pcs"), [(np.float32, cp.int32, 1), (np.float64, cp.int64, 17)])
def test_sparse_pca_fixed_projection(dtype, index_dtype, pcs):
    rng = np.random.default_rng(81)
    x = rng.normal(size=(257, 513)).astype(dtype)
    x[rng.random(x.shape) < 0.95] = 0
    x[::13] = 0
    x[1] = rng.normal(size=x.shape[1])
    gpu = _gpu_csr(sparse.csr_matrix(x), index_dtype)
    weights = rng.normal(size=(x.shape[1], pcs)).astype(dtype)
    mean = x.mean(axis=0, dtype=np.float64).astype(dtype)
    pca = _sparse_pca.CovariancePCA(n_components=pcs)
    pca.mean_, pca.components_ = cp.asarray(mean), cp.asarray(weights.T)
    scores = pca._transform_cupy(gpu)
    np.testing.assert_array_equal(scores, pca._transform_cupy(gpu))
    np.testing.assert_allclose(
        scores, (x.astype(np.float64) - mean) @ weights, atol=5e-5 if dtype == np.float32 else 1e-12
    )


def _tensor_gram(x, *, split=1):
    rows, cols = x.shape
    planes = cp.empty((2, (rows + 31) // 32 * 32, (cols + 63) // 64 * 64), dtype=cp.uint16)
    ranges = cp.empty((2, cols), dtype=cp.uint32)
    tiles = cp.split(cp.asarray(x), split)

    results = []
    for _ in range(2):
        gram = cp.zeros((cols, cols), dtype=cp.float64)
        for tile in tiles:
            kernels.gram_tensorcore(tile, planes, ranges, gram, cp.cuda.get_current_stream().ptr)
        results.append(gram.get())
    np.testing.assert_array_equal(*results)
    return results[0]


def test_tensorcore_gram_small_slabs_and_cancellation():
    x = np.tile(np.array([[3.75], [-3.75]], dtype=np.float32), (2048, 3))
    x[:32] = np.tile([[16384], [-16384]], (16, 3))
    # The first feature's small slabs each contribute less than half an ULP
    # of its first slab. The other two features also cancel a large cross term.
    x[-32:, 1] = x[:32, 1]
    x[-32:, 2] = -x[:32, 2]
    reference = x.astype(np.float64)
    np.testing.assert_array_equal(_tensor_gram(x), np.triu(reference.T @ reference))


@pytest.mark.parametrize("cols", [131, 513])
def test_tensorcore_gram_partial_tiles_and_exceptional_features(cols):
    rng = np.random.default_rng(8)
    # Odd dimensions, a zero column, and two wide-range columns in different panels.
    x = rng.standard_normal((113, cols)).astype(np.float32)
    x[:, [0, 64, 130]] = 0
    x[:, 129] = np.finfo(np.float32).smallest_subnormal
    x[:2, 0] = [2.0**66, 2.0**-45]
    x[1:3, 64] = [1, -(2.0**80)]
    # Only small values overlap, including one pair below the high plane's range.
    for col, large, small in [(127, 2.0**35, 1.0), (65, 2.0**26, 1.13)]:
        pair = x[:, col : col + 2]
        pair.fill(0)
        pair[:2, 0] = pair[2:4, 1] = [large, -large]
        pair[4:6] = [[small], [-small]]
    reference = x.astype(np.float64).T @ x.astype(np.float64)
    # Reuse the same workspace for a smaller final tile.
    actual = _tensor_gram(x, split=[101])
    np.testing.assert_array_equal(actual[[0, 127], [64, 128]], [2.0**-45, 2.0])
    np.testing.assert_allclose(actual[65, 66], reference[65, 66], rtol=2e-6)
    scale = np.sqrt(reference.diagonal())
    error = np.abs(actual - np.triu(reference))
    assert np.all(error <= 2e-6 * scale[:, None] * scale[None, :])


@pytest.mark.parametrize(
    ("dtype", "exponent", "bits"),
    [(np.float32, 3, 0), (np.float32, 12, 52), (np.float32, 20, 52), (np.float64, 12, 52)],
)
def test_sparse_gram_exact_products(dtype, exponent, bits):
    big, small = 2.0**exponent, 2.0**-exponent
    # The cross term cancels to a value much smaller than either large product.
    near = np.nextafter(dtype(1), dtype(2))
    x = np.array([[big, big], [small, small], [big, -big], [near, near], [near, -near]], dtype=dtype)
    gpu_x = cusparse.csr_matrix(cp.asarray(x))
    assert _gram_parameters(gpu_x).bits == bits
    reference = np.zeros((2, 2), dtype=dtype)
    for i, j in zip(*np.triu_indices(2), strict=True):
        reference[i, j] = math.fsum(x[:, i] * x[:, j])
    np.testing.assert_array_equal(_ordered_gram(gpu_x).get(), reference)
    np.testing.assert_array_equal(_ordered_gram(gpu_x[::-1].copy()).get(), reference)


@pytest.mark.parametrize("extra", [0, 1])
def test_sparse_gram_carry_rounding(extra):
    # Integer carries and borrows leave 256 plus a half ULP (or just above).
    count = 128 + extra
    near = np.nextafter(1.0, 2.0)
    x = np.array([[16, 16]] * 32 + [[16, -16]] * 31 + [[near, 1], [1, -1]] * count)
    gpu_x = cusparse.csr_matrix(cp.asarray(x))
    assert _gram_parameters(gpu_x).bits == 64
    expected = np.nextafter(256.0, np.inf) if extra else 256.0
    assert _ordered_gram(gpu_x)[0, 1].item() == expected
    assert _ordered_gram(gpu_x[::-1].copy())[0, 1].item() == expected


def test_sparse_gram_full_batch_carry():
    # A full batch in a single part nearly fills both signed accumulators.
    n = 32768
    a = np.nextafter(32.0, 0.0)
    data = cp.tile(cp.asarray([a, -a, 0.5]), n)
    x = cusparse.csr_matrix((data, cp.tile(cp.arange(3), n), cp.arange(0, data.size + 1, 3)), shape=(n, 2048))
    assert _gram_parameters(x).bits == 64
    assert _ordered_gram(x)[0, 1].item() == -(a * a) * n


def test_sparse_gram_cancellation_across_integer_words():
    big, small = 1.5 * 2**13, 2.0**-14
    # The two large squares cancel. Only one ULP of small**2 survives.
    magnitudes = [big, 2 * small, small, small, 2 * small, big]
    x = np.column_stack((magnitudes, magnitudes))
    x[2, 1] = np.nextafter(small, np.inf)
    x[3:, 1] *= -1
    for rows in (x, x[::-1]):
        gram = _ordered_gram(cusparse.csr_matrix(cp.asarray(rows)))
        assert gram[0, 1].item() == 2.0**-80


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sparse_gram_subnormal_sum(dtype):
    info = np.finfo(dtype)
    value = dtype(2.0 ** (info.minexp // 2))
    larger = np.nextafter(value, dtype(np.inf))
    # Normal products cancel to a subnormal. Keep a stored negative zero.
    data = cp.asarray([value, value, value, -larger, -0.0, value], dtype=dtype)
    x = cusparse.csr_matrix((data, cp.asarray([0, 1] * 3), cp.asarray([0, 2, 4, 6])), shape=(3, 2))
    assert _ordered_gram(x)[0, 1].item() == -info.smallest_subnormal


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sparse_gram_wide_range(dtype):
    # The only overlapping values in the two columns have a tiny product.
    x = np.array([[2.0**40, 0], [0, -(2.0**40)], [2.0**-40, -(2.0**-40)]], dtype=dtype)
    expected = np.triu(x.T @ x)
    for ptr_dtype, index_dtype in [(cp.int32, cp.int32), *_MIXED_INDICES, (cp.int64, cp.int64)]:
        gpu_x = _gpu_csr(cp.asarray(x), ptr_dtype, index_dtype)
        assert _gram_parameters(gpu_x).bits == -1
        np.testing.assert_array_equal(_ordered_gram(gpu_x).get(), expected)
    # The integer conversion must also exclude a product overflowing the input dtype.
    limit = 2.0 ** (np.finfo(dtype).maxexp // 2)
    overflowing = cusparse.csr_matrix(cp.asarray([[limit, 0], [0, 1]], dtype=dtype))
    assert _gram_parameters(overflowing).bits == -1
    np.testing.assert_array_equal(_ordered_gram(overflowing).get(), [[np.inf, 0], [0, 1]])


@pytest.mark.parametrize(
    ("dtype", "index_dtype", "stride"),
    [(np.float32, cp.int32, 32), (np.float32, cp.int64, 128), (np.float64, cp.int32, 128), (np.float64, cp.int64, 128)],
)
def test_sparse_gram_csr_fallback(dtype, index_dtype, stride):
    rng = np.random.default_rng(17)
    # Long, short and empty rows, including products across the 2048-column panel boundary.
    x = np.zeros((137, 2051), dtype=dtype)
    x[:, ::stride] = rng.normal(size=x[:, ::stride].shape)
    x[::3, -40:] = rng.normal(size=x[::3, -40:].shape)
    x[1::3, :1984] = 0
    x[::7] = 0
    x[1, 0], x[2, -1] = 2.0**40, 2.0**-40
    host = sparse.csr_matrix(x)
    gpu = _gpu_csr(host, index_dtype)
    assert _gram_parameters(gpu).bits == -1

    with patch.object(cusparse.csr_matrix, "tocsc", side_effect=AssertionError("expected direct CSR accumulation")):
        gram = _ordered_gram(gpu).get()
        np.testing.assert_array_equal(_ordered_gram(gpu).get(), gram)
    expected = np.triu((host.T @ host).toarray())
    tol = 2e-5 if dtype == np.float32 else 2e-12
    np.testing.assert_allclose(gram, expected, rtol=tol, atol=tol)
    # Reuse the same index across five batches, including a partial final batch.
    p = x.shape[1]
    index = cp.empty(((p + 31) // 32, 32), dtype=cp.uint64)
    output = cp.empty((p, p), dtype=gpu.dtype)
    partial = output.view(cp.uint8).reshape(1, -1)
    kernels.ordered_gram(
        gpu.indptr, gpu.indices, gpu.data, index, partial, output, 0, -1, cp.cuda.get_current_stream().ptr
    )
    np.testing.assert_allclose(output.get(), expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("solver", [None, "auto", "full", "jacobi"])
def test_dense_solver_dispatch(solver):
    # The broadcast input also covers matrices large enough for multiple covariance tiles.
    x = np.broadcast_to(np.float32(1), (32_768, 2_000))
    scores = np.empty((len(x), 1), dtype=x.dtype)
    with patch("cuml.decomposition.PCA") as estimator:
        estimator.return_value.fit_transform.return_value = scores
        assert rsc.pp.pca(x, n_comps=1, svd_solver=solver) is scores
    assert estimator.call_args.kwargs["svd_solver"] == (solver or "auto")


@pytest.mark.parametrize(
    ("dtype", "tensor_gram", "n_cols", "direct_nnz"),
    [
        (np.float64, False, 10, 100),
        (np.float32, False, 512, 5120),
        (np.float32, True, 10, 100),
        (np.float32, True, 512, 4000),
        (np.float32, True, 2500, 5000),
    ],
)
def test_centered_csr_density_cutoff(dtype, tensor_gram, n_cols, direct_nnz):
    x = np.zeros((25, n_cols), dtype=dtype)
    x.flat[:direct_nnz] = 1
    with patch.object(_sparse_pca, "_use_tensor_gram", return_value=tensor_gram):
        for extra in (0, 1):
            x.flat[direct_nnz] = extra
            model = _sparse_pca.CovariancePCA(n_components=2)
            model.fit_transform(cusparse.csr_matrix(cp.asarray(x)))
            assert model._project_centered_tiles == bool(extra)


@pytest.mark.parametrize("matrix", [sparse.csr_matrix, cusparse.csr_matrix], ids=["scipy", "cupy"])
def test_unknown_sparse_solver(matrix):
    with pytest.raises(ValueError, match="svd_solver.*lanzcos"):
        rsc.pp.pca(matrix(sparse.eye(6, format="csr")), n_comps=2, svd_solver="lanzcos")


def test_wide_sparse_solver_dispatch():
    x = sparse.csr_matrix((4, 8_001), dtype=np.float32)
    scores = np.empty((x.shape[0], 1), dtype=x.dtype)
    with patch("rapids_singlecell.preprocessing._pca._run_sparse_svd_pca", return_value=(None, scores)) as run:
        assert rsc.pp.pca(x, n_comps=1) is scores
    assert run.call_args.args[2] == "lanczos"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("use_csr", [False, True], ids=["dense", "csr"])
def test_covariance_pca(dtype, use_csr):
    rng = np.random.default_rng(42)
    # Exercise accumulation across tile boundaries and a partial final tile.
    X = (rng.normal(size=(4101, 8)) * np.arange(1, 9) + 2).astype(dtype)
    X[rng.random(X.shape) < (0.25 if use_csr and dtype == np.float64 else 0.6)] = 0
    if use_csr:
        x = sparse.csr_matrix(X)
        # Two entries per stored position exercise noncanonical CSR input.
        x = sparse.csr_matrix((np.repeat(x.data / 2, 2), np.repeat(x.indices, 2), 2 * x.indptr), shape=x.shape)
    else:
        X += 2**20  # Center before forming the dense Gram matrix to avoid cancellation.
        x = cp.asfortranarray(cp.asarray(X))
    adata = AnnData(x)

    def run():
        rsc.pp.pca(adata, n_comps=4, svd_solver="covariance_eigh", dtype=dtype)
        info = adata.uns["pca"]
        assert info["params"] == {"zero_center": True, "mask_var": None}
        return adata.obsm["X_pca"], adata.varm["PCs"].T, info["variance_ratio"], info["variance"]

    result = run()
    scores, axes, ratios, variances = result
    assert all(a.dtype == dtype for a in result)
    if dtype == np.float32:
        _assert_repeatable(result, run())
    data = X.astype(np.float64) - X[0].astype(np.float64)
    centered = data - data.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    if not use_csr:
        assert np.all(axes[np.arange(len(axes)), np.argmax(np.abs(axes), axis=1)] > 0)
    signs = np.sign((axes * vt[:4]).sum(axis=1))
    tol = 2e-5 if dtype == np.float32 else 1e-10
    energy = singular**2
    np.testing.assert_allclose(axes * signs[:, None], vt[:4], atol=tol, rtol=tol)
    np.testing.assert_allclose(scores * signs, centered @ vt[:4].T, atol=10 * tol, rtol=tol)
    np.testing.assert_allclose(ratios, energy[:4] / energy.sum(), rtol=tol)
    np.testing.assert_allclose(variances, energy[:4] / (len(X) if use_csr else len(X) - 1), rtol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sparse_covariance_large_offset(dtype):
    rng = np.random.default_rng(18)
    X = np.zeros((103, 3), dtype=dtype)
    X[:, 0] = (2**20 if dtype == np.float32 else 2**40) + rng.choice([-0.125, 0.0, 0.25], len(X))
    # Stay below 40% occupancy so cancellation triggers the centered retry.
    X[::12, 1] = 2
    X[::13, 2] = -4
    x = _gpu_csr(cp.asarray(X), cp.int64)
    with (
        patch.object(_sparse_pca, "_ordered_gram", wraps=_ordered_gram) as direct,
        patch.object(_sparse_pca, "_centered_covariance", wraps=_sparse_pca._centered_covariance) as tiled,
    ):
        result = _covariance_pca(x, n_comps=3)
    direct.assert_called_once()
    tiled.assert_called_once()
    tol = 2e-5 if dtype == np.float32 else 1e-10
    _check_covariance(result, X - X.mean(axis=0, dtype=np.float64), len(X), n_comps=3, tol=tol, atol=tol)


def test_sparse_covariance_fp32_fallback_leading_component():
    x = np.zeros((32_768, 3), dtype=np.float32)
    x[:, 0] = np.tile([0.980805, 1.019195], len(x) // 2)
    x[[0, 2], 1] = [2.5, -2.5]
    x[4, 2] = 2.0**-40  # Force the floating-point Gram fallback with two close leading variances.
    scores, axes, _, variance = _covariance_pca(sparse.csr_matrix(x))
    centered = x.astype(np.float64)
    centered -= centered.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    assert abs(axes[0] @ vt[0]) > 0.999
    np.testing.assert_allclose(variance, singular[:2] ** 2 / len(x), rtol=5e-4)
    np.testing.assert_allclose(variance, scores.astype(np.float64).var(axis=0), rtol=5e-4)


@pytest.mark.parametrize("svd_solver", ["lanczos", "randomized", "covariance_eigh"])
@pytest.mark.parametrize("zero_center", [True, False])
def test_sparse_solver_correctness(svd_solver, zero_center):
    """Test sparse solvers produce correct results compared to covariance_eigh."""
    rng = np.random.RandomState(42)
    X = sparse.random(200, 50, density=0.2, random_state=rng, format="csr")
    X = X.astype(np.float64)

    # Reference: covariance_eigh (exact method)
    ref = AnnData(X.copy())
    rsc.pp.pca(ref, n_comps=10, svd_solver="covariance_eigh", zero_center=zero_center)

    # Test solver
    test = AnnData(X.copy())
    rsc.pp.pca(test, n_comps=10, svd_solver=svd_solver, zero_center=zero_center, random_state=0)

    # Check shapes
    assert test.obsm["X_pca"].shape == (200, 10)
    assert test.varm["PCs"].shape == (50, 10)

    # Variance should be positive and decreasing
    var = test.uns["pca"]["variance"]
    assert np.all(var > 0)
    assert np.all(var[:-1] >= var[1:])

    # Variance ratios should match closely
    if svd_solver == "randomized":
        # Randomized is approximate
        np.testing.assert_allclose(
            test.uns["pca"]["variance_ratio"][:5],
            ref.uns["pca"]["variance_ratio"][:5],
            rtol=0.05,
        )
    else:
        # Exact methods should match very closely
        np.testing.assert_allclose(
            test.uns["pca"]["variance_ratio"],
            ref.uns["pca"]["variance_ratio"],
            rtol=1e-5,
            atol=1e-8,
        )


@pytest.mark.parametrize("svd_solver", ["lanczos", "randomized"])
@pytest.mark.parametrize("zero_center", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sparse_solver_reproducibility(svd_solver, zero_center, dtype):
    X = sparse.random(200, 50, density=0.2, random_state=42, format="csr", dtype=dtype)
    # Duplicate coordinates must be combined before computing column variances.
    values = np.stack((X.data, X.data * 0.5, X.data * -0.25), axis=1).ravel()
    X = sparse.csr_matrix((values, X.indices.repeat(3), X.indptr * 3), shape=X.shape)

    kwargs = {"n_comps": 10, "svd_solver": svd_solver, "zero_center": zero_center, "dtype": dtype, "random_state": 42}
    # Exercise CuPy's CSR type directly so a materialized transpose would hit the guards.
    adata = AnnData(cusparse.csr_matrix(X))
    with (
        patch("rapids_singlecell.preprocessing._sparse_pca._sparse_svd_pca._compact_csr", lambda x: x),
        patch.object(cusparse.csr_matrix, "tocsc", side_effect=AssertionError),
        patch.object(cusparse.csc_matrix, "tocsr", side_effect=AssertionError),
    ):
        rsc.pp.pca(adata, **kwargs)
    result = tuple(map(cp.asnumpy, rsc.pp.pca(X, return_info=True, **kwargs)))
    info = adata.uns["pca"]
    repeated = cp.asnumpy(adata.obsm["X_pca"]), adata.varm["PCs"].T, info["variance_ratio"], info["variance"]
    _assert_repeatable(result, repeated)
    scores, components, variance_ratio, variance = result
    dense = X.toarray()
    if zero_center:
        dense -= dense.mean(axis=0)
    tol = 64 * np.finfo(dtype).eps
    np.testing.assert_allclose(scores, dense @ components.T, rtol=tol, atol=tol)
    total_variance = np.square(dense).sum() / (X.shape[0] - 1)
    np.testing.assert_allclose(variance_ratio, variance / total_variance, rtol=tol)


@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize("svd_solver", ["lanczos", "randomized"])
def test_masked_coo_pca(device, svd_solver):
    # Summing the duplicate at (2, 3) in float32 loses the 3 between the large values.
    values = np.array([2**30, 7, 2, 3, 4, -(2**30)], dtype=np.float32)
    x = sparse.coo_matrix((values, ([2, 0, 1, 2, 3, 2], [3, 0, 1, 3, 1, 3])), shape=(4, 5))
    mask = np.array([False, True, False, True, False])
    kwargs = {"n_comps": 2, "svd_solver": svd_solver, "rng": 42}
    expected = rsc.pp.pca(x.astype(np.float64).tocsr()[:, mask].astype(np.float32), **kwargs)
    actual = rsc.pp.pca(cusparse.coo_matrix(x) if device else x, mask=mask, **kwargs)
    cp.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("svd_solver", ["lanczos", "randomized"])
def test_sparse_pca_default_single_gene(svd_solver):
    x = sparse.csr_matrix(np.arange(6.0)[:, None])
    scores = rsc.pp.pca(x, svd_solver=svd_solver)
    assert scores.shape == (6, 1)
    cp.testing.assert_allclose(cp.abs(scores[:, 0]), cp.abs(cp.arange(6) - 2.5))


@pytest.mark.parametrize("svd_solver", ["lanczos", "randomized", "covariance_eigh"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sparse_pca_explicit_none_dtype(svd_solver, dtype):
    x = sparse.csr_matrix(A_list, dtype=dtype)
    kwargs = {"n_comps": 2, "svd_solver": svd_solver, "rng": 42}
    assert rsc.pp.pca(x, **kwargs).dtype == np.float32
    assert rsc.pp.pca(x, dtype=None, **kwargs).dtype == np.float64


@pytest.mark.two_gpus
@pytest.mark.parametrize("svd_solver", ["lanczos", "randomized"])
@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
def test_sparse_pca_noncurrent_device(svd_solver, fmt):
    mask = np.array([True, False, True, True, True])
    kwargs = {"n_comps": 2, "svd_solver": svd_solver, "rng": 42, "mask": mask, "return_info": True}
    with cp.cuda.Device(1):
        x = cusparse.csr_matrix(cp.asarray(A_list, dtype=cp.float64)).asformat(fmt)
        expected = rsc.pp.pca(x, **kwargs)
    with cp.cuda.Device(0):
        actual = rsc.pp.pca(x, **kwargs)
        assert cp.cuda.Device().id == 0
    with cp.cuda.Device(1):
        for result, reference in zip(actual, expected, strict=True):
            assert result.device.id == 1
            cp.testing.assert_array_equal(result, reference)


@pytest.mark.two_gpus
def test_dense_pca_noncurrent_device(monkeypatch):
    from rapids_singlecell.preprocessing import _pca

    def fit(X, *args, **kwargs):
        assert cp.cuda.Device().id == X.device.id == 1
        return run(X, *args, **kwargs)

    run = _pca._run_cuml_pca
    monkeypatch.setattr(_pca, "_run_cuml_pca", fit)
    mask = np.array([True, False, True, True, True])
    with cp.cuda.Device(1):
        x = cp.asarray(A_list, dtype=cp.float64)
        expected = rsc.pp.pca(x[:, mask], n_comps=2)
    with cp.cuda.Device(0):
        actual = rsc.pp.pca(x, mask=mask, n_comps=2)
        assert cp.cuda.Device().id == 0
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("svd_solver", ["lanczos", "randomized"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_sparse_solver_complex_projection_and_variance(svd_solver, dtype):
    rng = np.random.default_rng(4510)
    X = sparse.random(54, 24, density=0.5, random_state=rng, format="csr").astype(dtype)
    X.data += 1j * rng.standard_normal(X.nnz)
    mask = np.arange(X.shape[1]) % 3 != 1
    selected = X[:, mask]
    kwargs = {"n_comps": 5, "svd_solver": svd_solver, "zero_center": False, "rng": 42}
    scores, components, ratio, variance = map(cp.asnumpy, rsc.pp.pca(selected, return_info=True, **kwargs))
    assert scores.dtype == dtype
    tol = 64 * np.finfo(dtype).eps
    np.testing.assert_allclose(scores, selected @ components.conj().T, rtol=tol, atol=tol)
    assert np.isrealobj(ratio)
    values = selected.data.astype(np.complex128, copy=False)
    total_variance = np.vdot(values, values).real / (X.shape[0] - 1)
    np.testing.assert_allclose(ratio, variance / total_variance, rtol=tol)

    adata = AnnData(X)
    rsc.pp.pca(adata, mask=mask, dtype=dtype, **kwargs)
    loadings = cp.asnumpy(adata.varm["PCs"])
    masked_scores = cp.asnumpy(adata.obsm["X_pca"])
    assert loadings.dtype == np.result_type(dtype, np.float64)
    np.testing.assert_array_equal(loadings[~mask], 0)
    np.testing.assert_allclose(X @ loadings, masked_scores, rtol=tol, atol=tol)
    np.testing.assert_array_equal(loadings[mask], components.conj().T)
    info = adata.uns["pca"]
    _assert_repeatable((scores, ratio, variance), (masked_scores, info["variance_ratio"], info["variance"]))

    with pytest.raises(TypeError, match="real-valued"):
        rsc.pp.pca(X, n_comps=5, svd_solver=svd_solver, zero_center=True, rng=42)


# =============================================================================
# Dtype and input format tests
# =============================================================================


@pytest.mark.parametrize("svd_solver", ["lanczos", "randomized", "covariance_eigh"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_sparse_solver_dtypes(svd_solver, dtype):
    """Test sparse solvers with different dtypes produce correct results."""
    rng = np.random.RandomState(42)
    X = sparse.random(100, 50, density=0.3, random_state=rng, format="csr")
    X = X.astype(dtype)

    # Reference
    ref = AnnData(X.copy())
    rsc.pp.pca(ref, svd_solver="covariance_eigh", n_comps=10, dtype=dtype)

    # Test
    test = AnnData(X.copy())
    rsc.pp.pca(test, svd_solver=svd_solver, n_comps=10, dtype=dtype, random_state=0)

    # Check dtype preserved
    assert test.obsm["X_pca"].dtype == np.dtype(dtype)

    # Check correctness (looser tolerance for float32)
    rtol = 0.1 if svd_solver == "randomized" else (1e-3 if dtype == "float32" else 1e-5)
    np.testing.assert_allclose(
        test.uns["pca"]["variance_ratio"][:5],
        ref.uns["pca"]["variance_ratio"][:5],
        rtol=rtol,
    )


@pytest.mark.parametrize("svd_solver", ["lanczos", "randomized", "covariance_eigh"])
def test_cupy_sparse_input_correctness(svd_solver):
    """Test sparse solvers with CuPy sparse input produce correct results."""
    rng = np.random.RandomState(42)
    X_scipy = sparse.random(200, 100, density=0.2, random_state=rng, format="csr")
    X_scipy = X_scipy.astype(np.float64)

    # Reference with scipy sparse
    ref = AnnData(X_scipy.copy())
    rsc.pp.pca(ref, svd_solver="covariance_eigh", n_comps=10)

    # Test with cupy sparse
    X_cupy = cusparse.csr_matrix(X_scipy)
    test = AnnData(X_cupy)
    rsc.pp.pca(test, svd_solver=svd_solver, n_comps=10, random_state=0)

    assert test.obsm["X_pca"].shape == (200, 10)

    # Check correctness
    rtol = 0.05 if svd_solver == "randomized" else 1e-5
    np.testing.assert_allclose(
        test.uns["pca"]["variance_ratio"][:5],
        ref.uns["pca"]["variance_ratio"][:5],
        rtol=rtol,
    )


# =============================================================================
# Shape and edge case tests
# =============================================================================


@pytest.mark.parametrize("solver", [None, "covariance_eigh"])
def test_pca_shapes(solver):
    """Test PCA output shapes."""
    adata = AnnData(np.random.randn(30, 20))
    rsc.pp.pca(adata, svd_solver=solver)
    assert adata.obsm["X_pca"].shape == (30, 19)

    adata = AnnData(np.random.randn(20, 30))
    rsc.pp.pca(adata, svd_solver=solver)
    assert adata.obsm["X_pca"].shape == (20, 19)

    with pytest.raises(ValueError):
        rsc.pp.pca(adata, n_comps=100, svd_solver=solver)


@pytest.mark.parametrize("solver", [None, "covariance_eigh", "lanczos", "randomized"])
@pytest.mark.parametrize("zero_center", [True, False])
def test_sparse_pca_component_count_after_mask(solver, zero_center):
    adata = AnnData(sparse.eye(120, 80, format="csr"))
    adata.var["highly_variable"] = np.arange(adata.n_vars) < 20
    with pytest.raises(ValueError, match=r"n_comps.*\(20\), got 50"):
        rsc.pp.pca(adata, n_comps=50, svd_solver=solver, zero_center=zero_center)


def test_sparse_covariance_component_count():
    x = sparse.csr_matrix(np.array(A_list, dtype=np.float64).T)
    # Covariance PCA can return a full feature basis even for a wide matrix.
    assert rsc.pp.pca(x, n_comps=6).shape == (5, 6)
    for k in (0, 7):
        with pytest.raises(ValueError, match=r"n_comps.*\(6\)"):
            rsc.pp.pca(x, n_comps=k)


def test_dask_sparse_covariance_component_count():
    from testing.rapids_singlecell._helper import as_sparse_cupy_dask_array, forbid_dask_compute

    x = as_sparse_cupy_dask_array(sparse.eye(12, 8, format="csr"))
    with forbid_dask_compute(), pytest.raises(ValueError, match=r"n_comps.*\(3\), got 4"):
        rsc.pp.pca(x, n_comps=4, mask=np.arange(8) < 3)


@pytest.mark.parametrize("center", [True, False])
def test_covariance_empty_column_vs_zero_mean(center):
    x = sparse.csr_matrix([[1.0, 0.0], [-1.0, 2.0], [0.0, 1.0]])
    _covariance_pca(x, n_comps=1, zero_center=center)
    with pytest.raises(ValueError, match="zero expression"):
        _covariance_pca(sparse.hstack([x, np.zeros((3, 1))], format="csr"), n_comps=1, zero_center=center)


@_COVARIANCE_CASES
def test_covariance_leading_eigenpairs(use_csr, zero_center):
    rng = np.random.default_rng(895)
    x = rng.standard_normal((64, 1025))
    if use_csr:
        x[rng.random(x.shape) > 0.18] = 0
        x[0] = 1  # Every column must have an entry.
    reference = x - x.mean(axis=0) if zero_center else x
    divisor = len(x) if use_csr and zero_center else len(x) - 1
    with cp.cuda.Stream(non_blocking=True):
        data = cusparse.csr_matrix(cp.asarray(x)) if use_csr else cp.asarray(x)
        first = _covariance_pca(data, n_comps=7, zero_center=zero_center)
        _assert_repeatable(first, _covariance_pca(data, n_comps=7, zero_center=zero_center))
    _check_covariance(first, reference, divisor, n_comps=7)
    scores, axes, _, variance = first
    np.testing.assert_allclose(axes @ axes.T, np.eye(7), atol=1e-12)
    np.testing.assert_allclose(reference.T @ scores / divisor, axes.T * variance, atol=1e-11)


def test_covariance_leading_eigenpairs_overflowing_trace():
    # Both eigenvalues fit, but their sum exceeds float64. Only one is returned.
    x = np.zeros((4, 1024))
    x[:2, :512] = np.array([[0.75], [-0.75]]) * 2.0**508
    x[2:, 512:] = np.array([[0.6], [-0.6]]) * 2.0**508
    _, _, ratio, variance = _covariance_pca(x, n_comps=1)
    np.testing.assert_allclose(np.ldexp(variance, -1024), [0.75], rtol=1e-12)
    np.testing.assert_allclose(ratio, [0.75 / (0.75 + 0.48)], rtol=1e-12)


@pytest.mark.parametrize("use_csr", [False, True], ids=["dense", "csr"])
def test_covariance_rank_one_nonnegative_variance(use_csr):
    v = np.array([1 + 2.0**-11, 1 + 3 * 2.0**-11], dtype=np.float32)
    x = np.stack([v, -v, v * 0])
    _, _, ratio, variance = _covariance_pca(sparse.csr_matrix(x) if use_csr else x)
    assert np.all(variance >= 0)
    assert np.all((0 <= ratio) & (ratio <= 1))


@pytest.mark.parametrize("use_csr", [False, True], ids=["dense", "csr"])
@pytest.mark.parametrize(("dtype", "exponent"), [(np.float32, 64), (np.float64, 512)])
def test_covariance_overflowing_trace(use_csr, dtype, exponent):
    x = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]], dtype=dtype)
    magnitude = 0.75 * 2.0**exponent
    x *= magnitude
    _, _, ratio, variance = _covariance_pca(sparse.csr_matrix(x) if use_csr else x)
    np.testing.assert_allclose(variance / magnitude**2, 1 if use_csr else 4 / 3, rtol=1e-6)
    np.testing.assert_allclose(ratio, [0.5, 0.5], rtol=1e-6)


@pytest.mark.parametrize(("dtype", "exponent"), [(np.float32, 64), (np.float64, 512)])
def test_uncentered_csr_eigenvalue_overflow(dtype, exponent):
    # All entries in X.T @ X fit, but its leading eigenvalue does not.
    magnitude = 0.375 * 2.0**exponent
    x = sparse.csr_matrix(np.full((4, 2), magnitude, dtype=dtype))
    _, _, ratio, variance = _covariance_pca(x, n_comps=1, zero_center=False)
    np.testing.assert_allclose(variance / magnitude**2, [8 / 3], rtol=1e-6)
    np.testing.assert_allclose(ratio, [1.0], rtol=1e-6)
    with pytest.raises(ValueError, match="at least two rows"):
        _covariance_pca(x[:1], n_comps=1, zero_center=False)


@pytest.mark.parametrize(("dtype", "exponent"), [(np.float32, -74), (np.float64, -536)])
def test_uncentered_csr_subnormal_variance(dtype, exponent):
    # Dividing the Gram entries by 127 before eigh would round all of them to zero.
    x = np.zeros((128, 256), dtype=dtype)
    x[0] = 2.0**exponent
    _, _, ratio, variance = _covariance_pca(sparse.csr_matrix(x), n_comps=1, zero_center=False)
    np.testing.assert_array_equal(variance, [dtype(np.ldexp(256.0 / 127, 2 * exponent))])
    np.testing.assert_allclose(ratio, [1.0], rtol=1e-5)


@_COVARIANCE_CASES
@pytest.mark.parametrize(("dtype", "magnitude", "tol"), [(np.float32, 2.0**60, 1e-6), (np.float64, 2.0**507, 1e-12)])
def test_native_covariance_overflow_before_normalization(use_csr, zero_center, dtype, magnitude, tol):
    n = 4096
    x = np.tile(np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]], dtype=dtype), (n // 4, 1))
    x[:, 0] *= magnitude
    data = sparse.csr_matrix(x) if use_csr else x
    previous = _routines_linalg.get_compute_type(x.dtype)
    try:
        _routines_linalg.set_compute_type(x.dtype, _routines_linalg.COMPUTE_TYPE_PEDANTIC)
        scores, components, ratio, variance = _covariance_pca(data, zero_center=zero_center)
    finally:
        _routines_linalg.set_compute_type(x.dtype, previous)
    correction = n / (n if use_csr and zero_center else n - 1)
    np.testing.assert_allclose(variance[0] / magnitude**2, correction, rtol=tol)
    np.testing.assert_allclose(variance[1], correction, rtol=tol)
    np.testing.assert_allclose(ratio[0], 1.0, rtol=tol)
    np.testing.assert_allclose(scores, x @ components.T, rtol=tol)


def test_dense_covariance_input():
    x = np.array(A_list, dtype=np.int32).T
    scores, components, ratio, variance = rsc.pp.pca(x, n_comps=6, svd_solver="covariance_eigh", return_info=True)
    assert scores.shape == (5, 6)
    assert components.shape == (6, 6)
    assert all(a.dtype == np.float32 for a in (scores, components, ratio, variance))

    with pytest.raises(ValueError):
        rsc.pp.pca(x[:1], svd_solver="covariance_eigh")
    with pytest.raises(ValueError):
        rsc.pp.pca(x, n_comps=0, svd_solver="covariance_eigh")
    invalid = x.astype(float)
    invalid[0, 0] = np.nan
    with pytest.raises(ValueError):
        rsc.pp.pca(invalid, svd_solver="covariance_eigh")


def test_pca_chunked():
    """Test chunked PCA matches default PCA."""
    chunked = pbmc3k_processed()
    default = pbmc3k_processed()
    chunked.X = chunked.X.astype(np.float64)
    default.X = default.X.astype(np.float64)

    rsc.pp.pca(chunked, chunked=True, chunk_size=chunked.shape[0])
    rsc.pp.pca(default)

    np.testing.assert_allclose(
        np.abs(chunked.obsm["X_pca"]),
        np.abs(default.obsm["X_pca"]),
        rtol=1e-7,
        atol=1e-6,
    )
    np.testing.assert_allclose(np.abs(chunked.varm["PCs"]), np.abs(default.varm["PCs"]), rtol=1e-7, atol=1e-6)
    np.testing.assert_allclose(
        chunked.uns["pca"]["variance_ratio"],
        default.uns["pca"]["variance_ratio"],
        rtol=1e-6,
    )


@pytest.mark.parametrize("chunk_size", [None, 0, -1])
def test_pca_chunked_requires_positive_size(chunk_size):
    with pytest.raises(ValueError, match="chunk_size must be a positive integer"):
        rsc.pp.pca(np.eye(8), n_comps=2, chunked=True, chunk_size=chunk_size, zero_center=False)


@pytest.mark.parametrize("use_sparse", [False, True])
def test_pca_chunked_always_centers(use_sparse):
    x = np.array(A_list, dtype=np.float64)
    adata = AnnData(sparse.csr_matrix(x) if use_sparse else x)
    expected = rsc.pp.pca(adata.X, n_comps=2, chunked=True, chunk_size=3)
    rsc.pp.pca(adata, n_comps=2, chunked=True, chunk_size=3, zero_center=False)

    assert adata.uns["pca"]["params"]["zero_center"] is True
    np.testing.assert_allclose(np.abs(adata.obsm["X_pca"]), np.abs(expected))
    np.testing.assert_allclose(adata.obsm["X_pca"].mean(axis=0), 0, atol=1e-6)


@pytest.mark.parametrize("use_sparse", [False, True])
@pytest.mark.parametrize("zero_center", [False, True])
def test_pca_chunked_integer_scores(use_sparse, zero_center):
    x = np.array(A_list, dtype=np.int32)
    scores, components, _, _ = rsc.pp.pca(
        sparse.csr_matrix(x) if use_sparse else x,
        n_comps=2,
        chunked=True,
        zero_center=zero_center,
        chunk_size=3,
        return_info=True,
    )
    assert scores.dtype == np.float32
    np.testing.assert_allclose(scores, (x - x.mean(axis=0)) @ components.T, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize("zero_center", [False, True])
def test_pca_chunked_coo(device, zero_center):
    # Float32 summation loses the 7 at (0, 2). Reordering the triple
    # at (2, 0) can lose the 6 even with double precision.
    x = sparse.coo_matrix(A_list, dtype=np.float32)
    values = np.r_[2**30, 2**60, -(2**60), x.data, -(2**30)]
    coords = np.r_[0, 2, 2, x.row, 0], np.r_[2, 0, 0, x.col, 2]
    coo = sparse.coo_matrix((values, coords), shape=x.shape, dtype=x.dtype)
    mask = np.array([True, False, True, True, False])
    kwargs = {"n_comps": 2, "chunked": True, "chunk_size": 3, "zero_center": zero_center}
    expected = rsc.pp.pca(x.tocsr()[:, mask], **kwargs)
    actual = rsc.pp.pca(cusparse.coo_matrix(coo) if device else coo, mask=mask, **kwargs)
    np.testing.assert_allclose(actual, expected)


def test_pca_chunked_sparse():
    """Test chunked PCA works with sparse input (densifies per chunk)."""
    adata = sc.datasets.blobs(n_variables=50, n_centers=3, n_observations=200)
    adata.X = sparse.csr_matrix(adata.X.astype(np.float64))

    # Run chunked PCA on sparse - should work without errors
    rsc.pp.pca(adata, chunked=True, chunk_size=50)

    # Verify outputs are valid
    assert adata.obsm["X_pca"].shape == (200, 49)  # 50 vars, so max 49 comps
    assert adata.varm["PCs"].shape == (50, 49)
    assert len(adata.uns["pca"]["variance_ratio"]) == 49

    # Variance ratios should sum to <= 1 and be positive descending
    var_ratio = adata.uns["pca"]["variance_ratio"]
    assert np.all(var_ratio >= 0)
    assert np.all(var_ratio[:-1] >= var_ratio[1:])
    assert np.sum(var_ratio) <= 1.0 + 1e-6


def test_pca_reproducible():
    """Test PCA is reproducible across runs."""
    pbmc = pbmc3k_processed()
    pbmc.X = pbmc.X.astype(np.float32)

    rsc.tl.pca(pbmc)
    a = pbmc.obsm["X_pca"].copy()

    rsc.tl.pca(pbmc)
    b = pbmc.obsm["X_pca"]

    assert np.array_equal(a, b)

    # Test with cupy array input
    cpbmc = pbmc.copy()
    cpbmc.X = cp.array(cpbmc.X)
    rsc.tl.pca(cpbmc)
    c = cpbmc.obsm["X_pca"]

    np.testing.assert_allclose(a, c, rtol=1e-5, atol=1e-6)


def test_pca_sparse_vs_dense():
    """Test sparse and dense inputs produce same results."""
    pbmc = pbmc3k_processed()

    sparse_ad = pbmc.copy()
    dense_ad = pbmc.copy()

    sparse_ad.X = sparse.csr_matrix(sparse_ad.X.astype(np.float64))
    dense_ad.X = dense_ad.X.astype(np.float64)

    rsc.pp.pca(sparse_ad)
    rsc.pp.pca(dense_ad)

    np.testing.assert_allclose(
        np.abs(sparse_ad.obsm["X_pca"]),
        np.abs(dense_ad.obsm["X_pca"]),
        rtol=1e-7,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        sparse_ad.uns["pca"]["variance_ratio"],
        dense_ad.uns["pca"]["variance_ratio"],
        rtol=1e-6,
    )


# =============================================================================
# Mask tests
# =============================================================================


def test_mask_length_error():
    """Check error for mask length mismatch."""
    adata = AnnData(np.array(A_list).astype("float32"))
    mask_var = np.random.choice([True, False], adata.shape[1] + 1)
    with pytest.raises(ValueError, match=r"shape of the mask do not match"):
        rsc.pp.pca(adata, mask=mask_var)


def test_mask_var_non_boolean_error():
    """Non-boolean mask_var is rejected (Scanpy parity via `_check_mask`)."""
    adata = AnnData(np.array(A_list).astype("float32"))
    with pytest.raises(ValueError, match="boolean"):
        rsc.pp.pca(adata, mask=np.arange(adata.shape[1]))


def test_mask_with_missing_values_error():
    # Coercing to bool would select the genes whose flag is missing.
    adata = AnnData(np.array(A_list).astype("float32"))
    flags = [True, None] + [True] * (adata.n_vars - 2)
    mask = pd.Series(pd.Categorical(flags, categories=[False, True]))
    with pytest.raises(ValueError, match="boolean"):
        rsc.pp.pca(adata, mask=mask)


@pytest.mark.parametrize("float_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("array_type", ["array", cusparse.csr_matrix, cusparse.csc_matrix])
def test_mask_var_argument_equivalence(float_dtype, array_type):
    """Test mask as bool array vs string produces same results."""
    rng = np.random.RandomState(42)
    X = cp.random.random((100, 10), dtype=float_dtype)
    if array_type != "array":
        X = array_type(X)
    adata_base = AnnData(X)
    # Ensure at least 2 columns selected (cuML requires n_cols >= 2)
    mask_var = rng.choice([True, False], adata_base.shape[1])
    while mask_var.sum() < 2:
        mask_var = rng.choice([True, False], adata_base.shape[1])

    adata = adata_base.copy()
    rsc.pp.pca(adata, mask=mask_var, dtype=float_dtype)

    adata_w_mask = adata_base.copy()
    adata_w_mask.var["mask"] = mask_var
    rsc.pp.pca(adata_w_mask, mask="var.mask", dtype=float_dtype)

    assert cp.allclose(
        adata.X.toarray() if cusparse.issparse(adata.X) else adata.X,
        adata_w_mask.X.toarray() if cusparse.issparse(adata_w_mask.X) else adata_w_mask.X,
    )


@pytest.mark.parametrize(
    "matrix", [sparse.csr_matrix, sparse.csc_matrix, cusparse.csr_matrix], ids=["csr", "csc", "cupy"]
)
@pytest.mark.parametrize("kind", ["cupy", "bool", "boolean"])
def test_pca_array_mask(matrix, kind):
    x = sparse.csr_matrix(A_list, dtype=np.float64)
    adata = AnnData(matrix(x))
    mask = np.array([True, False, True, False, True])
    scores, components, _, _ = rsc.pp.pca(x[:, mask], n_comps=2, return_info=True)
    adata.var["selected"] = mask
    selected = cp.asarray(mask) if kind == "cupy" else adata.var["selected"].astype(kind)
    rsc.pp.pca(adata, mask=selected, n_comps=2)

    np.testing.assert_allclose(adata.obsm["X_pca"], scores)
    np.testing.assert_allclose(adata.varm["PCs"][mask], components.T)
    np.testing.assert_array_equal(adata.varm["PCs"][~mask], 0)


def test_mask_correctness():
    """Test masked PCA matches PCA on subset."""
    adata = sc.datasets.blobs(n_variables=10, n_centers=3, n_observations=100)
    # fixed: a random mask selects fewer than the 2 variables cuML needs for 1% of seeds
    mask_var = np.arange(adata.shape[1]) % 2 == 0

    adata_masked = adata[:, mask_var].copy()
    rsc.pp.pca(adata, mask=mask_var)
    rsc.pp.pca(adata_masked)

    # Masked variables should have zero loadings
    masked_var_loadings = adata.varm["PCs"][~mask_var]
    np.testing.assert_equal(masked_var_loadings, np.zeros_like(masked_var_loadings))

    # Results should match subset
    np.testing.assert_equal(adata.obsm["X_pca"], adata_masked.obsm["X_pca"])
    np.testing.assert_allclose(adata.varm["PCs"][mask_var], adata_masked.varm["PCs"], rtol=1e-11)


@pytest.mark.parametrize("svd_solver", ["lanczos", "randomized", "covariance_eigh"])
def test_mask_sparse_solvers(svd_solver):
    """Test sparse solvers with variable mask produce correct results."""
    adata = sc.datasets.blobs(n_variables=30, n_centers=3, n_observations=100)
    adata.X = sparse.csr_matrix(adata.X.astype(np.float64))
    mask_var = np.zeros(adata.shape[1], dtype=bool)
    mask_var[:20] = True

    # Reference: subset without mask
    adata_subset = adata[:, mask_var].copy()
    rsc.pp.pca(adata_subset, svd_solver="covariance_eigh", n_comps=5)

    # Test: full data with mask
    adata_masked = adata.copy()
    rsc.pp.pca(adata_masked, svd_solver=svd_solver, mask=mask_var, n_comps=5)

    # Masked variables should have zero loadings
    masked_loadings = adata_masked.varm["PCs"][~mask_var]
    np.testing.assert_equal(masked_loadings, np.zeros_like(masked_loadings))

    # Variance ratios should match
    rtol = 0.05 if svd_solver == "randomized" else 1e-5
    np.testing.assert_allclose(
        adata_masked.uns["pca"]["variance_ratio"],
        adata_subset.uns["pca"]["variance_ratio"],
        rtol=rtol,
    )


@pytest.mark.parametrize("float_dtype", ["float32", "float64"])
def test_mask_defaults(float_dtype):
    """Test highly_variable is used as default mask."""
    A = cp.array(A_list).astype("float32")
    adata = AnnData(A)

    without_var = adata.copy()
    rsc.pp.pca(without_var, dtype=float_dtype)

    mask = np.array([True, True, False, True, False])
    adata.var["highly_variable"] = mask

    with_var = adata.copy()
    rsc.pp.pca(with_var, dtype=float_dtype)

    assert without_var.uns["pca"]["params"]["mask_var"] is None
    assert with_var.uns["pca"]["params"]["mask_var"] == "highly_variable"
    assert not np.array_equal(without_var.obsm["X_pca"], with_var.obsm["X_pca"])

    with_no_mask = adata.copy()
    rsc.pp.pca(with_no_mask, mask=None, dtype=float_dtype)
    assert np.array_equal(without_var.obsm["X_pca"], with_no_mask.obsm["X_pca"])


def _mask_var_adata() -> AnnData:
    adata = AnnData(np.random.default_rng(0).normal(size=(20, 5)).astype(np.float32))
    adata.var["highly_variable"] = [True, True, False, False, True]
    return adata


def test_mask_var_default_uses_highly_variable():
    """The default picks up `.var['highly_variable']` when it exists."""
    adata = _mask_var_adata()
    rsc.pp.pca(adata, n_comps=2)
    assert adata.uns["pca"]["params"]["mask_var"] == "highly_variable"


def test_mask_var_explicit_none_uses_all_genes():
    adata = _mask_var_adata()
    adata.X = sparse.csr_matrix(adata.X)
    expected = rsc.pp.pca(adata, mask=None, out=True)
    with pytest.warns(FutureWarning, match="mask_var"):
        rsc.pp.pca(adata, mask_var=None)
    assert adata.uns["pca"]["params"]["mask_var"] is None
    np.testing.assert_array_equal(adata.obsm["X_pca"], expected.embedding)
    np.testing.assert_array_equal(adata.varm["PCs"], expected.loadings)


def test_mask_var_ndarray():
    """Passing an ndarray mask_var records no name and masks the loadings."""
    adata = _mask_var_adata()
    mask = np.array([True, False, True, False, True])
    rsc.pp.pca(adata, n_comps=2, mask=mask)
    assert adata.uns["pca"]["params"]["mask_var"] is None
    assert np.array_equal(adata.varm["PCs"][~mask], np.zeros((2, 2)))


# =============================================================================
# Layer tests
# =============================================================================


def test_pca_layer():
    """Test layer input produces same results as X."""
    X_adata = _pbmc3k_normalized()
    X_adata.X = X_adata.X.astype(np.float64)

    layer_adata = X_adata.copy()
    layer_adata.layers["counts"] = X_adata.X.copy()
    del layer_adata.X

    rsc.pp.pca(X_adata)
    rsc.pp.pca(layer_adata, use="layers.counts")

    assert layer_adata.uns["pca"]["params"]["layer"] == "counts"
    assert "layer" not in X_adata.uns["pca"]["params"]

    np.testing.assert_almost_equal(X_adata.uns["pca"]["variance"], layer_adata.uns["pca"]["variance"])
    np.testing.assert_almost_equal(X_adata.uns["pca"]["variance_ratio"], layer_adata.uns["pca"]["variance_ratio"])
    np.testing.assert_almost_equal(X_adata.obsm["X_pca"], layer_adata.obsm["X_pca"])
    np.testing.assert_almost_equal(X_adata.varm["PCs"], layer_adata.varm["PCs"])


def test_pca_deprecated_params():
    adata = _mask_var_adata()
    adata.layers["counts"] = adata.X.copy()
    with pytest.warns(FutureWarning, match="layer"):
        rsc.pp.pca(adata, n_comps=2, layer="counts")
    with pytest.warns(FutureWarning, match="key_added"):
        rsc.pp.pca(adata, n_comps=2, key_added="k")
    assert {"k"} <= set(adata.obsm) & set(adata.varm) & set(adata.uns)
    with pytest.warns(FutureWarning, match="copy"):
        copied = rsc.pp.pca(adata, n_comps=2, copy=True)
    assert "X_pca" in copied.obsm
    with pytest.warns(FutureWarning, match="mask_var"):
        rsc.pp.pca(adata, n_comps=2, mask_var="highly_variable", out=A.obsm["m"])
    assert adata.uns["m"]["params"]["mask_var"] == "highly_variable"
    np.testing.assert_allclose(np.abs(adata.obsm["m"]), np.abs(adata.obsm["X_pca"]), atol=1e-5)
    with pytest.warns(FutureWarning, match="mask_var"), pytest.raises(TypeError, match="either `mask` or `mask_var`"):
        rsc.pp.pca(adata, mask="var.highly_variable", mask_var="highly_variable")


def test_pca_mask_ref():
    adata = _mask_var_adata()
    rsc.pp.pca(adata, n_comps=2, mask=A.var["highly_variable"])
    assert adata.uns["pca"]["params"]["mask_var"] == ['["var", "highly_variable"]']
    with pytest.raises(ValueError, match="incompatible with `.obsm`"):
        rsc.pp.pca(adata, use=A.obsm["X_pca"], mask="var.highly_variable", out=A.obsm["x"])


def test_pca_out():
    adata = _mask_var_adata()
    res = rsc.pp.pca(adata, n_comps=2, out=True)
    assert res.embedding.shape == (20, 2)
    assert res.loadings.shape == (5, 2)
    assert not ({"X_pca"} & set(adata.obsm) or "pca" in adata.uns)

    rsc.pp.pca(adata, n_comps=2, out=A.obsm["p"])
    assert "p" in adata.obsm and "p" in adata.varm and "p" in adata.uns
    np.testing.assert_allclose(np.abs(cp.asnumpy(adata.obsm["p"])), np.abs(cp.asnumpy(res.embedding)), atol=1e-5)

    rsc.pp.pca(adata, n_comps=2, out={"embedding": "obsm.e"})
    assert "e" in adata.obsm and "e" not in adata.varm and "e" in adata.uns

    rsc.pp.pca(adata, n_comps=2, use=A.obsm["p"], out=A.obsm["pp"])
    assert "pp" not in adata.varm
    assert adata.uns["pp"]["components"].shape == (2, 2)
    assert adata.uns["pp"]["params"]["obsm"] == "p"


@pytest.mark.filterwarnings("ignore:Some cells have zero counts:UserWarning")
@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:invalid value encountered in divide:RuntimeWarning")
@pytest.mark.parametrize("svd_solver", [None, "lanczos", "randomized"])
def test_pca_layer_mask(svd_solver):
    """Test error when layer has zero-expression genes."""
    adata = sc.datasets.pbmc3k()[:, 1000].copy()
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    with pytest.raises(
        ValueError,
        match="There are genes with zero expression. Please remove them before running PCA.",
    ):
        rsc.pp.pca(adata, svd_solver=svd_solver)


# =============================================================================
# Accuracy benchmark tests
# =============================================================================


def test_lanczos_accuracy():
    """Test Lanczos matches covariance_eigh at high precision."""
    pbmc = pbmc3k_processed()
    pbmc.X = sparse.csr_matrix(pbmc.X.astype(np.float64))

    ref = pbmc.copy()
    rsc.pp.pca(ref, svd_solver="covariance_eigh", n_comps=10)

    test = pbmc.copy()
    rsc.pp.pca(test, svd_solver="lanczos", random_state=0, n_comps=10)

    ref_pca = ref.obsm["X_pca"]
    test_pca = test.obsm["X_pca"]
    if hasattr(ref_pca, "get"):
        ref_pca = ref_pca.get()
    if hasattr(test_pca, "get"):
        test_pca = test_pca.get()

    # First 7 components (well-separated singular values) should match precisely
    np.testing.assert_allclose(
        np.abs(test_pca[:, :7]),
        np.abs(ref_pca[:, :7]),
        rtol=1e-7,
        atol=1e-7,
    )

    # Variance ratios should match very closely
    np.testing.assert_allclose(
        test.uns["pca"]["variance_ratio"],
        ref.uns["pca"]["variance_ratio"],
        rtol=1e-6,
        atol=1e-9,
    )


def test_randomized_accuracy():
    """Test randomized SVD captures variance accurately."""
    pbmc = pbmc3k_processed()
    pbmc.X = sparse.csr_matrix(pbmc.X.astype(np.float64))

    ref = pbmc.copy()
    rsc.pp.pca(ref, svd_solver="covariance_eigh", n_comps=10)

    test = pbmc.copy()
    rsc.pp.pca(test, svd_solver="randomized", random_state=0, n_comps=10)

    # Randomized should capture at least 95% of the reference variance
    ref_total = np.sum(ref.uns["pca"]["variance_ratio"])
    test_total = np.sum(test.uns["pca"]["variance_ratio"])
    assert test_total > 0.95 * ref_total

    # First few variance ratios should be reasonably close
    np.testing.assert_allclose(
        test.uns["pca"]["variance_ratio"][:3],
        ref.uns["pca"]["variance_ratio"][:3],
        rtol=0.05,
    )


def test_randomized_kwargs():
    """Test n_oversamples and n_iter kwargs improve accuracy."""
    rng = np.random.RandomState(42)
    X = sparse.random(500, 100, density=0.1, random_state=rng, format="csr")
    X = X.astype(np.float64)

    # Reference
    ref = AnnData(X.copy())
    rsc.pp.pca(ref, svd_solver="covariance_eigh", n_comps=20)

    # Default kwargs
    test_default = AnnData(X.copy())
    rsc.pp.pca(test_default, svd_solver="randomized", n_comps=20, random_state=0)

    # More oversamples and iterations
    test_accurate = AnnData(X.copy())
    rsc.pp.pca(
        test_accurate,
        svd_solver="randomized",
        n_comps=20,
        random_state=0,
        n_oversamples=30,
        n_iter=5,
    )

    # More oversamples/iterations should give better accuracy
    error_default = np.sum(np.abs(test_default.uns["pca"]["variance_ratio"] - ref.uns["pca"]["variance_ratio"]))
    error_accurate = np.sum(np.abs(test_accurate.uns["pca"]["variance_ratio"] - ref.uns["pca"]["variance_ratio"]))
    assert error_accurate <= error_default


# =============================================================================
# SVD solver unit tests (following sklearn/scipy patterns)
# =============================================================================


def _check_svd_results(U, s, Vt, A, k, *, atol=1e-10, rtol=1e-7):
    """Helper to check SVD results for correctness.

    Based on scipy.sparse.linalg tests.
    """
    n, m = A.shape

    # Check shapes
    assert U.shape == (n, k)
    assert s.shape == (k,)
    assert Vt.shape == (k, m)

    # Check that U is semi-orthogonal (U.T @ U = I)
    UtU = U.T @ U
    np.testing.assert_allclose(UtU, np.eye(k), atol=atol, rtol=rtol)

    # Check that Vt is semi-orthogonal (Vt @ Vt.T = I)
    VtV = Vt @ Vt.T
    np.testing.assert_allclose(VtV, np.eye(k), atol=atol, rtol=rtol)

    # Check singular values are positive and sorted descending
    assert np.all(s >= 0)
    assert np.all(s[:-1] >= s[1:])


def _check_csr_adjoint(X, *, widths):
    op = _CSRAdjoint(_gpu_csr(X, cp.int64))
    ref = X.astype(np.result_type(X.dtype, np.float64))
    rng = np.random.default_rng(42)
    for width in widths:
        # Include a wider, column-major right-hand side and partial final tiles.
        dtype = ref.dtype if width == 71 else X.dtype
        rhs = rng.standard_normal((X.shape[0], width)).astype(dtype)
        if np.iscomplexobj(rhs):
            rhs += 1j * rng.standard_normal(rhs.shape)
        if width == 1:
            rhs = rhs.ravel()
        operand = cp.array(rhs, order="F" if width == 71 else "C")
        result = op.dot(operand).get()
        tol = max(1e-12, 4 * np.finfo(dtype).eps)
        np.testing.assert_allclose(result, ref.conj().T @ rhs, rtol=tol, atol=tol)
        assert result.tobytes() == op.dot(operand).get().tobytes()

    if np.isrealobj(X.data):
        mean, energy = op.centered_stats()
        expected = np.asarray(ref.mean(axis=0)).ravel()
        np.testing.assert_allclose(mean.get(), expected, rtol=1e-12, atol=1e-14)
        total = np.square(ref.data).sum() - X.shape[0] * (expected @ expected)
        np.testing.assert_allclose(energy.get(), total, rtol=1e-12)
    return op


class TestSVDSolvers:
    """Unit tests for SVD solvers following sklearn/scipy test patterns."""

    @pytest.mark.parametrize("svd_solver", ["lanczos", "randomized"])
    @pytest.mark.parametrize("k", [0, 4])
    def test_invalid_component_count(self, svd_solver, k):
        with pytest.raises(ValueError, match="n_comps.*smaller matrix dimension"):
            rsc.pp.pca(sparse.eye(3, format="csr"), n_comps=k, svd_solver=svd_solver)

    @pytest.mark.parametrize("parameter", ["n_oversamples", "n_iter"])
    def test_negative_randomized_parameter(self, parameter):
        with pytest.raises(ValueError, match=parameter):
            randomized_svd(cp.eye(3), k=2, **{parameter: -1})

    @pytest.mark.parametrize(
        "matrix", [[[3, 4]], [[1, 2, 0, -1], [0, 3, -2, 1]], [[3], [4]]], ids=["one-row", "two-rows", "one-column"]
    )
    @pytest.mark.parametrize("refine_results", [False, True])
    def test_lanczos_full_rank_rectangular(self, matrix, *, refine_results):
        X = np.asarray(matrix, dtype=np.float64)
        k = min(X.shape)
        X_gpu = cusparse.csr_matrix(cp.asarray(X))
        U, s, Vt = map(cp.asnumpy, lanczos_svd(X_gpu, k=k, refine_results=refine_results, rng=42))
        _check_svd_results(U, s, Vt, X, k, atol=1e-12)
        np.testing.assert_allclose(s, np.linalg.svd(X, compute_uv=False), rtol=1e-12)
        np.testing.assert_allclose((U * s) @ Vt, X, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("svd_solver", ["lanczos", "randomized"])
    @pytest.mark.parametrize("shape", [(100, 50), (50, 100), (100, 100)])
    def test_svd_shapes(self, svd_solver, shape):
        """Test SVD with different matrix shapes (tall, wide, square)."""
        from rapids_singlecell.preprocessing._sparse_pca._sparse_svd_pca import (
            PCA_sparse_svd,
        )

        rng = np.random.RandomState(42)
        X = sparse.random(*shape, density=0.2, random_state=rng, format="csr")
        X = cusparse.csr_matrix(X.astype(np.float64))

        k = 10
        pca = PCA_sparse_svd(n_components=k, svd_solver=svd_solver, zero_center=True, rng=0)
        pca.fit(X)

        # Check components shape
        assert pca.components_.shape == (k, shape[1])
        assert pca.explained_variance_.shape == (k,)

    @pytest.mark.parametrize("svd_func", [lanczos_svd, randomized_svd], ids=["lanczos", "randomized"])
    @pytest.mark.parametrize("dtype", [np.float64, np.complex128])
    def test_svd_low_rank_reconstruction(self, svd_func, dtype):
        """Test that SVD can reconstruct a low-rank matrix.

        Following sklearn's test_randomized_svd_low_rank_all_dtypes.
        """
        # Create a low-rank matrix: rank 5 in 100x50 space
        rng = np.random.RandomState(42)
        rank = 5
        U_true = rng.randn(100, rank)
        s_true = np.array([10.0, 5.0, 2.0, 1.0, 0.5])
        Vt_true = rng.randn(rank, 50)
        if dtype == np.complex128:
            U_true = U_true + 1j * rng.randn(*U_true.shape)
            Vt_true = Vt_true + 1j * rng.randn(*Vt_true.shape)
        # Orthogonalize
        U_true, _ = np.linalg.qr(U_true)
        Vt_true, _ = np.linalg.qr(Vt_true.T)
        Vt_true = Vt_true.conj().T

        A = U_true @ np.diag(s_true) @ Vt_true
        A_gpu = cp.asarray(A)

        k = 5
        U, s, Vt = svd_func(A_gpu, k=k, rng=0)

        U = U.get()
        s = s.get()
        Vt = Vt.get()

        # Check singular values match
        np.testing.assert_allclose(s, s_true, rtol=1e-5, atol=1e-6)

        # Check reconstruction
        A_reconstructed = U @ np.diag(s) @ Vt
        np.testing.assert_allclose(A_reconstructed, A, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(A @ Vt.conj().T, U * s, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(A.conj().T @ U, Vt.conj().T * s, rtol=1e-5, atol=1e-6)

    def test_svd_residual_norm(self):
        """Test the fundamental SVD property: Av = σu and A^T u = σv.

        The residual norms ||Av_i - σ_i u_i|| and ||A^T u_i - σ_i v_i||
        should be near zero. This is THE defining property of SVD.

        Note: Only tested for Lanczos (exact method). Randomized SVD is approximate
        and does not satisfy this property - it optimizes reconstruction error,
        not individual singular triplet accuracy.
        """
        rng = np.random.RandomState(42)
        X = sparse.random(100, 50, density=0.2, random_state=rng, format="csr")
        X_gpu = cusparse.csr_matrix(X.astype(np.float64))
        X_dense = X.toarray()

        k = 10
        U, s, Vt = lanczos_svd(X_gpu, k=k, rng=0)

        U = U.get()
        s = s.get()
        Vt = Vt.get()
        V = Vt.T

        atol = 1e-10

        # Check Av_i = σ_i u_i for each singular triplet
        for i in range(k):
            Av = X_dense @ V[:, i]
            sigma_u = s[i] * U[:, i]
            residual = np.linalg.norm(Av - sigma_u)
            assert residual < atol, f"Residual ||Av_{i} - σ_{i}u_{i}|| = {residual:.2e} > {atol:.0e}"

        # Check A^T u_i = σ_i v_i for each singular triplet
        for i in range(k):
            Atu = X_dense.T @ U[:, i]
            sigma_v = s[i] * V[:, i]
            residual = np.linalg.norm(Atu - sigma_v)
            assert residual < atol, f"Residual ||A^T u_{i} - σ_{i}v_{i}|| = {residual:.2e} > {atol:.0e}"

    @pytest.mark.parametrize(
        "svd_func,atol",
        [
            (lanczos_svd, 1e-4),  # Lanczos achieves ~3e-5 orthogonality error
            (randomized_svd, 1e-7),
        ],
        ids=["lanczos", "randomized"],
    )
    def test_svd_orthonormality(self, svd_func, atol):
        """Test that U and V are orthonormal.

        Following scipy's _check_svds.
        """
        rng = np.random.RandomState(42)
        X = sparse.random(200, 100, density=0.1, random_state=rng, format="csr")
        X_gpu = cusparse.csr_matrix(X.astype(np.float64))

        k = 20
        U, s, Vt = svd_func(X_gpu, k=k, rng=0)

        U = U.get()
        s = s.get()
        Vt = Vt.get()

        _check_svd_results(U, s, Vt, X.toarray(), k, atol=atol, rtol=1e-6)

    @pytest.mark.parametrize(
        "svd_func,rtol,atol_excess",
        [
            (lanczos_svd, 1e-6, 1e-6),
            (randomized_svd, 0.05, 0.1),
        ],
        ids=["lanczos", "randomized"],
    )
    def test_svd_vs_numpy(self, svd_func, rtol, atol_excess):
        """Test SVD results match numpy.linalg.svd.

        Following sklearn's test_randomized_svd_low_rank_all_dtypes.
        """
        rng = np.random.RandomState(42)
        A = rng.randn(50, 30).astype(np.float64)
        A_gpu = cp.asarray(A)

        # Reference: numpy SVD
        U_np, s_np, Vt_np = np.linalg.svd(A, full_matrices=False)

        k = 10
        U, s, Vt = svd_func(A_gpu, k=k, rng=0)

        U = U.get()
        s = s.get()
        Vt = Vt.get()

        # Singular values should match
        np.testing.assert_allclose(s, s_np[:k], rtol=rtol)

        # Reconstruction error should be comparable to numpy's optimal rank-k approximation
        # (not comparing reconstructions directly due to sign ambiguity in SVD)
        A_reconstructed = U @ np.diag(s) @ Vt
        A_np_reconstructed = U_np[:, :k] @ np.diag(s_np[:k]) @ Vt_np[:k, :]

        # Both should approximate A with similar accuracy (Frobenius norm)
        error_gpu = np.linalg.norm(A - A_reconstructed)
        error_np = np.linalg.norm(A - A_np_reconstructed)

        # Check reconstruction error is within tolerance of optimal
        relative_excess_error = (error_gpu - error_np) / error_np
        assert relative_excess_error < atol_excess, (
            f"Reconstruction error too high: {error_gpu:.4f} vs optimal {error_np:.4f} "
            f"(excess: {relative_excess_error:.2%})"
        )

    def test_randomized_power_iterations(self):
        """Test that power iterations improve accuracy for noisy matrices.

        Following sklearn's test_randomized_svd_low_rank_with_noise.
        """
        # Create a matrix with noise
        rng = np.random.RandomState(42)
        rank = 5
        U_true = rng.randn(100, rank)
        s_true = np.array([10.0, 5.0, 2.0, 1.0, 0.5])
        Vt_true = rng.randn(rank, 50)
        U_true, _ = np.linalg.qr(U_true)
        Vt_true, _ = np.linalg.qr(Vt_true.T)
        Vt_true = Vt_true.T

        A_clean = U_true @ np.diag(s_true) @ Vt_true
        noise = 0.1 * rng.randn(100, 50)
        A_noisy = A_clean + noise
        A_gpu = cp.asarray(A_noisy)

        k = 5

        # With few iterations, accuracy is worse
        _, s_few, _ = randomized_svd(A_gpu, k=k, n_iter=0, rng=0)
        s_few = s_few.get()

        # With more iterations, accuracy improves
        _, s_many, _ = randomized_svd(A_gpu, k=k, n_iter=5, rng=0)
        s_many = s_many.get()

        # Reference
        _, s_np, _ = np.linalg.svd(A_noisy, full_matrices=False)

        error_few = np.sum(np.abs(s_few - s_np[:k]))
        error_many = np.sum(np.abs(s_many - s_np[:k]))

        # More iterations should give better accuracy
        assert error_many < error_few

    @pytest.mark.parametrize("svd_func", [lanczos_svd, randomized_svd], ids=["lanczos", "randomized"])
    def test_svd_sign_determinism(self, svd_func):
        """Test that SVD results are deterministic (sign-flipped consistently).

        Following sklearn's test_randomized_svd_sign_flip.
        """
        rng = np.random.RandomState(42)
        X = sparse.random(100, 50, density=0.2, random_state=rng, format="csr")
        X_gpu = cusparse.csr_matrix(X.astype(np.float64))

        k = 10

        # Run twice with same random state
        U1, s1, Vt1 = svd_func(X_gpu, k=k, rng=0)
        U2, s2, Vt2 = svd_func(X_gpu, k=k, rng=0)

        for a, b in ((U1, U2), (s1, s2), (Vt1, Vt2)):
            assert a.get().tobytes() == b.get().tobytes()

    def test_mean_centered_operator(self):
        """Test that the mean-centered operator works correctly."""
        rng = np.random.RandomState(42)
        X = sparse.random(100, 50, density=0.2, random_state=rng, format="csr")
        X_gpu = cusparse.csr_matrix(X.astype(np.float64))

        # Compute mean
        mean = cp.asarray(X.toarray().mean(axis=0))

        # Create operator
        op = mean_centered_operator(X_gpu, mean)

        # Test matvec
        v = cp.ones(50, dtype=np.float64)
        result_op = op.dot(v)

        # Expected: X @ v - mean @ v (broadcast)
        X_dense = cp.asarray(X.toarray())
        expected = X_dense @ v - cp.dot(mean, v)

        np.testing.assert_allclose(result_op.get(), expected.get(), rtol=1e-10)

        # Test matmat
        V = cp.asarray(rng.standard_normal((50, 69)))
        result_op = op.dot(V)
        expected = X_dense @ V - cp.outer(cp.ones(100), mean @ V)

        np.testing.assert_allclose(result_op.get(), expected.get(), rtol=1e-10)

    @pytest.mark.parametrize("svd_func", [lanczos_svd, randomized_svd])
    @pytest.mark.parametrize("dtype", [np.float64, np.complex128])
    def test_dot_only_transpose(self, svd_func, dtype):
        x = cp.asarray(np.random.default_rng(42).standard_normal((12, 8)), dtype=dtype)
        if np.issubdtype(dtype, np.complexfloating):
            x += 1j * x[::-1].copy()
        op = SimpleNamespace(shape=x.shape, dtype=x.dtype, dot=x.dot, T=SimpleNamespace(dot=x.T.dot))
        _, values, _ = svd_func(op, k=3, rng=42)
        cp.testing.assert_allclose(values, cp.linalg.svd(x, compute_uv=False)[:3], rtol=1e-10)

    @pytest.mark.parametrize("dtype", [np.float32, np.complex64])
    @pytest.mark.parametrize("width", [1, 3, 33])
    def test_block_product_cancellation(self, width, dtype):
        X = np.ones((2, 64), dtype=dtype)
        X[0, :32], X[0, 32:] = 2.0**127, -(2.0**127)
        if dtype == np.complex64:
            X *= 1j
        rhs = np.ones((64, width), dtype=dtype)
        if width > 1:
            rhs[:, 1] = 2  # Individual products also overflow before cancellation.
        rhs[-1, -1] = 0  # Leave one large, representable result.
        op = mean_centered_operator(cusparse.csr_matrix(cp.asarray(X)))
        result = op.dot(cp.asarray(rhs))
        assert result.dtype == dtype
        np.testing.assert_array_equal(result.get(), X.astype(np.result_type(dtype, np.float64)) @ rhs)

    def test_csr_column_index_memory_fallback(self):
        x = sparse.random(200, 4096, density=0.01, format="csr", random_state=42)
        with patch.object(_csr_column_index._ColumnIndex, "build", side_effect=MemoryError) as build:
            _check_csr_adjoint(x, widths=(1, 3))
        build.assert_called_once()

    def test_centering_screen_is_column_wide(self):
        # One exact match per column is common on quantized inputs. These
        # columns have ordinary spread and need no dense panels.
        x = cp.zeros((100, 256), dtype=cp.float32)
        x[0], x[1] = 1, 99
        # Dense columns can also have many exact matches but substantial spread.
        x[:, :128] = 2
        x[0, :128], x[1, :128] = 1, 3
        adjoint = _CSRAdjoint(cusparse.csr_matrix(x))
        adjoint.centered_stats()
        assert adjoint.precise_center is None

    @pytest.mark.parametrize("solver", ["lanczos", "randomized"])
    @pytest.mark.parametrize("pairs", [1, 4])
    def test_centering_outlier_order(self, solver, pairs):
        # The mean is exactly representable. The smaller component depends
        # on one-ulp differences, even when the reference row is an outlier.
        offsets = [[-100_000, -100_000], [100_000, 100_000]] * pairs + [[8, -8], [-8, 8]]
        x = cp.array(offsets, dtype=cp.float32) + 1e8
        for rows in (x, x[::-1]):
            _, _, _, variance = rsc.pp.pca(
                cusparse.csr_matrix(rows), n_comps=2, svd_solver=solver, rng=42, return_info=True
            )
            cp.testing.assert_allclose(variance[1], 256 / (len(x) - 1), rtol=2e-6)

    @pytest.mark.parametrize("width", [1, 35])
    def test_centered_adjoint_long_column(self, width):
        n = 100_000
        X = cusparse.csr_matrix(cp.ones((n, 1), dtype=cp.float32))
        op = mean_centered_operator(X, cp.ones(1, dtype=cp.float32))
        rhs = cp.full((n, width), 1 / np.sqrt(n), dtype=cp.float32)
        result = op.T @ (rhs[:, 0] if width == 1 else rhs)
        atol = 4 * np.spacing(np.float32(np.sqrt(n)))
        np.testing.assert_allclose(result.get(), 0, atol=atol)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
    @pytest.mark.parametrize("density", [0.001, 0.08, 0.2])
    def test_csr_adjoint(self, dtype, density, monkeypatch):
        # Exercise single-group and grouped column indices, and direct CSR
        # products, with a dense column, an empty column and empty rows.
        monkeypatch.setattr(_csr_column_index, "_GROUP_BITS", 14)
        X = sparse.random(1003, 512, density=density, format="csr", random_state=42, dtype=dtype)
        X = sparse.hstack((X, np.ones((1003, 1), dtype=dtype), sparse.csr_matrix((1003, 1), dtype=dtype)))
        X = sparse.vstack((X, sparse.csr_matrix((71, X.shape[1]), dtype=dtype)), format="csr")
        _check_csr_adjoint(X, widths=(1, 3, 24, 32, 33, 71))

    def test_csr_adjoint_long_row(self, monkeypatch):
        # One dense row exceeds uint16 even though most cells have few peaks.
        monkeypatch.setattr(_csr_column_index, "_INDEX_BYTES", 0)
        peaks = 131_073
        X = sparse.random(97, peaks, density=0.009, random_state=31, format="csr")
        X = sparse.vstack((X, np.ones((1, peaks))), format="csr")
        op = _check_csr_adjoint(X, widths=(1, 7))
        assert op.index is None
        assert op._vector_cache[1] is op.X.indices

    @pytest.mark.parametrize("svd_func", [lanczos_svd, randomized_svd], ids=["lanczos", "randomized"])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_svd_dtype_preservation(self, svd_func, dtype):
        """Test that SVD preserves input dtype."""
        rng = np.random.RandomState(42)
        X = sparse.random(100, 50, density=0.2, random_state=rng, format="csr")
        X_gpu = cusparse.csr_matrix(X.astype(dtype))

        k = 10
        U, s, Vt = svd_func(X_gpu, k=k, rng=0)

        assert U.dtype == dtype
        assert s.dtype == dtype
        assert Vt.dtype == dtype

    def test_svd_sparse_efficiency(self):
        """Test that sparse SVD doesn't densify the matrix."""
        rng = np.random.RandomState(42)
        # Create a large sparse matrix
        X = sparse.random(1000, 500, density=0.01, random_state=rng, format="csr")
        X_gpu = cusparse.csr_matrix(X.astype(np.float64))

        # Memory for dense would be ~4GB, sparse is ~80MB
        # This should complete quickly without OOM
        k = 10
        U, s, Vt = lanczos_svd(X_gpu, k=k, rng=0)

        assert U.shape == (1000, k)
        assert s.shape == (k,)
        assert Vt.shape == (k, 500)

    @pytest.mark.parametrize("svd_func", [lanczos_svd, randomized_svd], ids=["lanczos", "randomized"])
    def test_svd_small_k(self, svd_func):
        """Test SVD with small k values."""
        rng = np.random.RandomState(42)
        X = sparse.random(100, 50, density=0.2, random_state=rng, format="csr")
        X_gpu = cusparse.csr_matrix(X.astype(np.float64))

        for k in [1, 2, 3]:
            U, s, Vt = svd_func(X_gpu, k=k, rng=0)

            assert U.shape == (100, k)
            assert s.shape == (k,)
            assert Vt.shape == (k, 50)

            # Check orthonormality
            U_np = U.get()
            Vt_np = Vt.get()
            np.testing.assert_allclose(U_np.T @ U_np, np.eye(k), atol=1e-6)
            np.testing.assert_allclose(Vt_np @ Vt_np.T, np.eye(k), atol=1e-6)


# =============================================================================
# Multi-vector locking restart path
# =============================================================================


def _rotated_block_matrix(m, n, spectrum):
    """Block-diagonal matrix of 2x2 rotated blocks with an exact prescribed spectrum.

    Block ``b`` is ``U(theta_b) diag(s_2b, s_2b+1) V(phi_b)^T`` with ``U``/``V`` plane
    rotations, so the singular values are exactly ``spectrum`` and the right singular
    vectors are exactly the columns of ``V(phi_b)`` -- an analytic reference, no dense
    solve needed. Kept deliberately simple so the identical construction can be used by
    the C++ test in RAFT (``LanczosHardening*.MultiLockRestart``).
    """
    rows, cols, vals = [], [], []
    for b in range(n // 2):
        s0, s1 = spectrum[2 * b], spectrum[2 * b + 1]
        theta, phi = 0.17 + 0.11 * b, 0.31 + 0.07 * b
        cu, su = np.cos(theta), np.sin(theta)
        cv, sv = np.cos(phi), np.sin(phi)
        for r, c, v in [
            (2 * b, 2 * b, cu * s0 * cv + su * s1 * sv),
            (2 * b, 2 * b + 1, cu * s0 * sv - su * s1 * cv),
            (2 * b + 1, 2 * b, su * s0 * cv - cu * s1 * sv),
            (2 * b + 1, 2 * b + 1, su * s0 * sv + cu * s1 * cv),
        ]:
            rows.append(r)
            cols.append(c)
            vals.append(v)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(m, n))


def _rotated_block_reference_V(n, k):
    """Analytic right singular vectors of :func:`_rotated_block_matrix`, shape (n, k)."""
    V = np.zeros((n, k))
    for b in range(n // 2):
        phi = 0.31 + 0.07 * b
        cv, sv = np.cos(phi), np.sin(phi)
        if 2 * b < k:
            V[2 * b, 2 * b], V[2 * b + 1, 2 * b] = cv, sv
        if 2 * b + 1 < k:
            V[2 * b, 2 * b + 1], V[2 * b + 1, 2 * b + 1] = -sv, cv
    return V


def _largest_principal_angle(V_ref, V):
    """Largest principal angle between two orthonormal column blocks, in radians.

    Used instead of a column-wise comparison because with clustered singular values the
    individual singular vectors are not unique, but their span is.
    """
    k = min(V_ref.shape[1], V.shape[1])
    s = np.linalg.svd(V_ref[:, :k].T @ V[:, :k], compute_uv=False)
    return float(np.arccos(np.clip(s.min(), -1.0, 1.0)))


@pytest.mark.filterwarnings("error:.*max_iter:RuntimeWarning")
@pytest.mark.parametrize("max_iter", [1, 2])
@pytest.mark.parametrize("refine_results", [False, True])
def test_lanczos_unconverged_leading_pair(monkeypatch, max_iter, *, refine_results):
    from rapids_singlecell.preprocessing._sparse_pca import _svd_lanczos

    ncv = 12
    X = np.diag(np.r_[np.arange(1, ncv + 1), 1]) + np.diag(np.r_[np.full(ncv - 1, 1e-4), 3.0], 1)
    # Starting on the first axis projects onto the leading 12 columns. Ritz
    # values 11 and 10 meet tolerance on this sweep while 12 has residual 3.
    starts = iter([cp.eye(1, ncv + 1).ravel()])
    bidiag = _svd_lanczos._lanczos_bidiag

    def fixed_first_start(A, **kwargs):
        kwargs["v_start"] = next(starts, kwargs["v_start"])
        return bidiag(A, **kwargs)

    monkeypatch.setattr(_svd_lanczos, "_lanczos_bidiag", fixed_first_start)
    X_gpu = cusparse.csr_matrix(cp.asarray(X))
    with pytest.warns(RuntimeWarning, match="max_iter=1") if max_iter == 1 else nullcontext():
        result = lanczos_svd(X_gpu, k=2, ncv=ncv, max_iter=max_iter, refine_results=refine_results, tol=1e-4, rng=0)
    U, s, Vt = map(cp.asnumpy, result)
    reference = X[:, :ncv] if max_iter == 1 else X
    _, expected_s, expected_vt = np.linalg.svd(reference, full_matrices=False)
    np.testing.assert_allclose(s, expected_s[:2], rtol=1e-10)
    alignment = Vt[:, : reference.shape[1]] @ expected_vt[:2].T
    np.testing.assert_allclose(np.abs(alignment), np.eye(2), atol=1e-8)
    np.testing.assert_allclose(U * s, X @ Vt.T, atol=1e-8)


@pytest.mark.parametrize(
    "dtype,tol,sv_rtol,angle_tol,resid_tol,orth_tol",
    [
        (np.float64, 1e-10, 1e-12, 1e-6, 1e-9, 1e-8),
        (np.float32, 1e-5, 1e-4, 1e-2, 1e-4, 1e-3),
    ],
    ids=["float64", "float32"],
)
def test_lanczos_multilock_restart(dtype, *, tol, sv_rtol, angle_tol, resid_tol, orth_tol, monkeypatch):
    """Check the next sweep starts in the unlocked Ritz subspace after multi-vector locking."""
    from rapids_singlecell.preprocessing._sparse_pca import _svd_lanczos

    m, n, k = 96, 64, 20
    ncv = k + 10
    assert ncv < min(m, n)

    spectrum = 20.0 * 0.97 ** np.arange(n)
    A_host = _rotated_block_matrix(m, n, spectrum)
    A_gpu = cusparse.csr_matrix(A_host.astype(dtype))

    # `_lanczos_bidiag` is called once per sweep with the *pre-lock* n_locked, so the
    # diffs of that sequence are exactly the per-restart d (num_found).
    n_locked_seq = []
    ritz = None
    original = _svd_lanczos._lanczos_bidiag

    def recording_bidiag(*args, **kwargs):
        nonlocal ritz
        start = kwargs["n_locked"]
        basis = kwargs["V_full"]
        if n_locked_seq and start > n_locked_seq[-1]:
            first_unlocked = start - n_locked_seq[-1]
            wanted = ritz[first_unlocked : k - n_locked_seq[-1]]
            alignment = np.abs(wanted @ kwargs["v_start"].get())
            if start == k - 1:
                # The last slot checks for a missing copy from an independent start.
                assert alignment[0] < 0.9
            elif dtype == np.float64:
                np.testing.assert_allclose(alignment, 1 / np.sqrt(k - start), atol=orth_tol, rtol=0)
            else:
                np.testing.assert_allclose(alignment[0], 1, atol=orth_tol, rtol=0)
        n_locked_seq.append(start)
        a, b = original(*args, **kwargs)
        projected = np.diag(a.get()) + np.diag(b[1:-1].get(), 1)
        _, _, vt = np.linalg.svd(projected)
        ritz = vt @ basis[:, start : start + a.size].get().T
        return a, b

    monkeypatch.setattr(_svd_lanczos, "_lanczos_bidiag", recording_bidiag)

    U, s, Vt = _svd_lanczos.lanczos_svd(A_gpu, k=k, ncv=ncv, tol=tol, max_iter=300, rng=0)

    # --- guard: the test must actually exercise multi-vector locking ------------
    d_per_restart = np.diff(np.asarray(n_locked_seq))
    assert len(n_locked_seq) <= 10, "Tight tolerance should not require one sweep per component."
    assert len(n_locked_seq) >= 3, (
        f"expected at least 2 restarts, saw {len(n_locked_seq)} sweep(s); "
        "this configuration no longer exercises the restart path"
    )
    assert d_per_restart.max() >= 2, (
        f"expected at least one restart with d >= 2, saw d={d_per_restart.tolist()}; "
        "this configuration no longer exercises multi-vector locking"
    )

    U_h = cp.asnumpy(U).astype(np.float64)
    s_h = cp.asnumpy(s).astype(np.float64)
    V_h = cp.asnumpy(Vt).astype(np.float64).T

    # --- singular values against the known spectrum -----------------------------
    np.testing.assert_allclose(s_h, spectrum[:k], rtol=sv_rtol)

    # --- largest principal angle against the analytic reference V block ---------
    angle = _largest_principal_angle(_rotated_block_reference_V(n, k), V_h)
    assert angle < angle_tol, f"largest principal angle {angle:.3e} >= {angle_tol:.0e}"

    # --- right residual ||A^T u_i - s_i v_i|| / s_0 ------------------------------
    # The left residual ||A v_i - s_i u_i|| is identically zero after the refinement
    # step (U = A V; S = colnorms; U /= S) and carries no information, so it is not
    # asserted here.
    A_dense = A_host.toarray()
    resid = np.linalg.norm(A_dense.T @ U_h - V_h * s_h[None, :], axis=0) / spectrum[0]
    assert resid.max() < resid_tol, f"max right residual {resid.max():.3e}"

    # --- orthonormality ----------------------------------------------------------
    np.testing.assert_allclose(U_h.T @ U_h, np.eye(k), atol=orth_tol)
    np.testing.assert_allclose(V_h.T @ V_h, np.eye(k), atol=orth_tol)

from __future__ import annotations

from unittest.mock import patch

import cupy as cp
import numpy as np
import pytest
from cupyx.scipy.sparse import csr_matrix

from rapids_singlecell.preprocessing._sparse_pca import _block_lanczos, _csr_column_index
from rapids_singlecell.preprocessing._sparse_pca._csr_adjoint import _CSRAdjoint
from rapids_singlecell.preprocessing._sparse_pca._csr_canonical import _compact_csr
from rapids_singlecell.preprocessing._sparse_pca._sparse_svd_pca import PCA_sparse_svd


def test_randomized_integer_dtype():
    with pytest.raises(ValueError, match="float32, float64, complex64 or complex128"):
        _block_lanczos.randomized_svd(cp.eye(6, dtype=cp.int32), k=3)


@pytest.mark.parametrize("k", [10, 20])
def test_randomized_sparse_workspace(k):
    # 2% density puts this matrix just above the column-index cutoff.
    # A full set of 32-wide partial sums used to require 127 MiB by itself.
    rows, cols, per_row = 15_000, 10_000, 200
    offsets = cp.arange(rows, dtype=cp.int32)[:, None] * 13
    indices = cp.sort((offsets + 7 * cp.arange(per_row, dtype=cp.int32)) % cols, axis=1)
    ptr = cp.arange(rows + 1, dtype=cp.int32) * per_row
    data = cp.random.default_rng(42).standard_normal(rows * per_row, dtype=cp.float32)
    X = csr_matrix((data, indices.ravel(), ptr), shape=(rows, cols))

    def run():
        model = PCA_sparse_svd(k, svd_solver="randomized", rng=42)
        # A retry on uncompressed indices would hide an oversized allocation.
        with patch.object(model, "_fit_prepared", wraps=model._fit_prepared) as fit:
            scores = model.fit_transform(X)
        fit.assert_called_once()
        assert fit.call_args.args[0].X.indices.dtype == cp.uint16
        return scores, model.components_, model.explained_variance_, model.explained_variance_ratio_

    expected = run()
    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=64 << 20)
    with cp.cuda.using_allocator(pool.malloc):
        actual = run()
    for a, b in zip(actual, expected, strict=True):
        assert a.get().tobytes() == b.get().tobytes()


@pytest.mark.parametrize(("per_row", "key_bytes"), [(600, 8), (700, 8), (700, 4)])
def test_compact_column_index_budget(monkeypatch, per_row, key_bytes):
    # Exercise high unsigned feature IDs with and without empty columns.
    rows, cols = 100, 65535
    offsets = cp.arange(rows * per_row, dtype=cp.int32)
    indices = cp.sort(((offsets + 12345) % cols).reshape(rows, -1), axis=1)
    ptr = cp.arange(rows + 1, dtype=cp.int32) * per_row
    x = csr_matrix(((offsets % 31 - 15).astype(cp.float64), indices.ravel(), ptr), shape=(rows, cols))
    compact = _compact_csr(x)
    assert compact.indices.dtype == cp.uint16
    limit = key_bytes * x.nnz + 4 * (min(cols, x.nnz) + 1)
    monkeypatch.setattr(_csr_column_index, "_INDEX_BYTES", limit)
    op = _CSRAdjoint(compact)
    assert op.index is not None
    assert op.index.keys.itemsize == key_bytes
    assert op.index.keys.nbytes + op.index.starts.nbytes <= limit
    for rhs in (cp.arange(rows, dtype=cp.float64), cp.ones((rows, 3))):
        cp.testing.assert_array_equal(op.dot(rhs), x.T @ rhs)
    mean, energy = op.centered_stats()
    cp.testing.assert_allclose(mean, (x.T @ cp.ones(rows)) / rows)
    cp.testing.assert_allclose(energy, x.data @ x.data - rows * (mean @ mean))


def test_wide_column_index_row_offset_limit(monkeypatch):
    # 17 row bits leave 15 bits for the position within each CSR row.
    # Include the last representable position and the first one that would wrap.
    rows, cols = 65537, 32769
    monkeypatch.setattr(_csr_column_index, "_INDEX_BYTES", 4 * (2 * cols + 1))
    for length in (32768, 32769):
        ptr = cp.full(rows + 1, cols - length, dtype=cp.int64)
        ptr[0], ptr[-1] = 0, cols
        x = csr_matrix((cp.arange(cols, dtype=cp.float32), cp.arange(cols, dtype=cp.int32), ptr), shape=(rows, cols))
        index = _csr_column_index._ColumnIndex.build(x)
        if length == 32769:
            assert index is None
        else:
            assert index is not None and index.keys.dtype == cp.uint32
            rhs = cp.arange(rows, dtype=cp.float32)
            cp.testing.assert_array_equal(_CSRAdjoint(x).dot(rhs), x.T @ rhs)


@pytest.mark.parametrize(("rows", "step", "width"), [(32, 4, 32), (2048, 60, 60), (71, 4, 71)])
def test_single_group_wide_adjoint_workspace(rows, step, width):
    # The 60-vector randomized PCA product sits just above the column-index
    # density cutoff. Also cover a full warp and a partial second panel.
    cols = 32768
    per_row = cols // step
    indices = cp.arange(per_row, dtype=cp.int32) * step + cp.arange(rows, dtype=cp.int32)[:, None] % step
    ptr = cp.arange(rows + 1, dtype=cp.int32) * per_row
    X = csr_matrix((cp.ones(indices.size, dtype=cp.float32), indices.ravel(), ptr), shape=(rows, cols))
    op = _CSRAdjoint(_compact_csr(X))
    assert op.index is None
    rhs = cp.arange(rows * width, dtype=cp.float32).reshape(rows, width) % 17
    # Only the output should be allocated. Even a narrow partial would
    # force repeated scans of the same CSR rows.
    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=cols * width * rhs.itemsize)
    with cp.cuda.using_allocator(pool.malloc):
        result = op.dot(rhs)
    cp.testing.assert_array_equal(result, X.T @ rhs)


@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_randomized_pca_tiled_signs(monkeypatch, dtype):
    rng = np.random.default_rng(42)
    values = rng.normal(size=(93, 19)).astype(dtype)
    if np.iscomplexobj(values):
        values += 1j * rng.normal(size=values.shape)
    X = csr_matrix(cp.asarray(values))
    k = 5
    _, s, Vt = _block_lanczos.randomized_svd(X, k, rng=42)

    # Force six tiles, including a partial last tile.
    monkeypatch.setattr(_block_lanczos, "_LEFT_TILE_BYTES", 16 * k * X.dtype.itemsize)
    model = PCA_sparse_svd(k, svd_solver="randomized", zero_center=False, rng=42)
    scores = model.fit_transform(X)
    tol = 64 * np.finfo(dtype).eps
    cp.testing.assert_allclose(model.components_, Vt, rtol=tol, atol=tol)
    cp.testing.assert_allclose(model.explained_variance_, s**2 / (X.shape[0] - 1), rtol=tol)
    np.testing.assert_allclose(scores.get(), values @ Vt.get().conj().T, rtol=tol, atol=tol)


def test_tiled_sign_ties_follow_logical_row_order(monkeypatch):
    Q = cp.array([[3, 0], [1, 0], [-3, 1], [2, -1], [0, 0]], dtype=cp.float64)[::-1]
    monkeypatch.setattr(_block_lanczos, "_LEFT_TILE_BYTES", 2 * Q.shape[1] * Q.itemsize)
    Vt = cp.eye(2)
    pivots = _block_lanczos._left_pivots(Q, Vt)
    _block_lanczos._svd_flip(pivots, Vt)
    cp.testing.assert_array_equal(Vt, -cp.eye(2))


def test_tall_independent_columns():
    # A small independent column should not trigger a full Householder QR.
    block = cp.zeros((100_000, 4), dtype=cp.float32)
    block[:4] = cp.diag(cp.array([1, 1e-8, 8, 2], dtype=cp.float32))
    with patch.object(cp.linalg, "qr", side_effect=AssertionError):
        q = _block_lanczos._cholesky_qr2(block)
    cp.testing.assert_allclose(q.T @ q, cp.eye(4), atol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.parametrize("deficient", [True, False])
def test_tall_householder_workspace(dtype, deficient, monkeypatch):
    # Check an uneven split and a rank-deficient local panel.
    rng = np.random.default_rng(42)
    a = rng.standard_normal((1025, 10)).astype(dtype)
    if np.iscomplexobj(a):
        a += 1j * rng.standard_normal(a.shape)
    a[:256, 1] = a[:256, 0]
    if deficient:
        a[:, -1] = a[:, 0]
    block = cp.asarray(a)
    monkeypatch.setattr(_block_lanczos, "_QR_TILE_BYTES", 257 * block.shape[1] * block.itemsize)
    qr = _block_lanczos._cholesky_qr2 if deficient else _block_lanczos._householder_qr
    q = qr(block).get()
    tol = 32 * np.finfo(dtype).eps
    np.testing.assert_allclose(q.conj().T @ q, np.eye(a.shape[1]), atol=tol)
    residual = q @ (q.conj().T @ a) - a
    assert np.linalg.norm(residual) <= tol * np.linalg.norm(a)

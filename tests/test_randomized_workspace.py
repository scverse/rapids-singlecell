from __future__ import annotations

import cupy as cp
import numpy as np
import pytest
from cupyx.scipy.sparse import csr_matrix

from rapids_singlecell.preprocessing._sparse_pca import _block_lanczos
from rapids_singlecell.preprocessing._sparse_pca._sparse_svd_pca import PCA_sparse_svd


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
    flip = _block_lanczos._svd_flip

    def check_pivots(pivots, components):
        assert pivots.shape == (6, k)
        flip(pivots, components)

    monkeypatch.setattr(_block_lanczos, "_svd_flip", check_pivots)
    model = PCA_sparse_svd(k, svd_solver="randomized", zero_center=False, rng=42)
    scores = model.fit_transform(X)
    tol = 64 * np.finfo(dtype).eps
    np.testing.assert_allclose(model.components_.get(), Vt.get(), rtol=tol, atol=tol)
    np.testing.assert_allclose(model.explained_variance_.get(), s.get() ** 2 / (X.shape[0] - 1), rtol=tol)
    np.testing.assert_allclose(scores.get(), values @ Vt.get().conj().T, rtol=tol, atol=tol)


def test_tiled_sign_ties_follow_logical_row_order(monkeypatch):
    Q = cp.array([[3, 0], [1, 0], [-3, 1], [2, -1], [0, 0]], dtype=cp.float64)[::-1]
    monkeypatch.setattr(_block_lanczos, "_LEFT_TILE_BYTES", 2 * Q.shape[1] * Q.itemsize)
    Vt = cp.eye(2)
    pivots = _block_lanczos._left_pivots(Q, Vt)
    _block_lanczos._svd_flip(pivots, Vt)
    np.testing.assert_array_equal(Vt.get(), -np.eye(2))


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
    qr = cp.linalg.qr

    def panel_qr(panel, *args, **kwargs):
        assert panel.shape[0] <= 257
        return qr(panel, *args, **kwargs)

    monkeypatch.setattr(cp.linalg, "qr", panel_qr)
    q = _block_lanczos._householder_qr(block)
    assert q is block
    q = q.get()
    tol = 32 * np.finfo(dtype).eps
    np.testing.assert_allclose(q.conj().T @ q, np.eye(a.shape[1]), atol=tol)
    residual = q @ (q.conj().T @ a) - a
    assert np.linalg.norm(residual) <= tol * np.linalg.norm(a)

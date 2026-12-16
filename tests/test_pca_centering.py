from __future__ import annotations

import cupy as cp
import numpy as np
import pytest
from cupyx.scipy import sparse as cusparse
from scipy import sparse

from rapids_singlecell.preprocessing._sparse_pca import _csr_column_index, _operators
from rapids_singlecell.preprocessing._sparse_pca._csr_adjoint import _CSRAdjoint
from rapids_singlecell.preprocessing._sparse_pca._sparse_svd_pca import PCA_sparse_svd


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
@pytest.mark.parametrize("tiled", [False, True])
def test_centered_sparse_solver_variance_large_offset(solver, tiled, monkeypatch):
    if tiled:
        monkeypatch.setattr(_operators, "_PANEL_CAPACITY", 16)
    rng = np.random.default_rng(43)
    X = rng.binomial(1, 0.25, (48, 16)).astype(np.float64)
    X[:, 0] = 1e16 + np.tile([0, 2], 24)  # The exact mean is halfway between representable values.
    X[:, 1] = 1e16
    shifted = X - X[0]
    offset = shifted.mean(axis=0)
    centered = shifted - offset
    model = PCA_sparse_svd(4, svd_solver=solver, n_oversamples=X.shape[1], rng=42)
    scores = model.fit_transform(cusparse.csr_matrix(cp.asarray(X))).get()
    loadings = model.components_.get().T
    variance = model.explained_variance_.get()
    singular = np.linalg.svd(centered, compute_uv=False)[:4]
    np.testing.assert_allclose(variance, singular**2 / (X.shape[0] - 1), rtol=1e-10)
    np.testing.assert_allclose(scores, centered @ loadings, atol=1e-12)
    np.testing.assert_allclose(centered.T @ scores, loadings * variance * (X.shape[0] - 1), atol=1e-10)
    total_variance = np.square(centered).sum() / (X.shape[0] - 1)
    np.testing.assert_allclose(model.explained_variance_ratio_.get(), variance / total_variance, rtol=1e-12)

    holdout = X[:3].copy()
    holdout[0, 0] += 4
    holdout[1, 0] = 0
    holdout[2] = 0
    expected = ((holdout - X[0]) - offset) @ loadings
    stored_zero = sparse.csr_matrix(([0.0], [0], [0, 1]), shape=(1, X.shape[1]))
    sparse_holdout = sparse.vstack((sparse.csr_matrix(holdout[:2]), stored_zero), format="csr")
    for values in (cp.asarray(holdout), cusparse.csr_matrix(sparse_holdout)):
        np.testing.assert_allclose(model.transform(values).get(), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
@pytest.mark.parametrize(
    ("shift", "offsets", "dtype"),
    [
        (0, [0, 2], np.float64),
        (0, [0, 100_000_000, 200_000_016], np.float32),  # Rounding the mean changes the middle score.
        (1e16, [0, 2], np.float64),
        (1e8 + 8, [0, 8], np.float32),
        (1e8, [0, 24, 56], np.float32),
    ],
)
def test_centered_single_feature(solver, shift, offsets, dtype):
    offsets = np.asarray(offsets, dtype=np.float64)
    X = cusparse.csr_matrix(cp.asarray((shift + offsets)[:, None], dtype=dtype))
    model = PCA_sparse_svd(1, svd_solver=solver, rng=42)
    scores = model.fit_transform(X)
    cp.testing.assert_array_equal(model.transform(X), scores)
    np.testing.assert_allclose((scores @ model.components_).get().ravel(), offsets - offsets.mean(), rtol=1e-6)
    np.testing.assert_allclose(model.explained_variance_.get(), [offsets.var(ddof=1)], rtol=1e-6)
    np.testing.assert_allclose(model.explained_variance_ratio_.get(), [1], rtol=1e-6)

    holdout_offset = 2 * offsets[-1]
    holdout = cusparse.csr_matrix(cp.array([[shift + holdout_offset]], dtype=dtype))
    projected = model.transform(holdout) @ model.components_
    np.testing.assert_allclose(projected.get(), [[holdout_offset - offsets.mean()]], rtol=1e-6)


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
@pytest.mark.parametrize(
    "values", [[1e16, -1e16, 2, 0], [1e16, 2, -1e16, 0], [-1e16, 1e16, 2, 0], [1, 1e16, 1, -1e16], [0, 1e17, 2, -1e17]]
)
def test_centered_opposite_signs(solver, values):
    X = cusparse.csr_matrix(cp.asarray(values, dtype=cp.float64)[:, None])
    model = PCA_sparse_svd(1, svd_solver=solver, rng=42)
    scores = model.fit_transform(X)
    np.testing.assert_allclose(model.mean_.get(), [0.5])
    expected = np.asarray(values) - 0.5
    np.testing.assert_allclose((scores @ model.components_).get().ravel(), expected)
    zero = cusparse.csr_matrix((1, 1), dtype=cp.float64)
    np.testing.assert_allclose((model.transform(zero) @ model.components_).get(), [[-0.5]])


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_indexed_centered_cancellation(monkeypatch, grouped, dtype):
    if grouped:
        monkeypatch.setattr(_csr_column_index, "_GROUP_BITS", 13)
    # Separate the large terms across row groups. Even columns sum to zero,
    # while odd columns retain a unit residual between the large values.
    dense = np.zeros((1031, 257), dtype=dtype)
    dense[::16] = 1
    dense[16::32] = -1
    dense[0] = 2.0**60
    dense[1024] = -(2.0**60)
    dense[512, ::2] = 2
    X = cusparse.csr_matrix(sparse.csr_matrix(dense))
    adjoint = _CSRAdjoint(X)
    expected_mean = -(np.arange(X.shape[1]) % 2) / X.shape[0]
    mean, energy = adjoint.centered_stats()
    np.testing.assert_array_equal(mean.get(), expected_mean)
    np.testing.assert_allclose(energy.get(), np.square(dense - expected_mean).sum(), rtol=1e-12)
    np.testing.assert_array_equal(adjoint.centered_stats()[0].get(), mean.get())


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
@pytest.mark.parametrize(
    ("zero_center", "scale"),
    [
        (True, 2e153),
        (False, 2e153),
        (False, 1.2e153 + 1.6e153j),
        (False, np.float32(1e19)),
        (False, np.complex64(1.2e19 + 1.6e19j)),
    ],
)
def test_total_energy_overflow(solver, zero_center, scale):
    # The sum of squares overflows the input precision. Its sample variance is finite.
    n = 100
    X = cusparse.csr_matrix(sparse.eye(n, format="csr", dtype=np.asarray(scale).dtype) * scale)
    model = PCA_sparse_svd(3, svd_solver=solver, zero_center=zero_center, rng=42).fit(X)
    tol = max(1e-12, 64 * np.finfo(X.dtype).eps)
    np.testing.assert_allclose(model.explained_variance_.get(), abs(complex(scale)) ** 2 / (n - 1), rtol=tol)
    rank = n - 1 if zero_center else n
    np.testing.assert_allclose(model.explained_variance_ratio_.get(), 1 / rank, rtol=tol)


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
def test_float64_component_energy_overflow(solver):
    # A single component can have a finite norm whose square overflows.
    x = cp.array([[1e154], [-1e154], [1e154], [-1e154]])
    model = PCA_sparse_svd(1, svd_solver=solver, rng=42).fit(cusparse.csr_matrix(x))
    np.testing.assert_allclose(model.explained_variance_.get(), (1e308 / 3) * 4, rtol=1e-12)
    np.testing.assert_allclose(model.explained_variance_ratio_.get(), 1, rtol=1e-12)

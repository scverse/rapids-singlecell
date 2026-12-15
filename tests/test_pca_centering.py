from __future__ import annotations

import cupy as cp
import numpy as np
import pytest
from cupyx.scipy import sparse as cusparse
from scipy import sparse

from rapids_singlecell.preprocessing._sparse_pca._sparse_svd_pca import PCA_sparse_svd


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
def test_centered_float32_training_scores(solver):
    # One implicit zero keeps the first-row reference far from the mean.
    values = np.array([0, 100000000, 200000016], dtype=np.float32)
    X = cusparse.csr_matrix(cp.asarray(values[:, None]))
    model = PCA_sparse_svd(1, svd_solver=solver, rng=42)
    scores = model.fit_transform(X)
    centered = values.astype(np.float64) - values.mean(dtype=np.float64)
    np.testing.assert_allclose((scores @ model.components_).get().ravel(), centered, rtol=1e-6)
    np.testing.assert_array_equal(model.transform(X).get(), scores.get())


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


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
@pytest.mark.parametrize(("zero_center", "scale"), [(True, 2e153), (False, 2e153), (False, 1.2e153 + 1.6e153j)])
def test_float64_total_energy_overflow(solver, zero_center, scale):
    # The sum of squares overflows float64. Its sample variance is finite.
    n = 100
    X = cusparse.csr_matrix(sparse.eye(n, format="csr") * scale)
    model = PCA_sparse_svd(3, svd_solver=solver, zero_center=zero_center, rng=42)
    model.fit(X)
    rank = n - 1 if zero_center else n
    np.testing.assert_allclose(model.explained_variance_.get(), abs(scale) ** 2 / (n - 1), rtol=1e-12)
    np.testing.assert_allclose(model.explained_variance_ratio_.get(), 1 / rank, rtol=1e-12)


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
def test_float64_component_energy_overflow(solver):
    # A single component can have a finite norm whose square overflows.
    x = cp.array([[1e154], [-1e154], [1e154], [-1e154]])
    model = PCA_sparse_svd(1, svd_solver=solver, rng=42).fit(cusparse.csr_matrix(x))
    np.testing.assert_allclose(model.explained_variance_.get(), (1e308 / 3) * 4, rtol=1e-12)
    np.testing.assert_allclose(model.explained_variance_ratio_.get(), 1, rtol=1e-12)

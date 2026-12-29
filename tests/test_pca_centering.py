from __future__ import annotations

import cupy as cp
import numpy as np
import pytest
from cupyx.scipy import sparse as cusparse
from scipy import sparse

from rapids_singlecell.preprocessing._sparse_pca import _csr_column_index, _operators
from rapids_singlecell.preprocessing._sparse_pca._csr_adjoint import _CSRAdjoint
from rapids_singlecell.preprocessing._sparse_pca._csr_canonical import _compact_csr, _prepare_svd_csr
from rapids_singlecell.preprocessing._sparse_pca._sparse_svd_pca import PCA_sparse_svd


@pytest.mark.parametrize(("dtype", "base", "step"), [(cp.float32, 1e8, 8), (cp.float64, 1e16, 2)])
@pytest.mark.parametrize(
    ("width", "index"), [(4, None), (520, None), (257, "sparse"), (257, "grouped"), (257, "compact")]
)
def test_large_panel_products(monkeypatch, dtype, base, step, *, width, index):
    # The last column's mean falls between representable values. Its
    # residual must survive cancellation of a much larger ordinary term.
    rows = 1024 if index in ("grouped", "compact") else 8
    x = cp.full((rows, width), base, dtype=dtype)
    if index is not None:
        x[:, 2:-16] = 0  # Leave gaps between indexed columns.
    x[:, 0] = cp.asarray([0, 2, 1, 1] * (rows // 4)) * 2.0**60
    x[::2, -1] += step
    x[::4, 1] -= step
    csr = cusparse.csr_matrix(x)
    if width == 520 or index == "grouped":
        # Descending columns reverse the physical rows in the prepared CSR.
        csr.sort_indices()
        csr.indices = width - 1 - csr.indices
        x = cp.ascontiguousarray(x[:, ::-1])
    csr, reverse = _prepare_svd_csr(csr)
    csr = _compact_csr(csr)  # Long rows use byte IDs and multiple feature tiles.
    if index == "grouped":
        monkeypatch.setattr(_csr_column_index, "_GROUP_BITS", 13)
    elif index == "compact":
        monkeypatch.setattr(_csr_column_index, "_INDEX_BYTES", 4 * (csr.nnz + width + 1))
    adjoint = _CSRAdjoint(csr)
    if index == "sparse":
        assert adjoint.index.sparse
    elif index == "grouped":
        assert adjoint.index.groups > 1
    elif index == "compact":
        assert adjoint.index.keys.dtype == cp.uint32
    mean, _ = adjoint.centered_stats()
    offset = mean.astype(dtype)

    def reject_panel(*args, **kwargs):
        pytest.fail("Training products should center the stored entries directly")

    monkeypatch.setattr(_operators, "_PANEL_CAPACITY", rows)
    shifted = x.astype(cp.float64) - x[0]
    centered = shifted - shifted.mean(axis=0)
    v = cp.ones(width, dtype=dtype)
    u = cp.arange(len(x), dtype=dtype)
    with monkeypatch.context() as patches:
        patches.setattr(_operators, "_centered_tile", reject_panel)
        op = _operators.mean_centered_operator(
            csr,
            offset,
            adjoint=adjoint,
            precise_center=adjoint.fit_center,
            training_center=adjoint.precise_center,
            rows_reversed=reverse,
        )
        forward, adjoint_product = op @ v, op.H @ u
        cp.testing.assert_array_equal(adjoint_product, op.H @ u)
        # Exercise both narrow blocks and a partial second warp of RHS columns.
        for product, matrix in ((op.matmat, centered), (op.rmatmat, centered.T)):
            for n_rhs in (2, 33):
                rhs = cp.arange(matrix.shape[1] * n_rhs).reshape(-1, n_rhs) % 7 - 3
                rhs = rhs.astype(dtype, order="F")
                actual = product(rhs)
                cp.testing.assert_array_equal(actual, (matrix @ rhs).astype(dtype))
                assert actual.get().tobytes() == product(rhs).get().tobytes()
    cp.testing.assert_array_equal(forward, (centered @ v).astype(dtype))
    cp.testing.assert_array_equal(adjoint_product, (centered.T @ u).astype(dtype))
    cp.testing.assert_array_equal(forward, op.matmat(v[:, None])[:, 0])
    cp.testing.assert_array_equal(adjoint_product, op.rmatmat(u[:, None])[:, 0])
    cp.testing.assert_array_equal(offset, mean.astype(dtype))


def test_block_preserves_small_difference_between_shifted_columns():
    # The first centered entries differ by 8 / rows. Rounding them to
    # float32 before applying the weights would erase that difference.
    rows = 4096
    x = cp.full((rows, 512), 1e8, dtype=cp.float32)
    x[0] += 2**17
    x[1, 4] += 8
    csr, reverse = _prepare_svd_csr(cusparse.csr_matrix(x))
    adjoint = _CSRAdjoint(csr)
    mean, _ = adjoint.centered_stats()
    op = _operators.mean_centered_operator(
        csr,
        mean.astype(x.dtype),
        adjoint=adjoint,
        precise_center=adjoint.fit_center,
        training_center=adjoint.precise_center,
        rows_reversed=reverse,
    )
    rhs = cp.zeros((x.shape[1], 2), dtype=x.dtype)
    rhs[0], rhs[4] = 1, -1
    expected = cp.full((rows, 2), 8 / rows, dtype=x.dtype)
    expected[1] -= 8
    cp.testing.assert_array_equal(op.matmat(rhs), expected)


@pytest.mark.parametrize("descending", [False, True])
def test_operator_reversed_rows_without_adjoint(descending):
    x = cp.arange(1.0, 13.0).reshape(4, 3)
    csr = cusparse.csr_matrix(x[::-1, ::-1] if descending else x[::-1])
    if descending:
        # Sorting by reversing the flat buffers reverses the rows a second time.
        csr.indices = x.shape[1] - 1 - csr.indices
    mean = x.mean(axis=0)
    op = _operators.mean_centered_operator(csr, mean, rows_reversed=True)
    cp.testing.assert_array_equal(op @ cp.eye(x.shape[1]), x - mean)
    cp.testing.assert_array_equal(op.H @ cp.eye(x.shape[0]), (x - mean).T)


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
def test_fit_skips_constant_columns(solver, monkeypatch):
    x = cp.asarray([[1e16, -1.0, -1e16], [1e16, 1.0, -1e16]] * 3)
    model = PCA_sparse_svd(3, svd_solver=solver, rng=42)

    def reject_panel(*args, **kwargs):
        pytest.fail("Constant columns should not need a dense panel during fit")

    with monkeypatch.context() as patches:
        patches.setattr(_operators, "_centered_tile", reject_panel)
        scores = model.fit_transform(cusparse.csr_matrix(x))
    mean = x.mean(axis=0)
    cp.testing.assert_array_equal(scores, (x - mean) @ model.components_.T)

    # Keep the null components so changes to the training constants are observable.
    holdout = x[:2].copy()
    holdout[0, 0] += 2
    holdout[1, 2] = 0
    expected = (holdout - mean) @ model.components_.T
    for values in (holdout, cusparse.csr_matrix(holdout)):
        cp.testing.assert_allclose(model.transform(values), expected, rtol=1e-12, atol=1e-12)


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


def test_constant_columns_overflowing_cancellation_bound():
    # The first two sums overflow. For the last column only the bound overflows.
    x = cp.asarray([[1e308, -1e308, 4e307]] * 3)
    adjoint = _CSRAdjoint(cusparse.csr_matrix(x))
    mean, energy = adjoint.centered_stats()
    cp.testing.assert_array_equal(mean, x[0])
    assert energy == 0
    assert adjoint.fit_center is None

    # These products would overflow before subtracting the mean.
    op = _operators.mean_centered_operator(adjoint.X, adjoint=adjoint, training_center=adjoint.precise_center)
    for rhs in (cp.full(3, 2.0), cp.full((3, 2), 2.0)):
        cp.testing.assert_array_equal(op @ rhs, cp.zeros_like(rhs))
        cp.testing.assert_array_equal(op.H @ rhs, cp.zeros_like(rhs))


@pytest.mark.parametrize("index", ["direct", "single", "grouped", "compact"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_indexed_centered_cancellation(monkeypatch, index, dtype):
    if index == "grouped":
        monkeypatch.setattr(_csr_column_index, "_GROUP_BITS", 13)
    # Separate the large terms across row groups. Even columns sum to zero,
    # while odd columns retain a unit residual between the large values.
    dense = np.zeros((4097, 257), dtype=dtype)
    dense[::16] = 1
    dense[16::32] = -1
    dense[0] = 2.0**60
    dense[1024] = 0
    dense[1025] = -(2.0**60)  # A separate thread must preserve the low part.
    dense[512, ::2] = 2
    X = cusparse.csr_matrix(sparse.csr_matrix(dense))
    if index == "compact":
        monkeypatch.setattr(_csr_column_index, "_INDEX_BYTES", 4 * (X.nnz + X.shape[1] + 1))
    adjoint = _CSRAdjoint(X, use_index=index != "direct")
    if index != "direct":
        assert adjoint.index is not None
        assert adjoint.index.keys.dtype == (cp.uint32 if index == "compact" else cp.uint64)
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


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
@pytest.mark.parametrize(("zero_center", "phase"), [(True, 1.0), (False, 1.0), (False, 1j)])
def test_subnormal_variance_ratio(solver, zero_center, phase):
    # Orthogonal columns with energy ratio 49:16. Each normalized square
    # rounds to zero, and even the rounded variances have a different ratio.
    x = cp.asarray([[7, 4], [7, -4], [-7, 4], [-7, -4]] * 8) * (phase * 2.0**-538)
    model = PCA_sparse_svd(2, svd_solver=solver, zero_center=zero_center, rng=42).fit(cusparse.csr_matrix(x))
    np.testing.assert_array_equal(model.explained_variance_.get(), np.array([13, 4]) * 2.0**-1074)
    np.testing.assert_allclose(model.explained_variance_ratio_.get(), np.array([49, 16]) / 65, rtol=1e-12)


@pytest.mark.parametrize("zero_center", [False, True])
def test_transform_vector(zero_center):
    x = cp.arange(12.0).reshape(4, 3)
    model = PCA_sparse_svd(1, zero_center=zero_center, rng=42).fit(cusparse.csr_matrix(x))
    sample = cp.array([4.0, -2.0, 0.5])
    centered = sample - x.mean(axis=0) if zero_center else sample
    actual = model.transform(sample)
    assert actual.shape == (1,)
    cp.testing.assert_allclose(actual, model.components_ @ centered, rtol=1e-12)


def test_failed_refit_preserves_model():
    x = cp.eye(5, dtype=cp.float32)
    x[:, 0] = 1  # Include the arrays holding precise centers.
    model = PCA_sparse_svd(None, rng=42).fit(cusparse.csr_matrix(x))
    before = vars(model).copy()
    arrays = [(a, a.copy()) for a in (*before.values(), *model._precise_center) if isinstance(a, cp.ndarray)]
    with pytest.raises(ValueError, match="zero expression"):
        model.fit(cusparse.csr_matrix((4, 3), dtype=cp.float64))
    assert vars(model).keys() == before.keys()
    for name, value in before.items():
        assert getattr(model, name) is value
    for actual, expected in arrays:
        cp.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
def test_transform_center_independent_of_batch(solver):
    x = cp.asarray([[1e8 - 100_000], [1e8 + 100_008]], dtype=cp.float32)
    model = PCA_sparse_svd(1, svd_solver=solver, rng=42).fit(cusparse.csr_matrix(x))
    holdout = cp.asarray([[1e8], [0], [1], [2], [3]], dtype=x.dtype)
    for values in (holdout, cusparse.csr_matrix(holdout)):
        single = model.transform(values[:1])
        cp.testing.assert_array_equal(single, model.transform(values)[:1])
        cp.testing.assert_allclose(single @ model.components_, [[-4.0]], rtol=1e-6)


@pytest.mark.parametrize(("dtype", "value"), [(cp.float32, 2**24), (cp.bool_, True), (cp.int8, 127), (cp.uint8, 255)])
def test_adjoint_preserves_double_precision_mean_term(dtype, value):
    x = cp.asarray([[2.0, 1.0], [2.0, 3.0], [2.0, 5.0]])
    mean = x.mean(axis=0)
    op = _operators.mean_centered_operator(cusparse.csr_matrix(x), mean)
    # The exact sum is not representable in the operand dtype.
    rhs = cp.asarray([value, 1, 0], dtype=dtype)
    for v in (rhs, rhs[:, None]):
        cp.testing.assert_array_equal(op.H @ v, (x - mean).T @ v.astype(cp.float64))


@pytest.mark.parametrize("capacity", [1, 16])
def test_precise_columns_without_global_mean(monkeypatch, capacity):
    monkeypatch.setattr(_operators, "_PANEL_CAPACITY", capacity)
    x = cp.asarray([[3.0, 4.0], [1.0, 5.0]])
    center = cp.asarray([0]), cp.asarray([2.0]), cp.zeros(1)
    op = _operators.mean_centered_operator(cusparse.csr_matrix(x), precise_center=center)
    expected = x - cp.asarray([2.0, 0.0])
    cp.testing.assert_array_equal(op @ cp.eye(2), expected)
    cp.testing.assert_array_equal(op.H @ cp.eye(2), expected.T)


def test_tiled_centered_adjoint_accumulates_in_double(monkeypatch):
    monkeypatch.setattr(_operators, "_PANEL_CAPACITY", 1)
    x = cusparse.csr_matrix(cp.array([[3], [3], [1], [1]], dtype=cp.float32))
    mean = cp.array([2.0], dtype=x.dtype)
    center = cp.array([0]), mean.astype(cp.float64), cp.zeros(1)
    op = _operators.mean_centered_operator(x, mean, precise_center=center)
    rhs = cp.array([1e8, 1, 1e8, 0], dtype=x.dtype)
    cp.testing.assert_array_equal(op.H @ rhs, cp.array([1], dtype=x.dtype))

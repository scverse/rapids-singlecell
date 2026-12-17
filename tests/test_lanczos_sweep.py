from __future__ import annotations

from functools import partial
from unittest.mock import Mock

import cupy as cp
import numpy as np
import pytest
from cupyx.scipy.sparse import csr_matrix
from cupyx.scipy.sparse.linalg import LinearOperator

import rapids_singlecell as rsc
from rapids_singlecell.preprocessing._sparse_pca import _sparse_svd_pca as pca
from rapids_singlecell.preprocessing._sparse_pca import _svd_lanczos as lanczos


@pytest.fixture
def large_lanczos(monkeypatch):
    """Exercise deferred basis growth on small diagonal problems."""
    monkeypatch.setattr(lanczos, "_LARGE_MATRIX_ROWS", 100)
    return lanczos.lanczos_svd


@pytest.mark.parametrize("separated", [5, 22])
def test_large_matrix_restarts(large_lanczos, separated):
    # With only five separated pairs, the first sweep locks a partial basis.
    values = cp.linspace(1, 0.01, 144, dtype=cp.float64)
    values[:separated] = cp.arange(separated + 7, 7, -1)
    U, s, Vh = large_lanczos(cp.diag(values), k=20, tol=1e-10, rng=42)
    cp.testing.assert_allclose(s, values[:20], rtol=1e-10)
    cp.testing.assert_allclose(values[:, None] * U, Vh.T * s, atol=2e-9)


@pytest.mark.parametrize(
    ("dtype", "k", "cutoff", "tail", "repeat"),
    [
        (np.float64, 20, 12, 0.82, 18),
        (np.float32, 20, 16, 0.94, 18),
        (np.float32, 32, 36, 0.94, 30),
        (np.float32, 32, 55, 0.94, 28),
        (np.float32, 32, 80, 0.83, 24),
    ],
)
def test_late_repeated_singular_value(large_lanczos, *, dtype, k, cutoff, tail, repeat):
    # A partial sweep can give small residuals for both the requested
    # values and two guard pairs while still missing the second copy.
    spectrum = np.linspace((cutoff - 3) * tail, 0.01, 330, dtype=dtype)
    leading = np.arange(k + cutoff - 2, cutoff - 4, -1)
    spectrum[: k + 3] = np.insert(leading, repeat, leading[repeat])
    matrix = cp.diag(cp.asarray(spectrum))
    result = large_lanczos(matrix, k=k, rng=42)
    np.testing.assert_allclose(result[1].get(), spectrum[:k], rtol=2e-5)
    repeated = large_lanczos(matrix, k=k, rng=42)
    for first, second in zip(result, repeated, strict=True):
        assert first.get().tobytes() == second.get().tobytes()


def test_repeated_singular_value_near_cutoff(large_lanczos, monkeypatch):
    # A short sweep can find a convincing Ritz value of 6 before it
    # discovers the second copy of 7.
    spectrum = np.linspace(5, 0.01, 200, dtype=np.float32)
    spectrum[:53] = np.insert(np.arange(55, 3, -1), 48, 7)
    starts = iter([cp.asarray(np.random.default_rng(42).standard_normal(200), dtype=cp.float32)])
    bidiag = lanczos._lanczos_bidiag

    def fixed_start(A, **kwargs):
        kwargs["v_start"] = next(starts, kwargs["v_start"])
        return bidiag(A, **kwargs)

    monkeypatch.setattr(lanczos, "_lanczos_bidiag", fixed_start)
    _, values, _ = large_lanczos(cp.diag(cp.asarray(spectrum)), k=50, rng=42)
    np.testing.assert_allclose(values.get(), spectrum[:50], rtol=2e-5)


@pytest.mark.parametrize(("dtype", "delta"), [(np.float32, 0), (np.float64, 0), (np.float64, 1e-10)])
def test_repeated_singular_subspaces(dtype, delta):
    # A single start finds fewer than five copies despite small Ritz residuals.
    rng = np.random.default_rng(0)
    s = np.repeat([9, 7], 5) * (1 - delta * (np.arange(10) % 5))
    u, _ = np.linalg.qr(rng.standard_normal((200, 60)))
    v, _ = np.linalg.qr(rng.standard_normal((60, 60)))
    matrix = csr_matrix(cp.asarray((u * np.r_[s, np.linspace(5, 0.1, 50)]) @ v.T, dtype=dtype))
    _, values, _ = lanczos.lanczos_svd(matrix, 10, rng=0)
    np.testing.assert_allclose(values.get(), s, rtol=2e-5)


@pytest.mark.parametrize("k", [4, 8])
def test_hidden_repeated_singular_subspace(k):
    # The first sweep sees only one 10 and accepts several smaller values.
    rng = np.random.default_rng(0)
    u, _ = np.linalg.qr(rng.standard_normal((100, 100)))
    v, _ = np.linalg.qr(rng.standard_normal((142, 100)))
    spectrum = np.r_[10, 10, 10, np.linspace(9.7273, 1, 97)]
    matrix = csr_matrix(cp.asarray((u * spectrum) @ v.T))
    _, values, vt = lanczos.lanczos_svd(matrix, k=k, rng=0)
    np.testing.assert_allclose(values.get(), spectrum[:k], rtol=2e-6)
    overlap = vt[:3].get() @ v[:, :3]
    np.testing.assert_allclose(overlap @ overlap.T, np.eye(3), atol=1e-7)


@pytest.mark.parametrize("repeat", [1.0, 0.995])
def test_hidden_diagonal_copy(repeat):
    # A missing copy can also be below the leading value.
    spectrum = np.r_[1.0, repeat, 0.995, 0.99, 0.985, np.linspace(0.94, 0.01, 507)]
    matrix = cp.diag(cp.asarray(spectrum))
    result = lanczos.lanczos_svd(matrix, k=4, rng=0)
    np.testing.assert_allclose(result[1].get(), spectrum[:4], rtol=2e-6)
    repeated = lanczos.lanczos_svd(matrix, k=4, rng=0)
    for first, second in zip(result, repeated, strict=True):
        assert first.get().tobytes() == second.get().tobytes()


def test_large_converged_sweep_skips_probe(large_lanczos, monkeypatch):
    spectrum = cp.linspace(0.9, 0.01, 512)
    spectrum[:4] = cp.arange(5, 1, -1)
    bidiag = Mock(wraps=lanczos._lanczos_bidiag)
    monkeypatch.setattr(lanczos, "_lanczos_bidiag", bidiag)
    _, values, _ = large_lanczos(cp.diag(spectrum), k=4, rng=0)
    bidiag.assert_called_once()
    cp.testing.assert_allclose(values, spectrum[:4], rtol=2e-6)


def test_lanczos_unsupported_dtype():
    with pytest.raises(ValueError, match="float32, float64, complex64 or complex128"):
        lanczos.lanczos_svd(cp.ones((20, 10), dtype=cp.int32), k=2)


@pytest.mark.parametrize("transpose", [False, True])
def test_operator_returns_basis_view(transpose):
    # The projection and its adjoint exercise both in-place deflation steps.
    embed = LinearOperator((80, 60), matvec=lambda v: cp.pad(v, (0, 20)), rmatvec=lambda u: u[:60], dtype=cp.float64)
    u, s, vt = lanczos.lanczos_svd(embed.H if transpose else embed, 5, refine_results=False, rng=42)
    cp.testing.assert_allclose(s, cp.ones(5), atol=1e-14)
    cp.testing.assert_allclose(u.T @ u, cp.eye(5), atol=1e-14)
    cp.testing.assert_allclose(vt @ vt.T, cp.eye(5), atol=1e-14)
    cp.testing.assert_allclose(u[:60], vt[:, :60].T, atol=1e-14)


def test_tied_singular_values_across_sweeps():
    # A sweep can find just one more copy of the largest value before a
    # lower pair also meets tolerance. Keep probing the tied subspace.
    d = cp.linspace(0.95, 0.1, 512, dtype=cp.float64)
    d[:14] = 1
    _, values, _ = lanczos.lanczos_svd(cp.diag(d), 14, rng=42)
    cp.testing.assert_allclose(values, d[:14], rtol=2e-5)


def test_lanczos_short_basis_with_null_directions():
    # A short first sweep sees both null directions and only some of the
    # forty copies of 1. Its final recurrence still detects nonzero signal.
    spectrum = cp.asarray(np.r_[np.ones(40), np.zeros(160)])
    _, s, _ = lanczos.lanczos_svd(cp.diag(spectrum), 40, ncv=50, rng=42)
    cp.testing.assert_allclose(s, spectrum[:40], rtol=1e-12)


def test_lanczos_zero_operator():
    u, s, vt = lanczos.lanczos_svd(csr_matrix((80, 30), dtype=cp.float64), 5, rng=42)
    cp.testing.assert_array_equal(s, cp.zeros(5))
    cp.testing.assert_allclose(u.T @ u, cp.eye(5), atol=1e-14)
    cp.testing.assert_allclose(vt @ vt.T, cp.eye(5), atol=1e-14)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_centered_pca_exhausted_range(monkeypatch, dtype):
    # The sixth component is roundoff after centering. Restarting to
    # probe for an eighth component used to amplify noise or produce NaNs.
    rows = np.random.default_rng(42).standard_normal((6, 100)).astype(dtype)
    x = rows[np.arange(200) % 6]
    matrix = csr_matrix(cp.asarray(x))
    bidiag = Mock(wraps=lanczos._lanczos_bidiag)
    monkeypatch.setattr(lanczos, "_lanczos_bidiag", bidiag)
    model = pca.PCA_sparse_svd(8, rng=42)
    scores = model.fit_transform(matrix)
    bidiag.assert_called_once()
    expected = np.linalg.svd(x - x.mean(axis=0, dtype=np.float64), compute_uv=False)
    tol = 64 * np.finfo(dtype).eps
    np.testing.assert_allclose(cp.linalg.norm(scores, axis=0).get(), expected[:8], atol=tol * expected[0])
    cp.testing.assert_array_equal(scores, model.transform(matrix))
    cp.testing.assert_allclose(model.components_ @ model.components_.T, cp.eye(8), atol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_lanczos_numerical_null_vector(dtype):
    # The projected SVD may return a tiny positive seventh value. Normalizing
    # A @ v for that direction destroys orthogonality of the left basis.
    columns = np.random.default_rng(42).standard_normal((60, 6)).astype(dtype)
    matrix = csr_matrix(cp.asarray(columns[:, np.arange(30) % 6]))
    u, s, vt = lanczos.lanczos_svd(matrix, 7, rng=42)
    tol = 64 * np.finfo(dtype).eps
    cp.testing.assert_allclose(u.T @ u, cp.eye(7), atol=tol)
    cp.testing.assert_allclose(vt @ vt.T, cp.eye(7), atol=tol)
    cp.testing.assert_allclose(matrix @ vt.T, u * s, atol=tol * float(s[0]))
    cp.testing.assert_allclose(matrix.T @ u, vt.T * s, atol=tol * float(s[0]))


def test_clustered_spectrum_without_initial_locks(large_lanczos):
    # Mixing all 14 wanted directions on every stalled sweep loses the
    # trailing components even with a 50-vector basis.
    spectrum = cp.linspace(1, 0.8, 1024, dtype=cp.float32)
    matrix = csr_matrix(cp.diag(spectrum))
    _, values, _ = large_lanczos(matrix, k=14, max_iter=30, rng=0)
    cp.testing.assert_allclose(values, spectrum[:14], rtol=2e-5)


def test_lanczos_unconverged_warning(large_lanczos, monkeypatch):
    matrix = cp.diag(cp.linspace(1, 0.01, 144))
    bidiag = Mock(wraps=lanczos._lanczos_bidiag)
    monkeypatch.setattr(lanczos, "_lanczos_bidiag", bidiag)
    with pytest.warns(RuntimeWarning, match="max_iter=1"):
        large_lanczos(matrix, k=5, tol=1e-10, max_iter=1, rng=42)
    assert bidiag.call_args.kwargs["ncv"] == 50


def test_pca_missing_probe_warning(monkeypatch):
    # One sweep can converge four Ritz pairs yet miss a second copy of 1.
    spectrum = np.r_[1, 1, 0.995, 0.99, 0.985, np.linspace(0.94, 0.01, 507)]
    matrix = csr_matrix(cp.diag(cp.asarray(spectrum)))
    monkeypatch.setattr(pca, "lanczos_svd", partial(lanczos.lanczos_svd, max_iter=1))
    with pytest.warns(RuntimeWarning, match="max_iter=1") as caught:
        rsc.pp.pca(matrix, n_comps=4, svd_solver="lanczos", zero_center=False, rng=0)
    assert caught[0].filename == __file__


@pytest.mark.parametrize("refine_results", [False, True])
def test_lanczos_last_sweep_replaces_locked_tail(monkeypatch, refine_results):
    # The initial vector misses the first three directions. Only one slot
    # remains when the last sweep discovers all three in the complement.
    spectrum = cp.asarray(np.r_[6, 5, 4, 3, 2, 1.5, 1.25, np.linspace(0.9, 0.01, 193)])
    bidiag = lanczos._lanczos_bidiag

    def omit_leading_directions(A, **kwargs):
        if not kwargs["n_locked"]:
            kwargs["v_start"][:3] = 0
        return bidiag(A, **kwargs)

    monkeypatch.setattr(lanczos, "_lanczos_bidiag", omit_leading_directions)
    with pytest.warns(RuntimeWarning, match="max_iter=2"):
        u, s, vt = lanczos.lanczos_svd(cp.diag(spectrum), 4, max_iter=2, rng=0, refine_results=refine_results)
    cp.testing.assert_allclose(s, spectrum[:4], rtol=1e-12)
    cp.testing.assert_allclose(spectrum[:, None] * u, vt.T * s, atol=1e-12)


def test_block_sweep_continues(monkeypatch):
    # Nine blocks are insufficient. Preserve the basis and extend to twelve.
    d = cp.linspace(0.9, 0.01, 1024, dtype=cp.float32)
    d[:50] = cp.linspace(2, 1, 50)
    operator = lanczos.mean_centered_operator(csr_matrix(cp.diag(d)))
    product = Mock(wraps=operator.rmatmat)
    monkeypatch.setattr(operator, "rmatmat", product)
    _, values, _ = lanczos.lanczos_svd(operator, 50, rng=42, _block=True)
    assert product.call_count == 12
    cp.testing.assert_allclose(values, d[:50], rtol=2e-5)


@pytest.mark.parametrize("failure", ["rank", "residual", "memory"])
def test_block_sweep_fallback_preserves_seed(failure, monkeypatch):
    # Eight complete blocks exhaust a rank-256 range. A full-rank matrix
    # with a slowly decaying spectrum instead fails the residual check.
    d = cp.linspace(1, 0.01, 1024, dtype=cp.float32)
    k = 50 if failure == "rank" else 32
    block = Mock(wraps=lanczos._block_lanczos)
    if failure == "rank":
        d[:256] = cp.linspace(100, 50, 256)
        d[256:] = 0
    elif failure == "memory":
        block.side_effect = MemoryError
    monkeypatch.setattr(lanczos, "_block_lanczos", block)
    matrix = csr_matrix(cp.eye(d.size, dtype=d.dtype))
    matrix.data[:] = d
    rng, reference = np.random.default_rng(42), np.random.default_rng(42)

    def fit(seed):
        model = pca.PCA_sparse_svd(k, rng=seed, zero_center=False)
        return model.fit_transform(matrix), model.components_, model.explained_variance_

    with monkeypatch.context() as patch:
        patch.setattr(pca.PCA_sparse_svd, "_use_block_products", lambda *_args: True)
        compact = Mock(wraps=pca._compact_csr)
        patch.setattr(pca, "_compact_csr", compact)
        actual = fit(rng)
    block.assert_called_once()
    if failure != "memory":
        compact.assert_called_once()
    expected = fit(reference)
    if failure == "rank":
        cp.testing.assert_allclose(actual[2], d[:k] ** 2 / (d.size - 1), rtol=2e-5)
    for a, b in zip(actual, expected, strict=True):
        assert a.get().tobytes() == b.get().tobytes()
    np.testing.assert_array_equal(rng.random(8), reference.random(8))


@pytest.mark.parametrize("outlier", [False, True])
def test_block_sweep_hidden_copy(outlier):
    # A second block start must recover more copies than the width of one block.
    d = cp.linspace(0.6, 0.01, 1024, dtype=cp.float32)
    copies = 41 if outlier else 33
    d[:copies] = 1
    if outlier:
        d[0] = 50_000
    d[copies : copies + 32] = cp.linspace(0.95, 0.75, 32)
    _, values, _ = lanczos.lanczos_svd(csr_matrix(cp.diag(d)), 50, rng=42, _block=True)
    cp.testing.assert_allclose(values, d[:50], rtol=2e-5)

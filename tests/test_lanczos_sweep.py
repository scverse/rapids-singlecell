from __future__ import annotations

import warnings
from functools import partial
from unittest.mock import Mock

import cupy as cp
import numpy as np
import pytest
from cupyx.scipy.sparse import csr_matrix
from cupyx.scipy.sparse.linalg import LinearOperator
from scipy import sparse

import rapids_singlecell as rsc
from rapids_singlecell.preprocessing._sparse_pca import _sparse_svd_pca as pca
from rapids_singlecell.preprocessing._sparse_pca import _svd_lanczos as lanczos


@pytest.fixture
def large_lanczos(monkeypatch):
    """Exercise deferred basis growth on small diagonal problems."""
    monkeypatch.setattr(lanczos, "_LARGE_MATRIX_ROWS", 100)
    return lanczos.lanczos_svd


@pytest.mark.parametrize("separated", [5, 22])
def test_large_matrix_restarts(large_lanczos, separated, monkeypatch):
    # With only five separated pairs, the first sweep locks a partial basis.
    values = cp.linspace(1, 0.01, 144, dtype=cp.float64)
    values[:separated] = cp.arange(separated + 7, 7, -1)
    bidiag = Mock(wraps=lanczos._lanczos_bidiag)
    monkeypatch.setattr(lanczos, "_lanczos_bidiag", bidiag)
    U, s, Vh = large_lanczos(cp.diag(values), k=20, tol=1e-10, rng=42)
    first = bidiag.call_args_list[0].kwargs
    assert first["U_full"].shape[1] == first["ncv"] == 50
    assert first["V_full"].shape[1] == 51
    if separated == 5:
        restart = bidiag.call_args_list[1].kwargs
        assert restart["n_locked"] == 5
        assert restart["U_full"].shape[1] == 50 + 20 - 1
        assert restart["V_full"].shape[1] == 50 + 20
    else:
        # The independent check fits in the original basis.
        assert bidiag.call_args_list[1].kwargs["U_full"] is first["U_full"]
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


@pytest.mark.parametrize(("threshold", "k", "budget"), [(100, 4, 25), (100_000, 10, 50)])
def test_converged_sweep_uses_short_probe(monkeypatch, threshold, k, budget):
    spectrum = cp.linspace(0.9, 0.01, 512, dtype=cp.float32)
    spectrum[:k] = cp.arange(k + 1, 1, -1)
    bidiag = Mock(wraps=lanczos._lanczos_bidiag)
    monkeypatch.setattr(lanczos, "_LARGE_MATRIX_ROWS", threshold)
    monkeypatch.setattr(lanczos, "_lanczos_bidiag", bidiag)
    _, values, _ = lanczos.lanczos_svd(cp.diag(spectrum), k=k, rng=0)
    assert bidiag.call_count == 2
    assert bidiag.call_args.kwargs["n_locked"] == k - 1
    assert sum(call.kwargs["ncv"] for call in bidiag.call_args_list) <= budget
    cp.testing.assert_allclose(values, spectrum[:k], rtol=2e-6)


@pytest.mark.parametrize(("shape", "k", "seed"), [((96, 64), 20, 4), ((120, 100), 10, 0)])
def test_strict_restart_recovers_leading_values(shape, k, seed):
    # With a short basis, restarting from the sum of all unlocked Ritz
    # vectors can silently skip a leading pair or stall for 100 sweeps.
    x = np.random.default_rng(seed).standard_normal(shape)
    expected = np.linalg.svd(x, compute_uv=False)[:k]
    _, s, _ = lanczos.lanczos_svd(csr_matrix(cp.asarray(x)), k, ncv=k + 10, tol=1e-10, rng=seed)
    np.testing.assert_allclose(s.get(), expected, rtol=1e-10)


def test_constant_column_does_not_hide_trailing_components():
    # The large constant is centered directly. Including it in the noise
    # estimate would stop the first sweep before the smaller pairs converge.
    d = np.linspace(1.0, 0.1, 100)
    d[0] = 1e10
    x = np.vstack((np.diag(d), -np.diag(d)))
    matrix = csr_matrix(cp.asarray(np.column_stack((x, np.full(len(x), 1e15)))))
    _, _, _, variance = rsc.pp.pca(matrix, n_comps=4, svd_solver="lanczos", return_info=True, rng=0)
    np.testing.assert_allclose(variance.get(), 2 * d[:4] ** 2 / (len(x) - 1), rtol=1e-4)


@pytest.mark.parametrize(("leading", "offset"), [(1e6, 0), (6e6, 0), (8e6, 0), (3e6, 6e5)])
def test_float32_dominant_direction_does_not_hide_trailing_components(leading, offset):
    # The smaller directions are close to the roundoff floor. At the
    # larger scale the recurrence residual can round to zero as well.
    d = cp.linspace(1, 0.01, 256, dtype=cp.float32)
    d[0] = leading
    # A shift along the dominant direction must not hide smaller pairs
    # once that direction has been removed.
    x = cp.vstack((cp.diag(d), -cp.diag(d)))
    x[:, 0] += offset
    _, components, _, variance = rsc.pp.pca(csr_matrix(x), n_comps=5, svd_solver="lanczos", return_info=True, rng=0)
    # Near the roundoff floor the error depends on the rounding path.
    cp.testing.assert_allclose(variance, 2 * d[:5] ** 2 / (x.shape[0] - 1), rtol=5e-3)
    cp.testing.assert_allclose(cp.abs(components[:, :5].diagonal()), 1, atol=1e-3)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_comps", [6, 30])
def test_centered_rank_deficient_request_stops_early(dtype, n_comps, monkeypatch):
    # Past the centered rank only centering roundoff remains. Restarting
    # there used to fail on a non-finite norm or spend dozens of sweeps.
    gen = np.random.default_rng(0)
    low = gen.integers(-3, 4, (3000, 5)) @ gen.integers(-3, 4, (5, 300))
    x = (low + 500.0).astype(dtype)
    centered = x.astype(np.float64) - x.mean(axis=0, dtype=np.float64)
    expected = np.linalg.svd(centered, compute_uv=False)[:5] ** 2 / (len(x) - 1)
    projected = Mock(wraps=lanczos._projected_svd)
    monkeypatch.setattr(lanczos, "_projected_svd", projected)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, _, _, variance = rsc.pp.pca(
            csr_matrix(cp.asarray(x)), n_comps=n_comps, svd_solver="lanczos", return_info=True, rng=0
        )
    np.testing.assert_allclose(variance[:5].get(), expected, rtol=1e-4)
    assert projected.call_count <= 3


@pytest.mark.parametrize("leading", [269_000, 1_000_000])
def test_short_sweep_recovers_direction_after_breakdown(leading):
    # A random restart has only a small projection on the one remaining
    # signal direction. Its norm can be below half an ulp of PC1.
    d = np.full(8192, 1e-5, dtype=np.float32)
    d[2640], d[3886] = leading, 1
    x = sparse.diags(d, format="csr")
    scores, components, _, variance = rsc.pp.pca(x, n_comps=2, zero_center=False, rng=0, return_info=True)
    assert abs(components[1, 3886]) > 0.999
    cp.testing.assert_allclose(cp.linalg.norm(scores[:, 1]), 1, rtol=2e-6)
    cp.testing.assert_allclose(variance[1], 1 / (x.shape[0] - 1), rtol=4e-6)


def test_dominant_singular_value_preserves_trailing_variance():
    spectrum = np.r_[1000.0, 300.0, 100.0, np.linspace(1, 0.5, 497)]
    x = csr_matrix(cp.diag(cp.asarray(spectrum)))
    _, _, _, variance = rsc.pp.pca(x, n_comps=20, zero_center=False, svd_solver="lanczos", return_info=True, rng=42)
    np.testing.assert_allclose(variance.get(), spectrum[:20] ** 2 / (len(spectrum) - 1), rtol=1e-4)


@pytest.mark.parametrize(("second", "bulk"), [(0.98, 0.94), (0.999, 0.999 * 0.993)])
def test_single_component_keeps_leading_direction(second, bulk):
    # With little overlap in the starting direction, accepting the short
    # sweep misses PC1 in the first case, and skipping it misses PC1 in the second.
    spectrum = cp.linspace(bulk, 0.01, 2000, dtype=cp.float32)
    spectrum[:2] = cp.asarray([1.0, second])
    indices = cp.arange(spectrum.size, dtype=cp.int32)
    matrix = csr_matrix((spectrum, indices, cp.arange(spectrum.size + 1, dtype=cp.int32)), shape=(2000, 2000))
    _, s, vt = lanczos.lanczos_svd(matrix, 1, rng=937)
    cp.testing.assert_allclose(s, spectrum[:1], rtol=2e-6)
    assert abs(vt[0, 0]) > 0.999


@pytest.mark.parametrize(
    ("k", "bulk", "wanted", "runner_up", "gap"),
    [(1, 0.916, 2095, 7412, 0.005), (50, 0.92, 5486, 683, 0.02)],
)
def test_centered_pca_keeps_cutoff_direction(k, bulk, wanted, runner_up, gap):
    # The default seed has little overlap with the wanted direction on
    # the first start for k=1 and on the independent probe for k=50.
    d = np.linspace(bulk, 0.01, 8192, dtype=np.float32)
    d[wanted], d[runner_up] = 1, 1 - gap
    if k > 1:
        d[0] = 1e4
        d[1 : k - 1] = np.linspace(4, 2, k - 2)
    diagonal = sparse.diags(d, format="csr")
    # Pairing opposite rows preserves the diagonal spectrum after centering.
    x = sparse.vstack([diagonal, -diagonal], format="csr")
    scores, components, _, variance = rsc.pp.pca(x, n_comps=k, return_info=True)
    assert abs(components[-1, wanted]) > 0.999
    cp.testing.assert_allclose(cp.linalg.norm(scores[:, -1]), np.sqrt(2), rtol=2e-6)
    cp.testing.assert_allclose(variance[-1], 2 / (x.shape[0] - 1), rtol=4e-6)


@pytest.mark.parametrize("zero_center", [False, True])
@pytest.mark.parametrize(("k", "bulk", "second"), [(1, 0.987, 0.998), (2, 0.992, 0.999), (4, 0.992, 0.999)])
def test_unconverged_cutoff_survives_independent_start(k, bulk, second, zero_center):
    # With rng=0 the short sweep sees feature 942 but underestimates its
    # value. The next independent start converges to feature 23 instead.
    d = np.linspace(bulk, 0.01, 8192, dtype=np.float32)
    d[: k - 1] = np.linspace(4, 2, k - 1)
    d[942], d[23] = 1, second
    x = sparse.diags(d, format="csr")
    if zero_center:
        x = sparse.vstack([x, -x], format="csr")
    scores, components, _, variance = rsc.pp.pca(x, n_comps=k, zero_center=zero_center, rng=0, return_info=True)
    assert abs(components[-1, 942]) > 0.999
    energy = 2 if zero_center else 1
    cp.testing.assert_allclose(cp.linalg.norm(scores[:, -1]), np.sqrt(energy), rtol=2e-6)
    cp.testing.assert_allclose(variance[-1], energy / (x.shape[0] - 1), rtol=4e-6)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_lanczos_rejects_nonfinite_products(value, monkeypatch):
    x = cp.eye(80, dtype=cp.float32)
    x[3, 5] = value
    sweep = Mock(wraps=lanczos._lanczos_bidiag)
    monkeypatch.setattr(lanczos, "_lanczos_bidiag", sweep)
    with pytest.raises(ValueError, match="non-finite"):
        rsc.pp.pca(csr_matrix(x), n_comps=3, svd_solver="lanczos", rng=0)
    assert sweep.call_count == 1


def test_repeated_probes_missing_last_direction():
    # Rotate four features so the next three independent starts are
    # orthogonal to PC5. They converge to PC6 despite an earlier, better pair.
    n = 128
    rng = cp.random.default_rng(lanczos._seed_from_rng(0))
    starts = cp.stack([rng.standard_normal(n) for _ in range(4)])
    rotation, _ = np.linalg.qr(starts[1:, 4:8].get().T, mode="complete")
    spectrum = np.r_[4, 3.8, 3.6, 3.4, 1, 0.98, np.linspace(0.95, 0.01, n - 6)]
    x = np.diag(spectrum)
    x[4:8, 4:8] = spectrum[4:8, None] * rotation[:, [3, 0, 1, 2]].T
    _, s, vt = lanczos.lanczos_svd(csr_matrix(cp.asarray(x)), k=5, rng=0)
    np.testing.assert_allclose(s.get(), spectrum[:5], rtol=2e-6)
    assert abs(vt[-1, 4:8].get() @ rotation[:, -1]) > 0.999


@pytest.mark.parametrize("refine_results", [False, True])
@pytest.mark.parametrize("max_iter", [2, 100])
def test_probe_cannot_replace_kth_value_with_smaller_pair(large_lanczos, monkeypatch, *, refine_results, max_iter):
    k = 30
    spectrum = np.r_[np.linspace(4, 2, k - 1), 1, 0.999, np.linspace(0.8, 0.01, 512 - k - 1)]
    # A tolerance based on PC1 would swallow the entire gap at PC30.
    spectrum[0] = 300
    matrix = cp.diag(cp.asarray(spectrum, dtype=cp.float32))
    bidiag = lanczos._lanczos_bidiag
    starts = []

    def omit_last_wanted(A, **kwargs):
        starts.append(kwargs["n_locked"])
        if len(starts) == 2:
            # The first probe sees a converged k+1 but misses k.
            kwargs["v_start"][k - 1] = 0
        return bidiag(A, **kwargs)

    monkeypatch.setattr(lanczos, "_lanczos_bidiag", omit_last_wanted)
    u, s, vt = large_lanczos(matrix, k=k, rng=2, max_iter=max_iter, refine_results=refine_results)
    # Reuse the converged pair even when another sweep is available.
    assert starts == [0, k - 1]
    np.testing.assert_allclose(s.get(), spectrum[:k], rtol=2e-5)
    assert abs(u[k - 1, -1]) > 0.999
    assert abs(vt[-1, k - 1]) > 0.999


@pytest.mark.parametrize("miss", [1, 2])
def test_short_single_component_checks_independent_direction(monkeypatch, miss):
    d = cp.linspace(0.8, 0.01, 200, dtype=cp.float32)
    d[:2] = cp.asarray([1.0, 0.98])
    matrix = csr_matrix(cp.diag(d))
    bidiag = lanczos._lanczos_bidiag
    widths = []

    def omit_leading_direction(A, **kwargs):
        widths.append(kwargs["U_full"].shape[1])
        if len(widths) == miss:
            kwargs["v_start"][0] = 0
        return bidiag(A, **kwargs)

    monkeypatch.setattr(lanczos, "_lanczos_bidiag", omit_leading_direction)
    _, s, vt = lanczos.lanczos_svd(matrix, 1, rng=0)
    assert widths == [20, 20]
    cp.testing.assert_allclose(s, d[:1], rtol=2e-6)
    assert abs(vt[0, 0]) > 0.999


@pytest.mark.parametrize("clustered", [False, True])
def test_tall_single_component_basis(large_lanczos, monkeypatch, clustered):
    spectrum = cp.linspace(1, 0.8, 512)
    if not clustered:
        spectrum[0] = 5
    widths = []
    bidiag = lanczos._lanczos_bidiag

    def record_basis(A, **kwargs):
        widths.append(kwargs["U_full"].shape[1])
        return bidiag(A, **kwargs)

    monkeypatch.setattr(lanczos, "_lanczos_bidiag", record_basis)
    _, s, _ = large_lanczos(cp.diag(spectrum), k=1, rng=0)
    cp.testing.assert_allclose(s, spectrum[:1], rtol=2e-6)
    assert widths[0] == 11
    if clustered:
        assert widths[1] == 50
    else:
        assert len(widths) == 1


@pytest.mark.parametrize(
    ("k", "leading"), [(2, [10, 10, 5, 4, 3, 2]), (4, [1, 1, 0.995, 0.99, 0.985]), (4, [1, 0.995, 0.995, 0.99, 0.985])]
)
def test_tall_short_request_finds_both_copies(large_lanczos, k, leading):
    # The separated pair needs more than a minimal basis. With close
    # values even a 50-vector sweep can miss the second copy.
    spectrum = cp.asarray(np.r_[leading, np.linspace(0.93 * leading[-1], 0.01, 512 - len(leading))])
    _, s, _ = large_lanczos(cp.diag(spectrum), k=k, rng=0)
    cp.testing.assert_allclose(s, spectrum[:k], rtol=2e-6)


@pytest.mark.parametrize(("dtype", "gap"), [(np.float32, 0.945), (np.float64, 0.88)])
def test_hidden_copy_with_tiny_residuals(large_lanczos, dtype, gap):
    # Both leading Ritz values can converge to roundoff before the
    # second copy appears in a single-start Krylov subspace.
    spectrum = np.r_[1, 1, 0.995, 0.99, 0.985, np.linspace(0.985 * gap, 0.01, 507)]
    _, s, _ = large_lanczos(cp.diag(cp.asarray(spectrum, dtype=dtype)), k=2, rng=0)
    cp.testing.assert_allclose(s, spectrum[:2], rtol=2e-5)


@pytest.mark.parametrize(("peak", "position"), [(100, 33), (200, 30)])
def test_hidden_copy_near_cutoff_after_convergence(peak, position):
    # With k=35 the leading pairs can converge together or in two sweeps
    # without seeing the second copy near the requested cutoff.
    leading = np.arange(peak, peak - 37, -1, dtype=np.float64)
    tail = np.linspace(0.995 * leading[-1], 0.01, 363)
    spectrum = np.r_[np.insert(leading, position, leading[position]), tail]
    _, s, _ = lanczos.lanczos_svd(csr_matrix(cp.diag(cp.asarray(spectrum))), k=35, rng=42)
    np.testing.assert_allclose(s.get(), spectrum[:35], rtol=2e-6)


def test_lanczos_unsupported_dtype():
    with pytest.raises(ValueError, match="float32, float64, complex64 or complex128"):
        lanczos.lanczos_svd(cp.ones((20, 10), dtype=cp.int32), k=2)


@pytest.mark.parametrize(("dtype", "product_dtype"), [(cp.float32, cp.float64), (cp.float64, cp.float32)])
def test_operator_product_precision(dtype, product_dtype):
    spectrum = cp.arange(32, 0, -1, dtype=product_dtype)

    def product(v):
        return (spectrum * v.ravel()).astype(product_dtype)

    operator = LinearOperator((32, 32), matvec=product, rmatvec=product, dtype=dtype)
    u, s, vt = lanczos.lanczos_svd(operator, 4, rng=42)
    assert u.dtype == s.dtype == vt.dtype == dtype
    cp.testing.assert_allclose(s, spectrum[:4], rtol=2e-6)
    cp.testing.assert_allclose(u * s, spectrum[:, None] * vt.T, atol=2e-5)


@pytest.mark.parametrize("transpose", [False, True])
def test_operator_returns_basis_view(transpose):
    # The projection and its adjoint exercise both in-place deflation steps.
    embed = LinearOperator((80, 60), matvec=lambda v: cp.pad(v, (0, 20)), rmatvec=lambda u: u[:60], dtype=cp.float64)
    u, s, vt = lanczos.lanczos_svd(embed.H if transpose else embed, 5, refine_results=False, rng=42)
    cp.testing.assert_allclose(s, cp.ones(5), atol=1e-14)
    cp.testing.assert_allclose(u.T @ u, cp.eye(5), atol=1e-14)
    cp.testing.assert_allclose(vt @ vt.T, cp.eye(5), atol=1e-14)
    cp.testing.assert_allclose(u[:60], vt[:, :60].T, atol=1e-14)


def test_exhausted_range_accepts_null_residuals():
    # A relative residual test would reject the last pair and restart on noise.
    result = lanczos._lock_count(
        np.array([1.0, 1e-14]), np.array([0.0, 1e-14]), 1e-4, last_locked=np.inf, tie_tol=1e-8, exhausted=True
    )
    assert result == (2, False)


def test_lock_stops_after_tie_with_previous_sweep():
    # Only the previous sweep contains the other copy. Keep the smaller
    # converged pairs unlocked until an independent start checks the tie.
    result = lanczos._lock_count(
        np.array([10.0, 9.0, 8.0]), np.zeros(3), 1e-4, last_locked=10.0, tie_tol=1e-8, exhausted=False
    )
    assert result == (1, True)


@pytest.mark.parametrize("dtype", [cp.float32, cp.float64])
def test_doubled_spectrum(dtype):
    spectrum = cp.repeat(cp.linspace(10, 1, 75, dtype=dtype), 2)
    _, values, _ = lanczos.lanczos_svd(cp.diag(spectrum), k=16, rng=0)
    cp.testing.assert_allclose(values, spectrum[:16], rtol=2e-5)


def test_paired_spectrum_shares_one_probe(monkeypatch):
    # All 25 pairs converge together. Rechecking each pair separately
    # used to require 25 full sweeps of 150 steps each.
    d = np.r_[np.repeat(np.linspace(200, 100, 25), 2), np.linspace(1, 0.01, 350)].astype(np.float32)
    matrix = csr_matrix(sparse.diags(d, format="csr"))
    bidiag = Mock(wraps=lanczos._lanczos_bidiag)
    monkeypatch.setattr(lanczos, "_lanczos_bidiag", bidiag)
    first = lanczos.lanczos_svd(matrix, 50, rng=42)
    assert bidiag.call_count == 2
    assert sum(call.kwargs["ncv"] for call in bidiag.call_args_list) <= 170
    u, values, vt = first
    np.testing.assert_allclose(values.get(), d[:50], rtol=2e-5)
    cp.testing.assert_allclose(u.T @ u, cp.eye(50), atol=2e-5)
    cp.testing.assert_allclose(vt @ vt.T, cp.eye(50), atol=2e-5)
    repeated = lanczos.lanczos_svd(matrix, 50, rng=42)
    for a, b in zip(first, repeated, strict=True):
        assert a.get().tobytes() == b.get().tobytes()


def test_probe_recovers_hidden_copy_above_converged_pairs(monkeypatch):
    # The first start can see two 10s and both 8s, but never the third 10.
    d = np.r_[10, 10, 10, 8, 8, 7, np.linspace(1, 0.01, 194)]
    matrix = csr_matrix(sparse.diags(d, format="csr"))
    bidiag = lanczos._lanczos_bidiag
    starts = []

    def hide_copy(*args, **kwargs):
        if not starts:
            kwargs["v_start"][2] = 0
        starts.append(kwargs["n_locked"])
        return bidiag(*args, **kwargs)

    monkeypatch.setattr(lanczos, "_lanczos_bidiag", hide_copy)
    _, values, vt = lanczos.lanczos_svd(matrix, 5, ncv=50, rng=42)
    assert starts[:2] == [0, 4]
    np.testing.assert_allclose(values.get(), d[:5], rtol=1e-10)
    cp.testing.assert_allclose(vt @ vt.T, cp.eye(5), atol=1e-10)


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


@pytest.mark.parametrize(("dtype", "offset"), [(np.float32, 0), (np.float64, 0), (np.float64, 1e4)])
def test_centered_pca_exhausted_range(monkeypatch, dtype, offset):
    # The sixth component is roundoff after centering. Restarting to
    # probe for an eighth component used to amplify noise or produce NaNs.
    rows = np.random.default_rng(42).standard_normal((6, 100)).astype(dtype) + offset
    x = rows[np.arange(200) % 6]
    matrix = csr_matrix(cp.asarray(x))
    lock = Mock(wraps=lanczos._lock_count)
    monkeypatch.setattr(lanczos, "_lock_count", lock)
    model = pca.PCA_sparse_svd(8, rng=42)
    scores = model.fit_transform(matrix)
    lock.assert_called_once()
    assert lock.call_args.kwargs["exhausted"]
    expected = np.linalg.svd(x - x.mean(axis=0, dtype=np.float64), compute_uv=False)
    tol = 64 * np.finfo(dtype).eps
    np.testing.assert_allclose(
        cp.linalg.norm(scores, axis=0).get(), expected[:8], atol=tol * max(expected[0], offset * np.sqrt(x.size))
    )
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


def test_unverified_last_sweep_warns():
    # The final sweep can converge a full set of pairs without ever
    # checking for missing copies in the orthogonal complement.
    spectrum = cp.repeat(cp.linspace(1, 0.1, 90), 2)[:90]
    with pytest.warns(RuntimeWarning, match="max_iter=4"):
        lanczos.lanczos_svd(cp.diag(spectrum), k=10, ncv=40, max_iter=4, rng=0)


def test_pca_missing_probe_warning(monkeypatch):
    # One sweep can converge four Ritz pairs yet miss a second copy of 1.
    spectrum = np.r_[1, 1, 0.995, 0.99, 0.985, np.linspace(0.94, 0.01, 507)]
    matrix = csr_matrix(cp.diag(cp.asarray(spectrum)))
    monkeypatch.setattr(pca, "lanczos_svd", partial(lanczos.lanczos_svd, max_iter=1))
    with pytest.warns(RuntimeWarning, match="max_iter=1") as caught:
        rsc.pp.pca(matrix, n_comps=4, svd_solver="lanczos", zero_center=False, rng=0)
    warning = next(w for w in caught if "max_iter=1" in str(w.message))
    assert warning.filename == __file__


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


def test_block_sweep_small_request_stops_on_convergence(monkeypatch):
    d = cp.linspace(0.9, 0.01, 1024, dtype=cp.float32)
    d[:32] = cp.linspace(12, 8, 32)
    operator = lanczos.mean_centered_operator(csr_matrix(cp.diag(d)))
    product = Mock(wraps=operator.rmatmat)
    monkeypatch.setattr(operator, "rmatmat", product)
    _, values, _ = lanczos.lanczos_svd(operator, 32, rng=42, _block=True)
    assert product.call_count == 5
    cp.testing.assert_allclose(values, d[:32], rtol=2e-5)


def test_tall_block_sweep_workspace():
    # The first nine blocks of a full left basis alone would use 72 MiB.
    # Pad the diagonal with empty rows to keep the reference SVD exact.
    m, n, k = 65_536, 1024, 50
    d = cp.linspace(0.9, 0.01, n, dtype=cp.float32)
    d[:k] = cp.linspace(4, 1.5, k)
    idx = cp.arange(n, dtype=cp.int32)
    ptr = cp.minimum(cp.arange(m + 1, dtype=cp.int32), n)
    matrix = csr_matrix((d, idx, ptr), shape=(m, n))
    pool = cp.cuda.MemoryPool()
    peak = 0

    def track(size):
        nonlocal peak
        allocation = pool.malloc(size)
        peak = max(peak, pool.used_bytes())
        return allocation

    with cp.cuda.using_allocator(track):
        scores, values, vt = lanczos.lanczos_svd(matrix, k, rng=42, _block=True, _return_scores=True)
    assert peak < 64 << 20
    cp.testing.assert_allclose(values, d[:k], rtol=2e-5)
    cp.testing.assert_allclose(scores[:n], d[:, None] * vt.T, atol=1e-6)
    assert not cp.any(scores[n:])
    # Check every component against the original matrix, including the tail.
    residual = cp.linalg.norm(d[:, None] * scores[:n] - vt.T * values**2, axis=0)
    assert cp.all(residual < 1e-3 * values**2)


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


def test_block_sweep_stops_early_on_flat_tail(monkeypatch):
    # The first 49 pairs separate from a dense band around the cutoff.
    d = cp.linspace(1, 0.1, 4096, dtype=cp.float32)
    d[:49] = cp.linspace(6, 1.5, 49)
    matrix = csr_matrix(cp.eye(d.size, dtype=d.dtype))
    matrix.data[:] = d
    projection = Mock(wraps=lanczos._block_projection)
    monkeypatch.setattr(lanczos, "_block_projection", projection)
    with pytest.raises(lanczos._BlockNotConverged):
        lanczos.lanczos_svd(matrix, 50, rng=0, _block=True)
    projection.assert_called_once()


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
def test_block_sweep_hidden_copy(monkeypatch, outlier):
    # A second block start must recover more copies than the width of one block.
    d = cp.linspace(0.6, 0.01, 1024, dtype=cp.float32)
    copies = 41 if outlier else 33
    d[:copies] = 1
    if outlier:
        d[0] = 50_000
    d[copies : copies + 32] = cp.linspace(0.95, 0.75, 32)
    sweep = Mock(wraps=lanczos._block_sweep)
    monkeypatch.setattr(lanczos, "_block_sweep", sweep)
    _, values, _ = lanczos.lanczos_svd(csr_matrix(cp.diag(d)), 50, rng=42, _block=True)
    assert sweep.call_count == 2
    assert sweep.call_args.kwargs["locked"].shape == (d.size, 32)
    cp.testing.assert_allclose(values, d[:50], rtol=2e-5)

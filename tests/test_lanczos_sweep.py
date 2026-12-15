from __future__ import annotations

import cupy as cp
import numpy as np
import pytest

from rapids_singlecell.preprocessing._sparse_pca import _svd_lanczos as lanczos


@pytest.fixture
def sweeps(monkeypatch):
    """Exercise the large-matrix schedule on small diagonal test problems."""
    monkeypatch.setattr(lanczos, "_LARGE_MATRIX_ROWS", 100)
    original = lanczos._lanczos_bidiag
    records = []

    def record(*args, **kwargs):
        a, b = original(*args, **kwargs)
        records.append((kwargs["n_locked"], a.size, kwargs["U_full"].shape[1], kwargs["V_full"].shape[1]))
        return a, b

    monkeypatch.setattr(lanczos, "_lanczos_bidiag", record)
    return records


@pytest.mark.parametrize("ncv", [None, 50])
def test_separated_first_sweep(sweeps, ncv):
    values = cp.linspace(1, 0.01, 144, dtype=cp.float32)
    # The 20 wanted components and both guard pairs are well separated.
    values[:22] = cp.arange(24, 2, -1)
    U, s, Vh = lanczos.lanczos_svd(cp.diag(values), k=20, ncv=ncv, rng=42)
    assert len(sweeps) == 1
    _, steps, left, right = sweeps[0]
    if ncv is None:
        assert steps < 50
        assert (left, right) == (50, 51)
    else:
        assert steps == ncv
    np.testing.assert_allclose(s.get(), values[:20].get(), rtol=1e-5)
    np.testing.assert_allclose((values[:, None] * U).get(), (Vh.T * s).get(), atol=1e-4)


def test_partial_lock_grows_basis(sweeps):
    values = cp.linspace(1, 0.01, 144, dtype=cp.float64)
    values[:5] = cp.arange(12, 7, -1)
    U, s, Vh = lanczos.lanczos_svd(cp.diag(values), k=20, tol=1e-10, rng=42)
    assert sweeps[0] == (0, 50, 50, 51)
    assert 0 < sweeps[1][0] < 20
    assert sweeps[1][2:] == (69, 70)
    np.testing.assert_allclose(s.get(), values[:20].get(), rtol=1e-10)
    np.testing.assert_allclose((values[:, None] * U).get(), (Vh.T * s).get(), atol=2e-9)


def test_clustered_first_sweep_uses_full_budget(sweeps):
    values = cp.linspace(1, 0.01, 144, dtype=cp.float32)
    values[:21] = cp.linspace(1, 1 - 4 * cp.finfo(cp.float32).eps, 21)
    lanczos.lanczos_svd(cp.diag(values), k=20, max_iter=1, rng=42)
    assert sweeps == [(0, 50, 50, 51)]


def test_unresolved_interior_pair_prevents_early_exit():
    a = cp.asarray([10, 9, 9, 7, 6, 5, 4], dtype=cp.float32)
    b = cp.full(a.size + 1, 1e-8, dtype=a.dtype)
    b[0] = 0
    assert not lanczos._restart_converged(a, b, 4, tol=1e-4)
    a[2] = 8
    assert lanczos._restart_converged(a, b, 4, tol=1e-4)


def test_repeated_singular_value_near_cutoff(sweeps, monkeypatch):
    # A short sweep can find a convincing Ritz value of 6 before it
    # discovers the second copy of 7.
    spectrum = np.linspace(5, 0.01, 200, dtype=np.float32)
    spectrum[:53] = np.insert(np.arange(55, 3, -1), 48, 7)
    start = np.random.default_rng(42).standard_normal(200).astype(np.float32)
    bidiag = lanczos._lanczos_bidiag

    def fixed_start(A, **kwargs):
        if not sweeps:
            kwargs["v_start"] = cp.asarray(start)
        return bidiag(A, **kwargs)

    monkeypatch.setattr(lanczos, "_lanczos_bidiag", fixed_start)
    _, values, _ = lanczos.lanczos_svd(cp.diag(cp.asarray(spectrum)), k=50, rng=42)
    np.testing.assert_allclose(values.get(), spectrum[:50], rtol=2e-5)

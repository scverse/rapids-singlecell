from __future__ import annotations

from unittest.mock import Mock

import cupy as cp
import numpy as np
import pytest
from cupyx.scipy.sparse import csr_matrix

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


@pytest.mark.parametrize("failure", ["rank", "residual", "memory"])
def test_block_sweep_fallback_preserves_seed(failure, monkeypatch):
    # Eight complete blocks exhaust a rank-256 range. A full-rank matrix
    # with a slowly decaying spectrum instead fails the residual check.
    d = cp.linspace(1, 0.01, 512, dtype=cp.float32)
    k = 50 if failure == "rank" else 32
    block = Mock(wraps=lanczos._block_lanczos)
    if failure == "rank":
        d[:256] = cp.linspace(100, 50, 256)
        d[256:] = 0
    elif failure == "memory":
        block.side_effect = MemoryError
    monkeypatch.setattr(lanczos, "_block_lanczos", block)
    matrix = csr_matrix(cp.diag(d))
    rng, reference = np.random.default_rng(42), np.random.default_rng(42)
    actual = lanczos.lanczos_svd(matrix, k, rng=rng, _block=True)
    block.assert_called_once()
    expected = lanczos.lanczos_svd(matrix, k, rng=reference)
    if failure == "rank":
        cp.testing.assert_allclose(actual[1], d[:k], rtol=2e-5)
    for a, b in zip(actual, expected, strict=True):
        assert a.get().tobytes() == b.get().tobytes()
    np.testing.assert_array_equal(rng.random(8), reference.random(8))


@pytest.mark.parametrize("outlier", [False, True])
def test_block_sweep_hidden_copy(monkeypatch, outlier):
    # A second block start must recover more copies than the width of one block.
    scalar = Mock(wraps=lanczos._lanczos_bidiag)
    monkeypatch.setattr(lanczos, "_lanczos_bidiag", scalar)
    d = cp.linspace(0.6, 0.01, 1024, dtype=cp.float32)
    copies = 41 if outlier else 33
    d[:copies] = 1
    if outlier:
        d[0] = 50_000
    d[copies : copies + 32] = cp.linspace(0.95, 0.75, 32)
    _, values, _ = lanczos.lanczos_svd(csr_matrix(cp.diag(d)), 50, rng=42, _block=True)
    scalar.assert_not_called()
    cp.testing.assert_allclose(values, d[:50], rtol=2e-5)

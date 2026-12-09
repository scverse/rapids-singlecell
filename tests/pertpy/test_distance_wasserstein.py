from __future__ import annotations

import subprocess
import sys
import weakref

import cupy as cp
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from rapids_singlecell._cuda import _sinkhorn_cuda as _sk
from rapids_singlecell._utils import _multi_gpu
from rapids_singlecell.pertpy_gpu import Distance, MeanVar
from rapids_singlecell.pertpy_gpu._metrics import _wasserstein
from rapids_singlecell.pertpy_gpu._metrics._sinkhorn import (
    _build_compacted_schedule,
    finalize,
    make_state,
    run_async,
)
from rapids_singlecell.pertpy_gpu._metrics._wasserstein import (
    WassersteinMetric,
    _build_ragged_layout,
    _cost_embedding,
    _launch_build_cost,
)


def _make_grouped_adata(
    *,
    n_groups: int = 4,
    cells_per_group: int = 20,
    n_features: int = 8,
    shift: float = 1.0,
    seed: int = 0,
    dtype: type = np.float32,
) -> AnnData:
    rng = np.random.default_rng(seed)
    total = n_groups * cells_per_group
    X = rng.normal(size=(total, n_features)).astype(dtype)
    for g in range(n_groups):
        X[g * cells_per_group : (g + 1) * cells_per_group] += g * shift

    labels = [f"g{i}" for i in range(n_groups) for _ in range(cells_per_group)]
    obs = pd.DataFrame({"group": pd.Categorical(labels, categories=[f"g{i}" for i in range(n_groups)])}).rename(str)
    adata = AnnData(X.copy(), obs=obs)
    adata.obsm["X_pca"] = X.copy()
    return adata


def _cpu_sinkhorn(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    eps: float,
    max_iter: int = 5000,
    tol: float = 1e-10,
) -> float:
    """Reference: numpy log-domain Sinkhorn, returning OTT-style reg_ot_cost."""
    n_a, n_b = X.shape[0], Y.shape[0]
    C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    log_a = -np.log(n_a) * np.ones(n_a)
    log_b = -np.log(n_b) * np.ones(n_b)
    f = np.zeros(n_a)
    g = np.zeros(n_b)
    for _ in range(max_iter):
        # g update
        M = (-C + f[:, None]) / eps
        g_new = eps * (log_b - _logsumexp(M, axis=0))
        # f update
        M = (-C + g_new[None, :]) / eps
        f_new = eps * (log_a - _logsumexp(M, axis=1))
        if max(np.max(np.abs(f_new - f)), np.max(np.abs(g_new - g))) < tol:
            f = f_new
            g = g_new
            break
        f, g = f_new, g_new
    reg = float(np.sum(f) / n_a + np.sum(g) / n_b + eps * (np.log(n_a) + np.log(n_b)))
    return reg


def _logsumexp(x, axis):
    m = np.max(x, axis=axis, keepdims=True)
    return np.log(np.exp(x - m).sum(axis=axis)) + np.squeeze(m, axis=axis)


def _ragged_solve(pairs, *, eps=None, max_iter=5000, tol=1e-10, omega=1.0, tensor_cores=False):
    """Solve a list of ``(X, Y)`` pairs through the ragged Sinkhorn path.

    Concatenates the pairs into one embedding (each pair is two groups), builds
    the flat no-padding layout the production code uses, and runs the solver.
    Returns ``(reg_ot_cost (n_pairs,), state)``. ``eps`` (scalar or per-pair)
    overrides the regularization; otherwise it is auto ``0.05 * std(C)``.
    """
    dtype = cp.asarray(pairs[0][0]).dtype
    blocks = []
    offs = [0]
    rows_h, cols_h, n_h, m_h = [], [], [], []
    g = 0
    for X, Y in pairs:
        Xc = cp.ascontiguousarray(cp.asarray(X, dtype=dtype))
        Yc = cp.ascontiguousarray(cp.asarray(Y, dtype=dtype))
        blocks += [Xc, Yc]
        na, nb = int(Xc.shape[0]), int(Yc.shape[0])
        start = offs[-1]
        offs += [start + na, start + na + nb]
        gx, gy = g, g + 1
        g += 2
        # Orient the smaller group as rows (matches the production path).
        if na <= nb:
            rows_h.append(gx), cols_h.append(gy), n_h.append(na), m_h.append(nb)
        else:
            rows_h.append(gy), cols_h.append(gx), n_h.append(nb), m_h.append(na)
    emb = cp.ascontiguousarray(cp.concatenate(blocks, axis=0))
    emb, scale_exponent, emb_half, row_norms = _cost_embedding(emb, "float16" if tensor_cores else "auto")
    cat_offsets = cp.asarray(offs, dtype=cp.int32)
    cell_indices = cp.arange(offs[-1], dtype=cp.int32)
    layout = _build_ragged_layout(
        cat_offsets,
        cell_indices,
        np.asarray(rows_h, dtype=np.int64),
        np.asarray(cols_h, dtype=np.int64),
        n_h=np.asarray(n_h, dtype=np.int64),
        m_h=np.asarray(m_h, dtype=np.int64),
    )
    cost = cp.empty(layout["total_cost"], dtype=dtype)
    stream = cp.cuda.get_current_stream()
    _launch_build_cost(
        emb,
        layout,
        cost,
        stream.ptr,
        tensor_cores=tensor_cores,
        scale_exponent=scale_exponent,
        emb_half=emb_half,
        row_norms=row_norms,
    )
    st = make_state(layout, cost, epsilon_scale=0.05)
    if eps is not None:
        st["eps"][:] = cp.asarray(eps, dtype=dtype)
    run_async(
        [{"dev": cp.cuda.runtime.getDevice(), "stream": stream, "state": st}],
        max_iter=max_iter,
        tol=tol,
        check_every=20,
        omega=omega,
    )
    return finalize(st), st


# ---------------------------------------------------------------------------
# Sinkhorn solver unit tests (ragged / no-padding layout)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_b", [30, 301])
def test_ragged_sinkhorn_matches_cpu_reference_single_pair(n_b) -> None:
    rng = np.random.default_rng(0)
    n_a, d = 25, 6
    X = rng.normal(size=(n_a, d)).astype(np.float64)
    Y = rng.normal(size=(n_b, d)).astype(np.float64)
    Y[:] += 0.5

    eps = 0.1
    cpu_val = _cpu_sinkhorn(X, Y, eps=eps)
    out, _ = _ragged_solve([(X, Y)], eps=eps, max_iter=5000, tol=1e-10)
    np.testing.assert_allclose(float(out[0]), cpu_val, rtol=1e-6, atol=1e-6)


def test_ragged_sinkhorn_batch_matches_individual() -> None:
    """A ragged batch of heterogeneous pairs equals solving each pair alone.

    The ragged layout stores every pair flat with no padding, so this is the
    no-padding analogue of the old "padded == unpadded" check: differently sized
    pairs packed into one batch must not contaminate each other.
    """
    rng = np.random.default_rng(1)
    shapes = [(20, 30, 5), (40, 25, 5), (15, 50, 5), (35, 35, 5)]
    pairs = [
        (
            rng.normal(size=(n_a, d)).astype(np.float64),
            rng.normal(size=(n_b, d)).astype(np.float64),
        )
        for n_a, n_b, d in shapes
    ]

    batched, _ = _ragged_solve(pairs, max_iter=10000, tol=1e-10)
    singles = np.array([float(_ragged_solve([p], max_iter=10000, tol=1e-10)[0][0]) for p in pairs])
    np.testing.assert_allclose(batched.get(), singles, rtol=1e-7, atol=1e-7)


def test_ragged_sinkhorn_auto_epsilon_uses_std() -> None:
    """Auto-eps should equal scale * std(C), matching OTT-JAX convention."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 6)).astype(np.float64)
    Y = rng.normal(size=(40, 6)).astype(np.float64)
    C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    expected_eps = 0.05 * float(np.std(C))

    auto_val, st = _ragged_solve([(X, Y)], max_iter=5000, tol=1e-10)
    np.testing.assert_allclose(float(st["eps"][0]), expected_eps, rtol=1e-6)
    fixed_val, _ = _ragged_solve([(X, Y)], eps=expected_eps, max_iter=5000, tol=1e-10)
    np.testing.assert_allclose(float(auto_val[0]), float(fixed_val[0]), rtol=1e-10)


@pytest.mark.parametrize("n_features", [73, 257])
@pytest.mark.parametrize(
    "shapes",
    [
        pytest.param([(31, 37, 0), (19, 47, 20)], id="tc16"),
        pytest.param([(35, 70, 0), (19, 47, 20)], id="tc64"),
    ],
)
def test_tensor_core_cost_ragged_tiles(n_features, shapes) -> None:
    rng = np.random.default_rng(3)
    pairs = []
    expected = []
    for n, m, offset in shapes:
        x = (rng.normal(size=(n, n_features)) + offset).astype(np.float32)
        y = (rng.normal(size=(m, n_features)) + offset).astype(np.float32)
        y[0] = x[0]
        pairs.append((x, y))
        expected.append(((x.astype(np.float64)[:, None] - y) ** 2).sum(axis=2).ravel())
    _, st = _ragged_solve(pairs, tensor_cores=True, max_iter=1)
    np.testing.assert_allclose(st["cost"].get(), np.concatenate(expected), rtol=5e-4)


def test_ragged_sinkhorn_rejects_non_float_cost() -> None:
    """make_state guards the cost dtype (float32/float64 only)."""
    cat_offsets = cp.asarray([0, 8, 18], dtype=cp.int32)
    cell_indices = cp.arange(18, dtype=cp.int32)
    layout = _build_ragged_layout(
        cat_offsets,
        cell_indices,
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int64),
        n_h=np.array([8], dtype=np.int64),
        m_h=np.array([10], dtype=np.int64),
    )
    int_cost = cp.ones(layout["total_cost"], dtype=cp.int32)
    with pytest.raises(TypeError):
        make_state(layout, int_cost, epsilon_scale=0.05)


# ---------------------------------------------------------------------------
# Reference-value tests through the public API at default config (the way
# users actually call it). Each value is checked against the numpy reference
# Sinkhorn run to convergence at the same auto-epsilon (0.05 * std(C)) the
# default path uses. rtol=1e-4 leaves ~20x margin over the observed error
# (~5e-6) while still catching a default-config regression (e.g. a looser
# default tol). float64 isolates algorithm accuracy from float32 rounding.
# ---------------------------------------------------------------------------


def _auto_eps(X: np.ndarray, Y: np.ndarray) -> float:
    """The per-pair auto-epsilon the default solver uses: 0.05 * std(C)."""
    C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    return 0.05 * float(np.std(C))


def test_pairwise_matches_reference_default_config() -> None:
    n_groups, cpg = 4, 20
    adata = _make_grouped_adata(n_groups=n_groups, cells_per_group=cpg, n_features=8, seed=0, dtype=np.float64)
    df = Distance(metric="wasserstein").pairwise(adata, groupby="group")
    X = adata.obsm["X_pca"]
    for i in range(n_groups):
        for j in range(i + 1, n_groups):
            Xi = X[i * cpg : (i + 1) * cpg]
            Xj = X[j * cpg : (j + 1) * cpg]
            ref = _cpu_sinkhorn(Xi, Xj, eps=_auto_eps(Xi, Xj))
            np.testing.assert_allclose(df.loc[f"g{i}", f"g{j}"], ref, rtol=1e-4, atol=1e-4)


def test_onesided_matches_reference_default_config() -> None:
    n_groups, cpg = 4, 20
    adata = _make_grouped_adata(n_groups=n_groups, cells_per_group=cpg, n_features=8, seed=0, dtype=np.float64)
    s = Distance(metric="wasserstein").onesided_distances(adata, "group", "g0")
    X = adata.obsm["X_pca"]
    Xi = X[0:cpg]
    for j in range(1, n_groups):
        Xj = X[j * cpg : (j + 1) * cpg]
        ref = _cpu_sinkhorn(Xi, Xj, eps=_auto_eps(Xi, Xj))
        np.testing.assert_allclose(s[f"g{j}"], ref, rtol=1e-4, atol=1e-4)


def test_compute_distance_matches_reference_default_config() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(25, 6)).astype(np.float64)
    Y = (rng.normal(size=(30, 6)) + 0.5).astype(np.float64)
    val = Distance(metric="wasserstein")(X, Y)
    ref = _cpu_sinkhorn(X, Y, eps=_auto_eps(X, Y))
    np.testing.assert_allclose(val, ref, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# True upstream parity: rapids_singlecell == pertpy (OTT-JAX) across the whole
# public API (pairwise, onesided, single call). Needs pertpy *and* its OTT-JAX
# backend, a separate extra since pertpy 1.3.0; skipped without either. Both
# use a squared-Euclidean cost and the same auto-epsilon (0.05 * std(C) is
# exactly OTT's PointCloud default), so values agree to ~1e-6. rtol=1e-4 leaves
# ~25x margin and still catches a divergent cost or epsilon (which differ by
# orders of magnitude).
# ---------------------------------------------------------------------------


def test_matches_pertpy_ott_parity() -> None:
    pytest.importorskip("pertpy")
    # pertpy alone is no longer enough. Since 1.3.0 the JAX stack sits behind
    # the "jax", "scgen" and "tcoda" extras, so pertpy can be installed while
    # its OTT backend is not -- and pertpy's wasserstein metric then raises
    # ImportError at call time rather than being absent. Skip on the backend
    # this parity actually needs.
    pytest.importorskip("ott")
    from pertpy.tools import Distance as PertpyDistance

    adata = _make_grouped_adata(n_groups=4, cells_per_group=20, n_features=8, seed=0, dtype=np.float64)
    ours = Distance(metric="wasserstein")
    upstream = PertpyDistance(metric="wasserstein", obsm_key="X_pca")

    # pairwise: full K x K matrix
    rp = ours.pairwise(adata, groupby="group")
    pp = upstream.pairwise(adata, groupby="group", show_progressbar=False).loc[rp.index, rp.columns]
    np.testing.assert_allclose(rp.values, pp.values, rtol=1e-4, atol=1e-4)

    # onesided: distances from one group to the rest (compare the other groups)
    rs = ours.onesided_distances(adata, "group", "g0")
    ps = upstream.onesided_distances(adata, groupby="group", selected_group="g0", show_progressbar=False)
    others = [g for g in rs.index if g != "g0" and g in ps.index]
    np.testing.assert_allclose(rs.reindex(others).values, ps.reindex(others).values, rtol=1e-4, atol=1e-4)

    # single call (X, Y)
    X = adata.obsm["X_pca"][:20]
    Y = adata.obsm["X_pca"][20:40]
    np.testing.assert_allclose(ours(X, Y), float(upstream(X, Y)), rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Distance(metric="wasserstein") API tests
# ---------------------------------------------------------------------------


def test_distance_wasserstein_initialization() -> None:
    distance = Distance(metric="wasserstein")
    assert distance.metric == "wasserstein"
    assert distance.obsm_key == "X_pca"
    for invalid in ("float8", np.dtype("float32")):
        with pytest.raises(ValueError, match="precision"):
            Distance(metric="wasserstein", precision=invalid)


def test_relaxation_option() -> None:
    """Over-relaxation (omega > 1) reaches the same fixed point; bounds enforced.

    Also exercises Distance(**kwargs) forwarding of metric-specific options.
    """
    adata = _make_grouped_adata(
        n_groups=4,
        cells_per_group=30,
        n_features=8,
        shift=1.0,
        seed=3,
        dtype=np.float64,
    )
    base = Distance(metric="wasserstein").pairwise(adata, "group")  # omega = 1
    d_accel = Distance(metric="wasserstein", relaxation=1.5)  # forwarded via **kwargs
    assert d_accel._metric_impl.relaxation == 1.5
    accel = d_accel.pairwise(adata, "group")  # over-relaxed
    # SOR converges to the same fixed point (just in fewer iterations)
    np.testing.assert_allclose(accel.values, base.values, rtol=1e-3, atol=1e-3)
    # bounds: must be in [1, 2)
    with pytest.raises(ValueError):
        Distance(metric="wasserstein", relaxation=2.5)
    with pytest.raises(ValueError):
        Distance(metric="wasserstein", relaxation=0.5)


@pytest.mark.parametrize("omega", [1.2, 1.4, 1.6])
def test_relaxation_converges_across_omega(omega) -> None:
    """Over-relaxation across [1, ~1.7) reaches the same fixed point as omega=1."""
    adata = _make_grouped_adata(
        n_groups=4,
        cells_per_group=25,
        n_features=8,
        shift=1.0,
        seed=3,
        dtype=np.float64,
    )
    base = Distance(metric="wasserstein").pairwise(adata, "group")
    accel = Distance(metric="wasserstein", relaxation=omega).pairwise(adata, "group")
    np.testing.assert_allclose(accel.values, base.values, rtol=1e-5, atol=1e-5)


def test_high_omega_diverges_gracefully() -> None:
    """Too-large omega (past the divergence cliff) hits the iteration cap and
    warns, but stays finite and never crashes -- on both the pairwise and the
    bootstrap solve paths."""
    adata = _make_grouped_adata(
        n_groups=4,
        cells_per_group=25,
        n_features=8,
        shift=1.0,
        seed=3,
        dtype=np.float64,
    )
    d = Distance(metric="wasserstein", relaxation=1.99)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        df = d.pairwise(adata, "group")
    assert np.all(np.isfinite(df.values))  # diverged but finite, no crash
    wm = WassersteinMetric(relaxation=1.99)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        mean, var = wm.bootstrap(adata, "group", "g0", "g1", n_bootstrap=5, random_state=0)
    assert np.isfinite(mean) and var >= 0


def test_distance_wasserstein_pairwise_shape_and_diag() -> None:
    adata = _make_grouped_adata(n_groups=4, cells_per_group=15, n_features=6, seed=10)
    distance = Distance(metric="wasserstein")
    df = distance.pairwise(adata, groupby="group")

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (4, 4)
    np.testing.assert_allclose(np.diag(df.values), 0.0, atol=1e-8)
    np.testing.assert_allclose(df.values, df.values.T, rtol=0, atol=1e-6)
    assert np.all(np.isfinite(df.values))


def test_distance_wasserstein_pairwise_monotonic_in_separation() -> None:
    """Pairs farther apart in feature space should have larger distance."""
    adata = _make_grouped_adata(n_groups=4, cells_per_group=20, n_features=8, shift=1.0, seed=21)
    distance = Distance(metric="wasserstein")
    df = distance.pairwise(adata, groupby="group")
    # g0-g3 (shift 3) > g0-g1 (shift 1)
    assert df.loc["g0", "g3"] > df.loc["g0", "g1"]
    assert df.loc["g0", "g2"] > df.loc["g0", "g1"]


def test_distance_wasserstein_compute_distance_matches_pairwise() -> None:
    adata = _make_grouped_adata(n_groups=3, cells_per_group=18, n_features=5, seed=33)
    distance = Distance(metric="wasserstein")
    df = distance.pairwise(adata, groupby="group")

    cells = adata.obsm["X_pca"]
    groups = adata.obs["group"].values
    A = cells[groups == "g0"]
    B = cells[groups == "g1"]
    direct = distance(A, B)
    # Sinkhorn convergence path differs slightly; allow small tol.
    np.testing.assert_allclose(direct, df.loc["g0", "g1"], rtol=5e-4, atol=1e-4)


def test_distance_wasserstein_onesided_single_control() -> None:
    adata = _make_grouped_adata(n_groups=4, cells_per_group=20, n_features=6, seed=4)
    distance = Distance(metric="wasserstein")
    s = distance.onesided_distances(adata, groupby="group", selected_group="g0")
    assert isinstance(s, pd.Series)
    assert len(s) == 4
    assert s.loc["g0"] == pytest.approx(0.0, abs=1e-8)
    assert np.all(s.values >= -1e-6)


def test_distance_wasserstein_onesided_multi_control_matches_single() -> None:
    adata = _make_grouped_adata(n_groups=4, cells_per_group=20, n_features=6, seed=5)
    distance = Distance(metric="wasserstein")
    df = distance.onesided_distances(adata, groupby="group", selected_group=["g0", "g2"])
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (4, 2)

    s0 = distance.onesided_distances(adata, groupby="group", selected_group="g0")
    s2 = distance.onesided_distances(adata, groupby="group", selected_group="g2")
    np.testing.assert_allclose(df["g0"].values, s0.values, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(df["g2"].values, s2.values, rtol=1e-3, atol=1e-3)


def test_distance_wasserstein_contrast_distances() -> None:
    adata = _make_grouped_adata(n_groups=4, cells_per_group=15, n_features=5, seed=6)
    distance = Distance(metric="wasserstein")
    contrasts = Distance.create_contrasts(adata, groupby="group", selected_group="g0")
    result = distance.contrast_distances(adata, contrasts=contrasts)
    assert "wasserstein" in result.columns
    assert len(result) == 3
    assert np.all(np.isfinite(result["wasserstein"].values))
    assert np.all(result["wasserstein"].values > 0)


def test_distance_wasserstein_pairwise_subset_groups() -> None:
    adata = _make_grouped_adata(n_groups=5, cells_per_group=15, n_features=5, seed=7)
    distance = Distance(metric="wasserstein")
    df_sub = distance.pairwise(adata, groupby="group", groups=["g0", "g2", "g4"])
    assert df_sub.shape == (3, 3)
    assert list(df_sub.columns) == ["g0", "g2", "g4"]


# ---------------------------------------------------------------------------
# Bootstrap (resample cells with replacement). Wasserstein has no structural
# shortcut like edistance, so each resample is a full re-solve, batched on one
# GPU. Stochastic, so checks are structural (var>=0, reproducible, mean ~ point
# estimate) rather than exact-value -- same approach as the edistance suite.
# ---------------------------------------------------------------------------


def test_bootstrap_pairwise_variance_and_reproducible() -> None:
    adata = _make_grouped_adata(n_groups=3, cells_per_group=25, n_features=6, seed=1)
    distance = Distance(metric="wasserstein")
    mean1, var1 = distance.pairwise(adata, groupby="group", bootstrap=True, n_bootstrap=30, random_state=7)
    assert isinstance(mean1, pd.DataFrame) and isinstance(var1, pd.DataFrame)
    np.testing.assert_allclose(np.diag(mean1.values), 0.0, atol=1e-8)
    assert np.all(var1.values >= 0)
    assert np.all(var1.values[~np.eye(3, dtype=bool)] > 0)  # off-diagonal var > 0
    # same seed -> identical mean and variance
    mean2, var2 = distance.pairwise(adata, groupby="group", bootstrap=True, n_bootstrap=30, random_state=7)
    np.testing.assert_array_equal(mean1.values, mean2.values)
    np.testing.assert_array_equal(var1.values, var2.values)


def test_bootstrap_mean_close_to_point_estimate() -> None:
    adata = _make_grouped_adata(n_groups=3, cells_per_group=60, n_features=8, shift=1.0, seed=2)
    distance = Distance(metric="wasserstein")
    point = distance.pairwise(adata, groupby="group")
    boot_mean, _ = distance.pairwise(adata, groupby="group", bootstrap=True, n_bootstrap=100, random_state=2)
    np.testing.assert_allclose(boot_mean.values, point.values, rtol=0.3, atol=0.5)


def test_bootstrap_arrays_and_onesided() -> None:
    adata = _make_grouped_adata(n_groups=4, cells_per_group=25, n_features=6, seed=3)
    distance = Distance(metric="wasserstein")
    X = adata.obsm["X_pca"][:25]
    Y = adata.obsm["X_pca"][25:50]
    r = distance.bootstrap(X, Y, n_bootstrap=40, random_state=5)
    assert isinstance(r, MeanVar) and r.variance >= 0
    assert r == distance.bootstrap(X, Y, n_bootstrap=40, random_state=5)  # reproducible
    np.testing.assert_allclose(r.mean, distance(X, Y), rtol=0.3, atol=0.5)
    ms, vs = distance.onesided_distances(
        adata,
        groupby="group",
        selected_group="g0",
        bootstrap=True,
        n_bootstrap=30,
        random_state=5,
    )
    assert isinstance(ms, pd.Series) and isinstance(vs, pd.Series)
    assert ms.loc["g0"] == pytest.approx(0.0, abs=1e-8)
    assert np.all(vs.values >= 0)


def test_bootstrap_adata_method_and_multicontrol() -> None:
    adata = _make_grouped_adata(n_groups=4, cells_per_group=20, n_features=6, seed=4)
    # adata-based bootstrap(group_a, group_b) -> (mean, var) floats
    mean, var = WassersteinMetric().bootstrap(adata, "group", "g0", "g1", n_bootstrap=20, random_state=1)
    assert isinstance(mean, float) and isinstance(var, float) and var >= 0
    # multi-control onesided bootstrap -> (DataFrame, DataFrame)
    md, vd = Distance(metric="wasserstein").onesided_distances(
        adata, "group", ["g0", "g2"], bootstrap=True, n_bootstrap=20, random_state=1
    )
    assert isinstance(md, pd.DataFrame) and isinstance(vd, pd.DataFrame)
    assert list(md.columns) == ["g0", "g2"]
    assert np.all(vd.values >= 0)


def test_bootstrap_guards() -> None:
    """Non-positive n_bootstrap raises; an empty workload (no pairs) is a no-op."""
    distance = Distance(metric="wasserstein")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 5)).astype(np.float32)
    Y = rng.normal(size=(12, 5)).astype(np.float32)
    with pytest.raises(ValueError):
        distance.bootstrap(X, Y, n_bootstrap=0)
    # single-group adata -> no pairs -> bootstrap pairwise must not crash
    adata = _make_grouped_adata(n_groups=1, cells_per_group=12, seed=2)
    mean, var = distance.pairwise(adata, "group", bootstrap=True, n_bootstrap=5)
    assert mean.shape == (1, 1)
    assert float(mean.iloc[0, 0]) == 0.0 and float(var.iloc[0, 0]) == 0.0


# ---------------------------------------------------------------------------
# edist-parity coverage: dtypes, layer_key, output/axioms, groups filtering,
# contrasts, __call__, invalid-group. Block-size and triangle-inequality are
# intentionally not ported (Sinkhorn has no block-size dual path; entropic W2
# is not a metric).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("precision", ["auto", "float64", "float32", "float16"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_pairwise_correctness_dtypes(dtype, precision) -> None:
    cpg = 15
    adata = _make_grouped_adata(n_groups=3, cells_per_group=cpg, n_features=33, seed=4, dtype=np.float64)
    adata.obsm["X_pca"] = adata.obsm["X_pca"].astype(dtype)
    if dtype == np.float64 and precision == "float16":
        adata.obsm["X_pca"] += 2**32  # center in the source dtype before rounding
    df = Distance(metric="wasserstein", precision=precision).pairwise(adata, "group")
    assert df.to_numpy().dtype == (np.float64 if dtype == np.float64 else np.float32)
    X = np.asarray(adata.obsm["X_pca"], dtype=np.float64)
    rtol = 1e-5 if dtype == np.float64 else 1e-4
    if precision == "float16":
        rtol = 5e-4
    for i in range(3):
        for j in range(i + 1, 3):
            Xi, Xj = X[i * cpg : (i + 1) * cpg], X[j * cpg : (j + 1) * cpg]
            ref = _cpu_sinkhorn(Xi, Xj, eps=_auto_eps(Xi, Xj))
            np.testing.assert_allclose(df.iloc[i, j], ref, rtol=rtol, atol=1e-4)


def test_float16_outlier_only_in_selected_groups() -> None:
    adata = _make_grouped_adata(n_groups=3, cells_per_group=20, n_features=33)
    adata.obsm["X_pca"][0, 0] = 1e9
    distance = Distance(metric="wasserstein", precision="float16")
    for bootstrap in (False, True):
        with pytest.raises(ValueError, match="float16"):
            distance.pairwise(adata, "group", bootstrap=bootstrap, n_bootstrap=3)
        result = distance.pairwise(adata, "group", groups=["g1", "g2"], bootstrap=bootstrap, n_bootstrap=3)
        for df in result if bootstrap else (result,):
            assert df.to_numpy().dtype == np.float32
            assert np.isfinite(df.to_numpy()).all()


@pytest.mark.parametrize("nan_group_first, n_bad_cells", [(False, 18), (True, 1)])
def test_float16_nan_group_preserves_finite_pair(nan_group_first, n_bad_cells) -> None:
    adata = _make_grouped_adata(n_groups=3, cells_per_group=10, n_features=3)
    categories = ["g2", "g0", "g1"] if nan_group_first else ["g0", "g1", "g2"]
    adata.obs["group"] = pd.Categorical(["g0"] * 6 + ["g1"] * 6 + ["g2"] * 18, categories=categories)
    adata.obsm["X_pca"][-n_bad_cells:, 0] = np.nan
    adata.obsm["X_pca"][-1, 1] = 1e8  # The same incomplete cell must also be excluded from the range check.
    distance = Distance(metric="wasserstein", precision="float16")
    expected = distance.pairwise(adata, "group", groups=["g0", "g1"], multi_gpu=False)
    result = distance.pairwise(adata, "group", multi_gpu=False)
    assert result.loc["g0", "g1"] == pytest.approx(expected.loc["g0", "g1"], rel=5e-4)
    assert result.loc["g2", ["g0", "g1"]].isna().all()


def test_float32_matches_float64() -> None:
    """float32 and float64 pairwise agree within float32 precision.

    Same input values (float32), one run upcast to float64, so this isolates the
    solver dtype. Observed max rel diff ~2e-7 (auto-eps keeps it well
    conditioned); rtol=1e-5 leaves ~50x margin.
    """
    base = _make_grouped_adata(
        n_groups=5,
        cells_per_group=30,
        n_features=10,
        shift=1.5,
        seed=2,
        dtype=np.float32,
    )
    distance = Distance(metric="wasserstein")
    df32 = distance.pairwise(base, "group")
    base64 = base.copy()
    base64.obsm["X_pca"] = base.obsm["X_pca"].astype(np.float64)
    df64 = distance.pairwise(base64, "group")
    np.testing.assert_allclose(df32.values, df64.values, rtol=1e-5, atol=1e-5)


def test_high_dimensional_embedding() -> None:
    """pairwise with a large feature dim (D >> FEAT_TILE) builds the cost and
    matches the reference. The fused cost kernel streams features, so shared
    memory stays bounded regardless of D -- the previous full-D cache overflowed
    the per-block shared-memory limit for large D (e.g. raw-feature layers)."""
    D, cpg = 2048, 20
    adata = _make_grouped_adata(
        n_groups=3,
        cells_per_group=cpg,
        n_features=D,
        shift=0.3,
        seed=4,
        dtype=np.float64,
    )
    df = Distance(metric="wasserstein").pairwise(adata, "group")  # -> build_cost
    X = adata.obsm["X_pca"]
    for i in range(3):
        for j in range(i + 1, 3):
            Xi, Xj = X[i * cpg : (i + 1) * cpg], X[j * cpg : (j + 1) * cpg]
            ref = _cpu_sinkhorn(Xi, Xj, eps=_auto_eps(Xi, Xj))
            np.testing.assert_allclose(df.iloc[i, j], ref, rtol=1e-4, atol=1e-4)


def test_layer_key_matches_reference() -> None:
    rng = np.random.default_rng(7)
    ng, cpg, nf = 3, 15, 6
    data = rng.normal(size=(ng * cpg, nf)).astype(np.float64)
    labels = [f"g{i}" for i in range(ng) for _ in range(cpg)]
    obs = pd.DataFrame({"group": pd.Categorical(labels, categories=[f"g{i}" for i in range(ng)])}).rename(str)
    adata = AnnData(np.zeros((ng * cpg, nf), np.float32), obs=obs)
    adata.layers["counts"] = data
    df = Distance(metric="wasserstein", layer_key="counts").pairwise(adata, "group")
    Xi, Xj = data[:cpg], data[cpg : 2 * cpg]
    ref = _cpu_sinkhorn(Xi, Xj, eps=_auto_eps(Xi, Xj))
    np.testing.assert_allclose(df.loc["g0", "g1"], ref, rtol=1e-4, atol=1e-4)


def test_pairwise_output_format_and_axioms() -> None:
    adata = _make_grouped_adata(
        n_groups=4,
        cells_per_group=20,
        n_features=8,
        shift=1.5,
        seed=3,
        dtype=np.float64,
    )
    df = Distance(metric="wasserstein").pairwise(adata, "group")
    assert list(df.index) == list(df.columns) == [f"g{i}" for i in range(4)]
    assert df.index.name == "group" and df.columns.name == "group"
    np.testing.assert_allclose(np.diag(df.values), 0.0, atol=1e-8)  # definiteness
    np.testing.assert_allclose(df.values, df.values.T, atol=1e-6)  # symmetry
    assert np.all(df.values[~np.eye(4, dtype=bool)] > 0)  # positivity (distinct groups)


def test_groups_filter_values_match_full() -> None:
    adata = _make_grouped_adata(n_groups=5, cells_per_group=15, n_features=5, seed=7)
    distance = Distance(metric="wasserstein")
    full = distance.pairwise(adata, "group")
    sub = distance.pairwise(adata, "group", groups=["g0", "g2", "g4"])
    for a in ["g0", "g2", "g4"]:
        for b in ["g0", "g2", "g4"]:
            np.testing.assert_allclose(sub.loc[a, b], full.loc[a, b], rtol=1e-4, atol=1e-4)


def test_onesided_invalid_group_raises() -> None:
    adata = _make_grouped_adata(n_groups=3, cells_per_group=10)
    with pytest.raises(ValueError):
        Distance(metric="wasserstein").onesided_distances(adata, "group", selected_group="nope")


def test_unused_categories_and_singletons() -> None:
    """Zero-cell (unused) categories are dropped; a single-cell group still
    works; requesting a group with no cells raises."""
    rng = np.random.default_rng(0)
    sizes = {"g0": 15, "g1": 1, "g2": 15}  # g1 is a singleton
    blocks, labels = [], []
    for i, (g, n) in enumerate(sizes.items()):
        blocks.append((rng.normal(size=(n, 6)) + i).astype(np.float32))
        labels += [g] * n
    X = np.vstack(blocks)
    # categorical also lists 'gZ', which has zero cells (unused)
    obs = pd.DataFrame({"group": pd.Categorical(labels, categories=["g0", "g1", "g2", "gZ"])}).rename(str)
    adata = AnnData(X.copy(), obs=obs)
    adata.obsm["X_pca"] = X.copy()
    distance = Distance(metric="wasserstein")
    df = distance.pairwise(adata, "group")
    assert list(df.index) == ["g0", "g1", "g2"]  # unused 'gZ' dropped
    assert np.all(np.isfinite(df.values))  # singleton 'g1' handled
    np.testing.assert_allclose(np.diag(df.values), 0.0, atol=1e-8)
    with pytest.raises(ValueError):  # requesting a zero-cell group
        distance.pairwise(adata, "group", groups=["g0", "gZ"])


def test_call_api_basic_and_cupy() -> None:
    adata = _make_grouped_adata(n_groups=3, cells_per_group=15, seed=8)
    distance = Distance(metric="wasserstein")
    X = adata.obsm["X_pca"][:15]
    Y = adata.obsm["X_pca"][15:30]
    d_np = distance(X, Y)
    assert isinstance(d_np, float) and np.isfinite(d_np)
    d_cp = distance(cp.asarray(X), cp.asarray(Y))
    np.testing.assert_allclose(d_np, d_cp, rtol=1e-5, atol=1e-5)


def test_call_and_bootstrap_input_handling() -> None:
    distance = Distance(metric="wasserstein")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 33)).astype(np.float32)
    Y = rng.normal(size=(25, 33)).astype(np.float64)  # different dtype -> cast internally
    assert np.isfinite(distance(X, Y))
    assert distance.bootstrap(X, Y, n_bootstrap=10, random_state=0).variance >= 0
    explicit = Distance(metric="wasserstein", precision="float16")
    assert explicit(X, Y) == distance(X, Y)
    assert explicit.bootstrap(X, Y, n_bootstrap=5) == distance.bootstrap(X, Y, n_bootstrap=5)
    with pytest.raises(ValueError):  # empty input
        distance(X[:0], Y)
    with pytest.raises(ValueError):
        distance.bootstrap(X[:0], Y, n_bootstrap=5)


def test_contrast_self_distance_zero_and_no_split() -> None:
    rng = np.random.default_rng(9)
    n = 12
    emb = rng.normal(size=(n * 2, 5)).astype(np.float32)
    obs = pd.DataFrame({"treatment": pd.Categorical(["ctrl"] * n + ["drugA"] * n)}).rename(str)
    adata = AnnData(emb.copy(), obs=obs)
    adata.obsm["X_pca"] = emb.copy()
    distance = Distance(metric="wasserstein")
    contrasts = Distance.create_contrasts(adata, groupby="treatment", selected_group="ctrl")
    res = distance.contrast_distances(adata, contrasts=contrasts)
    assert len(res) == 1 and np.all(np.isfinite(res["wasserstein"].values))
    self_c = pd.DataFrame({"treatment": ["ctrl"], "reference": ["ctrl"]})
    res0 = distance.contrast_distances(adata, contrasts=self_c)
    assert res0["wasserstein"].iloc[0] == pytest.approx(0.0, abs=1e-7)


def test_float16_self_only_contrast_ignores_outlier() -> None:
    adata = _make_grouped_adata(n_groups=3)
    adata.obsm["X_pca"][-1, 0] = 1e8
    distance = Distance(metric="wasserstein", precision="float16")
    contrasts = pd.DataFrame({"group": ["g2", "g0"], "reference": ["g2", "g1"]})
    expected = distance.contrast_distances(adata, contrasts.iloc[1:])["wasserstein"].iloc[0]
    result = distance.contrast_distances(adata, contrasts)
    np.testing.assert_array_equal(result["wasserstein"], [0.0, expected])


@pytest.mark.parametrize("precision", ["auto", "float16"])
def test_contrast_distances_with_split_by(precision) -> None:
    rng = np.random.default_rng(9)
    n = 12
    emb = rng.normal(size=(n * 4, 5))
    emb[2 * n :] += 2**32
    obs = pd.DataFrame(
        {
            "treatment": pd.Categorical(["ctrl"] * n + ["drugA"] * n + ["ctrl"] * n + ["drugA"] * n),
            "celltype": pd.Categorical(["T"] * n * 2 + ["B"] * n * 2),
        }
    ).rename(str)
    adata = AnnData(emb.copy(), obs=obs)
    adata.obsm["X_pca"] = emb.copy()
    distance = Distance(metric="wasserstein", precision=precision)
    contrasts = Distance.create_contrasts(adata, groupby="treatment", selected_group="ctrl", split_by="celltype")
    res = distance.contrast_distances(adata, contrasts=contrasts)
    assert "wasserstein" in res.columns and len(res) == 2
    for celltype, value in zip(res["celltype"], res["wasserstein"], strict=True):
        cells = emb[obs["celltype"] == celltype]
        assert value == pytest.approx(distance(cells[:n], cells[n:]), rel=5e-4)


@pytest.mark.two_gpus
def test_distance_wasserstein_multi_gpu_pairwise_matches_single() -> None:
    """Splitting pairs across GPUs must give the same result as one GPU.

    Convergence is decided per pair, so results are independent of how pairs
    are split across devices; splitting may route a device across Tier 1 vs
    Tier 2, whose rounding differs slightly in the low bits (``rtol=1e-5``).
    """
    adata = _make_grouped_adata(n_groups=8, cells_per_group=40, n_features=10, seed=11)
    distance = Distance(metric="wasserstein")
    df1 = distance.pairwise(adata, groupby="group", multi_gpu=False)
    df2 = distance.pairwise(adata, groupby="group", multi_gpu=[0, 1])
    np.testing.assert_allclose(df2.values, df1.values, rtol=1e-5, atol=1e-5)


@pytest.mark.two_gpus
def test_distance_wasserstein_multi_gpu_onesided_matches_single() -> None:
    adata = _make_grouped_adata(n_groups=6, cells_per_group=40, n_features=8, seed=12)
    distance = Distance(metric="wasserstein")
    s1 = distance.onesided_distances(adata, groupby="group", selected_group="g0", multi_gpu=False)
    s2 = distance.onesided_distances(adata, groupby="group", selected_group="g0", multi_gpu=[0, 1])
    np.testing.assert_allclose(s2.values, s1.values, rtol=1e-5, atol=1e-5)


@pytest.mark.two_gpus
def test_distance_wasserstein_multi_gpu_contrast_matches_single() -> None:
    adata = _make_grouped_adata(n_groups=6, cells_per_group=30, n_features=6, seed=13)
    distance = Distance(metric="wasserstein")
    contrasts = Distance.create_contrasts(adata, groupby="group", selected_group="g0")
    r1 = distance.contrast_distances(adata, contrasts=contrasts, multi_gpu=False)
    r2 = distance.contrast_distances(adata, contrasts=contrasts, multi_gpu=[0, 1])
    np.testing.assert_allclose(r2["wasserstein"].values, r1["wasserstein"].values, rtol=1e-5, atol=1e-5)


@pytest.mark.two_gpus
def test_distance_wasserstein_multi_gpu_copies_outlive_their_consumers(
    monkeypatch,
) -> None:
    """Cross-device copies must stay alive until the GPU work using them is done.

    Releasing a peer copy while the scatter reading it is still queued can fault
    (``cudaErrorLaunchFailure``). Queue GPU work behind every copy, so a copy that
    is released too early is caught with its marker event still pending. The
    F-ordered embedding exercises the contiguity conversion before the copies.
    """
    copy_to_device = _multi_gpu._copy_to_device
    held, released = [], []

    def delayed_copy(array, destination):
        copied = copy_to_device(array, destination)
        if copied is not array:
            with cp.cuda.Device(destination):
                busy = cp.ones((4096, 4096), dtype=cp.float32)
                # Held: freeing device memory (cudaFree) would wait for the matmul.
                held.append((busy, busy @ busy))
                event = cp.cuda.Event(block=False, disable_timing=True)
                event.record()
            weakref.finalize(copied, lambda: released.append(event.done))
        return copied

    monkeypatch.setattr(_multi_gpu, "_copy_to_device", delayed_copy)
    monkeypatch.setattr(_wasserstein, "_copy_to_device", delayed_copy)
    adata = _make_grouped_adata(n_groups=8, cells_per_group=40, n_features=10, seed=11)
    adata.obsm["X_pca"] = np.asfortranarray(adata.obsm["X_pca"])
    distance = Distance(metric="wasserstein")
    df1 = distance.pairwise(adata, groupby="group", multi_gpu=False)
    df2 = distance.pairwise(adata, groupby="group", multi_gpu=[0, 1])
    assert released
    assert all(released)
    np.testing.assert_allclose(df2.values, df1.values, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(("dtype_name", "m0"), [("float32", 12_000), ("float64", 5_800)])
def test_tier1_dynamic_smem_accounts_for_static_smem(dtype_name: str, m0: int) -> None:
    """Fresh process launching Tier 1 with dyn_smem <= 48 KiB but dyn+static > 48 KiB."""
    code = f"""
import cupy as cp
import numpy as np
from rapids_singlecell._cuda import _sinkhorn_cuda as _sk
from rapids_singlecell.pertpy_gpu._metrics._sinkhorn import finalize, make_state, run_async
from rapids_singlecell.pertpy_gpu._metrics._wasserstein import _build_ragged_layout, _launch_build_cost

dtype = np.{dtype_name}
m0 = {m0}
sm_count, _, fg_smem_f32, fg_smem_f64 = _sk.device_limits(0)
fg_smem = fg_smem_f32 if dtype is np.float32 else fg_smem_f64
if (1 + m0) * np.dtype(dtype).itemsize > fg_smem:
    raise SystemExit(0)
n_pairs = max(sm_count // 2, 16)
rng = np.random.default_rng(0)
x0 = np.zeros((1, 4), dtype=dtype)
y0 = rng.normal(loc=2.0, size=(m0, 4)).astype(dtype)
emb = cp.asarray(np.vstack([x0, y0]))
offs = cp.asarray([0, 1, 1 + m0], dtype=cp.int32)
cidx = cp.arange(1 + m0, dtype=cp.int32)
rows_h = np.zeros(n_pairs, dtype=np.int64)
cols_h = np.ones(n_pairs, dtype=np.int64)
n_h = np.ones(n_pairs, dtype=np.int64)
m_h = np.ones(n_pairs, dtype=np.int64)
m_h[0] = m0
layout = _build_ragged_layout(offs, cidx, rows_h, cols_h, n_h=n_h, m_h=m_h)
cost = cp.empty(layout["total_cost"], dtype=dtype)
stream = cp.cuda.get_current_stream()
_launch_build_cost(emb, layout, cost, stream.ptr)
st = make_state(layout, cost, epsilon_scale=0.05)
run_async([{{"dev": 0, "stream": stream, "state": st}}], max_iter=50, tol=1e-4, check_every=10)
reg = finalize(st).get()
assert np.isfinite(reg[0]) and reg[0] > 0.0
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("m0", [300, 530])
def test_tier1_wide_m_matches_reference(dtype, m0: int) -> None:
    """Tier 1 with m > 256 exercises both register-cached (f32<=384) and uncached paths."""
    sm_count, _, _, _ = _sk.device_limits(0)
    n_pairs = max(sm_count // 2, 16)
    rng = np.random.default_rng(17)
    n0, d = 8, 6
    x0 = rng.normal(size=(n0, d)).astype(dtype)
    y0 = (rng.normal(size=(m0, d)) + 1.0).astype(dtype)
    xs = rng.normal(size=(16, d)).astype(dtype)
    ys = (rng.normal(size=(16, d)) + 1.0).astype(dtype)

    emb = cp.asarray(np.vstack([x0, y0, xs, ys]))
    offs = cp.asarray([0, n0, n0 + m0, n0 + m0 + 16, n0 + m0 + 32], dtype=cp.int32)
    cidx = cp.arange(n0 + m0 + 32, dtype=cp.int32)
    rows_h = np.full(n_pairs, 2, dtype=np.int64)
    cols_h = np.full(n_pairs, 3, dtype=np.int64)
    n_h = np.full(n_pairs, 16, dtype=np.int64)
    m_h = np.full(n_pairs, 16, dtype=np.int64)
    rows_h[0], cols_h[0], n_h[0], m_h[0] = 0, 1, n0, m0

    layout = _build_ragged_layout(offs, cidx, rows_h, cols_h, n_h=n_h, m_h=m_h)
    cost = cp.empty(layout["total_cost"], dtype=dtype)
    stream = cp.cuda.get_current_stream()
    _launch_build_cost(emb, layout, cost, stream.ptr)
    st = make_state(layout, cost, epsilon_scale=0.05)
    # max_iter <= BLOCK_FG_CHUNK_TARGET keeps the solve strictly inside Tier 1.
    run_async([{"dev": 0, "stream": stream, "state": st}], max_iter=400, tol=1e-4, check_every=20)
    assert bool(st["conv"].all().get())
    reg = finalize(st).get()
    x64, y64 = x0.astype(np.float64), y0.astype(np.float64)
    ref = _cpu_sinkhorn(x64, y64, eps=_auto_eps(x64, y64), tol=1e-7)
    np.testing.assert_allclose(float(reg[0]), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tier2_wide_g_tile_and_512_thread_f_row(dtype) -> None:
    """Tier 2 wide g-tile and 512-thread f-row kernels match the CPU reference."""
    sm_count, _, _, _ = _sk.device_limits(0)
    itemsize = np.dtype(dtype).itemsize
    n = min(65, max(sm_count - 1, 1))
    m = max(2049, sm_count * (64 if itemsize == 4 else 32))
    expected_g_tile = 32 if itemsize == 4 else 16
    *_, g_col_tile, f_row_threads = _build_compacted_schedule(
        np.array([0], dtype=np.int32),
        np.array([n], dtype=np.int32),
        np.array([m], dtype=np.int32),
        itemsize=itemsize,
        sm_count=sm_count,
    )
    assert g_col_tile == expected_g_tile
    assert f_row_threads == 512

    rng = np.random.default_rng(19)
    X = rng.normal(size=(n, 4)).astype(dtype)
    Y = (rng.normal(size=(m, 4)) + 1.0).astype(dtype)
    out, st = _ragged_solve([(X, Y)], max_iter=2000, tol=1e-5)
    assert bool(st["conv"].all().get())
    x64, y64 = X.astype(np.float64), Y.astype(np.float64)
    ref = _cpu_sinkhorn(x64, y64, eps=_auto_eps(x64, y64), tol=1e-7)
    np.testing.assert_allclose(float(out[0]), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(("dtype", "precision"), [(np.float32, "float64"), (np.float64, "float32")])
def test_pairwise_cost64_mixed_input_and_cost_dtypes(dtype, precision: str) -> None:
    """Exact 64-tile cost kernel with differing input and cost dtypes matches CPU reference."""
    cpg = 36
    adata = _make_grouped_adata(n_groups=3, cells_per_group=cpg, n_features=36, shift=1.0, seed=23, dtype=dtype)
    df = Distance(metric="wasserstein", precision=precision).pairwise(adata, "group")
    assert df.to_numpy().dtype == dtype
    X = np.asarray(adata.obsm["X_pca"], dtype=np.float64)
    for i in range(3):
        for j in range(i + 1, 3):
            Xi, Xj = X[i * cpg : (i + 1) * cpg], X[j * cpg : (j + 1) * cpg]
            ref = _cpu_sinkhorn(Xi, Xj, eps=_auto_eps(Xi, Xj))
            np.testing.assert_allclose(df.iloc[i, j], ref, rtol=1e-4, atol=1e-4)


def test_auto_eps_multiblock_deterministic_and_overflow_safe() -> None:
    """Multi-block auto_eps is bit-deterministic, cancellation-free, and overflow-safe."""
    rng = np.random.default_rng(42)
    # 1. Seeded bootstrap on 500-cell groups hits multi-block auto_eps (cost.size >= 2e6).
    dist = Distance(metric="wasserstein")
    for boot_dtype in (np.float32, np.float64):
        X = rng.normal(size=(500, 4)).astype(boot_dtype)
        Y = (rng.normal(size=(500, 4)) + 1.0).astype(boot_dtype)
        runs = [dist.bootstrap(X, Y, n_bootstrap=10, random_state=7) for _ in range(5)]
        for r in runs[1:]:
            assert r == runs[0]

    # 2. Multi-block float64 auto_eps (cost.size >= 2e6, B < 64) avoids cancellation and is deterministic.
    X64 = rng.normal(scale=1e-4, size=(1000, 4)).astype(np.float64)
    Y64 = (rng.normal(scale=1e-4, size=(2000, 4)) + 1e4).astype(np.float64)
    C64 = ((X64[:, None, :] - Y64[None, :, :]) ** 2).sum(-1)
    expected_eps64 = 0.05 * float(np.std(C64))
    _, st64_a = _ragged_solve([(X64, Y64)], max_iter=1)
    _, st64_b = _ragged_solve([(X64, Y64)], max_iter=1)
    assert float(st64_a["eps"][0]) == float(st64_b["eps"][0])
    np.testing.assert_allclose(float(st64_a["eps"][0]), expected_eps64, rtol=1e-6)

    # 3. Float32 large-magnitude costs promote to double before squaring (no Inf/NaN).
    X32 = np.zeros((1024, 1), dtype=np.float32)
    Y32 = np.concatenate([np.full((1024, 1), 1e10, dtype=np.float32), np.full((1024, 1), 2e10, dtype=np.float32)])
    val, st32 = _ragged_solve([(X32, Y32)], max_iter=200, tol=1e-4)
    np.testing.assert_allclose(float(st32["eps"][0]), 7.5e18, rtol=1e-5)
    assert np.isfinite(float(val[0])) and float(val[0]) > 0.0

    # 4. Per-pair reference subtraction gives exact std on 1e16 / 1e16 + 2 in both orders,
    #    and normalized Chan merge avoids d^2 overflow at 1.5e154 (single-block & multi-block).
    cost_off = cp.asarray([0], dtype=cp.int64)
    n_d = cp.asarray([1], dtype=cp.int32)
    eps_d = cp.empty(1, dtype=cp.float64)
    la_d = cp.empty(1, dtype=cp.float64)
    lb_d = cp.empty(1, dtype=cp.float64)
    conv_d = cp.empty(1, dtype=cp.int32)
    for blocks_per_pair in (1, 4):
        partials = cp.empty(3 * blocks_per_pair, dtype=cp.float64) if blocks_per_pair > 1 else None
        for reversed_order in (False, True):
            vals = np.concatenate([np.full(256, 1e16, dtype=np.float64), np.full(256, 1e16 + 2.0, dtype=np.float64)])
            if reversed_order:
                vals = vals[::-1].copy()
            _sk.auto_eps(
                cp.asarray(vals),
                cost_off,
                n_d,
                cp.asarray([512], dtype=cp.int32),
                0.05,
                1e-12,
                eps_d,
                la_d,
                lb_d,
                conv_d,
                partials=partials,
                blocks_per_pair=blocks_per_pair,
            )
            np.testing.assert_allclose(float(eps_d[0]), 0.05, rtol=1e-14, atol=0.0)

        _sk.auto_eps(
            cp.asarray([0.0, 1.5e154], dtype=cp.float64),
            cost_off,
            n_d,
            cp.asarray([2], dtype=cp.int32),
            0.05,
            1e-12,
            eps_d,
            la_d,
            lb_d,
            conv_d,
            partials=partials,
            blocks_per_pair=blocks_per_pair,
        )
        np.testing.assert_allclose(float(eps_d[0]), 3.75e152, rtol=1e-12)

    chan_dist = dist(
        np.array([[0.0]], dtype=np.float64),
        np.array([[0.0], [np.sqrt(1.5) * 1e77]], dtype=np.float64),
    )
    assert np.isfinite(chan_dist) and chan_dist > 0.0


def test_lse_no_finite_cutoff_and_infinite_input_nonfinite() -> None:
    """LSE uses -inf (not -1e30) and non-finite inputs never converge to a finite distance."""
    dist = Distance(metric="wasserstein")
    X = np.array([[0.0]], dtype=np.float32)
    Y = np.array([[1.25 * (2**30)]], dtype=np.float32)
    expected = float(np.float64(1.25 * (2**30)) ** 2)
    np.testing.assert_allclose(dist(X, Y), expected, rtol=1e-5)

    for dtype in (np.float32, np.float64):
        for inf_val in (np.inf, -np.inf):
            A = np.array([[inf_val, 0.0], [1.0, 2.0]], dtype=dtype)
            B = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=dtype)
            assert not np.isfinite(dist(A, B))


def test_contrast_distances_packs_selected_rows_before_transfer(cupy_pool) -> None:
    """contrast_distances slices only active rows before H2D transfer / float64 cast."""
    rng = np.random.default_rng(11)
    n_total = 25_000
    emb = rng.normal(size=(n_total, 40)).astype(np.float32)
    labels = ["g0"] * 10 + ["g1"] * 10 + ["bg"] * (n_total - 20)
    obs = pd.DataFrame({"group": pd.Categorical(labels)}).rename(str)
    adata = AnnData(np.zeros((n_total, 1), dtype=np.float32), obs=obs)
    adata.obsm["X_pca"] = emb
    contrasts = pd.DataFrame({"group": ["g1"], "reference": ["g0"]})

    cupy_pool.set_limit(size=10 << 20)
    res = Distance(metric="wasserstein", precision="float64").contrast_distances(adata, contrasts)
    assert np.isfinite(res["wasserstein"].iloc[0]) and res["wasserstein"].iloc[0] > 0.0


@pytest.mark.two_gpus
def test_mixed_device_inputs_malloc_async() -> None:
    """Mixed-device X/Y inputs route through X_to_GPU and work under malloc_async."""
    code = """
import cupy as cp
import numpy as np
from rapids_singlecell.pertpy_gpu import Distance

cp.cuda.set_allocator(cp.cuda.malloc_async)
with cp.cuda.Device(0):
    X = cp.zeros((4, 3), dtype=cp.float32)
with cp.cuda.Device(1):
    Y = cp.full((4, 3), np.sqrt(35.0 / 3.0), dtype=cp.float32)
with cp.cuda.Device(0):
    val = Distance(metric="wasserstein")(X, Y)
np.testing.assert_allclose(val, 35.0, rtol=1e-4)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_solve_pairs_reuses_preallocated_cost_buf_under_memory_limit(monkeypatch, cupy_pool) -> None:
    """Pre-allocating cost_bufs to planned max round avoids holding two buffers on growth."""
    monkeypatch.setattr(_wasserstein, "COST_BUDGET_BYTES", 800 * 800 * 4)
    rng = np.random.default_rng(12)
    sizes = [600, 600, 800, 800]
    emb = cp.asarray(rng.normal(size=(sum(sizes), 4)).astype(np.float32))
    offs = cp.asarray(np.cumsum([0, *sizes]), dtype=cp.int32)
    cidx = cp.arange(sum(sizes), dtype=cp.int32)
    wm = WassersteinMetric()

    cupy_pool.set_limit(size=int(3.5 * (1 << 20)))
    out = wm._solve_pairs(emb, offs, cidx, [0, 2], [1, 3], device_ids=[0])
    res = out.get()
    assert res.shape == (2,) and np.all(np.isfinite(res)) and np.all(res > 0.0)


def test_non_native_byte_order_float64() -> None:
    """Big-endian >f8 embeddings preserve float64 output in pairwise and contrast_distances."""
    emb = np.array([[0.0, 0.0], [0.0, 0.0], [1e40, 0.0], [1e40, 0.0]], dtype=">f8")
    obs = pd.DataFrame({"group": pd.Categorical(["g0", "g0", "g1", "g1"])}).rename(str)
    adata = AnnData(np.zeros((4, 1), dtype=np.float32), obs=obs)
    adata.obsm["X_pca"] = emb
    dist = Distance(metric="wasserstein")

    pw = dist.pairwise(adata, "group")
    assert pw.to_numpy().dtype == np.float64
    assert np.isfinite(pw.loc["g0", "g1"])
    np.testing.assert_allclose(pw.loc["g0", "g1"], 1e80, rtol=1e-6)

    contrasts = pd.DataFrame({"group": ["g1"], "reference": ["g0"]})
    cd = dist.contrast_distances(adata, contrasts)
    assert cd["wasserstein"].dtype == np.float64
    assert np.isfinite(cd["wasserstein"].iloc[0])
    np.testing.assert_allclose(cd["wasserstein"].iloc[0], 1e80, rtol=1e-6)


@pytest.mark.two_gpus
def test_remote_gpu_obsm_multi_gpu_malloc_async() -> None:
    """Remote GPU .obsm slices on its owner device and works under malloc_async."""
    code = """
import cupy as cp
import numpy as np
import pandas as pd
from anndata import AnnData
from rapids_singlecell.pertpy_gpu import Distance

cp.cuda.set_allocator(cp.cuda.malloc_async)
rng = np.random.default_rng(0)
X_host = rng.normal(size=(60, 8)).astype(np.float32)
with cp.cuda.Device(1):
    X_gpu1 = cp.asarray(X_host)
obs = pd.DataFrame({"group": pd.Categorical(["g0"] * 20 + ["g1"] * 20 + ["g2"] * 20)}).rename(str)
adata = AnnData(np.zeros((60, 1), dtype=np.float32), obs=obs)
adata.obsm["X_pca"] = X_gpu1

with cp.cuda.Device(0):
    dist = Distance(metric="wasserstein")
    pw = dist.pairwise(adata, "group", multi_gpu=[1])
    os_filt = dist.onesided_distances(adata, "group", "g0", groups=["g1"], multi_gpu=[1])
assert np.all(np.isfinite(pw.values))
assert np.all(np.isfinite(os_filt.values))
np.testing.assert_allclose(os_filt.loc["g1"], pw.loc["g0", "g1"], rtol=1e-5)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_contrast_distances_reuses_full_gpu_embedding(cupy_pool) -> None:
    """Full-selection GPU contrasts reuse the embedding without duplicating it."""
    cupy_pool.set_limit(size=24 << 20)
    emb = cp.zeros((8192, 512), dtype=cp.float32)
    emb[0, 0] = 4.0
    obs = pd.DataFrame({"group": pd.Categorical(["g0"] + ["g1"] * 8191)}).rename(str)
    adata = AnnData(np.zeros((8192, 1), dtype=np.float32), obs=obs)
    adata.obsm["X_pca"] = emb
    contrasts = pd.DataFrame({"group": ["g1"], "reference": ["g0"]})

    dist = Distance(metric="wasserstein")
    res = dist.contrast_distances(adata, contrasts, multi_gpu=False)
    pw = dist.pairwise(adata, "group", multi_gpu=False)
    np.testing.assert_allclose(res["wasserstein"].iloc[0], 16.0, rtol=1e-5)
    np.testing.assert_allclose(res["wasserstein"].iloc[0], pw.loc["g0", "g1"], rtol=1e-5)


def test_two_array_mixed_dtype_local_gpu_memory_limit(cupy_pool) -> None:
    """Mixed-dtype local GPU arrays cast directly into the concatenated buffer."""
    X = cp.zeros((2, 200_000), dtype=cp.float32)
    Y = cp.ones((2, 200_000), dtype=cp.float64)
    cupy_pool.set_limit(size=12 << 20)
    val = Distance(metric="wasserstein")(X, Y)
    np.testing.assert_allclose(val, 200_000.0, rtol=1e-5)


def test_solve_pairs_releases_layout_between_rounds(monkeypatch, cupy_pool) -> None:
    """Each round releases its ragged layout before the next round allocates."""
    monkeypatch.setattr(_wasserstein, "COST_BUDGET_BYTES", 94 * 4096 * 4)
    cupy_pool.set_limit(size=5_100_000)
    n_sing, n_big = 188, 4096
    rng = np.random.default_rng(0)
    emb = cp.asarray(rng.normal(size=(n_sing + n_big, 4)).astype(np.float32))
    offs = cp.asarray([*range(n_sing), n_sing, n_sing + n_big], dtype=cp.int32)
    cidx = cp.arange(n_sing + n_big, dtype=cp.int32)
    out = WassersteinMetric()._solve_pairs(emb, offs, cidx, list(range(n_sing)), [n_sing] * n_sing, device_ids=[0])
    res = out.get()
    assert res.shape == (n_sing,)
    assert np.all(np.isfinite(res)) and np.all(res > 0.0)


@pytest.mark.parametrize(
    ("dtype", "coord", "expected", "rtol"),
    [
        (np.float32, 1e14, 1e28, 1e-5),
        (np.float64, 1e150, 1e300, 1e-12),
        (np.float64, 1e154, 1e308, 1e-12),
    ],
)
@pytest.mark.parametrize("shape", [(1, 1), (1, 2), (2, 2)])
def test_constant_large_costs_converge(
    dtype, coord: float, expected: float, rtol: float, shape: tuple[int, int]
) -> None:
    """Large constant finite costs scale the auto-eps floor and finalize without overflow."""
    n_x, n_y = shape
    X = np.zeros((n_x, 1), dtype=dtype)
    Y = np.full((n_y, 1), coord, dtype=dtype)
    out, st = _ragged_solve([(X, Y)], max_iter=200, tol=1e-4)
    assert bool(st["conv"].all().get())
    val = float(out[0])
    assert np.isfinite(val)
    np.testing.assert_allclose(val, expected, rtol=rtol)


@pytest.mark.two_gpus
def test_remote_gpu_producer_stream_ordering_malloc_async() -> None:
    """Private solver stream waits for pending producer writes on embedding's device."""
    code = """
import cupy as cp
import numpy as np
import pandas as pd
from anndata import AnnData
from rapids_singlecell.pertpy_gpu import Distance

cp.cuda.set_allocator(cp.cuda.malloc_async)
with cp.cuda.Device(1):
    X_gpu1 = cp.zeros((4, 1), dtype=cp.float32)
    X_gpu1[2:, 0] = 1.0
    busy = cp.ones((4096, 4096), dtype=cp.float32)
    scratch = cp.empty_like(busy)
    cp.matmul(busy, busy, out=scratch)
    cp.cuda.get_current_stream().synchronize()
obs = pd.DataFrame({"group": pd.Categorical(["g0", "g0", "g1", "g1"])}).rename(str)
adata = AnnData(np.zeros((4, 1), dtype=np.float32), obs=obs)
adata.obsm["X_pca"] = X_gpu1

with cp.cuda.Device(0):
    dist = Distance(metric="wasserstein")
    pw_warm = dist.pairwise(adata, "group", multi_gpu=[1])
    np.testing.assert_allclose(pw_warm.loc["g0", "g1"], 1.0, rtol=1e-5)
    with cp.cuda.Device(1):
        for _ in range(32):
            cp.matmul(busy, busy, out=scratch)
        X_gpu1[2:, 0] = 4.0
        prod_ev = cp.cuda.Event(disable_timing=True)
        prod_ev.record(cp.cuda.get_current_stream())
    assert not prod_ev.done
    pw = dist.pairwise(adata, "group", multi_gpu=[1])
np.testing.assert_allclose(pw.loc["g0", "g1"], 16.0, rtol=1e-5)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_float16_contrast_alternating_rows_cupy_matches_numpy() -> None:
    """Full-selection GPU FP16 contrast samples in flat_cell_idx order, matching NumPy."""
    rng = np.random.default_rng(0)
    n = 512
    emb = np.empty((n, 1), dtype=np.float32)
    emb[0::2, 0] = rng.uniform(-1.0, 1.0, size=n // 2)
    emb[1::2, 0] = rng.choice([-1000.0, 1000.0], size=n // 2)
    obs = pd.DataFrame({"group": pd.Categorical(["A" if i % 2 == 0 else "B" for i in range(n)])}).rename(str)
    contrasts = pd.DataFrame({"group": ["B"], "reference": ["A"]})
    dist = Distance(metric="wasserstein", precision="float16")

    adata_np = AnnData(np.zeros((n, 1), dtype=np.float32), obs=obs)
    adata_np.obsm["X_pca"] = emb
    res_np = dist.contrast_distances(adata_np, contrasts, multi_gpu=False)

    adata_cp = AnnData(np.zeros((n, 1), dtype=np.float32), obs=obs)
    adata_cp.obsm["X_pca"] = cp.asarray(emb)
    res_cp = dist.contrast_distances(adata_cp, contrasts, multi_gpu=False)

    np.testing.assert_allclose(res_cp["wasserstein"].iloc[0], res_np["wasserstein"].iloc[0], rtol=1e-6)


@pytest.mark.parametrize("blocks_per_pair", [1, 4])
def test_auto_eps_outlier_first_invariance(blocks_per_pair: int) -> None:
    """Outlier at index 0 gives the same auto_eps as at index 1 on long shifted sums."""
    n_elem = 4_194_304
    const_val = 1.10175
    expected_eps = 0.05 * const_val * np.sqrt(n_elem - 1) / n_elem
    cost_off = cp.asarray([0], dtype=cp.int64)
    n_d = cp.asarray([1], dtype=cp.int32)
    m_d = cp.asarray([n_elem], dtype=cp.int32)
    eps_d = cp.empty(1, dtype=cp.float64)
    la_d = cp.empty(1, dtype=cp.float64)
    lb_d = cp.empty(1, dtype=cp.float64)
    conv_d = cp.empty(1, dtype=cp.int32)
    partials = cp.empty(3 * blocks_per_pair, dtype=cp.float64) if blocks_per_pair > 1 else None

    results = []
    for zero_pos in (0, 1):
        c = cp.full(n_elem, const_val, dtype=cp.float64)
        c[zero_pos] = 0.0
        _sk.auto_eps(
            c,
            cost_off,
            n_d,
            m_d,
            0.05,
            1e-12,
            eps_d,
            la_d,
            lb_d,
            conv_d,
            partials=partials,
            blocks_per_pair=blocks_per_pair,
        )
        results.append(float(eps_d[0]))
    np.testing.assert_allclose(results[0], expected_eps, rtol=1e-8)
    np.testing.assert_allclose(results[1], expected_eps, rtol=1e-8)


@pytest.mark.parametrize(
    ("y_coords", "expected_eps", "expected_dist"),
    [
        ([0.0] * 31 + [2e77], 0.05 * 4e154 * np.sqrt(31.0) / 32.0, 1.25e153),
        ([0.0, 1e100], 2.5e198, 5e199),
    ],
)
def test_auto_eps_scaled_std_avoids_intermediate_var_overflow(
    y_coords: list[float], expected_eps: float, expected_dist: float
) -> None:
    """Scaled-std Welford summaries keep intermediate variances finite through 1e200."""
    X = np.array([[0.0]], dtype=np.float64)
    Y = np.array([[v] for v in y_coords], dtype=np.float64)
    costs = cp.asarray([v * v for v in y_coords], dtype=cp.float64)
    cost_off = cp.asarray([0], dtype=cp.int64)
    n_d = cp.asarray([1], dtype=cp.int32)
    m_d = cp.asarray([len(y_coords)], dtype=cp.int32)
    eps_d = cp.empty(1, dtype=cp.float64)
    la_d = cp.empty(1, dtype=cp.float64)
    lb_d = cp.empty(1, dtype=cp.float64)
    conv_d = cp.empty(1, dtype=cp.int32)
    for blocks_per_pair in (1, 4):
        partials = cp.empty(3 * blocks_per_pair, dtype=cp.float64) if blocks_per_pair > 1 else None
        _sk.auto_eps(
            costs,
            cost_off,
            n_d,
            m_d,
            0.05,
            1e-12,
            eps_d,
            la_d,
            lb_d,
            conv_d,
            partials=partials,
            blocks_per_pair=blocks_per_pair,
        )
        np.testing.assert_allclose(float(eps_d[0]), expected_eps, rtol=1e-12)

    out, st = _ragged_solve([(X, Y)], max_iter=200, tol=1e-4)
    assert bool(st["conv"].all().get())
    np.testing.assert_allclose(float(out[0]), expected_dist, rtol=1e-10)


@pytest.mark.parametrize("n_rows", [2, 128])
@pytest.mark.parametrize("tier1", [False, True])
def test_lse_preserves_neg_inf_identity_fixed_small_eps(tier1: bool, n_rows: int) -> None:
    """Fixed small eps with -inf off-diagonal terms converges cleanly in Tier 1 & Tier 2."""
    n_pairs = max(96, _sk.device_limits(0)[0] // 2) if tier1 else 1
    x = np.tile(np.array([[0.0], [1e15]], dtype=np.float32), (n_rows // 2, 1))
    out, st = _ragged_solve([(x, x)] * n_pairs, eps=1e-12, max_iter=200, tol=1e-4)
    assert bool(st["conv"].all().get())
    np.testing.assert_allclose(out.get(), np.log(2.0) * 1e-12, rtol=1e-4)


@pytest.mark.parametrize("blocks_per_pair", [1, 4])
def test_auto_eps_compensated_partial_mean_center(blocks_per_pair: int) -> None:
    """Compensated second pass uses the rounded ref2 center so cross-warp merges stay exact."""
    stripe = 256 * blocks_per_pair
    i = np.arange(2**20 * blocks_per_pair)
    d = np.where((i % 256 >= 128) & ((i // stripe) % 2 == 1), 2050.0, 2048.0)
    d[0] = 0.0
    costs = cp.asarray(1e16 + d, dtype=cp.float64)
    expected_eps = 0.05 * float(np.std(d))
    cost_off = cp.asarray([0], dtype=cp.int64)
    n_d = cp.asarray([1], dtype=cp.int32)
    m_d = cp.asarray([len(d)], dtype=cp.int32)
    eps_d = cp.empty(1, dtype=cp.float64)
    la_d = cp.empty(1, dtype=cp.float64)
    lb_d = cp.empty(1, dtype=cp.float64)
    conv_d = cp.empty(1, dtype=cp.int32)
    partials = cp.empty(3 * blocks_per_pair, dtype=cp.float64) if blocks_per_pair > 1 else None
    _sk.auto_eps(
        costs,
        cost_off,
        n_d,
        m_d,
        0.05,
        1e-12,
        eps_d,
        la_d,
        lb_d,
        conv_d,
        partials=partials,
        blocks_per_pair=blocks_per_pair,
    )
    np.testing.assert_allclose(float(eps_d[0]), expected_eps, rtol=1e-10)


@pytest.mark.parametrize("blocks_per_pair", [1, 4])
@pytest.mark.parametrize("delta", [1.6e-5, 3.4e-5, 0.0025])
def test_auto_eps_scaled_fallback_cancellation(blocks_per_pair: int, delta: float) -> None:
    """Scaled overflow fallback runs a centered second pass to avoid variance cancellation."""
    stripe = 256 * blocks_per_pair
    n_elem = 1024 * stripe
    high = 1.10175e200
    idx = np.arange(n_elem)
    base = np.where((idx // stripe) % 2 == 0, high, high * (1.0 - delta))
    scaled = base / high
    scaled[0] = 0.0
    expected_eps = 0.05 * high * float(np.std(scaled))
    cost_off = cp.asarray([0], dtype=cp.int64)
    n_d = cp.asarray([1], dtype=cp.int32)
    m_d = cp.asarray([n_elem], dtype=cp.int32)
    eps_d = cp.empty(1, dtype=cp.float64)
    la_d = cp.empty(1, dtype=cp.float64)
    lb_d = cp.empty(1, dtype=cp.float64)
    conv_d = cp.empty(1, dtype=cp.int32)
    partials = cp.empty(3 * blocks_per_pair, dtype=cp.float64) if blocks_per_pair > 1 else None

    for zero_pos in (0, 1):
        arr = base.copy()
        arr[zero_pos] = 0.0
        c = cp.asarray(arr, dtype=cp.float64)
        _sk.auto_eps(
            c,
            cost_off,
            n_d,
            m_d,
            0.05,
            1e-12,
            eps_d,
            la_d,
            lb_d,
            conv_d,
            partials=partials,
            blocks_per_pair=blocks_per_pair,
        )
        np.testing.assert_allclose(float(eps_d[0]), expected_eps, rtol=1e-10)


def test_two_array_mixed_host_gpu_dtype_memory_limit(cupy_pool) -> None:
    """Host float32 + GPU float64 uploads without an extra float64 staging buffer."""
    X = np.zeros((1, 200_000), dtype=np.float32)
    Y = cp.ones((1, 200_000), dtype=cp.float64)
    cupy_pool.set_limit(size=6_000_000)
    val = Distance(metric="wasserstein")(X, Y)
    np.testing.assert_allclose(val, 200_000.0, rtol=1e-5)


def test_two_array_longdouble() -> None:
    """NumPy longdouble inputs cast on host before GPU upload."""
    X = np.zeros((2, 2), dtype=np.longdouble)
    Y = np.ones((2, 2), dtype=np.longdouble)
    val = Distance(metric="wasserstein")(X, Y)
    np.testing.assert_allclose(val, 2.0, rtol=1e-5)

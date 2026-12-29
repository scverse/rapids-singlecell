from __future__ import annotations

import inspect
from pathlib import Path

import cupy as cp
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData, read_h5ad
from cupyx.scipy import sparse as sparse_gpu
from scipy import sparse

from rapids_singlecell.gr import (
    calculate_niche,
    calculate_niche_cellcharter,
    calculate_niche_neighborhood,
    calculate_niche_utag,
)
from rapids_singlecell.squidpy_gpu._niche import (
    _neighborhood_profile,
    _utag_embedding,
    _utag_features,
)

DATA = Path(__file__).parent / "_data" / "dummy.h5ad"
SPATIAL_CONNECTIVITIES_KEY = "spatial_connectivities"
GROUPS = "cluster"

pytestmark = pytest.mark.filterwarnings("ignore:The function calculate_niche is deprecated:FutureWarning")


@pytest.fixture
def adata():
    a = read_h5ad(DATA)
    # _neighborhood_profile uses pd.Categorical on this column
    a.obs[GROUPS] = pd.Categorical(a.obs[GROUPS])
    return a


# -- semantic tests adapted from squidpy/tests/graph/test_niche.py (BSD-3) --


def test_niche_calc_nhood(adata):
    """Adapted from squidpy: profile shape, normalization, min_niche_size labels."""
    calculate_niche(
        adata,
        flavor="neighborhood",
        groups=GROUPS,
        n_neighbors=10,
        resolutions=[0.1],
        min_niche_size=20,
    )
    niches = adata.obs["nhood_niche_res=0.1"]

    # no NaNs, more cells in real niches than in 'not_a_niche'
    assert niches.isna().sum() == 0
    assert len(niches[niches != "not_a_niche"]) > len(niches[niches == "not_a_niche"])
    for label in niches.unique():
        if label != "not_a_niche":
            assert (niches == label).sum() >= 20

    # profile shape
    n_cats = len(adata.obs[GROUPS].cat.categories)
    rel = cp.asnumpy(
        _neighborhood_profile(
            adata,
            groups=GROUPS,
            distance=1,
            weights=None,
            abs_nhood=False,
            key=SPATIAL_CONNECTIVITIES_KEY,
        )
    )
    abs_ = cp.asnumpy(
        _neighborhood_profile(
            adata,
            groups=GROUPS,
            distance=1,
            weights=None,
            abs_nhood=True,
            key=SPATIAL_CONNECTIVITIES_KEY,
        )
    )
    assert rel.shape == (adata.n_obs, n_cats)
    assert abs_.shape == rel.shape

    # relative profile: each row sums to 1 when the cell has neighbors (all do here),
    # so total sum == n_obs and the per-row max sum is 1.
    np.testing.assert_allclose(rel.sum(axis=1).sum(), adata.n_obs, atol=1e-4)
    assert rel.sum(axis=1).max() == pytest.approx(1.0, abs=1e-5)

    # absolute profile: per-row sum equals that cell's degree in the spatial graph
    deg = np.asarray((adata.obsp[SPATIAL_CONNECTIVITIES_KEY] != 0).sum(axis=1)).ravel()
    np.testing.assert_array_equal(abs_.sum(axis=1).astype(int), deg)


def test_niche_calc_utag(adata):
    """Adapted from squidpy: utag output shape, sparsity, sensitivity to graph."""
    calculate_niche(adata, flavor="utag", n_neighbors=10, resolutions=[0.1, 1.0])

    niches_high = adata.obs["utag_niche_res=1.0"]
    niches_low = adata.obs["utag_niche_res=0.1"]
    assert niches_high.isna().sum() == 0
    # higher resolution → strictly more (or at least as many) clusters
    assert niches_high.nunique() >= niches_low.nunique()

    # output shape matches X (returns cupy.ndarray for dense X)
    feat = _utag_features(adata, SPATIAL_CONNECTIVITIES_KEY)
    assert feat.shape == adata.X.shape

    # sparsity preserved when input X is sparse (returns cupyx sparse)
    a_sparse = adata.copy()
    a_sparse.X = sparse.csr_matrix(adata.X)
    feat_sparse = _utag_features(a_sparse, SPATIAL_CONNECTIVITIES_KEY)
    assert sparse_gpu.issparse(feat_sparse)
    assert feat_sparse.shape == adata.X.shape

    # different spatial graph structure → different feature matrix
    # (uniform value scaling is invisible after row-normalization, so we drop edges)
    a2 = adata.copy()
    G = a2.obsp[SPATIAL_CONNECTIVITIES_KEY].tolil()
    G[0, :] = 0
    G[1, :] = 0
    G = G.tocsr()
    G.eliminate_zeros()
    a2.obsp[SPATIAL_CONNECTIVITIES_KEY] = G
    feat2 = _utag_features(a2, SPATIAL_CONNECTIVITIES_KEY)
    assert not cp.allclose(feat, feat2)


# -- additional rsc-specific tests --


@pytest.mark.parametrize("groups", ["abcabca", "aaabbbbaaacccc"])
def test_nhood_constant_profile_columns(groups):
    # Every cell sees 3/7 of group a. In the two-block case, only b and c vary.
    a = AnnData(np.ones((len(groups), 1), dtype="f"))
    a.obs[GROUPS] = pd.Categorical(list(groups))
    block = sparse.csr_matrix(np.ones((7, 7), dtype="f"))
    a.obsp[SPATIAL_CONNECTIVITIES_KEY] = sparse.block_diag([block] * (len(groups) // 7), format="csr")
    calculate_niche_neighborhood(a, groups=GROUPS, n_neighbors=7, resolutions=0.5)
    labels = a.obs["nhood_niche_res=0.5"]
    np.testing.assert_array_equal(labels == labels.iloc[0], np.arange(len(groups)) < 7)


@pytest.mark.parametrize("abs_nhood", [False, True])
def test_nhood_identical_unscaled_profiles(abs_nhood):
    n = 31
    a = AnnData(np.ones((n, 1), dtype="f"))
    a.obs[GROUPS] = pd.Categorical(np.arange(n) % 3)
    a.obsp[SPATIAL_CONNECTIVITIES_KEY] = sparse.csr_matrix(np.ones((n, n), dtype="f"))
    calculate_niche_neighborhood(
        a, groups=GROUPS, n_neighbors=3, scale=False, abs_nhood=abs_nhood, resolutions=[0.5, 2.5]
    )
    for res in [0.5, 2.5]:
        assert (a.obs[f"nhood_niche_res={res}"] == "0").all()


def _split_entry(x):
    """Store the value at (0, 1) as two equal entries in a fully populated CSR."""
    rows, cols = x.shape
    data = np.insert(x.ravel(), 1, x[0, 1])
    data[1:3] /= 2
    indices = np.insert(np.tile(np.arange(cols), rows), 1, 1)
    indptr = np.arange(rows + 1) * cols
    indptr[1:] += 1
    return sparse.csr_matrix((data, indices, indptr), shape=x.shape)


@pytest.mark.parametrize("csc", [sparse.csc_matrix, sparse.csc_array, sparse_gpu.csc_matrix])
def test_utag_boolean_csc_graph(csc):
    a = AnnData(np.array([[1, 2], [3, 4], [7, 8]], dtype="f"))
    graph = sparse.csc_matrix([[0, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=bool)
    a.obsp[SPATIAL_CONNECTIVITIES_KEY] = csc(graph)
    features = _utag_features(a, SPATIAL_CONNECTIVITIES_KEY)
    np.testing.assert_array_equal(features.get(), [[5, 6], [1, 2], [1, 2]])


@pytest.mark.parametrize("as_sparse", [False, True])
@pytest.mark.parametrize("graph_kind", ["proportional", "explicit_zero", "weighted", "duplicate"])
def test_utag_equivalent_neighborhoods(as_sparse, graph_kind):
    n = 31
    x = np.random.default_rng(42).poisson(1.0, (n, 24)).astype("f")
    a = AnnData(sparse.csr_matrix(x) if as_sparse else x)
    weights = np.ones((n, n), dtype="f")
    if graph_kind == "explicit_zero":
        weights[:, ::2] = 0
        weights[0, 0] = 1  # Reserve a slot for a single explicit zero.
    else:
        weights *= np.arange(1, n + 1)[:, None]
        if graph_kind == "weighted":
            weights *= np.arange(1, n + 1)
    graph = _split_entry(weights) if graph_kind == "duplicate" else sparse.csr_matrix(weights)
    if graph_kind == "explicit_zero":
        graph.data[0] = 0
    a.obsp[SPATIAL_CONNECTIVITIES_KEY] = graph
    calculate_niche_utag(a, n_neighbors=3, resolutions=[0.5, 2.0])
    for res in [0.5, 2.0]:
        assert (a.obs[f"utag_niche_res={res}"] == "0").all()
    if graph_kind == "duplicate":
        assert graph.nnz == n * n + 1

    # A small weight change inside the matrix breaks proportionality.
    graph[3, 1] += 1e-4
    assert cp.any(_utag_embedding(a, key=SPATIAL_CONNECTIVITIES_KEY))


@pytest.mark.parametrize("layout", ["dense", "csr", "duplicate_csc"])
def test_utag_identical_expression(layout):
    # Different neighborhoods give the same weighted mean, even at the
    # ends of the line where cells have fewer neighbors.
    n = 31
    x = np.tile(np.linspace(0.5, 2.5, 60, dtype="f"), (n, 1))
    graph = sparse.diags([1] * 4, [-2, -1, 1, 2], shape=(n, n), dtype="f", format="csr")
    if layout == "csr":
        x = sparse.csr_matrix(x)
    elif layout == "duplicate_csc":
        x = sparse_gpu.csc_matrix(_split_entry(x).tocsc())
    a = AnnData(x)
    a.obsp[SPATIAL_CONNECTIVITIES_KEY] = graph
    calculate_niche_utag(a, n_neighbors=3, resolutions=2.0)
    assert a.obs["utag_niche_res=2.0"].nunique() == 1
    if layout == "duplicate_csc":
        assert a.X.nnz == n * a.n_vars + 1

    # An isolated cell still differs, and small genuine differences must survive.
    a.obsp[SPATIAL_CONNECTIVITIES_KEY] = sparse.block_diag([graph[:-1, :-1], sparse.csr_matrix((1, 1))], format="csr")
    assert cp.any(_utag_embedding(a, key=SPATIAL_CONNECTIVITIES_KEY))
    a.obsp[SPATIAL_CONNECTIVITIES_KEY] = graph
    a.X[5, 0] += 1e-4
    assert cp.any(_utag_embedding(a, key=SPATIAL_CONNECTIVITIES_KEY))


def test_utag_identical_neighborhoods_per_library():
    sizes = [4, 16, 31]
    rng = np.random.default_rng(42)
    a = AnnData(sparse.csr_matrix(np.log1p(rng.poisson(2, (sum(sizes), 60))).astype("f")))
    libs = np.repeat(["a", "b", "c"], sizes)
    a.obs["lib"] = pd.Categorical(libs)
    graphs = [np.ones((n, n), dtype="f") for n in sizes]
    # All cells can share just a subset of the library, or list the same
    # neighbors in different orders.
    graphs[1][:, 1::2] = 0
    graph = sparse.block_diag(list(map(sparse.csr_matrix, graphs)), format="csr")
    n = sizes[-1]
    for row in graph.indices[-n * n :].reshape(n, n):
        rng.shuffle(row)
    graph.has_sorted_indices = False
    a.obsp[SPATIAL_CONNECTIVITIES_KEY] = graph
    calculate_niche_utag(a, library_key="lib", n_neighbors=3, resolutions=[0.5, 2.0])
    for res in [0.5, 2.0]:
        labels = a.obs[f"utag_niche_res={res}"]
        np.testing.assert_array_equal(labels, [f"lib={lib}_0" for lib in libs])


def test_utag_large_mean_respects_rank():
    # A large offset can leave enough centering noise for Lanczos to
    # restart in the null space and count a leading direction twice.
    n = 600
    x = np.zeros((n, 180), dtype=np.float32)
    x[:, :49] = np.random.default_rng(42).normal(100, 1, (n, 49))
    a = AnnData(sparse.csr_matrix(x))
    cols = (np.arange(n)[:, None] + np.arange(15)) % n
    a.obsp[SPATIAL_CONNECTIVITIES_KEY] = sparse.csr_matrix(
        (np.ones(cols.size, dtype="f"), (np.repeat(np.arange(n), 15), cols.ravel())), shape=(n, n)
    )
    scores = _utag_embedding(a, key=SPATIAL_CONNECTIVITIES_KEY)
    norms = cp.linalg.norm(scores, axis=0)
    assert norms.shape == (50,)
    assert norms[-2] > 1
    assert norms[-1] < 1e-3


@pytest.mark.parametrize("as_sparse", [False, True])
@pytest.mark.parametrize("n_genes", [1, 8])
def test_utag_rank_one_scores(n_genes, as_sparse):
    # The implicit operator has just one nonzero singular value.
    x = np.arange(16, dtype="f")[:, None] * np.arange(1, n_genes + 1, dtype="f")
    a = AnnData(sparse.csr_matrix(x) if as_sparse else x)
    # A complete graph still carries signal if its weights differ by row.
    graph = np.ones((len(x), len(x)), dtype="f") + len(x) * np.eye(len(x), dtype="f")
    a.obsp[SPATIAL_CONNECTIVITIES_KEY] = sparse.csr_matrix(graph)
    scores = _utag_embedding(a, key=SPATIAL_CONNECTIVITIES_KEY).get()
    assert scores.shape == (len(x), max(1, n_genes - 1))
    np.testing.assert_allclose(np.abs(scores[:, 0]), np.linalg.norm(x - x.mean(axis=0), axis=1) / 2, rtol=2e-5)
    np.testing.assert_allclose(scores[:, 1:], 0, atol=5e-5)


@pytest.mark.parametrize("flavor", ["neighborhood", "utag"])
def test_basic_runs_inplace(adata, flavor):
    kw = {"groups": GROUPS} if flavor == "neighborhood" else {}
    out = calculate_niche(adata, flavor=flavor, n_neighbors=10, resolutions=0.5, **kw)
    assert out is None
    prefix = "nhood_niche" if flavor == "neighborhood" else "utag_niche"
    col = f"{prefix}_res=0.5"
    assert col in adata.obs.columns
    assert isinstance(adata.obs[col].dtype, pd.CategoricalDtype)


def test_copy_returns_new_object(adata):
    before = list(adata.obs.columns)
    out = calculate_niche(
        adata,
        flavor="neighborhood",
        groups=GROUPS,
        n_neighbors=10,
        resolutions=0.5,
        inplace=False,
    )
    assert out is not None
    assert "nhood_niche_res=0.5" in out.obs.columns
    assert list(adata.obs.columns) == before


def test_multiple_resolutions(adata):
    calculate_niche(
        adata,
        flavor="neighborhood",
        groups=GROUPS,
        n_neighbors=10,
        resolutions=[0.3, 0.7],
    )
    assert "nhood_niche_res=0.3" in adata.obs.columns
    assert "nhood_niche_res=0.7" in adata.obs.columns


def test_n_hop_neighbors(adata):
    calculate_niche(
        adata,
        flavor="neighborhood",
        groups=GROUPS,
        n_neighbors=10,
        resolutions=0.5,
        distance=3,
        n_hop_weights=[1.0, 0.5, 0.25],
    )
    assert "nhood_niche_res=0.5" in adata.obs.columns


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("on_gpu", [False, True])
@pytest.mark.parametrize("abs_nhood", [False, True])
def test_neighborhood_profile_counts_unique_neighbors(weighted, on_gpu, abs_nhood):
    # Cell 3 is reachable from cell 0 by two paths, cell 4 by one.
    # Cell 5 has no label and an explicitly stored zero self-edge.
    edge_weights = [2, 5, 7, 3, 1, 4] if weighted else [1] * 6
    graph = sparse.csr_matrix(
        (edge_weights + [0], ([0, 0, 0, 1, 1, 2, 5], [1, 2, 5, 3, 4, 3, 5])),
        shape=(6, 6),
        dtype=np.float32,
    )
    a = AnnData(
        obs=pd.DataFrame(
            {GROUPS: pd.Categorical(["A", "A", "B", "A", "B", None])},
            index=[str(i) for i in range(6)],
        ),
        obsp={SPATIAL_CONNECTIVITIES_KEY: sparse_gpu.csr_matrix(graph) if on_gpu else graph},
    )
    before = graph.copy()

    profile = cp.asnumpy(
        _neighborhood_profile(
            a,
            groups=GROUPS,
            distance=2,
            weights=[1.0, 0.5],
            abs_nhood=abs_nhood,
            key=SPATIAL_CONNECTIVITIES_KEY,
        )
    )

    expected = (
        [[1.5, 1.5], [1, 1], [1, 0], [0, 0], [0, 0], [0, 0]]
        if abs_nhood
        else [[0.5, 0.5], [1 / 3, 1 / 3], [2 / 3, 0], [0, 0], [0, 0], [0, 0]]
    )
    np.testing.assert_allclose(profile, expected)
    after = a.obsp[SPATIAL_CONNECTIVITIES_KEY]
    if on_gpu:
        after = after.get()
    for attr in ("data", "indices", "indptr"):
        np.testing.assert_array_equal(getattr(after, attr), getattr(before, attr))


def test_min_niche_size_relabels_all(adata):
    """min_niche_size > n_obs should send every cell to 'not_a_niche'."""
    calculate_niche(
        adata,
        flavor="neighborhood",
        groups=GROUPS,
        n_neighbors=10,
        resolutions=2.0,
        min_niche_size=adata.n_obs + 1,
    )
    labels = adata.obs["nhood_niche_res=2.0"].astype(str)
    assert (labels == "not_a_niche").all()


def test_determinism_same_seed(adata):
    a1, a2 = adata.copy(), adata.copy()
    calculate_niche(
        a1,
        flavor="neighborhood",
        groups=GROUPS,
        n_neighbors=10,
        resolutions=0.5,
        random_state=42,
    )
    calculate_niche(
        a2,
        flavor="neighborhood",
        groups=GROUPS,
        n_neighbors=10,
        resolutions=0.5,
        random_state=42,
    )
    np.testing.assert_array_equal(
        a1.obs["nhood_niche_res=0.5"].astype(str).values,
        a2.obs["nhood_niche_res=0.5"].astype(str).values,
    )


def test_determinism_utag_same_seed(adata):
    a1, a2 = adata.copy(), adata.copy()
    calculate_niche(a1, flavor="utag", n_neighbors=10, resolutions=0.5)
    calculate_niche(a2, flavor="utag", n_neighbors=10, resolutions=0.5)
    np.testing.assert_array_equal(
        a1.obs["utag_niche_res=0.5"].astype(str).values,
        a2.obs["utag_niche_res=0.5"].astype(str).values,
    )


@pytest.mark.parametrize("to_sparse", [False, True])
def test_utag_unexpressed_gene(adata, to_sparse):
    """An all-zero gene (common in large panels) carries no variance and must not break PCA."""
    a1, a2 = adata[:, 1:].copy(), adata.copy()
    X = np.asarray(a2.X.todense() if sparse.issparse(a2.X) else a2.X, dtype=np.float32)
    X[:, 0] = 0
    a1.X = X[:, 1:]
    a2.X = sparse.csr_matrix(X) if to_sparse else X
    for a in (a1, a2):
        calculate_niche(a, flavor="utag", n_neighbors=10, resolutions=0.5)
    np.testing.assert_array_equal(
        a1.obs["utag_niche_res=0.5"].astype(str).values,
        a2.obs["utag_niche_res=0.5"].astype(str).values,
    )


def test_unknown_flavor_raises(adata):
    with pytest.raises(ValueError, match="Unknown flavor"):
        calculate_niche(adata, flavor="bogus", n_neighbors=10, resolutions=0.5)


def test_neighborhood_requires_groups(adata):
    with pytest.raises(ValueError, match="`groups` is required"):
        calculate_niche(adata, flavor="neighborhood", n_neighbors=10, resolutions=0.5)


def test_groups_not_in_obs_raises(adata):
    with pytest.raises(KeyError):
        calculate_niche(
            adata,
            flavor="neighborhood",
            groups="missing_col",
            n_neighbors=10,
            resolutions=0.5,
        )


def test_missing_connectivities_raises(adata):
    del adata.obsp["spatial_connectivities"]
    with pytest.raises(KeyError, match="spatial_connectivities"):
        calculate_niche(adata, flavor="neighborhood", groups=GROUPS, n_neighbors=10, resolutions=0.5)


def test_invalid_distance_raises(adata):
    with pytest.raises(ValueError, match="distance"):
        calculate_niche(
            adata,
            flavor="neighborhood",
            groups=GROUPS,
            n_neighbors=10,
            resolutions=0.5,
            distance=0,
        )


def test_custom_connectivity_key(adata):
    adata.obsp["my_graph"] = adata.obsp["spatial_connectivities"]
    del adata.obsp["spatial_connectivities"]
    calculate_niche(
        adata,
        flavor="neighborhood",
        groups=GROUPS,
        n_neighbors=10,
        resolutions=0.5,
        spatial_connectivities_key="my_graph",
    )
    assert "nhood_niche_res=0.5" in adata.obs.columns


# -- cellcharter flavor tests --


def test_cellcharter_basic(adata):
    calculate_niche(adata, flavor="cellcharter", n_components=4)
    assert "cellcharter_niche" in adata.obs.columns
    col = adata.obs["cellcharter_niche"]
    assert isinstance(col.dtype, pd.CategoricalDtype)
    assert col.isna().sum() == 0
    assert col.nunique() <= 4


def test_public_api_matches_squidpy_surface():
    """GMM internals stay private and the seed lives where squidpy puts it."""
    for func in (calculate_niche, calculate_niche_cellcharter):
        params = inspect.signature(func).parameters
        assert not {"init", "kmeans_n_init", "gmm_init"} & set(params)
        assert params["random_state"].default == 42
    # leiden flavors take their seed from the rsc defaults, as squidpy takes scanpy's
    for func in (calculate_niche_neighborhood, calculate_niche_utag):
        params = inspect.signature(func).parameters
        assert "random_state" not in params
        assert params["resolutions"].default is inspect.Parameter.empty
        assert params["inplace"].default is True


def test_cellcharter_distance_zero(adata):
    """distance=0 falls back to PCA + GMM on raw X (no shell aggregation)."""
    calculate_niche(adata, flavor="cellcharter", n_components=3, distance=0)
    assert adata.obs["cellcharter_niche"].nunique() <= 3


def test_cellcharter_use_rep(adata):
    """use_rep skips shell-aggregation and PCA; uses adata.obsm[key] directly."""
    rng = np.random.default_rng(0)
    adata.obsm["X_test"] = rng.standard_normal((adata.n_obs, 10)).astype(np.float32)
    calculate_niche(adata, flavor="cellcharter", n_components=4, use_rep="X_test")
    assert "cellcharter_niche" in adata.obs.columns


def test_cellcharter_determinism(adata):
    a1 = adata.copy()
    a2 = adata.copy()
    calculate_niche(a1, flavor="cellcharter", n_components=4, random_state=42)
    calculate_niche(a2, flavor="cellcharter", n_components=4, random_state=42)
    np.testing.assert_array_equal(
        a1.obs["cellcharter_niche"].astype(str).values,
        a2.obs["cellcharter_niche"].astype(str).values,
    )


def test_cellcharter_variance(adata):
    """`aggregation="variance"` runs and produces a categorical column."""
    calculate_niche(adata, flavor="cellcharter", n_components=4, aggregation="variance")
    assert "cellcharter_niche" in adata.obs.columns
    assert isinstance(adata.obs["cellcharter_niche"].dtype, pd.CategoricalDtype)


def test_cellcharter_invalid_aggregation(adata):
    with pytest.raises(ValueError, match="aggregation"):
        calculate_niche(adata, flavor="cellcharter", n_components=4, aggregation="bogus")


def test_cellcharter_bad_n_components(adata):
    with pytest.raises(ValueError, match="n_components"):
        calculate_niche(adata, flavor="cellcharter", n_components=0)


def test_cellcharter_missing_use_rep(adata):
    with pytest.raises(KeyError):
        calculate_niche(adata, flavor="cellcharter", n_components=4, use_rep="not_there")


def test_cellcharter_use_rep_too_few_dims(adata):
    adata.obsm["X_small"] = np.zeros((adata.n_obs, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="at least"):
        calculate_niche(adata, flavor="cellcharter", n_components=10, use_rep="X_small")


def test_cellcharter_invalid_distance_negative(adata):
    with pytest.raises(ValueError, match="distance"):
        calculate_niche(adata, flavor="cellcharter", n_components=4, distance=-1)


def test_cellcharter_handles_zero_columns_after_shell_aggregation(adata):
    """Regression: shell-aggregated features can contain all-zero columns when
    a gene's expression never propagates into a given shell. The sparse PCA
    path rejects zero columns, so `_run_cellcharter` must drop them before PCA.
    Use a sparse X with an injected zero gene to force the sparse PCA route."""
    X = adata.X
    X = X.toarray() if sparse.issparse(X) else np.array(X, copy=True)
    X[:, 0] = 0
    adata.X = sparse.csr_matrix(X.astype(np.float32))
    calculate_niche(adata, flavor="cellcharter", n_components=4, distance=2)
    assert "cellcharter_niche" in adata.obs.columns
    assert adata.obs["cellcharter_niche"].isna().sum() == 0


# -- flavor-specific public functions --


FLAVOR_CASES = [
    pytest.param(
        "neighborhood",
        calculate_niche_neighborhood,
        {"groups": GROUPS, "n_neighbors": 10, "resolutions": [0.1, 0.5]},
        ["nhood_niche_res=0.1", "nhood_niche_res=0.5"],
        id="neighborhood",
    ),
    pytest.param(
        "utag",
        calculate_niche_utag,
        {"n_neighbors": 10, "resolutions": [0.1, 1.0]},
        ["utag_niche_res=0.1", "utag_niche_res=1.0"],
        id="utag",
    ),
    pytest.param(
        "cellcharter",
        calculate_niche_cellcharter,
        {"n_components": 4, "aggregation": "variance"},
        ["cellcharter_niche"],
        id="cellcharter",
    ),
]


@pytest.mark.parametrize(("flavor", "func", "kwargs", "cols"), FLAVOR_CASES)
def test_flavor_function_matches_dispatcher(adata, flavor, func, kwargs, cols):
    """The per-flavor functions are the implementation; `calculate_niche` only dispatches."""
    a1, a2 = adata.copy(), adata.copy()
    func(a1, **kwargs)
    calculate_niche(a2, flavor=flavor, **kwargs)
    for col in cols:
        np.testing.assert_array_equal(a1.obs[col].astype(str).values, a2.obs[col].astype(str).values)


def test_calculate_niche_is_deprecated(adata):
    with pytest.warns(FutureWarning, match="calculate_niche_neighborhood"):
        calculate_niche(adata, flavor="utag", n_neighbors=10, resolutions=0.5)


def test_mask_excludes_cells(adata):
    mask = pd.Series(np.arange(adata.n_obs) % 3 != 0, index=adata.obs_names)
    calculate_niche_neighborhood(adata, groups=GROUPS, n_neighbors=10, resolutions=0.5, mask=mask)
    labels = adata.obs["nhood_niche_res=0.5"].astype(str)
    assert (labels[~mask.values] == "not_a_niche").all()
    assert (labels[mask.values] != "not_a_niche").any()


@pytest.mark.parametrize(
    ("func", "kwargs", "col"),
    [
        pytest.param(
            calculate_niche_utag,
            {"n_neighbors": 10, "resolutions": 1.0},
            "utag_niche_res=1.0",
            id="utag",
        ),
        pytest.param(
            calculate_niche_cellcharter,
            {"n_components": 4},
            "cellcharter_niche",
            id="cellcharter",
        ),
    ],
)
def test_min_niche_size_applies_to_all_flavors(adata, func, kwargs, col):
    """Squidpy applies `min_niche_size` to every flavor, not just 'neighborhood'."""
    func(adata, min_niche_size=adata.n_obs + 1, **kwargs)
    assert (adata.obs[col].astype(str) == "not_a_niche").all()


def test_library_key_stratifies(adata):
    adata.obs["sample"] = pd.Categorical(np.where(np.arange(adata.n_obs) < adata.n_obs // 2, "s1", "s2"))
    calculate_niche_neighborhood(adata, groups=GROUPS, n_neighbors=10, resolutions=0.5, library_key="sample")
    labels = adata.obs["nhood_niche_res=0.5"].astype(str)
    assert isinstance(adata.obs["nhood_niche_res=0.5"].dtype, pd.CategoricalDtype)
    assert labels.str.startswith(("lib=s1_", "lib=s2_")).all()
    # each library gets its own label space
    assert not set(labels[adata.obs["sample"] == "s1"]) & set(labels[adata.obs["sample"] == "s2"])


def test_library_key_not_in_obs_raises(adata):
    with pytest.raises(KeyError, match="missing_lib"):
        calculate_niche_utag(adata, n_neighbors=10, resolutions=0.5, library_key="missing_lib")

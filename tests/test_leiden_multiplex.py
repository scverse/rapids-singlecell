from __future__ import annotations

import subprocess
import sys
import time
import warnings
from fractions import Fraction
from importlib.util import find_spec
from types import SimpleNamespace

import cupy as cp
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from cupyx.scipy import sparse as gpu_sparse
from scipy import sparse

import rapids_singlecell as rsc
from rapids_singlecell.get._utils import A
from rapids_singlecell.tools import _leiden, _leiden_multiplex
from rapids_singlecell.tools._leiden_multiplex import leiden_multiplex

if find_spec("mudata") is not None:
    from mudata import MuData
else:
    MuData = None

pytestmark = pytest.mark.skipif(
    _leiden._ld is None or not hasattr(_leiden._ld, "multiplex_leiden"),
    reason="no native multiplex Leiden",
)


@pytest.fixture
def layers():
    # Two stars on the same four cells, with different hubs and strong edges.
    rna = sparse.csr_matrix([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 3], [1, 1, 3, 0]], dtype=np.float64)
    atac = sparse.csr_matrix([[0, 3, 0, 0], [3, 0, 1, 1], [0, 1, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
    return rna, atac


def _rb_quality(layer, labels, resolution):
    adjacency = layer.toarray()
    strengths = adjacency.sum(axis=1)
    quality = adjacency - resolution * np.outer(strengths, strengths) / strengths.sum()
    return quality[np.equal.outer(labels, labels)].sum()


@pytest.mark.parametrize(
    "accessor",
    [False, pytest.param(True, marks=pytest.mark.skipif(A is None, reason="requires anndata.acc"))],
    ids=["paths", "accessor"],
)
def test_multiplex_differs_from_summed_graph(layers, accessor):
    rna, atac = layers
    adata = AnnData(
        shape=(4, 0),
        obsp={"expression": rna, "spatial": atac, "sum": rna + atac},
        uns={"neighbors": {"connectivities_key": "sum"}},
    )
    expression = A.obsp["expression"] if accessor else "obsp.expression"
    use = [expression, "obsp.spatial"]
    rsc.tl.leiden(adata, use=use, rng=1)
    labels = adata.obs["leiden"].cat.codes.to_numpy()
    # These are the unique optima over all 15 partitions of the four cells.
    np.testing.assert_array_equal(labels, [0, 0, 0, 0])
    summed = rsc.tl.leiden(adata, out=True, rng=1)
    np.testing.assert_array_equal(summed.codes, [0, 0, 1, 1])
    assert adata.uns["leiden"]["quality"] == pytest.approx(0.0)
    np.testing.assert_array_equal(rsc.tl.leiden(adata, use=use, out=True, rng=1).codes, labels)


@pytest.mark.skipif(MuData is None, reason="requires mudata")
def test_multiplex_mudata_weighted_objective(layers):
    rna, atac = layers
    graphs = {"rna": 4 * rna, "atac": atac}
    modalities = {
        name: AnnData(shape=(4, 0), obsp={"connectivities": graph}, uns={"neighbors": {}})
        for name, graph in graphs.items()
    }
    mdata = MuData(modalities)
    resolution = {"atac": 0.5, "rna": 1.5}
    weights = {"atac": 1.0, "rna": 2.0}
    with pytest.warns(FutureWarning, match="copy"):
        copied = rsc.tl.leiden(
            mdata, use={"rna": None, "atac": None}, layer_weights=weights, resolution=resolution, copy=True, rng=0
        )
    assert isinstance(copied, MuData)
    assert "leiden" not in mdata.obs
    assert "leiden" not in mdata.uns
    with pytest.warns(FutureWarning, match="copy"), pytest.raises(ValueError, match="copy=True"):
        rsc.tl.leiden(mdata, use={"rna": None, "atac": None}, copy=True, out=True)
    with pytest.raises(KeyError, match="missing_key"):
        rsc.tl.leiden(mdata, use={"rna": "missing_key", "atac": None})

    rsc.tl.leiden(mdata, use={"rna": None, "atac": None}, layer_weights=weights, resolution=resolution, rng=0)
    labels = mdata.obs["leiden"].cat.codes.to_numpy()
    # Normalizing each layer before adding its quality would put all four cells together.
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    np.testing.assert_array_equal(copied.obs["leiden"].cat.codes, labels)
    rb = [_rb_quality(graph, labels, resolution[name]) for name, graph in graphs.items()]
    np.testing.assert_allclose(mdata.uns["leiden"]["modularity"], rb / np.array([g.sum() for g in graphs.values()]))
    assert mdata.uns["leiden"]["quality"] == pytest.approx(np.dot([weights[name] for name in graphs], rb))

    modalities["atac"] = modalities["atac"][[2, 1, 0, 3]].copy()
    with pytest.raises(ValueError, match="order|align"):
        rsc.tl.leiden(MuData(modalities), use={"rna": None, "atac": None})


def test_multiplex_empty_and_zero_weight_layers(layers):
    rna, atac = layers
    empty = sparse.csr_matrix(rna.shape, dtype=np.float32)
    result = leiden_multiplex(
        [empty, rna, atac], [1, 1, 1], [1, 0, 0], use_weights=True, n_iterations=2, rng=np.random.default_rng(0)
    )
    np.testing.assert_array_equal(result.membership, np.arange(4))
    assert result.quality == 0
    expected = [0, *(_rb_quality(g, result.membership, 1) / g.sum() for g in (rna, atac))]
    np.testing.assert_allclose(result.modularity, expected)


def test_multiplex_connected_across_layers():
    # The path 0--1--2 spans both layers. The other pair and the isolate must
    # separate even when the initial partition puts every cell together.
    rna = sparse.csr_matrix(([1, 1], ([0, 3], [1, 4])), shape=(6, 6))
    atac = sparse.csr_matrix(([1], ([1], [2])), shape=(6, 6))
    result = leiden_multiplex(
        [rna + rna.T, atac + atac.T],
        [0, 0],
        [1, 1],
        use_weights=True,
        n_iterations=-1,
        rng=np.random.default_rng(4),
        initial_membership=np.zeros(6, dtype=int),
    )
    np.testing.assert_array_equal(result.membership, [0, 0, 0, 1, 1, 2])
    np.testing.assert_allclose(result.modularity, [1, 1])


def test_positive_layer_cannot_silently_underflow(layers):
    rna, atac = layers
    with pytest.raises(ValueError, match="Rescale"):
        leiden_multiplex(
            [rna * 1e200, atac * 1e-200], [1, 1], [1, 1], use_weights=True, n_iterations=2, rng=np.random.default_rng(0)
        )
    # Quadratic null-model underflow (min_k / vol)^2 < tiny when resolution > 0, but fine at resolution=0.
    wide = sparse.csr_matrix(([1.0, 1.0, 1e-160, 1e-160], ([0, 1, 2, 3], [1, 0, 3, 2])), shape=(4, 4))
    with pytest.raises(ValueError, match="Rescale"):
        leiden_multiplex([wide, atac], [1, 1], [1, 1], use_weights=True, n_iterations=2, rng=np.random.default_rng(0))
    leiden_multiplex([wide, atac], [0, 0], [1, 1], use_weights=True, n_iterations=2, rng=np.random.default_rng(0))
    # Scaling by gamma brings the penalty into range only after a subnormal square.
    wide = sparse.csr_matrix(([1.0, 1.0, 1e-155, 1e-155], ([0, 1, 2, 3], [1, 0, 3, 2])), shape=(4, 4))
    with pytest.raises(ValueError, match="Rescale"):
        leiden_multiplex(
            [wide, wide], [2**20, 2**20], [1, 1], use_weights=True, n_iterations=2, rng=np.random.default_rng(0)
        )
    # Inter-layer weight ratio 1e-160 is linear in alpha and must still pass.
    leiden_multiplex([rna, atac], [1, 1], [1.0, 1e-160], use_weights=True, n_iterations=2, rng=np.random.default_rng(0))


@pytest.mark.parametrize("use_weights", [True, False])
def test_subnormal_edge_with_self_loop(use_weights):
    tiny = np.nextafter(np.float32(0), np.float32(1))
    host = sparse.csr_matrix(np.array([[0, tiny, 0], [tiny, 1, 0], [0, 0, 0]], dtype=np.float32))
    device = gpu_sparse.csr_matrix(host)
    device.data = cp.repeat(device.data, 2)[::2]
    result = leiden_multiplex(
        [host, device], [1, 1], [1, 1], use_weights=use_weights, n_iterations=2, rng=np.random.default_rng(0)
    )
    np.testing.assert_array_equal(result.membership, [0, 0, 1])
    np.testing.assert_array_equal(cp.asnumpy(device.data), host.data)


@pytest.mark.parametrize(
    "kwargs",
    [{"resolution": [1]}, {"layer_weights": [1]}, {"layer_weights": [0, 0]}, {"layer_weights": [np.nan, 1]}],
)
def test_multiplex_invalid_layer_parameters(kwargs):
    adata = AnnData(shape=(4, 0))
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        rsc.tl.leiden(adata, use=["obsp.a", "obsp.b"], **kwargs)


def test_multiplex_use_dask_raises_without_warning():
    adata = AnnData(shape=(4, 0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with pytest.raises(ValueError, match="use_dask"):
            rsc.tl.leiden(adata, use=["obsp.a", "obsp.b"], use_dask=True)


def test_multiplex_shape_mismatch_validated_before_ingest(layers, monkeypatch):
    rna, atac = layers

    def fail_ingest(*args, **kwargs):
        raise AssertionError("GPU ingest should not run on mismatched shapes")

    monkeypatch.setattr(_leiden_multiplex, "_ingest_layer", fail_ingest)
    with pytest.raises(ValueError, match="same shape"):
        leiden_multiplex(
            [rna, atac[:3, :3]], [1, 1], [1, 1], use_weights=True, n_iterations=2, rng=np.random.default_rng(0)
        )
    with pytest.raises(ValueError, match="square"):
        leiden_multiplex(
            [rna, atac[:3, :]], [1, 1], [1, 1], use_weights=True, n_iterations=2, rng=np.random.default_rng(0)
        )


def test_multiplex_fraction_weights(layers):
    rna, atac = layers
    adata = AnnData(shape=(4, 0), obsp={"rna": 4 * rna, "atac": atac})
    labels = rsc.tl.leiden(
        adata,
        use=["obsp.rna", "obsp.atac"],
        layer_weights=[1, Fraction(1, 2)],
        resolution=[Fraction(3, 2), Fraction(1, 2)],
        out=True,
        rng=0,
    )
    np.testing.assert_array_equal(labels.codes, [0, 0, 1, 1])


@pytest.mark.parametrize("name", ["layer_weights", "resolution"])
@pytest.mark.parametrize("sign", [1, -1])
def test_multiplex_fraction_underflow(layers, name, sign):
    rna, atac = layers
    adata = AnnData(shape=(4, 0), obsp={"rna": rna, "atac": atac})
    with pytest.raises(ValueError, match="underflow"):
        rsc.tl.leiden(adata, use=["obsp.rna", "obsp.atac"], **{name: [Fraction(sign, 10**330), 1]})


def test_multiplex_read_only_host_csr(layers):
    rna, atac = layers
    adata = AnnData(shape=(4, 0), obsp={"rna": rna, "atac": atac})
    use = ["obsp.rna", "obsp.atac"]
    rsc.tl.leiden(adata, use=use, rng=0)
    expected = adata.obs["leiden"].cat.codes.to_numpy()
    quality = adata.uns["leiden"]["quality"]
    arrays = (rna.indptr, rna.indices, rna.data)
    for array in arrays:
        array.flags.writeable = False
    rsc.tl.leiden(adata, use=use, rng=0)
    np.testing.assert_array_equal(adata.obs["leiden"].cat.codes, expected)
    assert adata.uns["leiden"]["quality"] == quality
    assert all(not array.flags.writeable for array in arrays)


def test_small_layer_retains_its_edge():
    # The strong layer favors two singletons. Merging the other pair improves
    # only the weak layer, whose edges follow the strong ones in sorted order.
    left = sparse.csr_matrix(([1.0, 1.0], ([0, 1], [1, 0])), shape=(4, 4))
    right = sparse.csr_matrix(([1.0, 1.0], ([2, 3], [3, 2])), shape=(4, 4))
    adata = AnnData(shape=(4, 0), obsp={"left": left, "right": right})
    rsc.tl.leiden(adata, use=["obsp.left", "obsp.right"], layer_weights=[1, 1e-20], resolution=[3, 1], rng=2)
    np.testing.assert_array_equal(adata.obs["leiden"].cat.codes, [1, 2, 0, 0])
    np.testing.assert_array_equal(adata.uns["leiden"]["modularity"], [-1.5, 0])


@pytest.mark.parametrize("n_iterations", [1, 2, -1])
def test_multiplex_warm_start_small_layer_gain(n_iterations):
    # The left pair is already optimal. Merging the right pair raises the
    # quality from -1 to 0 even though both fused scores round to zero.
    left = sparse.csr_matrix(([1.0, 1.0], ([0, 1], [1, 0])), shape=(4, 4))
    right = sparse.csr_matrix(([1.0, 1.0], ([2, 3], [3, 2])), shape=(4, 4))
    adata = AnnData(shape=(4, 0), obsp={"left": left, "right": right})
    rsc.tl.leiden(
        adata,
        use=["obsp.left", "obsp.right"],
        layer_weights=[1e20, 1],
        initial_membership=[0, 0, 1, 2],
        n_iterations=n_iterations,
        rng=2,
    )
    np.testing.assert_array_equal(adata.obs["leiden"].cat.codes, [0, 0, 1, 1])
    assert adata.uns["leiden"]["quality"] == 0.0


def test_multiplex_weak_clique_reorders_communities():
    # Merging the independent triangle reranks the two pairs in the strong
    # layer. Their unchanged penalties must sum to the same value as before.
    strong = np.zeros((11, 11))
    for start, size, weight in [(0, 4, 1), (4, 2, 1), (6, 2, 6)]:
        strong[start : start + size, start : start + size] = weight
    weak = np.zeros_like(strong)
    weak[8:, 8:] = 1
    np.fill_diagonal(strong, 0)
    np.fill_diagonal(weak, 0)

    def run(iterations):
        return leiden_multiplex(
            [sparse.csr_matrix(strong), sparse.csr_matrix(weak)],
            [1, 1],
            [1e20, 1],
            initial_membership=[0] * 4 + [1, 1, 2, 2, 3, 4, 5],
            use_weights=True,
            n_iterations=iterations,
            rng=np.random.default_rng(0),
            directed=[False, True],
        )

    initial, result = run(0), run(-1)
    np.testing.assert_array_equal(result.membership, [0] * 4 + [2, 2, 3, 3, 1, 1, 1])
    assert result.modularity[0] == initial.modularity[0]
    assert result.modularity[1] > initial.modularity[1]
    assert result.quality >= initial.quality


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("directed", [False, True])
def test_multiplex_many_layers_preserve_warm_start(reverse, directed):
    # Each small penalty is lost when added to the first one individually.
    # Their sum makes merging the two singleton communities unfavorable.
    if directed:
        n_layers = 1025
        k_norm = cp.tile(cp.eye(2, dtype=cp.float64), (1, n_layers))
        alpha = np.full(n_layers, 3.5 * 2.0**-56)
        alpha[0] = 1 - 3 * 2.0**-46
        assert alpha[0] + (n_layers - 1) * alpha[1] > 1
    else:
        n_layers = 2049
        k_norm = cp.full((2, n_layers), 0.5, dtype=cp.float64)
        alpha = np.full(n_layers, 3.5 * 2.0**-55)
        alpha[0] = 2 - 3 * 2.0**-44
        assert alpha[0] + (n_layers - 1) * alpha[1] > 2
    labels = cp.empty(2, dtype=cp.int32)
    _leiden._ld.multiplex_leiden(
        cp.array([0, 1, 2], dtype=cp.int64),
        cp.array([1, 0], dtype=cp.int32),
        cp.array([0.5, 0.5], dtype=cp.float64),
        k_norm,
        alpha[::-1].copy() if reverse else alpha,
        1,
        0,
        cp.array([0, 1], dtype=cp.int32),
        labels,
        cp.cuda.get_current_stream().ptr,
        directed=directed,
    )
    np.testing.assert_array_equal(labels.get(), [0, 1])


def test_multiplex_batched_moves_recover_planted_groups():
    planted = np.repeat(np.arange(6), 16)
    vertices = np.arange(planted.size)
    cliques = sparse.csr_matrix(np.equal.outer(planted, planted) - np.eye(planted.size))
    ring = sparse.csr_matrix((np.ones(planted.size), (vertices, np.roll(vertices, -1))), shape=cliques.shape)
    ring = ring + ring.T
    adata = AnnData(shape=(planted.size, 0), obsp={"cliques": cliques, "ring": ring})
    # Each clique has five vertices competing to leave the same mixed community.
    initial = planted + 1
    initial[vertices % 16 < 5] = 0
    options = {
        "use": ["obsp.cliques", "obsp.ring"],
        "layer_weights": [1, 0.25],
        "initial_membership": initial,
        "rng": 17,
    }
    rsc.tl.leiden(adata, **options)
    labels = adata.obs["leiden"].cat.codes.to_numpy()
    np.testing.assert_array_equal(labels, planted)
    np.testing.assert_array_equal(rsc.tl.leiden(adata, out=True, **options).codes, labels)
    scores = [_rb_quality(g, labels, 1) for g in (cliques, ring)]
    np.testing.assert_allclose(adata.uns["leiden"]["modularity"], scores / np.array([cliques.sum(), ring.sum()]))
    assert adata.uns["leiden"]["quality"] == pytest.approx(np.dot([1, 0.25], scores))


@pytest.mark.parametrize(
    "convert",
    [lambda g: g, gpu_sparse.csr_matrix],
    ids=["csr", "cupy_csr"],
)
def test_multiplex_restrict_to(layers, convert):
    # Even-indexed cells reproduce the four-cell reference after restricting both layers.
    rna, atac = 4 * layers[0], layers[1]
    graphs = {key: convert(sparse.kron(g, np.ones((2, 2)), format="csr")) for key, g in [("rna", rna), ("atac", atac)]}
    adata = AnnData(shape=(8, 0), obsp=graphs)
    adata.obs["parent"] = pd.Categorical(["selected", "outside"] * 4)
    rsc.tl.leiden(
        adata,
        use=["obsp.rna", "obsp.atac"],
        layer_weights=[2, 1],
        resolution=[1.5, 0.5],
        restrict_to=("parent", ["selected"]),
        rng=0,
    )
    labels = adata.obs["leiden_R"].to_numpy()
    np.testing.assert_array_equal(labels[::2], ["selected,0", "selected,0", "selected,1", "selected,1"])
    np.testing.assert_array_equal(labels[1::2], ["outside"] * 4)
    scores = [_rb_quality(g, labels[::2], r) for g, r in [(rna, 1.5), (atac, 0.5)]]
    assert adata.uns["leiden_R"]["quality"] == pytest.approx(np.dot([2, 1], scores))


@pytest.mark.skipif(cp.cuda.runtime.getDeviceCount() < 2, reason="requires at least 2 GPUs")
def test_multiplex_cross_gpu_layer(layers):
    rna, atac = layers
    with cp.cuda.Device(1):
        atac_gpu1 = gpu_sparse.csr_matrix(atac)
    with cp.cuda.Device(0):
        adata = AnnData(shape=(4, 0), obsp={"rna": gpu_sparse.csr_matrix(4 * rna), "atac": atac_gpu1})
        labels = rsc.tl.leiden(
            adata,
            use=["obsp.rna", "obsp.atac"],
            layer_weights=[2, 1],
            resolution=[1.5, 0.5],
            out=True,
            rng=0,
        )
    np.testing.assert_array_equal(labels.codes, [0, 0, 1, 1])


def test_multiplex_large_layer_indices(layers, monkeypatch):
    # Exercise index-width / CuPy NNZ limit validation using small CSR arrays.
    rna, atac = layers
    rna.setdiag(100)
    adata = AnnData(shape=(4, 0), obsp={"a": gpu_sparse.csr_matrix(rna), "b": atac})
    use = ["obsp.a", "obsp.b"]
    np.testing.assert_array_equal(rsc.tl.leiden(adata, use=use, out=True, rng=1).codes, [0, 0, 0, 0])
    monkeypatch.setattr(_leiden_multiplex, "_CSR_NNZ_LIMIT", 3)
    with pytest.raises(ValueError, match="CuPy 14.1"):
        rsc.tl.leiden(adata, use=use)


def test_multiplex_strength_cancellation_preserves_residual():
    # Layer 0 has vol ~= 4, k_norm[1] = 0.5, k_norm[3] = 0.25, k_norm[2] = 2**-59.
    # Edge (1, 2) keeps initial community 0 = {1, 2} connected through mpx_cc_split,
    # so K_0[0] = 0.5 + 2**-59 (which rounds to 0.5 in float64). When vertex 1 leaves
    # to join vertex 0 (driven by layer 1), K_0[0] must remain 2**-59 (not cancel to 0),
    # so vertex 3 (resolution=10) does not falsely merge with vertex 2
    # (e = 2**-60 < 10 * 0.25 * 2**-59 = 5 * 2**-60).
    eps = 2.0**-58
    layer0 = sparse.csr_matrix(
        ([1.0, 1.0, 1.0, 1.0, eps, eps, eps, eps], ([0, 1, 1, 3, 1, 2, 2, 3], [1, 0, 3, 1, 2, 1, 3, 2])),
        shape=(4, 4),
        dtype=np.float64,
    )
    layer1 = sparse.csr_matrix(([1.0, 1.0], ([0, 1], [1, 0])), shape=(4, 4), dtype=np.float64)
    result = leiden_multiplex(
        [layer0, layer1],
        [10.0, 0.0],
        [1.0, 100.0],
        use_weights=True,
        n_iterations=1,
        rng=np.random.default_rng(0),
        initial_membership=np.array([1, 0, 0, 2], dtype=np.int32),
    )
    labels = result.membership
    assert labels[0] == labels[1]
    assert labels[2] != labels[3]
    assert labels[2] != labels[0]
    assert labels[3] != labels[0]
    assert result.n_clusters == 3


def test_multiplex_strength_cancellation_heavy_delta_path():
    # Exercise 128-bit strength cancellation under > kMpxHeavyRunLen (= 4096)
    # concurrent departures from one community in ONE sub-round WITH
    # has_subfloor == True (K_f64 != nullptr) at level 1 using layer-1 bound
    # pairs (weight 1.0, gamma_1 = 0.0) so single-vertex level-0 boundary polish
    # cannot undo a false merge at level 1. 32768 (= 2**15) bound pairs U_i
    # leave community 0 (~8192 > 4096 departures/sub-round) at level 1 while
    # V_stay (k_norm = 2**-58, exact in 128-bit K) remains. vol_0 == 8.0
    # bit-exact, so each U_i has k_norm = 2**-18 (sum = 0.125) and initial
    # K[0] = 0.125 + 2**-58. Replacing the 128-bit delta update with FP64 rounds
    # K[0] to 0.0 after all U_i leave; deciding super-vertex V_dec
    # (k_norm = 2**-58) would falsely merge!
    n_pairs = 1 << 15
    pair_u_a = np.arange(0, 3 * n_pairs, 3, dtype=np.int64)
    pair_u_b = pair_u_a + 1
    pair_v = pair_u_a + 2
    base = 3 * n_pairs
    v_stay, v_stay_b = base, base + 1
    v_dec, v_dec_b = base + 2, base + 3
    v_hub0, v_hub1 = base + 4, base + 5
    v_sub_anchor = base + 6
    v_sub_big, v_sub_big_b = base + 7, base + 8
    v_sub, v_sub_b = base + 9, base + 10
    v_sub_partner, v_sub_partner_b = base + 11, base + 12
    n = base + 13
    w_pair = 2.0**-15  # 32768 pairs -> vol contribution 2.0
    # vol_0 == 8.0 bit-exact (2.0 from pairs + 6.0 from three unit edges; tiny
    # edges are <= 2**-55 < 0.5*ULP(8.0)). k_norm[V_stay] = k_norm[V_dec] =
    # 2**-58, k_norm[V_sub] = 2**-82 < 2**-73 (sub-floor).
    # For V_dec -> {V_stay} with gamma_0 = 10.0:
    #   true pen = 10 * 2**-58 * 2**-58 = 10 * 2**-116,
    #   e_t = 5 * 2**-116 -> exact gain = -5 * 2**-116 (rejected),
    #   FP64 K[0]=0 -> gain = +5 * 2**-116, gain/mag = 1.0 (false merge!).
    w_stay_hub = 2.0**-55
    w_sd = 40.0 * (2.0**-116)
    w_tiny = 2.0**-200  # connects community 0 & re-activates V_dec at level 1
    eps_sub = 2.0**-80
    chain_u = np.concatenate([pair_u_a[:-1], [pair_u_a[-1]]])
    chain_v = np.concatenate([pair_u_a[1:], [v_stay]])
    trig_u = np.full(64, v_dec, dtype=np.int64)
    trig_v = pair_u_a[:64]
    extra_r = np.array(
        [
            v_hub0,
            v_hub1,
            v_stay,
            v_hub0,
            v_dec,
            v_hub1,
            v_stay,
            v_dec,
            v_sub_anchor,
            v_sub_big,
            v_sub_big,
            v_sub_partner,
            v_sub_big,
            v_sub,
            v_sub,
            v_sub_partner,
        ],
        dtype=np.int64,
    )
    extra_c = np.array(
        [
            v_hub1,
            v_hub0,
            v_hub0,
            v_stay,
            v_hub1,
            v_dec,
            v_dec,
            v_stay,
            v_sub_big,
            v_sub_anchor,
            v_sub_partner,
            v_sub_big,
            v_sub,
            v_sub_big,
            v_sub_partner,
            v_sub,
        ],
        dtype=np.int64,
    )
    extra_d = np.array(
        [
            1.0,
            1.0,
            w_stay_hub,
            w_stay_hub,
            w_stay_hub,
            w_stay_hub,
            w_sd,
            w_sd,
            1.0,
            1.0,
            1.0,
            1.0,
            eps_sub,
            eps_sub,
            eps_sub,
            eps_sub,
        ],
        dtype=np.float64,
    )
    r0 = np.concatenate([pair_u_a, pair_v, chain_u, chain_v, trig_u, trig_v, extra_r])
    c0 = np.concatenate([pair_v, pair_u_a, chain_v, chain_u, trig_v, trig_u, extra_c])
    d0 = np.concatenate(
        [
            np.full(2 * n_pairs, w_pair),
            np.full(2 * chain_u.size, w_tiny),
            np.full(2 * trig_u.size, w_tiny),
            extra_d,
        ]
    )
    layer0 = sparse.csr_matrix((d0, (r0, c0)), shape=(n, n), dtype=np.float64)

    bind_a = np.concatenate([pair_u_a, [v_stay, v_dec, v_sub_big, v_sub, v_sub_partner]])
    bind_b = np.concatenate([pair_u_b, [v_stay_b, v_dec_b, v_sub_big_b, v_sub_b, v_sub_partner_b]])
    move_a = np.concatenate([pair_u_a, [v_sub_big]])
    move_b = np.concatenate([pair_v, [v_sub_anchor]])
    r1 = np.concatenate([bind_a, bind_b, move_a, move_b])
    c1 = np.concatenate([bind_b, bind_a, move_b, move_a])
    d1 = np.concatenate([np.ones(2 * bind_a.size, dtype=np.float64), np.full(2 * move_a.size, 0.1, dtype=np.float64)])
    layer1 = sparse.csr_matrix((d1, (r1, c1)), shape=(n, n), dtype=np.float64)

    init = np.empty(n, dtype=np.int32)
    init[pair_u_a] = 0
    init[pair_u_b] = 0
    init[v_stay] = 0
    init[v_stay_b] = 0
    init[pair_v] = np.arange(1, n_pairs + 1, dtype=np.int32)
    init[v_dec] = n_pairs + 1
    init[v_dec_b] = n_pairs + 1
    init[v_hub0] = n_pairs + 2
    init[v_hub1] = n_pairs + 3
    init[v_sub_anchor] = n_pairs + 4
    init[v_sub_big] = n_pairs + 5
    init[v_sub_big_b] = n_pairs + 5
    init[v_sub] = n_pairs + 5
    init[v_sub_b] = n_pairs + 5
    init[v_sub_partner] = n_pairs + 6
    init[v_sub_partner_b] = n_pairs + 6

    result = leiden_multiplex(
        [layer0, layer1],
        [10.0, 0.0],
        [1.0, 100.0],
        use_weights=True,
        n_iterations=1,
        rng=np.random.default_rng(0),
        initial_membership=init,
    )
    labels = result.membership
    # Exact 128-bit heavy-delta residual K[0]=2**-58 prevents false merge of V_dec with V_stay.
    assert labels[v_dec] == labels[v_dec_b]
    assert labels[v_stay] == labels[v_stay_b]
    assert labels[v_dec] != labels[v_stay]
    # Sub-floor residual (K_f64) prevents false merge of V_sub with V_sub_partner.
    assert labels[v_sub_anchor] == labels[v_sub_big] == labels[v_sub_big_b]
    assert labels[v_sub] == labels[v_sub_b]
    assert labels[v_sub_partner] == labels[v_sub_partner_b]
    assert labels[v_sub] != labels[v_sub_partner]
    assert labels[v_sub] != labels[v_sub_big]


def test_multiplex_extreme_fp64_scales(layers):
    # Subnormal edge weight 2**-1074: volume = 2**-1073, where naive factor / vol overflows.
    submin = np.nextafter(0.0, 1.0)
    unit_edge = sparse.csr_matrix(([1.0, 1.0], ([0, 1], [1, 0])), shape=(3, 3), dtype=np.float64)
    tiny_edge = sparse.csr_matrix(([submin, submin], ([0, 1], [1, 0])), shape=(3, 3), dtype=np.float64)
    ref_tiny = leiden_multiplex(
        [unit_edge, unit_edge], [1.0, 1.0], [1.0, 1.0], use_weights=True, n_iterations=2, rng=np.random.default_rng(0)
    )
    res_tiny = leiden_multiplex(
        [tiny_edge, tiny_edge], [1.0, 1.0], [1.0, 1.0], use_weights=True, n_iterations=2, rng=np.random.default_rng(0)
    )
    np.testing.assert_array_equal(res_tiny.membership, ref_tiny.membership)
    np.testing.assert_allclose(res_tiny.modularity, ref_tiny.modularity)
    assert np.isfinite(res_tiny.quality)

    # Multi-edge graph scaled to subnormal weights and to huge weights near 1e305.
    rna, atac = layers
    ref = leiden_multiplex(
        [4 * rna, atac], [1.5, 0.5], [2.0, 1.0], use_weights=True, n_iterations=2, rng=np.random.default_rng(0)
    )
    for factor in (2.0**-1072, 1e305):
        res = leiden_multiplex(
            [(4 * rna) * factor, atac * factor],
            [1.5, 0.5],
            [2.0, 1.0],
            use_weights=True,
            n_iterations=2,
            rng=np.random.default_rng(0),
        )
        np.testing.assert_array_equal(res.membership, ref.membership)
        np.testing.assert_allclose(res.modularity, ref.modularity)
        assert np.isfinite(res.quality)
        expected_q = ref.quality * factor
        assert res.quality < 0.0
        assert expected_q < 0.0
        assert res.quality == pytest.approx(expected_q, rel=1e-6, abs=2 * submin)

    # Quality exceeding float64 max still raises a clear ValueError.
    with pytest.raises(ValueError, match="exceeds float64 range"):
        leiden_multiplex(
            [(4 * rna) * 1e305, atac * 1e305],
            [1.5, 0.5],
            [2e10, 1e10],
            use_weights=True,
            n_iterations=2,
            rng=np.random.default_rng(0),
        )


def test_multiplex_n_iterations_convergence_and_local_restrict(layers):
    # n_iterations=-1 converges to the same partition as an explicit iteration cap.
    planted = np.repeat(np.arange(4), 12)
    vertices = np.arange(planted.size)
    cliques = sparse.csr_matrix(np.equal.outer(planted, planted) - np.eye(planted.size), dtype=np.float64)
    ring = sparse.csr_matrix((np.ones(planted.size), (vertices, np.roll(vertices, -1))), shape=cliques.shape)
    ring = (ring + ring.T).tocsr()
    res_auto = leiden_multiplex(
        [cliques, ring], [1.0, 1.0], [1.0, 0.25], use_weights=True, n_iterations=-1, rng=np.random.default_rng(7)
    )
    res_fixed = leiden_multiplex(
        [cliques, ring], [1.0, 1.0], [1.0, 0.25], use_weights=True, n_iterations=10, rng=np.random.default_rng(7)
    )
    np.testing.assert_array_equal(res_auto.membership, res_fixed.membership)
    np.testing.assert_allclose(res_auto.modularity, res_fixed.modularity)
    assert res_auto.quality == pytest.approx(res_fixed.quality)

    # Multiplex restrict_to routes through local _clustering._restrict_adjacency (no private scanpy import).
    assert not hasattr(_leiden, "restrict_adjacency")
    rna, atac = layers
    adata = AnnData(shape=(4, 0), obsp={"rna": rna, "atac": atac})
    adata.obs["grp"] = pd.Categorical(["a", "a", "a", "b"])
    rsc.tl.leiden(adata, use=["obsp.rna", "obsp.atac"], restrict_to=("grp", ["a"]), rng=0)
    assert adata.obs["leiden_R"].iloc[3] == "b"
    assert all(str(v).startswith("a,") for v in adata.obs["leiden_R"].iloc[:3])

    # GPU CSR multiplex restrict_to matches host result.
    adata_gpu = AnnData(shape=(4, 0), obsp={"rna": gpu_sparse.csr_matrix(rna), "atac": gpu_sparse.csr_matrix(atac)})
    adata_gpu.obs["grp"] = pd.Categorical(["a", "a", "a", "b"])
    rsc.tl.leiden(adata_gpu, use=["obsp.rna", "obsp.atac"], restrict_to=("grp", ["a"]), rng=0)
    pd.testing.assert_series_equal(adata_gpu.obs["leiden_R"], adata.obs["leiden_R"])


def test_wide_integer_precision_depends_on_use_weights():
    mat = sparse.csr_matrix([[0, 1], [1, 0]], dtype=np.int64)
    for graph in (mat, cp.asarray(mat.toarray())):
        assert _leiden._as_csr(graph, use_weights=True).dtype == np.float64
        assert _leiden._as_csr(graph, use_weights=False).dtype == np.float32


def test_multiplex_empty_positive_layers_honor_initial_membership(layers):
    rna, _ = layers
    empty = sparse.csr_matrix(rna.shape, dtype=np.float64)
    init = np.array([10, 10, 5, 5], dtype=np.int64)
    # Positive-weight layer is empty, zero-weight layer has edges: preserve & canonicalize initial_membership.
    res = leiden_multiplex(
        [empty, rna],
        [1.0, 1.0],
        [1.0, 0.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
        initial_membership=init,
    )
    np.testing.assert_array_equal(res.membership, [0, 0, 1, 1])
    assert res.n_clusters == 2
    assert res.modularity[0] == 0.0
    assert res.modularity[1] == pytest.approx(_rb_quality(rna, res.membership, 1.0) / rna.sum())
    assert res.quality == 0.0

    # Non-equal cluster sizes canonicalize largest-first just like the non-empty path.
    empty5 = sparse.csr_matrix((5, 5), dtype=np.float64)
    res5 = leiden_multiplex(
        [empty5, empty5],
        [1.0, 1.0],
        [1.0, 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
        initial_membership=np.array([5, 5, 10, 10, 10], dtype=np.int32),
    )
    np.testing.assert_array_equal(res5.membership, [1, 1, 0, 0, 0])
    assert res5.n_clusters == 2
    with pytest.raises(ValueError, match="initial_membership"):
        leiden_multiplex(
            [empty5, empty5],
            [1.0, 1.0],
            [1.0, 1.0],
            use_weights=True,
            n_iterations=2,
            rng=np.random.default_rng(0),
            initial_membership=np.array([0, 1], dtype=np.int32),
        )


def test_multiplex_rejects_dtype_and_theta(layers):
    rna, atac = layers
    adata = AnnData(shape=(4, 0), obsp={"rna": rna, "atac": atac})
    with pytest.raises(ValueError, match="theta"):
        rsc.tl.leiden(adata, use=["obsp.rna", "obsp.atac"], theta=0.5)
    for dt in (np.float64, "float64"):
        with pytest.raises(ValueError, match="dtype"):
            rsc.tl.leiden(adata, use=["obsp.rna", "obsp.atac"], dtype=dt)


def test_multiplex_hub_heavy_tier_and_reproducibility():
    # n = 5000 with hub 0 connected to 4500 > kMpxHeavyRunLen (4096) vertices
    # sharing one community exercises multiplex_fuse heavy rows, mpx_move_decide_hubs,
    # AND mpx_hub_reduce_heavy_kernel (cnts + 6 heavy runs).
    n = 5000
    n_big = 4500

    def _layer(offset):
        r = np.random.default_rng(17 + offset)
        rows, cols = [], []
        # Connected ring inside [1..n_big] so initial community 1 stays connected.
        big_v = np.arange(1, n_big + 1, dtype=np.int32)
        rows.append(big_v)
        cols.append(np.roll(big_v, -1))
        for b in range(9):
            lo = 1 + b * 500
            rows.append(r.integers(lo, lo + 500, size=2000, dtype=np.int32))
            cols.append(r.integers(lo, lo + 500, size=2000, dtype=np.int32))
        # Second block [n_big+1 .. n-1]
        tail_v = np.arange(n_big + 1, n, dtype=np.int32)
        rows.append(tail_v)
        cols.append(np.roll(tail_v, -1))
        rows.append(r.integers(n_big + 1, n, size=2000, dtype=np.int32))
        cols.append(r.integers(n_big + 1, n, size=2000, dtype=np.int32))
        # Hub 0 connected to ALL 4500 vertices in community 1 -> >4096 run in hub reduce.
        rows.append(np.zeros(n_big, dtype=np.int32))
        cols.append(big_v)
        # Hub 1 connected to 1200 vertices across blocks.
        nbrs = r.choice(n, size=1200, replace=False).astype(np.int32)
        rows.append(np.ones(nbrs.size, dtype=np.int32))
        cols.append(nbrs)
        rr = np.concatenate(rows)
        cc = np.concatenate(cols)
        ww = r.uniform(0.2, 1.0, size=rr.size).astype(np.float32)
        m = sparse.csr_matrix((ww, (rr, cc)), shape=(n, n))
        m = (m + m.T).tocsr()
        m.setdiag(0)
        m.eliminate_zeros()
        m.sort_indices()
        return m

    l0, l1 = _layer(0), _layer(1)
    assert np.diff(l0.indptr).max() > 4096
    assert np.diff(l1.indptr).max() > 4096
    init = np.empty(n, dtype=np.int32)
    init[0] = 0
    init[1 : n_big + 1] = 1
    init[n_big + 1 :] = 2
    res1 = leiden_multiplex(
        [l0, l1],
        [1.0, 0.8],
        [1.0, 0.5],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
        initial_membership=init,
    )
    res2 = leiden_multiplex(
        [l0, l1],
        [1.0, 0.8],
        [1.0, 0.5],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
        initial_membership=init,
    )
    np.testing.assert_array_equal(res1.membership, res2.membership)
    assert res1.modularity == res2.modularity
    assert float.hex(res1.quality) == float.hex(res2.quality)
    assert 2 <= res1.n_clusters < n
    assert np.isfinite(res1.quality) and res1.quality > 0.0


def test_multiplex_subfloor_strength_joins_weak_leaf():
    # 3-vertex path with weights (1, 2**-150) and resolution=0.5:
    # k_norm[2] = 2**-151 < 2**-126 must NOT be clamped up to 2**-125;
    # vertex 2 has strictly positive RB gain joining {0, 1}.
    eps = 2.0**-150
    path = sparse.csr_matrix(
        ([1.0, 1.0, eps, eps], ([0, 1, 1, 2], [1, 0, 2, 1])),
        shape=(3, 3),
        dtype=np.float64,
    )
    for seed in (0, 1, 2):
        res = leiden_multiplex(
            [path, path],
            [0.5, 0.5],
            [1.0, 1.0],
            use_weights=True,
            n_iterations=2,
            rng=np.random.default_rng(seed),
        )
        np.testing.assert_array_equal(res.membership, [0, 0, 0])
        assert res.n_clusters == 1


def test_multiplex_stale_receiver_no_negative_merge():
    # 5-vertex path with edge weights (2, 1, 1, 2) and resolution=1.18:
    # simultaneous moves 1->2 and 3->2 using stale K[2] would be net-negative
    # and collapse the path into one negative-modularity community.
    path = sparse.csr_matrix(
        (
            [2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0],
            ([0, 1, 1, 2, 2, 3, 3, 4], [1, 0, 2, 1, 3, 2, 4, 3]),
        ),
        shape=(5, 5),
        dtype=np.float64,
    )
    for seed in range(6):
        res = leiden_multiplex(
            [path, path],
            [1.18, 1.18],
            [0.5, 0.5],
            use_weights=True,
            n_iterations=2,
            rng=np.random.default_rng(seed),
        )
        assert res.n_clusters == 2
        assert res.quality > 2.5
        assert all(m > 0.0 for m in res.modularity)


def test_multiplex_stale_source_no_negative_split():
    # Two unconnected donors (0, 1) in source community {0, 1, 2} each have a
    # positive move (0->4, 1->5) individually (+0.25 each), but leaving source
    # community 0 together incurs a source cross-penalty (-1.0) for net-negative
    # joint gain (-0.5) and strands vertex 2 into {3} at a worse local optimum.
    g0 = sparse.csr_matrix(
        (
            [1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 10.05, 10.05, 10.05, 10.05],
            ([0, 2, 1, 2, 2, 3, 0, 4, 1, 5], [2, 0, 2, 1, 3, 2, 4, 0, 5, 1]),
        ),
        shape=(7, 7),
        dtype=np.float64,
    )
    g1 = sparse.csr_matrix(
        (
            [1.0, 1.0, 1.0, 1.0, 0.2, 0.2, 2.0, 2.0, 10.0, 10.0, 10.0, 10.0],
            ([0, 6, 1, 6, 2, 6, 3, 6, 4, 6, 5, 6], [6, 0, 6, 1, 6, 2, 6, 3, 6, 4, 6, 5]),
        ),
        shape=(7, 7),
        dtype=np.float64,
    )
    vol1 = float(g1.sum())
    w1 = 1e-4
    res1 = vol1 / w1
    init = np.array([0, 0, 0, 1, 2, 3, 4], dtype=np.int32)
    q_init = leiden_multiplex(
        [g0, g1],
        [0.0, res1],
        [1.0, w1],
        use_weights=True,
        n_iterations=0,
        rng=np.random.default_rng(0),
        initial_membership=init,
    ).quality
    for seed in range(25):
        res = leiden_multiplex(
            [g0, g1],
            [0.0, res1],
            [1.0, w1],
            use_weights=True,
            n_iterations=1,
            rng=np.random.default_rng(seed),
            initial_membership=init,
        )
        assert res.quality > q_init + 0.4
        assert (res.membership[0] == res.membership[2]) != (res.membership[1] == res.membership[2])


def test_multiplex_asymmetric_fp64_halving_scale_propagation():
    # Directed arc 0->1 with weight 1.5 * 2**1023 exceeds DBL_MAX / 2, so
    # _symmetrize halves FP64 weights (scale_exp=1). True A + A.T volume is
    # 3.0 * 2**1023, so layer_weight=2**-1023 with resolution=0 gives exact Q == 3.0.
    arc = sparse.csr_matrix(([1.5 * (2.0**1023)], ([0], [1])), shape=(2, 2), dtype=np.float64)
    empty = sparse.csr_matrix((2, 2), dtype=np.float64)
    with pytest.warns(UserWarning, match="not symmetric"):
        res = leiden_multiplex(
            [arc, empty],
            [0.0, 0.0],
            [2.0**-1023, 1.0],
            use_weights=True,
            n_iterations=2,
            rng=np.random.default_rng(0),
        )
    np.testing.assert_array_equal(res.membership, [0, 0])
    assert res.quality == 3.0

    # Conflicting 4-node graph where dropping scale_exp flips the global optimum:
    # Layer 0 (asymmetric, halved -> scale_exp=1) has arcs 0->1 and 2->3 with
    # weight 1.5 * 2**1023 -> true mass = 6.0 (favors {{0,1},{2,3}} by +3.0 vs -3.0).
    # Layer 1 (symmetric, scale_exp=0) has edges (0,2) and (1,3) with weight 1.0
    # -> mass = 4.0 (favors {{0,2},{1,3}} by +2.0 vs -2.0).
    # With scale_exp=1: {{0,1},{2,3}} has Q=+1.0 (unique optimum); without
    # scale_exp (mass 3.0 < 4.0): {{0,2},{1,3}} would wrongly win with Q=+0.5.
    arc4 = sparse.csr_matrix(([1.5 * (2.0**1023), 1.5 * (2.0**1023)], ([0, 2], [1, 3])), shape=(4, 4), dtype=np.float64)
    other4 = sparse.csr_matrix(([1.0, 1.0, 1.0, 1.0], ([0, 2, 1, 3], [2, 0, 3, 1])), shape=(4, 4), dtype=np.float64)
    with pytest.warns(UserWarning, match="not symmetric"):
        res4 = leiden_multiplex(
            [arc4, other4],
            [1.0, 1.0],
            [2.0**-1023, 1.0],
            use_weights=True,
            n_iterations=2,
            rng=np.random.default_rng(0),
        )
    assert res4.n_clusters == 2
    assert res4.membership[0] == res4.membership[1]
    assert res4.membership[2] == res4.membership[3]
    assert res4.membership[0] != res4.membership[2]
    assert res4.quality == pytest.approx(1.0)

    # Mirrored case with layer_weight=2.0 on other4 (mass 8.0 > 6.0):
    # With exact scale_exp=1: {{0,2},{1,3}} wins uniquely with Q=+1.0.
    # If scale_exp were doubled (mass 12.0 > 8.0), {{0,1},{2,3}} would wrongly win.
    with pytest.warns(UserWarning, match="not symmetric"):
        res4_mirror = leiden_multiplex(
            [arc4, other4],
            [1.0, 1.0],
            [2.0**-1023, 2.0],
            use_weights=True,
            n_iterations=2,
            rng=np.random.default_rng(0),
        )
    assert res4_mirror.n_clusters == 2
    assert res4_mirror.membership[0] == res4_mirror.membership[2]
    assert res4_mirror.membership[1] == res4_mirror.membership[3]
    assert res4_mirror.membership[0] != res4_mirror.membership[1]
    assert res4_mirror.quality == pytest.approx(1.0)


def test_multiplex_cancelling_huge_layer_qualities():
    # Two identical symmetric 1e308 layers (vol = 2e308 > DBL_MAX) with
    # resolutions [0, 2] have individual quality terms +2e308 and -2e308 whose
    # exact sum is 0.0 (must not overflow float64 during summation).
    huge = sparse.csr_matrix(([1e308, 1e308], ([0, 1], [1, 0])), shape=(2, 2), dtype=np.float64)
    res0 = leiden_multiplex(
        [huge, huge],
        [0.0, 2.0],
        [1.0, 1.0],
        use_weights=True,
        n_iterations=0,
        rng=np.random.default_rng(0),
        initial_membership=np.array([0, 0], dtype=np.int32),
    )
    assert res0.quality == 0.0

    res2 = leiden_multiplex(
        [huge, huge],
        [0.0, 2.0],
        [1.0, 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_array_equal(res2.membership, [0, 0])
    assert res2.quality == 0.0


def test_multiplex_hub_refine_zero_unique_targets():
    # Hub vertex 0 has deg = 299 > kMpxWideMaxDeg (256), weakly attached to a
    # dense 299-clique {1..299}. Local move places {1..299} in one community and
    # leaves hub 0 alone, so during mpx_refine hub 0 has P[u] != P[0] for every
    # neighbor -> h_n_uniq == 0. prop[0] must stay -1 (no stale target merge).
    n = 300
    rows, cols, vals = [], [], []
    # Dense clique on 1..299 with strong weight 10.0
    idx = np.arange(1, n, dtype=np.int32)
    u, v = np.meshgrid(idx, idx, indexing="ij")
    mask = u != v
    rows.append(u[mask])
    cols.append(v[mask])
    vals.append(np.full(int(mask.sum()), 10.0, dtype=np.float64))
    # Hub 0 connected to all 1..299 with very weak weight 1e-4
    rows.append(np.zeros(n - 1, dtype=np.int32))
    cols.append(idx)
    vals.append(np.full(n - 1, 1e-4, dtype=np.float64))
    rows.append(idx)
    cols.append(np.zeros(n - 1, dtype=np.int32))
    vals.append(np.full(n - 1, 1e-4, dtype=np.float64))
    g = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
        dtype=np.float64,
    )
    res = leiden_multiplex(
        [g, g],
        [2.0, 2.0],
        [1.0, 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    assert res.n_clusters >= 2
    assert np.all(res.membership[1:] != res.membership[0])


def test_multiplex_native_binding_rejects_host_arrays():
    indptr = cp.array([0, 1, 2], dtype=cp.int64)
    indices = cp.array([1, 0], dtype=cp.int32)
    data = cp.array([0.5, 0.5], dtype=cp.float64)
    k_norm = cp.array([[0.5], [0.5]], dtype=cp.float64)
    alpha = cp.array([1.0], dtype=cp.float64)
    labels_out = cp.empty(2, dtype=cp.int32)
    stream = cp.cuda.get_current_stream().ptr

    # Baseline GPU call succeeds.
    _leiden._ld.multiplex_leiden(indptr, indices, data, k_norm, alpha, 1, 0, None, labels_out, stream)

    # Host arrays for indices, data, k_norm, or labels_out must raise ValueError.
    with pytest.raises(ValueError, match="CUDA array"):
        _leiden._ld.multiplex_leiden(indptr, cp.asnumpy(indices), data, k_norm, alpha, 1, 0, None, labels_out, stream)
    with pytest.raises(ValueError, match="CUDA array"):
        _leiden._ld.multiplex_leiden(indptr, indices, cp.asnumpy(data), k_norm, alpha, 1, 0, None, labels_out, stream)
    with pytest.raises(ValueError, match="CUDA array"):
        _leiden._ld.multiplex_leiden(indptr, indices, data, cp.asnumpy(k_norm), alpha, 1, 0, None, labels_out, stream)
    with pytest.raises(ValueError, match="CUDA array"):
        _leiden._ld.multiplex_leiden(
            indptr, indices, data, k_norm, alpha, 1, 0, None, np.empty(2, dtype=np.int32), stream
        )


def test_multiplex_directed_validation(layers):
    rna, atac = layers
    adata = AnnData(shape=(4, 0), obsp={"rna": rna, "atac": atac})
    with pytest.raises(ValueError, match="one value per layer"):
        rsc.tl.leiden(adata, use=["obsp.rna", "obsp.atac"], directed=[True])
    with pytest.raises(ValueError, match="bool"):
        rsc.tl.leiden(adata, use=["obsp.rna", "obsp.atac"], directed=[1, 0])
    with pytest.raises(ValueError, match="scalar or sequence"):
        rsc.tl.leiden(adata, use=["obsp.rna", "obsp.atac"], directed="true")
    with pytest.raises(ValueError, match="multiple graphs"):
        rsc.tl.leiden(adata, use="obsp.rna", directed=[True])
    with pytest.raises(ValueError, match="same modality keys"):
        rsc.tl.leiden(adata, use=["obsp.rna", "obsp.atac"], directed={"rna": True, "atac": False})


@pytest.mark.parametrize("eps", [1.1 * (2.0**-125), 1.1 * (2.0**-73)], ids=["near_2m126", "near_2m74"])
def test_multiplex_near_quantum_move_gain_sign(eps):
    # 3-cell path 0--1--2 with weights (1.0, eps) and resolution=0.85:
    # k_norm[2] ~= eps / 2 (just above 2**-126 or at ~2**-74) must stay in K_f64
    # at full 53-bit float64 precision rather than rounding up to 1 quantum (2**-125),
    # which previously inflated the null-model penalty and flipped the move gain sign.
    path = sparse.csr_matrix(
        ([1.0, 1.0, eps, eps], ([0, 1, 1, 2], [1, 0, 2, 1])),
        shape=(3, 3),
        dtype=np.float64,
    )
    for seed in range(5):
        res = leiden_multiplex(
            [path, path],
            [0.85, 0.85],
            [1.0, 1.0],
            use_weights=True,
            n_iterations=2,
            rng=np.random.default_rng(seed),
        )
        np.testing.assert_array_equal(res.membership, [0, 0, 0])
        assert res.n_clusters == 1


def test_multiplex_exact_quality_top53_cancellation():
    # Two layers at ~2**1026 mass scale where pre-rounding mw * mv in float64
    # makes both masses identical (losing the 2**-104 term and reporting 0.0),
    # whereas exact Fraction(weight) * Fraction(scaled_vol) * Fraction(q) preserves
    # the exact representable difference -2**922.
    e0 = (1.0 + 2.0**-52) * (2.0**1022)
    e1 = 2.0**1022
    w0 = 8.0 * (1.0 + 2.0**-52)
    w1 = 8.0 * (1.0 + 2.0**-51)
    assert float(w0 * (1.0 + 2.0**-52)) == float(w1 * 1.0)
    g0 = sparse.csr_matrix(([e0, e0], ([0, 1], [1, 0])), shape=(2, 2), dtype=np.float64)
    g1 = sparse.csr_matrix(([e1, e1], ([0, 1], [1, 0])), shape=(2, 2), dtype=np.float64)
    res = leiden_multiplex(
        [g0, g1],
        [2.0, 0.0],
        [w0, w1],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_array_equal(res.membership, [0, 0])
    assert res.quality == -(2.0**922)


def test_multiplex_out_true_skips_overflowing_quality(layers):
    rna, atac = layers
    adata = AnnData(shape=(4, 0), obsp={"rna": (4 * rna) * 1e305, "atac": atac * 1e305})
    with pytest.raises(ValueError, match="exceeds float64 range"):
        rsc.tl.leiden(
            adata,
            use=["obsp.rna", "obsp.atac"],
            resolution=[1.5, 0.5],
            layer_weights=[2e10, 1e10],
            rng=0,
        )
    labels = rsc.tl.leiden(
        adata,
        use=["obsp.rna", "obsp.atac"],
        resolution=[1.5, 0.5],
        layer_weights=[2e10, 1e10],
        out=True,
        rng=0,
    )
    ref = rsc.tl.leiden(
        AnnData(shape=(4, 0), obsp={"rna": 4 * rna, "atac": atac}),
        use=["obsp.rna", "obsp.atac"],
        resolution=[1.5, 0.5],
        layer_weights=[2.0, 1.0],
        out=True,
        rng=0,
    )
    np.testing.assert_array_equal(labels.codes, ref.codes)


def test_multiplex_native_csr_and_label_validation():
    stream = cp.cuda.get_current_stream().ptr
    ip_ok = cp.array([0, 1, 2], dtype=cp.int64)
    ix_ok = cp.array([1, 0], dtype=cp.int32)
    da_ok = cp.array([0.5, 0.5], dtype=cp.float64)
    kn_ok = cp.array([[0.5], [0.5]], dtype=cp.float64)
    al_ok = cp.array([1.0], dtype=cp.float64)
    k_out = cp.empty(2, dtype=cp.float64)
    k_raw_ok = cp.array([0.5, 0.5], dtype=cp.float64)
    lbl_ok = cp.array([0, 0], dtype=cp.int32)
    out = cp.empty(2, dtype=cp.int32)

    bad_csrs = [
        (cp.array([1, 1, 2], dtype=cp.int64), ix_ok, da_ok),
        (cp.array([0, 1, 3], dtype=cp.int64), ix_ok, da_ok),
        (cp.array([0, 2, 1], dtype=cp.int64), ix_ok, da_ok),
        (ip_ok, cp.array([-1, 0], dtype=cp.int32), da_ok),
        (ip_ok, cp.array([2, 0], dtype=cp.int32), da_ok),
        (ip_ok, ix_ok, cp.array([-0.5, 0.5], dtype=cp.float64)),
        (ip_ok, ix_ok, cp.array([np.nan, 0.5], dtype=cp.float64)),
        (ip_ok, ix_ok, cp.array([np.inf, 0.5], dtype=cp.float64)),
    ]
    for ip, ix, da in bad_csrs:
        with pytest.raises(ValueError):
            _leiden._ld.multiplex_leiden(ip, ix, da, kn_ok, al_ok, 1, 0, None, out, stream)
        with pytest.raises(ValueError):
            _leiden._ld.multiplex_fuse([(ip, ix, da, True, 1.0, 0)], 2, stream)
        with pytest.raises(ValueError):
            _leiden._ld.multiplex_layer_stats(ip, ix, da, True, k_out, stream)
        with pytest.raises(ValueError):
            _leiden._ld.multiplex_layer_modularity(ip, ix, da, True, lbl_ok, 1, k_raw_ok, 1.0, 1.0, stream)

    # Invalid k_norm and alpha on multiplex_leiden
    for bad_kn in (cp.array([[-0.5], [0.5]], dtype=cp.float64), cp.array([[np.nan], [0.5]], dtype=cp.float64)):
        with pytest.raises(ValueError, match="k_norm"):
            _leiden._ld.multiplex_leiden(ip_ok, ix_ok, da_ok, bad_kn, al_ok, 1, 0, None, out, stream)
    for bad_al in (cp.array([-1.0], dtype=cp.float64), cp.array([np.nan], dtype=cp.float64)):
        with pytest.raises(ValueError, match="alpha"):
            _leiden._ld.multiplex_leiden(ip_ok, ix_ok, da_ok, kn_ok, bad_al, 1, 0, None, out, stream)

    # Out-of-range labels and invalid k_raw on multiplex_layer_modularity
    for bad_lbl in (cp.array([-1, 0], dtype=cp.int32), cp.array([0, 1], dtype=cp.int32)):
        with pytest.raises(ValueError, match="labels"):
            _leiden._ld.multiplex_layer_modularity(ip_ok, ix_ok, da_ok, True, bad_lbl, 1, k_raw_ok, 1.0, 1.0, stream)
    with pytest.raises(ValueError, match="k_raw"):
        _leiden._ld.multiplex_layer_modularity(
            ip_ok, ix_ok, da_ok, True, lbl_ok, 1, cp.array([-0.5, 0.5], dtype=cp.float64), 1.0, 1.0, stream
        )
    with pytest.raises(ValueError):
        _leiden._ld.multiplex_layer_modularity(ip_ok, ix_ok, da_ok, True, lbl_ok, 0, k_raw_ok, 1.0, 1.0, stream)


@pytest.mark.two_gpus
@pytest.mark.skipif(cp.cuda.runtime.getDeviceCount() < 2, reason="requires at least 2 GPUs")
def test_multiplex_native_bindings_reject_wrong_gpu():
    with cp.cuda.Device(1):
        ip1 = cp.array([0, 1, 2], dtype=cp.int64)
        ix1 = cp.array([1, 0], dtype=cp.int32)
        da1 = cp.array([0.5, 0.5], dtype=cp.float64)
        kn1 = cp.array([[0.5], [0.5]], dtype=cp.float64)
        al1 = cp.array([1.0], dtype=cp.float64)
        k_out1 = cp.empty(2, dtype=cp.float64)
        lbl1 = cp.array([0, 0], dtype=cp.int32)
        out1 = cp.empty(2, dtype=cp.int32)
    with cp.cuda.Device(0):
        stream = cp.cuda.get_current_stream().ptr
        ip0 = cp.array([0, 1, 2], dtype=cp.int64)
        ix0 = cp.array([1, 0], dtype=cp.int32)
        da0 = cp.array([0.5, 0.5], dtype=cp.float64)
        kn0 = cp.array([[0.5], [0.5]], dtype=cp.float64)
        al0 = cp.array([1.0], dtype=cp.float64)
        k_out0 = cp.empty(2, dtype=cp.float64)
        lbl0 = cp.array([0, 0], dtype=cp.int32)
        out0 = cp.empty(2, dtype=cp.int32)

        with pytest.raises(ValueError, match="device"):
            _leiden._ld.multiplex_leiden(ip1, ix0, da0, kn0, al0, 1, 0, None, out0, stream)
        with pytest.raises(ValueError, match="device"):
            _leiden._ld.multiplex_leiden(ip0, ix1, da0, kn0, al0, 1, 0, None, out0, stream)
        with pytest.raises(ValueError, match="device"):
            _leiden._ld.multiplex_leiden(ip0, ix0, da0, kn1, al0, 1, 0, None, out0, stream)
        with pytest.raises(ValueError, match="device"):
            _leiden._ld.multiplex_leiden(ip0, ix0, da0, kn0, al1, 1, 0, None, out0, stream)
        with pytest.raises(ValueError, match="device"):
            _leiden._ld.multiplex_leiden(ip0, ix0, da0, kn0, al0, 1, 0, None, out1, stream)

        with pytest.raises(ValueError, match="device"):
            _leiden._ld.multiplex_fuse([(ip1, ix0, da0, True, 1.0, 0)], 2, stream)
        with pytest.raises(ValueError, match="device"):
            _leiden._ld.multiplex_fuse([(ip0, ix1, da0, True, 1.0, 0)], 2, stream)
        with pytest.raises(ValueError, match="device"):
            _leiden._ld.multiplex_fuse([(ip0, ix0, da1, True, 1.0, 0)], 2, stream)

        with pytest.raises(ValueError, match="device"):
            _leiden._ld.multiplex_layer_stats(ip1, ix0, da0, True, k_out0, stream)
        with pytest.raises(ValueError, match="device"):
            _leiden._ld.multiplex_layer_stats(ip0, ix0, da0, True, k_out1, stream)

        with pytest.raises(ValueError, match="device"):
            _leiden._ld.multiplex_layer_modularity(ip1, ix0, da0, True, lbl0, 1, k_out0, 1.0, 1.0, stream)
        with pytest.raises(ValueError, match="device"):
            _leiden._ld.multiplex_layer_modularity(ip0, ix0, da0, True, lbl1, 1, k_out0, 1.0, 1.0, stream)
        with pytest.raises(ValueError, match="device"):
            _leiden._ld.multiplex_layer_modularity(ip0, ix0, da0, True, lbl0, 1, k_out1, 1.0, 1.0, stream)


def test_multiplex_contraction_preserves_subfloor_with_nonzero_kacc():
    # Contracting a (k_norm = 2**-72, k_acc != 0) with b (k_norm = 2**-75,
    # sub-floor k_sub != 0) creates super-vertex U with both k_acc[U] = 2**-72
    # and k_sub[U] = 2**-75. At level 1, bound pair V = {v0, v1} (k_norm = 2**-72,
    # bound via strong layer-1 edge so level-0 single-vertex polish cannot undo
    # a false level-1 merge) has edge weight (17/4) * (2**-72)**2 to U with gamma_0 = 4.0:
    #   true gain = (17/4 - 4*(1 + 1/8)) * 2**-144 = -(1/4)*2**-144 = -2**-146 < 0
    #   dropped-k_sub gain = (17/4 - 4*1) * 2**-144 = +2**-146 > 0 (false merge!).
    # Unrelated pair {6, 7} linked by a 0.1 layer-1 edge gives an O(1) quality gain
    # so Q_new > best_Q commits the level-1 result (without it, a ~2**-146 false
    # merge would leave Q_new == best_Q in fp64 and fall back to init!).
    # Vertices: 0=a, 1=b, 2=v0, 3=v1, 4=h0, 5=h1, 6=m0, 7=m1.
    a_k = 2.0**-72
    b_k = 2.0**-75
    w_av = 2.0 * (17.0 / 4.0) * (a_k * a_k)  # vol_0 == 2.0 -> e_t = (17/4)*a_k^2
    r0 = np.array([4, 5, 0, 4, 1, 4, 2, 5, 0, 2], dtype=np.int64)
    c0 = np.array([5, 4, 4, 0, 4, 1, 5, 2, 2, 0], dtype=np.int64)
    d0 = np.array([1.0, 1.0, 2.0 * a_k, 2.0 * a_k, 2.0 * b_k, 2.0 * b_k, 2.0 * a_k, 2.0 * a_k, w_av, w_av])
    layer0 = sparse.csr_matrix((d0, (r0, c0)), shape=(8, 8), dtype=np.float64)
    # Layer 1 binds {a, b} -> U and {v0, v1} -> V at level 1, and merges {6, 7} for O(1) dQ.
    layer1 = sparse.csr_matrix(
        ([1.0, 1.0, 1.0, 1.0, 0.1, 0.1], ([0, 1, 2, 3, 6, 7], [1, 0, 3, 2, 7, 6])),
        shape=(8, 8),
        dtype=np.float64,
    )
    init = np.array([0, 0, 1, 1, 2, 3, 4, 5], dtype=np.int32)

    for seed in range(4):
        res = leiden_multiplex(
            [layer0, layer1],
            [4.0, 0.0],
            [1.0, 1.0],
            use_weights=True,
            n_iterations=2,
            rng=np.random.default_rng(seed),
            initial_membership=init,
        )
        assert res.membership[6] == res.membership[7]
        assert res.membership[0] == res.membership[1]
        assert res.membership[2] == res.membership[3]
        assert res.membership[2] != res.membership[0]


def test_multiplex_move_delta_subfloor_leave_gain_no_cancellation():
    # Community 0 holds V1 (k_sub = 2**-80) and bound pair {V2 (k_sub = 2**-160), V3}.
    # Masses are mass_0 = 2.0 and mass_1 = 4.0 -> factor_0 = 0.5, alpha_0 = 0.5 * 4 = 2.0,
    # so pmag_0 = alpha_0 * kv * (ks + kv) = 2 * 2**-80 * 2**-79 = 2**-158.
    # V1 has a layer-1 edge to bound target pair T = {t0, t1} with fused weight
    # e_t = 2**-204 = 64 * DBL_EPSILON * pmag_0, so:
    #   mag = 2**-158 * (1 + 2**-46), 64 * DBL_EPSILON * mag = 2**-204 + 2**-250.
    # Naive rem_s_sub = max(ks_sub - kv_sub, 0) cancels 2**-80 - 2**-80 = 0.0,
    # yielding d = 2**-204 < 2**-204 + 2**-250 so V1 misses the improving move.
    # Exact top/rest K_rest_f64 preserves rem_s_sub = 2**-160, giving
    # d = 2**-204 + 2 * 2**-240 = 2**-204 + 2**-239 > 2**-204 + 2**-250 so V1 joins T.
    # Unrelated pair {7, 8} merges with O(1) dQ so Q_new > best_Q commits the result.
    # Vertices: 0=V1, 1=V2, 2=V3, 3=t0, 4=t1, 5=h0, 6=h1, 7=m0, 8=m1.
    k1 = 2.0**-80
    k2 = 2.0**-160
    w_tiny = 2.0**-500  # keeps init comm 0 union-connected
    r0 = np.array([5, 6, 0, 5, 1, 5, 0, 1], dtype=np.int64)
    c0 = np.array([6, 5, 5, 0, 5, 1, 1, 0], dtype=np.int64)
    d0 = np.array([1.0, 1.0, 2.0 * k1, 2.0 * k1, 2.0 * k2, 2.0 * k2, w_tiny, w_tiny], dtype=np.float64)
    layer0 = sparse.csr_matrix((d0, (r0, c0)), shape=(9, 9), dtype=np.float64)
    # vol_1 == 4.0 bit-exact (2 * (0.75 + 0.75 + 0.5)), so w_1 = 4 * 2**-204 -> e_t = 2**-204.
    w_v1_t0 = 4.0 * (2.0**-204)
    r1 = np.array([1, 2, 3, 4, 7, 8, 0, 3], dtype=np.int64)
    c1 = np.array([2, 1, 4, 3, 8, 7, 3, 0], dtype=np.int64)
    d1 = np.array([0.75, 0.75, 0.75, 0.75, 0.5, 0.5, w_v1_t0, w_v1_t0], dtype=np.float64)
    layer1 = sparse.csr_matrix((d1, (r1, c1)), shape=(9, 9), dtype=np.float64)
    init = np.array([0, 0, 0, 1, 1, 2, 3, 4, 5], dtype=np.int32)

    for seed in range(4):
        res = leiden_multiplex(
            [layer0, layer1],
            [4.0, 0.0],
            [1.0, 1.0],
            use_weights=True,
            n_iterations=1,
            rng=np.random.default_rng(seed),
            initial_membership=init,
        )
        assert res.membership[7] == res.membership[8]
        assert res.membership[1] == res.membership[2]
        assert res.membership[3] == res.membership[4]
        assert res.membership[0] == res.membership[3]
        assert res.membership[0] != res.membership[1]


def test_multiplex_subfloor_removal_preserves_smaller_survivor():
    # Community 0 holds bound pairs B = {b0, b1} (k_sub = 2**-80) and S = {s0, s1}
    # (k_sub = 2**-160). At level 1, B leaves comm 0 to join bound pair A = {a0, a1}
    # (layer-1 edge 0.1 < intra-pair 1.0 so the move happens at level 1). Incremental
    # K_f64 subtraction would compute 2**-80 - 2**-80 = 0.0 and erase S's 2**-160 mass,
    # letting bound pair D = {d0, d1} (k_sub = 2**-160) falsely merge into S at level 1
    # (where level-0 single-vertex polish cannot undo it!).
    # Vertices: 0=b0, 1=b1, 2=s0, 3=s1, 4=a0, 5=a1, 6=d0, 7=d1, 8=h0, 9=h1.
    k_big = 2.0**-80
    k_small = 2.0**-160
    w_ds = 2.0 * (2.0 * k_small * k_small)  # vol_0 == 2.0 -> e_t = 2 * 2**-320
    w_tiny = 2.0**-500  # connects {B, S} at init & activates D at level 1
    r0 = np.array([8, 9, 0, 8, 2, 8, 6, 9, 2, 6, 0, 2, 0, 6], dtype=np.int64)
    c0 = np.array([9, 8, 8, 0, 8, 2, 9, 6, 6, 2, 2, 0, 6, 0], dtype=np.int64)
    d0 = np.array(
        [
            1.0,
            1.0,
            2.0 * k_big,
            2.0 * k_big,
            2.0 * k_small,
            2.0 * k_small,
            2.0 * k_small,
            2.0 * k_small,
            w_ds,
            w_ds,
            w_tiny,
            w_tiny,
            w_tiny,
            w_tiny,
        ],
        dtype=np.float64,
    )
    layer0 = sparse.csr_matrix((d0, (r0, c0)), shape=(10, 10), dtype=np.float64)
    r1 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 0, 4], dtype=np.int64)
    c1 = np.array([1, 0, 3, 2, 5, 4, 7, 6, 4, 0], dtype=np.int64)
    d1 = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.1], dtype=np.float64)
    layer1 = sparse.csr_matrix((d1, (r1, c1)), shape=(10, 10), dtype=np.float64)
    init = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3, 4], dtype=np.int32)

    for seed in range(4):
        res = leiden_multiplex(
            [layer0, layer1],
            [4.0, 0.0],
            [1.0, 1.0],
            use_weights=True,
            n_iterations=1,
            rng=np.random.default_rng(seed),
            initial_membership=init,
        )
        assert res.membership[0] == res.membership[1] == res.membership[4] == res.membership[5]
        assert res.membership[2] == res.membership[3]
        assert res.membership[6] == res.membership[7]
        assert res.membership[2] != res.membership[0]
        assert res.membership[6] != res.membership[2]


def test_multiplex_refine_complement_strength_no_cancellation():
    # Parent S = {C1, C2, U1, U2, D} at level 1 (each a layer-1 bound pair so
    # level-0 single-vertex polish cannot undo a bad level-1 refinement merge).
    # In level-1 refinement round 0, C1+C2 -> C12 (k_sub = 2**-80) and U1+U2 -> U12
    # (k_sub = 2**-160), while D (k_sub = 2**-200) has edge w_cd = 2*2**-280 to C1
    # and stronger edges w_du = 10*2**-280 to U1, U2. After round 0:
    #   true rem_sub(C12) = 2**-160 + 2**-200 -> rhs = 2**-240 >> cut_sub(C12) -> well_conn[C12] = 0.
    #   naive K_parent_f64 - K_sub_f64 cancels 2**-80 - 2**-80 = 0.0 -> well_conn[C12] = 1 (bug!),
    #   admitting C12 as a receiver while U12 has well_conn[U12] = 0, falsely fusing D into C12.
    # Vertices: 0..1=C1, 2..3=C2, 4..5=U1, 6..7=U2, 8..9=D, 10=h0, 11=h1.
    k_c = 2.0**-80
    k_u = 2.0**-160
    k_d = 2.0**-200
    w_cd = 2.0 * (2.0 * (2.0**-280))  # vol_0 == 2.0 -> fused e(D, C1) = 2 * 2**-280
    w_du = 2.0 * (10.0 * (2.0**-280))  # fused e(D, U1/U2) = 10 * 2**-280
    r0 = np.array([10, 11, 0, 10, 4, 10, 8, 11, 8, 0, 8, 4, 8, 6], dtype=np.int64)
    c0 = np.array([11, 10, 10, 0, 10, 4, 11, 8, 0, 8, 4, 8, 6, 8], dtype=np.int64)
    d0 = np.array(
        [
            1.0,
            1.0,
            2.0 * k_c,
            2.0 * k_c,
            2.0 * k_u,
            2.0 * k_u,
            2.0 * k_d,
            2.0 * k_d,
            w_cd,
            w_cd,
            w_du,
            w_du,
            w_du,
            w_du,
        ],
        dtype=np.float64,
    )
    layer0 = sparse.csr_matrix((d0, (r0, c0)), shape=(12, 12), dtype=np.float64)
    r1 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 2, 4, 6], dtype=np.int64)
    c1 = np.array([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 2, 0, 6, 4], dtype=np.int64)
    d1 = np.array([1.0] * 10 + [0.05] * 4, dtype=np.float64)
    layer1 = sparse.csr_matrix((d1, (r1, c1)), shape=(12, 12), dtype=np.float64)
    init = np.array([0] * 10 + [1, 2], dtype=np.int32)

    # Deterministic seeds where C1+C2 -> C12 and U1+U2 -> U12 complete cleanly
    # (covering seeds where D waits for round 1 and tests well_conn[C12]).
    for seed in (2, 3, 4, 5, 7, 8, 10, 12, 14, 15, 17, 18):
        res = leiden_multiplex(
            [layer0, layer1],
            [1.0, 0.0],
            [1.0, 1.0],
            use_weights=True,
            n_iterations=1,
            rng=np.random.default_rng(seed),
            initial_membership=init,
        )
        assert res.membership[0] == res.membership[1] == res.membership[2] == res.membership[3]
        assert res.membership[4] == res.membership[5] == res.membership[6] == res.membership[7]
        assert res.membership[8] == res.membership[9]
        assert res.membership[8] == res.membership[4]
        assert res.membership[8] != res.membership[0]

    # Also verify cut_sub == 0 case: C12 (2**-80) and U12 (2**-160) in parent S
    # disconnected after bridge B leaves S to join anchor A.
    # Vertices: 0..1=C1, 2..3=C2, 4..5=U1, 6..7=U2, 8..9=B, 10..11=A, 12=h0, 13=h1.
    w_bridge = 2.0**-500
    rb0 = np.array([12, 13, 0, 12, 4, 12, 8, 0, 8, 4], dtype=np.int64)
    cb0 = np.array([13, 12, 12, 0, 12, 4, 0, 8, 4, 8], dtype=np.int64)
    db0 = np.array([1.0, 1.0, 2.0 * k_c, 2.0 * k_c, 2.0 * k_u, 2.0 * k_u, w_bridge, w_bridge, w_bridge, w_bridge])
    lb0 = sparse.csr_matrix((db0, (rb0, cb0)), shape=(14, 14), dtype=np.float64)
    rb1 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 2, 4, 6, 8, 10], dtype=np.int64)
    cb1 = np.array([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 2, 0, 6, 4, 10, 8], dtype=np.int64)
    db1 = np.array([1.0] * 12 + [0.05, 0.05, 0.05, 0.05, 0.1, 0.1], dtype=np.float64)
    lb1 = sparse.csr_matrix((db1, (rb1, cb1)), shape=(14, 14), dtype=np.float64)
    init_b = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 3], dtype=np.int32)
    res_b = leiden_multiplex(
        [lb0, lb1],
        [1.0, 0.0],
        [1.0, 1.0],
        use_weights=True,
        n_iterations=1,
        rng=np.random.default_rng(0),
        initial_membership=init_b,
    )
    assert res_b.membership[0] == res_b.membership[2]
    assert res_b.membership[4] == res_b.membership[6]
    assert res_b.membership[0] != res_b.membership[4]
    assert res_b.membership[8] == res_b.membership[10]


def test_multiplex_batch_guard_subfloor_no_cancellation():
    # Two bound-pair movers V1 (k_sub = 2**-80, gain = 0.25 * 2**-240) and
    # V2 (k_sub = 2**-160, winner, gain = 0.30 * 2**-240) propose to merge into
    # T0 (k_0 ~ 2**-240) simultaneously at level 1. Cross-penalty is 1.0 * 2**-240,
    # so joint delta-Q/2 = (0.25 + 0.30 - 1.0) * 2**-240 = -0.45 * 2**-240 < 0.
    # Naive batch_k_f64 - kv_sub cancels 2**-80 - 2**-80 = 0.0 for V1, letting V1
    # commit with V2 and decreasing quality; top/rest keeps other_sub(V1) = 2**-160
    # so V1 is deferred and only V2 merges into T0 (quality strictly improves).
    # Vertices: 0..1=T0, 2..3=V1, 4..5=V2, 6=h0, 7=h1.
    k1 = 2.0**-80
    k2 = 2.0**-160
    w1 = 2.0 * (0.25 * (2.0**-240))  # vol_0 == 2.0 -> fused e(V1, T0) = 0.25 * 2**-240
    w2 = 2.0 * (0.30 * (2.0**-240))  # fused e(V2, T0) = 0.30 * 2**-240
    r0 = np.array([6, 7, 2, 6, 4, 6, 2, 0, 4, 0], dtype=np.int64)
    c0 = np.array([7, 6, 6, 2, 6, 4, 0, 2, 0, 4], dtype=np.int64)
    d0 = np.array([1.0, 1.0, 2.0 * k1, 2.0 * k1, 2.0 * k2, 2.0 * k2, w1, w1, w2, w2], dtype=np.float64)
    layer0 = sparse.csr_matrix((d0, (r0, c0)), shape=(8, 8), dtype=np.float64)
    r1 = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    c1 = np.array([1, 0, 3, 2, 5, 4], dtype=np.int64)
    d1 = np.ones(6, dtype=np.float64)
    layer1 = sparse.csr_matrix((d1, (r1, c1)), shape=(8, 8), dtype=np.float64)
    init = np.array([0, 0, 1, 1, 2, 2, 3, 4], dtype=np.int32)

    init_res = leiden_multiplex(
        [layer0, layer1],
        [1.0, 0.0],
        [1.0, 1.0],
        use_weights=True,
        n_iterations=0,
        rng=np.random.default_rng(0),
        initial_membership=init,
    )
    for seed in range(24):
        res = leiden_multiplex(
            [layer0, layer1],
            [1.0, 0.0],
            [1.0, 1.0],
            use_weights=True,
            n_iterations=1,
            rng=np.random.default_rng(seed),
            initial_membership=init,
        )
        assert res.quality > init_res.quality
        assert res.membership[0] == res.membership[1] == res.membership[4] == res.membership[5]
        assert res.membership[2] == res.membership[3]
        assert res.membership[2] != res.membership[0]


@pytest.mark.parametrize("device", [False, True])
def test_multiplex_restrict_to_validation_and_full_initial_membership(device):
    rna = sparse.csr_matrix(
        [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    atac = sparse.csr_matrix(
        [[0.0, 0.5, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.5], [0.0, 0.0, 0.5, 0.0]],
        dtype=np.float32,
    )
    sp = gpu_sparse if device else sparse
    xp = cp if device else np

    # Non-CSR/CSC sparse formats (e.g. COO) in either layer must raise ValueError with restrict_to.
    for g0, g1 in ((sp.csr_matrix(rna), sp.coo_matrix(atac)), (sp.coo_matrix(rna), sp.csr_matrix(atac))):
        adata_coo = AnnData(shape=(4, 0))
        adata_coo.obsp._data["rna"] = g0
        adata_coo.obsp._data["atac"] = g1
        adata_coo.obs["g"] = pd.Categorical(["a", "a", "b", "b"])
        with pytest.raises(ValueError, match="CSR and CSC"):
            rsc.tl.leiden(adata_coo, use=["obsp.rna", "obsp.atac"], restrict_to=("g", ["a"]), out=True)

    # Malformed CSC in layer 0 or layer 1 must be rejected with ValueError before tocsr()/slicing.
    bad_csc = sp.csc_matrix(atac)
    bad_csc.indices = xp.asarray([-1, 0, 3, 2], dtype=np.int32)
    for g0, g1 in ((sp.csr_matrix(rna), bad_csc), (bad_csc, sp.csr_matrix(rna))):
        adata_bad = AnnData(shape=(4, 0), obsp={"rna": g0, "atac": g1})
        adata_bad.obs["g"] = pd.Categorical(["a", "a", "b", "b"])
        with pytest.raises(ValueError, match="out of range"):
            rsc.tl.leiden(adata_bad, use=["obsp.rna", "obsp.atac"], restrict_to=("g", ["a"]), out=True)

    # Full-length initial_membership (NumPy, list, CuPy) matches restricted-length initial_membership.
    adata = AnnData(shape=(4, 0), obsp={"rna": sp.csr_matrix(rna), "atac": sp.csr_matrix(atac)})
    adata.obs["g"] = pd.Categorical(["a", "a", "b", "b"])
    full_init = np.array([0, 1, 5, 6], dtype=np.int32)
    sub_init = np.array([0, 1], dtype=np.int32)
    sub_labels = rsc.tl.leiden(
        adata,
        use=["obsp.rna", "obsp.atac"],
        restrict_to=("g", ["a"]),
        initial_membership=sub_init,
        out=True,
        rng=0,
    )
    for init_arg in (full_init, full_init.tolist(), cp.asarray(full_init)):
        full_labels = rsc.tl.leiden(
            adata,
            use=["obsp.rna", "obsp.atac"],
            restrict_to=("g", ["a"]),
            initial_membership=init_arg,
            out=True,
            rng=0,
        )
        np.testing.assert_array_equal(full_labels.to_numpy(), sub_labels.to_numpy())
    with pytest.raises(ValueError, match="initial_membership"):
        rsc.tl.leiden(
            adata,
            use=["obsp.rna", "obsp.atac"],
            restrict_to=("g", ["a"]),
            initial_membership=np.array([0, 1, 2], dtype=np.int32),
            out=True,
        )


@pytest.mark.parametrize("device", [False, True])
def test_multiplex_canonicalize_prescaled_fp64_layer(device):
    # Layer 0 has duplicate large FP64 entries (max_weight >= DBL_MAX / (4 * nnz))
    # triggering _canonicalize()'s FP64 pre-scaling (both lossy_threshold == 0 and
    # lossy_threshold > 0 paths) paired with a normal-scale layer 1. Verify scale_exp
    # is propagated so clustering and quality match the exact unscaled reference.
    big = float(np.ldexp(1.0, 1022))
    med = float(np.ldexp(1.0, 1021))
    # 5-vertex symmetric graph with duplicate (0, 1) and (1, 0) large weights.
    huge_nonlossy = sparse.csr_matrix(
        (
            np.array([big, big, med, big, big, med, med, med], dtype=np.float64),
            np.array([1, 1, 2, 0, 0, 0, 4, 3], dtype=np.int32),
            np.array([0, 3, 5, 6, 7, 8], dtype=np.int32),
        ),
        shape=(5, 5),
    )
    ref_nonlossy = sparse.csr_matrix(
        (
            np.array([4.0, 1.0, 4.0, 1.0, 1.0, 1.0], dtype=np.float64),
            np.array([1, 2, 0, 0, 4, 3], dtype=np.int32),
            np.array([0, 2, 3, 4, 5, 6], dtype=np.int32),
        ),
        shape=(5, 5),
    )
    normal_l1 = sparse.csr_matrix(
        (
            np.array([1.0, 1.0, 3.0, 3.0, 2.0, 2.0], dtype=np.float64),
            np.array([2, 0, 3, 2, 4, 3], dtype=np.int32),
            np.array([0, 1, 1, 3, 5, 6], dtype=np.int32),
        ),
        shape=(5, 5),
    )
    conv = gpu_sparse.csr_matrix if device else (lambda m: m)
    # Match exact layer-0 mass w_0 * vol_0 = 24.0:
    # ref_nonlossy has vol_0 = 12.0 (w_0 = 2.0); huge_nonlossy is scaled by 2**1021
    # (vol_0 = 12.0 * 2**1021), so w_0 = 2.0**-1020 gives the identical mass ratio.
    # Competing cross-component edge (2, 3) in normal_l1 flips membership if
    # layer 0's scale_exp is dropped or mis-scaled.
    ref = leiden_multiplex(
        [conv(ref_nonlossy), conv(normal_l1)],
        [1.0, 1.0],
        [2.0, 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    mis_scaled = leiden_multiplex(
        [conv(ref_nonlossy), conv(normal_l1)],
        [1.0, 1.0],
        [1e-6, 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    assert not np.array_equal(mis_scaled.membership, ref.membership)
    got = leiden_multiplex(
        [conv(huge_nonlossy), conv(normal_l1)],
        [1.0, 1.0],
        [float(np.ldexp(1.0, -1020)), 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_array_equal(got.membership, ref.membership)
    np.testing.assert_allclose(got.modularity, ref.modularity, rtol=1e-12, atol=1e-12)
    assert got.quality == pytest.approx(ref.quality, rel=1e-12, abs=1e-12)

    # Lossy-threshold path: place s_tiny (< lossy_threshold) as a duplicate on
    # the (0, 1)/(1, 0) large edges so lossy_threshold > 0 exercises the
    # small_out symmetry check in _canonicalize while keeping the coalesced layer
    # within float64 dynamic range.
    s_tiny = float(np.nextafter(0.0, 1.0))
    huge_lossy = sparse.csr_matrix(
        (
            np.array([big, big, s_tiny, med, big, big, s_tiny, med, med, med], dtype=np.float64),
            np.array([1, 1, 1, 2, 0, 0, 0, 0, 4, 3], dtype=np.int32),
            np.array([0, 4, 7, 8, 9, 10], dtype=np.int32),
        ),
        shape=(5, 5),
    )
    got_lossy = leiden_multiplex(
        [conv(huge_lossy), conv(normal_l1)],
        [1.0, 1.0],
        [float(np.ldexp(1.0, -1020)), 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_array_equal(got_lossy.membership, ref.membership)
    np.testing.assert_allclose(got_lossy.modularity, ref.modularity, rtol=1e-12, atol=1e-12)
    assert got_lossy.quality == pytest.approx(ref.quality, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("device", [False, True])
def test_multiplex_prescaled_duplicate_vs_precoalesced_quality(device):
    """Duplicate vs precoalesced prescaled FP64 layers match bit-for-bit on labels, modularity, and quality."""
    conv = gpu_sparse.csr_matrix if device else (lambda m: m)
    normal_l1 = sparse.csr_matrix(
        (
            np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float64),
            np.array([2, 0, 4, 3], dtype=np.int32),
            np.array([0, 1, 1, 2, 3, 4], dtype=np.int32),
        ),
        shape=(5, 5),
    )

    big = float(np.ldexp(1.0, 1023))
    med = float(2.5 * np.ldexp(1.0, 970))
    tiny = float(np.nextafter(0.0, 1.0))

    # Case 1a: stored-order [2**-801, 2**-801, 2**-800, 2**-747] duplicates across cutoff
    # (spanning > float64 dynamic range relative to 2**1023; exercised via zero-weight layer
    # ingestion & modularity reporting with and without subnormal DBL_TRUE_MIN).
    w_small = float(np.ldexp(1.0, -801))
    w_mid = float(np.ldexp(1.0, -800))
    w_hi = float(np.ldexp(1.0, -747))
    expected_sum = float(np.nextafter(w_hi, np.inf))

    for with_subnormal in (False, True):
        if with_subnormal:
            dup_data = [big, med, big, tiny, w_small, w_small, w_mid, w_hi, expected_sum, med, tiny]
            dup_idx = [1, 4, 0, 4, 3, 3, 3, 3, 2, 0, 1]
            dup_ptr = [0, 2, 4, 8, 9, 11]
            ref_data = [big, med, big, tiny, expected_sum, expected_sum, med, tiny]
            ref_idx = [1, 4, 0, 4, 3, 2, 0, 1]
            ref_ptr = [0, 2, 4, 5, 6, 8]
        else:
            dup_data = [big, med, big, w_small, w_small, w_mid, w_hi, expected_sum, med]
            dup_idx = [1, 4, 0, 3, 3, 3, 3, 2, 0]
            dup_ptr = [0, 2, 3, 7, 8, 9]
            ref_data = [big, med, big, expected_sum, expected_sum, med]
            ref_idx = [1, 4, 0, 3, 2, 0]
            ref_ptr = [0, 2, 3, 4, 5, 6]
        dup_mat = sparse.csr_matrix(
            (
                np.array(dup_data, dtype=np.float64),
                np.array(dup_idx, dtype=np.int32),
                np.array(dup_ptr, dtype=np.int32),
            ),
            shape=(5, 5),
        )
        ref_mat = sparse.csr_matrix(
            (
                np.array(ref_data, dtype=np.float64),
                np.array(ref_idx, dtype=np.int32),
                np.array(ref_ptr, dtype=np.int32),
            ),
            shape=(5, 5),
        )
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            got = leiden_multiplex(
                [conv(dup_mat), conv(normal_l1)],
                [1.0, 1.0],
                [0.0, 1.0],
                use_weights=True,
                n_iterations=2,
                rng=np.random.default_rng(0),
            )
        assert not [w for w in record if "not symmetric" in str(w.message)]
        ref = leiden_multiplex(
            [conv(ref_mat), conv(normal_l1)],
            [1.0, 1.0],
            [0.0, 1.0],
            use_weights=True,
            n_iterations=2,
            rng=np.random.default_rng(0),
        )
        np.testing.assert_array_equal(got.membership, ref.membership)
        np.testing.assert_array_equal(got.modularity, ref.modularity)
        assert got.quality == ref.quality

    # Case 1b: active prescaled stored-order duplicate sum [2**600, 2**600, 2**601, 2**654]
    # stays within float64 dynamic range relative to 2**1023 and yields non-zero public quality.
    ws = float(np.ldexp(1.0, 600))
    wm = float(np.ldexp(1.0, 601))
    wh = float(np.ldexp(1.0, 654))
    es = float(np.nextafter(wh, np.inf))
    dup_act = sparse.csr_matrix(
        (
            np.array([big, med, big, ws, ws, wm, wh, es, med], dtype=np.float64),
            np.array([1, 4, 0, 3, 3, 3, 3, 2, 0], dtype=np.int32),
            np.array([0, 2, 3, 7, 8, 9], dtype=np.int32),
        ),
        shape=(5, 5),
    )
    ref_act = sparse.csr_matrix(
        (
            np.array([big, med, big, es, es, med], dtype=np.float64),
            np.array([1, 4, 0, 3, 2, 0], dtype=np.int32),
            np.array([0, 2, 3, 4, 5, 6], dtype=np.int32),
        ),
        shape=(5, 5),
    )
    w0 = float(np.ldexp(1.0, -1022))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got_act = leiden_multiplex(
            [conv(dup_act), conv(normal_l1)],
            [1.5, 1.0],
            [w0, 1.0],
            use_weights=True,
            n_iterations=2,
            rng=np.random.default_rng(0),
        )
    assert not [w for w in record if "not symmetric" in str(w.message)]
    exp_act = leiden_multiplex(
        [conv(ref_act), conv(normal_l1)],
        [1.5, 1.0],
        [w0, 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    assert got_act.quality != 0.0
    np.testing.assert_array_equal(got_act.membership, exp_act.membership)
    np.testing.assert_array_equal(got_act.modularity, exp_act.modularity)
    assert got_act.quality == exp_act.quality

    # Case 2: 39 high-magnitude duplicates on (0, 1)/(1, 0) where max_weight >= DBL_MAX / (4 * nnz)
    # triggers prescaling while the unscaled 39-way sum stays finite (< DBL_MAX).
    w39 = float(np.ldexp(1.0, 1018))
    k_dup = 39
    dup39_data = [w39] * k_dup + [w39] * k_dup + [w39, w39]
    dup39_idx = [1] * k_dup + [0] * k_dup + [4, 3]
    dup39_ptr = [0, k_dup, 2 * k_dup, 2 * k_dup, 2 * k_dup + 1, 2 * k_dup + 2]
    dup39 = sparse.csr_matrix(
        (
            np.array(dup39_data, dtype=np.float64),
            np.array(dup39_idx, dtype=np.int32),
            np.array(dup39_ptr, dtype=np.int32),
        ),
        shape=(5, 5),
    )
    ref39 = sparse.csr_matrix(
        (
            np.array([k_dup * w39, k_dup * w39, w39, w39], dtype=np.float64),
            np.array([1, 0, 4, 3], dtype=np.int32),
            np.array([0, 1, 2, 2, 3, 4], dtype=np.int32),
        ),
        shape=(5, 5),
    )
    w0_39 = float(np.ldexp(1.0, -1018))
    got39 = leiden_multiplex(
        [conv(dup39), conv(normal_l1)],
        [1.0, 1.0],
        [w0_39, 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    exp39 = leiden_multiplex(
        [conv(ref39), conv(normal_l1)],
        [1.0, 1.0],
        [w0_39, 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    assert got39.quality != 0.0
    np.testing.assert_array_equal(got39.membership, exp39.membership)
    np.testing.assert_array_equal(got39.modularity, exp39.modularity)
    assert got39.quality == exp39.quality


def test_multiplex_unit_star_2049_touched_slab_clearing():
    # 2,049-vertex unit star stresses multi-block concurrent touched-community
    # clearing in both mpx_clear_touched_comm_slab_kernel and
    # mpx_refine_clear_touched_slab_kernel (checked under compute-sanitizer racecheck).
    n = 2049
    leaves = np.arange(1, n, dtype=np.int64)
    hub = np.zeros(n - 1, dtype=np.int64)
    rows = np.concatenate([hub, leaves])
    cols = np.concatenate([leaves, hub])
    vals = np.ones(rows.size, dtype=np.float64)
    star = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)

    res_a = leiden_multiplex(
        [star, star],
        [1.0, 1.0],
        [1.0, 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    res_b = leiden_multiplex(
        [star, star],
        [1.0, 1.0],
        [1.0, 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_array_equal(res_a.membership, res_b.membership)
    assert res_a.n_clusters >= 1
    assert np.isfinite(res_a.quality)

    # Also exercise the sub-floor batch_top_*/rest_f64 / incoming_top_*/rest_f64 clearing path on the star.
    vals_sub = vals.copy()
    vals_sub[0] = 2.0**-80
    vals_sub[n - 1] = 2.0**-80
    star_sub = sparse.csr_matrix((vals_sub, (rows, cols)), shape=(n, n), dtype=np.float64)
    res_sub = leiden_multiplex(
        [star_sub, star],
        [1.0, 1.0],
        [1.0, 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    assert res_sub.n_clusters >= 1
    assert np.isfinite(res_sub.quality)


def test_multiplex_fuse_heavy_explicit_stream_scratch_lifetime():
    # 2 vertices with 17 one-edge layers (> kFuseMaxInlineLayers = 16) forces
    # the heavy fusion path in run_multiplex_fuse_impl. Launching on an explicit
    # non-blocking CuPy stream distinct from CuPy's current allocation stream
    # verifies heavy-reduce scratch buffers are synchronized on stream `s` before
    # being returned to CuPy's memory pool.
    ip = cp.array([0, 1, 2], dtype=cp.int32)
    ix = cp.array([1, 0], dtype=cp.int32)
    da = cp.array([1.0, 1.0], dtype=cp.float64)
    cp.cuda.runtime.deviceSynchronize()

    layers = [(ip, ix, da, True, float(l + 1), 0) for l in range(17)]
    expected_w = float(sum(range(1, 18)))
    stream = cp.cuda.Stream(non_blocking=True)
    for _ in range(8):
        out_ip, out_ix, out_w = _leiden._ld.multiplex_fuse(layers, 2, stream.ptr)
        # Immediately allocate and overwrite pooled memory on the default stream
        # while the explicit stream may still be in flight if sync were missing.
        clobber = cp.full(1024, -1, dtype=cp.int64)
        stream.synchronize()
        del clobber
        np.testing.assert_array_equal(cp.asnumpy(out_ip), [0, 1, 2])
        np.testing.assert_array_equal(cp.asnumpy(out_ix), [1, 0])
        np.testing.assert_allclose(cp.asnumpy(out_w), [expected_w, expected_w], rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device", [False, True])
def test_multiplex_restrict_to_mismatched_shape_and_strided_cupy_csc(device):
    adj4 = sparse.csr_matrix(
        [
            [0.0, 1.0, 5.0, 0.0],
            [1.0, 0.0, 0.0, 2.0],
            [5.0, 0.0, 0.0, 3.0],
            [0.0, 2.0, 3.0, 0.0],
        ],
        dtype=np.float64,
    )
    adj2 = sparse.csr_matrix([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    sp = gpu_sparse if device else sparse

    # Mismatched layer shape in layer 0 or layer 1 must raise ValueError before slicing.
    for g0, g1 in ((sp.csr_matrix(adj2), sp.csr_matrix(adj4)), (sp.csr_matrix(adj4), sp.csr_matrix(adj2))):
        adata_bad = AnnData(shape=(4, 0))
        adata_bad.obsp._data["rna"] = g0
        adata_bad.obsp._data["atac"] = g1
        adata_bad.obs["g"] = pd.Categorical(["a", "b", "a", "b"])
        with pytest.raises(ValueError, match=r"\(4, 4\).*\(2, 2\)"):
            rsc.tl.leiden(adata_bad, use=["obsp.rna", "obsp.atac"], restrict_to=("g", ["a"]), out=True)

    # Strided/reversed CuPy CSC layers work both with and without restrict_to.
    if device:
        adj4_csc = adj4.tocsc()
        strided_csc = gpu_sparse.csc_matrix(adj4_csc)
        strided_csc.data = cp.array(adj4_csc.data[::-1], dtype=np.float64)[::-1]
        strided_csc.indices = cp.array(adj4_csc.indices[::-1], dtype=np.int32)[::-1]
        strided_csc.indptr = cp.array(adj4_csc.indptr[::-1], dtype=np.int32)[::-1]
        assert not strided_csc.data.flags.c_contiguous

        adata_ref = AnnData(
            shape=(4, 0),
            obsp={"rna": gpu_sparse.csr_matrix(adj4), "atac": gpu_sparse.csr_matrix(adj4)},
            obs=pd.DataFrame({"g": pd.Categorical(["a", "b", "a", "b"])}),
        )
        ref_full = rsc.tl.leiden(adata_ref, use=["obsp.rna", "obsp.atac"], out=True, rng=0)
        ref_sub = rsc.tl.leiden(adata_ref, use=["obsp.rna", "obsp.atac"], restrict_to=("g", ["a"]), out=True, rng=0)

        for g0, g1 in ((strided_csc, gpu_sparse.csr_matrix(adj4)), (gpu_sparse.csr_matrix(adj4), strided_csc)):
            adata_s = AnnData(
                shape=(4, 0),
                obsp={"rna": g0, "atac": g1},
                obs=pd.DataFrame({"g": pd.Categorical(["a", "b", "a", "b"])}),
            )
            got_full = rsc.tl.leiden(adata_s, use=["obsp.rna", "obsp.atac"], out=True, rng=0)
            got_sub = rsc.tl.leiden(adata_s, use=["obsp.rna", "obsp.atac"], restrict_to=("g", ["a"]), out=True, rng=0)
            np.testing.assert_array_equal(got_full.to_numpy(), ref_full.to_numpy())
            np.testing.assert_array_equal(got_sub.to_numpy(), ref_sub.to_numpy())


def test_multiplex_restrict_to_dask_non_csr_and_mixed_index_dtypes():
    """Multiplex restrict_to rejects Dask/COO/LIL/int16 before slicing and supports mixed int64/int32 CuPy sparse."""
    da = pytest.importorskip("dask.array")
    adj4 = sparse.csr_matrix(
        [
            [0.0, 1.0, 5.0, 0.0],
            [1.0, 0.0, 0.0, 2.0],
            [5.0, 0.0, 0.0, 3.0],
            [0.0, 2.0, 3.0, 0.0],
        ],
        dtype=np.float64,
    )
    obs = pd.DataFrame({"g": pd.Categorical(["a", "b", "a", "b"])})
    dask_adj = da.from_array(adj4.toarray(), chunks=(2, 2))
    for g0, g1 in ((dask_adj, adj4), (adj4, dask_adj)):
        adata = AnnData(shape=(4, 0), obs=obs.copy())
        adata.obsp._data["rna"] = g0
        adata.obsp._data["atac"] = g1
        with pytest.raises(TypeError, match="Dask"):
            rsc.tl.leiden(adata, use=["obsp.rna", "obsp.atac"], restrict_to=("g", ["a"]), out=True)

    for bad_fmt in (
        sparse.coo_matrix(adj4),
        gpu_sparse.coo_matrix(gpu_sparse.csr_matrix(adj4)),
        sparse.lil_matrix(adj4),
    ):
        for g0, g1 in ((bad_fmt, adj4), (adj4, bad_fmt)):
            adata = AnnData(shape=(4, 0), obs=obs.copy())
            adata.obsp._data["rna"] = g0
            adata.obsp._data["atac"] = g1
            with pytest.raises(ValueError, match="CSR and CSC"):
                rsc.tl.leiden(adata, use=["obsp.rna", "obsp.atac"], restrict_to=("g", ["a"]), out=True)

    # Mixed int64/int32 CuPy CSR and CSC work in both layer 0 and layer 1 under restrict_to.
    ref_adata = AnnData(
        shape=(4, 0),
        obsp={"rna": gpu_sparse.csr_matrix(adj4), "atac": gpu_sparse.csr_matrix(adj4)},
        obs=obs.copy(),
    )
    ref_sub = rsc.tl.leiden(ref_adata, use=["obsp.rna", "obsp.atac"], restrict_to=("g", ["a"]), out=True, rng=0)
    for cls, src in ((gpu_sparse.csr_matrix, adj4), (gpu_sparse.csc_matrix, adj4.tocsc())):
        mixed = cls(src)
        mixed.indptr = cp.asarray(src.indptr, dtype=cp.int64)
        mixed.indices = cp.asarray(src.indices, dtype=cp.int32)
        mixed.data = cp.asarray(src.data, dtype=cp.float64)
        for g0, g1 in ((mixed, gpu_sparse.csr_matrix(adj4)), (gpu_sparse.csr_matrix(adj4), mixed)):
            adata = AnnData(shape=(4, 0), obsp={"rna": g0, "atac": g1}, obs=obs.copy())
            got_sub = rsc.tl.leiden(adata, use=["obsp.rna", "obsp.atac"], restrict_to=("g", ["a"]), out=True, rng=0)
            np.testing.assert_array_equal(got_sub.to_numpy(), ref_sub.to_numpy())


def test_mpx_devbuf_cleanup_no_gil_deadlock_with_host_callback():
    """Unwinding MpxDevBuf on OOM with a guaranteed-pending Python host callback must not deadlock."""
    script = """
import sys
import cupy as cp
import numpy as np
from rapids_singlecell.tools import _leiden

sys.setswitchinterval(1000.0)
stream = cp.cuda.Stream(non_blocking=True)
cb_ran = []
n = 5
ip = cp.array([0, 1, 2, 3, 4, 4], dtype=cp.int64)
ix = cp.array([1, 0, 3, 2], dtype=cp.int32)
da = cp.array([1.0, 1.0, 1.0, 1.0], dtype=cp.float64)
k_norm = cp.full((n, 1), 0.2, dtype=cp.float64)
alpha = cp.array([1.0], dtype=cp.float64)
labels_out = cp.empty(n, dtype=cp.int32)
cp.cuda.runtime.deviceSynchronize()

orig_empty = cp.empty
alloc_n = 0
cb_was_pending_at_oom = False


def fail_on_second_u8(shape, dtype=float, *args, **kwargs):
    global alloc_n, cb_was_pending_at_oom
    if np.dtype(dtype) == np.uint8:
        alloc_n += 1
        if alloc_n == 2:
            stream.add_callback(lambda _s, _status, arg: cb_ran.append(arg), "done")
            cb_was_pending_at_oom = len(cb_ran) == 0
            raise MemoryError("injected OOM")
    return orig_empty(shape, dtype, *args, **kwargs)


cp.empty = fail_on_second_u8
try:
    _leiden._ld.multiplex_leiden(ip, ix, da, k_norm, alpha, 2, 0, None, labels_out, stream.ptr)
except MemoryError as err:
    assert "injected OOM" in str(err)
    assert cb_was_pending_at_oom, "callback completed before OOM was raised"
    assert cb_ran == ["done"], f"callback did not run during MpxDevBuf cleanup: {cb_ran}"
else:
    raise AssertionError("expected injected MemoryError")
finally:
    cp.empty = orig_empty
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, (
        f"subprocess failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_multiplex_native_bindings_strided_inputs():
    """Direct native bindings retain converted temporary arrays for strided inputs past final GPU sync."""
    n = 65
    rows = np.concatenate([np.arange(n), np.arange(n)])
    cols = np.concatenate([(np.arange(n) + 1) % n, (np.arange(n) - 1) % n])
    ring = sparse.csr_matrix((np.ones(2 * n, dtype=np.float64), (rows, cols)), shape=(n, n))
    ip = cp.asarray(ring.indptr, dtype=cp.int64)
    ix = cp.asarray(ring.indices, dtype=cp.int32)
    da = cp.asarray(ring.data, dtype=cp.float64)
    k_norm = cp.full((n, 1), 1.0 / n, dtype=cp.float64)
    alpha = cp.array([1.0], dtype=cp.float64)

    # Strided GPU and CPU initial_membership at n_iterations=0 must return all 65 communities.
    init_gpu_strided = cp.arange(2 * n, dtype=cp.int32)[::2]
    init_cpu_strided = np.arange(2 * n, dtype=np.int32)[::2]
    assert not init_gpu_strided.flags.c_contiguous
    assert not init_cpu_strided.flags.c_contiguous
    labels_ref = cp.empty(n, dtype=cp.int32)
    C_ref, Q_ref = _leiden._ld.multiplex_leiden(
        ip, ix, da, k_norm, alpha, 0, 0, cp.ascontiguousarray(init_gpu_strided), labels_ref, 0
    )
    assert C_ref == n
    for init_in in (init_gpu_strided, init_cpu_strided):
        labels_got = cp.empty(n, dtype=cp.int32)
        C_got, Q_got = _leiden._ld.multiplex_leiden(ip, ix, da, k_norm, alpha, 0, 0, init_in, labels_got, 0)
        assert C_got == C_ref
        assert Q_got == Q_ref
        np.testing.assert_array_equal(cp.asnumpy(labels_got), cp.asnumpy(labels_ref))

    # Host int32 indptr also uploads safely before h_ip goes out of scope.
    ip32_host = np.asarray(ring.indptr, dtype=np.int32)
    labels_h = cp.empty(n, dtype=cp.int32)
    C_h, Q_h = _leiden._ld.multiplex_leiden(
        ip32_host, ix, da, k_norm, alpha, 0, 0, cp.ascontiguousarray(init_gpu_strided), labels_h, 0
    )
    assert C_h == C_ref
    assert Q_h == Q_ref
    np.testing.assert_array_equal(cp.asnumpy(labels_h), cp.asnumpy(labels_ref))

    # multiplex_fuse with strided CuPy weights must produce exact 130 entries totaling 520.0.
    da_strided = cp.full(4 * n, 2.0, dtype=cp.float64)[::2]
    ip_strided = cp.repeat(ip, 2)[::2]
    ix_strided = cp.repeat(ix, 2)[::2]
    assert not da_strided.flags.c_contiguous
    assert not ip_strided.flags.c_contiguous
    assert not ix_strided.flags.c_contiguous
    ref_ip, ref_ix, ref_w = _leiden._ld.multiplex_fuse([(ip, ix, cp.ascontiguousarray(da_strided), True, 2.0, 0)], n, 0)
    got_ip, got_ix, got_w = _leiden._ld.multiplex_fuse([(ip_strided, ix_strided, da_strided, True, 2.0, 0)], n, 0)
    assert int(got_ip[-1]) == 2 * n
    assert float(got_w.sum()) == 520.0
    np.testing.assert_array_equal(cp.asnumpy(got_ip), cp.asnumpy(ref_ip))
    np.testing.assert_array_equal(cp.asnumpy(got_ix), cp.asnumpy(ref_ix))
    np.testing.assert_array_equal(cp.asnumpy(got_w), cp.asnumpy(ref_w))


def test_multiplex_fuse_single_oversized_heavy_row_tiled(monkeypatch):
    """Single oversized heavy row (8x600k star + partial-overlap mid-layer split) tiles cleanly with bounded scratch."""
    # 1. Eight identical 600,000-leaf stars: 4.8M input entries in row 0 -> 600k unique neighbors.
    n_star = 600_001
    leaves = cp.arange(1, n_star, dtype=cp.int32)
    star_ip = cp.empty(n_star + 1, dtype=cp.int64)
    star_ip[0] = 0
    star_ip[1:] = cp.arange(n_star - 1, 2 * (n_star - 1) + 1, dtype=cp.int64)
    star_ix = cp.concatenate([leaves, cp.zeros(n_star - 1, dtype=cp.int32)])
    star_da = cp.ones(2 * (n_star - 1), dtype=cp.float64)
    cp.cuda.runtime.deviceSynchronize()

    orig_empty = cp.empty
    alloc_bytes = []

    def tracking_empty(shape, dtype=float, *args, **kwargs):
        out = orig_empty(shape, dtype, *args, **kwargs)
        alloc_bytes.append(out.nbytes)
        return out

    scales = [1.0 + 0.1 * l for l in range(8)]
    layers8 = [(star_ip, star_ix, star_da, True, sc, 0) for sc in scales]
    monkeypatch.setattr(cp, "empty", tracking_empty)
    out_ip, out_ix, out_w = _leiden._ld.multiplex_fuse(layers8, n_star, 0)
    monkeypatch.undo()

    expected_w = 0.0
    for sc in scales:
        expected_w += sc
    assert int(out_ip[-1]) == 2 * (n_star - 1)
    assert int(out_ip[1]) == n_star - 1
    np.testing.assert_array_equal(cp.asnumpy(out_ix[: n_star - 1]), np.arange(1, n_star, dtype=np.int32))
    np.testing.assert_allclose(cp.asnumpy(out_w[: n_star - 1]), expected_w, rtol=0.0, atol=0.0)
    # Total of ALL allocations (temp + CUB + accumulator + outputs) stays well under the old 211 MB temp spike.
    assert sum(alloc_bytes) < 100_000_000

    # 2. Partially-overlapping + mid-layer-split oversized row (> 1M edges in a single layer)
    # exercises mid-layer slicing, disjoint sorted merge (h_n_new > 0), and in-place update (h_n_new == 0).
    n2 = 750_001
    # Layer 0: row 0 connects to 1..500_000 (scale 1.25)
    c0 = cp.arange(1, 500_001, dtype=cp.int32)
    ip0 = cp.zeros(n2 + 1, dtype=cp.int64)
    ip0[1:] = c0.size
    da0 = cp.ones(c0.size, dtype=cp.float64)
    # Layer 1: row 0 connects to 250_001..750_000 (scale 2.5) -> 250k overlap + 250k new
    c1 = cp.arange(250_001, 750_001, dtype=cp.int32)
    ip1 = cp.zeros(n2 + 1, dtype=cp.int64)
    ip1[1:] = c1.size
    da1 = cp.ones(c1.size, dtype=cp.float64)
    # Layer 2: single layer with 1_100_000 entries in row 0 (exceeds 1M tile budget -> mid-layer split!):
    # 1..750_000 plus 350_000 self-loops (col 0) which are stripped.
    c2 = cp.concatenate([cp.arange(1, 750_001, dtype=cp.int32), cp.zeros(350_000, dtype=cp.int32)])
    ip2 = cp.zeros(n2 + 1, dtype=cp.int64)
    ip2[1:] = c2.size
    da2 = cp.ones(c2.size, dtype=cp.float64)

    m_ip, m_ix, m_w = _leiden._ld.multiplex_fuse(
        [
            (ip0, c0, da0, True, 1.25, 0),
            (ip1, c1, da1, True, 2.5, 0),
            (ip2, c2, da2, True, 0.5, 0),
        ],
        n2,
        0,
    )
    assert int(m_ip[1]) == 750_000
    assert int(m_ip[-1]) == 750_000
    m_ix_h = cp.asnumpy(m_ix)
    m_w_h = cp.asnumpy(m_w)
    np.testing.assert_array_equal(m_ix_h, np.arange(1, 750_001, dtype=np.int32))
    np.testing.assert_allclose(m_w_h[:250_000], 1.25 + 0.5, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(m_w_h[250_000:500_000], 1.25 + 2.5 + 0.5, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(m_w_h[500_000:], 2.5 + 0.5, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device", [False, True])
def test_multiplex_unrestricted_shape_misaligned_and_boolean_cupy_layers(device):
    """Unrestricted _leiden_layers validates (n_obs, n_obs), aligns misaligned CuPy inputs, and widens bool layers."""
    adj2 = sparse.csr_matrix([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    sp = gpu_sparse if device else sparse
    adata_bad = AnnData(shape=(4, 0))
    adata_bad.obsp._data["rna"] = sp.csr_matrix(adj2)
    adata_bad.obsp._data["atac"] = sp.csr_matrix(adj2)
    with pytest.raises(ValueError, match=r"\(4, 4\).*\(2, 2\)"):
        rsc.tl.leiden(adata_bad, use=["obsp.rna", "obsp.atac"], out=True)

    if not device:
        return

    def misaligned(arr: np.ndarray, *, offset: int = 1, reverse: bool = False) -> cp.ndarray:
        src = np.ascontiguousarray(arr[::-1] if reverse else arr)
        buf = cp.empty(src.nbytes + offset + 16, dtype=cp.uint8)
        buf[offset : offset + src.nbytes] = cp.asarray(src.ravel().view(np.uint8))
        view = buf[offset : offset + src.nbytes].view(src.dtype).reshape(src.shape)
        if reverse:
            view = view[::-1]
        assert view.data.ptr % view.dtype.itemsize != 0
        return view

    adj4 = sparse.csr_matrix(
        [
            [0.0, 1.0, 5.0, 0.0],
            [1.0, 0.0, 0.0, 2.0],
            [5.0, 0.0, 0.0, 3.0],
            [0.0, 2.0, 3.0, 0.0],
        ],
        dtype=np.float64,
    )
    adj4_csc = adj4.tocsc()
    obs = pd.DataFrame({"g": pd.Categorical(["a", "b", "a", "b"])})
    adata_ref = AnnData(
        shape=(4, 0),
        obsp={"rna": gpu_sparse.csr_matrix(adj4), "atac": gpu_sparse.csr_matrix(adj4)},
        obs=obs.copy(),
    )
    ref_full = rsc.tl.leiden(adata_ref, use=["obsp.rna", "obsp.atac"], out=True, rng=0)
    ref_sub = rsc.tl.leiden(adata_ref, use=["obsp.rna", "obsp.atac"], restrict_to=("g", ["a"]), out=True, rng=0)

    for reverse in (False, True):
        for sp_cls, host_mat in ((gpu_sparse.csr_matrix, adj4), (gpu_sparse.csc_matrix, adj4_csc)):
            mat = sp_cls((4, 4), dtype=cp.float64)
            mat.data = misaligned(host_mat.data.astype(np.float64), reverse=reverse)
            mat.indices = misaligned(host_mat.indices.astype(np.int32), reverse=reverse)
            mat.indptr = misaligned(host_mat.indptr.astype(np.int32), reverse=reverse)
            adata_m = AnnData(
                shape=(4, 0),
                obsp={"rna": mat, "atac": gpu_sparse.csr_matrix(adj4)},
                obs=obs.copy(),
            )
            np.testing.assert_array_equal(
                rsc.tl.leiden(adata_m, use=["obsp.rna", "obsp.atac"], out=True, rng=0).to_numpy(),
                ref_full.to_numpy(),
            )
            np.testing.assert_array_equal(
                rsc.tl.leiden(
                    adata_m, use=["obsp.rna", "obsp.atac"], restrict_to=("g", ["a"]), out=True, rng=0
                ).to_numpy(),
                ref_sub.to_numpy(),
            )

        dense_mis = misaligned(adj4.toarray(), reverse=reverse)
        init_host = np.array([0, 1, 0, 1], dtype=np.int32)
        init_mis = misaligned(init_host, reverse=reverse)
        adata_d = AnnData(
            shape=(4, 0),
            obsp={"rna": dense_mis, "atac": gpu_sparse.csr_matrix(adj4)},
            obs=obs.copy(),
        )
        np.testing.assert_array_equal(
            rsc.tl.leiden(
                adata_d,
                use=["obsp.rna", "obsp.atac"],
                restrict_to=("g", ["a"]),
                initial_membership=init_mis,
                out=True,
                rng=0,
            ).to_numpy(),
            rsc.tl.leiden(
                adata_ref,
                use=["obsp.rna", "obsp.atac"],
                restrict_to=("g", ["a"]),
                initial_membership=init_host,
                out=True,
                rng=0,
            ).to_numpy(),
        )

    # Boolean CuPy CSR and CSC layers widen safely on both unrestricted and restrict_to paths.
    adj_bin = sparse.csr_matrix(
        [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=np.float32,
    )
    adj_bool = adj_bin.astype(np.bool_)
    adata_bin_ref = AnnData(
        shape=(4, 0),
        obsp={"rna": gpu_sparse.csr_matrix(adj_bin), "atac": gpu_sparse.csr_matrix(adj_bin)},
        obs=pd.DataFrame({"g": pd.Categorical(["a", "a", "b", "b"])}),
    )
    ref_bin_full = rsc.tl.leiden(adata_bin_ref, use=["obsp.rna", "obsp.atac"], out=True, rng=0)
    ref_bin_sub = rsc.tl.leiden(adata_bin_ref, use=["obsp.rna", "obsp.atac"], restrict_to=("g", ["a"]), out=True, rng=0)
    for g_bool in (gpu_sparse.csr_matrix(adj_bool), gpu_sparse.csc_matrix(adj_bool.tocsc())):
        assert g_bool.data.dtype == cp.bool_
        adata_b = AnnData(
            shape=(4, 0),
            obsp={"rna": g_bool, "atac": gpu_sparse.csr_matrix(adj_bin)},
            obs=pd.DataFrame({"g": pd.Categorical(["a", "a", "b", "b"])}),
        )
        np.testing.assert_array_equal(
            rsc.tl.leiden(adata_b, use=["obsp.rna", "obsp.atac"], out=True, rng=0).to_numpy(),
            ref_bin_full.to_numpy(),
        )
        np.testing.assert_array_equal(
            rsc.tl.leiden(adata_b, use=["obsp.rna", "obsp.atac"], restrict_to=("g", ["a"]), out=True, rng=0).to_numpy(),
            ref_bin_sub.to_numpy(),
        )


def test_multiplex_fuse_empty_n0_explicit_stream_sync(monkeypatch):
    """multiplex_fuse(n=0) on an explicit stream completes zeroing indptr before returning."""
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        try:
            stream = cp.cuda.Stream(non_blocking=True)
            ip0 = cp.zeros(1, dtype=cp.int64)
            ix0 = cp.empty(0, dtype=cp.int32)
            da0 = cp.empty(0, dtype=cp.float64)
            cp.cuda.runtime.deviceSynchronize()

            # Direct explicit-stream call: discard result and reuse pool memory with sentinel 77.
            out_ip, out_ix, out_w = _leiden._ld.multiplex_fuse([(ip0, ix0, da0, True, 1.0, 0)], 0, stream.ptr)
            assert int(out_ip[0]) == 0
            assert out_ix.size == 0
            assert out_w.size == 0
            del out_ip, out_ix, out_w
            reused = cp.full(1, 77, dtype=cp.int64)
            stream.synchronize()
            assert int(reused[0]) == 77

            # Deterministic probe: delay explicit stream right before empty indptr memset.
            # Without synchronizing stream before return, discarding ip_o lets CuPy reuse its
            # address for `probe = cp.full(1, 77)` and the pending memset overwrites 77 -> 0.
            orig_empty = cp.empty
            delayed = False

            def delay_before_empty_indptr(shape, dtype=float, *args, **kwargs):
                nonlocal delayed
                arr = orig_empty(shape, dtype, *args, **kwargs)
                if not delayed and np.dtype(dtype) == np.int64 and shape == 1:
                    delayed = True
                    stream.add_callback(lambda _s, _st, _arg: time.sleep(0.1), None)
                return arr

            monkeypatch.setattr(cp, "empty", delay_before_empty_indptr)
            ip_o, ix_o, w_o = _leiden._ld.multiplex_fuse([(ip0, ix0, da0, True, 1.0, 0)], 0, stream.ptr)
            monkeypatch.undo()
            assert delayed
            assert stream.done
            freed_ptr = ip_o.data.ptr
            assert int(ip_o[0]) == 0
            # Overwrite on default stream immediately; any unsynced memset on `stream` would clobber 77 -> 0.
            ip_o.fill(77)
            stream.synchronize()
            assert int(ip_o[0]) == 77
            del ip_o, ix_o, w_o
            probes = []
            with stream:
                for _ in range(8):
                    p = cp.full(1, 77, dtype=cp.int64)
                    probes.append(p)
                    if p.data.ptr == freed_ptr:
                        break
            stream.synchronize()
            assert any(p.data.ptr == freed_ptr for p in probes)
            assert all(int(p[0]) == 77 for p in probes)
        finally:
            pool.free_all_blocks()


def test_multiplex_explicit_stream_strided_conversions_ordered():
    """Strided GPU inputs converted on CuPy's current stream are ordered before an explicit launch stream."""
    cur_s = cp.cuda.Stream(non_blocking=True)
    launch_s = cp.cuda.Stream(non_blocking=True)

    # 1a. multiplex_fuse with 2-edge strided weights [1.0, 2.0] (poison pool with 9.0).
    ip2 = cp.array([0, 1, 2], dtype=cp.int64)
    ix2 = cp.array([1, 0], dtype=cp.int32)
    da2_strided = cp.array([1.0, 99.0, 2.0, 99.0], dtype=cp.float64)[::2]
    assert not da2_strided.flags.c_contiguous
    cp.cuda.runtime.deviceSynchronize()

    with cur_s:
        poison = cp.full(2, 9.0, dtype=cp.float64)
        cur_s.synchronize()
        del poison
        cur_s.add_callback(lambda _s, _st, _a: time.sleep(0.1), None)
        f_ip, f_ix, f_w = _leiden._ld.multiplex_fuse([(ip2, ix2, da2_strided, True, 1.0, 0)], 2, launch_s.ptr)
    launch_s.synchronize()
    cur_s.synchronize()
    np.testing.assert_array_equal(cp.asnumpy(f_ip), np.array([0, 1, 2], dtype=np.int64))
    np.testing.assert_array_equal(cp.asnumpy(f_ix), np.array([1, 0], dtype=np.int32))
    np.testing.assert_array_equal(cp.asnumpy(f_w), np.array([1.0, 2.0], dtype=np.float64))

    # 1b. multiplex_fuse with 65-vertex ring strided indptr/indices/data -> 130 entries totaling 520.0.
    n = 65
    rows = np.concatenate([np.arange(n), np.arange(n)])
    cols = np.concatenate([(np.arange(n) + 1) % n, (np.arange(n) - 1) % n])
    ring = sparse.csr_matrix((np.ones(2 * n, dtype=np.float64), (rows, cols)), shape=(n, n))
    ip_r = cp.asarray(ring.indptr, dtype=cp.int64)
    ix_r = cp.asarray(ring.indices, dtype=cp.int32)
    ip_strided = cp.repeat(ip_r, 2)[::2]
    ix_strided = cp.repeat(ix_r, 2)[::2]
    da_strided = cp.full(4 * n, 2.0, dtype=cp.float64)[::2]
    assert not ip_strided.flags.c_contiguous
    assert not ix_strided.flags.c_contiguous
    assert not da_strided.flags.c_contiguous
    cp.cuda.runtime.deviceSynchronize()

    with cur_s:
        p1 = cp.zeros(n + 1, dtype=cp.int64)
        p2 = cp.zeros(2 * n, dtype=cp.int32)
        p3 = cp.zeros(2 * n, dtype=cp.float64)
        cur_s.synchronize()
        del p1, p2, p3
        cur_s.add_callback(lambda _s, _st, _a: time.sleep(0.1), None)
        r_ip, r_ix, r_w = _leiden._ld.multiplex_fuse(
            [(ip_strided, ix_strided, da_strided, True, 2.0, 0)], n, launch_s.ptr
        )
    launch_s.synchronize()
    cur_s.synchronize()
    assert int(r_ip[-1]) == 2 * n
    assert float(r_w.sum()) == 520.0

    # 2a. multiplex_leiden zero-iteration with strided 2-community init_labels.
    k_norm2 = cp.full((2, 1), 0.5, dtype=cp.float64)
    alpha = cp.array([1.0], dtype=cp.float64)
    da2 = cp.array([1.0, 1.0], dtype=cp.float64)
    init2_strided = cp.array([0, 0, 1, 0], dtype=cp.int32)[::2]
    labels2 = cp.empty(2, dtype=cp.int32)
    assert not init2_strided.flags.c_contiguous
    cp.cuda.runtime.deviceSynchronize()

    with cur_s:
        p_init2 = cp.zeros(2, dtype=cp.int32)
        cur_s.synchronize()
        del p_init2
        cur_s.add_callback(lambda _s, _st, _a: time.sleep(0.1), None)
        c2, _ = _leiden._ld.multiplex_leiden(ip2, ix2, da2, k_norm2, alpha, 0, 0, init2_strided, labels2, launch_s.ptr)
    launch_s.synchronize()
    cur_s.synchronize()
    assert c2 == 2
    assert len(set(cp.asnumpy(labels2).tolist())) == 2

    # 2b. multiplex_leiden zero-iteration with strided 65-community init_labels.
    da_r = cp.asarray(ring.data, dtype=cp.float64)
    k_norm_r = cp.full((n, 1), 1.0 / n, dtype=cp.float64)
    init65_strided = cp.arange(2 * n, dtype=cp.int32)[::2]
    labels65_ref = cp.empty(n, dtype=cp.int32)
    labels65_got = cp.empty(n, dtype=cp.int32)
    assert not init65_strided.flags.c_contiguous
    c65_ref, q65_ref = _leiden._ld.multiplex_leiden(
        ip_r, ix_r, da_r, k_norm_r, alpha, 0, 0, cp.ascontiguousarray(init65_strided), labels65_ref, 0
    )
    cp.cuda.runtime.deviceSynchronize()

    with cur_s:
        p_init65 = cp.zeros(n, dtype=cp.int32)
        cur_s.synchronize()
        del p_init65
        cur_s.add_callback(lambda _s, _st, _a: time.sleep(0.1), None)
        c65_got, q65_got = _leiden._ld.multiplex_leiden(
            ip_r, ix_r, da_r, k_norm_r, alpha, 0, 0, init65_strided, labels65_got, launch_s.ptr
        )
    launch_s.synchronize()
    cur_s.synchronize()
    assert c65_got == n
    assert c65_got == c65_ref
    assert q65_got == q65_ref
    np.testing.assert_array_equal(cp.asnumpy(labels65_got), cp.asnumpy(labels65_ref))


def test_multiplex_managed_cupy_strided_cross_stream_ordering():
    """Strided managed-memory CuPy inputs (kDLCUDAManaged=13) are ordered before an explicit launch stream."""
    pool = cp.cuda.MemoryPool(cp.cuda.malloc_managed)
    with cp.cuda.using_allocator(pool.malloc):
        try:
            cur_s = cp.cuda.Stream(non_blocking=True)
            launch_s = cp.cuda.Stream(non_blocking=True)

            ip2 = cp.array([0, 1, 2], dtype=cp.int64)
            ix2 = cp.array([1, 0], dtype=cp.int32)
            da2_strided = cp.array([1.0, 99.0, 2.0, 99.0], dtype=cp.float64)[::2]
            assert not da2_strided.flags.c_contiguous
            assert da2_strided.__dlpack_device__()[0] == 13
            cp.cuda.runtime.deviceSynchronize()

            with cur_s:
                poison = cp.full(2, 9.0, dtype=cp.float64)
                cur_s.synchronize()
                del poison
                cur_s.add_callback(lambda _s, _st, _a: time.sleep(0.1), None)
                f_ip, f_ix, f_w = _leiden._ld.multiplex_fuse([(ip2, ix2, da2_strided, True, 1.0, 0)], 2, launch_s.ptr)
            launch_s.synchronize()
            cur_s.synchronize()
            np.testing.assert_array_equal(cp.asnumpy(f_ip), np.array([0, 1, 2], dtype=cp.int64))
            np.testing.assert_array_equal(cp.asnumpy(f_ix), np.array([1, 0], dtype=cp.int32))
            np.testing.assert_array_equal(cp.asnumpy(f_w), np.array([1.0, 2.0], dtype=cp.float64))

            k_norm2 = cp.full((2, 1), 0.5, dtype=cp.float64)
            alpha = cp.array([1.0], dtype=cp.float64)
            da2 = cp.array([1.0, 1.0], dtype=cp.float64)
            init2_strided = cp.array([0, 0, 1, 0], dtype=cp.int32)[::2]
            labels2 = cp.empty(2, dtype=cp.int32)
            assert not init2_strided.flags.c_contiguous
            assert init2_strided.__dlpack_device__()[0] == 13
            cp.cuda.runtime.deviceSynchronize()

            with cur_s:
                p_init2 = cp.zeros(2, dtype=cp.int32)
                cur_s.synchronize()
                del p_init2
                cur_s.add_callback(lambda _s, _st, _a: time.sleep(0.1), None)
                c2, _ = _leiden._ld.multiplex_leiden(
                    ip2, ix2, da2, k_norm2, alpha, 0, 0, init2_strided, labels2, launch_s.ptr
                )
            launch_s.synchronize()
            cur_s.synchronize()
            assert c2 == 2
            assert len(set(cp.asnumpy(labels2).tolist())) == 2
        finally:
            pool.free_all_blocks()


def test_multiplex_torch_strided_cross_stream_ordering():
    """Strided CUDA PyTorch tensors are ordered from torch's current stream before an explicit launch stream."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA PyTorch not available")

    launch_s = cp.cuda.Stream(non_blocking=True)
    torch_s = torch.cuda.Stream()
    ip2 = cp.array([0, 1, 2], dtype=cp.int64)
    ix2 = cp.array([1, 0], dtype=cp.int32)
    da2_torch = torch.tensor([1.0, 99.0, 2.0, 99.0], dtype=torch.float64, device="cuda")[::2]
    assert not da2_torch.is_contiguous()
    cp.cuda.runtime.deviceSynchronize()

    with torch.cuda.stream(torch_s):
        _ = torch.ones((1024, 1024), device="cuda") @ torch.ones((1024, 1024), device="cuda")
        f_ip, f_ix, f_w = _leiden._ld.multiplex_fuse([(ip2, ix2, da2_torch, True, 1.0, 0)], 2, launch_s.ptr)
    launch_s.synchronize()
    torch_s.synchronize()
    np.testing.assert_array_equal(cp.asnumpy(f_ip), np.array([0, 1, 2], dtype=cp.int64))
    np.testing.assert_array_equal(cp.asnumpy(f_ix), np.array([1, 0], dtype=cp.int32))
    np.testing.assert_array_equal(cp.asnumpy(f_w), np.array([1.0, 2.0], dtype=cp.float64))

    k_norm2 = cp.full((2, 1), 0.5, dtype=cp.float64)
    alpha = cp.array([1.0], dtype=cp.float64)
    da2 = cp.array([1.0, 1.0], dtype=cp.float64)
    init2_torch = torch.tensor([0, 0, 1, 0], dtype=torch.int32, device="cuda")[::2]
    labels2 = cp.empty(2, dtype=cp.int32)
    assert not init2_torch.is_contiguous()
    cp.cuda.runtime.deviceSynchronize()

    with torch.cuda.stream(torch_s):
        _ = torch.ones((1024, 1024), device="cuda") @ torch.ones((1024, 1024), device="cuda")
        c2, _ = _leiden._ld.multiplex_leiden(ip2, ix2, da2, k_norm2, alpha, 0, 0, init2_torch, labels2, launch_s.ptr)
    launch_s.synchronize()
    torch_s.synchronize()
    assert c2 == 2
    assert len(set(cp.asnumpy(labels2).tolist())) == 2


def test_multiplex_memory_async_pool_explicit_stream():
    """MemoryAsyncPool allocates multiplex scratch on the explicit execution stream with exact parity."""
    pool = cp.cuda.MemoryAsyncPool()
    with cp.cuda.using_allocator(pool.malloc):
        n = 32
        rows, cols, vals1, vals2 = [], [], [], []
        for blk in (0, 16):
            for i in range(blk, blk + 16):
                for j in range(blk, blk + 16):
                    if i != j:
                        rows.append(i)
                        cols.append(j)
                        vals1.append(2.0)
                        vals2.append(1.0)
        # Weak inter-block bridges
        for i, j in ((0, 16), (16, 0), (1, 17), (17, 1)):
            rows.append(i)
            cols.append(j)
            vals1.append(0.1)
            vals2.append(0.1)

        g1 = sparse.csr_matrix((np.array(vals1, dtype=np.float64), (rows, cols)), shape=(n, n))
        g2 = sparse.csr_matrix((np.array(vals2, dtype=np.float64), (rows, cols)), shape=(n, n))
        g1.sort_indices()
        g2.sort_indices()

        ip1 = cp.asarray(g1.indptr, dtype=cp.int64)
        ix1 = cp.asarray(g1.indices, dtype=cp.int32)
        da1 = cp.asarray(g1.data, dtype=cp.float64)
        ip2 = cp.asarray(g2.indptr, dtype=cp.int64)
        ix2 = cp.asarray(g2.indices, dtype=cp.int32)
        da2 = cp.asarray(g2.data, dtype=cp.float64)
        da2_strided = cp.repeat(da2, 2)[::2]
        assert not da2_strided.flags.c_contiguous

        # Reference on default stream (0)
        k1_ref = cp.empty(n, dtype=cp.float64)
        k2_ref = cp.empty(n, dtype=cp.float64)
        s1_ref = _leiden._ld.multiplex_layer_stats(ip1, ix1, da1, True, k1_ref, 0, val_shift=0)
        s2_ref = _leiden._ld.multiplex_layer_stats(ip2, ix2, da2, True, k2_ref, 0, val_shift=0)
        f_ip_ref, f_ix_ref, f_w_ref = _leiden._ld.multiplex_fuse(
            [(ip1, ix1, da1, True, 0.5 / s1_ref["volume"], 0), (ip2, ix2, da2, True, 0.5 / s2_ref["volume"], 0)],
            n,
            0,
        )
        k_norm_ref = cp.column_stack([k1_ref / s1_ref["volume"], k2_ref / s2_ref["volume"]])
        alpha = cp.array([0.5, 0.5], dtype=cp.float64)
        labels_ref = cp.empty(n, dtype=cp.int32)
        c_ref, q_ref = _leiden._ld.multiplex_leiden(
            f_ip_ref, f_ix_ref, f_w_ref, k_norm_ref, alpha, 4, 42, None, labels_ref, 0
        )
        m1_ref = _leiden._ld.multiplex_layer_modularity(
            ip1, ix1, da1, True, labels_ref, int(c_ref), k1_ref, s1_ref["volume"], 1.0, 0, val_shift=0
        )

        # Explicit non-blocking launch stream different from CuPy's current stream
        cur_s = cp.cuda.Stream(non_blocking=True)
        launch_s = cp.cuda.Stream(non_blocking=True)
        k1_got = cp.empty(n, dtype=cp.float64)
        k2_got = cp.empty(n, dtype=cp.float64)
        labels_got = cp.empty(n, dtype=cp.int32)
        cp.cuda.runtime.deviceSynchronize()

        with cur_s:
            s1_got = _leiden._ld.multiplex_layer_stats(ip1, ix1, da1, True, k1_got, launch_s.ptr, val_shift=0)
            s2_got = _leiden._ld.multiplex_layer_stats(ip2, ix2, da2, True, k2_got, launch_s.ptr, val_shift=0)
            f_ip_got, f_ix_got, f_w_got = _leiden._ld.multiplex_fuse(
                [
                    (ip1, ix1, da1, True, 0.5 / s1_got["volume"], 0),
                    (ip2, ix2, da2_strided, True, 0.5 / s2_got["volume"], 0),
                ],
                n,
                launch_s.ptr,
            )
            k_norm_got = cp.column_stack([k1_got / s1_got["volume"], k2_got / s2_got["volume"]])
            cur_s.synchronize()
            c_got, q_got = _leiden._ld.multiplex_leiden(
                f_ip_got, f_ix_got, f_w_got, k_norm_got, alpha, 4, 42, None, labels_got, launch_s.ptr
            )
            m1_got = _leiden._ld.multiplex_layer_modularity(
                ip1, ix1, da1, True, labels_got, int(c_got), k1_got, s1_got["volume"], 1.0, launch_s.ptr, val_shift=0
            )
        launch_s.synchronize()
        cur_s.synchronize()

        assert s1_got == s1_ref
        assert s2_got == s2_ref
        np.testing.assert_array_equal(cp.asnumpy(k1_got), cp.asnumpy(k1_ref))
        np.testing.assert_array_equal(cp.asnumpy(f_ip_got), cp.asnumpy(f_ip_ref))
        np.testing.assert_array_equal(cp.asnumpy(f_ix_got), cp.asnumpy(f_ix_ref))
        np.testing.assert_array_equal(cp.asnumpy(f_w_got), cp.asnumpy(f_w_ref))
        assert c_got == c_ref
        assert q_got == q_ref
        assert m1_got == m1_ref
        np.testing.assert_array_equal(cp.asnumpy(labels_got), cp.asnumpy(labels_ref))


def test_multiplex_layer_stats_empty_nnz0_explicit_stream_sync():
    """multiplex_layer_stats(n=31, nnz=0) syncs explicit stream so pool reuse never overwrites 99 -> 0."""
    delay_kernel = cp.RawKernel(
        r"""
        extern "C" __global__ void delay_spin(unsigned long long cycles) {
            unsigned long long start = clock64();
            while (clock64() - start < cycles) {}
        }
        """,
        "delay_spin",
    )
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        try:
            n = 31
            stream = cp.cuda.Stream(non_blocking=True)
            ip = cp.zeros(n + 1, dtype=cp.int64)
            ix = cp.empty(0, dtype=cp.int32)
            da = cp.empty(0, dtype=cp.float64)
            k_out = cp.full(n, 7.0, dtype=cp.float64)
            cp.cuda.runtime.deviceSynchronize()

            # Queue a real GPU delay kernel on `stream` so any unsynchronized work
            # (including the empty-layer memset) would remain deferred behind it.
            with stream:
                delay_kernel((1,), (1,), (np.uint64(40_000_000),))
            stats = _leiden._ld.multiplex_layer_stats(ip, ix, da, True, k_out, stream.ptr, val_shift=0)
            assert stream.done
            assert stats["volume"] == 0.0
            assert stats["min_edge"] == 0.0
            assert stats["min_k"] == 0.0
            assert stats["has_heavy"] is False
            np.testing.assert_array_equal(cp.asnumpy(k_out), np.zeros(n, dtype=np.float64))

            freed_ptr = k_out.data.ptr
            del k_out
            probes = []
            for _ in range(8):
                p = cp.full(n, 99.0, dtype=cp.float64)
                probes.append(p)
                if p.data.ptr == freed_ptr:
                    break
            stream.synchronize()
            assert any(p.data.ptr == freed_ptr for p in probes)
            for p in probes:
                np.testing.assert_array_equal(cp.asnumpy(p), np.full(n, 99.0, dtype=np.float64))
        finally:
            pool.free_all_blocks()


def test_multiplex_fuse_heavy_row_budget_respects_active_limited_pool():
    """Heavy-row fusion budgets against the active MemoryPool limit, not an inactive 600 MiB default pool."""
    n_leaves = 100_000
    n = n_leaves + 1
    n_layers = 8
    scales = [float(l + 1) for l in range(n_layers)]
    limit = 20 * 1024 * 1024
    # Unchunked heavy-row scratch alone (ka/kb u64 + va/vb f64 + flg i32 + rnk i64 = 44 B/edge)
    # strictly exceeds `limit`, so crediting the inactive 600 MiB default pool would OOM.
    unchunked_scratch_bytes = n_leaves * n_layers * 44
    assert unchunked_scratch_bytes > limit

    default_pool = cp.get_default_memory_pool()
    limited_pool = cp.cuda.MemoryPool()
    limited_pool.set_limit(size=limit)

    # Pre-warm default pool with >= 600 MiB of free cached blocks and build star layer in default pool.
    try:
        free_b, _ = cp.cuda.runtime.memGetInfo()
        if free_b + default_pool.free_bytes() < 750 * 1024 * 1024:
            pytest.skip("Not enough GPU memory to pre-warm 600 MiB default pool")
        with cp.cuda.using_allocator(default_pool.malloc):
            warm = cp.empty(600 * 1024 * 1024, dtype=cp.uint8)
            del warm
        assert default_pool.free_bytes() >= 600 * 1024 * 1024

        # Symmetric star: hub 0 connected to leaves 1..100_000 (degree 100_000 in each of 8 layers -> 800k edges).
        indptr = cp.empty(n + 1, dtype=cp.int64)
        indptr[0] = 0
        indptr[1] = n_leaves
        indptr[2:] = n_leaves + cp.arange(1, n_leaves + 1, dtype=cp.int64)
        indices = cp.empty(2 * n_leaves, dtype=cp.int32)
        indices[:n_leaves] = cp.arange(1, n_leaves + 1, dtype=cp.int32)
        indices[n_leaves:] = 0
        data = cp.ones(2 * n_leaves, dtype=cp.float64)
        layer_tuples = [(indptr, indices, data, True, sc, 0) for sc in scales]
        cp.cuda.runtime.deviceSynchronize()

        with cp.cuda.using_allocator(limited_pool.malloc):
            out_ip, out_ix, out_w = _leiden._ld.multiplex_fuse(layer_tuples, n, 0)
            assert limited_pool.total_bytes() <= limit
            assert int(out_ip[0]) == 0
            assert int(out_ip[1]) == n_leaves
            assert int(out_ip[-1]) == 2 * n_leaves
            np.testing.assert_array_equal(cp.asnumpy(out_ix[:n_leaves]), np.arange(1, n_leaves + 1, dtype=np.int32))
            np.testing.assert_array_equal(cp.asnumpy(out_ix[n_leaves:]), np.zeros(n_leaves, dtype=np.int32))
            expected_w = float(sum(scales))
            np.testing.assert_array_equal(cp.asnumpy(out_w), np.full(2 * n_leaves, expected_w, dtype=np.float64))
            del out_ip, out_ix, out_w
    finally:
        limited_pool.free_all_blocks()
        default_pool.free_all_blocks()


def test_multiplex_native_rejects_misaligned_pointers():
    """Native multiplex bindings reject misaligned pointers with ValueError before launching GPU kernels."""
    ld = _leiden._ld
    stream = cp.cuda.get_current_stream().ptr

    def misaligned_gpu(arr: np.ndarray, *, offset: int = 1) -> cp.ndarray:
        src = np.ascontiguousarray(arr)
        buf = cp.empty(src.nbytes + offset + 16, dtype=cp.uint8)
        buf[offset : offset + src.nbytes] = cp.asarray(src.ravel().view(np.uint8))
        view = buf[offset : offset + src.nbytes].view(src.dtype).reshape(src.shape)
        assert view.data.ptr % view.dtype.itemsize != 0
        return view

    def misaligned_host(arr: np.ndarray, *, offset: int = 1) -> np.ndarray:
        src = np.ascontiguousarray(arr)
        buf = bytearray(src.nbytes + offset)
        view = np.ndarray(src.shape, dtype=src.dtype, buffer=buf, offset=offset)
        view[:] = src
        assert view.flags.c_contiguous and not view.flags.aligned
        return view

    ip64 = cp.array([0, 1, 2], dtype=cp.int64)
    ix32 = cp.array([1, 0], dtype=cp.int32)
    da64 = cp.array([1.0, 1.0], dtype=cp.float64)
    k_out = cp.empty(2, dtype=cp.float64)
    labels = cp.array([0, 0], dtype=cp.int32)
    k_raw = cp.array([1.0, 1.0], dtype=cp.float64)
    k_norm = cp.full((2, 1), 0.5, dtype=cp.float64)
    alpha = cp.array([1.0], dtype=cp.float64)
    labels_out = cp.empty(2, dtype=cp.int32)

    mis_ip64 = misaligned_gpu(np.array([0, 1, 2], dtype=np.int64))
    mis_ip32 = misaligned_gpu(np.array([0, 1, 2], dtype=np.int32))
    mis_ix32 = misaligned_gpu(np.array([1, 0], dtype=np.int32))
    mis_ix64 = misaligned_gpu(np.array([1, 0], dtype=np.int64))
    mis_da64 = misaligned_gpu(np.array([1.0, 1.0], dtype=np.float64))
    mis_da32 = misaligned_gpu(np.array([1.0, 1.0], dtype=np.float32))
    mis_k_out = misaligned_gpu(np.zeros(2, dtype=np.float64))
    mis_labels = misaligned_gpu(np.array([0, 0], dtype=np.int32))
    mis_k_raw = misaligned_gpu(np.array([1.0, 1.0], dtype=np.float64))
    mis_k_norm = misaligned_gpu(np.full((2, 1), 0.5, dtype=np.float64))
    mis_alpha = misaligned_gpu(np.array([1.0], dtype=np.float64))
    mis_init = misaligned_gpu(np.array([0, 1], dtype=np.int32))
    mis_labels_out = misaligned_gpu(np.zeros(2, dtype=np.int32))

    # 1. multiplex_fuse
    for bad_tup in (
        (ip64, ix32, mis_da64, True, 1.0, 0),
        (ip64, ix32, mis_da32, True, 1.0, 0),
        (ip64, mis_ix32, da64, True, 1.0, 0),
        (ip64, mis_ix64, da64, True, 1.0, 0),
        (mis_ip64, ix32, da64, True, 1.0, 0),
        (mis_ip32, ix32, da64, True, 1.0, 0),
    ):
        with pytest.raises(ValueError, match="aligned"):
            ld.multiplex_fuse([bad_tup], 2, stream)

    # 2. multiplex_layer_stats
    for ip_a, ix_a, da_a, k_a in (
        (ip64, ix32, mis_da64, k_out),
        (ip64, ix32, mis_da32, k_out),
        (ip64, mis_ix32, da64, k_out),
        (ip64, mis_ix64, da64, k_out),
        (mis_ip64, ix32, da64, k_out),
        (mis_ip32, ix32, da64, k_out),
        (ip64, ix32, da64, mis_k_out),
    ):
        with pytest.raises(ValueError, match="aligned"):
            ld.multiplex_layer_stats(ip_a, ix_a, da_a, True, k_a, stream, val_shift=0)

    # 3. multiplex_layer_modularity
    for ip_a, ix_a, da_a, lab_a, kr_a in (
        (ip64, ix32, mis_da64, labels, k_raw),
        (ip64, mis_ix32, da64, labels, k_raw),
        (mis_ip64, ix32, da64, labels, k_raw),
        (ip64, ix32, da64, mis_labels, k_raw),
        (ip64, ix32, da64, labels, mis_k_raw),
    ):
        with pytest.raises(ValueError, match="aligned"):
            ld.multiplex_layer_modularity(ip_a, ix_a, da_a, True, lab_a, 1, kr_a, 2.0, 1.0, stream, val_shift=0)

    # 4. multiplex_leiden (GPU + CPU misaligned inputs)
    for ip_a, ix_a, da_a, kn_a, al_a, init_a, lo_a in (
        (mis_ip64, ix32, da64, k_norm, alpha, None, labels_out),
        (mis_ip32, ix32, da64, k_norm, alpha, None, labels_out),
        (misaligned_host(np.array([0, 1, 2], dtype=np.int64)), ix32, da64, k_norm, alpha, None, labels_out),
        (misaligned_host(np.array([0, 1, 2], dtype=np.int32)), ix32, da64, k_norm, alpha, None, labels_out),
        (ip64, mis_ix32, da64, k_norm, alpha, None, labels_out),
        (ip64, ix32, mis_da64, k_norm, alpha, None, labels_out),
        (ip64, ix32, da64, mis_k_norm, alpha, None, labels_out),
        (ip64, ix32, da64, k_norm, mis_alpha, None, labels_out),
        (ip64, ix32, da64, k_norm, misaligned_host(np.array([1.0], dtype=np.float64)), None, labels_out),
        (ip64, ix32, da64, k_norm, alpha, mis_init, labels_out),
        (ip64, ix32, da64, k_norm, alpha, misaligned_host(np.array([0, 1], dtype=np.int32)), labels_out),
        (ip64, ix32, da64, k_norm, alpha, None, mis_labels_out),
    ):
        with pytest.raises(ValueError, match="aligned"):
            ld.multiplex_leiden(ip_a, ix_a, da_a, kn_a, al_a, 0, 0, init_a, lo_a, stream)


def test_multiplex_wide_int_cupy_scipy_parity():
    """Wide integer multiplex weights (> 2**24) stay float64 across SciPy CSR, CuPy CSR/CSC, and restrict_to."""

    def make_cupy_int_sparse(mat: np.ndarray, fmt: str):
        sp = sparse.csr_matrix(mat) if fmt == "csr" else sparse.csc_matrix(mat)
        cls = gpu_sparse.csr_matrix if fmt == "csr" else gpu_sparse.csc_matrix
        out = cls(sp.astype(np.float32))
        out.data = cp.asarray(sp.data, dtype=mat.dtype)
        return out

    m = 2**24
    # Reproducer A: [[0, m+1, 0], [m+1, 0, m], [0, m, 0]] -> [0, 0, 1] on all 4 paths
    mat_a = np.array([[0, m + 1, 0], [m + 1, 0, m], [0, m, 0]], dtype=np.int32)
    for make in (
        sparse.csr_matrix,
        lambda a: make_cupy_int_sparse(a, "csr"),
        lambda a: make_cupy_int_sparse(a, "csc"),
    ):
        adata = AnnData(np.zeros((3, 1), dtype=np.float32))
        adata.obsp["g1"] = make(mat_a)
        adata.obsp["g2"] = make(mat_a)
        out = rsc.tl.leiden(adata, use=("obsp.g1", "obsp.g2"), resolution=1.5, rng=0, n_iterations=2, out=True)
        assert out.codes.tolist() == [0, 0, 1]

    mat_a4 = np.zeros((4, 4), dtype=np.int32)
    mat_a4[:3, :3] = mat_a
    for fmt in ("csr", "csc"):
        adata = AnnData(
            np.zeros((4, 1), dtype=np.float32),
            obs=pd.DataFrame({"grp": pd.Categorical(["a", "a", "a", "b"])}, index=[f"c{i}" for i in range(4)]),
        )
        adata.obsp["g1"] = make_cupy_int_sparse(mat_a4, fmt)
        adata.obsp["g2"] = make_cupy_int_sparse(mat_a4, fmt)
        out = rsc.tl.leiden(
            adata,
            use=("obsp.g1", "obsp.g2"),
            resolution=1.5,
            rng=0,
            n_iterations=2,
            restrict_to=("grp", ["a"]),
            out=True,
        )
        assert [s.split(",")[1] for s in list(out)[:3]] == ["0", "0", "1"]

    # Reproducer B: weights 16_777_216 and 16_777_217, resolution=1.35, rng=3
    mat_b = np.array([[0, 16_777_216, 0], [16_777_216, 0, 16_777_217], [0, 16_777_217, 0]], dtype=np.int32)
    ref_adata = AnnData(np.zeros((3, 1), dtype=np.float32))
    ref_adata.obsp["g1"] = sparse.csr_matrix(mat_b)
    ref_adata.obsp["g2"] = sparse.csr_matrix(mat_b)
    ref_codes = rsc.tl.leiden(ref_adata, use=("obsp.g1", "obsp.g2"), resolution=1.35, rng=3, out=True).codes.tolist()

    for fmt in ("csr", "csc"):
        adata = AnnData(np.zeros((3, 1), dtype=np.float32))
        adata.obsp["g1"] = make_cupy_int_sparse(mat_b, fmt)
        adata.obsp["g2"] = make_cupy_int_sparse(mat_b, fmt)
        got = rsc.tl.leiden(adata, use=("obsp.g1", "obsp.g2"), resolution=1.35, rng=3, out=True).codes.tolist()
        assert got == ref_codes

    mat_b4 = np.zeros((4, 4), dtype=np.int32)
    mat_b4[:3, :3] = mat_b
    for fmt in ("csr", "csc"):
        adata = AnnData(
            np.zeros((4, 1), dtype=np.float32),
            obs=pd.DataFrame({"grp": pd.Categorical(["a", "a", "a", "b"])}, index=[f"c{i}" for i in range(4)]),
        )
        adata.obsp["g1"] = make_cupy_int_sparse(mat_b4, fmt)
        adata.obsp["g2"] = make_cupy_int_sparse(mat_b4, fmt)
        out = rsc.tl.leiden(
            adata,
            use=("obsp.g1", "obsp.g2"),
            resolution=1.35,
            rng=3,
            restrict_to=("grp", ["a"]),
            out=True,
        )
        assert [int(s.split(",")[1]) for s in list(out)[:3]] == ref_codes

    # Weighted graphs preserve m+1, unweighted graphs use float32,
    # and aligned floating-point CuPy CSR stays zero-copy.
    for dt in (np.int32, np.uint32, np.int64, np.uint64):
        cupy_csr = make_cupy_int_sparse(mat_a.astype(dt), "csr")
        wide = _leiden._as_csr(cupy_csr, use_weights=True)
        assert wide.dtype == np.float64
        assert float(wide.data[0].item()) == float(m + 1)
        narrow = _leiden._as_csr(cupy_csr, use_weights=False)
        assert narrow.dtype == np.float32

    aligned_f64 = gpu_sparse.csr_matrix(sparse.csr_matrix(mat_a.astype(np.float64)))
    assert _leiden._as_csr(aligned_f64, use_weights=True) is aligned_f64


def test_multiplex_native_rejects_strided_misaligned_and_subelement_strides():
    """Strided misaligned (offset=1, stride=16) and sub-element strided (offset=0, stride=9) views fail cleanly."""
    ld = _leiden._ld
    stream = cp.cuda.get_current_stream().ptr

    buf = cp.zeros(128, dtype=cp.uint8)
    ip64 = cp.array([0, 1, 2], dtype=cp.int64)
    ix32 = cp.array([1, 0], dtype=cp.int32)
    da64 = cp.array([1.0, 2.0], dtype=cp.float64)
    k_out = cp.empty(2, dtype=cp.float64)
    labels = cp.array([0, 0], dtype=cp.int32)
    k_raw = cp.array([1.0, 2.0], dtype=cp.float64)
    k_norm = cp.full((2, 1), 0.5, dtype=cp.float64)
    alpha = cp.array([1.0], dtype=cp.float64)
    labels_out = cp.empty(2, dtype=cp.int32)

    # (offset=1, stride=16) and (offset=0, stride=9) on float64
    f64_mis_strided = cp.ndarray((2,), dtype=cp.float64, memptr=buf.data + 1, strides=(16,))
    f64_sub_strided = cp.ndarray((2,), dtype=cp.float64, memptr=buf.data, strides=(9,))
    # (offset=1, stride=8) and (offset=0, stride=5) on int32 (e.g. init_labels)
    i32_mis_strided = cp.ndarray((2,), dtype=cp.int32, memptr=buf.data + 1, strides=(8,))
    i32_sub_strided = cp.ndarray((2,), dtype=cp.int32, memptr=buf.data, strides=(5,))

    for bad_f64 in (f64_mis_strided, f64_sub_strided):
        with pytest.raises(ValueError):
            ld.multiplex_fuse([(ip64, ix32, bad_f64, True, 1.0, 0)], 2, stream)
        assert int(cp.arange(4).sum().item()) == 6

        with pytest.raises(ValueError):
            ld.multiplex_layer_stats(ip64, ix32, bad_f64, True, k_out, stream, val_shift=0)
        assert int(cp.arange(4).sum().item()) == 6

        with pytest.raises(ValueError):
            ld.multiplex_layer_stats(ip64, ix32, da64, True, bad_f64, stream, val_shift=0)
        assert int(cp.arange(4).sum().item()) == 6

        with pytest.raises(ValueError):
            ld.multiplex_layer_modularity(ip64, ix32, bad_f64, True, labels, 1, k_raw, 3.0, 1.0, stream, val_shift=0)
        assert int(cp.arange(4).sum().item()) == 6

        with pytest.raises(ValueError):
            ld.multiplex_leiden(ip64, ix32, bad_f64, k_norm, alpha, 0, 0, None, labels_out, stream)
        assert int(cp.arange(4).sum().item()) == 6

        with pytest.raises(ValueError):
            ld.multiplex_leiden(ip64, ix32, da64, k_norm, alpha, 0, 0, bad_f64, labels_out, stream)
        assert int(cp.arange(4).sum().item()) == 6

    for bad_i32 in (i32_mis_strided, i32_sub_strided):
        with pytest.raises(ValueError):
            ld.multiplex_leiden(ip64, ix32, da64, k_norm, alpha, 0, 0, bad_i32, labels_out, stream)
        assert int(cp.arange(4).sum().item()) == 6

        with pytest.raises(ValueError):
            ld.multiplex_layer_modularity(ip64, ix32, da64, True, bad_i32, 1, k_raw, 3.0, 1.0, stream, val_shift=0)
        assert int(cp.arange(4).sum().item()) == 6


def test_multiplex_torch_subclass_cross_stream_ordering():
    """A torch.Tensor subclass in a non-'torch' module still orders on Torch's current stream."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA PyTorch not available")

    class WeightsTensor(torch.Tensor):
        pass

    WeightsTensor.__module__ = "torchweights"

    launch_s = cp.cuda.Stream(non_blocking=True)
    torch_s = torch.cuda.Stream()
    ip2 = cp.array([0, 1, 2], dtype=cp.int64)
    ix2 = cp.array([1, 0], dtype=cp.int32)
    da_sub = torch.tensor([1.0, 99.0, 2.0, 99.0], dtype=torch.float64, device="cuda")[::2].as_subclass(WeightsTensor)
    assert isinstance(da_sub, torch.Tensor)
    assert type(da_sub).__module__ == "torchweights"
    assert not da_sub.is_contiguous()
    cp.cuda.runtime.deviceSynchronize()

    with torch.cuda.stream(torch_s):
        _ = torch.ones((1024, 1024), device="cuda") @ torch.ones((1024, 1024), device="cuda")
        f_ip, f_ix, f_w = _leiden._ld.multiplex_fuse([(ip2, ix2, da_sub, True, 1.0, 0)], 2, launch_s.ptr)
    launch_s.synchronize()
    torch_s.synchronize()
    np.testing.assert_array_equal(cp.asnumpy(f_ip), np.array([0, 1, 2], dtype=cp.int64))
    np.testing.assert_array_equal(cp.asnumpy(f_ix), np.array([1, 0], dtype=cp.int32))
    np.testing.assert_array_equal(cp.asnumpy(f_w), np.array([1.0, 2.0], dtype=cp.float64))


def test_multiplex_unknown_gpu_producer_rejected_and_torch_subclass_dispatch(monkeypatch):
    """Unknown GPU implicit conversions raise ValueError; torch.Tensor subclasses dispatch via isinstance."""
    ld = _leiden._ld
    torch_was_loaded = "torch" in sys.modules

    class ForeignGPUWrapper:
        __module__ = "cupy_foreign"

        def __init__(self, arr: cp.ndarray):
            self._arr = arr

        def __dlpack__(self, *args, **kwargs):
            return self._arr.__dlpack__(*args, **kwargs)

        def __dlpack_device__(self):
            return self._arr.__dlpack_device__()

        def astype(self, dtype, order="K"):
            return self._arr.astype(dtype, order=order)

    ip2 = cp.array([0, 1, 2], dtype=cp.int64)
    ix2 = cp.array([1, 0], dtype=cp.int32)
    da2 = cp.array([1.0, 1.0], dtype=cp.float64)
    da2_strided = cp.array([1.0, 99.0, 2.0, 99.0], dtype=cp.float64)[::2]
    init2_strided = cp.array([0, 0, 1, 0], dtype=cp.int32)[::2]
    k_norm2 = cp.full((2, 1), 0.5, dtype=cp.float64)
    alpha = cp.array([1.0], dtype=cp.float64)
    labels2 = cp.empty(2, dtype=cp.int32)

    with pytest.raises(ValueError, match="Cannot determine producer CUDA stream"):
        ld.multiplex_fuse([(ip2, ix2, ForeignGPUWrapper(da2_strided), True, 1.0, 0)], 2, 0)

    with pytest.raises(ValueError, match="Cannot determine producer CUDA stream"):
        ld.multiplex_leiden(ip2, ix2, da2, k_norm2, alpha, 0, 0, ForeignGPUWrapper(init2_strided), labels2, 0)

    # Misaligned foreign GPU wrapper must be rejected BEFORE nanobind implicit conversion
    # so no misaligned GPU kernel is launched and the CUDA context stays clean.
    mis_buf = cp.zeros(32, dtype="u1")
    mis_w = cp.ndarray((2,), dtype="f8", memptr=mis_buf.data + 1, strides=(16,))
    mis_w_contig = cp.ndarray((2,), dtype="f8", memptr=mis_buf.data + 1)
    mis_i32 = cp.ndarray((2,), dtype="i4", memptr=mis_buf.data + 1, strides=(8,))
    k_out2 = cp.empty(2, dtype=cp.float64)

    with pytest.raises(ValueError, match="Cannot determine producer CUDA stream"):
        ld.multiplex_fuse([(ip2, ix2, ForeignGPUWrapper(mis_w), True, 1.0, 0)], 2, 0)
    cp.cuda.runtime.deviceSynchronize()

    with pytest.raises(ValueError, match="Cannot determine producer CUDA stream"):
        ld.multiplex_leiden(ip2, ix2, da2, k_norm2, alpha, 0, 0, ForeignGPUWrapper(mis_i32), labels2, 0)
    cp.cuda.runtime.deviceSynchronize()

    with pytest.raises(TypeError, match="C-contiguous"):
        ld.multiplex_layer_stats(ip2, ix2, ForeignGPUWrapper(mis_w), True, k_out2, 0)
    cp.cuda.runtime.deviceSynchronize()

    with pytest.raises(ValueError, match="aligned"):
        ld.multiplex_layer_stats(ip2, ix2, ForeignGPUWrapper(mis_w_contig), True, k_out2, 0)
    cp.cuda.runtime.deviceSynchronize()

    if not torch_was_loaded:
        assert "torch" not in sys.modules

    # Verify isinstance(obj, sys.modules["torch"].Tensor) dispatches to torch's stream even when
    # type(obj).__module__ == "torchweights" (not "torch").
    prod_s = cp.cuda.Stream(non_blocking=True)
    launch_s = cp.cuda.Stream(non_blocking=True)
    stream_queries: list[int] = []

    class FakeTorchTensor:
        def __init__(self, arr: cp.ndarray):
            self._arr = arr

        def numel(self) -> int:
            return int(self._arr.size)

        def element_size(self) -> int:
            return int(self._arr.dtype.itemsize)

        def data_ptr(self) -> int:
            return int(self._arr.data.ptr)

        def __dlpack__(self, *args, **kwargs):
            return self._arr.__dlpack__(*args, **kwargs)

        def __dlpack_device__(self):
            return self._arr.__dlpack_device__()

        def to(self, dtype):
            with prod_s:
                return FakeTorchTensor(self._arr.astype(dtype, copy=False))

        def contiguous(self):
            with prod_s:
                return FakeTorchTensor(cp.ascontiguousarray(self._arr))

    class ForeignTorchWeights(FakeTorchTensor):
        pass

    ForeignTorchWeights.__module__ = "torchweights"

    fake_torch = SimpleNamespace(
        Tensor=FakeTorchTensor,
        float64=cp.float64,
        int32=cp.int32,
        cuda=SimpleNamespace(
            current_stream=lambda dev: stream_queries.append(dev) or SimpleNamespace(cuda_stream=prod_s.ptr)
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    cp.cuda.runtime.deviceSynchronize()
    with prod_s:
        poison = cp.full(2, 9.0, dtype=cp.float64)
        prod_s.synchronize()
        del poison
        prod_s.add_callback(lambda _s, _st, _a: time.sleep(0.1), None)
        f_ip, f_ix, f_w = ld.multiplex_fuse(
            [(ip2, ix2, ForeignTorchWeights(da2_strided), True, 1.0, 0)],
            2,
            launch_s.ptr,
        )
    launch_s.synchronize()
    prod_s.synchronize()
    assert stream_queries, "Expected torch.cuda.current_stream to be queried for torchweights subclass"
    np.testing.assert_array_equal(cp.asnumpy(f_ip), np.array([0, 1, 2], dtype=cp.int64))
    np.testing.assert_array_equal(cp.asnumpy(f_ix), np.array([1, 0], dtype=cp.int32))
    np.testing.assert_array_equal(cp.asnumpy(f_w), np.array([1.0, 2.0], dtype=cp.float64))

    # Misaligned torch.Tensor is rejected before conversion.
    buf = cp.zeros(64, dtype=cp.uint8)
    mis_arr = cp.ndarray((2,), dtype=cp.float64, memptr=buf.data + 1, strides=(16,))
    with pytest.raises(ValueError, match="aligned"):
        ld.multiplex_fuse([(ip2, ix2, ForeignTorchWeights(mis_arr), True, 1.0, 0)], 2, launch_s.ptr)
    assert int(cp.arange(4).sum().item()) == 6


def _rb_directed_quality(layer, labels, resolution):
    adjacency = layer.toarray().astype(np.float64, copy=True)
    np.fill_diagonal(adjacency, 0.0)
    k_out = adjacency.sum(axis=1)
    k_in = adjacency.sum(axis=0)
    vol = k_out.sum()
    if vol == 0.0:
        return 0.0
    quality = adjacency - resolution * np.outer(k_out, k_in) / vol
    return float(quality[np.equal.outer(labels, labels)].sum())


def test_multiplex_directed_exact_quality_and_no_asymmetry_warning():
    # Two directed cycles (0->1->2->0 and 3->4->5->3) with weak cross-arcs.
    g1 = sparse.csr_matrix(
        (
            [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 0.1],
            ([0, 1, 2, 3, 4, 5, 0], [1, 2, 0, 4, 5, 3, 3]),
        ),
        shape=(6, 6),
        dtype=np.float64,
    )
    g2 = sparse.csr_matrix(
        (
            [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.1],
            ([0, 1, 2, 3, 4, 5, 4], [2, 0, 1, 5, 3, 4, 1]),
        ),
        shape=(6, 6),
        dtype=np.float64,
    )
    adata = AnnData(shape=(6, 0), obsp={"g1": g1, "g2": g2})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rsc.tl.leiden(
            adata,
            use=["obsp.g1", "obsp.g2"],
            resolution=[1.0, 1.2],
            layer_weights=[2.0, 1.5],
            directed=True,
            rng=0,
        )
    asym_warnings = [w for w in caught if "not symmetric" in str(w.message)]
    assert not asym_warnings

    labels = adata.obs["leiden"].cat.codes.to_numpy()
    assert len(set(labels[:3])) == 1
    assert len(set(labels[3:])) == 1
    assert labels[0] != labels[3]

    rb1 = _rb_directed_quality(g1, labels, 1.0)
    rb2 = _rb_directed_quality(g2, labels, 1.2)
    assert adata.uns["leiden"]["modularity"] == pytest.approx([rb1 / g1.sum(), rb2 / g2.sum()], rel=1e-12, abs=1e-12)
    assert adata.uns["leiden"]["quality"] == pytest.approx(2.0 * rb1 + 1.5 * rb2, rel=1e-12, abs=1e-12)
    assert adata.uns["leiden"]["params"]["directed"] == [True, True]


def test_multiplex_mixed_directed_and_undirected_layers():
    # Directed feed-forward layer paired with an undirected block layer.
    directed_layer = sparse.csr_matrix(
        (
            [4.0, 4.0, 4.0, 4.0, 0.2],
            ([0, 1, 2, 3, 0], [1, 2, 0, 4, 5]),
        ),
        shape=(6, 6),
        dtype=np.float64,
    )
    undirected_layer = sparse.csr_matrix(
        [
            [0, 2, 2, 0, 0, 0],
            [2, 0, 2, 0, 0, 0],
            [2, 2, 0, 0, 0, 0],
            [0, 0, 0, 0, 2, 2],
            [0, 0, 0, 2, 0, 2],
            [0, 0, 0, 2, 2, 0],
        ],
        dtype=np.float64,
    )
    adata = AnnData(shape=(6, 0), obsp={"dir": directed_layer, "undir": undirected_layer})
    rsc.tl.leiden(
        adata,
        use=["obsp.dir", "obsp.undir"],
        resolution=[1.0, 0.8],
        layer_weights=[1.5, 2.0],
        directed=[True, False],
        rng=7,
    )
    labels = adata.obs["leiden"].cat.codes.to_numpy()
    rb_dir = _rb_directed_quality(directed_layer, labels, 1.0)
    rb_undir = _rb_quality(undirected_layer, labels, 0.8)
    assert adata.uns["leiden"]["modularity"] == pytest.approx(
        [rb_dir / directed_layer.sum(), rb_undir / undirected_layer.sum()],
        rel=1e-12,
        abs=1e-12,
    )
    assert adata.uns["leiden"]["quality"] == pytest.approx(1.5 * rb_dir + 2.0 * rb_undir, rel=1e-12, abs=1e-12)
    assert adata.uns["leiden"]["params"]["directed"] == [True, False]

    # CPU vs GPU CSR and repeated runs are bitwise deterministic.
    res_cpu = leiden_multiplex(
        [directed_layer, undirected_layer],
        [1.0, 0.8],
        [1.5, 2.0],
        directed=[True, False],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(7),
    )
    from cupyx.scipy import sparse as cpx_sparse

    res_gpu = leiden_multiplex(
        [cpx_sparse.csr_matrix(directed_layer), cpx_sparse.csr_matrix(undirected_layer)],
        [1.0, 0.8],
        [1.5, 2.0],
        directed=[True, False],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(7),
    )
    np.testing.assert_array_equal(res_cpu.membership, res_gpu.membership)
    assert float.hex(res_cpu.quality) == float.hex(res_gpu.quality)
    assert [float.hex(q) for q in res_cpu.modularity] == [float.hex(q) for q in res_gpu.modularity]


def test_multiplex_directed_differs_from_undirected_null_model():
    # Directed star (0 -> 1, 0 -> 2, 0 -> 3): k_out = [3,0,0,0], k_in = [0,1,1,1].
    # For partition [0, 0, 1, 1]: directed null term for comm {0,1} is 3*1/3 = 1,
    # while undirected A + A.T has strengths [3,1,1,1], vol=6, null term = 4*4/6 = 8/3.
    star = sparse.csr_matrix(([1.0, 1.0, 1.0], ([0, 0, 0], [1, 2, 3])), shape=(4, 4), dtype=np.float64)
    init = np.array([0, 0, 1, 1], dtype=np.int32)
    res_dir = leiden_multiplex(
        [star, star],
        [1.0, 1.0],
        [1.0, 1.0],
        directed=True,
        use_weights=True,
        n_iterations=0,
        rng=np.random.default_rng(0),
        initial_membership=init,
    )
    expected_dir_rb = _rb_directed_quality(star, res_dir.membership, 1.0)
    expected_undir_rb = _rb_quality(star + star.T, res_dir.membership, 1.0)
    assert expected_dir_rb != pytest.approx(expected_undir_rb)
    assert res_dir.quality == pytest.approx(2.0 * expected_dir_rb, rel=1e-12, abs=1e-12)
    assert res_dir.modularity == pytest.approx([expected_dir_rb / 3.0, expected_dir_rb / 3.0], rel=1e-12, abs=1e-12)


def test_multiplex_directed_duplicates_self_loops_unweighted_and_zero_weight():
    # Non-canonical directed CSR with duplicate arc (0->1) and ignored self-loop (0->0).
    dup_dir = sparse.coo_matrix(
        ([5.0, 2.0, 3.0, 1.0, 1.0], ([0, 0, 0, 1, 2], [0, 1, 1, 2, 0])),
        shape=(3, 3),
        dtype=np.float64,
    ).tocsr()
    clean_dir = sparse.csr_matrix(([5.0, 1.0, 1.0], ([0, 1, 2], [1, 2, 0])), shape=(3, 3), dtype=np.float64)
    # Weighted: duplicate 2+3=5 matches clean_dir, self-loop 5.0 ignored.
    res_dup = leiden_multiplex(
        [dup_dir, clean_dir],
        [1.0, 1.0],
        [1.0, 0.0],
        directed=True,
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    res_clean = leiden_multiplex(
        [clean_dir, clean_dir],
        [1.0, 1.0],
        [1.0, 0.0],
        directed=True,
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_array_equal(res_dup.membership, res_clean.membership)
    assert res_dup.quality == pytest.approx(res_clean.quality, rel=1e-12, abs=1e-12)
    # Zero-weight second layer still reports its exact directed modularity.
    assert res_dup.modularity[1] == pytest.approx(
        _rb_directed_quality(clean_dir, res_dup.membership, 1.0) / clean_dir.sum(),
        rel=1e-12,
        abs=1e-12,
    )

    # Unweighted: duplicate arc (0->1) counts multiplicity 2, self-loop ignored.
    dup_coo_raw = sparse.csr_matrix(
        (
            np.array([5.0, 2.0, 3.0, 1.0, 1.0], dtype=np.float64),
            np.array([0, 1, 1, 2, 0], dtype=np.int32),
            np.array([0, 3, 4, 5], dtype=np.int32),
        ),
        shape=(3, 3),
    )
    expected_unw = sparse.csr_matrix(([2.0, 1.0, 1.0], ([0, 1, 2], [1, 2, 0])), shape=(3, 3), dtype=np.float64)
    res_unw = leiden_multiplex(
        [dup_coo_raw, expected_unw],
        [1.0, 1.0],
        [1.0, 1.0],
        directed=True,
        use_weights=False,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    assert res_unw.modularity[0] == pytest.approx(
        _rb_directed_quality(expected_unw, res_unw.membership, 1.0) / expected_unw.sum(),
        rel=1e-12,
        abs=1e-12,
    )


def test_multiplex_directed_hub_tier_and_subfloor_residuals():
    # Directed hub graph (deg > 256) exercises hub-tier directed move & refine kernels.
    n = 300
    rows = np.concatenate([np.zeros(n - 1, dtype=np.int32), np.arange(1, n, dtype=np.int32)])
    cols = np.concatenate([np.arange(1, n, dtype=np.int32), np.roll(np.arange(1, n, dtype=np.int32), -1)])
    data = np.ones(rows.size, dtype=np.float64)
    hub_dir = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    res_hub = leiden_multiplex(
        [hub_dir, hub_dir.T.tocsr()],
        [1.0, 1.0],
        [1.0, 0.5],
        directed=True,
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(3),
    )
    rb1 = _rb_directed_quality(hub_dir, res_hub.membership, 1.0)
    rb2 = _rb_directed_quality(hub_dir.T.tocsr(), res_hub.membership, 1.0)
    assert res_hub.quality == pytest.approx(rb1 + 0.5 * rb2, rel=1e-11, abs=1e-11)

    # Sub-floor directed residuals (k_norm < 2**-60) exercise K_f64 / top-1 / rest path.
    eps = 2.0**-70
    sub_dir = sparse.csr_matrix(
        ([1.0, eps, eps], ([0, 1, 2], [1, 2, 3])),
        shape=(4, 4),
        dtype=np.float64,
    )
    res_sub = leiden_multiplex(
        [sub_dir, sub_dir],
        [0.5, 0.5],
        [1.0, 1.0],
        directed=True,
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
    )
    rb_sub = _rb_directed_quality(sub_dir, res_sub.membership, 0.5)
    assert res_sub.quality == pytest.approx(2.0 * rb_sub, rel=1e-12, abs=1e-12)


def test_multiplex_directed_subnormal_strength_product():
    # The penalty on edge 2 -> 3 is normal after applying gamma, but the
    # intermediate strength product loses enough precision to flip the gain.
    h, gamma = 1e307, 2**20
    k = np.sqrt(h / gamma)
    graph = sparse.csr_matrix(([h, k, k, 1 - 5e-12], ([0, 2, 0, 2], [1, 1, 3, 3])), shape=(4, 4))
    adata = AnnData(shape=(4, 0), obsp={"a": graph, "b": graph})
    with pytest.raises(ValueError, match="Rescale"):
        rsc.tl.leiden(adata, use=["obsp.a", "obsp.b"], directed=True, resolution=gamma, rng=0)


def test_multiplex_directed_extreme_weights_and_low_level_guards():
    # Extreme reciprocal 1e308 directed edges stay finite without overflow.
    edge = sparse.csr_matrix(([1e308, 1e308], ([0, 1], [1, 0])), shape=(2, 2), dtype=np.float64)
    res_big = leiden_multiplex(
        [edge, edge],
        [0.5, 0.5],
        [1e-20, 1e-20],
        directed=True,
        use_weights=True,
        n_iterations=1,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_array_equal(res_big.membership, [0, 0])
    assert res_big.modularity == pytest.approx([0.5, 0.5])

    # Subnormal directed edge weight 2**-1074 stays finite.
    submin = np.nextafter(0.0, 1.0)
    tiny = sparse.csr_matrix(([submin, submin], ([0, 1], [1, 0])), shape=(2, 2), dtype=np.float64)
    res_tiny = leiden_multiplex(
        [tiny, tiny],
        [0.5, 0.5],
        [1.0, 1.0],
        directed=True,
        use_weights=True,
        n_iterations=1,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_array_equal(res_tiny.membership, [0, 0])
    assert np.isfinite(res_tiny.quality)

    # Low-level binding validates directed k_norm column count and k_in_raw shape.
    ld = _leiden._ld
    ip = cp.array([0, 1, 2], dtype=cp.int64)
    ix = cp.array([1, 0], dtype=cp.int32)
    da = cp.array([0.5, 0.5], dtype=cp.float64)
    labels_out = cp.empty(2, dtype=cp.int32)
    with pytest.raises(ValueError, match="2 \\* L_layers"):
        ld.multiplex_leiden(
            ip,
            ix,
            da,
            cp.full((2, 1), 0.5, dtype=cp.float64),
            cp.array([1.0], dtype=cp.float64),
            1,
            0,
            None,
            labels_out,
            0,
            directed=True,
        )
    with pytest.raises(ValueError, match="k_in_raw"):
        ld.multiplex_layer_modularity(
            ip,
            ix,
            da,
            True,
            cp.array([0, 0], dtype=cp.int32),
            1,
            cp.array([0.5, 0.5], dtype=cp.float64),
            1.0,
            1.0,
            0,
            k_in_raw=cp.array([0.5], dtype=cp.float64),
        )


def test_multiplex_directed_mudata_mapping():
    pytest.importorskip("mudata")
    import mudata

    g1 = sparse.csr_matrix(([3.0, 3.0, 3.0, 3.0], ([0, 1, 2, 3], [1, 0, 3, 2])), shape=(4, 4), dtype=np.float64)
    g2 = sparse.csr_matrix(([2.0, 2.0], ([0, 2], [1, 3])), shape=(4, 4), dtype=np.float64)
    mdata = mudata.MuData(
        {
            "rna": AnnData(shape=(4, 0), obsp={"connectivities": g1}),
            "velo": AnnData(shape=(4, 0), obsp={"connectivities": g2}),
        }
    )
    rsc.tl.leiden(
        mdata,
        use={"rna": None, "velo": None},
        directed={"rna": False, "velo": True},
        layer_weights={"rna": 1.0, "velo": 2.0},
        rng=0,
    )
    labels = mdata.obs["leiden"].cat.codes.to_numpy()
    rb_rna = _rb_quality(g1, labels, 1.0)
    rb_velo = _rb_directed_quality(g2, labels, 1.0)
    assert mdata.uns["leiden"]["quality"] == pytest.approx(rb_rna + 2.0 * rb_velo, rel=1e-12, abs=1e-12)
    assert mdata.uns["leiden"]["params"]["directed"] == [False, True]


@pytest.mark.parametrize(("scale", "weight"), [(1.0, 1e20), (2.0**996, 1e30)])
def test_multiplex_one_active_community_per_layer(scale, weight):
    # Both layers have Q = 1 - gamma, even though the partition has two
    # communities. A tiny residual here would dominate the weighted quality.
    triangle = sparse.csr_matrix(([1.0, 1.0, 1.1], ([0, 0, 1], [1, 3, 3])), shape=(5, 5))
    pair = sparse.csr_matrix(([1.0, 1.0], ([2, 4], [4, 2])), shape=(5, 5))
    adata = AnnData(shape=(5, 0), obsp={"triangle": (triangle + triangle.T) * scale, "pair": pair * scale})
    initial = [0, 0, 1, 0, 1]
    rsc.tl.leiden(
        adata,
        use=["obsp.triangle", "obsp.pair"],
        directed=[False, True],
        layer_weights=[weight, 1.0],
        initial_membership=initial,
        n_iterations=-1,
        rng=0,
    )
    np.testing.assert_array_equal(adata.obs["leiden"].cat.codes, initial)
    np.testing.assert_array_equal(adata.uns["leiden"]["modularity"], [0.0, 0.0])
    assert adata.uns["leiden"]["quality"] == 0.0


def test_multiplex_layer_stats_rejects_overlapping_output():
    ip = cp.array([0, 1, 2], dtype=cp.int64)
    ix = cp.array([1, 0], dtype=cp.int32)
    weights = cp.ones(3, dtype=cp.float64)
    for output in (weights[:2], weights[1:], ip[:2].view(cp.float64)):
        with pytest.raises(ValueError, match="overlap"):
            _leiden._ld.multiplex_layer_stats(ip, ix, weights[:2], True, output, 0)


@pytest.mark.parametrize("xp", [np, cp], ids=["cpu", "gpu"])
def test_multiplex_native_rejects_narrowing_init_labels(xp):
    ip = cp.array([0, 1, 2], dtype=cp.int64)
    ix = cp.array([1, 0], dtype=cp.int32)
    data = cp.full(2, 0.5, dtype=cp.float64)
    k_norm = data.reshape(2, 1)
    alpha = cp.ones(1, dtype=cp.float64)
    init = xp.array([0, 2**32], dtype=xp.int64)
    labels = cp.empty(2, dtype=cp.int32)
    with pytest.raises(ValueError, match="init_labels.*int32"):
        _leiden._ld.multiplex_leiden(ip, ix, data, k_norm, alpha, 0, 0, init, labels, 0)


def test_multiplex_directed_zero_penalty_still_active():
    # The second community is a pure sink in one layer and a pure source
    # in the other. In each layer the normalized penalty and edge sum are 2/3.
    graph = sparse.csr_matrix(([1.0, 1.0, 1.0], ([0, 1, 1], [1, 0, 2])), shape=(3, 3))
    result = leiden_multiplex(
        [graph, graph.T.tocsr()],
        [0.5, 0.5],
        [1.0, 1.0],
        directed=True,
        use_weights=True,
        initial_membership=[0, 0, 1],
        n_iterations=0,
        rng=np.random.default_rng(0),
    )
    assert result.modularity == pytest.approx([1 / 3, 1 / 3])


def _cpm_layer_quality(mat, labels: np.ndarray, gamma: float, *, directed: bool) -> float:
    dense = mat.toarray().astype(np.float64) if sparse.issparse(mat) else np.asarray(mat, dtype=np.float64)
    np.fill_diagonal(dense, 0.0)
    labels = np.asarray(labels, dtype=np.int64)
    same = labels[:, None] == labels[None, :]
    observed = float(dense[same].sum())
    counts = np.bincount(labels).astype(np.float64)
    possible = float(np.sum(counts * (counts - 1.0)))
    return (observed - gamma * possible) * (1.0 if directed else 0.5)


def test_multiplex_cpm_large_undirected_edge():
    # Twice the edge weight exceeds float64, while the undirected score fits.
    edge = sparse.csr_matrix([[0.0, 1e308], [1e308, 0.0]])
    adata = AnnData(shape=(2, 0), obsp={"g": edge, "empty": sparse.csr_matrix((2, 2))})
    rsc.tl.leiden(adata, use=["obsp.g", "obsp.empty"], resolution=0.0, objective_function="cpm", rng=0)
    assert adata.uns["leiden"]["modularity"] == [1e308, 0.0]
    assert adata.uns["leiden"]["quality"] == 1e308


def test_multiplex_cpm_readonly_csr():
    edge = sparse.csr_matrix([[0.0, 1.0], [1.0, 0.0]])
    for array in (edge.indptr, edge.indices, edge.data):
        array.flags.writeable = False
    adata = AnnData(shape=(2, 0), obsp={"a": edge, "b": edge})
    rsc.tl.leiden(adata, use=["obsp.a", "obsp.b"], resolution=0.25, objective_function="cpm", rng=0)
    assert adata.uns["leiden"]["modularity"] == [0.75, 0.75]
    assert adata.uns["leiden"]["quality"] == 1.5


def test_multiplex_cpm_undirected_exact_quality_and_scaling():
    n = 12
    g1 = np.zeros((n, n), dtype=np.float64)
    g2 = np.zeros((n, n), dtype=np.float64)
    for b in (range(0, 6), range(6, 12)):
        for i in b:
            for j in b:
                if i != j:
                    g1[i, j] = 0.8
                    g2[i, j] = 0.4
    g1[0, 6] = g1[6, 0] = 0.05
    g2[1, 7] = g2[7, 1] = 0.05
    csr1, csr2 = sparse.csr_matrix(g1), sparse.csr_matrix(g2)

    adata = AnnData(shape=(n, 0), obsp={"l1": csr1, "l2": csr2})
    rsc.tl.leiden(
        adata,
        use=["obsp.l1", "obsp.l2"],
        resolution=[0.4, 0.2],
        layer_weights=[1.0, 2.0],
        objective_function="cpm",
        rng=0,
    )
    assert adata.uns["leiden"]["params"]["objective_function"] == "cpm"
    labels = adata.obs["leiden"].cat.codes.to_numpy()
    assert len(np.unique(labels)) == 2
    assert len(np.unique(labels[:6])) == 1
    assert len(np.unique(labels[6:])) == 1

    q1 = _cpm_layer_quality(csr1, labels, 0.4, directed=False)
    q2 = _cpm_layer_quality(csr2, labels, 0.2, directed=False)
    assert adata.uns["leiden"]["modularity"] == pytest.approx([q1, q2], rel=1e-12, abs=1e-12)
    assert adata.uns["leiden"]["quality"] == pytest.approx(q1 + 2.0 * q2, rel=1e-12, abs=1e-12)

    # Scaling all layer weights by 10 preserves partition and scales quality by 10.
    adata_scaled = AnnData(shape=(n, 0), obsp={"l1": csr1, "l2": csr2})
    rsc.tl.leiden(
        adata_scaled,
        use=["obsp.l1", "obsp.l2"],
        resolution=[0.4, 0.2],
        layer_weights=[10.0, 20.0],
        objective_function="CPM",
        rng=0,
    )
    pd.testing.assert_series_equal(adata.obs["leiden"], adata_scaled.obs["leiden"])
    assert adata_scaled.uns["leiden"]["quality"] == pytest.approx(10.0 * adata.uns["leiden"]["quality"], rel=1e-12)


def test_multiplex_cpm_directed_and_mixed_host_gpu_determinism():
    n = 16
    rng = np.random.default_rng(23)
    undir = np.zeros((n, n), dtype=np.float64)
    direc = np.zeros((n, n), dtype=np.float64)
    for b in (range(0, 8), range(8, 16)):
        for i in b:
            for j in b:
                if i < j:
                    w = float(rng.uniform(0.5, 1.0))
                    undir[i, j] = undir[j, i] = w
                    # One-way directed arcs inside each block
                    direc[i, j] = float(rng.uniform(0.4, 0.9))
    undir[0, 8] = undir[8, 0] = 0.05
    direc[1, 9] = 0.05
    csr_u = sparse.csr_matrix(undir)
    csr_d = sparse.csr_matrix(direc)

    a_cpu = AnnData(shape=(n, 0), obsp={"u": csr_u, "d": csr_d})
    a_gpu = AnnData(
        shape=(n, 0),
        obsp={"u": gpu_sparse.csr_matrix(csr_u), "d": gpu_sparse.csr_matrix(csr_d)},
    )
    for adata in (a_cpu, a_gpu):
        rsc.tl.leiden(
            adata,
            use=["obsp.u", "obsp.d"],
            directed=[False, True],
            resolution=[0.3, 0.25],
            layer_weights=[1.0, 1.5],
            objective_function="cpm",
            n_iterations=-1,
            rng=5,
        )
    pd.testing.assert_series_equal(a_cpu.obs["leiden"], a_gpu.obs["leiden"])
    assert float.hex(a_cpu.uns["leiden"]["quality"]) == float.hex(a_gpu.uns["leiden"]["quality"])
    labels = a_cpu.obs["leiden"].cat.codes.to_numpy()
    qu = _cpm_layer_quality(csr_u, labels, 0.3, directed=False)
    qd = _cpm_layer_quality(csr_d, labels, 0.25, directed=True)
    assert a_cpu.uns["leiden"]["modularity"] == pytest.approx([qu, qd], rel=1e-12, abs=1e-12)
    assert a_cpu.uns["leiden"]["quality"] == pytest.approx(qu + 1.5 * qd, rel=1e-12, abs=1e-12)
    assert a_cpu.uns["leiden"]["params"]["directed"] == [False, True]
    assert a_cpu.uns["leiden"]["params"]["objective_function"] == "cpm"


def test_multiplex_cpm_empty_layer_contributes_null_penalty():
    # Layer 0 has a 4-clique of weight 1.0 with gamma=0.0;
    # Layer 1 is empty (no edges) with gamma=2.0 (exceeds layer 0 edge weight).
    # In CPM, layer 1's null-model penalty must split the clique into singletons.
    n = 4
    mat = np.ones((n, n), dtype=np.float64) - np.eye(n, dtype=np.float64)
    g0 = sparse.csr_matrix(mat)
    g1 = sparse.csr_matrix((n, n), dtype=np.float64)
    res_split = leiden_multiplex(
        [g0, g1],
        [0.0, 2.0],
        [1.0, 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
        objective_function="cpm",
    )
    assert res_split.n_clusters == n
    assert res_split.modularity == [0.0, 0.0]
    assert res_split.quality == 0.0

    # With gamma=0.25 on empty layer 1, the clique stays merged and layer 1
    # reports its negative CPM penalty -0.5 * 0.25 * 4 * 3 = -1.5.
    res_merged = leiden_multiplex(
        [g0, g1],
        [0.0, 0.25],
        [1.0, 1.0],
        use_weights=True,
        n_iterations=2,
        rng=np.random.default_rng(0),
        objective_function="cpm",
    )
    assert res_merged.n_clusters == 1
    assert res_merged.modularity == pytest.approx([6.0, -1.5], rel=1e-12, abs=1e-12)
    assert res_merged.quality == pytest.approx(4.5, rel=1e-12, abs=1e-12)


def test_multiplex_cpm_validation_and_mudata():
    g1 = sparse.csr_matrix(([2.0, 2.0, 2.0, 2.0], ([0, 1, 2, 3], [1, 0, 3, 2])), shape=(4, 4), dtype=np.float64)
    g2 = sparse.csr_matrix(([1.0, 1.0], ([0, 2], [1, 3])), shape=(4, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="objective_function"):
        leiden_multiplex(
            [g1, g2],
            [0.5, 0.5],
            [1.0, 1.0],
            use_weights=True,
            n_iterations=2,
            rng=np.random.default_rng(0),
            objective_function="rb",
        )

    # Low-level multiplex_layer_cpm rejects negative gamma and invalid labels
    ld = _leiden._ld
    ip = cp.array([0, 1, 2], dtype=cp.int64)
    ix = cp.array([1, 0], dtype=cp.int32)
    da = cp.array([1.0, 1.0], dtype=cp.float64)
    with pytest.raises(ValueError, match="gamma"):
        ld.multiplex_layer_cpm(ip, ix, da, True, cp.array([0, 0], dtype=cp.int32), 1, -0.5, False, 0)
    with pytest.raises(ValueError):
        ld.multiplex_layer_cpm(ip, ix, da, True, cp.array([0, 2], dtype=cp.int32), 1, 0.5, False, 0)

    mudata = pytest.importorskip("mudata")
    mdata = mudata.MuData(
        {
            "rna": AnnData(shape=(4, 0), obsp={"connectivities": g1}),
            "velo": AnnData(shape=(4, 0), obsp={"connectivities": g2}),
        }
    )
    rsc.tl.leiden(
        mdata,
        use={"rna": None, "velo": None},
        directed={"rna": False, "velo": True},
        resolution={"rna": 0.5, "velo": 0.25},
        layer_weights={"rna": 1.0, "velo": 2.0},
        objective_function="cpm",
        rng=0,
    )
    labels = mdata.obs["leiden"].cat.codes.to_numpy()
    q_rna = _cpm_layer_quality(g1, labels, 0.5, directed=False)
    q_velo = _cpm_layer_quality(g2, labels, 0.25, directed=True)
    assert mdata.uns["leiden"]["modularity"] == pytest.approx([q_rna, q_velo], rel=1e-12, abs=1e-12)
    assert mdata.uns["leiden"]["quality"] == pytest.approx(q_rna + 2.0 * q_velo, rel=1e-12, abs=1e-12)
    assert mdata.uns["leiden"]["params"]["objective_function"] == "cpm"

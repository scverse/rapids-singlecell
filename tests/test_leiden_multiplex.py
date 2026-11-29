from __future__ import annotations

from importlib.util import find_spec

import cupy as cp
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from cupyx.scipy import sparse as gpu_sparse
from scipy import sparse

import rapids_singlecell as rsc
from rapids_singlecell.get._utils import A
from rapids_singlecell.tools import _leiden, _leiden_multiplex, _leiden_multiplex_moves
from rapids_singlecell.tools._leiden_multiplex import leiden_multiplex
from rapids_singlecell.tools._leiden_multiplex_moves import _group_sum

if find_spec("mudata") is not None:
    from mudata import MuData
else:
    MuData = None

pytestmark = pytest.mark.skipif(_leiden._ld is None or not hasattr(_leiden._ld, "leiden"), reason="no native Leiden")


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
    rsc.tl.leiden(mdata, use={"rna": None, "atac": None}, layer_weights=weights, resolution=resolution, rng=0)
    labels = mdata.obs["leiden"].cat.codes.to_numpy()
    # Normalizing each layer before adding its quality would put all four cells together.
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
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


def test_small_layer_retains_its_edge():
    # The strong layer favors two singletons. Merging the other pair improves
    # only the weak layer, whose edges follow the strong ones in sorted order.
    left = sparse.csr_matrix(([1.0, 1.0], ([0, 1], [1, 0])), shape=(4, 4))
    right = sparse.csr_matrix(([1.0, 1.0], ([2, 3], [3, 2])), shape=(4, 4))
    adata = AnnData(shape=(4, 0), obsp={"left": left, "right": right})
    rsc.tl.leiden(adata, use=["obsp.left", "obsp.right"], layer_weights=[1, 1e-20], resolution=[3, 1], rng=2)
    np.testing.assert_array_equal(adata.obs["leiden"].cat.codes, [1, 2, 0, 0])
    np.testing.assert_array_equal(adata.uns["leiden"]["modularity"], [-1.5, 0])


def test_group_sum_isolates_long_groups():
    # Neither end of the middle group aligns with a 512-entry reduction tile.
    lengths = np.array([17, 2049, 27])
    weights = np.array([1.0, 2.0**-75, 0.5])
    keys = cp.asarray(np.repeat(np.arange(3), lengths))
    unique, sums = _group_sum(keys, cp.asarray(np.repeat(weights, lengths)))
    np.testing.assert_array_equal(unique.get(), np.arange(3))
    np.testing.assert_array_equal(sums.get(), lengths * weights)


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


def test_multiplex_restrict_to(layers):
    # Even-indexed cells reproduce the four-cell reference after restricting both layers.
    rna, atac = 4 * layers[0], layers[1]
    graphs = {key: sparse.kron(g, np.ones((2, 2)), format="csr") for key, g in [("rna", rna), ("atac", atac)]}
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


def test_multiplex_large_layer_indices(layers, monkeypatch):
    # Exercise both index-width paths using small CSR arrays.
    monkeypatch.setattr(_leiden_multiplex_moves, "_INT32_MAX", 3)
    monkeypatch.setattr(_leiden, "_COMPACTION_CHUNK", 3)
    rna, atac = layers
    rna.setdiag(100)
    adata = AnnData(shape=(4, 0), obsp={"a": gpu_sparse.csr_matrix(rna), "b": atac})
    use = ["obsp.a", "obsp.b"]
    np.testing.assert_array_equal(rsc.tl.leiden(adata, use=use, out=True, rng=1).codes, [0, 0, 0, 0])
    monkeypatch.setattr(_leiden_multiplex, "_CSR_NNZ_LIMIT", 3)
    with pytest.raises(ValueError, match="CuPy 14.1"):
        rsc.tl.leiden(adata, use=use)

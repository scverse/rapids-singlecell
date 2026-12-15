from __future__ import annotations

import _warnings
import sys
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from threading import Barrier, Event
from types import SimpleNamespace

import cupy as cp
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from cupyx.scipy import sparse as cpx_sparse
from natsort import natsorted
from scanpy.datasets import pbmc3k_processed, pbmc68k_reduced
from scipy import sparse
from scipy.sparse.csgraph import connected_components

import rapids_singlecell as rsc
from rapids_singlecell._utils._random import _LegacyRng
from rapids_singlecell.tools import _leiden

HAS_NATIVE = _leiden._ld is not None and hasattr(_leiden._ld, "leiden")
needs_native = pytest.mark.skipif(not HAS_NATIVE, reason="native Leiden extension not built")
FLAVORS = ["cugraph", pytest.param("rsc", marks=needs_native)]


@pytest.fixture
def adata_neighbors():
    return pbmc68k_reduced()


@pytest.fixture
def unpatched_warn(monkeypatch):
    """The interpreter's own `warnings.warn`, for tests of a warning's location.

    `rapids_dask_dependency.utils.patch_warning_stacklevel` restores the function
    without try/finally, so after some dask tests a wrapper stays installed that
    moves every warning up the stack.
    """
    monkeypatch.setattr(warnings, "warn", _warnings.warn)


# ---------- helpers ----------


def _graph(name):
    """CSR test graphs (fp32, canonical, symmetric)."""
    if name == "pbmc68k":
        a = pbmc68k_reduced().obsp["connectivities"]
    elif name == "pbmc3k":
        a = pbmc3k_processed().obsp["connectivities"]
    elif name == "sbm":
        rng = np.random.default_rng(1)
        blocks = np.repeat(np.arange(30), 20)
        iu = np.triu_indices(blocks.size, 1)
        same = blocks[iu[0]] == blocks[iu[1]]
        keep = rng.random(iu[0].size) < np.where(same, 0.4, 0.004)
        a = sparse.coo_matrix((np.ones(keep.sum()), (iu[0][keep], iu[1][keep])), shape=(600, 600))
        a = a + a.T
    elif name == "rings":  # 30 cliques of 5, each linked to the next
        rows, cols = [], []
        for q in range(30):
            iu = np.triu_indices(5, 1)
            rows += list(5 * q + iu[0]) + [5 * q + 4]
            cols += list(5 * q + iu[1]) + [5 * ((q + 1) % 30)]
        a = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(150, 150))
        a = a + a.T
    elif name == "pairs":  # weakly linked pairs: refinement re-enters TOP
        rng = np.random.default_rng(0)
        rows, cols, w = [], [], []
        for i in range(30):
            rows += [2 * i] + ([2 * i + 1] if i < 29 else [])
            cols += [2 * i + 1] + ([2 * i + 2] if i < 29 else [])
            w += list(rng.uniform(0.8, 1.2, 2 if i < 29 else 1))
        a = sparse.coo_matrix((w, (rows, cols)), shape=(60, 60))
        a = a + a.T
    elif name == "star":  # a hub of degree 3000 and a path through its leaves
        n = 3001
        rows = [0] * 3000 + list(range(1, n - 1))
        cols = list(range(1, n)) + list(range(2, n))
        a = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        a = a + a.T
    elif name == "components":  # blocks plus isolated vertices
        rng = np.random.default_rng(2)
        mats = [sparse.random(40 + 9 * i, 40 + 9 * i, density=0.15, random_state=rng) for i in range(5)]
        a = sparse.block_diag([*mats, sparse.csr_matrix((20, 20))])
        a = a + a.T
    else:
        raise ValueError(name)
    a = sparse.csr_matrix(a, dtype=np.float32)
    a.setdiag(0)
    a.eliminate_zeros()
    a.sort_indices()
    return a


def native(adjacency, resolutions=(0.5, 1.0), seed=3, n_iterations=2, **kwargs):
    """``flavor='rsc'`` with the native seed ``seed`` for every resolution."""
    return _leiden._leiden_rsc(
        adjacency,
        [float(r) for r in np.atleast_1d(resolutions)],
        rng=_LegacyRng(seed),
        n_iterations=n_iterations,
        use_weights=kwargs.pop("use_weights", True),
        **kwargs,
    )


def assert_same(a, b):
    """Bitwise equal labels and modularity."""
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert x.membership.tobytes() == y.membership.tobytes()
        assert float.hex(x.modularity) == float.hex(y.modularity)
        assert x.n_clusters == y.n_clusters


def _fp64_modularity(adjacency, labels, resolution, *, use_weights=True, directed=False):
    """Q with resolution, float64 on the host; diagonal and non-positive entries ignored."""
    m = sparse.coo_matrix(adjacency)
    w = m.data.astype(np.float64)
    counted = (m.row != m.col) & ((w > 0) if use_weights else (w != 0))
    row, col = m.row[counted], m.col[counted]
    w = w[counted] if use_weights else np.ones(counted.sum())
    labels = np.asarray(labels)
    two_m = w.sum()
    inner = w[labels[row] == labels[col]].sum()
    volumes = np.bincount(labels, weights=np.bincount(row, w, m.shape[0]))
    incoming = np.bincount(labels, weights=np.bincount(col, w, m.shape[0])) if directed else volumes
    return inner / two_m - resolution * ((volumes / two_m) * (incoming / two_m)).sum()


def _disconnected(adjacency, labels):
    """Number of communities whose induced subgraph is not connected."""
    m = sparse.coo_matrix(adjacency)
    keep = (labels[m.row] == labels[m.col]) & (m.row != m.col)
    keep &= m.data > 0
    inner = sparse.csr_matrix((np.ones(keep.sum()), (m.row[keep], m.col[keep])), adjacency.shape)
    _, comp = connected_components(inner, directed=False)
    pieces = {(int(c), int(lab)) for c, lab in zip(comp, labels, strict=True)}
    return len(pieces) - len(set(labels.tolist()))


def _assert_size_ordered(labels: pd.Series):
    assert labels.cat.categories.tolist() == [str(i) for i in range(len(labels.cat.categories))]
    codes = labels.cat.codes.to_numpy()
    sizes = np.bincount(codes)
    assert (sizes > 0).all()
    assert (np.diff(sizes) <= 0).all()
    # equal sizes: ordered by their first cell
    first = np.array([np.flatnonzero(codes == c)[0] for c in range(sizes.size)])
    for a in range(sizes.size - 1):
        if sizes[a] == sizes[a + 1]:
            assert first[a] < first[a + 1]


def _with_index_dtypes(a, indptr_dtype, indices_dtype):
    b = sparse.csr_matrix(a, copy=True)
    # set after construction: scipy's constructor would downcast to int32
    b.indptr = b.indptr.astype(indptr_dtype)
    b.indices = b.indices.astype(indices_dtype)
    return b


# ---------- API: ports of scanpy's and rsc's leiden tests ----------


def test_resolution_column_names(adata_neighbors, monkeypatch):
    calls = _record_flavor_calls(monkeypatch)
    res = np.float32(0.1)
    with pytest.raises(ValueError, match="repeat"):
        rsc.tl.leiden(adata_neighbors, resolution=[res, float(res)])
    with pytest.raises(ValueError, match="distinct numeric resolutions"):
        rsc.tl.leiden(adata_neighbors, resolution=[1, 1.0], out=True)
    assert not calls
    rsc.tl.leiden(adata_neighbors, resolution=[res, 0.1])
    assert {f"leiden_{res}", "leiden_0.1"} <= set(adata_neighbors.obs)


def test_return_labels(adata_neighbors, monkeypatch):
    _record_flavor_calls(monkeypatch)
    single = rsc.tl.leiden(adata_neighbors, resolution=[0.5], out=True)
    several = rsc.tl.leiden(adata_neighbors, resolution=[0.5, 1.0], out=True)
    assert isinstance(single, pd.Categorical)
    assert list(several) == [0.5, 1.0]
    for labels in several.values():
        pd.testing.assert_extension_array_equal(labels, single)
    assert {"leiden", "leiden_0.5", "leiden_1.0"}.isdisjoint(adata_neighbors.obs)
    assert "leiden" not in adata_neighbors.uns


@pytest.mark.parametrize("n", [127, 128, 10_001])
def test_leiden_label_categories(n):
    codes = np.arange(n, dtype=np.int32)[::-1]
    part = SimpleNamespace(n_clusters=n, membership=codes)
    actual = _leiden._leiden_labels(None, part, restrict_to=None, indices=None)
    expected = pd.Categorical.from_codes(codes, categories=[str(i) for i in range(n)])
    pd.testing.assert_extension_array_equal(actual, expected)
    pd.testing.assert_index_equal(actual.categories, expected.categories, exact=True)


def test_restricted_output_key_is_literal(adata_neighbors, monkeypatch):
    pytest.importorskip("anndata.acc")
    _record_flavor_calls(monkeypatch)
    even = np.arange(adata_neighbors.n_obs) % 2 == 0
    adata_neighbors.obs["parent"] = pd.Categorical(np.where(even, "a", "b"))
    rsc.tl.leiden(adata_neighbors, restrict_to=("parent", ["a"]), out="obs.leiden")
    np.testing.assert_array_equal(adata_neighbors.obs["leiden"], np.where(even, "a,0", "b"))
    assert "leiden" in adata_neighbors.uns
    assert "leiden_R" not in adata_neighbors.obs
    assert "leiden_R" not in adata_neighbors.uns


@needs_native
def test_integer_duplicate_edges():
    a = sparse.csr_matrix(([1, 3, 2, 4, 1, 1], [1, 1, 0, 0, 2, 1], [0, 2, 5, 6]), shape=(3, 3))
    counted = sparse.csr_matrix([[0, 2, 0], [2, 0, 1], [0, 1, 0]], dtype=np.float32)
    assert_same(native(a, [4], use_weights=False), native(counted, [4]))
    a.data[0] = -1
    with pytest.raises(ValueError, match="finite and non-negative"):
        native(a)


@needs_native
def test_integer_csr_rebuild_checks_storage():
    bad = sparse.eye(3, dtype=np.int32, format="csr")
    bad.indptr[-1] -= 1
    with pytest.raises(ValueError, match="indptr must end at nnz"):
        native(bad)


@needs_native
@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize(("stored", "indptr"), [(True, [0, 1, 0]), (False, [0, 1, 0]), (False, [0, 0])])
def test_invalid_empty_csr(device, stored, indptr):
    a = sparse.csr_matrix([[0, 1], [1, 0]] if stored else (2, 2), dtype=np.float32)
    if device:
        a = cpx_sparse.csr_matrix(a)
    a.indptr = (cp if device else np).asarray(indptr, dtype=np.int32)
    with pytest.raises(ValueError, match="indptr"):
        native(a)


@needs_native
@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize(
    ("indptr", "indices", "data", "match"),
    [
        ([1, 1, 2, 2], [1, 0], [1.0, 1.0], "indptr"),
        ([0, 1, 2, 3], [1, 0], [1.0, 1.0], "indptr"),
        ([0, 2, 1, 2], [1, 0], [1.0, 1.0], "indptr"),
        ([0, 1, 2], [1, 0], [1.0, 1.0], r"n \+ 1"),
        ([0, 1, 2, 2], [-1, 0], [1.0, 1.0], "out of range"),
        ([0, 1, 2, 2], [3, 0], [1.0, 1.0], "out of range"),
        ([0, 1, 2, 2], [1, 0], [1.0], "equal length"),
    ],
)
def test_malformed_csc_rejected_before_tocsr(device, indptr, indices, data, match):
    xp = cp if device else np
    base = sparse.csc_matrix((3, 3), dtype=np.float32)
    mat = cpx_sparse.csc_matrix(base) if device else base
    mat.indptr = xp.asarray(indptr, dtype=np.int32)
    mat.indices = xp.asarray(indices, dtype=np.int32)
    mat.data = xp.asarray(data, dtype=np.float32)
    with pytest.raises(ValueError, match=match):
        native(mat)


@needs_native
@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize(
    ("indptr", "indices", "data", "match"),
    [
        ([0, 1, 2, 2, 3], [1, 0], [1.0, 1.0], "indptr"),
        ([0, 2, 1, 2, 2], [1, 0], [1.0, 1.0], "indptr"),
        ([0, 1, 2, 2, 2], [-1, 0], [1.0, 1.0], "out of range"),
        ([0, 1, 2, 2, 2], [4, 0], [1.0, 1.0], "out of range"),
        ([0, 1, 2, 2, 2], [1, 0], [1.0], "equal length"),
    ],
)
def test_malformed_csr_with_restrict_to_rejected(device, indptr, indices, data, match):
    xp = cp if device else np
    base = sparse.csr_matrix((4, 4), dtype=np.float32)
    mat = cpx_sparse.csr_matrix(base) if device else base
    mat.indptr = xp.asarray(indptr, dtype=np.int32)
    mat.indices = xp.asarray(indices, dtype=np.int32)
    mat.data = xp.asarray(data, dtype=np.float32)
    adata = AnnData(
        np.zeros((4, 2), dtype=np.float32),
        obs=pd.DataFrame({"g": pd.Categorical(["a", "a", "b", "b"])}),
    )
    with pytest.raises(ValueError, match=match):
        rsc.tl.leiden(adata, adjacency=mat, restrict_to=("g", ["a"]))


@needs_native
@pytest.mark.parametrize("device", [False, True])
def test_restrict_to_mismatched_adjacency_shape_raises(device):
    """restrict_to validates adjacency.shape == (n_obs, n_obs) before slicing."""
    adj = sparse.csr_matrix([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    if device:
        adj = cpx_sparse.csr_matrix(adj)
    adata = AnnData(
        np.zeros((4, 2), dtype=np.float32),
        obs=pd.DataFrame({"g": pd.Categorical(["a", "b", "a", "b"])}),
    )
    with pytest.raises(ValueError, match=r"\(4, 4\).*\(2, 2\)"):
        rsc.tl.leiden(adata, adjacency=adj, restrict_to=("g", ["a"]))


@needs_native
@pytest.mark.parametrize("device", [False, True])
def test_unrestricted_mismatched_adjacency_shape_raises(device):
    """Unrestricted leiden validates adjacency.shape == (n_obs, n_obs) even with out=True."""
    adj = sparse.csr_matrix([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    if device:
        adj = cpx_sparse.csr_matrix(adj)
    adata = AnnData(np.zeros((4, 2), dtype=np.float32))
    with pytest.raises(ValueError, match=r"\(4, 4\).*\(2, 2\)"):
        rsc.tl.leiden(adata, adjacency=adj, out=True)


@needs_native
@pytest.mark.parametrize("layout", ["strided", "mixed"])
def test_device_csr_layout(layout):
    a = _graph("rings")
    with cp.cuda.using_allocator(cp.get_default_memory_pool().malloc):
        dev = cpx_sparse.csr_matrix(a)
        if layout == "strided":
            dev.data = cp.repeat(dev.data, 2)[::2]
        else:
            with cp.cuda.using_allocator(cp.cuda.malloc_managed):
                dev.data = dev.data.copy()
        assert_same(native(dev), native(a))


@needs_native
def test_strided_cupy_sparse_inputs():
    """Reversed/strided CuPy CSC and CSR backing arrays normalize safely before cuSPARSE/slicing."""
    ref2 = sparse.csc_matrix(
        (
            np.array([1.0, 1.0], dtype=np.float64),
            np.array([1, 0], dtype=np.int32),
            np.array([0, 1, 2], dtype=np.int32),
        ),
        shape=(2, 2),
    )
    csc_rev_data = cpx_sparse.csc_matrix((2, 2), dtype=np.float64)
    csc_rev_data.indptr = cp.array([0, 1, 2], dtype=cp.int32)
    csc_rev_data.indices = cp.array([1, 0], dtype=cp.int32)
    csc_rev_data.data = cp.array([1.0, 1.0], dtype=cp.float64)[::-1]
    assert_same(native(csc_rev_data), native(ref2))

    csc_all_rev = cpx_sparse.csc_matrix((2, 2), dtype=np.float64)
    csc_all_rev.indptr = cp.array([2, 1, 0], dtype=cp.int32)[::-1]
    csc_all_rev.indices = cp.array([0, 1], dtype=cp.int32)[::-1]
    csc_all_rev.data = cp.array([1.0, 1.0], dtype=cp.float64)[::-1]
    assert_same(native(csc_all_rev), native(ref2))

    adj4 = sparse.csr_matrix(
        [
            [0.0, 1.0, 5.0, 0.0],
            [1.0, 0.0, 0.0, 2.0],
            [5.0, 0.0, 0.0, 3.0],
            [0.0, 2.0, 3.0, 0.0],
        ],
        dtype=np.float64,
    )
    adata = AnnData(
        np.zeros((4, 2), dtype=np.float32),
        obs=pd.DataFrame({"g": pd.Categorical(["a", "b", "a", "b"])}),
    )
    ref_labels = rsc.tl.leiden(adata, adjacency=cpx_sparse.csr_matrix(adj4), restrict_to=("g", ["a"]), out=True)

    strided_csr = cpx_sparse.csr_matrix(adj4)
    strided_csr.data = cp.array(adj4.data[::-1], dtype=cp.float64)[::-1]
    strided_csr.indices = cp.array(adj4.indices[::-1], dtype=cp.int32)[::-1]
    strided_csr.indptr = cp.array(adj4.indptr[::-1], dtype=cp.int32)[::-1]
    assert not strided_csr.data.flags.c_contiguous
    got_csr = rsc.tl.leiden(adata, adjacency=strided_csr, restrict_to=("g", ["a"]), out=True)
    np.testing.assert_array_equal(got_csr.to_numpy(), ref_labels.to_numpy())

    adj4_csc = adj4.tocsc()
    strided_csc = cpx_sparse.csc_matrix(adj4_csc)
    strided_csc.data = cp.array(adj4_csc.data[::-1], dtype=cp.float64)[::-1]
    strided_csc.indices = cp.array(adj4_csc.indices[::-1], dtype=cp.int32)[::-1]
    strided_csc.indptr = cp.array(adj4_csc.indptr[::-1], dtype=cp.int32)[::-1]
    assert not strided_csc.data.flags.c_contiguous
    got_csc = rsc.tl.leiden(adata, adjacency=strided_csc, restrict_to=("g", ["a"]), out=True)
    np.testing.assert_array_equal(got_csc.to_numpy(), ref_labels.to_numpy())


@needs_native
def test_misaligned_cupy_sparse_inputs():
    """1-byte-offset misaligned CuPy CSR/CSC, dense, and initial_membership views align safely."""

    def misaligned(arr: np.ndarray, *, offset: int = 1, reverse: bool = False) -> cp.ndarray:
        src = np.ascontiguousarray(arr[::-1] if reverse else arr)
        buf = cp.empty(src.nbytes + offset + 16, dtype=cp.uint8)
        buf[offset : offset + src.nbytes] = cp.asarray(src.ravel().view(np.uint8))
        view = buf[offset : offset + src.nbytes].view(src.dtype).reshape(src.shape)
        if reverse:
            view = view[::-1]
        assert view.data.ptr % view.dtype.itemsize != 0
        if src.size > 1:
            assert view.flags.c_contiguous is (not reverse)
        return view

    adj4_csr = sparse.csr_matrix(
        [
            [0.0, 1.0, 5.0, 0.0],
            [1.0, 0.0, 0.0, 2.0],
            [5.0, 0.0, 0.0, 3.0],
            [0.0, 2.0, 3.0, 0.0],
        ],
        dtype=np.float64,
    )
    adj4_csc = adj4_csr.tocsc()
    ref_parts = native(adj4_csr, [0.5, 1.0])
    adata = AnnData(
        np.zeros((4, 2), dtype=np.float32),
        obs=pd.DataFrame({"g": pd.Categorical(["a", "b", "a", "b"])}),
    )
    ref_restricted = rsc.tl.leiden(adata, adjacency=cpx_sparse.csr_matrix(adj4_csr), restrict_to=("g", ["a"]), out=True)

    for reverse in (False, True):
        for sp_cls, host_mat in ((cpx_sparse.csr_matrix, adj4_csr), (cpx_sparse.csc_matrix, adj4_csc)):
            mat = sp_cls((4, 4), dtype=cp.float64)
            mat.data = misaligned(host_mat.data.astype(np.float64), reverse=reverse)
            mat.indices = misaligned(host_mat.indices.astype(np.int32), reverse=reverse)
            mat.indptr = misaligned(host_mat.indptr.astype(np.int32), reverse=reverse)
            assert_same(native(mat, [0.5, 1.0]), ref_parts)
            got_res = rsc.tl.leiden(adata, adjacency=mat, restrict_to=("g", ["a"]), out=True)
            np.testing.assert_array_equal(got_res.to_numpy(), ref_restricted.to_numpy())

        init_host = np.array([0, 1, 0, 1], dtype=np.int32)
        init_mis = misaligned(init_host, reverse=reverse)
        assert_same(
            native(cpx_sparse.csr_matrix(adj4_csr), [1.0], initial_membership=init_mis),
            native(adj4_csr, [1.0], initial_membership=init_host),
        )
        got_init_res = rsc.tl.leiden(
            adata,
            adjacency=cpx_sparse.csr_matrix(adj4_csr),
            restrict_to=("g", ["a"]),
            initial_membership=init_mis,
            out=True,
        )
        ref_init_res = rsc.tl.leiden(
            adata,
            adjacency=cpx_sparse.csr_matrix(adj4_csr),
            restrict_to=("g", ["a"]),
            initial_membership=init_host,
            out=True,
        )
        np.testing.assert_array_equal(got_init_res.to_numpy(), ref_init_res.to_numpy())

    # Empty CSR with misaligned indptr and integer-data CSR with misaligned data.
    empty_csr = cpx_sparse.csr_matrix((2, 2), dtype=cp.float64)
    empty_csr.indptr = misaligned(np.array([0, 0, 0], dtype=np.int32))
    assert native(empty_csr, [1.0])[0].membership.tolist() == [0, 1]

    int_csr = cpx_sparse.csr_matrix((4, 4), dtype=cp.float32)
    int_csr.data = misaligned(adj4_csr.data.astype(np.int32))
    int_csr.indices = misaligned(adj4_csr.indices.astype(np.int32))
    int_csr.indptr = misaligned(adj4_csr.indptr.astype(np.int32))
    assert_same(native(int_csr, [0.5, 1.0]), ref_parts)

    dense_mis = misaligned(adj4_csr.toarray())
    assert_same(native(dense_mis, [0.5, 1.0]), ref_parts)


@needs_native
def test_host_zero_copy_misaligned_scipy_csr():
    """Host zero-copy ingest aligns byte-offset SciPy CSR buffers while preserving aligned zero-copy."""
    dev = cp.cuda.Device().id
    if not cp.cuda.runtime.deviceGetAttribute(cp.cuda.runtime.cudaDevAttrPageableMemoryAccess, dev):
        pytest.skip("GPU does not support pageable host memory access")

    def misaligned_host(arr: np.ndarray, *, offset: int = 1) -> np.ndarray:
        src = np.ascontiguousarray(arr)
        buf = bytearray(src.nbytes + offset)
        view = np.ndarray(src.shape, dtype=src.dtype, buffer=buf, offset=offset)
        view[:] = src
        assert view.flags.c_contiguous and not view.flags.aligned
        return view

    a = sparse.csr_matrix(
        (
            np.array([1.0, 1.0], dtype=np.float64),
            np.array([1, 0], dtype=np.int32),
            np.array([0, 1, 2], dtype=np.int32),
        ),
        shape=(2, 2),
    )
    aligned_graph, aligned_info, *_ = _leiden._ingest(a, use_weights=True, host_input=True)
    assert aligned_info["nnz_counted"] == 2
    assert aligned_graph.indptr is a.indptr
    assert aligned_graph.indices is a.indices
    assert aligned_graph.data is a.data

    weights = np.ndarray(2, dtype=np.float64, buffer=bytearray(17), offset=1)
    weights[:] = 1.0
    a.data = weights
    a.indices = misaligned_host(np.array([1, 0], dtype=np.int32))
    a.indptr = misaligned_host(np.array([0, 1, 2], dtype=np.int32))
    graph, info, *_ = _leiden._ingest(a, use_weights=True, host_input=True)
    assert info["nnz_counted"] == 2
    assert graph.indptr.flags.aligned
    assert graph.indices.flags.aligned
    assert graph.data.flags.aligned


@needs_native
def test_native_bindings_reject_misaligned_pointers():
    """Native bindings reject misaligned CSR, workspace, pinned, initial_membership, and labels_out pointers."""
    ld = _leiden._ld

    def misaligned_gpu(arr: np.ndarray, *, offset: int = 1) -> cp.ndarray:
        src = np.ascontiguousarray(arr)
        buf = cp.empty(src.nbytes + offset + 16, dtype=cp.uint8)
        buf[offset : offset + src.nbytes] = cp.asarray(src.ravel().view(np.uint8))
        view = buf[offset : offset + src.nbytes].view(src.dtype).reshape(src.shape)
        assert view.data.ptr % view.dtype.itemsize != 0
        return view

    indptr = cp.array([0, 1, 2], dtype=cp.int32)
    indices = cp.array([1, 0], dtype=cp.int32)
    data = cp.array([1.0, 1.0], dtype=cp.float64)
    stream = cp.cuda.get_current_stream().ptr

    with pytest.raises(ValueError, match="aligned"):
        ld.ingest_check(
            indptr,
            indices=indices,
            data=misaligned_gpu(np.array([1.0, 1.0], dtype=np.float64)),
            use_weights=True,
            stream=stream,
        )
    with pytest.raises(ValueError, match="aligned"):
        ld.ingest_check(
            indptr, indices=misaligned_gpu(np.array([1, 0], dtype=np.int32)), data=data, use_weights=True, stream=stream
        )
    with pytest.raises(ValueError, match="aligned"):
        ld.ingest_check(
            indptr, indices=misaligned_gpu(np.array([1, 0], dtype=np.int64)), data=data, use_weights=True, stream=stream
        )
    with pytest.raises(ValueError, match="aligned"):
        ld.ingest_check(
            misaligned_gpu(np.array([0, 1, 2], dtype=np.int32)),
            indices=indices,
            data=data,
            use_weights=True,
            stream=stream,
        )
    with pytest.raises(ValueError, match="aligned"):
        ld.ingest_check(
            misaligned_gpu(np.array([0, 1, 2], dtype=np.int64)),
            indices=indices,
            data=data,
            use_weights=True,
            stream=stream,
        )
    with pytest.raises(ValueError, match="aligned"):
        ld.ingest_check(indptr, indices=indices, data=data, use_weights=True, pinned=1, stream=stream)

    with pytest.raises(ValueError, match="aligned"):
        ld.canonicalize(
            indptr, indices=indices, data=misaligned_gpu(np.array([1.0, 1.0], dtype=np.float64)), stream=stream
        )

    with pytest.raises(ValueError, match="aligned"):
        ld.narrow_indices(
            misaligned_gpu(np.array([1, 0], dtype=np.int64)), dst=cp.empty(2, dtype=cp.int32), n=2, stream=stream
        )
    with pytest.raises(ValueError, match="aligned"):
        ld.narrow_indices(
            cp.array([1, 0], dtype=cp.int64), dst=misaligned_gpu(np.zeros(2, dtype=np.int32)), n=2, stream=stream
        )

    info = ld.ingest_check(indptr, indices=indices, data=data, use_weights=True, stream=stream)
    req = ld.leiden(
        indptr,
        indices=indices,
        data=data,
        use_weights=True,
        check=info,
        resolutions=[1.0],
        seeds=[0],
        n_iterations=2,
        stream=stream,
    )["required_bytes"]

    ws_buf = cp.empty(req + 256, dtype=cp.uint8)
    ws_mis = ws_buf[1 : 1 + req]
    assert ws_mis.data.ptr % 256 != 0
    ws_ok = cp.empty(req, dtype=cp.uint8)
    labels_ok = np.empty((1, 2), dtype=np.int32)
    labels_mis = np.ndarray((1, 2), dtype=np.int32, buffer=bytearray(2 * 4 + 1), offset=1)

    with _leiden._ArenaBlocks() as arena:
        with pytest.raises(ValueError, match="aligned"):
            ld.leiden(
                indptr,
                indices=indices,
                data=data,
                use_weights=True,
                check=info,
                workspace=ws_mis,
                labels_out=labels_ok,
                resolutions=[1.0],
                seeds=[0],
                n_iterations=2,
                stream=stream,
                arena_alloc=arena.alloc,
                arena_free=arena.free,
            )
        with pytest.raises(ValueError, match="aligned"):
            ld.leiden(
                indptr,
                indices=indices,
                data=data,
                use_weights=True,
                check=info,
                workspace=ws_ok,
                labels_out=labels_ok,
                resolutions=[1.0],
                seeds=[0],
                n_iterations=2,
                initial_membership=misaligned_gpu(np.array([0, 1], dtype=np.int32)),
                stream=stream,
                arena_alloc=arena.alloc,
                arena_free=arena.free,
            )
        with pytest.raises(ValueError, match="aligned"):
            ld.leiden(
                indptr,
                indices=indices,
                data=data,
                use_weights=True,
                check=info,
                workspace=ws_ok,
                labels_out=labels_mis,
                resolutions=[1.0],
                seeds=[0],
                n_iterations=2,
                stream=stream,
                arena_alloc=arena.alloc,
                arena_free=arena.free,
            )


@needs_native
def test_strided_int_data_mixed_index_width_cupy_csr():
    """Strided and contiguous int32 CuPy CSR with mixed index widths normalize cleanly."""
    ref = sparse.csr_matrix(
        (
            np.ones(4, dtype=np.float32),
            np.array([1, 0, 3, 2], dtype=np.int32),
            np.array([0, 1, 2, 3, 4], dtype=np.int32),
        ),
        shape=(4, 4),
    )
    expected = native(ref, [1.0])

    for ip_dtype, ix_dtype in ((cp.int64, cp.int32), (cp.int32, cp.int64)):
        m = cpx_sparse.csr_matrix((4, 4), dtype=cp.float32)
        m.data = cp.repeat(cp.ones(4, dtype=cp.int32), 2)[::2]
        m.indices = cp.array([1, 0, 3, 2], dtype=ix_dtype)
        m.indptr = cp.array([0, 1, 2, 3, 4], dtype=ip_dtype)
        assert not m.data.flags.c_contiguous
        assert_same(native(m, [1.0]), expected)

        m_contig = cpx_sparse.csr_matrix((4, 4), dtype=cp.float32)
        m_contig.data = cp.ones(4, dtype=cp.int32)
        m_contig.indices = cp.array([1, 0, 3, 2], dtype=ix_dtype)
        m_contig.indptr = cp.array([0, 1, 2, 3, 4], dtype=ip_dtype)
        assert_same(native(m_contig, [1.0]), expected)


@needs_native
def test_cupy_csc_mixed_index_widths_and_invalid_index_dtypes():
    """Mixed int64/int32 CuPy CSC/CSR normalize losslessly; int16 index dtypes are rejected."""
    ref = sparse.csc_matrix(
        (
            np.array([1.0, 1.0], dtype=np.float64),
            np.array([1, 0], dtype=np.int32),
            np.array([0, 1, 2], dtype=np.int32),
        ),
        shape=(2, 2),
    )
    expected = native(ref, [1.0])
    assert expected[0].membership.tolist() == [0, 0]

    for ip_dtype, ix_dtype in ((cp.int64, cp.int32), (cp.int32, cp.int64)):
        mixed_csc = cpx_sparse.csc_matrix((2, 2), dtype=cp.float64)
        mixed_csc.indptr = cp.array([0, 1, 2], dtype=ip_dtype)
        mixed_csc.indices = cp.array([1, 0], dtype=ix_dtype)
        mixed_csc.data = cp.array([1.0, 1.0], dtype=cp.float64)
        got = native(mixed_csc, [1.0])
        assert got[0].membership.tolist() == [0, 0]
        assert_same(got, expected)

        mixed_csr = cpx_sparse.csr_matrix((2, 2), dtype=cp.float64)
        mixed_csr.indptr = cp.array([0, 1, 2], dtype=ip_dtype)
        mixed_csr.indices = cp.array([1, 0], dtype=ix_dtype)
        mixed_csr.data = cp.array([1.0, 1.0], dtype=cp.float64)
        assert_same(native(mixed_csr, [1.0]), expected)

    adata = AnnData(
        np.zeros((2, 2), dtype=np.float32),
        obs=pd.DataFrame({"g": pd.Categorical(["a", "a"])}),
    )
    ref_labels = rsc.tl.leiden(adata, adjacency=cpx_sparse.csr_matrix(ref.tocsr()), restrict_to=("g", ["a"]), out=True)
    for cls in (cpx_sparse.csc_matrix, cpx_sparse.csr_matrix):
        mixed = cls((2, 2), dtype=cp.float64)
        mixed.indptr = cp.array([0, 1, 2], dtype=cp.int64)
        mixed.indices = cp.array([1, 0], dtype=cp.int32)
        mixed.data = cp.array([1.0, 1.0], dtype=cp.float64)
        got_restricted = rsc.tl.leiden(adata, adjacency=mixed, restrict_to=("g", ["a"]), out=True)
        np.testing.assert_array_equal(got_restricted.to_numpy(), ref_labels.to_numpy())

    for device in (False, True):
        xp = cp if device else np
        sp = cpx_sparse if device else sparse
        for cls in (sp.csc_matrix, sp.csr_matrix):
            for ip_dtype, ix_dtype in ((xp.int16, xp.int32), (xp.int32, xp.int16)):
                bad = cls((2, 2), dtype=xp.float32)
                bad.indptr = xp.array([0, 1, 2], dtype=ip_dtype)
                bad.indices = xp.array([1, 0], dtype=ix_dtype)
                bad.data = xp.array([1.0, 1.0], dtype=xp.float32)
                with pytest.raises(ValueError, match="int32 or int64"):
                    native(bad, [1.0])
                with pytest.raises(ValueError, match="int32 or int64"):
                    rsc.tl.leiden(adata, adjacency=bad, restrict_to=("g", ["a"]), out=True)

    bad_host_data = cpx_sparse.csr_matrix((2, 2), dtype=cp.float32)
    bad_host_data.data = np.array([1.0, 1.0], dtype=np.float32)
    bad_host_data.indices = cp.array([1, 0], dtype=cp.int32)
    bad_host_data.indptr = cp.array([0, 1, 2], dtype=cp.int32)
    with pytest.raises(ValueError, match="CuPy arrays"):
        native(bad_host_data, [1.0])


@needs_native
def test_boolean_cupy_sparse_csc_and_restrict_to():
    """Boolean CuPy CSC/CSR widen to float32 before .tocsr() and restrict_to slicing."""
    adj_f32 = sparse.csr_matrix(
        np.array(
            [
                [0, 1, 0, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 1],
                [0, 0, 1, 0],
            ],
            dtype=np.float32,
        )
    )
    adj_bool = adj_f32.astype(np.bool_)
    gpu_csc_bool = cpx_sparse.csc_matrix(adj_bool.tocsc())
    gpu_csr_bool = cpx_sparse.csr_matrix(adj_bool)
    assert gpu_csc_bool.data.dtype == cp.bool_
    assert gpu_csr_bool.data.dtype == cp.bool_
    assert _leiden._as_contiguous_cupy_sparse(gpu_csc_bool, match_index_dtype=True).data.dtype == cp.float32
    assert _leiden._as_contiguous_cupy_sparse(gpu_csr_bool, match_index_dtype=True).data.dtype == cp.float32

    ref_parts = native(cpx_sparse.csr_matrix(adj_f32), [0.5, 1.0])
    assert_same(native(gpu_csc_bool, [0.5, 1.0]), ref_parts)

    adata = AnnData(
        np.zeros((4, 2), dtype=np.float32),
        obs=pd.DataFrame({"g": pd.Categorical(["a", "a", "b", "b"])}),
    )
    ref_restricted = rsc.tl.leiden(adata, adjacency=cpx_sparse.csr_matrix(adj_f32), restrict_to=("g", ["a"]), out=True)
    for mat in (gpu_csc_bool, gpu_csr_bool):
        got = rsc.tl.leiden(adata, adjacency=mat, restrict_to=("g", ["a"]), out=True)
        np.testing.assert_array_equal(got.to_numpy(), ref_restricted.to_numpy())


@needs_native
@pytest.mark.two_gpus
def test_device_input_on_another_gpu(peer):
    a = _graph("rings")
    with cp.cuda.Device(0):
        csc = cpx_sparse.csc_matrix(a)
    with cp.cuda.Device(1):
        assert_same(native(csc), native(a))


@needs_native
@pytest.mark.two_gpus
def test_native_rejects_wrong_cuda_device():
    a = _graph("rings")
    n = a.shape[0]
    with cp.cuda.Device(1):
        a1 = cpx_sparse.csr_matrix(a)
        ws1 = cp.empty(64, dtype=cp.uint8)
        init1 = cp.zeros(n, dtype=cp.int32)
        src1 = cp.arange(4, dtype=cp.int64)
        dst1 = cp.empty(4, dtype=cp.int32)
    with cp.cuda.Device(0):
        a0 = cpx_sparse.csr_matrix(a)
        src0 = cp.arange(4, dtype=cp.int64)
        dst0 = cp.empty(4, dtype=cp.int32)
        info0 = _leiden._ld.ingest_check(a0.indptr, indices=a0.indices, data=a0.data, use_weights=True)
        labels = np.empty((1, n), dtype=np.int32)
        with pytest.raises(ValueError, match="CUDA device 1, expected current device 0"):
            _leiden._ld.ingest_check(a1.indptr, indices=a1.indices, data=a1.data, use_weights=True)
        with pytest.raises(ValueError, match="CUDA device 1, expected current device 0"):
            _leiden._ld.canonicalize(a1.indptr, indices=a1.indices, data=a1.data)
        with pytest.raises(ValueError, match="CUDA device 1, expected current device 0"):
            _leiden._ld.symmetrize_directed(a1.indptr, indices=a1.indices, data=a1.data, use_weights=True)
        with pytest.raises(ValueError, match="CUDA device 1, expected current device 0"):
            _leiden._ld.narrow_indices(src1, dst=dst0, n=n)
        with pytest.raises(ValueError, match="CUDA device 1, expected current device 0"):
            _leiden._ld.narrow_indices(src0, dst=dst1, n=n)
        with pytest.raises(ValueError, match="CUDA device 1, expected current device 0"):
            _leiden._ld.leiden(
                a1.indptr,
                indices=a1.indices,
                data=a1.data,
                use_weights=True,
                check=info0,
                resolutions=[1.0],
                seeds=[0],
                n_iterations=2,
            )
        with pytest.raises(ValueError, match="CUDA device 1, expected current device 0"):
            _leiden._ld.leiden(
                a0.indptr,
                indices=a0.indices,
                data=a0.data,
                use_weights=True,
                check=info0,
                workspace=ws1,
                labels_out=labels,
                resolutions=[1.0],
                seeds=[0],
                n_iterations=2,
            )
        with pytest.raises(ValueError, match="CUDA device 1, expected current device 0"):
            _leiden._ld.leiden(
                a0.indptr,
                indices=a0.indices,
                data=a0.data,
                use_weights=True,
                check=info0,
                initial_membership=init1,
                resolutions=[1.0],
                seeds=[0],
                n_iterations=2,
            )
        with pytest.raises(ValueError, match="CUDA device 1, expected current device 0"):
            _leiden._ld.leiden(
                a0.indptr,
                indices=a0.indices,
                data=a0.data,
                use_weights=True,
                check=info0,
                incoming=a1.data,
                resolutions=[1.0],
                seeds=[0],
                n_iterations=2,
            )


@needs_native
@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize("loop", [False, True])
def test_symmetrize_large_weights(device, loop):
    big = np.finfo(np.float32).max
    edge = 2 if loop else big
    a = sparse.csr_matrix([[big if loop else 0, edge, 0], [edge, 0, edge], [0, edge / 2, 0]], dtype=np.float32)
    wide = a.astype(np.float64)
    with pytest.warns(UserWarning, match="not symmetric"):
        parts = native(cpx_sparse.csr_matrix(a) if device else a)
    assert_same(parts, native(wide + wide.T))


@needs_native
@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize("loop", [False, True])
def test_symmetrize_large_fp64_weights(device, loop):
    big = 0.75 * np.finfo(np.float64).max
    if loop:
        a = sparse.csr_matrix(
            [[big, 2.0, 0.0], [2.0, 0.0, 2.0], [0.0, 1.0, big]],
            dtype=np.float64,
        )
        expected_graph = a.copy()
        expected_graph.setdiag(0)
        expected_graph.eliminate_zeros()
        expected = native((expected_graph + expected_graph.T).tocsr())
    else:
        a = sparse.csr_matrix(
            [[0.0, big, 0.0], [big, 0.0, big], [0.0, 0.5 * big, 0.0]],
            dtype=np.float64,
        )
        scaled = a.copy()
        scaled.data = scaled.data * 0.5
        expected = native((scaled + scaled.T).tocsr())
    with pytest.warns(UserWarning, match="not symmetric"):
        parts = native(cpx_sparse.csr_matrix(a) if device else a)
    for part in parts:
        assert np.isfinite(part.modularity)
    assert_same(parts, expected)
    # Invalid diagonal weights must still be rejected before diagonal stripping.
    for bad in (np.nan, np.inf, -1.0):
        invalid = a.copy()
        invalid = invalid.tolil()
        invalid[0, 0] = bad
        invalid = invalid.tocsr()
        with pytest.raises(ValueError, match="finite and non-negative"):
            native(cpx_sparse.csr_matrix(invalid) if device else invalid)


@needs_native
def test_short_copy_staging(monkeypatch):
    sizes = []
    alloc = cp.cuda.alloc_pinned_memory

    def pinned(size):
        sizes.append(size)
        return alloc(size)

    monkeypatch.setattr(cp.cuda, "alloc_pinned_memory", pinned)
    src = np.arange(5, dtype=np.int64)
    dst = cp.empty(src.size, dtype=cp.int32)
    _leiden._copy_to_device(src, dst, narrow_n=src.size)
    assert sizes == [src.nbytes]
    np.testing.assert_array_equal(dst.get(), src)


def test_rmm_reinitialize_drops_workspace(monkeypatch):
    import rmm.rmm

    # Run the real hooks without replacing the test session's device resources.
    monkeypatch.setattr(rmm.rmm, "_initialize", lambda **kwargs: None)
    cache = _leiden._WORKSPACE_CACHE
    cache[cp.cuda.Device().id] = cp.empty(1)
    rmm.reinitialize()
    assert not cache


def test_overlapping_managed_memory():
    import rmm

    device = cp.cuda.Device()
    original = rmm.mr.get_current_device_resource()
    entered, release = Event(), Event()

    def other():
        with cp.cuda.Device(device.id):
            with _leiden._managed_memory():
                entered.set()
                assert release.wait(5)

    try:
        with ThreadPoolExecutor(1) as executor:
            try:
                with _leiden._managed_memory():
                    managed = rmm.mr.get_current_device_resource()
                    future = executor.submit(other)
                    assert entered.wait(5)
                assert rmm.mr.get_current_device_resource() is managed
            finally:
                release.set()
            future.result(timeout=5)
        assert rmm.mr.get_current_device_resource() is original
    finally:
        rmm.mr.set_current_device_resource(original)


@pytest.mark.parametrize("flavor", FLAVORS)
@pytest.mark.parametrize("resolution", [1, 2])
@pytest.mark.parametrize("n_iterations", [-1, 3])
def test_leiden_basic(adata_neighbors, flavor, resolution, n_iterations):
    rsc.tl.leiden(
        adata_neighbors,
        flavor=flavor,
        resolution=resolution,
        n_iterations=n_iterations,
        key_added="leiden_custom",
    )
    params = adata_neighbors.uns["leiden_custom"]["params"]
    assert params["resolution"] == resolution
    assert params["n_iterations"] == n_iterations
    assert params["random_state"] == 0


@needs_native  # cuGraph is not reproducible for a fixed seed
@pytest.mark.parametrize("rng_arg", ["rng", "random_state"])
def test_leiden_random_state(rng_arg):
    adata = pbmc3k_processed()
    adata_1, adata_1_again, adata_2 = (rsc.tl.leiden(adata, copy=True, **{rng_arg: seed}) for seed in (1, 1, 42))
    pd.testing.assert_series_equal(adata_1.obs["leiden"], adata_1_again.obs["leiden"])
    assert float.hex(adata_1.uns["leiden"]["modularity"]) == float.hex(adata_1_again.uns["leiden"]["modularity"])
    assert not adata_2.obs["leiden"].equals(adata_1_again.obs["leiden"])
    assert ("random_state" in adata_1.uns["leiden"]["params"]) == (rng_arg == "random_state")


@pytest.mark.parametrize("flavor", FLAVORS)
def test_leiden_objective_function(adata_neighbors, flavor):
    rsc.tl.leiden(adata_neighbors, flavor=flavor, objective_function="modularity")
    assert "objective_function" not in adata_neighbors.uns["leiden"]["params"]
    if flavor == "cugraph":
        with pytest.raises(NotImplementedError, match="objective_function='modularity'"):
            rsc.tl.leiden(adata_neighbors, flavor=flavor, objective_function="CPM")
    else:
        rsc.tl.leiden(adata_neighbors, flavor=flavor, objective_function="CPM", resolution=0.05)
        assert adata_neighbors.uns["leiden"]["params"]["objective_function"] == "cpm"
        with pytest.raises(ValueError, match="objective_function"):
            rsc.tl.leiden(adata_neighbors, flavor=flavor, objective_function="invalid")


@pytest.mark.parametrize("flavor", FLAVORS)
def test_clustering_custom_key(adata_neighbors, flavor):
    default_res, custom_resolutions = 0.8, [0.9, 1.1]
    custom_keys = [f"leiden_{res}" for res in custom_resolutions]
    rsc.tl.leiden(adata_neighbors, flavor=flavor, resolution=default_res)
    for key, res in zip(custom_keys, custom_resolutions, strict=True):
        rsc.tl.leiden(adata_neighbors, flavor=flavor, resolution=res, key_added=key)
    # all clustering parameters are added to user provided keys, not overwritten
    assert adata_neighbors.uns["leiden"]["params"]["resolution"] == default_res
    for key, res in zip(custom_keys, custom_resolutions, strict=True):
        assert adata_neighbors.uns[key]["params"]["resolution"] == res


@pytest.mark.parametrize("flavor", FLAVORS)
def test_restrict_to_key(adata_neighbors, flavor):
    adata = adata_neighbors
    rsc.tl.leiden(adata, flavor=flavor)
    restrict_to = ("leiden", ["0", "1"])
    rsc.tl.leiden(adata, flavor=flavor, restrict_to=restrict_to)
    # scanpy: the default key gets the `_R` suffix in obs *and* uns
    assert "leiden_R" in adata.obs
    assert adata.uns["leiden_R"]["params"]["resolution"] == 1.0
    assert adata.uns["leiden"]["params"]["resolution"] == 1.0
    in_0_1 = adata.obs["leiden"].isin(["0", "1"]).to_numpy()
    assert adata.obs["leiden_R"][in_0_1].str.startswith("0-1,").all()
    np.testing.assert_array_equal(
        adata.obs["leiden_R"][~in_0_1].astype(str),
        adata.obs["leiden"][~in_0_1].astype(str),
    )
    categories = adata.obs["leiden_R"].cat.categories.tolist()
    assert categories == natsorted(categories)
    rsc.tl.leiden(adata, flavor=flavor, restrict_to=restrict_to, resolution=[0.5, 1])
    assert {"leiden_R_0.5", "leiden_R_1"} <= set(adata.obs.columns)
    assert adata.uns["leiden_R"]["params"]["resolution"] == [0.5, 1]
    rsc.tl.leiden(adata, flavor=flavor, restrict_to=restrict_to, key_added="sub")
    assert "sub" in adata.obs
    assert "sub" in adata.uns
    assert "sub_R" not in adata.obs


@pytest.mark.parametrize("flavor", FLAVORS)
@pytest.mark.parametrize("resolution", [0.5, 1.0, [0.25, 2.0], [1, 1.0]])
def test_labels_size_ordered(adata_neighbors, flavor, resolution):
    rsc.tl.leiden(adata_neighbors, flavor=flavor, resolution=resolution)
    keys = ["leiden"] if isinstance(resolution, float) else [f"leiden_{r}" for r in resolution]
    if len(keys) > 1:
        modularity = adata_neighbors.uns["leiden"]["modularity"]
        assert [type(q) for q in modularity] == [float] * len(keys)
    for key in keys:
        labels = adata_neighbors.obs[key]
        _assert_size_ordered(labels)
        # same categorical as scanpy's natsorted string labels
        expected = pd.Categorical(labels.astype(str), categories=natsorted(labels.astype(str).unique()))
        assert labels.cat.categories.tolist() == expected.categories.tolist()
        np.testing.assert_array_equal(labels.cat.codes, expected.codes)


@needs_native
@pytest.mark.parametrize("resolution", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("use_weights", [True, False])
def test_modularity_is_exact(adata_neighbors, resolution, use_weights):
    rsc.tl.leiden(adata_neighbors, resolution=resolution, use_weights=use_weights)
    q = adata_neighbors.uns["leiden"]["modularity"]
    assert type(q) is float
    a = adata_neighbors.obsp["connectivities"]
    codes = adata_neighbors.obs["leiden"].cat.codes.to_numpy()
    expected = _fp64_modularity(a, codes, resolution, use_weights=use_weights)
    assert q == pytest.approx(expected, rel=0, abs=1e-9)


@needs_native
def test_modularity_matches_networkx(adata_neighbors):
    nx = pytest.importorskip("networkx")
    adjacency = adata_neighbors.obsp["connectivities"]
    rsc.tl.leiden(adata_neighbors, resolution=[0.5, 1.5])
    m = sparse.triu(adjacency, k=1).tocoo()
    g = nx.Graph()
    g.add_nodes_from(range(adjacency.shape[0]))
    g.add_weighted_edges_from(zip(m.row.tolist(), m.col.tolist(), m.data.tolist(), strict=True))
    for res, q in zip([0.5, 1.5], adata_neighbors.uns["leiden"]["modularity"], strict=True):
        codes = adata_neighbors.obs[f"leiden_{res}"].cat.codes.to_numpy()
        communities = [np.flatnonzero(codes == c).tolist() for c in range(codes.max() + 1)]
        expected = nx.community.modularity(g, communities, weight="weight", resolution=res)
        assert q == pytest.approx(expected, rel=0, abs=1e-9)


@pytest.mark.parametrize("flavor", FLAVORS)
def test_isolated_vertices(adata_neighbors, flavor):
    # rsc #474: isolated cells are kept, each as its own cluster
    adjacency = adata_neighbors.obsp["connectivities"].tolil()
    isolated = [3, 50, 699]
    adjacency[isolated, :] = 0
    adjacency[:, isolated] = 0
    adjacency = adjacency.tocsr()
    adjacency.eliminate_zeros()
    rsc.tl.leiden(adata_neighbors, flavor=flavor, adjacency=adjacency)
    labels = adata_neighbors.obs["leiden"]
    assert len(labels) == adata_neighbors.n_obs
    counts = labels.value_counts()
    assert (counts[labels.iloc[isolated]] == 1).all()
    _assert_size_ordered(labels)


def test_copy(adata_neighbors, monkeypatch):
    _record_flavor_calls(monkeypatch)
    result = rsc.tl.leiden(adata_neighbors, copy=True)
    assert "leiden" not in adata_neighbors.obs
    assert "leiden" in result.obs
    assert rsc.tl.leiden(adata_neighbors) is None


# ---------- argument handling ----------


_FLAVOR_MSG = "flavor must be either 'rsc' or 'cugraph', but 'foo'"
_N_ITER_MSG = "n_iterations must be a positive integer or -1"
_RES_MSG = r"resolution must be finite and in \[0, 2\*\*20\]"
_UNKNOWN_MSG = "unexpected keyword arguments"
BOTH = ("rsc", "cugraph")


@pytest.mark.parametrize(
    ("flavors", "kwargs", "error", "match"),
    [
        (("cugraph",), {"directed": True}, ValueError, r"Cannot use flavor=.*directed"),
        (BOTH, {"partition_type": object}, ValueError, "Do not pass in partition_type"),
        (("foo",), {}, ValueError, _FLAVOR_MSG),
        (("foo",), {"use_dask": True}, ValueError, _FLAVOR_MSG),
        *((BOTH, {"n_iterations": n}, ValueError, _N_ITER_MSG) for n in (0, -2, 1.5, True, "2")),
        *(
            (BOTH, {"resolution": r}, ValueError, _RES_MSG)
            for r in (-0.5, np.nan, np.inf, -np.inf, 2.0**21, [1.0, np.nan], ["1"], True, [0.5, False])
        ),
        (BOTH, {"resolution": [0.5, 1.0, 0.5]}, ValueError, "must not repeat"),
        (("rsc",), {"resolution": []}, ValueError, "non-empty"),
        (("rsc",), {"max_iter": 5}, TypeError, _UNKNOWN_MSG),
        (("rsc",), {"foo": 1}, TypeError, _UNKNOWN_MSG),
        (("cugraph",), {"beta": 0.01}, TypeError, _UNKNOWN_MSG),
        (("cugraph",), {"initial_membership": [0, 1]}, TypeError, _UNKNOWN_MSG),
    ],
)
def test_invalid_arguments(adata_neighbors, monkeypatch, *, flavors, kwargs, error, match):
    calls = _record_flavor_calls(monkeypatch)
    for flavor in flavors:
        with pytest.raises(error, match=match):
            rsc.tl.leiden(adata_neighbors, flavor=flavor, **kwargs)
        assert "leiden" not in adata_neighbors.obs
    assert not calls


@needs_native
def test_n_iterations_above_limit(adata_neighbors, unpatched_warn):
    with pytest.warns(UserWarning, match=r"values above 20 run until stable \(as -1\)") as record:
        rsc.tl.leiden(adata_neighbors, n_iterations=100)
    assert record[0].filename == __file__
    assert adata_neighbors.uns["leiden"]["params"]["n_iterations"] == 100
    rsc.tl.leiden(adata_neighbors, n_iterations=-1, key_added="stable")
    pd.testing.assert_series_equal(adata_neighbors.obs["leiden"], adata_neighbors.obs["stable"], check_names=False)


@needs_native
def test_rsc_parameter_checks(adata_neighbors):
    n = adata_neighbors.n_obs
    for beta in (-0.1, np.nan):
        with pytest.raises(ValueError, match="beta must be finite and >= 0"):
            rsc.tl.leiden(adata_neighbors, beta=beta)
    with pytest.raises(NotImplementedError, match="beta > 0"):
        rsc.tl.leiden(adata_neighbors, beta=0.01)
    for bad in ([0] * (n - 1), np.zeros(n, float)):
        with pytest.raises(ValueError, match="initial_membership"):
            rsc.tl.leiden(adata_neighbors, initial_membership=bad)
    with pytest.raises(ValueError, match="negative"):
        rsc.tl.leiden(adata_neighbors, initial_membership=np.full(n, -1))
    with pytest.raises(ValueError, match="square"):
        rsc.tl.leiden(adata_neighbors, adjacency=adata_neighbors.obsp["connectivities"][:, :10])
    assert "leiden" not in adata_neighbors.obs
    rsc.tl.leiden(adata_neighbors, dtype=np.dtype("float32"))  # cuGraph's, ignored


@pytest.mark.parametrize("native_module", [None, object()], ids=["absent", "stub"])
def test_rsc_unavailable(adata_neighbors, monkeypatch, native_module):
    monkeypatch.setattr(_leiden, "_ld", native_module)
    with pytest.raises(NotImplementedError, match="flavor='rsc' is not available"):
        rsc.tl.leiden(adata_neighbors, flavor="rsc")
    assert "leiden" not in adata_neighbors.obs
    # flavor='cugraph' still runs
    rsc.tl.leiden(adata_neighbors, flavor="cugraph", resolution=0.5)
    assert type(adata_neighbors.uns["leiden"]["modularity"]) is float


@pytest.mark.parametrize(
    ("func", "kwargs"),
    [
        (rsc.tl.draw_graph, {}),
        (rsc.tl.louvain, {}),
        (rsc.tl.louvain, {"use_dask": True}),
        (rsc.tl.leiden, {"flavor": "cugraph"}),
        (rsc.tl.leiden, {"use_dask": True}),
    ],
)
def test_missing_cugraph(adata_neighbors, monkeypatch, func, kwargs):
    monkeypatch.setitem(sys.modules, "cugraph", None)
    with pytest.raises(ModuleNotFoundError, match="cugraph-cu12 or cugraph-cu13"):
        func(adata_neighbors, **kwargs)


@needs_native
def test_native_without_cugraph(adata_neighbors, monkeypatch):
    monkeypatch.setitem(sys.modules, "cugraph", None)
    labels = rsc.tl.leiden(adata_neighbors, out=True)
    assert len(labels) == adata_neighbors.n_obs


def _record_flavor_calls(monkeypatch) -> list[str]:
    """Replace both flavor back ends by stubs that return one cluster per call."""
    calls = []

    def stub(flavor):
        def run(adjacency, resolutions, **kwargs):
            calls.append(flavor)
            n = adjacency.shape[0]
            return [
                SimpleNamespace(membership=np.zeros(n, np.int32), modularity=0.0, n_clusters=1) for _ in resolutions
            ]

        return run

    monkeypatch.setattr(_leiden, "_leiden_rsc", stub("rsc"))
    monkeypatch.setattr(_leiden, "_leiden_cugraph", stub("cugraph"))
    monkeypatch.setattr(_leiden, "_ld", SimpleNamespace(leiden=None))
    return calls


def test_default_flavor(adata_neighbors, monkeypatch):
    import inspect

    default = inspect.signature(rsc.tl.leiden).parameters["flavor"].default
    assert default == _leiden._DEFAULT_FLAVOR == "rsc"
    calls = _record_flavor_calls(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        rsc.tl.leiden(adata_neighbors)
        rsc.tl.leiden(adata_neighbors, flavor="rsc", resolution=[0.5, 1])
        # the deprecations are tied to the default: with cugraph as the
        # default (as before the flip), cugraph and use_dask calls do not warn
        monkeypatch.setattr(_leiden, "_DEFAULT_FLAVOR", "cugraph")
        rsc.tl.leiden(adata_neighbors, flavor="cugraph", theta=0.5)
        rsc.tl.leiden(adata_neighbors, flavor="cugraph", use_dask=True)
    assert calls == ["rsc"] * 2 + ["cugraph"] * 2


def test_deprecations(adata_neighbors, monkeypatch, unpatched_warn):
    calls = _record_flavor_calls(monkeypatch)
    with pytest.warns(FutureWarning, match=r"flavor='cugraph' is deprecated") as rec:
        rsc.tl.leiden(adata_neighbors, flavor="cugraph")
    assert rec[0].filename == __file__
    for flavor in ("rsc", "cugraph"):
        with pytest.warns(FutureWarning) as rec:
            rsc.tl.leiden(adata_neighbors, flavor=flavor, use_dask=True)
        # one warning: the use_dask one already names the cuGraph implementation
        assert [str(w.message)[:23] for w in rec] == ["use_dask is deprecated "]
    with pytest.warns(FutureWarning, match=r"theta is a deprecated cuGraph parameter"):
        rsc.tl.leiden(adata_neighbors, flavor="rsc", theta=1.0)
    assert calls == ["cugraph", "cugraph", "cugraph", "rsc"]


def test_theta_warns_before_unavailable_rsc(adata_neighbors, monkeypatch):
    monkeypatch.setattr(_leiden, "_ld", None)
    with (
        pytest.warns(FutureWarning, match="theta"),
        pytest.raises(NotImplementedError),
    ):
        rsc.tl.leiden(adata_neighbors, flavor="rsc", theta=1.0)


# ---------- seeds ----------


@needs_native
def test_seeds(adata_neighbors):
    """A legacy seed is used for every resolution; a Generator (or rng=int)
    gives one independent draw per resolution."""
    a = adata_neighbors.obsp["connectivities"]
    expected = {s: native(a, [0.5, 2.0], seed=s) for s in (0, 7)}
    rsc.tl.leiden(adata_neighbors, resolution=[0.5, 2.0], key_added="d")
    rsc.tl.leiden(adata_neighbors, resolution=[0.5, 2.0], random_state=7, key_added="s")
    for key, seed in (("d", 0), ("s", 7)):
        for i, res in enumerate((0.5, 2.0)):
            codes = adata_neighbors.obs[f"{key}_{res}"].cat.codes.to_numpy()
            np.testing.assert_array_equal(codes, expected[seed][i].membership)
    rng = np.random.default_rng(7)
    draws = [int(rng.integers(0, 2**32)) for _ in range(2)]
    for arg in (7, np.random.default_rng(7)):
        rsc.tl.leiden(adata_neighbors, resolution=[0.5, 2.0], rng=arg, key_added="g")
        assert "random_state" not in adata_neighbors.uns["g"]["params"]
        for res, draw in zip((0.5, 2.0), draws, strict=True):
            codes = adata_neighbors.obs[f"g_{res}"].cat.codes.to_numpy()
            np.testing.assert_array_equal(codes, native(a, res, seed=draw)[0].membership)


# ---------- input handling ----------


@needs_native
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_index_dtypes_and_placement(monkeypatch, dtype):
    """int32 / int64 indptr x indices, host (scipy: read in place where the GPU
    reads pageable memory, else copied in chunks) and device (cupyx) input are
    bitwise equal (also across a re-quantisation: gamma = 20)."""
    a = _graph("pbmc68k").astype(dtype)
    resolutions = [0.5, 1.0, 20.0]
    expected = native(cpx_sparse.csr_matrix(a), resolutions)
    monkeypatch.setattr(_leiden, "_H2D_CHUNK_BYTES", 1 << 12)  # several chunks
    for zero_copy in (True, False):
        monkeypatch.setattr(_leiden, "_HOST_ZERO_COPY", zero_copy)
        for ip in (np.int32, np.int64):
            for ix in (np.int32, np.int64):
                b = _with_index_dtypes(a, ip, ix)
                assert_same(native(b, resolutions), expected)


@needs_native
def test_quantisation_invariance():
    """fp64 data holding fp32 values quantises exactly like the fp32 data, and
    weights scaled by a power of two quantise to the same integers."""
    a = _graph("pbmc3k")
    expected = native(a)
    assert_same(native(a.astype(np.float64)), expected)
    b = a.copy()
    b.data *= np.float32(2.0**-20)
    for x, y in zip(native(b), expected, strict=True):
        np.testing.assert_array_equal(x.membership, y.membership)


@needs_native
@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("zero_copy", [True, False])
def test_out_of_range_index(monkeypatch, index_dtype, zero_copy):
    """A column index outside [0, n) is rejected on every input path (an int64
    one is not wrapped into range by narrowing)."""
    a = _with_index_dtypes(_graph("pbmc68k"), np.int32, index_dtype)
    a.indices[a.indptr[1] - 1] = a.shape[0] + (2**32 if index_dtype == np.int64 else 5)
    monkeypatch.setattr(_leiden, "_HOST_ZERO_COPY", zero_copy)
    with pytest.raises(ValueError, match="column index out of range"):
        native(a)


@needs_native
@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_invalid_weights(adata_neighbors, bad):
    adjacency = adata_neighbors.obsp["connectivities"].copy()
    adjacency.data[5] = bad
    with pytest.raises(ValueError, match="finite and non-negative"):
        rsc.tl.leiden(adata_neighbors, adjacency=adjacency)
    assert "leiden" not in adata_neighbors.obs
    # without weights only the pattern counts (also for a NumPy bool)
    rsc.tl.leiden(adata_neighbors, adjacency=adjacency, use_weights=np.False_)


@needs_native
def test_longdouble_weights_validated_before_narrowing():
    """Extended-precision weights validate finiteness and sign before narrowing."""
    bad_values = [np.longdouble("-1e-100"), np.longdouble("nan"), np.longdouble("inf")]
    if np.finfo(np.longdouble).minexp < -1022:
        bad_values.append(np.longdouble("-1e-400"))

    adata = AnnData(np.zeros((2, 1), dtype=np.float32))
    for bad in bad_values:
        adata.obsp["connectivities"] = sparse.csr_matrix(
            (np.array([bad, bad], dtype=np.longdouble), np.array([1, 0], dtype=np.int32), np.array([0, 1, 2])),
            shape=(2, 2),
        )
        with pytest.raises(ValueError, match="finite and non-negative"):
            rsc.tl.leiden(adata, use="obsp.connectivities", out=True)

    # Unweighted mode preserves nonzero extended-precision entries without failing.
    adata.obsp["connectivities"] = sparse.csr_matrix(
        (
            np.array([np.longdouble("-1e-100"), np.longdouble("-1e-100")], dtype=np.longdouble),
            np.array([1, 0], dtype=np.int32),
            np.array([0, 1, 2]),
        ),
        shape=(2, 2),
    )
    unweighted = rsc.tl.leiden(adata, use="obsp.connectivities", use_weights=False, out=True)
    assert unweighted.tolist() == ["0", "0"]

    # Positive sub-fp32 values in longdouble stay nonzero when narrowed to fp64.
    pos_tiny_ld = sparse.csr_matrix(
        (
            np.array([np.longdouble("1e-100"), np.longdouble("1e-100")], dtype=np.longdouble),
            np.array([1, 0], dtype=np.int32),
            np.array([0, 1, 2]),
        ),
        shape=(2, 2),
    )
    adata.obsp["ld"] = pos_tiny_ld
    adata.obsp["f64"] = pos_tiny_ld.astype(np.float64)
    pd.testing.assert_extension_array_equal(
        rsc.tl.leiden(adata, use="obsp.ld", out=True),
        rsc.tl.leiden(adata, use="obsp.f64", out=True),
    )

    if np.longdouble("1e-400") > 0:
        tiny_underflow = np.longdouble("1e-400")
        adata.obsp["connectivities"] = sparse.csr_matrix(
            (
                np.array([tiny_underflow, tiny_underflow], dtype=np.longdouble),
                np.array([1, 0], dtype=np.int32),
                np.array([0, 1, 2]),
            ),
            shape=(2, 2),
        )
        with pytest.raises(ValueError, match="underflowed.*float64"):
            rsc.tl.leiden(adata, use="obsp.connectivities", out=True)
        unweighted_tiny = rsc.tl.leiden(adata, use="obsp.connectivities", use_weights=False, out=True)
        assert unweighted_tiny.tolist() == ["0", "0"]

    if np.isfinite(np.longdouble("1e400")):
        huge_overflow = np.longdouble("1e400")
        adata.obsp["connectivities"] = sparse.csr_matrix(
            (
                np.array([huge_overflow, huge_overflow], dtype=np.longdouble),
                np.array([1, 0], dtype=np.int32),
                np.array([0, 1, 2]),
            ),
            shape=(2, 2),
        )
        with pytest.raises(ValueError, match="overflowed.*float64"):
            rsc.tl.leiden(adata, use="obsp.connectivities", out=True)
        unweighted_huge = rsc.tl.leiden(adata, use="obsp.connectivities", use_weights=False, out=True)
        assert unweighted_huge.tolist() == ["0", "0"]

    # Explicit zeros (0.0 and -0.0) alongside positive representable weights succeed cleanly.
    pos_with_zeros_ld = sparse.csr_matrix(
        (
            np.array(
                [np.longdouble("0.0"), np.longdouble("1e-100"), np.longdouble("1e-100"), np.longdouble("-0.0")],
                dtype=np.longdouble,
            ),
            np.array([0, 1, 0, 1], dtype=np.int32),
            np.array([0, 2, 4]),
        ),
        shape=(2, 2),
    )
    adata.obsp["ld_zeros"] = pos_with_zeros_ld
    adata.obsp["f64_zeros"] = pos_with_zeros_ld.astype(np.float64)
    pd.testing.assert_extension_array_equal(
        rsc.tl.leiden(adata, use="obsp.ld_zeros", out=True),
        rsc.tl.leiden(adata, use="obsp.f64_zeros", out=True),
    )


@needs_native
@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
@pytest.mark.parametrize("fmt", ["host_csr", "host_csc", "device_csr", "device_csc", "device_dense"])
def test_wide_integer_weights_preserve_precision(dtype, fmt):
    """32- and 64-bit integer weights widen to float64 so >24-bit values are exact."""
    w = 2**24
    rows = np.array([0, 1, 2, 3], dtype=np.int32)
    cols = np.array([1, 0, 3, 2], dtype=np.int32)
    vals = np.array([w + 1, w, w, w], dtype=dtype)
    ref_csr = sparse.csr_matrix((vals.astype(np.float64), (rows, cols)), shape=(4, 4))
    with pytest.warns(UserWarning, match="not symmetric"):
        expected = native(ref_csr, 4.0, seed=0)

    host_csr = sparse.csr_matrix((vals, (rows, cols)), shape=(4, 4))
    if fmt == "host_csr":
        mat = host_csr
    elif fmt == "host_csc":
        mat = host_csr.tocsc()
    elif fmt == "device_csr":
        mat = cpx_sparse.csr_matrix(ref_csr)
        mat.data = cp.asarray(host_csr.data)
    elif fmt == "device_csc":
        host_csc = host_csr.tocsc()
        mat = cpx_sparse.csc_matrix(ref_csr.tocsc())
        mat.data = cp.asarray(host_csc.data)
    else:
        mat = cp.asarray(host_csr.toarray())

    assert _leiden._as_csr(mat, use_weights=True).dtype == np.float64
    assert _leiden._as_csr(mat, use_weights=False).dtype == np.float32
    with pytest.warns(UserWarning, match="not symmetric"):
        got = native(mat, 4.0, seed=0)
    assert_same(got, expected)

    expected_directed = native(ref_csr, 4.0, seed=0, directed=True)
    assert expected_directed[0].n_clusters == 3
    assert expected_directed[0].membership[2] == expected_directed[0].membership[3]
    got_directed = native(mat, 4.0, seed=0, directed=True)
    assert_same(got_directed, expected_directed)


@needs_native
@pytest.mark.parametrize("device", [False, True])
def test_non_canonical_input(device):
    """Unsorted rows and duplicate entries (as stored) give the result of the
    canonical float64 matrix (duplicates summed)."""
    a = _graph("pbmc68k")
    rng = np.random.default_rng(0)
    rows = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr))
    # a fifth of the pairs stored twice, as two unequal fp32 parts (the same for
    # both directions): their fp32 sum can round, their fp64 sum is exact
    split = (rows + a.indices) % 5 == 0
    first = (a.data * ((rows * a.indices) % 97 + 1) / 98).astype(np.float32)
    data = np.where(split, first, a.data)
    rows = np.concatenate([rows, rows[split]])
    cols = np.concatenate([a.indices, a.indices[split]])
    data = np.concatenate([data, (a.data - first)[split]]).astype(np.float32)
    order = np.lexsort((rng.random(rows.size), rows))  # rows kept, entries shuffled
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=a.shape[0]))])
    messy = sparse.csr_matrix((data[order], cols[order], indptr), shape=a.shape)
    assert not messy.has_canonical_format
    clean = messy.astype(np.float64)
    clean.sum_duplicates()
    expected = native(clean)
    if device:
        messy = cpx_sparse.csr_matrix(messy)
    assert_same(native(messy), expected)


@needs_native
@pytest.mark.parametrize(("duplicates", "tiny"), [(False, 2**-25), (True, 2**-25), (True, 0.5)])
def test_canonicalize_weight_storage(monkeypatch, duplicates, tiny):
    # Non-adjacent repeats must be added before rounding. A short sort chunk
    # puts the second nonempty row in a separate chunk.
    wide = duplicates and tiny == 2**-25
    with cp.cuda.using_allocator(cp.cuda.malloc_managed):
        ptr = cp.array([0, 3, 3, 5, 5], dtype=cp.int64)
        idx = cp.array([3, 0, 3 if duplicates else 2, 3, 0], dtype=cp.int32)
        values = cp.array([1, 2, tiny, 4, 5], dtype=cp.float32)
    fp64_sizes = []
    empty = cp.empty

    def record_empty(size, dtype, *args, **kwargs):
        if np.dtype(dtype) == np.float64:
            fp64_sizes.append(size)
        return empty(size, dtype, *args, **kwargs)

    monkeypatch.setattr(cp, "empty", record_empty)
    with cp.cuda.using_allocator(cp.get_default_memory_pool().malloc):
        offsets, columns, weights = _leiden._ld.canonicalize(
            ptr, indices=idx, data=values, chunk_entries=2, stream=cp.cuda.get_current_stream().ptr
        )
    assert weights.dtype == (np.float64 if wide else np.float32)
    assert fp64_sizes == ([4] if wide else [])
    np.testing.assert_array_equal(offsets.get(), [0, 2, 2, 4, 4] if duplicates else [0, 3, 3, 5, 5])
    np.testing.assert_array_equal(columns.get(), [0, 3, 0, 3] if duplicates else [0, 2, 3, 0, 3])
    np.testing.assert_array_equal(weights.get(), [2, 1 + tiny, 5, 4] if duplicates else [2, tiny, 1, 5, 4])


@needs_native
def test_dense_input():
    """Dense NumPy and CuPy input, also integer, equal the sparse graph."""
    a = _graph("sbm")  # unit weights
    expected = native(a)
    for dense in (a.toarray(), cp.asarray(a.toarray()), cp.asarray(a.toarray()).astype(cp.int32)):
        assert_same(native(dense), expected)


@needs_native
@pytest.mark.parametrize("fmt", [sparse.csc_matrix, sparse.csr_array, cpx_sparse.csc_matrix])
def test_sparse_input_formats(fmt):
    """CSC and SciPy sparse array inputs match CSR."""
    a = _graph("sbm")
    assert_same(native(fmt(a)), native(a))


@needs_native
@pytest.mark.parametrize("device", [False, True])
def test_unsupported_sparse_formats_rejected(device):
    """Non-CSR/CSC sparse formats (e.g. COO with canceling -1/+2 duplicates) are rejected."""
    sp = cpx_sparse if device else sparse
    xp = cp if device else np
    coo = sp.coo_matrix(
        (
            xp.array([-1.0, 2.0, 1.0], dtype=xp.float32),
            (xp.array([0, 0, 1], dtype=xp.int32), xp.array([1, 1, 0], dtype=xp.int32)),
        ),
        shape=(2, 2),
    )
    with pytest.raises(ValueError, match="CSR and CSC"):
        native(coo)
    if not device:
        with pytest.raises(ValueError, match="CSR and CSC"):
            native(sparse.lil_matrix(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)))


@needs_native
def test_restrict_to_unsupported_sparse_formats_rejected():
    """Unsupported sparse formats (COO/LIL) raise ValueError before restrict_to slicing."""
    adata = AnnData(
        np.zeros((4, 2), dtype=np.float32),
        obs=pd.DataFrame({"g": pd.Categorical(["a", "a", "b", "b"])}),
    )
    dense = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    for mat in (
        sparse.coo_matrix(dense),
        cpx_sparse.coo_matrix(cp.asarray(dense)),
        sparse.lil_matrix(dense),
    ):
        with pytest.raises(ValueError, match="CSR and CSC"):
            rsc.tl.leiden(adata, adjacency=mat, restrict_to=("g", ["a"]))


@needs_native
def test_dask_array_rejected():
    da = pytest.importorskip("dask.array")
    a = da.from_array(np.eye(4, dtype=np.float32), chunks=(2, 2))
    with pytest.raises(TypeError, match="Dask"):
        native(a)
    adata = AnnData(
        np.zeros((4, 2), dtype=np.float32),
        obs=pd.DataFrame({"g": pd.Categorical(["a", "a", "b", "b"])}),
    )
    with pytest.raises(TypeError, match="Dask"):
        rsc.tl.leiden(adata, adjacency=a, restrict_to=("g", ["a"]))


@needs_native
def test_asymmetric_input_warns(adata_neighbors, unpatched_warn):
    a = _graph("pbmc68k")
    directed = sparse.triu(a, k=1, format="csr")
    adata_neighbors.obsp["connectivities"] = directed
    with pytest.warns(UserWarning, match=r"not symmetric; clustering A \+ A.T") as rec:
        rsc.tl.leiden(adata_neighbors)
    assert rec[0].filename == __file__
    with pytest.warns(UserWarning, match="not symmetric"):
        parts = native(directed)
    assert_same(parts, native((directed + directed.T).tocsr()))


@needs_native
@pytest.mark.parametrize("idx_dtype", [cp.int32, cp.int64])
def test_asymmetric_hash_collision_rejected(idx_dtype):
    """Exact symmetry verification rejects directed graphs whose order-free hashes collide.

    One upper-triangle entry (0, 1) and one lower-triangle entry (3, 2) satisfy
    2 * n_upper == n_counted and h_fwd == h_rev, so only ingest_verify_sym_kernel
    can detect the asymmetry (tested for both int32 fast32 and int64 paths).
    """
    indptr = cp.array([0, 1, 1, 1, 2], dtype=idx_dtype)
    indices = cp.array([1, 2], dtype=idx_dtype)
    data = cp.array([111.0, 0.03318995589630412], dtype=cp.float64)
    info = _leiden._ld.ingest_check(
        indptr, indices=indices, data=data, use_weights=True, stream=cp.cuda.get_current_stream().ptr
    )
    assert info["h_fwd"] == info["h_rev"]
    assert info["nnz_counted"] == 2
    assert not info["symmetric"]
    a = sparse.csr_matrix((data.get(), indices.get(), indptr.get()), shape=(4, 4))
    with pytest.warns(UserWarning, match="not symmetric"):
        parts = native(a)
    assert_same(parts, native((a + a.T).tocsr()))


@needs_native
@pytest.mark.parametrize("device", [False, True])
def test_duplicate_large_fp64_edges(device):
    """Counted FP64 duplicate edges whose raw sum would overflow are scaled before coalescing."""
    big = float(np.ldexp(1.0, 1023))  # 2**1023: finite, but big + big overflows to inf
    a = sparse.csr_matrix(
        (
            np.array([big, big, big, big, big, big], dtype=np.float64),
            np.array([1, 1, 0, 0, 2, 1], dtype=np.int32),
            np.array([0, 2, 5, 6], dtype=np.int32),
        ),
        shape=(3, 3),
    )
    assert not a.has_canonical_format
    clean = sparse.csr_matrix(
        (
            np.array([2.0, 2.0, 1.0, 1.0], dtype=np.float64),
            np.array([1, 0, 2, 1], dtype=np.int32),
            np.array([0, 1, 3, 4], dtype=np.int32),
        ),
        shape=(3, 3),
    )
    parts = native(cpx_sparse.csr_matrix(a) if device else a)
    for part in parts:
        assert np.isfinite(part.modularity)
    assert_same(parts, native(clean))


@needs_native
@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize("symmetric", [False, True])
def test_duplicate_fp64_boundary_headroom(device, symmetric):
    """17 copies of nextafter(DBL_MAX / 17, 0) scale cleanly without FP64 sum overflow."""
    w = float(np.nextafter(np.finfo(np.float64).max / 17, 0.0))
    if symmetric:
        a = sparse.csr_matrix(
            (
                np.full(34, w, dtype=np.float64),
                np.array([1] * 17 + [0] * 17, dtype=np.int32),
                np.array([0, 17, 34], dtype=np.int32),
            ),
            shape=(2, 2),
        )
        parts = native(cpx_sparse.csr_matrix(a) if device else a, [1.0])
    else:
        a = sparse.csr_matrix(
            (
                np.full(17, w, dtype=np.float64),
                np.array([1] * 17, dtype=np.int32),
                np.array([0, 17, 17], dtype=np.int32),
            ),
            shape=(2, 2),
        )
        with pytest.warns(UserWarning, match="not symmetric"):
            parts = native(cpx_sparse.csr_matrix(a) if device else a, [1.0])
    assert parts[0].membership.tolist() == [0, 0]
    assert np.isfinite(parts[0].modularity)


@needs_native
@pytest.mark.parametrize("device", [False, True])
def test_prescaled_subnormal_asymmetry_warns(device):
    """Pre-scaling huge duplicates does not suppress asymmetry on distinct positive subnormals."""
    big = float(np.ldexp(1.0, 1023))
    sub1 = float(np.nextafter(0.0, 1.0))
    sub2 = float(2.0 * sub1)
    asym = sparse.csr_matrix(
        (
            np.array([big, big, sub1, big, big, sub2], dtype=np.float64),
            np.array([1, 1, 2, 0, 0, 0], dtype=np.int32),
            np.array([0, 3, 5, 6], dtype=np.int32),
        ),
        shape=(3, 3),
    )
    with pytest.warns(UserWarning, match="not symmetric"):
        parts = native(cpx_sparse.csr_matrix(asym) if device else asym, [1.0])
    assert np.isfinite(parts[0].modularity)

    sym = sparse.csr_matrix(
        (
            np.array([big, big, sub1, big, big, sub1], dtype=np.float64),
            np.array([1, 1, 2, 0, 0, 0], dtype=np.int32),
            np.array([0, 3, 5, 6], dtype=np.int32),
        ),
        shape=(3, 3),
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        native(cpx_sparse.csr_matrix(sym) if device else sym, [1.0])
    assert not [w for w in record if "not symmetric" in str(w.message)]


@needs_native
@pytest.mark.parametrize("device", [False, True])
def test_prescaled_duplicate_subnormals_summed_before_clamp(device):
    """Tiny duplicate entries are summed unscaled before prescaling/clamping."""
    big = float(np.ldexp(1.0, 1023))
    med = float(2.5 * np.ldexp(1.0, 970))
    s = float(np.nextafter(0.0, 1.0))

    # Symmetric 5-vertex graph with 2->3 split into s + s and 3->2 = 2*s.
    split_sym = sparse.csr_matrix(
        (
            np.array([big, med, big, s, s, 2.0 * s, med], dtype=np.float64),
            np.array([1, 4, 0, 3, 3, 2, 0], dtype=np.int32),
            np.array([0, 2, 3, 5, 6, 7], dtype=np.int32),
        ),
        shape=(5, 5),
    )
    unsplit_sym = sparse.csr_matrix(
        (
            np.array([big, med, big, 2.0 * s, 2.0 * s, med], dtype=np.float64),
            np.array([1, 4, 0, 3, 2, 0], dtype=np.int32),
            np.array([0, 2, 3, 4, 5, 6], dtype=np.int32),
        ),
        shape=(5, 5),
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        parts_split = native(cpx_sparse.csr_matrix(split_sym) if device else split_sym, [1.0])
    assert not [w for w in record if "not symmetric" in str(w.message)]
    parts_unsplit = native(cpx_sparse.csr_matrix(unsplit_sym) if device else unsplit_sym, [1.0])
    assert_same(parts_split, parts_unsplit)

    # Asymmetric variant: 2->3 = s + s (= 2*s) vs 3->2 = 3*s must still warn.
    split_asym = sparse.csr_matrix(
        (
            np.array([big, med, big, s, s, 3.0 * s, med], dtype=np.float64),
            np.array([1, 4, 0, 3, 3, 2, 0], dtype=np.int32),
            np.array([0, 2, 3, 5, 6, 7], dtype=np.int32),
        ),
        shape=(5, 5),
    )
    with pytest.warns(UserWarning, match="not symmetric"):
        parts_asym = native(cpx_sparse.csr_matrix(split_asym) if device else split_asym, [1.0])
    assert np.isfinite(parts_asym[0].modularity)


@needs_native
@pytest.mark.parametrize("device", [False, True])
def test_prescaled_stored_order_duplicate_sum_across_cutoff(device):
    """Prescaled duplicates sum in exact stored order without splitting at an arbitrary cutoff."""
    big = float(np.ldexp(1.0, 1023))
    med = float(2.5 * np.ldexp(1.0, 970))
    w_small = float(np.ldexp(1.0, -801))
    w_mid = float(np.ldexp(1.0, -800))
    w_hi = float(np.ldexp(1.0, -747))
    expected_sum = float(np.nextafter(w_hi, np.inf))
    tiny = float(np.nextafter(0.0, 1.0))

    # Case 1: exact Round 7 reproducer (5-vertex symmetric graph with 2->3 as 4 duplicates
    # crossing 2^-800, 3->2 as single nextafter(2^-747, +inf)).
    # Case 2: same graph plus symmetric subnormal 1-4 = DBL_TRUE_MIN (exercises small_out tracking).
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
            parts_dup = native(cpx_sparse.csr_matrix(dup_mat) if device else dup_mat, [1.0])
        assert not [w for w in record if "not symmetric" in str(w.message)]
        parts_ref = native(cpx_sparse.csr_matrix(ref_mat) if device else ref_mat, [1.0])
        assert_same(parts_dup, parts_ref)

    # Case 3: overflowing duplicate group [2**1023, 2**1023] alongside a subnormal edge
    # exercises the !isfinite(sum) scaled fallback branch with small_out tracking.
    overflow_mat = sparse.csr_matrix(
        (
            np.array([big, big, big, big, tiny, tiny], dtype=np.float64),
            np.array([1, 1, 0, 0, 3, 2], dtype=np.int32),
            np.array([0, 2, 4, 5, 6], dtype=np.int32),
        ),
        shape=(4, 4),
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        parts_ov = native(cpx_sparse.csr_matrix(overflow_mat) if device else overflow_mat, [1.0])
    assert not [w for w in record if "not symmetric" in str(w.message)]
    assert np.isfinite(parts_ov[0].modularity)


@needs_native
@pytest.mark.parametrize("host", [True, False])
def test_drop_ignored_entries_sparse_rows(host):
    """Run-length row counting handles huge row gaps without O(n) bincount scratch."""
    xp = np if host else cp
    n = 1_000_000
    indptr = xp.zeros(n + 1, dtype=xp.int64)
    indptr[1:] = 2
    indptr[n] = 4
    indices = xp.array([0, n - 1, n - 1, 0], dtype=xp.int32)
    data = xp.array([5.0, 2.0, 0.0, 2.0], dtype=xp.float32)
    graph = SimpleNamespace(indptr=indptr, indices=indices, data=data, nnz=4, host=host)
    out = _leiden._drop_ignored_entries(graph, counted=2)
    out_ip = out.indptr if host else out.indptr.get()
    out_ix = out.indices if host else out.indices.get()
    out_d = out.data if host else out.data.get()
    assert int(out_ip[0]) == 0
    assert int(out_ip[1]) == 1
    assert int(out_ip[n - 1]) == 1
    assert int(out_ip[n]) == 2
    np.testing.assert_array_equal(out_ix, [n - 1, 0])
    np.testing.assert_array_equal(out_d, [2.0, 2.0])


@needs_native
@pytest.mark.parametrize("device", [False, True])
def test_duplicate_large_fp64_self_loops(device):
    """Duplicate 1e308 self-loops are validated then stripped before canonical duplicate summation."""
    a = sparse.csr_matrix(
        (
            np.array([1e308, 1e308, 1.0, 1.0], dtype=np.float64),
            np.array([0, 0, 1, 0], dtype=np.int32),
            np.array([0, 3, 4], dtype=np.int32),
        ),
        shape=(2, 2),
    )
    assert not a.has_canonical_format
    clean = sparse.csr_matrix(
        (np.array([1.0, 1.0], dtype=np.float64), np.array([1, 0], dtype=np.int32), np.array([0, 1, 2], dtype=np.int32)),
        shape=(2, 2),
    )
    parts = native(cpx_sparse.csr_matrix(a) if device else a)
    for part in parts:
        assert np.isfinite(part.modularity)
    assert_same(parts, native(clean))


@needs_native
def test_gpu_widening_preserves_positive_edges():
    """The large second weight requires double precision for A + A.T."""
    data = np.array([1e-40, 3e38], dtype=np.float32)
    a = sparse.csr_matrix((data, ([0, 2], [1, 3])), shape=(4, 4))
    with pytest.warns(UserWarning, match="not symmetric"):
        part = native(cpx_sparse.csr_matrix(a), 0.0)[0]
    np.testing.assert_array_equal(part.membership, [0, 0, 1, 1])


@needs_native
@pytest.mark.parametrize("use_weights", [True, False])
def test_gpu_fp32_subnormal_edges_preserved(use_weights):
    """Positive FP32 subnormal edges are not flushed to zero on GPU."""
    sub = np.float32(1e-42)
    assert sub > np.float32(0.0)
    # Asymmetric graph with a self-loop exercises both _drop_ignored_entries
    # and use_weights=False binarization on GPU; symmetric exercises native ingest.
    sym = sparse.csr_matrix(
        (
            np.array([sub, sub, 1.0, 1.0], dtype=np.float32),
            np.array([1, 0, 2, 1], dtype=np.int32),
            np.array([0, 1, 3, 4], dtype=np.int32),
        ),
        shape=(3, 3),
    )
    assert_same(native(cpx_sparse.csr_matrix(sym), use_weights=use_weights), native(sym, use_weights=use_weights))
    asym = sparse.csr_matrix(
        (
            np.array([1.0, sub, 1.0], dtype=np.float32),
            np.array([0, 1, 2], dtype=np.int32),
            np.array([0, 2, 3, 3], dtype=np.int32),
        ),
        shape=(3, 3),
    )
    with pytest.warns(UserWarning, match="not symmetric"):
        gpu_parts = native(cpx_sparse.csr_matrix(asym), use_weights=use_weights)
    with pytest.warns(UserWarning, match="not symmetric"):
        cpu_parts = native(asym, use_weights=use_weights)
    assert_same(gpu_parts, cpu_parts)


@needs_native
@pytest.mark.parametrize("dtype", [cp.int32, cp.int64])
def test_ingest_check_empty_bad_indptr(dtype):
    """Direct ingest_check rejects n=0 empty CSR with indptr=[1]."""
    empty_idx = cp.empty(0, dtype=dtype)
    empty_data = cp.empty(0, dtype=cp.float32)
    with pytest.raises(ValueError, match="indptr"):
        _leiden._ld.ingest_check(
            cp.array([1], dtype=dtype),
            indices=empty_idx,
            data=empty_data,
            use_weights=True,
            stream=cp.cuda.get_current_stream().ptr,
        )
    ok = _leiden._ld.ingest_check(
        cp.array([0], dtype=dtype),
        indices=empty_idx,
        data=empty_data,
        use_weights=True,
        stream=cp.cuda.get_current_stream().ptr,
    )
    assert ok["nnz_counted"] == 0
    assert ok["canonical"]
    assert ok["symmetric"]


@needs_native
@pytest.mark.parametrize("bad_val", [-1.0, np.nan, -np.inf])
@pytest.mark.parametrize("dtype", [cp.float32, cp.float64])
def test_native_leiden_rejects_bad_weights_when_zero_counted(bad_val, dtype):
    """Direct _ld.leiden rejects negative/nonfinite flags before the nnz_counted == 0 shortcut."""
    indptr = cp.array([0, 1, 2], dtype=cp.int32)
    indices = cp.array([1, 0], dtype=cp.int32)
    data = cp.array([bad_val, bad_val], dtype=dtype)
    stream = cp.cuda.get_current_stream().ptr
    info = _leiden._ld.ingest_check(
        indptr,
        indices=indices,
        data=data,
        use_weights=True,
        stream=stream,
    )
    assert info["nnz_counted"] == 0
    assert info["neg"] or info["nonfinite"]

    with pytest.raises(ValueError, match="finite and non-negative"):
        _leiden._ld.leiden(
            indptr,
            indices=indices,
            data=data,
            use_weights=True,
            check=info,
            resolutions=[1.0],
            seeds=[0],
            n_iterations=2,
            stream=stream,
        )

    ws = cp.empty(1 << 20, dtype=cp.uint8)
    labels = np.empty((1, 2), dtype=np.int32)
    with _leiden._lease_pinned(cp.cuda.Device().id) as pinned, _leiden._ArenaBlocks() as arena:
        with pytest.raises(ValueError, match="finite and non-negative"):
            _leiden._ld.leiden(
                indptr,
                indices=indices,
                data=data,
                use_weights=True,
                check=info,
                workspace=ws,
                pinned=pinned.ptr,
                labels_out=labels,
                resolutions=[1.0],
                seeds=[0],
                n_iterations=2,
                stream=stream,
                arena_alloc=arena.alloc,
                arena_free=arena.free,
            )


@needs_native
@pytest.mark.parametrize("reverse", [False, True])
def test_directed_orientation(reverse):
    # Reversing two of these arcs leaves an identical undirected cycle.
    rows, cols = ([0, 0, 3, 2], [1, 2, 1, 3]) if reverse else ([0, 0, 1, 3], [1, 2, 3, 2])
    a = sparse.csr_matrix((np.ones(4), (rows, cols)), shape=(4, 4))
    a.setdiag(2)
    adata = AnnData(shape=(4, 0))
    adata.obsp["connectivities"] = cpx_sparse.csr_matrix(a)
    adata.uns["neighbors"] = {"connectivities_key": "connectivities", "params": {}}
    rsc.tl.leiden(adata, directed=True, rng=0)
    expected = [0, 1, 0, 1] if reverse else [0, 0, 1, 1]
    np.testing.assert_array_equal(adata.obs["leiden"].cat.codes, expected)
    assert adata.uns["leiden"]["modularity"] == pytest.approx(1 / 8)
    assert adata.uns["leiden"]["params"]["directed"] is True


@needs_native
@pytest.mark.parametrize("reverse_weight", [0.0, 1.0])
def test_directed_cpm_resolution_sweep(reverse_weight):
    # Joining the pair earns the sum of both arcs and costs twice the resolution.
    adata = AnnData(shape=(2, 0))
    adata.obsp["arcs"] = sparse.csr_matrix([[0.0, 1.0], [reverse_weight, 0.0]])
    rsc.tl.leiden(adata, use="obsp.arcs", directed=True, objective_function="cpm", resolution=[0.25, 0.75])
    np.testing.assert_array_equal(adata.obs["leiden_0.25"].cat.codes, [0, 0])
    np.testing.assert_array_equal(adata.obs["leiden_0.75"].cat.codes, [0, 0] if reverse_weight else [0, 1])
    result = adata.uns["leiden"]
    assert result["modularity"] == pytest.approx([0.5 + reverse_weight, max(0.0, reverse_weight - 0.5)])
    assert result["params"]["directed"] is True
    assert result["params"]["objective_function"] == "cpm"


@needs_native
@pytest.mark.parametrize("use_weights", [True, False])
def test_directed_modularity(use_weights):
    a = _graph("pbmc68k")
    back = sparse.tril(a, k=-1, format="csr")
    back.data[::3] = 0
    back.eliminate_zeros()
    arcs = sparse.triu(a, k=1, format="csr") + back.multiply(0.125)
    arcs.setdiag(4)
    resolutions = [0.5, 1.5]
    parts = native(arcs, resolutions, directed=True, use_weights=use_weights)
    assert_same(parts, native(cpx_sparse.csr_matrix(arcs), resolutions, directed=True, use_weights=use_weights))
    for res, part in zip(resolutions, parts, strict=True):
        expected = _fp64_modularity(arcs, part.membership, res, directed=True, use_weights=use_weights)
        assert part.modularity == pytest.approx(expected, rel=0, abs=1e-9)
        assert _disconnected(arcs, part.membership) == 0


@needs_native
@pytest.mark.parametrize("use_weights", [True, False])
def test_directed_subnormal_weights(use_weights):
    a = sparse.csr_matrix(np.array([[0, 1, 0, 0], [0, 0, 0, 3], [2, 0, 0, 0], [0, 0, 4, 0]], dtype=np.float32))
    tiny = a * np.finfo(np.float32).smallest_subnormal
    tiny.setdiag(-0.0)
    expected = native(a, directed=True, use_weights=use_weights)
    assert_same(native(tiny, directed=True, use_weights=use_weights), expected)
    assert_same(native(cpx_sparse.csr_matrix(tiny), directed=True, use_weights=use_weights), expected)


@needs_native
def test_directed_symmetric_graph():
    a = _graph("rings")
    expected = native(a)
    assert_same(native(a, directed=True), expected)
    assert_same(native(cpx_sparse.csr_matrix(a), directed=True), expected)


@needs_native
@pytest.mark.parametrize("idx_dtype", [cp.int32, cp.int64])
def test_directed_asymmetric_hash_collision(idx_dtype):
    """Exact symmetry check catches hash-colliding asymmetric graphs under directed=True.

    One upper-triangle entry (0, 1) and one lower-triangle entry (3, 2) satisfy
    2 * n_upper == n_counted and h_fwd == h_rev, so only ingest_verify_sym_kernel
    can detect the asymmetry (tested for both int32 fast32 and int64 paths).
    """
    indptr = cp.array([0, 1, 1, 1, 2], dtype=idx_dtype)
    indices = cp.array([1, 2], dtype=idx_dtype)
    data = cp.array([111.0, 0.03318995589630412], dtype=cp.float64)
    info = _leiden._ld.ingest_check(
        indptr, indices=indices, data=data, use_weights=True, stream=cp.cuda.get_current_stream().ptr
    )
    assert info["h_fwd"] == info["h_rev"]
    assert info["nnz_counted"] == 2
    assert not info["symmetric"]
    a = _with_index_dtypes(
        sparse.csr_matrix((data.get(), indices.get(), indptr.get()), shape=(4, 4)), idx_dtype, idx_dtype
    )
    host_parts = native(a, [1.0], directed=True)
    gpu_parts = native(cpx_sparse.csr_matrix(a), [1.0], directed=True)
    assert_same(host_parts, gpu_parts)
    part = host_parts[0]
    expected_q = _fp64_modularity(a, part.membership, 1.0, directed=True)
    assert part.modularity == pytest.approx(expected_q, rel=0, abs=1e-12)
    assert part.modularity > 0
    assert _disconnected(a, part.membership) == 0


@needs_native
@pytest.mark.parametrize("directed", [True, False])
def test_directed_negative_zero_resolution(directed):
    """resolution=-0.0 produces bitwise identical labels and modularity to resolution=+0.0."""
    a = _graph("rings")
    arcs = sparse.triu(a, k=1, format="csr") + sparse.tril(a, k=-1, format="csr").multiply(0.25)
    arcs.sort_indices()
    mat = arcs if directed else a
    pos_host = native(mat, [0.0], directed=directed)
    neg_host = native(mat, [-0.0], directed=directed)
    assert_same(neg_host, pos_host)
    mat_gpu = cpx_sparse.csr_matrix(mat)
    assert_same(native(mat_gpu, [-0.0], directed=directed), pos_host)


@needs_native
def test_symmetrize_directed_rejects_malformed_csr():
    """Direct symmetrize_directed validates device placement, CSR bounds, canonical order, and weights."""
    stream = cp.cuda.get_current_stream().ptr
    cases = [
        # Out-of-bounds column index (>= n and < 0)
        (cp.array([0, 1, 1], dtype=cp.int32), cp.array([2], dtype=cp.int32), cp.array([1.0], dtype=cp.float32)),
        (cp.array([0, 1, 1], dtype=cp.int32), cp.array([-1], dtype=cp.int32), cp.array([1.0], dtype=cp.float32)),
        # Non-monotone indptr, bad start, bad end, empty bad indptr
        (cp.array([0, 2, 1], dtype=cp.int32), cp.array([1], dtype=cp.int32), cp.array([1.0], dtype=cp.float32)),
        (cp.array([1, 1], dtype=cp.int32), cp.empty(0, dtype=cp.int32), cp.empty(0, dtype=cp.float32)),
        (cp.array([0, 0], dtype=cp.int32), cp.array([0], dtype=cp.int32), cp.array([1.0], dtype=cp.float32)),
        (cp.array([1], dtype=cp.int32), cp.empty(0, dtype=cp.int32), cp.empty(0, dtype=cp.float32)),
        # Non-canonical unsorted row and duplicate column
        (
            cp.array([0, 2, 2, 2], dtype=cp.int32),
            cp.array([2, 1], dtype=cp.int32),
            cp.array([1.0, 1.0], dtype=cp.float32),
        ),
        (
            cp.array([0, 2, 2], dtype=cp.int32),
            cp.array([1, 1], dtype=cp.int32),
            cp.array([1.0, 1.0], dtype=cp.float32),
        ),
        # Mixed host/device arrays and malformed host NumPy CSR
        (np.array([0, 1, 1], dtype=np.int32), cp.array([1], dtype=cp.int32), cp.array([1.0], dtype=cp.float32)),
        (np.array([0, 1, 1], dtype=np.int32), np.array([2], dtype=np.int32), np.array([1.0], dtype=np.float32)),
        # Negative and non-finite weights (float32 and float64)
        (cp.array([0, 1, 1], dtype=cp.int32), cp.array([1], dtype=cp.int32), cp.array([-1.0], dtype=cp.float32)),
        (cp.array([0, 1, 1], dtype=cp.int32), cp.array([1], dtype=cp.int32), cp.array([-2.0], dtype=cp.float64)),
        (cp.array([0, 1, 1], dtype=cp.int32), cp.array([1], dtype=cp.int32), cp.array([np.nan], dtype=cp.float32)),
        (cp.array([0, 1, 1], dtype=cp.int32), cp.array([1], dtype=cp.int32), cp.array([np.inf], dtype=cp.float64)),
    ]
    for indptr, indices, data in cases:
        with pytest.raises(ValueError):
            _leiden._ld.symmetrize_directed(indptr, indices=indices, data=data, use_weights=True, stream=stream)
    # Valid host NumPy arrays are accepted in place when the GPU supports pageable access, else rejected.
    h_ip = np.array([0, 1, 1], dtype=np.int32)
    h_ix = np.array([1], dtype=np.int32)
    h_w = np.array([1.0], dtype=np.float32)
    pageable = bool(
        cp.cuda.runtime.deviceGetAttribute(cp.cuda.runtime.cudaDevAttrPageableMemoryAccess, cp.cuda.Device().id)
    )
    if pageable:
        got = _leiden._ld.symmetrize_directed(h_ip, indices=h_ix, data=h_w, use_weights=True, stream=stream)
        ref = _leiden._ld.symmetrize_directed(
            cp.asarray(h_ip), indices=cp.asarray(h_ix), data=cp.asarray(h_w), use_weights=True, stream=stream
        )
        for g, r in zip(got[:4], ref[:4], strict=True):
            np.testing.assert_array_equal(cp.asnumpy(g), cp.asnumpy(r))
        assert got[4:] == ref[4:]
    else:
        with pytest.raises(ValueError):
            _leiden._ld.symmetrize_directed(h_ip, indices=h_ix, data=h_w, use_weights=True, stream=stream)


@needs_native
def test_directed_reciprocal_weights_at_float64_limit():
    a = sparse.csr_matrix([[0, 1.0, 0], [0.75, 0, 0.5], [0.25, 0, 0]])
    # Both orientations fit in float64 individually. Adding the reciprocal
    # weights before quantizing would overflow.
    large = a * np.finfo(np.float64).max
    expected = native(a, [1, 32], directed=True)
    assert_same(native(large, [1, 32], directed=True), expected)
    assert_same(native(cpx_sparse.csr_matrix(large), [1, 32], directed=True), expected)


@needs_native
@pytest.mark.parametrize("device", [False, True])
def test_directed_prescaled_duplicate_subnormals_parity(device):
    """Splitting a subnormal edge into duplicates preserves directed partition parity."""
    big = float(np.ldexp(1.0, 1023))
    med = float(2.5 * np.ldexp(1.0, 970))
    s = float(np.nextafter(0.0, 1.0))

    canonical = sparse.csr_matrix(
        (
            np.array([big, med, big, 2.0 * s, 2.0 * s, med], dtype=np.float64),
            np.array([1, 4, 0, 3, 2, 0], dtype=np.int32),
            np.array([0, 2, 3, 4, 5, 6], dtype=np.int32),
        ),
        shape=(5, 5),
    )
    split = sparse.csr_matrix(
        (
            np.array([big, med, big, s, s, 2.0 * s, med], dtype=np.float64),
            np.array([1, 4, 0, 3, 3, 2, 0], dtype=np.int32),
            np.array([0, 2, 3, 5, 6, 7], dtype=np.int32),
        ),
        shape=(5, 5),
    )

    def _run(mat):
        adata = AnnData(shape=(5, 0))
        adata.obsp["connectivities"] = cpx_sparse.csr_matrix(mat) if device else mat
        return rsc.tl.leiden(
            adata,
            use="obsp.connectivities",
            resolution=2,
            directed=True,
            random_state=42,
            out=True,
        )

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        labels_canonical = _run(canonical)
        labels_split = _run(split)
    assert not [w for w in record if "not symmetric" in str(w.message)]
    assert np.array_equal(labels_split.to_numpy(), labels_canonical.to_numpy())


@needs_native
@pytest.mark.parametrize("device", [False, True])
def test_directed_prescaled_stored_order_duplicate_sum_parity(device, monkeypatch):
    """Prescaled directed duplicates sum in stored order with lossy tracking active and no warnings."""
    big = float(np.ldexp(1.0, 1023))
    med = float(2.5 * np.ldexp(1.0, 970))
    w_small = float(np.ldexp(1.0, -801))
    w_mid = float(np.ldexp(1.0, -800))
    w_hi = float(np.ldexp(1.0, -747))
    expected_sum = float(np.nextafter(w_hi, np.inf))
    s = float(np.nextafter(0.0, 1.0))

    def _run(mat):
        adata = AnnData(shape=(mat.shape[0], 0))
        adata.obsp["connectivities"] = cpx_sparse.csr_matrix(mat) if device else mat
        rsc.tl.leiden(
            adata,
            use="obsp.connectivities",
            resolution=2,
            directed=True,
            random_state=42,
        )
        return adata.obs["leiden"].to_numpy(), adata.uns["leiden"]["modularity"]

    # Round 7/8 reproducer: 2->3 as 4 duplicates crossing 2^-800 vs single nextafter(2^-747, +inf),
    # paired with a reciprocal subnormal edge (5, 6)/(6, 5) = DBL_TRUE_MIN so lossy_threshold > 0
    # is genuinely active during _canonicalize, tested both with and without the reciprocal 3->2 arc.
    orig_canonicalize = _leiden._ld.canonicalize
    seen_lossy: list[float] = []

    def _spy_canonicalize(*args, **kwargs):
        seen_lossy.append(float(kwargs.get("lossy_threshold", 0.0)))
        return orig_canonicalize(*args, **kwargs)

    monkeypatch.setattr(_leiden._ld, "canonicalize", _spy_canonicalize)

    for with_reciprocal in (False, True):
        if with_reciprocal:
            dup_data = [big, med, big, w_small, w_small, w_mid, w_hi, expected_sum, med, s, s]
            dup_idx = [1, 4, 0, 3, 3, 3, 3, 2, 0, 6, 5]
            dup_ptr = [0, 2, 3, 7, 8, 9, 10, 11]
            ref_data = [big, med, big, expected_sum, expected_sum, med, s, s]
            ref_idx = [1, 4, 0, 3, 2, 0, 6, 5]
            ref_ptr = [0, 2, 3, 4, 5, 6, 7, 8]
        else:
            dup_data = [big, med, big, w_small, w_small, w_mid, w_hi, med, s, s]
            dup_idx = [1, 4, 0, 3, 3, 3, 3, 0, 6, 5]
            dup_ptr = [0, 2, 3, 7, 7, 8, 9, 10]
            ref_data = [big, med, big, expected_sum, med, s, s]
            ref_idx = [1, 4, 0, 3, 0, 6, 5]
            ref_ptr = [0, 2, 3, 4, 4, 5, 6, 7]
        dup_mat = sparse.csr_matrix(
            (
                np.array(dup_data, dtype=np.float64),
                np.array(dup_idx, dtype=np.int32),
                np.array(dup_ptr, dtype=np.int32),
            ),
            shape=(7, 7),
        )
        ref_mat = sparse.csr_matrix(
            (
                np.array(ref_data, dtype=np.float64),
                np.array(ref_idx, dtype=np.int32),
                np.array(ref_ptr, dtype=np.int32),
            ),
            shape=(7, 7),
        )
        seen_lossy.clear()
        csr_dup = cpx_sparse.csr_matrix(dup_mat) if device else dup_mat
        graph, info, *_ = _leiden._ingest(csr_dup, use_weights=True, host_input=False, directed=True)
        assert seen_lossy and all(t > 0.0 for t in seen_lossy)
        shift = int(dup_mat.nnz).bit_length() + 2
        expected_scaled = float(np.ldexp(expected_sum, -shift))
        indptr = cp.asnumpy(graph.indptr)
        indices = cp.asnumpy(graph.indices)
        data = cp.asnumpy(graph.data)
        row2 = slice(int(indptr[2]), int(indptr[3]))
        pos_23 = int(indptr[2]) + int(np.flatnonzero(indices[row2] == 3)[0])
        assert float.hex(float(data[pos_23])) == float.hex(expected_scaled)
        if with_reciprocal:
            assert getattr(graph, "incoming", None) is None
            assert info["nnz_counted"] == ref_mat.nnz
            row3 = slice(int(indptr[3]), int(indptr[4]))
            pos_32 = int(indptr[3]) + int(np.flatnonzero(indices[row3] == 2)[0])
            assert float.hex(float(data[pos_32])) == float.hex(expected_scaled)
        else:
            assert getattr(graph, "incoming", None) is not None
            assert info["nnz_counted"] == 2 * ref_mat.nnz
            incoming = cp.asnumpy(graph.incoming)
            assert float(incoming[pos_23]) == 0.0

        seen_lossy.clear()
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            labels_dup, q_dup = _run(dup_mat)
            labels_ref, q_ref = _run(ref_mat)
        assert seen_lossy and all(t > 0.0 for t in seen_lossy)
        assert not [w for w in record if "not symmetric" in str(w.message)]
        assert np.array_equal(labels_dup, labels_ref)
        assert float.hex(q_dup) == float.hex(q_ref)

    # Asymmetric directed subnormal: 2->3 = s + s vs 2s, 3->2 = 3s must not warn or diverge.
    asym_dup = sparse.csr_matrix(
        (
            np.array([big, med, big, s, s, 3.0 * s, med], dtype=np.float64),
            np.array([1, 4, 0, 3, 3, 2, 0], dtype=np.int32),
            np.array([0, 2, 3, 5, 6, 7], dtype=np.int32),
        ),
        shape=(5, 5),
    )
    asym_ref = sparse.csr_matrix(
        (
            np.array([big, med, big, 2.0 * s, 3.0 * s, med], dtype=np.float64),
            np.array([1, 4, 0, 3, 2, 0], dtype=np.int32),
            np.array([0, 2, 3, 4, 5, 6], dtype=np.int32),
        ),
        shape=(5, 5),
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        labels_asym_dup, q_asym_dup = _run(asym_dup)
        labels_asym_ref, q_asym_ref = _run(asym_ref)
    assert not [w for w in record if "not symmetric" in str(w.message)]
    assert np.array_equal(labels_asym_dup, labels_asym_ref)
    assert float.hex(q_asym_dup) == float.hex(q_asym_ref)


@needs_native
@pytest.mark.parametrize("directed", [False, True])
def test_resolution_negative_zero(directed):
    """Public leiden accepts resolution=-0.0 identically to resolution=0.0."""
    a = _graph("rings")
    arcs = sparse.triu(a, k=1, format="csr") + sparse.tril(a, k=-1, format="csr").multiply(0.25)
    arcs.sort_indices()
    mat = arcs if directed else a

    for csr in (mat, cpx_sparse.csr_matrix(mat)):
        adata_pos = AnnData(shape=(mat.shape[0], 0))
        adata_pos.obsp["connectivities"] = csr
        rsc.tl.leiden(adata_pos, use="obsp.connectivities", resolution=0.0, directed=directed, random_state=42)

        adata_neg = AnnData(shape=(mat.shape[0], 0))
        adata_neg.obsp["connectivities"] = csr
        rsc.tl.leiden(adata_neg, use="obsp.connectivities", resolution=-0.0, directed=directed, random_state=42)

        assert np.array_equal(adata_neg.obs["leiden"].to_numpy(), adata_pos.obs["leiden"].to_numpy())
        assert float.hex(adata_neg.uns["leiden"]["modularity"]) == float.hex(adata_pos.uns["leiden"]["modularity"])


@needs_native
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("device", [False, True])
def test_directed_complex_pack_fallback(dtype, device, monkeypatch):
    a = _graph("rings")
    back = sparse.tril(a, k=-1, format="csr")
    back.data[::2] = 0
    back.eliminate_zeros()
    arcs = (sparse.triu(a, k=1, format="csr") + back.multiply(0.25)).astype(dtype)
    arcs.setdiag(dtype(2.0))
    arcs.sort_indices()
    resolutions = [0.5, 1.5]
    expected = native(arcs, resolutions, directed=True)
    monkeypatch.setattr(_leiden, "_DIRECTED_PACK_THRESHOLD", 0)
    host_pack_calls = 0
    orig_csr = sparse.csr_matrix

    def spy_csr(*args, **kwargs):
        nonlocal host_pack_calls
        if args and isinstance(args[0], tuple) and np.iscomplexobj(args[0][0]):
            host_pack_calls += 1
        return orig_csr(*args, **kwargs)

    monkeypatch.setattr(sparse, "csr_matrix", spy_csr)
    mat = cpx_sparse.csr_matrix(arcs) if device else arcs
    assert_same(native(mat, resolutions, directed=True), expected)
    assert host_pack_calls >= 2
    if not device:
        # Cover host-return branch directly (even on non-ATS GPUs).
        host_sym, _ = _leiden._symmetrize(
            SimpleNamespace(indptr=arcs.indptr, indices=arcs.indices, data=arcs.data, nnz=arcs.nnz, host=True),
            arcs.shape[0],
            float(arcs.data.max()),
            directed=True,
        )
        assert host_sym.host is True
        assert isinstance(host_sym.incoming, np.ndarray)
        # Also verify end-to-end through the public rsc.tl.leiden API with host scipy.sparse input.
        adata = AnnData(shape=(arcs.shape[0], 0))
        adata.obsp["connectivities"] = arcs
        adata.uns["neighbors"] = {"connectivities_key": "connectivities", "params": {}}
        rsc.tl.leiden(adata, resolution=resolutions, directed=True, rng=_LegacyRng(3))
        for res, exp in zip(resolutions, expected, strict=True):
            assert adata.uns["leiden"]["modularity"][resolutions.index(res)] == pytest.approx(
                exp.modularity, rel=0, abs=0
            )
            np.testing.assert_array_equal(adata.obs[f"leiden_{res}"].cat.codes, exp.membership)


@needs_native
def test_directed_int64_indices_hub_and_determinism(monkeypatch):
    a = _graph("rings")
    arcs = sparse.triu(a, k=1, format="csr") + sparse.tril(a, k=-1, format="csr").multiply(0.5)
    arcs64 = _with_index_dtypes(arcs, np.int64, np.int64)
    expected = native(arcs, [0.5, 1.5], directed=True)
    assert_same(native(arcs64, [0.5, 1.5], directed=True), expected)
    assert_same(native(cpx_sparse.csr_matrix(arcs64), [0.5, 1.5], directed=True), expected)
    # Hub with out-degree 0 and in-degree > 1024: only crosses HEAVY_ROW_DEG after adding in-edges.
    n = _leiden._ld.HEAVY_ROW_DEG + 100
    leaves = np.arange(1, n, dtype=np.int32)
    nxt = np.roll(leaves, -1)
    rows = np.concatenate([leaves, leaves])
    cols = np.concatenate([np.zeros_like(leaves), nxt])
    vals = np.concatenate([np.full(leaves.size, 0.5, dtype=np.float32), np.ones(leaves.size, dtype=np.float32)])
    hub = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    hub.sort_indices()
    _, info_sym, *_ = _leiden._ingest(hub, use_weights=True, host_input=False, directed=True)
    assert info_sym["has_heavy"] is True
    parts = native(hub, [0.5, 1.0], directed=True)
    assert_same(parts, native(hub, [0.5, 1.0], directed=True))
    for res, part in zip([0.5, 1.0], parts, strict=True):
        assert part.modularity == pytest.approx(_fp64_modularity(hub, part.membership, res, directed=True), abs=1e-9)
        assert _disconnected(hub, part.membership) == 0
    monkeypatch.setattr(_leiden, "_DIRECTED_PACK_THRESHOLD", 0)
    _, info_pack, *_ = _leiden._ingest(hub, use_weights=True, host_input=False, directed=True)
    assert info_pack["has_heavy"] is True
    assert_same(native(hub, [0.5, 1.0], directed=True), parts)


@needs_native
def test_directed_misaligned_cupy_sparse_inputs():
    """1-byte-offset misaligned CuPy CSR/CSC with a one-way edge and directed=True."""

    def misaligned(arr: np.ndarray, *, offset: int = 1, reverse: bool = False) -> cp.ndarray:
        src = np.ascontiguousarray(arr[::-1] if reverse else arr)
        buf = cp.empty(src.nbytes + offset + 16, dtype=cp.uint8)
        buf[offset : offset + src.nbytes] = cp.asarray(src.ravel().view(np.uint8))
        view = buf[offset : offset + src.nbytes].view(src.dtype).reshape(src.shape)
        if reverse:
            view = view[::-1]
        assert view.data.ptr % view.dtype.itemsize != 0
        if src.size > 1:
            assert view.flags.c_contiguous is (not reverse)
        return view

    # Directed graph with one-way edges (0 -> 1 and 2 -> 0) and asymmetric weights.
    adj_csr = sparse.csr_matrix(
        [
            [0.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 1.0],
            [3.0, 1.0, 0.0, 5.0],
            [0.0, 2.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    adj_csc = adj_csr.tocsc()
    resolutions = [0.5, 1.0]
    ref_parts = native(cpx_sparse.csr_matrix(adj_csr), resolutions, directed=True)
    adata = AnnData(
        np.zeros((4, 2), dtype=np.float32),
        obs=pd.DataFrame({"g": pd.Categorical(["a", "a", "b", "b"])}),
    )
    ref_restricted = rsc.tl.leiden(
        adata,
        adjacency=cpx_sparse.csr_matrix(adj_csr),
        directed=True,
        restrict_to=("g", ["a"]),
        out=True,
    )

    for reverse in (False, True):
        for sp_cls, host_mat in ((cpx_sparse.csr_matrix, adj_csr), (cpx_sparse.csc_matrix, adj_csc)):
            mat = sp_cls((4, 4), dtype=cp.float64)
            mat.data = misaligned(host_mat.data.astype(np.float64), reverse=reverse)
            mat.indices = misaligned(host_mat.indices.astype(np.int32), reverse=reverse)
            mat.indptr = misaligned(host_mat.indptr.astype(np.int32), reverse=reverse)
            assert_same(native(mat, resolutions, directed=True), ref_parts)
            got_res = rsc.tl.leiden(
                adata,
                adjacency=mat,
                directed=True,
                restrict_to=("g", ["a"]),
                out=True,
            )
            np.testing.assert_array_equal(got_res.to_numpy(), ref_restricted.to_numpy())


@needs_native
def test_directed_native_binding_rejects_misaligned_incoming():
    """Directed native bindings reject misaligned incoming weights and CSR pointers."""
    ld = _leiden._ld

    def misaligned_gpu(arr: np.ndarray, *, offset: int = 1) -> cp.ndarray:
        src = np.ascontiguousarray(arr)
        buf = cp.empty(src.nbytes + offset + 16, dtype=cp.uint8)
        buf[offset : offset + src.nbytes] = cp.asarray(src.ravel().view(np.uint8))
        view = buf[offset : offset + src.nbytes].view(src.dtype).reshape(src.shape)
        assert view.data.ptr % view.dtype.itemsize != 0
        return view

    indptr = cp.array([0, 1, 2], dtype=cp.int32)
    indices = cp.array([1, 0], dtype=cp.int32)
    stream = cp.cuda.get_current_stream().ptr

    for dtype in (np.float64, np.float32):
        data = cp.array([2.0, 1.0], dtype=dtype)
        incoming_ok = cp.array([1.0, 2.0], dtype=dtype)
        incoming_mis = misaligned_gpu(np.array([1.0, 2.0], dtype=dtype))

        # symmetrize_directed rejects misaligned CSR pointers before launching kernels
        with pytest.raises(ValueError, match="aligned"):
            ld.symmetrize_directed(
                misaligned_gpu(np.array([0, 1, 2], dtype=np.int32)),
                indices=indices,
                data=data,
                use_weights=True,
                stream=stream,
            )
        with pytest.raises(ValueError, match="aligned"):
            ld.symmetrize_directed(
                indptr,
                indices=misaligned_gpu(np.array([1, 0], dtype=np.int32)),
                data=data,
                use_weights=True,
                stream=stream,
            )
        with pytest.raises(ValueError, match="aligned"):
            ld.symmetrize_directed(
                indptr,
                indices=indices,
                data=misaligned_gpu(np.array([2.0, 1.0], dtype=dtype)),
                use_weights=True,
                stream=stream,
            )

        info = ld.ingest_check(indptr, indices=indices, data=data, use_weights=True, stream=stream)
        req = ld.leiden(
            indptr,
            indices=indices,
            data=data,
            use_weights=True,
            check=info,
            resolutions=[1.0],
            seeds=[0],
            n_iterations=2,
            stream=stream,
            incoming=incoming_ok,
        )["required_bytes"]

        # Sizing path rejects misaligned incoming
        with pytest.raises(ValueError, match="aligned"):
            ld.leiden(
                indptr,
                indices=indices,
                data=data,
                use_weights=True,
                check=info,
                resolutions=[1.0],
                seeds=[0],
                n_iterations=2,
                stream=stream,
                incoming=incoming_mis,
            )

        # Execution path rejects misaligned incoming before launching quantize_degrees_kernel
        ws_ok = cp.empty(req, dtype=cp.uint8)
        labels_ok = np.empty((1, 2), dtype=np.int32)
        with _leiden._ArenaBlocks() as arena, pytest.raises(ValueError, match="aligned"):
            ld.leiden(
                indptr,
                indices=indices,
                data=data,
                use_weights=True,
                check=info,
                workspace=ws_ok,
                labels_out=labels_ok,
                resolutions=[1.0],
                seeds=[0],
                n_iterations=2,
                stream=stream,
                arena_alloc=arena.alloc,
                arena_free=arena.free,
                incoming=incoming_mis,
            )


@needs_native
def test_explicit_zeros_self_loops_and_unweighted():
    """Stored zeros and the diagonal change nothing; use_weights=False equals
    weight 1 on every stored nonzero (explicit zeros stay uncounted)."""
    a = _graph("pbmc3k")
    expected = native(a)
    rng = np.random.default_rng(0)
    loops = a.tolil()
    for v in rng.choice(a.shape[0], 50, replace=False):
        loops[v, v] = rng.uniform(0.1, 2.0)
    assert_same(native(loops.tocsr()), expected)
    zeros = a.copy()
    upper = sparse.triu(a, k=1).tocoo()
    pick = rng.choice(upper.nnz, 300, replace=False)
    for v, u in zip(upper.row[pick], upper.col[pick], strict=True):
        zeros[v, u] = zeros[u, v] = 0  # explicit zeros, kept
    assert zeros.nnz == a.nnz
    dropped = zeros.copy()
    dropped.eliminate_zeros()
    assert_same(native(zeros), native(dropped))
    ones = dropped.copy()
    ones.data[:] = 1
    assert_same(native(zeros, use_weights=False), native(ones))


@needs_native
def test_sparse_replica_budget(monkeypatch):
    assert _leiden._ld.n_replicas(2, 65536) == 2
    assert _leiden._ld.n_replicas(2, 65537) == 1
    plain = _graph("sbm")
    n = 1025  # more than one chunk of explicitly stored zeros
    plain.resize((n, n))
    values = plain.toarray()
    np.fill_diagonal(values, 1)
    padded = sparse.csr_matrix(
        (values.ravel(), np.tile(np.arange(n, dtype=np.int32), n), np.arange(n + 1, dtype=np.int32) * n),
        shape=(n, n),
    )
    assert _leiden._ld.n_replicas(padded.nnz, n) == 1 < _leiden._ld.n_replicas(plain.nnz, n)
    single = _leiden._leiden_single

    def check(graph, args, n):
        assert graph.nnz == plain.nnz
        return single(graph, args, n)

    monkeypatch.setattr(_leiden, "_leiden_single", check)
    assert_same(native(padded), native(plain))


@needs_native
def test_bucketed_hub_rows(monkeypatch):
    """Bucketing the padded hub preserves its partition and modularity."""
    p, z = 20000, 20000  # leaf pairs under the hub; cells linked to it by stored zeros
    rng = np.random.default_rng(0)
    leaves, pad = np.arange(1, 2 * p + 1), np.arange(2 * p + 1, 2 * p + z + 1)
    rows = np.concatenate([np.zeros(2 * p + z, np.int64), leaves[::2]])
    cols = np.concatenate([leaves, pad, leaves[1::2]])
    w = np.concatenate([rng.uniform(0.1, 0.2, 2 * p), np.zeros(z), rng.uniform(1, 2, p)])
    ij = (np.concatenate([rows, cols]), np.concatenate([cols, rows]))
    padded = sparse.csr_matrix((np.tile(w, 2), ij), shape=(pad[-1] + 1,) * 2, dtype=np.float32)
    plain = padded.copy()
    plain.eliminate_zeros()
    assert padded.indptr[1] > 32 * 1536 > plain.indptr[1]
    sizes = []
    alloc = _leiden._ArenaBlocks.alloc

    def tracked(self, nbytes, device):
        sizes.append(nbytes)
        return alloc(self, nbytes, device)

    monkeypatch.setattr(_leiden._ArenaBlocks, "alloc", tracked)
    assert_same(native(padded, 1.0), native(plain, 1.0))
    degree = int(padded.indptr[1])
    assert sizes[0] == 2 * (3 * degree + (degree + 1535) // 1536 + 1) * 4

    # With enough isolated vertices the same hub runs without replicas.
    for graph in (padded, plain):
        graph.resize((65537, 65537))
    assert_same(native(padded, [0.5, 1.0, 2.0]), native(plain, [0.5, 1.0, 2.0]))


@needs_native
def test_multi_hub_pruning():
    """Many hub rows (deg > 8192) with pruning enabled stay deterministic and connected."""
    h, leaves = 256, 8200
    n = h + leaves
    hub_idx = np.tile(np.arange(h, n, dtype=np.int32), h)
    leaf_idx = np.tile(np.arange(h, dtype=np.int32), leaves)
    indptr = np.concatenate(
        [
            np.arange(h, dtype=np.int64) * leaves,
            h * leaves + np.arange(leaves + 1, dtype=np.int64) * h,
        ]
    )
    indices = np.concatenate([hub_idx, leaf_idx])
    half_h, half_l = h // 2, leaves // 2
    w_hl = np.full((h, leaves), 0.1, dtype=np.float32)
    w_hl[:half_h, :half_l] = 2.0
    w_hl[half_h:, half_l:] = 2.0
    data = np.concatenate([w_hl.ravel(), w_hl.T.ravel()])
    a = sparse.csr_matrix((data, indices, indptr), shape=(n, n))
    a.has_sorted_indices = True
    parts = native(a, 1.0, n_iterations=2)
    assert_same(native(a, 1.0, n_iterations=2), parts)
    assert _disconnected(a, parts[0].membership) == 0
    assert parts[0].modularity == pytest.approx(_fp64_modularity(a, parts[0].membership, 1.0), rel=0, abs=1e-9)


@needs_native
@pytest.mark.parametrize(
    "adjacency",
    [
        sparse.csr_matrix((0, 0), dtype=np.float32),
        sparse.csr_matrix((1, 1), dtype=np.float32),
        sparse.csr_matrix((5, 5), dtype=np.float32),
        sparse.identity(5, dtype=np.float32, format="csr"),  # diagonal only
        sparse.csr_matrix((np.zeros(2, np.float32), ([0, 1], [1, 0])), shape=(5, 5)),  # explicit zeros
    ],
    ids=["no_vertices", "single_vertex", "empty", "diagonal", "zeros"],
)
def test_no_counted_edges(adjacency):
    n = adjacency.shape[0]
    adata = AnnData(obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]))
    rsc.tl.leiden(adata, adjacency=adjacency, resolution=[0.5, 1])
    for key in ("leiden_0.5", "leiden_1"):
        assert adata.obs[key].tolist() == [str(i) for i in range(n)]
    assert adata.uns["leiden"]["modularity"] == [0.0, 0.0]
    parts = native(adjacency, [0.5, 1.0])
    assert parts[0].membership is not parts[1].membership
    if n:
        parts[0].membership[0] = -1
        assert parts[1].membership[0] == 0


@needs_native
def test_initial_membership(adata_neighbors):
    """A warm start does not lower Q; arbitrary non-negative codes are ranked
    to 0..C-1 with their order kept (equal to the compact codes)."""
    a = adata_neighbors.obsp["connectivities"]
    start = native(a, 1.0, seed=1)[0]

    def warm(init):
        return native(a, 1.0, seed=2, n_iterations=1, initial_membership=init)

    codes = start.membership.astype(np.int64) * 10**12 + 17
    assert warm(codes)[0].modularity >= start.modularity
    assert_same(warm(codes), warm(start.membership))
    assert_same(warm(codes), warm(cp.asarray(start.membership)))


@needs_native
def test_initial_membership_monotonicity():
    """Warm start and multi-iteration runs never regress below the connected baseline Q."""
    adj = sparse.csr_matrix(
        ([2.0, 2.0, 3.0, 3.0, 2.0, 2.0], ([0, 2, 1, 2, 2, 3], [2, 0, 2, 1, 3, 2])),
        shape=(4, 4),
        dtype=np.float64,
    )
    init = np.array([0, 1, 1, 2], dtype=np.int32)
    q_init = _fp64_modularity(adj, init, 1.3)
    prev_q = q_init
    for n_iterations in (1, 2, -1):
        part = native(adj, 1.3, seed=336826, n_iterations=n_iterations, initial_membership=init)[0]
        assert _disconnected(adj, part.membership) == 0
        assert part.modularity == pytest.approx(_fp64_modularity(adj, part.membership, 1.3), rel=0, abs=1e-12)
        assert part.modularity >= q_init - 1e-12
        if n_iterations in (1, 2):
            assert part.modularity >= prev_q - 1e-12
            prev_q = part.modularity

    # Disconnected initial_membership splits into connected components as baseline.
    two_edges = sparse.csr_matrix(
        ([1.0, 1.0, 1.0, 1.0], ([0, 1, 2, 3], [1, 0, 3, 2])),
        shape=(4, 4),
        dtype=np.float64,
    )
    disconn_init = np.array([0, 0, 0, 0], dtype=np.int32)
    cc_baseline = np.array([0, 0, 1, 1], dtype=np.int32)
    q_cc = _fp64_modularity(two_edges, cc_baseline, 1.5)
    for n_iterations in (1, 2, -1):
        part = native(two_edges, 1.5, seed=0, n_iterations=n_iterations, initial_membership=disconn_init)[0]
        assert _disconnected(two_edges, part.membership) == 0
        assert part.modularity == pytest.approx(_fp64_modularity(two_edges, part.membership, 1.5), rel=0, abs=1e-12)
        assert part.modularity >= q_cc - 1e-12


@needs_native
@pytest.mark.parametrize("device", [False, True])
def test_directed_initial_membership_monotonicity(device):
    """Directed warm start and multi-iteration runs never regress below the weakly connected baseline Q."""
    adj = sparse.csr_matrix(
        ([2.0, 1.0, 3.0, 2.0, 2.0, 1.0], ([0, 2, 1, 2, 2, 3], [2, 0, 2, 1, 3, 2])),
        shape=(4, 4),
        dtype=np.float64,
    )
    mat = cpx_sparse.csr_matrix(adj) if device else adj
    init = np.array([0, 1, 1, 2], dtype=np.int32)
    q_init = _fp64_modularity(adj, init, 1.3, directed=True)
    prev_q = q_init
    for n_iterations in (1, 2, -1):
        part = native(mat, 1.3, seed=336826, n_iterations=n_iterations, initial_membership=init, directed=True)[0]
        assert _disconnected(adj, part.membership) == 0
        assert part.modularity == pytest.approx(
            _fp64_modularity(adj, part.membership, 1.3, directed=True), rel=0, abs=1e-12
        )
        assert part.modularity >= q_init - 1e-12
        if n_iterations in (1, 2):
            assert part.modularity >= prev_q - 1e-12
            prev_q = part.modularity

    # Weakly disconnected initial_membership splits into weakly connected components as baseline.
    two_arcs = sparse.csr_matrix(
        ([2.0, 3.0], ([0, 2], [1, 3])),
        shape=(4, 4),
        dtype=np.float64,
    )
    two_arcs_mat = cpx_sparse.csr_matrix(two_arcs) if device else two_arcs
    disconn_init = np.array([0, 0, 0, 0], dtype=np.int32)
    cc_baseline = np.array([0, 0, 1, 1], dtype=np.int32)
    q_cc = _fp64_modularity(two_arcs, cc_baseline, 1.5, directed=True)
    for n_iterations in (1, 2, -1):
        part = native(
            two_arcs_mat, 1.5, seed=0, n_iterations=n_iterations, initial_membership=disconn_init, directed=True
        )[0]
        assert _disconnected(two_arcs, part.membership) == 0
        assert part.modularity == pytest.approx(
            _fp64_modularity(two_arcs, part.membership, 1.5, directed=True), rel=0, abs=1e-12
        )
        assert part.modularity >= q_cc - 1e-12


@needs_native
@pytest.mark.parametrize("n_iterations", [1, 2, -1])
@pytest.mark.parametrize("n", [501, 65537], ids=["replicas", "single"])
@pytest.mark.parametrize("directed", [False, True])
def test_implicit_singletons_monotonicity(n_iterations, n, directed):
    """Parallel moves into the hub must not lose against the implicit start."""
    leaves = np.arange(1, 501)
    star = sparse.csr_matrix((np.ones(leaves.size), (leaves, np.zeros_like(leaves))), shape=(n, n))
    if directed:
        odd = np.arange(n) % 2 == 1
        adj = (star.multiply(odd[:, None]) + star.multiply((~odd)[:, None]).T).tocsr()
    else:
        adj = (star + star.T).tocsr()
    adata = AnnData(shape=(n, 0), obsp={"g": adj})
    rsc.tl.leiden(adata, use="obsp.g", resolution=1.99, n_iterations=n_iterations, rng=0, directed=directed)
    labels = adata.obs["leiden"].cat.codes.to_numpy()
    q = _fp64_modularity(adj, labels, 1.99, directed=directed)
    assert q >= _fp64_modularity(adj, np.arange(n), 1.99, directed=directed) - 1e-12
    assert adata.uns["leiden"]["modularity"] == pytest.approx(q, abs=1e-12)


@needs_native
@pytest.mark.parametrize("directed", [False, True])
def test_zero_resolution_positive_bridge(directed):
    """A positive bridge joins the two halves even if both scores round to 1."""
    adj = sparse.diags([1.0, 1e-18, 1.0], offsets=1, shape=(4, 4), format="csr")
    if not directed:
        adj = (adj + adj.T).tocsr()
    part = native(adj, 0.0, initial_membership=[0, 0, 1, 1], n_iterations=-1, directed=directed)[0]
    assert part.n_clusters == 1
    assert part.modularity == 1.0


@needs_native
def test_initial_membership_with_restrict_to():
    """With restrict_to, initial_membership accepts either full n_obs or subset length."""
    adj = sparse.csr_matrix(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    adata = AnnData(
        np.zeros((4, 2), dtype=np.float32),
        obs=pd.DataFrame({"g": pd.Categorical(["a", "b", "a", "b"])}),
        obsp={"connectivities": adj},
    )
    # Invalid sentinels (-1) in excluded cells prove the exact restricted indices are sliced.
    full_init = np.array([0, -1, 1, -1], dtype=np.int32)
    sub_init = np.array([0, 1], dtype=np.int32)
    full_labels = rsc.tl.leiden(
        adata, use="obsp.connectivities", restrict_to=("g", ["a"]), initial_membership=full_init, out=True
    )
    sub_labels = rsc.tl.leiden(
        adata, use="obsp.connectivities", restrict_to=("g", ["a"]), initial_membership=sub_init, out=True
    )
    gpu_labels = rsc.tl.leiden(
        adata,
        use="obsp.connectivities",
        restrict_to=("g", ["a"]),
        initial_membership=cp.asarray(full_init),
        out=True,
    )
    np.testing.assert_array_equal(full_labels.to_numpy(), sub_labels.to_numpy())
    np.testing.assert_array_equal(gpu_labels.to_numpy(), sub_labels.to_numpy())
    with pytest.raises(ValueError, match="initial_membership"):
        rsc.tl.leiden(
            adata,
            use="obsp.connectivities",
            restrict_to=("g", ["a"]),
            initial_membership=np.array([0, 1, 2], dtype=np.int32),
            out=True,
        )


@needs_native
def test_binding_rejects_invalid_initial_membership(monkeypatch):
    a = _graph("pbmc68k")
    n = a.shape[0]
    monkeypatch.setattr(_leiden, "_compact_initial_membership", lambda ids, n: ids)
    for bad in (-1, n, 2**29):
        with pytest.raises(ValueError, match=r"initial_membership ids must lie in \[0, n\)"):
            native(a, 1.0, initial_membership=cp.full(n, bad, dtype=cp.int32))


@needs_native
def test_gamma_edge_cases():
    """gamma = 0 joins every connected component; a tiny gamma, a pendant
    vertex of one weight quantum and the largest gamma run deterministically."""
    a = _graph("components")
    n_components = connected_components(a, directed=False)[0]
    part = native(a, 0.0)[0]
    assert part.n_clusters == n_components
    n = a.shape[0]
    tail = sparse.csr_matrix(([1e-20, 1e-20], ([0, n], [n, 0])), shape=(n + 1, n + 1))
    b = (sparse.block_diag([a, sparse.csr_matrix((1, 1))]) + tail).tocsr()
    b = b.astype(np.float32)
    b.sort_indices()
    resolutions = [2.0**-10, 2.0**-30, 2.0**20]
    assert_same(native(b, resolutions), native(b, resolutions))


@needs_native
@pytest.mark.parametrize(
    ("dtype", "factor"),
    [(np.float64, 1e-300), (np.float64, 1e300), (np.float32, 1e-40)],
)
def test_extreme_weights(dtype, factor):
    a = _graph("pbmc68k").astype(np.float64)
    a.data *= factor
    a = a.astype(dtype)
    assert (a.data > 0).all()
    for part in native(a):
        assert _disconnected(a, part.membership) == 0


# ---------- guarantees ----------


@needs_native
@pytest.mark.parametrize("name", ["pbmc68k", "pbmc3k", "sbm", "pairs", "star"])
def test_connected_communities(name):
    a = _graph(name)
    for seed in range(3):
        for n_iterations in (1, 2, -1):
            for part in native(a, [0.1, 0.5, 1.0, 2.0, 5.0], seed, n_iterations):
                assert _disconnected(a, part.membership) == 0


@needs_native
@pytest.mark.parametrize("name", ["pbmc3k", "sbm", "components", "star"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_modularity_matches_fp64(name, dtype):
    """The reported (exact) Q equals the float64 recomputation."""
    a = _graph(name).astype(dtype)
    for res, part in zip((0.5, 1.0, 2.0), native(a, [0.5, 1.0, 2.0]), strict=True):
        expected = _fp64_modularity(a, part.membership, res)
        assert part.modularity == pytest.approx(expected, rel=0, abs=1e-9)


# ---------- determinism ----------


@needs_native
def test_resolution_list_equals_single_calls():
    """A list call equals separate calls with the same seed, also across a
    re-quantisation (gamma > 16 changes the scale)."""
    a = _graph("pbmc68k")
    gammas = [0.5, 20.0, 1.0, 1.0]
    for g, part in zip(gammas, native(a, gammas), strict=True):
        assert_same([part], native(a, g))


@needs_native
def test_cross_call_workspace(monkeypatch):
    """Results never depend on memory contents: a fresh workspace and arena
    blocks filled with garbage, and the workspace of another graph's call,
    give the bits of a fresh call."""
    a, b = _graph("pbmc3k"), _graph("sbm")
    expected = native(a, [0.5, 1.0, 2.0])
    native(b, [0.5, 1.0])
    assert_same(native(a, [0.5, 1.0, 2.0]), expected)
    empty = cp.empty

    def dirty(*args, **kwargs):
        out = empty(*args, **kwargs)
        out.view(cp.uint8)[...] = 0xA5
        return out

    _leiden._WORKSPACE_CACHE.clear()
    monkeypatch.setattr(cp, "empty", dirty)
    assert_same(native(a, [0.5, 1.0, 2.0]), expected)


@needs_native
def test_workspace_cache(monkeypatch):
    """Under rsc's default allocator (no pool) a call leaves its workspace, up
    to the cap, to the next call, which reuses it if large enough; no arena
    block outlives its call."""
    if not _leiden._workspace_cache_applies():
        pytest.skip("the session's allocator pools")
    with cp.cuda.using_allocator(cp.get_default_memory_pool().malloc):
        assert not _leiden._workspace_cache_applies()
    live, allocs, large = {}, [], 1 << 20

    class Block:  # one cudaMalloc, tracked until it is freed
        def __init__(self, size):
            self.mem = cp.cuda.Memory(size)
            live[self.mem.ptr] = size

        def __del__(self):
            live.pop(self.mem.ptr)

    def malloc(size):
        block = Block(size)
        allocs.append((size, sum(s for s in live.values() if s >= large)))
        memory = cp.cuda.UnownedMemory(block.mem.ptr, size, block)
        return cp.cuda.MemoryPointer(memory, 0)

    monkeypatch.setattr(_leiden, "_workspace_cache_applies", lambda: True)
    cache, device, a = _leiden._WORKSPACE_CACHE, cp.cuda.Device().id, _graph("pbmc3k")
    cache.clear()
    with cp.cuda.using_allocator(malloc):
        expected = native(a)
        cached = cache[device].data.ptr
        assert_same(native(a), expected)
        native(_graph("sbm"))
        assert cache[device].data.ptr == cached  # reused, not reallocated
        monkeypatch.setattr(_leiden, "_WORKSPACE_CACHE_BYTES", 1 << 16)
        native(a)
        assert device not in cache
        assert not [s for s in live.values() if s >= large]


@needs_native
def test_arena_blocks(monkeypatch, request):
    """The coarser levels live in blocks of the current allocator, freed as
    they end; an error in an allocation (MemoryError, Ctrl-C) reaches the
    caller unchanged, after the call's stream has finished, and a
    kept traceback holds no device memory."""
    a, sizes, made, freed = _graph("pbmc68k"), [], [], []
    expected = native(a, [0.5, 1.0])
    alloc, free = _leiden._ArenaBlocks.alloc, _leiden._ArenaBlocks.free

    def tracked(self, nbytes, device):
        made.append(self)
        sizes.append(nbytes)
        return alloc(self, nbytes, device)

    def counted(self, ptr):
        freed.append(ptr)
        free(self, ptr)

    monkeypatch.setattr(_leiden._ArenaBlocks, "alloc", tracked)
    monkeypatch.setattr(_leiden._ArenaBlocks, "free", counted)
    assert_same(native(a, [0.5, 1.0]), expected)
    assert len(sizes) > 2  # at least a level and its contraction's rows
    assert freed
    pool = request.getfixturevalue("cupy_pool")  # its frees do not synchronise
    adata = AnnData(obs=pd.DataFrame(index=np.arange(a.shape[0]).astype(str)))
    for error in (MemoryError("test"), KeyboardInterrupt("test")):
        queued = []

        def failing(self, nbytes, device, error=error, queued=queued):
            if len(sizes) < 3:
                return tracked(self, nbytes, device)
            x = cp.ones((4096, 4096), dtype=cp.float32)
            for _ in range(10):  # still running unless the call synchronises before it raises
                x = x @ x
            queued.append(cp.cuda.get_current_stream().record())
            raise error

        sizes.clear()
        monkeypatch.setattr(_leiden._ArenaBlocks, "alloc", failing)
        with pytest.raises(type(error), match="test") as info:
            rsc.tl.leiden(adata, adjacency=a, resolution=[0.5, 1.0])
        assert queued[0].done
        assert pool.used_bytes() == 0, info
    monkeypatch.setattr(_leiden._ArenaBlocks, "alloc", tracked)
    assert_same(native(a, [0.5, 1.0]), expected)


@needs_native
@pytest.mark.parametrize("cached", [True, False])
def test_ingest_oom_retries_only_after_eviction(monkeypatch, cached):
    device = cp.cuda.Device().id
    monkeypatch.setattr(_leiden, "_HOST_ZERO_COPY", False)
    monkeypatch.setattr(_leiden, "_WORKSPACE_CACHE", {})
    monkeypatch.setattr(_leiden, "_ARENA_CACHE", {})
    if cached:
        _leiden._WORKSPACE_CACHE[device] = cp.empty(32, dtype=cp.uint8)
    upload = _leiden._to_device
    attempts = []

    def upload_with_oom(csr):
        if not attempts:
            partial = cp.empty(32, dtype=cp.uint8)
            attempts.append(weakref.ref(partial))
            raise cp.cuda.memory.OutOfMemoryError(1024, 0)
        assert device not in _leiden._WORKSPACE_CACHE
        assert attempts[0]() is None
        return upload(csr)

    monkeypatch.setattr(_leiden, "_to_device", upload_with_oom)
    graph = _graph("rings")
    if cached:
        assert native(graph, 0.0)[0].n_clusters == 1
    else:
        with pytest.raises(MemoryError):
            native(graph, 0.0)


@needs_native
@pytest.mark.parametrize("site", ["resize", "fresh"])
def test_workspace_oom_evicts_idle_arena_and_retries(monkeypatch, site):
    """Workspace OOM drops idle arena blocks and retries once at both allocation sites."""
    device = cp.cuda.Device().id
    a = _graph("pbmc3k")
    adata = AnnData(np.zeros((a.shape[0], 1), dtype=np.float32), obsp={"connectivities": a})
    monkeypatch.setattr(_leiden, "_workspace_cache_applies", lambda: True)
    _leiden._clear_device_caches()
    try:
        ref = rsc.tl.leiden(adata, use="obsp.connectivities", out=True)
        assert device in _leiden._ARENA_CACHE
        assert _leiden._ARENA_CACHE[device]
        arena_refs = list(map(weakref.ref, _leiden._ARENA_CACHE[device]))
        ws_ref = None
        if site == "resize":
            small_ws = cp.empty(1, dtype=cp.uint8)
            ws_ref = weakref.ref(small_ws)
            _leiden._WORKSPACE_CACHE[device] = small_ws
            del small_ws
        else:
            _leiden._WORKSPACE_CACHE.pop(device, None)

        orig_empty = cp.empty
        oom_count = 0

        def oom_while_arena_held(shape, dtype=float, *args, **kwargs):
            nonlocal oom_count
            if np.dtype(dtype) == np.uint8 and any(r() is not None for r in arena_refs):
                oom_count += 1
                nbytes = int(shape) if isinstance(shape, int) else int(np.prod(shape))
                raise cp.cuda.memory.OutOfMemoryError(nbytes, 0)
            return orig_empty(shape, dtype, *args, **kwargs)

        monkeypatch.setattr(cp, "empty", oom_while_arena_held)
        got = rsc.tl.leiden(adata, use="obsp.connectivities", out=True)
        assert oom_count == 1
        assert all(r() is None for r in arena_refs)
        if ws_ref is not None:
            assert ws_ref() is None
        pd.testing.assert_extension_array_equal(got, ref)
    finally:
        _leiden._clear_device_caches()


@needs_native
def test_arena_oom_releases_last_idle_block_in_limited_pool():
    """_ArenaBlocks.alloc drops its loop variable before clearing free_list on OOM."""
    device = cp.cuda.Device().id
    mib = 1024 * 1024
    pool = cp.cuda.MemoryPool()
    pool.set_limit(4 * mib)
    with cp.cuda.using_allocator(pool.malloc):
        with _leiden._ArenaBlocks([cp.empty(2 * mib, dtype=cp.uint8)]) as arena:
            ptr = arena.alloc(3 * mib, device)
            assert ptr in arena.live
            assert arena.live[ptr].nbytes == 3 * mib
            assert not arena.free_list


@needs_native
def test_native_out_of_memory(monkeypatch):
    leiden = _leiden._ld.leiden

    def full(*args, **kwargs):
        if "workspace" in kwargs:
            raise RuntimeError("leiden: graph instantiate failed: out of memory")
        return leiden(*args, **kwargs)

    monkeypatch.setattr(_leiden._ld, "leiden", full)
    with pytest.raises(MemoryError, match="out of memory"):
        native(_graph("pbmc3k"))


@needs_native
def test_streams_and_allocators():
    """The legacy NULL stream, a non-blocking stream and CuPy's memory pool
    give the same bits."""
    a = _graph("pbmc68k")
    expected = native(a, [0.5, 1.0])
    with cp.cuda.Stream(non_blocking=True) as stream:
        assert stream.ptr != 0
        assert_same(native(a, [0.5, 1.0]), expected)
    allocator = cp.cuda.get_allocator()
    cp.cuda.set_allocator(cp.get_default_memory_pool().malloc)
    try:
        assert_same(native(a, [0.5, 1.0]), expected)
    finally:
        cp.cuda.set_allocator(allocator)


@needs_native
def test_canonicalize_explicit_stream_memory_async_pool():
    """canonicalize scopes internal CuPy allocations to its explicit stream under MemoryAsyncPool."""
    pool = cp.cuda.MemoryAsyncPool()
    s_prep = cp.cuda.Stream(non_blocking=True)
    s_exec = cp.cuda.Stream(non_blocking=True)
    s_other = cp.cuda.Stream(non_blocking=True)
    cases = [
        # Unsorted rows with duplicates (exercises scratch + indices_out + canon_sum_kernel).
        (
            np.array([0, 4, 7, 10], dtype=np.int64),
            np.array([2, 1, 2, 0, 2, 0, 0, 1, 0, 1], dtype=np.int32),
            np.array([1.5, 2.0, 0.5, 3.0, 4.0, 1.0, 2.5, 1.0, 0.5, 2.0], dtype=np.float64),
            np.array([0, 3, 5, 7], dtype=np.int64),
            np.array([0, 1, 2, 0, 2, 0, 1], dtype=np.int32),
            np.array([3.0, 2.0, 2.0, 3.5, 4.0, 0.5, 3.0], dtype=np.float64),
        ),
        # Unsorted rows without duplicates (exercises scratch + canon_gather_kernel).
        (
            np.array([0, 2, 4, 5], dtype=np.int64),
            np.array([2, 1, 2, 0, 0], dtype=np.int32),
            np.array([1.25, 0.75, 2.5, 0.5, 3.0], dtype=np.float32),
            np.array([0, 2, 4, 5], dtype=np.int64),
            np.array([1, 2, 0, 2, 0], dtype=np.int32),
            np.array([0.75, 1.25, 0.5, 2.5, 3.0], dtype=np.float32),
        ),
        # Empty input (exercises early/zero-nnz path).
        (
            np.array([0, 0, 0], dtype=np.int64),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            np.array([0, 0, 0], dtype=np.int64),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
        ),
    ]
    with cp.cuda.using_allocator(pool.malloc):
        try:
            for ip_h, ix_h, dat_h, exp_ip, exp_ix, exp_dat in cases:
                with s_prep:
                    ip_d = cp.asarray(ip_h)
                    ix_d = cp.asarray(ix_h)
                    dat_d = cp.asarray(dat_h)
                s_prep.synchronize()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    with s_other:
                        out_ip, out_ix, out_dat = _leiden._ld.canonicalize(
                            ip_d, indices=ix_d, data=dat_d, stream=s_exec.ptr
                        )
                        assert cp.cuda.get_current_stream().ptr == s_other.ptr
                assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
                s_exec.synchronize()
                np.testing.assert_array_equal(cp.asnumpy(out_ip), exp_ip)
                np.testing.assert_array_equal(cp.asnumpy(out_ix), exp_ix)
                np.testing.assert_array_equal(cp.asnumpy(out_dat), exp_dat)
                # Also verify stream=0 (legacy NULL stream) while s_other is current.
                with s_other:
                    null_ip, null_ix, null_dat = _leiden._ld.canonicalize(ip_d, indices=ix_d, data=dat_d, stream=0)
                    assert cp.cuda.get_current_stream().ptr == s_other.ptr
                cp.cuda.Stream.null.synchronize()
                np.testing.assert_array_equal(cp.asnumpy(null_ip), exp_ip)
                np.testing.assert_array_equal(cp.asnumpy(null_ix), exp_ix)
                np.testing.assert_array_equal(cp.asnumpy(null_dat), exp_dat)
                del out_ip, out_ix, out_dat, null_ip, null_ix, null_dat, ip_d, ix_d, dat_d
            s_prep.synchronize()
            s_exec.synchronize()
            s_other.synchronize()
            cp.cuda.Stream.null.synchronize()
        finally:
            pool.free_all_blocks()


@needs_native
def test_symmetrize_directed_explicit_stream_memory_async_pool():
    """symmetrize_directed scopes internal CuPy allocations to its explicit stream under MemoryAsyncPool."""
    pool = cp.cuda.MemoryAsyncPool()
    s_prep = cp.cuda.Stream(non_blocking=True)
    s_exec = cp.cuda.Stream(non_blocking=True)
    s_other = cp.cuda.Stream(non_blocking=True)

    def assert_sym_result(res, *, exp_ip, exp_ix, exp_out, exp_in, exp_meta):
        out_ip, out_ix, out_dat, out_in = (cp.asnumpy(x) for x in res[:4])
        np.testing.assert_array_equal(out_ip, exp_ip)
        assert res[4:] == exp_meta
        for v in range(len(exp_ip) - 1):
            lo, hi = int(out_ip[v]), int(out_ip[v + 1])
            order = np.argsort(out_ix[lo:hi])
            np.testing.assert_array_equal(out_ix[lo:hi][order], exp_ix[lo:hi])
            np.testing.assert_array_equal(out_dat[lo:hi][order], exp_out[lo:hi])
            np.testing.assert_array_equal(out_in[lo:hi][order], exp_in[lo:hi])

    cases = [
        # Minimal 2-vertex directed graph (0 -> 1, Round 10 reproducer; float32 stage 1 + stage 2).
        (
            np.array([0, 1, 1], dtype=np.int64),
            np.array([1], dtype=np.int32),
            np.array([1.5], dtype=np.float32),
            np.array([0, 1, 2], dtype=np.int64),
            np.array([1, 0], dtype=np.int32),
            np.array([1.5, 0.0], dtype=np.float32),
            np.array([0.0, 1.5], dtype=np.float32),
            (1.5, False, False),
        ),
        # Asymmetric multi-vertex directed graph (float64; reciprocal, one-way, self-loop, and zero entries).
        (
            np.array([0, 3, 6, 7, 7], dtype=np.int64),
            np.array([0, 1, 2, 0, 2, 3, 3], dtype=np.int32),
            np.array([5.0, 2.0, 1.5, 0.5, 0.0, 3.0, 4.0], dtype=np.float64),
            np.array([0, 2, 4, 6, 8], dtype=np.int64),
            np.array([1, 2, 0, 3, 0, 3, 1, 2], dtype=np.int32),
            np.array([2.0, 1.5, 0.5, 3.0, 0.0, 4.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.5, 0.0, 2.0, 0.0, 1.5, 0.0, 3.0, 4.0], dtype=np.float64),
            (4.0, False, False),
        ),
        # Empty directed graph with n > 0, nnz == 0 (early empty-result path).
        (
            np.array([0, 0, 0, 0], dtype=np.int64),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            np.array([0, 0, 0, 0], dtype=np.int64),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
            (0.0, True, False),
        ),
        # Empty directed graph with n == 0, nnz == 0 (early empty-result path).
        (
            np.array([0], dtype=np.int64),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float64),
            np.array([0], dtype=np.int64),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            (0.0, True, False),
        ),
        # Self-loop-only directed graph (n > 0, nnz > 0, out_nnz == 0 after stage 1).
        (
            np.array([0, 1, 2], dtype=np.int64),
            np.array([0, 1], dtype=np.int32),
            np.array([1.0, 2.0], dtype=np.float32),
            np.array([0, 0, 0], dtype=np.int64),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
            (0.0, True, False),
        ),
    ]
    with cp.cuda.using_allocator(pool.malloc):
        try:
            for ip_h, ix_h, dat_h, exp_ip, exp_ix, exp_out, exp_in, exp_meta in cases:
                with s_prep:
                    ip_d = cp.asarray(ip_h)
                    ix_d = cp.asarray(ix_h)
                    dat_d = cp.asarray(dat_h)
                s_prep.synchronize()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    with s_other:
                        res_exec = _leiden._ld.symmetrize_directed(
                            ip_d, indices=ix_d, data=dat_d, use_weights=True, stream=s_exec.ptr
                        )
                        assert cp.cuda.get_current_stream().ptr == s_other.ptr
                assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
                s_exec.synchronize()
                assert_sym_result(
                    res_exec, exp_ip=exp_ip, exp_ix=exp_ix, exp_out=exp_out, exp_in=exp_in, exp_meta=exp_meta
                )
                # Also verify stream=0 (legacy NULL stream) while s_other is current.
                with warnings.catch_warnings(record=True) as caught_null:
                    warnings.simplefilter("always")
                    with s_other:
                        res_null = _leiden._ld.symmetrize_directed(
                            ip_d, indices=ix_d, data=dat_d, use_weights=True, stream=0
                        )
                        assert cp.cuda.get_current_stream().ptr == s_other.ptr
                assert not [w for w in caught_null if issubclass(w.category, DeprecationWarning)]
                cp.cuda.Stream.null.synchronize()
                assert_sym_result(
                    res_null, exp_ip=exp_ip, exp_ix=exp_ix, exp_out=exp_out, exp_in=exp_in, exp_meta=exp_meta
                )
                del res_exec, res_null, ip_d, ix_d, dat_d
            s_prep.synchronize()
            s_exec.synchronize()
            s_other.synchronize()
            cp.cuda.Stream.null.synchronize()
        finally:
            pool.free_all_blocks()


@needs_native
def test_leiden_memory_async_pool_and_explicit_stream(adata_neighbors, monkeypatch):
    """rsc.tl.leiden and _ld.leiden under MemoryAsyncPool satisfy 256-byte arena alignment and parity."""
    ref = rsc.tl.leiden(adata_neighbors, out=True)
    orig_alloc = _leiden._ArenaBlocks.alloc
    alloc_ptrs = []

    def spy_alloc(self, nbytes, device):
        ptr = orig_alloc(self, nbytes, device)
        alloc_ptrs.append(ptr)
        return ptr

    monkeypatch.setattr(_leiden._ArenaBlocks, "alloc", spy_alloc)

    pool = cp.cuda.MemoryAsyncPool()
    with cp.cuda.using_allocator(pool.malloc):
        try:
            got = rsc.tl.leiden(adata_neighbors, out=True)
            pd.testing.assert_extension_array_equal(got, ref)
            assert len(alloc_ptrs) > 0
            assert all(ptr % 256 == 0 for ptr in alloc_ptrs)

            # Direct _ld.leiden on an explicit nonblocking stream while another stream is current.
            a = _graph("pbmc68k")
            s_prep = cp.cuda.Stream(non_blocking=True)
            s_exec = cp.cuda.Stream(non_blocking=True)
            s_other = cp.cuda.Stream(non_blocking=True)
            with s_prep:
                ip_d = cp.asarray(a.indptr)
                ix_d = cp.asarray(a.indices)
                dat_d = cp.asarray(a.data)
            s_prep.synchronize()
            info = _leiden._ld.ingest_check(ip_d, indices=ix_d, data=dat_d, use_weights=True, stream=s_exec.ptr)
            req = _leiden._ld.leiden(
                ip_d,
                indices=ix_d,
                data=dat_d,
                use_weights=True,
                check=info,
                resolutions=[1.0],
                seeds=[0],
                n_iterations=2,
                stream=s_exec.ptr,
            )["required_bytes"]
            with s_exec:
                ws = cp.empty(req, dtype=cp.uint8)
            s_exec.synchronize()
            labels = np.empty((1, a.shape[0]), dtype=np.int32)
            alloc_ptrs.clear()
            with _leiden._ArenaBlocks() as arena, s_other:
                out = _leiden._ld.leiden(
                    ip_d,
                    indices=ix_d,
                    data=dat_d,
                    use_weights=True,
                    check=info,
                    workspace=ws,
                    labels_out=labels,
                    resolutions=[1.0],
                    seeds=[0],
                    n_iterations=2,
                    stream=s_exec.ptr,
                    arena_alloc=arena.alloc,
                    arena_free=arena.free,
                )
                assert cp.cuda.get_current_stream().ptr == s_other.ptr
                assert out["status"] == "ok"
            s_exec.synchronize()
            s_other.synchronize()
            assert len(alloc_ptrs) > 0
            assert all(ptr % 256 == 0 for ptr in alloc_ptrs)
            expected = native(a, [1.0], seed=0)[0]
            np.testing.assert_array_equal(labels[0], expected.membership)
            del ws, ip_d, ix_d, dat_d
            s_prep.synchronize()
            s_exec.synchronize()
            s_other.synchronize()
        finally:
            pool.free_all_blocks()


@needs_native
def test_concurrent_same_device_streams():
    """Concurrent native Leiden calls on separate non-default streams on one GPU
    lease exclusive pinned readback buffers and match single-threaded results."""
    device_id = cp.cuda.Device().id
    graphs = [_graph("pbmc3k"), _graph("sbm"), _graph("pbmc68k"), _graph("rings")]
    resolutions = [0.5, 1.0, 2.0]
    expected = [native(g, resolutions, seed=i) for i, g in enumerate(graphs)]
    n_threads = len(graphs)
    barrier = Barrier(n_threads)

    def worker(idx: int):
        with cp.cuda.Device(device_id), cp.cuda.Stream(non_blocking=True):
            barrier.wait(timeout=10)
            results = []
            for _ in range(3):
                results.append(native(graphs[idx], resolutions, seed=idx))
            return results

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        futures = [pool.submit(worker, i) for i in range(n_threads)]
        for i, fut in enumerate(futures):
            for run in fut.result(timeout=60):
                assert_same(run, expected[i])


# ---------- quality ----------


@needs_native
def test_quality_pbmc3k():
    """pbmc3k seeds 0-4: mean Q at least NetworKit's ParallelLeiden mean at
    gamma = 0.5 / 1 / 2, and 7-9 clusters at gamma = 1."""
    a = _graph("pbmc3k")
    q = {0.5: [], 1.0: [], 2.0: []}
    for seed in range(5):
        for g, part in zip(q, native(a, list(q), seed), strict=True):
            q[g].append(part.modularity)
            if g == 1.0:
                assert 7 <= part.n_clusters <= 9
    assert np.mean(q[0.5]) >= 0.8027
    assert np.mean(q[1.0]) >= 0.6583
    assert np.mean(q[2.0]) >= 0.5228


@needs_native
def test_recovers_planted_communities():
    """Every clique of a ring of cliques, and every SBM block, is one cluster
    (at gamma = 2: gamma = 1 merges neighbouring cliques, the resolution limit)."""
    for name, size in (("rings", 5), ("sbm", 20)):
        labels = native(_graph(name), 2.0)[0].membership
        blocks = labels.reshape(-1, size)
        assert (blocks == blocks[:, :1]).all()
        assert len(np.unique(blocks[:, 0])) == blocks.shape[0]


# ---------- the legacy cuGraph flavor ----------


def test_cugraph_arguments(adata_neighbors, monkeypatch):
    import cugraph

    seen = []
    original = cugraph.leiden

    def spy(g, **kwargs):
        seen.append(kwargs)
        return original(g, **kwargs)

    monkeypatch.setattr(cugraph, "leiden", spy)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        rsc.tl.leiden(adata_neighbors, flavor="cugraph", n_iterations=50)
    # ignored silently (the old rsc default 100 is often passed explicitly);
    # params also record what cuGraph ran
    assert not [w for w in record if "n_iterations" in str(w.message)]
    assert adata_neighbors.uns["leiden"]["params"]["n_iterations"] == 50
    assert adata_neighbors.uns["leiden"]["params"]["max_iter"] == 100
    rsc.tl.leiden(adata_neighbors, flavor="cugraph", theta=0.5, max_iter=7)
    assert adata_neighbors.uns["leiden"]["params"]["max_iter"] == 7
    rsc.tl.leiden(adata_neighbors, flavor="cugraph", resolution=[0.5, 1.0], rng=3)
    # n_iterations is not forwarded: cuGraph's max_iter counts levels and
    # returns the refined partition when hit
    assert seen[0]["max_iter"] == 100
    assert seen[0]["theta"] == 1.0
    assert seen[0]["random_state"] == 0
    assert seen[1]["max_iter"] == 7
    assert seen[1]["theta"] == 0.5
    rng = np.random.default_rng(3)
    assert [s["random_state"] for s in seen[2:]] == [int(rng.integers(0, 2**32)) for _ in range(2)]


@pytest.mark.parametrize("error", [MemoryError("std::bad_alloc"), RuntimeError("... out_of_memory ...")])
def test_cugraph_out_of_memory_retry(adata_neighbors, monkeypatch, error):
    import rmm

    original, calls = _leiden._cugraph_groups, []

    def fail_once(*args, **kwargs):
        calls.append((type(rmm.mr.get_current_device_resource()), cp.cuda.get_allocator(), kwargs["seeds"]))
        if len(calls) == 1:
            raise error
        return original(*args, **kwargs)

    monkeypatch.setattr(_leiden, "_cugraph_groups", fail_once)
    with pytest.warns(UserWarning, match="managed memory"):
        rsc.tl.leiden(adata_neighbors, flavor="cugraph")
    # the retry runs in managed memory, CuPy's allocations too, with the same
    # seeds (cuGraph's labels are not reproducible), then both are restored
    (resource, allocator, seeds), (retry_resource, retry_allocator, retry_seeds) = calls
    assert retry_resource is rmm.mr.ManagedMemoryResource
    assert retry_allocator is rmm.allocators.cupy.rmm_cupy_allocator
    assert retry_seeds == seeds
    assert type(rmm.mr.get_current_device_resource()) is resource
    assert cp.cuda.get_allocator() is allocator
    assert "leiden" in adata_neighbors.obs
    # other errors are not retried
    calls.clear()
    monkeypatch.setattr(_leiden, "_cugraph_groups", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        rsc.tl.leiden(adata_neighbors, flavor="cugraph")


def test_cugraph_helpers():
    groups = np.array([5, 5, 3, 3, 9, 7, 7, 7])
    codes, n_clusters = _leiden._size_ordered_codes(groups)
    assert n_clusters == 4
    np.testing.assert_array_equal(codes, [1, 1, 2, 2, 3, 0, 0, 0])
    assert codes.dtype == np.int32
    # missing vertices get their own groups
    frame = pd.DataFrame({"vertex": [4, 0, 2], "partition": [1, 1, 0]})
    groups = _leiden._vertex_groups(frame, 6)
    assert groups[[0, 2, 4]].tolist() == [1, 0, 1]
    assert len({groups[1], groups[3], groups[5], 0, 1}) == 5


def _cpm_dense_quality(adj, labels: np.ndarray, gamma: float) -> float:
    mat = adj.toarray().astype(np.float64) if sparse.issparse(adj) else np.asarray(adj, dtype=np.float64)
    np.fill_diagonal(mat, 0.0)
    labels = np.asarray(labels, dtype=np.int64)
    same = labels[:, None] == labels[None, :]
    observed = float(mat[same].sum())
    counts = np.bincount(labels).astype(np.float64)
    possible = float(np.sum(counts * (counts - 1.0)))
    return 0.5 * (observed - gamma * possible)


@needs_native
@pytest.mark.parametrize("n_iterations", [1, 2, -1])
def test_leiden_cpm_star_preserves_singleton_quality(n_iterations):
    leaves = np.arange(1, 501)
    star = sparse.csr_matrix((np.ones(leaves.size), (leaves, np.zeros_like(leaves))), shape=(501, 501))
    graph = (star + star.T).tocsr()
    adata = AnnData(shape=(501, 0), obsp={"g": graph})
    rsc.tl.leiden(adata, use="obsp.g", resolution=0.25, objective_function="cpm", n_iterations=n_iterations, rng=0)

    labels = adata.obs["leiden"].cat.codes.to_numpy()
    score = _cpm_dense_quality(graph, labels, 0.25)
    assert score >= 0.0  # Starting from singletons gives zero CPM quality.
    assert adata.uns["leiden"]["modularity"] == score


@needs_native
@pytest.mark.parametrize("warm_start", [False, True])
def test_leiden_cpm_near_threshold_uses_input_weights(warm_start):
    # Rounding edge weights while flooring the penalty would make every
    # pair appear profitable even though only the first pair improves CPM.
    n = 2**16
    gamma = 0.9
    weights = np.full(n, gamma - 2**-34)
    weights[:2] = gamma + 1e-6
    ids = np.arange(n, dtype=np.int32)
    graph = sparse.csr_matrix((weights, ids ^ 1, np.arange(n + 1)), shape=(n, n))
    adata = AnnData(shape=(n, 0), obsp={"g": graph})
    if warm_start:
        ids[1] = ids[0]  # The first edge alone is profitable.
    rsc.tl.leiden(
        adata,
        use="obsp.g",
        resolution=gamma,
        objective_function="cpm",
        initial_membership=ids if warm_start else None,
        rng=0,
    )
    labels = adata.obs["leiden"].cat.codes.to_numpy()
    joined = labels[::2] == labels[1::2]
    assert joined[0] and joined.sum() == 1
    assert adata.uns["leiden"]["modularity"] == pytest.approx(weights[0] - gamma, abs=1e-15)


@needs_native
@pytest.mark.parametrize("use_weights", [True, False])
def test_leiden_cpm_missing_pair_and_ignored_entries(use_weights):
    # The path has two edges, one stored zero pair, and three self-loops.
    data = np.array([4.0, 2.0, 0.0, 2.0, 4.0, 3.0, 0.0, 3.0, 4.0])
    graph = sparse.csr_matrix((data, np.tile(np.arange(3), 3), np.arange(0, 10, 3)), shape=(3, 3))
    adata = AnnData(shape=(3, 0), obsp={"g": graph})
    rsc.tl.leiden(adata, use="obsp.g", resolution=0.25, objective_function="cpm", use_weights=use_weights, rng=0)
    assert adata.obs["leiden"].nunique() == 1
    assert adata.uns["leiden"]["modularity"] == (5.0 if use_weights else 2.0) - 0.25 * 3


@needs_native
@pytest.mark.parametrize("self_loops", [False, True])
def test_leiden_cpm_zero_resolution_total_weight(self_loops):
    # With no ignored entries, direct summation should agree with the
    # upper-triangle path even when doubling an edge would overflow float32.
    w = np.finfo(np.float32).max
    graph = sparse.csr_matrix(([w, w, w / 2, w / 2], ([0, 1, 2, 3], [1, 0, 3, 2])), shape=(4, 4), dtype=np.float32)
    if self_loops:
        graph.setdiag(w)
    for a in (graph, cpx_sparse.csr_matrix(graph)):
        part = native(a, 0.0, objective_function="cpm")[0]
        assert part.modularity == float(w) * 1.5
        assert part.n_clusters == 2


@needs_native
@pytest.mark.parametrize("use_weights", [True, False])
def test_leiden_cpm_tiled_hubs(use_weights):
    # Two high-degree rows overlap a tile. The leaf edge also contributes
    # to the ordinary row reduction. All vertices are in one community.
    n = 5002
    leaves = np.arange(2, n)
    row = np.repeat([0, 1], leaves.size)
    data = np.repeat([0.75, 1.5], leaves.size)
    links = sparse.csr_matrix((data, (row, np.tile(leaves, 2))), shape=(n, n))
    links += sparse.csr_matrix(([0.5], ([2], [3])), shape=(n, n))
    graph = (links + links.T).tocsr()
    gamma = 2.0**-16
    observed = links.sum() if use_weights else links.nnz
    expected = observed - gamma * (n * (n - 1) // 2)
    for a in (graph, cpx_sparse.csr_matrix(graph)):
        part = native(
            a, gamma, initial_membership=np.zeros(n, dtype=np.int32), use_weights=use_weights, objective_function="cpm"
        )[0]
        assert part.n_clusters == 1
        assert part.modularity == expected


@needs_native
def test_leiden_cpm_finite_quality_at_float64_limit():
    # Rounding each edge up by one ulp would overflow the total.
    limit = np.finfo(float).max
    graph = sparse.csr_matrix((np.full(64, limit / 32), np.arange(64) ^ 1, np.arange(65)), shape=(64, 64))
    adata = AnnData(shape=(64, 0), obsp={"g": graph})
    rsc.tl.leiden(adata, use="obsp.g", resolution=0.0, objective_function="cpm", rng=0)
    assert adata.uns["leiden"]["modularity"] == limit


@needs_native
def test_leiden_cpm_rejects_unrepresentable_quality():
    # Canonical, symmetric weights require no rescaling during input preparation.
    edge = sparse.csr_matrix([[0.0, 1e308], [1e308, 0.0]])
    adata = AnnData(shape=(4, 0), obsp={"g": sparse.block_diag([edge, edge], format="csr")})
    with pytest.raises(ValueError, match="CPM quality exceeds float64 range"):
        rsc.tl.leiden(adata, use="obsp.g", resolution=1.0, objective_function="cpm", rng=0)
    assert "leiden" not in adata.obs
    assert "leiden" not in adata.uns


def test_leiden_cpm_exact_quality_and_resolution_sweep():
    # Two dense 6-node cliques (edge weight 1.0) connected by a weak bridge (0.05).
    n = 12
    mat = np.zeros((n, n), dtype=np.float64)
    for block in (range(0, 6), range(6, 12)):
        for i in block:
            for j in block:
                if i != j:
                    mat[i, j] = 1.0
    mat[0, 6] = mat[6, 0] = 0.05
    csr = sparse.csr_matrix(mat)
    adata = AnnData(shape=(n, 0), obsp={"connectivities": csr})

    # gamma=0 merges connected component; gamma=0.5 splits into the two cliques;
    # gamma=1.5 > wmax splits every vertex into its own singleton.
    resolutions = [0.0, 0.5, 1.5]
    rsc.tl.leiden(
        adata, flavor="rsc", use="obsp.connectivities", resolution=resolutions, objective_function="cpm", rng=0
    )
    assert adata.uns["leiden"]["params"]["objective_function"] == "cpm"
    scores = adata.uns["leiden"]["modularity"]
    assert len(scores) == len(resolutions)

    codes_0 = adata.obs["leiden_0.0"].cat.codes.to_numpy()
    codes_mid = adata.obs["leiden_0.5"].cat.codes.to_numpy()
    codes_hi = adata.obs["leiden_1.5"].cat.codes.to_numpy()

    assert len(np.unique(codes_0)) == 1
    assert len(np.unique(codes_mid)) == 2
    assert len(np.unique(codes_mid[:6])) == 1
    assert len(np.unique(codes_mid[6:])) == 1
    assert codes_mid[0] != codes_mid[6]
    assert len(np.unique(codes_hi)) == n
    assert scores[2] == 0.0

    for codes, gamma, q in zip((codes_0, codes_mid, codes_hi), resolutions, scores, strict=True):
        assert q == pytest.approx(_cpm_dense_quality(csr, codes, gamma), rel=1e-11, abs=1e-11)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_leiden_cpm_host_gpu_bitwise_determinism(dtype):
    rng = np.random.default_rng(17)
    n = 48
    mat = np.zeros((n, n), dtype=dtype)
    for b in range(4):
        sl = slice(b * 12, (b + 1) * 12)
        sub = rng.uniform(0.6, 1.0, size=(12, 12)).astype(dtype)
        sub = 0.5 * (sub + sub.T)
        np.fill_diagonal(sub, 0.0)
        mat[sl, sl] = sub
    for i in range(0, n - 12, 12):
        mat[i, i + 12] = mat[i + 12, i] = dtype(0.05)
    csr_cpu = sparse.csr_matrix(mat)
    csr_gpu = cpx_sparse.csr_matrix(csr_cpu)

    a_cpu = AnnData(shape=(n, 0), obsp={"g": csr_cpu})
    a_gpu = AnnData(shape=(n, 0), obsp={"g": csr_gpu})
    rsc.tl.leiden(a_cpu, flavor="rsc", use="obsp.g", resolution=0.3, objective_function="cpm", n_iterations=-1, rng=7)
    rsc.tl.leiden(a_gpu, flavor="rsc", use="obsp.g", resolution=0.3, objective_function="cpm", n_iterations=-1, rng=7)
    pd.testing.assert_series_equal(a_cpu.obs["leiden"], a_gpu.obs["leiden"])
    assert float.hex(a_cpu.uns["leiden"]["modularity"]) == float.hex(a_gpu.uns["leiden"]["modularity"])
    codes = a_cpu.obs["leiden"].cat.codes.to_numpy()
    assert a_cpu.uns["leiden"]["modularity"] == pytest.approx(_cpm_dense_quality(csr_cpu, codes, 0.3), rel=1e-6)


def test_leiden_cpm_unweighted_init_restrict_and_empty():
    n = 8
    mat = np.zeros((n, n), dtype=np.float32)
    for b in (range(0, 4), range(4, 8)):
        for i in b:
            for j in b:
                if i != j:
                    mat[i, j] = 5.0
    mat[0, 4] = mat[4, 0] = 5.0
    csr = sparse.csr_matrix(mat)
    adata = AnnData(shape=(n, 0), obsp={"connectivities": csr})

    # Unweighted: all edges have weight 1.0, so gamma=0.5 splits the two cliques.
    rsc.tl.leiden(
        adata,
        flavor="rsc",
        use="obsp.connectivities",
        resolution=0.5,
        use_weights=False,
        objective_function="cpm",
        initial_membership=np.zeros(n, dtype=np.int32),
        rng=0,
    )
    codes = adata.obs["leiden"].cat.codes.to_numpy()
    assert len(np.unique(codes)) == 2
    unit_csr = csr.copy()
    unit_csr.data[:] = 1.0
    assert adata.uns["leiden"]["modularity"] == pytest.approx(_cpm_dense_quality(unit_csr, codes, 0.5), rel=1e-12)

    # out=True works with objective_function="cpm"
    out_cat = rsc.tl.leiden(
        adata,
        flavor="rsc",
        use="obsp.connectivities",
        resolution=0.5,
        use_weights=False,
        objective_function="cpm",
        out=True,
        rng=0,
    )
    assert len(out_cat.categories) == 2

    # Empty graph returns singletons with quality 0.0
    empty = AnnData(shape=(5, 0), obsp={"connectivities": sparse.csr_matrix((5, 5), dtype=np.float32)})
    rsc.tl.leiden(empty, flavor="rsc", use="obsp.connectivities", resolution=0.5, objective_function="cpm", rng=0)
    assert empty.obs["leiden"].nunique() == 5
    assert empty.uns["leiden"]["modularity"] == 0.0


@needs_native
@pytest.mark.parametrize("sweep", [True, False])
def test_fraction_resolution_serializable(tmp_path, sweep):
    graph = _graph("rings")
    adata = AnnData(shape=(graph.shape[0], 0), obsp={"g": graph})
    resolution = [Fraction(1, 3), Fraction(1, 2)] if sweep else Fraction(1, 2)
    rsc.tl.leiden(adata, use="obsp.g", resolution=resolution)
    expected = [1 / 3, 0.5] if sweep else 0.5
    assert adata.uns["leiden"]["params"]["resolution"] == expected
    assert list(adata.obs) == ([f"leiden_{1 / 3}", "leiden_0.5"] if sweep else ["leiden"])
    adata.write_h5ad(tmp_path / "out.h5ad")


def test_fraction_resolution_validation():
    with pytest.raises(ValueError, match="finite"):
        _leiden._validate_resolutions(2**20 + Fraction(1, 2**50))
    with pytest.raises(ValueError, match="underflow"):
        _leiden._validate_resolutions(Fraction(1, 10**330))
    with pytest.raises(ValueError, match="repeat"):
        _leiden._validate_resolutions([Fraction(1, 2), 0.5])


@pytest.mark.parametrize("directed", ["False", [False], {"g": False}])
def test_single_graph_rejects_non_boolean_direction(directed):
    with pytest.raises(ValueError, match="directed"):
        rsc.tl.leiden(AnnData(shape=(2, 0)), directed=directed)

from __future__ import annotations

import _warnings
import contextlib
import gc
import os
import subprocess
import sys
import time
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock
from types import SimpleNamespace

import cupy as cp
import numpy as np
import pandas as pd
import pytest
import rmm
from anndata import AnnData
from cupyx.scipy import sparse as cpx_sparse
from natsort import natsorted
from rmm.allocators.cupy import rmm_cupy_allocator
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
    elif name == "hubs":  # 32 hubs (rows 0-31) linked to all other cells, plus a random 10-neighbour chain
        n, rng = 2000, np.random.default_rng(0)
        order = rng.permutation(n)
        rows = np.concatenate([*(order[:-d] for d in range(1, 11)), np.repeat(np.arange(32), n - 32)])
        cols = np.concatenate([*(order[d:] for d in range(1, 11)), np.tile(np.arange(32, n), 32)])
        a = sparse.coo_matrix((rng.uniform(0.5, 1.0, rows.size), (rows, cols)), shape=(n, n))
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


def _fp64_modularity(adjacency, labels, resolution, *, use_weights=True):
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
    return inner / two_m - resolution * ((volumes / two_m) ** 2).sum()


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
    aligned_graph, aligned_info, _ = _leiden._ingest(a, use_weights=True, host_input=True)
    assert aligned_info["nnz_counted"] == 2
    assert aligned_graph.indptr is a.indptr
    assert aligned_graph.indices is a.indices
    assert aligned_graph.data is a.data

    weights = np.ndarray(2, dtype=np.float64, buffer=bytearray(17), offset=1)
    weights[:] = 1.0
    a.data = weights
    a.indices = misaligned_host(np.array([1, 0], dtype=np.int32))
    a.indptr = misaligned_host(np.array([0, 1, 2], dtype=np.int32))
    graph, info, _ = _leiden._ingest(a, use_weights=True, host_input=True)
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
    with pytest.raises(NotImplementedError, match="objective_function='modularity'"):
        rsc.tl.leiden(adata_neighbors, flavor=flavor, objective_function="CPM")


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
        (BOTH, {"directed": True}, ValueError, r"Cannot use flavor=.*directed"),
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
    expected = native(plain, [0.5, 1.0, 2.0])
    assert_same(native(padded, [0.5, 1.0, 2.0]), expected)
    monkeypatch.setattr(_leiden, "_N_PARTITIONS", 2)
    assert_same(native(padded, [0.5, 1.0, 2.0]), expected)
    run = _leiden._ld.leiden_mg

    def low_memory(*args, **kwargs):
        kwargs["low_memory"] = True
        return run(*args, **kwargs)

    monkeypatch.setattr(_leiden._ld, "leiden_mg", low_memory)
    assert_same(native(padded, 1.0), [expected[1]])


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
@pytest.mark.parametrize("n_iterations", [1, 2, -1])
@pytest.mark.parametrize("n", [501, 65537], ids=["replicas", "single"])
def test_implicit_singletons_monotonicity(n_iterations, n):
    """Parallel moves into the hub must not lose against the implicit start."""
    leaves = np.arange(1, 501)
    star = sparse.csr_matrix((np.ones(leaves.size), (leaves, np.zeros_like(leaves))), shape=(n, n))
    adj = (star + star.T).tocsr()
    adata = AnnData(shape=(n, 0), obsp={"g": adj})
    rsc.tl.leiden(adata, use="obsp.g", resolution=1.99, n_iterations=n_iterations, rng=0)
    labels = adata.obs["leiden"].cat.codes.to_numpy()
    q = _fp64_modularity(adj, labels, 1.99)
    assert q >= _fp64_modularity(adj, np.arange(n), 1.99) - 1e-12
    assert adata.uns["leiden"]["modularity"] == pytest.approx(q, abs=1e-12)


@needs_native
def test_zero_resolution_positive_bridge():
    """A positive bridge joins the two halves even if both scores round to 1."""
    adj = sparse.diags([1.0, 1e-18, 1.0], offsets=1, shape=(4, 4), format="csr")
    adj = (adj + adj.T).tocsr()
    part = native(adj, 0.0, initial_membership=[0, 0, 1, 1], n_iterations=-1)[0]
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
@pytest.mark.parametrize("n_parts", [None, 3])
def test_arena_blocks(monkeypatch, request, n_parts):
    """The coarser levels live in blocks of the current allocator, freed as
    they end; an error in an allocation (MemoryError, Ctrl-C) reaches the
    caller unchanged, after the call's stream has finished, and a
    kept traceback holds no device memory."""
    a, sizes, made, freed = _graph("pbmc68k"), [], [], []
    if n_parts is not None:
        monkeypatch.setattr(_leiden, "_MAX_REPLICAS", 1)
    expected = native(a, [0.5, 1.0])
    monkeypatch.setattr(_leiden, "_N_PARTITIONS", n_parts)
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
        if n_parts is None:
            assert queued[0].done
        assert pool.used_bytes() == 0, info
    monkeypatch.setattr(_leiden._ArenaBlocks, "alloc", tracked)
    assert_same(native(a, [0.5, 1.0]), expected)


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


# ---------- multi-GPU: row partitions & distributed coarsening ----------


@pytest.fixture
def partitions(monkeypatch):
    """Sets the number of row partitions (round-robin over the GPUs, so several share
    one; None: one); no replicas, so the small fixtures split."""
    monkeypatch.setattr(_leiden, "_MAX_REPLICAS", 1)

    def use(n_parts):
        monkeypatch.setattr(_leiden, "_N_PARTITIONS", n_parts)

    return use


class _SpyLd:
    """The native module, recording the status, root GPU, backend, max_slabs and max_recv_bytes of every `leiden_mg` run."""

    def __init__(self, module):
        self.module = module
        self.runs, self.roots, self.backends, self.max_slabs, self.max_recv_bytes = [], [], [], [], []

    def __getattr__(self, name):
        return getattr(self.module, name)

    def leiden_mg(self, *args, **kwargs):
        out = self.module.leiden_mg(*args, **kwargs)
        if kwargs["workspaces"]:  # a run, not a sizing call
            self.runs.append(out["status"])
            self.roots.append(kwargs["devices"][0])
            self.backends.append(out["backend"])
            self.max_slabs.append(out["max_slabs"])
            self.max_recv_bytes.append(out["max_recv_bytes"])
        return out


@needs_native
@pytest.mark.parametrize("name", ["pbmc3k", "pairs", "star", "components"])
def test_partitions_bitwise(partitions, name):
    """2, 3 and 4 partitions (pairs: some empty; star: a hub; components:
    isolated cells) give the bits of one, also with n_iterations=-1."""
    a = _graph(name)
    for n_iterations in (2, -1):
        partitions(None)
        expected = native(a, [0.5, 1.0, 2.0], n_iterations=n_iterations)
        for n_parts in (2, 3, 4):
            partitions(n_parts)
            assert_same(native(a, [0.5, 1.0, 2.0], n_iterations=n_iterations), expected)


@needs_native
@pytest.mark.parametrize("n_iterations", [1, 2, -1])
def test_partitions_singleton_baseline(partitions, n_iterations):
    """Simultaneous moves into the hub can lower Q below the singleton start."""
    leaves = np.arange(1, 501)
    a = sparse.csr_matrix((np.ones(500), (leaves, np.zeros_like(leaves))), shape=(501, 501))
    a = a + a.T
    partitions(2)
    result = native(a, 1.99, seed=0, n_iterations=n_iterations)[0]
    assert result.modularity >= _fp64_modularity(a, np.arange(501), 1.99) - 1e-12
    assert result.modularity == pytest.approx(_fp64_modularity(a, result.membership, 1.99), abs=1e-12)


@needs_native
def test_partitions_keep_best_connected_partition(partitions):
    """Preserve both the connected warm start and a better first iteration."""
    n = 98
    a = sparse.csr_matrix(([2.0, 3.0, 2.0], ([0, 1, 65], [65, 65, 97])), shape=(n, n))
    a = a + a.T
    start = np.arange(n, dtype=np.int32)
    start[65] = 1
    baseline = _fp64_modularity(a, start, 1.3)
    # Disconnected cells sharing a label must be split before scoring.
    start[97] = 0
    partitions(2)
    for n_iterations in (1, 2, -1):
        result = native(a, 1.3, seed=15, n_iterations=n_iterations, initial_membership=start)[0]
        assert result.modularity >= baseline - 1e-12
        assert result.modularity == pytest.approx(_fp64_modularity(a, result.membership, 1.3), abs=1e-12)
        assert _disconnected(a, result.membership) == 0
        baseline = result.modularity


@needs_native
def test_partitions_zero_resolution_bridge(partitions):
    """An edge below the precision of the rounded total still connects components."""
    a = sparse.csr_matrix(([1.0, 1e-18, 1.0], ([0, 1, 65], [1, 65, 66])), shape=(67, 67))
    a = a + a.T
    partitions(2)
    start = np.arange(67, dtype=np.int32)
    start[1], start[66] = 0, 65
    result = native(a, 0.0, n_iterations=-1, initial_membership=start)[0]
    assert result.modularity == 1.0
    assert result.n_clusters == 64
    assert np.all(result.membership[[0, 1, 65, 66]] == 0)


@needs_native
def test_partition_failed_upload_releases_shards(monkeypatch):
    """A failed parallel upload must not retain arrays into the next root attempt."""

    # Distinct dict keys allow two upload workers on one physical GPU.
    class LogicalDevice(int):
        def __new__(cls, uid):
            obj = super().__new__(cls, 0)
            obj.uid = uid
            return obj

        def __eq__(self, other):
            return self.uid == getattr(other, "uid", -1)

        def __hash__(self):
            return self.uid

    devs = [LogicalDevice(0), LogicalDevice(1)]
    a = sparse.diags([1.0, 1.0], [-1, 1], shape=(128, 128), format="csr")
    ingest = _leiden._ld.ingest_check
    split = _leiden._split_rows
    refs, alive_at_start = [], []

    def fail_second(ip, **kwargs):
        if kwargs["row_offset"]:
            msg = "simulated OOM"
            raise MemoryError(msg)
        refs.extend(weakref.ref(x) for x in (ip, kwargs["indices"], kwargs["data"]))
        return ingest(ip, **kwargs)

    def track_retry(*args, **kwargs):
        alive_at_start.append(sum(ref() is not None for ref in refs))
        return split(*args, **kwargs)

    monkeypatch.setattr(_leiden, "_MAX_REPLICAS", 1)
    monkeypatch.setattr(_leiden, "_resolve_leiden_devices", lambda **kwargs: (devs, False))
    monkeypatch.setattr(_leiden, "_exceeds_single_gpu_vram", lambda *args: True)
    monkeypatch.setattr(_leiden._ld, "ingest_check", fail_second)
    monkeypatch.setattr(_leiden, "_split_rows", track_retry)
    enabled = gc.isenabled()
    gc.disable()  # the retry cannot rely on cyclic garbage collection
    try:
        with pytest.raises(MemoryError, match="simulated OOM"):
            native(a, 1.0, multi_gpu=True)
    finally:
        if enabled:
            gc.enable()
    assert len(refs) == 6
    assert alive_at_start == [0, 0]


@needs_native
def test_partition_idle_cache_bounded_across_device_tuples(partitions):
    """Distinct partition counts on one GPU exercise distinct native pool keys."""
    ld = _leiden._ld
    a = sparse.diags([1.0, 1.0], [-1, 1], shape=(128, 128), format="csr")
    ld.clear_mg_cache()
    try:
        for n_parts in (2, 3, 4, 5, 6, 7, 2):
            partitions(n_parts)
            native(a, 1.0, n_iterations=1, multi_gpu=[0])
            assert 0 < ld._test_mg_cache_size() <= 4
    finally:
        ld.clear_mg_cache()
    assert ld._test_mg_cache_size() == 0


@needs_native
def test_partitions_distributed_multilevel(partitions, monkeypatch):
    """Multi-level distributed coarsening (handoff_edges=0 keeps every coarse level distributed)
    gives the exact bits of one GPU across 2 and 3 partitions."""
    a = _graph("pbmc68k")
    partitions(None)
    expected = native(a, [0.5, 1.0, 2.0], n_iterations=-1)
    run = _leiden._ld.leiden_mg

    def force_dist(*args, **kwargs):
        kwargs["handoff_edges"] = 0
        return run(*args, **kwargs)

    monkeypatch.setattr(_leiden._ld, "leiden_mg", force_dist)
    for n_parts in (2, 3):
        partitions(n_parts)
        assert_same(native(a, [0.5, 1.0, 2.0], n_iterations=-1), expected)


@needs_native
def test_partitions_options(partitions, monkeypatch):
    """2, 3 and 4 partitions with use_weights=False (n_iterations=-1),
    initial_membership (n_iterations=1), a re-quantisation (gamma = 20),
    device input (CSR and CSC), and the exchange through the host (no peer
    copies, also between partitions on one GPU)."""
    a = _graph("pbmc68k")
    start = native(a, 1.0, seed=1)[0].membership
    cases = [
        ({"use_weights": False, "n_iterations": -1}, a),
        ({"initial_membership": start, "n_iterations": 1}, a),
        ({}, cpx_sparse.csr_matrix(a)),
        ({}, cpx_sparse.csc_matrix(a)),
    ]
    for kwargs, adjacency in cases:
        partitions(None)
        expected = native(adjacency, [0.5, 20.0], **kwargs)
        for n_parts in (2, 3, 4):
            partitions(n_parts)
            assert_same(native(adjacency, [0.5, 20.0], **kwargs), expected)
    monkeypatch.setattr(_leiden, "_peer_copies_work", lambda devices: False)
    monkeypatch.setenv("RSC_LEIDEN_MG_BACKEND", "host")
    assert_same(native(a, [0.5, 20.0]), expected)


@needs_native
def test_partitions_empty(partitions, monkeypatch):
    """Empty and small partitions merge their share of the coarse rows: a
    32-row block of hubs (the default split leaves partition 1 empty) and
    forced bounds (also the first partition empty) run once, with the bits of
    one partition."""
    spy = _SpyLd(_leiden._ld)
    monkeypatch.setattr(_leiden, "_ld", spy)
    a = _graph("hubs")
    assert _leiden._row_bounds(a.indptr.astype(np.int64), 6)[:3] == [0, 32, 32]
    b = _graph("pbmc3k")
    n = b.shape[0]
    forced = ([0, 64, 64, 1024, n], [0, 1312, 1344, n], [0, 1312, n, n, n], [0, 0, 0, 32, n])
    for adjacency, splits in ((a, [None]), (b, forced)):
        partitions(None)
        expected = native(adjacency, [0.5, 1.0])
        for bounds in splits:
            if bounds is None:
                partitions(6)
            else:
                monkeypatch.setattr(_leiden, "_row_bounds", lambda indptr, n_parts, bounds=bounds: bounds)
                partitions(len(bounds) - 1)
            spy.runs.clear()
            assert_same(native(adjacency, [0.5, 1.0]), expected)
            assert spy.runs == ["ok"]


@needs_native
def test_binding_rejects_malformed_partition(partitions, monkeypatch):
    a = _graph("pbmc68k")

    class WholeGraph(_SpyLd):  # partition 0 claims every row
        def leiden_mg(self, indptrs, **kwargs):
            if kwargs["workspaces"]:
                indptrs = [cp.asarray(a.indptr, dtype=cp.int64), *indptrs[1:]]
            return self.module.leiden_mg(indptrs, **kwargs)

    monkeypatch.setattr(_leiden, "_ld", WholeGraph(_leiden._ld))
    partitions(2)
    with pytest.raises(ValueError, match=r"indptrs\[p\] must hold the rows"):
        native(a, 1.0)


@needs_native
@pytest.mark.parametrize("pooled", [False, True])
def test_partitions_workspace(partitions, monkeypatch, request, pooled):
    """Workspaces and arena blocks filled with garbage by work still queued on
    the caller's stream (which the partitions' streams must wait for) give the
    bits of one partition, also from a pool on a non-blocking stream (a freed
    block goes straight to the next partition)."""
    a = _graph("pbmc3k")
    partitions(None)
    expected = native(a, [0.5, 1.0, 2.0])
    partitions(3)
    if pooled:
        request.getfixturevalue("cupy_pool")
    empty = cp.empty

    def dirty(*args, **kwargs):
        out = empty(*args, **kwargs)
        for _ in range(100):  # long enough to race unordered streams
            out.view(cp.uint8)[...] = 0xA5
        return out

    monkeypatch.setattr(cp, "empty", dirty)
    with cp.cuda.Stream(non_blocking=True) if pooled else contextlib.nullcontext():
        assert_same(native(a, [0.5, 1.0, 2.0]), expected)


@needs_native
@pytest.mark.parametrize("selection", [[0, 1], True])
def test_host_shards_without_full_upload(partitions, monkeypatch, selection):
    """Both the explicit split and an OOM during upload can ingest directly on the row owners."""
    a = _graph("pbmc3k")
    partitions(None)
    expected = native(a)
    uploads = []

    def full_upload(csr):
        uploads.append(csr.nnz)
        raise MemoryError("whole CSR does not fit")

    # Exercise both ownership ranges even on single-GPU CI.
    monkeypatch.setattr(_leiden, "resolve_stream_devices", lambda **kwargs: [0, 0])
    monkeypatch.setattr(_leiden, "_HOST_ZERO_COPY", False)
    monkeypatch.setattr(_leiden, "_to_device", full_upload)
    assert_same(native(a, multi_gpu=selection), expected)
    assert uploads == ([a.nnz] if selection is True else [])
    monkeypatch.setattr(_leiden, "_MAX_REPLICAS", None)
    with pytest.raises(MemoryError, match="whole CSR does not fit"):
        native(a, multi_gpu=selection)


@needs_native
@pytest.mark.two_gpus
@pytest.mark.parametrize("selection", [True, [0, 1], [1]])
def test_device_split_repair_oom(partitions, monkeypatch, selection):
    a = _graph("pbmc3k")
    # Duplicates force stable canonicalization on the original or its row owners.
    messy = sparse.csr_matrix((np.repeat(a.data / 2, 2), np.repeat(a.indices, 2), 2 * a.indptr), shape=a.shape)
    partitions(None)
    initial = np.arange(a.shape[0]) // 2
    expected = native(messy, initial_membership=initial)
    with cp.cuda.Device(0):
        source = cpx_sparse.csr_matrix(messy)
        initial = cp.asarray(initial)
    if selection == [1]:
        partitions(2)  # both row owners on GPU 1, outside the input's device
    attempts = []
    canonicalize = _leiden._canonicalize

    def limited(graph, *args, **kwargs):
        attempts.append((cp.cuda.Device().id, graph.nnz))
        if graph.nnz == messy.nnz:
            raise cp.cuda.runtime.CUDARuntimeError(2)
        return canonicalize(graph, *args, **kwargs)

    monkeypatch.setattr(_leiden, "_canonicalize", limited)
    assert_same(native(source, multi_gpu=selection, initial_membership=initial), expected)
    assert sum(size == messy.nnz for _, size in attempts) == int(selection != [1])
    if selection == [1]:
        assert {device for device, _ in attempts} == {1}
        with cp.cuda.Device(0):
            clean = cpx_sparse.csr_matrix(a.astype(np.float64))
        monkeypatch.setattr(
            _leiden, "_ingest_host_parts", lambda *a, **k: pytest.fail("canonical device rows were staged")
        )
        assert_same(native(clean, multi_gpu=selection, initial_membership=initial), expected)
        source.indptr[-1] -= 1
        with pytest.raises(ValueError, match="indptr must end at nnz"):
            native(source, multi_gpu=selection)


@needs_native
def test_shards_compact_before_replica_upload(monkeypatch):
    count = 1 << 17
    cols = np.repeat([1, 0], count).astype(np.int32)
    messy = sparse.csr_matrix((np.ones(cols.size, np.float32), cols, [0, count, 2 * count]), shape=(2, 2))
    clean = sparse.csr_matrix([[0, count], [count, 0]], dtype=np.float64)
    expected = native(clean)
    upload = _leiden._to_device

    def limited(csr):
        if csr.nnz > clean.nnz:
            raise MemoryError("whole CSR does not fit")
        return upload(csr)

    monkeypatch.setattr(_leiden, "resolve_stream_devices", lambda **kwargs: [0, 0])
    monkeypatch.setattr(_leiden, "_HOST_ZERO_COPY", False)
    monkeypatch.setattr(_leiden, "_to_device", limited)
    for selection in ([0, 1], True):
        with pytest.warns(UserWarning, match="replicas"):
            assert_same(native(messy, multi_gpu=selection), expected)


@needs_native
@pytest.mark.parametrize("last_weight", [1.0, 2**-24])
@pytest.mark.parametrize("cpu_fallback", [False, True])
def test_host_shards_canonical_precision(monkeypatch, last_weight, cpu_fallback):
    n = 64
    weights = np.ones(2 * n, dtype=np.float32)
    weights[-1] = last_weight
    graph = sparse.csr_matrix((weights, np.repeat(np.arange(n), 2), 2 * np.arange(n + 1)), shape=(n, n))
    parts = _leiden._split_rows(graph, 2, [0], owned=False)
    if cpu_fallback:

        def no_scratch(*args):
            raise MemoryError("sort scratch")

        monkeypatch.setattr(_leiden, "_canonicalize", no_scratch)
    result, _ = _leiden._canonicalize_host_parts(graph, parts, n, units=False)
    assert result.data.dtype == (np.float32 if last_weight == 1.0 else np.float64)
    np.testing.assert_array_equal(result.data, weights.reshape(-1, 2).sum(axis=1, dtype=np.float64))


@needs_native
def test_host_shards_fix_and_validate(partitions, monkeypatch):
    """A cross-partition transpose, duplicate sums and invalid int64 columns are checked before narrowing."""
    a = sparse.triu(_graph("pbmc3k"), k=1, format="csr")
    messy = sparse.csr_matrix(
        (np.repeat(a.data, 2), np.repeat(a.indices, 2), a.indptr * 2),
        shape=a.shape,
    )
    partitions(None)
    with pytest.warns(UserWarning, match="not symmetric"):
        expected = native(messy, use_weights=False)
    partitions(2)
    with pytest.warns(UserWarning, match="not symmetric"):
        assert_same(native(messy, use_weights=False), expected)

    def no_sort_scratch(*args):
        raise MemoryError("sort scratch")

    monkeypatch.setattr(_leiden, "_canonicalize", no_sort_scratch)
    with pytest.warns(UserWarning, match="not symmetric"):
        assert_same(native(messy, use_weights=False), expected)
    bad = a.tocsr()
    bad.indices = bad.indices.astype(np.int64)
    bad.indices[-1] += 2**32
    with pytest.raises(ValueError, match="column index out of range"):
        native(bad)


@needs_native
def test_partition_low_memory_retry(partitions, monkeypatch):
    """Retry a failed split with contraction replay and exactly the original seeds."""
    a = _graph("pbmc3k")
    partitions(2)
    expected = native(a)
    attempts = []

    def full(nbytes, device):
        raise MemoryError("contraction scratch does not fit")

    class TightArena(_SpyLd):
        def leiden_mg(self, *args, **kwargs):
            if kwargs["workspaces"]:
                low_memory = kwargs.get("low_memory", False)
                attempts.append((low_memory, kwargs["seeds"].copy()))
                if not low_memory:
                    kwargs["arena_alloc"] = full
            return super().leiden_mg(*args, **kwargs)

    monkeypatch.setattr(_leiden, "_ld", TightArena(_leiden._ld))
    assert_same(native(a), expected)
    assert attempts == [(False, attempts[0][1]), (True, attempts[0][1])]


@needs_native
def test_multi_gpu_argument(adata_neighbors, monkeypatch):
    n_gpus = cp.cuda.runtime.getDeviceCount()
    for bad in ("x", [n_gpus], [], 1.5, [0.5], 0, n_gpus + 1):
        with pytest.raises(ValueError, match=r"multi_gpu|GPU|literal"):
            rsc.tl.leiden(adata_neighbors, multi_gpu=bad)
    for kwargs in ({"flavor": "cugraph"}, {"use_dask": True}):
        for multi_gpu in (True, 0, [0]):
            with pytest.raises(ValueError, match=r"multi_gpu is supported by flavor='rsc'"):
                rsc.tl.leiden(adata_neighbors, multi_gpu=multi_gpu, **kwargs)
    assert "leiden" not in adata_neighbors.obs
    # a graph that fits runs on the current GPU; a device list / int is split
    rsc.tl.leiden(adata_neighbors, key_added="one")
    for key, multi_gpu in (("all", True), ("int1", 1), ("list", [0]), ("str", "0")):
        rsc.tl.leiden(adata_neighbors, multi_gpu=multi_gpu, key_added=key)
        pd.testing.assert_series_equal(adata_neighbors.obs[key], adata_neighbors.obs["one"], check_names=False)
    # graphs small enough for replicas are not split
    monkeypatch.setattr(_leiden, "_N_PARTITIONS", 2)
    with pytest.warns(UserWarning, match="replicas"):
        rsc.tl.leiden(adata_neighbors, key_added="replicas")
    pd.testing.assert_series_equal(adata_neighbors.obs["replicas"], adata_neighbors.obs["one"], check_names=False)


@needs_native
@pytest.mark.two_gpus
def test_partition_sizing_devices(partitions, monkeypatch):
    """Sizing the same partitions from either device must yield the same workspaces."""

    class CheckSize(_SpyLd):
        def leiden_mg(self, *args, **kwargs):
            current = cp.cuda.Device().id
            out = super().leiden_mg(*args, **kwargs)
            assert cp.cuda.Device().id == current
            if not kwargs["workspaces"]:
                with cp.cuda.Device(1 - current):
                    other = self.module.leiden_mg(*args, **kwargs)
                    assert cp.cuda.Device().id == 1 - current
                assert other["required_bytes"] == out["required_bytes"]
            return out

    monkeypatch.setattr(_leiden, "_ld", CheckSize(_leiden._ld))
    partitions(2)
    with cp.cuda.Device(0):
        native(_graph("sbm"), 1.0, multi_gpu=[0, 1])


@needs_native
@pytest.mark.two_gpus
def test_multi_gpu_devices(partitions, mg_backend, monkeypatch):
    """Partitions on two GPUs (forced host, peer, or nccl; host and device input) give the bits of one;
    the coarser levels avoid the first GPU when it holds the CuPy adjacency."""
    a = _graph("pbmc3k")
    partitions(None)
    expected = native(a, [0.5, 1.0, 2.0])
    spy = _SpyLd(_leiden._ld)
    monkeypatch.setattr(_leiden, "_ld", spy)
    got = native(a, [0.5, 1.0, 2.0], multi_gpu=[0, 1])
    assert_same(got, expected)
    assert all(_disconnected(a, p.membership) == 0 for p in got)
    assert spy.backends == [mg_backend]
    spy.runs.clear()
    spy.roots.clear()
    spy.backends.clear()
    with cp.cuda.Device(0):
        dev_csr = cpx_sparse.csr_matrix(a)
    got = native(dev_csr, [0.5, 1.0, 2.0], multi_gpu=[0, 1])
    assert_same(got, expected)
    assert spy.roots == [1]
    assert spy.backends == [mg_backend]
    partitions(3)
    if mg_backend == "nccl":
        with pytest.raises(ValueError, match="distinct GPUs"):
            native(cpx_sparse.csr_matrix(a), [0.5, 1.0, 2.0], multi_gpu=[1, 0])
    else:
        assert_same(native(cpx_sparse.csr_matrix(a), [0.5, 1.0, 2.0], multi_gpu=[1, 0]), expected)


@needs_native
@pytest.mark.two_gpus
@pytest.mark.parametrize("low_memory", [False, True])
@pytest.mark.parametrize("managed", [False, True])
def test_multi_gpu_forced_backends_parity(partitions, mg_backend, monkeypatch, low_memory, managed):
    """Forced host, peer, and nccl backends crossed with low_memory and managed memory
    on distinct GPUs match 1-GPU bitwise (labels, |dQ| == 0.0, 0 disconnected)."""
    a = _graph("pbmc68k")
    partitions(None)
    expected = native(a, [0.5, 1.0, 2.0], seed=0, n_iterations=-1)

    class ForceOptions(_SpyLd):
        def leiden_mg(self, *args, **kwargs):
            if kwargs["workspaces"]:
                kwargs["low_memory"] = low_memory
                kwargs["handoff_edges"] = 0
            return super().leiden_mg(*args, **kwargs)

    spy = ForceOptions(_leiden._ld)
    monkeypatch.setattr(_leiden, "_ld", spy)
    old_allocator = cp.cuda.get_allocator()
    if managed:
        rmm.reinitialize(managed_memory=True, pool_allocator=False, devices=[0, 1])
        cp.cuda.set_allocator(rmm_cupy_allocator)
    try:
        got = native(a, [0.5, 1.0, 2.0], seed=0, n_iterations=-1, multi_gpu=[0, 1])
    finally:
        if managed:
            _leiden._clear_device_caches()
            rmm.reinitialize(managed_memory=False, pool_allocator=False, devices=[0, 1])
            cp.cuda.set_allocator(old_allocator)
    assert spy.backends == [mg_backend]
    assert_same(got, expected)
    assert all(_disconnected(a, p.membership) == 0 for p in got)


@needs_native
def test_mg_backend_env_invalid(partitions, monkeypatch):
    """Invalid RSC_LEIDEN_MG_BACKEND raises ValueError instead of silently falling back."""
    monkeypatch.setenv("RSC_LEIDEN_MG_BACKEND", "invalid_backend")
    partitions(2)
    with pytest.raises(ValueError, match="RSC_LEIDEN_MG_BACKEND"):
        native(_graph("pbmc3k"), 1.0)


@needs_native
def test_partitions_hub_rows_across_boundary(partitions, monkeypatch):
    """Hub rows (deg > 8192) on both sides of a partition boundary match 1-GPU bitwise."""
    h, leaves = 64, 8200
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
    # Permute so 32 hubs sit at the start and 32 hubs sit at the end -> natural 2-part split puts hubs on both partitions.
    perm = np.concatenate([np.arange(half_h), np.arange(h, n), np.arange(half_h, h)])
    a_split = a[perm][:, perm].tocsr()
    a_split.sort_indices()
    bounds_nat = _leiden._row_bounds(a_split.indptr.astype(np.int64), 2)
    assert half_h <= bounds_nat[1] <= n - half_h
    partitions(None)
    expected_nat = native(a_split, 1.0, n_iterations=2)
    partitions(2)
    got_nat = native(a_split, 1.0, n_iterations=2)
    assert_same(got_nat, expected_nat)
    assert _disconnected(a_split, got_nat[0].membership) == 0

    # Also split a contiguous 64-hub block right across the partition boundary [0, 32, n].
    partitions(None)
    expected = native(a, 1.0, n_iterations=2)
    monkeypatch.setattr(_leiden, "_row_bounds", lambda indptr, n_parts: [0, half_h, n])
    partitions(2)
    got = native(a, 1.0, n_iterations=2)
    assert_same(got, expected)
    assert _disconnected(a, got[0].membership) == 0


@needs_native
def test_partitions_multi_slab_low_memory(partitions, monkeypatch):
    """low_memory=True exercises n_slabs > 1 during distributed coarsening and matches 1-GPU bitwise."""
    rng = np.random.default_rng(42)
    n, deg = 24_000, 40
    src = np.repeat(np.arange(n, dtype=np.int32), deg)
    # Local ring + random long-range edges keep coarse level 1 edge-dense (> 350k partial edges/part).
    offsets = rng.integers(1, n, size=src.size, dtype=np.int32)
    dst = (src + offsets) % n
    rows = np.concatenate([src, dst])
    cols = np.concatenate([dst, src])
    a = sparse.csr_matrix((np.ones(rows.size, dtype=np.float32), (rows, cols)), shape=(n, n))
    a.sum_duplicates()
    a.setdiag(0)
    a.eliminate_zeros()
    a.sort_indices()
    partitions(None)
    expected = native(a, 20.0, seed=0, n_iterations=2)

    class ForceLowMemSlabs(_SpyLd):
        def leiden_mg(self, *args, **kwargs):
            if kwargs["workspaces"]:
                kwargs["low_memory"] = True
                kwargs["handoff_edges"] = 0
            return super().leiden_mg(*args, **kwargs)

    spy = ForceLowMemSlabs(_leiden._ld)
    monkeypatch.setattr(_leiden, "_ld", spy)
    partitions(2)
    got = native(a, 20.0, seed=0, n_iterations=2)
    assert max(spy.max_slabs) > 1
    assert_same(got, expected)
    assert _disconnected(a, got[0].membership) == 0


def _hub_cliques_graph(n_cliques: int, *, hub_p0: int, hub_p1: int, p1_cliques: int):
    """Symmetric graph with one hub community spanning both halves of the vertex range
    and ``n_cliques`` tightly-coupled 4-cliques so aggregation builds a giant coarse row."""
    clique_size = 4
    n_c = n_cliques * clique_size
    n = hub_p0 + n_c + hub_p1
    hub0 = np.arange(hub_p0, dtype=np.int32)
    hub1 = np.arange(hub_p0 + n_c, n, dtype=np.int32)
    hubs = np.concatenate([hub0, hub1])

    rows_l, cols_l, vals_l = [], [], []
    # Strong hub clique (spans [0..hub_p0) and [n-hub_p1..n)).
    hi, hj = np.meshgrid(hubs, hubs, indexing="ij")
    mask = hi != hj
    rows_l.append(hi[mask])
    cols_l.append(hj[mask])
    vals_l.append(np.full(int(mask.sum()), 10000.0, dtype=np.float32))

    # Strong 4-cliques in the middle.
    base = hub_p0 + np.arange(n_cliques, dtype=np.int32) * clique_size
    ci, cj = np.nonzero(1 - np.eye(clique_size, dtype=np.int32))
    c_rows = (base[:, None] + ci[None, :]).ravel()
    c_cols = (base[:, None] + cj[None, :]).ravel()
    rows_l.append(c_rows)
    cols_l.append(c_cols)
    vals_l.append(np.full(c_rows.size, 100.0, dtype=np.float32))

    # Weak edges from hub_p0 vertices to every 4-clique -> > n_cliques distinct neighbor communities in part 0.
    t0 = base
    r0 = np.repeat(hub0, t0.size)
    c0 = np.tile(t0, hub0.size)
    rows_l.extend([r0, c0])
    cols_l.extend([c0, r0])
    w0 = np.full(r0.size, 0.01, dtype=np.float32)
    vals_l.extend([w0, w0])

    # Weak edges from hub_p1 vertices to p1_cliques -> nonempty second sender for the same hub community.
    t1 = base[:p1_cliques] + 1
    r1 = np.repeat(hub1, t1.size)
    c1 = np.tile(t1, hub1.size)
    rows_l.extend([r1, c1])
    cols_l.extend([c1, r1])
    w1 = np.full(r1.size, 0.01, dtype=np.float32)
    vals_l.extend([w1, w1])

    a = sparse.csr_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(n, n),
    )
    a.sum_duplicates()
    a.sort_indices()
    return a


@needs_native
@pytest.mark.parametrize("low_memory", [False, True])
def test_partitions_multisender_block_overflow_and_lowmem_giants(partitions, monkeypatch, low_memory):
    """Multi-sender hub row overflowing part_merge_block_kernel (>1024 slots on first sender
    with a second nonempty sender) and agg_gather_block_kernel (>2048 slots, >16384 edges in
    part 0) matches 1-GPU bitwise under both normal and low_memory replay."""
    a = _hub_cliques_graph(2600, hub_p0=8, hub_p1=4, p1_cliques=400)
    n = a.shape[0]
    partitions(None)
    expected = native(a, 10.0, seed=0, n_iterations=2)

    class ForceLowMem(_SpyLd):
        def leiden_mg(self, *args, **kwargs):
            if kwargs["workspaces"]:
                kwargs["low_memory"] = low_memory
                kwargs["handoff_edges"] = 0
            return super().leiden_mg(*args, **kwargs)

    monkeypatch.setattr(_leiden, "_ld", ForceLowMem(_leiden._ld))
    mid = (n // 2) & ~31
    monkeypatch.setattr(_leiden, "_row_bounds", lambda indptr, n_parts: [0, mid, n])
    partitions(2)
    got = native(a, 10.0, seed=0, n_iterations=2)
    assert_same(got, expected)
    assert _disconnected(a, got[0].membership) == 0


@needs_native
def test_partitions_oversized_coarse_row_low_memory(partitions, monkeypatch):
    """A single oversized coarse row (> 4 MiB partial entries) is received in bounded
    windows under low_memory=True and matches 1-GPU bitwise."""
    n_cliques = 200_000
    n = 2 * n_cliques + 2
    hub0 = np.int32(0)
    hub1 = np.int32(n - 1)
    c0 = 1 + 2 * np.arange(n_cliques, dtype=np.int32)
    c1 = c0 + 1

    # Strong hub pair (0 <-> n-1) spanning both partitions, strong 2-cliques in the middle,
    # and weak edges from both hub endpoints to every 2-clique -> one coarse hub row has
    # 400,000 partial entries (> 4 MiB / 12 = 349,438).
    rows = np.concatenate(
        [
            np.array([hub0, hub1], dtype=np.int32),
            c0,
            c1,
            np.full(n_cliques, hub0, dtype=np.int32),
            c0,
            np.full(n_cliques, hub1, dtype=np.int32),
            c1,
        ]
    )
    cols = np.concatenate(
        [
            np.array([hub1, hub0], dtype=np.int32),
            c1,
            c0,
            c0,
            np.full(n_cliques, hub0, dtype=np.int32),
            c1,
            np.full(n_cliques, hub1, dtype=np.int32),
        ]
    )
    vals = np.concatenate(
        [
            np.array([1e6, 1e6], dtype=np.float32),
            np.full(2 * n_cliques, 100.0, dtype=np.float32),
            np.full(4 * n_cliques, 0.001, dtype=np.float32),
        ]
    )
    a = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    a.sum_duplicates()
    a.sort_indices()

    partitions(None)
    expected = native(a, 10.0, seed=0, n_iterations=2)

    class ForceLowMem(_SpyLd):
        def leiden_mg(self, *args, **kwargs):
            if kwargs["workspaces"]:
                kwargs["low_memory"] = True
                kwargs["handoff_edges"] = 0
            return super().leiden_mg(*args, **kwargs)

    spy = ForceLowMem(_leiden._ld)
    monkeypatch.setattr(_leiden, "_ld", spy)
    mid = (n // 2) & ~31
    monkeypatch.setattr(_leiden, "_row_bounds", lambda indptr, n_parts: [0, mid, n])
    partitions(2)
    got = native(a, 10.0, seed=0, n_iterations=2)
    assert max(spy.max_slabs) > 1
    assert max(spy.max_recv_bytes) <= 4 * 1024 * 1024
    assert_same(got, expected)
    assert _disconnected(a, got[0].membership) == 0


@needs_native
def test_verify_sym_parts_rejects_lower_only():
    """Standalone verify_sym_parts(validated=False) rejects graphs with only lower-triangle edges (1->0)."""
    with cp.cuda.Device(0):
        ip = cp.array([0, 0, 1], dtype=cp.int64)
        ix = cp.array([0], dtype=cp.int32)
        da = cp.array([1.0], dtype=cp.float32)
    assert (
        _leiden._ld.verify_sym_parts(
            [ip],
            indices=[ix],
            data=[da],
            devices=[0],
            bounds=[0, 2],
            use_weights=True,
            peer=False,
            validated=False,
        )
        is False
    )


@needs_native
@pytest.mark.parametrize("indices", [[1, 1, 0, 0], [2, 1, 0, 0]])
def test_verify_sym_parts_rejects_duplicate_and_unsorted_columns(indices):
    """Standalone verify_sym_parts(validated=False) rejects duplicate or unsorted columns."""
    with cp.cuda.Device(0):
        ip = cp.array([0, 2, 3, 4], dtype=cp.int64)
        ix = cp.array(indices, dtype=cp.int32)
        da = cp.array([1.0, 1.0, 1.0, 1.0], dtype=cp.float32)
    with pytest.raises(ValueError, match="malformed partition CSR"):
        _leiden._ld.verify_sym_parts(
            [ip],
            indices=[ix],
            data=[da],
            devices=[0],
            bounds=[0, 3],
            use_weights=True,
            peer=False,
            validated=False,
        )


@needs_native
@pytest.mark.two_gpus
@pytest.mark.parametrize("force_host_fallback", [False, True])
def test_partitioned_host_prescaled_subnormal_symmetry_and_duplicates(partitions, monkeypatch, force_host_fallback):
    """2-partition host ingest preserves post-sum clamping and subnormal asymmetry warnings."""
    n = 64
    big = float(np.ldexp(1.0, 1023))
    med = float(2.5 * np.ldexp(1.0, 970))
    s = float(np.nextafter(0.0, 1.0))

    # Cross-shard edges: 2 <-> 34 (split s + s vs 2*s) and 0 <-> 1 (big), 0 <-> 33 (med).
    def make_csr(w_2_34: list[float], w_34_2: float) -> sparse.csr_matrix:
        indptr = np.zeros(n + 1, dtype=np.int32)
        rows = [
            (0, [1, 33], [big, med]),
            (1, [0], [big]),
            (2, [34] * len(w_2_34), w_2_34),
            (33, [0], [med]),
            (34, [2], [w_34_2]),
        ]
        by_row = {r: (c, v) for r, c, v in rows}
        idx_list: list[int] = []
        val_list: list[float] = []
        for r in range(n):
            if r in by_row:
                c, v = by_row[r]
                idx_list.extend(c)
                val_list.extend(v)
            indptr[r + 1] = len(idx_list)
        return sparse.csr_matrix(
            (np.array(val_list, dtype=np.float64), np.array(idx_list, dtype=np.int32), indptr),
            shape=(n, n),
        )

    split_sym = make_csr([s, s], 2.0 * s)
    unsplit_sym = make_csr([2.0 * s], 2.0 * s)
    split_asym = make_csr([s, s], 3.0 * s)

    partitions(None)
    expected = native(unsplit_sym, [1.0])

    if force_host_fallback:
        orig_ld = _leiden._ld

        class _OomCanon:
            def __getattr__(self, name):
                if name == "canonicalize":

                    def _oom(*_a, **_kw):
                        raise MemoryError("forced host canonicalize fallback")

                    return _oom
                return getattr(orig_ld, name)

        monkeypatch.setattr(_leiden, "_ld", _OomCanon())

    monkeypatch.setattr(_leiden, "_row_bounds", lambda indptr, n_parts: [0, 32, n])
    partitions(2)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        got_split = native(split_sym, [1.0], multi_gpu=[0, 1])
    assert not [w for w in record if "not symmetric" in str(w.message)]
    assert_same(got_split, expected)

    with pytest.warns(UserWarning, match="not symmetric"):
        got_asym = native(split_asym, [1.0], multi_gpu=[0, 1])
    assert np.isfinite(got_asym[0].modularity)


@needs_native
@pytest.mark.two_gpus
@pytest.mark.parametrize("peer", [True, False])
def test_partitioned_host_ingest_asymmetric_hash_collision(partitions, monkeypatch, peer):
    """Partitioned host ingest catches hash-colliding asymmetric graphs across physical GPUs
    under both P2P peer and non-peer host-staged paths."""
    # Balanced directed edges (0->33, w=158.0) and (34->3, w=16097.704445220581) satisfy
    # BOTH n_upper == n_lower == 1 AND h_fwd == h_rev, passing both prefilters and exercising
    # ingest_verify_cross_batch_kernel across physical GPUs [0, 1].
    n = 64
    rows = np.array([0, 34], dtype=np.int32)
    cols = np.array([33, 3], dtype=np.int32)
    data = np.array([158.0, 16097.704445220581], dtype=np.float64)
    a = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    a.sort_indices()
    partitions(None)
    expected = native((a + a.T).tocsr(), 1.0, seed=0)

    verify_results: list[bool] = []

    class VerifySpy(_SpyLd):
        def verify_sym_parts(self, *args, **kwargs):
            res = self.module.verify_sym_parts(*args, **kwargs)
            verify_results.append(bool(res))
            return res

    monkeypatch.setattr(_leiden, "_ld", VerifySpy(_leiden._ld))
    monkeypatch.setattr(_leiden, "_row_bounds", lambda ip, n_parts: [0, 32, n])
    monkeypatch.setattr(_leiden, "_peer_copies_work", lambda devices: peer)
    partitions(2)
    with pytest.warns(UserWarning, match="not symmetric"):
        got = native(a, 1.0, seed=0, multi_gpu=[0, 1])
    assert False in verify_results
    assert_same(got, expected)

    # Also exercise the single-pass multi-target bucketing path (P=3 across [0, 1, 0])
    # while keeping n_upper == n_lower == 2 and h_fwd == h_rev.
    verify_results.clear()
    n3 = 96
    rows3 = np.array([0, 0, 34, 64], dtype=np.int32)
    cols3 = np.array([33, 64, 3, 0], dtype=np.int32)
    data3 = np.array([158.0, 2.0, 16097.704445220581, 2.0], dtype=np.float64)
    a3 = sparse.csr_matrix((data3, (rows3, cols3)), shape=(n3, n3))
    a3.sort_indices()
    partitions(None)
    expected3 = native((a3 + a3.T).tocsr(), 1.0, seed=0)
    monkeypatch.setattr(_leiden, "_row_bounds", lambda ip, n_parts: [0, 32, 64, n3])
    partitions(3)
    with pytest.warns(UserWarning, match="not symmetric"):
        got3 = native(a3, 1.0, seed=0, multi_gpu=[0, 1])
    assert False in verify_results
    assert_same(got3, expected3)


@needs_native
@pytest.mark.parametrize("multi_gpu", [True, 2, [0]])
def test_directed_multi_gpu_rejected(adata_neighbors, multi_gpu):
    """directed=True is explicitly rejected when multi_gpu is enabled."""
    with pytest.raises(ValueError, match=r"directed.*multi_gpu|multi_gpu.*directed"):
        rsc.tl.leiden(adata_neighbors, directed=True, multi_gpu=multi_gpu)


@needs_native
@pytest.mark.two_gpus
def test_multi_gpu_cache_recovery_and_concurrent_overlapping_devices(partitions, mg_backend, monkeypatch):
    """clear_mg_cache, boundary error recovery, and concurrent overlapping-device calls
    serialize cleanly and match 1-GPU bitwise."""
    a = _graph("pbmc3k")
    partitions(None)
    expected = native(a, 1.0, seed=0, n_iterations=2)

    _leiden._ld.clear_mg_cache()
    # Boundary error: invalid bounds must fail cleanly without poisoning subsequent calls.
    with pytest.raises((ValueError, RuntimeError)):
        _leiden._ld.leiden_mg(
            [],
            indices=[],
            data=[],
            devices=[0, 1],
            bounds=[0, 1],
            use_weights=True,
            check={},
            workspaces=[],
            peer=True,
            resolutions=[1.0],
            seeds=[0],
            n_iterations=2,
        )
    got1 = native(a, 1.0, seed=0, n_iterations=2, multi_gpu=[0, 1])
    assert_same(got1, expected)

    # Two concurrent threads using overlapping devices [0, 1] must serialize cleanly:
    # verify disjoint [first_alloc, last_free] windows inside PartResourcesLease.
    barrier = Barrier(2)
    mu = Lock()
    windows: list[list[float]] = []

    class TrackSerialization(_SpyLd):
        def leiden_mg(self, *args, **kwargs):
            if kwargs["workspaces"]:
                orig_alloc = kwargs["arena_alloc"]
                orig_free = kwargs["arena_free"]
                win = [0.0, 0.0]
                slept = False

                def wrapped_alloc(nbytes, dev):
                    nonlocal slept
                    now = time.monotonic()
                    with mu:
                        if win[0] == 0.0:
                            win[0] = now
                    if not slept:
                        slept = True
                        time.sleep(0.05)
                    return orig_alloc(nbytes, dev)

                def wrapped_free(ptr):
                    orig_free(ptr)
                    now = time.monotonic()
                    with mu:
                        win[1] = now

                kwargs["arena_alloc"] = wrapped_alloc
                kwargs["arena_free"] = wrapped_free
                try:
                    return super().leiden_mg(*args, **kwargs)
                finally:
                    with mu:
                        windows.append(win)
            return super().leiden_mg(*args, **kwargs)

    monkeypatch.setattr(_leiden, "_ld", TrackSerialization(_leiden._ld))

    def _run():
        barrier.wait()
        return native(a, 1.0, seed=0, n_iterations=2, multi_gpu=[0, 1])

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run), pool.submit(_run)]
        results = [f.result(timeout=30) for f in futs]
    for res in results:
        assert_same(res, expected)
    assert len(windows) == 2
    assert all(w[0] > 0.0 and w[1] >= w[0] for w in windows)
    windows.sort(key=lambda w: w[0])
    assert windows[0][1] <= windows[1][0], f"overlapping device runs did not serialize: {windows}"
    _leiden._ld.clear_mg_cache()
    got2 = native(a, 1.0, seed=0, n_iterations=2, multi_gpu=[0, 1])
    assert_same(got2, expected)


@needs_native
@pytest.mark.two_gpus
def test_native_mg_boundary_validation_and_forced_backend_errors(monkeypatch):
    """Malformed shards, wrong-device arrays, and impossible forced backends raise cleanly."""
    with cp.cuda.Device(0):
        ip0 = cp.array([0, 1] + [1] * 31, dtype=cp.int64)
        ix0 = cp.array([32], dtype=cp.int32)
        ix0_in = cp.array([1], dtype=cp.int32)
        da0 = cp.array([1.0], dtype=cp.float32)
        wrong_ip1 = cp.array([0, 1] + [1] * 31, dtype=cp.int64)
    with cp.cuda.Device(1):
        ip1 = cp.array([0, 1] + [1] * 31, dtype=cp.int64)
        ix1 = cp.array([0], dtype=cp.int32)
        da1 = cp.array([1.0], dtype=cp.float32)
        bad_mono_ip1 = cp.array([0, 1, 0] + [1] * 30, dtype=cp.int64)
        bad_col_ix1 = cp.array([999], dtype=cp.int32)

    check = {
        "flags": 0,
        "nnz_counted": 2,
        "wmax": 1.0,
        "wmax_bits": 0,
        "h_fwd": 0,
        "h_rev": 0,
        "has_heavy": False,
        "idx64": False,
    }

    # Wrong-device array rejected by verify_sym_parts and leiden_mg.
    with pytest.raises(ValueError, match="device"):
        _leiden._ld.verify_sym_parts(
            [ip0, wrong_ip1],
            indices=[ix0, ix1],
            data=[da0, da1],
            devices=[0, 1],
            bounds=[0, 32, 64],
            use_weights=True,
            peer=True,
        )
    with pytest.raises(ValueError, match="device"):
        _leiden._ld.leiden_mg(
            [ip0, wrong_ip1],
            indices=[ix0, ix1],
            data=[da0, da1],
            devices=[0, 1],
            bounds=[0, 32, 64],
            use_weights=True,
            check=check,
            workspaces=[],
            peer=True,
            resolutions=[1.0],
            seeds=[0],
            n_iterations=2,
        )

    # Non-monotonic indptr and out-of-range indices rejected when validated=False (default).
    for bad_ip1, bad_ix1 in ((bad_mono_ip1, ix1), (ip1, bad_col_ix1)):
        with pytest.raises(ValueError, match="malformed partition CSR"):
            _leiden._ld.verify_sym_parts(
                [ip0, bad_ip1],
                indices=[ix0, bad_ix1],
                data=[da0, da1],
                devices=[0, 1],
                bounds=[0, 32, 64],
                use_weights=True,
                peer=True,
            )
        sizes = _leiden._ld.leiden_mg(
            [ip0, bad_ip1],
            indices=[ix0, bad_ix1],
            data=[da0, da1],
            devices=[0, 1],
            bounds=[0, 32, 64],
            use_weights=True,
            check=check,
            workspaces=[],
            peer=True,
            resolutions=[1.0],
            seeds=[0],
            n_iterations=2,
        )["required_bytes"]
        with cp.cuda.Device(0):
            ws0 = cp.empty(sizes[0], dtype=cp.uint8)
        with cp.cuda.Device(1):
            ws1 = cp.empty(sizes[1], dtype=cp.uint8)
        codes = np.empty((1, 64), dtype=np.int32)
        with pytest.raises(ValueError, match="malformed partition CSR"):
            _leiden._ld.leiden_mg(
                [ip0, bad_ip1],
                indices=[ix0, bad_ix1],
                data=[da0, da1],
                devices=[0, 1],
                bounds=[0, 32, 64],
                use_weights=True,
                check=check,
                workspaces=[ws0, ws1],
                peer=True,
                labels_out=codes,
                resolutions=[1.0],
                seeds=[0],
                n_iterations=2,
                arena_alloc=lambda n, d: 0,
                arena_free=lambda p: None,
            )

    # Forced RSC_LEIDEN_MG_BACKEND=nccl with 1 GPU raises ValueError.
    monkeypatch.setenv("RSC_LEIDEN_MG_BACKEND", "nccl")
    sizes1 = _leiden._ld.leiden_mg(
        [ip0],
        indices=[ix0_in],
        data=[da0],
        devices=[0],
        bounds=[0, 32],
        use_weights=True,
        check=check,
        workspaces=[],
        peer=True,
        resolutions=[1.0],
        seeds=[0],
        n_iterations=2,
    )["required_bytes"]
    with cp.cuda.Device(0):
        ws_only = cp.empty(sizes1[0], dtype=cp.uint8)
    with pytest.raises(ValueError, match="distinct GPUs"):
        _leiden._ld.leiden_mg(
            [ip0],
            indices=[ix0_in],
            data=[da0],
            devices=[0],
            bounds=[0, 32],
            use_weights=True,
            check=check,
            workspaces=[ws_only],
            peer=True,
            labels_out=np.empty((1, 32), dtype=np.int32),
            resolutions=[1.0],
            seeds=[0],
            n_iterations=2,
            arena_alloc=lambda n, d: 0,
            arena_free=lambda p: None,
            validated=True,
        )

    # Forced RSC_LEIDEN_MG_BACKEND=peer with peer=False on distinct GPUs raises RuntimeError.
    monkeypatch.setenv("RSC_LEIDEN_MG_BACKEND", "peer")
    sizes2 = _leiden._ld.leiden_mg(
        [ip0, ip1],
        indices=[ix0, ix1],
        data=[da0, da1],
        devices=[0, 1],
        bounds=[0, 32, 64],
        use_weights=True,
        check=check,
        workspaces=[],
        peer=False,
        resolutions=[1.0],
        seeds=[0],
        n_iterations=2,
    )["required_bytes"]
    with cp.cuda.Device(0):
        ws0 = cp.empty(sizes2[0], dtype=cp.uint8)
    with cp.cuda.Device(1):
        ws1 = cp.empty(sizes2[1], dtype=cp.uint8)
    with pytest.raises(RuntimeError, match="P2P peer access is unavailable"):
        _leiden._ld.leiden_mg(
            [ip0, ip1],
            indices=[ix0, ix1],
            data=[da0, da1],
            devices=[0, 1],
            bounds=[0, 32, 64],
            use_weights=True,
            check=check,
            workspaces=[ws0, ws1],
            peer=False,
            labels_out=np.empty((1, 64), dtype=np.int32),
            resolutions=[1.0],
            seeds=[0],
            n_iterations=2,
            arena_alloc=lambda n, d: 0,
            arena_free=lambda p: None,
            validated=True,
        )

    # Forced RSC_LEIDEN_MG_BACKEND=peer with peer=False on repeated multi-GPU
    # devices [0, 1, 0] (distinct_devices() is False, but cross-GPU transfer is
    # still required) also raises RuntimeError.
    with cp.cuda.Device(0):
        ip2 = cp.zeros(33, dtype=cp.int64)
        ix2 = cp.empty(0, dtype=cp.int32)
        da2 = cp.empty(0, dtype=cp.float32)
    sizes3 = _leiden._ld.leiden_mg(
        [ip0, ip1, ip2],
        indices=[ix0, ix1, ix2],
        data=[da0, da1, da2],
        devices=[0, 1, 0],
        bounds=[0, 32, 64, 96],
        use_weights=True,
        check=check,
        workspaces=[],
        peer=False,
        resolutions=[1.0],
        seeds=[0],
        n_iterations=2,
    )["required_bytes"]
    with cp.cuda.Device(0):
        ws3_0 = cp.empty(sizes3[0], dtype=cp.uint8)
        ws3_2 = cp.empty(sizes3[2], dtype=cp.uint8)
    with cp.cuda.Device(1):
        ws3_1 = cp.empty(sizes3[1], dtype=cp.uint8)
    with pytest.raises(RuntimeError, match="P2P peer access is unavailable"):
        _leiden._ld.leiden_mg(
            [ip0, ip1, ip2],
            indices=[ix0, ix1, ix2],
            data=[da0, da1, da2],
            devices=[0, 1, 0],
            bounds=[0, 32, 64, 96],
            use_weights=True,
            check=check,
            workspaces=[ws3_0, ws3_1, ws3_2],
            peer=False,
            labels_out=np.empty((1, 96), dtype=np.int32),
            resolutions=[1.0],
            seeds=[0],
            n_iterations=2,
            arena_alloc=lambda n, d: 0,
            arena_free=lambda p: None,
            validated=True,
        )


def test_concurrent_workspace_cache_eviction_stress(monkeypatch):
    """Concurrent eviction/insertion across overlapping single- and multi-GPU cache keys
    raises no KeyError and keeps every device within its cache budget."""
    _leiden._clear_device_caches()
    limit = 4096
    monkeypatch.setattr(_leiden, "_workspace_cache_applies", lambda: True)
    monkeypatch.setattr(_leiden, "_WORKSPACE_CACHE_BYTES", limit)
    monkeypatch.setattr(_leiden, "_device_total_mem", lambda dev: limit * 32)

    def fake_buf(dev: int, nbytes: int):
        return SimpleNamespace(device=SimpleNamespace(id=dev), nbytes=nbytes, __dlpack_device__=lambda: (2, dev))

    keys = [(0, 1), (1, 2), (0, 2), (0, 1, 2)]
    errors: list[BaseException] = []
    barrier = Barrier(8)

    def worker(tid: int) -> None:
        rng = np.random.default_rng(1000 + tid)
        try:
            barrier.wait()
            for _ in range(400):
                op = int(rng.integers(0, 9))
                dev = int(rng.integers(0, 3))
                key = keys[int(rng.integers(0, len(keys)))]
                if op == 0:
                    _leiden._cache_workspace(fake_buf(dev, int(rng.integers(512, 3072))))
                elif op == 1:
                    _leiden._cache_arena(dev, [fake_buf(dev, int(rng.integers(256, 1536))) for _ in range(2)])
                elif op == 2:
                    _leiden._cache_mg_workspaces(key, [fake_buf(d, int(rng.integers(512, 3072))) for d in key])
                elif op == 3:
                    _leiden._cache_mg_arena(key, [fake_buf(d, int(rng.integers(256, 1536))) for d in key])
                elif op == 4:
                    _leiden._pop_cached_workspace(dev, 2)
                elif op == 5:
                    _leiden._pop_cached_arena(dev, 2)
                elif op == 6:
                    _leiden._pop_cached_mg_arena(key, 2)
                elif op == 7:
                    _leiden._evict_device_caches(dev)
                else:
                    assert _leiden._cached_bytes_on(dev) <= limit
                for d in range(3):
                    assert _leiden._cached_bytes_on(d) <= limit
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    prev_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(worker, tid) for tid in range(8)]
            for f in futs:
                f.result()
        assert not errors, f"concurrent cache errors: {errors!r}"
        for d in range(3):
            assert _leiden._cached_bytes_on(d) <= limit
    finally:
        sys.setswitchinterval(prev_interval)
        _leiden._clear_device_caches()


@needs_native
@pytest.mark.two_gpus
def test_cross_tuple_workspace_cache_eviction(monkeypatch):
    """Caching a 1-GPU workspace after a 2-GPU run evicts stale 2-GPU entries on device 0."""
    _leiden._clear_device_caches()
    monkeypatch.setattr(_leiden, "_workspace_cache_applies", lambda: True)
    limit = 4096
    monkeypatch.setattr(_leiden, "_WORKSPACE_CACHE_BYTES", limit)
    try:
        with cp.cuda.Device(0):
            mg_ws0 = cp.empty(3072, dtype=cp.uint8)
            single_ws0 = cp.empty(3072, dtype=cp.uint8)
            single_arena0 = cp.empty(512, dtype=cp.uint8)
        with cp.cuda.Device(1):
            mg_ws1 = cp.empty(3072, dtype=cp.uint8)
        _leiden._cache_mg_workspaces((0, 1), [mg_ws0, mg_ws1])
        assert (0, 1) in _leiden._MG_WORKSPACE_CACHE
        with cp.cuda.Device(0):
            _leiden._cache_workspace(single_ws0)
            _leiden._cache_arena(0, [single_arena0])
        assert 0 in _leiden._WORKSPACE_CACHE
        assert _leiden._WORKSPACE_CACHE[0] is single_ws0
        assert (0, 1) not in _leiden._MG_WORKSPACE_CACHE
        assert _leiden._cached_bytes_on(0) <= limit
    finally:
        _leiden._clear_device_caches()


@needs_native
@pytest.mark.two_gpus
@pytest.mark.parametrize("first_root_full", [False, True])
def test_multi_gpu_true_splits_out_of_memory(partitions, monkeypatch, first_root_full):
    """multi_gpu=True splits a graph that runs out of memory on one GPU (also
    inside the native engine, which raises MemoryError), with the bits of one
    GPU; a single GPU, or a graph one GPU runs as replicas, raises."""
    a = _graph("pbmc3k")
    partitions(None)
    expected = native(a, [0.5, 1.0])

    class FullGpu(_SpyLd):
        full_root = None

        def leiden(self, *args, **kwargs):
            if "workspace" in kwargs:  # a run, not a sizing call
                raise RuntimeError("leiden: graph instantiate failed: out of memory")
            return self.module.leiden(*args, **kwargs)

        def leiden_mg(self, *args, **kwargs):
            if first_root_full and kwargs["workspaces"]:
                root = kwargs["devices"][0]
                if self.full_root is None:
                    self.full_root = root
                if root == self.full_root:
                    raise MemoryError("root pool is full")
            return super().leiden_mg(*args, **kwargs)

    spy = FullGpu(_leiden._ld)
    monkeypatch.setattr(_leiden, "_ld", spy)
    assert_same(native(a, [0.5, 1.0], multi_gpu=True), expected)
    assert spy.runs == ["ok"]
    if first_root_full:
        assert spy.roots[0] != spy.full_root
        with pytest.raises(MemoryError, match="root pool is full"):
            native(a, multi_gpu=[spy.full_root, spy.roots[0]])
    for multi_gpu in (None, [0]):
        with pytest.raises(MemoryError, match="out of memory"):
            native(a, [0.5, 1.0], multi_gpu=multi_gpu)
    monkeypatch.setattr(_leiden, "_MAX_REPLICAS", None)  # split runs have no replicas
    with pytest.raises(MemoryError, match="out of memory"):
        native(a, [0.5, 1.0], multi_gpu=True)


@needs_native
@pytest.mark.two_gpus
@pytest.mark.timeout(120)
def test_nccl_nonblocking_bitwise_parity():
    """NCCL_COMM_BLOCKING=0 with RSC_LEIDEN_MG_BACKEND=nccl matches 1-GPU bitwise."""
    if not _leiden._ld.nccl_available():
        pytest.skip("libnccl.so.2 unavailable")
    code = "\n".join(
        [
            "import numpy as np",
            "from scanpy.datasets import pbmc3k_processed",
            "from rapids_singlecell.tools import _leiden",
            "_leiden._MAX_REPLICAS = 1",
            "a = pbmc3k_processed().obsp['connectivities'].tocsr()",
            "r1 = _leiden._leiden_rsc(a, [0.5, 1.0], rng=np.random.default_rng(0), "
            "n_iterations=2, use_weights=True, multi_gpu=False)",
            "orig = _leiden._ld.leiden_mg",
            "backends = []",
            "def spy(*args, **kwargs):",
            "    out = orig(*args, **kwargs)",
            "    if out.get('status') == 'ok': backends.append(out.get('backend'))",
            "    return out",
            "class Wrap:",
            "    def __getattr__(self, k): return spy if k == 'leiden_mg' else getattr(_leiden._ld, k)",
            "real_ld = _leiden._ld",
            "_leiden._ld = type('W', (), {'__getattr__': lambda self, k: spy if k == 'leiden_mg' else getattr(real_ld, k)})()",
            "r2 = _leiden._leiden_rsc(a, [0.5, 1.0], rng=np.random.default_rng(0), "
            "n_iterations=2, use_weights=True, multi_gpu=[0, 1])",
            "assert backends == ['nccl'], backends",
            "for x, y in zip(r1, r2, strict=True):",
            "    assert np.array_equal(x.membership, y.membership)",
            "    assert x.modularity == y.modularity",
            "    assert x.n_clusters == y.n_clusters",
            "print('OK')",
        ]
    )
    env = os.environ.copy()
    env["NCCL_COMM_BLOCKING"] = "0"
    env["RSC_LEIDEN_MG_BACKEND"] = "nccl"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


@needs_native
def test_slab_planner_grid_stride():
    """part_count_seg_slabs_kernel and part_fill_seg_slabs_kernel handle > resident_threads segments."""
    n_threads = int(_leiden._ld._test_grid_items_threads(1 << 22))
    n_segs = n_threads + 1
    with cp.cuda.Device(0):
        # Each segment covers 2 rows with max_entries=1 -> 2 slabs per segment.
        seg_lens = cp.full(n_segs, 2, dtype=cp.int64)
        seg_cnt, offs, out_s0, out_s1 = _leiden._ld._test_plan_seg_slabs(seg_lens, max_entries=1, device=0)
        assert seg_cnt.shape == (n_segs,)
        assert offs.shape == (n_segs,)
        assert out_s0.shape == (2 * n_segs,)
        assert out_s1.shape == (2 * n_segs,)
        assert int(seg_cnt[-1]) == 2
        assert bool(cp.all(seg_cnt == 2))
        assert int(offs[-1]) == 2 * (n_segs - 1)
        assert int(out_s0[-2]) == 2 * (n_segs - 1)
        assert int(out_s1[-2]) == 2 * (n_segs - 1) + 1
        assert int(out_s0[-1]) == 2 * (n_segs - 1) + 1
        assert int(out_s1[-1]) == 2 * n_segs
        assert bool(cp.all(out_s0 >= 0))
        assert bool(cp.all(out_s1 > out_s0))

        # Mixed segment lengths (including zero) and validation of malformed inputs.
        mixed = np.array([0, 1, 5, 2], dtype=np.int64)
        cnt_m, off_m, s0_m, s1_m = _leiden._ld._test_plan_seg_slabs(mixed, max_entries=2, device=0)
        np.testing.assert_array_equal(cp.asnumpy(cnt_m), [0, 1, 3, 1])
        np.testing.assert_array_equal(cp.asnumpy(off_m), [0, 0, 1, 4])
        np.testing.assert_array_equal(cp.asnumpy(s0_m), [0, 1, 3, 5, 6])
        np.testing.assert_array_equal(cp.asnumpy(s1_m), [1, 3, 5, 6, 8])

        with pytest.raises(ValueError, match="non-negative"):
            _leiden._ld._test_plan_seg_slabs(np.array([1, -1], dtype=np.int64), max_entries=1, device=0)
        with pytest.raises(ValueError, match="1-D"):
            _leiden._ld._test_plan_seg_slabs(np.ones((2, 2), dtype=np.int64), max_entries=1, device=0)
        with pytest.raises(ValueError, match="max_entries"):
            _leiden._ld._test_plan_seg_slabs(np.array([1], dtype=np.int64), max_entries=0, device=0)
        # Out-of-range n_segs (> INT_MAX // 2) rejected without touching memory.
        backing = cp.empty(1, dtype=cp.int64)
        oversized = cp.ndarray((1 << 30,), dtype=cp.int64, memptr=backing.data)
        with pytest.raises(ValueError, match="int32 range"):
            _leiden._ld._test_plan_seg_slabs(oversized, max_entries=1, device=0)


@needs_native
def test_mg_arena_cleanup_preserves_original_error_and_frees_all_blocks():
    """Failing arena_free during error unwind never masks the original exception and frees every block."""
    a = _graph("pbmc3k")
    n = a.shape[0]
    g = SimpleNamespace(indptr=a.indptr, indices=a.indices, data=a.data, nnz=a.nnz, host=True)
    parts, info = _leiden._ingest_host_parts(g, n, 2, [0, 0], use_weights=True)
    args = {
        "indices": parts.indices,
        "data": parts.data,
        "devices": parts.devices,
        "bounds": parts.bounds,
        "use_weights": True,
        "check": info,
        "peer": True,
        "resolutions": [1.0],
        "seeds": [0],
        "n_iterations": 2,
        "initial_membership": None,
        "validated": True,
    }
    sizes = _leiden._ld.leiden_mg(parts.indptrs, **args, workspaces=[])["required_bytes"]
    with cp.cuda.Device(0):
        workspaces = [cp.empty(sz, dtype=cp.uint8) for sz in sizes]
        cp.cuda.get_current_stream().synchronize()
    codes = np.empty((1, n), dtype=np.int32)
    live: dict[int, cp.ndarray] = {}
    freed_during_unwind: set[int] = set()
    alloc_count = 0
    alloc_failed = False

    def alloc_cb(nbytes: int, dev: int) -> int:
        nonlocal alloc_count, alloc_failed
        alloc_count += 1
        if len(live) >= 2 and alloc_count >= 4:
            alloc_failed = True
            raise ValueError("original alloc failure")
        with cp.cuda.Device(dev):
            buf = cp.empty(nbytes, dtype=cp.uint8)
            cp.cuda.get_current_stream().synchronize()
        live[buf.data.ptr] = buf
        return buf.data.ptr

    def free_cb(ptr: int) -> None:
        live.pop(ptr, None)
        if alloc_failed:
            freed_during_unwind.add(ptr)
            raise RuntimeError("secondary free callback failure")

    with pytest.raises(ValueError, match="original alloc failure"):
        _leiden._ld.leiden_mg(
            parts.indptrs,
            **args,
            workspaces=workspaces,
            labels_out=codes,
            arena_alloc=alloc_cb,
            arena_free=free_cb,
            handoff_edges=0,
        )
    assert alloc_failed
    assert not live, f"Leaked arena blocks after failing free callback: {len(live)}"
    assert len(freed_during_unwind) >= 2


@needs_native
def test_nccl_malloc_oom_detection_and_retry(partitions, monkeypatch):
    """NCCL alloc.h diagnostics map via C++ throw_error to OOM -> MemoryError -> low_memory retry."""
    for msg in (
        "Failed to malloc 8 bytes",
        "Failed to allocate 1048576 bytes",
        "Failed to cuda malloc 65536 bytes",
        "Failed to CUDA host alloc 8 bytes",
        "Failed to CUDA calloc 8 bytes",
        "Failed to CUDA calloc async 8 bytes",
        "Failed to calloc 8 bytes",
        "Failed to realloc 8 bytes",
        "Failed to mmap shared memory",
        "Cannot allocate memory",
        "NCCL OOM error",
        "out of memory",
    ):
        assert _leiden._ld._test_nccl_msg_indicates_oom(msg), msg
    for msg in ("invalid usage", "room full", "peer disconnected"):
        assert not _leiden._ld._test_nccl_msg_indicates_oom(msg), msg

    a = _graph("pbmc3k")
    partitions(None)
    expected = native(a, 1.0, seed=0, n_iterations=2)

    real_ld = _leiden._ld
    for raw_diag in (
        "Failed to malloc 8 bytes",
        "Failed to CUDA host alloc 8 bytes",
        "Failed to CUDA calloc async 8 bytes",
    ):

        class FailFirstWithNcclDiag(_SpyLd):
            def __init__(self, inner, diag):
                super().__init__(inner)
                self.diag = diag
                self.attempts = []

            def leiden_mg(self, *args, **kwargs):
                if kwargs["workspaces"]:
                    self.attempts.append(kwargs["low_memory"])
                    if len(self.attempts) == 1:
                        real_ld._test_nccl_throw_error(self.diag)
                return super().leiden_mg(*args, **kwargs)

        spy = FailFirstWithNcclDiag(real_ld, raw_diag)
        monkeypatch.setattr(_leiden, "_ld", spy)
        partitions(2)
        got = native(a, 1.0, seed=0, n_iterations=2)
        assert spy.attempts == [False, True], raw_diag
        assert_same(got, expected)

    # Non-OOM NCCL error must propagate as RuntimeError without triggering low_memory retry.
    class FailWithNonOomNcclDiag(_SpyLd):
        def __init__(self, inner):
            super().__init__(inner)
            self.attempts = []

        def leiden_mg(self, *args, **kwargs):
            if kwargs["workspaces"]:
                self.attempts.append(kwargs["low_memory"])
                real_ld._test_nccl_throw_error("invalid usage")
            return super().leiden_mg(*args, **kwargs)

    non_oom_spy = FailWithNonOomNcclDiag(real_ld)
    monkeypatch.setattr(_leiden, "_ld", non_oom_spy)
    partitions(2)
    with pytest.raises(RuntimeError, match="invalid usage"):
        native(a, 1.0, seed=0, n_iterations=2)
    assert non_oom_spy.attempts == [False]


@needs_native
@pytest.mark.two_gpus
def test_idle_mg_cache_evicted_on_oom_retry(monkeypatch):
    """Warming NCCL on [0, 1] and faulting [1, 0] while [0, 1] is cached evicts idle cache and succeeds on retry."""
    if not _leiden._ld.nccl_available():
        pytest.skip("libnccl.so.2 unavailable")
    _leiden._clear_device_caches()
    monkeypatch.setenv("RSC_LEIDEN_MG_BACKEND", "nccl")
    monkeypatch.setattr(_leiden, "_MAX_REPLICAS", 1)
    a = _graph("pbmc3k")
    expected = native(a, 1.0, seed=0, n_iterations=2, multi_gpu=False)
    try:
        # Warm NCCL communicators on [0, 1].
        warm = native(a, 1.0, seed=0, n_iterations=2, multi_gpu=[0, 1])
        assert_same(warm, expected)
        assert _leiden._ld.mg_cache_bytes(0) > 0
        assert _leiden._ld.mg_cache_bytes(1) > 0

        orig_alloc = _leiden._ArenaBlocks.alloc
        faults = []

        def conditional_oom_alloc(self, nbytes: int, device: int) -> int:
            if _leiden._ld.mg_cache_bytes(0) > 0 or _leiden._ld.mg_cache_bytes(1) > 0:
                faults.append((device, self.tight))
                raise MemoryError("synthetic OOM while [0, 1] native pool is cached")
            return orig_alloc(self, nbytes, device)

        monkeypatch.setattr(_leiden._ArenaBlocks, "alloc", conditional_oom_alloc)
        got = native(a, 1.0, seed=0, n_iterations=2, multi_gpu=[1, 0])
        assert faults, "Expected first attempt to hit conditional OOM while [0, 1] was cached"
        assert_same(got, expected)
    finally:
        _leiden._clear_device_caches()


@needs_native
@pytest.mark.two_gpus
def test_cached_bytes_on_counts_idle_nccl_vram(monkeypatch):
    """_cached_bytes_on reports idle native MgResourcePool NCCL VRAM."""
    if not _leiden._ld.nccl_available():
        pytest.skip("libnccl.so.2 unavailable")
    _leiden._clear_device_caches()
    monkeypatch.setenv("RSC_LEIDEN_MG_BACKEND", "nccl")
    monkeypatch.setattr(_leiden, "_MAX_REPLICAS", 1)
    a = _graph("pbmc3k")
    try:
        assert _leiden._ld.mg_cache_bytes(0) == 0
        assert _leiden._ld.mg_cache_bytes(1) == 0
        native(a, 1.0, seed=0, n_iterations=2, multi_gpu=[0, 1])
        # Clear Python caches only so _cached_bytes_on reflects native NCCL VRAM.
        with _leiden._CACHE_LOCK:
            _leiden._WORKSPACE_CACHE.clear()
            _leiden._ARENA_CACHE.clear()
            _leiden._MG_WORKSPACE_CACHE.clear()
            _leiden._MG_ARENA_CACHE.clear()
        b0 = _leiden._ld.mg_cache_bytes(0)
        b1 = _leiden._ld.mg_cache_bytes(1)
        assert b0 > 0
        assert b1 > 0
        assert _leiden._cached_bytes_on(0) >= b0
        assert _leiden._cached_bytes_on(1) >= b1
    finally:
        _leiden._clear_device_caches()
    assert _leiden._ld.mg_cache_bytes(0) == 0
    assert _leiden._ld.mg_cache_bytes(1) == 0


@needs_native
def test_canonicalize_host_sequential_matches_gpu(monkeypatch):
    """Host fallback duplicate summation is left-to-right sequential and bit-identical to GPU."""
    n = 4
    big = float(np.ldexp(1.0, 1020))
    eps = float(np.ldexp(1.0, -53))
    t801 = float(np.ldexp(1.0, -801))
    t800 = float(np.ldexp(1.0, -800))
    t747 = float(np.ldexp(1.0, -747))
    # Row 0: (0,1) has [2^-53, 2^-53, 1.0] -> (2^-52 + 1.0); (0,2) has huge weight; (0,3) has tiny weights.
    # Row 1: (1,0) has [1.0, 2^-53, 2^-53] -> 1.0 (differs by 1 ULP if summed sequentially!).
    # Row 2: (2,0) has huge weight; (2,3) has [2^-801, 2^-801, 2^-800, 2^-747].
    # Row 3: (3,0) has tiny weights; (3,2) has [2^-801, 2^-801, 2^-800, 2^-747].
    rows = np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3], dtype=np.int32)
    cols = np.array([1, 1, 1, 2, 3, 0, 0, 0, 0, 3, 3, 3, 3, 0, 2, 2, 2, 2], dtype=np.int32)
    vals = np.array(
        [
            eps,
            eps,
            1.0,
            big,
            float(np.ldexp(1.0, -1020)),
            1.0,
            eps,
            eps,
            big,
            t801,
            t801,
            t800,
            t747,
            float(np.ldexp(1.0, -1020)),
            t801,
            t801,
            t800,
            t747,
        ],
        dtype=np.float64,
    )
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr[1:], rows, 1)
    np.cumsum(indptr, out=indptr)
    g = SimpleNamespace(indptr=indptr, indices=cols, data=vals, nnz=vals.size, host=True)
    shift = int(g.nnz).bit_length() + 2
    scale = float(np.ldexp(1.0, -shift))
    lossy_threshold = float(np.ldexp(np.finfo(np.float64).tiny, shift))

    host_res, host_s = _leiden._canonicalize_host(g, n, scale=scale, lossy_threshold=lossy_threshold, has_lossy=True)
    with cp.cuda.Device(0):
        stream = cp.cuda.get_current_stream().ptr
        g_ip, g_ix, g_da, g_s = _leiden._ld.canonicalize(
            cp.asarray(indptr),
            indices=cp.asarray(cols),
            data=cp.asarray(vals),
            scale=scale,
            lossy_threshold=lossy_threshold,
            stream=stream,
        )
        np.testing.assert_array_equal(host_res.indptr, cp.asnumpy(g_ip))
        np.testing.assert_array_equal(host_res.indices, cp.asnumpy(g_ix))
        np.testing.assert_array_equal(host_res.data.view(np.uint64), cp.asnumpy(g_da).view(np.uint64))
        np.testing.assert_array_equal(host_s.view(np.uint64), cp.asnumpy(g_s).view(np.uint64))

    # Symmetric matrix where partition 0 (rows 0..1) hits host fallback and partition 1 (rows 2..3)
    # runs on GPU, with identical [2^-53, 2^-53, 1.0] cross-partition duplicates + tiny/huge weights,
    # must stay bit-identical across partitions and emit NO "not symmetric" warning.
    tiny = float(np.ldexp(1.0, -1020))
    # (0,2) and (2,0) both have [eps, eps, 1.0]; (0,3)/(3,0) have tiny; (1,2)/(2,1) have big.
    s4_ip = np.array([0, 4, 5, 9, 10], dtype=np.int64)
    s4_ix = np.array([2, 2, 2, 3, 2, 0, 0, 0, 1, 0], dtype=np.int32)
    s4_da = np.array([eps, eps, 1.0, tiny, big, eps, eps, 1.0, big, tiny], dtype=np.float64)
    parts_obj = SimpleNamespace(
        devices=[0, 0],
        bounds=[0, 2, 4],
        indptrs=[cp.asarray(s4_ip[:3]), cp.asarray(s4_ip[2:] - s4_ip[2])],
        indices=[cp.asarray(s4_ix[:5]), cp.asarray(s4_ix[5:])],
        data=[cp.asarray(s4_da[:5]), cp.asarray(s4_da[5:])],
    )
    calls = [0]

    class _OomFirstPartCanon(_SpyLd):
        def canonicalize(self, *args, **kwargs):
            calls[0] += 1
            if calls[0] == 1:
                raise MemoryError("forced host canonicalize fallback on partition 0")
            return self.module.canonicalize(*args, **kwargs)

    monkeypatch.setattr(_leiden, "_ld", _OomFirstPartCanon(_leiden._ld))
    g_sym = SimpleNamespace(indptr=s4_ip, indices=s4_ix, data=s4_da, nnz=s4_da.size, host=True)
    out_g, asym = _leiden._canonicalize_host_parts(g_sym, parts_obj, 4, units=False, max_weight=big)
    assert not asym
    out_g.nnz = int(out_g.indices.size)
    _, chk = _leiden._ingest_host_parts(out_g, 4, 1, [0], use_weights=True)
    assert chk["symmetric"], "Mixed GPU/host canonicalized symmetric duplicates must remain bit-identical"


@needs_native
def test_canonicalize_host_overflow_preserves_cols_sorted(monkeypatch, partitions):
    """Overflowing duplicates followed by another column stay intact in _canonicalize_host and public leiden."""
    dbl_max = float(np.finfo(np.float64).max)
    # 3-vertex graph: row 0 has columns [1, 1, 2] with weights [DBL_MAX, DBL_MAX, 1.0].
    ip3 = np.array([0, 3, 3, 3], dtype=np.int64)
    ix3 = np.array([1, 1, 2], dtype=np.int32)
    da3 = np.array([dbl_max, dbl_max, 1.0], dtype=np.float64)
    g3 = SimpleNamespace(indptr=ip3, indices=ix3, data=da3, nnz=3, host=True)
    shift3 = int(g3.nnz).bit_length() + 2
    scale3 = float(np.ldexp(1.0, -shift3))
    host_res, _ = _leiden._canonicalize_host(g3, 3, scale=scale3)
    with cp.cuda.Device(0):
        g_ip, g_ix, g_da = _leiden._ld.canonicalize(
            cp.asarray(ip3),
            indices=cp.asarray(ix3),
            data=cp.asarray(da3),
            scale=scale3,
            stream=cp.cuda.get_current_stream().ptr,
        )
        np.testing.assert_array_equal(host_res.indptr, cp.asnumpy(g_ip))
        np.testing.assert_array_equal(host_res.indices, cp.asnumpy(g_ix))
        np.testing.assert_array_equal(host_res.data.view(np.uint64), cp.asnumpy(g_da).view(np.uint64))

    # 4-vertex symmetric graph with overflowing duplicate [2**1023, 2**1023] followed by another column.
    half_ovf = float(np.ldexp(1.0, 1023))
    ip4 = np.array([0, 3, 6, 7, 8], dtype=np.int64)
    ix4 = np.array([1, 1, 2, 0, 0, 3, 0, 1], dtype=np.int32)
    da4 = np.array([half_ovf, half_ovf, 1.0, half_ovf, half_ovf, 1.0, 1.0, 1.0], dtype=np.float64)
    adj4 = sparse.csr_matrix((da4, ix4, ip4), shape=(4, 4))
    adata = AnnData(np.zeros((4, 2), dtype=np.float32))

    partitions(None)
    ref_labels = rsc.tl.leiden(adata, adjacency=adj4, resolution=1.0, random_state=0, n_iterations=2, out=True)

    class _OomAllCanon(_SpyLd):
        def __init__(self, inner):
            super().__init__(inner)
            self.oom_calls = 0

        def canonicalize(self, *args, **kwargs):
            self.oom_calls += 1
            raise MemoryError("forced GPU canonicalize OOM")

    spy = _OomAllCanon(_leiden._ld)
    monkeypatch.setattr(_leiden, "_ld", spy)
    partitions(2)
    got_labels = rsc.tl.leiden(adata, adjacency=adj4, resolution=1.0, random_state=0, n_iterations=2, out=True)
    assert spy.oom_calls > 0
    np.testing.assert_array_equal(got_labels.to_numpy(), ref_labels.to_numpy())


@needs_native
@pytest.mark.two_gpus
def test_multi_gpu_propagates_using_allocator_managed_memory(monkeypatch):
    """Multi-GPU upload workers and native arena callbacks propagate caller's using_allocator override."""
    _leiden._clear_device_caches()
    monkeypatch.setattr(_leiden, "_MAX_REPLICAS", 1)
    a = _graph("pbmc3k")
    adata = AnnData(np.zeros((a.shape[0], 2), dtype=np.float32))
    expected = rsc.tl.leiden(
        adata, adjacency=a, resolution=1.0, random_state=0, n_iterations=2, multi_gpu=False, out=True
    )

    uploaded_types: list[int] = []
    arena_types: list[int] = []
    orig_leiden_mg = _leiden._ld.leiden_mg
    orig_arena_alloc = _leiden._ArenaBlocks.alloc

    class _InspectManaged(_SpyLd):
        def leiden_mg(self, indptrs, *args, **kwargs):
            if kwargs.get("workspaces"):
                for arr in (*indptrs, *kwargs["indices"], *kwargs["data"]):
                    if arr.size > 0:
                        uploaded_types.append(cp.cuda.runtime.pointerGetAttributes(arr.data.ptr).type)
            return orig_leiden_mg(indptrs, *args, **kwargs)

    def inspect_arena_alloc(self, nbytes: int, device: int) -> int:
        ptr = orig_arena_alloc(self, nbytes, device)
        arena_types.append(cp.cuda.runtime.pointerGetAttributes(ptr).type)
        return ptr

    monkeypatch.setattr(_leiden, "_ld", _InspectManaged(_leiden._ld))
    monkeypatch.setattr(_leiden._ArenaBlocks, "alloc", inspect_arena_alloc)
    try:
        with cp.cuda.using_allocator(cp.cuda.malloc_managed):
            got = rsc.tl.leiden(
                adata, adjacency=a, resolution=1.0, random_state=0, n_iterations=2, multi_gpu=[0, 1], out=True
            )
        assert uploaded_types, "Expected multi-GPU uploaded partition buffers to be inspected"
        assert all(t == cp.cuda.runtime.memoryTypeManaged for t in uploaded_types), uploaded_types
        assert arena_types, "Expected native worker arena allocations to be inspected"
        assert all(t == cp.cuda.runtime.memoryTypeManaged for t in arena_types), arena_types
        np.testing.assert_array_equal(got.to_numpy(), expected.to_numpy())
    finally:
        _leiden._clear_device_caches()


@needs_native
def test_exceeds_single_gpu_vram_borderline_eviction(monkeypatch):
    """_exceeds_single_gpu_vram only evicts idle native MG cache in the borderline band."""
    state = {"free": 1_000_000, "py": 0, "cupy": 0, "mg": 500_000, "reclaim": 0, "evictions": 0}

    class FakeDevice:
        def __init__(self, dev):
            self.id = dev

        @property
        def mem_info(self):
            return (state["free"], 4_000_000)

    class FakeLd:
        def mg_cache_bytes(self, dev):
            return state["mg"]

        def clear_idle_mg_cache(self, dev):
            state["evictions"] += 1
            if state["mg"] <= 0:
                return False
            state["free"] += state["reclaim"]
            state["mg"] = 0
            return True

    monkeypatch.setattr(_leiden.cp.cuda, "Device", FakeDevice)
    monkeypatch.setattr(_leiden, "_py_cached_bytes_on", lambda dev: state["py"])
    monkeypatch.setattr(_leiden, "_cupy_pool_free_bytes", lambda dev: state["cupy"])
    monkeypatch.setattr(_leiden, "_ld", FakeLd())

    # 1. Clearly fits (est = 16*40_000 = 640_000 <= 0.8 * 1_000_000 = 800_000): no eviction.
    assert not _leiden._exceeds_single_gpu_vram(0, 40_000, 0)
    assert state["evictions"] == 0

    # 2. Clearly exceeds even with all mg_cached reclaimed (est = 16*100_000 = 1_600_000 > 0.8 * 1_500_000 = 1_200_000): no eviction.
    assert _leiden._exceeds_single_gpu_vram(0, 100_000, 0)
    assert state["evictions"] == 0

    # 3a. Borderline (est = 16*62_500 = 1_000_000 in (800_000, 1_200_000]) where mg_cached overestimated reclaimable VRAM.
    state["reclaim"] = 100_000  # post-eviction free = 1_100_000 -> 0.8 * 1_100_000 = 880_000 < 1_000_000 -> exceeds!
    assert _leiden._exceeds_single_gpu_vram(0, 62_500, 0)
    assert state["evictions"] == 1

    # 3b. Borderline where eviction genuinely frees enough VRAM -> fits!
    state.update({"free": 1_000_000, "mg": 500_000, "reclaim": 400_000, "evictions": 0})
    # post-eviction free = 1_400_000 -> 0.8 * 1_400_000 = 1_120_000 >= 1_000_000 -> fits!
    assert not _leiden._exceeds_single_gpu_vram(0, 62_500, 0)
    assert state["evictions"] == 1


@needs_native
@pytest.mark.two_gpus
@pytest.mark.timeout(120)
def test_nccl_single_rank_failure_aborts_peer_promptly(tmp_path):
    """A single-rank exception during NCCL execution aborts peers promptly without hanging."""
    if not _leiden._ld.nccl_available():
        pytest.skip("libnccl.so.2 unavailable")
    graph_path = tmp_path / "pbmc3k.npz"
    sparse.save_npz(graph_path, _graph("pbmc3k"))
    code = "\n".join(
        [
            "import time",
            "import numpy as np",
            "from scipy import sparse",
            "from rapids_singlecell.tools import _leiden",
            "_leiden._clear_device_caches()",
            "_leiden._MAX_REPLICAS = 1",
            f"a = sparse.load_npz({str(graph_path)!r}).tocsr()",
            "expected = _leiden._leiden_rsc(a, [1.0], rng=np.random.default_rng(0), "
            "n_iterations=2, use_weights=True, multi_gpu=False)",
            "orig_alloc = _leiden._ArenaBlocks.alloc",
            "seen_dev0 = [0]",
            "def fail_rank0(self, nbytes, device):",
            "    if device == 0:",
            "        seen_dev0[0] += 1",
            "        if seen_dev0[0] == 2:",
            "            raise RuntimeError('injected rank-0 fault')",
            "    return orig_alloc(self, nbytes, device)",
            "_leiden._ArenaBlocks.alloc = fail_rank0",
            "t0 = time.monotonic()",
            "raised = False",
            "try:",
            "    _leiden._leiden_rsc(a, [1.0], rng=np.random.default_rng(0), "
            "n_iterations=2, use_weights=True, multi_gpu=[0, 1])",
            "except RuntimeError as exc:",
            "    assert 'injected rank-0 fault' in str(exc), str(exc)",
            "    raised = True",
            "assert raised, 'Expected injected rank-0 fault'",
            "elapsed = time.monotonic() - t0",
            "assert elapsed < 15.0, f'Single-rank NCCL failure took too long ({elapsed:.1f}s)'",
            "_leiden._ArenaBlocks.alloc = orig_alloc",
            "got = _leiden._leiden_rsc(a, [1.0], rng=np.random.default_rng(0), "
            "n_iterations=2, use_weights=True, multi_gpu=[0, 1])",
            "for x, y in zip(got, expected, strict=True):",
            "    assert np.array_equal(x.membership, y.membership)",
            "    assert x.modularity == y.modularity",
            "    assert x.n_clusters == y.n_clusters",
            "_leiden._clear_device_caches()",
            "print('OK')",
        ]
    )
    env = os.environ.copy()
    env["RSC_LEIDEN_MG_BACKEND"] = "nccl"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout


@needs_native
@pytest.mark.two_gpus
def test_multi_gpu_device_csr_under_managed_using_allocator():
    """Ordinary-device CuPy CSR under using_allocator(malloc_managed) matches 1-GPU bit-for-bit."""
    _leiden._clear_device_caches()
    n = 65_537
    # Canonical symmetric ring graph (sorted rows, no self-loops, n > 65536 so n_replicas == 1).
    idx = np.empty(2 * n, dtype=np.int32)
    idx[0], idx[1] = 1, n - 1
    mid = np.arange(1, n - 1, dtype=np.int32)
    idx[2 : 2 * n - 2 : 2] = mid - 1
    idx[3 : 2 * n - 2 : 2] = mid + 1
    idx[2 * n - 2], idx[2 * n - 1] = 0, n - 2
    ip = np.arange(0, 2 * n + 1, 2, dtype=np.int32)
    dat = np.ones(2 * n, dtype=np.float32)
    adj_host = sparse.csr_matrix((dat, idx, ip), shape=(n, n))
    adata = AnnData(np.zeros((n, 1), dtype=np.float32))

    with cp.cuda.Device(0):
        dev_csr = cpx_sparse.csr_matrix(adj_host)
        assert cp.cuda.runtime.pointerGetAttributes(dev_csr.indices.data.ptr).type == cp.cuda.runtime.memoryTypeDevice
        # Matching memory kinds preserve zero-copy local views.
        same_parts = _leiden._split_rows(
            SimpleNamespace(indptr=dev_csr.indptr, indices=dev_csr.indices, data=dev_csr.data),
            2,
            [0, 1],
            owned=True,
        )
        assert same_parts.indices[0].base is dev_csr.indices
        assert same_parts.data[0].base is dev_csr.data

        expected = rsc.tl.leiden(
            adata, adjacency=dev_csr, resolution=1.0, random_state=0, n_iterations=2, multi_gpu=False, out=True
        )
        try:
            with cp.cuda.using_allocator(cp.cuda.malloc_managed):
                got = rsc.tl.leiden(
                    adata,
                    adjacency=dev_csr,
                    resolution=1.0,
                    random_state=0,
                    n_iterations=2,
                    multi_gpu=[0, 1],
                    out=True,
                )
            np.testing.assert_array_equal(got.to_numpy(), expected.to_numpy())
        finally:
            _leiden._clear_device_caches()


@needs_native
def test_multi_gpu_native_bindings_reject_misaligned_pointers():
    """leiden_mg and verify_sym_parts reject misaligned pointers with ValueError before launching kernels."""
    ld = _leiden._ld

    def misaligned_gpu(arr: np.ndarray, *, offset: int = 1) -> cp.ndarray:
        src = np.ascontiguousarray(arr)
        buf = cp.empty(src.nbytes + offset + 16, dtype=cp.uint8)
        buf[offset : offset + src.nbytes] = cp.asarray(src.ravel().view(np.uint8))
        view = buf[offset : offset + src.nbytes].view(src.dtype).reshape(src.shape)
        assert view.data.ptr % view.dtype.itemsize != 0
        return view

    a = _graph("pbmc3k")
    n = a.shape[0]
    g = SimpleNamespace(indptr=a.indptr, indices=a.indices, data=a.data, nnz=a.nnz, host=True)
    parts, info = _leiden._ingest_host_parts(g, n, 2, [0, 0], use_weights=True)

    with cp.cuda.Device(0):
        mis_ip = misaligned_gpu(cp.asnumpy(parts.indptrs[0]))
        mis_ix = misaligned_gpu(cp.asnumpy(parts.indices[0]))
        mis_da = misaligned_gpu(cp.asnumpy(parts.data[0]))

        # verify_sym_parts alignment checks
        with pytest.raises(ValueError, match="aligned"):
            ld.verify_sym_parts(
                [mis_ip, parts.indptrs[1]],
                indices=parts.indices,
                data=parts.data,
                devices=parts.devices,
                bounds=parts.bounds,
                use_weights=True,
                peer=True,
            )
        with pytest.raises(ValueError, match="aligned"):
            ld.verify_sym_parts(
                parts.indptrs,
                indices=[mis_ix, parts.indices[1]],
                data=parts.data,
                devices=parts.devices,
                bounds=parts.bounds,
                use_weights=True,
                peer=True,
            )
        with pytest.raises(ValueError, match="aligned"):
            ld.verify_sym_parts(
                parts.indptrs,
                indices=parts.indices,
                data=[mis_da, parts.data[1]],
                devices=parts.devices,
                bounds=parts.bounds,
                use_weights=True,
                peer=True,
            )

        base_args = {
            "indices": parts.indices,
            "data": parts.data,
            "devices": parts.devices,
            "bounds": parts.bounds,
            "use_weights": True,
            "check": info,
            "peer": True,
            "resolutions": [1.0],
            "seeds": [0],
            "n_iterations": 2,
        }
        sizes = ld.leiden_mg(parts.indptrs, **base_args, workspaces=[])["required_bytes"]
        ws_ok = [cp.empty(sz, dtype=cp.uint8) for sz in sizes]
        ws_buf = cp.empty(sizes[0] + 256, dtype=cp.uint8)
        ws_mis = ws_buf[1 : 1 + sizes[0]]
        assert ws_mis.data.ptr % 256 != 0
        labels_ok = np.empty((1, n), dtype=np.int32)
        labels_mis = np.ndarray((1, n), dtype=np.int32, buffer=bytearray(n * 4 + 1), offset=1)
        init_mis = misaligned_gpu(np.arange(n, dtype=np.int32))

        # leiden_mg alignment checks (CSR, workspaces, initial_membership, labels_out)
        with _leiden._ArenaBlocks() as arena:
            for ip_arg, ix_arg, da_arg, ws_arg, lbl_arg, init_arg in (
                ([mis_ip, parts.indptrs[1]], parts.indices, parts.data, [], None, None),
                (parts.indptrs, [mis_ix, parts.indices[1]], parts.data, [], None, None),
                (parts.indptrs, parts.indices, [mis_da, parts.data[1]], [], None, None),
                (parts.indptrs, parts.indices, parts.data, [ws_mis, ws_ok[1]], labels_ok, None),
                (parts.indptrs, parts.indices, parts.data, ws_ok, labels_ok, init_mis),
                (parts.indptrs, parts.indices, parts.data, ws_ok, labels_mis, None),
            ):
                call_args = {**base_args, "indices": ix_arg, "data": da_arg}
                with pytest.raises(ValueError, match="aligned"):
                    ld.leiden_mg(
                        ip_arg,
                        **call_args,
                        workspaces=ws_arg,
                        labels_out=lbl_arg,
                        initial_membership=init_arg,
                        arena_alloc=arena.alloc,
                        arena_free=arena.free,
                    )


@needs_native
@pytest.mark.two_gpus
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_multi_gpu_native_leiden_mg_rejects_flagged_invalid_weights_when_nnz_counted_zero(dtype, monkeypatch):
    """leiden_mg(validated=False) validates ingest flags before workspace sizing and nnz_counted == 0."""
    n = 64
    devices = [0, 1]

    def sync_devices():
        for dev in devices:
            with cp.cuda.Device(dev):
                cp.cuda.get_current_stream().synchronize()

    def make_sym_pair(weight):
        ip = np.zeros(n + 1, dtype=np.int64)
        ip[1:33] = 1
        ip[33:] = 2
        ix = np.array([32, 0], dtype=np.int32)
        da = np.array([weight, weight], dtype=dtype)
        return SimpleNamespace(indptr=ip, indices=ix, data=da, nnz=2, host=True)

    with cp.cuda.Device(0):
        ws0 = cp.empty(1 << 20, dtype=cp.uint8)
    with cp.cuda.Device(1):
        ws1 = cp.empty(1 << 20, dtype=cp.uint8)
    labels = np.empty((1, n), dtype=np.int32)

    def assert_rejected(parts, info, match):
        sync_devices()
        common = {
            "indices": parts.indices,
            "data": parts.data,
            "devices": parts.devices,
            "bounds": parts.bounds,
            "use_weights": True,
            "check": info,
            "peer": False,
            "resolutions": [1.0],
            "seeds": [0],
            "n_iterations": 2,
            "validated": False,
        }
        # Sizing path (workspaces=[]) rejects before computing layout.
        with pytest.raises(ValueError, match=match):
            _leiden._ld.leiden_mg(parts.indptrs, **common, workspaces=[])
        # Execution path rejects before workspace checks, resource lease, and nnz_counted == 0 shortcut.
        with _leiden._ArenaBlocks() as arena, pytest.raises(ValueError, match=match):
            _leiden._ld.leiden_mg(
                parts.indptrs,
                **common,
                workspaces=[ws0, ws1],
                labels_out=labels,
                arena_alloc=arena.alloc,
                arena_free=arena.free,
            )

    # Negative, NaN, and -Inf weights produce nnz_counted == 0 with genuine ingest error flags;
    # +Inf produces nnz_counted > 0 with kFlagNonFinite. All must raise ValueError on both paths.
    for bad_val, expect_zero_counted in (
        (-1.0, True),
        (np.nan, True),
        (-np.inf, True),
        (np.inf, False),
    ):
        parts, info = _leiden._ingest_host_parts(make_sym_pair(bad_val), n, 2, devices, use_weights=True)
        if expect_zero_counted:
            assert info["nnz_counted"] == 0
        else:
            assert info["nnz_counted"] > 0
        assert info["neg"] or info["nonfinite"]
        assert_rejected(parts, info, "finite and non-negative")

    # Asymmetric graph (genuine kFlagAsymmetric) rejected on both sizing and execution paths.
    asym_ip = np.zeros(n + 1, dtype=np.int64)
    asym_ip[1:] = 1
    asym_g = SimpleNamespace(
        indptr=asym_ip,
        indices=np.array([32], dtype=np.int32),
        data=np.array([1.0], dtype=dtype),
        nnz=1,
        host=True,
    )
    parts_asym, info_asym = _leiden._ingest_host_parts(asym_g, n, 2, devices, use_weights=True)
    assert not info_asym["symmetric"]
    assert_rejected(parts_asym, info_asym, "canonical and symmetric")

    # Flagged kFlagAsymmetric with nnz_counted == 0 also rejected before empty-graph shortcut.
    info_asym_zero = {**info_asym, "nnz_counted": 0}
    assert_rejected(parts_asym, info_asym_zero, "canonical and symmetric")

    # Duplicate self-loops produce nnz_counted == 0 with genuine kFlagNonCanonical.
    dup_ip = np.zeros(n + 1, dtype=np.int64)
    dup_ip[1:] = 2
    dup_g = SimpleNamespace(
        indptr=dup_ip,
        indices=np.array([0, 0], dtype=np.int32),
        data=np.array([0.0, 0.0], dtype=dtype),
        nnz=2,
        host=True,
    )
    parts_dup, info_dup = _leiden._ingest_host_parts(dup_g, n, 2, devices, use_weights=True)
    assert info_dup["nnz_counted"] == 0
    assert not info_dup["canonical"]
    assert_rejected(parts_dup, info_dup, "canonical and symmetric")

    # Valid graph still succeeds cleanly afterwards (confirming no leaked/poisoned multi-GPU state).
    monkeypatch.setenv("RSC_LEIDEN_MG_BACKEND", "host")
    parts_ok, checks_ok = _leiden._split_rows(make_sym_pair(1.0), 2, devices, owned=False, check_weights=True)
    info_ok = _leiden._ld.merge_ingest_checks(checks_ok)
    sync_devices()
    with _leiden._ArenaBlocks() as arena:
        out = _leiden._ld.leiden_mg(
            parts_ok.indptrs,
            indices=parts_ok.indices,
            data=parts_ok.data,
            devices=parts_ok.devices,
            bounds=parts_ok.bounds,
            use_weights=True,
            check=info_ok,
            workspaces=[ws0, ws1],
            peer=False,
            labels_out=labels,
            resolutions=[1.0],
            seeds=[0],
            n_iterations=2,
            arena_alloc=arena.alloc,
            arena_free=arena.free,
            validated=False,
        )
    assert out["status"] == "ok"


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

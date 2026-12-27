from __future__ import annotations

import asyncio
import warnings
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import cupy as cp
import cupyx.scipy.sparse as cpsp
import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import zarr
from anndata import AnnData, io
from anndata.experimental import read_elem_lazy
from anndata.utils import asarray
from distributed import Client, as_completed, wait
from distributed.client import FutureCancelledError
from distributed.comm.inproc import global_manager, new_address
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix, hstack, vstack
from scipy.stats import mannwhitneyu

import rapids_singlecell as rsc
from rapids_singlecell.tools._rank_genes_groups import _wilcoxon_dask as _wd
from rapids_singlecell.tools._rank_genes_groups import _wilcoxon_records as _wr
from testing.rapids_singlecell._helper import count_block_reads

GIB, U_OPTS = 2**30, {"tie_correct": True, "return_u_values": True, "use_continuity": False}


def _assert_eq(act, exp, *, lognorm: bool = False) -> None:
    assert act.keys() == exp.keys() and act["params"] == exp["params"]
    for f in exp.keys() - {"params"}:
        rtol = 1e-6 if f == "logfoldchanges" or lognorm else 1e-12
        pd.testing.assert_frame_equal(pd.DataFrame(act[f]), pd.DataFrame(exp[f]), rtol=rtol, atol=1e-12)


def _nc_csc(m: csc_matrix) -> csc_matrix:
    c0, c2 = csc_matrix((np.array([-0.0, -0.0], m.dtype), [1, 0], [0, 2]), shape=(m.shape[0], 1)), m[:, [2]]
    d2, i2 = np.r_[c2.data, np.array([1, -1], m.dtype)], np.r_[c2.indices, [0, 0]]
    return hstack([c0, m[:, [1]], csc_matrix((d2, i2, [0, c2.nnz + 2]), shape=(m.shape[0], 1)), m[:, 3:]], format="csc")


def _rg_ctx(n, gs, *, iref=None, pts=False):
    k = {"n_obs": n, "group_sizes": np.asarray(gs, np.int64), "ireference": iref}
    return SimpleNamespace(**k, mean_in_log_space=True, _log1p_base=None, comp_pts=pts)


def test_rank_budgets_and_worker_memory(monkeypatch):
    rb = _wd._rank_budgets
    ws = [(96 * GIB, 10**10, "node", 24 * GIB, 256 * GIB, gpu) for gpu in ("a", "b")]
    assert rb(ws, 10**13) == (3 * 10**9, 24 * GIB, 10**10)
    assert rb(ws, 10**6) == (3 * 10**9, 0, 10**10)
    for h, g in [("node", 8), ("other", 16)]:
        assert rb([ws[0], (96 * GIB, 10**10, h, 24 * GIB, 64 * GIB, "b")], 10**13)[1] == g * GIB
    assert rb([(96 * GIB, None, "node", 24 * GIB, 256 * GIB, "0000:00:01.0")] * 2, 10**13)[0] == 12 * GIB
    assert rb([(8 * GIB, 7 * GIB, "node", 0, 0, "a")] * 2, 0)[2] == 4 * GIB
    with dask.config.set({"rapids-singlecell.wilcoxon.batch-size": "2 GB"}):
        assert rb(ws, 10**13)[0] == 2 * 10**9
    for bad in (0, "-1 GB"):
        with dask.config.set({"rapids-singlecell.wilcoxon.batch-size": bad}), pytest.raises(ValueError, match="pos"):
            rb(ws, 10**13)
    assert all(
        rb([(96 * GIB, p, "node", 32 * GIB, 256 * GIB, "a")], 10**13)[:2] == (24 * GIB, 0) for p in (82 * GIB, None)
    )
    for h, e in [(24, 24), (3, 0)]:
        assert rb([(8 * GIB, None, "node", h * GIB, 128 * GIB, "a")], 10**13) == (2 * GIB, e * GIB, 8 * GIB)
    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (4 * GIB, 8 * GIB))
    monkeypatch.setattr("distributed.system.MEMORY_LIMIT", 64 * GIB)
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=40 * GIB))
    gid, w = b"instance-a", Mock(plugins={"rmm": type("RMMSetup", (), {})()})
    monkeypatch.setattr(cp.cuda.runtime, "getDeviceProperties", lambda _: {"uuid": gid})
    w.monitor.get_process_memory.return_value, w.data = GIB, {}
    for addr, host, lim, hd in [(new_address(), global_manager.ip, None, 16 * GIB), ("tcp://node:1", "node", GIB, 0)]:
        w.address, w.memory_manager.memory_limit = addr, lim
        assert _wd._worker_rank_memory(w) == ((8 * GIB, None, host, hd, 40 * GIB, gid), True)
    w.plugins = {"rmm": type("RMMSetup", (), {"initial_pool_size": 2 * GIB, "maximum_pool_size": 6 * GIB})()}
    memory, current_only = _wd._worker_rank_memory(w)
    assert memory[1] == 6 * GIB and current_only
    # Two MIG instances can share a PCI bus ID but have separate memory.
    gid = b"instance-b"
    assert rb([memory, _wd._worker_rank_memory(w)[0]], 0)[2] == 6 * GIB
    monkeypatch.setattr(cp.cuda.runtime, "getDeviceCount", lambda: 2)
    assert not _wd._worker_rank_memory(w, multi_gpu=True)[1]
    with pytest.raises(ValueError, match="one GPU per worker"):
        _wd._worker_rank_memory(w, multi_gpu=[0, 1], shared=True)


@pytest.mark.parametrize("cls", [cpsp.csr_matrix, cpsp.csc_matrix], ids=["csr", "csc"])
def test_range_packing_and_large_group_half_u(cls):
    low, grps = 0x3E000000, np.array([63, 17], np.uint16)
    pat = np.array([[low, low + 1], [low + 33, low + 2**26 - 1]], np.uint32)
    parts = _wd._pack_row(cls(cp.asarray(pat).view(cp.float32)), grps[:, None], edges=[0, 1, 2]).item()
    assert isinstance(parts[0][2], cp.ndarray) and parts[0][2] is parts[1][2] and parts[0][2].item() == low
    assert all(b == 6 and w.nbytes == pat[:, 0].nbytes for _, w, _, b in parts)
    unp = np.concatenate([_wr._gather_keys([p], 0, 1, 64)[1].get() for p in parts])
    np.testing.assert_array_equal((unp >> 6).astype(np.uint32) ^ 0x80000000, pat.T.ravel())
    np.testing.assert_array_equal(unp & 63, np.tile(grps, 2))
    assert _wr.range_base(cp.asarray([low, low + 2**26], cp.uint32).view(cp.float32), 6) is None
    blk = (np.array([0, 2], np.int32), cp.ones(2, cp.float32).view(cp.uint32), cp.arange(2, dtype=cp.uint16), 0)
    for iref in (None, 1):
        rg = _rg_ctx(100_000_004, [100_000_001, 3], iref=iref, pts=True)
        sc, _, _, cnt = _wr.rank_records([blk], 0, 1, rg, U_OPTS)
        assert sc[0, 0].item() == 100_000_002.5 and np.array_equal(cnt.get(), [[1], [1]])


@pytest.mark.parametrize("ref", ["rest", "b"])
@pytest.mark.parametrize("kind", ["dense", "csr", "csc", "csc-rows"])
@pytest.mark.parametrize("mode", ["host", "host-mixed", "gpu-lognorm", "gpu", "gpu-mixed", "gpu-float64"])
def test_dask_wilcoxon_zarr(request, monkeypatch, tmp_path, *, kind, mode, ref):
    lognorm, host, gene_ch = mode == "gpu-lognorm", mode.startswith("host"), kind == "csc"
    request.getfixturevalue("client" if host else "dist_client")
    dt = {"gpu-float64": np.float64, "host": np.float16 if kind == "dense" else np.float32}.get(mode, np.float32)
    X = np.random.default_rng(42).choice([0, 0, 1, 2, 32, 67], size=(117, 13)).astype(dt)
    labels = pd.Categorical(["a", "b", "c"] * 20 + ["b", "c"] * 27 + [None] * 3)
    X[:, :2], X[0, :] = [0, 1], 0
    X[labels == "c", 1] = 2 if lognorm else 1 + (2**-25 if mode == "gpu-float64" else np.spacing(np.float32(1)))
    if not lognorm:
        X[1, 0], X[2, 2] = -0.0, -0.125
    if mode.endswith("mixed"):
        # Packed ranking skips the final three unlabeled cells with a named reference.
        row = 3 if kind == "dense" else -1
        if mode == "gpu-mixed" and ref == "b" and kind != "dense":
            row = -4
        X[row, -1] = np.nan if mode == "host-mixed" and ref == "rest" else np.inf
    data = csc_matrix(X) if kind.startswith("csc") else csr_matrix(X) if kind == "csr" else X
    eager, step = AnnData(data.copy()), (25 if mode == "gpu" else 23)
    if kind == "csc-rows" and not lognorm:
        mt = csc_matrix((0, 0), dtype=X.dtype)
        mk = lambda s: _nc_csc(csc_matrix(X[s : s + step])) if s == 0 else csc_matrix(X[s : s + step])
        blks = [da.from_delayed(dask.delayed(b := mk(s)), b.shape, X.dtype, meta=mt) for s in range(0, len(X), step)]
        lazy = AnnData(da.concatenate(blks, axis=0))
    else:
        if kind == "csr" and not lognorm:
            r0 = csr_matrix((np.array([1, -0.0, -1], X.dtype), [2, 0, 2], [0, 3]), shape=(1, X.shape[1]))
            data = vstack([r0, data[1:]], format="csr")
        elif kind == "csc" and not lognorm:
            data = _nc_csc(data)
        io.write_elem(st := zarr.open_group(tmp_path / "data.zarr", mode="w"), "X", data)
        lazy = AnnData(read_elem_lazy(st["X"], chunks=(-1, 4) if kind.startswith("csc") else (step, -1)))
    for ad in (eager, lazy):
        ad.obs["group"], ad.X = labels, ad.X if host else rsc.get.X_to_GPU(ad.X)
        if lognorm:
            rsc.pp.normalize_total(ad, target_sum=10_000)
            rsc.pp.log1p(ad)
    if kind == "csc-rows" and lognorm:
        # Normalize CSC along genes, then exercise the row-chunked ranker.
        lazy.X = lazy.X.rechunk((step, -1))
    kw = U_OPTS | {"groups": ["c", "a"], "reference": ref, "mean_in_log_space": ref == "rest"}
    kw |= {"method": "wilcoxon", "use": "X", "pts": True, "out": True, "use_continuity": True}
    exp = rsc.tl.rank_genes_groups(eager, "group", multi_gpu=False, **kw)
    w, calls, projs = (3 if ref == "rest" else 100), [], []
    if host:
        monkeypatch.setattr(_wd, "_HALF_INTEGER_LIMIT", 30 * len(X) if mode == "host" else 10)
        if mode == "host":
            monkeypatch.setattr(_wd, "_MAX_RECORD_GROUPS", 1)
    fmap = {
        "host": "_rank_dask_batch",
        "host-mixed": "_run_sharded_wilcoxon",
        "gpu-mixed": "_rank_dask_window",
        "gpu-float64": "_rank_dask_window",
    }
    if rfn := fmap.get(mode):
        rank = getattr(_wd, rfn)

        def traced(p, *a, **o):
            calls.append(p)
            res = rank(p, *a, **o)
            if mode == "host-mixed" and ref == "b":
                res[1][0] += 0.5
            return res

        monkeypatch.setattr(_wd, rfn, traced)
    entry_bytes = X.itemsize + (lazy.X._meta.indices.itemsize if kind != "dense" else 0)
    bud, hreuse = w * len(X) * entry_bytes, lognorm and ref == "rest"
    cfg = {"array.chunk-size": bud}
    if mode not in {"gpu", "gpu-float64"} and not hreuse:
        cfg["rapids-singlecell.wilcoxon.batch-size"] = 16 * GIB if lognorm else bud
    if mode == "gpu-mixed":
        cfg |= {"rapids-singlecell.wilcoxon.host-batch-size": 0, "rapids-singlecell.wilcoxon.batch-size": 2**20}
    if (mode == "gpu" or lognorm) and not gene_ch:
        if not hreuse:
            cfg["rapids-singlecell.wilcoxon.host-batch-size"] = 4096 if lognorm else 0
        monkeypatch.setattr(_wd, "_DENSE_CSC_MAX_ENTRIES", 5 * max(lazy.X.chunks[0]))
        monkeypatch.setattr(
            _wd, "_rank_budgets", lambda *_: (512, 12 * GIB, 10 * GIB) if hreuse else (16 * GIB, 4096, 96 * GIB)
        )
        proj = _wd._project_window

        def check_proj(m, c, e, **o):
            projs.append(list(e))
            assert (kind != "dense" or max(np.diff(e)) <= 5) and o["concurrency"] <= (m.numblocks[0] + 1) // 2
            if mode == "gpu" and len(projs) == 2 and ref == "b":
                o["budget"] = 1
            if kind == "dense" and mode == "gpu" and list(e) == [10, 13]:
                raise MemoryError
            return proj(m, c, e, **o)

        monkeypatch.setattr(_wd, "_project_window", check_proj)
    warn = pytest.warns(UserWarning, match="windowed") if mode == "gpu-mixed" and not gene_ch else nullcontext()
    with dask.config.set(cfg), warn:
        act = rsc.tl.rank_genes_groups(lazy, "group", **kw)
    if mode.endswith("mixed") and not gene_ch:
        assert len(calls) == 1 and (calls[0].pts if host else calls[0]).shape[1] == 1
    elif mode == "gpu-float64" and not gene_ch:
        assert calls and all(window.shape[1] <= w for window in calls)
    elif host:
        assert calls
        for rs in calls:
            if not (gene_ch and mode == "host-mixed"):
                assert sum(r.shape[0] for r in rs) == len(X) and (kind != "dense" or all(r.base is None for r in rs))
                assert gene_ch or all(r.shape[1] <= w for r in rs)
        if mode == "host" and ref == "b" and not gene_ch:
            assert len(calls) == 1
    assert not (hreuse and not gene_ch and kind != "dense") or len(projs) == 1
    _assert_eq(act, exp, lognorm=lognorm)
    col, grp = asarray(eager.X[:, 1:2]).astype(np.float32).astype(np.float64), labels == "c"
    ora = mannwhitneyu(col[grp], col[~grp if ref == "rest" else labels == ref], method="asymptotic")
    pos = np.flatnonzero(act["names"]["c"] == eager.var_names[1]).item()
    assert act["scores"]["c"][pos] == ora.statistic.item()
    np.testing.assert_allclose(act["pvals"]["c"][pos], np.nan_to_num(ora.pvalue.item(), nan=1.0))


@pytest.mark.parametrize("kind", ["dense", "csr", "csc"])
def test_wilcoxon_kvikio_gpu_reads(tmp_path, monkeypatch, kind):
    """Fetch sharded Zstd payloads into GPU buffers during the public ranking call."""
    zk = pytest.importorskip("zarr_kvikio")
    if not zk.available():
        pytest.skip("needs KvikIO and nvCOMP")
    import kvikio
    import zarr_kvikio.dask

    counts = np.random.default_rng(42).integers(0, 5, (320, 33)).astype(np.float32)
    counts[::3, ::2] = 0
    matrix = csr_matrix(counts) if kind == "csr" else csc_matrix(counts) if kind == "csc" else counts
    eager = AnnData(matrix, obs={"group": pd.Categorical(["a", "b", "c", "a"] * 80)})
    src, dst = tmp_path / "source.zarr", tmp_path / "gpu.zarr"
    eager.write_zarr(src)
    rsc.io.convert_zarr(src, dst, chunk_bytes=4096, chunks_per_shard=4)
    assert rsc.io.check(dst, verbose=False)["local_fast_path"]
    rsc.get.anndata_to_GPU(eager)

    def rank(adata):
        rsc.pp.normalize_total(adata, target_sum=10_000)
        rsc.pp.log1p(adata)
        reads.clear()
        return rsc.tl.rank_genes_groups(
            adata,
            "group",
            method="wilcoxon",
            use="X",
            reference="b" if kind == "csr" else "rest",
            pts=True,
            out=True,
            **U_OPTS,
        )

    reads = []
    expected = rank(eager)
    pread = kvikio.CuFile.pread

    def track_read(file, buf, *args, **kwargs):
        future = pread(file, buf, *args, **kwargs)
        if isinstance(buf, cp.ndarray):
            reads.append(buf.nbytes)
        return future

    # In-process workers let us observe actual KvikIO calls without replacing the reader.
    monkeypatch.setattr(kvikio.CuFile, "pread", track_read)
    with (
        # Both workers see pytest's full RSS. Dask's default per-worker limit
        # splits RAM in half and can pause both workers before any reads run.
        Client(n_workers=2, threads_per_worker=1, processes=False, memory_limit=None, dashboard_address=None) as client,
        # Leave the small sparse indptr on the CPU so a pointer read alone
        # cannot satisfy the payload check.
        zarr.config.set({"kvikio.fetch": "kvikio", "kvikio.min_bytes": 2048}),
        zarr_kvikio.dask.enable(client),
    ):
        if kind == "csc":
            # Avoid a single-gene tail with AnnData 0.13's GPU sparse reader.
            x = read_elem_lazy(zarr.open_group(dst, mode="r")["X"], chunks=(-1, 9))
            lazy = AnnData(rsc.get.X_to_GPU(x), obs=eager.obs.copy())
        else:
            lazy = rsc.io.read_lazy(dst, chunks=40)
        actual = rank(lazy)
        assert sum(reads) > 0
    _assert_eq(actual, expected, lognorm=True)


def test_split_host_window_gather_oom(dist_client, monkeypatch):
    """A failed left-half gather must not consume the saved right half at gene zero."""
    values = np.random.default_rng(7).integers(0, 5, (96, 13)).astype(np.float32)
    obs = {"group": pd.Categorical(["a", "b", "c"] * 32)}
    eager = AnnData(cp.asarray(values), obs=obs)
    lazy = AnnData(da.from_array(eager.X, chunks=(12, -1)), obs=obs)
    gather, attempts = dist_client.gather, []
    project, widths = _wd._project_window, []

    def track_width(x, codes, edges, **kwargs):
        widths.append(edges[-1] - edges[0])
        return project(x, codes, edges, **kwargs)

    monkeypatch.setattr(_wd, "_project_window", track_width)

    def gather_with_oom(jobs, **kwargs):
        if jobs and str(jobs[0].key).startswith("_rank_columns-"):
            assert kwargs.get("direct") is not True
            attempts.append(len(jobs))
            if len(attempts) == 1:
                raise MemoryError("first half")
        return gather(jobs, **kwargs)

    monkeypatch.setattr(dist_client, "gather", gather_with_oom)
    kwargs = {"method": "wilcoxon", "use": "X", "pts": True, "out": True, **U_OPTS}
    with dask.config.set({"rapids-singlecell.wilcoxon.host-batch-size": "1 MiB"}):
        actual = rsc.tl.rank_genes_groups(lazy, "group", **kwargs)
    assert len(attempts) > 1
    assert widths[0] == 13 and max(widths[1:]) == 4
    _assert_eq(actual, rsc.tl.rank_genes_groups(eager, "group", **kwargs))


@pytest.mark.parametrize("sparse_row", [0, 1])
@pytest.mark.parametrize(
    "cls", [csc_matrix, csr_array, csc_array, cpsp.csc_matrix], ids=["csc", "csr-array", "csc-array", "gpu-csc"]
)
def test_wilcoxon_mixed_dense_sparse_rows(client, sparse_row, cls):
    values = np.random.default_rng(42).integers(0, 8, (80, 40)).astype(np.float32)
    rows = list(np.split(values, 2))
    if cls is cpsp.csc_matrix:
        rows = [cp.asarray(row) for row in rows]
    rows[sparse_row] = cls(rows[sparse_row])
    x = da.concatenate([da.from_array(row, chunks=(-1, -1), asarray=False) for row in rows], axis=0)
    obs = {"group": pd.Categorical(["a", "b"] * 40)}
    kw = dict(method="wilcoxon", use="X", pts=True, out=True, **U_OPTS)
    # Trigger density sampling when Dask reports sparse metadata.
    with dask.config.set({"array.chunk-size": "2 kiB"}):
        actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
    _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw))


@pytest.mark.parametrize("first_gpu", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
def test_wilcoxon_mixed_devices(client, first_gpu, sparse):
    values = np.random.default_rng(42).integers(0, 5, (96, 12)).astype(np.float32)
    obs = {"group": pd.Categorical(["a", "b", "c"] * 32)}
    kw = dict(method="wilcoxon", use="X", pts=True, out=True, **U_OPTS)

    def alternate(block, block_id):
        x = csr_matrix(block) if sparse else block
        return rsc.get.X_to_GPU(x) if (block_id[0] == 0) == first_gpu else x

    x = da.from_array(values, chunks=(48, -1)).map_blocks(alternate, meta=alternate(values[:0], (0, 0)))
    actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
    _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw))


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("mask", [None, np.zeros(5, bool)])
def test_wilcoxon_reference_only(client, lazy, mask):
    x = np.ones((80, 5), np.float32)
    adata = AnnData(da.from_array(x, chunks=(40, -1)) if lazy else x, obs={"group": pd.Categorical(["a", "b"] * 40)})
    kw = {"method": "wilcoxon", "use": "X", "groups": ["a"], "reference": "a", "pts": True, "out": True}
    result = rsc.tl.rank_genes_groups(adata, "group", mask=mask, **kw)
    assert set(result) == {"params"}


def test_host_record_budget_before_copy():
    part = np.arange(2, dtype=np.int32), np.zeros(2, np.uint32), np.ones(2, np.uint16), 0
    size = sum(a.nbytes for a in part[:3])
    exact = _wd._reserve([part], (None, np.array([size])))
    assert _wd._piece([part], 0, exact) is part
    # Reject the entire row when even one shard would exceed its budget.
    over = _wd._reserve([part, part], (None, np.array([size, size - 1])))
    assert all(_wd._piece([part, part], i, over) is None for i in range(2))


@pytest.mark.parametrize("on_host", [False, True])
@pytest.mark.parametrize("kind", ["dense", "csr", "csc"])
def test_project_window_retries_and_wave(dist_client, *, on_host, kind):
    rs, w, bud, m = (64, 65, 66, 67), 64, 32 * 1024, np.ones((262, 64), np.float32)
    m[:64], m[[63, 129]], m[::2, -2], m[:, -1] = np.arange(1, 4097).reshape(64, 64), -1, 0, 0
    src = csr_matrix(m) if kind == "csr" else csc_matrix(m) if kind == "csc" else m
    X, codes = (
        rsc.get.X_to_GPU(da.from_array(src, chunks=(rs, -1))),
        da.zeros((262, 1), dtype=np.uint16, chunks=(rs, 1)),
    )
    pre, eb = _wd._sample_gene_sizes(dist_client, X, codes, concurrency=2), (4 if kind != "dense" else 6)
    np.testing.assert_array_equal(np.diff(pre)[-3:], 4 * X.numblocks[0] + eb * np.array([len(m), len(m) // 2, 0]))
    if kind == "csr":
        empty = cpsp.csr_matrix((64, w), dtype=np.float32)
        np.testing.assert_array_equal(_wd._gene_bytes(empty, np.zeros(64, dtype=np.uint16)), np.zeros((1, w)))
    ws = list(dist_client.nthreads())[:1]
    kw = {"client": dist_client, "workers": ws, "concurrency": 2, "budget": bud, "on_host": on_host}
    proj = partial(_wd._project_window, X, codes, **kw)
    cols, rw = proj([0, w])
    assert cols == [] and 1 <= rw < w - 2
    st = {"peak": 0, "wave": False}
    (parts,) = dist_client.gather(proj([0, rw], pool_bytes=1024 if on_host and kind != "dense" else 0, state=st)[0])
    assert sum(p.nbytes + wd.nbytes + a.nbytes for p, wd, a, _ in parts) <= bud
    assert sorted(int(p[-1]) for p, *_ in parts) == [n * rw for n in rs]
    if kind in ("csr", "csc"):
        cnd = (lambda a: a.size > 1) if kind == "csr" else (lambda a: a.size == 1)
        assert any(b and cnd(a) for _, _, a, b in parts) and any(not b for *_, b in parts)
    if on_host:
        assert all(isinstance(a, np.ndarray) for p in parts for a in p[:3]) and (kind == "dense" or st["wave"])
        assert proj([0, w // 2, w], workers=ws * 2, budget=56 * w * eb)[0] == []


@pytest.mark.parametrize("ref", ["rest", "b"])
@pytest.mark.parametrize("kind", ["dense", "csr", "csr_array", "csc", "csc_array", "csc_2d"])
def test_dask_wilcoxon_defaults_empty_chunks_and_validation(dist_client, *, kind, ref):
    X = np.random.default_rng(7).choice([0, 0, 0, 1, 2, 5], size=(96, 140)).astype(np.float32)
    X[30:60], X[:, 0], labels = 0, 0, pd.Categorical(["a", "b", "c"] * 32)
    mat = X if kind == "dense" else csc_matrix(X) if kind.startswith("csc") else csr_matrix(X)
    eager = AnnData(mat.copy(), obs={"group": labels})
    rsc.get.anndata_to_GPU(eager)
    is_gc = kind in {"csc", "csc_array"}
    ch = ((96,), (40, 0, 50, 50)) if is_gc else ((30, 0, 30, 36), (70, 70) if kind == "csc_2d" else (140,))
    nm = "csc_matrix" if kind == "csc_2d" else f"{kind}_matrix" if "_" not in kind else kind
    if kind.endswith("_array") and not hasattr(cpsp, nm):
        pytest.skip(f"CuPy {cp.__version__} does not provide {nm}")
    cls = cp.asarray if kind == "dense" else getattr(cpsp, nm)
    meta = cp.empty((0, 0), np.float32) if kind == "dense" else cls((0, 0), dtype=np.float32)
    dx = da.from_array(mat, chunks=ch).map_blocks(cls, meta=meta)
    lazy, kw = AnnData(dx, obs={"group": labels}), {"method": "wilcoxon", "use": "X", "reference": ref, "out": True}
    run = lambda a, **o: rsc.tl.rank_genes_groups(a, "group", **kw, **o)
    exp = run(eager, multi_gpu=False)
    _assert_eq(run(lazy), exp)
    if kind in {"csr", "csc", "csr_array", "csc_array"} and ref == "rest":
        mask = np.isin(np.arange(140), [0, 5, 130, 139])
        masked = AnnData(dx.rechunk({1: 37}), obs={"group": labels}) if kind.startswith("csr") else lazy
        _assert_eq(run(masked, mask=mask), run(eager, mask=mask, multi_gpu=False))
        assert len(run(lazy, mask=np.zeros(140, bool))["scores"]) == 0
    if kind == "csc" and ref == "rest":
        pers = dx.persist()
        _assert_eq(run(AnnData(pers, obs={"group": labels})), exp)
        np.testing.assert_array_equal(pers.compute().toarray().get(), X)
        with dask.config.set(scheduler="synchronous"):
            cnt, reads = count_block_reads(dx)
            _assert_eq(run(AnnData(cnt, obs={"group": labels})), exp)
        assert len(reads) == 3
    if kind == "csr" and ref == "rest":
        with (
            dask.config.set({"rapids-singlecell.wilcoxon.host-batch-size": -1}),
            pytest.raises(ValueError, match="non"),
        ):
            run(lazy)
        unk_x = da.Array(dx.dask, dx.name, ((np.nan,) * 4, (140,)), meta=dx._meta)
        with pytest.raises(ValueError, match="known chunk sizes"):
            _wd._run_dask_wilcoxon(SimpleNamespace(X=unk_x, groups_order=["a", "b", "c"], ireference=None), **U_OPTS)


def test_rank_columns_oom_eviction(monkeypatch):
    tbl, real_rank, seen = np.array([0, np.float32(1.0).view(np.uint32)], np.uint32), _wr.rank_records, []
    blk = (np.array([0, 2, 4], np.int32), np.array([2, 3, 2, 3], np.uint32), tbl, 1)

    def fail_1(b, *a, **k):
        seen.append(type(b[0][2]))
        if len(seen) == 1:
            raise MemoryError
        return real_rank(b, *a, **k)

    monkeypatch.setattr(_wr, "rank_records", fail_1)
    arr, fail = _wr._rank_columns([blk], _rg_ctx(4, [2, 2]), U_OPTS, budget=32)
    assert not fail.any() and arr and seen == [cp.ndarray, np.ndarray, np.ndarray]


def test_host_record_staging(monkeypatch):
    # Exercise multiple buffer reuses and a final partial transfer.
    monkeypatch.setattr(_wr, "_STAGE_BYTES", 128 << 10)
    words = cp.arange(200_015, dtype=cp.uint32)
    expected = words.get()
    np.testing.assert_array_equal(_wr._copy_to_host(words), expected)
    # A busy worker must fall back to a normal copy without blocking.
    with _wr._STAGE_SLOTS, _wr._STAGE_SLOTS:
        np.testing.assert_array_equal(_wr._copy_to_host(words), expected)


def test_rank_columns_mixed_host_records():
    rng, nr, nc = np.random.default_rng(19), 200, 16
    lbl, bnd = rng.integers(0, 3, size=nr * 3, dtype=np.uint16), np.array([0, nc], np.int64)
    sp_of = lambda v: cpsp.csr_matrix(cp.asarray(rng.choice(v, (nr, nc)), cp.float32))
    p0 = _wr.pack_records(sp_of([0.0, 1.0, 1.0001, 1.0002]), lbl[:nr], bnd)[0]
    p1 = _wr.pack_records(sp_of([0.0, -1.0, 0.25, 2.0, 16.0]), lbl[nr : 2 * nr], bnd)[0]
    p2 = _wr.csc_records(cp.asarray(rng.uniform(0.1, 10.0, (nr, nc)), cp.float32), cp.asarray(lbl[2 * nr :]))
    assert p0[3] > 0 and p0[2].size == 1 and p1[3] > 0 and p1[2].size > 1 and p2[3] == 0
    blks = [_wr._host_part(p) for p in (p0, p1, p2)]
    rg2 = _rg_ctx(len(lbl), np.bincount(lbl, minlength=3), pts=True)
    expected = _wr.rank_records([p0, p1, p2], 0, nc, rg2, U_OPTS)
    actual, failed = _wr._rank_columns(blks, rg2, U_OPTS, budget=80_000)
    assert not failed.any()
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got, want.get())


@pytest.mark.parametrize("failure", ["projection", "rank", None])
def test_rank_window_release(monkeypatch, failure):
    from distributed import Future

    pf, rf = [], []
    status = "error" if failure == "projection" else "finished"

    def flush(keys):
        assert keys == [] and all(f.release.called for f in pf)

    cli = SimpleNamespace(
        scheduler=SimpleNamespace(identity=lambda **kw: {"workers": {w: {"status": "running"} for w in ("w0", "w1")}}),
        sync=lambda fn, **kw: fn(**kw),
        compute=lambda ts: [pf.append(f := Mock(spec=Future, status=status)) or f for _ in ts],
        submit=lambda *_a, **_k: rf.append(f := Mock(status="pending")) or f,
        gather=Mock(side_effect=MemoryError("window OOM")) if failure else list,
        who_has=Mock(side_effect=flush),
    )
    drain = Mock()
    monkeypatch.setattr("distributed.wait", drain)
    monkeypatch.setattr(_wd, "_checked", lambda _c, _w, op, fs: op(fs))
    win = da.from_array(np.ones((4, 4), np.float32), chunks=((2, 2), (4,)))
    with pytest.raises(MemoryError, match="window OOM") if failure else nullcontext():
        _wd._rank_dask_window(win, 2, None, {}, client=cli, workers=["w0", "w1"], compute_kw={})
    if failure == "projection":
        assert not rf and len(pf) == 2
    else:
        assert len(rf) == 2 and len(pf) == 4
    if failure == "rank":
        drain.assert_called_with(rf)
    assert all(f.release.call_count == 1 for f in (*rf, *pf))
    assert cli.who_has.call_count == int(failure is not None)


def test_wilcoxon_immediate_window_retry(dist_client, monkeypatch):
    values = np.random.default_rng(42).integers(0, 5, (96, 12)).astype(np.float32)
    obs = {"group": pd.Categorical(["a", "b"] * 48)}
    adata = AnnData(da.from_array(values, chunks=(24, -1)), obs=obs)
    kw = dict(method="wilcoxon", use="X", out=True, **U_OPTS)

    def fail(*args):
        raise OSError("transient rank failure")

    with monkeypatch.context() as patch, pytest.raises(OSError, match="transient rank") as failure:
        patch.setattr(_wd, "_rank_dask_batch", fail)
        rsc.tl.rank_genes_groups(adata, "group", **kw)
    actual = rsc.tl.rank_genes_groups(adata, "group", **kw)
    assert failure.value is not None
    _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw))


def test_wilcoxon_window_oom_cleanup(dist_client, monkeypatch):
    values = np.random.default_rng(42).integers(0, 5, (96, 12)).astype(np.float32)
    obs = {"group": pd.Categorical(["a", "b"] * 48)}
    adata = AnnData(da.from_array(values, chunks=(24, -1)), obs=obs)
    kw = dict(method="wilcoxon", use="X", out=True, **U_OPTS)
    rank = _wd._rank_dask_batch

    def limited(rows, *args):
        if rows[0].shape[1] > 6:
            raise MemoryError("window too wide")
        return rank(rows, *args)

    run = Mock(wraps=dist_client.run)
    monkeypatch.setattr(dist_client, "run", run)
    monkeypatch.setattr(_wd, "_rank_dask_batch", limited)
    actual = rsc.tl.rank_genes_groups(adata, "group", **kw)
    run.assert_any_call(_wd._reset_worker, workers=list(dist_client.nthreads()), on_error="ignore")
    _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw))


@pytest.mark.parametrize("kind", ["csr", "csc"])
def test_wilcoxon_coo_blocks_under_compressed_meta(client, kind):
    values = np.random.default_rng(42).integers(0, 5, (80, 12)).astype(np.float64)
    obs = {"group": pd.Categorical(["a", "b"] * 40)}
    matrix = getattr(cpsp, f"{kind}_matrix")(cp.asarray(values))
    x = da.from_array(matrix, chunks=(20, -1))
    x = x.map_blocks(lambda b: b.tocoo(), meta=x._meta)
    kw = dict(method="wilcoxon", use="X", out=True, **U_OPTS)
    with dask.config.set({"array.chunk-size": 2 * len(values) * 12}):
        actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
    _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(matrix, obs=obs), "group", **kw))


@pytest.mark.parametrize("budget", [256, 4096])
def test_wilcoxon_sample_coo_block(dist_client, monkeypatch, budget):
    # A small budget triggers sampling before packing reaches the COO block.
    # With a larger budget, the COO block rejects every window at once.
    values = np.random.default_rng(42).integers(1, 5, (96, 6)).astype(np.float32)
    obs = {"group": pd.Categorical(["a", "b"] * 48)}
    matrix = cpsp.csc_matrix(cp.asarray(values))
    x = da.from_array(matrix, chunks=(32, -1))
    x = x.map_blocks(lambda b, block_id=None: b.tocoo() if block_id[0] == 1 else b, meta=x._meta)
    sample = Mock(wraps=_wd._sample_gene_sizes)
    monkeypatch.setattr(_wd, "_sample_gene_sizes", sample)
    project = Mock(wraps=_wd._project_window)
    monkeypatch.setattr(_wd, "_project_window", project)
    cfg = {"rapids-singlecell.wilcoxon.batch-size": budget, "rapids-singlecell.wilcoxon.host-batch-size": 0}
    kw = dict(method="wilcoxon", use="X", out=True, pts=True, **U_OPTS)
    with dask.config.set(cfg), pytest.warns(UserWarning, match="windowed"):
        actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
    assert sample.call_count == int(budget == 256)
    project.assert_called_once()
    _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(matrix, obs=obs), "group", **kw))


@pytest.mark.parametrize("kind", ["csr", "csc"])
def test_wilcoxon_sparse_mask_large_groups(client, monkeypatch, kind):
    """Force the half-integer repair on windows crossing a sparse chunk boundary."""
    values = np.random.default_rng(42).integers(0, 5, (120, 21)).astype(np.float32)
    matrix = (csr_matrix if kind == "csr" else csc_matrix)(values)
    obs = {"group": pd.Categorical(["a", "b", "c"] * 40)}
    eager = AnnData(cp.asarray(values), obs=obs)
    lazy = AnnData(rsc.get.X_to_GPU(da.from_array(matrix, chunks=(30, 7))), obs=obs)
    monkeypatch.setattr(_wd, "_HALF_INTEGER_LIMIT", 10)
    with dask.config.set({"array.chunk-size": 6 * len(values) * 8}):
        for mask in (None, np.arange(21) % 3 != 0):
            kw = dict(method="wilcoxon", use="X", mask=mask, pts=True, out=True, **U_OPTS)
            _assert_eq(rsc.tl.rank_genes_groups(lazy, "group", **kw), rsc.tl.rank_genes_groups(eager, "group", **kw))


def test_wilcoxon_sparse_window_reads(client):
    """A sparse window should cover more genes than its dense equivalent."""
    rng = np.random.default_rng(0)
    values = ((rng.random((2000, 300)) < 0.05) * rng.integers(1, 5, (2000, 300))).astype(np.float32)
    x, reads = count_block_reads(da.from_array(csr_matrix(values), chunks=(200, -1)))
    obs = {"group": pd.Categorical(["a", "b"] * 1000)}
    kw = dict(method="wilcoxon", use="X", out=True, **U_OPTS)
    with dask.config.set({"array.chunk-size": 16 * len(values) * 8}):
        actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
    assert len(reads) <= 2 * x.numblocks[0] + 3
    _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(cp.asarray(values), obs=obs), "group", **kw))


def test_wilcoxon_local_sparse_probe_oom(client, monkeypatch):
    values = np.random.default_rng(42).integers(0, 5, (80, 20)).astype(np.float32)
    obs = {"group": pd.Categorical(["a", "b"] * 40)}
    x = da.from_array(csr_matrix(values), chunks=(40, -1))
    kw = dict(method="wilcoxon", use="X", out=True, **U_OPTS)
    probe = Mock(side_effect=cp.cuda.runtime.CUDARuntimeError(2))
    monkeypatch.setattr(_wd, "_sparse_batch_width", probe)
    with dask.config.set({"array.chunk-size": 2 * len(values) * 8}):
        actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
    probe.assert_called_once()
    _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw))


def test_wilcoxon_local_many_passes(client):
    x = da.from_array(csr_matrix(np.ones((80, 100), np.float32)), chunks=(40, -1))
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 40)})
    with dask.config.set({"array.chunk-size": 256}), pytest.warns(UserWarning, match="100 passes") as caught:
        rsc.tl.rank_genes_groups(adata, "group", method="wilcoxon", use="X", out=True)
    assert any(w.filename == __file__ for w in caught if "100 passes" in str(w.message))


@pytest.mark.parametrize("case", ["budget", "oom", "nonfinite", "persistent"])
def test_wilcoxon_record_window_retry(dist_client, monkeypatch, case):
    values = np.random.default_rng(42).integers(1, 5, (96, 12)).astype(np.float32)
    if case == "nonfinite":
        values[0, ::2] = np.inf
    obs = {"group": pd.Categorical(["a", "b"] * 48)}
    eager = AnnData(cp.asarray(values), obs=obs)
    lazy = AnnData(da.from_array(eager.X, chunks=(12, -1)), obs=obs)
    project, widths = _wd._project_window, []

    def track(x, codes, edges, **kwargs):
        widths.append(edges[-1] - edges[0])
        if case == "persistent" or (case != "budget" and len(widths) == 1):
            raise MemoryError
        return project(x, codes, edges, **kwargs)

    monkeypatch.setattr(_wd, "_project_window", track)
    if case != "budget":
        monkeypatch.setattr(_wd, "_DENSE_CSC_MAX_ENTRIES", 2 * 12)
    else:
        monkeypatch.setattr(_wd, "_rank_budgets", lambda *_: (16 * GIB, 0, 4096))
    kw = dict(method="wilcoxon", use="X", out=True, **U_OPTS)
    with pytest.warns(UserWarning) if case != "budget" else nullcontext() as caught:
        actual = rsc.tl.rank_genes_groups(lazy, "group", **kw)
    if case == "budget":
        assert widths[0] == 12 and widths[1] < 6  # Skip a half-width retry that cannot fit.
    else:
        assert any("one gene per pass" in str(w.message) for w in caught)
        if case == "persistent":
            assert widths == [2, 1]
        else:
            assert widths[:5] == [2, 1, 1, 1, 2]
    _assert_eq(actual, rsc.tl.rank_genes_groups(eager, "group", **kw))


def test_wilcoxon_first_sampled_window(dist_client, monkeypatch):
    # The empty first half fits easily. The second half triggers sampling,
    # and only three of its dense genes fit the 2000-byte record budget.
    values = cp.ones((96, 12), dtype=cp.float32)
    values[:, :6] = 0
    obs = {"group": pd.Categorical(["a", "b"] * 48)}
    x = da.from_array(values, chunks=(24, -1))
    project = Mock(wraps=_wd._project_window)
    monkeypatch.setattr(_wd, "_project_window", project)
    cfg = {"rapids-singlecell.wilcoxon.batch-size": 2000, "rapids-singlecell.wilcoxon.host-batch-size": 0}
    kw = dict(method="wilcoxon", use="X", out=True, **U_OPTS)
    with dask.config.set(cfg):
        actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
    assert [c.args[2].tolist() for c in project.call_args_list] == [[0, 6], [6, 12], [6, 9], [9, 12]]
    _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw))


def test_wilcoxon_skip_oversized_genes(monkeypatch):
    # Odd genes exceed the maximum per-worker estimate but fit the two
    # workers' combined budget beside an even gene. A gene cannot be split.
    values = cp.ones((96, 8), dtype=cp.float32)
    values[:, ::2] = 0
    values[::8, ::2] = 1
    obs = {"group": pd.Categorical(["a", "b"] * 48)}
    x = da.from_array(values, chunks=(24, -1))
    project = Mock(wraps=_wd._project_window)
    monkeypatch.setattr(_wd, "_project_window", project)
    cfg = {"rapids-singlecell.wilcoxon.batch-size": 384, "rapids-singlecell.wilcoxon.host-batch-size": 0}
    kw = dict(method="wilcoxon", use="X", out=True, **U_OPTS)
    with (
        Client(n_workers=2, threads_per_worker=1, processes=False, memory_limit=None, dashboard_address=None),
        dask.config.set(cfg),
        pytest.warns(UserWarning, match=r"Retrying Wilcoxon genes \[1, 3, 5, 7\]"),
    ):
        actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
    assert [c.args[2].tolist() for c in project.call_args_list] == [[0, 2, 4], [0, 1], [2, 3], [4, 5], [6, 7]]
    _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw))


def test_wilcoxon_pack_limits(monkeypatch):
    # All rows reside on the same worker. Four threads per worker are
    # available, but the memory budget permits only one pack per GPU.
    with Client(
        n_workers=2, threads_per_worker=4, processes=False, memory_limit=None, dashboard_address=None
    ) as client:
        values = cp.ones((96, 8), dtype=cp.float32)
        worker = next(iter(client.nthreads()))
        x = client.persist(da.from_array(values, chunks=(12, -1)), workers=[worker])
        wait(x)
        obs = {"group": pd.Categorical(["a", "b"] * 48)}
        checked, counts = _wd._checked, []

        def trace(client, workers, operation, futures):
            if isinstance(operation, as_completed):
                counts.append(len(futures))
            return checked(client, workers, operation, futures)

        monkeypatch.setattr(_wd, "_checked", trace)
        kw = dict(method="wilcoxon", use="X", out=True, **U_OPTS)
        for budget, limit in [(3 * 12 * 8 * 4, 1), (2**20, 2)]:
            counts.clear()
            monkeypatch.setattr(_wd, "_rank_budgets", lambda *_, budget=budget: (budget, 0, GIB))
            actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
            assert max(counts) == limit
            _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw))


def test_wilcoxon_replicated_blocks(monkeypatch):
    from distributed import get_worker

    def piece_location(*args):
        return get_worker().address

    monkeypatch.setattr(_wd, "_piece", piece_location)
    with Client(
        n_workers=2, threads_per_worker=1, processes=False, memory_limit=None, dashboard_address=None
    ) as client:
        workers = list(client.nthreads())
        x = client.persist(da.from_array(cp.ones((32, 4), dtype=cp.float32), chunks=(16, -1)))
        client.replicate(x)
        codes = da.zeros((32, 1), dtype=np.uint16, chunks=(16, 1))
        locations = {(x.name, i, 0): workers for i in range(2)}
        cols, _ = _wd._project_window(
            x, codes, [0, 2, 4], client=client, workers=workers, concurrency=2, budget=2**20, locations=locations
        )
        for owner, parts in zip(workers, cols, strict=True):
            locations = client.who_has(parts)
            assert all(owner in locations[part.key] for part in parts)
            assert sorted(client.gather(parts)) == sorted(workers)


@pytest.mark.parametrize("on_host", [False, True])
def test_wilcoxon_retire_finished_pack_worker(monkeypatch, on_host):
    # One shard, two packing workers. Consume the second receipt first,
    # then retire that worker while the first receipt is still pending.
    checked = _wd._checked

    def finish_last(client, pinned, operation, futures):
        if isinstance(operation, as_completed):
            if len(futures) == 1:
                client.retire_workers(workers=workers[1:])
                assert pinned() == {workers[0]}
            rec = next(reversed(futures))
            return rec, rec.result()
        return checked(client, pinned, operation, futures)

    monkeypatch.setattr(_wd, "_checked", finish_last)
    with Client(
        n_workers=2, threads_per_worker=1, processes=False, memory_limit=None, dashboard_address=None
    ) as client:
        workers = list(client.nthreads())
        x = da.from_array(cp.ones((24, 1), dtype=cp.float32), chunks=(12, -1))
        codes = da.zeros_like(x, dtype=np.uint16)
        cols, _ = _wd._project_window(
            x, codes, [0, 1], client=client, workers=workers, concurrency=2, budget=2**20, on_host=on_host
        )
        assert [p[0][-1] for p in client.gather(cols[0])] == [12, 12]


def test_wilcoxon_host_reservation_dependency(monkeypatch):
    from distributed import Event

    # Three rows run on workers 0, 1, 0. Only worker 0 owns a gene shard.
    # Worker 1 must stay until worker 0 consumes its reservation.
    checked, reservations = _wd._checked, []

    def reserve_after(event, *args):
        assert event.wait(timeout=10)
        return _wd._reserve(*args)

    def submit(func, *args, **kwargs):
        if func is not _wd._reserve:
            return original(func, *args, **kwargs)
        if len(reservations) == 2:
            func, args = reserve_after, (gate, *args)
        reservations.append(original(func, *args, **kwargs))
        return reservations[-1]

    def in_order(client, pinned, operation, futures):
        if isinstance(operation, as_completed):
            if len(futures) == 1:
                assert pinned() == set(workers[:2])
                gate.set()
                reservations[-1].result()
                assert pinned() == {workers[0]}
            rec = next(iter(futures))
            return rec, rec.result()
        return checked(client, pinned, operation, futures)

    monkeypatch.setattr(_wd, "_checked", in_order)
    with Client(
        n_workers=3, threads_per_worker=2, processes=False, memory_limit=None, dashboard_address=None
    ) as client:
        gate, original = Event(client=client), client.submit
        monkeypatch.setattr(client, "submit", submit)
        workers = list(client.nthreads())
        x = da.from_array(cp.ones((36, 1), dtype=cp.float32), chunks=(12, -1))
        codes = da.zeros_like(x, dtype=np.uint16)
        _wd._project_window(x, codes, [0, 1], client=client, workers=workers, concurrency=2, budget=2**20, on_host=True)
        assert gate.is_set()


@pytest.mark.parametrize("dense_left", [False, True])
def test_wilcoxon_host_split_nondefault_client(monkeypatch, dense_left):
    """Keep the first half even if already submitted rows exceed the initial reservation."""
    values = np.random.default_rng(11).integers(1, 6, size=(96, 12)).astype(np.float32)
    # Each worker receives 232 bytes per dense half. Row five exceeds the
    # initial reservation, but all eight left halves fit the full budget.
    if not dense_left:
        values[:, [2, 5]] = 0
        values[::3, [1, 4]] = 0
    budget = 8 * 232 if dense_left else 2100
    obs = {"group": pd.Categorical(["a", "b", "c"] * 32)}
    kw = {"method": "wilcoxon", "use": "X", "out": True}
    with (
        Client(
            n_workers=2,
            threads_per_worker=2,
            processes=False,
            memory_limit=None,
            dashboard_address=None,
            set_as_default=False,
        ) as client,
        dask.config.set({"scheduler": client, "rapids-singlecell.wilcoxon.host-batch-size": budget}),
    ):
        project = Mock(wraps=_wd._project_window)
        monkeypatch.setattr(_wd, "_project_window", project)
        for dtype in (cp.float32, cp.float64):
            eager = AnnData(cp.asarray(values, dtype=dtype), obs=obs)
            lazy = AnnData(da.from_array(eager.X, chunks=(12, -1)), obs=obs)
            expected = rsc.tl.rank_genes_groups(eager, "group", **kw)
            _assert_eq(rsc.tl.rank_genes_groups(lazy, "group", **kw), expected)
            _assert_eq(rsc.tl.rank_genes_groups(lazy, "group", **kw, multi_gpu=True), expected)
        # Neither float32 call should project the left half a second time.
        assert [c.args[2].tolist() for c in project.call_args_list] == [[0, 3, 6, 9, 12], [6, 9, 12]] * 2


def test_wilcoxon_releases_failed_reservation(dist_client, monkeypatch, tmp_path):
    """A failed pack must not poison the same projection in the next call."""
    marker = tmp_path / "attempted"
    original = _wd._pack_row

    def fail_once(x, codes, *, edges):
        if not marker.exists():
            marker.touch()
            raise OSError("injected pack failure")
        return original(x, codes, edges=edges)

    monkeypatch.setattr(_wd, "_pack_row", fail_once)
    obs = {"group": pd.Categorical(["a", "b"] * 48)}
    eager = AnnData(cp.asarray(np.random.default_rng(8).random((96, 13), dtype=np.float32)), obs=obs)
    lazy = AnnData(da.from_array(eager.X, chunks=(24, -1)), obs=obs)
    kw = {"method": "wilcoxon", "use": "X", "out": True}
    with dask.config.set({"rapids-singlecell.wilcoxon.host-batch-size": "1 MiB"}):
        with pytest.raises(OSError, match="injected pack failure") as failure:
            rsc.tl.rank_genes_groups(lazy, "group", **kw)
        # Keep the traceback alive until the same keys have been recomputed.
        _assert_eq(rsc.tl.rank_genes_groups(lazy, "group", **kw), rsc.tl.rank_genes_groups(eager, "group", **kw))
        assert failure.value is not None


@pytest.mark.parametrize(("kind", "width"), [("dense", 1), ("csr", 2), ("csc", 3)])
def test_wilcoxon_rejected_ranges(dist_client, monkeypatch, kind, width):
    x = cp.asarray(np.random.default_rng(42).integers(0, 5, (96, 9)), dtype=cp.float32)
    x[0, [1, 5, 6]] = cp.inf
    source = x if kind == "dense" else getattr(cpsp, f"{kind}_matrix")(x)
    obs = {"group": pd.Categorical(["a", "b"] * 48)}
    lazy = AnnData(da.from_array(source, chunks=(24, -1), asarray=False), obs=obs)
    rank = Mock(wraps=_wd._rank_dask_window)
    monkeypatch.setattr(_wd, "_rank_dask_window", rank)
    kw = dict(method="wilcoxon", use="X", out=True, pts=True, **U_OPTS)
    with (
        dask.config.set({"array.chunk-size": width * len(x) * (4 if kind == "dense" else 8)}),
        pytest.warns(UserWarning, match="Retrying Wilcoxon") as caught,
    ):
        actual = rsc.tl.rank_genes_groups(lazy, "group", **kw)
    retries = [w for w in caught if "Retrying Wilcoxon" in str(w.message)]
    assert len(retries) == 1 and retries[0].filename == __file__ and "[1, 5, 6]" in str(retries[0].message)
    assert [c.args[0].shape[1] for c in rank.call_args_list] == [min(width, 3 - i) for i in range(0, 3, width)]
    _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw))


@pytest.mark.parametrize(("budget", "advice"), [(GIB, "array.chunk-size.*above"), (640, "caps each batch at")])
def test_wilcoxon_distributed_many_passes(dist_client, monkeypatch, budget, advice):
    x = da.from_array(np.ones((80, 100), np.float64), chunks=(40, -1))
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 40)})
    # Specify the default in bytes. One eighth of the pool fits one gene.
    monkeypatch.setattr(_wd, "_rank_budgets", lambda *_: (budget, 0, 8 * len(x) * x.itemsize))
    monkeypatch.setattr(_wd, "_rank_dask_window", Mock(side_effect=RuntimeError("stop after warning")))
    with (
        dask.config.set({"array.chunk-size": 128 * 2**20}),
        pytest.warns(UserWarning, match=f"100 passes.*{advice} 640 bytes"),
        pytest.raises(RuntimeError, match="stop after warning"),
    ):
        rsc.tl.rank_genes_groups(adata, "group", method="wilcoxon", use="X", out=True)


@pytest.mark.parametrize("path", ["genes", "window", "pack", "rank"])
def test_wilcoxon_retiring_worker(monkeypatch, path):
    """A retiring worker remains registered but cannot accept new pinned jobs."""

    def retire(worker, dask_scheduler):
        dask_scheduler.handle_worker_status_change("closing_gracefully", worker, stimulus_id="retire-test")

    with Client(
        n_workers=2, threads_per_worker=1, processes=False, memory_limit=None, dashboard_address=None
    ) as client:
        values = cp.asarray(
            np.random.default_rng(42).integers(0, 5, (96, 16)), dtype=cp.float64 if path == "window" else cp.float32
        )
        obs = {"group": pd.Categorical(["a", "b", "c"] * 32)}
        x = da.from_array(values, chunks=(-1, 4) if path == "genes" else (12, -1))
        target = "_project_window" if path == "rank" else "_share_array_data"
        original = getattr(_wd, target)
        worker = next(iter(client.nthreads()))

        def start_retirement(*args, **kwargs):
            result = original(*args, **kwargs)
            client.run_on_scheduler(retire, worker)
            monkeypatch.setattr(_wd, target, original)
            return result

        monkeypatch.setattr(_wd, "_WORKER_POLL_SECONDS", 0.05)
        monkeypatch.setattr(_wd, target, start_retirement)
        kw = dict(method="wilcoxon", use="X", out=True, pts=True, **U_OPTS)
        with dask.config.set({"array.chunk-size": 4 * len(values) * values.itemsize}):
            actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
        assert _wd._scheduler_workers(client)[worker]["status"] == "closing_gracefully"
        _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw))


@pytest.mark.parametrize("cls", [cp.asarray, cpsp.csr_matrix, cpsp.csc_matrix], ids=["dense", "csr", "csc"])
def test_wilcoxon_packs_only_selected_groups(dist_client, monkeypatch, cls):
    data = cp.asarray(np.random.default_rng(42).integers(0, 5, (96, 8)), dtype=cp.float32)
    data[0, 0] = cp.inf  # The omitted group should never trigger fallback.
    values = cls(data)
    obs = {"group": pd.Categorical(["c"] * 24 + ["a", "b", "c"] * 24)}
    kw = dict(method="wilcoxon", use="X", out=True, groups=["b"], reference="a", pts=True, **U_OPTS)
    expected = rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw)
    x = da.from_array(values, chunks=(24, -1), asarray=False)
    project = Mock(wraps=_wd._project_window)
    monkeypatch.setattr(_wd, "_project_window", project)
    monkeypatch.setattr(_wd, "_rank_dask_window", Mock(side_effect=AssertionError("unexpected fallback")))
    actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
    assert project.call_args.args[0].chunks[0] == (0, 16, 16, 16)
    _assert_eq(actual, expected)


def test_wilcoxon_projected_worker_loss(monkeypatch):
    from distributed import get_worker

    def rank(pieces):
        return get_worker().address, sum(pieces)

    monkeypatch.setattr(_wr, "_rank_columns", rank)
    with Client(
        n_workers=3, threads_per_worker=1, processes=False, memory_limit=None, dashboard_address=None
    ) as client:
        workers = list(client.nthreads())
        parts = [[client.submit(int, i, workers=[w], pure=False)] for i, w in enumerate(workers)]
        wait(parts)
        client.retire_workers(workers=workers[:1])

        # A graceful handoff preserves input order and the two surviving owners.
        result = _wd._rank_on_workers(client, workers, rank, parts)
        assert result[0][0] in workers[1:] and result[0][1] == 0
        assert result[1:] == [(workers[1], 1), (workers[2], 2)]

        # An unreplicated pinned piece cannot be recomputed after abrupt loss.
        parts[0].append(client.submit(int, 3, workers=workers[:1], pure=False))
        monkeypatch.setattr(_wd, "_gather", Mock(side_effect=AssertionError("would block on a lost piece")))
        with pytest.raises(RuntimeError, match="Wilcoxon lost Dask workers"):
            _wd._rank_on_workers(client, workers, rank, parts)


def test_wilcoxon_lost_template(monkeypatch):
    values = np.random.default_rng(42).random((96, 8))
    obs = {"group": pd.Categorical(["a", "b"] * 48)}
    kw = dict(method="wilcoxon", use="X", out=True, **U_OPTS)
    window = _wd._rank_dask_window

    def lose_template(x, width, template, *args, client, **kwargs):
        wait(template)
        # Like the active memory manager, leave just one replica, then lose it.
        client.replicate([template], n=1)
        (owner,) = client.who_has([template])[template.key]
        worker = next(w for w in client.cluster.workers.values() if w.address == owner)
        client.sync(worker.close)
        monkeypatch.setattr(_wd, "_rank_dask_window", window)
        return window(x, width, template, *args, client=client, **kwargs)

    monkeypatch.setattr(_wd, "_rank_dask_window", lose_template)
    with Client(n_workers=2, threads_per_worker=1, processes=False, memory_limit=None, dashboard_address=None):
        x = da.from_array(values, chunks=(24, -1))
        actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
    _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw))


def test_wilcoxon_idle_worker_retirement(monkeypatch):
    # A single full-height chunk leaves one worker idle during ranking.
    with Client(
        n_workers=2, threads_per_worker=1, processes=False, memory_limit=None, dashboard_address=None
    ) as client:
        values = cp.asarray(np.random.default_rng(7).random((96, 4), dtype=np.float32))
        obs = {"group": pd.Categorical(["a", "b"] * 48)}
        adata = AnnData(da.from_array(values, chunks=(-1, -1)), obs=obs)
        checked = _wd._checked

        def retire(client, workers, operation, futures):
            if isinstance(operation, as_completed):
                ((_, owner, _),) = futures.values()
                (idle,) = set(client.nthreads()) - {owner}
                client.retire_workers(workers=[idle])
                assert idle not in workers()
            return checked(client, workers, operation, futures)

        monkeypatch.setattr(_wd, "_checked", retire)
        kw = dict(method="wilcoxon", use="X", out=True, **U_OPTS)
        actual = rsc.tl.rank_genes_groups(adata, "group", **kw)
        assert len(client.nthreads()) == 1
        _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw))


def test_wilcoxon_in_distributed_task():
    def rank():
        x = da.from_array(np.ones((8, 2), dtype=np.float32), chunks=(4, -1))
        adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 4)})
        return rsc.tl.rank_genes_groups(adata, "group", method="wilcoxon", use="X", out=True)

    # A spare thread keeps a regression from deadlocking the test.
    with (
        Client(n_workers=1, threads_per_worker=2, processes=False, memory_limit=None, dashboard_address=None) as client,
        pytest.raises(ValueError, match="inside a Dask task"),
    ):
        client.submit(rank).result(timeout=10)


@pytest.mark.parametrize("status", ["paused", "closing_gracefully", None])
def test_wilcoxon_lost_worker(dist_client, monkeypatch, status):
    # A worker can remain registered but stop accepting pinned tasks.
    monkeypatch.setattr(_wd, "_WORKER_POLL_SECONDS", 0.02)
    lost = "tcp://127.0.0.1:1"
    future = dist_client.submit(int, 42, workers=[lost], pure=False)
    polls = 0
    if status:

        async def paused_workers(**kwargs):
            nonlocal polls
            polls += 1
            # A paused worker can still be finishing a long-running rank.
            metrics = {"task_counts": {"executing": int(polls <= 6)}}
            info = {"status": status, "metrics": metrics}
            if status == "paused":
                # A disk spill can block six heartbeats after the first idle poll.
                info["last_seen"] = 7 if 8 <= polls <= 13 else polls
            return {"workers": {lost: info}}

        monkeypatch.setattr(dist_client.scheduler, "identity", paused_workers)
    with pytest.raises(RuntimeError, match=status or "lost Dask workers") as error:
        _wd._checked(dist_client, [lost], dist_client.gather, [future])
    assert polls == {"paused": 17, "closing_gracefully": 11, None: 0}[status]
    assert ("Check worker memory" in str(error.value)) == (status == "paused")
    assert future.cancelled()


@pytest.mark.parametrize(
    ("oom", "on_host", "wave"), [(False, False, False), (True, False, False), (False, True, False), (False, True, True)]
)
def test_wilcoxon_projection_drain(dist_client, monkeypatch, *, oom, on_host, wave):
    """Drain before retrying an OOM. Never cancel intermediate pieces on worker loss."""
    monkeypatch.setattr(_wd, "_WORKER_POLL_SECONDS", 0.02)
    values = cp.ones((96, 4), dtype=cp.float32)
    x = dist_client.persist(da.from_array(cpsp.csr_matrix(values) if wave else values, chunks=(24, -1)))
    wait(x)
    caller_keys = set(dist_client.futures)
    codes = da.zeros((96, 1), dtype=np.uint16, chunks=(24, 1))
    lost = "tcp://127.0.0.1:1"
    blocked = dist_client.submit(int, 42, workers=[lost], pure=False)
    checked, drained = _wd._checked, []
    cancel = Mock(wraps=dist_client.cancel)

    def intercept(client, workers, operation, futures, **kwargs):
        if operation is wait:
            drained.append(True)
            if not oom:
                # Lose a worker during the first wave or the final discard wait.
                workers, futures = [lost], [*futures, blocked]
        elif oom:
            raise MemoryError("packing")
        return checked(client, workers, operation, futures, **kwargs)

    monkeypatch.setattr(_wd, "_checked", intercept)
    monkeypatch.setattr(dist_client, "cancel", cancel)
    with pytest.raises(
        MemoryError if oom else RuntimeError, match="packing" if oom else "lost Dask workers"
    ) as failure:
        _wd._project_window(
            x,
            codes,
            [0, 4],
            client=dist_client,
            workers=list(dist_client.nthreads()),
            concurrency=2,
            on_host=on_host,
            state={"wave": wave},
            budget=2**20 if on_host else 1,
        )
    blocked.release()
    assert drained == [True]
    cancel.assert_not_called()
    if on_host:
        # A retained traceback must not hold packed data on surviving workers.
        dist_client.who_has([])
        assert failure.value is not None and set(dist_client.futures) == caller_keys
    cp.testing.assert_array_equal(x.compute().toarray() if wave else x.compute(), values)


def test_wilcoxon_split_releases_replayed_rows(dist_client, monkeypatch):
    # Each left half needs 232 bytes per row block. The split forces a replay
    # of rows that exceeded the initial half-budget before the right was dropped.
    x = da.from_array(cp.ones((96, 6), dtype=cp.float32), chunks=(12, -1))
    codes = da.zeros((96, 1), dtype=np.uint16, chunks=(12, 1))
    checked, replayed = _wd._checked, []
    caller_keys = set(dist_client.futures)

    def lose_worker(client, workers, operation, futures):
        if operation is wait:
            if isinstance(futures[0], list):
                raise RuntimeError("lost worker in final drain")
            replayed.append(True)
        return checked(client, workers, operation, futures)

    monkeypatch.setattr(_wd, "_checked", lose_worker)
    with pytest.raises(RuntimeError, match="lost worker in final drain") as failure:
        _wd._project_window(
            x,
            codes,
            [0, 3, 6],
            client=dist_client,
            workers=[next(iter(dist_client.nthreads()))] * 2,
            concurrency=4,
            budget=8 * 232,
            on_host=True,
            early_abort=True,
        )
    dist_client.who_has([])
    assert replayed and failure.value is not None
    assert set(dist_client.futures) == caller_keys


def test_wilcoxon_oom_lost_worker(dist_client, monkeypatch):
    x = da.from_array(cp.ones((96, 4), dtype=cp.float32), chunks=(24, -1))
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 48)})
    run = Mock(wraps=dist_client.run)
    monkeypatch.setattr(dist_client, "run", run)

    def lose_worker(*args, **kwargs):
        monkeypatch.setattr(_wd, "_scheduler_workers", lambda _: {})
        raise MemoryError

    monkeypatch.setattr(_wd, "_project_window", lose_worker)
    with pytest.raises(RuntimeError, match="Wilcoxon lost Dask workers"):
        rsc.tl.rank_genes_groups(adata, "group", method="wilcoxon", use="X", out=True)
    assert all(c.args[0] is not _wd._reset_worker for c in run.call_args_list)


def test_wilcoxon_single_gpu_records(dist_client, monkeypatch):
    x = da.from_array(cp.ones((96, 4), dtype=cp.float32), chunks=(24, -1))
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 48)})
    records = Mock(wraps=_wd.rank_record_windows)
    monkeypatch.setattr(_wd, "rank_record_windows", records)
    # A periodic client refresh can temporarily leave its cache empty.
    monkeypatch.setattr(dist_client, "scheduler_info", lambda **kw: {"workers": {}})
    for selection in (True, [0]):
        rsc.tl.rank_genes_groups(adata, "group", method="wilcoxon", use="X", out=True, multi_gpu=selection)
    assert records.call_count == 2


def test_wilcoxon_empty_rest_pts():
    ctx = _rg_ctx(8, [8], pts=True)
    with np.errstate(invalid="raise"):
        stats = _wr._record_stats([np.zeros((1, 2))] * 3 + [np.array([[2, 8]])], ctx)
    np.testing.assert_array_equal(stats["pts"], [[0.25, 1.0]])
    assert np.isnan(stats["pts_rest"]).all()


@pytest.mark.parametrize("chunks", [(-1, 4), (24, -1)])
def test_wilcoxon_result_fetch_failure(dist_client, monkeypatch, chunks):
    x = da.from_array(cp.ones((96, 8), dtype=cp.float32), chunks=chunks)
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 48)})
    monkeypatch.setattr(dist_client, "_gather_remote", AsyncMock(side_effect=OSError("fetch failed")))
    with pytest.raises(OSError, match="fetch failed"):
        rsc.tl.rank_genes_groups(adata, "group", method="wilcoxon", use="X", out=True)


def test_wilcoxon_cancelled_future(dist_client):
    completed = as_completed(loop=dist_client.loop)
    job = dist_client.submit(int, 42, workers=["tcp://127.0.0.1:1"], pure=False)
    completed.add(job)
    dist_client.cancel(job)
    with pytest.raises(FutureCancelledError):
        _wd._checked(dist_client, list(dist_client.nthreads()), completed, {job: None})


def test_wilcoxon_requires_running_gpu_worker(dist_client, monkeypatch):
    x = da.from_array(np.ones((60, 8), np.float32), chunks=(20, -1))
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 30)})
    kw = {"method": "wilcoxon", "use": "X", "out": True}
    with pytest.raises(ValueError, match="Invalid GPU device"):
        rsc.tl.rank_genes_groups(adata, "group", **kw, multi_gpu=[-1])
    for workers in ({}, {"w": {"status": "paused"}}):
        identity = AsyncMock(return_value={"workers": workers})
        monkeypatch.setattr(dist_client.scheduler, "identity", identity)
        with pytest.raises(RuntimeError, match="running Dask worker"):
            rsc.tl.rank_genes_groups(adata, "group", **kw)
        identity.assert_any_await(n_workers=-1)
    monkeypatch.setattr(cp.cuda.runtime, "getDeviceCount", lambda: 0)
    with pytest.raises(RuntimeError, match="No GPU on w"):
        _wd._worker_rank_memory(SimpleNamespace(address="w"))


@pytest.mark.parametrize("path", ["packed", "window", "genes"])
def test_wilcoxon_submits_source_once(dist_client, path):
    values = np.random.default_rng(42).integers(0, 5, (900, 90)).astype(np.float32)
    matrix = csr_matrix(values)
    x = da.from_array(matrix, chunks=(-1, 15) if path == "genes" else (150, -1))
    if path != "window":
        x = rsc.get.X_to_GPU(x)
    obs = {"group": pd.Categorical(["a", "b", "c"] * 300)}
    kw = dict(method="wilcoxon", use="X", out=True, **U_OPTS)
    expected = rsc.tl.rank_genes_groups(AnnData(cp.asarray(values), obs=obs), "group", **kw)
    cfg = {"distributed.admin.large-graph-warning-threshold": "128 KiB", "array.chunk-size": "240 KiB"}
    for _ in range(2):
        with dask.config.set(cfg), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
        assert sum("Sending large graph" in str(w.message) for w in caught) <= 1
        _assert_eq(result, expected)


@pytest.mark.parametrize("chunks", [(-1, 9), (24, -1)])
def test_wilcoxon_retry_gpu_allocation(client, monkeypatch, chunks):
    from weakref import ref

    values = np.random.default_rng(7).integers(0, 5, (96, 27)).astype(np.float64)
    obs = {"group": pd.Categorical(["a", "b", "c"] * 32)}
    x = da.from_array(values, chunks=chunks)
    kw = dict(method="wilcoxon", use="X", out=True, pts=True, **U_OPTS)
    rank, widths, scratch = _wd._rank_dask_batch, [], []

    def fail_once(rows, *args, **kwargs):
        widths.append(rows[0].shape[1])
        if len(widths) == 1:
            # A stored exception forms a traceback cycle holding GPU scratch.
            buf = cp.empty(32)
            scratch.append(ref(buf))
            error = cp.cuda.runtime.CUDARuntimeError(2)
            raise error
        assert scratch[0]() is None
        return rank(rows, *args, **kwargs)

    monkeypatch.setattr(_wd, "_rank_dask_batch", fail_once)
    with dask.config.set({"array.chunk-size": 8 * len(values) * values.itemsize}):
        actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
    assert widths[1] < widths[0]
    assert max(widths[2:]) > widths[1]
    _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(cp.asarray(values), obs=obs), "group", **kw))


def test_wilcoxon_shares_memmap_copy(dist_client, tmp_path):
    from distributed import futures_of

    data = np.memmap(tmp_path / "data.bin", dtype=np.float32, mode="w+", shape=(32, 8))
    data[:] = np.arange(8)
    mapped = da.Array({("mapped", 0, 0): data}, "mapped", chunks=((32,), (8,)), dtype=data.dtype)
    assert _wd._share_array_data(mapped, dist_client) is mapped

    # from_array has already copied the whole mapping into a single literal.
    x = da.from_array(data, chunks=(8, -1))
    shared = _wd._share_array_data(x, dist_client)
    assert len(futures_of(shared)) == 1
    np.testing.assert_array_equal(shared.compute(), data)


def test_wilcoxon_masked_block_locations():
    with Client(
        n_workers=2, threads_per_worker=1, processes=False, memory_limit=None, dashboard_address=None
    ) as client:
        x = client.persist(da.from_array(cp.ones((32, 8), dtype=cp.float32), chunks=(8, -1)))
        wait(x)
        masked = x[:, np.arange(8) % 2 == 0]
        locations = _wd._block_locations(client, masked, client.nthreads())
        assert locations == {(masked.name, i, j): owners for (_, i, j), owners in client.who_has(x).items()}


def test_wilcoxon_shares_only_selected_chunks(dist_client):
    from distributed import futures_of

    x = da.from_array(np.ones((100, 8), np.float32), chunks=(10, -1))[:10]
    shared = _wd._share_array_data(x, dist_client)
    assert len(futures_of(shared)) == 1
    assert not futures_of(x)
    np.testing.assert_array_equal(shared.compute(), np.ones(x.shape))


def test_wilcoxon_closes_batches_on_assembly_error(dist_client, monkeypatch):
    x = da.from_array(cp.ones((96, 8), dtype=cp.float32), chunks=(24, -1))
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 48)})
    closed = []

    def batches(*args, **kwargs):
        try:
            yield 0, {"scores": np.empty((2, 9))}
        finally:
            closed.append(True)

    monkeypatch.setattr(_wd, "rank_record_windows", batches)
    with pytest.raises(ValueError, match="broadcast") as failure:
        rsc.tl.rank_genes_groups(adata, "group", method="wilcoxon", use="X", out=True)
    assert failure.value is not None and closed


def test_wilcoxon_releases_rank_futures(dist_client, monkeypatch):
    values = np.ones((96, 8), np.float64)
    source = dist_client.persist(da.from_array(values, chunks=(24, -1)))
    caller_keys = set(dist_client.futures)
    x = source + da.from_array(values * 2, chunks=source.chunks)
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 48)})
    monkeypatch.setattr(_wd, "_rank_dask_window", Mock(side_effect=OSError("injected window failure")))
    with pytest.raises(OSError, match="injected window failure") as failure:
        rsc.tl.rank_genes_groups(adata, "group", method="wilcoxon", use="X", out=True)
    # Flush pending release callbacks while the traceback still holds the rank graph.
    dist_client.who_has([])
    assert failure.value is not None
    assert set(dist_client.futures) == caller_keys
    np.testing.assert_array_equal(source.compute(), values)


def test_wilcoxon_transformed_block_locations(dist_client):
    x = dist_client.persist(da.from_array(cp.ones((32, 8), dtype=cp.float32), chunks=(8, -1)))
    wait(x)
    transformed = da.log1p(x)[:, [0, 3]]
    locations = _wd._block_locations(dist_client, transformed, dist_client.nthreads())
    assert locations == {(transformed.name, i, j): list(owners) for (_, i, j), owners in dist_client.who_has(x).items()}


@pytest.mark.parametrize("shuffle", [False, True])
def test_wilcoxon_shared_row_dependencies(monkeypatch, shuffle):
    """Only the final pack is tied to a lane, even when several rows share reads."""

    def placement(dask_scheduler):
        return {k: t.worker_restrictions for k, t in dask_scheduler.tasks.items() if isinstance(k, tuple)}

    with Client(
        n_workers=2, threads_per_worker=1, processes=False, memory_limit=None, dashboard_address=None
    ) as client:
        workers = list(client.nthreads())
        x = da.ones((128, 4), chunks=(16, -1), dtype=np.float32)
        x = x[np.random.default_rng(42).permutation(128)] if shuffle else x.rechunk({0: 24})
        x = x.map_blocks(lambda a: cpsp.csr_matrix(cp.asarray(a)), meta=cpsp.csr_matrix((0, 0), dtype=np.float32))
        codes = da.zeros((128, 1), dtype=np.uint16, chunks=(x.chunks[0], 1))
        checked, observed = _wd._checked, []

        def inspect_wave(client, pinned, operation, futures):
            result = checked(client, pinned, operation, futures)
            if operation is wait and not observed:
                restrictions = client.run_on_scheduler(placement)
                observed.append(restrictions)
                # Recomputing a completed row after worker loss can stall the entire wave.
                assert pinned() == set(workers)
            return result

        monkeypatch.setattr(_wd, "_checked", inspect_wave)
        kwargs = {"client": client, "workers": workers, "concurrency": 2, "budget": 2**20}
        _wd._project_window(x, codes, [0, 4], **kwargs, on_host=True, state={"wave": True})
        deps = observed[0]
        packs = [ws for k, ws in deps.items() if "_pack_row" in k[0]]
        assert packs and all(packs) and set.union(*packs) == set(workers)
        assert any(not ws for ws in deps.values())
        assert all(not ws for k, ws in deps.items() if "_pack_row" not in k[0])


def test_wilcoxon_interrupt_during_receipt_submission(dist_client, monkeypatch):
    x = da.from_array(cp.ones((48, 4), dtype=cp.float32), chunks=(12, -1))
    codes = da.zeros((48, 1), dtype=np.uint16, chunks=(12, 1))
    before = set(dist_client.futures)
    submit = dist_client.submit

    def interrupt(func, *args, **kwargs):
        if func is _wd._receipt:
            raise KeyboardInterrupt
        return submit(func, *args, **kwargs)

    monkeypatch.setattr(dist_client, "submit", interrupt)
    with pytest.raises(KeyboardInterrupt) as failure:
        _wd._project_window(
            x, codes, [0, 4], client=dist_client, workers=list(dist_client.nthreads()), concurrency=2, budget=2**20
        )
    dist_client.who_has([])
    assert failure.value is not None and set(dist_client.futures) == before


@pytest.mark.parametrize("fuse", [False, True])
def test_wilcoxon_gene_chunk_read_placement(monkeypatch, fuse):
    from distributed import get_worker

    @dask.delayed(pure=False)
    def read(_shared):
        return cp.full((96, 4), get_worker().name, dtype=cp.float32)

    def rank(block, *_):
        return int(block[0, 0]), get_worker().name

    monkeypatch.setattr(_wd, "_rank_gene_chunk", rank)
    with (
        Client(n_workers=2, threads_per_worker=1, processes=False, memory_limit=None, dashboard_address=None) as client,
        dask.config.set({"optimization.fuse.active": fuse}),
    ):
        workers = list(client.nthreads())
        # A shared dependency otherwise attracts both full-height reads to one GPU.
        shared = client.scatter(np.ones(10000), workers=workers[:1])
        x = da.concatenate([da.from_delayed(read(shared), (96, 4), np.float32) for _ in workers], axis=1)
        jobs = _wd._rank_dask_gene_chunks(x, None, None, {}, client=client, workers=workers, compute_kw={})
        assert sorted(pair for _, pair in jobs) == [(0, 0), (1, 1)]


def test_wilcoxon_budget_excludes_stored_blocks(dist_client):
    # Persisted input occupies the pool that the rank would otherwise claim.
    def store_and_measure(dask_worker):
        before = _wd._worker_rank_memory(dask_worker)[0][0]
        dask_worker.data["rank-budget"] = cpsp.csr_matrix(cp.ones((256, 1024), dtype=cp.float32))
        try:
            return before - _wd._worker_rank_memory(dask_worker)[0][0]
        finally:
            del dask_worker.data["rank-budget"]

    (held,) = dist_client.run(store_and_measure).values()
    assert held == 256 * 1024 * 8 + 257 * 4


@pytest.mark.parametrize("failures", [1, 10**6])
def test_wilcoxon_retries_failed_transfer(monkeypatch, failures):
    """An allocation failure while receiving a piece must not discard the rank."""
    import distributed.comm.tcp as tcp

    read, failed = tcp.from_frames, []

    async def fail_piece(*args, **kwargs):
        msg = await read(*args, **kwargs)
        data = msg.get("data") if isinstance(msg, dict) else None
        if isinstance(data, dict) and any(str(k).startswith("_piece-") for k in data) and len(failed) < failures:
            failed.append(True)
            raise MemoryError("injected receive OOM")
        return msg

    monkeypatch.setattr(tcp, "from_frames", fail_piece)
    monkeypatch.setattr(_wd, "_WORKER_POLL_SECONDS", 0.05)
    values = cp.asarray(np.random.default_rng(42).integers(0, 5, (96, 8)), dtype=cp.float32)
    obs = {"group": pd.Categorical(["a", "b"] * 48)}
    adata = AnnData(da.from_array(values, chunks=(12, -1)), obs=obs)
    kw = dict(method="wilcoxon", use="X", out=True, **U_OPTS)
    expected = rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw)
    with (
        Client(
            n_workers=2,
            threads_per_worker=1,
            protocol="tcp",
            processes=False,
            memory_limit=None,
            dashboard_address=None,
        ),
        dask.config.set({"rapids-singlecell.wilcoxon.host-batch-size": 0, "distributed.worker.heartbeat": "50ms"}),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        _assert_eq(rsc.tl.rank_genes_groups(adata, "group", **kw), expected)
    assert failed


@pytest.mark.parametrize("kind", ["running", "row_scaled", "masked", "shared_only", "shuffled"])
def test_wilcoxon_block_locations_follow_rows(kind):
    from threading import Timer

    from distributed import Event

    def slow(block, event):
        assert event.wait(timeout=5)
        return block

    with Client(
        n_workers=2, threads_per_worker=1, processes=False, memory_limit=None, dashboard_address=None
    ) as client:
        workers = list(client.nthreads())
        lazy = da.from_array(np.ones((8000, 8), dtype=np.float32), chunks=(1000, -1))
        if kind == "shared_only":
            scale = client.persist(da.ones(8, chunks=-1, dtype=np.float32) * 2)
            assert not _wd._block_locations(client, lazy / scale, workers)
            return
        gate = Event(client=client)
        x = client.persist(lazy.map_blocks(slow, gate, meta=lazy._meta))
        if kind == "running":
            Timer(0.3, gate.set).start()
        else:
            gate.set()
            wait(x)
        y = {
            "running": x,
            "row_scaled": x / x.sum(axis=1, keepdims=True),
            "masked": x[np.arange(8000) % 1000 != 0],
            "shuffled": x[np.random.default_rng(0).permutation(8000)],
        }[kind]
        locations = _wd._block_locations(client, y, workers)
        if kind == "shuffled":
            # Every row block needs both workers. Pinning would overload one.
            assert not locations
            return
        owners = {key[1]: list(who) for key, who in client.who_has(x).items()}
        if kind == "masked":
            # A shifted row block can straddle two persisted blocks.
            assert locations and all(w in owners[i] + owners[min(i + 1, 7)] for (_, i, _), (w,) in locations.items())
        else:
            assert {i: who for (_, i, _), who in locations.items()} == owners


@pytest.mark.parametrize("state", ["paused", "no-worker"])
def test_wilcoxon_blocked_dependency(monkeypatch, state):
    """A healthy worker must not hide work that is stuck on another one."""
    from distributed import Event
    from distributed.core import Status

    monkeypatch.setattr(_wd, "_WORKER_POLL_SECONDS", 0.02)
    with (
        dask.config.set({"distributed.worker.heartbeat": "20ms"}),
        Client(n_workers=2, threads_per_worker=1, processes=False, memory_limit=None, dashboard_address=None) as client,
    ):
        stuck, healthy = client.cluster.workers.values()
        gate = Event(client=client)
        if state == "paused":
            client.submit(gate.wait, workers=[stuck.address], pure=False)
            job = client.submit(int, 1, workers=[stuck.address], pure=False)
            client.sync(asyncio.sleep, 0.2)
            stuck.status = Status.paused
            gate.set()
            pinned, message = (), "stalled"
        else:
            piece = client.submit(int, 1, workers=["tcp://127.0.0.1:1"], pure=False)
            job = client.submit(int, piece, workers=[healthy.address], pure=False)
            pinned, message = [healthy.address], "lost Dask workers"
        with pytest.raises(RuntimeError, match=message):
            _wd._checked(client, pinned, client.gather, [job])


@pytest.mark.parametrize("cls", [cp.asarray, cpsp.csc_matrix, cpsp.csr_matrix, cpsp.coo_matrix])
def test_wilcoxon_gene_chunk_slice_oom(monkeypatch, cls):
    # Free memory only fits two genes. A rejected slice must not stay allocated.
    values = cp.asarray(np.random.default_rng(3).integers(0, 4, (64, 9)), dtype=cp.float32)
    from weakref import ref

    block, seen, rejected = cls(values), [], []

    def rank(rows, *_):
        (part,) = rows
        assert all(r() is None for r in rejected)
        if part.shape[1] > 2:
            if part.shape[1] < 9:
                rejected.append(ref(part))
            raise MemoryError("injected rank OOM")
        dense = part.toarray() if cpsp.issparse(part) else part
        seen.append(part.shape[1])
        return {"scores": dense.sum(axis=0, keepdims=True).get()}

    monkeypatch.setattr(_wd, "_rank_dask_batch", rank)
    result = _wd._rank_gene_chunk(block, None, None, {})
    np.testing.assert_array_equal(result["scores"], values.sum(axis=0, keepdims=True).get())
    assert sum(seen) == 9


@pytest.mark.parametrize("permanent", [False, True])
def test_wilcoxon_gene_chunk_read_oom(tmp_path, permanent):
    values = cp.asarray(np.random.default_rng(5).integers(0, 4, (96, 8)), dtype=cp.float32)

    def read(block, block_info=None):
        if block_info[0]["chunk-location"][1] == 1:
            first = not any(tmp_path.iterdir())
            (tmp_path / uuid4().hex).touch()
            if permanent or first:
                raise MemoryError("injected read OOM")
        return cp.asarray(block)

    x = da.from_array(values.get(), chunks=(-1, 2)).map_blocks(read, meta=cp.empty((0, 0), cp.float32))
    obs = {"group": pd.Categorical(["a", "b"] * 48)}
    kw = dict(method="wilcoxon", use="X", out=True, **U_OPTS)
    with Client(n_workers=2, threads_per_worker=1, processes=False, memory_limit=None, dashboard_address=None):
        if permanent:
            with pytest.raises(MemoryError, match="injected read OOM"):
                rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
        else:
            actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
            _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw))
    assert len(list(tmp_path.iterdir())) == 2


def test_wilcoxon_skips_unselected_rows(dist_client, monkeypatch):
    values = cp.asarray(np.random.default_rng(1).integers(0, 5, (96, 8)), dtype=cp.float32)
    obs = {"group": pd.Categorical(np.repeat(["a", "b", "c", "d"], 24))}
    submit, packed = _wd._submit_block, []

    def trace(client, block, worker, *, pack=False):
        if pack:
            packed.append(block.key[1])
        return submit(client, block, worker, pack=pack)

    monkeypatch.setattr(_wd, "_submit_block", trace)
    kw = dict(method="wilcoxon", use="X", out=True, groups=["a"], reference="c", **U_OPTS)
    x = da.from_array(values, chunks=(24, -1))
    actual = rsc.tl.rank_genes_groups(AnnData(x, obs=obs), "group", **kw)
    assert set(packed) == {0, 2}
    _assert_eq(actual, rsc.tl.rank_genes_groups(AnnData(values, obs=obs), "group", **kw))


def test_wilcoxon_explicit_budget_keeps_full_window(dist_client, monkeypatch):
    values = cp.asarray(np.random.default_rng(1).integers(0, 5, (96, 8)), dtype=cp.float32)
    adata = AnnData(da.from_array(values, chunks=(24, -1)), obs={"group": pd.Categorical(["a", "b"] * 48)})
    project = Mock(wraps=_wd._project_window)
    monkeypatch.setattr(_wd, "_project_window", project)
    cfg = {"rapids-singlecell.wilcoxon.batch-size": 2**20, "rapids-singlecell.wilcoxon.host-batch-size": 2**20}
    with dask.config.set(cfg):
        rsc.tl.rank_genes_groups(adata, "group", method="wilcoxon", use="X", out=True)
    assert project.call_count == 1


def test_wilcoxon_template_size_warning(dist_client):
    # The template holds one code per cell, which can exceed Dask's graph limit.
    x = da.from_array(np.ones((96, 4), dtype=np.float32), chunks=(24, -1))
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 48)})
    with (
        dask.config.set({"distributed.admin.large-graph-warning-threshold": "3kB"}),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        with _wd._quiet_large_graph():
            dist_client.submit(len, bytes(10_000), pure=False).result()
        assert not [w for w in caught if "large graph" in str(w.message)]
        rsc.tl.rank_genes_groups(adata, "group", method="wilcoxon", use="X", out=True)

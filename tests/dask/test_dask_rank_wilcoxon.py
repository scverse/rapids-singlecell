from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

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
from scipy.sparse import csr_matrix, vstack
from scipy.stats import mannwhitneyu

import rapids_singlecell as rsc
from rapids_singlecell.tools._rank_genes_groups import _wilcoxon, _wilcoxon_dask, _wilcoxon_records

GIB = 2**30
U_OPTIONS = {"tie_correct": True, "return_u_values": True, "use_continuity": False}


def test_rank_budgets_respect_worker_and_shared_memory():
    # Two workers on one node with 96 GiB each and 10 GB RMM pools.
    workers = [(96 * GIB, 10**10, "node", 24 * GIB, 256 * GIB)] * 2
    assert _wilcoxon._rank_budgets(workers, 10**13) == (3 * 10**9, 24 * GIB)
    assert _wilcoxon._rank_budgets(workers, 10**6) == (3 * 10**9, 0)
    for host, host_gib in [("node", 8), ("other", 16)]:
        workers[1] = (96 * GIB, 10**10, host, 24 * GIB, 64 * GIB)
        assert _wilcoxon._rank_budgets(workers, 10**13)[1] == host_gib * GIB
    with dask.config.set({"rapids-singlecell.wilcoxon.batch-size": "2 GB"}):
        assert _wilcoxon._rank_budgets(workers, 10**13)[0] == 2 * 10**9
    for pool in (82 * GIB, None):
        assert _wilcoxon._rank_budgets([(96 * GIB, pool, "node", 32 * GIB, 256 * GIB)], 10**13) == (24 * GIB, 0)
    for host, expected in [(24, 24), (3, 0)]:
        memory = [(8 * GIB, None, "node", host * GIB, 128 * GIB)]
        assert _wilcoxon._rank_budgets(memory, 10**13) == (2 * GIB, expected * GIB)


def test_worker_memory_without_dask_limits(monkeypatch):
    from distributed.comm.inproc import global_manager, new_address

    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (4 * GIB, 8 * GIB))
    monkeypatch.setattr("distributed.system.MEMORY_LIMIT", 64 * GIB)
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=40 * GIB))
    worker = Mock(plugins={"rmm": type("RMMSetup", (), {})()})  # Older plugin without a pool.
    worker.monitor.get_process_memory.return_value = GIB
    cases = [(new_address(), global_manager.ip, None, 16 * GIB), ("tcp://node:1", "node", GIB, 0)]
    for address, host, limit, headroom in cases:
        worker.address, worker.memory_manager.memory_limit = address, limit
        assert _wilcoxon._worker_rank_memory(worker) == (8 * GIB, None, host, headroom, 40 * GIB)


def test_range_packing_preserves_float_bits_and_group_codes():
    low = 0x3E000000
    patterns = np.array([[low, low + 1], [low + 33, low + 2**26 - 1]], dtype=np.uint32)
    x = cpsp.csr_matrix(cp.asarray(patterns).view(cp.float32))
    groups = np.array([63, 17], dtype=np.uint16)
    parts = _wilcoxon_dask._pack_row(x, groups[:, None], edges=[0, 1, 2], short_from=None).item()
    table = parts[0][2]
    assert isinstance(table, cp.ndarray) and table is parts[1][2] and table.item() == low
    assert all(bits == 6 and words.nbytes == patterns[:, 0].nbytes for _, words, _, bits in parts)
    unpacked = np.concatenate([_wilcoxon_records._gather_keys([part], 0, 1, 64)[1].get() for part in parts])
    np.testing.assert_array_equal((unpacked >> 6).astype(np.uint32) ^ 0x80000000, patterns.T.ravel())
    np.testing.assert_array_equal(unpacked & 63, np.tile(groups, 2))
    assert _wilcoxon_records.range_base(cp.asarray([low, low + 2**26], cp.uint32).view(cp.float32), 6) is None


@pytest.mark.parametrize("ireference", [None, 1])
def test_large_group_keeps_half_integer_u(ireference):
    # One positive in each group, all other values are implicit zeros.
    rg = SimpleNamespace(ireference=ireference, comp_pts=True, mean_in_log_space=True, _log1p_base=None)
    rg.group_sizes = np.array([100_000_001, 3])
    rg.n_obs = int(rg.group_sizes.sum())
    block = (np.array([0, 2], np.int32), cp.ones(2, cp.float32).view(cp.uint32), cp.arange(2, dtype=cp.uint16), 0)
    scores, _, _, counts = _wilcoxon_records.rank_records([block], 0, 1, rg, U_OPTIONS)
    assert scores[0, 0].item() == 100_000_002.5  # The positive wins twice and ties once.
    np.testing.assert_array_equal(counts.get(), [[1], [1]])


@pytest.mark.parametrize("reference", ["rest", "b"])
@pytest.mark.parametrize("kind", ["dense", "csr"])
@pytest.mark.parametrize("mode", ["host", "host-mixed", "gpu-lognorm", "gpu", "gpu-mixed", "gpu-float64"])
def test_dask_wilcoxon_zarr(request, monkeypatch, tmp_path, *, kind, mode, reference):
    lognorm = mode == "gpu-lognorm"
    host = mode.startswith("host")
    request.getfixturevalue("client" if host else "dist_client")
    dtype = {"gpu-float64": np.float64, "host": np.float16 if kind == "dense" else np.float32}.get(mode, np.float32)
    X = np.random.default_rng(42).choice([0, 0, 1, 2, 32, 67], size=(117, 13)).astype(dtype)
    labels = pd.Categorical(["a", "b", "c"] * 20 + ["b", "c"] * 27 + [None] * 3)
    X[:, :2] = [0, 1]
    delta = 2**-25 if mode == "gpu-float64" else np.spacing(np.float32(1))
    X[labels == "c", 1] = 2 if lognorm else 1 + delta
    X[0, :] = 0
    if not lognorm:
        X[1, 0], X[2, 2] = -0.0, -0.125
    if mode.endswith("mixed"):
        X[3 if kind == "dense" else -1, -1] = np.nan if mode == "host-mixed" and reference == "rest" else np.inf
    data = csr_matrix(X) if kind == "csr" else X
    eager = AnnData(data.copy())
    if kind == "csr" and not lognorm:
        # Preserve unsorted duplicate entries and an explicit signed zero in the physical CSR store.
        row = csr_matrix((np.array([1, -0.0, -1], X.dtype), [2, 0, 2], [0, 3]), shape=(1, X.shape[1]))
        data = vstack([row, data[1:]], format="csr")
    store = zarr.open_group(tmp_path / "data.zarr", mode="w")
    io.write_elem(store, "X", data)
    lazy = AnnData(read_elem_lazy(store["X"], chunks=(25 if mode == "gpu" else 23, -1)))
    for adata in (eager, lazy):
        adata.obs["group"] = labels
        if not host:
            adata.X = rsc.get.X_to_GPU(adata.X)
        if lognorm:
            rsc.pp.normalize_total(adata, target_sum=10_000)
            rsc.pp.log1p(adata)
    contrast = {"groups": ["c", "a"], "reference": reference, "mean_in_log_space": reference == "rest"}
    kwargs = U_OPTIONS | contrast | {"method": "wilcoxon", "use": "X", "pts": True, "out": True, "use_continuity": True}
    expected = rsc.tl.rank_genes_groups(eager, "group", multi_gpu=False, **kwargs)
    width = 3 if reference == "rest" else 100
    if host:
        # Only c needs integer ranks in the wide-code case. Both targets need them in the nonfinite case.
        monkeypatch.setattr(_wilcoxon, "_HALF_INTEGER_LIMIT", 30 * len(X) if mode == "host" else 10)
        if mode == "host":
            monkeypatch.setattr(_wilcoxon, "_MAX_RECORD_GROUPS", 1)
    rankers = {"host": "_rank_dask_batch", "host-mixed": "_run_sharded_wilcoxon", "gpu-mixed": "_rank_dask_window"}
    calls = []
    if rank_fn := rankers.get(mode):
        rank = getattr(_wilcoxon, rank_fn)

        def traced(panel, *args, **kwargs):
            calls.append(panel)
            result = rank(panel, *args, **kwargs)
            if mode == "host-mixed" and reference == "b":
                result[1][0] += 0.5  # Simulate eager rank-sum rounding for the finite c-vs-b comparison.
            return result

        monkeypatch.setattr(_wilcoxon, rank_fn, traced)
    budget = width * len(X) * X.itemsize * (2 if kind == "csr" else 1)
    host_reuse = lognorm and reference == "rest"
    config = {"array.chunk-size": budget}
    if mode != "gpu" and not host_reuse:
        config["rapids-singlecell.wilcoxon.batch-size"] = 16 * GIB if lognorm else budget
    if mode == "gpu-mixed":
        config |= {"rapids-singlecell.wilcoxon.host-batch-size": 0, "rapids-singlecell.wilcoxon.batch-size": 2**20}
    projections = []
    if mode == "gpu" or lognorm:
        if not host_reuse:
            config["rapids-singlecell.wilcoxon.host-batch-size"] = 4096 if lognorm else 0
        monkeypatch.setattr(_wilcoxon_dask, "_DENSE_CSC_MAX_ENTRIES", 5 * max(lazy.X.chunks[0]))
        monkeypatch.setattr(_wilcoxon, "_rank_budgets", lambda *_: (512, 12 * GIB) if host_reuse else (16 * GIB, 4096))
        project = _wilcoxon_dask._project_window

        def check_project(matrix, codes, edges, *, selected=None, **opts):
            projections.append(None if selected is None else list(selected))
            assert kind == "csr" or max(np.diff(edges)) <= 5
            assert opts["concurrency"] <= (matrix.numblocks[0] + 1) // 2
            if mode == "gpu" and len(projections) == 3 and reference == "b":
                opts["budget"] = 1  # Reject the remaining rows of the second window.
            if kind == "dense" and mode == "gpu" and list(edges) == [10, 13]:
                raise MemoryError  # Split the final window and keep the first ten genes.
            return project(matrix, codes, edges, selected=selected, **opts)

        monkeypatch.setattr(_wilcoxon_dask, "_project_window", check_project)
    with dask.config.set(config):
        actual = rsc.tl.rank_genes_groups(lazy, "group", **kwargs)
    if mode.endswith("mixed"):
        (panel,) = calls
        assert (panel.pts if host else panel).shape[1] == 1
    elif host:
        assert calls
        for rows in calls:
            assert sum(row.shape[0] for row in rows) == len(X)
            assert all(row.shape[1] <= min(width, (X.shape[1] + 1) // 2) for row in rows)
            assert kind == "csr" or all(row.base is None for row in rows)
    if mode == "gpu" or lognorm:
        rows = [None, [5] if host_reuse else None] if lognorm else [[1, 2, 4], [0, 3], [0, 3]]
        if mode == "gpu" and reference == "b":
            rows.append(None)  # Full retry.
        tail = [None] * (3 if mode == "gpu" else 1) if kind == "dense" else []
        assert projections == rows + tail
    assert actual.keys() == expected.keys() and actual["params"] == expected["params"]
    for field in expected.keys() - {"params"}:
        pd.testing.assert_frame_equal(pd.DataFrame(actual[field]), pd.DataFrame(expected[field]), rtol=1e-6, atol=1e-12)
    column = asarray(eager.X[:, 1:2]).astype(np.float32).astype(np.float64)
    group = labels == "c"
    control = ~group if reference == "rest" else labels == reference
    pos = np.flatnonzero(actual["names"]["c"] == eager.var_names[1]).item()
    oracle = mannwhitneyu(column[group], column[control], method="asymptotic")
    assert actual["scores"]["c"][pos] == oracle.statistic.item()
    np.testing.assert_allclose(actual["pvals"]["c"][pos], np.nan_to_num(oracle.pvalue.item(), nan=1.0))


@pytest.mark.parametrize("on_host", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
def test_project_window_retries_with_all_rows(dist_client, monkeypatch, *, on_host, sparse):
    row_sizes = (64, 65, 66, 67)
    width, budget = 64, 32 * 1024
    matrix = np.ones((sum(row_sizes), width), np.float32)
    # The first CSR block needs raw words. The third fits its two signed values in a dictionary.
    matrix[: row_sizes[0]] = np.arange(1, row_sizes[0] * width + 1).reshape(row_sizes[0], width)
    matrix[[row_sizes[0] - 1, sum(row_sizes[:2])]] *= -1
    matrix[::2, -2], matrix[:, -1] = 0, 0
    X = rsc.get.X_to_GPU(da.from_array(csr_matrix(matrix) if sparse else matrix, chunks=(row_sizes, -1)))
    codes = da.zeros((X.shape[0], 1), dtype=np.uint16, chunks=(row_sizes, 1))
    prefix = _wilcoxon_dask._sample_gene_sizes(dist_client, X, codes, concurrency=2)
    entry_bytes = 4 if sparse else 6
    expected = 4 * X.numblocks[0] + entry_bytes * np.array([len(matrix), len(matrix) // 2, 0])
    np.testing.assert_array_equal(np.diff(prefix)[-3:], expected)

    options = {"client": dist_client, "workers": list(dist_client.nthreads())[:1], "concurrency": 2, "budget": budget}
    project = partial(_wilcoxon_dask._project_window, X, codes, on_host=on_host, **options)
    columns, retry_width = project([0, width])
    assert columns == [] and 1 <= retry_width < width - 2
    columns, _ = project([0, retry_width])
    (parts,) = dist_client.gather(columns)
    assert sum(ptr.nbytes + words.nbytes + aux.nbytes for ptr, words, aux, _ in parts) <= budget
    assert sorted(int(ptr[-1]) for ptr, *_ in parts) == [n * retry_width for n in row_sizes]
    if sparse:
        assert any(bits and aux.size > 1 for _, _, aux, bits in parts) and any(not bits for *_, bits in parts)
    if on_host:
        assert all(isinstance(a, np.ndarray) for part in parts for a in part[:3])
        # Each half of the first row block fits on its own. Both belong to the same worker.
        monkeypatch.setattr(_wilcoxon_dask, "_host_part", lambda part: np.testing.assert_(part is None))
        columns, _ = project([0, width // 2, width], workers=options["workers"] * 2, budget=56 * width * entry_bytes)
        assert columns == []

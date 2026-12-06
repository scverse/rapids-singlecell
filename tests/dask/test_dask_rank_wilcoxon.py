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
from distributed import Client
from distributed.comm.inproc import global_manager, new_address
from scipy.sparse import csc_matrix, csr_matrix, hstack, vstack
from scipy.stats import mannwhitneyu

import rapids_singlecell as rsc
from rapids_singlecell.tools._rank_genes_groups import _wilcoxon, _wilcoxon_dask, _wilcoxon_records
from testing.rapids_singlecell._helper import count_block_reads

GIB = 2**30
U_OPTIONS = {"tie_correct": True, "return_u_values": True, "use_continuity": False}


def test_rank_budgets_respect_worker_and_shared_memory():
    # Two workers on one node with 96 GiB each and 10 GB RMM pools.
    workers = [(96 * GIB, 10**10, "node", 24 * GIB, 256 * GIB)] * 2
    assert _wilcoxon._rank_budgets(workers, 10**13) == (3 * 10**9, 24 * GIB)
    assert _wilcoxon._rank_budgets(workers, 10**6) == (3 * 10**9, 0)
    for host, host_gib in [("node", 8), ("other", 16)]:
        pair = [workers[0], (96 * GIB, 10**10, host, 24 * GIB, 64 * GIB)]
        assert _wilcoxon._rank_budgets(pair, 10**13)[1] == host_gib * GIB
    # Two workers sharing one physical GPU split its device budget.
    shared_gpu = [(96 * GIB, None, "node", 24 * GIB, 256 * GIB, "0000:00:01.0")] * 2
    assert _wilcoxon._rank_budgets(shared_gpu, 10**13)[0] == 12 * GIB
    with dask.config.set({"rapids-singlecell.wilcoxon.batch-size": "2 GB"}):
        assert _wilcoxon._rank_budgets(workers, 10**13)[0] == 2 * 10**9
    with dask.config.set({"rapids-singlecell.wilcoxon.batch-size": None}):
        assert _wilcoxon._rank_budgets(workers, 10**13)[0] == 3 * 10**9
    for invalid in (0, "-1 GB"):
        with (
            dask.config.set({"rapids-singlecell.wilcoxon.batch-size": invalid}),
            pytest.raises(ValueError, match="batch-size must be positive"),
        ):
            _wilcoxon._rank_budgets(workers, 10**13)
    for pool in (82 * GIB, None):
        assert _wilcoxon._rank_budgets([(96 * GIB, pool, "node", 32 * GIB, 256 * GIB)], 10**13) == (24 * GIB, 0)
    for host, expected in [(24, 24), (3, 0)]:
        memory = [(8 * GIB, None, "node", host * GIB, 128 * GIB)]
        assert _wilcoxon._rank_budgets(memory, 10**13) == (2 * GIB, expected * GIB)


def test_worker_memory_without_dask_limits(monkeypatch):
    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (4 * GIB, 8 * GIB))
    monkeypatch.setattr("distributed.system.MEMORY_LIMIT", 64 * GIB)
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=40 * GIB))
    gpu_id = cp.cuda.Device().pci_bus_id
    worker = Mock(plugins={"rmm": type("RMMSetup", (), {})()})  # Older plugin without a pool.
    worker.monitor.get_process_memory.return_value = GIB
    cases = [(new_address(), global_manager.ip, None, 16 * GIB), ("tcp://node:1", "node", GIB, 0)]
    for address, host, limit, headroom in cases:
        worker.address, worker.memory_manager.memory_limit = address, limit
        assert _wilcoxon._worker_rank_memory(worker) == (8 * GIB, None, host, headroom, 40 * GIB, gpu_id)
    worker.plugins = {"rmm": type("RMMSetup", (), {"initial_pool_size": 2 * GIB, "maximum_pool_size": 6 * GIB})()}
    assert _wilcoxon._worker_rank_memory(worker)[1] == 6 * GIB


@pytest.mark.parametrize("sparse_cls", [cpsp.csr_matrix, cpsp.csc_matrix], ids=["csr", "csc"])
def test_range_packing_preserves_float_bits_and_group_codes(sparse_cls):
    low = 0x3E000000
    patterns = np.array([[low, low + 1], [low + 33, low + 2**26 - 1]], dtype=np.uint32)
    x = sparse_cls(cp.asarray(patterns).view(cp.float32))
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
@pytest.mark.parametrize("kind", ["dense", "csr", "csc", "csc-rows"])
@pytest.mark.parametrize("mode", ["host", "host-mixed", "gpu-lognorm", "gpu", "gpu-mixed", "gpu-float64"])
def test_dask_wilcoxon_zarr(request, monkeypatch, tmp_path, *, kind, mode, reference):
    if kind == "csc-rows" and mode == "gpu-lognorm":
        pytest.skip("Dask normalize_total/log1p require CSC chunks along variables")
    lognorm = mode == "gpu-lognorm"
    host = mode.startswith("host")
    is_csc = kind.startswith("csc")
    gene_chunked = kind == "csc"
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
    data = csc_matrix(X) if is_csc else csr_matrix(X) if kind == "csr" else X
    eager = AnnData(data.copy())

    def _noncanonical_csc(mat: csc_matrix) -> csc_matrix:
        # Preserve unsorted duplicate entries and an explicit signed zero in the physical CSC store.
        col0 = csc_matrix((np.array([-0.0, -0.0], mat.dtype), [1, 0], [0, 2]), shape=(mat.shape[0], 1))
        c2 = mat[:, [2]]
        col2 = csc_matrix(
            (
                np.concatenate([c2.data, np.array([1, -1], mat.dtype)]),
                np.concatenate([c2.indices, np.array([0, 0], c2.indices.dtype)]),
                np.array([0, c2.nnz + 2], c2.indptr.dtype),
            ),
            shape=(mat.shape[0], 1),
        )
        return hstack([col0, mat[:, [1]], col2, mat[:, 3:]], format="csc")

    if kind == "csc-rows":
        step = 25 if mode == "gpu" else 23
        meta = csc_matrix((0, 0), dtype=X.dtype)
        blocks = []
        for start in range(0, X.shape[0], step):
            block = csc_matrix(X[start : start + step])
            if start == 0 and not lognorm:
                block = _noncanonical_csc(block)
            blocks.append(da.from_delayed(dask.delayed(block), shape=block.shape, dtype=X.dtype, meta=meta))
        lazy = AnnData(da.concatenate(blocks, axis=0))
    else:
        if kind == "csr" and not lognorm:
            # Preserve unsorted duplicate entries and an explicit signed zero in the physical CSR store.
            row = csr_matrix((np.array([1, -0.0, -1], X.dtype), [2, 0, 2], [0, 3]), shape=(1, X.shape[1]))
            data = vstack([row, data[1:]], format="csr")
        elif kind == "csc" and not lognorm:
            data = _noncanonical_csc(data)
        store = zarr.open_group(tmp_path / "data.zarr", mode="w")
        io.write_elem(store, "X", data)
        chunks = (-1, 4) if gene_chunked else (25 if mode == "gpu" else 23, -1)
        lazy = AnnData(read_elem_lazy(store["X"], chunks=chunks))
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
    budget = width * len(X) * X.itemsize * (2 if kind != "dense" else 1)
    host_reuse = lognorm and reference == "rest"
    config = {"array.chunk-size": budget}
    if mode != "gpu" and not host_reuse:
        config["rapids-singlecell.wilcoxon.batch-size"] = 16 * GIB if lognorm else budget
    if mode == "gpu-mixed":
        config |= {"rapids-singlecell.wilcoxon.host-batch-size": 0, "rapids-singlecell.wilcoxon.batch-size": 2**20}
    projections = []
    if (mode == "gpu" or lognorm) and not gene_chunked:
        if not host_reuse:
            config["rapids-singlecell.wilcoxon.host-batch-size"] = 4096 if lognorm else 0
        monkeypatch.setattr(_wilcoxon_dask, "_DENSE_CSC_MAX_ENTRIES", 5 * max(lazy.X.chunks[0]))
        monkeypatch.setattr(_wilcoxon, "_rank_budgets", lambda *_: (512, 12 * GIB) if host_reuse else (16 * GIB, 4096))
        project = _wilcoxon_dask._project_window

        def check_project(matrix, codes, edges, *, selected=None, **opts):
            projections.append(None if selected is None else list(selected))
            assert kind != "dense" or max(np.diff(edges)) <= 5
            assert opts["concurrency"] <= (matrix.numblocks[0] + 1) // 2
            if mode == "gpu" and len(projections) == 3 and reference == "b":
                opts["budget"] = 1  # Reject the remaining rows of the second window.
            if kind == "dense" and mode == "gpu" and list(edges) == [10, 13]:
                raise MemoryError  # Split the final window and keep the first ten genes.
            return project(matrix, codes, edges, selected=selected, **opts)

        monkeypatch.setattr(_wilcoxon_dask, "_project_window", check_project)
    with dask.config.set(config):
        if mode == "gpu-mixed" and not gene_chunked:
            with pytest.warns(UserWarning, match="windowed rank path"):
                actual = rsc.tl.rank_genes_groups(lazy, "group", **kwargs)
        else:
            actual = rsc.tl.rank_genes_groups(lazy, "group", **kwargs)
    if mode.endswith("mixed") and not gene_chunked:
        (panel,) = calls
        assert (panel.pts if host else panel).shape[1] == 1
    elif host:
        assert calls
        for rows in calls:
            if gene_chunked and mode == "host-mixed":
                continue
            assert sum(row.shape[0] for row in rows) == len(X)
            if not gene_chunked:
                assert all(row.shape[1] <= min(width, (X.shape[1] + 1) // 2) for row in rows)
            assert kind != "dense" or all(row.base is None for row in rows)
    if (mode == "gpu" or lognorm) and not gene_chunked:
        rows = ([None] if host_reuse else [None, None]) if lognorm else [[1, 2, 4], [0, 3], [0, 3]]
        if mode == "gpu" and reference == "b":
            rows.append(None)  # Full retry.
        tail = [None] * (3 if mode == "gpu" else 1) if kind == "dense" else []
        assert projections == rows + tail
    assert actual.keys() == expected.keys() and actual["params"] == expected["params"]
    for field in expected.keys() - {"params"}:
        rtol = 1e-6 if field == "logfoldchanges" or lognorm else 1e-12
        pd.testing.assert_frame_equal(pd.DataFrame(actual[field]), pd.DataFrame(expected[field]), rtol=rtol, atol=1e-12)
    column = asarray(eager.X[:, 1:2]).astype(np.float32).astype(np.float64)
    group = labels == "c"
    control = ~group if reference == "rest" else labels == reference
    pos = np.flatnonzero(actual["names"]["c"] == eager.var_names[1]).item()
    oracle = mannwhitneyu(column[group], column[control], method="asymptotic")
    assert actual["scores"]["c"][pos] == oracle.statistic.item()
    np.testing.assert_allclose(actual["pvals"]["c"][pos], np.nan_to_num(oracle.pvalue.item(), nan=1.0))


@pytest.mark.parametrize("on_host", [False, True])
@pytest.mark.parametrize("kind", ["dense", "csr", "csc"])
def test_project_window_retries_with_all_rows(dist_client, monkeypatch, *, on_host, kind):
    row_sizes = (64, 65, 66, 67)
    width, budget = 64, 32 * 1024
    matrix = np.ones((sum(row_sizes), width), np.float32)
    # The first sparse block needs raw words. The third fits its two signed values in a CSR dictionary.
    matrix[: row_sizes[0]] = np.arange(1, row_sizes[0] * width + 1).reshape(row_sizes[0], width)
    matrix[[row_sizes[0] - 1, sum(row_sizes[:2])]] *= -1
    matrix[::2, -2], matrix[:, -1] = 0, 0
    src = csr_matrix(matrix) if kind == "csr" else csc_matrix(matrix) if kind == "csc" else matrix
    X = rsc.get.X_to_GPU(da.from_array(src, chunks=(row_sizes, -1)))
    codes = da.zeros((X.shape[0], 1), dtype=np.uint16, chunks=(row_sizes, 1))
    prefix = _wilcoxon_dask._sample_gene_sizes(dist_client, X, codes, concurrency=2)
    entry_bytes = 4 if kind != "dense" else 6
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
    if kind == "csr":
        assert any(bits and aux.size > 1 for _, _, aux, bits in parts) and any(not bits for *_, bits in parts)
    elif kind == "csc":
        assert any(bits and aux.size == 1 for _, _, aux, bits in parts) and any(not bits for *_, bits in parts)
    if on_host:
        assert all(isinstance(a, np.ndarray) for part in parts for a in part[:3])

        def assert_host_skipped(part):
            assert part is None

        monkeypatch.setattr(_wilcoxon_dask, "_host_part", assert_host_skipped)
        # Each half of the first row block fits on its own. Both belong to the same worker.
        columns, _ = project([0, width // 2, width], workers=options["workers"] * 2, budget=56 * width * entry_bytes)
        assert columns == []


@pytest.mark.parametrize("reference", ["rest", "b"])
@pytest.mark.parametrize("kind", ["dense", "csr", "csr_array", "csc", "csc_array", "csc_2d"])
def test_dask_wilcoxon_defaults_empty_chunks_and_multitile(dist_client, *, kind, reference):
    rng = np.random.default_rng(7)
    n_obs, n_vars = 96, 140  # > 128 columns exercises multi-tile CSR transpose.
    X = rng.choice([0, 0, 0, 1, 2, 5], size=(n_obs, n_vars)).astype(np.float32)
    X[30:60] = 0  # All-zero middle chunk.
    X[:, 0] = 0  # All-zero gene.
    labels = pd.Categorical(["a", "b", "c"] * (n_obs // 3))

    if kind == "dense":
        mat = X
    elif kind.startswith("csc"):
        mat = csc_matrix(X)
    else:
        mat = csr_matrix(X)

    eager = AnnData(mat.copy(), obs={"group": labels})
    rsc.get.anndata_to_GPU(eager)
    if kind in {"csc", "csc_array"}:
        chunks = ((n_obs,), (40, 0, 50, 50))  # Gene-chunked CSC with an empty 0-column chunk.
    elif kind == "csc_2d":
        chunks = ((30, 0, 30, 36), (70, 70))  # 2D-chunked CSC with an empty 0-row chunk.
    else:
        chunks = ((30, 0, 30, 36), (n_vars,))  # Includes an empty 0-row chunk.
    if kind == "dense":
        dask_x = da.from_array(X, chunks=chunks).map_blocks(cp.asarray, meta=cp.empty((0, 0), np.float32))
    elif kind == "csr":
        dask_x = da.from_array(mat, chunks=chunks).map_blocks(
            cpsp.csr_matrix, meta=cpsp.csr_matrix((0, 0), dtype=np.float32)
        )
    elif kind == "csr_array":
        dask_x = da.from_array(mat, chunks=chunks).map_blocks(
            cpsp.csr_array, meta=cpsp.csr_array((0, 0), dtype=np.float32)
        )
    elif kind in {"csc", "csc_2d"}:
        dask_x = da.from_array(mat, chunks=chunks).map_blocks(
            cpsp.csc_matrix, meta=cpsp.csc_matrix((0, 0), dtype=np.float32)
        )
    else:
        dask_x = da.from_array(mat, chunks=chunks).map_blocks(
            cpsp.csc_array, meta=cpsp.csc_array((0, 0), dtype=np.float32)
        )
    lazy = AnnData(dask_x, obs={"group": labels})

    # Exercise default Wilcoxon flags (tie_correct=False, return_u_values=False, use_continuity=False, pts=False).
    kwargs = {"method": "wilcoxon", "use": "X", "reference": reference, "out": True}
    expected = rsc.tl.rank_genes_groups(eager, "group", multi_gpu=False, **kwargs)
    actual = rsc.tl.rank_genes_groups(lazy, "group", **kwargs)
    for field in expected.keys() - {"params"}:
        rtol = 1e-6 if field == "logfoldchanges" else 1e-12
        pd.testing.assert_frame_equal(pd.DataFrame(actual[field]), pd.DataFrame(expected[field]), rtol=rtol, atol=1e-12)

    if kind in {"csr", "csc"} and reference == "rest":
        mask = np.zeros(n_vars, dtype=bool)
        mask[[0, 5, 130, 139]] = True  # Leaves the middle gene chunk empty for CSC.
        exp_m = rsc.tl.rank_genes_groups(eager, "group", mask=mask, multi_gpu=False, **kwargs)
        act_m = rsc.tl.rank_genes_groups(lazy, "group", mask=mask, **kwargs)
        for field in exp_m.keys() - {"params"}:
            rtol = 1e-6 if field == "logfoldchanges" else 1e-12
            pd.testing.assert_frame_equal(pd.DataFrame(act_m[field]), pd.DataFrame(exp_m[field]), rtol=rtol, atol=1e-12)

        empty_mask = np.zeros(n_vars, dtype=bool)
        exp_e = rsc.tl.rank_genes_groups(eager, "group", mask=empty_mask, multi_gpu=False, **kwargs)
        act_e = rsc.tl.rank_genes_groups(lazy, "group", mask=empty_mask, **kwargs)
        assert len(act_e["scores"]) == len(exp_e["scores"]) == 0

    if kind == "csc" and reference == "rest":
        # Verify persisted gene-chunked CSC keeps caller futures intact after ranking.
        persisted = dask_x.persist()
        pers_act = rsc.tl.rank_genes_groups(AnnData(persisted, obs={"group": labels}), "group", **kwargs)
        for field in expected.keys() - {"params"}:
            rtol = 1e-6 if field == "logfoldchanges" else 1e-12
            pd.testing.assert_frame_equal(
                pd.DataFrame(pers_act[field]), pd.DataFrame(expected[field]), rtol=rtol, atol=1e-12
            )
        np.testing.assert_array_equal(persisted.compute().toarray().get(), X)

        # Verify single-pass streaming over non-empty gene chunks on local synchronous scheduler.
        with dask.config.set(scheduler="synchronous"):
            counted, reads = count_block_reads(dask_x)
            sync_lazy = AnnData(counted, obs={"group": labels})
            sync_act = rsc.tl.rank_genes_groups(sync_lazy, "group", **kwargs)
        assert len(reads) == 3  # 3 non-empty gene chunks, 0-width chunk skipped.
        for field in expected.keys() - {"params"}:
            rtol = 1e-6 if field == "logfoldchanges" else 1e-12
            pd.testing.assert_frame_equal(
                pd.DataFrame(sync_act[field]), pd.DataFrame(expected[field]), rtol=rtol, atol=1e-12
            )


def test_dask_wilcoxon_adaptive_recovery_and_validation(dist_client, monkeypatch):
    rng = np.random.default_rng(123)
    X = np.zeros((120, 24), dtype=np.float32)
    X[:, :4] = rng.uniform(1, 5, size=(120, 4)).astype(np.float32)  # Dense prefix genes
    X[::6, 4:] = rng.uniform(1, 5, size=(20, 20)).astype(np.float32)  # Sparse tail genes
    labels = pd.Categorical(["a", "b", "c"] * 40)
    eager = AnnData(csr_matrix(X), obs={"group": labels})
    rsc.get.anndata_to_GPU(eager)
    lazy = AnnData(
        da.from_array(csr_matrix(X), chunks=((30, 30, 30, 30), (24,))).map_blocks(
            cpsp.csr_matrix, meta=cpsp.csr_matrix((0, 0), dtype=np.float32)
        ),
        obs={"group": labels},
    )

    # Validation checks: negative host-batch-size and unknown chunk sizes.
    with (
        dask.config.set({"rapids-singlecell.wilcoxon.host-batch-size": -1}),
        pytest.raises(ValueError, match="host-batch-size must be nonnegative"),
    ):
        rsc.tl.rank_genes_groups(lazy, "group", method="wilcoxon", use="X", out=True)

    unknown = SimpleNamespace(
        X=da.Array(lazy.X.dask, lazy.X.name, ((np.nan,) * 4, (24,)), meta=lazy.X._meta),
        groups_order=["a", "b", "c"],
        ireference=None,
    )
    with pytest.raises(ValueError, match="known chunk sizes"):
        _wilcoxon._run_dask_wilcoxon(
            unknown, tie_correct=True, use_continuity=False, multi_gpu=None, return_u_values=False
        )

    # Force adaptive prefix sampling + tight budget overflow retry on distributed CSR.
    kwargs = {"method": "wilcoxon", "use": "X", "pts": True, "out": True} | U_OPTIONS
    expected = rsc.tl.rank_genes_groups(eager, "group", multi_gpu=False, **kwargs)
    with dask.config.set(
        {"rapids-singlecell.wilcoxon.batch-size": 4096, "rapids-singlecell.wilcoxon.host-batch-size": 0}
    ):
        actual = rsc.tl.rank_genes_groups(lazy, "group", **kwargs)
    for field in expected.keys() - {"params"}:
        rtol = 1e-6 if field == "logfoldchanges" else 1e-12
        pd.testing.assert_frame_equal(pd.DataFrame(actual[field]), pd.DataFrame(expected[field]), rtol=rtol, atol=1e-12)

    # Verify _rank_columns evicts pinned host dictionaries on MemoryError instead of failing the shard.
    rg = SimpleNamespace(
        n_obs=4,
        group_sizes=np.array([2, 2], dtype=np.int64),
        ireference=None,
        mean_in_log_space=True,
        _log1p_base=None,
        comp_pts=False,
    )
    table = np.array([0, np.float32(1.0).view(np.uint32)], dtype=np.uint32)
    words = np.array([(1 << 1) | 0, (1 << 1) | 1, (1 << 1) | 0, (1 << 1) | 1], dtype=np.uint32)
    host_block = (np.array([0, 2, 4], dtype=np.int32), words, table, 1)
    real_rank = _wilcoxon_dask.rank_records
    seen_aux_types = []

    def fail_once_on_gpu_dict(blocks, *args, **kw):
        seen_aux_types.append(type(blocks[0][2]))
        if len(seen_aux_types) == 1:
            assert isinstance(blocks[0][2], cp.ndarray)
            raise MemoryError("simulated sort OOM with pinned dictionary")
        return real_rank(blocks, *args, **kw)

    monkeypatch.setattr(_wilcoxon_dask, "rank_records", fail_once_on_gpu_dict)
    arrays, failed = _wilcoxon_dask._rank_columns([host_block], rg, U_OPTIONS, budget=32)
    assert not failed.any() and arrays
    assert seen_aux_types == [cp.ndarray, np.ndarray, np.ndarray]


def test_rank_columns_h2d_prefetch_pipeline(monkeypatch):
    rng = np.random.default_rng(19)
    n_rows, n_cols = 200, 16
    labels = rng.integers(0, 3, size=n_rows * 3, dtype=np.uint16)
    bounds = np.array([0, n_cols], dtype=np.int64)

    # Block 0: range-packed (bits > 0, 1-element table).
    x0 = cp.asarray(rng.choice([0.0, 1.0, 1.0001, 1.0002], size=(n_rows, n_cols)).astype(np.float32))
    p0 = _wilcoxon_records.pack_records(cpsp.csr_matrix(x0), labels[:n_rows], bounds)[0]
    assert p0[3] > 0 and p0[2].size == 1

    # Block 1: dictionary-packed (bits > 0, >1-element table; negative value disables range packing).
    x1 = cp.asarray(rng.choice([0.0, -1.0, 0.25, 2.0, 16.0], size=(n_rows, n_cols)).astype(np.float32))
    p1 = _wilcoxon_records.pack_records(cpsp.csr_matrix(x1), labels[n_rows : 2 * n_rows], bounds)[0]
    assert p1[3] > 0 and p1[2].size > 1

    # Block 2: raw words + uint16 labels (bits == 0) via dense CSC packing.
    x2 = cp.asarray(rng.uniform(0.1, 10.0, size=(n_rows, n_cols)).astype(np.float32))
    p2 = _wilcoxon_records.csc_records(x2, cp.asarray(labels[2 * n_rows :]))
    assert p2[3] == 0

    host_blocks = [(ptr, w.get(), aux.get(), bits) for ptr, w, aux, bits in (p0, p1, p2)]
    total_entries = int(sum(b[0][-1] for b in host_blocks))
    assert total_entries > 5000

    rg = SimpleNamespace(
        n_obs=len(labels),
        group_sizes=np.bincount(labels, minlength=3).astype(np.int64),
        ireference=None,
        mean_in_log_space=True,
        _log1p_base=None,
        comp_pts=True,
    )
    expected = [a.get() for a in _wilcoxon_records.rank_records(host_blocks, 0, n_cols, rg, U_OPTIONS)]

    # Force small H2D staging cap (cnt > cap) and multi-panel pipelined prefetching.
    monkeypatch.setattr(_wilcoxon_records, "_H2D_STAGE_BYTES", 1024)
    prefetch_calls = 0
    real_prefetch = _wilcoxon_dask._prefetch_panel_h2d

    def traced_prefetch(*args, **kwargs):
        nonlocal prefetch_calls
        prefetch_calls += 1
        return real_prefetch(*args, **kwargs)

    monkeypatch.setattr(_wilcoxon_dask, "_prefetch_panel_h2d", traced_prefetch)
    arrays, failed = _wilcoxon_dask._rank_columns(host_blocks, rg, U_OPTIONS, budget=80_000)
    assert not failed.any() and arrays
    assert prefetch_calls >= 2
    for actual, ref in zip(arrays, expected, strict=True):
        np.testing.assert_array_equal(actual, ref)


def test_dask_wilcoxon_host_staging_partial_reread_drop_right_and_wave(dist_client, monkeypatch):
    rng = np.random.default_rng(31)
    n_obs, n_vars = 120, 24
    X = rng.choice([0.0, 1.0, 2.0, 3.0], size=(n_obs, n_vars)).astype(np.float32)
    labels = pd.Categorical(["a", "b", "c"] * (n_obs // 3))
    csr = csr_matrix(X)
    dask_x = da.from_array(csr, chunks=((20,) * 6, (n_vars,))).map_blocks(
        cpsp.csr_matrix, meta=cpsp.csr_matrix((0, 0), dtype=np.float32)
    )
    codes = da.from_array(labels.codes.astype(np.uint16)[:, None], chunks=(dask_x.chunks[0], 1))
    workers = list(dist_client.nthreads())
    edges = np.array([0, n_vars // 2, n_vars], dtype=int)

    # Exercise multi-chunk double-buffered D2H host staging and verify cleanup empties the pool.
    def _set_tiny_host_stage(stage_bytes, min_bytes):
        _wilcoxon_dask._HOST_STAGE_BYTES = stage_bytes
        _wilcoxon_dask._HOST_STAGE_MIN_BYTES = min_bytes

    orig_stage = (_wilcoxon_dask._HOST_STAGE_BYTES, _wilcoxon_dask._HOST_STAGE_MIN_BYTES)
    dist_client.run(_set_tiny_host_stage, 256, 0, workers=workers)
    try:
        # Measure exact per-shard host bytes first so thresholds are deterministic.
        cols_full, _ = _wilcoxon_dask._project_window(
            dask_x,
            codes,
            edges,
            client=dist_client,
            workers=workers * 2,
            concurrency=2,
            budget=10**6,
            pool_bytes=GIB,
            on_host=True,
            short_from=5,
        )
        assert len(cols_full) == 2 and len(cols_full[0]) == 6 and len(cols_full[1]) == 6
        shard_bytes = sum(sum(a.nbytes for a in p[:3]) for p in dist_client.gather(cols_full[0]))

        # 1) Early drop_right + wave_mode escalation & propagation.
        wave_used = [False]
        cols_drop, _ = _wilcoxon_dask._project_window(
            dask_x,
            codes,
            edges,
            client=dist_client,
            workers=workers * 2,
            concurrency=2,
            budget=int(shard_bytes * 1.15),
            pool_bytes=1024,
            on_host=True,
            short_from=5,
            wave_used=wave_used,
        )
        assert wave_used[0] is True
        assert len(cols_drop) == 1 and len(cols_drop[0]) == 6

        # 2) Partial reread (short_from=5 kept active when right_proj is between 0.90*shard_budget and shard_budget).
        # full_budget = 2 * shard_budget; set shard_budget = 1.05 * shard_bytes so keep_all (<= 0.90 * shard_budget)
        # does not trigger, while left_proj + right_proj (~1.83 * shard_bytes) fits inside 0.95 * full_budget (~1.995).
        tight_full_budget = int(2 * shard_bytes * 1.05)
        cols_partial, _ = _wilcoxon_dask._project_window(
            dask_x,
            codes,
            edges,
            client=dist_client,
            workers=workers * 2,
            concurrency=2,
            budget=tight_full_budget,
            pool_bytes=GIB,
            on_host=True,
            short_from=5,
        )
        assert len(cols_partial) == 2
        assert len(cols_partial[0]) == 6 and len(cols_partial[1]) == 5

        # 3) Full end-to-end run cleans up _HOST_STAGE_POOLS on workers.
        eager = AnnData(csr.copy(), obs={"group": labels})
        rsc.get.anndata_to_GPU(eager)
        lazy = AnnData(dask_x, obs={"group": labels})
        kwargs = {"method": "wilcoxon", "use": "X", "pts": True, "out": True} | U_OPTIONS
        expected = rsc.tl.rank_genes_groups(eager, "group", multi_gpu=False, **kwargs)
        with dask.config.set({"rapids-singlecell.wilcoxon.host-batch-size": "1 MB"}):
            actual = rsc.tl.rank_genes_groups(lazy, "group", **kwargs)
        for field in expected.keys() - {"params"}:
            rtol = 1e-6 if field == "logfoldchanges" else 1e-12
            pd.testing.assert_frame_equal(
                pd.DataFrame(actual[field]), pd.DataFrame(expected[field]), rtol=rtol, atol=1e-12
            )
        pool_counts = dist_client.run(lambda: len(_wilcoxon_dask._HOST_STAGE_POOLS), workers=workers)
        assert all(count == 0 for count in pool_counts.values())
    finally:
        dist_client.run(_set_tiny_host_stage, *orig_stage, workers=workers)
        dist_client.run(_wilcoxon_dask._clear_host_stage_pool, workers=workers)


def test_project_window_drop_right_pre_drop_overflow_no_none_leak(monkeypatch):
    """Pre-drop sibling rows that exceed budget // 2 must abort instead of leaking Future(None)."""
    n_chunks, rows_per_chunk, n_vars = 5, 20, 24
    rng = np.random.default_rng(37)
    X = rng.choice([1.0, 2.0, 3.0], size=(n_chunks * rows_per_chunk, n_vars)).astype(np.float32)
    dask_x = da.from_array(csr_matrix(X), chunks=((rows_per_chunk,) * n_chunks, (n_vars,))).map_blocks(
        cpsp.csr_matrix, meta=cpsp.csr_matrix((0, 0), dtype=np.float32)
    )
    codes = da.zeros((X.shape[0], 1), dtype=np.uint16, chunks=(dask_x.chunks[0], 1))
    edges = np.linspace(0, n_vars, 5, dtype=int)

    with Client(
        processes=False, n_workers=2, threads_per_worker=1, memory_limit=None, dashboard_address=None
    ) as client:
        workers = list(client.nthreads())
        assert len(workers) == 2
        cols_full, _ = _wilcoxon_dask._project_window(
            dask_x,
            codes,
            edges,
            client=client,
            workers=workers * 2,
            concurrency=2,
            budget=10**7,
            pool_bytes=GIB,
            on_host=True,
            short_from=4,
        )
        assert len(cols_full) == 4
        chunk_shard_bytes = sum(a.nbytes for a in client.gather(cols_full[0][0])[:3])

        events = []
        monkeypatch.setattr(_wilcoxon_dask, "_test_drop_right_events", events, raising=False)
        real_piece = _wilcoxon_dask._piece
        real_expand = _wilcoxon_dask._expand_budget

        def traced_piece(*args, **kwargs):
            res = real_piece(*args, **kwargs)
            if res is None:
                _wilcoxon_dask._test_drop_right_events.append("none_piece")
            return res

        def traced_expand(*args, **kwargs):
            _wilcoxon_dask._test_drop_right_events.append("expand_budget")
            return real_expand(*args, **kwargs)

        monkeypatch.setattr(_wilcoxon_dask, "_piece", traced_piece)
        monkeypatch.setattr(_wilcoxon_dask, "_expand_budget", traced_expand)

        # full_budget = 5.2 * chunk_shard_bytes -> initial shard budget = 2.6 * chunk_shard_bytes.
        # Rows 0 and 1 fit (2.0 < 2.6) and trigger early drop_right (raising active_budget to 5.2).
        # Meanwhile row 2 is submitted pre-drop and exceeds 2.6 (3.0 > 2.6), so _piece returns None.
        # _project_window must abort cleanly (columns == []) instead of appending Future(None).
        cols, retry_width = _wilcoxon_dask._project_window(
            dask_x,
            codes,
            edges,
            client=client,
            workers=workers * 2,
            concurrency=2,
            budget=int(5.2 * chunk_shard_bytes),
            pool_bytes=GIB,
            on_host=True,
            short_from=4,
        )
        assert "none_piece" in events
        assert "expand_budget" in events
        assert cols == []
        assert 1 <= retry_width < n_vars // 2


@pytest.mark.parametrize("kind", ["dense", "csr", "csc"])
def test_log1p_dask_persisted_does_not_mutate_input(dist_client, *, kind):
    X = np.array([[0.0, 1.0, 2.0], [3.0, 0.0, 4.0], [5.0, 6.0, 0.0], [0.0, 7.0, 8.0]], dtype=np.float32)
    if kind == "csr":
        raw = da.from_array(csr_matrix(X), chunks=((2, 2), (3,))).map_blocks(
            cpsp.csr_matrix, meta=cpsp.csr_matrix((0, 0), dtype=np.float32)
        )
    elif kind == "csc":
        raw = da.from_array(csc_matrix(X), chunks=((4,), (2, 1))).map_blocks(
            cpsp.csc_matrix, meta=cpsp.csc_matrix((0, 0), dtype=np.float32)
        )
    else:
        raw = da.from_array(X, chunks=((2, 2), (3,))).map_blocks(cp.asarray, meta=cp.empty((0, 0), np.float32))
    persisted = raw.persist()
    adata = AnnData(persisted)
    rsc.pp.log1p(adata)

    got = adata.X.compute()
    orig = persisted.compute()
    got_np = got.toarray().get() if kind != "dense" else got.get()
    orig_np = orig.toarray().get() if kind != "dense" else orig.get()
    np.testing.assert_allclose(got_np, np.log1p(X), rtol=1e-6)
    np.testing.assert_array_equal(orig_np, X)

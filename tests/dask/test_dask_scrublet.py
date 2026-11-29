from __future__ import annotations

from contextlib import nullcontext
from itertools import pairwise
from threading import get_ident
from time import monotonic_ns

import cupy as cp
import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import zarr
from anndata import AnnData
from cupyx.scipy import sparse
from dask.distributed import Client, get_worker

import rapids_singlecell as rsc
from rapids_singlecell.io._config import zarr_kvikio_or_none
from rapids_singlecell.preprocessing._scrublet import _gather_capture, _scrublet_dask_batches

A = pytest.importorskip("anndata.acc").A


def _batch_inputs(*, interleaved):
    rng = np.random.default_rng(42)
    counts = rng.poisson(rng.uniform(0.05, 1.0, size=256), size=(120, 256)).astype(np.float32)
    counts[13] = 0  # filtered by Scrublet
    counts = cp.asarray(counts)
    if interleaved:
        counts = sparse.csr_matrix(counts)
        labels = pd.Categorical(np.tile(["b", "a"], 60), categories=["b", "unused", "a"])
    else:
        labels = np.repeat(np.array([2, 1], dtype="timedelta64[ns]"), 60)
    obs = pd.DataFrame({"capture": labels}, index=[f"cell-{i}" for i in range(len(labels))])
    eager = AnnData(counts, obs=obs.copy())
    lazy_counts = da.from_array(counts, chunks=(23, -1), asarray=False)
    lazy = AnnData(obs=obs.copy(), var=eager.var.copy(), layers={"counts": lazy_counts})
    return eager, lazy


@pytest.mark.parametrize("interleaved", [False, True], ids=["dense-grouped", "csr-interleaved"])
def test_scrublet_batched(client, interleaved):
    eager, lazy = _batch_inputs(interleaved=interleaved)
    kwargs = {
        "batch": "obs.capture",
        "n_prin_comps": 5,
        "threshold": 0.04,
        "get_doublet_neighbor_parents": True,
        "verbose": False,
    }
    if interleaved:
        kwargs["rng"] = 17
    rsc.pp.scrublet(eager, **kwargs)
    rsc.pp.scrublet(lazy, use="layers.counts", **kwargs)

    assert lazy.obs.loc["cell-13", ["doublet_score", "predicted_doublet"]].isna().all()
    pd.testing.assert_frame_equal(lazy.obs, eager.obs)
    np.testing.assert_equal(lazy.uns["scrublet"], eager.uns["scrublet"])


@pytest.mark.parametrize("n_workers", [0, 1, 2], ids=["threads", "one-worker", "two-workers"])
def test_scrublet_one_capture_in_flight_per_worker(n_workers):
    labels = np.tile(np.arange(4), 8)  # every capture touches every chunk
    caller = get_ident()

    def read(chunk):
        if not n_workers:
            assert get_ident() == caller  # Local reads stay on the caller's CUDA device.
        return np.full(chunk.shape, monotonic_ns(), dtype=np.int64)

    def score(adata, *, rng):
        worker = get_worker().address if n_workers else None
        first_read = int(adata.X.min())
        return {"obs": pd.DataFrame(index=range(adata.n_obs)), "uns": (first_read, monotonic_ns(), worker)}

    counts = da.empty((len(labels), 1), chunks=(4, 1), dtype=np.int64)
    counts = counts.map_blocks(read, meta=counts._meta)
    scheduler = (
        Client(processes=False, n_workers=n_workers, threads_per_worker=4, dashboard_address=":0")
        if n_workers
        else dask.config.set(scheduler="threads", num_workers=4)
    )
    with scheduler as client:
        _, results = _scrublet_dask_batches(counts, labels, score, np.random.default_rng(17), subsampling=False)
        records = [result["uns"] for result in results]
        workers = list(client.scheduler_info()["workers"]) if n_workers else [None]
        for worker in workers:
            intervals = sorted((start, end) for start, end, address in records if address == worker)
            assert len(intervals) == 4 // len(workers)
            assert all(finish <= first_read for (_, finish), (first_read, _) in pairwise(intervals))


@pytest.mark.parametrize("n_captures", [1, 2], ids=["single-capture", "pinned-captures"])
def test_scrublet_worker_leaves(monkeypatch, n_captures):
    counts = da.ones((n_captures, 1), chunks=(1, 1))

    def score(adata, *, rng):
        return {"obs": pd.DataFrame(index=range(adata.n_obs)), "uns": get_worker().address}

    with (
        dask.config.set({"distributed.scheduler.no-workers-timeout": "15s"}),
        Client(
            processes=False, n_workers=2, threads_per_worker=1, dashboard_address=":0", set_as_default=False
        ) as client,
        dask.config.set(scheduler=client.get),
    ):
        compute = client.compute
        retired = next(iter(client.nthreads()))

        def retire_then_submit(*args, **kwargs):
            monkeypatch.setattr(client, "compute", compute)
            client.retire_workers(workers=[retired], close_workers=True)
            return compute(*args, **kwargs)

        monkeypatch.setattr(client, "compute", retire_then_submit)
        with pytest.raises(RuntimeError, match="worker left") if n_captures == 2 else nullcontext():
            _, results = _scrublet_dask_batches(
                counts, np.arange(n_captures), score, np.random.default_rng(0), subsampling=False
            )
            assert results[0]["uns"] != retired


def test_scrublet_distributed_legacy_random_state(dist_client):
    eager, lazy = _batch_inputs(interleaved=True)
    eager_rng, lazy_rng = np.random.RandomState(17), np.random.RandomState(17)
    kwargs = {
        "batch": "obs.capture",
        "n_prin_comps": 5,
        "threshold": 0.04,
        "synthetic_doublet_umi_subsampling": 0.9,
        "out": True,
    }
    expected = rsc.pp.scrublet(eager, random_state=eager_rng, **kwargs)
    actual = rsc.pp.scrublet(lazy, use=A.layers["counts"], random_state=lazy_rng, **kwargs)
    np.testing.assert_allclose(actual.doublet_score, expected.doublet_score)
    pd.testing.assert_series_equal(pd.Series(actual.predicted_doublet), pd.Series(expected.predicted_doublet))
    np.testing.assert_equal(lazy_rng.get_state(), eager_rng.get_state())


def test_scrublet_reports_failed_thresholds_to_caller(monkeypatch):
    _, lazy = _batch_inputs(interleaved=True)
    messages = []

    def no_threshold(scores):
        raise RuntimeError("unimodal histogram")

    monkeypatch.setattr("skimage.filters.threshold_minimum", no_threshold)
    monkeypatch.setattr("scanpy.logging.warning", lambda msg: messages.append((get_ident(), msg)))
    with Client(processes=False, n_workers=1, threads_per_worker=2, dashboard_address=":0"):
        result = rsc.pp.scrublet(lazy, batch="obs.capture", use="layers.counts", n_prin_comps=5, out=True, rng=17)
    assert not pd.Series(result.predicted_doublet).any()
    assert any(tid == get_ident() and "['a', 'b']" in msg for tid, msg in messages)


@pytest.mark.parametrize("kvikio", [False, True], ids=["cpu-decoder", "kvikio"])
def test_scrublet_read_lazy(client, tmp_path, kvikio):
    zk = zarr_kvikio_or_none() if kvikio else None
    if kvikio and (zk is None or not zk.available()):
        pytest.skip("needs KvikIO and nvCOMP")
    eager, _ = _batch_inputs(interleaved=True)
    path = tmp_path / "counts.zarr"
    AnnData(eager.X.get(), obs=eager.obs.copy()).write_zarr(path)
    if kvikio:
        converted = tmp_path / "converted.zarr"
        rsc.io.convert_zarr(path, converted, chunk_bytes=1024, chunks_per_shard=4)
        path = converted

    kwargs = {"batch": "obs.capture", "rng": 17, "n_prin_comps": 5, "threshold": 0.04}
    rsc.pp.scrublet(eager, **kwargs)
    with zarr.config.set({"kvikio.fetch": "kvikio"}), zk.enable() if kvikio else nullcontext():
        lazy = rsc.io.read_lazy(path, chunks=23)
        rsc.pp.scrublet(lazy, **kwargs)
    pd.testing.assert_frame_equal(lazy.obs, eager.obs)
    np.testing.assert_equal(lazy.uns["scrublet"], eager.uns["scrublet"])


def test_scrublet_dask_unsupported_inputs(client):
    adata = AnnData(da.ones((4, 3), chunks=(2, 3)))
    adata.obs["capture"] = ["a", "a", "b", "b"]
    with pytest.raises(ValueError, match="batch"):
        rsc.pp.scrublet(adata)
    with pytest.raises(ValueError, match="adata_sim"):
        rsc.pp.scrublet(adata, adata_sim=adata, batch="obs.capture")
    adata.obs.loc["0", "capture"] = None
    with pytest.raises(ValueError, match="batch"):
        rsc.pp.scrublet(adata, batch="obs.capture")


def test_scrublet_split_batches(client):
    eager, lazy = _batch_inputs(interleaved=True)
    for adata in (eager, lazy):
        adata.obs["group"] = rsc.pp.scrublet_split_batches(adata.obs["capture"], max_size=40, rng=42)
    groups = lazy.obs.groupby("group", observed=True)
    assert sorted(groups.size()) == [20, 20, 40, 40]
    assert groups["capture"].nunique().eq(1).all()
    kwargs = {"batch": "obs.group", "n_prin_comps": 3, "threshold": 0.04, "rng": 17}
    rsc.pp.scrublet(eager, **kwargs)
    rsc.pp.scrublet(lazy, use="layers.counts", **kwargs)
    pd.testing.assert_frame_equal(lazy.obs, eager.obs)
    np.testing.assert_equal(lazy.uns["scrublet"], eager.uns["scrublet"])
    assert lazy.uns["scrublet"]["batches"].keys() == set(lazy.obs["group"])


def test_scrublet_split_sizes_and_seed():
    capture = pd.Series(["small", *["large"] * 21, "small"], index=np.arange(23)[::-1])
    groups = rsc.pp.scrublet_split_batches(capture, max_size=np.uint64(10), rng=42)
    pd.testing.assert_index_equal(groups.index, capture.index)
    assert groups[capture == "small"].nunique() == 1
    large = groups[capture == "large"].to_numpy()
    expected = np.empty(21, dtype=int)
    expected[np.random.default_rng(42).permutation(21)] = np.repeat([0, 2, 3], [10, 5, 6])
    np.testing.assert_array_equal(large, expected.astype(str))
    with pytest.raises(ValueError, match="capture label"):
        rsc.pp.scrublet_split_batches(pd.Series(["a", None]), max_size=10)
    for invalid in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="positive integer"):
            rsc.pp.scrublet_split_batches(capture, max_size=invalid)


def test_scrublet_split_keeps_rng_order_for_intact_captures():
    labels = [f"capture-{i:02}" for i in range(12)]
    capture = pd.Series(pd.Categorical(labels[::-1] + [labels[0]] * 9, categories=labels[::-1]))
    groups = rsc.pp.scrublet_split_batches(capture, max_size=6, rng=42)
    # Scrublet sorts string labels before spawning one stream per scoring group.
    streams = {group: i for i, group in enumerate(sorted(groups.unique()))}
    assert [streams[group] for group in groups.iloc[:11]] == list(range(11, 0, -1))


def test_scrublet_interleaved_gather_slices_at_read():
    rows = np.array([1, 3, 16, 19, 45, 47])
    matrix = np.arange(48 * 4).reshape(48, 4)

    class Chunk(np.ndarray):
        def __getitem__(self, index):
            assert get_worker().get_current_task() == self.read_task
            return np.asarray(self)[index]

    def read(block, block_id):
        i, j = block_id
        assert i in (0, 2, 5)  # chunks containing this capture
        chunk = matrix[i * 8 : (i + 1) * 8, j * 2 : (j + 1) * 2].view(Chunk)
        chunk.read_task = get_worker().get_current_task()
        return chunk

    blocks = da.empty(matrix.shape, chunks=(8, 2), dtype=matrix.dtype)
    counts = blocks.map_blocks(read, meta=blocks._meta)
    with Client(processes=False, n_workers=1, threads_per_worker=4, dashboard_address=":0") as client:
        np.testing.assert_array_equal(client.compute(_gather_capture(counts, rows)).result(), matrix[rows])

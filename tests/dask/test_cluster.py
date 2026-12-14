from __future__ import annotations

import builtins
import multiprocessing
import warnings
from importlib.util import find_spec
from unittest.mock import Mock

import anndata as ad
import cupyx.scipy.sparse as cpx
import numpy as np
import pytest
import zarr
from anndata.experimental import read_elem_lazy
from distributed import Client, futures_of
from scipy import sparse
from zarr.codecs import BloscCodec

import rapids_singlecell as rsc
from rapids_singlecell.dask._cluster import _devices
from rapids_singlecell.io._config import PIPELINE_PATH, enable_worker_gpu_reads
from rapids_singlecell.io._read import _worker_gpu_reads

needs_zarr_kvikio = pytest.mark.skipif(find_spec("zarr_kvikio") is None, reason="needs zarr-kvikio")

# small pools: other dask tests may share the GPU
CLUSTER_KW = {
    "gpus": [0],
    "threads_per_worker": 2,
    "protocol": "tcp",
    "max_pool_size": "2GB",
}


@pytest.fixture
def client():
    client = rsc.dask.start_cluster(**CLUSTER_KW)
    yield client
    client.close()
    client.cluster.close()


def test_start_cluster(client):
    def sizeof_cupyx_csr():
        from dask.sizeof import sizeof

        return sizeof(cpx.random(10, 30, density=0.1, format="csr", dtype=np.float32))

    assert client.cluster.rmm_async
    assert client.cluster.rmm_pool_size is None
    assert len(client.scheduler_info()["workers"]) == 1
    # Dask itself counts 48 bytes for any cupyx sparse matrix (30 values, indices; 11 indptr)
    expected = {(30 + 30 + 11) * 4}
    assert set(client.run(sizeof_cupyx_csr).values()) == {sizeof_cupyx_csr()} == expected
    client.restart()
    assert set(client.run(sizeof_cupyx_csr).values()) == expected


@pytest.mark.parametrize(
    ("pool_size", "options", "expected_max"),
    [
        ("0 B", {}, 0.75),
        ("1MiB", {}, 0.75),
        ("1MiB", {"rmm_managed_memory": True}, None),
        ("1MiB", {"rmm_managed_memory": True, "max_pool_size": "2GB"}, "2GB"),
    ],
)
def test_initial_pool_size(pool_size, options, expected_max):
    from dask_cuda.utils import has_device_memory_resource
    from distributed.system import MEMORY_LIMIT

    if expected_max == 0.75 and not has_device_memory_resource():
        expected_max = int(0.75 * MEMORY_LIMIT)
    client = rsc.dask.start_cluster(gpus=[0], protocol="tcp", gpu_reads=False, pool_size=pool_size, **options)
    with client.cluster as cluster, client:
        assert cluster.rmm_async == (pool_size == "0 B")
        assert cluster.rmm_pool_size == (None if cluster.rmm_async else pool_size)
        assert cluster.rmm_maximum_pool_size == expected_max


def test_async_with_initial_pool():
    with pytest.raises(ValueError, match="pool_size requires rmm_async=False"):
        rsc.dask.start_cluster(**CLUSTER_KW, pool_size="1MiB", rmm_async=True)


@needs_zarr_kvikio
def test_read_lazy_and_persist(tmp_path, client):
    rng = np.random.default_rng(0)
    X = sparse.random(1000, 200, density=0.1, format="csr", dtype=np.float32, rng=rng)
    ad.io.write_zarr(tmp_path / "src.zarr", ad.AnnData(X), compressors=[BloscCodec()])
    rsc.io.convert_zarr(tmp_path / "src.zarr", tmp_path / "dst.zarr", chunk_bytes=4096)

    adata = rsc.io.read_lazy(tmp_path / "dst.zarr", chunks=250)
    assert isinstance(adata.X._meta, cpx.csr_matrix)
    adata.X = adata.X.persist()
    assert futures_of(adata.X)
    assert (adata.X.compute().get() != X).nnz == 0


@needs_zarr_kvikio
def test_read_lazy_without_gpu_reads_on_workers(tmp_path):
    X = sparse.random(500, 100, density=0.1, format="csr", dtype=np.float32)
    ad.io.write_zarr(tmp_path / "src.zarr", ad.AnnData(X), compressors=[BloscCodec()])
    rsc.io.convert_zarr(tmp_path / "src.zarr", tmp_path / "dst.zarr", chunk_bytes=4096)

    client = rsc.dask.start_cluster(**CLUSTER_KW, gpu_reads=False)
    try:
        # chunks are decoded on the CPU and copied to the GPU
        pipelines = client.run(lambda: __import__("zarr").config.get("codec_pipeline.path"))
        assert PIPELINE_PATH not in pipelines.values()
        assert not _worker_gpu_reads(client)
        adata = rsc.io.read_lazy(tmp_path / "dst.zarr", chunks=100)
        assert (adata.X.compute().get() != X).nnz == 0
    finally:
        client.close()
        client.cluster.close()


@pytest.mark.parametrize(("store", "gpu_reads"), [("converted", True), ("blosc", "auto")])
def test_worker_gpu_reads(tmp_path, store, gpu_reads, monkeypatch):
    zarr_kvikio = pytest.importorskip("zarr_kvikio")
    if not zarr_kvikio.available():
        pytest.skip("needs KvikIO and nvCOMP on the workers")

    X = sparse.random(500, 100, density=0.1, format="csr", dtype=np.float32)
    ad.io.write_zarr(tmp_path / "src.zarr", ad.AnnData(X), compressors=[BloscCodec()])
    path = tmp_path / "src.zarr"
    if store == "converted":
        rsc.io.convert_zarr(path, tmp_path / "dst.zarr", chunk_bytes=4096)
        path = tmp_path / "dst.zarr"

    # Only the workers need the GPU I/O dependencies.
    monkeypatch.setattr(zarr_kvikio, "available", lambda: False)
    before = zarr.config.get("codec_pipeline.path")
    client = rsc.dask.start_cluster(**CLUSTER_KW, gpu_reads=gpu_reads)
    with client.cluster, client:
        assert _worker_gpu_reads(client)
        X_lazy = read_elem_lazy(zarr.open_group(path, mode="r")["X"], chunks=(100, -1))
        # the workers read every chunk into GPU memory, whatever the store
        assert isinstance(X_lazy.blocks[0].compute(), cpx.csr_matrix)
        assert (rsc.get.X_to_GPU(X_lazy).compute().get() != X).nnz == 0
    assert zarr.config.get("codec_pipeline.path") == before


@needs_zarr_kvikio
def test_missing_worker_gpu_dependencies(monkeypatch):
    monkeypatch.setattr("zarr_kvikio.dask.enable", Mock(side_effect=ImportError("worker lacks nvCOMP")))
    with pytest.raises(ImportError, match="worker lacks nvCOMP"):
        rsc.dask.start_cluster(**CLUSTER_KW, gpu_reads=True)
    with pytest.warns(UserWarning, match="worker lacks nvCOMP"):
        client = rsc.dask.start_cluster(**CLUSTER_KW)
    with client.cluster, client:
        pipelines = client.run(lambda: __import__("zarr").config.get("codec_pipeline.path"))
        assert PIPELINE_PATH not in pipelines.values()


def test_cluster_in_spawned_process(monkeypatch):
    # what an unguarded `start_cluster()` in a script does in the workers it starts
    monkeypatch.setattr(multiprocessing.current_process(), "_inheriting", True, raising=False)
    with pytest.raises(RuntimeError, match=r"if __name__ == '__main__':"):
        rsc.dask.start_cluster(**CLUSTER_KW)


def test_cluster_missing_workers(monkeypatch):
    def no_workers(self, n_workers, timeout=None):
        raise TimeoutError

    monkeypatch.setattr(Client, "wait_for_workers", no_workers)
    with pytest.raises(RuntimeError, match=r"of 1 Dask workers started"):
        rsc.dask.start_cluster(**CLUSTER_KW)


def test_cluster_closed_if_client_fails(monkeypatch):
    cluster = Mock()
    monkeypatch.setattr("dask_cuda.LocalCUDACluster", lambda **kwargs: cluster)
    monkeypatch.setattr("distributed.Client", Mock(side_effect=ConnectionError("scheduler unavailable")))
    with pytest.raises(ConnectionError, match="scheduler unavailable"):
        rsc.dask.start_cluster(**CLUSTER_KW)
    cluster.close.assert_called_once_with()


@pytest.mark.parametrize(("gpus", "expected"), [("0,1", [0, 1]), ([2, 3], [2, 3]), ((1,), [1])])
def test_devices(gpus, expected):
    assert _devices(gpus) == expected


@pytest.mark.parametrize("gpus", ["", " , ", []])
def test_devices_empty(gpus):
    with pytest.raises(ValueError, match="at least one GPU"):
        _devices(gpus)


@pytest.mark.parametrize("gpu_reads", ["false", 0, 1, None])
def test_start_cluster_invalid_gpu_reads(gpu_reads):
    with pytest.raises(ValueError, match="gpu_reads"):
        rsc.dask.start_cluster(**CLUSTER_KW, gpu_reads=gpu_reads)


def test_override_external_lib_list(monkeypatch):
    seen: dict[str, object] = {}
    cluster = Mock(worker_spec={0: {}})
    client = Mock()

    def fake_cluster(**kwargs):
        seen.update(kwargs)
        return cluster

    monkeypatch.setattr("dask_cuda.LocalCUDACluster", fake_cluster)
    monkeypatch.setattr("distributed.Client", lambda _: client)
    result = rsc.dask.start_cluster(**CLUSTER_KW, gpu_reads=False, rmm_allocator_external_lib_list=["cupy", "torch"])
    assert result is client
    assert seen["rmm_allocator_external_lib_list"] == ["cupy", "torch"]


@pytest.mark.parametrize(
    ("has_ucxx", "kwargs", "expected_protocol"),
    [
        (True, {}, "tcp"),
        (True, {"pool_size": "1MiB"}, "ucx"),
        (True, {"rmm_async": False}, "ucx"),
        (True, {"pool_size": "1MiB", "rmm_managed_memory": True}, "tcp"),
        (True, {"rmm_async": False, "rmm_managed_memory": True}, "tcp"),
        (False, {"pool_size": "1MiB"}, "tcp"),
        (False, {"rmm_async": False}, "tcp"),
    ],
)
def test_protocol_auto_resolution(monkeypatch, has_ucxx, kwargs, expected_protocol):
    seen: dict[str, object] = {}
    cluster = Mock(worker_spec={0: {}})
    client = Mock()

    def fake_cluster(**cluster_kw):
        seen.update(cluster_kw)
        return cluster

    monkeypatch.setattr("rapids_singlecell.dask._cluster._warn_if_busy", lambda _: None)
    monkeypatch.setattr(
        "rapids_singlecell.dask._cluster.find_spec",
        lambda name: object() if has_ucxx and name == "distributed_ucxx" else None,
    )
    monkeypatch.setattr("dask_cuda.LocalCUDACluster", fake_cluster)
    monkeypatch.setattr("distributed.Client", lambda _: client)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = rsc.dask.start_cluster(gpus=[0], gpu_reads=False, **kwargs)
    assert result is client
    assert seen["protocol"] == expected_protocol
    assert not caught


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"rmm_pool_size": "1MiB"}, "pool_size"),
        ({"rmm_maximum_pool_size": "2GB"}, "max_pool_size"),
        ({"CUDA_VISIBLE_DEVICES": "0"}, "CUDA_VISIBLE_DEVICES"),
    ],
)
def test_start_cluster_rejected_kwargs(kwargs, match):
    with pytest.raises(TypeError, match=match):
        rsc.dask.start_cluster(gpus=[0], gpu_reads=False, **kwargs)


@pytest.mark.parametrize(
    ("options", "expected_pool", "expected_max"),
    [
        ({}, None, 750_000_000),
        ({"rmm_managed_memory": True}, 200_000_000, None),
        ({"rmm_async": False}, 200_000_000, 750_000_000),
        ({"pool_size": "0.25", "max_pool_size": 0.5}, 250_000_000, 500_000_000),
        ({"pool_size": "0 B", "max_pool_size": None}, None, None),
        ({"pool_size": "1MiB", "max_pool_size": "2GB"}, "1MiB", "2GB"),
        ({"pool_size": 1, "max_pool_size": "1.0"}, 1, 1_000_000_000),
    ],
)
def test_shared_memory_pool_sizes(monkeypatch, options, expected_pool, expected_max):
    cluster = Mock(return_value=Mock(worker_spec={0: {}}))
    monkeypatch.setattr("rapids_singlecell.dask._cluster._warn_if_busy", lambda _: None)
    monkeypatch.setattr("dask_cuda.utils.has_device_memory_resource", lambda: False)
    monkeypatch.setattr("distributed.system.MEMORY_LIMIT", 1_000_000_000)
    monkeypatch.setattr("dask_cuda.LocalCUDACluster", cluster)
    monkeypatch.setattr("distributed.Client", Mock())

    rsc.dask.start_cluster(gpus=[0], protocol="tcp", gpu_reads=False, **options)
    assert cluster.call_args.kwargs["rmm_pool_size"] == expected_pool
    assert cluster.call_args.kwargs["rmm_maximum_pool_size"] == expected_max


@pytest.mark.parametrize("dedicated", [True, False])
def test_pool_size_vs_max_pool_size(monkeypatch, dedicated):
    seen: dict[str, object] = {}
    cluster = Mock(worker_spec={0: {}})
    client = Mock()

    def fake_cluster(**cluster_kw):
        seen.update(cluster_kw)
        return cluster

    monkeypatch.setattr("rapids_singlecell.dask._cluster._warn_if_busy", lambda _: None)
    monkeypatch.setattr("dask_cuda.utils.has_device_memory_resource", lambda: dedicated)
    monkeypatch.setattr("dask_cuda.utils.get_device_total_memory", lambda idx=0: 80 * 2**30)
    monkeypatch.setattr("distributed.system.MEMORY_LIMIT", 1_000_000_000)
    monkeypatch.setattr("dask_cuda.LocalCUDACluster", fake_cluster)
    monkeypatch.setattr("distributed.Client", lambda _: client)

    result = rsc.dask.start_cluster(gpus=[0], protocol="tcp", gpu_reads=False, pool_size=0.8)
    assert result is client
    assert seen["rmm_pool_size"] == (0.8 if dedicated else 800_000_000)
    assert seen["rmm_maximum_pool_size"] is None

    with pytest.raises(ValueError, match="cannot exceed"):
        rsc.dask.start_cluster(gpus=[0], protocol="tcp", gpu_reads=False, pool_size=0.8, max_pool_size=0.5)

    with pytest.raises(ValueError, match="cannot exceed"):
        rsc.dask.start_cluster(gpus=[0], protocol="tcp", gpu_reads=False, rmm_async=False, max_pool_size=0.1)


def test_pool_size_vs_max_pool_size_heterogeneous_gpus(monkeypatch):
    seen: dict[str, object] = {}
    cluster = Mock(worker_spec={0: {}, 1: {}})
    client = Mock()
    mem_by_gpu = {0: 80 * 2**30, 1: 24 * 2**30}

    def fake_cluster(**cluster_kw):
        seen.update(cluster_kw)
        return cluster

    monkeypatch.setattr("rapids_singlecell.dask._cluster._warn_if_busy", lambda _: None)
    monkeypatch.setattr("dask_cuda.utils.has_device_memory_resource", lambda: True)
    monkeypatch.setattr("dask_cuda.utils.get_device_total_memory", lambda idx=0: mem_by_gpu[idx])
    monkeypatch.setattr("dask_cuda.LocalCUDACluster", fake_cluster)
    monkeypatch.setattr("distributed.Client", lambda _: client)

    result = rsc.dask.start_cluster(gpus=[0, 1], protocol="tcp", gpu_reads=False, pool_size="20GiB")
    assert result is client
    assert seen["rmm_pool_size"] == "20GiB"
    assert seen["rmm_maximum_pool_size"] is None

    with pytest.raises(ValueError, match=r"cannot exceed.*GPU 1"):
        rsc.dask.start_cluster(gpus=[0, 1], protocol="tcp", gpu_reads=False, pool_size="20GiB", max_pool_size=0.75)

    result = rsc.dask.start_cluster(
        gpus=[0, 1], n_workers=1, protocol="tcp", gpu_reads=False, pool_size="20GiB", max_pool_size=0.75
    )
    assert result is client
    assert seen["rmm_maximum_pool_size"] == 0.75

    result = rsc.dask.start_cluster(gpus=[0, 1], n_workers=1, protocol="tcp", gpu_reads=False, pool_size="20GiB")
    assert result is client
    assert seen["rmm_maximum_pool_size"] == 0.75


@pytest.mark.parametrize("protocol", ["ucx", "ucxx"])
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, r"rmm_async=True.*UCX CUDA IPC"),
        ({"rmm_managed_memory": True}, r"rmm_managed_memory=True.*UCX CUDA IPC"),
    ],
)
def test_explicit_ucx_with_rmm_async_warns(monkeypatch, protocol, kwargs, match):
    seen: dict[str, object] = {}
    cluster = Mock(worker_spec={0: {}})
    client = Mock()

    def fake_cluster(**cluster_kw):
        seen.update(cluster_kw)
        return cluster

    monkeypatch.setattr("rapids_singlecell.dask._cluster._warn_if_busy", lambda _: None)
    monkeypatch.setattr("dask_cuda.LocalCUDACluster", fake_cluster)
    monkeypatch.setattr("distributed.Client", lambda _: client)

    with pytest.warns(UserWarning, match=match):
        result = rsc.dask.start_cluster(gpus=[0], protocol=protocol, gpu_reads=False, **kwargs)
    assert result is client
    assert seen["protocol"] == protocol


@pytest.mark.parametrize("kwargs", [{"pool_size": "1MiB"}, {"rmm_async": False}])
def test_explicit_ucx_with_pool_allocator_no_warning(monkeypatch, kwargs):
    seen: dict[str, object] = {}
    cluster = Mock(worker_spec={0: {}})
    client = Mock()

    def fake_cluster(**cluster_kw):
        seen.update(cluster_kw)
        return cluster

    monkeypatch.setattr("rapids_singlecell.dask._cluster._warn_if_busy", lambda _: None)
    monkeypatch.setattr("dask_cuda.LocalCUDACluster", fake_cluster)
    monkeypatch.setattr("distributed.Client", lambda _: client)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = rsc.dask.start_cluster(gpus=[0], protocol="ucx", gpu_reads=False, **kwargs)
    assert result is client
    assert seen["protocol"] == "ucx"
    assert not caught


def test_enable_worker_gpu_reads_broken_import(monkeypatch):
    real_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "zarr_kvikio" or name.startswith("zarr_kvikio."):
            msg = "incompatible zarr internals"
            raise AttributeError(msg)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("rapids_singlecell.io._config.find_spec", lambda name: object())
    monkeypatch.setattr(builtins, "__import__", broken_import)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(AttributeError, match="incompatible zarr internals"):
            enable_worker_gpu_reads(Mock(), required=True)
    assert not caught

    with pytest.warns(UserWarning, match="incompatible zarr internals"):
        assert enable_worker_gpu_reads(Mock(), required=False) is None


def test_enable_worker_gpu_reads_old_anndata(monkeypatch):
    monkeypatch.setattr("rapids_singlecell.io._config.importlib.metadata.version", lambda pkg: "0.12.14")
    monkeypatch.setattr("rapids_singlecell.io._config.zarr_kvikio_or_none", lambda: object())

    with pytest.raises(ImportError, match="anndata>=0.13"):
        enable_worker_gpu_reads(Mock(), required=True)

    with pytest.warns(UserWarning, match="anndata>=0.13"):
        assert enable_worker_gpu_reads(Mock(), required=False) is None


def test_client_shutdown_restores_zarr_config():
    zarr_kvikio = pytest.importorskip("zarr_kvikio")
    if not zarr_kvikio.available():
        pytest.skip("needs KvikIO and nvCOMP on the workers")

    before = zarr.config.get("codec_pipeline.path")
    client = rsc.dask.start_cluster(**CLUSTER_KW, gpu_reads=True, dashboard_address=None)
    assert zarr.config.get("codec_pipeline.path") == PIPELINE_PATH
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            client.shutdown()
    finally:
        client.close()
        client.cluster.close()
    assert zarr.config.get("codec_pipeline.path") == before
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

from __future__ import annotations

import sys
import warnings
from importlib.util import find_spec
from pathlib import Path

import anndata as ad
import cupy as cp
import cupyx.scipy.sparse as cpx
import dask
import numpy as np
import pandas as pd
import pytest
import zarr
from anndata.experimental import read_elem_lazy
from dask.array import Array as DaskArray
from fsspec.implementations.asyn_wrapper import AsyncFileSystemWrapper
from fsspec.implementations.local import LocalFileSystem
from fsspec.implementations.memory import MemoryFileSystem
from scipy import sparse
from zarr.codecs import BloscCodec
from zarr.storage import FsspecStore, LocalStore, MemoryStore, StorePath, WrapperStore

import rapids_singlecell.io as rio
from rapids_singlecell.get import X_to_GPU
from rapids_singlecell.io import _convert, _read
from rapids_singlecell.io._config import PIPELINE_PATH, zarr_kvikio_or_none
from rapids_singlecell.io._read import _chunk_size

zk = zarr_kvikio_or_none()
gpu_io = pytest.mark.skipif(zk is None or not zk.available(), reason="needs KvikIO and nvCOMP")
needs_zarr_kvikio = pytest.mark.skipif(find_spec("zarr_kvikio") is None, reason="needs zarr-kvikio")


def make_adata(fmt: str = "csr", n_obs: int = 500, n_vars: int = 300) -> ad.AnnData:
    rng = np.random.default_rng(0)
    X = sparse.random(
        n_obs,
        n_vars,
        density=0.1,
        format="csr" if fmt == "dense" else fmt,
        dtype=np.float32,
        rng=rng,
    )
    X = X.toarray() if fmt == "dense" else X
    obs = pd.DataFrame(
        {"cell_type": pd.Categorical(rng.choice(["a", "b", "c"], n_obs))},
        index=[f"cell{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(index=[f"gene{i}" for i in range(n_vars)])
    return ad.AnnData(X=X, obs=obs, var=var)


def write_blosc(adata: ad.AnnData, path: Path) -> Path:
    """A store like most existing ones: blosc-compressed, which the GPU cannot decode."""
    ad.io.write_zarr(path, adata, compressors=[BloscCodec()])
    return path


def convert(adata: ad.AnnData, tmp_path: Path) -> Path:
    src = write_blosc(adata, tmp_path / "src.zarr")
    dst = tmp_path / "dst.zarr"
    rio.convert_zarr(src, dst, chunk_bytes=1024, chunks_per_shard=4)
    return dst


@needs_zarr_kvikio
@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_convert_zarr(tmp_path, fmt):
    adata = make_adata(fmt)
    dst = convert(adata, tmp_path)

    x = zarr.open_group(dst, mode="r")["X"]
    if fmt != "dense":
        assert x["indices"].dtype == x["indptr"].dtype == np.int32
    converted = ad.io.read_zarr(dst)
    pd.testing.assert_frame_equal(converted.obs, adata.obs)
    pd.testing.assert_frame_equal(converted.var, adata.var)

    if fmt == "dense":
        np.testing.assert_array_equal(converted.X, adata.X)
        # a row (300 float32) is larger than a chunk (1024 bytes): rows in pieces of 256 values
        assert x.chunks == (1, 256)
    else:
        assert (converted.X != adata.X).nnz == 0
        rows, cols = [1, 3], [4, 2]
        assert (converted[rows, cols].copy().X != adata[rows, cols].copy().X).nnz == 0
        assert x["data"].chunks == (256,)  # 1024 bytes of float32
        assert x["data"].shards == (256 * 4,)

    store = rio.check(dst, verbose=False)
    assert store["read_lazy_compatible"] == (fmt != "csc")
    assert store["local_fast_path"]
    assert store["problems"] == []
    original = rio.check(tmp_path / "src.zarr", verbose=False)
    assert not original["local_fast_path"]
    assert any("cannot be decoded on the GPU" in p for p in original["problems"])


@needs_zarr_kvikio
def test_convert_complex_matrix_by_shard(tmp_path, monkeypatch):
    matrix = np.arange(24, dtype=np.float32).reshape(8, 3) * (1 + 2j)
    src, dst = tmp_path / "src.zarr", tmp_path / "dst.zarr"
    ad.io.write_elem(zarr.open_group(src, mode="w"), "X", matrix)
    rows_per_read = []
    getitem = zarr.Array.__getitem__

    def record_read(array, key):
        block = getitem(array, key)
        if array.store.root == src:
            rows_per_read.append(block.shape[0])
        return block

    monkeypatch.setattr(zarr.Array, "__getitem__", record_read)
    rio.convert_zarr(src, dst, chunk_bytes=matrix[0].nbytes, chunks_per_shard=2)
    assert max(rows_per_read) <= 2
    converted = zarr.open_group(dst, mode="r")["X"]
    assert converted.dtype == matrix.dtype
    np.testing.assert_array_equal(converted[:], matrix)


@needs_zarr_kvikio
def test_convert_3d_array_chunked(tmp_path, monkeypatch):
    img = np.arange(12 * 8 * 3, dtype=np.uint8).reshape(12, 8, 3)
    src, dst = tmp_path / "src.zarr", tmp_path / "dst.zarr"
    root = zarr.open_group(src, mode="w")
    ad.io.write_elem(root, "X", np.eye(2, dtype=np.float32))
    uns = root.create_group("uns")
    uns.attrs.update({"encoding-type": "dict", "encoding-version": "0.1.0"})
    arr = uns.create_array("img", data=img, chunks=(3, 8, 3))
    arr.attrs.update({"encoding-type": "array", "encoding-version": "0.2.0", "custom": "meta"})

    slices_per_read = []
    getitem = zarr.Array.__getitem__

    def record_read(array, key):
        block = getitem(array, key)
        if array.store.root == src and array.path == "uns/img":
            slices_per_read.append(block.shape[0])
        return block

    monkeypatch.setattr(zarr.Array, "__getitem__", record_read)
    rio.convert_zarr(src, dst)
    assert slices_per_read
    assert max(slices_per_read) <= 3
    converted = zarr.open_group(dst, mode="r")["uns"]["img"]
    np.testing.assert_array_equal(converted[:], img)
    assert dict(converted.attrs) == dict(arr.attrs)


@needs_zarr_kvikio
def test_convert_3d_array_bounded_trailing_axes(tmp_path, monkeypatch):
    img = np.arange(16 * 16, dtype=np.uint8).reshape(1, 16, 16)
    src, dst = tmp_path / "src.zarr", tmp_path / "dst.zarr"
    root = zarr.open_group(src, mode="w")
    ad.io.write_elem(root, "X", np.eye(2, dtype=np.float32))
    uns = root.create_group("uns")
    uns.attrs.update({"encoding-type": "dict", "encoding-version": "0.1.0"})
    arr = uns.create_array("img", data=img, chunks=(1, 4, 4))
    arr.attrs.update({"encoding-type": "array", "encoding-version": "0.2.0", "custom": "meta"})

    read_bytes = []
    getitem = zarr.Array.__getitem__

    def record_read(array, key):
        block = getitem(array, key)
        if array.store.root == src and array.path == "uns/img":
            read_bytes.append(block.nbytes)
        return block

    monkeypatch.setattr(_convert, "_MAX_ND_COPY_BYTES", 64)
    monkeypatch.setattr(zarr.Array, "__getitem__", record_read)
    rio.convert_zarr(src, dst)
    assert read_bytes
    assert max(read_bytes) <= 64
    converted = zarr.open_group(dst, mode="r")["uns"]["img"]
    np.testing.assert_array_equal(converted[:], img)
    assert dict(converted.attrs) == dict(arr.attrs)


@needs_zarr_kvikio
@pytest.mark.parametrize(
    ("dtype", "sentinel", "corrupted_value"),
    [
        (np.float32, np.nan, -999.0),
        (np.complex64, complex(1.0, np.nan), complex(2.0, np.nan)),
        (np.complex128, complex(1.0, np.nan), complex(2.0, np.nan)),
    ],
)
def test_convert_3d_array_verify(tmp_path, monkeypatch, dtype, sentinel, corrupted_value):
    img = np.arange(2 * 4 * 3, dtype=dtype).reshape(2, 4, 3)
    img[0, 0, 0] = sentinel
    src, dst_ok, dst_bad = tmp_path / "src.zarr", tmp_path / "dst_ok.zarr", tmp_path / "dst_bad.zarr"
    root = zarr.open_group(src, mode="w")
    ad.io.write_elem(root, "X", np.eye(2, dtype=np.float32))
    uns = root.create_group("uns")
    uns.attrs.update({"encoding-type": "dict", "encoding-version": "0.1.0"})
    arr = uns.create_array("img", data=img, chunks=(1, 4, 3))
    arr.attrs.update({"encoding-type": "array", "encoding-version": "0.2.0"})

    rio.convert_zarr(src, dst_ok, verify=True)
    actual_ok = zarr.open_group(dst_ok, mode="r")["uns"]["img"][:]
    if np.iscomplexobj(img):
        np.testing.assert_array_equal(actual_ok.real, img.real)
        np.testing.assert_array_equal(actual_ok.imag, img.imag)
    else:
        np.testing.assert_array_equal(actual_ok, img)

    setitem = zarr.Array.__setitem__

    def corrupt_write(array, key, value):
        if array.store.root == dst_bad and array.path == "uns/img":
            corrupted = np.array(value, copy=True)
            corrupted.flat[0] = corrupted_value
            return setitem(array, key, corrupted)
        return setitem(array, key, value)

    monkeypatch.setattr(zarr.Array, "__setitem__", corrupt_write)
    with pytest.raises(ValueError, match="Verification failed"):
        rio.convert_zarr(src, dst_bad, verify=True)


@needs_zarr_kvikio
@pytest.mark.parametrize("dtype", [np.float64, np.bool_])
def test_convert_large_sparse_indices(tmp_path, dtype):
    col = 2**31
    matrix = sparse.csr_matrix((np.array([1], dtype=dtype), ([0], [col])), shape=(2, col + 10))
    src = tmp_path / "src.zarr"
    ad.io.write_elem(zarr.open_group(src, mode="w"), "X", matrix)
    dst = tmp_path / "dst.zarr"
    rio.convert_zarr(src, dst)
    x = zarr.open_group(dst, mode="r")["X"]
    assert x["indices"].dtype == x["indptr"].dtype == np.int64
    assert x["indices"].chunks[0] * x["indices"].dtype.itemsize <= 256 << 10
    assert rio.check(dst, verbose=False)["problems"] == []
    np.testing.assert_array_equal(x["indices"][:], [col])
    block = X_to_GPU(read_elem_lazy(x, chunks=(2, -1))).compute()
    assert block.indices.dtype == block.indptr.dtype == np.int64
    np.testing.assert_array_equal(block.indices.get(), [col])


@needs_zarr_kvikio
def test_convert_zarr_separate_directories(tmp_path):
    src = tmp_path / "src.zarr"
    ad.io.write_elem(zarr.open_group(src, mode="w"), "X", np.ones((2, 2)))
    alias = tmp_path / "alias"
    alias.symlink_to(src, target_is_directory=True)
    child = alias / "dst.zarr"
    root = StorePath(LocalStore(tmp_path))
    for dst in (child, str(child), child.as_uri(), LocalStore(child), root / "alias/dst.zarr", root):
        with pytest.raises(ValueError, match="must not contain one another"):
            rio.convert_zarr(root / src.name, dst)
    assert not child.exists()
    assert not (tmp_path / "zarr.json").exists()

    sibling = root / "dst.zarr"
    rio.convert_zarr(root / src.name, sibling)
    assert zarr.open_group(sibling, mode="r", use_consolidated=True)["X"].shape == (2, 2)


@needs_zarr_kvikio
@pytest.mark.parametrize(
    ("option", "value"), [("chunk_bytes", 0), ("chunks_per_shard", -1), ("n_threads", 1.5), ("level", 23)]
)
def test_convert_rejects_invalid_settings_before_writing(tmp_path, option, value):
    src, dst = tmp_path / "src", tmp_path / "dst"
    ad.io.write_elem(zarr.open_group(src, mode="w"), "X", np.eye(2))
    with pytest.raises(ValueError):
        rio.convert_zarr(src, dst, **{option: value})
    assert not dst.exists()


@needs_zarr_kvikio
@pytest.mark.parametrize("use_uri", [False, True])
def test_convert_store_subgroups(tmp_path, use_uri):
    if use_uri:
        parent = f"memory://{tmp_path.name}"
        src, dst, nested = (f"{parent}/{key}" for key in ("src", "src-copy", "src/child"))
    else:
        parent = StorePath(MemoryStore())
        src, dst, nested = (parent / key for key in ("src", "src-copy", "src/child"))
    ad.io.write_elem(zarr.open_group(src, mode="w"), "X", np.eye(2))
    for overlapping in (nested, parent):
        with pytest.raises(ValueError, match="must not contain one another"):
            rio.convert_zarr(src, overlapping)
    assert list(zarr.open_group(src, mode="r", use_consolidated=False)) == ["X"]
    rio.convert_zarr(src, dst, level=-1)
    np.testing.assert_array_equal(zarr.open_group(dst, mode="r", use_consolidated=True)["X"][:], np.eye(2))


@needs_zarr_kvikio
def test_convert_overlapping_store_handles(tmp_path):
    backing: dict[str, object] = {}
    mem_src = StorePath(MemoryStore(backing), "src")
    ad.io.write_elem(zarr.open_group(mem_src, mode="w"), "X", np.eye(2))
    keys_before = set(backing)
    for overlapping in (
        StorePath(MemoryStore(backing), "src/child"),
        StorePath(WrapperStore(MemoryStore(backing)), "src/dst"),
        MemoryStore(backing),
        backing,
    ):
        with pytest.raises(ValueError, match="must not contain one another"):
            rio.convert_zarr(mem_src, overlapping)
    assert set(backing) == keys_before

    raw_backing: dict[str, object] = {}
    ad.io.write_elem(zarr.open_group(raw_backing, mode="w"), "X", np.eye(2))
    with pytest.raises(ValueError, match="must not contain one another"):
        rio.convert_zarr(raw_backing, StorePath(MemoryStore(raw_backing), "child"))

    prefix = f"memory://{tmp_path.name}_handles"
    fs_src = FsspecStore.from_url(f"{prefix}/src")
    ad.io.write_elem(zarr.open_group(fs_src, mode="w"), "X", np.eye(2))
    for overlapping in (
        FsspecStore.from_url(f"{prefix}/src/child"),
        FsspecStore.from_url(prefix),
        f"{prefix}/src/child",
    ):
        with pytest.raises(ValueError, match="must not contain one another"):
            rio.convert_zarr(fs_src, overlapping)

    mem_src_opts = FsspecStore(
        AsyncFileSystemWrapper(MemoryFileSystem(batch_size=4), asynchronous=True, batch_size=4),
        path=f"/{tmp_path.name}_opts/src",
    )
    mem_dst_opts = FsspecStore(
        AsyncFileSystemWrapper(MemoryFileSystem(batch_size=8), asynchronous=True, batch_size=8),
        path=f"/{tmp_path.name}_opts/src/child",
    )
    ad.io.write_elem(zarr.open_group(mem_src_opts, mode="w"), "X", np.eye(2))
    with pytest.raises(ValueError, match="must not contain one another"):
        rio.convert_zarr(mem_src_opts, mem_dst_opts)
    assert list(zarr.open_group(mem_src_opts, mode="r", use_consolidated=False)) == ["X"]

    local_src = tmp_path / "local_src.zarr"
    ad.io.write_elem(zarr.open_group(local_src, mode="w"), "X", np.eye(2))
    local_child = local_src / "child"
    local_fs_dst = FsspecStore(
        AsyncFileSystemWrapper(LocalFileSystem(batch_size=4), asynchronous=True, batch_size=4),
        path=str(local_child),
    )
    with pytest.raises(ValueError, match="must not contain one another"):
        rio.convert_zarr(local_src, local_fs_dst)
    assert not local_child.exists()

    fs = MemoryFileSystem()
    mapper_src = fs.get_mapper(f"/{tmp_path.name}_mapper/src")
    mapper_child = fs.get_mapper(f"/{tmp_path.name}_mapper/src/child")
    ad.io.write_elem(zarr.open_group(mapper_src, mode="w"), "X", np.eye(2))
    with pytest.raises(ValueError, match="must not contain one another"):
        rio.convert_zarr(mapper_src, mapper_child)
    assert list(zarr.open_group(mapper_src, mode="r", use_consolidated=False)) == ["X"]

    s3_src = _convert._store_location("s3://bucket/src")
    s3a_child = _convert._store_location("s3a://bucket/src/child")
    assert s3_src is not None and s3a_child is not None
    assert s3_src[0] == s3a_child[0] == ("fsspec", "s3", {})
    assert s3a_child[1].is_relative_to(s3_src[1])


@needs_zarr_kvikio
@pytest.mark.parametrize(("group", "encoding"), [(False, "array"), (False, "csr_matrix"), (True, "array")])
def test_convert_requires_matrix(tmp_path, group, encoding):
    src, dst = tmp_path / "src", tmp_path / "dst"
    root = zarr.open_group(src, mode="w")
    x = root.create_group("X") if group else root.create_array("X", data=np.arange(3))
    x.attrs["encoding-type"] = encoding
    with pytest.raises(ValueError, match="two-dimensional dense array"):
        rio.convert_zarr(src, dst)
    assert not dst.exists()


@gpu_io
@pytest.mark.parametrize("enabled", [True, False], ids=["enabled", "not_enabled"])
@pytest.mark.parametrize("fmt", ["csr", "dense"])
def test_read_lazy_gpu(tmp_path, enabled, fmt, monkeypatch):
    adata = make_adata(fmt)
    dst = convert(adata, tmp_path)
    if enabled:
        zk.enable()
    pipeline = zarr.config.get("codec_pipeline.path")

    def unexpected_probe(*args):
        pytest.fail("Explicit chunks must skip sizing probes")

    monkeypatch.setattr(_read, "_client", unexpected_probe)
    monkeypatch.setattr(_read, "_describe_X", unexpected_probe)
    lazy = rio.read_lazy(dst, chunks=100)
    assert isinstance(lazy.X, DaskArray)
    assert isinstance(lazy.X._meta, cpx.csr_matrix if fmt == "csr" else cp.ndarray)
    assert lazy.X.chunks[0] == (100,) * 5
    # without `enable()`, chunks are decoded on the CPU and copied
    result = lazy.X.compute().get()
    if fmt == "csr":
        assert (result != adata.X).nnz == 0
    else:
        np.testing.assert_array_equal(result, adata.X)
    pd.testing.assert_frame_equal(lazy.obs, adata.obs)
    assert zarr.config.get("codec_pipeline.path") == pipeline  # no global changes


@pytest.mark.parametrize(
    "enabled",
    [pytest.param(True, marks=gpu_io), False],
    ids=["enabled", "not_enabled"],
)
def test_read_lazy_blosc(tmp_path, enabled):
    adata = make_adata()
    src = write_blosc(adata, tmp_path / "src.zarr")
    if enabled:
        zk.enable()

    lazy = rio.read_lazy(src, chunks=100)  # blosc: decoded on the CPU, then copied
    assert isinstance(lazy.X._meta, cpx.csr_matrix)
    assert (lazy.X.compute().get() != adata.X).nnz == 0


def test_read_lazy_needs_rows(tmp_path):
    make_adata("csc").write_zarr(tmp_path / "csc.zarr")
    with pytest.raises(ValueError, match=r"CSR matrix or a dense array"):
        rio.read_lazy(tmp_path / "csc.zarr")


@pytest.mark.parametrize("fmt", ["dense", "csr"])
def test_read_lazy_explicit_chunks(tmp_path, fmt):
    path = tmp_path / "cells.zarr"
    make_adata(fmt, n_obs=4, n_vars=3).write_zarr(path)
    for chunks in (0, -2, 1.5, True):
        with pytest.raises(ValueError, match="a positive integer, or -1"):
            rio.read_lazy(path, chunks=chunks)
    assert rio.read_lazy(path, chunks=np.int64(-1)).X.chunks == ((4,), (3,))


@needs_zarr_kvikio
def test_read_lazy_integer_csr(tmp_path, capsys):
    adata = ad.AnnData(sparse.csr_matrix([[1, 0], [0, 3]], dtype=np.int32))
    dst = convert(adata, tmp_path)
    converted = ad.io.read_zarr(dst).X
    assert converted.dtype == adata.X.dtype
    assert (converted != adata.X).nnz == 0
    report = rio.check(dst)
    assert report["local_fast_path"]
    assert not report["read_lazy_compatible"]
    assert "CSR `X` has dtype int32" in report["read_lazy_problem"]
    assert report["read_lazy_problem"] in capsys.readouterr().out
    with pytest.raises(ValueError, match="CSR `X` has dtype int32"):
        rio.read_lazy(dst)


def test_read_lazy_dense_dtype(tmp_path):
    matrix = np.arange(6).reshape(3, 2).astype("datetime64[ns]")
    path = tmp_path / "dates.zarr"
    ad.AnnData(X=matrix).write_zarr(path)
    np.testing.assert_array_equal(ad.io.read_zarr(path).X, matrix)
    report = rio.check(path, verbose=False)
    assert not report["read_lazy_compatible"]
    assert "Dense `X` has dtype datetime64" in report["read_lazy_problem"]
    with pytest.raises(ValueError, match="Dense `X` has dtype datetime64"):
        rio.read_lazy(path)


def test_read_lazy_preserves_slots(tmp_path):
    adata = make_adata(n_obs=8, n_vars=6)
    adata.layers["counts"] = adata.X.copy()
    adata.obsm["X_pca"] = np.ones((8, 2))
    adata.varm["PCs"] = np.ones((6, 2))
    adata.obsp["connectivities"] = sparse.eye(8, format="csr")
    adata.varp["covariance"] = np.eye(6)
    adata.uns["neighbors"] = {"n_neighbors": 3}
    adata.raw = adata.copy()
    src = write_blosc(adata, tmp_path / "src.zarr")

    lazy = rio.read_lazy(src, chunks=4)
    pd.testing.assert_frame_equal(lazy.obs, adata.obs)
    pd.testing.assert_frame_equal(lazy.var, adata.var)
    for slot, key in [
        ("layers", "counts"),
        ("obsm", "X_pca"),
        ("varm", "PCs"),
        ("obsp", "connectivities"),
        ("varp", "covariance"),
    ]:
        assert isinstance(getattr(lazy, slot)[key], DaskArray)
    assert lazy.uns["neighbors"] == adata.uns["neighbors"]
    assert isinstance(lazy.raw.X, DaskArray)
    assert (lazy.layers["counts"].compute() != adata.layers["counts"]).nnz == 0


def test_read_lazy_warns_unsupported_sparse_layer_with_gpu_reads(tmp_path):
    adata = make_adata(n_obs=8, n_vars=6)
    adata.layers["counts"] = sparse.csr_matrix(np.eye(8, 6, dtype=np.int32))
    adata.obsp["connectivities"] = sparse.csr_matrix(np.eye(8, dtype=np.int32))
    src = write_blosc(adata, tmp_path / "src.zarr")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        rio.read_lazy(src, chunks=4)
    assert not caught

    with zarr.config.set({"codec_pipeline.path": PIPELINE_PATH}):
        with pytest.warns(
            UserWarning,
            match=r"layers\['counts'\] \(int32\), obsp\['connectivities'\] \(int32\)",
        ):
            rio.read_lazy(src, chunks=4)


@gpu_io
def test_read_lazy_auto_csr_tail(tmp_path):
    adata = make_adata(n_obs=20_001, n_vars=4)
    src = write_blosc(adata, tmp_path / "src.zarr")
    with zk.enable():
        x = rio.read_lazy(src).X
        assert 1 not in x.chunks[0]
        assert (x.compute().get() != adata.X).nnz == 0


def test_read_lazy_dense_chunk_budget(tmp_path):
    adata = make_adata("dense", n_obs=10, n_vars=8)
    src = write_blosc(adata, tmp_path / "src.zarr")
    with dask.config.set({"array.chunk-size": "128 B"}):
        assert rio.read_lazy(src).X.chunks == ((4, 4, 2), (8,))


@pytest.mark.parametrize(
    ("n_obs", "n_gpus", "expected"),
    [
        (11_441_407, 2, 105_000),  # ~55 chunks per GPU
        (11_441_407, 1, 200_000),  # capped
        (500_000, 2, 20_000),  # at least 20k
        (11_441_407, None, 20_000),  # CPU reads
        (5_000, 1, 5_000),  # small data: one chunk
    ],
)
def test_chunk_size(n_obs, n_gpus, expected):
    assert _chunk_size(n_obs, n_gpus=n_gpus) == expected


@needs_zarr_kvikio
def test_check(tmp_path, capsys):
    dst = convert(make_adata("csc"), tmp_path)
    report = rio.check(dst)
    assert report["local_fast_path"]
    assert not report["read_lazy_compatible"]
    assert "CSR matrix or a dense array" in capsys.readouterr().out


def test_missing_X_raises(tmp_path):
    path = tmp_path / "no_x.zarr"
    ad.AnnData(obs=pd.DataFrame(index=["a", "b"])).write_zarr(path)
    with pytest.raises(ValueError, match="no `X` matrix"):
        rio.check(path, verbose=False)
    with pytest.raises(ValueError, match="no `X` matrix"):
        rio.read_lazy(path)
    if find_spec("zarr_kvikio") is not None:
        with pytest.raises(ValueError, match="no `X` matrix"):
            rio.convert_zarr(path, tmp_path / "dst.zarr")
        assert not (tmp_path / "dst.zarr").exists()


@needs_zarr_kvikio
def test_check_memory_store(capsys):
    store = zarr.storage.MemoryStore()
    ad.io.write_elem(zarr.open_group(store, mode="w"), "X", np.arange(6).reshape(2, 3))
    report = rio.check(store)
    assert report["read_lazy_compatible"]
    assert not report["local_fast_path"]
    assert not report["arrays"]["X"]["gpu_readable"]
    assert "MemoryStore uses Zarr's GPU-buffer pipeline" in capsys.readouterr().out


def _offsets_in_order(arr: zarr.Array) -> bool:
    n = arr.shards[0] // arr.chunks[0]
    root = Path(arr.store.root) / arr.path / "c"
    for shard in root.iterdir():
        raw = shard.read_bytes()
        offsets = np.frombuffer(raw[-(16 * n + 4) : -4], "<u8")[0::2]
        offsets = offsets[offsets != 2**64 - 1].astype(np.int64)
        if (np.diff(offsets) < 0).any():
            return False
    return True


@needs_zarr_kvikio
@pytest.mark.skipif(find_spec("zarrs") is None, reason="needs zarrs")
def test_convert_zarr_orders_shards(tmp_path):
    """The chunks of every shard are stored in order, even with zarrs (which doesn't) installed."""
    adata = make_adata(n_obs=4000)
    src = write_blosc(adata, tmp_path / "src.zarr")
    rio.convert_zarr(src, tmp_path / "dst.zarr", chunk_bytes=1024, chunks_per_shard=64)
    x = zarr.open_group(tmp_path / "dst.zarr", mode="r")["X"]
    assert _offsets_in_order(x["data"])
    assert _offsets_in_order(x["indices"])


def test_without_zarr_kvikio(tmp_path, monkeypatch, capsys):
    adata = make_adata()
    src = write_blosc(adata, tmp_path / "src.zarr")
    pipeline = zarr.config.get("codec_pipeline.path")
    monkeypatch.setitem(sys.modules, "zarr_kvikio", None)

    lazy = rio.read_lazy(src, chunks=100)
    assert zarr.config.get("codec_pipeline.path") == pipeline
    assert (lazy.X.compute().get() != adata.X).nnz == 0
    report = rio.check(src)
    assert report["read_lazy_compatible"]
    assert report["local_fast_path"] is None
    assert report["arrays"] == {}
    assert "needs zarr-kvikio" in capsys.readouterr().out
    with pytest.raises(ImportError, match="pip install zarr-kvikio"):
        rio.convert_zarr(src, tmp_path / "dst.zarr")

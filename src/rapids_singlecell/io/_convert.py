from __future__ import annotations

import math
from os import PathLike
from pathlib import Path, PurePath, PurePosixPath
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlparse

import anndata as ad
import numpy as np
import zarr
from zarr.abc.store import Store
from zarr.codecs import ZstdCodec
from zarr.storage import FsspecStore, LocalStore, MemoryStore, StorePath, WrapperStore

from ._check import _SPARSE_ENCODINGS, _open_X
from ._config import _ZARR_CONFIG_LOCK, _zarr_kvikio

if TYPE_CHECKING:
    from zarr.storage import StoreLike


def convert_zarr(
    src: StoreLike,
    dst: StoreLike,
    *,
    chunk_bytes: int = 256 << 10,
    chunks_per_shard: int = 512,
    level: int = 3,
    n_threads: int = 16,
    verify: bool = True,
) -> None:
    """Rewrite an AnnData zarr store so it can be read fast on the GPU.

    The new store has the same AnnData content, with `X` laid out for GPU decoding by zarr-kvikio.

    * It is zstd-compressed (which nvCOMP decodes on the GPU), in chunks of `chunk_bytes`:
      nvCOMP decodes every chunk with a single thread block, so large chunks decode slowly.
      A sparse `X` is chunked along `data`, `indices` and `indptr`; a dense `X` by whole rows
      (or row pieces, if a single row is larger than `chunk_bytes`).
    * The chunks are sharded, `chunks_per_shard` per file, so a read opens a few files
      instead of one per chunk.
    * Sparse indices and offsets use signed 32- or 64-bit integers for SciPy compatibility.

    Other matrices (e.g. in `layers`, `raw`, `obsm` or `obsp`) are streamed the same way,
    so none is read into memory at once; all other elements (`obs`, `var`, `uns`, …)
    are copied unchanged.
    Conversions run one at a time per process. Other Zarr reads in this process see the
    temporary CPU buffer and codec settings during conversion.

    Parameters
    ----------
    src
        The AnnData zarr store to convert. Its `X` must be a CSR or CSC matrix or a dense array.
    dst
        Where to write the new store (must not exist). Source and destination must not contain one another.
        A failure after writing starts can leave a partial store. Use a fresh destination when retrying.
    chunk_bytes
        Size of the (decompressed) chunks, in bytes.
    chunks_per_shard
        Chunks per shard (file).
    level
        zstd compression level.
    n_threads
        Threads to convert shards with.
    verify
        Read the converted matrices back and check they are identical to the source.
    """
    zk = _zarr_kvikio()
    opts = {
        "chunk_bytes": _positive_int("chunk_bytes", chunk_bytes),
        "chunks_per_shard": _positive_int("chunks_per_shard", chunks_per_shard),
        "level": ZstdCodec(level=level).level,
        "n_threads": _positive_int("n_threads", n_threads),
        "verify": verify,
    }
    with _ZARR_CONFIG_LOCK, zk.cpu_pipeline():
        src_g = zarr.open_group(src, mode="r")
        x = _open_X(src_g)
        fmt = x.attrs.get("encoding-type")
        if not (
            (isinstance(x, zarr.Group) and fmt in _SPARSE_ENCODINGS)
            or (isinstance(x, zarr.Array) and x.ndim == 2 and fmt == "array")
        ):
            msg = f"`X` must be a CSR or CSC matrix or a two-dimensional dense array, got {fmt!r}."
            raise ValueError(msg)
        source, destination = _store_location(src), _store_location(dst)
        if source is not None and destination is not None and source[0] == destination[0]:
            src_path, dst_path = source[1], destination[1]
            if src_path.is_relative_to(dst_path) or dst_path.is_relative_to(src_path):
                msg = "The source and destination Zarr paths must not contain one another."
                raise ValueError(msg)
        dst_g = zarr.open_group(dst, mode="w-", zarr_format=3)
        dst_g.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
        for key, elem in src_g.members():
            _copy(zk, elem, dst_g, key, opts)
        zarr.consolidate_metadata(dst_g.store_path)


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
        msg = f"`{name}` must be a positive integer."
        raise ValueError(msg)
    return int(value)


_FSSPEC_NAMESPACE_OPTS = frozenset(
    {"endpoint_url", "host", "port", "account_name", "project", "bucket", "root", "base_url"}
)


def _fsspec_namespace_key(fs: Any) -> object:
    sources = []
    sync_fs = getattr(fs, "sync_fs", None)
    if sync_fs is not None:
        sources.append(getattr(sync_fs, "storage_options", None))
    sources.append(getattr(fs, "storage_options", None))
    if not any(isinstance(raw, dict) for raw in sources):
        return id(fs)
    ns: dict[str, Any] = {}
    for raw in sources:
        if not isinstance(raw, dict):
            continue
        for mapping in (raw.get("client_kwargs"), raw):
            if isinstance(mapping, dict):
                for k, v in mapping.items():
                    if k in _FSSPEC_NAMESPACE_OPTS and v is not None:
                        ns[k] = v
    return ns


_SCHEME_ALIASES = {"s3a": "s3", "gcs": "gs", "local": "file"}


def _as_fsmap_store(store: object) -> FsspecStore | None:
    try:
        from fsspec.mapping import FSMap  # type: ignore[import-untyped]
    except ImportError:
        return None
    if isinstance(store, FSMap):
        return FsspecStore.from_mapper(store)
    return None


def _canonical_scheme(scheme: str) -> str:
    if scheme in {"", "file"}:
        return scheme
    try:
        from fsspec.registry import get_filesystem_class  # type: ignore[import-untyped]

        proto = get_filesystem_class(scheme).protocol
    except (ImportError, ValueError):
        return _SCHEME_ALIASES.get(scheme, scheme)
    if isinstance(proto, str):
        return proto or scheme
    if isinstance(proto, tuple) and proto:
        return str(proto[0])
    return _SCHEME_ALIASES.get(scheme, scheme)


def _store_location(store: StoreLike) -> tuple[object, PurePath] | None:
    if (fs_store := _as_fsmap_store(store)) is not None:
        store = StorePath(fs_store)
    elif isinstance(store, Store):
        store = StorePath(store)
    if isinstance(store, StorePath):
        inner = store.store
        while isinstance(inner, WrapperStore):
            inner = inner._store
        if isinstance(inner, LocalStore):
            store = inner.root / store.path
        elif isinstance(inner, MemoryStore):
            return ("memory", id(inner._store_dict)), PurePosixPath("/", store.path.lstrip("/"))
        elif isinstance(inner, FsspecStore):
            proto = inner.fs.protocol
            protocols = (proto,) if isinstance(proto, str) else tuple(proto)
            if "file" in protocols:
                return None, (Path(inner.path) / store.path.lstrip("/")).resolve()
            if "memory" in protocols:
                key: tuple[object, ...] = ("fsspec", "memory", {})
            else:
                key = ("fsspec", protocols[0] if protocols else proto, _fsspec_namespace_key(inner.fs))
            return key, PurePosixPath("/", inner.path.lstrip("/"), store.path.lstrip("/"))
        else:
            return id(inner), PurePosixPath("/", store.path.lstrip("/"))
    if isinstance(store, str):
        url = urlparse(store)
        scheme = _canonical_scheme(url.scheme)
        if scheme not in {"", "file"}:
            return ("fsspec", scheme, {}), PurePosixPath("/", url.netloc, url.path.lstrip("/"))
        store = Path(url.path.lstrip("/") if url.scheme and url.netloc else url.path)
    if isinstance(store, PathLike) and getattr(store, "protocol", "") in {"", "file"}:
        return None, Path(store).resolve()
    if isinstance(store, dict):
        return ("memory", id(store)), PurePosixPath("/")
    return None


# elements whose children are copied one by one, so no matrix is read into memory at once
_MAPPINGS = {"dict", "raw"}
_MAX_ND_COPY_BYTES = 64 << 20


def _copy(zk: Any, elem: zarr.Array | zarr.Group, dst_g: zarr.Group, key: str, opts: dict[str, Any]) -> None:
    enc = elem.attrs.get("encoding-type")
    if enc in _SPARSE_ENCODINGS and isinstance(elem, zarr.Group):
        _convert_sparse(zk, elem, dst_g.create_group(key), opts)
    elif enc in _MAPPINGS and isinstance(elem, zarr.Group):
        sub = dst_g.create_group(key)
        sub.attrs.update(dict(elem.attrs))
        for k, child in elem.members():
            _copy(zk, child, sub, k, opts)
    elif (
        enc == "array" and isinstance(elem, zarr.Array) and elem.ndim >= 1 and elem.dtype.kind in "biufc" and elem.size
    ):
        if elem.ndim == 2:
            zk.convert_array(elem, dst_g, key, **opts)
        else:
            _copy_array_chunked(elem, dst_g, key, verify=opts["verify"])
    else:
        ad.io.write_elem(dst_g, key, ad.io.read_elem(elem))


def _copy_array_chunked(src: zarr.Array, dst_g: zarr.Group, key: str, *, verify: bool = True) -> None:
    dst_arr = dst_g.create_array(
        key,
        shape=src.shape,
        chunks=src.chunks,
        shards=src.shards,
        dtype=src.dtype,
    )
    dst_arr.attrs.update(dict(src.attrs))
    max_elems = max(1, _MAX_ND_COPY_BYTES // max(1, src.dtype.itemsize))
    tile = [min(c, s) for c, s in zip(src.chunks, src.shape, strict=True)]
    prod = math.prod(tile)
    if prod > max_elems:
        for i in range(src.ndim):
            if prod <= max_elems:
                break
            other = prod // tile[i]
            tile[i] = max(1, max_elems // other)
            prod = other * tile[i]
    else:
        for i in range(src.ndim - 1, -1 if src.ndim == 1 else 0, -1):
            mult = max_elems // prod
            if mult > 1 and tile[i] < src.shape[i]:
                other = prod // tile[i]
                tile[i] = min(src.shape[i], tile[i] * mult)
                prod = other * tile[i]
    equal_nan = src.dtype.kind == "f"
    grid = tuple((s + t - 1) // t for s, t in zip(src.shape, tile, strict=True))
    for idx in np.ndindex(*grid):
        slc = tuple(slice(i * t, min((i + 1) * t, s)) for i, t, s in zip(idx, tile, src.shape, strict=True))
        buf = np.asarray(src[slc])
        dst_arr[slc] = buf
        if verify:
            actual = np.asarray(dst_arr[slc])
            if src.dtype.kind == "c":
                ok = np.array_equal(buf.real, actual.real, equal_nan=True) and np.array_equal(
                    buf.imag, actual.imag, equal_nan=True
                )
            else:
                ok = np.array_equal(buf, actual, equal_nan=equal_nan)
            if not ok:
                msg = f"Verification failed for `{key}` at slice {slc}"
                raise ValueError(msg)


def _convert_sparse(zk: Any, sx: zarr.Group, dx: zarr.Group, opts: dict[str, Any]) -> None:
    """Stream a sparse matrix into `dx`, shard by shard, in the layout for GPU reads."""
    fmt = sx.attrs["encoding-type"]
    shape = tuple(cast("list[int]", sx.attrs["shape"]))
    n_minor = shape[1] if fmt == "csr_matrix" else shape[0]
    s_data, s_idx = sx["data"], sx["indices"]
    assert isinstance(s_data, zarr.Array) and isinstance(s_idx, zarr.Array)
    dx.attrs.update({"encoding-type": fmt, "encoding-version": "0.1.0", "shape": list(shape)})

    def in_range(block: np.ndarray, start: int, stop: int) -> None:
        if block.size and (block.min() < 0 or block.max() >= n_minor):
            msg = f"`{s_idx.path}` out of range in [{start}, {stop})"
            raise ValueError(msg)

    index_dtype = np.int32 if max(*shape, s_data.size) <= np.iinfo(np.int32).max else np.int64
    zk.convert_array(sx["indptr"], dx, "indptr", dtype=index_dtype, **opts)
    zk.convert_array(s_data, dx, "data", **opts)
    zk.convert_array(s_idx, dx, "indices", dtype=index_dtype, validate=in_range, **opts)

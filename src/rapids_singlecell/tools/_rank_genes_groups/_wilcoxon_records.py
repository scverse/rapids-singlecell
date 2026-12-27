"""Lossless (expression, group) records for a feature-major Wilcoxon panel."""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import copy
from functools import lru_cache, partial
from typing import Any

import cupy as cp
import cupyx.scipy.sparse as cpsp
import numpy as np
from cupyx.scipy.sparse import csc_matrix

from rapids_singlecell._cuda import _wilcoxon_cuda as _wc

from ._utils import _data_device
from ._wilcoxon import _log1p_scale, _logfoldchanges_from_means, _wilcoxon_z_p
from ._wilcoxon_host import _kernel_dtype

# Bound pinned staging to two double-buffered copies per worker process.
_STAGE_BYTES = 32 << 20
_STAGE_SLOTS = threading.BoundedSemaphore(2)
_COPY_WORKERS = min(8, os.cpu_count() or 1)


@contextmanager
def _translate_oom():
    """Make CUDA allocation failures eligible for the same retries as MemoryError."""
    try:
        yield
    except RuntimeError as err:
        if isinstance(
            err, (cp.cuda.runtime.CUDARuntimeError, cp.cuda.driver.CUDADriverError, cp.cuda.cusparse.CuSparseError)
        ):
            if err.status != 2:  # cudaErrorMemoryAllocation or CUSPARSE_STATUS_ALLOC_FAILED
                raise
        elif not str(err).startswith("std::bad_alloc") and not str(err).endswith(
            ("CUDA_ERROR_OUT_OF_MEMORY(out of memory)", "cudaErrorMemoryAllocation: out of memory")
        ):
            # The C++ CUDA checks append cudaGetErrorString to the operation name.
            op, _, reason = str(err).rpartition(": ")
            if reason != "out of memory" or not (
                op.endswith(" failed") or op.startswith(("CUDA error in ", "cudaHostRegister failed ("))
            ):
                raise
        raise MemoryError(str(err)) from err


@lru_cache(maxsize=1)
def _copy_pool():
    return ThreadPoolExecutor(max_workers=_COPY_WORKERS)


def _blocks_device(bs):
    return next((cp.cuda.Device(a.device.id) for b in bs for a in b[1:3] if isinstance(a, cp.ndarray)), nullcontext())


def range_base(data, bits):
    if data.dtype != cp.float32 or not data.size or not 1 <= bits <= 6:
        return None
    v = data.view(cp.uint32)
    ext = cp.stack((v.min(), v.max()))
    lo, hi = map(int, ext.get())
    return ext[:1] if hi - lo < 1 << (32 - bits) else None


def _canonical_chunk(x):
    if cpsp.issparse(x) and x.format in ("csr", "csc") and not x.has_sorted_indices:
        # Sorting compressed indices avoids CuPy's full COO workspace. A fresh
        # wrapper rechecks uniqueness instead of reusing the cached False flag.
        ordered = type(x)(x.sorted_indices())
        if ordered.has_canonical_format:
            return ordered
        # cuSPARSE may reorder equal indices. Give sum_duplicates the original input.
        del ordered
    result = x.copy()
    result.sum_duplicates()
    return result


def csc_records(chunk, labels, dtype=np.float32):
    if not chunk.shape[0] or not chunk.shape[1]:
        return np.zeros(chunk.shape[1] + 1, np.int32), cp.empty(0, cp.uint32), cp.empty(0, cp.uint16), 0
    if not getattr(chunk, "has_canonical_format", True):
        chunk = _canonical_chunk(chunk)
    arr = chunk if chunk.dtype == dtype else chunk.astype(dtype)
    p = csc_matrix(cp.asarray(arr) if isinstance(arr, np.ndarray) else arr)
    w, groups = p.data.astype(cp.float32, copy=False).view(cp.uint32), labels[p.indices]
    return p.indptr.get().astype(np.int32, copy=False), w, groups, 0


def pack_records(x, labels, bounds):
    rows, cols = x.shape
    if _wc is None or x.dtype != cp.float32 or labels.dtype != np.uint16 or len(labels) != rows or rows >= 2**31:
        return None
    with _data_device(x):
        fmt = getattr(x, "format", None)
        if not isinstance(x, cp.ndarray):
            if (
                not (cpsp.issparse(x) and fmt in ("csr", "csc"))
                or x.nnz >= 2**31
                or (fmt == "csr" and cols > 128 * 65535)
            ):
                return None
            if not x.has_canonical_format:
                # Limit sorting and duplicate reduction to the requested genes.
                if bounds[0] or bounds[-1] < cols:
                    x = x[:, bounds[0] : bounds[-1]]
                    cols, bounds = x.shape[1], np.asarray(bounds) - bounds[0]
                x = _canonical_chunk(x)
        shards, b0, b1 = list(zip(bounds[:-1], bounds[1:], strict=True)), int(bounds[0]), int(bounds[-1])
        if isinstance(x, cp.ndarray):
            if any(rows * int(hi - lo) >= 2**31 for lo, hi in shards):
                return None
            ldev = cp.asarray(labels)
            return [csc_records(x[:, lo:hi], ldev) for lo, hi in shards]
        if not x.nnz or b0 >= b1:
            empty = cp.empty(0, cp.uint32)
            return [(np.zeros(hi - lo + 1, np.int32), empty, empty.view(cp.uint16), 0) for lo, hi in shards]
        bits, vals = max(1, int(labels.max(initial=0)).bit_length()), cp.ascontiguousarray(x.data)
        ldev, st = cp.asarray(labels, order="C"), cp.cuda.get_current_stream()
        if fmt == "csc":
            off, idx = x.indptr[b0 : b1 + 1].get().astype(np.int32, copy=False), cp.ascontiguousarray(x.indices)
            tbl, pieces = range_base(vals, bits), []
            mode = bits if tbl is not None else 0
            for lo, hi in shards:
                sl = slice(int(off[lo - b0]), int(off[hi - b0]))
                raw, g = vals[sl].view(cp.uint32), ldev[idx[sl]]
                pk = ((raw - tbl[0]) << np.uint32(mode)) | g.astype(cp.uint32) if mode else raw.copy()
                pieces.append((off[lo - b0 : hi - b0 + 1] - off[lo - b0], pk, tbl if mode else g, mode))
            st.synchronize()
            return pieces
        tiles = (rows + 31) // 32
        t_per = (tiles + (bud := max(1, min(2**25, x.nnz) // cols)) - 1) // bud
        prefix = cp.empty((b1 - b0, (tiles + t_per - 1) // t_per), cp.int32)
        failed = cp.zeros(1, cp.int32)
        # Standalone zero-length allocations report CUDA even under RMM managed
        # memory. Views keep all nanobind arguments on the same DLPack device type.
        empty, no_c = failed[:0].view(cp.uint32), failed[:0].view(cp.uint16)
        ip, ix = cp.ascontiguousarray(x.indptr, cp.int32), cp.ascontiguousarray(x.indices, cp.int32)
        tx = partial(_wc.transpose_csr, ip, ix, vals, ldev, t_per)
        tx(prefix, failed, b0, b1, 0, empty, no_c, empty, -1, st.ptr)
        cp.cumsum(prefix.ravel(), dtype=cp.int32, out=prefix.ravel())
        off, tbl = np.r_[np.int32(0), prefix[:, -1].get()], range_base(vals, bits)
        if tbl is None:
            slots = 1 << min(32 - bits, 22, max(1, (int(off[-1]) // 64).bit_length()))
            tbl = cp.zeros(slots, cp.uint32) if (np.diff(off[np.asarray(bounds) - b0]) >= 2 * slots).all() else empty
        while True:
            mode, pieces = (bits if tbl.size else 0), []
            for lo, hi in shards:
                ptr = off[lo - b0 : hi - b0 + 1] - off[lo - b0]
                w, c = cp.empty(int(ptr[-1]), cp.uint32), no_c if mode else cp.empty(int(ptr[-1]), cp.uint16)
                if w.size:
                    tx(prefix[lo - b0 : hi - b0], failed, lo, hi, off[lo - b0], w, c, tbl, mode, st.ptr)
                pieces.append((ptr, w, tbl if mode else c, mode))
                if tbl.size > 1 and failed.item():
                    del pieces, w, c
                    tbl = empty
                    break
            else:
                if tbl.size <= 1:
                    st.synchronize()
                return pieces


def _copy_to_host(a: cp.ndarray) -> np.ndarray:
    if a.nbytes <= 256 << 10 or not _STAGE_SLOTS.acquire(blocking=False):
        return a.get()
    try:
        # Only the two scratch buffers are pinned. The retained records can
        # span many gigabytes and must stay in ordinary host memory.
        width = min(a.size, _STAGE_BYTES // a.dtype.itemsize)
        try:
            with _translate_oom():
                raw = cp.cuda.alloc_pinned_memory(2 * _STAGE_BYTES)  # type: ignore[attr-defined]
        except MemoryError:
            return a.get()
        buffers = np.frombuffer(raw, a.dtype, count=2 * width).reshape(2, width)
        out = np.empty(a.shape, a.dtype)
        pool = _copy_pool()
        pending: list[list[Any]] = [[], []]
        for i, start in enumerate(range(0, a.size, width)):
            # Finish CPU copies from this buffer before refilling it. The
            # other buffer drains while the GPU transfers this slice.
            slot = i % 2
            for job in pending[slot]:
                job.result()
            target = out[start : start + width]
            buf = buffers[slot, : target.size]
            a[start : start + width].get(out=buf)
            step = max(1 << 18, (target.size + _COPY_WORKERS - 1) // _COPY_WORKERS)
            pending[slot] = [
                pool.submit(np.copyto, target[j : j + step], buf[j : j + step]) for j in range(0, target.size, step)
            ]
        for jobs in pending:
            for job in jobs:
                job.result()
        return out
    finally:
        _STAGE_SLOTS.release()


def _host_part(part):
    if part is None:
        return None
    ptr, words, aux, bits = part
    with words.device:
        return ptr, _copy_to_host(words), _copy_to_host(aux), bits


def _gather_keys(blocks, lo, hi, group_count, failed=None):
    with _blocks_device(blocks):
        st, invalid = cp.cuda.get_current_stream(), cp.zeros(hi - lo + 1, cp.int32)
        no_t, no_c = invalid[:0].view(cp.uint32), invalid[:0].view(cp.uint16)
        src = np.stack([b[0][lo : hi + 1] for b in blocks])
        cnt = np.diff(src)
        cum = cnt.cumsum(axis=0, dtype=np.int64)
        ptr = np.r_[0, cum[-1].cumsum()]
        if (tot := int(ptr[-1])) > np.iinfo(np.int32).max:
            return None, None
        dest, off = cp.asarray(ptr[:-1] + cum - cnt, np.int32), cp.asarray(src - src[:, :1], np.int32)
        indptr = cp.asarray(ptr, np.int32)
        keys = cp.empty(tot, cp.uint64) if tot else no_t.view(cp.uint64)
        for i, (_, data, aux, bits) in enumerate(blocks):
            if src[i, 0] == src[i, -1]:
                continue
            rows = slice(src[i, 0], src[i, -1])
            words = cp.asarray(data[rows])
            labels = no_c if bits else cp.asarray(aux[rows])
            tbl = cp.asarray(aux) if bits else no_t
            _wc.gather_rank_keys(words, tbl, labels, bits, off[i], dest[i], keys, invalid, group_count, st.ptr)
            # All work is on this stream. Release temporary dictionary uploads
            # between blocks so cache eviction also reduces peak memory.
            del words, labels, tbl
        bad = invalid.get(stream=st)
        if bad[0] or (failed is None and bad[1:].any()):
            return None, None
        if failed is not None:
            failed[:] = bad[1:]
            if failed.all():
                return None, None
        return indptr, keys


def rank_records(blocks, lo, hi, rg, options, *, failed=None):
    sizes = np.asarray(rg.group_sizes)
    out = rg.n_obs - int(sizes.sum(dtype=np.int64))
    all_s, sh = (np.append(sizes, out) if out else sizes), (hi - lo, len(sizes) + bool(out))
    kb = (sh[0] - 1).bit_length() + max(1, (sh[1] - 1).bit_length())
    if _wc is None or out < 0 or not 1 <= sh[0] <= 65535 or kb > 32:
        return None
    with _blocks_device(blocks):
        indptr, keys = _gather_keys(blocks, lo, hi, sh[1], failed)
        if keys is None:
            return None
        ref, corr = rg.ireference, options["tie_correct"]
        sums, u2_raw = cp.zeros(sh, cp.float64), cp.zeros(sh, cp.uint64)
        ties = cp.zeros(sh[0] if ref is None else sh, cp.float64)
        nz = cp.zeros(sh, cp.int32) if rg.comp_pts or (ref is not None and corr) else indptr[:0]
        scale, pop = (0.0 if rg.mean_in_log_space else _log1p_scale(rg)), (rg.n_obs if ref is None else int(sizes[ref]))
        ref_i, st = (-1 if ref is None else int(ref)), cp.cuda.get_current_stream().ptr
        _wc.rank_panel(keys, indptr, cp.asarray(all_s, cp.int32), sums, u2_raw, ties, nz, pop, ref_i, corr, scale, st)
        t = slice(len(sizes)) if ref is None else np.delete(np.arange(len(sizes)), ref)
        n, sel = cp.asarray(sizes[t], cp.int64)[:, None], sums[:, t].T
        other = pop - n if ref is None else pop
        ref_m = (sums.sum(axis=1) - sel) / other if ref is None else sums[:, ref] / other
        var = (ties if ref is None else ties[:, t].T) * n * other * ((n + other + 1) / 12)
        u2 = u2_raw.view(cp.int64)[:, t].T
        z, p = _wilcoxon_z_p((u2 - n * other) * 0.5, var, use_continuity=options["use_continuity"])
        lfc = _logfoldchanges_from_means(rg, sel / n, ref_m).astype(cp.float32)
        sc = u2 * 0.5 if options["return_u_values"] else z
        return (sc, p, lfc, nz.T) if rg.comp_pts else (sc, p, lfc)


def _rank_columns(blocks, context, options, budget, *, recover_oom: bool = True):
    n_cols, start = len(blocks[0][0]) - 1, 0
    results: list[Any] = []
    pending: list[int] = []
    failed, rec = np.zeros(n_cols, bool), ((MemoryError,) if recover_oom else ())
    max_e, max_c = max(1, min(2**28, budget // 16)), max(1, min(4096, budget // (128 * len(context.group_sizes))))
    with _blocks_device(blocks):
        try:
            ptr = np.zeros(n_cols + 1, dtype=np.int64)
            for block in blocks:
                ptr += block[0]
            # Upload shared dictionaries once across panels, keeping the host
            # copy available for a lower-memory retry.
            cached = None
            if isinstance(blocks[0][1], np.ndarray) and (ptr[-1] > max_e or n_cols > max_c):
                cached = list(blocks)
                remaining = budget
                for i, (off, words, aux, bits) in enumerate(blocks):
                    if bits and aux.nbytes <= remaining:
                        try:
                            with _translate_oom():
                                cached[i] = off, words, cp.asarray(aux), bits
                        except MemoryError:
                            break
                        remaining -= aux.nbytes
                if remaining == budget:
                    cached = None

            while start < n_cols:
                if not pending:
                    stop = int(np.searchsorted(ptr, ptr[start] + max_e, side="right") - 1)
                    pending.append(min(start + max_c, max(start + 1, stop)))
                end = pending[-1]
                try:
                    with _translate_oom():
                        ranked = rank_records(cached or blocks, start, end, context, options, failed=failed[start:end])
                except MemoryError:
                    if cached is not None:
                        cached = None
                        continue
                    if not recover_oom and end == start + 1:
                        raise
                    ranked = None
                if ranked is None:
                    if end - start > 1 and not failed[start:end].all():
                        pending.append((start + end) // 2)
                    else:
                        failed[start:end], start = True, pending.pop()
                    continue
                if not results:
                    results = [np.zeros((a.shape[0], n_cols), dtype=a.dtype, order="F") for a in ranked]
                with _translate_oom():
                    for out, vals in zip(results, ranked, strict=True):
                        out[:, start:end] = vals.get()
                del ranked, vals
                start = pending.pop()
        except rec:
            failed[start:] = True
    return results, failed


def _record_stats(arrays, rg):
    stats = dict(zip(("scores", "pvals", "logfoldchanges"), arrays[:3], strict=True))
    if rg.comp_pts:
        grp, sizes = arrays[3][: len(rg.group_sizes)], rg.group_sizes[:, None]
        stats["pts"] = grp / sizes
        if rg.ireference is None:
            with np.errstate(invalid="ignore"):
                stats["pts_rest"] = (arrays[3].sum(axis=0) - grp) / (rg.n_obs - sizes)
    return stats


def rank_large_groups(rows, rg, options, *, target=None):
    width, blocks, start, n_obs = rows[0].shape[1], [], 0, 0
    step, dtype = max(1, 2**26 // width), _kernel_dtype(rows[0].dtype, exact=not rg.mean_in_log_space)
    for row in rows:
        for i in range(0, row.shape[0], step):
            chunk, labels = row[i : i + step], rg.group_codes[start : start + min(step, row.shape[0] - i)]
            start += chunk.shape[0]
            if target is not None:
                if rg.ireference is not None and not (keep := (labels == target) | (labels == rg.ireference)).all():
                    chunk, labels = chunk[keep], labels[keep]
                labels = labels != target
            if labels.size:
                blocks.append(csc_records(chunk, cp.asarray(labels, cp.uint16), dtype))
                n_obs += labels.size
    rg = copy(rg)
    if target is not None:
        rg.group_sizes, rg.ireference, rg.comp_pts = rg.group_sizes[[target]], None, False
    rg.n_obs = n_obs
    bud = min(n_obs * width * 4, max(1, cp.cuda.runtime.memGetInfo()[1] // 2))
    arrays, failed = _rank_columns(blocks, rg, options, bud, recover_oom=False)
    return _record_stats(arrays, rg) if arrays else None, failed

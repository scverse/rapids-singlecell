"""Lossless (expression, group) records for a feature-major Wilcoxon panel."""

from __future__ import annotations

import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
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

_STAGE_BYTES, _COPY_MIN, _HOST_STAGE_MIN_BYTES = 32 << 20, 1 << 18, 256 << 10
_COPY_WORKERS, _HOST_STAGE_LOCK = min(8, os.cpu_count() or 1), threading.Lock()
_HOST_STAGE_POOLS: dict[int, queue.SimpleQueue[Any]] = {}
_copy_pool = lru_cache(maxsize=1)(lambda: ThreadPoolExecutor(max_workers=_COPY_WORKERS))


def _blocks_device(bs):
    return next((cp.cuda.Device(a.device.id) for b in bs for a in b[1:3] if isinstance(a, cp.ndarray)), nullcontext())


def _copy_parallel(tasks) -> None:
    if (tot := sum(s.size for s, _ in tasks)) <= _COPY_MIN or _COPY_WORKERS <= 1:
        for s, d in tasks:
            np.copyto(d, s)
        return
    st, pl = max(_COPY_MIN, (tot + _COPY_WORKERS - 1) // _COPY_WORKERS), _copy_pool()
    for f in [pl.submit(np.copyto, d[k : k + st], s[k : k + st]) for s, d in tasks for k in range(0, s.size, st)]:
        f.result()


def _acquire_stage(dev: int):
    with _HOST_STAGE_LOCK:
        if (q := _HOST_STAGE_POOLS.get(dev)) is None:
            q = _HOST_STAGE_POOLS[dev] = queue.SimpleQueue()
            q.put(None)
            q.put(None)
        # A concurrent cleanup can retire this queue. When both slots are
        # busy, use a regular copy instead of blocking another ranking task.
        try:
            slot = q.get_nowait()
        except queue.Empty:
            return None, None
    try:
        if slot is None or slot[3] < _STAGE_BYTES:
            if slot is not None:
                slot[0].synchronize()
                slot = None
            with suppress(cp.cuda.runtime.CUDARuntimeError):  # type: ignore[attr-defined]
                raw = [cp.cuda.alloc_pinned_memory(_STAGE_BYTES) for _ in range(2)]  # type: ignore[attr-defined]
                slot = (
                    cp.cuda.Stream(non_blocking=True),
                    [cp.cuda.Event(), cp.cuda.Event()],  # type: ignore[attr-defined]
                    raw,
                    _STAGE_BYTES,
                )
    except BaseException:
        q.put(None)
        raise
    if slot is None:
        q.put(None)
        return None, None
    return q, slot


def _clear_host_stage_pool() -> None:
    with _HOST_STAGE_LOCK:
        pools = list(_HOST_STAGE_POOLS.items())
        _HOST_STAGE_POOLS.clear()
    for dev, q in pools:
        with cp.cuda.Device(dev), suppress(queue.Empty):  # type: ignore[attr-defined]
            while True:
                if (slot := q.get_nowait()) is not None:
                    slot[0].synchronize()


def range_base(data, bits):
    if data.dtype != cp.float32 or not data.size or not 1 <= bits <= 6:
        return None
    v = data.view(cp.uint32)
    ext = cp.stack((v.min(), v.max()))
    lo, hi = map(int, ext.get())
    return ext[:1] if hi - lo < 1 << (32 - bits) else None


def csc_records(chunk, labels, dtype=np.float32):
    if not chunk.shape[0] or not chunk.shape[1]:
        return np.zeros(chunk.shape[1] + 1, np.int32), cp.empty(0, cp.uint32), cp.empty(0, cp.uint16), 0
    if not getattr(chunk, "has_canonical_format", True):
        chunk = chunk.copy()
        chunk.sum_duplicates()
    arr = chunk.astype(dtype, copy=False)
    p = csc_matrix(cp.asarray(arr) if isinstance(arr, np.ndarray) else arr)
    w, groups = p.data.astype(cp.float32, copy=False).view(cp.uint32), labels[p.indices]
    return p.indptr.get().astype(np.int32, copy=False), w, groups, 0


def pack_records(x, labels, bounds):
    rows, cols = x.shape
    if _wc is None or x.dtype != cp.float32 or labels.dtype != np.uint16 or len(labels) != rows or rows >= 2**31:
        return None
    shards, b0, b1 = list(zip(bounds[:-1], bounds[1:], strict=True)), int(bounds[0]), int(bounds[-1])
    with _data_device(x):
        empty, no_c = cp.empty(0, cp.uint32), cp.empty(0, cp.uint16)
        zeros = lambda: [(np.zeros(hi - lo + 1, np.int32), empty, no_c, 0) for lo, hi in shards]
        if isinstance(x, cp.ndarray):
            if any(rows * int(hi - lo) >= 2**31 for lo, hi in shards):
                return None
            return zeros() if not rows else [csc_records(x[:, lo:hi], cp.asarray(labels)) for lo, hi in shards]
        fmt = getattr(x, "format", None)
        if not (cpsp.issparse(x) and fmt in ("csr", "csc")) or x.nnz >= 2**31 or (fmt == "csr" and cols > 128 * 65535):
            return None
        if not x.has_canonical_format:
            x = x.copy()
            x.sum_duplicates()
        if not x.nnz or b0 >= b1:
            return zeros()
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
        prefix, failed = cp.empty((cols, (tiles + t_per - 1) // t_per), cp.int32), cp.zeros(1, cp.int32)
        ip, ix = cp.ascontiguousarray(x.indptr, cp.int32), cp.ascontiguousarray(x.indices, cp.int32)
        tx = partial(_wc.transpose_csr, ip, ix, vals, ldev, t_per, prefix, failed)
        if b0:
            prefix[b0 - 1, -1] = 0
        tx(b0, b1, 0, empty, no_c, empty, -1, st.ptr)
        cp.cumsum(prefix[b0:b1].ravel(), dtype=cp.int32, out=prefix[b0:b1].ravel())
        off, tbl = np.r_[np.int32(0), prefix[b0:b1, -1].get()], range_base(vals, bits)
        if tbl is None:
            slots = 1 << min(32 - bits, 22, max(1, (int(off[-1]) // 64).bit_length()))
            tbl = cp.zeros(slots, cp.uint32) if (np.diff(off[np.asarray(bounds) - b0]) >= 2 * slots).all() else empty
        while True:
            mode, pieces = (bits if tbl.size else 0), []
            for lo, hi in shards:
                ptr = off[lo - b0 : hi - b0 + 1] - off[lo - b0]
                w, c = cp.empty(int(ptr[-1]), cp.uint32), no_c if mode else cp.empty(int(ptr[-1]), cp.uint16)
                if lo < hi:
                    tx(lo, hi, off[lo - b0], w, c, tbl, mode, st.ptr)
                pieces.append((ptr, w, tbl if mode else c, mode))
                if tbl.size > 1 and failed.item():
                    del pieces, w, c
                    tbl = empty
                    break
            else:
                if tbl.size <= 1:
                    st.synchronize()
                return pieces


def _host_part(part):
    if part is None:
        return None
    res = [np.empty(a.shape, a.dtype) for a in part[1:3]]
    for a, out in zip(part[1:3], res, strict=True):
        with a.device:
            q, slot = _acquire_stage(a.device.id) if a.nbytes > _HOST_STAGE_MIN_BYTES else (None, None)
            if slot is None:
                if a.size:
                    a.get(out=out)
                continue
            st, ev, raw, _ = slot
            try:
                w, prev = min(a.size, _STAGE_BYTES // a.itemsize), None
                bufs = [np.frombuffer(raw[i], a.dtype, w) for i in range(2)]
                st.wait_event(cp.cuda.get_current_stream().record())
                for i, s in enumerate(range(0, a.size + w, w)):
                    if s < a.size:
                        b, e = i & 1, min(a.size, s + w)
                        a[s:e].get(stream=st, out=bufs[b][: e - s], blocking=False)
                        ev[b].record(st)
                    if prev is not None:
                        ev[prev[0]].synchronize()
                        _copy_parallel([(bufs[prev[0]][: prev[2] - prev[1]], out[prev[1] : prev[2]])])
                    prev = (b, s, e) if s < a.size else None
            except BaseException:
                st.synchronize()
                raise
            finally:
                q.put(slot)
    return part[0], res[0], res[1], part[3]


def _stage_host_panel(blocks, lo: int, hi: int, *, staging, w_buf, l_buf, dev_id: int | None = None):
    spans, ws, ls, wo, lo_ = [], [], [], 0, 0
    for i, (ptr, w, aux, bits) in enumerate(blocks):
        if (c := int(ptr[hi]) - (s := int(ptr[lo]))) > 0:
            spans.append((i, wo, -1 if bits else lo_, c))
            ws.append(w[s : s + c])
            wo += c
            if not bits:
                ls.append(aux[s : s + c])
                lo_ += c
    if wo > min(np.iinfo(np.int32).max, w_buf.size) or lo_ > (0 if l_buf is None else l_buf.size):
        return None
    h2d, ev, raw, _ = staging
    with nullcontext() if dev_id is None else cp.cuda.Device(dev_id), h2d:  # type: ignore[union-attr]
        b = 0
        for dst, srcs in ((w_buf, ws), *([(l_buf, ls)] if ls else [])):
            cap, out, pos = max(1, _STAGE_BYTES // dst.itemsize), 0, 0
            cps: list[Any] = []
            bufs = [np.frombuffer(raw[i], dst.dtype, cap) for i in range(2)]
            chunks = [(a[k : k + cap], min(cap, a.size - k)) for a in srcs for k in range(0, a.size, cap)]
            for sl, n in (*chunks, (None, cap + 1)):
                if cps and pos + n > cap:
                    ev[b].synchronize()
                    _copy_parallel(cps)
                    dst[out : out + pos].set(bufs[b][:pos], stream=h2d)
                    ev[b].record(h2d)
                    out, pos, b, cps = out + pos, 0, b ^ 1, []
                if sl is not None:
                    cps.append((sl, bufs[b][pos : pos + n]))
                    pos += n
        return spans, h2d.record()


def _gather_keys(blocks, lo, hi, group_count, *, prefetched=None, w_buf=None, l_buf=None):
    with _blocks_device(blocks):
        st, invalid, no_t = cp.cuda.get_current_stream(), cp.zeros(1, cp.int32), cp.empty(0, cp.uint32)
        src = np.stack([b[0][lo : hi + 1] for b in blocks])
        cnt = np.diff(src)
        cum = cnt.cumsum(axis=0, dtype=np.int64)
        ptr = np.r_[0, cum[-1].cumsum()]
        if (tot := int(ptr[-1])) > np.iinfo(np.int32).max:
            return None, None
        dest, off = cp.asarray(ptr[:-1] + cum - cnt, np.int32), cp.asarray(src - src[:, :1], np.int32)
        indptr, no_c, keep, keys = cp.asarray(ptr, np.int32), no_t.view(cp.uint16), [], cp.empty(tot, cp.uint64)
        if prefetched is not None:
            st.wait_event(prefetched[1])
            items = ((i, w_buf[w : w + c], no_c if blocks[i][3] else l_buf[l : l + c]) for i, w, l, c in prefetched[0])
        else:
            sl = lambda a, i: cp.asarray(a[src[i, 0] : src[i, -1]])
            items = ((i, sl(b[1], i), no_c if b[3] else sl(b[2], i)) for i, b in enumerate(blocks))
        for i, words, labels in items:
            _, _, aux, bits = blocks[i]
            tbl = cp.asarray(aux) if bits else no_t
            if bits and isinstance(aux, np.ndarray):
                keep.append(tbl)
            _wc.gather_rank_keys(words, tbl, labels, bits, off[i], dest[i], keys, invalid, group_count, st.ptr)
            words = labels = None
        bad = bool(invalid.get(stream=st).item())
        del keep
        return (None, None) if bad else (indptr, keys)


def rank_records(blocks, lo, hi, rg, options, *, prefetched=None, w_buf=None, l_buf=None, on_gathered=None):
    sizes = np.asarray(rg.group_sizes)
    out = rg.n_obs - int(sizes.sum(dtype=np.int64))
    all_s, sh = (np.append(sizes, out) if out else sizes), (hi - lo, len(sizes) + bool(out))
    kb = (sh[0] - 1).bit_length() + max(1, (sh[1] - 1).bit_length())
    if _wc is None or out < 0 or not 1 <= sh[0] <= 65535 or kb > 32:
        return None
    with _blocks_device(blocks):
        indptr, keys = _gather_keys(blocks, lo, hi, sh[1], prefetched=prefetched, w_buf=w_buf, l_buf=l_buf)
        if keys is None:
            return None
        if on_gathered is not None:
            on_gathered()
        ref, corr = rg.ireference, options["tie_correct"]
        sums, u2_raw = cp.zeros(sh, cp.float64), cp.zeros(sh, cp.uint64)
        ties = cp.zeros(sh[0] if ref is None else sh, cp.float64)
        nz = cp.zeros(sh if rg.comp_pts or (ref is not None and corr) else 0, cp.int32)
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
    p_max, host_blocks = max(1, min(max_e, budget // 20)), None
    pipe = fut = wb = lb = pkw = sf = go = kick = kw = pref = ex = None

    def close():
        nonlocal pipe, fut, wb, lb, pkw, sf, go, kick, kw, pref, ex
        if pipe is not None:
            q, stg, cs, pool, _ = pipe
            with suppress(Exception):
                if fut is not None:
                    fut.result()
            stg[0].synchronize()
            cs.synchronize()
            pool.shutdown(wait=True)
            q.put(stg)
        pipe = fut = wb = lb = pkw = sf = go = kick = kw = pref = ex = None

    with _blocks_device(blocks):
        try:
            ptr = sum(b[0].astype(np.int64) for b in blocks)
            end_of = lambda s, m: min(s + max_c, max(s + 1, int(np.searchsorted(ptr, ptr[s] + m, side="right") - 1)))
            is_host, multi = isinstance(blocks[0][1], np.ndarray), ptr[-1] > max_e or n_cols > max_c
            if is_host and multi:
                pinned, rem = list(blocks), budget
                for i, (off, w, aux, bits) in enumerate(pinned):
                    if bits and aux.nbytes <= rem:
                        try:
                            pinned[i], rem = (off, w, cp.asarray(aux), bits), rem - aux.nbytes
                        except rec:
                            break
                if rem < budget:
                    blocks, host_blocks = pinned, blocks
                del pinned
            if is_host and len(blocks) >= 2 and max_e >= 4096 and multi:
                with suppress(cp.cuda.runtime.CUDARuntimeError, *rec):  # type: ignore[attr-defined]
                    dev_id = cp.cuda.runtime.getDevice()  # type: ignore[attr-defined]
                    wb = cp.empty(p_max, cp.uint32)
                    lb = cp.empty(p_max, cp.uint16) if any(b[3] == 0 for b in blocks) else None
                    pkw = {"w_buf": wb, "l_buf": lb}
                    cs = cp.cuda.Stream(non_blocking=True)
                    q, stg = _acquire_stage(dev_id)
                    if stg is not None:
                        try:
                            # Wait for dictionary uploads and stream-ordered buffer
                            # allocations before either nonblocking stream uses them.
                            ready = cp.cuda.get_current_stream().record()  # type: ignore[attr-defined]
                            cs.wait_event(ready)  # type: ignore[attr-defined]
                            stg[0].wait_event(ready)
                            ex = ThreadPoolExecutor(max_workers=1)
                            sf = partial(_stage_host_panel, blocks, staging=stg, w_buf=wb, l_buf=lb, dev_id=dev_id)
                            go = lambda s: (e := end_of(s, p_max), sf(s, e))
                            fut = ex.submit(go, 0)
                            pipe = (q, stg, cs, ex, pkw)
                        except BaseException:
                            if ex is not None:
                                ex.shutdown(wait=True)
                            q.put(stg)
                            raise

                        def kick():
                            nonlocal fut
                            fut = ex.submit(go, end) if end < n_cols else None

                if pipe is None:
                    close()

            while start < n_cols:
                pref = ranked = kw = None
                if pipe is not None:
                    if fut is not None:
                        with suppress(*rec):
                            end, pref = fut.result()
                    fut = None
                else:
                    if not pending:
                        pending.append(end_of(start, max_e))
                    end = pending[-1]
                st = pipe[2] if pipe is not None and pref is not None else None
                try:
                    if pref is not None or pipe is None:
                        kw = (
                            {"prefetched": pref, "on_gathered": kick, **pipe[4]}
                            if pipe is not None and st is not None
                            else {}
                        )
                        with nullcontext() if st is None else st:
                            ranked = rank_records(blocks, start, end, context, options, **kw)
                        if ranked is not None and st is not None:
                            st.synchronize()
                except rec:
                    if host_blocks is not None:
                        blocks, host_blocks = host_blocks, None
                        if pipe is None:
                            continue
                if ranked is None:
                    if pipe is not None:
                        close()
                    elif end - start > 1:
                        pending.append((start + end) // 2)
                    else:
                        failed[start], start = True, pending.pop()
                    continue
                results = results or [np.zeros((a.shape[0], n_cols), dtype=a.dtype, order="F") for a in ranked]
                for out, vals in zip(results, ranked, strict=True):
                    out[:, start:end] = vals.get(stream=st)
                if pipe is None:
                    pending.pop()
                ranked = pref = kw = None
                start = end
        except rec:
            failed[start:] = True
        finally:
            close()
    return results, failed


def _record_stats(arrays, rg):
    stats = dict(zip(("scores", "pvals", "logfoldchanges"), arrays[:3], strict=True))
    if rg.comp_pts:
        grp, sizes = arrays[3][: len(rg.group_sizes)], rg.group_sizes[:, None]
        stats["pts"] = grp / sizes
        if rg.ireference is None:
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

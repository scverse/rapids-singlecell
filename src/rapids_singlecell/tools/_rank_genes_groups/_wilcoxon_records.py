"""Lossless (expression, group) records for a feature-major Wilcoxon panel."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache, partial

import cupy as cp
import cupyx.scipy.sparse as cpsp
import numpy as np
from cupyx.scipy.sparse import csc_matrix

from rapids_singlecell._cuda import _wilcoxon_cuda as _wc

from ._utils import _data_device
from ._wilcoxon import _log1p_scale, _logfoldchanges_from_means, _wilcoxon_z_p

_H2D_STAGE_BYTES = 32 << 20
_H2D_COPY_WORKERS = min(4, os.cpu_count() or 1)
_H2D_MIN_PARALLEL = 1 << 18


@lru_cache(maxsize=1)
def _h2d_copy_pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=_H2D_COPY_WORKERS)


def _make_h2d_staging(*, need_labels, device_staging=True):
    """Allocate small double-buffered pinned host (+ optional device) staging for streaming host blocks."""
    cap = _H2D_STAGE_BYTES // np.dtype(np.uint32).itemsize
    try:
        words_host = [np.frombuffer(cp.cuda.alloc_pinned_memory(cap * 4), np.uint32, cap) for _ in range(2)]
        labels_host = (
            [np.frombuffer(cp.cuda.alloc_pinned_memory(cap * 2), np.uint16, cap) for _ in range(2)]
            if need_labels
            else None
        )
    except cp.cuda.runtime.CUDARuntimeError:
        return None
    words_dev = [cp.empty(cap, cp.uint32) for _ in range(2)] if device_staging else None
    labels_dev = [cp.empty(cap, cp.uint16) for _ in range(2)] if (device_staging and need_labels) else None
    return (
        cap,
        words_host,
        labels_host,
        words_dev,
        labels_dev,
        cp.cuda.Stream(non_blocking=True),
        [cp.cuda.Event() for _ in range(2)],
        [cp.cuda.Event() for _ in range(2)],
    )


def _blocks_device(blocks):
    for block in blocks:
        for arr in block[1:3]:
            if isinstance(arr, cp.ndarray):
                return cp.cuda.Device(arr.device.id)
    return nullcontext()


def range_base(data, bits):
    """Return the base when the value bits and a group code fit losslessly in one word."""
    if data.dtype != cp.float32 or not data.size or not 1 <= bits <= 6:
        return None
    values = data.view(cp.uint32)
    extrema = cp.stack((values.min(), values.max()))
    low, high = map(int, extrema.get())
    return extrema[:1] if high - low < 1 << (32 - bits) else None


def csc_records(chunk, labels, dtype=np.float32):
    """Gather raw float32 words and row group codes in column order."""
    if not chunk.shape[0] or not chunk.shape[1]:
        empty = cp.empty(0, cp.uint32)
        return np.zeros(chunk.shape[1] + 1, np.int32), empty, empty.view(cp.uint16), 0
    if not getattr(chunk, "has_canonical_format", True):
        chunk = chunk.copy()
        chunk.sum_duplicates()
    chunk = chunk.astype(dtype, copy=False)
    part = csc_matrix(cp.asarray(chunk) if isinstance(chunk, np.ndarray) else chunk)
    words = part.data.astype(cp.float32, copy=False).view(cp.uint32)
    groups = labels[part.indices]
    return part.indptr.get().astype(np.int32, copy=False), words, groups, 0


def pack_records(x, labels, bounds):
    """Pack a GPU row block into independent gene shards with bounded scratch."""
    rows, cols = x.shape
    if _wc is None or x.dtype != cp.float32 or labels.dtype != np.uint16 or len(labels) != rows or rows >= 2**31:
        return None
    shards = list(zip(bounds[:-1], bounds[1:], strict=True))
    with _data_device(x):
        empty = cp.empty(0, cp.uint32)
        no_codes = empty.view(cp.uint16)
        if isinstance(x, cp.ndarray):
            if any(rows * int(hi - lo) >= 2**31 for lo, hi in shards):
                return None
            if not rows:
                return [(np.zeros(hi - lo + 1, np.int32), empty, no_codes, 0) for lo, hi in shards]
            labels = cp.asarray(labels)
            return [csc_records(x[:, lo:hi], labels) for lo, hi in shards]
        if cpsp.issparse(x) and x.format == "csc":
            if x.nnz >= 2**31:
                return None
            if not x.has_canonical_format:
                x = x.copy()
                x.sum_duplicates()
            begin, end = int(bounds[0]), int(bounds[-1])
            if not x.nnz or begin >= end:
                return [(np.zeros(hi - lo + 1, np.int32), empty, no_codes, 0) for lo, hi in shards]
            bits = max(1, int(labels.max(initial=0)).bit_length())
            offsets = x.indptr[begin : end + 1].get().astype(np.int32, copy=False)
            values = cp.ascontiguousarray(x.data)
            indices = cp.ascontiguousarray(x.indices)
            labels = cp.asarray(labels, order="C")
            table = range_base(values, bits)
            mode = bits if table is not None else 0
            pieces = []
            for lo, hi in shards:
                p0, p1 = int(offsets[lo - begin]), int(offsets[hi - begin])
                ptr = offsets[lo - begin : hi - begin + 1] - offsets[lo - begin]
                raw_words = values[p0:p1].view(cp.uint32)
                groups = labels[indices[p0:p1]]
                if mode:
                    words = ((raw_words - table[0]) << np.uint32(mode)) | groups.astype(cp.uint32)
                    pieces.append((ptr, words, table, mode))
                else:
                    pieces.append((ptr, raw_words.copy(), groups, 0))
            cp.cuda.get_current_stream().synchronize()  # Dask can transfer these arrays on another stream.
            return pieces
        csr = x
        if not (cpsp.issparse(csr) and csr.format == "csr") or csr.nnz >= 2**31 or cols > 128 * 65535:
            return None
        if not csr.has_canonical_format:
            csr = csr.copy()
            csr.sum_duplicates()
        begin, end = (int(bounds[0]), int(bounds[-1]))
        if not csr.nnz or begin >= end:
            return [(np.zeros(hi - lo + 1, np.int32), empty, no_codes, 0) for lo, hi in shards]
        tiles = (rows + 31) // 32
        budget = max(1, min(2**25, csr.nnz) // cols)  # Cap the stripe prefix at 128 MiB.
        tiles_per = (tiles + budget - 1) // budget
        stripes = (tiles + tiles_per - 1) // tiles_per
        prefix = cp.empty((cols, stripes), cp.int32)
        bits = max(1, int(labels.max(initial=0)).bit_length())
        stream = cp.cuda.get_current_stream()
        failed = cp.zeros(1, cp.int32)
        indptr = cp.ascontiguousarray(csr.indptr, dtype=cp.int32)
        indices = cp.ascontiguousarray(csr.indices, dtype=cp.int32)
        values = cp.ascontiguousarray(csr.data)
        labels = cp.asarray(labels, order="C")
        transpose = partial(_wc.transpose_csr, indptr, indices, values, labels, tiles_per, prefix, failed)
        if begin:
            prefix[begin - 1, -1] = 0
        transpose(begin, end, 0, empty, no_codes, empty, -1, stream.ptr)
        active = prefix[begin:end]
        cp.cumsum(active.ravel(), dtype=cp.int32, out=active.ravel())
        offsets = np.r_[np.int32(0), active[:, -1].get()]
        table = range_base(values, bits)
        if table is None:
            slots = 1 << min(32 - bits, 22, max(1, (int(offsets[-1]) // 64).bit_length()))
            shard_entries = np.diff(offsets[np.asarray(bounds) - begin])
            table = cp.zeros(slots, cp.uint32) if (shard_entries >= 2 * slots).all() else empty
        while True:
            mode = bits if table.size else 0
            pieces = []
            overflow = False
            for lo, hi in shards:
                ptr = offsets[lo - begin : hi - begin + 1] - offsets[lo - begin]
                words = cp.empty(int(ptr[-1]), cp.uint32)
                codes = no_codes if mode else cp.empty(words.size, cp.uint16)
                if lo < hi:
                    transpose(lo, hi, offsets[lo - begin], words, codes, table, mode, stream.ptr)
                pieces.append((ptr, words, table if mode else codes, mode))
                if table.size > 1 and failed.item():
                    overflow = True
                    break
            if overflow:
                del pieces, words, codes  # Release the failed dictionary before allocating raw shards.
                table = empty
                continue
            if table.size <= 1:
                stream.synchronize()  # Dask can transfer these arrays on another stream.
            return pieces


def _on_device(a):
    if isinstance(a, np.ndarray):
        out = cp.empty(a.shape, a.dtype)
        out.set(a)
        return out
    return a


def _copy_batch_to_pinned(tasks, pool):
    total = sum(src.size for src, _ in tasks)
    if total <= _H2D_MIN_PARALLEL or _H2D_COPY_WORKERS <= 1:
        for src, dst in tasks:
            np.copyto(dst, src)
        return
    if len(tasks) < _H2D_COPY_WORKERS:
        chunk = max(_H2D_MIN_PARALLEL, (total + _H2D_COPY_WORKERS - 1) // _H2D_COPY_WORKERS)
        futs = [
            pool.submit(np.copyto, dst[k : k + chunk], src[k : k + chunk])
            for src, dst in tasks
            for k in range(0, src.size, chunk)
        ]
    else:
        futs = [pool.submit(np.copyto, dst, src) for src, dst in tasks]
    for fut in futs:
        fut.result()


def _gather_keys(blocks, lo, hi, group_count, *, staging=None):
    with _blocks_device(blocks):
        source = np.stack([b[0][lo : hi + 1] for b in blocks])
        counts = np.diff(source)
        cumulative = counts.cumsum(axis=0, dtype=np.int64)
        ptr = np.r_[0, cumulative[-1].cumsum()]
        if ptr[-1] > np.iinfo(np.int32).max:
            return None, None
        dest = cp.asarray(ptr[:-1] + cumulative - counts, dtype=cp.int32)
        offsets = cp.asarray(source - source[:, :1])
        keys = cp.empty(int(ptr[-1]), cp.uint64)
        invalid = cp.zeros(1, cp.int32)
        stream = cp.cuda.get_current_stream()
        no_table = cp.empty(0, cp.uint32)
        no_codes = no_table.view(cp.uint16)
        if staging is not None and staging[3] is not None and isinstance(blocks[0][1], np.ndarray):
            cap, w_host, l_host, w_dev, l_dev, h2d, dma_ev, use_ev = staging
            pool = _h2d_copy_pool()
            buf = 0
            i = 0
            n_blocks = len(blocks)
            while i < n_blocks:
                start_i = int(source[i, 0])
                end_i = int(source[i, -1])
                n = end_i - start_i
                if n <= 0:
                    i += 1
                    continue
                if n > cap or not isinstance(blocks[i][1], np.ndarray) or (blocks[i][3] == 0 and l_host is None):
                    _, words, aux, bits = blocks[i]
                    span = slice(start_i, end_i)
                    table = _on_device(aux) if bits else no_table
                    labels = no_codes if bits else _on_device(aux[span])
                    _wc.gather_rank_keys(
                        _on_device(words[span]),
                        table,
                        labels,
                        bits,
                        offsets[i],
                        dest[i],
                        keys,
                        invalid,
                        group_count,
                        stream.ptr,
                    )
                    i += 1
                    continue
                batch = []
                w_pos = l_pos = 0
                while i < n_blocks:
                    s_i = int(source[i, 0])
                    e_i = int(source[i, -1])
                    cnt = e_i - s_i
                    if cnt <= 0:
                        i += 1
                        continue
                    _, words, aux, bits = blocks[i]
                    need_l = bits == 0
                    if (
                        not isinstance(words, np.ndarray)
                        or (need_l and l_host is None)
                        or w_pos + cnt > cap
                        or (need_l and l_pos + cnt > cap)
                    ):
                        break
                    batch.append((i, words[s_i:e_i], aux if bits else aux[s_i:e_i], bits, w_pos, l_pos, cnt))
                    w_pos += cnt
                    if need_l:
                        l_pos += cnt
                    i += 1
                use_ev[buf].synchronize()
                copies = []
                for _, w_slice, a_val, bits, wp, lp, cnt in batch:
                    copies.append((w_slice, w_host[buf][wp : wp + cnt]))
                    if not bits:
                        copies.append((a_val, l_host[buf][lp : lp + cnt]))
                _copy_batch_to_pinned(copies, pool)
                with h2d:
                    w_dev[buf][:w_pos].set(w_host[buf][:w_pos], stream=h2d)
                    if l_pos:
                        l_dev[buf][:l_pos].set(l_host[buf][:l_pos], stream=h2d)
                    dma_ev[buf].record(h2d)
                stream.wait_event(dma_ev[buf])
                for blk_i, _, a_val, bits, wp, lp, cnt in batch:
                    table = _on_device(a_val) if bits else no_table
                    labels = no_codes if bits else l_dev[buf][lp : lp + cnt]
                    _wc.gather_rank_keys(
                        w_dev[buf][wp : wp + cnt],
                        table,
                        labels,
                        bits,
                        offsets[blk_i],
                        dest[blk_i],
                        keys,
                        invalid,
                        group_count,
                        stream.ptr,
                    )
                use_ev[buf].record(stream)
                buf ^= 1
        else:
            for i, (_, words, aux, bits) in enumerate(blocks):
                span = slice(source[i, 0], source[i, -1])
                table = _on_device(aux) if bits else no_table
                labels = no_codes if bits else _on_device(aux[span])
                _wc.gather_rank_keys(
                    _on_device(words[span]),
                    table,
                    labels,
                    bits,
                    offsets[i],
                    dest[i],
                    keys,
                    invalid,
                    group_count,
                    stream.ptr,
                )
        indptr = cp.asarray(ptr, cp.int32)
        return (None, None) if invalid.item() else (indptr, keys)


def _prefetch_panel_h2d(blocks, lo, hi, *, staging, w_buf, l_buf):
    """Stream a panel's raw host words and labels into pre-allocated device buffers (no RMM allocs)."""
    source = np.stack([b[0][lo : hi + 1] for b in blocks])
    counts = np.diff(source)
    cumulative = counts.cumsum(axis=0, dtype=np.int64)
    ptr = np.r_[0, cumulative[-1].cumsum()]
    total_w = int(ptr[-1])
    if total_w > np.iinfo(np.int32).max or total_w > w_buf.size:
        return None
    cap, w_host, l_host, _, _, h2d, dma_ev, _ = staging
    spans = []
    total_l = 0
    for i, b in enumerate(blocks):
        cnt = int(source[i, -1] - source[i, 0])
        if cnt <= 0:
            continue
        if not isinstance(b[1], np.ndarray) or (b[3] == 0 and (l_host is None or l_buf is None)):
            return None
        if b[3] == 0:
            total_l += cnt
    if total_l > (0 if l_buf is None else l_buf.size):
        return None
    dest_host = np.ascontiguousarray(ptr[:-1] + cumulative - counts, dtype=np.int32)
    offsets_host = np.ascontiguousarray(source - source[:, :1], dtype=np.int32)
    ptr_host = np.ascontiguousarray(ptr, dtype=np.int32)
    pool = _h2d_copy_pool()
    with h2d:
        buf = 0
        w_out = l_out = 0
        i = 0
        n_blocks = len(blocks)
        while i < n_blocks:
            s_i = int(source[i, 0])
            e_i = int(source[i, -1])
            cnt = e_i - s_i
            if cnt <= 0:
                i += 1
                continue
            _, words, aux, bits = blocks[i]
            if cnt > cap:
                spans.append((i, w_out, l_out if not bits else -1, cnt))
                for k in range(0, cnt, cap):
                    n = min(cap, cnt - k)
                    dma_ev[buf].synchronize()
                    copies = [(words[s_i + k : s_i + k + n], w_host[buf][:n])]
                    if not bits:
                        copies.append((aux[s_i + k : s_i + k + n], l_host[buf][:n]))
                    _copy_batch_to_pinned(copies, pool)
                    w_buf[w_out : w_out + n].set(w_host[buf][:n], stream=h2d)
                    if not bits:
                        l_buf[l_out : l_out + n].set(l_host[buf][:n], stream=h2d)
                        l_out += n
                    dma_ev[buf].record(h2d)
                    w_out += n
                    buf ^= 1
                i += 1
                continue
            batch = []
            w_pos = l_pos = 0
            while i < n_blocks:
                bs = int(source[i, 0])
                be = int(source[i, -1])
                bcnt = be - bs
                if bcnt <= 0:
                    i += 1
                    continue
                _, bwords, baux, bbits = blocks[i]
                need_l = bbits == 0
                if w_pos + bcnt > cap or (need_l and l_pos + bcnt > cap):
                    break
                batch.append((i, bwords[bs:be], None if bbits else baux[bs:be], bbits, w_pos, l_pos, bcnt))
                w_pos += bcnt
                if need_l:
                    l_pos += bcnt
                i += 1
            dma_ev[buf].synchronize()
            copies = []
            for _, w_slice, l_slice, bbits, wp, lp, bcnt in batch:
                copies.append((w_slice, w_host[buf][wp : wp + bcnt]))
                if not bbits:
                    copies.append((l_slice, l_host[buf][lp : lp + bcnt]))
            _copy_batch_to_pinned(copies, pool)
            w_buf[w_out : w_out + w_pos].set(w_host[buf][:w_pos], stream=h2d)
            if l_pos:
                l_buf[l_out : l_out + l_pos].set(l_host[buf][:l_pos], stream=h2d)
            dma_ev[buf].record(h2d)
            for bi, _, _, bbits, wp, lp, bcnt in batch:
                spans.append((bi, w_out + wp, -1 if bbits else l_out + lp, bcnt))
            w_out += w_pos
            l_out += l_pos
            buf ^= 1
        ev = h2d.record()
    return ptr_host, dest_host, offsets_host, total_w, spans, ev


def _scatter_prefetched(blocks, prefetched, group_count, *, w_buf, l_buf):
    """Scatter device-prefetched words/labels into radix keys on the current stream."""
    ptr_host, dest_host, offsets_host, total_w, spans, ev = prefetched
    stream = cp.cuda.get_current_stream()
    stream.wait_event(ev)
    dest = cp.asarray(dest_host)
    offsets = cp.asarray(offsets_host)
    indptr = cp.asarray(ptr_host)
    keys = cp.empty(total_w, cp.uint64)
    invalid = cp.zeros(1, cp.int32)
    no_table = cp.empty(0, cp.uint32)
    no_codes = no_table.view(cp.uint16)
    keep_tables = []
    for blk_i, w_off, l_off, cnt in spans:
        _, _, aux, bits = blocks[blk_i]
        if bits:
            table = _on_device(aux)
            if isinstance(aux, np.ndarray):
                keep_tables.append(table)
        else:
            table = no_table
        labels = no_codes if bits else l_buf[l_off : l_off + cnt]
        _wc.gather_rank_keys(
            w_buf[w_off : w_off + cnt],
            table,
            labels,
            bits,
            offsets[blk_i],
            dest[blk_i],
            keys,
            invalid,
            group_count,
            stream.ptr,
        )
    is_invalid = bool(invalid.get(stream=stream).item())
    del keep_tables
    return (None, None) if is_invalid else (indptr, keys)


def _rank_panel_spec(lo, hi, rg):
    sizes = np.asarray(rg.group_sizes)
    outside = rg.n_obs - int(sizes.sum(dtype=np.int64))
    all_sizes = np.append(sizes, outside) if outside else sizes
    shape = (hi - lo, len(all_sizes))
    if (
        _wc is None
        or outside < 0
        or not 1 <= shape[0] <= 65535
        or (shape[0] - 1).bit_length() + max(1, (shape[1] - 1).bit_length()) > 32
    ):
        return None
    return sizes, all_sizes, shape


def _rank_gathered(indptr, keys, spec, rg, options):
    sizes, all_sizes, shape = spec
    ref = rg.ireference
    sums = cp.zeros(shape, cp.float64)
    twice_u = cp.zeros(shape, cp.uint64)
    ties = cp.zeros(shape[0] if ref is None else shape, cp.float64)
    correct = options["tie_correct"]
    need_counts = rg.comp_pts or (ref is not None and correct)
    nonzero = cp.zeros(shape if need_counts else 0, cp.int32)
    scale = 0.0 if rg.mean_in_log_space else _log1p_scale(rg)
    population = rg.n_obs if ref is None else int(sizes[ref])
    ref_code = -1 if ref is None else int(ref)
    group_sizes = cp.asarray(all_sizes, cp.int32)
    stream = cp.cuda.get_current_stream().ptr
    _wc.rank_panel(
        keys, indptr, group_sizes, sums, twice_u, ties, nonzero, population, ref_code, correct, scale, stream
    )

    targets = slice(len(sizes)) if ref is None else np.delete(np.arange(len(sizes)), ref)
    n = cp.asarray(sizes[targets], cp.int64)[:, None]
    other = population - n if ref is None else population
    selected = sums[:, targets].T
    reference = (sums.sum(axis=1) - selected) / other if ref is None else sums[:, ref] / other
    variance = (ties if ref is None else ties[:, targets].T) * n * other * ((n + other + 1) / 12)
    u2 = twice_u.view(cp.int64)[:, targets].T
    z, p = _wilcoxon_z_p((u2 - n * other) * 0.5, variance, use_continuity=options["use_continuity"])
    logfoldchanges = _logfoldchanges_from_means(rg, selected / n, reference).astype(cp.float32)
    result = (u2 * 0.5 if options["return_u_values"] else z, p, logfoldchanges)
    return (*result, nonzero.T) if rg.comp_pts else result


def rank_records(blocks, lo, hi, rg, options, *, staging=None):
    """Rank one full-height gene panel, including cells excluded from the target groups."""
    spec = _rank_panel_spec(lo, hi, rg)
    if spec is None:
        return None
    sizes, all_sizes, shape = spec
    with _blocks_device(blocks):
        indptr, keys = _gather_keys(blocks, lo, hi, len(all_sizes), staging=staging)
        if keys is None:
            return None
        return _rank_gathered(indptr, keys, spec, rg, options)

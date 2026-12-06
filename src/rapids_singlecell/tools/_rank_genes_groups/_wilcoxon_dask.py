"""Distributed exact ranking of bounded windows from row-chunked GPU arrays."""

from __future__ import annotations

import gc
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from copy import copy
from functools import lru_cache, partial
from types import SimpleNamespace

import cupy as cp
import dask  # type: ignore[import-not-found]
import dask.array as da  # type: ignore[import-not-found]
import numpy as np
from dask.local import identity  # type: ignore[import-not-found]

from ._utils import _data_device
from ._wilcoxon_host import _kernel_dtype
from ._wilcoxon_records import (
    _blocks_device,
    _make_h2d_staging,
    _on_device,
    _prefetch_panel_h2d,
    _rank_gathered,
    _rank_panel_spec,
    _scatter_prefetched,
    csc_records,
    pack_records,
    range_base,
    rank_records,
)

_RANK_RECORDS_DEFAULT = rank_records

_DENSE_CSC_MAX_ENTRIES = 2**31 - 1
_HOST_COPY_WORKERS = min(8, os.cpu_count() or 1)
_HOST_COPY_MIN_PARALLEL = 1 << 18
_HOST_STAGE_BYTES = 32 << 20
_HOST_STAGE_SLOTS = 2
_HOST_STAGE_MIN_BYTES = 256 << 10


@lru_cache(maxsize=1)
def _host_copy_pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=_HOST_COPY_WORKERS)


_HOST_STAGE_LOCK = threading.Lock()
_HOST_STAGE_POOLS: dict[int, queue.SimpleQueue] = {}


def _host_stage_pool(device_id: int) -> queue.SimpleQueue:
    q = _HOST_STAGE_POOLS.get(device_id)
    if q is None:
        with _HOST_STAGE_LOCK:
            q = _HOST_STAGE_POOLS.get(device_id)
            if q is None:
                q = queue.SimpleQueue()
                for _ in range(_HOST_STAGE_SLOTS):
                    q.put(None)
                _HOST_STAGE_POOLS[device_id] = q
    return q


def _clear_host_stage_pool():
    with _HOST_STAGE_LOCK:
        pools = list(_HOST_STAGE_POOLS.items())
        _HOST_STAGE_POOLS.clear()
    for device_id, q in pools:
        while True:
            try:
                slot = q.get_nowait()
            except queue.Empty:
                break
            if slot is not None:
                with cp.cuda.Device(device_id):
                    slot[0].synchronize()


def _free_gpu_memory():
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()


def _pack_row(x, codes, *, edges, short_from, block_id=None):
    if short_from is not None and block_id[0] >= short_from:
        edges = edges[: len(edges) // 2 + 1]
    block = np.empty((1, 1), dtype=object)
    with _data_device(x):
        block[0, 0] = pack_records(x, codes[:, 0], edges)
    return block


def _host_part(part):
    if part is None:
        return None
    ptr, words, groups, bits = part
    pool = _host_copy_pool()

    def copy_chunk(src, dst):
        if src.size <= _HOST_COPY_MIN_PARALLEL:
            np.copyto(dst, src)
            return
        step = (src.size + _HOST_COPY_WORKERS - 1) // _HOST_COPY_WORKERS
        futs = [pool.submit(np.copyto, dst[k : k + step], src[k : k + step]) for k in range(0, src.size, step)]
        for f in futs:
            f.result()

    def copy_array(a):
        out = np.empty(a.shape, a.dtype)
        if not a.size:
            return out
        with a.device:
            if a.nbytes <= _HOST_STAGE_MIN_BYTES:
                a.get(out=out)
                return out
            q = _host_stage_pool(a.device.id)
            slot = q.get()
            try:
                if slot is None:
                    try:
                        slot = (
                            cp.cuda.Stream(non_blocking=True),
                            [cp.cuda.Event(), cp.cuda.Event()],
                            [cp.cuda.alloc_pinned_memory(_HOST_STAGE_BYTES) for _ in range(2)],
                        )
                    except cp.cuda.runtime.CUDARuntimeError:
                        a.get(out=out)
                        return out
                stream, events, raw_bufs = slot
                width = min(a.size, _HOST_STAGE_BYTES // a.itemsize)
                n_bufs = 2 if a.size > width else 1
                stages = [np.frombuffer(raw_bufs[i], a.dtype, width) for i in range(n_bufs)]
                stream.wait_event(cp.cuda.get_current_stream().record())
                prev = None
                for idx, start in enumerate(range(0, a.size, width)):
                    buf = idx % n_bufs
                    end = min(a.size, start + width)
                    a[start:end].get(stream=stream, out=stages[buf][: end - start], blocking=False)
                    events[buf].record(stream)
                    if prev is not None:
                        pbuf, pstart, pend = prev
                        events[pbuf].synchronize()
                        copy_chunk(stages[pbuf][: pend - pstart], out[pstart:pend])
                    prev = (buf, start, end)
                if prev is not None:
                    pbuf, pstart, pend = prev
                    events[pbuf].synchronize()
                    copy_chunk(stages[pbuf][: pend - pstart], out[pstart:pend])
            except BaseException:
                if slot is not None:
                    slot[0].synchronize()
                raise
            finally:
                q.put(slot)
        return out

    return ptr, copy_array(words), copy_array(groups), bits


def _record_sizes(parts):
    return None if parts is None else [sum(a.nbytes for a in part[:3]) for part in parts]


def _receipt(sizes, remaining, *_drained):
    return sizes, True if remaining is None else bool(remaining.min() >= 0)


def _reserve(sizes, remaining):
    remaining = remaining.copy()
    if sizes is not None:
        remaining[: len(sizes)] -= sizes
    return remaining


def _expand_budget(remaining, half, delta):
    out = remaining[:half].copy()
    out += delta
    return out


def _piece(parts, index, remaining):
    return parts[index] if parts is not None and (remaining is None or remaining.min() >= 0) else None


def _gene_bytes(x, labels):
    with _data_device(x):
        if isinstance(x, cp.ndarray):
            return cp.count_nonzero(x, axis=0).get()[None, :] * 6
        bits = max(1, int(labels.max(initial=0)).bit_length())
        record_bytes = 4 if range_base(x.data, bits) is not None else 6
        if x.format == "csc":
            return np.diff(x.indptr.get().astype(np.int64, copy=False))[None, :] * record_bytes
        return cp.bincount(x.indices, minlength=x.shape[1]).get()[None, :] * record_bytes


def _sample_gene_sizes(client, X, codes, concurrency, *, workers=None):
    heights = np.asarray(X.chunks[0])
    nonempty = np.flatnonzero(heights)
    n = min(len(nonempty), concurrency)
    sample = nonempty[(2 * np.arange(n) + 1) * len(nonempty) // (2 * n)]
    sizes = X.map_blocks(_gene_bytes, codes, chunks=(1, X.chunks[1]), meta=np.empty((0, 0), np.int64))
    (sizes,) = dask.optimize(sizes)
    tasks = sizes.to_delayed()[sample, 0].tolist()
    if workers:
        sampled = 0
        step = len(workers)
        for i in range(0, len(tasks), step):
            batch = tasks[i : i + step]
            futures = [client.compute(task, workers=[workers[j]]) for j, task in enumerate(batch)]
            sampled = sampled + sum(client.gather(futures))
    else:
        sampled = sum(client.gather(client.compute(tasks)))
    return np.r_[0.0, np.cumsum(sampled * (X.shape[0] / heights[sample].sum()) + 4 * len(heights))]


def _rank_columns(blocks, context, options, budget, *, recover_oom=True):
    n_cols = len(blocks[0][0]) - 1
    results = []
    failed = np.zeros(n_cols, bool)
    pending = []
    start = 0
    max_entries = max(1, min(2**28, budget // 16))
    max_cols = max(1, min(4096, budget // (128 * len(context.group_sizes))))
    recoverable = (MemoryError,) if recover_oom else ()
    with _blocks_device(blocks):
        try:
            ptr = sum(block[0].astype(np.int64) for block in blocks)
            is_host = isinstance(blocks[0][1], np.ndarray)
            host_blocks = None
            if is_host and (ptr[-1] > max_entries or n_cols > max_cols):
                # Reuse row dictionaries across sort panels. Keep packed expression in RAM.
                pinned_blocks = list(blocks)
                remaining = budget
                pinned_any = False
                for i, (offsets, words, aux, bits) in enumerate(pinned_blocks):
                    if bits and aux.nbytes <= remaining:
                        try:
                            device_aux = _on_device(aux)
                        except recoverable:
                            break
                        remaining -= aux.nbytes
                        pinned_blocks[i] = offsets, words, device_aux, bits
                        pinned_any = True
                if pinned_any:
                    host_blocks, blocks = blocks, pinned_blocks
            staging = None
            use_pipeline = (
                is_host
                and len(blocks) >= 2
                and rank_records is _RANK_RECORDS_DEFAULT
                and max_entries >= 4096
                and (ptr[-1] > max_entries or n_cols > max_cols)
            )
            if is_host and len(blocks) >= 2 and (ptr[-1] > max_entries or n_cols > max_cols):
                try:
                    staging = _make_h2d_staging(
                        need_labels=any(b[3] == 0 for b in blocks),
                        device_staging=not use_pipeline,
                    )
                except recoverable:
                    staging = None
            if use_pipeline and staging is not None:
                dev_id = cp.cuda.runtime.getDevice()
                compute_stream = cp.cuda.Stream(non_blocking=True)
                pipe_max_entries = max(1, min(max_entries, budget // 20))
                need_labels = staging[2] is not None
                w_buf = l_buf = None
                prefetched = None
                next_fut = None
                try:
                    w_buf = cp.empty(pipe_max_entries, cp.uint32)
                    l_buf = cp.empty(pipe_max_entries, cp.uint16) if need_labels else None

                    def _next_end(s):
                        end = int(np.searchsorted(ptr, ptr[s] + pipe_max_entries, side="right") - 1)
                        return min(s + max_cols, max(s + 1, end))

                    def _start_prefetch(s, e):
                        spec = _rank_panel_spec(s, e, context)
                        if spec is None:
                            return None
                        with cp.cuda.Device(dev_id):
                            pf = _prefetch_panel_h2d(blocks, s, e, staging=staging, w_buf=w_buf, l_buf=l_buf)
                        return None if pf is None else (s, e, spec, pf)

                    with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
                        prefetched = _start_prefetch(start, _next_end(start))
                        while start < n_cols:
                            if prefetched is None:
                                break
                            s, e, spec, pf = prefetched
                            prefetched = None
                            with compute_stream:
                                indptr, keys = _scatter_prefetched(blocks, pf, len(spec[1]), w_buf=w_buf, l_buf=l_buf)
                            del pf
                            if keys is None:
                                del indptr
                                break
                            if e < n_cols:
                                next_fut = prefetch_pool.submit(_start_prefetch, e, _next_end(e))
                            with compute_stream:
                                ranked = _rank_gathered(indptr, keys, spec, context, options)
                            compute_stream.synchronize()
                            if not results:
                                results = [np.zeros((a.shape[0], n_cols), dtype=a.dtype, order="F") for a in ranked]
                            for result, values in zip(results, ranked, strict=True):
                                values.get(stream=compute_stream, out=result[:, s:e])
                            del indptr, keys, ranked
                            start = e
                            if next_fut is not None:
                                try:
                                    prefetched = next_fut.result()
                                except recoverable:
                                    prefetched = None
                                next_fut = None
                except recoverable:
                    if next_fut is not None:
                        with suppress(Exception):
                            next_fut.result()
                        next_fut = None
                    compute_stream.synchronize()
                    staging[5].synchronize()
                    prefetched = None
                    if host_blocks is not None:
                        blocks, host_blocks = host_blocks, None
                finally:
                    if next_fut is not None:
                        with suppress(Exception):
                            next_fut.result()
                    staging[5].synchronize()
                    compute_stream.synchronize()
                    prefetched = None
                    del w_buf, l_buf
            if start < n_cols and staging is not None and staging[3] is None:
                try:
                    cap, w_host, l_host, _, _, h2d, dma_ev, use_ev = staging
                    w_dev = [cp.empty(cap, cp.uint32) for _ in range(2)]
                    l_dev = [cp.empty(cap, cp.uint16) for _ in range(2)] if l_host is not None else None
                    staging = (cap, w_host, l_host, w_dev, l_dev, h2d, dma_ev, use_ev)
                except recoverable:
                    staging = None
            while start < n_cols:
                if not pending:
                    end = int(np.searchsorted(ptr, ptr[start] + max_entries, side="right") - 1)
                    pending.append(min(start + max_cols, max(start + 1, end)))
                end = pending[-1]
                ranked = None
                try:
                    ranked = rank_records(blocks, start, end, context, options, staging=staging)
                except recoverable:
                    if host_blocks is not None:
                        blocks, host_blocks = host_blocks, None
                        continue
                if ranked is None:
                    if end - start > 1:
                        pending.append((start + end) // 2)
                        continue
                    failed[start] = True
                else:
                    if not results:
                        results = [np.zeros((a.shape[0], n_cols), dtype=a.dtype, order="F") for a in ranked]
                    for result, values in zip(results, ranked, strict=True):
                        values.get(out=result[:, start:end])
                start = pending.pop()
        except recoverable:
            failed[start:] = True
    return results, failed


def _record_stats(arrays, rg):
    stats = dict(zip(("scores", "pvals", "logfoldchanges"), arrays[:3], strict=True))
    if rg.comp_pts:
        counts = arrays[3]
        sizes = rg.group_sizes[:, None]
        group = counts[: len(sizes)]
        stats["pts"] = group / sizes
        if rg.ireference is None:
            stats["pts_rest"] = (counts.sum(axis=0) - group) / (rg.n_obs - sizes)
    return stats


def rank_large_groups(rows, rg, options, *, target=None):
    """Use integer rank counts when a float64 rank sum can lose a half-rank."""
    width = rows[0].shape[1]
    step = max(1, 2**26 // width)
    blocks = []
    start = n_obs = 0
    dtype = _kernel_dtype(rows[0].dtype, exact=not rg.mean_in_log_space)
    for row in rows:
        for i in range(0, row.shape[0], step):
            chunk = row[i : i + step]
            labels = rg.group_codes[start : start + chunk.shape[0]]
            start += chunk.shape[0]
            if target is not None:
                if rg.ireference is not None:
                    keep = (labels == target) | (labels == rg.ireference)
                    if not keep.all():
                        chunk, labels = chunk[keep], labels[keep]
                labels = labels != target
            if labels.size:
                blocks.append(csc_records(chunk, cp.asarray(labels, cp.uint16), dtype))
                n_obs += labels.size
    rg = copy(rg)
    if target is not None:
        rg.group_sizes, rg.ireference, rg.comp_pts = rg.group_sizes[[target]], None, False
    rg.n_obs = n_obs
    _, device_bytes = cp.cuda.runtime.memGetInfo()
    budget = min(n_obs * width * np.dtype(np.float32).itemsize, max(1, device_bytes // 2))
    arrays, failed = _rank_columns(blocks, rg, options, budget, recover_oom=False)
    return _record_stats(arrays, rg) if arrays else None, failed


def _release(client, *items, sync: bool = True):
    from distributed import Future  # type: ignore[import-not-found]

    futures = []
    stack = list(items)
    while stack:
        item = stack.pop()
        if isinstance(item, Future):
            futures.append(item)
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    if futures:
        for future in futures:
            future.release()
        if sync:
            client.who_has([])


def _project_window(
    X,
    codes,
    edges,
    *,
    client,
    workers,
    concurrency,
    budget,
    gpu_budget=None,
    pool_bytes=None,
    on_host=False,
    wave=False,
    selected=None,
    short_from=None,
    peak_active=None,
    wave_used=None,
):
    from distributed import as_completed, wait

    columns = [[] for _ in range(len(edges) - 1)]
    retained = np.zeros(len(columns), np.int64)
    sources = list(dict.fromkeys(workers)) if on_host or isinstance(X._meta, cp.ndarray) else []

    # A speculative host projection passes the full per-worker host budget for multiple shards.
    full_budget = budget
    if on_host:
        budget //= max(workers.count(w) for w in workers)
    active_budget = budget
    remaining = np.full(len(columns), budget, np.int64) if on_host else None
    pack = partial(_pack_row, edges=edges, short_from=short_from)
    packed = X.map_blocks(pack, codes, chunks=(1, 1), meta=np.empty((0, 0), object))
    (packed,) = dask.optimize(packed)
    packed_left = None
    half = len(columns) // 2
    drop_right = False
    keep_all = False
    max_submitted_row = -1
    rows = range(X.numblocks[0]) if selected is None else selected
    active = min(len(rows), concurrency)
    sources = sources[:active]
    lanes = [iter(rows[i :: len(sources)]) for i in range(len(sources))] if sources else [iter(rows)]
    completed = as_completed(loop=client.loop, with_results=True)
    pending = {}
    previous = [[] for _ in lanes]
    is_host_sparse = on_host and getattr(X._meta, "format", None) in ("csr", "csc")
    wave_mode = wave and is_host_sparse
    drain_host = wave_mode
    pool_bytes = (
        (pool_bytes if pool_bytes is not None else gpu_budget * 10 // 3)
        if (is_host_sparse and (pool_bytes is not None or gpu_budget is not None))
        else 0
    )
    min_full_rows = 4 if is_host_sparse else 2
    target_cells = sum(X.chunks[0][:short_from]) if short_from is not None else 0
    in_flight_limit = min(active, len(lanes)) if (wave_mode or pool_bytes or target_cells) else active
    if peak_active is not None:
        peak_active[0] = max(peak_active[0], in_flight_limit)

    def submit(slots):
        nonlocal remaining, max_submitted_row
        batch = []
        src_packed = packed_left if drop_right else packed
        for i in slots:
            if (row := next(lanes[i], None)) is None:
                continue
            if row > max_submitted_row:
                max_submitted_row = row
            source = [sources[i]] if sources else None
            task = client.compute(src_packed[row, 0].to_delayed().item(), workers=source)
            batch.append((i, row, source, task))
        if wave_mode:
            # Peer transfers must not overlap the full-width sparse read or log1p on any owner.
            with client.as_current():
                wait([task for *_, task in batch])
        for i, row, source, task in batch:
            sizes = client.submit(_record_sizes, task, workers=source)
            if on_host:
                remaining = client.submit(_reserve, sizes, remaining, workers=source)
            short = drop_right or (short_from is not None and row >= short_from)
            parts, arrived, drained = [], [], []
            for j, owner in enumerate(workers[: half if short else len(columns)]):
                piece = client.submit(_piece, task, j, remaining, workers=source)
                remote = not source or owner != source[0]
                if remote:
                    piece = client.submit(identity, piece, workers=[owner], pure=False)
                if on_host:
                    if remote and not drain_host:
                        arrived.append(client.submit(bool, piece, workers=[owner]))
                    piece = client.submit(_host_part, piece, workers=[owner])
                    done = client.submit(bool, piece, workers=[owner])
                    (drained if not drain_host else arrived).append(done)
                parts.append(piece)
            # Pipelined rows can start once remote transfers arrive, while their host copies finish.
            receipt = client.submit(_receipt, sizes, remaining, *previous[i], *arrived, workers=source)
            pending[receipt] = parts, i, previous[i], X.chunks[0][row]
            previous[i] = drained
            completed.add(receipt)

    submit(i % len(lanes) for i in range(in_flight_limit))
    observed = total_full_packed = peak_full_packed = full_cells = full_rows = 0
    overflowed = False
    total_cells = X.shape[0]

    def _update_limits(span_cols):
        nonlocal wave_mode, drain_host, in_flight_limit
        if not pool_bytes or not peak_full_packed or wave_mode:
            return
        est_full = max(total_full_packed // observed, int(0.75 * peak_full_packed))
        cur_packed = int(est_full * (span_cols / X.shape[1]))
        per_chunk = 2 * est_full + cur_packed
        decode_headroom = min(pool_bytes // 4, 2 * est_full)
        usable = max(1, int(0.90 * pool_bytes) - decode_headroom)
        if per_chunk > int(0.75 * pool_bytes):
            wave_mode = True
            if wave_used is not None:
                wave_used[0] = True
            drain_host = True
            in_flight_limit = min(active, len(lanes))
        elif per_chunk > int(0.70 * pool_bytes):
            drain_host = True
            in_flight_limit = min(active, len(lanes))
        else:
            drain_host = False
            if observed >= len(lanes) and not (target_cells and not drop_right and full_rows < min_full_rows):
                per_lane = max(1, usable // max(1, per_chunk))
                in_flight_limit = min(active, per_lane * len(lanes))
        if peak_active is not None:
            peak_active[0] = max(peak_active[0], in_flight_limit)

    interrupted = False
    try:
        for receipt, (sizes, ok) in completed:
            parts, lane, _, height = pending[receipt]
            if sizes is None:
                return None, 0
            if drop_right and len(sizes) > half:
                sizes = sizes[:half]
                parts = parts[:half]
            retained[: len(sizes)] += sizes
            observed += 1
            if not ok:
                overflowed = True
                break
            if pool_bytes and (chunk_packed := sum(sizes)):
                span = max(1, int(edges[len(sizes)] - edges[0]))
                full_packed = int(chunk_packed * (X.shape[1] / span))
                total_full_packed += full_packed
                if full_packed > peak_full_packed:
                    peak_full_packed = full_packed
                if not wave_mode:
                    _update_limits(span)
            if target_cells and not drop_right and height and len(sizes) == len(columns):
                full_cells += height
                full_rows += 1
                if full_rows >= 2:
                    left_proj = retained[:half].max() / full_cells * total_cells
                    right_proj = retained[half:].max() / full_cells * target_cells
                    early_drop = right_proj > 1.25 * full_budget or (left_proj + right_proj) > 1.25 * full_budget
                    if early_drop or (
                        full_rows >= min_full_rows
                        and (right_proj > full_budget or (left_proj + right_proj) > 0.95 * full_budget)
                    ):
                        drop_right = True
                        active_budget = full_budget
                        retained[half:] = 0
                        columns[half:] = [[] for _ in range(len(columns) - half)]
                        parts = parts[:half]
                        remaining = client.submit(_expand_budget, remaining, half, full_budget - budget)
                        pack_left = partial(_pack_row, edges=edges[: half + 1], short_from=None)
                        packed_left = X.map_blocks(pack_left, codes, chunks=(1, 1), meta=np.empty((0, 0), object))
                        (packed_left,) = dask.optimize(packed_left)
                        if is_host_sparse and pool_bytes:
                            _update_limits(max(1, int(edges[half] - edges[0])))
                        elif not is_host_sparse:
                            in_flight_limit = active
                            if peak_active is not None:
                                peak_active[0] = max(peak_active[0], in_flight_limit)
                    elif full_rows >= min_full_rows:
                        if not keep_all and short_from is not None and max_submitted_row < short_from:
                            full_right_proj = retained[half:].max() / full_cells * total_cells
                            if left_proj <= 0.90 * budget and full_right_proj <= 0.90 * budget:
                                keep_all = True
                                short_from = None
                                pack_all = partial(_pack_row, edges=edges, short_from=None)
                                packed = X.map_blocks(pack_all, codes, chunks=(1, 1), meta=np.empty((0, 0), object))
                                (packed,) = dask.optimize(packed)
                        if not is_host_sparse:
                            in_flight_limit = active
                            if peak_active is not None:
                                peak_active[0] = max(peak_active[0], in_flight_limit)
            if retained.max() > active_budget:
                break
            for column, part in zip(columns, parts, strict=False):
                column.append(part)
            del pending[receipt]
            if wave_mode:
                if not pending:
                    submit(range(len(lanes)))
            else:
                need = max(0, in_flight_limit - len(pending)) if pending else max(1, in_flight_limit)
                submit((lane + k) % len(lanes) for k in range(need))
    except BaseException:
        interrupted = True
        raise
    finally:
        # A failed receipt can finish before sibling copies. Drain their concrete futures before retrying.
        discard = [*pending, *pending.values(), previous, columns if (pending or interrupted) else ()]
        completed.clear()
        if not interrupted:
            with client.as_current():
                wait(discard)
        if pending or interrupted:
            _release(client, discard, sync=not interrupted)
    if drop_right:
        columns = columns[:half]
        retained = retained[:half]
        width = int(edges[half] - edges[0])
    else:
        width = int(edges[-1] - edges[0])
    estimate = max(1, int(width * 0.9 * (active_budget / max(1, retained.max())) * observed / len(rows)))
    if overflowed or retained.max() > active_budget:
        return [], min(max(1, width - 1), estimate)
    return columns, max(width, min(2 * width, estimate))


def rank_record_windows(rg, options, client, workers, budget, *, host_budget, pool_bytes=None, fallback):
    """Rank row-chunked GPU Dask inputs in memory-bounded gene windows."""
    worker_list = list(workers)
    try:
        yield from _rank_record_windows(
            rg,
            options,
            client,
            workers,
            budget,
            host_budget=host_budget,
            pool_bytes=pool_bytes,
            fallback=fallback,
        )
    finally:
        if host_budget:
            with suppress(Exception):
                client.run(_clear_host_stage_pool, workers=worker_list)


def _rank_record_windows(rg, options, client, workers, budget, *, host_budget, pool_bytes=None, fallback):
    window_budget = host_budget or budget
    X = rg.X
    lookahead = (
        (host_budget >= 12 * 2**30 if host_budget else budget >= 16 * 2**30)
        and X.numblocks[0] >= 4
        and X.shape[1] >= (4 if host_budget else 2) * len(workers)
        and dask.config.get("rapids-singlecell.wilcoxon.batch-size", default=None) is None
    )
    per_worker = 7 if lookahead else 3
    if host_budget:
        per_worker = min(per_worker, 4)
    shard_limit = X.shape[1]
    if isinstance(X._meta, cp.ndarray):
        max_rows = max(1, max(X.chunks[0]))
        shard_limit = _DENSE_CSC_MAX_ENTRIES // max_rows
        row_bytes = max_rows * X.shape[1] * X.itemsize
        if host_budget:
            effective_pool = pool_bytes if pool_bytes is not None else budget * 10 // 3
            pool_avail = max(1, int(0.85 * effective_pool) - min(2_000_000_000, effective_pool // 5))
            per_worker = min(per_worker, max(1, pool_avail // max(1, 2 * row_bytes)))
        else:
            per_worker = min(per_worker, max(1, budget // max(1, 2 * row_bytes)))
    concurrency = min(sum(min(n, per_worker) for n in workers.values()), (X.numblocks[0] + 1) // 2)
    workers = list(workers)
    wave = False
    can_wave = bool(host_budget) and getattr(X._meta, "format", None) in ("csr", "csc")
    codes = da.from_array(rg.group_codes.astype(np.uint16)[:, None], chunks=(X.chunks[0], 1))
    project = partial(
        _project_window,
        X,
        codes,
        client=client,
        gpu_budget=budget,
        pool_bytes=pool_bytes,
        on_host=bool(host_budget),
    )
    fields = ("group_sizes", "ireference", "mean_in_log_space", "_log1p_base", "comp_pts")
    context = SimpleNamespace(n_obs=X.shape[0], **{name: getattr(rg, name) for name in fields})
    start = 0
    max_width = min((X.shape[1] + 1) // 2, len(workers) * shard_limit)
    width = max_width
    prefix = None
    capacity = 0.93 * window_budget
    saved = first = None
    if lookahead:
        rows = np.arange(X.numblocks[0])
        split = max_width
        prefetch_stop = min(X.shape[1], split + len(workers) * shard_limit)
        reserve = host_budget // 2 if host_budget else 2 * budget // 3
        reread = rows[-max(1, len(rows) // 8) :] if host_budget else rows[::3]
        left = np.linspace(0, split, len(workers) + 1, dtype=int)
        right = np.linspace(split, prefetch_stop, len(workers) + 1, dtype=int)
        edges = np.r_[left, right[1:]]
        peak_active = [0]
        wave_used = [wave]
        try:
            if host_budget:
                saved, _ = project(
                    edges,
                    workers=workers * 2,
                    concurrency=concurrency,
                    budget=host_budget,
                    wave=wave,
                    short_from=reread[0],
                    peak_active=peak_active,
                    wave_used=wave_used,
                )
                wave = wave_used[0]
                if saved:
                    width = split
                    first = saved[: len(workers)]
                    saved = saved[len(workers) :] or None
            else:
                saved, _ = project(
                    edges,
                    workers=workers * 2,
                    concurrency=concurrency,
                    budget=reserve,
                    selected=rows[rows % 3 != 0],
                    peak_active=peak_active,
                )
        except MemoryError:
            client.run(_free_gpu_memory, workers=workers)
            if peak_active[0]:
                concurrency = min(concurrency, peak_active[0])
            if concurrency > len(workers):
                concurrency = max(len(workers), concurrency // 2)
            elif can_wave:
                wave = True
    while start < X.shape[1]:
        stop = min(start + width, X.shape[1])
        if prefix is None:
            edges = np.linspace(start, stop, min(len(workers), stop - start) + 1, dtype=int)
        else:
            # Balance the workers by estimated bytes when genes vary widely in density.
            upper = prefix[start] + capacity * len(workers)
            stop = min(stop, max(start + 1, int(np.searchsorted(prefix, upper, side="right")) - 1))
            cuts = np.linspace(prefix[start], prefix[stop], min(len(workers), stop - start) + 1)
            edges = np.unique(np.searchsorted(prefix, cuts))
            for i in range(1, len(edges)):
                edges[i] = min(edges[i], edges[i - 1] + shard_limit)
            stop = edges[-1]
        columns = jobs = batches = None
        peak_active = [0]
        wave_used = [wave]
        try:
            if first:
                columns, next_width, first = first, stop - start, None
            elif saved:
                if len(saved[0]) == X.numblocks[0]:
                    columns, next_width = saved[: len(workers)], stop - start
                    saved = saved[len(columns) :]
                else:
                    with suppress(MemoryError):
                        columns, next_width = project(
                            edges,
                            workers=workers,
                            concurrency=concurrency,
                            budget=window_budget - reserve,
                            wave=wave,
                            selected=reread,
                            peak_active=peak_active,
                            wave_used=wave_used,
                        )
                        wave = wave_used[0]
                    if columns:
                        columns = [old + new for old, new in zip(saved[: len(columns)], columns, strict=True)]
                        saved = saved[len(columns) :]
                    else:
                        saved = None
            if not columns:
                columns, next_width = project(
                    edges,
                    workers=workers,
                    concurrency=concurrency,
                    budget=window_budget,
                    wave=wave,
                    peak_active=peak_active,
                    wave_used=wave_used,
                )
                wave = wave_used[0]
            if columns == [] and stop - start > 1:
                if prefix is None:
                    prefix = _sample_gene_sizes(client, X, codes, concurrency, workers=workers)
                else:
                    capacity *= min(0.9, next_width / (stop - start))
                    width = next_width
                continue
            if columns:
                width = prefetch_stop - stop if host_budget and saved else max_width
                capacity = min(1.5 * window_budget, capacity * next_width / (stop - start))
                jobs = [
                    client.submit(_rank_columns, column, context, options, budget, workers=[worker], pure=False)
                    for column, worker in zip(columns, workers, strict=False)
                ]
                direct = getattr(client, "direct_to_workers", None) is not False
                try:
                    batches = client.gather(jobs, direct=direct)
                except OSError:
                    if not direct:
                        raise
                    batches = client.gather(jobs, direct=False)
        except MemoryError:
            _release(client, columns, jobs, saved, first)
            client.run(_free_gpu_memory, workers=workers)
            columns = jobs = saved = first = None
            if peak_active[0]:
                concurrency = min(concurrency, peak_active[0])
            if concurrency > len(workers):
                concurrency = max(len(workers), concurrency // 2)
                continue
            if can_wave and not wave:
                wave = True
                continue
            if stop - start > 1:
                width = (stop - start + 1) // 2
                continue
        _release(client, columns, jobs)
        del columns, jobs
        if batches is None:
            batches = [(None, np.ones(stop - start, bool))]
        for lo, (arrays, failed) in zip(edges, batches, strict=False):
            if arrays:
                yield lo, _record_stats(arrays, context)
            if failed.any():
                saved, width = None, max_width
                bounds = np.flatnonzero(np.diff(failed, prepend=False, append=False)).reshape(-1, 2)
                for a, b in bounds:
                    yield from fallback(lo + a, lo + b)
        start = stop

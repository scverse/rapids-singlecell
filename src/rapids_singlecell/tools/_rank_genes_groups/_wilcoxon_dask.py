"""Distributed exact ranking of bounded windows from row-chunked GPU arrays."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from copy import copy
from functools import partial
from types import SimpleNamespace

import cupy as cp
import dask  # type: ignore[import-not-found]
import dask.array as da  # type: ignore[import-not-found]
import numpy as np
from dask.local import identity  # type: ignore[import-not-found]

from ._wilcoxon_host import _kernel_dtype
from ._wilcoxon_records import _on_device, csc_records, pack_records, range_base, rank_records

_DENSE_CSC_MAX_ENTRIES = 2**31 - 1


def _pack_row(x, codes, *, edges, short_from, block_id=None):
    if short_from is not None and block_id[0] >= short_from:
        edges = edges[: len(edges) // 2 + 1]
    block = np.empty((1, 1), dtype=object)
    block[0, 0] = pack_records(x, codes[:, 0], edges)
    return block


def _host_part(part):
    if part is None:
        return None
    ptr, words, groups, bits = part

    def copy_array(a):
        out = np.empty(a.shape, a.dtype)
        if a.size:
            with a.device:
                width = min(a.size, (32 << 20) // a.itemsize)
                stage = np.frombuffer(cp.cuda.alloc_pinned_memory(width * a.itemsize), a.dtype, width)
                for start in range(0, a.size, width):
                    dest = out[start : start + width]
                    dest[:] = a[start : start + width].get(out=stage[: dest.size])
        return out

    with ThreadPoolExecutor(max_workers=2) as pool:
        return ptr, *pool.map(copy_array, (words, groups)), bits


def _record_sizes(parts, *_drained):
    return None if parts is None else [sum(a.nbytes for a in part[:3]) for part in parts]


def _reserve(parts, remaining):
    remaining = remaining.copy()
    if (sizes := _record_sizes(parts)) is not None:
        remaining[: len(sizes)] -= sizes
    return remaining


def _piece(parts, index, remaining):
    return parts[index] if parts is not None and (remaining is None or remaining.min() >= 0) else None


def _gene_bytes(x, labels):
    if isinstance(x, cp.ndarray):
        return cp.count_nonzero(x, axis=0).get()[None, :] * 6
    bits = max(1, int(labels.max(initial=0)).bit_length())
    record_bytes = 4 if range_base(x.data, bits) is not None else 6
    return cp.bincount(x.indices, minlength=x.shape[1]).get()[None, :] * record_bytes


def _sample_gene_sizes(client, X, codes, concurrency):
    heights = np.asarray(X.chunks[0])
    nonempty = np.flatnonzero(heights)
    n = min(len(nonempty), concurrency)
    sample = nonempty[(2 * np.arange(n) + 1) * len(nonempty) // (2 * n)]
    sizes = X.map_blocks(_gene_bytes, codes, chunks=(1, X.chunks[1]), meta=np.empty((0, 0), np.int64))
    tasks = sizes.to_delayed()[sample, 0].tolist()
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
    try:
        ptr = sum(block[0].astype(np.int64) for block in blocks)
        if isinstance(blocks[0][1], np.ndarray) and (ptr[-1] > max_entries or n_cols > max_cols):
            # Reuse row dictionaries across sort panels. Keep packed expression in RAM.
            blocks = list(blocks)
            remaining = budget
            for i, (offsets, words, aux, bits) in enumerate(blocks):
                if bits and aux.nbytes <= remaining:
                    remaining -= aux.nbytes
                    blocks[i] = offsets, words, _on_device(aux), bits
        while start < n_cols:
            if not pending:
                end = int(np.searchsorted(ptr, ptr[start] + max_entries, side="right") - 1)
                pending.append(min(start + max_cols, max(start + 1, end)))
            end = pending[-1]
            ranked = None
            with suppress(*recoverable):
                ranked = rank_records(blocks, start, end, context, options)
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
    if target is not None:
        rg = copy(rg)
        rg.group_sizes, rg.ireference, rg.comp_pts = rg.group_sizes[[target]], None, False
    rg.n_obs = n_obs
    budget = n_obs * width * np.dtype(np.float32).itemsize
    arrays, failed = _rank_columns(blocks, rg, options, budget, recover_oom=False)
    return _record_stats(arrays, rg) if arrays else None, failed


def _project_window(
    X, codes, edges, *, client, workers, concurrency, budget, on_host=False, selected=None, short_from=None
):
    from distributed import as_completed, wait  # type: ignore[import-not-found]

    columns = [[] for _ in range(len(edges) - 1)]
    retained = np.zeros(len(columns), np.int64)
    sources = list(dict.fromkeys(workers)) if on_host or isinstance(X._meta, cp.ndarray) else []

    # A speculative projection can give one physical owner multiple shards.
    if on_host:
        budget //= max(workers.count(w) for w in workers)
    remaining = np.full(len(columns), budget, np.int64) if on_host else None
    pack = partial(_pack_row, edges=edges, short_from=short_from)
    packed = X.map_blocks(pack, codes, chunks=(1, 1), meta=np.empty((0, 0), object))
    (packed,) = dask.optimize(packed)
    rows = range(X.numblocks[0]) if selected is None else selected
    active = min(len(rows), concurrency)
    sources = sources[:active]
    lanes = [iter(rows[i :: len(sources)]) for i in range(len(sources))] if sources else [iter(rows)]
    completed = as_completed(loop=client.loop, with_results=True)
    pending = {}
    previous = [[] for _ in lanes]
    wave = on_host and getattr(X._meta, "format", None) == "csr"

    def submit(slots):
        nonlocal remaining
        batch = []
        for i in slots:
            if (row := next(lanes[i], None)) is None:
                continue
            source = [sources[i]] if sources else None
            task = client.compute(packed[row, 0].to_delayed().item(), workers=source)
            batch.append((i, row, source, task))
        if wave:
            # Peer transfers must not overlap the full-width sparse read or log1p on any owner.
            wait([task for *_, task in batch])
        for i, row, source, task in batch:
            if on_host:
                remaining = client.submit(_reserve, task, remaining, workers=source)
            short = short_from is not None and row >= short_from
            parts, arrived, drained = [], [], []
            for j, owner in enumerate(workers[: len(columns) // 2 if short else len(columns)]):
                piece = client.submit(_piece, task, j, remaining, workers=source)
                remote = not source or owner != source[0]
                if remote:
                    piece = client.submit(identity, piece, workers=[owner], pure=False)
                if on_host:
                    if remote and not wave:
                        arrived.append(client.submit(bool, piece, workers=[owner]))
                    piece = client.submit(_host_part, piece, workers=[owner])
                    done = client.submit(bool, piece, workers=[owner])
                    (drained if remote and not wave else arrived).append(done)
                parts.append(piece)
            # Dense rows can start once remote transfers arrive, while their host copies finish.
            receipt = client.submit(_record_sizes, task, *previous[i], *arrived, workers=source)
            pending[receipt] = parts, i, previous[i], X.chunks[0][row]
            previous[i] = drained
            completed.add(receipt)

    submit(i % len(lanes) for i in range(min(active, len(lanes)) if on_host else active))
    observed = full_cells = full_rows = 0
    target_cells = sum(X.chunks[0][:short_from]) if short_from is not None else 0
    try:
        for receipt, sizes in completed:
            parts, lane, _, height = pending[receipt]
            if sizes is None:
                return None, 0
            retained[: len(sizes)] += sizes
            observed += 1
            if target_cells and height and len(sizes) == len(columns):
                full_cells += height
                full_rows += 1
                # Stop a speculative prefetch only when projected bytes exceed even the entire host budget.
                if full_rows >= 4 and retained[len(columns) // 2 :].max() / full_cells > 2 * budget / target_cells:
                    return [], 1
            if retained.max() > budget:
                break
            for column, part in zip(columns, parts, strict=False):
                column.append(part)
            del pending[receipt]
            if not wave or not pending:
                submit(range(len(lanes)) if wave else [lane])
    finally:
        # A failed receipt can finish before sibling copies. Drain their concrete futures before retrying.
        wait([*pending, *pending.values(), previous, columns if pending else ()])
    width = int(edges[-1] - edges[0])
    estimate = max(1, int(width * 0.9 * (budget / max(1, retained.max())) * observed / len(rows)))
    if retained.max() > budget:
        return [], min(max(1, width - 1), estimate)
    return columns, max(width, min(2 * width, estimate))


def rank_record_windows(rg, options, client, workers, budget, *, host_budget, fallback):
    window_budget = host_budget or budget
    X = rg.X
    lookahead = (
        (host_budget >= 12 * 2**30 if host_budget else budget >= 16 * 2**30)
        and X.numblocks[0] >= 4
        and X.shape[1] >= (4 if host_budget else 2) * len(workers)
        and dask.config.get("rapids-singlecell.wilcoxon.batch-size", default=None) is None
    )
    per_worker = 7 if lookahead else 3
    shard_limit = X.shape[1]
    if isinstance(X._meta, cp.ndarray):
        max_rows = max(1, max(X.chunks[0]))
        shard_limit = _DENSE_CSC_MAX_ENTRIES // max_rows
        row_bytes = max_rows * X.shape[1] * X.itemsize
        per_worker = min(per_worker, max(1, budget // max(1, 2 * row_bytes)))
    concurrency = min(sum(min(n, per_worker) for n in workers.values()), (X.numblocks[0] + 1) // 2)
    workers = list(workers)
    codes = da.from_array(rg.group_codes.astype(np.uint16)[:, None], chunks=(X.chunks[0], 1))
    project = partial(_project_window, X, codes, client=client, concurrency=concurrency, on_host=bool(host_budget))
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
        split = min((X.shape[1] + 3) // 4, max_width) if host_budget else max_width
        prefetch_stop = min(X.shape[1], split + len(workers) * shard_limit)
        reserve = host_budget // 2 if host_budget else 2 * budget // 3
        reread = rows[-max(1, len(rows) // 8) :] if host_budget else rows[::3]
        left = np.linspace(0, split, len(workers) + 1, dtype=int)
        right = np.linspace(split, prefetch_stop, len(workers) + 1, dtype=int)
        edges = np.r_[left, right[1:]]
        with suppress(MemoryError):
            if host_budget:
                saved, _ = project(edges, workers=workers * 2, budget=host_budget, short_from=reread[0])
                if saved:
                    width = split
                    first, saved = saved[: len(workers)], saved[len(workers) :]
            else:
                saved, _ = project(edges, workers=workers * 2, budget=reserve, selected=rows[rows % 3 != 0])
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
        try:
            if first:
                columns, next_width, first = first, max_width, None
            elif saved:
                with suppress(MemoryError):
                    columns, next_width = project(
                        edges, workers=workers, budget=window_budget - reserve, selected=reread
                    )
                if columns:
                    columns = [old + new for old, new in zip(saved[: len(columns)], columns, strict=True)]
                    saved = saved[len(columns) :]
                else:
                    saved = None
            if not columns:
                columns, next_width = project(edges, workers=workers, budget=window_budget)
            if columns == [] and stop - start > 1:
                if prefix is None:
                    prefix = _sample_gene_sizes(client, X, codes, concurrency)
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
                batches = client.gather(jobs, direct=True)
        except MemoryError:
            saved = first = None
            if stop - start > 1:
                width = (stop - start + 1) // 2
                continue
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

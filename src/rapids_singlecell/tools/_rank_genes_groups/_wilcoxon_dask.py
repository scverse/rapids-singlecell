"""Dask orchestration for exact out-of-core Wilcoxon rank-sum tests."""

from __future__ import annotations

import asyncio
import gc
from collections import Counter, deque
from contextlib import closing, contextmanager, suppress
from copy import copy
from functools import partial
from operator import methodcaller
from types import SimpleNamespace
from warnings import catch_warnings, filterwarnings, warn

import cupy as cp
import cupyx.scipy.sparse as cpsp
import dask
import dask.array as da
import numpy as np
import scipy.sparse as sp
import scverse_misc
from dask.local import identity

import rapids_singlecell as rsc
from rapids_singlecell._utils._multi_gpu import parse_device_ids

from . import _wilcoxon_records as _records
from ._utils import _canonicalize_sparse, _data_device
from ._wilcoxon import _run_wilcoxon_shard, _validate_wilcoxon_sparse_dtype
from ._wilcoxon_host import _csc_column_shard, _run_sharded_wilcoxon

_WORKER_POLL_SECONDS = 2
_DaskWilcoxonResult = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]
_HALF_INTEGER_LIMIT, _MAX_RECORD_GROUPS, _DENSE_CSC_MAX_ENTRIES = 2**52, 2**16 - 1, 2**31 - 1


def _free_gpu() -> None:
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()  # type: ignore[attr-defined]


def _reset_worker(dask_worker):
    _free_gpu()
    # A receive that failed mid-handshake leaves its connection out of step,
    # and Distributed would reuse it for the next transfer.
    dask_worker.rpc.collect()


def _stored_gpu_bytes(data):
    """Bytes of the GPU arrays a worker stores, such as persisted input."""
    # Dask-CUDA and Distributed spill buffers keep unspilled values here.
    # Reading through the outer mapping would load spilled blocks again.
    data = getattr(data, "device", None) or getattr(data, "fast", None) or data
    total = 0
    for value in list(data.values()):
        if cpsp.issparse(value):
            arrays = [getattr(value, name, None) for name in ("data", "indices", "indptr", "row", "col")]
        else:
            arrays = [value]
        total += sum(a.nbytes for a in arrays if isinstance(a, cp.ndarray))
    return total


def _worker_rank_memory(dask_worker, *, multi_gpu=False, shared=False):
    import psutil  # type: ignore[import-untyped]
    from distributed.comm import get_address_host
    from distributed.system import MEMORY_LIMIT

    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise RuntimeError(f"Cannot access CUDA on Dask worker {dask_worker.address}.") from exc
    if not count:
        raise RuntimeError(f"Wilcoxon requires a GPU on each Dask worker. No GPU on {dask_worker.address}.")
    current_only = multi_gpu is False or parse_device_ids(multi_gpu=multi_gpu) == [cp.cuda.Device().id]
    if shared and multi_gpu is not True and not current_only:
        raise ValueError("With multiple Dask workers, use one GPU per worker and configure devices on the cluster.")
    rmm = next((p for p in dask_worker.plugins.values() if type(p).__name__ == "RMMSetup"), None)
    pooled = getattr(rmm, "initial_pool_size", None) is not None or getattr(rmm, "async_alloc", False)
    pool = getattr(rmm, "maximum_pool_size", None) if pooled else None
    lim = dask_worker.memory_manager.memory_limit or MEMORY_LIMIT
    rem = max(0, lim // 2 - dask_worker.monitor.get_process_memory())
    host, avail = get_address_host(dask_worker.address), min(MEMORY_LIMIT, psutil.virtual_memory().available)
    # MIG instances share a PCI bus ID, but have independent memory budgets.
    gpu = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["uuid"]
    # Free device memory excludes unused space in the worker's pool. Subtract
    # stored blocks from the capacity instead, but always leave some budget.
    total, stored = cp.cuda.runtime.memGetInfo()[1], _stored_gpu_bytes(dask_worker.data)
    total, pool = (None if cap is None else max(cap - stored, cap // 8) for cap in (total, pool))
    memory = total, pool, host, min(lim // 4, rem), avail, gpu
    return memory, current_only


def _rank_budgets(memory, input_bytes):
    from dask.utils import parse_bytes

    hosts = Counter(h for _, _, h, _, _, _ in memory)
    gpus = Counter((h, gpu) for _, _, h, _, _, gpu in memory)
    shares = [(total // gpus[h, gpu], cap) for total, cap, h, _, _, gpu in memory]
    lim = min(total for total, _ in shares) // 4
    pool = min(total if cap is None else min(total, cap) for total, cap in shares)
    cfg = dask.config.get("rapids-singlecell.wilcoxon.batch-size", default=None)
    default = min(lim, 3 * pool // 10)
    if (bs := default if cfg is None else parse_bytes(cfg)) <= 0:
        raise ValueError("Wilcoxon batch-size must be positive.")
    tgt, host = min(lim, pool, bs), min(min(w, a // (4 * hosts[h])) for _, _, h, w, a, _ in memory)
    stage = host >= (2 if default < lim else 4) * tgt and input_bytes > tgt * len(memory)
    return tgt, host if stage else 0, pool


def _rank_dask_batch(rows, template, fmt, options, *, rejected: bool = False):
    from dask.array.dispatch import concatenate_lookup

    rg = copy(template)
    gpu = next((r for r in rows if isinstance(r, cp.ndarray) or cpsp.issparse(r)), None)
    with _data_device(gpu):
        if gpu is not None and any(isinstance(r, np.ndarray) or sp.issparse(r) for r in rows):
            rows = [rsc.get.X_to_GPU(_sliceable_block(r, fmt)) for r in rows]
        first = rows[0]
        # A mixed array can have dense metadata even when later blocks are sparse.
        fmt = fmt or next((r.format for r in rows if hasattr(r, "format")), None)
        if fmt is not None:
            # Rechunking may produce COO, which the large-group path cannot slice.
            if fmt == "coo":
                fmt = "csr"
            sparse = cpsp if gpu is not None else sp
            matrix = sparse.csc_matrix if fmt == "csc" else sparse.csr_matrix
            rows = [r.asformat(fmt) if hasattr(r, "asformat") else matrix(r) for r in rows]
            first = rows[0]
        large = len(rg.group_codes) * rg.group_sizes > _HALF_INTEGER_LIMIT
        if rg.ireference is not None:
            large[rg.ireference] = False
        bulk = not rejected and len(rg.group_codes) < 2**31 and len(large) <= _MAX_RECORD_GROUPS
        if bulk and first.dtype == np.float32 and first.shape[1] and large.any():
            exact, failed = _records.rank_large_groups(rows, rg, options)
            if exact is not None:
                if failed.any():
                    miss = _rank_dask_batch([r[:, failed] for r in rows], template, fmt, options, rejected=True)
                    for k, v in miss.items():
                        exact[k][:, failed] = v
                return exact
            rejected = True
        join = concatenate_lookup.dispatch(cpsp.spmatrix if cpsp.issparse(first) else type(first))
        X = first if len(rows) == 1 else join(rows, axis=0)
        if fmt is not None:
            _validate_wilcoxon_sparse_dtype(X := X.asformat(fmt))
            X = X if X.has_canonical_format else _canonicalize_sparse(X.copy())
        rg.X = X
        res = _run_sharded_wilcoxon(rg, **options, shard_runner=_run_wilcoxon_shard)
        assert res is not None
        groups, scores, pvals, lfc = res
        stats = {"scores": cp.asnumpy(scores), "pvals": cp.asnumpy(pvals)}
        stats["logfoldchanges"] = rg._logfoldchanges(groups) if lfc is None else cp.asnumpy(lfc)
        del X, rg.X, scores, pvals, lfc
        if first.shape[1] and (not rejected or rg.ireference is not None):
            for pos in np.flatnonzero(large[groups]):
                pair, failed = _records.rank_large_groups(rows, rg, options, target=groups[pos])
                if pair is not None:
                    for field in ("scores", "pvals"):
                        stats[field][pos, ~failed] = pair[field][0, ~failed]
        return stats | {k: v for k in ("pts", "pts_rest") if (v := getattr(rg, k)) is not None}


def _share_array_data(X, client, *, owned=None):
    """Send in-memory array literals once. Keep file-backed sources and transforms lazy."""
    from dask.delayed import Delayed
    from dask.highlevelgraph import HighLevelGraph, MaterializedLayer

    graph = X.__dask_graph__()
    sources = {}
    for name, layer in graph.layers.items():
        if isinstance(layer, MaterializedLayer):
            for key, value in layer.items():
                if (
                    type(value) is np.ndarray
                    # from_array copies memmaps into RAM but keeps their subclass.
                    or (isinstance(value, np.memmap) and value.flags.owndata)
                    or isinstance(value, cp.ndarray)
                    or sp.issparse(value)
                    or cpsp.issparse(value)
                ):
                    sources[key] = name
    if not sources:
        return X

    # A sliced from_array can still contain all the original NumPy chunks.
    needed = graph.cull(X.__dask_keys__()).get_all_external_keys()
    tasks = [Delayed(k, {k: graph.layers[name][k]}) for k, name in sources.items() if k in needed]
    # Keep Dask's keys and submit through the same stream as releases from an
    # earlier rank. An out-of-band scatter can race those releases.
    layers = graph.layers.copy()
    futures = client.compute(tasks, optimize_graph=False)
    if owned is not None:
        owned.extend(futures)
    for task, future in zip(tasks, futures, strict=True):
        name = sources[task.key]
        if layers[name] is graph.layers[name]:
            layers[name] = copy(layers[name])
            layers[name].mapping = dict(layers[name])
        layers[name].mapping[task.key] = future
    return da.Array(HighLevelGraph(layers, graph.dependencies), X.name, chunks=X.chunks, meta=X._meta, dtype=X.dtype)


def _lost_workers(missing):
    return RuntimeError(f"Wilcoxon lost Dask workers {sorted(missing)}. Retry on the updated cluster.")


def _scheduler_workers(client):
    # Periodic refreshes can overwrite scheduler_info()'s cache with a
    # truncated worker list, even when the caller requests all workers.
    return client.sync(client.scheduler.identity, n_workers=-1)["workers"]


def _live_workers(client, workers):
    """Keep the original order and budgets when an adaptive cluster shrinks."""
    # nthreads() includes retiring workers that can no longer accept tasks.
    # A paused worker can resume within the grace period in _checked.
    info = _scheduler_workers(client)
    available = [w for w in workers if w in info and info[w]["status"] in {"running", "paused"}]
    if not available:
        raise _lost_workers(workers)
    return available


def _free_worker_memory(client, workers):
    """Collect GPU buffers held by traceback cycles before retrying a window."""
    # Avoid waiting for a connection timeout on a departed worker.
    live = _live_workers(client, workers)
    with suppress(OSError):
        client.run(_reset_worker, workers=live, on_error="ignore")
    return live


async def _check_dependencies(client, info, futures):
    """Return the workers that `futures` still wait for, including departed ones."""
    from distributed import futures_of

    def failed_transfers(dask_worker):
        return {
            task.key: dep.exception_text
            for task in dask_worker.state.waiting
            for dep in task.waiting_for_data
            if dep.state == "error"
        }

    def unfinished(keys, failed, dask_scheduler):
        # A receipt can be several tasks downstream of the blocked one.
        pending = [dask_scheduler.tasks[k] for k in keys if k in dask_scheduler.tasks]
        seen, errors, owners, lost = set(), [], set(), set()
        while pending:
            task = pending.pop()
            if task in seen:
                continue
            seen.add(task)
            if task.key in failed:
                errors.append(failed[task.key])
            if task.processing_on is not None:
                owners.add(task.processing_on.address)
            elif task.state == "no-worker" and task.worker_restrictions:
                lost.update(task.worker_restrictions)
            pending.extend(task.waiting_on or ())
        return errors, owners, lost

    # Keep direct GPU transfers on healthy workers. Inspect only workers
    # reporting both a failed task and a task waiting for data.
    suspects = []
    for w, worker in info.items():
        counts = worker.get("metrics", {}).get("task_counts", {})
        if counts.get("error") and counts.get("waiting"):
            suspects.append(w)
    failed = {}
    if suspects:
        # Distributed leaves these tasks waiting forever (dask/distributed#6705).
        reports = await client.run(failed_transfers, workers=suspects, on_error="ignore")
        failed = {k: msg for report in reports.values() for k, msg in report.items()}
    keys = [f.key for f in futures_of(list(futures))]
    errors, owners, lost = await client.run_on_scheduler(unfinished, keys, failed)
    if errors:
        # Pieces are plain arrays, so receiving one fails for lack of memory.
        # A later transfer on the same connection can report another error.
        raise MemoryError(f"Wilcoxon worker transfer failed. Check worker memory and chunk size. {errors[0]}")
    return owners.intersection(info) | lost


def _checked(client, workers, operation, futures):
    """Stop waiting for pinned tasks if their worker leaves, without timing out healthy ranks."""
    from distributed import as_completed, wait

    async def fetch():
        if isinstance(operation, as_completed):
            # with_results=True fetches in a background callback. A failed
            # transfer there leaves the completion queue empty indefinitely.
            job = await anext(operation)
            (result,) = await client.gather([job])
            return job, result
        return await operation(futures)

    async def run():
        with client.as_current():
            task = asyncio.create_task(fetch())
        stalled, last_seen = Counter(), {}
        try:
            while not task.done():
                done, _ = await asyncio.wait({task}, timeout=_WORKER_POLL_SECONDS)
                if done:
                    break
                info = (await client.scheduler.identity(n_workers=-1))["workers"]
                # Only unfinished, pinned tasks depend on a particular worker.
                # Adaptive clusters can retire idle workers during a long rank.
                pinned = set(workers() if callable(workers) else workers)
                if not pinned and not any(w["status"] == "running" for w in info.values()):
                    if not info:
                        raise RuntimeError("Wilcoxon lost Dask workers. Retry on the updated cluster.")
                    pinned = set(info)
                # Unpinned work can also be queued on a worker that has paused.
                pinned |= await _check_dependencies(client, info, futures)
                inactive = {
                    w: info[w]["status"]
                    for w in pinned
                    if w in info
                    and info[w]["status"] != "running"
                    and not info[w].get("metrics", {}).get("task_counts", {}).get("executing")
                }
                # Spilling to disk can block a paused worker's heartbeat. Count
                # fresh reports of inactivity, even when we poll more often.
                seen = {w: info[w].get("last_seen") for w in inactive}
                stalled = Counter({w: stalled[w] + (t is None or t != last_seen.get(w)) for w, t in seen.items()})
                last_seen = seen
                missing = pinned.difference(info)
                stuck = {w: inactive[w] for w, n in stalled.items() if n >= 5}
                if missing or stuck:
                    # A drain can include intermediate pieces. Cancelling them recursively
                    # cancels unreferenced dependents and can disconnect the client.
                    if operation is not wait:
                        await client.cancel(list(futures), force=False)
                        with suppress(Exception, asyncio.CancelledError):
                            await asyncio.wait_for(task, timeout=1)
                    if missing:
                        raise _lost_workers(missing)
                    hint = "Check worker memory." if "paused" in stuck.values() else "Retry on the updated cluster."
                    raise RuntimeError(f"Wilcoxon stalled on Dask workers {stuck}. {hint}")
            return task.result()
        finally:
            task.cancel()

    with _records._translate_oom():
        return client.sync(run)


def _gather(client, workers, jobs):
    """Finish sibling tasks before reusing a failed batch's memory."""
    from distributed import wait

    def pinned():
        return [w for w, job in zip(workers, jobs, strict=False) if w and not job.done()]

    try:
        return _checked(client, pinned, client.gather, jobs)
    except MemoryError:
        if any(job.status == "pending" for job in jobs):
            _checked(client, pinned, wait, jobs)
        raise


def _rank_on_workers(client, workers, rank, parts, *args):
    """Keep one rank per GPU even when a worker retires during projection."""
    original = list(workers)
    pending = dict(enumerate(parts))
    results = [None] * len(parts)
    while pending:
        live = _live_workers(client, original)
        # Keep each surviving shard local. Only displaced shards need a new GPU.
        assigned = {original[i]: i for i in pending if original[i] in live}
        displaced = [i for i in pending if original[i] not in assigned]
        if displaced:
            if rank is _records._rank_columns:
                # Packed pieces are pinned. A graceful retirement moves them,
                # but after abrupt loss they can never be recomputed elsewhere.
                holders = client.who_has([p for i in displaced for p in pending[i]])
                missing = [original[i] for i in displaced if any(not holders.get(p.key) for p in pending[i])]
                if missing:
                    raise _lost_workers(missing)
            spare = [w for w in live if w not in assigned]
            assigned.update(zip(spare, displaced, strict=False))
        jobs = []
        try:
            for w, i in assigned.items():
                jobs.append(client.submit(rank, pending.pop(i), *args, workers=[w], pure=False))
            for i, batch in zip(assigned.values(), _gather(client, assigned, jobs), strict=True):
                results[i] = batch
        finally:
            for job in jobs:
                job.release()
    return results


def _rank_gene_chunk(block, template, fmt, options):
    """Retry a full-height block in place without rereading its source."""
    n_genes = width = block.shape[1]
    start, results = 0, []
    while start < n_genes or not results:
        stop = min(start + width, n_genes)
        try:
            with _records._translate_oom():
                if getattr(block, "format", None) == "coo" and width < n_genes:
                    block = block.asformat(fmt or "csc")
                # Cut from the original block. CuPy copies sparse slices, so
                # splitting a slice again would keep every parent in memory.
                if stop - start == n_genes:
                    part = block
                elif getattr(block, "format", None) == "csc":
                    with _data_device(block):
                        part = _csc_column_shard(block, start, stop)
                else:
                    part = block[:, start:stop]
                results.append(_rank_dask_batch([part], template, fmt, options))
            start = stop
        except MemoryError:
            if stop - start <= 1:
                raise
            width = (stop - start) // 2
        else:
            continue
        part = None
        _free_gpu()
    return {k: np.concatenate([batch[k] for batch in results], axis=1) for k in results[0]}


def _rank_dask_gene_chunks(X, template, fmt, options, *, client, workers, compute_kw):
    starts = np.cumsum((0, *X.chunks[1][:-1]))
    tasks = X.to_delayed()[0]
    items = [(int(starts[j]), t) for j, t in enumerate(tasks) if X.chunks[1][j]]
    if not workers:
        yield from ((c, _rank_gene_chunk(t.compute(**compute_kw), template, fmt, options)) for c, t in items)
        return
    from distributed import as_completed, wait

    done, pending, deferred = as_completed(loop=client.loop), {}, []
    locations = _block_locations(client, X, workers)
    remaining = dict(enumerate(items))
    local = {w: [] for w in workers}
    for i, (_, task) in reversed(remaining.items()):
        for w in locations.get(task.key, ()):
            local[w].append(i)

    def submit(item, w):
        # Keep each full-height read on the GPU that will rank it.
        part = _submit_block(client, dask.optimize(item[1])[0], w)
        job = client.submit(_rank_gene_chunk, part, template, fmt, options, workers=[w], pure=False)
        pending[job] = (item, w, part)
        done.add(job)

    def push(w):
        if remaining:
            while local[w] and local[w][-1] not in remaining:
                local[w].pop()
            submit(remaining.pop(local[w].pop() if local[w] else next(iter(remaining))), w)

    def pinned():
        return [w for job, (_, w, _) in pending.items() if not job.done()]

    try:
        for w in _live_workers(client, workers):
            push(w)
        while pending:
            try:
                job, batch = _checked(client, pinned, done, pending)
            except MemoryError:
                # A read can run beside another rank. Finish the healthy
                # chunks, then give each failed one the whole GPU.
                _checked(client, pinned, wait, pending)
                failed = [job for job in pending if job.status == "error"]
                if not failed or not all(isinstance(job.exception(), MemoryError) for job in failed):
                    raise
                idle = []
                for job in failed:
                    item, w, part = pending.pop(job)
                    deferred.append(item)
                    idle.append(w)
                    _release(client, job, part)
                done.clear()
                done = as_completed(pending, loop=client.loop)
                failed = job = part = None
                live = _free_worker_memory(client, workers)
                for w in [w for w in idle if w in live] or live[: not pending]:
                    push(w)
                continue
            (col_start, _), w, part = pending.pop(job)
            part.release()
            job.release()
            yield col_start, batch
            if remaining:
                # A retired worker can have handed off its completed result.
                if w not in (live := _live_workers(client, workers)):
                    if pending:
                        continue
                    w = live[0]
                push(w)
        for item in deferred:
            submit(item, _free_worker_memory(client, workers)[0])
            job, batch = _checked(client, pinned, done, pending)
            _release(client, job, pending.pop(job)[2])
            yield item[0], batch
    finally:
        for job, (_, _, part) in pending.items():
            job.release()
            part.release()
        done.clear()


def _compressed_format(meta):
    fmt = getattr(meta, "format", None)
    return fmt if fmt in ("csr", "csc") else None


def _sliceable_block(block, fmt):
    # Older rechunks can leave actual COO blocks under compressed metadata.
    return block.asformat(fmt or "csr") if getattr(block, "format", None) == "coo" else block


def _rank_dask_window(window, width, template, options, *, client, workers, compute_kw):
    parts = window.rechunk({1: width}, method="tasks").map_blocks(methodcaller("copy"), meta=window._meta)
    fmt, tasks = _compressed_format(window._meta), parts.to_delayed()
    if not workers:
        return [_rank_dask_batch([t.compute(**compute_kw) for t in tasks[:, 0]], template, fmt, options)]
    from distributed import wait

    lim, proj_all = min(len(workers), (len(tasks) + 1) // 2), []
    result = None
    try:
        for s in range(0, len(tasks), lim):
            wave = tasks[s : s + lim]
            proj_all.extend(proj := client.compute(list(dask.optimize(*wave.ravel()))))
            _checked(client, (), wait, proj)
            if any(f.status == "error" for f in proj):
                _checked(client, (), client.gather, proj)
            wave.flat = proj
        result = _rank_on_workers(client, workers, _rank_dask_batch, tasks.T.tolist(), template, fmt, options)
        return result
    finally:
        # A narrower retry reuses block-read keys. Flush failed projections
        # first so the scheduler cannot return the cached error.
        _release(client, proj_all, sync=result is None)


def _pack_row(x, codes, *, edges):
    blk = np.empty((1, 1), dtype=object)
    with _data_device(x):
        blk[0, 0] = _records.pack_records(x, codes[:, 0], edges)
    return blk


def _selected_rows(x, keep):
    with _data_device(x):
        return _sliceable_block(x, None)[keep[:, 0], :]


def _reserve(parts, prev):
    sz = None if parts is None else [sum(a.nbytes for a in p[:3]) for p in parts]
    rem = None if prev is None else prev[1].copy()
    if rem is not None and sz is not None:
        rem[: len(sz)] -= sz
    return sz, rem


def _expand_res(prev, half, add):
    rem = prev[1][:half].copy()
    rem += add
    return prev[0], rem


def _piece(parts, index, res, half=0):
    # A row already in flight can outlive the decision to discard the right
    # half. Keep its left pieces if they fit their own reservation.
    rem = res[1]
    if rem is not None and index < half:
        rem = rem[:half]
    return parts[index] if parts is not None and (rem is None or rem.min() >= 0) else None


def _receipt(res, *_drained):
    return res


def _gene_bytes(x, labels):
    with _data_device(x):
        if isinstance(x, np.ndarray) or sp.issparse(x):
            x = rsc.get.X_to_GPU(_sliceable_block(x, None))
        if isinstance(x, cp.ndarray):
            return cp.count_nonzero(x, axis=0).get()[None, :] * 6
        if not x.nnz:
            return np.zeros((1, x.shape[1]), np.int64)
        rb = 4 if _records.range_base(x.data, max(1, int(labels.max(initial=0)).bit_length())) is not None else 6
        if x.format == "csc":
            return np.diff(x.indptr.get().astype(np.int64, copy=False))[None, :] * rb
        columns = x.col if x.format == "coo" else x.indices
        return cp.bincount(columns, minlength=x.shape[1]).get()[None, :] * rb


def _block_locations(client, X, workers):
    """Map each block of X to the workers that store at least 3/4 of its persisted input."""
    from graphlib import TopologicalSorter

    from distributed import futures_of, wait

    # A block has no owner until it is computed. Every rank needs them all.
    if stored := futures_of(X):
        _checked(client, (), wait, stored)
    # Adaptive clusters can add owners after we captured the workers monitored by _checked.
    active = set(workers)
    persisted = {key: owners for key, owners in client.who_has(X).items() if isinstance(key, tuple) and owners}
    if any(key[0] == X.name for key in persisted):
        return {k: [w for w in owners if w in active] for k, owners in persisted.items() if k[0] == X.name}
    if not persisted:
        return {}

    # Follow persisted bytes through transforms, masks and shuffles.
    sizes = client.nbytes(list(persisted), summary=False)
    held = {key: (sizes[key], dict.fromkeys(owners, sizes[key])) for key, owners in persisted.items()}
    # A persisted key can alias itself in the graph.
    graph = {k: () if k in held else deps for k, deps in X.dask.get_all_dependencies().items()}
    for key in TopologicalSorter(graph).static_order():
        if key not in held and (inputs := [held[dep] for dep in graph.get(key, ()) if dep in held]):
            stored = Counter()
            for _, share in inputs:
                stored.update(share)
            held[key] = sum(size for size, _ in inputs), stored
    locations = {}
    for i, j in np.ndindex(X.numblocks):
        size, share = held.get(key := (X.name, i, j), (0, {}))
        # Small inputs shared by many blocks, such as gene means, say nothing
        # about where a block should run. Sparse blocks can be far below dense size.
        if size * 200 < X.chunks[0][i] * X.chunks[1][j] * X.itemsize:
            continue
        if owners := [w for w, n in share.items() if w in active and n >= 0.75 * size]:
            locations[key] = owners
    return locations


def _row_tasks(blocks):
    """Optimize all row blocks once, then submit only each row's dependencies."""
    from dask.delayed import Delayed
    from dask.optimization import cull

    # Reoptimizing each slice scans the whole graph and can give shared keys
    # different dependencies between sampling and packing.
    blocks = dask.optimize(blocks)[0]
    graph, name = blocks.__dask_graph__().to_dict(), blocks.name

    def row(i):
        key = (name, int(i), 0)
        return Delayed(key, cull(graph, key)[0])

    return row


def _submit_block(client, block, worker, *, pack=False):
    from dask.core import iskey

    result = block[0, 0] if pack else block
    if not worker:
        return client.compute(result)
    # Pin only the requested block, following tuple and Alias links to the
    # read or pack task. Persisted blocks can have an empty graph.
    keys, key = {result.key, block.key}, block.key
    while key in block.dask:
        task = block.dask[key]
        key = getattr(task, "target", task)
        if not iskey(key) or key in keys:
            break
        keys.add(key)
    with dask.annotate(workers=lambda k: [worker] if k in keys else []):
        return client.compute(result, optimize_graph=False)


def _sample_gene_sizes(client, X, codes, concurrency, *, workers=None):
    hs, ne = np.asarray(X.chunks[0]), np.flatnonzero(X.chunks[0])
    smp = ne[(2 * np.arange(n := min(len(ne), concurrency)) + 1) * len(ne) // (2 * n)]
    blk = X.map_blocks(_gene_bytes, codes, chunks=(1, X.chunks[1]), meta=np.empty((0, 0), np.int64))
    row_task = _row_tasks(blk)
    workers = _live_workers(client, workers) if workers else None
    width, tot = len(workers) if workers else concurrency, 0
    locations = _block_locations(client, X, workers) if workers else {}
    for i in range(0, n, width):
        futs, pinned = [], []
        try:
            for r in smp[i : i + width]:
                src = locations.get((X.name, r, 0))
                pinned.append(src[0] if src else None)
                futs.append(_submit_block(client, row_task(r), pinned[-1]))
            tot = tot + sum(_gather(client, pinned, futs))
        finally:
            _release(client, futs, sync=False)
    return np.r_[0.0, np.cumsum(tot * (X.shape[0] / hs[smp].sum()) + 4 * len(hs))]


def _release(client, *items, sync: bool = True) -> None:
    from distributed import Future

    futs, stack = [], list(items)
    while stack:
        if isinstance(it := stack.pop(), Future):
            futs.append(it)
        elif isinstance(it, (list, tuple)):
            stack.extend(it)
    for f in futs:
        f.release()
    if futs and sync:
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
    pool_bytes=0,
    on_host=False,
    state=None,
    early_abort=False,
    locations=None,
    pack_limits=None,
):
    from distributed import as_completed, wait

    cols, retained = [[] for _ in range(len(edges) - 1)], np.zeros(len(edges) - 1, np.int64)
    full_b = budget
    budget = full_b // max(workers.count(w) for w in workers) if on_host else full_b
    extra = full_b - budget
    res = (None, np.full(len(cols), budget, np.int64)) if on_host else None
    res_lane = None
    blk = X.map_blocks(partial(_pack_row, edges=edges), codes, chunks=(1, 1), meta=np.empty((0, 0), object))
    # Selecting groups can leave row blocks without cells. Don't read those.
    packed, rows = _row_tasks(blk), np.flatnonzero(X.chunks[0]).tolist() or range(X.numblocks[0])
    active = min(len(rows), concurrency)
    # Keep persisted rows local. Assign lazy reads to a free pack slot so
    # one GPU cannot consume the entire cluster's allocation for packing.
    lanes, unread = {w: deque() for w in workers}, deque()
    for r in rows:
        src = [w for w in (locations or {}).get((X.name, r, 0), ()) if w in lanes]
        if src:
            lanes[min(src, key=lambda w: len(lanes[w]))].append(r)
        else:
            unread.append(r)
    busy = Counter()
    done, pending, prev = as_completed(loop=client.loop), {}, {w: [] for w in lanes}
    is_hsp, st = on_host and getattr(X._meta, "format", None) in ("csr", "csc"), ({} if state is None else state)
    wave_mode = drain_host = bool(st.get("wave")) and is_hsp
    pool_b = pool_bytes if is_hsp else 0
    ea_rows = max(4, 2 * len(lanes))
    split = on_host and early_abort and len(cols) == 2 * len(lanes)
    half, drop, packed_l = len(cols) // 2, False, None
    in_flight = (
        min(active, len(lanes))
        if (wave_mode or (is_hsp and pool_bytes))
        else (min(active, ea_rows) if early_abort else active)
    )
    st["peak"] = max(st.get("peak", 0), in_flight)

    def pinned():
        # A finished pack can retire once its successor has consumed the
        # host reservation. During a wave, busy also covers rows without receipts.
        owners = set(workers[: len(cols)])
        owners.update(w for w, count in busy.items() if count)
        for *_, dependency in pending.values():
            if dependency is not None and not dependency[1].done():
                owners.add(dependency[0])
        return owners

    # An interrupt before registering the receipt must release the unfinished
    # batch as well, even when the caller keeps the exception traceback.
    submitting = []

    def send(*args, **kwargs):
        future = client.submit(*args, **kwargs)
        submitting.append(future)
        return future

    def place(piece, lane, owner):
        # Stage on the sender so a host-bound piece never needs GPU memory
        # on the receiving worker during deserialization.
        if on_host:
            piece = send(_records._host_part, piece, workers=[lane])
        if lane != owner:
            piece = send(identity, piece, workers=[owner], pure=False)
        return piece

    def submit():
        nonlocal res, res_lane
        batch, src_p = [], packed_l if drop else packed
        submitting.append(batch)
        per_worker = (in_flight + len(lanes) - 1) // len(lanes)
        for slot in range(per_worker):
            for w, local in lanes.items():
                if len(batch) + len(pending) >= in_flight:
                    break
                if busy[w] > slot or (pack_limits and slot >= pack_limits[w]):
                    continue
                if queue := local or unread:
                    r = queue.popleft()
                    batch.append((w, r, _submit_block(client, src_p(r), w, pack=True)))
                    busy[w] += 1
        if wave_mode and batch:
            _checked(client, pinned, wait, [t for _, _, t in batch])
        for w, r, task in batch:
            row_res = send(_reserve, task, res if on_host else None, workers=[w])
            dependency = (res_lane, row_res) if res_lane is not None and res_lane != w else None
            if on_host:
                res, res_lane = row_res, w
            parts, arrived, drained = [], [], []
            for j, owner in enumerate(workers[: half if drop else len(cols)]):
                piece = send(_piece, task, j, row_res, half if split else 0, workers=[w])
                piece = place(piece, w, owner)
                if w != owner or drain_host:
                    arrived.append(send(bool, piece, workers=[owner]))
                elif on_host:
                    drained.append(send(bool, piece, workers=[owner]))
                parts.append(piece)
            rec = send(_receipt, row_res, *prev[w], *arrived, workers=[w])
            # Keep the packed row until its initial split reservation is accepted.
            packed_row = task if split and not drop else None
            pending[rec] = (parts, w, prev[w], X.chunks[0][r], packed_row, dependency)
            prev[w] = drained
            done.add(rec)
        submitting.clear()

    obs = obs_cells = tot_full = 0
    pk_full = st.get("full", 0)
    ovf = interrupted = False
    drain = True
    try:
        submit()
        while pending:
            rec, (sizes, remaining) = _checked(client, pinned, done, pending)
            parts, lane, markers, height, packed_row, _ = pending[rec]
            if sizes is None:
                return None, 0
            sz = sizes[:half] if drop else sizes
            retained[: len(sz)] += sz
            obs += 1
            obs_cells += height
            over = remaining is not None and remaining.min() < 0
            if early_abort and not drop and (obs >= ea_rows or over) and obs_cells:
                p_max = retained.max() * (X.shape[0] / obs_cells)
                if (
                    split
                    and (over or p_max > 1.05 * budget)
                    and retained[:half].max() * (X.shape[0] / obs_cells) <= 1.15 * full_b
                ):
                    drop, budget = True, full_b
                    # Keep no references to packed rows in a retained traceback.
                    _release(client, cols[half:], [row[0][half:] for row in pending.values()])
                    cols[half:], retained[half:] = [[] for _ in range(len(cols) - half)], 0
                    for ps in (row[0] for row in pending.values()):
                        del ps[half:]
                    res = client.submit(_expand_res, res, half, extra)
                    p_l = X.map_blocks(
                        partial(_pack_row, edges=edges[: half + 1]), codes, chunks=(1, 1), meta=np.empty((0, 0), object)
                    )
                    packed_l = _row_tasks(p_l)
                elif obs >= max(8, ea_rows) and p_max > 1.30 * budget:
                    ovf = True
                    break
            if over:
                # Already submitted rows used the smaller reservation. Replay
                # only left transfers withheld by _piece, without rereading X.
                left = remaining[:half]
                if not drop or packed_row is None or left.min() < -extra:
                    ovf = True
                    break
                if left.min() < 0:
                    _release(client, parts, sync=False)
                    expanded = (None, left + extra)
                    for j, owner in enumerate(workers[:half]):
                        piece = send(_piece, packed_row, j, expanded, workers=[lane])
                        parts[j] = place(piece, lane, owner)
                        del piece
                    submitting.clear()
                    _checked(client, pinned, wait, parts)
            if early_abort and obs == ea_rows and not (wave_mode or (is_hsp and pool_bytes)):
                in_flight = active
                st["peak"] = max(st.get("peak", 0), in_flight)
            if pool_b and (cpk := sum(sizes)) and not wave_mode:
                span = max(1, int(edges[len(sizes)] - edges[0]))
                full = int(cpk * (X.shape[1] / span))
                tot_full, pk_full = tot_full + full, max(pk_full, full)
                est = max(tot_full // obs, int(0.75 * pk_full))
                per_c = 2 * est + int(est * (span / X.shape[1]))
                wave_mode, drain_host = per_c > int(0.75 * pool_b), per_c > int(0.70 * pool_b)
                if drain_host:
                    in_flight = min(active, len(lanes))
                elif obs >= len(lanes):
                    usable = max(1, int(0.90 * pool_b) - min(pool_b // 4, 2 * est))
                    in_flight = min(active, max(1, usable // max(1, per_c)) * len(lanes))
                st["peak"], st["wave"], st["full"] = max(st.get("peak", 0), in_flight), wave_mode, pk_full
            if retained[: half if drop else len(cols)].max() > budget:
                break
            for col, part in zip(cols, parts, strict=False):
                col.append(part)
            del pending[rec], rec, markers, packed_row
            busy[lane] -= 1
            if not wave_mode or not pending:
                submit()
    except BaseException as exc:
        # A retry must wait for the other rows to finish using the current window's memory.
        interrupted, drain = True, isinstance(exc, MemoryError)
        raise
    finally:
        discard = [*pending, *pending.values(), *prev.values(), *submitting]
        done.clear()
        try:
            if drain:
                _checked(client, pinned, wait, [discard, cols] if pending or interrupted else discard)
        except BaseException:
            # The last host transfer can fail even after every row was accepted.
            # A retry reuses these keys, so flush them after a memory error.
            _release(client, discard, cols, res, sync=drain)
            raise
        if pending or interrupted:
            _release(client, discard, cols, res, sync=drain)
    if drop:
        cols, retained, w = cols[:half], retained[:half], int(edges[half] - edges[0])
    else:
        w = int(edges[-1] - edges[0])
    frac = obs_cells / X.shape[0] if obs_cells and X.shape[0] else obs / len(rows)
    est = max(1, int(w * 0.9 * (budget / max(1, retained.max())) * frac))
    return ([], min(max(1, w - 1), est)) if (ovf or retained.max() > budget) else (cols, max(w, min(2 * w, est)))


def rank_record_windows(rg, options, client, workers, budget, *, host_budget, pool_bytes, fallback):
    """Rank row-chunked GPU Dask inputs in memory-bounded gene windows."""
    X, shard_lim = rg.X, rg.X.shape[1]
    no_cfg = dask.config.get("rapids-singlecell.wilcoxon.batch-size", default=None) is None
    win_bud = host_budget or (min(int(0.55 * pool_bytes), 2 * budget) if no_cfg and budget >= 16 * 2**30 else budget)
    per_w = 4 if host_budget else (7 if budget >= 16 * 2**30 and no_cfg else 3)
    if isinstance(X._meta, cp.ndarray):
        max_r = max(1, max(X.chunks[0]))
        shard_lim = _DENSE_CSC_MAX_ENTRIES // max_r
        avail = max(1, int(0.85 * pool_bytes) - min(2_000_000_000, pool_bytes // 5)) if host_budget else budget
        per_w = min(per_w, max(1, avail // max(1, 3 * max_r * X.shape[1] * X.itemsize)))
    limits = {w: min(n, per_w) for w, n in workers.items()}
    conc = max_conc = min(sum(limits.values()), (X.numblocks[0] + 1) // 2)
    wlist, wave = list(workers), False
    can_wave = bool(host_budget) and getattr(X._meta, "format", None) in ("csr", "csc")
    locations = _block_locations(client, X, workers)
    labels = rg.group_codes
    if rg.ireference is not None and rg.group_sizes.sum() < len(labels):
        # A named reference excludes omitted groups. Filter within each block
        # so selecting cells doesn't combine row chunks or move persisted data.
        keep = labels < len(rg.group_sizes)
        mask = da.from_array(keep[:, None], chunks=(X.chunks[0], 1))
        heights = tuple(np.count_nonzero(m) for m in np.split(keep, np.cumsum(X.chunks[0][:-1])))
        X = X.map_blocks(_selected_rows, mask, chunks=(heights, X.chunks[1]), meta=X._meta)
        locations = {(X.name, i, j): owners for (_, i, j), owners in locations.items()}
        labels = labels[keep]
    codes = da.from_array(labels.astype(np.uint16)[:, None], chunks=(X.chunks[0], 1))
    proj = partial(
        _project_window,
        X,
        codes,
        client=client,
        pool_bytes=pool_bytes,
        on_host=bool(host_budget),
        locations=locations,
        pack_limits=limits,
    )
    flds = ("group_sizes", "ireference", "mean_in_log_space", "_log1p_base", "comp_pts")
    ctx = SimpleNamespace(n_obs=X.shape[0], **{k: getattr(rg, k) for k in flds})
    start, prefix, cap, saved = 0, None, 0.93 * win_bud, None
    full_w = min(X.shape[1], len(wlist) * shard_lim)
    half_w = min((X.shape[1] + 1) // 2, full_w)
    max_w = full_w if host_budget or (no_cfg and budget >= 16 * 2**30) else half_w
    width, max_full, successes = max_w, 0, 0
    recovering = warned = False
    retry = np.zeros(X.shape[1], bool)
    oversized = deque()
    max_cap = 1.5 * win_bud
    try:
        while start < X.shape[1]:
            if oversized and start == oversized[0]:
                retry[oversized.popleft()] = True
                start += 1
                continue
            if len(live := _live_workers(client, wlist)) < len(wlist):
                # The saved half was partitioned for the previous worker count.
                _release(client, saved)
                wlist, saved = live, None
            stop = min(start + width, start + len(wlist) * shard_lim, X.shape[1])
            if saved is not None:
                # Reuse the exact partition boundaries from the original projection.
                edges, stop = saved[0], int(saved[0][-1])
            elif prefix is None:
                edges = np.linspace(start, stop, min(len(wlist), stop - start) + 1, dtype=int)
            else:
                lim = int(np.searchsorted(prefix, prefix[start] + cap * len(wlist), side="right")) - 1
                stop = min(stop, max(start + 1, lim))
                if oversized:
                    stop = min(stop, oversized[0])
                cuts = np.linspace(prefix[start], prefix[stop], min(len(wlist), stop - start) + 1)
                edges = np.unique(np.searchsorted(prefix, cuts))
                for i in range(1, len(edges)):
                    edges[i] = min(edges[i], edges[i - 1] + shard_lim)
                stop = int(edges[-1])
            cols, batches, st = None, None, {"peak": 0, "wave": wave, "full": max_full}
            try:
                if saved is not None:
                    cols, saved, nxt_w = saved[1], None, stop - start
                else:
                    ea = prefix is None and start == 0 and stop == X.shape[1] and X.numblocks[0] >= 8
                    sp = ea and bool(host_budget) and X.shape[1] >= 4 * len(wlist) and half_w == (X.shape[1] + 1) // 2
                    if sp:
                        l_e = np.linspace(0, half_w, len(wlist) + 1, dtype=int)
                        r_e = np.linspace(half_w, stop, len(wlist) + 1, dtype=int)
                        edges = np.r_[l_e, r_e[1:]]
                    cols, nxt_w = proj(
                        edges,
                        workers=wlist * 2 if sp else wlist,
                        concurrency=conc,
                        budget=win_bud,
                        state=st,
                        early_abort=ea,
                    )
                    if cols is None:
                        # The same unpackable row block would reject subsequent windows.
                        retry[start:] = True
                        break
                    wave, max_full = st["wave"], st["full"]
                    if sp and cols:
                        if len(cols) > len(wlist):
                            saved = (edges[len(wlist) :], cols[len(wlist) :])
                            cols = cols[: len(wlist)]
                        else:
                            width = max_w = half_w
                        edges, stop = edges[: len(wlist) + 1], half_w
                if cols == [] and stop - start > 1:
                    if prefix is None and width > half_w and nxt_w >= half_w:
                        width = max_w = half_w
                    elif prefix is None:
                        # Sample immediately when even a half-width retry is predicted to overflow.
                        prefix = _sample_gene_sizes(client, X, codes, conc, workers=wlist)
                        # Each gene must fit on one worker, even in a multi-worker window.
                        oversized.extend(start + np.flatnonzero(np.diff(prefix[start:]) > max_cap))
                    else:
                        cap, width = cap * min(0.9, nxt_w / (stop - start)), nxt_w
                    successes = 0
                    continue
                if cols:
                    if prefix is not None:
                        cap = min(max_cap, cap * nxt_w / (stop - start))
                    batches = _rank_on_workers(client, wlist, _records._rank_columns, cols, ctx, options, budget)
            except MemoryError:
                # Retrying the first half must never consume the second half's
                # records at the first half's offset. Free them for the retry.
                _release(client, cols, saved)
                cols = saved = None
                wlist = _free_worker_memory(client, wlist)
                recovering, successes = True, 0
                conc = min(conc, st["peak"]) if st["peak"] else conc
                if conc > len(wlist):
                    conc = max(len(wlist), conc // 2)
                    continue
                if can_wave and not wave:
                    wave = True
                    continue
                if stop - start > 1:
                    width = (stop - start + 1) // 2
                    if width == 1 and not warned:
                        warn(
                            "Wilcoxon ran out of memory and is retrying one gene per pass. Check worker memory.",
                            skip_file_prefixes=(*rsc.__path__, *scverse_misc.__path__),
                        )
                        warned = True
                    continue
                # Reading a row block can itself exceed device memory. Avoid
                # repeating that failure once for every remaining gene.
                retry[start:] = True
                break
            except BaseException:
                # A retained traceback must not keep the surviving workers' columns alive.
                _release(client, cols, sync=False)
                raise
            _release(client, cols)
            del cols
            # A nonfinite gene can need fallback even when the window fit.
            successes = successes + 1 if batches else 0
            for lo, (arrays, failed) in zip(edges, batches or [(None, np.ones(stop - start, bool))], strict=False):
                if arrays:
                    yield lo, _records._record_stats(arrays, ctx)
                if failed.any():
                    retry[lo : lo + len(failed)] = failed
            start = stop
            if not recovering:
                width = max_w
            elif successes == 3:
                # The next projection still checks the pool and host budgets.
                width = min(max_w, width + (width + 1) // 2)
                conc = min(max_conc, conc + 1)
                wave, successes = False, 0
                recovering = width < max_w or conc < max_conc
    finally:
        _release(client, saved, sync=False)
    # Share reads across all rejected genes, including those in different windows.
    if retry.any():
        yield from fallback(np.flatnonzero(retry))


def _sparse_batch_width(X, budget, entry_bytes, compute_kw, *, client, workers):
    """Estimate the number of full-height sparse columns that fit on one worker."""
    # Each row block has its own indptr. CSR needs one pointer per row,
    # CSC one per gene, plus the final pointer in each block.
    pointer_bytes = X._meta.indptr.itemsize
    fixed = X.numblocks[0] * pointer_bytes
    per_gene = fixed if X._meta.format == "csc" else 0
    if X._meta.format == "csr":
        fixed += X.shape[0] * pointer_bytes
    if budget <= fixed:
        return 1

    # Fetch only nnz scalars, one block at a time. Bound the expansion even
    # when all sampled blocks are empty or much sparser than the other rows.
    rows, cols = (np.flatnonzero(axis) for axis in X.chunks)
    blocks = X.to_delayed(optimize_graph=False)
    samples = min(3, len(rows))
    density = 1 / 64
    for i in range(samples):
        r = rows[(2 * i + 1) * len(rows) // (2 * samples)]
        c = cols[(2 * i + 1) * len(cols) // (2 * samples)]
        # A dense block in a mixed array has no nnz. Budget every entry.
        size = X.chunks[0][r] * X.chunks[1][c]
        probe = dask.optimize(dask.delayed(getattr)(blocks[r, c], "nnz", size))[0]
        if workers:
            future = client.compute(probe)
            try:
                (nnz,) = _checked(client, (), client.gather, [future])
            finally:
                future.release()
        else:
            nnz = probe.compute(**compute_kw)
        density = max(density, nnz / size)
    per_gene += int(np.ceil(density * X.shape[0] * entry_bytes))
    return max(1, (budget - fixed) // per_gene)


@contextmanager
def _quiet_large_graph():
    # The template stores a group code per cell, so its size is expected.
    with catch_warnings():
        filterwarnings("ignore", message="Sending large graph")
        yield


def _run_dask_wilcoxon(rg, **options) -> _DaskWilcoxonResult | None:
    from dask import threaded
    from dask.base import get_scheduler
    from dask.utils import parse_bytes

    X = rg.X
    if any(np.isnan(c) for axis in X.chunks for c in axis):
        raise ValueError("Dask Wilcoxon requires known chunk sizes. Call compute_chunk_sizes() first.")
    groups = np.asarray([i for i in range(len(rg.groups_order)) if i != rg.ireference], dtype=np.intp)
    sched = get_scheduler(collections=[X])
    client = getattr(sched, "__self__", None)
    workers = {}
    multi_gpu = options["multi_gpu"] if options["multi_gpu"] is not None else False
    tgt_b = parse_bytes(dask.config.get("array.chunk-size"))
    if client is not None and hasattr(client, "nthreads"):
        from distributed import get_worker

        # A rank pinned to the calling worker can wait for its own thread.
        try:
            get_worker()
        except ValueError:
            pass
        else:
            raise ValueError("Cannot run Wilcoxon inside a Dask task. Call rank_genes_groups from the client.")
        info = _scheduler_workers(client)
        workers = {w: m["nthreads"] for w, m in info.items() if m["status"] == "running"}
        if not workers:
            raise RuntimeError("Wilcoxon requires a running Dask worker. Start or resume GPU workers before ranking.")
        # A temporarily paused worker can resume and reclaim its GPU mid-rank.
        shared = len(info) > 1
        info = client.run(_worker_rank_memory, workers=list(workers), multi_gpu=multi_gpu, shared=shared)
        memory, current_only = zip(*info.values(), strict=True)
        gpu_b, host_b, pool_b = _rank_budgets(memory, X.nbytes)
        # Leave space for the projected chunks, the joined input and ranking scratch.
        default = dask.config.get("array.chunk-size", config=dask.config.merge(*dask.config.defaults))
        target = pool_b // 8 if tgt_b == parse_bytes(default) else tgt_b
        tgt_b = min(target, gpu_b)
        if shared or all(current_only):
            multi_gpu = False
    elif multi_gpu is not False:
        parse_device_ids(multi_gpu=multi_gpu)
    options["multi_gpu"] = multi_gpu
    fmt = _compressed_format(X._meta)
    eb = X.itemsize + (X._meta.indices.itemsize if fmt is not None else 0)
    is_gpu = isinstance(X._meta, cp.ndarray) or (cpsp.issparse(X._meta) and fmt in ("csr", "csc"))
    row_blk = is_gpu and X.numblocks[0] > 1 and X.numblocks[1] == 1
    fits = X.dtype == np.float32 and X.shape[0] < 2**31 and len(rg.group_sizes) <= _MAX_RECORD_GROUPS
    use_rec = bool(workers) and row_blk and fits and options["multi_gpu"] is False
    if use_rec:
        cfg = dask.config.get("rapids-singlecell.wilcoxon.host-batch-size", default=None)
        if (host_b := host_b if cfg is None else parse_bytes(cfg)) < 0:
            raise ValueError("Wilcoxon host-batch-size must be nonnegative.")
    if not groups.size or not X.shape[1]:
        return None
    ckw = {"num_workers": 1} if sched is threaded.get else {}

    # A retained traceback holds the graph alive. Release only futures created
    # by this rank, preserving any persisted blocks owned by the caller.
    owned = []

    def make_tmpl():
        tmpl = copy(rg)
        del tmpl.X, tmpl.labels, tmpl.var_names
        if workers:
            # Dask can reconstruct this dependency if its last replica is lost.
            with _quiet_large_graph():
                tmpl = client.submit(identity, tmpl, pure=False)
            owned.append(tmpl)
        return tmpl

    def fallback(genes=None):
        source = X.map_blocks(_sliceable_block, fmt=fmt, meta=X._meta)
        lo, hi = 0, X.shape[1]
        if genes is not None:
            if genes[-1] - genes[0] + 1 == len(genes):
                lo, hi, genes = genes[0], genes[-1] + 1, None
                label = f"[{lo}, {hi})"
            else:
                hi = len(genes)
                label = np.array2string(genes, separator=", ", threshold=12)
            msg = f"Retrying Wilcoxon genes {label} on the windowed rank path."
            warn(msg, skip_file_prefixes=(*rsc.__path__, *scverse_misc.__path__))
        t, n_w, start = make_tmpl(), max(1, len(workers)), lo
        batch_width = max(1, tgt_b // (max(1, X.shape[0]) * eb))
        if fmt is not None and hi - lo > 8 * batch_width * n_w:
            with suppress(MemoryError), _records._translate_oom():
                batch_width = _sparse_batch_width(X, tgt_b, eb, ckw, client=client, workers=workers)
        win_w = limit = min(batch_width * n_w, hi - lo)
        if (passes := (hi - lo + win_w - 1) // win_w) >= 100:
            advice = (
                f"The GPU sorting budget caps each batch at {tgt_b} bytes."
                if workers and tgt_b == gpu_b
                else f"Set Dask's array.chunk-size above {tgt_b} bytes if memory permits."
            )
            warn(
                f"Wilcoxon will need about {passes} passes over the input. Use more GPU workers. {advice}",
                skip_file_prefixes=(*rsc.__path__, *scverse_misc.__path__),
            )
        successes = 0
        while True:
            stop, width = min(hi, start + win_w), (win_w + n_w - 1) // n_w
            try:
                kw = {"client": client, "workers": workers, "compute_kw": ckw}
                with _records._translate_oom():
                    cols = slice(start, stop) if genes is None else genes[start:stop]
                    batches = _rank_dask_window(source[:, cols], width, t, options, **kw)
            except MemoryError:
                if stop - start <= 1:
                    raise
                batches = None
            if batches is None:
                # Leave the exception handler before collecting GPU buffers
                # referenced by the failed window's traceback.
                if workers:
                    _free_worker_memory(client, workers)
                else:
                    _free_gpu()
                win_w = (stop - start + 1) // 2
                successes = 0
                continue
            for i, batch in enumerate(batches):
                offset = i * width
                yield start + offset if genes is None else cols[offset : offset + width], batch
            if stop == hi:
                break
            start = stop
            successes += 1
            if successes == 3:
                win_w = min(limit, win_w + (win_w + 1) // 2)
                successes = 0

    try:
        if workers:
            X = _share_array_data(X, client, owned=owned)
        if use_rec:
            kw = {"host_budget": host_b, "pool_bytes": pool_b, "fallback": fallback}
            record_input = copy(rg)
            record_input.X = X
            batches = rank_record_windows(record_input, options, client, workers, gpu_b, **kw)
        elif X.numblocks[0] == 1:
            batches = _rank_dask_gene_chunks(
                X, make_tmpl(), fmt, options, client=client, workers=workers, compute_kw=ckw
            )
        else:
            batches = fallback()
        stats: dict[str, np.ndarray] = {}
        with closing(batches):
            for start, batch in batches:
                for name, vals in batch.items():
                    if name not in stats:
                        stats[name] = np.empty((vals.shape[0], X.shape[1]), dtype=vals.dtype)
                    cols = slice(start, start + vals.shape[1]) if np.isscalar(start) else start
                    stats[name][:, cols] = vals
    finally:
        for future in owned:
            future.release()
    rg.pts, rg.pts_rest = stats.get("pts"), stats.get("pts_rest")
    return groups, stats["scores"], stats["pvals"], stats["logfoldchanges"]

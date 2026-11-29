from __future__ import annotations

import cupy as cp
import numpy as np

from rapids_singlecell._cuda import _leiden_cuda as _ld

_INT32_MAX = np.iinfo(np.int32).max


def _selection(mask):
    # CuPy boolean indexing stores the number selected in a C int. Integer
    # positions from flatnonzero use 64-bit offsets on the same arrays.
    return cp.flatnonzero(mask) if mask.size > _INT32_MAX else mask


def _group_sum(keys, values):
    """Sum values for each integer key, in a stable order on the GPU."""
    if not keys.size:
        return keys, values
    order = cp.argsort(keys, kind="stable")
    keys, values = keys[order], values[order]
    del order
    starts = cp.concatenate((cp.zeros(1, dtype=cp.int64), cp.flatnonzero(keys[1:] != keys[:-1]) + 1))
    sums = cp.empty(starts.size, dtype=cp.float64)
    # Complete tiles can be reused by a long group without including any values from other groups.
    tile = 512
    tiles = values[:0]
    if values.size - starts.size >= 2 * tile:
        tiles = values[: values.size // tile * tile].reshape(-1, tile).sum(axis=1)
    _ld.multiplex_segment_sum(values, starts, sums, tiles, tile, cp.cuda.get_current_stream().ptr)
    return keys[starts], sums


def _totals(keys, values, n):
    keys, sums = _group_sum(keys, values)
    out = cp.zeros(n, dtype=values.dtype)
    out[keys] = sums
    return out


def move(layers, labels, weights, resolutions, *, parent=None, rng):
    """Move vertices on the shared partition, or refine within a fixed parent partition."""
    n = labels.size
    labels = labels.astype(cp.int32, copy=True)
    if n < 2:
        return labels
    keys, values, null = [], [], []
    for layer, weight, gamma in zip(layers, weights, resolutions, strict=True):
        if not weight or not layer.nnz:
            continue
        degree = cp.asarray(layer.sum(axis=1)).ravel()
        total = float(degree.sum())
        if not total:
            continue
        if gamma:
            null.append((degree, weight * gamma * (degree / total)))
        coo = layer.tocoo()
        keep = coo.row != coo.col
        if parent is not None:
            keep &= parent[coo.row] == parent[coo.col]
        keep = _selection(keep)
        keys.append(coo.row[keep].astype(cp.int64) * n + coo.col[keep])
        values.append(weight * coo.data[keep])
    if not keys:
        return labels
    del coo, keep
    keys = cp.concatenate(keys)
    values = cp.concatenate(values)
    edges, value = _group_sum(keys, values)
    row, col = (edges // n).astype(cp.int32), (edges % n).astype(cp.int32)
    del keys, values, edges
    priority = cp.asarray(rng.permutation(n), dtype=cp.int32)
    vertices = cp.arange(n, dtype=cp.int32)
    eps = 16 * np.finfo(np.float64).eps
    if parent is not None:
        parent_volume = [_totals(parent, degree, n) for degree, _ in null]

    while True:
        pair, observed = _group_sum(row.astype(cp.int64) * n + labels[col], value)
        v, target = (pair // n).astype(cp.int32), (pair % n).astype(cp.int32)
        own = target == labels[v]
        stay_edges = cp.zeros(n, dtype=cp.float64)
        owned = _selection(own)
        stay_edges[v[owned]] = observed[owned]
        stay_null = cp.zeros_like(stay_edges)
        target_null = cp.zeros_like(observed)
        counts = cp.zeros(n, dtype=cp.int32)
        cp.add.at(counts, labels, 1)
        if parent is not None:
            outside = _selection(~own)
            cut = _totals(labels[v[outside]], observed[outside], n)
            bound = cp.zeros_like(cut)
            representative = cp.zeros(n, dtype=cp.int32)
            cp.maximum.at(representative, labels, vertices)
        for i, (degree, penalty) in enumerate(null):
            volume = _totals(labels, degree, n)
            stay_null += penalty * (volume[labels] - degree)
            target_null += penalty[v] * volume[target]
            if parent is not None:
                # A refined group can merge while its cut to the rest of its parent
                # meets the weighted configuration-model expectation.
                mass = _totals(labels, penalty, n)
                bound += mass * (parent_volume[i][parent[representative]] - volume)

        stay = stay_edges - stay_null
        gain = (observed - target_null) - stay[v]
        improving = ~own & (gain > eps * (observed + target_null + stay_edges[v] + stay_null[v]))
        if parent is not None:
            well = cut + eps * (cut + bound) >= bound
            improving &= (counts[labels[v]] == 1) & well[labels[v]] & well[target]
        improving = _selection(improving)
        if parent is not None:
            charge = cp.maximum(0, observed - 2 * target_null + bound[labels[v]])[improving]
        v, target, gain = v[improving], target[improving], gain[improving]
        if parent is None:
            # Leaving for a new singleton has score zero (self-loops cancel).
            free = vertices[(counts[labels] > 1) & (-stay > eps * (stay_edges + stay_null))]
            v = cp.concatenate((v, free))
            target = cp.concatenate((target, cp.full(free.size, n, dtype=cp.int32)))
            gain = cp.concatenate((gain, -stay[free]))
        if not v.size:
            return labels

        # Choose each vertex's best destination and seed disjoint source/target
        # pairs. Each source contributes at most one vertex to a batch.
        order = cp.lexsort(cp.stack((target, -gain, v)))
        v, target, gain = v[order], target[order], gain[order]
        first = cp.concatenate((cp.ones(1, dtype=cp.bool_), v[1:] != v[:-1]))
        v, target, gain = v[first], target[first], gain[first]
        source, rank = labels[v], priority[v]
        owner = cp.full(n + 1, n, dtype=cp.int32)
        cp.minimum.at(owner, source, rank)
        leads = owner[source] == rank
        # When most proposals share sources, matching alone serializes their moves.
        if parent is None and v.size > 1 and 2 * int(cp.count_nonzero(leads)) < v.size:
            # Bound the loss in this proposal's gain under any ordering of the other
            # moves: neighbors can leave its target or enter its source, and source
            # volume can decrease while target volume increases.
            proposal = labels.copy()
            proposal[v] = target
            loss_edges = ((labels[col] == proposal[row]) & (proposal[col] != proposal[row])).astype(cp.float64)
            loss_edges += (proposal[col] == labels[row]) & (labels[col] != labels[row])
            loss = _totals(row, value * loss_edges, n)[v]
            for degree, penalty in null:
                outgoing = _totals(labels[v], degree[v], n)[labels[v]] - degree[v]
                incoming = _totals(target, degree[v], n + 1)[target] - degree[v]
                loss += penalty[v] * (outgoing + cp.where(target == n, 0.0, incoming))
            safe = gain > loss * (1 + eps)
            if bool(safe.any()):
                moving, dest = v[safe], target[safe]
                if bool((dest == n).any()):
                    trial = labels.astype(cp.int64)
                    trial[moving] = cp.where(dest == n, n + moving.astype(cp.int64), dest)
                    labels = cp.unique(trial, return_inverse=True)[1].astype(cp.int32)
                else:
                    labels[moving] = dest
                continue
        cp.minimum.at(owner, target, rank)
        seed = (owner[source] == rank) & ((target == n) | (owner[target] == rank))
        receives = cp.zeros(n + 1, dtype=cp.bool_)
        receives[target[seed]] = True
        batch = leads & receives[target] & ~receives[source]
        v, target, gain, seed = v[batch], target[batch], gain[batch], seed[batch]
        # More sources can join each seeded target if the move stays profitable
        # even after every other entrant's strength has been added to its volume.
        extra = cp.zeros_like(gain)
        for degree, penalty in null:
            incoming = _totals(target, degree[v], n + 1)
            extra += penalty[v] * (incoming[target] - degree[v])
        commit = seed | (target == n) | (gain > (1 + eps) * extra)
        if parent is not None:
            # Joining a singleton reduces the target's surplus over its parent
            # cut bound by at most charge, including all edges to other entrants.
            # With j prior entrants, a surplus >= j * max_charge certifies the cut.
            charge = charge[order][first][batch]
            by_target = cp.argsort(target.astype(cp.int64) * n + priority[v], kind="stable")
            t = target[by_target]
            starts = cp.concatenate((cp.zeros(1, dtype=cp.int64), cp.flatnonzero(t[1:] != t[:-1]) + 1))
            lengths = cp.diff(cp.append(starts, t.size))
            position = cp.arange(t.size) - cp.repeat(starts, lengths)
            max_charge = cp.zeros(n, dtype=cp.uint64)
            cp.maximum.at(max_charge, target, charge.view(cp.uint64))  # nonnegative floats have ordered bits
            commit[by_target] &= (
                cut[t] + eps * (cut[t] + bound[t]) >= bound[t] + position * max_charge.view(cp.float64)[t]
            )
        v, target = v[commit], target[commit]
        singleton = cp.flatnonzero(target == n)
        if singleton.size:
            target[singleton] = cp.flatnonzero(counts == 0)[: singleton.size]
        labels[v] = target

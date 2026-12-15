"""GPU-accelerated entropic 2-Wasserstein between groups of cells.

Pairs are split across GPUs and solved in memory-bounded batches by the ragged
batched Sinkhorn (see ``_sinkhorn`` and the ``_sinkhorn_cuda`` kernels).
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal

import cupy as cp
import numpy as np
import pandas as pd

from rapids_singlecell._cuda import _sinkhorn_cuda as _sk
from rapids_singlecell._utils import _copies_on_device, _copy_to_device
from rapids_singlecell.get import X_to_GPU
from rapids_singlecell.squidpy_gpu._utils import _assert_categorical_obs

from ._base_metric import BaseMetric, parse_device_ids
from ._sinkhorn import (
    DEFAULT_CHECK_EVERY,
    DEFAULT_EPSILON_SCALE,
    DEFAULT_MAX_ITER,
    DEFAULT_RELAXATION,
    DEFAULT_TOL,
    finalize,
    make_state,
    run_async,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from anndata import AnnData

# Per-batch cost-array byte budget. Fixed, not a fraction of free memory: under
# an RMM pool allocator cudaMemGetInfo is unreliable (degenerates the batch).
COST_BUDGET_BYTES = 8 * 1024**3
MAX_BATCH = 4096
# Max per-device work excess over ideal before round-robin batch assignment is
# rejected for the work-balanced split (see _plan_device_batches).
DEVICE_WORK_IMBALANCE_TOL = 0.2
COST_TILE_SMALL = 16
COST_TILE_LARGE = 64
# Over-relaxation: omega 1 = plain Sinkhorn; (1, 2) is the convergent SOR range.
MIN_RELAXATION = 1.0
MAX_RELAXATION = 2.0


def _result_dtype(dtype):
    dt = np.dtype(dtype)
    if dt.kind not in "biuf":
        raise ValueError(f"Unsupported dtype {dtype}")
    return np.dtype(np.float64 if dt.kind == "f" and dt.itemsize == 8 else np.float32)


def _cost_embedding(embedding, precision, *, sample_idx=None):
    dtype = _result_dtype(embedding.dtype)
    dev_ctx = embedding.device if isinstance(embedding, cp.ndarray) else cp.cuda.Device()
    with dev_ctx:
        if precision != "float16":
            return cp.ascontiguousarray(embedding, dtype=dtype if precision == "auto" else precision), 0, None, None

        # Estimate a typical coordinate range from a bounded sample; one outlier
        # must not set the half-precision scale for all the other cells.
        n_rows, features = embedding.shape
        if not features:
            return (
                cp.ascontiguousarray(embedding, dtype=cp.float32),
                0,
                cp.empty((n_rows, 0), dtype=cp.uint16),
                cp.zeros(n_rows, dtype=cp.float32),
            )
        input_dtype = np.dtype(embedding.dtype)
        if input_dtype.kind != "f" or input_dtype.itemsize == 2:
            input_dtype = np.dtype(np.float64 if input_dtype.itemsize >= 4 else np.float32)
        else:
            input_dtype = input_dtype.newbyteorder("=")
        embedding = cp.ascontiguousarray(embedding, dtype=input_dtype)
        stream_ptr = cp.cuda.get_current_stream().ptr
        # A cell with a missing coordinate has no defined Euclidean ground cost.
        # Exclude it from the shared scaling statistics and range check.
        valid = cp.empty(n_rows, dtype=cp.bool_)
        _sk.row_valid(embedding, valid, stream_ptr)
        if sample_idx is not None:
            order = _copy_to_device(sample_idx, embedding.device.id)
            valid_rows = order[valid[order]]
        else:
            valid_rows = cp.flatnonzero(valid)
        if not valid_rows.size:
            return (
                cp.full(embedding.shape, cp.nan, dtype=cp.float32),
                0,
                cp.full(embedding.shape, cp.nan, dtype=cp.float16).view(cp.uint16),
                cp.full(n_rows, cp.nan, dtype=cp.float32),
            )
        sample_rows = min(256, max(1, 2**18 // features))
        stride = -(-valid_rows.size // sample_rows)
        sample = embedding[valid_rows[::stride]]
        # Transpose so the segmented sort along the short sample axis is contiguous.
        center = cp.ascontiguousarray(cp.sort(cp.ascontiguousarray(sample.T), axis=1)[:, len(sample) // 2])
        radius = float(cp.nanmedian(cp.max(cp.abs(sample - center), axis=1)))
        exponent = 11 - int(np.frexp(radius)[1]) if np.isfinite(radius) and radius > 0 else 0
        emb_half = cp.empty(embedding.shape, dtype=cp.uint16)
        row_norms = cp.empty(n_rows, dtype=cp.float32)
        overflow = cp.zeros(1, dtype=cp.int32)
        _sk.scale_half_inputs(embedding, center, valid, exponent, emb_half, row_norms, overflow, stream_ptr)
        if bool(overflow[0]):
            raise ValueError("Cells exceed the float16 range after centering and scaling; use precision='float32'.")
        return embedding, exponent, emb_half, row_norms


def _two_array_embedding(X, Y):
    x_arr = X if isinstance(X, (cp.ndarray, np.ndarray)) else np.asarray(X)
    y_arr = Y if isinstance(Y, (cp.ndarray, np.ndarray)) else np.asarray(Y)
    if len(x_arr) == 0 or len(y_arr) == 0:
        raise ValueError("Neither X nor Y can be empty.")
    if x_arr.shape[1:] != y_arr.shape[1:]:
        raise ValueError(f"X and Y must have matching feature dimensions, got {x_arr.shape} and {y_arr.shape}.")
    dtype = np.promote_types(_result_dtype(x_arr.dtype), _result_dtype(y_arr.dtype))
    dev = cp.cuda.runtime.getDevice()
    n_x, n_y = len(x_arr), len(y_arr)

    def _upload(arr):
        if isinstance(arr, np.ndarray) and arr.dtype.kind == "f" and arr.dtype.itemsize > 8:
            arr = np.asarray(arr, dtype=dtype)
        return X_to_GPU(arr, device=dev)

    out = cp.empty((n_x + n_y, *x_arr.shape[1:]), dtype=dtype)
    out[:n_x] = _upload(x_arr)
    out[n_x:] = _upload(y_arr)
    return out, n_x, n_y


def _build_ragged_layout(
    cat_offsets: cp.ndarray,
    cell_indices: cp.ndarray,
    rows_h: np.ndarray,
    cols_h: np.ndarray,
    *,
    n_h: np.ndarray,
    m_h: np.ndarray,
    rng: cp.random.Generator | None = None,
) -> dict:
    """Build the flat ragged index layout for one batch on the current device.

    ``rows_h`` / ``cols_h`` (host group indices, smaller group as rows) and
    ``n_h`` / ``m_h`` (host sizes) drive the build. Offsets and flat lengths are
    computed host-side so the device work never syncs (lets devices' builds
    overlap). ``rng`` resamples cells with replacement for the bootstrap.
    """
    B = len(rows_h)
    n64 = n_h.astype(np.int64)
    m64 = m_h.astype(np.int64)
    cost_sizes = n64 * m64

    def _excl_cumsum(sizes: np.ndarray) -> tuple[np.ndarray, int]:
        off = np.zeros(B, dtype=np.int64)
        if B > 1:
            off[1:] = np.cumsum(sizes)[:-1]
        return off, int(sizes.sum())

    cost_off_h, total_cost = _excl_cumsum(cost_sizes)
    f_off_h, total_rows = _excl_cumsum(n64)
    g_off_h, total_cols = _excl_cumsum(m64)

    cost_tile = (
        COST_TILE_LARGE
        if (B > 0 and int(n64.max()) >= 32 and int(m64.max()) >= 32 and total_cost >= B * 1024)
        else COST_TILE_SMALL
    )
    ntn_h = ((n64 + cost_tile - 1) // cost_tile).astype(np.int32)
    ntm_h = ((m64 + cost_tile - 1) // cost_tile).astype(np.int32)
    tpp_h = ntn_h.astype(np.int64) * ntm_h.astype(np.int64)
    tile_off_h, total_tiles = _excl_cumsum(tpp_h)

    n_i32 = n_h.astype(np.int32)
    m_i32 = m_h.astype(np.int32)
    i32_d = cp.asarray(np.vstack((rows_h, cols_h, n_i32, m_i32, ntn_h, ntm_h), dtype=np.int32))
    rows_d, cols_d, n, m, ntn, ntm = i32_d

    i64_d = cp.asarray(np.vstack((cost_off_h, f_off_h, g_off_h, tile_off_h)))
    cost_off, f_off, g_off, tile_off = i64_d

    cidx_l = cp.empty(total_rows, dtype=cp.int32)
    cidx_r = cp.empty(total_cols, dtype=cp.int32)
    tile_pair = cp.empty(total_tiles, dtype=cp.int32)
    tile_i0 = cp.empty(total_tiles, dtype=cp.int32)
    tile_j0 = cp.empty(total_tiles, dtype=cp.int32)

    if rng is None:
        loc_r = cp.empty(0, dtype=cp.int64)
        loc_c = cp.empty(0, dtype=cp.int64)
    else:
        # Resample with replacement to each group's own size (bootstrap).
        int_max = cp.iinfo(cp.int64).max
        loc_r = rng.integers(0, int_max, size=total_rows, dtype=cp.int64)
        loc_c = rng.integers(0, int_max, size=total_cols, dtype=cp.int64)

    co_i32 = cp.ascontiguousarray(cat_offsets, dtype=cp.int32)
    ci_i32 = cp.ascontiguousarray(cell_indices, dtype=cp.int32)
    sp = cp.cuda.get_current_stream().ptr
    _sk.build_layout(
        co_i32,
        ci_i32,
        rows_d,
        cols_d,
        n,
        m,
        f_off,
        g_off,
        tile_off,
        ntn,
        ntm,
        cidx_l,
        cidx_r,
        tile_pair,
        tile_i0,
        tile_j0,
        cost_tile,
        loc_r,
        loc_c,
        sp,
    )

    return {
        "B": B,
        "n": n,
        "m": m,
        "n_h": n_i32,
        "m_h": m_i32,
        "cost_off": cost_off,
        "f_off": f_off,
        "g_off": g_off,
        "tile_pair": tile_pair,
        "tile_i0": tile_i0,
        "tile_j0": tile_j0,
        "cidx_l": cidx_l,
        "cidx_r": cidx_r,
        "total_cost": total_cost,
        "total_rows": total_rows,
        "total_cols": total_cols,
        "cost_tile": cost_tile,
    }


_COST_LAYOUT_KEYS = ("cidx_l", "f_off", "cidx_r", "g_off", "n", "m", "cost_off", "tile_pair", "tile_i0", "tile_j0")


def _copy_inputs_to_device(
    dev: int,
    embedding: cp.ndarray,
    cat_offsets: cp.ndarray,
    cell_indices: cp.ndarray,
    *,
    emb_half: cp.ndarray | None,
    row_norms: cp.ndarray | None,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray | None, cp.ndarray | None]:
    return (
        _copy_to_device(embedding, dev),
        _copy_to_device(cat_offsets, dev),
        _copy_to_device(cell_indices, dev),
        None if emb_half is None else _copy_to_device(emb_half, dev),
        None if row_norms is None else _copy_to_device(row_norms, dev),
    )


def _launch_build_cost(
    emb: cp.ndarray,
    layout: dict,
    cost: cp.ndarray,
    stream_ptr: int,
    *,
    tensor_cores: bool = False,
    scale_exponent: int = 0,
    emb_half: cp.ndarray | None = None,
    row_norms: cp.ndarray | None = None,
) -> None:
    """Fill the flat ``cost`` array for a ragged ``layout`` (one kernel launch)."""
    common = (*(layout[k] for k in _COST_LAYOUT_KEYS), cost, int(layout["cost_tile"]))
    if tensor_cores:
        if emb_half is None or row_norms is None:
            raise ValueError("tensor_cores=True requires emb_half and row_norms from _cost_embedding")
        _sk.build_cost_tc(emb_half, row_norms, emb, *common, scale_exponent, stream_ptr)
    else:
        _sk.build_cost(emb, *common, stream_ptr)


def _split_positions_by_work(
    n_left_host: np.ndarray,
    n_right_host: np.ndarray,
    n_devices: int,
) -> list[int]:
    """Partition pair positions into ``n_devices`` contiguous segments of equal cumulative work.

    Work is ``n_left * n_right``. Returns ``n_devices + 1`` boundaries.
    """
    n = len(n_left_host)
    if n_devices <= 1 or n == 0:
        return [0, n]
    work = n_left_host.astype(np.int64) * n_right_host.astype(np.int64)
    cum = np.cumsum(work)
    total = int(cum[-1])
    bounds = [0]
    for k in range(1, n_devices):
        target = total * k / n_devices
        idx = int(np.searchsorted(cum, target, side="right"))
        bounds.append(min(max(idx, bounds[-1]), n))
    bounds.append(n)
    return bounds


def _plan_batches(
    start: int,
    stop: int,
    n_row_host: np.ndarray,
    n_col_host: np.ndarray,
    itemsize: int,
) -> list[tuple[int, int]]:
    """Greedily pack ``[start, stop)`` into ``(batch_start, batch_stop)`` batches.

    Each batch is capped by ``COST_BUDGET_BYTES`` of true cost cells (no padding)
    and ``MAX_BATCH`` pairs.

    A single oversized pair gets its own batch.
    """
    budget_cells = max(COST_BUDGET_BYTES // itemsize, 1)
    plans = []
    i = start
    while i < stop:
        cells = int(n_row_host[i]) * int(n_col_host[i])
        j = i + 1
        while j < stop and (j - i) < MAX_BATCH:
            nxt = int(n_row_host[j]) * int(n_col_host[j])
            if cells + nxt > budget_cells:
                break
            cells += nxt
            j += 1
        plans.append((i, j))
        i = j
    return plans


def _plan_device_batches(
    n_row_host: np.ndarray,
    n_col_host: np.ndarray,
    itemsize: int,
    n_devices: int,
) -> list[list[tuple[int, int]]]:
    """Assign batches to devices, choosing the split per workload.

    Round-robin dealing gives equal batch counts (equal rounds, no idle tail) and
    balances work well when batches are many and small; the work-split (equal
    cumulative ``n*m`` per device) is needed when a few big batches would
    otherwise land on one device. Prefer round-robin when its estimated work
    imbalance is within ``DEVICE_WORK_IMBALANCE_TOL``, else fall back.
    """
    n_pairs = len(n_row_host)
    if n_devices <= 1 or n_pairs == 0:
        return [_plan_batches(0, n_pairs, n_row_host, n_col_host, itemsize)]

    all_batches = _plan_batches(0, n_pairs, n_row_host, n_col_host, itemsize)
    work = n_row_host.astype(np.int64) * n_col_host.astype(np.int64)
    round_robin = [all_batches[i::n_devices] for i in range(n_devices)]
    loads = [sum(int(work[s:e].sum()) for (s, e) in plan) for plan in round_robin]
    ideal = sum(loads) / n_devices
    if ideal > 0 and max(loads) / ideal - 1 <= DEVICE_WORK_IMBALANCE_TOL:
        return round_robin

    bounds = _split_positions_by_work(n_row_host, n_col_host, n_devices)
    return [_plan_batches(bounds[i], bounds[i + 1], n_row_host, n_col_host, itemsize) for i in range(n_devices)]


class WassersteinMetric(BaseMetric):
    """GPU-accelerated 2-Wasserstein distance (entropic, Sinkhorn).

    Returns OTT-JAX's ``reg_ot_cost`` value: the regularized OT objective
    at convergence with uniform marginals and squared-Euclidean cost.

    The Sinkhorn solver configuration (auto epsilon = ``0.05 * std(C)``,
    ``max_iter`` 2000, ``tol`` 1e-4) matches the default configuration used for
    comparisons with OTT-JAX / pertpy.

    Parameters
    ----------
    layer_key
        Key in ``adata.layers`` for cell data. Mutually exclusive with
        ``obsm_key``.
    obsm_key
        Key in ``adata.obsm`` for embeddings (default: ``'X_pca'``).
    relaxation
        Over-relaxation factor. ``1.0`` (default) is plain Sinkhorn and matches
        OTT-JAX. Values in ``(1, 2)`` cut the iteration count (~halved near
        ``1.5``) for a small change in the converged value; too large diverges
        (hits the iteration cap and warns).
    precision
        Arithmetic of the grouped cell-to-cell costs. See
        :class:`~rapids_singlecell.ptg.Distance`.

    References
    ----------
    Cuturi, M. (2013). Sinkhorn distances: Lightspeed computation of
    optimal transport. NeurIPS.
    """

    supports_multi_gpu: bool = True

    def __init__(
        self,
        *,
        layer_key: str | None = None,
        obsm_key: str | None = "X_pca",
        relaxation: float = DEFAULT_RELAXATION,
        precision: Literal["auto", "float32", "float64", "float16"] = "auto",
    ):
        super().__init__(layer_key=layer_key, obsm_key=obsm_key)
        if not MIN_RELAXATION <= relaxation < MAX_RELAXATION:
            raise ValueError(f"relaxation must be in [{MIN_RELAXATION}, {MAX_RELAXATION}); got {relaxation}.")
        # Fixed to OTT-JAX / pertpy defaults (not user-tunable); eps is auto.
        self.epsilon_scale = DEFAULT_EPSILON_SCALE
        self.max_iter = DEFAULT_MAX_ITER
        self.tol = DEFAULT_TOL
        self.relaxation = relaxation
        if not isinstance(precision, str) or precision not in ("auto", "float32", "float64", "float16"):
            raise ValueError(f"precision must be 'auto', 'float32', 'float64' or 'float16', got {precision!r}.")
        self.precision = precision

    def _solve_pairs(
        self,
        embedding: cp.ndarray,
        cat_offsets: cp.ndarray,
        cell_indices: cp.ndarray,
        pair_left: list[int],
        pair_right: list[int],
        *,
        device_ids: list[int] | None = None,
        sample_idx: cp.ndarray | None = None,
    ) -> cp.ndarray:
        """Solve all (i, j) Sinkhorn problems, returning a flat ``(n_pairs,)`` array.

        Each pair is oriented larger-group-as-columns (the OT cost is symmetric)
        so the cooperative ``update_f`` reduction runs on the big axis. Pairs are
        split across ``device_ids`` and solved in batches on each device's stream.
        """
        if device_ids is None:
            device_ids = [0]
        dtype = _result_dtype(embedding.dtype)
        n_pairs = len(pair_left)
        if n_pairs == 0:
            return cp.zeros(0, dtype=dtype)

        pl_host = np.asarray(pair_left, dtype=np.int32)
        pr_host = np.asarray(pair_right, dtype=np.int32)
        # Contiguous once on the source; the per-device copies then aren't temporaries.
        embedding, exponent, emb_half, row_norms = _cost_embedding(embedding, self.precision, sample_idx=sample_idx)
        with embedding.device:
            emb_ready = cp.cuda.Event(disable_timing=True)
            emb_ready.record(cp.cuda.get_current_stream())
        # Group sizes to host (one sync) -> all batch planning is host-only.
        sizes_h = np.diff(cat_offsets.get()).astype(np.int32, copy=False)
        n_left = sizes_h[pl_host]
        n_right = sizes_h[pr_host]
        # Orient larger group as columns.
        swap = n_left > n_right
        rows = np.where(swap, pr_host, pl_host)
        cols = np.where(swap, pl_host, pr_host)
        n_row = np.minimum(n_left, n_right)
        n_col = np.maximum(n_left, n_right)
        itemsize = cp.dtype(dtype).itemsize

        plans = _plan_device_batches(n_row, n_col, itemsize, len(device_ids))

        out = cp.empty(n_pairs, dtype=dtype)
        output_device = out.device.id

        # Move the shared inputs to each participating device once, and
        # pre-allocate each device's reusable cost buffer to its planned max
        # round size (avoids retaining both old and new buffers during growth).
        work = n_row.astype(np.int64) * n_col.astype(np.int64)
        streams: dict[int, cp.cuda.Stream] = {}
        inputs: dict[int, tuple] = {}
        cost_bufs: dict[int, cp.ndarray] = {}
        for di, dev in enumerate(device_ids):
            if not plans[di]:
                continue
            max_cost = max(int(work[s:e].sum()) for s, e in plans[di])
            with cp.cuda.Device(dev):
                stage_ready = cp.cuda.Event(disable_timing=True)
                stage_ready.record(cp.cuda.get_current_stream())
                streams[dev] = cp.cuda.Stream(non_blocking=True)
                streams[dev].wait_event(emb_ready)
                streams[dev].wait_event(stage_ready)
                with streams[dev]:
                    inputs[dev] = _copy_inputs_to_device(
                        dev, embedding, cat_offsets, cell_indices, emb_half=emb_half, row_norms=row_norms
                    )
                    cost_bufs[dev] = cp.empty(max_cost, dtype=dtype)

        converged = True
        for r in range(max((len(p) for p in plans), default=0)):
            batch = [(dev, *plans[di][r]) for di, dev in enumerate(device_ids) if r < len(plans[di])]

            # Phases are kept separate (layout/alloc, then cost kernels, then
            # solve) so the per-device kernels launch back-to-back and overlap.
            # Phase 1: per-device ragged layout.
            preps = []
            for dev, start, stop in batch:
                _, off, idx, _, _ = inputs[dev]
                with cp.cuda.Device(dev), streams[dev]:
                    layout = _build_ragged_layout(
                        off, idx, rows[start:stop], cols[start:stop], n_h=n_row[start:stop], m_h=n_col[start:stop]
                    )
                preps.append((dev, start, stop, layout))

            # Phase 2: build cost into the reusable buffers.
            units: list[dict] = []
            for dev, start, stop, layout in preps:
                emb, _, _, emb_h, norms = inputs[dev]
                with cp.cuda.Device(dev), streams[dev]:
                    need = layout["total_cost"]
                    cost = cost_bufs[dev][:need]
                    _launch_build_cost(
                        emb,
                        layout,
                        cost,
                        streams[dev].ptr,
                        tensor_cores=self.precision == "float16",
                        scale_exponent=exponent,
                        emb_half=emb_h,
                        row_norms=norms,
                    )
                units.append(
                    {
                        "dev": dev,
                        "stream": streams[dev],
                        "start": start,
                        "stop": stop,
                        "cost": cost,
                        "layout": layout,
                    }
                )
            preps = []

            # Phase 3: per-pair solver state.
            for u in units:
                with cp.cuda.Device(u["dev"]), u["stream"]:
                    u["state"] = make_state(
                        u["layout"],
                        u["cost"],
                        epsilon_scale=self.epsilon_scale,
                    )

            # Phase 4: solve across the round's units, then gather.
            run_async(
                units,
                max_iter=self.max_iter,
                tol=self.tol,
                check_every=DEFAULT_CHECK_EVERY,
                omega=self.relaxation,
            )
            for u in units:
                with cp.cuda.Device(u["dev"]), u["stream"]:
                    u["reg"] = finalize(u["state"])
            for u in units:
                with cp.cuda.Device(u["dev"]):
                    u["stream"].synchronize()
            with _copies_on_device([u["reg"] for u in units], output_device) as regs:
                for u, reg in zip(units, regs, strict=True):
                    out[u["start"] : u["stop"]] = reg
            for u in units:
                with cp.cuda.Device(u["dev"]):
                    converged = converged and bool(u["state"]["conv"].all().get())
            units = []
            del u, reg, regs, layout, cost

        if not converged:
            self._warn_not_converged()
        return out

    def _bootstrap_solve(
        self,
        embedding: cp.ndarray,
        cat_offsets: cp.ndarray,
        cell_indices: cp.ndarray,
        pair_left: list[int],
        pair_right: list[int],
        *,
        n_bootstrap: int,
        random_state: int,
        precision: str,
        device: int,
    ) -> tuple[cp.ndarray, cp.ndarray]:
        """Bootstrap per-pair mean/variance of W by resampling cells.

        Expands the pairs into ``n_pairs * n_bootstrap`` units (resampled with
        replacement) and solves them in deterministic memory-bounded chunks on one
        device. Chunk boundaries don't depend on data, so the single advancing RNG
        is reproducible for a given ``random_state``. Variance is population
        (ddof=0), matching pertpy.
        """
        if n_bootstrap < 1:
            raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}")
        dtype = _result_dtype(embedding.dtype)
        n_pairs = len(pair_left)
        if n_pairs == 0:
            empty = cp.zeros(0, dtype=dtype)
            return empty, empty
        embedding, exponent, emb_half, row_norms = _cost_embedding(embedding, precision)
        with cp.cuda.Device(device):
            emb, offs, cidx, emb_h, norms = _copy_inputs_to_device(
                device, embedding, cat_offsets, cell_indices, emb_half=emb_half, row_norms=row_norms
            )
            # Sizes/orientation on the host so the per-chunk build never syncs.
            co_h = cp.asnumpy(offs)
            sizes_h = np.diff(co_h)
            pl_h = np.asarray(pair_left, dtype=np.int64)
            pr_h = np.asarray(pair_right, dtype=np.int64)
            n_l = sizes_h[pl_h]
            n_r = sizes_h[pr_h]
            swap = n_l > n_r  # orient larger group as columns
            row_grp = np.where(swap, pr_h, pl_h)
            col_grp = np.where(swap, pl_h, pr_h)
            n_row = np.minimum(n_l, n_r)
            n_col = np.maximum(n_l, n_r)
            # Expand each pair into n_bootstrap independently-resampled units.
            rows_u = np.repeat(row_grp, n_bootstrap)
            cols_u = np.repeat(col_grp, n_bootstrap)
            nrow_u = np.repeat(n_row, n_bootstrap)
            ncol_u = np.repeat(n_col, n_bootstrap)
            n_units = n_pairs * n_bootstrap

            reg = cp.empty(n_units, dtype=dtype)
            itemsize = cp.dtype(dtype).itemsize
            plans = _plan_batches(0, n_units, nrow_u, ncol_u, itemsize)
            work_u = nrow_u.astype(np.int64) * ncol_u.astype(np.int64)
            max_cost = max((int(work_u[u0:u1].sum()) for u0, u1 in plans), default=0)
            rng = cp.random.default_rng(random_state)
            stream = cp.cuda.get_current_stream()
            cost_buf = cp.empty(max_cost, dtype=dtype)
            converged = True
            for u0, u1 in plans:
                layout = _build_ragged_layout(
                    offs, cidx, rows_u[u0:u1], cols_u[u0:u1], n_h=nrow_u[u0:u1], m_h=ncol_u[u0:u1], rng=rng
                )
                need = layout["total_cost"]
                cost = cost_buf[:need]
                _launch_build_cost(
                    emb,
                    layout,
                    cost,
                    stream.ptr,
                    tensor_cores=precision == "float16",
                    scale_exponent=exponent,
                    emb_half=emb_h,
                    row_norms=norms,
                )
                st = make_state(layout, cost, epsilon_scale=self.epsilon_scale)
                run_async(
                    [{"dev": device, "stream": stream, "state": st}],
                    max_iter=self.max_iter,
                    tol=self.tol,
                    check_every=DEFAULT_CHECK_EVERY,
                    omega=self.relaxation,
                )
                reg[u0:u1] = finalize(st)
                converged = converged and bool(st["conv"].all().get())
                del layout, st, cost
            if not converged:
                self._warn_not_converged()
            reg = reg.reshape(n_pairs, n_bootstrap)
            return reg.mean(axis=1), reg.var(axis=1)

    def bootstrap_arrays(
        self,
        X: np.ndarray | cp.ndarray,
        Y: np.ndarray | cp.ndarray,
        *,
        n_bootstrap: int = 100,
        random_state: int = 0,
    ) -> tuple[float, float]:
        """Bootstrap mean/variance of W between two arrays (``Distance.bootstrap``)."""
        emb, n_a, n_b = _two_array_embedding(X, Y)
        cat_offsets = cp.asarray([0, n_a, n_a + n_b], dtype=cp.int32)
        cell_indices = cp.arange(n_a + n_b, dtype=cp.int32)
        mean, var = self._bootstrap_solve(
            emb,
            cat_offsets,
            cell_indices,
            [0],
            [1],
            n_bootstrap=n_bootstrap,
            random_state=random_state,
            precision="auto",
            device=cp.cuda.runtime.getDevice(),
        )
        return float(mean[0]), float(var[0])

    def bootstrap(
        self,
        adata: AnnData,
        groupby: str,
        group_a: str,
        group_b: str,
        *,
        n_bootstrap: int = 100,
        random_state: int = 0,
        multi_gpu: bool | list[int] | str | None = None,
    ) -> tuple[float, float]:
        """Bootstrap mean/variance of W between two groups in ``adata``."""
        mean_df, var_df = self.pairwise(
            adata,
            groupby,
            groups=[group_a, group_b],
            bootstrap=True,
            n_bootstrap=n_bootstrap,
            random_state=random_state,
            multi_gpu=multi_gpu,
        )
        return float(mean_df.loc[group_a, group_b]), float(var_df.loc[group_a, group_b])

    def _warn_not_converged(self) -> None:
        warnings.warn(
            f"Sinkhorn did not converge in {self.max_iter} iterations (tol={self.tol}).",
            RuntimeWarning,
            stacklevel=3,
        )

    def pairwise(
        self,
        adata: AnnData,
        groupby: str,
        *,
        groups: Sequence[str] | None = None,
        bootstrap: bool = False,
        n_bootstrap: int = 100,
        random_state: int = 0,
        multi_gpu: bool | list[int] | str | None = None,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
        """Pairwise Wasserstein between all groups in ``groupby``.

        Returns a symmetric K×K DataFrame with zero on the diagonal. With
        ``bootstrap=True`` returns ``(mean_df, var_df)``, the per-pair mean and
        (population) variance over ``n_bootstrap`` cell resamples. Bootstrap is
        computed on a single GPU (the resamples are batched into the solver).
        """
        device_ids = parse_device_ids(multi_gpu=multi_gpu)

        _assert_categorical_obs(adata, key=groupby)
        embedding, cat_offsets, cell_indices, groups_list = self._subset_to_groups(
            adata, groupby, groups, device=device_ids[0]
        )
        k = len(groups_list)

        # Upper-triangle pairs (i < j); diagonal is 0
        pair_left: list[int] = []
        pair_right: list[int] = []
        for i in range(k):
            for j in range(i + 1, k):
                pair_left.append(i)
                pair_right.append(j)

        def _to_matrix(flat: cp.ndarray, name: str) -> pd.DataFrame:
            mat = cp.zeros((k, k), dtype=flat.dtype)
            if pair_left:
                il = cp.asarray(pair_left, dtype=cp.intp)
                jr = cp.asarray(pair_right, dtype=cp.intp)
                flat = _copy_to_device(flat, mat.device.id)
                mat[il, jr] = flat
                mat[jr, il] = flat
            df = pd.DataFrame(mat.get(), index=groups_list, columns=groups_list)
            df.index.name = groupby
            df.columns.name = groupby
            df.name = name
            return df

        if bootstrap:
            mean, var = self._bootstrap_solve(
                embedding,
                cat_offsets,
                cell_indices,
                pair_left,
                pair_right,
                n_bootstrap=n_bootstrap,
                random_state=random_state,
                precision=self.precision,
                device=device_ids[0],
            )
            return (
                _to_matrix(mean, "pairwise wasserstein"),
                _to_matrix(var, "pairwise wasserstein (var)"),
            )

        flat = self._solve_pairs(
            embedding,
            cat_offsets,
            cell_indices,
            pair_left,
            pair_right,
            device_ids=device_ids,
        )
        return _to_matrix(flat, "pairwise wasserstein")

    def onesided_distances(
        self,
        adata: AnnData,
        groupby: str,
        selected_group: str | Sequence[str],
        *,
        groups: Sequence[str] | None = None,
        bootstrap: bool = False,
        n_bootstrap: int = 100,
        random_state: int = 0,
        multi_gpu: bool | list[int] | str | None = None,
    ) -> pd.Series | pd.DataFrame | tuple[pd.Series, pd.Series] | tuple[pd.DataFrame, pd.DataFrame]:
        device_ids = parse_device_ids(multi_gpu=multi_gpu)

        selected_groups, single_control, needed = self._resolve_onesided_inputs(adata, groupby, selected_group, groups)
        embedding, cat_offsets, cell_indices, groups_list = self._subset_to_groups(
            adata, groupby, needed, device=device_ids[0]
        )
        k = len(groups_list)
        group_map = {v: i for i, v in enumerate(groups_list)}
        selected_indices = [group_map[sg] for sg in selected_groups]

        pair_left: list[int] = []
        pair_right: list[int] = []
        for si in selected_indices:
            for j in range(k):
                if j == si:
                    continue
                pair_left.append(si)
                pair_right.append(j)

        def _to_df(flat: cp.ndarray) -> pd.DataFrame:
            with flat.device:
                flat_cpu = flat.get()
            ed_cols: dict[str, np.ndarray] = {}
            cursor = 0
            for ii, si in enumerate(selected_indices):
                col = np.zeros(k, dtype=flat_cpu.dtype)
                for j in range(k):
                    if j == si:
                        continue
                    col[j] = flat_cpu[cursor]
                    cursor += 1
                ed_cols[selected_groups[ii]] = col
            df = pd.DataFrame(ed_cols, index=groups_list)
            df.index.name = groupby
            df.columns.name = "selected_group"
            return df

        if bootstrap:
            mean, var = self._bootstrap_solve(
                embedding,
                cat_offsets,
                cell_indices,
                pair_left,
                pair_right,
                n_bootstrap=n_bootstrap,
                random_state=random_state,
                precision=self.precision,
                device=device_ids[0],
            )
            mean_df, var_df = _to_df(mean), _to_df(var)
            if single_control:
                return mean_df[selected_groups[0]], var_df[selected_groups[0]]
            return mean_df, var_df

        flat = self._solve_pairs(
            embedding,
            cat_offsets,
            cell_indices,
            pair_left,
            pair_right,
            device_ids=device_ids,
        )
        df = _to_df(flat)
        if single_control:
            return df[selected_groups[0]]
        return df

    def contrast_distances(
        self,
        adata: AnnData,
        contrasts: pd.DataFrame,
        *,
        multi_gpu: bool | list[int] | str | None = None,
    ) -> pd.DataFrame:
        device_ids = parse_device_ids(multi_gpu=multi_gpu)
        groupby, split_by = self._parse_contrasts(adata, contrasts)
        embedding_raw = self._get_embedding(adata)

        all_cols = [groupby, *split_by]
        grouped = adata.obs.groupby(all_cols, observed=True)
        group_indices = grouped.indices

        # Each FP16 split has its own center and scaling, so unrelated strata
        # cannot erase small differences or cause a range error.
        if self.precision == "float16" and split_by:
            partitions = contrasts.groupby(split_by, observed=True, sort=False, dropna=False).indices.values()
        else:
            partitions = [slice(None)]
        distances = np.empty(len(contrasts), dtype=_result_dtype(embedding_raw.dtype))
        for positions in partitions:
            distances[positions] = self._contrast_costs(
                embedding_raw, group_indices, contrasts.iloc[positions], groupby, split_by, device_ids=device_ids
            )
        return contrasts.assign(wasserstein=distances)

    def _contrast_costs(self, embedding_raw, group_indices, contrasts, groupby, split_by, *, device_ids):
        target_vals = contrasts[groupby].values
        ref_vals = contrasts["reference"].values
        split_arrays = [contrasts[col].values for col in split_by]

        cond_to_idx: dict[tuple, int] = {}
        contrast_pairs: list[tuple[int, int]] = []
        for i in range(len(contrasts)):
            if split_by:
                split_vals = tuple(arr[i] for arr in split_arrays)
                target_key = (target_vals[i], *split_vals)
                ref_key = (ref_vals[i], *split_vals)
            else:
                target_key = (target_vals[i],)
                ref_key = (ref_vals[i],)
            for key in (target_key, ref_key):
                if key not in cond_to_idx:
                    cond_to_idx[key] = len(cond_to_idx)
            contrast_pairs.append((cond_to_idx[target_key], cond_to_idx[ref_key]))

        # Validate every condition, but only pack cells that enter a transport problem.
        active = {idx for pair in contrast_pairs if pair[0] != pair[1] for idx in pair}
        offsets_host = [0]
        all_cells: list[np.ndarray] = []
        for key, idx in cond_to_idx.items():
            lookup_key = key[0] if len(key) == 1 else key
            cell_idx = group_indices.get(lookup_key)
            if cell_idx is None:
                raise ValueError(f"No cells found for contrast condition {lookup_key}")
            if idx not in active:
                cell_idx = cell_idx[:0]
            all_cells.append(np.asarray(cell_idx, dtype=np.int64))
            offsets_host.append(offsets_host[-1] + len(cell_idx))

        flat_cell_idx = np.concatenate(all_cells) if all_cells else np.array([], dtype=np.int64)
        cat_offsets = cp.asarray(offsets_host, dtype=cp.int32)
        if isinstance(embedding_raw, cp.ndarray) and len(flat_cell_idx) == len(embedding_raw):
            embedding = X_to_GPU(embedding_raw, device=device_ids[0])
            cell_indices = cp.asarray(flat_cell_idx, dtype=cp.int32)
            sample_idx = cell_indices
        else:
            if isinstance(embedding_raw, cp.ndarray):
                with embedding_raw.device:
                    selected = embedding_raw[cp.asarray(flat_cell_idx)]
            else:
                selected = np.asarray(embedding_raw)[flat_cell_idx]
            embedding = X_to_GPU(selected, device=device_ids[0])
            cell_indices = cp.arange(len(embedding), dtype=cp.int32)
            sample_idx = None

        # Deduplicate canonical pairs (i, j) with i < j
        canon_to_flat: dict[tuple[int, int], int] = {}
        pair_left: list[int] = []
        pair_right: list[int] = []
        for idx_a, idx_b in contrast_pairs:
            if idx_a == idx_b:
                continue
            canon = (min(idx_a, idx_b), max(idx_a, idx_b))
            if canon not in canon_to_flat:
                canon_to_flat[canon] = len(canon_to_flat)
                pair_left.append(canon[0])
                pair_right.append(canon[1])

        flat = self._solve_pairs(
            embedding,
            cat_offsets,
            cell_indices,
            pair_left,
            pair_right,
            device_ids=device_ids,
            sample_idx=sample_idx,
        )
        flat_cpu = flat.get()

        distances = np.empty(len(contrast_pairs), dtype=flat_cpu.dtype)
        for n, (idx_a, idx_b) in enumerate(contrast_pairs):
            if idx_a == idx_b:
                distances[n] = 0.0
                continue
            canon = (min(idx_a, idx_b), max(idx_a, idx_b))
            distances[n] = flat_cpu[canon_to_flat[canon]]

        return distances

    def compute_distance(
        self,
        X: np.ndarray | cp.ndarray,
        Y: np.ndarray | cp.ndarray,
    ) -> float:
        emb, n_a, n_b = _two_array_embedding(X, Y)
        cat_offsets = cp.asarray([0, n_a, n_a + n_b], dtype=cp.int32)
        cell_indices = cp.arange(n_a + n_b, dtype=cp.int32)
        # Single pair (groups 0 and 1), smaller group oriented as rows.
        if n_a <= n_b:
            rows_h, cols_h, n_h, m_h = (0, 1, n_a, n_b)
        else:
            rows_h, cols_h, n_h, m_h = (1, 0, n_b, n_a)
        layout = _build_ragged_layout(
            cat_offsets,
            cell_indices,
            np.array([rows_h], dtype=np.int64),
            np.array([cols_h], dtype=np.int64),
            n_h=np.array([n_h], dtype=np.int64),
            m_h=np.array([m_h], dtype=np.int64),
        )
        cost = cp.empty(layout["total_cost"], dtype=emb.dtype)
        stream = cp.cuda.get_current_stream()
        _launch_build_cost(emb, layout, cost, stream.ptr)
        st = make_state(layout, cost, epsilon_scale=self.epsilon_scale)
        run_async(
            [{"dev": cp.cuda.runtime.getDevice(), "stream": stream, "state": st}],
            max_iter=self.max_iter,
            tol=self.tol,
            check_every=DEFAULT_CHECK_EVERY,
            omega=self.relaxation,
        )
        if not bool(st["conv"].all().get()):
            self._warn_not_converged()
        return float(finalize(st)[0])

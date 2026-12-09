"""Batched log-domain Sinkhorn solver over a ragged (flat, no-padding) layout.

Pairs of point clouds are stored flat with per-pair int64 offsets; the CUDA
kernels build the costs and solve a whole batch at once using two adaptive
tiers (L2-resident block-per-pair and active-pair compacted multi-block). The
per-pair return matches OTT-JAX's
``reg_ot_cost = f@a + g@b + eps*(log n_a + log n_b)`` for uniform marginals.
"""

from __future__ import annotations

import cupy as cp
import numpy as np

from rapids_singlecell._cuda import _sinkhorn_cuda as _sk

# Defaults match OTT-JAX/pertpy (eps scale 0.05, max_iter 2000). tol is our
# potential-change criterion, not OTT's marginal threshold; 1e-4 gives ~5e-6
# reg_ot_cost accuracy (tighter than OTT's default), so don't loosen it.
DEFAULT_EPSILON_SCALE = 0.05
DEFAULT_MAX_ITER = 2000
DEFAULT_TOL = 1e-4
DEFAULT_CHECK_EVERY = 20
DEFAULT_RELAXATION = 1.0
EPSILON_FLOOR = 1e-12
# Max iterations per Tier-1 (L2-resident block-per-pair) launch before
# spilling non-converging stragglers to multi-block Tier 2.
BLOCK_FG_CHUNK_TARGET = 400
# Thresholds and launch parameters for multi-block auto_eps.
AUTO_EPS_MULTI_MAX_B = 64
AUTO_EPS_MULTI_MIN_COST = 2_000_000
AUTO_EPS_MIN_BLOCKS_PER_PAIR = 2
AUTO_EPS_BASE_BLOCKS_PER_PAIR = 64
AUTO_EPS_MAX_BLOCKS_PER_PAIR = 256
AUTO_EPS_TARGET_TOTAL_BLOCKS = 256
AUTO_EPS_MIN_ELEMS_PER_BLOCK = 131_072
AUTO_EPS_PARTIAL_FIELDS = 3

# Tier-1 (L2-resident block-per-pair) dispatch thresholds and L2 budgeting.
TIER1_MIN_PAIR_L2_BYTES = 512 * 1024
TIER1_MIN_PAIRS = 16
TIER1_MIN_PAIRS_SM_DIV = 2
TIER1_FULL_ITER_SM_MULT = 4
TIER1_L2_BUDGET_PCT = 85
TIER1_MAX_BLOCKS_PER_SM = 4

# Tier-2 (active-pair compacted) kernel-config and re-compaction thresholds.
FLOAT32_ITEMSIZE = 4
G_COL_TILE_F32_NARROW = 16
G_COL_TILE_F32_WIDE = 32
G_COL_NARROW_COLS_PER_SM_F32 = 64
G_COL_TILE_F64_NARROW = 8
G_COL_TILE_F64_WIDE = 16
G_COL_NARROW_COLS_PER_SM_F64 = 32
F_ROW_THREADS_WARP = 32
F_ROW_THREADS_BLOCK = 256
F_ROW_THREADS_WIDE = 512
F_ROW_WARP_MAX_M = 256
F_ROW_WIDE_MIN_M = 2048
TIER2_RECOMPACT_NUM = 4
TIER2_RECOMPACT_DEN = 5


def make_state(layout: dict, cost: cp.ndarray, *, epsilon_scale: float) -> dict:
    """Build per-pair solver state (auto-eps + potentials) on the current device."""
    dtype = cost.dtype
    if dtype not in (cp.float32, cp.float64):
        raise TypeError(f"Sinkhorn supports float32/float64; got {dtype}")
    n = layout["n"]
    m = layout["m"]
    B = int(layout["B"])
    total_rows = int(layout["total_rows"])
    total_cols = int(layout["total_cols"])

    eps = cp.empty(B, dtype=dtype)
    log_a = cp.empty(B, dtype=dtype)
    log_b = cp.empty(B, dtype=dtype)
    conv = cp.empty(B, dtype=cp.int32)
    sp = cp.cuda.get_current_stream().ptr
    multi = 0 < B < AUTO_EPS_MULTI_MAX_B and cost.size >= AUTO_EPS_MULTI_MIN_COST
    if multi:
        target_blocks = AUTO_EPS_TARGET_TOTAL_BLOCKS // B
        base_blocks = min(
            AUTO_EPS_BASE_BLOCKS_PER_PAIR,
            max(AUTO_EPS_MIN_BLOCKS_PER_PAIR, target_blocks),
        )
        work_blocks = min(
            AUTO_EPS_MAX_BLOCKS_PER_PAIR,
            target_blocks,
            cost.size // (B * AUTO_EPS_MIN_ELEMS_PER_BLOCK),
        )
        blocks = max(base_blocks, work_blocks)
    else:
        blocks = 1
    partials = cp.empty(AUTO_EPS_PARTIAL_FIELDS * B * blocks, dtype=cp.float64) if multi else None
    _sk.auto_eps(
        cost,
        layout["cost_off"],
        n,
        m,
        float(epsilon_scale),
        float(EPSILON_FLOOR),
        eps,
        log_a,
        log_b,
        conv,
        partials=partials,
        blocks_per_pair=blocks,
        stream=sp,
    )

    return {
        "cost": cost,
        "cost_off": layout["cost_off"],
        "f_off": layout["f_off"],
        "g_off": layout["g_off"],
        "n": n,
        "m": m,
        "n_h": layout["n_h"],
        "m_h": layout["m_h"],
        "log_a": log_a,
        "log_b": log_b,
        "eps": eps,
        "B": B,
        "dtype": dtype,
        "f": cp.zeros(total_rows, dtype=dtype),
        "g": cp.zeros(total_cols, dtype=dtype),
        "conv": conv,
    }


_STATE_KERNEL_KEYS = ("cost", "cost_off", "n", "m", "f", "f_off", "g", "g_off", "eps", "log_a", "log_b", "conv")


def _state_kernel_args(st: dict) -> tuple:
    return tuple(st[k] for k in _STATE_KERNEL_KEYS)


def finalize(st) -> cp.ndarray:
    """Per-pair reg_ot_cost from the converged potentials (current stream)."""
    reg = cp.empty(st["B"], dtype=st["dtype"])
    sp = cp.cuda.get_current_stream().ptr
    _sk.finalize(st["f"], st["f_off"], st["n"], st["g"], st["g_off"], st["m"], st["eps"], reg, sp)
    return reg


def _expand_slots(active: np.ndarray, counts: np.ndarray, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    counts64 = np.asarray(counts, dtype=np.int64)
    total = int(counts64.sum())
    pairs = np.repeat(active, counts64)
    offsets = np.cumsum(counts64, dtype=np.int64) - counts64
    local = np.arange(total, dtype=np.int64) - np.repeat(offsets, counts64)
    if stride != 1:
        local *= stride
    return pairs, local.astype(np.int32)


def _build_compacted_schedule(
    active: np.ndarray,
    n_h: np.ndarray,
    m_h: np.ndarray,
    *,
    itemsize: int,
    sm_count: int,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray, int, int]:
    """Build compacted Tier-2 column-tile and row-slot schedules on current device."""
    n_act64 = n_h[active].astype(np.int64)
    m_act64 = m_h[active].astype(np.int64)
    total_cols = int(m_act64.sum())
    total_rows = int(n_act64.sum())
    max_m = int(m_act64.max()) if len(m_act64) > 0 else 0

    if itemsize == FLOAT32_ITEMSIZE:
        g_col_tile = (
            G_COL_TILE_F32_NARROW if total_cols < sm_count * G_COL_NARROW_COLS_PER_SM_F32 else G_COL_TILE_F32_WIDE
        )
    else:
        g_col_tile = (
            G_COL_TILE_F64_NARROW if total_cols < sm_count * G_COL_NARROW_COLS_PER_SM_F64 else G_COL_TILE_F64_WIDE
        )

    n_gtiles = (m_act64 + g_col_tile - 1) // g_col_tile
    g_tile_pair, g_tile_j0 = _expand_slots(active, n_gtiles, stride=g_col_tile)
    f_row_pair, f_row_idx = _expand_slots(active, n_act64)

    if max_m <= F_ROW_WARP_MAX_M:
        f_row_threads = F_ROW_THREADS_WARP
    elif total_rows < sm_count and max_m > F_ROW_WIDE_MIN_M:
        f_row_threads = F_ROW_THREADS_WIDE
    else:
        f_row_threads = F_ROW_THREADS_BLOCK

    packed_d = cp.asarray(np.concatenate((active, g_tile_pair, g_tile_j0, f_row_pair, f_row_idx), dtype=np.int32))
    o1, n_gt, n_fr = len(active), len(g_tile_pair), len(f_row_pair)
    o2, o3, o4 = o1 + n_gt, o1 + 2 * n_gt, o1 + 2 * n_gt + n_fr
    return packed_d[:o1], packed_d[o1:o2], packed_d[o2:o3], packed_d[o3:o4], packed_d[o4:], g_col_tile, f_row_threads


def _handoff_fg(w: dict, conv_h: np.ndarray) -> None:
    """Merge unconverged Tier-1 stragglers into ``w['active']``."""
    fg_ids = w["fg_handoff"]
    fg_rem = fg_ids[conv_h[fg_ids] == 0]
    active = w["active"]
    w["active"] = np.concatenate((active, fg_rem)) if len(active) > 0 else fg_rem
    w["it"] = w["fg_until"]
    w["fg_handoff"] = None
    w["cached_sched"] = None


def run_async(units, *, max_iter, tol, check_every, omega=DEFAULT_RELAXATION):
    """Run the Sinkhorn loop across ``units`` (one per device) asynchronously.

    Dispatches L2-eligible pairs to the persistent block-per-pair solver
    (Tier 1) up front so oversized outliers do not force small pairs out of L2,
    then advances remaining pairs and any unconverged stragglers via
    active-pair compacted multi-block Sinkhorn (Tier 2) until every pair
    converges. Host-to-device staging is separated from kernel launches across
    all devices so multi-GPU execution overlaps fully.
    """
    cev = max(int(check_every), 1)
    max_iter = int(max_iter)
    if max_iter <= 0 or not units:
        return

    tier1_target = max(cev, (BLOCK_FG_CHUNK_TARGET // cev) * cev)
    work: list[dict] = []
    fg_staged: list[tuple[dict, cp.ndarray, cp.ndarray, int, int, int]] = []

    # Partition pairs and stage Tier-1 pair lists across all devices before
    # launching any kernels.
    for u in units:
        dev = u["dev"]
        stream = u["stream"]
        st = u["state"]
        B = st["B"]
        if B == 0:
            continue
        itemsize = cp.dtype(st["dtype"]).itemsize
        sm_count, l2_bytes, fg_smem_f32, fg_smem_f64 = _sk.device_limits(dev)
        fg_smem = fg_smem_f32 if itemsize == FLOAT32_ITEMSIZE else fg_smem_f64

        n_h = np.asarray(st["n_h"], dtype=np.int32)
        m_h = np.asarray(st["m_h"], dtype=np.int32)
        n64 = n_h.astype(np.int64)
        m64 = m_h.astype(np.int64)
        valid_mask = (n64 > 0) & (m64 > 0)
        fg_need = (n64 + m64) * itemsize
        cost_bytes = n64 * m64 * itemsize
        max_pair_l2 = max(l2_bytes // max(sm_count, 1), TIER1_MIN_PAIR_L2_BYTES)
        fg_mask = valid_mask & (fg_need <= fg_smem) & (cost_bytes <= max_pair_l2)
        fg_ids = np.flatnonzero(fg_mask).astype(np.int32)
        other_ids = np.flatnonzero(valid_mask & ~fg_mask).astype(np.int32)

        use_fg = len(fg_ids) >= max(sm_count // TIER1_MIN_PAIRS_SM_DIV, TIER1_MIN_PAIRS)
        if use_fg:
            fg_steps = (
                max_iter
                if (itemsize == FLOAT32_ITEMSIZE and len(fg_ids) >= sm_count * TIER1_FULL_ITER_SM_MULT)
                else min(tier1_target, max_iter)
            )
            avg_bytes = max(int(cost_bytes[fg_ids].mean()), 1)
            l2_blocks = max(sm_count, int((l2_bytes * TIER1_L2_BUDGET_PCT // 100) // avg_bytes))
            grid_blocks = min(len(fg_ids), min(l2_blocks, sm_count * TIER1_MAX_BLOCKS_PER_SM))
            has_handoff = fg_steps < max_iter
            with cp.cuda.Device(dev), stream:
                fg_ids_d = cp.asarray(fg_ids, dtype=cp.int32)
                counter_d = cp.empty(1, dtype=cp.int32)
            active = other_ids
            fg_handoff = fg_ids if has_handoff else None
            fg_until = fg_steps if has_handoff else 0
        else:
            active = np.flatnonzero(valid_mask).astype(np.int32)
            fg_handoff = None
            fg_until = 0

        entry = {
            "dev": dev,
            "stream": stream,
            "state": st,
            "n_h": n_h,
            "m_h": m_h,
            "itemsize": itemsize,
            "sm_count": sm_count,
            "active": active,
            "it": 0,
            "fg_handoff": fg_handoff,
            "fg_until": fg_until,
            "f_prev": None,
            "g_prev": None,
            "cached_active_len": 0,
            "cached_sched": None,
        }
        work.append(entry)
        if use_fg:
            fg_staged.append((entry, fg_ids_d, counter_d, int(fg_need[fg_ids].max()), grid_blocks, fg_steps))

    # Launch Tier 1 across all devices back-to-back.
    for w, fg_ids_d, counter_d, smem_bytes, grid_blocks, fg_steps in fg_staged:
        args = _state_kernel_args(w["state"])
        sp = w["stream"].ptr
        with cp.cuda.Device(w["dev"]), w["stream"]:
            _sk.solve_block_fg(
                fg_ids_d, counter_d, *args, fg_steps, cev, float(tol), float(omega), smem_bytes, grid_blocks, sp
            )

    # For devices where all pairs went to Tier 1 with a straggler handoff,
    # synchronize after all devices launched so multi-GPU Tier 1 runs concurrently.
    for w in work:
        if w["fg_handoff"] is not None and len(w["active"]) == 0:
            with cp.cuda.Device(w["dev"]):
                conv_h = w["state"]["conv"].get(stream=w["stream"])
                _handoff_fg(w, conv_h)

    while True:
        # Phase 1: Stage H2D active schedules on all devices before launching.
        staged: list[tuple[dict, tuple, int]] = []
        for w in work:
            active = w["active"]
            if len(active) == 0 or w["it"] >= max_iter:
                continue
            dev = w["dev"]
            stream = w["stream"]
            st = w["state"]
            target_it = w["fg_until"] if w["fg_handoff"] is not None else max_iter
            rem = target_it - w["it"]
            steps = min(cev, rem)

            with cp.cuda.Device(dev), stream:
                if w["f_prev"] is None:
                    w["f_prev"] = cp.empty_like(st["f"])
                    w["g_prev"] = cp.empty_like(st["g"])
                if (
                    w["cached_sched"] is None
                    or len(active) * TIER2_RECOMPACT_DEN <= w["cached_active_len"] * TIER2_RECOMPACT_NUM
                    or (len(active) == 1 and w["cached_active_len"] != 1)
                ):
                    w["cached_sched"] = _build_compacted_schedule(
                        active,
                        w["n_h"],
                        w["m_h"],
                        itemsize=w["itemsize"],
                        sm_count=w["sm_count"],
                    )
                    w["cached_active_len"] = len(active)
                staged.append((w, w["cached_sched"], steps))

        if not staged:
            break

        # Phase 2: Launch Tier-2 compacted kernels across all devices back-to-back.
        for w, sched, steps in staged:
            dev, stream = w["dev"], w["stream"]
            act_d, g_pair_d, g_j0_d, f_pair_d, f_idx_d, g_col_tile, f_row_threads = sched
            args = _state_kernel_args(w["state"])
            fp, gp = w["f_prev"], w["g_prev"]
            sp = stream.ptr
            with cp.cuda.Device(dev), stream:
                _sk.solve_compacted(
                    act_d,
                    g_pair_d,
                    g_j0_d,
                    f_pair_d,
                    f_idx_d,
                    *args,
                    fp,
                    gp,
                    steps,
                    float(tol),
                    float(omega),
                    g_col_tile,
                    f_row_threads,
                    sp,
                )
            w["it"] += steps

        # Phase 3: Sync and compact active pairs.
        for w, _, _ in staged:
            with cp.cuda.Device(w["dev"]):
                conv_h = w["state"]["conv"].get(stream=w["stream"])
                active = w["active"]
                w["active"] = active[conv_h[active] == 0]
                if w["fg_handoff"] is not None and (w["it"] >= w["fg_until"] or len(w["active"]) == 0):
                    _handoff_fg(w, conv_h)

    # Ensure all streams (including Tier-1-only devices) complete before return.
    for w in work:
        with cp.cuda.Device(w["dev"]):
            w["stream"].synchronize()

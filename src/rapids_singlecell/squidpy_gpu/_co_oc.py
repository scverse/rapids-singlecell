from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np

from rapids_singlecell._cuda import _cooc_cuda as _co
from rapids_singlecell._utils import (
    _copies_on_device,
    _copy_to_device,
    _sum_on_device,
    parse_device_ids,
)

from ._spatial_data import _extract_adata
from ._utils import _assert_categorical_obs, _assert_spatial_basis

if TYPE_CHECKING:
    from anndata import AnnData
    from spatialdata import SpatialData

# CuPy's batched scan uses 32-bit indices and can pad each row to twice its width.
_MAX_SCAN_ELEMENTS = 1 << 30


def co_occurrence(
    adata: AnnData | SpatialData,
    cluster_key: str,
    *,
    table_key: str | None = None,
    spatial_key: str = "spatial",
    interval: int | np.ndarray | cp.ndarray = 50,
    multi_gpu: bool | list[int] | str | None = None,
    copy: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Compute co-occurrence probability of clusters.

    Parameters
    ----------
    adata
        Annotated data matrix or a SpatialData object containing the selected table.
    table_key
        Key in ``SpatialData.tables``; required for SpatialData input.
        All reads and writes use this table; ignored for AnnData input.
    cluster_key
        Key for the cluster labels.
    spatial_key
        Key for the 2D spatial coordinate matrix.
    interval
        Distances interval at which co-occurrence is computed. If :class:`int`, uniformly spaced interval
        of the given size will be used.
    multi_gpu
        GPU selection:
        - None: Use all GPUs if available (default)
        - True: Use all available GPUs
        - False: Use only the current GPU
        - list[int]: Use specific GPU IDs (e.g., [0, 2])
        - str: Comma-separated GPU IDs (e.g., "0,2")
    copy
        If ``True``, return the co-occurrence probability and the distance thresholds intervals.

    Returns
    -------
    If ``copy = True``, returns the co-occurrence probability and the distance thresholds intervals.

    Otherwise, modifies the ``adata`` with the following keys:

        - :attr:`anndata.AnnData.uns` ``['{cluster_key}_co_occurrence']['occ']`` - the co-occurrence probabilities
          across interval thresholds.
        - :attr:`anndata.AnnData.uns` ``['{cluster_key}_co_occurrence']['interval']`` - the distance thresholds
          computed at ``interval``.
    """
    adata = _extract_adata(adata, table_key=table_key)

    _assert_categorical_obs(adata, key=cluster_key)
    _assert_spatial_basis(adata, key=spatial_key)
    device_ids = parse_device_ids(multi_gpu=multi_gpu)
    raw_spatial = adata.obsm[spatial_key]
    if isinstance(raw_spatial, cp.ndarray) and raw_spatial.device.id in device_ids:
        prep_device = raw_spatial.device.id
    else:
        prep_device = device_ids[0]

    with cp.cuda.Device(prep_device):
        spatial = _to_device_array(raw_spatial, prep_device, dtype=cp.float32, order="C")
        if spatial.ndim != 2 or spatial.shape[0] == 0 or spatial.shape[1] != 2:
            raise ValueError(f"Expected nonempty 2D spatial coordinates of shape (n_cells, 2), found {spatial.shape}.")
        clusters = adata.obs[cluster_key]
        if clusters.hasnans:
            raise KeyError(f"Missing cluster label in adata.obs[{cluster_key!r}]")
        if isinstance(interval, (int, np.integer)):
            thresh_min, thresh_max = _find_min_max(spatial)
            interval = cp.linspace(thresh_min, thresh_max, num=int(interval), dtype=np.float32)
        else:
            interval = _to_device_array(interval, prep_device, dtype=cp.float32)
            if interval.ndim != 1:
                raise ValueError("Expected a one-dimensional array of distance thresholds.")
            interval = cp.sort(interval)
        if len(interval) <= 1:
            raise ValueError(f"Expected interval to be of length `>= 2`, found `{len(interval)}`.")

        codes = clusters.cat.codes.to_numpy()
        k = int(codes.max()) + 1
        labs = cp.asarray(codes, dtype=cp.int32)
        thresholds = cp.square(interval[1:])
        # Squaring can reverse the radius order. NaN radii match no distances.
        thresholds = cp.where(cp.isnan(thresholds), cp.float32(-1), thresholds)
        order = cp.argsort(thresholds)
        counts = _count_spatial_tiles(spatial, labs, thresholds[order], k, device_ids)
        out = cp.empty(counts.shape, dtype=cp.float32)
        marginals = cp.empty((len(order), k), dtype=cp.float32)
        _co.normalize(counts, order, marginals, out, cp.cuda.get_current_stream().ptr)
        out, interval = out.get(), interval.get()
    if copy:
        return out, interval

    adata.uns[f"{cluster_key}_co_occurrence"] = {"occ": out, "interval": interval}
    return None


def _pointer_memory_type(array: cp.ndarray) -> int:
    return cp.cuda.runtime.pointerGetAttributes(array.data.ptr).type


def _match_allocator(array: cp.ndarray, *, dtype=None, order: str = "K") -> cp.ndarray:
    if array.data.ptr != 0:
        probe = cp.empty(1, dtype=cp.uint8)
        if _pointer_memory_type(array) != _pointer_memory_type(probe):
            return cp.array(array, dtype=dtype, order=order, copy=True)
    return cp.asarray(array, dtype=dtype, order=order)


def _to_device_array(array, device: int, *, dtype, order: str = "K") -> cp.ndarray:
    if isinstance(array, cp.ndarray) and array.device.id != device:
        with cp.cuda.Device(array.device.id):
            array = cp.asarray(array, dtype=dtype, order=order)
        return _copy_to_device(array, device)
    with cp.cuda.Device(device):
        if isinstance(array, cp.ndarray):
            return _match_allocator(array, dtype=dtype, order=order)
        return cp.asarray(array, dtype=dtype, order=order)


def _fmaf_sq_dist(dx: np.float32, dy: np.float32) -> np.float32:
    """Compute ``fmaf(dx, dx, dy * dy)`` in IEEE-754 float32 without double rounding."""
    if np.isnan(dx) or np.isnan(dy):
        return np.float32(np.nan)
    with np.errstate(over="ignore"):
        dy2 = np.float32(dy * dy)
    if not (np.isfinite(dx) and np.isfinite(dy2)):
        return np.float32(np.inf)
    a = float(dx) * float(dx)
    b = float(dy2)
    hi, lo = (a, b) if a >= b else (b, a)
    s = np.float64(hi + lo)
    e = lo - (float(s) - hi)
    if e != 0.0 and (int(s.view(np.uint64)) & 1) == 0:
        s = np.nextafter(s, np.float64(np.inf if e > 0.0 else -np.inf))
    with np.errstate(over="ignore"):
        return np.float32(s)


def _find_min_max(spatial: cp.ndarray) -> tuple[float, float]:
    finite = cp.all(cp.isfinite(spatial), axis=1)
    if not bool(cp.all(finite)):
        spatial = spatial[finite]
    if len(spatial) < 2:
        return 0.0, 0.0
    coord_sum = cp.sum(spatial, axis=1, dtype=cp.float64)
    min_idx, min_idx2 = cp.argpartition(coord_sum, min(2, len(spatial) - 1))[:2]
    max_idx = cp.argmax(coord_sum)
    p_min = spatial[min_idx].astype(cp.float64)
    p_min2 = spatial[min_idx2].astype(cp.float64)
    p_max = spatial[max_idx].astype(cp.float64)
    thres_max = float(cp.linalg.norm(p_min - p_max) / 2.0)
    thres_min = float(cp.linalg.norm(p_min - p_min2))
    low = np.float32(min(thres_min, thres_max))
    high = np.float32(max(thres_min, thres_max))
    if thres_min >= thres_max and np.isfinite(high):
        diff_f32 = (
            spatial[min_idx].astype(cp.float32, copy=False) - spatial[min_idx2].astype(cp.float32, copy=False)
        ).get()
        with np.errstate(over="ignore"):
            if len(diff_f32) == 2:
                d2_def = _fmaf_sq_dist(diff_f32[0], diff_f32[1])
            else:
                d2_def = np.float32(np.sum(np.square(diff_f32, dtype=np.float32), dtype=np.float32))
            if np.float32(high * high) < d2_def:
                if np.isfinite(d2_def):
                    high = max(high, np.float32(np.sqrt(float(d2_def))))
                while np.isfinite(high) and np.float32(high * high) < d2_def:
                    high = np.nextafter(high, np.float32(np.inf))
    return low, high


def _count_spatial_tiles(
    spatial: cp.ndarray,
    labs: cp.ndarray,
    thresholds: cp.ndarray,
    k: int,
    device_ids: list[int],
    *,
    within_categories: bool = False,
) -> cp.ndarray:
    """Count all unordered cell pairs by processing one triangle of spatially sorted tiles."""
    source_device = spatial.device.id
    with cp.cuda.Device(source_device):
        if spatial.ndim != 2 or spatial.shape[1] != 2:
            raise ValueError(f"Expected 2D spatial coordinates of shape (n_cells, 2), found {spatial.shape}.")
        shape = (k, len(thresholds)) if within_categories else (k, k, len(thresholds))
        if not len(labs) or not len(thresholds):
            return cp.zeros(shape, dtype=cp.uint64)
        spatial = _to_device_array(spatial, source_device, dtype=cp.float32, order="C")
        labs = _to_device_array(labs, source_device, dtype=cp.int32, order="C")
        thresholds = _to_device_array(thresholds, source_device, dtype=cp.float32, order="C")
        n = len(labs)
        max_int32 = np.iinfo(np.int32).max
        if n > max_int32:
            raise ValueError(f"Expected at most {max_int32} cells, found {n}.")
        dims = spatial.shape[1]
        cat_counts_cpu = cp.bincount(labs, minlength=k).get()
        tile_counts_cpu = (cat_counts_cpu.astype(np.int64) + (_co.TILE_WIDTH - 1)) // _co.TILE_WIDTH
        n_tiles = int(tile_counts_cpu.sum())
        both_cpu = np.zeros((2, k + 1), dtype=np.int32)
        np.cumsum(cat_counts_cpu, out=both_cpu[0, 1:])
        np.cumsum(tile_counts_cpu, out=both_cpu[1, 1:])
        max_cat_tiles = int(tile_counts_cpu.max()) if within_categories else 0
        both = cp.asarray(both_cpu)
        offsets, tile_offsets = both[0], both[1]

        keys = cp.empty(n, dtype=cp.uint64)
        lower = cp.empty(dims, dtype=cp.float32)
        upper = cp.empty(dims, dtype=cp.float32)
        stream = cp.cuda.get_current_stream().ptr
        _co.spatial_bounds(spatial, lower, upper, stream)
        _co.spatial_keys(spatial, labs, lower, upper, keys, stream)
        order = cp.argsort(keys)
        points = spatial[order]
        del keys, order
        tiles = cp.empty((n_tiles, _co.TILE_BYTES), dtype=cp.uint8)
        bounds = cp.empty((n_tiles, dims, 2), dtype=cp.float32)
        _co.build_tiles(points, offsets, tile_offsets, tiles, bounds, stream)
        n_super = (n_tiles + _co.SUPER_SIZE - 1) // _co.SUPER_SIZE
        super_bounds = cp.empty((n_super, dims, 2), dtype=cp.float32)
        _co.build_super_bounds(tiles, bounds, super_bounds, stream)

    device_ids = device_ids[:n_tiles]
    parts = []
    with ExitStack() as stack:
        inputs = (points, tiles, bounds, super_bounds, thresholds)
        replicas = [stack.enter_context(_copies_on_device(inputs, dev)) for dev in device_ids]
        for rank, (device, replica) in enumerate(zip(device_ids, replicas, strict=True)):
            with cp.cuda.Device(device):
                counts = cp.zeros(shape, dtype=cp.uint64)
                _co.count_tiles(
                    *replica,
                    counts,
                    rank,
                    len(device_ids),
                    cp.cuda.get_current_stream().ptr,
                    max_cat_tiles,
                )
                parts.append(counts)
    with cp.cuda.Device(source_device):
        counts = _sum_on_device(parts, source_device)
        rows = counts.reshape(-1, len(thresholds))
        rows_per_batch = max(1, _MAX_SCAN_ELEMENTS // len(thresholds))
        for start in range(0, len(rows), rows_per_batch):
            batch = rows[start : start + rows_per_batch]
            if rows_per_batch == 1:
                row = batch[0]
                cp.cumsum(row, out=row)
            else:
                cp.cumsum(batch, axis=-1, out=batch)
        return counts

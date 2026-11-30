"""Shared multi-GPU utilities for parallel computation across devices.

This module provides common utilities for distributing work across multiple GPUs,
following a 4-phase pattern:
1. Split - divide work (pairs) across devices
2. Transfer - async copy shared data to each device
3. Launch - run kernel on each device
4. Gather - aggregate results back

Used by: co_occurrence, spatial_autocorr, rank_genes_groups, the pertpy
distances and Harmony.
"""

from __future__ import annotations

import numbers
import warnings
from contextlib import contextmanager
from functools import cache
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np
from cupyx.scipy.sparse import csc_matrix, csr_matrix

if TYPE_CHECKING:
    from collections.abc import Sequence

# Cache for device attributes per device (lazy initialization)
_DEVICE_ATTRS_CACHE: dict[int, dict] = {}

_RELAY_BYTES = 1 << 23  # pinned chunk of copies through the host
_D2H, _H2D = cp.cuda.runtime.memcpyDeviceToHost, cp.cuda.runtime.memcpyHostToDevice
_CANARY = np.arange(1, 9, dtype=np.float64)
_CANARY_POISON = -_CANARY
# Kept as a fallback: drivers that reject peer copies of stream-ordered pool
# memory report "invalid argument".
_CUDA_ERROR_INVALID_VALUE = 1
_CUDA_ERROR_PEER_ACCESS_UNSUPPORTED = 217
_CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704
_CUDA_ERROR_PEER_ACCESS_NOT_ENABLED = 705
_CUDA_ERROR_TOO_MANY_PEERS = 711
_PEER_ERRORS = {
    _CUDA_ERROR_INVALID_VALUE,
    _CUDA_ERROR_PEER_ACCESS_UNSUPPORTED,
    _CUDA_ERROR_PEER_ACCESS_NOT_ENABLED,
    _CUDA_ERROR_TOO_MANY_PEERS,
}


@cache
def _peer_copy_works(destination: int, source: int) -> bool:
    """Return whether a peer copy arrives intact.

    Peer access is enabled in both directions first, so the canary takes the direct path that later copies (and
    Harmony's exchanges) use. Where the canary fails, the access this call enabled is disabled again and a warning
    names the pair, which then copies through the host.
    """
    if destination == source:
        return True
    runtime = cp.cuda.runtime
    if not (runtime.deviceCanAccessPeer(destination, source) and runtime.deviceCanAccessPeer(source, destination)):
        return False
    enabled, works, why = [], False, "the copies arrive corrupted"
    try:
        for device, peer in ((destination, source), (source, destination)):
            with cp.cuda.Device(device):
                try:
                    runtime.deviceEnablePeerAccess(peer)
                    enabled.append((device, peer))
                except runtime.CUDARuntimeError as error:
                    if error.status != _CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED:
                        raise
        with cp.cuda.Device(source):
            expected = cp.asarray(_CANARY, blocking=True)
        with cp.cuda.Device(destination):
            actual = cp.asarray(_CANARY_POISON, blocking=True)
            _copy_to_device_p2p(expected, destination, out=actual)
            works = bool(np.array_equal(cp.asnumpy(actual), _CANARY))
    except runtime.CUDARuntimeError as error:
        if error.status not in _PEER_ERRORS:
            raise
        why = f"status {error.status}"
    if not works:
        for device, peer in enabled:
            with cp.cuda.Device(device):
                try:
                    runtime.deviceDisablePeerAccess(peer)
                except runtime.CUDARuntimeError as error:
                    if error.status != _CUDA_ERROR_PEER_ACCESS_NOT_ENABLED:
                        raise
        warnings.warn(
            f"Peer copies from GPU {source} to GPU {destination} do not work ({why}); copying through the host.",
            UserWarning,
            stacklevel=2,
        )
    return works


def _peer_copies_work(devices: list[int]) -> bool:
    """Whether validated peer copies work between every ordered pair of ``devices``."""
    return all(_peer_copy_works(a, b) for a in devices for b in devices if a != b)


def _copy_target(source: cp.ndarray, destination: int, out: cp.ndarray | None) -> cp.ndarray:
    """``out`` checked against the contiguous ``source``, or a new array like it on ``destination`` (the current GPU)."""
    if out is None:
        return cp.empty_like(source)
    if (out.shape, out.strides, out.dtype, out.device.id) != (source.shape, source.strides, source.dtype, destination):
        raise ValueError("out must have the shape, layout and dtype of the array, on the destination GPU")
    return out


def _copy_to_device_p2p(array: cp.ndarray, destination: int, *, out: cp.ndarray | None = None) -> cp.ndarray:
    """Copy an array directly to another GPU, keeping its C or F layout (into ``out`` if given, of the same layout).

    The copy runs on the destination's current stream after the work on the
    source's current stream and has landed on return, so ``array`` may be
    released right away: CuPy's pool reuses a freed block on the stream it was
    allocated on, which nothing orders after the copy. cudaMemcpyPeerAsync also
    works for stream-ordered pool memory, which CuPy's generic cross-device
    copies reject.
    """
    with cp.cuda.Device(array.device.id):
        contiguous = array.flags.c_contiguous or array.flags.f_contiguous
        source = array if contiguous else cp.ascontiguousarray(array)
        ready = cp.cuda.Event(block=False, disable_timing=True)
        ready.record(cp.cuda.get_current_stream())
    with cp.cuda.Device(destination):
        stream = cp.cuda.get_current_stream()
        stream.wait_event(ready)
        out = _copy_target(source, destination, out)
        cp.cuda.runtime.memcpyPeerAsync(
            out.data.ptr,
            destination,
            source.data.ptr,
            source.device.id,
            source.nbytes,
            stream.ptr,
        )
        stream.synchronize()
    return out


def _copy_to_device_via_host(array: cp.ndarray, destination: int, *, out: cp.ndarray | None = None) -> cp.ndarray:
    """Copy an array to another GPU through two pinned host buffers, keeping its C or F layout (into ``out`` if given).

    One chunk of _RELAY_BYTES leaves its GPU while the previous one arrives. The copy has landed on return.
    """
    with cp.cuda.Device(array.device.id):
        if not (array.flags.c_contiguous or array.flags.f_contiguous):
            array = cp.ascontiguousarray(array)
        stream = cp.cuda.get_current_stream()
    with cp.cuda.Device(destination):
        out = _copy_target(array, destination, out)
        target = cp.cuda.get_current_stream()
    step = max(1, min(array.nbytes, _RELAY_BYTES))
    hosts, free = [cp.cuda.alloc_pinned_memory(step) for _ in range(2)], [None, None]
    for i, at in enumerate(range(0, array.nbytes, step)):
        size, host = min(step, array.nbytes - at), hosts[i % 2].ptr
        with cp.cuda.Device(array.device.id):
            if free[i % 2] is not None:
                stream.wait_event(free[i % 2])  # the buffer's last chunk arrived
            cp.cuda.runtime.memcpyAsync(host, array.data.ptr + at, size, _D2H, stream.ptr)
            ready = stream.record()
        with cp.cuda.Device(destination):
            target.wait_event(ready)
            cp.cuda.runtime.memcpyAsync(out.data.ptr + at, host, size, _H2D, target.ptr)
            free[i % 2] = target.record()
    with cp.cuda.Device(destination):
        target.synchronize()  # also frees the buffers
    return out


def _copy_to_device(array: cp.ndarray, destination: int, *, out: cp.ndarray | None = None) -> cp.ndarray:
    """``array`` on ``destination``: itself (ignoring ``out``) when it is already there, else a copy that has landed.

    Into ``out`` of the same layout if given, by a validated peer copy or through the host.
    """
    source = array.device.id
    if source == destination:
        return array
    if _peer_copy_works(destination, source):
        return _copy_to_device_p2p(array, destination, out=out)
    return _copy_to_device_via_host(array, destination, out=out)


def _device_sparse_from_arrays(X, data, indices, indptr, shape):
    """Build compressed GPU storage with the source's known canonicality and GPU index width."""
    compressed = csr_matrix if X.format == "csr" else csc_matrix
    result = compressed((data, indices, indptr), shape=shape, copy=False)
    wide_indices = indices.dtype == indptr.dtype == np.int64
    if isinstance(X.data, cp.ndarray) and wide_indices and result.indices.dtype != np.int64:
        # CuPyX can narrow int64 metadata when the values fit in int32.
        result.indices = indices[: result.data.size]
        result.indptr = indptr
    if getattr(X, "_has_canonical_format", False) and X.has_canonical_format:
        result.has_canonical_format = True
    return result


def _can_shard_device_csr(X):
    """Whether the sorted-row CUDA gather accepts this matrix's buffers."""
    if (
        not isinstance(X, csr_matrix)
        or X.dtype not in (np.float32, np.float64)
        or X.indices.dtype != X.indptr.dtype
        or X.indices.dtype not in (np.int32, np.int64)
        or max(X.shape[1], X.indptr.size) > np.iinfo(np.int32).max
        or not all(a.flags.c_contiguous for a in (X.data, X.indices, X.indptr))
    ):
        return False
    with X.data.device:
        return X.has_sorted_indices


def _device_csr_column_shard(X, start: int, stop: int):
    """Gather contiguous columns of a compatible sorted CSR on its owning GPU."""
    if start == 0 and stop == X.shape[1]:
        return X
    from rapids_singlecell._cuda import _wilcoxon_cuda as _wc

    with cp.cuda.Device(X.data.device.id):
        stream = cp.cuda.get_current_stream()
        local_indptr = cp.empty_like(X.indptr)
        local_nnz = _wc.csr_column_range_indptr_device(
            X.indices, X.indptr, local_indptr, col_start=start, col_stop=stop, stream=stream.ptr
        )
        local_data = cp.empty(local_nnz, dtype=X.data.dtype)
        local_indices = cp.empty(local_nnz, dtype=X.indices.dtype)
        _wc.csr_column_range_gather_device(
            X.data,
            X.indices,
            X.indptr,
            local_indptr,
            local_data,
            local_indices,
            col_start=start,
            col_stop=stop,
            stream=stream.ptr,
        )
        stream.synchronize()
        return _device_sparse_from_arrays(X, local_data, local_indices, local_indptr, (X.shape[0], stop - start))


@contextmanager
def _copies_on_device(arrays: Sequence[cp.ndarray], device: int):
    """Copy ``arrays`` to ``device``, keeping the copies alive while they are used.

    Releasing a cross-device copy before the work consuming it has finished can
    fault (``cudaErrorLaunchFailure``), so the current stream of ``device`` is
    synchronized before the copies are dropped. Use the copies inside the block.
    """
    with cp.cuda.Device(device):
        copies = [_copy_to_device(array, device) for array in arrays]
        try:
            yield copies
        finally:
            cp.cuda.get_current_stream().synchronize()


def _sum_on_device(arrays: list[cp.ndarray], device: int) -> cp.ndarray:
    """Sum ``arrays`` on ``device``, accumulating in place into one already there.

    Consumes the inputs. Remote arrays are copied one at a time, so the peak is
    the output plus one copy.
    """
    total = None
    for array in sorted(arrays, key=lambda a: a.device.id != device):
        with _copies_on_device([array], device) as (part,):
            if total is None:
                total = part
            else:
                total += part
        del part  # release before the next copy
    return total


def _concat_on_device(arrays: list[cp.ndarray], device: int, axis: int = 0) -> cp.ndarray:
    """Concatenate ``arrays`` on ``device``, holding one cross-device copy at a time."""
    shape = list(arrays[0].shape)
    shape[axis] = sum(array.shape[axis] for array in arrays)
    with cp.cuda.Device(device):
        out = cp.empty(shape, dtype=arrays[0].dtype)
    start = 0
    for array in arrays:
        stop = start + array.shape[axis]
        with _copies_on_device([array], device) as (part,):
            out[(slice(None),) * axis + (slice(start, stop),)] = part
        del part  # release before the next copy
        start = stop
    return out


def parse_device_ids(*, multi_gpu: bool | list[int] | str | None) -> list[int]:
    """Parse multi_gpu parameter into a list of device IDs.

    Parameters
    ----------
    multi_gpu
        GPU selection:
        - None or True: Use all available GPUs
        - False: Use only the current GPU
        - list[int]: Use specific GPU IDs (e.g., [0, 2])
        - str: Comma-separated GPU IDs (e.g., "0,2")

    Returns
    -------
    list[int]
        List of device IDs to use

    Raises
    ------
    ValueError
        If any specified device ID is invalid or out of range
    """
    n_available = cp.cuda.runtime.getDeviceCount()

    if multi_gpu is None or multi_gpu is True:
        return list(range(n_available))
    elif multi_gpu is False:
        return [cp.cuda.Device().id]
    elif isinstance(multi_gpu, str):
        device_ids = [int(x.strip()) for x in multi_gpu.split(",")]
    elif isinstance(multi_gpu, list):
        device_ids = multi_gpu
    else:
        raise ValueError(f"multi_gpu must be bool, list[int], or str, got {type(multi_gpu)}")

    # Validate device IDs
    if not all(isinstance(d, numbers.Integral) and not isinstance(d, bool) for d in device_ids):
        raise ValueError(f"multi_gpu device ids must be integers, got {device_ids}.")
    invalid_ids = [d for d in device_ids if d < 0 or d >= n_available]
    if invalid_ids:
        raise ValueError(f"Invalid GPU device ID(s): {invalid_ids}. Available devices: {list(range(n_available))}")

    if len(device_ids) == 0:
        raise ValueError("multi_gpu must specify at least one device")

    # Streams are keyed by device; a duplicate would drop a sync barrier
    return list(dict.fromkeys(device_ids))


def resolve_stream_devices(*, multi_gpu: bool | list[int] | str | None) -> list[int]:
    """Device ids of a run: the current device when ``multi_gpu`` is off (``None`` or ``False``)."""
    if multi_gpu is None or multi_gpu is False:
        return [cp.cuda.Device().id]
    return parse_device_ids(multi_gpu=multi_gpu)


def _get_device_attrs(device_id: int | None = None) -> dict:
    """Get device attributes for a specific device (cached per device).

    Parameters
    ----------
    device_id
        CUDA device ID. If None, uses current device.

    Returns
    -------
    dict
        Dictionary containing 'max_shared_mem' and 'cc_major' for the device.
    """
    if device_id is None:
        device_id = cp.cuda.Device().id

    if device_id not in _DEVICE_ATTRS_CACHE:
        with cp.cuda.Device(device_id):
            device = cp.cuda.Device()
            # compute_capability is a string like "120" for CC 12.0, or "86" for CC 8.6
            cc_str = str(device.compute_capability)
            cc_major = int(cc_str[:-1]) if len(cc_str) > 1 else int(cc_str)
            _DEVICE_ATTRS_CACHE[device_id] = {
                "max_shared_mem": device.attributes["MaxSharedMemoryPerBlock"],
                "cc_major": cc_major,
            }
    return _DEVICE_ATTRS_CACHE[device_id]


def _split_pairs(
    pair_left: cp.ndarray,
    pair_right: cp.ndarray,
    n_devices: int,
    group_sizes: cp.ndarray | None = None,
) -> list[tuple[cp.ndarray, cp.ndarray]]:
    """Split pairs across devices with load balancing.

    When group_sizes is provided, pairs are assigned to balance computational
    work (proportional to group_sizes[left] * group_sizes[right]) across devices.
    Without group_sizes, falls back to simple even splitting by count.

    Parameters
    ----------
    pair_left
        Left indices of pairs
    pair_right
        Right indices of pairs
    n_devices
        Number of devices to split across
    group_sizes
        Size of each group. If provided, enables work-based load balancing.

    Returns
    -------
    list
        List of (pair_left, pair_right) tuples for each device
    """
    n_pairs = len(pair_left)

    if n_pairs == 0:
        return [(cp.array([], dtype=cp.int32), cp.array([], dtype=cp.int32)) for _ in range(n_devices)]

    # Simple even split if no group sizes provided or single device
    if group_sizes is None or n_devices == 1:
        pairs_per_device = (n_pairs + n_devices - 1) // n_devices
        chunks = []
        for i in range(n_devices):
            start = i * pairs_per_device
            end = min(start + pairs_per_device, n_pairs)
            if start < n_pairs:
                chunks.append((pair_left[start:end], pair_right[start:end]))
            else:
                chunks.append((cp.array([], dtype=cp.int32), cp.array([], dtype=cp.int32)))
        return chunks

    # Load-balanced split based on work per pair
    # Off-diagonal (i != j): work = n_i * n_j
    # Diagonal (i == i): work = n_i * (n_i - 1) / 2  (within-group, no self-pairs)
    group_sizes = group_sizes.astype(cp.int64, copy=False)
    sizes_left = group_sizes[pair_left]
    sizes_right = group_sizes[pair_right]
    is_diagonal = pair_left == pair_right
    work = cp.where(
        is_diagonal,
        sizes_left * (sizes_left - 1) // 2,
        sizes_left * sizes_right,
    )
    cumulative_work = cp.cumsum(work)
    total_work = cumulative_work[-1]

    # Find split points at 1/n_devices, 2/n_devices, ... of total work
    targets = total_work * cp.arange(1, n_devices, dtype=cp.int64) // n_devices
    split_indices = cp.searchsorted(cumulative_work, targets, side="right").get()

    # Split arrays at those indices
    left_splits = cp.split(pair_left, split_indices)
    right_splits = cp.split(pair_right, split_indices)

    return list(zip(left_splits, right_splits, strict=False))


def _calculate_blocks_per_pair(num_pairs: int) -> int:
    """Calculate optimal blocks_per_pair based on workload.

    Targets ~300K total blocks for good GPU utilization.

    Parameters
    ----------
    num_pairs
        Number of pairs to process

    Returns
    -------
    int
        Optimal number of blocks per pair
    """
    TARGET_TOTAL_BLOCKS = 300_000
    MAX_BLOCKS_PER_PAIR = 32

    blocks_per_pair = max(1, (TARGET_TOTAL_BLOCKS + num_pairs - 1) // num_pairs)
    blocks_per_pair = min(blocks_per_pair, MAX_BLOCKS_PER_PAIR)

    return blocks_per_pair


def _create_category_index_mapping(cats: cp.ndarray, n_batches: int) -> tuple[cp.ndarray, cp.ndarray]:
    """Create a CSR-like data structure mapping categories to cell indices.

    Uses lexicographical sort to group cells by category.

    Parameters
    ----------
    cats
        Category labels for each cell (integers 0 to n_batches-1)
    n_batches
        Number of categories

    Returns
    -------
    cat_offsets
        Array of length n_batches+1 with start/end indices for each category
    cell_indices
        Array of cell indices sorted by category
    """
    cat_counts = cp.zeros(n_batches, dtype=cp.int32)
    cp.add.at(cat_counts, cats, 1)
    cat_offsets = cp.zeros(n_batches + 1, dtype=cp.int32)
    cp.cumsum(cat_counts, out=cat_offsets[1:])

    n_cells = cats.shape[0]
    indices = cp.arange(n_cells, dtype=cp.int32)

    cell_indices = cp.lexsort(cp.stack((indices, cats))).astype(cp.int32)
    return cat_offsets, cell_indices

from __future__ import annotations

import functools
import multiprocessing
import os
import warnings
from collections.abc import Sequence
from contextlib import ExitStack, suppress
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from distributed import Client

# A GPU with more memory than this already in use probably runs something else.
_BUSY_FRACTION = 0.1
# Initial pool of RMM's pool allocator (used with managed memory); the asynchronous one needs none.
_POOL_SIZE = 0.2


def start_cluster(
    gpus: Sequence[int] | str | None = None,
    *,
    threads_per_worker: int = 4,
    protocol: Literal["auto", "ucx", "ucxx", "tcp"] = "auto",
    pool_size: float | str = 0,
    max_pool_size: float | str | None = "auto",
    gpu_reads: bool | Literal["auto"] = "auto",
    **cluster_kwargs,
) -> Client:
    """Start a local Dask cluster with one worker per GPU, for out-of-core analysis.

    This only saves the setup: the result is a regular :class:`~distributed.Client`
    for a :class:`~dask_cuda.LocalCUDACluster`, which keeps running until you shut it down::

        client = rsc.dask.start_cluster()
        adata = rsc.io.read_lazy("data.zarr")
        ...
        client.close()
        client.cluster.close()  # stops the workers and the scheduler

    The defaults are chosen to work out of the box:

    * One worker per GPU with `threads_per_worker` threads:
      a few threads overlap reading chunks with computing on them;
      more mainly increase memory use.
    * Each worker allocates GPU memory with RMM's asynchronous allocator (``cudaMallocAsync``),
      using at most `max_pool_size` of the GPU, which leaves room for this process
      (e.g. for the PCA) and for decompressing chunks on the GPU. Workers keep the memory they used
      for reuse; ``client.restart()`` releases it (and drops the data persisted on the workers),
      e.g. before using the GPUs in this process.
      Unlike RMM's pool allocator, it does not fragment with the large chunks of out-of-core work.
      With CUDA managed memory (`rmm_managed_memory=True`), RMM's pool allocator is used.
    * Communication between workers (`protocol="auto"`): TCP when using RMM's asynchronous
      allocator (`rmm_async=True`, the default) or CUDA managed memory (`rmm_managed_memory=True`),
      since UCX CUDA IPC does not support either. With RMM's pool allocator (`pool_size > 0` or
      `rmm_async=False`, and `rmm_managed_memory=False`), UCX is selected automatically when
      `distributed_ucxx` is installed.
    * If zarr-kvikio is installed and the workers have KvikIO and nvCOMP, the workers read eligible zarr chunks
      into GPU memory with ``zarr_kvikio.dask.enable(client)``. This process keeps zarr-kvikio's codec pipeline
      selected (for the arrays opened here), with host buffers, until the client or cluster closes.

    Parameters
    ----------
    gpus
        GPUs to use, e.g. `[0, 1]` or `"0,1"`. Defaults to all visible GPUs.
    threads_per_worker
        Threads per worker.
    protocol
        Communication protocol between workers. `"auto"` selects `"tcp"` with
        `rmm_async=True` or `rmm_managed_memory=True`, and `"ucx"` with RMM's pool
        allocator (`pool_size > 0` or `rmm_async=False`) when `distributed_ucxx` is
        installed.
    pool_size
        Initial reservation as a fraction of GPU memory (e.g. `0.2`), bytes, or a string
        like `"20GB"`. A nonzero size selects RMM's pool allocator. The pool allocator
        defaults to `0.2` and the asynchronous allocator reserves nothing up front.
        On GPUs that share system RAM, fractions for both pool sizes use the total
        system memory available to Dask.
    max_pool_size
        Maximum pool size per worker, in the same units as `pool_size`. `"auto"` uses
        75% of GPU memory, or no limit with managed memory or when `pool_size` exceeds
        75%. Use `0` or `None` for no limit.
    gpu_reads
        `"auto"` enables GPU reads when the workers support them. `True` requires the
        GPU I/O dependencies and raises :class:`ImportError` if they are missing.
        `False` leaves the Zarr configuration alone.
    **cluster_kwargs
        Passed on to :class:`~dask_cuda.LocalCUDACluster`.

    Returns
    -------
    A :class:`~distributed.Client` connected to the cluster (`client.cluster`).
    """
    if getattr(multiprocessing.current_process(), "_inheriting", False):
        # Dask starts workers by running the main script again (multiprocessing "spawn"),
        # so an unguarded `start_cluster()` in a script would start clusters in its own workers.
        msg = (
            "`rapids_singlecell.dask.start_cluster()` was called while a Dask worker process was starting, "
            "so the workers could not start. In a script, start the cluster under "
            "`if __name__ == '__main__':`."
        )
        raise RuntimeError(msg)
    try:
        from dask_cuda import LocalCUDACluster
        from dask_cuda.utils import has_device_memory_resource, parse_device_bytes
        from distributed import Client
    except ImportError as e:
        msg = "`rapids_singlecell.dask.start_cluster` needs `dask-cuda` (`pip install dask-cuda`)."
        raise ImportError(msg) from e
    from rapids_singlecell.dask import _sizeof
    from rapids_singlecell.io._config import enable_worker_gpu_reads

    if not (isinstance(gpu_reads, bool) or gpu_reads == "auto"):
        msg = '`gpu_reads` must be "auto", True, or False.'
        raise ValueError(msg)

    devices = _devices(gpus)
    for native, param in (("rmm_pool_size", "pool_size"), ("rmm_maximum_pool_size", "max_pool_size")):
        if native in cluster_kwargs:
            msg = f"Use `{param}` instead of `{native}`."
            raise TypeError(msg)
    if devices is not None and "CUDA_VISIBLE_DEVICES" in cluster_kwargs:
        msg = "Pass either `gpus` or `CUDA_VISIBLE_DEVICES`, not both."
        raise TypeError(msg)

    _warn_if_busy(devices)
    device_indices = _selected_device_indices(devices, cluster_kwargs)
    managed = cluster_kwargs.get("rmm_managed_memory", False)
    auto_max = max_pool_size == "auto"
    if auto_max:
        max_pool_size = None if managed else 0.75
    default_pool = _POOL_SIZE
    if not has_device_memory_resource():
        # Dask-CUDA only accepts byte sizes when the GPU shares system RAM.
        from distributed.system import MEMORY_LIMIT

        default_pool = int(_POOL_SIZE * MEMORY_LIMIT)
        pool_size = _shared_memory_bytes(pool_size, MEMORY_LIMIT)
        if max_pool_size is not None:
            max_pool_size = _shared_memory_bytes(max_pool_size, MEMORY_LIMIT)
    if (
        isinstance(pool_size, str)
        and parse_device_bytes(pool_size, device_index=device_indices[0] if device_indices else 0) is None
    ):
        pool_size = 0
    # RMM's pool allocator fragments with large chunks; managed memory needs it
    use_async = cluster_kwargs.setdefault("rmm_async", not (managed or pool_size))
    if use_async and pool_size:
        msg = "An initial pool_size requires rmm_async=False."
        raise ValueError(msg)
    initial_pool = None if use_async else pool_size or default_pool
    if initial_pool is not None and max_pool_size is not None:
        for device_index in device_indices:
            initial_bytes = parse_device_bytes(initial_pool, device_index=device_index)
            max_bytes = parse_device_bytes(max_pool_size, device_index=device_index)
            if initial_bytes is not None and max_bytes is not None and initial_bytes > max_bytes:
                if auto_max:
                    max_pool_size = None
                    break
                msg = (
                    f"`pool_size` ({initial_pool!r}) cannot exceed `max_pool_size` ({max_pool_size!r}) "
                    f"on GPU {device_index}."
                )
                raise ValueError(msg)
    if protocol == "auto":
        # UCX CUDA IPC does not work with CUDA managed memory or cudaMallocAsync (rmm_async)
        ucx = find_spec("distributed_ucxx") is not None
        protocol = "ucx" if ucx and not managed and not use_async else "tcp"
    elif protocol in {"ucx", "ucxx"}:
        if use_async:
            warnings.warn(
                f'protocol="{protocol}" with rmm_async=True disables UCX CUDA IPC and falls back '
                'to slow host-staged TCP transfers. Use protocol="tcp" (the default with '
                "rmm_async=True), or pass a nonzero pool_size / rmm_async=False for fast UCX.",
                UserWarning,
                stacklevel=2,
            )
        if managed:
            warnings.warn(
                f'protocol="{protocol}" with rmm_managed_memory=True is incompatible with UCX CUDA IPC '
                'and falls back to slow host-staged TCP transfers. Use protocol="tcp" or '
                'protocol="auto" (which selects TCP with rmm_managed_memory=True).',
                UserWarning,
                stacklevel=2,
            )
    cluster_kwargs.setdefault("rmm_allocator_external_lib_list", ["cupy"])
    local_cluster = LocalCUDACluster(
        **({"CUDA_VISIBLE_DEVICES": ",".join(map(str, devices))} if devices is not None else {}),
        threads_per_worker=threads_per_worker,
        protocol=protocol,
        rmm_pool_size=initial_pool,
        rmm_maximum_pool_size=max_pool_size,
        **cluster_kwargs,
    )
    with ExitStack() as cleanup:
        cleanup.callback(local_cluster.close)
        client = Client(local_cluster)
        cleanup.callback(client.close)
        _wait_for_workers(client, len(local_cluster.worker_spec))
        client.register_worker_callbacks(setup=_sizeof.register)
        if (
            gpu_reads is not False
            and (gpu_reads_config := enable_worker_gpu_reads(client, required=gpu_reads is True)) is not None
        ):
            _restore_on_close(client, local_cluster, gpu_reads_config)
        cleanup.pop_all()  # the caller now owns the client and cluster
    return client


def _shared_memory_bytes(size: float | str, total: int) -> float | str:
    """Resolve fractions against system memory, preserving Dask-CUDA byte sizes."""
    # Dask-CUDA treats 1 and "1" as bytes, but 1.0 and "1.0" as fractions.
    if not isinstance(size, float) and size in (1, "1"):
        return size
    with suppress(TypeError, ValueError):
        fraction = float(size)
        if 0 < fraction <= 1:
            return int(fraction * total)
    return size


def _restore_on_close(client: Client, cluster: Any, config_set: AbstractContextManager[object]) -> None:
    """Undo ``zarr_kvikio.dask.enable`` when the client or cluster closes."""
    undone = False

    def undo() -> None:
        nonlocal undone
        if undone:
            return
        undone = True
        with suppress(Exception):
            config_set.__exit__(None, None, None)

    def wrap(fn: Any) -> Any:
        @functools.wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            undo()
            return fn(*args, **kwargs)

        return wrapped

    for obj, attr in ((client, "close"), (client, "shutdown"), (cluster, "close")):
        setattr(obj, attr, wrap(getattr(obj, attr)))


def _wait_for_workers(client: Client, n: int, timeout: float = 60) -> None:
    """Make sure every worker started: Dask carries on with fewer, which then just waits."""
    try:
        client.wait_for_workers(n, timeout=timeout)
    except TimeoutError:
        started = len(client.scheduler_info()["workers"])
        msg = (
            f"Only {started} of {n} Dask workers started, see the log above for why. "
            "A common cause is starting the cluster in a script without `if __name__ == '__main__':`."
        )
        raise RuntimeError(msg) from None


def _devices(gpus: Sequence[int] | str | None) -> list[int] | None:
    if gpus is None:  # dask-cuda follows CUDA_VISIBLE_DEVICES (which may hold UUIDs)
        return None
    devices = [int(g) for g in gpus.split(",") if g.strip()] if isinstance(gpus, str) else [int(g) for g in gpus]
    if not devices:
        msg = "`gpus` must contain at least one GPU index."
        raise ValueError(msg)
    return devices


def _parse_visible_devices(visible: Any) -> list[int | str]:
    if isinstance(visible, str):
        raw: Sequence[Any] = visible.split(",")
    elif isinstance(visible, Sequence):
        raw = visible
    else:
        return []
    parsed: list[int | str] = []
    for item in raw:
        if isinstance(item, str):
            if stripped := item.strip():
                parsed.append(int(stripped) if stripped.isdigit() else stripped)
        else:
            parsed.append(int(item))
    return parsed


def _selected_device_indices(
    devices: list[int] | None,
    cluster_kwargs: dict[str, Any],
) -> tuple[int | str, ...]:
    if devices is not None:
        selected: tuple[int | str, ...] = tuple(devices)
    elif parsed := _parse_visible_devices(
        cluster_kwargs.get("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
    ):
        selected = tuple(parsed)
    else:
        try:
            import cupy as cp

            count = cp.cuda.runtime.getDeviceCount()  # type: ignore[attr-defined]  # cupy-stubs lacks cuda.runtime
        except (ImportError, RuntimeError, OSError):
            selected = (0,)
        else:
            selected = tuple(range(count)) if count > 0 else (0,)
    if (n_workers := cluster_kwargs.get("n_workers")) is not None:
        return selected[: max(0, int(n_workers))]
    return selected


def _warn_if_busy(devices: list[int] | None) -> None:
    try:
        import pynvml
    except ImportError:
        return
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return
    try:
        if devices is None:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            devices = (
                list(range(pynvml.nvmlDeviceGetCount()))
                if visible is None
                # GPUs given by UUID are not checked
                else [d for d in _parse_visible_devices(visible) if isinstance(d, int)]
            )
        for i in devices:
            mem = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(i))
            if mem.used > _BUSY_FRACTION * mem.total:
                warnings.warn(
                    f"GPU {i} already has {mem.used / 2**30:.0f} of {mem.total / 2**30:.0f} GiB in use, "
                    "e.g. by another cluster or notebook. Sharing GPUs can run out of memory.",
                    stacklevel=3,
                )
    except pynvml.NVMLError:
        return
    finally:
        with suppress(pynvml.NVMLError):
            pynvml.nvmlShutdown()

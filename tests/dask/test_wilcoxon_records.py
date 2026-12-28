from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import cupy as cp
import cupyx.scipy.sparse as cpsp
import dask
import dask.array as da
import numpy as np
import pytest
from scipy.sparse import csc_matrix

from rapids_singlecell.tools._rank_genes_groups import _wilcoxon_dask as wd
from rapids_singlecell.tools._rank_genes_groups import _wilcoxon_records as records


def test_wilcoxon_row_tasks():
    # Reoptimizing concatenated inputs can give the same task key different
    # dependencies during sampling and packing.
    x = da.concatenate([da.from_delayed(dask.delayed(np.full)((4, 8), i), (4, 8), int) for i in range(3)])
    codes = da.from_array(np.arange(12)[:, None], chunks=(4, 1))
    packs = x.map_blocks(partial(wd._pack_row, edges=[0, 8]), codes, chunks=(1, 1), meta=np.empty((0, 0), object))
    sizes = x.map_blocks(wd._gene_bytes, codes, chunks=(1, 8), meta=np.empty((0, 0), np.int64))
    pack, sample = wd._row_tasks(packs), wd._row_tasks(sizes)
    a, b = pack(1), sample(1)
    assert set(a.dask).isdisjoint(pack(0).dask)
    assert set(a.dask) - {a.key} == set(b.dask) - {b.key}


@pytest.mark.parametrize(
    "error",
    [
        cp.cuda.runtime.CUDARuntimeError(2),
        cp.cuda.driver.CUDADriverError(2),
        cp.cuda.cusparse.CuSparseError(2),
        RuntimeError("Wilcoxon sort failed: out of memory"),
        RuntimeError("CUDA error at: kvikio/bounce_buffer.cpp:78: CUDA_ERROR_OUT_OF_MEMORY(out of memory)"),
        RuntimeError("radix_sort: failed on 2nd step: cudaErrorMemoryAllocation: out of memory"),
        RuntimeError("std::bad_alloc: out_of_memory: RMM failure"),
    ],
)
@pytest.mark.parametrize("recover_oom", [True, False])
def test_retry_rank_columns(monkeypatch, error, recover_oom):
    seen = []

    def rank(_blocks, lo, hi, *_args, **_kwargs):
        seen.append((lo, hi))
        if hi - lo > 1:
            raise error
        return (cp.array([[lo]]),)

    monkeypatch.setattr(records, "rank_records", rank)
    block = (np.array([0, 1, 2]), np.ones(2, np.uint32), np.zeros(2, np.uint16), 0)
    ctx = SimpleNamespace(group_sizes=[1, 1])
    arrays, failed = records._rank_columns([block], ctx, {}, budget=1024, recover_oom=recover_oom)
    assert seen == [(0, 2), (0, 1), (1, 2)]
    assert not failed.any()
    np.testing.assert_array_equal(arrays[0], [[0, 1]])


@pytest.mark.parametrize(
    "error",
    [
        cp.cuda.runtime.CUDARuntimeError(100),  # cudaErrorNoDevice
        cp.cuda.driver.CUDADriverError(1),  # CUDA_ERROR_INVALID_VALUE
        cp.cuda.cusparse.CuSparseError(3),  # CUSPARSE_STATUS_INVALID_VALUE
        RuntimeError("Wilcoxon sort failed: invalid argument"),
        RuntimeError("CUDA error at: kvikio/bounce_buffer.cpp:78: CUDA_ERROR_INVALID_VALUE(invalid argument)"),
        RuntimeError("radix_sort: failed on 2nd step: cudaErrorInvalidValue: invalid argument"),
        RuntimeError("worker exited: out of memory"),
    ],
)
def test_translate_oom_propagates_other_errors(error):
    with pytest.raises(type(error)) as exc, records._translate_oom():
        raise error
    assert exc.value is error


def test_single_gene_oom_propagates_for_large_groups(monkeypatch):
    def rank(*_args, **_kwargs):
        raise cp.cuda.runtime.CUDARuntimeError(2)

    monkeypatch.setattr(records, "rank_records", rank)
    block = (np.array([0, 1]), np.ones(1, np.uint32), np.zeros(1, np.uint16), 0)
    ctx = SimpleNamespace(group_sizes=[1, 1])
    with pytest.raises(MemoryError) as exc:
        records._rank_columns([block], ctx, {}, budget=1024, recover_oom=False)
    assert isinstance(exc.value.__cause__, cp.cuda.runtime.CUDARuntimeError)


def test_nonfinite_genes_do_not_split_panels(monkeypatch):
    values = cp.ones((4, 32), cp.float32)
    values[:2] = 2
    values[0, ::2], values[3, 1:16:2] = cp.nan, cp.inf
    blocks = [records.csc_records(values[i : i + 2], cp.full(2, i // 2, cp.uint16)) for i in (0, 2)]
    ctx = SimpleNamespace(
        n_obs=4, group_sizes=np.array([2, 2]), ireference=None, mean_in_log_space=True, _log1p_base=None, comp_pts=False
    )
    opts = {"tie_correct": True, "use_continuity": False, "return_u_values": True}
    gather = Mock(wraps=records._gather_keys)
    monkeypatch.setattr(records, "_gather_keys", gather)
    arrays, failed = records._rank_columns(blocks, ctx, opts, budget=4096)
    np.testing.assert_array_equal(failed, ~cp.isfinite(values).all(axis=0).get())
    np.testing.assert_array_equal(arrays[0][0, ~failed], 4)
    assert gather.call_count == 2  # One fully rejected panel and one partially rejected panel.


@pytest.mark.parametrize("cls", [cpsp.csr_matrix, cpsp.csc_matrix])
@pytest.mark.parametrize("duplicates", [True, False])
def test_unsorted_records(cls, duplicates):
    rng = np.random.default_rng(42)
    n = 128
    indices = rng.integers(n, size=(n, n)) if duplicates else rng.permuted(np.tile(np.arange(n), (n, 1)), axis=1)
    # CuPy uses atomic adds for duplicates. Keep every possible partial sum exact.
    values = cp.asarray(rng.integers(-10, 11, size=n * n), dtype=cp.float32)
    x = cls((values, cp.asarray(indices.ravel()), cp.arange(n + 1) * n), shape=(n, n))
    original = x.copy()
    canonical = x.copy()
    canonical.sum_duplicates()
    labels = np.arange(n, dtype=np.uint16) % 3

    def unpacked(a):
        yield records.csc_records(a, cp.asarray(labels))
        # Row blocks are only ever packed from CSR.
        for piece in records.pack_records(a, labels, [13, 30, 50]) if a.format == "csr" else ():
            yield records._gather_keys([piece], 0, len(piece[0]) - 1, 3)

    for got, expected in zip(unpacked(x), unpacked(canonical), strict=True):
        for a, b in zip(got, expected, strict=True):
            np.testing.assert_array_equal(cp.asnumpy(a), cp.asnumpy(b))
    for attr in ("data", "indices", "indptr"):
        cp.testing.assert_array_equal(getattr(x, attr), getattr(original, attr))


def test_csr_pack_late_window():
    rng = np.random.default_rng(42)
    values = rng.integers(0, 5, (513, 400)).astype(np.float32)
    x = cpsp.csr_matrix(cp.asarray(values))
    labels = np.arange(len(values), dtype=np.uint16) % 3
    bounds = [237, 240, 399]
    packed = records.pack_records(x, labels, bounds)
    for (lo, hi), part in zip(zip(bounds[:-1], bounds[1:], strict=True), packed, strict=True):
        # SciPy's CSC constructor supplies a deterministic row order within each gene.
        expected = records.csc_records(csc_matrix(values[:, lo:hi]), cp.asarray(labels))
        for actual, ref in zip(
            records._gather_keys([part], 0, hi - lo, 3),
            records._gather_keys([expected], 0, hi - lo, 3),
            strict=True,
        ):
            cp.testing.assert_array_equal(actual, ref)

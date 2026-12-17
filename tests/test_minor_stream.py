"""Sparse reduction scratch must be allocated on the kernel launch stream."""

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest

from rapids_singlecell._cuda import _aggr_cuda, _get_scratch_allocator, _mean_var_cuda, _nanmean_cuda, _spca_cuda


@pytest.mark.parametrize("kind", ["packed", "ordered", "wide", "nanmean", "offsets"])
@pytest.mark.parametrize("stream", ["explicit", "legacy", "ptds"])
def test_scratch_uses_launch_stream(kind, stream):
    # A pool can immediately hand out a block still in use on the allocation
    # stream. Observe that stream directly to avoid relying on race timing.
    target = {
        "explicit": cp.cuda.Stream(non_blocking=True),
        "legacy": cp.cuda.Stream.null,
        "ptds": cp.cuda.Stream.ptds,
    }[stream]
    cols, rows = (32769, 32) if kind == "wide" else (2048, 256)
    ptr = cp.arange(rows + 1, dtype=cp.int32) * cols
    idx = cp.arange(rows * cols, dtype=cp.int32) % cols
    data = cp.full(idx.size, -0.5 if kind == "ordered" else 1, cp.float32)
    sums, sq = cp.zeros(cols), cp.zeros(cols)
    counts, mask = cp.zeros(cols, cp.int32), cp.ones(cols, cp.bool_)
    cp.cuda.get_current_stream().synchronize()
    pool = cp.cuda.MemoryPool()
    seen = []

    def allocate(nbytes):
        seen.append(cp.cuda.get_current_stream().ptr)
        return pool.malloc(nbytes)

    with cp.cuda.Stream(non_blocking=True) as caller, cp.cuda.using_allocator(allocate):
        if kind == "nanmean":
            _nanmean_cuda.nan_mean_minor(idx, data, means=sums, nans=counts, mask=mask, nnz=idx.size, stream=target.ptr)
        elif kind == "offsets":
            _spca_cuda.check_zero_genes(idx, out=counts, nnz=idx.size, num_genes=cols, indptr=ptr, stream=target.ptr)
        else:
            _mean_var_cuda.mean_var_minor(idx, data, sums, sq, nnz=idx.size, indptr=ptr, stream=target.ptr)
        assert cp.cuda.get_current_stream().ptr == caller.ptr
    target.synchronize()
    assert set(seen) == {target.ptr}
    if kind == "offsets":
        np.testing.assert_array_equal(counts.get(), rows)
    else:
        np.testing.assert_array_equal(sums.get(), -rows / 2 if kind == "ordered" else rows)
        if kind == "nanmean":
            np.testing.assert_array_equal(counts.get(), 0)
        else:
            np.testing.assert_array_equal(sq.get(), rows / 4 if kind == "ordered" else rows)


def test_group_scratch_restores_caller_on_allocator_error():
    rows, cols = 256, 2048
    ptr = cp.arange(rows + 1, dtype=cp.int32) * cols
    idx = cp.arange(rows * cols, dtype=cp.int32) % cols
    data = cp.ones(idx.size, cp.float32)
    codes = cp.arange(rows, dtype=cp.int32) % 32
    sums, counts = cp.zeros((32, cols)), cp.zeros((32, cols))
    target = cp.cuda.Stream(non_blocking=True)
    cp.cuda.get_current_stream().synchronize()

    def fail(nbytes):
        assert cp.cuda.get_current_stream().ptr == target.ptr
        raise MemoryError("group scratch")

    with cp.cuda.Stream(non_blocking=True) as caller, cp.cuda.using_allocator(fail):
        with pytest.raises(MemoryError, match="group scratch"):
            _aggr_cuda.sparse_aggr(
                ptr,
                idx,
                data,
                cats=codes,
                mask=None,
                n_cells=rows,
                n_genes=cols,
                is_csc=False,
                out_sum=sums,
                out_count=counts,
                stream=target.ptr,
            )
        assert cp.cuda.get_current_stream().ptr == caller.ptr


def test_custom_scratch_callback_takes_only_size():
    cols = 2048
    idx = cp.arange(1 << 16, dtype=cp.int32) % cols
    data = cp.ones(idx.size, cp.float32)
    sums, sq = cp.zeros(cols), cp.zeros(cols)
    target = cp.cuda.Stream(non_blocking=True)
    cp.cuda.get_current_stream().synchronize()
    alloc, free = _get_scratch_allocator()
    seen = []

    def allocate(nbytes):
        seen.append(cp.cuda.get_current_stream().ptr)
        return alloc(nbytes)

    _mean_var_cuda._set_scratch_allocator(allocate, free)
    try:
        _mean_var_cuda.mean_var_minor(idx, data, sums, sq, nnz=idx.size, stream=target.ptr)
    finally:
        _mean_var_cuda._set_scratch_allocator(alloc, free)
    target.synchronize()
    assert set(seen) == {target.ptr}
    np.testing.assert_array_equal(sums.get(), 32)
    np.testing.assert_array_equal(sq.get(), 32)

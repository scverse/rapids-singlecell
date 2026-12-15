"""Cross-tile sparse reductions checked against stored entries, including duplicates."""

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest

from rapids_singlecell._cuda import _aggr_cuda, _ligrec_cuda, _mean_var_cuda, _nanmean_cuda, _qc_cuda

N_ROWS, N_COLS = 1025, 20_003


def _csr(index_dtype=np.int32, *, unsorted=True):
    rng = np.random.default_rng(792)
    # Leave row 17 empty and use a partial warp at the end of each nonempty row.
    indices = rng.integers(5, N_COLS - 1, (N_ROWS - 1, 641), dtype=index_dtype)
    indptr = np.arange(N_ROWS, dtype=index_dtype) * indices.shape[1]
    indptr = np.insert(indptr, 17, indptr[17])
    indices.sort(axis=1)
    indices[:, :6] = [0, 0, 1, 2, 3, 4]
    indices[:, -1] = N_COLS - 1
    if unsorted:
        # Lane 4 reaches the last tile. Lane 5 still belongs to the first tile
        # and must be visited exactly once, including when order is unknown.
        indices[::7, [4, -1]] = N_COLS - 1, 3
    data = rng.integers(-3, 5, size=indices.shape).astype(np.float32)
    data[:, :6] = [2, -1, -3, 0, 4, 5]
    return indptr, indices.ravel(), data.ravel()


@pytest.mark.parametrize(
    ("index_dtype", "unsorted", "assume_unsorted"),
    [(np.int32, False, False), (np.int64, True, False), (np.int32, True, True)],
)
def test_mean_var_minor(index_dtype, unsorted, assume_unsorted):
    ptr, idx, data = _csr(index_dtype, unsorted=unsorted)
    plan = _mean_var_cuda.tile_plan(data.size, N_ROWS, N_COLS)
    assert plan["use_tiled"] and plan["n_tiles"] > 1
    sums, squares = cp.zeros(N_COLS), cp.zeros(N_COLS)
    _mean_var_cuda.mean_var_minor_tiled(
        cp.asarray(ptr),
        cp.asarray(idx),
        cp.asarray(data),
        sums,
        squares,
        major=N_ROWS,
        minor=N_COLS,
        nnz=data.size,
        assume_unsorted=assume_unsorted,
    )
    np.testing.assert_array_equal(sums.get(), np.bincount(idx, data, minlength=N_COLS))
    np.testing.assert_array_equal(squares.get(), np.bincount(idx, data**2, minlength=N_COLS))


def test_nanmean_minor_mask():
    ptr, idx, data = _csr(np.int64)
    data[::11] = np.nan
    mask = np.arange(N_COLS) % 3 != 0
    sums, nans = cp.zeros(N_COLS), cp.zeros(N_COLS, cp.int32)
    _nanmean_cuda.nan_mean_minor_tiled(
        cp.asarray(ptr),
        cp.asarray(idx),
        cp.asarray(data),
        means=sums,
        nans=nans,
        mask=cp.asarray(mask),
        major=N_ROWS,
        minor=N_COLS,
        nnz=data.size,
    )
    expected = np.bincount(idx, np.nan_to_num(data), minlength=N_COLS)
    expected_nans = np.bincount(idx[np.isnan(data)], minlength=N_COLS)
    np.testing.assert_array_equal(sums.get(), expected * mask)
    np.testing.assert_array_equal(nans.get(), expected_nans * mask)


def test_qc_counts():
    ptr, idx, data = _csr()
    csr = cp.asarray(ptr), cp.asarray(idx), cp.asarray(data)
    sums, counts = cp.zeros(N_COLS, cp.float32), cp.zeros(N_COLS, cp.int32)
    cell_sums, cell_counts = cp.zeros(N_ROWS, cp.float32), cp.zeros(N_ROWS, cp.int32)
    _qc_cuda.sparse_qc_csr(
        *csr,
        sums_cells=cell_sums,
        cell_ex=cell_counts,
        sums_genes=sums,
        gene_ex=counts,
        n_cells=N_ROWS,
    )
    rows = np.repeat(np.arange(N_ROWS), np.diff(ptr))
    expected = np.bincount(idx, data, minlength=N_COLS)
    np.testing.assert_array_equal(cell_sums.get(), np.bincount(rows, data))
    np.testing.assert_array_equal(cell_counts.get(), np.bincount(rows, data != 0))
    np.testing.assert_array_equal(sums.get(), expected)
    np.testing.assert_array_equal(counts.get(), np.bincount(idx, data != 0, minlength=N_COLS))

    # Column 1 is entirely negative. Filtering counts must preserve its sum.
    sums.fill(0)
    counts.fill(0)
    _qc_cuda.sparse_qc_genes(*csr, sums_genes=sums, gene_ex=counts, positive_only=True)
    np.testing.assert_array_equal(sums.get(), expected)
    np.testing.assert_array_equal(counts.get(), np.bincount(idx, data > 0, minlength=N_COLS))


@pytest.mark.parametrize("assume_unsorted", [False, True])
def test_sparse_aggr_masked_rows(assume_unsorted):
    ptr, idx, data = _csr()
    cats = np.arange(N_ROWS, dtype=np.int32) % 3
    mask = np.arange(N_ROWS) % 5 != 0
    shape = (4, N_COLS)  # Include an empty group.
    sums, counts, squares = (cp.zeros(shape) for _ in range(3))
    _aggr_cuda.sparse_aggr(
        cp.asarray(ptr),
        cp.asarray(idx),
        cp.asarray(data),
        out_sum=sums,
        out_count=counts,
        out_sqsum=squares,
        cats=cp.asarray(cats),
        mask=cp.asarray(mask),
        n_cells=N_ROWS,
        n_genes=N_COLS,
        is_csc=False,
        assume_unsorted=assume_unsorted,
    )
    rows = np.repeat(np.arange(N_ROWS), np.diff(ptr))
    active = mask[rows]
    keys = cats[rows[active]] * N_COLS + idx[active]
    for out, weights in ((sums, data), (counts, data != 0), (squares, data**2)):
        expected = np.bincount(keys, weights[active], minlength=out.size).reshape(shape)
        np.testing.assert_array_equal(out.get(), expected)


@pytest.mark.parametrize("args", [(-1, 1, 1, 16), (0, 0, 1, 16), (0, 1, 0, 16), (0, 1, 1, 0)])
def test_invalid_tile_plan(args):
    with pytest.raises(ValueError, match="tile_plan"):
        _mean_var_cuda.tile_plan(*args)


@pytest.mark.parametrize("shape", [(3,), (2, 4), (1, 3), (0, 3)])
def test_aggr_rejects_mismatched_outputs(shape):
    with pytest.raises(ValueError, match="sparse_aggr"):
        _aggr_cuda.sparse_aggr(
            cp.array([0, 1], cp.int32),
            cp.array([1], cp.int32),
            cp.ones(1),
            out_sum=cp.zeros(shape),
            out_count=cp.zeros((2, 3)),
            cats=cp.zeros(1, cp.int32),
            mask=cp.ones(1, cp.bool_),
            n_cells=1,
            n_genes=3,
            is_csc=False,
        )


def test_grouped_positive_sums_on_nondefault_stream():
    ptr, idx, data = _csr()
    clusters = np.arange(N_ROWS, dtype=np.int32) % 4
    clusters[::3] = -1
    clusters[clusters == 2] = 0  # empty group between two nonempty ones
    with cp.cuda.Stream(non_blocking=True) as stream:
        csr = cp.asarray(ptr), cp.asarray(idx), cp.asarray(data)
        args = {"clusters": cp.asarray(clusters), "rows": N_ROWS, "ncls": 4, "stream": stream.ptr}
        sums = cp.zeros((N_COLS, 4), cp.float32)
        counts = cp.zeros((N_COLS, 4), cp.int32)
        g = cp.zeros_like(sums)
        _ligrec_cuda.sum_count_sparse(*csr, sum=sums, count=counts, **args)
        _ligrec_cuda.mean_sparse(*csr, g=g, **args)
        np.testing.assert_array_equal(g.get(), sums.get())
        labels = np.repeat(clusters, np.diff(ptr))
        active = (labels >= 0) & (data > 0)
        keys = idx[active] * 4 + labels[active]
        for out, weights in ((sums, data[active]), (counts, None)):
            expected = np.bincount(keys, weights, minlength=out.size)
            np.testing.assert_array_equal(out.get().ravel(), expected)


def test_minor_vectors_must_match():
    ptr = cp.array([0, 1], cp.int32)
    idx = cp.zeros(1, cp.int32)
    data = cp.ones(1)
    dims = {"major": 1, "minor": 2, "nnz": 1}
    with pytest.raises(ValueError, match="mean_var"):
        _mean_var_cuda.mean_var_minor_tiled(ptr, idx, data, cp.zeros(1), cp.zeros(1), **dims)
    with pytest.raises(ValueError, match="nanmean"):
        _nanmean_cuda.nan_mean_minor_tiled(
            ptr, idx, data, means=cp.zeros(2), nans=cp.zeros(2, cp.int32), mask=cp.ones(1, cp.bool_), **dims
        )
    with pytest.raises(TypeError):
        _mean_var_cuda.mean_var_minor_tiled(ptr, idx, data, cp.zeros(4)[::2], cp.zeros(2), **dims)


@pytest.mark.parametrize("is_csc", [False, True])
def test_skip_overflowing_segment_before_lane_offset(is_csc):
    # The second segment starts at INT64_MAX. Adding a thread offset to
    # that value before validating the bounds would wrap to a negative index.
    ptr = cp.array([0, np.iinfo(np.int64).max, 0, 1], cp.int64)
    idx = cp.array([2], cp.int64)
    data = cp.array([7.0])
    sums = cp.zeros((1, 3))
    _aggr_cuda.sparse_aggr(
        ptr,
        idx,
        data,
        out_sum=sums,
        cats=cp.zeros(3, cp.int32),
        mask=cp.ones(3, cp.bool_),
        n_cells=3,
        n_genes=3,
        is_csc=is_csc,
    )
    np.testing.assert_array_equal(sums.get(), [[0.0, 0.0, 7.0]])

from __future__ import annotations

import weakref
from unittest.mock import Mock, patch

import cupy as cp
import numpy as np
import pytest
from cupyx.scipy import sparse
from scipy import sparse as scipy_sparse

import rapids_singlecell as rsc
from rapids_singlecell.preprocessing._sparse_pca import _csr_canonical, _csr_column_index, _helper, _sparse_svd_pca
from rapids_singlecell.preprocessing._sparse_pca._csr_adjoint import _CSRAdjoint
from rapids_singlecell.preprocessing._sparse_pca._csr_canonical import _prepare_svd_csr
from rapids_singlecell.preprocessing._sparse_pca._operators import mean_centered_operator
from rapids_singlecell.preprocessing._sparse_pca._sparse_svd_pca import PCA_sparse_svd


@pytest.mark.parametrize(
    ("ncols", "source", "target"),
    [
        (65535, np.int32, cp.uint16),
        (65535, np.int64, cp.uint16),
        (65536, np.int64, cp.int32),
        (65537, np.int32, cp.int32),
        (2**31 - 1, np.int64, cp.int32),
        (2**31, np.int64, cp.int64),
    ],
)
def test_compact_indices(ncols, source, target):
    host = scipy_sparse.csr_matrix(([1.0, 2.0, 3.0], [0, ncols - 1, 1], [0, 2, 2, 3]), shape=(3, ncols))
    # Both libraries can downcast small CSR matrices at construction.
    host.indices = host.indices.astype(source)
    host.indptr = host.indptr.astype(source)
    x = sparse.csr_matrix(host)
    x.indices, x.indptr = cp.asarray(host.indices), cp.asarray(host.indptr)
    compact = _csr_canonical._compact_csr(x)
    assert compact.data is x.data and compact.indptr is x.indptr
    assert (compact is x) == (source == target)
    for result in (compact, _csr_canonical._upload_csr(host)):
        assert result.indices.dtype == target and result.indptr.dtype == source
        np.testing.assert_array_equal(result.indices.get(), [0, ncols - 1, 1])
        np.testing.assert_array_equal(result.indptr.get(), [0, 2, 2, 3])
        np.testing.assert_array_equal(result.data.get(), [1.0, 2.0, 3.0])
    assert x.indices.dtype == host.indices.dtype == source


@pytest.mark.parametrize(("device", "ncols"), [(False, 65535), (False, 65536), (True, 65536)])
@pytest.mark.parametrize("canonical", [False, True])
def test_svd_ignores_spare_csr_capacity(device, ncols, canonical):
    # Cover both SciPy uploads, with and without uint16 compaction.
    cols = [1, 3, ncols - 1]
    x = scipy_sparse.csr_matrix(([1.0, 2.0, 3.0], cols, [0, 2, 3]), shape=(2, ncols))
    if device:
        x = sparse.csr_matrix(x)
    xp = cp if device else np
    x.data = xp.pad(x.data, (0, 4), constant_values=42)
    x.indices = xp.pad(x.indices, (0, 4))
    x.has_canonical_format = canonical
    gpu = x if device else _csr_canonical._upload_csr(x)
    if not device:
        assert gpu.data.size == gpu.indices.size == 3
        assert gpu.indices.dtype == (cp.uint16 if ncols == 65535 else cp.int32)
    view, reversed_rows = _prepare_svd_csr(gpu)
    assert not reversed_rows and view.nnz == 3
    np.testing.assert_array_equal(view.data.get(), [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(view.indices.get(), cols)
    assert x.data.size == x.indices.size == 7


@pytest.mark.parametrize("zero_center", [False, True])
@pytest.mark.parametrize("canonical", [False, True])
def test_covariance_ignores_spare_csr_capacity(zero_center, canonical):
    # Column zero appears only in unused storage after the last row.
    cols = [1, 2, 1] if canonical else [2, 1, 1]
    x = sparse.csr_matrix(scipy_sparse.csr_matrix(([1.0, 2.0, 3.0], cols, [0, 2, 3]), shape=(2, 3)))
    x.data = cp.pad(x.data, (0, 4), constant_values=42)
    x.indices = cp.pad(x.indices, (0, 4))
    x.has_canonical_format = canonical
    with pytest.raises(ValueError, match="genes with zero expression"):
        rsc.pp.pca(x, n_comps=1, svd_solver="covariance_eigh", zero_center=zero_center)
    assert x.data.size == x.indices.size == 7


@pytest.mark.parametrize("zero_center", [False, True])
@pytest.mark.parametrize("storage", ["stale_csr", "padded_csc", "csc_wide_indptr", "csc_wide_indices"])
def test_covariance_checks_compressed_storage(zero_center, storage):
    dense = cp.asarray([[1.0, 0.0, 4.0], [0.0, 2.0, 0.0], [3.0, 0.0, 5.0], [0.0, 6.0, 0.0]])
    canonical = sparse.csr_matrix(dense)
    if storage == "stale_csr":
        x = sparse.csr_matrix(dense[:, ::-1])
        assert x.has_canonical_format
        x.indices = 2 - x.indices
    else:
        x = sparse.csc_matrix(dense)
        if storage == "padded_csc":
            x.data = cp.pad(x.data, (0, 4), constant_values=42)
            x.indices = cp.pad(x.indices, (0, 4))
        elif storage == "csc_wide_indptr":
            # Zarr stores row indices and column offsets independently.
            x.indptr = x.indptr.astype(cp.int64)
        else:
            x.indices = x.indices.astype(cp.int64)
    buffers = x.data, x.indices, x.indptr
    before = [a.get() for a in buffers]
    kwargs = {"n_comps": 2, "zero_center": zero_center, "return_info": True}
    if storage == "stale_csr":
        cp.testing.assert_array_equal(_helper._canonical_csr(x).indices, canonical.indices)
    expected = rsc.pp.pca(canonical, **kwargs)
    actual = rsc.pp.pca(x, **kwargs)
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, reference)
    for current, original, values in zip((x.data, x.indices, x.indptr), buffers, before, strict=True):
        assert current is original
        np.testing.assert_array_equal(current.get(), values)


@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize("zero_center", [False, True])
def test_covariance_coo_duplicates(device, zero_center):
    # The repeated triples at (2, 1) span many warps. Summing them with
    # float32 atomics loses the 3s and can vary from one fit to the next.
    repeats = 2048
    values = np.tile(np.array([2**30, 7, 2, 3, 4, -(2**30)], dtype=np.float32), repeats)
    rows = np.tile([2, 0, 1, 2, 3, 2], repeats)
    cols = np.tile([1, 0, 0, 1, 0, 1], repeats)
    x = scipy_sparse.coo_matrix((values, (rows, cols)), shape=(4, 2), copy=True)
    if device:
        x = sparse.coo_matrix(x)
    dense = np.array([[7, 0], [2, 0], [0, 3], [4, 0]], dtype=np.float32) * repeats
    kwargs = {"n_comps": 2, "zero_center": zero_center, "return_info": True}
    expected = rsc.pp.pca(scipy_sparse.csr_matrix(dense), **kwargs)
    for _ in range(2):
        actual = rsc.pp.pca(x, **kwargs)
        for result, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(result, reference)
    for current, original in zip((x.data, x.row, x.col), (values, rows, cols), strict=True):
        np.testing.assert_array_equal(cp.asnumpy(current), original)


@pytest.mark.parametrize("dtype", [cp.int8, cp.uint8])
def test_svd_byte_indices_are_plain_column_ids(dtype):
    dense = cp.arange(1, 21, dtype=cp.float64).reshape(5, 4)
    x = sparse.csr_matrix(dense)
    x.indices = x.indices.astype(dtype)
    _check_products(mean_centered_operator(x), dense.get(), (1,))
    assert x.indices.dtype == dtype


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
def test_svd_rejects_bool(solver):
    x = sparse.csr_matrix(cp.eye(5, dtype=cp.bool_))
    with pytest.raises(ValueError, match="Sparse SVD requires"):
        rsc.pp.pca(x, n_comps=2, svd_solver=solver)


def test_compact_csr_sort_at_uint16_limit():
    # Duplicate sums at the largest valid ID depend on input order.
    data = np.array([2**60, 3, -(2**60), 1], dtype=np.float64)
    cols = np.array([65534, 0, 65534, 65534], dtype=np.int32)
    host = scipy_sparse.csr_matrix((data, cols, [0, 4]), shape=(1, 65535))
    view, reversed_rows = _prepare_svd_csr(_csr_canonical._upload_csr(host))
    assert not reversed_rows and view.indices.dtype == cp.uint16
    np.testing.assert_array_equal(view.indices.get(), [0, 65534])
    np.testing.assert_array_equal(view.data.get(), [3, 1])
    np.testing.assert_array_equal(host.indices, [65534, 0, 65534, 65534])
    np.testing.assert_array_equal(host.data, [2**60, 3, -(2**60), 1])


def test_compact_csr_big_endian():
    data = np.array([3.5, 1e-100, -2.0], dtype=">f8")
    host = scipy_sparse.csr_matrix((data, [2, 1, 0], [0, 3]), shape=(1, 3))
    uploaded = _csr_canonical._upload_csr(host)
    assert uploaded.dtype.isnative
    np.testing.assert_array_equal(uploaded.data.get(), data)


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
@pytest.mark.parametrize("zero_center", [False, True])
@pytest.mark.parametrize("duplicates", [False, True], ids=["descending", "unsorted_duplicates"])
def test_compact_host_pca(solver, zero_center, duplicates):
    rng = np.random.default_rng(42)
    cols = np.arange(15, -1, -1)
    if duplicates:
        cols = rng.permutation(np.r_[cols, 0, 9])
    data = rng.standard_normal(37 * cols.size, dtype=np.float32)
    factory = scipy_sparse.csr_array if duplicates else scipy_sparse.csr_matrix
    host = factory((data, np.tile(cols, 37), np.arange(38) * cols.size), shape=(37, 16))
    before = host.data.copy(), host.indices.copy(), host.indptr.copy()
    gpu = sparse.csr_matrix(tuple(cp.asarray(a) for a in before), shape=host.shape)
    kwargs = {"n_comps": 4, "svd_solver": solver, "zero_center": zero_center, "rng": 42, "return_info": True}
    expected = rsc.pp.pca(gpu, **kwargs)
    actual = rsc.pp.pca(host, **kwargs)
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(result.get(), reference.get(), rtol=1e-5, atol=1e-5)
    for current, original in zip((host.data, host.indices, host.indptr), before, strict=True):
        np.testing.assert_array_equal(current, original, strict=True)


@pytest.mark.parametrize("zero_center", [False, True])
def test_compact_host_pca_missing_gene(zero_center):
    host = scipy_sparse.eye(8, 9, format="csr", dtype=np.float32)
    with pytest.raises(ValueError, match="genes with zero expression"):
        rsc.pp.pca(host, n_comps=2, svd_solver="lanczos", zero_center=zero_center)


def _check_products(op, matrix, widths):
    """Check both directions against logical row order, including strided operands."""
    rng = np.random.default_rng(42)
    tol = max(1e-12, 64 * np.finfo(op.dtype).eps)
    for product, expected in ((op, matrix), (op.H, matrix.T)):
        for width in widths:
            shape = (product.shape[1],) if width == 1 else (product.shape[1], width)
            rhs = cp.asarray(rng.standard_normal(shape, dtype=op.dtype))
            if product is op:
                rhs = rhs[::-1]
            result = (product @ rhs).get()
            np.testing.assert_allclose(result, expected @ rhs.get(), rtol=tol, atol=tol)
            assert result.tobytes() == (product @ rhs).get().tobytes()


@pytest.mark.parametrize("pooled", [False, True])
def test_compact_device_allocation_failure(pooled):
    x = sparse.csr_matrix(cp.eye(256, dtype=cp.float32))

    def exhausted(size):
        if pooled:
            raise MemoryError("pool exhausted")
        raise cp.cuda.runtime.CUDARuntimeError(2)

    with cp.cuda.using_allocator(exhausted):
        assert _csr_canonical._compact_csr(x) is x


@pytest.mark.parametrize(
    ("error_type", "status"),
    [
        (MemoryError, "solver workspace exhausted"),
        (cp.cuda.runtime.CUDARuntimeError, 2),
        (cp.cuda.driver.CUDADriverError, 2),
        (cp.cuda.cublas.CUBLASError, 3),
        (cp.cuda.cusolver.CUSOLVERError, 2),
        (cp.cuda.cusparse.CuSparseError, 2),
    ],
)
@pytest.mark.parametrize(("solver", "zero_center"), [("lanczos", False), ("randomized", True)])
@pytest.mark.parametrize("keyword", ["rng", "random_state"])
def test_compact_retry_after_solver_allocation_failure(
    monkeypatch, *, solver, zero_center, keyword, error_type, status
):
    # Fail after the solver has consumed its seed, independently of GPU workspace sizes.
    x = sparse.csr_matrix(cp.random.default_rng(42).standard_normal((73, 769), dtype=cp.float32))
    make_rng = np.random.RandomState if keyword == "random_state" else np.random.default_rng
    rng, reference_rng = make_rng(42), make_rng(42)
    kwargs = {"n_comps": 4, "svd_solver": solver, "zero_center": zero_center, "return_info": True}
    variance = _sparse_svd_pca._explained_variance
    # Keep the error alive so garbage collection cannot release the failed fit.
    error = error_type(status)
    buffers = []

    def fail_once(*args):
        if not buffers:
            buffers.append(weakref.ref(args[-1]))
            raise error
        assert error.__traceback__ is None
        # Neither the traceback nor a partially fitted model may retain the failed attempt.
        assert buffers[0]() is None
        return variance(*args)

    with monkeypatch.context() as patch:
        patch.setattr(_sparse_svd_pca, "_explained_variance", fail_once)
        actual = rsc.pp.pca(x, **kwargs, **{keyword: rng})
    monkeypatch.setattr(_sparse_svd_pca, "_compact_csr", lambda x: x)
    expected = rsc.pp.pca(x, **kwargs, **{keyword: reference_rng})
    for result, reference in zip(actual, expected, strict=True):
        cp.testing.assert_array_equal(result, reference)
    np.testing.assert_array_equal(rng.random(8), reference_rng.random(8))


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
def test_retry_without_column_index(monkeypatch, solver):
    # A compact upload has no second set of column IDs to drop. Only the
    # optional column index can release memory on this input.
    x = scipy_sparse.random(257, 256, density=0.08, format="csr", random_state=42)
    compact = _csr_canonical._upload_csr(x)
    rng, reference = np.random.default_rng(42), np.random.default_rng(42)
    model = PCA_sparse_svd(4, svd_solver=solver, rng=rng)
    fit = model._fit_prepared
    indexed = []

    def fail_once(adjoint, *args, **kwargs):
        indexed.append(adjoint.index is not None)
        result = fit(adjoint, *args, **kwargs)
        if len(indexed) == 1:
            raise MemoryError
        return result

    def outputs(model):
        return (
            model.fit_transform(compact),
            model.components_,
            model.explained_variance_,
            model.explained_variance_ratio_,
        )

    expected = outputs(PCA_sparse_svd(4, svd_solver=solver, rng=42))
    monkeypatch.setattr(model, "_fit_prepared", fail_once)
    actual = outputs(model)
    assert indexed == [True, False]
    cp.testing.assert_array_equal(model.transform(compact), actual[0])
    monkeypatch.setattr(_csr_column_index, "_INDEX_BYTES", 0)
    direct = outputs(PCA_sparse_svd(4, svd_solver=solver, rng=reference))
    for result, tiled, original in zip(actual, direct, expected, strict=True):
        cp.testing.assert_array_equal(result, tiled)
        cp.testing.assert_allclose(result, original, rtol=1e-10, atol=1e-11)
    np.testing.assert_array_equal(rng.random(8), reference.random(8))


def test_large_randomized_oom_does_not_repeat_fit(monkeypatch):
    x = sparse.csr_matrix(cp.ones((64, 512), dtype=cp.float32))
    monkeypatch.setattr(_sparse_svd_pca, "_LARGE_MATRIX_ROWS", x.shape[0])
    model = PCA_sparse_svd(16, svd_solver="randomized", rng=42)
    with patch.object(model, "_fit_prepared", side_effect=MemoryError) as fit, pytest.raises(MemoryError):
        model.fit(x)
    fit.assert_called_once()


@pytest.mark.parametrize("index_unavailable", ["dense", "oom"])
def test_no_retry_without_optional_buffers(monkeypatch, index_unavailable):
    if index_unavailable == "dense":
        x = scipy_sparse.csr_matrix(np.ones((64, 256), dtype=np.float32))
    else:
        x = scipy_sparse.eye(256, format="csr", dtype=np.float32)
        monkeypatch.setattr(_csr_column_index._ColumnIndex, "build", Mock(side_effect=MemoryError))
    error = MemoryError("solver workspace exhausted")
    with patch.object(PCA_sparse_svd, "_run_svd", side_effect=error) as solve, pytest.raises(MemoryError) as exc:
        rsc.pp.pca(x, n_comps=20, svd_solver="lanczos", zero_center=False, rng=42)
    solve.assert_called_once()
    assert exc.value is error


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
@pytest.mark.parametrize(("ncols", "attempts"), [(128, 1), (255, 1), (256, 2)])
def test_compact_host_oom_retries_only_with_optional_index(solver, ncols, attempts):
    # SciPy uploads already have uint16 IDs. At 256 columns the adjoint
    # can also build a column index, which a second attempt can omit.
    x = scipy_sparse.eye(100_000, ncols, format="csr", dtype=np.float32)
    with patch.object(PCA_sparse_svd, "_run_svd", side_effect=MemoryError) as solve, pytest.raises(MemoryError):
        rsc.pp.pca(x, n_comps=20, svd_solver=solver, zero_center=False, rng=42)
    assert solve.call_count == attempts


@pytest.mark.parametrize(
    ("error_type", "status"),
    [
        (cp.cuda.runtime.CUDARuntimeError, 1),
        (cp.cuda.driver.CUDADriverError, 1),
        (cp.cuda.cublas.CUBLASError, 7),
        (cp.cuda.cusolver.CUSOLVERError, 3),
        (cp.cuda.cusparse.CuSparseError, 3),
    ],
)
def test_non_allocation_cuda_error_propagates(error_type, status):
    x = sparse.csr_matrix(cp.eye(32, dtype=cp.float32))
    model = PCA_sparse_svd(4, svd_solver="randomized", rng=42)
    error = error_type(status)
    with patch.object(model, "_fit_prepared", side_effect=error) as fit, pytest.raises(type(error)) as exc:
        model.fit(x)
    assert exc.value is error
    fit.assert_called_once()


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
@pytest.mark.parametrize("width", [16, 769, 8192])
def test_compact_device_pca(solver, width, monkeypatch):
    # Include a long sparse row that also qualifies for the column index.
    density = 0.08 if width == 8192 else 1.0
    x = sparse.csr_matrix(scipy_sparse.random(257, width, density=density, format="csr", random_state=42))
    if width == 16:
        x.indices = width - 1 - x.indices
        x.has_sorted_indices = False
    original = x.data, x.indices, x.indptr
    before = [a.get() for a in original]
    kwargs = {"n_comps": 8, "svd_solver": solver, "rng": 42, "return_info": True}
    compact = rsc.pp.pca(x, **kwargs)
    monkeypatch.setattr(_sparse_svd_pca, "_compact_csr", lambda x: x)
    expected = rsc.pp.pca(x, **kwargs)
    for result, reference in zip(compact, expected, strict=True):
        assert result.get().tobytes() == reference.get().tobytes()
    for current, source, values in zip((x.data, x.indices, x.indptr), original, before, strict=True):
        assert current is source
        cp.testing.assert_array_equal(current, values)


@pytest.mark.parametrize(("width", "long_rows"), [(65535, False), (2048, True), (65535, True)])
@pytest.mark.parametrize("ptr_dtype", [cp.int32, cp.int64])
@pytest.mark.parametrize("upload", [False, True])
def test_compact_column_boundaries(width, long_rows, ptr_dtype, upload, monkeypatch):
    # Exercise high unsigned IDs, full tiles, skipped tiles and an empty row.
    monkeypatch.setattr(_csr_column_index, "_INDEX_BYTES", 0)
    first = np.arange(width) if long_rows else np.array([0, 32767, 32768, 65534])
    rows = [first, np.array([], dtype=int), np.array([0, 255, 256, 511, width - 1]), np.array([513])]
    columns = np.concatenate(rows)
    data = np.random.default_rng(42).standard_normal(len(columns))
    host = scipy_sparse.csr_matrix((data, columns, np.cumsum([0, *map(len, rows)])), shape=(len(rows), width))
    if upload:
        host.indptr = host.indptr.astype(ptr_dtype)
        x, reversed_rows = _prepare_svd_csr(_csr_canonical._upload_csr(host))
        assert not reversed_rows and x.indices.dtype == cp.uint16
    else:
        x = sparse.csr_matrix(host)
        x.indptr = x.indptr.astype(ptr_dtype)
    view = _csr_canonical._compact_csr(x)
    assert view.indptr is x.indptr and view.data is x.data
    if long_rows:
        assert view.indices is x.indices
        assert _csr_canonical._compact_csr(view) is view
        targets = np.arange(256, width, 256)
        assert view.low.nbytes + view.bounds.nbytes == x.nnz + 2 * len(rows) * targets.size
        np.testing.assert_array_equal(view.bounds.get(), np.stack([np.searchsorted(r, targets) for r in rows], axis=1))
    else:
        assert view.indices.dtype == cp.uint16
    adjoint = _CSRAdjoint(view)
    assert adjoint.index is None
    _check_products(mean_centered_operator(view, adjoint=adjoint), host, (1, 3, 33))


@pytest.mark.parametrize("index_dtype", [cp.int32, cp.int64])
@pytest.mark.parametrize("width", [8, 2050])
def test_descending_csr_views(index_dtype, width):
    ptr = cp.asarray([0, 0, width, width + 1, width + 3], dtype=cp.int64)
    cols = cp.concatenate((cp.arange(width - 1, -1, -1), cp.asarray([0, 2, 1]))).astype(index_dtype)
    data = cp.arange(width + 3, dtype=cp.float64)
    x = sparse.csr_matrix((data, cols, ptr), shape=(4, width))
    x.indptr, x.indices = ptr, cols
    # CuPy can retain a cached canonical flag until the public getter runs.
    x.has_canonical_format = True
    x.has_sorted_indices = False
    view, reversed_rows = _prepare_svd_csr(x)
    assert reversed_rows and view.has_canonical_format
    assert view.data[::-1].data.ptr == x.data.data.ptr
    assert view.indices[::-1].data.ptr == x.indices.data.ptr
    np.testing.assert_array_equal(view.indptr.get(), [0, 2, 3, width + 3, width + 3])
    assert x.indices.dtype == index_dtype
    np.testing.assert_array_equal(x.indices[:width].get(), np.arange(width)[::-1])
    dense = scipy_sparse.csr_matrix((data.get(), cols.get(), ptr.get()), shape=x.shape).toarray()
    mean = dense.mean(axis=0)
    _check_products(mean_centered_operator(x, cp.asarray(mean)), dense - mean, (1, 24))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("compact", [False, True])
def test_descending_long_csr_products(dtype, compact):
    rng = np.random.default_rng(42)
    # Two full 1024-column tiles, a partial tile and a short final row group.
    host = scipy_sparse.random(129, 2113, density=0.35, format="csr", random_state=rng, dtype=dtype)
    cols = cp.asarray(host.shape[1] - 1 - host.indices)
    x = sparse.csr_matrix((cp.asarray(host.data), cols, cp.asarray(host.indptr)), shape=host.shape)
    reference = host.astype(np.float64)[:, ::-1]
    view, reversed_rows = _prepare_svd_csr(x)
    assert reversed_rows
    if compact:
        view = _csr_canonical._compact_csr(view)
    adjoint = _CSRAdjoint(view)
    op = mean_centered_operator(view, adjoint=adjoint, rows_reversed=reversed_rows)
    _check_products(op, reference, (1, 60))

    mean, energy = adjoint.centered_stats(reference_row=view.shape[0] - 1)
    expected_mean = np.asarray(reference.mean(axis=0)).ravel()
    expected_energy = reference.power(2).sum() - reference.shape[0] * (expected_mean @ expected_mean)
    np.testing.assert_allclose(mean.get(), expected_mean, rtol=1e-12)
    np.testing.assert_allclose(energy.get(), expected_energy, rtol=1e-12)
    repeated = adjoint.centered_stats(reference_row=view.shape[0] - 1)
    assert mean.get().tobytes() == repeated[0].get().tobytes()
    assert energy.get().tobytes() == repeated[1].get().tobytes()


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
@pytest.mark.parametrize("zero_center", [False, True])
def test_descending_pca_projections(solver, zero_center):
    rng = np.random.default_rng(42)
    dense = rng.normal(size=(27, 8))
    if zero_center:
        dense[:, 0] = 1e16 + 2 * (np.arange(len(dense)) % 2)
    x = sparse.csr_matrix(cp.asarray(dense[:, ::-1]))
    # Replacing indices can leave both CuPy ordering flags set.
    assert x.has_canonical_format
    x.indices = 7 - x.indices
    view, reversed_rows = _prepare_svd_csr(x)
    assert reversed_rows
    cp.testing.assert_array_equal(view.indices, cp.tile(cp.arange(8), len(dense)))
    model = PCA_sparse_svd(4, svd_solver=solver, zero_center=zero_center, rng=42)
    scores = model.fit_transform(x)
    centered = dense - dense[0] if zero_center else dense
    if zero_center:
        centered -= centered.mean(axis=0)
    np.testing.assert_allclose(scores.get(), centered @ model.components_.get().T, atol=1e-12)
    np.testing.assert_allclose(model.transform(x).get(), scores.get(), atol=1e-12)
    np.testing.assert_array_equal(x.data.get(), dense[:, ::-1].ravel())
    np.testing.assert_array_equal(x.indices.get(), np.tile(np.arange(7, -1, -1), len(dense)))


def test_unsorted_row_workspace(cupy_pool):
    # No room for a global permutation in addition to the sorted data and IDs.
    rows, width = 512, 2048
    cols = cp.tile(cp.roll(cp.arange(width, dtype=cp.int32), 1), rows)
    ptr = cp.arange(rows + 1, dtype=cp.int32) * width
    x = sparse.csr_matrix((cols.astype(cp.float32), cols, ptr), shape=(rows, width))
    x.has_canonical_format = True  # Simulate a stale flag on rows spanning multiple tiles.
    before = cupy_pool.total_bytes()
    result, _ = _prepare_svd_csr(x)
    assert cupy_pool.total_bytes() - before <= x.data.nbytes + cols.nbytes + (1 << 20)
    cp.testing.assert_array_equal(result.indices, cp.tile(cp.arange(width), rows))
    cp.testing.assert_array_equal(result.data, result.indices)


@pytest.mark.parametrize("offset", [0, 2**31])
@pytest.mark.parametrize("width", [64, 2048, 2050])
def test_stable_csr_duplicates(width, offset, monkeypatch):
    monkeypatch.setattr(_helper, "_CSR_SORT_BATCH_NNZ", 256)
    # Empty rows, a duplicate run spanning warps and two rows spanning several batch targets.
    cols = cp.asarray([2] * (width - 4) + [1, 2, 1, 2], dtype=cp.int64) + offset
    values = cp.zeros(width, dtype=cp.complex64)
    values[0] = 2**60
    values[-4:] = cp.asarray([3j, -(2**60), -3j, 1])
    ptr = cp.asarray([0, 0, width, width, 2 * width, 2 * width], dtype=cp.int64)
    x = sparse.csr_matrix((cp.tile(values, 2), cp.tile(cols, 2), ptr), shape=(5, offset + 3))
    x.indptr = ptr  # Cover mixed index widths when CuPy downcasts small columns.
    with patch.object(cp, "lexsort", wraps=cp.lexsort) as sort:
        result, _ = _prepare_svd_csr(x)
    # The two oversized rows must not need one global permutation.
    assert max(call.args[0].shape[1] for call in sort.call_args_list) <= max(width, 256)
    assert result.has_canonical_format
    assert result.indices.dtype == x.indices.dtype and result.indptr.dtype == cp.int64
    np.testing.assert_array_equal(result.indptr.get(), [0, 0, 2, 2, 4, 4])
    np.testing.assert_array_equal(result.indices.get(), np.array([1, 2, 1, 2]) + offset)
    np.testing.assert_array_equal(result.data.get(), [0, 1, 0, 1])
    np.testing.assert_array_equal(x.indices.get(), np.tile(cols.get(), 2))
    np.testing.assert_array_equal(x.data.get(), np.tile(values.get(), 2))


@pytest.mark.parametrize("fmt", ["coo", "csc"])
def test_uncentered_non_csr(fmt):
    dense = cp.arange(1, 21, dtype=cp.float64).reshape(5, 4)
    if fmt == "coo":
        rows, cols = cp.indices(dense.shape).reshape(2, -1)
        x = sparse.coo_matrix((dense[:, ::-1].ravel(), (rows, 3 - cols)), shape=dense.shape)
    else:
        x = sparse.csc_matrix(dense)
        x.indptr = x.indptr.astype(cp.int64)
    model = PCA_sparse_svd(2, zero_center=False, rng=42)
    scores = model.fit_transform(x)
    cp.testing.assert_allclose(scores, dense @ model.components_.T, atol=1e-12)


def test_stable_coo_duplicates():
    rows = cp.array([2, 0, 2, 2])
    cols = cp.array([1, 0, 1, 1])
    data = cp.array([2**60, 3, -(2**60), 1], dtype=cp.float64)
    x = sparse.coo_matrix((data, (rows, cols)), shape=(4, 3))
    result, _ = _prepare_svd_csr(x)
    np.testing.assert_array_equal(result.indptr.get(), [0, 1, 1, 2, 2])
    np.testing.assert_array_equal(result.indices.get(), [0, 1])
    np.testing.assert_array_equal(result.data.get(), [3, 1])


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("index_dtype", [cp.uint16, cp.int32, cp.int64])
def test_large_block_pca_reuses_csr(monkeypatch, solver, descending, index_dtype):
    from rapids_singlecell.preprocessing._sparse_pca import _svd_lanczos

    def reject(*args, **kwargs):
        pytest.fail("Wide PCA should use the existing CSR buffers throughout the sweep")

    # Separate the leading singular values from a full-rank tail so the
    # block method converges without a scalar restart.
    dense = np.random.default_rng(42).standard_normal((768, 1024)).astype(np.float32)
    dense[:, :40] *= np.linspace(80, 8, 40)
    # Set the order explicitly, independent of CuPy's dense-to-CSR conversion.
    rows, width = dense.shape
    step = -1 if descending else 1
    cols = np.tile(np.arange(width, dtype=np.int32)[::step], rows)
    ptr = np.arange(rows + 1, dtype=np.int32) * width
    x = scipy_sparse.csr_matrix((dense[:, ::step].ravel(), cols, ptr), shape=dense.shape)
    # SciPy inputs get uint16 column IDs on upload.
    if index_dtype != cp.uint16:
        x = sparse.csr_matrix(x)
        x.indices = x.indices.astype(index_dtype, copy=False)
        x.indptr = x.indptr.astype(index_dtype, copy=False)
    buffers = x.data, x.indices, x.indptr
    before = [a.copy() if isinstance(a, np.ndarray) else a.get() for a in buffers]
    kwargs = {"n_comps": 32, "svd_solver": solver, "rng": 42, "return_info": True}
    with (
        monkeypatch.context() as patches,
        patch.object(_sparse_svd_pca, "_prepare_svd_csr", wraps=_prepare_svd_csr) as prepare,
        patch.object(_sparse_svd_pca, "mean_centered_operator", wraps=mean_centered_operator) as operator,
    ):
        patches.setattr(_sparse_svd_pca, "_LARGE_MATRIX_ROWS", 512)
        patches.setattr(_sparse_svd_pca, "_compact_csr", reject)
        patches.setattr(_svd_lanczos, "_lanczos_bidiag", reject)
        actual = rsc.pp.pca(x, **kwargs)
        repeated = rsc.pp.pca(x, **kwargs)

    assert prepare.call_count == operator.call_count == 2
    for source, call in zip(prepare.call_args_list, operator.call_args_list, strict=True):
        gpu, view = source.args[0], call.args[0]
        if index_dtype != cp.uint16:
            assert gpu is x
        assert view.indices.dtype == index_dtype
        assert call.kwargs["rows_reversed"] == descending
        assert view.data[::step].data.ptr == gpu.data.data.ptr
        assert view.indices[::step].data.ptr == gpu.indices.data.ptr

    for current, original, values in zip((x.data, x.indices, x.indptr), buffers, before, strict=True):
        assert current is original
        np.testing.assert_array_equal(cp.asnumpy(current), values)
    for a, b in zip(actual, repeated, strict=True):
        assert a.get().tobytes() == b.get().tobytes()
    if solver == "randomized":
        for a, b in zip(actual, rsc.pp.pca(x, **kwargs), strict=True):
            assert a.get().tobytes() == b.get().tobytes()
    else:
        scores, components, _, variance = (a.get() for a in actual)
        centered = dense.astype(np.float64) - dense.mean(axis=0, dtype=np.float64)
        reference = cp.linalg.svd(cp.asarray(centered), compute_uv=False)[:32].get()
        np.testing.assert_allclose(variance, reference**2 / (len(dense) - 1), rtol=2e-5)
        np.testing.assert_allclose(components @ components.T, np.eye(32), atol=2e-5)
        np.testing.assert_allclose(scores, centered @ components.T, rtol=1e-5, atol=1e-4)


def test_block_scores_match_transform(monkeypatch):
    x = np.random.default_rng(42).standard_normal((768, 1024)).astype(np.float32)
    x[:, :40] *= np.linspace(80, 8, 40)
    matrix = sparse.csr_matrix(scipy_sparse.csr_matrix(x))
    monkeypatch.setattr(_sparse_svd_pca, "_LARGE_MATRIX_ROWS", 512)
    model = PCA_sparse_svd(32, rng=42)
    with patch.object(_sparse_svd_pca, "_compact_csr", side_effect=AssertionError):
        scores = model.fit_transform(matrix)
    cp.testing.assert_array_equal(scores, model.transform(matrix))


def test_wide_vector_cache_preserves_full_column_ids(monkeypatch):
    # The final feature shares its low byte with column zero. Only the
    # adjoint's exact tile bounds distinguish them in the vector cache.
    rows, cols = 513, 65_537
    idx = cp.arange(0, cols, 32, dtype=cp.int32)
    ptr = cp.arange(rows + 1, dtype=cp.int32) * idx.size
    data = cp.random.default_rng(42).standard_normal(rows * idx.size, dtype=cp.float32)
    x = sparse.csr_matrix((data, cp.tile(idx, rows), ptr), shape=(rows, cols))
    cached = _CSRAdjoint(x)
    direct = _CSRAdjoint(x, use_index=False)
    for dtype in (cp.float32, cp.float64, cp.float32):
        rhs = cp.arange(rows, dtype=dtype)
        cp.testing.assert_array_equal(cached.dot(rhs), direct.dot(rhs))
    assert cached.has_optional_index
    assert not direct.has_optional_index
    _, byte_ids, workspace = cached._vector_cache
    assert byte_ids.dtype == cp.uint8
    assert x.indices.dtype == cp.int32
    # Both float32 and float64 products use double-precision scratch.
    # A different stream forces a cache miss even with the same dtype.
    with cp.cuda.Stream():
        columns, scratch = cached._vector_workspace(workspace.shape, workspace.dtype)
        assert columns is x.indices
        assert scratch is not workspace
        cp.testing.assert_array_equal(cached.dot(rhs), direct.dot(rhs))

    monkeypatch.setattr(_csr_column_index, "_INDEX_BYTES", 0)
    limited = _CSRAdjoint(x)
    cp.testing.assert_array_equal(limited.dot(rhs), direct.dot(rhs))
    assert not limited.has_optional_index
    assert limited._vector_cache[1] is x.indices

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest
from cupyx.scipy import sparse
from scipy import sparse as scipy_sparse

import rapids_singlecell as rsc
from rapids_singlecell.preprocessing._sparse_pca import _csr_canonical, _sparse_svd_pca
from rapids_singlecell.preprocessing._sparse_pca._csr_adjoint import _CSRAdjoint
from rapids_singlecell.preprocessing._sparse_pca._csr_canonical import _canonical_csr, _prepare_csr
from rapids_singlecell.preprocessing._sparse_pca._operators import mean_centered_operator
from rapids_singlecell.preprocessing._sparse_pca._sparse_svd_pca import PCA_sparse_svd


@pytest.mark.parametrize(
    ("factory", "ncols", "index_dtype"),
    [
        (scipy_sparse.csr_matrix, 65535, cp.uint16),
        (scipy_sparse.csr_array, 65536, cp.int32),
        (scipy_sparse.csr_matrix, 2**31 - 1, cp.int32),
        (scipy_sparse.csr_matrix, 2**31, cp.int64),
    ],
)
def test_compact_csr_upload(factory, ncols, index_dtype):
    host = factory(([1.0, 2.0, 3.0], [ncols - 1, 0, 1], [0, 2, 2, 3]), shape=(3, ncols))
    # SciPy can downcast small CSR matrices even with int64 input arrays.
    host.indices = host.indices.astype(np.int64)
    host.indptr = host.indptr.astype(np.int64)
    uploaded = _csr_canonical._upload_csr(host)
    assert uploaded.shape == host.shape
    assert uploaded.indices.dtype == index_dtype
    assert uploaded.indptr.dtype == cp.int64
    np.testing.assert_array_equal(uploaded.indices.get(), [ncols - 1, 0, 1])
    np.testing.assert_array_equal(uploaded.indptr.get(), [0, 2, 2, 3])
    np.testing.assert_array_equal(uploaded.data.get(), [1.0, 2.0, 3.0])
    assert host.indices.dtype == host.indptr.dtype == np.int64


def test_compact_csr_sort_at_uint16_limit():
    # Keep the largest valid ID distinct from padding and preserve the order
    # of duplicate values whose sum depends on floating-point cancellation.
    data = np.array([2**60, 3, -(2**60), 1], dtype=np.float64)
    cols = np.array([65534, 0, 65534, 65534], dtype=np.int32)
    host = scipy_sparse.csr_matrix((data, cols, [0, 4]), shape=(1, 65535))
    view, reversed_rows = _prepare_csr(_csr_canonical._upload_csr(host))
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


def test_compact_host_pca_missing_gene():
    host = scipy_sparse.eye(8, 9, format="csr", dtype=np.float32)
    with pytest.raises(ValueError, match="genes with zero expression"):
        rsc.pp.pca(host, n_comps=2, svd_solver="lanczos")


@pytest.mark.parametrize(
    ("ncols", "source", "target"),
    [
        (65535, cp.int32, cp.uint16),
        (65535, cp.int64, cp.uint16),
        (65536, cp.int64, cp.int32),
        (65537, cp.int32, cp.int32),
        (2**31 - 1, cp.int64, cp.int32),
        (2**31, cp.int64, cp.int64),
        (2**31 + 1, cp.int64, cp.int64),
    ],
)
def test_compact_device_csr(ncols, source, target):
    indices = cp.asarray([0, ncols - 1, 1], dtype=source)
    ptr = cp.asarray([0, 2, 2, 3], dtype=source)
    x = sparse.csr_matrix((cp.ones(3), indices, ptr), shape=(3, ncols))
    x.indices, x.indptr = indices, ptr  # CuPy can downcast small matrices.
    prepared, _ = _prepare_csr(x)
    result = _csr_canonical._compact_csr(prepared)
    if source == target:
        assert result is prepared
    else:
        assert isinstance(result, _csr_canonical._CompactCSR)
        assert result.data is prepared.data and result.indptr is prepared.indptr
    assert result.indices.dtype == target
    np.testing.assert_array_equal(result.indices.get(), [0, ncols - 1, 1])
    assert x.indices is indices and x.indptr is ptr


@pytest.mark.parametrize("ptr_dtype", [cp.int32, cp.int64])
def test_uint16_csr_products(ptr_dtype, monkeypatch):
    from rapids_singlecell.preprocessing._sparse_pca import _csr_column_index

    # Read the CSR IDs directly in both directions, including above the signed 16-bit limit.
    monkeypatch.setattr(_csr_column_index, "_INDEX_BYTES", 0)
    cols = np.array([0, 32767, 32768, 65534, 32768, 65533, 0, 65534], dtype=np.int32)
    host = scipy_sparse.csr_matrix((np.arange(1, 9, dtype=np.float32), cols, [0, 4, 4, 6, 8]), shape=(4, 65535))
    x = sparse.csr_matrix(host)
    x.indptr = x.indptr.astype(ptr_dtype, copy=False)
    compact = _csr_canonical._compact_csr(x)
    assert x.indices.dtype == cp.int32 and compact.indices.dtype == cp.uint16
    assert compact.low is None and compact.indptr is x.indptr
    full, narrow = (mean_centered_operator(a, adjoint=_CSRAdjoint(a)) for a in (x, compact))
    rng = np.random.default_rng(42)
    for matrix, original, reduced in ((host, full, narrow), (host.T, full.H, narrow.H)):
        for tail in ((), (33,)):
            rhs = rng.integers(-8, 9, size=(matrix.shape[1], *tail), dtype=np.int16).astype(np.float32)
            expected = matrix @ rhs
            operand = cp.asarray(rhs)
            for op in (original, reduced):
                np.testing.assert_array_equal((op @ operand).get(), expected)


def test_compact_device_allocation_failure():
    x = sparse.csr_matrix(cp.eye(256, dtype=cp.float32))

    def exhausted(size):
        raise MemoryError("pool exhausted")

    with cp.cuda.using_allocator(exhausted):
        assert _csr_canonical._compact_csr(x) is x


@pytest.mark.parametrize("zero_center", [False, True])
@pytest.mark.parametrize(
    ("solver", "descending", "index_dtype"), [("lanczos", True, cp.int64), ("randomized", False, cp.int32)]
)
def test_compact_device_pca(solver, descending, index_dtype, zero_center, monkeypatch):
    # Exercise small inputs and verify that the solver uses 16-bit columns.
    seen = []
    init = _CSRAdjoint.__init__

    def observe(self, x):
        seen.append(x.indices.dtype)
        init(self, x)

    monkeypatch.setattr(_CSRAdjoint, "__init__", observe)
    rng = np.random.default_rng(42)
    data = cp.asarray(rng.standard_normal(37 * 16, dtype=np.float32))
    cols = cp.arange(16, dtype=index_dtype)
    indices = cp.tile(cols[::-1] if descending else cols, 37)
    ptr = cp.arange(38, dtype=index_dtype) * 16
    x = sparse.csr_matrix((data, indices, ptr), shape=(37, 16))
    x.indices, x.indptr = indices, ptr
    original = x.data, x.indices, x.indptr
    before = tuple(a.get() for a in original)
    kwargs = {"n_comps": 4, "svd_solver": solver, "rng": 42, "return_info": True}
    actual = rsc.pp.pca(x, zero_center=zero_center, **kwargs)
    monkeypatch.setattr(_sparse_svd_pca, "_compact_csr", lambda x: x)
    expected = rsc.pp.pca(x, zero_center=zero_center, **kwargs)
    assert seen == [cp.uint16, index_dtype]
    for result, reference in zip(actual, expected, strict=True):
        cp.testing.assert_array_equal(result, reference)
    for current, source, values in zip((x.data, x.indices, x.indptr), original, before, strict=True):
        assert current is source
        np.testing.assert_array_equal(current.get(), values, strict=True)


@pytest.mark.parametrize("solver", ["lanczos", "randomized"])
def test_long_row_auto_compaction(solver, monkeypatch):
    seen = []
    init = _CSRAdjoint.__init__

    def observe(self, x):
        init(self, x)
        seen.append(self.columns.dtype)

    monkeypatch.setattr(_CSRAdjoint, "__init__", observe)
    x = sparse.csr_matrix(cp.random.default_rng(42).standard_normal((73, 769), dtype=cp.float32))
    kwargs = {"n_comps": 17, "svd_solver": solver, "rng": 42, "return_info": True}
    compact = rsc.pp.pca(x, **kwargs)
    monkeypatch.setattr(_sparse_svd_pca, "_compact_csr", lambda x: x)
    original = rsc.pp.pca(x, **kwargs)
    assert seen == [cp.uint8, x.indices.dtype]
    for result, reference in zip(compact, original, strict=True):
        cp.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize(("width", "descending"), [(2048, False), (65535, True)])
def test_tiled_column_boundaries(width, descending):
    # Include an empty row, gaps spanning several tiles, full tiles, and
    # every possible high byte including the maximum 16-bit row length.
    rng = np.random.default_rng(42)
    rows = [np.arange(width), np.array([], dtype=int), np.array([0, 255, 256, 511, width - 1]), np.array([513])]
    columns = np.concatenate([r[::-1] if descending else r for r in rows])
    ptr = cp.asarray(np.cumsum([0, *map(len, rows)]), dtype=cp.int64)
    data = cp.asarray(rng.standard_normal(len(columns)))
    ids = cp.asarray(columns, dtype=cp.int64)
    x = sparse.csr_matrix((data, ids, ptr), shape=(len(rows), width))
    x.indices, x.indptr = ids, ptr
    prepared, reverse = _prepare_csr(x)
    assert reverse == descending
    n_bounds = (width - 1) // 256
    required = x.nnz + 2 * len(rows) * n_bounds
    view = _csr_canonical._compact_csr(prepared)
    assert view.indices is prepared.indices and view.data is prepared.data
    assert view.low.nbytes + view.bounds.nbytes == required
    np.testing.assert_array_equal(view.low.get(), prepared.indices.get() % 256)
    targets = np.arange(1, n_bounds + 1) * 256
    expected = np.stack([np.searchsorted(r, targets) for r in rows], axis=1)
    np.testing.assert_array_equal(view.bounds.get(), expected[:, ::-1] if reverse else expected)

    actual = mean_centered_operator(view, adjoint=_CSRAdjoint(view), rows_reversed=reverse)
    original = mean_centered_operator(x)
    for op, ref in ((actual, original), (actual.H, original.H)):
        for shape in [(), (3,), (33,)]:
            v = cp.asarray(rng.standard_normal((op.shape[1], *shape)))
            cp.testing.assert_array_equal(op @ v, ref @ v)
    np.testing.assert_array_equal(x.indices.get(), columns)


@pytest.mark.parametrize("index_dtype", [cp.int32, cp.int64])
@pytest.mark.parametrize("width", [8, 2050])
def test_descending_csr_views(index_dtype, width, monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("Strictly descending rows should not need a sort")

    monkeypatch.setattr(_csr_canonical, "_sorted_csr", reject)
    ptr = cp.asarray([0, 0, width, width + 1, width + 3], dtype=cp.int64)
    cols = cp.concatenate((cp.arange(width - 1, -1, -1), cp.asarray([0, 2, 1]))).astype(index_dtype)
    data = cp.arange(width + 3, dtype=cp.float64)
    x = sparse.csr_matrix((data, cols, ptr), shape=(4, width))
    x.indptr, x.indices = ptr, cols
    view, reversed_rows = _prepare_csr(x)
    assert reversed_rows and view.has_canonical_format
    assert view.data[::-1].data.ptr == x.data.data.ptr
    assert view.indices[::-1].data.ptr == x.indices.data.ptr
    np.testing.assert_array_equal(view.indptr.get(), [0, 2, 3, width + 3, width + 3])
    assert x.indices.dtype == index_dtype
    np.testing.assert_array_equal(x.indices[:width].get(), np.arange(width)[::-1])
    # Compare both products against the logical rows, including an empty row.
    dense = np.zeros(x.shape)
    dense[1] = np.arange(width)[::-1]
    dense[2, 0] = width
    dense[3, [2, 1]] = [width + 1, width + 2]
    op = mean_centered_operator(x, cp.asarray(dense.mean(axis=0)))
    centered = dense - dense.mean(axis=0)
    for k in (1, 24):
        right = cp.arange(width * k, dtype=cp.float64).reshape(width, k)
        left = cp.arange(4 * k, dtype=cp.float64).reshape(4, k)
        np.testing.assert_allclose((op @ right).get(), centered @ right.get())
        np.testing.assert_allclose((op.H @ left).get(), centered.T @ left.get())


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("compact", [False, True])
def test_descending_long_csr_products(dtype, compact):
    rng = np.random.default_rng(42)
    # Two full 1024-column tiles, a partial tile and a short final row group.
    host = scipy_sparse.random(129, 2113, density=0.35, format="csr", random_state=rng, dtype=dtype)
    cols = cp.asarray(host.shape[1] - 1 - host.indices)
    x = sparse.csr_matrix((cp.asarray(host.data), cols, cp.asarray(host.indptr)), shape=host.shape)
    reference = host.astype(np.float64)[:, ::-1]
    view, reversed_rows = _prepare_csr(x)
    assert reversed_rows
    adjoint = _CSRAdjoint(view)
    if compact:
        view = _csr_canonical._compact_csr(view)
        adjoint = _CSRAdjoint(view)
        assert adjoint.bounds is view.bounds
    assert adjoint.index is None and adjoint.interval == (256 if compact else 1024)
    op = mean_centered_operator(view, adjoint=adjoint, rows_reversed=reversed_rows)
    tol = max(1e-12, 64 * np.finfo(dtype).eps)
    for product, expected in ((op, reference), (op.H, reference.T)):
        for tail in ((), (60,)):
            rhs = cp.asarray(rng.standard_normal((product.shape[1], *tail), dtype=dtype))
            # The adjoint reverses its input internally to match the physical rows.
            if product is op:
                rhs = rhs[::-1]
            result = (product @ rhs).get()
            np.testing.assert_allclose(result, expected @ rhs.get(), rtol=tol, atol=tol)
            assert result.tobytes() == (product @ rhs).get().tobytes()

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
    cols = cp.tile(cp.arange(7, -1, -1, dtype=cp.int32), len(dense))
    ptr = cp.arange(len(dense) + 1, dtype=cp.int32) * 8
    values = cp.asarray(dense[:, ::-1].copy().ravel())
    x = sparse.csr_matrix((values, cols, ptr), shape=dense.shape)
    model = PCA_sparse_svd(4, svd_solver=solver, zero_center=zero_center, rng=42)
    scores = model.fit_transform(x)
    centered = dense - dense[0] if zero_center else dense
    if zero_center:
        centered -= centered.mean(axis=0)
    np.testing.assert_allclose(scores.get(), centered @ model.components_.get().T, atol=1e-12)
    np.testing.assert_allclose(model.transform(x).get(), scores.get(), atol=1e-12)
    np.testing.assert_array_equal(x.data.get(), dense[:, ::-1].ravel())
    np.testing.assert_array_equal(x.indices.get(), np.tile(np.arange(7, -1, -1), len(dense)))


@pytest.mark.parametrize("width", [1, 128, 513, 2048])
def test_unsorted_csr_workspace(width, monkeypatch, cupy_pool):
    def reject(*args, **kwargs):
        pytest.fail("Short CSR rows should sort on chip")

    monkeypatch.setattr(cp, "lexsort", reject)
    monkeypatch.setattr(sparse.csr_matrix, "tocoo", reject)
    rows = 256
    data = cp.arange(rows * width, dtype=cp.float32)
    cols = cp.tile(cp.arange(width, 0, -1, dtype=cp.int32), rows)
    ptr = cp.arange(rows + 1, dtype=cp.int32) * width
    x = sparse.csr_matrix((data, cols, ptr), shape=(rows, width + 1))
    before = cupy_pool.total_bytes()
    result = _canonical_csr(x)
    # Allow output buffers and small row metadata, but no global COO or permutation arrays.
    assert cupy_pool.total_bytes() - before <= data.nbytes + cols.nbytes + (1 << 20)
    if width == 1:
        assert result is x
    assert result.has_canonical_format
    np.testing.assert_array_equal(
        result.indices.get().reshape(rows, width), np.tile(np.arange(1, width + 1), (rows, 1))
    )
    np.testing.assert_array_equal(
        result.data.get().reshape(rows, width), np.arange(rows * width).reshape(rows, width)[:, ::-1]
    )
    np.testing.assert_array_equal(x.data.get(), np.arange(rows * width))
    np.testing.assert_array_equal(x.indices.get().reshape(rows, width), np.tile(np.arange(width, 0, -1), (rows, 1)))


@pytest.mark.parametrize("offset", [0, 2**31])
@pytest.mark.parametrize("width", [64, 2048, 2050])
def test_stable_csr_duplicates(width, offset, monkeypatch):
    monkeypatch.setattr(_csr_canonical, "_BATCH_NNZ", 256)
    # Empty rows, a duplicate run spanning warps and two rows spanning several batch targets.
    cols = cp.asarray([2] * (width - 4) + [1, 2, 1, 2], dtype=cp.int64) + offset
    values = cp.zeros(width, dtype=cp.complex64)
    values[0] = 2**60
    values[-4:] = cp.asarray([3j, -(2**60), -3j, 1])
    ptr = cp.asarray([0, 0, width, width, 2 * width, 2 * width], dtype=cp.int64)
    x = sparse.csr_matrix((cp.tile(values, 2), cp.tile(cols, 2), ptr), shape=(5, offset + 3))
    x.indptr = ptr  # Cover mixed index widths when CuPy downcasts small columns.
    result = _canonical_csr(x)
    assert result.has_canonical_format
    assert result.indices.dtype == result.indptr.dtype == cp.int64
    np.testing.assert_array_equal(result.indptr.get(), [0, 0, 2, 2, 4, 4])
    np.testing.assert_array_equal(result.indices.get(), np.array([1, 2, 1, 2]) + offset)
    np.testing.assert_array_equal(result.data.get(), [0, 1, 0, 1])
    np.testing.assert_array_equal(x.indices.get(), np.tile(cols.get(), 2))
    np.testing.assert_array_equal(x.data.get(), np.tile(values.get(), 2))


def test_stable_coo_duplicates():
    rows = cp.array([2, 0, 2, 2])
    cols = cp.array([1, 0, 1, 1])
    data = cp.array([2**60, 3, -(2**60), 1], dtype=cp.float64)
    x = sparse.coo_matrix((data, (rows, cols)), shape=(4, 3))
    result = _canonical_csr(x)
    np.testing.assert_array_equal(result.indptr.get(), [0, 1, 1, 2, 2])
    np.testing.assert_array_equal(result.indices.get(), [0, 1])
    np.testing.assert_array_equal(result.data.get(), [3, 1])

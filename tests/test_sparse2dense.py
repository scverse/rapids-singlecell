from __future__ import annotations

import cupy as cp
import pytest
from cupyx.scipy.sparse import csc_matrix, csr_matrix

from rapids_singlecell.preprocessing._utils import _sparse_to_dense


def _make_small_csr(dtype=cp.float32):
    # 3x4
    indptr = cp.asarray([0, 2, 3, 4], dtype=cp.int32)
    indices = cp.asarray([0, 2, 1, 3], dtype=cp.int32)
    data = cp.asarray([1, 5, 2, 3], dtype=dtype)
    return csr_matrix((data, indices, indptr), shape=(3, 4))


def _make_small_csc(dtype=cp.float32):
    # 3x4; transpose of above to ensure different pattern
    indptr = cp.asarray([0, 1, 3, 3, 4], dtype=cp.int32)
    indices = cp.asarray([0, 0, 2, 1], dtype=cp.int32)
    data = cp.asarray([1, 5, 2, 3], dtype=dtype)
    return csc_matrix((data, indices, indptr), shape=(3, 4))


def test_sparse2dense_csr_c_order():
    X = _make_small_csr(cp.float32)
    got = _sparse_to_dense(X, order="C")
    exp = X.toarray()
    cp.testing.assert_array_equal(got, exp)


def test_sparse2dense_csr_f_order():
    X = _make_small_csr(cp.float64)
    got = _sparse_to_dense(X, order="F")
    exp = X.toarray()
    cp.testing.assert_array_equal(got, exp)


def test_sparse2dense_csc_c_order():
    X = _make_small_csc(cp.float32)
    got = _sparse_to_dense(X, order="C")
    exp = X.toarray()
    cp.testing.assert_array_equal(got, exp)


def test_sparse2dense_csc_f_order():
    X = _make_small_csc(cp.float64)
    got = _sparse_to_dense(X, order="F")
    exp = X.toarray()
    cp.testing.assert_array_equal(got, exp)


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("transpose", [False, True], ids=["csr", "csc"])
def test_sparse2dense_add_to(order, transpose):
    # Two entries at (0, 1) must both add to the existing value.
    X = csr_matrix((cp.array([2.0, 3.0]), cp.array([1, 1]), cp.array([0, 2, 2])), shape=(2, 3))
    expected = cp.array([[0.0, 5.0, 0.0], [0.0, 0.0, 0.0]])
    if transpose:
        X, expected = X.T, expected.T
    buf = cp.full(X.shape, -1.0, dtype=X.dtype, order=order)
    result = _sparse_to_dense(X, add_to=buf)

    assert result is buf
    cp.testing.assert_array_equal(result, expected - 1)


def test_sparse2dense_rejects_incompatible_buffer():
    X = _make_small_csr()
    with pytest.raises(ValueError, match="shape"):
        _sparse_to_dense(X, add_to=cp.zeros((1, 1), dtype=X.dtype))
    with pytest.raises(ValueError, match="dtype"):
        _sparse_to_dense(X, add_to=cp.zeros(X.shape, dtype=cp.float64))
    with pytest.raises(ValueError, match="contiguous"):
        _sparse_to_dense(X, add_to=cp.zeros((3, 8), dtype=X.dtype)[:, ::2])


def test_sparse2dense_uses_current_stream(monkeypatch):
    from unittest.mock import Mock

    from rapids_singlecell._cuda import _sparse2dense_cuda

    launch = Mock(wraps=_sparse2dense_cuda.sparse2dense)
    monkeypatch.setattr(_sparse2dense_cuda, "sparse2dense", launch)
    with cp.cuda.Stream(non_blocking=True) as stream:
        X = _make_small_csr()
        got = _sparse_to_dense(X)
        cp.testing.assert_array_equal(got, X.toarray())
    launch.assert_called_once()
    assert launch.call_args.kwargs["stream"] == stream.ptr


def test_sparse2dense_random_shapes_seeded():
    rs = cp.random.RandomState(123)
    for dtype in (cp.float32, cp.float64):
        for m, n in [(1, 1), (2, 3), (7, 5), (16, 16)]:
            dense = rs.rand(m, n).astype(dtype)
            dense[dense < 0.7] = 0  # sparsify
            csr = csr_matrix(dense)
            csc = csc_matrix(dense)
            got_csr_c = _sparse_to_dense(csr, order="C")
            got_csr_f = _sparse_to_dense(csr, order="F")
            got_csc_c = _sparse_to_dense(csc, order="C")
            got_csc_f = _sparse_to_dense(csc, order="F")
            exp = csr.toarray()
            cp.testing.assert_array_equal(got_csr_c, exp)
            cp.testing.assert_array_equal(got_csr_f, exp)
            cp.testing.assert_array_equal(got_csc_c, exp)
            cp.testing.assert_array_equal(got_csc_f, exp)

"""Parity tests for the sparse (CSR) edistance data path.

The sparse path densifies each feature window inside the kernel instead of
materializing the N x G dense matrix. Both paths center the rows alike and
run the same arithmetic, so the results match bit for bit while one block
sums each group pair. Unsorted columns are sorted first and the kernels sum
duplicate entries.
"""

from __future__ import annotations

import cupy as cp
import cupyx.scipy.sparse as cpsp
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csc_matrix, csr_matrix
from scipy.spatial.distance import cdist

from rapids_singlecell.pertpy_gpu import Distance
from rapids_singlecell.pertpy_gpu._metrics._edistance import _materialize_source

N_GROUPS = 4
CELLS_PER_GROUP = 30
DENSITY = 0.3


def _make_matrix(n_features: int, dtype, *, seed: int = 0) -> np.ndarray:
    """Group-separated, ~``DENSITY``-dense matrix (zeros make it genuinely sparse)."""
    rng = np.random.default_rng(seed)
    blocks = [(rng.normal(size=(CELLS_PER_GROUP, n_features)) + i).astype(dtype) for i in range(N_GROUPS)]
    X = np.vstack(blocks)
    X[rng.random(X.shape) > DENSITY] = 0.0
    return X


def _obs() -> pd.DataFrame:
    labels = [f"g{i}" for i in range(N_GROUPS) for _ in range(CELLS_PER_GROUP)]
    cats = [f"g{i}" for i in range(N_GROUPS)]
    return pd.DataFrame({"group": pd.Categorical(labels, categories=cats)}).rename(str)


def _dense_adata(X: np.ndarray) -> AnnData:
    adata = AnnData(X.astype(np.float32).copy(), obs=_obs())
    adata.obsm["emb"] = cp.asarray(X, dtype=cp.dtype(X.dtype))
    return adata


def _unsorted(X: np.ndarray) -> csr_matrix:
    """``X`` with the columns of each row in descending order."""
    rev = csr_matrix(X[::-1])  # its arrays read backwards are X with descending columns
    return csr_matrix((rev.data[::-1], rev.indices[::-1], rev.nnz - rev.indptr[::-1]), shape=X.shape)


def _halves(m: csr_matrix) -> csr_matrix:
    """Every entry of ``m`` as two of half its value."""
    return csr_matrix((np.repeat(m.data / 2, 2), np.repeat(m.indices, 2), 2 * m.indptr), shape=m.shape)


def test_two_array_distance_without_native_extension(monkeypatch) -> None:
    import sys

    from rapids_singlecell import _cuda
    from rapids_singlecell.pertpy_gpu import _metrics

    monkeypatch.setattr(_cuda, "_edistance_cuda", None)
    monkeypatch.delitem(sys.modules, _metrics._edistance.__name__)
    monkeypatch.delattr(_metrics, "_edistance")
    assert Distance()(np.array([[1.0]]), np.array([[2.0]])) == 2.0


def test_sparse_contrasts_budget_padded_centers(monkeypatch) -> None:
    from rapids_singlecell.pertpy_gpu._metrics import _edistance

    obs = pd.DataFrame({"group": np.tile(["a", "b"], 5), "split": np.repeat(np.arange(5), 2)}).rename(str)
    adata = AnnData(csr_matrix(np.tile([[0], [1]], (5, 1)), dtype=np.float32), obs=obs)
    contrasts = pd.DataFrame({"group": "a", "reference": "b", "split": np.arange(5)})
    monkeypatch.setattr(_edistance, "_CENTER_VALUES", 128)  # room for two padded float16 centers

    def load(*args):
        source = _materialize_source(*args)
        assert source.nm.size <= _edistance._CENTER_VALUES
        return source

    monkeypatch.setattr(_edistance, "_materialize_source", load)
    result = Distance(layer_key="X", precision="float16").contrast_distances(adata, contrasts)
    np.testing.assert_array_equal(result["edistance"], np.full(5, 2.0))


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize(
    "values",
    [
        np.float32([[2.0**120, -1], [2.0**120, 1]]),
        np.float64([[2.0**1020, -1], [2.0**1020, 1]]),
        np.float64([[2.0**40 + 1, -(2.0**-30)], [2.0**40 + 1, 2.0**-30]]),
        np.float32([[0], [2.0**-60], [2.0**-59], [1]]),
    ],
    ids=["large-f32-center", "large-f64-center", "constant-feature", "unsampled-outlier"],
)
def test_pairwise_preserves_singleton_distances(values, sparse, monkeypatch) -> None:
    from rapids_singlecell.pertpy_gpu._metrics import _edistance

    monkeypatch.setattr(_edistance, "_SAMPLE_ROWS", 2)
    obs = pd.DataFrame({"group": pd.Categorical(range(len(values)))}).rename(str)
    adata = AnnData(csr_matrix(values) if sparse else values, obs=obs)
    got = Distance(layer_key="X").pairwise(adata, groupby="group", multi_gpu=False)
    np.testing.assert_allclose(got, 2 * cdist(values, values), rtol=2e-6, atol=0)


@pytest.mark.parametrize("layout", ["dense", "csr", "duplicates"])
@pytest.mark.parametrize(
    ("dtype", "precision", "offset"), [(np.float32, "auto", 2**16), (np.float64, "float32", 2**40)]
)
def test_float32_tight_groups_far_from_center(layout, dtype, precision, offset) -> None:
    X = np.zeros((6, 65), dtype=dtype)
    X[:, 0] = X[:, -1] = [offset, offset + 1, offset + 4, offset + 5, -2 * offset - 5, -2 * offset - 5]
    X[0, 1], X[1, 63] = 1, -1  # The two sparse rows also have columns that occur in only one of them.
    obs = pd.DataFrame({"group": pd.Categorical(["a", "a", "b", "b", "c", "c"])}).rename(str)
    data = X if layout == "dense" else csr_matrix(X)
    adata = AnnData(_halves(data) if layout == "duplicates" else data, obs=obs)
    a, b = np.split(X[:4].astype(np.float64), 2)
    expected = 2 * cdist(a, b).mean() - cdist(a, a)[0, 1] - cdist(b, b)[0, 1]

    distance = Distance(layer_key="X", precision=precision)
    pairwise = distance.pairwise(adata, groupby="group", multi_gpu=False)
    onesided = distance.onesided_distances(adata, groupby="group", selected_group="a", multi_gpu=False)
    np.testing.assert_allclose([pairwise.loc["a", "b"], onesided.loc["b"]], expected, rtol=2e-6)


@pytest.mark.parametrize("precision", ["float32", "float64", "float16"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sparse_equals_dense_bitwise(precision, dtype) -> None:
    """CSR input gives the dense result bit for bit, also with unsorted columns and two duplicate entries per value."""
    X = _make_matrix(72, dtype)  # more than the 64 features of one float16 window of the CSR loader
    X[:, 0], X[0, 0] = 1000, 0  # the scale comes from a zero the CSR input does not store
    kwargs = {"metric": "edistance", "precision": precision}
    csr, unsorted = csr_matrix(X), _unsorted(X)
    host = [unsorted, unsorted.copy(), _halves(csr), _halves(unsorted), unsorted.copy(), unsorted.copy()]
    device = [cpsp.csr_matrix(m) for m in host]
    assert not device[1].has_canonical_format  # cached: still False once its columns are sorted
    for name in ("data", "indices", "indptr"):  # in every other element of larger buffers
        setattr(device[-2], name, cp.repeat(getattr(device[-2], name), 2)[::2])
    device[-1].data = cp.concatenate([device[-1].data[:1], device[-1].data])[1:]
    assert device[-1].data.data.ptr % 16  # values that do not start on a 16-byte boundary
    for groups in (["g0", "g2"], None):
        ref = Distance(obsm_key="emb", **kwargs).pairwise(_dense_adata(X), groupby="group", groups=groups)
        for matrix in (csr, *device):
            adata = AnnData(matrix, obs=_obs())
            got = Distance(layer_key="X", **kwargs).pairwise(adata, groupby="group", groups=groups)
            assert got.values.dtype == dtype
            np.testing.assert_array_equal(got.values, ref.values)
        # The caller's device matrix keeps its duplicates; a subset of the groups reads it as it is,
        # all groups sort its columns in place, those of a strided or unaligned matrix in a copy
        for m, expected in zip(device, host, strict=True):
            for name in ("data", "indices", "indptr"):
                np.testing.assert_array_equal(getattr(m, name).get(), getattr(expected, name))
            if m.data.flags.c_contiguous and not m.data.data.ptr % 16:
                expected.sort_indices()


@pytest.mark.parametrize("selector", [None, np.arange(0, 60, 2)])
def test_duplicates_flag(selector) -> None:
    """Only a matrix with duplicates takes the summing loop; an unsorted one is asked after the sort."""
    X = _make_matrix(72, np.float32)
    csr, unsorted = csr_matrix(X), _unsorted(X)

    def flag(m):
        return _materialize_source(m, selector, "float32").duplicates

    assert not flag(csr) and not flag(cpsp.csr_matrix(csr))
    assert flag(_halves(csr)) and flag(cpsp.csr_matrix(_halves(csr)))
    if selector is None:
        assert not flag(unsorted) and not flag(cpsp.csr_matrix(unsorted))


@pytest.mark.parametrize("which", ["indptr", "indices"])
@pytest.mark.parametrize("halves", [False, True])
def test_two_index_dtypes(which, halves) -> None:
    """A matrix used whole with int64 ``indptr`` or int64 ``indices`` gives the dense result; unsorted it is refused."""
    X = _make_matrix(72, np.float32)
    distance = Distance(metric="edistance", layer_key="X")
    ref = Distance(metric="edistance", obsm_key="emb").pairwise(_dense_adata(X), groupby="group")
    m = cpsp.csr_matrix(_halves(csr_matrix(X)) if halves else csr_matrix(X))
    assert m.has_sorted_indices  # cached: CuPy cannot scan two index dtypes
    setattr(m, which, getattr(m, which).astype(cp.int64))
    got = distance.pairwise(AnnData(m, obs=_obs()), groupby="group")
    np.testing.assert_array_equal(got.values, ref.values)
    m = cpsp.csr_matrix(_unsorted(X))
    assert not m.has_sorted_indices  # cached: CuPy would sort it into a wrong order
    setattr(m, which, getattr(m, which).astype(cp.int64))
    with pytest.raises(ValueError, match="one index dtype"):
        distance.pairwise(AnnData(m, obs=_obs()), groupby="group")


@pytest.mark.parametrize("precision", ["float32", "float64", "float16"])
@pytest.mark.parametrize("factor", [2.0**20, 2.0**-20, -1.0])
def test_scaled_input(precision, factor) -> None:
    """Input times a power of two, or negated, gives the same bits times that power: the scale follows the data."""
    X = _make_matrix(72, np.float32)
    X[:, 0], X[0, 0] = 1000, 0  # the largest centered value lies below the column mean, above it once negated
    kwargs = {"metric": "edistance", "precision": precision}
    ref = Distance(obsm_key="emb", **kwargs).pairwise(_dense_adata(X), groupby="group").values
    X *= np.float32(factor)
    sparse = AnnData(csr_matrix(X), obs=_obs())
    for adata, where in ((_dense_adata(X), {"obsm_key": "emb"}), (sparse, {"layer_key": "X"})):
        got = Distance(**where, **kwargs).pairwise(adata, groupby="group")
        np.testing.assert_array_equal(got.values, ref * np.float32(abs(factor)))


@pytest.mark.parametrize("precision", ["float32", "float64", "float16"])
@pytest.mark.parametrize("used", [2, 3])  # of the four groups; dense contrasts on 3 of them load the whole array
@pytest.mark.parametrize("offset", [30, 1e6])  # of the other groups: a center of all cells keeps or drops them
def test_center_of_read_cells(precision, used, offset) -> None:
    """Some groups of the data give the bits of their cells alone: the center comes from the cells a call reads."""
    X = _make_matrix(72, np.float64 if precision == "float64" else np.float32)  # float64 results for float64 data
    X[used * CELLS_PER_GROUP :] += offset  # the other groups are not read below
    groups = [f"g{i}" for i in range(used)]
    contrasts = pd.DataFrame({"group": groups[1:], "reference": "g0"})

    def results(n):  # of the used groups from the first n cells, dense and CSR
        adata = AnnData(csr_matrix(X[:n]), obs=_obs()[:n])
        adata.obsm["emb"] = cp.asarray(X[:n])
        for where in ({"obsm_key": "emb"}, {"layer_key": "X"}):
            distance = Distance(metric="edistance", precision=precision, **where)
            yield distance.pairwise(adata, groupby="group", groups=groups).values
            yield distance.contrast_distances(adata, contrasts)["edistance"].values

    for got, expected in zip(results(len(X)), results(used * CELLS_PER_GROUP), strict=True):
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("precision", ["float32", "float16"])
def test_center_of_listed_rows(precision) -> None:
    """A strided sample of the rows a call lists is the sample of those rows as an array of their own."""
    rng = np.random.default_rng(0)
    X = cp.asarray(rng.normal(size=(20_000, 4)), dtype=cp.float32)
    rows = cp.asarray(rng.permutation(len(X))[:17_000], dtype=cp.int32)  # more than the sample holds, shuffled
    got, expected = _materialize_source(X, None, precision, rows), _materialize_source(X[rows], None, precision)
    assert got.sc == expected.sc
    cp.testing.assert_array_equal(got.nm, expected.nm)


def test_scale_follows_spread() -> None:
    """The scale comes from the spread of a column around its mean, not from its distance from zero."""
    X = cp.asarray(_make_matrix(72, np.float32))
    sc = _materialize_source(X, None, "float16").sc
    X[:, 0] = 4096
    assert _materialize_source(X, None, "float16").sc == sc


def test_sparse_big_endian_values() -> None:
    """Host CSR values in another byte order give the result of their native dtype."""
    X = _make_matrix(40, np.float64)
    m = csr_matrix(X)
    m.data = m.data.astype(">f8")
    got = Distance(metric="edistance", layer_key="X").pairwise(AnnData(m, obs=_obs()), groupby="group")
    ref = Distance(metric="edistance", obsm_key="emb").pairwise(_dense_adata(X), groupby="group")
    assert got.values.dtype == np.float64
    np.testing.assert_array_equal(got.values, ref.values)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("case", ["nan", "all_zero"])
def test_sparse_equals_dense_nan_and_all_zero(dtype, case) -> None:
    """As for dense input, a NaN only costs the group of its cell and an all-zero matrix gives zeros."""
    X = _make_matrix(40, dtype)
    if case == "nan":
        X[0, 3] = np.copysign(np.nan, -1)  # the sign-set NaN that arithmetic such as 0 / 0 produces
    else:
        X[:] = 0
    ref = Distance(metric="edistance", obsm_key="emb").pairwise(_dense_adata(X), groupby="group")
    got = Distance(metric="edistance", layer_key="X").pairwise(AnnData(csr_matrix(X), obs=_obs()), groupby="group")
    np.testing.assert_array_equal(got.values, ref.values)
    assert not got.values.any() if case == "all_zero" else np.isfinite(got.values[1:, 1:]).all()


@pytest.mark.parametrize("dtype,atol", [(np.float32, 1e-4), (np.float64, 1e-9)])
@pytest.mark.parametrize("n_features", [40, 200])
def test_pairwise_sparse_matches_dense(dtype, atol, n_features) -> None:
    """Sparse X and a sparse layer both match the dense obsm path."""
    X = _make_matrix(n_features, dtype)
    dense = _dense_adata(X)
    sparse = AnnData(csr_matrix(X.astype(dtype).copy()), obs=_obs())
    sparse.layers["counts"] = csr_matrix(X.astype(dtype).copy())

    ref = Distance(metric="edistance", obsm_key="emb").pairwise(dense, groupby="group")
    via_x = Distance(metric="edistance", layer_key="X").pairwise(sparse, groupby="group")
    via_layer = Distance(metric="edistance", layer_key="counts").pairwise(sparse, groupby="group")

    np.testing.assert_allclose(via_x.values, ref.values, atol=atol)
    np.testing.assert_allclose(via_layer.values, ref.values, atol=atol)


def test_pairwise_sparse_matches_cdist_ground_truth() -> None:
    """Energy distance from the sparse kernel matches a CPU cdist computation."""
    X = _make_matrix(30, np.float64, seed=1)
    expected = np.zeros((N_GROUPS, N_GROUPS))
    for i in range(N_GROUPS):
        a = X[i * CELLS_PER_GROUP : (i + 1) * CELLS_PER_GROUP]
        for j in range(N_GROUPS):
            if i == j:
                continue
            b = X[j * CELLS_PER_GROUP : (j + 1) * CELLS_PER_GROUP]
            d_xy = cdist(a, b).mean()
            d_xx = cdist(a, a)[np.triu_indices(len(a), 1)].mean()
            d_yy = cdist(b, b)[np.triu_indices(len(b), 1)].mean()
            expected[i, j] = 2 * d_xy - d_xx - d_yy

    sparse = AnnData(csr_matrix(X.copy()), obs=_obs())
    result = Distance(metric="edistance", layer_key="X").pairwise(sparse, groupby="group")
    np.testing.assert_allclose(result.values, expected, atol=1e-9)


def test_onesided_sparse_matches_dense() -> None:
    X = _make_matrix(50, np.float32)
    dense = _dense_adata(X)
    sparse = AnnData(csr_matrix(X.copy()), obs=_obs())

    ref = Distance(metric="edistance", obsm_key="emb").onesided_distances(dense, groupby="group", selected_group="g0")
    got = Distance(metric="edistance", layer_key="X").onesided_distances(sparse, groupby="group", selected_group="g0")
    np.testing.assert_allclose(got.values, ref.values, atol=1e-4)


def test_subset_of_groups_sparse_matches_dense() -> None:
    X = _make_matrix(40, np.float32)
    dense = _dense_adata(X)
    sparse = AnnData(csr_matrix(X.copy()), obs=_obs())

    ref = Distance(metric="edistance", obsm_key="emb").pairwise(dense, groupby="group", groups=["g0", "g2"])
    got = Distance(metric="edistance", layer_key="X").pairwise(sparse, groupby="group", groups=["g0", "g2"])
    np.testing.assert_allclose(got.values, ref.values, atol=1e-4)


def test_contrast_distances_sparse_matches_dense() -> None:
    X = _make_matrix(40, np.float32)
    dense = _dense_adata(X)
    sparse = AnnData(csr_matrix(X.copy()), obs=_obs())

    contrasts = Distance.create_contrasts(dense, groupby="group", selected_group="g0")
    ref = Distance(metric="edistance", obsm_key="emb").contrast_distances(dense, contrasts)
    got = Distance(metric="edistance", layer_key="X").contrast_distances(sparse, contrasts)
    np.testing.assert_allclose(got["edistance"].values, ref["edistance"].values, atol=1e-4)


def test_bootstrap_sparse_matches_dense() -> None:
    """Bootstrap resamples cell_indices, which is layout-agnostic; same seed ->
    identical resampling, so sparse and dense must agree."""
    X = _make_matrix(40, np.float32)
    dense = _dense_adata(X)
    sparse = AnnData(csr_matrix(X.copy()), obs=_obs())

    ref_mean, ref_var = Distance(metric="edistance", obsm_key="emb").pairwise(
        dense, groupby="group", bootstrap=True, n_bootstrap=20, random_state=7
    )
    got_mean, got_var = Distance(metric="edistance", layer_key="X").pairwise(
        sparse, groupby="group", bootstrap=True, n_bootstrap=20, random_state=7
    )
    np.testing.assert_allclose(got_mean.values, ref_mean.values, atol=1e-4)
    np.testing.assert_allclose(got_var.values, ref_var.values, atol=1e-4)


def test_integer_counts_sparse_matches_dense() -> None:
    """Raw integer-count CSR (a common ``adata.X``) is cast to float32 by the
    loader before reaching the kernel."""
    rng = np.random.default_rng(5)
    counts = rng.poisson(0.5, size=(N_GROUPS * CELLS_PER_GROUP, 40)).astype(np.int32)
    dense = _dense_adata(counts.astype(np.float32))
    sparse = AnnData(csr_matrix(counts.copy()), obs=_obs())

    ref = Distance(metric="edistance", obsm_key="emb").pairwise(dense, groupby="group")
    got = Distance(metric="edistance", layer_key="X").pairwise(sparse, groupby="group")
    np.testing.assert_allclose(got.values, ref.values, atol=1e-4)


@pytest.mark.parametrize("fmt", ["csc", "gpu_csr"])
def test_non_csr_sparse_inputs(fmt) -> None:
    """CSC (host) and an already-on-GPU cupyx CSR are read as CSR with sorted columns."""
    X = _make_matrix(30, np.float64, seed=1)
    dense = _dense_adata(X)
    adata = AnnData(X.astype(np.float64).copy(), obs=_obs())
    if fmt == "csc":
        adata.layers["sp"] = csc_matrix(X.copy())
    else:
        adata.layers["sp"] = cpsp.csr_matrix(cp.asarray(X))

    ref = Distance(metric="edistance", obsm_key="emb").pairwise(dense, groupby="group")
    got = Distance(metric="edistance", layer_key="sp").pairwise(adata, groupby="group")
    np.testing.assert_allclose(got.values, ref.values, atol=1e-9)

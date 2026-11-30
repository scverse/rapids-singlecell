from __future__ import annotations

from pathlib import Path

import cupy as cp
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData, read_h5ad
from cupyx.scipy import sparse as sparse_gpu
from scipy import sparse, stats

from rapids_singlecell.gr import spatial_autocorr

MULTI_GPU_AVAILABLE = cp.cuda.runtime.getDeviceCount() >= 2

MORAN_I = "moranI"
GEARY_C = "gearyC"


@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_autocorr_consistency(mode):
    file = Path(__file__).parent / Path("_data/dummy.h5ad")
    dummy_adata = read_h5ad(file)

    spatial_autocorr(dummy_adata, mode=mode)
    df1 = spatial_autocorr(dummy_adata, mode=mode, copy=True, n_perms=50)
    df2 = spatial_autocorr(dummy_adata, mode=mode, copy=True, n_perms=50)

    idx_df = df1.index.values
    idx_adata = dummy_adata[:, dummy_adata.var.highly_variable.values].var_names.values

    if mode == "moran":
        UNS_KEY = MORAN_I
    elif mode == "geary":
        UNS_KEY = GEARY_C

    assert UNS_KEY in dummy_adata.uns.keys()
    assert "pval_sim_fdr_bh" in df1
    assert "pval_norm_fdr_bh" in dummy_adata.uns[UNS_KEY]
    assert dummy_adata.uns[UNS_KEY].columns.shape == (4,)
    assert df1.columns.shape == (9,)
    # test pval_norm same
    np.testing.assert_allclose(df1["pval_norm"].values, df2["pval_norm"].values, atol=1e-5, rtol=1e-5)
    # test highly variable
    assert dummy_adata.uns[UNS_KEY].shape != df1.shape
    # assert idx are sorted and contain same elements
    assert not np.array_equal(idx_df, idx_adata)


@pytest.mark.parametrize("mode", ["moran", "geary"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_autocorr_sparse(mode, dtype):
    """Test spatial_autocorr with sparse data and different dtypes."""
    file = Path(__file__).parent / Path("_data/dummy.h5ad")
    dummy_adata = read_h5ad(file)

    # Convert to sparse with specified dtype
    dummy_adata.X = sparse.csr_matrix(dummy_adata.X, dtype=dtype)

    df = spatial_autocorr(dummy_adata, mode=mode, copy=True, n_perms=None)

    stat_col = "I" if mode == "moran" else "C"
    assert stat_col in df.columns
    assert "pval_norm" in df.columns
    # Check no inf or nan values in the statistic
    assert not np.any(np.isinf(df[stat_col].values))
    # Some nan is expected for zero-variance genes, but not all
    assert not np.all(np.isnan(df[stat_col].values))


@pytest.mark.parametrize("mode", ["moran", "geary"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_autocorr_dense(mode, dtype):
    """Test spatial_autocorr with dense data and different dtypes."""
    file = Path(__file__).parent / Path("_data/dummy.h5ad")
    dummy_adata = read_h5ad(file)

    # Convert to dense with specified dtype
    if sparse.issparse(dummy_adata.X):
        dummy_adata.X = dummy_adata.X.toarray().astype(dtype)
    else:
        dummy_adata.X = dummy_adata.X.astype(dtype)

    df = spatial_autocorr(dummy_adata, mode=mode, copy=True, n_perms=None)

    stat_col = "I" if mode == "moran" else "C"
    assert stat_col in df.columns
    assert "pval_norm" in df.columns
    # Check no inf or nan values in the statistic
    assert not np.any(np.isinf(df[stat_col].values))
    assert not np.all(np.isnan(df[stat_col].values))


@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_autocorr_sparse_dense_consistency(mode):
    """Test that sparse and dense give consistent results."""
    file = Path(__file__).parent / Path("_data/dummy.h5ad")
    adata_dense = read_h5ad(file)
    adata_sparse = read_h5ad(file)

    # Use float64 for both
    adata_dense.X = adata_dense.X.astype(np.float64)
    adata_sparse.X = sparse.csr_matrix(adata_sparse.X, dtype=np.float64)

    df_dense = spatial_autocorr(adata_dense, mode=mode, copy=True, n_perms=None)
    df_sparse = spatial_autocorr(adata_sparse, mode=mode, copy=True, n_perms=None)

    stat_col = "I" if mode == "moran" else "C"

    # Results should be very close between sparse and dense
    np.testing.assert_allclose(
        df_dense[stat_col].values,
        df_sparse[stat_col].values,
        rtol=1e-5,
        atol=1e-5,
    )


def test_autocorr_dtype_parameter():
    """Test that the dtype parameter works correctly."""
    file = Path(__file__).parent / Path("_data/dummy.h5ad")
    adata = read_h5ad(file)

    # Input is float64, but force float32 computation
    adata.X = adata.X.astype(np.float64)

    df_f32 = spatial_autocorr(adata, mode="moran", copy=True, n_perms=None, dtype=np.float32)
    df_f64 = spatial_autocorr(adata, mode="moran", copy=True, n_perms=None, dtype=np.float64)

    # Both should produce valid results
    assert not np.any(np.isinf(df_f32["I"].values))
    assert not np.any(np.isinf(df_f64["I"].values))

    # Results should be close but not identical due to precision differences
    np.testing.assert_allclose(
        df_f32["I"].values,
        df_f64["I"].values,
        rtol=1e-4,
        atol=1e-4,
    )


def test_autocorr_float32_nan_raises_error():
    """Test that float32 nan/inf raises an error with helpful message."""
    from anndata import AnnData

    # Create data with a constant gene (zero variance) that causes nan in float32
    np.random.seed(42)
    n_cells = 100
    n_genes = 5

    X = np.random.rand(n_cells, n_genes).astype(np.float32)
    # Make one gene constant - this will cause division by zero (nan)
    X[:, 0] = 1.0

    adata = AnnData(X)
    adata.var_names = [f"gene_{i}" for i in range(n_genes)]

    # Create simple connectivity
    from sklearn.neighbors import kneighbors_graph

    positions = np.random.rand(n_cells, 2)
    adj = kneighbors_graph(positions, n_neighbors=5, mode="connectivity")
    adata.obsp["spatial_connectivities"] = adj

    # Run with float32 - should raise error suggesting float64
    with pytest.raises(ValueError, match="float64"):
        spatial_autocorr(adata, mode="moran", copy=True, n_perms=None)

    # With float64, should also raise error (for constant genes) but with bug report message
    with pytest.raises(ValueError, match="bug report"):
        spatial_autocorr(adata, mode="moran", copy=True, n_perms=None, dtype=np.float64)


@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_autocorr_constant_gene_stops_after_first_block(mode):
    from unittest.mock import patch

    from rapids_singlecell._cuda import _autocorr_cuda as _ac

    x = np.random.default_rng(0).random((12, 65), dtype=np.float32)
    x[:, 0] = 0
    adata = AnnData(x)
    adata.obsp["spatial_connectivities"] = sparse.eye(12, format="csr")
    with patch.object(_ac, "sums", wraps=_ac.sums) as sums, pytest.raises(ValueError, match="constant"):
        spatial_autocorr(adata, mode=mode, n_perms=10, multi_gpu=False)
    sums.assert_called_once()


@pytest.mark.skipif(not MULTI_GPU_AVAILABLE, reason="Requires >= 2 GPUs")
@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_autocorr_multi_gpu_sparse(mode):
    """Test that multi-GPU gives same results as single GPU for sparse data."""
    file = Path(__file__).parent / Path("_data/dummy.h5ad")
    adata_single = read_h5ad(file)
    adata_multi = read_h5ad(file)

    # Use sparse float64
    adata_single.X = sparse.csr_matrix(adata_single.X, dtype=np.float64)
    adata_multi.X = sparse.csr_matrix(adata_multi.X, dtype=np.float64)

    # Single GPU
    df_single = spatial_autocorr(adata_single, mode=mode, copy=True, n_perms=50, multi_gpu=False)
    # Multi GPU
    df_multi = spatial_autocorr(adata_multi, mode=mode, copy=True, n_perms=50, multi_gpu=True)

    stat_col = "I" if mode == "moran" else "C"

    # Statistics should be identical (same computation, just parallelized)
    np.testing.assert_allclose(
        df_single[stat_col].values,
        df_multi[stat_col].values,
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.skipif(not MULTI_GPU_AVAILABLE, reason="Requires >= 2 GPUs")
@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_autocorr_multi_gpu_dense(mode):
    """Test that multi-GPU gives same results as single GPU for dense data."""
    file = Path(__file__).parent / Path("_data/dummy.h5ad")
    adata_single = read_h5ad(file)
    adata_multi = read_h5ad(file)

    # Use dense float64
    adata_single.X = adata_single.X.astype(np.float64)
    adata_multi.X = adata_multi.X.astype(np.float64)

    # Single GPU
    df_single = spatial_autocorr(adata_single, mode=mode, copy=True, n_perms=50, multi_gpu=False)
    # Multi GPU
    df_multi = spatial_autocorr(adata_multi, mode=mode, copy=True, n_perms=50, multi_gpu=True)

    stat_col = "I" if mode == "moran" else "C"

    # Statistics should be identical
    np.testing.assert_allclose(
        df_single[stat_col].values,
        df_multi[stat_col].values,
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.skipif(not MULTI_GPU_AVAILABLE, reason="Requires >= 2 GPUs")
@pytest.mark.parametrize("mode", ["moran", "geary"])
@pytest.mark.parametrize("n_perms", [49, 50, 51])
def test_autocorr_multi_gpu_odd_perms(mode, n_perms):
    """Test multi-GPU with odd number of permutations."""
    file = Path(__file__).parent / Path("_data/dummy.h5ad")
    adata = read_h5ad(file)
    adata.X = sparse.csr_matrix(adata.X, dtype=np.float64)

    df = spatial_autocorr(adata, mode=mode, copy=True, n_perms=n_perms, multi_gpu=True)

    stat_col = "I" if mode == "moran" else "C"
    assert not np.any(np.isinf(df[stat_col].values))
    # Check pval_sim exists (computed from permutations)
    assert "pval_sim" in df.columns


def _reference(x, w, mode):
    """Moran's I / Geary's C of every column of x under weights w (NumPy, float64)."""
    n = x.shape[0]
    if mode == "moran":
        xc = x - x.mean(axis=0)
        return (n / w.sum()) * (xc * (w @ xc)).sum(axis=0) / (xc * xc).sum(axis=0)
    rows, cols = w.nonzero()
    diff = x[rows] - x[cols]
    num = (np.asarray(w[rows, cols]).ravel()[:, None] * diff * diff).sum(axis=0)
    ss = ((x - x.mean(axis=0)) ** 2).sum(axis=0)
    return (n - 1) * num / (2 * w.sum() * ss)


@pytest.mark.parametrize("mode", ["moran", "geary"])
@pytest.mark.parametrize("n_perms", [None, 1, 16, 37])
@pytest.mark.parametrize("density", [0.3, 1.0])
def test_block_scores_match_reference(mode, n_perms, density):
    """Observed and permuted scores match NumPy with the kernel's permutations."""
    from rapids_singlecell._cuda import _autocorr_cuda as _ac
    from rapids_singlecell.squidpy_gpu._autocorr import _block_scores

    rng = np.random.default_rng(0)
    n, n_genes = 400, 69 if n_perms == 1 else 21
    x = rng.random((n, n_genes)) * (rng.random((n, n_genes)) < density)
    x[:5] = 0  # rows without expression are skipped
    w = sparse.random(n, n, density=0.02, format="csr", random_state=1)
    w.setdiag(0)
    w.eliminate_zeros()
    keys = None
    if n_perms:
        keys = rng.integers(0, 2**32, (n_perms, _ac.ROUNDS), dtype=np.uint32)
    adj = sparse_gpu.csr_matrix(w)
    observed, changes = _block_scores(
        cp.asarray(x),
        (adj.indptr, adj.indices, adj.data),
        cp.asarray(np.asarray(w.sum(1)).ravel()),
        cp.asarray(np.asarray(w.sum(0)).ravel()),
        None if keys is None else cp.asarray(keys),
        total=w.sum(),
        uniform=False,
        geary=mode == "geary",
    )
    np.testing.assert_allclose(observed.get(), _reference(x, w, mode), rtol=1e-10)
    if n_perms is None:
        assert changes is None
        return
    perms = observed + changes
    assert perms.shape == (n_perms, n_genes)
    for p in range(n_perms):
        pi = cp.empty(n, dtype=cp.int32)
        _ac.permutation(cp.asarray(keys[p]), out=pi)
        pi = pi.get()
        assert np.array_equal(np.sort(pi), np.arange(n))
        np.testing.assert_allclose(perms[p].get(), _reference(x, w[pi], mode), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(("key_dtype", "out_dtype"), [(cp.int64, cp.int32), (cp.uint32, cp.int64)])
def test_permutation_rejects_dtype_conversion(key_dtype, out_dtype):
    from rapids_singlecell._cuda import _autocorr_cuda as _ac

    keys = cp.arange(_ac.ROUNDS, dtype=key_dtype)
    with pytest.raises(TypeError):
        _ac.permutation(keys, out=cp.empty(8, dtype=out_dtype))


@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_autocorr_seeded_gene_blocks(mode):
    rng = np.random.default_rng(3)
    n, n_genes = 600, 70  # three blocks of up to 32 genes
    x = sparse.random(n, n_genes, density=0.2, format="csr", random_state=4)
    pos = rng.random((n, 2))
    from sklearn.neighbors import kneighbors_graph

    adata = AnnData(x.astype(np.float32))
    adata.obsp["spatial_connectivities"] = kneighbors_graph(pos, 6)
    kw = {"mode": mode, "copy": True, "n_perms": 40, "seed": 0, "corr_method": None}
    df1 = spatial_autocorr(adata, **kw)
    df2 = spatial_autocorr(adata, **kw)
    pd.testing.assert_frame_equal(df1, df2)
    stat = "I" if mode == "moran" else "C"
    expected = _reference(
        x.toarray().astype(np.float64),
        adata.obsp["spatial_connectivities"].multiply(1 / 6).tocsr(),
        mode,
    )
    np.testing.assert_allclose(
        df1[stat].sort_index(),
        pd.Series(expected, index=adata.var_names).sort_index(),
        rtol=1e-5,
    )


@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_autocorr_permutation_ties(mode):
    # Every row of W is the same. Permuting rows leaves every score unchanged.
    rng = np.random.default_rng(41)
    x = rng.normal(size=(25, 9)).astype(np.float32)
    w = np.tile(rng.random(len(x)).astype(np.float32), (len(x), 1))
    adata = AnnData(x)
    adata.obsp["spatial_connectivities"] = w
    df = spatial_autocorr(adata, mode=mode, n_perms=63, seed=17, copy=True)
    np.testing.assert_array_equal(df["pval_sim"], np.full(x.shape[1], 1 / 64))
    np.testing.assert_allclose(df["var_sim"], 0, atol=1e-29)


@pytest.mark.parametrize("geary", [False, True])
def test_permuting_unexpressed_cells_preserves_score(geary):
    from rapids_singlecell._cuda import _autocorr_cuda as _ac
    from rapids_singlecell.squidpy_gpu._autocorr import _block_scores

    rng = np.random.default_rng(13)
    n = 97
    x = np.zeros((n, 3))
    x[::7] = rng.random(x[::7].shape)
    w = sparse.diags(rng.random(n - 1), offsets=1, format="csr")
    adj = sparse_gpu.csr_matrix(w)
    pi = np.arange(n, dtype=np.int32)
    zero = x[:, 0] == 0
    pi[zero] = rng.permutation(pi[zero])
    _, change = _block_scores(
        cp.asarray(x),
        (adj.indptr, adj.indices, adj.data),
        cp.asarray(np.asarray(w.sum(1)).ravel()),
        cp.asarray(np.asarray(w.sum(0)).ravel()),
        cp.zeros((1, _ac.ROUNDS), dtype=cp.uint32),
        total=w.sum(),
        uniform=False,
        geary=geary,
        permutation=cp.asarray(pi),
    )
    np.testing.assert_array_equal(change.get(), 0)


def test_geary_float32_weighted_ties():
    # Each row connects equally to both expression levels. Moving any row leaves C unchanged.
    x = np.array([0, 1.25, 0, 1.25], dtype=np.float32)
    weights = np.zeros((4, 4), dtype=np.float32)
    weights[:, 0] = weights[:, 1] = [1.25, 2.7, 3.1, 4.3]
    adata = AnnData(x[:, None])
    adata.obsp["spatial_connectivities"] = sparse.csr_matrix(weights)
    df = spatial_autocorr(adata, mode="geary", transformation=False, n_perms=101, seed=2, copy=True)
    np.testing.assert_allclose(df["C"], 0.75)
    np.testing.assert_array_equal(df["pval_sim"], 1 / 102)
    np.testing.assert_array_equal(df["var_sim"], 0)


@pytest.mark.parametrize(("mode", "stat"), [("moran", "I"), ("geary", "C")])
@pytest.mark.parametrize("on_gpu", [False, True])
def test_autocorr_one_permutation_sparse(mode, stat, on_gpu, monkeypatch):
    from rapids_singlecell._cuda import _autocorr_cuda as _ac

    rng = np.random.default_rng(12)
    n, n_genes = 128, 321
    x = rng.integers(1, 12, (n, n_genes)) * (rng.random((n, n_genes)) < 0.12)
    x[:, 0] = 0
    x[-1, 0] = 1  # No edge points to this cell. Gene 0 ties under the shuffle.
    # Store duplicate entries in descending column order.
    csr = sparse.csr_matrix(x[:, ::-1], dtype=np.float64)
    parts = np.column_stack((0.25 * csr.data, 0.75 * csr.data))
    indices = (n_genes - 1 - csr.indices).repeat(2)
    values = sparse.csr_matrix((parts.ravel(), indices, csr.indptr * 2), shape=x.shape)
    adata = AnnData(sparse_gpu.csr_matrix(values) if on_gpu else values)
    cells = np.arange(n)
    w = sparse.csr_matrix((np.ones(n), (cells, cells // 2)), shape=(n, n))
    adata.obsp["spatial_connectivities"] = w
    keys = np.random.default_rng(17).integers(0, 2**32, _ac.ROUNDS, dtype=np.uint32)
    pi = cp.empty(n, dtype=cp.int32)
    _ac.permutation(cp.asarray(keys), out=pi)
    observed = _reference(x, w, mode)
    tied = _reference(x, w[pi.get()], mode) == observed
    assert tied[0] and not tied.all()

    host_slices = []
    getitem = type(adata.X).__getitem__

    def record_slice(matrix, key):
        if matrix is adata.X:
            host_slices.append(np.count_nonzero(key[1]))
        return getitem(matrix, key)

    monkeypatch.setattr(type(adata.X), "__getitem__", record_slice)
    for cols in (np.arange(n_genes), np.arange(0, n_genes, 10)[::-1], np.array([5, 0])):
        genes = adata.var_names[cols]
        result = spatial_autocorr(
            adata, genes=genes, mode=mode, dtype=np.float32, n_perms=1, seed=17, multi_gpu=False, copy=True
        )
        result = result.loc[genes]
        np.testing.assert_allclose(result[stat], observed[cols], atol=1e-12)
        np.testing.assert_array_equal(result["var_sim"], 0)
        np.testing.assert_array_equal(result["pval_sim"], 0.5)
        np.testing.assert_equal(result["pval_z_sim"].to_numpy(), np.where(tied[cols], np.nan, 0.0))
        np.testing.assert_equal(result["pval_z_sim_fdr_bh"].to_numpy(), np.where(tied[cols], np.nan, 0.0))
    assert host_slices == ([] if on_gpu else [2])


def test_autocorr_full_mask_with_repeated_var_names():
    adata = AnnData(np.arange(24, dtype=np.float64).reshape(8, 3))
    adata.var_names = ["A", "A", "B"]
    adata.obsp["spatial_connectivities"] = sparse.eye(8, format="csr")
    result = spatial_autocorr(adata, copy=True)
    assert result.index.value_counts().to_dict() == {"A": 2, "B": 1}


def test_autocorr_moran_weight_scaling():
    adata = AnnData(np.array([[0.0], [0.0], [1.0], [1.0]]))
    pairs = np.array([1, 0, 3, 2])
    adata.obsp["spatial_connectivities"] = sparse.csr_matrix((np.full(4, 7.0), (np.arange(4), pairs)), shape=(4, 4))
    result = spatial_autocorr(adata, mode="moran", n_perms=19, seed=0, transformation=False, copy=True)
    np.testing.assert_allclose(result["I"], 1.0)
    adata.obsp["spatial_connectivities"].data[:] = 1.0
    unit_weights = spatial_autocorr(adata, mode="moran", n_perms=19, seed=0, transformation=False, copy=True)
    pd.testing.assert_frame_equal(result, unit_weights, rtol=1e-12, atol=1e-14)
    adata.obsp["spatial_connectivities"].data[-1] = 0.0  # One isolated row after normalization.
    np.testing.assert_allclose(spatial_autocorr(adata, copy=True)["I"], 1.0)
    adata.obsp["spatial_connectivities"].data[:] = 0.0
    with pytest.raises(ValueError, match="nonzero sum of connectivity weights"):
        spatial_autocorr(adata, copy=True)


@pytest.mark.parametrize("owner", [0, pytest.param(1, marks=pytest.mark.two_gpus)])
def test_autocorr_normalization_preserves_graph(owner):
    expression = np.arange(7.0)[:, None]
    adata = AnnData(expression)
    normalized = sparse.diags([1.0], [1], shape=(7, 7), format="csr")
    weights = normalized.copy()
    weights.data[0] = 7
    with cp.cuda.Device(owner), cp.cuda.Stream(non_blocking=True):
        graph = sparse_gpu.csr_matrix(weights)
        adata.obsp["spatial_connectivities"] = graph
        with cp.cuda.Device(0):
            result = spatial_autocorr(adata, multi_gpu=False, copy=True)
        np.testing.assert_array_equal(graph.get().toarray(), weights.toarray())
    np.testing.assert_allclose(result["I"], _reference(expression, normalized, "moran"))


@pytest.mark.parametrize(("mode", "stat"), [("moran", "I"), ("geary", "C")])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_autocorr_large_offset(mode, stat, dtype):
    rng = np.random.default_rng(17)
    x = rng.integers(-4, 5, (251, 3)).astype(dtype)
    shifted = x + dtype(2**23 if dtype == np.float32 else 2**50)
    w = sparse.random(len(x), len(x), density=0.04, format="csr", random_state=7).astype(dtype)
    adata = AnnData(shifted)
    adata.obsp["spatial_connectivities"] = w
    result = spatial_autocorr(adata, mode=mode, copy=True, transformation=False)
    np.testing.assert_allclose(
        result.loc[adata.var_names, stat],
        _reference(x.astype(np.float64), w.astype(np.float64), mode),
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_array_equal(adata.X, shifted)


@pytest.mark.parametrize(("mode", "stat"), [("moran", "I"), ("geary", "C")])
@pytest.mark.parametrize("source", ["csr", "gpu_csr", "csc", pytest.param("gpu_csc", marks=pytest.mark.two_gpus)])
@pytest.mark.parametrize("n_perms", [None, 1])
def test_autocorr_wide_sparse(mode, stat, source, n_perms, monkeypatch):
    # A sparse matrix can have dense, nearly constant columns. Within each
    # connected component gene 1 differs only in its least significant bits.
    n, n_genes = 256, 1025
    rng = np.random.default_rng(52)
    x = rng.normal(size=(n, n_genes)) * (rng.random((n, n_genes)) < 0.04)
    x[:, 0] = 2**50 + rng.integers(-4, 5, n)
    x[: n // 2, 1] = x[: n // 2, 0]
    x[n // 2 :, 1] = 0
    cells = np.arange(n)
    neighbor = (cells + 1) % (n // 2) + cells // (n // 2) * (n // 2)
    w = sparse.csr_matrix((rng.uniform(0.1, 2, n), (cells, neighbor)), shape=(n, n))
    cols = np.arange(n_genes)
    values = sparse.csr_matrix(x)
    devices = [0]
    if source.endswith("csc"):
        values = values.tocsc()
        cols = cols[1::3][::-1]
    if source == "gpu_csr":
        values = sparse_gpu.csr_matrix(values)
    elif source == "gpu_csc":
        with cp.cuda.Device(1):
            values = sparse_gpu.csc_matrix(values)
        devices = [0, 1]
    adata = AnnData(values)
    adata.obsp["spatial_connectivities"] = w
    genes = adata.var_names[cols]

    def fail_conversion(*args, **kwargs):
        pytest.fail("CSR expression was converted to CSC")

    monkeypatch.setattr(sparse.csr_matrix, "tocsc", fail_conversion)
    monkeypatch.setattr(sparse_gpu.csr_matrix, "tocsc", fail_conversion)
    df = spatial_autocorr(
        adata, mode=mode, genes=genes, n_perms=n_perms, seed=3, transformation=False, multi_gpu=devices, copy=True
    )
    x[:, 0] -= x[0, 0]
    expected = _reference(x, w, mode)
    np.testing.assert_allclose(df.loc[genes, stat], expected[cols], atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(df.loc[adata.var_names[1], stat], expected[1], atol=0, rtol=1e-10)


@pytest.mark.parametrize(("mode", "stat"), [("moran", "I"), ("geary", "C")])
def test_autocorr_analytic_variance(mode, stat):
    """Analytic variance follows Cliff & Ord 1981 for each statistic (esda Moran/Geary)."""
    adata = read_h5ad(Path(__file__).parent / Path("_data/dummy.h5ad"))
    w = sparse.csr_matrix(adata.obsp["spatial_connectivities"], dtype=np.float64)
    n, s0 = w.shape[0], w.sum()
    s1 = (w + w.T).multiply(w + w.T).sum() / 2
    deg = np.asarray(w.sum(0)).ravel() + np.asarray(w.sum(1)).ravel()
    s2 = deg @ deg
    if mode == "moran":
        var = (n * n * s1 - n * s2 + 3 * s0**2) / ((n * n - 1) * s0**2)
        var -= 1 / (n - 1) ** 2
    else:
        var = ((2 * s1 + s2) * (n - 1) - 4 * s0**2) / (2 * (n + 1) * s0**2)
    df = spatial_autocorr(adata, mode=mode, transformation=False, copy=True, corr_method=None)
    np.testing.assert_allclose(df["var_norm"], var, rtol=1e-10)
    expected = -1 / (n - 1) if mode == "moran" else 1.0
    z = (df[stat] - expected) / np.sqrt(var)
    np.testing.assert_allclose(df["pval_norm"], stats.norm.sf(np.abs(z)), rtol=1e-6)


@pytest.mark.parametrize("source", ["cupy", "csr"])
def test_autocorr_selected_genes(source):
    rng = np.random.default_rng(41)
    shape = (71, 323)
    x = rng.normal(size=shape) * (rng.random(shape) < 0.4)
    if source == "cupy":
        values = cp.asarray(x)
    else:
        csr = sparse.csr_matrix(x)
        fraction = rng.uniform(size=csr.nnz)
        entries = np.column_stack((fraction * csr.data, (1 - fraction) * csr.data))
        values = sparse.csr_matrix((entries.ravel(), csr.indices.repeat(2), csr.indptr * 2), shape=x.shape)
    adata = AnnData(values)
    w = sparse.diags(np.ones(x.shape[0] - 1), offsets=1, format="csr")
    adata.obsp["spatial_connectivities"] = w
    cols = [*range(99, 65, -1), 2, 87]
    genes = adata.var_names[cols]
    result = spatial_autocorr(adata, genes=genes, copy=True, transformation=False, multi_gpu=False)
    expected = pd.Series(_reference(x[:, cols], w, "moran"), index=genes, name="I")
    pd.testing.assert_series_equal(result["I"].sort_index(), expected.sort_index(), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_autocorr_backed_sparse(fmt, tmp_path):
    x = sparse.random(51, 65, density=0.15, format=fmt, dtype=np.float64, random_state=17)
    adata = AnnData(x)
    adata.obsp["spatial_connectivities"] = sparse.random(51, 51, density=0.25, format="csr", random_state=31)
    kwargs = {"genes": adata.var_names[3:62], "n_perms": 7, "seed": 13, "multi_gpu": False, "copy": True}
    expected = spatial_autocorr(adata, **kwargs)
    path = tmp_path / "backed.h5ad"
    adata.write_h5ad(path)
    backed = read_h5ad(path, backed="r")
    try:
        actual = spatial_autocorr(backed, **kwargs)
    finally:
        backed.file.close()
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.skipif(not MULTI_GPU_AVAILABLE, reason="Requires >= 2 GPUs")
@pytest.mark.parametrize("gpu_csr", [False, True])
@pytest.mark.parametrize("all_genes", [False, True])
def test_autocorr_independent_gene_shards(gpu_csr, all_genes, monkeypatch):
    from rapids_singlecell.squidpy_gpu import _autocorr

    rng = np.random.default_rng(41)
    x = sparse.random(128, 161, density=0.25, format="csr", dtype=np.float64, random_state=rng)
    adata = AnnData(x.toarray())
    adata.obsp["spatial_connectivities"] = sparse.eye(x.shape[0], k=1, format="csr")
    cols = np.arange(x.shape[1]) if all_genes else np.arange(2, 161, 2)
    kwargs = {"genes": adata.var_names[cols], "n_perms": 13, "seed": 17, "copy": True}
    expected = spatial_autocorr(adata, multi_gpu=False, **kwargs)

    # Each stored pair represents one expression value.
    data = np.repeat(x.data / 2, 2)
    csr = sparse.csr_matrix((data, x.indices.repeat(2), x.indptr * 2), shape=x.shape)
    if gpu_csr:
        with cp.cuda.Device(1):
            adata.X = sparse_gpu.csr_matrix(csr)
    else:
        adata.X = csr
    original_nnz = adata.X.nnz
    scored_genes = {}
    remote_widths = []
    score = _autocorr._block_scores
    to_gpu = _autocorr.X_to_GPU

    def record(expression, *args, **kwargs):
        device = expression.device.id
        scored_genes[device] = scored_genes.get(device, 0) + expression.shape[1]
        return score(expression, *args, **kwargs)

    def record_transfer(matrix, *, device, dtype=None):
        if sparse_gpu.isspmatrix_csr(matrix) and matrix.data.device.id != device:
            remote_widths.append(matrix.shape[1])
        return to_gpu(matrix, device=device, dtype=dtype)

    monkeypatch.setattr(_autocorr, "_block_scores", record)
    monkeypatch.setattr(_autocorr, "X_to_GPU", record_transfer)
    with cp.cuda.Device(0), cp.cuda.Stream(non_blocking=True):
        result = spatial_autocorr(adata, multi_gpu=[1, 0], **kwargs)
    assert set(scored_genes) == {0, 1}
    assert sum(scored_genes.values()) == len(cols)
    if gpu_csr:
        assert remote_widths == [scored_genes[0] if all_genes else x.shape[1]]
    assert adata.X.nnz == original_nnz
    pd.testing.assert_frame_equal(result, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(result["pval_sim"], expected["pval_sim"])

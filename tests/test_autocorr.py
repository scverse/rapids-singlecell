from __future__ import annotations

from pathlib import Path

import cupy as cp
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData, read_h5ad
from cupyx.scipy import sparse as sparse_gpu
from scipy import sparse, stats

from rapids_singlecell.get import X_to_GPU
from rapids_singlecell.gr import spatial_autocorr

MULTI_GPU_AVAILABLE = cp.cuda.runtime.getDeviceCount() >= 2

MORAN_I = "moranI"
GEARY_C = "gearyC"


@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_autocorr_consistency(mode):
    file = Path(__file__).parent / Path("_data/dummy.h5ad")
    dummy_adata = read_h5ad(file)

    spatial_autocorr(dummy_adata, mode=mode)
    df1 = spatial_autocorr(dummy_adata, mode=mode, copy=True, n_perms=50, seed=0)
    df2 = spatial_autocorr(dummy_adata, mode=mode, copy=True, n_perms=50, seed=0)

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
    pd.testing.assert_frame_equal(df1, df2, atol=1e-5, rtol=1e-5)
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

    df_f32 = spatial_autocorr(adata, mode="moran", copy=True, n_perms=3, seed=0, dtype=np.float32)
    df_f64 = spatial_autocorr(adata, mode="moran", copy=True, n_perms=3, seed=0)

    pvalues = df_f32.columns.str.startswith("pval")
    assert (df_f32.dtypes[~pvalues] == np.float32).all()
    assert (df_f32.dtypes[pvalues] == np.float64).all()
    assert (df_f64.dtypes == np.float64).all()

    # Results should be close but not identical due to precision differences
    np.testing.assert_allclose(
        df_f32["I"].values,
        df_f64["I"].values,
        rtol=1e-4,
        atol=1e-4,
    )


def test_autocorr_float32_nan_raises_error():
    """Test that float32 nan/inf raises an error with helpful message."""
    from unittest.mock import patch

    from rapids_singlecell._cuda import _autocorr_cuda as _ac

    # Create data with a constant gene (zero variance) that causes nan in float32
    np.random.seed(42)
    n_cells = 100
    n_genes = 65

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
    with patch.object(_ac, "sums", wraps=_ac.sums) as sums, pytest.raises(ValueError, match="float64"):
        spatial_autocorr(adata, mode="moran", n_perms=10, multi_gpu=False)
    sums.assert_called_once()

    # With float64, should also raise error (for constant genes) but with bug report message
    with pytest.raises(ValueError, match="bug report"):
        spatial_autocorr(adata, mode="moran", copy=True, n_perms=None, dtype=np.float64)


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
    centered = x - x.mean(axis=0)
    denominator = w.sum() * (centered**2).sum(axis=0)
    if mode == "moran":
        return n * (centered * (w @ centered)).sum(axis=0) / denominator
    rows, cols = w.nonzero()
    differences = x[rows] - x[cols]
    numerator = (np.asarray(w[rows, cols]).ravel()[:, None] * differences**2).sum(axis=0)
    return (n - 1) * numerator / (2 * denominator)


@pytest.mark.parametrize("mode", ["moran", "geary"])
@pytest.mark.parametrize("n_perms", [1, 17])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("uniform", [False, True])
def test_block_scores_match_reference(mode, n_perms, dtype, uniform):
    """Observed and permuted scores match NumPy with the kernel's permutations."""
    from rapids_singlecell._cuda import _autocorr_cuda as _ac
    from rapids_singlecell.squidpy_gpu._autocorr import _block_scores

    rng = np.random.default_rng(0)
    n = 97
    x = rng.random((n, 69), dtype=dtype)
    x[::3, ::2] = 0
    x[:32, :32] = 0
    if uniform:
        w = sparse.eye(n, format="csr", dtype=dtype)[rng.integers(n, size=n)]
    else:
        w = sparse.random(n, n, density=0.1, format="csr", dtype=dtype, random_state=1)
    keys = cp.asarray(rng.integers(0, 2**32, (n_perms, _ac.ROUNDS), dtype=np.uint32))
    shuffles = cp.empty((n_perms, n), dtype=cp.int32)
    if n_perms == 1:
        # Shuffling only these rows must leave the first 32 genes unchanged.
        shuffles[0] = cp.arange(n)
        shuffles[0, :32] = cp.asarray(rng.permutation(32))
    else:
        for key, shuffle in zip(keys, shuffles, strict=True):
            _ac.permutation(key, out=shuffle)
    adj = X_to_GPU(w)
    w = w.astype(np.float64)
    observed, changes = _block_scores(
        X_to_GPU(x),
        (adj.indptr, adj.indices, adj.data),
        X_to_GPU(w.sum(axis=1).A1),
        X_to_GPU(w.sum(axis=0).A1),
        keys,
        total=w.sum(),
        uniform=uniform,
        geary=mode == "geary",
        permutation=shuffles[0] if n_perms == 1 else None,
    )
    x = x.astype(np.float64)
    np.testing.assert_allclose(observed.get(), _reference(x, w, mode), rtol=1e-10, atol=1e-12)
    if n_perms == 1:
        np.testing.assert_array_equal(changes[0, :32].get(), 0)
    for score, shuffle in zip((observed + changes).get(), shuffles.get(), strict=True):
        np.testing.assert_array_equal(np.sort(shuffle), np.arange(n))
        np.testing.assert_allclose(score, _reference(x, w[shuffle], mode), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(("key_dtype", "out_dtype"), [(cp.int64, cp.int32), (cp.uint32, cp.int64)])
def test_permutation_rejects_dtype_conversion(key_dtype, out_dtype):
    from rapids_singlecell._cuda import _autocorr_cuda as _ac

    keys = cp.arange(_ac.ROUNDS, dtype=key_dtype)
    with pytest.raises(TypeError):
        _ac.permutation(keys, out=cp.empty(8, dtype=out_dtype))


@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_uniform_permutation_statistics(mode):
    from rapids_singlecell._cuda import _autocorr_cuda as _ac

    x = np.random.default_rng(42).random((64, 37), dtype=np.float32)
    graph = sparse.eye(64, format="csr")[np.roll(np.arange(64), 1)]
    adata = AnnData(x)
    adata.obsp["spatial_connectivities"] = graph
    draws = 17
    result = spatial_autocorr(adata, mode=mode, seed=3, n_perms=draws, multi_gpu=False, copy=True).loc[adata.var_names]
    x = x.astype(np.float64)
    reference = _reference(x, graph, mode)
    simulated = []
    shuffle = cp.empty(len(x), dtype=cp.int32)
    for key in np.random.default_rng(3).integers(0, 2**32, (draws, _ac.ROUNDS), dtype=np.uint32):
        _ac.permutation(cp.asarray(key), out=shuffle)
        simulated.append(_reference(x, graph[shuffle.get()], mode))
    exceed = (simulated >= reference).sum(axis=0)
    variance = np.var(simulated, axis=0)
    np.testing.assert_array_equal(result["pval_sim"], (np.minimum(exceed, draws - exceed) + 1) / (draws + 1))
    np.testing.assert_allclose(result["var_sim"], variance, rtol=1e-5)
    z = (reference - np.mean(simulated, axis=0)) / np.sqrt(variance)
    np.testing.assert_allclose(result["pval_z_sim"], stats.norm.sf(np.abs(z)), rtol=1e-5)


@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_autocorr_permutation_ties(mode):
    # Every row of W is the same. Permuting rows leaves every score unchanged.
    rng = np.random.default_rng(41)
    x = rng.normal(size=(25, 9)).astype(np.float32)
    w = np.tile(rng.random(len(x)).astype(np.float32), (len(x), 1))
    adata = AnnData(x)
    adata.obsp["spatial_connectivities"] = w
    df = spatial_autocorr(adata, mode=mode, n_perms=63, seed=17, copy=True)
    np.testing.assert_array_equal(df["pval_sim"], 1 / 64)
    np.testing.assert_allclose(df["var_sim"], 0, atol=1e-29)


@pytest.mark.parametrize("as_sparse", [False, True])
@pytest.mark.parametrize(
    ("dtype", "n", "imbalance"), [(np.float32, 32, 2**-16), (np.float64, 8192, 2**-39), (np.float64, 1030, 2**-39)]
)
def test_moran_weighted_ties(dtype, n, imbalance, as_sparse):
    # Each row has two equally weighted neighbors on opposite sides of the mean.
    # All centered spatial lags are zero, even though row sums differ.
    x = np.tile([0, 1.1], n // 2).astype(dtype)[:, None]
    rows = np.arange(n).repeat(2)
    cols = (rows + np.tile([1, 2], n)) % n
    weights = np.arange(1, n + 1, dtype=dtype) / 100
    graph = sparse.csr_matrix((weights.repeat(2), (rows, cols)), shape=(n, n))
    adata = AnnData(sparse.csr_matrix(x) if as_sparse else x, obsp={"spatial_connectivities": graph})
    df = spatial_autocorr(adata, mode="moran", transformation=False, n_perms=127, seed=5, copy=True)
    np.testing.assert_allclose(df["I"], 0, atol=1e-12)
    np.testing.assert_array_equal(df["pval_sim"], 1 / 128)
    np.testing.assert_array_equal(df["var_sim"], 0)

    # A small real imbalance must still change the statistic under permutation.
    graph.data[0] *= 1 + imbalance
    df = spatial_autocorr(adata, mode="moran", transformation=False, n_perms=127, seed=5, copy=True)
    assert df["var_sim"].iloc[0] > 0


def test_moran_equal_nonzero_lags():
    # For [0, 1, 1], W @ x = [2, 4, 4] and row sums are [2, 5, 5].
    # All centered lags equal 2/3 and must stay tied after rescaling.
    x = np.array([[0.0], [1.0], [1.0]]) * np.array([1.0, 0.1, 0.3])
    graph = sparse.csr_matrix([[0.0, 1, 1], [1, 0, 4], [1, 4, 0]])
    adata = AnnData(x, obsp={"spatial_connectivities": graph})
    df = spatial_autocorr(adata, mode="moran", transformation=False, n_perms=127, seed=5, copy=True)
    np.testing.assert_array_equal(df["pval_sim"], 1 / 128)
    np.testing.assert_array_equal(df["var_sim"], 0)
    assert df["pval_z_sim"].isna().all()


@pytest.mark.parametrize("imbalance", [2**-41, 2**-45])
def test_moran_small_weight_imbalance(imbalance):
    from rapids_singlecell._cuda import _autocorr_cuda as _ac

    n = 8192
    x = (np.arange(n) % 2).astype(np.float64)[:, None]
    rows = np.arange(n).repeat(2)
    cols = (rows + np.tile([1, 2], n)) % n
    graph = sparse.csr_matrix((np.ones(2 * n), (rows, cols)), shape=(n, n))
    graph[1, 3] += imbalance
    adata = AnnData(x, obsp={"spatial_connectivities": graph})
    draws = 127
    df = spatial_autocorr(adata, mode="moran", transformation=False, n_perms=draws, seed=5, copy=True)

    # The mean is exactly 1/2. Only row 1 has a nonzero centered lag (imbalance / 2).
    # Score the shuffled graphs directly so the reference never subtracts two near-equal scores.
    observed = _reference(x, graph, "moran")
    simulated = []
    shuffle = cp.empty(n, dtype=cp.int32)
    for key in np.random.default_rng(5).integers(0, 2**32, (draws, _ac.ROUNDS), dtype=np.uint32):
        _ac.permutation(cp.asarray(key), out=shuffle)
        simulated.append(_reference(x, graph[shuffle.get()], "moran"))
    exceed = np.count_nonzero(simulated >= observed)
    variance = np.var(simulated)
    assert variance > 0
    np.testing.assert_array_equal(df["pval_sim"], (min(exceed, draws - exceed) + 1) / (draws + 1))
    np.testing.assert_allclose(df["var_sim"], variance, rtol=1e-12, atol=0)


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


def _duplicate_entries(csr):
    data = np.repeat(csr.data / 2, 2)
    return sparse.csr_matrix((data, csr.indices.repeat(2), csr.indptr * 2), shape=csr.shape)


@pytest.mark.parametrize(("mode", "stat", "on_gpu"), [("moran", "I", False), ("geary", "C", True)])
def test_autocorr_one_permutation_sparse(mode, stat, on_gpu, monkeypatch):
    from rapids_singlecell._cuda import _autocorr_cuda as _ac

    rng = np.random.default_rng(12)
    n, n_genes = 128, 321
    x = rng.integers(1, 12, (n, n_genes)) * (rng.random((n, n_genes)) < 0.12)
    x[:, 0] = 0
    x[-1, 0] = 1  # No edge points to this cell. Gene 0 ties under the shuffle.
    # Store duplicate entries in descending column order.
    csr = sparse.csr_matrix(x[:, ::-1], dtype=np.float64)
    csr.indices = n_genes - 1 - csr.indices
    values = _duplicate_entries(csr)
    adata = AnnData(X_to_GPU(values) if on_gpu else values)
    cells = np.arange(n)
    w = sparse.csr_matrix((np.ones(n), (cells, cells // 2)), shape=(n, n))
    adata.obsp["spatial_connectivities"] = w
    keys = np.random.default_rng(17).integers(0, 2**32, _ac.ROUNDS, dtype=np.uint32)
    pi = cp.empty(n, dtype=cp.int32)
    _ac.permutation(cp.asarray(keys), out=pi)
    observed = _reference(x, w, mode)
    tied = _reference(x, w[pi.get()], mode) == observed
    assert tied[0] and not tied.all()

    matrix_slices = []
    getitem = type(adata.X).__getitem__

    def record_slice(matrix, key):
        if matrix is adata.X and isinstance(key[1], np.ndarray) and key[1].dtype == bool:
            matrix_slices.append(np.count_nonzero(key[1]))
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
        for column in ("pval_z_sim", "pval_z_sim_fdr_bh"):
            np.testing.assert_equal(result[column].to_numpy(), np.where(tied[cols], np.nan, 0.0))
    assert matrix_slices == ([] if on_gpu else [2])


def test_autocorr_full_mask_with_repeated_var_names():
    adata = AnnData(np.arange(24, dtype=np.float64).reshape(8, 3))
    adata.var_names = ["A", "A", "B"]
    adata.obsp["spatial_connectivities"] = sparse.eye(8, format="csr")
    result = spatial_autocorr(adata, copy=True)
    assert result.index.value_counts().to_dict() == {"A": 2, "B": 1}
    with pytest.raises(ValueError, match="duplicate"):
        spatial_autocorr(adata, genes=["A"], connectivity_key="unused")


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
        graph = X_to_GPU(_duplicate_entries(weights))
        adata.obsp["spatial_connectivities"] = graph
        with cp.cuda.Device(0):
            result = spatial_autocorr(adata, multi_gpu=False, copy=True)
        np.testing.assert_array_equal(graph.get().toarray(), weights.toarray())
    np.testing.assert_allclose(result["I"], _reference(expression, normalized, "moran"))
    adata.obsp["spatial_connectivities"] = normalized
    pd.testing.assert_frame_equal(result, spatial_autocorr(adata, copy=True))


@pytest.mark.parametrize(("mode", "stat"), [("moran", "I"), ("geary", "C")])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_autocorr_large_offset(mode, stat, dtype):
    rng = np.random.default_rng(17)
    x = rng.integers(-4, 5, (251, 3)).astype(dtype)
    shifted = x + dtype(2**23 if dtype == np.float32 else 2**50)
    w = sparse.random(len(x), len(x), density=0.04, format="csr", random_state=7).astype(dtype)
    adata = AnnData(X_to_GPU(shifted))
    adata.obsp["spatial_connectivities"] = w
    cols = [2, 0, 2]
    genes = adata.var_names[cols]
    result = spatial_autocorr(adata, genes=genes, mode=mode, copy=True, transformation=False)
    expected = pd.Series(
        _reference(x[:, cols].astype(np.float64), w.astype(np.float64), mode), index=genes, name=stat, dtype=dtype
    )
    pd.testing.assert_series_equal(result[stat].sort_index(), expected.sort_index(), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(adata.X.get(), shifted)


@pytest.mark.parametrize(
    ("mode", "matrix_type", "owner", "n_perms"),
    [
        ("geary", sparse.csr_matrix, None, None),
        ("moran", sparse.csr_matrix, 0, 1),
        ("moran", sparse.csc_matrix, None, None),
        pytest.param("geary", sparse.csc_matrix, 1, 1, marks=pytest.mark.two_gpus),
    ],
)
def test_autocorr_wide_sparse(mode, matrix_type, owner, n_perms, *, monkeypatch, cupy_pool):
    # A sparse matrix can have dense, nearly constant columns. Within each
    # connected component gene 1 differs only in its least significant bits.
    n, n_genes = 256, 1025
    rng = np.random.default_rng(52)
    x = rng.normal(size=(n, n_genes)) * (rng.random((n, n_genes)) < 0.04)
    x[:, 0] = 2**50 + rng.integers(-4, 5, n)
    x[:, 1] = np.where(np.arange(n) < n // 2, x[:, 0], 0)
    cells = np.arange(n)
    neighbor = (cells + 1) % (n // 2) + cells // (n // 2) * (n // 2)
    w = sparse.csr_matrix((rng.uniform(0.1, 2, n), (cells, neighbor)), shape=(n, n))
    values = matrix_type(x)
    cols = np.arange(n_genes) if values.format == "csr" and owner is None else np.arange(1, n_genes, 3)[::-1]
    devices = [0, 1] if owner == 1 else [0]
    adata = AnnData(values if owner is None else X_to_GPU(values, device=owner))
    if owner == 0:
        # Leave less scratch space than the full CSR scoring tile needs, forcing a panel retry.
        cupy_pool.set_limit(size=cupy_pool.used_bytes() + (512 << 10))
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
    stat = "I" if mode == "moran" else "C"
    np.testing.assert_allclose(df.loc[genes, stat], expected[cols], atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(df.loc[adata.var_names[1], stat], expected[1], atol=0, rtol=1e-10)


def test_autocorr_rejects_strided_gpu_csr():
    graph = sparse.eye(4, format="csr")
    values = cp.arange(8, dtype=cp.float32)[::2]
    matrix = sparse_gpu.csr_matrix((values, cp.arange(4, dtype=cp.int32), cp.arange(5, dtype=cp.int32)), shape=(4, 4))
    with pytest.raises(ValueError, match="GPU CSR inputs require contiguous"):
        spatial_autocorr(AnnData(matrix, obsp={"spatial_connectivities": graph}))


def test_autocorr_capped_pool(cupy_pool):
    n = 1024
    adata = AnnData(sparse.random(n, 97, density=0.5, format="csr", random_state=41))
    adata.obsp["spatial_connectivities"] = sparse.eye(n, k=1, format="csr")
    kwargs = {"n_perms": 1, "seed": 17, "multi_gpu": False, "copy": True}
    limit = 384 << 10
    assert adata.X.data.nbytes > limit
    cupy_pool.set_limit(size=limit)
    result = spatial_autocorr(adata, **kwargs)
    cupy_pool.set_limit(size=0)
    used = cupy_pool.used_bytes()
    # Check that the private pool releases its scratch to the caller's allocator.
    with cp.cuda.using_allocator(lambda size: cupy_pool.malloc(size)):
        expected = spatial_autocorr(adata, **kwargs)
    assert cupy_pool.used_bytes() == used
    pd.testing.assert_frame_equal(result, expected, rtol=1e-10, atol=1e-12)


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


def test_autocorr_rejects_backed_input():
    backed = read_h5ad(Path(__file__).parent / "_data/dummy.h5ad", backed="r")
    try:
        with pytest.raises(TypeError, match="in-memory"):
            spatial_autocorr(backed[:2])
    finally:
        backed.file.close()


@pytest.mark.skipif(not MULTI_GPU_AVAILABLE, reason="Requires >= 2 GPUs")
@pytest.mark.parametrize(
    ("host_type", "all_genes"), [(sparse.csr_matrix, True), (sparse.csc_matrix, True), (None, True), (None, False)]
)
def test_autocorr_independent_gene_shards(host_type, all_genes, monkeypatch):
    from unittest.mock import Mock

    from rapids_singlecell.squidpy_gpu import _autocorr
    from rapids_singlecell.tools._rank_genes_groups import _wilcoxon_host

    rng = np.random.default_rng(41)
    x = sparse.random(128, 161, density=0.25, format="csr", dtype=np.float64, random_state=rng)
    adata = AnnData(x.toarray())
    adata.obsp["spatial_connectivities"] = X_to_GPU(sparse.eye(x.shape[0], k=1, format="csr"))
    cols = np.arange(x.shape[1]) if all_genes else np.arange(2, 161, 2)
    kwargs = {"genes": adata.var_names[cols], "n_perms": 13, "seed": 17, "copy": True}
    expected = spatial_autocorr(adata, multi_gpu=False, **kwargs)

    csr = _duplicate_entries(x)
    adata.X = X_to_GPU(csr, device=1) if host_type is None else host_type(csr)
    score = Mock(wraps=_autocorr._block_scores)
    transfer = Mock(wraps=X_to_GPU)
    device_shard = Mock(wraps=_wilcoxon_host._device_column_shard)
    monkeypatch.setattr(_autocorr, "_block_scores", score)
    monkeypatch.setattr(_wilcoxon_host if host_type is None else _autocorr, "X_to_GPU", transfer)
    monkeypatch.setattr(_wilcoxon_host, "_device_column_shard", device_shard)
    with cp.cuda.Device(0), cp.cuda.Stream(non_blocking=True):
        result = spatial_autocorr(adata, multi_gpu=[1, 0], **kwargs)
    blocks = [call.args[0] for call in score.call_args_list]
    widths = [sum(block.shape[1] for block in blocks if block.device.id == i) for i in (0, 1)]
    assert all(widths) and sum(widths) == len(cols)
    if host_type is not None:
        device_shard.assert_not_called()
        transferred = [0, 0]
        for call in transfer.call_args_list:
            if sparse.issparse(matrix := call.args[0]):
                transferred[call.kwargs["device"]] += matrix.shape[1]
        assert transferred == widths
    elif all_genes:
        remote_widths = [call.args[0].shape[1] for call in transfer.call_args_list if call.kwargs["device"] == 0]
        assert remote_widths == [widths[0]]
    assert adata.X.nnz == 2 * x.nnz
    pd.testing.assert_frame_equal(result, expected, rtol=1e-10, atol=1e-12)

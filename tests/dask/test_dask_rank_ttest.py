from __future__ import annotations

import cupy as cp
import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from distributed import futures_of, wait
from scanpy.datasets import pbmc3k_processed, pbmc68k_reduced
from scipy import sparse

import rapids_singlecell as rsc
from testing.rapids_singlecell._helper import (
    as_dense_cupy_dask_array,
    as_dense_dask_array,
    as_sparse_cupy_dask_array,
    as_sparse_dask_matrix,
)

A = pytest.importorskip("anndata.acc").A

pytestmark = pytest.mark.filterwarnings("ignore:invalid value encountered in log2:RuntimeWarning")


@pytest.mark.parametrize("method", ["t-test", "t-test_overestim_var", "wilcoxon_binned", "wilcoxon"])
@pytest.mark.parametrize("reference", ["rest", "b"])
@pytest.mark.parametrize("lazy", [False, True])
def test_rank_empty_mask(client, method, reference, lazy):
    values = cp.ones((80, 5), dtype=np.float32)
    x = da.from_array(values, chunks=(40, -1)) if lazy else values
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 40)})
    result = rsc.tl.rank_genes_groups(
        adata,
        "group",
        method=method,
        reference=reference,
        mask=np.zeros(5, bool),
        return_u_values=method == "wilcoxon",
        pts=True,
        out=True,
    )
    assert result["scores"]["a"].dtype == (np.float64 if method == "wilcoxon" else np.float32)
    for field in ("scores", "names", "pvals", "pvals_adj", "logfoldchanges"):
        assert result[field].shape == (0,)
        assert result[field].dtype.names == (("a", "b") if reference == "rest" else ("a",))
    assert result["pts"].shape == (0, 2)
    assert ("pts_rest" in result) == (reference == "rest")


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_wilcoxon_empty_selection_vs_rest(client, lazy, masked):
    values = np.ones((80, 5), dtype=np.float32)
    x = da.from_array(cp.asarray(values), chunks=(40, -1)) if lazy else values
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 40)})
    mask = np.zeros(5, bool) if masked else None
    result = rsc.tl.rank_genes_groups(adata, "group", method="wilcoxon", groups=[], mask=mask, pts=True, out=True)
    assert set(result) == {"params", "pts", "pts_rest"}
    for field in ("pts", "pts_rest"):
        assert result[field].shape == (0 if masked else 5, 0)
        pd.testing.assert_index_equal(result[field].index, adata.var_names[mask] if masked else adata.var_names)


@pytest.mark.parametrize("method", ["t-test", "t-test_overestim_var", "wilcoxon_binned"])
@pytest.mark.parametrize("lazy", [False, True])
def test_rank_empty_mask_reference_only(client, method, lazy):
    values = np.ones((80, 5), np.float32)
    x = da.from_array(values, chunks=(40, -1)) if lazy else values
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 40)})
    kw = {"method": method, "groups": ["b"], "reference": "b", "pts": True, "out": True}
    full = rsc.tl.rank_genes_groups(adata, "group", **kw)
    empty = rsc.tl.rank_genes_groups(adata, "group", mask=np.zeros(5, bool), **kw)
    assert full.keys() == empty.keys()
    pd.testing.assert_frame_equal(empty["pts"], full["pts"].iloc[:0])


@pytest.mark.parametrize(
    ("method", "lazy"),
    [("t-test", False), ("wilcoxon_binned", False), ("wilcoxon", False), ("wilcoxon", True)],
)
def test_rank_empty_validates_devices(client, method, lazy):
    values = np.ones((80, 5), np.float32)
    x = da.from_array(cp.asarray(values), chunks=(40, -1)) if lazy else values
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 40)})
    with pytest.raises(ValueError, match="Invalid GPU device"):
        rsc.tl.rank_genes_groups(adata, "group", method=method, mask=np.zeros(5, bool), multi_gpu=[-1])


def test_wilcoxon_empty_validates_sparse_dtype(client):
    x = sparse.csr_matrix((80, 5), dtype=np.complex64)
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 40)})
    with pytest.raises(TypeError, match="complex sparse"):
        rsc.tl.rank_genes_groups(adata, "group", method="wilcoxon", mask=np.zeros(5, bool))


@pytest.mark.parametrize("method", ["t-test", "t-test_overestim_var", "wilcoxon_binned"])
@pytest.mark.parametrize("mask", [None, np.zeros(6, bool)])
def test_rank_genes_rejects_tiled_csc(client, method, mask):
    adata = AnnData(da.from_array(sparse.eye(6, format="csc"), chunks=(3, 2)))
    adata.obs["group"] = ["a", "b"] * 3
    with pytest.raises(ValueError, match="chunked only along variables"):
        rsc.tl.rank_genes_groups(adata, "group", method=method, mask=mask)


@pytest.mark.parametrize(("method", "cap"), [("t-test", 256 << 10), ("wilcoxon_binned", 4 << 20)])
def test_rank_csc_chunk_memory(client, cupy_pool, method, cap):
    # Sixteen gene chunks fit individually, while collecting all grouped
    # summaries or histograms on the GPU would exceed the cap.
    x = sparse.random(256, 1024, density=0.1, format="csc", dtype=np.float32, random_state=42)
    adata = AnnData(da.from_array(x, chunks=(-1, 64)))
    adata.obs["group"] = pd.Categorical(np.arange(adata.n_obs) % 8).rename_categories(str)
    adata.uns["log1p"] = {"base": None}
    cupy_pool.set_limit(size=cupy_pool.used_bytes() + cap)
    result = rsc.tl.rank_genes_groups(adata, "group", method=method, n_genes=10, out=True)
    assert result["names"].shape == (10,)


@pytest.mark.parametrize("method", ["t-test", "t-test_overestim_var"])
@pytest.mark.parametrize("mean_in_log_space", [True, False])
def test_ttest_csc(client, method, mean_in_log_space):
    rng = np.random.default_rng(23)
    values = np.log1p(rng.random((34, 17)) * (rng.random((34, 17)) > 0.6))
    adata = AnnData(sparse.csc_matrix(values))
    adata.obs["group"] = pd.Categorical(np.arange(adata.n_obs) % 3).rename_categories(["a", "b", "c"])
    lazy = AnnData(da.from_array(adata.X, chunks=(-1, 4)), obs=adata.obs.copy())
    adata.X = cp.asarray(values)
    kwargs = {
        "groupby": "group",
        "mask": np.arange(adata.n_vars) % 3 != 0,
        "groups": ["a", "b"],
        "method": method,
        "mean_in_log_space": mean_in_log_space,
        "pts": True,
        "out": True,
    }
    expected = rsc.tl.rank_genes_groups(adata, **kwargs)
    actual = rsc.tl.rank_genes_groups(lazy, **kwargs)
    for group in expected["names"].dtype.names:
        np.testing.assert_array_equal(actual["names"][group], expected["names"][group])
        for key in ("scores", "pvals", "pvals_adj", "logfoldchanges"):
            np.testing.assert_allclose(actual[key][group], expected[key][group], atol=1e-7)
    for key in ("pts", "pts_rest"):
        pd.testing.assert_frame_equal(actual[key], expected[key])


def _compare_top_genes(result1, result2, top_n=10, min_overlap=9):
    """
    Compare top N genes between two rank_genes_groups results.

    Parameters
    ----------
    result1, result2 : dict
        Results from rank_genes_groups with 'names' key
    top_n : int
        Number of top genes to compare
    min_overlap : int
        Minimum number of overlapping genes required

    Returns
    -------
    bool
        True if overlap meets minimum threshold for all groups
    """
    groups1 = result1["names"].dtype.names
    groups2 = result2["names"].dtype.names

    if set(groups1) != set(groups2):
        return False

    for group in groups1:
        top_genes1 = set(result1["names"][group][:top_n])
        top_genes2 = set(result2["names"][group][:top_n])
        overlap = len(top_genes1.intersection(top_genes2))

        if overlap < min_overlap:
            return False

    return True


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
@pytest.mark.parametrize("dtype", [cp.float32, cp.float64])
@pytest.mark.parametrize("method", ["t-test", "t-test_overestim_var"])
@pytest.mark.parametrize("mean_in_log_space", [True, False])
def test_rank_genes_groups_ttest_dask(client, data_kind, dtype, method, mean_in_log_space):
    """Test t-test methods with dask arrays."""
    if data_kind == "dense":
        adata = pbmc68k_reduced()
        adata.X = adata.X.astype(dtype)
        dask_data = adata.copy()
        dask_data.X = as_dense_cupy_dask_array(dask_data.X).persist()
        rsc.get.anndata_to_GPU(adata)
        groupby = "bulk_labels"
    elif data_kind == "sparse":
        adata = pbmc3k_processed()
        org_var_names = adata.var_names
        adata = adata.raw.to_adata()
        adata = adata[:, org_var_names].copy()
        adata.X = adata.X.astype(dtype)
        dask_data = adata.copy()
        dask_data.X = as_sparse_cupy_dask_array(dask_data.X).persist()
        rsc.get.anndata_to_GPU(adata)
        groupby = "louvain"

    rsc.tl.rank_genes_groups(
        adata,
        groupby=groupby,
        method=method,
        use=A.X,
        mean_in_log_space=mean_in_log_space,
    )
    rsc.tl.rank_genes_groups(
        dask_data,
        groupby=groupby,
        method=method,
        use=A.X,
        mean_in_log_space=mean_in_log_space,
    )

    # Compare top genes overlap
    assert _compare_top_genes(adata.uns["rank_genes_groups"], dask_data.uns["rank_genes_groups"])

    # Compare scores by gene name (accounts for tie-breaking differences in sorting)
    # Genes with tied scores may appear in different order, but scores should match
    for group in adata.uns["rank_genes_groups"]["scores"].dtype.names:
        gpu_names = list(adata.uns["rank_genes_groups"]["names"][group])
        gpu_scores = np.asarray(adata.uns["rank_genes_groups"]["scores"][group], dtype=float)
        dask_names = list(dask_data.uns["rank_genes_groups"]["names"][group])
        dask_scores = np.asarray(dask_data.uns["rank_genes_groups"]["scores"][group], dtype=float)

        # Create gene->score mappings
        gpu_score_map = dict(zip(gpu_names, gpu_scores, strict=False))
        dask_score_map = dict(zip(dask_names, dask_scores, strict=False))

        # All genes should have identical scores
        for gene in gpu_score_map:
            np.testing.assert_allclose(
                gpu_score_map[gene],
                dask_score_map[gene],
                rtol=1e-5,
                atol=1e-8,
                err_msg=f"Score mismatch for gene {gene} in group {group}",
            )


@pytest.mark.parametrize("data_kind", ["sparse", "dense", "sparse_float64"])
def test_rank_genes_groups_wilcoxon_persisted_dask(dist_client, data_kind):
    config = {}
    if data_kind == "dense":
        adata = pbmc68k_reduced()
        x = as_dense_cupy_dask_array(adata.X)
        groupby = "bulk_labels"
    elif data_kind == "sparse":
        adata = pbmc3k_processed()
        adata = adata.raw.to_adata()[:, adata.var_names].copy()
        x = as_sparse_cupy_dask_array(adata.X)
        groupby = "louvain"
    else:
        # Force more than eight windows so Wilcoxon probes nnz on persisted blocks.
        config["array.chunk-size"] = "4 KiB"
        values = np.random.default_rng(42).integers(0, 5, (120, 65)).astype(np.float64)
        groupby = "group"
        adata = AnnData(sparse.csr_matrix(values), obs={groupby: pd.Categorical(["a", "b", "c"] * 40)})
        x = as_sparse_cupy_dask_array(adata.X)

    dask_data = adata.copy()
    dask_data.X = dist_client.persist(x)
    assert futures_of(dask_data.X)
    wait(dask_data.X)
    rsc.get.anndata_to_GPU(adata)
    expected = rsc.tl.rank_genes_groups(adata, groupby=groupby, method="wilcoxon", use=A.X, out=True)
    with dask.config.set(config):
        result = rsc.tl.rank_genes_groups(dask_data, groupby=groupby, method="wilcoxon", use=A.X, out=True)
    assert len(result["scores"]) == adata.n_vars
    for group in expected["scores"].dtype.names:
        exp_map = dict(zip(expected["names"][group], np.asarray(expected["scores"][group], dtype=float), strict=True))
        act_map = dict(zip(result["names"][group], np.asarray(result["scores"][group], dtype=float), strict=True))
        for gene, score in exp_map.items():
            np.testing.assert_allclose(act_map[gene], score, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
@pytest.mark.parametrize("method", ["t-test", "t-test_overestim_var"])
@pytest.mark.parametrize("mean_in_log_space", [True, False])
def test_rank_genes_groups_ttest_cpu_dask(client, data_kind, method, mean_in_log_space):
    """Test t-test methods with CPU dask arrays (auto-converted to GPU).

    Compares CPU dask arrays against GPU cupy arrays to ensure conversion works.
    """
    if data_kind == "dense":
        adata = pbmc68k_reduced()
        cpu_dask = adata.copy()
        X = as_dense_dask_array(cpu_dask.X)
        # Rechunk to only have row-wise chunks (matching GPU dask array convention)
        X = X.rechunk((X.shape[0] // 2, X.shape[1]))
        cpu_dask.X = X.persist()
        # Convert original to GPU for reference comparison
        rsc.get.anndata_to_GPU(adata)
        groupby = "bulk_labels"
    elif data_kind == "sparse":
        adata = pbmc3k_processed()
        org_var_names = adata.var_names
        adata = adata.raw.to_adata()
        adata = adata[:, org_var_names].copy()
        cpu_dask = adata.copy()
        X = as_sparse_dask_matrix(cpu_dask.X)
        # Rechunk to only have row-wise chunks (matching GPU dask array convention)
        X = X.rechunk((X.shape[0] // 2, X.shape[1]))
        cpu_dask.X = X.persist()
        # Convert original to GPU for reference comparison
        rsc.get.anndata_to_GPU(adata)
        groupby = "louvain"

    # Run rsc on GPU cupy array for reference
    rsc.tl.rank_genes_groups(
        adata,
        groupby=groupby,
        method=method,
        use=A.X,
        mean_in_log_space=mean_in_log_space,
    )

    # Run rsc on CPU dask array (gets converted to GPU internally)
    rsc.tl.rank_genes_groups(
        cpu_dask,
        groupby=groupby,
        method=method,
        use=A.X,
        mean_in_log_space=mean_in_log_space,
    )

    # Compare top genes overlap
    assert _compare_top_genes(adata.uns["rank_genes_groups"], cpu_dask.uns["rank_genes_groups"])

    # Compare scores by gene name
    for group in adata.uns["rank_genes_groups"]["scores"].dtype.names:
        gpu_names = list(adata.uns["rank_genes_groups"]["names"][group])
        gpu_scores = np.asarray(adata.uns["rank_genes_groups"]["scores"][group], dtype=float)
        dask_names = list(cpu_dask.uns["rank_genes_groups"]["names"][group])
        dask_scores = np.asarray(cpu_dask.uns["rank_genes_groups"]["scores"][group], dtype=float)

        # Create gene->score mappings
        gpu_score_map = dict(zip(gpu_names, gpu_scores, strict=False))
        dask_score_map = dict(zip(dask_names, dask_scores, strict=False))

        # All genes should have matching scores
        for gene in gpu_score_map:
            np.testing.assert_allclose(
                gpu_score_map[gene],
                dask_score_map[gene],
                rtol=1e-5,
                atol=1e-8,
                err_msg=f"Score mismatch for gene {gene} in group {group}",
            )

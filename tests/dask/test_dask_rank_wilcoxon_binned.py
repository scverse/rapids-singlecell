from __future__ import annotations

import cupy as cp
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from cupyx.scipy.sparse import csc_matrix, csr_matrix
from scanpy.datasets import pbmc3k_processed, pbmc68k_reduced

import rapids_singlecell as rsc
from rapids_singlecell.tools._rank_genes_groups import _wilcoxon_binned
from testing.rapids_singlecell._helper import (
    as_csc_cupy_dask_array,
    as_dense_cupy_dask_array,
    as_sparse_cupy_dask_array,
    count_block_reads,
)

A = pytest.importorskip("anndata.acc").A

pytestmark = [
    pytest.mark.filterwarnings("ignore:wilcoxon_binned expects log-normalized data:UserWarning"),
    pytest.mark.filterwarnings("ignore:Group .* has size .*normal approximation:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:invalid value encountered in log2:RuntimeWarning"),
]


def _setup_data(data_kind):
    """Create GPU in-memory and Dask versions of a dataset."""
    if data_kind == "dense":
        adata = pbmc68k_reduced()
        dask_data = adata.copy()
        dask_data.X = as_dense_cupy_dask_array(dask_data.X).persist()
        rsc.get.anndata_to_GPU(adata)
        groupby = "bulk_labels"
    elif data_kind == "sparse":
        adata = pbmc3k_processed()
        org_var_names = adata.var_names
        adata = adata.raw.to_adata()
        adata = adata[:, org_var_names].copy()
        dask_data = adata.copy()
        dask_data.X = as_sparse_cupy_dask_array(dask_data.X).persist()
        rsc.get.anndata_to_GPU(adata)
        groupby = "louvain"
    return adata, dask_data, groupby


def _compare_scores(gpu_result, dask_result):
    """Assert that GPU and Dask results have matching scores per gene."""
    assert set(gpu_result["names"].dtype.names) == set(dask_result["names"].dtype.names)

    for group in gpu_result["scores"].dtype.names:
        gpu_names = list(gpu_result["names"][group])
        gpu_scores = np.asarray(gpu_result["scores"][group], dtype=float)
        dask_names = list(dask_result["names"][group])
        dask_scores = np.asarray(dask_result["scores"][group], dtype=float)

        gpu_score_map = dict(zip(gpu_names, gpu_scores, strict=False))
        dask_score_map = dict(zip(dask_names, dask_scores, strict=False))

        for gene in gpu_score_map:
            np.testing.assert_allclose(
                gpu_score_map[gene],
                dask_score_map[gene],
                rtol=1e-7,
                atol=1e-8,
                err_msg=f"Score mismatch for gene {gene} in group {group}",
            )


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
def test_wilcoxon_binned_dask(client, data_kind):
    """Test wilcoxon_binned with dask arrays matches GPU in-memory results."""
    adata, dask_data, groupby = _setup_data(data_kind)

    rsc.tl.rank_genes_groups(
        adata,
        groupby=groupby,
        method="wilcoxon_binned",
        n_bins=1000,
        bin_range="log1p",
        use=A.X,
    )
    rsc.tl.rank_genes_groups(
        dask_data,
        groupby=groupby,
        method="wilcoxon_binned",
        n_bins=1000,
        bin_range="log1p",
        use=A.X,
    )

    _compare_scores(adata.uns["rank_genes_groups"], dask_data.uns["rank_genes_groups"])


@pytest.mark.parametrize("other", [csc_matrix, cp.asarray])
@pytest.mark.parametrize("first_csr", [True, False])
@pytest.mark.parametrize("reference", ["rest", "b"])
def test_wilcoxon_binned_mixed_rows(client, other, first_csr, reference):
    values = cp.asarray(np.random.default_rng(42).poisson(0.7, (96, 7)), dtype=cp.float32)
    labels = {"group": pd.Categorical(["a", "b", "c"] * 32)}
    opts = {
        "method": "wilcoxon_binned",
        "groups": ["a"],
        "reference": reference,
        "tie_correct": True,
        "n_bins": 200,
        "bin_range": "log1p",
        "out": True,
        "use": A.X,
    }
    if reference == "b":
        opts["bin_range"] = "auto"
        values[2::3, 0] = -1  # excluded from the named comparison
    kinds = (csr_matrix, other) if first_csr else (other, csr_matrix)
    rows = [kind(x) for kind, x in zip(kinds, cp.split(values, 2), strict=True)]
    x = da.concatenate([da.from_array(row, chunks=(-1, -1), asarray=False) for row in rows])
    if other is cp.asarray:
        with pytest.raises(ValueError, match="all dense or all sparse"):
            rsc.tl.rank_genes_groups(AnnData(x, obs=labels), "group", **opts)
        return
    expected = rsc.tl.rank_genes_groups(AnnData(csr_matrix(values), obs=labels), "group", **opts)
    actual = rsc.tl.rank_genes_groups(AnnData(x, obs=labels), "group", **opts)
    np.testing.assert_array_equal(actual["names"]["a"], expected["names"]["a"])
    for key in ("scores", "pvals"):
        np.testing.assert_allclose(actual[key]["a"], expected[key]["a"])


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
def test_wilcoxon_binned_dask_group_subset(client, data_kind):
    """Test wilcoxon_binned with group subset matches GPU in-memory."""
    adata, dask_data, groupby = _setup_data(data_kind)

    # Pick a subset of groups from the data
    all_groups = list(adata.obs[groupby].cat.categories)
    groups = all_groups[:3]

    rsc.tl.rank_genes_groups(
        adata,
        groupby=groupby,
        method="wilcoxon_binned",
        groups=groups,
        n_bins=1000,
        bin_range="log1p",
        use=A.X,
    )
    rsc.tl.rank_genes_groups(
        dask_data,
        groupby=groupby,
        method="wilcoxon_binned",
        groups=groups,
        n_bins=1000,
        bin_range="log1p",
        use=A.X,
    )

    _compare_scores(adata.uns["rank_genes_groups"], dask_data.uns["rank_genes_groups"])


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
def test_wilcoxon_binned_dask_reference(client, data_kind):
    """Test wilcoxon_binned with reference group matches GPU in-memory."""
    adata, dask_data, groupby = _setup_data(data_kind)

    reference = str(adata.obs[groupby].cat.categories[0])

    rsc.tl.rank_genes_groups(
        adata,
        groupby=groupby,
        method="wilcoxon_binned",
        reference=reference,
        n_bins=1000,
        bin_range="log1p",
        use=A.X,
    )
    rsc.tl.rank_genes_groups(
        dask_data,
        groupby=groupby,
        method="wilcoxon_binned",
        reference=reference,
        n_bins=1000,
        bin_range="log1p",
        use=A.X,
    )

    _compare_scores(adata.uns["rank_genes_groups"], dask_data.uns["rank_genes_groups"])


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
def test_wilcoxon_binned_dask_auto_range(client, data_kind):
    """bin_range='auto' exercises the Dask _data_range branches (per-block
    min/max via map_blocks), which the bin_range='log1p' tests never reach."""
    adata, dask_data, groupby = _setup_data(data_kind)

    for ad_ in (adata, dask_data):
        rsc.tl.rank_genes_groups(
            ad_,
            groupby=groupby,
            method="wilcoxon_binned",
            n_bins=200,
            bin_range="auto",
            use=A.X,
        )

    _compare_scores(adata.uns["rank_genes_groups"], dask_data.uns["rank_genes_groups"])


@pytest.mark.parametrize("data_kind", ["sparse", "dense"])
def test_wilcoxon_binned_dask_reference_subset(client, data_kind):
    """Dask + reference + groups-subset together (the has_unselected Dask
    branch where unselected cells coexist with a reference group)."""
    adata, dask_data, groupby = _setup_data(data_kind)
    cats = [str(c) for c in adata.obs[groupby].cat.categories]
    groups = cats[1:4]  # subset that excludes the reference -> unselected cells exist
    reference = cats[0]

    for ad_ in (adata, dask_data):
        rsc.tl.rank_genes_groups(
            ad_,
            groupby=groupby,
            method="wilcoxon_binned",
            groups=groups,
            reference=reference,
            n_bins=1000,
            bin_range="log1p",
            use=A.X,
        )

    _compare_scores(adata.uns["rank_genes_groups"], dask_data.uns["rank_genes_groups"])


@pytest.mark.parametrize("reference", ["rest", "b"])
def test_wilcoxon_binned_csc(client, reference, monkeypatch):
    counts = np.random.default_rng(127).poisson(0.7, size=(38, 8))
    counts[:11, :3] = 0
    counts[:, 0] = 0
    counts[-2, 7] = 200  # in the excluded group for the a-vs-b comparison
    x = csc_matrix(cp.asarray(np.log1p(counts), dtype=cp.float32))
    labels = pd.Categorical(np.resize(["c", "a", "b"], counts.shape[0]))
    adata = AnnData(x)
    adata.obs["group"] = labels
    kwargs = {
        "method": "wilcoxon_binned",
        "groups": ["a"],
        "reference": reference,
        "pts": True,
        "tie_correct": True,
        "bin_range": "auto",
        "n_bins": 8,
        "out": True,
        "use": A.X,
        "mean_in_log_space": False,
    }
    expected = rsc.tl.rank_genes_groups(adata, "group", **kwargs)
    # Chunks of width 3 > _auto_chunk_width=2 verify sub-windowing slices a
    # computed gene chunk rather than re-computing it per window.
    adata.X, reads = count_block_reads(as_csc_cupy_dask_array(x, chunks=(-1, 3)))
    monkeypatch.setattr(_wilcoxon_binned, "_auto_chunk_width", lambda *args, **kwargs: 2)
    result = rsc.tl.rank_genes_groups(adata, "group", **kwargs)

    # 3 passes total (range/sign check, _basic_stats, scoring).
    assert len(reads) == 3 * adata.X.npartitions
    order = np.argsort(result["names"]["a"])
    ref_order = np.argsort(expected["names"]["a"])
    np.testing.assert_array_equal(result["names"]["a"][order], expected["names"]["a"][ref_order])
    for key in ("scores", "pvals", "pvals_adj", "logfoldchanges"):
        np.testing.assert_allclose(result[key]["a"][order], expected[key]["a"][ref_order], atol=1e-6)
    pd.testing.assert_frame_equal(result["pts"], expected["pts"])
    if reference == "rest":
        pd.testing.assert_frame_equal(result["pts_rest"], expected["pts_rest"])


@pytest.mark.parametrize("storage", ["csr", "csc", "mixed", "merged"])
@pytest.mark.parametrize("groups", ["all", []], ids=["all", "empty"])
def test_wilcoxon_binned_dask_negative_sparse_raises(client, storage, groups):
    """Dask sparse input with a stored negative is refused."""
    rng = np.random.default_rng(0)
    X = np.abs(rng.standard_normal((60, 8))).astype(np.float32)
    X[X < 0.5] = 0.0
    X[-1, -1] = -1.0  # one stored negative in the last tile
    obs = pd.DataFrame({"g": pd.Categorical([f"{i % 3}" for i in range(60)])}, index=[str(i) for i in range(60)])
    var = pd.DataFrame(index=[f"v{i}" for i in range(8)])
    adata = AnnData(X=sp.csr_matrix(X), obs=obs, var=var)
    if storage == "csc":
        adata.X = as_csc_cupy_dask_array(adata.X, chunks=(-1, 3))
    elif storage in {"mixed", "merged"}:
        adata.X = da.concatenate([as_sparse_cupy_dask_array(X[:30]), as_csc_cupy_dask_array(X[30:], chunks=(-1, -1))])
        if storage == "merged":
            adata.X = adata.X.rechunk((-1, -1))
    else:
        adata.X = as_sparse_cupy_dask_array(adata.X).persist()

    with pytest.raises(ValueError, match="negative values in Dask sparse"):
        rsc.tl.rank_genes_groups(
            adata,
            groupby="g",
            groups=groups,
            method="wilcoxon_binned",
            bin_range="auto",
            use=A.X,
        )


@pytest.mark.parametrize("storage", ["dense", "csr", "empty-mask"])
def test_wilcoxon_binned_empty_groups(client, storage):
    values = np.ones((60, 3), dtype=np.float32)
    values[-1, -1] = -1
    mask = np.ones(3, dtype=bool)
    if storage == "dense":
        x = as_dense_cupy_dask_array(values)
    else:
        x = as_sparse_cupy_dask_array(sp.csr_matrix(values))
        mask[:] = [True, True, False] if storage == "csr" else False
    x, reads = count_block_reads(x)
    adata = AnnData(x, obs={"group": pd.Categorical(["a", "b"] * 30)})
    result = rsc.tl.rank_genes_groups(
        adata, "group", groups=[], method="wilcoxon_binned", mask=mask, pts=True, out=True, use=A.X
    )
    assert set(result) == {"params", "pts", "pts_rest"}
    assert result["pts"].shape == result["pts_rest"].shape == (mask.sum(), 0)
    if storage == "empty-mask":
        assert not reads
    elif storage == "csr":
        assert len(reads) == x.npartitions


@pytest.mark.parametrize("storage", ["csr", "csc"])
@pytest.mark.parametrize("bin_range", ["auto", "log1p"])
def test_wilcoxon_binned_dask_reference_unselected_negatives(client, storage, bin_range):
    """Negatives in unselected cells do not fail vs-reference Dask sparse and
    range/sign detection only scans each block once."""
    counts = np.random.default_rng(7).poisson(1.2, size=(60, 8)).astype(np.float32)
    labels = pd.Categorical(np.resize(["a", "b", "c"], counts.shape[0]))
    x_clean = np.log1p(counts)
    x_neg = x_clean.copy()
    x_neg[labels == "c", 0] = -5.0  # unselected group only

    sp_cls = csc_matrix if storage == "csc" else csr_matrix
    if storage == "csc":
        source = as_csc_cupy_dask_array(x_neg, chunks=(-1, 3))
    else:
        source = as_sparse_cupy_dask_array(sp.csr_matrix(x_neg))
    source, reads = count_block_reads(source)
    adata_dask = AnnData(source)
    adata_dask.obs["group"] = labels
    adata_clean = AnnData(sp_cls(cp.asarray(x_clean)))
    adata_clean.obs["group"] = labels

    kwargs = {
        "method": "wilcoxon_binned",
        "groups": ["a"],
        "reference": "b",
        "bin_range": bin_range,
        "n_bins": 32,
        "out": True,
        "use": A.X,
    }
    expected = rsc.tl.rank_genes_groups(adata_clean, "group", **kwargs)
    result = rsc.tl.rank_genes_groups(adata_dask, "group", **kwargs)

    # 3 passes total (range/sign check, _basic_stats, scoring).
    assert len(reads) == 3 * source.npartitions
    _compare_scores(expected, result)

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import rapids_singlecell.decoupler_gpu as dc
from rapids_singlecell.get import X_to_GPU


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("aucell", {}),
        ("gsea", {"times": 31}),
        ("gsva", {}),
        ("mlm", {}),
        ("ora", {}),
        ("ulm", {}),
        ("viper", {}),
        ("waggr", {"times": 0}),
        ("zscore", {}),
    ],
)
def test_gene_chunked_csc_matches_row_chunked_csr(adata, net, method, kwargs):
    import dask.array as da

    baseline = adata.copy()
    baseline.X = X_to_GPU(da.from_array(sparse.csr_matrix(baseline.X), chunks=(9, -1)))
    adata.X = X_to_GPU(da.from_array(sparse.csc_matrix(adata.X), chunks=(-1, 7)))
    for data in (baseline, adata):
        getattr(dc, method)(data, net, tmin=0, bsize=9, **kwargs)
    assert f"score_{method}" in baseline.obsm
    for key in (f"score_{method}", f"padj_{method}"):
        if key in baseline.obsm:
            pd.testing.assert_frame_equal(adata.obsm[key], baseline.obsm[key], rtol=2e-5, atol=1e-6)


class TestDask:
    """Tests for Dask execution."""

    def test_mlm_dask_vs_dense(self, adata, net):
        """Test that Dask and dense produce similar results for MLM."""
        import dask.array as da

        # Dense baseline
        dense = adata.copy()
        dc.mlm(dense, net, tmin=0)

        # Dask
        dask_adata = adata.copy()
        chunks = (10, adata.shape[1])
        dask_adata.X = da.from_array(np.asarray(adata.X), chunks=chunks)
        dc.mlm(dask_adata, net, tmin=0)

        np.testing.assert_allclose(
            dense.obsm["score_mlm"].values,
            dask_adata.obsm["score_mlm"].values,
            rtol=2e-4,
        )
        np.testing.assert_allclose(
            dense.obsm["padj_mlm"].values,
            dask_adata.obsm["padj_mlm"].values,
            rtol=2e-4,
        )

    def test_ulm_dask_vs_dense(self, adata, net):
        """Test that Dask and dense produce similar results for ULM."""
        import dask.array as da

        # Dense baseline
        dense = adata.copy()
        dc.ulm(dense, net, tmin=0)

        # Dask
        dask_adata = adata.copy()
        chunks = (10, adata.shape[1])
        dask_adata.X = da.from_array(np.asarray(adata.X), chunks=chunks)
        dc.ulm(dask_adata, net, tmin=0)

        np.testing.assert_allclose(
            dense.obsm["score_ulm"].values,
            dask_adata.obsm["score_ulm"].values,
            rtol=1e-4,
        )
        np.testing.assert_allclose(
            dense.obsm["padj_ulm"].values,
            dask_adata.obsm["padj_ulm"].values,
            rtol=1e-4,
        )

    def test_aucell_dask_vs_dense(self, adata, net):
        """Test that Dask and dense produce identical results for AUCell."""
        import dask.array as da

        # Dense baseline
        dense = adata.copy()
        dc.aucell(dense, net, tmin=0)

        # Dask
        dask_adata = adata.copy()
        chunks = (10, adata.shape[1])
        dask_adata.X = da.from_array(np.asarray(adata.X), chunks=chunks)
        dc.aucell(dask_adata, net, tmin=0)

        np.testing.assert_allclose(
            dense.obsm["score_aucell"].values,
            dask_adata.obsm["score_aucell"].values,
            rtol=1e-5,
        )

    def test_gsea_dask_preserves_scores_and_pvalues(self, adata, net):
        import dask.array as da

        dense = adata.copy()
        dc.gsea(dense, net, tmin=0, times=63, bsize=7)

        dask_adata = adata.copy()
        # Exercise feature rechunking and an incomplete final observation batch.
        dask_adata.X = da.from_array(np.asarray(adata.X), chunks=(9, 7))
        dc.gsea(dask_adata, net, tmin=0, times=63)

        for key, tolerance in [("score_gsea", 1e-12), ("padj_gsea", 0)]:
            pd.testing.assert_frame_equal(dask_adata.obsm[key], dense.obsm[key], rtol=tolerance, atol=tolerance)
        assert np.any(dask_adata.obsm["padj_gsea"].to_numpy() < 1)

    def test_zscore_dask_vs_dense(self, adata, net):
        """Test that Dask and dense produce similar results for zscore."""
        import dask.array as da

        # Dense baseline
        dense = adata.copy()
        dc.zscore(dense, net, tmin=0)

        # Dask
        dask_adata = adata.copy()
        chunks = (10, adata.shape[1])
        dask_adata.X = da.from_array(np.asarray(adata.X), chunks=chunks)
        dc.zscore(dask_adata, net, tmin=0)

        np.testing.assert_allclose(
            dense.obsm["score_zscore"].values,
            dask_adata.obsm["score_zscore"].values,
            rtol=1e-4,
        )
        np.testing.assert_allclose(
            dense.obsm["padj_zscore"].values,
            dask_adata.obsm["padj_zscore"].values,
            rtol=1e-4,
        )

    def test_waggr_dask_vs_dense(self, adata, net):
        """Test that Dask and dense produce similar results for waggr."""
        import dask.array as da

        # Dense baseline
        dense = adata.copy()
        dc.waggr(dense, net, tmin=0, times=0)

        # Dask
        dask_adata = adata.copy()
        chunks = (10, adata.shape[1])
        dask_adata.X = da.from_array(np.asarray(adata.X), chunks=chunks)
        dc.waggr(dask_adata, net, tmin=0, times=0)

        np.testing.assert_allclose(
            dense.obsm["score_waggr"].values,
            dask_adata.obsm["score_waggr"].values,
            rtol=1e-4,
        )


class TestBatchOrdering:
    """Tests to verify batch ordering is preserved correctly."""

    def test_batch_order_preserved_dask(self, adata, net):
        """Test that observation order is preserved with Dask."""
        import dask.array as da

        dask_adata = adata.copy()
        chunks = (5, adata.shape[1])  # Small chunks
        dask_adata.X = da.from_array(np.asarray(adata.X), chunks=chunks)

        dc.mlm(dask_adata, net, tmin=0)

        # Check that index matches original
        np.testing.assert_array_equal(
            dask_adata.obsm["score_mlm"].index.values,
            adata.obs_names.values,
        )

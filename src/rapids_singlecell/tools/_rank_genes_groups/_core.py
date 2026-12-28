from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from typing import TYPE_CHECKING, Literal, assert_never

import cupy as cp
import cupyx.scipy.sparse as cpsp
import numpy as np
import pandas as pd
import scipy.sparse as sp

from rapids_singlecell._compat import DaskArray
from rapids_singlecell.get import X_to_GPU
from rapids_singlecell.get._aggregated import Aggregate
from rapids_singlecell.preprocessing._utils import _check_gpu_X

from ._utils import (
    EPS,
    _canonicalize_sparse,
    _data_device,
    _on_data_device,
    _select_groups,
    _sparse_has_negative,
)

_RANK_SORT_MIN_ELEMENTS = 1_000_000
_RANK_SORT_MAX_WORKERS = 64


def _take_ranked(values, indices):
    if indices.size < _RANK_SORT_MIN_ELEMENTS or len(indices) < 64:
        return np.take_along_axis(values, indices, axis=1)
    # Each public record is one gene across all groups. Gather into that layout once.
    out = np.empty(indices.shape, dtype=values.dtype, order="F")

    def gather(start):
        rows = slice(start, start + 64)
        out[rows] = np.take_along_axis(values[rows], indices[rows], axis=1)

    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as pool:
        list(pool.map(gather, range(0, len(indices), 64)))
    return out


def _apply_expm1_preserving_sparsity(X, scale: float):
    """Apply the inverse log1p transform without densifying sparse arrays."""
    if isinstance(X, DaskArray):
        return X.map_blocks(
            _apply_expm1_preserving_sparsity, scale, meta=_apply_expm1_preserving_sparsity(X._meta, scale)
        )
    if sp.issparse(X) or cpsp.issparse(X):
        result = X.copy()
        xp = np if sp.issparse(result) else cp
        result.data = xp.expm1(result.data * scale)
        return result
    xp = np if isinstance(X, np.ndarray) else cp
    return xp.expm1(X * scale)


if TYPE_CHECKING:
    from collections.abc import Iterable

    from anndata import AnnData
    from numpy.typing import NDArray

    from . import _CorrMethod, _Method


class _RankGenes:
    """Class for computing differential expression statistics on GPU."""

    def __init__(
        self,
        adata: AnnData,
        groups: Iterable[str] | Literal["all"],
        groupby: str,
        *,
        mask_var: NDArray[np.bool_] | None = None,
        reference: Literal["rest"] | str = "rest",
        use_raw: bool | None = None,
        layer: str | None = None,
        comp_pts: bool = False,
        skip_empty_groups: bool = False,
    ) -> None:
        if groups == "all" or groups is None:
            selected: list | None = None
        elif isinstance(groups, str | int):
            msg = "Specify a sequence of groups"
            raise ValueError(msg)
        else:
            selected = list(groups)
            if len(selected) > 0 and isinstance(selected[0], int):
                selected = [str(n) for n in selected]
            if reference != "rest" and reference not in set(selected):
                selected.append(reference)

        self.labels = pd.Series(adata.obs[groupby]).reset_index(drop=True)
        all_categories = self.labels.cat.categories

        if reference != "rest" and str(reference) not in {str(c) for c in all_categories}:
            cats = all_categories.tolist()
            msg = f"reference = {reference} needs to be one of groupby = {cats}."
            raise ValueError(msg)

        self.groups_order, self.group_codes, self.group_sizes = _select_groups(
            self.labels,
            selected,
            reference=reference,
            skip_empty_groups=skip_empty_groups,
        )
        if layer is not None:
            if use_raw is True:
                msg = "Cannot specify `layer` and have `use_raw=True`."
                raise ValueError(msg)
            self.X = adata.layers[layer]
            self.var_names = adata.var_names
        elif use_raw is None and adata.raw is not None:
            self.X = adata.raw.X
            self.var_names = adata.raw.var_names
        elif use_raw is True:
            if adata.raw is None:
                msg = "Received `use_raw=True`, but `adata.raw` is empty."
                raise ValueError(msg)
            self.X = adata.raw.X
            self.var_names = adata.raw.var_names
        else:
            self.X = adata.X
            self.var_names = adata.var_names

        if mask_var is not None:
            self.X = self.X[:, mask_var]
            self.var_names = self.var_names[mask_var]

        self.ireference = None
        if reference != "rest":
            self.ireference = int(np.where(self.groups_order == str(reference))[0][0])

        # expm1 function depends on the log base used by log1p
        self.is_log1p = "log1p" in adata.uns
        base = adata.uns.get("log1p", {}).get("base")
        self._log1p_base = base
        if base is not None:
            self.expm1_func = lambda x: np.expm1(x * np.log(base))
        else:
            self.expm1_func = np.expm1

        self.comp_pts = comp_pts
        self.means: np.ndarray | None = None
        self.vars: np.ndarray | None = None
        self.pts: np.ndarray | None = None
        self.means_rest: np.ndarray | None = None
        self.vars_rest: np.ndarray | None = None
        self.pts_rest: np.ndarray | None = None

        self.stats_arrays: dict[str, object] | None = None
        self._sparse_negative_fallback = False
        self._score_dtype = np.dtype(np.float32)
        self._multi_gpu: bool | list[int] | str | None = None
        self.mean_in_log_space = True

    def _accumulate_planes(
        self,
    ) -> tuple[cp.ndarray | NDArray, cp.ndarray | NDArray, cp.ndarray | NDArray | None]:
        """Sum / sq_sum / (count_nonzero) over groups plus the remainder.

        Host input (numpy / scipy) streams blocks to the GPU (no full copy);
        device / Dask uses the device ``Aggregate``. ``count_nonzero`` only when
        ``comp_pts``.
        """
        X = self.X
        if isinstance(X, np.ndarray) or sp.issparse(X):
            return self._stream_planes()
        # Scanpy groups omitted categories and missing labels into one remainder.
        groupby = pd.Categorical(self.group_codes, categories=range(len(self.groups_order) + 1))
        agg = Aggregate(groupby=groupby, data=X)
        funcs = {"sum", "sq_sum"}
        if self.comp_pts:
            funcs.add("count_nonzero")
        if isinstance(X, DaskArray) and X.numblocks[1] > 1:
            # Ranking and p-value correction use host arrays across all genes.
            result = agg.count_mean_var_dask(funcs, to_host=True)
        else:
            result = agg.count_mean_var(funcs, dof=1)
        return (
            result["sum"],
            result["sq_sum"],
            result["count_nonzero"] if self.comp_pts else None,
        )

    def _stream_planes(self) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray | None]:
        """Host-streaming accumulation of sum / sq_sum / (count_nonzero)."""
        from rapids_singlecell._utils._multi_gpu import resolve_stream_devices

        from ._stream_multi_gpu import aggr_host_planes, stream_planes_multi

        codes = self.group_codes
        device_ids = resolve_stream_devices(multi_gpu=self._multi_gpu)
        n_cats = len(self.groups_order) + 1
        if len(device_ids) > 1:
            return stream_planes_multi(self, device_ids)
        cats = cp.asarray(codes, dtype=cp.int32)
        return aggr_host_planes(self.X, cats, n_cats, comp_pts=self.comp_pts)

    @_on_data_device
    def _basic_stats(self) -> None:
        """Compute means, vars, and pts (host input streams, device uses Aggregate)."""
        original_X = self.X
        if not self.mean_in_log_space:
            scale = np.log(self._log1p_base) if self._log1p_base is not None else 1.0
            self.X = _apply_expm1_preserving_sparsity(original_X, scale)
        try:
            sums_all, sq_sums_all, nnz_all = self._accumulate_planes()
        finally:
            self.X = original_X

        xp = cp.get_array_module(sums_all)
        n_groups = len(self.groups_order)
        n = xp.asarray(self.group_sizes, dtype=cp.float64)[:, None]
        sums = sums_all[:n_groups]
        sq_sums = sq_sums_all[:n_groups]

        means = sums / n
        group_ss = sq_sums - n * means**2
        vars_ = xp.maximum(group_ss / xp.maximum(n - 1, 1), 0)

        if self.comp_pts:
            pts = nnz_all[:n_groups].astype(cp.float64) / n
        else:
            pts = None

        # For reference='rest', rest includes every category not in this group.
        # That includes categories omitted by a strict ``groups=`` selection.
        if self.ireference is None:
            n_total = cp.float64(self.X.shape[0])
            n_rest = n_total - n
            means_rest = (sums_all.sum(axis=0) - sums) / n_rest
            rest_ss = (sq_sums_all.sum(axis=0) - sq_sums) - n_rest * means_rest**2
            vars_rest = xp.maximum(rest_ss / xp.maximum(n_rest - 1, 1), 0)

            self.means_rest = cp.asnumpy(means_rest)
            self.vars_rest = cp.asnumpy(vars_rest)

            if self.comp_pts:
                nnz_total = nnz_all.sum(axis=0)
                self.pts_rest = cp.asnumpy((nnz_total - nnz_all[:n_groups]).astype(cp.float64) / n_rest)
            else:
                self.pts_rest = None
        else:
            self.means_rest = None
            self.vars_rest = None
            self.pts_rest = None

        self.means = cp.asnumpy(means)
        self.vars = cp.asnumpy(vars_)
        self.pts = cp.asnumpy(pts) if pts is not None else None

    def t_test(self, method: Literal["t-test", "t-test_overestim_var"]) -> list[tuple[int, NDArray, NDArray]]:
        """Compute t-test statistics using Welch's t-test."""
        from ._ttest import t_test

        return t_test(self, method)

    @_on_data_device
    def wilcoxon_binned(
        self,
        *,
        tie_correct: bool = False,
        use_continuity: bool = False,
        n_bins: int | None = None,
        bin_range: Literal["log1p", "auto"] | None = None,
    ) -> list[tuple[int, NDArray, NDArray]]:
        """Histogram-based approximate Wilcoxon rank-sum test."""
        from ._wilcoxon_binned import wilcoxon_binned

        return wilcoxon_binned(
            self,
            tie_correct=tie_correct,
            use_continuity=use_continuity,
            n_bins=n_bins,
            bin_range=bin_range,
        )

    def logreg(self, **kwds) -> list[tuple[int, NDArray, None]]:
        """Compute logistic regression scores."""
        from ._logreg import logreg

        return logreg(self, **kwds)

    def compute_statistics(
        self,
        method: _Method,
        *,
        corr_method: _CorrMethod = "benjamini-hochberg",
        n_genes_user: int | None = None,
        rankby_abs: bool = False,
        mean_in_log_space: bool = True,
        tie_correct: bool = False,
        use_continuity: bool = False,
        multi_gpu: bool | list[int] | str | None = None,
        n_bins: int | None = None,
        bin_range: Literal["log1p", "auto"] | None = None,
        return_u_values: bool = False,
        **kwds,
    ) -> None:
        """Compute statistics for all groups."""
        self.mean_in_log_space = mean_in_log_space
        n_genes = self.X.shape[1]
        empty = method != "logreg" and (n_genes == 0 or self.groups_order.size == 0)
        # Devices for the host-streaming t-test / binned shards.
        self._multi_gpu = multi_gpu
        # Exact Wilcoxon ranks zeros as one tie block between negative and
        # positive values, so only the binned histograms need the sign check.
        self._sparse_negative_fallback = False
        if not empty and method in {"wilcoxon", "wilcoxon_binned"}:
            # Fast paths rank each stored coordinate once, so they must see
            # scanpy's summed duplicate view even when no sign scan is needed.
            with _data_device(self.X):
                self.X = _canonicalize_sparse(self.X)
                if method == "wilcoxon_binned":
                    self._sparse_negative_fallback = _sparse_has_negative(self.X)
        if method in {"t-test", "t-test_overestim_var", "wilcoxon_binned"}:
            # Host input streams (no full copy); device / Dask move to the GPU.
            if not (isinstance(self.X, np.ndarray) or sp.issparse(self.X)):
                self.X = X_to_GPU(self.X)
        if method != "logreg" and isinstance(self.X, DaskArray):
            _check_gpu_X(self.X, allow_dask=True)

        if n_genes_user is None:
            n_genes_user = n_genes

        wilcoxon_result = None
        if method == "wilcoxon":
            from ._wilcoxon import wilcoxon

            self._score_dtype = np.dtype(np.float64 if return_u_values else np.float32)
            wilcoxon_result = wilcoxon(
                self,
                tie_correct=tie_correct,
                use_continuity=use_continuity,
                multi_gpu=multi_gpu,
                return_u_values=return_u_values,
            )
            test_results = []
        elif empty:
            if (
                method == "wilcoxon_binned"
                and n_genes
                and isinstance(self.X, DaskArray)
                and cpsp.issparse(self.X._meta)
            ):
                from ._wilcoxon_binned import _validate_empty_groups

                _validate_empty_groups(self.X)
            # Host t-tests and binned Wilcoxon normally validate devices
            # when they start streaming. No stream is needed here.
            if isinstance(self.X, np.ndarray) or sp.issparse(self.X):
                from rapids_singlecell._utils._multi_gpu import resolve_stream_devices

                resolve_stream_devices(multi_gpu=multi_gpu)
            test_results = []
        elif method in {"t-test", "t-test_overestim_var"}:
            test_results = self.t_test(method)
        elif method == "wilcoxon_binned":
            test_results = self.wilcoxon_binned(
                tie_correct=tie_correct,
                use_continuity=use_continuity,
                n_bins=n_bins,
                bin_range=bin_range,
            )
        elif method == "logreg":
            test_results = self.logreg(**kwds)
        else:
            assert_never(method)

        if empty:
            # Keep the public fields for an empty selection without sending
            # zero-sized buffers to the aggregation or ranking kernels.
            groups = np.asarray([i for i in range(len(self.groups_order)) if i != self.ireference], dtype=np.intp)
            shape = (groups.size, n_genes)
            self.stats_arrays = {
                "group_indices": groups,
                "group_names": self.groups_order[groups].astype(str),
                "var_names": np.asarray(self.var_names),
                "gene_indices": np.empty(shape, dtype=np.intp),
                "scores": np.empty(shape, dtype=np.float64 if return_u_values else np.float32),
                "pvals": np.empty(shape),
                "pvals_adj": np.empty(shape),
                "logfoldchanges": np.empty(shape, dtype=np.float32),
            }
            # Only exact Wilcoxon skips the reference when it has no test group.
            if self.comp_pts and (method != "wilcoxon" or groups.size or self.ireference is None):
                self.pts = np.empty((len(self.groups_order), n_genes))
                if self.ireference is None:
                    self.pts_rest = np.empty_like(self.pts)
            return

        if not test_results and wilcoxon_result is None:
            self.stats_arrays = {
                "group_indices": np.empty(0, dtype=np.intp),
                "group_names": np.empty(0, dtype=object),
                "var_names": np.asarray(self.var_names),
                "gene_indices": np.empty((0, n_genes_user), dtype=np.intp),
            }
            return

        if wilcoxon_result is not None and isinstance(wilcoxon_result[1], cp.ndarray):
            group_indices, scores_gpu, pvals_gpu, logfoldchanges_gpu = wilcoxon_result
            with cp.cuda.Device(scores_gpu.device.id):
                self._compute_statistics_gpu_arrays(
                    group_indices,
                    scores_gpu,
                    pvals_gpu,
                    logfoldchanges_gpu,
                    corr_method=corr_method,
                    n_genes_user=n_genes_user,
                    n_genes=n_genes,
                    rankby_abs=rankby_abs,
                )
            return

        self._compute_statistics_arrays(
            test_results,
            wilcoxon_result=wilcoxon_result,
            corr_method=corr_method,
            n_genes_user=n_genes_user,
            n_genes=n_genes,
            rankby_abs=rankby_abs,
        )

    @staticmethod
    def _rank_indices_matrix(scores: np.ndarray, n_top: int) -> np.ndarray:
        if n_top >= scores.shape[1]:
            return _RankGenes._argsort_desc_matrix(scores)
        partition = np.argpartition(scores, -n_top, axis=1)[:, -n_top:]
        row_ids = np.arange(scores.shape[0])[:, None]
        order = np.argsort(scores[row_ids, partition], axis=1)[:, ::-1]
        return partition[row_ids, order]

    @staticmethod
    def _argsort_desc_matrix(scores: np.ndarray) -> np.ndarray:
        n_rows, n_cols = scores.shape
        n_elements = n_rows * n_cols
        n_workers = min(_RANK_SORT_MAX_WORKERS, os.cpu_count() or 1, n_rows)
        if n_workers <= 1 or n_elements < _RANK_SORT_MIN_ELEMENTS:
            return np.argsort(scores, axis=1)[:, ::-1]

        chunks = np.linspace(0, n_rows, n_workers + 1, dtype=np.intp)
        indices = np.empty((n_rows, n_cols), dtype=np.intp)

        def sort_chunk(chunk_index: int) -> None:
            start = int(chunks[chunk_index])
            stop = int(chunks[chunk_index + 1])
            if start < stop:
                indices[start:stop] = np.argsort(scores[start:stop], axis=1)[:, ::-1]

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            list(executor.map(sort_chunk, range(n_workers)))
        return indices

    @staticmethod
    def _fdr_bh_matrix(pvals: np.ndarray, *, gpu: bool = False) -> np.ndarray:
        if gpu and pvals.dtype == np.float64:
            from ._wilcoxon_records import _translate_oom

            with suppress(MemoryError, cp.cuda.runtime.CUDARuntimeError), _translate_oom():
                if cp.cuda.runtime.memGetInfo()[0] >= 8 * pvals.nbytes:
                    # Keep one-off correction buffers out of the client's
                    # global cache. Respect RMM, custom allocators and limits.
                    allocator = cp.cuda.get_allocator()
                    pool = cp.get_default_memory_pool()
                    if allocator == pool.malloc and not pool.get_limit():
                        allocator = cp.cuda.MemoryPool().malloc
                    with cp.cuda.using_allocator(allocator):
                        return _RankGenes._fdr_bh_matrix_gpu(cp.asarray(pvals)).get()
        pvals_clean = np.array(pvals, copy=True)
        pvals_clean[np.isnan(pvals_clean)] = 1.0
        order = np.argsort(pvals_clean, axis=1)
        sorted_p = np.take_along_axis(pvals_clean, order, axis=1)
        n_tests = sorted_p.shape[1]
        scale = n_tests / np.arange(1, n_tests + 1, dtype=np.float64)
        corrected_sorted = sorted_p * scale
        corrected_sorted = np.minimum.accumulate(corrected_sorted[:, ::-1], axis=1)[:, ::-1]
        corrected_sorted[corrected_sorted > 1.0] = 1.0
        corrected = np.empty_like(corrected_sorted)
        np.put_along_axis(corrected, order, corrected_sorted, axis=1)
        return corrected

    @staticmethod
    def _fdr_bh_matrix_gpu(pvals: cp.ndarray) -> cp.ndarray:
        pvals_clean = cp.nan_to_num(pvals, nan=1.0)
        order = cp.argsort(pvals_clean, axis=1)
        corrected_sorted = cp.take_along_axis(pvals_clean, order, axis=1)
        corrected_sorted *= corrected_sorted.shape[1] / cp.arange(1, corrected_sorted.shape[1] + 1, dtype=cp.float64)
        from rapids_singlecell._cuda import _rank_stats_cuda as _rs

        _rs.fdr_bh_reverse_cummin(corrected_sorted, stream=cp.cuda.get_current_stream().ptr)
        corrected = cp.empty_like(corrected_sorted)
        cp.put_along_axis(corrected, order, corrected_sorted, axis=1)
        return corrected

    def _logfoldchanges(self, group_indices: np.ndarray) -> np.ndarray:
        mean_group = self.means[group_indices]
        if self.ireference is None:
            mean_rest = self.means_rest[group_indices]
        else:
            mean_rest = self.means[self.ireference][None, :]
        foldchanges = (
            (self.expm1_func(mean_group) + EPS) / (self.expm1_func(mean_rest) + EPS)
            if self.mean_in_log_space
            else (mean_group + EPS) / (mean_rest + EPS)
        )
        return np.log2(foldchanges)

    def _logfoldchanges_into(self, arrays: dict, group_indices: np.ndarray, top_idx: np.ndarray) -> None:
        logfoldchanges = self._logfoldchanges(group_indices)
        arrays["logfoldchanges"] = np.take_along_axis(logfoldchanges, top_idx, axis=1).astype(np.float32, copy=False)

    def _compute_statistics_arrays(
        self,
        test_results: list[tuple[int, NDArray, NDArray]],
        *,
        wilcoxon_result,
        corr_method: _CorrMethod,
        n_genes_user: int,
        n_genes: int,
        rankby_abs: bool,
    ) -> None:
        if wilcoxon_result is None:
            group_indices = np.asarray([r[0] for r in test_results], dtype=np.intp)
            scores = np.vstack([r[1] for r in test_results])
            pvals = np.vstack([r[2] for r in test_results]) if test_results[0][2] is not None else None
            logfoldchanges = None
        else:
            group_indices, scores, pvals, logfoldchanges = wilcoxon_result
        sort_scores = np.abs(scores) if rankby_abs else scores
        top_idx = self._rank_indices_matrix(sort_scores, n_genes_user)

        arrays: dict[str, object] = {
            "group_indices": group_indices,
            "group_names": np.asarray([str(self.groups_order[i]) for i in group_indices], dtype=object),
            "var_names": np.asarray(self.var_names),
            "gene_indices": top_idx.astype(np.intp, copy=False),
            "scores": _take_ranked(scores, top_idx).astype(self._score_dtype, copy=False),
        }

        if pvals is not None:
            arrays["pvals"] = _take_ranked(pvals, top_idx)
            if corr_method == "benjamini-hochberg":
                pvals_adj = self._fdr_bh_matrix(pvals, gpu=wilcoxon_result is not None)
            elif corr_method == "bonferroni":
                pvals_adj = np.minimum(pvals * n_genes, 1.0)
            else:
                msg = f"Unsupported correction method: {corr_method!r}."
                raise ValueError(msg)
            arrays["pvals_adj"] = _take_ranked(pvals_adj, top_idx)

        if logfoldchanges is not None:
            sorted_lfc = _take_ranked(logfoldchanges, top_idx)
            arrays["logfoldchanges"] = sorted_lfc.astype(np.float32, copy=False)
        elif self.means is not None:
            self._logfoldchanges_into(arrays, group_indices, top_idx)

        self.stats_arrays = arrays

    def _compute_statistics_gpu_arrays(
        self,
        group_indices: np.ndarray,
        scores_gpu: cp.ndarray,
        pvals_gpu: cp.ndarray,
        logfoldchanges_gpu: cp.ndarray | None,
        *,
        corr_method: _CorrMethod,
        n_genes_user: int,
        n_genes: int,
        rankby_abs: bool,
    ) -> None:
        group_indices = np.asarray(group_indices, dtype=np.intp)
        scores = cp.asnumpy(scores_gpu)
        sort_scores = np.abs(scores) if rankby_abs else scores
        top_idx = self._rank_indices_matrix(sort_scores, n_genes_user)
        top_idx_gpu = cp.asarray(top_idx, dtype=cp.int32)

        arrays: dict[str, object] = {
            "group_indices": group_indices,
            "group_names": np.asarray([str(self.groups_order[i]) for i in group_indices], dtype=object),
            "var_names": np.asarray(self.var_names),
            "gene_indices": top_idx.astype(np.intp, copy=False),
            "scores": cp.asnumpy(
                cp.take_along_axis(scores_gpu, top_idx_gpu, axis=1).astype(self._score_dtype, copy=False),
                order="F",
            ),
            "pvals": cp.asnumpy(cp.take_along_axis(pvals_gpu, top_idx_gpu, axis=1), order="F"),
        }

        if corr_method == "benjamini-hochberg":
            pvals_adj_gpu = self._fdr_bh_matrix_gpu(pvals_gpu)
        elif corr_method == "bonferroni":
            pvals_adj_gpu = cp.minimum(pvals_gpu * n_genes, 1.0)
        else:
            msg = f"Unsupported correction method: {corr_method!r}."
            raise ValueError(msg)
        arrays["pvals_adj"] = cp.asnumpy(cp.take_along_axis(pvals_adj_gpu, top_idx_gpu, axis=1), order="F")

        if logfoldchanges_gpu is not None:
            arrays["logfoldchanges"] = cp.asnumpy(
                cp.take_along_axis(logfoldchanges_gpu, top_idx_gpu, axis=1).astype(cp.float32, copy=False),
                order="F",
            )
        elif self.means is not None:
            self._logfoldchanges_into(arrays, group_indices, top_idx)

        self.stats_arrays = arrays

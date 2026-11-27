from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import scverse_misc
from scverse_misc import Deprecation, deprecated, deprecated_arg

import rapids_singlecell as rsc
from rapids_singlecell._settings import Default, resolve_default, settings
from rapids_singlecell.get import _check_mask
from rapids_singlecell.get._out import (
    DEPR_RAW,
    DEPR_USE,
    _mask_arg,
    _obs_col,
    _out_key,
    _use_args,
    deprecated_copy,
)
from rapids_singlecell.get._utils import LayerAcc

from ._core import _RankGenes

if TYPE_CHECKING:
    from collections.abc import Iterable

    from anndata import AnnData
    from numpy.typing import NDArray

    from rapids_singlecell.get._utils import AdRef

type _CorrMethod = Literal["benjamini-hochberg", "bonferroni"]
type _Method = Literal["logreg", "t-test", "t-test_overestim_var", "wilcoxon", "wilcoxon_binned"]


def _matrix_to_records(values: np.ndarray, group_names: Iterable[object], dtype: str | np.dtype) -> np.ndarray:
    field_dtype = np.dtype(dtype)
    record_dtype = np.dtype([(str(group_name), field_dtype) for group_name in group_names])
    if values.shape[1] == 0:
        return np.empty(0, dtype=record_dtype)
    record_matrix = np.ascontiguousarray(values.T, dtype=field_dtype)
    # Reinterpret rows as records; the returned view retains its backing matrix.
    return np.ndarray(values.shape[1], dtype=record_dtype, buffer=record_matrix)


def _array_result_to_records(arrays: dict[str, object], field: str, dtype: str | np.dtype) -> np.ndarray:
    return _matrix_to_records(np.asarray(arrays[field]), arrays["group_names"], dtype)


def _array_result_to_names(arrays: dict[str, object]) -> np.ndarray:
    var_names = np.asarray(arrays["var_names"], dtype=object)
    gene_indices = np.asarray(arrays["gene_indices"], dtype=np.intp)
    # Gather straight into the record layout: transposing the object array
    # afterwards would cost as much as the gather.
    values = np.take(var_names, gene_indices.T).T
    return _matrix_to_records(values, arrays["group_names"], np.dtype(object))


_CHUNK_SIZE_DEPRECATION = Deprecation(
    "0.19.0",
    "Both Wilcoxon tests size their gene batches from the data and free GPU memory. The argument is ignored.",
)


@deprecated_arg("chunk_size", _CHUNK_SIZE_DEPRECATION)
@deprecated_arg("mask_var", Deprecation("0.19.0", "Use `mask` instead."))
@deprecated_arg("layer", DEPR_USE)
@deprecated_arg("use_raw", DEPR_RAW)
@deprecated_copy
def rank_genes_groups(
    adata: AnnData,
    groupby: AdRef | str,
    *,
    mask: NDArray[np.bool_] | AdRef | str | None = None,
    use_raw: bool | None = None,
    groups: Literal["all"] | Iterable[str] = "all",
    reference: str = "rest",
    n_genes: int | None = None,
    rankby_abs: bool = False,
    pts: bool = False,
    key_added: str | None = None,
    method: _Method | Default | None = Default(("rank_genes_groups", "method")),
    corr_method: _CorrMethod = "benjamini-hochberg",
    tie_correct: bool = False,
    use_continuity: bool = False,
    return_u_values: bool = False,
    use: LayerAcc | str | None = None,
    mean_in_log_space: bool | Default = Default(("rank_genes_groups", "mean_in_log_space")),
    chunk_size: int | None = None,
    multi_gpu: bool | list[int] | str | None = None,
    n_bins: int | None = None,
    bin_range: Literal["log1p", "auto"] | None = None,
    skip_empty_groups: bool = False,
    out: bool = False,
    # deprecated
    layer: str | None = None,
    mask_var: NDArray[np.bool_] | str | None = None,
    copy: bool = False,
    **kwds,
) -> AnnData | dict[str, Any] | None:
    """
    Rank genes for characterizing groups using GPU acceleration.

    Log1p/log-normalized data is expected for biologically meaningful log fold
    changes. Exact sparse ``wilcoxon`` versus rest ranks signed stored values
    and implicit zeros directly. Sparse ``wilcoxon`` with an explicit reference
    uses sign-safe dense ranking in bounded CUDA streamer tiles. Dense inputs
    are ranked directly and support any sign.
    (``wilcoxon_binned`` rejects negative Dask sparse input, which it cannot
    bin correctly.)

    .. note::
        **Dask support:** All methods accept dense or CSR chunks along cells;
        the t-tests and binned Wilcoxon also accept CSC chunks along genes.
        Exact `'wilcoxon'` ranks dense and sparse inputs in bounded gene
        windows. Distributed GPU batches default to a quarter of each worker's
        device memory.
        For distributed float32 GPU CSR, set the Dask option
        ``rapids-singlecell.wilcoxon.host-batch-size`` to keep a larger gene window
        in worker RAM and reduce source scans. The size limits packed records
        assigned to each worker per window. Input chunks and transfers need
        additional memory. ``rapids-singlecell.wilcoxon.batch-size`` sizes the
        panels sorted on the GPU. Host staging defaults to off.

    .. note::
        **Exact Wilcoxon ranking precision:** `'wilcoxon'`
        ranks values in float32 on every code path, while means and log fold
        changes are computed in float64. This only diverges from Scanpy when the
        **preprocessing itself ran in float64** — i.e. normalization/log1p
        produced values carrying sub-float32 precision. If preprocessing was
        done in float32 (the common case), the values are float32-exact and
        ranking is bit-identical to Scanpy (~1e-13), even if they are afterward
        stored as float64. For a fully float64 pipeline the rank-derived scores
        and p-values still match Scanpy-on-float64 to ~1e-4 on log-normalized
        data — below any significance threshold and changing no DE calls —
        because the rank-sum normal approximation is insensitive to sub-float32
        tie jitter. If exact float64 ranking matters for your workflow, please
        open an issue at https://github.com/scverse/rapids_singlecell/issues.

    Parameters
    ----------
    adata
        Annotated data matrix.
    groupby
        The observations grouping to consider, e.g. `A.obs['leiden']` or its column name.
    mask
        Select subset of genes to use in statistical tests.
        Can be a boolean array of shape `(n_vars,)` or a reference like `A.var['hvg']`.
        Strings are resolved by :meth:`anndata.acc.AdAcc.resolve`, e.g. `'var.hvg'`.
    use_raw
        Use `raw` attribute of `adata` if present.
    groups
        Subset of groups, e.g. [`'g1'`, `'g2'`, `'g3'`], to which comparison
        shall be restricted, or `'all'` (default), for all groups.
    reference
        If `'rest'`, compare each group to the union of the rest of the group.
        If a group identifier, compare with respect to this group.
    n_genes
        The number of genes that appear in the returned tables.
        Defaults to all genes.
    rankby_abs
        Rank genes by the absolute value of the score, not by the
        score. The returned scores are never the absolute values.
    pts
        Compute the fraction of cells expressing the genes.
    key_added
        The key in `adata.uns` information is saved to.
    method
        `'t-test'` uses Welch's t-test (default),
        `'t-test_overestim_var'` overestimates variance of each group,
        `'wilcoxon'` uses Wilcoxon rank-sum,
        `'logreg'` uses logistic regression.
        `'wilcoxon_binned'` is the deprecated histogram approximation.
        Use `'wilcoxon'` for exact ranks on in-memory and Dask inputs.
    corr_method
        p-value correction method. Used only for `'t-test'`,
        `'t-test_overestim_var'`, `'wilcoxon'`, and `'wilcoxon_binned'`.
    tie_correct
        Use tie correction for `'wilcoxon'` and `'wilcoxon_binned'` scores.
        Adjusts the variance of the rank-sum statistic for tied values.
        For `'wilcoxon_binned'`, each histogram bin acts as a tie group
        and the correction is derived from the bin counts.
    use_continuity
        Apply continuity correction to `'wilcoxon'` and `'wilcoxon_binned'`
        z-scores. Subtracts 0.5 from ``|R - E[R]|`` before dividing by the
        standard deviation, matching :func:`scipy.stats.mannwhitneyu`
        default behavior.
    return_u_values
        For `'wilcoxon'`, store Mann-Whitney U statistics in `scores` instead
        of z-scores. P-values are still computed from the z-score normal
        approximation using the selected tie and continuity settings.
    use
        Which matrix to test, e.g. `A.X` or `A.layers['log1p']`.
        Strings are resolved by :meth:`anndata.acc.AdAcc.resolve`, e.g. `'layers.log1p'`.
    mean_in_log_space
        Whether to calculate statistics from mean-log values (`True`) or from
        the mean after applying the inverse log1p transform (`False`). The
        latter is more accurate in the presence of outliers. The Scanpy 1
        preset defaults to `True`; the Scanpy 2 preview defaults to `False`.
    chunk_size
        Deprecated and ignored.
    multi_gpu
        GPU selection for `'wilcoxon'`, `'t-test'`, `'t-test_overestim_var'`,
        and `'wilcoxon_binned'`. For exact `'wilcoxon'`, ``None`` uses all
        visible GPUs for host input, while device input stays on its owning
        GPU. For Dask input, each exact Wilcoxon batch uses its worker's GPU
        by default. Explicit device selections apply within each worker.
        For the streaming t-test/binned paths, ``None``
        and ``False`` use the current GPU. ``True`` uses all visible GPUs, and a
        list or comma-separated string selects device IDs. Streaming multi-GPU
        is host-only: CSR/dense input is sharded by cell rows, CSC by gene
        columns, and results are gathered on the current device. Device-resident
        t-test/binned input runs on its owning GPU. On small host inputs the
        sharding overhead can make multi-GPU slower than a single GPU.
    n_bins
        Number of histogram bins for `'wilcoxon_binned'`. Higher values give
        a better approximation at slightly increased cost. Default is 1000
        for in-memory arrays and 200 for Dask arrays.
    bin_range
        How to determine the histogram bin range for `'wilcoxon_binned'`.
        ``None`` (default) uses ``'auto'`` for in-memory arrays and
        ``'log1p'`` for Dask arrays (to avoid a costly data scan).
        ``'log1p'`` uses a fixed [0, 15] range suitable for most log1p-normalized data.
        ``'auto'`` computes the actual data range. Use this for nonnegative
        expression data outside the fixed log1p range.
    skip_empty_groups
        Skip selected groups with fewer than two observations after filtering.
        This is useful for perturbation workflows where a per-cell-type slice
        keeps categories that are empty or singleton in that slice.
    out
        If `True`, the results are returned as a :class:`dict` instead of written to
        `adata.uns['rank_genes_groups' | key_added]`.
    layer
        Name of the expression layer to read. For example, `layer='log1p'` selects `use=A.layers['log1p']`.
    mask_var
        Boolean mask or name of a boolean column in `.var`, e.g. `mask=A.var['highly_variable']`.
    copy
        If `True`, return a modified copy of `adata`.
    **kwds
        Additional arguments passed to the method. For `'logreg'`, these are
        passed to :class:`cuml.linear_model.LogisticRegression`.

    Returns
    -------
    Updates `adata` with the following fields. Rank result fields are
    Scanpy-compatible structured arrays.

    `adata.uns['rank_genes_groups' | key_added]['names']`
        Structured array to be indexed by group id storing the gene
        names. Ordered according to scores.
    `adata.uns['rank_genes_groups' | key_added]['scores']`
        Structured array to be indexed by group id storing the z-score
        underlying the computation of a p-value for each gene for each
        group, or the Mann-Whitney U statistic when
        `return_u_values=True`. Ordered according to scores.
    `adata.uns['rank_genes_groups' | key_added]['logfoldchanges']`
        Structured array to be indexed by group id storing the log2
        fold change for each gene for each group.
    `adata.uns['rank_genes_groups' | key_added]['pvals']`
        p-values. Only for `'t-test'`, `'t-test_overestim_var'`,
        `'wilcoxon'`, and `'wilcoxon_binned'`.
    `adata.uns['rank_genes_groups' | key_added]['pvals_adj']`
        Corrected p-values. Only for `'t-test'`, `'t-test_overestim_var'`,
        `'wilcoxon'`, and `'wilcoxon_binned'`.
    `adata.uns['rank_genes_groups' | key_added]['pts']`
        Fraction of cells expressing genes per group. Only if `pts=True`.
    `adata.uns['rank_genes_groups' | key_added]['pts_rest']`
        Fraction of cells expressing genes in rest. Only if `pts=True` and `reference='rest'`.
    """
    method = resolve_default(method)
    mean_in_log_space = resolve_default(mean_in_log_space)

    if corr_method not in {"benjamini-hochberg", "bonferroni"}:
        msg = "corr_method must be either 'benjamini-hochberg' or 'bonferroni'."
        raise ValueError(msg)

    if "return_format" in kwds:
        msg = (
            "return_format has been removed; rank_genes_groups always writes "
            "Scanpy-compatible structured results to adata.uns."
        )
        raise TypeError(msg)

    if method is None:
        method = settings.preset.rank_genes_groups.method

    if method == "wilcoxon_binned":
        warnings.warn(
            "method='wilcoxon_binned' is deprecated. Use method='wilcoxon' for exact ranks.",
            FutureWarning,
            skip_file_prefixes=(*rsc.__path__, *scverse_misc.__path__),
        )

    if method not in {
        "logreg",
        "t-test",
        "t-test_overestim_var",
        "wilcoxon",
        "wilcoxon_binned",
    }:
        msg = (
            "method must be one of 'logreg', 't-test', 't-test_overestim_var', "
            f"'wilcoxon', 'wilcoxon_binned'. Got {method!r}."
        )
        raise ValueError(msg)

    if return_u_values and method != "wilcoxon":
        msg = "return_u_values is only supported for method='wilcoxon'."
        raise ValueError(msg)

    if method == "wilcoxon" and adata.n_obs >= 2**31:
        msg = "Wilcoxon currently supports fewer than 2**31 cells per input."
        raise ValueError(msg)

    if (
        multi_gpu is not None
        and multi_gpu is not False
        and method not in {"wilcoxon", "t-test", "t-test_overestim_var", "wilcoxon_binned"}
    ):
        msg = (
            "multi_gpu is only supported for method in {'wilcoxon', 't-test', "
            "'t-test_overestim_var', 'wilcoxon_binned'}."
        )
        raise ValueError(msg)

    key_added = _out_key(out, key_added, kind="uns", default="rank_genes_groups")
    groupby = _obs_col(groupby, param="groupby")
    layer = _use_args(use, kinds=(LayerAcc,), layer=layer).get("layer")
    if use is not None and use_raw is None:
        use_raw = False

    mask_var_array = _check_mask(adata, _mask_arg(mask, mask_var, dim="var"), "var")
    mask_var_array = None if mask_var_array is None else np.asarray(mask_var_array, dtype=bool)

    adata.strings_to_categoricals()
    test_obj = _RankGenes(
        adata,
        groups,
        groupby,
        mask_var=mask_var_array,
        reference=reference,
        use_raw=use_raw,
        layer=layer,
        comp_pts=pts,
        skip_empty_groups=skip_empty_groups,
    )

    n_genes_user = n_genes
    if n_genes_user is None or n_genes_user > test_obj.X.shape[1]:
        n_genes_user = test_obj.X.shape[1]

    test_obj.compute_statistics(
        method,
        corr_method=corr_method,
        n_genes_user=n_genes_user,
        rankby_abs=rankby_abs,
        mean_in_log_space=mean_in_log_space,
        tie_correct=tie_correct,
        use_continuity=use_continuity,
        return_u_values=return_u_values,
        multi_gpu=multi_gpu,
        n_bins=n_bins,
        bin_range=bin_range,
        **kwds,
    )

    params = {
        "groupby": groupby,
        "reference": reference,
        "method": method,
        "use_raw": use_raw,
        "layer": layer,
        "corr_method": corr_method,
        "mean_in_log_space": mean_in_log_space,
    }
    if method == "wilcoxon":
        params["tie_correct"] = tie_correct
        params["return_u_values"] = return_u_values

    arrays = test_obj.stats_arrays or {}
    res: dict[str, Any] = {"params": params}
    if arrays and len(arrays.get("group_names", ())) > 0:
        res["names"] = _array_result_to_names(arrays)
        for col in ("scores", "logfoldchanges", "pvals", "pvals_adj"):
            if col in arrays:
                values = arrays[col]
                dtype = values.dtype
                res[col] = _array_result_to_records(arrays, col, dtype)

    groups_names = [str(name) for name in test_obj.groups_order]
    if test_obj.pts is not None:
        res["pts"] = pd.DataFrame(test_obj.pts.T, index=test_obj.var_names, columns=groups_names)
    if test_obj.pts_rest is not None:
        res["pts_rest"] = pd.DataFrame(test_obj.pts_rest.T, index=test_obj.var_names, columns=groups_names)
    if key_added is True:
        return res
    adata.uns[key_added] = res
    return None


@deprecated(Deprecation("0.14.1", "Use `rank_genes_groups(method='logreg')` instead."))
def rank_genes_groups_logreg(
    adata: AnnData,
    groupby: AdRef | str,
    *,
    groups: Literal["all"] | Iterable[str] = "all",
    reference: str = "rest",
    n_genes: int | None = None,
    key_added: str | None = None,
    use: LayerAcc | str | None = None,
    **kwds,
) -> dict[str, Any] | None:
    return rank_genes_groups(
        adata,
        groupby,
        groups=groups,
        reference=reference,
        n_genes=n_genes,
        key_added=key_added,
        method="logreg",
        use=use,
        **kwds,
    )

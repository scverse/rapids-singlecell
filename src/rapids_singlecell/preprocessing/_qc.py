from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, TypedDict

import cupy as cp
import pandas as pd
from cupyx.scipy import sparse
from scverse_misc import deprecated_arg

from rapids_singlecell._compat import DaskArray
from rapids_singlecell._settings import Default, resolve_default
from rapids_singlecell.get import _get_arr
from rapids_singlecell.get._out import DEPR_USE, _out_dests, _use_args, _write_dests
from rapids_singlecell.get._utils import LayerAcc

from ._utils import _as_float_counts, _check_gpu_X, _sum_dask_partials

if TYPE_CHECKING:
    from anndata import AnnData

    from rapids_singlecell._utils import ArrayTypesDask
    from rapids_singlecell.get._utils import MultiAcc


class QcMetricsResult(NamedTuple):
    """Outputs of :func:`~rapids_singlecell.pp.calculate_qc_metrics`."""

    obs: pd.DataFrame
    """Per-observation metrics."""
    var: pd.DataFrame
    """Per-variable metrics."""


class QcMetricsOut(TypedDict, total=False):
    """Where a mapping `out` of :func:`~rapids_singlecell.pp.calculate_qc_metrics` writes each output."""

    obs: MultiAcc | str
    var: MultiAcc | str


@deprecated_arg("layer", DEPR_USE)
def calculate_qc_metrics(
    adata: AnnData,
    *,
    expr_type: str = "counts",
    var_type: str = "genes",
    qc_vars: str | list = None,
    log1p: bool = True,
    use: LayerAcc | str | None = None,
    out: MultiAcc | str | QcMetricsOut | bool | Default = Default(("calculate_qc_metrics", "out")),
    # deprecated
    layer: str = None,
) -> QcMetricsResult | None:
    """Calculate basic quality-control metrics :cite:p:`McCarthy2017`.

    Calculates number of genes per cell (n_genes) and number of counts per cell (n_counts).
    Loosely based on calculate_qc_metrics from scanpy :cite:p:`Wolf2018`. Updates :attr:`~anndata.AnnData.obs` and :attr:`~anndata.AnnData.var`  with columns with qc data.

    Parameters
    ----------
        adata
            AnnData object
        expr_type
            Name of kind of values in X.
        var_type
            The kind of thing the variables are.
        qc_vars
            Keys for boolean columns of :attr:`~anndata.AnnData.var` which identify variables you could want to control for (e.g. Mito).
            Create these boolean columns before calculating QC metrics.
        log1p
            Set to `False` to skip computing `log1p` transformed annotations.
        use
            Which matrix to use for expression values, e.g. `A.X` or `A.layers['counts']`.
            Strings are resolved by :meth:`anndata.acc.AdAcc.resolve`, e.g. `'layers.counts'`.
        out
            Where to write the metrics.
            If `False`, they are written as columns of `.obs` and `.var` (see below).
            An accessor like `A.obsm['qc']` writes the metrics tables as whole DataFrames
            to `.obsm['qc']` and `.varm['qc']` instead.
            A mapping (:class:`~rapids_singlecell.pp.QcMetricsOut`) writes only the tables it names,
            e.g. `{'obs': A.obsm['qc']}`.
            If `True`, they are returned as a :class:`~rapids_singlecell.pp.QcMetricsResult`.
            Defaults to `True` if :attr:`rapids_singlecell.settings.preset` is `ScanpyV1`, else `False`.
        layer
            Input layer name, e.g. `layer='counts'` is equivalent to `use=A.layers['counts']`.

    Returns
    -------
        A :class:`~rapids_singlecell.pp.QcMetricsResult` if `out=True`, else `None`.

        With `out=False`, adds the following columns in :attr:`~anndata.AnnData.obs` :
            `total_{var_type}_by_{expr_type}`
                E.g. 'total_genes_by_counts'. Number of genes with positive counts in a cell.
            `total_{expr_type}`
                E.g. 'total_counts'. Total number of counts for a cell.
            for `qc_var` in `qc_vars`
                `total_{expr_type}_{qc_var}`
                    number of counts per qc_var (e.g total counts mitochondrial genes)
                `pct_{expr_type}_{qc_var}`
                    Proportion of counts of qc_var (percent of counts mitochondrial genes)

        adds the following columns in :attr:`~anndata.AnnData.var` :
            `total_{expr_type}`
                E.g. 'total_counts'. Sum of counts for a gene.
            `n_genes_by_{expr_type}`
                E.g. 'n_cells_by_counts'. Number of cells this expression is measured in.
            `mean_{expr_type}`
                E.g. "mean_counts". Mean expression over all cells.
            `pct_dropout_by_{expr_type}`
                E.g. 'pct_dropout_by_counts'. Percentage of cells this feature does not appear in.

    """
    X = _get_arr(adata, dim="obs", **_use_args(use, kinds=(LayerAcc,), layer=layer))

    _check_gpu_X(X, allow_dask=True)

    sums_cells, sums_genes, genes_per_cell, cells_per_gene = _basic_qc(X)
    # Build each frame once. The arrays returned by asnumpy already
    # own their host storage, so pandas can use them without copying.
    var = {}
    obs = {}
    var[f"n_cells_by_{expr_type}"] = cp.asnumpy(cells_per_gene)
    var[f"total_{expr_type}"] = cp.asnumpy(sums_genes)
    mean_array = sums_genes / adata.n_obs
    var[f"mean_{expr_type}"] = cp.asnumpy(mean_array)
    var[f"pct_dropout_by_{expr_type}"] = cp.asnumpy((1 - cells_per_gene / adata.n_obs) * 100)
    if log1p:
        var[f"log1p_total_{expr_type}"] = cp.asnumpy(cp.log1p(sums_genes))
        var[f"log1p_mean_{expr_type}"] = cp.asnumpy(cp.log1p(mean_array))
    obs[f"n_{var_type}_by_{expr_type}"] = cp.asnumpy(genes_per_cell)
    obs[f"total_{expr_type}"] = cp.asnumpy(sums_cells)
    if log1p:
        obs[f"log1p_n_{var_type}_by_{expr_type}"] = cp.asnumpy(cp.log1p(genes_per_cell))
        obs[f"log1p_total_{expr_type}"] = cp.asnumpy(cp.log1p(sums_cells))

    if qc_vars:
        if isinstance(qc_vars, str):
            qc_vars = [qc_vars]
        for qc_var in qc_vars:
            mask = cp.array(adata.var[qc_var], dtype=cp.bool_)
            sums_cells_sub = _geneset_qc(X, mask)

            obs[f"total_{expr_type}_{qc_var}"] = cp.asnumpy(sums_cells_sub)
            obs[f"pct_{expr_type}_{qc_var}"] = cp.asnumpy(sums_cells_sub / sums_cells * 100)
            if log1p:
                obs[f"log1p_total_{expr_type}_{qc_var}"] = cp.asnumpy(cp.log1p(sums_cells_sub))

    vals = QcMetricsResult(
        pd.DataFrame(obs, index=adata.obs_names, copy=False),
        pd.DataFrame(var, index=adata.var_names, copy=False),
    )
    out = resolve_default(out)
    if out is True:
        return vals
    if out is False:
        adata.obs[vals.obs.columns] = vals.obs
        adata.var[vals.var.columns] = vals.var
        return None
    _, dests = _out_dests(
        out,
        None,
        dests=lambda _: QcMetricsResult({"obsm": "qc"}, {"varm": "qc"}),
        kinds=QcMetricsResult({"obsm"}, {"varm"}),
    )
    _write_dests(adata, vals, dests)
    return None


def _basic_qc(
    X: ArrayTypesDask,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    X = _as_float_counts(X)
    if isinstance(X, DaskArray):
        return _basic_qc_dask(X)

    sums_cells = cp.zeros(X.shape[0], dtype=X.dtype)
    sums_genes = cp.zeros(X.shape[1], dtype=X.dtype)
    genes_per_cell = cp.zeros(X.shape[0], dtype=cp.int32)
    cells_per_gene = cp.zeros(X.shape[1], dtype=cp.int32)
    if 0 in X.shape:
        return sums_cells, sums_genes, genes_per_cell, cells_per_gene
    if sparse.issparse(X):
        from rapids_singlecell._cuda import _qc_cuda as _qc

        if sparse.isspmatrix_csr(X):
            sparse_qc = _qc.sparse_qc_csr
            is_csr = True
        elif sparse.isspmatrix_csc(X):
            sparse_qc = _qc.sparse_qc_csc
            is_csr = False
        else:
            raise ValueError("Please use a csr or csc matrix")

        sparse_qc(
            X.indptr,
            X.indices,
            X.data,
            sums_cells=sums_cells,
            sums_genes=sums_genes,
            cell_ex=genes_per_cell,
            gene_ex=cells_per_gene,
            **({"n_cells": X.shape[0]} if is_csr else {"n_genes": X.shape[1]}),
            stream=cp.cuda.get_current_stream().ptr,
        )
    else:
        from rapids_singlecell._cuda import _qc_cuda as _qc

        if not X.flags.c_contiguous:
            X = cp.asarray(X, order="C")
        _qc.sparse_qc_dense(
            X,
            sums_cells=sums_cells,
            sums_genes=sums_genes,
            cell_ex=genes_per_cell,
            gene_ex=cells_per_gene,
            n_cells=X.shape[0],
            n_genes=X.shape[1],
            stream=cp.cuda.get_current_stream().ptr,
        )
    return sums_cells, sums_genes, genes_per_cell, cells_per_gene


def _qc_block(X, axis, *, positive_only=False):
    """Compute total counts and detection counts along one axis of a block."""
    from rapids_singlecell._cuda import _qc_dask_cuda as _qcd

    length = X.shape[1 - axis]
    sums = cp.zeros(length, dtype=X.dtype)
    detected = cp.zeros(length, dtype=cp.int32)
    if 0 in X.shape:
        return sums, detected
    stream = cp.cuda.get_current_stream().ptr
    if sparse.issparse(X):
        # The CSR kernels reduce compressed segments or scatter by index.
        # The same buffers in CSC describe the opposite axis.
        segment_axis = 0 if sparse.isspmatrix_csc(X) else 1
        if axis == segment_axis:
            _qcd.sparse_qc_csr_cells(
                X.indptr,
                X.indices,
                X.data,
                sums_cells=sums,
                cell_ex=detected,
                n_cells=length,
                positive_only=positive_only,
                stream=stream,
            )
        else:
            _qcd.sparse_qc_csr_genes(
                X.indices,
                X.data,
                sums_genes=sums,
                gene_ex=detected,
                nnz=X.nnz,
                indptr=X.indptr if X.indptr.dtype == X.indices.dtype and X.indptr.flags.c_contiguous else None,
                positive_only=positive_only,
                stream=stream,
            )
    else:
        X = cp.asarray(X, order="C")
        if axis == 0:
            _qcd.sparse_qc_dense_genes(
                X,
                sums_genes=sums,
                gene_ex=detected,
                n_cells=X.shape[0],
                n_genes=X.shape[1],
                positive_only=positive_only,
                stream=stream,
            )
        else:
            _qcd.sparse_qc_dense_cells(
                X,
                sums_cells=sums,
                cell_ex=detected,
                n_cells=X.shape[0],
                n_genes=X.shape[1],
                positive_only=positive_only,
                stream=stream,
            )
    return sums, detected


def _filter_counts(X, axis, *, detected):
    X = _as_float_counts(X)
    dtype = cp.int32 if detected else X.dtype
    # Match the wide accumulation of full QC for totals split across chunks.
    accumulation = cp.float64 if isinstance(X, DaskArray) and X.numblocks[axis] > 1 and not detected else dtype

    def filter_block(block):
        values = _qc_block(block, axis, positive_only=detected)[int(detected)]
        return values[None, :].astype(accumulation, copy=False)

    if isinstance(X, DaskArray):
        counts = _sum_dask_partials(X, axis, filter_block, n_sums=1, dtype=accumulation)
        return counts[0].compute().astype(dtype, copy=False)
    return filter_block(X)[0]


def _basic_qc_dask(
    X: DaskArray,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    import dask

    def block_sums(block, axis):
        return cp.stack(_qc_block(block, axis), dtype=cp.float64)

    cells, genes = dask.compute(
        _sum_dask_partials(X, 1, block_sums, 1),
        _sum_dask_partials(X, 0, block_sums, 0),
    )
    return cells[0].astype(X.dtype), genes[0].astype(X.dtype), cells[1].astype(cp.int32), genes[1].astype(cp.int32)


def _geneset_qc(X: ArrayTypesDask, mask: cp.ndarray) -> cp.ndarray:
    X = _as_float_counts(X)
    if isinstance(X, DaskArray):
        return _geneset_qc_dask(X, mask)
    sums_cells_sub = cp.zeros(X.shape[0], dtype=X.dtype)
    if 0 in X.shape:
        return sums_cells_sub
    from rapids_singlecell._cuda import _qc_cuda as _qc

    if sparse.issparse(X):
        if sparse.isspmatrix_csr(X):
            _qc.sparse_qc_csr_sub(
                X.indptr,
                X.indices,
                X.data,
                sums_cells=sums_cells_sub,
                mask=mask,
                n_cells=X.shape[0],
                stream=cp.cuda.get_current_stream().ptr,
            )
        elif sparse.isspmatrix_csc(X):
            _qc.sparse_qc_csc_sub(
                X.indptr,
                X.indices,
                X.data,
                sums_cells=sums_cells_sub,
                mask=mask,
                n_genes=X.shape[1],
                stream=cp.cuda.get_current_stream().ptr,
            )
        else:
            raise ValueError("Please use a csr or csc matrix")
    else:
        if not X.flags.c_contiguous:
            X = cp.asarray(X, order="C")
        _qc.sparse_qc_dense_sub(
            X,
            sums_cells=sums_cells_sub,
            mask=mask,
            n_cells=X.shape[0],
            n_genes=X.shape[1],
            stream=cp.cuda.get_current_stream().ptr,
        )
    return sums_cells_sub


def _geneset_qc_dask(X: DaskArray, mask: cp.ndarray) -> cp.ndarray:
    import dask.array as da

    def block_sums(block, block_mask):
        return _geneset_qc(block, block_mask)[None, :]

    mask_blocks = da.from_array(mask, chunks=X.chunks[1])
    return _sum_dask_partials(X, 1, block_sums, mask_blocks, n_sums=1, dtype=X.dtype)[0].compute()

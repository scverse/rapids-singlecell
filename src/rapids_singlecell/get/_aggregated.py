from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal, Union, get_args

import cupy as cp
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from cupyx.scipy import sparse as cp_sparse
from scanpy._utils import _resolve_axis
from scverse_misc import deprecated_arg

from rapids_singlecell._compat import DaskArray, _meta_dense
from rapids_singlecell._cuda import _aggr_cuda
from rapids_singlecell._settings import Preset, settings
from rapids_singlecell.preprocessing._utils import _as_float_counts, _check_gpu_X, _sparse_reduction_arrays

from ._out import DEPR_USE
from ._utils import (
    AdRef,
    GraphAcc,
    Idx2D,
    LayerAcc,
    MultiAcc,
    _check_mask,
    _get_arr,
    _get_vec,
    _refs_dim,
    _require_anndata_acc,
    _resolve_matrix_acc,
    _resolve_ref,
    _to_numpy_1d,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    from numpy.typing import NDArray

Array = Union[cp.ndarray, cp_sparse.csc_matrix, cp_sparse.csr_matrix]  # noqa: UP007
AggType = Literal["count_nonzero", "mean", "sum", "var", "sq_sum"]
_ALL_FUNCS = frozenset(get_args(AggType))


def _planes_for_funcs(funcs):
    """Map requested metrics to the raw accumulator planes they require.

    Returns a ``(need_sum, need_count, need_sqsum)`` tuple. The ``sum`` plane
    backs ``sum``/``mean``/``var``, the ``count`` plane backs ``count_nonzero``,
    and the ``sqsum`` plane backs ``var``/``sq_sum``.
    """
    need_sum = not funcs.isdisjoint(("sum", "mean", "var"))
    need_count = "count_nonzero" in funcs
    need_sqsum = not funcs.isdisjoint(("var", "sq_sum"))
    return need_sum, need_count, need_sqsum


def _group_labels(columns):
    """Combine categorical codes in category order, keeping only observed combinations."""
    labels = {}
    codes = None
    for key, value in columns.items():
        label = pd.Categorical(value)
        seen = np.zeros(len(label.categories) + 1, dtype=bool)
        seen[label.codes] = True  # -1 indexes the extra slot for missing values.
        if not seen[:-1].all():
            label = label.remove_unused_categories()
        if len(columns) == 1:
            names = pd.Index([str(value) for value in label.categories])
            groups = pd.Categorical.from_codes(np.arange(len(names)), categories=label.categories)
            return pd.Categorical.from_codes(label.codes, categories=names), pd.DataFrame({key: groups}, index=names)
        labels[key] = label
        if codes is None:
            codes = label.codes
            continue

        # Each pair fits in int64 because both sets of codes index input rows.
        # Compress before adding the next key to avoid a full Cartesian product.
        pair = codes.astype(np.int64) * len(label.categories) + label.codes
        pair[(codes < 0) | (label.codes < 0)] = -1
        codes, observed = pd.factorize(pair, sort=True)
        if len(observed) and observed[0] == -1:
            codes -= 1

    # Any member gives the same labels. Discard the extra slot for code -1.
    rows = np.empty(int(codes.max(initial=-1)) + 2, dtype=np.intp)
    rows[codes] = np.arange(len(codes))
    groups = {
        key: pd.Categorical.from_codes(label.codes[rows[:-1]], categories=label.categories)
        for key, label in labels.items()
    }
    # Iterating a Categorical can widen nullable Float32 labels to Python floats.
    values = (group.categories.take(group.codes) for group in groups.values())
    names = pd.Index(
        ["_".join(map(str, group)) for group in zip(*values, strict=True)],
        dtype=str if all(len(group.categories) for group in groups.values()) else None,
    )
    return pd.Categorical.from_codes(codes, categories=names), pd.DataFrame(groups, index=names)


class Aggregate:
    """Functionality for generic grouping and aggregating.

    There is currently support for count_nonzero, sum, mean, and variance.

    Params
    ------
    groupby
        :class:`~pandas.Categorical` containing values for grouping by.
    data
        Data matrix for aggregation.
    mask
        Mask to be used for aggregation.
    """

    def __init__(
        self,
        groupby: pd.Categorical,
        data: Array,
        *,
        mask: NDArray[np.bool_] | None = None,
    ) -> None:
        codes = np.asarray(groupby.codes)
        selected = codes >= 0
        if mask is not None:
            selected &= np.asarray(mask)
        self.mask = None if selected.all() else selected
        self.groupby = cp.asarray(codes, dtype=cp.int32)
        # Only mean and variance require group sizes on the GPU.
        counts = np.bincount(codes if self.mask is None else codes[selected], minlength=len(groupby.categories))
        self.n_cells = counts.reshape(-1, 1)
        if data.dtype == np.bool_:
            if not sp.issparse(data):
                data = _as_float_counts(data, cp.float32)
        elif data.dtype.kind != "f":
            data = data.astype(cp.float32, copy=False)
        self.data = data

    groupby: cp.ndarray
    data: Array

    def _get_mask(self):
        if self.mask is not None:
            return cp.array(self.mask)
        else:
            return cp.ones(self.data.shape[0], dtype=bool)

    def _build_result(self, funcs, *, sums, counts, sq_sums, dof):
        """Compute the requested derived statistics from raw accumulators.

        Only the planes a metric depends on need to be provided: ``sum``/``mean``
        need ``sums``, ``var`` needs ``sums`` and ``sq_sums``, ``sq_sum`` needs
        ``sq_sums``, and ``count_nonzero`` needs ``counts``.
        """
        results = {}
        if "sum" in funcs:
            results["sum"] = sums
        if "sq_sum" in funcs:
            results["sq_sum"] = sq_sums
        if "count_nonzero" in funcs:
            results["count_nonzero"] = counts.astype(cp.int32)
        if "mean" in funcs or "var" in funcs:
            xp = np if isinstance(sums, np.ndarray) else cp
            n_cells = xp.asarray(self.n_cells, dtype=np.float64)
            means = sums / n_cells
            if "mean" in funcs:
                results["mean"] = means
            if "var" in funcs:
                var = sq_sums / n_cells - means**2
                var *= n_cells / (n_cells - dof)
                results["var"] = var
        return results

    def count_mean_var(self, funcs=None, *, dof: int = 1, split_every: int = 2):
        """Dispatch to the appropriate count_mean_var method based on data type.

        ``funcs`` is the set of requested metrics; only the accumulators those
        metrics need are allocated and computed. ``None`` computes everything.
        """
        funcs = _ALL_FUNCS if funcs is None else set(funcs)
        if isinstance(self.data, DaskArray):
            return self.count_mean_var_dask(funcs, dof=dof, split_every=split_every)
        elif cp_sparse.issparse(self.data):
            return self.count_mean_var_sparse(funcs, dof=dof)
        elif isinstance(self.data, np.ndarray) or sp.issparse(self.data):
            return self.count_mean_var_host(funcs, dof=dof)
        else:
            return self.count_mean_var_dense(funcs, dof=dof)

    def count_mean_var_host(self, funcs=None, *, dof: int = 1):
        """Aggregate in-memory host input (numpy / scipy sparse) on the GPU.

        Streams row/column blocks to the GPU without materializing the full matrix.
        """
        from rapids_singlecell._cuda import _rank_stream_cuda as _rss

        assert dof >= 0
        funcs = _ALL_FUNCS if funcs is None else set(funcs)
        need_sum, need_count, need_sqsum = _planes_for_funcs(funcs)
        n_groups, n_genes = self.n_cells.shape[0], self.data.shape[1]

        sums = cp.zeros((n_groups, n_genes), dtype=cp.float64) if need_sum else None
        counts = cp.zeros((n_groups, n_genes), dtype=cp.float64) if need_count else None
        sq_sums = cp.zeros((n_groups, n_genes), dtype=cp.float64) if need_sqsum else None
        kw = {}
        if sums is not None:
            kw["out_sum"] = sums
        if counts is not None:
            kw["out_count"] = counts
        if sq_sums is not None:
            kw["out_sqsum"] = sq_sums
        if self.mask is not None:
            kw["mask"] = cp.asarray(self.mask, dtype=bool)

        X = self.data
        if sp.issparse(X):
            if X.format not in {"csr", "csc"}:
                X = X.tocsr()
            data = X.data
            if data.dtype not in (np.float32, np.float64):
                data = data.astype(np.float32)
            launch = _rss.aggr_csr_host if X.format == "csr" else _rss.aggr_csc_host
            launch(
                data,
                X.indices,
                X.indptr,
                self.groupby,
                n_cells=X.shape[0],
                n_genes=n_genes,
                **kw,
            )
        else:
            if X.dtype not in (np.float32, np.float64):
                X = X.astype(np.float32)
            if not (X.flags.c_contiguous or X.flags.f_contiguous):
                X = np.ascontiguousarray(X)
            _rss.aggr_dense_host(X, self.groupby, **kw)
        return self._build_result(funcs, sums=sums, counts=counts, sq_sums=sq_sums, dof=dof)

    def count_mean_var_dask(self, funcs=None, *, dof: int = 1, split_every: int = 2, to_host: bool = False):
        """Calculate the sum, mean, and variance of the data matrix.

        It automatically detects sparse vs dense matrices and uses the appropriate
        CUDA kernel for aggregation. Only the accumulator planes the requested
        ``funcs`` need are allocated and reduced across blocks.
        """
        import dask.array as da

        assert dof >= 0
        funcs = _ALL_FUNCS if funcs is None else set(funcs)
        need_sum, need_count, need_sqsum = _planes_for_funcs(funcs)

        # Compact plane layout: only the requested accumulators, canonical order.
        plane_order = []
        if need_sum:
            plane_order.append("sum")
        if need_count:
            plane_order.append("count")
        if need_sqsum:
            plane_order.append("sqsum")
        n_planes = len(plane_order)
        i_sum = plane_order.index("sum") if need_sum else None
        i_count = plane_order.index("count") if need_count else None
        i_sqsum = plane_order.index("sqsum") if need_sqsum else None

        n_groups = self.n_cells.shape[0]

        def __aggregate_dask(X_part, mask_part, groupby_part):
            shape = (1, n_planes, n_groups, X_part.shape[1])
            if 0 in X_part.shape:
                return cp.zeros(shape, dtype=cp.float64)
            out = cp.empty(shape, dtype=cp.float64) if cp_sparse.issparse(X_part) else cp.zeros(shape, dtype=cp.float64)
            gb = groupby_part.ravel()
            mk = mask_part.ravel()
            out_sum = out[0, i_sum] if need_sum else None
            out_count = out[0, i_count] if need_count else None
            out_sqsum = out[0, i_sqsum] if need_sqsum else None

            if cp_sparse.issparse(X_part):
                _aggr_cuda.sparse_aggr(
                    *_sparse_reduction_arrays(X_part),
                    reset=True,
                    out_sum=out_sum,
                    out_count=out_count,
                    out_sqsum=out_sqsum,
                    cats=gb,
                    mask=mk,
                    n_cells=X_part.shape[0],
                    n_genes=X_part.shape[1],
                    is_csc=cp_sparse.isspmatrix_csc(X_part),
                    stream=cp.cuda.get_current_stream().ptr,
                )
            else:
                if not (X_part.flags.c_contiguous or X_part.flags.f_contiguous):
                    X_part = cp.ascontiguousarray(X_part)
                _aggr_cuda.dense_aggr(
                    X_part,
                    out_sum=out_sum,
                    out_count=out_count,
                    out_sqsum=out_sqsum,
                    cats=gb,
                    mask=mk,
                    n_cells=X_part.shape[0],
                    n_genes=X_part.shape[1],
                    is_fortran=X_part.flags.f_contiguous,
                    stream=cp.cuda.get_current_stream().ptr,
                )
            return out

        # Prepare Dask arrays
        mask = self._get_mask()
        mask_dask = da.from_array(mask, chunks=(self.data.chunks[0]), meta=_meta_dense(mask.dtype))
        groupby_dask = da.from_array(
            self.groupby,
            chunks=(self.data.chunks[0]),
            meta=_meta_dense(self.groupby.dtype),
        )

        # Apply aggregation across all blocks
        out = da.map_blocks(
            __aggregate_dask,
            self.data,
            mask_dask[..., None],
            groupby_dask[..., None],
            meta=cp.empty([], dtype=cp.float64),
            dtype=cp.float64,
            new_axis=(1, 2),
            chunks=(
                (1,) * self.data.numblocks[0],
                (n_planes,),
                (n_groups,),
                self.data.chunks[1],
            ),
        )

        # Compute final aggregated results
        out = out[0] if self.data.numblocks[0] == 1 else out.sum(axis=0, split_every=split_every)
        if to_host:
            out = out.map_blocks(cp.asnumpy, meta=np.empty((0, 0, 0), dtype=out.dtype))
        out = out.compute()
        sums = out[i_sum] if need_sum else None
        counts = out[i_count] if need_count else None
        sq_sums = out[i_sqsum] if need_sqsum else None
        return self._build_result(funcs, sums=sums, counts=counts, sq_sums=sq_sums, dof=dof)

    def count_mean_var_sparse(self, funcs=None, *, dof: int = 1):
        """Calculate the sum, mean, and variance of the sparse data matrix.

        It uses a custom cuda-kernel to perform the aggregation. Only the
        accumulator planes the requested ``funcs`` need are allocated.
        """
        assert dof >= 0
        funcs = _ALL_FUNCS if funcs is None else set(funcs)
        need_sum, need_count, need_sqsum = _planes_for_funcs(funcs)
        n_groups, n_genes = self.n_cells.shape[0], self.data.shape[1]

        sums = cp.empty((n_groups, n_genes), dtype=cp.float64) if need_sum else None
        counts = cp.empty((n_groups, n_genes), dtype=cp.float64) if need_count else None
        sq_sums = cp.empty((n_groups, n_genes), dtype=cp.float64) if need_sqsum else None
        mask = None if self.mask is None else cp.asarray(self.mask)

        _aggr_cuda.sparse_aggr(
            *_sparse_reduction_arrays(self.data),
            reset=True,
            out_sum=sums,
            out_count=counts,
            out_sqsum=sq_sums,
            cats=self.groupby,
            mask=mask,
            n_cells=self.data.shape[0],
            n_genes=n_genes,
            is_csc=self.data.format == "csc",
            stream=cp.cuda.get_current_stream().ptr,
        )
        return self._build_result(funcs, sums=sums, counts=counts, sq_sums=sq_sums, dof=dof)

    def count_mean_var_sparse_sparse(self, funcs, dof: int = 1):
        """Calculate the sum, mean, and variance of the sparse data matrix.

        It uses a custom cuda-kernel to perform the aggregation.
        """
        assert dof >= 0
        undefined_mean = "mean" in funcs and np.any(self.n_cells == 0)
        undefined_var = "var" in funcs and np.any(self.n_cells <= dof)
        if undefined_mean or undefined_var:
            warnings.warn(
                "Sparse output cannot represent undefined mean or variance values "
                "at implicit-zero entries. These entries remain zero; use "
                "`return_sparse=False` to represent them as NaN.",
                RuntimeWarning,
                stacklevel=3,
            )
        from ._kernels._aggr_elementwise import (
            _scatter_count_nonzero,
            _scatter_mean_var,
            _scatter_sum,
            _sum_duplicates_assign,
            _sum_duplicates_diff,
        )

        if self.data.format == "csc":
            self.data = self.data.tocsr()

        index_dtype = cp.result_type(self.data.indptr.dtype, self.data.indices.dtype)
        if index_dtype.itemsize < 8 and self.data.nnz > cp.iinfo(cp.int32).max:
            index_dtype = cp.dtype(cp.int64)

        src_row = cp.zeros(self.data.nnz, dtype=index_dtype)
        src_col = cp.zeros(self.data.nnz, dtype=index_dtype)
        src_data = cp.zeros(self.data.nnz, dtype=cp.float64)
        mask = self._get_mask()

        _aggr_cuda.csr_to_coo(
            self.data.indptr,
            self.data.indices,
            self.data.data,
            out_row=src_row,
            out_col=src_col,
            out_data=src_data,
            cats=self.groupby,
            mask=mask,
            n_cells=self.data.shape[0],
        )
        n_groups = self.n_cells.shape[0]
        fused_key = src_row.astype(cp.int64) * self.data.shape[1] + src_col
        order = cp.argsort(fused_key)

        src_row = src_row[order]
        src_col = src_col[order]
        src_data = src_data[order]

        diff = _sum_duplicates_diff(src_row, src_col, size=src_row.size)
        index = cp.cumsum(diff, dtype=index_dtype)
        nnz = int(index[-1].get())

        # calculate the rows and indices
        rows = cp.zeros(nnz + 1, dtype=index_dtype)
        indices = cp.zeros(nnz + 1, dtype=index_dtype)

        _sum_duplicates_assign(src_row, src_col, index, rows, indices)

        # Calculate the indptr using searchsorted to handle empty groups
        group_boundaries = cp.arange(n_groups + 1, dtype=index_dtype)
        indptr = cp.searchsorted(rows[: nnz + 1], group_boundaries).astype(index_dtype)
        indptr[-1] = nnz + 1

        # Calculate the the sparse matrices
        results = {}

        if "sum" in funcs:
            sums = cp.zeros(nnz + 1, dtype=cp.float64)
            _scatter_sum(src_data, index, sums)

            results["sum"] = cp_sparse.csr_matrix(
                (sums, indices, indptr),
                shape=(self.n_cells.shape[0], self.data.shape[1]),
            )
        if "sq_sum" in funcs:
            sq_sums = cp.zeros(nnz + 1, dtype=cp.float64)
            _scatter_sum(src_data * src_data, index, sq_sums)
            results["sq_sum"] = cp_sparse.csr_matrix(
                (sq_sums, indices, indptr),
                shape=(self.n_cells.shape[0], self.data.shape[1]),
            )
        if "var" in funcs or "mean" in funcs:
            means = cp.zeros(nnz + 1, dtype=cp.float64)
            var = cp.zeros(nnz + 1, dtype=cp.float64)
            _scatter_mean_var(src_data, index, means, var)
            n_cells = cp.asarray(self.n_cells, dtype=cp.float64)
            n_cells_sparse = n_cells[rows[: nnz + 1]].ravel()
            means /= n_cells_sparse
            var /= n_cells_sparse
            if "mean" in funcs:
                results["mean"] = cp_sparse.csr_matrix(
                    (means, indices, indptr),
                    shape=(self.n_cells.shape[0], self.data.shape[1]),
                )
            if "var" in funcs:
                var = cp_sparse.csr_matrix(
                    (var, indices, indptr),
                    shape=(self.n_cells.shape[0], self.data.shape[1]),
                )

                _aggr_cuda.sparse_var(
                    var.indptr,
                    var.indices,
                    var.data,
                    means=means,
                    n_cells=n_cells,
                    dof=int(dof),
                    n_groups=var.shape[0],
                    stream=cp.cuda.get_current_stream().ptr,
                )
                results["var"] = var
        if "count_nonzero" in funcs:
            counts = cp.zeros(nnz + 1, dtype=cp.float32)
            _scatter_count_nonzero(src_data, index, counts)
            results["count_nonzero"] = cp_sparse.csr_matrix(
                (counts, indices, indptr),
                shape=(self.n_cells.shape[0], self.data.shape[1]),
            )

        return results

    def count_mean_var_dense(self, funcs=None, *, dof: int = 1):
        """Calculate the sum, mean, and variance of the dense data matrix.

        It uses a custom cuda-kernel to perform the aggregation. Only the
        accumulator planes the requested ``funcs`` need are allocated.
        """
        assert dof >= 0
        funcs = _ALL_FUNCS if funcs is None else set(funcs)
        need_sum, need_count, need_sqsum = _planes_for_funcs(funcs)
        n_groups, n_genes = self.n_cells.shape[0], self.data.shape[1]

        sums = cp.zeros((n_groups, n_genes), dtype=cp.float64) if need_sum else None
        counts = cp.zeros((n_groups, n_genes), dtype=cp.float64) if need_count else None
        sq_sums = cp.zeros((n_groups, n_genes), dtype=cp.float64) if need_sqsum else None
        mask = self._get_mask()

        _aggr_cuda.dense_aggr(
            self.data,
            out_sum=sums,
            out_count=counts,
            out_sqsum=sq_sums,
            cats=self.groupby,
            mask=mask,
            n_cells=self.data.shape[0],
            n_genes=n_genes,
            is_fortran=self.data.flags.f_contiguous,
            stream=cp.cuda.get_current_stream().ptr,
        )
        return self._build_result(funcs, sums=sums, counts=counts, sq_sums=sq_sums, dof=dof)


def _normalize_by(
    by: str | Collection[str | AdRef[Idx2D | int, AnnData]] | AdRef,
    axis: Literal["obs", 0, "var", 1] | None,
    *,
    obsm: str | None,
    varm: str | None,
) -> tuple[list[str] | list[AdRef], Literal["obs", "var"]]:
    """Normalize grouping references and infer their aligned dimension."""
    by_list = [by] if isinstance(by, str | AdRef) else list(by)
    if not by_list:
        raise ValueError("`by` must contain at least one grouping reference.")
    resolved = _resolve_ref(by_list)

    if isinstance(resolved[0], AdRef):
        if axis is not None:
            raise TypeError("`axis` cannot be used when `by` is given as AdRef(s); the axis is inferred from `by`.")
        return resolved, _refs_dim(resolved)

    if axis is not None:
        dim = _resolve_axis(axis)[1]
    elif varm is not None:
        dim = "var"
    else:
        dim = "obs"
    return resolved, dim


@deprecated_arg("acc", DEPR_USE)
@deprecated_arg("layer", DEPR_USE)
@deprecated_arg("obsm", DEPR_USE)
@deprecated_arg("varm", DEPR_USE)
def aggregate(
    adata: AnnData,
    by: (str | Collection[str | AdRef[Idx2D | int, AnnData]] | AdRef[Idx2D | int, AnnData]),
    func: AggType | Iterable[AggType],
    *,
    use: LayerAcc | MultiAcc | GraphAcc | str | None = None,
    axis: Literal["obs", 0, "var", 1] | None = None,
    mask: NDArray[np.bool_] | AdRef[Idx2D | int, AnnData] | str | None = None,
    dof: int = 1,
    return_sparse: bool = False,
    # deprecated
    acc: LayerAcc | MultiAcc | GraphAcc | str | None = None,
    layer: str | None = None,
    obsm: str | None = None,
    varm: str | None = None,
    **kwargs,
) -> AnnData:
    """Aggregate data matrix based on some categorical grouping.

    This function is useful for pseudobulking as well as plotting.

    Aggregation to perform is specified by `func`, which can be a single metric or a
    list of metrics. Each metric is computed over the group and results in a new layer
    in the output `AnnData` object.

    If `use` is not passed, `X` will be used for aggregation data.
    If `func` only has length 1 or is just an `AggType`, then aggregation data is written to `X`.
    Otherwise, it is written to `layers` or `xxxm` as appropriate for the dimensions of the aggregation data.

    Parameters
    ----------
    adata
        :class:`~anndata.AnnData` to be aggregated.
    by
        References to the vectors to be grouped by. Bare strings retain the
        legacy column-name behavior; accessor strings such as ``"obs.group"``
        and :mod:`anndata.acc` references are also supported.
    func
        How to aggregate.
    use
        Accessor for the matrix to aggregate, such as ``A.X``,
        ``A.layers["counts"]``, ``A.obsm["pca"]``, or an observation/variable
        graph. Strings are resolved by :meth:`anndata.acc.AdAcc.resolve`, e.g. ``'layers.counts'``.
    axis
        Axis on which to find the grouping column. Inferred from ``by`` when
        accessor references are used.
    mask
        Boolean mask (or key to column containing mask) to apply along the axis.
    dof
        Degrees of freedom for variance. Defaults to 1.
    acc
        Former name of `use`.
    layer
        Key of the layer to aggregate, e.g. `layer='counts'` is `use=A.layers['counts']`.
    obsm
        Key of the observation matrix to aggregate, e.g. `obsm='pca'` is `use=A.obsm['pca']`.
    varm
        Key of the variable matrix to aggregate. For example, group `use=A.varm['PCs']` by `A.var['group']`.
    return_sparse
        Whether to return a sparse matrix. Only works for device-resident sparse
        input. In-memory host input is not streamed for sparse output; it is
        copied to the GPU first, so it must fit in GPU memory.

    Returns
    -------
    Aggregated :class:`~anndata.AnnData`.

    Examples
    --------
    Calculating mean expression and number of nonzero entries per cluster:

    >>> import scanpy as sc, pandas as pd
    >>> import rapids_singlecell as rsc
    >>> pbmc = sc.datasets.pbmc3k_processed().raw.to_adata()
    >>> rsc.get.anndata_to_GPU(pbmc)
    >>> pbmc.shape
    (2638, 13714)
    >>> aggregated = rsc.get.aggregate(pbmc, by="louvain", func=["mean", "count_nonzero"])
    >>> aggregated
    AnnData object with n_obs × n_vars = 8 × 13714
        obs: 'louvain'
        var: 'n_cells'
        layers: 'mean', 'count_nonzero'

    We can group over multiple columns:

    >>> pbmc.obs["percent_mito_binned"] = pd.cut(pbmc.obs["percent_mito"], bins=5)
    >>> rsc.get.aggregate(pbmc, by=["louvain", "percent_mito_binned"], func=["mean", "count_nonzero"])
    AnnData object with n_obs × n_vars = 40 × 13714
        obs: 'louvain', 'percent_mito_binned'
        var: 'n_cells'
        layers: 'mean', 'count_nonzero'

    Note that this filters out any combination of groups that wasn't present in the original data.
    """
    if axis is not None and settings.preset is Preset.ScanpyV2Preview:
        warnings.warn("`axis` is no longer necessary because it is inferred from `by`.", FutureWarning, stacklevel=2)
    if acc is not None:
        if use is not None:
            raise TypeError("Pass either `use` or `acc`, not both.")
        use = acc
    acc = use

    by_refs, axis_name = _normalize_by(by, axis, obsm=obsm, varm=varm)
    if isinstance(by_refs[0], AdRef) and acc is None:
        acc = _require_anndata_acc().X
    elif isinstance(acc, str):
        acc = _resolve_matrix_acc(acc)
    data = _get_arr(
        adata,
        acc,
        dim=axis_name,
        layer=layer,
        obsm=obsm,
        varm=varm,
    )
    data_columns = data.columns if isinstance(data, pd.DataFrame) else None
    if data_columns is not None:
        data = data.to_numpy()
    # In-memory host input streams to the GPU (no full copy); ``return_sparse``
    # still needs the device path, so copy that case to the GPU.
    is_host = isinstance(data, np.ndarray) or sp.issparse(data)
    if is_host and return_sparse:
        from ._anndata import X_to_GPU

        data = X_to_GPU(data)
        is_host = False
    if not is_host:
        _check_gpu_X(data, allow_dask=True)

    values = _get_vec(adata, by_refs, dim=axis_name)
    columns = {
        (ref if isinstance(ref, str) else ref.idx if isinstance(ref.idx, str) else str(ref)): _to_numpy_1d(value)
        for ref, value in zip(by_refs, values, strict=True)
    }
    mask = _check_mask(adata, mask, axis_name)
    if mask is not None:
        mask = np.asarray(_to_numpy_1d(mask))
    categorical, new_label_df = _group_labels(columns)
    groupby = Aggregate(groupby=categorical, data=data, mask=mask)
    # Scanpy 2 adds this metadata unconditionally. Keep the legacy preset's
    # result schema stable for existing rapids-singlecell callers.
    if settings.preset is Preset.ScanpyV2Preview:
        new_label_df["n_obs_aggregated"] = pd.Series(groupby.n_cells.ravel(), index=categorical.categories).reindex(
            new_label_df.index
        )

    funcs = set([func] if isinstance(func, str) else func)
    if unknown := funcs - set(get_args(AggType)):
        raise ValueError(f"func {unknown} is not one of {get_args(AggType)}")

    if return_sparse and cp_sparse.issparse(data):
        result = groupby.count_mean_var_sparse_sparse(funcs, dof)
    else:
        split_every = kwargs.pop("split_every", 2)
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments: {set(kwargs)}")
        result = groupby.count_mean_var(funcs, dof=dof, split_every=split_every)
    layers = {}

    if "sum" in funcs:
        layers["sum"] = result["sum"]
    if "mean" in funcs:
        layers["mean"] = result["mean"]
    if "count_nonzero" in funcs:
        layers["count_nonzero"] = result["count_nonzero"]
    if "var" in funcs:
        layers["var"] = result["var"]
    if "sq_sum" in funcs:
        layers["sq_sum"] = result["sq_sum"]

    if obsm is not None or varm is not None or isinstance(acc, MultiAcc):
        var = pd.DataFrame(
            index=(data_columns if data_columns is not None else pd.RangeIndex(data.shape[1]).astype(str))
        )
    elif isinstance(acc, GraphAcc):
        var = getattr(adata, axis_name)
    else:
        var = getattr(adata, "var" if axis_name == "obs" else "obs")

    result = AnnData(
        layers=layers,
        obs=new_label_df,
        var=var,
    )
    return result.T if axis_name == "var" else result

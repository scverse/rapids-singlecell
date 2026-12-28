from __future__ import annotations

import math
from collections.abc import Collection
from typing import TYPE_CHECKING, Literal, Union

import cupy as cp
import dask.array as da
import numpy as np
import pandas as pd
from cupyx.scipy import sparse
from pandas.api.types import CategoricalDtype
from scanpy._utils import view_to_actual
from scverse_misc import Deprecation, deprecated_arg

from rapids_singlecell._compat import DaskArray, _meta_dense
from rapids_singlecell.get import _get_arr, _get_vec
from rapids_singlecell.get._out import (
    DEPR_INPLACE,
    DEPR_USE,
    _legacy_out,
    _use_args,
    _write_out,
    deprecated_copy,
)
from rapids_singlecell.get._utils import AdRef, _to_numpy_1d

from ._utils import _check_gpu_X, _sparse_to_dense, _sum_dask_partials

if TYPE_CHECKING:
    from collections.abc import Sequence

    from anndata import AnnData

    from rapids_singlecell.get._utils import LayerAcc, MultiAcc


def _apply_cat_means(X: cp.ndarray, means: cp.ndarray, codes: cp.ndarray, *, fill_neg: bool) -> None:
    if X.shape[0] == 0 or X.shape[1] == 0:
        return
    from rapids_singlecell._cuda import _regress_out_cuda

    _regress_out_cuda.apply_cat_means(
        X,
        means,
        codes,
        fill_neg=fill_neg,
        stream=cp.cuda.get_current_stream().ptr,
    )


def _sparse_add_to_dense(X, out: cp.ndarray) -> None:
    if X.nnz == 0:
        return
    from rapids_singlecell._cuda import _regress_out_cuda

    _regress_out_cuda.sparse_add_to_dense(
        X.indptr,
        X.indices,
        X.data,
        out=out,
        is_csc=sparse.isspmatrix_csc(X),
        canonical=bool(X.has_canonical_format),
        stream=cp.cuda.get_current_stream().ptr,
    )


def _csc_qtx_float64(X_csc, Q_c: cp.ndarray) -> cp.ndarray:
    """Deterministic ``Q^T @ X_csc`` returning C-contiguous ``(r, n_genes)`` float64."""
    n_genes = X_csc.shape[1]
    r = Q_c.shape[1]
    out = cp.zeros((r, n_genes), dtype=cp.float64, order="C")
    if n_genes == 0 or r == 0 or X_csc.nnz == 0:
        return out
    from rapids_singlecell._cuda import _regress_out_cuda

    Q_contig = cp.ascontiguousarray(Q_c, dtype=X_csc.dtype)
    _regress_out_cuda.csc_qtx(
        X_csc.indptr,
        X_csc.indices,
        X_csc.data,
        Q_contig,
        out=out,
        stream=cp.cuda.get_current_stream().ptr,
    )
    return out


@deprecated_arg("layer", DEPR_USE)
@deprecated_arg("keys", Deprecation("0.19.0", "Use `covariates` instead."))
@deprecated_arg("inplace", DEPR_INPLACE)
@deprecated_copy
def regress_out(
    adata: AnnData,
    covariates: AdRef | str | Sequence[AdRef | str] | None = None,
    *,
    use: LayerAcc | MultiAcc | str | None = None,
    out: LayerAcc | MultiAcc | str | bool = False,
    batchsize: int | Literal["all"] | None = None,
    verbose: bool = False,
    # deprecated
    layer: str | None = None,
    inplace: bool = True,
    copy: bool = False,
    keys: str | Sequence[str] | None = None,
) -> Union[AnnData, cp.ndarray, None]:  # noqa: UP007
    """Use linear regression to adjust for the effects of unwanted noise and variation.

    Parameters
    ----------
        adata
            AnnData object

        covariates
            Observation annotation(s) to regress on, e.g. `A.obs['n_counts']`.
            Strings name `.obs` columns (resolved by :meth:`anndata.acc.AdAcc.resolve` with the
            `scanpy-v2-preview` preset). Supports both numerical and single categorical covariates.

        use
            Which matrix to regress, e.g. `A.X` or `A.layers['counts']`.
            Strings are resolved by :meth:`anndata.acc.AdAcc.resolve`, e.g. `'layers.counts'`.

        out
            Where to write the result, e.g. `A.layers['k']` (or `'layers.k'`).
            If `True`, the result is returned instead of written.
            If `False`, it is written to the place `use` reads from.

        batchsize
            Number of genes that should be processed together. \
            If `'all'` or `None`, all genes are processed together in-place. \
            Only used for continuous covariates.

        verbose
            Print debugging information
        layer
            Input layer name, e.g. `layer='counts'` is equivalent to `use=A.layers['counts']`.
        inplace
            If `False`, return the corrected matrix.
        copy
            If `True`, return a modified copy of the input :class:`~anndata.AnnData`.
        keys
            Names of the `.obs` columns to regress out, e.g. `keys=['n_counts']` selects
            `covariates=[A.obs['n_counts']]`.

    Returns
    -------
    The corrected matrix for `out=True` or `inplace=False`, a modified copy for `copy=True`,
    or `None` when writing in place.
    """
    if batchsize != "all" and type(batchsize) not in [int, type(None)]:
        raise ValueError("batchsize must be `int`, `None` or `'all'`")
    if isinstance(batchsize, int) and batchsize <= 0:
        raise ValueError("batchsize must be positive")

    if keys is not None:
        if covariates is not None:
            raise TypeError("Pass either `covariates` or `keys`, not both.")
        covariates = keys
    if covariates is None:
        raise TypeError("regress_out() missing required argument: 'covariates'")
    out = _legacy_out(out, "inplace", None if inplace else True)
    src = _use_args(use, layer=layer)
    view_to_actual(adata)

    X = _get_arr(adata, dim="obs", **src)

    _check_gpu_X(X, allow_dask=True, allow_dense_gene_chunks=True)

    if not sparse.issparse(X) and not isinstance(X, DaskArray) and out is not False:
        X = cp.array(X)

    if isinstance(covariates, AdRef | str) or not isinstance(covariates, Collection):
        covariates = [covariates]
    cov = pd.DataFrame(
        {str(c): _to_numpy_1d(_get_vec(adata, c, dim="obs")) for c in covariates},
        index=adata.obs_names,
    )

    if any(isinstance(dtype, CategoricalDtype) for dtype in cov.dtypes):
        if cov.shape[1] > 1:
            raise ValueError("Only a single categorical variable is supported for regress_out.")
        if isinstance(X, DaskArray):
            X = _regress_out_categorical_dask(X, cov.iloc[:, 0])
        else:
            X = _regress_out_categorical(X, cov.iloc[:, 0])
    else:
        if isinstance(X, DaskArray):
            X = _regress_out_continuous_dask(X, cov)
        else:
            X = _regress_out_continuous(X, cov, batchsize)

    return _write_out(adata, X, out=out, dest=src)


def _regress_out_categorical(X, categorical_series):
    """Regress out a categorical variable by subtracting group means."""
    codes = cp.asarray(categorical_series.cat.codes.to_numpy(), dtype=cp.int32)
    n_cats = len(categorical_series.cat.categories)
    counts = cp.bincount(codes, minlength=n_cats).reshape(-1, 1)

    if sparse.issparse(X):
        from rapids_singlecell._cuda import _aggr_cuda

        means = cp.zeros((n_cats, X.shape[1]), dtype=cp.float64)
        if X.nnz > 0:
            mask = cp.ones(X.shape[0], dtype=cp.bool_)
            _aggr_cuda.sparse_aggr(
                X.indptr,
                X.indices,
                X.data,
                out_sum=means,
                cats=codes,
                mask=mask,
                n_cells=X.shape[0],
                n_genes=X.shape[1],
                is_csc=sparse.isspmatrix_csc(X),
                stream=cp.cuda.get_current_stream().ptr,
            )
        means = cp.ascontiguousarray((means / counts).astype(X.dtype))
        out = cp.empty(X.shape, dtype=X.dtype, order="C")
        _apply_cat_means(out, means, codes, fill_neg=True)
        _sparse_add_to_dense(X, out)
        return out

    X = cp.ascontiguousarray(X)
    means = cp.zeros((n_cats, X.shape[1]), dtype=cp.float64)
    cp.add.at(means, codes, X)
    means = cp.ascontiguousarray((means / counts).astype(X.dtype))
    _apply_cat_means(X, means, codes, fill_neg=False)
    return X


def _prepare_orthonormal_basis(cov, *, n_obs: int) -> tuple[cp.ndarray, bool]:
    """Build an orthonormal basis ``Q`` for ``[1, *covariates]`` in float64.

    Fast path: compute the tiny ``(k, k)`` float64 Gram matrix ``R^T R`` and
    its eigendecomposition on CPU; when well-conditioned (``cond < 1e4``),
    ``Q = R @ (V * w^{-1/2})`` produces an exact orthonormal basis in a single
    cuBLAS GEMM (avoiding cuSOLVER ``geqrf``/``orgqr`` overhead).
    Ill-conditioned or rank-deficient covariates automatically fall back to
    reduced QR + ``(k, k)`` SVD so collinear/constant regressors retain full
    float64 precision.
    """
    dim_regressor = cov.shape[1] + 1
    regressors = cp.ones((n_obs, dim_regressor), dtype=cp.float64, order="F")
    for i, (_, col) in enumerate(cov.items()):
        regressors[:, i + 1] = cp.asarray(col, dtype=cp.float64).ravel()
    regressors[:, 1:] -= regressors[:, 1:].mean(axis=0)
    norms = cp.linalg.norm(regressors, axis=0)
    regressors /= cp.where(norms > 0, norms, 1.0)  # a constant covariate stays 0

    if n_obs >= dim_regressor:
        gram_cpu = cp.asnumpy(regressors.T @ regressors)
        eigvals, eigvecs = np.linalg.eigh(gram_cpu)
        max_ev = float(eigvals[-1]) if eigvals.size else 0.0
        # Well-conditioned fast path (cond(R) < 1e4 => eigval ratio > 1e-8)
        if max_ev > 0.0 and float(eigvals[0]) > 1e-8 * max_ev:
            inv_sqrt = cp.asarray(eigvecs * (1.0 / np.sqrt(eigvals)), dtype=cp.float64)
            return regressors @ inv_sqrt, False

    q, r_tri = cp.linalg.qr(regressors, mode="reduced")
    u_s, s, _ = np.linalg.svd(cp.asnumpy(r_tri), full_matrices=False)
    tol = max(n_obs, dim_regressor) * np.finfo(np.float64).eps * (float(s[0]) if s.size else 0.0)
    keep = s > tol
    is_singular = (not bool(np.all(keep))) or (n_obs < dim_regressor)
    if is_singular:
        q = q @ cp.asarray(u_s[:, keep], dtype=cp.float64)
    return q, is_singular


def _regress_out_continuous(X, cov, batchsize):
    """Regress out continuous variables using orthogonal projection."""
    q64, _ = _prepare_orthonormal_basis(cov, n_obs=X.shape[0])
    q = cp.ascontiguousarray(q64.astype(X.dtype, copy=False))

    if q.shape[1] == 0:
        return _sparse_to_dense(X, order="C") if sparse.issparse(X) else cp.ascontiguousarray(X)

    if sparse.isspmatrix_csc(X):
        # Deterministic 1-block-per-gene Q^T @ X on CSC directly, write -Q @ coeff
        # in a single write-only GEMM, then scatter-add sparse nonzeros onto it.
        coeff = cp.ascontiguousarray(_csc_qtx_float64(X, q).astype(X.dtype, copy=False))
        out = cp.empty(X.shape, dtype=X.dtype, order="C")
        cp.cublas.gemm("N", "N", q, coeff, alpha=-1, beta=0, out=out)
        _sparse_add_to_dense(X, out)
        return out

    if sparse.issparse(X):
        X = _sparse_to_dense(X, order="C")
    else:
        X = cp.ascontiguousarray(X)
    if batchsize is None or batchsize == "all":
        coeff = q.T @ X
        cp.cublas.gemm("N", "N", q, coeff, alpha=-1, beta=1, out=X)
    else:
        n_batches = math.ceil(X.shape[1] / batchsize)
        for batch in range(n_batches):
            start_idx = batch * batchsize
            stop_idx = min(start_idx + batchsize, X.shape[1])
            X_slice = X[:, start_idx:stop_idx]
            coeff_b = q.T @ X_slice
            X_slice -= q @ coeff_b

    return X


def _regress_out_categorical_dask(X, categorical_series):
    """Regress out a categorical variable from a dask array by subtracting group means."""
    codes_cp = cp.asarray(categorical_series.cat.codes.to_numpy(), dtype=cp.int32)
    n_cats = len(categorical_series.cat.categories)

    # Build a dask array of codes aligned with X's row chunks
    codes_dask = da.from_array(codes_cp, chunks=(X.chunks[0],))

    # Phase 1: Compute partial group sums per chunk (float64 matches non-dask path)
    def _partial_sums(X_part, codes_part):
        codes_part = cp.ascontiguousarray(codes_part.ravel(), dtype=cp.int32)
        partial = cp.zeros((n_cats, X_part.shape[1]), dtype=cp.float64)
        if sparse.issparse(X_part):
            if X_part.nnz > 0:
                from rapids_singlecell._cuda import _aggr_cuda

                mask = cp.ones(X_part.shape[0], dtype=cp.bool_)
                _aggr_cuda.sparse_aggr(
                    X_part.indptr,
                    X_part.indices,
                    X_part.data,
                    out_sum=partial,
                    cats=codes_part,
                    mask=mask,
                    n_cells=X_part.shape[0],
                    n_genes=X_part.shape[1],
                    is_csc=sparse.isspmatrix_csc(X_part),
                    stream=cp.cuda.get_current_stream().ptr,
                )
        else:
            cp.add.at(partial, codes_part, X_part)
        return partial

    sums = _sum_dask_partials(X, 0, _partial_sums, codes_dask[..., None], n_sums=n_cats)
    counts = cp.bincount(codes_cp, minlength=n_cats).reshape(-1, 1)
    if X.numblocks[0] == 1:
        means = (sums / counts).astype(X.dtype)
    else:
        # Finish the row reduction before revisiting its input chunks.
        means = da.from_array((sums.compute() / counts).astype(X.dtype), chunks=(-1, X.chunks[1]))

    # Phase 2: Subtract group means per chunk
    def _subtract_means(X_part, codes_part, means_part):
        codes_part = cp.ascontiguousarray(codes_part.ravel(), dtype=cp.int32)
        means_part = cp.ascontiguousarray(means_part)
        if sparse.issparse(X_part):
            out = cp.empty(X_part.shape, dtype=X_part.dtype, order="C")
            _apply_cat_means(out, means_part, codes_part, fill_neg=True)
            _sparse_add_to_dense(X_part, out)
            return out
        fitted = means_part[codes_part]
        return cp.subtract(X_part, fitted, out=fitted)

    return da.map_blocks(
        _subtract_means,
        X,
        codes_dask[..., None],
        means,
        chunks=X.chunks,
        dtype=X.dtype,
        meta=_meta_dense(X.dtype),
    )


def _regress_out_continuous_dask(X, cov):
    """Regress out continuous variables from a dask array using orthogonal projection."""
    q64, is_singular = _prepare_orthonormal_basis(cov, n_obs=X.shape[0])
    if is_singular:
        raise ValueError("The Gram matrix (R^T R) is singular. The regressor variables are linearly dependent.")

    q = cp.ascontiguousarray(q64.astype(X.dtype, copy=False))
    dim_q = q.shape[1]

    # Build a dask array of Q aligned with X's row chunks
    q_dask = da.from_array(q, chunks=(X.chunks[0], (dim_q,)))

    # Phase 1: Compute partial Q^T @ X per chunk deterministically,
    # widened to float64 so summing blocks is chunking-invariant.
    def _partial_qtx(X_part, Q_part):
        if sparse.isspmatrix_csc(X_part):
            return _csc_qtx_float64(X_part, Q_part)
        if sparse.issparse(X_part):
            X_part = _sparse_to_dense(X_part, order="C")
        return (Q_part.T @ X_part).astype(cp.float64)

    qtx = _sum_dask_partials(X, 0, _partial_qtx, q_dask, n_sums=dim_q)

    def _cast_coeff(part):
        return cp.ascontiguousarray(part.astype(X.dtype, copy=False))

    if X.numblocks[0] == 1:
        coeff = qtx.map_blocks(_cast_coeff, meta=_meta_dense(X.dtype))
    else:
        coeff = da.from_array(_cast_coeff(qtx.compute()), chunks=(-1, X.chunks[1]))

    # Phase 2: Subtract Q @ coeff per chunk
    def _subtract_fit(X_part, Q_part, coeff_part):
        if sparse.issparse(X_part):
            out = cp.empty(X_part.shape, dtype=X_part.dtype, order="C")
            cp.cublas.gemm("N", "N", Q_part, coeff_part, alpha=-1, beta=0, out=out)
            _sparse_add_to_dense(X_part, out)
            return out
        fitted = Q_part @ coeff_part
        return cp.subtract(X_part, fitted, out=fitted)

    return da.map_blocks(
        _subtract_fit,
        X,
        q_dask,
        coeff,
        chunks=X.chunks,
        dtype=X.dtype,
        meta=_meta_dense(X.dtype),
    )

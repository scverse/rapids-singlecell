from __future__ import annotations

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
from rapids_singlecell._cuda import _aggr_cuda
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


@deprecated_arg("layer", DEPR_USE)
@deprecated_arg("batchsize", Deprecation("0.19.0", "It is ignored: all genes are processed together."))
@deprecated_arg("keys", Deprecation("0.19.0", "Use `covariates` instead."))
@deprecated_arg("inplace", DEPR_INPLACE)
@deprecated_copy
def regress_out(
    adata: AnnData,
    covariates: AdRef | str | Sequence[AdRef | str] | None = None,
    *,
    use: LayerAcc | MultiAcc | str | None = None,
    out: LayerAcc | MultiAcc | str | bool = False,
    verbose: bool = False,
    # deprecated
    layer: str | None = None,
    inplace: bool = True,
    copy: bool = False,
    keys: str | Sequence[str] | None = None,
    batchsize: int | Literal["all"] | None = None,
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
            A C- or Fortran-contiguous dense matrix in memory is then overwritten,
            including any other reference to it. Noncontiguous matrices are copied.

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
        batchsize
            Ignored: all genes are processed together.

    Returns
    -------
    The corrected matrix for `out=True` or `inplace=False`, a modified copy for `copy=True`,
    or `None` when writing in place.
    """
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
    cov = pd.DataFrame({str(c): _to_numpy_1d(_get_vec(adata, c, dim="obs")) for c in covariates}, index=adata.obs_names)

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
            X = _regress_out_continuous(X, cov)

    return _write_out(adata, X, out=out, dest=src)


# Elements of the buffer that holds the fitted values of one block
_BLOCK_ELEMENTS = 2**22


def _group_sums(X, codes, n_cats):
    """Sum the rows of X per category in float64, without widening X itself."""
    sums = cp.zeros((n_cats, X.shape[1]), dtype=cp.float64)
    if 0 in X.shape:
        return sums
    if X.dtype not in (cp.float32, cp.float64):
        cp.add.at(sums, codes, _sparse_to_dense(X, order="C") if sparse.issparse(X) else X)
        return sums
    kwargs = {
        "out_sum": sums,
        "cats": codes,
        "mask": cp.ones(X.shape[0], dtype=cp.bool_),
        "n_cells": X.shape[0],
        "n_genes": X.shape[1],
        "stream": cp.cuda.get_current_stream().ptr,
    }
    if not sparse.issparse(X):
        _aggr_cuda.dense_aggr(X, is_fortran=not X.flags.c_contiguous, **kwargs)
    elif X.nnz > 0:
        _aggr_cuda.sparse_aggr(X.indptr, X.indices, X.data, is_csc=sparse.isspmatrix_csc(X), **kwargs)
    return sums


def _regress_out_categorical(X, categorical_series):
    """Regress out a categorical variable by subtracting group means."""
    if not sparse.issparse(X) and not (X.flags.c_contiguous or X.flags.f_contiguous):
        X = cp.ascontiguousarray(X)

    codes = cp.array(categorical_series.cat.codes.to_numpy(), dtype=cp.int32)
    n_cats = len(categorical_series.cat.categories)

    # Raises on missing labels (code -1), so it has to precede the kernels
    counts = cp.bincount(codes, minlength=n_cats).reshape(-1, 1)
    means = (_group_sums(X, codes, n_cats) / counts).astype(X.dtype)

    if sparse.isspmatrix_csc(X):
        # Gather by gene so the scatter follows contiguous columns of the result.
        fitted = cp.ascontiguousarray(-means.T)[:, codes].T
        return _sparse_to_dense(X, add_to=fitted)
    return _subtract_means(X, means, codes)


def _subtract_means(X, means, codes):
    """Subtract group means in place for dense X or into a new dense result for sparse X."""
    if sparse.issparse(X):
        # Implicit zeros become -mean. Scatter only the nonzeros into that
        # result, avoiding a second pass over the entire dense matrix.
        return _sparse_to_dense(X, add_to=(-means)[codes])

    c_order = X.flags.c_contiguous
    major = X if c_order else X.T
    if not c_order:
        means = cp.ascontiguousarray(means.T)
    n_major, n_minor = major.shape
    block = max(1, _BLOCK_ELEMENTS // max(1, n_minor))
    # One buffer for all blocks; means[codes] would be a second dense X
    fitted = cp.empty((min(block, n_major), n_minor), dtype=X.dtype)
    for start in range(0, n_major, block):
        part = major[start : start + block]
        buf = fitted[: part.shape[0]]
        if c_order:
            cp.take(means, codes[start : start + block], axis=0, out=buf)
        else:
            cp.take(means[start : start + block], codes, axis=1, out=buf)
        part -= buf
    return X


def _gram_matrix(regressors):
    # k gemv calls: cuBLAS is ~20x slower on the (k, n_obs) @ (n_obs, k) gemm
    return cp.stack([regressors.T @ col for col in regressors.T], axis=1)


def _prepare_regressors(cov, *, n_obs, dtype, order):
    """Build a well-conditioned design and its Gram matrix.

    Centring the columns and scaling them to unit length leaves the column
    space unchanged and avoids ill-conditioning due to different scales.
    Nearly collinear columns still need a decomposition of the design itself.
    """
    if n_obs == 0:
        raise ValueError("Continuous regression requires at least one observation.")

    dim_regressor = cov.shape[1] + 1
    regressors = cp.ones((n_obs, dim_regressor), dtype=cp.float64, order=order)
    for i, (_, col) in enumerate(cov.items()):
        regressors[:, i + 1] = cp.array(col).ravel()
    regressors[:, 1:] -= regressors[:, 1:].mean(axis=0)
    norms = cp.linalg.norm(regressors, axis=0)
    regressors /= cp.where(norms > 0, norms, 1.0)  # a constant covariate stays 0

    gram = _gram_matrix(regressors)
    host = cp.asnumpy(gram)
    if not np.isfinite(host).all():
        raise ValueError("The covariates must not contain NaN or infinite values.")

    # Forming the Gram matrix squares the condition number. Use its spectrum
    # only to select the solver, never to decide which directions to discard.
    eigenvalues = np.linalg.eigvalsh(host)
    if eigenvalues[0] <= np.sqrt(np.finfo(dtype).eps) * eigenvalues[-1]:
        # The small triangular factor has the design's singular values and
        # right singular vectors. Use lstsq's rank cutoff in float64.
        r = cp.linalg.qr(regressors, mode="r")
        _, s, vh = np.linalg.svd(cp.asnumpy(r), full_matrices=False)
        tol = max(regressors.shape) * np.finfo(np.float64).eps * s[0]
        rank = np.count_nonzero(s > tol)
        # Rotate the original columns to avoid amplifying row-wise errors in
        # the left singular vectors, then account for roundoff in the new Gram.
        regressors = regressors @ cp.asarray(vh[:rank].T)
        regressors /= cp.asarray(s[:rank])
        gram = _gram_matrix(regressors)
    return regressors.astype(dtype, order=order, copy=False), gram


def _can_project_csc(X):
    """Keep the sparse float64 product within the memory budget of one dense result."""
    if not sparse.isspmatrix_csc(X) or not X.has_canonical_format:
        return False
    if X.dtype == cp.float64:
        return True
    # CuPy copies the indices as well as the values when promoting X for the product.
    sparse_bytes = X.nnz * np.dtype(np.float64).itemsize + X.indices.nbytes + X.indptr.nbytes
    return sparse_bytes <= X.shape[0] * X.shape[1] * X.dtype.itemsize


def _regress_out_continuous(X, cov):
    """Regress out continuous variables using linear regression."""
    regressors, gram = _prepare_regressors(cov, n_obs=X.shape[0], dtype=X.dtype, order="F")

    if _can_project_csc(X):
        # X.T is a CSR view. Accumulate in float64 before allocating the dense result.
        rhs = (X.T @ regressors.astype(cp.float64, copy=False)).T
        coeff = cp.linalg.solve(gram, rhs).astype(X.dtype, copy=False)
        # cuBLAS writes the negative fit in column-major order, matching CSC.
        fitted = cp.cublas.gemm("N", "N", regressors, coeff, alpha=-1)
        return _sparse_to_dense(X, add_to=fitted)

    if sparse.issparse(X):
        X = _sparse_to_dense(X, order="C")
    elif not (X.flags.c_contiguous or X.flags.f_contiguous):
        X = cp.ascontiguousarray(X)
    coeff = cp.linalg.solve(gram, regressors.T @ X).astype(X.dtype, copy=False)
    # In place: regressors @ coeff would be a second dense X
    cp.cublas.gemm("N", "N", regressors, coeff, alpha=-1, beta=1, out=X)
    return X


def _dense_block(X_part, dtype):
    """Keep wider input blocks at their original precision until after subtraction."""
    dtype = np.promote_types(X_part.dtype, dtype)
    if sparse.issparse(X_part):
        return _sparse_to_dense(X_part, order="C").astype(dtype, copy=False)
    return cp.array(X_part, dtype=dtype, order="C")


def _regress_out_categorical_dask(X, categorical_series):
    """Regress out a categorical variable from a dask array by subtracting group means."""
    dtype = X.dtype
    codes_cp = cp.asarray(categorical_series.cat.codes.to_numpy(), dtype=cp.int32)
    n_cats = len(categorical_series.cat.categories)

    # Raises on missing labels (code -1), so it has to precede the kernels
    counts = cp.bincount(codes_cp, minlength=n_cats).reshape(-1, 1)

    # Build a dask array of codes aligned with X's row chunks
    codes_dask = da.from_array(codes_cp, chunks=(X.chunks[0],))

    # Phase 1: Compute partial group sums per chunk (float64 matches non-dask path)
    def _partial_sums(X_part, codes_part):
        if not sparse.issparse(X_part) and not (X_part.flags.c_contiguous or X_part.flags.f_contiguous):
            X_part = cp.ascontiguousarray(X_part)
        return _group_sums(X_part, cp.ascontiguousarray(codes_part.ravel()), n_cats)

    sums = _sum_dask_partials(X, 0, _partial_sums, codes_dask[..., None], n_sums=n_cats)
    if X.numblocks[0] == 1:
        means = sums / counts
    else:
        # Finish the row reduction before revisiting its input chunks.
        means = da.from_array(sums.compute() / counts, chunks=(-1, X.chunks[1]))

    # Phase 2: Subtract group means per chunk
    def _subtract_block(X_part, codes_part, means_part):
        work_dtype = np.promote_types(X_part.dtype, dtype)
        if sparse.issparse(X_part):
            X_part = X_part.astype(work_dtype, copy=False)
        else:
            X_part = cp.array(X_part, dtype=work_dtype, order="C")
        res = _subtract_means(X_part, means_part.astype(work_dtype, copy=False), codes_part.ravel())
        return res.astype(dtype, copy=False)

    return da.map_blocks(
        _subtract_block,
        X,
        codes_dask[..., None],
        means,
        chunks=X.chunks,
        dtype=X.dtype,
        meta=_meta_dense(X.dtype),
    )


def _regress_out_continuous_dask(X, cov):
    """Regress out continuous variables from a dask array using linear regression."""
    dim_regressor = cov.shape[1] + 1
    dtype = X.dtype

    # Build full regressors array on GPU (matching the non-dask path)
    regressors, gram = _prepare_regressors(cov, n_obs=X.shape[0], dtype=X.dtype, order="C")

    if regressors.shape[1] < dim_regressor:
        raise ValueError("The Gram matrix (R^T R) is singular. The regressor variables are linearly dependent.")

    # Build a dask array of regressors aligned with X's row chunks
    regressors_dask = da.from_array(regressors, chunks=(X.chunks[0], (dim_regressor,)))

    # Phase 1: Compute partial R^T @ X per chunk, widened so that summing the
    # blocks does not make the result depend on how X is chunked
    def _partial_rtx(X_part, R_part):
        if sparse.issparse(X_part):
            X_part = _sparse_to_dense(X_part, order="C")
        return (R_part.T @ X_part).astype(cp.float64)

    rtx = _sum_dask_partials(X, 0, _partial_rtx, regressors_dask, n_sums=dim_regressor)

    def solve(part):
        return cp.linalg.solve(gram, part)

    if X.numblocks[0] == 1:
        coeff = rtx.map_blocks(solve, meta=_meta_dense(cp.float64))
    else:
        coeff = da.from_array(solve(rtx.compute()), chunks=(-1, X.chunks[1]))

    # Phase 2: Subtract R @ coeff per chunk
    def _subtract_fit(X_part, R_part, coeff_part):
        # Subtract the fit directly in the working block before rounding the result.
        res = _dense_block(X_part, dtype)
        if res.size:
            R_part = R_part.astype(res.dtype, copy=False)
            coeff_part = coeff_part.astype(res.dtype, copy=False)
            cp.cublas.gemm("N", "N", R_part, coeff_part, alpha=-1, beta=1, out=res)
        return res.astype(dtype, copy=False)

    return da.map_blocks(
        _subtract_fit,
        X,
        regressors_dask,
        coeff,
        chunks=X.chunks,
        dtype=X.dtype,
        meta=_meta_dense(X.dtype),
    )

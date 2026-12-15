from __future__ import annotations

import cupy as cp
import dask
import numpy as np
from cupyx.scipy.sparse import csr_matrix

from rapids_singlecell._compat import (
    DaskArray,
    _meta_dense,
)
from rapids_singlecell._cuda import _spca_cuda as _spca
from rapids_singlecell.preprocessing._utils import _get_mean_var

from ._helper import _canonical_csr, _check_matrix_for_zero_genes, _compute_cov, _copy_gram, _csr_mean
from ._ordered import _gram_parameters, _ordered_gram
from ._tiled import _centered_covariance, _centered_tiles, _use_tensor_gram


def _eigenpairs(covariance, k, *, in_memory):
    p = covariance.shape[0]
    # Back-transforming only the leading vectors pays off for wide FP64
    # matrices with few PCs. Preserve the trace before the in-place solve.
    if in_memory and covariance.dtype == cp.float64 and 1024 <= p <= 8192 and 0 < k <= p // 8:
        diagonal = covariance.diagonal().copy()
        values = cp.empty(p, dtype=covariance.dtype)
        _spca.top_eigenpairs(
            covariance, values, k, cp.cuda.get_current_stream().ptr, cp.cuda.device.get_cusolver_handle()
        )
        return values[:k], covariance[:k][::-1].copy(order="C"), diagonal
    values, vectors = cp.linalg.eigh(covariance, UPLO="U")
    return values, vectors.T[::-1][:k].copy(order="C"), None


class CovariancePCA:
    def __init__(self, n_components: int | None, *, zero_center: bool = True) -> None:
        self.n_components = n_components
        self.zero_center = zero_center
        self._project_centered_tiles = False

    def fit_transform(self, x: cp.ndarray | csr_matrix | DaskArray):
        if isinstance(x, csr_matrix):
            x = _canonical_csr(x)
            if not self.zero_center or not x.shape[0]:
                _check_matrix_for_zero_genes(x)
        elif isinstance(x, cp.ndarray):
            if x.ndim != 2 or min(x.shape) < 2:
                raise ValueError("Dense PCA requires at least two rows and two features.")
            if self.n_components is not None and not 1 <= self.n_components <= x.shape[1]:
                raise ValueError("n_components must be between one and the number of features.")
            if x.dtype.kind not in "biuf":
                raise ValueError("Dense PCA requires real numeric input.")
            if x.dtype not in (cp.float32, cp.float64):
                x = x.astype(cp.float32)
        self._project_centered_tiles = False
        self.n_components_ = min(x.shape) if self.n_components is None else self.n_components
        shift = 0
        if isinstance(x, DaskArray):
            covariance, self.mean_ = _cov_dask(x, self.zero_center)
        elif isinstance(x, csr_matrix) and not self.zero_center:
            if x.shape[0] < 2:
                raise ValueError("Uncentered PCA requires at least two rows to compute explained variance.")
            self.mean_ = None
            params = _gram_parameters(x, uncentered=True)
            covariance = _ordered_gram(x, params=params)
            shift = params.shift
        else:
            covariance = self._covariance(x)

        values, self.components_, diagonal = _eigenpairs(
            covariance, self.n_components_, in_memory=not isinstance(x, DaskArray)
        )
        del covariance
        if isinstance(x, cp.ndarray):
            pivot = cp.abs(self.components_).argmax(axis=1)
            self.components_ *= cp.where(self.components_[cp.arange(len(pivot)), pivot] < 0, -1, 1)[:, None]
        scores = self._transform_dask(x) if isinstance(x, DaskArray) else self._transform_cupy(x)
        self.components_ = self.components_.get()
        # Covariance is positive semidefinite. Discard negative roundoff and
        # scale by a power of two so neither the sum nor the trace overflows.
        values = np.maximum(values.get()[::-1], 0)
        exponent = -np.frexp(values[0])[1]
        scaled = np.ldexp(values, exponent)
        total = scaled.sum()
        if diagonal is not None:
            # Roundoff can put the retained sum just above the trace.
            total = max(total, np.ldexp(diagonal.get(), exponent).sum())
        self.explained_variance_ = values[: self.n_components_]
        with np.errstate(invalid="ignore"):
            self.explained_variance_ratio_ = scaled[: self.n_components_] / total
        if not self.zero_center:
            # Undo any input scaling and normalize in one step after eigh.
            self.explained_variance_ = self.explained_variance_ * (4.0**shift / (x.shape[0] - 1))
        return scores

    def _covariance(self, x):
        n_rows, n_cols = x.shape
        sparse = isinstance(x, csr_matrix)
        if sparse:
            self.mean_ = _csr_mean(x)
            # A nonzero mean proves that the column has stored entries.
            # Check the indices only when a column is empty or sums to zero.
            if bool(cp.any(self.mean_ == 0)):
                _check_matrix_for_zero_genes(x)
            # Tensor Core tiles overtake CSR sooner on wide FP32 matrices.
            direct_limit = 0.4 * n_cols
            if _use_tensor_gram(x.dtype):
                direct_limit = min(direct_limit, max(160, 0.08 * n_cols))
            if x.nnz <= n_rows * direct_limit:
                gram = _ordered_gram(x, mean=self.mean_)
                if gram is not None:
                    mean = self.mean_.astype(x.dtype, copy=False)
                    return _compute_cov(gram, gram, mean)
        else:
            self.mean_ = x.mean(axis=0, dtype=cp.float64)
            if not cp.all(cp.isfinite(self.mean_)):
                raise ValueError("Dense PCA requires finite input.")
        self._project_centered_tiles = True
        return _centered_covariance(x, self.mean_, n_rows if sparse else n_rows - 1)

    def _transform_cupy(self, X):
        if X.shape[1] != self.components_.shape[1]:
            raise ValueError("PCA input and loadings have different numbers of features")
        if self._project_centered_tiles:
            scores = cp.empty((X.shape[0], len(self.components_)), dtype=X.dtype)
            for start, tile in _centered_tiles(X, self.mean_):
                cp.matmul(tile, self.components_.T, out=scores[start : start + len(tile)])
            return scores.get()
        dtype = cp.result_type(X.dtype, self.components_.dtype)
        weights = cp.ascontiguousarray(self.components_.T, dtype=dtype)
        pcs = weights.shape[1]
        offset = self.mean_.astype(dtype, copy=False) @ weights if self.zero_center else cp.zeros(pcs, dtype=dtype)
        scores = cp.empty((X.shape[0], pcs), dtype=dtype)
        _spca.pca_project_csr(
            X.indptr,
            X.indices,
            X.data.astype(dtype, copy=False),
            weights,
            offset,
            scores,
            cp.cuda.get_current_stream().ptr,
        )
        return scores.get()

    def _transform_dask(self, X: DaskArray) -> DaskArray:
        if self.zero_center:

            def _transform(X_part, mean_, components_):
                pre_mean = mean_ @ components_.T
                mean_impact = cp.ones((X_part.shape[0], 1), dtype=X_part.dtype) @ pre_mean.reshape(1, -1)
                X_transformed = X_part.dot(components_.T) - mean_impact
                return X_transformed
        else:

            def _transform(X_part, mean_, components_):
                X_transformed = X_part.dot(components_.T)
                return X_transformed

        X_pca = X.map_blocks(
            _transform,
            mean_=self.mean_,
            components_=self.components_,
            dtype=X.dtype,
            chunks=(X.chunks[0], self.n_components_),
            meta=_meta_dense(X.dtype),
        )

        return X_pca


def _cov_dask(x, zero_center):
    n_cols = x.shape[1]
    if isinstance(x._meta, csr_matrix):
        # Gram matrix for CSR matrix
        def __gram_block(x_part):
            gram_matrix = cp.zeros((n_cols, n_cols), dtype=x.dtype)

            _spca.gram_csr_upper(
                x_part.indptr,
                x_part.indices,
                x_part.data,
                nrows=x_part.shape[0],
                ncols=n_cols,
                out=gram_matrix,
                stream=cp.cuda.get_current_stream().ptr,
            )
            return gram_matrix[None, ...]  # need new axis for summing
    else:
        # Gram matrix for DaskArray of CuPy NDArray
        def __gram_block(x_part):
            gram_matrix = x_part.T.dot(x_part)
            return gram_matrix[None, ...]

    n_blocks = x.blocks.size
    gram_matrix = x.map_blocks(
        __gram_block,
        new_axis=(1,),
        chunks=((1,) * n_blocks, (x.shape[1],), (x.shape[1],)),
        meta=cp.array([]),
        dtype=x.dtype,
    ).sum(axis=0)
    if zero_center:
        mean, _ = _get_mean_var(x, axis=0)
        gram_matrix, mean = dask.compute(gram_matrix, mean)
        mean = mean.astype(x.dtype)
    else:
        gram_matrix, mean = gram_matrix.compute(), None
    if isinstance(x._meta, csr_matrix):
        gram_matrix = _copy_gram(gram_matrix, n_cols)
    if zero_center:
        gram_matrix *= 1 / x.shape[0]
        gram_matrix = _compute_cov(gram_matrix, gram_matrix, mean)
    return gram_matrix, mean

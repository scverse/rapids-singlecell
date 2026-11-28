# This file will be removed in Q3 2025 when in favor of the CUML implementation

from __future__ import annotations

from typing import Literal, Self, overload

import cupy as cp
import dask
import dask.array as da
from cupyx.scipy.sparse import csc_matrix, csr_matrix, spmatrix

from rapids_singlecell._compat import (
    DaskArray,
    _meta_dense,
)
from rapids_singlecell._cuda import _spca_cuda as _spca
from rapids_singlecell.preprocessing._utils import _canonicalize_sparse_block, _get_mean_var, _sum_dask_partials

from ._helper import _check_matrix_for_zero_genes, _compute_cov, _copy_gram


class PCA_sparse:
    def __init__(self, n_components: int | None, *, zero_center: bool = True) -> None:
        self.n_components = n_components
        self.zero_center = zero_center

    def fit(self, x: spmatrix | DaskArray) -> Self:
        if self.n_components is None:
            n_rows = x.shape[0]
            n_cols = x.shape[1]
            self.n_components_ = min(n_rows, n_cols)
        else:
            self.n_components_ = self.n_components
        if not isinstance(x, DaskArray):
            _check_matrix_for_zero_genes(x)
        self.n_samples_ = x.shape[0]
        self.n_features_in_ = x.shape[1] if x.ndim == 2 else 1
        self.dtype = x.dtype

        if self.zero_center:
            covariance, self.mean_ = _cov_sparse(x)
        else:
            # For truncated SVD (uncentered), operate on the Gram matrix (X^T X)
            # We don't subtract the mean in this path
            covariance = _cov_sparse(x, return_gram=True)
            self.mean_ = None

        self.explained_variance_, self.components_ = cp.linalg.eigh(covariance, UPLO="U")

        # NOTE: We reverse the eigen vector and eigen values here
        # because cupy provides them in ascending order. Make a copy otherwise
        # it is not C_CONTIGUOUS anymore and would error when converting to
        # CumlArray
        self.explained_variance_ = self.explained_variance_[::-1]

        self.components_ = cp.flip(self.components_, axis=1)

        self.components_ = self.components_.T[: self.n_components_, :]

        self.explained_variance_ratio_ = self.explained_variance_ / cp.sum(self.explained_variance_)

        self.explained_variance_ = self.explained_variance_[: self.n_components_]
        if not self.zero_center:
            # Gram eigenvalues are S**2; report S**2 / (n - 1) like PCA_sparse_svd
            self.explained_variance_ = self.explained_variance_ / (x.shape[0] - 1)

        self.explained_variance_ratio_ = self.explained_variance_ratio_[: self.n_components_]

        return self

    def transform(self, X: spmatrix | DaskArray) -> spmatrix | DaskArray:
        if isinstance(X, DaskArray):
            X_pca = self._transform_dask(X)
        else:
            X_pca = self._transform_cupy(X)

        self.components_ = self.components_.get()
        self.explained_variance_ = self.explained_variance_.get()
        self.explained_variance_ratio_ = self.explained_variance_ratio_.get()
        return X_pca

    def _transform_cupy(self, X: spmatrix) -> spmatrix:
        if self.zero_center:
            precomputed_mean_impact = self.mean_ @ self.components_.T
            mean_impact = cp.ones((X.shape[0], 1), dtype=cp.float32) @ precomputed_mean_impact.reshape(1, -1)
            X_transformed = X.dot(self.components_.T) - mean_impact
        else:
            # Uncentered projection for truncated SVD
            X_transformed = X.dot(self.components_.T)

        return X_transformed.get()

    def _transform_dask(self, X: DaskArray) -> DaskArray:
        def project(block, components):
            return (block @ components.T).T

        components = da.from_array(self.components_, chunks=(-1, X.chunks[1]))
        scores = _sum_dask_partials(X, 1, project, components, n_sums=components.shape[0], dtype=X.dtype).T
        if self.zero_center:
            scores -= self.mean_ @ self.components_.T
        return scores

    def fit_transform(self, X, y=None):
        if isinstance(X, DaskArray) and isinstance(X._meta, csc_matrix):
            # Sparse dot products sum duplicates in place on their operands.
            X = X.map_blocks(_canonicalize_sparse_block, meta=X._meta)
        return self.fit(X).transform(X)


@overload
def _cov_sparse(x: spmatrix | DaskArray, *, return_gram: Literal[False] = False) -> tuple[cp.ndarray, cp.ndarray]: ...
@overload
def _cov_sparse(x: spmatrix | DaskArray, *, return_gram: Literal[True]) -> cp.ndarray: ...


def _cov_sparse(x: spmatrix | DaskArray, *, return_gram: bool = False) -> cp.ndarray | tuple[cp.ndarray, cp.ndarray]:
    """Computes the mean and the covariance of matrix X of the form Cov(X, X) = E(XX) - E(X)E(X)

    This is a temporary fix for
    cuml issue #5475 and cupy issue #7699,
    where the operation `x.T.dot(x)` did not work for
    larger sparse matrices.

    Parameters
    ----------
    x : cupyx.scipy.sparse of size (m, n)
    return_gram : boolean (default = False)
        If True, gram matrix of the form (1 / n) * X.T.dot(X)
        will be returned.
        When True, a copy will be created
        to store the results of the covariance.
        When False, the local gram matrix result
        will be overwritten
    return_mean: boolean (default = False)
        If True, the Maximum Likelihood Estimate used to
        calculate the mean of X and X will be returned,
        of the form (1 / n) * mean(X) and (1 / n) * mean(X)

    Returns
    -------
    result : cov(X, X) when return_gram and return_mean are False
            cov(X, X), gram(X, X) when return_gram is True,
            return_mean is False
            cov(X, X), mean(X), mean(X) when return_gram is False,
            return_mean is True
            cov(X, X), gram(X, X), mean(X), mean(X)
            when return_gram is True and return_mean is True
    """
    gram_matrix = _create_gram_matrix(x)

    if return_gram:
        if isinstance(x, DaskArray):
            gram_matrix = gram_matrix.compute()
        if _check_csr_meta(x) or isinstance(x, csr_matrix):
            return _copy_gram(gram_matrix, x.shape[1])
        else:
            return gram_matrix
    else:
        mean_x, _ = _get_mean_var(x, axis=0)
        if isinstance(x, DaskArray):
            gram_matrix, mean_x = dask.compute(gram_matrix, mean_x)
        if _check_csr_meta(x) or isinstance(x, csr_matrix):
            gram_matrix = _copy_gram(gram_matrix, x.shape[1])

        mean_x = mean_x.astype(x.dtype)
        gram_matrix *= 1 / x.shape[0]

        cov_result = gram_matrix
        cov_result = _compute_cov(cov_result, gram_matrix, mean_x)
        return cov_result, mean_x


def _create_gram_matrix(x):
    if isinstance(x, csr_matrix):
        gram_matrix = cp.zeros((x.shape[1], x.shape[1]), dtype=x.data.dtype)
        _spca.gram_csr_upper(
            x.indptr,
            x.indices,
            x.data,
            nrows=x.shape[0],
            ncols=x.shape[1],
            out=gram_matrix,
            stream=cp.cuda.get_current_stream().ptr,
        )
    elif isinstance(x, DaskArray):
        if isinstance(x._meta, csr_matrix):
            # Row-chunked CSR uses the same upper-triangle kernel as eager CSR.
            def gram_block(block):
                return _create_gram_matrix(block)[None, :, :]

            partials = x.map_blocks(
                gram_block,
                new_axis=1,
                chunks=((1,) * x.numblocks[0], (x.shape[1],), (x.shape[1],)),
                meta=_meta_dense(x.dtype),
            )
        else:
            # A pair of gene chunks contributes one tile of the Gram matrix.
            def gram_tile(left, right):
                gram = left.T @ right
                if isinstance(gram, spmatrix):
                    gram = gram.toarray(order="C")
                return gram[None, :, :]

            partials = da.blockwise(
                gram_tile,
                "ijk",
                x,
                "ij",
                x,
                "ik",
                adjust_chunks={"i": 1},
                meta=_meta_dense(x.dtype),
            )
        gram_matrix = partials.sum(axis=0) if x.numblocks[0] > 1 else partials[0, :, :]
    else:
        raise ValueError(f"Unsupported matrix type: {type(x)}")
    return gram_matrix


def _check_csr_meta(x):
    # Check if the meta of the DaskArray is a CSR matrix
    if isinstance(x, DaskArray):
        return isinstance(x._meta, csr_matrix)
    else:
        return False

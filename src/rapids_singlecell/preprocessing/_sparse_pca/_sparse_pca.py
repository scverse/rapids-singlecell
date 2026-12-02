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
from rapids_singlecell.preprocessing._utils import _canonicalize_sparse_block, _get_mean_var

from ._helper import _check_matrix_for_zero_genes, _compute_cov, _copy_gram

_BAND_MEMORY_FRACTION = 0.60  # as for the gene windows of binned Wilcoxon
_BAND_COPIES = 5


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
        @dask.delayed
        def project(scores, block, components):
            part = block @ components.T
            return part if scores is None else cp.add(scores, part, out=part)

        # Each row block adds its gene chunks to a running sum, one chunk at a time.
        # A tree reduction would hold a score array per chunk, and array operations would fuse into one task.
        stops = cp.cumsum(cp.asarray(X.chunks[1])).tolist()
        # One graph entry per gene chunk, shared by all row blocks.
        loadings = [dask.delayed(self.components_[:, lo:hi]) for lo, hi in zip([0, *stops], stops, strict=False)]
        rows = []
        for n_rows, blocks in zip(X.chunks[0], X.to_delayed(), strict=True):
            scores = None
            for block, components in zip(blocks, loadings, strict=True):
                scores = project(scores, block, components)
            rows.append(da.from_delayed(scores, (n_rows, self.n_components_), meta=_meta_dense(X.dtype)))
        scores = da.concatenate(rows)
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
    gram_matrix = mean_x = None
    if isinstance(x, DaskArray):
        if x.numblocks[1] > 1:
            gram_matrix, mean_x = _gram_by_row_bands(x, need_mean=not return_gram)
        if gram_matrix is None:
            if mean_x is None and not return_gram:
                mean_x = _get_mean_var(_row_bands(x), axis=0)[0]
            gram_matrix, mean_x = dask.compute(_create_gram_matrix(_row_bands(x)), mean_x)
    else:
        gram_matrix = _create_gram_matrix(x)
        if not return_gram:
            mean_x = _get_mean_var(x, axis=0)[0]
    if _check_sparse_meta(x) or isinstance(x, csr_matrix):
        gram_matrix = _copy_gram(gram_matrix, x.shape[1])

    if return_gram:
        return gram_matrix
    else:
        mean_x = mean_x.astype(x.dtype)
        gram_matrix *= 1 / x.shape[0]

        cov_result = gram_matrix
        cov_result = _compute_cov(cov_result, gram_matrix, mean_x)
        return cov_result, mean_x


def _row_bands(x):
    """One block per row band, so bands stream. Dask's peer-to-peer shuffle assumes dense blocks."""
    return x.rechunk({1: -1}, method="tasks") if x.numblocks[1] > 1 else x


def _gram_by_row_bands(x, *, need_mean):
    """Gram matrix of gene chunks, one pass per row band that fits in GPU memory.

    Every pair of gene chunks has to meet, so a single pass would hold the whole matrix.
    The first pass counts the stored values (and takes the mean). Returns no Gram matrix when one band is enough.
    """
    sparse = isinstance(x._meta, spmatrix)
    n_genes = x.shape[1]

    def stored(block):
        return cp.full((1, 1), block.nnz if sparse else block.size, dtype=cp.int64)

    counts = x.map_blocks(stored, chunks=((1,), (1,) * x.numblocks[1]), meta=_meta_dense(cp.int64))
    mean = _get_mean_var(x, axis=0)[0] if need_mean else None
    total, largest, mean = dask.compute(counts.sum(), counts.max(), mean)

    value_bytes = x.dtype.itemsize + 4 * sparse
    # A source chunk and its slice, the band's Gram matrix and the running sum stay resident next to a band.
    fixed = 2 * int(largest) * value_bytes + 2 * n_genes * n_genes * x.dtype.itemsize
    usable = int(cp.cuda.runtime.memGetInfo()[0] * _BAND_MEMORY_FRACTION) - fixed
    # A band is held as its sliced pieces, the joined block and, for CSC, a CSR copy with its temporaries.
    # A gene chunk has to fit anyway, so the copies of a band never need to be smaller than the average chunk.
    most = min(_BAND_COPIES * x.numblocks[1], x.shape[0])
    n_bands = min(most, -(-_BAND_COPIES * int(total) * value_bytes // max(usable, 1)))
    if n_bands <= 1:
        return None, mean
    gram = cp.zeros((n_genes, n_genes), dtype=x.dtype)
    bounds = [x.shape[0] * i // n_bands for i in range(n_bands + 1)]
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        gram += _create_gram_matrix(_row_bands(x[lo:hi])).compute()
    return gram, mean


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

        def gram_block(block):
            if isinstance(block, csc_matrix):
                block = block.tocsr()
            gram = _create_gram_matrix(block) if isinstance(block, csr_matrix) else block.T @ block
            return gram[None, :, :]

        partials = x.map_blocks(
            gram_block,
            new_axis=1,
            chunks=((1,) * x.numblocks[0], (x.shape[1],), (x.shape[1],)),
            meta=_meta_dense(x.dtype),
        )
        gram_matrix = partials.sum(axis=0) if x.numblocks[0] > 1 else partials[0, :, :]
    else:
        raise ValueError(f"Unsupported matrix type: {type(x)}")
    return gram_matrix


def _check_sparse_meta(x):
    # Sparse blocks fill only the upper triangle of the Gram matrix
    if isinstance(x, DaskArray):
        return isinstance(x._meta, csr_matrix | csc_matrix)
    else:
        return False

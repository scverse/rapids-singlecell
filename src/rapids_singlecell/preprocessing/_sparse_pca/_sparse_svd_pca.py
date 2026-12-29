"""
PCA for sparse matrices using SVD solvers.

Provides a unified interface for GPU-accelerated sparse PCA using
Lanczos bidiagonalization or randomized SVD.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import cupy as cp
import numpy as np
from cupyx.scipy.sparse import issparse

from rapids_singlecell._utils._random import _LegacyRng

from ._block_lanczos import randomized_svd
from ._csr_adjoint import _CSRAdjoint
from ._csr_canonical import _compact_csr, _CompactCSR, _ignore_oom, _prepare_svd_csr, _use_tile_bounds
from ._operators import _centered_dot, _sum_squares, mean_centered_operator
from ._svd_lanczos import _LARGE_MATRIX_ROWS, _BlockNotConverged, lanczos_svd

if TYPE_CHECKING:
    from typing import Self

    from cupyx.scipy.sparse import spmatrix

    from rapids_singlecell._utils._random import RNGLike, SeedLike

SVDSolver = Literal["lanczos", "randomized"]

_explained_variance = cp.ElementwiseKernel(
    "T singular, int64 dof, float64 factor, float64 total_variance",
    "T variance, R ratio",
    """
    const double scaled = double(singular) / dof;
    variance = scaled * double(singular);
    ratio = (scaled * factor) * double(singular) / total_variance;
    """,
    "svd_explained_variance",
)


class PCA_sparse_svd:
    """
    PCA for sparse matrices using SVD solvers.

    Unified interface for GPU-accelerated sparse PCA with multiple SVD backends.

    Parameters
    ----------
    n_components
        Number of principal components to compute.
    svd_solver
        SVD algorithm to use:

        - ``'lanczos'``: Lanczos bidiagonalization with implicit restarts.
          Most accurate, best when high precision is needed.
        - ``'randomized'``: Randomized SVD with GPU-optimized CholeskyQR2
          orthogonalization (Tomás et al. 2024). Fast approximate method.

    zero_center
        If True, compute standard PCA (mean-centered).
        If False, compute truncated SVD (uncentered).
    n_oversamples
        Extra random vectors for randomized method.
        Higher values improve accuracy. Default is 10.
    n_iter
        Number of power iterations for randomized SVD. Higher values improve
        accuracy for matrices with slowly decaying singular values. Default is 2.
    rng
        Random seed or :class:`~numpy.random.Generator` for reproducibility.
    """

    def __init__(
        self,
        n_components: int | None,
        *,
        svd_solver: SVDSolver = "lanczos",
        zero_center: bool = True,
        n_oversamples: int = 10,
        n_iter: int | None = None,
        rng: SeedLike | RNGLike | None = None,
    ) -> None:
        self.n_components = n_components
        self.svd_solver = svd_solver
        self.zero_center = zero_center
        self.n_oversamples = n_oversamples
        self.n_iter = n_iter
        self.rng = rng

    def fit(self, X: spmatrix) -> Self:
        """
        Fit the PCA model.

        Parameters
        ----------
        X
            Sparse matrix of shape (n_samples, n_features).

        Returns
        -------
        self
        """
        self._fit(X)
        return self

    def _fit(self, X, *, return_scores=False):
        from ._helper import _check_matrix_for_zero_genes

        k = min(X.shape) if self.n_components is None else self.n_components
        prepared, rows_reversed = _prepare_svd_csr(X)
        # Centering already counts stored entries, including explicit zeros.
        if not self.zero_center or not prepared.shape[0]:
            _check_matrix_for_zero_genes(prepared)
        rng = np.random.default_rng(self.rng)
        block = self._use_block_products(prepared, k)
        if block and self.svd_solver == "randomized":
            # Wide randomized products already run without an optional index.
            return self._fit_prepared(_CSRAdjoint(prepared), rows_reversed, rng, k, return_scores=return_scores)

        state = rng.state.get_state(legacy=False) if isinstance(rng, _LegacyRng) else rng.bit_generator.state

        def restore_rng():
            if isinstance(rng, _LegacyRng):
                rng.state.set_state(state)
            else:
                rng.bit_generator.state = state

        adjoint = None
        extra_workspace = block

        def can_retry():
            # Index construction can decline an input or run out of memory
            # itself. Only retry if the second attempt can use less space.
            return extra_workspace or (adjoint is not None and adjoint.has_optional_index)

        with _ignore_oom(when=can_retry):
            if block:
                try:
                    return self._fit_prepared(
                        _CSRAdjoint(prepared), rows_reversed, rng, k, return_scores=return_scores, block=True
                    )
                except _BlockNotConverged:
                    # Retry the same seed on the compact scalar path.
                    restore_rng()
            original = prepared
            prepared = _compact_csr(original)
            extra_workspace = prepared is not original
            del original
            adjoint = _CSRAdjoint(prepared)
            return self._fit_prepared(adjoint, rows_reversed, rng, k, return_scores=return_scores)

        # Release the optional buffers and any sorted copy before retrying.
        adjoint = None
        del prepared
        restore_rng()
        prepared, rows_reversed = _prepare_svd_csr(X)
        adjoint = _CSRAdjoint(prepared, use_index=False)
        return self._fit_prepared(adjoint, rows_reversed, rng, k, return_scores=return_scores)

    def _use_block_products(self, X, k):
        # Wide products share each existing CSR index across a warp. Keep
        # only the adjoint's small table of row offsets for these products.
        nrows = X.shape[0]
        if not _use_tile_bounds(X):
            return False
        # Wide randomized products never use the scalar kernel's byte IDs.
        if self.svd_solver == "randomized":
            return X.dtype.kind == "f" and k + self.n_oversamples >= 24
        if nrows < _LARGE_MATRIX_ROWS:
            return False
        # Amortize the initial basis allocation over long rows,
        # including SciPy inputs uploaded with compact feature IDs.
        return self.svd_solver == "lanczos" and X.dtype == cp.float32 and 32 <= k <= 64 and X.nnz >= 1024 * nrows

    def _fit_prepared(self, adjoint, rows_reversed, rng, k, *, return_scores, block=False):
        X = adjoint.X
        precise_center = None
        # Normalize before summing so a finite variance can survive an overflowing sum of squares.
        dof = X.shape[0] - 1
        scale = 1.0 / dof if dof else float("nan")

        def stats(scale):
            if not self.zero_center:
                return None, _sum_squares(X.data[::-1] if rows_reversed else X.data, scale)
            if X.dtype.kind == "c":
                raise TypeError("Centered sparse PCA requires real-valued input.")
            reference_row = X.shape[0] - 1 if rows_reversed else 0
            return adjoint.centered_stats(scale=scale, reference_row=reference_row, check_genes=True)

        factor = 1.0
        mean, total_variance = stats(scale)
        # When individual contributions can underflow, rescale both energies
        # by the same power of two before forming their ratio.
        if X.data.real.dtype == cp.float64 and total_variance < np.finfo(float).tiny * X.nnz:
            factor = 2.0**1023
            mean, total_variance = stats(scale * factor)
        if mean is not None:
            mean = mean.astype(X.dtype, copy=False)
            precise_center = adjoint.precise_center

        # Directly centered columns do not participate in the rank-one
        # subtraction. A large constant column must not inflate its noise estimate.
        offset = mean
        fit_center = None
        if precise_center is not None:
            fit_center = adjoint.fit_center
            offset = mean.copy()
            offset[precise_center[0]] = 0
        X_op = mean_centered_operator(
            X,
            offset,
            adjoint=adjoint,
            precise_center=fit_center,
            training_center=precise_center,
            rows_reversed=rows_reversed,
        )
        left, S, Vt = self._run_svd(X_op, rng, k, block=block, mean=offset)
        variance = cp.empty_like(S)
        ratio = cp.empty_like(S, dtype=cp.float64 if self.zero_center else S.dtype)
        _explained_variance(S, dof, factor, total_variance, variance, ratio)
        scores = None
        if return_scores:
            # Lanczos refinement already computed the projected scores.
            scores = left if self.svd_solver == "lanczos" else X_op.dot(Vt.T.conj())

        # A failed refit must leave the previous model intact.
        self.n_components_ = k
        self.n_samples_, self.n_features_in_ = X.shape
        self.dtype = X.dtype
        self.mean_ = mean
        self._precise_center = precise_center
        self.components_ = Vt
        self.explained_variance_ = variance
        self.explained_variance_ratio_ = ratio
        return scores

    def _run_svd(self, X_op, rng, k, *, block, mean):
        """Run the selected SVD solver."""
        if self.svd_solver == "lanczos":
            return lanczos_svd(
                X_op,
                k=k,
                rng=rng,
                _return_scores=True,
                _block=block,
                _mean=mean,
            )
        elif self.svd_solver == "randomized":
            n_iter = self.n_iter if self.n_iter is not None else 2
            return randomized_svd(
                X_op,
                k=k,
                n_oversamples=self.n_oversamples,
                n_iter=n_iter,
                rng=rng,
                _return_left=False,
            )
        else:
            raise ValueError(f"Unknown svd_solver '{self.svd_solver}'. Must be one of: 'lanczos', 'randomized'")

    def transform(self, X: spmatrix | cp.ndarray | np.ndarray) -> cp.ndarray:
        """
        Apply dimensionality reduction to X.

        Parameters
        ----------
        X
            Sparse or dense matrix of shape (n_samples, n_features), or one dense feature vector.

        Returns
        -------
        X_new
            Transformed data of shape (n_samples, n_components), or one vector of scores.
        """
        if issparse(X) or isinstance(X, _CompactCSR):
            X, rows_reversed = _prepare_svd_csr(X)
        else:
            X, rows_reversed = cp.asarray(X), False
        if X.ndim == 1:
            return self.transform(X[None, :])[0]
        V = self.components_.T.conj()
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("dimension mismatch")
        # Precision is part of the fitted map and must be independent of batch composition.
        precise_center = getattr(self, "_precise_center", None)
        return _centered_dot(X, V, self.mean_, precise_center, rows_reversed=rows_reversed)

    def fit_transform(self, X: spmatrix, y=None) -> cp.ndarray:
        """Fit the model and apply dimensionality reduction."""
        return self._fit(X, return_scores=True)

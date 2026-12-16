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
from ._csr_canonical import _compact_csr, _prepare_svd_csr, _use_tile_bounds
from ._operators import _centered_dot, _sum_squares, _transform_center, mean_centered_operator
from ._svd_lanczos import _LARGE_MATRIX_ROWS, lanczos_svd

if TYPE_CHECKING:
    from typing import Self

    from cupyx.scipy.sparse import spmatrix

    from rapids_singlecell._utils._random import RNGLike, SeedLike

SVDSolver = Literal["lanczos", "randomized"]

_explained_variance = cp.ElementwiseKernel(
    "T singular, int64 dof, float64 total_variance",
    "T variance, R ratio",
    """
    const double component_variance = (double(singular) / dof) * double(singular);
    variance = component_variance;
    ratio = component_variance / total_variance;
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

        self.n_components_ = min(X.shape) if self.n_components is None else self.n_components
        prepared, rows_reversed = _prepare_svd_csr(X)
        # Centering already counts stored entries, including explicit zeros.
        if not self.zero_center or not prepared.shape[0]:
            _check_matrix_for_zero_genes(prepared)
        rng = np.random.default_rng(self.rng)
        if self._use_block_products(prepared):
            return self._fit_prepared(prepared, rows_reversed, rng, return_scores=return_scores, block=True)

        compact = _compact_csr(prepared)
        if compact is not prepared:
            # A temporary index can fit but leave too little room for the solver.
            # Release any sorted index copy and recreate it only on a retry.
            del prepared
            state = rng.state.get_state(legacy=False) if isinstance(rng, _LegacyRng) else rng.bit_generator.state
            try:
                return self._fit_prepared(compact, rows_reversed, rng, return_scores=return_scores)
            except MemoryError:
                if isinstance(rng, _LegacyRng):
                    rng.state.set_state(state)
                else:
                    rng.bit_generator.state = state
            # Leave the exception handler so the traceback releases solver buffers.
            del compact
            prepared, rows_reversed = _prepare_svd_csr(X)
        return self._fit_prepared(prepared, rows_reversed, rng, return_scores=return_scores)

    def _use_block_products(self, X):
        # Wide products share each existing CSR index across a warp. Keep
        # only the adjoint's small table of row offsets on large matrices.
        nrows = X.shape[0]
        if nrows <= _LARGE_MATRIX_ROWS or not _use_tile_bounds(X):
            return False
        if self.svd_solver == "randomized":
            return X.dtype.kind == "f" and self.n_components_ + self.n_oversamples >= 24
        # Eight 32-column float32 panels cost 1024 bytes per row. Only
        # switch when the byte index alone would cost at least that much.
        return (
            self.svd_solver == "lanczos"
            and X.dtype == cp.float32
            and 32 <= self.n_components_ <= 64
            and X.indices.itemsize > 2
            and X.nnz >= 1024 * nrows
        )

    def _fit_prepared(self, X, rows_reversed, rng, *, return_scores, block=False):
        self.n_samples_, self.n_features_in_ = X.shape
        self.dtype = X.dtype

        adjoint = _CSRAdjoint(X)
        mean = center = None
        precise_center = None
        # Normalize before summing so a finite variance can survive an overflowing sum of squares.
        dof = self.n_samples_ - 1
        scale = 1.0 / dof if dof else float("nan")
        if self.zero_center:
            if X.dtype.kind == "c":
                raise TypeError("Centered sparse PCA requires real-valued input.")
            reference_row = X.shape[0] - 1 if rows_reversed else 0
            mean, total_variance = adjoint.centered_stats(scale=scale, reference_row=reference_row, check_genes=True)
            mean = mean.astype(X.dtype, copy=False)
            center = adjoint.center
            precise_center = adjoint.precise_center
        else:
            total_variance = _sum_squares(X.data[::-1] if rows_reversed else X.data, scale)

        X_op = mean_centered_operator(
            X, mean, adjoint=adjoint, precise_center=precise_center, rows_reversed=rows_reversed
        )
        left, S, Vt = self._run_svd(X_op, rng, block=block)
        variance = cp.empty_like(S)
        ratio = cp.empty_like(S, dtype=cp.float64 if self.zero_center else S.dtype)
        _explained_variance(S, dof, total_variance, variance, ratio)
        scores = None
        if return_scores:
            # Lanczos refinement already computed the projected scores.
            scores = left if self.svd_solver == "lanczos" else X_op.dot(Vt.T.conj())

        # Publish arrays only after every allocation in this attempt succeeded.
        self.mean_ = mean
        self._center = center
        self.components_ = Vt
        self.explained_variance_ = variance
        self.explained_variance_ratio_ = ratio
        return scores

    def _run_svd(self, X_op, rng, *, block):
        """Run the selected SVD solver."""
        if self.svd_solver == "lanczos":
            return lanczos_svd(
                X_op,
                k=self.n_components_,
                rng=rng,
                _return_scores=True,
                _block=block,
            )
        elif self.svd_solver == "randomized":
            n_iter = self.n_iter if self.n_iter is not None else 2
            return randomized_svd(
                X_op,
                k=self.n_components_,
                n_oversamples=self.n_oversamples,
                n_iter=n_iter,
                rng=rng,
                _return_left=False,
            )
        else:
            raise ValueError(f"Unknown svd_solver '{self.svd_solver}'. Must be one of: 'lanczos', 'randomized'")

    def transform(self, X: spmatrix) -> cp.ndarray:
        """
        Apply dimensionality reduction to X.

        Parameters
        ----------
        X
            Sparse matrix of shape (n_samples, n_features).

        Returns
        -------
        X_new
            Transformed data of shape (n_samples, n_components).
        """
        V = self.components_.T.conj()
        X, rows_reversed = _prepare_svd_csr(X) if issparse(X) else (cp.asarray(X), False)
        precise_center = _transform_center(X, getattr(self, "_center", None), self.mean_)
        return _centered_dot(X, V, self.mean_, precise_center, rows_reversed=rows_reversed)

    def fit_transform(self, X: spmatrix, y=None) -> cp.ndarray:
        """Fit the model and apply dimensionality reduction."""
        return self._fit(X, return_scores=True)

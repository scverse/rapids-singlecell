"""
GPU-accelerated Randomized SVD for sparse matrices.

This implements randomized SVD using the GPU-optimized approach from:
    Tomás, Quintana-Ortí, Anzt (2024)
    "Fast Truncated SVD of Sparse and Dense Matrices on Graphics Processors"
    https://arxiv.org/abs/2403.06218

Key optimizations:
- CholeskyQR2 for orthogonalization (3x faster than standard QR on GPU)
- Block power iteration for efficient GPU execution
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp
import cupyx.scipy.linalg as cpla
from cupyx.scipy.sparse import issparse

from rapids_singlecell._utils._random import _seed_from_rng

from ._operators import _adjoint_dot, _svd_flip, mean_centered_operator

if TYPE_CHECKING:
    from rapids_singlecell._utils._random import RNGLike, SeedLike

_valid_pivots = cp.ReductionKernel(
    "T pivot, T norm2, float64 tol",
    "bool valid",
    "isfinite(pivot) && pivot > 0 && norm2 > 0 && double(pivot) * pivot >= tol * norm2",
    "a && b",
    "valid = a",
    "true",
    "svd_valid_pivots",
)


# Householder QR needs several buffers per tile, in addition to the retained basis.
_QR_TILE_BYTES = 8 << 20


def _householder_qr(Q):
    """Orthonormalize a tall block in place with a two-level TSQR."""
    m, n = Q.shape
    # Use at least n rows per block, even for the short final block. Balance
    # the number of blocks with the height of the second, stacked QR.
    blocks = min((Q.nbytes + _QR_TILE_BYTES - 1) // _QR_TILE_BYTES, int((m // n) ** 0.5))
    if blocks < 2:
        return cp.linalg.qr(Q, mode="reduced")[0]

    factors = cp.empty((blocks, n, n), dtype=Q.dtype)
    for i in range(blocks):
        panel = Q[i * m // blocks : (i + 1) * m // blocks]
        panel[:], factors[i] = cp.linalg.qr(panel, mode="reduced")
    weights = cp.linalg.qr(factors.reshape(-1, n), mode="reduced")[0].reshape(blocks, n, n)
    for i in range(blocks):
        panel = Q[i * m // blocks : (i + 1) * m // blocks]
        panel[:] = panel @ weights[i]
    return Q


def _cholesky_qr2(Q: cp.ndarray) -> cp.ndarray:
    """Orthonormalize a block with two Cholesky passes, falling back to Householder QR."""
    # Compare each squared pivot to its original column energy. A tolerance
    # on the absolute pivot would reject even unit columns in tall float32
    # blocks. Cap the relative threshold for very large row counts.
    tol = min(cp.finfo(Q.dtype).eps * Q.shape[0], 0.25)
    for _ in range(2):
        try:
            gram = Q.T.conj() @ Q
            L = cp.linalg.cholesky(gram)
        except cp.linalg.LinAlgError:
            return _householder_qr(Q)
        # The Gram matrix may overflow even when the input block is finite.
        if not _valid_pivots(L.diagonal().real, gram.diagonal().real, tol):
            return _householder_qr(Q)
        Q = cpla.solve_triangular(L.conj(), Q.T, lower=True, overwrite_b=True).T
    return Q


_LEFT_TILE_BYTES = 16 << 20


def _left_pivots(Q, Uhat):
    """Keep only the largest entry per column of each row tile of Q @ Uhat."""
    m, k = Q.shape[0], Uhat.shape[1]
    step = max(1, _LEFT_TILE_BYTES // (k * Q.itemsize))
    if m <= step:
        return Q @ Uhat

    pivots = cp.empty(((m + step - 1) // step, k), dtype=Q.dtype)
    cols = cp.arange(k)
    for i, start in enumerate(range(0, m, step)):
        block = Q[start : start + step] @ Uhat
        # Preserve row order so ties still select the first maximum.
        pivots[i] = block[cp.argmax(cp.abs(block), axis=0), cols]
        del block
    return pivots


def randomized_svd(
    A,
    k: int,
    *,
    n_oversamples: int = 10,
    n_iter: int = 2,
    rng: SeedLike | RNGLike | None = None,
    _return_left: bool = True,
) -> tuple[cp.ndarray | None, cp.ndarray, cp.ndarray]:
    """
    Compute truncated SVD using randomized algorithm with GPU optimizations.

    Implements randomized SVD (Halko et al. 2009) with CholeskyQR2
    orthogonalization from Tomás et al. (2024) for efficient GPU execution.

    Parameters
    ----------
    A
        Matrix to decompose of shape (m, n). Can be sparse matrix,
        dense array, or linear operator.
    k
        Number of singular values/vectors to compute.
    n_oversamples
        Number of extra random vectors for better approximation.
        Total subspace dimension is k + n_oversamples.
    n_iter
        Nonnegative number of power iterations. More iterations improve accuracy
        for matrices with slowly decaying singular values.
    rng
        Random seed or :class:`~numpy.random.Generator` for reproducibility.
    _return_left
        If False, return None for U and use its largest entries only to orient Vt.

    Returns
    -------
    U
        Left singular vectors of shape (m, k).
    s
        Singular values of shape (k,) in descending order.
    Vt
        Right singular vectors of shape (k, n).

    References
    ----------
    .. [1] Halko, Martinsson, Tropp (2009) "Finding structure with randomness"
           https://arxiv.org/abs/0909.4061
    .. [2] Tomás, Quintana-Ortí, Anzt (2024) "Fast Truncated SVD of Sparse
           and Dense Matrices on Graphics Processors"
           https://arxiv.org/abs/2403.06218
    """
    m, n = A.shape
    if A.dtype.char not in "fdFD":
        raise ValueError("Randomized SVD requires float32, float64, complex64 or complex128 values.")
    if not 1 <= k <= min(m, n):
        raise ValueError("k must be between 1 and the smaller matrix dimension.")
    if n_oversamples < 0:
        raise ValueError("n_oversamples must be nonnegative.")
    if n_iter < 0:
        raise ValueError("n_iter must be nonnegative.")
    if issparse(A):
        A = mean_centered_operator(A)
    dot = A.dot if hasattr(A, "dot") else A.__matmul__
    dot_h = _adjoint_dot(A)
    dtype = A.dtype
    # CuPy generators are seeded, so this is where the host generator
    # collapses into an integer.
    rng = cp.random.default_rng(_seed_from_rng(rng, allow_none=False))

    # Block size = k + oversamples, but cannot exceed matrix dimensions
    block_size = min(k + n_oversamples, m, n)

    Omega = rng.standard_normal(size=(n, block_size)).astype(dtype, copy=False)
    Q = dot(Omega)
    del Omega
    Q = _cholesky_qr2(Q)

    # Release each basis before allocating its replacement or QR workspace.
    for _ in range(n_iter):
        Z = dot_h(Q)
        del Q
        Z = _cholesky_qr2(Z)
        Q = dot(Z)
        del Z
        Q = _cholesky_qr2(Q)

    B = dot_h(Q).T.conj()  # Q.H @ A

    # SVD of the small matrix B
    Uhat, s, Vt = cp.linalg.svd(B, full_matrices=False)
    del B

    # PCA scores are computed from A @ V. Avoid a full, unused U in that case.
    Uhat, s, Vt = Uhat[:, :k], s[:k], Vt[:k, :]
    U = Q @ Uhat if _return_left else _left_pivots(Q, Uhat)
    del Q
    _svd_flip(U, Vt)

    return U if _return_left else None, s, Vt

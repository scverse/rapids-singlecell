"""
GPU-accelerated Sparse SVD using Lanczos Bidiagonalization.

This module provides a custom SVD solver optimized for sparse matrices on GPU,
using Lanczos bidiagonalization with Classical Gram-Schmidt (CGS2) orthogonalization.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp
import numpy as np
from cupy.cuda import cublas
from cupyx.scipy.sparse import issparse
from cupyx.scipy.sparse.linalg import LinearOperator

from rapids_singlecell._utils._random import _seed_from_rng

from ._operators import _column_norm, _svd_flip, mean_centered_operator

if TYPE_CHECKING:
    from rapids_singlecell._utils._random import RNGLike, SeedLike

_LARGE_MATRIX_ROWS = 100_000

# Simple fused AXPY kernel - faster than function call overhead
_kernel_axpy = cp.ElementwiseKernel("T alpha, T y", "T x", "x -= alpha * y", "lanczos_axpy")


def _projected_svd(alphas, betas, *, extra_right=False):
    steps = alphas.size
    width = steps + int(extra_right)
    B = cp.zeros((steps, width), dtype=alphas.dtype)
    cp.fill_diagonal(B, alphas)
    cp.fill_diagonal(B[: width - 1, 1:], betas[1:width])
    return cp.linalg.svd(B, full_matrices=not extra_right)


def _restart_converged(alphas, betas, remaining, *, tol=None):
    # Inspect the projected problem in double precision; its trailing Ritz
    # entries can be much smaller than the single-precision SVD can resolve.
    left, values, _ = _projected_svd(alphas.astype(cp.float64, copy=False), betas.astype(cp.float64, copy=False))
    residuals = abs(betas[-1] * left[-1, : remaining + 2])
    gaps = values[:remaining] - values[1 : remaining + 1]
    eps = cp.finfo(alphas.dtype).eps
    # Apply the solver tolerance to the smallest requested singular value
    # and bound the residual relative to the cutoff gap. The next two Ritz
    # pairs must also pass the ordinary convergence check.
    # A deflated sweep already has an approximate locked subspace. Require
    # machine precision there to avoid compounding the previous sweep's error.
    target = eps if tol is None else min(tol, 1e-4)
    # Check that extending the Krylov basis did not uncover a previously
    # missing member of a repeated singular subspace.
    if tol is not None and alphas.size >= remaining + 8:
        _, previous, _ = _projected_svd(alphas[:-8].astype(cp.float64), betas[:-8].astype(cp.float64))
        if cp.any(abs(values[:remaining] - previous[:remaining]) > target * values[:remaining]):
            return False
    return (
        # A repeated interior value can still be missing a member of its
        # eigenspace even when the cutoff itself is well separated.
        (gaps.min() > 8 * eps * values[0])
        & (residuals[:remaining].max() < cp.minimum(target * values[remaining - 1], target**0.5 * gaps[-1]))
        & (residuals[remaining:].max() < target * values[0])
        & (alphas != 0).all()
        & (betas[1:] != 0).all()
    )


def _lanczos_bidiag(
    A,
    *,
    ncv: int,
    v_start: cp.ndarray,
    U_full: cp.ndarray,
    V_full: cp.ndarray,
    n_locked: int,
    rng: cp.random.Generator,
    ortho_buf: cp.ndarray,
    remaining: int = 0,
    tol: float = 1e-4,
) -> tuple[cp.ndarray, cp.ndarray]:
    """
    Lanczos bidiagonalization step.

    Parameters
    ----------
    A
        Sparse matrix (m x n) to decompose.
    ncv
        Number of Lanczos vectors to compute.
    v_start
        Starting vector for the iteration.
    U_full
        Pre-allocated buffer for left singular vectors.
    V_full
        Pre-allocated buffer for right singular vectors.
    n_locked
        Number of already converged (locked) vectors.
    rng
        Random number generator for restarting.
    ortho_buf
        Pre-allocated buffer for orthogonalization coefficients.
    remaining
        Number of leading Ritz pairs to check during the sweep. Zero uses the full sweep.

    tol
        Tolerance for convergence within a sweep.

    Returns
    -------
    Tuple of (alphas, betas) - the bidiagonal matrix entries.
    """
    m, n = A.shape
    dtype = A.dtype
    adjoint_dot = A.rmatvec if isinstance(A, LinearOperator) else A.T.conj().dot

    # Breakdown decisions already need the norms on the host. Keep the small
    # bidiagonal there until the projected SVD and normalize straight into the basis.
    norm_out = np.empty((), dtype=dtype).real
    # AXPY takes scalars of the vector dtype. The projected bidiagonal is real.
    alphas = np.empty(ncv, dtype=dtype)
    betas = np.empty(ncv + 1, dtype=dtype)
    betas[0] = 0

    # Every active prefix of a column-major basis has the same address.
    # Resolve cuBLAS functions and scalar pointers once for the whole sweep.
    capacity = n_locked + ncv
    for basis, rows in ((U_full, m), (V_full, n)):
        if basis.shape[0] != rows or basis.shape[1] < capacity or basis.dtype != dtype or not basis.flags.f_contiguous:
            raise ValueError("Lanczos requires matching column-major basis buffers.")
    if ortho_buf.size < capacity or ortho_buf.dtype != dtype or not ortho_buf.flags.c_contiguous:
        raise ValueError("Lanczos requires a matching contiguous coefficient buffer.")
    handle = cp.cuda.device.get_cublas_handle()
    gemv, nrm2 = {
        "f": (cublas.sgemv, cublas.snrm2),
        "d": (cublas.dgemv, cublas.dnrm2),
        "F": (cublas.cgemv, cublas.scnrm2),
        "D": (cublas.zgemv, cublas.dznrm2),
    }[dtype.char]
    trans = cublas.CUBLAS_OP_C if dtype.kind == "c" else cublas.CUBLAS_OP_T
    scalars = np.asarray([-1, 0, 1], dtype=dtype)
    minus_one, zero, one = (scalars.ctypes.data + i * scalars.itemsize for i in range(3))
    coeffs, norm_ptr = ortho_buf.data.ptr, norm_out.ctypes.data
    finfo = np.finfo(dtype)
    eps, tiny = float(finfo.eps), float(finfo.tiny)

    def orthogonalize(target, basis, n_valid):
        """Apply CGS2 against the active basis, then return the vector and its norm."""
        target = cp.ascontiguousarray(target, dtype=dtype)
        rows = basis.shape[0]
        if target.shape != (rows,):
            raise ValueError("Lanczos vector has the wrong shape.")
        matrix, vector = basis.data.ptr, target.data.ptr
        mode = cublas.getPointerMode(handle)
        if mode != cublas.CUBLAS_POINTER_MODE_HOST:
            cublas.setPointerMode(handle, cublas.CUBLAS_POINTER_MODE_HOST)
        try:
            if n_valid:
                for _ in range(2):
                    gemv(handle, trans, rows, n_valid, one, matrix, rows, vector, 1, zero, coeffs, 1)
                    gemv(handle, cublas.CUBLAS_OP_N, rows, n_valid, minus_one, matrix, rows, coeffs, 1, one, vector, 1)
            nrm2(handle, rows, vector, 1, norm_ptr)
        finally:
            if mode != cublas.CUBLAS_POINTER_MODE_HOST:
                cublas.setPointerMode(handle, mode)
        return target, norm_out[()]

    # Scale breakdown checks to the largest bidiagonal entry seen so far.
    scale = 0.0

    # Ortho against locked V vectors
    v, beta_val = orthogonalize(v_start, V_full, n_locked)

    # v_start is unit-scale by construction (a normalized restart vector or a standard
    # normal vector), so its breakdown check is relative to unit scale.
    if beta_val < eps:
        v = rng.standard_normal(n).astype(dtype)
        v, beta_val = orthogonalize(v, V_full, n_locked)

    cp.divide(v, beta_val, out=V_full[:, n_locked])

    # Check well-separated spectra before paying for the longer basis products.
    # Give clustered pairs at least twice the requested rank to separate.
    interval = max(8, (remaining + 3) // 4)
    checkpoints = ()
    if remaining:
        checkpoints = range(max(40, 2 * remaining + 2), ncv, interval)
        if n_locked:
            checkpoints = (max(40, 2 * remaining + 16), max(48, 2 * remaining + 16))

    # --- LANCZOS LOOP ---
    for i in range(ncv):
        idx_u = n_locked + i
        idx_v = n_locked + i

        # u = A @ v
        u = A.dot(V_full[:, idx_v])

        # Deflation: u = u - beta * u_prev
        if i > 0:
            _kernel_axpy(betas[i], U_full[:, idx_u - 1], u)

        # Ortho U against all valid U
        u, alpha_val = orthogonalize(u, U_full, idx_u)
        if alpha_val < max(eps * float(scale), tiny):
            u = rng.standard_normal(m).astype(dtype)
            u, alpha_val = orthogonalize(u, U_full, idx_u)
            alphas[i] = 0.0
        else:
            alphas[i] = alpha_val
            scale = max(scale, alpha_val)
        u = cp.divide(u, alpha_val, out=U_full[:, idx_u])

        # v = A.H @ u
        if idx_v + 1 == n:
            # The right basis spans the feature space. Its residual is zero.
            betas[i + 1] = 0
        else:
            v = adjoint_dot(u)
            _kernel_axpy(alphas[i], V_full[:, idx_v], v)

            # Ortho V against all valid V
            v, beta_val = orthogonalize(v, V_full, idx_v + 1)
            if beta_val < max(eps * float(scale), tiny):
                v = rng.standard_normal(n).astype(dtype)
                v, beta_val = orthogonalize(v, V_full, idx_v + 1)
                betas[i + 1] = 0.0
            else:
                betas[i + 1] = beta_val
                scale = max(scale, beta_val)
            cp.divide(v, beta_val, out=V_full[:, idx_v + 1])

        steps = i + 1
        if steps in checkpoints:
            a, b = cp.asarray(alphas[:steps].real), cp.asarray(betas[: steps + 1].real)
            if _restart_converged(a, b, remaining, tol=tol if not n_locked else None):
                return a, b

    return cp.asarray(alphas.real), cp.asarray(betas.real)


def lanczos_svd(
    A,
    k: int = 6,
    *,
    ncv: int | None = None,
    tol: float = 1e-4,
    max_iter: int = 100,
    rng: SeedLike | RNGLike | None = None,
    refine_results: bool = True,
    _return_scores: bool = False,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """
    Compute the largest k singular values and vectors for a sparse matrix.

    This function uses Lanczos bidiagonalization with implicit restarts
    optimized for GPU execution with CuPy.

    Parameters
    ----------
    A
        Sparse matrix (m x n) to decompose. Should be a CuPy sparse matrix
        (CSR or CSC format recommended).
    k
        Number of singular values and vectors to compute.
    ncv
        Number of Lanczos vectors generated. Must be greater than k.
        Default is min(max(3*k, 50), min(m,n)).
    tol
        Tolerance for convergence.
    max_iter
        Maximum number of sweeps. Return the best available Ritz pairs if reached.
    rng
        Random seed or :class:`~numpy.random.Generator` for reproducibility.
    refine_results
        If True, refine the singular vectors after convergence.
    _return_scores
        Return the projected scores in place of normalized left singular vectors for PCA.

    Returns
    -------
    U : cp.ndarray
        Left singular vectors of shape (m, k).
    S : cp.ndarray
        Singular values of shape (k,).
    Vt : cp.ndarray
        Right singular vectors of shape (k, n).
    """
    if issparse(A):
        A = mean_centered_operator(A)
    m, n = A.shape
    dtype = A.dtype
    if not 1 <= k <= min(m, n):
        raise ValueError("k must be between 1 and the smaller matrix dimension.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")

    automatic_sweep = ncv is None and m > _LARGE_MATRIX_ROWS and dtype.kind == "f" and tol >= cp.finfo(dtype).eps
    if ncv is None:
        # Balance between restart cost and per-iteration cost
        # Larger ncv = fewer restarts but more orthogonalization work per iteration
        if m > _LARGE_MATRIX_ROWS:
            # For large matrices with mean-centering (PCA use case):
            # - Small k (k<75): ~2.5*k works well
            # - Larger k: need ~3.9*k to minimize restarts (empirically tuned)
            if k < 75:
                ncv = min(int(2.5 * k), min(m, n))
            else:
                ncv = min(int(3.9 * k), min(m, n))
        else:
            ncv = min(max(3 * k, 50), min(m, n))

    ncv = min(max(ncv, k + 10), m, n)

    # CuPy generators are seeded, so this is where the host generator
    # collapses into an integer.
    rng = cp.random.default_rng(_seed_from_rng(rng, allow_none=False))

    def allocate_basis(columns):
        # Every column is written before use. Only the right basis needs
        # a residual vector, and even that vanishes at full feature rank.
        return (
            cp.empty((m, columns), dtype=dtype, order="F"),
            cp.empty((n, min(n, columns + 1)), dtype=dtype, order="F"),
        )

    # A restart can have at most k - 1 locked pairs. On large problems defer
    # reserving that space until the first sweep that actually locks a subset.
    capacity = min(m, n, ncv + k - 1)
    U_full, V_full = allocate_basis(ncv if automatic_sweep or max_iter == 1 else capacity)
    locked_S = cp.empty(k, dtype=U_full.real.dtype)
    ortho_buf = cp.empty(capacity, dtype=dtype)

    n_locked = 0
    v_start = rng.standard_normal(n).astype(dtype)

    for sweep in range(1, max_iter + 1):
        alphas, betas = _lanczos_bidiag(
            A,
            ncv=min(ncv, m - n_locked, n - n_locked),
            v_start=v_start,
            U_full=U_full,
            V_full=V_full,
            n_locked=n_locked,
            rng=rng,
            ortho_buf=ortho_buf,
            tol=tol,
            remaining=k - n_locked if automatic_sweep and ncv < min(m, n) - n_locked else 0,
        )

        # cuSOLVER returns the singular values in descending order.
        steps = alphas.size
        # The exact projection spanning a wide matrix's left space has one more right vector.
        extra_right = m < n and n_locked + steps == m
        p, s, qt = _projected_svd(alphas, betas, extra_right=extra_right)
        right_basis = V_full[:, n_locked : n_locked + qt.shape[1]]
        remaining = k - n_locked
        if extra_right or sweep == max_iter:
            n_keep = remaining
        else:
            resid = betas[-1] * cp.abs(p[-1, :remaining])
            converged = (resid < tol * s[0]).get()
            # Deflate only the leading prefix so lower pairs cannot displace a missing one.
            n_keep = remaining if converged.all() else int(converged.argmin())

        if n_keep:
            start = n_locked
            end = n_locked + n_keep
            if end < k:
                # The restart coefficients refer to the basis before locking.
                v_start = right_basis @ qt[n_keep, :]
            # Refinement reconstructs U from the final right singular vectors.
            left = cp.dot(U_full[:, start : start + steps], p[:, :n_keep]) if end < k or not refine_results else None
            right = cp.dot(qt[:n_keep, :], right_basis.T).T
            del right_basis
            if end < k and U_full.shape[1] < capacity:
                # First nonempty lock. The Ritz vectors and restart seed own
                # their data, so release both old bases before growing them.
                del U_full, V_full
                U_full, V_full = allocate_basis(capacity)
            if left is not None:
                U_full[:, start:end] = left
            V_full[:, start:end] = right
            del left, right
            locked_S[start:end] = s[:n_keep]

            n_locked = end

            if n_locked >= k:
                break

        else:
            # Thick restart
            k_mix = min(k - n_locked, steps)
            weights = cp.ones(k_mix, dtype=dtype)
            combo_small = cp.dot(qt[:k_mix, :].T, weights)
            v_start = cp.dot(right_basis, combo_small)

        v_start /= cp.linalg.norm(v_start)

    # Final extraction
    final_V = V_full[:, :k].copy(order="F")
    del V_full
    if refine_results:
        del U_full
        final_U = A.dot(final_V)
        final_S = _column_norm(final_U, out=locked_S)
        if not _return_scores:
            final_U /= final_S[None, :]
    else:
        final_U = U_full[:, :k].copy()
        del U_full
        final_S = locked_S
        if _return_scores:
            final_U *= final_S[None, :]

    # Sort by singular value
    sort_idx = cp.argsort(final_S)[::-1]
    final_S = final_S[sort_idx]
    final_U = final_U[:, sort_idx]
    final_Vt = final_V.T[sort_idx, :].conj()
    _svd_flip(final_U, final_Vt)

    return final_U, final_S, final_Vt

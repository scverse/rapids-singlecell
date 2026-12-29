"""
GPU-accelerated Sparse SVD using Lanczos Bidiagonalization.

This module provides a custom SVD solver optimized for sparse matrices on GPU,
using Lanczos bidiagonalization with Classical Gram-Schmidt (CGS2) orthogonalization.
"""

from __future__ import annotations

import warnings
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

import cupy as cp
import numpy as np
import scverse_misc
from cupy.cuda import cublas
from cupyx.scipy.sparse import issparse

import rapids_singlecell
from rapids_singlecell._utils._random import _seed_from_rng

from ._block_lanczos import _cholesky_qr2
from ._operators import _adjoint_dot, _column_norm, _svd_flip, mean_centered_operator

if TYPE_CHECKING:
    from rapids_singlecell._utils._random import RNGLike, SeedLike

_SKIP = tuple(str(Path(m.__file__).parent) for m in (rapids_singlecell, scverse_misc))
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


def _work_array(product, basis):
    """Match the basis precision and protect basis views from in-place deflation."""
    if product.dtype != basis.dtype:
        return product.astype(basis.dtype)
    return product.copy() if cp.may_share_memory(product, basis) else product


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

    Returns
    -------
    Tuple of (alphas, betas) - the bidiagonal matrix entries.
    """
    m, n = A.shape
    dtype = A.dtype
    adjoint_dot = _adjoint_dot(A)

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
        # Norms are already on the host. Stop before a non-finite value
        # contaminates the whole basis and every subsequent restart.
        norm = norm_out[()]
        if not isfinite(norm):
            raise ValueError("Lanczos encountered a non-finite norm. Check the input for NaN, infinity or overflow.")
        return target, norm

    # Round-to-nearest incurs at most half an epsilon of relative error.
    # Scale breakdown checks to the largest bidiagonal entry seen so far.
    unit_roundoff = 0.5 * eps
    scale = 0.0

    # Ortho against locked V vectors
    v, beta_val = orthogonalize(v_start, V_full, n_locked)

    # v_start is unit-scale by construction (a normalized restart vector or a standard
    # normal vector), so its breakdown check is relative to unit scale.
    if beta_val < eps:
        v = rng.standard_normal(n).astype(dtype)
        v, beta_val = orthogonalize(v, V_full, n_locked)

    cp.divide(v, beta_val, out=V_full[:, n_locked])

    # Finish each sweep before locking any Ritz pairs. In a single-vector
    # Krylov space a second copy of a singular value can emerge late, even
    # when the leading values and several guard pairs have tiny residuals.
    for i in range(ncv):
        idx_u = n_locked + i
        idx_v = n_locked + i

        # u = A @ v
        u = _work_array(A.dot(V_full[:, idx_v]), V_full)

        # Deflation: u = u - beta * u_prev
        if i > 0:
            _kernel_axpy(betas[i], U_full[:, idx_u - 1], u)

        # Ortho U against all valid U
        u, alpha_val = orthogonalize(u, U_full, idx_u)
        threshold = unit_roundoff * float(scale)
        if i and betas[i] == 0:
            # After breakdown v is random in the remaining right subspace.
            # Its RMS projection onto a single direction is 1/sqrt(dim).
            # Give the adjoint a chance to resolve that direction before
            # discarding it at the scale of an earlier, dominant component.
            threshold /= (n - idx_v) ** 0.5
        if alpha_val < max(threshold, tiny):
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
            v = _work_array(adjoint_dot(u), U_full)
            _kernel_axpy(alphas[i], V_full[:, idx_v], v)

            # Ortho V against all valid V
            v, beta_val = orthogonalize(v, V_full, idx_v + 1)
            if beta_val < max(unit_roundoff * float(scale), tiny):
                v = rng.standard_normal(n).astype(dtype)
                v, beta_val = orthogonalize(v, V_full, idx_v + 1)
                betas[i + 1] = 0.0
            else:
                betas[i + 1] = beta_val
                scale = max(scale, beta_val)
            cp.divide(v, beta_val, out=V_full[:, idx_v + 1])

    return cp.asarray(alphas.real), cp.asarray(betas.real)


def _orthogonalize_block(panel, *bases):
    """Apply two passes of classical Gram-Schmidt before the within-block QR."""
    for _ in range(2):
        for basis in bases:
            if basis.shape[1]:
                cp.cublas.gemm("N", "N", basis, basis.T @ panel, alpha=-1, beta=1, out=panel)
    block = _cholesky_qr2(panel)
    # QR can complete a deficient panel with directions already in the
    # basis. A small adjoint residual alone would not reveal this.
    for basis in bases:
        if basis.shape[1] and not cp.all(cp.abs(basis.T @ block) < 1e-4):
            raise cp.linalg.LinAlgError("Block Lanczos lost orthogonality")
    return block


class _BlockNotConverged(Exception):
    """Retry with the compact single-vector solver."""


def _block_lanczos(A, k, seed, tol):
    """Try a block Golub-Kahan sweep and return converged right Ritz vectors."""
    width = 32
    rng = cp.random.default_rng(seed)
    vectors, s = _block_sweep(A, k, rng, width, tol)
    # A single starting block can miss copies of a repeated singular
    # value. If a full block is tied above the cutoff, retain the leading
    # block and expand from an independent start in its complement.
    if k > width:
        last = s[width - 1 : k - 1]
        gap = 32 * cp.finfo(A.dtype).eps * last
        if cp.any((s[: k - width] - last <= gap) & (last - s[k - 1] > gap)):
            vectors, _ = _block_sweep(A, k, rng, width, tol, locked=vectors[:, :width])
    return vectors


def _block_sweep(A, k, rng, width, tol, *, locked=None):
    m, n = A.shape
    # Reorthogonalize the complete right basis. On the tall side the
    # Golub-Kahan recurrence needs only the previous block. Keep the
    # first as well to suppress roundoff along dominant directions.
    first = block = None
    storage = cp.empty((2, 0, n), dtype=A.dtype)
    panel = locked
    start = 0
    checkpoints = (5, 9, 12, 16) if k <= width else (9, 12, 16)
    for blocks in checkpoints:
        columns = blocks * width
        if columns > min(m, n):
            break
        previous = storage
        storage = cp.empty((2, columns, n), dtype=A.dtype)
        storage[:, :start] = previous
        right, adjoints = storage.transpose(0, 2, 1)
        del previous
        for col in range(start, columns, width):
            if panel is None or (locked is not None and col == width):
                panel = rng.standard_normal((n, width)).astype(A.dtype)
            stop = col + width
            right[:, col:stop] = _orthogonalize_block(panel, right[:, :col])
            product = _work_array(A.matmat(right[:, col:stop]), right)
            if first is None:
                first = block = _orthogonalize_block(product)
            elif block is first:
                block = _orthogonalize_block(product, first)
            else:
                block = _orthogonalize_block(product, first, block)
            del product
            panel = _work_array(A.rmatmat(block), block)
            # Save the unmodified adjoint before reorthogonalizing the next panel.
            adjoints[:, col:stop] = panel
        start = columns
        vectors, s, residual = _block_projection(right, adjoints, k, width)
        if cp.all(residual < cp.minimum(tol * s[0], 1e-3 * s[:k])):
            return vectors, s
        # If the uncertainty around the cutoff spans a whole block of
        # Ritz values, extending this basis is unlikely to resolve the
        # tail in the remaining steps. Switch to scalar restarts early.
        if blocks == 9 and k + width <= columns and 2 * residual[-1] > s[k - 1] - s[k + width - 1]:
            break
    raise _BlockNotConverged


def _block_projection(right, adjoints, k, width):
    """Check the residual including the part outside the right Krylov space."""
    # Release the double-precision adjoints before allocating SVD workspace.
    widened = right.astype(cp.float64)
    projection = widened.T @ adjoints.astype(cp.float64)
    # Only the three blocks used in the left recurrence belong to its
    # factor. Keep any leakage into earlier blocks in the residual below.
    i = cp.arange(projection.shape[0]) // width
    keep = (i == 0) | (i[:, None] == i) | (i[:, None] == i + 1)
    factor = cp.where(keep, projection, 0)
    # Once the range is exhausted, QR may fill the next block with
    # directions already discarded on the left. Retry with full
    # reorthogonalization if they leak back into the projection.
    leakage = cp.linalg.norm(projection - factor, axis=0)
    if not cp.all(leakage <= 1e-3 * cp.linalg.norm(projection, axis=0)):
        raise _BlockNotConverged
    q, s, pt = cp.linalg.svd(factor, full_matrices=False)
    vectors = widened @ q[:, :k]
    del widened
    residual = cp.linalg.norm(adjoints.astype(cp.float64) @ pt[:k].T - vectors * s[:k], axis=0)
    # Match the column-major loadings used by transform so both calls
    # reduce the centering term in the same order.
    return vectors.astype(right.dtype, order="F"), s, residual


def _lock_count(values, residuals, tol, *, last_locked, tie_tol, exhausted):
    """Lock a converged prefix and decide if a tie warrants an independent start."""
    if exhausted:
        # Even the final recurrence is below the noise floor. A relative
        # residual test on the null space would restart on roundoff.
        return values.size, False

    # As in the block solver, a dominant first value must not hide a
    # large relative residual on the trailing components.
    converged = residuals <= np.minimum(tol * values[0], 1e-3 * values)
    count = values.size if converged.all() else int(converged.argmin())

    # Keep ties found together. One independent probe at the cutoff checks
    # the whole prefix for missing copies, even across several tied groups.
    prefix = values[:count]
    tied = np.abs(np.diff(prefix, prepend=last_locked)) <= tie_tol * prefix
    # A tie with a previous sweep means copies are still emerging. Finish
    # that group before locking any smaller values.
    if tied.size and tied[0] and not tied.all():
        count = int(tied.argmin())
    return count, tied.any()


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
    _block: bool = False,
    _mean: cp.ndarray | None = None,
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
        Defaults to at least 50 vectors when the matrix dimensions permit,
        with a shorter first sweep for small requests.
    tol
        Tolerance for convergence.
    max_iter
        Maximum number of sweeps. Warn and return the best available Ritz pairs if reached without convergence.
    rng
        Random seed or :class:`~numpy.random.Generator` for reproducibility.
    refine_results
        If True, refine the singular vectors after convergence.
    _return_scores
        Return the projected scores in place of normalized left singular vectors for PCA.
    _block
        Try a block sweep for PCA on tall, long-row float32 CSR inputs.
    _mean
        Column means subtracted by the PCA operator, used to estimate cancellation noise.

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
    if dtype.char not in "fdFD":
        raise ValueError("Lanczos SVD requires float32, float64, complex64 or complex128 values.")
    if not 1 <= k <= min(m, n):
        raise ValueError("k must be between 1 and the smaller matrix dimension.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")

    default_basis = ncv is None
    defer_growth = default_basis and m > _LARGE_MATRIX_ROWS
    if ncv is None:
        # On tall inputs, increase the basis for larger k to avoid repeated sweeps.
        factor = (2.5 if k < 75 else 3.9) if defer_growth else 3
        ncv = max(50, int(factor * k))
    ncv = min(max(ncv, k + 10), m, n)

    # CuPy generators are seeded, so this is where the host generator
    # collapses into an integer.
    seed = _seed_from_rng(rng, allow_none=False)
    if _block:
        try:
            vectors = _block_lanczos(A, k, seed, tol)
        except cp.linalg.LinAlgError as error:
            raise _BlockNotConverged from error
        left, values, vt = _refine(A, vectors, cp.empty(k, dtype=dtype), return_scores=_return_scores)
        # A rank-deficient sweep can repeat an older left direction.
        # Check the final scores without storing another tall matrix.
        gram = left.T @ left
        if _return_scores:
            if not cp.all(values > 0):
                raise _BlockNotConverged
            gram /= values[:, None]
            gram /= values
        if not cp.all(cp.abs(gram - cp.eye(k, dtype=dtype)) < 1e-4):
            raise _BlockNotConverged
        return left, values, vt
    rng = cp.random.default_rng(seed)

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
    initial_columns = ncv if defer_growth or max_iter == 1 else capacity
    # For small requests, split the usual 50 steps between independent
    # starts. On tall inputs start especially small to limit basis storage.
    probe_size = 11 if defer_growth else 20
    if default_basis and (k == 1 or 3 * k < ncv < min(m, n)) and max_iter > 2:
        initial_columns = min(ncv, max(probe_size, k + 10, 3 * k))
    U_full, V_full = allocate_basis(initial_columns)
    locked_S = cp.empty(k, dtype=U_full.real.dtype)
    ortho_buf = cp.empty(capacity, dtype=dtype)

    # Ritz value errors scale with residual². Use the same tolerance for
    # ties within a sweep and for detecting a missed value across sweeps.
    eps = float(np.finfo(dtype).eps)
    roundoff = 32 * eps
    tie_tol = max(roundoff, min(tol**2, 1e-6))
    largest = 0.0
    probe_value = 0.0
    pending_probe = False
    probe_vector = None
    probe_left = None
    n_locked = 0
    last_locked = np.inf
    v_start = rng.standard_normal(n).astype(dtype)

    sweep_size = ncv
    for sweep in range(1, max_iter + 1):
        # On the last restart, use any space already reserved to complete
        # a full basis if possible. No independent probe can follow.
        if sweep == max_iter and U_full.shape[1] == min(m, n):
            sweep_size = min(m, n) - n_locked
        alphas, betas = _lanczos_bidiag(
            A,
            ncv=min(sweep_size, U_full.shape[1] - n_locked),
            v_start=v_start,
            U_full=U_full,
            V_full=V_full,
            n_locked=n_locked,
            rng=rng,
            ortho_buf=ortho_buf,
        )

        # cuSOLVER returns the singular values in descending order.
        steps = alphas.size
        # The exact projection spanning a wide matrix's left space has one more right vector.
        extra_right = m < n and n_locked + steps == m
        p, s, qt = _projected_svd(alphas, betas, extra_right=extra_right)
        left_basis = U_full[:, n_locked : n_locked + steps]
        right_basis = V_full[:, n_locked : n_locked + qt.shape[1]]
        remaining = k - n_locked
        # A short single-component sweep needs a second Ritz value to
        # distinguish an isolated leading direction from a close pair.
        short_single = k == 1 and sweep == 1 and steps < ncv
        count = remaining + int(short_single)
        resid = betas[-1] * cp.abs(p[-1, :remaining])
        checks = cp.concatenate((s[:count], resid, alphas[-1:], betas[-1:])).get()
        values, residuals = checks[:remaining], checks[count:-2]
        largest = max(largest, float(values[0]))
        null_tail = values[-1] <= roundoff * largest
        # Only skip residual checks when both recurrences have reached
        # the bidiagonalization breakdown scale. The looser tie tolerance
        # can hide unconverged components behind one dominant direction.
        alpha, beta = checks[-2:]
        tail = max(values[-1], alpha, beta)
        exhausted = tail <= 0.5 * eps * largest
        if _mean is not None and not exhausted and tail <= np.sqrt(eps) * largest:
            # Bound cancellation along the last active direction. A large
            # mean on a deflated feature contributes little to this product.
            # After breakdown the last vector can lie in the null space,
            # so use the worst-case bound for earlier Ritz values instead.
            if alpha == 0:
                offset = cp.linalg.norm(_mean)
            else:
                offset = cp.abs(_mean * right_basis[:, -1]).sum(dtype=cp.float64)
            exhausted = tail <= eps * np.sqrt(m) * float(offset)
        full_basis = n_locked + steps == min(m, n)
        if full_basis:
            n_keep, fresh_start = remaining, False
        else:
            # Use a tighter residual before accepting a shortened sweep.
            lock_tol = tol
            if sweep == 1 and steps < ncv:
                lock_tol = min(tol, tie_tol if k == 1 else np.sqrt(eps))
            n_keep, fresh_start = _lock_count(
                values, residuals, lock_tol, last_locked=last_locked, tie_tol=tie_tol, exhausted=exhausted
            )

            # A dominant direction can zero the recurrence residual even
            # while the last diagonal entry still carries signal. Deflate
            # the resolved pairs and restart at the smaller scale.
            if not exhausted and null_tail and values[0] > roundoff * largest and alpha > 0.5 * eps * largest:
                n_keep = min(n_keep, int(np.count_nonzero(values > roundoff * largest)))

        cutoff = values[0] * (1 - tie_tol)
        # Grow an inconclusive final probe gradually on clustered spectra.
        sweep_size = min(ncv, 2 * steps) if n_locked and remaining == 1 else ncv
        if k == 1 and sweep == 2 and probe_vector is not None:
            # Refine the independent direction once in the existing basis
            # before allocating a full basis for a difficult spectrum.
            sweep_size = steps
        # A short sweep can find PC2 first. Check the leading direction
        # independently unless it is converged and dominates by at least 2x.
        if short_single and (not n_keep or 2 * checks[1] > values[0]):
            pending_probe = True
        # A converged prefix can also miss copies of a repeated value.
        if remaining > 1 and n_keep >= remaining - 1 and cutoff > values[-1]:
            pending_probe = True

        if pending_probe and not (full_basis or exhausted) and cutoff <= last_locked:
            # Until the last pair converges, its Ritz value can underestimate
            # even the next smaller singular value. Restart from its vector
            # before comparing it with an independent start.
            if sweep + 1 < max_iter and (remaining > 1 or n_keep):
                sweep_size = min(ncv, probe_size)
            fresh_start = n_keep == remaining
            if fresh_start:
                pending_probe = False
                probe_value = values[-1]
                probe_vector = right_basis @ qt[remaining - 1]
                # Only unrefined results and left null vectors require a tall copy.
                save_left = not refine_results or (null_tail and not _return_scores)
                probe_left = left_basis @ p[:, remaining - 1] if save_left else None
                n_keep -= 1

        if sweep == max_iter:
            # Small residuals alone do not rule out a missing repeated value.
            if n_keep < remaining or cutoff > last_locked:
                warnings.warn(
                    f"Lanczos reached max_iter={max_iter} before verifying the leading {k} singular values.",
                    RuntimeWarning,
                    skip_file_prefixes=_SKIP,
                )
            if cutoff > last_locked:
                # Keep the best k pairs available across both bases. Compare
                # extra Ritz values to the locked tail, smallest locked first.
                extra = min(n_locked, steps - remaining)
                tail = locked_S[n_locked - extra : n_locked][::-1]
                n_locked -= int(cp.count_nonzero(s[remaining : remaining + extra] > tail))
                remaining = k - n_locked
            n_keep = remaining
        elif n_keep and cutoff > last_locked:
            # The complement exposed a hidden copy above the locked
            # tail. Replace that tail and check for more copies.
            probe_value = 0.0
            pending_probe = False
            probe_vector = probe_left = None
            n_locked = int(cp.count_nonzero(locked_S[:n_locked] >= cutoff))
            remaining = k - n_locked
            n_keep, fresh_start = 1, True
            sweep_size = ncv

        # Compare at the cutoff scale so a dominant PC1 cannot hide a
        # worse replacement. Restore the better pair without an extra sweep.
        if n_keep and remaining == 1 and not full_basis and values[0] < probe_value * (1 - tie_tol):
            del left_basis, right_basis
            V_full[:, n_locked] = probe_vector
            if probe_left is not None:
                U_full[:, n_locked] = probe_left
                locked_S[n_locked] = probe_value
                refine_results = False
            break

        if n_keep < remaining:
            # Compute the restart before overwriting any of the current basis.
            if fresh_start:
                v_start = rng.standard_normal(n).astype(dtype)
            elif not n_keep or tol >= np.sqrt(np.finfo(float).eps):
                # If no pair converged, mixing the same Ritz vectors again
                # can stall or lose a leading direction.
                v_start = right_basis @ qt[n_keep]
            else:
                # After locking at strict tolerance, retain a contribution
                # from each wanted direction in the remaining subspace.
                weights = cp.ones(remaining - n_keep, dtype=dtype)
                v_start = right_basis @ (qt[n_keep:remaining].T @ weights)

        if n_keep:
            start = n_locked
            end = n_locked + n_keep
            if end == k and null_tail and not _return_scores:
                # A @ v cannot recover a left null vector. Retain the orthogonal
                # Ritz vectors even when a numerical zero is slightly positive.
                refine_results = False
            # Refinement reconstructs U from the final right singular vectors.
            left = cp.dot(left_basis, p[:, :n_keep]) if end < k or not refine_results else None
            right = cp.dot(qt[:n_keep, :], right_basis.T).T
            del left_basis, right_basis
            # A final probe fits alongside k - 1 locked pairs in the usual
            # basis. Grow only on the first lock so earlier pairs stay intact.
            need_space = end < k - 1 or initial_columns < ncv
            if not start and end < k and need_space and U_full.shape[1] < capacity:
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
            last_locked = values[n_keep - 1]
        elif U_full.shape[1] < sweep_size:
            del left_basis, right_basis, U_full, V_full
            U_full, V_full = allocate_basis(ncv)

        v_start /= cp.linalg.norm(v_start)

    # Final extraction
    final_V = V_full[:, :k].copy(order="F")
    del V_full
    if refine_results:
        del U_full
        return _refine(A, final_V, locked_S, return_scores=_return_scores)
    final_U = U_full[:, :k].copy()
    del U_full
    if _return_scores:
        final_U *= locked_S[None, :]
    return _sort_and_flip(final_U, locked_S, final_V)


def _refine(A, final_V, out, *, return_scores):
    final_U = _work_array(A.dot(final_V), final_V)
    final_S = _column_norm(final_U, out=out)
    if not return_scores:
        final_U /= final_S[None, :]
    return _sort_and_flip(final_U, final_S, final_V)


def _sort_and_flip(final_U, final_S, final_V):
    # Sort by singular value
    sort_idx = cp.argsort(final_S)[::-1]
    # Find the sign pivots before gathering the sorted scores so their
    # absolute values and the sorted copy are never live together.
    final_Vt = final_V.T.conj()
    _svd_flip(final_U, final_Vt)
    return final_U[:, sort_idx], final_S[sort_idx], final_Vt[sort_idx]

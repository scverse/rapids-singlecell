from __future__ import annotations

from typing import NamedTuple

import cupy as cp

from rapids_singlecell._cuda import _spca_cuda as _spca

from ._helper import _prepare_csr


def _needs_centered_gram(gram, mean, additions):
    second_moment = gram.diagonal()
    # Subtracting the squared mean amplifies rounding error in the second
    # moment. Guard half the precision left after sequential accumulation.
    margin = (additions * cp.finfo(gram.dtype).eps) ** 0.5
    return bool(cp.any(~cp.isfinite(second_moment) | ((mean != 0) & (mean**2 >= (1 - margin) * second_moment))))


class _GramParameters(NamedTuple):
    unit: int = 0
    bits: int = -1  # Floating-point fallback.
    shift: int = 0


def _gram_parameters(x, *, uncentered=False):
    """Choose the product unit, accumulation mode and input scale in one pass."""
    limits = cp.zeros(2, dtype=cp.uint32)
    _spca.gram_bounds(x.data, limits, cp.cuda.get_current_stream().ptr)
    maximum, inverse = map(int, limits.get())
    info = cp.finfo(x.dtype)
    bias = info.maxexp - 1
    low, high = bias + 1 - inverse, maximum - bias
    # Each rounded product is a multiple of 2**unit and smaller than 2**upper.
    # Reserve enough headroom for every row to contribute with the same sign.
    unit, upper = 2 * low - info.nmant, 2 * (high + 1)
    if uncentered:
        # Bound the largest eigenvalue by the trace, including cases where
        # each Gram entry fits but the leading eigenvalue would overflow.
        if upper + (x.nnz - 1).bit_length() >= info.maxexp:
            return _GramParameters(shift=(x.shape[0].bit_length() + 1) // 2)
        if 2 * high < info.minexp:
            # Keep even subnormal squares in the normal range until after eigh.
            return _GramParameters(shift=-info.nmant)
    if 2 * low < info.minexp or upper >= info.maxexp:
        return _GramParameters()
    capacity = 61 - (x.shape[0] - 1).bit_length()
    product_bits = upper - unit
    if product_bits <= capacity:
        return _GramParameters(unit, 0)
    if product_bits <= 64:
        return _GramParameters(unit, 64)
    bits = min(52, capacity)
    if bits > 0 and product_bits - bits <= capacity:
        return _GramParameters(unit, bits)
    return _GramParameters()


def _ordered_gram(x, *, mean=None, params=None):
    """Return the upper Gram triangle for canonical CSR input.

    With a mean, return the second moment or None if cancellation calls for
    explicit centering. Uncentered PCA supplies its own scaling parameters.
    """
    p = x.shape[1]
    if not x.nnz:
        return cp.zeros((p, p), dtype=x.dtype)
    x = _prepare_csr(x)
    stream = cp.cuda.get_current_stream().ptr
    unit, bits, shift = _gram_parameters(x) if params is None else params
    groups = (p + 31) // 32
    rows = min(x.shape[0], 32768, max(1, (16 << 20) // (groups * 8)))
    index = cp.empty((groups, rows), dtype=cp.uint64)
    itemsize = x.dtype.itemsize if bits < 0 else (16 if bits else 8)
    entries = p * p if bits < 0 else p * (p + 1) // 2
    part_bytes = entries * itemsize
    parts = min(2, max(1, (64 << 20) // part_bytes))
    partial = cp.empty((parts, part_bytes), dtype=cp.uint8)
    # Reuse a single floating-point matrix. Release multi-part workspaces after reduction.
    gram = partial.view(x.dtype).reshape(p, p) if bits < 0 and parts == 1 else cp.empty((p, p), dtype=x.dtype)
    _spca.ordered_gram(
        x.indptr,
        x.indices,
        x.data * 2.0**-shift if shift else x.data,
        index,
        partial,
        gram,
        unit,
        bits,
        stream,
    )
    if mean is not None:
        gram *= 1 / x.shape[0]
        # Integer sums round once. The floating fallback splits each batch
        # across eight warps per part, then adds the batch sums in order.
        additions = 1
        if bits < 0:
            warps = 8 * parts
            additions = (rows + warps - 1) // warps + 8 + (x.shape[0] + rows - 1) // rows
        if _needs_centered_gram(gram, mean, additions):
            return None
    return gram

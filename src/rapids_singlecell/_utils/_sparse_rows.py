"""Ordering hints for compressed sparse reductions."""

from __future__ import annotations


def _known_unsorted(X) -> bool:
    """Read CuPy's cached ordering hint without checking or changing the matrix.

    Noncanonical rows can also contain sorted duplicates. The order-independent
    path is safe for both, and the sweep handles unknown or stale flags.
    """
    return getattr(X, "_has_sorted_indices", None) is False or getattr(X, "_has_canonical_format", None) is False

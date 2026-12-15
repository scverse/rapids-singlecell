from __future__ import annotations

import cupy as cp
import numpy as np
from cupyx.scipy.sparse import csc_matrix, csr_matrix, hstack, vstack
from dask.array import Array as DaskArray  # noqa: F401
from dask.array.backends import register_cupyx
from dask.array.dispatch import concatenate_lookup, take_lookup
from scipy.sparse import csc_matrix as csc_matrix_cpu
from scipy.sparse import csr_matrix as csr_matrix_cpu

# A shuffle can request sparse take before Dask's first sparse concatenate.
take_lookup.register_lazy("cupyx", register_cupyx)


@concatenate_lookup.register(csc_matrix)
def _concatenate_csc(blocks, axis=0):
    # CuPy's default vstack of CSC blocks yields COO, which cannot be sliced.
    if axis == 0:
        return vstack(blocks, format="csc")
    if axis == 1:
        return hstack(blocks, format="csc")
    raise ValueError(f"Cannot concatenate sparse matrices along axis {axis}.")


def _meta_dense(dtype):
    return cp.zeros([0], dtype=dtype)


def _meta_sparse(dtype):
    return csr_matrix(cp.array((1.0,), dtype=dtype))


def _meta_dense_cpu(dtype):
    return np.zeros([0], dtype=dtype)


def _meta_sparse_csr_cpu(dtype):
    return csr_matrix_cpu(np.array((1.0,), dtype=dtype))


def _meta_sparse_csc_cpu(dtype):
    return csc_matrix_cpu(np.array((1.0,), dtype=dtype))


def _rng_kwargs(func: object, rng: np.random.Generator) -> dict:
    """Build ``rng=`` or ``random_state=`` kwargs for the Scanpy version.

    Scanpy's legacy PAGA helper takes a scalar seed, while the current helper
    takes a generator.
    """
    import inspect

    from rapids_singlecell._utils._random import _seed_from_rng

    if "rng" not in inspect.signature(func).parameters:
        return {"random_state": _seed_from_rng(rng)}
    return {"rng": rng}

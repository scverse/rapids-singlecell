from __future__ import annotations

import cupy as cp
import cupyx.scipy.sparse as cpsp
import numpy as np
from cupyx.scipy.sparse import csc_matrix, csr_matrix, hstack, vstack
from dask.array import Array as DaskArray  # noqa: F401
from dask.array.backends import register_cupyx, sparse_take
from dask.array.dispatch import concatenate_lookup, take_lookup
from scipy.sparse import csc_matrix as csc_matrix_cpu
from scipy.sparse import csr_matrix as csr_matrix_cpu

# A shuffle can request sparse take before Dask's first sparse concatenate.
take_lookup.register_lazy("cupyx", register_cupyx)


@concatenate_lookup.register((csr_matrix, csc_matrix))
def _concatenate_sparse(blocks, axis=0):
    # Dask slices concatenated blocks when masking or rechunking. CuPy's
    # default hstack of CSR and vstack of CSC yield non-sliceable COO.
    # Dask also uses this result as metadata without converting the input
    # chunks. Mixed sparse formats or host blocks cannot share a GPU layout.
    formats = {block.format for block in blocks if cpsp.issparse(block)}
    gpu_only = all(isinstance(block, cp.ndarray) or cpsp.issparse(block) for block in blocks)
    fmt = formats.pop() if gpu_only and len(formats) == 1 else "coo"
    if axis == 0:
        return vstack(blocks, format=fmt)
    if axis == 1:
        return hstack(blocks, format=fmt)
    raise ValueError(f"Cannot concatenate sparse matrices along axis {axis}.")


# Recent CuPy sparse arrays do not inherit from spmatrix.
for _name in ("csr_array", "csc_array"):
    if (_cls := getattr(cpsp, _name, None)) is not None:
        concatenate_lookup.register(_cls, _concatenate_sparse)
        take_lookup.register(_cls, sparse_take)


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

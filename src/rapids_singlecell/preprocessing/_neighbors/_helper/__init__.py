from __future__ import annotations

import math
from collections.abc import Iterator
from typing import TYPE_CHECKING

import cupy as cp
import cuvs
import numpy as np
from cupyx.scipy import sparse as cp_sparse
from packaging.version import parse as parse_version
from scipy import sparse as sc_sparse

if TYPE_CHECKING:
    from rapids_singlecell.preprocessing._neighbors import _Algorithms, _Metrics


# cuVS trains 256 PQ codes on half of the rows, and 26.12 rejects fewer training rows than codes
_IVF_PQ_MIN_ROWS = 512


def _compute_nlist(N):
    base = math.sqrt(N)
    next_pow2 = 2 ** math.ceil(math.log2(base))
    return int(next_pow2 * 2)


def _cuvs_switch():
    return parse_version(cuvs.__version__) > parse_version("24.10")


def _check_neighbors_X(
    X: cp_sparse.spmatrix | sc_sparse.spmatrix | np.ndarray | cp.ndarray,
    algorithm: _Algorithms,
) -> cp_sparse.spmatrix | cp.ndarray | np.ndarray:
    """Check and convert input X to the expected format based on algorithm.

    Parameters
    ----------
    X (array-like or sparse matrix): Input data.
    algorithm (str): The algorithm to be used.
    use_multi_gpu (bool): Whether to use multi-gpu mode.

    Returns
    -------
    X_contiguous (cupy.ndarray or sparse.csr_matrix): Contiguous array or CSR matrix.

    """
    if cp_sparse.issparse(X) or sc_sparse.issparse(X):
        if algorithm != "brute":
            raise ValueError(f"Sparse input is not supported for {algorithm} algorithm. Use 'brute' instead.")
        X_contiguous = X.tocsr()
    # all_neighbors moves X itself once batching is resolved
    elif algorithm in ["mg_ivfflat", "mg_ivfpq"] or (algorithm == "all_neighbors" and isinstance(X, np.ndarray)):
        if isinstance(X, np.ndarray):
            X_contiguous = np.asarray(X, order="C", dtype=np.float32)
        elif isinstance(X, cp.ndarray):
            X_contiguous = cp.ascontiguousarray(X, dtype=cp.float32).get()
        else:
            raise TypeError("Unsupported type for X. Expected ndarray or sparse matrix.")
    else:
        if isinstance(X, np.ndarray):
            X_contiguous = cp.asarray(X, order="C", dtype=np.float32)
        elif isinstance(X, cp.ndarray):
            X_contiguous = cp.ascontiguousarray(X, dtype=np.float32)
        else:
            raise TypeError("Unsupported type for X. Expected ndarray or sparse matrix.")

    return X_contiguous


def _check_metrics(algorithm: _Algorithms, metric: _Metrics) -> bool:
    """Check if the provided metric is compatible with the chosen algorithm.

    Parameters
    ----------
    algorithm (str): The algorithm to be used.
    metric (str): The metric for distance computation.

    Returns
    -------
    bool: True if the metric is compatible, otherwise ValueError is raised.

    """
    if algorithm == "brute":
        # 'brute' support all metrics, no need to check further.
        return True
    elif algorithm == "cagra":
        if metric not in ["euclidean", "sqeuclidean", "inner_product"]:
            raise ValueError("cagra only supports 'euclidean', 'inner_product' and 'sqeuclidean' metrics.")
    elif algorithm in ["ivfpq", "ivfflat", "mg_ivfflat", "mg_ivfpq"]:
        if metric not in ["euclidean", "sqeuclidean", "inner_product", "cosine"]:
            raise ValueError(
                f"{algorithm} only supports 'euclidean', 'sqeuclidean', 'cosine', and 'inner_product' metrics."
            )
    elif algorithm == "nn_descent":
        if metric not in ["euclidean", "sqeuclidean", "cosine", "inner_product"]:
            raise ValueError(
                "nn_descent only supports 'euclidean', 'sqeuclidean', 'inner_product' and 'cosine' metrics."
            )
    elif algorithm == "all_neighbors":
        if metric not in ["euclidean", "sqeuclidean", "cosine", "inner_product"]:
            raise ValueError(
                "all_neighbors only supports 'euclidean', 'sqeuclidean', 'inner_product' and 'cosine' metrics."
            )
    else:
        raise NotImplementedError(f"The {algorithm} algorithm is not implemented yet.")

    return True


# cuVS IVF searches return wrong neighbors for queries beyond the 2**32nd value of one query array
_MAX_QUERY_VALUES = 2**31


def _batched_search(search, Y, *, limit_query_size=False, resources=None) -> tuple[cp.ndarray, cp.ndarray]:
    """Search an array or a stream of query batches against the same index."""
    batches = Y if isinstance(Y, Iterator) else (Y,)
    parts = []
    for batch in batches:
        if limit_query_size and batch.size > _MAX_QUERY_VALUES:
            rows = max(1, _MAX_QUERY_VALUES // batch.shape[1])
            parts.extend(search(batch[start : start + rows]) for start in range(0, batch.shape[0], rows))
        else:
            parts.append(search(batch))
        if resources is not None:
            resources.sync()
    if len(parts) == 1:
        return parts[0]
    return (
        cp.concatenate([cp.asarray(d) for d, _ in parts]),
        cp.concatenate([cp.asarray(n) for _, n in parts]),
    )


# Searches fill the slots they found no neighbor for with out-of-range IDs or huge distances
# (IVF repeats an ID at infinity, CAGRA uses FLT_MAX, all_neighbors sqrt(FLT_MAX)).
_PAD_DIST = 1e18


def _check_knn_complete(
    indices: cp.ndarray, distances: cp.ndarray | None = None, *, n_index: int, algorithm: str
) -> None:
    """Raise if a kNN search left neighbor slots unfilled or returned invalid IDs or distances."""
    if indices.size == 0:
        return
    valid = int(indices.min()) >= 0 and int(indices.max()) < n_index
    if valid and distances is not None:
        # an exact search pads nothing, so any finite distance is valid
        limit = cp.inf if algorithm == "brute" else _PAD_DIST
        valid = -limit < float(distances.min()) and float(distances.max()) < limit  # also False for NaN
    if valid:
        return
    if algorithm == "brute":
        hint = (
            "Check the representation for NaN or infinite values, and for rows the metric is undefined for "
            "(all-zero with `metric='cosine'`, constant with `metric='correlation'`)."
        )
    elif "ivf" in algorithm:
        hint = "Increase `n_probes` in `algorithm_kwds`, reduce the number of neighbors, or use `algorithm='brute'`."
    elif algorithm == "all_neighbors":
        hint = (
            "Lower `n_clusters` (`n_lists` for `algo='ivf_pq'`) in `algorithm_kwds`, reduce the number of neighbors, "
            "or use `algorithm='brute'`."
        )
    else:
        hint = "Reduce the number of neighbors or use `algorithm='brute'`."
    raise ValueError(f"The {algorithm!r} search returned incomplete or invalid neighbors. {hint}")


def _fix_self_distances(knn_dist: cp.ndarray, metric: _Metrics) -> cp.ndarray:
    """Ensure zero self-distances for all definitionally applicable metrics.

    Parameters
    ----------
    knn_dist (cupy.ndarray): Array of distances to nearest neighbors.
    metric (str): The metric for distance computation.

    Returns
    -------
    knn_dist (cupy.ndarray): Array with self-distances set to zero if definitionally required by metric.

    """
    if metric not in ["inner_product"]:
        knn_dist[:, 0] = 0.0

    return knn_dist


# Empirically, the block-cooperative CUB sort kernel is faster for trim >= 100;
# below this threshold the per-thread top-k kernel has less launch overhead.
_TRIM_SORT_THRESHOLD = 100


def _trimming(
    cnts: cp_sparse.csr_matrix,
    trim: int,
    *,
    kernel: str = "auto",
) -> cp_sparse.csr_matrix:
    from rapids_singlecell._cuda._bbknn_cuda import (
        cut_smaller,
        find_top_k_per_row,
        find_top_k_per_row_sorted,
        sort_tile_size,
    )

    n_rows = cnts.shape[0]
    vals_gpu = cp.zeros(n_rows, dtype=cp.float32)
    stream = cp.cuda.get_current_stream().ptr

    if kernel == "auto":
        if trim >= _TRIM_SORT_THRESHOLD:
            max_row_nnz = int(cp.diff(cnts.indptr).max().get())
            kernel = "sorted" if max_row_nnz <= sort_tile_size() else "thread"
        else:
            kernel = "thread"

    if kernel == "sorted":
        find_top_k_per_row_sorted(
            cnts.data,
            cnts.indptr,
            n_rows=n_rows,
            trim=trim,
            vals=vals_gpu,
            stream=stream,
        )
    elif kernel == "thread":
        find_top_k_per_row(
            cnts.data,
            cnts.indptr,
            n_rows=n_rows,
            trim=trim,
            vals=vals_gpu,
            stream=stream,
        )
    else:
        raise ValueError(f"Unknown trim kernel: {kernel!r}")

    cut_smaller(
        cnts.indptr,
        cnts.indices,
        cnts.data,
        vals=vals_gpu,
        n_rows=n_rows,
        stream=stream,
    )
    cnts.eliminate_zeros()
    return cnts

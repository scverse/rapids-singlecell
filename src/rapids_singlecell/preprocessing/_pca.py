from __future__ import annotations

import math
from contextlib import nullcontext
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict

import cupy as cp
import numpy as np
from anndata import AnnData
from cupyx.scipy.sparse import coo_matrix, isspmatrix_csc, isspmatrix_csr
from cupyx.scipy.sparse import issparse as cpissparse
from scipy.sparse import issparse
from scverse_misc import Deprecation, deprecated_arg

from rapids_singlecell._compat import DaskArray
from rapids_singlecell._keys import _embedding_keys
from rapids_singlecell._settings import Default, settings
from rapids_singlecell._utils._random import (
    RNGLike,
    SeedLike,
    _accepts_legacy_random_state,
)
from rapids_singlecell.get import X_to_GPU, _check_mask, _get_arr
from rapids_singlecell.get._out import (
    DEPR_KEY_ADDED,
    DEPR_USE,
    _mask_arg,
    _out_dests,
    _ref_to_json,
    _use_args,
    _use_to_uns,
    _write_dests,
    deprecated_copy,
)

from ._utils import _check_gpu_X

if TYPE_CHECKING:
    import pandas as pd
    from numpy.typing import NDArray

    from rapids_singlecell._utils import ArrayTypesDask
    from rapids_singlecell.get._utils import AdRef, LayerAcc, MultiAcc

_empty = Default(repr="adata.var.get('highly_variable')")


class PcaResult(NamedTuple):
    """Outputs of :func:`~rapids_singlecell.pp.pca`."""

    embedding: Any
    """PCA representation of the observations, shape `(n_obs, n_comps)`."""
    loadings: Any
    """Principal components, shape `(n_vars, n_comps)` (rows outside `mask` are zero)."""


class PcaOut(TypedDict, total=False):
    """Where a mapping `out` of :func:`~rapids_singlecell.pp.pca` writes each output."""

    embedding: MultiAcc | str
    loadings: MultiAcc | str


def _pca_dests(key: str | Default | None, *, multi: bool) -> PcaResult:
    keys = _embedding_keys("pca", key)
    return PcaResult({"obsm": keys.obsm}, None if multi else {"varm": keys.varm})


@_accepts_legacy_random_state(0)
@deprecated_arg("mask_var", Deprecation("0.19.0", "Use `mask` instead."))
@deprecated_arg("layer", DEPR_USE)
@deprecated_arg("key_added", DEPR_KEY_ADDED)
@deprecated_copy
def pca(
    data: AnnData | ArrayTypesDask,
    n_comps: int | None = None,
    *,
    use: LayerAcc | MultiAcc | str | None = None,
    zero_center: bool = True,
    svd_solver: str | None = None,
    rng: SeedLike | RNGLike | None = None,
    mask: NDArray[np.bool] | pd.Series | cp.ndarray | DaskArray | AdRef | str | Default | None = _empty,
    dtype: str | Default | None = Default(),
    chunked: bool = False,
    chunk_size: int | None = None,
    return_info: bool = False,
    out: MultiAcc | str | PcaOut | bool = False,
    # deprecated
    key_added: str | None = None,
    layer: str | None = None,
    copy: bool = False,
    mask_var: NDArray[np.bool] | pd.Series | cp.ndarray | DaskArray | str | Default | None = _empty,
    **kwargs,
) -> None | AnnData | PcaResult | ArrayTypesDask:
    r"""Principal component analysis using GPU acceleration :cite:p:`Halko2009,Tomas2024`.

    Uses the following implementations based on data type (defaults for `svd_solver` in parentheses):

    .. list-table::
       :header-rows: 1

       * -
         - Dense
         - Sparse
         - Dask
       * - `zero_center=True`
         - cuML PCA (`'auto'`) or `'covariance_eigh'`
         - Custom (`'lanczos'` if n_vars > 8k, else `'covariance_eigh'`)
         - Custom (`'covariance_eigh'`)
       * - `zero_center=False`
         - cuML TruncatedSVD (`'full'`)
         - Custom (`'lanczos'` if n_vars > 8k, else `'covariance_eigh'`)
         - Custom (`'covariance_eigh'`)
       * - `chunked=True`
         - cuML IncrementalPCA
         - cuML IncrementalPCA
         - Not supported

    Parameters
    ----------
    data
        The (annotated) data matrix of shape `n_obs` × `n_vars`. Rows correspond
        to cells and columns to genes. If a matrix is passed instead of an
        :class:`~anndata.AnnData` object, the PCA representation is returned.
        For SciPy and CuPy COO matrices, PCA sums duplicate entries in
        input order with double precision, including in chunked mode.
        Sparse Lanczos and randomized SVD leave the input unchanged.
        On large CuPy CSR matrices with long rows,
        block products can reuse the original column indices with a small
        table of row offsets. When compacting indices, the solvers choose
        their width independently of row offsets.
        They use up to 16 bits for at most 65,535 features, 32 bits for 65,536
        through 2,147,483,647 features, and 64 bits beyond that. SciPy CSR
        inputs transfer compact indices directly.

    n_comps
        Number of principal components to compute. Defaults to `settings.N_PCS`
        (50), capped at one less than the smaller dimension and at least one.
        Covariance PCA accepts 1 through the number of selected features.
        Sparse Lanczos and randomized SVD accept values from 1 through the
        smaller dimension of the selected representation, inclusive.

    use
        Which matrix to run PCA on, e.g. `A.X`, `A.layers['counts']` or `A.obsm['x']`.
        Strings are resolved by :meth:`anndata.acc.AdAcc.resolve`, e.g. `'layers.counts'`.

    layer
        Input layer name. For example, `layer='counts'` is equivalent to `use=A.layers['counts']`.

    zero_center
        If `True`, compute standard PCA from covariance matrix.
        If `False`, omit zero-centering variables (truncated SVD).

    svd_solver
        SVD solver to use. See table above for which implementation is used based on
        data type, as well as the default solver when `svd_solver=None`.

        `None`
            Choose automatically based on data type (see table above).
        `'covariance_eigh'`
            Eigendecomposition of the covariance matrix for dense, sparse, or Dask
            input. In-memory dense input requires `zero_center=True`. For uncentered
            dense input, use the default solver. In-memory covariance reductions are deterministic.
            With centering, sparse and Dask covariance PCA divide by the number of cells
            when reporting variance. In-memory dense covariance PCA divides by one fewer.
        `'lanczos'`
            Lanczos bidiagonalization with implicit restarts. For 32 to 64
            components on tall float32 matrices with long rows, the solver
            can process 32 vectors at a time. If the block sweep runs out
            of memory or fails to converge, the solver restarts with a single
            vector from the same seed. Does not support Dask arrays.
        `'randomized'`
            Randomized SVD (Halko et al. 2009) with CholeskyQR2 orthogonalization
            (Tomás et al. 2024). Faster than Lanczos but approximate.
            Does not support Dask arrays.
        `'full'`
            cuML: Full eigendecomposition of covariance matrix. Sparse input runs `'covariance_eigh'` instead.
        `'jacobi'`
            cuML: Jacobi iterative solver. Faster but less accurate. Sparse input runs `'covariance_eigh'` instead.

    rng
        Random seed or :class:`~numpy.random.Generator` for initialization.
        For repeatable sparse Lanczos or randomized SVD, pass the same integer
        seed on each call (e.g. `rng=42`). Reusing a generator advances its state.
        For bitwise repeatability, use the same input, GPU and software versions,
        run on a single stream, and keep enough memory for the same solver path.
        Skipping the optional column index under memory pressure can change
        the floating-point summation order.
        The superseded `random_state` argument is still accepted.

    mask
        Select genes with a boolean array, a boolean pandas Series in gene order, or a reference like
        `A.var['selected']`. Strings are resolved by :meth:`anndata.acc.AdAcc.resolve`, e.g. `'var.selected'`.
        By default, uses `.var['highly_variable']` if available, else everything.
        Pass `mask=None` to use all genes.

    mask_var
        Boolean gene mask or name of a column in `.var`, e.g. `mask_var='selected'` is `mask=A.var['selected']`.
        Passing `mask_var=None` is equivalent to `mask=None`.

    dtype
        Data type of the scores. Defaults to `"float32"` for real data.
        Uncentered complex sparse SVD preserves the input's complex precision
        by default. Explicitly passing `None` selects `"float64"`. Specifying
        a real dtype discards the imaginary part.

    chunked
        If `True`, perform an incremental PCA on segments of `chunk_size`.
        Incremental PCA always centers the data and ignores `zero_center`,
        `rng`, and `svd_solver`. If `False`, perform a full PCA.

    chunk_size
        Number of observations to include in each chunk.
        Required if `chunked=True` was passed.

    return_info
        Only relevant when passing a matrix instead of an
        :class:`~anndata.AnnData`: see "Returns".

    out
        Where to write the outputs. A single accessor writes `embedding` to it and names the
        others after its key `k`, e.g. `out=A.obsm['k']` writes `.varm['k']` and `.uns['k']`.
        A mapping (:class:`~rapids_singlecell.pp.PcaOut`) writes only the outputs it names,
        e.g. `{'embedding': A.obsm['pca']}`; it has to include `embedding`, after which the `.uns`
        entry is named. If `True`, they are returned as a :class:`~rapids_singlecell.pp.PcaResult`
        (without the `.uns` entry). If `False`, they are written to `.obsm['X_pca']` and
        `.varm['PCs']` (`'pca'` under the v2 preset). If `use` points to `.obsm`, the loadings
        are stored in the `.uns` entry instead.

    key_added
        Key for the PCA results, e.g. `key_added='p'` is equivalent to `out=A.obsm['p']`.

    copy
        Whether to return a modified copy of the input :class:`~anndata.AnnData`.

    **kwargs
        Additional arguments for specific SVD solvers.
        For `svd_solver='randomized'`:

        - `n_oversamples`: Nonnegative number of extra random vectors for better approximation.
          Higher values improve accuracy. Default is 10.
        - `n_iter`: Nonnegative number of power iterations. Higher values improve
          accuracy for matrices with slowly decaying singular values. Default is 2.

    Returns
    -------
        If a matrix is passed and `return_info=False`, the PCA representation is returned. If a matrix is passed and `return_info=True`, a tuple of ``(X_pca, components, variance_ratio, variance)`` is returned.

        For AnnData input, `out=True` returns a :class:`~rapids_singlecell.pp.PcaResult` and `copy=True`
        returns a modified copy. By default, returns `None` and sets the following fields (see `out` for others):

            `.obsm['X_pca']`
                PCA representation of data.
            `.varm['PCs']`
                The principal components containing the loadings.
            `.uns['pca']['variance_ratio']`
                Ratio of explained variance.
            `.uns['pca']['variance']`
                Explained variance, equivalent to the eigenvalues of the covariance matrix.
    """
    if "use_highly_variable" in kwargs:
        raise TypeError("pca() got an unexpected keyword argument 'use_highly_variable'")

    # Only omission of both arguments should trigger automatic highly variable gene selection.
    if isinstance(mask_var, Default):
        mask_var = None
    elif mask_var is None and isinstance(mask, Default):
        mask = None

    if chunked:
        zero_center = True
    rng = np.random.default_rng(rng)

    def compute(X, mask):
        # Masking, solver workspaces and score conversion all belong on the input GPU.
        with X.data.device if cpissparse(X) or isinstance(X, cp.ndarray) else nullcontext():
            return _pca_compute(
                X,
                n_comps,
                adata=data if isinstance(data, AnnData) else None,
                mask=mask,
                zero_center=zero_center,
                svd_solver=svd_solver,
                rng=rng,
                chunked=chunked,
                chunk_size=chunk_size,
                dtype=dtype,
                kwargs=kwargs,
            )

    if not isinstance(data, AnnData):
        if layer is not None or use is not None or out is not False:
            raise ValueError("`use` and `out` can only be used with an AnnData object.")
        X = data
        mask = _mask_arg(mask, mask_var, dim="var")
        pca_func, X_pca, _ = compute(X, None if isinstance(mask, Default) else mask)
        if return_info:
            return (
                X_pca,
                pca_func.components_,
                pca_func.explained_variance_ratio_,
                pca_func.explained_variance_,
            )
        return X_pca

    adata = data
    src = _use_args(use, layer=layer)
    multi = "obsm" in src  # `.obsm` columns aren't variables, so the loadings can't go to `.varm`
    dests = _out_dests(
        out,
        key_added,
        dests=partial(_pca_dests, multi=multi),
        kinds=PcaResult({"obsm"}, {"varm"}),
        uns=True,
        default=Default(),
    )
    mask = _mask_arg(mask, mask_var, dim="var")
    if multi and not isinstance(mask, Default) and mask is not None:
        raise ValueError("Argument `mask` is incompatible with `.obsm` arrays.")

    X = _get_arr(adata, dim="obs", **src)

    if isinstance(mask, Default):
        hvg = not multi and "highly_variable" in adata.var.columns
        mask = _mask_arg(None, "highly_variable", dim="var") if hvg else None
    mask_param = _ref_to_json(mask)
    pca_func, X_pca, mask_var = compute(X, mask)

    loadings = _as_numpy(pca_func.components_.T)
    if loadings.dtype.kind == "c":
        loadings = loadings.conj()
    if mask_var is not None:
        padded = np.zeros((adata.n_vars, loadings.shape[1]), dtype=np.result_type(loadings.dtype, np.float64))
        padded[_as_numpy(mask_var)] = loadings
        loadings = padded
    vals = PcaResult(X_pca, loadings)
    if dests is True:
        return vals
    key, dests = dests
    adata.uns[_embedding_keys("pca", key).uns] = {
        "params": {
            "zero_center": zero_center,
            "mask_var": mask_param,
            **({"layer": layer} if layer is not None else {}),
            **_use_to_uns(use, rep=False),
        },
        "variance": _as_numpy(pca_func.explained_variance_),
        "variance_ratio": _as_numpy(pca_func.explained_variance_ratio_),
        **({"components": loadings} if multi else {}),
    }
    _write_dests(adata, vals, dests)
    return None


def _mask_coo(X, mask):
    """Filter COO coordinates before conversion so duplicate entries retain their input order."""
    mask = cp.get_array_module(X.data).asarray(mask)
    keep = mask[X.col]
    columns = mask.cumsum(dtype=X.col.dtype) - 1
    return type(X)((X.data[keep], (X.row[keep], columns[X.col[keep]])), shape=(X.shape[0], int(mask.sum())))


def _pca_compute(
    X,
    n_comps,
    *,
    adata: AnnData | None,
    mask: np.ndarray | pd.Series | cp.ndarray | DaskArray | AdRef | str | None,
    zero_center: bool,
    svd_solver: str | None,
    rng: np.random.Generator,
    chunked: bool,
    chunk_size: int | None,
    dtype: str | Default | None,
    kwargs: dict,
):
    # Sparse inputs also accept cuML solver names for compatibility.
    if not chunked and svd_solver not in (None, "auto", "full", "jacobi", "covariance_eigh", "lanczos", "randomized"):
        matrix = X._meta if isinstance(X, DaskArray) else X
        if cpissparse(matrix) or issparse(matrix):
            raise ValueError(f"Unknown svd_solver={svd_solver!r} for sparse PCA.")
        # Uncentered dense Dask input always runs the covariance solver.
        if isinstance(X, DaskArray) and not zero_center:
            raise ValueError(f"Unknown svd_solver={svd_solver!r} for Dask PCA.")

    if isinstance(X, DaskArray):
        if chunked:
            raise ValueError("Dask arrays are not supported for chunked PCA computation.")
        if isspmatrix_csc(X._meta) or X.numblocks[1] != 1:
            raise ValueError(
                "PCA requires Dask arrays with CSR or dense chunks along cells and all genes in each chunk."
            )
        _check_gpu_X(X, allow_dask=True)
        if svd_solver in ("lanczos", "randomized"):
            raise NotImplementedError(
                f"'{svd_solver}' SVD solver does not support Dask arrays. Use svd_solver='covariance_eigh' instead."
            )
        # Lazy filters can hide the width needed for mask validation as
        # well as the row count. compute_chunk_sizes mutates its array.
        if any(math.isnan(size) for size in X.shape):
            X = X.copy().compute_chunk_sizes()

    if mask is not None:
        # Use the same positional selection for fitting and padding loadings.
        if isinstance(mask, DaskArray):
            mask = mask.compute()
        mask = _check_mask(adata if adata is not None else X, mask, "var")
        if not isinstance(mask, cp.ndarray):
            mask = np.asarray(mask)
            if mask.dtype != bool:
                # Coercing would turn missing values into selected genes.
                msg = "Mask array must be boolean."
                raise ValueError(msg)
        elif not (cpissparse(X) or isinstance(X, cp.ndarray)):
            mask = mask.get()
        if (cpissparse(X) or issparse(X)) and X.format == "coo":
            X = _mask_coo(X, mask)
        elif isspmatrix_csr(X) or isspmatrix_csc(X):
            from ._sparse_pca._helper import _prepare_csr

            X = _prepare_csr(X)[:, mask]
        else:
            X = X[:, mask]

    if n_comps is None:
        n_comps = min(settings.N_PCS, max(1, min(X.shape) - 1))

    # Auto-select sparse solver based on matrix dimensions
    # Lanczos is faster for large feature counts (>8000)
    # Covariance is faster for smaller matrices due to optimized kernels
    if svd_solver is None and (cpissparse(X) or issparse(X)):
        n_vars = X.shape[1]
        if n_vars > 8000:
            svd_solver = "lanczos"
        else:
            svd_solver = "covariance_eigh"

    if isinstance(X, DaskArray):
        if svd_solver is None:
            svd_solver = "covariance_eigh"
        if isinstance(X._meta, cp.ndarray) and svd_solver != "covariance_eigh" and zero_center:
            pca_func, X_pca = _run_cuml_pca_dask(X, n_comps, svd_solver=svd_solver)
        else:
            pca_func, X_pca = _run_covariance_pca(X, n_comps, zero_center)

    elif zero_center:
        if chunked:
            pca_func, X_pca = _run_chunked_pca(X, n_comps, chunk_size)
        elif svd_solver == "covariance_eigh" or cpissparse(X) or issparse(X):
            if svd_solver in ("lanczos", "randomized"):
                pca_func, X_pca = _run_sparse_svd_pca(
                    X,
                    n_comps,
                    svd_solver,
                    zero_center=zero_center,
                    rng=rng,
                    n_oversamples=kwargs.get("n_oversamples"),
                    n_iter=kwargs.get("n_iter"),
                )
            else:
                pca_func, X_pca = _run_covariance_pca(X, n_comps, zero_center)
        else:
            pca_func, X_pca = _run_cuml_pca(X, n_comps, svd_solver=svd_solver)

    else:  # not zero_center
        if cpissparse(X) or issparse(X):
            if svd_solver in ("lanczos", "randomized"):
                pca_func, X_pca = _run_sparse_svd_pca(
                    X,
                    n_comps,
                    svd_solver,
                    zero_center=zero_center,
                    rng=rng,
                    n_oversamples=kwargs.get("n_oversamples"),
                    n_iter=kwargs.get("n_iter"),
                )
            else:
                pca_func, X_pca = _run_covariance_pca(X, n_comps, zero_center)
        else:
            pca_func, X_pca = _run_cuml_tsvd(X, n_comps, svd_solver=svd_solver)

    if isinstance(dtype, Default):
        dtype = X_pca.dtype.name if X_pca.dtype.kind == "c" else "float32"
    score_dtype = np.dtype(dtype)
    if X_pca.dtype != score_dtype:
        X_pca = X_pca.astype(score_dtype)

    return pca_func, X_pca, mask


def _as_numpy(X):
    if isinstance(X, cp.ndarray):
        return X.get()
    else:
        return X


def _run_covariance_pca(X, n_comps, zero_center):
    from ._sparse_pca._helper import _to_csr
    from ._sparse_pca._sparse_pca import CovariancePCA

    # CovariancePCA checks the feature count only for in-memory dense inputs.
    if (issparse(X) or cpissparse(X) or isinstance(X, DaskArray)) and not 1 <= n_comps <= X.shape[1]:
        raise ValueError(
            f"n_comps must be between 1 and the number of selected features ({X.shape[1]}), got {n_comps}."
        )

    model = CovariancePCA(n_components=n_comps, zero_center=zero_center)
    if isinstance(X, DaskArray):
        return model, model.fit_transform(X)
    if issparse(X):
        # Keep COO duplicates separate until the stable, double-precision CSR sum.
        X = coo_matrix(X) if X.format == "coo" else X_to_GPU(X.tocsr())
    elif not (cpissparse(X) or isinstance(X, cp.ndarray)):
        X = cp.asarray(X)
    with X.data.device:
        return model, model.fit_transform(_to_csr(X) if cpissparse(X) else X)


def _run_sparse_svd_pca(
    X,
    n_comps,
    svd_solver,
    *,
    zero_center: bool = True,
    rng: np.random.Generator,
    n_oversamples: int | None = None,
    n_iter: int | None = None,
):
    """Run PCA using SVD solvers (lanczos, randomized)."""
    from ._sparse_pca._csr_canonical import _upload_csr
    from ._sparse_pca._sparse_svd_pca import PCA_sparse_svd

    if not 1 <= n_comps <= min(X.shape):
        raise ValueError(f"n_comps must be between 1 and the smaller matrix dimension ({min(X.shape)}), got {n_comps}.")
    if issparse(X):
        # SciPy's COO-to-CSR conversion would sum duplicates in the input dtype.
        X = coo_matrix(X) if X.format == "coo" else _upload_csr(X.tocsr())

    # Build kwargs for PCA_sparse_svd
    kwargs = {
        "n_components": n_comps,
        "svd_solver": svd_solver,
        "zero_center": zero_center,
        "rng": rng,
    }
    if n_oversamples is not None:
        kwargs["n_oversamples"] = n_oversamples
    if n_iter is not None:
        kwargs["n_iter"] = n_iter

    pca_func = PCA_sparse_svd(**kwargs)
    X_pca = pca_func.fit_transform(X)
    return pca_func, X_pca


def _chunked_coo_to_csr(X):
    if cpissparse(X):
        from ._sparse_pca._helper import _canonical_csr, _to_csr

        return _canonical_csr(_to_csr(X))
    if X.has_canonical_format:
        return X.tocsr()
    # SciPy's COO astype can reduce duplicates before conversion. Sort
    # stably and widen just the values so CSR sums them in input order.
    order = np.lexsort((X.col, X.row))
    entries = X.data[order], (X.row[order], X.col[order])
    wide = type(X)(entries, shape=X.shape, dtype=np.result_type(X.dtype, np.float64))
    return wide.tocsr().astype(X.dtype, copy=False)


def _run_chunked_pca(X, n_comps, chunk_size):
    if not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer when chunked=True.")

    from cuml.decomposition import IncrementalPCA

    # COO does not support row slicing. Keep host inputs on the host
    # and coalesce duplicates in double precision before fitting.
    if (issparse(X) or cpissparse(X)) and X.format == "coo":
        X = _chunked_coo_to_csr(X)

    pca_func = IncrementalPCA(n_components=n_comps, output_type="numpy", batch_size=chunk_size)
    pca_func.fit(X)

    X_pca = np.empty((X.shape[0], n_comps), dtype=pca_func.components_.dtype)
    n_batches = math.ceil(X.shape[0] / chunk_size)
    for batch in range(n_batches):
        start_idx = batch * chunk_size
        stop_idx = min(batch * chunk_size + chunk_size, X.shape[0])
        chunk = X[start_idx:stop_idx, :]
        X_pca[start_idx:stop_idx] = pca_func.transform(chunk)

    return pca_func, X_pca


def _run_cuml_pca(X, n_comps, *, svd_solver: str | None):
    from cuml.decomposition import PCA

    if svd_solver is None or svd_solver == "covariance_eigh":
        svd_solver = "auto"
    pca_func = PCA(
        n_components=n_comps,
        svd_solver=svd_solver,
        output_type="numpy",
    )
    X_pca = pca_func.fit_transform(X)
    return pca_func, X_pca


def _run_cuml_tsvd(X, n_comps, *, svd_solver: str | None = None):
    from cuml.decomposition import TruncatedSVD

    if svd_solver is None:
        svd_solver = "auto"
    pca_func = TruncatedSVD(
        n_components=n_comps,
        algorithm=svd_solver,
        output_type="numpy",
    )
    X_pca = pca_func.fit_transform(X)
    return pca_func, X_pca


def _run_cuml_pca_dask(X, n_comps, *, svd_solver: str):
    from cuml.dask.decomposition import PCA

    pca_func = PCA(n_components=n_comps, svd_solver=svd_solver, whiten=False)
    X_pca = pca_func.fit_transform(X)
    # cuml-issue #5883
    X_pca = X_pca.compute_chunk_sizes()
    return pca_func, X_pca

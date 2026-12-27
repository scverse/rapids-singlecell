from __future__ import annotations

from collections.abc import Mapping

import cupy as cp
import scipy.sparse as cpu_sparse
from cupyx.scipy.sparse import issparse, isspmatrix_csc, isspmatrix_csr

from rapids_singlecell._compat import DaskArray
from rapids_singlecell._keys import _embedding_keys, _existing_preset_keys
from rapids_singlecell._settings import settings
from rapids_singlecell.get._out import _resolve_obs
from rapids_singlecell.get._utils import GraphAcc, LayerAcc, _get_arr
from rapids_singlecell.preprocessing._utils import _sum_dask_partials

from . import pca


def _validate_init_pos(init_coords):
    """Coerce a user-supplied `init_pos` array to a 2D cupy float32 array.

    Replaces the previous use of ``cuml.thirdparty_adapters.check_array``, which was
    removed in cuml 26.06.
    """
    if cpu_sparse.issparse(init_coords) or issparse(init_coords):
        raise ValueError("Sparse `init_pos` is not supported.")
    arr = cp.asarray(init_coords, dtype=cp.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D `init_pos`, got {arr.ndim}D array.")
    return arr


def _choose_representation(adata, use_rep=None, n_pcs=None, *, use=None, force_pca=False):
    """Get the representation `use` (an accessor) or the deprecated `use_rep` (`'X'` or an `.obsm` key) points to."""
    if use is not None:
        if use_rep is not None:
            raise TypeError("Pass either `use` or `use_rep`, not both.")
        use = _resolve_obs(use)
        if isinstance(use, LayerAcc):
            return _get_arr(adata, use)
        use_rep = use.k
        if use_rep not in adata.obsm:  # unlike `use_rep='X'`, `A.obsm['X']` never means `.X`
            raise KeyError(use_rep)
    if n_pcs == 0:
        if use is not None or use_rep not in (None, "X"):
            raise ValueError("`n_pcs=0` selects `.X` and cannot be combined with an explicit `.obsm` representation.")
        if (X := adata.X) is None:
            raise ValueError("`n_pcs=0` requires `adata.X`.")
        return X
    if use_rep is None:
        if force_pca or adata.n_vars > settings.N_PCS or adata.X is None:
            pca_keys = _existing_preset_keys(adata, "pca")
            if pca_keys is not None:
                pca_key = pca_keys.obsm
                if n_pcs is not None and n_pcs > adata.obsm[pca_key].shape[1]:
                    raise ValueError(
                        f"`{pca_key}` does not have enough PCs. Rerun `rsc.pp.pca` with adjusted `n_comps`."
                    )
                X = adata.obsm[pca_key][:, :n_pcs]
            elif adata.X is None:
                raise ValueError(
                    "`adata.X` is missing and no PCA embedding was found in `.obsm`. "
                    "Provide `adata.X` or select an existing representation with `use`."
                )
            else:
                # PCA sizes its default to the observations and the selected features.
                pca(adata, n_comps=n_pcs)
                X = adata.obsm[_embedding_keys("pca").obsm][:, :n_pcs]
        else:
            X = adata.X
    else:
        if use_rep in adata.obsm.keys() and n_pcs is not None:
            if n_pcs > adata.obsm[use_rep].shape[1]:
                raise ValueError(
                    f"{use_rep} does not have enough Dimensions. Provide a "
                    "Representation with equal or more dimensions than"
                    "`n_pcs` or lower `n_pcs` "
                )
            X = adata.obsm[use_rep][:, :n_pcs]
        elif use_rep in adata.obsm.keys() and n_pcs is None:
            X = adata.obsm[use_rep]
        elif use_rep == "X":
            X = adata.X
        else:
            raise ValueError(f"Did not find {use_rep} in `.obsm.keys()`. You need to compute it first.")
    return X


def _neighbors(adata, use=None, neighbors_key=None) -> dict:
    """The `.uns` entry of the neighbors around the graph `use` (or of the deprecated `neighbors_key`).

    Adds the matrices as `connectivities` and `distances` (`None` if missing).
    For `use=A.obsp[g]`, the entry is the one whose `connectivities_key` is `g`, else the distances
    are where `pp.neighbors(out=A.obsp[g])` puts them.
    """
    if use is not None:
        if neighbors_key is not None:
            raise TypeError("Pass either `use` or `neighbors_key`, not both.")
        graph = _resolve_obs(use, kinds=(GraphAcc,)).k
        for key in dict.fromkeys([graph, "neighbors", *adata.uns]):
            entry = adata.uns.get(key)
            if (
                isinstance(entry, Mapping)
                and entry.get("connectivities_key", key == "neighbors" and "connectivities") == graph
            ):
                break
        else:
            entry = {"distances_key": "distances" if graph == "connectivities" else f"{graph}_distances"}
        entry = {**entry, "connectivities_key": graph}
    else:
        key = neighbors_key or "neighbors"
        if key not in adata.uns:
            raise ValueError(f"Did not find .uns[{key!r}]. Run `pp.neighbors` first.")
        entry = {"connectivities_key": "connectivities", "distances_key": "distances", **adata.uns[key]}
    if (conns_key := entry["connectivities_key"]) not in adata.obsp:
        raise ValueError(f"Did not find .obsp[{conns_key!r}]. Run `pp.neighbors` first.")
    dists_key = entry.get("distances_key")
    return entry | {
        "connectivities": adata.obsp[conns_key],
        "distances": adata.obsp[dists_key] if dists_key in adata.obsp else None,
    }


def _use_graph(adata, use=None, *, adjacency=None, obsp=None, neighbors_key=None):
    """Choose the connectivities from `use`, or the deprecated `adjacency`/`obsp`/`neighbors_key`."""
    if (adjacency is not None) + (obsp is not None) + (use is not None) > 1:
        raise TypeError("Pass only one of `use`, `obsp`, or `adjacency`.")
    if adjacency is not None:
        return adjacency
    if obsp is not None:
        if neighbors_key is not None:
            raise TypeError("Pass either `obsp` or `neighbors_key`, not both.")
        return adata.obsp[obsp]
    return _neighbors(adata, use, neighbors_key)["connectivities"]


def _sparse_nan_sums(X, axis, mask):
    from rapids_singlecell._cuda import _nanmean_cuda as _nm

    length = X.shape[1 - axis]
    sums = cp.zeros(length, dtype=cp.float64)
    nans = cp.zeros(length, dtype=cp.int32)
    if X.nnz:
        compressed_axis = 0 if isspmatrix_csr(X) else 1
        minor = X.shape[1 - compressed_axis]
        if mask is None:
            mask = cp.ones(minor, dtype=cp.bool_)
        stream = cp.cuda.get_current_stream().ptr
        if axis != compressed_axis:
            _nm.nan_mean_major(
                X.indptr, X.indices, X.data, means=sums, nans=nans, mask=mask, major=length, minor=minor, stream=stream
            )
        else:
            _nm.nan_mean_minor(X.indices, X.data, means=sums, nans=nans, mask=mask, nnz=X.nnz, stream=stream)
    return cp.stack((sums, nans))


def _dense_nan_sums(X, axis):
    return cp.stack((cp.nansum(X, axis=axis, dtype=cp.float64), cp.isnan(X).sum(axis=axis)))


def _nan_mean(X, axis=0, *, mask=None):
    if axis not in (0, 1):
        raise ValueError("axis must be either 0 or 1")
    is_dask = isinstance(X, DaskArray)
    meta = X._meta if is_dask else X
    if not (isinstance(meta, cp.ndarray) or isspmatrix_csc(meta) or isspmatrix_csr(meta)):
        raise ValueError("Expected a CuPy dense, CSR or CSC matrix, or a Dask array of such chunks.")

    # CSC and dense blocks can select genes directly. CSR kernels mask the stored column indices.
    if mask is not None and not isspmatrix_csr(meta):
        X = X[:, cp.asnumpy(mask) if is_dask else mask]
        mask = None
    n_features = X.shape[axis] if axis == 0 or mask is None else int(mask.sum())

    if isinstance(meta, cp.ndarray):
        if not is_dask:
            return cp.nanmean(X, axis=axis, dtype=cp.float64)
        sums, nans = _sum_dask_partials(X, axis, _dense_nan_sums, axis)
    else:
        if mask is not None:
            mask = cp.asarray(mask)
        if is_dask:
            import dask.array as da

            block_mask = None if mask is None else da.from_array(mask, chunks=X.chunks[1])
            sums, nans = _sum_dask_partials(X, axis, _sparse_nan_sums, axis, block_mask)
        else:
            sums, nans = _sparse_nan_sums(X, axis, mask)
    mean = sums / (n_features - nans)
    if axis == 0 and mask is not None:
        mean = mean[cp.asnumpy(mask) if is_dask else mask]
    return mean

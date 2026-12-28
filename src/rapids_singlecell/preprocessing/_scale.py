from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict, Union

import cupy as cp
import dask
import dask.array as da
import numpy as np
from anndata import AnnData
from cupyx.scipy import sparse
from scanpy._utils import view_to_actual
from scverse_misc import Deprecation, deprecated_arg

from rapids_singlecell._compat import (
    DaskArray,
    _meta_dense,
)
from rapids_singlecell._settings import Default, resolve_default
from rapids_singlecell.get import _check_mask, _get_arr
from rapids_singlecell.get._out import (
    DEPR_INPLACE,
    DEPR_USE,
    _legacy_out,
    _mask_arg,
    _out_dests,
    _use_args,
    _write_dests,
    deprecated_copy,
)
from rapids_singlecell.get._utils import AdRef
from rapids_singlecell.preprocessing._utils import (
    _as_float_counts,
    _check_gpu_X,
    _get_mean_var,
    _sparse_to_dense,
)

if TYPE_CHECKING:
    from rapids_singlecell._utils import ArrayTypesDask
    from rapids_singlecell.get._utils import LayerAcc, MultiAcc


class ScaleResult(NamedTuple):
    """Outputs of :func:`~rapids_singlecell.pp.scale`."""

    scaled: Any
    """The scaled matrix."""
    mean: Any
    """Means per variable before scaling."""
    std: Any
    """Standard deviations per variable before scaling."""


class ScaleOut(TypedDict, total=False):
    """Where a mapping `out` of :func:`~rapids_singlecell.pp.scale` writes each output."""

    scaled: LayerAcc | MultiAcc | str
    mean: AdRef | str
    std: AdRef | str


@deprecated_arg("mask_obs", Deprecation("0.19.0", "Use `mask` instead."))
@deprecated_arg("layer", DEPR_USE)
@deprecated_arg("obsm", DEPR_USE)
@deprecated_arg("inplace", DEPR_INPLACE)
@deprecated_copy
def scale(
    data: AnnData | ArrayTypesDask,
    *,
    zero_center: bool | Default = Default(("scale", "zero_center")),
    max_value: float | None = None,
    use: LayerAcc | MultiAcc | str | None = None,
    out: LayerAcc | MultiAcc | str | ScaleOut | bool = False,
    mask: np.ndarray | AdRef | str | None = None,
    # deprecated
    copy: bool = False,
    layer: str | None = None,
    obsm: str | None = None,
    mask_obs: np.ndarray | str | None = None,
    inplace: bool = True,
) -> Union[AnnData, ScaleResult, sparse.spmatrix, cp.ndarray, None]:  # noqa: UP007
    """
    Scales matrix to unit variance and clips values

    Parameters
    ----------
        data
            The (annotated) data matrix of shape `n_obs` × `n_vars`. Rows correspond
            to cells and columns to genes. If a matrix is passed instead of an
            :class:`~anndata.AnnData` object, the scaled matrix is returned.

        zero_center
            If `False`, omit zero-centering variables, which allows to handle sparse
            input efficiently.

        max_value
            Clip (truncate) to this value after scaling. If `None`, do not clip.

        use
            Which matrix to scale, e.g. `A.X`, `A.layers['counts']` or `A.obsm['x']`.
            Strings are resolved by :meth:`anndata.acc.AdAcc.resolve`, e.g. `'layers.counts'`.

        out
            Where to write the outputs. A single accessor writes `scaled` to it,
            a mapping (:class:`~rapids_singlecell.pp.ScaleOut`) writes only the outputs it names,
            e.g. `{'scaled': A.layers['scaled'], 'mean': A.var['m']}`.
            If `True`, they are returned as a :class:`~rapids_singlecell.pp.ScaleResult`.
            If `False`, `scaled` is written to the place `use` reads from and `mean`/`std`
            to `.var['mean']`/`.var['std']` (`.var['mean of {mask}']` or `.var['mean with mask']`
            if `mask` is given; not written if `use` is an `.obsm` array).

        mask
            Restrict both the derivation of scaling parameters and the scaling itself
            to a certain set of observations: a boolean array or a reference like `A.obs['m']`
            (strings are resolved, e.g. `'obs.m'`). Masked scaling without zero centering
            converts an in-memory CSC matrix to CSR and preserves CSC on Dask chunks.
        copy
            If `True`, return a scaled copy of the input AnnData or matrix.
        layer
            Input layer name, e.g. `layer='counts'` is equivalent to `use=A.layers['counts']`.
        obsm
            Key of a matrix in `.obsm`, e.g. `obsm='pca'` is equivalent to `use=A.obsm['pca']`.
        mask_obs
            Boolean observation mask or name of a column in `.obs`, e.g. `mask_obs='selected'` selects
            `mask=A.obs['selected']`.
        inplace
            If `False`, return the scaled matrix. For AnnData input, `scale(data, out=True).scaled` returns this matrix.

    Returns
    -------
    The scaled matrix for array input or `inplace=False`, a :class:`~rapids_singlecell.pp.ScaleResult` for `out=True`,
    a modified AnnData copy for `copy=True`, or `None` when writing in place.

    """
    zero_center = resolve_default(zero_center)
    if zero_center is None:
        raise TypeError("scale() missing 1 required keyword argument: 'zero_center'")

    mask = _mask_arg(mask, mask_obs, dim="obs")

    if not isinstance(data, AnnData):
        if layer is not None or obsm is not None or use is not None or out is not False:
            raise ValueError("`use` and `out` can only be used with an AnnData object.")
        X = data
        _check_gpu_X(X, allow_dask=True, allow_dense_gene_chunks=True)
        X, _, _ = _scale_dispatch(
            X,
            mask_obs=_check_mask(X, mask, "obs"),
            zero_center=zero_center,
            inplace=inplace and not copy,
            max_value=max_value,
        )
        return X

    adata = data
    out = _legacy_out(out, "inplace", None if inplace else True)
    src = _use_args(use, layer=layer, obsm=obsm)
    str_mean_std = ("mean", "std")
    if mask is not None:
        if isinstance(mask, str | AdRef):
            str_mean_std = (f"mean of {mask}", f"std of {mask}")
        else:
            str_mean_std = ("mean with mask", "std with mask")
        mask = _check_mask(adata, mask, "obs")
    on_var = "obsm" not in src
    dests = _out_dests(
        out,
        None,
        dests=lambda _: ScaleResult(src, *({"var": k} if on_var else None for k in str_mean_std)),
        kinds=ScaleResult({"layer", "obsm"}, {"var"}, {"var"}),
    )
    view_to_actual(adata)

    X = _get_arr(adata, dim="obs", **src)
    _check_gpu_X(X, allow_dask=True, allow_dense_gene_chunks=True)

    X, means, std = _scale_dispatch(
        X,
        mask_obs=mask,
        zero_center=zero_center,
        # scaling is in-place, so leave the source alone unless we write back over it
        inplace=dests is not True and dests[1].scaled == src,
        max_value=max_value,
    )
    vals = ScaleResult(X, means, std)
    if dests is True:
        return vals if inplace else X  # the deprecated `inplace=False` returns the matrix alone
    _write_dests(adata, vals, dests[1])
    return None


def _scale_dispatch(X, *, mask_obs, zero_center, inplace, max_value):
    X = _as_float_counts(X)
    if isinstance(X, DaskArray):
        return _scale_dask(
            X,
            mask_obs=mask_obs,
            zero_center=zero_center,
            max_value=max_value,
        )
    elif isinstance(X, cp.ndarray):
        return _scale_array(
            X,
            mask_obs=mask_obs,
            zero_center=zero_center,
            inplace=inplace,
            max_value=max_value,
        )
    elif isinstance(X, sparse.csr_matrix):
        return _scale_sparse_csr(
            X,
            mask_obs=mask_obs,
            zero_center=zero_center,
            inplace=inplace,
            max_value=max_value,
        )
    elif isinstance(X, sparse.csc_matrix):
        return _scale_sparse_csc(
            X,
            mask_obs=mask_obs,
            zero_center=zero_center,
            inplace=inplace,
            max_value=max_value,
        )
    else:
        raise TypeError(f"Unsupported array type for scaling: {type(X)}")


def _scale_array(
    X,
    *,
    mask_obs=None,
    zero_center=True,
    inplace=True,
    max_value=None,
    mean=None,
    std=None,
):
    if not inplace:
        X = X.copy()
    if mean is None or std is None:
        if mask_obs is None:
            mean, var = _get_mean_var(X)
        else:
            mean, var = _get_mean_var(X[mask_obs, :])
        std = cp.sqrt(var)
        std[std == 0] = 1
    mask_array = None if mask_obs is None else cp.asarray(mask_obs, dtype=cp.int32)
    X = cp.ascontiguousarray(X)

    max_value = _get_max_value(max_value, X.dtype)
    mean = mean.astype(X.dtype, copy=False)
    std = std.astype(X.dtype, copy=False)
    from rapids_singlecell._cuda import _scale_cuda as _sc

    if zero_center:
        _sc.dense_scale_center_diff(
            X,
            mean,
            std,
            mask_array,
            clipper=float(max_value),
            nrows=int(X.shape[0]),
            ncols=int(X.shape[1]),
            stream=cp.cuda.get_current_stream().ptr,
        )
    else:
        _sc.dense_scale_diff(
            X,
            std,
            mask_array,
            clipper=float(max_value),
            nrows=int(X.shape[0]),
            ncols=int(X.shape[1]),
            stream=cp.cuda.get_current_stream().ptr,
        )

    return X, mean, std


def _scale_sparse_zero_center(X, *, mask_obs=None, max_value=None):
    """Compute mean/var on sparse X before densifying, fusing fill+scatter when possible."""
    if mask_obs is None:
        mean, var = _get_mean_var(X)
    else:
        mean, var = _get_mean_var(X[mask_obs, :])
    std = cp.sqrt(var)
    std[std == 0] = 1
    mean = cp.ascontiguousarray(mean, dtype=X.dtype)
    std = cp.ascontiguousarray(std, dtype=X.dtype)
    max_val = _get_max_value(max_value, X.dtype)

    if mask_obs is None and X.has_canonical_format:
        from rapids_singlecell._cuda import _scale_cuda as _sc

        out = cp.empty(X.shape, dtype=X.dtype, order="C")
        _sc.sparse_scale_center_dense(
            X.indptr,
            X.indices,
            X.data,
            mean,
            std,
            out,
            clipper=float(max_val),
            nrows=int(X.shape[0]),
            ncols=int(X.shape[1]),
            is_csr=sparse.isspmatrix_csr(X),
            stream=cp.cuda.get_current_stream().ptr,
        )
        return out, mean, std

    dense = _sparse_to_dense(X, order="C")
    return _scale_array(
        dense,
        mask_obs=mask_obs,
        zero_center=True,
        inplace=True,
        max_value=max_value,
        mean=mean,
        std=std,
    )


def _scale_sparse_csc(X, *, mask_obs=None, zero_center=True, inplace=True, max_value=None):
    if zero_center:
        return _scale_sparse_zero_center(X, mask_obs=mask_obs, max_value=max_value)
    elif mask_obs is not None:
        X = X.tocsr()
        return _scale_sparse_csr(
            X,
            mask_obs=mask_obs,
            zero_center=zero_center,
            inplace=True,
            max_value=max_value,
        )
    else:
        if not inplace:
            X = X.copy()

        mean, var = _get_mean_var(X)
        std = cp.sqrt(var)
        std[std == 0] = 1
        max_val = _get_max_value(max_value, X.dtype)
        std = std.astype(X.dtype, copy=False)
        from rapids_singlecell._cuda import _scale_cuda as _sc

        _sc.csc_scale_diff(
            X.indptr,
            X.data,
            std,
            clipper=float(max_val),
            ncols=X.shape[1],
            stream=cp.cuda.get_current_stream().ptr,
        )

        return X, mean, std


def _scale_sparse_csr(X, *, mask_obs=None, zero_center=True, inplace=True, max_value=None):
    if zero_center:
        return _scale_sparse_zero_center(X, mask_obs=mask_obs, max_value=max_value)
    else:
        if not inplace:
            X = X.copy()
        if mask_obs is None:
            mean, var = _get_mean_var(X)
            mask_array = None
        else:
            mean, var = _get_mean_var(X[mask_obs, :])
            mask_array = cp.asarray(mask_obs, dtype=cp.int32)
        std = cp.sqrt(var)
        std[std == 0] = 1

        max_value = _get_max_value(max_value, X.dtype)
        std = std.astype(X.dtype, copy=False)
        from rapids_singlecell._cuda import _scale_cuda as _sc

        _sc.csr_scale_diff(
            X.indptr,
            X.indices,
            X.data,
            std,
            mask_array,
            clipper=float(max_value),
            nrows=X.shape[0],
            stream=cp.cuda.get_current_stream().ptr,
        )

        return X, mean, std


def _scale_dask(X, *, mask_obs=None, zero_center=True, max_value=None):
    mean, var = dask.compute(*_get_mean_var(X if mask_obs is None else X[mask_obs, :]))
    std = cp.sqrt(var)
    std[std == 0] = 1
    mask_array = cp.ones(X.shape[0], dtype=cp.int32) if mask_obs is None else cp.asarray(mask_obs, dtype=cp.int32)

    result = da.blockwise(
        _scale_block,
        "ij",
        X,
        "ij",
        da.from_array(mask_array, chunks=(X.chunks[0],)),
        "i",
        da.from_array(mean.astype(X.dtype), chunks=(X.chunks[1],)),
        "j",
        da.from_array(std.astype(X.dtype), chunks=(X.chunks[1],)),
        "j",
        zero_center=zero_center,
        masked=mask_obs is not None,
        max_value=float(_get_max_value(max_value, X.dtype)),
        meta=_meta_dense(X.dtype) if zero_center else X._meta,
        dtype=X.dtype,
    )
    return result, mean, std


def _scale_block(block, mask, mean, std, *, zero_center, masked, max_value):
    from rapids_singlecell._cuda import _scale_cuda as _sc

    stream = cp.cuda.get_current_stream().ptr
    mask_arg = mask if masked else None
    if zero_center and sparse.issparse(block):
        if not masked and block.has_canonical_format:
            out = cp.empty(block.shape, dtype=block.dtype, order="C")
            _sc.sparse_scale_center_dense(
                block.indptr,
                block.indices,
                block.data,
                mean,
                std,
                out,
                clipper=max_value,
                nrows=int(block.shape[0]),
                ncols=int(block.shape[1]),
                is_csr=sparse.isspmatrix_csr(block),
                stream=stream,
            )
            return out
        block = _sparse_to_dense(block, order="C")
    elif sparse.isspmatrix_csc(block):
        result = block.copy()
        if result.nnz == 0:
            return result
        _sc.csc_scale_diff(result.indptr, result.data, std, clipper=max_value, ncols=result.shape[1], stream=stream)
        if masked:
            cp.copyto(result.data, block.data, where=mask[result.indices] == 0)
        return result
    elif sparse.isspmatrix_csr(block):
        result = block.copy()
        _sc.csr_scale_diff(
            result.indptr,
            result.indices,
            result.data,
            std,
            mask_arg,
            clipper=max_value,
            nrows=result.shape[0],
            stream=stream,
        )
        return result
    else:
        block = block.copy(order="C")

    kernel = _sc.dense_scale_center_diff if zero_center else _sc.dense_scale_diff
    params = (mean, std) if zero_center else (std,)
    kernel(block, *params, mask_arg, clipper=max_value, nrows=block.shape[0], ncols=block.shape[1], stream=stream)
    return block


def _get_max_value(val, dtype):
    if val is None:
        val = np.inf
    if dtype == cp.float32:
        val = cp.float32(val)
    else:
        val = cp.float64(val)
    return val

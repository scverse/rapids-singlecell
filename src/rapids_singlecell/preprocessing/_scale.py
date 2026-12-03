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
    _meta_sparse,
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
            (strings are resolved, e.g. `'obs.m'`). If the matrix is in csc format and a mask is provided,
            the matrix will be transformed to csr format.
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
        _check_gpu_X(X, allow_dask=True)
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
    _check_gpu_X(X, allow_dask=True)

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
    if X.dtype.kind in "iu":
        X = X.astype(cp.float64)
    if isinstance(X, DaskArray):
        return _scale_dask(
            X,
            mask_obs=mask_obs,
            zero_center=zero_center,
            inplace=inplace,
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


def _scale_array(X, *, mask_obs=None, zero_center=True, inplace=True, max_value=None):
    if not inplace:
        X = X.copy()
    if mask_obs is None:
        mean, var = _get_mean_var(X)
        mask_array = cp.ones(X.shape[0], dtype=cp.int32)

    else:
        mean, var = _get_mean_var(X[mask_obs, :])
        mask_array = cp.array(mask_obs).astype(cp.int32)
    X = cp.ascontiguousarray(X)

    std = cp.sqrt(var)
    std[std == 0] = 1
    max_value = _get_max_value(max_value, X.dtype)
    mean = mean.astype(X.dtype)
    std = std.astype(X.dtype)
    if zero_center:
        from rapids_singlecell._cuda import _scale_cuda as _sc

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
        from rapids_singlecell._cuda import _scale_cuda as _sc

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


def _scale_sparse_csc(X, *, mask_obs=None, zero_center=True, inplace=True, max_value=None):
    if zero_center:
        X = _sparse_to_dense(X, order="C")
        # inplace is True because we copied with `toarray`
        return _scale_array(
            X,
            mask_obs=mask_obs,
            zero_center=zero_center,
            inplace=True,
            max_value=max_value,
        )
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
        std = std.astype(X.dtype)
        from rapids_singlecell._cuda import _scale_cuda as _sc

        _sc.csc_scale_diff(
            X.indptr,
            X.data,
            std,
            ncols=X.shape[1],
            stream=cp.cuda.get_current_stream().ptr,
        )
        if max_value is not None:
            X.data = cp.clip(X.data, a_min=None, a_max=max_value)

        return X, mean, std


def _scale_sparse_csr(X, *, mask_obs=None, zero_center=True, inplace=True, max_value=None):
    if zero_center:
        X = _sparse_to_dense(X, order="C")
        # inplace is True because we copied with `toarray`
        return _scale_array(
            X,
            mask_obs=mask_obs,
            zero_center=zero_center,
            inplace=True,
            max_value=max_value,
        )
    else:
        if not inplace:
            X = X.copy()
        if mask_obs is None:
            mean, var = _get_mean_var(X)
            mask_array = cp.ones(X.shape[0], dtype=cp.int32)

        else:
            mean, var = _get_mean_var(X[mask_obs, :])
            mask_array = cp.array(mask_obs).astype(cp.int32)
        std = cp.sqrt(var)
        std[std == 0] = 1

        max_value = _get_max_value(max_value, X.dtype)
        std = std.astype(X.dtype)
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


def _scale_dask(X, *, mask_obs=None, zero_center=True, inplace=True, max_value=None):
    if not inplace:
        X = X.copy()
    mean, var = dask.compute(*_get_mean_var(X[mask_obs if mask_obs is not None else slice(None), :]))
    if mask_obs is None:
        mask_array = cp.ones(X.shape[0], dtype=cp.int32)
    else:
        mask_array = cp.array(mask_obs).astype(cp.int32)
    std = cp.sqrt(var)
    std[std == 0] = 1
    max_value = _get_max_value(max_value, X.dtype)

    mask_array = da.from_array(mask_array, chunks=(X.chunks[0],), meta=_meta_dense(mask_array.dtype))

    if isinstance(X._meta, sparse.csr_matrix) and zero_center:

        def __dense(X_part):
            dense = _sparse_to_dense(X_part, order="C")
            return dense

        X = X.map_blocks(
            lambda x: __dense(x),
            dtype=X.dtype,
            meta=_meta_dense(X.dtype),
        )
        scale = _scale_dask_array_zc
    elif isinstance(X._meta, sparse.csr_matrix) and not zero_center:
        scale = _scale_sparse_csr_dask
    elif isinstance(X._meta, cp.ndarray) and zero_center:
        scale = _scale_dask_array_zc
    elif isinstance(X._meta, cp.ndarray) and not zero_center:
        scale = _scale_dask_array_nzc
    else:
        raise ValueError("Invalid `._meta` type only supports `cupyx.scipy.sparse.csr_matrix` and `cp.ndarray`")
    return scale(X, mask_array=mask_array, mean=mean, std=std, max_value=max_value)


def _scale_dask_array_zc(X, *, mask_array, mean, std, max_value):
    from rapids_singlecell._cuda import _scale_cuda as _sc

    mean_ = mean.astype(X.dtype)
    std_ = std.astype(X.dtype)

    def __scale_kernel_center(X_part, mask_part):
        _sc.dense_scale_center_diff(
            X_part,
            mean_,
            std_,
            mask_part,
            clipper=float(max_value),
            nrows=X_part.shape[0],
            ncols=X_part.shape[1],
            stream=cp.cuda.get_current_stream().ptr,
        )
        return X_part

    X = da.blockwise(
        __scale_kernel_center,
        "ij",
        X,
        "ij",
        mask_array,
        "i",
        meta=_meta_dense(X.dtype),
        dtype=X.dtype,
    )
    return X, mean, std


def _scale_dask_array_nzc(X, *, mask_array, mean, std, max_value):
    from rapids_singlecell._cuda import _scale_cuda as _sc

    std_ = std.astype(X.dtype)

    def __scale_kernel(X_part, mask_part):
        _sc.dense_scale_diff(
            X_part,
            std_,
            mask_part,
            clipper=float(max_value),
            nrows=X_part.shape[0],
            ncols=X_part.shape[1],
            stream=cp.cuda.get_current_stream().ptr,
        )

        return X_part

    X = da.blockwise(
        __scale_kernel,
        "ij",
        X,
        "ij",
        mask_array,
        "i",
        meta=_meta_dense(X.dtype),
        dtype=X.dtype,
    )
    return X, mean, std


def _scale_sparse_csr_dask(X, *, mask_array, mean, std, max_value):
    from rapids_singlecell._cuda import _scale_cuda as _sc

    std_ = std.astype(X.dtype)

    def __scale_kernel_csr(X_part, mask_part):
        _sc.csr_scale_diff(
            X_part.indptr,
            X_part.indices,
            X_part.data,
            std_,
            mask_part,
            clipper=float(max_value),
            nrows=X_part.shape[0],
            stream=cp.cuda.get_current_stream().ptr,
        )
        return X_part

    X = da.blockwise(
        __scale_kernel_csr,
        "ij",
        X,
        "ij",
        mask_array,
        "i",
        meta=_meta_sparse(X.dtype),
        dtype=X.dtype,
    )
    return X, mean, std


def _get_max_value(val, dtype):
    if val is None:
        val = np.inf
    if dtype == cp.float32:
        val = cp.float32(val)
    else:
        val = cp.float64(val)
    return val

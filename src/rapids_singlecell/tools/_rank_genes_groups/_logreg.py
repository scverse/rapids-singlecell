from __future__ import annotations

from typing import TYPE_CHECKING

import cupy as cp
import cupyx.scipy.sparse as cpsp
import numpy as np

from rapids_singlecell._compat import DaskArray, _meta_dense
from rapids_singlecell._utils import _copy_to_device

from ._utils import _data_device

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._core import _RankGenes


def logreg(rg: _RankGenes, **kwds) -> list[tuple[int, NDArray, None]]:
    """Compute logistic regression scores."""
    n_groups = len(rg.groups_order)
    if n_groups < 2:
        raise ValueError("Logistic regression requires at least two groups.")
    if rg.X.shape[1] == 0:
        raise ValueError("Logistic regression requires at least one gene.")

    if isinstance(rg.X, DaskArray) and (getattr(rg.X._meta, "format", None) == "csc" or rg.X.numblocks[1] != 1):
        # cuML fits on partitions that hold all genes of their cells.
        raise ValueError(
            "`method='logreg'` requires Dask arrays with CSR or dense chunks along cells "
            "and all genes in each chunk; CSC chunks are not supported."
        )

    selected = rg.group_codes < n_groups
    device = cp.cuda.Device().id
    with _data_device(rg.X):
        X = rg.X[selected, :]
    # cuML binds its per-thread handle to the first GPU it runs on, so fit on
    # the caller's GPU instead of moving to the data.
    if isinstance(X, cp.ndarray):
        X = _copy_to_device(X, device)
    elif cpsp.issparse(X) and X.data.device.id != device:
        arrays = (X.data, X.indices, X.indptr)
        X = type(X)(tuple(_copy_to_device(a, device) for a in arrays), shape=X.shape)
    codes = rg.group_codes[selected]

    # Encode multinomial classes in original category order for cuML softmax.
    # groups_order follows the user; coef_ rows are mapped back below.
    cat_order = {str(c): i for i, c in enumerate(rg.labels.cat.categories)}
    canon_key = np.array([cat_order[str(g)] for g in rg.groups_order])
    canon_label = np.empty(n_groups, dtype=np.int64)
    canon_label[np.argsort(canon_key, kind="stable")] = np.arange(n_groups)
    relabel = cp.asarray(canon_label) if isinstance(codes, cp.ndarray) else canon_label
    grouping_logreg = relabel[codes].astype(X.dtype)

    if isinstance(X, DaskArray):
        import dask.array as da
        from cuml.dask.linear_model import LogisticRegression

        grouping_logreg = da.from_array(
            grouping_logreg,
            chunks=(X.chunks[0]),
            meta=_meta_dense(grouping_logreg.dtype),
        )
    else:
        from cuml.linear_model import LogisticRegression

    clf = LogisticRegression(**kwds)
    clf.fit(X, grouping_logreg)
    scores_all = cp.array(clf.coef_)
    if n_groups == scores_all.shape[1]:
        scores_all = scores_all.T

    results: list[tuple[int, NDArray, None]] = []
    for igroup in range(n_groups):
        if n_groups <= 2:
            scores = scores_all[0].get()
        else:
            # coef_ rows are in canonical class order; map back to groups_order.
            scores = scores_all[int(canon_label[igroup])].get()

        results.append((igroup, scores, None))

        if n_groups <= 2:
            break

    return results

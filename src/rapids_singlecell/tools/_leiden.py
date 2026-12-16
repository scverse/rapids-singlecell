from __future__ import annotations

import atexit
import math
import traceback
import warnings
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from functools import wraps
from numbers import Integral, Real
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal

import cupy as cp
import numpy as np
import pandas as pd
import scverse_misc
from cupyx.scipy import sparse as cpx_sparse
from natsort import natsorted
from scanpy import logging as logg
from scipy import sparse
from scverse_misc import deprecated_arg

import rapids_singlecell
from rapids_singlecell._compat import DaskArray
from rapids_singlecell._cuda import _leiden_cuda as _ld
from rapids_singlecell._utils._multi_gpu import _copy_to_device as _copy_to_gpu
from rapids_singlecell._utils._random import (
    _accepts_legacy_random_state,
    _LegacyRng,
    _seed_from_rng,
)
from rapids_singlecell.get import X_to_GPU
from rapids_singlecell.get._out import DEPR_KEY_ADDED, DEPR_NEIGHBORS_KEY, DEPR_OBSP, _out_key, deprecated_copy

from ._clustering import (
    _DEPR_ADJACENCY,
    _check_dtype,
    _cluster_labels,
    _create_graph,
    _create_graph_dask,
    _import_cugraph,
    _rename_groups,
    _restrict_adjacency,
)
from ._utils import _use_graph

if TYPE_CHECKING:
    from collections.abc import Callable

    from anndata import AnnData
    from mudata import MuData

    from rapids_singlecell._utils._random import RNGLike, SeedLike
    from rapids_singlecell.get._utils import AdRef, GraphAcc

# Host input is read in place on GPUs with ATS (e.g. GB10); elsewhere it is
# copied to the device in chunks through pinned buffers.
_HOST_ZERO_COPY = True
_H2D_CHUNK_BYTES = 1 << 23
_DIRECTED_PACK_THRESHOLD = 2**31  # above this: fall back to complex-packed symmetrization
_WORKSPACE_CACHE_BYTES = 1 << 31  # see `_WORKSPACE_CACHE`; 0 disables it
_N_ITER_WARN = 20  # above this: warn and run the -1 rule
_MAX_RESOLUTION = 2.0**20  # bound of the integer no-overflow proof
# cuGraph returns the refined partition when it hits `max_iter` levels, so
# `n_iterations` is not forwarded and the cap stays well above what it needs.
_CUGRAPH_MAX_ITER = 100
# The native implementation is the default; this also starts the deprecation
# of flavor="cugraph" and use_dask (FutureWarning).
_DEFAULT_FLAVOR: Literal["rsc", "cugraph"] = "rsc"

# Point warnings at the caller outside the public API's deprecation wrappers.
_SKIP = tuple(str(Path(m.__file__).parent) for m in (rapids_singlecell, scverse_misc))

_CLUSTERING_ARGS = {
    "rsc": frozenset({"beta", "initial_membership", "objective_function"}),
    "cugraph": frozenset({"max_iter", "objective_function"}),
}


@_accepts_legacy_random_state(0)
@deprecated_arg("key_added", DEPR_KEY_ADDED)
@deprecated_arg("adjacency", _DEPR_ADJACENCY)
@deprecated_arg("neighbors_key", DEPR_NEIGHBORS_KEY)
@deprecated_arg("obsp", DEPR_OBSP)
@deprecated_copy
def leiden(
    adata: AnnData | MuData,
    resolution: float | Sequence[float] | Mapping[str, float] = 1.0,
    *,
    restrict_to: tuple[str, Sequence[str]] | None = None,
    rng: SeedLike | RNGLike | None = None,
    directed: bool | Sequence[bool] | Mapping[str, bool] | None = None,
    use_weights: bool = True,
    n_iterations: int = 2,
    flavor: Literal["rsc", "cugraph"] = _DEFAULT_FLAVOR,
    theta: float | None = None,
    dtype: str | np.dtype = np.float32,
    use_dask: bool = False,
    use: GraphAcc | str | Sequence[GraphAcc | str] | Mapping[str, GraphAcc | str | None] | None = None,
    layer_weights: Sequence[float] | Mapping[str, float] | None = None,
    out: AdRef | str | bool = False,
    # deprecated
    key_added: str | None = None,
    adjacency: sparse.spmatrix | sparse.sparray | cpx_sparse.spmatrix | None = None,
    neighbors_key: str | None = None,
    obsp: str | None = None,
    copy: bool = False,
    **clustering_args,
) -> AnnData | MuData | pd.Categorical | dict[float, pd.Categorical] | None:
    """Cluster cells into subgroups using the Leiden algorithm :cite:p:`Traag2019`.

    Leiden is an improved version of the Louvain algorithm :cite:p:`Blondel2008`
    that yields connected communities. This requires having run
    :func:`~rapids_singlecell.pp.neighbors` first.

    Parameters
    ----------
    adata
        Annotated data matrix, or a MuData object whose selected modalities
        share the same cells in the same order.
    resolution
        A parameter value controlling the coarseness of the clustering (called
        gamma in the modularity formula). Higher values lead to more clusters.
        On a single graph, passing a sequence performs a resolution sweep: it
        runs a separate clustering for each value and writes one column per
        value (no two values may name the same column).
        In multiplex mode (multiple graphs in ``use``), a sequence does **not**
        run a resolution sweep; instead it supplies one per-layer resolution for
        a single joint partition (a scalar applies the same value to every
        layer, and for MuData a mapping keys resolutions by modality name).
        Each value must be finite and in ``[0, 2**20]``.
    restrict_to
        Restrict the clustering to the categories within the key for sample
        annotation, tuple needs to contain ``(obs_key, list_of_categories)``.
    rng
        Random seed or :class:`~numpy.random.Generator` changing the
        initialization of the optimization. Defaults to 0.
        The superseded ``random_state`` argument is still accepted.
    use
        Neighborhood graph to cluster, e.g. ``A.obsp['k']`` or ``'obsp.k'``.
        Defaults to the connectivities written by :func:`~rapids_singlecell.pp.neighbors`.
        ``flavor='rsc'`` sums duplicate entries and ignores the diagonal
        (self-loops; stored diagonal weights are still validated when
        ``use_weights=True``). For multiplex Leiden, pass a sequence of at
        least two graph accessors or paths, e.g. ``["obsp.expression", "obsp.spatial"]``.
        With MuData, a mapping selects each modality's graph by accessor or
        ``.obsp`` key, e.g. ``use={"rna": None, "atac": None}`` uses their
        default connectivities. Omitting ``use`` clusters the joint graph of
        the MuData object.
    layer_weights
        Multipliers for the graphs in ``use``, in the same order or keyed by
        modality. Defaults to one per graph. Multiplex Leiden finds one partition
        by maximizing the weighted sum of the layers' unnormalized modularity
        objectives, using each graph's own strengths and resolution. Weights
        must be finite and non-negative, with at least one positive weight;
        zero-weight layers are excluded from the union graph (their modularities
        are still reported).
    directed
        With ``True``, native Leiden uses incoming and outgoing strengths for
        directed modularity and counts ordered vertex pairs for CPM. Communities
        are weakly connected. With ``False`` or ``None`` (default), it clusters
        an asymmetric matrix as A + A.T and issues a warning. In multiplex mode
        you can also pass a sequence of booleans or a mapping by modality to
        choose the directionality of each layer.
        ``flavor='cugraph'`` supports only undirected graphs.
    use_weights
        If ``True``, use the graph's edge weights. Native Leiden requires every
        stored weight to be finite and non-negative in this mode. If ``False``,
        native Leiden counts each nonzero off-diagonal entry as a unit-weight edge.
    n_iterations
        How many iterations of the Leiden algorithm to perform, as in
        ``scanpy.tl.leiden``; each iteration restarts from the partition of the
        previous one :cite:p:`Traag2019`. ``-1`` iterates until an iteration
        moves no cell or improves the modularity by less than 1e-6, then runs
        a last one (at most 20 in all). Values above 20 behave like ``-1``,
        with a warning. On multiple layers, ``-1`` stops when an iteration
        leaves the partition unchanged or improves the normalized joint quality
        by at most ``1e-6 * max(abs(best_Q), 1e-12)`` (capped at 20 iterations).
        ``flavor='cugraph'`` ignores it and runs up to 100 levels.
    flavor
        Which implementation to use. ``'rsc'`` (default) is the native CUDA
        implementation of rapids-singlecell, bitwise reproducible for a given
        seed; ``'cugraph'`` (deprecated) uses :func:`cugraph.leiden` and,
        if it runs out of memory on one GPU, reruns in CUDA managed memory
        (slower, with a warning). On symmetric k-NN graphs, ``'rsc'`` needs
        about 140 bytes of device memory per cell plus space for coarser
        levels as they are built. Peak usage is about 2.5-3.5 times the size
        of the float32 CSR, including 14-18 bytes of workspace per stored
        entry (about 22 at 100M cells). GPUs that cannot read host memory
        directly also need a device copy of host input.
        With ``directed=True``, asymmetric input can expand to two traversal
        entries per arc and requires additional storage for incoming and
        outgoing weights and strengths. If the graph and workspace do not fit,
        it raises :class:`MemoryError` (RMM managed memory can exceed the
        GPU). Under an allocator that does not pool (the default of
        rapids-singlecell), it keeps the per-cell workspace for the next call
        if it is at most 2 GiB and 1/16 of the GPU memory.
    out
        Where to write the cluster labels, e.g. ``A.obs['clusters']``. The
        parameters and modularity go to ``.uns`` under the same key.
        ``False`` writes to the default key ``'leiden'`` (``'leiden_R'`` with
        ``restrict_to``). ``True`` returns the labels, as a dict keyed by
        numeric resolution when several are requested.
    theta
        Deprecated. cuGraph's refinement randomness, only used by
        ``flavor='cugraph'`` (``None`` means 1.0). ``flavor='rsc'`` ignores
        it with a warning; see ``beta``.
    dtype
        Weight dtype of the cuGraph graph (``'float32'`` or ``'float64'``).
        Only used by the deprecated ``flavor='cugraph'``; the native
        implementation reads float32 or float64 weights. On a single graph,
        it rounds them to one 64-bit fixed-point grid except for directed CPM.
    use_dask
        Deprecated. If ``True``, run cuGraph's Dask implementation on all GPUs
        (this implies ``flavor='cugraph'``).
    key_added
        Base key for the cluster labels in ``.obs`` and clustering parameters
        in ``.uns``.
    adjacency
        Adjacency matrix to cluster.
    neighbors_key
        Key of the neighbors metadata in ``.uns`` that identifies the
        connectivities matrix in ``.obsp``.
    obsp
        Key of the adjacency matrix in ``.obsp``. For example,
        ``obsp='graph'`` selects ``use=A.obsp['graph']``.
    copy
        If ``True``, return a modified copy of ``adata``.
    **clustering_args
        Further arguments for the clustering. ``flavor='rsc'`` accepts
        ``beta`` (randomness of the refinement, theta in :cite:t:`Traag2019`;
        only the default 0, which merges along the best edge, is supported),
        ``initial_membership`` (1-D integer ids of length ``n_obs``; when
        ``restrict_to`` is set, either length ``n_obs`` or the restricted
        subset length), and ``objective_function`` (``'modularity'`` or
        ``'cpm'``, case-insensitive; default ``'modularity'``).
        ``flavor='cugraph'`` accepts ``max_iter`` (maximum number of levels,
        default 100) and ``objective_function='modularity'``.

    Returns
    -------
    With ``out=True``, returns the categorical labels or a dict of them by
    resolution. Otherwise writes the following fields and returns ``None``
    (``copy=True`` returns a copy of ``adata``):

    ``adata.obs['leiden' | key_added]`` : :class:`pandas.Series` (dtype ``category``)
        Array of dim (number of samples) that stores the subgroup id
        (``'0'``, ``'1'``, ...) for each cell. Cluster ``'0'`` is the largest;
        clusters of equal size are ordered by their first cell. With several
        resolutions, the keys are ``f'{key_added}_{resolution}'``. With
        ``restrict_to`` and the default key, the key is ``'leiden_R'``.
    ``adata.uns['leiden' | key_added]['params']`` : :class:`dict`
        A dict with the values for the parameters ``resolution``,
        ``n_iterations``, and ``random_state`` (if applicable). Directed runs
        also record ``directed=True``.
    ``adata.uns['leiden' | key_added]['modularity']`` : :class:`float`
        The modularity of the returned clustering with the resolution as
        gamma (a list for several resolutions). On one graph it is computed
        exactly without self-loops and with the weights rounded to one 64-bit
        fixed-point grid, which differs from float64 sums only for weights
        spanning many orders of magnitude or a resolution near ``2**20``
        (``flavor='cugraph'``: cuGraph's value). Use
        :func:`scanpy.metrics.modularity` for the score with gamma = 1 (it
        counts self-loops). For a directed graph, pass the adjacency matrix,
        labels, and ``is_directed=True``.
        For single-graph CPM, this field holds the CPM quality computed
        from the input weights in float64. Undirected CPM uses the fixed-point
        grid for move decisions. Directed CPM uses the float64 layer solver.
        For multiplex Leiden this is a list of per-layer
        modularities in input order. The unnormalized weighted sum optimized by
        the algorithm is recorded in ``adata.uns[key_added]['quality']``.
    """
    is_multiplex = isinstance(use, Mapping | Sequence) and not isinstance(use, str)
    if is_multiplex:
        if use_dask:
            msg = "Multiplex Leiden does not support `use_dask=True`; it runs on one GPU with flavor='rsc'."
            raise ValueError(msg)
        if flavor == "cugraph":
            msg = "Multiplex Leiden requires flavor='rsc' on one GPU."
            raise ValueError(msg)
        if theta is not None:
            msg = "Multiplex Leiden does not support `theta`; use `beta` instead."
            raise ValueError(msg)
    elif isinstance(directed, Mapping | Sequence) and not isinstance(directed, str):
        msg = "Per-layer `directed` requires multiple graphs in `use`."
        raise ValueError(msg)
    flavor = _validate_flavor(
        flavor,
        directed=False if is_multiplex else directed,
        use_dask=use_dask,
        theta=theta,
        clustering_args=clustering_args,
    )
    dtype = _check_dtype(dtype)
    if is_multiplex and np.dtype(dtype) != np.float32:
        msg = "Multiplex Leiden does not support non-default `dtype`; it runs in float64 precision."
        raise ValueError(msg)
    use_weights = bool(use_weights)  # the bindings take a Python bool
    _validate_n_iterations(n_iterations, flavor=flavor)
    rng = np.random.default_rng(rng)
    meta_random_state = {"random_state": rng.arg} if isinstance(rng, _LegacyRng) else {}

    start = logg.info("running Leiden clustering")
    key = _out_key(out, key_added, kind="obs", default="leiden")
    if restrict_to is not None and out is False and key == "leiden":
        key = "leiden_R"
    if is_multiplex:
        if adjacency is not None or obsp is not None or neighbors_key is not None:
            raise TypeError("Pass multiplex graphs through `use` alone.")
        return _leiden_layers(
            adata,
            use,
            resolution,
            layer_weights,
            directed=directed,
            use_weights=use_weights,
            restrict_to=restrict_to,
            key=key,
            out=out,
            rng=rng,
            n_iterations=n_iterations,
            meta_random_state=meta_random_state,
            **clustering_args,
        )
    if layer_weights is not None:
        raise ValueError("`layer_weights` requires multiple graphs in `use`.")
    if isinstance(resolution, Mapping):
        raise ValueError("A resolution mapping requires a mapping of modalities in `use`.")
    resolutions = _validate_resolutions(resolution)
    if out is True and len(set(resolutions)) != len(resolutions):
        msg = "out=True requires distinct numeric resolutions for the returned dict."
        raise ValueError(msg)
    restrict_indices = None
    adjacency = _use_graph(adata, use, adjacency=adjacency, obsp=obsp, neighbors_key=neighbors_key)
    if adata is not None:
        shape = getattr(adjacency, "shape", None)
        if shape is not None and (len(shape) != 2 or shape[0] != shape[1]):
            msg = f"adjacency must be square, but has shape {shape}."
            raise ValueError(msg)
        expected_shape = (adata.n_obs, adata.n_obs)
        if shape != expected_shape:
            msg = f"adjacency must have shape {expected_shape} to match adata.n_obs, got {shape}."
            raise ValueError(msg)
    if restrict_to is not None:
        restrict_key, restrict_categories = restrict_to
        if flavor == "rsc" and isinstance(adjacency, DaskArray):
            msg = "flavor='rsc' does not support Dask arrays as adjacency input."
            raise TypeError(msg)
        is_sparse = cpx_sparse.issparse(adjacency) or sparse.issparse(adjacency)
        if flavor == "rsc" and is_sparse and adjacency.format not in ("csr", "csc"):
            msg = f"flavor='rsc' only supports CSR and CSC sparse matrices, got '{adjacency.format}'."
            raise ValueError(msg)
        if is_sparse and adjacency.format in ("csr", "csc"):
            _validate_compressed_sparse(adjacency)
            if cpx_sparse.issparse(adjacency):
                with cp.cuda.Device(adjacency.data.device.id):
                    adjacency = _as_contiguous_cupy_sparse(adjacency, match_index_dtype=True, use_weights=use_weights)
                    if adjacency.format == "csc":
                        adjacency = adjacency.tocsr()
            elif adjacency.format == "csc":
                adjacency = adjacency.tocsr()
        elif isinstance(adjacency, cp.ndarray):
            adjacency = _as_aligned_contiguous_cupy(adjacency)
        source = _input_device(adjacency)
        with cp.cuda.Device(source) if source is not None else nullcontext():
            adjacency, restrict_indices = _restrict_adjacency(
                adata,
                restrict_key,
                restrict_categories=restrict_categories,
                adjacency=adjacency,
            )
    try:
        if flavor == "rsc":
            if restrict_to is not None and (init := clustering_args.get("initial_membership")) is not None:
                init_arr = init if isinstance(init, cp.ndarray) else np.asarray(init)
                if init_arr.ndim == 1 and init_arr.shape[0] == adata.n_obs and adjacency.shape[0] != adata.n_obs:
                    if isinstance(init_arr, cp.ndarray):
                        init_arr = _as_aligned_contiguous_cupy(init_arr)
                        with cp.cuda.Device(init_arr.device.id):
                            clustering_args["initial_membership"] = init_arr[cp.asarray(restrict_indices)]
                    else:
                        clustering_args["initial_membership"] = init_arr[restrict_indices]
            parts = _leiden_rsc(
                adjacency,
                resolutions,
                rng=rng,
                n_iterations=n_iterations,
                use_weights=use_weights,
                directed=bool(directed),
                **clustering_args,
            )
        else:
            parts = _leiden_cugraph(
                adjacency,
                resolutions,
                rng=rng,
                theta=theta,
                dtype=dtype,
                use_dask=use_dask,
                use_weights=use_weights,
                **clustering_args,
            )
    except BaseException as err:  # a kept traceback (e.g. IPython's) must not hold the graph copies
        traceback.clear_frames(err.__traceback__)
        del adjacency
        raise
    labels = {}
    for res, part in zip(resolutions, parts, strict=True):
        cat = _leiden_labels(adata, part, restrict_to=restrict_to, indices=restrict_indices)
        # Column names preserve the spelling of a resolution (e.g. 1 and 1.0).
        labels[res if out is True else f"{res}"] = cat
    params = {"n_iterations": n_iterations, **meta_random_state}
    if directed:
        params["directed"] = True
    if flavor == "rsc" and str(clustering_args.get("objective_function", "modularity")).lower() == "cpm":
        params["objective_function"] = "cpm"
    if flavor == "cugraph":
        params["max_iter"] = clustering_args.get("max_iter", _CUGRAPH_MAX_ITER)
    logg.info(
        "    finished",
        time=start,
        deep=f"found {', '.join(str(p.n_clusters) for p in parts)} clusters",
    )
    return _cluster_labels(
        (key, key), resolutions, labels, out=out, adata=adata, params=params, modularities=[p.modularity for p in parts]
    )


def _leiden_labels(adata, part, *, restrict_to, indices):
    if restrict_to is None:
        # The codes are size-ordered, so this equals the natsorted strings.
        # CPM can produce many thousands of categories. When pandas uses
        # Arrow strings, cast the whole range without building Python strings.
        # For small partitions the setup costs more than the conversion.
        if part.n_clusters >= 128 and getattr(pd.api.types.pandas_dtype(str), "storage", None) == "pyarrow":
            names = pd.array(np.arange(part.n_clusters), dtype=str)
            return pd.Categorical.from_codes(part.membership, categories=names)
        return pd.Categorical.from_codes(part.membership, categories=[str(i) for i in range(part.n_clusters)])
    groups = _rename_groups(
        adata,
        restrict_key=restrict_to[0],
        restrict_categories=restrict_to[1],
        restrict_indices=indices,
        groups=part.membership,
    )
    return pd.Categorical(values=groups.astype("U"), categories=natsorted(map(str, np.unique(groups))))


def _validate_restrict_graph(graph, expected_shape: tuple[int, int]) -> None:
    if isinstance(graph, DaskArray):
        msg = "flavor='rsc' does not support Dask arrays as adjacency input."
        raise TypeError(msg)
    is_sparse = cpx_sparse.issparse(graph) or sparse.issparse(graph)
    if is_sparse and graph.format not in ("csr", "csc"):
        msg = f"flavor='rsc' only supports CSR and CSC sparse matrices, got '{graph.format}'."
        raise ValueError(msg)
    if getattr(graph, "shape", None) != expected_shape:
        msg = f"adjacency must have shape {expected_shape} to match adata.n_obs, got {getattr(graph, 'shape', None)}."
        raise ValueError(msg)
    if is_sparse:
        _validate_compressed_sparse(graph)


def _restrict_graph(graph, indices, *, use_weights: bool):
    _validate_restrict_graph(graph, (len(indices), len(indices)))
    if cpx_sparse.issparse(graph):
        with cp.cuda.Device(graph.data.device.id):
            csr = _as_contiguous_cupy_sparse(graph, match_index_dtype=True, use_weights=use_weights)
            if csr.format != "csr":
                csr = csr.tocsr()
            idx = cp.asarray(indices)
            return csr[idx, :][:, idx]
    if sparse.issparse(graph):
        csr = graph.tocsr() if graph.format == "csc" else graph
        return csr[indices, :][:, indices]
    if isinstance(graph, cp.ndarray):
        graph = _as_aligned_contiguous_cupy(graph)
        with cp.cuda.Device(graph.device.id):
            idx = cp.asarray(indices)
            return graph[idx, :][:, idx]
    return graph[indices, :][:, indices]


def _as_finite_float(value: object) -> float | None:
    if not isinstance(value, Real) or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except OverflowError:
        return None
    if out == 0.0 and value != 0:
        raise ValueError("A nonzero resolution or layer weight underflowed to zero in float64. Rescale the inputs.")
    return out if math.isfinite(out) else None


def _layer_values(value, use, *, name: str):
    if isinstance(value, Mapping):
        if not isinstance(use, Mapping) or value.keys() != use.keys():
            raise ValueError(f"`{name}` must have the same modality keys as `use`.")
        return [value[k] for k in use]
    if isinstance(value, str | bytes):
        raise ValueError(f"`{name}` must be a scalar or sequence with one value per layer.")
    values = [value] * len(use) if isinstance(value, Real | np.bool_) else list(value)
    if len(values) != len(use):
        raise ValueError(f"`{name}` needs one value per layer ({len(use)} layers).")
    return values


def _multiplex_graph_key(graph):
    from rapids_singlecell.get._out import _resolve_obs
    from rapids_singlecell.get._utils import A, GraphAcc

    if A is None and isinstance(graph, str) and graph.startswith("obsp."):
        return graph.removeprefix("obsp.")
    if graph is None:
        raise TypeError("Each graph in a multiplex sequence must be an `obsp` accessor or path.")
    return _resolve_obs(graph, kinds=(GraphAcc,)).k


def _leiden_layers(
    adata,
    use,
    resolution,
    layer_weights,
    *,
    directed=None,
    use_weights,
    restrict_to,
    key,
    out,
    rng,
    n_iterations,
    meta_random_state,
    beta=0.0,
    initial_membership=None,
    objective_function="modularity",
):
    from ._leiden_multiplex import leiden_multiplex

    if len(use) < 2:
        raise ValueError("Multiplex Leiden needs at least two graphs in `use`.")
    if _ld is None or not hasattr(_ld, "multiplex_leiden"):
        msg = "Multiplex Leiden requires native multiplex bindings in `_leiden_cuda`."
        raise NotImplementedError(msg)
    objective = _validate_rsc_options(beta, objective_function)
    resolutions = _validate_resolutions(_layer_values(resolution, use, name="resolution"), multiplex=True)
    raw_weights = _layer_values(1.0 if layer_weights is None else layer_weights, use, name="layer_weights")
    raw_directed = _layer_values(False if directed is None else directed, use, name="directed")
    directions: list[bool] = []
    for raw_d in raw_directed:
        if not isinstance(raw_d, bool | np.bool_):
            raise ValueError(f"`directed` values must be bool, but {raw_d!r} was passed.")
        directions.append(bool(raw_d))
    weights: list[float] = []
    for raw_w in raw_weights:
        w = _as_finite_float(raw_w)
        if w is None or w < 0.0:
            raise ValueError("`layer_weights` must be finite and non-negative, with at least one positive value.")
        weights.append(w)
    if not any(weights):
        raise ValueError("`layer_weights` must be finite and non-negative, with at least one positive value.")
    names, graphs = [], []
    if isinstance(use, Mapping):
        if not isinstance(getattr(adata, "mod", None), Mapping):
            raise TypeError("A mapping in `use` requires a MuData object.")
        for name, graph in use.items():
            mod = adata.mod[name]
            if not mod.obs_names.equals(adata.obs_names):
                raise ValueError(
                    f"Modality {name!r} must contain the same cells in the same order as the MuData object."
                )
            names.append(name)
            if graph is None and "neighbors" not in mod.uns and "connectivities" in mod.obsp:
                graph = "connectivities"
            if graph is None:
                graphs.append(_use_graph(mod))
            elif isinstance(graph, str) and (graph in mod.obsp or "." not in graph):
                graphs.append(mod.obsp[graph])
            else:
                graphs.append(mod.obsp[_multiplex_graph_key(graph)])
    else:
        names = [_multiplex_graph_key(graph) for graph in use]
        graphs = [adata.obsp[name] for name in names]

    if adata is not None:
        expected_shape = (adata.n_obs, adata.n_obs)
        for g in graphs:
            shape = getattr(g, "shape", None)
            if shape is not None and (len(shape) != 2 or shape[0] != shape[1]):
                msg = f"adjacency must be square, but has shape {shape}."
                raise ValueError(msg)
            if shape != expected_shape:
                msg = f"adjacency must have shape {expected_shape} to match adata.n_obs, got {shape}."
                raise ValueError(msg)

    indices = None
    if restrict_to is not None:
        _validate_restrict_graph(graphs[0], (adata.n_obs, adata.n_obs))
        source = _input_device(graphs[0])
        with cp.cuda.Device(source) if source is not None else nullcontext():
            g0 = graphs[0]
            if cpx_sparse.issparse(g0):
                g0 = _as_contiguous_cupy_sparse(g0, match_index_dtype=True, use_weights=use_weights)
                if g0.format == "csc":
                    g0 = g0.tocsr()
            elif sparse.issparse(g0) and g0.format == "csc":
                g0 = g0.tocsr()
            elif isinstance(g0, cp.ndarray):
                g0 = _as_aligned_contiguous_cupy(g0)
            graphs[0], indices = _restrict_adjacency(
                adata,
                restrict_to[0],
                restrict_categories=restrict_to[1],
                adjacency=g0,
            )
        graphs[1:] = [_restrict_graph(g, indices, use_weights=use_weights) for g in graphs[1:]]
        if initial_membership is not None:
            init_arr = (
                initial_membership if isinstance(initial_membership, cp.ndarray) else np.asarray(initial_membership)
            )
            if init_arr.ndim == 1 and init_arr.shape[0] == adata.n_obs and graphs[0].shape[0] != adata.n_obs:
                if isinstance(init_arr, cp.ndarray):
                    init_arr = _as_aligned_contiguous_cupy(init_arr)
                    with cp.cuda.Device(init_arr.device.id):
                        initial_membership = init_arr[cp.asarray(indices)]
                else:
                    initial_membership = init_arr[indices]
    try:
        part = leiden_multiplex(
            graphs,
            resolutions,
            weights,
            directed=directions,
            use_weights=use_weights,
            n_iterations=-1 if n_iterations > _N_ITER_WARN else n_iterations,
            rng=rng,
            initial_membership=initial_membership,
            objective_function=objective,
            compute_quality=out is not True,
        )
    except BaseException as err:
        traceback.clear_frames(err.__traceback__)
        del graphs
        raise
    labels = _leiden_labels(adata, part, restrict_to=restrict_to, indices=indices)
    logg.info(f"    finished multiplex Leiden with {part.n_clusters} clusters")
    if out is True:
        return labels
    adata.obs[key] = labels
    params = {
        "layers": names,
        "resolution": resolutions,
        "layer_weights": weights,
        "n_iterations": n_iterations,
        **meta_random_state,
    }
    if any(directions):
        params["directed"] = directions
    if objective == "cpm":
        params["objective_function"] = "cpm"
    adata.uns[key] = {
        "params": params,
        "modularity": part.modularity,
        "quality": part.quality,
    }
    return None


def _validate_flavor(
    flavor: str,
    *,
    directed: object,
    use_dask: bool,
    theta: float | None,
    clustering_args: dict,
) -> Literal["rsc", "cugraph"]:
    deprecate_cugraph = _DEFAULT_FLAVOR == "rsc"
    match flavor:
        case "rsc" | "cugraph" if use_dask:
            if deprecate_cugraph or flavor == "rsc":
                msg = "use_dask is deprecated and runs the legacy cuGraph implementation, which will be removed in 0.20; use flavor='rsc' instead."
                warnings.warn(msg, FutureWarning, skip_file_prefixes=_SKIP)
            flavor = "cugraph"
        case "cugraph":
            if deprecate_cugraph:
                msg = "flavor='cugraph' is deprecated and will be removed in 0.20."
                warnings.warn(msg, FutureWarning, skip_file_prefixes=_SKIP)
        case "rsc":
            if theta is not None:
                msg = "theta is a deprecated cuGraph parameter (it had no effect there) and is ignored by flavor='rsc'; see beta."
                warnings.warn(msg, FutureWarning, skip_file_prefixes=_SKIP)
        case _:
            msg = f"flavor must be either 'rsc' or 'cugraph', but {flavor!r} was passed."
            raise ValueError(msg)
    if directed is not None and not isinstance(directed, bool | np.bool_):
        raise ValueError("`directed` must be a boolean or None.")
    if directed and flavor == "cugraph":
        msg = f"Cannot use flavor={flavor!r} with a directed graph."
        raise ValueError(msg)
    if clustering_args.pop("partition_type", None) is not None:
        msg = f"Do not pass in partition_type argument when using flavor={flavor!r}."
        raise ValueError(msg)
    if unknown := set(clustering_args) - _CLUSTERING_ARGS[flavor]:
        msg = f"leiden() got unexpected keyword arguments {sorted(unknown)} for flavor={flavor!r}."
        raise TypeError(msg)
    if flavor == "rsc" and (_ld is None or not hasattr(_ld, "leiden")):
        msg = "flavor='rsc' is not available: this build of rapids-singlecell does not include the native Leiden extension (`_leiden_cuda`). To use flavor='cugraph', install the optional cuGraph dependency."
        raise NotImplementedError(msg)
    return flavor


def _validate_n_iterations(n_iterations: int, *, flavor: Literal["rsc", "cugraph"]) -> None:
    if (
        isinstance(n_iterations, bool)
        or not isinstance(n_iterations, Integral)
        or n_iterations == 0
        or n_iterations < -1
    ):
        msg = f"n_iterations must be a positive integer or -1, but {n_iterations!r} was passed."
        raise ValueError(msg)
    # flavor="cugraph" ignores n_iterations (see _CUGRAPH_MAX_ITER)
    if flavor == "rsc" and n_iterations > _N_ITER_WARN:
        msg = f"n_iterations counts Leiden iterations, not cuGraph levels; values above {_N_ITER_WARN} run until stable (as -1); 2 is recommended."
        warnings.warn(msg, UserWarning, skip_file_prefixes=_SKIP)


def _validate_resolutions(resolution: float | Sequence[float], *, multiplex: bool = False) -> list[float]:
    resolutions = [resolution] if isinstance(resolution, Real) else list(resolution)
    if not resolutions:
        msg = "resolution must be a number or a non-empty sequence of numbers."
        raise ValueError(msg)
    parsed: list[float] = []
    for res in resolutions:
        val = _as_finite_float(res)
        if val is None or not (0 <= res <= _MAX_RESOLUTION):
            msg = f"resolution must be finite and in [0, 2**20], but {resolution!r} was passed."
            raise ValueError(msg)
        # Keep 1 and 1.0 distinct in column names, but never store a
        # non-serializable Real (e.g. Fraction) in AnnData.
        parsed.append(int(res) if not multiplex and isinstance(res, Integral) else val)
    if not multiplex and len({f"{res}" for res in parsed}) < len(parsed):
        msg = f"resolution must not repeat a value, but {resolution!r} was passed."
        raise ValueError(msg)
    return parsed


def _validate_rsc_options(beta: float, objective_function: str) -> str:
    if not isinstance(objective_function, str):
        msg = f"flavor='rsc' supports objective_function='modularity' or 'cpm', got {objective_function!r}."
        raise ValueError(msg)
    objective = objective_function.lower()
    if objective not in ("modularity", "cpm"):
        msg = f"flavor='rsc' supports objective_function='modularity' or 'cpm', got {objective_function!r}."
        raise ValueError(msg)
    if not (math.isfinite(beta) and beta >= 0):
        msg = f"beta must be finite and >= 0, but {beta!r} was passed."
        raise ValueError(msg)
    if beta > 0:
        msg = "flavor='rsc' merges along the best edge (beta=0); randomized refinement (beta > 0) is planned."
        raise NotImplementedError(msg)
    return objective


def _leiden_rsc(
    adjacency,
    resolutions: list[float],
    *,
    rng: np.random.Generator,
    n_iterations: int,
    use_weights: bool,
    directed: bool = False,
    beta: float = 0.0,
    initial_membership=None,
    objective_function: str = "modularity",
) -> list[SimpleNamespace]:
    """Run single-graph Leiden, using the directed layer solver for directed CPM."""
    objective = _validate_rsc_options(beta, objective_function)
    is_cpm = objective == "cpm"
    if n_iterations > _N_ITER_WARN:  # warned about in `leiden`
        n_iterations = -1
    with _cuda_memory_errors():
        if directed and is_cpm:
            # Directed CPM counts ordered pairs even when the input is symmetric.
            # The single-graph driver only supports unordered pairs for CPM.
            from ._leiden_multiplex import leiden_multiplex

            parts = []
            for res in resolutions:
                part = leiden_multiplex(
                    [adjacency],
                    [res],
                    [1.0],
                    directed=True,
                    use_weights=use_weights,
                    n_iterations=n_iterations,
                    rng=rng,
                    initial_membership=initial_membership,
                    objective_function=objective,
                )
                part.modularity = part.modularity[0]
                parts.append(part)
            return parts
        n, graph, info, use_weights, membership, scale_exp = _prepare_graph(
            adjacency, use_weights=use_weights, initial_membership=initial_membership, directed=directed
        )
    if info["nnz_counted"] == 0:
        return [
            SimpleNamespace(membership=np.arange(n, dtype=np.int32), modularity=0.0, n_clusters=n) for _ in resolutions
        ]
    eff_resolutions = [
        math.ldexp(float(res), -scale_exp) if is_cpm and scale_exp else float(res) for res in resolutions
    ]
    args = {
        "indices": graph.indices,
        "data": graph.data,
        "use_weights": use_weights,
        "check": info,
        "resolutions": eff_resolutions,
        "seeds": [_seed_from_rng(rng, allow_none=False) & 0xFFFFFFFF for _ in resolutions],
        "n_iterations": int(n_iterations),
        "initial_membership": membership,
        "stream": cp.cuda.get_current_stream().ptr,
        "cpm": is_cpm,
    }
    if hasattr(graph, "incoming"):
        args["incoming"] = graph.incoming
    parts = _leiden_single(graph, args, n)
    if is_cpm:
        for part in parts:
            try:
                scaled_q = math.ldexp(part.modularity, scale_exp)
            except OverflowError as err:
                msg = "CPM quality exceeds float64 range. Rescale the graph weights."
                raise ValueError(msg) from err
            if not math.isfinite(scaled_q):
                msg = "CPM quality exceeds float64 range. Rescale the graph weights."
                raise ValueError(msg)
            part.modularity = scaled_q
    return parts


@contextmanager
def _cuda_memory_errors():
    try:
        yield
    except cp.cuda.runtime.CUDARuntimeError as err:
        if err.status != 2:  # cudaErrorMemoryAllocation
            raise
        raise MemoryError(str(err)) from err


def _is_oom_error(exc: BaseException) -> bool:
    """True for memory allocation errors that may recover after cache eviction."""
    return isinstance(exc, MemoryError) or (isinstance(exc, cp.cuda.runtime.CUDARuntimeError) and exc.status == 2)


def _retry_ingest_oom[**P, R](prepare: Callable[P, R]) -> Callable[P, R]:
    """Retry preparation once if idle workspace was blocking graph allocations."""

    @wraps(prepare)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return prepare(*args, **kwargs)
        except (MemoryError, cp.cuda.runtime.CUDARuntimeError) as err:
            if not _is_oom_error(err) or not _evict_device_caches(cp.cuda.Device().id):
                raise
            # Drop partially uploaded arrays before retrying outside the handler.
            traceback.clear_frames(err.__traceback__)
        return prepare(*args, **kwargs)

    return wrapped


@_retry_ingest_oom
def _prepare_graph(adjacency, *, use_weights: bool, initial_membership, directed: bool):
    """Prepare graph and membership before consuming any random seeds."""
    home = cp.cuda.Device().id
    source = _input_device(adjacency)
    with cp.cuda.Device(home if source is None else source):
        csr = _as_csr(adjacency, use_weights=use_weights)
    if source not in (None, home):
        csr = X_to_GPU(csr, device=home)
    n = csr.shape[0]
    graph, info, scale_exp = None, {"nnz_counted": 0}, 0
    if csr.nnz:
        host_input = _HOST_ZERO_COPY and source is None and _reads_host_memory(home)
        graph, info, use_weights, scale_exp = _ingest(
            csr, use_weights=use_weights, host_input=host_input, directed=directed
        )
    del csr
    membership = _compact_initial_membership(initial_membership, n)
    return n, graph, info, use_weights, membership, scale_exp


class _ArenaBlocks:
    """Device blocks of the native engine's level arena, allocated as levels need them and freed as they end.

    Reuses freed blocks within a call (and optionally across calls under non-pooling allocators).
    Leaving the context frees what a failed call left and raises the engine's own CUDA
    out-of-memory errors (RuntimeError) as MemoryError, as the allocators do.
    """

    def __init__(self, cached: list[cp.ndarray] | None = None) -> None:
        self.live: dict[int, cp.ndarray] = {}
        self.free_list: list[cp.ndarray] = cached if cached is not None else []

    def __enter__(self) -> _ArenaBlocks:
        return self

    def __exit__(self, kind, err, tb) -> None:
        self.live.clear()  # the call is done with them: it synchronises before it raises
        if err is not None:
            self.free_list.clear()
        if isinstance(err, RuntimeError) and "out of memory" in str(err):
            raise MemoryError(str(err)) from err

    def alloc(self, nbytes: int, device: int) -> int:
        max_fit = max(nbytes * 2, nbytes + (1 << 18))
        best_i = -1
        best_sz = max_fit + 1
        for i, blk in enumerate(self.free_list):
            sz = blk.nbytes
            if blk.device.id == device and nbytes <= sz < best_sz:
                best_i = i
                best_sz = sz
        blk = None
        if best_i >= 0:
            block = self.free_list.pop(best_i)
            self.live[block.data.ptr] = block
            return block.data.ptr
        with cp.cuda.Device(device):
            try:
                block = cp.empty(nbytes, dtype=cp.uint8)
            except (MemoryError, cp.cuda.runtime.CUDARuntimeError) as err:
                if not _is_oom_error(err):
                    raise
                had_blocks = bool(self.free_list)
                self.free_list.clear()
                evicted = _evict_device_caches(device)
                if not (had_blocks or evicted):
                    raise
                cp.get_default_memory_pool().free_all_blocks()
                block = cp.empty(nbytes, dtype=cp.uint8)
        self.live[block.data.ptr] = block
        return block.data.ptr

    def free(self, ptr: int) -> None:
        block = self.live.pop(ptr)
        self.free_list.append(block)

    def take_free(self) -> list[cp.ndarray]:
        blocks = self.free_list
        self.free_list = []
        return blocks


def _alloc_workspace(nbytes: int, device: int, blocks: _ArenaBlocks) -> cp.ndarray:
    """Allocate a workspace buffer, dropping idle arena blocks and caches once on OOM."""
    with cp.cuda.Device(device):
        try:
            return cp.empty(nbytes, dtype=cp.uint8)
        except (MemoryError, cp.cuda.runtime.CUDARuntimeError) as err:
            if not _is_oom_error(err):
                raise
            had_blocks = bool(blocks.free_list)
            blocks.free_list.clear()
            evicted = _evict_device_caches(device)
            if not (had_blocks or evicted):
                raise
            cp.get_default_memory_pool().free_all_blocks()
            return cp.empty(nbytes, dtype=cp.uint8)


@_cuda_memory_errors()
def _leiden_single(graph: SimpleNamespace, args: dict, n: int) -> list[SimpleNamespace]:
    """One GPU: size the workspace and run; the level arena grows by blocks of exactly what a level needs."""
    device = cp.cuda.Device().id
    # the memory kind of the call's other device arrays, which the workspace must share
    arrays = (graph.indptr, args["initial_membership"])
    kind = next((_memory_kind(a) for a in arrays if isinstance(a, cp.ndarray)), None)
    eff_kind = _current_memory_kind() if kind is None else kind
    codes = _host_labels((len(args["resolutions"]), n))
    workspace = _pop_cached_workspace(device, eff_kind)
    with _lease_pinned(device) as pinned, _ArenaBlocks(_pop_cached_arena(device, eff_kind)) as blocks:
        out = None
        if workspace is not None:
            out = _ld.leiden(
                graph.indptr,
                **args,
                workspace=workspace,
                pinned=pinned.ptr,
                labels_out=codes,
                arena_alloc=blocks.alloc,
                arena_free=blocks.free,
                size_if_small=True,
            )
            if out["status"] == "size":
                nbytes = out["required_bytes"]
                workspace = None  # free the undersized cached buffer first
                workspace = _alloc_workspace(nbytes, device, blocks)
                out = None
        if out is None:
            if workspace is None:
                nbytes = _ld.leiden(graph.indptr, **args)["required_bytes"]
                workspace = _alloc_workspace(nbytes, device, blocks)
            out = _ld.leiden(
                graph.indptr,
                **args,
                workspace=workspace,
                pinned=pinned.ptr,
                labels_out=codes,
                arena_alloc=blocks.alloc,
                arena_free=blocks.free,
            )
        free_arena = blocks.take_free()
    ws_bytes = _cache_workspace(workspace)
    _cache_arena(device, free_arena, ws_bytes)
    return [
        SimpleNamespace(membership=c, modularity=float(q), n_clusters=int(k))
        for c, q, k in zip(codes, out["modularity"], out["n_clusters"], strict=True)
    ]


def _input_device(adjacency) -> int | None:
    """The GPU that device input (CuPy / cupyx) lives on; None for host input."""
    if isinstance(adjacency, cp.ndarray):
        return adjacency.device.id
    if cpx_sparse.issparse(adjacency):
        data = getattr(adjacency, "data", None)
        return data.device.id if isinstance(data, cp.ndarray) else None
    return None


def _is_aligned_contiguous_cupy(arr: cp.ndarray) -> bool:
    """True if ``arr`` is C-contiguous and naturally aligned for its dtype."""
    return arr.flags.c_contiguous and (arr.size == 0 or arr.data.ptr % arr.dtype.itemsize == 0)


def _as_aligned_contiguous_cupy(arr: cp.ndarray) -> cp.ndarray:
    """Return a C-contiguous, dtype-aligned CuPy array on ``arr.device`` without misaligned typed reads."""
    itemsize = arr.dtype.itemsize
    if arr.flags.c_contiguous and (arr.size == 0 or arr.data.ptr % itemsize == 0):
        return arr
    with cp.cuda.Device(arr.device.id):
        if arr.size == 0:
            return cp.empty(arr.shape, dtype=arr.dtype)
        if arr.data.ptr % itemsize == 0 and all(s % itemsize == 0 for s in arr.strides):
            return cp.ascontiguousarray(arr)
        if arr.flags.c_contiguous:
            out_bytes = cp.empty(arr.nbytes, dtype=cp.uint8)
            cp.cuda.runtime.memcpyAsync(
                out_bytes.data.ptr,
                arr.data.ptr,
                arr.nbytes,
                cp.cuda.runtime.memcpyDeviceToDevice,
                cp.cuda.get_current_stream().ptr,
            )
            return out_bytes.view(arr.dtype).reshape(arr.shape)
        byte_view = cp.ndarray(
            (*arr.shape, itemsize),
            dtype=cp.uint8,
            memptr=arr.data,
            strides=(*arr.strides, 1),
        )
        return cp.ascontiguousarray(byte_view).view(arr.dtype).reshape(arr.shape)


def _check_csr_storage(csr):
    indptr, indices, data = csr.indptr, csr.indices, csr.data
    is_gpu = cpx_sparse.issparse(csr)
    if is_gpu:
        if not all(isinstance(a, cp.ndarray) for a in (indptr, indices, data)):
            msg = "leiden: GPU sparse arrays must be CuPy arrays"
            raise ValueError(msg)
        dev = data.device.id
        if indptr.device.id != dev or indices.device.id != dev:
            msg = "leiden: sparse matrix arrays must reside on the same device"
            raise ValueError(msg)
    if indptr.ndim != 1 or indices.ndim != 1 or data.ndim != 1:
        msg = "leiden: sparse indptr, indices, and data must be 1-D"
        raise ValueError(msg)
    if data.size != indices.size:
        msg = "data and indices must have equal length"
        raise ValueError(msg)
    if indptr.dtype not in (np.int32, np.int64) or indices.dtype not in (np.int32, np.int64):
        msg = "leiden: indptr and indices must have int32 or int64 dtype"
        raise ValueError(msg)
    if data.dtype.kind not in "biuf":
        msg = "leiden: sparse data must have real numeric or boolean dtype"
        raise ValueError(msg)
    if indptr.shape != (csr.shape[0] + 1,):
        msg = "leiden: indptr must end at nnz and have n + 1 entries"
        raise ValueError(msg)
    ctx = cp.cuda.Device(data.device.id) if is_gpu else nullcontext()
    with ctx:
        if is_gpu:
            indptr = _as_aligned_contiguous_cupy(indptr)
        if int(indptr[-1]) != indices.size:
            msg = "leiden: indptr must end at nnz"
            raise ValueError(msg)


def _validate_compressed_sparse(mat) -> None:
    """Validate CSR/CSC backing arrays before SciPy/CuPy conversion or slicing."""
    if len(mat.shape) != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 0:
        msg = f"adjacency must be square, but has shape {mat.shape}."
        raise ValueError(msg)
    major, minor = (mat.shape[0], mat.shape[1]) if mat.format == "csr" else (mat.shape[1], mat.shape[0])
    indptr, indices, data = mat.indptr, mat.indices, mat.data
    is_gpu = cpx_sparse.issparse(mat)
    if is_gpu:
        if not all(isinstance(a, cp.ndarray) for a in (indptr, indices, data)):
            msg = "leiden: GPU sparse arrays must be CuPy arrays"
            raise ValueError(msg)
        dev = data.device.id
        if indptr.device.id != dev or indices.device.id != dev:
            msg = "leiden: sparse matrix arrays must reside on the same device"
            raise ValueError(msg)
    if indptr.ndim != 1 or indices.ndim != 1 or data.ndim != 1:
        msg = "leiden: sparse indptr, indices, and data must be 1-D"
        raise ValueError(msg)
    if indptr.shape != (major + 1,):
        msg = "leiden: indptr must end at nnz and have n + 1 entries"
        raise ValueError(msg)
    if data.size != indices.size:
        msg = "data and indices must have equal length"
        raise ValueError(msg)
    if indptr.dtype not in (np.int32, np.int64) or indices.dtype not in (np.int32, np.int64):
        msg = "leiden: indptr and indices must have int32 or int64 dtype"
        raise ValueError(msg)
    if data.dtype.kind not in "biuf":
        msg = "leiden: sparse data must have real numeric or boolean dtype"
        raise ValueError(msg)
    xp = cp if is_gpu else np
    ctx = cp.cuda.Device(data.device.id) if is_gpu else nullcontext()
    nnz = int(indices.size)
    with ctx:
        if is_gpu:
            indptr = _as_aligned_contiguous_cupy(indptr)
            indices = _as_aligned_contiguous_cupy(indices)
        if int(indptr[0]) != 0 or int(indptr[-1]) != nnz:
            msg = "leiden: indptr must start at 0, be non-decreasing and end at nnz"
            raise ValueError(msg)
        if indptr.size > 1 and bool(xp.any(indptr[1:] < indptr[:-1])):
            msg = "leiden: indptr must start at 0, be non-decreasing and end at nnz"
            raise ValueError(msg)
        if nnz > 0 and (minor == 0 or int(indices.min()) < 0 or int(indices.max()) >= minor):
            msg = "leiden: index out of range [0, n)"
            raise ValueError(msg)


def _target_float_dtype(dtype, *, use_weights: bool, xp):
    """Choose float64 for integer weights that float32 cannot represent exactly."""
    dtype = np.dtype(dtype)
    if use_weights and dtype.kind in ("i", "u") and not np.can_cast(dtype, np.float32):
        return xp.float64
    return xp.float32


def _as_contiguous_cupy_sparse(mat, *, match_index_dtype: bool = False, use_weights: bool = True):
    """Ensure a CuPy CSR/CSC matrix has aligned, C-contiguous backing arrays on its owning device."""
    with cp.cuda.Device(mat.data.device.id):
        data = _as_aligned_contiguous_cupy(mat.data)
        if data.dtype not in (cp.float32, cp.float64):
            data = data.astype(_target_float_dtype(data.dtype, use_weights=use_weights, xp=cp))
        indices = _as_aligned_contiguous_cupy(mat.indices)
        indptr = _as_aligned_contiguous_cupy(mat.indptr)
        if match_index_dtype and indptr.dtype != indices.dtype:
            indices = cp.ascontiguousarray(indices, dtype=cp.int64)
            indptr = cp.ascontiguousarray(indptr, dtype=cp.int64)
        if data is mat.data and indices is mat.indices and indptr is mat.indptr:
            return mat
        cls = type(mat)
        if hasattr(cls, "_from_parts") and indptr.dtype == indices.dtype:
            return cls._from_parts(data, indices, indptr, mat.shape)
        out = cls((data, indices, indptr), shape=mat.shape)
        if out.indptr.dtype != indptr.dtype or out.indices.dtype != indices.dtype:
            out.indptr = indptr
            out.indices = indices
        return out


def _as_csr(adjacency, *, use_weights: bool = True):
    """CSR with float weights, kept on the host or device it lives on."""
    if isinstance(adjacency, DaskArray):
        msg = "flavor='rsc' does not support Dask arrays as adjacency input."
        raise TypeError(msg)
    if cpx_sparse.issparse(adjacency) or sparse.issparse(adjacency):
        if adjacency.format not in ("csr", "csc"):
            msg = f"flavor='rsc' only supports CSR and CSC sparse matrices, got '{adjacency.format}'."
            raise ValueError(msg)
        if adjacency.format == "csc":
            _validate_compressed_sparse(adjacency)
            if cpx_sparse.issparse(adjacency):
                with cp.cuda.Device(adjacency.data.device.id):
                    csr = _as_contiguous_cupy_sparse(adjacency, match_index_dtype=True, use_weights=use_weights).tocsr()
            else:
                csr = adjacency.tocsr()
        else:
            csr = adjacency
    elif isinstance(adjacency, cp.ndarray):
        adjacency = _as_aligned_contiguous_cupy(adjacency)
        csr = cpx_sparse.csr_matrix(
            adjacency
            if adjacency.dtype.kind in "fc"
            else adjacency.astype(_target_float_dtype(adjacency.dtype, use_weights=use_weights, xp=cp))
        )
    else:
        csr = sparse.csr_matrix(np.asarray(adjacency))
    if len(csr.shape) != 2 or csr.shape[0] != csr.shape[1]:
        msg = f"adjacency must be square, but has shape {csr.shape}."
        raise ValueError(msg)
    _check_csr_storage(csr)
    if cpx_sparse.issparse(csr) and (
        csr.dtype not in (np.float32, np.float64)
        or not (
            _is_aligned_contiguous_cupy(csr.indptr)
            and _is_aligned_contiguous_cupy(csr.indices)
            and _is_aligned_contiguous_cupy(csr.data)
        )
    ):
        csr = _as_contiguous_cupy_sparse(csr, match_index_dtype=True, use_weights=use_weights)
    if not csr.indices.size and (csr.data.size or csr.indptr.any()):
        msg = "leiden: an empty CSR must have no stored entries and an all-zero indptr"
        raise ValueError(msg)
    if csr.dtype not in (np.float32, np.float64):
        data = csr.data
        if data.dtype.kind == "f" and data.dtype.itemsize > 4:
            if use_weights:
                if np.any(~np.isfinite(data)) or np.any(data < 0):
                    msg = "adjacency weights must be finite and non-negative."
                    raise ValueError(msg)
                with np.errstate(over="ignore", under="ignore"):
                    cast_data = data.astype(np.float64)
                if np.any((data > 0) & (cast_data == 0)):
                    msg = (
                        "Extended-precision graph weights underflowed to zero when "
                        "converted to float64 (outside float64 range)."
                    )
                    raise ValueError(msg)
                if np.any(~np.isfinite(cast_data)):
                    msg = "Extended-precision graph weights overflowed float64 range when converted to float64."
                    raise ValueError(msg)
                data = cast_data
            else:
                data = (data != 0).astype(np.float32)
        else:
            data = data.astype(_target_float_dtype(data.dtype, use_weights=use_weights, xp=np))
        # Sparse astype may coalesce duplicates before we validate or count them.
        csr = type(csr)((data, csr.indices, csr.indptr), shape=csr.shape)
    return csr


def _ingest(csr, *, use_weights: bool, host_input: bool, directed: bool = False):
    """Check the input natively and fix it up (before sizing the workspace).

    Returns the arrays the driver reads, their ingest check, the weight mode and the scale exponent.
    """
    n = csr.shape[0]
    if cpx_sparse.issparse(csr):
        arrays = (csr.indptr, csr.indices, csr.data)
        # Each binding takes contiguous arrays of a single memory kind.
        kind = _current_memory_kind()
        if kind is None:
            kind = (
                _memory_kind(arrays[0])
                if isinstance(arrays[0], cp.ndarray)
                else _memory_kind(cp.empty(1, dtype=cp.uint8))
            )
        arrays = tuple(
            a
            if _is_aligned_contiguous_cupy(a) and _memory_kind(a) == kind
            else _as_aligned_contiguous_cupy(a).copy(order="C")
            for a in arrays
        )
        graph = SimpleNamespace(indptr=arrays[0], indices=arrays[1], data=arrays[2], host=False)
    elif host_input:
        graph = SimpleNamespace(
            indptr=np.require(csr.indptr, requirements=("C", "A")),
            indices=np.require(csr.indices, requirements=("C", "A")),
            data=np.require(csr.data, requirements=("C", "A")),
            host=True,
        )
    else:
        graph = _to_device(csr)
    with _lease_pinned(cp.cuda.Device().id) as pinned:
        fixed = set()
        asymmetric_underflow = False
        scale_exp = 0
        while True:
            graph.nnz = int(graph.indices.shape[0])
            info = _ld.ingest_check(
                graph.indptr,
                indices=graph.indices,
                data=graph.data,
                use_weights=use_weights,
                pinned=pinned.ptr,
                stream=cp.cuda.get_current_stream().ptr,
            )
            if info["neg"] or info["nonfinite"]:
                msg = "adjacency weights must be finite and non-negative."
                raise ValueError(msg)
            problem = next((p for p in ("canonical", "symmetric") if not info[p]), None)
            if problem is None and asymmetric_underflow:
                problem = "symmetric"
            if problem is None:
                counted = info["nnz_counted"]
                if 0 < counted < graph.nnz and _ld.n_replicas(graph.nnz, n) < _ld.n_replicas(counted, n):
                    graph = _drop_ignored_entries(graph, counted)
                    continue
                return graph, info, use_weights, scale_exp
            if problem in fixed:  # each fix-up runs at most once
                msg = f"The adjacency is still not {problem} after fixing it."
                raise RuntimeError(msg)
            fixed.add(problem)
            if problem == "symmetric" and directed and 2 * graph.nnz < _DIRECTED_PACK_THRESHOLD:
                # Each arc contributes twice to the traversal volume (outgoing and incoming).
                info["nnz_counted"] *= 2
                return _symmetrize_directed(graph, info, use_weights=use_weights), info, True, scale_exp
            if not use_weights:
                # Duplicates and A + A.T must add up unit weights (multiplicities),
                # so the fix-ups and the driver read the unit values as weights.
                graph.data = _nonzero_mask(graph.data).astype(np.float32)
                use_weights = True
            if problem == "canonical":
                # Strip ignored diagonal/zero entries after validation so
                # duplicate large self-loops cannot overflow fp64 sums.
                if info["nnz_counted"] < graph.nnz:
                    graph = _drop_ignored_entries(graph, info["nnz_counted"])
                    graph.nnz = int(graph.indices.shape[0])
                if graph.nnz:
                    graph, asymmetric_underflow, can_scale_exp = _canonicalize(
                        graph, info["wmax"], pinned_ptr=pinned.ptr
                    )
                    scale_exp += can_scale_exp
            elif directed:
                if info["nnz_counted"] < graph.nnz:
                    graph = _drop_ignored_entries(graph, info["nnz_counted"])
                    graph.nnz = int(graph.indices.shape[0])
                # Each arc contributes twice to the traversal volume (outgoing and incoming).
                info["nnz_counted"] *= 2
                sym, sym_scale_exp = _symmetrize(graph, n, info["wmax"], directed=True)
                if n > 0:
                    xp = np if sym.host else cp
                    info["has_heavy"] = bool(int(xp.diff(sym.indptr).max()) > _ld.HEAVY_ROW_DEG)
                return sym, info, True, scale_exp + sym_scale_exp
            else:
                asymmetric_underflow = False
                msg = "adjacency is not symmetric; clustering A + A.T instead."
                warnings.warn(msg, UserWarning, skip_file_prefixes=_SKIP)
                # Strip ignored diagonal/zero entries after validation so large
                # self-loops cannot overflow A + A.T.
                if info["nnz_counted"] < graph.nnz:
                    graph = _drop_ignored_entries(graph, info["nnz_counted"])
                    graph.nnz = int(graph.indices.shape[0])
                graph, sym_scale_exp = _symmetrize(graph, n, info["wmax"])
                scale_exp += sym_scale_exp


def _nonzero_mask(data: np.ndarray | cp.ndarray) -> np.ndarray | cp.ndarray:
    """True for every IEEE-754 nonzero float, preserving FP32 subnormals on GPU."""
    xp = np if isinstance(data, np.ndarray) else cp
    if data.dtype == np.float32:
        return (data.view(xp.uint32) & np.uint32(0x7FFFFFFF)) != 0
    if data.dtype == np.float64:
        return (data.view(xp.uint64) & np.uint64(0x7FFFFFFFFFFFFFFF)) != 0
    return data != 0


def _drop_ignored_entries(graph: SimpleNamespace, counted: int) -> SimpleNamespace:
    """Strip ignored diagonal and zero entries in bounded chunks."""
    xp = np if graph.host else cp
    n = graph.indptr.shape[0] - 1
    indptr = xp.zeros(n + 1, dtype=graph.indptr.dtype)
    indices = xp.empty(counted, dtype=graph.indices.dtype)
    data = xp.empty(counted, dtype=graph.data.dtype)
    if counted:
        # Filter inside <= 2**20-element chunks so CuPy's int32 boolean-mask
        # count cannot overflow at nnz >= 2**31 and no full-length index vector
        # is retained.
        step = 1 << 20
        pos = 0
        for i in range(0, graph.nnz, step):
            end = min(i + step, graph.nnz)
            data_chunk = graph.data[i:end]
            nz = xp.flatnonzero(_nonzero_mask(data_chunk))
            if nz.size:
                rows = xp.searchsorted(graph.indptr, nz + i, side="right") - 1
                cols = graph.indices[i:end][nz]
                mask = cols != rows
                kept_cols = cols[mask]
                if kept_cols.size:
                    kept_rows = rows[mask]
                    k = int(kept_cols.size)
                    indices[pos : pos + k] = kept_cols
                    data[pos : pos + k] = data_chunk[nz[mask]]
                    # `kept_rows` is monotonically non-decreasing; count occupied runs
                    # in O(k) scratch without allocating an O(n) bincount buffer.
                    change = xp.flatnonzero(kept_rows[1:] != kept_rows[:-1]) + 1
                    starts = xp.empty(change.size + 1, dtype=xp.int64)
                    starts[0] = 0
                    starts[1:] = change
                    ends = xp.empty_like(starts)
                    ends[:-1] = change
                    ends[-1] = k
                    indptr[kept_rows[starts] + 1] += (ends - starts).astype(indptr.dtype, copy=False)
                    pos += k
        if pos != counted:
            msg = f"leiden: expected {counted} counted entries, got {pos}"
            raise RuntimeError(msg)
        xp.cumsum(indptr, out=indptr)
    return SimpleNamespace(
        indptr=indptr,
        indices=indices,
        data=data,
        host=graph.host,
    )


def _to_device(csr) -> SimpleNamespace:
    """Copy host input to the device (GPUs that cannot read it in place).

    int64 column indices are narrowed to int32 on the device chunk by chunk;
    values outside ``[0, n)`` become -1, which `_ld.ingest_check` rejects.
    """
    narrow = csr.indices.dtype == np.int64
    indices = cp.empty(csr.indices.shape[0], dtype=cp.int32 if narrow else csr.indices.dtype)
    data = cp.empty(csr.data.shape[0], dtype=csr.data.dtype)
    _copy_to_device(csr.indices, indices, narrow_n=csr.shape[0] if narrow else None)
    _copy_to_device(csr.data, data)
    return SimpleNamespace(indptr=cp.asarray(csr.indptr), indices=indices, data=data, host=False)


def _copy_to_device(src: np.ndarray, dst: cp.ndarray, *, narrow_n=None) -> None:
    """Copy ``src`` into ``dst`` through two pinned buffers.

    The copies overlap. With ``narrow_n``, the int64 ``src`` is narrowed into the int32 ``dst``.
    """
    stream = cp.cuda.get_current_stream()
    src = np.ascontiguousarray(src)
    count = src.shape[0]
    step = max(1, min(count, _H2D_CHUNK_BYTES // src.itemsize))
    n_buffers = min(2, -(-count // step))
    pinned = [cp.cuda.alloc_pinned_memory(step * src.itemsize) for _ in range(n_buffers)]
    staging = [cp.empty(step, dtype=src.dtype) for _ in range(n_buffers)] if narrow_n is not None else None
    copied = [None] * n_buffers  # event: the copy out of pinned[b] is done
    try:
        for i, lo in enumerate(range(0, count, step)):
            hi, b = min(lo + step, count), i % n_buffers
            if copied[b] is not None:
                copied[b].synchronize()
            host = np.frombuffer(pinned[b], dtype=src.dtype, count=hi - lo)
            host[...] = src[lo:hi]
            target = dst[lo:hi] if staging is None else staging[b][: hi - lo]
            cp.cuda.runtime.memcpyAsync(
                target.data.ptr,
                host.ctypes.data,
                host.nbytes,
                cp.cuda.runtime.memcpyHostToDevice,
                stream.ptr,
            )
            if staging is not None:
                _ld.narrow_indices(target, dst=dst[lo:hi], n=narrow_n, stream=stream.ptr)
            copied[b] = stream.record()
    finally:
        stream.synchronize()


def _canonicalize(
    graph: SimpleNamespace,
    max_weight: float = 0.0,
    *,
    pinned_ptr: int,
) -> tuple[SimpleNamespace, bool, int]:
    """Sort rows and sum duplicates (fp64, stored order) on the device."""
    stream = cp.cuda.get_current_stream().ptr
    indptr_in = cp.asarray(graph.indptr)
    indices_in = cp.asarray(graph.indices)
    raw_data = cp.asarray(graph.data)
    scale_exp = 0
    scale = 1.0
    lossy_threshold = 0.0
    if raw_data.dtype == np.float64 and graph.nnz > 1 and max_weight >= np.finfo(np.float64).max / (4.0 * graph.nnz):
        # Power-of-two scaling with conservative headroom keeps counted FP64
        # duplicate sums finite under sequential rounding without altering
        # modularity or fixed-point quantization.
        scale_exp = int(graph.nnz).bit_length() + 2
        scale = float(np.ldexp(1.0, -scale_exp))
        candidate = float(np.ldexp(np.finfo(np.float64).tiny, scale_exp))
        if bool(cp.any((raw_data > 0.0) & (raw_data < candidate))):
            lossy_threshold = candidate
    res = _ld.canonicalize(
        indptr_in,
        indices=indices_in,
        data=raw_data,
        scale=scale,
        lossy_threshold=lossy_threshold,
        stream=stream,
    )
    if lossy_threshold > 0.0:
        indptr, indices, out_data, small_vals = res
        small_info = _ld.ingest_check(
            indptr,
            indices=indices,
            data=small_vals,
            use_weights=True,
            pinned=pinned_ptr,
            stream=stream,
        )
        asymmetric_underflow = not small_info["symmetric"]
    else:
        indptr, indices, out_data = res
        asymmetric_underflow = False
    return SimpleNamespace(indptr=indptr, indices=indices, data=out_data, host=False), asymmetric_underflow, scale_exp


def _symmetrize_directed(graph: SimpleNamespace, info: dict, *, use_weights: bool) -> SimpleNamespace:
    """Build a symmetric traversal CSR on the device with unique columns per row, keeping out and in weights separate.

    Diagonal and non-positive entries are dropped. Surviving outgoing entries stay in sorted order,
    followed by an appended incoming-only tail carrying ``data = 0`` that may be unsorted, so overall
    row order is unspecified.
    """
    indptr, indices, data, incoming, sym_wmax, exact_f32, has_heavy = _ld.symmetrize_directed(
        graph.indptr,
        indices=graph.indices,
        data=graph.data,
        use_weights=use_weights,
        stream=cp.cuda.get_current_stream().ptr,
        validated=True,
    )
    info["sym_wmax"] = float(sym_wmax)
    info["has_heavy"] = bool(has_heavy)
    if exact_f32:
        info["flags"] |= _ld.FLAG_DIRECTED_EXACT_F32
    return SimpleNamespace(indptr=indptr, indices=indices, data=data, incoming=incoming, host=False)


# CuPy's float32 cast can flush subnormals to zero. A positive subnormal
# represents its mantissa times 2**-149. Widen it without float32 arithmetic.
_widen_weights = cp.ElementwiseKernel(
    "uint32 bits",
    "float64 weight",
    "weight = bits < 0x00800000u ? (double)bits * 0x1p-149 : (double)__uint_as_float(bits);",
    "leiden_widen_weights",
)


def _symmetrize(
    graph: SimpleNamespace, n: int, max_weight: float, *, directed: bool = False
) -> tuple[SimpleNamespace, int]:
    """Build a symmetric CSR for traversal, retaining both arc weights for directed modularity."""
    # cupyx indexes up to 2 * nnz entries with int32; directed fallback also runs on the host past its threshold.
    host = graph.host or 2 * graph.nnz >= (_DIRECTED_PACK_THRESHOLD if directed else 2**31)
    if host:
        xp, sp = np, sparse
        data, indices, indptr = (cp.asnumpy(a) for a in (graph.data, graph.indices, graph.indptr))
    else:
        xp, sp = cp, cpx_sparse
        data = graph.data
        indices, indptr = (x.astype(cp.int32, copy=False) for x in (graph.indices, graph.indptr))
    scale_exp = 0
    if not directed:
        if data.dtype == np.float32 and max_weight > np.finfo(np.float32).max / 2:
            data = data.astype(np.float64) if host else _widen_weights(data.view(cp.uint32))
        elif data.dtype == np.float64 and max_weight > np.finfo(np.float64).max / 2:
            # Halving keeps reciprocal sums finite and preserves modularity and
            # power-of-two fixed-point quantization (shifting s0 by +1).
            min_pos = float(np.nextafter(0.0, 1.0))
            data = xp.maximum(data * 0.5, min_pos)
            scale_exp = 1
    # Packing A and A.T into separate components gives both directions the
    # same CSR offsets. Even reciprocal float64 maxima stay representable.
    if directed:
        complex_dtype = xp.result_type(data.dtype, np.complex64)
        forward = xp.zeros(data.shape, dtype=complex_dtype)
        forward.real = data
        reverse = xp.zeros(data.shape, dtype=complex_dtype)
        reverse.imag = data  # a copy preserves fp32 subnormals, unlike multiplication by 1j
        a = (
            sp.csr_matrix((forward, indices, indptr), shape=(n, n))
            + sp.csr_matrix((reverse, indices, indptr), shape=(n, n)).T
        ).tocsr()
        a.sort_indices()
        incoming = xp.ascontiguousarray(a.data.imag)
        a.data = xp.ascontiguousarray(a.data.real)
    else:
        a = sp.csr_matrix((data, indices, indptr), shape=(n, n))
        a = (a + a.T).tocsr()
    if host and not graph.host:
        result = _to_device(a)
        if directed:
            incoming = cp.asarray(incoming)
    else:
        result = SimpleNamespace(
            indptr=xp.ascontiguousarray(a.indptr),
            indices=xp.ascontiguousarray(a.indices),
            data=xp.ascontiguousarray(a.data),
            host=graph.host,
        )
    if directed:
        result.incoming = incoming
    return result, scale_exp


# One workspace buffer per device, kept between calls. Under an allocator that
# does not pool (rsc's default), every workspace costs a cudaMalloc and a
# cudaFree (on the GB10 about 50 ms per GB). A call takes the cached buffer if
# it is large enough and leaves its own if it is at most
# `_WORKSPACE_CACHE_BYTES` and 1/16 of the device memory. The driver never
# reads workspace bytes the call has not written, so reuse cannot change a
# result.
_WORKSPACE_CACHE: dict[int, cp.ndarray] = {}
_ARENA_CACHE: dict[int, list[cp.ndarray]] = {}
_PINNED_CACHE: dict[int, list[cp.cuda.PinnedMemoryPointer]] = {}
_PINNED_LOCK = Lock()
_TOTAL_MEM: dict[int, int] = {}
_READS_HOST_MEM: dict[int, bool] = {}
_MAX_ARENA_CACHE_BLOCKS = 16


def _evict_device_caches(device: int) -> bool:
    ws = _WORKSPACE_CACHE.pop(device, None)
    arena = _ARENA_CACHE.pop(device, None)
    return ws is not None or bool(arena)


def _clear_device_caches() -> None:
    _WORKSPACE_CACHE.clear()
    _ARENA_CACHE.clear()


def _clear_all_caches() -> None:
    _clear_device_caches()
    with _PINNED_LOCK:
        _PINNED_CACHE.clear()


atexit.register(_clear_all_caches)
with suppress(ImportError):
    from rmm import register_reinitialize_hook

    register_reinitialize_hook(_clear_device_caches)


def _device_total_mem(device: int) -> int:
    total = _TOTAL_MEM.get(device)
    if total is None:
        total = cp.cuda.Device(device).mem_info[1]
        _TOTAL_MEM[device] = total
    return total


@contextmanager
def _lease_pinned(device: int):
    """Exclusively lease one pinned readback buffer for ``device``."""
    with _PINNED_LOCK:
        pool = _PINNED_CACHE.get(device)
        buf = pool.pop() if pool else None
    if buf is None:
        with cp.cuda.Device(device):
            buf = cp.cuda.alloc_pinned_memory(_ld.PINNED_BYTES)
    try:
        yield buf
    finally:
        with _PINNED_LOCK:
            _PINNED_CACHE.setdefault(device, []).append(buf)


def _workspace_cache_applies() -> bool:
    """True if the current CuPy allocator makes a cudaMalloc per allocation."""
    return _WORKSPACE_CACHE_BYTES > 0 and _current_memory_kind() is not None


_DLPACK_CUDA = 2
_DLPACK_CUDA_MANAGED = 13


def _current_memory_kind() -> int | None:
    """DLPack device type of RMM's active non-pooling resource, if in use."""
    try:
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
    except ImportError:
        return None
    if cp.cuda.get_allocator() is not rmm_cupy_allocator:
        return None
    resource = type(rmm.mr.get_current_device_resource())
    if resource is rmm.mr.CudaMemoryResource:
        return _DLPACK_CUDA
    if resource is rmm.mr.ManagedMemoryResource:
        return _DLPACK_CUDA_MANAGED
    return None


def _pop_cached_workspace(device: int, kind: int | None) -> cp.ndarray | None:
    buffer = _WORKSPACE_CACHE.pop(device, None)
    if buffer is not None and _workspace_cache_applies() and kind in (None, _memory_kind(buffer)):
        return buffer
    return None


def _pop_cached_arena(device: int, kind: int | None) -> list[cp.ndarray]:
    blocks = _ARENA_CACHE.pop(device, None)
    if not blocks or not _workspace_cache_applies():
        return []
    return [b for b in blocks if kind in (None, _memory_kind(b))]


def _cache_workspace(buffer: cp.ndarray) -> int:
    device = cp.cuda.Device().id
    limit = min(_WORKSPACE_CACHE_BYTES, _device_total_mem(device) // 16)
    if buffer.nbytes <= limit and _workspace_cache_applies():
        _WORKSPACE_CACHE[device] = buffer
        return buffer.nbytes
    return 0


def _cache_arena(device: int, blocks: list[cp.ndarray], ws_bytes: int) -> None:
    if not blocks or not _workspace_cache_applies():
        return
    limit = min(_WORKSPACE_CACHE_BYTES, _device_total_mem(device) // 16)
    budget = limit - ws_bytes
    if budget <= 0:
        return
    kept: list[cp.ndarray] = []
    used = 0
    for blk in sorted(blocks, key=lambda b: b.nbytes, reverse=True):
        if blk.device.id == device and used + blk.nbytes <= budget and len(kept) < _MAX_ARENA_CACHE_BLOCKS:
            kept.append(blk)
            used += blk.nbytes
    if kept:
        _ARENA_CACHE[device] = kept


def _memory_kind(array: cp.ndarray) -> int:
    """DLPack device type of a device array: CUDA or CUDA managed memory."""
    return array.__dlpack_device__()[0]


def _reads_host_memory(device: int) -> bool:
    """Whether the GPU reads pageable host memory directly.

    True through the host page tables (ATS, e.g. GB10); HMM-only systems and discrete GPUs get a device copy.
    """
    reads = _READS_HOST_MEM.get(device)
    if reads is None:
        rt = cp.cuda.runtime
        reads = all(
            rt.deviceGetAttribute(attr, device)
            for attr in (
                rt.cudaDevAttrPageableMemoryAccess,
                rt.cudaDevAttrPageableMemoryAccessUsesHostPageTables,
            )
        )
        _READS_HOST_MEM[device] = reads
    return reads


def _host_labels(shape: tuple[int, int]) -> np.ndarray:
    """int32 labels the native call copies each resolution into, in pages touched first (on the GB10 up to 50x faster)."""
    codes = np.empty(shape, dtype=np.int32)
    codes.reshape(-1).view(np.uint8)[::4096] = 0
    return codes


def _compact_initial_membership(initial_membership, n: int) -> cp.ndarray | None:
    """Validate and rank the ids (order-preserving, as the driver's COMPACT)."""
    if initial_membership is None:
        return None
    if isinstance(initial_membership, cp.ndarray):
        membership = _copy_to_gpu(_as_aligned_contiguous_cupy(initial_membership), cp.cuda.Device().id)
    else:
        membership = cp.asarray(np.asarray(initial_membership))
    if membership.shape != (n,) or membership.dtype.kind not in "iu":
        msg = f"initial_membership must hold one integer cluster id for each of the {n} cells."
        raise ValueError(msg)
    if n and int(membership.min()) < 0:
        msg = "initial_membership must not contain negative cluster ids."
        raise ValueError(msg)
    _, ranks = cp.unique(membership, return_inverse=True)
    return cp.ascontiguousarray(ranks.ravel(), dtype=cp.int32)


def _leiden_cugraph(
    adjacency,
    resolutions: list[float],
    *,
    rng: np.random.Generator,
    theta: float | None,
    dtype: str | np.dtype,
    use_dask: bool,
    use_weights: bool,
    max_iter: int = _CUGRAPH_MAX_ITER,
    objective_function: str = "modularity",
) -> list[SimpleNamespace]:
    """Run :func:`cugraph.leiden` once per resolution."""
    if objective_function.lower() != "modularity":
        msg = "flavor='cugraph' only supports objective_function='modularity'."
        raise NotImplementedError(msg)
    # cuGraph's leiden is seeded: one seed per resolution, kept for a retry
    seeds = [_seed_from_rng(rng) for _ in resolutions]
    kw = {"seeds": seeds, "theta": theta, "dtype": dtype, "use_weights": use_weights, "max_iter": max_iter}
    if use_dask:  # an out-of-memory worker leaves the others hanging: no retry
        groups = _cugraph_groups(adjacency, resolutions, **kw, use_dask=True)
    else:
        try:
            groups = _cugraph_groups(adjacency, resolutions, **kw, use_dask=False)
        except (MemoryError, RuntimeError) as err:
            is_oom = (
                isinstance(err, MemoryError)
                or (isinstance(err, cp.cuda.runtime.CUDARuntimeError) and err.status == 2)
                or "out_of_memory" in str(err)
                or "out of memory" in str(err).lower()
            )
            if not is_oom or _current_memory_kind() == _DLPACK_CUDA_MANAGED:
                raise
            groups = None  # the retry starts after the failed call has been freed
        if groups is None:
            msg = "cuGraph ran out of GPU memory; retrying in CUDA managed memory (slower)."
            warnings.warn(msg, UserWarning, skip_file_prefixes=_SKIP)
            with _managed_memory():
                groups = _cugraph_groups(adjacency, resolutions, **kw, use_dask=False)
    parts = []
    for group, modularity in groups:
        membership, n_clusters = _size_ordered_codes(group)
        # cuGraph's modularity (not always that of the returned partition)
        parts.append(SimpleNamespace(membership=membership, modularity=float(modularity), n_clusters=n_clusters))
    return parts


def _cugraph_groups(
    adjacency, resolutions, *, seeds, theta, dtype, use_weights, max_iter, use_dask
) -> list[tuple[np.ndarray, float]]:
    """Communities and cuGraph's modularity of every resolution; cuGraph's graph is freed on return."""
    culeiden = _import_cugraph(use_dask=use_dask).leiden
    create_graph = _create_graph_dask if use_dask else _create_graph
    g = create_graph(adjacency, dtype, use_weights=use_weights)
    groups = []
    try:
        for resolution, seed in zip(resolutions, seeds, strict=True):
            leiden_parts, modularity = culeiden(
                g,
                resolution=resolution,
                random_state=seed,
                theta=1.0 if theta is None else theta,
                max_iter=max_iter,
            )
            if use_dask:
                leiden_parts = leiden_parts.to_backend("pandas").compute()
            else:
                leiden_parts = leiden_parts.to_pandas()
            groups.append((_vertex_groups(leiden_parts, adjacency.shape[0]), modularity))
    finally:
        # tear down the comms even on failure: later Dask calls would fail
        if use_dask:
            import cugraph.dask.comms.comms as Comms

            Comms.destroy()
    return groups


_MANAGED_MEMORY_USERS: dict[int, tuple] = {}
_MANAGED_MEMORY_LOCK = Lock()


@contextmanager
def _managed_memory():
    """Route cuGraph's and CuPy's allocations through RMM to CUDA managed memory, which can exceed the GPU."""
    import rmm
    from rmm.allocators.cupy import rmm_cupy_allocator

    # Concurrent retries share one managed resource per device until the last one leaves.
    device = cp.cuda.Device().id
    with _MANAGED_MEMORY_LOCK:
        previous, users = _MANAGED_MEMORY_USERS.get(device, (None, 0))
        if not users:
            previous = rmm.mr.get_per_device_resource(device)
            rmm.mr.set_per_device_resource(device, rmm.mr.ManagedMemoryResource())
        _MANAGED_MEMORY_USERS[device] = previous, users + 1
    try:
        with cp.cuda.using_allocator(rmm_cupy_allocator):
            yield
    finally:
        with _MANAGED_MEMORY_LOCK:
            _, users = _MANAGED_MEMORY_USERS[device]
            if users == 1:
                rmm.mr.set_per_device_resource(device, previous)
                del _MANAGED_MEMORY_USERS[device]
            else:
                _MANAGED_MEMORY_USERS[device] = previous, users - 1


def _vertex_groups(leiden_parts: pd.DataFrame, n: int) -> np.ndarray:
    """Community of each vertex from cuGraph's (vertex, partition) frame."""
    partition = leiden_parts["partition"].to_numpy().astype(np.int64)
    # vertices missing from the frame (isolated ones in a Dask graph) stay alone
    offset = int(partition.max()) + 1 if partition.size else 0
    groups = np.arange(n, dtype=np.int64) + offset
    groups[leiden_parts["vertex"].to_numpy()] = partition
    return groups


def _size_ordered_codes(groups: np.ndarray) -> tuple[np.ndarray, int]:
    """Relabel to 0..C-1 by decreasing size; equal sizes by their first vertex."""
    _, first, inverse, counts = np.unique(groups, return_index=True, return_inverse=True, return_counts=True)
    order = np.lexsort((first, -counts))
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    return rank[inverse].astype(np.int32), int(order.size)

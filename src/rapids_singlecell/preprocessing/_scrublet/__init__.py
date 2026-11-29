from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict

import cupy as cp
import numpy as np
import pandas as pd
from anndata import AnnData
from cupyx.scipy import sparse
from scanpy import logging as logg
from scverse_misc import deprecated_arg

from rapids_singlecell import preprocessing as pp
from rapids_singlecell._compat import DaskArray
from rapids_singlecell._utils._random import (
    RNGLike,
    SeedLike,
    _accepts_legacy_random_state,
    _LegacyRng,
)
from rapids_singlecell.get import X_to_GPU, _get_arr
from rapids_singlecell.get._out import (
    DEPR_BATCH_KEY,
    DEPR_USE,
    _out_dests,
    _resolve,
    _use_args,
    _write_dests,
    deprecated_copy,
)
from rapids_singlecell.get._utils import AdRef, LayerAcc, _get_vec, _to_numpy_1d

from . import pipeline
from .core import Scrublet

if TYPE_CHECKING:
    from rapids_singlecell.preprocessing._neighbors import _Metrics


class ScrubletResult(NamedTuple):
    """Outputs of :func:`~rapids_singlecell.pp.scrublet`."""

    doublet_score: Any
    """Doublet scores for each observed transcriptome."""
    predicted_doublet: Any
    """Boolean indicating predicted doublet status."""


class ScrubletOut(TypedDict, total=False):
    """Where a mapping `out` of :func:`~rapids_singlecell.pp.scrublet` writes each output."""

    doublet_score: AdRef | str
    predicted_doublet: AdRef | str


def scrublet_split_batches(capture: pd.Series, *, max_size: int, rng: SeedLike | RNGLike | None = None) -> pd.Series:
    """Assign cells within each capture to random groups of at most `max_size` for Scrublet.

    Parameters
    ----------
    capture
        Per-cell capture library labels, for example `adata.obs["library"]`.
    max_size
        Maximum cells per scoring group. Smaller captures stay together. If the final
        group would contain fewer than half this many cells, balance the last two groups.
    rng
        Seed or generator for assigning cells to groups, independent of the Scrublet RNG.

    Returns
    -------
    A categorical Series with the input index and unique group IDs across captures.
    Save it in `.obs` and pass that column to :func:`scrublet` as `batch`. Each group
    fits its own model and threshold, so splitting can change doublet calls.
    """
    if isinstance(max_size, bool) or not isinstance(max_size, int | np.integer) or max_size < 1:
        raise ValueError("max_size must be a positive integer.")
    if capture.isna().any():
        raise ValueError("Every cell must have a capture label.")

    max_size = int(max_size)
    rng = np.random.default_rng(rng)
    codes = np.empty(len(capture), dtype=np.intp)
    # Scrublet spawns RNGs in sorted label order. Reserve each capture's original slot.
    captures = capture.groupby(capture.to_numpy(), sort=True).indices
    n_groups = len(captures)
    for capture_id, rows in enumerate(captures.values()):
        codes[rows] = capture_id
        if len(rows) <= max_size:
            continue
        cuts = np.arange(max_size, len(rows), max_size)
        if 2 * (len(rows) - cuts[-1]) < max_size:
            cuts[-1] = (cuts[-1] - max_size + len(rows)) // 2
        for group in np.split(rng.permutation(rows), cuts)[1:]:
            codes[group] = n_groups
            n_groups += 1
    categories = pd.RangeIndex(n_groups).astype(str).str.zfill(len(str(n_groups - 1)))
    labels = pd.Categorical.from_codes(codes, categories=categories)
    return pd.Series(labels, index=capture.index, name="scrublet_batch")


@_accepts_legacy_random_state(0)
@deprecated_arg("batch_key", DEPR_BATCH_KEY)
@deprecated_copy
def scrublet(
    adata: AnnData,
    adata_sim: AnnData | None = None,
    *,
    batch: AdRef | str | None = None,
    sim_doublet_ratio: float = 2.0,
    expected_doublet_rate: float = 0.05,
    stdev_doublet_rate: float = 0.02,
    synthetic_doublet_umi_subsampling: float = 1.0,
    knn_dist_metric: _Metrics = "euclidean",
    normalize_variance: bool = True,
    log_transform: bool = False,
    mean_center: bool = True,
    n_prin_comps: int = 30,
    use_approx_neighbors: bool = True,
    get_doublet_neighbor_parents: bool = False,
    n_neighbors: int | None = None,
    threshold: float | None = None,
    verbose: bool = True,
    rng: SeedLike | RNGLike | None = None,
    use: LayerAcc | str | None = None,
    out: ScrubletOut | bool = False,
    # deprecated
    copy: bool = False,
    batch_key: str | None = None,
) -> AnnData | ScrubletResult | None:
    """Predict doublets using Scrublet :cite:p:`Wolock2019`.

    Predict cell doublets using a nearest-neighbor classifier of observed
    transcriptomes and simulated doublets. Works best if the input is a raw
    (unnormalized) counts matrix from a single sample or a collection of
    similar samples from the same experiment.
    This function is a wrapper around functions that pre-process using rapids-singlecell
    and directly call functions of Scrublet(). You may also undertake your own
    preprocessing, simulate doublets with
    :func:`~rapids_singlecell.pp.scrublet_simulate_doublets`, and run the core scrublet
    function :func:`~rapids_singlecell.pp.scrublet` with ``adata_sim`` set.

    Parameters
    ----------
    adata
        The annotated data matrix of shape ``n_obs`` × ``n_vars``. Rows
        correspond to cells and columns to genes. Expected to be un-normalised
        where adata_sim is not supplied, in which case doublets will be
        simulated and pre-processing applied to both objects. If adata_sim is
        supplied, this should be the observed transcriptomes processed
        consistently (filtering, transform, normalisaton, hvg) with adata_sim.
    adata_sim
        (Advanced use case) Optional annData object generated by
        :func:`~rapids_singlecell.pp.scrublet_simulate_doublets`, with same number of vars
        as adata. This should have been built from adata_obs after
        filtering genes and cells and selecting highly-variable genes.
    batch
        Optional annotation discriminating between batches, e.g. `A.obs['batch']` (or `'obs.batch'`).
        Required with Dask counts. Each capture library is processed on one GPU and must
        fit there together with its simulated doublets and scoring intermediates.
        Dask inputs must use internally simulated doublets.
    sim_doublet_ratio
        Number of doublets to simulate relative to the number of observed
        transcriptomes.
    expected_doublet_rate
        Where adata_sim not supplied, the estimated doublet rate for the
        experiment.
    stdev_doublet_rate
        Where adata_sim not supplied, uncertainty in the expected doublet rate.
    synthetic_doublet_umi_subsampling
        Where adata_sim not supplied, rate for sampling UMIs when creating
        synthetic doublets. If 1.0, each doublet is created by simply adding
        the UMI counts from two randomly sampled observed transcriptomes. For
        values less than 1, the UMI counts are added and then randomly sampled
        at the specified rate.
    knn_dist_metric
        Distance metric used when finding nearest neighbors. For list of
        valid values, see the documentation :class:`cuml.neighbors.NearestNeighbors`.
    normalize_variance
        If True, normalize the data such that each gene has a variance of 1.
        :class:`cuml.decomposition.tsvd.TruncatedSVD` will be used for dimensionality
        reduction, unless `mean_center` is True.
    log_transform
        Whether to use :func:`~rapids_singlecell.pp.log1p` to log-transform the data
        prior to PCA.
    mean_center
        If True, center the data such that each gene has a mean of 0.
        :class:`cuml.decomposition.pca.PCA` will be used for dimensionality
        reduction.
    n_prin_comps
        Number of principal components used to embed the transcriptomes prior
        to k-nearest-neighbor graph construction.
    use_approx_neighbors
        Does not affect the results, just here to stay consistent with :func:`scanpy.pp.scrublet`.
    get_doublet_neighbor_parents
        If True, return (in .uns) the parent transcriptomes that generated the
        doublet neighbors of each observed transcriptome. This information can
        be used to infer the cell states that generated a given doublet state.
    n_neighbors
        Number of neighbors used to construct the KNN graph of observed
        transcriptomes and simulated doublets. If ``None``, this is
        automatically set to ``np.round(0.5 * np.sqrt(n_obs))``.
    threshold
        Doublet score threshold for calling a transcriptome a doublet. If
        `None`, this is set automatically by looking for the minimum between
        the two modes of the `doublet_scores_sim_` histogram. It is best
        practice to check the threshold visually using the
        `doublet_scores_sim_` histogram and/or based on co-localization of
        predicted doublets in a 2-D embedding.
    verbose
        If :data:`True`, log progress updates.
    rng
        Random seed or :class:`~numpy.random.Generator` for doublet simulation
        and nearest neighbors.
        The superseded `random_state` argument is still accepted.
    use
        Which matrix holds the raw counts, e.g. `A.X` or `A.layers['counts']`.
        Strings are resolved by :meth:`anndata.acc.AdAcc.resolve`, e.g. `'layers.counts'`.
    out
        A mapping (:class:`~rapids_singlecell.pp.ScrubletOut`) from output names to accessors
        writes only the outputs it names, e.g. `{'doublet_score': A.obs['scrublet_score']}`;
        the `.uns` entry is named after `doublet_score`'s key, so it has to be included.
        If `True`, the outputs are returned as a :class:`~rapids_singlecell.pp.ScrubletResult`
        (without the `.uns` entry). If `False`, they are written to their default places below.
    batch_key
        The name of a `.obs` column, i.e. `batch_key='b'` is `batch=A.obs['b']`.

    Returns
    -------
    A :class:`~rapids_singlecell.pp.ScrubletResult` if `out=True`, else `None`.
    By default sets the following fields (see `out` for others):

    ``.obs['doublet_score']``
        Doublet scores for each observed transcriptome

    ``.obs['predicted_doublet']``
        Boolean indicating predicted doublet status

    ``.uns['scrublet']['doublet_scores_sim']``
        Doublet scores for each simulated doublet transcriptome

    ``.uns['scrublet']['doublet_parents']``
        Pairs of ``.obs_names`` used to generate each simulated doublet
        transcriptome

    ``.uns['scrublet']['parameters']``
        Dictionary of Scrublet parameters

    See Also
    --------
    :func:`~rapids_singlecell.pp.scrublet_simulate_doublets`: Run Scrublet's doublet
        simulation separately for advanced usage.
    :func:`~scanpy.pl.scrublet_score_distribution`: Plot histogram of doublet
        scores for observed transcriptomes and simulated doublets.
    """
    rng = np.random.default_rng(rng)
    dests = _out_dests(
        out,
        None,
        dests=lambda _: ScrubletResult({"obs": "doublet_score"}, {"obs": "predicted_doublet"}),
        kinds=ScrubletResult({"obs"}, {"obs"}),
        uns=True,
        default="scrublet",
        primary=False,
    )
    if batch_key is not None:
        if batch is not None:
            raise TypeError("Pass either `batch` or `batch_key`, not both.")
        batch = batch_key
    elif isinstance(batch, str):
        batch = _resolve(batch, vec=True)

    start = logg.info("Running Scrublet")

    # work on the counts and the names only: the steps below never write into the matrix they are given
    adata_obs = AnnData(
        _get_arr(adata, dim="obs", **_use_args(use, kinds=(LayerAcc,))),
        obs=pd.DataFrame(index=adata.obs_names),
        var=pd.DataFrame(index=adata.var_names),
    )
    is_dask = isinstance(adata_obs.X, DaskArray)
    if is_dask and batch is None:
        raise ValueError("Dask counts require a `batch` annotation identifying capture libraries.")
    if is_dask and adata_sim is not None:
        raise ValueError("Passing `adata_sim` with Dask counts is unsupported.")
    keep_uns = dests is not True

    def _run_scrublet(
        ad_obs: AnnData,
        ad_sim: AnnData | None = None,
        *,
        rng: np.random.Generator,
    ):
        # With no adata_sim we assume the regular use case, starting with raw
        # counts and simulating doublets

        if ad_sim is None:
            pp.filter_genes(ad_obs, min_cells=3, verbose=False)
            pp.filter_cells(ad_obs, min_genes=3, verbose=False)

            # Select genes on log-normalized counts, then simulate from the matching raw counts.
            ad_obs.layers["raw"] = ad_obs.X.copy()
            pp.normalize_total(ad_obs)
            logged = AnnData(pp.log1p(ad_obs.X), obs=ad_obs.obs, var=ad_obs.var)
            hvg = pp.highly_variable_genes(logged, flavor="seurat", out=True)
            del logged
            ad_obs = ad_obs[:, hvg["highly_variable"]].copy()
            ad_sim = scrublet_simulate_doublets(
                AnnData(ad_obs.layers.pop("raw"), obs=ad_obs.obs, var=ad_obs.var),
                sim_doublet_ratio=sim_doublet_ratio,
                synthetic_doublet_umi_subsampling=synthetic_doublet_umi_subsampling,
                rng=rng,
            )

            if log_transform:
                pp.log1p(ad_obs)
                pp.log1p(ad_sim)
            pp.normalize_total(ad_obs, target_sum=1e6)
            pp.normalize_total(ad_sim, target_sum=1e6)

        ad_obs = _scrublet_call_doublets(
            adata_obs=ad_obs,
            adata_sim=ad_sim,
            n_neighbors=n_neighbors,
            expected_doublet_rate=expected_doublet_rate,
            stdev_doublet_rate=stdev_doublet_rate,
            mean_center=mean_center,
            normalize_variance=normalize_variance,
            n_prin_comps=n_prin_comps,
            use_approx_neighbors=use_approx_neighbors,
            knn_dist_metric=knn_dist_metric,
            get_doublet_neighbor_parents=get_doublet_neighbor_parents,
            threshold=threshold,
            rng=rng,
            verbose=verbose,
        )

        info = ad_obs.uns["scrublet"]
        return {
            "obs": ad_obs.obs[list(ScrubletResult._fields)],
            "uns": info if keep_uns else None,
            "threshold_failed": "threshold" not in info,
        }

    if batch is not None:
        try:
            batch_info = np.asarray(_to_numpy_1d(_get_vec(adata, batch, dim="obs")))
        except KeyError as e:
            raise ValueError(f"Could not find `batch` ({batch!r}) in the input AnnData object.") from e

        # Run Scrublet independently on batches and return just the
        # scrublet-relevant parts of the objects to add to the input object

        if is_dask:
            batches, scrubbed = _scrublet_dask_batches(
                adata_obs.X, batch_info, _run_scrublet, rng, subsampling=synthetic_doublet_umi_subsampling < 1
            )
            if verbose:
                failed = batches[[r["threshold_failed"] for r in scrubbed]].tolist()
                if failed:
                    logg.warning(
                        f"Scrublet could not set a threshold for captures {failed}. They received no doublet calls."
                    )
        else:
            batches = np.unique(batch_info)
            scrubbed = [
                _run_scrublet(adata_obs[batch_info == batch].copy(), adata_sim, rng=sub_rng)
                for batch, sub_rng in zip(batches, rng.spawn(len(batches)), strict=True)
            ]
        scrubbed_obs = pd.concat([scrub["obs"] for scrub in scrubbed])
        # Save the .uns from each batch separately, and record that we've done
        # batched analysis, so e.g. the plotting function knows what to do.
        uns = {
            "batches": dict(zip(batches, [scrub["uns"] for scrub in scrubbed], strict=True)),
            "batched_by": _ref_to_uns(batch, batch_info),
        }
    else:
        scrubbed = _run_scrublet(adata_obs, adata_sim, rng=rng)
        scrubbed_obs, uns = scrubbed["obs"], scrubbed["uns"]

    logg.info("    Scrublet finished", time=start)
    # Copy outcomes in input order (cells filtered out in preprocessing get NaN)
    scrubbed_obs = scrubbed_obs.reindex(pd.RangeIndex(adata.n_obs) if is_dask else adata.obs_names)
    vals = ScrubletResult(*(scrubbed_obs[name].to_numpy() for name in ScrubletResult._fields))
    if dests is True:
        return vals
    uns_key, dests = dests
    _write_dests(adata, vals, dests)
    adata.uns[uns_key] = uns
    return None


def _gather_capture(X, rows):
    if rows[-1] - rows[0] + 1 == len(rows):
        capture = X[rows[0] : rows[-1] + 1]
    else:
        starts = np.r_[0, np.cumsum(X.chunks[0])]
        cuts = rows.searchsorted(starts)

        def select_rows(block, block_id):
            i = block_id[0]
            return block[rows[cuts[i] : cuts[i + 1]] - starts[i]]

        # Slice inside each read task. Rechunking skips the zero-length output chunks.
        capture = X.map_blocks(select_rows, chunks=(tuple(np.diff(cuts)), X.chunks[1]), meta=X._meta)
    return capture.rechunk((-1, -1)).to_delayed().item()


def _scrublet_dask_batches(X, batch_info, run, rng, *, subsampling):
    """Score each capture on a worker and map its surviving cells back to input row positions."""
    from copy import copy
    from itertools import islice

    import dask
    from dask.base import get_scheduler

    if len(batch_info) == 0 or pd.isna(batch_info).any():
        raise ValueError("Dask counts require a capture library label for every cell in `batch`.")
    groups = pd.Series(batch_info).groupby(batch_info, sort=True).indices
    legacy = isinstance(rng, _LegacyRng)
    legacy_seed = rng.arg if legacy and isinstance(rng.arg, int | np.integer) else None
    # A mutable legacy seed or UMI subsampling advances the same RandomState across captures.
    carry_state = legacy and (legacy_seed is None or subsampling)
    state = rng.state if carry_state else None

    @dask.delayed
    def score(matrix, batch_rng):
        if legacy:
            rs = copy(batch_rng) if carry_state else None
            batch_rng = _LegacyRng(legacy_seed if legacy_seed is not None else rs, rs)
        return run(AnnData(X_to_GPU(matrix)), rng=batch_rng), batch_rng.state if carry_state else None

    try:
        from distributed import Client
    except ImportError:
        client = None
    else:
        owner = getattr(get_scheduler(), "__self__", None)
        client = owner if isinstance(owner, Client) else None

    captures = zip(groups.values(), rng.spawn(len(groups)), strict=True)
    results = []
    # Bound the gathers as well as the scores. Interleaved groups may reread a source chunk.
    while len(results) < len(groups):
        workers = list(client.nthreads()) if client is not None and not carry_state else []
        wave = islice(captures, max(1, len(workers)))
        tasks = [score(_gather_capture(X, rows), state if legacy else child) for rows, child in wave]
        if client is None:
            completed = dask.compute(*tasks, scheduler="synchronous")
        elif len(tasks) == 1:
            completed = client.compute(tasks, sync=True)
        else:
            completed = _score_on_workers(client, tasks, workers)
        for result, next_state in completed:
            results.append(result)
            if carry_state:
                state = next_state
    if carry_state:
        rng.state.set_state(state.get_state())
    for rows, result in zip(groups.values(), results, strict=True):
        obs = result["obs"]
        obs.index = rows[obs.index.to_numpy(dtype=np.intp)]
        if carry_state and result["uns"] is not None:
            result["uns"]["parameters"]["random_state"] = rng.arg
    return batch_info[[rows[0] for rows in groups.values()]], results


def _score_on_workers(client, tasks, workers):
    from distributed import wait

    futures = [client.compute(task, workers=worker) for task, worker in zip(tasks, workers, strict=False)]
    # Dask can wait indefinitely for a pinned worker whose replacement has a new address.
    with client.as_current():
        while True:
            try:
                wait(futures, timeout=5)
            except TimeoutError:
                active = client.nthreads()
                if any(w not in active and not f.done() for w, f in zip(workers, futures, strict=False)):
                    client.cancel(futures)
                    raise RuntimeError(
                        "A Dask worker left while Scrublet was scoring captures. Retry the call."
                    ) from None
            else:
                return client.gather(futures)


def _ref_to_uns(ref: AdRef | str, vals: np.ndarray) -> str | np.ndarray:
    """Accessors can't be stored in `.uns`: a column becomes its name, anything else its values."""
    if isinstance(ref, str):
        return ref
    from anndata.acc import MetaAcc

    return ref.idx if isinstance(ref.acc, MetaAcc) else vals


def _scrublet_call_doublets(
    adata_obs: AnnData,
    adata_sim: AnnData,
    *,
    n_neighbors: int | None = None,
    expected_doublet_rate: float = 0.05,
    stdev_doublet_rate: float = 0.02,
    mean_center: bool = True,
    normalize_variance: bool = True,
    n_prin_comps: int = 30,
    use_approx_neighbors: bool = True,
    knn_dist_metric: _Metrics = "euclidean",
    get_doublet_neighbor_parents: bool = False,
    threshold: float | None = None,
    rng: np.random.Generator,
    verbose: bool = True,
) -> AnnData:
    """Core function for predicting doublets using Scrublet.

    Predict cell doublets using a nearest-neighbor classifier of observed
    transcriptomes and simulated doublets.

    Parameters
    ----------
    adata_obs
        The annotated data matrix of shape ``n_obs`` × ``n_vars``. Rows
        correspond to cells and columns to genes. Should be normalised with
        :func:`~rapids_singlecell.pp.normalize_total` and filtered to include only highly
        variable genes.
    adata_sim
        Anndata object generated by
        :func:`~rapids_singlecell.pp.scrublet_simulate_doublets`, with same number of vars
        as adata_obs. This should have been built from adata_obs after
        filtering genes and cells and selecting highly-variable genes.
    n_neighbors
        Number of neighbors used to construct the KNN graph of observed
        transcriptomes and simulated doublets. If ``None``, this is
        automatically set to ``np.round(0.5 * np.sqrt(n_obs))``.
    expected_doublet_rate
        The estimated doublet rate for the experiment.
    stdev_doublet_rate
        Uncertainty in the expected doublet rate.
    mean_center
        If True, center the data such that each gene has a mean of 0.
        :class:`cuml.decomposition.PCA` will be used for dimensionality
        reduction.
    normalize_variance
        If True, normalize the data such that each gene has a variance of 1.
        :class:`cuml.decomposition.tsvd.TruncatedSVD` will be used for dimensionality
        reduction, unless `mean_center` is True.
    n_prin_comps
        Number of principal components used to embed the transcriptomes prior
        to k-nearest-neighbor graph construction.
    use_approx_neighbors
        Does not affect the results, just here to stay consistent with :func:`scanpy.pp.scrublet`.
    knn_dist_metric
        Distance metric used when finding nearest neighbors. For list of
        valid values, see the documentation cuml.neighbors.NearestNeighbors.
    get_doublet_neighbor_parents
        If True, return the parent transcriptomes that generated the
        doublet neighbors of each observed transcriptome. This information can
        be used to infer the cell states that generated a given
        doublet state.
    threshold
        Doublet score threshold for calling a transcriptome a doublet. If
        `None`, this is set automatically by looking for the minimum between
        the two modes of the `doublet_scores_sim_` histogram. It is best
        practice to check the threshold visually using the
        `doublet_scores_sim_` histogram and/or based on co-localization of
        predicted doublets in a 2-D embedding.
    rng
        Random generator for doublet simulation and nearest neighbors.
    verbose
        If :data:`True`, log progress updates.

    Returns
    -------
    if ``copy=True`` it returns or else adds fields to ``adata``:

    ``.obs['doublet_score']``
        Doublet scores for each observed transcriptome

    ``.obs['predicted_doublets']``
        Boolean indicating predicted doublet status

    ``.uns['scrublet']['doublet_scores_sim']``
        Doublet scores for each simulated doublet transcriptome

    ``.uns['scrublet']['doublet_parents']``
        Pairs of ``.obs_names`` used to generate each simulated doublet transcriptome

    ``.uns['scrublet']['parameters']``
        Dictionary of Scrublet parameters
    """
    meta_random_state = {"random_state": rng.arg} if isinstance(rng, _LegacyRng) else {}

    # Estimate n_neighbors if not provided, and create scrublet object.

    if n_neighbors is None:
        n_neighbors = int(round(0.5 * np.sqrt(adata_obs.shape[0])))

    # Note: Scrublet() will sparse adata_obs.X if it's not already, but this
    # matrix won't get used if we pre-set the normalised slots.

    scrub = Scrublet(
        adata_obs.X,
        n_neighbors=n_neighbors,
        expected_doublet_rate=expected_doublet_rate,
        stdev_doublet_rate=stdev_doublet_rate,
        rng=rng,
    )
    del scrub._counts_obs
    # Ensure normalised matrix sparseness as Scrublet does
    # https://github.com/swolock/scrublet/blob/67f8ecbad14e8e1aa9c89b43dac6638cebe38640/src/scrublet/scrublet.py#L100

    scrub._counts_obs_norm = sparse.csc_matrix(adata_obs.X)
    scrub._counts_sim_norm = sparse.csc_matrix(adata_sim.X)
    del adata_obs.X
    scrub.doublet_parents_ = adata_sim.obsm["doublet_parents"]

    # Call scrublet-specific preprocessing where specified

    if mean_center and normalize_variance:
        pipeline.zscore(scrub)
    elif mean_center:
        pipeline.mean_center(scrub)
    elif normalize_variance:
        pipeline.normalize_variance(scrub)

    # Do PCA. Scrublet fits to the observed matrix and decomposes both observed
    # and simulated based on that fit, so we'll just let it do its thing rather
    # than trying to use Scanpy's PCA wrapper of the same functions.

    if mean_center:
        logg.info("Embedding transcriptomes using PCA...")
        pipeline.pca(scrub, n_prin_comps=n_prin_comps)
    else:
        logg.info("Embedding transcriptomes using Truncated SVD...")
        pipeline.truncated_svd(scrub, n_prin_comps=n_prin_comps)

    # Score the doublets

    scrub.calculate_doublet_scores(
        use_approx_neighbors=use_approx_neighbors,
        distance_metric=knn_dist_metric,
        get_doublet_neighbor_parents=get_doublet_neighbor_parents,
    )

    # Actually call doublets

    scrub.call_doublets(threshold=threshold, verbose=verbose)

    # Store results in AnnData for return

    adata_obs.obs["doublet_score"] = scrub.doublet_scores_obs_

    # Store doublet Scrublet metadata

    adata_obs.uns["scrublet"] = {
        "doublet_scores_sim": scrub.doublet_scores_sim_,
        "doublet_parents": adata_sim.obsm["doublet_parents"],
        "parameters": {
            "expected_doublet_rate": expected_doublet_rate,
            "sim_doublet_ratio": (
                adata_sim.uns.get("scrublet", {}).get("parameters", {}).get("sim_doublet_ratio", None)
            ),
            "n_neighbors": n_neighbors,
            **meta_random_state,
        },
    }

    # If threshold hasn't been located successfully then we couldn't make any
    # predictions. The user will get a warning from Scrublet, but we need to
    # set the boolean so that any downstream filtering on
    # predicted_doublet=False doesn't incorrectly filter cells. The user can
    # still use this object to generate the plot and derive a threshold
    # manually.

    if hasattr(scrub, "threshold_"):
        adata_obs.uns["scrublet"]["threshold"] = scrub.threshold_
        adata_obs.obs["predicted_doublet"] = scrub.predicted_doublets_
    else:
        adata_obs.obs["predicted_doublet"] = False

    if get_doublet_neighbor_parents:
        adata_obs.uns["scrublet"]["doublet_neighbor_parents"] = scrub.doublet_neighbor_parents_

    return adata_obs


@_accepts_legacy_random_state(0)
@deprecated_arg("layer", DEPR_USE)
def scrublet_simulate_doublets(
    adata: AnnData,
    *,
    use: LayerAcc | str | None = None,
    layer: str | None = None,
    sim_doublet_ratio: float = 2.0,
    synthetic_doublet_umi_subsampling: float = 1.0,
    rng: SeedLike | RNGLike | None = None,
) -> AnnData:
    """
    Simulate doublets by adding the counts of random observed transcriptome pairs.

    Parameters
    ----------
    adata
        The annotated data matrix of shape ``n_obs`` × ``n_vars``. Rows
        correspond to cells and columns to genes. Genes should have been
        filtered for expression and variability, and the object should contain
        raw expression of the same dimensions.
    use
        Which matrix holds the raw counts, e.g. `A.X` or `A.layers['counts']`.
        Strings are resolved by :meth:`anndata.acc.AdAcc.resolve`, e.g. `'layers.counts'`.
    layer
        Deprecated, `layer='k'` is `use=A.layers['k']`.
    sim_doublet_ratio
        Number of doublets to simulate relative to the number of observed
        transcriptomes. If `None`, self.sim_doublet_ratio is used.
    synthetic_doublet_umi_subsampling
        Rate for sampling UMIs when creating synthetic doublets. If 1.0,
        each doublet is created by simply adding the UMIs from two randomly
        sampled observed transcriptomes. For values less than 1, the
        UMI counts are added and then randomly sampled at the specified
        rate.
    rng
        Random seed or :class:`~numpy.random.Generator` for doublet simulation.
        The superseded `random_state` argument is still accepted.

    Returns
    -------
    adata : anndata.AnnData with simulated doublets in .X
        Adds fields to ``adata``:

        ``.obsm['scrublet']['doublet_parents']``
            Pairs of ``.obs_names`` used to generate each simulated doublet transcriptome

        ``.uns['scrublet']['parameters']``
            Dictionary of Scrublet parameters

    See Also
    --------
    :func:`~rapids_singlecell.pp.scrublet`: Main way of running Scrublet, runs
        preprocessing, doublet simulation (this function) and calling.
    :func:`~scanpy.pl.scrublet_score_distribution`: Plot histogram of doublet
        scores for observed transcriptomes and simulated doublets.
    """
    rng = np.random.default_rng(rng)

    X = _get_arr(adata, dim="obs", **_use_args(use, kinds=(LayerAcc,), layer=layer))
    scrub = Scrublet(X, rng=rng)

    scrub.simulate_doublets(
        sim_doublet_ratio=sim_doublet_ratio,
        synthetic_doublet_umi_subsampling=synthetic_doublet_umi_subsampling,
    )

    adata_sim = AnnData(scrub._counts_sim)
    adata_sim.obs["n_counts"] = scrub._total_counts_sim.get()
    adata_sim.obsm["doublet_parents"] = scrub.doublet_parents_  # .get()
    adata_sim.uns["scrublet"] = {"parameters": {"sim_doublet_ratio": sim_doublet_ratio}}
    return adata_sim

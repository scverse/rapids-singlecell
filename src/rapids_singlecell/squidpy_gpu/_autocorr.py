from __future__ import annotations

from itertools import batched, zip_longest
from typing import (
    TYPE_CHECKING,
    Literal,
)

import cupy as cp
import numpy as np
import pandas as pd
from cupyx import empty_pinned
from cupyx.scipy import sparse as sparse_gpu
from scipy import sparse
from statsmodels.stats.multitest import multipletests

from rapids_singlecell._cuda import _autocorr_cuda as _ac
from rapids_singlecell._utils import parse_device_ids
from rapids_singlecell.get import X_to_GPU, _get_obs_rep
from rapids_singlecell.get._anndata import CPU_ARRAY_TYPE, GPU_ARRAY_TYPE
from rapids_singlecell.preprocessing._utils import _sparse_to_dense
from rapids_singlecell.tools._rank_genes_groups._utils import _data_device

from ._spatial_data import _extract_adata
from ._utils import _check_precision_issues, _g_moments, _p_value_calc

if TYPE_CHECKING:
    from collections.abc import Sequence

    from anndata import AnnData
    from spatialdata import SpatialData


def _is_csr(matrix):
    return isinstance(matrix, (sparse.csr_matrix, sparse.csr_array, sparse_gpu.csr_matrix)) and matrix.shape[1] < 2**31


def _csr_buffers_contiguous(matrix):
    return all(array.flags.c_contiguous for array in (matrix.data, matrix.indices, matrix.indptr))


def _can_pack_csr(matrix):
    """Input layout accepted by the shared host and device CSR range loaders."""
    with _data_device(matrix):
        return (
            _is_csr(matrix)
            and matrix.dtype in (np.float32, np.float64)
            and matrix.indices.dtype == matrix.indptr.dtype
            and matrix.indices.dtype in (np.int32, np.int64)
            and matrix.indptr.size < 2**31
            and matrix.has_sorted_indices
        )


def _csr_blocks(matrix, gene_mask, start, stop, width):
    """Expand device CSR into row-major scoring blocks."""
    n_cells, dtype = matrix.shape[0], matrix.dtype
    indices = matrix.indices.astype(cp.int32, copy=False)
    # The prefix sum maps a source column to its position among selected genes.
    offsets = None if gene_mask is None else cp.asarray(np.pad(gene_mask.cumsum(dtype=np.int32), (1, 0)))
    # Expand several adjacent blocks per CSR scan, up to 128 MiB per tile.
    blocks_per_tile = max(1, (128 << 20) // (n_cells * width * dtype.itemsize))
    for first in range(start, stop, blocks_per_tile * width):
        count = min(stop - first, blocks_per_tile * width)
        tile = cp.zeros(((count + width - 1) // width, n_cells, width), dtype=dtype)
        _ac.csr_blocks(
            matrix.indptr,
            indices,
            matrix.data,
            first=first,
            gene_offsets=offsets,
            out=tile,
            canonical=matrix.has_canonical_format,
            stream=cp.cuda.get_current_stream().ptr,
        )
        for index, block in enumerate(tile):
            yield cp.ascontiguousarray(block[:, : count - index * width])


def _empty_host_panel(size, dtype):
    try:
        return empty_pinned(size, dtype)
    except cp.cuda.runtime.CUDARuntimeError as error:
        if error.status != cp.cuda.runtime.errorMemoryAllocation:
            raise
        return np.empty(size, dtype)


def _host_sparse_panel(matrix, columns):
    if isinstance(columns, slice):
        start, stop = columns.start, columns.stop
    else:
        start, stop = int(columns[0]), int(columns[-1]) + 1
        if stop - start != len(columns):
            return matrix[:, columns]
    if start == 0 and stop == matrix.shape[1]:
        return matrix
    if matrix.format == "csc":
        from rapids_singlecell.tools._rank_genes_groups._wilcoxon_host import _csc_column_shard

        return _csc_column_shard(matrix, start, stop)
    if _csr_buffers_contiguous(matrix) and _can_pack_csr(matrix):
        from rapids_singlecell._cuda import _wilcoxon_cuda as _wc

        arrays = _wc.csr_column_range_gather_host(
            matrix.data, matrix.indices, matrix.indptr, start, stop, empty=_empty_host_panel
        )
        panel = sparse.csr_matrix(arrays, shape=(matrix.shape[0], stop - start), copy=False)
        if getattr(matrix, "_has_canonical_format", False):
            panel.has_canonical_format = True
        return panel
    return matrix[:, start:stop]


def _gene_blocks(matrix, gene_mask, start, stop, *, width, dtype, low_memory):
    """Stream gene panels to the scoring GPU; reuse CSR already on the device."""
    device = cp.cuda.Device().id
    host_sparse = sparse.issparse(matrix)
    if not host_sparse and not low_memory and _is_csr(matrix):
        matrix = X_to_GPU(matrix, device=device, dtype=dtype)
        yield from _csr_blocks(matrix, gene_mask, start, stop, width)
        return

    columns = None if gene_mask is None else np.flatnonzero(gene_mask)
    panel_width = width
    if host_sparse and matrix.format == "csr" and not low_memory:
        # Convert the transfer target to columns using the mean number of entries per gene.
        storage = max(1, matrix.nnz * (dtype.itemsize + matrix.indices.itemsize))
        estimated = matrix.shape[1] * (256 << 20) // storage
        panel_width = max(width, min(2048, estimated) // width * width)
    for first in range(start, stop, panel_width):
        genes = slice(first, min(first + panel_width, stop))
        selected = genes if columns is None else columns[genes]
        if host_sparse:
            panel = _host_sparse_panel(matrix, selected)
        else:
            with _data_device(matrix):
                panel = matrix[:, selected]
        panel = X_to_GPU(panel, device=device, dtype=dtype)
        if panel.shape[1] > width:
            yield from _csr_blocks(panel, None, 0, panel.shape[1], width)
        else:
            yield _sparse_to_dense(panel, order="C") if sparse_gpu.issparse(panel) else cp.ascontiguousarray(panel)


def _block_scores(expression, graph, row_weights, col_weights, keys, *, total, uniform, geary, permutation=None):
    """Return the observed scores and the change under each permutation of graph rows."""
    n_cells, n_genes = expression.shape
    stream = cp.cuda.get_current_stream().ptr
    # Keep the accumulated lag in float64 so rounding does not break permutation ties.
    lag = None if keys is None else cp.empty(expression.shape, dtype=cp.float64)
    center_lag = lag is not None and not geary and not uniform
    # Keep the compensated sums for centering separate from the observed statistics.
    stats = cp.zeros((6 if center_lag else 4, n_genes))
    offsets = cp.empty(n_genes, dtype=expression.dtype)
    # Permute W(x - mean) directly for Moran. With equal row sums the
    # correction is constant and cancels in every lag difference.
    _ac.observed(
        *graph,
        expression,
        row_weights,
        col_weights,
        offsets=offsets,
        lag=lag,
        stats=stats,
        geary=geary,
        center_lag=center_lag,
        stream=stream,
    )
    sum_x, sum_x2, weighted_x, numerator = stats[:4]
    mean = sum_x / n_cells
    sum_squared_deviations = sum_x2 - mean * sum_x
    if geary:
        scale = (n_cells - 1) / (2 * total * sum_squared_deviations)
        observed = numerator * scale
    else:
        scale = (n_cells / total) / sum_squared_deviations
        observed = (numerator + mean * (mean * total - weighted_x)) * scale
    if keys is None:
        return observed, None
    # Centered Moran lags reuse the single-term kernel for uniform row sums.
    needs_weights = geary and not uniform
    out = cp.zeros((len(keys), 2 if needs_weights else 1, n_genes))
    _ac.sums(
        expression,
        lag,
        row_weights,
        keys,
        offsets=offsets,
        out=out,
        geary=geary,
        uniform=not needs_weights,
        stream=stream,
        permutation=permutation,
    )
    lag_change = out[:, 0]
    weight_change = out[:, 1] if needs_weights else 0
    change = (weight_change - 2 * lag_change if geary else lag_change) * scale
    return observed, change


def _score_gene_shard(source, gene_mask, start, stop, *, width, low_memory, device, graph, keys, total, uniform, geary):
    """Queue one score block at a time on this GPU's current stream."""
    result_columns = range(start, stop, width)
    with cp.cuda.Device(device) as target:
        indptr, indices, weights, row_weights, col_weights = graph
        if (
            not low_memory
            and gene_mask is None
            and isinstance(source, sparse_gpu.csr_matrix)
            and source.data.device != target
            and _can_pack_csr(source)
        ):
            from rapids_singlecell.tools._rank_genes_groups._wilcoxon_host import _device_column_shard

            source = _device_column_shard(source, start, stop, device, dtype=weights.dtype)
            start, stop = 0, stop - start
        keys = None if keys is None else cp.asarray(keys)
        permutation = None
        if keys is not None and len(keys) == 1 and not low_memory:
            permutation = cp.empty(row_weights.size, dtype=cp.int32)
            _ac.permutation(keys[0], out=permutation, stream=cp.cuda.get_current_stream().ptr)
        blocks = _gene_blocks(source, gene_mask, start, stop, width=width, dtype=weights.dtype, low_memory=low_memory)

    for first in result_columns:
        with cp.cuda.Device(device):
            observed, changes = _block_scores(
                next(blocks),
                (indptr, indices, weights),
                row_weights,
                col_weights,
                keys,
                total=total,
                uniform=uniform,
                geary=geary,
                permutation=permutation,
            )
            if changes is None:
                statistics = observed[None, :]
            elif len(changes) == 1:
                statistics = cp.stack((observed, changes[0]))
            else:
                exceedances = ((observed + changes) >= observed).sum(axis=0)
                statistics = cp.stack((observed, exceedances, changes.mean(axis=0), changes.var(axis=0)))
        yield first, statistics


def _score_shards(source, gene_mask, remaining, graphs, keys, *, width, low_memory, total, uniform, geary):
    devices = [device for device, genes in remaining.items() if genes]
    shards = [
        _score_gene_shard(
            source,
            gene_mask,
            remaining[device].start,
            remaining[device].stop,
            width=min(width, len(remaining[device])),
            low_memory=low_memory,
            device=device,
            graph=graphs[device],
            keys=keys,
            total=total,
            uniform=uniform,
            geary=geary,
        )
        for device in devices
    ]
    # Queue scoring before downloading results so the CPU can pack the next host panel while the GPU runs.
    rounds = 64 if sparse.issparse(source) and not low_memory else 1
    for batch in batched(zip_longest(*shards), rounds, strict=False):
        for blocks in batch:
            yield from (block for block in blocks if block is not None)


def _score_genes(source, gene_mask, adjacency, row_weights, col_weights, *, total, mode, n_perms, seed, devices):
    """Split genes across devices. Every gene uses the same seeded permutations."""
    n_cells, n_genes = source.shape
    if gene_mask.all():
        gene_mask = None
    else:
        n_genes = np.count_nonzero(gene_mask)
        # For a tiny host panel, transfer just the selected columns.
        if n_genes <= 4 and not (isinstance(source, cp.ndarray) or sparse_gpu.issparse(source)):
            source = source[:, gene_mask]
            gene_mask = None
    n_blocks = (n_genes + 31) // 32
    devices = devices[:n_blocks]
    # A single draw can score several warps of genes before the next host transfer.
    width = 32
    if n_perms == 1:
        width = max(32, min(192, (128 << 20) // (n_cells * adjacency.dtype.itemsize)))
        width -= width % 32
    keys = None
    if n_perms:
        keys = np.random.default_rng(seed).integers(0, 2**32, size=(n_perms, _ac.ROUNDS), dtype=np.uint32)
    uniform = bool(n_perms) and bool(cp.all(row_weights == row_weights[0]))
    graph = (adjacency.indptr, adjacency.indices.astype(cp.int32, copy=False), adjacency.data, row_weights, col_weights)
    graphs = {device: tuple(X_to_GPU(array, device=device) for array in graph) for device in devices}
    remaining = {}
    for index, device in enumerate(devices):
        start = (index * n_blocks // len(devices)) * 32
        stop = min(n_genes, ((index + 1) * n_blocks // len(devices)) * 32)
        remaining[device] = range(start, stop)
    n_statistics = 1 if not n_perms else 2 if n_perms == 1 else 4
    results = np.empty((n_statistics, n_genes), dtype=np.float64)
    low_memory = False
    allocator = cp.cuda.get_allocator()
    pool = None
    if not isinstance(getattr(allocator, "__self__", None), cp.cuda.MemoryPool):
        # Reuse temporaries without synchronizing cudaFree between scoring blocks.
        pool = cp.cuda.MemoryPool(allocator)
        with _data_device(source):
            pool_devices = set(devices) | {cp.cuda.Device().id}
    while True:
        try:
            with cp.cuda.using_allocator(pool.malloc if pool is not None and not low_memory else allocator):
                for start, statistics in _score_shards(
                    source,
                    gene_mask,
                    remaining,
                    graphs,
                    keys,
                    width=width,
                    low_memory=low_memory,
                    total=total,
                    uniform=uniform,
                    geary=mode == "geary",
                ):
                    with statistics.device as device:
                        host = statistics.get()
                    _check_precision_issues(host[0], adjacency.dtype)
                    stop = start + host.shape[1]
                    results[:, start:stop] = host
                    remaining[device.id] = range(stop, remaining[device.id].stop)
                    del statistics
            break
        except MemoryError:
            width = min(width, max(map(len, remaining.values())))
            if not low_memory:
                low_memory = True
            elif width > 1:
                width //= 2
            else:
                raise
        finally:
            if pool is not None:
                for device in pool_devices:
                    with cp.cuda.Device(device):
                        pool.free_all_blocks()

    score = results[0]
    if n_perms == 1:
        change = results[1]
        with np.errstate(invalid="ignore"):
            return score, (score + change >= score, change, change - change)
    return score, results[1:] if n_perms else None


def spatial_autocorr(
    adata: AnnData | SpatialData,
    *,
    table_key: str | None = None,
    connectivity_key: str = "spatial_connectivities",
    genes: str | Sequence[str] | None = None,
    mode: Literal["moran", "geary"] = "moran",
    transformation: bool = True,
    n_perms: int | None = None,
    two_tailed: bool = False,
    corr_method: str | None = "fdr_bh",
    layer: str | None = None,
    use_raw: bool = False,
    use_sparse: bool = True,
    dtype: np.dtype | None = None,
    multi_gpu: bool | list[int] | str | None = None,
    seed: int | None = None,
    copy: bool = False,
) -> pd.DataFrame | None:
    """
    Calculate spatial autocorrelation for genes in an AnnData object.

    This function computes spatial autocorrelation scores (Moran's I or Geary's C) for each gene in an AnnData object.
    The function also calculates p-values and corrected p-values for multiple testing.

    Note:
        The precision (float32 or float64) is determined by the input data dtype.
        For best numerical stability, especially with genes having low variance,
        use float64 input data.

    Parameters
    ----------
        adata
            In-memory AnnData or a SpatialData object containing an in-memory table.
            GPU CSR expression and connectivity matrices require contiguous data, indices, and indptr arrays.
        table_key
            Key in ``SpatialData.tables``; required for SpatialData input.
            All reads and writes use this table; ignored for AnnData input.
        connectivity_key
            Key of the connectivity matrix in `adata.obsp`, by default "spatial_connectivities".
        genes
            Genes for which to compute the autocorrelation scores. If None, all genes or highly variable genes will be used.
        mode
            Spatial autocorrelation method to use, either "moran" or "geary", by default "moran".
        transformation
            If True, row-normalize the connectivity matrix, by default True.
            Moran's I includes the factor `n_obs / sum(weights)` after this optional normalization.
        n_perms
            Number of permutations of the connectivity graph rows for calculating p-values.
            If None or 0, only analytical p-values are calculated.
        two_tailed
            If True, calculate two-tailed analytical p-values, by default False.
            Does not affect permutation-based p-values.
        corr_method
            Multiple testing correction method, by default "fdr_bh". Each p-value column
            is corrected over the genes with a finite p-value in that column.
        layer
            Layer in the AnnData object to use, by default None.
        use_raw
            If True, use the raw data in the AnnData object, by default False.
        use_sparse
            Retained for compatibility. Sparse input is processed in gene blocks.
        dtype
            Floating-point dtype for expression values, scores and variances; p-values are float64. Defaults to the
            input dtype for float32 and float64, and to float32 for other input dtypes.
            For best numerical stability, especially with genes having low variance, use `np.float64`.
        multi_gpu
            GPUs that share the calculation. Each GPU scores its own subset of genes.
            - None: Use all GPUs if available (default)
            - True: Use all available GPUs
            - False: Use only the current GPU
            - list[int]: Use specific GPU IDs (e.g., [0, 2])
            - str: Comma-separated GPU IDs (e.g., "0,2")
        seed
            Seed for the keyed permutations of the graph rows, shared across genes and GPUs.
        copy
            If True, return the results as a DataFrame instead of storing them in `adata.uns`, by default False.

    Returns
    -------
            DataFrame containing the autocorrelation scores, p-values, and corrected p-values for each gene. \
            If `copy` is False, the results are stored in `adata.uns['moranI']` or `adata.uns['gearyC']`
            and None is returned. With permutations, `pval_sim` is the empirical p-value, `var_sim` is the
            variance of the permuted scores, and `pval_z_sim` uses a normal approximation to those scores.

    Notes
    -----
    For `n_perms` permutations, let `b` count permuted scores greater than or equal to the observed score.
    The empirical p-value is ``(min(b, n_perms - b) + 1) / (n_perms + 1)``, following Squidpy's convention.
    Ties are included in `b`. If every permutation ties with the observed score, `pval_sim` is
    ``1 / (n_perms + 1)``, `var_sim` is zero, and `pval_z_sim` is undefined (NaN).
    Moran permutations center the spatial lag before shuffling on graphs with unequal row sums to
    preserve ties that could otherwise be broken by floating-point cancellation.
    """
    adata = _extract_adata(adata, table_key=table_key)
    if adata.isbacked:
        raise TypeError("spatial_autocorr requires an in-memory AnnData.")
    if genes is None:
        if "highly_variable" in adata.var:
            genes = adata.var_names[adata.var["highly_variable"]].values
        else:
            genes = adata.var_names.values
    if isinstance(genes, str):
        genes = [genes]
    if use_raw:
        if adata.raw is None:
            raise AttributeError("No `.raw` attribute found. Try specifying `use_raw=False`.")
        genes = [gene for gene in genes if gene in adata.raw.var_names]
        var_names = adata.raw.var_names
        layer = None
    else:
        var_names = adata.var_names
    missing = pd.Index(genes).difference(var_names)
    if len(missing):
        raise KeyError(f"Genes not found: {list(missing[:5])}")
    gene_mask = var_names.isin(genes)
    result_index, result_order = var_names[gene_mask].reindex(genes)

    if mode not in ("moran", "geary"):
        raise ValueError(f"Invalid mode: {mode}")

    source = _get_obs_rep(adata, layer=layer, use_raw=use_raw)
    weights = adata.obsp[connectivity_key]
    for matrix in (source, weights):
        if not isinstance(matrix, (CPU_ARRAY_TYPE, GPU_ARRAY_TYPE)):
            raise TypeError("spatial_autocorr requires in-memory expression and connectivity matrices.")
        if isinstance(matrix, sparse_gpu.csr_matrix) and not _csr_buffers_contiguous(matrix):
            raise ValueError("GPU CSR inputs require contiguous data, indices, and indptr arrays.")
    compute_dtype = np.dtype(dtype) if dtype is not None else np.dtype(source.dtype)
    if compute_dtype not in (np.float32, np.float64):
        compute_dtype = np.dtype(np.float32)

    n = adata.n_obs
    if not 2 <= n <= np.iinfo(np.int32).max:
        raise ValueError("Spatial autocorrelation needs between 2 and 2**31 - 1 observations.")
    if sparse.issparse(weights):
        weights = weights.tocsr()
    adj = sparse_gpu.csr_matrix(X_to_GPU(weights, device=cp.cuda.Device().id, dtype=compute_dtype))
    if transformation:
        normalized = cp.empty_like(adj.data)
        _ac.normalize(adj.indptr, adj.data, out=normalized, stream=cp.cuda.get_current_stream().ptr)
        # The wrapper owns its data attribute even when the original CSR storage is shared.
        adj.data = normalized
    row, col, moments = _g_moments(adj)
    if not np.isfinite(moments[0]) or moments[0] == 0:
        raise ValueError("Spatial autocorrelation requires a finite, nonzero sum of connectivity weights.")
    score, sim_stats = _score_genes(
        source,
        gene_mask,
        adj,
        row,
        col,
        total=moments[0],
        mode=mode,
        n_perms=n_perms,
        seed=seed,
        devices=parse_device_ids(multi_gpu=multi_gpu),
    )

    params = {"two_tailed": two_tailed}
    if mode == "moran":
        params["stat"] = "I"
        params["expected"] = -1.0 / (adata.shape[0] - 1)
        params["ascending"] = False
        params["mode"] = "moranI"
    else:  # geary
        params["stat"] = "C"
        params["expected"] = 1.0
        params["ascending"] = True
        params["mode"] = "gearyC"

    with np.errstate(divide="ignore"):
        pval_results = _p_value_calc(
            score,
            sim_stats=sim_stats,
            n_perms=n_perms,
            n_obs=n,
            moments=moments,
            params=params,
        )

    df = pd.DataFrame({params["stat"]: score, **pval_results})
    if result_order is not None:
        df = df.take(result_order)
    df.index = result_index

    if corr_method is not None and len(df):
        for pv in filter(lambda x: "pval" in x, df.columns):
            pvalues = df[pv].to_numpy()
            finite = np.isfinite(pvalues)
            pvals_adj = np.full(len(pvalues), np.nan)
            if finite.any():
                pvals_adj[finite] = multipletests(pvalues[finite], alpha=0.05, method=corr_method)[1]
            df[f"{pv}_{corr_method}"] = pvals_adj

    df.sort_values(by=params["stat"], ascending=params["ascending"], inplace=True)
    if compute_dtype == np.float32:
        # float32 p-values underflow to 0 below 1.4e-45.
        df = df.astype({column: np.float32 for column in df if not column.startswith("pval")})
    if copy:
        return df
    adata.uns[params["mode"]] = df
    return None

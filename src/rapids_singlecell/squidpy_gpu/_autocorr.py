from __future__ import annotations

from itertools import zip_longest
from os import sysconf
from typing import (
    TYPE_CHECKING,
    Literal,
)

import cupy as cp
import numpy as np
import pandas as pd
from anndata.abc import CSRDataset
from cupyx.scipy import sparse as sparse_gpu
from scipy import sparse
from statsmodels.stats.multitest import multipletests

from rapids_singlecell._compat import DaskArray
from rapids_singlecell._cuda import _autocorr_cuda as _ac
from rapids_singlecell._utils import parse_device_ids
from rapids_singlecell._utils._multi_gpu import _peer_copy_works
from rapids_singlecell.get import X_to_CPU, X_to_GPU
from rapids_singlecell.preprocessing._utils import _sparse_to_dense
from rapids_singlecell.tools._rank_genes_groups._utils import _data_device

from ._spatial_data import _extract_adata
from ._utils import _check_precision_issues, _g_moments, _p_value_calc

if TYPE_CHECKING:
    from collections.abc import Sequence

    from anndata import AnnData
    from spatialdata import SpatialData


def _csr_fits(matrix, dtype, free_bytes, *, device=None):
    if not isinstance(matrix, (sparse.csr_matrix, sparse.csr_array, sparse_gpu.csr_matrix)):
        return False
    resident = isinstance(matrix, sparse_gpu.csr_matrix) and matrix.data.device == device
    buffers = ((matrix.data, dtype), (matrix.indices, np.dtype(np.int32)), (matrix.indptr, matrix.indptr.dtype))
    required = sum(a.size * t.itemsize for a, t in buffers if not resident or a.dtype != t or not a.flags.c_contiguous)
    if not resident and matrix.indices.dtype == np.int64:
        required += matrix.indices.nbytes
    return matrix.shape[1] < 2**31 and required <= free_bytes // 4


def _can_load_csr_shard(matrix, target, dtype):
    if not isinstance(matrix, sparse_gpu.csr_matrix) or matrix.data.device == target:
        return False
    with matrix.data.device:
        return (
            _csr_fits(matrix, matrix.dtype, matrix.data.device.mem_info[0])
            and _csr_fits(matrix, dtype, target.mem_info[0])
            and matrix.dtype in (np.float32, np.float64)
            and matrix.indices.dtype == matrix.indptr.dtype
            and matrix.indices.dtype in (np.int32, np.int64)
            and matrix.indptr.size < 2**31
            and all(a.flags.c_contiguous for a in (matrix.data, matrix.indices, matrix.indptr))
            and matrix.has_sorted_indices
        )


def _gene_blocks(matrix, gene_mask, start, stop, *, width, dtype):
    """Read selected genes in the row-major layout used by the scoring kernels."""
    device = cp.cuda.Device()
    n_cells = matrix.shape[0]
    free_bytes = device.mem_info[0]
    if _csr_fits(matrix, dtype, free_bytes, device=device):
        matrix = X_to_GPU(matrix, device=device.id, dtype=dtype)
        indptr = cp.ascontiguousarray(matrix.indptr)
        indices = cp.ascontiguousarray(matrix.indices, dtype=cp.int32)
        data = cp.ascontiguousarray(matrix.data)
        canonical = (
            matrix.indptr.flags.c_contiguous and matrix.indices.flags.c_contiguous and matrix.has_canonical_format
        )
        # The prefix sum maps a source column to its position among selected genes.
        offsets = None if gene_mask is None else cp.asarray(np.pad(gene_mask.cumsum(dtype=np.int32), (1, 0)))
        # Expand several adjacent blocks per CSR scan, up to 128 MiB per tile.
        tile_bytes = min(128 << 20, device.mem_info[0] // 4)
        blocks_per_tile = max(1, tile_bytes // (n_cells * width * dtype.itemsize))
        for first in range(start, stop, blocks_per_tile * width):
            count = min(stop - first, blocks_per_tile * width)
            tile = cp.zeros(((count + width - 1) // width, n_cells, width), dtype=dtype)
            _ac.csr_blocks(
                indptr,
                indices,
                data,
                first=first,
                gene_offsets=offsets,
                out=tile,
                canonical=canonical,
                stream=cp.cuda.get_current_stream().ptr,
            )
            for index, block in enumerate(tile):
                yield cp.ascontiguousarray(block[:, : count - index * width])
        return

    columns = None if gene_mask is None else np.flatnonzero(gene_mask)
    row_reads = isinstance(matrix, CSRDataset) or (
        isinstance(matrix, sparse_gpu.csr_matrix)
        and any(not a.flags.c_contiguous for a in (matrix.data, matrix.indices, matrix.indptr))
    )
    # Stage a sparse panel once for several scoring blocks. Row slices keep backed reads bounded.
    panel_width = width
    if row_reads:
        panel_width = max(width, (512 << 20) // (n_cells * (dtype.itemsize + 8) * width) * width)
    elif isinstance(matrix, (sparse.csr_matrix, sparse.csr_array)):
        storage = max(1, matrix.nnz * (dtype.itemsize + matrix.indices.itemsize))
        estimated = matrix.shape[1] * min(512 << 20, free_bytes // 8) // storage
        panel_width = max(width, estimated // width * width)
    for first in range(start, stop, panel_width):
        genes = slice(first, min(first + panel_width, stop))
        selected = genes if columns is None else columns[genes]
        with _data_device(matrix):
            if row_reads:
                row_step = max(1, (32 << 20) // (matrix.shape[1] * (matrix.dtype.itemsize + 8)))
                panel = sparse.vstack(
                    [X_to_CPU(matrix[r : r + row_step])[:, selected] for r in range(0, n_cells, row_step)], format="csr"
                )
            else:
                panel = matrix[:, selected]
        if isinstance(panel, DaskArray):
            panel = panel.compute()
        if panel.shape[1] > width and sparse.issparse(panel) and _csr_fits(panel, dtype, device.mem_info[0]):
            panel = X_to_GPU(panel, device=device.id, dtype=dtype)
            yield from _gene_blocks(panel, None, 0, panel.shape[1], width=width, dtype=dtype)
            continue
        for offset in range(0, panel.shape[1], width):
            block = panel if panel.shape[1] <= width else panel[:, offset : offset + width]
            block = X_to_GPU(block, device=device.id, dtype=dtype)
            yield _sparse_to_dense(block, order="C") if sparse_gpu.issparse(block) else cp.ascontiguousarray(block)


def _block_scores(expression, graph, row_weights, col_weights, keys, *, total, uniform, geary, permutation=None):
    """Return the observed scores and the change under each permutation of graph rows."""
    n_cells, n_genes = expression.shape
    stream = cp.cuda.get_current_stream().ptr
    # Keep the accumulated lag in float64 so rounding does not break permutation ties.
    lag = None if keys is None else cp.empty(expression.shape, dtype=cp.float64)
    stats = cp.zeros((4, n_genes))
    offsets = cp.empty(n_genes, dtype=expression.dtype)
    _ac.observed(
        *graph, expression, row_weights, col_weights, offsets=offsets, lag=lag, stats=stats, geary=geary, stream=stream
    )
    sum_x, sum_x2, weighted_x, numerator = stats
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
    out = cp.zeros((len(keys), 1 if uniform else 2, n_genes))
    _ac.sums(
        expression,
        lag,
        row_weights,
        keys,
        offsets=offsets,
        out=out,
        geary=geary,
        uniform=uniform,
        stream=stream,
        permutation=permutation,
    )
    lag_change = out[:, 0]
    weight_change = 0 if uniform else out[:, 1]
    change = (weight_change - 2 * lag_change if geary else lag_change - mean * weight_change) * scale
    return observed, change


def _score_gene_shard(source, gene_mask, start, stop, *, width, device, graph, keys, total, uniform, geary):
    """Queue one score block at a time on this GPU's current stream."""
    result_columns = range(start, stop, width)
    with cp.cuda.Device(device) as target:
        indptr, indices, weights, row_weights, col_weights = graph
        if gene_mask is None and _can_load_csr_shard(source, target, weights.dtype):
            from rapids_singlecell.tools._rank_genes_groups._wilcoxon_host import _device_column_shard

            source = _device_column_shard(source, start, stop, device, dtype=weights.dtype)
            start, stop = 0, stop - start
        # cudaFree on the default RMM resource synchronizes the device between blocks.
        scratch = cp.cuda.MemoryPool(cp.cuda.get_allocator())
        keys = None if keys is None else cp.asarray(keys)
        permutation = None
        if keys is not None and len(keys) == 1 and row_weights.size * 4 < cp.cuda.Device(device).mem_info[0] // 4:
            permutation = cp.empty(row_weights.size, dtype=cp.int32)
            _ac.permutation(keys[0], out=permutation, stream=cp.cuda.get_current_stream().ptr)
        blocks = _gene_blocks(source, gene_mask, start, stop, width=width, dtype=weights.dtype)

    for first in result_columns:
        with cp.cuda.Device(device), cp.cuda.using_allocator(scratch.malloc):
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


def _score_genes(source, gene_mask, adjacency, row_weights, col_weights, *, total, mode, n_perms, seed, devices):
    """Split genes across devices. Every gene uses the same seeded permutations."""
    n_cells, n_genes = source.shape
    if gene_mask.all():
        gene_mask = None
    else:
        n_genes = np.count_nonzero(gene_mask)
        # For a tiny host panel, transfer just the selected columns.
        if n_genes <= 4 and not (isinstance(source, (cp.ndarray, CSRDataset)) or sparse_gpu.issparse(source)):
            source = source[:, gene_mask]
            gene_mask = None
    n_blocks = (n_genes + 31) // 32
    devices = devices[:n_blocks]
    free_bytes = {}
    pool = getattr(cp.cuda.get_allocator(), "__self__", None)
    for device in devices:
        with cp.cuda.Device(device) as target:
            free_bytes[device] = target.mem_info[0]
            if isinstance(pool, cp.cuda.MemoryPool):
                free_bytes[device] += pool.free_bytes()
                if limit := pool.get_limit():
                    free_bytes[device] = min(free_bytes[device], limit - pool.used_bytes())
    bytes_per_cell = adjacency.dtype.itemsize + (8 if n_perms else 0)
    # A single draw can score several warps of genes before the next host transfer.
    max_width = min(192, (128 << 20) // (n_cells * adjacency.dtype.itemsize)) if n_perms == 1 else 32
    if isinstance(source, CSRDataset) and (n_genes > max(1, max_width) or len(devices) > 1):
        group = getattr(source, "group", None)
        if group is not None and sum(group[k].nbytes for k in ("data", "indices", "indptr")) <= (
            sysconf("SC_AVPHYS_PAGES") * sysconf("SC_PAGE_SIZE") // 4
        ):
            source = source.to_memory()
    # Share a single host upload when the selected GPUs can copy directly from the first.
    if (
        len(devices) > 1
        and sparse.issparse(source)
        and _csr_fits(source, adjacency.dtype, min(free_bytes.values()))
        and all(_peer_copy_works(device, devices[0]) for device in devices[1:])
    ):
        with cp.cuda.Device(devices[0]):
            source = X_to_GPU(source, device=devices[0], dtype=adjacency.dtype)
    keys = None
    if n_perms:
        keys = np.random.default_rng(seed).integers(0, 2**32, size=(n_perms, _ac.ROUNDS), dtype=np.uint32)
    uniform = bool(n_perms) and bool(cp.all(row_weights == row_weights[0]))
    graph = (adjacency.indptr, adjacency.indices.astype(cp.int32, copy=False), adjacency.data, row_weights, col_weights)
    shards = []
    for index, device in enumerate(devices):
        start = (index * n_blocks // len(devices)) * 32
        stop = min(n_genes, ((index + 1) * n_blocks // len(devices)) * 32)
        width = max(1, min(max_width, free_bytes[device] // (2 * n_cells * bytes_per_cell)))
        if width > 32:
            width -= width % 32
        shards.append(
            _score_gene_shard(
                source,
                gene_mask,
                start,
                stop,
                width=min(width, stop - start),
                device=device,
                graph=tuple(X_to_GPU(array, device=device) for array in graph),
                keys=keys,
                total=total,
                uniform=uniform,
                geary=mode == "geary",
            )
        )

    n_statistics = 1 if not n_perms else 2 if n_perms == 1 else 4
    results = np.empty((n_statistics, n_genes), dtype=np.float64)
    # Submit work on each GPU before collecting any of their results.
    for round_of_blocks in zip_longest(*shards):
        for block in round_of_blocks:
            if block is None:
                continue
            start, statistics = block
            with statistics.device:
                host = statistics.get()
            _check_precision_issues(host[0], adjacency.dtype)
            results[:, start : start + host.shape[1]] = host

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
            Annotated data matrix or a SpatialData object containing the selected table.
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
            Number of permutations for calculating p-values, by default None.
        two_tailed
            If True, calculate two-tailed p-values, by default False.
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
            Data type for computation. If None, uses input data dtype.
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
            If `copy` is False, the results are stored in `adata.uns` and None is returned.
    """
    adata = _extract_adata(adata, table_key=table_key)
    if genes is None:
        if "highly_variable" in adata.var:
            genes = adata[:, adata.var["highly_variable"]].var_names.values
        else:
            genes = adata.var_names.values
    if isinstance(genes, str):
        genes = [genes]
    if use_raw:
        if adata.raw is None:
            raise AttributeError("No `.raw` attribute found. Try specifying `use_raw=False`.")
        genes = [gene for gene in genes if gene in adata.raw.var_names]
        source, var_names = adata.raw.X, adata.raw.var_names
    else:
        source = adata.layers[layer] if layer is not None else adata.X
        var_names = adata.var_names
    missing = pd.Index(genes).difference(var_names)
    if len(missing):
        raise KeyError(f"Genes not found: {list(missing[:5])}")
    gene_mask = var_names.isin(genes)
    result_index, result_order = var_names[gene_mask].reindex(genes)

    if mode not in ("moran", "geary"):
        raise ValueError(f"Invalid mode: {mode}")
    compute_dtype = np.dtype(dtype) if dtype is not None else np.dtype(source.dtype)
    if compute_dtype not in (np.float32, np.float64):
        compute_dtype = np.dtype(np.float32)

    n = adata.n_obs
    if not 2 <= n <= np.iinfo(np.int32).max:
        raise ValueError("Spatial autocorrelation needs between 2 and 2**31 - 1 observations.")
    weights = adata.obsp[connectivity_key]
    if sparse.issparse(weights):
        weights = weights.tocsr()
    elif not (sparse_gpu.issparse(weights) or isinstance(weights, cp.ndarray)):
        weights = np.asarray(weights)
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
    if copy:
        return df
    adata.uns[params["mode"]] = df
    return None

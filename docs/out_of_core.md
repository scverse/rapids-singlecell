# Out-of-core with Dask (GPU)

Process datasets larger than GPU memory by chunking work across one or more GPUs with Dask while keeping array blocks on the GPU via CuPy.
For end-to-end notebooks, see the out-of-core and multi-GPU workflows in {doc}`tutorials`.

```{note}
{mod}`rapids_singlecell.io` is experimental. Its function parameters and defaults for chunking and GPU reads may change in future releases.
```

## Quick start

```python
import rapids_singlecell as rsc

client = rsc.dask.start_cluster()  # all visible GPUs
adata = rsc.io.read_lazy("data.zarr")  # uses the active cluster

rsc.pp.calculate_qc_metrics(adata, out=False)
rsc.pp.normalize_total(adata, target_sum=1e4)
rsc.pp.log1p(adata)
rsc.pp.highly_variable_genes(adata, flavor="cell_ranger", n_top_genes=2000)
adata = adata[:, adata.var["highly_variable"]].copy()

rsc.pp.scale(adata, zero_center=False, max_value=10)
rsc.pp.pca(adata, n_comps=100)
adata.obsm["X_pca"] = rsc.get.X_to_CPU(adata.obsm["X_pca"]).compute()

client.close()
client.cluster.close()

rsc.pp.neighbors(adata)
rsc.tl.umap(adata)
```

- {func}`~rapids_singlecell.dask.start_cluster` starts a local Dask-CUDA cluster with one worker per GPU, RMM's asynchronous allocator capped at 75% VRAM, and `protocol="tcp"`, returning a standard Dask {class}`~distributed.Client` (pass a nonzero `pool_size` or `rmm_async=False` to enable RMM's pool allocator and automatic UCX peer-to-peer transfers when available; see the function reference for overrides).
- {func}`~rapids_singlecell.io.read_lazy` opens the full AnnData Zarr store with in-memory `obs`/`var` and a row-chunked GPU-backed Dask `X` (pass `chunks` to override automatic block sizing; see the function reference). When worker GPU reads are enabled, computing other lazy Zarr matrices (`layers`, `raw.X`, `obsm`, `obsp`) on the cluster also decodes them on the GPU, so sparse layers and `raw.X` require CuPy-supported dtypes (or `start_cluster(gpu_reads=False)`).
- With direct GPU reads, lazy chunks stream directly from storage so the pipeline stays out-of-core without calling `.persist()`. If a reduced matrix (such as the 2,000-gene HVG subset) fits comfortably across worker GPUs and you want to avoid rereading chunks during multi-pass steps like {func}`~rapids_singlecell.pp.pca`, you can optionally call `adata.X = adata.X.persist()` and call `client.restart()` once you are done reading `adata.X` (for example, after `adata.obsm["X_pca"]` has been computed) to release worker GPU memory.

```{important}
In Python scripts (rather than notebooks), call {func}`~rapids_singlecell.dask.start_cluster` inside an `if __name__ == "__main__":` block.
Dask spawns workers by re-importing the main script; without this guard, workers fail to start and cluster creation times out.
```

## Working with lazy arrays

Most preprocessing functions operate lazily and build a Dask task graph without executing immediately.
Operations that require reductions — such as {func}`~rapids_singlecell.pp.highly_variable_genes`, {func}`~rapids_singlecell.pp.scale`, and {func}`~rapids_singlecell.pp.pca` — synchronize and trigger computation internally.

- **Persist and chunk sizes**: Call `.persist()` after major transformations or filtering to materialize the reduced matrix in worker GPU memory and shorten later task graphs.
  After filtering cells, chunk sizes along the observation axis can become unknown (`nan`); call `adata.X.compute_chunk_sizes()` so Dask can schedule downstream operations evenly:

  ```python
  adata.X = adata.X.persist()
  adata.X.compute_chunk_sizes()
  ```

  Persisting loads the full matrix into worker GPU memory and can cause out-of-memory errors if the dataset exceeds total cluster VRAM.

- **Computing results explicitly**: Calling `.compute()` gathers the entire result onto the client's GPU, where it must fit in VRAM.
  Wrap arrays with {func}`~rapids_singlecell.get.X_to_CPU` before calling `.compute()` to gather results into host RAM instead:

  ```python
  X_gpu = adata.X.compute()  # gathers onto client GPU
  X_cpu = rsc.get.X_to_CPU(adata.X).compute()  # gathers onto host RAM
  ```

```{tip}
When calling {func}`~rapids_singlecell.pp.scale` on a sparse Dask matrix, pass `zero_center=False` to keep chunks sparse and avoid densifying them in GPU memory.
```

## Fast GPU I/O (optional)

By default, compressed Zarr chunks are decompressed on the CPU and copied to the GPU.
With [zarr-kvikio](https://github.com/scverse/zarr-kvikio), [KvikIO](https://docs.rapids.ai/api/kvikio/stable/), and [nvCOMP](https://developer.nvidia.com/nvcomp) installed, eligible local Zarr chunks are read and decompressed directly in GPU memory (see {ref}`gpu-io-install`).

On an 11.4M-cell atlas (19.5B non-zeros on two GPUs), running `calculate_qc_metrics` through `pca` took 26 s with GPU reads versus ~95 s with CPU decompression.

```python
rsc.io.check("data.zarr")
# Write a separate sharded Zstd-compressed store (256 KiB chunks)
rsc.io.convert_zarr("data.zarr", "data_gpu.zarr")
```

- Local stores (`LocalStore`) with small Zstd-compressed (or uncompressed) chunks grouped into shards qualify for GPU decoding; {func}`~rapids_singlecell.io.check` verifies both `read_lazy` dtype/encoding compatibility and local GPU-read eligibility.
- {func}`~rapids_singlecell.io.convert_zarr` streams expression matrices (`X`, `layers`, and `raw.X`) in an existing AnnData Zarr store into an optimized sharded Zstd layout while copying other elements unchanged and preserving dtype and sparse orientation (`chunk_bytes` and `chunks_per_shard` tune on-disk layout; `read_lazy(..., chunks=...)` controls Dask block size).
- {func}`~rapids_singlecell.dask.start_cluster` enables GPU reads on workers automatically when dependencies are available (`gpu_reads="auto"`); pass `gpu_reads=True` to require them or `gpu_reads=False` to skip activation.

````{dropdown} Advanced GPU I/O (custom clusters, GDS, and single-process reads)
With a custom Dask cluster, activate the worker codec plugin explicitly:

```python
import zarr_kvikio.dask
import rapids_singlecell as rsc

with zarr_kvikio.dask.enable(client):
    adata = rsc.io.read_lazy("data_gpu.zarr", chunks=100_000)
    first_block = adata.X.blocks[0, 0].compute()
```

- **Single-process reads**: Wrap opening and computing the array in `with zarr_kvikio.enable():`.
- **Diagnostics and memory**: Call `zarr_kvikio.check()` to inspect library versions and GPUDirect Storage status, and see [zarr-kvikio](https://github.com/scverse/zarr-kvikio) for codec settings and `zarr_kvikio.release_memory()`.
- **GPUDirect Storage vs. page cache**: GPU reads work with or without [GPUDirect Storage](https://docs.nvidia.com/gpudirect-storage/) (GDS). Without GDS, KvikIO reads through the host page cache and a bounce buffer. Sparse `X` reads into pinned host memory and copies to the GPU by default (fastest from the page cache); set `zarr.config.set({"kvikio.fetch": "kvikio"})` to read via KvikIO (for example, when using GDS).
- **Fallback behavior**: Non-eligible local chunks (such as blosc-compressed stores) fall back to CPU decompression via the previously configured Zarr codec pipeline (e.g., [zarrs](https://zarrs-python.readthedocs.io) or Zarr's fused pipeline) and copy to the GPU. Remote and non-local stores (such as S3 or in-memory stores) use Zarr's standard GPU-buffer pipeline.
- **Chunk sizing**: See {func}`~rapids_singlecell.io.read_lazy` for automatic chunk-size heuristics and the AnnData 0.13.4 note on single-row CSR chunks with GPU decoding.
````

## Tuning cluster resources and multi-GPU

On GPUs that share system RAM, such as the NVIDIA GB10, `start_cluster` converts fractions for `pool_size` and `max_pool_size` to bytes using the total system memory available to Dask. Explicit byte sizes still work as usual.

`````{tab-set}
````{tab-item} Speed (default)
Best when working sets fit across GPU VRAM.

```python
import rapids_singlecell as rsc

# Pass explicit GPU indices, or omit `gpus` to use all visible GPUs
client = rsc.dask.start_cluster(
    gpus=[0, 1],
    threads_per_worker=4,
    max_pool_size=0.75,
)
```

Uses RMM's asynchronous allocator capped at 75% VRAM per GPU (leaving headroom for client-side steps and GPU decompression) with `protocol="tcp"`. For communication-heavy workloads (such as NVLink peer-to-peer transfers or distributed graph clustering), pass a nonzero `pool_size` (e.g., `pool_size=0.2`) or `rmm_async=False` to use RMM's pool allocator and enable UCX automatically when available.
````
````{tab-item} Capacity (managed memory)
Best when datasets exceed GPU VRAM and need to oversubscribe to host RAM.

```python
import rapids_singlecell as rsc

client = rsc.dask.start_cluster(
    gpus=[0, 1],
    threads_per_worker=1,
    rmm_managed_memory=True,
)
```

Enables CUDA managed memory (spilling to host RAM), switches to RMM's pool allocator (`pool_size=0.2` by default) with no upper cap, and selects TCP automatically.
````
`````

- **UCX, managed memory, and `rmm_async`**: UCX (`protocol="ucx"`) enables NVLink peer-to-peer transfers via CUDA IPC for best multi-GPU throughput, but requires RMM's pool allocator (`pool_size > 0` or `rmm_async=False`, with `rmm_managed_memory=False`). Neither CUDA managed memory nor `rmm_async=True` (`cudaMallocAsync` cannot export `cudaIpcGetMemHandle`) supports UCX CUDA IPC — combining `protocol="ucx"` with `rmm_async=True` falls back to slow, fragmented host-staged TCP transfers. Use `protocol="tcp"` (selected automatically by `start_cluster` whenever `rmm_async=True` or `rmm_managed_memory=True`).
- **`threads_per_worker` trade-offs**: Multiple threads per worker (default `4`) overlap chunk reads with computation for higher throughput, but increase peak temporary GPU allocations; lower toward `1` if workers encounter VRAM spikes or OOM errors.
- **Further configuration**: See {doc}`memory_management` for RMM allocator trade-offs and {doc}`gpu_configuration` for GPU selection and `CUDA_VISIBLE_DEVICES` isolation.

## Supported functions

The functions below support Dask-backed `AnnData` objects with GPU array chunks:

### Preprocessing (`pp`)

- {func}`~rapids_singlecell.pp.calculate_qc_metrics`
- {func}`~rapids_singlecell.pp.filter_cells`
- {func}`~rapids_singlecell.pp.filter_genes`
- {func}`~rapids_singlecell.pp.normalize_total` (`exclude_highly_expressed=True` is not supported on Dask inputs)
- {func}`~rapids_singlecell.pp.normalize_shifted_clr`
- {func}`~rapids_singlecell.pp.log1p`
- {func}`~rapids_singlecell.pp.sqrt`
- {func}`~rapids_singlecell.pp.highly_variable_genes` (flavors: `seurat`, `cell_ranger`, `seurat_v3`, `seurat_v3_paper`, `poisson_gene_selection`)
- {func}`~rapids_singlecell.pp.scale`
- {func}`~rapids_singlecell.pp.regress_out`
- {func}`~rapids_singlecell.pp.pca` (uses the `covariance_eigh` solver by default; `chunked=True`, `lanczos`, and `randomized` are not supported)

### Tools (`tl`)

- {func}`~rapids_singlecell.tl.score_genes`
- {func}`~rapids_singlecell.tl.score_genes_cell_cycle`
- {func}`~rapids_singlecell.tl.leiden` (`use_dask=True` is deprecated; graphs larger than one GPU's memory can run in RMM managed memory)
- `tl.louvain` (deprecated; set `use_dask=True` to distribute graph clustering)
- {func}`~rapids_singlecell.tl.rank_genes_groups` (all methods, including exact `wilcoxon`)

### Utilities (`get`)

- {func}`~rapids_singlecell.get.aggregate`

### Decoupler (`dcg`)

- {func}`~rapids_singlecell.dcg.aucell`, {func}`~rapids_singlecell.dcg.gsea`, {func}`~rapids_singlecell.dcg.mlm`, {func}`~rapids_singlecell.dcg.ora`, {func}`~rapids_singlecell.dcg.ulm`, {func}`~rapids_singlecell.dcg.viper`, {func}`~rapids_singlecell.dcg.waggr`, and {func}`~rapids_singlecell.dcg.zscore`

### Chunk layouts and memory requirements

- Most functions above support row-chunked dense or CSR `X` as well as gene-chunked CuPy CSC `X`. {func}`~rapids_singlecell.pp.pca`, `logreg` in {func}`~rapids_singlecell.tl.rank_genes_groups`, and the listed decoupler methods require CSR or dense chunks along cells.
- For row-chunked inputs, cuML logistic regression and dense PCA with `svd_solver="full"` require each worker’s input partitions to fit together in memory. Leiden and Louvain distribute an already constructed graph and require memory for its edge list.

(out-of-core-wilcoxon)=
## Exact Wilcoxon on log-normalized dense, CSR, or CSC data

For raw dense or CSR counts, start with the sharded Zstd store from **Fast GPU I/O** above.
Set `kvikio.fetch` before starting the workers so eligible sparse reads also use KvikIO.
The explicit `target_sum` keeps these row-wise transforms lazy until ranking.

```python
import zarr
import rapids_singlecell as rsc

with zarr.config.set({"kvikio.fetch": "kvikio"}):
    client = rsc.dask.start_cluster(gpu_reads=True, max_pool_size="10 GB")
    try:
        adata = rsc.io.read_lazy("data_gpu.zarr", chunks=20_000)
        rsc.pp.normalize_total(adata, target_sum=10_000)
        rsc.pp.log1p(adata)
        result = rsc.tl.rank_genes_groups(
            adata, "cell_type", method="wilcoxon", use="X", tie_correct=True, pts=True, out=True
        )
    finally:
        client.close()
        client.cluster.close()
```

Replace `"cell_type"` with a categorical observation column. For log-normalized data, skip the two preprocessing calls.
Choose a row count that leaves room for reading, normalization and sorting on one GPU. Some AnnData versions temporarily hold a second copy of a CSR chunk. The KvikIO plugin can use the host for small reads and unsupported layouts.

For CSC stores, open `X` with `anndata.experimental.read_elem_lazy(group["X"], chunks=(-1, 128))` and use {func}`~rapids_singlecell.get.anndata_to_GPU` on the resulting AnnData. CSC normalization first computes row sums across all gene chunks. With AnnData 0.13 GPU reads, avoid a final chunk of just one gene in CSC or one cell in CSR.

When the store is already chunked by gene, ranking reads each full-height gene chunk once. Choose a width that fits on one worker. For a store chunked by cell, keep the original layout. Calling `.rechunk((-1, width))` can make Dask reread every row block for each gene chunk.

Start at least one GPU worker before ranking. On clusters with multiple workers, choose devices when starting the cluster. Each worker uses its current GPU, including when `multi_gpu=True`. Dask can retire idle workers during ranking. A paused worker can finish a running task. If a worker with pending work stays paused for about ten seconds, check worker memory. If a worker leaves with work pinned to it, retry once the cluster is running.

On distributed row-chunked `float32` GPU inputs, Dask `map_blocks` collects values and group labels for a window of genes. Workers check the packed size before copying records to host RAM. If a window exceeds the budget, workers retry fewer genes. Genes with nonfinite values are retried together in batches so they can share reads. Completed windows stay in the result.

The GPU ranks each gene across all cells in its comparison, including implicit sparse zeros, and assigns ties their average rank. P-values use the two-sided normal approximation. Set `return_u_values=True` to get Mann–Whitney U in `scores` and `pts=True` for expression fractions. The cell labels and group-by-gene results must fit on the client. Inputs must have fewer than `2**31` cells. Float64 U can round half-integers at or above `2**52`.

For packed records, Wilcoxon budgets up to 30% of the RMM pool and 25% of device memory for sorting. It can use up to a quarter of each worker’s host memory allowance for records, subject to available node RAM. CUDA and I/O can allocate outside the pool.

- Set `rapids-singlecell.wilcoxon.batch-size` in Dask to override the GPU sorting budget, capped at the smaller of 25% of device memory and the RMM pool limit.
- Set `rapids-singlecell.wilcoxon.host-batch-size` for host records (`0` keeps records on the GPU). To avoid an extra read of a sparse store, automatic staging uses the dense size of the input as an estimate. Workers check the actual packed size before transferring records to host memory.
- For host arrays, other dtypes or two-dimensional chunking, each distributed worker targets up to one eighth of its GPU memory pool for full-height gene batches, capped by the GPU sorting budget. A custom `array.chunk-size` overrides that target up to the sorting budget. Local schedulers always use `array.chunk-size`. If the estimate reaches 100 passes, Wilcoxon warns you. To reduce rereads, use a distributed GPU worker or increase `array.chunk-size` if memory allows.
- When sparse input would require many passes, Wilcoxon samples up to three blocks to estimate the space for stored values, indices and pointers. Uneven sparsity can make individual batches larger than the target. On a memory error, Wilcoxon retries with fewer genes and gradually increases the batch size after successful passes. For inputs already split only along genes, each worker ranks one chunk at a time and splits it in memory if ranking runs out of space.

## Troubleshooting

- **CUDA OOM**: Reduce chunk size (`read_lazy(..., chunks=...)`), filter cells or genes earlier, avoid `.persist()` on matrices larger than cluster VRAM, or enable managed memory (`rmm_managed_memory=True`).
- **VRAM spikes, leaks, or slow inter-worker transfers**: Lower `threads_per_worker` (down to `1`), use `protocol="tcp"` with `rmm_async=True` or if UCX memory overhead is too high (do not combine `protocol="ucx"` with `rmm_async=True` or `rmm_managed_memory=True`), and call `client.restart()` to clear worker allocator state between stages.
- **Worker startup timeout in scripts**: Start the cluster inside `if __name__ == "__main__":` so spawned worker processes do not recursively launch clusters.
- **Unexpected CPU decompression**: Run `rsc.io.check("data.zarr")` to inspect chunk layout and codecs, convert incompatible stores with `rsc.io.convert_zarr(...)`, and verify GPU I/O dependencies with `zarr_kvikio.check()`.

## Manual setup (without helpers)

````{dropdown} Manual LocalCUDACluster setup
**Speed preset** (matches `start_cluster` defaults: RMM async allocator, TCP):

```python
from dask.distributed import Client
from dask_cuda import LocalCUDACluster

cluster = LocalCUDACluster(
    CUDA_VISIBLE_DEVICES="0,1",
    protocol="tcp",  # use rmm_async=False + rmm_pool_size=0.2 with protocol="ucx" for NVLink P2P
    threads_per_worker=4,
    rmm_async=True,
    rmm_maximum_pool_size=0.75,
    rmm_allocator_external_lib_list=["cupy"],
)
client = Client(cluster)
```

**Capacity preset** (matches `start_cluster(rmm_managed_memory=True)`: managed memory, TCP):

```python
from dask.distributed import Client
from dask_cuda import LocalCUDACluster

cluster = LocalCUDACluster(
    CUDA_VISIBLE_DEVICES="0,1",
    protocol="tcp",
    threads_per_worker=1,
    rmm_managed_memory=True,
    rmm_pool_size=0.2,
    rmm_allocator_external_lib_list=["cupy"],
)
client = Client(cluster)
```
````

````{dropdown} Manual lazy Zarr loading (X, obs, var only)
For workflows that only need `X`, `obs`, and `var` without the rest of the AnnData store, read `X` as a Dask array and load `obs` and `var` eagerly. For dense or CSR-encoded `X`, chunk by cells and keep all genes in each chunk:

```python
import anndata as ad
import rapids_singlecell as rsc
import zarr
from anndata.experimental import read_elem_lazy

SPARSE_CHUNK_SIZE = 20_000
data_path = "data.zarr"

f = zarr.open_group(data_path, mode="r")
adata = ad.AnnData(
    X=rsc.get.X_to_GPU(read_elem_lazy(f["X"], chunks=(SPARSE_CHUNK_SIZE, -1))),
    obs=ad.io.read_elem(f["obs"]),
    var=ad.io.read_elem(f["var"]),
)
```

For CSC-encoded `X`, set the chunk size along genes, e.g. `chunks=(-1, 128)`.
{func}`~rapids_singlecell.get.anndata_to_GPU` preserves the CSC format and chunk layout. Most preprocessing and differential-expression functions support these gene chunks up to PCA, which requires chunks along cells (see [Supported functions](#supported-functions)).
For integer sparse counts, cast lazily before GPU transfer with `adata.X = adata.X.astype("float32")`. Use `float64` when the counts require more precision.
````

## References

- [Dask-CUDA](https://docs.rapids.ai/api/dask-cuda/stable/)
- [Dask Array](https://docs.dask.org/en/stable/array.html)
- [CuPy Sparse](https://docs.cupy.dev/en/stable/reference/sparse.html)
- [zarr-kvikio](https://github.com/scverse/zarr-kvikio)

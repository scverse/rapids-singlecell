# Out-of-core with Dask (GPU)

Process datasets larger than GPU memory by chunking work with Dask while keeping arrays on the GPU via CuPy. Chunking also mitigates the CuPy sparse limit of `.nnz ≤ 2**31-1` by operating on smaller blocks.

## Quick start

The {mod}`rapids_singlecell.io` functions used in this guide are experimental. Their parameters and defaults may change.

{func}`rapids_singlecell.dask.start_cluster` starts a local Dask cluster with one worker per GPU and settings that work out of the box,
and returns a regular Dask {class}`~distributed.Client` for it;
and {func}`rapids_singlecell.io.read_lazy` loads an AnnData zarr store with `X` as a Dask array of GPU chunks:

```python
import rapids_singlecell as rsc

client = rsc.dask.start_cluster()  # all visible GPUs
adata = rsc.io.read_lazy("data.zarr")  # uses the cluster

rsc.pp.calculate_qc_metrics(adata, out=False)
rsc.pp.normalize_total(adata, target_sum=1e4)
rsc.pp.log1p(adata)
rsc.pp.highly_variable_genes(adata, flavor="cell_ranger", n_top_genes=2000)
adata = adata[:, adata.var["highly_variable"]].copy()
adata.X = adata.X.persist()  # keep the (much smaller) HVG matrix in GPU memory

rsc.pp.scale(adata, zero_center=False, max_value=10)
adata.X = adata.X.persist()
rsc.pp.pca(adata, n_comps=100)
adata.obsm["X_pca"] = rsc.get.X_to_CPU(adata.obsm["X_pca"]).compute()
# Save the scaled X first if you need it later. The graph and UMAP below use the PCA scores.
adata.X = None
client.restart()  # release the workers' GPU memory

rsc.pp.neighbors(adata)
rsc.tl.umap(adata)
...
client.close()  # once you no longer need the cluster
client.cluster.close()
```

- {func}`~rapids_singlecell.dask.start_cluster` uses 4 threads per worker, UCX if available (else TCP), and RMM's asynchronous allocator
  (which does not fragment with large chunks), limited to 75% of each GPU, which leaves room for this process (e.g. the PCA) on the same GPU.
  It warns if a GPU is already busy (e.g. with another cluster). Every setting can be overridden,
  and the cluster stays usable for anything else you do with Dask.
  For capacity over speed, pass `rmm_managed_memory=True`; it then uses TCP, as UCX does not support managed memory.
- {func}`~rapids_singlecell.io.read_lazy` preserves the AnnData object, including layers, embeddings, graphs and `raw`.
  It loads `obs` and `var` as pandas data frames and reads dense or CSR `X` as row-chunked CuPy arrays through Dask.
  Pass an observation count as `chunks` to set the block size yourself.
- Persist after steps that shrink the data: without it, every later step recomputes its input from disk
  (e.g. {func}`~rapids_singlecell.pp.pca` reads it twice). After filtering cells, also call
  `adata.X.compute_chunk_sizes()` if the chunk sizes became unknown (see "Persist and chunk sizes" below).

In a script (rather than a notebook), start the cluster under `if __name__ == "__main__":`.
Dask starts its workers by running the script again; without the guard, the workers fail to start
and {func}`~rapids_singlecell.dask.start_cluster` raises an error after about a minute.

The rest of this page shows how to set up the same things yourself.

## Reading data straight into GPU memory

By default, the compressed chunks of `X` are decompressed on the CPU and then copied to the GPU.
With [zarr-kvikio](https://github.com/scverse/zarr-kvikio), [KvikIO](https://docs.rapids.ai/api/kvikio/stable/) and
[nvCOMP](https://developer.nvidia.com/nvcomp) installed, they are read straight into GPU memory and decompressed there.
See the {ref}`GPU I/O installation instructions <gpu-io-install>`.

The zarr-kvikio codec pipeline lets the GPU decode chunks read from
local files (zarr’s `LocalStore`) that are zstd-compressed (or uncompressed), ideally small (nvCOMP decodes every chunk
with one thread block) and in shards (few files per read). Other local chunks, e.g. blosc-compressed ones like in most
existing stores, are decompressed on the CPU
and copied to the GPU, with the codec pipeline zarr was configured with before (e.g. [zarrs](https://zarrs-python.readthedocs.io)),
or else zarr’s fast fused pipeline. Other stores, including S3 and in-memory stores, use zarr’s standard GPU-buffer pipeline.
{func}`~rapids_singlecell.io.check` reports whether the reader supports the encoding and dtype of `X`, and whether its chunks support local GPU decoding.
For example, KvikIO can decode integer CSR counts, but CuPy sparse matrices require boolean, float32/64 or complex64/128 values.
CSC matrices retain their column orientation after conversion, so row-wise reading requires a CSR copy.

```python
rsc.io.check("data.zarr")
# Write a separate Zstd-compressed store with 256 KiB chunks in shards.
rsc.io.convert_zarr("data.zarr", "data_gpu.zarr")
```

Conversion preserves the value dtype and CSR or CSC orientation. `chunk_bytes` and
`chunks_per_shard` control the layout on disk. Set `read_lazy(..., chunks=...)` to change
how many observations Dask computes at once when reading that store.

Automatic chunking avoids a one-row tail for CSR matrices with at least two rows and limits the size of dense blocks.
For a single observation or an explicit chunk size, AnnData 0.13.4 can raise a `TypeError` when computing a one-row CSR chunk on the GPU.
For example, choose `chunks=2` for four rows, or use `gpu_reads=False` to decode on the CPU. See [anndata#2676](https://github.com/scverse/anndata/pull/2676).

{func}`~rapids_singlecell.dask.start_cluster` enables the codec on its workers when available.
Pass `gpu_reads=True` to require it or `False` to skip activation. With your own cluster, use zarr-kvikio directly:

```python
import zarr_kvikio.dask
import rapids_singlecell as rsc

with zarr_kvikio.dask.enable(client):
    adata = rsc.io.read_lazy("data_gpu.zarr", chunks=100_000)
    first_block = adata.X.blocks[0, 0].compute()
```

For a single process, use `with zarr_kvikio.enable():` around opening and computing the array.
`zarr_kvikio.check()` reports installed library versions and GPUDirect Storage status.
See [zarr-kvikio](https://github.com/scverse/zarr-kvikio) for codec settings and `zarr_kvikio.release_memory()`.

GPU reads work with or without [GPUDirect Storage](https://docs.nvidia.com/gpudirect-storage/) (GDS):
without it, KvikIO reads through the page cache and a bounce buffer, which is still fast for cached data.
A sparse `X` (sharded zstd 1-D arrays) is read into pinned host memory and copied to the GPU by default, which is
fastest from the page cache; `zarr.config.set({"kvikio.fetch": "kvikio"})` reads it with KvikIO, e.g. for GDS.

For example, on an 11.4 million cell atlas (19.5 billion non-zeros) on two GPUs, the steps from
{func}`~rapids_singlecell.pp.calculate_qc_metrics` to {func}`~rapids_singlecell.pp.pca` above took 26 s with GPU reads
(100,000 cells per chunk), and about 95 s decompressing on the CPU (20,000 cells per chunk, the fastest setting there),
using a store with compact `uint16` indices and the subsetting improvements of [anndata#2675](https://github.com/scverse/anndata/pull/2675) and
[anndata#2676](https://github.com/scverse/anndata/pull/2676).

## Start a Dask CUDA cluster yourself

Choose one of these presets:

--------------------------------------------------------------------------------

### A) NVLink / Performance preset (UCX + RMM pool, no managed memory)

Best when the data fits across GPUs and you want fast P2P.

```python
from dask.distributed import Client
from dask_cuda import LocalCUDACluster

# Example: use 8 local GPUs
cluster = LocalCUDACluster(
    CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
    protocol="ucx",
    threads_per_worker=1,  # GPU-safe default
    rmm_pool_size=0.8,  # 80% of each GPU's total memory
    rmm_managed_memory=False,  # avoid UM to maximize P2P
    rmm_allocator_external_lib_list=["cupy"],  # auto-patch CuPy to use RMM
)
client = Client(cluster)
```

### B) Capacity / Robustness preset (TCP + Managed memory)

Best when you need to stretch VRAM (slower P2P, but fewer OOMs).

```python
from dask.distributed import Client
from dask_cuda import LocalCUDACluster

cluster = LocalCUDACluster(
    CUDA_VISIBLE_DEVICES="0,1",  # scale as needed
    protocol="tcp",  # TCP is often more predictable with UVM
    threads_per_worker=1,
    rmm_managed_memory=True,  # allow oversubscription (paging)
    rmm_allocator_external_lib_list=["cupy"],
)
client = Client(cluster)
```

### Notes

- `threads_per_worker=1` uses the least GPU memory. More threads overlap reading chunks with computing on them, which is faster,
  but increase temporary allocations, which can cause VRAM spikes/overflows; some dask-cuda releases also showed leaks with multi-threaded workers.
  {func}`~rapids_singlecell.dask.start_cluster` uses 4, which worked well in benchmarks; lower it if workers run out of memory.
- For capacity over speed, enable RMM managed memory (see {doc}`memory_management`). For highest peer-to-peer (NVLink) performance, prefer the RMM pool allocator and avoid managed memory.
- Multi-GPU transport: use UCX (`protocol="ucx"`) to enable NVLink. UCX typically uses more memory; TCP is more stable but slower.
- UCX is not compatible with CUDA managed memory. For UCX/NVLink, disable managed memory. TCP can be used with managed memory.

## Loading AnnData lazily from Zarr (from the multi-GPU notebook)

Use {func}`rapids_singlecell.io.read_lazy` to keep the full AnnData object. For workflows that only need
`X`, `obs`, and `var`, the equivalent manual row-chunked read of those three elements is:

```python
import anndata as ad
import zarr
from anndata.experimental import read_elem_lazy

SPARSE_CHUNK_SIZE = 20_000
data_pth = "zarr/cell_atlas.zarr"  # example zarr path

f = zarr.open(data_pth, mode="r")
X = f["X"]

adata = ad.AnnData(
    X=read_elem_lazy(X, chunks=(SPARSE_CHUNK_SIZE, -1)),
    obs=ad.io.read_elem(f["obs"]),
    var=ad.io.read_elem(f["var"]),
)
```

## Example: out-of-core preprocessing pipeline

```python
import rapids_singlecell as rsc

rsc.get.anndata_to_GPU(adata)
# Normalize and transform
rsc.pp.normalize_total(adata)
rsc.pp.log1p(adata)

# HVG selection
rsc.pp.highly_variable_genes(adata)
adata = adata[:, adata.var["highly_variable"]].copy()

# Scale and PCA
rsc.pp.scale(adata, zero_center=True, max_value=10)
rsc.pp.pca(adata, n_comps=50)
```

Most functions operate lazily; use `.compute()` only when you need concrete values on the client. Operations with reductions (e.g., scaling, HVG selection, PCA) synchronize and may call `compute()` internally.

## Computing results explicitly

Calling `.compute()` gathers the entire result onto the client, where it must fit in GPU memory.

```python
# Dense dask+cupy matrix → cupy
X_gpu = adata.X.compute()
```

## Persist and chunk sizes

- Persist after major transformations or filtering to materialize results in worker memory and shorten later graphs.
- Recompute chunk sizes after filtering cells (when they become unknown, `nan`) to help Dask plan evenly across workers.

```python
# After filtering or transformations
adata.X = adata.X.persist()
adata.X.compute_chunk_sizes()
```

Persisting loads data into GPU memory across workers. This can quickly cause OOM if the dataset does not fit. On sufficiently large clusters, persisting can be extremely fast and effective.

## Multi-GPU notes

- Use `LocalCUDACluster(CUDA_VISIBLE_DEVICES="0,1,2,3")` to scale across GPUs.
- Ensure chunks are large enough to amortize scheduling but small enough to fit per-worker VRAM.
- Combine with RMM pool allocator for speed, or managed memory for capacity (see {doc}`memory_management`).
- NVLink: peer-to-peer performance is best with the RMM pool allocator. Managed memory can reduce or prevent effective NVLink use.

## Functions that support Dask

The functions below are implemented to run on Dask‑backed `AnnData` with GPU arrays. Most steps are lazy; reduction steps may synchronize internally. This covers the most common out‑of‑core workflows and will expand over time.

- {func}`~.pp.calculate_qc_metrics`
- {func}`~.pp.filter_cells`
- {func}`~.pp.filter_genes`
- {func}`~.pp.normalize_total`
- {func}`~.pp.log1p`
- {func}`~.pp.sqrt`
- {func}`~.pp.highly_variable_genes` (flavors: `seurat`, `cell_ranger`, `seurat_v3`, `seurat_v3_paper`, `poisson_gene_selection`)
- {func}`~.pp.scale`
- {func}`~.pp.regress_out`
- {func}`~.pp.pca`
- {func}`~.pp.scrublet` with a capture annotation such as `batch="obs.library"`. Dask collects and scores one capture at a time per GPU worker. Without a distributed client, it reads one chunk at a time on the caller's GPU. Each capture, its simulated doublets, and its scoring intermediates must fit on that GPU. Interleaved captures select their rows during chunk reads and may reread the same storage chunks. Storing rows by capture minimizes these reads. Legacy random states that advance across captures require sequential scoring to reproduce eager results.
- {func}`~.tl.score_genes`
- {func}`~.tl.score_genes_cell_cycle`
- `tl.louvain` (deprecated; set `use_dask=True` to distribute graph clustering)
- {func}`~.tl.leiden` (set `use_dask=True` to distribute graph clustering)
- {func}`~.tl.rank_genes_groups` (methods: `logreg`, `t-test`, `t-test_overestim_var`, `wilcoxon_binned`; not exact `wilcoxon`)
- {func}`~rapids_singlecell.get.aggregate`
- {func}`~rapids_singlecell.dcg.aucell`, {func}`~rapids_singlecell.dcg.gsea`, {func}`~rapids_singlecell.dcg.mlm`, {func}`~rapids_singlecell.dcg.ora`, {func}`~rapids_singlecell.dcg.ulm`, {func}`~rapids_singlecell.dcg.waggr` and {func}`~rapids_singlecell.dcg.zscore`
- {func}`~rapids_singlecell.dcg.gsva` (computes Dask input into memory first)

For Dask inputs, {func}`~.pp.normalize_total` does not support
`exclude_highly_expressed=True`. {func}`~.pp.pca` uses the
`covariance_eigh` solver by default; `chunked=True`, `lanczos`, and `randomized` are not
supported.

### Splitting a large Scrublet capture

If a capture exceeds one GPU’s memory, {func}`~.pp.scrublet_split_batches` can randomly partition its cells into smaller scoring groups.
Each group selects its own variable genes, simulates doublets, fits PCA, and estimates a threshold. Doublet calls can therefore differ from whole-capture scoring.
Store the group labels alongside the original capture annotation to inspect the per-group results.

```python
adata.obs["scrublet_batch"] = rsc.pp.scrublet_split_batches(adata.obs["library"], max_size=100_000, rng=42)
rsc.pp.scrublet(adata, batch="obs.scrublet_batch", rng=20261128)
```

## Troubleshooting

- CUDA OOM while running: reduce chunk size, enable RMM managed memory, or filter earlier.
- VRAM spikes or leaks: lower `threads_per_worker` (down to 1); limit task concurrency; consider TCP instead of UCX; restart workers to clear allocator state if needed.

## References

- [Dask-CUDA](https://docs.rapids.ai/api/dask-cuda/stable/)
- [Dask Array](https://docs.dask.org/en/stable/array.html)
- [CuPy Sparse](https://docs.cupy.dev/en/stable/reference/sparse.html)

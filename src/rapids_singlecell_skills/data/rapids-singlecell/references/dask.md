# Dask and multi-GPU

In-memory single-GPU runs are fastest.
Use managed memory for moderate overflow, and Dask when data exceed host-backed managed memory or when several GPUs should share preprocessing.

## Cluster

Prefer `client = rsc.dask.start_cluster()` for a local multi-GPU cluster, or configure `LocalCUDACluster` manually:

```python
from dask.distributed import Client
from dask_cuda import LocalCUDACluster

cluster = LocalCUDACluster(
    CUDA_VISIBLE_DEVICES="0,1",
    threads_per_worker=1,
    rmm_pool_size=0.8,  # or rmm_managed_memory=True for capacity
    rmm_allocator_external_lib_list=["cupy"],
)
client = Client(cluster)
```

- Workers get RMM from the cluster arguments.
  `rmm.reinitialize` in the notebook process does not reach them.
- `protocol="ucx"` enables NVLink peer-to-peer transfers, but requires RMM's pool allocator (`rmm_async=False`, or a nonzero `pool_size` in `start_cluster` / `rmm_pool_size` in `LocalCUDACluster`) and must not be combined with `rmm_async=True` or `rmm_managed_memory=True`.
  TCP is the robust default.

## Load lazily

```python
import anndata as ad
import zarr
from anndata.experimental import read_elem_lazy

f = zarr.open(path, mode="r")
adata = ad.AnnData(
    X=read_elem_lazy(f["X"], chunks=(20_000, -1)),  # rows chunked, all genes per chunk
    obs=ad.io.read_elem(f["obs"]),
    var=ad.io.read_elem(f["var"]),
)
rsc.get.anndata_to_GPU(adata)
```

For CSC-encoded `X`, use gene chunks such as `chunks=(-1, 128)`. Dask preprocessing, gene and cell-cycle scoring, grouped aggregation, t-tests, exact Wilcoxon and binned Wilcoxon accept this layout. Binned Wilcoxon requires nonnegative sparse data. PCA, logistic regression and Dask-enabled decoupler methods accept CSR or dense chunks along cells.

## Supported steps

- Preprocess with `calculate_qc_metrics`, `filter_cells`, `filter_genes`, `normalize_total` (`exclude_highly_expressed=False`), `normalize_shifted_clr`, `log1p`, `sqrt`, `scale`, `regress_out` and `pca` (default solver `covariance_eigh`). Supported HVG flavors are `seurat`, `cell_ranger`, `seurat_v3`, `seurat_v3_paper` and `poisson_gene_selection`.
- Use `score_genes`, `score_genes_cell_cycle` and `rsc.get.aggregate` on Dask input. For `rank_genes_groups`, choose `wilcoxon` (exact), `t-test`, `t-test_overestim_var` or `wilcoxon_binned` for out-of-core ranking. Distributed `logreg` requires each worker's input partitions to fit together in memory. GSVA rejects Dask arrays. Use in-memory input or backed AnnData for GSVA.
- `rsc.tl.leiden(..., use_dask=True)` selects the deprecated cuGraph backend. Native Leiden runs on one GPU and supports RMM managed memory for larger graphs.
- Keep a large PCA embedding chunked. Call `.compute()` on `obsm["X_pca"]` only when the full cell-by-component result fits on the client GPU.
- Stop and reduce the data for steps without Dask support.
  Never materialize the full matrix or fall back to CPU silently.

## Execute

- For exact ranks on dense, CSR, or CSC Zarr, call `rsc.pp.normalize_total(adata, target_sum=10_000)` (an explicit `target_sum` keeps normalization lazy on Dask), `rsc.pp.log1p(adata)`, then `rsc.tl.rank_genes_groups(adata, groupby, method="wilcoxon", use="X")` on the lazy GPU array above. The ranking call evaluates the chunks and sizes its gene windows automatically. See the [out-of-core Wilcoxon guide](https://rapids-singlecell.readthedocs.io/en/latest/out_of_core.html#out-of-core-wilcoxon).
- `persist()` after filtering only if the result fits across workers, and call `adata.X.compute_chunk_sizes()` after row filtering.
- `compute()` only reduced results, because it gathers everything onto the client GPU.
- On OOM, shrink chunks and task concurrency before adding workers.

## Multi-GPU without Dask

- `rsc.pp.harmony_integrate`, `rank_genes_groups`, `rsc.gr.co_occurrence`, `rsc.gr.spatial_autocorr` and the `Distance` methods take `multi_gpu` (Harmony: `False`/`None` mean the current GPU).
- Configure all devices with `rmm.reinitialize(pool_allocator=True, devices=[0, 1])`, and restrict visible GPUs with `CUDA_VISIBLE_DEVICES` before the process starts.

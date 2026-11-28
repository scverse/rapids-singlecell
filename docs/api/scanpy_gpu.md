# scanpy-GPU

These functions offer accelerated near drop-in replacements for common tools provided by {doc}`scanpy <scanpy:api/index>` {cite}`Wolf2018`.

## Preprocessing `pp`

Filtering of highly-variable genes, batch-effect correction, per-cell normalization.

Any transformation of the data matrix that is not a tool.
Other than `tools`, preprocessing steps usually don’t return an easily interpretable annotation, but perform a basic transformation on the data matrix.

### Basic Preprocessing

```{eval-rst}
.. module:: rapids_singlecell.pp
.. currentmodule:: rapids_singlecell
.. autosummary::
   :toctree: generated/

   pp.calculate_qc_metrics
   pp.filter_cells
   pp.filter_genes
   pp.normalize_total
   pp.normalize_shifted_clr
   pp.log1p
   pp.sqrt
   pp.highly_variable_genes
   pp.regress_out
   pp.scale
   pp.pca
   pp.normalize_pearson_residuals
```

### Batch effect correction

```{eval-rst}
.. autosummary::
   :toctree: generated/

   pp.harmony_integrate
```

### Protein (ADT) normalization

```{eval-rst}
.. autosummary::
   :toctree: generated/

   pp.dsb
```

### Doublet detection

```{eval-rst}
.. autosummary::
   :toctree: generated/

   pp.scrublet
   pp.scrublet_simulate_doublets
   pp.scrublet_split_batches
```

### Neighbors

```{eval-rst}
.. autosummary::
   :toctree: generated/

   pp.neighbors
   pp.bbknn
   pp.wnn
```

### Output types

Functions with several outputs return a `…Result` if passed `out=True`,
and take a `…Out` mapping as `out` to write each output to a place of choice.

```{eval-rst}
.. autosummary::
   :nosignatures:
   :toctree: generated/

   pp.NeighborsResult
   pp.NeighborsOut
   pp.NormalizeTotalResult
   pp.NormalizeTotalOut
   pp.PcaResult
   pp.PcaOut
   pp.QcMetricsResult
   pp.QcMetricsOut
   pp.ScaleResult
   pp.ScaleOut
   pp.ScrubletResult
   pp.ScrubletOut
   pp.WnnResult
```

## Tools: `tl`

`tools` offers tools for the accelerated processing of {class}`~anndata.AnnData`. For visualization use {mod}`scanpy.pl`.

```{eval-rst}
.. module:: rapids_singlecell.tl
```

```{eval-rst}
.. currentmodule:: rapids_singlecell
```

### Embedding

```{eval-rst}
.. autosummary::
   :toctree: generated/

   tl.umap
   tl.tsne
   tl.diffmap
   tl.draw_graph
   tl.embedding_density
```

### Data integration

```{eval-rst}
.. autosummary::
   :toctree: generated/

   tl.ingest
```

### Clustering

```{eval-rst}
.. autosummary::
   :toctree: generated/

   tl.leiden
```

### Gene scores, Cell cycle

```{eval-rst}
.. autosummary::
   :toctree: generated/

   tl.score_genes
   tl.score_genes_cell_cycle
```

### Marker genes

```{eval-rst}
.. autosummary::
   :toctree: generated/

   tl.rank_genes_groups
```

### Output types

```{eval-rst}
.. autosummary::
   :nosignatures:
   :toctree: generated/

   tl.CellCycleResult
   tl.CellCycleOut
```

## Plotting

For plotting please use scanpy’s plotting API {mod}`scanpy.pl`.

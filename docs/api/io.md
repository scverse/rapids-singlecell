# Reading data: `io`

```{note}
The `rapids_singlecell.io` API is experimental. Function parameters and defaults for chunking and GPU reads may change in future releases.
```

Read AnnData zarr stores lazily for out-of-core analysis. With [zarr-kvikio](https://github.com/scverse/zarr-kvikio),
KvikIO and nvCOMP installed, eligible local chunks can be read and decompressed in GPU memory
(see {doc}`/out_of_core`).
Use `zarr_kvikio.enable()` for manual activation and `zarr_kvikio.check()` for system diagnostics.

```{eval-rst}
.. module:: rapids_singlecell.io
.. currentmodule:: rapids_singlecell

.. autosummary::
   :toctree: generated

   io.read_lazy
   io.convert_zarr
   io.check
```

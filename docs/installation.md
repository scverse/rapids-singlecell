# Installation

*rapids-singlecell* requires Python 3.13 or newer and an NVIDIA GPU.

(conda-installation)=
## Conda

The easiest way to install *rapids-singlecell* is to use one of the *yaml* files provided in the [conda](https://github.com/scverse/rapids-singlecell/tree/main/conda) folder.
These *yaml* files install the full RAPIDS stack, including cuGraph, to run the example notebooks.
Download the matching file or run the commands below from a repository checkout.

`````{tab-set}
````{tab-item} CUDA 13
```bash
conda env create -f conda/rsc_rapids_26.12_cuda13.yml
# or
mamba env create -f conda/rsc_rapids_26.12_cuda13.yml
```
*Python 3.14, CUDA 13.3*
````
````{tab-item} CUDA 12
```bash
conda env create -f conda/rsc_rapids_26.12_cuda12.yml
# or
mamba env create -f conda/rsc_rapids_26.12_cuda12.yml
```
*Python 3.14, CUDA 12.9*
````
`````

Activate the environment before running Python or Jupyter:

```bash
conda activate rapids_singlecell
```

```{note}
NVIDIA CUDA-X Data Science (formerly RAPIDS) supports both `channel_priority: strict` and `channel_priority: flexible`.
See the [NVIDIA installation guide](https://docs.nvidia.com/datascience/install/#conda).
```

## PyPI

Starting with version 0.15.0, *rapids-singlecell* ships precompiled CUDA kernels via nanobind.
Prebuilt wheels are available for **x86_64** and **aarch64** Linux for both CUDA 12 and CUDA 13.

### CUDA version compatibility

The prebuilt wheels support the following CUDA runtime versions:

  | Wheel                    | Compiled with       | Runtime support    | GPU architectures                                       |
  | ------------------------ | ------------------- | ------------------ | ------------------------------------------------------- |
  | `rapids-singlecell`      | Source distribution | Any supported CUDA | Compiles for your local GPU architecture                |
  | `rapids-singlecell-cu12` | CUDA 12.2           | CUDA 12.2–12.9+    | Turing through Hopper (native), Blackwell (via PTX JIT) |
  | `rapids-singlecell-cu13` | CUDA 13.0           | CUDA 13.0+         | Turing through Blackwell (precompiled cubins)           |

The CUDA 12 wheels are compiled with CUDA 12.2.
Check the [CUDA-X Data Science support matrix](https://docs.nvidia.com/datascience/platform-support/) for the CUDA runtime and driver requirements of your dependency versions.
Blackwell GPUs (CC 100, 103, and 120) are supported via PTX just-in-time compilation from the `sm_90` PTX included in the wheel.
The CUDA 13 wheels include compatible Blackwell cubins, so no PTX JIT is needed.

### Prebuilt wheels (recommended)

Install the wheel matching your CUDA version:

`````{tab-set}
````{tab-item} CUDA 13
```bash
[uv] pip install rapids-singlecell-cu13
```
````
````{tab-item} CUDA 12
```bash
[uv] pip install rapids-singlecell-cu12
```
````
`````

This installs the precompiled CUDA kernels but **not** the CUDA-X Data Science stack (cupy, cuml, cudf, etc.).
This is the recommended approach for **conda/mamba users** who already have CUDA-X Data Science installed in their environment.

```{note}
The CUDA-X Data Science stack is **required**, not optional: `rapids_singlecell` imports
`cuml`/`cupy` at the top of its package `__init__`. These are
provided by an existing CUDA-X Data Science conda/mamba environment or by the
`[rapids]`/`[rapids-cuXX]` extra below. Installing the bare
`rapids-singlecell-cuXX` wheel into an environment without CUDA-X Data Science raises an
`ImportError` on `import rapids_singlecell` itself — not merely when a kernel is
first used.
```

(prebuilt-wheels-with-rapids-dependencies)=
### Prebuilt wheels with CUDA-X Data Science dependencies

To also install the CUDA-X Data Science stack via pip, use the `rapids` extra.
The RAPIDS 26.12 wheels for CUDA 12 and 13 are available directly from PyPI.

`````{tab-set}
````{tab-item} CUDA 13
```bash
[uv] pip install 'rapids-singlecell-cu13[rapids]'
```
````
````{tab-item} CUDA 12
```bash
[uv] pip install 'rapids-singlecell-cu12[rapids]'
```
````
`````

cuGraph is optional. To use ForceAtlas2 ({func}`~rapids_singlecell.tl.draw_graph`),
`tl.louvain`, or `tl.leiden(flavor="cugraph")`, add the `cugraph` extra:

```bash
[uv] pip install 'rapids-singlecell-cu13[rapids,cugraph]'
```

For CUDA 12, use `rapids-singlecell-cu12[rapids,cugraph]`.

#### Installing older cuGraph wheels

If you pin a RAPIDS release, use the table below to check whether PyPI has all the cuGraph wheels for your Linux system.
Without the `cugraph` extra, PyPI alone is sufficient for these releases.

  | RAPIDS release  | CUDA 12                             | CUDA 13              |
  | --------------- | ----------------------------------- | -------------------- |
  | 26.12 and 26.10 | PyPI only                           | PyPI only            |
  | 26.08           | Add the NVIDIA index on x86-64 only | PyPI only            |
  | 26.06           | Add the NVIDIA index                | Add the NVIDIA index |

For example, on Linux x86-64 with CUDA 12, use the NVIDIA index to get the missing `libcugraph-cu12` wheel for RAPIDS 26.08.

```bash
pip install --extra-index-url=https://pypi.nvidia.com \
  'rapids-singlecell-cu12[rapids]' 'cugraph-cu12==26.8.*'
```

### Source distribution (self-compile)

The `rapids-singlecell` package on PyPI contains the source distribution.
Building from source requires a CUDA toolkit and a C++ compiler:

```bash
[uv] pip install rapids-singlecell
```

The CUDA kernels will be compiled during installation for your local GPU architecture.
You can select CUDA-X Data Science dependencies with the `rapids-cu12` or `rapids-cu13` extras:

```bash
[uv] pip install 'rapids-singlecell[rapids-cu12]'
```

For cuGraph, select both matching extras, for example `rapids-singlecell[rapids-cu12,cugraph-cu12]`.

```{note}
Building from source requires the CUDA toolkit (nvcc) and CMake >= 3.24 to be available in your environment.
The nvcc/CUDAToolkit found during the build should match the CUDA major runtime version used by CUDA-X Data Science and CuPy in or linked to the environment.

No CUDA-X Data Science C++ package is needed at build time, so the default isolated build works
on both CUDA 12 and CUDA 13 without `--no-build-isolation`.
```

(gpu-io-install)=
### Reading data straight into GPU memory (optional)

For out-of-core analysis, {mod}`rapids_singlecell.io` can read zarr data straight into GPU memory and decompress it there,
with [zarr-kvikio](https://pypi.org/project/zarr-kvikio/), KvikIO and nvCOMP (see {doc}`out_of_core`).
Installing with the `rapids` extra (`rapids-singlecell-cu13[rapids]` / `rapids-singlecell-cu12[rapids]`,
or `rapids-singlecell[rapids-cu13]` / `rapids-singlecell[rapids-cu12]` for source installs)
already includes GPU I/O (`zarr-kvikio`, KvikIO, nvCOMP, and AnnData ≥ 0.13 for GPU-backed sparse reads):

```bash
pip install 'rapids-singlecell-cu13[rapids]'
```

If you install without the `rapids` extra (e.g., into an existing environment), standalone `io` extras are available
(`rapids-singlecell-cu13[io]` / `rapids-singlecell-cu12[io]`, or `rapids-singlecell[io-cu13]` / `rapids-singlecell[io-cu12]`
for source installs).
With pip-installed CUDA-X Data Science, GPU I/O needs version 26.06 or newer (for nvCOMP ≥ 5.2).

To add GPU I/O to an existing pip environment, keep the native nvCOMP version required by libcudf.
For CUDA 13 in Bash, run

```bash
pip install -c <(pip freeze | grep '^nvidia-libnvcomp-') 'rapids-singlecell-cu13[io]'
```

Use `'rapids-singlecell-cu12[io]'` for CUDA 12.

### Install from GitHub

To install the latest development version directly from GitHub:

```bash
[uv] pip install "rapids-singlecell @ git+https://github.com/scverse/rapids-singlecell.git"
```

Or from a specific branch or tag:

```bash
[uv] pip install "rapids-singlecell @ git+https://github.com/scverse/rapids-singlecell.git@main"
```

This compiles the CUDA kernels during installation. By default, kernels are compiled for your local GPU architecture only (`native`).
To compile for different or multiple architectures, pass the CUDA architectures through `CMAKE_ARGS`:

```bash
# Compile for a specific architecture (e.g., Ampere)
CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=80-real" [uv] pip install "rapids-singlecell @ git+https://github.com/scverse/rapids-singlecell.git"

# Compile for multiple architectures
CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=80-real;86-real;89-real;90-real" [uv] pip install "rapids-singlecell @ git+https://github.com/scverse/rapids-singlecell.git"
```

Common architecture codes:

  | Code  | GPU Generation | Examples          |
  | ----- | -------------- | ----------------- |
  | `75`  | Turing         | T4, RTX 2080      |
  | `80`  | Ampere         | A100, A30         |
  | `86`  | Ampere         | A10, RTX 3090     |
  | `89`  | Ada Lovelace   | L4, L40, RTX 4090 |
  | `90`  | Hopper         | H100, H200        |
  | `100` | Blackwell      | B200, GB200       |
  | `103` | Blackwell      | B300, GB300       |
  | `120` | Blackwell      | RTX PRO 6000      |

```{tip}
Use `native` (the default) for the fastest compilation when you only need to run on your local GPU.
Use multiple architectures when building portable binaries (e.g., for a shared cluster with mixed GPU types).
The `-real` suffix generates device code only (no PTX fallback), which reduces binary size.
```

## Agent skill

```{card} Use rapids-singlecell with coding agents
:link: agent-skill
:link-type: ref

Install the version-matched analysis skill for Claude Code, Codex, and other agents,
and check the GPU environment before starting.
```

See the {ref}`agent skill guide <agent-skill>` for installation, kernel checks, and usage.

(container-deprecation)=
## Docker

NVIDIA publishes [rapids-singlecell Lite on NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara/containers/rapids-singlecell)
with rapids-singlecell, GPU dependencies and JupyterLab.

```{note}
We no longer publish the CUDA 12 and 13 images or their dependency images on GitHub Container Registry (GHCR).
If you use `ghcr.io/scverse/rapids-singlecell-cu12:latest` or `ghcr.io/scverse/rapids-singlecell-cu13:latest`,
switch to the NGC image below.
The `rapids-singlecell-cu12` and `rapids-singlecell-cu13` Python packages remain supported.
```

In the NGC catalog, choose a tag that matches your CPU architecture (`x86_64` or `aarch64`)
and a CUDA version supported by your NVIDIA driver (`cu12` or `cu13`).
Blackwell GPUs require `cu13`.

Replace `<tag>` with the full tag from NGC, then use the same image for Docker or Apptainer.

```bash
image="nvcr.io/nvidia/clara/rapids-singlecell:<tag>"
```

### Run with Docker

Configure Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html).
After setting `image` above, pull the image and start JupyterLab with the current directory mounted at `/workspace`:

```bash
docker pull "$image"
docker run --rm --gpus all -p 127.0.0.1:8888:8888 -v "$PWD:/workspace" "$image"
```

Open the URL printed in the container log. To start an interactive shell instead, run:

```bash
docker run --rm -it --gpus all -v "$PWD:/workspace" "$image" bash
```

### Run with Apptainer on HPC systems

Set `image` above and convert the NGC image to a local SIF file:

```bash
apptainer pull rsc.sif "docker://$image"
```

On a GPU node or in a Slurm GPU job, run a script from the current directory.
The NGC image includes Python in `/opt/venv`, so remove any commands that activate the old Conda environment.

```bash
apptainer exec --nv --bind "$PWD:/workspace" rsc.sif /opt/venv/bin/python /workspace/my_analysis.py
```

# System requirements

Most computations run on the GPU.
See the Memory Management page for hardware guidance and managed memory:

- {doc}`memory_management`

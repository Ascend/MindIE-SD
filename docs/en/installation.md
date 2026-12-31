# Installation Guide

This document describes how to install MindIE SD. It covers two methods: Python package installation (installing dependencies, quick installation, and source installation) and vLLM-Omni image installation, and is intended for users who need to install MindIE SD.

## Python Package Installation

MindIE SD is a Python package built on PyTorch that can be easily integrated into Python applications.

Python package installation suits most use cases but requires installing CANN manually. If you want to skip the manual CANN installation, you can also choose image installation: pull an image from the Ascend community and start a container.

### Dependencies

* OS: Linux
* Python: >=3.10
* Python dependencies: see `requirements.txt` at the repository root
* CANN: 9.3.0, 9.2.0, 9.1.0

#### CANN Installation

MindIE SD depends on the CANN Toolkit development package and CANN ops operator package. See the <a href="https://gitcode.com/cann/ops-cv/blob/master/docs/zh/install/quick_install.md" target="_blank" rel="noopener noreferrer">CANN Software Installation Guide</a> for installation instructions.

After installation, run the following command to set environment variables (using the default installation path as an example):

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

#### Notes

1. MindIE SD primarily depends on the TorchNPU version and will try to meet the CANN and Python version requirements mandated by TorchNPU.
2. After CANN installation, the installation path provides a process-level environment variable setup script `set_env.sh` to automatically configure environment variables. This script includes LD_LIBRARY_PATH and ASCEND_CUSTOM_OPP_PATH as shown in [Table 1 Environment Variables](#table_environment0001). These settings automatically expire when the user process ends.

**Table 1** Environment Variables<a id="table_environment0001"></a>

| Environment Variable | Description |
| -- | -- |
| LD_LIBRARY_PATH | Dynamic library search path. |
| ASCEND_CUSTOM_OPP_PATH | Custom operator package installation path for inference engine. |
| ASCEND_RT_VISIBLE_DEVICES | Specifies the logical IDs of Ascend AI processors used by the current process. Configure as needed.<br>Example: "0,1,2" or "0-2"; Ascend AI processor logical IDs are separated by "," and consecutive IDs use "-". |

### Quick Install

Currently the simplest way is to install from the pip source. Our package is named `mindiesd`, which differs somewhat from the repository name. Before installing mindiesd, install the related Python dependency packages first.

> `requirements.txt` is located in the repository root. Get this file before running the command below: clone the repository (`git clone https://gitcode.com/Ascend/MindIE-SD.git && cd MindIE-SD`) or download `requirements.txt` separately from the repository.

```bash
pip install -r requirements.txt --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple --trusted-host triton-ascend.osinfra.cn
```

Then install mindiesd.

```bash
pip install mindiesd
```

### Source Build

In some cases, you may need to install MindIE SD from source to try the latest features or customize the library for your specific needs.

Follow these steps to install MindIE SD from source:

1. Clone the repository and enter the project:

   ```bash
   git clone https://gitcode.com/Ascend/MindIE-SD.git && cd MindIE-SD && git checkout dev
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple --trusted-host triton-ascend.osinfra.cn
   ```

   Note: Some operators of MindIE SD depend on triton-ascend==3.2.1, which is currently only available at <https://triton-ascend.osinfra.cn/pypi/simple>.

3. Build and install:

   ```bash
   python setup.py bdist_wheel
   cd dist
   pip install mindiesd-*.whl
   ```

>[!NOTE] Note
>
> Dependencies are split by purpose in the repository; install the ones you need.
>
> * `requirements.txt`: core runtime dependencies (minimal install).
> * `examples/dummy_run/requirements.txt`: dependencies for the `dummy_run` model inference example (diffusers/transformers/etc.).
> * `examples/service/requirements.txt`: serving-example dependencies (ray, fastapi, uvicorn, pydantic, Pillow).
> * Testing, linting, and docs-build dependencies are in `requirements-test.txt`, `requirements-lint.txt`, and `docs/requirements-docs.txt` respectively (see the developer guide).

## Image Installation (vLLM-Omni)

The Docker image combines **vLLM-Omni + MindIE SD** and supports the following three product variants:

| Supported Product | Dockerfile |
| --- | --- |
| Atlas 800I A2 inference server | `Dockerfile.a2.ubuntu` |
| Atlas 800I A3 SuperPoD Server | `Dockerfile.a3.ubuntu` |
| 950PR&950DT products | `Dockerfile.a5.ubuntu` |

For the image Tag and base image of each variant, see [Supported Tags](../../docker/supported_tags.md).

**Getting the image (choose one):**

* Pull a prebuilt `mindiesd` image from the [MindIE image repository](https://www.hiascend.com/developer/ascendhub/detail/7c3b1b7c5151469a98ac08b868dab45f).
* Local build: clone the repository and switch to the `dev` branch, enter the `docker/omni` directory, then build with the Dockerfile for the corresponding product. The current base images provide `linux/amd64` only.

  ```bash
  git clone https://gitcode.com/Ascend/MindIE-SD.git && cd MindIE-SD
  git checkout dev && cd docker/omni
  # Replace <TAG> and <DOCKERFILE> with actual values
  docker build --platform linux/amd64 -t mindiesd:<TAG> -f <DOCKERFILE> .
  ```

  >[!NOTE] Note
  > 1. `<DOCKERFILE>` by product:
  >    * Atlas 800I A2 inference server: `Dockerfile.a2.ubuntu`;
  >    * Atlas 800I A3 SuperPoD Server: `Dockerfile.a3.ubuntu`;
  >    * 950PR&950DT products: `Dockerfile.a5.ubuntu`.
  > 2. `<TAG>` by product, the full image Tag list is in [Supported Tags](../../docker/supported_tags.md).

See the [vLLM-Omni image overview](../../docker/omni/OVERVIEW.md) for runtime options and hardware requirements.

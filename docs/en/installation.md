# Installation Guide

## Python Package Installation

MindIE SD is a Python package built on PyTorch that can be easily integrated into Python applications.

Python package installation suits most use cases but requires installing CANN manually. If you want to skip the manual CANN installation, you can also choose image installation: pull an image from the Ascend community and start a container.

### Dependencies

* OS: Linux
* Python: >=3.10
* Python dependencies: see `requirements.txt` at the repository root
* CANN: 9.0.0, 9.0.1, 9.1.0

#### CANN Installation

MindIE SD depends on the CANN Toolkit development package and CANN ops operator package. See the <a href="https://gitcode.com/cann/ops-cv/blob/master/docs/zh/install/quick_install.md" target="_blank" rel="noopener noreferrer">CANN Software Installation Guide</a> for installation instructions. Choose the installation scenario based on your installation method and operating system, then click "Start Reading" and follow the "Install CANN" section.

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

### Install Python dependencies

Quick installs and source builds share the following Python runtime dependencies. In a fresh virtual environment, run the commands for your CPU architecture. The `triton-ascend` wheel specifies the matching `triton` version. The `-I` option ignores `PYTHONPATH` and user site packages so that pip excludes tools added by the CANN environment script.

> `requirements.txt` is located in the repository root. Get this file before running the command below: clone the repository (`git clone https://gitcode.com/Ascend/MindIE-SD.git && cd MindIE-SD`) or download `requirements.txt` separately from the repository.

#### Linux x86_64

Use the CPU build of `torch` to avoid conflicting `triton` requirements between CUDA builds of PyTorch and Triton-Ascend. The `torch-npu` package provides NPU support.

Run the following commands in Bash with no additional pip indexes configured. The first command uses the official PyTorch CPU index and the PyPI package page for `torch-npu`. The `-c requirements.txt` option enforces the minimum versions in the root requirements file when pip selects a compatible pair of `torch` and `torch-npu`. The second command uses `-r requirements.txt` to install the remaining dependencies and `pip freeze` to preserve the installed versions.

```bash
python -I -m pip install torch torch-npu -c requirements.txt \
    --index-url https://download.pytorch.org/whl/cpu \
    --find-links https://pypi.org/simple/torch-npu/ \
    --only-binary=:all:

python -I -m pip install -r requirements.txt \
    -c <(python -I -m pip freeze) \
    --find-links https://repo.huaweicloud.com/ascend/repos/pypi/triton-ascend/
python -I -m pip check
```

#### Linux aarch64

```bash
python -I -m pip install -r requirements.txt --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple --trusted-host triton-ascend.osinfra.cn
```

### Quick Install

After installing the dependencies above, install `mindiesd`.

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

2. From the repository root, [install Python dependencies](#install-python-dependencies) for your architecture.

3. Build and install:

   ```bash
   python setup.py bdist_wheel
   cd dist
   pip install mindiesd-*.whl
   ```

> **Dependency Layering**
>
> Dependencies are split by purpose in the repository; install the ones you need:
>
> * `requirements.txt`: core runtime dependencies (minimal install).
> * `examples/dummy_run/requirements.txt`: dependencies for the `dummy_run` model inference example (diffusers/transformers/etc.).
> * `examples/service/requirements.txt`: serving-example dependencies (ray, fastapi, uvicorn, pydantic, Pillow).
> * Testing, linting, and docs-build dependencies are in `requirements-test.txt`, `requirements-lint.txt`, and `docs/requirements-docs.txt` respectively (see the developer guide).

## Image Installation (vLLM-Omni)

The Docker image combines **vLLM-Omni + MindIE SD**. MindIE SD 3.2.0 provides three product variants:

| Supported Product | Image Tag | Base Image |
| --- | --- | --- |
| Atlas 800I A2 inference server | `v3.2.0-cann9.1.0-torch_npu2.10.0.post4-910b-ubuntu22.04-py3.12` | `quay.io/ascend/vllm-omni:v0.32.0` |
| Atlas 800I A3 SuperPoD Server | `v3.2.0-cann9.1.0-torch_npu2.10.0.post4-a3-ubuntu22.04-py3.12` | `quay.io/ascend/vllm-omni:v0.32.0-a3` |
| 950PR&950DT products | `v3.2.0-cann9.1.0-torch_npu2.10.0.post4-950-ubuntu22.04-py3.12` | `quay.io/ascend/vllm-omni:v0.32.0-a5` |

**Getting the image (choose one):**

* Pull a prebuilt `mindiesd` image from the [MindIE image repository](https://www.hiascend.com/developer/ascendhub/detail/7c3b1b7c5151469a98ac08b868dab45f).
* Local build: clone the repository and switch to the `dev` branch, enter the `docker/omni` directory, then build with the Dockerfile for the corresponding product. The current base images provide `linux/amd64` only.

  <!-- npu="910b" id1 -->
  ```bash
  # Atlas 800I A2 inference server
  git clone https://gitcode.com/Ascend/MindIE-SD.git && cd MindIE-SD
  git checkout dev && cd docker/omni
  docker build --platform linux/amd64 -t mindiesd:v3.2.0-cann9.1.0-torch_npu2.10.0.post4-910b-ubuntu22.04-py3.12 -f Dockerfile.a2.ubuntu .
  ```
  <!-- end id1 -->

  <!-- npu="A3" id2 -->
  ```bash
  # Atlas 800I A3 SuperPoD Server
  git clone https://gitcode.com/Ascend/MindIE-SD.git && cd MindIE-SD
  git checkout dev && cd docker/omni
  docker build --platform linux/amd64 -t mindiesd:v3.2.0-cann9.1.0-torch_npu2.10.0.post4-a3-ubuntu22.04-py3.12 -f Dockerfile.a3.ubuntu .
  ```
  <!-- end id2 -->

  <!-- npu="950" id3 -->
  ```bash
  # 950PR&950DT products
  git clone https://gitcode.com/Ascend/MindIE-SD.git && cd MindIE-SD
  git checkout dev && cd docker/omni
  docker build --platform linux/amd64 -t mindiesd:v3.2.0-cann9.1.0-torch_npu2.10.0.post4-950-ubuntu22.04-py3.12 -f Dockerfile.a5.ubuntu .
  ```
  <!-- end id3 -->

See the [vLLM-Omni image overview](../../docker/omni/OVERVIEW.md) for runtime options and hardware requirements. The full image Tag list is in [Supported Tags](../../docker/supported_tags.md).

# 安装指导

本文档介绍 MindIE SD 的安装指导，涵盖 Python 包安装（安装依赖、快速安装、源码安装）与 vLLM-Omni 镜像安装两种方式，适用于需要安装 MindIE SD 的用户。

## Python包安装

MindIE SD 是一个 Python 包，它基于PyTorch构建，可以轻松集成到 Python 应用程序中。

Python 包安装适用于大多数使用场景，但需要手动安装 CANN。如果希望免去手动安装 CANN 的步骤，也可以选择镜像安装：直接从昇腾社区拉取镜像并启动容器即可。

### 安装依赖

* OS: Linux
* Python: >=3.10
* Python 依赖: 以仓库根目录 `requirements.txt` 为准
* CANN: 9.0.0, 9.0.1, 9.1.0

#### CANN 安装

MindIE SD 依赖 CANN Toolkit 开发套件包和 CANN ops 算子包，请参考 <a href="https://gitcode.com/cann/ops-cv/blob/master/docs/zh/install/quick_install.md" target="_blank" rel="noopener noreferrer">CANN软件安装指南</a>。

安装完成后，执行以下命令设置环境变量（以默认安装路径为例）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

#### 注意事项

1. MindIE SD主要依赖TorchNPU的版本，会尽力满足其对CANN以及Python版本的要求。
2. CANN版本安装后，安装路径下提供进程级环境变量设置脚本`set_env.sh`，以自动完成环境变量设置，该脚本包含如[表1 环境变量](#table_environment0001)所示的LD_LIBRARY_PATH和ASCEND_CUSTOM_OPP_PATH，用户进程结束后自动失效。

**表1** 环境变量<a id="table_environment0001"></a>

|环境变量|说明|
|--|--|
|LD_LIBRARY_PATH|动态库的查找路径。|
|ASCEND_CUSTOM_OPP_PATH|推理引擎自定义算子包安装路径。|
|ASCEND_RT_VISIBLE_DEVICES|指定当前进程所用的昇腾AI处理器的逻辑ID，如有需要请自行配置。<br>配置示例："0,1,2"或"0-2"；昇腾AI处理器的逻辑ID间使用“,”表示分隔，使用“-”表示连续。|

### 安装 Python 依赖

快速安装和源码安装共用以下 Python 运行依赖。请在新的虚拟环境中按处理器架构选择一组命令。`triton-ascend` 的 wheel 会指定匹配的 `triton` 版本。`-I` 让 Python 忽略 `PYTHONPATH` 和用户级包，避免 pip 将 CANN 环境脚本引入的工具包计入虚拟环境。

> `requirements.txt` 位于本仓库根目录，执行下面的命令前需先获取该文件：克隆仓库（`git clone https://gitcode.com/Ascend/MindIE-SD.git && cd MindIE-SD`）或从仓库单独下载 `requirements.txt`。

#### Linux x86_64

使用 CPU 版 `torch` 避免 CUDA 版 PyTorch 与 Triton-Ascend 对 `triton` 的版本要求冲突。NPU 支持由 `torch-npu` 提供。

请在 Bash 中执行以下命令，并确保 pip 未配置额外的包索引。第一步使用 PyTorch 官方 CPU 源，仅从 PyPI 补充 `torch-npu` 的候选包。`-c requirements.txt` 让 pip 按根清单的版本下限选择配套的 `torch` 和 `torch-npu`。第二步用 `-r requirements.txt` 安装其余依赖，并用 `pip freeze` 保留已安装的版本。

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

### 快速安装

安装上述依赖后，执行以下命令安装 `mindiesd`。

```bash
pip install mindiesd
```

### 源码安装

在某些情况下，可能需要从源代码安装 MindIE SD，以便尝试最新功能，或者根据特定需求自定义库。

用户可以按照以下步骤从源代码安装 MindIE SD。

1. 克隆仓库&进入项目：

   ```bash
   git clone https://gitcode.com/Ascend/MindIE-SD.git && cd MindIE-SD && git checkout dev
   ```

2. 在仓库根目录按架构[安装 Python 依赖](#安装-python-依赖)。

3. 编译并安装：

   ```bash
   python setup.py bdist_wheel
   cd dist
   pip install mindiesd-*.whl
   ```

> **依赖分层说明**
>
> 仓库将依赖按用途拆分，按需安装即可：
>
> * `requirements.txt`：核心编译构建和运行依赖（最小安装）。
> * `examples/dummy_run/requirements.txt`：`dummy_run` 模型推理示例依赖（diffusers/transformers 等）。
> * `examples/service/requirements.txt`：服务化示例依赖（ray、fastapi、uvicorn、pydantic、Pillow）。
> * 测试、Lint、文档构建依赖分别见 `requirements-test.txt`、`requirements-lint.txt`、`docs/requirements-docs.txt`（详见开发者指南）。

## 镜像安装（vLLM-Omni）

除 Python 包安装外，还提供集成 **vLLM-Omni + MindIE SD** 的 Docker 镜像。MindIE SD 3.2.0 提供以下三个产品版本：

| 适用产品 | 镜像 Tag | 基础镜像 |
|--|--|--|
| Atlas 800I A2推理服务器 | `v3.2.0-cann9.1.0-torch_npu2.10.0.post4-910b-ubuntu22.04-py3.12` | `quay.io/ascend/vllm-omni:v0.32.0` |
| Atlas 800I A3超节点服务器 | `v3.2.0-cann9.1.0-torch_npu2.10.0.post4-a3-ubuntu22.04-py3.12` | `quay.io/ascend/vllm-omni:v0.32.0-a3` |
| Ascend 950PR&950DT系列产品 | `v3.2.0-cann9.1.0-torch_npu2.10.0.post4-950-ubuntu22.04-py3.12` | `quay.io/ascend/vllm-omni:v0.32.0-a5` |

**获取镜像（二选一）：**

* 从 [MindIE 镜像仓库](https://www.hiascend.com/developer/ascendhub/detail/7c3b1b7c5151469a98ac08b868dab45f) 拉取已构建好的 `mindiesd` 镜像。
* 本地构建：克隆仓库并切换到 `dev` 分支，进入 `docker/omni` 目录后，使用对应产品的 Dockerfile 构建。当前基础镜像仅提供 `linux/amd64`。

  <!-- npu="910b" id2 -->

  ```bash
  # Atlas 800I A2推理服务器
  git clone https://gitcode.com/Ascend/MindIE-SD.git && cd MindIE-SD
  git checkout dev && cd docker/omni
  docker build --platform linux/amd64 -t mindiesd:v3.2.0-cann9.1.0-torch_npu2.10.0.post4-910b-ubuntu22.04-py3.12 -f Dockerfile.a2.ubuntu .
  ```

  <!-- end id2 -->

  <!-- npu="A3" id1 -->

  ```bash
  # Atlas 800I A3超节点服务器
  git clone https://gitcode.com/Ascend/MindIE-SD.git && cd MindIE-SD
  git checkout dev && cd docker/omni
  docker build --platform linux/amd64 -t mindiesd:v3.2.0-cann9.1.0-torch_npu2.10.0.post4-a3-ubuntu22.04-py3.12 -f Dockerfile.a3.ubuntu .
  ```

  <!-- end id1 -->

  <!-- npu="950" id3 -->

  ```bash
  # Ascend 950PR&950DT系列产品
  git clone https://gitcode.com/Ascend/MindIE-SD.git && cd MindIE-SD
  git checkout dev && cd docker/omni
  docker build --platform linux/amd64 -t mindiesd:v3.2.0-cann9.1.0-torch_npu2.10.0.post4-950-ubuntu22.04-py3.12 -f Dockerfile.a5.ubuntu .
  ```

  <!-- end id3 -->

镜像的运行参数、硬件要求与二次开发等详细说明，请参考 [vLLM-Omni镜像说明](../../docker/omni/OVERVIEW.zh.md)。完整镜像 Tag 清单见 [Supported Tags](../../docker/supported_tags.md)。

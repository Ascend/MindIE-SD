# Ascend 950PR 单卡图像转文本验证

[English](README.md) · [任务 #268](https://gitcode.com/Ascend/MindIE-SD/issues/268) · [原提交 !785](https://gitcode.com/Ascend/MindIE-SD/merge_requests/785) · [原始验证记录](https://gitcode.com/Ascend/MindIE-SD/issues/268#tid-195866429)

本例使用 Qwen2.5-Omni-3B 的 Thinker 阶段，将一张程序生成的 PNG 发送给 vLLM-Omni 服务，检查图像输入和文本输出。不包含语音生成。

**验证范围：** 历史实测在 Ascend 950PR 上通过 PRoot 启动服务，使用官方镜像的 rootfs 并临时调整了依赖。受限 DevEnv 不允许嵌套 Docker。下文的原生 Docker 命令是建议复验路径，未用未修改的镜像和新版客户端完成真机复测。

## 1. 在宿主机准备客户端

宿主机客户端需要 Python 3.10 或更高版本。从仓库根目录执行。只运行[本地测试](test_verify_omni_image.py)不需要 Docker、模型或 NPU。测试在回环地址使用临时端口，检查请求、PNG 和错误处理，不评估模型准确性。

```bash
cd docker/omni/verification/issue-268
python3 -m venv "$HOME/.venvs/omni-268"
source "$HOME/.venvs/omni-268/bin/activate"
python -m pip install Pillow==12.2.0 requests==2.32.5
python test_verify_omni_image.py -v
```

## 2. 在宿主机启动容器

在同一目录下，使用安装了 Ascend Docker Runtime 和配套驱动的 x86_64 Linux 宿主机。示例使用历史 MindIE-SD 3.1.0 发布镜像，内置 CANN、torch_npu 和 vLLM-Omni，无需构建本分支的基础镜像。

- 镜像标签含 `py3.11`，但原镜像内实际版本为 Python 3.12.13。请核对[昇腾镜像仓库](https://www.hiascend.com/developer/ascendhub/detail/7c3b1b7c5151469a98ac08b868dab45f)的可用标签和镜像内版本，参见 [#267](https://gitcode.com/Ascend/MindIE-SD/issues/267)。其他版本不在历史验证范围内。
- 将 `MODEL_DIR` 改为完整的 `Qwen/Qwen2.5-Omni-3B` 本地目录的绝对路径。[单卡配置](qwen2_5_omni_thinker_only.yaml)启用了 `trust_remote_code`，可能执行模型目录中的代码，仅使用可信模型。
- 接口未配置鉴权。请使用 Docker Engine 28.0.0 或更高版本，或提供等效的网络隔离。只在可信的隔离测试环境运行，不使用宿主机网络模式，不与不可信容器共享网桥。回环端口映射不能隔离同一网桥内的容器。

```bash
MODEL_DIR=/path/to/Qwen2.5-Omni-3B
IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/mindiesd:v3.1.0-A5-ubuntu22.04-py3.11
docker pull "$IMAGE"
docker run --rm -it --name omni-950pr --shm-size=1g \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/hisi_hdc \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    --mount "type=bind,src=$MODEL_DIR,dst=/models/Qwen2.5-Omni-3B,readonly" \
    --mount "type=bind,src=$PWD/qwen2_5_omni_thinker_only.yaml,dst=/opt/omni.yaml,readonly" \
    -p 127.0.0.1:8091:8091 "$IMAGE" bash
```

实测设备没有 `/dev/devmm_svm`，不要照搬其他产品的挂载参数。上述命令假设设备映射即可访问 NPU。若运行时要求 `--privileged=true`，只能在获准的隔离主机上使用；该模式允许访问宿主机所有设备，配置中的 `devices: "0"` 只选择推理卡，不限制权限。

## 3. 在容器内启动服务

确认 NPU 0 可见并检查组件版本。服务启动后保留此终端。

```bash
npu-smi info
python3 --version
python3 -m pip show mindiesd torch-npu vllm-omni
vllm serve /models/Qwen2.5-Omni-3B --served-model-name Qwen2.5-Omni-3B \
    --omni --host 0.0.0.0 --port 8091 --deploy-config /opt/omni.yaml
```

## 4. 从宿主机验证图像请求

待日志出现 `Application startup complete`，在宿主机另一个终端从仓库根目录运行[客户端](verify_omni_image.py)：

```bash
cd docker/omni/verification/issue-268
source "$HOME/.venvs/omni-268/bin/activate"
python verify_omni_image.py
```

脚本在请求前后检查 `/health` 和 `/v1/models`，确认模型已列出，并向 `/v1/chat/completions` 发送 256 × 256 PNG。三个接口均须返回 HTTP 200，回复须为非空文本，否则脚本以非零状态退出。

脚本打印耗时和回复。请人工确认回答描述了**左侧红色正方形、右侧蓝色圆形**，不要求逐字一致。退出码为零不代表语义正确。验证后在服务终端按 Ctrl+C，再退出容器。

## 历史实测与已知限制

- 环境：Ubuntu 24.04.3，单张 Ascend 950PR（128 GB HBM），驱动 25.7.rc1.10，CANN 9.1.0，MindIE-SD 3.1.0，torch 2.10.0+cpu，torch_npu 2.10.0.post4，vLLM-Omni 0.28.0+cpu。
- 三个接口均返回 HTTP 200，单次图像请求耗时 3.90 秒，服务启动后 HBM 占用 61932 / 131072 MB。原回复摘录：`a red square on the left side and a blue circle on the right side`。
- 原图两个形状的包围框坐标跨度均为 80 × 96。本版改为 80 × 80，并用 `requests` 直接发送请求。历史耗时和回复不代表本版的测试结果。
- 三阶段单卡共置时，Thinker 初始化成功，但 Talker 在预运行阶段遇到 `addmm` 输入 K 轴维度不一致。本例不启动 Talker 和 Code2Wav。

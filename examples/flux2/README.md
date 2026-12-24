# FLUX.2-klein-4B 单卡验证

本示例为 [Issue #278](https://gitcode.com/Ascend/MindIE-SD/issues/278) 提供真实模型验证入口。
测试覆盖完整的文本编码、4 步去噪、VAE 解码和图像输出。
[验证报告](REPORT.md) 记录兼容性、瓶颈、失败路径和后续任务。

## 环境与权重

已验证的版本组合：

| 项目 | 版本 |
| --- | --- |
| 设备 | 单张 Ascend 910B3，64 GB HBM |
| 操作系统 | openEuler 24.03 LTS-SP3，aarch64 |
| Python / CANN | 3.11.6 / 9.1.0 |
| PyTorch / torch-npu | 2.9.0+cpu / 2.9.0 |
| Diffusers / Transformers | 0.37.0 / 4.56.2 |
| Accelerate / huggingface-hub | 1.10.1 / 0.36.2 |
| safetensors / pybind11 | 0.8.0 / 3.1.0 |
| triton-ascend 包 / triton 模块 | 3.2.1 / 3.2.0 |

先按[安装说明](../../docs/zh/installation.md)准备匹配的 NPU 环境和 MindIE-SD。
确认 `import mindiesd` 成功。
Triton JIT 还需要匹配 Python 版本的开发头文件。
本例使用完整官方 BF16 权重，不使用随机模型或减层模型作为全模型证据。

权重来源为 [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)。
固定 revision 为 `e7b7dc27f91deacad38e78976d1f2b499d76a294`。
将完整 Diffusers 模型目录放在 `/path/to/FLUX.2-klein-4B`。
模型文件及生成图片不进入 Git。

## 完整请求对照

从仓库根目录执行以下命令。
使用新的输出目录，防止覆盖历史证据。
长任务应在远端 tmux 中执行。

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

python examples/flux2/benchmark.py \
  --model-path /path/to/FLUX.2-klein-4B \
  --output-dir /path/to/results-fusion \
  --candidate fusion --sizes 512 1024
```

脚本固定 BF16、4 步、guidance=1、文本长度上限 512。
默认 prompt 和 seed=42 固定。
每个尺寸先运行每档两次张量对拍，再运行每档 3 次预热。
随后执行 8 个 ABBA 块：eager、候选、候选、eager。
每档有 16 个热态样本。
完整请求墙钟包含图像转换，排除模型加载、编译预热和 PNG 写盘。

输出包括 `results.json`、`accuracy-<size>.json`、四步 latent、PNG 和融合图记录。
NPU 事件分别记录文本编码、Transformer 每步、VAE 解码。
事件区间可能包含主机下发间隙，不等同于 kernel duration 之和。
`first_transformer_ms` 是每个热请求的第一个 Transformer forward。

`status=complete` 只表示实验执行完成。
`summary.<size>.l1_pass` 才表示本次逐位一致性检查通过。
脚本保留精度失败的性能读数。
精度失败的候选不作为无损优化采纳。
脚本的 `bit_equal` 字段在形状、dtype 与有限值检查后，使用 `.contiguous().view(torch.uint8)` 直接比对原始字节。
该检查可严格区分 +0.0 与 -0.0，不会因符号零差异放过 `l1_pass`。
一组 prompt/seed 的一致性测试不代表全数据集质量验收。

## ACLGraph 对照

```bash
python examples/flux2/benchmark.py \
  --model-path /path/to/FLUX.2-klein-4B \
  --output-dir /path/to/results-aclgraph \
  --candidate aclgraph --sizes 512
```

该命令只开启现有 ACLGraph 路径，不开启 pattern 融合。
运行异常会保存 `status=failed` 和错误，并以非零退出码结束。
捕获失败的请求不产生候选性能结论。
具体错误与适用环境见验证报告。

## 采集与分析

性能采样只覆盖 1024 图像的第一个去噪输入。
采样使用完整 25 层 Transformer。
每档先在采样器外预热 12 次，再采集 1 次 forward。
采样耗时不进入完整请求均值。

```bash
python examples/flux2/collect_profile.py \
  --model-path /path/to/FLUX.2-klein-4B \
  --output-dir /path/to/profile-results --resolution 1024

python - <<'PY'
from pathlib import Path
from torch_npu.profiler.profiler import analyse
for directory in Path("/path/to/profile-results").glob("*/*_ascend_pt"):
    analyse(str(directory.resolve()), max_process_number=4)
PY

python examples/flux2/analyze.py \
  --profile-dir /path/to/profile-results \
  --output /path/to/profile-summary.json
```

导出后检查两档的 `ASCEND_PROFILER_OUTPUT/kernel_details.csv`。
仓内采集门禁可核对新鲜度、行数与 PMU 列：

```bash
python .agents/skills/profiling-collect/scripts/check_output.py \
  --dir /path/to/profile-results/eager \
  --start-marker /path/to/profile-results/eager/.start_epoch --json
```

对 fusion 目录执行同一门禁。
分析脚本分别输出逐 task 耗时之和、计算区间并集和首末 kernel 跨度。
PMU 均值只覆盖有数值的行，按这些行的 duration 加权。
该均值不是全设备利用率。
单次采样用于核对调用路径和识别瓶颈。
逐融合子项的收益仍需单变量测试和站点映射。

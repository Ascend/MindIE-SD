# VV 残差门控原型评估

本报告区分历史算子微基准与 2026-10-21 的 Wan2.2 端到端验证。完整模型质量尚未验收。
Event 时间包含主机下发造成的设备等待。Profiler 时间只累计设备 kernel。
两种时间分别报告。输出字节数、SHA256 和原始采样保存在源码目录之外。
以下是历史测试的汇总，不代表本轮复测或 Wan2.2 整模型收益。

## 逐形状精度与 Event

| 形状 | dtype | 逐位一致 | max abs | 原链 Event us | 原型 Event us | Event 加速比 |
| --- | --- | --- | --- | --- | --- | --- |
| [1, 31, 64] | torch.float16 | True | 0 | 172.745 | 154.490 | 1.118 |
| [1, 31, 64] | torch.bfloat16 | True | 0 | 171.570 | 153.180 | 1.120 |
| [1, 31, 64] | torch.float32 | True | 0 | 120.685 | 100.375 | 1.202 |
| [1, 1024, 1536] | torch.float16 | True | 0 | 163.935 | 147.330 | 1.113 |
| [1, 1024, 1536] | torch.bfloat16 | True | 0 | 166.400 | 149.050 | 1.116 |
| [1, 1024, 1536] | torch.float32 | True | 0 | 128.075 | 106.510 | 1.202 |
| [1, 4096, 5120] | torch.float16 | True | 0 | 508.585 | 463.235 | 1.098 |
| [1, 4096, 5120] | torch.bfloat16 | True | 0 | 508.070 | 462.690 | 1.098 |
| [1, 4096, 5120] | torch.float32 | True | 0 | 391.780 | 257.190 | 1.523 |
| [2, 257, 1024] | torch.float16 | True | 0 | 156.050 | 141.190 | 1.105 |
| [2, 257, 1024] | torch.bfloat16 | True | 0 | 156.925 | 142.695 | 1.100 |
| [2, 257, 1024] | torch.float32 | True | 0 | 116.195 | 96.655 | 1.202 |

## 独立 Profiler

| 配置 | kernel 总时间 us/次 | kernel 计数（5 次调用） |
| --- | --- | --- |
| torch.bfloat16/baseline | 479.276 | aclnnCast_CastAiCore_Cast: 15; aclnnMul_MulAiCore_Mul: 5; aclnnAdd_AddAiCore_Add: 5 |
| torch.bfloat16/fused | 435.608 | aclnnCast_CastAiCore_Cast: 15; aclnnAddcmul_AxpyV2AiCore_AxpyV2: 5 |
| torch.float32/baseline | 350.984 | aclnnMul_MulAiCore_Mul: 5; aclnnAdd_AddAiCore_Add: 5 |
| torch.float32/fused | 214.844 | aclnnAddcmul_AxpyV2AiCore_AxpyV2: 5 |

## 范围与限制

- 精度结论只覆盖表中的输入与对应测试版本，见 [验证说明](../validation.md)。
- 低精度同 dtype 的中间舍入反例见 [设计说明](../design.md#真实模型契约)。
- Wan 契约保持 FP32 计算和输出 cast，和同 dtype 探针分别评估。
- 历史微基准使用 warm-cache。完整模型的新验证范围见下节；训练与编译图融合尚未验证。
- kernel 变少和 Event 变快分别代表不同现象。设备 kernel 总时间较慢时记录退化。
- 新算子未接入默认产品路径。运行显式示例启用原型。

## Wan2.2 端到端验证（2026-10-21）

结论：真实模型链路通过，FFN 融合生效；当前样本不足以证明稳定的端到端提速。
本轮只在进程内替换 Diffusers 的 FFN 残差表达式，没有修改模型权重、安装文件或产品默认路径。

### 配置与精度

- 单卡 Ascend910B3 64 GB；CANN 9.1.0；Python 3.10.12；torch 2.9.0+cpu；torch_npu 2.9.0。
- Diffusers 0.35.1，Wan-AI/Wan2.2-TI2V-5B-Diffusers；模型使用 BF16，VAE 使用 FP32。
- 输入：128×128、9 帧、2 个去噪步；guidance_scale=1.0、max_sequence_length=64、seed=249。
- 提示词：`A red panda walks through a green forest.`；negative_prompt 为空。
- FFN 的 residual、branch、gate 实际形状均为 [1,48,3072]，gate 为 FP32。
- 基线和融合各重复 2 次。4 次输出均有限且非恒定；两步 latent 和最终视频张量逐位一致，最大绝对差为 0。
- 融合每次命中 30 层×2 步，共 60 次。两次精度运行的 120 次 FFN 输出均与原表达式逐位一致。

### 计时与 Profiler

同一已加载模型，两臂各预热 1 次。随后按 ABBA、BAAB 交错采样，每臂 4 次，报告中位数与范围。
计时前后同步 NPU，边界从文本编码开始，到 VAE 解码的视频张量返回为止。
计时排除模型加载、输出检查和 Profiler；融合计时包含显式 Python 包装和输入校验。
Profiler 在计时结束后单独采集每臂 1 次，不与静态检查并发。

| 指标 | 原表达式 | 融合原型 | 变化 |
| --- | --- | --- | --- |
| 端到端中位耗时（ms） | 476.300 | 470.976 | -1.12% |
| 端到端最小–最大耗时（ms） | 448.331–491.507 | 462.237–509.393 | 范围重叠 |
| 全链 kernel 累计耗时（ms；各 1 次 Profiler） | 301.508 | 301.041 | -0.15% |
| 全链 kernel 数量 | 11730 | 11670 | -60 |
| Mul 主计算 kernel 数量 | 1452 | 1392 | -60 |
| Add 主计算 kernel 数量 | 683 | 623 | -60 |
| Addcmul 主计算 kernel 数量 | 0 | 60 | +60 |

Profiler 确认 60 组 Mul、Add 被 60 个 Addcmul 主计算 kernel 替代。
两类 Cast kernel 的合计数量均为 1667；Mul/Addcmul 的 Slice kernel 合计数量均为 120。
因此本例只减少 60 个计算 kernel，没有消除全部转换和切片。
VAE 的 Convolution TransData 与 Conv3D 占基线 kernel 累计时间约 52%，FFN 门控并非整链主耗时。
kernel 数量变化符合局部融合预期，但两臂计时范围重叠，4 次采样不足以证明稳定的端到端收益。
不把历史大张量微基准的收益直接外推到此模型。

### 最小功能复现

从仓库根目录（保证 `research/fusion/issue-249-vv-fusion/residual_gate.py` 存在），在匹配 CANN、torch_npu 和 Diffusers 0.35.1 的独立环境执行。
将 `<checkpoint>` 替换为上述 Diffusers 格式模型目录。下例验证输出一致性，不替代质量评测或完整性能采样。

<details>
<summary>展开复现代码</summary>

```python
import inspect
import sys
import textwrap
from pathlib import Path

import torch
import torch_npu
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.models.transformers.transformer_wan import WanTransformerBlock

sys.path.insert(0, str(Path("research/fusion/issue-249-vv-fusion").resolve()))
from residual_gate import wan_residual_gate

model = "<checkpoint>"
vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(model, vae=vae, torch_dtype=torch.bfloat16).to("npu")
original = WanTransformerBlock.forward
source = textwrap.dedent(inspect.getsource(original))
old = "(hidden_states.float() + ff_output.float() * c_gate_msa).type_as(hidden_states)"
assert source.count(old) == 1
namespace = dict(original.__globals__, _vv_gate=wan_residual_gate)
exec(source.replace(old, "_vv_gate(hidden_states, ff_output, c_gate_msa)"), namespace)

def generate():
    with torch.inference_mode():
        return pipe(
            prompt="A red panda walks through a green forest.", negative_prompt="",
            height=128, width=128, num_frames=9, num_inference_steps=2,
            guidance_scale=1.0, max_sequence_length=64,
            generator=torch.Generator(device="cpu").manual_seed(249), output_type="pt",
        ).frames.cpu()

try:
    baseline = generate()
    WanTransformerBlock.forward = namespace["forward"]
    fused = generate()
    assert torch.isfinite(fused).all() and fused.std() > 0
    assert torch.equal(baseline, fused)
finally:
    WanTransformerBlock.forward = original
```

</details>

### 验证边界

这是低分辨率、少步数的完整推理链路验证，包含文本编码、去噪和 VAE 解码。
未评估常规分辨率、长视频、多提示词、完整去噪步数或视频生成质量。
未验证训练、反向、compile 图命中、cold-cache 或 950。
原始输出、Profiler、环境快照与失败记录保存在独立任务目录，不随 PR 提交。

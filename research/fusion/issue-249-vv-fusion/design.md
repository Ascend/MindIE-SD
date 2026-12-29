# Issue #249：VV 残差门控融合原型

本目录交付候选清单、CANN Addcmul 原型和可复现评估方法。
原型由示例显式调用。产品默认路径保持原有行为。

## 候选清单

| 连续向量计算 | 模型位置或已有实现 | 选择 |
| --- | --- | --- |
| residual + branch * gate | Diffusers 0.35.1 WanTransformerBlock FFN 残差 | 本次验证 Addcmul |
| LayerNorm + scale + shift | Wan AdaLN；已有 wan_adalayernorm pattern | 复用既有路径，暂不重复开发 |
| QK RMSNorm + RoPE | 视频注意力；已有 Wan RMSNorm、RoPE pattern | 跨算子融合需要新的归约与布局设计 |
| SiLU + multiply | SwiGLU；已有 scale_shift.swiglu | 复用既有路径，暂不重复开发 |
| gather + scale/shift 或 residual gate | MiniMax-H3；已有 gather_scale_shift/gather_residual_gate | 复用既有 Triton 路径 |

Issue 的 VV 范围涉及视频和视觉链路。
本次选择其中的连续向量计算。Addcmul 在一次调用中读取 residual、branch、gate。
它替代 Mul、Add 两次调用，并减少中间结果写回。

## 真实模型契约

Diffusers 0.35.1 的 models/transformers/transformer_wan.py 中，FFN 残差写为：

```python
hidden_states = (hidden_states.float() + ff_output.float() * c_gate_msa).type_as(hidden_states)
```

本次 Wan 原型保持 FP32 multiply/add，最后转回 activation dtype。
输入 residual/branch 为 [B,S,D]。gate 须可广播到该形状，且不扩张输出。
支持 [B,1,D]、[B,S,D]、[D]、标量及其他满足上述条件的形状。
旧限制 [B,1,D] 对应逐样本时间嵌入布局，不是 torch.addcmul 的要求。
Wan2.2 的逐 token 时间嵌入可产生 [B,S,D] gate。
activation 支持 float16、bfloat16、float32。gate 在真实时间嵌入路径为 float32。
原型保持 torch 广播和设备一致性约束。它支持 view 输入，并返回独立连续输出。

同 dtype 的低精度原型另作边界探针。
它与真实 Wan FP32-compute 契约分别统计。
FP16/BF16 的 Mul 中间结果舍入可能与 Addcmul 不同。
例如 BF16 的 -1 + 1.015625 * 1.0078125，两种计算得到不同结果。
测试固定保留该反例。它防止把数学式相同误判为逐位一致。

## 精度与测量

四组 [B,S,D]：小张量 [1,31,64]、中张量 [1,1024,1536]、
大张量 [1,4096,5120]、跨 batch [2,257,1024]。
三种 activation dtype 形成 12 个用例。torch seed 固定为 249。

两臂各自重跑后检查 torch.equal。跨臂记录 torch.equal、max abs、
relative L2、输出字节数和 SHA256。所有数值属于这些实际输入。
contract_probe.py 另测 18 组独立 FP32 cancellation/FMA 输入。
量级覆盖 2^-20、1、2^20，包含正负符号与相邻浮点值。
CPU Addcmul FMA 负对照必须触发差异，以验证探针有判别力。
探针再检查 FP32 输出以及 FP16/BF16 输出 cast。

微基准：10 次预热，3 轮 ABBA/BAAB，每臂 20 次。
输入常驻 NPU。Event 与同步墙钟分别计时。只报告 warm-cache。
Event 包含设备等待主机下发的间隙。
独立 Profiler 采集每臂 5 次，累计 kernel_details.csv 的 Duration(us)。
报告将 launch 延迟与 kernel 总耗时分别展示。
Profiler 采样不计入微基准读数。

## 复现命令

使用具有匹配 CANN 和 torch_npu 的独立环境。
任务输出目录位于源码工作区之外。

```bash
export TASK="$(mktemp -d /tmp/mindiesd-vv249.XXXXXX)"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH=.
python -m pytest research/fusion/issue-249-vv-fusion/tests/test_vv_residual_gate.py research/fusion/issue-249-vv-fusion/tests/test_vv_fusion_evidence.py -q
python research/fusion/issue-249-vv-fusion/benchmark.py --contract wan-fp32 --output "$TASK/results-wan" --profile
python research/fusion/issue-249-vv-fusion/contract_probe.py --output "$TASK/results-wan/fma-probe.json"
python research/fusion/issue-249-vv-fusion/summarize.py --results "$TASK/results-wan"
```

长任务在独立 tmux 中启动。保留启动命令、退出码和日志。
同 dtype 探针使用 --contract same-dtype，并指定不同输出目录。
输出目录必须尚未存在。脚本拒绝复用目录，避免旧 Profiler 数据混入新结果。
性能分析位于 [评估报告](evidence/report.md)。
CSV、JSON、Profiler 原始输出和环境快照只保存在源码目录之外，不随 PR 提交。
环境、门禁和验收映射位于 [validation.md](validation.md)。

## 采用边界与回退

本目录提供原型和评估证据。它没有增加公共 API、修改 compilation pattern 或安装新算子包。
已完成 Wan2.2 的低分辨率、少步数端到端对照，见 [评估报告](evidence/report.md#wan22-端到端验证2026-10-21)。
测试输出逐位一致；当前计时样本不足以证明稳定的端到端收益。
完整模型质量、训练和反向尚未验证。
低精度中间舍入变化不满足逐位等价，应保留独立的精度评估。
如果设备 kernel 时间退化，报告必须记录退化。
如需模型接入，下一阶段应验证真实 compile 图命中、kernel diff 和模型质量。
950 环境尚未验证。当前原型可在 910B 评估，不要求额外设备。

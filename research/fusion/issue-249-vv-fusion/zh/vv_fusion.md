# VV 残差门控融合原型

Issue [#249](https://gitcode.com/Ascend/MindIE-SD/issues/249) 面向视频和视觉链路的融合机会。
本次选择 Wan FFN 中的连续向量计算：residual + branch * gate。
示例复用 CANN Addcmul，不修改产品默认 dispatch 或已有 Triton 路径。

## 输入与结果

residual、branch 的形状为 [B,S,D]，类型相同。
activation 支持 float16、bfloat16、float32。gate 为 float32，形状须可广播到 [B,S,D]。
例如 [B,1,D]、[B,S,D]、[D] 和标量。广播后的输出形状必须保持 [B,S,D]。
[B,1,D] 来自旧版 Wan 的门控布局，不是 torch.addcmul 的限制。
Wan 原型先用 FP32 计算，再转回 activation 类型。
输入必须在同一设备。输出是独立连续张量。

例如 BF16 输入 residual=-1、branch=1.015625、gate=1.0078125，
Wan 原型先完成 FP32 multiply/add，再转换输出。
不要直接使用同 dtype 的低精度 Addcmul 替换分步计算。两者可能产生不同的中间舍入。

## 使用与验证

从仓库根目录运行 [示例与复现命令](../design.md)。
[公开验证材料](../validation.md) 包含版本、精度、微基准和检查限制。
[性能分析](../evidence/report.md) 汇总逐用例结果；原始数据保存在源码目录之外。

每次测量使用新的输出目录。脚本拒绝已存在的目录。
源码目录以外的任务目录用于日志和 Profiler 输出。长任务使用 tmux。

## 当前边界

本交付是显式调用的原型。已在 Wan2.2 的 FFN 中完成低分辨率、少步数端到端对照。
逐步 latent 和最终视频张量逐位一致。Profiler 确认 Mul、Add 被 Addcmul 替代。
当前采样不足以证明稳定的端到端提速；历史微基准与本轮模型结果分别报告。
完整模型质量、训练、反向、编译图命中、cold-cache 和 950 尚未验证。

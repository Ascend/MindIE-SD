# MindIE-SD 量化 Linear+Activation 融合机会分析

> 对应任务：[Ascend/MindIE-SD #250](https://gitcode.com/Ascend/MindIE-SD/issues/250)「量化融合算子挖掘与接入（1/15）- Linear+Activation」（L2）
> 分析基线：dev 分支 @ `39950728895b3f00a8cbe641a5329705e73dfaac`（本报告全部源码行号以该 commit 的 grep 实测为准）
> 实测验证：2026-10-12（910B3 64G，据当时记录）+ 2026-11-12 复验（910B4-1 64G，跨芯片复现）
> 复现脚本：`quant_act_fusion_check.py`（随本报告交付）；复验原始日志见 PR 描述「验证命令与日志」小节

## 1. 任务与结论摘要

任务要求：分析量化 Linear 后接激活函数的融合机会，明确量化参数传递、激活类型和 MindIE-SD 中可替换调用位置，完成正确性验证，给出性能收益或不可行原因。

结论：受限可融合，三条路径可行性不同——

| 路径 | 判定 | 依赖 |
|---|---|---|
| A：torch.compile 图级 pattern 融合（激活侧单算子替换） | 可落地，实测收益 5.0%~7.7% | 仓内 compilation/patterns 机制，无需外部改动 |
| B：epilogue 单 kernel（反量化尾缀+激活进 npu_quant_matmul） | 可行，但依赖 CANN 侧新算子 | A5 已有 bf16 先例（eagle_ffn_linear），量化版待 CANN aclnn 支持 |
| C：激活提前进量化域 / int8 激活查表 | 不可行，数学上排除 | 非线性激活与反量化不可交换（见 §3） |

## 2. MindIE-SD 量化 Linear 执行链现状（源码实证）

quantization/layer.py 里 `def quant_matmul` 共 13 处（行号 155/201/274/319/351/508/557/600/705/734/753/830/893，其中 11 个具体实现、2 个抽象/基类；对应 class 定义在 501/590/722/744），写法是同一个模式：

```text
x [高精度 bf16/fp16]
  → [可选 mul_scale 预缩放]
  → 量化: npu_quantize(静态, input_scale+offset → int8)
        / npu_dynamic_quant(动态, → int8 + pertoken_scale)
        / npu_dynamic_quant(dst_type=quint4x2)（W4A4）
        / fp4 块量化 + block_scale（MXFP4 系）
  → npu_quant_matmul(..., output_dtype=self.dtype)   # 反量化已在 matmul 内完成, 输出=高精度
  → 返回高精度 → 调用方后接激活（独立算子, 再一跳 HBM）
```

**输入输出 / dtype / shape / 量化参数处理**（任务书四要素，代表实现）：

| 实现类（layer.py 行号） | dtype 链 | shape/格式约束 | 量化参数传递 |
|---|---|---|---|
| WeightQuantLinear（:124，weight-only） | bf16 权重 | 同 nn.Linear | weights 加载期 |
| W8A8QuantBaseLinear（:177，抽象基类） | x bf16→int8 | matmul B 侧权重 [N,K] int8 | 静态：input_scale/input_offset/deq_scale/quant_bias（加载期，quant_bias 恒在） |
| W8A8QuantLinear 动态分支（:274） | x bf16→npu_dynamic_quant→int8+pertoken[M] | 同上 | weight_scale + pertoken_scale（运行期） |
| W8A8TimeStepQuantLinear（:337） | 静/动按 t_idx 切换 | scale 支持 [T,...] 时间步维 | input_scale[t_idx]/input_offset[t_idx]（TimestepManager） |
| W4A4QuantLinear（:309） | npu_dynamic_quant(dst_type=quint4x2) | int4 pack 权重（npu_convert_weight_to_int4pack） | weight_scale.view(-1)+pertoken_scale.reshape(-1,1) |
| W4A4MXFP4DualQuantLinear（:550） | fp4 双尺度 | block scale 布局 | block scale |
| W4A4MXFP4QuantLinear（:590） | fp4，按 t_idx 切 W4A4/W4A8 | 同上 | block scale |
| Online 系 ×2（:776/:840） | 在线量化 original_linear | 运行时转换 | original 权重在线转换 |

统一输入输出约定：输入 x `[.., K]` bf16/fp16（与 layer dtype 一致，不一致先 `.to(dtype)`）；输出 `[.., N]` 同高精度 dtype（反量化在 npu_quant_matmul 内完成）。

## 3. 数学判定：激活无法提前进量化域

反量化输出 `y = s·q + b`（s=deq_scale，q=int8 积）。对非正齐次的非线性激活 α：

**α(y) = α(s·q+b) ≠ s·α(q)+b′**（gelu/silu/mish 及带 bias 的 relu 均非正齐次）

所以融合的唯一合法形态是"反量化尾缀+激活"进同一 kernel（epilogue 融合），数学顺序不可重排。这一条否决了"int8 域激活查表"类 shortcut。无 bias 的 relu 是唯一例外（α(s·q)=s·α(q) 当 s≥0），但 relu 在仓内 ACTIVATION_FUNCTIONS 七种激活中是模型侧使用最少的一种，收益面窄。

## 4. 仓内可借用的现成实现

1. **compilation/patterns 机制**（torch.compile Inductor register_replacement）：
   - `GELUPattern`：nn.GELU(tanh) → `torch_npu.npu_fast_gelu`（激活单算子替换，bf16）
   - `MiniMaxH3SwigluPattern`：aten.split(matmul)+silu+mul → 自研 Triton `swiglu_kernel`（scale_shift.py:64，源码注释记录 bench:276us vs cat+npu_swiglu 550us——仓内数据，非本任务实测）——多算子→单 Triton kernel 的仓内先例
2. **eagle_ffn_linear**（layers/eagle_ffn_linear.py）：A5（ascend950）上 FFN 双 Linear+激活单 kernel 融合（`ops.eagle_ffn_linear`，gelu/silu/swiglu）——但仅 bf16/fp16 非量化路径
3. **activation.py**：7 种激活，gelu-fast 已走 npu_fast_gelu（昇腾融合算子）

## 5. 融合机会与三条路径

先给组合结论：把 §2 的五类量化 Linear（W8A8 静态/动态、TimeStep、W4A4、MXFP4 系）和 activation.py 的七种激活两两对照，结果没有格子间的差异——不管哪种量化 Linear 接哪种非线性激活（gelu/tanh、gelu-fast、silu/swish、mish），处境都一样，只能走"反量化尾缀+激活"的 epilogue 形态，即下面的路径 A 或 B。唯一值得单独说的是 relu：数学上它是唯一例外（无 bias 时 α(s·q)=s·α(q)，s≥0，见 §3），但仓内 W8A8 静态链的 quant_bias 恒在（§2），齐次性前提被 bias 破坏，relu 同样受限；何况它是七种激活里模型侧用得最少的一种，单独为它开路不划算。

路径 A（仓内可落地，torch.compile 图级）：新增 `QuantMatmulActPattern`——捕获图中 `npu_quant_matmul→α` 序列，替换为"npu_quant_matmul + npu_fast_gelu/自研 act kernel"的最小化实现：收益来自激活算子的实现差异（F.gelu 通用实现 → npu_fast_gelu 融合算子；§6 [B] 两侧均含真实 npu_quant_matmul dispatch，计得差值即激活侧净收益）。
约束：npu_fast_gelu=tanh 近似，与 nn.GELU(approximate="none") **数值不等价**（实测见 §6-A）——必须绑定原图为 tanh 近似才可替换（与仓内 GELUPattern 现行做法一致）。
可替换调用位置：compilation/patterns/ 新增 pattern 注册（照 MiniMaxH3SwigluPattern 模板）；触发条件=用户走 torch.compile（MindieSDBackend）。

路径 B（需 CANN 支持，epilogue 单 kernel）：量化版 eagle_ffn——把 α 做进 npu_quant_matmul 尾缀（A5 已有 bf16 版先例，量化版需 CANN aclnn 新算子）。Triton 重写 quant_matmul 大概率慢于硬件 matmul，不推荐。
结论是受限可融合、依赖 CANN 侧算子，超出本仓范围，按任务书"阻塞问题"条款说明（§7）。

路径 C（不可行）：激活提前进量化域/int8 激活查表，数学不等价（§3），排除。

可替换调用位置（模型代码级）：DiT/FLUX 类模型的 GEGLU 对（Linear→gelu）与 Wan/MM-DiT 的 FFN（Linear→act_fn 相邻对）经 quantize() 替换后即「quant_matmul→α」图模式；替换实施点=compilation/patterns 注册（路径 A）或 quantize 后处理挂载（路径 B）。

## 6. 正确性/性能验证

### 6.1 实测数据（两次独立实测）

首次实测（2026-10-12，910B3 单卡 64G；OS/CANN 版本据当时记录）：

| 项 | 结果 |
|---|---|
| [A] npu_fast_gelu vs F.gelu(approximate="none") | max_abs=2.79e-02 / mean_abs=7.3e-03（bf16 随机张量 [4096,3584]，σ=1.5） |
| [A] npu_fast_gelu vs F.gelu(approximate="tanh") | 同值 → **npu_fast_gelu 是 tanh 系实现** |
| [B] quant_matmul+F.gelu vs +npu_fast_gelu（[4096,3584]，1000 次中位） | 432us vs 399us，三次测量收益 6.0%/6.1%/7.7%（中位差 25-33us） |
| [C] mindiesd QuantConfig 构造 | 成功（纯 python 安装路径） |

复验（2026-11-12，910B4-1 单卡 64G，Ubuntu 22.04.5，CANN 9.1.0，torch 2.9.0/torch_npu 2.9.0，三轮独立运行）：

| 项 | 结果 | 与首验对照 |
|---|---|---|
| [A] vs F.gelu(none) | max_abs=2.788e-02 / mean_abs=7.306e-03（三轮逐位一致） | 与首验在记录精度内一致（首验记录值 2.79e-02） |
| [A] vs F.gelu(tanh) | 同值（tanh 系确认） | 与首验结论相同 |
| [B] 1000 次中位 | 三轮：472.2→448.6us（5.0%）/ 466.6→440.5us（5.6%）/ 459.0→432.0us（5.9%） | 收益幅度落在首验区间（5.0%~7.7%）内 |
| [chain] npu_quant_matmul 真实输出 | bf16 [4096,3584]，mean=-0.0112 / absmax=386.0（非零 int8 权重构造） | 链路真实工作 |
| [C] QuantConfig | 构造成功 | 与首验相同 |

### 6.2 端到端量化链数值对拍——受阻说明（任务书"阻塞问题"条款）

官方 `quantize()` 入口三层递进依赖：①plugin 自定义算子 so（需完整编译链，本环境缺失=已知降级路径，见 register_ops.py:99 的 verify-env 降级警告）；②量化描述符 JSON（安全校验机制可由源码核查：quantize.py:209 `MODELDATA_FILE_PERMISSION=0o640`、file_utils.py:138 `check_file_safety`）；③**离线量化产物 `quant_model_weight_w8a8.safetensors`（由 msModelSlim 等外部工具链产出，非本仓交付物）**——从零构造端到端链超出本仓范围。

替代口径：[A] 激活数值对比采用代表性分布输入（bf16，σ=1.5），回答"激活函数间数值差"这一独立问题有效；[B] 计时含真实 npu_quant_matmul 算子 dispatch。脚本 `quant_act_fusion_check.py` 可复现以上全部数字。

## 7. 阻塞问题与后续建议

1. 路径 B 依赖 CANN 侧算子：量化 matmul 的 epilogue 激活融合需要 CANN aclnn 提供新算子（bf16 版 eagle_ffn_linear 先例已证明该形态可行），超出本仓可实施范围——建议向 CANN 侧提出需求。
2. plugin 自定义算子 so：完整量化链（含自研融合算子）需要编译 csrc 产出的 `libPTAExtensionOPS.so`，建议在官方 docker 镜像内验证（镜像自带完整编译链）。
3. torch.compile 捕获行为（QuantMatmulActPattern 端到端注册验证）：可在具备完整环境的容器中按 §5 路径 A 的注册方式实施，本报告已给出全部要素（pattern 注册要素/数值约束/收益实测）。

## 8. 环境信息（任务书要求）

```text
- 操作系统：Ubuntu 22.04.5 LTS (aarch64)（首验 Ubuntu 22.04）
- 昇腾硬件信息：Atlas 800T A2 / 910B4-1 单卡 64G HBM（首验 910B3 单卡 64G）
- CANN 软件版本：9.1.0（注：CANN 9.1.0 + torch_npu 2.9.0 为实测所用组合，非官方配套矩阵组合，本报告结论限定该环境）
- MindIE-SD 版本或 commit：源码包安装，分析基线 dev @ 39950728895b3f00a8cbe641a5329705e73dfaac
- 相关模型/数据集/镜像版本：无模型依赖（代表性随机张量验证）；torch 2.9.0 / torch_npu 2.9.0（复验），npu-smi 26.1.1
```

# 版本配套说明

## 产品版本信息

| 项目 | 内容 |
| -------- | ------ |
| 产品名称 | MindIE SD |
| 产品版本 | 3.3.0 |
| 版本类型 | Release 版 |
| 维护周期 | 三个月 |

## 相关产品版本配套说明

| 产品名称 | 版本 |
| -------- | ------ |
| CANN | 9.3.0 |
| TorchNPU | 26.2.0 |
| Ascend HDK | 版本配套关系参见 [CANN版本配套说明](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/softwareinst/releasenote/9.3.0-beta.2/release-notes.md) |

## 版本兼容性说明

MindIE各组件需要配套使用，请勿跨版本混用。

**表 1** 软件版本兼容性说明

`Y` 表示支持该配套组合，`/` 表示无配套条目。

| MindIE SD 版本 | CANN 9.3.0 | CANN 9.2.0 | CANN 9.1.0 | CANN 9.0.1 | CANN 9.0.0 | CANN 8.5.1 | CANN 8.5.0 |
| ----------------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| 3.3.0 | Y | Y | Y | / | / | / | / |
| 3.2.0 | / | Y | Y | Y | Y | / | / |
| 3.1.0 | / | / | Y | Y | Y | / | / |
| 3.0.0 | / | / | / | / | Y | Y | Y |
| 2.3.0 | / | / | / | / | / | / | Y |

| MindIE SD 版本 | TorchNPU 26.2.0 | TorchNPU 26.1.0 | TorchNPU 26.0.0 | TorchNPU 7.3.0 |
| ----------------- | ---------- | ---------- | ---------- | ---------- |
| 3.3.0 | Y | Y | Y | / |
| 3.2.0 | Y | Y | Y | Y |
| 3.1.0 | / | Y | Y | Y |
| 3.0.0 | / | / | Y | Y |
| 2.3.0 | / | / | / | Y |

## 版本使用注意事项

- 以下新增能力仅支持Ascend 950PR&950DT系列产品：4/6 自适应量化的新增线性层和注意力层、`qbmm_swiglu_mxquant` 融合算子、`eagle_hadamard_quant` 算子、`sigmoid_mul_dynamic_mx_quant` 算子、`ada_relu2_block_estimate` 算子、`sparse_block_estimate` 融合核，以及 `block_causal_attention` 的 Flex 后端。
- 以下新增能力仅支持Atlas 800I A2推理服务器：`eagle_indexed_gate_norm_modulate` 算子、`eagle_quant_batch_matmul_swiglu` 算子。
- `block_causal_attention` 的 Flex 后端要求 FP16/BF16 输入、头维度 128，并在图捕获之外以 eager 模式推理。显式选择 `flex` 时，设备、输入或预编译依赖不满足要求会报错。默认使用 `piecewise`。
- `transpose_dynamic_quant` 依赖 Triton-Ascend，仅支持 NPU 输入，不提供 CPU 回退。
- 分布式稀疏注意力的原生 MXFP8 路径要求 Ascend 950PR&950DT 系列产品、CANN 9.2.0 beta.2 或更高版本，且所有 rank 均需加载原生注意力与元数据扩展。Ulysses 与 CP 组合要求输入分片已按全局 RainFusion 顺序预重排，且 batch 为 1、head dim 为 128。

## 3.3.0更新说明

### 新增特性

| 编号 | 详细 |
| :--- | :----------------------------------------------------------------------------------------------------------- |
| 1    | 分布式稀疏注意力。新增 `mindiesd.parallel` 模块，公开 `distributed_sparse_attention` 接口与 `ParallelState` 状态类，在 Ulysses/CP 序列并行分片下完成 RainFusion rf_v2/rf_v3 稀疏注意力的多卡执行；支持串行与通算掩盖（overlap）两种集合通信调度，支持 BF16/FP16 浮点路径（Atlas 800I A2 推理服务器和 Atlas 800I A3 超节点服务器），以及混合精度（Q/K INT8 + V FP8）和原生 MXFP8 路径（Ascend 950PR&950DT 系列产品，使用 `rf_v3`）。`ParallelState.quantized_comm` 控制混合精度及 MXFP8 路径是否以量化格式传输，默认关闭。`sparse_attention` 同步新增 `bsa_backend`、`exec_kernel`、`pre_rearranged` 参数。 |
| 2    | 块因果注意力接口。新增公共 API `mindiesd.block_causal_attention`，调用方传入双向可见的 token 区间 `spans`，即可完成“整体因果、区间内双向”的注意力计算，无需自行构造稠密 mask 或切分 Q/K/V 后拼接；后端支持 piecewise（分段 FA Score，默认）、flex（CATLASS DSL 预编译内核）与 auto（序列长度至少 28000、按因果和双向区间切分后至少 8 段，且设备、输入和执行模式满足要求时尝试 Flex，否则使用 piecewise）。发布分支提供将 Flex 所需依赖及 NPU 预编译内核打入 wheel 的构建流程。面向 Qwen-Image-2.1 等多模态模型的 Prefill 场景。 |
| 3    | 索引调制融合算子。新增 `mindiesd.rms_norm_indexed_scale_shift`，将带权重 RMSNorm 与按行索引的 scale/shift 调制融合为一次调用（Ascend 950PR&950DT 系列产品在原生算子可用时使用 AscendC，其余受支持配置使用 Triton）；新增 `mindiesd.layernorm_scale_shift_indexed`，将参数表索引选择与 AdaLayerNorm 融合为单 kernel，不物化 gather 中间结果，面向 FLUX.3；新增原生算子 `eagle_indexed_gate_norm_modulate`，融合按索引门控的残差更新、RMSNorm 与仿射调制。新增 `mindiesd.fused_ops` 下的 Python 封装，覆盖索引归一化、索引门控及相关 Eagle 融合算子。 |
| 4    | MX 量化融合算子。新增公共 API `mindiesd.rms_norm_indexed_scale_shift_dynamic_mx_quant`，将 RMSNorm、索引 AdaLN 仿射与 32 元素动态 MX 量化融合为一次调用；新增公共 API `mindiesd.indexed_gate_rms_norm_scale_shift_dynamic_mx_quant`，将门控残差、RMSNorm、索引 AdaLN 仿射与动态 MX 量化融合为一次调用。两个接口均返回量化激活与 E8M0 块缩放，量化输出支持 FP8 E4M3/E5M2 与 MXFP4 E2M1/E1M2。 |
| 5    | QKV 拆分、归一化与旋转融合算子。新增公共 API `mindiesd.split_qkv_norm_rope_concat`（Triton 实现，融合 packed QKV 拆分、逐头 Q/K RMSNorm、部分维度 NeoX RoPE 与拼接，可选拷贝 V）；新增原生算子 `eagle_split_norm_rope_concat`（融合 packed QKV 拆分、Q/K RMSNorm、RoPE 与输出布局变换，支持 Atlas 800I A2推理服务器、Atlas 800I A3超节点服务器与Ascend 950PR&950DT系列产品）；`mindiesd.norm_rope_concat` 新增 Python 接口，支持独立配置输入/输出布局（BSND/BNSD）。 |
| 6    | 量化矩阵乘融合算子。新增公共 API `mindiesd.qbmm_swiglu_mxquant`（CATLASS Python-DSL 实现，融合 QuantBatchMatmulV3、SwiGLU 与 DynamicMxQuant，支持 MXFP8/MXFP4 输入输出）；新增原生算子 `eagle_quant_batch_matmul_swiglu`（INT8 矩阵乘、FP32 反量化与 SwiGLU 融合，支持 ND 与 FRACTAL_NZ 两种权重布局）；新增公共 API `mindiesd.transpose_dynamic_quant`（将转置与动态量化融合为一次 kernel，替换“转置→动态量化→转置”算子链）。 |
| 7    | MX 量化与门控融合算子。新增原生算子 `eagle_hadamard_quant`，对 BF16 输入分块执行 Hadamard 旋转后输出 MXFP4/MXFP8 量化值及 E8M0 缩放；新增原生算子 `sigmoid_mul_dynamic_mx_quant`，将 Sigmoid 门控与动态 MX 分组量化融合为一次调用。两个算子均仅支持Ascend 950PR&950DT系列产品。 |
| 8    | FIR 一维重采样算子。新增公共 API `mindiesd.fir_resample1d`，支持连续 FP32 `[B, C, T]` 输入、共享 12-tap 滤波器、2 倍上采样与 replicate padding；昇腾 NPU 上使用 Triton-Ascend 多相 Kernel，不支持时回退 PyTorch 参考实现。新增能力查询接口 `mindiesd.is_fir_resample1d_supported`。 |
| 9    | MXFP4 Rotate-Hadamard Linear。新增 `generate_hadamard_matrix` 与 `apply_hadamard_weight` 接口（`mindiesd.layers.quant.block_quant`），对线性层使用随机 Hadamard 矩阵旋转后再进行 MXFP4 量化。 |
| 10   | 4/6 自适应量化算法接入量化入口。量化算法枚举新增 `MXFP4_FOUROVERSIX_DYNAMIC` 与 `W4A4_MXFP4_FOUROVERSIX_DYNAMIC`，并新增对应的线性层与注意力层实现。在 MXFP4 路径中，线性层激活及注意力的 Q/K 使用 `quant_four_over_six_a5`，注意力的 V 沿序列轴使用动态 MX 量化。 |
| 11   | 量化注意力增强。`quant_attention` 新增 `rotation_mode="hadamard"`，支持在运行时生成 Q/K Hadamard 旋转矩阵。在 Ascend 950DT 上，原生 MXFP4 算子 `torch.ops.mindiesd.quant_flash_attn` 新增 Q/K 头维度 192、V 头维度 128 的非对称形态支持，该形态需直接调用原生算子。Eagle QBSA 算子支持 4bit Q/K/V 输入，并在 Ascend 950PR&950DT 系列产品的 qmode1 路径上新增可选 LSE 输出（`softmax_lse_flag`）。 |
| 12   | 参考图独立块稀疏。`sparse_attention` 新增 `image_spans` 与 `image_sparsity` 参数，对 RF-v2/RF-v3 多段视频稀疏注意力中“视频查询参考图”的 KV 块独立执行 top-k 选择。文本等稠密区域与每段视频首帧保持稠密保护。两个参数须同时提供，默认均为空。 |
| 13   | 稀疏块预测算子。新增稀疏块预测算子 `ada_relu2_block_estimate`（仅支持Ascend 950PR&950DT系列产品）；`sparse_block_estimate` 新增Ascend 950PR&950DT系列产品融合核，支持 BNSD 布局、FP16/BF16 输入、GQA 与 Q/K 序列尾块。 |
| 14   | 编译后端能力扩展。新增 `BackendMode` 枚举与 `backend_mode` 配置项，统一编译后端的选择入口；新增 npugraph_ex 后端及其配置项 `npugraph_ex_options`；新增 Breakable Graph 断点分段捕获，按 `aclgraph_breakpoints` 将一张图切分为多段并逐段捕获为静态图；新增自动融合 pass gelu-quant（`enable_gelu_quant_fusion`）与 rope-cast（`enable_rope_cast_fusion`）；补充 FIA v2 自定义算子元数据推断与 Dynamo 兼容补丁（`MINDIE_SD_DYNAMO_COMPAT_PATCHES`，默认开启）。`backend_mode` 未显式设置时按原有布尔开关选路。GELU 量化融合、RoPE cast 融合和 ACLGraph pattern 开关默认关闭。Residual Add + LayerNorm pattern 开关和 Dynamo 兼容补丁默认开启。 |
| 15   | 编译融合 pattern 扩展。新增 GroupNorm→SiLU 融合 pattern 及公共 API `mindiesd.group_norm_silu`；新增 Residual Add + LayerNorm 融合 pattern，支持 BF16/FP32 与 autocast 计算路径，支持 residual 被多个节点共享及多种 hidden size；Wan2.2 TI2V-5B 新增混合精度调制融合（Triton-Ascend 调制内核）。 |
| 16   | 缓存命中时兼容 forward hooks。AttentionCache / DiTBlockCache 在缓存命中时按 PyTorch Module 的调用语义触发模型自带的 forward pre-hook 与 forward hook，hook 修改的是缓存结果的副本，不污染缓存；存在 backward hook、always_call hook 或 tracing 时回退为原生调用且不缓存。 |
| 17   | EPLB 接入 MoE 前向。`fused_moe()` 和 `moe()` 新增 `eplb_hook` 参数，将动态专家负载均衡（EPLB）的专家布局更新接入 MoE 前向路径。在 EP 通信模式下，启用 EPLB 的可更新层使用动态 dispatcher，包含 `top_k >= ep_size` 的场景。 |
| 18   | 性能优化。Laser Attention 新增原生 BF16 算子路径，直接使用 BF16 Q/K 并输出 BF16，减少输入和输出类型转换；FIA FP8 注意力在Ascend 950PR&950DT系列产品上新增按 KV head 分组的长序列调度，改善多 KV head 并行访问时的缓存局部性；`eagle_split_norm_rope_concat` 采用双 Token 合并写回；分布式稀疏注意力精简混合精度 Ulysses 的量化与打包流程。 |
| 19   | 构建能力。multi-Torch wheel 构建配置新增 PyTorch 2.11、2.12、2.13 的插件变体，调整后的范围为 PyTorch 2.7～2.13，并提供将 `block_causal_attention` Flex 后端依赖和 NPU 预编译内核打入 wheel 的流程。实际交付件的插件清单和安装配套以发布包为准。 |
| 20   | 文档与生态。SGLang 主仓接入了面向 MiniMax-H3 的 MindIE SD 量化注意力。Atlas 800I A2、Atlas 800I A3 和 Ascend 950PR&950DT 的 vLLM-Omni 联合镜像构建脚本更新了 PyPI 包依赖（`mindiesd==3.3.0`），并新增每日镜像构建流程。模型支持矩阵按模型类型、硬件和框架重组，细化 vLLM-Omni 的并行、稀疏、量化、缓存与编译能力，并新增 MiniMax H3-Image 等模型条目。新增 MiniMax-H3-Image 推理指南和 Rotate-Hadamard Linear 示例。在已有 MiniMax-H3 指南基础上补充 FlashGen 4 步 T2VA、SLA 与原生 C7 W4A4 QAT、FlashGen LoRA 离线合并脚本、A3 Lite 三段式 YAML 部署及 Atlas 800I A3 超节点服务器测试数据。扩充已有 Qwen-Image-2.1 指南中的部署配置和性能数据；“快速开始”示例由 Wan2.1 调整为 MiniMax-H3；新增通信矩阵附录、缓存 hook 兼容设计说明与更新后的架构总览图。 |
| 21   | 算子基准。`mindie_bench` 新增 Eagle 量化块稀疏注意力（`eqbsa`）和稀疏块预测（`sbe`）的测试与报告。 |

### 修改特性

| 编号 | 详细 |
| :--- | :----------------------------------------------------------------------------------------------------------- |
| 1    | 残差门控实现调整。`residual_gate_add` 和 `qwen_residual_gate_add` 改用原生 `torch.addcmul` 实现残差与门控分支的相加。 |
| 2    | 量化 Flash Attention 后端算子更名。`QuantFlashAttn`、`QuantFlashAttnMetadata` 的后端算子名与 ACLNN 接口名增加 Eagle 前缀，避免与 CANN 算子命名冲突；Python 与 PyTorch 注册接口 `quant_flash_attn`、`quant_flash_attn_metadata` 的名称、参数与调用方式不变。 |
| 3    | EPLB 认证密钥管理调整。worker 的 `auth_key` 由必传改为可省略。省略时优先读取环境变量 `EPLB_AUTH_KEY`，两处都缺省时生成随机密钥并记录告警。worker 和 scheduler 需使用相同密钥才能建立连接。 |
| 4    | 频率调节 API 加载方式调整。优先从 OAM 成对解析频率执行 API 与工作区 API，仅当两者均存在时采用，否则成对回退到旧库，避免混用不同库的接口。 |
| 5    | 发布元数据统一。以根目录 `version.py` 作为唯一版本源并按 Python packaging 规则规范化版本号，确保 wheel 元数据、wheel 文件名与发布归档名一致。 |
| 6    | 依赖声明调整。`requirements.txt` 中 `torch`、`torch_npu` 由固定版本调整为版本下限（`torch>=2.9.0`、`torch_npu>=2.9.0`）；`triton-ascend` 由 3.2.1 调整为 3.2.2.post2；将 ZeroMQ 的 Python 包名修正为 `pyzmq`，并删除未引用的依赖 `decorator`、`attrs`。 |
| 7    | 测试框架调整。`tests/UT` 仅保留 CPU 用例，`tests/ops` 仅保留依赖真实昇腾设备的算子用例；测试入口统一为 `tests/scripts/run_suites.py`；运行全量 CPU 测试时，对 `mindiesd/` 执行逐文件 80% 分支覆盖率检查。 |

### 删除特性

| 编号 | 详细 |
| :--- | :----------------------------------------------------------------------------------------------------------- |
| 1    | 发布分支移除 `torch26` 插件变体。原先使用 multi-Torch wheel 且运行在 PyTorch 2.6 的环境，升级前需切换到本版交付件支持的 PyTorch 和 TorchNPU 配套组合。 |
| 2    | 移除旧测试入口脚本 `tests/run.py`、`tests/UT/run.py`、`tests/run_incremental.py`、`tests/run_incremental_test.sh`、`tests/run_test.sh`，统一由 `tests/scripts/run_suites.py` 替代，增量执行改为 `--incremental` 参数。 |

### 接口变更说明

本章节的接口变更说明包括新增、修改、废弃和删除。接口变更只体现代码层面的修改，不包含文档本身在语言、格式、链接等方面的优化改进。

- 新增：表示此次版本新增的接口。
- 修改：表示本接口相比于上个版本有修改。
- 废弃：表示该接口自作出废弃声明的版本起停止演进，且在声明一年后可能被移除。
- 删除：表示该接口在此次版本被移除。

| 类名/API原型 | 变更类别 | 变更说明 |
| :----------- | :------- | :------- |
| def mindiesd.block_causal_attention | 新增 | 块因果注意力接口，`backend` 支持 piecewise/flex/auto |
| class mindiesd.parallel.ParallelState | 新增 | 分布式注意力的并行状态类，`quantized_comm` 用于选择混合精度或 MXFP8 路径的通信格式 |
| def mindiesd.parallel.distributed_sparse_attention | 新增 | 分布式稀疏注意力接口（模块级导出，未加入 mindiesd 顶层命名空间） |
| class mindiesd.RFMultiSpanPlan | 新增 | RainFusion 多区间计划 |
| def mindiesd.build_rf_attention_plan | 新增 | 构建 RainFusion 注意力计划 |
| def mindiesd.rf_multi_span_permutation | 新增 | 计算 RainFusion 多区间重排 |
| def mindiesd.rms_norm_indexed_scale_shift | 新增 | RMSNorm 与索引调制融合算子 |
| def mindiesd.rms_norm_indexed_scale_shift_dynamic_mx_quant | 新增 | RMSNorm、索引 AdaLN 仿射与动态 MX 量化融合算子，量化输出支持 FP8 E4M3/E5M2 与 MXFP4 E2M1/E1M2，并输出 E8M0 块缩放 |
| def mindiesd.indexed_gate_rms_norm_scale_shift_dynamic_mx_quant | 新增 | 索引门控残差 RMSNorm、索引 AdaLN 仿射与动态 MX 量化融合算子，量化输出支持 FP8 E4M3/E5M2 与 MXFP4 E2M1/E1M2，并输出 E8M0 块缩放 |
| def mindiesd.layernorm_scale_shift_indexed | 新增 | 参数表索引选择与 AdaLayerNorm 融合算子接口 |
| def mindiesd.group_norm_silu | 新增 | GroupNorm 与 SiLU 融合算子接口 |
| def mindiesd.norm_rope_concat | 新增 | LayerNorm/RMSNorm、RoPE 与 KV Concat 融合算子的 Python 接口，支持独立配置输入/输出布局 |
| def mindiesd.split_qkv_norm_rope_concat | 新增 | packed QKV 拆分、逐头 Q/K RMSNorm、RoPE 与拼接融合算子接口（Triton 实现） |
| def mindiesd.triton_split_qkv_norm_rope_concat | 新增 | `split_qkv_norm_rope_concat` 的 Triton 直调入口 |
| def mindiesd.validate_split_qkv_norm_rope_concat_inputs | 新增 | `split_qkv_norm_rope_concat` 的输入校验接口 |
| def mindiesd.qbmm_swiglu_mxquant | 新增 | 量化矩阵乘、SwiGLU 与动态 MX 量化融合算子接口 |
| def mindiesd.transpose_dynamic_quant | 新增 | 转置与动态量化融合算子接口 |
| def mindiesd.fir_resample1d | 新增 | FP32、共享 12-tap、2 倍上采样的 FIR 一维重采样接口，支持 Triton-Ascend 优化与 PyTorch 回退路径 |
| def mindiesd.is_fir_resample1d_supported | 新增 | 判断给定输入是否支持 FIR Resample1D Triton-Ascend 优化路径的能力查询接口 |
| def mindiesd.prepare_mxfp4_attention_metadata | 新增 | MXFP4 量化 Flash Attention 的元数据构造接口 |
| def mindiesd.layers.quant.block_quant.generate_hadamard_matrix | 新增 | 随机 Hadamard 矩阵生成接口 |
| def mindiesd.layers.quant.block_quant.apply_hadamard_weight | 新增 | Hadamard 矩阵乘接口 |
| torch.ops.mindiesd 新增算子 | 新增 | indexed_adaln、eagle_split_norm_rope_concat、eagle_indexed_gate_norm_modulate、eagle_quant_batch_matmul_swiglu、eagle_rms_norm_indexed_scale_shift、eagle_hadamard_quant、sigmoid_mul_dynamic_mx_quant、ada_relu2_block_estimate、rms_norm_indexed_scale_shift_dynamic_mx_quant、indexed_gate_rms_norm_scale_shift_dynamic_mx_quant、split_qkv_norm_rope_concat（含 no_v 和 out 变体）、transpose_dynamic_quant、mixed_precision_modulation |
| mindiesd.fused_ops 下的 Python 封装 | 新增 | `eagle_split_norm_rope_concat`、`eagle_indexed_gate_norm_modulate`、`eagle_quant_batch_matmul_swiglu`、`rms_norm_indexed_scale_shift`、`indexed_gate` |
| enum mindiesd.compilation.BackendMode | 新增 | 编译后端模式枚举 |
| class mindiesd.compilation.CompilationConfig | 修改 | 新增 `backend_mode`、`npugraph_ex_options`、`aclgraph_breakpoints`、`aclgraph_enable_patterns` 配置项 |
| mindiesd.compilation.CompilationConfig.fusion_patterns | 修改 | 新增 `enable_gelu_quant_fusion`、`gelu_quant_approximate`、`enable_rope_cast_fusion`、`enable_add_layer_norm` 字段 |
| torch.ops.mindiesd.eagle_quant_block_sparse_attention | 修改 | 扩展 4-bit Q/K/V 输入及指定设备上的 qmode1 LSE 输出，沿用 `softmax_lse_flag` |
| def mindiesd.attention_forward | 修改 | 默认关闭 Dynamo 追踪。可在导入前设置 `MINDIE_SD_ATTENTION_DYNAMO_DISABLE=0` 恢复追踪 |
| def mindiesd.quant_attention | 修改 | 新增 `rotation_mode`，用于在线 Hadamard 旋转，使用时须省略 `q_rot` 和 `k_rot`。MXFP4 路径新增 `qk_quant_fn`、`v_quant_fn`，用于替换 Q/K 和 V 的量化函数 |
| def mindiesd.sparse_attention | 修改 | 新增 `image_spans`、`image_sparsity`、`bsa_backend`、`exec_kernel`、`pre_rearranged` 参数 |
| def mindiesd.fused_moe | 修改 | 新增 `eplb_hook` 参数 |
| def mindiesd.layers.moe.moe | 修改 | 新增 `eplb_hook` 参数 |
| class mindiesd.layers.moe.MoEEplbHook / EplbWeightUpdate | 新增 | EPLB 前向 hook 与专家权重更新对象 |
| `from mindiesd.layers.moe.moe import resolve_dispatcher_class` | 修改 | 新增 `eplb` 参数，在 EP 下拒绝 EPLB 与静态 dispatcher 的组合 |
| class mindiesd.quantization.mode.QuantAlgorithm | 修改 | 新增 `MXFP4_FOUROVERSIX_DYNAMIC`、`W4A4_MXFP4_FOUROVERSIX_DYNAMIC` 枚举值 |
| def mindiesd.layers.residual_gate_add / qwen_residual_gate_add | 修改 | 实现调整为原生 `torch.addcmul`，沿用原有接口签名 |
| 测试入口脚本 | 删除 | 删除 `tests/run.py`、`tests/UT/run.py`、`tests/run_incremental.py`、`tests/run_incremental_test.sh`、`tests/run_test.sh` |

### 已解决的问题

| 编号 | 类别 | 问题描述 |
| :--- | :--- | :------- |
| 1 | 算子与编译 | 部分 CANN 版本将 `prof_common.h` 放置于 `pkg_inc/profiling/` 目录，导致编译 opapi 目标时报找不到头文件。 |
| 2 | 算子与编译 | 构建脚本在构建完成后主动收回目录与文件的写权限，普通用户在同一源码目录重复构建时因无法覆盖已有文件而失败。 |
| 3 | 稳定性与精度 | MXFP4 量化 Flash Attention 在物理序列长度与有效序列长度不一致时计算错误，BSND 布局下存在精度问题。 |
| 4 | 稳定性与精度 | 稠密 MXFP4 注意力在 FP16 下计算指数导致精度偏差，补齐的 KV 被计入 softmax 分母，且大分数值场景存在溢出。 |
| 5 | 稳定性与精度 | `norm_rope_concat` 的 RoPE 偏移表初始化缺少跨流水同步，在 Qwen-Image-2.1 接入时出现 Q/K 数值异常。 |
| 6 | 稳定性与精度 | Wan AdaLayerNorm 编译 pattern 误匹配 FP32/BF16 混合 dtype 计算图。 |
| 7 | 稳定性与精度 | AttentionCache 计算抛出异常后缓存未失效，后续命中路径复用陈旧结果。 |
| 8 | 稳定性与精度 | `ShareMemoryManager` 清理时未关闭 ZMQ socket，重复调用 `init_share_memory()` 导致 socket 泄漏。 |
| 9 | 兼容性 | FIA v2 自定义算子的元数据推断与 C++ 插件规则不一致，FP8 注意力路径在图模式下断图。 |
| 10 | 兼容性 | 部分 TorchNPU 环境包装了 `os.getenv`，导致 Dynamo 在读取环境变量时断图。 |
| 11 | 易用性 | EPLB worker 侧未配置认证密钥时抛出 `KeyError`，缺少与 scheduler 一致的密钥解析逻辑。 |
| 12 | 兼容性 | 非特权容器中的非 root 用户即使具备所需访问权限，也可能因插件属主或属组不同而无法加载插件。现在按实际访问权限判断。 |

### 遗留问题

| 编号 | 类别 | 问题描述 |
| :--- | :--- | :------- |
| 1 | 使用限制 | MiniMax-H3 的 Ref2VA 任务暂不支持 SLA 前缀 KV 保护，请保持 `protect_prefix_kv=false`。 |

## 升级影响

### 升级过程中对现行系统的影响

- 对业务的影响

  软件版本升级过程中会导致业务中断。

- 对网络通信的影响

  对网络通信无影响。

### 升级后对现行系统的影响

- 直接调用 MindIE SD 自带 ACLNN 接口的应用，需将 `aclnnQuantFlashAttn` 和 `aclnnQuantFlashAttnMetadata` 的两阶段接口统一换为带 `Eagle` 前缀的名称，包括 `aclnnEagleQuantFlashAttn`、`aclnnEagleQuantFlashAttnMetadata` 及对应的 `GetWorkspaceSize` 接口。
- 已使用 AttentionCache 或 DiTBlockCache 且模型注册了 forward pre-hook 或 forward hook 的应用，升级后缓存命中时也会执行这些 hook。如果业务代码在命中时手动补调同一 hook，请移除重复调用并核对输出。
- 已使用 `torch.compile(fullgraph=True)` 且图内调用 `mindiesd.attention_forward` 的应用，需要复核整图编译。3.3.0 默认关闭该接口的 Dynamo 追踪。若需在图内使用该接口，请在导入 `mindiesd` 前设置 `MINDIE_SD_ATTENTION_DYNAMO_DISABLE=0` 并在目标环境验证。
- 已使用 `MindieSDBackend` 编译的应用中，符合条件的 Residual Add 和 LayerNorm 会默认尝试融合。若需沿用 3.2.0 在该处的执行路径，请在编译前将 `CompilationConfig.fusion_patterns.enable_add_layer_norm` 设为 `False`。

## 病毒扫描结果及漏洞修补列表

### 病毒扫描结果

|防病毒软件名称|防病毒软件版本|扫描时间|扫描结果|
|---|---|---|---|
|QiAnXin|8.0.5.5260|2026-12-10 10:09:51|无病毒，无恶意|
|Kaspersky|12.0.0.6672|2026-12-10 10:09:51|无病毒，无恶意|
|Bitdefender|7.5.1.200224|2026-12-10 10:09:51|无病毒，无恶意|

### 漏洞修补列表

本版本无新增漏洞修补。

## 修订记录

| 文档版本 | 发布日期 | 修改说明 |
| -------- | -------- | -------- |
| 01 | 2026-12-15 | 第一次正式发布。 |

# Qwen-Image-Edit-2509：GEdit-Bench 分层样本评测

已完成 11 类任务的中英文样本。22 条输入、基线与 MindIE-SD 共 44 张图中，22/22 对 PNG 完全一致。
本轮只比较 Attention 接入。结果仅覆盖这些样本，不代表官方 1,212 条全量验收。

## 指标结果

| 语言 | Attention | SC | PQ | O |
| --- | --- | --- | --- | --- |
| 中文 | SDPA 基线 | 9.182 | 8.091 | 8.598 |
| 中文 | MindIE-SD | 9.182 | 8.182 | 8.642 |
| 英文 | SDPA 基线 | 9.000 | 8.273 | 8.609 |
| 英文 | MindIE-SD | 9.000 | 8.273 | 8.609 |

基线中综合分最低的样本为 tone_transfer / cn，SC=6、PQ=6、O=6.000。
这只说明该条样本的表现，不用于判断整类任务。

SC 表示语义一致性，PQ 表示图像质量。每例 O = sqrt(SC × PQ)，再按语言对 11 类等权平均。
每类每语言只有一个样本。本轮未估计置信区间，类别内表现和总体质量仍待全量评测。

原始评分中，相同 PNG 曾出现 PQ 相差 1 分。评分差异不作为模型质量提升证据。
后续完全相同的请求复用已保存响应。缓存次数和独立响应数见逐例记录，缓存复用不算独立复测。
本轮没有同配置多次重跑，也没有中间张量逐位对拍。因此 PNG 对照不等同于通用无损证明。
逐例耗时仅是单次读数。本轮不宣称稳定加速。

## 环境与固定版本

| 项目 | 本轮配置 |
| --- | --- |
| 系统 | openEuler 24.03 LTS-SP3，aarch64 |
| 硬件 | 单卡 Ascend 910B3，64 GB |
| CANN | 9.1.0 |
| Python / torch / torch_npu | 3.12.13 / 2.9.0 / 2.9.0 |
| diffusers / transformers | 0.36.0 / 4.57.6 |
| MindIE-SD commit | 44fbd543133ea8ced34b63c7579e78776c236108 |
| DiffSynth-Engine commit | a837164ab4546ff6134790cd2e6137a0479e9897 |
| GEdit-Bench 评分代码 commit | 4cca05dfcd6c32dc810d0b4db84c2bf0682a5aeb |
| 模型 | Qwen/Qwen-Image-Edit-2509 |
| 数据集 | stepfun-ai/GEdit-Bench，1,212 条：中文 606、英文 606 |
| 评分接口 / 快照 | DMXAPI / gpt-4.1-2025-04-14 |

模型 36 个文件通过 ModelScope SHA256 与大小校验。数据 9 个 Arrow 分片通过 Hugging Face SHA256 校验。
原始数据导出为 RGB PNG。相同 key 的来源图片已核对像素一致；这不表示所有指令共用同一图片。

## 样本与推理配置

按任务类别和语言分组，取各组原始数据顺序第一条。选择过程不读取评分。
22 条原始索引、指令、输入尺寸与 SHA256 均保存在 [sample22.json](sample22.json)。
11 类为背景、颜色、材质、动作、人物 PS、风格、添加主体、删除主体、替换主体、文字和色调。

两组使用相同来源图片、指令、40 步、seed 42、CFG 4.0 与单个空格的 negative prompt。
Transformer 和文本编码器使用 BF16；VAE 使用 FP32。两组均启用 VAE 分块，tile 256、stride 192。
输出沿用 DiffSynth 的来源宽高比规则，面积约 1024²；各例哈希对应实际生成图片。
基线使用 attn_type=sdpa，候选使用 attn_type=mindie。两组均关闭 torch.compile 和 USE_MINDIESD_FUSE。
本轮未使能缓存、量化、编译融合，也未测试多卡和 950。
候选每张成功调用 MindIE-SD Attention 4,800 次。记录和断言覆盖全部层及 CFG 两个分支。

## 评分与复核方法

评分使用上述固定 GEdit-Bench 提交的官方零样本提示词。
来源图和编辑图按原宽高比缩放至约 512²面积，再使用官方 JPEG/base64 编码。
SC 和 PQ 分别请求一次。每次返回的两个分数取最小值。
请求 max_tokens=1400，未设置 temperature。返回模型名、finish_reason 和 0～10 分范围均经过校验。
先保存付费原始响应，再解析分数。请求 SHA256 相同才复用缓存。
接口错误保存失败记录并退出；没有随机猜分和无限重试。

[逐例对照表](sample22-pairs.csv) 保留 SC、PQ、O 与 PNG 是否相同。
[完整记录](sample22.json) 保留配置、44 张输出哈希、调用次数、单次耗时，以及 88 条评分的原始正文与请求身份。
该样本引用的唯一响应共 48 个；记录的缓存复用共 40 次。
token 用量按样本引用的唯一响应去重，不表示平台实际费用，也不包含旧全量的额外请求。
背景修改的 8 份早期评分当时未记录请求指纹，导出值为 null，并标记 not_recorded。原始响应和图片身份仍保留；复核时重新构造请求核验，未补写历史字段。

## 关键配置示例

环境与模型准备沿用 `dev` 分支 DiffSynth-Engine 推理指南（`examples/diffsynth-engine/Qwen-Image&Qwen-Image-Edit.md`）。
本轮采用下列配置。image 和 instruction 取样本清单对应的来源图片与指令。
代码展示已运行的关键调用；复现时仍需按指南准备 engine 的导入和环境。

```python
config = QwenImagePipelineConfig(
    model_path=model_path, device="npu",
    model_dtype=torch.bfloat16, text_encoder_dtype=torch.bfloat16,
    vae_dtype=torch.float32,
    attn_type="sdpa",  # 候选改用 mindie。
    use_torch_compile=False,
)
engine = DiffSynthEngine.from_pretrained(config)
engine.pipeline.vae.enable_tiling(256, 256, 192, 192)
result = engine.generate(
    image=[image.convert("RGB")], prompt=instruction,
    negative_prompt=" ", true_cfg_scale=4.0, num_inference_steps=40,
    generator=torch.Generator(device="cpu").manual_seed(42),
)
engine.shutdown()
```

导入 DiffSynth-Engine 前设置 USE_MINDIESD_FUSE=false。不要套用指南的固定 1024×1024 参数；本轮使用默认的来源宽高比规则。

## 异常与限制

首次未分块的 VAE 编码发生显存不足，退出码 1。两组启用相同 VAE 分块后完成本轮生成。
本任务的 PTA 插件构建与导入通过，但全环境 pip check 退出码为 1。
DiffSynth 声明 torch>=2.10，本轮沿用仓库适配示例的 torch 2.9；CANN 工具包也存在依赖缺项。
本轮成功运行不表示解决了依赖声明问题。

此前全量生成在用户确认缩小范围后结束，退出码 143。全量评分曾因一次接口超时退出，退出码 1。
旧日志与产物保留；该失败条目不在本轮 22 条清单内，也未计入结果。
生成、评分和分析的样本阶段退出码均为 0。

本轮交付样本报告与原始评分。全量评测、稳定时延测量和其他优化组合仍待后续执行。Issue #280 保留为部分完成。

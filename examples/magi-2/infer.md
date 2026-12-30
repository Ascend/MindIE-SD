# MAGI-2 昇腾推理指南

在昇腾硬件上部署 [MAGI-2](https://huggingface.co/sand-ai/MAGI-2) 时，请根据硬件配置和推理框架选择对应的指南，按步骤准备模型权重、配置环境并启动服务。

| 推理框架 | 示例硬件 | 指南内容与进度 |
| --- | --- | --- |
| [vLLM-Omni](./infer_vllm.md) | 单机 8 卡（A5、A2/A3） | 提供 A5 和 A2/A3 两套容器配置、通用 BF16 启动命令、A5 量化配置及文本、首帧图像和参考视频输入示例 |
| [SGLang](./infer_sglang.md) | 单机 8 张 Ascend 950 | 提供 MXFP8 分层卸载、MXFP8 与 MXFP4 混合精度、MXFP8 全常驻三种启动配置及文本、首帧图像和多模态参考输入示例 |
| LightX2V | 待补充 | 指南将单独提交 |

## 部署前确认

- 如果使用 MAGI-2 Preview 权重，请参阅 [MAGI-2 Preview 推理指南](https://gitcode.com/Ascend/MindIE-SD/blob/a34c4ef4924b4d2c50f7b3316161ed4d4cc314a0/examples/magi-2/infer.md)。
- 如果使用表中示例以外的昇腾机型，请参阅 [MindIE SD 安装指南](../../docs/zh/installation.md)，核对驱动、CANN、`torch_npu` 和框架版本是否匹配。

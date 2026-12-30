# MAGI-2 Ascend Inference Guide

When deploying [MAGI-2](https://huggingface.co/sand-ai/MAGI-2) on Ascend hardware, select the guide that matches your hardware configuration and inference framework, then follow the steps to prepare the model weights, configure the environment, and start the service.

| Inference framework | Example hardware | Guide content and progress |
| --- | --- | --- |
| [vLLM-Omni](./infer_vllm_en.md) | Single node, 8 cards (A5, A2/A3) | Provides two container configurations for A5 and A2/A3, common BF16 startup commands, an A5 quantization configuration, and input examples for text, first-frame images, and reference videos |
| [SGLang](./infer_sglang_en.md) | Single node, 8 Ascend 950 cards | Provides three startup configurations (MXFP8 tiered offload, MXFP8 and MXFP4 mixed precision, and full-resident MXFP8) and input examples for text, first-frame images, and multimodal references |
| [LightX2V](./infer_lightx2v_en.md) | Single node, 8 cards (Atlas 850) | Provides the LightX2V source-code installation and 8-card inference service startup procedure, online W8A8 MXFP8 quantization and 80%-sparse EQBSA attention configuration, and text-to-audio/video request examples |

## Pre-Deployment Checklist

- If you use MAGI-2 Preview weights, refer to the [MAGI-2 Preview inference guide](https://gitcode.com/Ascend/MindIE-SD/blob/a34c4ef4924b4d2c50f7b3316161ed4d4cc314a0/examples/magi-2/infer.md).
- If you use an Ascend model other than the examples in the table, refer to the [MindIE SD installation guide](../../docs/en/installation.md) to verify that the driver, CANN, `torch_npu`, and framework versions match.

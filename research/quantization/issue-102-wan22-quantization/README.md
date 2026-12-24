# Issue 102 Wan2.2 量化样例归档说明

本目录将原关闭 PR `!610`（commit `803eb9e9f8`）中针对 Issue 102（模型接入 MindIE-SD 量化样例）的全部新增示例、量化描述、分析文档与单测以纯新增方式归档到 `experimental` 分支，不改动现有 `examples/wan/` 与核心源码。

## 目录内容

- `issue-102-wan22-api.md`：Wan2.2 量化接入分析与 Ascend 910B4 实测记录
- `quantization.md`、`quantization_example.py`、`ptq_export.py`：在线 W8A8 与离线 PTQ 导出/加载样例
- `quant_descriptions/`：量化描述配置样例与说明
- `pack_frames_for_vbench.py`、`wan22_config_smoke.py`：辅助脚本
- `tests/`：checkpoint、pipeline、PTQ 导出与量化示例测试（原提交位于 `tests/` 目录，现已调整为直接从当前归档目录加载被测模块与描述文件）

# Issue 130 HunyuanImage 3.0 融合分析与原型归档说明

本目录基于原关闭 PR `!618`（commit `43db9a3b45`），以纯新增方式向 `experimental` 分支归档 Issue 130（HunyuanImage 3.0 模型性能持续提升）的分析文档、真实层探针与 `rotated_half` RoPE pattern 原型，不改动核心代码。

## 归档文件

- `issue-130-hunyuanimage30-fusion.md`：真实 checkpoint 首层融合命中、数值一致性与运行边界分析
- `hunyuan_image3_real_layer_probe.py`：真实 transformer 层编译探针
- `patterns/hunyuan_rope_pattern.py`、`tests/test_hunyuan_rope_pattern.py`：HunyuanImage 3.0 RoPE pattern 与测试原型（含 BF16/FP32 用例；在未合入 PR `!618` 核心注册改动的 `experimental` 分支上，用例会给出依赖提示并跳过，探针的 `--disable hunyuan_rope` 同样需先合入 PR `!618`）

## 原 PR 核心改动索引（保留于 PR `!618` / `43db9a3b45`）

1. `mindiesd/compilation/compiliation_config.py`、`passes/__init__.py`、`patterns/__init__.py`：新增并提前注册 `enable_hunyuan_rope`（位于 `enable_wan_residual_gate` 之前）。
2. `mindiesd/compilation/patterns/minimax_h3_swiglu_pattern.py`：单 chunk 时规避 `IndexError`。
3. `examples/dummy_run/model/hunyuan_image3_model.py`：优先按 checkpoint `auto_map` 动态加载模型类。

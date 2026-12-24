# Issue 127 HunyuanVideo 1.5 融合分析与原型归档说明

本目录基于原关闭 PR `!617`（commit `dc125a3702`），以纯新增方式向 `experimental` 分支归档 Issue 127（HunyuanVideo 1.5 模型性能持续提升）的分析文档、真实 block 探针及新增融合 pattern/测试原型，不直接修改核心代码。

## 归档文件

- `issue-127-hunyuanvideo15-fusion.md`：融合覆盖审计、910B4 实测数据、本地产物盘点与第三方并行边界
- `hunyuanvideo_real_block_probe.py`：真实 block 融合稳态 A/B 探针
- `patterns/hunyuanvideo_rmsnorm_pattern.py`、`patterns/hunyuanvideo_qk_rope_pattern.py`：新增融合 pattern 原型
- `tests/`：对应 pattern 与配对 Q/K RoPE 算子单测原型

## 原 PR 核心改动索引（保留于 PR `!617` / `dc125a3702`）

1. `mindiesd/layers/rope.py`（+134/-1 行）：新增 `rotary_position_embedding_qk` 与 `can_use_qk_paired_operator` 封装。
2. `mindiesd/compilation/compiliation_config.py`、`passes/__init__.py`、`patterns/__init__.py`、`mindiesd/__init__.py`、`layers/__init__.py`、`residual_gate_add.py`：注册新算子与 pattern。
3. `tests/compilation/patterns/test_wan_rope_pattern.py`：修正 RoPE 探针张量形状以适配 `aclnnRotaryPositionEmbedding` tiling 约束。

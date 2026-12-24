# Issue 126 Qwen-Image 编译期融合分析归档说明

本目录基于原关闭 PR `!615`（commit `ecc2b1a92d`），以纯新增方式向 `experimental` 分支归档 Issue 126（Qwen-Image 系列模型性能持续提升）的分析报告与真实权重层探针，不直接修改核心代码以避免与上游同步冲突。

## 归档文件

- `issue-126-qwen-image-fusion.md`：Qwen-Image 真实权重图融合覆盖审计与 Ascend 910B4 实测结果
- `qwen_image_real_layer_probe.py`：截层真实权重编译融合命中统计探针
- `test_qwen_compile_patches.py`：编译期 patch 契约测试

## 原 PR 核心改动索引（保留于 PR `!615` / `ecc2b1a92d`）

1. `mindiesd/compilation/patterns/qwen_rope_pattern.py`：BF16 分支显式使用 `torch.ops.npu._npu_dtype_cast.default`，修复 `qwen_rope` 在真实图上命中 0 次的问题。
2. `examples/dummy_run/model/common/precision.py`：同步更新 `ROPE_PER_DEVICE` 中的 `functools.partial` 绑定。
3. `mindiesd/layers/adalayernorm.py`：对齐混合 dtype 输入下 `scale`/`shift`/`weight`/`bias` 的 dtype。
4. `examples/dummy_run/model/common/compile_patches.py`：兼容 Diffusers 0.35 位置编码签名。
5. `tests/compilation/patterns/test_qwen_rope_pattern.py`、`test_norm_out_adalayernorm_pattern.py`、`tests/layers/test_adalayernorm.py`：补充图级命中与数值断言。

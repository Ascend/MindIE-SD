# Issue 140 细粒度 CPU Offload 分析归档说明

本目录基于原关闭 PR `!616`（commit `e4f3534e8d`），以纯新增方式向 `experimental` 分支归档 Issue 140（`cpu_offload` 功能优化）的显存/延迟分析报告与 Wan2.1 基准脚本，不改动核心 `mindiesd/offload.py`。

## 归档文件

- `issue-140-fine-grained-cpu-offload.md`：细粒度 offload 单元设计、Pareto 前沿数据与边界结论
- `benchmark_wan_offload.py`：Wan2.1-T2V-1.3B 端到端显存与延迟对拍脚本

## 原 PR 核心改动索引（保留于 PR `!616` / `e4f3534e8d`）

1. `mindiesd/offload.py`（+100 行）：新增 `enable_fine_grained_offload(model, units, min_reserved_units_count=1)` 及注册期参数/buffer 元数据缓存。
2. `tests/test_offload.py`（+95/-1 行）：覆盖细粒度单元顺序校验、pinned 内存与分片 storage 用例（7 passed）。
3. `docs/zh/features/cpu_offload.md`、`docs/en/features/cpu_offload.md`：补充细粒度 offload 说明。

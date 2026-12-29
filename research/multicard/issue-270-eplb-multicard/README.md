# Issue 270 EPLB 多卡负载均衡组件验证归档说明

本目录基于原关闭 PR `!724`（commit `6389499f9b`），以纯新增方式向 `experimental` 分支归档 Issue 270（EPLB 多卡负载均衡测试）的双语报告、多卡测试脚本与 CPU 认证回归，不改动核心 `mindiesd/eplb/task_manager.py` 与 `docs/*/index.md`。

## 归档文件

- `zh/eplb_multicard.md`、`en/eplb_multicard.md`：2 卡 A2A/AG/EX 与 4 卡 A2A 验证说明与实测结果
- `README_multicard.md`、`multicard_support.py`、`run_multicard_eplb.py`：多卡 fixture 运行脚本与辅助模块
- `test_multicard_support.py`、`test_tensor_ipc_auth.py`：辅助逻辑与 CPU IPC 认证回归测试

## 原 PR 核心改动索引（保留于 PR `!724` / `6389499f9b`）

- `mindiesd/eplb/task_manager.py`（+23/-12 行）：修复独立 worker 读取 CPU tensor storage 时进程 `authkey` 不一致的问题（manager 连接成功后先同步进程 `authkey`，再获取 queue proxy）。

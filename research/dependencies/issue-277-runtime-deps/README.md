# Issue 277 运行依赖必要性审计与精简验证报告

本文档归档原关闭 PR `!704`（commit `aba5ede9e1`）对 MindIE-SD 运行及测试依赖的逐项审计结论与昇腾 910B3 验证记录。因 `dev` 分支后续已由其他开发者更新 `requirements.txt` 且本任务已按 PR `!704` 的贡献完成闭环，本次以纯新增文档形式归档到 `experimental` 分支，不修改现有 `requirements.txt`。

## 1. 建议精简项（原 PR `!704` 变更 diff）

```diff
--- a/requirements.txt
+++ b/requirements.txt
@@ -1,12 +1,8 @@
 torch==2.9.0
 torch_npu==2.9.0
-triton>=3.5.0
 triton-ascend==3.2.1
 einops
 numpy>=1.26.4
 safetensors
 strenum
-zmq
-decorator
-scipy
-attrs
+pyzmq
```

| 调整 | 依据 | 影响 |
| --- | --- | --- |
| 删除 `triton>=3.5.0` | `triton-ascend==3.2.1` 的包元数据已要求 `triton==3.5.0` | 保留实际 Triton 版本，不改变 Ascend 后端 |
| 删除 `attrs`、`scipy`、`decorator` 直接声明 | 源码无直接导入，三项均由 `triton-ascend` 依赖引入 | 仍安装这些包，不宣称减少安装体积 |
| `zmq` 换为 `pyzmq` | `mindiesd/share_memory.py` 使用 `zmq`，真实提供方为 `pyzmq`（原 `zmq==0.0.0` 仅为空转包） | 直接声明真实依赖，保持 `import zmq` 接口 |

## 2. 保留依赖核查清单

| 分类 | 依赖 | 使用依据与版本结论 |
| --- | --- | --- |
| 运行 | `torch==2.9.0`、`torch_npu==2.9.0` | 张量计算、NPU 执行与 C++ 插件使用；两者匹配，不单独放宽 |
| 运行 | `triton-ascend==3.2.1` | 稀疏注意力和 `triton_utils.py` 使用 CANN 扩展；保留已验证版本 |
| 运行 | `einops` | `sparse_flash_attn_rf_v2.py` 张量重排使用；保留 |
| 运行 | `numpy>=1.26.4` | `eplb/greedy_algorithm.py` 使用；当前 `triton-ascend` 固定为 1.26.4 |
| 运行 | `safetensors`、`strenum` | 量化权重加载、量化模式枚举使用；保留 |
| 测试 | `coverage>=7.6.10`、`pytest>=8.3.2` | 测试入口和覆盖率报告使用；保留 |
| 测试 | `timm>=0.9.12` | 测试参考实现使用；1.0.30 接口 smoke 通过，暂不收紧上界 |
| 测试 | `packaging` | 测试版本判断使用；保留 |
| 开发 | `pre-commit>=4.5.0` | `.pre-commit-config.yaml` 与贡献流程使用；保留 |

## 3. 边界说明与 910B3 验证摘要

- `setup.py` 的发行包元数据仍只声明 `torch` 与 `torch_npu`，不改变 Wheel 安装契约。
- 文档站点及各模型示例保持独立依赖文件，不合并至顶层 `requirements.txt`。
- `triton` 与 `triton-ascend` 的 RECORD 存在 69 个重叠路径；删除重复声明不改变该上游包装行为，也不单独卸载标准 Triton。
- 验证环境：openEuler 24.03 LTS-SP3（aarch64）、单卡 Ascend 910B3、CANN 9.1.0、GCC 12.3.1、Python 3.12.13、`torch 2.9.0+cpu`、`torch_npu 2.9.0`、`triton-ascend 3.2.1`、`pyzmq 27.2.0`、`timm 1.0.30`（源码基线 `44fbd54313`）。
- 验证结果：独立虚拟环境安装与 `pip check` 通过；`PTAExtensionOPS` 构建成功；`import mindiesd` 及 6 项依赖接口 smoke 通过；unittest 35 项通过；CPU pytest UT 187 项通过；Triton NPU 向量加法 4 组长度（1/1023/1024/1025）通过；改动文件 pre-commit 与 `git diff --check` 通过。
- 未覆盖范围：未执行全量算子精度、多卡、Ascend 950 或完整模型端到端回归。

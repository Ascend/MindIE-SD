# MoE 专家并行与 EPLB

由 `../SKILL.md` 在 EP 通信或专家分布造成等待的瓶颈已明确时加载。
域内分发见 `../../performance-optimization/references/moe-dispatch.md`。

## 核对 EP 与 EPLB 接线

| 检查项 | 需要的证据 |
| --- | --- |
| EP/TP 配置 | 各 rank 通信组、world size、local/global 专家数、权重分片和输入分片 |
| 专家路由 | top-k 范围、路由权重、token 重排/恢复、空专家与偏斜输入 |
| 实际 dispatcher | 解析后的 static/dynamic 类型、运行计数和真实通信路径 |
| EPLB 接线 | collector、scheduler、权重/索引映射版本、各 rank 一致性和更新时机 |
| EPLB 模式 | A2A/AG/EX 与真实通信匹配；AG scores 变换、EX max_move 和冗余专家配置 |
| 资源与异常 | 显存峰值、CPU offload 的 H2D 竞争、超时/进程退出与陈旧映射处理 |

先读仓内 `docs/zh/features/DyEPLB.md` 与 `mindiesd/eplb/` 的当前接口。
dispatcher 与 EPLB 分开核对。专家 token 数相近不代表各 rank 延迟相近。

## 单变量实验与验收

1. 固定权重、输入、种子、shape、步数、EP/TP 拓扑和 rank 口径，建立关闭 EPLB 的基线。
2. 覆盖均衡/偏斜输入、空专家和相邻 token 规模。单变量改变布局或 EPLB 配置。
3. 逐层/逐步记录各专家 token 数、最大 rank 延迟、分发/合并通信、权重迁移与更新次数。
   检查 scheduler 决策已生效，权重与索引映射在各 rank 保持一致。
4. 对照更新前后输出。按 `../../accuracy-gate/SKILL.md` 判一致性，
   按 `../../perf-gate/SKILL.md` 比完整请求墙钟；把更新与迁移开销计入候选。
   负载更均匀本身不证明加速；收益不足时保留原配置与否决证据。
5. 先读 `tests/layers/moe/` 与 `tests/eplb/` 的依赖和分布式启动方式。
   多卡结论使用已分配卡组与各 rank 日志，单卡/CPU 结果只说明相应契约。

## 维护与更新

通信模式、专家映射、EPLB 接口或拓扑变化时更新本文件、域内分发参考与触发用例。
复核方法：重查真实 dispatcher、映射版本与固定拓扑对照；更换卡组或模型后重测。

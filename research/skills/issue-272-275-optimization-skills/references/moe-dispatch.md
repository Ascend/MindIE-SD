# MoE 瓶颈的域内分发

由 `../SKILL.md` 在收到专家路由、EP 或 EPLB 的实测锚点时加载。
MoE 指混合专家；EP 把专家分布到设备；EPLB 调整专家布局以平衡负载。
MoE 属于 DiT 优化场景，沿用既有瓶颈标签与模块，不新增模型优化入口。

## 核对输入与分发

1. 核对环境可用、模型已跑通、有同口径基线。缺项退回模型优化编排层的 S0。
2. 核对模型配置与真实前向中的专家数、top-k、router、共享专家和专家 MLP。
   两套 denoiser 或普通条件分支本身不证明 token 路由 MoE；不据此启用 EPLB。
3. 锚点应附逐层/逐步的专家 token 数、各 rank 耗时与通信记录。
   只有“负载不均”的描述时，退回 `../../model-auto-optimization/SKILL.md` 定位并产出标签。
4. 按已确认标签分发，不凭 token 偏斜重新判定瓶颈：

| 已确认瓶颈 | 承接模块 | 随行证据与约束 |
| --- | --- | --- |
| `DiT-计算受限`，路由/重排或专家计算领先 | `../../dit-perf-opt/SKILL.md` | shape、dtype、调用链、专家 token 分布与实际 kernel |
| `DiT-通信受限`，EP 分发/合并通信或专家分布引入等待 | `../../dit-parallel-opt/SKILL.md` | EP/TP 组、各 rank 负载与延迟、通信量、候选更新开销 |

计算与通信都有问题时，保留两份锚点并分别交给对应模块；单变量收敛后再验组合。
dispatcher=dynamic 不等同于 EPLB 开启；开关、日志字符串和负载均匀都不证明端到端收益。
框架侧接线缺失交 `../../framework-integration/SKILL.md`；本仓代码修改交 `../../dev-workflow/SKILL.md`。

## 回流与验收

模块返回实际路径、固定拓扑的同窗对照、输出一致性、逐专家负载和最大 rank 延迟。
EPLB 另返回 collector/scheduler/映射更新证据、更新次数、权重迁移与通信开销。
准确性由 `../../accuracy-gate/SKILL.md` 判定；收益由 `../../perf-gate/SKILL.md` 判定。
单卡/CPU 检查只覆盖相应契约；EP/EPLB 多卡结论需要固定拓扑的多卡实测。

## 维护与更新

专家接口、dispatcher、EPLB 或模块职责变化时，同步本文件、两侧模块参考与触发用例。
复核方法：用当前模型配置、真实调用和同拓扑锚点重新分发；原标签与实测不符即退回编排层。

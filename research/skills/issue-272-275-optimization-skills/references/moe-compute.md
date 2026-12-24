# MoE 路由与专家计算

由 `../SKILL.md` 在已确认 `DiT-计算受限` 且热点位于 MoE 子图时加载。
域内分发见 `../../performance-optimization/references/moe-dispatch.md`。

## 核对真实计算路径

1. 保存专家数、top-k、共享专家、输入 shape/dtype、路由权重归一化和专家输出恢复顺序。
2. 从真实调用链与 kernel 记录区分 router、token 重排、专家 MLP、合并与设备搬运。
   保存专家 token 数与调用数，确认热点来自哪一段。
3. 接入前读取仓内 `docs/zh/features/fused_moe.md` 与 `mindiesd/layers/moe/` 的当前接口。
   核对框架版本与实际分支，不把 `use_fused_op=True` 当作融合已经执行的证据。
4. 按模块既有选档闭环选择已有实现；缺框架接线交 `../../framework-integration/SKILL.md`。
   新增 pattern/算子交开发流程，先给 kernel 序列变化和输出对照，再测完整请求。

## 对照与边界

- 固定权重、prompt/seed、步数、EP/TP 拓扑与精度，覆盖均衡/偏斜 token 分布、空专家、
  相邻 token 规模和 top-k 边界。检查 token 恢复顺序、共享专家合并与路由权重。
- 若热点变成 EP 通信或跨 rank 等待，回报新锚点，由编排层复核标签，再分发并行模块。
  不在计算模块内实施专家布局或 EPLB 策略。
- 先读 `tests/layers/moe/` 的依赖与启动方式；单卡/CPU 结果不覆盖多卡通信。
  输出判据引用 `../../accuracy-gate/SKILL.md`；性能引用 `../../perf-gate/SKILL.md`。

## 维护与更新

路由/融合接口、框架支持或专家 kernel 变化时更新本文件与模块触发用例。
复核方法：重查真实调用与 kernel 序列；实现退回原分支、shape 或 dtype 改变时重做对照。

# 音频、视频与联合解码

由 `../SKILL.md` 在音频/视频 VAE 或联合输出的解码瓶颈已确认时加载。
执行沿用本技能的独立性审计、切分与交换预算，不另建音视频优化入口。

## 冻结输入与计时边界

1. 核对模型/框架 commit、权重、真实 runner、解码器、dtype 与 latent。
   按 `../../env-install/SKILL.md` 检查 runner 的依赖，不从模型名推定支持状态。
   Stable Audio Open 的适配入口查 `docs/zh/features/supported_matrix.md`；
   MiniMax-H3 的真实入口查 `examples/minimax-h3/infer.md`。
2. 音频固定采样率、声道布局、时长、latent 长度与 hop/上采样比例。
   视频固定分辨率、帧数、帧率与时间轴。联合输出还固定起点和音视频时长差。
3. 分开记录视频 VAE、音频 VAE、设备搬运、重采样、编码封装和交付耗时。
   并行解码时记录重叠区间和等待关系；两段耗时不直接相加为完整请求耗时。
   S6 条件只引用 `../../model-auto-optimization/references/bottleneck-labels.md`。
4. 编码封装、落盘或交付领先时回报锚点，交 `../../host-opt/SKILL.md`；
   DiT 领先时退回编排层，不把“音视频慢”直接等同于 VAE 慢。

## 切分与实现检查

- 音频时间轴先审计卷积感受野、stride、padding、全局统计、attention 与递归状态。
  切点对齐 latent/sample 映射，计算 halo 与最短片长；尾片、短音频和跨片状态单独检查。
  未证明边界等价时，不沿用另一模型的 MINLEN、补零方式或片数。
- 视频沿用本技能的时间/空间独立性审计。图像输入不改变视频输出的时序契约。
- 先尝试无损计算与切分路径，再考虑换解码权重或降低精度。
  框架接线交 `../../framework-integration/SKILL.md`；新增本仓实现交开发流程。
- 音视频并行执行时，同时检查设备显存峰值、计算/通信竞争和同步开销。
  音频局部加速后，必须重新测视频解码与完整请求，确认关键路径确实缩短。

## 验收与交付

先用同一 latent 对拍整段/分片，保存首个差异、片边界和输出长度。
音频波形验收加载 `../../accuracy-gate/references/audio-quality-gate.md`；
视频与联合输出加载 `../../accuracy-gate/references/output-quality-contracts.md`。
视频帧健康脚本不适用于音频；音频数值相同也不代替感知音质检查。

联合输出分别验音频元数据/波形/音质、视频帧/时序/任务质量和同步误差。
有损替换保留原生解码器真值与 off-identity 对照。
性能按 `../../perf-gate/SKILL.md` 做同窗 A/B，交付阶段账、重叠关系、
边界用例、实际路径、完整请求结果及质量证据；缺失的门标注未验收。

## 维护与更新

runner、解码结构、采样率/帧率契约、切分或依赖变化时，更新本文件和 VAE 触发用例。
复核方法：固定当前真实 latent 重做边界对照与阶段账；旧片长条件或关键路径变化时重测。

# 输出质量契约

由 `../SKILL.md` 在冻结 baseline 或最终产物验收时按需加载。
图像、视频与音频采用统一模型优化阶段；本文件只补充输入与质量验收差异。
性能瓶颈的定位、路由与实施仍归编排层及对应优化模块。

## 共同基线

固定模型/框架 commit、真实权重、runner、提示词、条件输入、种子、步数、dtype 和 scheduler。
先做同配置重复运行，再做候选对照。空权重只检查结构，不作质量证据。
核对真实输出类型和入口：HunyuanImage 是图像入口，HunyuanVideo 需核对真实视频 runner；
输入图像的图生视频仍须验视频时序。每个产物登记路径、SHA-256、元数据与生成命令。

## 图像生成与编辑

固定分辨率与预处理。编辑任务额外冻结输入图像哈希、mask、参考图和编辑强度。
分别验编辑目标完成度与非编辑区域保真；全图平均 SSIM 不替代这两项。
有损项沿用 `quality-gate.md` 的定量、视觉与 off-identity 判据。
在仓库根目录运行，阈值来自当前任务基线：

```bash
python evals/scripts/quality_compare.py \
  --baseline "$BASELINE_IMAGES" --config "$CANDIDATE_IMAGES" \
  --metric ssim --metric psnr --threshold "ssim=$SSIM_MIN" --output "$RUN_DIR/image-quality.json"
```

## 视频质量

固定输入、种子、分辨率、帧数、帧率、时长和步数。使用 VBench 时固定 commit、依赖/
评估权重、prompt 套件、维度与聚合方法；先核对所选版本 CLI，不虚构仓内统一入口。
替代回归路径同时覆盖以下四项，其分数不宣称与 VBench 等同：

| 项目 | 执行与证据 |
| --- | --- |
| 输出契约 | ffprobe 核对编码、宽高、帧率、实际帧数与时长 |
| 对齐帧定量 | 同参数提取全部帧，核对数量/索引后运行 quality_compare |
| 时序质量 | 对照完整视频，记录闪烁、动作连贯、身份漂移与 tile 边界的帧区间和判卷人 |
| 任务质量 | 对照提示词、条件输入、动作和参考约束，保留 off-identity 结果 |

以下命令从仓库根目录执行；帧目录每次新建，防止旧帧混入：

```bash
ffprobe -v error -count_frames -show_streams -show_format -of json "$BASELINE_VIDEO" > "$RUN_DIR/base-meta.json"
ffprobe -v error -count_frames -show_streams -show_format -of json "$CANDIDATE_VIDEO" > "$RUN_DIR/candidate-meta.json"
mkdir "$RUN_DIR/base-frames" "$RUN_DIR/candidate-frames"
ffmpeg -nostdin -i "$BASELINE_VIDEO" -vsync 0 "$RUN_DIR/base-frames/%06d.png"
ffmpeg -nostdin -i "$CANDIDATE_VIDEO" -vsync 0 "$RUN_DIR/candidate-frames/%06d.png"
python evals/scripts/quality_compare.py \
  --baseline "$RUN_DIR/base-frames" --config "$RUN_DIR/candidate-frames" \
  --metric ssim --metric psnr --threshold "ssim=$SSIM_MIN" --output "$RUN_DIR/video-quality.json"
```

元数据不符先修复契约。帧级 SSIM 只判数值相似；缺时序或任务检查时，整体质量保持未验收。

## 音频与联合输出

音频固定时长、采样率、声道布局与左右声道顺序。读取依赖、波形工具与感知音质判据见
`audio-quality-gate.md`。波形门、感知门分开记录。
联合输出同时验音频与视频，再检查音视频起点、时长差与同步误差；同步阈值由任务事先冻结。
一侧通过不代表联合输出通过，缺任一必需质量证据时记录未验收。

## 维护与更新

输出格式、编辑条件、评估工具或同步契约变化时，更新本文件与质量门触发用例。
复核方法：按当前真实 runner 重验元数据与对齐关系；更换模型/分辨率/步数后重新校准阈值。

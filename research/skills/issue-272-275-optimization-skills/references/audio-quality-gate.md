# 音频质量与波形回归门

由 `../SKILL.md`（原 PR `!703` 历史路径）在音频验收时加载。联合输出契约见 `output-quality-contracts.md`；
解码优化见本归档同级 `audio-video-decode.md`（原 PR 历史路径 `../../vae-opt/references/audio-video-decode.md`）。

## 三种比较口径

`research/skills/issue-272-275-optimization-skills/scripts/audio_compare.py` 从仓库根目录运行。依赖 `numpy`、`soundfile` 和 libsndfile。
工具读取解码后的 float64 样本，保持原始采样率、声道和长度，不自动重采样或对齐。

| mode | 判据 | 适用范围 |
| --- | --- | --- |
| bytes | SHA-256 与文件字节数一致 | 整个导出文件保持不变，包含头信息 |
| samples | 解码后逐元素数值相同 | 波形样本一致；不证明编码字节或原始浮点 bit pattern 一致 |
| numeric | 最大绝对误差不超过显式 `--max-abs` | 允许样本误差；门限需给理由，波形单位为归一化幅值 |

所有模式先检查非空、有限值、采样率、帧数与声道。元数据不符判失败。
采样率与帧数决定时长。声道顺序、提示词和 seed 由任务契约额外核对。
工具不支持感知对齐、不度量声道语义；先检查真实输入对应关系。

执行前检查 NumPy、SoundFile 与可加载的 libsndfile；音视频封装另检查 FFmpeg。
模型运行依赖按真实 runner 的 requirements 核对，不用波形工具依赖代替模型环境。

```bash
python -c 'import numpy, soundfile; print(numpy.__version__, soundfile.__version__, soundfile.__libsndfile_version__)'
ffmpeg -version
ffprobe -version
```

```bash
python research/skills/issue-272-275-optimization-skills/scripts/audio_compare.py \
  --baseline "$BASELINE_WAV" --candidate "$CANDIDATE_WAV" \
  --mode numeric --max-abs "$AUDIO_MAX_ABS" --output "$RUN_DIR/audio-waveform.json"
```

（历史路径：原 PR `!703` 中位于 `.agents/skills/accuracy-gate/scripts/audio_compare.py`。）

退出码：0=波形门通过，1=比较失败，2=输入/参数/读写错误。
JSON 保存两端元数据与 SHA-256、峰值/RMS、静音/削波比例、最大绝对误差/RMSE、判据和原因。
`perceptual_quality=not_evaluated` 始终表示未评估感知音质。
相同静音也可能通过一致性门，健康统计需与任务要求单独核对。
削波比例统计满幅候选：整数 PCM 按 subtype 的正向满幅值计数，负向为 -1；
浮点按 ±1 计数。它不证明实际削波或感知质量，压缩编码需另用适配指标。
报告路径与音频输入同文件时退出 2，包括符号链接与硬链接。

## 有损质量验收

1. 冻结同配置真实权重 baseline，先证明重复运行契约，再做方案对照。
2. 检查输出健康度、任务内容和感知质量。语音记录识别内容、可懂度与噪声；
   音乐/音效记录音色、节奏结构和提示词一致性。听测保存样本、判卷人及判定。
3. 需要外部指标时，声明适用任务并固定实现/评估权重/数据集。
   FAD 等分布指标需匹配样本集合，单个波形 RMSE 不替代音质评价。
4. 关闭特性做 off-identity，核对差异来自候选。联合输出另验视频质量和音视频同步。
5. 报表分别填写波形门与感知门。缺听测或任务指标时，整体音频质量保持未验收。

性能结论由 `../../perf-gate/SKILL.md` 验收；波形工具不测模型速度。

## 维护与更新

音频格式、读取依赖或比较口径变化时，从仓库根目录重跑本归档单测
`research/skills/issue-272-275-optimization-skills/tests/test_audio_compare.py`（支持标准库 `unittest` 与 `pytest`）：

```bash
python -m pip install numpy soundfile
python -m unittest discover -s research/skills/issue-272-275-optimization-skills/tests -p test_audio_compare.py
python -m pytest research/skills/issue-272-275-optimization-skills/tests/test_audio_compare.py -q
```

历史测试入口（仅适用于原 PR `!703` 的 `.agents/` 与 `tests/agent_skills/` 布局，不适用于本隔离归档）：
`python tests/run.py --precision_test test_audio_compare` 与 `python -m pytest tests/agent_skills/test_audio_compare.py -q`。

标准测试环境的 SoundFile 依赖在 `requirements-test.txt` 声明。
验收流程变化时，同步 `output-quality-contracts.md` 与 VAE 解码参考，
并重测精度验收和 VAE 的音频/联合输出探针。门限与具体模型结果保存在任务产物中。

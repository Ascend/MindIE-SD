# Issues 272–275 图像/视频/音频/MoE 优化 Skill 扩展归档说明

本目录基于原关闭 PR `!703`（commit `467237b947`），以纯新增方式向 `experimental` 分支归档 Issue 272（图像优化）、Issue 273（视频优化）、Issue 274（音频优化）与 Issue 275（MoE 优化）经维护者架构评审统一重构后的全部专项参考文档、音频波形比较脚本与单元测试，不改动现有 `.agents/` 入口与 `requirements-test.txt`。

## 任务覆盖与归档文件

| 关联任务 | 归档交付物 | 说明 |
| --- | --- | --- |
| Issue 272（图像优化） | `references/output-quality-contracts.md` | 图像编辑保真与输出质量门契约 |
| Issue 273（视频优化） | `references/output-quality-contracts.md`、`references/audio-video-decode.md` | 视频时序质量门与视频解码优化边界 |
| Issue 274（音频优化） | `references/audio-quality-gate.md`、`references/audio-video-decode.md`、`scripts/audio_compare.py`、`tests/test_audio_compare.py` | 音频与音视频同步质量门、CPU 波形比较 CLI 与单测 |
| Issue 275（MoE 优化） | `references/moe-dispatch.md`、`references/moe-compute.md`、`references/moe-ep-eplb.md` | 按实测瓶颈分发 MoE 计算（`dit-perf-opt`）与 EP/EPLB 并行（`dit-parallel-opt`） |

## 音频比较与单测命令（当前归档路径）

以下命令从仓库根目录直接执行，指向本归档目录中的音频波形比较脚本与单元测试：

```bash
python research/skills/issue-272-275-optimization-skills/scripts/audio_compare.py \
  --baseline "$BASELINE_WAV" --candidate "$CANDIDATE_WAV" \
  --mode numeric --max-abs "$AUDIO_MAX_ABS" --output "$RUN_DIR/audio-waveform.json"
python -m unittest discover -s research/skills/issue-272-275-optimization-skills/tests -p test_audio_compare.py
python -m pytest research/skills/issue-272-275-optimization-skills/tests/test_audio_compare.py -q
```

历史路径说明：原 PR `!703` 中的 `.agents/skills/accuracy-gate/scripts/audio_compare.py`、`tests/agent_skills/test_audio_compare.py` 以及 `python tests/run.py --precision_test test_audio_compare` 仅适用于原 PR 分支布局，不属于本隔离归档目录。

## 原 PR Skill 入口与评估用例改动索引（保留于 PR `!703` / `467237b947`）

- `.agents/README.md`、`model-auto-optimization`（`SKILL.md`、`workflows/optimization-flow.md`、`evals.json`）：保持总入口泛化描述，沿阶段流程推进，不重复维护按模态拆分的四份领域工作流。
- `performance-optimization`（`SKILL.md`、`references/dispatch-table.md`、`evals.json`）：按瓶颈路由 MoE 计算与 EP/EPLB。
- `dit-perf-opt`、`dit-parallel-opt`、`vae-opt`、`accuracy-gate`（各自 `SKILL.md` 与 `evals.json`）：同步场景覆盖与 171 条评估用例。
- `requirements-test.txt`：原 PR 补充测试依赖声明。

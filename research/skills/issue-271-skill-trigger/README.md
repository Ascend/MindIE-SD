# Issue 271 Skill 触发功能盲测归档说明

本目录基于原关闭 PR `!741`（commit `69fe6a5217`），以纯新增方式向 `experimental` 分支归档 Issue 271（测试 SD 的 Skill 触发功能）的 56 条盲测路由矩阵、打包/评分工具与命令行回归测试，不改动 `.pre-commit-config.yaml` 与现有 `.agents/` 文件。

## 归档文件

- `evals/README.md`：盲测冻结协议与结果格式说明
- `evals/trigger-routing.json`：覆盖 24 个技能的 56 条路由矩阵（44 条正向、12 条负向）
- `scripts/run_trigger_evals.py`：零依赖盲测打包、评分与自测工具
- `tests/test_trigger_evals.py`：10 项标准库 `unittest` 命令行契约回归

## 复现与验证命令

以下四条命令从仓库根目录直接执行，面向本归档目录 `research/skills/issue-271-skill-trigger/`；其中打包与评分均显式指定归档用例矩阵：

```shell
python research/skills/issue-271-skill-trigger/scripts/run_trigger_evals.py --cases research/skills/issue-271-skill-trigger/evals/trigger-routing.json --pack --out /tmp/trigger-pack.json
python research/skills/issue-271-skill-trigger/scripts/run_trigger_evals.py --cases research/skills/issue-271-skill-trigger/evals/trigger-routing.json --check --results /tmp/trigger-results.json --out /tmp/trigger-score.json
python research/skills/issue-271-skill-trigger/scripts/run_trigger_evals.py --selftest
python -m unittest discover -s research/skills/issue-271-skill-trigger/tests -p test_trigger_evals.py
```

说明：原 PR `!741` 曾将测试接入 `.pre-commit-config.yaml` 的 `trigger-evals-selftest` 提交钩子；本归档保持隔离，不启用历史提交钩子，需按上述命令独立执行。

## 独立盲测摘要（原 PR `!741`）

- 正向首选技能匹配：44/44（100%），覆盖全部 24 个技能；负向误触发：0/12（0%）。
- 边界说明：属于基于技能描述的路由代理评测，不替代真实客户端自动发现或模型推理效果结论。

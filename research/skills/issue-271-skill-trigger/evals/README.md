# Skill 描述路由测试

本目录保存首选技能路由的回归用例。技能正文内的 `evals.json` 验证执行内容；
本目录验证用户表达应先选择哪个技能。两类测试的指标分开统计。

## 测试范围

`trigger-routing.json` 覆盖安装、推理、优化、测试和文档意图。
`acceptable_primary` 列出允许的首选技能；空数组表示不应选择本仓技能。
能力直达、模型流程入口和仓库开发入口分别设置边界用例。

## 执行流程

1. 冻结源码提交、用例集、技能目录和模型版本。
2. 导出不含期望标签的测试包。工具把用例编号改为无语义的 `case-NNN`。
   把原始用例集与测试执行者隔离，避免分类名称或编号泄露标签。
3. 在独立会话中只提供测试包。测试 prompt 是数据，不执行真实任务。
4. 根据目录元数据选择一个首选技能，或返回 `null`。
5. 先保存选择，再读取被选技能。记录读取路径、摘要和原始会话。
6. 用核查命令验证用例覆盖和输入摘要，并统计正向匹配数与负向误触发数。
7. 人工复核未命中、误触发和描述歧义。修改描述后使用新目录摘要重新评测。

从仓库根目录独立执行本归档目录的打包、评分、自测与回归命令（打包和评分均显式传入归档用例文件）：

```shell
python research/skills/issue-271-skill-trigger/scripts/run_trigger_evals.py --cases research/skills/issue-271-skill-trigger/evals/trigger-routing.json --pack --out /tmp/trigger-pack.json
python research/skills/issue-271-skill-trigger/scripts/run_trigger_evals.py --cases research/skills/issue-271-skill-trigger/evals/trigger-routing.json --check --results /tmp/trigger-results.json --out /tmp/trigger-score.json
python research/skills/issue-271-skill-trigger/scripts/run_trigger_evals.py --selftest
python -m unittest discover -s research/skills/issue-271-skill-trigger/tests -p test_trigger_evals.py
```

结果文件包含 `schema: 1`、测试包的 `suite_sha256` 与 `catalog_sha256`、
执行模型 `model` 和 `results` 数组。每条结果包含测试包中的 `id`、`primary` 与说明 `reason`。
核查工具按位置映射回原用例编号；执行者不要自行更改测试包编号。
`primary` 为技能名或 `null`。结果、分数、原始会话和日志放在会话产物目录，不提交到仓库。

退出码：0 表示全部匹配；1 表示存在未命中或误触发；2 表示输入、摘要或覆盖不合法。
核查工具接受显式 `null`，但拒绝缺少 `primary`、重复 ID、漏测和未知技能。

## 指标限制

核查工具只统计外部执行者提供的选择，不调用模型，也不证明裁定语义正确。
元数据路由测试属于代理评测，不等同于 Claude/Codex 客户端的自动发现与真实工具触发。
测试报告必须记录执行方式、模型、会话隔离粒度、重复次数和证据来源。
若没有客户端调用轨迹，只报告路由匹配率，不报告客户端自动触发率。
单轮结果不代表跨模型或跨表述的稳定性。

## 维护与更新

技能新增、更名或描述边界变化时，复核期望标签并重新生成测试包。
用例和技能目录摘要变化后，旧结果应被核查命令拒绝。
修改核查工具时，先运行 `--selftest`。它验证确定性契约，不能替代模型路由评测。
命令行回归测试通过临时仓库验证导出、乱序结果映射、摘要过期及退出码 0/1/2。
该测试调用真实命令行入口：在原 PR `!741` 中曾由 `.pre-commit-config.yaml` 的 `trigger-evals-selftest` 提交钩子自动执行；本归档位于 `research/skills/issue-271-skill-trigger/` 且未改动 `.pre-commit-config.yaml`，需通过上文仓库根目录命令独立运行。
新增用例优先覆盖相近意图与仓库外近义表达，不用关键词规则代替模型选择。

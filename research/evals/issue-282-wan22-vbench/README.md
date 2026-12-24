# Issue #282：Wan2.2 的 VBench 评测基线

本目录是 [issue #282](https://gitcode.com/Ascend/MindIE-SD/issues/282) 的交付物：
**在昇腾 910B 上用 Wan2.2 生成视频并跑 VBench 评测**，记录视频质量指标、性能数据、
显存占用与异常问题，并给出可复现命令。

| 脚本 | 阶段 | 作用 |
|---|---|---|
| `scripts/run_vbench_baseline.sh` | 生成 | 本机 Wan2.2 T2V 生成 4 条视频，落 `results.jsonl` 与 `npz/` |
| `scripts/run_vbench_eval.sh` | 评测 | 打包 mp4，跑 VBench 0.1.5 的 10 个维度 |
| `scripts/gen_wan22_videos.py` | — | 生成阶段实现（逐视频计时、峰值显存、model_calls） |
| `scripts/pack_videos.py` | — | `npz/` → mp4，写 `videos_manifest.json` / `prompts.json` |
| `scripts/run_vbench_eval.py` | — | 绕过官方 CLI 直调 `vbench.VBench`，把 device 传成 `cpu` |
| `compat/decord.py` | — | aarch64 无 `decord` wheel，用 OpenCV 顶替的解码层兼容实现 |

## 环境

| 项 | 值 |
|---|---|
| 操作系统 | Ubuntu 22.04 aarch64 |
| 昇腾硬件 | Ascend 910B4（物理 Device 4 → 逻辑 `npu:0`），HBM 32768 MB |
| cgroup 内存上限 | 34359738368 B（32 GiB） |
| 驱动 / CANN | driver `26.0.rc1`（ascendhal `7.35.23`）/ CANN 9.1.0 |
| 生成环境 | `/workspace/MindIE/.venv311`，Python 3.11.0rc1，torch 2.9.0+cpu，torch_npu 2.9.0 |
| 评测环境 | `/workspace/MindIE/.local/vbench-env`，Python 3.11.0rc1，torch 2.5.1（CPU） |
| VBench | vbench 0.1.5，numpy 1.26.4，transformers 4.33.2，openai-clip 1.0.1，pyiqa 0.1.10，opencv-python 5.0.0.93 |
| MindIE-SD | `ff8eb69`（`feat/issue-282-vbench` 基线） |

## 模型与配置

| 项 | 值 |
|---|---|
| 模型 | `Wan-AI/Wan2.2-T2V-A14B-Diffusers` |
| 权重快照 | `/workspace/modelscope-cache/models/Wan-AI--Wan2.2-T2V-A14B-Diffusers/snapshots/master` |
| `model_index.json` sha256 | `9787428872b458feb75008857091964da11cd37a606dbd89eb0c8a4939c7c798` |
| 分辨率 / 帧数 / fps | 256 × 256 / 17 / 8 |
| 步数 / guidance / dtype | 8 / 1.0 / bfloat16 |
| 设备 | `npu:0` |
| offload | `accelerate.disk_offload`（逐组件，`offload_buffers=True`），目录 `.local/offload/vbench-<rand>` |
| pipeline 构建耗时 | 330.12 s |

四个 prompt 与 seed 写在 `scripts/prompts_baseline.json`（seed 282–285）。

## 生成结果（4/4 全部成功）

| 视频 | prompt | seed | 生成耗时 (s) | peak_allocated (MiB) | peak_reserved (MiB) |
|---|---|---|---|---|---|
| `p1_red_kite` | a red kite over a mountain lake | 282 | 218.68 | 2010.01 | 2028.00 |
| `p2_corgi_beach` | a corgi running along a sandy beach at sunset | 283 | 208.16 | 2010.95 | 3266.00 |
| `p3_clouds_city` | a timelapse of clouds drifting over a city skyline | 284 | 175.78 | 2010.95 | 3222.00 |
| `p4_panda_bamboo` | a panda chewing bamboo in a bamboo forest | 285 | 178.50 | 2010.95 | 3142.00 |

- 输出形状均为 `[17, 256, 256, 3]`（THWC），像素值在 `[0, 1]`；
- `model_calls` 四条一致：`text_encoder` 1 次、`transformer` 3 次、`transformer_2` 5 次；
- 计时为**单次前向的端到端墙钟时间**（含 text encoder、两个 transformer 与 VAE 解码），
  不含 pipeline 构建的 330.12 s；四条**未做预热**，因此这是冷启动口径；
- `peak_reserved` 是分组件 disk-offload 之后的**驻留峰值**，**不是全模型常驻显存**。

## VBench 指标

`mode=custom_input`、`device=cpu`、`local=True`（只读离线缓存权重）、
`imaging_quality_preprocessing_mode=longer`；4 条视频合计用时 **5965.4 s**。

| 维度 | 均值 | 逐视频（p1 / p2 / p3 / p4） |
|---|---|---|
| subject_consistency | **0.8984** | 0.8098 / 0.9279 / 0.9323 / 0.9234 |
| background_consistency | **0.9220** | 0.8736 / 0.9270 / 0.9365 / 0.9509 |
| aesthetic_quality | **0.4994** | 0.5221 / 0.4746 / 0.4409 / 0.5599 |
| imaging_quality | **0.4661** | 39.791 / 43.258 / 39.322 / 64.081（原生 MUSIQ 分，0–100；汇总值为 ÷100 后的均值） |
| temporal_flickering | **0.9773** | 0.9708 / 0.9842 / 0.9882 / 0.9657 |
| motion_smoothness | **0.9869** | 0.9864 / 0.9890 / 0.9942 / 0.9778 |
| temporal_style | **0.2231** | 0.1449 / 0.2341 / 0.2876 / 0.2260 |
| overall_consistency | 见下 | 与 `temporal_style` **逐位相同** |
| human_action | 见下 | 4/4 返回 `false` |
| dynamic_degree | 见下 | 4/4 返回 `false` |

**三个维度不能作为独立有效分数采信**：

1. `human_action` 与 `dynamic_degree` 的每条视频结果都是 `false`
   （`cor_num_per_video: 0`），均值字段里的 `0.0` 是占位，**不是 0 分**（2 个未产出维度）。
   本目录不采信这两个维度的数值，也未进一步归因。
2. `overall_consistency` 与 `temporal_style` 的均值与逐视频值**逐位相同**，
   说明本次调用里该维度退化成了只读 `temporal_style`，**不作为独立结论**（1 个退化维度）。

## 关键日志片段

生成阶段（`gen.log` / `run_meta.json`）：

```text
"model_index_sha256": "9787428872b458feb75008857091964da11cd37a606dbd89eb0c8a4939c7c798",
"offload": "accelerate.disk_offload (per-component, offload_buffers=True)",
"pipeline_build_s": 330.12
{"index": 0, "name": "p1_red_kite", "seed": 282, "latency_ms": 218683.84,
 "peak_allocated_mb": 2010.01, "peak_reserved_mb": 2028.0,
 "frames_shape_thwc": [17, 256, 256, 3], "model_calls": {"text_encoder": 1, "transformer": 3, "transformer_2": 5}}
```

评测阶段（`eval.log`）：

```text
[vbench] device=cpu dimensions=['subject_consistency', ... 'dynamic_degree']
100%|██████████| 4/4 [27:24<00:00, 411.05s/it]
Evaluation results saved to .../results/wan22_2026-09-12-133741_eval_results.json
[vbench] 用时 5965.4s
{"subject_consistency": 0.8983719353564084, "background_consistency": 0.9219933412969112,
 "aesthetic_quality": 0.4993709921836853, "imaging_quality": 0.46613153822281783,
 "temporal_style": 0.22314416989684105, "overall_consistency": 0.22314416989684105,
 "human_action": 0.0, "temporal_flickering": 0.9772531392527561,
 "motion_smoothness": 0.9868506219651965, "dynamic_degree": 0.0}
```

## 可复现命令

```bash
cd <repo>
RUN_DIR=".local/vbench-run/$(date +%Y%m%d-%H%M%S)"
# 1) 生成（约 20 分钟：330 s 构建 + 4 × 180~220 s）；默认新建独立目录，拒绝覆盖已有 results.jsonl
OUT_DIR="$RUN_DIR" bash research/evals/issue-282-wan22-vbench/scripts/run_vbench_baseline.sh
# 2) 评测（本例 5965.4 s，纯 CPU）；默认在 $RUN_DIR 下新建独立 videos-<id>/ 与 results-<id>/
RUN_DIR="$RUN_DIR" bash research/evals/issue-282-wan22-vbench/scripts/run_vbench_eval.sh
# 产物：$RUN_DIR/{results.jsonl,npz/,videos-<eval_id>/,results-<eval_id>/}
```

两个脚本都已把必需的环境条件写死，复现时不需要额外 export：

- `umask 027`；`source /usr/local/Ascend/ascend-toolkit/set_env.sh`；
  `TORCH_DEVICE_BACKEND_AUTOLOAD=0`——缺任一条会以 libhccl / 后端被改写的形式伪失败；
- 评测用独立 `vbench-env`，并把 `PYTHONPATH` 指到本归档目录的 `research/evals/issue-282-wan22-vbench/compat/`；
- 生成脚本默认创建全新时间戳运行目录，并在 `results.jsonl` 已存在且非空时拒绝写入，避免历史记录与本轮视频混入同一评测清单。

解码层自查（不需要跑完整评测，将 `<videos_dir>` 替换为本轮 `videos-<eval_id>` 目录）：

```bash
PYTHONPATH=research/evals/issue-282-wan22-vbench/compat /workspace/MindIE/.local/vbench-env/bin/python -c "
import decord
for n in ('p1_red_kite','p2_corgi_beach','p3_clouds_city','p4_panda_bamboo'):
    vr = decord.VideoReader(f'<videos_dir>/{n}.mp4')
    a = vr.get_batch(range(len(vr))).asnumpy()
    print(n, len(vr), vr.get_avg_fps(), a.shape, a.dtype)"
# 实测输出：四条均为 T=17、fps=8.000、(17, 256, 256, 3)、uint8
```

## 限制与阻塞（按验收要求登记）

1. **不能与 VBench 榜单/论文数值横向比较。** 官方口径是标准测试集（946 条 prompt、
   标准时长与帧率）；本处只用了 4 条 prompt、17 帧、256×256 的 `custom_input` 模式，
   因此上表是**本机基线登记**，不是"官方 VBench 分数"。短序列会让
   `temporal_flickering` / `motion_smoothness` 偏高，这两项尤其不应外推。
2. **VBench 指标模型未走 NPU。** 评测跑在 CPU 上（`device=cpu`），耗时 5965.4 s；
   CLIP / RAFT / MUSIQ / AMT 这些指标模型的耗时**不构成昇腾性能数据**。
   本目录中的昇腾性能数据只有生成阶段的 4 条端到端计时。
3. **官方 CLI 不可用。** `vbench/cli/vbench.py evaluate` → `vbench/launch/evaluate.py`
   把设备写死成 `torch.device("cuda")`，本机无 CUDA，必然在第一步抛
   `Torch not compiled with CUDA enabled`；故绕过 `launch/` 直调库入口。
4. **`decord` 在 aarch64 无 wheel**（PyPI 只发布 x86_64），而 `vbench/utils.py`
   在模块导入期就 `from decord import VideoReader, cpu`，因此必须有 `compat/decord.py`。
   该替身只覆盖 VBench 用到的子集（`VideoReader` / `cpu` / `bridge.set_bridge` /
   `len` / `get_avg_fps` / `get_batch` / `.asnumpy()`），且与 decord 同为
   **RGB uint8** 像素，属**评测输入解码层**的替身，不是被测模型组件；
   但它**不是官方依赖**，是已知的实现偏差点。
5. **vbench 依赖与共享环境冲突。** vbench 0.1.5 需要 `numpy<2.0.0` /
   `transformers==4.33.2`，与共享 `.venv311`（torch_npu 2.9 侧）不兼容，
   必须独立环境，故用 `vbench-env`。
6. **评测脚本退出码非 0（进程退出阶段异常）。** 结果落盘后进程在清理阶段发生段错误
   （`Segmentation fault (core dumped)`，其前输出 `BLAS : Bad memory unallocation!`）。
   **不能仅以结果文件存在判定评测成功**；复现验收必须同时满足以下条件，并将非 0 退出码与段错误日志作为异常退出单独登记：
   - 核对本轮运行名称 `name` 与产出文件 `<name>_eval_results.json` 及 `summary.json` 中的 `name` 字段一致（配合每次独立 `RESULTS_DIR`，避免误认历史文件）；
   - 核对 `<name>_eval_results.json` 与 `summary.json` 为完整、可正常解析的 JSON 对象；
   - 核对 JSON 中包含本次 `--dimension` 指定的全部 10 个预期维度键名，无截断或缺失。
7. 单卡、单进程串行执行；无多卡与并发结果。

## 结论

- Wan2.2 T2V 在 910B 上 **4/4 生成成功**，端到端单次 175.78–218.68 s（冷启动口径），
  逐组件 disk-offload 下驻留峰值 2010–3266 MiB。
- VBench 0.1.5 在本机跑通，产出 **7 个可独立采信维度**的数值（另 2 个维度未产出、
  1 个维度退化，均已单列说明）。
- 该结果**建立了可复现的评测基线**，可用于后续同 prompt/同 seed/同分辨率配置的回归对比；
  **它不是官方 VBench 分数，也不构成模型质量结论。**

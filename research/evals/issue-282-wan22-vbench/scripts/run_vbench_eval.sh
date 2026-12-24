#!/usr/bin/env bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# Issue #282：VBench 评测阶段（打包 mp4 + 跑 10 个 custom_input 维度）。
#
# 用独立的 vbench 环境：vbench 0.1.5 硬依赖 numpy<2.0.0 / transformers==4.33.2 /
# openai-clip / pyiqa，装不进共享的 .venv311（那边是 numpy 1.26 + torch_npu 2.9）。
set -euo pipefail
umask 027

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCHIVE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO="$(cd "$ARCHIVE_DIR/../../.." && pwd)"
VBENV="${VBENV:-/workspace/MindIE/.local/vbench-env}"
export VBENCH_CACHE_DIR="${VBENCH_CACHE_DIR:-/workspace/MindIE/.local/vbench-cache}"
# aarch64 没有 decord wheel，用本归档目录的 OpenCV 兼容层顶上
export PYTHONPATH="$ARCHIVE_DIR/compat${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z "${RUN_DIR:-}" ]]; then
  if [[ -s "$REPO/.local/vbench-run/results.jsonl" ]]; then
    RUN_DIR="$REPO/.local/vbench-run"
  else
    echo "[error] RUN_DIR is not set; pass RUN_DIR=<OUT_DIR from run_vbench_baseline.sh>." >&2
    exit 1
  fi
fi

if [[ ! -s "$RUN_DIR/results.jsonl" ]]; then
  echo "[error] Missing or empty results.jsonl in RUN_DIR: $RUN_DIR" >&2
  exit 1
fi

EVAL_ID="${EVAL_ID:-$(date +%Y%m%d-%H%M%S)-$$}"
VIDEOS_DIR="${VIDEOS_DIR:-$RUN_DIR/videos-$EVAL_ID}"
RESULTS_DIR="${RESULTS_DIR:-$RUN_DIR/results-$EVAL_ID}"

if [[ -d "$VIDEOS_DIR" ]] && compgen -G "$VIDEOS_DIR/*.mp4" >/dev/null; then
  echo "[error] VIDEOS_DIR already contains mp4 files: $VIDEOS_DIR" >&2
  exit 1
fi
if [[ -d "$RESULTS_DIR" ]] && compgen -G "$RESULTS_DIR/*_eval_results.json" >/dev/null; then
  echo "[error] RESULTS_DIR already contains eval results: $RESULTS_DIR" >&2
  exit 1
fi

"$VBENV/bin/python" "$ARCHIVE_DIR/scripts/pack_videos.py" \
  --run-dir "$RUN_DIR" --videos-dir "$VIDEOS_DIR" --fps "${FPS:-8}"

"$VBENV/bin/python" "$ARCHIVE_DIR/scripts/run_vbench_eval.py" \
  --videos-path "$VIDEOS_DIR" \
  --output-path "$RESULTS_DIR" \
  --prompt-file "$VIDEOS_DIR/prompts.json" \
  --device "${DEVICE:-cpu}" \
  --dimension subject_consistency background_consistency aesthetic_quality imaging_quality \
              temporal_style overall_consistency human_action temporal_flickering \
              motion_smoothness dynamic_degree

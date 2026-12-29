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
# Issue #282：本机 Wan2.2 + VBench 基线的生成阶段。
# 三件事缺一不可（见 102 的实测经验），否则伪失败：
#   umask 027                       mindiesd/文件权限要求
#   source set_env.sh               否则 torch_npu 因 libhccl.so 失败
#   TORCH_DEVICE_BACKEND_AUTOLOAD=0 避免设备后端被自动改写
set -euo pipefail
umask 027
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCHIVE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO="$(cd "$ARCHIVE_DIR/../../.." && pwd)"
MODEL_CONFIG="${WAN22_MODEL_CONFIG:-/workspace/modelscope-cache/models/Wan-AI--Wan2.2-T2V-A14B-Diffusers/snapshots/master}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)-$$}"
OUT_DIR="${OUT_DIR:-$REPO/.local/vbench-run/$RUN_ID}"
OFFLOAD_ROOT="${OFFLOAD_ROOT:-$REPO/.local/offload}"

if [[ -s "$OUT_DIR/results.jsonl" ]]; then
  echo "[error] OUT_DIR already contains non-empty results.jsonl: $OUT_DIR/results.jsonl" >&2
  echo "[error] Use a fresh OUT_DIR (or clear the directory) to avoid mixing runs." >&2
  exit 1
fi

echo "[run] OUT_DIR=$OUT_DIR"

exec /workspace/MindIE/.venv311/bin/python "$ARCHIVE_DIR/scripts/gen_wan22_videos.py" \
  --model-config "$MODEL_CONFIG" \
  --offload-root "$OFFLOAD_ROOT" \
  --out-dir "$OUT_DIR" \
  --prompts-file "$ARCHIVE_DIR/scripts/prompts_baseline.json" \
  --height "${HEIGHT:-256}" --width "${WIDTH:-256}" \
  --num-frames "${NUM_FRAMES:-17}" --steps "${STEPS:-8}" \
  --guidance-scale "${GUIDANCE_SCALE:-1.0}" "$@"

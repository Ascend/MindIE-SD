#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
output="${1:-$PWD/msprof_mc2}"
cd "$(dirname "$0")/../../.."
driver=tests/ops/plugin/mla_prolog_no_absorb_mc2_cp2.py
exec msprof --output="$output" --task-time=on \
    --application="$(command -v torchrun) --standalone --nproc-per-node=2 $driver --profile --repeat 20"

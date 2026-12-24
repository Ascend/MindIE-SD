#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec torchrun --standalone --nproc-per-node=2 tests/ops/plugin/mla_prolog_no_absorb_mc2_cp2.py --repeat "${1:-10}"

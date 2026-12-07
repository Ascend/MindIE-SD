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

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"
# Help and preview do not source vendor initialization or access devices.
args=()
for arg in "$@"; do
    [[ "$arg" == -- ]] || args+=("$arg")
done
set -- "${args[@]}"
for arg in "$@"; do
    if [[ "$arg" == --help || "$arg" == -h || "$arg" == --dry-run ]]; then
        exec python3 -m tests.ops.laser_attention.check_laser_attention_prod_accuracy "$@"
    fi
done
for env_file in "${ASCEND_ENV_SH:-}" "${ASCEND_TOOLKIT_HOME:-}/set_env.sh" \
    /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/ascend-toolkit/latest/set_env.sh; do
    if [[ -n "$env_file" && -f "$env_file" ]]; then
        set +u
        if source "$env_file"; then
            env_status=0
        else
            env_status=$?
        fi
        set -euo pipefail
        if [[ "$env_status" -ne 0 ]]; then
            echo "ERROR: Ascend environment setup failed: $env_file" >&2
            exit "$env_status"
        fi
        break
    fi
done
unset ASCEND_RT_VISIBLE_DEVICES
exec python3 -u -m tests.ops.laser_attention.check_laser_attention_prod_accuracy "$@"

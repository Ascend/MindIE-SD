#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# Sourced by build_multi_torch_wheel.sh before the standard plugin builds.

flash_setting=${MINDIESD_BUILD_FLASH_ATTN-1}
if [[ "${flash_setting,,}" =~ ^[[:space:]]*(1|true|yes|on)[[:space:]]*$ ]]; then
    include_flex=1
elif [[ "${flash_setting,,}" =~ ^[[:space:]]*(0|false|no|off)[[:space:]]*$ ]]; then
    include_flex=0
else
    echo "Invalid MINDIESD_BUILD_FLASH_ATTN. Set it to 1 to include Flex, or 0 to build without Flex." >&2
    exit 1
fi
FLEX_ENV=(-e MINDIESD_BUILD_FLASH_ATTN="${include_flex}" -e MINDIESD_FLASH_ATTN_SDIST="${MINDIESD_FLASH_ATTN_SDIST:-}")
flex_retry_hint="To build without Flex, set MINDIESD_BUILD_FLASH_ATTN=0 and retry."
run_flex_step() {
    "$@" || {
        local status=$?
        echo "${flex_retry_hint}" >&2
        return "${status}"
    }
}

prepare_spans_targets() {
    # Each release worker runs its own Torch/CANN compiler. Publish only the
    # targets named for this run, never stale targets from the shared build tree.
    local spans_targets=${MINDIESD_SPANS_TARGETS:-}
    local defaults spans_run item variant container target
    local -a default_workers flex_variants workers
    if (( include_flex )) && [[ -z "${spans_targets}" ]]; then
        defaults=$(run_flex_step docker exec "${WHEEL_CONTAINER}" bash -lc 'exec "$@"' _ \
            "${PYTHON_BIN}" "${REPO_ROOT}/build/block_causal/package_flash_attn.py" "$@")
        read -r -a default_workers <<< "${defaults%$'\r'}"
        flex_variants=("${default_workers[@]%%:*}")
        spans_run=$(run_flex_step mktemp -d "${VARIANT_ROOT}/spans-release.XXXXXXXX")
        read -r -a workers <<< "${MINDIESD_SPANS_BUILD_CONTAINERS:-${default_workers[*]}}"
        for item in "${workers[@]}"; do
            variant=${item%%:*}
            container=${item#*:}
            if [[ " ${flex_variants[*]} " != *" ${variant} "* || "${container}" == "${item}" || -z "${container}" ]]; then
                echo "Expected a Flex target (${flex_variants[*]}) and container, got ${item}" >&2
                echo "${flex_retry_hint}" >&2
                exit 1
            fi
            target="${spans_run}/${variant}-${container}"
            run_flex_step docker exec "${FLEX_ENV[@]}" "${container}" bash -lc \
                'set -eu
                 cd "$1"
                 # A mapped PTA library cannot be unlinked reliably on NFS.
                 work=$(mktemp -d /tmp/mindiesd-spans.XXXXXXXX)
                 cleanup() { rm -rf -- "$work"; }
                 trap cleanup EXIT
                 [[ ! -e "$5" ]]
                 "$2" build/block_causal/build_spans_kernels.py --variant "$3" --plugin "$4" --output "$work/target"
                 mv -T -- "$work/target" "$5"' \
                _ "${REPO_ROOT}" "${PYTHON_BIN}" "${variant}" "${VARIANT_ROOT}/${variant}/libPTAExtensionOPS.so" "${target}"
            spans_targets="${spans_targets:+${spans_targets}:}${target}"
        done
    fi
    FLEX_ENV+=(-e MINDIESD_SPANS_TARGETS="${spans_targets}")
    if [[ -n "${MINDIE_SD_VERSION_OVERRIDE:-}" ]]; then
        FLEX_ENV+=(-e MINDIE_SD_VERSION_OVERRIDE="${MINDIE_SD_VERSION_OVERRIDE}")
    fi
}

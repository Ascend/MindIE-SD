#!/usr/bin/env bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# Use the vLLM-Omni A5 image and CANN initialization from the Nightly wheel job.
set -eo pipefail
cd "${ATOMGIT_WORKSPACE:?Missing workflow workspace}"
test "$(uname -m)" = "${RELEASE_ARCH:?Missing target architecture}"
test "$(getconf GNU_LIBC_VERSION)" = 'glibc 2.35'
# A local Flex source archive is allowed. The pinned dev packager checks its SHA-256.
unset PYTHONPATH MINDIESD_PLUGIN_VARIANT MINDIESD_SPANS_TARGETS
unset MINDIE_SD_VERSION_OVERRIDE ASCEND_OP_NAME
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
: "${ASCEND_TOOLKIT_HOME:?Missing ASCEND_TOOLKIT_HOME after CANN initialization}"
export ASCEND_TOOLKIT_HOME
export ASCEND_HOME_PATH="$ASCEND_TOOLKIT_HOME" ASCEND_INSTALL_PATH="$ASCEND_TOOLKIT_HOME"
export USER_ABI_VERSION=1 MINDIESD_WHEEL_MODE=multi_torch MINDIESD_BUILD_FLASH_ATTN=1
export MINDIESD_SKIP_OPS_BUILD=0 SKIP_ALL_OPS_PLUGIN_BUILD=0
# build_ascendc_ops.sh otherwise uses twice the host CPU count, ignoring container quotas.
export BUILD_JOB_NUM=12 CMAKE_BUILD_PARALLEL_LEVEL=12
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
case "${1:-}" in
    plugins|package) export TORCH_DEVICE_BACKEND_AUTOLOAD=0 ;;
    flex|validate)
        unset TORCH_DEVICE_BACKEND_AUTOLOAD
        driver=/usr/local/Ascend/driver/lib64
        export LD_LIBRARY_PATH="$driver:$driver/common:$driver/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        ;;
    *) echo 'Use plugins, flex, package or validate' >&2; exit 2 ;;
esac
exec python3.12 -u .gitcode/ci/release_pipeline.py "$1"

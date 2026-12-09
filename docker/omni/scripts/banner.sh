#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# ============================================================================
# banner.sh - Container startup information display
# ============================================================================
# This script is called via ENTRYPOINT to display software version and
# copyright information when the container starts.
# ============================================================================

cat <<EOF
Version: ${ASCEND_SOFTWARE_VERSION:-v3.1.0}
Container image Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

This container image and its contents are governed by the Huawei Container License Agreement ("License"). By pulling and using the container, you accept the terms and conditions of this License.
A copy of this License is made available in this container at: https://www.hiascend.com/en/legal/ascendhub-download

Note: You agree and undertake that when using Huawei or third-party software in this image, you will comply with the license agreement of the corresponding Huawei or third-party software.
EOF

exec "$@"

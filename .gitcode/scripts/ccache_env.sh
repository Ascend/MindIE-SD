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

# ccache 编译缓存初始化，供 Nightly 构建步骤 source。
# 共享盘 pvc-ascend-mindie 挂载在 /CCACHE，可用 CCACHE_SHARED_DIR 覆盖。

if ! command -v ccache >/dev/null 2>&1; then
    apt-get update && apt-get install -y ccache || true
fi
if ! command -v ccache >/dev/null 2>&1; then
    echo "WARNING: ccache 不可用，跳过编译缓存" >&2
    return 0 2>/dev/null || exit 0
fi

case ":${PATH}:" in
    *:/usr/lib/ccache:*) ;;
    *) export PATH="/usr/lib/ccache:${PATH}" ;;
esac

# 让 CANN 算子编译走原生 ccache 入口（--cce-aicore-lang），kernel 才可缓存；
# 该开关仅在 Nightly 设置，PR 流水线仍走 gen_bisheng。
CCACHE_BIN="$(command -v ccache 2>/dev/null || true)"
[ -n "${CCACHE_BIN}" ] || CCACHE_BIN="/usr/bin/ccache"
export ASCENDC_CCACHE_EXECUTABLE="${CCACHE_BIN}"
export MINDIE_USE_CANN_NATIVE_CCACHE=1

export CCACHE_BASEDIR="${ATOMGIT_WORKSPACE:-$(pwd)}"
export CCACHE_DIR="${CCACHE_DIR:-/tmp/ccache}"
export CCACHE_MAXSIZE="${CCACHE_MAXSIZE:-50G}"

# 本地 /tmp 作 primary，/CCACHE 作 secondary 双写，跨轮命中来自共享盘。
# 兼容不同 ccache 版本：4.4 引入 secondary_storage / --trim-dir；4.7 起改名为 remote_storage。
CCACHE_SHARED_DIR="${CCACHE_SHARED_DIR:-/CCACHE}"
CCACHE_VER="$(ccache --version 2>/dev/null | head -n1 | awk '{print $3}')"
ccache_ver_ge() {
    [ -n "${CCACHE_VER}" ] && [ "$(printf '%s\n' "${CCACHE_VER}" "$1" | sort -V | head -n1)" = "$1" ]
}
if [ -d "${CCACHE_SHARED_DIR}" ] && [ -w "${CCACHE_SHARED_DIR}" ]; then
    if ccache_ver_ge 4.7; then
        export CCACHE_REMOTE_STORAGE="file://${CCACHE_SHARED_DIR}"
    else
        export CCACHE_SECONDARY_STORAGE="file://${CCACHE_SHARED_DIR}"
    fi
    # 低概率清理共享盘，避免无限增长。
    if ccache_ver_ge 4.4 && [ $((RANDOM % 100)) -lt 2 ]; then
        ( ccache --trim-dir "${CCACHE_SHARED_DIR}" --trim-max-size "${CCACHE_TRIM_MAX_SIZE:-50G}" >/dev/null 2>&1 & )
    fi
else
    echo "WARNING: 共享盘 ${CCACHE_SHARED_DIR} 不可用，退化为本地 ccache" >&2
fi

export CCACHE_NOHASHDIR=1
export CCACHE_SLOPPINESS=include_file_ctime,include_file_mtime,time_macros
export CCACHE_NOINODECACHE=1
export CCACHE_IGNORECONFIG=1
export CCACHE_DIRECT_MODE=yes
export CCACHE_COMPRESS=1
export CCACHE_COMPRESSLEVEL=0
export NINJA_STATUS="[%r:%s/%t %es] "

mkdir -p "${CCACHE_DIR}"
ccache -M "${CCACHE_MAXSIZE}" >/dev/null 2>&1 || true
ccache -z

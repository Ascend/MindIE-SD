#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

CURRENT_DIR=$(dirname $(readlink -f ${BASH_SOURCE[0]}))

BUILD_DIR=${CURRENT_DIR}/build
OUTPUT_DIR=${CURRENT_DIR}/output
TARGET_PATH="${CURRENT_DIR}/../mindiesd/ops"
USER_ID=$(id -u)
PARENT_JOB="false"
CHECK_COMPATIBLE="true"
ASAN="false"
COV="false"
VERBOSE="false"
ascend_op_name=""
ascend_compute_unit=""
ascend_exclude_op_name=""
# SKIP_ALL_OPS_PLUGIN_BUILD: CI 下发（fingerprint 命中时置 1）。=1 且算子编译产物完整时，
# 走 make 增量路径跳过 kernel 编译（产物由 CI 从 OBS 缓存恢复）；产物缺失时自动降级全量编译。
SKIP_ALL_OPS_PLUGIN_BUILD=${SKIP_ALL_OPS_PLUGIN_BUILD:-0}

if [ "${USER_ID}" != "0" ]; then
    DEFAULT_TOOLKIT_INSTALL_DIR="${HOME}/Ascend/ascend-toolkit/latest"
    DEFAULT_INSTALL_DIR="${HOME}/Ascend/latest"
else
    DEFAULT_TOOLKIT_INSTALL_DIR="/usr/local/Ascend/ascend-toolkit/latest"
    DEFAULT_INSTALL_DIR="/usr/local/Ascend/latest"
fi

CUSTOM_OPTION="-DBUILD_OPEN_PROJECT=ON"

function help_info() {
    echo "Usage: $0 [options]"
    echo "Options:"
    echo
    echo "-h|--help            Displays help message."
    echo
    echo "-n|--op-name         Specifies the compiled operator. If there are multiple values, separate them with semicolons and use quotation marks. The default is all."
    echo "                     For example: -n \"flash_attention_score\" or -n \"flash_attention_score;flash_attention_score_grad\""
    echo
    echo "-c|--compute-unit    Specifies the chip type. If there are multiple values, separate them with semicolons and use quotation marks. The default is ascend910b."
    echo "                     For example: -c \"ascend910b\" or -c \"ascend910b;ascend310p;ascend950\""
    echo
    echo "-e|--exclude-op-name Specifies operators to exclude even when -n is ALL/all or empty, separated by semicolons."
    echo
    echo "--cov                Compiles with cov."
    echo
    echo "--verbose            Displays more compilation information."
    echo
}

function log() {
    local current_time=`date +"%Y-%m-%d %H:%M:%S"`
    echo "[$current_time] "$1
}

function set_env()
{
    source $ASCEND_CANN_PACKAGE_PATH/bin/setenv.bash || echo "0"

    export BISHENG_REAL_PATH=$(which bisheng || true)

    if [ -z "${BISHENG_REAL_PATH}" ];then
        log "Error: bisheng compilation tool not found, Please check whether the cann package or environment variables are set."
        exit 1
    fi
}

function clean()
{
    mkdir -p ${BUILD_DIR} ${OUTPUT_DIR}
}

# 检查算子编译产物是否完整（每个 compute unit 至少存在 kernel 完成标记 .done）
function check_ops_artifacts() {
    if [ ! -d "${BUILD_DIR}/binary" ]; then
        return 1
    fi
    local IFS_OLD=${IFS}
    IFS=';' read -r -a cu_array <<< "${ascend_compute_unit}"
    IFS=${IFS_OLD}
    for cu in "${cu_array[@]}"; do
        local done_cnt
        done_cnt=$(ls "${BUILD_DIR}/binary/${cu}/gen/"*.done 2>/dev/null | wc -l)
        if [ "${done_cnt}" -lt 1 ]; then
            log "Warn: ops artifacts incomplete for compute unit ${cu} (done markers: ${done_cnt})"
            return 1
        fi
    done
    return 0
}

function cmake_config()
{
    local extra_option="$1"
    log "Info: cmake config ${CUSTOM_OPTION} ${extra_option} ."
    CMAKE_SOURCE_DIR="${CURRENT_DIR}/../csrc/ops"
    cmake -S ${CMAKE_SOURCE_DIR} -B . ${CUSTOM_OPTION} ${extra_option} -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
}

function build()
{
    local target="$1"
    if [ "${VERBOSE}" == "true" ];then
        local option="--verbose"
    fi
    cmake --build . --target ${target} ${JOB_NUM} ${option}
}

function gen_bisheng(){
    local ccache_program=$1
    local gen_bisheng_dir=${BUILD_DIR}/gen_bisheng_dir

    if [ ! -d "${gen_bisheng_dir}" ];then
        mkdir -p "${gen_bisheng_dir}"
    fi

    pushd "${gen_bisheng_dir}"
    : > bisheng
    echo "#!/bin/bash" >> bisheng

    # Bake each executable path into the wrapper as a shell-escaped word. Keep
    # compiler arguments as separate positional parameters all the way through.
    if [ "${VERBOSE}" == "true" ];then
        printf 'printf "%%q " %q %q "$@"; printf "\\n"\n' "${ccache_program}" "${BISHENG_REAL_PATH}" >> bisheng
    fi

    printf 'exec %q %q "$@"\n' "${ccache_program}" "${BISHENG_REAL_PATH}" >> bisheng
    chmod +x bisheng

    export PATH="${gen_bisheng_dir}:$PATH"
    popd
}

function build_package(){
    build custom_aicpu_kernels
    build package
}

function build_host(){
    build_package
}

function build_kernel(){
    build ops_kernel
}

function build_and_install(){

    log "Info: Looking for .run package in ${OUTPUT_DIR}..."
    RUN_PACKAGE=$(find ${OUTPUT_DIR} -name "CANN-custom_ops-*.run" -type f | head -n 1)

    if [ -z "${RUN_PACKAGE}" ]; then
        log "Error: No .run package found in ${OUTPUT_DIR}!"
        exit 1
    fi
    log "Info: Found .run package: ${RUN_PACKAGE}"

    log "Info: Adding execute permission to ${RUN_PACKAGE}..."
    chmod +x ${RUN_PACKAGE}

    log "Info: install .run package to ${CURRENT_DIR}..."
    # ${RUN_PACKAGE} --extract=${UNPACK_DIR}
    bash ${OUTPUT_DIR}/*.run --install-path=${CURRENT_DIR}

    if [ $? -ne 0 ]; then
        log "Error: Failed to unpack ${RUN_PACKAGE}!"
        exit 1
    fi
    cd ${CURRENT_DIR}


}

while [[ $# -gt 0 ]]; do
    case $1 in
    -h|--help)
        help_info
        exit
        ;;
    -n|--op-name)
        ascend_op_name="$2"
        shift 2
        ;;
    -c|--compute-unit)
        ascend_compute_unit="$2"
        shift 2
        ;;
    -e|--exclude-op-name)
        ascend_exclude_op_name="$2"
        shift 2
        ;;
    *)
        help_info
        exit 1
        ;;
    esac
done

if [ -n "${ascend_compute_unit}" ];then
    CUSTOM_OPTION="${CUSTOM_OPTION} -DASCEND_COMPUTE_UNIT=${ascend_compute_unit}"
fi

if [ -n "${ascend_op_name}" ];then
    CUSTOM_OPTION="${CUSTOM_OPTION} -DASCEND_OP_NAME=${ascend_op_name}"
fi

CUSTOM_OPTION="${CUSTOM_OPTION} -DASCEND_EXCLUDE_OP_NAME=${ascend_exclude_op_name}"

if [ -n "${ASCEND_HOME_PATH}" ];then
    ASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME_PATH}
elif [ -n "${ASCEND_OPP_PATH}" ];then
    ASCEND_CANN_PACKAGE_PATH=$(dirname ${ASCEND_OPP_PATH})
elif [ -d "${DEFAULT_TOOLKIT_INSTALL_DIR}" ];then
    ASCEND_CANN_PACKAGE_PATH=${DEFAULT_TOOLKIT_INSTALL_DIR}
elif [ -d "${DEFAULT_INSTALL_DIR}" ];then
    ASCEND_CANN_PACKAGE_PATH=${DEFAULT_INSTALL_DIR}
else
    log "Error: Please set the toolkit package installation directory through parameter -p|--package-path."
    exit 1
fi

if [ "${PARENT_JOB}" == "false" ];then
    CPU_NUM=$(($(cat /proc/cpuinfo | grep "^processor" | wc -l)*2))
    if [ -n "${BUILD_JOB_NUM}" ]; then
         CPU_NUM=${BUILD_JOB_NUM}
         echo "ariel Using BUILD_JOB_NUM from environment: ${CPU_NUM}"
     else
         CPU_NUM=$(($(cat /proc/cpuinfo | grep "^processor" | wc -l)*2))
         echo "ariel Using default CPU_NUM: ${CPU_NUM}"
     fi
    JOB_NUM="-j${CPU_NUM}"
fi

CUSTOM_OPTION="${CUSTOM_OPTION} -DCUSTOM_ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH} -DCHECK_COMPATIBLE=${CHECK_COMPATIBLE}"

set_env
clean

if [ "${SKIP_ALL_OPS_PLUGIN_BUILD}" = "1" ]; then
    if check_ops_artifacts; then
        log "Info: SKIP_ALL_OPS_PLUGIN_BUILD=1 and ops artifacts complete, kernel compile will be skipped (make incremental)"
    else
        log "Warn: SKIP_ALL_OPS_PLUGIN_BUILD=1 but ops artifacts missing/incomplete, fallback to full compile"
    fi
fi

ccache_system=$(which ccache || true)
if [ -n "${ccache_system}" ];then
    CUSTOM_OPTION="${CUSTOM_OPTION} -DENABLE_CCACHE=ON -DCUSTOM_CCACHE=${ccache_system}"
    # Nightly 走 CANN 原生 ccache，避免 gen_bisheng 注入 -x cce 使 kernel 无法缓存。
    if [ "${MINDIE_USE_CANN_NATIVE_CCACHE:-0}" = "1" ];then
        export ASCENDC_CCACHE_EXECUTABLE="${ccache_system}"
        log "using CANN native ccache hook, skip gen_bisheng"
    else
        gen_bisheng "${ccache_system}"
    fi
fi




cd ${BUILD_DIR}
cmake_config
build_package
build_and_install

# Save compile_commands.json for merge_compile_commands in setup.py
if [ -f "${BUILD_DIR}/compile_commands.json" ]; then
    cp "${BUILD_DIR}/compile_commands.json" "${CURRENT_DIR}/compile_commands_ascendc.json"
    echo "Saved compile_commands.json to ${CURRENT_DIR}/compile_commands_ascendc.json"
fi

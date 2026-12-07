# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

cmake_minimum_required(VERSION 3.16)
project(qfos_auto_tiling_key_host_ut LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(QFOS_UT_DIR "${CMAKE_CURRENT_LIST_DIR}" REALPATH)
get_filename_component(QFOS_OP_DIR "${QFOS_UT_DIR}/../../../../csrc/ops/quant_four_over_six_a5" REALPATH)
get_filename_component(OPS_DIR "${QFOS_OP_DIR}/.." REALPATH)
get_filename_component(FIA_UT_DIR "${OPS_DIR}/fused_infer_attention_score/tests/ut" REALPATH)

if(CUSTOM_ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "${CUSTOM_ASCEND_CANN_PACKAGE_PATH}")
elseif(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
elseif(DEFINED ENV{ASCEND_OPP_PATH})
    get_filename_component(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_OPP_PATH}/.." ABSOLUTE)
elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_TOOLKIT_HOME}")
else()
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/latest")
endif()

set(QFOS_INCLUDE_DIRS
    "${OPS_DIR}/utils/inc"
    "${ASCEND_CANN_PACKAGE_PATH}/include"
    "${ASCEND_CANN_PACKAGE_PATH}/include/external"
    "${ASCEND_CANN_PACKAGE_PATH}/include/experiment"
    "${ASCEND_CANN_PACKAGE_PATH}/include/experiment/metadef"
    "${ASCEND_CANN_PACKAGE_PATH}/include/experiment/runtime"
    "${ASCEND_CANN_PACKAGE_PATH}/include/experiment/msprof"
    "${ASCEND_CANN_PACKAGE_PATH}/include/experiment/msprof/profiling"
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include"
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include/experiment/msprof"
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include/experiment/msprof/profiling"
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include/experiment/msprof/toolchain"
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include/exe_graph"
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include/base/context_builder"
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc"
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/base"
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/op_common"
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/op_common/op_host"
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/profiling"
    "${FIA_UT_DIR}/common"
    "${OPS_DIR}"
    "${QFOS_OP_DIR}"
    "${QFOS_OP_DIR}/op_host"
    "${QFOS_OP_DIR}/op_host/arch35"
    "${OPS_DIR}/utils/inc"
)

set(QFOS_LINK_DIRS
    "${ASCEND_CANN_PACKAGE_PATH}/lib64"
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64"
    "${ASCEND_CANN_PACKAGE_PATH}/runtime/lib64"
    "${ASCEND_CANN_PACKAGE_PATH}/runtime/lib64/stub"
)

set(QFOS_LINK_LIBS
    graph
    graph_base
    exe_graph
    platform
    register
    opp_registry
    rt2_registry
    unified_dlog
    ascendalog
    error_manager
    tiling_api
    metadef
    ops_base
    mmpa
    c_sec
    dl
    pthread
)

add_executable(qfos_auto_tiling_key_host_ut
    "${QFOS_UT_DIR}/test_auto_tiling_key.cpp"
    "${QFOS_OP_DIR}/op_host/quant_four_over_six_a5_infershape.cpp"
    "${QFOS_OP_DIR}/op_host/arch35/quant_four_over_six_a5_tiling_arch35.cpp"
    "${QFOS_OP_DIR}/op_host/arch35/quant_four_over_six_a5_tail_axis_tiling_arch35.cpp"
    "${FIA_UT_DIR}/common/tiling_context_faker.cpp"
)
target_include_directories(qfos_auto_tiling_key_host_ut PRIVATE ${QFOS_INCLUDE_DIRS})
target_link_directories(qfos_auto_tiling_key_host_ut PRIVATE ${QFOS_LINK_DIRS})
target_compile_definitions(qfos_auto_tiling_key_host_ut PRIVATE
    _GLIBCXX_USE_CXX11_ABI=0
    ASCENDC_OP_TEST
    ASCENDC_OP_TEST_UT
    FIA_ARCH35_STANDALONE_UT
    LOG_CPP
    PROCESS_LOG
    OP_TILING_LIB
)
target_compile_options(qfos_auto_tiling_key_host_ut PRIVATE
    -fPIC
    -include
    "${FIA_UT_DIR}/common/fia_arch35_legacy_tiling_stub.h"
    -Wno-deprecated-declarations
    -Wno-sign-compare
    -Wno-unused-parameter
)
target_link_libraries(qfos_auto_tiling_key_host_ut PRIVATE ${QFOS_LINK_LIBS})

enable_testing()
add_test(NAME qfos_auto_tiling_key_host_ut COMMAND qfos_auto_tiling_key_host_ut)

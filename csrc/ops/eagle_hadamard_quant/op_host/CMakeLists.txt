# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

set(eagle_options --cce-auto-sync=off --cce-no-dcache-flush -DENABLE_CV_COMM_VIA_SSBUF=true)
# Preserve the ASC tensor API include paths used by the arch35 implementation.
foreach(eagle_include IN ITEMS
    asc/include asc/include/basic_api asc/include/utils include pkg_inc compiler/tikcpp/include
    compiler/ascendc/include compiler/ascendc/include/basic_api/impl
    compiler/ascendc/include/basic_api/interface compiler/ascendc/include/highlevel_api/impl
    compiler/ascendc/include/highlevel_api/tiling compiler/ascendc/impl/aicore/basic_api)
    list(APPEND eagle_options "-I${ASCEND_CANN_PACKAGE_PATH}/${eagle_include}")
endforeach()
if("$ENV{MINDIESD_EAGLE_REUSE_L0B}" STREQUAL "0")
    list(APPEND eagle_options -DMINDIESD_EAGLE_REUSE_L0B=0)
endif()
foreach(feature BATCH_L1 PAIR_FIXPIPE FOUR_COLUMNS)
    if("$ENV{MINDIESD_EAGLE_${feature}}" STREQUAL "0")
        list(APPEND eagle_options "-DMINDIESD_EAGLE_${feature}=0")
    else()
        list(APPEND eagle_options "-DMINDIESD_EAGLE_${feature}=1")
    endif()
endforeach()
add_ops_compile_options(OP_NAME EagleHadamardQuant OPTIONS ${eagle_options})

target_sources(op_host_aclnnInner PRIVATE eagle_hadamard_quant_def.cpp)
target_sources(optiling PRIVATE eagle_hadamard_quant_tiling.cpp)
target_sources(opsproto PRIVATE eagle_hadamard_quant_proto.cpp)
target_include_directories(optiling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(opsproto PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_sources(opapi PRIVATE
    op_api/aclnn_eagle_hadamard_quant.cpp
    op_api/eagle_hadamard_quant.cpp)
target_include_directories(opapi PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/op_api)

install(FILES op_api/aclnn_eagle_hadamard_quant.h DESTINATION ${ACLNN_INC_INSTALL_DIR})
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel/arch35/
    DESTINATION ${IMPL_INSTALL_DIR}/ascendc/eagle_hadamard_quant/arch35
    FILES_MATCHING PATTERN "*.h")

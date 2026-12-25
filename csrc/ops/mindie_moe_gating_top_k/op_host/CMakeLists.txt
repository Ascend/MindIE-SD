# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
# MindIE-SD is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

set(mindie_moe_gating_top_k_depends mindie_moe_gating_top_k PARENT_SCOPE)
target_sources(op_host_aclnn PRIVATE mindie_moe_gating_top_k_def.cpp)
target_sources(optiling PRIVATE mindie_moe_gating_top_k_tiling.cpp)
target_sources(opsproto PRIVATE mindie_moe_gating_top_k_proto.cpp)
target_include_directories(optiling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if (NOT BUILD_OPEN_PROJECT)
    target_sources(opmaster_ct PRIVATE mindie_moe_gating_top_k_tiling.cpp)
endif ()

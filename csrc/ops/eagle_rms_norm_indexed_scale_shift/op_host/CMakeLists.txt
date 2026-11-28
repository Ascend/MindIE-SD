# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.

add_ops_compile_options(
        OP_NAME EagleRmsNormIndexedScaleShift
        OPTIONS --cce-auto-sync=off
                -ffp-contract=off
                -Wno-deprecated-declarations
                -Werror
                -fpermissive
)

set(eagle_rms_norm_indexed_scale_shift_depends eagle_rms_norm_indexed_scale_shift PARENT_SCOPE)
target_sources(op_host_aclnn PRIVATE eagle_rms_norm_indexed_scale_shift_def.cpp)
target_sources(optiling PRIVATE eagle_rms_norm_indexed_scale_shift_tiling.cpp)
if (NOT BUILD_OPEN_PROJECT)
    target_sources(opmaster_ct PRIVATE eagle_rms_norm_indexed_scale_shift_tiling.cpp)
endif ()
target_sources(opsproto PRIVATE eagle_rms_norm_indexed_scale_shift_proto.cpp)
target_include_directories(optiling PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../utils/inc
)

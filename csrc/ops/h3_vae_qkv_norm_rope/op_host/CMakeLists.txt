# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
#
# MindIE is licensed under Mulan PSL v2.

add_ops_compile_options(
    OP_NAME H3VaeQkvNormRope
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
            -Werror
            -fpermissive
)

set(h3_vae_qkv_norm_rope_depends h3_vae_qkv_norm_rope PARENT_SCOPE)

target_sources(op_host_aclnn PRIVATE
    h3_vae_qkv_norm_rope_def.cpp
)

target_sources(optiling PRIVATE
    h3_vae_qkv_norm_rope_tiling.cpp
)

target_sources(opsproto PRIVATE
    h3_vae_qkv_norm_rope_proto.cpp
)

target_include_directories(optiling PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

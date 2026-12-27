#!/bin/bash
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# 构建环境使用CANN主线包，容易引入兼容性问题。同时为了更好地控制对外发布内容，我们
# 在构建环境用msopgen工具生成工程，然后将要发布的算子交付件拷贝到新生成的工程构建
set -e

current_script_dir=$(realpath $1)

if [ -n "${ASCEND_TOOLKIT_HOME}" ]; then
    local_toolkit=${ASCEND_TOOLKIT_HOME}
    echo "Using ASCEND_TOOLKIT_HOME: ${local_toolkit}"
elif [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
    local_toolkit=/usr/local/Ascend/ascend-toolkit/latest
    echo "Using default toolkit path: ${local_toolkit}"
elif [ -d "/home/slave1/Ascend/ascend-toolkit/latest" ]; then
    local_toolkit=/home/slave1/Ascend/ascend-toolkit/latest
    echo "Using alternative toolkit path: ${local_toolkit}"
else
    echo "Can not find toolkit path, please set ASCEND_TOOLKIT_HOME"
    echo "eg: export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest"
    exit 1
fi

msopgen=${local_toolkit}/python/site-packages/bin/msopgen
if [ ! -f ${msopgen} ]; then
    echo "${msopgen} not exists"
    exit 1
fi

ascendc_ops=${ASCEND_OP_NAME:-'laser_attention;la_preprocess;ada_block_sparse_attention;sparse_block_estimate;ada_relu2_block_estimate;norm_rope_concat;eagle_split_norm_rope_concat;eagle_split_norm_rope_concat_v2;quant_flash_attn;quant_flash_attn_metadata;fused_infer_attention_score;eagle_quant_block_sparse_attention;eagle_block_sparse_attention;mul_add;eagle_indexed_gate_norm_modulate;eagle_rms_norm_indexed_scale_shift;eagle_ffn;eagle_hadamard_quant;quant_four_over_six_a5;sigmoid_mul_dynamic_mx_quant;eagle_quant_batch_matmul_swiglu;indexed_ada_layer_norm;mindie_sol_attn;local_moe_ffn_bf16;local_moe_ffn_bf16_d512;local_moe_ffn_mixed_w4a4_w8a8;local_moe_ffn_mixed_w4a4_w8a8_d512;local_moe_ffn_w8a8_d512;local_moe_ffn_w4a4_d512;mindie_moe_gating_top_k'}

function remove_ops_from_semicolon_list() {
    local op_list="$1"
    local ops_to_remove="$2"
    local filtered_ops=''
    local item
    local drop
    local keep

    IFS=';' read -ra op_array <<< "${op_list}"
    IFS=';' read -ra drop_array <<< "${ops_to_remove}"
    for item in "${op_array[@]}"; do
        keep='true'
        for drop in "${drop_array[@]}"; do
            if [ "${item}" = "${drop}" ]; then
                keep='false'
                break
            fi
        done
        if [ "${keep}" = 'true' ]; then
            if [ -z "${filtered_ops}" ]; then
                filtered_ops="${item}"
            else
                filtered_ops="${filtered_ops};${item}"
            fi
        fi
    done

    echo "${filtered_ops}"
}

# ascend950 backend requires CANN 9.0+; remove ascend950 when CANN < 9.0
default_compute_unit='ascend910;ascend910b;ascend910_93;ascend950'
# Ops whose OpDef registers ascend950 as its only AICore().AddConfig() soc.
# Exclude their sources entirely on CANN < 9.0, which does not support this backend.
ascend950_only_ops='eagle_split_norm_rope_concat_v2;eagle_rms_norm_indexed_scale_shift;quant_flash_attn;quant_flash_attn_metadata;fused_infer_attention_score;eagle_ffn;ada_relu2_block_estimate;eagle_quant_block_sparse_attention;eagle_hadamard_quant;quant_four_over_six_a5;sigmoid_mul_dynamic_mx_quant;local_moe_ffn_bf16;local_moe_ffn_bf16_d512;local_moe_ffn_mixed_w4a4_w8a8;local_moe_ffn_mixed_w4a4_w8a8_d512;local_moe_ffn_w8a8_d512;local_moe_ffn_w4a4_d512;mindie_moe_gating_top_k'
# Ops whose sources use CANN 9+ only APIs even when built for ascend910b/ascend910_93:
# eagle_block_sparse_attention pulls in the MXFP4 type fp4x2_e2m1_t (arch35 only, not
# declared by any 8.5.0 header). AddConfig cannot express this, so such ops must leave
# the op list entirely on older toolkits.
cann_9_required_ops='eagle_block_sparse_attention;eagle_quant_batch_matmul_swiglu;mindie_sol_attn'
# Ops that rely on Ascend 950 / CANN 9.1.x+ AscendC APIs and headers (such as
# eagle_quant_block_sparse_attention's 4bit MXFP4 support and Ascend 950 MH-MoE ops).
# Those APIs are absent from CANN 9.0.x headers, so these ops are excluded on 9.0.x
# instead of aborting the whole build.
cann_91_required_ops='eagle_quant_block_sparse_attention;local_moe_ffn_bf16;local_moe_ffn_bf16_d512;local_moe_ffn_mixed_w4a4_w8a8;local_moe_ffn_mixed_w4a4_w8a8_d512;local_moe_ffn_w8a8_d512;local_moe_ffn_w4a4_d512;mindie_moe_gating_top_k'
ascend_exclude_ops=''
cann_version_file="${local_toolkit}/compiler/version.info"
if [ -f "${cann_version_file}" ] && grep -Eq '^Version=([0-8])(\.|$)' "${cann_version_file}"; then
    echo "Detected CANN < 9.0 from ${cann_version_file}, disable ascend950 backend."
    default_compute_unit='ascend910;ascend910b;ascend910_93'
    ascend_exclude_ops="${ascend950_only_ops};${cann_9_required_ops}"
    ascendc_ops=$(remove_ops_from_semicolon_list "${ascendc_ops}" "${ascend_exclude_ops}")
    echo "Skip ascend950-only ops: ${ascend950_only_ops}"
    echo "Skip CANN 9.0+ required ops: ${cann_9_required_ops}"
    echo "Build AscendC ops after filtering: ${ascendc_ops}"
else
    # CANN >= 9.0 (or version.info unavailable): the minor version of CANN 9.x
    # decides whether CANN 9.1.x+-only Ascend 950 ops can be built.
    cann_version_value=$(grep -m1 '^Version=' "${cann_version_file}" 2>/dev/null | cut -d'=' -f2 | tr -d '[:space:]' || true)
    IFS='.' read -r cann_major cann_minor _ <<< "${cann_version_value}"
    cann_major=${cann_major//[^0-9]/}
    cann_minor=${cann_minor//[^0-9]/}
    if [ "${cann_major}" = '9' ] && [ "${cann_minor}" = '0' ]; then
        echo "Detected CANN 9.0.x (Version=${cann_version_value}) from ${cann_version_file}."
        ascend_exclude_ops="${cann_91_required_ops}"
        ascendc_ops=$(remove_ops_from_semicolon_list "${ascendc_ops}" "${ascend_exclude_ops}")
        echo "WARNING: Removed CANN 9.1+-only operators (${cann_91_required_ops}) from the operator build list."
        echo "    Reason: these operators rely on Ascend 950 / CANN 9.1.x+ APIs and headers that are"
        echo "            not available in CANN 9.0.x, so they cannot be built on this CANN version."
        echo "    Upgrade to CANN 9.1.x or later and rebuild to include them."
        echo "    Note: for eagle_quant_block_sparse_attention, if 4bit input support is not needed,"
        echo "          you can roll back to the previous version that provides 8bit-only support."
        echo "Build AscendC ops after filtering: ${ascendc_ops}"
    fi
fi
# An empty -n would make build_ascendc_ops.sh fall back to CMake's ALL.
if [ -z "${ascendc_ops}" ]; then
    echo "No compatible AscendC operators remain for ASCEND_OP_NAME=${ASCEND_OP_NAME} with this CANN version." >&2
    exit 1
fi
ascend_compute_unit=${ASCEND_COMPUTE_UNIT:-${default_compute_unit}}
# OpDef files consult this variable while op_build loads the op host .so (see
# IsSocEnabled in norm_rope_concat_def.cpp), so it has to reach op_build's environment
# and not only the CMake cache.
export ASCEND_COMPUTE_UNIT="${ascend_compute_unit}"

function sync_aicpu_ops_to_transformer_vendor(){
    src_cpu_dir="${current_script_dir}/vendors/aie_ascendc/op_impl/cpu"
    dst_cpu_dir="${current_script_dir}/vendors/customize_transformer/op_impl/cpu"

    if [ -d "$src_cpu_dir" ]; then
        echo "Syncing AICPU op_impl from aie_ascendc to customize_transformer..."
        mkdir -p "$dst_cpu_dir"
        cp -a "$src_cpu_dir/." "$dst_cpu_dir/"
    fi
}

function build_ops(){
    ori_path=${PWD}
    cd ${current_script_dir}
    rm -rf vendors
    echo "SKIP_ALL_OPS_PLUGIN_BUILD=${SKIP_ALL_OPS_PLUGIN_BUILD:-0}"
    echo "Build AscendC ops: ${ascendc_ops}"
    echo "Exclude AscendC ops: ${ascend_exclude_ops}"
    echo "Build Ascend compute units: ${ascend_compute_unit}"
    source ${current_script_dir}/build_ascendc_ops.sh -n "${ascendc_ops}" -c "${ascend_compute_unit}" -e "${ascend_exclude_ops}"
    source ${current_script_dir}/build_tik_ops.sh
    sync_aicpu_ops_to_transformer_vendor
    rm -rf ${current_script_dir}/vendors/aie_ascendc/bin
    rm -rf ${current_script_dir}/vendors/customize/bin
    rm -rf ${current_script_dir}/vendors/customize_transformer/bin
    so_files=$(find "${current_script_dir}/vendors" -name "*.so" -type f 2>/dev/null)
    if [ -n "$so_files" ]; then
        echo "Stripping .so files..."
        for so_file in $so_files; do
            if [[ "$so_file" == *"/op_impl/cpu/aicpu_kernel/impl/"* ]]; then
                echo "Skipping AICPU kernel so: $so_file"
                continue
            fi
            strip "$so_file"
        done
    fi
    cd ${current_script_dir}
}

copy_ops() {
    SRC_DIR="${current_script_dir}/vendors"
    DST_DIR="${current_script_dir}/../mindiesd/ops/vendors"

    echo "Source directory: $SRC_DIR"
    echo "Destination directory: $DST_DIR"

    # Check source directory
    if [ ! -d "$SRC_DIR" ]; then
        echo "Error: source directory $SRC_DIR does not exist!"
        return 1
    fi

    # Create destination directory
    mkdir -p "$DST_DIR"

    # (Optional) Clean the target directory
    echo "Cleaning destination directory..."
    rm -rf "${DST_DIR:?}/"*

    echo "Copying all subdirectories under pkg to mindie/ops..."
    for subdir in "$SRC_DIR"/*; do
        if [ -d "$subdir" ]; then
            echo "Copying directory: $subdir → $DST_DIR"
            cp -a "$subdir" "$DST_DIR/"
        fi
    done
    echo "Copy finished!"
}

build_ops
copy_ops

/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
 * MindIE-SD is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#include "kernel_operator.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "eagle_split_norm_rope_concat_v2_ascend950.h"

using namespace AscendC;
using eagle_snrc_v2::NormMode;

template <typename T, NormMode normMode, uint32_t headDim, bool groupedHalf, bool ropeFused, typename Weight>
__aicore__ inline void RunEagle(GM_ADDR qkv, GM_ADDR qw, GM_ADDR kw, GM_ADDR cos, GM_ADDR sin, GM_ADDR query,
    GM_ADDR key, GM_ADDR value, GM_ADDR kCache, const EagleSplitNormRopeConcatV2CommonTilingData &data,
    const uint32_t *sections = nullptr, uint32_t sectionCount = 0) {
    eagle_snrc_v2::EagleSplitNormRopeConcatV2Ascend950<T, normMode, headDim, groupedHalf, ropeFused, Weight> op;
    op.Init(qkv, qw, kw, cos, sin, query, key, value, kCache, data, sections, sectionCount);
    op.Process();
}

#define RUN_STANDARD_WEIGHT(dtype, mode, headDim, fused, weight) \
    GET_TILING_DATA(data, tiling); \
    RunEagle<dtype, mode, headDim, false, fused, weight>( \
        qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, k_cache, data.common)

#define RUN_GROUPED_HALF_WEIGHT(dtype, mode, fused, weight) \
    GET_TILING_DATA_WITH_STRUCT(EagleSplitNormRopeConcatV2GroupedTilingData, data, tiling); \
    RunEagle<dtype, mode, 128, true, fused, weight>(qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, \
        query, key, value, k_cache, data.common, data.sections, data.sectionCount)

#define RUN_STANDARD(dtype, mode, headDim, fused) RUN_STANDARD_WEIGHT(dtype, mode, headDim, fused, dtype)
#define RUN_GROUPED_HALF(dtype, mode, fused) RUN_GROUPED_HALF_WEIGHT(dtype, mode, fused, dtype)

#endif

// Only head_counts and rotary_dim are host metadata. The two index tensors stay in GM.
extern "C" __global__ __aicore__ void eagle_split_norm_rope_concat_v2(GM_ADDR qkv, GM_ADDR head_counts,
    GM_ADDR norm_query_weight, GM_ADDR norm_key_weight, GM_ADDR rope_cos, GM_ADDR rope_sin, GM_ADDR rotary_dim,
    GM_ADDR token_indices, GM_ADDR weight_indices, GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR k_cache,
    GM_ADDR workspace, GM_ADDR tiling) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    // Optional gamma descriptors can share a binary. The host key selects the actual weight type.
#if (ORIG_DTYPE_QKV == DT_BF16) && (ORIG_DTYPE_ROPE_COS == DT_FLOAT)
    if (TILING_KEY_IS(20012)) {
        GET_TILING_DATA_WITH_STRUCT(EagleSplitNormRopeConcatV2IndexedTilingData, data, tiling);
        eagle_snrc_v2::EagleSplitNormRopeConcatV2Ascend950<bfloat16_t, NormMode::Fp32, 128, false, false, float, true>
            op;
        op.Init(qkv, norm_query_weight, norm_key_weight, rope_cos, rope_sin, query, key, value, k_cache, data.common,
            nullptr, 0, token_indices, weight_indices, data.weightGroups, data.tokenBytes, data.groupBytes);
        op.Process();
        return;
    } else if (TILING_KEY_IS(30012)) {
        RUN_STANDARD_WEIGHT(bfloat16_t, NormMode::Fp32, 128, false, float);
        return;
    } else if (TILING_KEY_IS(31012)) {
        RUN_GROUPED_HALF_WEIGHT(bfloat16_t, NormMode::Fp32, false, float);
        return;
    } else if (TILING_KEY_IS(40012)) {
        RUN_STANDARD_WEIGHT(bfloat16_t, NormMode::Fp32, 128, true, float);
        return;
    } else if (TILING_KEY_IS(41012)) {
        RUN_GROUPED_HALF_WEIGHT(bfloat16_t, NormMode::Fp32, true, float);
        return;
    }
#endif
    // A 950 binary is built for one QKV type. The two BF16 phase signatures share the same keys.
#if ORIG_DTYPE_QKV == DT_FLOAT16
    if (TILING_KEY_IS(11)) {
        RUN_STANDARD(half, NormMode::Fp32, 128, false);
    } else if (TILING_KEY_IS(21)) {
        RUN_STANDARD(half, NormMode::Rounded, 128, false);
    } else if (TILING_KEY_IS(111)) {
        RUN_STANDARD(half, NormMode::Fp32, 64, false);
    } else if (TILING_KEY_IS(121)) {
        RUN_STANDARD(half, NormMode::Rounded, 64, false);
    } else if (TILING_KEY_IS(1011)) {
        RUN_GROUPED_HALF(half, NormMode::Fp32, false);
    } else if (TILING_KEY_IS(1021)) {
        RUN_GROUPED_HALF(half, NormMode::Rounded, false);
    } else if (TILING_KEY_IS(10011)) {
        RUN_STANDARD(half, NormMode::Fp32, 128, true);
    } else if (TILING_KEY_IS(10021)) {
        RUN_STANDARD(half, NormMode::Rounded, 128, true);
    } else if (TILING_KEY_IS(10111)) {
        RUN_STANDARD(half, NormMode::Fp32, 64, true);
    } else if (TILING_KEY_IS(10121)) {
        RUN_STANDARD(half, NormMode::Rounded, 64, true);
    } else if (TILING_KEY_IS(11011)) {
        RUN_GROUPED_HALF(half, NormMode::Fp32, true);
    } else if (TILING_KEY_IS(11021)) {
        RUN_GROUPED_HALF(half, NormMode::Rounded, true);
    }
#elif ORIG_DTYPE_QKV == DT_BF16
    if (TILING_KEY_IS(12)) {
        RUN_STANDARD(bfloat16_t, NormMode::Fp32, 128, false);
    } else if (TILING_KEY_IS(22)) {
        RUN_STANDARD(bfloat16_t, NormMode::Rounded, 128, false);
    } else if (TILING_KEY_IS(112)) {
        RUN_STANDARD(bfloat16_t, NormMode::Fp32, 64, false);
    } else if (TILING_KEY_IS(122)) {
        RUN_STANDARD(bfloat16_t, NormMode::Rounded, 64, false);
    } else if (TILING_KEY_IS(1012)) {
        RUN_GROUPED_HALF(bfloat16_t, NormMode::Fp32, false);
    } else if (TILING_KEY_IS(1022)) {
        RUN_GROUPED_HALF(bfloat16_t, NormMode::Rounded, false);
    } else if (TILING_KEY_IS(32)) {
        RUN_STANDARD(bfloat16_t, NormMode::Bf16Gain, 128, false);
    } else if (TILING_KEY_IS(132)) {
        RUN_STANDARD(bfloat16_t, NormMode::Bf16Gain, 64, false);
    } else if (TILING_KEY_IS(1032)) {
        RUN_GROUPED_HALF(bfloat16_t, NormMode::Bf16Gain, false);
    } else if (TILING_KEY_IS(10032)) {
        RUN_STANDARD(bfloat16_t, NormMode::Bf16Gain, 128, true);
    } else if (TILING_KEY_IS(10132)) {
        RUN_STANDARD(bfloat16_t, NormMode::Bf16Gain, 64, true);
    } else if (TILING_KEY_IS(11032)) {
        RUN_GROUPED_HALF(bfloat16_t, NormMode::Bf16Gain, true);
    } else if (TILING_KEY_IS(10012)) {
        RUN_STANDARD(bfloat16_t, NormMode::Fp32, 128, true);
    } else if (TILING_KEY_IS(10022)) {
        RUN_STANDARD(bfloat16_t, NormMode::Rounded, 128, true);
    } else if (TILING_KEY_IS(10112)) {
        RUN_STANDARD(bfloat16_t, NormMode::Fp32, 64, true);
    } else if (TILING_KEY_IS(10122)) {
        RUN_STANDARD(bfloat16_t, NormMode::Rounded, 64, true);
    } else if (TILING_KEY_IS(11012)) {
        RUN_GROUPED_HALF(bfloat16_t, NormMode::Fp32, true);
    } else if (TILING_KEY_IS(11022)) {
        RUN_GROUPED_HALF(bfloat16_t, NormMode::Rounded, true);
    }
#endif
#endif
}

#undef RUN_GROUPED_HALF
#undef RUN_STANDARD
#undef RUN_GROUPED_HALF_WEIGHT
#undef RUN_STANDARD_WEIGHT

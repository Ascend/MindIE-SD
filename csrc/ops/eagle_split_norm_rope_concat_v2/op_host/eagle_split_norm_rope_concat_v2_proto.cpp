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

#include "register/op_impl_registry.h"
#include "eagle_split_norm_rope_concat_v2_shape.h"

namespace ops {
static ge::graphStatus InferEagleSplitNormRopeConcatV2(gert::InferShapeContext *ctx) {
    if (ctx == nullptr || ctx->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 6; ++i) {
        if (i >= 1 && i <= 3) {
            continue;
        }
        if (ctx->GetRequiredInputShape(i) == nullptr) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto *attrs = ctx->GetAttrs();
    const auto *norm = attrs->GetInt(eagle_snrc_v2::NORM_TYPE_ATTR);
    const auto *rope = attrs->GetInt(eagle_snrc_v2::ROPE_TYPE_ATTR);
    const auto *eps = attrs->GetFloat(eagle_snrc_v2::EPS_ATTR);
    const auto *bnsd = attrs->GetBool(eagle_snrc_v2::OUTPUT_BNSD_ATTR);
    const auto *gain = attrs->GetBool(eagle_snrc_v2::NORM_BF16_GAIN_ATTR);
    const auto *mode = attrs->GetInt(eagle_snrc_v2::K_CACHE_MODE_ATTR);
    const auto *heads = ctx->GetOptionalInputTensor(1);
    if (norm == nullptr || rope == nullptr || eps == nullptr || bnsd == nullptr ||
        (ctx->GetOptionalInputShape(1) != nullptr && heads == nullptr) || (*norm != 2 && *norm != 3) ||
        (gain != nullptr && *gain && *norm != 3)) {
        return ge::GRAPH_FAILED;
    }
    int64_t rotaryDim = 0;
    if (ctx->GetOptionalInputShape(eagle_snrc_v2::ROTARY_DIM_INPUT) != nullptr &&
        eagle_snrc_v2::ResolveSectionTensor(ctx->GetOptionalInputTensor(eagle_snrc_v2::ROTARY_DIM_INPUT),
            *ctx->GetRequiredInputShape(0), *rope, rotaryDim) != nullptr) {
        return ge::GRAPH_FAILED;
    }
    eagle_snrc_v2::ShapeInfo info{};
    if (!eagle_snrc_v2::ParseShape(*ctx->GetRequiredInputShape(0), heads, rotaryDim, *rope, *eps, info) ||
        !eagle_snrc_v2::CheckRope(
            *ctx->GetRequiredInputShape(4), *ctx->GetRequiredInputShape(5), info.rotaryDim, info)) {
        return ge::GRAPH_FAILED;
    }
    const auto *tokens = ctx->GetOptionalInputShape(eagle_snrc_v2::TOKEN_INPUT);
    const auto *groups = ctx->GetOptionalInputShape(eagle_snrc_v2::WEIGHT_INDEX_INPUT);
    if (tokens == nullptr && groups != nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (tokens != nullptr &&
        !eagle_snrc_v2::ValidIndexedShape(info, *tokens, groups, *ctx->GetRequiredInputShape(4),
            ctx->GetOptionalInputTensor(eagle_snrc_v2::ROTARY_DIM_INPUT), *norm, *rope, *bnsd,
            attrs->GetBool(eagle_snrc_v2::NORM_OUT_FP32_ATTR), attrs->GetBool(eagle_snrc_v2::ROPE_FUSED_ATTR), gain,
            mode)) {
        return ge::GRAPH_FAILED;
    }
    uint32_t weightGroups = 1;
    for (size_t i = 2; i < 4; ++i) {
        const auto *weight = ctx->GetOptionalInputShape(i);
        if (weight == nullptr) {
            if (*norm == 3) {
                return ge::GRAPH_FAILED;
            }
            continue;
        }
        if (i == 2 && groups != nullptr && weight->GetDimNum() == 2) {
            weightGroups = 3;
        }
        if (!eagle_snrc_v2::ValidWeight(*weight, info.dim, weightGroups)) {
            return ge::GRAPH_FAILED;
        }
    }
    if (mode != nullptr && *mode != 0) {
        auto *cache = ctx->GetOutputShape(eagle_snrc_v2::K_CACHE_OUTPUT);
        if (cache == nullptr ||
            !eagle_snrc_v2::ValidCacheShape(info, ctx->GetOptionalInputTensor(eagle_snrc_v2::ROTARY_DIM_INPUT),
                *ctx->GetRequiredInputShape(4), *mode, *norm, *rope, gain != nullptr && *gain, *bnsd)) {
            return ge::GRAPH_FAILED;
        }
        *cache = {info.seq, info.heads[1], info.dim};
    }
    for (size_t i = 0; i < 3; ++i) {
        auto *out = ctx->GetOutputShape(i);
        if (out == nullptr) {
            return ge::GRAPH_FAILED;
        }
        if (*bnsd) {
            *out = {info.batch, info.heads[i], info.seq, info.dim};
        } else if (!info.batched) {
            *out = {info.seq, info.heads[i], info.dim};
        } else {
            *out = {info.batch, info.seq, info.heads[i], info.dim};
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferEagleSplitNormRopeConcatV2Type(gert::InferDataTypeContext *ctx) {
    if (ctx == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto sectionsType = ctx->GetOptionalInputDataType(eagle_snrc_v2::ROTARY_DIM_INPUT);
    if (sectionsType != ge::DT_UNDEFINED && sectionsType != ge::DT_INT64) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = ctx->GetRequiredInputDataType(0);
    const auto *attrs = ctx->GetAttrs();
    const auto *gain = attrs == nullptr ? nullptr : attrs->GetBool(eagle_snrc_v2::NORM_BF16_GAIN_ATTR);
    const auto *mode = attrs == nullptr ? nullptr : attrs->GetInt(eagle_snrc_v2::K_CACHE_MODE_ATTR);
    if (mode != nullptr && *mode != 0) {
        if (*mode < 1 || *mode > 2 || dtype != ge::DT_BF16 || ctx->GetRequiredInputDataType(4) != ge::DT_FLOAT) {
            return ge::GRAPH_FAILED;
        }
        ctx->SetOutputDataType(eagle_snrc_v2::K_CACHE_OUTPUT, dtype);
    }
    if (gain != nullptr && *gain && dtype != ge::DT_BF16) {
        return ge::GRAPH_FAILED;
    }
    const auto countsType = ctx->GetOptionalInputDataType(1);
    if ((dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) ||
        (countsType != ge::DT_UNDEFINED && countsType != ge::DT_INT64)) {
        return ge::GRAPH_FAILED;
    }
    if (!eagle_snrc_v2::ValidPhaseTypes(dtype, ctx->GetRequiredInputDataType(4), ctx->GetRequiredInputDataType(5))) {
        return ge::GRAPH_FAILED;
    }
    const auto tokens = ctx->GetOptionalInputDataType(eagle_snrc_v2::TOKEN_INPUT);
    const auto groups = ctx->GetOptionalInputDataType(eagle_snrc_v2::WEIGHT_INDEX_INPUT);
    if (!eagle_snrc_v2::ValidIndexTypes(tokens, groups, dtype, ctx->GetRequiredInputDataType(4))) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 2; i < 4; ++i) {
        const auto inputType = ctx->GetOptionalInputDataType(i);
        if (tokens != ge::DT_UNDEFINED ? inputType != ge::DT_FLOAT
                                       : (inputType != ge::DT_UNDEFINED && inputType != dtype)) {
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t i = 0; i < 3; ++i) {
        ctx->SetOutputDataType(i, dtype);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(EagleSplitNormRopeConcatV2)
    .InferShape(InferEagleSplitNormRopeConcatV2)
    .InferDataType(InferEagleSplitNormRopeConcatV2Type)
    .InputsDataDependency({1, eagle_snrc_v2::ROTARY_DIM_INPUT});
} // namespace ops

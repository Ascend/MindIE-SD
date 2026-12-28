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

#include <algorithm>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"
#include "eagle_split_norm_rope_concat_v2_platform.h"
#include "eagle_split_norm_rope_concat_v2_shape.h"
#include "eagle_split_norm_rope_concat_v2_tiling.h"

namespace optiling {
template <typename T> static ge::graphStatus SaveTiling(gert::TilingContext *ctx, T &data) {
    auto *raw = ctx->GetRawTilingData();
    if (raw->GetCapacity() < data.GetDataSize()) {
        OP_LOGE(ctx->GetNodeName(), "Tiling buffer is too small for EagleSplitNormRopeConcatV2.");
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingEagleSplitNormRopeConcatV2(gert::TilingContext *ctx) {
    if (ctx == nullptr || ctx->GetAttrs() == nullptr || ctx->GetPlatformInfo() == nullptr ||
        ctx->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 6; ++i) {
        if (i >= 1 && i <= 3) {
            continue;
        }
        if (ctx->GetRequiredInputShape(i) == nullptr || ctx->GetRequiredInputDesc(i) == nullptr) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto *attrs = ctx->GetAttrs();
    const auto *norm = attrs->GetAttrPointer<int64_t>(eagle_snrc_v2::NORM_TYPE_ATTR);
    const auto *rope = attrs->GetAttrPointer<int64_t>(eagle_snrc_v2::ROPE_TYPE_ATTR);
    const auto *eps = attrs->GetAttrPointer<float>(eagle_snrc_v2::EPS_ATTR);
    const auto *bnsd = attrs->GetAttrPointer<bool>(eagle_snrc_v2::OUTPUT_BNSD_ATTR);
    const auto *normOutFp32 = attrs->GetAttrPointer<bool>(eagle_snrc_v2::NORM_OUT_FP32_ATTR);
    const auto *heads = ctx->GetOptionalInputTensor(1);
    if (norm == nullptr || rope == nullptr || eps == nullptr || bnsd == nullptr ||
        (ctx->GetOptionalInputShape(1) != nullptr && heads == nullptr)) {
        return ge::GRAPH_FAILED;
    }
    if (*norm != 2 && *norm != 3) {
        OP_LOGE(ctx->GetNodeName(), "norm_type must be 2 (RMS_NORM) or 3 (RMS_NORM_AFFINE); got %ld.", *norm);
        return ge::GRAPH_FAILED;
    }
    const auto dtype = ctx->GetRequiredInputDesc(0)->GetDataType();
    if (dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    if (!eagle_snrc_v2::IsAscend950(platform, 0)) {
        OP_LOGE(ctx->GetNodeName(), "EagleSplitNormRopeConcatV2 requires Ascend 950.");
        return ge::GRAPH_FAILED;
    }
    const auto *fused = attrs->GetAttrPointer<bool>(eagle_snrc_v2::ROPE_FUSED_ATTR);
    const bool ropeFused = fused != nullptr && *fused;
    const auto *gain = attrs->GetAttrPointer<bool>(eagle_snrc_v2::NORM_BF16_GAIN_ATTR);
    const bool bf16Gain = gain != nullptr && *gain;
    const auto *mode = attrs->GetAttrPointer<int64_t>(eagle_snrc_v2::K_CACHE_MODE_ATTR);
    const int64_t cacheMode = mode == nullptr ? 0 : *mode;
    if (bf16Gain && (dtype != ge::DT_BF16 || *norm != 3)) {
        OP_LOGE(ctx->GetNodeName(), "norm_bf16_gain requires Ascend 950, BF16 and norm_type=3.");
        return ge::GRAPH_FAILED;
    }
    int64_t rotaryDim = 0;
    const gert::Tensor *sections = nullptr;
    if (ctx->GetOptionalInputShape(eagle_snrc_v2::ROTARY_DIM_INPUT) != nullptr) {
        sections = ctx->GetOptionalInputTensor(eagle_snrc_v2::ROTARY_DIM_INPUT);
        const char *error = eagle_snrc_v2::ResolveSectionTensor(
            sections, ctx->GetRequiredInputShape(0)->GetStorageShape(), *rope, rotaryDim);
        if (error != nullptr) {
            OP_LOGE(ctx->GetNodeName(), "%s", error);
            return ge::GRAPH_FAILED;
        }
    }
    const bool groupedHalf = *rope == 1 && sections != nullptr && sections->GetShapeSize() > 1;
    eagle_snrc_v2::ShapeInfo info{};
    if (!eagle_snrc_v2::ParseShape(
            ctx->GetRequiredInputShape(0)->GetStorageShape(), heads, rotaryDim, *rope, *eps, info) ||
        !eagle_snrc_v2::CheckRope(ctx->GetRequiredInputShape(4)->GetStorageShape(),
            ctx->GetRequiredInputShape(5)->GetStorageShape(), info.rotaryDim, info)) {
        OP_LOGE(ctx->GetNodeName(), "Invalid QKV layout, head counts or RoPE shape/attributes.");
        return ge::GRAPH_FAILED;
    }
    const auto phaseType = ctx->GetRequiredInputDesc(4)->GetDataType();
    const auto *tokenShape = ctx->GetOptionalInputShape(eagle_snrc_v2::TOKEN_INPUT);
    const auto *groupShape = ctx->GetOptionalInputShape(eagle_snrc_v2::WEIGHT_INDEX_INPUT);
    const bool indexed = tokenShape != nullptr;
    const auto *tokenDesc = ctx->GetOptionalInputDesc(eagle_snrc_v2::TOKEN_INPUT);
    const auto *groupDesc = ctx->GetOptionalInputDesc(eagle_snrc_v2::WEIGHT_INDEX_INPUT);
    if (indexed != (tokenDesc != nullptr) || (groupShape != nullptr) != (groupDesc != nullptr) ||
        !eagle_snrc_v2::ValidIndexTypes(indexed ? tokenDesc->GetDataType() : ge::DT_UNDEFINED,
            groupDesc ? groupDesc->GetDataType() : ge::DT_UNDEFINED, dtype, phaseType)) {
        return ge::GRAPH_FAILED;
    }
    if (indexed &&
        !eagle_snrc_v2::ValidIndexedShape(info, tokenShape->GetStorageShape(),
            groupShape ? &groupShape->GetStorageShape() : nullptr, ctx->GetRequiredInputShape(4)->GetStorageShape(),
            sections, *norm, *rope, *bnsd, normOutFp32, fused, gain, mode)) {
        OP_LOGE(ctx->GetNodeName(), "Invalid indexed QKV signature.");
        return ge::GRAPH_FAILED;
    }
    if (cacheMode != 0) {
        const auto *desc = ctx->GetOutputDesc(eagle_snrc_v2::K_CACHE_OUTPUT);
        const auto *shape = ctx->GetOutputShape(eagle_snrc_v2::K_CACHE_OUTPUT);
        if (phaseType != ge::DT_FLOAT || desc == nullptr || desc->GetDataType() != ge::DT_BF16 || shape == nullptr ||
            shape->GetStorageShape().GetDimNum() != 3 || shape->GetStorageShape().GetDim(0) != info.seq ||
            shape->GetStorageShape().GetDim(1) != info.heads[1] || shape->GetStorageShape().GetDim(2) != info.dim ||
            !eagle_snrc_v2::ValidCacheShape(info, sections, ctx->GetRequiredInputShape(4)->GetStorageShape(), cacheMode,
                *norm, *rope, bf16Gain, *bnsd)) {
            OP_LOGE(ctx->GetNodeName(), "Invalid Pro K cache mode, input signature or output.");
            return ge::GRAPH_FAILED;
        }
    }
    if (!eagle_snrc_v2::ValidPhaseTypes(dtype, phaseType, ctx->GetRequiredInputDesc(5)->GetDataType())) {
        return ge::GRAPH_FAILED;
    }
    const auto *queryDesc = ctx->GetOptionalInputDesc(2);
    const auto *keyDesc = ctx->GetOptionalInputDesc(3);
    const auto queryType = queryDesc ? queryDesc->GetDataType() : ge::DT_UNDEFINED;
    const auto keyType = keyDesc ? keyDesc->GetDataType() : ge::DT_UNDEFINED;
    if (!eagle_snrc_v2::ValidWeightTypes(dtype, phaseType, queryType, keyType, indexed)) {
        return ge::GRAPH_FAILED;
    }
    const bool fp32Weights = queryType == ge::DT_FLOAT;
    if (fp32Weights && !indexed &&
        (info.layout != eagle_snrc_v2::InputLayout::Packed || info.dim != 128 || *norm != 3 || !normOutFp32 ||
            !*normOutFp32 || bf16Gain || cacheMode != 0)) {
        OP_LOGE(ctx->GetNodeName(), "FP32 weights require packed D=128 and FP32 weighted RMSNorm.");
        return ge::GRAPH_FAILED;
    }
    uint32_t weightGroups = 1;
    for (size_t i = 2; i < 4; ++i) {
        const auto *desc = ctx->GetOptionalInputDesc(i);
        const auto *shapePtr = ctx->GetOptionalInputShape(i);
        if (desc == nullptr || shapePtr == nullptr) {
            if (*norm == 3) {
                OP_LOGE(ctx->GetNodeName(), "Both norm weights are required for norm_type=3.");
                return ge::GRAPH_FAILED;
            }
            continue;
        }
        const auto &shape = shapePtr->GetStorageShape();
        if (i == 2 && groupShape != nullptr && shape.GetDimNum() == 2) {
            weightGroups = 3;
        }
        if (!eagle_snrc_v2::ValidWeight(shape, info.dim, weightGroups)) {
            return ge::GRAPH_FAILED;
        }
    }
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const bool shortHead = info.dim == 64;
    const uint32_t cores = platform.GetCoreNumAiv();
    const int64_t tasks = info.batch * info.seq;
    const uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(cores, tasks));
    if (blockDim == 0) {
        OP_LOGE(ctx->GetNodeName(), "No AIV cores available for tiling.");
        return ge::GRAPH_FAILED;
    }
    const uint32_t phaseBytes = phaseType == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t);
    eagle_snrc_v2::TilePlan950 plan{};
    // Each core processes a contiguous token interval, restarting the cache at batch boundaries.
    const uint32_t maxSpan = std::min(info.seq, (tasks + blockDim - 1) / blockDim);
    const bool planned = indexed ? eagle_snrc_v2::Build950IndexedPlan(ubBytes, maxSpan, weightGroups, plan)
                                 : eagle_snrc_v2::Build950Plan(info.heads[0], info.heads[1], info.heads[2],
                                       info.ropeWidth, ubBytes, plan, info.dim, phaseBytes, maxSpan, fp32Weights);
    if (!planned) {
        OP_LOGE(ctx->GetNodeName(), "Cannot fit QKV tiles and RoPE cache in UB: cores=%u, query=%llu, available=%llu.",
            cores, static_cast<unsigned long long>(ubBytes), static_cast<unsigned long long>(plan.available));
        return ge::GRAPH_FAILED;
    }
    // Equal heads share one token tile. Avoid Q/K tails at phase boundaries if the
    // aligned window does not add a phase reload for either core interval size.
    if (plan.cacheSlots > 1 && info.layout != eagle_snrc_v2::InputLayout::Packed && info.batch == 1) {
        const uint32_t aligned = plan.cacheTokens / plan.qTokens * plan.qTokens;
        const auto sameWindows = [&](int64_t tokens) {
            return (tokens - 1) / aligned == (tokens - 1) / plan.cacheTokens;
        };
        if (aligned > 0 && sameWindows(info.seq / blockDim) && sameWindows((info.seq + blockDim - 1) / blockDim)) {
            const uint32_t stride = shortHead ? info.dim : info.ropeWidth;
            plan.required -= (plan.cacheTokens - aligned) * plan.cacheSlots * 2 * stride * phaseBytes;
            plan.cacheTokens = aligned;
        }
    }
    OP_LOGD(ctx->GetNodeName(),
        "is950=1, UB query=%llu, required=%llu, available=%llu, AIV=%u, tasks=%lld, blockDim=%u.",
        static_cast<unsigned long long>(ubBytes), static_cast<unsigned long long>(plan.required),
        static_cast<unsigned long long>(plan.available), cores, static_cast<long long>(tasks), blockDim);
    ctx->SetBlockDim(blockDim);
    const uint64_t dtypeKey = dtype == ge::DT_FLOAT16 ? 11 : 12;
    // BF16 gain always rounds twice, independently of norm_out_fp32.
    const uint64_t precisionKey = bf16Gain ? 32 : (normOutFp32 != nullptr && *normOutFp32 ? dtypeKey : dtypeKey + 10);
    const uint64_t tilingKey =
        precisionKey + (shortHead ? 100 : 0) + (groupedHalf ? 1000 : 0) + (ropeFused ? 10000 : 0);
    // Optional weight types can share a binary. Select FP32 gamma independently of the phase dtype.
    const uint64_t packedKey = tilingKey + (fp32Weights ? 30000 : 0);
    ctx->SetTilingKey(indexed ? 20012 : packedKey);
    auto *workspace = ctx->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
    OP_LOGD(ctx->GetNodeName(),
        "EAGLE950_TILE C=%u Tq=%u Tk=%u Tv=%u cacheTokens=%u cacheSlots=%u phaseBytes=%u UB=%llu/%llu.",
        plan.targetRows, plan.qTokens, plan.kTokens, plan.vTokens, plan.cacheTokens, plan.cacheSlots, phaseBytes,
        static_cast<unsigned long long>(plan.required), static_cast<unsigned long long>(plan.available));
    // A successful Host tiling record; this is not device-object execution evidence.
    OP_LOGD(ctx->GetNodeName(),
        "EAGLE950_HOST_ROUTE b=%lld s=%lld q=%lld k=%lld v=%lld R=%u W=%u rope=%lld norm=%lld "
        "bnsd=%u dtype=%s route=Ascend950 END_EAGLE_ROUTE",
        static_cast<long long>(info.batch), static_cast<long long>(info.seq), static_cast<long long>(info.heads[0]),
        static_cast<long long>(info.heads[1]), static_cast<long long>(info.heads[2]),
        static_cast<unsigned>(info.rotaryDim), static_cast<unsigned>(info.ropeWidth), static_cast<long long>(*rope),
        static_cast<long long>(*norm), static_cast<unsigned>(*bnsd), dtype == ge::DT_BF16 ? "BF16" : "FP16");
    const auto fillCommon = [&](EagleSplitNormRopeConcatV2CommonTilingData &data) {
        data.set_batch(info.batch);
        data.set_seq(info.seq);
        data.set_qHeads(info.heads[0]);
        data.set_kHeads(info.heads[1]);
        data.set_vHeads(info.heads[2]);
        data.set_rotaryDim(info.rotaryDim);
        data.set_ropeWidth(info.ropeWidth);
        data.set_ropeType(*rope);
        data.set_normType(*norm);
        data.set_ropeBatch(info.ropeBatch);
        data.set_outputBnsd(*bnsd ? 1 : 0);
        data.set_inputLayout(static_cast<uint32_t>(info.layout));
        data.set_eps(*eps);
        data.set_tokenTileQ(plan.qTokens);
        data.set_tokenTileK(plan.kTokens);
        data.set_tokenTileV(plan.vTokens);
        data.set_ropeCacheTokens(plan.cacheTokens);
        data.set_ropeCacheSlots(plan.cacheSlots);
        data.set_kCacheMode(static_cast<uint32_t>(cacheMode));
    };
    if (indexed) {
        EagleSplitNormRopeConcatV2IndexedTilingData data;
        fillCommon(data.common);
        data.set_weightGroups(weightGroups);
        data.set_tokenBytes(tokenDesc->GetDataType() == ge::DT_INT64 ? 8 : 4);
        data.set_groupBytes(groupDesc && groupDesc->GetDataType() == ge::DT_INT64 ? 8 : 4);
        return SaveTiling(ctx, data);
    }
    if (!groupedHalf) {
        EagleSplitNormRopeConcatV2TilingData data;
        fillCommon(data.common);
        return SaveTiling(ctx, data);
    }
    EagleSplitNormRopeConcatV2GroupedTilingData grouped;
    fillCommon(grouped.common);
    const uint32_t count = static_cast<uint32_t>(sections->GetShapeSize());
    const auto *widths = sections->GetData<int64_t>();
    uint32_t values[eagle_snrc_v2::MAX_SECTIONS] = {};
    for (uint32_t i = 0; i < count; ++i) {
        values[i] = static_cast<uint32_t>(widths[i]);
    }
    grouped.set_sectionCount(count);
    grouped.set_sections(values);
    return SaveTiling(ctx, grouped);
}

IMPL_OP_OPTILING(EagleSplitNormRopeConcatV2)
    .Tiling(TilingEagleSplitNormRopeConcatV2)
    .TilingInputsDataDependency({1, eagle_snrc_v2::ROTARY_DIM_INPUT});
} // namespace optiling

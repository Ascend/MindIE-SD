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
#include "eagle_rms_norm_indexed_scale_shift_tiling.h"

#include <cmath>
#include <cstdint>
#include <limits>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr const char *OP_NAME = "EagleRmsNormIndexedScaleShift";
constexpr uint32_t MAX_HIDDEN = 8192;
constexpr uint32_t UB_BUDGET = 248 * 1024;
constexpr uint32_t ROW_ALIGNMENT = 128;
constexpr uint32_t X_SLOTS = 3;

bool HasShape(gert::TilingContext *context, size_t input, int64_t first, int64_t second = -1) {
    const auto *storage = context->GetInputShape(input);
    if (storage == nullptr) {
        return false;
    }
    const auto &shape = storage->GetStorageShape();
    return shape.GetDimNum() == (second < 0 ? 1U : 2U) && shape.GetDim(0) == first &&
        (second < 0 || shape.GetDim(1) == second);
}
} // namespace

static ge::graphStatus Tiling(gert::TilingContext *context) {
    if (context == nullptr || context->GetPlatformInfo() == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputShape(0) == nullptr || context->GetInputShape(2) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &x = context->GetInputShape(0)->GetOriginShape();
    const auto &shift = context->GetInputShape(2)->GetStorageShape();
    if (x.GetDimNum() != 2 || shift.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rows = x.GetDim(0);
    const int64_t hidden = x.GetDim(1);
    const int64_t groups = shift.GetDim(0);
    if (rows < 0 || hidden < 1 || hidden > MAX_HIDDEN || groups < 1 || !HasShape(context, 1, hidden) ||
        !HasShape(context, 2, groups, hidden) || !HasShape(context, 3, groups, hidden) || !HasShape(context, 4, rows)) {
        OP_LOGE(OP_NAME, "Expected x[N,H], weight[H], shift/scale[K,H], indices[N]; N>=0, K>=1, 1<=H<=%u.",
            static_cast<unsigned int>(MAX_HIDDEN));
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 4; ++i) {
        const auto *desc = context->GetInputDesc(i);
        if (desc == nullptr || desc->GetDataType() != ge::DT_BF16 || desc->GetStorageFormat() != ge::FORMAT_ND) {
            OP_LOGE(OP_NAME, "x, weight, shift and scale must be BF16 ND.");
            return ge::GRAPH_FAILED;
        }
    }
    const auto *indexDesc = context->GetInputDesc(4);
    const auto *outputDesc = context->GetOutputDesc(0);
    if (indexDesc == nullptr || indexDesc->GetStorageFormat() != ge::FORMAT_ND ||
        (indexDesc->GetDataType() != ge::DT_INT32 && indexDesc->GetDataType() != ge::DT_INT64) ||
        outputDesc == nullptr || outputDesc->GetDataType() != ge::DT_BF16 ||
        outputDesc->GetStorageFormat() != ge::FORMAT_ND) {
        return ge::GRAPH_FAILED;
    }
    const auto *eps = context->GetAttrs()->GetAttrPointer<float>(0);
    if (eps == nullptr || !std::isfinite(*eps) || *eps <= 0.0f) {
        OP_LOGE(OP_NAME, "eps must be finite and positive.");
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    if (platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND950) {
        OP_LOGE(OP_NAME, "Only A5 (ascend950 / dav-3510) is supported.");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const uint32_t aivCount = platform.GetCoreNumAiv();
    const auto maxOffset = std::numeric_limits<int64_t>::max();
    int64_t xRowStride = hidden;
    const auto *stride = context->GetInputStride(0);
    if (stride != nullptr && stride->GetDimNum() != 0) {
        if (stride->GetDimNum() != 2 || (hidden > 1 && stride->GetStride(1) != 1)) {
            OP_LOGE(OP_NAME, "Expected x to have contiguous rows.");
            return ge::GRAPH_FAILED;
        }
        xRowStride = stride->GetStride(0);
    }
    if (aivCount == 0 || rows > maxOffset / 2 / hidden || groups > maxOffset / 2 / hidden || xRowStride < 0 ||
        (rows > 1 && xRowStride > (maxOffset / 2 - hidden) / (rows - 1)) ||
        rows > maxOffset / static_cast<int64_t>(sizeof(int64_t))) {
        OP_LOGE(OP_NAME, "Invalid GM byte range or no available AIV cores.");
        return ge::GRAPH_FAILED;
    }
    const uint32_t aligned = (static_cast<uint32_t>(hidden) + ROW_ALIGNMENT - 1) / ROW_ALIGNMENT * ROW_ALIGNMENT;
    const uint32_t floatRowBytes = aligned * sizeof(float);
    const uint32_t bf16RowBytes = aligned * sizeof(uint16_t);
    // One arena: FP32 weight/work rows, three BF16 X slots, then two BF16 slots each for scale/shift/Y.
    // The work row holds FP32 X first, then normalized X; its storage is reused.
    const uint32_t weightOffset = 0;
    const uint32_t normOffset = weightOffset + floatRowBytes;
    const uint32_t xOffset = normOffset + floatRowBytes;
    const uint32_t scaleOffset = xOffset + X_SLOTS * bf16RowBytes;
    const uint32_t shiftOffset = scaleOffset + 2 * bf16RowBytes;
    const uint32_t yOffset = shiftOffset + 2 * bf16RowBytes;
    const uint32_t arenaBytes = yOffset + 2 * bf16RowBytes;
    if (arenaBytes > UB_BUDGET || arenaBytes > ubBytes) {
        OP_LOGE(OP_NAME, "Insufficient UB for the row buffers.");
        return ge::GRAPH_FAILED;
    }
    const uint32_t usedCores =
        rows == 0 ? 1U : (rows < static_cast<int64_t>(aivCount) ? static_cast<uint32_t>(rows) : aivCount);
    EagleRmsNormIndexedScaleShiftTilingData data;
    data.set_usedCores(usedCores);
    data.set_rowsPerCore(rows / usedCores);
    data.set_extraCoreCount(rows % usedCores);
    data.set_indexedRows(groups);
    data.set_xRowStride(xRowStride);
    data.set_hiddenSize(static_cast<uint32_t>(hidden));
    data.set_alignedSize(aligned);
    data.set_weightOffset(weightOffset);
    data.set_normOffset(normOffset);
    data.set_xOffset(xOffset);
    data.set_scaleOffset(scaleOffset);
    data.set_shiftOffset(shiftOffset);
    data.set_yOffset(yOffset);
    data.set_arenaBytes(arenaBytes);
    data.set_eps(*eps);
    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < data.GetDataSize() ||
        workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(usedCores);
    context->SetTilingKey(indexDesc->GetDataType() == ge::DT_INT32 ? 0 : 1);
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    workspace[0] = 0; // No inter-core reduction or GM intermediate.
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(EagleRmsNormIndexedScaleShift).Tiling(Tiling);
} // namespace optiling

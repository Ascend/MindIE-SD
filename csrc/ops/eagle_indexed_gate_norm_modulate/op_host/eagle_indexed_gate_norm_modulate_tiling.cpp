/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */
#include "eagle_indexed_gate_norm_modulate_tiling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr const char *OP_NAME = "EagleIndexedGateNormModulate";
// Keep 8 KiB API reserve and 256 B system area; count explicit scratch separately.
constexpr uint64_t UB_RESERVE = 8192 + 256;
constexpr uint64_t BYTES_PER_COLUMN = 46;
constexpr uint64_t TILED_BYTES_PER_COLUMN = 24;
constexpr uint32_t REG_API_KEY_950 = 4;

// Keep the Host buildable with older 910B SDKs that do not expose the 3510 enum.
template <typename Platform, typename Arch = decltype(std::declval<Platform &>().GetCurNpuArch())>
auto IsAscend950(Platform &platform, int) -> decltype(Arch::DAV_3510, bool()) {
    return platform.GetCurNpuArch() == Arch::DAV_3510;
}

template <typename Platform> bool IsAscend950(Platform &platform, long) {
    constexpr uint32_t socVersion950 = 4; // Same SoC code as Eagle block sparse attention.
    return static_cast<uint32_t>(platform.GetSocVersion()) == socVersion950;
}

bool HasShape(gert::TilingContext *context, size_t input, int64_t first, int64_t second = -1) {
    const auto *storage = context->GetInputShape(input);
    if (storage == nullptr) {
        return false;
    }
    const auto &shape = storage->GetStorageShape();
    return shape.GetDimNum() == (second < 0 ? 1U : 2U) && shape.GetDim(0) == first &&
        (second < 0 || shape.GetDim(1) == second);
}

// AutoContiguous presents a dense ND table. Its full column count is the GM row stride.
bool GetTableLayout(gert::TilingContext *context, size_t input, size_t attr, int64_t rows, int64_t hidden,
    int64_t &stride, int64_t &colStart) {
    const auto *table = context->GetInputShape(input);
    if (table == nullptr || table->GetStorageShape().GetDimNum() != 2 || table->GetStorageShape().GetDim(0) != rows) {
        return false;
    }
    stride = table->GetStorageShape().GetDim(1);
    const auto *start = context->GetAttrs()->GetAttrPointer<int64_t>(attr);
    colStart = start == nullptr ? 0 : *start;
    return stride >= hidden && colStart >= 0 && colStart <= stride - hidden &&
        rows <= std::numeric_limits<int64_t>::max() / stride;
}
} // namespace

static ge::graphStatus Tiling(gert::TilingContext *context) {
    if (context == nullptr || context->GetPlatformInfo() == nullptr || context->GetAttrs() == nullptr ||
        context->GetInputShape(0) == nullptr || context->GetInputShape(1) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &residual = context->GetInputShape(0)->GetStorageShape();
    const auto &gate = context->GetInputShape(1)->GetStorageShape();
    if (residual.GetDimNum() != 2 || gate.GetDimNum() != 2) {
        OP_LOGE(OP_NAME, "residual and gate must be rank 2.");
        return ge::GRAPH_FAILED;
    }
    const int64_t rows = residual.GetDim(0);
    const int64_t hidden = residual.GetDim(1);
    const int64_t indexedRows = gate.GetDim(0);
    int64_t gateStride, shiftStride, scaleStride, gateStart, shiftStart, scaleStart;
    if (rows < 0 || hidden < 1 || hidden > 7168 || indexedRows < 1 ||
        rows > std::numeric_limits<int64_t>::max() / hidden ||
        !GetTableLayout(context, 1, 3, indexedRows, hidden, gateStride, gateStart) ||
        !GetTableLayout(context, 4, 4, indexedRows, hidden, shiftStride, shiftStart) ||
        !GetTableLayout(context, 5, 5, indexedRows, hidden, scaleStride, scaleStart) ||
        !HasShape(context, 2, rows, hidden) || !HasShape(context, 3, hidden) || !HasShape(context, 6, rows)) {
        OP_LOGE(OP_NAME,
            "Expected residual/branch[N,D], weight[D], indices[N], and a valid D-column slice in each "
            "gate/shift/scale table with K rows; N >= 0, K >= 1 and 1 <= D <= 7168.");
        return ge::GRAPH_FAILED;
    }
    const auto *eps = context->GetAttrs()->GetAttrPointer<float>(0);
    const auto *outputDtype = context->GetAttrs()->GetAttrPointer<int64_t>(1);
    if (eps == nullptr || !std::isfinite(*eps) || *eps <= 0 || outputDtype == nullptr ||
        (*outputDtype != 0 && *outputDtype != 1) || context->GetInputDesc(0) == nullptr) {
        OP_LOGE(OP_NAME, "eps must be finite and positive; output_dtype must be 0 (FP16) or 1 (BF16).");
        return ge::GRAPH_FAILED;
    }
    const auto inputDtype = context->GetInputDesc(0)->GetDataType();
    if (inputDtype != ge::DT_FLOAT16 && inputDtype != ge::DT_BF16) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 6; ++i) {
        if (context->GetInputDesc(i) == nullptr || context->GetInputDesc(i)->GetDataType() != inputDtype) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto *indexDesc = context->GetInputDesc(6);
    if (indexDesc == nullptr ||
        (indexDesc->GetDataType() != ge::DT_INT32 && indexDesc->GetDataType() != ge::DT_INT64)) {
        return ge::GRAPH_FAILED;
    }
    const auto expectedOutput = *outputDtype == 0 ? ge::DT_FLOAT16 : ge::DT_BF16;
    for (size_t i = 0; i < 2; ++i) {
        if (context->GetOutputDesc(i) == nullptr || context->GetOutputDesc(i)->GetDataType() != expectedOutput) {
            return ge::GRAPH_FAILED;
        }
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const auto coreCount = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const uint32_t aligned = static_cast<uint32_t>((hidden + 127) / 128 * 128);
    const bool is950 = IsAscend950(platform, 0);
    uint32_t tilingKey;
    uint64_t requiredUb;
    if (is950) {
        // Resident weight and two slots each for five inputs and two outputs, all 16-bit.
        constexpr uint64_t bytesPerColumn = (1 + 2 * 5 + 2 * 2) * sizeof(uint16_t);
        requiredUb = bytesPerColumn * aligned + UB_RESERVE;
        tilingKey = REG_API_KEY_950;
    } else {
        const bool tiled = hidden > 3968;
        // Five full-row raw inputs with branch/scale and residual/shift FP32 tile reuse.
        const uint64_t tileSize = hidden <= 6144 ? 3072 : (hidden <= 6656 ? 2048 : 1024);
        const uint64_t scratchBytes = tiled ? 1056 : 288;
        const uint64_t tileBytes = 3 * sizeof(float) * tileSize;
        const uint64_t vectorBytes = tiled ? TILED_BYTES_PER_COLUMN * aligned + tileBytes : BYTES_PER_COLUMN * aligned;
        requiredUb = vectorBytes + scratchBytes + UB_RESERVE;
        tilingKey = !tiled ? 0 : (hidden <= 6144 ? 3 : (hidden <= 6656 ? 1 : 2));
    }
    if (coreCount == 0 || requiredUb > ubBytes) {
        OP_LOGE(OP_NAME, "Insufficient AIV or UB: key=%u cores=%u required=%llu available=%llu.", tilingKey,
            static_cast<uint32_t>(coreCount), static_cast<unsigned long long>(requiredUb),
            static_cast<unsigned long long>(ubBytes));
        return ge::GRAPH_FAILED;
    }
    const uint32_t usedCores = static_cast<uint32_t>(std::min<int64_t>(std::max<int64_t>(rows, 1), coreCount));
    EagleIndexedGateNormModulateTilingData data;
    data.set_rows(rows);
    data.set_indexedRows(indexedRows);
    data.set_gateRowStride(gateStride);
    data.set_shiftRowStride(shiftStride);
    data.set_scaleRowStride(scaleStride);
    data.set_gateColStart(gateStart);
    data.set_shiftColStart(shiftStart);
    data.set_scaleColStart(scaleStart);
    const auto *normInFp32 = context->GetAttrs()->GetAttrPointer<bool>(2);
    data.set_normInFp32(normInFp32 != nullptr && *normInFp32);
    const auto *normOutFp32 = context->GetAttrs()->GetAttrPointer<bool>(6);
    data.set_normOutFp32(normOutFp32 == nullptr || *normOutFp32);
    data.set_hiddenSize(static_cast<uint32_t>(hidden));
    data.set_alignedSize(aligned);
    data.set_usedCores(usedCores);
    data.set_eps(*eps);
    data.set_inverseHidden(1.0f / static_cast<float>(hidden));
    context->SetBlockDim(usedCores);
    context->SetTilingKey(tilingKey);
    auto *raw = context->GetRawTilingData();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetCapacity() < data.GetDataSize() || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    workspace[0] = 0;
    OP_LOGD(OP_NAME, "key=%u rows=%lld hidden=%u aligned=%u usedCores=%u UB=%llu/%llu.", tilingKey,
        static_cast<long long>(rows), static_cast<uint32_t>(hidden), aligned, usedCores,
        static_cast<unsigned long long>(requiredUb), static_cast<unsigned long long>(ubBytes));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(EagleIndexedGateNormModulate).Tiling(Tiling);
} // namespace optiling

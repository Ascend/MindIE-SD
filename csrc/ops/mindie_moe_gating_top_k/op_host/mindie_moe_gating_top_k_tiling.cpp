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
#include <cmath>
#include <cstdint>
#include <limits>
#include "mindie_moe_gating_top_k_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace optiling {
namespace {
constexpr uint32_t kMaxGroups = 32;
constexpr int32_t kMaxTopK = 64;
constexpr int64_t kTileM = 128;
constexpr uint64_t kDynUBufSizeBytes = 221184;
constexpr size_t kNumIntAttrs = 9;
constexpr size_t kAttrIdxRouteScale = 9;
constexpr size_t kAttrIdxNormEps = 10;

bool ReadInt32Attr(const gert::RuntimeAttrs *attrs, size_t idx, int32_t &out) {
    const int64_t *ptr = attrs->GetAttrPointer<int64_t>(idx);
    if (ptr == nullptr || *ptr < 0 || *ptr > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = static_cast<int32_t>(*ptr);
    return true;
}

bool ReadFloatAttr(const gert::RuntimeAttrs *attrs, size_t idx, float &out) {
    const float *ptr = attrs->GetAttrPointer<float>(idx);
    if (ptr == nullptr || !std::isfinite(*ptr)) {
        return false;
    }
    out = *ptr;
    return true;
}

bool CheckedMulInt32(int64_t a, int64_t b, int64_t &out) {
    constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
    if (a < 0 || b < 0 || (a != 0 && b > kMaxI32 / a)) {
        return false;
    }
    out = a * b;
    return true;
}

bool HasShape2DOr3D(
    const gert::StorageShape *storage, int64_t d0_2d, int64_t d1_2d, int64_t d0_3d, int64_t d1_3d, int64_t d2_3d) {
    if (storage == nullptr) {
        return false;
    }
    const gert::Shape &shape = storage->GetStorageShape();
    if (shape.GetDimNum() == 2U) {
        return shape.GetDim(0) == d0_2d && shape.GetDim(1) == d1_2d;
    }
    if (shape.GetDimNum() == 3U) {
        return shape.GetDim(0) == d0_3d && shape.GetDim(1) == d1_3d && shape.GetDim(2) == d2_3d;
    }
    return false;
}

bool HasBiasShape(const gert::StorageShape *storage, int64_t H, int64_t E, int64_t he) {
    if (storage == nullptr) {
        return false;
    }
    const gert::Shape &shape = storage->GetStorageShape();
    if (shape.GetDimNum() == 1U) {
        return shape.GetDim(0) == he;
    }
    if (shape.GetDimNum() == 2U) {
        return (shape.GetDim(0) == 1 && shape.GetDim(1) == he) || (shape.GetDim(0) == H && shape.GetDim(1) == E);
    }
    return false;
}

bool HasNonEmptyPlaceholderShape(const gert::StorageShape *storage) {
    if (storage == nullptr) {
        return false;
    }
    const gert::Shape &shape = storage->GetStorageShape();
    if (shape.GetDimNum() == 0U) {
        return false;
    }
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) <= 0) {
            return false;
        }
    }
    return true;
}

ge::graphStatus TilingFunc(gert::TilingContext *context) {
    if (context == nullptr || context->GetPlatformInfo() == nullptr || context->GetAttrs() == nullptr ||
        context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC ascendcPlatform(context->GetPlatformInfo());
    const uint32_t coreNum = std::min(ascendcPlatform.GetCoreNumAic(), ascendcPlatform.GetCoreNumAiv() / 2);

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    int32_t ivals[kNumIntAttrs];
    for (size_t i = 0; i < kNumIntAttrs; ++i) {
        if (!ReadInt32Attr(attrs, i, ivals[i])) {
            return ge::GRAPH_FAILED;
        }
    }

    float routeScale = 0.0f;
    float normEps = 0.0f;
    if (!ReadFloatAttr(attrs, kAttrIdxRouteScale, routeScale) || !ReadFloatAttr(attrs, kAttrIdxNormEps, normEps) ||
        normEps <= 0.0f) {
        return ge::GRAPH_FAILED;
    }

    const int32_t G = ivals[0];
    const int32_t S = ivals[1];
    const int32_t H = ivals[2];
    const int32_t D = ivals[3];
    const int32_t E = ivals[4];
    const int32_t K = ivals[5];
    const int32_t hasGateLo = ivals[6];
    const int32_t hasBias = ivals[7];
    const int32_t routeNorm = ivals[8];

    if (coreNum == 0 || G <= 0 || static_cast<uint32_t>(G) > coreNum || static_cast<uint32_t>(G) > kMaxGroups ||
        S <= 0 || H <= 0 || D <= 0 || E <= 0 || K <= 0 || K > std::min(E, kMaxTopK) ||
        (hasGateLo != 0 && hasGateLo != 1) || (hasBias != 0 && hasBias != 1) || (routeNorm != 0 && routeNorm != 1)) {
        return ge::GRAPH_FAILED;
    }

    int64_t hd = 0;
    int64_t shd = 0;
    int64_t he = 0;
    int64_t hed = 0;
    int64_t hs = 0;
    int64_t hsk = 0;
    int64_t tTotal = 0;
    const int64_t tilesPerH = (static_cast<int64_t>(S) + kTileM - 1) / kTileM;
    if (!CheckedMulInt32(H, D, hd) || !CheckedMulInt32(S, hd, shd) || !CheckedMulInt32(H, E, he) ||
        !CheckedMulInt32(he, D, hed) || !CheckedMulInt32(H, S, hs) || !CheckedMulInt32(hs, K, hsk) ||
        !CheckedMulInt32(H, tilesPerH, tTotal)) {
        return ge::GRAPH_FAILED;
    }

    const bool gateLoOk = (hasGateLo == 1) ? HasShape2DOr3D(context->GetInputShape(2), he, D, H, E, D)
                                           : HasNonEmptyPlaceholderShape(context->GetInputShape(2));
    const bool biasOk = (hasBias == 1) ? HasBiasShape(context->GetInputShape(3), H, E, he)
                                       : HasNonEmptyPlaceholderShape(context->GetInputShape(3));
    if (!HasShape2DOr3D(context->GetInputShape(0), S, hd, S, H, D) ||
        !HasShape2DOr3D(context->GetInputShape(1), he, D, H, E, D) || !gateLoOk || !biasOk ||
        !HasShape2DOr3D(context->GetOutputShape(0), hs, K, H, S, K) ||
        !HasShape2DOr3D(context->GetOutputShape(1), hs, K, H, S, K)) {
        return ge::GRAPH_FAILED;
    }

    MindieMoeGatingTopKTilingData tiling;
    tiling.set_G(G);
    tiling.set_S(S);
    tiling.set_H(H);
    tiling.set_D(D);
    tiling.set_E(E);
    tiling.set_K(K);
    tiling.set_HD(static_cast<int32_t>(hd));
    tiling.set_has_gate_lo(hasGateLo);
    tiling.set_has_bias(hasBias);
    tiling.set_route_norm(routeNorm);
    tiling.set_route_scale(routeScale);
    tiling.set_norm_eps(normEps);

    if (context->GetRawTilingData()->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }

    // Direct L0C -> UB handoff requires 0 bytes of user GM workspace.
    constexpr size_t userWorkspaceSize = 0;
    const size_t sysWorkspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = userWorkspaceSize + sysWorkspaceSize;

    context->SetBlockDim(static_cast<uint32_t>(G));
    if (context->SetScheduleMode(1U) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    context->SetDynUBufSize(kDynUBufSizeBytes);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_OPTILING(MindieMoeGatingTopK).Tiling(TilingFunc);
} // namespace optiling

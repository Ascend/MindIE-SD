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

#include <cstdint>
#include <limits>
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t kAttrIdxH = 4;
constexpr size_t kAttrIdxS = 5;
constexpr size_t kAttrIdxSPadTopk = 11;
constexpr size_t kAttrIdxNCap = 12;
constexpr size_t kAttrIdxTCap = 13;
constexpr size_t kAttrIdxHDhead = 14;
constexpr size_t kAttrIdxMShBuf = 18;
constexpr size_t kAttrIdxShWsSlots = 23;
constexpr size_t kAttrIdxDHiddenSh = 27;

constexpr int64_t kDHead = 512;
constexpr int64_t kDimAlign = 256;
constexpr int64_t kShWsSlotRows = 128;
constexpr int64_t kShWsCols = 128;
constexpr int64_t kTileSchedCols = 4;
constexpr int64_t kMetaOutCols = 16;

bool ReadPositiveInt64(const gert::RuntimeAttrs *attrs, size_t idx, int64_t &out) {
    const int64_t *ptr = attrs->GetAttrPointer<int64_t>(idx);
    if (ptr == nullptr || *ptr <= 0 || *ptr > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = *ptr;
    return true;
}

bool SetShape2D(gert::InferShapeContext *context, size_t outIdx, int64_t d0, int64_t d1) {
    gert::Shape *shape = context->GetOutputShape(outIdx);
    if (shape == nullptr) {
        return false;
    }
    shape->SetDimNum(0);
    shape->AppendDim(d0);
    shape->AppendDim(d1);
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext *context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    int64_t H = 0;
    int64_t S = 0;
    int64_t sPadTopk = 0;
    int64_t nCap = 0;
    int64_t tCap = 0;
    int64_t hDhead = 0;
    int64_t mShBuf = 0;
    int64_t shWsSlots = 0;
    int64_t dHiddenSh = 0;
    if (!ReadPositiveInt64(attrs, kAttrIdxH, H) || !ReadPositiveInt64(attrs, kAttrIdxS, S) ||
        !ReadPositiveInt64(attrs, kAttrIdxSPadTopk, sPadTopk) || !ReadPositiveInt64(attrs, kAttrIdxNCap, nCap) ||
        !ReadPositiveInt64(attrs, kAttrIdxTCap, tCap) || !ReadPositiveInt64(attrs, kAttrIdxHDhead, hDhead) ||
        !ReadPositiveInt64(attrs, kAttrIdxMShBuf, mShBuf) || !ReadPositiveInt64(attrs, kAttrIdxShWsSlots, shWsSlots) ||
        !ReadPositiveInt64(attrs, kAttrIdxDHiddenSh, dHiddenSh)) {
        return ge::GRAPH_FAILED;
    }

    if (dHiddenSh < kDimAlign || (dHiddenSh % kDimAlign) != 0 ||
        shWsSlots > std::numeric_limits<int64_t>::max() / kShWsSlotRows) {
        return ge::GRAPH_FAILED;
    }

    if (!SetShape2D(context, 0, nCap, kDHead) || !SetShape2D(context, 1, shWsSlots * kShWsSlotRows, kShWsCols) ||
        !SetShape2D(context, 2, 1, nCap) || !SetShape2D(context, 3, H, sPadTopk) ||
        !SetShape2D(context, 4, tCap, kTileSchedCols) || !SetShape2D(context, 5, 1, kMetaOutCols) ||
        !SetShape2D(context, 6, S, hDhead) || !SetShape2D(context, 7, mShBuf, dHiddenSh)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_BF16);
    context->SetOutputDataType(2, ge::DT_INT32);
    context->SetOutputDataType(3, ge::DT_INT32);
    context->SetOutputDataType(4, ge::DT_INT32);
    context->SetOutputDataType(5, ge::DT_INT32);
    context->SetOutputDataType(6, ge::DT_BF16);
    context->SetOutputDataType(7, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(LocalMoeFfnBf16D512).InferShape(InferShape).InferDataType(InferDataType);
} // namespace ops

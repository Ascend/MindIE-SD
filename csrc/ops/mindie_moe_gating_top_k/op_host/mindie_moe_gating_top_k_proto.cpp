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
#include <cstdint>
#include <limits>
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t kAttrIdxS = 1;
constexpr size_t kAttrIdxH = 2;
constexpr size_t kAttrIdxE = 4;
constexpr size_t kAttrIdxK = 5;
constexpr int64_t kMaxTopK = 64;

bool ReadPositiveInt32(const gert::RuntimeAttrs *attrs, size_t idx, int64_t &out) {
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

    int64_t S = 0;
    int64_t H = 0;
    int64_t E = 0;
    int64_t K = 0;
    if (!ReadPositiveInt32(attrs, kAttrIdxS, S) || !ReadPositiveInt32(attrs, kAttrIdxH, H) ||
        !ReadPositiveInt32(attrs, kAttrIdxE, E) || !ReadPositiveInt32(attrs, kAttrIdxK, K)) {
        return ge::GRAPH_FAILED;
    }

    const int64_t maxK = std::min(E, kMaxTopK);
    if (K > maxK) {
        return ge::GRAPH_FAILED;
    }

    constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
    if (H > kMaxI32 / S) {
        return ge::GRAPH_FAILED;
    }
    const int64_t hs = H * S;
    if (hs > kMaxI32 / K) {
        return ge::GRAPH_FAILED;
    }

    if (!SetShape2D(context, 0, hs, K) || !SetShape2D(context, 1, hs, K)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(MindieMoeGatingTopK).InferShape(InferShape).InferDataType(InferDataType);
} // namespace ops

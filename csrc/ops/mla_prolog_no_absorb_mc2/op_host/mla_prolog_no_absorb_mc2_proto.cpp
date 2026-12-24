// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "sequence_shape.h"
#include "tiling/tiling_api.h"
#include "hccl/hccl_types.h"

#include <algorithm>
#include <initializer_list>

namespace {
using namespace MlaCpPipeline;

ge::graphStatus InferShape(gert::InferShapeContext *ctx) {
    const auto *packed = ctx->GetInputShape(0);
    const auto *prefix = ctx->GetInputShape(6);
    if (!packed || !prefix || packed->GetDimNum() != 2 || prefix->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    const auto *attrs = ctx->GetAttrs();
    const auto *rounds = attrs ? attrs->GetAttrPointer<int64_t>(2) : nullptr;
    int64_t waves = 0;
    int64_t valid = 0;
    if (!rounds || !ResolveSequence(packed->GetDim(0), prefix->GetDim(0), *rounds, waves, valid)) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 2; ++i) {
        auto *out = ctx->GetOutputShape(i);
        if (!out) {
            return ge::GRAPH_FAILED;
        }
        out->SetDimNum(4);
        out->SetDim(0, 1);
        out->SetDim(1, valid);
        out->SetDim(2, kHeads);
        out->SetDim(3, kHead);
    }
    auto *q = ctx->GetOutputShape(2);
    if (!q) {
        return ge::GRAPH_FAILED;
    }
    q->SetDimNum(4);
    q->SetDim(0, 1);
    q->SetDim(1, packed->GetDim(0));
    q->SetDim(2, kHeads);
    q->SetDim(3, kHead);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext *ctx) {
    if (ctx->SetOutputDataType(0, ge::DT_BF16) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ctx->SetOutputDataType(1, ge::DT_BF16) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ctx->SetOutputDataType(2, ge::DT_BF16);
}

} // namespace

namespace ops {
IMPL_OP_INFERSHAPE(MlaPrologNoAbsorbMc2).InferShape(InferShape).InferDataType(InferType);
}

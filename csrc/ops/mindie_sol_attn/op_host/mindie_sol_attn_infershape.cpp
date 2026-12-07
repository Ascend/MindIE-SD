// Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
// MindIE is licensed under Mulan PSL v2.
// You can use this software according to the terms and conditions of the Mulan PSL v2.
// You may obtain a copy of Mulan PSL v2 at:
//          http://license.coscl.org.cn/MulanPSL2
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
// EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
// MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
// See the Mulan PSL v2 for more details.

#include "sol_attn_shape.h"
#include "register/op_impl_registry.h"

namespace ge {
namespace {

graphStatus InferShape(gert::InferShapeContext *context) {
    const auto *q = context->GetInputShape(0);
    if (!q || q->GetDimNum() != 4 || q->GetDim(1) > sol_attn::kMaxTokens) {
        return GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = *q;
    const int64_t tokens = q->GetDim(1);
    auto *lse = context->GetOutputShape(1);
    lse->SetDimNum(0);
    lse->AppendDim(q->GetDim(0));
    lse->AppendDim(q->GetDim(2));
    lse->AppendDim(tokens < 0 ? tokens : (tokens + 7) / 8 * 8);
    return GRAPH_SUCCESS;
}

graphStatus InferDataType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, DT_BF16);
    context->SetOutputDataType(1, DT_FLOAT);
    return GRAPH_SUCCESS;
}
} // namespace
} // namespace ge

namespace ops {
IMPL_OP_INFERSHAPE(MindieSolAttn).InferShape(ge::InferShape).InferDataType(ge::InferDataType);
} // namespace ops

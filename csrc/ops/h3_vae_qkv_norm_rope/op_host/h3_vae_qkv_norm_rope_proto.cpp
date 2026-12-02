/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 *
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

/*!
 * \file h3_vae_qkv_norm_rope_proto.cpp
 * \brief Shape and data type inference for H3VaeQkvNormRope.
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t INPUT_QKV = 0;
constexpr size_t INPUT_COS = 1;
constexpr size_t INPUT_SIN = 2;
constexpr size_t OUTPUT_OUT = 0;
constexpr size_t ATTR_COPY_VALUE = 1;
constexpr int64_t HEADS = 32;
constexpr int64_t HEAD_DIM = 64;
constexpr int64_t ROTARY_DIM = 48;
constexpr int64_t QKV_WIDTH = 3 * HEAD_DIM;
} // namespace

static ge::graphStatus InferShapeH3VaeQkvNormRope(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *qkvShape = context->GetInputShape(INPUT_QKV);
    const gert::Shape *cosShape = context->GetInputShape(INPUT_COS);
    const gert::Shape *sinShape = context->GetInputShape(INPUT_SIN);
    gert::Shape *outShape = context->GetOutputShape(OUTPUT_OUT);
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (qkvShape == nullptr || cosShape == nullptr || sinShape == nullptr || outShape == nullptr || attrs == nullptr) {
        OP_LOGE("H3VaeQkvNormRope", "Input, output or attribute is null.");
        return ge::GRAPH_FAILED;
    }
    const bool *copyValue = attrs->GetAttrPointer<bool>(ATTR_COPY_VALUE);
    if (copyValue == nullptr) {
        OP_LOGE("H3VaeQkvNormRope", "copy_value is null.");
        return ge::GRAPH_FAILED;
    }
    if (qkvShape->GetDimNum() != 4 || qkvShape->GetDim(2) != HEADS || qkvShape->GetDim(3) != QKV_WIDTH) {
        OP_LOGE("H3VaeQkvNormRope", "qkv must be [B,S,32,192].");
        return ge::GRAPH_FAILED;
    }
    if (cosShape->GetDimNum() != 4 || sinShape->GetDimNum() != 4 ||
        cosShape->GetDim(2) != 1 || sinShape->GetDim(2) != 1 ||
        cosShape->GetDim(3) != ROTARY_DIM || sinShape->GetDim(3) != ROTARY_DIM) {
        OP_LOGE("H3VaeQkvNormRope", "cos/sin must be [1|B,S,1,48].");
        return ge::GRAPH_FAILED;
    }
    const int64_t batch = qkvShape->GetDim(0);
    const int64_t seq = qkvShape->GetDim(1);
    if (cosShape->GetDim(0) != 1 && cosShape->GetDim(0) != batch) {
        OP_LOGE("H3VaeQkvNormRope", "cos batch must be 1 or B.");
        return ge::GRAPH_FAILED;
    }
    if (sinShape->GetDim(0) != 1 && sinShape->GetDim(0) != batch) {
        OP_LOGE("H3VaeQkvNormRope", "sin batch must be 1 or B.");
        return ge::GRAPH_FAILED;
    }
    if (cosShape->GetDim(1) != seq || sinShape->GetDim(1) != seq) {
        OP_LOGE("H3VaeQkvNormRope", "cos/sin sequence must equal S.");
        return ge::GRAPH_FAILED;
    }
    const int64_t branches = *copyValue ? 3 : 2;
    *outShape = {branches, batch, HEADS, seq, HEAD_DIM};
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeH3VaeQkvNormRope(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_OUT, context->GetInputDataType(INPUT_QKV));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(H3VaeQkvNormRope)
    .InferShape(InferShapeH3VaeQkvNormRope)
    .InferDataType(InferDataTypeH3VaeQkvNormRope);
} // namespace ops

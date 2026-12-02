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
 * \file h3_vae_qkv_norm_rope_tiling.cpp
 * \brief Tiling for H3VaeQkvNormRope.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "h3_vae_qkv_norm_rope_tiling.h"

namespace optiling {
namespace {
constexpr size_t INPUT_QKV = 0;
constexpr size_t INPUT_COS = 1;
constexpr size_t INPUT_SIN = 2;
constexpr size_t ATTR_EPS = 0;
constexpr size_t ATTR_COPY_VALUE = 1;
constexpr uint32_t HEADS = 32;
constexpr uint32_t HEAD_DIM = 64;
constexpr uint32_t ROTARY_DIM = 48;
constexpr uint32_t QKV_WIDTH = 3 * HEAD_DIM;
constexpr uint32_t MAX_AIV_CORES = 40;
constexpr uint32_t MAX_TOKENS = 262144;
} // namespace

static ge::graphStatus TilingH3VaeQkvNormRope(gert::TilingContext *context)
{
    if (context == nullptr || context->GetAttrs() == nullptr || context->GetPlatformInfo() == nullptr ||
        context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape *qkvShape = context->GetInputShape(INPUT_QKV);
    const gert::StorageShape *cosShape = context->GetInputShape(INPUT_COS);
    const gert::StorageShape *sinShape = context->GetInputShape(INPUT_SIN);
    const gert::CompileTimeTensorDesc *qkvDesc = context->GetInputDesc(INPUT_QKV);
    const gert::CompileTimeTensorDesc *cosDesc = context->GetInputDesc(INPUT_COS);
    const gert::CompileTimeTensorDesc *sinDesc = context->GetInputDesc(INPUT_SIN);
    if (qkvShape == nullptr || cosShape == nullptr || sinShape == nullptr ||
        qkvDesc == nullptr || cosDesc == nullptr || sinDesc == nullptr) {
        OP_LOGE(context->GetNodeName(), "Input shape or descriptor is null.");
        return ge::GRAPH_FAILED;
    }
    if (qkvDesc->GetDataType() != ge::DT_FLOAT16 || cosDesc->GetDataType() != ge::DT_FLOAT16 ||
        sinDesc->GetDataType() != ge::DT_FLOAT16) {
        OP_LOGE(context->GetNodeName(), "qkv, cos and sin must be FP16.");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &qkv = qkvShape->GetStorageShape();
    const gert::Shape &cos = cosShape->GetStorageShape();
    const gert::Shape &sin = sinShape->GetStorageShape();
    if (qkv.GetDimNum() != 4 || qkv.GetDim(2) != HEADS || qkv.GetDim(3) != QKV_WIDTH) {
        OP_LOGE(context->GetNodeName(), "qkv must be [B,S,32,192].");
        return ge::GRAPH_FAILED;
    }
    if (cos.GetDimNum() != 4 || sin.GetDimNum() != 4 || cos.GetDim(2) != 1 || sin.GetDim(2) != 1 ||
        cos.GetDim(3) != ROTARY_DIM || sin.GetDim(3) != ROTARY_DIM) {
        OP_LOGE(context->GetNodeName(), "cos/sin must be [1|B,S,1,48].");
        return ge::GRAPH_FAILED;
    }
    const int64_t batch = qkv.GetDim(0);
    const int64_t seq = qkv.GetDim(1);
    if (batch <= 0 || seq <= 0) {
        OP_LOGE(context->GetNodeName(), "qkv batch and sequence must be positive.");
        return ge::GRAPH_FAILED;
    }
    if ((cos.GetDim(0) != 1 && cos.GetDim(0) != batch) || (sin.GetDim(0) != 1 && sin.GetDim(0) != batch) ||
        cos.GetDim(1) != seq || sin.GetDim(1) != seq) {
        OP_LOGE(context->GetNodeName(), "cos/sin batch must be 1 or B and sequence must equal S.");
        return ge::GRAPH_FAILED;
    }
    const int64_t tokens = batch * seq;
    if (tokens > MAX_TOKENS || tokens > std::numeric_limits<uint32_t>::max() / (HEADS * 3 * HEAD_DIM)) {
        OP_LOGE(context->GetNodeName(), "packed token count exceeds the supported range.");
        return ge::GRAPH_FAILED;
    }
    const auto *attrs = context->GetAttrs();
    const float *eps = attrs->GetAttrPointer<float>(ATTR_EPS);
    const bool *copyValue = attrs->GetAttrPointer<bool>(ATTR_COPY_VALUE);
    if (eps == nullptr || copyValue == nullptr || !std::isfinite(*eps) || *eps <= 0) {
        OP_LOGE(context->GetNodeName(), "eps must be finite and positive.");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t aivNum = platform.GetCoreNumAiv();
    uint32_t cores = std::min<uint32_t>(aivNum, MAX_AIV_CORES);
    cores = std::min<uint32_t>(cores, static_cast<uint32_t>(2 * tokens));
    cores &= ~1U;
    if (cores == 0) {
        OP_LOGE(context->GetNodeName(), "no AIV core available.");
        return ge::GRAPH_FAILED;
    }

    H3VaeQkvNormRopeTilingData tiling;
    tiling.set_batch(static_cast<uint32_t>(batch));
    tiling.set_seq(static_cast<uint32_t>(seq));
    tiling.set_cosBatch(cos.GetDim(0) == 1 ? 0 : 1);
    tiling.set_sinBatch(sin.GetDim(0) == 1 ? 0 : 1);
    tiling.set_copyValue(*copyValue ? 1 : 0);
    tiling.set_eps(*eps);

    context->SetBlockDim(cores);
    context->SetTilingKey(0);
    auto *rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr || rawTiling->GetCapacity() < tiling.GetDataSize()) {
        OP_LOGE(context->GetNodeName(), "tiling buffer is too small.");
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());

    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        OP_LOGE(context->GetNodeName(), "workspace is null.");
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForH3VaeQkvNormRope(gert::TilingParseContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto *compileInfo = context->GetCompiledInfo<H3VaeQkvNormRopeCompileInfo>();
    if (compileInfo == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    compileInfo->aivNum = platform.GetCoreNumAiv();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(H3VaeQkvNormRope)
    .Tiling(TilingH3VaeQkvNormRope)
    .TilingParse<H3VaeQkvNormRopeCompileInfo>(TilingPrepareForH3VaeQkvNormRope);
} // namespace optiling

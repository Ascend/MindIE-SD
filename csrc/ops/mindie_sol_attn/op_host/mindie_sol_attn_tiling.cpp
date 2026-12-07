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
#include "sol_attn_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"

#include <cmath>

namespace optiling {
namespace {

bool SameShape(const gert::Shape &a, const gert::Shape &b) {
    if (a.GetDimNum() != b.GetDimNum()) {
        return false;
    }
    for (size_t axis = 0; axis < a.GetDimNum(); ++axis) {
        if (a.GetDim(axis) != b.GetDim(axis)) {
            return false;
        }
    }
    return true;
}

ge::graphStatus TilingFunc(gert::TilingContext *context) {
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const auto soc = platform.GetSocVersion();
    const bool a5 = soc == platform_ascendc::SocVersion::ASCEND950;
    const uint32_t cores = std::min(platform.GetCoreNumAic(), platform.GetCoreNumAiv() / 2);
    if (cores == 0 || (!a5 && (soc != platform_ascendc::SocVersion::ASCEND910B || cores > sol_attn::kA2MaxCubes))) {
        return ge::GRAPH_FAILED;
    }

    const auto *input = context->GetInputShape(0);
    const auto *key = context->GetInputShape(1);
    const auto *value = context->GetInputShape(2);
    if (!input || !key || !value) {
        return ge::GRAPH_FAILED;
    }
    const auto &q = input->GetStorageShape();
    sol_attn::Shape shape{};
    if (q.GetDimNum() != 4 || q.GetDim(3) != sol_attn::kHeadDim || !SameShape(q, key->GetStorageShape()) ||
        !SameShape(q, value->GetStorageShape()) || !sol_attn::MakeShape(q.GetDim(0), q.GetDim(1), q.GetDim(2), shape) ||
        !sol_attn::FitsWorkspace(shape, a5)) {
        return ge::GRAPH_FAILED;
    }

    const auto *attrs = context->GetAttrs();
    const int64_t sink_begin = *attrs->GetAttrPointer<int64_t>(0);
    const int64_t sink_end = *attrs->GetAttrPointer<int64_t>(1);
    const float scale = *attrs->GetAttrPointer<float>(2);
    const float tau = *attrs->GetAttrPointer<float>(3);
    const float log2_scale = static_cast<float>(scale * sol_attn::kLog2E);
    if (sink_begin < 0 || sink_end < sink_begin || sink_end > shape.blocks || !std::isfinite(log2_scale) ||
        !std::isfinite(tau)) {
        return ge::GRAPH_FAILED;
    }

    MindieSolAttnTilingData tiling;
    tiling.set_B(shape.batch);
    tiling.set_T(shape.tokens);
    tiling.set_H(shape.heads);
    tiling.set_NT(shape.blocks);
    tiling.set_QT(shape.query_tiles);
    tiling.set_NG(shape.groups);
    tiling.set_QT8(shape.padded_query_tiles);
    tiling.set_TL(shape.padded_lse);
    tiling.set_sink_begin(sink_begin);
    tiling.set_sink_end(sink_end);
    tiling.set_scale(scale);
    tiling.set_log2_scale(log2_scale);
    tiling.set_tau(tau);
    tiling.set_inv_tail_len(1.0f / (shape.tokens - (shape.blocks - 1) * sol_attn::kBlockSize));
    tiling.set_inv_nt(1.0f / shape.blocks);

    context->SetScheduleMode(1);
    context->SetBlockDim(cores);
    if (a5) {
        context->SetDynUBufSize(221184);
    }
    const size_t workspace = a5 ? sol_attn::A5Workspace(shape).bytes : sol_attn::A2Workspace(shape).bytes;
    context->GetWorkspaceSizes(1)[0] = workspace + platform.GetLibApiWorkSpaceSize();
    auto *raw = context->GetRawTilingData();
    tiling.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_OPTILING(MindieSolAttn).Tiling(TilingFunc);
} // namespace optiling

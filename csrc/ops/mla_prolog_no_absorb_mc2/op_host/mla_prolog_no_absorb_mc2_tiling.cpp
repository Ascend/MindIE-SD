// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "sequence_shape.h"
#include "tiling/tiling_api.h"
#include "hccl/hccl_types.h"

#include <algorithm>
#include <initializer_list>
#include <string>

namespace {
using namespace MlaCpPipeline;

bool Shape(const gert::StorageShape *tensor, std::initializer_list<int64_t> dims) {
    if (!tensor || tensor->GetOriginShape() != tensor->GetStorageShape()) {
        return false;
    }
    const auto &shape = tensor->GetStorageShape();
    if (shape.GetDimNum() != dims.size()) {
        return false;
    }
    size_t i = 0;
    for (const auto dim : dims) {
        if (shape.GetDim(i++) != dim) {
            return false;
        }
    }
    return true;
}

ge::graphStatus Tile(gert::TilingContext *ctx) {
    const auto *packed = ctx->GetInputShape(0);
    const auto *pk = ctx->GetInputShape(6);
    const auto *attrs = ctx->GetAttrs();
    if (!ctx->GetPlatformInfo() || !packed || packed->GetStorageShape().GetDimNum() != 2 || !pk ||
        pk->GetStorageShape().GetDimNum() != 3 || !attrs) {
        OP_LOGE(ctx->GetNodeName(), "Missing platform, attributes or invalid input ranks");
        return ge::GRAPH_FAILED;
    }
    const auto *group = attrs->GetAttrPointer<char>(0);
    const auto *rank = attrs->GetAttrPointer<int64_t>(1);
    const auto *rounds = attrs->GetAttrPointer<int64_t>(2);
    const int64_t rows = packed->GetStorageShape().GetDim(0);
    const int64_t prefix = pk->GetStorageShape().GetDim(0);
    int64_t waves = 0;
    int64_t valid = 0;
    if (!group || !*group || !rank || (*rank != 0 && *rank != 1) || !rounds ||
        !ResolveSequence(rows, prefix, *rounds, waves, valid) || valid == ge::UNKNOWN_DIM) {
        OP_LOGE(ctx->GetNodeName(), "Invalid HCCL group, rank, rounds or sequence dimensions");
        return ge::GRAPH_FAILED;
    }
    const bool joint = *rounds <= 0;
    if (!Shape(packed, {rows, kQHidden}) || !Shape(ctx->GetInputShape(1), {kPacked, kQHidden}) ||
        !Shape(ctx->GetInputShape(2), {rows, 32}) || !Shape(ctx->GetInputShape(3), {rows, 32}) ||
        !Shape(ctx->GetInputShape(4), {kLatent}) || !Shape(ctx->GetInputShape(5), {kWeightRows, kLatent}) ||
        !Shape(pk, {prefix, kHeads, kHead}) || !Shape(ctx->GetInputShape(7), {prefix, kHeads, kHead}) ||
        !Shape(ctx->GetInputShape(8), {kQRank, kQHidden}) || !Shape(ctx->GetInputShape(9), {kHeads * kHead, kQRank}) ||
        !Shape(ctx->GetInputShape(10), {kQRank}) || !Shape(ctx->GetOutputShape(2), {1, rows, kHeads, kHead}) ||
        !Shape(ctx->GetOutputShape(0), {1, valid, kHeads, kHead}) ||
        !Shape(ctx->GetOutputShape(1), {1, valid, kHeads, kHead})) {
        OP_LOGE(ctx->GetNodeName(), "Input or output shape mismatch");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    const uint32_t cubes = platform.GetCoreNumAic();
    auto *workspace = ctx->GetWorkspaceSizes(1);
    auto *t = ctx->GetTilingData<MlaPrologNoAbsorbMc2TilingData>();
    if (!workspace || !t || !cubes || platform.GetCoreNumAiv() != 2 * cubes) {
        OP_LOGE(ctx->GetNodeName(), "Missing workspace or tiling data, or unsupported core topology");
        return ge::GRAPH_FAILED;
    }
    // GetSocVersion() groups A2 and A3 under ASCEND910B, but their receive strides differ.
    std::string soc;
    if (!ctx->GetPlatformInfo()->GetPlatformRes("version", "Short_SoC_version", soc) ||
        (soc != "Ascend910B" && soc != "Ascend910_93")) {
        OP_LOGE(ctx->GetNodeName(), "Unsupported MC2 platform: %s", soc.c_str());
        return ge::GRAPH_FAILED;
    }
    const auto plan = PlanGather(rows, waves, soc == "Ascend910_93");
    AscendC::Mc2CcTilingConfig comm(group, HCCL_CMD_ALLGATHER, "AllGather=level0:fullmesh");
    const auto initStatus = comm.GetTiling(t->init);
    if (initStatus != 0) {
        OP_LOGE(ctx->GetNodeName(), "MC2 GetTiling(init) failed, status=%d", static_cast<int>(initStatus));
        return ge::GRAPH_FAILED;
    }
    const auto collectiveStatus = comm.GetTiling(t->collective);
    if (collectiveStatus != 0) {
        OP_LOGE(ctx->GetNodeName(), "MC2 GetTiling(collective) failed, status=%d", static_cast<int>(collectiveStatus));
        return ge::GRAPH_FAILED;
    }
    t->interval = {static_cast<uint32_t>(rows / plan.waves), 0, static_cast<uint32_t>(prefix),
        static_cast<uint32_t>(valid), static_cast<uint32_t>(valid), joint ? 0U : 1U};
    t->rank = *rank;
    t->rounds = plan.waves;
    t->strideElements = plan.strideElements;
    const uint64_t elements = static_cast<uint64_t>(rows) * (kPacked + kQRank) + 2 * plan.strideElements;
    workspace[0] = platform.GetLibApiWorkSpaceSize() + elements * sizeof(uint16_t);
    ctx->SetBlockDim(cubes);
    ctx->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace optiling {
IMPL_OP_OPTILING(MlaPrologNoAbsorbMc2).Tiling(Tile);
}

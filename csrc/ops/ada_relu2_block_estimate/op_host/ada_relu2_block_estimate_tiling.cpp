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
#include <string>

#include "err/ops_err.h"
#include "graph/types.h"
#include "graph/utils/type_utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "ada_relu2_block_estimate_tiling.h"

namespace {
constexpr size_t QUERY_INDEX = 0;
constexpr size_t KEY_INDEX = 1;
constexpr size_t ACTUAL_SEQ_Q_INDEX = 2;
constexpr size_t ACTUAL_SEQ_KV_INDEX = 3;
constexpr size_t Q_SCALE_INDEX = 6;
constexpr size_t K_SCALE_INDEX = 7;
constexpr size_t INPUT_LAYOUT_ATTR_INDEX = 0;
constexpr size_t STRIDE_ATTR_INDEX = 1;
constexpr size_t SPARSE_SIZE_ATTR_INDEX = 2;
constexpr size_t NUM_HEADS_ATTR_INDEX = 3;
constexpr size_t NUM_KV_HEADS_ATTR_INDEX = 4;
constexpr size_t SCALE_VALUE_ATTR_INDEX = 5;
constexpr size_t THRESHOLD_ATTR_INDEX = 6;

constexpr uint32_t HEAD_DIM = 128;
constexpr uint32_t SPARSE_SIZE = 128;
constexpr uint32_t QUANT_BLOCK_SIZE = 64;
constexpr uint32_t Q_TILE_SIZE = 1024;
constexpr uint32_t Q_LOAD_CHUNK = 256;
constexpr uint32_t KV_TILE_SIZE = 2048;
constexpr uint32_t M_L1_SLICE_NUM = 2;
constexpr uint32_t SCORE_ROWS = Q_TILE_SIZE / SPARSE_SIZE;

constexpr uint32_t CeilDiv(uint32_t value, uint32_t divisor) { return (value + divisor - 1U) / divisor; }

// An omitted optional scale may still be materialized as a zero-length descriptor by some aclnn paths,
// so an empty tensor counts as "not provided" exactly like a null descriptor.
bool HasScaleTensor(gert::TilingContext *context, size_t index) {
    const gert::Tensor *scale = context->GetOptionalInputTensor(index);
    return scale != nullptr && scale->GetShapeSize() > 0;
}

// The kernel addresses a scale as (batch * headNum + head) * ceil(seqLen / QUANT_BLOCK_SIZE) + block,
// so the scale has to describe the INT8 tensor exactly. A longer scale (per-token quantization fed
// as-is, 64x too long) or a shorter one (a truncated tensor keeping the original scales) does not
// fail on its own: the kernel silently reads the wrong block, so reject it here instead.
ge::graphStatus CheckScaleShape(gert::TilingContext *context, size_t index, const char *name, uint32_t batchSize,
    uint32_t headNum, uint32_t seqLen) {
    const gert::Tensor *scale = context->GetOptionalInputTensor(index);
    if (scale == nullptr || scale->GetShapeSize() == 0) {
        return ge::GRAPH_SUCCESS; // presence is validated separately
    }
    const auto &shape = scale->GetStorageShape();
    const int64_t expectedBlocks = static_cast<int64_t>(CeilDiv(seqLen, QUANT_BLOCK_SIZE));
    if (shape.GetDimNum() != 3) {
        OP_LOGE(context->GetNodeName(), "%s must be a rank-3 (batch, head, ceil(seqLen/%u)) tensor, but got rank %u.",
            name, QUANT_BLOCK_SIZE, static_cast<uint32_t>(shape.GetDimNum()));
        return ge::GRAPH_FAILED;
    }
    if (shape.GetDim(0) != static_cast<int64_t>(batchSize) || shape.GetDim(1) != static_cast<int64_t>(headNum) ||
        shape.GetDim(2) != expectedBlocks) {
        OP_LOGE(context->GetNodeName(), "%s must be (%u, %u, %ld) to match the INT8 tensor, but got (%ld, %ld, %ld).",
            name, batchSize, headNum, expectedBlocks, shape.GetDim(0), shape.GetDim(1), shape.GetDim(2));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace optiling {
static ge::graphStatus AdaRelu2BlockEstimateTilingFunc(gert::TilingContext *context) {
    if (context == nullptr || context->GetInputShape(QUERY_INDEX) == nullptr ||
        context->GetInputShape(KEY_INDEX) == nullptr || context->GetInputDesc(QUERY_INDEX) == nullptr ||
        context->GetInputDesc(KEY_INDEX) == nullptr || context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto *attrs = context->GetAttrs();
    const char *layoutValue = attrs->GetAttrPointer<char>(INPUT_LAYOUT_ATTR_INDEX);
    const int32_t *strideValue = attrs->GetAttrPointer<int32_t>(STRIDE_ATTR_INDEX);
    const int32_t *sparseSizeValue = attrs->GetAttrPointer<int32_t>(SPARSE_SIZE_ATTR_INDEX);
    const int32_t *numHeadsValue = attrs->GetAttrPointer<int32_t>(NUM_HEADS_ATTR_INDEX);
    const int32_t *numKvHeadsValue = attrs->GetAttrPointer<int32_t>(NUM_KV_HEADS_ATTR_INDEX);
    const float *scaleValue = attrs->GetAttrPointer<float>(SCALE_VALUE_ATTR_INDEX);
    const float *thresholdValue = attrs->GetAttrPointer<float>(THRESHOLD_ATTR_INDEX);
    if (layoutValue == nullptr || strideValue == nullptr || sparseSizeValue == nullptr || numHeadsValue == nullptr ||
        numKvHeadsValue == nullptr || scaleValue == nullptr || thresholdValue == nullptr) {
        return ge::GRAPH_FAILED;
    }

    if (*strideValue != 8 && *strideValue != 16) {
        OP_LOGE(context->GetNodeName(), "stride must be 8 or 16, but got %d.", *strideValue);
        return ge::GRAPH_FAILED;
    }

    const std::string layout(layoutValue);
    if (layout != "BNSD") {
        OP_LOGE(context->GetNodeName(), "inputLayout %s is reserved but is not supported; only BNSD is enabled.",
            layout.c_str());
        return ge::GRAPH_FAILED;
    }

    const auto &qShape = context->GetInputShape(QUERY_INDEX)->GetStorageShape();
    const auto &kShape = context->GetInputShape(KEY_INDEX)->GetStorageShape();
    if (qShape.GetDimNum() != 4 || kShape.GetDimNum() != 4) {
        OP_LOGE(context->GetNodeName(), "BNSD query and key must both be rank 4.");
        return ge::GRAPH_FAILED;
    }

    const ge::DataType qType = context->GetInputDesc(QUERY_INDEX)->GetDataType();
    const ge::DataType kType = context->GetInputDesc(KEY_INDEX)->GetDataType();
    const uint32_t batchSize = static_cast<uint32_t>(qShape.GetDim(0));
    const uint32_t headNumQ = static_cast<uint32_t>(qShape.GetDim(1));
    const uint32_t seqLenQ = static_cast<uint32_t>(qShape.GetDim(2));
    const uint32_t headDimQ = static_cast<uint32_t>(qShape.GetDim(3));
    const uint32_t batchSizeK = static_cast<uint32_t>(kShape.GetDim(0));
    const uint32_t headNumKV = static_cast<uint32_t>(kShape.GetDim(1));
    const uint32_t seqLenKV = static_cast<uint32_t>(kShape.GetDim(2));
    const uint32_t headDimK = static_cast<uint32_t>(kShape.GetDim(3));

    const bool isRegular =
        (qType == ge::DT_FLOAT16 && kType == ge::DT_FLOAT16) || (qType == ge::DT_BF16 && kType == ge::DT_BF16);
    const bool isInt8 = qType == ge::DT_INT8 && kType == ge::DT_INT8;
    // Every template constraint is checked on its own and names the offending value. Folding them into
    // one predicate made all of them share a single message that named neither the field nor the value,
    // and short-circuit evaluation then hid every constraint behind the first one that failed.
    if (!isRegular && !isInt8) {
        OP_LOGE(context->GetNodeName(),
            "query and key must both be FP16, both be BF16 or both be INT8, but got %s and %s.",
            ge::TypeUtils::DataTypeToSerialString(qType).c_str(), ge::TypeUtils::DataTypeToSerialString(kType).c_str());
        return ge::GRAPH_FAILED;
    }
    if (batchSize == 0 || batchSizeK == 0) {
        OP_LOGE(
            context->GetNodeName(), "batch size must be positive, but got query %u and key %u.", batchSize, batchSizeK);
        return ge::GRAPH_FAILED;
    }
    if (batchSize != batchSizeK) {
        OP_LOGE(context->GetNodeName(), "query and key must share the batch size, but got %u and %u.", batchSize,
            batchSizeK);
        return ge::GRAPH_FAILED;
    }
    if (seqLenQ == 0 || seqLenKV == 0) {
        OP_LOGE(context->GetNodeName(), "query and key sequence lengths must be positive, but got %u and %u.", seqLenQ,
            seqLenKV);
        return ge::GRAPH_FAILED;
    }
    if (headNumQ == 0 || headNumKV == 0) {
        OP_LOGE(context->GetNodeName(), "head counts must be positive, but got Nq=%u and Nkv=%u.", headNumQ, headNumKV);
        return ge::GRAPH_FAILED;
    }
    if (headNumQ != static_cast<uint32_t>(*numHeadsValue) || headNumKV != static_cast<uint32_t>(*numKvHeadsValue)) {
        OP_LOGE(context->GetNodeName(),
            "num_heads and num_key_value_heads must match the BNSD shapes, but got %d and %d for query N=%u and key "
            "N=%u.",
            *numHeadsValue, *numKvHeadsValue, headNumQ, headNumKV);
        return ge::GRAPH_FAILED;
    }
    if (headNumQ % headNumKV != 0) {
        OP_LOGE(context->GetNodeName(), "num_heads must be a multiple of num_key_value_heads, but got %u and %u.",
            headNumQ, headNumKV);
        return ge::GRAPH_FAILED;
    }
    if (headDimQ != HEAD_DIM || headDimK != HEAD_DIM) {
        OP_LOGE(context->GetNodeName(), "head_dim must be %u for both query and key, but got %u and %u.", HEAD_DIM,
            headDimQ, headDimK);
        return ge::GRAPH_FAILED;
    }
    if (*sparseSizeValue != static_cast<int32_t>(SPARSE_SIZE)) {
        OP_LOGE(context->GetNodeName(), "sparse_size must be %u, but got %d.", SPARSE_SIZE, *sparseSizeValue);
        return ge::GRAPH_FAILED;
    }
    // Written as a negated conjunction so a NaN threshold is rejected as well.
    if (!(*thresholdValue >= 0.0F && *thresholdValue <= 1.0F)) {
        OP_LOGE(context->GetNodeName(), "threshold must be in [0,1], but got %f.", *thresholdValue);
        return ge::GRAPH_FAILED;
    }
    // Each qmode owns a disjoint set of inputs: qmode 0 (FP16/BF16) reads query and key only, qmode 1
    // (INT8) additionally reads the per-64-token q_scale and k_scale. Accepting a mixture would silently
    // fall back to the floating point path and drop the scales, so reject it explicitly instead.
    const bool hasQScale = HasScaleTensor(context, Q_SCALE_INDEX);
    const bool hasKScale = HasScaleTensor(context, K_SCALE_INDEX);
    if (isInt8 && (!hasQScale || !hasKScale)) {
        OP_LOGE(context->GetNodeName(),
            "q_scale and k_scale are required for INT8 query and key (qmode 1), but got q_scale=%s, k_scale=%s.",
            hasQScale ? "provided" : "missing", hasKScale ? "provided" : "missing");
        return ge::GRAPH_FAILED;
    }
    if (!isInt8 && (hasQScale || hasKScale)) {
        OP_LOGE(context->GetNodeName(),
            "q_scale and k_scale are INT8-only (qmode 1) inputs, but query and key are %s (qmode 0). "
            "Pass INT8 query and key together with the scales, or drop q_scale and k_scale; "
            "mixing both qmodes is not allowed.",
            ge::TypeUtils::DataTypeToSerialString(qType).c_str());
        return ge::GRAPH_FAILED;
    }
    if (isInt8 && hasQScale && hasKScale) {
        // Check both scales before returning so a caller with two bad tensors learns about both.
        const ge::graphStatus qStatus =
            CheckScaleShape(context, Q_SCALE_INDEX, "q_scale", batchSize, headNumQ, seqLenQ);
        const ge::graphStatus kStatus =
            CheckScaleShape(context, K_SCALE_INDEX, "k_scale", batchSize, headNumKV, seqLenKV);
        if (qStatus != ge::GRAPH_SUCCESS || kStatus != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    const gert::Tensor *actualSeqQ = context->GetOptionalInputTensor(ACTUAL_SEQ_Q_INDEX);
    const gert::Tensor *actualSeqKV = context->GetOptionalInputTensor(ACTUAL_SEQ_KV_INDEX);
    // Some aclnn paths materialize an omitted optional IntArray as a zero-length tensor descriptor.
    if (actualSeqQ != nullptr && actualSeqQ->GetShapeSize() == 0) {
        actualSeqQ = nullptr;
    }
    // Treat an empty optional KV-length descriptor exactly like nullptr and use the physical KV length.
    if (actualSeqKV != nullptr && actualSeqKV->GetShapeSize() == 0) {
        actualSeqKV = nullptr;
    }
    const int64_t *qSeqLenList = nullptr;
    const int64_t *kvSeqLenList = nullptr;
    if (actualSeqQ != nullptr) {
        if (static_cast<uint32_t>(actualSeqQ->GetShapeSize()) != batchSize) {
            OP_LOGE(context->GetNodeName(), "actual_seq_lengths size must equal batch size, but got %u and %u.",
                static_cast<uint32_t>(actualSeqQ->GetShapeSize()), batchSize);
            return ge::GRAPH_FAILED;
        }
        qSeqLenList = actualSeqQ->GetData<int64_t>();
        if (qSeqLenList == nullptr) {
            OP_LOGE(context->GetNodeName(), "failed to read actual_seq_lengths in host tiling.");
            return ge::GRAPH_FAILED;
        }
    }
    if (actualSeqKV != nullptr) {
        if (static_cast<uint32_t>(actualSeqKV->GetShapeSize()) != batchSize) {
            OP_LOGE(context->GetNodeName(), "actual_seq_lengths_kv size must equal batch size, but got %u and %u.",
                static_cast<uint32_t>(actualSeqKV->GetShapeSize()), batchSize);
            return ge::GRAPH_FAILED;
        }
        kvSeqLenList = actualSeqKV->GetData<int64_t>();
        if (kvSeqLenList == nullptr) {
            OP_LOGE(context->GetNodeName(), "failed to read actual_seq_lengths_kv in host tiling.");
            return ge::GRAPH_FAILED;
        }
    }

    const uint32_t qBlockNum = CeilDiv(seqLenQ, SPARSE_SIZE);
    const uint32_t qTileNum = CeilDiv(qBlockNum, SCORE_ROWS);
    const uint32_t kvBlockNum = CeilDiv(seqLenKV, SPARSE_SIZE);
    const uint32_t scoredKvBlockNum = kvBlockNum > 0 ? kvBlockNum - 1U : 0U;
    uint64_t totalTaskNum = 0;
    for (uint32_t bIdx = 0; bIdx < batchSize; ++bIdx) {
        const int64_t curQSeqlen = qSeqLenList == nullptr ? static_cast<int64_t>(seqLenQ) : qSeqLenList[bIdx];
        const int64_t curKvSeqlen = kvSeqLenList == nullptr ? static_cast<int64_t>(seqLenKV) : kvSeqLenList[bIdx];
        if (curQSeqlen < 0 || curQSeqlen > static_cast<int64_t>(seqLenQ) || curKvSeqlen < 0 ||
            curKvSeqlen > static_cast<int64_t>(seqLenKV)) {
            OP_LOGE(context->GetNodeName(),
                "actual sequence length of batch %u is out of the physical Q/K sequence range.", bIdx);
            return ge::GRAPH_FAILED;
        }
        const uint32_t curQSTileNum = CeilDiv(static_cast<uint32_t>(curQSeqlen), Q_TILE_SIZE);
        const uint32_t curTotalTaskNum = curQSTileNum * headNumQ;
        totalTaskNum += curTotalTaskNum;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t aicCores = platform.GetCoreNumAic();
    if (aicCores == 0 || totalTaskNum == 0) {
        OP_LOGE(context->GetNodeName(), "invalid AIC core count or empty task set.");
        return ge::GRAPH_FAILED;
    }
    const uint32_t usedCoreNum =
        static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(aicCores), totalTaskNum));

    const uint32_t stride = static_cast<uint32_t>(*strideValue);
    const uint32_t mL0TileSize = stride == 8U ? 128U : 64U;
    const uint32_t nL0TileSize = stride == 8U ? 128U : 64U;
    const uint32_t kL0TileSize = (stride == 8U ? 128U : 256U) * (isInt8 ? 2U : 1U);
    const uint32_t kL0LoopNum = stride * HEAD_DIM / kL0TileSize;

    AdaRelu2BlockEstimateTilingData tiling;
    tiling.set_batchSize(batchSize);
    tiling.set_seqLenQ(seqLenQ);
    tiling.set_seqLenKV(seqLenKV);
    tiling.set_headNumQ(headNumQ);
    tiling.set_headNumKV(headNumKV);
    tiling.set_headDim(HEAD_DIM);
    tiling.set_actualSeqLengthsSize(actualSeqQ == nullptr ? 0U : actualSeqQ->GetShapeSize());
    tiling.set_actualSeqLengthsKVSize(actualSeqKV == nullptr ? 0U : actualSeqKV->GetShapeSize());
    tiling.set_stride(stride);
    tiling.set_sparseSize(SPARSE_SIZE);
    tiling.set_scaleValue(*scaleValue);
    tiling.set_threshold(*thresholdValue);
    const uint32_t tilingKey = isInt8 ? ADA_RELU2_QBNSD_KVBNSD_INT8_KEY : ADA_RELU2_QBNSD_KVBNSD_KEY;
    tiling.set_inputLayout(tilingKey);
    tiling.set_qTileSize(Q_TILE_SIZE);
    tiling.set_qLoadChunk(Q_LOAD_CHUNK);
    tiling.set_kvTileSize(KV_TILE_SIZE);
    tiling.set_mL0TileSize(mL0TileSize);
    tiling.set_nL0TileSize(nL0TileSize);
    tiling.set_kL0TileSize(kL0TileSize);
    tiling.set_kL0LoopNum(kL0LoopNum);
    tiling.set_mL1SliceNum(M_L1_SLICE_NUM);
    tiling.set_qBlockNum(qBlockNum);
    tiling.set_qTileNum(qTileNum);
    tiling.set_kvBlockNum(kvBlockNum);
    tiling.set_scoredKvBlockNum(scoredKvBlockNum);
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_totalTaskNum(totalTaskNum);
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(tilingKey);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForAdaRelu2BlockEstimate(gert::TilingParseContext *context) {
    return context == nullptr ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AdaRelu2BlockEstimate)
    .Tiling(AdaRelu2BlockEstimateTilingFunc)
    .TilingParse<AdaRelu2BlockEstimateCompileInfo>(TilingPrepareForAdaRelu2BlockEstimate);
} // namespace optiling

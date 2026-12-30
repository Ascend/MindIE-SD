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

/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See THIRD_PARTY_LICENSES.txt in the repository root for the full text of the CANN license.
 */

#include "eagle_quant_block_sparse_attention_tiling.h"
#include <cmath>
#include <cstring>
#include "log/log.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include "err/ops_err.h"
#include "graph/types.h"
#include "graph/tensor.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_base.h" // provides ASCENDC_EXTERN_C

using namespace ge;
using namespace std;

constexpr int TND_DIM_T = 0;
constexpr int TND_DIM_N = 1;
constexpr int TND_DIM_D = 2;
constexpr int TND_DIM_NUM = 3;

constexpr int BNSD_DIM_B = 0;
constexpr int BNSD_DIM_N = 1;
constexpr int BNSD_DIM_S = 2;
constexpr int BNSD_DIM_D = 3;
constexpr int BNSD_DIM_NUM = 4;

constexpr int BSH_DIM_B = 0;
constexpr int BSH_DIM_S = 1;
constexpr int BSH_DIM_H = 2;

constexpr int QUERY_INDEX = 0;
constexpr int KEY_INDEX = 1;
constexpr int VALUE_INDEX = 2;
constexpr int BLOCK_SPARSE_MASK_INDEX = 3;
constexpr int ATTEN_MASK_INDEX = 4;
constexpr int BLOCK_SHAPE_INDEX = 5;
constexpr int ACTUAL_SEQ_LENGTHS_INDEX = 6;
constexpr int ACTUAL_SEQ_LENGTHS_KV_INDEX = 7;
constexpr int BLOCK_TABLE_INDEX = 8;
constexpr int QUERY_SCALE_INDEX = 9;
constexpr int KEY_SCALE_INDEX = 10;
constexpr int VALUE_SCALE_INDEX = 11;
constexpr int QUERY_LEVEL0_SCALE_INDEX = 12;
constexpr int KEY_LEVEL0_SCALE_INDEX = 13;
constexpr int VALUE_LEVEL0_SCALE_INDEX = 14;
constexpr int LEARNABLE_SINK_INDEX = 15;
constexpr int SOFTMAX_LSE_INDEX = 10;
constexpr int MAX_BLOCK_NUM_INDEX = 2;

constexpr int Q_INPUT_LAYOUT_INDEX = 0;
constexpr int KV_INPUT_LAYOUT_INDEX = 1;
constexpr int NUM_KEY_VALUE_HEADS_INDEX = 2;
constexpr int MASK_TYPE_INDEX = 3;
constexpr int SCALE_VALUE_INDEX = 4;
constexpr int INNER_PRECISE_INDEX = 5;
constexpr int BLOCK_SIZE_INDEX = 6;
constexpr int PRE_TOKENS_INDEX = 7;
constexpr int NEXT_TOKENS_INDEX = 8;
constexpr int SOFTMAX_LSE_FLAG_INDEX = 9;

constexpr int VALID_EMBEDDING_SIZE_64 = 64;
constexpr int VALID_EMBEDDING_SIZE_128 = 128;

constexpr int LSE_NO_OUT = 0;
constexpr int LSE_OUT = 1;

namespace optiling {

constexpr uint32_t BASIC_BLOCK_SIZE = 128;
constexpr uint32_t WORKSPACE_BLOCK_SIZE_DB = 131072;
constexpr uint32_t NUM3 = 3;
constexpr uint32_t SOC_VER_950_CODE = 4;
constexpr uint64_t INNER_PRECISE_OFFSET = 100000ULL;
constexpr uint32_t INF_WINDOW_SIZE_PRE_NEXT = 2147483647;
constexpr uint32_t SPARSE_PATTERN_MODE_MASK = 0;
constexpr uint32_t SPARSE_PATTERN_MODE_TABLE = 1;

constexpr uint32_t TILE_SIZE_128 = 128;
constexpr uint32_t TILE_SIZE_256 = 256;
constexpr uint32_t TILE_SIZE_512 = 512;
constexpr uint32_t D_SIZE_128 = 128;
constexpr uint32_t D_SIZE_256 = 256;

constexpr uint32_t SOLO_BUF = 1;
constexpr uint32_t DUO_BUF = 2;
constexpr uint32_t TRIO_BUF = 3;
constexpr uint32_t QUAD_BUF = 4;
constexpr uint32_t SEXT_BUF = 6;

std::unordered_map<std::string, std::string> inputLayoutMapQ2Kv = {{"TND", "TND"}, {"BNSD", "BNSD"}};

static inline bool IsInt8ProbabilityMode(uint32_t precision) { return precision == BsaInnerCalcPrec::PROB_SPLIT; }

static inline uint32_t CeilDiv(uint32_t n1, uint32_t n2) {
    if (n1 == 0) {
        return 0;
    }
    return (n2 != 0) ? ((n1 + n2 - 1) / n2) : n1;
}

static inline uint32_t GetQBlocks(int32_t qseqlen, int32_t x) {
    uint32_t qBlocksInX = CeilDiv(x, BASIC_BLOCK_SIZE);
    uint32_t completeXBlocks = x != 0 ? qseqlen / x : qseqlen / BASIC_BLOCK_SIZE;
    uint32_t remainingSeqlen = x != 0 ? qseqlen - completeXBlocks * x : qseqlen % BASIC_BLOCK_SIZE;
    uint32_t remainingBlocks = CeilDiv(remainingSeqlen, BASIC_BLOCK_SIZE);
    return qBlocksInX * completeXBlocks + remainingBlocks;
}

static inline uint32_t GetQNBlockTile() {
    uint32_t qNBlockTile = 1;
    return qNBlockTile;
}

ge::graphStatus BSATiling::GetNpuInfo(gert::TilingContext *bsaContext) {
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(bsaContext->GetPlatformInfo());

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    libapiSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();
    aivNum_ = ascendcPlatform.GetCoreNumAiv();
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    socVer_ = static_cast<uint32_t>(ascendcPlatform.GetSocVersion());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::ValidateTNDSeqlenSum(gert::TilingContext *bsaContext) {
    // 只在TND格式时进行校验
    if (qInputLayout_ != RFAQInputLayout::TND_Q || kvCacheLayout_ != RFAKvCacheLayout::TND) {
        return ge::GRAPH_SUCCESS;
    }

    // 计算所有batch的qseqlen之和
    int64_t sumQSeqlen = 0;
    int64_t sumKvSeqlen = 0;

    for (uint32_t i = 0; i < batch_; i++) {
        sumQSeqlen += qSeqLenList_[i];
        sumKvSeqlen += kvSeqLenList_[i];
    }

    // 校验qseqlen之和是否等于Q的T
    if (sumQSeqlen != totalTokensT_) {
        OP_LOGE(bsaContext->GetNodeName(),
            "TND format validation failed: sum of qseqlen across all batches (%ld) != Q T (%ld)", sumQSeqlen,
            totalTokensT_);
        return ge::GRAPH_FAILED;
    }

    // 校验kvseqlen之和是否等于KV的T
    if (sumKvSeqlen != totalTokensKv_) {
        OP_LOGE(bsaContext->GetNodeName(),
            "TND format validation failed: sum of kvseqlen across all batches (%ld) != KV T (%ld)", sumKvSeqlen,
            totalTokensKv_);
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::GetInputLayout(gert::TilingContext *bsaContext) {
    auto attrs = bsaContext->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(bsaContext, attrs);
    auto attrLayoutQ = attrs->GetAttrPointer<char>(Q_INPUT_LAYOUT_INDEX);
    auto attrLayoutKv = attrs->GetAttrPointer<char>(KV_INPUT_LAYOUT_INDEX);
    if (attrLayoutQ == nullptr || attrLayoutKv == nullptr) {
        OP_LOGE(bsaContext->GetNodeName(), "qInputLayout, kvInputLayout must be provided.");
        return ge::GRAPH_FAILED;
    }
    std::string qLayout(attrLayoutQ);
    std::string kvLayout(attrLayoutKv);
    auto it = inputLayoutMapQ2Kv.find(qLayout);
    auto itRev = inputLayoutMapQ2Kv.find(kvLayout);
    if (it == inputLayoutMapQ2Kv.end() || itRev == inputLayoutMapQ2Kv.end()) {
        OP_LOGE(bsaContext->GetNodeName(), "The inputLayout attrs only support TND/BNSD.");
        return ge::GRAPH_FAILED;
    } else if (it->second != kvLayout) {
        OP_LOGE(bsaContext->GetNodeName(), "QInputLayout and kvInputLayout must be the same.");
        return ge::GRAPH_FAILED;
    } else if (it->first == "TND") {
        qInputLayout_ = RFAQInputLayout::TND_Q;
        kvCacheLayout_ = RFAKvCacheLayout::TND;
    } else if (it->first == "BNSD") {
        qInputLayout_ = RFAQInputLayout::BNSD_Q;
        kvCacheLayout_ = RFAKvCacheLayout::BNSD;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::CheckQKVDtype(gert::TilingContext *bsaContext) {
    auto qInputDesc = bsaContext->GetInputDesc(QUERY_INDEX);
    auto kInputDesc = bsaContext->GetInputDesc(KEY_INDEX);
    auto vInputDesc = bsaContext->GetInputDesc(VALUE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(bsaContext, qInputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(bsaContext, kInputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(bsaContext, vInputDesc);
    dataType_ = qInputDesc->GetDataType();
    auto kDataType = kInputDesc->GetDataType();
    vDataType_ = vInputDesc->GetDataType();

    const auto *queryLevel0ScaleDesc = bsaContext->GetOptionalInputDesc(QUERY_LEVEL0_SCALE_INDEX);
    const auto *keyLevel0ScaleDesc = bsaContext->GetOptionalInputDesc(KEY_LEVEL0_SCALE_INDEX);
    const auto *valueLevel0ScaleDesc = bsaContext->GetOptionalInputDesc(VALUE_LEVEL0_SCALE_INDEX);
    if ((queryLevel0ScaleDesc != nullptr && queryLevel0ScaleDesc->GetDataType() != ge::DT_FLOAT) ||
        (keyLevel0ScaleDesc != nullptr && keyLevel0ScaleDesc->GetDataType() != ge::DT_FLOAT) ||
        (valueLevel0ScaleDesc != nullptr && valueLevel0ScaleDesc->GetDataType() != ge::DT_FLOAT)) {
        OP_LOGE(bsaContext->GetNodeName(), "queryLevel0Scale/keyLevel0Scale/valueLevel0Scale must use float32 dtype.");
        return ge::GRAPH_FAILED;
    }

    if (dataType_ == ge::DT_FLOAT4_E2M1) {
        if (qInputLayout_ != RFAQInputLayout::BNSD_Q || kvCacheLayout_ != RFAKvCacheLayout::BNSD) {
            OP_LOGE(bsaContext->GetNodeName(), "MXFP4 qmode2 only supports BNSD layout.");
            return ge::GRAPH_FAILED;
        }
        if (kDataType != ge::DT_FLOAT4_E2M1 || vDataType_ != ge::DT_FLOAT4_E2M1) {
            OP_LOGE(bsaContext->GetNodeName(), "MXFP4 mode requires query/key/value to all use float4_e2m1.");
            return ge::GRAPH_FAILED;
        }
        const auto *queryScaleDesc = bsaContext->GetOptionalInputDesc(QUERY_SCALE_INDEX);
        const auto *keyScaleDesc = bsaContext->GetOptionalInputDesc(KEY_SCALE_INDEX);
        const auto *valueScaleDesc = bsaContext->GetOptionalInputDesc(VALUE_SCALE_INDEX);
        if (queryScaleDesc == nullptr || keyScaleDesc == nullptr || valueScaleDesc == nullptr ||
            queryScaleDesc->GetDataType() != ge::DT_FLOAT8_E8M0 || keyScaleDesc->GetDataType() != ge::DT_FLOAT8_E8M0 ||
            valueScaleDesc->GetDataType() != ge::DT_FLOAT8_E8M0) {
            OP_LOGE(bsaContext->GetNodeName(), "MXFP4 mode requires query/key/value scales with float8_e8m0 dtype.");
            return ge::GRAPH_FAILED;
        }
        auto outputDesc = bsaContext->GetOutputDesc(0);
        OP_CHECK_NULL_WITH_CONTEXT(bsaContext, outputDesc);
        auto outputDtype = outputDesc->GetDataType();
        if (outputDtype != ge::DT_FLOAT16 && outputDtype != ge::DT_BF16) {
            OP_LOGE(bsaContext->GetNodeName(), "MXFP4 mode only supports float16 or bfloat16 output.");
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    if (dataType_ == ge::DT_FLOAT8_E4M3FN) {
        if (socVer_ != SOC_VER_950_CODE || kDataType != dataType_ ||
            (vDataType_ != ge::DT_FLOAT8_E4M3FN && vDataType_ != ge::DT_INT8)) {
            OP_LOGE(bsaContext->GetNodeName(), "MXFP8 requires 950, E4M3 Q/K and E4M3 V or INT8 V storage.");
            return ge::GRAPH_FAILED;
        }
        for (int index : {QUERY_SCALE_INDEX, KEY_SCALE_INDEX, VALUE_SCALE_INDEX}) {
            const auto *desc = bsaContext->GetOptionalInputDesc(index);
            if (desc == nullptr || desc->GetDataType() != ge::DT_FLOAT8_E8M0) {
                OP_LOGE(bsaContext->GetNodeName(), "MXFP8 requires E8M0 Q/K/V scales.");
                return ge::GRAPH_FAILED;
            }
        }
        return ge::GRAPH_SUCCESS;
    }
    if (dataType_ != ge::DT_FLOAT16 && dataType_ != ge::DT_BF16 && dataType_ != ge::DT_INT8) {
        OP_LOGE(bsaContext->GetNodeName(), "Unsupported query dtype %d.", static_cast<int>(dataType_));
        return ge::GRAPH_FAILED;
    }
    if (socVer_ == SOC_VER_950_CODE && dataType_ == ge::DT_INT8 && kDataType == ge::DT_INT8) {
        if (vDataType_ == ge::DT_FLOAT8_E4M3FN || vDataType_ == ge::DT_INT8) {
            return ge::GRAPH_SUCCESS;
        }
    }
    if (dataType_ != kDataType || dataType_ != vDataType_) {
        OP_LOGE(bsaContext->GetNodeName(), "Inconsistent Q/K/V dtype.");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::CheckQKVDimVal(
    gert::TilingContext *bsaContext, uint32_t kHeads, uint32_t vHeads, uint32_t kHeadDim, uint32_t vHeadDim) {
    if (numHeads_ == 0 || kvHeads_ == 0 || numHeads_ % kvHeads_ != 0) {
        OP_LOGE(bsaContext->GetNodeName(), "Q heads (%u) must be a positive multiple of KV heads (%u).", numHeads_,
            kvHeads_);
        return ge::GRAPH_FAILED;
    }
    if (embeddingSize_ != kHeadDim || embeddingSize_ != vHeadDim) {
        OP_LOGE(bsaContext->GetNodeName(),
            "Tensor query/key/value must have consistent headDim with each other, "
            "but got qHeadDim %u, kHeadDim %u, vHeadDim %u.",
            embeddingSize_, kHeadDim, vHeadDim);
        return ge::GRAPH_FAILED;
    }
    if (kvHeads_ != kHeads || kvHeads_ != vHeads) {
        OP_LOGE(bsaContext->GetNodeName(),
            "Tensor key/value must have consistent headNum with each other and attr kvHeads, "
            "but got kHeads %u, vHeads %u, kvHeads(attr) %u.",
            kHeads, vHeads, kvHeads_);
        return ge::GRAPH_FAILED;
    }
    if (dataType_ == ge::DT_FLOAT4_E2M1 && embeddingSize_ != VALID_EMBEDDING_SIZE_128) {
        OP_LOGE(bsaContext->GetNodeName(), "MXFP4 requires headDim 128, but got %u.", embeddingSize_);
        return ge::GRAPH_FAILED;
    }
    if ((embeddingSize_ != VALID_EMBEDDING_SIZE_128) && (embeddingSize_ != VALID_EMBEDDING_SIZE_64)) {
        OP_LOGE(bsaContext->GetNodeName(), "The supported headDim so far is 64 or 128, but got %u.", embeddingSize_);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::ParseQKVInTND(gert::TilingContext *bsaContext) {
    const auto *queryShape = bsaContext->GetInputShape(QUERY_INDEX);
    const auto *keyShape = bsaContext->GetInputShape(KEY_INDEX);
    const auto *valueShape = bsaContext->GetInputShape(VALUE_INDEX);
    if (queryShape == nullptr || keyShape == nullptr || valueShape == nullptr) {
        OP_LOGE(bsaContext->GetNodeName(), "Query/Key/Value shape is null");
        return ge::GRAPH_FAILED;
    }
    if (queryShape->GetStorageShape().GetDimNum() != TND_DIM_NUM ||
        keyShape->GetStorageShape().GetDimNum() != TND_DIM_NUM ||
        valueShape->GetStorageShape().GetDimNum() != TND_DIM_NUM) {
        OP_LOGE(bsaContext->GetNodeName(), "Tensor query/key/value must have 3 dimensions when layout is 'TND'.");
        return ge::GRAPH_FAILED;
    }
    totalTokensT_ = queryShape->GetStorageShape().GetDim(TND_DIM_T);
    totalTokensKv_ = keyShape->GetStorageShape().GetDim(TND_DIM_T);
    if (totalTokensKv_ != valueShape->GetStorageShape().GetDim(TND_DIM_T)) {
        OP_LOGE(bsaContext->GetNodeName(), "TND key and value must have the same token count.");
        return ge::GRAPH_FAILED;
    }
    numHeads_ = static_cast<uint32_t>(queryShape->GetStorageShape().GetDim(TND_DIM_N));
    auto kHeads = static_cast<uint32_t>(keyShape->GetStorageShape().GetDim(TND_DIM_N));
    auto vHeads = static_cast<uint32_t>(valueShape->GetStorageShape().GetDim(TND_DIM_N));
    embeddingSize_ = static_cast<uint32_t>(queryShape->GetStorageShape().GetDim(TND_DIM_D));
    auto embeddingSizeK = static_cast<uint32_t>(keyShape->GetStorageShape().GetDim(TND_DIM_D));
    auto embeddingSizeV = static_cast<uint32_t>(valueShape->GetStorageShape().GetDim(TND_DIM_D));
    if (CheckQKVDimVal(bsaContext, kHeads, vHeads, embeddingSizeK, embeddingSizeV) != ge::GRAPH_SUCCESS) {
        OP_LOGE(bsaContext->GetNodeName(), "Check query/key/value dim values failed.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::ParseQKVInBNSD(gert::TilingContext *bsaContext) {
    const auto *queryShape = bsaContext->GetInputShape(QUERY_INDEX);
    const auto *keyShape = bsaContext->GetInputShape(KEY_INDEX);
    const auto *valueShape = bsaContext->GetInputShape(VALUE_INDEX);
    if (queryShape == nullptr || keyShape == nullptr || valueShape == nullptr) {
        OP_LOGE(bsaContext->GetNodeName(), "Query/Key/Value shape is null");
        return ge::GRAPH_FAILED;
    }
    if (queryShape->GetStorageShape().GetDimNum() != BNSD_DIM_NUM ||
        keyShape->GetStorageShape().GetDimNum() != BNSD_DIM_NUM ||
        valueShape->GetStorageShape().GetDimNum() != BNSD_DIM_NUM) {
        OP_LOGE(bsaContext->GetNodeName(), "Tensor query/key/value must have 4 dimensions when layout is 'BNSD'.");
        return ge::GRAPH_FAILED;
    }
    batch_ = static_cast<uint32_t>(queryShape->GetStorageShape().GetDim(BNSD_DIM_B));
    auto kBatch = static_cast<uint32_t>(keyShape->GetStorageShape().GetDim(BNSD_DIM_B));
    auto vBatch = static_cast<uint32_t>(valueShape->GetStorageShape().GetDim(BNSD_DIM_B));
    numHeads_ = static_cast<uint32_t>(queryShape->GetStorageShape().GetDim(BNSD_DIM_N));
    auto kHeads = static_cast<uint32_t>(keyShape->GetStorageShape().GetDim(BNSD_DIM_N));
    auto vHeads = static_cast<uint32_t>(valueShape->GetStorageShape().GetDim(BNSD_DIM_N));
    embeddingSize_ = static_cast<uint32_t>(queryShape->GetStorageShape().GetDim(BNSD_DIM_D));
    auto embeddingSizeK = static_cast<uint32_t>(keyShape->GetStorageShape().GetDim(BNSD_DIM_D));
    auto embeddingSizeV = static_cast<uint32_t>(valueShape->GetStorageShape().GetDim(BNSD_DIM_D));
    maxQSeqlen_ = static_cast<uint32_t>(queryShape->GetStorageShape().GetDim(BNSD_DIM_S));
    maxKvSeqlen_ = static_cast<uint32_t>(keyShape->GetStorageShape().GetDim(BNSD_DIM_S));
    if (keyShape->GetStorageShape().GetDim(BNSD_DIM_S) != valueShape->GetStorageShape().GetDim(BNSD_DIM_S)) {
        OP_LOGE(bsaContext->GetNodeName(), "BNSD key and value must have the same sequence length.");
        return ge::GRAPH_FAILED;
    }
    if (batch_ != kBatch || batch_ != vBatch) {
        OP_LOGE(bsaContext->GetNodeName(),
            "Tensor query/key/value must have consistent batch with each other, "
            "but got qBatch %u, kBatch %u, vBatch %u.",
            batch_, kBatch, vBatch);
        return ge::GRAPH_FAILED;
    }
    if (CheckQKVDimVal(bsaContext, kHeads, vHeads, embeddingSizeK, embeddingSizeV) != ge::GRAPH_SUCCESS) {
        OP_LOGE(bsaContext->GetNodeName(), "Check query/key/value dim values failed.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::ParseRequiredTensors(gert::TilingContext *bsaContext) {
    if (CheckQKVDtype(bsaContext) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    ge::graphStatus ret = ge::GRAPH_SUCCESS;
    if (qInputLayout_ == RFAQInputLayout::TND_Q) {
        ret = ParseQKVInTND(bsaContext);
    } else if (qInputLayout_ == RFAQInputLayout::BNSD_Q) {
        ret = ParseQKVInBNSD(bsaContext);
    }
    return ret;
}

ge::graphStatus BSATiling::ParseSeqlensInTND(gert::TilingContext *bsaContext) {
    const auto *actualSeqLengths = bsaContext->GetOptionalInputTensor(ACTUAL_SEQ_LENGTHS_INDEX);
    const auto *actualSeqLengthsKv = bsaContext->GetOptionalInputTensor(ACTUAL_SEQ_LENGTHS_KV_INDEX);
    if (actualSeqLengths == nullptr || actualSeqLengthsKv == nullptr) {
        OP_LOGE(bsaContext->GetNodeName(),
            "ActualSeqLengths/actualSeqLengthsKv must be provided when corresponding layout is 'TND'.");
        return ge::GRAPH_FAILED;
    }
    batch_ = static_cast<uint32_t>(actualSeqLengths->GetShapeSize());
    auto batchKvS = static_cast<uint32_t>(actualSeqLengthsKv->GetShapeSize());
    if (batch_ != batchKvS) {
        OP_LOGE(bsaContext->GetNodeName(),
            "ActualSeqLengths & actualSeqLengthsKv must have consistent batch size, "
            "but got batch in actualSeqLengths: %u, batch in actualSeqLengthsKv: %u",
            batch_, batchKvS);
        return ge::GRAPH_FAILED;
    }
    qSeqLenList_ = actualSeqLengths->GetData<int64_t>();
    kvSeqLenList_ = actualSeqLengthsKv->GetData<int64_t>();
    useUniformQSeqlen_ = false;
    useUniformKvSeqlen_ = false;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::ParseSeqlensInBNSD(gert::TilingContext *bsaContext) {
    const auto *actualSeqLengths = bsaContext->GetOptionalInputTensor(ACTUAL_SEQ_LENGTHS_INDEX);
    const auto *actualSeqLengthsKv = bsaContext->GetOptionalInputTensor(ACTUAL_SEQ_LENGTHS_KV_INDEX);
    if (actualSeqLengths != nullptr && actualSeqLengthsKv != nullptr) {
        uint32_t batchQS = static_cast<uint32_t>(actualSeqLengths->GetShapeSize());
        uint32_t batchKvS = static_cast<uint32_t>(actualSeqLengthsKv->GetShapeSize());
        if (batch_ != batchKvS || batch_ != batchQS) {
            OP_LOGE(bsaContext->GetNodeName(),
                "ActualSeqLengths & actualSeqLengthsKv must have consistent batch size with each other and context,"
                "but got batch in actualSeqLengths: %u, batch in actualSeqLengthsKv: %u, "
                "batch in context(from query dim0): %u",
                batchQS, batchKvS, batch_);
            return ge::GRAPH_FAILED;
        }
        qSeqLenList_ = actualSeqLengths->GetData<int64_t>();
        kvSeqLenList_ = actualSeqLengthsKv->GetData<int64_t>();
        useUniformQSeqlen_ = false;
        useUniformKvSeqlen_ = false;
    } else if (actualSeqLengths == nullptr && actualSeqLengthsKv == nullptr) {
        useUniformQSeqlen_ = true;
        useUniformKvSeqlen_ = true;
    } else {
        OP_LOGE(bsaContext->GetNodeName(),
            "ActualSeqLengths & actualSeqLengthsKv must be either both provided, or neither provided.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::ParseSeqlens(gert::TilingContext *bsaContext) {
    ge::graphStatus ret = ge::GRAPH_SUCCESS;
    if (qInputLayout_ == RFAQInputLayout::TND_Q) {
        ret = ParseSeqlensInTND(bsaContext);
    } else if (qInputLayout_ == RFAQInputLayout::BNSD_Q) {
        ret = ParseSeqlensInBNSD(bsaContext);
    }
    return ret;
}

ge::graphStatus BSATiling::CheckSparsePattern(gert::TilingContext *bsaContext, const int64_t defaultShape) {
    const auto *blockSparseMaskDesc = bsaContext->GetInputDesc(BLOCK_SPARSE_MASK_INDEX);
    const auto *blockSparseMaskShape = bsaContext->GetInputShape(BLOCK_SPARSE_MASK_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(bsaContext, blockSparseMaskDesc);
    OP_CHECK_NULL_WITH_CONTEXT(bsaContext, blockSparseMaskShape);
    auto sparsePatternDtype = blockSparseMaskDesc->GetDataType();
    if (sparsePatternDtype == ge::DT_INT8) {
        sparsePatternMode_ = SPARSE_PATTERN_MODE_MASK;
    } else if (sparsePatternDtype == ge::DT_INT32) {
        sparsePatternMode_ = SPARSE_PATTERN_MODE_TABLE;
    } else {
        OP_LOGE(bsaContext->GetNodeName(),
            "BlockSparseMask only supports int8 mask or int32 sparse table, but got dtype %d.",
            static_cast<int32_t>(sparsePatternDtype));
        return ge::GRAPH_FAILED;
    }
    if (blockShapeX_ <= 0 || blockShapeY_ <= 0) {
        OP_LOGE(bsaContext->GetNodeName(),
            "BlockShape elems must be greater than 0, "
            "but got elem0: %ld, elem1: %ld.",
            blockShapeX_, blockShapeY_);
        return ge::GRAPH_FAILED;
    }
    if (dataType_ == ge::DT_FLOAT4_E2M1 && (blockShapeX_ != defaultShape || blockShapeY_ != defaultShape)) {
        OP_LOGE(bsaContext->GetNodeName(), "MXFP4 requires BlockShape [128, 128], but got [%ld, %ld].", blockShapeX_,
            blockShapeY_);
        return ge::GRAPH_FAILED;
    }
    if (blockShapeY_ % defaultShape != 0) {
        OP_LOGE(bsaContext->GetNodeName(),
            "BlockShape elem1 must be a multiple of 128 so far, "
            "but got elem1: %ld.",
            blockShapeY_);
        return ge::GRAPH_FAILED;
    }
    if (blockSparseMaskShape->GetStorageShape().GetDimNum() != 4) {
        OP_LOGE(bsaContext->GetNodeName(), "BlockSparseMask must have 4 dimensions.");
        return ge::GRAPH_FAILED;
    }
    uint32_t bsmBatch = blockSparseMaskShape->GetStorageShape().GetDim(0); // batch_size
    uint32_t bsmNumHead = blockSparseMaskShape->GetStorageShape().GetDim(1); // num_heads
    if (bsmBatch != batch_) {
        OP_LOGE(bsaContext->GetNodeName(),
            "BlockSparseMask must have consistent batch with context,"
            "but got BlockSparseMask batch(dim0): %u, context batch: %u.",
            bsmBatch, batch_);
        return ge::GRAPH_FAILED;
    }
    if (bsmNumHead != numHeads_) {
        OP_LOGE(bsaContext->GetNodeName(),
            "BlockSparseMask must have consistent numHeads with context,"
            "but got BlockSparseMask numHeads(dim1): %u, context numHeads: %u.",
            bsmNumHead, numHeads_);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::ParseSparsePattern(gert::TilingContext *bsaContext) {
    constexpr int64_t DEFAULT_BLOCK_SHAPE = 128;
    blockShapeX_ = DEFAULT_BLOCK_SHAPE;
    blockShapeY_ = DEFAULT_BLOCK_SHAPE;
    const auto *blockSparseMaskTensor = bsaContext->GetOptionalInputTensor(BLOCK_SPARSE_MASK_INDEX);
    const auto *blockShapeTensor = bsaContext->GetOptionalInputTensor(BLOCK_SHAPE_INDEX);

    if (blockSparseMaskTensor == nullptr) {
        OP_LOGE(bsaContext->GetNodeName(), "BlockSparseMask should be provided so far.");
        return ge::GRAPH_FAILED;
    }
    if (blockShapeTensor != nullptr) {
        uint32_t blockShapeElemNum = static_cast<uint32_t>(blockShapeTensor->GetShapeSize());
        if (blockShapeElemNum != 2) {
            OP_LOGE(bsaContext->GetNodeName(), "BlockShape elem num must be 2.");
            return ge::GRAPH_FAILED;
        }
        blockShapeList = blockShapeTensor->GetData<int64_t>();
        if (blockShapeList != nullptr) {
            blockShapeX_ = blockShapeList[0];
            blockShapeY_ = blockShapeList[1];
        }
    }
    if (CheckSparsePattern(bsaContext, DEFAULT_BLOCK_SHAPE) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::ParseAttenMask(gert::TilingContext *bsaContext) {
    const auto *rows = bsaContext->GetOptionalInputShape(ATTEN_MASK_INDEX);
    if (rows == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    const auto *desc = bsaContext->GetOptionalInputDesc(ATTEN_MASK_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(bsaContext, desc);
    if (dataType_ != ge::DT_FLOAT8_E4M3FN || desc->GetDataType() != ge::DT_INT32 || batch_ == 0 ||
        blockShapeX_ > INT32_MAX || blockShapeY_ > INT32_MAX) {
        OP_LOGE(bsaContext->GetNodeName(), "blockEffRows requires MXFP8, INT32 prefixes and valid batch/block sizes.");
        return ge::GRAPH_FAILED;
    }
    int64_t maxQ = maxQSeqlen_;
    int64_t maxKv = maxKvSeqlen_;
    if (!useUniformQSeqlen_) {
        OP_CHECK_NULL_WITH_CONTEXT(bsaContext, qSeqLenList_);
        OP_CHECK_NULL_WITH_CONTEXT(bsaContext, kvSeqLenList_);
        const bool bnsd = qInputLayout_ == RFAQInputLayout::BNSD_Q;
        for (uint32_t b = 0; b < batch_; ++b) {
            const int64_t q = qSeqLenList_[b];
            const int64_t kv = kvSeqLenList_[b];
            if (q < 0 || kv < 0 || q > INT32_MAX || kv > INT32_MAX ||
                (bnsd && (q > maxQSeqlen_ || kv > maxKvSeqlen_))) {
                OP_LOGE(bsaContext->GetNodeName(), "Invalid actual sequence length for blockEffRows.");
                return ge::GRAPH_FAILED;
            }
            maxQ = std::max(maxQ, q);
            maxKv = std::max(maxKv, kv);
        }
    }
    const int64_t nx = (maxQ + blockShapeX_ - 1) / blockShapeX_;
    const int64_t ny = (maxKv + blockShapeY_ - 1) / blockShapeY_;
    const auto &grid = bsaContext->GetInputShape(BLOCK_SPARSE_MASK_INDEX)->GetStorageShape();
    const auto &shape = rows->GetStorageShape();
    if (nx == 0 || ny == 0 || grid.GetDimNum() != 4 || grid.GetDim(2) != nx || grid.GetDim(3) != ny ||
        shape.GetDimNum() != 4 || shape.GetDim(0) != batch_ || shape.GetDim(1) != numHeads_ ||
        shape.GetDim(2) < std::max(nx, ny) || shape.GetDim(2) > UINT32_MAX || shape.GetDim(3) != 2) {
        OP_LOGE(bsaContext->GetNodeName(), "Expected blockEffRows[B,qHeads,maxBlockNum,2] covering the block grid.");
        return ge::GRAPH_FAILED;
    }
    maxBlockNumEff_ = static_cast<uint32_t>(shape.GetDim(2));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::ParseBlockTable(gert::TilingContext *bsaContext) {
    const auto *blockTableTensor = bsaContext->GetOptionalInputTensor(BLOCK_TABLE_INDEX);
    if (blockTableTensor != nullptr) {
        OP_LOGE(bsaContext->GetNodeName(), "Paged cache is NOT YET supported, therefore blockTable should be nullptr.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::ParseOptionalTensors(gert::TilingContext *bsaContext) {
    if (ParseSeqlens(bsaContext) != ge::GRAPH_SUCCESS || ParseSparsePattern(bsaContext) != ge::GRAPH_SUCCESS ||
        ParseAttenMask(bsaContext) != ge::GRAPH_SUCCESS || ParseBlockTable(bsaContext) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::ParseAttrs(gert::TilingContext *bsaContext) {
    auto attrs = bsaContext->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(bsaContext, attrs);
    if (attrs->GetAttrPointer<uint32_t>(NUM_KEY_VALUE_HEADS_INDEX) == nullptr) {
        OP_LOGE(bsaContext->GetNodeName(), "numKeyValueHeads is null");
        return ge::GRAPH_FAILED;
    }
    kvHeads_ = *attrs->GetAttrPointer<uint32_t>(NUM_KEY_VALUE_HEADS_INDEX);

    if (attrs->GetAttrPointer<float>(SCALE_VALUE_INDEX) == nullptr) {
        scaleValue_ = 1.0f / std::sqrt(static_cast<float>(embeddingSize_));
    } else {
        scaleValue_ = *attrs->GetAttrPointer<float>(SCALE_VALUE_INDEX);
    }

    if (attrs->GetAttrPointer<uint32_t>(MASK_TYPE_INDEX) != nullptr) {
        maskType_ = *attrs->GetAttrPointer<uint32_t>(MASK_TYPE_INDEX);
    }

    // 获取innerPrecise参数
    if (attrs->GetAttrPointer<uint32_t>(INNER_PRECISE_INDEX) != nullptr) {
        innerPrecise_ = *attrs->GetAttrPointer<uint32_t>(INNER_PRECISE_INDEX);
    }
    if (socVer_ == SOC_VER_950_CODE) {
        const auto *qInputDesc = bsaContext->GetInputDesc(QUERY_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(bsaContext, qInputDesc);
        if (innerPrecise_ != BsaInnerCalcPrec::LOW_HIGH_MIXED &&
            !(IsInt8ProbabilityMode(innerPrecise_) && qInputDesc->GetDataType() == ge::DT_INT8) &&
            !(innerPrecise_ == BsaInnerCalcPrec::LOW_HIGH_MIXED_EXP &&
                qInputDesc->GetDataType() == ge::DT_FLOAT4_E2M1)) {
            OP_LOGE(bsaContext->GetNodeName(),
                "On chip 950, innerPrec = 4 is supported; 5 requires MXFP4, 6 requires INT8 Q/K, "
                "but got %u.",
                innerPrecise_);
            return ge::GRAPH_FAILED;
        }
    } else {
        auto qInputDesc = bsaContext->GetInputDesc(QUERY_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(bsaContext, qInputDesc);
        auto dtypeQ = qInputDesc->GetDataType();
        if (innerPrecise_ != BsaInnerCalcPrec::ALL_HIGH && innerPrecise_ != BsaInnerCalcPrec::ALL_LOW) {
            OP_LOGE(bsaContext->GetNodeName(),
                "On chip 910 & 910_93, only innerPrec = 0 or 1 is supported, "
                "but got %u.",
                innerPrecise_);
            return ge::GRAPH_FAILED;
        } else if (innerPrecise_ == BsaInnerCalcPrec::ALL_LOW && dtypeQ == ge::DT_BF16) {
            OP_LOGE(bsaContext->GetNodeName(),
                "On chip 910 & 910_93, when query dtype is bfloat16, "
                "only innerPrec = 0 is supported, but got %u.",
                innerPrecise_);
            return ge::GRAPH_FAILED;
        }
    }
    // reserved yet non-configurable attrs
    int64_t blockSize = *attrs->GetAttrPointer<int64_t>(BLOCK_SIZE_INDEX);
    if (blockSize != 0) {
        OP_LOGE(bsaContext->GetNodeName(),
            "Since paged cache is not yet supported, "
            "blocksize must be 0, but got %ld.",
            blockSize);
        return ge::GRAPH_FAILED;
    }
    int64_t preTokens = *attrs->GetAttrPointer<int64_t>(PRE_TOKENS_INDEX);
    int64_t nextTokens = *attrs->GetAttrPointer<int64_t>(NEXT_TOKENS_INDEX);
    if (preTokens != INF_WINDOW_SIZE_PRE_NEXT || nextTokens != INF_WINDOW_SIZE_PRE_NEXT) {
        OP_LOGE(bsaContext->GetNodeName(),
            "Since windowed atten mask is not yet supported, "
            "preTokens & nextTokens must be 2147483647, but got %ld, %ld.",
            preTokens, nextTokens);
        return ge::GRAPH_FAILED;
    }
    auto softmaxLsePtr = attrs->GetAttrPointer<int64_t>(SOFTMAX_LSE_FLAG_INDEX);
    if (softmaxLsePtr == nullptr) {
        OP_LOGE(bsaContext->GetNodeName(), "Attr softmaxLseFlag is nullptr.");
        return ge::GRAPH_FAILED;
    } else if (*softmaxLsePtr == LSE_OUT) {
        softmaxLseFlag_ = true;
    } else if (*softmaxLsePtr == LSE_NO_OUT) {
        softmaxLseFlag_ = false;
    } else {
        OP_LOGE(bsaContext->GetNodeName(), "Attr softmaxLseFlag must be 0 or 1, but got: %ld.", *softmaxLsePtr);
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

void BSATiling::CalculateBatchTaskSplit(
    int64_t qSeqlen, uint32_t groupSize, uint32_t &curTaskNum, uint32_t &curQBlockNum) {
    uint32_t curQBlockTile = GetQNBlockTile();
    uint32_t qNBlockNumPerGroup = CeilDiv(groupSize, curQBlockTile);
    uint32_t curQNBlockNum = qNBlockNumPerGroup * kvHeads_;
    curTaskNum = GetQBlocks(qSeqlen, blockShapeX_) * curQNBlockNum;
    curQBlockNum = CeilDiv(qSeqlen, blockShapeX_) * numHeads_;
}

uint32_t BSATiling::GetCurQSTileNum950(int64_t curQSeqlen) {
    uint32_t fullXBlockNum = curQSeqlen / blockShapeX_;
    uint32_t tailXBlockSize = curQSeqlen % blockShapeX_;
    uint32_t qSTileNumPerFullXBlock = (blockShapeX_ + qBaseTile_ - 1) / qBaseTile_;
    uint32_t qSTileNumTailXBlock = (tailXBlockSize + qBaseTile_ - 1) / qBaseTile_;
    uint32_t curQSTileNum = qSTileNumPerFullXBlock * fullXBlockNum + qSTileNumTailXBlock;
    return curQSTileNum;
}

void BSATiling::CalcBaseTileTilingParams950() {
    qBaseTile_ = (blockShapeX_ > TILE_SIZE_128) ? TILE_SIZE_128 : blockShapeX_;
    if ((innerPrecise_ == BsaInnerCalcPrec::LOW_HIGH_MIXED || innerPrecise_ == BsaInnerCalcPrec::LOW_HIGH_MIXED_EXP ||
            IsInt8ProbabilityMode(innerPrecise_)) &&
        embeddingSize_ <= D_SIZE_128) {
        kvBaseTile_ = (dataType_ == ge::DT_FLOAT4_E2M1) ? TILE_SIZE_256 : TILE_SIZE_512;
    } else {
        kvBaseTile_ = TILE_SIZE_128;
    }
}

void BSATiling::CalcSplitCoreTilingParams950() {
    CalcBaseTileTilingParams950();
    for (uint32_t bIdx = 0; bIdx < batch_; bIdx++) {
        int64_t curQSeqlen = useUniformQSeqlen_ ? maxQSeqlen_ : qSeqLenList_[bIdx];
        int64_t curKvSeqlen = useUniformKvSeqlen_ ? maxKvSeqlen_ : kvSeqLenList_[bIdx];
        uint32_t curQSTileNum = GetCurQSTileNum950(curQSeqlen);
        uint32_t curBatchTaskNum = curQSTileNum * numHeads_;
        totalTaskNum_ += curBatchTaskNum;
        if (bIdx == 0) {
            firstBatchTaskNum_ = curBatchTaskNum;
        }
        maxQSeqlen_ = (curQSeqlen > maxQSeqlen_) ? curQSeqlen : maxQSeqlen_;
        maxKvSeqlen_ = (curKvSeqlen > maxKvSeqlen_) ? curKvSeqlen : maxKvSeqlen_;
    }
    blockDim_ = aicNum_;
    // mask2idx split core
    xBlockNumAligned_ = (maxQSeqlen_ + blockShapeX_ - 1) / blockShapeX_;
    yBlockNumAligned_ = (maxKvSeqlen_ + blockShapeY_ - 1) / blockShapeY_;
    uint32_t totalRowNumBlockMask = batch_ * numHeads_ * xBlockNumAligned_;
    avgRowPerSubCore_ = (totalRowNumBlockMask + aivNum_ - 1) / aivNum_;
    preActiveSubCoreNum_ = (totalRowNumBlockMask + avgRowPerSubCore_ - 1) / avgRowPerSubCore_;
    if (dataType_ == ge::DT_FLOAT8_E4M3FN) {
        // Each MIX block supplies one compute AIC and two AIVs for mask preprocessing.
        const uint32_t maskBlocks = CeilDiv(preActiveSubCoreNum_, 2U);
        blockDim_ = std::min(aicNum_, std::max(totalTaskNum_, maskBlocks));
    }
}

ge::graphStatus BSATiling::CalculateTaskSplit(gert::TilingContext *bsaContext) {
    // 计算总的Q块数量和最大KV块数量
    totalQBlocks_ = 0;

    if (batch_ == 0) {
        OP_LOGE(bsaContext->GetNodeName(), "batch_ is 0 in CalculateTaskSplit");
        return ge::GRAPH_FAILED;
    }

    // 根据useUniformQSeqlen_标志位决定分核时使用actualSeqLengths数组还是maxQSeqlen_
    uint32_t groupSize = numHeads_ / kvHeads_;

    // 遍历每个batch进行分核计算
    for (auto i = 0; i < batch_; i++) {
        // 根据useUniformQSeqlen_标志位决定使用actualSeqLengths数组还是maxQSeqlen_
        int64_t qSeqlen;
        if (useUniformQSeqlen_) {
            // BNSD格式下actualSeqLengths为nullptr，使用maxQSeqlen_作为统一的qseqlen值
            qSeqlen = static_cast<int64_t>(maxQSeqlen_);
        } else {
            // 使用actualSeqLengths数组（TND格式或BNSD格式但提供了actualSeqLengths）
            if (qSeqLenList_ == nullptr) {
                OP_LOGE(bsaContext->GetNodeName(), "qSeqLenList_ is nullptr, cannot calculate task split");
                return ge::GRAPH_FAILED;
            }
            qSeqlen = qSeqLenList_[i];
        }

        uint32_t curTaskNum = 0;
        uint32_t curQBlockNum = 0;
        CalculateBatchTaskSplit(qSeqlen, groupSize, curTaskNum, curQBlockNum);

        if (i == 0) {
            firstBatchTaskNum_ = curTaskNum;
            firstQBlockNum_ = curQBlockNum;
        }
        totalTaskNum_ += curTaskNum;
        totalQBlocks_ += curQBlockNum;
    }
    blockDim_ = std::min(aicNum_, totalTaskNum_);
    return ge::GRAPH_SUCCESS;
}

void BSATiling::CalcWorkspaceTilingParams950(gert::TilingContext *bsaContext) {
    uint64_t sparseRows = static_cast<uint64_t>(batch_) * numHeads_ * xBlockNumAligned_;
    selectIdxSize_ =
        (sparsePatternMode_ == SPARSE_PATTERN_MODE_TABLE) ? 0 : sparseRows * yBlockNumAligned_ * sizeof(int32_t);
    selectNumIdxSize_ = sparseRows * sizeof(int32_t);
    const auto *blockSparseMaskShape = bsaContext->GetInputShape(BLOCK_SPARSE_MASK_INDEX);
    maxKvBlockNum_ = blockSparseMaskShape->GetStorageShape().GetDim(3);
    workSpaceSize_ = libapiSize_ + selectIdxSize_ + selectNumIdxSize_;
    bsaContext->GetWorkspaceSizes(1)[0] = workSpaceSize_;
}

ge::graphStatus BSATiling::CalculateWorkSpace(gert::TilingContext *bsaContext) {
    if (blockDim_ == 0) {
        OP_LOGE(bsaContext->GetNodeName(), "blockDim is 0");
        return ge::GRAPH_FAILED;
    }

    const auto *blockSparseMaskShape = bsaContext->GetInputShape(BLOCK_SPARSE_MASK_INDEX);
    maxKvBlockNum_ = blockSparseMaskShape->GetStorageShape().GetDim(3);
    maxQBlockNum_ = blockSparseMaskShape->GetStorageShape().GetDim(2);
    selectIdxSize_ = (sparsePatternMode_ == SPARSE_PATTERN_MODE_TABLE) ? 0
                                                                       : CeilDiv(blockShapeX_, 128) *
            CeilDiv(maxKvBlockNum_, 32) * 32 * sizeof(uint32_t) * batch_ * numHeads_ * maxQBlockNum_;
    selectNumIdxSize_ = CeilDiv(blockShapeX_, 128) * sizeof(uint32_t) * 32 * batch_ * numHeads_ * maxQBlockNum_;
    int32_t syncSize_ = sizeof(uint32_t) * 256;

    mm1OutSize_ = blockDim_ * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
    smOnlineOutSize_ = blockDim_ * WORKSPACE_BLOCK_SIZE_DB * sizeof(uint16_t) * NUM3;
    mm2OutSize_ = blockDim_ * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;
    updateSize_ = blockDim_ * WORKSPACE_BLOCK_SIZE_DB * sizeof(float) * NUM3;

    workSpaceSize_ = libapiSize_ + mm1OutSize_ + smOnlineOutSize_ + mm2OutSize_ + updateSize_ + selectNumIdxSize_ +
        selectIdxSize_ + syncSize_;
    bsaContext->GetWorkspaceSizes(1)[0] = workSpaceSize_;
    uint32_t totalTaskNumMask = batch_ * numHeads_ * maxQBlockNum_;
    avgRowNumPerSubCore_ = CeilDiv(totalTaskNumMask, blockDim_ * 2);
    preActivateSubCoreNum_ = CeilDiv(totalTaskNumMask, avgRowNumPerSubCore_);

    return ge::GRAPH_SUCCESS;
}

void BSATiling::CalcMatmulPhaseL1TileInfo950() {
    uint32_t qBaseTileAligned128 = (qBaseTile_ + TILE_SIZE_128 - 1) / TILE_SIZE_128 * TILE_SIZE_128;
    uint32_t embeddingSizeAligned128 = (embeddingSize_ + TILE_SIZE_128 - 1) / TILE_SIZE_128 * TILE_SIZE_128;
    uint32_t kvBaseTileAligned128 = (kvBaseTile_ + TILE_SIZE_128 - 1) / TILE_SIZE_128 * TILE_SIZE_128;
    const bool isQMode2 = dataType_ == ge::DT_FLOAT4_E2M1;

    // 基本原则，Q的基块常驻在L1
    mm1L1TileM_ = qBaseTileAligned128;
    mm1L1TileKLeft_ = embeddingSizeAligned128;
    qL1BufNum_ = SOLO_BUF;
    if (embeddingSizeAligned128 == D_SIZE_256) {
        // K defaults to 2 buffers; MXFP4 QMode2 uses 4 buffers.
        // D is split by 256 and S2 is split by 128.
        // 可以证明，当Q常驻在L1时，无论D和kvBaseTile_为多少，均不会有QK的MTE2重复搬运
        mm1L1TileN_ = TILE_SIZE_128;
        mm1L1TileKRight_ = TILE_SIZE_256;
        kL1BufNum_ = isQMode2 ? QUAD_BUF : DUO_BUF;
        // V uses 3 buffers in MXFP4 QMode2. Other modes retain the
        // buffer count derived from kvBaseTile_.
        mm2L1TileN_ = TILE_SIZE_256;
        mm2L1TileKLeft_ = kvBaseTileAligned128;
        vL1BufNum_ = isQMode2 ? TRIO_BUF : TILE_SIZE_256 / kvBaseTileAligned128;
        // QMode2 keeps five QK tiles ahead of PV, so P needs PRE_LAUNCH + 1
        // stages. Other quant modes retain the original triple buffer.
        mm2L1TileM_ = qBaseTileAligned128;
        mm2L1TileKRight_ = kvBaseTileAligned128;
        pL1BufNum_ = isQMode2 ? SEXT_BUF : TRIO_BUF;
    } else if (embeddingSizeAligned128 == D_SIZE_128) {
        // K defaults to 2 buffers; MXFP4 QMode2 uses 4 buffers and S2=256.
        // Other modes retain S2=512.
        mm1L1TileN_ = (dataType_ == ge::DT_FLOAT4_E2M1) ? TILE_SIZE_256 : TILE_SIZE_512;
        mm1L1TileKRight_ = TILE_SIZE_128;
        kL1BufNum_ = isQMode2 ? QUAD_BUF : DUO_BUF;
        // QMode2 keeps QK three iterations ahead of PV, so V uses four buffers.
        // Other modes retain two buffers.
        mm2L1TileN_ = TILE_SIZE_128;
        mm2L1TileKLeft_ = kvBaseTileAligned128;
        vL1BufNum_ = isQMode2 ? QUAD_BUF : DUO_BUF;
        // QMode2 uses PRE_LAUNCH=3, so P needs four stages.
        // Other quant modes retain the original triple buffer.
        mm2L1TileM_ = qBaseTileAligned128;
        mm2L1TileKRight_ = kvBaseTileAligned128;
        pL1BufNum_ = isQMode2 ? QUAD_BUF : TRIO_BUF;
    }
}

ge::graphStatus BSATiling::FillTilingData(gert::TilingContext *bsaContext) {
    if (tilingData_ == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingData_->set_numHeads(numHeads_);
    tilingData_->set_embeddingSize(embeddingSize_);
    tilingData_->set_blockSize(blockSize_);
    tilingData_->set_kvHeads(kvHeads_);
    tilingData_->set_batch(batch_);
    tilingData_->set_maxNumBlocksPerBatch(maxNumBlocksPerBatch_);
    tilingData_->set_firstBatchTaskNum(firstBatchTaskNum_);
    tilingData_->set_totalTaskNum(totalTaskNum_);
    tilingData_->set_maskType(maskType_);

    tilingData_->set_blockShapeX(blockShapeX_);
    tilingData_->set_blockShapeY(blockShapeY_);

    tilingData_->set_firstQBlockNum(firstQBlockNum_);
    tilingData_->set_totalQBlocks(totalQBlocks_);
    tilingData_->set_maxKvBlockNum(maxKvBlockNum_);
    tilingData_->set_maxQBlockNum(maxQBlockNum_);
    tilingData_->set_avgRowNumPerSubCore(avgRowNumPerSubCore_);
    tilingData_->set_preActivateSubCoreNum(preActivateSubCoreNum_);

    tilingData_->set_kvCacheLayout(static_cast<uint32_t>(kvCacheLayout_));
    tilingData_->set_queryLayout(static_cast<uint32_t>(qInputLayout_));
    tilingData_->set_maxQSeqlen(maxQSeqlen_);
    tilingData_->set_maxKvSeqlen(maxKvSeqlen_);
    tilingData_->set_sparsePatternMode(sparsePatternMode_);
    tilingData_->set_maxBlockNumEff(maxBlockNumEff_);
    // BNSD格式下当actualSeqLengths为nullptr时，使用maxQSeqlen和maxKvSeqlen作为统一值
    tilingData_->set_useUniformQSeqlen(useUniformQSeqlen_ ? 1 : 0);
    tilingData_->set_useUniformKvSeqlen(useUniformKvSeqlen_ ? 1 : 0);

    // 生成tilingKey（按照开发规范：在tiling层生成）
    uint64_t tilingKey = GenerateTilingKey(bsaContext);
    if (dataType_ != ge::DT_FLOAT4_E2M1) {
        // All INT8 probability modes support the same layout/output combinations.
        uint64_t baseKey = softmaxLseFlag_ ? tilingKey - 100000000ULL : tilingKey;
        if (IsInt8ProbabilityMode(innerPrecise_)) {
            baseKey -= (innerPrecise_ - BsaInnerCalcPrec::LOW_HIGH_MIXED) * INNER_PRECISE_OFFSET;
        }
        if (baseKey != 9050010030444442ULL && baseKey != 9050010050444443ULL && baseKey != 9050010030455552ULL &&
            baseKey != 9050010050455553ULL && baseKey != 9050030030444442ULL && baseKey != 9050030050444443ULL &&
            baseKey != 9050030030455552ULL && baseKey != 9050030050455553ULL) {
            OP_LOGE(bsaContext->GetNodeName(), "Unsupported qmode1 tiling key: %lu.", tilingKey);
            return ge::GRAPH_FAILED;
        }
    }
    if (const auto *sink = bsaContext->GetOptionalInputDesc(LEARNABLE_SINK_INDEX)) {
        const auto *shape = bsaContext->GetOptionalInputShape(LEARNABLE_SINK_INDEX);
        if (tilingKey != 9050010050455553ULL || embeddingSize_ != D_SIZE_128 || sink->GetDataType() != ge::DT_FLOAT ||
            shape == nullptr || shape->GetStorageShape().GetDimNum() != 1 ||
            shape->GetStorageShape().GetDim(0) != numHeads_) {
            OP_LOGE(bsaContext->GetNodeName(), "Sink requires BNSD INT8/FP8 -> BF16, D128, float32 [H], LSE off.");
            return ge::GRAPH_FAILED;
        }
        tilingKey += 200000000ULL; // row statistics mode 2: fuse sink instead of exporting LSE
    }
    tilingData_->set_tilingKey(tilingKey);
    bsaContext->SetTilingKey(tilingKey);
    bsaContext->SetBlockDim(blockDim_);

    tilingData_->set_mm1OutSize(mm1OutSize_);
    tilingData_->set_smOnlineOutSize(smOnlineOutSize_);
    tilingData_->set_mm2OutSize(mm2OutSize_);
    tilingData_->set_updateSize(updateSize_);
    tilingData_->set_workSpaceSize(workSpaceSize_);
    tilingData_->set_scaleValue(scaleValue_);
    tilingData_->set_selectNumIdxSize(selectNumIdxSize_);
    tilingData_->set_selectIdxSize(selectIdxSize_);
    // fill 950 mask2idx tile info
    tilingData_->BsaMask2IdxTileInfo.set_xBlockNumAligned(xBlockNumAligned_);
    tilingData_->BsaMask2IdxTileInfo.set_yBlockNumAligned(yBlockNumAligned_);
    tilingData_->BsaMask2IdxTileInfo.set_avgRowPerSubCore(avgRowPerSubCore_);
    tilingData_->BsaMask2IdxTileInfo.set_preActiveSubCoreNum(preActiveSubCoreNum_);
    // fill 950 base tile info
    tilingData_->BsaBaseTileInfo.set_qBaseTile(qBaseTile_);
    tilingData_->BsaBaseTileInfo.set_kvBaseTile(kvBaseTile_);
    // fill 950 matmul phase L1 tile info
    tilingData_->BsaMmPhaseL1TileInfo.set_mm1L1TileM(mm1L1TileM_);
    tilingData_->BsaMmPhaseL1TileInfo.set_mm1L1TileN(mm1L1TileN_);
    tilingData_->BsaMmPhaseL1TileInfo.set_mm1L1TileKLeft(mm1L1TileKLeft_);
    tilingData_->BsaMmPhaseL1TileInfo.set_mm1L1TileKRight(mm1L1TileKRight_);
    tilingData_->BsaMmPhaseL1TileInfo.set_mm2L1TileM(mm2L1TileM_);
    tilingData_->BsaMmPhaseL1TileInfo.set_mm2L1TileN(mm2L1TileN_);
    tilingData_->BsaMmPhaseL1TileInfo.set_mm2L1TileKLeft(mm2L1TileKLeft_);
    tilingData_->BsaMmPhaseL1TileInfo.set_mm2L1TileKRight(mm2L1TileKRight_);
    tilingData_->BsaMmPhaseL1TileInfo.set_qL1BufNum(qL1BufNum_);
    tilingData_->BsaMmPhaseL1TileInfo.set_kL1BufNum(kL1BufNum_);
    tilingData_->BsaMmPhaseL1TileInfo.set_vL1BufNum(vL1BufNum_);
    tilingData_->BsaMmPhaseL1TileInfo.set_pL1BufNum(pL1BufNum_);
    return ge::GRAPH_SUCCESS;
}

uint64_t BSATiling::GenerateTilingKey(gert::TilingContext *bsaContext) {
    /**
     * 64位整数，使用十进制位域表示：
     * AAAABBBBCCCCDDDDEEEE
     * - 位0-1:   Q Layout（个位）      2=TND, 3=BNSD
     * - 位2-4:   Mask Type（千位）    0=NoMask, 3=CausalMask
     * - 位5-7:   Softmax Precision（十万位） 0=Float, 1=Half, 4=Default, 5=MXFP4 EXP, 6=INT8 Split
     * - 位8-10:  PagedCache Flag（千万位）  0=NoCache, 1=WithCache
     * - 位11-13: KV Layout（十亿位）   00=TND, 20=BNSD
     * - 位14-15: Data Type（百亿位）  00=FP16, 22=BF16
     * - 位16-18: Operator Category（千万亿位） 900=EagleQuantBlockSparseAttention910, 905=EagleQuantBlockSparseAttention950
     *
     * 示例：
     * - FP16, TND, TND, NoCache, Half, NoMask = 9000000030100002
     * - FP16, TND, TND, NoCache, Float, NoMask = 9000000030000002
     */

    uint64_t tilingKey = 9000000000000000ULL; // RFA基础值（Operator Category = 900）
    if (socVer_ == SOC_VER_950_CODE) {
        tilingKey = 9050000000000000ULL;
    }

    // [位14-15] Data Type（百亿位）
    if (dataType_ == ge::DT_FLOAT16) {
        tilingKey += 0; // 00 for FP16
    } else if (dataType_ == ge::DT_BF16) {
        tilingKey += 22220ULL; // 22 for BF16 -> 9000000030000002 + 22220 = 9000000030022222
    } else if (dataType_ == ge::DT_FLOAT8_E4M3FN || dataType_ == ge::DT_INT8 || dataType_ == ge::DT_FLOAT4_E2M1) {
        auto oOutputDesc = bsaContext->GetOutputDesc(0);
        OP_CHECK_NULL_WITH_CONTEXT(bsaContext, oOutputDesc);
        auto dtypeO = oOutputDesc->GetDataType();
        if (dtypeO == ge::DT_FLOAT16) {
            tilingKey += 44440ULL; // 11 for INT8 output with FP16
        } else if (dtypeO == ge::DT_BF16) {
            tilingKey += 55550ULL; // 33 for INT8 output with BF16
        }
    }

    // [位11-13] KV Layout（十亿位）
    if (kvCacheLayout_ == RFAKvCacheLayout::TND) {
        tilingKey += 30000000ULL; // 00 for TND
    } else if (kvCacheLayout_ == RFAKvCacheLayout::BNSD) {
        tilingKey += 50000000ULL; // 20 for BNSD
    }

    // [位8-10] PagedCache Flag（千万位）
    bool hasPagedCache = (bsaContext->GetOptionalInputTensor(BLOCK_TABLE_INDEX) != nullptr);
    if (hasPagedCache) {
        tilingKey += 1000000ULL; // 1 for WithCache
    }

    // [位5-7] Softmax Precision（十万位）
    tilingKey += innerPrecise_ * INNER_PRECISE_OFFSET;

    // [位2-4] Mask Type（千位）
    if (maskType_ == 3) { // Causal mask
        tilingKey += 3000ULL;
    }
    // maskType_ == 0: 0 for NoMask（默认值）

    // [位0-1] Q Layout（个位）
    if (qInputLayout_ == RFAQInputLayout::TND_Q) {
        tilingKey += 2; // 2 for TND
    } else if (qInputLayout_ == RFAQInputLayout::BNSD_Q) {
        tilingKey += 3; // 3 for BNSD
    }

    // Softmax LSE（亿位）— inherited from 71e9da7. Keep identical for qmode1/qmode2.
    if (softmaxLseFlag_) {
        tilingKey += 100000000ULL; // 1 for lse out
    }

    constexpr uint64_t QUANT_MODE_OFFSET = 10000000000ULL; // 10^10
    if (dataType_ == ge::DT_FLOAT4_E2M1) {
        tilingKey += QUANT_MODE_OFFSET * 2ULL;
    } else if (dataType_ == ge::DT_FLOAT8_E4M3FN) {
        tilingKey += QUANT_MODE_OFFSET * 3ULL;
    } else if (vDataType_ == ge::DT_FLOAT8_E4M3FN || vDataType_ == ge::DT_INT8) {
        tilingKey += QUANT_MODE_OFFSET * 1ULL;
    } else if (vDataType_ == ge::DT_FLOAT8_E5M2) {
        tilingKey += QUANT_MODE_OFFSET * 2ULL;
    }
    // vDataType 与 Q/K 相同时，加 0，保持兼容

    return tilingKey;
}

ge::graphStatus BSATiling::GetBsaTiling(
    gert::TilingContext *bsaContext, EagleQuantBlockSparseAttentionTilingData &tilingData) {
    tilingData_ = &tilingData;
    ge::graphStatus ret = GetNpuInfo(bsaContext);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(bsaContext->GetNodeName(), "GetNpuInfo failed");
        return ret;
    }
    if (GetInputLayout(bsaContext) != ge::GRAPH_SUCCESS || ParseAttrs(bsaContext) != ge::GRAPH_SUCCESS ||
        ParseRequiredTensors(bsaContext) != ge::GRAPH_SUCCESS ||
        ParseOptionalTensors(bsaContext) != ge::GRAPH_SUCCESS) {
        ret = ge::GRAPH_FAILED;
        return ret;
    }
    // 校验TND格式下qseqlen和kvseqlen之和是否分别等于Q和KV的T
    if (dataType_ == ge::DT_FLOAT8_E4M3FN) {
        // Each token has one E8M0 scale per 32 D elements, physically paired.
        for (int index : {9, 10}) {
            const auto *scaleShape = bsaContext->GetOptionalInputShape(index);
            const auto *inputShape = bsaContext->GetInputShape(index == 9 ? QUERY_INDEX : KEY_INDEX);
            if (scaleShape == nullptr || inputShape == nullptr) {
                return ge::GRAPH_FAILED;
            }
            const auto &shape = scaleShape->GetStorageShape();
            const auto &input = inputShape->GetStorageShape();
            size_t rank = input.GetDimNum();
            if (shape.GetDimNum() != rank + 1 || shape.GetDim(rank - 1) != embeddingSize_ / 64 ||
                shape.GetDim(rank) != 2) {
                OP_LOGE(bsaContext->GetNodeName(), "MX Q/K scale shape must be input.shape[:-1] + [D/64, 2].");
                return ge::GRAPH_FAILED;
            }
            for (size_t dim = 0; dim + 1 < rank; ++dim) {
                if (shape.GetDim(dim) != input.GetDim(dim)) {
                    OP_LOGE(bsaContext->GetNodeName(), "MX scale token/head dimensions must match Q/K.");
                    return ge::GRAPH_FAILED;
                }
            }
        }
        const auto *vScale = bsaContext->GetOptionalInputShape(11);
        if (vScale == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const auto &vs = vScale->GetStorageShape();
        bool validVScale = false;
        if (kvCacheLayout_ == RFAKvCacheLayout::BNSD) {
            validVScale = vs.GetDimNum() == 5 && vs.GetDim(0) == batch_ && vs.GetDim(1) == kvHeads_ &&
                vs.GetDim(2) == (maxKvSeqlen_ + 63) / 64 && vs.GetDim(3) == embeddingSize_ && vs.GetDim(4) == 2;
        } else {
            int64_t scaleGroups = 0;
            for (uint32_t b = 0; b < batch_; ++b) {
                scaleGroups += (kvSeqLenList_[b] + 63) / 64;
            }
            validVScale = vs.GetDimNum() == 4 && vs.GetDim(0) == scaleGroups && vs.GetDim(1) == kvHeads_ &&
                vs.GetDim(2) == embeddingSize_ && vs.GetDim(3) == 2;
        }
        if (!validVScale) {
            OP_LOGE(bsaContext->GetNodeName(), "MXFP8 V scale must use paired E8M0 groups along each KV sequence.");
            return ge::GRAPH_FAILED;
        }
    }
    ret = ValidateTNDSeqlenSum(bsaContext);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(bsaContext->GetNodeName(), "ValidateTNDSeqlenSum failed");
        return ret;
    }

    if (socVer_ == SOC_VER_950_CODE) {
        CalcSplitCoreTilingParams950();
        if (sparsePatternMode_ == SPARSE_PATTERN_MODE_TABLE) {
            const auto *blockSparseMaskShape = bsaContext->GetInputShape(BLOCK_SPARSE_MASK_INDEX);
            const int64_t tableShapeY = blockSparseMaskShape->GetStorageShape().GetDim(3);
            if (tableShapeY > yBlockNumAligned_) {
                OP_LOGE(bsaContext->GetNodeName(), "Sparse table width %ld must not exceed KV block count %u.",
                    tableShapeY, yBlockNumAligned_);
                return ge::GRAPH_FAILED;
            }
        }
        CalcMatmulPhaseL1TileInfo950();
        CalcWorkspaceTilingParams950(bsaContext);
    } else {
        ret = CalculateTaskSplit(bsaContext);
        if (ret != ge::GRAPH_SUCCESS) {
            OP_LOGE(bsaContext->GetNodeName(), "CalculateTaskSplit failed");
            return ret;
        }
        ret = CalculateWorkSpace(bsaContext);
        if (ret != ge::GRAPH_SUCCESS) {
            OP_LOGE(bsaContext->GetNodeName(), "CalculateWorkSpace failed");
            return ret;
        }
    }

    ret = FillTilingData(bsaContext);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(bsaContext->GetNodeName(), "FillTilingData failed");
        return ret;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BSATiling::BsaSetTilingData(
    gert::TilingContext *context, EagleQuantBlockSparseAttentionTilingData &tilingData) {
    OP_CHECK_IF(context->GetRawTilingData() == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR("EagleQuantBlockSparseAttention", "RawTilingData got from GE context is nullptr."),
        return ge::GRAPH_FAILED);
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ASCENDC_EXTERN_C ge::graphStatus TilingEagleQuantBlockSparseAttention(gert::TilingContext *context) {
    OP_CHECK_IF(context == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR("EagleQuantBlockSparseAttention", "Context is nullptr."), return ge::GRAPH_FAILED);
    EagleQuantBlockSparseAttentionTilingData tilingData;
    BSATiling bsaTiling;
    if (bsaTiling.GetBsaTiling(context, tilingData) == ge::GRAPH_SUCCESS) {
        bsaTiling.BsaSetTilingData(context, tilingData);
        return ge::GRAPH_SUCCESS;
    } else {
        OP_LOGE(context->GetNodeName(), "GetBsaTiling failed");
        return ge::GRAPH_FAILED;
    }
}

ASCENDC_EXTERN_C ge::graphStatus TilingPrepareForEagleQuantBlockSparseAttention(gert::TilingParseContext *context) {
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(EagleQuantBlockSparseAttention)
    .Tiling(TilingEagleQuantBlockSparseAttention)
    .TilingInputsDataDependency(
        {5, 6, 7}, {gert::TilingPlacement::TILING_ON_HOST, gert::TilingPlacement::TILING_ON_AICPU})
    .TilingParse<EagleQuantBlockSparseAttentionCompileInfo>(
        TilingPrepareForEagleQuantBlockSparseAttention); // 向框架注册入口函数;

} // namespace optiling

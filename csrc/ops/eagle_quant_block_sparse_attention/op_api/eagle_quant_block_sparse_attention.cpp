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

/*!
 * \file eagle_quant_block_sparse_attention.cpp
 * \brief
 */

#include "eagle_quant_block_sparse_attention.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(EagleQuantBlockSparseAttention);

static const aclTensor *ConvertIntArrayToTensor(const aclIntArray *intArray, aclOpExecutor *executor, DataType dtype) {
    if (intArray != nullptr) {
        const aclTensor *tensor = executor->ConvertToTensor(intArray, dtype);
        auto mutableTensor = const_cast<aclTensor *>(tensor);
        mutableTensor->SetStorageFormat(Format::FORMAT_ND);
        mutableTensor->SetViewFormat(Format::FORMAT_ND);
        mutableTensor->SetOriginalFormat(Format::FORMAT_ND);
        return tensor;
    }
    return executor->AllocTensor(dtype, Format::FORMAT_ND, Format::FORMAT_ND);
}

const std::array<const aclTensor *, 2> EagleQuantBlockSparseAttention(const aclTensor *query, const aclTensor *key,
    const aclTensor *value, const aclTensor *blockSparseMaskOptional, const aclTensor *attenMaskOptional,
    const aclIntArray *blockShapeOptional, const aclIntArray *actualSeqLengthsOptional,
    const aclIntArray *actualSeqLengthsKvOptional, const aclTensor *blockTableOptional,
    const aclTensor *queryScaleOptional, const aclTensor *keyScaleOptional, const aclTensor *valueScaleOptional,
    const aclTensor *queryLevel0ScaleOptional, const aclTensor *keyLevel0ScaleOptional,
    const aclTensor *valueLevel0ScaleOptional, const aclTensor *learnableSink, const char *qInputLayout,
    const char *kvInputLayout, int64_t numKeyValueHeads, int64_t maskType, double scaleValue, int64_t innerPrecise,
    int64_t blockSize, int64_t preTokens, int64_t nextTokens, int64_t softmaxLseFlag, aclOpExecutor *executor,
    DataType outDType) {
    const char *safeKvInputLayout = (kvInputLayout != nullptr) ? kvInputLayout : qInputLayout;

    L0_DFX(EagleQuantBlockSparseAttention, query, key, value, blockSparseMaskOptional, attenMaskOptional,
        blockShapeOptional, actualSeqLengthsOptional, actualSeqLengthsKvOptional, blockTableOptional,
        queryScaleOptional, keyScaleOptional, valueScaleOptional, queryLevel0ScaleOptional, keyLevel0ScaleOptional,
        valueLevel0ScaleOptional, learnableSink, qInputLayout, safeKvInputLayout, numKeyValueHeads, maskType,
        scaleValue, innerPrecise, blockSize, preTokens, nextTokens, softmaxLseFlag);

    const aclTensor *blockShapeOptionalTensor = nullptr;
    if (blockShapeOptional) {
        blockShapeOptionalTensor = ConvertIntArrayToTensor(blockShapeOptional, executor, DataType::DT_INT64);
    }
    const aclTensor *actualSeqTensor = nullptr;
    if (actualSeqLengthsOptional) {
        actualSeqTensor = ConvertIntArrayToTensor(actualSeqLengthsOptional, executor, DataType::DT_INT64);
    }
    const aclTensor *actualSeqKvTensor = nullptr;
    if (actualSeqLengthsKvOptional) {
        actualSeqKvTensor = ConvertIntArrayToTensor(actualSeqLengthsKvOptional, executor, DataType::DT_INT64);
    }

    auto attentionOutTensor = executor->AllocTensor(outDType, Format::FORMAT_ND, Format::FORMAT_ND);
    auto softmaxLseTensor = executor->AllocTensor(DataType::DT_FLOAT, Format::FORMAT_ND, Format::FORMAT_ND);

    // scaleValue is already float type, no need for cast
    auto ret = INFER_SHAPE(EagleQuantBlockSparseAttention,
        OP_INPUT(query, key, value, blockSparseMaskOptional, attenMaskOptional, blockShapeOptionalTensor,
            actualSeqTensor, actualSeqKvTensor, blockTableOptional, queryScaleOptional, keyScaleOptional,
            valueScaleOptional, queryLevel0ScaleOptional, keyLevel0ScaleOptional, valueLevel0ScaleOptional,
            learnableSink),
        OP_OUTPUT(attentionOutTensor, softmaxLseTensor),
        OP_ATTR(qInputLayout, safeKvInputLayout, static_cast<int64_t>(numKeyValueHeads), static_cast<int64_t>(maskType),
            static_cast<float>(scaleValue), static_cast<int64_t>(innerPrecise), static_cast<int64_t>(blockSize),
            static_cast<uint32_t>(preTokens), static_cast<int64_t>(nextTokens), static_cast<int64_t>(softmaxLseFlag)));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "EagleQuantBlockSparseAttention infer shape failed, scaleValue: %f.", scaleValue);
        return {nullptr, nullptr};
    }

    ADD_TO_LAUNCHER_LIST_AICORE(EagleQuantBlockSparseAttention,
        OP_INPUT(query, key, value, blockSparseMaskOptional, attenMaskOptional, blockShapeOptionalTensor,
            actualSeqTensor, actualSeqKvTensor, blockTableOptional, queryScaleOptional, keyScaleOptional,
            valueScaleOptional, queryLevel0ScaleOptional, keyLevel0ScaleOptional, valueLevel0ScaleOptional,
            learnableSink),
        OP_OUTPUT(attentionOutTensor, softmaxLseTensor),
        OP_ATTR(qInputLayout, safeKvInputLayout, static_cast<int64_t>(numKeyValueHeads), static_cast<int64_t>(maskType),
            static_cast<float>(scaleValue), static_cast<int64_t>(innerPrecise), static_cast<int64_t>(blockSize),
            static_cast<int64_t>(preTokens), static_cast<int64_t>(nextTokens), static_cast<int64_t>(softmaxLseFlag)));

    return {attentionOutTensor, softmaxLseTensor};
}
} // namespace l0op

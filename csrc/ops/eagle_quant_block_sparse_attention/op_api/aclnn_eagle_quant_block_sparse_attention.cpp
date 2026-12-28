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

#include "aclnn_eagle_quant_block_sparse_attention.h"

#include "eagle_quant_block_sparse_attention.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/common_types.h"
#include "opdev/op_errno.h"
#include "opdev/op_executor.h"
#include <acl/acl.h>
#include <algorithm>
#include <unordered_map>
#include <string>

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {

static constexpr uint64_t LSE_OUT = 1;

static bool CheckDataType(const aclTensor *query, const aclTensor *key, const aclTensor *value) {
    const DataType qDtype = query->GetDataType();
    const DataType kDtype = key->GetDataType();
    const DataType vDtype = value->GetDataType();

    static const std::unordered_map<DataType, std::vector<DataType>> validValueTypes = {
        {DataType::DT_FLOAT16, {DataType::DT_FLOAT16}}, {DataType::DT_BF16, {DataType::DT_BF16}},
        {DataType::DT_INT8, {DataType::DT_INT8, DataType::DT_FLOAT8_E4M3FN}},
        {DataType::DT_FLOAT8_E4M3FN, {DataType::DT_FLOAT8_E4M3FN, DataType::DT_INT8}},
        {DataType::DT_FLOAT4_E2M1, {DataType::DT_FLOAT4_E2M1}}};

    auto iter = validValueTypes.find(qDtype);
    if (iter == validValueTypes.end()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Unsupported query datatype %d.", static_cast<int>(qDtype));
        return false;
    }

    if (kDtype != qDtype || std::find(iter->second.begin(), iter->second.end(), vDtype) == iter->second.end()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Key/Value datatype mismatch with query.");
        return false;
    }

    return true;
}

static bool CheckMxfp4Params(const aclTensor *query, const aclTensor *queryScale, const aclTensor *keyScale,
    const aclTensor *valueScale, const aclTensor *attentionOut) {
    if (query->GetDataType() != DataType::DT_FLOAT4_E2M1) {
        return true;
    }

    if (queryScale == nullptr || keyScale == nullptr || valueScale == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "queryScale/keyScale/valueScale are required for MXFP4 inputs.");
        return false;
    }
    if (queryScale->GetDataType() != DataType::DT_FLOAT8_E8M0 || keyScale->GetDataType() != DataType::DT_FLOAT8_E8M0 ||
        valueScale->GetDataType() != DataType::DT_FLOAT8_E8M0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "MXFP4 scales must use DT_FLOAT8_E8M0.");
        return false;
    }
    if (attentionOut == nullptr ||
        (attentionOut->GetDataType() != DataType::DT_FLOAT16 && attentionOut->GetDataType() != DataType::DT_BF16)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "MXFP4 attentionOut must use DT_FLOAT16 or DT_BF16.");
        return false;
    }
    return true;
}

static bool CheckLevel0ScaleDataType(
    const aclTensor *queryLevel0Scale, const aclTensor *keyLevel0Scale, const aclTensor *valueLevel0Scale) {
    if ((queryLevel0Scale != nullptr && queryLevel0Scale->GetDataType() != DataType::DT_FLOAT) ||
        (keyLevel0Scale != nullptr && keyLevel0Scale->GetDataType() != DataType::DT_FLOAT) ||
        (valueLevel0Scale != nullptr && valueLevel0Scale->GetDataType() != DataType::DT_FLOAT)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "queryLevel0Scale/keyLevel0Scale/valueLevel0Scale must use DT_FLOAT.");
        return false;
    }
    return true;
}

static aclnnStatus CheckMandatoryTensors(const aclTensor *query, const aclTensor *key, const aclTensor *value) {
    CHECK_RET(query != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(key != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(value != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    return ACLNN_SUCCESS;
}

static aclnnStatus ParseblockShapeOptional(const aclIntArray *blockShapeOptional) {
    if (blockShapeOptional == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "blockShapeOptional is null.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    uint64_t size = blockShapeOptional->Size();
    if (size < 2) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "blockShapeOptional must contain at least two elements [x, y].");
        return ACLNN_ERR_PARAM_INVALID;
    }

    const int64_t *data = blockShapeOptional->GetData();
    if (data == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "blockShapeOptional data is null.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (data[0] <= 0 || data[1] <= 0) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "blockShapeOptional values must be positive, got [%ld, %ld].", data[0], data[1]);
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus ValidateParams(const aclTensor *query, const aclTensor *key, const aclTensor *value,
    const aclTensor *queryScale, const aclTensor *keyScale, const aclTensor *valueScale,
    const aclTensor *queryLevel0Scale, const aclTensor *keyLevel0Scale, const aclTensor *valueLevel0Scale,
    const aclTensor *attentionOut, char *qInputLayout, char *kvInputLayout, int64_t numKeyValueHeads,
    const aclIntArray *blockShapeOptional) {
    CHECK_RET(CheckMandatoryTensors(query, key, value) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_NULLPTR);

    if (!CheckDataType(query, key, value)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckMxfp4Params(query, queryScale, keyScale, valueScale, attentionOut)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckLevel0ScaleDataType(queryLevel0Scale, keyLevel0Scale, valueLevel0Scale)) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (qInputLayout == nullptr || kvInputLayout == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "Input layout strings are null.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    std::string qLayout(qInputLayout);
    std::string kvLayout(kvInputLayout);

    // 验证Q layout
    if (qLayout != "TND" && qLayout != "BNSD") {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "qInputLayout only supports TND or BNSD, got %s.", qLayout.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 验证KV layout
    if (kvLayout != "TND" && kvLayout != "BNSD") {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "kvInputLayout only supports TND or BNSD, got %s.", kvLayout.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 验证Q和KV格式一致性：如果其中一个是BNSD，另一个也必须是BNSD
    bool qIsBNSD = (qLayout == "BNSD");
    bool kvIsBNSD = (kvLayout == "BNSD");
    if (qIsBNSD != kvIsBNSD) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "Q and KV layouts must match: if one is BNSD, the other must also be BNSD. "
            "Q layout: %s, KV layout: %s",
            qLayout.c_str(), kvLayout.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }

    const auto &queryShape = query->GetViewShape();
    const auto &keyShape = key->GetViewShape();
    const auto &valueShape = value->GetViewShape();
    const size_t rank = kvIsBNSD ? 4 : 3;
    const size_t tokenAxis = kvIsBNSD ? 2 : 0;
    CHECK_RET(queryShape.GetDimNum() == rank && keyShape.GetDimNum() == rank && valueShape.GetDimNum() == rank,
        ACLNN_ERR_PARAM_INVALID);
    const int64_t qHeads = queryShape.GetDim(1);
    if (numKeyValueHeads <= 0 || qHeads <= 0 || qHeads % numKeyValueHeads != 0 ||
        keyShape.GetDim(1) != numKeyValueHeads || valueShape.GetDim(1) != numKeyValueHeads) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "Q heads (%ld) must be a positive multiple of KV heads (%ld), and K/V must match numKeyValueHeads.", qHeads,
            numKeyValueHeads);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (keyShape.GetDim(tokenAxis) != valueShape.GetDim(tokenAxis)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "K and V must have the same token count in layout %s.", kvLayout.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ParseblockShapeOptional(blockShapeOptional);
}

static aclnnStatus MakeContiguous(const aclTensor *&query, const aclTensor *&key, const aclTensor *&value,
    const aclTensor *&blockSparseMaskOptional, const aclTensor *&attenMaskOptional,
    const aclTensor *&blockTableOptional, const aclTensor *&queryScaleOptional, const aclTensor *&keyScaleOptional,
    const aclTensor *&valueScaleOptional, const aclTensor *&queryLevel0ScaleOptional,
    const aclTensor *&keyLevel0ScaleOptional, const aclTensor *&valueLevel0ScaleOptional, aclOpExecutor *executor) {
    query = l0op::Contiguous(query, executor);
    CHECK_RET(query != nullptr, ACLNN_ERR_PARAM_NULLPTR);

    key = l0op::Contiguous(key, executor);
    CHECK_RET(key != nullptr, ACLNN_ERR_PARAM_NULLPTR);

    value = l0op::Contiguous(value, executor);
    CHECK_RET(value != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    //新增blockSparseMaskOptional非空校验且必须为四维

    if (blockSparseMaskOptional != nullptr) {
        blockSparseMaskOptional = l0op::Contiguous(blockSparseMaskOptional, executor);
        CHECK_RET(blockSparseMaskOptional != nullptr, ACLNN_ERR_INNER_NULLPTR);
        if (blockSparseMaskOptional->GetStorageShape().GetDimNum() != 4) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "blockSparseMask must be 4D tensor");
            return ACLNN_ERR_PARAM_INVALID;
        }
        //CHECK_RET(blockSparseMaskOptional->GetStorageShape().GetDim() == 4, "blockSparseMask must be 4D tensor");
    }

    if (attenMaskOptional != nullptr) {
        attenMaskOptional = l0op::Contiguous(attenMaskOptional, executor);
        CHECK_RET(attenMaskOptional != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (blockTableOptional != nullptr) {
        blockTableOptional = l0op::Contiguous(blockTableOptional, executor);
        CHECK_RET(blockTableOptional != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (queryScaleOptional != nullptr) {
        queryScaleOptional = l0op::Contiguous(queryScaleOptional, executor);
        CHECK_RET(queryScaleOptional != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (keyScaleOptional != nullptr) {
        keyScaleOptional = l0op::Contiguous(keyScaleOptional, executor);
        CHECK_RET(keyScaleOptional != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (valueScaleOptional != nullptr) {
        valueScaleOptional = l0op::Contiguous(valueScaleOptional, executor);
        CHECK_RET(valueScaleOptional != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (queryLevel0ScaleOptional != nullptr) {
        queryLevel0ScaleOptional = l0op::Contiguous(queryLevel0ScaleOptional, executor);
        CHECK_RET(queryLevel0ScaleOptional != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (keyLevel0ScaleOptional != nullptr) {
        keyLevel0ScaleOptional = l0op::Contiguous(keyLevel0ScaleOptional, executor);
        CHECK_RET(keyLevel0ScaleOptional != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (valueLevel0ScaleOptional != nullptr) {
        valueLevel0ScaleOptional = l0op::Contiguous(valueLevel0ScaleOptional, executor);
        CHECK_RET(valueLevel0ScaleOptional != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus ValidateAdditionalParams(int64_t innerPrecise, const aclTensor *query, const aclTensor *attentionOut,
    uint64_t *workspaceSize, aclOpExecutor **executor) {
    const bool int8Probability = innerPrecise == 6 && query->GetDataType() == DataType::DT_INT8;
    if (innerPrecise != 0 && innerPrecise != 1 && innerPrecise != 4 && innerPrecise != 5 && !int8Probability) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "innerPrecise must be 0, 1, 4, 5 (MXFP4) or 6 (INT8 Q/K), got %ld.", innerPrecise);
        return ACLNN_ERR_PARAM_INVALID;
    }

    CHECK_RET(attentionOut != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(workspaceSize != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);

    return ACLNN_SUCCESS;
}

static string ConvertLayoutString(char *layoutStr) { return op::ToString(layoutStr).GetString(); }

} // namespace

__attribute__((visibility("default"))) aclnnStatus aclnnEagleQuantBlockSparseAttentionGetWorkspaceSize(
    const aclTensor *query, const aclTensor *key, const aclTensor *value, const aclTensor *blockSparseMask,
    const aclTensor *attenMaskOptional, const aclIntArray *blockShape, const aclIntArray *actualSeqLengthsOptional,
    const aclIntArray *actualSeqLengthsKvOptional, const aclTensor *blockTableOptional,
    const aclTensor *queryScaleOptional, const aclTensor *keyScaleOptional, const aclTensor *valueScaleOptional,
    const aclTensor *queryLevel0ScaleOptional, const aclTensor *keyLevel0ScaleOptional,
    const aclTensor *valueLevel0ScaleOptional, char *qInputLayout, char *kvInputLayout, int64_t numKeyValueHeads,
    int64_t maskType, double scaleValue, int64_t innerPrecise, int64_t blockSize, int64_t preTokens, int64_t nextTokens,
    int64_t softmaxLseFlag, aclTensor *attentionOut, aclTensor *softmaxLseOptional, uint64_t *workspaceSize,
    aclOpExecutor **executor) {
    return aclnnEagleQuantBlockSparseAttentionV2GetWorkspaceSize(query, key, value, blockSparseMask, attenMaskOptional,
        blockShape, actualSeqLengthsOptional, actualSeqLengthsKvOptional, blockTableOptional, queryScaleOptional,
        keyScaleOptional, valueScaleOptional, queryLevel0ScaleOptional, keyLevel0ScaleOptional,
        valueLevel0ScaleOptional, nullptr, qInputLayout, kvInputLayout, numKeyValueHeads, maskType, scaleValue,
        innerPrecise, blockSize, preTokens, nextTokens, softmaxLseFlag, attentionOut, softmaxLseOptional, workspaceSize,
        executor);
}

__attribute__((visibility("default"))) aclnnStatus aclnnEagleQuantBlockSparseAttentionV2GetWorkspaceSize(
    const aclTensor *query, const aclTensor *key, const aclTensor *value, const aclTensor *blockSparseMask,
    const aclTensor *attenMaskOptional, const aclIntArray *blockShape, const aclIntArray *actualSeqLengthsOptional,
    const aclIntArray *actualSeqLengthsKvOptional, const aclTensor *blockTableOptional,
    const aclTensor *queryScaleOptional, const aclTensor *keyScaleOptional, const aclTensor *valueScaleOptional,
    const aclTensor *queryLevel0ScaleOptional, const aclTensor *keyLevel0ScaleOptional,
    const aclTensor *valueLevel0ScaleOptional, const aclTensor *learnableSink, char *qInputLayout, char *kvInputLayout,
    int64_t numKeyValueHeads, int64_t maskType, double scaleValue, int64_t innerPrecise, int64_t blockSize,
    int64_t preTokens, int64_t nextTokens, int64_t softmaxLseFlag, aclTensor *attentionOut,
    aclTensor *softmaxLseOptional, uint64_t *workspaceSize, aclOpExecutor **executor) {
    aclnnStatus ret = ValidateParams(query, key, value, queryScaleOptional, keyScaleOptional, valueScaleOptional,
        queryLevel0ScaleOptional, keyLevel0ScaleOptional, valueLevel0ScaleOptional, attentionOut, qInputLayout,
        kvInputLayout, numKeyValueHeads, blockShape);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    if (query->GetDataType() == DataType::DT_FLOAT8_E4M3FN) {
        for (const auto *scale : {queryScaleOptional, keyScaleOptional, valueScaleOptional}) {
            CHECK_RET(scale != nullptr, ACLNN_ERR_PARAM_NULLPTR);
            CHECK_RET(scale->GetDataType() == DataType::DT_FLOAT8_E8M0, ACLNN_ERR_PARAM_INVALID);
        }
    }

    if (attenMaskOptional != nullptr &&
        (query->GetDataType() != DataType::DT_FLOAT8_E4M3FN || key->GetDataType() != DataType::DT_FLOAT8_E4M3FN ||
            attenMaskOptional->GetDataType() != DataType::DT_INT32 ||
            attenMaskOptional->GetViewShape().GetDimNum() != 4 || attenMaskOptional->GetViewShape().GetDim(3) != 2 ||
            blockSparseMask == nullptr)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "blockEffRows requires MXFP8 Q/K, a block pattern and INT32[B,H,L,2].");
        return ACLNN_ERR_PARAM_INVALID;
    }

    ret = ValidateAdditionalParams(innerPrecise, query, attentionOut, workspaceSize, executor);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    CHECK_RET(softmaxLseFlag == 0 || softmaxLseFlag == 1, ACLNN_ERR_PARAM_INVALID);
    if (softmaxLseFlag == LSE_OUT) {
        CHECK_RET(softmaxLseOptional != nullptr, ACLNN_ERR_PARAM_NULLPTR);
        CHECK_RET(softmaxLseOptional->GetDataType() == DataType::DT_FLOAT, ACLNN_ERR_PARAM_INVALID);
        const auto &qShape = query->GetViewShape();
        const auto &lseShape = softmaxLseOptional->GetViewShape();
        CHECK_RET(lseShape.GetDimNum() == qShape.GetDimNum(), ACLNN_ERR_PARAM_INVALID);
        for (size_t dim = 0; dim < qShape.GetDimNum(); ++dim) {
            const auto expected = dim + 1 == qShape.GetDimNum() ? 1 : qShape.GetDim(dim);
            CHECK_RET(lseShape.GetDim(dim) == expected, ACLNN_ERR_PARAM_INVALID);
        }
    }
    //去掉了idx ,idxnums
    L2_DFX_PHASE_1(aclnnEagleQuantBlockSparseAttentionV2,
        DFX_IN(query, key, value, blockSparseMask, attenMaskOptional, blockShape, actualSeqLengthsOptional,
            actualSeqLengthsKvOptional, blockTableOptional, queryScaleOptional, keyScaleOptional, valueScaleOptional,
            queryLevel0ScaleOptional, keyLevel0ScaleOptional, valueLevel0ScaleOptional, learnableSink, qInputLayout,
            kvInputLayout, numKeyValueHeads, maskType, scaleValue, innerPrecise, blockSize, preTokens, nextTokens,
            softmaxLseFlag),
        DFX_OUT(attentionOut, softmaxLseOptional));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto *executorImpl = uniqueExecutor.get();
    //新增blockSparseMaskOptional参数
    ret = MakeContiguous(query, key, value, blockSparseMask, attenMaskOptional, blockTableOptional, queryScaleOptional,
        keyScaleOptional, valueScaleOptional, queryLevel0ScaleOptional, keyLevel0ScaleOptional,
        valueLevel0ScaleOptional, executorImpl);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }

    if (learnableSink != nullptr) {
        learnableSink = l0op::Contiguous(learnableSink, executorImpl);
        CHECK_RET(learnableSink != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    string qInputLayoutStr = ConvertLayoutString(qInputLayout);
    string kvInputLayoutStr = ConvertLayoutString(kvInputLayout);
    //新增blockSparseMaskOptional参数
    auto outputs = l0op::EagleQuantBlockSparseAttention(query, key, value, blockSparseMask, attenMaskOptional,
        blockShape, actualSeqLengthsOptional, actualSeqLengthsKvOptional, blockTableOptional, queryScaleOptional,
        keyScaleOptional, valueScaleOptional, queryLevel0ScaleOptional, keyLevel0ScaleOptional,
        valueLevel0ScaleOptional, learnableSink, qInputLayoutStr.c_str(), kvInputLayoutStr.c_str(), numKeyValueHeads,
        maskType, scaleValue, innerPrecise, blockSize, preTokens, nextTokens, softmaxLseFlag, executorImpl,
        attentionOut->GetDataType());
    if (outputs[0] == nullptr || outputs[1] == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "EagleQuantBlockSparseAttention returned nullptr outputs.");
        return ACLNN_ERR_INNER_NULLPTR;
    }

    auto viewCopyResult = l0op::ViewCopy(outputs[0], attentionOut, executorImpl);
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    if (softmaxLseFlag == LSE_OUT) {
        auto viewCopyLseResult = l0op::ViewCopy(outputs[1], softmaxLseOptional, executorImpl);
        CHECK_RET(viewCopyLseResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    *workspaceSize = executorImpl->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

__attribute__((visibility("default"))) aclnnStatus aclnnEagleQuantBlockSparseAttentionV2(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream) {
    return aclnnEagleQuantBlockSparseAttention(workspace, workspaceSize, executor, stream);
}

__attribute__((visibility("default"))) aclnnStatus aclnnEagleQuantBlockSparseAttention(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream) {
    L2_DFX_PHASE_2(aclnnEagleQuantBlockSparseAttention);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif

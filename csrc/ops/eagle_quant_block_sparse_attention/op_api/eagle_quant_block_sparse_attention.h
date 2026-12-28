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

#ifndef EAGLE_QUANT_BLOCK_SPARSE_ATTENTION_H_
#define EAGLE_QUANT_BLOCK_SPARSE_ATTENTION_H_

#include <array>
#include "opdev/op_executor.h"
#include "opdev/common_types.h"

namespace l0op {

const std::array<const aclTensor *, 2> EagleQuantBlockSparseAttention(const aclTensor *query, const aclTensor *key,
    const aclTensor *value, const aclTensor *blockSparseMaskOptional, const aclTensor *attenMaskOptional,
    const aclIntArray *blockShapeOptional, const aclIntArray *actualSeqLengthsOptional,
    const aclIntArray *actualSeqLengthsKvOptional, const aclTensor *blockTableOptional,
    const aclTensor *queryScaleOptional, const aclTensor *keyScaleOptional, const aclTensor *valueScaleOptional,
    const aclTensor *queryLevel0ScaleOptional, const aclTensor *keyLevel0ScaleOptional,
    const aclTensor *valueLevel0ScaleOptional, const aclTensor *learnableSink, const char *qInputLayout,
    const char *kvInputLayout, int64_t numKeyValueHeads, int64_t maskType, double scaleValue, int64_t innerPrecise,
    int64_t blockSize, int64_t preTokens, int64_t nextTokens, int64_t softmaxLseFlag, aclOpExecutor *executor,
    op::DataType outDType);

} // namespace l0op

#endif // EAGLE_QUANT_BLOCK_SPARSE_ATTENTION_H_

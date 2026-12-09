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
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See THIRD_PARTY_LICENSES.txt in the repository root for the full text of the CANN license.
 */

/*!
 * \file ffn.h
 * \brief
 */

#ifndef OP_API_INC_LEVEL0_OP_FFN_OP_H
#define OP_API_INC_LEVEL0_OP_FFN_OP_H

#include "opdev/op_executor.h"

namespace l0op {
const aclTensor *EagleFfn(const aclTensor *x, const aclTensor *weight1, const aclTensor *weight2,
    const aclTensor *expertTokensOptional, const aclTensor *bias1Optional, const aclTensor *bias2Optional,
    const aclTensor *scaleOptional, const aclTensor *offsetOptional, const aclTensor *deqScale1Optional,
    const aclTensor *deqScale2Optional, const aclTensor *antiquantScale1Optional,
    const aclTensor *antiquantScale2Optional, const aclTensor *antiquantOffset1Optional,
    const aclTensor *antiquantOffset2Optional, const char *activation, int64_t innerPrecise, const op::DataType yDtype,
    bool tokensIndexFlag, aclOpExecutor *executor);
}

#endif

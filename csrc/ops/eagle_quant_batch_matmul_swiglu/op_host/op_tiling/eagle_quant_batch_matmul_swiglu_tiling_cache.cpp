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
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See THIRD_PARTY_LICENSES.txt in the repository root for the full text of the CANN license.
 */

/*!
 * \file eagle_quant_batch_matmul_swiglu_tiling_cache.cc
 * \brief function of tiling_cache
 */
#include "eagle_quant_batch_matmul_swiglu_tiling_cache.h"

namespace optiling {
EagleQuantBatchMatmulSwigluHashInput::EagleQuantBatchMatmulSwigluHashInput(
    const EagleQbmmInfo &params, const optiling::AiCoreParams &aicoreParams) {
    mSize = params.mSize;
    mSizePerNpu = params.mSizePerNpu;
    kSize = params.kSize;
    nSize = params.nSize;

    batchA1 = params.batchA1;
    batchA2 = params.batchA2;
    batchA3 = params.batchA3;
    batchA4 = params.batchA4;

    batchB1 = params.batchB1;
    batchB2 = params.batchB2;
    batchB3 = params.batchB3;
    batchB4 = params.batchB4;

    batchBias = params.batchBias;

    aDtype = static_cast<int32_t>(params.aDtype);
    bDtype = static_cast<int32_t>(params.bDtype);
    cDtype = static_cast<int32_t>(params.cDtype);
    biasDtype = static_cast<int32_t>(params.biasDtype);
    scaleDtype = static_cast<int32_t>(params.scaleDtype);
    outDtype = static_cast<int32_t>(params.outDtype);
    aicNum = static_cast<int32_t>(aicoreParams.aicNum);
    reserved = 0;

    bitField.transA = static_cast<uint16_t>(params.transA);
    bitField.transB = static_cast<uint16_t>(params.transB);
    bitField.hasBias = static_cast<uint16_t>(params.hasBias);
    bitField.aFormatNd = static_cast<uint16_t>(params.aFormat == ge::FORMAT_ND);
    bitField.bFormatNd = static_cast<uint16_t>(params.bFormat == ge::FORMAT_ND);
    bitField.cFormatNd = static_cast<uint16_t>(params.cFormat == ge::FORMAT_ND);

    bitField.isPerTensor = static_cast<uint16_t>(params.isPerTensor);
    bitField.isPertoken = static_cast<uint16_t>(params.isPertoken);

    bitField.reserved = 0U;
}
} // namespace optiling

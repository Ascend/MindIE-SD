/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See THIRD_PARTY_LICENSES.txt in the repository root for the full text of the CANN license.
 */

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

/*!
 * \file quant_batch_matmul_v4_compile_info.h
 * \brief
 */
#ifndef __OP_HOST_EAGLE_QUANT_BATCH_MATMUL_SWIGLU_COMPILE_INFO_H__
#define __OP_HOST_EAGLE_QUANT_BATCH_MATMUL_SWIGLU_COMPILE_INFO_H__

#include <cstdint>
#include <string>

#include "tiling/platform/platform_ascendc.h"
#include "platform/soc_spec.h"

namespace optiling {

struct EagleQuantBatchMatmulSwigluCompileInfo {
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l2Size;
    uint64_t l0cSize;
    uint64_t l0aSize;
    uint64_t l0bSize;
    uint32_t workspaceNum;
    uint32_t aivNum;
    uint32_t aicNum;
    bool supportL0c2Out;
    bool supportL12BtBf16;
    bool supportMmadS8S4;
    platform_ascendc::SocVersion socVersion;
    NpuArch npuArch;
    std::string socVersionStr = "";
};

} // namespace optiling
#endif // __OP_HOST_EAGLE_QUANT_BATCH_MATMUL_SWIGLU_COMPILE_INFO_H__

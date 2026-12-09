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
 * \file matmul_common_infershape.h
 * \brief
 */

#pragma once

#include "runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include "qbmm_compat.h"

namespace Ops {
namespace EagleQbmm {
bool BroadcastBatchDim(const char *op_name, int64_t dim_a, int64_t dim_b, int64_t &dim_out);
ge::graphStatus InferShapeForBatchMatMul(gert::InferShapeContext *context, const int32_t attr_adj_idx,
    const size_t input_bias_index, const bool is_x2_packed = false, const char *fused_op_type = "");
ge::graphStatus InferShapeRangeForBatchMatMul(
    gert::InferShapeRangeContext *context, const int32_t attr_adj_idx, const size_t input_bias_index);
bool CheckIsUnknownDimNum(const gert::Shape &shape);
} // namespace NN
} // namespace Ops

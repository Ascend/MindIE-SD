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
 * Upstream: norm/norm_common/op_kernel/reduce_common_regbase_part1.h
 * https://gitcode.com/cann/ops-nn/blob/a5a8fbf3e02d7632ffa2c56b29e8755f1aa62720/LICENSE for the full text.
 */

#pragma once
#include "eagle_split_norm_rope_concat_v2_reg_950.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
namespace eagle_snrc_v2 {
namespace reg950 {
// Adapted from CANN norm_common ComputeRstdNewtonRaphsonReg. The input already includes epsilon.
__simd_callee__ inline void ComputeRstd(V::RegTensor<float> &variance, V::MaskReg &all) {
    V::RegTensor<float> reciprocal, estimate, result, factor, residual, tmp;
    V::RegTensor<float> one, halfValue, infinity, zero;
    V::Duplicate(one, 1.0f);
    V::Div(reciprocal, one, variance, all);
    V::Sqrt(estimate, reciprocal, all);
    V::Muls(tmp, variance, -0.5f, all);
    V::Mul(tmp, tmp, estimate, all);
    V::Duplicate(factor, 1.5f);
    V::Mula(factor, tmp, estimate, all);
    V::Mul(result, estimate, factor, all);

    // Recover the residual using fused multiply-adds before the final half-step.
    V::Duplicate(residual, 1.0f);
    V::Muls(tmp, variance, -1.0f, all);
    V::Mula(residual, tmp, reciprocal, all);
    V::Muls(tmp, result, -1.0f, all);
    V::Mula(reciprocal, tmp, result, all);
    V::Mula(residual, variance, reciprocal, all);
    V::Mul(residual, residual, result, all);
    V::Duplicate(halfValue, 0.5f);
    V::Mula(result, residual, halfValue, all);

    constexpr float inf = __builtin_inff();
    V::MaskReg isInf, isZero;
    V::Compares<float, CMPMODE::EQ>(isInf, variance, inf, all);
    V::Compares<float, CMPMODE::EQ>(isZero, variance, 0.0f, all);
    V::Duplicate(zero, 0.0f);
    V::Select(result, zero, result, isInf);
    V::Duplicate(infinity, inf);
    V::Select(variance, infinity, result, isZero);
}
} // namespace reg950
} // namespace eagle_snrc_v2
#endif

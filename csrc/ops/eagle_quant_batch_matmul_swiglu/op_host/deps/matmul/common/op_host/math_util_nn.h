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
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See THIRD_PARTY_LICENSES.txt in the repository root for the full text of the CANN license.
 */

/*!
 * \file math_util_nn.h
 * \brief
 */
#pragma once

#include "util/math_util.h"

namespace Ops {
namespace EagleQbmm {
class MathUtil {
  public:
    template <typename T> static T CeilDivision(T num1, T num2) { return Ops::Base::CeilDiv(num1, num2); }

    static int64_t CeilDivision(int64_t num1, int32_t num2) {
        return Ops::Base::CeilDiv(num1, static_cast<int64_t>(num2));
    }

    template <typename T> static T Align(T num1, T num2) { return Ops::Base::CeilAlign(num1, num2); }
};
} // namespace NN
} // namespace Ops

namespace ops {
template <typename T> static T CeilAlign(T num1, T num2) { return Ops::Base::CeilAlign(num1, num2); }

template <typename T> static T FloorAlign(T num1, T num2) { return Ops::Base::FloorAlign(num1, num2); }

template <typename T> static T FloorDiv(T num1, T num2) { return Ops::Base::FloorDiv(num1, num2); }

template <typename T> static T CeilDiv(T num1, T num2) { return Ops::Base::CeilDiv(num1, num2); }
} // namespace ops

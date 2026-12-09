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
 * \file default_fusion_op.h
 * \brief
 */

#pragma once
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "../../utils/common_utils.h"
#include "../../utils/device_utils.h"

namespace Cmct {
namespace Gemm {
namespace Block {
template <typename DataTypeOut_, typename DataTypeIn_> class DefaultFusion {
  public:
    using DataTypeOut = DataTypeOut_;
    using DataTypeIn = DataTypeIn_;
    __aicore__ inline DefaultFusion(){};

    struct Arguments {};

    struct Params {};

    __aicore__ inline void Init(Params const &params, int64_t calcM, int64_t calcN, int64_t n) {}
    __aicore__ inline void InitBuffers() {}
    __aicore__ inline int64_t GetUbSizeOneM(int64_t ubCalcN) { return 0; }
    __aicore__ inline void Run(AscendC::LocalTensor<DataTypeOut> &dstLocal, AscendC::LocalTensor<DataTypeIn> &srcLocal,
        int64_t curAivM, int64_t curAivN, int64_t mIdx, int64_t nIdx) {
        dstLocal = srcLocal;
        return;
    }

    __aicore__ inline void operator()(AscendC::LocalTensor<DataTypeOut> &dstLocal,
        AscendC::LocalTensor<DataTypeIn> &srcLocal, int64_t curAivM, int64_t curAivN, int64_t mIdx, int64_t nIdx) {
        Run(dstLocal, srcLocal, curAivM, curAivN, mIdx, nIdx);
    }
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct

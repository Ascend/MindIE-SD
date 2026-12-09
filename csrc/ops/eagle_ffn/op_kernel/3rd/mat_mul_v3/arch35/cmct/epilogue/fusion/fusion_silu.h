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
 * \file fusion_silu.h
 * \brief silu(x) = x / (1 + e^-x)，AIV epilogue。
 */

#pragma once
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "../../utils/common_utils.h"
#include "../../utils/device_utils.h"
#include "fusion_regbase_act.h"

namespace Cmct {
namespace Gemm {
namespace Block {
template <typename DataTypeOut_, typename DataTypeIn_> class FusionSilu {
  public:
    using DataTypeOut = DataTypeOut_;
    using DataTypeIn = DataTypeIn_;
    static constexpr bool kRegBaseAct = true;
    __aicore__ inline FusionSilu(){};

    struct Arguments {
        GM_ADDR inputGmAddr{nullptr};
    };

    struct Params {
        GM_ADDR inputGmAddr{nullptr};
    };

    int64_t stageSize_{0};
    int64_t ubCalcM_{0};
    int64_t ubCalcN_{0};
    int64_t strideN_{0};
    AscendC::LocalTensor<DataTypeIn> inputLocal_;

    template <class LocalTensor>
    __aicore__ inline void Init(Params const &params, LocalTensor ubTensor, int64_t ubCalcM, int64_t ubCalcN,
        int64_t &ubOffset, int64_t &stageSize) {
        static constexpr int64_t stageNum = 2;
        int64_t lastUBSize = AscendC::TOTAL_UB_SIZE - ubOffset * sizeof(DataTypeIn);
        ASCENDC_ASSERT((lastUBSize > ubCalcN * sizeof(DataTypeIn)),
            { KERNEL_LOG(KERNEL_ERROR, , "ub size limit %ld, %ld!", lastUBSize, ubCalcN * sizeof(DataTypeIn)); });
        stageSize_ = AscendC::Std::min(
            static_cast<int64_t>(lastUBSize / stageNum / sizeof(DataTypeIn) / ubCalcN * ubCalcN), ubCalcM * ubCalcN);
        inputLocal_ = ubTensor[ubOffset];
        ubOffset += stageSize_;
        stageSize = stageSize_;
    }

    __aicore__ inline void operator()(const AscendC::LocalTensor<DataTypeIn> &srcLocal,
        AscendC::LocalTensor<DataTypeIn> &outputLocal, int64_t offset, int64_t curAivM, int64_t curAivN,
        int64_t strideN, int64_t stageSize) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        if constexpr (kRegBaseAct && !AscendC::IsSameType<DataTypeOut, DataTypeIn>::value) {
            // RegBase：寄存器内 silu+Cast RINT 就地写回（见 fusion_regbase_act.h 头注）
            auto dstView = outputLocal.template ReinterpretCast<DataTypeOut>();
            RegBaseAct::RegSiluB16<DataTypeOut>((__ubuf__ DataTypeOut *)dstView.GetPhyAddr(),
                (__ubuf__ DataTypeIn *)srcLocal.GetPhyAddr(), static_cast<uint32_t>(stageSize));
        } else {
            AscendC::Silu(outputLocal, srcLocal, stageSize);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __host_aicore__ static Params InitParams(Arguments const /* &args */, GM_ADDR /* workspaceGm */) { return {}; }
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct

/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#ifndef EQBSA_RESCALE_O_ARCH35_QMODE3_HPP
#define EQBSA_RESCALE_O_ARCH35_QMODE3_HPP

#include "block_epilogue_rescale_o_arch35_reg_high_prec_common.hpp"

namespace NpuArch::Epilogue {

struct QMode3OutputScale {
    static constexpr bool DEQUANTIZE_V = false;

    __aicore__ static inline __ubuf__ float *Denominator(
        AscendC::LocalTensor<float> &sum, AscendC::LocalTensor<float> &scratch, bool last, uint32_t rows) {
        if (last) {
            // ReO divides by 448 * sum. Keep the original sum intact for LSE.
            AscendC::Muls(scratch, sum, 448.0f, 2 * rows);
            AscendC::PipeBarrier<PIPE_V>();
            return (__ubuf__ float *)scratch.GetPhyAddr();
        }
        return (__ubuf__ float *)sum.GetPhyAddr();
    }
};

template <LseMode Mode = LseMode::NONE, LseFormat Format = LseFormat::BNS1, bool QIsTnd = false>
using EpilogueAtlasA5BsaQMode3RescaleO = EpilogueAtlasA5BsaRescaleO<QMode3OutputScale, Mode, Format, QIsTnd>;

} // namespace NpuArch::Epilogue
#endif // EQBSA_RESCALE_O_ARCH35_QMODE3_HPP

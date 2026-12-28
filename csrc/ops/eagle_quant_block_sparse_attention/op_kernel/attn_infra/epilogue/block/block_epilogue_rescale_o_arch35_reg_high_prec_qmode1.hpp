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

#ifndef EQBSA_RESCALE_O_ARCH35_QMODE1_HPP
#define EQBSA_RESCALE_O_ARCH35_QMODE1_HPP

#include "block_epilogue_rescale_o_arch35_reg_high_prec_common.hpp"

namespace NpuArch::Epilogue {

struct QMode1OutputScale {
    static constexpr bool DEQUANTIZE_V = true;

    // One zero-value logit per query head. QMode1 stores two lanes per row in the running sum.
    static __simd_vf__ inline void AddSink(__ubuf__ half *maxima, __ubuf__ float *sum, float sink, uint32_t rows) {
        using namespace AscendC::Reg;
        RegTensor<half> max16;
        RegTensor<float> max32, weight, even, odd, lo, hi;
        MaskReg active = UpdateMask<float>(rows);
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        static constexpr CastTrait castTrait = {
            RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(max16, maxima);
        Cast<float, half, castTrait>(max32, max16, active);
        LoadAlign<float, LoadDist::DIST_DINTLV_B32>(even, odd, sum);
        Duplicate(weight, sink);
        Sub(weight, weight, max32, active);
        Exp(weight, weight, active);
        Add(even, even, weight, active);
        Interleave(lo, hi, even, even);
        StoreAlign<float>(sum, lo, all);
        StoreAlign<float>(sum + 64, hi, all);
    }

    __aicore__ static inline __ubuf__ float *Denominator(
        AscendC::LocalTensor<float> &sum, AscendC::LocalTensor<float> &, bool, uint32_t) {
        return (__ubuf__ float *)sum.GetPhyAddr();
    }
};

template <LseMode Mode = LseMode::NONE, LseFormat Format = LseFormat::BNS1, bool QIsTnd = false>
using EpilogueAtlasA5BsaQMode1RescaleO = EpilogueAtlasA5BsaRescaleO<QMode1OutputScale, Mode, Format, QIsTnd>;

} // namespace NpuArch::Epilogue
#endif // EQBSA_RESCALE_O_ARCH35_QMODE1_HPP

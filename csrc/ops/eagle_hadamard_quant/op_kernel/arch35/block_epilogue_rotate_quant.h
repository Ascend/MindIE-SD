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
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See THIRD_PARTY_LICENSES.txt in the repository root for the full text of the CANN license.
 */

/*!
 * \file block_epilogue_rotate_quant.h
 * \brief Block epilogue for rotate quantization with MX FP4/FP8 support
 */

#pragma once
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "tensor_api/tensor.h"
#include "rotate_quant_tiling_data.h"

namespace HadamardQuantKernelArch35 {

template <typename DataTypeOut_> class MxQuant {
  public:
    using DataTypeOut = DataTypeOut_;

    static_assert(
        AscendC::IsSameType<DataTypeOut, fp8_e4m3fn_t>::value || AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value,
        "Expected FP8-E4M3 or FP4-E2M1 output.");

    __aicore__ inline MxQuant() = default;

    __aicore__ inline void GroupMaxExp(__ubuf__ bfloat16_t *src, __ubuf__ uint16_t *maxExp, uint32_t totalCount) {
        if ASCEND_IS_AIC {
            return;
        }
        constexpr uint16_t VL_FOR_16F = static_cast<uint16_t>(asc_get_vf_len() / sizeof(bfloat16_t));
        MxMaxExpVfParams params{src, maxExp, DataLoopCount(totalCount), totalCount};
        if (totalCount % (static_cast<uint32_t>(VL_FOR_16F) * INTERLEAVED_REG_FACTOR) == 0) {
            asc_vf_call<MaxExpVf<true, true>>(params);
        } else if (totalCount % INTERLEAVED_REG_FACTOR == 0) {
            asc_vf_call<MaxExpVf<false, true>>(params);
        } else {
            asc_vf_call<MaxExpVf<false, false>>(params);
        }
    }

    __aicore__ inline void GenScale(
        __ubuf__ uint16_t *maxExp, __ubuf__ uint16_t *scale, __ubuf__ uint16_t *reciprocal, uint32_t totalScale) {
        if ASCEND_IS_AIC {
            return;
        }
        constexpr uint16_t VL_FOR_16F = static_cast<uint16_t>(asc_get_vf_len() / sizeof(bfloat16_t));
        const auto loops = static_cast<uint16_t>(CeilDiv(totalScale, static_cast<uint32_t>(VL_FOR_16F)));
        constexpr uint16_t fpEmax =
            AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value ? FP4_E2M1_MAX_EXP : FP8_E4M3_MAX_EXP;
        MxScaleVfParams params{maxExp, scale, reciprocal, loops, fpEmax, totalScale};
        if (totalScale % VL_FOR_16F == 0) {
            asc_vf_call<ScaleOcpVf<true>>(params);
        } else {
            asc_vf_call<ScaleOcpVf<false>>(params);
        }
    }

    __aicore__ inline void Quantize(
        __ubuf__ bfloat16_t *src, __ubuf__ uint16_t *reciprocal, __ubuf__ int8_t *output, uint32_t totalCount) {
        if ASCEND_IS_AIC {
            return;
        }
        constexpr uint16_t VL_FOR_16F = static_cast<uint16_t>(asc_get_vf_len() / sizeof(bfloat16_t));
        MxQuantizeVfParams params{src, reciprocal, output, DataLoopCount(totalCount), totalCount};
        if constexpr (AscendC::IsSameType<DataTypeOut, fp8_e4m3fn_t>::value) {
            if (totalCount % (static_cast<uint32_t>(VL_FOR_16F) * INTERLEAVED_REG_FACTOR) == 0) {
                asc_vf_call<QuantizeFp8Vf<true>>(params);
            } else {
                asc_vf_call<QuantizeFp8Vf<false>>(params);
            }
        } else {
            asc_vf_call<QuantizeFp4Vf>(params);
        }
    }
    __aicore__ inline void TransScaleLayout(
        __ubuf__ int8_t *src, __ubuf__ int8_t *dst, uint16_t mSize, uint16_t scaleBlockN) {
        if ASCEND_IS_AIC {
            return;
        }
        MxTransScaleVfParams params{src, dst, mSize, scaleBlockN};
        asc_vf_call<TransScaleVf>(params);
    }

    __aicore__ inline void TransFp4OutLayout(
        __ubuf__ int8_t *src, __ubuf__ int8_t *dst, uint16_t mSize, uint16_t nSize) {
        if ASCEND_IS_AIC {
            return;
        }
        const uint32_t packedBytes = static_cast<uint32_t>(nSize) / 2;
        MxTransFp4OutVfParams params{
            src, dst, mSize, static_cast<uint16_t>(packedBytes), AlignUp(packedBytes, 16U), AlignUp(packedBytes, 32U)};
        asc_vf_call<TransFp4OutVf>(params);
    }

  private:
    // ---- Quantization constants ----
    static constexpr uint16_t MAX_EXP_FOR_BF16 = 0x7f80;
    static constexpr uint16_t MAX_EXP_FOR_FP8 = 0x00ff;
    static constexpr uint16_t BF16_EXP_BIAS = 0x7f00;
    static constexpr int16_t SHR_NUM_FOR_BF16 = 7;
    static constexpr uint16_t FP8_E4M3_MAX_EXP = 0x0400;
    static constexpr uint16_t FP4_E2M1_MAX_EXP = 0x0100;
    static constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81;
    static constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040;
    static constexpr uint32_t INTERLEAVED_REG_FACTOR = 2;
    static constexpr uint32_t HALF_REG_FACTOR = 2;
    static constexpr uint32_t BLOCK_SIZE = 32; // MX group size
    static constexpr uint32_t OUT_ELE_NUM_ONE_BLK = 64; // PACK4_B32 elements per block

    // ---- Cast traits (named by bit-width; RoundMode lives in AscendC, not AscendC::Reg) ----
    // Narrowing fp32 -> FP8 with saturation (clamps instead of inf).
    static constexpr AscendC::Reg::CastTrait CT_32F_TO_FP8_SAT = {AscendC::Reg::RegLayout::ZERO,
        AscendC::Reg::SatMode::SAT, AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

    // Widening 16F -> fp32, layout ZERO / ONE halves (Sat/Round ignored for widening).
    static constexpr AscendC::Reg::CastTrait CT_16F_TO_32F_ZERO = {AscendC::Reg::RegLayout::ZERO,
        AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr AscendC::Reg::CastTrait CT_16F_TO_32F_ONE = {AscendC::Reg::RegLayout::ONE,
        AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    // ---- Vf parameter structs: raw __ubuf__ pointers + shape info ----
    struct MxMaxExpVfParams {
        __ubuf__ bfloat16_t *srcAddr;
        __ubuf__ uint16_t *maxExpAddr;
        uint16_t loopCount;
        uint32_t totalCount;
    };

    struct MxScaleVfParams {
        __ubuf__ uint16_t *maxExpAddr;
        __ubuf__ uint16_t *yScaleAddr; // E8M0 packed into an int8 buffer, written as u16
        __ubuf__ uint16_t *reciprocalAddr;
        uint16_t loopCount;
        uint16_t fpEmax;
        uint32_t totalScale;
    };

    struct MxQuantizeVfParams {
        __ubuf__ bfloat16_t *srcAddr;
        __ubuf__ uint16_t *reciprocalAddr;
        __ubuf__ int8_t *yAddr;
        uint16_t loopCount;
        uint32_t totalCount;
    };

    struct MxTransScaleVfParams {
        __ubuf__ int8_t *srcAddr;
        __ubuf__ int8_t *dstAddr;
        uint16_t mSize;
        uint16_t scaleBlockN;
    };

    struct MxTransFp4OutVfParams {
        __ubuf__ int8_t *srcAddr;
        __ubuf__ int8_t *dstAddr;
        uint16_t mSize;
        uint16_t copyCount; // nSize / 2 bytes per row
        uint32_t srcRowStride; // Align16(nSize / 2)
        uint32_t dstRowStride; // Align32(nSize / 2)
    };

    // ---- Loop count derivation ----
    __aicore__ inline static uint16_t DataLoopCount(uint32_t totalCount) {
        constexpr uint16_t VL_FOR_16F = static_cast<uint16_t>(asc_get_vf_len() / sizeof(bfloat16_t));
        return static_cast<uint16_t>(CeilDiv(totalCount, static_cast<uint32_t>(VL_FOR_16F) * INTERLEAVED_REG_FACTOR));
    }

    static __simd_callee__ inline void ScaleReciprocalTailCallee(AscendC::Reg::RegTensor<uint16_t> &sharedExp,
        AscendC::Reg::RegTensor<uint16_t> &halfScale, AscendC::Reg::RegTensor<uint16_t> &scaleBias,
        AscendC::Reg::RegTensor<uint16_t> &nanReg, AscendC::Reg::RegTensor<uint16_t> &zeroReg,
        AscendC::Reg::RegTensor<uint16_t> &specialReg, AscendC::Reg::MaskReg &finiteMask,
        AscendC::Reg::MaskReg &zeroMask, AscendC::Reg::MaskReg &mask, __ubuf__ uint16_t *&reciprocalAddr,
        uint16_t vlHalf) {
        AscendC::Reg::MaskReg specialMask;
        AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::EQ>(specialMask, sharedExp, scaleBias, mask);
        AscendC::Reg::Sub(halfScale, scaleBias, sharedExp, mask);
        AscendC::Reg::Select<uint16_t>(halfScale, halfScale, nanReg, finiteMask);
        AscendC::Reg::Select<uint16_t>(halfScale, halfScale, zeroReg, zeroMask);
        AscendC::Reg::Select<uint16_t>(halfScale, specialReg, halfScale, specialMask);
        AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
            reciprocalAddr, halfScale, vlHalf, mask);
    }

    // ---- Vf implementations (static __simd_vf__ inline, defined in-class) ----
    template <bool FULL_BLOCK, bool EVEN_COUNT> static __simd_vf__ inline void MaxExpVf(MxMaxExpVfParams params) {
        constexpr uint16_t VL_FOR_16F = static_cast<uint16_t>(asc_get_vf_len() / sizeof(bfloat16_t));
        constexpr uint16_t ELEMENT_AFTER_REDUCE = static_cast<uint16_t>(asc_get_vf_len() / BLOCK_SIZE);
        __ubuf__ bfloat16_t *srcAddr = params.srcAddr;
        __ubuf__ uint16_t *maxExpAddr = params.maxExpAddr;
        const uint16_t loopCount = params.loopCount;
        // Track valid elements in the even/odd registers without deinterleaving masks.
        uint32_t remainingOdd = params.totalCount / INTERLEAVED_REG_FACTOR;
        uint32_t remainingEven = remainingOdd + params.totalCount % INTERLEAVED_REG_FACTOR;
        AscendC::Reg::RegTensor<bfloat16_t> value0;
        AscendC::Reg::RegTensor<bfloat16_t> value1;
        AscendC::Reg::RegTensor<uint16_t> exp0;
        AscendC::Reg::RegTensor<uint16_t> exp1;
        AscendC::Reg::RegTensor<uint16_t> maskValue;
        AscendC::Reg::RegTensor<uint16_t> maxValue;
        AscendC::Reg::RegTensor<uint16_t> groupMaxValue;
        AscendC::Reg::MaskReg maskEven = AscendC::Reg::CreateMask<bfloat16_t>();
        AscendC::Reg::MaskReg maskOdd = AscendC::Reg::CreateMask<bfloat16_t>();
        AscendC::Reg::UnalignRegForStore unalign;
        AscendC::Reg::Duplicate(maskValue, MAX_EXP_FOR_BF16);
        for (uint16_t i = 0; i < loopCount; ++i) {
            if constexpr (!FULL_BLOCK) {
                maskEven = AscendC::Reg::UpdateMask<bfloat16_t>(remainingEven);
                if constexpr (EVEN_COUNT) {
                    maskOdd = maskEven;
                } else {
                    maskOdd = AscendC::Reg::UpdateMask<bfloat16_t>(remainingOdd);
                }
            }
            AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(value0, value1, srcAddr, VL_FOR_16F * INTERLEAVED_REG_FACTOR);
            AscendC::Reg::And(exp0, reinterpret_cast<AscendC::Reg::RegTensor<uint16_t> &>(value0), maskValue, maskEven);
            AscendC::Reg::And(exp1, reinterpret_cast<AscendC::Reg::RegTensor<uint16_t> &>(value1), maskValue, maskOdd);
            AscendC::Reg::Max(maxValue, exp0, exp1, maskEven);
            AscendC::Reg::ReduceMaxWithDataBlock(groupMaxValue, maxValue, maskEven);
            AscendC::Reg::StoreUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                maxExpAddr, groupMaxValue, unalign, ELEMENT_AFTER_REDUCE);
        }
        AscendC::Reg::StoreUnAlignPost(maxExpAddr, unalign, 0);
    }

    template <bool FULL_BLOCK> static __simd_vf__ inline void ScaleOcpVf(MxScaleVfParams params) {
        constexpr uint16_t VL_FOR_16F = static_cast<uint16_t>(asc_get_vf_len() / sizeof(bfloat16_t));
        AscendC::Reg::RegTensor<uint16_t> expMask;
        AscendC::Reg::RegTensor<uint16_t> sharedExp;
        AscendC::Reg::RegTensor<uint16_t> scaleValue;
        AscendC::Reg::RegTensor<uint16_t> scaleBias;
        AscendC::Reg::RegTensor<uint16_t> halfScale;
        AscendC::Reg::RegTensor<uint16_t> fp8Nan;
        AscendC::Reg::RegTensor<uint16_t> maxValue;
        AscendC::Reg::RegTensor<uint16_t> maxExpValue;
        AscendC::Reg::RegTensor<uint16_t> zero;
        AscendC::Reg::RegTensor<uint16_t> nan;
        AscendC::Reg::RegTensor<uint16_t> special;
        AscendC::Reg::MaskReg infNanMask;
        AscendC::Reg::MaskReg zeroMask;
        auto mask = AscendC::Reg::CreateMask<uint16_t>();
        AscendC::Reg::Duplicate(expMask, MAX_EXP_FOR_BF16);
        AscendC::Reg::Duplicate(maxExpValue, params.fpEmax);
        AscendC::Reg::Duplicate(scaleBias, BF16_EXP_BIAS);
        AscendC::Reg::Duplicate(fp8Nan, MAX_EXP_FOR_FP8);
        AscendC::Reg::Duplicate(zero, 0);
        AscendC::Reg::Duplicate(nan, NAN_CUSTOMIZATION);
        AscendC::Reg::Duplicate(special, SPECIAL_EXP_THRESHOLD);
        uint32_t remainingScale = params.totalScale;
        for (uint16_t i = 0; i < params.loopCount; ++i) {
            if constexpr (!FULL_BLOCK) {
                mask = AscendC::Reg::UpdateMask<uint16_t>(remainingScale);
            }
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                maxValue, params.maxExpAddr, VL_FOR_16F);
            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::NE>(infNanMask, maxValue, expMask, mask);
            AscendC::Reg::Max(maxValue, maxValue, maxExpValue, mask);
            AscendC::Reg::Sub(sharedExp, maxValue, maxExpValue, mask);
            AscendC::Reg::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, mask);
            AscendC::Reg::Select<uint16_t>(scaleValue, scaleValue, fp8Nan, infNanMask);
            AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::StoreDist::DIST_PACK_B16>(
                params.yScaleAddr, scaleValue, VL_FOR_16F / HALF_REG_FACTOR, mask);

            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::NE>(zeroMask, sharedExp, zero, mask);
            ScaleReciprocalTailCallee(sharedExp, halfScale, scaleBias, nan, zero, special, infNanMask, zeroMask, mask,
                params.reciprocalAddr, VL_FOR_16F);
        }
    }

    template <bool FULL_BLOCK> static __simd_vf__ inline void QuantizeFp8Vf(MxQuantizeVfParams params) {
        constexpr uint16_t VL_FOR_16F = static_cast<uint16_t>(asc_get_vf_len() / sizeof(bfloat16_t));
        constexpr uint16_t ELEMENT_AFTER_REDUCE = static_cast<uint16_t>(asc_get_vf_len() / BLOCK_SIZE);
        uint32_t remainingOdd = params.totalCount / INTERLEAVED_REG_FACTOR;
        uint32_t remainingEven = remainingOdd + params.totalCount % INTERLEAVED_REG_FACTOR;
        uint32_t remainingOutput = params.totalCount;
        auto fullB16 = AscendC::Reg::CreateMask<bfloat16_t>();
        auto fullB32 = AscendC::Reg::CreateMask<float>();
        auto fullB8 = AscendC::Reg::CreateMask<uint8_t>();
        AscendC::Reg::MaskReg maskEven = fullB16, maskOdd = fullB16;
        auto outputMask = fullB8;
        AscendC::Reg::RegTensor<uint16_t> scale;
        AscendC::Reg::RegTensor<bfloat16_t> value0, value1;
        AscendC::Reg::RegTensor<float> fp32Value00, fp32Value01, fp32Value10, fp32Value11;
        AscendC::Reg::RegTensor<DataTypeOut> fp8Value00, fp8Value01, fp8Value10, fp8Value11;
        static constexpr AscendC::Reg::CastTrait CT_FP8_ONE = {AscendC::Reg::RegLayout::ONE, AscendC::Reg::SatMode::SAT,
            AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        static constexpr AscendC::Reg::CastTrait CT_FP8_TWO = {AscendC::Reg::RegLayout::TWO, AscendC::Reg::SatMode::SAT,
            AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        static constexpr AscendC::Reg::CastTrait CT_FP8_THREE = {AscendC::Reg::RegLayout::THREE,
            AscendC::Reg::SatMode::SAT, AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        for (uint16_t i = 0; i < params.loopCount; ++i) {
            if constexpr (!FULL_BLOCK) {
                maskEven = AscendC::Reg::UpdateMask<bfloat16_t>(remainingEven);
                maskOdd = AscendC::Reg::UpdateMask<bfloat16_t>(remainingOdd);
                outputMask = AscendC::Reg::UpdateMask<uint8_t>(remainingOutput);
            }
            AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(
                value0, value1, params.srcAddr, VL_FOR_16F * INTERLEAVED_REG_FACTOR);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::LoadDist::DIST_E2B_B16>(scale, params.reciprocalAddr, ELEMENT_AFTER_REDUCE);
            AscendC::Reg::Mul(value0, value0, reinterpret_cast<AscendC::Reg::RegTensor<bfloat16_t> &>(scale), maskEven);
            AscendC::Reg::Mul(value1, value1, reinterpret_cast<AscendC::Reg::RegTensor<bfloat16_t> &>(scale), maskOdd);
            AscendC::Reg::Cast<float, bfloat16_t, CT_16F_TO_32F_ZERO>(fp32Value00, value0, fullB16);
            AscendC::Reg::Cast<float, bfloat16_t, CT_16F_TO_32F_ONE>(fp32Value01, value0, fullB16);
            AscendC::Reg::Cast<float, bfloat16_t, CT_16F_TO_32F_ZERO>(fp32Value10, value1, fullB16);
            AscendC::Reg::Cast<float, bfloat16_t, CT_16F_TO_32F_ONE>(fp32Value11, value1, fullB16);
            // Each conversion fills one byte of each four-byte lane; other bytes are zero.
            AscendC::Reg::Cast<DataTypeOut, float, CT_32F_TO_FP8_SAT>(fp8Value00, fp32Value00, fullB32);
            AscendC::Reg::Cast<DataTypeOut, float, CT_FP8_ONE>(fp8Value10, fp32Value10, fullB32);
            AscendC::Reg::Cast<DataTypeOut, float, CT_FP8_TWO>(fp8Value01, fp32Value01, fullB32);
            AscendC::Reg::Cast<DataTypeOut, float, CT_FP8_THREE>(fp8Value11, fp32Value11, fullB32);
            auto &out0 = reinterpret_cast<AscendC::Reg::RegTensor<uint8_t> &>(fp8Value00);
            auto &out1 = reinterpret_cast<AscendC::Reg::RegTensor<uint8_t> &>(fp8Value10);
            auto &out2 = reinterpret_cast<AscendC::Reg::RegTensor<uint8_t> &>(fp8Value01);
            auto &out3 = reinterpret_cast<AscendC::Reg::RegTensor<uint8_t> &>(fp8Value11);
            AscendC::Reg::Add(out0, out0, out2, fullB8);
            AscendC::Reg::Add(out1, out1, out3, fullB8);
            AscendC::Reg::Add(out0, out0, out1, fullB8);
            AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::StoreDist::DIST_NORM_B8>(params.yAddr,
                reinterpret_cast<AscendC::Reg::RegTensor<int8_t> &>(out0), VL_FOR_16F * INTERLEAVED_REG_FACTOR,
                outputMask);
        }
    }

    static __simd_vf__ inline void QuantizeFp4Vf(MxQuantizeVfParams params) {
        constexpr uint16_t VL_FOR_16F = static_cast<uint16_t>(asc_get_vf_len() / sizeof(bfloat16_t));
        constexpr uint16_t ELEMENT_AFTER_REDUCE = static_cast<uint16_t>(asc_get_vf_len() / BLOCK_SIZE);
        uint32_t remainingData = params.totalCount;
        AscendC::Reg::MaskReg mask0;
        AscendC::Reg::MaskReg mask1;
        // Invalid lanes are discarded by the cast/store masks; multiplication is elementwise.
        auto fullB16 = AscendC::Reg::CreateMask<bfloat16_t>();
        AscendC::Reg::RegTensor<uint16_t> scale;
        AscendC::Reg::RegTensor<bfloat16_t> value0;
        AscendC::Reg::RegTensor<bfloat16_t> value1;
        AscendC::Reg::RegTensor<DataTypeOut> fp4Value0;
        AscendC::Reg::RegTensor<DataTypeOut> fp4Value1;
        static constexpr AscendC::Reg::CastTrait CAST_FP4 = {AscendC::Reg::RegLayout::ZERO,
            AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

        for (uint16_t i = 0; i < params.loopCount; ++i) {
            mask0 = AscendC::Reg::UpdateMask<bfloat16_t>(remainingData);
            mask1 = AscendC::Reg::UpdateMask<bfloat16_t>(remainingData);
            AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(
                value0, value1, params.srcAddr, VL_FOR_16F * INTERLEAVED_REG_FACTOR);
            AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::LoadDist::DIST_E2B_B16>(scale, params.reciprocalAddr, ELEMENT_AFTER_REDUCE);
            AscendC::Reg::Mul(value0, value0, reinterpret_cast<AscendC::Reg::RegTensor<bfloat16_t> &>(scale), fullB16);
            AscendC::Reg::Mul(value1, value1, reinterpret_cast<AscendC::Reg::RegTensor<bfloat16_t> &>(scale), fullB16);
            AscendC::Reg::Interleave(value0, value1, value0, value1);
            AscendC::Reg::Cast<DataTypeOut, bfloat16_t, CAST_FP4>(fp4Value0, value0, mask0);
            AscendC::Reg::Cast<DataTypeOut, bfloat16_t, CAST_FP4>(fp4Value1, value1, mask1);
            AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::StoreDist::DIST_PACK4_B32>(params.yAddr,
                reinterpret_cast<AscendC::Reg::RegTensor<int8_t> &>(fp4Value0), OUT_ELE_NUM_ONE_BLK, mask0);
            AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                AscendC::Reg::StoreDist::DIST_PACK4_B32>(params.yAddr,
                reinterpret_cast<AscendC::Reg::RegTensor<int8_t> &>(fp4Value1), OUT_ELE_NUM_ONE_BLK, mask1);
        }
    }

    static __simd_vf__ inline void TransScaleVf(MxTransScaleVfParams params) {
        for (uint16_t row = 0; row < params.mSize; ++row) {
            uint32_t elementCount = params.scaleBlockN;
            AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<int8_t>(elementCount);
            AscendC::Reg::RegTensor<int8_t> value;
            AscendC::Reg::UnalignRegForLoad unalign;
            __ubuf__ int8_t *rowSource = params.srcAddr + row * params.scaleBlockN;
            AscendC::Reg::LoadUnAlignPre(unalign, rowSource);
            AscendC::Reg::LoadUnAlign(value, unalign, rowSource);
            __ubuf__ int8_t *rowDestination = params.dstAddr + row * AscendC::ONE_BLK_SIZE;
            AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(rowDestination, value, mask);
        }
    }

    static __simd_vf__ inline void TransFp4OutVf(MxTransFp4OutVfParams params) {
        for (uint16_t mIdx = 0; mIdx < params.mSize; ++mIdx) {
            uint32_t elemNum = params.copyCount;
            AscendC::Reg::MaskReg maskOutN = AscendC::Reg::UpdateMask<int8_t>(elemNum);
            AscendC::Reg::RegTensor<int8_t> vreg0;
            AscendC::Reg::UnalignRegForLoad u0;
            __ubuf__ int8_t *srcUb = params.srcAddr + mIdx * params.srcRowStride;
            AscendC::Reg::LoadUnAlignPre(u0, srcUb);
            AscendC::Reg::LoadUnAlign(vreg0, u0, srcUb);
            __ubuf__ int8_t *dstUb = params.dstAddr + mIdx * params.dstRowStride;
            AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(dstUb, vreg0, maskOutN);
        }
    }
};

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_> class BlockEpilogueRotateQuant {
  public:
    using DataTypeIn = DataTypeIn_;
    using DataTypeOut = DataTypeOut_;
    using DataTypeScale = DataTypeScale_;

    static_assert(AscendC::IsSameType<DataTypeIn, bfloat16_t>::value,
        "BlockEpilogueRotateQuant requires BF16 input from Fixpipe.");
    static_assert(
        sizeof(DataTypeScale) == sizeof(int8_t), "BlockEpilogueRotateQuant requires one-byte MX scale storage.");

    static_assert(
        AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value || AscendC::IsSameType<DataTypeOut, fp8_e4m3fn_t>::value,
        "Expected FP4-E2M1 or FP8-E4M3 output.");

    using BlockShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Te::Coord<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;

    struct Params {
        GM_ADDR outGmAddr{nullptr};
        GM_ADDR scaleGmAddr{nullptr};
        AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t> problemShape{};
    };

    __aicore__ inline BlockEpilogueRotateQuant() {}

    __aicore__ inline void Init(Params const &params);

    __aicore__ static inline bool CanDoubleBufferOutputs(uint32_t rows, uint32_t columns) {
        return rows <= MAX_K128_ROWS && static_cast<uint64_t>(rows) * columns <= MN_SIZE &&
            SCALE_BLOCK_PONG_OFFSET + K128_SCALE_BLOCK_BYTES <= AscendC::TOTAL_UB_SIZE;
    }

    __aicore__ static inline bool CanDoubleBufferInputs(uint32_t rows, uint32_t columns) {
        return rows <= MAX_K128_ROWS && static_cast<uint64_t>(rows) * columns <= MN_SIZE &&
            X_PONG_OFFSET + MN_SIZE * sizeof(bfloat16_t) <= AscendC::TOTAL_UB_SIZE;
    }

    __aicore__ static inline uint32_t InputOffset(uint16_t slot) { return slot == 0 ? X_UB_OFFSET : X_PONG_OFFSET; }

    // The paired path keeps one shared BF16 conversion tile at X_UB_OFFSET.
    // Its FP32 Fixpipe destinations start beyond both output slots and vector scratch.
    __aicore__ static inline uint32_t PairInputOffset(uint16_t slot) {
        return X_PONG_OFFSET + slot * MN_SIZE * sizeof(float);
    }

    template <bool paired = false>
    __aicore__ inline void ProcessTile(const BlockShape &blockShape, const BlockCoord &blockCoord,
        bool releaseBeforeWriteback, uint16_t inputFreeFlag, uint32_t inputOffset, uint16_t outputSlot);

    __aicore__ inline void ProcessPanelPair(const BlockCoord &blockCoord, uint16_t pairColumn, bool lastPair,
        bool reuseInput, uint16_t inputFreeFlag, uint32_t inputOffset);

    static constexpr uint16_t RING_GROUPS = 2;
    static constexpr bool RING_FP4 = AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value;
    static constexpr uint32_t RING_TILE_ROW_BYTES = RING_FP4 ? 64 : 128;
    static constexpr uint32_t RING_TILE_BYTES = 128 * RING_TILE_ROW_BYTES;
    static constexpr uint32_t RING_ROW_BYTES = 4 * RING_TILE_ROW_BYTES;
    // FP8 needs twice the output bytes per row; halve the rows to retain two UB groups.
    static constexpr uint16_t RING_ROWS = RING_FP4 ? 256 : 128;
    static constexpr uint32_t INPUT_SLOT_BYTES = 128 * 128 * sizeof(bfloat16_t);
    static constexpr uint32_t PAIR_Y = 2 * INPUT_SLOT_BYTES;
    static constexpr uint32_t PAIR_SCALE = PAIR_Y + 2 * RING_TILE_BYTES;
    static constexpr uint32_t PAIR_SCRATCH = PAIR_SCALE + 2 * 512;
    static constexpr uint32_t RING_Y = PAIR_SCRATCH + 3 * 1024;
    static constexpr uint32_t RING_SCALE = RING_Y + RING_GROUPS * RING_ROWS * RING_ROW_BYTES;
    static constexpr uint32_t RING_END = RING_SCALE + RING_GROUPS * RING_ROWS * 32;
    static_assert(RING_END <= 248 * 1024);

  private:
    static __simd_vf__ inline void CastPairInputVf(__ubuf__ bfloat16_t *dst, __ubuf__ float *src, uint32_t count) {
        using namespace AscendC::Reg;
        // LocalTensor Cast uses SAT on DAV-3510. Preserve Inf/NaN, as BF16 Fixpipe does.
        static constexpr CastTrait trait = {
            RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        constexpr uint16_t elements = AscendC::GetVecLen() / sizeof(float);
        const uint16_t repeats = (count + elements - 1) / elements;
        RegTensor<float> raw;
        RegTensor<bfloat16_t> bf16;
        for (uint16_t i = 0; i < repeats; ++i) {
            auto mask = UpdateMask<float>(count);
            LoadAlign(raw, src + i * elements);
            Cast<bfloat16_t, float, trait>(bf16, raw, mask);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + i * elements, bf16, mask);
        }
    }

    uint16_t ringGroup_ = 0;
    uint16_t ringRows_ = 0;
    uint64_t ringGm_ = 0;

    static __simd_vf__ inline void Pack128(
        __ubuf__ int8_t *y, __ubuf__ int8_t *scales, __ubuf__ int8_t *yDst, __ubuf__ int8_t *scaleDst) {
        using namespace AscendC::Reg;
        uint32_t count = RING_TILE_ROW_BYTES;
        auto mask = UpdateMask<int8_t>(count);
        for (uint16_t row = 0; row < 128; ++row) {
            RegTensor<int8_t> left, right;
            LoadAlign(left, y + row * RING_TILE_ROW_BYTES);
            LoadAlign(right, y + (row + 128) * RING_TILE_ROW_BYTES);
            StoreAlign(yDst + row * RING_ROW_BYTES, left, mask);
            StoreAlign(yDst + row * RING_ROW_BYTES + RING_TILE_ROW_BYTES, right, mask);
            auto *lo = scales + row * 4;
            auto *hi = lo + 512;
            auto *dst = scaleDst + row * 32;
            UnalignReg a, b, c;
            LoadUnAlignPre(a, lo);
            LoadUnAlign(left, a, lo);
            LoadUnAlignPre(b, hi);
            LoadUnAlign(right, b, hi);
            StoreUnAlign<int8_t, PostLiteral::POST_MODE_UPDATE>(dst, left, c, 4);
            StoreUnAlign<int8_t, PostLiteral::POST_MODE_UPDATE>(dst, right, c, 4);
            StoreUnAlignPost<int8_t, PostLiteral::POST_MODE_UPDATE>(dst, c, 0);
        }
    }

  public:
    __aicore__ inline void RingQuant(uint16_t lane, uint16_t freeFlag, bool reuse) {
        ComputeMxQuant(
            16384, lane * INPUT_SLOT_BYTES, PAIR_Y + lane * RING_TILE_BYTES, PAIR_SCALE + lane * 512, PAIR_SCRATCH);
        if (reuse) {
            AscendC::CrossCoreSetFlag<4, PIPE_V>(freeFlag);
        }
    }
    __aicore__ inline void RingPack(uint64_t gm, uint16_t pairColumn, uint16_t issuePair, bool lastRow) {
        const uint32_t yBase = RING_Y + ringGroup_ * RING_ROWS * RING_ROW_BYTES;
        const uint32_t sBase = RING_SCALE + ringGroup_ * RING_ROWS * 32;
        if (issuePair == 0 && ringRows_ == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ringGroup_);
            ringGm_ = gm;
        }
        AscendC::PipeBarrier<PIPE_V>();
        asc_vf_call<Pack128>(reinterpret_cast<__ubuf__ int8_t *>(PAIR_Y),
            reinterpret_cast<__ubuf__ int8_t *>(PAIR_SCALE),
            reinterpret_cast<__ubuf__ int8_t *>(yBase + ringRows_ * RING_ROW_BYTES + pairColumn * RING_TILE_ROW_BYTES),
            reinterpret_cast<__ubuf__ int8_t *>(sBase + ringRows_ * 32 + pairColumn * 4));
        AscendC::PipeBarrier<PIPE_V>();
        if (issuePair == 1) {
            ringRows_ += 128;
            if (ringRows_ == RING_ROWS || lastRow) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ringGroup_);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ringGroup_);
                CopyOutputFromUbToGm(ringGm_, ringRows_, 512, shape_.n, yBase);
                CopyScaleFromUbToGm(ringGm_ / 32, sBase, ringRows_, 16, shape_.n / 32, 32);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ringGroup_);
                ringGroup_ = (ringGroup_ + 1) % RING_GROUPS;
                ringRows_ = 0;
            }
        }
    }

  private:
    static constexpr int32_t GROUP_SIZE = 32;
    static constexpr int32_t MN_SIZE = 16 * 1024;
    static constexpr int32_t EMAX_SIZE = 512;
    // Slot zero keeps the original UB layout. The extra K=128 slots follow all shared scratch.
    static constexpr uint32_t X_UB_OFFSET = 0;
    static constexpr uint32_t Y_UB_OFFSET = X_UB_OFFSET + MN_SIZE * sizeof(bfloat16_t);
    static constexpr uint32_t LIMIT_UB_OFFSET = Y_UB_OFFSET + MN_SIZE * sizeof(int8_t);
    static constexpr uint32_t MAX_EXP_UB_OFFSET = LIMIT_UB_OFFSET + EMAX_SIZE * sizeof(bfloat16_t);
    static constexpr uint32_t RECIPROCAL_UB_OFFSET = MAX_EXP_UB_OFFSET + EMAX_SIZE * sizeof(uint16_t);
    static constexpr uint32_t SCALE_UB_OFFSET = RECIPROCAL_UB_OFFSET + EMAX_SIZE * sizeof(uint16_t);
    static constexpr uint32_t SCALE_BLOCK_UB_OFFSET = SCALE_UB_OFFSET + EMAX_SIZE * sizeof(int8_t);

    static constexpr uint32_t SCALE_STORE_STRIDE = 32;
    static constexpr uint32_t MAX_K128_ROWS = MN_SIZE / 128;
    static constexpr uint32_t K128_SCALE_BLOCK_BYTES = MAX_K128_ROWS * SCALE_STORE_STRIDE;
    // Reserve the same full Y tensor extent as slot zero. Both slots reuse the vector-only scratch.
    static constexpr uint32_t Y_PONG_OFFSET = SCALE_BLOCK_UB_OFFSET + K128_SCALE_BLOCK_BYTES;
    static constexpr uint32_t SCALE_BLOCK_PONG_OFFSET = Y_PONG_OFFSET + MN_SIZE * sizeof(int8_t);
    static constexpr uint32_t X_PONG_OFFSET = SCALE_BLOCK_PONG_OFFSET + K128_SCALE_BLOCK_BYTES;

    static constexpr uint16_t PANEL_ROWS = 64; // One AIV's half of the 128-row Fixpipe tile.
    static constexpr uint16_t PANEL_COLUMNS = 512;
    static constexpr uint16_t PAIR_COLUMNS = PANEL_COLUMNS / 2;
    static constexpr uint16_t PAIR_Y_BYTES = PAIR_COLUMNS / 2;
    static constexpr uint16_t PAIR_SCALE_BYTES = PAIR_COLUMNS / GROUP_SIZE;
    static_assert(2 * PANEL_ROWS * PAIR_Y_BYTES <= LIMIT_UB_OFFSET - Y_UB_OFFSET);
    static_assert(2 * PANEL_ROWS * PAIR_SCALE_BYTES <= K128_SCALE_BLOCK_BYTES);
    static_assert(PANEL_ROWS * SCALE_STORE_STRIDE <= K128_SCALE_BLOCK_BYTES);

    __aicore__ inline void InitGlobalBuffer(Params const &params);
    __aicore__ inline void InitProblemShape(const ProblemShape &problemShape);
    __aicore__ inline auto MakeByteLayout(int64_t rows, int64_t columns, int64_t rowPitch) {
        auto shape = AscendC::Te::MakeShape(
            AscendC::Te::MakeShape(AscendC::Te::_1{}, rows), AscendC::Te::MakeShape(AscendC::Te::_1{}, columns));
        auto stride = AscendC::Te::MakeStride(AscendC::Te::MakeStride(AscendC::Te::_0{}, rowPitch),
            AscendC::Te::MakeStride(AscendC::Te::_0{}, AscendC::Te::_1{}));
        return AscendC::Te::MakePatternLayout<AscendC::Te::NDExtLayoutPtn, AscendC::Te::LayoutTraitDefault<int8_t>>(
            shape, stride);
    }

    __aicore__ inline void CopyUbToGm(__gm__ int8_t *dst, uint32_t srcUbOffset, uint16_t rows, uint32_t columns,
        uint32_t srcRowPitch, uint32_t dstRowPitch);
    __aicore__ inline void CopyOutputFromUbToGm(uint64_t offset, uint16_t blockCount, uint32_t dataSize,
        uint32_t dstStride, uint32_t srcUbOffset = Y_UB_OFFSET);
    __aicore__ inline void CopyScaleFromUbToGm(uint64_t offset, uint32_t srcUbOffset, uint16_t blockCount,
        uint32_t dataSize, uint32_t dstStride, uint32_t srcStride);
    __aicore__ inline void CopyPadScaleFromUbToGm(
        uint64_t offset, uint32_t nKRatio, uint32_t nkIdx, uint16_t firstNum, uint16_t rowLoopNum, uint16_t lastNum);

    __aicore__ inline void CastPairInput(uint32_t inputOffset, uint32_t count);
    __aicore__ inline void ComputeMxQuant(uint32_t totalDataInUB, uint32_t inputOffset, uint32_t yUbOffset,
        uint32_t scaleUbOffset = SCALE_UB_OFFSET, uint32_t scratch = LIMIT_UB_OFFSET);
    static __simd_vf__ inline void PackPanelVf(
        __ubuf__ int8_t *y, __ubuf__ int8_t *scales, __ubuf__ int8_t *panelY, __ubuf__ int8_t *panelScale);
    __aicore__ inline void ClearScaleBlock(uint32_t blkM, uint32_t scaleBlockOffset = SCALE_BLOCK_UB_OFFSET);
    static __simd_vf__ inline void ClearScaleBlockVf(__ubuf__ int8_t *dst, uint32_t count, uint16_t repeats) {
        AscendC::Reg::RegTensor<int8_t> zeros;
        auto fullMask = AscendC::Reg::CreateMask<int8_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::Duplicate<int8_t, AscendC::Reg::MaskMergeMode::ZEROING>(zeros, int8_t{0}, fullMask);
        for (uint16_t i = 0; i < repeats; ++i) {
            auto mask = AscendC::Reg::UpdateMask<int8_t>(count);
            AscendC::Reg::StoreAlign<int8_t>(dst + static_cast<uint32_t>(i) * AscendC::VECTOR_REG_WIDTH, zeros, mask);
        }
    }
    __aicore__ inline void ComputeTransLayout(uint16_t mSize, uint16_t scaleBlockN, uint32_t scaleBlockOffset);
    __aicore__ inline void TransFp4Output(uint16_t mSize, uint16_t kSize, uint32_t srcOffset, uint32_t dstOffset);
    __aicore__ inline void PadScale(
        uint32_t nKRatio, uint32_t blkM, uint16_t firstNum, uint16_t rowLoopNum, uint16_t lastNum);

    static __simd_vf__ inline void PadScaleVf(__ubuf__ int8_t *scaleAddr, __ubuf__ int8_t *scaleBlkAddr,
        uint32_t nKRatio, uint16_t firstNum, uint16_t lastNum, uint16_t rowLoopNum);
    static __simd_callee__ inline void DataCopyByCount(
        __ubuf__ int8_t *dstAddr, __ubuf__ int8_t *srcAddr, uint32_t count);

    // ---- Shape ----
    struct RotateQuantShapeInfo {
        int64_t m;
        int64_t n;
        int64_t b;
    };

    RotateQuantShapeInfo shape_;

    // ---- GM ----
    __gm__ int8_t *cGlobal_{nullptr};
    __gm__ int8_t *scaleGlobal_{nullptr};
};

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::Init(Params const &params) {
    // 饱和模式由单指令设置生效
    InitGlobalBuffer(params);
    InitProblemShape(params.problemShape);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
template <bool paired>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::ProcessTile(
    const BlockShape &blockShape, const BlockCoord &blockCoord, bool releaseBeforeWriteback, uint16_t inputFreeFlag,
    uint32_t inputOffset, uint16_t outputSlot) {
    const int64_t blkM = AscendC::Te::Get<MNK_M>(blockShape) / (paired ? 2 : 1);
    const int64_t groupWidth = AscendC::Te::Get<MNK_K>(blockShape);
    const int64_t k = (paired ? 2 : 1) * groupWidth;
    const uint64_t firstRow = AscendC::Te::Get<MNK_M>(blockCoord) + (paired ? AscendC::GetSubBlockIdx() * blkM : 0);
    const uint64_t offset = firstRow * shape_.b + AscendC::Te::Get<MNK_B>(blockCoord);
    uint32_t mnSize = blkM * k;
    uint64_t yOffset = offset * static_cast<uint64_t>(groupWidth);
    const uint32_t yUbOffset = outputSlot == 0 ? Y_UB_OFFSET : Y_PONG_OFFSET;
    uint32_t writebackOffset = yUbOffset;
    const uint32_t scaleBlockOffset = outputSlot == 0 ? SCALE_BLOCK_UB_OFFSET : SCALE_BLOCK_PONG_OFFSET;
    if constexpr (paired) {
        CastPairInput(inputOffset, mnSize);
        inputOffset = X_UB_OFFSET;
    }
    ComputeMxQuant(mnSize, inputOffset, yUbOffset);

    uint32_t nScaleSize = CeilDiv<int64_t>(shape_.n, GROUP_SIZE);
    uint32_t isOdd = nScaleSize & 1;
    nScaleSize += isOdd;
    if (shape_.b > 1) {
        uint64_t mIdx = offset / shape_.b;
        uint64_t bIdx = offset % shape_.b;
        uint64_t scaleOffset = mIdx * nScaleSize + CeilDiv<uint64_t>(bIdx * groupWidth, GROUP_SIZE);
        uint16_t scaleBlockN = CeilDiv<int64_t>(k, GROUP_SIZE);
        uint16_t dataSize = scaleBlockN + ((bIdx == shape_.b - 1) ? isOdd : 0);

        // CopyScaleFromUbToGm 按行距 SCALE_STORE_STRIDE(32B) 读取, 清零必须覆盖每行完整行距,
        // 否则最后一个 bIdx 的 pad 字节(行 m 的 m*32+1 处)读到未初始化 UB, 污染 scale 输出
        ClearScaleBlock(blkM, scaleBlockOffset);
        ComputeTransLayout(blkM, scaleBlockN, scaleBlockOffset);
        if constexpr (AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value) {
            // A packed K=32 row occupies only 16 bytes. Give MTE3 a 32-byte UB row pitch.
            if (k < 64 && blkM > 1) {
                AscendC::PipeBarrier<PIPE_V>();
                // A <=128-row K=32 tile uses <=2 KiB packed / 4 KiB padded.
                // Keep padding in the upper 8 KiB of this 16 KiB output slot,
                // so MTE3 no longer reads X and Fixpipe may safely reuse it.
                writebackOffset = blkM <= MAX_K128_ROWS ? yUbOffset + MN_SIZE / 2 : X_UB_OFFSET;
                TransFp4Output(blkM, k, yUbOffset, writebackOffset);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputSlot);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputSlot);
        if (releaseBeforeWriteback) {
            // Both GM stores read output slots; Fixpipe may now reuse X.
            AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(inputFreeFlag);
        }
        CopyOutputFromUbToGm(yOffset, blkM, k, shape_.n, writebackOffset);
        CopyScaleFromUbToGm(scaleOffset, scaleBlockOffset, blkM, dataSize, nScaleSize, SCALE_STORE_STRIDE);
    } else if (isOdd == 1) {
        uint32_t nKRatio = shape_.n / k;
        uint64_t mIdx = offset / nKRatio;
        uint32_t nkIdx = offset % nKRatio;
        uint64_t scaleOffset = mIdx * nScaleSize + nkIdx;
        ClearScaleBlock(blkM);
        const uint16_t firstNum = (nKRatio - nkIdx <= blkM) ? nKRatio - nkIdx : blkM;
        const uint16_t rowLoopNum = (firstNum < blkM) ? (blkM - firstNum) / nKRatio : 0;
        const uint16_t lastNum = (firstNum < blkM) ? (blkM - firstNum) % nKRatio : 0;
        PadScale(nKRatio, blkM, firstNum, rowLoopNum, lastNum);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        CopyOutputFromUbToGm(yOffset, 1, mnSize, 0);
        CopyPadScaleFromUbToGm(scaleOffset, nKRatio, nkIdx, firstNum, rowLoopNum, lastNum);
    } else {
        uint64_t scaleOffset = offset * CeilDiv<int64_t>(k, GROUP_SIZE);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        CopyOutputFromUbToGm(yOffset, 1, mnSize, 0);
        uint32_t scaleSize = CeilDiv<uint32_t>(mnSize, GROUP_SIZE);
        CopyScaleFromUbToGm(scaleOffset, SCALE_UB_OFFSET, 1, scaleSize, 0, scaleSize);
    }

    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputSlot);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::CastPairInput(
    uint32_t inputOffset, uint32_t count) {
    asc_vf_call<CastPairInputVf>(
        reinterpret_cast<__ubuf__ bfloat16_t *>(X_UB_OFFSET), reinterpret_cast<__ubuf__ float *>(inputOffset), count);
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::ProcessPanelPair(
    const BlockCoord &blockCoord, uint16_t pairColumn, bool lastPair, bool reuseInput, uint16_t inputFreeFlag,
    uint32_t inputOffset) {
    CastPairInput(inputOffset, PANEL_ROWS * PAIR_COLUMNS);
    if (reuseInput) {
        AscendC::CrossCoreSetFlag<4, PIPE_V>(inputFreeFlag);
    }
    // pairColumn is the physical group (0 or 2), independent of issue order.
    const uint16_t half = pairColumn / 2;
    ComputeMxQuant(PANEL_ROWS * PAIR_COLUMNS, X_UB_OFFSET, Y_UB_OFFSET + half * PANEL_ROWS * PAIR_Y_BYTES,
        SCALE_BLOCK_UB_OFFSET + half * PANEL_ROWS * PAIR_SCALE_BYTES);
    if (!lastPair) {
        return;
    }
    // Only the final packed panel is shared with MTE3. Both quantizations can overlap its previous store.
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<PackPanelVf>(reinterpret_cast<__ubuf__ int8_t *>(Y_UB_OFFSET),
        reinterpret_cast<__ubuf__ int8_t *>(SCALE_BLOCK_UB_OFFSET), reinterpret_cast<__ubuf__ int8_t *>(Y_PONG_OFFSET),
        reinterpret_cast<__ubuf__ int8_t *>(SCALE_BLOCK_PONG_OFFSET));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    const uint64_t row = AscendC::Te::Get<MNK_M>(blockCoord) + AscendC::GetSubBlockIdx() * PANEL_ROWS;
    const uint64_t group = AscendC::Te::Get<MNK_B>(blockCoord) - pairColumn;
    const uint64_t offset = row * shape_.n + group * (PANEL_COLUMNS / 4);
    CopyOutputFromUbToGm(offset, PANEL_ROWS, PANEL_COLUMNS, shape_.n, Y_PONG_OFFSET);
    CopyScaleFromUbToGm(offset / GROUP_SIZE, SCALE_BLOCK_PONG_OFFSET, PANEL_ROWS, PANEL_COLUMNS / GROUP_SIZE,
        shape_.n / GROUP_SIZE, SCALE_STORE_STRIDE);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__simd_vf__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::PackPanelVf(
    __ubuf__ int8_t *y, __ubuf__ int8_t *scales, __ubuf__ int8_t *panelY, __ubuf__ int8_t *panelScale) {
    using namespace AscendC::Reg;
    uint32_t count = PAIR_Y_BYTES;
    MaskReg yMask = UpdateMask<int8_t>(count);
    for (uint16_t row = 0; row < PANEL_ROWS; ++row) {
        RegTensor<int8_t> left, right;
        LoadAlign(left, y + row * PAIR_Y_BYTES);
        LoadAlign(right, y + (PANEL_ROWS + row) * PAIR_Y_BYTES);
        StoreAlign(panelY + row * 2 * PAIR_Y_BYTES, left, yMask);
        StoreAlign(panelY + (row * 2 + 1) * PAIR_Y_BYTES, right, yMask);

        auto *lo = scales + row * PAIR_SCALE_BYTES;
        auto *hi = lo + PANEL_ROWS * PAIR_SCALE_BYTES;
        auto *dst = panelScale + row * SCALE_STORE_STRIDE;
        UnalignReg loLoad, hiLoad, store;
        LoadUnAlignPre(loLoad, lo);
        LoadUnAlign(left, loLoad, lo);
        LoadUnAlignPre(hiLoad, hi);
        LoadUnAlign(right, hiLoad, hi);
        StoreUnAlign<int8_t, PostLiteral::POST_MODE_UPDATE>(dst, left, store, PAIR_SCALE_BYTES);
        StoreUnAlign<int8_t, PostLiteral::POST_MODE_UPDATE>(dst, right, store, PAIR_SCALE_BYTES);
        StoreUnAlignPost<int8_t, PostLiteral::POST_MODE_UPDATE>(dst, store, 0);
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::InitGlobalBuffer(
    Params const &params) {
    cGlobal_ = reinterpret_cast<__gm__ int8_t *>(params.outGmAddr);
    scaleGlobal_ = reinterpret_cast<__gm__ int8_t *>(params.scaleGmAddr);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::InitProblemShape(
    const ProblemShape &problemShape) {
    shape_.m = AscendC::Te::Get<MNK_M>(problemShape);
    shape_.n = AscendC::Te::Get<MNK_N>(problemShape);
    shape_.b = AscendC::Te::Get<MNK_B>(problemShape);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::CopyUbToGm(
    __gm__ int8_t *dst, uint32_t srcUbOffset, uint16_t rows, uint32_t columns, uint32_t srcRowPitch,
    uint32_t dstRowPitch) {
    auto ubLayout = MakeByteLayout(rows, columns, srcRowPitch);
    auto gmLayout = MakeByteLayout(rows, columns, dstRowPitch);
    auto src =
        AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::UB, int8_t>(srcUbOffset), ubLayout);
    auto output = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(dst), gmLayout);
    AscendC::Te::Copy(AscendC::Te::MakeCopy(AscendC::Te::CopyUB2GM{}), output, src);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::CopyOutputFromUbToGm(
    uint64_t offset, uint16_t blockCount, uint32_t dataSize, uint32_t dstStride, uint32_t srcUbOffset) {
    uint32_t srcStride = dataSize;
    if constexpr (AscendC::IsSameType<DataTypeOut, fp4x2_e2m1_t>::value) {
        offset >>= 1;
        dataSize >>= 1;
        dstStride >>= 1;
        srcStride = dataSize;
        if (blockCount > 1 && dataSize < SCALE_STORE_STRIDE) {
            srcStride = SCALE_STORE_STRIDE;
        }
    }
    CopyUbToGm(cGlobal_ + offset, srcUbOffset, blockCount, dataSize, srcStride, dstStride == 0 ? dataSize : dstStride);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::CopyScaleFromUbToGm(
    uint64_t offset, uint32_t srcUbOffset, uint16_t blockCount, uint32_t dataSize, uint32_t dstStride,
    uint32_t srcStride) {
    CopyUbToGm(
        scaleGlobal_ + offset, srcUbOffset, blockCount, dataSize, srcStride, dstStride == 0 ? dataSize : dstStride);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::CopyPadScaleFromUbToGm(
    uint64_t offset, uint32_t nKRatio, uint32_t nkIdx, uint16_t firstNum, uint16_t rowLoopNum, uint16_t lastNum) {
    uint32_t dataSize = firstNum + ((nkIdx + firstNum == nKRatio) ? 1 : 0);
    uint32_t srcOffset = SCALE_BLOCK_UB_OFFSET;
    CopyScaleFromUbToGm(offset, srcOffset, 1, dataSize, dataSize, dataSize);
    offset += dataSize;
    srcOffset += AlignUp<uint32_t>(firstNum + 1, SCALE_STORE_STRIDE);

    if (rowLoopNum > 0) {
        dataSize = nKRatio + 1;
        uint32_t srcStride = AlignUp<uint32_t>(dataSize, SCALE_STORE_STRIDE);
        CopyScaleFromUbToGm(offset, srcOffset, rowLoopNum, dataSize, dataSize, srcStride);
        offset += rowLoopNum * dataSize;
        srcOffset += rowLoopNum * srcStride;
    }

    if (lastNum > 0) {
        CopyScaleFromUbToGm(offset, srcOffset, 1, lastNum, lastNum, lastNum);
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::ComputeMxQuant(
    uint32_t totalDataInUB, uint32_t inputOffset, uint32_t yUbOffset, uint32_t scaleUbOffset, uint32_t scratch) {
    const uint32_t totalScale = CeilDiv<uint32_t>(totalDataInUB, GROUP_SIZE);
    auto *src = reinterpret_cast<__ubuf__ bfloat16_t *>(inputOffset);
    auto *output = reinterpret_cast<__ubuf__ int8_t *>(yUbOffset);
    auto *maxExp = reinterpret_cast<__ubuf__ uint16_t *>(scratch + MAX_EXP_UB_OFFSET - LIMIT_UB_OFFSET);
    auto *scale = reinterpret_cast<__ubuf__ uint16_t *>(scaleUbOffset);
    auto *reciprocal = reinterpret_cast<__ubuf__ uint16_t *>(scratch + RECIPROCAL_UB_OFFSET - LIMIT_UB_OFFSET);

    MxQuant<DataTypeOut> mx;
    mx.GroupMaxExp(src, maxExp, totalDataInUB);
    mx.GenScale(maxExp, scale, reciprocal, totalScale);
    mx.Quantize(src, reciprocal, output, totalDataInUB);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::ClearScaleBlock(
    uint32_t blkM, uint32_t scaleBlockOffset) {
    const uint32_t count = blkM * SCALE_STORE_STRIDE;
    if (count == 0) {
        return;
    }
    const auto repeats = static_cast<uint16_t>(CeilDiv<uint64_t>(count, AscendC::VECTOR_REG_WIDTH));
    asc_vf_call<ClearScaleBlockVf>(reinterpret_cast<__ubuf__ int8_t *>(scaleBlockOffset), count, repeats);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::ComputeTransLayout(
    uint16_t mSize, uint16_t scaleBlockN, uint32_t scaleBlockOffset) {
    // scale 布局: (M, scaleBlockN) -> (M, 32B 行块)，供 MTE 按行距 SCALE_STORE_STRIDE 搬运
    auto *src = reinterpret_cast<__ubuf__ int8_t *>(SCALE_UB_OFFSET);
    auto *dst = reinterpret_cast<__ubuf__ int8_t *>(scaleBlockOffset);
    MxQuant<DataTypeOut> mx;
    mx.TransScaleLayout(src, dst, mSize, scaleBlockN);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::TransFp4Output(
    uint16_t mSize, uint16_t kSize, uint32_t srcOffset, uint32_t dstOffset) {
    auto *src = reinterpret_cast<__ubuf__ int8_t *>(srcOffset);
    auto *dst = reinterpret_cast<__ubuf__ int8_t *>(dstOffset);
    MxQuant<DataTypeOut> mx;
    mx.TransFp4OutLayout(src, dst, mSize, kSize);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__aicore__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::PadScale(
    uint32_t nKRatio, uint32_t blkM, uint16_t firstNum, uint16_t rowLoopNum, uint16_t lastNum) {
    if ASCEND_IS_AIC {
        return;
    }
    auto srcLayout = MakeByteLayout(1, blkM, blkM);
    auto dstLayout = MakeByteLayout(1, blkM * SCALE_STORE_STRIDE, blkM * SCALE_STORE_STRIDE);
    auto src =
        AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::UB, int8_t>(SCALE_UB_OFFSET), srcLayout);
    auto dst = AscendC::Te::MakeTensor(
        AscendC::Te::MakeMemPtr<AscendC::Te::Location::UB, int8_t>(SCALE_BLOCK_UB_OFFSET), dstLayout);
    asc_vf_call<PadScaleVf>(reinterpret_cast<__ubuf__ int8_t *>(src.Data().Get()),
        reinterpret_cast<__ubuf__ int8_t *>(dst.Data().Get()), nKRatio, firstNum, lastNum, rowLoopNum);
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__simd_vf__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::PadScaleVf(
    __ubuf__ int8_t *scaleAddr, __ubuf__ int8_t *scaleBlkAddr, uint32_t nKRatio, uint16_t firstNum, uint16_t lastNum,
    uint16_t rowLoopNum) {
    // ClearScaleBlock provides the zero padding; each staged row starts at a 32-byte boundary.
    DataCopyByCount(scaleBlkAddr, scaleAddr, firstNum);
    scaleAddr += firstNum;
    scaleBlkAddr += (firstNum + SCALE_STORE_STRIDE) / SCALE_STORE_STRIDE * SCALE_STORE_STRIDE;

    for (uint16_t mIdx = 0; mIdx < rowLoopNum; ++mIdx) {
        DataCopyByCount(scaleBlkAddr, scaleAddr, nKRatio);
        scaleAddr += nKRatio;
        scaleBlkAddr += (nKRatio + SCALE_STORE_STRIDE) / SCALE_STORE_STRIDE * SCALE_STORE_STRIDE;
    }

    if (lastNum > 0) {
        DataCopyByCount(scaleBlkAddr, scaleAddr, lastNum);
    }
}

template <typename DataTypeIn_, typename DataTypeOut_, typename DataTypeScale_>
__simd_callee__ inline void BlockEpilogueRotateQuant<DataTypeIn_, DataTypeOut_, DataTypeScale_>::DataCopyByCount(
    __ubuf__ int8_t *dstAddr, __ubuf__ int8_t *srcAddr, uint32_t count) {
    constexpr uint32_t VF_LEN_8 = asc_get_vf_len() / sizeof(uint8_t);
    uint16_t loopNum = (count + VF_LEN_8 - 1) / VF_LEN_8;
    AscendC::Reg::RegTensor<int8_t> value;
    AscendC::Reg::UnalignReg unalign;
    for (uint16_t i = 0; i < loopNum; ++i) {
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<int8_t>(count);
        AscendC::Reg::LoadUnAlignPre(unalign, srcAddr + i * VF_LEN_8);
        AscendC::Reg::LoadUnAlign(value, unalign, srcAddr + i * VF_LEN_8);
        AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(dstAddr + i * VF_LEN_8, value, mask);
    }
}

} // namespace HadamardQuantKernelArch35

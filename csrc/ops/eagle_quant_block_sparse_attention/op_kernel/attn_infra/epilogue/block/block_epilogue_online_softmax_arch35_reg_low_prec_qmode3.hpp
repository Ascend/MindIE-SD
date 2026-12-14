/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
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

#ifndef EQBSA_ONLINE_SOFTMAX_ARCH35_QMODE3_HPP
#define EQBSA_ONLINE_SOFTMAX_ARCH35_QMODE3_HPP

#include "../../../attn_infra/base_defs.hpp"
#include "../../../attn_infra/arch/resource.hpp"
#include "../../../attn_infra/epilogue/dispatch_policy.hpp"
#include "../../../attn_infra/epilogue/tile_common/tile_copy.hpp"
#include "../../../attn_infra/gemm_coord.hpp"
#include "../../../attn_infra/matrix_coord.hpp"
#include "../../../tla/tensor.hpp"
#include "../../../tla/layout.hpp"
#include "../../../arch35/eff_rows_tile.h"
#include "vf/vf_dn_softmax_quant_block.h"
namespace NpuArch::Epilogue::Block {

template <class OutputType_, class LayoutS_>
class BlockEpilogue<EpilogueOnlineSoftmaxBsaQMode3, OutputType_, Gemm::GemmType<half, LayoutS_>> {
  public:
    using DispatchPolicy = EpilogueOnlineSoftmaxBsaQMode3;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementOutput = typename OutputType_::Element;

    using ElementInput = half;
    using LayoutOutput = typename OutputType_::Layout;
    using LayoutInput = LayoutS_;

    static constexpr uint32_t BLOCK_SIZE_IN_BYTE = 32;
    static constexpr uint32_t FP8_BLOCK_SIZE = 32;
    static constexpr uint32_t SM_ROW_MAX_ELEM_NUM = 64;
    static constexpr uint32_t SM_COL_MAX_ELEM_NUM = 512;
    static constexpr uint32_t UB_UINT8_BLOCK_SIZE = 32768;
    static constexpr uint32_t MAX_UB_S_ELEM_NUM = 32768;
    static constexpr uint32_t DM_UB_GLOBAL_ELEM_NUM = 64 * 2; //! 2* for 11 22 ... 32,32

    __aicore__ inline BlockEpilogue(Arch::Resource<ArchTag> &resource) {
        // Allocate UB space
        constexpr uint32_t LS_UB_TENSOR_OFFSET = 0;
        constexpr uint32_t LP_UB_TENSOR_OFFSET = LS_UB_TENSOR_OFFSET;

        constexpr uint32_t LM_UB_TENSOR_OFFSET = 7 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t GM_UB_TENSOR_OFFSET = LM_UB_TENSOR_OFFSET + 128 * sizeof(float);
        constexpr uint32_t DM_UB_TENSOR_OFFSET = GM_UB_TENSOR_OFFSET + 128 * sizeof(float);
        constexpr uint32_t LL_UB_TENSOR_OFFSET = DM_UB_TENSOR_OFFSET + 3 * 128 * sizeof(float);
        constexpr uint32_t GL_UB_TENSOR_OFFSET = LL_UB_TENSOR_OFFSET + 128 * sizeof(float);
        static_assert(GL_UB_TENSOR_OFFSET + 128 * sizeof(float) <= Arch::AtlasA5::UB_SIZE);
        subBlockIdx_ = AscendC::GetSubBlockIdx();

        lsUbTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(LS_UB_TENSOR_OFFSET);
        lpUbTensor = resource.ubBuf.template GetBufferByByte<uint16_t>(LP_UB_TENSOR_OFFSET);
        gmUbTensor = resource.ubBuf.template GetBufferByByte<ElementInput>(GM_UB_TENSOR_OFFSET);
        glUbTensor = resource.ubBuf.template GetBufferByByte<float>(GL_UB_TENSOR_OFFSET);
        dmUbTensor = resource.ubBuf.template GetBufferByByte<float>(DM_UB_TENSOR_OFFSET);
    }

    template <class TensorDst, class TensorSrc>
    __aicore__ inline void CopyPUbToPL1(TensorDst const &dstTensor, TensorSrc const &srcTensor, uint32_t m, uint32_t n,
        uint32_t nRound, uint32_t actRowsCube, const BsaKernelArch35::PackedKvTile *packed) {
        constexpr uint32_t BlockElements = BLOCK_SIZE_IN_BYTE / sizeof(ElementOutput);
        static_assert(std::is_same_v<ElementOutput, float8_e4m3_t>);
        auto mRound = RoundUp(m, BlockElements);
        auto dstOffset = subBlockIdx_ == 0 ? 0 : (actRowsCube - m) * nRound;
        auto dst = dstTensor.data()[dstOffset].template ReinterpretCast<uint16_t>();
        auto src = srcTensor.data().template ReinterpretCast<uint16_t>();
        if (packed != nullptr && packed->hasHoles) {
            for (uint32_t i = 0; i < packed->segmentCount;) {
                CopyPColumns(dst, src, mRound, nRound, packed->NextValidRun(i));
            }
            return;
        }
        if (n < nRound) {
            CopyPColumns(dst, src, mRound, nRound, {0, n});
            return;
        }
        AscendC::DataCopy(dstTensor.data()[dstOffset], srcTensor.data(), mRound * nRound);
    }

    template <uint32_t MODE, pipe_t PIPE> __aicore__ inline void SetCrossCoreSync(Arch::CrossCoreFlag &crossCoreFlag) {
        if constexpr (MODE == 4U) {
            Arch::CrossCoreSetFlag<MODE, PIPE>(crossCoreFlag);
        }
    }

    template <uint32_t MODE, pipe_t PIPE> __aicore__ inline void WaitCrossCoreSync(Arch::CrossCoreFlag &crossCoreFlag) {
        if constexpr (MODE == 4U) {
            Arch::CrossCoreWaitFlag<MODE, PIPE>(crossCoreFlag);
        }
    }

    template <bool SAVE_LSE_GM, class TensorP>
    __aicore__ inline void operator()(TensorP &l1PTensorTla, GemmCoord actualBlockShape, bool isFirstKvSTile,
        bool isLastKvSTile, uint32_t ubSBufId, uint32_t l1PBufId, Arch::CrossCoreFlag mm1ToSmFlag,
        Arch::CrossCoreFlag smToMm2Flag, __ubuf__ ElementInput *lseGmUb, const BsaKernelArch35::PackedKvTile *packed) {
        uint32_t m;
        uint16_t mRound;
        uint32_t mCopyOffset = 0;
        const uint32_t mTot = actualBlockShape.m();
        if (mTot <= FP8_BLOCK_SIZE) {
            m = (subBlockIdx_ == 0) ? mTot : 0;
        } else {
            uint32_t mhalf = (mTot + 1) / 2;
            uint32_t mAlign = (mhalf > FP8_BLOCK_SIZE) ? RoundUp(mhalf, FP8_BLOCK_SIZE) : FP8_BLOCK_SIZE;
            m = (subBlockIdx_ == 0) ? mAlign : (mTot - mAlign);
            mCopyOffset = (subBlockIdx_ == 0) ? 0 : mAlign;
        }
        mRound = RoundUp(m, FP8_BLOCK_SIZE);

        if (m == 0) {
            WaitCrossCoreSync<4, PIPE_V>(mm1ToSmFlag);
            SetCrossCoreSync<4, PIPE_V>(mm1ToSmFlag);
            WaitCrossCoreSync<4, PIPE_MTE3>(smToMm2Flag);
            SetCrossCoreSync<4, PIPE_MTE3>(smToMm2Flag);
            return;
        }

        uint32_t n = actualBlockShape.n();
        constexpr int N_ALIGNMENT = 64;
        const uint16_t nRound = RoundUp(n, N_ALIGNMENT);
        auto paddingSize = (nRound - n) * FP8_BLOCK_SIZE;

        // Wait for QK Fixpipe to finish.
        WaitCrossCoreSync<4, PIPE_V>(mm1ToSmFlag);
        ElementInput minValue = -60000.0f;
        if (isFirstKvSTile) {
            AscendC::Duplicate(gmUbTensor, minValue, 256); // max
            AscendC::Duplicate(glUbTensor, 0.0f, 128); // sum
        }

        const bool hasMxPadding = packed != nullptr && (packed->hasHoles || n < nRound);
        BsaKernelArch35::SoftmaxGroups groups{};
        if (hasMxPadding) {
            // Mask the padding that the selected VF will read in its max and exp passes.
            auto scores = lsUbTensor[ubSBufId * MAX_UB_S_ELEM_NUM].template ReinterpretCast<uint16_t>();
            groups = FillPackedPadding(scores, static_cast<uint16_t>(0xfc00), packed, mRound, n, nRound);
        } else if (unlikely(n < nRound)) {
            // Fill every padded DN32 column before the reduction, including whole 16-key groups.
            const ElementInput paddingValue = static_cast<ElementInput>(-__builtin_inff());
            AscendC::Duplicate(
                lsUbTensor[ubSBufId * MAX_UB_S_ELEM_NUM + n * FP8_BLOCK_SIZE], paddingValue, paddingSize);
            if (mRound == 64) {
                AscendC::Duplicate(lsUbTensor[ubSBufId * MAX_UB_S_ELEM_NUM + (n + nRound) * FP8_BLOCK_SIZE],
                    paddingValue, paddingSize);
            }
        }

        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ubSBufId + 2); // alloc P
        auto lpUbOutTensor = lpUbTensor[ubSBufId * MAX_UB_S_ELEM_NUM].template ReinterpretCast<float8_e4m3_t>();
        auto scores = lsUbTensor[ubSBufId * MAX_UB_S_ELEM_NUM];
        auto expMax = dmUbTensor[l1PBufId * DM_UB_GLOBAL_ELEM_NUM];
        if (hasMxPadding && groups.ShouldSkip()) {
            if (mRound == 64 && nRound == 512) {
                DnSoftmaxQuantBlock_fused_2x512x32<SAVE_LSE_GM>(
                    lpUbOutTensor, scores, expMax, lseGmUb, isLastKvSTile, groups.pairCounts);
            } else {
                DnSoftmaxQuantBlock<SAVE_LSE_GM, true>(
                    lpUbOutTensor, scores, expMax, nRound, mRound / 32, lseGmUb, isLastKvSTile, groups.pairCounts);
            }
        } else if (mRound == 64 && n == 512) {
            // Every group is live. Any padding within a group already contains -inf.
            auto maxUb = (__ubuf__ half *)gmUbTensor.GetPhyAddr();
            auto sumUb = (__ubuf__ float *)glUbTensor.GetPhyAddr();
            DnSoftmaxQuantBlock_fused_2x512x32_vf<float8_e4m3_t, half, SAVE_LSE_GM, true>(
                (__ubuf__ float8_e4m3_t *)lpUbOutTensor.GetPhyAddr(), (__ubuf__ half *)scores.GetPhyAddr(), maxUb,
                maxUb, (__ubuf__ float *)expMax.GetPhyAddr(), sumUb, sumUb, nullptr, lseGmUb, isLastKvSTile);
        } else {
            DnSoftmaxQuantBlock<SAVE_LSE_GM, false>(
                lpUbOutTensor, scores, expMax, nRound, mRound / 32, lseGmUb, isLastKvSTile);
        }

        if (hasMxPadding) {
            AscendC::PipeBarrier<PIPE_V>();
        } else if (unlikely(n < nRound)) {
            AscendC::PipeBarrier<PIPE_V>();
            auto lpPad = lpUbOutTensor[n * FP8_BLOCK_SIZE].template ReinterpretCast<int8_t>();
            AscendC::Duplicate(lpPad, (int8_t)0, paddingSize);
            if (mRound == 64) {
                AscendC::Duplicate(lpPad[nRound * FP8_BLOCK_SIZE], (int8_t)0, paddingSize);
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ubSBufId); // P enque
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ubSBufId); // P deque

        auto ubPLayoutTla = tla::MakeLayout<ElementOutput, LayoutOutput>(mRound, nRound);

        auto ubPTensorTla = tla::MakeTensor(lpUbOutTensor, ubPLayoutTla, Arch::PositionUB{});
        auto ubPTensorTlaTile = GetTile(ubPTensorTla, tla::MakeCoord(0, 0), tla::MakeShape(m, n));
        auto l1PTensorTlaTile =
            GetTile(l1PTensorTla, tla::MakeCoord(subBlockIdx_ * mCopyOffset, 0), tla::MakeShape(m, n));
        WaitCrossCoreSync<4, PIPE_MTE3>(smToMm2Flag);

        CopyPUbToPL1(l1PTensorTlaTile, ubPTensorTlaTile, m, n, nRound, actualBlockShape.m(), packed);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ubSBufId + 2); //Free P
        SetCrossCoreSync<4, PIPE_MTE3>(mm1ToSmFlag);
        SetCrossCoreSync<4, PIPE_MTE3>(smToMm2Flag);
    }

  private:
    template <class T>
    __aicore__ inline void FillPackedColumns(
        AscendC::LocalTensor<T> tensor, T value, uint32_t mRound, uint32_t nRound, uint32_t begin, uint32_t columns) {
        if (columns == 0) {
            return;
        }
        for (uint32_t stripe = 0; stripe < mRound / FP8_BLOCK_SIZE; ++stripe) {
            AscendC::Duplicate(tensor[(stripe * nRound + begin) * FP8_BLOCK_SIZE], value, columns * FP8_BLOCK_SIZE);
        }
    }

    template <class T>
    __aicore__ inline BsaKernelArch35::SoftmaxGroups FillPackedPadding(AscendC::LocalTensor<T> tensor, T value,
        const BsaKernelArch35::PackedKvTile *packed, uint32_t mRound, uint32_t n, uint32_t nRound) {
        BsaKernelArch35::SoftmaxGroups groups{};
        constexpr uint32_t groupColumns = BsaKernelArch35::SoftmaxGroups::GROUP_COLUMNS;
        const uint32_t count = packed != nullptr ? packed->segmentCount : 1;
        for (uint32_t i = 0; i < count; ++i) {
            const auto gap =
                packed != nullptr ? packed->segments[i].Padding() : BsaKernelArch35::EffRowsTile{n, nRound - n};
            if (gap.length >= groupColumns) {
                groups.AddPadding(gap.start, gap.start + gap.length);
            }
            // The gap ends on a scale-pair boundary; only its leading partial group is visited.
            FillPackedColumns(tensor, value, mRound, nRound, gap.start, gap.length % groupColumns);
        }
        return groups;
    }

    __aicore__ inline void CopyPColumns(AscendC::LocalTensor<uint16_t> dst, AscendC::LocalTensor<uint16_t> src,
        uint32_t mRound, uint32_t nRound, BsaKernelArch35::EffRowsTile run) {
        // Each KV column occupies one 32-byte DMA block in each Q stripe.
        constexpr uint32_t wordsPerCol = FP8_BLOCK_SIZE / sizeof(uint16_t);
        AscendC::DataCopyParams params{};
        params.blockCount = mRound / FP8_BLOCK_SIZE;
        params.blockLen = run.length;
        params.srcStride = params.dstStride = nRound - run.length;
        const uint32_t offset = run.start * wordsPerCol;
        AscendC::DataCopy(dst[offset], src[offset], params);
    }

    AscendC::LocalTensor<ElementInput> lsUbTensor;
    AscendC::LocalTensor<uint16_t> lpUbTensor;
    AscendC::LocalTensor<ElementInput> gmUbTensor;
    AscendC::LocalTensor<float> glUbTensor;
    AscendC::LocalTensor<float> dmUbTensor;
    uint32_t subBlockIdx_;

    template <typename T, typename T2>
    static __simd_callee__ inline void ExpQuantizeGroups(__ubuf__ T *src_rd_ptr2, __ubuf__ T2 *dst_wr_ptr2,
        uint16_t groupCount, AscendC::Reg::RegTensor<T> &vregInMax, AscendC::Reg::RegTensor<T> &vregAcc0,
        AscendC::Reg::RegTensor<T> &vregAcc1, AscendC::Reg::RegTensor<T> &vregAcc2,
        AscendC::Reg::RegTensor<T> &vregAcc3, AscendC::Reg::MaskReg &pregAll) {
        using namespace AscendC::Reg;
        constexpr uint16_t VL_ELE_B16 = 128;
        RegTensor<T> vregSrc0, vregSrc1, vregSrc2, vregSrc3;
        for (uint16_t i = 0; i < groupCount; ++i) {
            LoadAlign<T, PostLiteral::POST_MODE_UPDATE>(vregSrc0, src_rd_ptr2, VL_ELE_B16);
            LoadAlign<T, PostLiteral::POST_MODE_UPDATE>(vregSrc1, src_rd_ptr2, VL_ELE_B16);
            LoadAlign<T, PostLiteral::POST_MODE_UPDATE>(vregSrc2, src_rd_ptr2, VL_ELE_B16);
            LoadAlign<T, PostLiteral::POST_MODE_UPDATE>(vregSrc3, src_rd_ptr2, VL_ELE_B16);

            Sub(vregSrc0, vregSrc0, vregInMax, pregAll);
            Sub(vregSrc1, vregSrc1, vregInMax, pregAll);
            Sub(vregSrc2, vregSrc2, vregInMax, pregAll);
            Sub(vregSrc3, vregSrc3, vregInMax, pregAll);

            Exp(vregSrc0, vregSrc0, pregAll);
            Exp(vregSrc1, vregSrc1, pregAll);
            Exp(vregSrc2, vregSrc2, pregAll);
            Exp(vregSrc3, vregSrc3, pregAll);

            Add(vregAcc0, vregAcc0, vregSrc0, pregAll);
            Add(vregAcc1, vregAcc1, vregSrc1, pregAll);
            Add(vregAcc2, vregAcc2, vregSrc2, pregAll);
            Add(vregAcc3, vregAcc3, vregSrc3, pregAll);

            constexpr float pQuantScale = 448.0f;
            Muls(vregSrc0, vregSrc0, (T)pQuantScale, pregAll);
            Muls(vregSrc1, vregSrc1, (T)pQuantScale, pregAll);
            Muls(vregSrc2, vregSrc2, (T)pQuantScale, pregAll);
            Muls(vregSrc3, vregSrc3, (T)pQuantScale, pregAll);

            // rna
            Maxs((RegTensor<int16_t> &)vregSrc0, (RegTensor<int16_t> &)vregSrc0, (int16_t)(8128 + 128), pregAll);
            Maxs((RegTensor<int16_t> &)vregSrc1, (RegTensor<int16_t> &)vregSrc1, (int16_t)(8128 + 128), pregAll);
            Maxs((RegTensor<int16_t> &)vregSrc2, (RegTensor<int16_t> &)vregSrc2, (int16_t)(8128 + 128), pregAll);
            Maxs((RegTensor<int16_t> &)vregSrc3, (RegTensor<int16_t> &)vregSrc3, (int16_t)(8128 + 128), pregAll);

            Adds((RegTensor<int16_t> &)vregSrc0, (RegTensor<int16_t> &)vregSrc0, (int16_t)(-8128), pregAll);
            Adds((RegTensor<int16_t> &)vregSrc1, (RegTensor<int16_t> &)vregSrc1, (int16_t)(-8128), pregAll);
            Adds((RegTensor<int16_t> &)vregSrc2, (RegTensor<int16_t> &)vregSrc2, (int16_t)(-8128), pregAll);
            Adds((RegTensor<int16_t> &)vregSrc3, (RegTensor<int16_t> &)vregSrc3, (int16_t)(-8128), pregAll);

            ShiftRights((RegTensor<int16_t> &)vregSrc0, (RegTensor<int16_t> &)vregSrc0, (int16_t)7, pregAll);
            ShiftRights((RegTensor<int16_t> &)vregSrc1, (RegTensor<int16_t> &)vregSrc1, (int16_t)7, pregAll);
            ShiftRights((RegTensor<int16_t> &)vregSrc2, (RegTensor<int16_t> &)vregSrc2, (int16_t)7, pregAll);
            ShiftRights((RegTensor<int16_t> &)vregSrc3, (RegTensor<int16_t> &)vregSrc3, (int16_t)7, pregAll);

            StoreAlign<T2, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B16>(
                dst_wr_ptr2, (RegTensor<T2> &)vregSrc0, VL_ELE_B16, pregAll);
            StoreAlign<T2, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B16>(
                dst_wr_ptr2, (RegTensor<T2> &)vregSrc1, VL_ELE_B16, pregAll);
            StoreAlign<T2, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B16>(
                dst_wr_ptr2, (RegTensor<T2> &)vregSrc2, VL_ELE_B16, pregAll);
            StoreAlign<T2, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B16>(
                dst_wr_ptr2, (RegTensor<T2> &)vregSrc3, VL_ELE_B16, pregAll);
        }
    }

    template <bool SkipEmptyGroups, typename T>
    static __simd_callee__ inline void MaxGroups(__ubuf__ T *scores, uint16_t pairs, uint32_t groupCounts,
        AscendC::Reg::RegTensor<T> &result, AscendC::Reg::MaskReg &all) {
        using namespace AscendC::Reg;
        RegTensor<T> max0, max1, max2, max3, s0, s1, s2, s3;
        constexpr T minValue = -65504.0f;
        constexpr uint16_t lanes = 128;
        Duplicate<T, T>(max0, minValue);
        Duplicate<T, T>(max1, minValue);
        Duplicate<T, T>(max2, minValue);
        Duplicate<T, T>(max3, minValue);
        for (uint16_t pair = 0; pair < pairs; ++pair) {
            __ubuf__ T *src = scores + pair * 64 * 32;
            const uint16_t count = SkipEmptyGroups ? (groupCounts >> (4 * pair)) & 0xfU : 4;
            for (uint16_t j = 0; j < count; ++j) {
                LoadAlign<T, PostLiteral::POST_MODE_UPDATE>(s0, src, lanes);
                LoadAlign<T, PostLiteral::POST_MODE_UPDATE>(s1, src, lanes);
                LoadAlign<T, PostLiteral::POST_MODE_UPDATE>(s2, src, lanes);
                LoadAlign<T, PostLiteral::POST_MODE_UPDATE>(s3, src, lanes);
                Max(max0, max0, s0, all);
                Max(max1, max1, s1, all);
                Max(max2, max2, s2, all);
                Max(max3, max3, s3, all);
            }
        }
        Max(max0, max0, max1, all);
        Max(max2, max2, max3, all);
        Max(result, max0, max2, all);
    }

    template <bool SkipEmptyGroups, class T, class T2>
    static __simd_callee__ inline void SumGroups(__ubuf__ T *scores, __ubuf__ T2 *out, uint16_t pairs,
        uint32_t groupCounts, AscendC::Reg::RegTensor<T> &inMax, AscendC::Reg::RegTensor<T> &result,
        AscendC::Reg::MaskReg &all) {
        using namespace AscendC::Reg;
        RegTensor<T> acc0, acc1, acc2, acc3;
        Duplicate<T, T>(acc0, (T)0.0f);
        Duplicate<T, T>(acc1, (T)0.0f);
        Duplicate<T, T>(acc2, (T)0.0f);
        Duplicate<T, T>(acc3, (T)0.0f);
        if constexpr (SkipEmptyGroups) {
            for (uint16_t pair = 0; pair < pairs; ++pair) {
                const uint16_t count = (groupCounts >> (4 * pair)) & 0xfU;
                ExpQuantizeGroups(
                    scores + pair * 64 * 32, out + pair * 64 * 32, count, inMax, acc0, acc1, acc2, acc3, all);
            }
        } else {
            ExpQuantizeGroups(scores, out, 4 * pairs, inMax, acc0, acc1, acc2, acc3, all);
        }
        Add(acc0, acc0, acc1, all);
        Add(acc2, acc2, acc3, all);
        Add(result, acc0, acc2, all);
    }

    template <bool SAVE_LSE_GM>
    __aicore__ inline void DnSoftmaxQuantBlock_fused_2x512x32(const AscendC::LocalTensor<float8_e4m3_t> &dst,
        const AscendC::LocalTensor<half> &scores, const AscendC::LocalTensor<float> &expMax, __ubuf__ half *lseGmUb,
        bool isLastKvSTile, uint32_t groupCounts) {
        using namespace AscendC::Reg;
        using T = half;
        static constexpr CastTrait castTraitFp32Zero = {
            RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        constexpr uint16_t stripeSize = 512 * 32;
        auto srcUb = (__ubuf__ T *)scores.GetPhyAddr();
        auto dstUb = (__ubuf__ float8_e4m3_t *)dst.GetPhyAddr();
        auto maxUb = (__ubuf__ T *)gmUbTensor.GetPhyAddr();
        auto sumUb = (__ubuf__ float *)glUbTensor.GetPhyAddr();
        auto expMaxUb = (__ubuf__ float *)expMax.GetPhyAddr();

        // S and P alias UB. Reduce both Q stripes before writing packed FP8 P.
        __VEC_SCOPE__ {
            MaskReg pregAll = CreateMask<T, MaskPattern::ALL>();
            MaskReg pregAll32 = CreateMask<float, MaskPattern::ALL>();
            RegTensor<T> max0, max1, oldMax0, oldMax1, lo0, hi0, lo1, hi1, reduce0, reduce1;
            RegTensor<T> globalMax0, globalMax1, delta0, delta1, sum0, sum1;
            RegTensor<float> expMax0, expMax1, oldSum0, oldSum1, localSum0, localSum1;
            MaxGroups<true>(srcUb, 8, groupCounts, max0, pregAll);
            MaxGroups<true>(srcUb + stripeSize, 8, groupCounts, max1, pregAll);
            LoadAlign<T>(oldMax0, maxUb);
            LoadAlign<T>(oldMax1, maxUb + 128);
            Interleave(lo0, hi0, max0, max0);
            Interleave(lo1, hi1, max1, max1);
            Max(reduce0, lo0, hi0, pregAll);
            Max(reduce1, lo1, hi1, pregAll);
            Interleave(lo0, hi0, reduce0, reduce0);
            Interleave(lo1, hi1, reduce1, reduce1);
            Max(reduce0, lo0, hi0, pregAll);
            Max(reduce1, lo1, hi1, pregAll);
            Max(globalMax0, reduce0, oldMax0, pregAll);
            Max(globalMax1, reduce1, oldMax1, pregAll);
            StoreAlign<T>(maxUb, globalMax0, pregAll);
            StoreAlign<T>(maxUb + 128, globalMax1, pregAll);

            Sub(delta0, oldMax0, globalMax0, pregAll);
            Sub(delta1, oldMax1, globalMax1, pregAll);

            Exp(delta0, delta0, pregAll);
            Exp(delta1, delta1, pregAll);

            Cast<float, T, castTraitFp32Zero>(expMax0, delta0, pregAll);
            Cast<float, T, castTraitFp32Zero>(expMax1, delta1, pregAll);

            DeInterleave(lo0, hi0, globalMax0, globalMax0);
            DeInterleave(lo1, hi1, globalMax1, globalMax1);

            DeInterleave(oldMax0, hi0, lo0, lo0);
            DeInterleave(oldMax1, hi1, lo1, lo1);

            if constexpr (SAVE_LSE_GM) {
                if (isLastKvSTile) {
                    MaskReg first32 = CreateMask<T, MaskPattern::VL32>();
                    StoreAlign<T>(lseGmUb, oldMax0, first32);
                    StoreAlign<T>(lseGmUb + 32, oldMax1, first32);
                }
            }

            SumGroups<true>(srcUb, dstUb, 8, groupCounts, oldMax0, sum0, pregAll);
            SumGroups<true>(srcUb + stripeSize, dstUb + stripeSize, 8, groupCounts, oldMax1, sum1, pregAll);

            Interleave(lo0, hi0, sum0, sum0);
            Interleave(lo1, hi1, sum1, sum1);
            Add(reduce0, lo0, hi0, pregAll);
            Add(reduce1, lo1, hi1, pregAll);
            Interleave(lo0, hi0, reduce0, reduce0);
            Interleave(lo1, hi1, reduce1, reduce1);
            Add(reduce0, lo0, hi0, pregAll);
            Add(reduce1, lo1, hi1, pregAll);

            Cast<float, T, castTraitFp32Zero>(localSum0, reduce0, pregAll);
            Cast<float, T, castTraitFp32Zero>(localSum1, reduce1, pregAll);

            LoadAlign<float>(oldSum0, sumUb);
            LoadAlign<float>(oldSum1, sumUb + 64);

            Mul<float, MaskMergeMode::ZEROING>(oldSum0, expMax0, oldSum0, pregAll32);
            Mul<float, MaskMergeMode::ZEROING>(oldSum1, expMax1, oldSum1, pregAll32);

            Add<float, MaskMergeMode::ZEROING>(oldSum0, oldSum0, localSum0, pregAll32);
            Add<float, MaskMergeMode::ZEROING>(oldSum1, oldSum1, localSum1, pregAll32);

            StoreAlign<float>(sumUb, oldSum0, pregAll32);
            StoreAlign<float>(sumUb + 64, oldSum1, pregAll32);

            StoreAlign<float>(expMaxUb, expMax0, pregAll32);
            StoreAlign<float>(expMaxUb + 64, expMax1, pregAll32);
        }
    }

    template <bool SAVE_LSE_GM, bool SkipEmptyGroups>
    __aicore__ inline void DnSoftmaxQuantBlock(const AscendC::LocalTensor<float8_e4m3_t> &dstTensor,
        const AscendC::LocalTensor<half> &srcDnTensor, const AscendC::LocalTensor<float> &expMaxTensor, uint16_t n,
        uint16_t NUM_BLOCKS, __ubuf__ half *lseGmUb, bool isLastKvSTile, uint32_t groupCounts = 0) {
        using T = half;
        using T2 = float8_e4m3_t;
        constexpr uint16_t m = 32;
        using namespace AscendC::Reg;

        constexpr static CastTrait castTraitFp32Zero = {
            RegLayout::ZERO,
            SatMode::UNKNOWN,
            MaskMergeMode::ZEROING,
            AscendC::RoundMode::UNKNOWN,
        };
        __ubuf__ T *srcUbStart = (__ubuf__ T *)srcDnTensor.GetPhyAddr();
        __ubuf__ T2 *dstUbStart = (__ubuf__ T2 *)dstTensor.GetPhyAddr();

        __ubuf__ T *inMaxUbStart = (__ubuf__ T *)gmUbTensor.GetPhyAddr();
        __ubuf__ T *maxUbStart = (__ubuf__ T *)gmUbTensor.GetPhyAddr();

        __ubuf__ float *expMaxUbStart = (__ubuf__ float *)expMaxTensor.GetPhyAddr();
        __ubuf__ float *inSumUbStart = (__ubuf__ float *)glUbTensor.GetPhyAddr();
        __ubuf__ float *expSumUbStart = (__ubuf__ float *)glUbTensor.GetPhyAddr();

        __VEC_SCOPE__ {
            RegTensor<T> vregMax0, vregMax1, vregAcc0, vregAcc1;
            RegTensor<T> vregInMax, vregExpMax16;
            RegTensor<T> vregGlobalMax;
            RegTensor<float> vregExpMax32;
            RegTensor<float> vregInExpSum;
            RegTensor<float> vregExpSum32;
            RegTensor<T> vregTmp0, vregTmp1;

            RegTensor<T> vregLocalReduce;

            MaskReg pregAll = CreateMask<T, MaskPattern::ALL>();
            MaskReg pregAll32 = CreateMask<float, MaskPattern::ALL>();
            MaskReg preg32 = CreateMask<T, MaskPattern::VL32>();

            for (uint16_t blockIdx = 0; blockIdx < NUM_BLOCKS; ++blockIdx) {
                __ubuf__ T *srcUb = srcUbStart + blockIdx * m * n;
                __ubuf__ T2 *dstUb = dstUbStart + blockIdx * m * n;
                __ubuf__ T *inMaxUb = inMaxUbStart + blockIdx * 128;
                __ubuf__ T *maxUb = maxUbStart + blockIdx * 128;
                __ubuf__ float *expMaxUb = expMaxUbStart + blockIdx * 64;
                __ubuf__ float *inSumUb = inSumUbStart + blockIdx * 64;
                __ubuf__ float *expSumUb = expSumUbStart + blockIdx * 64;

                DataCopy<T, LoadDist::DIST_NORM>(vregInMax, inMaxUb); // 1111 2222 3333 ... 32,32,32,32
                DataCopy<float, LoadDist::DIST_NORM>(vregInExpSum, inSumUb); // 11 22 ... 32,32

                MaxGroups<SkipEmptyGroups>(srcUb, n / 64, groupCounts, vregMax0, pregAll);
                Interleave(vregTmp0, vregTmp1, vregMax0, vregMax0);
                Max(vregMax1, vregTmp0, vregTmp1, pregAll); // 11 22, ...., 64,64
                Interleave(vregTmp0, vregTmp1, vregMax1, vregMax1);
                Max(vregLocalReduce, vregTmp0, vregTmp1, pregAll); // 1111 2222 3333 ... 32,32,32,32

                // vregLocalReduce is Local max
                Max(vregGlobalMax, vregLocalReduce, vregInMax, pregAll);
                Sub(vregExpMax16, vregInMax, vregGlobalMax, pregAll);
                Exp(vregExpMax16, vregExpMax16, pregAll);
                Cast<float, T, castTraitFp32Zero>(vregExpMax32, vregExpMax16, pregAll); // 11 22 33 .... 32,32

                DeInterleave(vregTmp0, vregTmp1, vregGlobalMax, vregGlobalMax);
                DeInterleave(vregInMax, vregTmp1, vregTmp0, vregTmp0);
                if constexpr (SAVE_LSE_GM) {
                    if (isLastKvSTile) {
                        // The first 32 lanes contain one maximum per local Query row.
                        StoreAlign<T>(lseGmUb + blockIdx * m, vregInMax, preg32);
                    }
                }

                SumGroups<SkipEmptyGroups>(srcUb, dstUb, n / 64, groupCounts, vregInMax, vregAcc0, pregAll);
                Interleave(vregTmp0, vregTmp1, vregAcc0, vregAcc0);
                Add(vregAcc1, vregTmp0, vregTmp1, pregAll);
                Interleave(vregTmp0, vregTmp1, vregAcc1, vregAcc1);
                Add(vregLocalReduce, vregTmp0, vregTmp1, pregAll); // 1111 2222 .... 32,32,32,32
                Cast<float, T, castTraitFp32Zero>(vregExpSum32, vregLocalReduce, pregAll); // 11 22 ... 32,32

                // x_sum = sum(exp_max * in_sum + x_sum)
                Mul<float, MaskMergeMode::ZEROING>(vregInExpSum, vregExpMax32, vregInExpSum, pregAll32);
                Add<float, MaskMergeMode::ZEROING>(vregInExpSum, vregInExpSum, vregExpSum32, pregAll32);

                DataCopy<float, StoreDist::DIST_NORM>(expSumUb, vregInExpSum, pregAll32);
                DataCopy<float, StoreDist::DIST_NORM>(expMaxUb, vregExpMax32, pregAll32);
                DataCopy<T, StoreDist::DIST_NORM>(maxUb, vregGlobalMax, pregAll);
            }
        }
    }
};
}

#endif // EQBSA_ONLINE_SOFTMAX_ARCH35_QMODE3_HPP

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

/**
 * @brief matmul implementation for single q&k^t base tile
 * MX scale transfer adapted from ops-transformer/attention/block_sparse_attention/
 * op_kernel/attn_infra/gemm/tile_common/copy_gm_to_l1_mx_scale_dn2nz_a5.hpp
 * and copy_l1_to_l0_mx_fp8_a5.hpp at 1c3f541fe40539d6a829df5e684af8afcb688e43.
 * Upstream license: https://gitcode.com/cann/ops-transformer/blob/1c3f541fe40539d6a829df5e684af8afcb688e43/LICENSE
 * This implementation is designed for the following senario:
 * A full q base tile is loaded to L1 from GM at the very beginning,
 * and it remains persistent until each k base tile is dealt
 * A full q*k^t base tile is loaded to UB from l0C, no workspace transit
 */
#ifndef GEMM_BLOCK_QK_ARCH35_ABMXFP8_C2UB_HPP
#define GEMM_BLOCK_QK_ARCH35_ABMXFP8_C2UB_HPP

#include "block_mmad_qk_arch35_ABint8_C_to_UB.hpp"
#include "../../../attn_infra/base_defs.hpp"
#include "../../../attn_infra/arch/resource.hpp"
#include "../../../attn_infra/arch/cross_core_sync.hpp"
#include "../../../attn_infra/coord.hpp"
#include "../../../attn_infra/gemm/dispatch_policy.hpp"
#include "../../../attn_infra/gemm/helper.hpp"
#include "../../../attn_infra/gemm_coord.hpp"
#include "../../../attn_infra/gemm/block/block_mmad_arch35_opt.hpp"
#include "../../../attn_infra/gemm/tile_common/tile_copy.hpp"
#include "../../../attn_infra/gemm/tile_common/tile_mmad.hpp"
#include "../../../tla/layout.hpp"
#include "../../../tla/tensor.hpp"

////////////////////////////////////////////////////////////////////

namespace NpuArch::Gemm::Block {
////////////////////////////////////////////////////////////////////

template <class L1TileShape_, class L0TileShape_, class ElementC_, class ElementBias_, class TileCopy_, class TileMmad_>
struct BlockMmadTla<MmadAtlasA5BsaQK, L1TileShape_, L0TileShape_, float8_e4m3_t, float8_e4m3_t, ElementC_, ElementBias_,
    TileCopy_, TileMmad_> {
  public:
    using DispatchPolicy = MmadAtlasA5BsaQK;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using TileCopy = TileCopy_;
    using ElementA = float8_e4m3_t;
    using ElementB = float8_e4m3_t;
    static constexpr bool QK_MX = true;
    static constexpr uint32_t MX_SCALE_L1_BYTES = 8192;
    using ElementC = ElementC_;

    using TileMmad = TileMmad_;

    using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;

    using ElementAccumulator = typename TileCopy::ElementAccumulator;

    using LayoutTagL1A = typename TileCopy::LayoutTagL1A;
    using LayoutTagL1B = typename TileCopy::LayoutTagL1B;
    using LayoutTagL0A = typename TileCopy::LayoutTagL0A;
    using LayoutTagL0B = typename TileCopy::LayoutTagL0B;

    static constexpr uint32_t L0_STAGES = DispatchPolicy::L0_STAGES;
    static constexpr uint32_t L0_TILE_M = tla::get<0>(L0TileShape_{});
    static constexpr uint32_t L0_TILE_N = tla::get<1>(L0TileShape_{});
    static constexpr uint32_t L0_TILE_K = tla::get<2>(L0TileShape_{});
    static constexpr uint32_t L0A_PINGPONG_BUF_SIZE = ArchTag::L0A_SIZE / L0_STAGES;
    static constexpr uint32_t L0B_PINGPONG_BUF_SIZE = ArchTag::L0B_SIZE / L0_STAGES;
    static constexpr uint32_t L0C_HALF_BUF_SIZE = ArchTag::L0C_SIZE / 2;
    static constexpr uint32_t L0C_PINGPONG_BUF_SIZE = L0C_HALF_BUF_SIZE / L0_STAGES;

    static constexpr uint32_t MAX_L1_STAGES = 3; // 编译期常量，为静态L1Tensor数组开辟准备。取一个buffer份数的极大值
    static constexpr uint32_t V0_V1_FLAG_ID_OFFSET = 16; // 核间同步mode4，AIC侧需要两个flagId分别对应两个AIV

    __aicore__ inline BlockMmadTla(Arch::Resource<ArchTag> &resource, Mm1L1TileHelper &mm1L1TileHelper) {
        l1ATileM = mm1L1TileHelper.mm1L1TileN;
        l1BTileN = mm1L1TileHelper.mm1L1TileM;
        l1ATileK = mm1L1TileHelper.mm1L1TileKRight;
        l1BTileK = mm1L1TileHelper.mm1L1TileKLeft;
        l1ABufNum = mm1L1TileHelper.kL1BufNum;
        l1BBufNum = mm1L1TileHelper.qL1BufNum;

        for (uint32_t i = 0; i < l1ABufNum; i++) {
            l1ATensor[i] =
                resource.l1Buf.template GetBufferByByte<ElementA>(l1ATileM * l1ATileK * sizeof(ElementA) * i);
        }
        for (uint32_t i = 0; i < l1BBufNum; i++) {
            l1BTensor[i] = resource.l1Buf.template GetBufferByByte<ElementB>(
                l1ATileM * l1ATileK * sizeof(ElementA) * l1ABufNum + l1BTileK * l1BTileN * sizeof(ElementB) * i);
        }
        for (uint32_t i = 0; i < L0_STAGES; i++) {
            l0ATensor[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_PINGPONG_BUF_SIZE * i);
            l0BTensor[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_PINGPONG_BUF_SIZE * i);
            l0CTensor[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(L0C_PINGPONG_BUF_SIZE * i);
        }
        if constexpr (QK_MX) {
            uint32_t offset = l1ATileM * l1ATileK * l1ABufNum + l1BTileK * l1BTileN * l1BBufNum;
            l1QScale = resource.l1Buf.template GetBufferByByte<uint8_t>(offset);
            for (uint32_t i = 0; i < l1ABufNum; ++i) {
                l1KScale[i] = resource.l1Buf.template GetBufferByByte<uint8_t>(offset + 1024 + i * 2048);
            }
        }
    }

    __aicore__ inline void SetMxScales(AscendC::GlobalTensor<uint8_t> qScale, AscendC::GlobalTensor<uint8_t> kScale,
        uint32_t qHeadStride, uint32_t kHeadStride) {
        gmQScale = qScale;
        gmKScale = kScale;
        qScaleHeadStride = qHeadStride;
        kScaleHeadStride = kHeadStride;
    }

    // Adapted from ops-transformer BSA copy_gm_to_l1_mx_scale_dn2nz_a5.hpp:
    // two E8M0 bytes represent consecutive 32-element groups along D.
    __aicore__ inline void CopyMxScale(AscendC::LocalTensor<uint8_t> dst, AscendC::GlobalTensor<uint8_t> src,
        uint32_t rows, uint32_t embed, uint32_t headStride) {
        AscendC::GlobalTensor<half> srcPairs;
        srcPairs.SetGlobalBuffer((__gm__ half *)src.GetPhyAddr());
        AscendC::Dn2NzParams p;
        p.dnNum = 1;
        p.dValue = rows;
        p.nValue = embed / 64;
        p.srcDnMatrixStride = 0;
        p.srcDValue = headStride * p.nValue;
        p.dstNzC0Stride = p.nValue;
        p.dstNzNStride = 1;
        p.dstNzMatrixStride = p.nValue;
        AscendC::DataCopy(dst.template ReinterpretCast<half>(), srcPairs, p);
    }

    // K and Q are both stored as token-major NZ in L1. MX LoadData consumes
    // the associated E8M0 scales inside the reduction, before FP32 accumulation.
    template <class TensorDst>
    __aicore__ inline void LoadMx(TensorDst dst, AscendC::LocalTensor<float8_e4m3_t> src,
        AscendC::LocalTensor<uint8_t> scales, uint32_t tokenOffset, uint32_t tokens, uint32_t fullTokens,
        uint32_t embed, uint32_t kOffset, uint32_t kCount) {
        AscendC::LoadData2DParamsV2 data;
        data.sid = 0;
        data.mStartPosition = tokenOffset / 16;
        data.kStartPosition = kOffset / 32;
        data.mStep = (tokens + 15) / 16;
        data.kStep = kCount / 32;
        data.srcStride = (fullTokens + 15) / 16;
        data.dstStride = (tokens + 15) / 16;
        data.ifTranspose = false;
        AscendC::LoadData2DMxParams mx;
        mx.xStartPosition = tokenOffset / 16;
        mx.yStartPosition = kOffset / 64;
        mx.xStep = (tokens + 15) / 16;
        mx.yStep = kCount / 64;
        mx.srcStride = embed / 64;
        mx.dstStride = kCount / 64;
        AscendC::LoadData(dst.template ReinterpretCast<AscendC::mx_fp8_e4m3_t>(),
            src.template ReinterpretCast<fp8_e4m3fn_t>(), scales.template ReinterpretCast<AscendC::fp8_e8m0_t>(), data,
            mx);
    }

    /// Destructor
    __aicore__ inline ~BlockMmadTla() {}

    template <class TensorB> __aicore__ inline void loadQGM(TensorB &gBTensor, GemmCoord actualOriShape) {
        using CopyGmToL1B = typename TileCopy_::template CopyGmToL1B<TensorB>;
        CopyGmToL1B copyGmToL1B;
        uint32_t rowNum = actualOriShape[0];
        uint32_t embed = actualOriShape[1];
        //rowNum需要至少按照32对齐
        auto l1BLayoutTla = tla::MakeLayout<ElementB, LayoutTagL1B>(embed, Arch35MmadOpt::AlignUpPow2<32>(rowNum));
        auto l1BTensorTla = tla::MakeTensor(l1BTensor[0], l1BLayoutTla, Arch::PositionL1{});
        auto l1BTensorTlaTile = GetTile(l1BTensorTla, tla::MakeCoord(0, 0), tla::MakeShape(embed, rowNum));
        auto gBTensorTlaTile = GetTile(gBTensor, tla::MakeCoord(0, 0), tla::MakeShape(embed, rowNum));
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        copyGmToL1B(l1BTensorTlaTile, gBTensorTlaTile);
        if constexpr (QK_MX) {
            CopyMxScale(l1QScale, gmQScale, rowNum, embed, qScaleHeadStride);
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    }

    template <uint32_t MODE, pipe_t PIPE> __aicore__ inline void SetCrossCoreSync(Arch::CrossCoreFlag &crossCoreFlag) {
        // in mode 4, AIC set for 2 AIVs seperately
        if constexpr (MODE == 4U) {
            uint16_t flagIdV0 = crossCoreFlag.id;
            uint16_t flagIdV1 = flagIdV0 + V0_V1_FLAG_ID_OFFSET;
            Arch::CrossCoreFlag crossCoreFlagV1(flagIdV1);
            Arch::CrossCoreSetFlag<MODE, PIPE>(crossCoreFlag);
            Arch::CrossCoreSetFlag<MODE, PIPE>(crossCoreFlagV1);
        }
    }

    template <uint32_t MODE, pipe_t PIPE> __aicore__ inline void WaitCrossCoreSync(Arch::CrossCoreFlag &crossCoreFlag) {
        // in mode 4, AIC wait for 2 AIVs seperately
        if constexpr (MODE == 4U) {
            uint16_t flagIdV0 = crossCoreFlag.id;
            uint16_t flagIdV1 = flagIdV0 + V0_V1_FLAG_ID_OFFSET;
            Arch::CrossCoreFlag crossCoreFlagV1(flagIdV1);
            Arch::CrossCoreWaitFlag<MODE, PIPE>(crossCoreFlag);
            Arch::CrossCoreWaitFlag<MODE, PIPE>(crossCoreFlagV1);
        }
    }

    __aicore__ inline uint32_t GetCurLoopCounter(uint32_t outterLoopItr, uint32_t curLoopNum, uint32_t curLoopItr) {
        return outterLoopItr * curLoopNum + curLoopItr;
    }

    template <bool fullWindow, class TensorA, class TensorL1A>
    __aicore__ inline void LoadPackedKSegments(TensorA &gmK, TensorL1A &l1K, const BsaKernelArch35::PackedKvTile &tile,
        uint32_t windowStart, uint32_t windowWidth, uint32_t embed) {
        using CopyGmToL1A = typename TileCopy_::template CopyGmToL1A<TensorA>;
        CopyGmToL1A copyGmToL1A;
        for (uint32_t i = 0; i < tile.segmentCount; ++i) {
            auto part = tile.segments[i];
            if constexpr (!fullWindow) {
                part = part.InWindow(windowStart, windowWidth);
                if (part.validRows == 0) {
                    continue;
                }
            }
            auto shape = tla::MakeShape(part.validRows, embed);
            auto src = GetTile(gmK, tla::MakeCoord(part.srcStart, 0), shape);
            auto dst = GetTile(l1K, tla::MakeCoord(part.dstStart, 0), shape);
            copyGmToL1A(dst, src);
            CopyMxScale(l1KScale[activeKScaleBuf][part.dstStart * (embed / 32)],
                gmKScale[static_cast<uint64_t>(part.srcStart) * kScaleHeadStride * (embed / 32)], part.validRows, embed,
                kScaleHeadStride);
        }
    }

    template <class TensorA, class TensorL1A>
    __aicore__ inline void SparseKL1TileNLoad(TensorA &gATensor, TensorL1A &l1ATensorTla,
        AscendC::GlobalTensor<int32_t> gSparseBlockIdx, uint32_t gatheredKvSTileIdx, uint32_t kvSeqlen,
        uint32_t kvSBaseTile, uint32_t blockShapeY, uint32_t yBlockNumAval, uint32_t yBlockNumRsvd,
        uint32_t l1BTileNAct, uint32_t embed, uint32_t kvSBaseTileInnerOffset,
        const BsaKernelArch35::PackedKvTile *packed) {
        if (packed != nullptr) {
            if (kvSBaseTileInnerOffset == 0 && l1BTileNAct >= packed->packedWidth) {
                LoadPackedKSegments<true>(gATensor, l1ATensorTla, *packed, kvSBaseTileInnerOffset, l1BTileNAct, embed);
            } else {
                LoadPackedKSegments<false>(gATensor, l1ATensorTla, *packed, kvSBaseTileInnerOffset, l1BTileNAct, embed);
            }
            return;
        }
        using CopyGmToL1A = typename TileCopy_::template CopyGmToL1A<TensorA>;
        CopyGmToL1A copyGmToL1A;
        uint32_t baseTileStartOffset = gatheredKvSTileIdx * kvSBaseTile + kvSBaseTileInnerOffset;
        uint32_t baseTileEndOffset = baseTileStartOffset + l1BTileNAct;
        // 稀疏情况下对实际选中的部分gather后进行基本块切分
        // 当前处理的Yblock在gather的序列中的起始偏移，初始值为当前基块的起始偏移
        uint32_t gatheredStartOffset = baseTileStartOffset;
        // 当前处理的Yblock gather后的下标，初始值为基本块起始偏移对应的按Y方向稀疏block的gather后起始下标
        uint32_t gatheredYBlockIdx = gatheredStartOffset / blockShapeY;
        // 当前基本块起始偏移对应的按Y方向稀疏后的block内起始偏移
        uint32_t yBlockInnerStartOffset = gatheredStartOffset % blockShapeY;
        // 当前处理的Yblock原始的下标，初始值为基本块对应的按Y方向稀疏block的原始起始下标
        uint32_t oriYBlockIdx = gSparseBlockIdx.GetValue(gatheredYBlockIdx);
        // 当前处理的Yblock起始位置在原始序列中的偏移，初始值为基本块在原始序列中的起始偏移
        uint32_t oriStartOffset = oriYBlockIdx * blockShapeY + yBlockInnerStartOffset;
        // 逐稀疏block搬移填充基本块过程中，已处理的累积序列长度
        uint32_t dealtLenAccum = 0;

        while (dealtLenAccum < l1BTileNAct && gatheredYBlockIdx < yBlockNumRsvd && oriYBlockIdx < yBlockNumAval &&
            oriStartOffset < kvSeqlen) {
            uint32_t curYBlockSize = blockShapeY;
            if (oriYBlockIdx == yBlockNumAval - 1) {
                curYBlockSize = kvSeqlen - oriYBlockIdx * blockShapeY;
            }
            uint32_t gatheredEndOffset = min(gatheredYBlockIdx * blockShapeY + curYBlockSize, baseTileEndOffset);
            // 当前循环处理的序列长度
            uint32_t curDealtLen = gatheredEndOffset - gatheredStartOffset;
            if (curDealtLen == 0) {
                break;
            }

            auto l1ATensorTlaTile =
                GetTile(l1ATensorTla, tla::MakeCoord(dealtLenAccum, 0), tla::MakeShape(curDealtLen, embed));
            auto gATensorTlaTile =
                GetTile(gATensor, tla::MakeCoord(oriStartOffset, 0), tla::MakeShape(curDealtLen, embed));
            copyGmToL1A(l1ATensorTlaTile, gATensorTlaTile);
            if constexpr (QK_MX) {
                CopyMxScale(l1KScale[activeKScaleBuf][dealtLenAccum * (embed / 32)],
                    gmKScale[oriStartOffset * kScaleHeadStride * (embed / 32)], curDealtLen, embed, kScaleHeadStride);
            }
            // 为下一次循环刷新循环变量
            dealtLenAccum += curDealtLen;
            gatheredStartOffset += curDealtLen;
            gatheredYBlockIdx = gatheredStartOffset / blockShapeY;
            yBlockInnerStartOffset = gatheredStartOffset % blockShapeY;
            if (dealtLenAccum < l1BTileNAct) {
                oriYBlockIdx = gSparseBlockIdx.GetValue(gatheredYBlockIdx);
                oriStartOffset = oriYBlockIdx * blockShapeY + yBlockInnerStartOffset;
            }
        }
    }

    template <int quant_mode, int staticML0LoopNum = Arch35MmadOpt::DYNAMIC_LOOP,
        int staticKL0LoopNum = Arch35MmadOpt::DYNAMIC_LOOP, class TensorA, class TensorC>
    __aicore__ inline void operator()(TensorA &gATensor, TensorC &ubCTensor,
        AscendC::GlobalTensor<int32_t> gSparseBlockIdx, GemmCoord actualOriShape, uint32_t gatheredKvSTileIdx,
        uint32_t kvSeqlen, uint32_t kvSBaseTile, uint32_t blockShapeY, uint32_t yBlockNumAval, uint32_t yBlockNumRsvd,
        uint32_t &l0ABufId, uint32_t &l0BBufId, Arch::CrossCoreFlag mm1ToSmFlag, float scaleValue = 0.0f,
        const BsaKernelArch35::PackedKvTile *packed = nullptr) {
        using CopyL0CToDst = typename TileCopy_::template CopyL0CToDst<TensorC>;
        CopyL0CToDst copyL0CToDstSub0;
        CopyL0CToDst copyL0CToDstSub1;

        uint32_t rowNum = Arch35MmadOpt::AlignUpPow2<32>(actualOriShape[0]);
        uint32_t embed = actualOriShape[2];
        uint32_t curBaseTileSize = actualOriShape[1];

        auto l1BLayoutTla = tla::MakeLayout<ElementB, LayoutTagL1B>(embed, rowNum);
        auto l1BTensorTla = tla::MakeTensor(l1BTensor[0], l1BLayoutTla, Arch::PositionL1{});

        // P full base tile already on L1
        uint32_t nL1LoopNum = Arch35MmadOpt::LoopNum(curBaseTileSize, l1ATileM);
        uint32_t mL0LoopNum = Arch35MmadOpt::LoopNum(rowNum, L0_TILE_M);
        uint32_t kL0LoopNum = Arch35MmadOpt::LoopNum(embed, L0_TILE_K);
        uint32_t mFixPAligned64 = Arch35MmadOpt::AlignUpPow2<64>(rowNum);
        uint32_t mFixPAligned32 = Arch35MmadOpt::AlignUpPow2<32>(rowNum);

        uint32_t mPerSubCore = mFixPAligned64 / 2;

        bool l1ToL0ANoRepeatFlag = (mL0LoopNum == 1U) && (kL0LoopNum <= L0_STAGES);
        uint32_t l0BBaseBufId = l0BBufId;

        uint32_t nLoopCounterL1 = Arch35MmadOpt::GetCurLoopCounter(gatheredKvSTileIdx, nL1LoopNum);
        uint32_t nL1Offset = 0;
        //原本是mxkxn的矩阵变成了nxkxm;
        for (uint32_t nL1Itr = 0; nL1Itr < nL1LoopNum; nL1Itr++) {
            uint32_t l1TileNAct = (nL1Itr == nL1LoopNum - 1) ? (curBaseTileSize - nL1Offset) : l1ATileM;
            uint32_t l1ABufId = nLoopCounterL1 % l1ABufNum;
            uint32_t l1AEventId = l1ABufId + 1;
            auto l1ALayoutTla = tla::MakeLayout<ElementA, LayoutTagL1A>(l1TileNAct, embed);
            auto l1ATensorTla = tla::MakeTensor(l1ATensor[l1ABufId], l1ALayoutTla, Arch::PositionL1{});
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventId);
            activeKScaleBuf = l1ABufId;
            SparseKL1TileNLoad(gATensor, l1ATensorTla, gSparseBlockIdx, gatheredKvSTileIdx, kvSeqlen, kvSBaseTile,
                blockShapeY, yBlockNumAval, yBlockNumRsvd, l1TileNAct, embed, nL1Offset, packed);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1AEventId);
            uint32_t nL0LoopNum = Arch35MmadOpt::LoopNum(l1TileNAct, L0_TILE_N);
            uint32_t l0CLoopCounter = Arch35MmadOpt::GetCurLoopCounter(nLoopCounterL1, nL0LoopNum);
            uint32_t nL0Offset = 0;
            for (uint32_t nL0Itr = 0; nL0Itr < nL0LoopNum; nL0Itr++) {
                uint32_t l0TileNAct = (nL0Itr == nL0LoopNum - 1) ? (l1TileNAct - nL0Offset) : L0_TILE_N;
                // l0C nbuffer chunked only in n loop
                uint32_t l0CBufId = Arch35MmadOpt::StageId<1>(l0CLoopCounter);
                uint32_t l0CEventId = l0CBufId;
                auto l0CLayoutTla = tla::MakeLayoutL0C(l0TileNAct, mFixPAligned64);
                auto l0CTensorTla = tla::MakeTensor(l0CTensor[l0CBufId], l0CLayoutTla, Arch::PositionL0C{});
                uint32_t mOffset = 0;
                for (uint32_t mL0Itr = 0; mL0Itr < Arch35MmadOpt::LoopBound<staticML0LoopNum>(mL0LoopNum); mL0Itr++) {
                    uint32_t l0TileMAct = (mL0Itr == mL0LoopNum - 1) ? (rowNum - mOffset) : L0_TILE_M;
                    // uint32_t mLoopCounter = GetCurLoopCounter(gatheredKvSTileIdx, mL0LoopNum, mL0Itr);
                    // different m chunks will be concated in the same piece of l0C buffer
                    auto l0CTensorTlaTile =
                        GetTile(l0CTensorTla, tla::MakeCoord(0, mOffset), tla::MakeShape(l0TileNAct, l0TileMAct));
                    uint32_t kOffset = 0;

                    for (uint32_t kL0Itr = 0; kL0Itr < Arch35MmadOpt::LoopBound<staticKL0LoopNum>(kL0LoopNum);
                         kL0Itr++) {
                        uint32_t l0TileKAct = (kL0Itr == kL0LoopNum - 1) ? (embed - kOffset) : L0_TILE_K;
                        uint32_t curL0ABufId = l0ABufId;
                        uint32_t curL0BBufId = l0BBaseBufId ^ (kL0Itr & 1U);
                        uint32_t l0AEventId = curL0ABufId;
                        uint32_t l0BEventId = curL0BBufId + 2;
                        // when L0B buffers wouldn't be reused across the k loop
                        // redundant L0B load caused by m loop can be avoided
                        auto l1ATensorTlaTile = GetTile(
                            l1ATensorTla, tla::MakeCoord(nL0Offset, kOffset), tla::MakeShape(l0TileNAct, l0TileKAct));
                        auto l0ALayoutTla = tla::MakeLayout<ElementA, LayoutTagL0A>(l0TileNAct, l0TileKAct);
                        auto l0ATensorTla = tla::MakeTensor(l0ATensor[curL0ABufId], l0ALayoutTla, Arch::PositionL0A{});

                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventId);
                        if constexpr (QK_MX) {
                            LoadMx(l0ATensor[curL0ABufId], l1ATensor[l1ABufId], l1KScale[l1ABufId], nL0Offset,
                                l0TileNAct, l1TileNAct, embed, kOffset, l0TileKAct);
                        } else {
                            copyL1ToL0A(l0ATensorTla, l1ATensorTlaTile);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0AEventId);
                        if ((nL0Itr == nL0LoopNum - 1) && (mL0Itr == mL0LoopNum - 1) && (kL0Itr == kL0LoopNum - 1)) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1AEventId);
                        }

                        auto l1BTensorTlaTile = GetTile(
                            l1BTensorTla, tla::MakeCoord(kOffset, mOffset), tla::MakeShape(l0TileKAct, l0TileMAct));
                        auto l0BLayoutTla = tla::MakeLayout<ElementB, LayoutTagL0B>(l0TileKAct, l0TileMAct);
                        auto l0BTensorTla = tla::MakeTensor(l0BTensor[curL0BBufId], l0BLayoutTla, Arch::PositionL0B{});

                        if (l1ToL0ANoRepeatFlag && (nL1Itr == 0) && (nL0Itr == 0)) {
                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventId);
                            if constexpr (QK_MX) {
                                LoadMx(l0BTensor[curL0BBufId], l1BTensor[0], l1QScale, mOffset, l0TileMAct, rowNum,
                                    embed, kOffset, l0TileKAct);
                            } else {
                                copyL1ToL0B(l0BTensorTla, l1BTensorTlaTile);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0BEventId);
                        }

                        bool initMmad = (kL0Itr == 0);
                        //uint32_t l0TileMAligned = Arch35MmadOpt::AlignUpPow2<16>(l0TileMAct);
                        uint32_t l0TileNAligned = Arch35MmadOpt::AlignUpPow2<16>(l0TileNAct);
                        if (l1ToL0ANoRepeatFlag && (nL1Itr == 0) && (nL0Itr == 0)) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0BEventId);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0AEventId);
                        if (mL0Itr == 0 && kL0Itr == 0) {
                            // AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventId);
                        }
                        if constexpr (QK_MX) {
                            AscendC::MmadParams p;
                            p.m = l0TileNAligned;
                            p.n = l0TileMAct;
                            p.k = l0TileKAct;
                            p.cmatrixInitVal = initMmad;
                            p.unitFlag = mL0Itr == mL0LoopNum - 1 ? 3 : 2;
                            p.disableGemv = true;
                            AscendC::Mmad(l0CTensorTlaTile.data(),
                                l0ATensor[curL0ABufId].template ReinterpretCast<AscendC::mx_fp8_e4m3_t>(),
                                l0BTensor[curL0BBufId].template ReinterpretCast<AscendC::mx_fp8_e4m3_t>(), p);
                            if ((l0TileNAligned / 16) * (l0TileMAct / 16) < 10) {
                                AscendC::PipeBarrier<PIPE_M>();
                            }
                        } else {
                            tileMmad(l0CTensorTlaTile, l0ATensorTla, l0BTensorTla, l0TileNAligned, l0TileMAct,
                                l0TileKAct, initMmad, mL0Itr == mL0LoopNum - 1 ? 3 : 2);
                        }
                        if (l1ToL0ANoRepeatFlag && (nL1Itr == nL1LoopNum - 1) && (nL0Itr == nL0LoopNum - 1)) {
                            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventId);
                            l0BBufId ^= 1U;
                        }
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventId);
                        l0ABufId ^= 1U;
                        kOffset += L0_TILE_K;
                    }
                    mOffset += L0_TILE_M;
                }
                // fixpipe
                if (nL0Itr == 0) {
                    // reverse crossCoreSync, do fixPipe only after ubCTensor is fully released
                    WaitCrossCoreSync<4, PIPE_FIX>(mm1ToSmFlag);
                }
                //AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0CEventId);
                // AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0CEventId);

                uint32_t nFixPAligned16 = Arch35MmadOpt::AlignUpPow2<16>(l0TileNAct);

                float scale = scaleValue;
                int32_t curBaseTileSizeAligned16 = Arch35MmadOpt::AlignUpPow2<64>(curBaseTileSize);
                AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> intriParams0, intriParams1;
                intriParams0.nSize = 32;
                intriParams0.mSize = nFixPAligned16;
                intriParams0.srcStride = nFixPAligned16;
                intriParams0.dstStride = 32;
                intriParams0.params.srcNdStride = 2 * nFixPAligned16;
                intriParams0.params.dstNdStride = curBaseTileSizeAligned16 * 32;
                intriParams0.params.ndNum = mPerSubCore == 32 ? 1 : 2;
                intriParams0.deqScalar = static_cast<uint64_t>(*reinterpret_cast<int32_t *>(&scale));
                intriParams0.quantPre = QuantMode_t::QF322F16_PRE;
                intriParams0.reluEn = false;
                intriParams0.unitFlag = 3;
                intriParams0.dualDstCtl = 0;
                intriParams0.subBlockId = false;

                intriParams1.nSize = 32;
                intriParams1.mSize = nFixPAligned16;
                intriParams1.srcStride = nFixPAligned16;
                intriParams1.dstStride = 32;
                intriParams1.params.srcNdStride = 2 * nFixPAligned16;
                intriParams1.params.dstNdStride = curBaseTileSizeAligned16 * 32;
                intriParams1.params.ndNum = (mFixPAligned32 == 64 || mFixPAligned32 == 96) ? 1 : 2;
                intriParams1.deqScalar = static_cast<uint64_t>(*reinterpret_cast<int32_t *>(&scale));
                intriParams1.quantPre = QuantMode_t::QF322F16_PRE;
                intriParams1.reluEn = false;
                intriParams1.unitFlag = 3;
                intriParams1.dualDstCtl = 0;
                intriParams1.subBlockId = true;
                constexpr static AscendC::FixpipeConfig CFG_ROW_MAJOR_UB = {AscendC::CO2Layout::ROW_MAJOR, true};
                AscendC::Fixpipe<half, ElementAccumulator, CFG_ROW_MAJOR_UB>(
                    ubCTensor.data()[nL0Itr * L0_TILE_N * 32], l0CTensor[l0CBufId], intriParams0);
                if (rowNum > 32) {
                    AscendC::Fixpipe<half, ElementAccumulator, CFG_ROW_MAJOR_UB>(
                        ubCTensor.data()[nL0Itr * L0_TILE_N * 32], l0CTensor[l0CBufId][mPerSubCore * nFixPAligned16],
                        intriParams1);
                }

                // AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventId);
                l0CLoopCounter++;
                nL0Offset += L0_TILE_N;
            }
            nLoopCounterL1++;
            nL1Offset += l1ATileM;
        }
        // crossCoreSync after all fixPipe move
        SetCrossCoreSync<4, PIPE_FIX>(mm1ToSmFlag);
    }

  protected:
    AscendC::LocalTensor<uint8_t> l1QScale;
    AscendC::LocalTensor<uint8_t> l1KScale[MAX_L1_STAGES];
    AscendC::GlobalTensor<uint8_t> gmQScale;
    AscendC::GlobalTensor<uint8_t> gmKScale;
    uint32_t qScaleHeadStride = 1;
    uint32_t kScaleHeadStride = 1;
    uint32_t activeKScaleBuf = 0;
    /// Data members
    AscendC::LocalTensor<ElementA> l1ATensor[MAX_L1_STAGES];
    AscendC::LocalTensor<ElementB> l1BTensor[MAX_L1_STAGES];
    AscendC::LocalTensor<ElementA> l0ATensor[L0_STAGES];
    AscendC::LocalTensor<ElementB> l0BTensor[L0_STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensor[L0_STAGES];

    TileMmad tileMmad;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;

    uint32_t l1ATileM;
    uint32_t l1BTileN;
    uint32_t l1ATileK;
    uint32_t l1BTileK;
    uint32_t l1ABufNum;
    uint32_t l1BBufNum;

    uint32_t l1PPingPongFlag = 0;
    uint32_t l0CPingPongFlag = 0;
    uint32_t l0ABPingPongFlag = 0;
};
////////////////////////////////////////////////////////////////////

} // namespace NpuArch::Gemm::Block
#endif

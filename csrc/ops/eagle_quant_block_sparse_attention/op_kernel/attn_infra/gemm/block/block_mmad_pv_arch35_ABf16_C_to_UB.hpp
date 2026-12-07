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
 * @brief matmul implementation for single p&v base tile
 * This implementation is designed for the following senario:
 * A full p base tile is loaded to L1 from UB, no workspace transit
 * A full v base tile is loaded to L1 from GM，relavent instructions launched before p base tile crossCore wait
 * A full p*v base tile is loaded to UB from l0C, no workspace transit
 */
#ifndef GEMM_BLOCK_PV_ARCH35_ABF16_C2UB_HPP
#define GEMM_BLOCK_PV_ARCH35_ABF16_C2UB_HPP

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

struct Mm2L1TileHelper {
    uint32_t mm2L1TileM;
    uint32_t mm2L1TileN;
    uint32_t mm2L1TileKLeft;
    uint32_t mm2L1TileKRight;
    uint32_t pL1BufNum;
    uint32_t vL1BufNum;

    __aicore__ inline Mm2L1TileHelper() {}

    __aicore__ inline Mm2L1TileHelper(uint32_t m, uint32_t n, uint32_t kl, uint32_t kr, uint32_t pbn, uint32_t vbn)
        : mm2L1TileM(m), mm2L1TileN(n), mm2L1TileKLeft(kl), mm2L1TileKRight(kr), pL1BufNum(pbn), vL1BufNum(vbn) {}
};

template <bool MX> struct BsaPVMxState {};

template <> struct BsaPVMxState<true> {
    AscendC::LocalTensor<uint8_t> pScale;
    AscendC::LocalTensor<uint8_t> vScale[3];
    AscendC::GlobalTensor<uint8_t> gmVScale;
    uint32_t scaleHeadStride;
    uint32_t activeVScaleBuf;
};

template <bool MX, class L1TileShape_, class L0TileShape_, class ElementA_, class ElementB_, class ElementC_,
    class ElementBias_, class TileCopy_, class TileMmad_>
struct BlockMmadTla<MmadAtlasA5BsaPVPolicy<MX>, L1TileShape_, L0TileShape_, ElementA_, ElementB_, ElementC_,
    ElementBias_, TileCopy_, TileMmad_> : private BsaPVMxState<MX> {
  public:
    using DispatchPolicy = MmadAtlasA5BsaPVPolicy<MX>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using TileCopy = TileCopy_;
    using ElementA = ElementA_;
    using ElementB = ElementB_;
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
    static constexpr uint32_t VSDB_BUF_NUM = 2;
    static constexpr uint32_t VSDB_BUF_SIZE = 256 * sizeof(uint64_t);
    static constexpr bool enFixpipeDequant = false;

    __aicore__ inline BlockMmadTla(
        Arch::Resource<ArchTag> &resource, uint32_t l1BufAddrStart, Mm2L1TileHelper &mm2L1TileHelper) {
        l1ATileM = mm2L1TileHelper.mm2L1TileM;
        l1BTileN = mm2L1TileHelper.mm2L1TileN;
        l1ATileK = mm2L1TileHelper.mm2L1TileKLeft;
        l1BTileK = mm2L1TileHelper.mm2L1TileKRight;
        l1ABufNum = mm2L1TileHelper.pL1BufNum;
        l1BBufNum = mm2L1TileHelper.vL1BufNum;
        for (uint32_t i = 0; i < l1ABufNum; i++) {
            l1ATensor[i] = resource.l1Buf.template GetBufferByByte<ElementA>(
                l1BufAddrStart + l1ATileM * l1ATileK * sizeof(ElementA) * i);
        }
        for (uint32_t i = 0; i < l1BBufNum; i++) {
            l1BTensor[i] = resource.l1Buf.template GetBufferByByte<ElementB>(l1BufAddrStart +
                l1ATileM * l1ATileK * sizeof(ElementA) * l1ABufNum + l1BTileK * l1BTileN * sizeof(ElementB) * i);
        }
        for (uint32_t i = 0; i < L0_STAGES; i++) {
            l0ATensor[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_PINGPONG_BUF_SIZE * i);
            l0BTensor[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_PINGPONG_BUF_SIZE * i);
            l0CTensor[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(
                L0C_HALF_BUF_SIZE + L0C_PINGPONG_BUF_SIZE * i);
        }
        uint32_t vsdbL1AddrStart = ArchTag::L1_SIZE - VSDB_BUF_NUM * VSDB_BUF_SIZE;
        for (uint32_t i = 0; i < VSDB_BUF_NUM; i++) {
            l1VSDBTensor[i] = resource.l1Buf.template GetBufferByByte<uint64_t>(vsdbL1AddrStart + VSDB_BUF_SIZE * i);
        }
        if constexpr (MX) {
            uint32_t scaleStart = l1BufAddrStart + l1ATileM * l1ATileK * l1ABufNum + l1BTileK * l1BTileN * l1BBufNum;
            this->pScale = resource.l1Buf.template GetBufferByByte<uint8_t>(scaleStart);
            uint32_t pScaleBytes = l1ATileM * l1ATileK / 32;
            for (uint32_t i = 0; i < l1BBufNum; ++i) {
                this->vScale[i] = resource.l1Buf.template GetBufferByByte<uint8_t>(
                    scaleStart + pScaleBytes + i * l1BTileK * l1BTileN / 32);
            }
            // E8M0 0x7f represents one. The final O denominator carries the P multiplier.
            AscendC::InitConstValueParams<uint16_t> fill(1, pScaleBytes / 32, 0, 0x7f7f);
            AscendC::Fill(this->pScale.template ReinterpretCast<uint16_t>(), fill);
        }
    }

    __aicore__ inline void SetMxScales(AscendC::GlobalTensor<uint8_t> scales, uint32_t headStride) {
        if constexpr (MX) {
            this->gmVScale = scales;
            this->scaleHeadStride = headStride;
        }
    }

    // Both operands use transposed data loads; scales are already [D/16, K/64, 16, 2].
    template <class TensorDst>
    __aicore__ inline void LoadMx(TensorDst dst, AscendC::LocalTensor<ElementA> src,
        AscendC::LocalTensor<uint8_t> scales, uint32_t outerOffset, uint32_t outerCount, uint32_t fullK,
        uint32_t kOffset, uint32_t kCount, uint32_t scaleK) {
        AscendC::LoadData2DParamsV2 data;
        data.mStartPosition = kOffset / 16;
        data.kStartPosition = outerOffset / 32;
        data.mStep = ((kCount + 63) / 64) * 4;
        data.kStep = (outerCount + 31) / 32;
        data.srcStride = (fullK + 15) / 16;
        data.dstStride = (outerCount + 15) / 16;
        data.ifTranspose = true;
        AscendC::LoadData2DMxParams mx;
        mx.xStartPosition = outerOffset / 16;
        mx.yStartPosition = kOffset / 64;
        mx.xStep = (outerCount + 15) / 16;
        mx.yStep = (kCount + 63) / 64;
        mx.srcStride = scaleK / 64;
        mx.dstStride = (kCount + 63) / 64;
        AscendC::LoadData(dst.template ReinterpretCast<AscendC::mx_fp8_e4m3_t>(),
            src.template ReinterpretCast<fp8_e4m3fn_t>(), scales.template ReinterpretCast<AscendC::fp8_e8m0_t>(), data,
            mx);
    }

    /// Destructor
    __aicore__ inline ~BlockMmadTla() {}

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

    template <class TensorB, class TensorL1B>
    __aicore__ inline void SparseVBaseTileL1FullLoad(TensorB &gBTensor, TensorL1B &l1BTensorTla,
        AscendC::GlobalTensor<int32_t> gSparseBlockIdx, uint32_t gatheredKvSTileIdx, uint32_t kvSeqlen,
        uint32_t kvSBaseTile, uint32_t blockShapeY, uint32_t yBlockNumAval, uint32_t yBlockNumRsvd,
        uint32_t curBaseTileSize, uint32_t embed) {
        using CopyGmToL1B = typename TileCopy_::template CopyGmToL1B<TensorB>;
        CopyGmToL1B copyGmToL1B;
        uint32_t baseTileStartOffset = gatheredKvSTileIdx * kvSBaseTile;
        uint32_t baseTileEndOffset = baseTileStartOffset + curBaseTileSize;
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

        while (dealtLenAccum < curBaseTileSize && gatheredYBlockIdx < yBlockNumRsvd && oriYBlockIdx < yBlockNumAval &&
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
            auto l1BTensorTlaTile =
                GetTile(l1BTensorTla, tla::MakeCoord(dealtLenAccum, 0), tla::MakeShape(curDealtLen, embed));
            auto gBTensorTlaTile =
                GetTile(gBTensor, tla::MakeCoord(oriStartOffset, 0), tla::MakeShape(curDealtLen, embed));
            copyGmToL1B(l1BTensorTlaTile, gBTensorTlaTile);
            if constexpr (MX) {
                // One half carries the two adjacent E8M0 scales for 64 sequence elements.
                auto pairs = this->gmVScale.template ReinterpretCast<half>();
                AscendC::Nd2NzParams p;
                p.ndNum = 1;
                p.nValue = (curDealtLen + 63) / 64;
                p.dValue = embed;
                p.srcNdMatrixStride = 0;
                p.srcDValue = this->scaleHeadStride * embed;
                p.dstNzC0Stride = l1BTileK / 64;
                p.dstNzNStride = 1;
                p.dstNzMatrixStride = 0;
                AscendC::DataCopy(
                    this->vScale[this->activeVScaleBuf][dealtLenAccum / 64 * 32].template ReinterpretCast<half>(),
                    pairs[(oriStartOffset / 64) * this->scaleHeadStride * embed], p);
            }
            // 为下一次循环刷新循环变量
            dealtLenAccum += curDealtLen;
            gatheredStartOffset += curDealtLen;
            gatheredYBlockIdx = gatheredStartOffset / blockShapeY;
            yBlockInnerStartOffset = gatheredStartOffset % blockShapeY;
            if (dealtLenAccum < curBaseTileSize) {
                // 防止最后一次循环之后对GM的访问越界引发硬件error
                oriYBlockIdx = gSparseBlockIdx.GetValue(gatheredYBlockIdx);
                oriStartOffset = oriYBlockIdx * blockShapeY + yBlockInnerStartOffset;
            }
        }
    }

    template <int staticML0LoopNum = Arch35MmadOpt::DYNAMIC_LOOP, int staticNL0LoopNum = Arch35MmadOpt::DYNAMIC_LOOP,
        class TensorB, class TensorC>
    __aicore__ inline void operator()(TensorB &gBTensor, TensorC &ubCTensor,
        AscendC::GlobalTensor<int32_t> gSparseBlockIdx, GemmCoord actualOriShape, uint32_t gatheredKvSTileIdx,
        uint32_t kvSeqlen, uint32_t kvSBaseTile, uint32_t blockShapeY, uint32_t yBlockNumAval, uint32_t yBlockNumRsvd,
        uint32_t &l0ABufId, uint32_t &l0BBufId, Arch::CrossCoreFlag smToMm2Flag, Arch::CrossCoreFlag mm2ToReFlag) {
        struct EmptyTensor {};
        EmptyTensor dummyVS;
        this->operator()<0, staticML0LoopNum, staticNL0LoopNum>(gBTensor, ubCTensor, dummyVS, gSparseBlockIdx,
            actualOriShape, gatheredKvSTileIdx, kvSeqlen, kvSBaseTile, blockShapeY, yBlockNumAval, yBlockNumRsvd,
            l0ABufId, l0BBufId, smToMm2Flag, mm2ToReFlag);
    }

    template <int quant_mode, int staticML0LoopNum = Arch35MmadOpt::DYNAMIC_LOOP,
        int staticNL0LoopNum = Arch35MmadOpt::DYNAMIC_LOOP, class TensorB, class TensorC, class TensorVS>
    __aicore__ inline void operator()(TensorB &gBTensor, TensorC &ubCTensor, TensorVS &gVSTensor,
        AscendC::GlobalTensor<int32_t> gSparseBlockIdx, GemmCoord actualOriShape, uint32_t gatheredKvSTileIdx,
        uint32_t kvSeqlen, uint32_t kvSBaseTile, uint32_t blockShapeY, uint32_t yBlockNumAval, uint32_t yBlockNumRsvd,
        uint32_t &l0ABufId, uint32_t &l0BBufId, Arch::CrossCoreFlag smToMm2Flag, Arch::CrossCoreFlag mm2ToReFlag) {
        using CopyL0CToDst = typename TileCopy_::template CopyL0CToDst<TensorC>;
        CopyL0CToDst copyL0CToDst;

        uint32_t rowNum = actualOriShape[0];
        uint32_t embed = actualOriShape[1];
        uint32_t curBaseTileSize = actualOriShape[2];

        uint32_t l1BBufId = gatheredKvSTileIdx % l1BBufNum;
        uint32_t l1BEventId = l1BBufId + 3;
        uint32_t l1ABufId = gatheredKvSTileIdx % l1ABufNum;

        uint32_t vStorageRows = curBaseTileSize;
        if constexpr (MX) {
            vStorageRows = Arch35MmadOpt::AlignUpPow2<64>(curBaseTileSize);
        }
        auto l1BLayoutTla = tla::MakeLayout<ElementB, LayoutTagL1B>(vStorageRows, embed);
        auto l1BTensorTla = tla::MakeTensor(l1BTensor[l1BBufId], l1BLayoutTla, Arch::PositionL1{});
        auto l1ALayoutTla = tla::MakeLayout<ElementA, LayoutTagL1A>(rowNum, curBaseTileSize);
        auto l1ATensorTla = tla::MakeTensor(l1ATensor[l1ABufId], l1ALayoutTla, Arch::PositionL1{});
        // load V full base tile to L1 before crossCoreSync
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventId);
        if constexpr (MX) {
            this->activeVScaleBuf = l1BBufId;
            if (curBaseTileSize < vStorageRows) {
                // ND2NZ copies only the valid V rows. MX loads consume a full 64-row group.
                const uint32_t firstRow = curBaseTileSize / 16 * 16;
                AscendC::InitConstValueParams<uint16_t> pad(embed / 32, vStorageRows - firstRow, firstRow, 0);
                AscendC::Fill(l1BTensor[l1BBufId][firstRow * 32].template ReinterpretCast<uint16_t>(), pad);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
        }
        SparseVBaseTileL1FullLoad(gBTensor, l1BTensorTla, gSparseBlockIdx, gatheredKvSTileIdx, kvSeqlen, kvSBaseTile,
            blockShapeY, yBlockNumAval, yBlockNumRsvd, curBaseTileSize, embed);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BEventId);
        // fwd crossCoreSync from online sm to mm2
        WaitCrossCoreSync<4, PIPE_MTE1>(smToMm2Flag);
        // P full base tile already on L1
        uint32_t mL0LoopNum = Arch35MmadOpt::LoopNum(rowNum, L0_TILE_M);
        uint32_t nL0LoopNum = Arch35MmadOpt::LoopNum(embed, L0_TILE_N);
        uint32_t kL0LoopNum = Arch35MmadOpt::LoopNum(curBaseTileSize, L0_TILE_K);
        uint32_t mFixPAligned8 = Arch35MmadOpt::AlignUpPow2<8>(rowNum);
        // while splitting the base tile OTmp to 2 AIVs,
        // the order of the elements in each column is expected to be preserved,
        // which means a column in l0C cannot be chunked and processed by dualMode FixPipe seperately.
        // therefore, FixPipe won't launch until each portion(chunked only by columns, based on nbuffer strategy)
        // of the base tile is ready on l0C
        uint32_t nLoopCounter = Arch35MmadOpt::GetCurLoopCounter(gatheredKvSTileIdx, nL0LoopNum);
        uint32_t nOffset = 0;
        for (uint32_t nL0Itr = 0; nL0Itr < Arch35MmadOpt::LoopBound<staticNL0LoopNum>(nL0LoopNum); nL0Itr++) {
            uint32_t l0TileNAct = (nL0Itr == nL0LoopNum - 1) ? (embed - nOffset) : L0_TILE_N;
            // l0C nbuffer chunked only in n loop
            uint32_t l0CLoopCounter = nLoopCounter;
            uint32_t l0CBufId = Arch35MmadOpt::StageId<L0_STAGES>(l0CLoopCounter);
            // uint32_t l0CEventId = l0CBufId;
            uint32_t l0CEventId = l0CBufId + 2;
            auto l0CLayoutTla = tla::MakeLayoutL0C(rowNum, l0TileNAct);
            auto l0CTensorTla = tla::MakeTensor(l0CTensor[l0CBufId], l0CLayoutTla, Arch::PositionL0C{});
            uint32_t mOffset = 0;
            for (uint32_t mL0Itr = 0; mL0Itr < Arch35MmadOpt::LoopBound<staticML0LoopNum>(mL0LoopNum); mL0Itr++) {
                uint32_t l0TileMAct = (mL0Itr == mL0LoopNum - 1) ? (rowNum - mOffset) : L0_TILE_M;
                // uint32_t mLoopCounter = GetCurLoopCounter(gatheredKvSTileIdx, mL0LoopNum, mL0Itr);
                // different m chunks will be concated in the same piece of l0C buffer
                auto l0CTensorTlaTile =
                    GetTile(l0CTensorTla, tla::MakeCoord(mOffset, 0), tla::MakeShape(l0TileMAct, l0TileNAct));
                uint32_t kOffset = 0;
                for (uint32_t kL0Itr = 0; kL0Itr < kL0LoopNum; kL0Itr++) {
                    uint32_t l0TileKAct = (kL0Itr == kL0LoopNum - 1) ? (curBaseTileSize - kOffset) : L0_TILE_K;
                    uint32_t curL0ABufId = l0ABufId;
                    uint32_t curL0BBufId = l0BBufId;
                    uint32_t l0AEventId = curL0ABufId;
                    uint32_t l0BEventId = curL0BBufId + 2;
                    // when L0B buffers wouldn't be reused across the k loop
                    // redundant L0B load caused by m loop can be avoided
                    auto l1BTensorTlaTile =
                        GetTile(l1BTensorTla, tla::MakeCoord(kOffset, nOffset), tla::MakeShape(l0TileKAct, l0TileNAct));
                    auto l0BLayoutTla = tla::MakeLayout<ElementB, LayoutTagL0B>(l0TileKAct, l0TileNAct);
                    auto l0BTensorTla = tla::MakeTensor(l0BTensor[curL0BBufId], l0BLayoutTla, Arch::PositionL0B{});

                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0BEventId);
                    if constexpr (MX) {
                        LoadMx(l0BTensor[curL0BBufId], l1BTensor[l1BBufId], this->vScale[l1BBufId], nOffset, l0TileNAct,
                            vStorageRows, kOffset, l0TileKAct, l1BTileK);
                    } else {
                        copyL1ToL0B(l0BTensorTla, l1BTensorTlaTile);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0BEventId);

                    if ((mL0Itr == mL0LoopNum - 1) && (nL0Itr == nL0LoopNum - 1) && (kL0Itr == kL0LoopNum - 1)) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BEventId);
                    }

                    auto l1ATensorTlaTile =
                        GetTile(l1ATensorTla, tla::MakeCoord(mOffset, kOffset), tla::MakeShape(l0TileMAct, l0TileKAct));
                    auto l0ALayoutTla = tla::MakeLayout<ElementA, LayoutTagL0A>(l0TileMAct, l0TileKAct);
                    auto l0ATensorTla = tla::MakeTensor(l0ATensor[curL0ABufId], l0ALayoutTla, Arch::PositionL0A{});

                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0AEventId);
                    if constexpr (MX) {
                        LoadMx(l0ATensor[curL0ABufId], l1ATensor[l1ABufId], this->pScale, mOffset, l0TileMAct,
                            Arch35MmadOpt::AlignUpPow2<64>(curBaseTileSize), kOffset, l0TileKAct, l1ATileK);
                    } else {
                        copyL1ToL0A(l0ATensorTla, l1ATensorTlaTile);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0AEventId);
                    // reverse crossCoreSync for P
                    if ((mL0Itr == mL0LoopNum - 1) && (nL0Itr == nL0LoopNum - 1) && (kL0Itr == kL0LoopNum - 1)) {
                        SetCrossCoreSync<4, PIPE_MTE1>(smToMm2Flag);
                    }

                    bool initMmad = (kL0Itr == 0);
                    uint32_t l0TileMAligned = Arch35MmadOpt::AlignUpPow2<16>(l0TileMAct);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0AEventId);

                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0BEventId);

                    if (mL0Itr == 0 && kL0Itr == 0) {
                        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CEventId);
                    }

                    if constexpr (MX) {
                        AscendC::MmadParams p;
                        p.m = l0TileMAligned;
                        p.n = l0TileNAct;
                        p.k = Arch35MmadOpt::AlignUpPow2<64>(l0TileKAct);
                        p.cmatrixInitVal = initMmad;
                        p.disableGemv = true;
                        AscendC::Mmad(l0CTensorTlaTile.data(),
                            l0ATensor[curL0ABufId].template ReinterpretCast<AscendC::mx_fp8_e4m3_t>(),
                            l0BTensor[curL0BBufId].template ReinterpretCast<AscendC::mx_fp8_e4m3_t>(), p);
                        if ((l0TileMAligned / 16) * (l0TileNAct / 16) < 10) {
                            AscendC::PipeBarrier<PIPE_M>();
                        }
                    } else {
                        tileMmad(l0CTensorTlaTile, l0ATensorTla, l0BTensorTla, l0TileMAligned, l0TileNAct, l0TileKAct,
                            initMmad);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0AEventId);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0BEventId);
                    l0ABufId ^= 1U;
                    l0BBufId ^= 1U;
                    kOffset += L0_TILE_K;
                }
                mOffset += L0_TILE_M;
            }
            // fixpipe
            if (nL0Itr == 0) {
                // reverse crossCoreSync, do fixPipe only after ubCTensor is fully released
                WaitCrossCoreSync<4, PIPE_FIX>(mm2ToReFlag);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0CEventId);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0CEventId);
            // 需要kernel传输ubCTensor的时候确保其shape的m，n是满足32B（8个32位元素）对齐的
            // rounded up by 8 and splited in half to each AIV
            // valid rows in AIV0: [0, mFixPAligned8 / 2 - 1]
            // valid rows in AIV1: [mFixPAligned8 / 2, rowNum - 1]
            uint32_t nFixPAligned8 = Arch35MmadOpt::AlignUpPow2<8>(l0TileNAct);
            auto ubCTensorTlaTile =
                GetTile(ubCTensor, tla::MakeCoord(0, nOffset), tla::MakeShape(mFixPAligned8, nFixPAligned8));
            copyL0CToDst(ubCTensorTlaTile, l0CTensorTla);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CEventId);
            nLoopCounter++;
            nOffset += L0_TILE_N;
        }
        // crossCoreSync after all fixPipe move
        SetCrossCoreSync<4, PIPE_FIX>(mm2ToReFlag);
    }

  protected:
    /// Data members
    AscendC::LocalTensor<ElementA> l1ATensor[MAX_L1_STAGES];
    AscendC::LocalTensor<ElementB> l1BTensor[MAX_L1_STAGES];
    AscendC::LocalTensor<uint64_t> l1VSDBTensor[VSDB_BUF_NUM];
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
    uint32_t l1VSdbSel = 0;
};
////////////////////////////////////////////////////////////////////

} // namespace NpuArch::Gemm::Block
#endif

/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#ifndef ADA_BLOCK_SPARSE_ATTENTION_V2_H
#define ADA_BLOCK_SPARSE_ATTENTION_V2_H
#include "ada_block_sparse_attention_v2_base.h"

#define DCCI(gm) \
    do { \
        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, \
            AscendC::DcciDst::CACHELINE_OUT>(gm); \
    } while (0)

using namespace matmul;
template <typename ADA_BSAT> class SparsePFAS1s2Bns1X910V2 : public SparsePFAS1s2Bns1X910V2Base<ADA_BSAT> {
  public:
    using FT = float;
    using T = typename ADA_BSAT::inputType;
    using K_T = typename ADA_BSAT::kInputType;
    using V_T = typename ADA_BSAT::vInputType;
    using O = typename ADA_BSAT::outputType;
    using mmBiasType = T;
    static constexpr bool FAST = ADA_BSAT::calcMode == Mode::HighPerformance;
    using mmOutputType = T;
    using computeType = half;
    using mm2OutputType = float;
    static constexpr FT BOOL_ATTEN_MASK_SCALAR_VALUE = -1000000000000.0f;
    static constexpr uint64_t SYNC_MODE2 = 2;
    static constexpr uint64_t SYNC_V0_C1_FLAG = 6;
    static constexpr uint64_t SYNC_C1_V1_FLAG = 7;
    static constexpr uint64_t SYNC_V1_C2_FLAG = 8;
    static constexpr uint64_t SYNC_C2_V2_FLAG = 9;

    static constexpr uint32_t MAX_BLOCK_SIZE = 128;
    static constexpr uint32_t MSG_SIZE = 16;
    constexpr static uint32_t FP32_BLOCK_ELEMENT_NUM = 8;
    constexpr static bool EVEN_SPARSE = true;
    constexpr static bool USE_SPARSE_INDEX = ADA_BSAT::useSparseIndex;

    __aicore__ inline SparsePFAS1s2Bns1X910V2(){};
    __aicore__ inline void Process();

  protected:
    __aicore__ inline void ColumnMax16(LocalTensor<computeType> dstUb, LocalTensor<computeType> srcUb,
        uint32_t dealRowCount, uint32_t columnCount, uint32_t start = 128, uint32_t stop = 1) {
        uint32_t mask;
        for (mask = start; mask >= stop; mask = mask / 2) {
            if (dealRowCount & mask) {
                break;
            }
        }
        if (mask >= stop) {
            if (dealRowCount > mask) {
                Max(srcUb, srcUb, srcUb[mask * columnCount], (dealRowCount - mask) * columnCount);
                pipe_barrier(PIPE_V);
            }
            for (uint32_t i = mask >> 1; i >= stop; i >>= 1) {
                const auto &res = i / 2 < stop ? dstUb : srcUb;
                Max(res, srcUb, srcUb[i * columnCount], i * columnCount);
                pipe_barrier(PIPE_V);
            }
        }
    }

    __aicore__ inline void SoftmaxComputeFP16Nz(const LocalTensor<half> &inputUb, const LocalTensor<half> &softmaxMaxUb,
        const LocalTensor<float> &softmaxExpMaxUb, const LocalTensor<half> &tmpUb, int32_t dealRowCount /*align 16 */,
        uint32_t columnCount /*aligned 16 */, uint32_t actcolumnCount, const half maskValue, bool update) {
        const auto &maxRes = tmpUb[2048];
        using CT = half;
        constexpr int32_t FP16_ONE_BLOCK_SIZE = 16, FP32_ONE_BLOCK_SIZE = 8;
        constexpr int32_t ONE_REP_SIZE = 256 / sizeof(CT);
        constexpr uint8_t ONE_REP_BLKS = 8;
        auto col16 = Align<uint32_t>(actcolumnCount, BLOCK_CUBE);
        if (actcolumnCount < col16) { /*align 16*/
            const uint32_t start = col16 - FP16_ONE_BLOCK_SIZE;
            uint64_t tailMask[2] = {(0xffffULL << (actcolumnCount - start)) & 0xffffULL, 0};
            Duplicate(inputUb[start * dealRowCount], maskValue, tailMask, static_cast<uint8_t>(dealRowCount), 1, 1);
        }
        pipe_barrier(PIPE_V);
        SetMaskNorm();
        ResetMask();
        int32_t totTimes = columnCount * dealRowCount / ONE_REP_SIZE;
        BlockReduceMax<CT, false>(
            tmpUb, inputUb, static_cast<uint8_t>(totTimes > 255 ? 254 : totTimes), MASK_PLACEHOLDER, 1, 1, 8);
        if (totTimes > 255) {
            BlockReduceMax<CT, false>(tmpUb[8 * 254], inputUb[254 * ONE_REP_SIZE], static_cast<uint8_t>(totTimes - 254),
                MASK_PLACEHOLDER, 1, 1, 8);
        }
        pipe_barrier(PIPE_V);
        ColumnMax16(update ? maxRes : softmaxMaxUb, tmpUb, columnCount / FP16_ONE_BLOCK_SIZE, dealRowCount);
        if (update) {
            SetMaskNorm();
            SetVectorMask<half>(0ULL, (dealRowCount >= 64) ? ~0ULL : (1ULL << dealRowCount) - 1ULL);
            Max<half, false>(maxRes, softmaxMaxUb, maxRes, MASK_PLACEHOLDER, 1, {1, 1, 1, 8, 8, 8});
            pipe_barrier(PIPE_V); //* x_max = max(x_max, inmax)
            Sub<half, false>(softmaxMaxUb, softmaxMaxUb, maxRes, MASK_PLACEHOLDER, 1, {1, 1, 1, 8, 8, 8});
            pipe_barrier(PIPE_V); // * inmax - xmax
            Exp<half, false>(tmpUb, softmaxMaxUb, MASK_PLACEHOLDER, 1, {1, 1, 8, 8});
            pipe_barrier(PIPE_V);
            Adds<half, half, false>(softmaxMaxUb, maxRes, (half)0, MASK_PLACEHOLDER, 1, {1, 1, 8, 8});
            Cast<FT, half, false>(softmaxExpMaxUb, tmpUb, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1, {1, 1, 8, 4});
            pipe_barrier(PIPE_V);
        }
        Brcb(tmpUb, softmaxMaxUb, static_cast<uint8_t>((dealRowCount + 7) / 8), {1, 8});
        pipe_barrier(PIPE_V);
        SetMaskNorm();
        ResetMask();
        for (auto i = 0; i < dealRowCount / ONE_REP_BLKS; i++) {
            Sub<half, false>(inputUb[i * ONE_REP_SIZE], inputUb[i * ONE_REP_SIZE], tmpUb[i * ONE_REP_SIZE],
                MASK_PLACEHOLDER,
                static_cast<uint8_t>(columnCount / FP16_ONE_BLOCK_SIZE), // 128
                {1, 1, 1, (uint8_t)dealRowCount, (uint8_t)dealRowCount, 0});
        }
        pipe_barrier(PIPE_V);
        Exp(inputUb, inputUb, dealRowCount * columnCount);
    }

    __aicore__ inline void ExtraMask(
        int32_t souterSize, uint32_t actColCount, int ubPingpong, bool oddBlock, half maskValue) {
        if constexpr (!EVEN_SPARSE) {
            return;
        }
        if (oddBlock) {
            auto colOffset = (actColCount - 1) / this->sparseBlockSize - 1;
            Duplicate(this->mmResUb[ubPingpong][souterSize * colOffset * this->sparseBlockSize], maskValue,
                this->sparseBlockSize * souterSize);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ inline void MaskCausalDiagonal(
        const LocalTensor<half> &scores, int32_t rows, int32_t firstQueryRow, uint32_t activeCols, half maskValue) {
        // NZ packs 16 adjacent keys per row. The diagonal is the last real block,
        // also when an odd count inserts a dummy block immediately before it.
        const uint32_t diagonalStart = (activeCols - 1) / this->sparseBlockSize * this->sparseBlockSize;
        for (uint32_t key = 0; diagonalStart + key < activeCols; key += BLOCK_CUBE) {
            const auto group = scores[(diagonalStart + key) * rows];
            const int32_t distance = static_cast<int32_t>(key) - firstQueryRow;
            const int32_t fullRows = distance <= 0 ? 0 : (distance < rows ? distance : rows);
            if (fullRows > 0) {
                Duplicate(group, maskValue, fullRows * BLOCK_CUBE);
            }
            for (int32_t row = fullRows; row < rows; ++row) {
                const int32_t visible = firstQueryRow + row - static_cast<int32_t>(key) + 1;
                if (visible >= BLOCK_CUBE) {
                    break;
                }
                uint64_t futureMask[2] = {(0xffffULL << visible) & 0xffffULL, 0};
                Duplicate(group[row * BLOCK_CUBE], maskValue, futureMask, 1, 1, 1);
            }
        }
        pipe_barrier(PIPE_V);
    }

    __aicore__ inline void PrepareBmm2Weights(const LocalTensor<half> &weights, uint32_t elements) {
        if constexpr (IsSameType<V_T, bfloat16_t>::value) {
            // BMM1 writes FP16 logits. Round the softmax weights to the input type of P * V.
            const auto fp32 = this->tmpBuff.template Get<float>();
            const auto bf16 = weights.template ReinterpretCast<bfloat16_t>();
            const uint32_t capacity = fp32.GetSize();
            for (uint32_t offset = 0; offset < elements; offset += capacity) {
                const uint32_t n = elements - offset < capacity ? elements - offset : capacity;
                Cast(fp32, weights[offset], RoundMode::CAST_NONE, n);
                pipe_barrier(PIPE_V);
                Cast(bf16[offset], fp32, RoundMode::CAST_RINT, n);
                pipe_barrier(PIPE_V);
            }
        }
    }

    __aicore__ inline void Res1VecCompute(uint32_t singleProcessSOuterSize, uint32_t colCount, uint32_t actColCount,
        int32_t gmPingpong, bool isLastBlockCausalDiag, bool isFirstInnerIter, bool isLastInnerIter, bool oddBlock) {
        int32_t souterOffsetEnd = (singleProcessSOuterSize + 1) / 2;
        souterOffsetEnd = Align<int32_t>(souterOffsetEnd, BLOCK_CUBE);
        int32_t souterOffsetStart = this->subIdx == 0 ? 0 : souterOffsetEnd;
        int32_t m = Align<int32_t>(singleProcessSOuterSize, BLOCK_CUBE);
        souterOffsetEnd = this->subIdx == 0 ? souterOffsetEnd : m; // align16
        if (unlikely(souterOffsetEnd <= souterOffsetStart)) {
            return;
        }
        PrepareSoftmax(colCount, actColCount, souterOffsetEnd - souterOffsetStart);
        const auto maskValue = static_cast<computeType>(-__builtin_inff());
        int ubPingpong = 0;
        WaitFlag<HardEvent::MTE3_MTE2>(this->bmm1ResCopyOutEvent[ubPingpong]);
        // DataCopyOutBmm1 writes FP16 logits for all supported input types.
        GlobalTensor<half> logits;
        logits.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(this->bmm1ResGmDb[gmPingpong].GetPhyAddr(0)));
        DataCopy(this->mmResUb[ubPingpong], logits[souterOffsetStart * BLOCK_CUBE],
            {static_cast<uint16_t>(colCount / BLOCK_CUBE), (uint16_t)this->softmaxSouterStepLen,
                static_cast<uint16_t>(m - this->softmaxSouterStepLen), 0});
        SetFlag<HardEvent::MTE2_V>(this->bmm1ResCopyInEvent[ubPingpong]);
        for (int32_t souterOffset = souterOffsetStart; souterOffset < souterOffsetEnd;
             souterOffset += this->softmaxSouterStepLen) {
            int32_t remainSouterSize = souterOffsetEnd - souterOffset; // align16
            int32_t souterSize = (remainSouterSize >= this->softmaxSouterStepLen) ? this->softmaxSouterStepLen
                                                                                  : remainSouterSize; // align16/
            souterSize = Align<int32_t>(souterSize, BLOCK_CUBE);
            int32_t nextLeftSouterSize = remainSouterSize - this->softmaxSouterStepLen;
            int32_t nextSouterSize =
                (nextLeftSouterSize >= this->softmaxSouterStepLen) ? this->softmaxSouterStepLen : nextLeftSouterSize;
            // ! souterOffset align 16  no brcb
            auto softmaxMaxUb_ = this->softmaxMaxUb[souterOffset];
            auto softmaxExpUb_ = this->softmaxExpUb[souterOffset];

            WaitFlag<HardEvent::MTE2_V>(this->bmm1ResCopyInEvent[ubPingpong]);
            Muls(this->mmResUb[ubPingpong], this->mmResUb[ubPingpong], static_cast<computeType>(this->scaleValue),
                souterSize * colCount);
            pipe_barrier(PIPE_V);
            if (souterOffset + this->softmaxSouterStepLen < souterOffsetEnd) { //noLastSoftmaxLoop
                WaitFlag<HardEvent::MTE3_MTE2>(this->bmm1ResCopyOutEvent[ubPingpong ^ 1]);
                DataCopy(this->mmResUb[ubPingpong ^ 1],
                    logits[(souterOffset + this->softmaxSouterStepLen) * BLOCK_CUBE],
                    {static_cast<uint16_t>(colCount / BLOCK_CUBE), static_cast<uint16_t>(nextSouterSize),
                        static_cast<uint16_t>(m - nextSouterSize), 0});
                SetFlag<HardEvent::MTE2_V>(this->bmm1ResCopyInEvent[ubPingpong ^ 1]);
            }
            ExtraMask(souterSize, actColCount, ubPingpong, oddBlock, maskValue);
            if (isLastBlockCausalDiag) {
                MaskCausalDiagonal(this->mmResUb[ubPingpong], souterSize, souterOffset, actColCount, maskValue);
            }
            SoftmaxComputeFP16Nz(this->mmResUb[ubPingpong], softmaxMaxUb_, softmaxExpUb_, // softmaxSumUb_,
                this->tmpBuff.template Get<computeType>(), souterSize, colCount, actColCount, maskValue,
                !isFirstInnerIter);
            pipe_barrier(PIPE_V);
            PrepareBmm2Weights(this->mmResUb[ubPingpong], souterSize * colCount);
            this->Bmm1Queue.EnQue(this->mmResUb[ubPingpong]);
            this->Bmm1Queue.DeQue();
            uint16_t dstStride = m - souterSize;
            DataCopy(this->softmaxResGmDb[gmPingpong][souterOffset * BLOCK_CUBE],
                this->mmResUb[ubPingpong].template ReinterpretCast<V_T>(),
                {static_cast<uint16_t>(colCount / BLOCK_CUBE), static_cast<uint16_t>(souterSize), 0, dstStride});
            SetFlag<HardEvent::MTE3_MTE2>(this->bmm1ResCopyOutEvent[ubPingpong]);
            ubPingpong ^= 1;
        }
    }

    __aicore__ inline void PrepareSoftmax(uint32_t softmaxColCount, uint32_t actColCount, int32_t souterSizeVec) {
        constexpr uint32_t NUM_PER_BLOCK = BLOCK_CUBE;
        softmaxColCount = Align<uint32_t>(softmaxColCount, this->sparseBlockSize);
        int32_t minSoftmaxSouterStepLen =
            64 * 1024 / softmaxColCount / sizeof(mmOutputType) / NUM_PER_BLOCK * NUM_PER_BLOCK;
        int32_t len =
            ((minSoftmaxSouterStepLen > souterSizeVec) || (minSoftmaxSouterStepLen == 0) ? souterSizeVec
                                                                                         : minSoftmaxSouterStepLen);
        this->softmaxSouterStepLen = len;
    }

    __aicore__ inline void SInnerLoopFunc(
        int taskPingpong, int sOuterLoopIdx, int32_t sparseBlockCount, int32_t lastSparseBlockId) {
        auto singleProcessSOuterSize = sOuterLoopIdx == this->sOuterBlockNum - 1 ? this->singleProcessSOuterSizeTail
                                                                                 : this->singleProcessSOuterSizeWhole;
        const int32_t computeSize = this->SparseTokenCount(sparseBlockCount, lastSparseBlockId);
        auto innerLoopTimes = (computeSize + this->singleProcessSInnerSize - 1) / this->singleProcessSInnerSize;
        for (auto sInnerLoopIdx = 0; sInnerLoopIdx < innerLoopTimes; sInnerLoopIdx++, this->bmmPingpong ^= 1) {
            bool isLastInnerIter = (sInnerLoopIdx == innerLoopTimes - 1);
            bool isLastBlockCausalDiag = this->causal &&
                (lastSparseBlockId * this->sparseBlockSize == sOuterLoopIdx * this->singleProcessSOuterSizeWhole) &&
                isLastInnerIter;
            auto singleProcessSInnerBmmTail = isLastInnerIter
                ? computeSize - sInnerLoopIdx * this->singleProcessSInnerSize
                : this->singleProcessSInnerSize;
            auto mm1SingleCoreN = Align<uint32_t>(singleProcessSInnerBmmTail, BLOCK_CUBE);
            auto sparseMaskPosOffset = sInnerLoopIdx * this->singleProcessSInnerSize / this->sparseBlockSize;
            CrossCoreWaitFlag(SYNC_C1_V1_FLAG);
            SetFlag<HardEvent::MTE3_MTE2>(this->bmm1ResCopyOutEvent[0]);
            SetFlag<HardEvent::MTE3_MTE2>(this->bmm1ResCopyOutEvent[1]);
            Res1VecCompute(singleProcessSOuterSize, mm1SingleCoreN, singleProcessSInnerBmmTail, this->bmmPingpong,
                isLastBlockCausalDiag, sInnerLoopIdx == 0, isLastInnerIter, (sparseBlockCount & 1) && isLastInnerIter);
            CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(SYNC_V1_C2_FLAG);
            WaitFlag<HardEvent::MTE3_MTE2>(this->bmm1ResCopyOutEvent[0]);
            WaitFlag<HardEvent::MTE3_MTE2>(this->bmm1ResCopyOutEvent[1]);

            if (this->isGlobalFirstCompute) {
                this->isGlobalFirstCompute = false;
                continue;
            }
            CrossCoreWaitFlag(SYNC_C2_V2_FLAG);
            if (sInnerLoopIdx == 0) {
                DivBmm2Res(this->bmmPingpong ^ 1); // last Q tile & last bmm
                this->firstUpdateO = true; // for next iterate
            } else {
                UpdateBmm2Res(this->bmmPingpong ^ 1, singleProcessSOuterSize); // this Q tile & last bmm
                this->firstUpdateO = false;
            }
        }
    }

    __aicore__ inline void ComputeEachCoreSInnerLoop(int bIdx, int taskPingpong) {
        const auto &coord = this->coords[taskPingpong];
        if (bIdx != coord.bIdx) {
            this->GetSingleCoreParam(coord.bIdx);
        }
        SInnerLoopFunc(taskPingpong, coord.sOuterLoopIdx, coord.sparseBlockCount, coord.lastSparseBlockId);
        // The next BMM2 drain writes the result for this completed Q tile.
        this->StoreLastOutParam(taskPingpong);
        if (bIdx != coord.bIdx && bIdx < this->batchSize) {
            this->GetSingleCoreParam(bIdx);
        }
    }

    __aicore__ inline void Bmm2ComputeIterateAll(int bmmPingpong) {
        const auto &param = this->bmmParams[bmmPingpong];
        auto mm1SingleCoreN = Align<uint32_t>(param.singleProcessSInnerBmmTail, BLOCK_CUBE);
        auto m = Align<uint32_t>(param.singleProcessSOuterSize, BLOCK_CUBE);
        this->bmm2.SetOrgShape(
            m, this->headSize + BLOCK_CUBE, mm1SingleCoreN, mm1SingleCoreN, this->headSize + BLOCK_CUBE);
        this->bmm2.SetTensorA(this->softmaxResGmDb[bmmPingpong]);
        this->bmm2.SetTensorB(this->valueGm[param.tensorBCoreOffset]);
        this->bmm2.SetTail(m, this->headSize + BLOCK_CUBE, param.singleProcessSInnerBmmTail);
        this->bmm2.SetSelfDefineData(param.ptr);
        // * PV2 += P*V
        ICachePreLoad(8);
        this->bmm2.template IterateAll<true>(this->bmm2ResGmDb[bmmPingpong], 0, false, false, false);
        this->bmm2.End();
    }

    __aicore__ inline void Bmm1ComputeIterateAll(int bmmPingpong, int sOuterLoopIdx, int s2Idx, int s2LoopCount,
        int s2ComputeSize, int64_t tensorAOffset, int64_t tensorBCoreOffset, uint64_t maskOffset,
        int32_t sparseBlockCount) {
        uint32_t singleProcessSOuterSize = sOuterLoopIdx == this->sOuterBlockNum - 1
            ? this->singleProcessSOuterSizeTail
            : this->singleProcessSOuterSizeWhole;
        bool finally = s2Idx == s2LoopCount - 1;
        auto singleProcessSInnerBmmTail =
            finally ? s2ComputeSize - s2Idx * this->singleProcessSInnerSize : this->singleProcessSInnerSize;
        auto mm1SingleCoreN = Align<uint32_t>(singleProcessSInnerBmmTail, BLOCK_CUBE);
        auto m = Align<uint32_t>(singleProcessSOuterSize, BLOCK_CUBE);
        this->bmm1.SetOrgShape(m, mm1SingleCoreN, this->headSize, this->headSize, mm1SingleCoreN);
        this->bmm1.SetTail(m, singleProcessSInnerBmmTail);
        this->bmm1.SetTensorA(this->queryGm[tensorAOffset]);
        this->bmm1.SetTensorB(this->keyGm[tensorBCoreOffset], true);
        const int32_t blocksPerTile = BitmapBmmTile::CAPACITY;
        const int32_t firstBlock = s2Idx * blocksPerTile;
        const int32_t remaining = sparseBlockCount - firstBlock;
        const int32_t blockCount = remaining < blocksPerTile ? remaining : blocksPerTile;
        const uint32_t queryPadding = m - singleProcessSOuterSize;
        uint64_t ptr;
        if constexpr (USE_SPARSE_INDEX) {
            const uint64_t ids = reinterpret_cast<uint64_t>(this->sparseIndexGm.GetPhyAddr(maskOffset + firstBlock));
            ptr = (ids << 8) | (static_cast<uint64_t>(blockCount - 1) << 4) | queryPadding;
        } else {
            // Decode the immutable input row once on the consuming AIC. Both
            // callbacks use this tile until BMM2 releases its ping-pong slot.
            if (s2Idx == 0) {
                this->nextBitmapBlock = 0;
            }
            auto &tile = this->bitmapTiles[bmmPingpong];
            tile.queryPadding = queryPadding;
            tile.blockCount = blockCount;
            const int32_t width = this->BitmapWidth();
            for (int32_t i = 0; i < blockCount; ++i) {
                tile.blockIds[i] = this->NextBitmapId(maskOffset, this->nextBitmapBlock, width);
            }
            ptr = reinterpret_cast<uint64_t>(&tile);
        }
        this->bmm1.SetSelfDefineData(ptr);
        ICachePreLoad(8);
        this->bmm1.template IterateAll<true>(this->bmm1ResGmDb[bmmPingpong], 0, false, false, false);
        this->bmm1.End();
        this->StoreBmmParam(bmmPingpong, singleProcessSOuterSize, singleProcessSInnerBmmTail, tensorBCoreOffset, ptr,
            s2Idx == 0, finally);
    }

    __aicore__ inline void ComputeEachCoreAIC(int32_t aicIdx) {
        int32_t blockNum = static_cast<int32_t>(GetBlockNum());
        this->InitEachCoreWorkspace(aicIdx, blockNum);
        int mailbox = 0;
        this->bmmPingpong = 0;
        bool emptyAic = true;
        int64_t tensorACoreOffset = 0;
        int64_t tensorBCoreOffset = 0;
        while (true) {
            CrossCoreWaitFlag(SYNC_V0_C1_FLAG);
            const auto &msgData = this->taskMailboxes[mailbox];
            DCCI(msgData);
            int bIdx = msgData.GetValue(0);
            if (unlikely(bIdx < 0)) {
                break;
            }
            emptyAic = false;
            this->GetSingleCoreParam(bIdx);
            int32_t nIdx = msgData.GetValue(1), sOuterLoopIdx = msgData.GetValue(2),
                    sparseBlockCount = msgData.GetValue(3), lastSparseBlockId = msgData.GetValue(4);
            const int32_t s2ComputeSize = this->SparseTokenCount(sparseBlockCount, lastSparseBlockId);
            auto multiSeqOffset = this->CalMultiSeqOffset(bIdx);
            this->LoopSOuterOffsetInit(multiSeqOffset, bIdx, nIdx, sOuterLoopIdx, tensorACoreOffset, tensorBCoreOffset);
            auto s2LoopCount = (sparseBlockCount * this->sparseBlockSize + this->singleProcessSInnerSize - 1) /
                this->singleProcessSInnerSize;
            auto maskOffset = this->SparseTableRow(bIdx, nIdx, sOuterLoopIdx) * this->sparseMaskS2Size;
            if (this->isGlobalFirstCompute) {
                Bmm1ComputeIterateAll(this->bmmPingpong, sOuterLoopIdx, 0, s2LoopCount, s2ComputeSize,
                    tensorACoreOffset, tensorBCoreOffset, maskOffset, sparseBlockCount);
                CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C1_V1_FLAG);
                this->bmmPingpong ^= 1;
            }
            auto s2Idx = this->isGlobalFirstCompute ? 1 : 0;
            this->isGlobalFirstCompute = false;
            for (; s2Idx < s2LoopCount; s2Idx++, this->bmmPingpong ^= 1) {
                Bmm1ComputeIterateAll(this->bmmPingpong, sOuterLoopIdx, s2Idx, s2LoopCount, s2ComputeSize,
                    tensorACoreOffset, tensorBCoreOffset, maskOffset, sparseBlockCount);
                CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C1_V1_FLAG);
                CrossCoreWaitFlag(SYNC_V1_C2_FLAG);
                Bmm2ComputeIterateAll(this->bmmPingpong ^ 1);
                CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C2_V2_FLAG);
            }
            mailbox = (mailbox + 1) % this->TASK_MAILBOX_COUNT;
        }
        if (!emptyAic) { // tpq = 0
            CrossCoreWaitFlag(SYNC_V1_C2_FLAG);
            Bmm2ComputeIterateAll(this->bmmPingpong ^ 1);
            CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C2_V2_FLAG);
        }
    }

    __aicore__ inline void DivBmm2Res(int bmmPingpong) {
        constexpr auto FP32_ONE_BLOCK_SIZE = BYTE_BLOCK_ADA_BSA / sizeof(FT);
        constexpr auto FP32_ONE_REP_SIZE = 8 * FP32_ONE_BLOCK_SIZE;
        uint8_t headSizeStride = this->headSize / FP32_ONE_BLOCK_SIZE;
        const uint32_t singleProcessSOuterSize = this->lastOutputRows;
        const uint32_t alignedSplit = Align<uint32_t>((singleProcessSOuterSize + 1) / 2, BLOCK_CUBE);
        const uint32_t split = alignedSplit < singleProcessSOuterSize ? alignedSplit : singleProcessSOuterSize;
        const uint32_t souterOffsetStart = this->subIdx == 0 ? 0 : split;
        const uint32_t souterOffsetEnd = this->subIdx == 0 ? split : singleProcessSOuterSize;
        if (unlikely(souterOffsetEnd <= souterOffsetStart)) {
            return;
        }
        uint32_t copyOutSizeNd = this->headSize * (souterOffsetEnd - souterOffsetStart);
        uint8_t rows = Align<uint8_t>(souterOffsetEnd - souterOffsetStart, (uint8_t)BLOCK_CUBE);
        uint16_t srcStride = Align<uint32_t>(singleProcessSOuterSize, BLOCK_CUBE) - rows;

        const auto &tmpBmm2Ub = this->mmResUb[0].template ReinterpretCast<FT>();
        const auto &bmm2ResUb = this->firstUpdateO ? this->preBmm2Ub : tmpBmm2Ub;
        const auto &bmm2OutUb = this->preBmm2Ub.template ReinterpretCast<O>();

        DataCopy(bmm2ResUb, this->bmm2ResGmDb[bmmPingpong][souterOffsetStart * FP32_ONE_BLOCK_SIZE],
            {static_cast<uint16_t>(this->bmm2ColCount / FP32_ONE_BLOCK_SIZE), (uint16_t)rows, srcStride, 0});
        SetFlag<HardEvent::MTE2_V>(this->bmm1ResCopyInEvent[0]);
        WaitFlag<HardEvent::MTE2_V>(this->bmm1ResCopyInEvent[0]);
        auto eid = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        if (!this->firstUpdateO) {
            Add(this->preBmm2Ub, this->preBmm2Ub, bmm2ResUb, rows * this->bmm2ColCount);
        }
        pipe_barrier(PIPE_V);
        for (auto i = 0; i < this->headSize / FP32_ONE_REP_SIZE; i++) {
            Div(tmpBmm2Ub[i * FP32_ONE_REP_SIZE], this->preBmm2Ub[i * FP32_ONE_REP_SIZE * rows],
                this->preBmm2Ub[this->headSize * rows], FP32_ONE_REP_SIZE, rows, {1, rows, 0, headSizeStride, 1, 1});
        }
        pipe_barrier(PIPE_V);
        Cast(bmm2OutUb, tmpBmm2Ub, IsSameType<O, half>::value ? RoundMode::CAST_ROUND : RoundMode::CAST_RINT,
            copyOutSizeNd);
        SetFlag<HardEvent::V_MTE3>(eid);
        WaitFlag<HardEvent::V_MTE3>(eid);
        this->StoreOutputRows(
            this->attentionOutOffsetLast, souterOffsetStart, souterOffsetEnd - souterOffsetStart, bmm2OutUb);
        eid = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eid);
        WaitFlag<HardEvent::MTE3_MTE2>(eid);
    }

    __aicore__ inline void UpdateBmm2Res(int bmmPingpong, uint32_t singleProcessSOuterSize) {
        singleProcessSOuterSize = Align<uint32_t>(singleProcessSOuterSize, BLOCK_CUBE);
        uint32_t souterOffsetEnd = singleProcessSOuterSize / 2;
        souterOffsetEnd = Align<uint32_t>(souterOffsetEnd, BLOCK_CUBE);
        uint32_t souterOffsetStart = this->subIdx == 0 ? 0 : souterOffsetEnd;
        souterOffsetEnd = this->subIdx == 0 ? souterOffsetEnd : singleProcessSOuterSize;
        if (unlikely(souterOffsetEnd <= souterOffsetStart)) {
            return;
        }
        uint8_t rows = Align<uint8_t>(souterOffsetEnd - souterOffsetStart, (uint8_t)BLOCK_CUBE);
        uint16_t srcStride = Align<uint32_t>(singleProcessSOuterSize, BLOCK_CUBE) - rows;

        const auto &bmm2ResUb = this->firstUpdateO ? this->preBmm2Ub : this->mmResUb[0].template ReinterpretCast<FT>();
        DataCopy(bmm2ResUb, this->bmm2ResGmDb[bmmPingpong][souterOffsetStart * FP32_BLOCK_ELEMENT_NUM],
            {static_cast<uint16_t>(this->bmm2ColCount / FP32_BLOCK_ELEMENT_NUM), (uint16_t)rows, srcStride, 0});
        SetFlag<HardEvent::MTE2_V>(this->bmm1ResCopyInEvent[0]);
        WaitFlag<HardEvent::MTE2_V>(this->bmm1ResCopyInEvent[0]);
        if (!this->firstUpdateO) {
            Add(this->preBmm2Ub, this->preBmm2Ub, bmm2ResUb, rows * this->bmm2ColCount);
        }
        auto tmpUb = this->tmpBuff.template Get<FT>();
        Brcb(tmpUb, this->softmaxExpUb[souterOffsetStart], (uint8_t)((rows + 7) / 8), {1, 8});
        pipe_barrier(PIPE_V);
        constexpr auto FP32_ONE_REP_SIZE = 8 * FP32_BLOCK_ELEMENT_NUM;
        auto loops = (this->bmm2ColCount + FP32_ONE_REP_SIZE - 1) / FP32_ONE_REP_SIZE;
        for (auto i = 0; i < loops; i++) {
            Mul(this->preBmm2Ub[i * FP32_ONE_REP_SIZE * rows], this->preBmm2Ub[i * FP32_ONE_REP_SIZE * rows], tmpUb,
                i == loops - 1 ? BLOCK_CUBE : FP32_ONE_REP_SIZE, rows, {rows, rows, 0, 1, 1, 1});
        }
        pipe_barrier(PIPE_V);
        auto eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventID);
        WaitFlag<HardEvent::V_MTE2>(eventID);
    }

    __aicore__ inline int32_t CausalIndexCount(uint64_t offset, int32_t count, int32_t queryBlock) {
        int32_t lo = 0;
        int32_t hi = count;
        while (lo < hi) {
            const int32_t mid = lo + (hi - lo) / 2;
            const auto id = this->sparseIndexGm.GetValue(offset + mid);
            if (id <= queryBlock) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    __aicore__ inline void ComputeEachCoreAIV(int32_t aicIdx) {
        int32_t blockNum = static_cast<int32_t>(GetBlockNum());
        this->subIdx = GetSubBlockIdx();

        this->InitEachCoreWorkspace(aicIdx, blockNum);
        // The two AIVs paired with an AIC must traverse the same Q blocks.
        uint64_t nextQBlock = aicIdx;
        int taskPingpong = 0;
        int mailbox = 0;
        this->bmmPingpong = 0;
        int bIdx;
        bool hasPendingTask = false;
        for (uint32_t loopNIdx = 0; loopNIdx < this->headNumSize; loopNIdx++) {
            for (bIdx = 0; bIdx < this->batchSize; bIdx++) {
                this->GetSingleCoreParam(bIdx);
                const uint32_t queryBlocks = this->sOuterBlockNum;
                for (; nextQBlock < queryBlocks; nextQBlock += blockNum) {
                    const int32_t sOuterLoopIdx = static_cast<int32_t>(nextQBlock);
                    const uint64_t row = this->SparseTableRow(bIdx, loopNIdx, sOuterLoopIdx);
                    const uint64_t offset = row * this->sparseMaskS2Size;
                    auto sparseBlockCount = this->sparseBlockCountGm.GetValue(row);
                    int32_t lastId = -1;
                    if (sparseBlockCount > 0) {
                        const int32_t queryBlock =
                            sOuterLoopIdx * this->singleProcessSOuterSizeWhole / this->sparseBlockSize;
                        if constexpr (USE_SPARSE_INDEX) {
                            if (this->causal) {
                                sparseBlockCount = CausalIndexCount(offset, sparseBlockCount, queryBlock);
                            }
                            if (sparseBlockCount > 0) {
                                lastId = this->sparseIndexGm.GetValue(offset + sparseBlockCount - 1);
                            }
                        } else {
                            const int32_t width = this->BitmapWidth();
                            const int32_t end = this->causal && queryBlock + 1 < width ? queryBlock + 1 : width;
                            int32_t cursor = 0;
                            int32_t active = 0;
                            while (active < sparseBlockCount) {
                                const int32_t id = this->NextBitmapId(offset, cursor, end);
                                if (id < 0) {
                                    break;
                                }
                                lastId = id;
                                ++active;
                            }
                            sparseBlockCount = active;
                        }
                    }
                    if (sparseBlockCount == 0) {
                        this->EmptyOutput(bIdx, loopNIdx, sOuterLoopIdx);
                        continue;
                    }
                    this->SetTaskCoord(taskPingpong, bIdx, loopNIdx, sOuterLoopIdx, sparseBlockCount, lastId);
                    if (this->subIdx == 0) {
                        this->Task2AIC(mailbox);
                    }
                    CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(SYNC_V0_C1_FLAG);
                    if (hasPendingTask) {
                        ComputeEachCoreSInnerLoop(bIdx, taskPingpong ^ 1);
                    }
                    hasPendingTask = true;
                    taskPingpong ^= 1;
                    mailbox = (mailbox + 1) % this->TASK_MAILBOX_COUNT;
                }
                // Carry the core stride across batches and heads, including short sequences.
                nextQBlock -= queryBlocks;
            }
        }
        if (hasPendingTask) {
            ComputeEachCoreSInnerLoop(bIdx, taskPingpong ^ 1);
        }
        // Every AIC waits for a stop message, including cores with no sparse work.
        if (this->subIdx == 0) {
            this->SetTaskCoord(taskPingpong, -1, -1, -1, 0);
            this->Task2AIC(mailbox);
        }
        CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(SYNC_V0_C1_FLAG);
        if (hasPendingTask) {
            CrossCoreWaitFlag(SYNC_C2_V2_FLAG);
            DivBmm2Res(this->bmmPingpong ^ 1);
        }
    }

    __aicore__ inline void AllocGlobalResourcesVec() {
        for (int i = 0; i < 2; ++i) {
            this->mmResUb[i] =
                this->Bmm1Queue.template AllocTensor<computeType>(); // enque deque 仅仅用于SoftmaxResCopyOut
        }
        for (int i = 0; i < 2; ++i) {
            this->bmm1ResCopyInEvent[i] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
            this->bmm1ResCopyOutEvent[i] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
        }
    }

    __aicore__ inline void FreeGlobalResourcesVec() {
        for (int i = 0; i < 2; ++i) {
            GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(this->bmm1ResCopyInEvent[i]);
            GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(this->bmm1ResCopyOutEvent[i]);
        }
        for (int i = 0; i < 2; ++i) {
            this->Bmm1Queue.FreeTensor(this->mmResUb[i]);
        }
    }
};

template <typename ADA_BSAT> __aicore__ inline void SparsePFAS1s2Bns1X910V2<ADA_BSAT>::Process() {
    this->isGlobalFirstCompute = true;
    if ASCEND_IS_AIV {
        AllocGlobalResourcesVec();
        ComputeEachCoreAIV(this->tmp_block_idx / 2);
        FreeGlobalResourcesVec();
    } else {
        ComputeEachCoreAIC(this->tmp_block_idx);
    }
}

#endif

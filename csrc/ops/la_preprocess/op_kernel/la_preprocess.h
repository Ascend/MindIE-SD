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
#ifndef __SRC_OPS_KERNEL_LA_PREPROCESS_H__
#define __SRC_OPS_KERNEL_LA_PREPROCESS_H__

#include <kernel_operator.h>

namespace mmdit_ops {

namespace kernels {

template <typename T, typename DST, int32_t HEAD_DIM = 128, int32_t QUEUE_DEPTH = 1, typename QK_DST = DST>
class LaPreprocess {
  public:
    __aicore__ inline LaPreprocess() : blockIdx_(AscendC::GetBlockIdx()), blockDim_(AscendC::GetBlockNum()) {}

    __aicore__ inline void Init(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR outQuery, GM_ADDR outKey,
        GM_ADDR outValue, const LaPreprocessTilingData *tiling, AscendC::TPipe *pipe) {
        batchSize_ = tiling->batchSize;
        headNum_ = tiling->headNum;

        qSeqLen_ = tiling->qSeqLen;
        kSeqLen_ = tiling->kSeqLen;
        vSeqLen_ = tiling->vSeqLen;

        alignLen_ = tiling->alignLen;
        ubSize_ = tiling->ubSize;

        if constexpr (std::is_same_v<T, bfloat16_t>) {
            blockSeqLen_ =
                (ubSize_ - HEAD_DIM * sizeof(T)) / (QUEUE_DEPTH * headNum_ * HEAD_DIM) / (sizeof(float) + sizeof(T));
        } else {
            blockSeqLen_ = (ubSize_ - HEAD_DIM * sizeof(T)) / (QUEUE_DEPTH * headNum_ * HEAD_DIM) / sizeof(T);
        }

        pipe_ = pipe;

        InitBuffers<QK_DST>();
        InitGlobal(query, key, value, outQuery, outKey, outValue);
    }

    __aicore__ inline void Process() {
        SplitTask(qSeqLen_);
        CopyData(outQueryGm_, queryGm_);

        SplitTask(kSeqLen_);
        CopyData(outKeyGm_, keyGm_);

        if constexpr (!std::is_same_v<QK_DST, DST>) {
            // Finish Q/K writes before reusing the bound queue's UB for V's cast buffers.
            AscendC::PipeBarrier<PIPE_ALL>();
            pipe_->Reset();
            InitBuffers<DST>();
        }
        SplitTask(vSeqLen_);
        CopyData(outValueGm_, valueGm_);
    }

  private:
    template <typename OUT> __aicore__ inline void InitBuffers() {
        bufLen_ = blockSeqLen_ * headNum_ * HEAD_DIM;
        if constexpr (!std::is_same_v<T, OUT>) {
            pipe_->InitBuffer(inQue_, QUEUE_DEPTH, bufLen_ * sizeof(float));
            pipe_->InitBuffer(outQue_, QUEUE_DEPTH, bufLen_ * sizeof(T));
        } else {
            pipe_->InitBuffer(movQueBind_, QUEUE_DEPTH, bufLen_ * sizeof(T));
        }
        pipe_->InitBuffer(zeroBuf_, HEAD_DIM * sizeof(DST));

        auto zeroTensor = zeroBuf_.Get<DST>();
        AscendC::Duplicate<DST>(zeroTensor, static_cast<DST>(0.0), HEAD_DIM);
        // PadOut reads zeroBuf_ directly, without a queue to synchronize the vector write with MTE3.
        const auto zeroReady = static_cast<event_t>(pipe_->FetchEventID(AscendC::HardEvent::V_MTE3));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(zeroReady);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(zeroReady);
    }

    __aicore__ inline void InitGlobal(
        GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR outQuery, GM_ADDR outKey, GM_ADDR outValue) {
        queryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(query));
        keyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(key));
        valueGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(value));
        outQueryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ QK_DST *>(outQuery));
        outKeyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ QK_DST *>(outKey));
        outValueGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DST *>(outValue));
    }

    __aicore__ inline void SplitTask(uint32_t seqLen) {
        uint32_t tailLen = 0;

        curSeqLen_ = seqLen;

        singleSeqLen_ = curSeqLen_ / blockDim_;
        tailLen = curSeqLen_ % blockDim_;
        curSeq_ = singleSeqLen_ * blockIdx_;
        if (blockIdx_ < tailLen) {
            singleSeqLen_ += 1;
            curSeq_ += blockIdx_;
        } else {
            curSeq_ += tailLen;
        }

        curSeqAlignLen_ = AscendC::AlignUp(curSeqLen_, alignLen_);

        // for pad
        curPadSeqLen_ = curSeqAlignLen_ - curSeqLen_;

        singlePadSeqLen_ = curPadSeqLen_ / blockDim_;
        tailLen = curPadSeqLen_ % blockDim_;
        curPadSeq_ = singlePadSeqLen_ * blockIdx_ + curSeqLen_;
        if (blockIdx_ < tailLen) {
            singlePadSeqLen_ += 1;
            curPadSeq_ += blockIdx_;
        } else {
            curPadSeq_ += tailLen;
        }
    }

    template <typename OUT> __aicore__ inline void CopyIn(const AscendC::GlobalTensor<T> &src, uint32_t seqLen) {
        if constexpr (!std::is_same_v<T, OUT>) {
            AscendC::LocalTensor<T> srcLocal = inQue_.template AllocTensor<T>();

            AscendC::DataCopyExtParams inCopyParams{
                1, seqLen * headNum_ * HEAD_DIM * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<T> inPadParams{false, 0, 0, 0};
            AscendC::DataCopyPad(srcLocal[bufLen_], src, inCopyParams, inPadParams);

            inQue_.EnQue(srcLocal);
            AscendC::LocalTensor<T> castLocal = inQue_.template DeQue<T>();
            AscendC::LocalTensor<DST> dstLocal = outQue_.template AllocTensor<DST>();

            AscendC::Cast<float, T>(castLocal.template ReinterpretCast<float>(), castLocal[bufLen_],
                AscendC::RoundMode::CAST_NONE, bufLen_);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast<DST, float>(
                dstLocal, castLocal.template ReinterpretCast<float>(), AscendC::RoundMode::CAST_RINT, bufLen_);

            outQue_.EnQue(dstLocal);
            inQue_.FreeTensor(castLocal);
        } else {
            AscendC::LocalTensor<T> srcLocal = movQueBind_.template AllocTensor<T>();

            AscendC::DataCopyExtParams inCopyParams{
                1, seqLen * headNum_ * HEAD_DIM * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<T> inPadParams{false, 0, 0, 0};
            AscendC::DataCopyPad(srcLocal, src, inCopyParams, inPadParams);

            movQueBind_.EnQue(srcLocal);
        }
    }

    template <typename OUT> __aicore__ inline void CopyOut(const AscendC::GlobalTensor<OUT> &dst, uint32_t seqLen) {
        if constexpr (!std::is_same_v<T, OUT>) {
            AscendC::LocalTensor<DST> dstLocal = outQue_.template DeQue<DST>();

            uint32_t dstStride = (curSeqAlignLen_ - 1) * HEAD_DIM * sizeof(DST);

            for (uint32_t i = 0; i < seqLen; ++i) {
                AscendC::DataCopyExtParams outCopyParams{
                    static_cast<uint16_t>(headNum_), HEAD_DIM * sizeof(T), 0, dstStride, 0};
                AscendC::DataCopyPad(
                    dst[static_cast<uint64_t>(i) * HEAD_DIM], dstLocal[i * headNum_ * HEAD_DIM], outCopyParams);
            }

            outQue_.FreeTensor(dstLocal);
        } else {
            AscendC::LocalTensor<OUT> dstLocal = movQueBind_.template DeQue<OUT>();

            uint32_t dstStride = (curSeqAlignLen_ - 1) * HEAD_DIM * sizeof(OUT);

            for (uint32_t i = 0; i < seqLen; ++i) {
                AscendC::DataCopyExtParams outCopyParams{
                    static_cast<uint16_t>(headNum_), HEAD_DIM * sizeof(OUT), 0, dstStride, 0};
                AscendC::DataCopyPad(
                    dst[static_cast<uint64_t>(i) * HEAD_DIM], dstLocal[i * headNum_ * HEAD_DIM], outCopyParams);
            }

            movQueBind_.FreeTensor(dstLocal);
        }
    }

    template <typename OUT> __aicore__ inline void PadOut(const AscendC::GlobalTensor<OUT> &dst, uint32_t seqLen) {
        // Positive zero has the same bits in FP16 and BF16.
        auto zeroTensor = zeroBuf_.Get<OUT>();
        for (uint32_t i = 0; i < headNum_; ++i) {
            const uint64_t headOffset = static_cast<uint64_t>(i) * curSeqAlignLen_ * HEAD_DIM;
            for (uint32_t j = 0; j < seqLen; ++j) {
                AscendC::DataCopyExtParams outCopyParams{1, HEAD_DIM * sizeof(OUT), 0, 0, 0};
                AscendC::DataCopyPad(dst[headOffset + static_cast<uint64_t>(j) * HEAD_DIM], zeroTensor, outCopyParams);
            }
        }
    }

    template <typename OUT>
    __aicore__ inline void CopyData(const AscendC::GlobalTensor<OUT> &dst, const AscendC::GlobalTensor<T> &src) {
        for (uint32_t i = 0; i < batchSize_; ++i) {
            const uint64_t inBatchOffset = static_cast<uint64_t>(i) * curSeqLen_ * headNum_ * HEAD_DIM;
            const uint64_t outBatchOffset = static_cast<uint64_t>(i) * curSeqAlignLen_ * headNum_ * HEAD_DIM;

            if (singlePadSeqLen_ > 0) {
                PadOut(dst[outBatchOffset + static_cast<uint64_t>(curPadSeq_) * HEAD_DIM], singlePadSeqLen_);
            }

            for (uint32_t j = curSeq_; j < curSeq_ + singleSeqLen_; j += blockSeqLen_) {
                uint32_t seqLen =
                    j + blockSeqLen_ > curSeq_ + singleSeqLen_ ? curSeq_ + singleSeqLen_ - j : blockSeqLen_;

                const uint64_t tokenOffset = static_cast<uint64_t>(j) * HEAD_DIM;
                CopyIn<OUT>(src[inBatchOffset + tokenOffset * headNum_], seqLen);
                CopyOut(dst[outBatchOffset + tokenOffset], seqLen);
            }
        }
    }

    uint32_t blockIdx_;
    uint32_t blockDim_;

    uint32_t batchSize_;
    uint32_t qSeqLen_;
    uint32_t kSeqLen_;
    uint32_t vSeqLen_;

    uint32_t curSeqAlignLen_;

    uint32_t headNum_;
    uint32_t alignLen_;
    uint32_t ubSize_;
    uint32_t blockSeqLen_;

    uint32_t singleSeqLen_;
    uint32_t curSeq_;
    uint32_t curSeqLen_;

    uint32_t singlePadSeqLen_;
    uint32_t curPadSeq_;
    uint32_t curPadSeqLen_;

    uint32_t bufLen_;

    AscendC::TQue<AscendC::TPosition::VECIN, QUEUE_DEPTH> inQue_;
    AscendC::TQue<AscendC::TPosition::VECOUT, QUEUE_DEPTH> outQue_;
    AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, QUEUE_DEPTH> movQueBind_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> zeroBuf_;

    AscendC::GlobalTensor<T> queryGm_;
    AscendC::GlobalTensor<T> keyGm_;
    AscendC::GlobalTensor<T> valueGm_;
    AscendC::GlobalTensor<QK_DST> outQueryGm_;
    AscendC::GlobalTensor<QK_DST> outKeyGm_;
    AscendC::GlobalTensor<DST> outValueGm_;

    AscendC::TPipe *pipe_ = nullptr;
};

} // namespace kernels

} // namespace mmdit_ops

#endif // __SRC_OPS_KERNEL_LA_PREPROCESS_H__

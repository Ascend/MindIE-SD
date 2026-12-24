// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#pragma once

#include "kernel_operator.h"
#include "transfer.h"

namespace MlaKvANorm {
using namespace AscendC;

template <HardEvent Event> __aicore__ inline void NormSync() {
    SetFlag<Event>(0);
    WaitFlag<Event>(0);
}

constexpr uint32_t kFp32Block = 8;
constexpr uint32_t kLanes = 64;

template <uint32_t Width, uint32_t RowStride, uint32_t Batch> class RowRmsNorm {
    static_assert(RowStride >= Width);

  public:
    __aicore__ inline void Init(GM_ADDR packed, GM_ADDR gamma, GM_ADDR normalized, TPipe &pipe) {
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(packed));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(normalized));
        GlobalTensor<bfloat16_t> weights;
        weights.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gamma));
        pipe.InitBuffer(bfBuf_, Batch * Width * sizeof(bfloat16_t));
        pipe.InitBuffer(fpBuf_, 2 * Batch * Width * sizeof(float));
        pipe.InitBuffer(gammaBuf_, Width * sizeof(float));
        pipe.InitBuffer(scaleBuf_, (3 * kLanes + Batch * kFp32Block) * sizeof(float));
        auto bf = bfBuf_.Get<bfloat16_t>();
        MlaTransfer::Load(bf, weights, Width);
        NormSync<HardEvent::MTE2_V>();
        Cast(gammaBuf_.Get<float>(), bf, RoundMode::CAST_NONE, Width);
        Duplicate(scaleBuf_.Get<float>(), 0.0F, kLanes);
        NormSync<HardEvent::V_MTE2>();
    }

    __aicore__ inline void Run(uint32_t first, uint32_t rows, float eps) {
        auto bf = bfBuf_.Get<bfloat16_t>();
        auto fp = fpBuf_.Get<float>();
        auto tmp = fp[Batch * Width];
        auto gamma = gammaBuf_.Get<float>();
        auto scale = scaleBuf_.Get<float>();
        auto sqrt = scale[kLanes];
        auto one = scale[2 * kLanes];
        auto expanded = scale[3 * kLanes];
        const auto repeat = static_cast<uint8_t>(rows);
        const auto count = rows * Width;
        const auto offset = static_cast<uint64_t>(first) * RowStride;
        if constexpr (RowStride == Width) {
            MlaTransfer::Load(bf, input_[offset], count);
        } else {
            MlaTransfer::Load(bf, input_[offset], Width, repeat, RowStride - Width);
        }
        NormSync<HardEvent::MTE2_V>();
        Cast(fp, bf, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Mul(tmp, fp, fp, count);
        PipeBarrier<PIPE_V>();
        constexpr uint32_t stride = Width / kFp32Block;
        const BinaryRepeatParams fold(1, 1, 1, stride, stride, stride);
        for (uint32_t chunks = Width / kLanes; chunks > 1; chunks = (chunks + 1) / 2) {
            const uint32_t half = (chunks + 1) / 2;
            for (uint32_t i = 0; i < chunks / 2; ++i) {
                Add(tmp[i * kLanes], tmp[i * kLanes], tmp[(i + half) * kLanes], kLanes, repeat, fold);
            }
            PipeBarrier<PIPE_V>();
        }
        WholeReduceSum(scale, tmp, kLanes, repeat, 1, 1, stride);
        PipeBarrier<PIPE_V>();
        Muls(scale, scale, 1.0F / Width, rows);
        PipeBarrier<PIPE_V>();
        Adds(scale, scale, eps, rows);
        PipeBarrier<PIPE_V>();
        Sqrt(sqrt, scale, rows);
        Duplicate(one, 1.0F, rows);
        PipeBarrier<PIPE_V>();
        Div(scale, one, sqrt, rows);
        PipeBarrier<PIPE_V>();
        Brcb(expanded, scale, (rows + 7) / 8, {1, 8});
        PipeBarrier<PIPE_V>();

        const BinaryRepeatParams rowScale(1, 1, 0, stride, stride, 1);
        const BinaryRepeatParams gammaScale(1, 1, 1, stride, stride, 0);
        for (uint32_t col = 0; col < Width; col += kLanes) {
            Mul(tmp[col], fp[col], expanded, kLanes, repeat, rowScale);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < Width; col += kLanes) {
            Mul(fp[col], tmp[col], gamma[col], kLanes, repeat, gammaScale);
        }
        PipeBarrier<PIPE_V>();
        Cast(bf, fp, RoundMode::CAST_RINT, count);
        NormSync<HardEvent::V_MTE3>();
        if constexpr (RowStride == Width) {
            MlaTransfer::Store(output_[offset], bf, count);
        } else {
            MlaTransfer::Store(output_[offset], bf, Width, repeat, RowStride - Width);
        }
        NormSync<HardEvent::MTE3_MTE2>();
    }

  private:
    GlobalTensor<bfloat16_t> input_, output_;
    TBuf<TPosition::VECCALC> bfBuf_, fpBuf_, gammaBuf_, scaleBuf_;
};

} // namespace MlaKvANorm

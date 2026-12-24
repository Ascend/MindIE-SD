// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#pragma once
#include "kernel_operator.h"
#include "transfer.h"
#include "lib/matmul_intf.h"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 220
#error "MLA KV-A plus RoPE requires Atlas A2/A3"
#endif

#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "kv_a_norm_rope_tiling.h"
#include "row_rms_norm.h"

namespace FullFront {
using namespace AscendC;
using namespace Catlass;
using namespace MlaKvANorm;

constexpr uint16_t kTailReady = 0;
constexpr uint16_t kLatentReady = 1;
constexpr uint16_t kTileReleased = 2;
constexpr uint16_t kQueryLatentReady = 3;
constexpr uint32_t kFrontQWidth = 768;
constexpr uint32_t kOutstanding = 2;
constexpr uint32_t kVecRows = 16;

__aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }

template <HardEvent event> __aicore__ inline void Sync() {
    SetFlag<event>(0);
    WaitFlag<event>(0);
}

class Projection {
    using Row = layout::RowMajor;
    using Column = layout::ColumnMajor;
    using Act = Gemm::GemmType<bfloat16_t, Row>;
    using Weight = Gemm::GemmType<bfloat16_t, Column>;
    using Mmad = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Pingpong<true>, GemmShape<kFrontTileM, kTileN, 256>,
        GemmShape<kFrontTileM, kTileN, 64>, Act, Weight, Act>;

  public:
    __aicore__ inline Projection(GM_ADDR x, GM_ADDR w, GM_ADDR output, GM_ADDR wqa, GM_ADDR qlatent, uint32_t rows)
        : rows_(rows), mm_(resource_) {
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
        w_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(w));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
        wqa_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(wqa));
        qlatent_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qlatent));
    }

    __aicore__ inline void Run() {
        const uint32_t first = GetBlockIdx() * kFrontTileM;
        const uint32_t step = GetBlockNum() * kFrontTileM;
        uint32_t tile = 0;
        for (uint32_t row = first; row < rows_; row += step, ++tile) {
            if (tile >= kOutstanding) {
                CrossCoreWaitFlag<0x2, PIPE_M>(kTileReleased);
            }
            Project(row, kFrontLatent, kRotary);
            CrossCoreSetFlag<0x2, PIPE_FIX>(kTailReady);
            for (uint32_t col = 0; col < kFrontLatent; col += kTileN) {
                Project(row, col, kTileN);
            }
            CrossCoreSetFlag<0x2, PIPE_FIX>(kLatentReady);
            for (uint32_t col = 0; col < kFrontQWidth; col += kTileN) {
                mm_(x_[static_cast<uint64_t>(row) * kHidden], Row{rows_, kHidden},
                    wqa_[static_cast<uint64_t>(col) * kHidden], Column{kHidden, kFrontQWidth},
                    qlatent_[static_cast<uint64_t>(row) * kFrontQWidth + col], Row{rows_, kFrontQWidth},
                    GemmCoord{Min(kFrontTileM, rows_ - row), kTileN, kHidden});
            }
            CrossCoreSetFlag<0x2, PIPE_FIX>(kQueryLatentReady);
        }
        for (uint32_t pending = Min(tile, kOutstanding); pending > 0; --pending) {
            CrossCoreWaitFlag<0x2, PIPE_M>(kTileReleased);
        }
        Sync<HardEvent::FIX_S>();
    }

  private:
    __aicore__ inline void Project(uint32_t row, uint32_t col, uint32_t width) {
        mm_(x_[static_cast<uint64_t>(row) * kHidden], Row{rows_, kHidden}, w_[static_cast<uint64_t>(col) * kHidden],
            Column{kHidden, kFrontPacked}, output_[static_cast<uint64_t>(row) * kFrontPacked + col],
            Row{rows_, kFrontPacked}, GemmCoord{Min(kFrontTileM, rows_ - row), width, kHidden});
    }

    uint32_t rows_;
    Arch::Resource<Arch::AtlasA2> resource_;
    Mmad mm_;
    GlobalTensor<bfloat16_t> x_, w_, output_, wqa_, qlatent_;
};

class RotaryTail {
  public:
    __aicore__ inline void Run(
        GM_ADDR cos, GM_ADDR sin, GM_ADDR gamma, GM_ADDR output, GM_ADDR qlatent, GM_ADDR gammaQ, uint32_t rows) {
        cos_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(cos));
        sin_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sin));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
        Prepare();
        RowRmsNorm<kFrontLatent, kFrontPacked, kVecRows> norm;
        norm.Init(output, gamma, output, pipe_);
        RowRmsNorm<kFrontQWidth, kFrontQWidth, 8> qnorm;
        qnorm.Init(qlatent, gammaQ, qlatent, pipe_);
        const uint32_t block = GetBlockIdx() / GetSubBlockNum();
        const uint32_t lane = GetSubBlockIdx();
        const uint32_t step = GetBlockNum() * kFrontTileM;
        constexpr uint32_t kLaneRows = kFrontTileM / 2;
        for (uint32_t row = block * kFrontTileM; row < rows; row += step) {
            CrossCoreWaitFlag(kTailReady);
            const uint32_t first = row + lane * kLaneRows;
            const uint32_t end = Min(rows, first + kLaneRows);
            for (uint32_t tile = first; tile < end; tile += kVecRows) {
                Rotate(tile, Min(kVecRows, end - tile));
            }
            CrossCoreWaitFlag(kLatentReady);
            for (uint32_t tile = first; tile < end; tile += kVecRows) {
                norm.Run(tile, Min(kVecRows, end - tile), 1.0e-6F);
            }
            CrossCoreWaitFlag(kQueryLatentReady);
            for (uint32_t tile = first; tile < end; tile += 8) {
                qnorm.Run(tile, Min(8, end - tile), 1.0e-6F);
            }
            CrossCoreSetFlag<0x2, PIPE_MTE3>(kTileReleased);
        }
        // Even lanes without output may have issued vector setup instructions.
        Sync<HardEvent::V_S>();
        Sync<HardEvent::MTE3_S>();
    }

  private:
    __aicore__ inline void Prepare() {
        constexpr uint32_t kElements = kVecRows * kRotary;
        pipe_.InitBuffer(tail_, kElements * sizeof(bfloat16_t));
        pipe_.InitBuffer(freq_, kElements * sizeof(float));
        pipe_.InitBuffer(x_, kElements * sizeof(float));
        pipe_.InitBuffer(other_, kElements * sizeof(float));
        pipe_.InitBuffer(expanded_, kElements * sizeof(float));
        pipe_.InitBuffer(swap_, kElements * sizeof(uint32_t));
        pipe_.InitBuffer(pair_, kElements * sizeof(uint32_t));
        pipe_.InitBuffer(sign_, kRotary * sizeof(float));
        auto swap = swap_.Get<uint32_t>();
        auto pair = pair_.Get<uint32_t>();
        auto sign = sign_.Get<float>();
        for (uint32_t lane = 0; lane < kRotary; ++lane) {
            swap.SetValue(lane, (lane ^ 1U) * sizeof(float));
            pair.SetValue(lane, (lane / 2) * sizeof(float));
            sign.SetValue(lane, (lane & 1U) ? 1.0f : -1.0f);
        }
        Sync<HardEvent::S_V>();
        auto swapInt = swap.ReinterpretCast<int32_t>();
        auto pairInt = pair.ReinterpretCast<int32_t>();
        for (uint32_t count = kRotary; count < kElements; count *= 2) {
            Adds(swapInt[count], swapInt, static_cast<int32_t>(count * sizeof(float)), count);
            Adds(pairInt[count], pairInt, static_cast<int32_t>(count / 2 * sizeof(float)), count);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void Rotate(uint32_t row, uint32_t rows) {
        const uint32_t elems = rows * kRotary;
        auto tail = tail_.Get<bfloat16_t>();
        auto freq = freq_.Get<float>();
        auto x = x_.Get<float>();
        auto other = other_.Get<float>();
        auto expanded = expanded_.Get<float>();
        const auto pair = pair_.Get<uint32_t>();
        const auto swap = swap_.Get<uint32_t>();
        auto tailGm = output_[static_cast<uint64_t>(row) * kFrontPacked + kFrontLatent];

        MlaTransfer::Load(tail, tailGm, kRotary, rows, kFrontLatent);
        MlaTransfer::Load(freq, cos_[static_cast<uint64_t>(row) * kPairs], rows * kPairs);
        MlaTransfer::Load(freq[kVecRows * kPairs], sin_[static_cast<uint64_t>(row) * kPairs], rows * kPairs);
        Sync<HardEvent::MTE2_V>();
        Cast(x, tail, RoundMode::CAST_NONE, elems);
        Gather(expanded, freq, pair, 0U, elems);
        PipeBarrier<PIPE_V>();
        Gather(other, x, swap, 0U, elems);
        PipeBarrier<PIPE_V>();
        Mul(x, x, expanded, elems);
        PipeBarrier<PIPE_V>();
        Gather(expanded, freq[kVecRows * kPairs], pair, 0U, elems);
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams signBroadcast(1, 1, 1, 8, 8, 0);
        Mul(expanded, expanded, sign_.Get<float>(), static_cast<uint64_t>(kRotary), static_cast<uint8_t>(rows),
            signBroadcast);
        PipeBarrier<PIPE_V>();
        Mul(other, other, expanded, elems);
        PipeBarrier<PIPE_V>();
        Add(x, x, other, elems);
        PipeBarrier<PIPE_V>();
        Cast(tail, x, RoundMode::CAST_RINT, elems);
        Sync<HardEvent::V_MTE3>();
        MlaTransfer::Store(tailGm, tail, kRotary, rows, kFrontLatent);
        Sync<HardEvent::MTE3_MTE2>();
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> tail_, freq_, x_, other_, expanded_, swap_, pair_, sign_;
    GlobalTensor<float> cos_, sin_;
    GlobalTensor<bfloat16_t> output_;
};
} // namespace

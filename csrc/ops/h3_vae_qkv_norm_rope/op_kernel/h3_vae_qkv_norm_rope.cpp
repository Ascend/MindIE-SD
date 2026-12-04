/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 *
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

/*!
 * \file h3_vae_qkv_norm_rope.cpp
 * \brief Packed Q/K RMSNorm, split-half RoPE and optional V BNSD copy.
 */

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t HEADS = 32;
constexpr uint32_t HEAD_DIM = 64;
constexpr uint32_t ROTARY_DIM = 48;
constexpr uint32_t TILE_ROWS = 4;
constexpr uint32_t TOKEN_ELEMENTS = HEADS * HEAD_DIM;
constexpr uint32_t ELEMENTS = TOKEN_ELEMENTS * TILE_ROWS;

class H3VaeQkvNormRopeKernel {
  public:
    __aicore__ inline void Init(
        GM_ADDR qkv, GM_ADDR cos, GM_ADDR sin, GM_ADDR out, const H3VaeQkvNormRopeTilingData &tiling) {
        batch_ = tiling.batch;
        seq_ = tiling.seq;
        tokens_ = batch_ * seq_;
        tilesPerBatch_ = (seq_ + TILE_ROWS - 1) / TILE_ROWS;
        tiles_ = batch_ * tilesPerBatch_;
        cosBatch_ = tiling.cosBatch != 0;
        sinBatch_ = tiling.sinBatch != 0;
        eps_ = tiling.eps;
        copyValue_ = tiling.copyValue != 0;
        src_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(qkv), tokens_ * HEADS * 3 * HEAD_DIM);
        cos_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(cos), (cosBatch_ ? tokens_ : seq_) * ROTARY_DIM);
        sin_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(sin), (sinBatch_ ? tokens_ : seq_) * ROTARY_DIM);
        dst_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out), tokens_ * HEADS * HEAD_DIM * (copyValue_ ? 3 : 2));
        pipe_.InitBuffer(in_, 2, (ELEMENTS + 2 * TILE_ROWS * ROTARY_DIM) * sizeof(half));
        pipe_.InitBuffer(out_, 2, ELEMENTS * sizeof(half));
        if (copyValue_) {
            pipe_.InitBuffer(v_, 2, ELEMENTS * sizeof(half));
        }
        pipe_.InitBuffer(work_, (2 * ELEMENTS + TILE_ROWS * ROTARY_DIM + 10 * TILE_ROWS * HEADS) * sizeof(float));
        auto ones = work_.Get<float>()[2 * ELEMENTS + TILE_ROWS * ROTARY_DIM + TILE_ROWS * HEADS];
        Duplicate(ones, 1.0f, TILE_ROWS * HEADS);
    }

    __aicore__ inline void Run() {
        const uint32_t core = GetBlockIdx();
        const uint32_t branch = core & 1U;
        const uint32_t first = core / 2U;
        const uint32_t step = GetBlockNum() / 2U;
        const bool withV = branch == 1U && copyValue_;
        if (first >= tiles_) {
            return;
        }
        CopyIn(first, branch, withV);
        for (uint32_t tile = first; tile < tiles_; tile += step) {
            if (tile + step < tiles_) {
                CopyIn(tile + step, branch, withV);
            }
            const uint32_t pos = tile % tilesPerBatch_ * TILE_ROWS;
            const uint32_t rows = (seq_ - pos < TILE_ROWS ? seq_ - pos : TILE_ROWS);
            const uint32_t row = tile / tilesPerBatch_ * seq_ + pos;
            if (withV) {
                auto value = v_.DeQue<half>();
                Store(value, row, 2, rows);
                v_.FreeTensor(value);
            }
            Compute(rows);
            auto output = out_.DeQue<half>();
            Store(output, row, branch, rows);
            out_.FreeTensor(output);
        }
    }

  private:
    __aicore__ inline void CopyIn(uint32_t tile, uint32_t branch, bool withV) {
        auto local = in_.AllocTensor<half>();
        const uint32_t pos = tile % tilesPerBatch_ * TILE_ROWS;
        const uint32_t rows = (seq_ - pos < TILE_ROWS ? seq_ - pos : TILE_ROWS);
        const uint32_t row = tile / tilesPerBatch_ * seq_ + pos;
        DataCopyParams interleaved{HEADS, HEAD_DIM * sizeof(half) / 32, 2 * HEAD_DIM * sizeof(half) / 32,
            static_cast<uint16_t>((rows - 1) * HEAD_DIM * sizeof(half) / 32)};
        auto value = withV ? v_.AllocTensor<half>() : LocalTensor<half>();
        for (uint32_t offset = 0; offset < rows; ++offset) {
            const uint32_t src = (row + offset) * HEADS * 3 * HEAD_DIM;
            DataCopy(local[offset * HEAD_DIM], src_[src + branch * HEAD_DIM], interleaved);
            if (withV) {
                DataCopy(value[offset * HEAD_DIM], src_[src + 2 * HEAD_DIM], interleaved);
            }
        }
        DataCopy(local[ELEMENTS], cos_[(cosBatch_ ? row : pos) * ROTARY_DIM], rows * ROTARY_DIM);
        DataCopy(
            local[ELEMENTS + TILE_ROWS * ROTARY_DIM], sin_[(sinBatch_ ? row : pos) * ROTARY_DIM], rows * ROTARY_DIM);
        in_.EnQue(local);
        if (withV) {
            v_.EnQue(value);
        }
    }

    __aicore__ inline void Compute(uint32_t rows) {
        const uint32_t elements = TOKEN_ELEMENTS * rows;
        const uint32_t heads = HEADS * rows;
        auto input = in_.DeQue<half>();
        auto output = out_.AllocTensor<half>();
        auto x = work_.Get<float>();
        auto tmp = x[ELEMENTS];
        auto sine = tmp[ELEMENTS];
        auto sum = sine[TILE_ROWS * ROTARY_DIM];
        auto ones = sum[TILE_ROWS * HEADS];
        auto repeated = ones[TILE_ROWS * HEADS];
        Cast(x, input, RoundMode::CAST_NONE, elements);
        Cast(sine, input[ELEMENTS + TILE_ROWS * ROTARY_DIM], RoundMode::CAST_NONE, rows * ROTARY_DIM);
        PipeBarrier<PIPE_V>();
        Mul(tmp, x, x, elements);
        Muls(sine, sine, -1.0f, ROTARY_DIM / 2, rows, {1, 1, ROTARY_DIM / 8, ROTARY_DIM / 8});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sum, tmp, HEAD_DIM, heads, 1, 1, HEAD_DIM / 8);
        PipeBarrier<PIPE_V>();
        Muls(sum, sum, 1.0f / HEAD_DIM, heads);
        PipeBarrier<PIPE_V>();
        Adds(sum, sum, eps_, heads);
        PipeBarrier<PIPE_V>();
        Sqrt(sum, sum, heads);
        PipeBarrier<PIPE_V>();
        Div(sum, ones, sum, heads);
        PipeBarrier<PIPE_V>();
        Brcb(repeated, sum, heads / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(x, x, repeated, HEAD_DIM, heads, {1, 1, 0, HEAD_DIM / 8, HEAD_DIM / 8, 1});
        PipeBarrier<PIPE_V>();
        Cast(output, x, RoundMode::CAST_RINT, elements);
        PipeBarrier<PIPE_V>();
        Cast(x, output, RoundMode::CAST_NONE, elements);
        PipeBarrier<PIPE_V>();
        constexpr uint32_t rotaryHalf = ROTARY_DIM / 2;
        const uint8_t floatStride = rows * HEAD_DIM / 8;
        const uint8_t halfStride = rows * HEAD_DIM / 16;
        const BinaryRepeatParams broadcast{1, 1, 1, floatStride, floatStride, 0};
        const BinaryRepeatParams halfBroadcast{1, 1, 1, halfStride, halfStride, 0};
        for (uint32_t offset = 0; offset < rows; ++offset) {
            const uint32_t base = offset * HEAD_DIM;
            Mul(tmp[base], x[base + rotaryHalf], sine[offset * ROTARY_DIM], rotaryHalf, HEADS, broadcast);
            Mul(tmp[base + rotaryHalf], x[base], sine[offset * ROTARY_DIM + rotaryHalf], rotaryHalf, HEADS, broadcast);
            Mul(output[base], output[base], input[ELEMENTS + offset * ROTARY_DIM], ROTARY_DIM, HEADS, halfBroadcast);
        }
        PipeBarrier<PIPE_V>();
        auto partner = work_.Get<half>();
        Cast(partner, tmp, RoundMode::CAST_RINT, elements);
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams repeatParams{1, 1, 1, HEAD_DIM / 16, HEAD_DIM / 16, HEAD_DIM / 16};
        Add(output, output, partner, ROTARY_DIM, heads, repeatParams);
        in_.FreeTensor(input);
        out_.EnQue(output);
    }

    __aicore__ inline void Store(const LocalTensor<half> &data, uint32_t row, uint32_t branch, uint32_t rows) {
        const uint32_t offset = ((branch * tokens_ + (row / seq_) * seq_) * HEADS + row % seq_) * HEAD_DIM;
        DataCopyExtParams strided{HEADS, rows * HEAD_DIM * 2, 0, (seq_ - rows) * HEAD_DIM * 2, 0};
        DataCopyPad(dst_[offset], data, strided);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> in_;
    TQue<QuePosition::VECOUT, 2> out_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> v_;
    TBuf<QuePosition::VECCALC> work_;
    GlobalTensor<half> src_, cos_, sin_, dst_;
    uint32_t batch_, seq_, tokens_, tilesPerBatch_, tiles_;
    bool cosBatch_, sinBatch_, copyValue_;
    float eps_;
};
} // namespace

extern "C" __global__ __aicore__ void h3_vae_qkv_norm_rope(
    GM_ADDR qkv, GM_ADDR cos, GM_ADDR sin, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(data, tiling);
    H3VaeQkvNormRopeKernel op;
    op.Init(qkv, cos, sin, out, data);
    op.Run();
}

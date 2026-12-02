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
 *
 * Ported from the measured H3 Video VAE decoder kernel. Q and K+V share the
 * token stream on alternating AIV cores; the arithmetic and rounding points
 * are unchanged.
 */

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t HEADS = 32;
constexpr uint32_t HEAD_DIM = 64;
constexpr uint32_t ROTARY_DIM = 48;
constexpr uint32_t ELEMENTS = HEADS * HEAD_DIM;

class H3VaeQkvNormRopeKernel {
  public:
    __aicore__ inline void Init(GM_ADDR qkv, GM_ADDR cos, GM_ADDR sin, GM_ADDR out,
        const H3VaeQkvNormRopeTilingData &tiling)
    {
        batch_ = tiling.batch;
        seq_ = tiling.seq;
        tokens_ = batch_ * seq_;
        cosBatch_ = tiling.cosBatch != 0;
        sinBatch_ = tiling.sinBatch != 0;
        eps_ = tiling.eps;
        copyValue_ = tiling.copyValue != 0;
        src_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(qkv), tokens_ * HEADS * 3 * HEAD_DIM);
        cos_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(cos), (cosBatch_ ? tokens_ : seq_) * ROTARY_DIM);
        sin_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(sin), (sinBatch_ ? tokens_ : seq_) * ROTARY_DIM);
        dst_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out),
            tokens_ * HEADS * HEAD_DIM * (copyValue_ ? 3 : 2));
        pipe_.InitBuffer(in_, 2, (ELEMENTS + 2 * ROTARY_DIM) * sizeof(half));
        pipe_.InitBuffer(out_, 2, ELEMENTS * sizeof(half));
        if (copyValue_) {
            pipe_.InitBuffer(v_, 2, ELEMENTS * sizeof(half));
        }
        pipe_.InitBuffer(work_, (2 * ELEMENTS + 2 * ROTARY_DIM + 10 * HEADS) * sizeof(float));
    }

    __aicore__ inline void Run()
    {
        const uint32_t core = GetBlockIdx();
        const uint32_t branch = core & 1U;
        const uint32_t first = core / 2U;
        const uint32_t step = GetBlockNum() / 2U;
        const bool withV = branch == 1U && copyValue_;
        if (first >= tokens_) {
            return;
        }
        CopyIn(first, branch, withV);
        for (uint32_t row = first; row < tokens_; row += step) {
            if (row + step < tokens_) {
                CopyIn(row + step, branch, withV);
            }
            if (withV) {
                auto value = v_.DeQue<half>();
                Store(value, row, 2);
                v_.FreeTensor(value);
            }
            Compute();
            auto output = out_.DeQue<half>();
            Store(output, row, branch);
            out_.FreeTensor(output);
        }
    }

  private:
    __aicore__ inline void CopyIn(uint32_t row, uint32_t branch, bool withV)
    {
        auto local = in_.AllocTensor<half>();
        // Physical source: [token, head, (Q,K,V)*64], contiguous 128 B per head.
        DataCopyParams interleaved{HEADS, HEAD_DIM * sizeof(half) / 32,
            2 * HEAD_DIM * sizeof(half) / 32, 0};
        DataCopy(local, src_[row * HEADS * 3 * HEAD_DIM + branch * HEAD_DIM], interleaved);
        const uint32_t pos = row % seq_;
        DataCopy(local[ELEMENTS], cos_[(cosBatch_ ? row : pos) * ROTARY_DIM], ROTARY_DIM);
        DataCopy(local[ELEMENTS + ROTARY_DIM], sin_[(sinBatch_ ? row : pos) * ROTARY_DIM], ROTARY_DIM);
        in_.EnQue(local);
        if (withV) {
            auto value = v_.AllocTensor<half>();
            DataCopy(value, src_[row * HEADS * 3 * HEAD_DIM + 2 * HEAD_DIM], interleaved);
            v_.EnQue(value);
        }
    }

    __aicore__ inline void Compute()
    {
        auto input = in_.DeQue<half>();
        auto output = out_.AllocTensor<half>();
        auto x = work_.Get<float>();
        auto tmp = x[ELEMENTS];
        auto cosine = tmp[ELEMENTS];
        auto sine = cosine[ROTARY_DIM];
        auto sum = sine[ROTARY_DIM];
        auto ones = sum[HEADS];
        auto repeated = ones[HEADS];
        Cast(x, input, RoundMode::CAST_NONE, ELEMENTS);
        Cast(cosine, input[ELEMENTS], RoundMode::CAST_NONE, ROTARY_DIM);
        Cast(sine, input[ELEMENTS + ROTARY_DIM], RoundMode::CAST_NONE, ROTARY_DIM);
        PipeBarrier<PIPE_V>();
        in_.FreeTensor(input);
        Mul(tmp, x, x, ELEMENTS);
        Muls(sine, sine, -1.0f, ROTARY_DIM / 2);
        Duplicate(ones, 1.0f, HEADS);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sum, tmp, HEAD_DIM, HEADS, 1, 1, HEAD_DIM / 8);
        PipeBarrier<PIPE_V>();
        Muls(sum, sum, 1.0f / HEAD_DIM, HEADS);
        PipeBarrier<PIPE_V>();
        Adds(sum, sum, eps_, HEADS);
        PipeBarrier<PIPE_V>();
        Sqrt(sum, sum, HEADS);
        PipeBarrier<PIPE_V>();
        Div(sum, ones, sum, HEADS);
        PipeBarrier<PIPE_V>();
        Brcb(repeated, sum, HEADS / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(x, x, repeated, HEAD_DIM, HEADS, {1, 1, 0, HEAD_DIM / 8, HEAD_DIM / 8, 1});
        PipeBarrier<PIPE_V>();
        // Keep the FP16 rounding between the native norm and rotary kernels.
        Cast(output, x, RoundMode::CAST_RINT, ELEMENTS);
        PipeBarrier<PIPE_V>();
        Cast(x, output, RoundMode::CAST_NONE, ELEMENTS);
        PipeBarrier<PIPE_V>();
        constexpr uint32_t half = ROTARY_DIM / 2;
        const BinaryRepeatParams broadcast{1, 1, 1, HEAD_DIM / 8, HEAD_DIM / 8, 0};
        Mul(tmp, x[half], sine, half, HEADS, broadcast);
        Mul(tmp[half], x, sine[half], half, HEADS, broadcast);
        PipeBarrier<PIPE_V>();
        Mul(x, x, cosine, half, HEADS, broadcast);
        Mul(x[half], x[half], cosine[half], half, HEADS, broadcast);
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams rows{1, 1, 1, HEAD_DIM / 8, HEAD_DIM / 8, HEAD_DIM / 8};
        Add(x, x, tmp, ROTARY_DIM, HEADS, rows);
        PipeBarrier<PIPE_V>();
        Cast(output, x, RoundMode::CAST_RINT, ELEMENTS);
        out_.EnQue(output);
    }

    __aicore__ inline void Store(const LocalTensor<half> &data, uint32_t row, uint32_t branch)
    {
        const uint32_t offset = ((branch * tokens_ + (row / seq_) * seq_) * HEADS + row % seq_) * HEAD_DIM;
        DataCopyExtParams strided{HEADS, HEAD_DIM * sizeof(half), 0, (seq_ - 1) * HEAD_DIM * 2, 0};
        DataCopyPad(dst_[offset], data, strided);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> in_;
    TQue<QuePosition::VECOUT, 2> out_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> v_;
    TBuf<QuePosition::VECCALC> work_;
    GlobalTensor<half> src_, cos_, sin_, dst_;
    uint32_t batch_, seq_, tokens_;
    bool cosBatch_, sinBatch_, copyValue_;
    float eps_;
};
} // namespace

extern "C" __global__ __aicore__ void h3_vae_qkv_norm_rope(GM_ADDR qkv, GM_ADDR cos, GM_ADDR sin, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(data, tiling);
    H3VaeQkvNormRopeKernel op;
    op.Init(qkv, cos, sin, out, data);
    op.Run();
}

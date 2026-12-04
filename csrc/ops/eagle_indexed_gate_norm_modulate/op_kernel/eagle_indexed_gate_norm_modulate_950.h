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
#ifndef EAGLE_INDEXED_GATE_NORM_MODULATE_950_H
#define EAGLE_INDEXED_GATE_NORM_MODULATE_950_H

#include "eagle_indexed_gate_norm_modulate_vf_950.h"

namespace eagle_indexed_gate {
template <typename Input, typename Output, typename Index> class Kernel950 {
  public:
    __aicore__ inline void Init(GM_ADDR residual, GM_ADDR gate, GM_ADDR branch, GM_ADDR weight, GM_ADDR shift,
        GM_ADDR scale, GM_ADDR indices, GM_ADDR residualOut, GM_ADDR modulatedOut,
        const EagleIndexedGateNormModulateTilingData &data) {
        data_ = data;
        rows_[RESIDUAL].SetGlobalBuffer((__gm__ Input *)residual);
        rows_[GATE].SetGlobalBuffer((__gm__ Input *)gate + data.gateColStart);
        rows_[BRANCH].SetGlobalBuffer((__gm__ Input *)branch);
        rows_[SHIFT].SetGlobalBuffer((__gm__ Input *)shift + data.shiftColStart);
        rows_[SCALE].SetGlobalBuffer((__gm__ Input *)scale + data.scaleColStart);
        weight_.SetGlobalBuffer((__gm__ Input *)weight);
        indices_.SetGlobalBuffer((__gm__ Index *)indices);
        residualOut_.SetGlobalBuffer((__gm__ Output *)residualOut);
        modulatedOut_.SetGlobalBuffer((__gm__ Output *)modulatedOut);
        // alignedSize rounds to 128 elements, so even the last full register
        // load stays in its own row. GM DMA always uses the actual hiddenSize.
        pipe_.InitBuffer(weights_, 1, data_.alignedSize * sizeof(Input));
        pipe_.InitBuffer(input_, 2, ROW_INPUTS * data_.alignedSize * sizeof(Input));
        pipe_.InitBuffer(output_, 2, 2 * data_.alignedSize * sizeof(Output));
    }

    __aicore__ inline void Process() {
        if (data_.normInFp32) {
            if (data_.normOutFp32) {
                ProcessRows<true, true>();
            } else {
                ProcessRows<true, false>();
            }
        } else if (data_.normOutFp32) {
            ProcessRows<false, true>();
        } else {
            ProcessRows<false, false>();
        }
    }

  private:
    template <bool NormInFp32, bool NormOutFp32> __aicore__ inline void ProcessRows() {
        const int64_t core = GetBlockIdx();
        const int64_t quotient = data_.rows / data_.usedCores;
        const int64_t remainder = data_.rows % data_.usedCores;
        const int64_t begin = core * quotient + (core < remainder ? core : remainder);
        const int64_t end = begin + quotient + (core < remainder ? 1 : 0);
        if (begin == end) {
            return;
        }
        auto weight = weights_.AllocTensor<Input>();
        Load(weight, weight_);
        weights_.EnQue(weight);
        bool valid = Prefetch(begin);
        weight = weights_.DeQue<Input>();
        for (int64_t row = begin; row < end; ++row) {
            const bool nextValid = row + 1 < end && Prefetch(row + 1);
            auto out = output_.AllocTensor<Output>();
            auto outPtr = (__ubuf__ Output *)out.GetPhyAddr();
            if (valid) {
                auto input = input_.DeQue<Input>();
                asc_vf_call<ComputeRow<Input, Output, NormInFp32, NormOutFp32>>(outPtr,
                    (__ubuf__ Input *)input.GetPhyAddr(), (__ubuf__ Input *)weight.GetPhyAddr(), data_.hiddenSize,
                    data_.alignedSize, data_.inverseHidden, data_.eps);
                input_.FreeTensor(input);
            } else {
                union {
                    uint32_t bits;
                    float value;
                } quietNan;
                quietNan.bits = 0x7fc00000U;
                asc_vf_call<FillInvalid<Output>>(outPtr, data_.hiddenSize, data_.alignedSize, quietNan.value);
            }
            output_.EnQue(out);
            out = output_.DeQue<Output>();
            const int64_t offset = row * data_.hiddenSize;
            DataCopyExtParams copy{1, static_cast<uint32_t>(data_.hiddenSize * sizeof(Output)), 0, 0, 0};
            DataCopyPad<Output, PaddingMode::Normal>(residualOut_[offset], out, copy);
            DataCopyPad<Output, PaddingMode::Normal>(modulatedOut_[offset], out[data_.alignedSize], copy);
            output_.FreeTensor(out);
            valid = nextValid;
        }
        weights_.FreeTensor(weight);
    }

    __aicore__ inline void Load(const LocalTensor<Input> &dst, const GlobalTensor<Input> &src) {
        DataCopyExtParams copy{1, static_cast<uint32_t>(data_.hiddenSize * sizeof(Input)), 0, 0, 0};
        DataCopyPadExtParams<Input> padding{};
        padding.isPad = false;
        DataCopyPad<Input, PaddingMode::Normal>(dst, src, copy, padding);
    }

    __aicore__ inline bool Prefetch(int64_t row) {
        const int64_t index = static_cast<int64_t>(indices_.GetValue(row));
        if (index < 0 || index >= data_.indexedRows) {
            return false;
        }
        const int64_t rowOffset = row * data_.hiddenSize;
        auto input = input_.AllocTensor<Input>();
        Load(input, rows_[RESIDUAL][rowOffset]);
        Load(input[GATE * data_.alignedSize], rows_[GATE][index * data_.gateRowStride]);
        Load(input[BRANCH * data_.alignedSize], rows_[BRANCH][rowOffset]);
        Load(input[SHIFT * data_.alignedSize], rows_[SHIFT][index * data_.shiftRowStride]);
        Load(input[SCALE * data_.alignedSize], rows_[SCALE][index * data_.scaleRowStride]);
        input_.EnQue(input);
        return true;
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> weights_;
    TQue<QuePosition::VECIN, 2> input_;
    TQue<QuePosition::VECOUT, 2> output_;
    GlobalTensor<Input> rows_[ROW_INPUTS], weight_;
    GlobalTensor<Index> indices_;
    GlobalTensor<Output> residualOut_, modulatedOut_;
    EagleIndexedGateNormModulateTilingData data_;
};
} // namespace eagle_indexed_gate
#endif

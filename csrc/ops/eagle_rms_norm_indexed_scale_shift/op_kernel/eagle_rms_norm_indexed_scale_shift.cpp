/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All Rights Reserved.
 * MindIE-SD is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */
#include "kernel_operator.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
namespace EagleRmsNormIndexedScaleShift {
using namespace AscendC;

constexpr uint32_t X_SLOTS = 3;
constexpr Reg::CastTrait TO_FP32 = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr Reg::CastTrait TO_BF16 = {
    Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__simd_vf__ inline void ConvertWeightVf(__ubuf__ float *dst, __ubuf__ bfloat16_t *src, uint32_t hidden) {
    const uint32_t lanes = GetVecLen() / sizeof(float);
    uint32_t remaining = hidden;
    Reg::RegTensor<bfloat16_t> raw;
    Reg::RegTensor<float> value;
    for (uint32_t offset = 0; offset < hidden; offset += lanes) {
        Reg::MaskReg mask = Reg::UpdateMask<float>(remaining);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, src + offset);
        Reg::Cast<float, bfloat16_t, TO_FP32>(value, raw, mask);
        Reg::StoreAlign(dst + offset, value, mask);
    }
}

// The existing normalized row first holds FP32 X, then is normalized in place.
// Accumulate FP32 lane sums, then reduce the lanes to obtain the row sum.
__simd_vf__ inline void NormalizeFp32Vf(__ubuf__ float *row, __ubuf__ float *weight, uint32_t hidden, float eps) {
    const uint32_t lanes = GetVecLen() / sizeof(float);
    Reg::MaskReg all = Reg::CreateMask<float>();
    Reg::RegTensor<float> value;
    Reg::RegTensor<float> square;
    Reg::RegTensor<float> accumulator;
    Reg::RegTensor<float> rstd;
    Reg::RegTensor<float> parameter;
    Reg::Duplicate(accumulator, 0.0f, all);
    // PreserveXfp32Vf stores valid FP32 X and zeroed padding together.
    for (uint32_t offset = 0; offset < hidden; offset += lanes) {
        Reg::LoadAlign(value, row + offset);
        Reg::Mul(square, value, value, all);
        Reg::Add(accumulator, accumulator, square, all);
    }
    Reg::Reduce<Reg::ReduceType::SUM>(rstd, accumulator, all);
    Reg::Duplicate<float, Reg::HighLowPart::LOWEST, Reg::MaskMergeMode::ZEROING>(rstd, rstd, all);
    Reg::Muls(rstd, rstd, 1.0f / static_cast<float>(hidden), all);
    Reg::Adds(rstd, rstd, eps, all);
    Reg::Sqrt(rstd, rstd, all);
    Reg::Duplicate(parameter, 1.0f, all);
    Reg::Div(rstd, parameter, rstd, all);

    uint32_t remaining = hidden;
    for (uint32_t offset = 0; offset < hidden; offset += lanes) {
        Reg::MaskReg mask = Reg::UpdateMask<float>(remaining);
        Reg::LoadAlign(value, row + offset);
        Reg::Mul(value, value, rstd, mask);
        Reg::LoadAlign(parameter, weight + offset);
        Reg::Mul(value, value, parameter, mask);
        Reg::StoreAlign(row + offset, value, mask);
    }
}

__simd_vf__ inline void PreserveXfp32Vf(__ubuf__ float *dst, __ubuf__ bfloat16_t *src, uint32_t hidden) {
    const uint32_t lanes = GetVecLen() / sizeof(float);
    Reg::MaskReg all = Reg::CreateMask<float>();
    uint32_t remaining = hidden;
    Reg::RegTensor<bfloat16_t> raw;
    Reg::RegTensor<float> value;
    for (uint32_t offset = 0; offset < hidden; offset += lanes) {
        Reg::MaskReg mask = Reg::UpdateMask<float>(remaining);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, src + offset);
        Reg::Cast<float, bfloat16_t, TO_FP32>(value, raw, mask);
        // Store zeroed tail lanes too, so the reduction never reads stale padding.
        Reg::StoreAlign(dst + offset, value, all);
    }
}

__simd_vf__ inline void ModulateVf(__ubuf__ bfloat16_t *dst, __ubuf__ float *normalized, __ubuf__ bfloat16_t *scale,
    __ubuf__ bfloat16_t *shift, uint32_t hidden) {
    const uint32_t lanes = GetVecLen() / sizeof(float);
    uint32_t remaining = hidden;
    Reg::RegTensor<bfloat16_t> raw;
    Reg::RegTensor<bfloat16_t> result;
    Reg::RegTensor<float> value;
    Reg::RegTensor<float> parameter;
    for (uint32_t offset = 0; offset < hidden; offset += lanes) {
        Reg::MaskReg mask = Reg::UpdateMask<float>(remaining);
        Reg::LoadAlign(value, normalized + offset);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, scale + offset);
        Reg::Cast<float, bfloat16_t, TO_FP32>(parameter, raw, mask);
        Reg::Adds(parameter, parameter, 1.0f, mask);
        Reg::Mul(value, value, parameter, mask);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, shift + offset);
        Reg::Cast<float, bfloat16_t, TO_FP32>(parameter, raw, mask);
        Reg::Add(value, value, parameter, mask);
        Reg::Cast<bfloat16_t, float, TO_BF16>(result, value, mask);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst + offset, result, mask);
    }
}

template <typename Index> class Kernel {
  public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR shift, GM_ADDR scale, GM_ADDR indices, GM_ADDR y,
        const EagleRmsNormIndexedScaleShiftTilingData &data) {
        const uint32_t core = GetBlockIdx();
        begin_ = core * data.rowsPerCore + (core < data.extraCoreCount ? core : data.extraCoreCount);
        count_ = data.rowsPerCore + (core < data.extraCoreCount ? 1 : 0);
        hidden_ = data.hiddenSize;
        xRowStride_ = data.xRowStride;
        indexedRows_ = data.indexedRows;
        eps_ = data.eps;
        if (count_ == 0) {
            return;
        }
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
        weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
        shiftGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(shift));
        scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(scale));
        indexGm_.SetGlobalBuffer(reinterpret_cast<__gm__ Index *>(indices));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y));

        pipe_.InitBuffer(arena_, data.arenaBytes);
        weight_ = arena_.GetWithOffset<float>(data.alignedSize, data.weightOffset);
        normalized_ = arena_.GetWithOffset<float>(data.alignedSize, data.normOffset);
        const uint32_t slotBytes = data.alignedSize * sizeof(bfloat16_t);
        for (uint32_t slot = 0; slot < X_SLOTS; ++slot) {
            x_[slot] = arena_.GetWithOffset<bfloat16_t>(data.alignedSize, data.xOffset + slot * slotBytes);
            xReady_[slot] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
            xFree_[slot] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE2>());
        }
        for (uint32_t slot = 0; slot < 2; ++slot) {
            scale_[slot] = arena_.GetWithOffset<bfloat16_t>(data.alignedSize, data.scaleOffset + slot * slotBytes);
            shift_[slot] = arena_.GetWithOffset<bfloat16_t>(data.alignedSize, data.shiftOffset + slot * slotBytes);
            y_[slot] = arena_.GetWithOffset<bfloat16_t>(data.alignedSize, data.yOffset + slot * slotBytes);
            paramReady_[slot] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
            paramFree_[slot] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE2>());
            yReady_[slot] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE3>());
            yFree_[slot] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_V>());
        }
    }

    __aicore__ inline void Process() {
        if (count_ == 0) {
            return;
        }
        LoadWeight();
        for (uint32_t slot = 0; slot < X_SLOTS && slot < count_; ++slot) {
            PrefetchX(slot, slot);
            if (slot < 2) {
                PrefetchParameters(slot, slot);
            }
        }
        for (int64_t row = 0; row < count_; ++row) {
            const uint32_t slot = static_cast<uint32_t>(row % 2);
            const uint32_t xSlot = static_cast<uint32_t>(row % X_SLOTS);
            WaitFlag<HardEvent::MTE2_V>(xReady_[xSlot]);
            PreserveXfp32Vf(reinterpret_cast<__ubuf__ float *>(normalized_.GetPhyAddr()),
                reinterpret_cast<__ubuf__ bfloat16_t *>(x_[xSlot].GetPhyAddr()), hidden_);
            if (row + X_SLOTS < count_) {
                // Refill the X slot as soon as the cast has consumed it.
                SetFlag<HardEvent::V_MTE2>(xFree_[xSlot]);
                WaitFlag<HardEvent::V_MTE2>(xFree_[xSlot]);
                PrefetchX(xSlot, row + X_SLOTS);
            }
            PipeBarrier<PIPE_V>(); // FP32 X stores must finish before reduction loads.
            NormalizeFp32Vf(reinterpret_cast<__ubuf__ float *>(normalized_.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float *>(weight_.GetPhyAddr()), hidden_, eps_);

            WaitFlag<HardEvent::MTE2_V>(paramReady_[slot]);
            if (row >= 2) {
                // Only modulation writes Y; normalization may run while the old Y is still in flight.
                WaitFlag<HardEvent::MTE3_V>(yFree_[slot]);
            }
            PipeBarrier<PIPE_V>(); // NormalizeFp32Vf stores -> ModulateVf loads of the FP32 work row.
            if (validGroup_[slot]) {
                ModulateVf(reinterpret_cast<__ubuf__ bfloat16_t *>(y_[slot].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float *>(normalized_.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ bfloat16_t *>(scale_[slot].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ bfloat16_t *>(shift_[slot].GetPhyAddr()), hidden_);
            } else {
                // BF16 quiet NaN marks the invalid row without using either parameter table.
                Duplicate(y_[slot].ReinterpretCast<uint16_t>(), uint16_t{0x7fc0}, hidden_);
            }
            if (row + 2 < count_) {
                // Both parameter rows have been consumed. Their next DMA is independent of output DMA.
                SetFlag<HardEvent::V_MTE2>(paramFree_[slot]);
                WaitFlag<HardEvent::V_MTE2>(paramFree_[slot]);
                PrefetchParameters(slot, row + 2);
            }
            SetFlag<HardEvent::V_MTE3>(yReady_[slot]);
            WaitFlag<HardEvent::V_MTE3>(yReady_[slot]);
            DataCopyExtParams outputCopy{1, hidden_ * static_cast<uint32_t>(sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPad(yGm_[(begin_ + row) * hidden_], y_[slot], outputCopy);
            SetFlag<HardEvent::MTE3_V>(yFree_[slot]);
            PipeBarrier<PIPE_V>(); // Finish reading normalized_ before the next row overwrites it.
        }
        DrainAndRelease();
    }

  private:
    __aicore__ inline void CopyBf16(const LocalTensor<bfloat16_t> &dst, const GlobalTensor<bfloat16_t> &src) {
        DataCopyExtParams copy{1, hidden_ * static_cast<uint32_t>(sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> padding{false, 0, 0, static_cast<bfloat16_t>(0)};
        DataCopyPad(dst, src, copy, padding);
    }

    __aicore__ inline void LoadWeight() {
        // X0 is unused at startup: stage weight there, then release it before the first X DMA.
        CopyBf16(x_[0], weightGm_);
        SetFlag<HardEvent::MTE2_V>(xReady_[0]);
        WaitFlag<HardEvent::MTE2_V>(xReady_[0]);
        ConvertWeightVf(reinterpret_cast<__ubuf__ float *>(weight_.GetPhyAddr()),
            reinterpret_cast<__ubuf__ bfloat16_t *>(x_[0].GetPhyAddr()), hidden_);
        SetFlag<HardEvent::V_MTE2>(xFree_[0]);
        WaitFlag<HardEvent::V_MTE2>(xFree_[0]);
    }

    __aicore__ inline void PrefetchX(uint32_t slot, int64_t row) {
        CopyBf16(x_[slot], xGm_[(begin_ + row) * xRowStride_]);
        SetFlag<HardEvent::MTE2_V>(xReady_[slot]);
    }

    __aicore__ inline void PrefetchParameters(uint32_t slot, int64_t row) {
        // Immutable scalar index read, like eagle_indexed_gate_norm_modulate.
        // No whole-core index allocation, so N and rows/core are not limited by UB.
        const int64_t group = static_cast<int64_t>(indexGm_.GetValue(begin_ + row));
        validGroup_[slot] = group >= 0 && group < indexedRows_;
        if (validGroup_[slot] && group != cachedGroup_[slot]) {
            CopyBf16(scale_[slot], scaleGm_[group * hidden_]);
            CopyBf16(shift_[slot], shiftGm_[group * hidden_]);
            cachedGroup_[slot] = group;
        }
        // Process waits on this slot on a cache hit or an invalid index too.
        SetFlag<HardEvent::MTE2_V>(paramReady_[slot]);
    }

    __aicore__ inline void DrainAndRelease() {
        for (uint32_t slot = 0; slot < X_SLOTS; ++slot) {
            pipe_.ReleaseEventID<HardEvent::MTE2_V>(xReady_[slot]);
            pipe_.ReleaseEventID<HardEvent::V_MTE2>(xFree_[slot]);
        }
        for (uint32_t slot = 0; slot < 2; ++slot) {
            if (static_cast<int64_t>(slot) < count_) {
                WaitFlag<HardEvent::MTE3_V>(yFree_[slot]);
            }
            pipe_.ReleaseEventID<HardEvent::MTE2_V>(paramReady_[slot]);
            pipe_.ReleaseEventID<HardEvent::V_MTE2>(paramFree_[slot]);
            pipe_.ReleaseEventID<HardEvent::V_MTE3>(yReady_[slot]);
            pipe_.ReleaseEventID<HardEvent::MTE3_V>(yFree_[slot]);
        }
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> arena_;
    GlobalTensor<bfloat16_t> xGm_, weightGm_, shiftGm_, scaleGm_, yGm_;
    GlobalTensor<Index> indexGm_;
    LocalTensor<float> weight_, normalized_;
    LocalTensor<bfloat16_t> x_[X_SLOTS], scale_[2], shift_[2], y_[2];
    event_t xReady_[X_SLOTS], xFree_[X_SLOTS], paramReady_[2], paramFree_[2], yReady_[2], yFree_[2];
    int64_t begin_{0};
    int64_t count_{0};
    int64_t indexedRows_{0};
    int64_t xRowStride_{0};
    int64_t cachedGroup_[2]{-1, -1};
    bool validGroup_[2]{};
    uint32_t hidden_{0};
    float eps_{0.0f};
};
} // namespace EagleRmsNormIndexedScaleShift
#endif

extern "C" __global__ __aicore__ void eagle_rms_norm_indexed_scale_shift(GM_ADDR x, GM_ADDR weight, GM_ADDR shift,
    GM_ADDR scale, GM_ADDR indices, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    GET_TILING_DATA(data, tiling);
    if (AscendC::GetBlockIdx() >= data.usedCores) {
        return;
    }
    if (TILING_KEY_IS(0)) {
        EagleRmsNormIndexedScaleShift::Kernel<int32_t> op;
        op.Init(x, weight, shift, scale, indices, y, data);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        EagleRmsNormIndexedScaleShift::Kernel<int64_t> op;
        op.Init(x, weight, shift, scale, indices, y, data);
        op.Process();
    }
#endif
}

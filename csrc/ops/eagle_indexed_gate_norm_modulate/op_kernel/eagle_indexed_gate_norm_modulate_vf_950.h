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
#ifndef EAGLE_INDEXED_GATE_NORM_MODULATE_VF_950_H
#define EAGLE_INDEXED_GATE_NORM_MODULATE_VF_950_H

#include "kernel_operator.h"

namespace eagle_indexed_gate {
using namespace AscendC;
namespace V = AscendC::Reg;
enum RowInput : uint32_t { RESIDUAL, GATE, BRANCH, SHIFT, SCALE, ROW_INPUTS };
constexpr uint32_t FP32_LANES = 64;
constexpr V::CastTrait WIDEN = {V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait NARROW = {
    V::RegLayout::ZERO, V::SatMode::NO_SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <typename T>
__simd_callee__ inline void LoadFloat(V::RegTensor<float> &value, __ubuf__ T *ptr, V::MaskReg &valid) {
    V::RegTensor<T> raw;
    V::LoadAlign<T, V::LoadDist::DIST_UNPACK_B16>(raw, ptr);
    V::Cast<float, T, WIDEN>(value, raw, valid);
}

template <typename T>
__simd_callee__ inline void StoreOutput(__ubuf__ T *ptr, V::RegTensor<float> &value, V::MaskReg &valid) {
    V::RegTensor<T> raw;
    V::Cast<T, float, NARROW>(raw, value, valid);
    V::StoreAlign<T, V::StoreDist::DIST_PACK_B32>(ptr, raw, valid);
}

__simd_callee__ inline void RoundThroughBf16(V::RegTensor<float> &value, V::MaskReg &valid) {
    V::RegTensor<bfloat16_t> rounded;
    V::Cast<bfloat16_t, float, NARROW>(rounded, value, valid);
    V::Cast<float, bfloat16_t, WIDEN>(value, rounded, valid);
}

template <bool NormInFp32, typename T>
__simd_callee__ inline void Update(
    V::RegTensor<float> &updated, __ubuf__ T *input, uint32_t pitch, V::MaskReg &valid, V::MaskReg &all) {
    V::RegTensor<float> gate, branch, residual;
    LoadFloat(gate, input + GATE * pitch, valid);
    LoadFloat(branch, input + BRANCH * pitch, valid);
    LoadFloat(residual, input + RESIDUAL * pitch, valid);
    // Widen explicitly zeros padded lanes before the unmasked accumulation.
    V::Mul(updated, gate, branch, all);
    V::Add(updated, residual, updated, all);
    if constexpr (!NormInFp32) {
        RoundThroughBf16(updated, valid);
    }
}

template <typename Input, typename Output, bool NormInFp32, bool NormOutFp32>
__simd_vf__ inline void ComputeRow(__ubuf__ Output *out, __ubuf__ Input *input, __ubuf__ Input *weight, uint32_t width,
    uint32_t pitch, float inverseHidden, float eps) {
    V::MaskReg all = V::CreateMask<float, V::MaskPattern::ALL>();
    V::RegTensor<float> sum;
    V::Duplicate(sum, 0.0f);
    const uint16_t repeats = (width + FP32_LANES - 1) / FP32_LANES;
    uint32_t remaining = width;
    for (uint16_t i = 0; i < repeats; ++i) {
        const uint32_t offset = i * FP32_LANES;
        auto valid = V::UpdateMask<float>(remaining);
        V::RegTensor<float> updated, square;
        Update<NormInFp32>(updated, input + offset, pitch, valid, all);
        StoreOutput(out + offset, updated, valid);
        V::Mul(square, updated, updated, all);
        V::Add(sum, sum, square, all);
    }
    V::Reduce<V::ReduceType::SUM>(sum, sum, all);
    V::Duplicate(sum, sum, all);
    V::Muls(sum, sum, inverseHidden, all);
    V::Adds(sum, sum, eps, all);
    V::Sqrt(sum, sum, all);
    V::RegTensor<float> one, inverse;
    V::Duplicate(one, 1.0f);
    V::Div(inverse, one, sum, all);

    // Recompute using the same intermediate precision as the reduction. The
    // first output can have a different dtype from that intermediate.
    remaining = width;
    for (uint16_t i = 0; i < repeats; ++i) {
        const uint32_t offset = i * FP32_LANES;
        auto valid = V::UpdateMask<float>(remaining);
        V::RegTensor<float> updated, w, scale, shift;
        Update<NormInFp32>(updated, input + offset, pitch, valid, all);
        LoadFloat(w, weight + offset, valid);
        LoadFloat(scale, input + SCALE * pitch + offset, valid);
        LoadFloat(shift, input + SHIFT * pitch + offset, valid);
        V::Mul(updated, updated, inverse, valid);
        V::Mul(updated, updated, w, valid);
        if constexpr (!NormOutFp32) {
            RoundThroughBf16(updated, valid);
        }
        V::Adds(scale, scale, 1.0f, valid);
        V::Mul(updated, updated, scale, valid);
        V::Add(updated, updated, shift, valid);
        StoreOutput(out + pitch + offset, updated, valid);
    }
}

template <typename Output>
__simd_vf__ inline void FillInvalid(__ubuf__ Output *out, uint32_t width, uint32_t pitch, float nan) {
    V::RegTensor<float> value;
    V::Duplicate(value, nan);
    uint32_t remaining = width;
    const uint16_t repeats = (width + FP32_LANES - 1) / FP32_LANES;
    for (uint16_t i = 0; i < repeats; ++i) {
        auto valid = V::UpdateMask<float>(remaining);
        StoreOutput(out + i * FP32_LANES, value, valid);
        StoreOutput(out + pitch + i * FP32_LANES, value, valid);
    }
}
} // namespace eagle_indexed_gate
#endif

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

#pragma once
#include "eagle_split_norm_rope_concat_v2_config_950.h"
#include "eagle_split_norm_rope_concat_v2_rstd_950.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
namespace eagle_snrc_v2 {
namespace reg950 {
enum class RotarySpan { LowPartial, LowFull, BothPartial, BothFull };
enum class Pairing { Interleave, Half, GroupedHalf };
constexpr uint16_t HEAD_GROUP = 4;
static_assert(LANES % HEAD_GROUP == 0);

template <bool ropeFused, bool partial, typename T>
__simd_callee__ inline void StoreRotated(__ubuf__ T *out, V::RegTensor<float> &cross, V::RegTensor<float> &x,
    V::RegTensor<float> &cosine, V::MaskReg &active, V::MaskReg &all) {
    // The signed sine product has already rounded to FP32. Only fuse x * cosine.
    if constexpr (ropeFused) {
        V::Mula(cross, x, cosine, active);
    } else {
        V::RegTensor<float> direct;
        V::Mul(direct, x, cosine, active);
        V::Add(cross, direct, cross, active);
    }
    if constexpr (partial) {
        V::Select(cross, cross, x, active);
    }
    Store64(out, cross, all);
}

template <RotarySpan span, Pairing pairing, NormMode normMode, bool ropeFused, bool saveNorm, typename T>
__simd_callee__ inline void RotateStore(__ubuf__ T *out, __ubuf__ T *cache, V::RegTensor<float> &lo,
    V::RegTensor<float> &hi, V::RegTensor<uint32_t> &piLo, V::RegTensor<uint32_t> &piHi, V::MaskReg &fromHiLo,
    V::MaskReg &fromHiHi, V::MaskReg &activeLo, V::MaskReg &activeHi, V::MaskReg &all, V::RegTensor<float> &cl,
    V::RegTensor<float> &ch, V::RegTensor<float> &sl, V::RegTensor<float> &sh) {
    if constexpr (normMode != NormMode::Fp32) {
        RoundNorm<T, saveNorm>(lo, all, cache);
        RoundNorm<T, saveNorm>(hi, all, cache + LANES);
    }
    // Only global Half can swap registers directly. Grouped Half may need
    // both sources for either destination register, including at R=96.
    V::RegTensor<float> a, b;
    if constexpr (pairing == Pairing::Half && span == RotarySpan::BothFull) {
        V::Mul(a, hi, sl, all);
        V::Mul(b, lo, sh, all);
    } else {
        if constexpr (pairing == Pairing::GroupedHalf ||
            (pairing == Pairing::Half && span == RotarySpan::BothPartial)) {
            Gather128(a, lo, hi, piLo, fromHiLo);
        } else {
            V::Gather(a, lo, piLo);
        }
        V::Mul(a, a, sl, activeLo);
        if constexpr (span == RotarySpan::BothFull || span == RotarySpan::BothPartial) {
            if constexpr (pairing == Pairing::GroupedHalf) {
                Gather128(b, lo, hi, piHi, fromHiHi);
            } else if constexpr (pairing == Pairing::Half) {
                V::Gather(b, lo, piHi);
            } else {
                V::Gather(b, hi, piHi);
            }
            V::Mul(b, b, sh, activeHi);
        }
    }
    StoreRotated<ropeFused, span == RotarySpan::LowPartial>(out, a, lo, cl, activeLo, all);
    if constexpr (span == RotarySpan::BothFull || span == RotarySpan::BothPartial) {
        StoreRotated<ropeFused, span == RotarySpan::BothPartial>(out + LANES, b, hi, ch, activeHi, all);
    } else {
        Store64(out + LANES, hi, all);
    }
}

// Sum corresponding lanes before the horizontal reduction, including on the indexed path.
__simd_callee__ inline void SumSquares128(
    V::RegTensor<float> &sum, V::RegTensor<float> &lo, V::RegTensor<float> &hi, V::MaskReg &all) {
    V::RegTensor<float> high;
    V::Mul(sum, lo, lo, all);
    V::Mul(high, hi, hi, all);
    V::Add(sum, sum, high, all);
    V::Reduce<V::ReduceType::SUM>(sum, sum, all);
}

template <uint32_t width, NormMode normMode>
__simd_callee__ inline void RstdFromSum(V::RegTensor<float> &scale, float eps, V::MaskReg &active) {
    V::Muls(scale, scale, 1.0f / width, active);
    V::Adds(scale, scale, eps, active);
    if constexpr (width == DIM && normMode == NormMode::Bf16Gain) {
        // Match the Pro FP32 rounding order before the first BF16 cast.
        static constexpr V::DivSpecificMode mode = {V::MaskMergeMode::ZEROING, true};
        V::RegTensor<float> root, one;
        V::Duplicate(one, 1.0f);
        V::Sqrt(root, scale, active);
        V::Div<float, &mode>(scale, one, root, active);
    } else {
        ComputeRstd(scale, active);
    }
}

// Each BF16 operand widens exactly. Round the product at the existing pre-RoPE boundary.
template <typename T, NormMode normMode>
__simd_callee__ inline void ApplyGain(V::RegTensor<float> &value, V::RegTensor<float> &weight, V::MaskReg &all) {
    if constexpr (normMode == NormMode::Bf16Gain) {
        RoundNorm<T>(value, all);
    }
    V::Mul(value, value, weight, all);
}

// Pack one sum per head into the first output row before RotateStore overwrites it.
template <NormMode normMode, typename T>
__simd_callee__ inline void ComputeMultiHeadRstd(
    V::RegTensor<float> &scales, __ubuf__ T *input, __ubuf__ T *output, uint32_t heads, float eps, V::MaskReg &all) {
    static_assert(LANES * sizeof(float) <= DIM * sizeof(T));
    auto *sums = reinterpret_cast<__ubuf__ float *>(output);
    auto *cursor = sums;
    V::UnalignRegForStore store;
    for (uint16_t h = 0; h < heads; ++h) {
        V::RegTensor<float> lo, hi, sum;
        Load64(lo, input + h * DIM, all);
        Load64(hi, input + h * DIM + LANES, all);
        SumSquares128(sum, lo, hi, all);
        V::StoreUnAlign<float, V::PostLiteral::POST_MODE_UPDATE>(cursor, sum, store, 1);
    }
    V::StoreUnAlignPost(cursor, store, 0);
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
    V::LoadAlign(scales, sums);
    V::LocalMemBar<V::MemType::VEC_LOAD, V::MemType::VEC_STORE>();
    V::MaskReg active = V::UpdateMask<float>(heads);
    RstdFromSum<DIM, normMode>(scales, eps, active);
}

__simd_callee__ inline void BroadcastRstd(V::RegTensor<float> &scale, V::RegTensor<float> &scales, uint32_t head) {
    V::RegTensor<uint32_t> index;
    V::Duplicate(index, head);
    V::Gather(scale, scales, index);
}

template <typename T, RotarySpan span, Pairing pairing, bool affine, NormMode normMode, bool ropeFused, bool saveNorm,
    typename Weight, bool multiHead>
__simd_vf__ inline void ComputeBlock128(__ubuf__ T *output, __ubuf__ T *input, __ubuf__ Weight *weight,
    __ubuf__ RopeT *cosine, __ubuf__ RopeT *sine, __ubuf__ uint32_t *partnerIndices, __ubuf__ uint32_t *cacheIndices,
    __ubuf__ float *signs, uint16_t rows, uint32_t rotaryDim, uint32_t ropeWidth, float eps, uint32_t outputHeadStride,
    __ubuf__ T *cache) {
    V::MaskReg all = V::CreateMask<float, V::MaskPattern::ALL>();
    static_assert(INDEXED_HEADS_950 <= LANES && INDEXED_HEADS_950 % HEAD_GROUP == 0);
    const uint16_t heads = IsSameType<Weight, float>::value ? INDEXED_HEADS_950 : rows;
    V::RegTensor<float> scales;
    if constexpr (multiHead) {
        ComputeMultiHeadRstd<normMode>(scales, input, output, heads, eps, all);
    }
    uint32_t remaining = rotaryDim;
    V::MaskReg activeLo = V::UpdateMask<float>(remaining);
    V::MaskReg activeHi = V::UpdateMask<float>(remaining);
    V::RegTensor<float> cosLo, cosHi, sinLo, sinHi;
    ExpandCache(cosLo, cosHi, cosine, cacheIndices, ropeWidth, all);
    ExpandCache(sinLo, sinHi, sine, cacheIndices, ropeWidth, all);
    {
        V::RegTensor<float> sign;
        V::LoadAlign(sign, signs);
        V::Mul(sinLo, sinLo, sign, all);
        V::LoadAlign(sign, signs + LANES);
        V::Mul(sinHi, sinHi, sign, all);
    }
    V::RegTensor<float> weightLo, weightHi;
    if constexpr (affine) {
        Load64(weightLo, weight, all);
        Load64(weightHi, weight + LANES, all);
    }
    V::RegTensor<uint32_t> partnerLo, partnerHi;
    V::MaskReg fromHiLo, fromHiHi;
    if constexpr (!(pairing == Pairing::Half && span == RotarySpan::BothFull)) {
        V::LoadAlign(partnerLo, partnerIndices);
    }
    if constexpr (span == RotarySpan::BothPartial || (pairing != Pairing::Half && span == RotarySpan::BothFull)) {
        V::LoadAlign(partnerHi, partnerIndices + LANES);
        if constexpr (pairing == Pairing::GroupedHalf) {
            V::Compares<uint32_t, CMPMODE::GE>(fromHiHi, partnerHi, LANES, all);
        }
    }
    if constexpr (pairing == Pairing::GroupedHalf || (pairing == Pairing::Half && span == RotarySpan::BothPartial)) {
        V::Compares<uint32_t, CMPMODE::GE>(fromHiLo, partnerLo, LANES, all);
    }
    // The head stride can differ between the input and the BNSD output.
    const uint16_t groups = multiHead ? heads / HEAD_GROUP : 0;
    const uint16_t tail = multiHead ? 0 : heads;
    for (uint16_t g = 0; g < groups; ++g) {
        const uint32_t first = HEAD_GROUP * g;
        V::RegTensor<float> lo0, hi0, scale0;
        V::RegTensor<float> lo1, hi1, scale1;
        V::RegTensor<float> lo2, hi2, scale2;
        V::RegTensor<float> lo3, hi3, scale3;
        Load64(lo0, input + first * DIM, all);
        Load64(lo1, input + (first + 1) * DIM, all);
        Load64(lo2, input + (first + 2) * DIM, all);
        Load64(lo3, input + (first + 3) * DIM, all);
        Load64(hi0, input + first * DIM + LANES, all);
        Load64(hi1, input + (first + 1) * DIM + LANES, all);
        Load64(hi2, input + (first + 2) * DIM + LANES, all);
        Load64(hi3, input + (first + 3) * DIM + LANES, all);
        BroadcastRstd(scale0, scales, first);
        BroadcastRstd(scale1, scales, first + 1);
        BroadcastRstd(scale2, scales, first + 2);
        BroadcastRstd(scale3, scales, first + 3);
        V::Mul(lo0, lo0, scale0, all);
        V::Mul(lo1, lo1, scale1, all);
        V::Mul(lo2, lo2, scale2, all);
        V::Mul(lo3, lo3, scale3, all);
        V::Mul(hi0, hi0, scale0, all);
        V::Mul(hi1, hi1, scale1, all);
        V::Mul(hi2, hi2, scale2, all);
        V::Mul(hi3, hi3, scale3, all);
        if constexpr (affine) {
            ApplyGain<T, normMode>(lo0, weightLo, all);
            ApplyGain<T, normMode>(lo1, weightLo, all);
            ApplyGain<T, normMode>(lo2, weightLo, all);
            ApplyGain<T, normMode>(lo3, weightLo, all);
            ApplyGain<T, normMode>(hi0, weightHi, all);
            ApplyGain<T, normMode>(hi1, weightHi, all);
            ApplyGain<T, normMode>(hi2, weightHi, all);
            ApplyGain<T, normMode>(hi3, weightHi, all);
        }
        RotateStore<span, pairing, normMode, ropeFused, saveNorm>(output + first * outputHeadStride,
            cache + first * outputHeadStride, lo0, hi0, partnerLo, partnerHi, fromHiLo, fromHiHi, activeLo, activeHi,
            all, cosLo, cosHi, sinLo, sinHi);
        RotateStore<span, pairing, normMode, ropeFused, saveNorm>(output + (first + 1) * outputHeadStride,
            cache + (first + 1) * outputHeadStride, lo1, hi1, partnerLo, partnerHi, fromHiLo, fromHiHi, activeLo,
            activeHi, all, cosLo, cosHi, sinLo, sinHi);
        RotateStore<span, pairing, normMode, ropeFused, saveNorm>(output + (first + 2) * outputHeadStride,
            cache + (first + 2) * outputHeadStride, lo2, hi2, partnerLo, partnerHi, fromHiLo, fromHiHi, activeLo,
            activeHi, all, cosLo, cosHi, sinLo, sinHi);
        RotateStore<span, pairing, normMode, ropeFused, saveNorm>(output + (first + 3) * outputHeadStride,
            cache + (first + 3) * outputHeadStride, lo3, hi3, partnerLo, partnerHi, fromHiLo, fromHiHi, activeLo,
            activeHi, all, cosLo, cosHi, sinLo, sinHi);
    }
    // Do not read or write padding to complete a four-head group.
    for (uint16_t t = 0; t < tail; ++t) {
        const uint32_t first = t;
        V::RegTensor<float> lo0, hi0, scale0;
        Load64(lo0, input + first * DIM, all);
        Load64(hi0, input + first * DIM + LANES, all);
        SumSquares128(scale0, lo0, hi0, all);
        V::Duplicate(scale0, scale0, all);
        RstdFromSum<DIM, normMode>(scale0, eps, all);
        V::Mul(lo0, lo0, scale0, all);
        V::Mul(hi0, hi0, scale0, all);
        if constexpr (affine) {
            ApplyGain<T, normMode>(lo0, weightLo, all);
            ApplyGain<T, normMode>(hi0, weightHi, all);
        }
        RotateStore<span, pairing, normMode, ropeFused, saveNorm>(output + first * outputHeadStride,
            cache + first * outputHeadStride, lo0, hi0, partnerLo, partnerHi, fromHiLo, fromHiHi, activeLo, activeHi,
            all, cosLo, cosHi, sinLo, sinHi);
    }
}

template <typename T, bool affine, NormMode normMode, bool ropeFused>
__simd_vf__ inline void Compute64(__ubuf__ T *out, __ubuf__ T *in, __ubuf__ T *weight, __ubuf__ RopeT *cosine,
    __ubuf__ RopeT *sine, __ubuf__ uint32_t *partner, __ubuf__ uint32_t *cacheMap, __ubuf__ float *signs, uint16_t rows,
    uint32_t rotaryDim, float eps, uint32_t stride) {
    auto all = V::CreateMask<float, V::MaskPattern::ALL>();
    auto active = V::UpdateMask<float>(rotaryDim);
    V::RegTensor<uint32_t> indices, partners;
    V::RegTensor<float> raw, c, s, sign, w;
    V::LoadAlign(indices, cacheMap);
    V::LoadAlign(partners, partner);
    V::LoadAlign(sign, signs);
    Load64(raw, cosine, all);
    V::Gather(c, raw, indices);
    Load64(raw, sine, all);
    V::Gather(s, raw, indices);
    V::Mul(s, s, sign, all);
    if constexpr (affine) {
        Load64(w, weight, all);
    }
#pragma unroll 4
    for (uint16_t row = 0; row < rows; ++row) {
        V::RegTensor<float> x, scale, rotated;
        Load64(x, in + row * LANES, all);
        V::Mul(scale, x, x, all);
        V::Reduce<V::ReduceType::SUM>(scale, scale, all);
        V::Duplicate(scale, scale, all);
        RstdFromSum<LANES, normMode>(scale, eps, all);
        V::Mul(x, x, scale, all);
        if constexpr (affine) {
            ApplyGain<T, normMode>(x, w, all);
        }
        if constexpr (normMode != NormMode::Fp32) {
            RoundNorm<T>(x, all);
        }
        V::Gather(rotated, x, partners);
        V::Mul(rotated, rotated, s, active);
        StoreRotated<ropeFused, true>(out + row * stride, rotated, x, c, active, all);
    }
}
} // namespace reg950
} // namespace eagle_snrc_v2
#endif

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

#pragma once
#include "eagle_split_norm_rope_concat_config_950.h"
#include "eagle_split_norm_rope_concat_reg_950.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
namespace eagle_snrc::reg950 {
// Tail axis (Q/K): eight independent groups of 32 per 256-element load.
// The queue slot is rounded up to this load width. Only valid groups are encoded.
__simd_vf__ inline void StageMax(__ubuf__ bfloat16_t *x, __ubuf__ uint16_t *maxima, uint16_t chunks) {
    auto all = V::CreateMask<uint16_t, V::MaskPattern::ALL>();
    V::RegTensor<uint16_t> mask, even, odd;
    V::Duplicate(mask, static_cast<uint16_t>(0x7f80));
    V::UnalignReg store;
    for (uint16_t i = 0; i < chunks; ++i) {
        V::LoadAlign<uint16_t, V::LoadDist::DIST_DINTLV_B16>(
            even, odd, reinterpret_cast<__ubuf__ uint16_t *>(x) + i * 256);
        V::And(even, even, mask, all);
        V::And(odd, odd, mask, all);
        V::Max(even, even, odd, all);
        V::ReduceDataBlock<V::ReduceType::MAX>(even, even, all);
        V::StoreUnAlign<uint16_t, V::PostLiteral::POST_MODE_UPDATE>(maxima, even, store, 8);
    }
    V::StoreUnAlignPost<uint16_t, V::PostLiteral::POST_MODE_UPDATE>(maxima, store, 0);
}

// Non-tail axis (V): each lane is a channel. Never mix heads, batches or
// adjacent 32-token groups. The missing second group has exponent zero.
template <uint32_t dim>
__simd_vf__ inline void StageMaxS(
    __ubuf__ bfloat16_t *src, __ubuf__ uint16_t *maxima, uint16_t firstRows, uint16_t secondRows) {
    uint32_t channels = dim;
    auto active = V::UpdateMask<uint16_t>(channels);
    V::RegTensor<uint16_t> mask, peak, raw;
    V::Duplicate(mask, static_cast<uint16_t>(0x7f80));
    for (uint16_t g = 0; g < 2; ++g) {
        V::Duplicate(peak, static_cast<uint16_t>(0));
        uint16_t count = g == 0 ? firstRows : secondRows;
        for (uint16_t r = 0; r < count; ++r) {
            V::LoadAlign(raw, reinterpret_cast<__ubuf__ uint16_t *>(src) + (g * V_GROUP_TOKENS + r) * dim);
            V::And(raw, raw, mask, active);
            V::Max(peak, peak, raw, active);
        }
        V::StoreAlign(maxima + g * 128, peak, active);
    }
}

// DynamicMxQuant scale_alg=0. Keep the reciprocal in BF16 exponent position.
template <uint32_t bits>
__simd_callee__ inline void EncodeScale(
    V::RegTensor<uint16_t> &raw, V::RegTensor<uint16_t> &code, V::RegTensor<uint16_t> &mul, V::MaskReg &active) {
    static_assert(bits == 4 || bits == 8, "Only E2M1 and E4M3FN are supported");
    V::RegTensor<uint16_t> bias, limit, zero, special, nanCode, nanMul, delta;
    V::Duplicate(bias, static_cast<uint16_t>(0x7f00));
    V::Duplicate(limit, static_cast<uint16_t>((bits == 4 ? 2 : 8) << 7));
    V::Duplicate(zero, static_cast<uint16_t>(0));
    V::Duplicate(special, static_cast<uint16_t>(0x7f80));
    V::Duplicate(nanCode, static_cast<uint16_t>(255));
    V::Duplicate(nanMul, static_cast<uint16_t>(0x7f81));
    V::MaskReg nonfinite, zeroScale;
    V::Compare<uint16_t, CMPMODE::EQ>(nonfinite, raw, special, active);
    V::Max(delta, raw, limit, active);
    V::Sub(delta, delta, limit, active);
    V::ShiftRights(code, delta, static_cast<int16_t>(7), active);
    V::Select(code, nanCode, code, nonfinite);
    // DynamicMxQuant maps a zero scale code to a zero multiplier, not 2^127.
    // Multiply by +0 so negative inputs retain their sign on conversion.
    V::Compare<uint16_t, CMPMODE::EQ>(zeroScale, code, zero, active);
    V::Sub(mul, bias, delta, active);
    V::Select(mul, nanMul, mul, nonfinite);
    V::Select(mul, zero, mul, zeroScale);
}

template <uint32_t bits>
__simd_vf__ inline void StageScale(
    __ubuf__ uint16_t *maxima, __ubuf__ uint16_t *recip, __ubuf__ int8_t *scales, uint16_t runs, uint32_t groups) {
    for (uint16_t i = 0; i < runs; ++i) {
        auto active = V::UpdateMask<uint16_t>(groups);
        V::RegTensor<uint16_t> raw, code, mul;
        V::LoadAlign(raw, maxima + i * 128);
        EncodeScale<bits>(raw, code, mul, active);
        V::StoreAlign<uint16_t, V::StoreDist::DIST_PACK_B16>(
            reinterpret_cast<__ubuf__ uint16_t *>(scales) + i * 64, code, active);
        V::StoreAlign(recip + i * 128, mul, active);
    }
}

template <uint32_t dim, uint32_t bits>
__simd_vf__ inline void StageScaleS(__ubuf__ uint16_t *maxima, __ubuf__ uint16_t *recip, __ubuf__ uint16_t *scales) {
    uint32_t channels = dim;
    auto active = V::UpdateMask<uint16_t>(channels);
    V::RegTensor<uint16_t> raw, lo, hi, mul;
    V::LoadAlign(raw, maxima);
    EncodeScale<bits>(raw, lo, mul, active);
    V::StoreAlign(recip, mul, active);
    V::LoadAlign(raw, maxima + 128);
    EncodeScale<bits>(raw, hi, mul, active);
    V::StoreAlign(recip + 128, mul, active);
    V::ShiftLefts(hi, hi, static_cast<int16_t>(8), active);
    V::Add(lo, lo, hi, active);
    V::StoreAlign(scales, lo, active);
}

// StoreMx requires each BNSD head's scale segment to start on a 32-byte block.
__simd_vf__ inline void PadHeadScales(
    __ubuf__ int8_t *src, __ubuf__ int8_t *dst, uint16_t heads, uint32_t count, uint32_t stride, uint16_t chunks) {
    for (uint16_t h = 0; h < heads; ++h) {
        uint32_t remaining = count;
        for (uint16_t i = 0; i < chunks; ++i) {
            auto active = V::UpdateMask<int8_t>(remaining);
            V::RegTensor<int8_t> code;
            V::UnalignRegForLoad unaligned;
            auto *p = src + h * count + i * 256;
            V::LoadUnAlignPre(unaligned, p);
            V::LoadUnAlign(code, unaligned, p);
            V::StoreAlign<int8_t, V::StoreDist::DIST_NORM_B8>(dst + h * stride + i * 256, code, active);
        }
    }
}

__simd_callee__ inline void StoreFP4(__ubuf__ int8_t *dst, V::RegTensor<bfloat16_t> &x, V::MaskReg &valid) {
    static constexpr V::CastTrait fp4 = {
        V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    V::RegTensor<fp4x2_e2m1_t> packed;
    V::Cast<fp4x2_e2m1_t, bfloat16_t, fp4>(packed, x, valid);
    V::StoreAlign<int8_t, V::StoreDist::DIST_PACK4_B32>(dst, reinterpret_cast<V::RegTensor<int8_t> &>(packed), valid);
}

__simd_callee__ inline void LoadScaled(
    __ubuf__ bfloat16_t *x, __ubuf__ uint16_t *recip, V::RegTensor<bfloat16_t> &even, V::RegTensor<bfloat16_t> &odd) {
    auto all = V::CreateMask<bfloat16_t, V::MaskPattern::ALL>();
    V::RegTensor<uint16_t> factors;
    V::LoadAlign<uint16_t, V::LoadDist::DIST_E2B_B16>(factors, recip);
    V::LoadAlign<bfloat16_t, V::LoadDist::DIST_DINTLV_B16>(even, odd, x);
    auto &f = reinterpret_cast<V::RegTensor<bfloat16_t> &>(factors);
    V::Mul(even, even, f, all);
    V::Mul(odd, odd, f, all);
}

__simd_vf__ inline void StageFP4(
    __ubuf__ bfloat16_t *x, __ubuf__ uint16_t *recip, __ubuf__ int8_t *dst, uint16_t chunks, uint32_t remaining) {
    for (uint16_t i = 0; i < chunks; ++i) {
        V::RegTensor<bfloat16_t> even, odd;
        LoadScaled(x + i * 256, recip + i * 8, even, odd);
        V::Interleave(even, odd, even, odd);
        auto lo = V::UpdateMask<bfloat16_t>(remaining);
        auto hi = V::UpdateMask<bfloat16_t>(remaining);
        StoreFP4(dst + i * 128, even, lo);
        StoreFP4(dst + i * 128 + 64, odd, hi);
    }
}

// Four independent byte positions per 32-bit lane, in original channel order.
template <V::RegLayout srcLayout, V::RegLayout dstLayout>
__simd_callee__ inline void CastFP8(V::RegTensor<uint8_t> &dst, V::RegTensor<bfloat16_t> &x) {
    static constexpr V::CastTrait toFloat = {
        srcLayout, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr V::CastTrait fp8 = {dstLayout, V::SatMode::SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    auto all16 = V::CreateMask<bfloat16_t, V::MaskPattern::ALL>();
    auto all32 = V::CreateMask<float, V::MaskPattern::ALL>();
    V::RegTensor<float> f;
    V::Cast<float, bfloat16_t, toFloat>(f, x, all16);
    V::Cast<fp8_e4m3fn_t, float, fp8>(reinterpret_cast<V::RegTensor<fp8_e4m3fn_t> &>(dst), f, all32);
}

__simd_vf__ inline void StageFP8(
    __ubuf__ bfloat16_t *x, __ubuf__ uint16_t *recip, __ubuf__ int8_t *dst, uint16_t chunks, uint32_t remaining) {
    auto all = V::CreateMask<uint8_t, V::MaskPattern::ALL>();
    for (uint16_t i = 0; i < chunks; ++i) {
        V::RegTensor<bfloat16_t> even, odd;
        LoadScaled(x + i * 256, recip + i * 8, even, odd);
        V::RegTensor<uint8_t> a, b, c, d;
        CastFP8<V::RegLayout::ZERO, V::RegLayout::ZERO>(a, even);
        CastFP8<V::RegLayout::ZERO, V::RegLayout::ONE>(b, odd);
        CastFP8<V::RegLayout::ONE, V::RegLayout::TWO>(c, even);
        CastFP8<V::RegLayout::ONE, V::RegLayout::THREE>(d, odd);
        V::Add(a, a, c, all);
        V::Add(b, b, d, all);
        V::Add(a, a, b, all);
        auto active = V::UpdateMask<uint8_t>(remaining);
        V::StoreAlign<int8_t, V::StoreDist::DIST_NORM_B8>(
            dst + i * 256, reinterpret_cast<V::RegTensor<int8_t> &>(a), active);
    }
}

template <uint32_t dim>
__simd_vf__ inline void StageFP4S(
    __ubuf__ bfloat16_t *src, __ubuf__ uint16_t *recip, __ubuf__ int8_t *dst, uint16_t firstRows, uint16_t secondRows) {
    uint32_t channels = dim;
    auto valid = V::UpdateMask<bfloat16_t>(channels);
    for (uint16_t g = 0; g < 2; ++g) {
        V::RegTensor<bfloat16_t> f, x;
        V::LoadAlign(f, reinterpret_cast<__ubuf__ bfloat16_t *>(recip) + g * 128);
        uint16_t count = g == 0 ? firstRows : secondRows;
        for (uint16_t r = 0; r < count; ++r) {
            uint32_t pos = (g * V_GROUP_TOKENS + r) * dim;
            V::LoadAlign(x, src + pos);
            V::Mul(x, x, f, valid);
            StoreFP4(dst + pos / 2, x, valid);
        }
    }
}

template <uint32_t dim>
__simd_vf__ inline void StageFP8S(
    __ubuf__ bfloat16_t *src, __ubuf__ uint16_t *recip, __ubuf__ int8_t *dst, uint16_t firstRows, uint16_t secondRows) {
    static constexpr V::CastTrait fp8 = {
        V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    auto all = V::CreateMask<float, V::MaskPattern::ALL>();
    for (uint16_t g = 0; g < 2; ++g) {
        uint16_t count = g == 0 ? firstRows : secondRows;
        for (uint16_t i = 0; i < dim / LANES; ++i) {
            V::RegTensor<float> f, x;
            Load64(f, reinterpret_cast<__ubuf__ bfloat16_t *>(recip) + g * 128 + i * LANES, all);
            for (uint16_t r = 0; r < count; ++r) {
                uint32_t pos = (g * V_GROUP_TOKENS + r) * dim + i * LANES;
                V::RegTensor<fp8_e4m3fn_t> packed;
                Load64(x, src + pos, all);
                V::Mul(x, x, f, all);
                V::Cast<fp8_e4m3fn_t, float, fp8>(packed, x, all);
                V::StoreAlign<int8_t, V::StoreDist::DIST_PACK4_B32>(
                    dst + pos, reinterpret_cast<V::RegTensor<int8_t> &>(packed), all);
            }
        }
    }
}
} // namespace eagle_snrc::reg950
#endif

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

#include "local_moe_ffn_mixed_w4a4_w8a8.h"

#include <algorithm>
#include <c10/core/DeviceGuard.h>
#include <cstdint>
#include <limits>
#include <string_view>

#include "pytorch_npu_helper.h"

namespace {

constexpr std::string_view kLocalMoeFfnMixedW4a4W8a8OpName = "aclnnLocalMoeFfnMixedW4a4W8a8";
constexpr std::string_view kLocalMoeFfnMixedW4a4W8a8D512OpName = "aclnnLocalMoeFfnMixedW4a4W8a8D512";

constexpr int64_t kMaxNumAic = 32;
constexpr int64_t kMaxExpertsPerHead = 256;
constexpr int64_t kMaxOwnExpertsFused = 96;
constexpr int64_t kTileM = 256;
constexpr int64_t kMaxFusedHeads = 13;
constexpr int64_t kNumSharedGroups = 3;
constexpr int64_t kMaxSharedExperts = 1 + kNumSharedGroups;
constexpr int64_t kTileMSh = 128;
constexpr int64_t kShHCols = 256;
constexpr int64_t kShScaleCols = 8;
constexpr int64_t kTileSchedCols = 4;
constexpr int64_t kMetaOutCols = 16;
constexpr int64_t kAlign16 = 16;
constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();

struct MixedSpec {
    int64_t dHead;
    int64_t dExpert;
    int64_t topK;
    int64_t dHiddenSh;
    int64_t dInterSh;
    int64_t gmm2ChunkK;
    int64_t shMaxTilesPerGroup;
    bool sortedOutputInt64;
};

constexpr MixedSpec kSpecD256 = {256, 1280, 6, 3072, 1280, 256, 20, false};
constexpr MixedSpec kSpecD512 = {512, 2048, 8, 6144, 2048, 512, 96, true};

inline int64_t Align16(int64_t v) { return ((v + kAlign16 - 1) / kAlign16) * kAlign16; }

inline void CheckSameDevice(const at::Tensor &ref, const at::Tensor &t, const char *opName, const char *name) {
    TORCH_CHECK(t.device() == ref.device(), opName, " device mismatch: ", name, " is on ", t.device(), ", expected ",
        ref.device());
}

inline void CheckSharedGroupSizesSum(int64_t m0, int64_t m1, int64_t m2, int64_t mSh, const char *opLabel) {
    const bool ok0 = (m0 >= 0 && m0 <= mSh);
    const int64_t rem1 = ok0 ? (mSh - m0) : 0;
    const bool ok1 = ok0 && (m1 >= 0 && m1 <= rem1);
    const int64_t rem2 = ok1 ? (rem1 - m1) : 0;
    const bool ok2 = ok1 && (m2 == rem2);
    TORCH_CHECK(
        ok2, opLabel, ": shared_group_sizes (", m0, ", ", m1, ", ", m2, ") must be nonnegative and sum to M_sh=", mSh);
}

inline void CheckTopkIndicesRange(const at::Tensor &topkIndices, int64_t numExperts, const char *opLabel) {
    if (topkIndices.numel() == 0) {
        return;
    }
    const auto [minVal, maxVal] = at::aminmax(topkIndices);
    const int64_t lo = minVal.item<int64_t>();
    const int64_t hi = maxVal.item<int64_t>();
    TORCH_CHECK(lo >= 0 && hi < numExperts, opLabel, ": topk_indices values must be in [0, ", numExperts,
        "), got range [", lo, ", ", hi, "]");
}

inline int64_t ComputeShPredrainWaves(
    int64_t numAic, int64_t H, int64_t S, int64_t mMax, int64_t nShStripes, int64_t topK) {
    const int64_t nShWaves = (mMax + 1) / 2;
    const int64_t nShHChunks = nShStripes / 2;
    const int64_t estRoutedSteps = (H * S * topK) / (kTileM * numAic);
    const int64_t shDrainSteps = mMax * nShHChunks;
    if (estRoutedSteps >= shDrainSteps) {
        return 0;
    }
    const double tUpMs = static_cast<double>(mMax * nShStripes) * 0.010;
    const double tRouteMs = 0.40 + static_cast<double>(H * S) * 1.17e-5;
    if (tUpMs > tRouteMs + 0.20 && nShWaves > 1) {
        return nShWaves - 1;
    }
    return 0;
}

} // namespace

std::tuple<at::Tensor, at::Tensor> local_moe_ffn_mixed_w4a4_w8a8_mindie_sd_impl_npu(const at::Tensor &x,
    const at::Tensor &topk_probs, const at::Tensor &topk_indices, int64_t num_experts, const at::Tensor &w_gate,
    const at::Tensor &w_gate_scale, const at::Tensor &w_up, const at::Tensor &w_up_scale, const at::Tensor &w_down,
    const at::Tensor &w_down_scale, const c10::optional<at::Tensor> &x_shared,
    const c10::optional<at::Tensor> &w_shared_fc1, const c10::optional<at::Tensor> &w_shared_fc1_scale,
    const c10::optional<at::Tensor> &w_shared_fc2, const c10::optional<at::Tensor> &w_shared_fc2_scale,
    c10::OptionalIntArrayRef shared_group_sizes, int64_t num_aic) {
    constexpr const char *kOpLabel = "LocalMoeFfnMixedW4a4W8a8";
    TORCH_CHECK(num_aic >= 1 && num_aic <= kMaxNumAic, kOpLabel, " requires 1 <= num_aic <= ", kMaxNumAic,
        ", got num_aic=", num_aic);
    TORCH_CHECK(x.device().is_privateuseone(), kOpLabel, " requires NPU tensors; got x.device=", x.device());
    CheckSameDevice(x, topk_probs, kOpLabel, "topk_probs");
    CheckSameDevice(x, topk_indices, kOpLabel, "topk_indices");
    CheckSameDevice(x, w_gate, kOpLabel, "w_gate");
    CheckSameDevice(x, w_gate_scale, kOpLabel, "w_gate_scale");
    CheckSameDevice(x, w_up, kOpLabel, "w_up");
    CheckSameDevice(x, w_up_scale, kOpLabel, "w_up_scale");
    CheckSameDevice(x, w_down, kOpLabel, "w_down");
    CheckSameDevice(x, w_down_scale, kOpLabel, "w_down_scale");

    TORCH_CHECK((x.dim() == 2 || x.dim() == 3) && x.scalar_type() == at::kBFloat16 &&
            (x.size(x.dim() - 1) == kSpecD256.dHead || x.size(x.dim() - 1) == kSpecD512.dHead),
        kOpLabel, ": x must be BF16 [S, D] or [S, H, D] with D in {256, 512}, got shape=", x.sizes(),
        " dtype=", x.scalar_type());
    const MixedSpec &spec = (x.size(x.dim() - 1) == kSpecD512.dHead) ? kSpecD512 : kSpecD256;
    const int64_t kDHead = spec.dHead;
    const int64_t kDExpert = spec.dExpert;
    const int64_t kTopK = spec.topK;
    const int64_t kDHiddenSh = spec.dHiddenSh;
    const int64_t kDInterSh = spec.dInterSh;
    const int64_t kNumNChunks128 = kDExpert / 128;
    const int64_t kNumKChunksGmm2 = kDExpert / spec.gmm2ChunkK;
    const int64_t kShFc1Rows = 2 * kDInterSh;
    const int64_t kKHeadFp4 = kDHead / 2;
    const int64_t kKHeadScale = kDHead / 32;
    const int64_t kKExpFp4 = kDExpert / 2;
    const int64_t kKExpScale = kDExpert / 32;
    const int64_t kKShScale = kDHiddenSh / 32;

    const bool squeezeOutput = (x.dim() == 2);
    int64_t S = x.size(0);
    int64_t H = squeezeOutput ? 1 : x.size(1);
    TORCH_CHECK(S > 0, kOpLabel, " requires non-empty routed input (S > 0), got S=", S);
    TORCH_CHECK(H >= 1 && H <= kMaxFusedHeads, kOpLabel, " requires 1 <= H <= ", kMaxFusedHeads, ", got H=", H);
    TORCH_CHECK(num_experts >= 1 && num_experts <= kMaxExpertsPerHead, kOpLabel,
        " requires 1 <= num_experts <= ", kMaxExpertsPerHead, ", got num_experts=", num_experts);

    int64_t G = num_aic;
    int64_t V = 2 * G;
    int64_t eTotal = H * num_experts;
    TORCH_CHECK(eTotal <= V * kMaxOwnExpertsFused, kOpLabel, " requires H * num_experts <= ", V * kMaxOwnExpertsFused,
        ", got ", eTotal);

    if (spec.sortedOutputInt64) {
        const int64_t maxNRaw = kInt32Max - 15 * eTotal - 16;
        TORCH_CHECK(maxNRaw >= 0 && S <= maxNRaw / (H * kTopK), kOpLabel, ": N_cap exceeds int32 row-index limit (",
            kInt32Max, ")");
        const int64_t maxRowsByFlat = kInt32Max / kDHead + 1;
        TORCH_CHECK(S <= maxRowsByFlat / H, kOpLabel, ": x_flat/out_routed row-start offset exceeds int32 limit (",
            kInt32Max, ") for D_HEAD=", kDHead);
    } else {
        const int64_t maxNCap = kInt32Max / kDHead;
        const int64_t maxNRaw = maxNCap - 15 * eTotal - 16;
        TORCH_CHECK(maxNRaw >= 0 && S <= maxNRaw / (H * kTopK), kOpLabel, ": N_cap exceeds int32 row-offset limit (",
            maxNCap, ") for D_HEAD=", kDHead);
    }
    const int64_t nRaw = H * S * kTopK;
    int64_t nCap = nRaw + 15 * eTotal + 16;

    const bool idxOk = topk_indices.scalar_type() == at::kInt &&
        ((squeezeOutput && topk_indices.dim() == 2 && topk_indices.size(0) == S && topk_indices.size(1) == kTopK) ||
            (topk_indices.dim() == 3 && topk_indices.size(0) == H && topk_indices.size(1) == S &&
                topk_indices.size(2) == kTopK));
    TORCH_CHECK(idxOk, kOpLabel, ": topk_indices must be int32 [", H, ", ", S, ", ", kTopK, "] (or [S, ", kTopK,
        "] when x is 2D), got shape=", topk_indices.sizes(), " dtype=", topk_indices.scalar_type());
    const bool probsOk = topk_probs.scalar_type() == at::kFloat &&
        ((squeezeOutput && topk_probs.dim() == 2 && topk_probs.size(0) == S && topk_probs.size(1) == kTopK) ||
            (topk_probs.dim() == 3 && topk_probs.size(0) == H && topk_probs.size(1) == S &&
                topk_probs.size(2) == kTopK));
    TORCH_CHECK(probsOk, kOpLabel, ": topk_probs must be float32 [", H, ", ", S, ", ", kTopK, "] (or [S, ", kTopK,
        "] when x is 2D), got shape=", topk_probs.sizes(), " dtype=", topk_probs.scalar_type());

    auto checkRoutedU8 = [&](const at::Tensor &t, int64_t d0, int64_t d1, const char *name) {
        const bool ok = t.is_contiguous() && t.scalar_type() == at::kByte &&
            ((t.dim() == 3 && t.size(0) == eTotal && t.size(1) == d0 && t.size(2) == d1) ||
                (t.dim() == 4 && t.size(0) == H && t.size(1) == num_experts && t.size(2) == d0 && t.size(3) == d1));
        TORCH_CHECK(ok, kOpLabel, ": ", name, " must be contiguous uint8 [", eTotal, ", ", d0, ", ", d1, "] or [", H,
            ", ", num_experts, ", ", d0, ", ", d1, "], got shape=", t.sizes(), " dtype=", t.scalar_type(),
            " contiguous=", t.is_contiguous());
    };
    checkRoutedU8(w_gate, kDExpert, kKHeadFp4, "w_gate");
    checkRoutedU8(w_gate_scale, kDExpert, kKHeadScale, "w_gate_scale");
    checkRoutedU8(w_up, kDExpert, kKHeadFp4, "w_up");
    checkRoutedU8(w_up_scale, kDExpert, kKHeadScale, "w_up_scale");
    checkRoutedU8(w_down, kDHead, kKExpFp4, "w_down");
    checkRoutedU8(w_down_scale, kDHead, kKExpScale, "w_down_scale");

    const bool hasXShared = x_shared.has_value() && x_shared->defined();
    const bool hw1q = w_shared_fc1.has_value() && w_shared_fc1->defined();
    const bool hw1s = w_shared_fc1_scale.has_value() && w_shared_fc1_scale->defined();
    const bool hw2q = w_shared_fc2.has_value() && w_shared_fc2->defined();
    const bool hw2s = w_shared_fc2_scale.has_value() && w_shared_fc2_scale->defined();

    int64_t mSh = 0;
    int64_t mShBuf = 1;
    int64_t M0 = 0;
    int64_t M1 = 0;
    int64_t M2 = 0;
    int64_t hasMod = 0;
    int64_t nShared = 0;

    if (!hasXShared) {
        TORCH_CHECK(!hw1q && !hw1s && !hw2q && !hw2s && !shared_group_sizes.has_value(), kOpLabel,
            ": when x_shared is None, w_shared_fc1, w_shared_fc1_scale, w_shared_fc2, w_shared_fc2_scale, "
            "and shared_group_sizes must all be None");
    } else {
        const at::Tensor &xSharedT = *x_shared;
        CheckSameDevice(x, xSharedT, kOpLabel, "x_shared");
        TORCH_CHECK(xSharedT.dim() == 2 && xSharedT.size(1) == kDHiddenSh && xSharedT.scalar_type() == at::kBFloat16,
            kOpLabel, ": x_shared must be BF16 [M_sh, ", kDHiddenSh, "], got shape=", xSharedT.sizes(),
            " dtype=", xSharedT.scalar_type());
        mSh = xSharedT.size(0);
        mShBuf = std::max<int64_t>(1, mSh);
        TORCH_CHECK(mShBuf <= kInt32Max / kDHiddenSh, kOpLabel, ": x_shared elements exceed int32 offset limit (",
            kInt32Max, ")");

        TORCH_CHECK(hw1q && hw1s && hw2q && hw2s, kOpLabel,
            ": w_shared_fc1, w_shared_fc1_scale, w_shared_fc2, and w_shared_fc2_scale must all be provided "
            "when x_shared is set");
        const at::Tensor &w1q = *w_shared_fc1;
        const at::Tensor &w1s = *w_shared_fc1_scale;
        const at::Tensor &w2q = *w_shared_fc2;
        const at::Tensor &w2s = *w_shared_fc2_scale;
        CheckSameDevice(x, w1q, kOpLabel, "w_shared_fc1");
        CheckSameDevice(x, w1s, kOpLabel, "w_shared_fc1_scale");
        CheckSameDevice(x, w2q, kOpLabel, "w_shared_fc2");
        CheckSameDevice(x, w2s, kOpLabel, "w_shared_fc2_scale");

        const bool okW1q = w1q.is_contiguous() && w1q.scalar_type() == at::kByte && w1q.dim() == 3 &&
            w1q.size(0) >= 1 && w1q.size(0) <= kMaxSharedExperts && w1q.size(1) == kShFc1Rows &&
            w1q.size(2) == kDHiddenSh;
        TORCH_CHECK(okW1q, kOpLabel, ": w_shared_fc1 must be contiguous uint8 [N, ", kShFc1Rows, ", ", kDHiddenSh,
            "] with 1 <= N <= ", kMaxSharedExperts, ", got shape=", w1q.sizes(), " dtype=", w1q.scalar_type(),
            " contiguous=", w1q.is_contiguous());
        nShared = w1q.size(0);
        auto checkSharedU8 = [&](const at::Tensor &t, int64_t d1, int64_t d2, const char *name) {
            const bool ok = t.is_contiguous() && t.scalar_type() == at::kByte && t.dim() == 3 && t.size(0) == nShared &&
                t.size(1) == d1 && t.size(2) == d2;
            TORCH_CHECK(ok, kOpLabel, ": ", name, " must be contiguous uint8 [", nShared, ", ", d1, ", ", d2,
                "], got shape=", t.sizes(), " dtype=", t.scalar_type(), " contiguous=", t.is_contiguous());
        };
        checkSharedU8(w1s, kShFc1Rows, kKShScale, "w_shared_fc1_scale");
        checkSharedU8(w2q, kDHiddenSh, kDInterSh, "w_shared_fc2");
        checkSharedU8(w2s, kDHiddenSh, kKExpScale, "w_shared_fc2_scale");

        if (!shared_group_sizes.has_value()) {
            TORCH_CHECK(nShared == 1, kOpLabel,
                ": shared_group_sizes is required when w_shared_fc1/w_shared_fc2 have N=", nShared, " experts");
            M0 = mSh;
        } else {
            const at::IntArrayRef sizes = *shared_group_sizes;
            const int64_t nGroups = static_cast<int64_t>(sizes.size());
            TORCH_CHECK(nGroups >= 1 && nGroups <= kNumSharedGroups, kOpLabel, ": shared_group_sizes must have 1 to ",
                kNumSharedGroups, " entries, got ", nGroups);
            TORCH_CHECK(nShared == 1 + nGroups, kOpLabel, ": shared expert count N=", nShared,
                " must equal 1 + len(shared_group_sizes) (", 1 + nGroups, ")");
            M0 = sizes[0];
            M1 = (nGroups > 1) ? sizes[1] : 0;
            M2 = (nGroups > 2) ? sizes[2] : 0;
            CheckSharedGroupSizesSum(M0, M1, M2, mSh, kOpLabel);
            hasMod = 1;
        }
    }

    const int64_t t0Sh = (M0 + kTileMSh - 1) / kTileMSh;
    const int64_t t1Sh = (M1 + kTileMSh - 1) / kTileMSh;
    const int64_t t2Sh = (M2 + kTileMSh - 1) / kTileMSh;
    const int64_t totalShTiles = t0Sh + t1Sh + t2Sh;
    int64_t mMax = std::max<int64_t>(1, (totalShTiles + G - 1) / G);
    const int64_t nShStripes = (hasMod != 0) ? (2 * kNumNChunks128) : kNumNChunks128;
    TORCH_CHECK(mMax <= spec.shMaxTilesPerGroup, kOpLabel, ": M_max=", mMax, " tiles/AIC (G=", G, ") exceeds limit ",
        spec.shMaxTilesPerGroup);

    int64_t shHSlots = std::max<int64_t>(1, G * mMax * (nShStripes / 2));
    TORCH_CHECK(
        shHSlots <= kInt32Max / (kTileMSh * kShHCols), kOpLabel, ": sh_h_ws elements exceed int32 offset limit");

    int64_t g2TileM = G * 2 * kTileM;
    int64_t g2Hrows = G * 2 * (kNumKChunksGmm2 * kTileM);
    int64_t ePerH = num_experts;
    int64_t ehPad = Align16(num_experts);
    int64_t vH = H * V;
    int64_t ePad = Align16(eTotal);
    int64_t sTopk = S * kTopK;
    int64_t sPadTopk = Align16(S) * kTopK;
    int64_t tCap = (nRaw + kTileM - 1) / kTileM + eTotal + 16;
    int64_t hDhead = H * kDHead;
    int64_t R = S * H;

    const c10::DeviceGuard deviceGuard(x.device());
    at::Tensor topk2d = topk_indices.contiguous().view({H, sTopk});
    if (spec.sortedOutputInt64) {
        CheckTopkIndicesRange(topk2d, num_experts, kOpLabel);
    }
    auto bf16Opts = x.options().dtype(at::kBFloat16);
    auto u8Opts = x.options().dtype(at::kByte);
    auto i32Opts = x.options().dtype(at::kInt);

    // Reshape all 3D/4D weight tensors to 2D zero-copy views so pytorch_npu_helper sets ACL_FORMAT_ND (not NCL).
    at::Tensor wGateQ2d = w_gate.view({eTotal * kDExpert, kKHeadFp4});
    at::Tensor wGateS2d = w_gate_scale.view({eTotal * kDExpert, kKHeadScale});
    at::Tensor wUpQ2d = w_up.view({eTotal * kDExpert, kKHeadFp4});
    at::Tensor wUpS2d = w_up_scale.view({eTotal * kDExpert, kKHeadScale});
    at::Tensor wDownQ2d = w_down.view({eTotal * kDHead, kKExpFp4});
    at::Tensor wDownS2d = w_down_scale.view({eTotal * kDHead, kKExpScale});

    at::Tensor wShFc1Q2d;
    at::Tensor wShFc1S2d;
    at::Tensor wShFc2Q2d;
    at::Tensor wShFc2S2d;
    at::Tensor wModFc1Q2d;
    at::Tensor wModFc1S2d;
    at::Tensor wModFc2Q2d;
    at::Tensor wModFc2S2d;
    if (!hasXShared) {
        // When x_shared is None, M_sh=0 -> my_sh_tiles=0, so the kernel never reads shared/group GM pointers.
        at::Tensor dummyU8 = at::empty({1, 1}, u8Opts);
        wShFc1Q2d = dummyU8;
        wShFc1S2d = dummyU8;
        wShFc2Q2d = dummyU8;
        wShFc2S2d = dummyU8;
        wModFc1Q2d = dummyU8;
        wModFc1S2d = dummyU8;
        wModFc2Q2d = dummyU8;
        wModFc2S2d = dummyU8;
    } else {
        const at::Tensor &w1q = *w_shared_fc1;
        const at::Tensor &w1s = *w_shared_fc1_scale;
        const at::Tensor &w2q = *w_shared_fc2;
        const at::Tensor &w2s = *w_shared_fc2_scale;
        wShFc1Q2d = w1q.select(0, 0);
        wShFc1S2d = w1s.select(0, 0);
        wShFc2Q2d = w2q.select(0, 0);
        wShFc2S2d = w2s.select(0, 0);
        if (hasMod != 0) {
            const int64_t nMod = nShared - 1;
            wModFc1Q2d = w1q.slice(0, 1, nShared).view({nMod * kShFc1Rows, kDHiddenSh});
            wModFc1S2d = w1s.slice(0, 1, nShared).view({nMod * kShFc1Rows, kKShScale});
            wModFc2Q2d = w2q.slice(0, 1, nShared).view({nMod * kDHiddenSh, kDInterSh});
            wModFc2S2d = w2s.slice(0, 1, nShared).view({nMod * kDHiddenSh, kKExpScale});
        } else {
            wModFc1Q2d = wShFc1Q2d;
            wModFc1S2d = wShFc1S2d;
            wModFc2Q2d = wShFc2Q2d;
            wModFc2S2d = wShFc2S2d;
        }
    }

    at::Tensor xFlat = x.contiguous().view({R, kDHead});
    at::Tensor probs2d = topk_probs.contiguous().view({H, sTopk});
    at::Tensor xSharedC = (mSh > 0) ? x_shared->contiguous() : at::zeros({1, kDHiddenSh}, bf16Opts);

    at::Tensor sortedOutput = at::empty({nCap, kDHead}, bf16Opts);
    at::Tensor shHWs = at::empty({shHSlots * kTileMSh, kShHCols}, u8Opts);
    at::Tensor shScaleWs = at::empty({shHSlots * kTileMSh, kShScaleCols}, u8Opts);
    at::Tensor xSharedE4m3 = at::empty({mShBuf, kDHiddenSh}, u8Opts);
    at::Tensor xSharedScale = at::empty({mShBuf, kKShScale}, u8Opts);
    at::Tensor sortedTokenRow = at::empty({1, nCap}, i32Opts);
    at::Tensor rowToSortedPos = at::empty({H, sPadTopk}, i32Opts);
    at::Tensor tileSched = at::empty({tCap, kTileSchedCols}, i32Opts);
    at::Tensor metaOut = at::empty({1, kMetaOutCols}, i32Opts);
    at::Tensor outRouted = at::empty({S, H, kDHead}, bf16Opts);
    at::Tensor outRouted2d = outRouted.view({S, hDhead});
    at::Tensor outSharedBuf = at::empty({mShBuf, kDHiddenSh}, bf16Opts);

    if (spec.sortedOutputInt64) {
        int64_t shPredrainWaves = (mSh > 0) ? ComputeShPredrainWaves(G, H, S, mMax, nShStripes, kTopK) : 0;
        EXEC_NPU_CMD<kLocalMoeFfnMixedW4a4W8a8D512OpName>(xFlat, topk2d, probs2d, wGateQ2d, wGateS2d, wUpQ2d, wUpS2d,
            wDownQ2d, wDownS2d, xSharedC, wShFc1Q2d, wShFc1S2d, wShFc2Q2d, wShFc2S2d, wModFc1Q2d, wModFc1S2d,
            wModFc2Q2d, wModFc2S2d, G, V, g2TileM, g2Hrows, H, S, ePerH, ehPad, vH, ePad, sTopk, sPadTopk, nCap, tCap,
            hDhead, R, eTotal, mSh, mShBuf, M0, M1, M2, mMax, shHSlots, hasMod, shPredrainWaves, sortedOutput, shHWs,
            shScaleWs, xSharedE4m3, xSharedScale, sortedTokenRow, rowToSortedPos, tileSched, metaOut, outRouted2d,
            outSharedBuf);
    } else {
        EXEC_NPU_CMD<kLocalMoeFfnMixedW4a4W8a8OpName>(xFlat, topk2d, probs2d, wGateQ2d, wGateS2d, wUpQ2d, wUpS2d,
            wDownQ2d, wDownS2d, xSharedC, wShFc1Q2d, wShFc1S2d, wShFc2Q2d, wShFc2S2d, wModFc1Q2d, wModFc1S2d,
            wModFc2Q2d, wModFc2S2d, G, V, g2TileM, g2Hrows, H, S, ePerH, ehPad, vH, ePad, sTopk, sPadTopk, nCap, tCap,
            hDhead, R, eTotal, mSh, mShBuf, M0, M1, M2, mMax, shHSlots, hasMod, sortedOutput, shHWs, shScaleWs,
            xSharedE4m3, xSharedScale, sortedTokenRow, rowToSortedPos, tileSched, metaOut, outRouted2d, outSharedBuf);
    }

    at::Tensor outShared = (mSh == 0) ? outSharedBuf.slice(0, 0, 0) : outSharedBuf;
    return std::make_tuple(squeezeOutput ? outRouted.squeeze(1) : outRouted, outShared);
}

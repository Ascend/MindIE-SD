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

#include "local_moe_ffn_bf16.h"

#include <algorithm>
#include <c10/core/DeviceGuard.h>
#include <cstdint>
#include <limits>
#include <string_view>

#include "pytorch_npu_helper.h"

namespace {

constexpr std::string_view kLocalMoeFfnBf16OpName = "aclnnLocalMoeFfnBf16";

constexpr int64_t kMaxNumAic = 32;
constexpr int64_t kMaxExpertsPerHead = 256;
constexpr int64_t kMaxOwnExpertsFused = 96;
constexpr int64_t kTileM = 256;
constexpr int64_t kTopK = 6;
constexpr int64_t kDHead = 256;
constexpr int64_t kDExpert = 1280;
constexpr int64_t kNumNChunks128 = kDExpert / 128;
constexpr int64_t kMaxFusedHeads = 13;
constexpr int64_t kDHiddenSh = 3072;
constexpr int64_t kDInterSh = 1280;
constexpr int64_t kShFc1Rows = 2 * kDInterSh;
constexpr int64_t kNumModalities = 3;
constexpr int64_t kMaxSharedExperts = 1 + kNumModalities;
constexpr int64_t kShW1Stride = 2 * kDHiddenSh;
constexpr int64_t kTileMSh = 128;
constexpr int64_t kShWsCols = 128;
constexpr int64_t kShMaxTilesPerGroup = 20;
constexpr int64_t kBCap = 16;
constexpr int64_t kTileSchedCols = 4;
constexpr int64_t kMetaOutCols = 16;
constexpr int64_t kAlign16 = 16;

constexpr int64_t kMaxNCap = std::numeric_limits<int32_t>::max() / kDHead;

inline int64_t Align16(int64_t v) { return ((v + kAlign16 - 1) / kAlign16) * kAlign16; }

inline void CheckSameDevice(const at::Tensor &ref, const at::Tensor &t, const char *opName, const char *name) {
    TORCH_CHECK(t.device() == ref.device(), opName, " device mismatch: ", name, " is on ", t.device(), ", expected ",
        ref.device());
}

} // namespace

std::tuple<at::Tensor, at::Tensor> local_moe_ffn_bf16_mindie_sd_impl_npu(const at::Tensor &x,
    const at::Tensor &topk_probs, const at::Tensor &topk_indices, int64_t num_experts, const at::Tensor &w_gate,
    const at::Tensor &w_up, const at::Tensor &w_down, const c10::optional<at::Tensor> &x_shared,
    const c10::optional<at::Tensor> &w_shared_fc1, const c10::optional<at::Tensor> &w_shared_fc2,
    c10::OptionalIntArrayRef shared_group_sizes, int64_t num_aic) {
    constexpr const char *kOpLabel = "LocalMoeFfnBf16";
    TORCH_CHECK(num_aic >= 1 && num_aic <= kMaxNumAic, kOpLabel, " requires 1 <= num_aic <= ", kMaxNumAic,
        ", got num_aic=", num_aic);
    TORCH_CHECK(x.device().is_privateuseone(), kOpLabel, " requires NPU tensors; got x.device=", x.device());
    CheckSameDevice(x, topk_probs, kOpLabel, "topk_probs");
    CheckSameDevice(x, topk_indices, kOpLabel, "topk_indices");
    CheckSameDevice(x, w_gate, kOpLabel, "w_gate");
    CheckSameDevice(x, w_up, kOpLabel, "w_up");
    CheckSameDevice(x, w_down, kOpLabel, "w_down");

    TORCH_CHECK((x.dim() == 2 || x.dim() == 3) && x.size(x.dim() - 1) == kDHead && x.scalar_type() == at::kBFloat16,
        kOpLabel, ": x must be BF16 [S, ", kDHead, "] or [S, H, ", kDHead, "], got shape=", x.sizes(),
        " dtype=", x.scalar_type());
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

    const int64_t maxNRaw = kMaxNCap - 15 * eTotal - 16;
    TORCH_CHECK(maxNRaw >= 0 && S <= maxNRaw / (H * kTopK), kOpLabel, ": N_cap exceeds int32 row-offset limit (",
        kMaxNCap, ") for D_HEAD=", kDHead);
    const int64_t nRaw = H * S * kTopK;
    int64_t nCap = nRaw + 15 * eTotal + 16;

    const bool idxOk = topk_indices.scalar_type() == at::kInt &&
        ((squeezeOutput && topk_indices.dim() == 2 && topk_indices.size(0) == S && topk_indices.size(1) == kTopK) ||
            (topk_indices.dim() == 3 && topk_indices.size(0) == H && topk_indices.size(1) == S &&
                topk_indices.size(2) == kTopK));
    TORCH_CHECK(idxOk, kOpLabel, ": topk_indices must be int32 [", H, ", ", S, ", ", kTopK,
        "] (or [S, 6] when x is 2D), got shape=", topk_indices.sizes(), " dtype=", topk_indices.scalar_type());
    const bool probsOk = topk_probs.scalar_type() == at::kFloat &&
        ((squeezeOutput && topk_probs.dim() == 2 && topk_probs.size(0) == S && topk_probs.size(1) == kTopK) ||
            (topk_probs.dim() == 3 && topk_probs.size(0) == H && topk_probs.size(1) == S &&
                topk_probs.size(2) == kTopK));
    TORCH_CHECK(probsOk, kOpLabel, ": topk_probs must be float32 [", H, ", ", S, ", ", kTopK,
        "] (or [S, 6] when x is 2D), got shape=", topk_probs.sizes(), " dtype=", topk_probs.scalar_type());

    auto checkRoutedBf16 = [&](const at::Tensor &t, int64_t d0, int64_t d1, const char *name) {
        const bool ok = t.is_contiguous() && t.scalar_type() == at::kBFloat16 &&
            ((t.dim() == 3 && t.size(0) == eTotal && t.size(1) == d0 && t.size(2) == d1) ||
                (t.dim() == 4 && t.size(0) == H && t.size(1) == num_experts && t.size(2) == d0 && t.size(3) == d1));
        TORCH_CHECK(ok, kOpLabel, ": ", name, " must be contiguous BF16 [", eTotal, ", ", d0, ", ", d1, "] or [", H,
            ", ", num_experts, ", ", d0, ", ", d1, "], got shape=", t.sizes(), " dtype=", t.scalar_type(),
            " contiguous=", t.is_contiguous());
    };
    checkRoutedBf16(w_gate, kDHead, kDExpert, "w_gate");
    checkRoutedBf16(w_up, kDHead, kDExpert, "w_up");
    checkRoutedBf16(w_down, kDExpert, kDHead, "w_down");

    const bool hasXShared = x_shared.has_value() && x_shared->defined();
    TORCH_CHECK(hasXShared, kOpLabel, " BF16 kernel requires non-empty x_shared (M_sh > 0)");
    const at::Tensor &xSharedT = *x_shared;
    CheckSameDevice(x, xSharedT, kOpLabel, "x_shared");
    TORCH_CHECK(xSharedT.dim() == 2 && xSharedT.size(1) == kDHiddenSh && xSharedT.scalar_type() == at::kBFloat16,
        kOpLabel, ": x_shared must be BF16 [M_sh, ", kDHiddenSh, "], got shape=", xSharedT.sizes(),
        " dtype=", xSharedT.scalar_type());
    int64_t mSh = xSharedT.size(0);
    TORCH_CHECK(mSh > 0, kOpLabel, " requires non-empty shared input (M_sh > 0), got M_sh=", mSh);

    const bool hasWShared1 = w_shared_fc1.has_value() && w_shared_fc1->defined();
    const bool hasWShared2 = w_shared_fc2.has_value() && w_shared_fc2->defined();
    TORCH_CHECK(hasWShared1 && hasWShared2, kOpLabel,
        ": w_shared_fc1 and w_shared_fc2 must both be provided when x_shared is set");
    const at::Tensor &w1 = *w_shared_fc1;
    const at::Tensor &w2 = *w_shared_fc2;
    CheckSameDevice(x, w1, kOpLabel, "w_shared_fc1");
    CheckSameDevice(x, w2, kOpLabel, "w_shared_fc2");

    const bool okW1 = w1.is_contiguous() && w1.scalar_type() == at::kBFloat16 && w1.dim() == 3 && w1.size(0) >= 1 &&
        w1.size(0) <= kMaxSharedExperts && w1.size(1) == kShFc1Rows && w1.size(2) == kDHiddenSh;
    TORCH_CHECK(okW1, kOpLabel, ": w_shared_fc1 must be contiguous BF16 [N, ", kShFc1Rows, ", ", kDHiddenSh,
        "] with 1 <= N <= ", kMaxSharedExperts, ", got shape=", w1.sizes(), " dtype=", w1.scalar_type(),
        " contiguous=", w1.is_contiguous());
    const int64_t nShared = w1.size(0);
    const bool okW2 = w2.is_contiguous() && w2.scalar_type() == at::kBFloat16 && w2.dim() == 3 &&
        w2.size(0) == nShared && w2.size(1) == kDHiddenSh && w2.size(2) == kDInterSh;
    TORCH_CHECK(okW2, kOpLabel, ": w_shared_fc2 must be contiguous BF16 [", nShared, ", ", kDHiddenSh, ", ", kDInterSh,
        "], got shape=", w2.sizes(), " dtype=", w2.scalar_type(), " contiguous=", w2.is_contiguous());

    int64_t M0 = 0;
    int64_t M1 = 0;
    int64_t M2 = 0;
    int64_t hasMod = 0;
    if (!shared_group_sizes.has_value()) {
        TORCH_CHECK(nShared == 1, kOpLabel,
            ": shared_group_sizes is required when w_shared_fc1/w_shared_fc2 have N=", nShared, " experts");
        M0 = mSh;
    } else {
        const at::IntArrayRef sizes = *shared_group_sizes;
        const int64_t nGroups = static_cast<int64_t>(sizes.size());
        TORCH_CHECK(nGroups >= 1 && nGroups <= kNumModalities, kOpLabel, ": shared_group_sizes must have 1 to ",
            kNumModalities, " entries, got ", nGroups);
        TORCH_CHECK(nShared == 1 + nGroups, kOpLabel, ": shared expert count N=", nShared,
            " must equal 1 + len(shared_group_sizes) (", 1 + nGroups, ")");
        M0 = sizes[0];
        M1 = (nGroups > 1) ? sizes[1] : 0;
        M2 = (nGroups > 2) ? sizes[2] : 0;
        TORCH_CHECK(M0 >= 0 && M1 >= 0 && M2 >= 0 && (M0 + M1 + M2) == mSh, kOpLabel, ": shared_group_sizes (", M0,
            ", ", M1, ", ", M2, ") must be nonnegative and sum to M_sh=", mSh);
        hasMod = 1;
    }

    // Reshape all 3D tensors to 2D zero-copy views so pytorch_npu_helper sets ACL_FORMAT_ND (not NCL).
    // w1 uses row-interleaved [g0, u0, g1, u1, ...] layout so each expert views as [1280, 6144] (+0 gate, +3072 up).
    at::Tensor wGate2d = w_gate.view({eTotal * kDHead, kDExpert});
    at::Tensor wUp2d = w_up.view({eTotal * kDHead, kDExpert});
    at::Tensor wDown2d = w_down.view({eTotal * kDExpert, kDHead});
    at::Tensor wShFc1View = w1.select(0, 0).view({kDInterSh, kShW1Stride});
    at::Tensor wShFc2View = w2.select(0, 0);
    at::Tensor wModFc1View;
    at::Tensor wModFc2View;
    if (hasMod != 0) {
        const int64_t nMod = nShared - 1;
        wModFc1View = w1.slice(0, 1, nShared).view({nMod * kDInterSh, kShW1Stride});
        wModFc2View = w2.slice(0, 1, nShared).view({nMod * kDHiddenSh, kDInterSh});
    } else {
        wModFc1View = wShFc1View;
        wModFc2View = wShFc2View;
    }

    const int64_t t0Sh = (M0 + kTileMSh - 1) / kTileMSh;
    const int64_t t1Sh = (M1 + kTileMSh - 1) / kTileMSh;
    const int64_t t2Sh = (M2 + kTileMSh - 1) / kTileMSh;
    const int64_t totalShTiles = t0Sh + t1Sh + t2Sh;
    int64_t mMax = std::max<int64_t>(1, (totalShTiles + G - 1) / G);
    const int64_t nShStripes = (hasMod != 0) ? (2 * kNumNChunks128) : kNumNChunks128;
    TORCH_CHECK(mMax <= kShMaxTilesPerGroup, kOpLabel, ": M_max=", mMax, " tiles/AIC (G=", G, ") exceeds limit ",
        kShMaxTilesPerGroup);

    int64_t shWsSlots = G * mMax * nShStripes;

    int64_t g2TileM = G * 2 * kTileM;
    int64_t g4TwoTileM = G * 4 * (2 * kTileM);
    int64_t g2Hrows = G * 2 * (kNumNChunks128 * kTileM);
    int64_t ePerH = num_experts;
    int64_t ehPad = Align16(num_experts);
    int64_t vH = H * V;
    int64_t ePad = Align16(eTotal);
    int64_t sSix = S * kTopK;
    int64_t sPadSix = Align16(S) * kTopK;
    int64_t bCap = kBCap;
    int64_t tCap = (nRaw + kTileM - 1) / kTileM + eTotal + 16;
    int64_t hDhead = H * kDHead;
    int64_t R = S * H;

    const c10::DeviceGuard deviceGuard(x.device());
    at::Tensor xFlat = x.contiguous().view({R, kDHead});
    at::Tensor topk2d = topk_indices.contiguous().view({H, sSix});
    at::Tensor probs2d = topk_probs.contiguous().view({H, sSix});
    at::Tensor xSharedC = xSharedT.contiguous();

    auto bf16Opts = x.options().dtype(at::kBFloat16);
    auto i32Opts = x.options().dtype(at::kInt);

    at::Tensor sortedOutput = at::empty({nCap, kDHead}, bf16Opts);
    at::Tensor shWs = at::empty({shWsSlots * kTileMSh, kShWsCols}, bf16Opts);
    at::Tensor bucketE = at::empty({1, bCap}, i32Opts);
    at::Tensor bucketRow = at::empty({1, bCap}, i32Opts);
    at::Tensor sortedTokenRow = at::empty({1, nCap}, i32Opts);
    at::Tensor rowToSortedPos = at::empty({H, sPadSix}, i32Opts);
    at::Tensor tileSched = at::empty({tCap, kTileSchedCols}, i32Opts);
    at::Tensor metaOut = at::empty({1, kMetaOutCols}, i32Opts);
    at::Tensor outRouted = at::empty({S, H, kDHead}, bf16Opts);
    at::Tensor outRouted2d = outRouted.view({S, hDhead});
    at::Tensor outShared = at::empty({mSh, kDHiddenSh}, bf16Opts);

    EXEC_NPU_CMD<kLocalMoeFfnBf16OpName>(xFlat, topk2d, probs2d, wGate2d, wUp2d, wDown2d, xSharedC, wShFc1View,
        wShFc2View, wModFc1View, wModFc2View, G, V, g2TileM, g4TwoTileM, g2Hrows, H, S, ePerH, ehPad, vH, ePad, sSix,
        sPadSix, bCap, nCap, tCap, hDhead, R, eTotal, mSh, M0, M1, M2, mMax, shWsSlots, hasMod, sortedOutput, shWs,
        bucketE, bucketRow, sortedTokenRow, rowToSortedPos, tileSched, metaOut, outRouted2d, outShared);

    return std::make_tuple(squeezeOutput ? outRouted.squeeze(1) : outRouted, outShared);
}

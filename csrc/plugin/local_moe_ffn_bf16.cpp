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
constexpr std::string_view kLocalMoeFfnBf16D512OpName = "aclnnLocalMoeFfnBf16D512";

constexpr int64_t kMaxNumAic = 32;
constexpr int64_t kMaxExpertsPerHead = 256;
constexpr int64_t kMaxOwnExpertsFused = 96;
constexpr int64_t kTileM = 256;
constexpr int64_t kMaxFusedHeads = 13;
constexpr int64_t kNumSharedGroups = 3;
constexpr int64_t kMaxSharedExperts = 1 + kNumSharedGroups;
constexpr int64_t kTileMSh = 128;
constexpr int64_t kShWsCols = 128;
constexpr int64_t kTileSchedCols = 4;
constexpr int64_t kMetaOutCols = 16;
constexpr int64_t kAlign16 = 16;
constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();

constexpr int64_t kD256Head = 256;
constexpr int64_t kD256Expert = 1280;
constexpr int64_t kD256TopK = 6;
constexpr int64_t kD256NumNChunks128 = kD256Expert / 128;
constexpr int64_t kD256HiddenSh = 3072;
constexpr int64_t kD256InterSh = 1280;
constexpr int64_t kD256ShFc1Rows = 2 * kD256InterSh;
constexpr int64_t kD256ShW1Stride = 2 * kD256HiddenSh;
constexpr int64_t kD256ShMaxTilesPerGroup = 20;
constexpr int64_t kD256BCap = 16;
constexpr int64_t kD256MaxNCap = kInt32Max / kD256Head;

constexpr int64_t kD512Head = 512;
constexpr int64_t kD512TopK = 8;
constexpr int64_t kD512DimAlign = 256;
constexpr int64_t kD512ShMaxTilesPerGroup = 96;
constexpr int64_t kD512MaxShWsBytes = 4LL * 1024 * 1024 * 1024;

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

std::tuple<at::Tensor, at::Tensor> RunLocalMoeFfnBf16D256(const at::Tensor &x, const at::Tensor &topk_probs,
    const at::Tensor &topk_indices, int64_t num_experts, const at::Tensor &w_gate, const at::Tensor &w_up,
    const at::Tensor &w_down, const c10::optional<at::Tensor> &x_shared, const c10::optional<at::Tensor> &w_shared_fc1,
    const c10::optional<at::Tensor> &w_shared_fc2, c10::OptionalIntArrayRef shared_group_sizes, int64_t num_aic) {
    constexpr const char *kOpLabel = "LocalMoeFfnBf16";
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

    const int64_t maxNRaw = kD256MaxNCap - 15 * eTotal - 16;
    TORCH_CHECK(maxNRaw >= 0 && S <= maxNRaw / (H * kD256TopK), kOpLabel, ": N_cap exceeds int32 row-offset limit (",
        kD256MaxNCap, ") for D_HEAD=", kD256Head);
    const int64_t nRaw = H * S * kD256TopK;
    int64_t nCap = nRaw + 15 * eTotal + 16;

    const bool idxOk = topk_indices.scalar_type() == at::kInt &&
        ((squeezeOutput && topk_indices.dim() == 2 && topk_indices.size(0) == S && topk_indices.size(1) == kD256TopK) ||
            (topk_indices.dim() == 3 && topk_indices.size(0) == H && topk_indices.size(1) == S &&
                topk_indices.size(2) == kD256TopK));
    TORCH_CHECK(idxOk, kOpLabel, ": topk_indices must be int32 [", H, ", ", S, ", ", kD256TopK,
        "] (or [S, 6] when x is 2D), got shape=", topk_indices.sizes(), " dtype=", topk_indices.scalar_type());
    const bool probsOk = topk_probs.scalar_type() == at::kFloat &&
        ((squeezeOutput && topk_probs.dim() == 2 && topk_probs.size(0) == S && topk_probs.size(1) == kD256TopK) ||
            (topk_probs.dim() == 3 && topk_probs.size(0) == H && topk_probs.size(1) == S &&
                topk_probs.size(2) == kD256TopK));
    TORCH_CHECK(probsOk, kOpLabel, ": topk_probs must be float32 [", H, ", ", S, ", ", kD256TopK,
        "] (or [S, 6] when x is 2D), got shape=", topk_probs.sizes(), " dtype=", topk_probs.scalar_type());

    auto checkRoutedBf16 = [&](const at::Tensor &t, int64_t d0, int64_t d1, const char *name) {
        const bool ok = t.is_contiguous() && t.scalar_type() == at::kBFloat16 &&
            ((t.dim() == 3 && t.size(0) == eTotal && t.size(1) == d0 && t.size(2) == d1) ||
                (t.dim() == 4 && t.size(0) == H && t.size(1) == num_experts && t.size(2) == d0 && t.size(3) == d1));
        TORCH_CHECK(ok, kOpLabel, ": ", name, " must be contiguous BF16 [", eTotal, ", ", d0, ", ", d1, "] or [", H,
            ", ", num_experts, ", ", d0, ", ", d1, "], got shape=", t.sizes(), " dtype=", t.scalar_type(),
            " contiguous=", t.is_contiguous());
    };
    checkRoutedBf16(w_gate, kD256Head, kD256Expert, "w_gate");
    checkRoutedBf16(w_up, kD256Head, kD256Expert, "w_up");
    checkRoutedBf16(w_down, kD256Expert, kD256Head, "w_down");

    const bool hasXShared = x_shared.has_value() && x_shared->defined();
    TORCH_CHECK(hasXShared, kOpLabel, " BF16 kernel requires non-empty x_shared (M_sh > 0)");
    const at::Tensor &xSharedT = *x_shared;
    CheckSameDevice(x, xSharedT, kOpLabel, "x_shared");
    TORCH_CHECK(xSharedT.dim() == 2 && xSharedT.size(1) == kD256HiddenSh && xSharedT.scalar_type() == at::kBFloat16,
        kOpLabel, ": x_shared must be BF16 [M_sh, ", kD256HiddenSh, "], got shape=", xSharedT.sizes(),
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
        w1.size(0) <= kMaxSharedExperts && w1.size(1) == kD256ShFc1Rows && w1.size(2) == kD256HiddenSh;
    TORCH_CHECK(okW1, kOpLabel, ": w_shared_fc1 must be contiguous BF16 [N, ", kD256ShFc1Rows, ", ", kD256HiddenSh,
        "] with 1 <= N <= ", kMaxSharedExperts, ", got shape=", w1.sizes(), " dtype=", w1.scalar_type(),
        " contiguous=", w1.is_contiguous());
    const int64_t nShared = w1.size(0);
    const bool okW2 = w2.is_contiguous() && w2.scalar_type() == at::kBFloat16 && w2.dim() == 3 &&
        w2.size(0) == nShared && w2.size(1) == kD256HiddenSh && w2.size(2) == kD256InterSh;
    TORCH_CHECK(okW2, kOpLabel, ": w_shared_fc2 must be contiguous BF16 [", nShared, ", ", kD256HiddenSh, ", ",
        kD256InterSh, "], got shape=", w2.sizes(), " dtype=", w2.scalar_type(), " contiguous=", w2.is_contiguous());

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

    // Reshape all 3D tensors to 2D zero-copy views so pytorch_npu_helper sets ACL_FORMAT_ND (not NCL).
    // w1 uses row-interleaved [g0, u0, g1, u1, ...] layout so each expert views as [1280, 6144] (+0 gate, +3072 up).
    at::Tensor wGate2d = w_gate.view({eTotal * kD256Head, kD256Expert});
    at::Tensor wUp2d = w_up.view({eTotal * kD256Head, kD256Expert});
    at::Tensor wDown2d = w_down.view({eTotal * kD256Expert, kD256Head});
    at::Tensor wShFc1View = w1.select(0, 0).view({kD256InterSh, kD256ShW1Stride});
    at::Tensor wShFc2View = w2.select(0, 0);
    at::Tensor wModFc1View;
    at::Tensor wModFc2View;
    if (hasMod != 0) {
        const int64_t nMod = nShared - 1;
        wModFc1View = w1.slice(0, 1, nShared).view({nMod * kD256InterSh, kD256ShW1Stride});
        wModFc2View = w2.slice(0, 1, nShared).view({nMod * kD256HiddenSh, kD256InterSh});
    } else {
        wModFc1View = wShFc1View;
        wModFc2View = wShFc2View;
    }

    const int64_t t0Sh = (M0 + kTileMSh - 1) / kTileMSh;
    const int64_t t1Sh = (M1 + kTileMSh - 1) / kTileMSh;
    const int64_t t2Sh = (M2 + kTileMSh - 1) / kTileMSh;
    const int64_t totalShTiles = t0Sh + t1Sh + t2Sh;
    int64_t mMax = std::max<int64_t>(1, (totalShTiles + G - 1) / G);
    const int64_t nShStripes = (hasMod != 0) ? (2 * kD256NumNChunks128) : kD256NumNChunks128;
    TORCH_CHECK(mMax <= kD256ShMaxTilesPerGroup, kOpLabel, ": M_max=", mMax, " tiles/AIC (G=", G, ") exceeds limit ",
        kD256ShMaxTilesPerGroup);

    int64_t shWsSlots = G * mMax * nShStripes;

    int64_t g2TileM = G * 2 * kTileM;
    int64_t g4TwoTileM = G * 4 * (2 * kTileM);
    int64_t g2Hrows = G * 2 * (kD256NumNChunks128 * kTileM);
    int64_t ePerH = num_experts;
    int64_t ehPad = Align16(num_experts);
    int64_t vH = H * V;
    int64_t ePad = Align16(eTotal);
    int64_t sSix = S * kD256TopK;
    int64_t sPadSix = Align16(S) * kD256TopK;
    int64_t bCap = kD256BCap;
    int64_t tCap = (nRaw + kTileM - 1) / kTileM + eTotal + 16;
    int64_t hDhead = H * kD256Head;
    int64_t R = S * H;

    const c10::DeviceGuard deviceGuard(x.device());
    at::Tensor xFlat = x.contiguous().view({R, kD256Head});
    at::Tensor topk2d = topk_indices.contiguous().view({H, sSix});
    at::Tensor probs2d = topk_probs.contiguous().view({H, sSix});
    at::Tensor xSharedC = xSharedT.contiguous();

    auto bf16Opts = x.options().dtype(at::kBFloat16);
    auto i32Opts = x.options().dtype(at::kInt);

    at::Tensor sortedOutput = at::empty({nCap, kD256Head}, bf16Opts);
    at::Tensor shWs = at::empty({shWsSlots * kTileMSh, kShWsCols}, bf16Opts);
    at::Tensor bucketE = at::empty({1, bCap}, i32Opts);
    at::Tensor bucketRow = at::empty({1, bCap}, i32Opts);
    at::Tensor sortedTokenRow = at::empty({1, nCap}, i32Opts);
    at::Tensor rowToSortedPos = at::empty({H, sPadSix}, i32Opts);
    at::Tensor tileSched = at::empty({tCap, kTileSchedCols}, i32Opts);
    at::Tensor metaOut = at::empty({1, kMetaOutCols}, i32Opts);
    at::Tensor outRouted = at::empty({S, H, kD256Head}, bf16Opts);
    at::Tensor outRouted2d = outRouted.view({S, hDhead});
    at::Tensor outShared = at::empty({mSh, kD256HiddenSh}, bf16Opts);

    EXEC_NPU_CMD<kLocalMoeFfnBf16OpName>(xFlat, topk2d, probs2d, wGate2d, wUp2d, wDown2d, xSharedC, wShFc1View,
        wShFc2View, wModFc1View, wModFc2View, G, V, g2TileM, g4TwoTileM, g2Hrows, H, S, ePerH, ehPad, vH, ePad, sSix,
        sPadSix, bCap, nCap, tCap, hDhead, R, eTotal, mSh, M0, M1, M2, mMax, shWsSlots, hasMod, sortedOutput, shWs,
        bucketE, bucketRow, sortedTokenRow, rowToSortedPos, tileSched, metaOut, outRouted2d, outShared);

    return std::make_tuple(squeezeOutput ? outRouted.squeeze(1) : outRouted, outShared);
}

std::tuple<at::Tensor, at::Tensor> RunLocalMoeFfnBf16D512(const at::Tensor &x, const at::Tensor &topk_probs,
    const at::Tensor &topk_indices, int64_t num_experts, const at::Tensor &w_gate, const at::Tensor &w_up,
    const at::Tensor &w_down, const c10::optional<at::Tensor> &x_shared, const c10::optional<at::Tensor> &w_shared_fc1,
    const c10::optional<at::Tensor> &w_shared_fc2, c10::OptionalIntArrayRef shared_group_sizes, int64_t num_aic) {
    constexpr const char *kOpLabel = "LocalMoeFfnBf16D512";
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

    // Routed index/shape int32 bounds (x_flat, sorted_output, out_routed, and weights use i64 GM indexing).
    TORCH_CHECK(S <= kInt32Max / H, kOpLabel, ": S * H exceeds int32 limit (S=", S, ", H=", H, ")");
    TORCH_CHECK(S <= kInt32Max - 15, kOpLabel, ": S exceeds int32 alignment limit");
    const int64_t sPad = Align16(S);
    TORCH_CHECK(sPad <= kInt32Max / kD512TopK, kOpLabel, ": S_pad * TOP_K exceeds int32 limit");
    const int64_t sPadTopk = sPad * kD512TopK;
    TORCH_CHECK(H <= kInt32Max / sPadTopk, kOpLabel, ": H * S_pad_topk exceeds int32 limit");
    const int64_t maxNRaw = kInt32Max - 15 * eTotal - 16;
    TORCH_CHECK(maxNRaw >= 0 && S <= maxNRaw / (H * kD512TopK), kOpLabel, ": N_cap exceeds int32 row-index limit (",
        kInt32Max, ")");
    const int64_t nRaw = H * S * kD512TopK;
    int64_t nCap = nRaw + 15 * eTotal + 16;
    int64_t tCap = (nRaw + kTileM - 1) / kTileM + eTotal + 16;
    TORCH_CHECK(tCap <= kInt32Max / kTileSchedCols, kOpLabel, ": T_cap * 4 exceeds int32 limit");
    int64_t ehPad = Align16(num_experts);
    int64_t vH = H * V;
    TORCH_CHECK(vH <= kInt32Max / ehPad, kOpLabel, ": VH * Eh_pad exceeds int32 limit");

    const bool idxOk = topk_indices.scalar_type() == at::kInt &&
        ((squeezeOutput && topk_indices.dim() == 2 && topk_indices.size(0) == S && topk_indices.size(1) == kD512TopK) ||
            (topk_indices.dim() == 3 && topk_indices.size(0) == H && topk_indices.size(1) == S &&
                topk_indices.size(2) == kD512TopK));
    TORCH_CHECK(idxOk, kOpLabel, ": topk_indices must be int32 [", H, ", ", S, ", ", kD512TopK,
        "] (or [S, 8] when x is 2D), got shape=", topk_indices.sizes(), " dtype=", topk_indices.scalar_type());
    const bool probsOk = topk_probs.scalar_type() == at::kFloat &&
        ((squeezeOutput && topk_probs.dim() == 2 && topk_probs.size(0) == S && topk_probs.size(1) == kD512TopK) ||
            (topk_probs.dim() == 3 && topk_probs.size(0) == H && topk_probs.size(1) == S &&
                topk_probs.size(2) == kD512TopK));
    TORCH_CHECK(probsOk, kOpLabel, ": topk_probs must be float32 [", H, ", ", S, ", ", kD512TopK,
        "] (or [S, 8] when x is 2D), got shape=", topk_probs.sizes(), " dtype=", topk_probs.scalar_type());

    TORCH_CHECK(
        w_gate.is_contiguous() && w_gate.scalar_type() == at::kBFloat16 && (w_gate.dim() == 3 || w_gate.dim() == 4),
        kOpLabel,
        ": w_gate must be contiguous BF16 3D [E, 512, D_expert] or 4D [H, E_per_h, 512, D_expert], got shape=",
        w_gate.sizes(), " dtype=", w_gate.scalar_type(), " contiguous=", w_gate.is_contiguous());
    int64_t dExpert = w_gate.size(w_gate.dim() - 1);
    TORCH_CHECK(dExpert >= kD512DimAlign && (dExpert % kD512DimAlign) == 0, kOpLabel,
        ": D_expert must be >= 256 and a multiple of 256, got D_expert=", dExpert);
    TORCH_CHECK(dExpert <= kInt32Max / kD512Head, kOpLabel, ": D_head * D_expert exceeds int32 stride");

    auto checkRoutedBf16 = [&](const at::Tensor &t, int64_t d0, int64_t d1, const char *name) {
        const bool ok = t.is_contiguous() && t.scalar_type() == at::kBFloat16 &&
            ((t.dim() == 3 && t.size(0) == eTotal && t.size(1) == d0 && t.size(2) == d1) ||
                (t.dim() == 4 && t.size(0) == H && t.size(1) == num_experts && t.size(2) == d0 && t.size(3) == d1));
        TORCH_CHECK(ok, kOpLabel, ": ", name, " must be contiguous BF16 [", eTotal, ", ", d0, ", ", d1, "] or [", H,
            ", ", num_experts, ", ", d0, ", ", d1, "], got shape=", t.sizes(), " dtype=", t.scalar_type(),
            " contiguous=", t.is_contiguous());
    };
    checkRoutedBf16(w_gate, kD512Head, dExpert, "w_gate");
    checkRoutedBf16(w_up, kD512Head, dExpert, "w_up");
    checkRoutedBf16(w_down, dExpert, kD512Head, "w_down");

    const bool hasXShared = x_shared.has_value() && x_shared->defined();
    const bool hasWShared1 = w_shared_fc1.has_value() && w_shared_fc1->defined();
    const bool hasWShared2 = w_shared_fc2.has_value() && w_shared_fc2->defined();

    int64_t mSh = 0;
    int64_t mShBuf = 1;
    int64_t M0 = 0;
    int64_t M1 = 0;
    int64_t M2 = 0;
    int64_t mMax = 1;
    int64_t shWsSlots = 1;
    int64_t hasMod = 0;
    int64_t nShared = 0;
    int64_t dHiddenSh = kD512DimAlign;
    int64_t dInterSh = kD512DimAlign;
    int64_t shFc1Rows = 2 * kD512DimAlign;

    if (!hasXShared) {
        TORCH_CHECK(!hasWShared1 && !hasWShared2 && !shared_group_sizes.has_value(), kOpLabel,
            ": when x_shared is None, w_shared_fc1, w_shared_fc2, and shared_group_sizes must all be None");
    } else {
        const at::Tensor &xSharedT = *x_shared;
        CheckSameDevice(x, xSharedT, kOpLabel, "x_shared");
        TORCH_CHECK(xSharedT.dim() == 2 && xSharedT.scalar_type() == at::kBFloat16, kOpLabel,
            ": x_shared must be BF16 [M_sh, D_hidden_sh], got shape=", xSharedT.sizes(),
            " dtype=", xSharedT.scalar_type());
        mSh = xSharedT.size(0);
        dHiddenSh = xSharedT.size(1);
        TORCH_CHECK(mSh >= 0, kOpLabel, ": M_sh must be nonnegative, got ", mSh);
        TORCH_CHECK(dHiddenSh >= kD512DimAlign && (dHiddenSh % kD512DimAlign) == 0, kOpLabel,
            ": D_hidden_sh must be >= 256 and a multiple of 256, got D_hidden_sh=", dHiddenSh);

        TORCH_CHECK(hasWShared1 && hasWShared2, kOpLabel,
            ": w_shared_fc1 and w_shared_fc2 must both be provided when x_shared is set");
        const at::Tensor &w1 = *w_shared_fc1;
        const at::Tensor &w2 = *w_shared_fc2;
        CheckSameDevice(x, w1, kOpLabel, "w_shared_fc1");
        CheckSameDevice(x, w2, kOpLabel, "w_shared_fc2");

        TORCH_CHECK(w2.is_contiguous() && w2.scalar_type() == at::kBFloat16 && w2.dim() == 3, kOpLabel,
            ": w_shared_fc2 must be contiguous BF16 [N, D_hidden_sh, D_inter_sh], got shape=", w2.sizes(),
            " dtype=", w2.scalar_type(), " contiguous=", w2.is_contiguous());
        dInterSh = w2.size(2);
        TORCH_CHECK(dInterSh >= kD512DimAlign && (dInterSh % kD512DimAlign) == 0, kOpLabel,
            ": D_inter_sh must be >= 256 and a multiple of 256, got D_inter_sh=", dInterSh);
        TORCH_CHECK(dInterSh <= kInt32Max / 2, kOpLabel, ": 2 * D_inter_sh exceeds int32 limit");
        shFc1Rows = 2 * dInterSh;

        const bool okW1 = w1.is_contiguous() && w1.scalar_type() == at::kBFloat16 && w1.dim() == 3 && w1.size(0) >= 1 &&
            w1.size(0) <= kMaxSharedExperts && w1.size(1) == shFc1Rows && w1.size(2) == dHiddenSh;
        TORCH_CHECK(okW1, kOpLabel, ": w_shared_fc1 must be contiguous BF16 [N, ", shFc1Rows, ", ", dHiddenSh,
            "] (stacked [gate; up] layout) with 1 <= N <= ", kMaxSharedExperts, ", got shape=", w1.sizes(),
            " dtype=", w1.scalar_type(), " contiguous=", w1.is_contiguous());
        nShared = w1.size(0);
        const bool okW2 = (w2.size(0) == nShared && w2.size(1) == dHiddenSh && w2.size(2) == dInterSh);
        TORCH_CHECK(okW2, kOpLabel, ": w_shared_fc2 must be contiguous BF16 [", nShared, ", ", dHiddenSh, ", ",
            dInterSh, "], got shape=", w2.sizes());

        TORCH_CHECK(shFc1Rows <= kInt32Max / dHiddenSh, kOpLabel,
            ": Sh_fc1_rows * D_hidden_sh exceeds int32 element-offset limit");
        TORCH_CHECK(dHiddenSh <= kInt32Max / dInterSh, kOpLabel,
            ": D_hidden_sh * D_inter_sh exceeds int32 element-offset limit");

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
            const int64_t nMod = nShared - 1;
            TORCH_CHECK(nMod * shFc1Rows <= kInt32Max / dHiddenSh, kOpLabel,
                ": (N - 1) * Sh_fc1_rows * D_hidden_sh exceeds int32 element-offset limit");
            TORCH_CHECK(nMod * dHiddenSh <= kInt32Max / dInterSh, kOpLabel,
                ": (N - 1) * D_hidden_sh * D_inter_sh exceeds int32 element-offset limit");
            hasMod = (mSh > 0) ? 1 : 0;
        }

        if (mSh > 0) {
            mShBuf = mSh;
            const int64_t nShChunks = dInterSh / 128;
            const int64_t t0Sh = (M0 + kTileMSh - 1) / kTileMSh;
            const int64_t t1Sh = (M1 + kTileMSh - 1) / kTileMSh;
            const int64_t t2Sh = (M2 + kTileMSh - 1) / kTileMSh;
            const int64_t totalShTiles = t0Sh + t1Sh + t2Sh;
            const int64_t rawMMax = std::max<int64_t>(1, (totalShTiles + G - 1) / G);
            const int64_t nShStripes = (hasMod != 0) ? (2 * nShChunks) : nShChunks;
            TORCH_CHECK(rawMMax <= kD512ShMaxTilesPerGroup, kOpLabel, ": M_max=", rawMMax, " tiles/AIC (G=", G,
                ") exceeds limit ", kD512ShMaxTilesPerGroup);

            // Odd-stride M_max L2 de-aliasing eliminates power-of-2 per-AIC sh_ws set-aliasing across AICs.
            mMax = rawMMax;
            if ((mMax & 1) == 0 && mMax < kD512ShMaxTilesPerGroup) {
                const int64_t paddedSlots = G * (mMax + 1) * nShStripes;
                if (paddedSlots <= kInt32Max / (kTileMSh * kShWsCols) &&
                    paddedSlots * kTileMSh * kShWsCols * 2 <= kD512MaxShWsBytes) {
                    mMax += 1;
                }
            }
            shWsSlots = G * mMax * nShStripes;
            TORCH_CHECK(shWsSlots <= kInt32Max / (kTileMSh * kShWsCols), kOpLabel,
                ": sh_ws elements exceed int32 offset limit");
            TORCH_CHECK(
                shWsSlots * kTileMSh * kShWsCols * 2 <= kD512MaxShWsBytes, kOpLabel, ": sh_ws exceeds 4096 MiB cap");
        }
    }

    const int64_t nExpChunks = dExpert / 128;
    int64_t g2TileM = G * 2 * kTileM;
    int64_t g2Hrows = G * 2 * (nExpChunks * kTileM);
    TORCH_CHECK(g2TileM <= kInt32Max / kD512Head && g2Hrows <= kInt32Max / 128, kOpLabel,
        ": workspace x_ws/h_ws exceeds int32 element-offset limit");
    const int64_t wsBytes = g2TileM * kD512Head * 2 + g2Hrows * 128 * 2 + 1024 + (vH * ehPad * 8) + (H * ehPad * 12);
    TORCH_CHECK(wsBytes <= kInt32Max, kOpLabel, ": total kernel workspace exceeds int32 byte-offset limit");

    int64_t ePerH = num_experts;
    int64_t ePad = Align16(eTotal);
    int64_t sTopk = S * kD512TopK;
    int64_t hDhead = H * kD512Head;
    int64_t R = S * H;
    int64_t shPredrainWaves = 0;

    const c10::DeviceGuard deviceGuard(x.device());
    at::Tensor topk2d = topk_indices.contiguous().view({H, sTopk});
    CheckTopkIndicesRange(topk2d, num_experts, kOpLabel);
    auto bf16Opts = x.options().dtype(at::kBFloat16);
    auto i32Opts = x.options().dtype(at::kInt);

    // Reshape 3D/4D weight tensors to 2D zero-copy views so pytorch_npu_helper sets ACL_FORMAT_ND (not NCL).
    at::Tensor wGate2d = w_gate.view({eTotal * kD512Head, dExpert});
    at::Tensor wUp2d = w_up.view({eTotal * kD512Head, dExpert});
    at::Tensor wDown2d = w_down.view({eTotal * dExpert, kD512Head});

    at::Tensor xSharedC;
    at::Tensor wShFc1View;
    at::Tensor wShFc2View;
    at::Tensor wModFc1View;
    at::Tensor wModFc2View;
    if (!hasXShared) {
        // When x_shared is None, M_sh=0 -> kernel skips all shared/group GM loads/stores.
        xSharedC = at::zeros({1, dHiddenSh}, bf16Opts);
        wShFc1View = at::empty({shFc1Rows, dHiddenSh}, bf16Opts);
        wShFc2View = at::empty({dHiddenSh, dInterSh}, bf16Opts);
        wModFc1View = wShFc1View;
        wModFc2View = wShFc2View;
    } else {
        const at::Tensor &w1 = *w_shared_fc1;
        const at::Tensor &w2 = *w_shared_fc2;
        xSharedC = (mSh > 0) ? x_shared->contiguous() : at::zeros({1, dHiddenSh}, bf16Opts);
        wShFc1View = w1.select(0, 0);
        wShFc2View = w2.select(0, 0);
        if (hasMod != 0) {
            const int64_t nMod = nShared - 1;
            wModFc1View = w1.slice(0, 1, nShared).view({nMod * shFc1Rows, dHiddenSh});
            wModFc2View = w2.slice(0, 1, nShared).view({nMod * dHiddenSh, dInterSh});
        } else {
            wModFc1View = wShFc1View;
            wModFc2View = wShFc2View;
        }
    }

    at::Tensor xFlat = x.contiguous().view({R, kD512Head});
    at::Tensor probs2d = topk_probs.contiguous().view({H, sTopk});

    at::Tensor sortedOutput = at::empty({nCap, kD512Head}, bf16Opts);
    at::Tensor shWs = at::empty({shWsSlots * kTileMSh, kShWsCols}, bf16Opts);
    at::Tensor sortedTokenRow = at::empty({1, nCap}, i32Opts);
    at::Tensor rowToSortedPos = at::empty({H, sPadTopk}, i32Opts);
    at::Tensor tileSched = at::empty({tCap, kTileSchedCols}, i32Opts);
    at::Tensor metaOut = at::empty({1, kMetaOutCols}, i32Opts);
    at::Tensor outRouted = at::empty({S, H, kD512Head}, bf16Opts);
    at::Tensor outRouted2d = outRouted.view({S, hDhead});
    at::Tensor outSharedBuf = at::empty({mShBuf, dHiddenSh}, bf16Opts);

    EXEC_NPU_CMD<kLocalMoeFfnBf16D512OpName>(xFlat, topk2d, probs2d, wGate2d, wUp2d, wDown2d, xSharedC, wShFc1View,
        wShFc2View, wModFc1View, wModFc2View, G, V, g2TileM, g2Hrows, H, S, ePerH, ehPad, vH, ePad, sTopk, sPadTopk,
        nCap, tCap, hDhead, R, eTotal, mSh, mShBuf, M0, M1, M2, mMax, shWsSlots, hasMod, shPredrainWaves, dExpert,
        dHiddenSh, dInterSh, shFc1Rows, sortedOutput, shWs, sortedTokenRow, rowToSortedPos, tileSched, metaOut,
        outRouted2d, outSharedBuf);

    at::Tensor outShared = (mSh == 0) ? outSharedBuf.slice(0, 0, 0) : outSharedBuf;
    return std::make_tuple(squeezeOutput ? outRouted.squeeze(1) : outRouted, outShared);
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

    TORCH_CHECK((x.dim() == 2 || x.dim() == 3) && x.scalar_type() == at::kBFloat16 &&
            (x.size(x.dim() - 1) == kD256Head || x.size(x.dim() - 1) == kD512Head),
        kOpLabel, ": x must be BF16 [S, D] or [S, H, D] with D in {256, 512}, got shape=", x.sizes(),
        " dtype=", x.scalar_type());

    if (x.size(x.dim() - 1) == kD512Head) {
        return RunLocalMoeFfnBf16D512(x, topk_probs, topk_indices, num_experts, w_gate, w_up, w_down, x_shared,
            w_shared_fc1, w_shared_fc2, shared_group_sizes, num_aic);
    }
    return RunLocalMoeFfnBf16D256(x, topk_probs, topk_indices, num_experts, w_gate, w_up, w_down, x_shared,
        w_shared_fc1, w_shared_fc2, shared_group_sizes, num_aic);
}

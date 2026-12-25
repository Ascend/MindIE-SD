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

#include "moe_gating_top_k.h"

#include <algorithm>
#include <c10/core/DeviceGuard.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>

#include "pytorch_npu_helper.h"

namespace {

constexpr std::string_view kMindieMoeGatingTopKOpName = "aclnnMindieMoeGatingTopK";

constexpr int64_t kMaxNumAic = 32;
constexpr int64_t kMaxTopK = 64;
constexpr int64_t kTileM = 128;
constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();

inline void CheckSameDevice(const at::Tensor &ref, const at::Tensor &t, const char *opName, const char *name) {
    TORCH_CHECK(t.device() == ref.device(), opName, " device mismatch: ", name, " is on ", t.device(), ", expected ",
        ref.device());
}

} // namespace

std::tuple<at::Tensor, at::Tensor> moe_gating_top_k_mindie_sd_impl_npu(const at::Tensor &x_heads,
    const at::Tensor &gate_hi, const c10::optional<at::Tensor> &gate_lo, const c10::optional<at::Tensor> &expert_bias,
    int64_t num_experts, int64_t top_k, bool route_norm, double route_scale, double norm_eps, int64_t num_aic) {
    constexpr const char *kOpLabel = "MindieMoeGatingTopK";
    TORCH_CHECK(num_aic >= 1 && num_aic <= kMaxNumAic, kOpLabel, " requires 1 <= num_aic <= ", kMaxNumAic,
        ", got num_aic=", num_aic);
    TORCH_CHECK(
        x_heads.device().is_privateuseone(), kOpLabel, " requires NPU tensors; got x_heads.device=", x_heads.device());
    CheckSameDevice(x_heads, gate_hi, kOpLabel, "gate_hi");

    TORCH_CHECK(x_heads.dim() == 3 && x_heads.scalar_type() == at::kBFloat16, kOpLabel,
        ": x_heads must be 3D BF16 [S, H, D], got shape=", x_heads.sizes(), " dtype=", x_heads.scalar_type());
    const int64_t S = x_heads.size(0);
    const int64_t H = x_heads.size(1);
    const int64_t D = x_heads.size(2);
    TORCH_CHECK(
        S >= 1 && H >= 1 && D >= 1, kOpLabel, ": x_heads dimensions must be positive, got shape=", x_heads.sizes());

    TORCH_CHECK(num_experts >= 0, kOpLabel, ": num_experts must be nonnegative (0 to infer), got ", num_experts);
    TORCH_CHECK(gate_hi.is_contiguous() && gate_hi.scalar_type() == at::kBFloat16, kOpLabel,
        ": gate_hi must be contiguous BF16, got dtype=", gate_hi.scalar_type(),
        " contiguous=", gate_hi.is_contiguous());

    int64_t E = 0;
    if (gate_hi.dim() == 3) {
        TORCH_CHECK(gate_hi.size(0) == H && gate_hi.size(2) == D, kOpLabel, ": 3D gate_hi shape ", gate_hi.sizes(),
            " incompatible with x_heads ", x_heads.sizes());
        E = gate_hi.size(1);
    } else if (gate_hi.dim() == 2) {
        TORCH_CHECK(gate_hi.size(1) == D && (gate_hi.size(0) % H) == 0, kOpLabel, ": 2D gate_hi shape ",
            gate_hi.sizes(), " incompatible with H=", H, ", D=", D);
        E = gate_hi.size(0) / H;
    } else {
        TORCH_CHECK(false, kOpLabel, ": gate_hi must be 2D [H*E, D] or 3D [H, E, D], got shape=", gate_hi.sizes());
    }
    TORCH_CHECK(E >= 1, kOpLabel, ": num_experts must be positive, got E=", E);
    if (num_experts > 0) {
        TORCH_CHECK(E == num_experts, kOpLabel, ": gate_hi implies E=", E, " != num_experts=", num_experts);
    }

    const int64_t maxK = std::min(E, kMaxTopK);
    TORCH_CHECK(
        top_k >= 1 && top_k <= maxK, kOpLabel, " requires 1 <= top_k <= min(E, 64)=", maxK, ", got top_k=", top_k);

    const float routeScaleF = static_cast<float>(route_scale);
    const float normEpsF = static_cast<float>(norm_eps);
    TORCH_CHECK(std::isfinite(route_scale) && std::isfinite(routeScaleF), kOpLabel,
        ": route_scale must be finite in FP32, got ", route_scale);
    TORCH_CHECK(std::isfinite(norm_eps) && std::isfinite(normEpsF) && normEpsF > 0.0f, kOpLabel,
        ": norm_eps must be finite and positive in FP32, got ", norm_eps);

    TORCH_CHECK(H <= kMaxInt32 / D, kOpLabel, ": H*D exceeds int32 limit (H=", H, ", D=", D, ")");
    const int64_t HD = H * D;
    TORCH_CHECK(
        S <= kMaxInt32 / HD, kOpLabel, ": S*H*D exceeds int32 element-offset limit (S=", S, ", H=", H, ", D=", D, ")");
    TORCH_CHECK(H <= kMaxInt32 / E, kOpLabel, ": H*E exceeds int32 limit (H=", H, ", E=", E, ")");
    const int64_t HE = H * E;
    TORCH_CHECK(
        HE <= kMaxInt32 / D, kOpLabel, ": H*E*D exceeds int32 element-offset limit (H=", H, ", E=", E, ", D=", D, ")");
    TORCH_CHECK(H <= kMaxInt32 / S, kOpLabel, ": H*S exceeds int32 limit (H=", H, ", S=", S, ")");
    const int64_t HS = H * S;
    TORCH_CHECK(HS <= kMaxInt32 / top_k, kOpLabel, ": H*S*K exceeds int32 element-offset limit (H=", H, ", S=", S,
        ", K=", top_k, ")");
    const int64_t tilesPerH = (S + kTileM - 1) / kTileM;
    TORCH_CHECK(H <= kMaxInt32 / tilesPerH, kOpLabel, ": H*ceil(S/128) exceeds int32 limit (H=", H, ", S=", S, ")");

    const bool hasGateLoVal = gate_lo.has_value() && gate_lo->defined();
    if (hasGateLoVal) {
        const at::Tensor &glo = *gate_lo;
        CheckSameDevice(x_heads, glo, kOpLabel, "gate_lo");
        const bool okGlo = glo.is_contiguous() && glo.scalar_type() == at::kBFloat16 &&
            ((glo.dim() == 2 && glo.size(0) == HE && glo.size(1) == D) ||
                (glo.dim() == 3 && glo.size(0) == H && glo.size(1) == E && glo.size(2) == D));
        TORCH_CHECK(okGlo, kOpLabel, ": gate_lo must be contiguous BF16 [", HE, ", ", D, "] or [", H, ", ", E, ", ", D,
            "], got shape=", glo.sizes(), " dtype=", glo.scalar_type(), " contiguous=", glo.is_contiguous());
    }

    const bool hasBiasVal = expert_bias.has_value() && expert_bias->defined();
    if (hasBiasVal) {
        const at::Tensor &bias = *expert_bias;
        CheckSameDevice(x_heads, bias, kOpLabel, "expert_bias");
        const bool okBias = bias.is_contiguous() && bias.scalar_type() == at::kFloat &&
            ((bias.dim() == 1 && bias.size(0) == HE) || (bias.dim() == 2 && bias.size(0) == H && bias.size(1) == E));
        TORCH_CHECK(okBias, kOpLabel, ": expert_bias must be contiguous FP32 [", HE, "] or [", H, ", ", E,
            "], got shape=", bias.sizes(), " dtype=", bias.scalar_type(), " contiguous=", bias.is_contiguous());
    }

    const c10::DeviceGuard deviceGuard(x_heads.device());
    // Materialize contiguous x_heads only after all argument, shape, and int32-offset checks pass.
    // Reshape all 3D inputs/outputs to 2D zero-copy views so pytorch_npu_helper uses ACL_FORMAT_ND (not NCL).
    at::Tensor x2d = x_heads.contiguous().view({S, HD});
    at::Tensor wHi2d = gate_hi.view({HE, D});

    const int64_t hasGateLo = hasGateLoVal ? 1 : 0;
    // Zero-copy alias when has_gate_lo == 0 (never read by kernel).
    at::Tensor wLo2d = hasGateLoVal ? gate_lo->view({HE, D}) : wHi2d;

    const int64_t hasBias = hasBiasVal ? 1 : 0;
    // Fresh stream-local dummy tensor when has_bias == 0 avoids cross-process static NPU tensor lifetime issues.
    at::Tensor bias2d =
        hasBiasVal ? expert_bias->view({1, HE}) : at::zeros({1, 1}, x_heads.options().dtype(at::kFloat));

    at::Tensor outProbs = at::empty({H, S, top_k}, x_heads.options().dtype(at::kFloat));
    at::Tensor outIndices = at::empty({H, S, top_k}, x_heads.options().dtype(at::kInt));
    at::Tensor probs2d = outProbs.view({HS, top_k});
    at::Tensor idx2d = outIndices.view({HS, top_k});

    const int64_t routeNormInt = route_norm ? 1 : 0;
    const double routeScaleArg = static_cast<double>(routeScaleF);
    const double normEpsArg = static_cast<double>(normEpsF);

    EXEC_NPU_CMD<kMindieMoeGatingTopKOpName>(x2d, wHi2d, wLo2d, bias2d, num_aic, S, H, D, E, top_k, hasGateLo, hasBias,
        routeNormInt, routeScaleArg, normEpsArg, probs2d, idx2d);

    return std::make_tuple(outProbs, outIndices);
}

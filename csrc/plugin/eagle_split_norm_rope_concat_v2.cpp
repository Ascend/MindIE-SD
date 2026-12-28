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

#include <cmath>
#include <limits>
#include <memory>
#include <string_view>
#include <tuple>
#include <vector>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include "pytorch_npu_helper.h"
#include "../ops/eagle_split_norm_rope_concat_v2/op_host/eagle_split_norm_rope_concat_v2_sections.h"

namespace {
constexpr std::string_view EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_NAME = "aclnnEagleSplitNormRopeConcatV2";

struct OptionalIntList {
    // Only an omitted list may become nullptr. A failed allocation must not change the inferred layout.
    OptionalIntList(c10::OptionalIntArrayRef values, const char *name)
        : array(values.has_value() ? ::ConvertType(values.value()) : nullptr, aclDestroyIntArray) {
        TORCH_CHECK(!values.has_value() || array != nullptr, "aclCreateIntArray failed for ", name);
    }

    std::unique_ptr<AclIntArray, decltype(&aclDestroyIntArray)> array;
};

// EXEC_NPU_CMD finds this overload via ADL and releases the array in its callback.
AclIntArray *ConvertType(OptionalIntList &values) { return values.array.release(); }

void CheckFloatingInput(const at::Tensor &tensor, const at::Tensor &qkv, const char *name, bool emptySeq = false) {
    TORCH_CHECK(tensor.device() == qkv.device(), name, " must be on the same NPU as qkv");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK((emptySeq || tensor.numel() > 0) && tensor.numel() <= std::numeric_limits<int32_t>::max(), name,
        " invalid element count");
}

void CheckIndices(const at::Tensor &indices, const at::Tensor &qkv, bool permutation, bool validate) {
    const char *name = permutation ? "token_indices" : "weight_indices";
    const int64_t tokens = qkv.size(0);
    TORCH_CHECK(
        indices.device() == qkv.device() && indices.is_contiguous() && indices.dim() == 1 && indices.numel() == tokens,
        name, " must be contiguous [T] on the same NPU as qkv");
    TORCH_CHECK(
        indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong, name, " must be int32 or int64");
    if (!validate) {
        return;
    }
    // Keep trusted mappings on device. For strict calls check the permutation in linear time.
    const auto host = indices.cpu().to(at::kLong);
    const auto *values = host.data_ptr<int64_t>();
    std::vector<uint8_t> seen(permutation ? tokens : 0);
    for (int64_t i = 0; i < tokens; ++i) {
        const int64_t value = values[i];
        TORCH_CHECK(value >= 0 && value < (permutation ? tokens : 3), name, " out of range at row ", i);
        if (permutation) {
            TORCH_CHECK(!seen[value], "token_indices must be a permutation, duplicate at row ", i);
            seen[value] = 1;
        }
    }
}

using V2Result = std::tuple<at::Tensor, at::Tensor, at::Tensor, c10::optional<at::Tensor>>;

V2Result eagle_split_norm_rope_concat_v2_impl_npu(const at::Tensor &qkv,
    const c10::optional<at::Tensor> &norm_query_weight, const c10::optional<at::Tensor> &norm_key_weight,
    const at::Tensor &rope_cos, const at::Tensor &rope_sin, c10::OptionalIntArrayRef counts, int64_t norm_type,
    int64_t rope_type, c10::OptionalIntArrayRef rotary_dim, double eps, bool output_bnsd, bool norm_out_fp32,
    bool rope_fused, bool norm_bf16_gain, c10::optional<int64_t> k_cache_mode,
    const c10::optional<at::Tensor> &token_indices, const c10::optional<at::Tensor> &weight_indices,
    bool validate_indices) {
    const int64_t kCacheMode = k_cache_mode.value_or(0);
    TORCH_CHECK(qkv.device().type() == c10::DeviceType::PrivateUse1, "qkv must be an NPU tensor");
    const bool interleaved = !counts.has_value();
    const int64_t unbatchedRank = interleaved ? 4 : 3;
    TORCH_CHECK(qkv.dim() == unbatchedRank || qkv.dim() == unbatchedRank + 1,
        interleaved ? "head_counts=None requires SH3D or BHS3D" : "qkv must be SND or BSND");
    TORCH_CHECK(
        qkv.scalar_type() == at::kHalf || qkv.scalar_type() == at::kBFloat16, "qkv must be float16 or bfloat16");
    TORCH_CHECK(!norm_bf16_gain || (qkv.scalar_type() == at::kBFloat16 && norm_type == 3),
        "norm_bf16_gain requires BF16 and norm_type=3");
    const int64_t dim = qkv.size(-1);
    int64_t rotaryDim = dim;
    if (rotary_dim.has_value()) {
        const char *error =
            eagle_snrc_v2::ResolveSections(rotary_dim->data(), rotary_dim->size(), dim, rope_type, rotaryDim);
        TORCH_CHECK(error == nullptr, error);
    } else {
        TORCH_CHECK(dim == 128, "omitting rotary_dim requires head_dim=128");
    }
    // An explicit zero requests the same four-output contract, without allocating a cache.
    if (k_cache_mode.has_value()) {
        TORCH_CHECK(kCacheMode >= 0 && kCacheMode <= 2, "k_cache_mode must be 0, 1 or 2");
        TORCH_CHECK(
            interleaved && qkv.dim() == 4 && qkv.size(-1) == 128 && norm_bf16_gain && rope_type == 1 && !output_bnsd,
            "k_cache_mode requires SH3D with D=128, weighted BF16 gain, Half RoPE and output_bnsd=False");
        TORCH_CHECK(rotary_dim.has_value() && eagle_snrc_v2::IsProSections(rotary_dim->data(), rotary_dim->size()),
            "k_cache_mode requires rotary_dim=[32] or [32,48,48]");
        TORCH_CHECK(rope_cos.dim() == 2 && rope_cos.scalar_type() == at::kFloat && rope_cos.size(1) == rotaryDim / 2,
            "k_cache_mode requires FP32 cos/sin [S,R/2]");
    }
    const bool emptySeq = interleaved && qkv.dim() == 4 && qkv.size(0) == 0;
    CheckFloatingInput(qkv, qkv, "qkv", emptySeq);
    const bool batched = qkv.dim() != unbatchedRank;
    const int64_t batch = batched ? qkv.size(0) : 1;
    const int64_t sequence = interleaved && !batched ? qkv.size(0) : qkv.size(-3);
    const int64_t h = qkv.size(1);
    TORCH_CHECK(!interleaved || (h > 0 && h <= 128), "Ascend950 requires each Q/K/V head count in [1,128]");
    const int64_t equalHeads[] = {h, h, h};
    const at::IntArrayRef head_counts = interleaved ? at::IntArrayRef(equalHeads) : counts.value();
    TORCH_CHECK(!interleaved || qkv.size(-2) == 3, "interleaved QKV requires a component dimension of 3");
    const int64_t totalHeads = interleaved ? 3 * h : qkv.size(-2);
    TORCH_CHECK(norm_type == 2 || norm_type == 3,
        "norm_type must be 2 (RMS_NORM) or 3 (RMS_NORM_AFFINE); other modes are not supported");
    TORCH_CHECK(rope_type == 0 || rope_type == 1, "rope_type must be 0 (interleave) or 1 (half)");
    const float floatEps = static_cast<float>(eps);
    TORCH_CHECK(std::isfinite(eps) && std::isfinite(floatEps) && floatEps > 0,
        "eps must be finite and positive after conversion to float32");
    TORCH_CHECK(head_counts.size() == 3, "head_counts must contain exactly three integers [Hq,Hk,Hv]");
    for (const auto head : head_counts) {
        TORCH_CHECK(head > 0 && head <= totalHeads, "each head count must be in [1,Htotal]");
    }
    TORCH_CHECK(head_counts[0] + head_counts[1] + head_counts[2] == totalHeads, "head counts must sum to Htotal");
    const c10::DeviceGuard deviceGuard(qkv.device());
    const char *soc = aclrtGetSocName();
    TORCH_CHECK(soc != nullptr, "Cannot query NPU SoC for EagleSplitNormRopeConcatV2");
    TORCH_CHECK(std::string_view(soc).find("Ascend950") == 0, "EagleSplitNormRopeConcatV2 requires Ascend 950");
    for (const auto head : head_counts) {
        TORCH_CHECK(head <= 128, "Ascend950 requires each Q/K/V head count in [1,128]");
    }
    const bool indexed = token_indices.has_value();
    TORCH_CHECK(indexed || !weight_indices.has_value(), "weight_indices requires token_indices");
    if (indexed) {
        TORCH_CHECK(!batched && !interleaved && qkv.scalar_type() == at::kBFloat16 && dim == 128 &&
                head_counts[0] == 24 && head_counts[1] == 24 && head_counts[2] == 24,
            "token_indices requires BF16 [T,72,128] and head_counts=[24,24,24]");
        TORCH_CHECK(norm_type == 3 && norm_out_fp32 && !norm_bf16_gain && !output_bnsd && !k_cache_mode.has_value(),
            "token_indices requires FP32 weighted RMSNorm, SND output and omitted k_cache_mode");
        TORCH_CHECK(rope_type == 1 && !rope_fused && rotary_dim.has_value() && rotary_dim->size() == 1 &&
                rotaryDim == 96 && rope_cos.dim() == 2 && rope_cos.scalar_type() == at::kFloat &&
                rope_cos.size(1) == 48,
            "token_indices requires one 96-channel Half rotation with FP32 cos/sin [T,48]");
    }
    const auto phaseType = rope_cos.scalar_type();
    const bool packedFp32Weights = !indexed && !interleaved && norm_query_weight.has_value() &&
        norm_query_weight->defined() && norm_query_weight->scalar_type() == at::kFloat;
    if (packedFp32Weights) {
        TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && dim == 128 && phaseType == at::kFloat && norm_type == 3 &&
                norm_out_fp32 && !norm_bf16_gain,
            "FP32 norm weights require packed BF16 QKV with D=128, FP32 phases and FP32 weighted RMSNorm");
    }
    const auto checkWeight = [&](const c10::optional<at::Tensor> &weight, const char *name) {
        const bool present = weight.has_value() && weight->defined();
        TORCH_CHECK(norm_type != 3 || present, name, " is required for norm_type=3");
        if (present) {
            CheckFloatingInput(*weight, qkv, name);
            if (indexed) {
                TORCH_CHECK(weight->scalar_type() == at::kFloat &&
                        (weight->dim() == 1 || (weight->dim() == 2 && weight->size(0) == 3)) && weight->size(-1) == dim,
                    name, " must be FP32 [128] or [3,128]");
                return;
            }
            TORCH_CHECK(weight->scalar_type() == (packedFp32Weights ? at::kFloat : qkv.scalar_type()), name,
                packedFp32Weights ? " must be FP32 like norm_query_weight" : " must have the same dtype as qkv");
            TORCH_CHECK(weight->dim() == 1 && weight->size(0) == dim, name, " must have shape [D]");
        }
    };
    checkWeight(norm_query_weight, "norm_query_weight");
    checkWeight(norm_key_weight, "norm_key_weight");
    TORCH_CHECK(phaseType == qkv.scalar_type() || (qkv.scalar_type() == at::kBFloat16 && phaseType == at::kFloat),
        "RoPE phases must match qkv dtype or be FP32 with BF16 qkv");
    TORCH_CHECK(rope_sin.scalar_type() == phaseType, "rope_cos and rope_sin must have identical dtypes");
    CheckFloatingInput(rope_cos, qkv, "rope_cos", emptySeq);
    CheckFloatingInput(rope_sin, qkv, "rope_sin", emptySeq);
    TORCH_CHECK(rope_cos.sizes() == rope_sin.sizes(), "rope_cos and rope_sin must have identical shapes");
    TORCH_CHECK(rope_cos.dim() >= 2 && rope_cos.dim() <= 4, "RoPE cache must have shape [S,W], [Bc,S,W] or [Bc,S,1,W]");
    TORCH_CHECK(rope_cos.size(-1) == rotaryDim || rope_cos.size(-1) == rotaryDim / 2,
        "RoPE cache last dimension must equal the rotated width (", rotaryDim, ") or half of it");
    const int64_t cacheBatch = rope_cos.dim() == 2 ? 1 : rope_cos.size(0);
    const int64_t cacheSequence = rope_cos.dim() == 4 ? rope_cos.size(1) : rope_cos.size(-2);
    TORCH_CHECK(cacheBatch == 1 || cacheBatch == batch, "RoPE cache batch must be 1 or B");
    TORCH_CHECK(cacheSequence == sequence, "RoPE cache sequence dimension must equal S");
    TORCH_CHECK(rope_cos.dim() != 4 || rope_cos.size(2) == 1, "RoPE cache head dimension must be 1");
    if (indexed) {
        TORCH_CHECK(norm_query_weight->dim() == norm_key_weight->dim(), "indexed Q/K weights must match in shape");
        TORCH_CHECK(
            norm_query_weight->dim() == 1 || weight_indices.has_value(), "[3,128] weights require weight_indices");
        CheckIndices(*token_indices, qkv, true, validate_indices);
        if (weight_indices.has_value()) {
            CheckIndices(*weight_indices, qkv, false, validate_indices);
        }
    }

    const auto allocate = [&](int64_t headCount) {
        std::vector<int64_t> shape;
        if (output_bnsd) {
            shape = {batch, headCount, sequence, dim};
        } else if (batched) {
            shape = {batch, sequence, headCount, dim};
        } else {
            shape = {sequence, headCount, dim};
        }
        return at_npu::native::empty_with_format(shape, qkv.options(), ACL_FORMAT_ND);
    };
    auto query = allocate(head_counts[0]);
    auto key = allocate(head_counts[1]);
    auto value = allocate(head_counts[2]);
    c10::optional<at::Tensor> kCache;
    if (kCacheMode != 0) {
        kCache = allocate(head_counts[1]);
    }
    if (emptySeq) {
        return {query, key, value, kCache};
    }
    OptionalIntList splits{counts, "head_counts"};
    OptionalIntList sections{rotary_dim, "rotary_dim"};
    EXEC_NPU_CMD<EAGLE_SPLIT_NORM_ROPE_CONCAT_V2_NAME>(qkv, splits, norm_query_weight, norm_key_weight, rope_cos,
        rope_sin, sections, token_indices, weight_indices, norm_type, rope_type, eps, output_bnsd, norm_out_fp32,
        rope_fused, norm_bf16_gain, kCacheMode, query, key, value, kCache);
    return {query, key, value, kCache};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(mindiesd, m) {
    m.def("eagle_split_norm_rope_concat_v2(Tensor qkv, "
          "Tensor? norm_query_weight, Tensor? norm_key_weight, Tensor rope_cos, Tensor rope_sin, "
          "int[]? head_counts, int norm_type, int rope_type, int[]? rotary_dim=None, float eps=1e-5, bool "
          "output_bnsd=True, "
          "*, bool norm_out_fp32=False, bool rope_fused=False, "
          "bool norm_bf16_gain=False, int? k_cache_mode=None, Tensor? token_indices=None, "
          "Tensor? weight_indices=None, bool validate_indices=True) -> (Tensor, Tensor, Tensor, Tensor?)");
}

TORCH_LIBRARY_IMPL(mindiesd, PrivateUse1, m) {
    m.impl("eagle_split_norm_rope_concat_v2", &eagle_split_norm_rope_concat_v2_impl_npu);
}

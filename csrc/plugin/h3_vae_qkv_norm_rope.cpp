/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 *
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#include <cmath>
#include <string_view>
#include <vector>

#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "pytorch_npu_helper.h"

#include "h3_vae_qkv_norm_rope.h"

namespace {
constexpr std::string_view H3_VAE_QKV_NORM_ROPE_NAME = "aclnnH3VaeQkvNormRope";
constexpr int64_t HEADS = 32;
constexpr int64_t HEAD_DIM = 64;
constexpr int64_t ROTARY_DIM = 48;
constexpr int64_t QKV_WIDTH = 3 * HEAD_DIM;

void CheckRopeInput(const at::Tensor &tensor, const at::Tensor &qkv, int64_t batch, int64_t seq, const char *name) {
    TORCH_CHECK(tensor.device() == qkv.device(), name, " must be on the same NPU as qkv");
    TORCH_CHECK(tensor.scalar_type() == at::kHalf, name, " must be float16");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.dim() == 4, name, " must be [1|B,S,1,48]");
    TORCH_CHECK(tensor.size(0) == 1 || tensor.size(0) == batch, name, " batch must be 1 or B");
    TORCH_CHECK(tensor.size(1) == seq, name, " sequence must equal S");
    TORCH_CHECK(tensor.size(2) == 1 && tensor.size(3) == ROTARY_DIM, name, " must be [1|B,S,1,48]");
}
} // namespace

at::Tensor h3_vae_qkv_norm_rope_impl_npu(
    const at::Tensor &qkv, const at::Tensor &cos, const at::Tensor &sin, double eps, bool copy_value) {
    TORCH_CHECK(qkv.device().type() == c10::DeviceType::PrivateUse1, "qkv must be an NPU tensor");
    TORCH_CHECK(qkv.dim() == 4 && qkv.size(2) == HEADS && qkv.size(3) == QKV_WIDTH, "qkv must be [B,S,32,192]");
    TORCH_CHECK(qkv.scalar_type() == at::kHalf, "qkv must be float16");
    TORCH_CHECK(qkv.is_contiguous(), "qkv must be contiguous");
    TORCH_CHECK(qkv.size(0) > 0 && qkv.size(1) > 0, "qkv batch and sequence must be positive");
    const float floatEps = static_cast<float>(eps);
    TORCH_CHECK(std::isfinite(eps) && std::isfinite(floatEps) && floatEps > 0,
        "eps must be finite and positive after conversion to float32");
    const int64_t batch = qkv.size(0);
    const int64_t seq = qkv.size(1);
    TORCH_CHECK(batch <= 262144 / seq, "packed token count exceeds the supported range");
    CheckRopeInput(cos, qkv, batch, seq, "cos");
    CheckRopeInput(sin, qkv, batch, seq, "sin");

    const int64_t branches = copy_value ? 3 : 2;
    std::vector<int64_t> outputShape{branches, batch, HEADS, seq, HEAD_DIM};
    auto out = at_npu::native::empty_with_format(outputShape, qkv.options(), ACL_FORMAT_ND);
    EXEC_NPU_CMD<H3_VAE_QKV_NORM_ROPE_NAME>(qkv, cos, sin, eps, copy_value, out);
    return out;
}

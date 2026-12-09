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
#include "eagle_rms_norm_indexed_scale_shift.h"

#include <ATen/ATen.h>
#include <torch/library.h>
#include <cmath>
#include <string_view>

#include "pytorch_npu_helper.h"

namespace {
constexpr std::string_view ACLNN_OP = "aclnnEagleRmsNormIndexedScaleShift";
constexpr const char *OP = "eagle_rms_norm_indexed_scale_shift: ";
} // namespace

at::Tensor eagle_rms_norm_indexed_scale_shift_impl_npu(const at::Tensor &x, const at::Tensor &weight,
    const at::Tensor &shift, const at::Tensor &scale, const at::Tensor &indices, double eps) {
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, OP, "inputs must be on NPU");
    TORCH_CHECK(x.dim() == 2, OP, "x must be [N,H]");
    TORCH_CHECK(x.size(1) >= 1 && x.size(1) <= 8192, OP, "hidden_size must be in [1, 8192]");
    const at::Tensor *inputs[] = {&x, &weight, &shift, &scale, &indices};
    for (const auto *input : inputs) {
        TORCH_CHECK(input->device() == x.device() && input->layout() == c10::kStrided, OP,
            "all inputs must be strided tensors on the same NPU");
    }
    TORCH_CHECK(x.size(1) == 1 || x.stride(1) == 1, OP, "x must have contiguous rows");
    TORCH_CHECK(weight.is_contiguous() && shift.is_contiguous() && scale.is_contiguous() && indices.is_contiguous(), OP,
        "weight, shift, scale and indices must be contiguous");
    for (const auto *input : {&x, &weight, &shift, &scale}) {
        TORCH_CHECK(input->scalar_type() == at::kBFloat16, OP, "floating inputs must be BF16");
    }
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(1), OP, "weight must be [H]");
    TORCH_CHECK(shift.dim() == 2 && shift.size(0) > 0 && shift.size(1) == x.size(1) && scale.sizes() == shift.sizes(),
        OP, "shift/scale must be [K,H], K>=1");
    TORCH_CHECK(indices.dim() == 1 && indices.size(0) == x.size(0) &&
            (indices.scalar_type() == at::kInt || indices.scalar_type() == at::kLong),
        OP, "indices must be int32/int64 [N]");
    TORCH_CHECK(std::isfinite(eps) && std::isfinite(static_cast<float>(eps)) && static_cast<float>(eps) > 0, OP,
        "eps must be finite and positive in FP32");
    auto output = at_npu::native::empty_with_format(x.sizes(), x.options(), ACL_FORMAT_ND);
    if (x.size(0) != 0) {
        EXEC_NPU_CMD<ACLNN_OP>(x, weight, shift, scale, indices, eps, output);
    }
    return output;
}

// FakeTensor and graph capture need only the output metadata of this private backend.
TORCH_LIBRARY_IMPL(mindiesd, Meta, m) {
    m.impl("eagle_rms_norm_indexed_scale_shift",
        [](const at::Tensor &x, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
            double) { return at::empty_like(x, x.options(), at::MemoryFormat::Contiguous); });
}

// Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
// MindIE is licensed under Mulan PSL v2.
// You can use this software according to the terms and conditions of the Mulan PSL v2.
// You may obtain a copy of Mulan PSL v2 at:
//          http://license.coscl.org.cn/MulanPSL2
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
// EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
// MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
// See the Mulan PSL v2 for more details.

#include <cmath>
#include <string_view>
#include <tuple>

#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "../ops/mindie_sol_attn/op_host/sol_attn_shape.h"
#include "pytorch_npu_helper.h"

namespace {
constexpr std::string_view kMindieSolAttn = "aclnnMindieSolAttn";

void CheckInput(const at::Tensor &input, const at::Tensor &q) {
    TORCH_CHECK(input.device() == q.device() && input.sizes() == q.sizes(),
        "Sol-Attn requires matching Q/K/V shapes on the same NPU");
    TORCH_CHECK(
        input.scalar_type() == at::kBFloat16 && input.is_contiguous(), "Sol-Attn requires contiguous BF16 Q/K/V");
    const auto format = at_npu::native::get_npu_format(input);
    TORCH_CHECK(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW || format == ACL_FORMAT_NHWC ||
            format == ACL_FORMAT_NCDHW || format == ACL_FORMAT_NCL,
        "Sol-Attn requires base NPU formats");
}

std::tuple<at::Tensor, at::Tensor> SolAttn(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    int64_t sinkBegin, int64_t sinkEnd, double scale, double tau) {
    TORCH_CHECK(q.device().is_privateuseone() && q.dim() == 4 && q.size(3) == sol_attn::kHeadDim,
        "Sol-Attn requires Q/K/V on NPU with shape [B, T, H, 128]");
    for (const auto *input : {&q, &k, &v}) {
        CheckInput(*input, q);
    }
    const c10_npu::NPUGuard guard(q.device());
    const char *soc = aclrtGetSocName();
    const std::string_view socName = soc == nullptr ? "" : soc;
    const bool a5 = socName.find("Ascend950") == 0;
    TORCH_CHECK(a5 || socName.find("Ascend910B") == 0, "Sol-Attn requires Ascend 910B or 950");
    sol_attn::Shape shape{};
    TORCH_CHECK(sol_attn::MakeShape(q.size(0), q.size(1), q.size(2), shape) && sol_attn::FitsWorkspace(shape, a5),
        "Sol-Attn exceeds the indexing or workspace limit");
    TORCH_CHECK(0 <= sinkBegin && sinkBegin <= sinkEnd && sinkEnd <= shape.blocks,
        "Sol-Attn sink block range is out of bounds");
    const double apiScale = static_cast<float>(scale);
    const double apiTau = static_cast<float>(tau);
    TORCH_CHECK(std::isfinite(static_cast<float>(apiScale * sol_attn::kLog2E)) && std::isfinite(apiTau),
        "Sol-Attn scale and tau must be finite in FP32");

    auto out = at_npu::native::empty_with_format(q.sizes(), q.options(), ACL_FORMAT_ND);
    auto lse = at_npu::native::empty_with_format(
        {shape.batch, shape.heads, shape.padded_lse}, q.options().dtype(at::kFloat), ACL_FORMAT_ND);
    const TensorWrapper aq{q, ACL_BF16, ACL_FORMAT_ND};
    const TensorWrapper ak{k, ACL_BF16, ACL_FORMAT_ND};
    const TensorWrapper av{v, ACL_BF16, ACL_FORMAT_ND};
    EXEC_NPU_CMD<kMindieSolAttn>(aq, ak, av, sinkBegin, sinkEnd, apiScale, apiTau, out, lse);
    return {out, lse.narrow(2, 0, shape.tokens)};
}

std::tuple<at::Tensor, at::Tensor> SolAttnMeta(
    const at::Tensor &q, const at::Tensor &, const at::Tensor &, int64_t, int64_t, double, double) {
    const auto tokens = q.sym_size(1);
    const auto paddedLse = (tokens + 7) / 8 * 8;
    auto lse = at::empty_symint({q.sym_size(0), q.sym_size(2), paddedLse}, q.options().dtype(at::kFloat));
    return {at::empty_like(q), lse.narrow_symint(2, 0, tokens)};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(mindiesd, ops) {
    ops.def("sol_attn(Tensor q, Tensor k, Tensor v, int sink_begin, int sink_end, float scale, float tau) "
            "-> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(mindiesd, PrivateUse1, ops) { ops.impl("sol_attn", &SolAttn); }

TORCH_LIBRARY_IMPL(mindiesd, Meta, ops) { ops.impl("sol_attn", &SolAttnMeta); }

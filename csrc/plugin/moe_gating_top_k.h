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

#ifndef MINDIE_SD_MOE_GATING_TOP_K_H
#define MINDIE_SD_MOE_GATING_TOP_K_H

#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <cstdint>
#include <tuple>

std::tuple<at::Tensor, at::Tensor> moe_gating_top_k_mindie_sd_impl_npu(const at::Tensor &x_heads,
    const at::Tensor &gate_hi, const c10::optional<at::Tensor> &gate_lo, const c10::optional<at::Tensor> &expert_bias,
    int64_t num_experts, int64_t top_k, bool route_norm, double route_scale, double norm_eps, int64_t num_aic);

#endif // MINDIE_SD_MOE_GATING_TOP_K_H

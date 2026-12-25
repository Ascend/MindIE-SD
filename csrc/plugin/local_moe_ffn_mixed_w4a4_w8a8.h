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

#ifndef MINDIE_SD_LOCAL_MOE_FFN_MIXED_W4A4_W8A8_H
#define MINDIE_SD_LOCAL_MOE_FFN_MIXED_W4A4_W8A8_H

#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <cstdint>
#include <tuple>

std::tuple<at::Tensor, at::Tensor> local_moe_ffn_mixed_w4a4_w8a8_mindie_sd_impl_npu(const at::Tensor &x,
    const at::Tensor &topk_probs, const at::Tensor &topk_indices, int64_t num_experts, const at::Tensor &w_gate,
    const at::Tensor &w_gate_scale, const at::Tensor &w_up, const at::Tensor &w_up_scale, const at::Tensor &w_down,
    const at::Tensor &w_down_scale, const c10::optional<at::Tensor> &x_shared,
    const c10::optional<at::Tensor> &w_shared_fc1, const c10::optional<at::Tensor> &w_shared_fc1_scale,
    const c10::optional<at::Tensor> &w_shared_fc2, const c10::optional<at::Tensor> &w_shared_fc2_scale,
    c10::OptionalIntArrayRef shared_group_sizes, int64_t num_aic);

#endif // MINDIE_SD_LOCAL_MOE_FFN_MIXED_W4A4_W8A8_H

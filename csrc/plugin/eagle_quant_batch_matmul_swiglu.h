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

#pragma once
#include <ATen/ATen.h>

at::Tensor eagle_quant_batch_matmul_swiglu_impl_npu(const at::Tensor &x1, const at::Tensor &x2, const at::Tensor &scale,
    const c10::optional<at::Tensor> &offset, const c10::optional<at::Tensor> &bias,
    const c10::optional<at::Tensor> &pertoken_scale, c10::optional<at::ScalarType> output_dtype, bool transpose_x1,
    bool transpose_x2, int64_t group_size);

at::Tensor eagle_quant_batch_matmul_swiglu_vae_impl_npu(const at::Tensor &x1, const at::Tensor &x2,
    const at::Tensor &scale, const c10::optional<at::Tensor> &offset, const c10::optional<at::Tensor> &bias,
    const c10::optional<at::Tensor> &pertoken_scale, c10::optional<at::ScalarType> output_dtype, bool transpose_x1,
    bool transpose_x2, int64_t group_size);

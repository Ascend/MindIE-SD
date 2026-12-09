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
#ifndef EAGLE_RMS_NORM_INDEXED_SCALE_SHIFT_IMPL_H
#define EAGLE_RMS_NORM_INDEXED_SCALE_SHIFT_IMPL_H
#include <ATen/Tensor.h>

at::Tensor eagle_rms_norm_indexed_scale_shift_impl_npu(const at::Tensor &x, const at::Tensor &weight,
    const at::Tensor &shift, const at::Tensor &scale, const at::Tensor &indices, double eps);
#endif

/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 */
#ifndef EAGLE_RMS_NORM_INDEXED_SCALE_SHIFT_IMPL_H
#define EAGLE_RMS_NORM_INDEXED_SCALE_SHIFT_IMPL_H
#include <ATen/Tensor.h>

at::Tensor eagle_rms_norm_indexed_scale_shift_impl_npu(const at::Tensor &x, const at::Tensor &weight,
    const at::Tensor &shift, const at::Tensor &scale, const at::Tensor &indices, double eps);
#endif

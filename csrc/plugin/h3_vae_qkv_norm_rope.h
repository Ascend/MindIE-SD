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

#ifndef H3_VAE_QKV_NORM_ROPE_MINDIE_SD_IMPL_H
#define H3_VAE_QKV_NORM_ROPE_MINDIE_SD_IMPL_H

#include <ATen/Tensor.h>

at::Tensor h3_vae_qkv_norm_rope_impl_npu(
    const at::Tensor &qkv,
    const at::Tensor &cos,
    const at::Tensor &sin,
    double eps,
    bool copy_value);

#endif // H3_VAE_QKV_NORM_ROPE_MINDIE_SD_IMPL_H

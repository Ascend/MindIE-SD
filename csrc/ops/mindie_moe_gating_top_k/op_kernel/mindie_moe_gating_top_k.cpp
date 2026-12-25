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

#include "tensorutils_cce.h"
using namespace ascrip;
#include "mindie_moe_gating_top_k_cube.h"
#include "mindie_moe_gating_top_k_vec.h"

extern "C" __global__ __aicore__ void mindie_moe_gating_top_k(GM_ADDR x_heads, GM_ADDR gate_hi, GM_ADDR gate_lo,
    GM_ADDR expert_bias, GM_ADDR topk_probs, GM_ADDR topk_indices, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    (void)workspace;
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t G = tiling_data.G;
    const int32_t S = tiling_data.S;
    const int32_t H = tiling_data.H;
    const int32_t D = tiling_data.D;
    const int32_t E = tiling_data.E;
    const int32_t K = tiling_data.K;
    const int32_t HD = tiling_data.HD;
    const int32_t has_gate_lo = tiling_data.has_gate_lo;
    const int32_t has_bias = tiling_data.has_bias;
    const int32_t route_norm = tiling_data.route_norm;
    const float route_scale = tiling_data.route_scale;
    const float norm_eps = tiling_data.norm_eps;
    if ASCEND_IS_AIC {
        mindie_moe_gating_top_k_cube(x_heads, gate_hi, gate_lo, G, S, H, D, E, K, HD, has_gate_lo);
    }
    if ASCEND_IS_AIV {
        mindie_moe_gating_top_k_vec(
            expert_bias, topk_probs, topk_indices, G, S, H, E, K, has_bias, route_norm, route_scale, norm_eps);
    }
}

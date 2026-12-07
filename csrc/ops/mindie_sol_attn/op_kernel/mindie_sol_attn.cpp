// Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
// MindIE is licensed under Mulan PSL v2.
// You can use this software according to the terms and conditions of the Mulan PSL v2.
// You may obtain a copy of Mulan PSL v2 at:
//          http://license.coscl.org.cn/MulanPSL2
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
// EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
// MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
// See the Mulan PSL v2 for more details.

// Common CANN entry using the Ascriptor-generated body for the target SoC.
#if defined(__DAV_C310__)
#include "ascend950/sol_attn_a5_sequential_raw_kv_m128_cube.h"
#include "ascend950/sol_attn_a5_sequential_raw_kv_m128_vec.h"
#else
#include "ascend910b/sol_attn_sequential_raw_kv_m128_kernel_cube.h"
#include "ascend910b/sol_attn_sequential_raw_kv_m128_kernel_vec.h"
#endif

extern "C" __global__ __aicore__ void mindie_sol_attn(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out, GM_ADDR lse, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(data, tiling);
#if defined(__DAV_C310__)
    const int32_t batch_heads = data.B * data.H;
    const int32_t padded_blocks = data.NG * 64;
    if ASCEND_IS_AIC {
        sol_attn_a5_sequential_raw_kv_m128_cube(q, k, v, out, lse, batch_heads, data.T, data.H, data.NT, data.QT,
            data.NG, padded_blocks, data.QT8, data.TL, data.sink_begin, data.sink_end, data.scale, data.log2_scale,
            data.tau, data.inv_tail_len, data.inv_nt, workspace);
    }
    if ASCEND_IS_AIV {
        sol_attn_a5_sequential_raw_kv_m128_vec(q, k, v, out, lse, batch_heads, data.T, data.H, data.NT, data.QT,
            data.NG, padded_blocks, data.QT8, data.TL, data.sink_begin, data.sink_end, data.scale, data.log2_scale,
            data.tau, data.inv_tail_len, data.inv_nt, workspace);
    }
#else
    if ASCEND_IS_AIC {
        sol_attn_sequential_raw_kv_m128_kernel_cube(q, k, v, out, lse, data.B, data.T, data.H, data.NT, data.QT,
            data.NG, data.QT8, data.TL, data.sink_begin, data.sink_end, data.log2_scale, data.tau, data.inv_tail_len,
            data.inv_nt, workspace);
    }
    if ASCEND_IS_AIV {
        sol_attn_sequential_raw_kv_m128_kernel_vec(q, k, v, out, lse, data.B, data.T, data.H, data.NT, data.QT, data.NG,
            data.QT8, data.TL, data.sink_begin, data.sink_end, data.log2_scale, data.tau, data.inv_tail_len,
            data.inv_nt, workspace);
    }
#endif
}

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
#include "local_moe_ffn_bf16_cube.h"
#include "local_moe_ffn_bf16_vec.h"

extern "C" __global__ __aicore__ void local_moe_ffn_bf16(GM_ADDR x_flat, GM_ADDR topk_indices, GM_ADDR topk_probs,
    GM_ADDR w_gate, GM_ADDR w_up, GM_ADDR w_down, GM_ADDR x_shared, GM_ADDR w_sh_fc1, GM_ADDR w_sh_fc2,
    GM_ADDR w_mod_fc1, GM_ADDR w_mod_fc2, GM_ADDR sorted_output, GM_ADDR sh_ws, GM_ADDR bucket_e, GM_ADDR bucket_row,
    GM_ADDR sorted_token_row, GM_ADDR row_to_sorted_pos, GM_ADDR tile_sched, GM_ADDR meta_out, GM_ADDR out_routed,
    GM_ADDR out_shared, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t G = tiling_data.G;
    const int32_t V = tiling_data.V;
    const int32_t G2_tile_m = tiling_data.G2_tile_m;
    const int32_t G4_2tile_m = tiling_data.G4_2tile_m;
    const int32_t G2_hrows = tiling_data.G2_hrows;
    const int32_t H = tiling_data.H;
    const int32_t S = tiling_data.S;
    const int32_t E_per_h = tiling_data.E_per_h;
    const int32_t Eh_pad = tiling_data.Eh_pad;
    const int32_t VH = tiling_data.VH;
    const int32_t E_pad = tiling_data.E_pad;
    const int32_t S_six = tiling_data.S_six;
    const int32_t S_pad_six = tiling_data.S_pad_six;
    const int32_t B_cap = tiling_data.B_cap;
    const int32_t N_cap = tiling_data.N_cap;
    const int32_t T_cap = tiling_data.T_cap;
    const int32_t H_dhead = tiling_data.H_dhead;
    const int32_t R = tiling_data.R;
    const int32_t E = tiling_data.E;
    const int32_t M_sh = tiling_data.M_sh;
    const int32_t M0 = tiling_data.M0;
    const int32_t M1 = tiling_data.M1;
    const int32_t M2 = tiling_data.M2;
    const int32_t M_max = tiling_data.M_max;
    const int32_t SH_WS_SLOTS = tiling_data.SH_WS_SLOTS;
    const int32_t has_mod = tiling_data.has_mod;
    if ASCEND_IS_AIC {
        local_moe_ffn_bf16_cube(x_flat, topk_indices, topk_probs, w_gate, w_up, w_down, x_shared, w_sh_fc1, w_sh_fc2,
            w_mod_fc1, w_mod_fc2, sorted_output, sh_ws, bucket_e, bucket_row, sorted_token_row, row_to_sorted_pos,
            tile_sched, meta_out, out_routed, out_shared, G, V, G2_tile_m, G4_2tile_m, G2_hrows, H, S, E_per_h, Eh_pad,
            VH, E_pad, S_six, S_pad_six, B_cap, N_cap, T_cap, H_dhead, R, E, M_sh, M0, M1, M2, M_max, SH_WS_SLOTS,
            has_mod, workspace);
    }
    if ASCEND_IS_AIV {
        local_moe_ffn_bf16_vec(x_flat, topk_indices, topk_probs, w_gate, w_up, w_down, x_shared, w_sh_fc1, w_sh_fc2,
            w_mod_fc1, w_mod_fc2, sorted_output, sh_ws, bucket_e, bucket_row, sorted_token_row, row_to_sorted_pos,
            tile_sched, meta_out, out_routed, out_shared, G, V, G2_tile_m, G4_2tile_m, G2_hrows, H, S, E_per_h, Eh_pad,
            VH, E_pad, S_six, S_pad_six, B_cap, N_cap, T_cap, H_dhead, R, E, M_sh, M0, M1, M2, M_max, SH_WS_SLOTS,
            has_mod, workspace);
    }
}

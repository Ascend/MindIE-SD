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
#include "local_moe_ffn_w4a4_d512_cube.h"
#include "local_moe_ffn_w4a4_d512_vec.h"

extern "C" __global__ __aicore__ void local_moe_ffn_w4a4_d512(GM_ADDR x_flat, GM_ADDR topk_indices, GM_ADDR topk_probs,
    GM_ADDR w_gate_q, GM_ADDR w_gate_s, GM_ADDR w_up_q, GM_ADDR w_up_s, GM_ADDR w_down_q, GM_ADDR w_down_s,
    GM_ADDR x_shared, GM_ADDR w_sh_fc1_q, GM_ADDR w_sh_fc1_s, GM_ADDR w_sh_fc2_q, GM_ADDR w_sh_fc2_s,
    GM_ADDR w_mod_fc1_q, GM_ADDR w_mod_fc1_s, GM_ADDR w_mod_fc2_q, GM_ADDR w_mod_fc2_s, GM_ADDR sorted_output,
    GM_ADDR sh_h_ws, GM_ADDR sh_scale_ws, GM_ADDR x_shared_q, GM_ADDR x_shared_scale, GM_ADDR sorted_token_row,
    GM_ADDR row_to_sorted_pos, GM_ADDR tile_sched, GM_ADDR meta_out, GM_ADDR out_routed, GM_ADDR out_shared,
    GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(tiling_data, tiling);
    const int32_t G = tiling_data.G;
    const int32_t V = tiling_data.V;
    const int32_t G2_tile_m = tiling_data.G2_tile_m;
    const int32_t G2_hrows = tiling_data.G2_hrows;
    const int32_t H = tiling_data.H;
    const int32_t S = tiling_data.S;
    const int32_t E_per_h = tiling_data.E_per_h;
    const int32_t Eh_pad = tiling_data.Eh_pad;
    const int32_t VH = tiling_data.VH;
    const int32_t E_pad = tiling_data.E_pad;
    const int32_t S_topk = tiling_data.S_topk;
    const int32_t S_pad_topk = tiling_data.S_pad_topk;
    const int32_t N_cap = tiling_data.N_cap;
    const int32_t T_cap = tiling_data.T_cap;
    const int32_t H_dhead = tiling_data.H_dhead;
    const int32_t R = tiling_data.R;
    const int32_t E = tiling_data.E;
    const int32_t M_sh = tiling_data.M_sh;
    const int32_t M_sh_buf = tiling_data.M_sh_buf;
    const int32_t M0 = tiling_data.M0;
    const int32_t M1 = tiling_data.M1;
    const int32_t M2 = tiling_data.M2;
    const int32_t M_max = tiling_data.M_max;
    const int32_t SH_H_SLOTS = tiling_data.SH_H_SLOTS;
    const int32_t SH_M_SLOTS = tiling_data.SH_M_SLOTS;
    const int32_t has_mod = tiling_data.has_mod;
    const int32_t sh_predrain_waves = tiling_data.sh_predrain_waves;
    if ASCEND_IS_AIC {
        local_moe_ffn_w4a4_cube(x_flat, topk_indices, topk_probs, w_gate_q, w_gate_s, w_up_q, w_up_s, w_down_q,
            w_down_s, x_shared, w_sh_fc1_q, w_sh_fc1_s, w_sh_fc2_q, w_sh_fc2_s, w_mod_fc1_q, w_mod_fc1_s, w_mod_fc2_q,
            w_mod_fc2_s, sorted_output, sh_h_ws, sh_scale_ws, x_shared_q, x_shared_scale, sorted_token_row,
            row_to_sorted_pos, tile_sched, meta_out, out_routed, out_shared, G, V, G2_tile_m, G2_hrows, H, S, E_per_h,
            Eh_pad, VH, E_pad, S_topk, S_pad_topk, N_cap, T_cap, H_dhead, R, E, M_sh, M_sh_buf, M0, M1, M2, M_max,
            SH_H_SLOTS, SH_M_SLOTS, has_mod, sh_predrain_waves, workspace);
    }
    if ASCEND_IS_AIV {
        local_moe_ffn_w4a4_vec(x_flat, topk_indices, topk_probs, w_gate_q, w_gate_s, w_up_q, w_up_s, w_down_q, w_down_s,
            x_shared, w_sh_fc1_q, w_sh_fc1_s, w_sh_fc2_q, w_sh_fc2_s, w_mod_fc1_q, w_mod_fc1_s, w_mod_fc2_q,
            w_mod_fc2_s, sorted_output, sh_h_ws, sh_scale_ws, x_shared_q, x_shared_scale, sorted_token_row,
            row_to_sorted_pos, tile_sched, meta_out, out_routed, out_shared, G, V, G2_tile_m, G2_hrows, H, S, E_per_h,
            Eh_pad, VH, E_pad, S_topk, S_pad_topk, N_cap, T_cap, H_dhead, R, E, M_sh, M_sh_buf, M0, M1, M2, M_max,
            SH_H_SLOTS, SH_M_SLOTS, has_mod, sh_predrain_waves, workspace);
    }
}

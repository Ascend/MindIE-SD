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
#include "tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void local_moe_ffn_w4a4_cube(GM_ADDR x_flat_, GM_ADDR topk_indices_, GM_ADDR topk_probs_,
    GM_ADDR w_gate_q_, GM_ADDR w_gate_s_, GM_ADDR w_up_q_, GM_ADDR w_up_s_, GM_ADDR w_down_q_, GM_ADDR w_down_s_,
    GM_ADDR x_shared_, GM_ADDR w_sh_fc1_q_, GM_ADDR w_sh_fc1_s_, GM_ADDR w_sh_fc2_q_, GM_ADDR w_sh_fc2_s_,
    GM_ADDR w_mod_fc1_q_, GM_ADDR w_mod_fc1_s_, GM_ADDR w_mod_fc2_q_, GM_ADDR w_mod_fc2_s_, GM_ADDR sorted_output_,
    GM_ADDR sh_h_ws_, GM_ADDR sh_scale_ws_, GM_ADDR x_shared_q_, GM_ADDR x_shared_scale_, GM_ADDR sorted_token_row_,
    GM_ADDR row_to_sorted_pos_, GM_ADDR tile_sched_, GM_ADDR meta_out_, GM_ADDR out_routed_, GM_ADDR out_shared_,
    int32_t G, int32_t V, int32_t G2_tile_m, int32_t G2_hrows, int32_t H, int32_t S, int32_t E_per_h, int32_t Eh_pad,
    int32_t VH, int32_t E_pad, int32_t S_topk, int32_t S_pad_topk, int32_t N_cap, int32_t T_cap, int32_t H_dhead,
    int32_t R, int32_t E, int32_t M_sh, int32_t M_sh_buf, int32_t M0, int32_t M1, int32_t M2, int32_t M_max,
    int32_t SH_H_SLOTS, int32_t SH_M_SLOTS, int32_t has_mod, int32_t sh_predrain_waves, GM_ADDR workspace) {
    GMTensor<bfloat16_t> x_flat((__gm__ bfloat16_t *)x_flat_);
    GMTensor<int32_t> topk_indices((__gm__ int32_t *)topk_indices_);
    GMTensor<float> topk_probs((__gm__ float *)topk_probs_);
    GMTensor<uint8_t> w_gate_q((__gm__ uint8_t *)w_gate_q_);
    GMTensor<uint8_t> w_gate_s((__gm__ uint8_t *)w_gate_s_);
    GMTensor<uint8_t> w_up_q((__gm__ uint8_t *)w_up_q_);
    GMTensor<uint8_t> w_up_s((__gm__ uint8_t *)w_up_s_);
    GMTensor<uint8_t> w_down_q((__gm__ uint8_t *)w_down_q_);
    GMTensor<uint8_t> w_down_s((__gm__ uint8_t *)w_down_s_);
    GMTensor<bfloat16_t> x_shared((__gm__ bfloat16_t *)x_shared_);
    GMTensor<uint8_t> w_sh_fc1_q((__gm__ uint8_t *)w_sh_fc1_q_);
    GMTensor<uint8_t> w_sh_fc1_s((__gm__ uint8_t *)w_sh_fc1_s_);
    GMTensor<uint8_t> w_sh_fc2_q((__gm__ uint8_t *)w_sh_fc2_q_);
    GMTensor<uint8_t> w_sh_fc2_s((__gm__ uint8_t *)w_sh_fc2_s_);
    GMTensor<uint8_t> w_mod_fc1_q((__gm__ uint8_t *)w_mod_fc1_q_);
    GMTensor<uint8_t> w_mod_fc1_s((__gm__ uint8_t *)w_mod_fc1_s_);
    GMTensor<uint8_t> w_mod_fc2_q((__gm__ uint8_t *)w_mod_fc2_q_);
    GMTensor<uint8_t> w_mod_fc2_s((__gm__ uint8_t *)w_mod_fc2_s_);
    GMTensor<bfloat16_t> sorted_output((__gm__ bfloat16_t *)sorted_output_);
    GMTensor<uint8_t> sh_h_ws((__gm__ uint8_t *)sh_h_ws_);
    GMTensor<uint8_t> sh_scale_ws((__gm__ uint8_t *)sh_scale_ws_);
    GMTensor<uint8_t> x_shared_q((__gm__ uint8_t *)x_shared_q_);
    GMTensor<uint8_t> x_shared_scale((__gm__ uint8_t *)x_shared_scale_);
    GMTensor<int32_t> sorted_token_row((__gm__ int32_t *)sorted_token_row_);
    GMTensor<int32_t> row_to_sorted_pos((__gm__ int32_t *)row_to_sorted_pos_);
    GMTensor<int32_t> tile_sched((__gm__ int32_t *)tile_sched_);
    GMTensor<int32_t> meta_out((__gm__ int32_t *)meta_out_);
    GMTensor<bfloat16_t> out_routed((__gm__ bfloat16_t *)out_routed_);
    GMTensor<bfloat16_t> out_shared((__gm__ bfloat16_t *)out_shared_);
    const int32_t gid = GetCubeIdx();
    const Buff<uint8_t, Position::L1, 2> sh_l1_a0((uint64_t)(0), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> sh_l1_a1((uint64_t)(32768), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> sh_l1_as0((uint64_t)(65536), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> sh_l1_as1((uint64_t)(69632), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> sh_l1_w0((uint64_t)(73728), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> sh_l1_w1((uint64_t)(106496), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> sh_l1_ws0((uint64_t)(139264), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> sh_l1_ws1((uint64_t)(143360), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> l1_w1((uint64_t)(147456), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> l1_w1s((uint64_t)(180224), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> l1_w2((uint64_t)(184320), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> l1_w2s((uint64_t)(217088), (uint64_t)(262144));
    const Tensor<uint8_t, Position::L1> l1_x0((uint64_t)(221184));
    const Tensor<uint8_t, Position::L1> l1_xs0((uint64_t)(253952));
    const Tensor<uint8_t, Position::L1> l1_x1((uint64_t)(483328));
    const Tensor<uint8_t, Position::L1> l1_xs1((uint64_t)(516096));
    const Tensor<uint8_t, Position::L0A> l0a_x0_raw((uint64_t)(0));
    const Tensor<uint8_t, Position::L0A> l0a_x1_raw((uint64_t)(16384));
    const Buff<uint8_t, Position::L0A, 2> l0a_dyn_raw((uint64_t)(32768), (uint64_t)(16384));
    const Buff<uint8_t, Position::L0B, 2> l0b_w1_raw((uint64_t)(0), (uint64_t)(16384));
    const Buff<uint8_t, Position::L0B, 2> l0b_w2_raw((uint64_t)(32768), (uint64_t)(16384));
    const Tensor<float, Position::L0C> l0c0((uint64_t)(0));
    const Tensor<float, Position::L0C> l0c1((uint64_t)(65536));
    const Tensor<float, Position::L0C> l0c2((uint64_t)(131072));
    const Tensor<float, Position::L0C> l0c3((uint64_t)(196608));
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_g((uint64_t)(512), (uint64_t)(32768));
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_u((uint64_t)(66048), (uint64_t)(32768));
    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x0_lo_fp4 = l0a_x0_raw.as<fp4x2_e2m1_t>();
    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x0_hi_fp4 = l0a_x1_raw.as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L0A> slot = l0a_dyn_raw.slot[0];
    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_d0_fp4 = l0a_dyn_raw.slot[0].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L0A> slot_1 = l0a_dyn_raw.slot[1];
    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_d1_fp4 = l0a_dyn_raw.slot[1].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L0B> slot_2 = l0b_w1_raw.slot[0];
    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_w1_fp4_0 = l0b_w1_raw.slot[0].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L0B> slot_3 = l0b_w1_raw.slot[1];
    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_w1_fp4_1 = l0b_w1_raw.slot[1].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L0B> slot_4 = l0b_w2_raw.slot[0];
    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_w2_fp4_0 = l0b_w2_raw.slot[0].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L0B> slot_5 = l0b_w2_raw.slot[1];
    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_w2_fp4_1 = l0b_w2_raw.slot[1].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> view = l1_x0;
    const Tensor<fp4x2_e2m1_t, Position::L1> l1_x0_lo = l1_x0.as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> view_1 = l1_x0[16384];
    const Tensor<fp4x2_e2m1_t, Position::L1> l1_x0_hi = l1_x0.as<fp4x2_e2m1_t>()[16384];
    const Tensor<uint8_t, Position::L1> view_2 = l1_x1;
    const Tensor<fp4x2_e2m1_t, Position::L1> l1_x1_lo = l1_x1.as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> view_3 = l1_x1[16384];
    const Tensor<fp4x2_e2m1_t, Position::L1> l1_x1_hi = l1_x1.as<fp4x2_e2m1_t>()[16384];
    const Tensor<uint8_t, Position::L1> slot_6 = l1_w1.slot[0];
    const Tensor<uint8_t, Position::L1> view_4 = l1_w1.slot[0];
    const Tensor<fp4x2_e2m1_t, Position::L1> l1_w1_0_lo = l1_w1.slot[0].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> slot_7 = l1_w1.slot[0];
    const Tensor<uint8_t, Position::L1> view_5 = l1_w1.slot[0][16384];
    const Tensor<fp4x2_e2m1_t, Position::L1> l1_w1_0_hi = l1_w1.slot[0].as<fp4x2_e2m1_t>()[16384];
    const Tensor<uint8_t, Position::L1> slot_8 = l1_w1.slot[1];
    const Tensor<uint8_t, Position::L1> view_6 = l1_w1.slot[1];
    const Tensor<fp4x2_e2m1_t, Position::L1> l1_w1_1_lo = l1_w1.slot[1].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> slot_9 = l1_w1.slot[1];
    const Tensor<uint8_t, Position::L1> view_7 = l1_w1.slot[1][16384];
    const Tensor<fp4x2_e2m1_t, Position::L1> l1_w1_1_hi = l1_w1.slot[1].as<fp4x2_e2m1_t>()[16384];
    const Tensor<uint8_t, Position::L1> slot_10 = l1_w2.slot[0];
    const Tensor<uint8_t, Position::L1> view_8 = l1_w2.slot[0];
    const Tensor<fp4x2_e2m1_t, Position::L1> l1_w2_lo_0 = l1_w2.slot[0].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> slot_11 = l1_w2.slot[0];
    const Tensor<uint8_t, Position::L1> view_9 = l1_w2.slot[0][16384];
    const Tensor<fp4x2_e2m1_t, Position::L1> l1_w2_hi_0 = l1_w2.slot[0].as<fp4x2_e2m1_t>()[16384];
    const Tensor<uint8_t, Position::L1> slot_12 = l1_w2.slot[1];
    const Tensor<uint8_t, Position::L1> view_10 = l1_w2.slot[1];
    const Tensor<fp4x2_e2m1_t, Position::L1> l1_w2_lo_1 = l1_w2.slot[1].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> slot_13 = l1_w2.slot[1];
    const Tensor<uint8_t, Position::L1> view_11 = l1_w2.slot[1][16384];
    const Tensor<fp4x2_e2m1_t, Position::L1> l1_w2_hi_1 = l1_w2.slot[1].as<fp4x2_e2m1_t>()[16384];
    const Tensor<uint8_t, Position::L1> slot_14 = sh_l1_a0.slot[0];
    const Tensor<uint8_t, Position::L1> view_12 = sh_l1_a0.slot[0];
    const Tensor<fp4x2_e2m1_t, Position::L1> h0_lo_0 = sh_l1_a0.slot[0].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> slot_15 = sh_l1_a0.slot[0];
    const Tensor<uint8_t, Position::L1> view_13 = sh_l1_a0.slot[0][16384];
    const Tensor<fp4x2_e2m1_t, Position::L1> h0_hi_0 = sh_l1_a0.slot[0].as<fp4x2_e2m1_t>()[16384];
    const Tensor<uint8_t, Position::L1> slot_16 = sh_l1_a0.slot[1];
    const Tensor<uint8_t, Position::L1> view_14 = sh_l1_a0.slot[1];
    const Tensor<fp4x2_e2m1_t, Position::L1> h0_lo_1 = sh_l1_a0.slot[1].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> slot_17 = sh_l1_a0.slot[1];
    const Tensor<uint8_t, Position::L1> view_15 = sh_l1_a0.slot[1][16384];
    const Tensor<fp4x2_e2m1_t, Position::L1> h0_hi_1 = sh_l1_a0.slot[1].as<fp4x2_e2m1_t>()[16384];
    const Tensor<uint8_t, Position::L1> slot_18 = sh_l1_w0.slot[0];
    const Tensor<uint8_t, Position::L1> view_16 = sh_l1_w0.slot[0];
    const Tensor<fp4x2_e2m1_t, Position::L1> h0_lo_2 = sh_l1_w0.slot[0].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> slot_19 = sh_l1_w0.slot[0];
    const Tensor<uint8_t, Position::L1> view_17 = sh_l1_w0.slot[0][16384];
    const Tensor<fp4x2_e2m1_t, Position::L1> h0_hi_2 = sh_l1_w0.slot[0].as<fp4x2_e2m1_t>()[16384];
    const Tensor<uint8_t, Position::L1> slot_20 = sh_l1_w0.slot[1];
    const Tensor<uint8_t, Position::L1> view_18 = sh_l1_w0.slot[1];
    const Tensor<fp4x2_e2m1_t, Position::L1> h0_lo_3 = sh_l1_w0.slot[1].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> slot_21 = sh_l1_w0.slot[1];
    const Tensor<uint8_t, Position::L1> view_19 = sh_l1_w0.slot[1][16384];
    const Tensor<fp4x2_e2m1_t, Position::L1> h0_hi_3 = sh_l1_w0.slot[1].as<fp4x2_e2m1_t>()[16384];
    const Tensor<uint8_t, Position::L1> slot_22 = sh_l1_a1.slot[0];
    const Tensor<uint8_t, Position::L1> view_20 = sh_l1_a1.slot[0];
    const Tensor<fp4x2_e2m1_t, Position::L1> h1_lo_0 = sh_l1_a1.slot[0].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> slot_23 = sh_l1_a1.slot[0];
    const Tensor<uint8_t, Position::L1> view_21 = sh_l1_a1.slot[0][16384];
    const Tensor<fp4x2_e2m1_t, Position::L1> h1_hi_0 = sh_l1_a1.slot[0].as<fp4x2_e2m1_t>()[16384];
    const Tensor<uint8_t, Position::L1> slot_24 = sh_l1_a1.slot[1];
    const Tensor<uint8_t, Position::L1> view_22 = sh_l1_a1.slot[1];
    const Tensor<fp4x2_e2m1_t, Position::L1> h1_lo_1 = sh_l1_a1.slot[1].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> slot_25 = sh_l1_a1.slot[1];
    const Tensor<uint8_t, Position::L1> view_23 = sh_l1_a1.slot[1][16384];
    const Tensor<fp4x2_e2m1_t, Position::L1> h1_hi_1 = sh_l1_a1.slot[1].as<fp4x2_e2m1_t>()[16384];
    const Tensor<uint8_t, Position::L1> slot_26 = sh_l1_w1.slot[0];
    const Tensor<uint8_t, Position::L1> view_24 = sh_l1_w1.slot[0];
    const Tensor<fp4x2_e2m1_t, Position::L1> h1_lo_2 = sh_l1_w1.slot[0].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> slot_27 = sh_l1_w1.slot[0];
    const Tensor<uint8_t, Position::L1> view_25 = sh_l1_w1.slot[0][16384];
    const Tensor<fp4x2_e2m1_t, Position::L1> h1_hi_2 = sh_l1_w1.slot[0].as<fp4x2_e2m1_t>()[16384];
    const Tensor<uint8_t, Position::L1> slot_28 = sh_l1_w1.slot[1];
    const Tensor<uint8_t, Position::L1> view_26 = sh_l1_w1.slot[1];
    const Tensor<fp4x2_e2m1_t, Position::L1> h1_lo_3 = sh_l1_w1.slot[1].as<fp4x2_e2m1_t>();
    const Tensor<uint8_t, Position::L1> slot_29 = sh_l1_w1.slot[1];
    const Tensor<uint8_t, Position::L1> view_27 = sh_l1_w1.slot[1][16384];
    const Tensor<fp4x2_e2m1_t, Position::L1> h1_hi_3 = sh_l1_w1.slot[1].as<fp4x2_e2m1_t>()[16384];
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 3> ev_x_ready;
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 6> ev_x_valid;
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 2> ev_w1_g_ready;
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 3> ev_w1_g_valid;
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 4> ev_w1_u_ready;
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 4> ev_w1_u_valid;
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 6> ev_w2_ready;
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 5> ev_w2_valid;
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 5> ev_hl1_ready;
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 0> ev_hl1_valid;
    DEvent<PIPE_MTE2, PIPE_MTE1, 0, 0, 1> ev_hw2_ready;
    DEvent<PIPE_MTE1, PIPE_MTE2, 2, 1, 2> ev_hw2_valid;
    SEvent<PIPE_MTE1, PIPE_M, 0, 5> ev_l0ax_ready;
    SEvent<PIPE_M, PIPE_MTE1, 1, 2> ev_l0ax_valid;
    SEvent<PIPE_MTE1, PIPE_M, 0, 0> ev_l0ah0_ready;
    SEvent<PIPE_M, PIPE_MTE1, 1, 0> ev_l0ah0_valid;
    SEvent<PIPE_MTE1, PIPE_M, 0, 1> ev_l0ah1_ready;
    SEvent<PIPE_M, PIPE_MTE1, 1, 1> ev_l0ah1_valid;
    SEvent<PIPE_MTE1, PIPE_M, 0, 2> ev_l0b0_ready;
    SEvent<PIPE_M, PIPE_MTE1, 1, 3> ev_l0b0_valid;
    SEvent<PIPE_MTE1, PIPE_M, 0, 6> ev_l0b3_ready;
    SEvent<PIPE_M, PIPE_MTE1, 1, 6> ev_l0b3_valid;
    SEvent<PIPE_MTE1, PIPE_M, 0, 3> ev_l0b1_ready;
    SEvent<PIPE_M, PIPE_MTE1, 1, 4> ev_l0b1_valid;
    SEvent<PIPE_MTE1, PIPE_M, 0, 4> ev_l0b2_ready;
    SEvent<PIPE_M, PIPE_MTE1, 1, 5> ev_l0b2_valid;
    SEvent<PIPE_M, PIPE_FIX, 0, 0> ev_c0_ready;
    SEvent<PIPE_FIX, PIPE_M, 1, 0> ev_c0_valid;
    SEvent<PIPE_M, PIPE_FIX, 0, 1> ev_c1_ready;
    SEvent<PIPE_FIX, PIPE_M, 1, 1> ev_c1_valid;
    SEvent<PIPE_M, PIPE_FIX, 0, 2> ev_c2_ready;
    SEvent<PIPE_FIX, PIPE_M, 1, 2> ev_c2_valid;
    SEvent<PIPE_M, PIPE_FIX, 0, 3> ev_c3_ready;
    SEvent<PIPE_FIX, PIPE_M, 1, 3> ev_c3_valid;
    const int32_t mul_1 = G2_tile_m * 256;
    const GMTensor<uint8_t> x_ws((__gm__ uint8_t *)(workspace + (0)));
    const int32_t mul_2 = G2_tile_m * 16;
    const GMTensor<uint8_t> x_scale_ws((__gm__ uint8_t *)(workspace + (mul_1)));
    const int32_t add_932 = (mul_1 + mul_2) + (R * 288);
    const int32_t mul_4 = G2_hrows * 256;
    const GMTensor<uint8_t> h_ws((__gm__ uint8_t *)(workspace + (add_932)));
    const GMTensor<uint8_t> h_scale_ws((__gm__ uint8_t *)(workspace + (add_932 + mul_4)));
    CUBE_READY<PIPE_MTE2>(0);
    CUBE_READY<PIPE_MTE2>(0);
    // sync.mutex cv id=1: the producer side; its 2 tokens are drained before the return
    CUBE_READY<PIPE_MTE2>(2);
    CUBE_READY<PIPE_MTE2>(2);
    CUBE_READY<PIPE_MTE2>(2);
    CUBE_READY<PIPE_MTE2>(2);
    const int32_t idiv_49 = M0 / 128;
    const int32_t idiv_50 = M0 % 128;
    const bool idiv_51 = idiv_50 != 0;
    const bool idiv_52 = M0 < 0;
    const bool idiv_54 = idiv_52 == false;
    const bool idiv_55 = idiv_51 && idiv_54;
    const int32_t idiv_56 = (idiv_55) ? (1) : (0);
    const int32_t t0_sh = idiv_49 + idiv_56;
    const int32_t idiv_57 = M1 / 128;
    const int32_t idiv_58 = M1 % 128;
    const bool idiv_59 = idiv_58 != 0;
    const bool idiv_60 = M1 < 0;
    const bool idiv_62 = idiv_60 == false;
    const bool idiv_63 = idiv_59 && idiv_62;
    const int32_t idiv_64 = (idiv_63) ? (1) : (0);
    const int32_t t1_sh = idiv_57 + idiv_64;
    const int32_t idiv_65 = M2 / 128;
    const int32_t idiv_66 = M2 % 128;
    const bool idiv_67 = idiv_66 != 0;
    const bool idiv_68 = M2 < 0;
    const bool idiv_70 = idiv_68 == false;
    const bool idiv_71 = idiv_67 && idiv_70;
    const int32_t idiv_72 = (idiv_71) ? (1) : (0);
    const int32_t t2_sh = idiv_65 + idiv_72;
    const int32_t total_sh_tiles = (t0_sh + t1_sh) + t2_sh;
    const int32_t rgid = (G - 1) - gid;
    const int32_t rem_sh_tiles = Max(0, total_sh_tiles - rgid);
    const int32_t idiv_73 = rem_sh_tiles / G;
    const int32_t idiv_74 = rem_sh_tiles % G;
    const bool idiv_75 = idiv_74 != 0;
    const bool idiv_76 = rem_sh_tiles < 0;
    const bool idiv_77 = G < 0;
    const bool idiv_78 = idiv_76 == idiv_77;
    const bool idiv_79 = idiv_75 && idiv_78;
    const int32_t idiv_80 = (idiv_79) ? (1) : (0);
    const int32_t my_sh_tiles = idiv_73 + idiv_80;
    const int32_t odd_sh = my_sh_tiles & 1;
    const int32_t idiv_81 = my_sh_tiles / 2;
    const int32_t idiv_82 = my_sh_tiles % 2;
    const bool idiv_83 = idiv_82 != 0;
    const bool idiv_84 = my_sh_tiles < 0;
    const bool idiv_86 = idiv_84 == false;
    const bool idiv_87 = idiv_83 && idiv_86;
    const int32_t idiv_88 = (idiv_87) ? (1) : (0);
    const int32_t n_sh_waves = idiv_81 + idiv_88;
    const bool cmp = has_mod != 0;
    int32_t n_sh_stripes_state = 0;
    if (cmp) {
        n_sh_stripes_state = 32;
    } else {
        n_sh_stripes_state = 16;
    }
    const int32_t n_sh_stripes = (int32_t)(n_sh_stripes_state);
    const int32_t n_sh_pairs = n_sh_stripes / 2;
    const int32_t n_sh_h_chunks = n_sh_stripes / 4;
    if (my_sh_tiles > 0) {
        int32_t gu_beat_0a_7_state = 0;
        int32_t hw2_0a_10_state = 0;
        for (int32_t w_sh = 0; w_sh < n_sh_waves; w_sh += 1) {
            const int32_t gu_beat_0a_carry = (int32_t)(gu_beat_0a_7_state);
            const int32_t hw2_0a_carry = (int32_t)(hw2_0a_10_state);
            WAIT_VEC<PIPE_S>(8);
            const bool cmp_2 = odd_sh != 0;
            int32_t has_m1_4_state = 0;
            int32_t m0_idx_4_state = 0;
            int32_t m1_idx_3_state = 0;
            if (cmp_2) {
                const bool cmp_3 = w_sh == 0;
                int32_t has_m1_2_state = 0;
                int32_t m0_idx_2_state = 0;
                int32_t m1_idx_1_state = 0;
                if (cmp_3) {
                    const int32_t m0_idx = my_sh_tiles - 1;
                    has_m1_2_state = 0;
                    m0_idx_2_state = m0_idx;
                    m1_idx_1_state = my_sh_tiles;
                } else {
                    const int32_t m0_idx_1 = (w_sh - 1) * 2;
                    const int32_t m1_idx = m0_idx_1 + 1;
                    has_m1_2_state = 1;
                    m0_idx_2_state = m0_idx_1;
                    m1_idx_1_state = m1_idx;
                }
                const int32_t has_m1_2 = (int32_t)(has_m1_2_state);
                const int32_t m0_idx_2 = (int32_t)(m0_idx_2_state);
                const int32_t m1_idx_1 = (int32_t)(m1_idx_1_state);
                has_m1_4_state = has_m1_2;
                m0_idx_4_state = m0_idx_2;
                m1_idx_3_state = m1_idx_1;
            } else {
                const int32_t m0_idx_3 = w_sh * 2;
                const int32_t m1_idx_2 = m0_idx_3 + 1;
                has_m1_4_state = 1;
                m0_idx_4_state = m0_idx_3;
                m1_idx_3_state = m1_idx_2;
            }
            const int32_t has_m1_4 = (int32_t)(has_m1_4_state);
            const int32_t m0_idx_4 = (int32_t)(m0_idx_4_state);
            const int32_t m1_idx_3 = (int32_t)(m1_idx_3_state);
            const int32_t sub_4 = (G - 1) - gid;
            const int32_t sh_tid = sub_4 + (m0_idx_4 * G);
            const bool cmp_4 = sh_tid < t0_sh;
            int32_t mod_id_4_state = 0;
            int32_t row_start_4_state = 0;
            int32_t vm_4_state = 0;
            if (cmp_4) {
                const int32_t row_start = sh_tid * 128;
                const int32_t vm = Min(128, M0 - row_start);
                mod_id_4_state = 0;
                row_start_4_state = row_start;
                vm_4_state = vm;
            } else {
                const bool cmp_5 = sh_tid < (t0_sh + t1_sh);
                int32_t mod_id_3_state = 0;
                int32_t row_start_3_state = 0;
                int32_t vm_3_state = 0;
                if (cmp_5) {
                    const int32_t local_t = sh_tid - t0_sh;
                    const int32_t row_start_1 = M0 + (local_t * 128);
                    const int32_t vm_1 = Min(128, (M0 + M1) - row_start_1);
                    mod_id_3_state = 1;
                    row_start_3_state = row_start_1;
                    vm_3_state = vm_1;
                } else {
                    const int32_t local_t_1 = (sh_tid - t0_sh) - t1_sh;
                    const int32_t add_3 = M0 + M1;
                    const int32_t row_start_2 = add_3 + (local_t_1 * 128);
                    const int32_t vm_2 = Min(128, (add_3 + M2) - row_start_2);
                    mod_id_3_state = 2;
                    row_start_3_state = row_start_2;
                    vm_3_state = vm_2;
                }
                const int32_t mod_id_3 = (int32_t)(mod_id_3_state);
                const int32_t row_start_3 = (int32_t)(row_start_3_state);
                const int32_t vm_3 = (int32_t)(vm_3_state);
                mod_id_4_state = mod_id_3;
                row_start_4_state = row_start_3;
                vm_4_state = vm_3;
            }
            const int32_t mod_id_4 = (int32_t)(mod_id_4_state);
            const int32_t row_start_4 = (int32_t)(row_start_4_state);
            const int32_t vm_4 = (int32_t)(vm_4_state);
            const bool cmp_6 = has_m1_4 != 0;
            int32_t can_pair_5_state = 0;
            int32_t mod_id1_1_state = 0;
            int32_t row_start1_1_state = 0;
            int32_t vm_sh1_1_state = 0;
            if (cmp_6) {
                const int32_t sh_tid_1 = sub_4 + (m1_idx_3 * G);
                const bool cmp_7 = sh_tid_1 < t0_sh;
                int32_t mod_id_9_state = 0;
                int32_t row_start_9_state = 0;
                int32_t vm_9_state = 0;
                if (cmp_7) {
                    const int32_t row_start_5 = sh_tid_1 * 128;
                    const int32_t vm_5 = Min(128, M0 - row_start_5);
                    mod_id_9_state = 0;
                    row_start_9_state = row_start_5;
                    vm_9_state = vm_5;
                } else {
                    const bool cmp_8 = sh_tid_1 < (t0_sh + t1_sh);
                    int32_t mod_id_8_state = 0;
                    int32_t row_start_8_state = 0;
                    int32_t vm_8_state = 0;
                    if (cmp_8) {
                        const int32_t local_t_2 = sh_tid_1 - t0_sh;
                        const int32_t row_start_6 = M0 + (local_t_2 * 128);
                        const int32_t vm_6 = Min(128, (M0 + M1) - row_start_6);
                        mod_id_8_state = 1;
                        row_start_8_state = row_start_6;
                        vm_8_state = vm_6;
                    } else {
                        const int32_t local_t_3 = (sh_tid_1 - t0_sh) - t1_sh;
                        const int32_t add_8 = M0 + M1;
                        const int32_t row_start_7 = add_8 + (local_t_3 * 128);
                        const int32_t vm_7 = Min(128, (add_8 + M2) - row_start_7);
                        mod_id_8_state = 2;
                        row_start_8_state = row_start_7;
                        vm_8_state = vm_7;
                    }
                    const int32_t mod_id_8 = (int32_t)(mod_id_8_state);
                    const int32_t row_start_8 = (int32_t)(row_start_8_state);
                    const int32_t vm_8 = (int32_t)(vm_8_state);
                    mod_id_9_state = mod_id_8;
                    row_start_9_state = row_start_8;
                    vm_9_state = vm_8;
                }
                const int32_t mod_id_9 = (int32_t)(mod_id_9_state);
                const int32_t row_start_9 = (int32_t)(row_start_9_state);
                const int32_t vm_9 = (int32_t)(vm_9_state);
                const bool cmp_9 = has_mod == 0;
                int32_t can_pair_4_state = 0;
                if (cmp_9) {
                    can_pair_4_state = 1;
                } else {
                    const bool cmp_10 = mod_id_4 == mod_id_9;
                    int32_t can_pair_3_state = 0;
                    if (cmp_10) {
                        can_pair_3_state = 1;
                    } else {
                        can_pair_3_state = 0;
                    }
                    can_pair_4_state = (int32_t)(can_pair_3_state);
                }
                can_pair_5_state = (int32_t)(can_pair_4_state);
                mod_id1_1_state = mod_id_9;
                row_start1_1_state = row_start_9;
                vm_sh1_1_state = vm_9;
            } else {
                can_pair_5_state = 0;
                mod_id1_1_state = 0;
                row_start1_1_state = 0;
                vm_sh1_1_state = 0;
            }
            const int32_t can_pair_5 = (int32_t)(can_pair_5_state);
            const int32_t mod_id1_1 = (int32_t)(mod_id1_1_state);
            const int32_t row_start1_1 = (int32_t)(row_start1_1_state);
            const int32_t vm_sh1_1 = (int32_t)(vm_sh1_1_state);
            const bool cmp_11 = can_pair_5 != 0;
            int32_t gu_beat_0a_6_state = 0;
            int32_t hw2_0a_9_state = 0;
            if (cmp_11) {
                ev_x_valid.wait();
                const bool cmp_12 = vm_4 < 128;
                if (cmp_12) {
                    set_constant_to_l1(l1_x0, (uint8_t)((uint8_t)(0)), 1024);
                }
                const bool cmp_13 = vm_sh1_1 < 128;
                if (cmp_13) {
                    set_constant_to_l1(l1_x1, (uint8_t)((uint8_t)(0)), 1024);
                }
                bool choice_state = false;
                if (cmp_12) {
                    choice_state = true;
                } else {
                    choice_state = cmp_13;
                }
                const bool choice = (bool)(choice_state);
                if (choice) {
                    PipeBarrier<PIPE_MTE2>();
                }
                const GMTensor<uint8_t> view_76 = x_shared_scale[(row_start_4 * 192)];
                gm_to_l1_mx_scale_nd2nz(l1_x0, view_76, vm_4, 192, 192);
                const GMTensor<uint8_t> view_77 = x_shared_scale[(row_start1_1 * 192)];
                gm_to_l1_mx_scale_nd2nz(l1_x1, view_77, vm_sh1_1, 192, 192);
                ev_x_ready.set();
                ev_x_ready.wait();
                ev_w1_g_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_50 = l1_w1.slot[0];
                const Tensor<uint8_t, Position::L1> slot_51 = l1_w2.slot[0];
                const GMTensor<uint8_t> view_78 = w_sh_fc1_s;
                gm_to_l1_mx_scale_nd2nz(slot_50, view_78, 128, 192, 192);
                const GMTensor<uint8_t> view_79 = w_sh_fc1_s[393216];
                gm_to_l1_mx_scale_nd2nz(slot_51, view_79, 128, 192, 192);
                ev_w1_g_ready.set();
                ev_w1_g_ready.wait();
                ev_w1_g_valid.set();
                ev_hw2_valid.wait();
                if (cmp_12) {
                    const Tensor<uint8_t, Position::L1> slot_52 = sh_l1_a0.get(hw2_0a_carry);
                    set_constant_to_l1(slot_52, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_53 = sh_l1_a0.get(hw2_0a_carry);
                const GMTensor<uint8_t> view_80 = x_shared_q[(row_start_4 * 3072)];
                gm_to_l1_nd2nz(slot_53, view_80, vm_4, 256, 128, 3072);
                if (cmp_13) {
                    const Tensor<uint8_t, Position::L1> slot_54 = sh_l1_a1.get(hw2_0a_carry);
                    set_constant_to_l1(slot_54, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_55 = sh_l1_a1.get(hw2_0a_carry);
                const GMTensor<uint8_t> view_81 = x_shared_q[(row_start1_1 * 3072)];
                gm_to_l1_nd2nz(slot_55, view_81, vm_sh1_1, 256, 128, 3072);
                const Tensor<uint8_t, Position::L1> slot_56 = sh_l1_w0.get(hw2_0a_carry);
                const Tensor<uint8_t, Position::L1> slot_57 = sh_l1_w1.get(hw2_0a_carry);
                const GMTensor<uint8_t> view_82 = w_sh_fc1_q;
                gm_to_l1_nd2nz(slot_56, view_82, 128, 256, 128, 3072);
                const GMTensor<uint8_t> view_83 = w_sh_fc1_q[6291456];
                gm_to_l1_nd2nz(slot_57, view_83, 128, 256, 128, 3072);
                ev_hw2_ready.set();
                const Tensor<uint8_t, Position::L1> slot_58 = sh_l1_a0.get(hw2_0a_carry);
                const Tensor<uint8_t, Position::L1> slot_59 = sh_l1_w0.get(hw2_0a_carry);
                const Tensor<uint8_t, Position::L1> slot_60 = l1_w1.slot[0];
                const Tensor<uint8_t, Position::L1> slot_61 = sh_l1_w1.get(hw2_0a_carry);
                const Tensor<uint8_t, Position::L1> slot_62 = l1_w2.slot[0];
                const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0 = l0a_x0_raw.as<fp4x2_e2m1_t>();
                const Tensor<uint8_t, Position::L0B> slot_63 = l0b_w1_raw.slot[0];
                const Tensor<fp4x2_e2m1_t, Position::L0B> l0b0 = l0b_w1_raw.slot[0].as<fp4x2_e2m1_t>();
                const Tensor<uint8_t, Position::L0B> slot_64 = l0b_w2_raw.slot[0];
                const Tensor<fp4x2_e2m1_t, Position::L0B> l0b1 = l0b_w2_raw.slot[0].as<fp4x2_e2m1_t>();
                ev_hw2_ready.wait();
                ev_l0b0_valid.wait();
                const Tensor<uint8_t, Position::L1> view_84 = sh_l1_w0.get(hw2_0a_carry);
                const Tensor<fp4x2_e2m1_t, Position::L1> view_85 = sh_l1_w0.get(hw2_0a_carry).as<fp4x2_e2m1_t>();
                l1_to_l0_mx<false>(l0b0, view_85, slot_60, 128, 6144, 128, 256);
                ev_l0b0_ready.set();
                ev_l0b1_valid.wait();
                const Tensor<uint8_t, Position::L1> view_86 = sh_l1_w1.get(hw2_0a_carry);
                const Tensor<fp4x2_e2m1_t, Position::L1> view_87 = sh_l1_w1.get(hw2_0a_carry).as<fp4x2_e2m1_t>();
                l1_to_l0_mx<false>(l0b1, view_87, slot_62, 128, 6144, 128, 256);
                ev_l0b1_ready.set();
                ev_l0ah0_valid.wait();
                const Tensor<uint8_t, Position::L1> view_88 = sh_l1_a0.get(hw2_0a_carry);
                const Tensor<fp4x2_e2m1_t, Position::L1> view_89 = sh_l1_a0.get(hw2_0a_carry).as<fp4x2_e2m1_t>();
                l1_to_l0_mx<false>(l0a0, view_89, l1_x0, 128, 6144, 128, 256);
                ev_l0ah0_ready.set();
                const int32_t add_15 = hw2_0a_carry + 1;
                ev_hw2_valid.wait();
                if (cmp_12) {
                    const Tensor<uint8_t, Position::L1> slot_65 = sh_l1_a0.get(add_15);
                    set_constant_to_l1(slot_65, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_66 = sh_l1_a0.get(add_15);
                const GMTensor<uint8_t> view_90 = x_shared_q[((row_start_4 * 3072) + 256)];
                gm_to_l1_nd2nz(slot_66, view_90, vm_4, 256, 128, 3072);
                if (cmp_13) {
                    const Tensor<uint8_t, Position::L1> slot_67 = sh_l1_a1.get(add_15);
                    set_constant_to_l1(slot_67, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_68 = sh_l1_a1.get(add_15);
                const GMTensor<uint8_t> view_91 = x_shared_q[((row_start1_1 * 3072) + 256)];
                gm_to_l1_nd2nz(slot_68, view_91, vm_sh1_1, 256, 128, 3072);
                const Tensor<uint8_t, Position::L1> slot_69 = sh_l1_w0.get(add_15);
                const Tensor<uint8_t, Position::L1> slot_70 = sh_l1_w1.get(add_15);
                const GMTensor<uint8_t> view_92 = w_sh_fc1_q[256];
                gm_to_l1_nd2nz(slot_69, view_92, 128, 256, 128, 3072);
                const GMTensor<uint8_t> view_93 = w_sh_fc1_q[6291712];
                gm_to_l1_nd2nz(slot_70, view_93, 128, 256, 128, 3072);
                ev_hw2_ready.set();
                int32_t gu_beat_0a_2_state = gu_beat_0a_carry;
                int32_t hw2_0a_4_state = hw2_0a_carry;
                for (int32_t s_sh = 0; s_sh < n_sh_stripes; s_sh += 1) {
                    const int32_t gu_beat_0a_carry_1 = (int32_t)(gu_beat_0a_2_state);
                    const int32_t hw2_0a_carry_1 = (int32_t)(hw2_0a_4_state);
                    const int32_t add_18 = s_sh + 1;
                    const bool has_nxt_s_0a = add_18 < n_sh_stripes;
                    ev_w1_g_valid.wait();
                    if (has_nxt_s_0a) {
                        const Tensor<uint8_t, Position::L1> slot_71 = l1_w1.get(add_18);
                        const Tensor<uint8_t, Position::L1> slot_72 = l1_w2.get(add_18);
                        if (add_18 < 16) {
                            const int32_t g_off = add_18 * 128;
                            const int32_t u_off = 2048 + g_off;
                            const GMTensor<uint8_t> view_94 = w_sh_fc1_s[(g_off * 192)];
                            gm_to_l1_mx_scale_nd2nz(slot_71, view_94, 128, 192, 192);
                            const GMTensor<uint8_t> view_95 = w_sh_fc1_s[(u_off * 192)];
                            gm_to_l1_mx_scale_nd2nz(slot_72, view_95, 128, 192, 192);
                        } else {
                            const int32_t sub_23 = s_sh + -15;
                            const int32_t g_off_1 = sub_23 * 128;
                            const int32_t u_off_1 = 2048 + g_off_1;
                            const GMTensor<uint8_t> view_96 = w_mod_fc1_s[((mod_id_4 * 786432) + (g_off_1 * 192))];
                            gm_to_l1_mx_scale_nd2nz(slot_71, view_96, 128, 192, 192);
                            const GMTensor<uint8_t> view_97 = w_mod_fc1_s[((mod_id_4 * 786432) + (u_off_1 * 192))];
                            gm_to_l1_mx_scale_nd2nz(slot_72, view_97, 128, 192, 192);
                        }
                    }
                    const Tensor<uint8_t, Position::L1> slot_73 = sh_l1_a0.get(hw2_0a_carry_1);
                    const Tensor<uint8_t, Position::L1> slot_74 = sh_l1_a1.get(hw2_0a_carry_1);
                    const Tensor<uint8_t, Position::L1> slot_75 = sh_l1_w0.get(hw2_0a_carry_1);
                    const Tensor<uint8_t, Position::L1> slot_76 = l1_w1.get(s_sh);
                    const Tensor<uint8_t, Position::L1> slot_77 = sh_l1_w1.get(hw2_0a_carry_1);
                    const Tensor<uint8_t, Position::L1> slot_78 = l1_w2.get(s_sh);
                    const int32_t add_26 = hw2_0a_carry_1 + 1;
                    const Tensor<uint8_t, Position::L1> slot_79 = sh_l1_a0.get(add_26);
                    const Tensor<uint8_t, Position::L1> slot_80 = sh_l1_w0.get(add_26);
                    const Tensor<uint8_t, Position::L1> slot_81 = l1_w1.get(s_sh);
                    const Tensor<uint8_t, Position::L1> slot_82 = sh_l1_w1.get(add_26);
                    const Tensor<uint8_t, Position::L1> slot_83 = l1_w2.get(s_sh);
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_1 = l0a_x0_raw.as<fp4x2_e2m1_t>();
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1 = l0a_x1_raw.as<fp4x2_e2m1_t>();
                    const Tensor<uint8_t, Position::L0B> slot_84 = l0b_w1_raw.slot[0];
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b0_1 = l0b_w1_raw.slot[0].as<fp4x2_e2m1_t>();
                    const Tensor<uint8_t, Position::L0B> slot_85 = l0b_w2_raw.slot[0];
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b1_1 = l0b_w2_raw.slot[0].as<fp4x2_e2m1_t>();
                    const Tensor<uint8_t, Position::L0B> slot_86 = l0b_w2_raw.slot[1];
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2 = l0b_w2_raw.slot[1].as<fp4x2_e2m1_t>();
                    ev_l0ah0_ready.wait();
                    ev_l0b0_ready.wait();
                    ev_c0_valid.wait();
                    mmad_mx(l0c0, l0a0_1, l0b0_1, 128, 128, 256, true);
                    ev_l0ah1_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_98 = sh_l1_a1.get(hw2_0a_carry_1);
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_99 = sh_l1_a1.get(hw2_0a_carry_1).as<fp4x2_e2m1_t>();
                    l1_to_l0_mx<false>(l0a1, view_99, l1_x1, 128, 6144, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_l0ah1_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a1, l0b0_1, 128, 128, 256, true);
                    ev_l0b0_valid.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_100 = sh_l1_w0.get(hw2_0a_carry_1)[16384];
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_101 =
                        sh_l1_w0.get(hw2_0a_carry_1).as<fp4x2_e2m1_t>()[16384];
                    l1_to_l0_mx<false>(l0b2, view_101, slot_76[128], 128, 6144, 128, 256);
                    ev_l0b2_ready.set();
                    ev_l0b1_ready.wait();
                    ev_c1_valid.wait();
                    mmad_mx(l0c1, l0a0_1, l0b1_1, 128, 128, 256, true);
                    ev_l0ah0_valid.set();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_102 = sh_l1_w1.get(hw2_0a_carry_1)[16384];
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_103 =
                        sh_l1_w1.get(hw2_0a_carry_1).as<fp4x2_e2m1_t>()[16384];
                    l1_to_l0_mx<false>(l0b0_1, view_103, slot_78[128], 128, 6144, 128, 256);
                    ev_l0b0_ready.set();
                    ev_c3_valid.wait();
                    mmad_mx(l0c3, l0a1, l0b1_1, 128, 128, 256, true);
                    ev_l0ah1_valid.set();
                    ev_l0b1_valid.set();
                    ev_l0ah0_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_104 = sh_l1_a0.get(hw2_0a_carry_1)[16384];
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_105 =
                        sh_l1_a0.get(hw2_0a_carry_1).as<fp4x2_e2m1_t>()[16384];
                    l1_to_l0_mx<false>(l0a0_1, view_105, l1_x0[128], 128, 6144, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b0_ready.wait();
                    mmad_mx(l0c1, l0a0_1, l0b0_1, 128, 128, 256, false);
                    ev_l0ah1_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_106 = sh_l1_a1.get(hw2_0a_carry_1)[16384];
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_107 =
                        sh_l1_a1.get(hw2_0a_carry_1).as<fp4x2_e2m1_t>()[16384];
                    l1_to_l0_mx<false>(l0a1, view_107, l1_x1[128], 128, 6144, 128, 256);
                    ev_hw2_valid.set();
                    ev_l0ah1_ready.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a1, l0b0_1, 128, 128, 256, false);
                    ev_l0b0_valid.set();
                    ev_hw2_ready.wait();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_108 = sh_l1_w1.get(add_26);
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_109 = sh_l1_w1.get(add_26).as<fp4x2_e2m1_t>();
                    l1_to_l0_mx<false>(l0b1_1, view_109, slot_83[256], 128, 6144, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a0_1, l0b2, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_110 = sh_l1_w0.get(add_26);
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_111 = sh_l1_w0.get(add_26).as<fp4x2_e2m1_t>();
                    l1_to_l0_mx<false>(l0b0_1, view_111, slot_81[256], 128, 6144, 128, 256);
                    ev_l0b0_ready.set();
                    mmad_mx(l0c2, l0a1, l0b2, 128, 128, 256, false);
                    ev_l0ah1_valid.set();
                    ev_l0b2_valid.set();
                    ev_l0ah0_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_112 = sh_l1_a0.get(add_26);
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_113 = sh_l1_a0.get(add_26).as<fp4x2_e2m1_t>();
                    l1_to_l0_mx<false>(l0a0_1, view_113, l1_x0[256], 128, 6144, 128, 256);
                    ev_l0ah0_ready.set();
                    const int32_t add_29 = add_26 + 1;
                    ev_hw2_valid.wait();
                    if (vm_4 < 128) {
                        const Tensor<uint8_t, Position::L1> slot_87 = sh_l1_a0.get(add_29);
                        set_constant_to_l1(slot_87, (uint8_t)((uint8_t)(0)), 1024);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_88 = sh_l1_a0.get(add_29);
                    const GMTensor<uint8_t> view_114 = x_shared_q[((row_start_4 * 3072) + 512)];
                    gm_to_l1_nd2nz(slot_88, view_114, vm_4, 256, 128, 3072);
                    if (vm_sh1_1 < 128) {
                        const Tensor<uint8_t, Position::L1> slot_89 = sh_l1_a1.get(add_29);
                        set_constant_to_l1(slot_89, (uint8_t)((uint8_t)(0)), 1024);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_90 = sh_l1_a1.get(add_29);
                    const GMTensor<uint8_t> view_115 = x_shared_q[((row_start1_1 * 3072) + 512)];
                    gm_to_l1_nd2nz(slot_90, view_115, vm_sh1_1, 256, 128, 3072);
                    const Tensor<uint8_t, Position::L1> slot_91 = sh_l1_w0.get(add_29);
                    const Tensor<uint8_t, Position::L1> slot_92 = sh_l1_w1.get(add_29);
                    if (s_sh < 16) {
                        const int32_t g_off_2 = s_sh * 128;
                        const int32_t u_off_2 = g_off_2 + 2048;
                        const GMTensor<uint8_t> view_116 = w_sh_fc1_q[((g_off_2 * 3072) + 512)];
                        gm_to_l1_nd2nz(slot_91, view_116, 128, 256, 128, 3072);
                        const GMTensor<uint8_t> view_117 = w_sh_fc1_q[((u_off_2 * 3072) + 512)];
                        gm_to_l1_nd2nz(slot_92, view_117, 128, 256, 128, 3072);
                    } else {
                        const int32_t sub_30 = s_sh + -16;
                        const int32_t g_off_3 = sub_30 * 128;
                        const int32_t u_off_3 = s_sh * 128;
                        const GMTensor<uint8_t> view_118 =
                            w_mod_fc1_q[(((mod_id_4 * 12582912) + (g_off_3 * 3072)) + 512)];
                        gm_to_l1_nd2nz(slot_91, view_118, 128, 256, 128, 3072);
                        const GMTensor<uint8_t> view_119 =
                            w_mod_fc1_q[(((mod_id_4 * 12582912) + (u_off_3 * 3072)) + 512)];
                        gm_to_l1_nd2nz(slot_92, view_119, 128, 256, 128, 3072);
                    }
                    ev_hw2_ready.set();
                    int32_t hw2_0a_3_state = add_26;
                    for (int32_t kb = 1; kb < 12; kb += 1) {
                        const int32_t hw2_0a_carry_2 = (int32_t)(hw2_0a_3_state);
                        const int32_t nxt_mx_0a = (kb + 1) * 256;
                        const bool cmp_24 = kb == 11;
                        int32_t nxt_mx_0a_2_state = 0;
                        int32_t nxt_s_w_0a_2_state = 0;
                        if (cmp_24) {
                            int32_t nxt_s_w_0a_1_state = 0;
                            if (has_nxt_s_0a) {
                                nxt_s_w_0a_1_state = s_sh + 1;
                            } else {
                                nxt_s_w_0a_1_state = s_sh;
                            }
                            const int32_t nxt_s_w_0a_1 = (int32_t)(nxt_s_w_0a_1_state);
                            nxt_mx_0a_2_state = 0;
                            nxt_s_w_0a_2_state = nxt_s_w_0a_1;
                        } else {
                            nxt_mx_0a_2_state = nxt_mx_0a;
                            nxt_s_w_0a_2_state = s_sh;
                        }
                        const int32_t nxt_mx_0a_2 = (int32_t)(nxt_mx_0a_2_state);
                        const int32_t nxt_s_w_0a_2 = (int32_t)(nxt_s_w_0a_2_state);
                        const Tensor<uint8_t, Position::L1> slot_93 = sh_l1_a0.get(hw2_0a_carry_2);
                        const Tensor<uint8_t, Position::L1> slot_94 = sh_l1_a1.get(hw2_0a_carry_2);
                        const Tensor<uint8_t, Position::L1> slot_95 = sh_l1_w0.get(hw2_0a_carry_2);
                        const Tensor<uint8_t, Position::L1> slot_96 = l1_w1.get(s_sh);
                        const Tensor<uint8_t, Position::L1> slot_97 = sh_l1_w1.get(hw2_0a_carry_2);
                        const Tensor<uint8_t, Position::L1> slot_98 = l1_w2.get(s_sh);
                        const int32_t add_37 = hw2_0a_carry_2 + 1;
                        const Tensor<uint8_t, Position::L1> slot_99 = sh_l1_a0.get(add_37);
                        const Tensor<uint8_t, Position::L1> slot_100 = sh_l1_w0.get(add_37);
                        const Tensor<uint8_t, Position::L1> slot_101 = l1_w1.get(nxt_s_w_0a_2);
                        const Tensor<uint8_t, Position::L1> slot_102 = sh_l1_w1.get(add_37);
                        const Tensor<uint8_t, Position::L1> slot_103 = l1_w2.get(nxt_s_w_0a_2);
                        const int32_t mul_17 = kb * 256;
                        const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_2 = l0a_x0_raw.as<fp4x2_e2m1_t>();
                        const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_1 = l0a_x1_raw.as<fp4x2_e2m1_t>();
                        const Tensor<uint8_t, Position::L0B> slot_104 = l0b_w1_raw.slot[0];
                        const Tensor<fp4x2_e2m1_t, Position::L0B> l0b0_2 = l0b_w1_raw.slot[0].as<fp4x2_e2m1_t>();
                        const Tensor<uint8_t, Position::L0B> slot_105 = l0b_w2_raw.slot[0];
                        const Tensor<fp4x2_e2m1_t, Position::L0B> l0b1_2 = l0b_w2_raw.slot[0].as<fp4x2_e2m1_t>();
                        const Tensor<uint8_t, Position::L0B> slot_106 = l0b_w2_raw.slot[1];
                        const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_1 = l0b_w2_raw.slot[1].as<fp4x2_e2m1_t>();
                        ev_l0ah0_ready.wait();
                        ev_l0b0_ready.wait();
                        mmad_mx(l0c0, l0a0_2, l0b0_2, 128, 128, 256, false);
                        ev_l0ah1_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_120 = sh_l1_a1.get(hw2_0a_carry_2);
                        const Tensor<fp4x2_e2m1_t, Position::L1> view_121 =
                            sh_l1_a1.get(hw2_0a_carry_2).as<fp4x2_e2m1_t>();
                        l1_to_l0_mx<false>(l0a1_1, view_121, l1_x1[mul_17], 128, 6144, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c2, l0a1_1, l0b0_2, 128, 128, 256, false);
                        ev_l0b0_valid.set();
                        ev_l0b2_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_122 = sh_l1_w0.get(hw2_0a_carry_2)[16384];
                        const Tensor<fp4x2_e2m1_t, Position::L1> view_123 =
                            sh_l1_w0.get(hw2_0a_carry_2).as<fp4x2_e2m1_t>()[16384];
                        const int32_t add_40 = mul_17 + 128;
                        l1_to_l0_mx<false>(l0b2_1, view_123, slot_96[add_40], 128, 6144, 128, 256);
                        ev_l0b2_ready.set();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c1, l0a0_2, l0b1_2, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_124 = sh_l1_w1.get(hw2_0a_carry_2)[16384];
                        const Tensor<fp4x2_e2m1_t, Position::L1> view_125 =
                            sh_l1_w1.get(hw2_0a_carry_2).as<fp4x2_e2m1_t>()[16384];
                        l1_to_l0_mx<false>(l0b0_2, view_125, slot_98[add_40], 128, 6144, 128, 256);
                        ev_l0b0_ready.set();
                        mmad_mx(l0c3, l0a1_1, l0b1_2, 128, 128, 256, false);
                        ev_l0ah1_valid.set();
                        ev_l0b1_valid.set();
                        ev_l0ah0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_126 = sh_l1_a0.get(hw2_0a_carry_2)[16384];
                        const Tensor<fp4x2_e2m1_t, Position::L1> view_127 =
                            sh_l1_a0.get(hw2_0a_carry_2).as<fp4x2_e2m1_t>()[16384];
                        l1_to_l0_mx<false>(l0a0_2, view_127, l1_x0[add_40], 128, 6144, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b0_ready.wait();
                        mmad_mx(l0c1, l0a0_2, l0b0_2, 128, 128, 256, false);
                        ev_l0ah1_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_128 = sh_l1_a1.get(hw2_0a_carry_2)[16384];
                        const Tensor<fp4x2_e2m1_t, Position::L1> view_129 =
                            sh_l1_a1.get(hw2_0a_carry_2).as<fp4x2_e2m1_t>()[16384];
                        l1_to_l0_mx<false>(l0a1_1, view_129, l1_x1[add_40], 128, 6144, 128, 256);
                        ev_hw2_valid.set();
                        ev_l0ah1_ready.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a1_1, l0b0_2, 128, 128, 256, false);
                        ev_l0b0_valid.set();
                        ev_hw2_ready.wait();
                        ev_l0b1_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_130 = sh_l1_w1.get(add_37);
                        const Tensor<fp4x2_e2m1_t, Position::L1> view_131 = sh_l1_w1.get(add_37).as<fp4x2_e2m1_t>();
                        l1_to_l0_mx<false>(l0b1_2, view_131, slot_103[nxt_mx_0a_2], 128, 6144, 128, 256);
                        ev_l0b1_ready.set();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c0, l0a0_2, l0b2_1, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_132 = sh_l1_w0.get(add_37);
                        const Tensor<fp4x2_e2m1_t, Position::L1> view_133 = sh_l1_w0.get(add_37).as<fp4x2_e2m1_t>();
                        l1_to_l0_mx<false>(l0b0_2, view_133, slot_101[nxt_mx_0a_2], 128, 6144, 128, 256);
                        ev_l0b0_ready.set();
                        mmad_mx(l0c2, l0a1_1, l0b2_1, 128, 128, 256, false);
                        ev_l0ah1_valid.set();
                        ev_l0b2_valid.set();
                        ev_l0ah0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_134 = sh_l1_a0.get(add_37);
                        const Tensor<fp4x2_e2m1_t, Position::L1> view_135 = sh_l1_a0.get(add_37).as<fp4x2_e2m1_t>();
                        l1_to_l0_mx<false>(l0a0_2, view_135, l1_x0[nxt_mx_0a_2], 128, 6144, 128, 256);
                        ev_l0ah0_ready.set();
                        const int32_t nxt_kb_0a = kb + 2;
                        const bool cmp_25 = kb >= 10;
                        int32_t nxt_kb_0a_2_state = 0;
                        int32_t nxt_s_0a_1_state = 0;
                        if (cmp_25) {
                            const int32_t nxt_s_0a = s_sh + 1;
                            nxt_kb_0a_2_state = kb + -10;
                            nxt_s_0a_1_state = nxt_s_0a;
                        } else {
                            nxt_kb_0a_2_state = nxt_kb_0a;
                            nxt_s_0a_1_state = s_sh;
                        }
                        const int32_t nxt_kb_0a_2 = (int32_t)(nxt_kb_0a_2_state);
                        const int32_t nxt_s_0a_1 = (int32_t)(nxt_s_0a_1_state);
                        if (nxt_s_0a_1 < n_sh_stripes) {
                            const int32_t add_44 = add_37 + 1;
                            const int32_t k_boff = nxt_kb_0a_2 * 256;
                            ev_hw2_valid.wait();
                            if (vm_4 < 128) {
                                const Tensor<uint8_t, Position::L1> slot_107 = sh_l1_a0.get(add_44);
                                set_constant_to_l1(slot_107, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const Tensor<uint8_t, Position::L1> slot_108 = sh_l1_a0.get(add_44);
                            const GMTensor<uint8_t> view_136 = x_shared_q[((row_start_4 * 3072) + k_boff)];
                            gm_to_l1_nd2nz(slot_108, view_136, vm_4, 256, 128, 3072);
                            if (vm_sh1_1 < 128) {
                                const Tensor<uint8_t, Position::L1> slot_109 = sh_l1_a1.get(add_44);
                                set_constant_to_l1(slot_109, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const Tensor<uint8_t, Position::L1> slot_110 = sh_l1_a1.get(add_44);
                            const GMTensor<uint8_t> view_137 = x_shared_q[((row_start1_1 * 3072) + k_boff)];
                            gm_to_l1_nd2nz(slot_110, view_137, vm_sh1_1, 256, 128, 3072);
                            const Tensor<uint8_t, Position::L1> slot_111 = sh_l1_w0.get(add_44);
                            const Tensor<uint8_t, Position::L1> slot_112 = sh_l1_w1.get(add_44);
                            if (nxt_s_0a_1 < 16) {
                                const int32_t g_off_4 = nxt_s_0a_1 * 128;
                                const int32_t u_off_4 = g_off_4 + 2048;
                                const GMTensor<uint8_t> view_138 = w_sh_fc1_q[((g_off_4 * 3072) + k_boff)];
                                gm_to_l1_nd2nz(slot_111, view_138, 128, 256, 128, 3072);
                                const GMTensor<uint8_t> view_139 = w_sh_fc1_q[((u_off_4 * 3072) + k_boff)];
                                gm_to_l1_nd2nz(slot_112, view_139, 128, 256, 128, 3072);
                            } else {
                                const int32_t sub_41 = nxt_s_0a_1 + -16;
                                const int32_t g_off_5 = sub_41 * 128;
                                const int32_t u_off_5 = nxt_s_0a_1 * 128;
                                const GMTensor<uint8_t> view_140 =
                                    w_mod_fc1_q[(((mod_id_4 * 12582912) + (g_off_5 * 3072)) + k_boff)];
                                gm_to_l1_nd2nz(slot_111, view_140, 128, 256, 128, 3072);
                                const GMTensor<uint8_t> view_141 =
                                    w_mod_fc1_q[(((mod_id_4 * 12582912) + (u_off_5 * 3072)) + k_boff)];
                                gm_to_l1_nd2nz(slot_112, view_141, 128, 256, 128, 3072);
                            }
                            ev_hw2_ready.set();
                        } else {
                            ev_hw2_valid.wait();
                            ev_hw2_ready.set();
                        }
                        hw2_0a_3_state = add_37;
                    }
                    const int32_t hw2_0a_3 = (int32_t)(hw2_0a_3_state);
                    ev_w1_g_valid.set();
                    ev_c0_ready.set();
                    ev_c1_ready.set();
                    ev_c2_ready.set();
                    ev_c3_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    const Tensor<bfloat16_t, Position::UB> slot_113 = ub_cv_g.get(gu_beat_0a_carry_1);
                    const Tensor<bfloat16_t, Position::UB> view_142 = ub_cv_g.get(gu_beat_0a_carry_1);
                    const int32_t vm_lo = Min(vm_4, 64);
                    const int32_t vm_hi = Max(vm_4 - 64, 0);
                    ev_c0_ready.wait();
                    const Tensor<half, Position::UB> view_143 = ub_cv_g.get(gu_beat_0a_carry_1).as<half>();
                    const Tensor<float, Position::L0C> view_144 = l0c0;
                    l0c_to_ub(view_143, view_144, vm_lo, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    const bool cmp_30 = vm_hi > 0;
                    if (cmp_30) {
                        const Tensor<half, Position::UB> view_145 = ub_cv_g.get(gu_beat_0a_carry_1).as<half>();
                        const Tensor<float, Position::L0C> view_146 = l0c0[1024];
                        l0c_to_ub(view_145, view_146, vm_hi, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c0_valid.set();
                    const Tensor<bfloat16_t, Position::UB> slot_114 = ub_cv_u.get(gu_beat_0a_carry_1);
                    const Tensor<bfloat16_t, Position::UB> view_147 = ub_cv_u.get(gu_beat_0a_carry_1);
                    const int32_t vm_lo_1 = Min(vm_sh1_1, 64);
                    const int32_t vm_hi_1 = Max(vm_sh1_1 - 64, 0);
                    ev_c2_ready.wait();
                    const Tensor<half, Position::UB> view_148 = ub_cv_u.get(gu_beat_0a_carry_1).as<half>();
                    const Tensor<float, Position::L0C> view_149 = l0c2;
                    l0c_to_ub(view_148, view_149, vm_lo_1, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    const bool cmp_31 = vm_hi_1 > 0;
                    if (cmp_31) {
                        const Tensor<half, Position::UB> view_150 = ub_cv_u.get(gu_beat_0a_carry_1).as<half>();
                        const Tensor<float, Position::L0C> view_151 = l0c2[1024];
                        l0c_to_ub(
                            view_150, view_151, vm_hi_1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c2_valid.set();
                    const Tensor<bfloat16_t, Position::UB> slot_115 = ub_cv_g.get(gu_beat_0a_carry_1);
                    const Tensor<bfloat16_t, Position::UB> view_152 = ub_cv_g.get(gu_beat_0a_carry_1)[8192];
                    ev_c1_ready.wait();
                    const Tensor<half, Position::UB> view_153 = ub_cv_g.get(gu_beat_0a_carry_1).as<half>()[8192];
                    const Tensor<float, Position::L0C> view_154 = l0c1;
                    l0c_to_ub(view_153, view_154, vm_lo, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    if (cmp_30) {
                        const Tensor<half, Position::UB> view_155 = ub_cv_g.get(gu_beat_0a_carry_1).as<half>()[8192];
                        const Tensor<float, Position::L0C> view_156 = l0c1[1024];
                        l0c_to_ub(view_155, view_156, vm_hi, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c1_valid.set();
                    const Tensor<bfloat16_t, Position::UB> slot_116 = ub_cv_u.get(gu_beat_0a_carry_1);
                    const Tensor<bfloat16_t, Position::UB> view_157 = ub_cv_u.get(gu_beat_0a_carry_1)[8192];
                    ev_c3_ready.wait();
                    const Tensor<half, Position::UB> view_158 = ub_cv_u.get(gu_beat_0a_carry_1).as<half>()[8192];
                    const Tensor<float, Position::L0C> view_159 = l0c3;
                    l0c_to_ub(view_158, view_159, vm_lo_1, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    if (cmp_31) {
                        const Tensor<half, Position::UB> view_160 = ub_cv_u.get(gu_beat_0a_carry_1).as<half>()[8192];
                        const Tensor<float, Position::L0C> view_161 = l0c3[1024];
                        l0c_to_ub(
                            view_160, view_161, vm_hi_1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c3_valid.set();
                    CUBE_READY<PIPE_FIX>(1);
                    gu_beat_0a_2_state = gu_beat_0a_carry_1 + 1;
                    hw2_0a_4_state = hw2_0a_3;
                }
                const int32_t gu_beat_0a_2 = (int32_t)(gu_beat_0a_2_state);
                const int32_t hw2_0a_4 = (int32_t)(hw2_0a_4_state);
                ev_l0b1_ready.wait();
                ev_l0b1_valid.set();
                ev_l0b0_ready.wait();
                ev_l0b0_valid.set();
                ev_l0ah0_ready.wait();
                ev_l0ah0_valid.set();
                ev_hw2_ready.wait();
                ev_hw2_valid.set();
                ev_hw2_valid.set();
                ev_x_valid.set();
                gu_beat_0a_6_state = gu_beat_0a_2;
                hw2_0a_9_state = hw2_0a_4;
            } else {
                const int32_t m_end = (m0_idx_4 + 1) + has_m1_4;
                int32_t gu_beat_0a_5_state = gu_beat_0a_carry;
                int32_t hw2_0a_8_state = hw2_0a_carry;
                for (int32_t m_idx = m0_idx_4; m_idx < m_end; m_idx += 1) {
                    const int32_t gu_beat_0a_carry_2 = (int32_t)(gu_beat_0a_5_state);
                    const int32_t hw2_0a_carry_3 = (int32_t)(hw2_0a_8_state);
                    const bool cmp_34 = m_idx != m0_idx_4;
                    int32_t mod_id_10_state = 0;
                    int32_t row_start_10_state = 0;
                    int32_t vm_sh_state = 0;
                    if (cmp_34) {
                        mod_id_10_state = mod_id1_1;
                        row_start_10_state = row_start1_1;
                        vm_sh_state = vm_sh1_1;
                    } else {
                        mod_id_10_state = mod_id_4;
                        row_start_10_state = row_start_4;
                        vm_sh_state = vm_4;
                    }
                    const int32_t mod_id_10 = (int32_t)(mod_id_10_state);
                    const int32_t row_start_10 = (int32_t)(row_start_10_state);
                    const int32_t vm_sh = (int32_t)(vm_sh_state);
                    ev_x_valid.wait();
                    if (vm_sh < 128) {
                        set_constant_to_l1(l1_x0, (uint8_t)((uint8_t)(0)), 1024);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const GMTensor<uint8_t> view_162 = x_shared_scale[(row_start_10 * 192)];
                    gm_to_l1_mx_scale_nd2nz(l1_x0, view_162, vm_sh, 192, 192);
                    ev_x_ready.set();
                    ev_x_ready.wait();
                    int32_t gu_beat_0a_4_state = gu_beat_0a_carry_2;
                    int32_t hw2_0a_7_state = hw2_0a_carry_3;
                    for (int32_t p_sh = 0; p_sh < n_sh_pairs; p_sh += 1) {
                        const int32_t gu_beat_0a_carry_3 = (int32_t)(gu_beat_0a_4_state);
                        const int32_t hw2_0a_carry_4 = (int32_t)(hw2_0a_7_state);
                        ev_w1_g_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_117 = l1_w1.slot[0];
                        const int32_t mul_19 = p_sh * 2;
                        const bool cmp_36 = mul_19 < 16;
                        if (cmp_36) {
                            const int32_t g_off_6 = p_sh * 256;
                            const int32_t u_off_6 = g_off_6 + 2048;
                            const GMTensor<uint8_t> view_163 = w_sh_fc1_s[(g_off_6 * 192)];
                            gm_to_l1_mx_scale_nd2nz(l1_x1, view_163, 128, 192, 192);
                            const GMTensor<uint8_t> view_164 = w_sh_fc1_s[(u_off_6 * 192)];
                            gm_to_l1_mx_scale_nd2nz(slot_117, view_164, 128, 192, 192);
                        } else {
                            const int32_t sub_53 = mul_19 + -16;
                            const int32_t g_off_7 = sub_53 * 128;
                            const int32_t u_off_7 = p_sh * 256;
                            const GMTensor<uint8_t> view_165 = w_mod_fc1_s[((mod_id_10 * 786432) + (g_off_7 * 192))];
                            gm_to_l1_mx_scale_nd2nz(l1_x1, view_165, 128, 192, 192);
                            const GMTensor<uint8_t> view_166 = w_mod_fc1_s[((mod_id_10 * 786432) + (u_off_7 * 192))];
                            gm_to_l1_mx_scale_nd2nz(slot_117, view_166, 128, 192, 192);
                        }
                        const Tensor<uint8_t, Position::L1> slot_118 = l1_w1.slot[1];
                        const int32_t add_63 = mul_19 + 1;
                        const bool cmp_37 = add_63 < 16;
                        if (cmp_37) {
                            const int32_t g_off_8 = add_63 * 128;
                            const GMTensor<uint8_t> view_167 = w_sh_fc1_s[(g_off_8 * 192)];
                            gm_to_l1_mx_scale_nd2nz(slot_118, view_167, 128, 192, 192);
                        } else {
                            const int32_t sub_57 = mul_19 + -15;
                            const int32_t g_off_9 = sub_57 * 128;
                            const GMTensor<uint8_t> view_168 = w_mod_fc1_s[((mod_id_10 * 786432) + (g_off_9 * 192))];
                            gm_to_l1_mx_scale_nd2nz(slot_118, view_168, 128, 192, 192);
                        }
                        ev_w1_g_ready.set();
                        ev_w1_g_ready.wait();
                        ev_c0_valid.wait();
                        ev_c1_valid.wait();
                        ev_c2_valid.wait();
                        ev_c3_valid.wait();
                        ev_hw2_valid.wait();
                        if (vm_sh < 128) {
                            const Tensor<uint8_t, Position::L1> slot_119 = sh_l1_a0.get(hw2_0a_carry_4);
                            set_constant_to_l1(slot_119, (uint8_t)((uint8_t)(0)), 1024);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<uint8_t, Position::L1> slot_120 = sh_l1_a0.get(hw2_0a_carry_4);
                        const GMTensor<uint8_t> view_169 = x_shared_q[(row_start_10 * 3072)];
                        gm_to_l1_nd2nz(slot_120, view_169, vm_sh, 256, 128, 3072);
                        const Tensor<uint8_t, Position::L1> slot_121 = sh_l1_w0.get(hw2_0a_carry_4);
                        const Tensor<uint8_t, Position::L1> slot_122 = sh_l1_w1.get(hw2_0a_carry_4);
                        if (cmp_36) {
                            const int32_t g_off_10 = p_sh * 256;
                            const int32_t u_off_8 = g_off_10 + 2048;
                            const GMTensor<uint8_t> view_170 = w_sh_fc1_q[(g_off_10 * 3072)];
                            gm_to_l1_nd2nz(slot_121, view_170, 128, 256, 128, 3072);
                            const GMTensor<uint8_t> view_171 = w_sh_fc1_q[(u_off_8 * 3072)];
                            gm_to_l1_nd2nz(slot_122, view_171, 128, 256, 128, 3072);
                        } else {
                            const int32_t sub_62 = mul_19 + -16;
                            const int32_t g_off_11 = sub_62 * 128;
                            const int32_t u_off_9 = p_sh * 256;
                            const GMTensor<uint8_t> view_172 =
                                w_mod_fc1_q[((mod_id_10 * 12582912) + (g_off_11 * 3072))];
                            gm_to_l1_nd2nz(slot_121, view_172, 128, 256, 128, 3072);
                            const GMTensor<uint8_t> view_173 = w_mod_fc1_q[((mod_id_10 * 12582912) + (u_off_9 * 3072))];
                            gm_to_l1_nd2nz(slot_122, view_173, 128, 256, 128, 3072);
                        }
                        const Tensor<uint8_t, Position::L1> slot_123 = sh_l1_a1.get(hw2_0a_carry_4);
                        const Tensor<uint8_t, Position::L1> slot_124 = l1_w2.get(hw2_0a_carry_4);
                        if (cmp_37) {
                            const int32_t g_off_12 = add_63 * 128;
                            const int32_t u_off_10 = 2048 + g_off_12;
                            const GMTensor<uint8_t> view_174 = w_sh_fc1_q[(g_off_12 * 3072)];
                            gm_to_l1_nd2nz(slot_123, view_174, 128, 256, 128, 3072);
                            const GMTensor<uint8_t> view_175 = w_sh_fc1_q[(u_off_10 * 3072)];
                            gm_to_l1_nd2nz(slot_124, view_175, 128, 256, 128, 3072);
                        } else {
                            const int32_t sub_67 = mul_19 + -15;
                            const int32_t g_off_13 = sub_67 * 128;
                            const int32_t u_off_11 = 2048 + g_off_13;
                            const GMTensor<uint8_t> view_176 =
                                w_mod_fc1_q[((mod_id_10 * 12582912) + (g_off_13 * 3072))];
                            gm_to_l1_nd2nz(slot_123, view_176, 128, 256, 128, 3072);
                            const GMTensor<uint8_t> view_177 =
                                w_mod_fc1_q[((mod_id_10 * 12582912) + (u_off_11 * 3072))];
                            gm_to_l1_nd2nz(slot_124, view_177, 128, 256, 128, 3072);
                        }
                        const Tensor<uint8_t, Position::L1> slot_125 = sh_l1_ws1.get(hw2_0a_carry_4);
                        if (cmp_37) {
                            const int32_t u_off_12 = 2048 + (add_63 * 128);
                            const GMTensor<uint8_t> view_178 = w_sh_fc1_s[(u_off_12 * 192)];
                            gm_to_l1_mx_scale_nd2nz(slot_125, view_178, 128, 16, 192);
                        } else {
                            const int32_t sub_71 = mul_19 + -15;
                            const int32_t u_off_13 = 2048 + (sub_71 * 128);
                            const GMTensor<uint8_t> view_179 = w_mod_fc1_s[((mod_id_10 * 786432) + (u_off_13 * 192))];
                            gm_to_l1_mx_scale_nd2nz(slot_125, view_179, 128, 16, 192);
                        }
                        ev_hw2_ready.set();
                        int32_t hw2_0a_6_state = hw2_0a_carry_4;
                        for (int32_t kb_cur = 0; kb_cur < 12; kb_cur += 1) {
                            const int32_t hw2_0a_carry_5 = (int32_t)(hw2_0a_6_state);
                            const int32_t add_77 = kb_cur + 1;
                            if (add_77 < 12) {
                                const int32_t add_79 = hw2_0a_carry_5 + 1;
                                const int32_t k_boff_1 = add_77 * 256;
                                const int32_t s_even_1 = p_sh * 2;
                                const int32_t s_odd_1 = s_even_1 + 1;
                                ev_hw2_valid.wait();
                                if (vm_sh < 128) {
                                    const Tensor<uint8_t, Position::L1> slot_126 = sh_l1_a0.get(add_79);
                                    set_constant_to_l1(slot_126, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<uint8_t, Position::L1> slot_127 = sh_l1_a0.get(add_79);
                                const GMTensor<uint8_t> view_180 = x_shared_q[((row_start_10 * 3072) + k_boff_1)];
                                gm_to_l1_nd2nz(slot_127, view_180, vm_sh, 256, 128, 3072);
                                const Tensor<uint8_t, Position::L1> slot_128 = sh_l1_w0.get(add_79);
                                const Tensor<uint8_t, Position::L1> slot_129 = sh_l1_w1.get(add_79);
                                if (s_even_1 < 16) {
                                    const int32_t g_off_14 = p_sh * 256;
                                    const int32_t u_off_14 = g_off_14 + 2048;
                                    const GMTensor<uint8_t> view_181 = w_sh_fc1_q[((g_off_14 * 3072) + k_boff_1)];
                                    gm_to_l1_nd2nz(slot_128, view_181, 128, 256, 128, 3072);
                                    const GMTensor<uint8_t> view_182 = w_sh_fc1_q[((u_off_14 * 3072) + k_boff_1)];
                                    gm_to_l1_nd2nz(slot_129, view_182, 128, 256, 128, 3072);
                                } else {
                                    const int32_t sub_79 = s_even_1 + -16;
                                    const int32_t g_off_15 = sub_79 * 128;
                                    const int32_t u_off_15 = p_sh * 256;
                                    const GMTensor<uint8_t> view_183 =
                                        w_mod_fc1_q[(((mod_id_10 * 12582912) + (g_off_15 * 3072)) + k_boff_1)];
                                    gm_to_l1_nd2nz(slot_128, view_183, 128, 256, 128, 3072);
                                    const GMTensor<uint8_t> view_184 =
                                        w_mod_fc1_q[(((mod_id_10 * 12582912) + (u_off_15 * 3072)) + k_boff_1)];
                                    gm_to_l1_nd2nz(slot_129, view_184, 128, 256, 128, 3072);
                                }
                                const Tensor<uint8_t, Position::L1> slot_130 = sh_l1_a1.get(add_79);
                                const Tensor<uint8_t, Position::L1> slot_131 = l1_w2.get(add_79);
                                const bool cmp_45 = s_odd_1 < 16;
                                if (cmp_45) {
                                    const int32_t g_off_16 = s_odd_1 * 128;
                                    const int32_t u_off_16 = 2048 + g_off_16;
                                    const GMTensor<uint8_t> view_185 = w_sh_fc1_q[((g_off_16 * 3072) + k_boff_1)];
                                    gm_to_l1_nd2nz(slot_130, view_185, 128, 256, 128, 3072);
                                    const GMTensor<uint8_t> view_186 = w_sh_fc1_q[((u_off_16 * 3072) + k_boff_1)];
                                    gm_to_l1_nd2nz(slot_131, view_186, 128, 256, 128, 3072);
                                } else {
                                    const int32_t sub_88 = s_even_1 + -15;
                                    const int32_t g_off_17 = sub_88 * 128;
                                    const int32_t u_off_17 = 2048 + g_off_17;
                                    const GMTensor<uint8_t> view_187 =
                                        w_mod_fc1_q[(((mod_id_10 * 12582912) + (g_off_17 * 3072)) + k_boff_1)];
                                    gm_to_l1_nd2nz(slot_130, view_187, 128, 256, 128, 3072);
                                    const GMTensor<uint8_t> view_188 =
                                        w_mod_fc1_q[(((mod_id_10 * 12582912) + (u_off_17 * 3072)) + k_boff_1)];
                                    gm_to_l1_nd2nz(slot_131, view_188, 128, 256, 128, 3072);
                                }
                                const Tensor<uint8_t, Position::L1> slot_132 = sh_l1_ws1.get(add_79);
                                const int32_t s_off = add_77 * 16;
                                if (cmp_45) {
                                    const int32_t u_off_18 = 2048 + (s_odd_1 * 128);
                                    const GMTensor<uint8_t> view_189 = w_sh_fc1_s[((u_off_18 * 192) + s_off)];
                                    gm_to_l1_mx_scale_nd2nz(slot_132, view_189, 128, 16, 192);
                                } else {
                                    const int32_t sub_95 = s_even_1 + -15;
                                    const int32_t u_off_19 = 2048 + (sub_95 * 128);
                                    const GMTensor<uint8_t> view_190 =
                                        w_mod_fc1_s[(((mod_id_10 * 786432) + (u_off_19 * 192)) + s_off)];
                                    gm_to_l1_mx_scale_nd2nz(slot_132, view_190, 128, 16, 192);
                                }
                                ev_hw2_ready.set();
                            } else {
                                ev_hw2_valid.wait();
                                ev_hw2_ready.set();
                            }
                            const bool cmp_47 = kb_cur == 0;
                            int32_t is_first_0as_2_state = 0;
                            if (cmp_47) {
                                is_first_0as_2_state = 1;
                            } else {
                                is_first_0as_2_state = 0;
                            }
                            const int32_t is_first_0as_2 = (int32_t)(is_first_0as_2_state);
                            const Tensor<uint8_t, Position::L1> slot_133 = sh_l1_a0.get(hw2_0a_carry_5);
                            const Tensor<uint8_t, Position::L1> slot_134 = sh_l1_w0.get(hw2_0a_carry_5);
                            const Tensor<uint8_t, Position::L1> slot_135 = sh_l1_w1.get(hw2_0a_carry_5);
                            const Tensor<uint8_t, Position::L1> slot_136 = l1_w1.slot[0];
                            const Tensor<uint8_t, Position::L1> slot_137 = sh_l1_a1.get(hw2_0a_carry_5);
                            const Tensor<uint8_t, Position::L1> slot_138 = l1_w1.slot[1];
                            const Tensor<uint8_t, Position::L1> slot_139 = l1_w2.get(hw2_0a_carry_5);
                            const Tensor<uint8_t, Position::L1> slot_140 = sh_l1_ws1.get(hw2_0a_carry_5);
                            const int32_t mul_25 = kb_cur * 256;
                            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_3 = l0a_x0_raw.as<fp4x2_e2m1_t>();
                            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_2 = l0a_x1_raw.as<fp4x2_e2m1_t>();
                            const Tensor<uint8_t, Position::L0B> slot_141 = l0b_w1_raw.slot[0];
                            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b0_3 = l0b_w1_raw.slot[0].as<fp4x2_e2m1_t>();
                            const Tensor<uint8_t, Position::L0B> slot_142 = l0b_w2_raw.slot[0];
                            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b1_3 = l0b_w2_raw.slot[0].as<fp4x2_e2m1_t>();
                            const Tensor<uint8_t, Position::L0B> slot_143 = l0b_w2_raw.slot[1];
                            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_2 = l0b_w2_raw.slot[1].as<fp4x2_e2m1_t>();
                            ev_hw2_ready.wait();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_191 = sh_l1_a0.get(hw2_0a_carry_5);
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_192 =
                                sh_l1_a0.get(hw2_0a_carry_5).as<fp4x2_e2m1_t>();
                            l1_to_l0_mx<false>(l0a0_3, view_192, l1_x0[mul_25], 128, 6144, 128, 256);
                            ev_l0ah0_ready.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_193 = sh_l1_w0.get(hw2_0a_carry_5);
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_194 =
                                sh_l1_w0.get(hw2_0a_carry_5).as<fp4x2_e2m1_t>();
                            l1_to_l0_mx<false>(l0b0_3, view_194, l1_x1[mul_25], 128, 6144, 128, 256);
                            ev_l0b0_ready.set();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_195 = sh_l1_w1.get(hw2_0a_carry_5);
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_196 =
                                sh_l1_w1.get(hw2_0a_carry_5).as<fp4x2_e2m1_t>();
                            l1_to_l0_mx<false>(l0b1_3, view_196, slot_136[mul_25], 128, 6144, 128, 256);
                            ev_l0b1_ready.set();
                            ev_l0b2_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_197 = sh_l1_a1.get(hw2_0a_carry_5);
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_198 =
                                sh_l1_a1.get(hw2_0a_carry_5).as<fp4x2_e2m1_t>();
                            l1_to_l0_mx<false>(l0b2_2, view_198, slot_138[mul_25], 128, 6144, 128, 256);
                            ev_l0b2_ready.set();
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_199 = sh_l1_a0.get(hw2_0a_carry_5)[16384];
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_200 =
                                sh_l1_a0.get(hw2_0a_carry_5).as<fp4x2_e2m1_t>()[16384];
                            const int32_t add_102 = mul_25 + 128;
                            l1_to_l0_mx<false>(l0a1_2, view_200, l1_x0[add_102], 128, 6144, 128, 256);
                            ev_l0ah1_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            const bool cmp_48 = is_first_0as_2 != 0;
                            if (cmp_48) {
                                mmad_mx(l0c0, l0a0_3, l0b0_3, 128, 128, 256, true);
                            } else {
                                mmad_mx(l0c0, l0a0_3, l0b0_3, 128, 128, 256, false);
                            }
                            ev_l0b0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_201 = l1_w2.get(hw2_0a_carry_5);
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_202 =
                                l1_w2.get(hw2_0a_carry_5).as<fp4x2_e2m1_t>();
                            l1_to_l0_mx<false>(l0b0_3, view_202, slot_140, 128, 512, 128, 256);
                            ev_l0b0_ready.set();
                            ev_l0b1_ready.wait();
                            if (cmp_48) {
                                mmad_mx(l0c1, l0a0_3, l0b1_3, 128, 128, 256, true);
                            } else {
                                mmad_mx(l0c1, l0a0_3, l0b1_3, 128, 128, 256, false);
                            }
                            ev_l0b1_valid.set();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_203 = sh_l1_w0.get(hw2_0a_carry_5)[16384];
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_204 =
                                sh_l1_w0.get(hw2_0a_carry_5).as<fp4x2_e2m1_t>()[16384];
                            l1_to_l0_mx<false>(l0b1_3, view_204, l1_x1[add_102], 128, 6144, 128, 256);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            if (cmp_48) {
                                mmad_mx(l0c2, l0a0_3, l0b2_2, 128, 128, 256, true);
                            } else {
                                mmad_mx(l0c2, l0a0_3, l0b2_2, 128, 128, 256, false);
                            }
                            ev_l0b2_valid.set();
                            ev_l0b2_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_205 = sh_l1_w1.get(hw2_0a_carry_5)[16384];
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_206 =
                                sh_l1_w1.get(hw2_0a_carry_5).as<fp4x2_e2m1_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_2, view_206, slot_136[add_102], 128, 6144, 128, 256);
                            ev_l0b2_ready.set();
                            ev_l0b0_ready.wait();
                            if (cmp_48) {
                                mmad_mx(l0c3, l0a0_3, l0b0_3, 128, 128, 256, true);
                            } else {
                                mmad_mx(l0c3, l0a0_3, l0b0_3, 128, 128, 256, false);
                            }
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_207 = sh_l1_a1.get(hw2_0a_carry_5)[16384];
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_208 =
                                sh_l1_a1.get(hw2_0a_carry_5).as<fp4x2_e2m1_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_3, view_208, slot_138[add_102], 128, 6144, 128, 256);
                            ev_l0b0_ready.set();
                            ev_l0ah1_ready.wait();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c0, l0a1_2, l0b1_3, 128, 128, 256, false);
                            ev_l0b1_valid.set();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_209 = l1_w2.get(hw2_0a_carry_5)[16384];
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_210 =
                                l1_w2.get(hw2_0a_carry_5).as<fp4x2_e2m1_t>()[16384];
                            l1_to_l0_mx<false>(l0b1_3, view_210, slot_140[128], 128, 512, 128, 256);
                            ev_hw2_valid.set();
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c1, l0a1_2, l0b2_2, 128, 128, 256, false);
                            ev_l0b2_valid.set();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c2, l0a1_2, l0b0_3, 128, 128, 256, false);
                            ev_l0b0_valid.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c3, l0a1_2, l0b1_3, 128, 128, 256, false);
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            hw2_0a_6_state = hw2_0a_carry_5 + 1;
                        }
                        const int32_t hw2_0a_6 = (int32_t)(hw2_0a_6_state);
                        ev_hw2_ready.wait();
                        ev_hw2_valid.set();
                        ev_w1_g_valid.set();
                        ev_c0_ready.set();
                        ev_c1_ready.set();
                        ev_c2_ready.set();
                        ev_c3_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        const Tensor<bfloat16_t, Position::UB> slot_144 = ub_cv_g.get(gu_beat_0a_carry_3);
                        const Tensor<bfloat16_t, Position::UB> view_211 = ub_cv_g.get(gu_beat_0a_carry_3);
                        const int32_t vm_lo_4 = Min(vm_sh, 64);
                        const int32_t vm_hi_4 = Max(vm_sh - 64, 0);
                        ev_c0_ready.wait();
                        const Tensor<half, Position::UB> view_212 = ub_cv_g.get(gu_beat_0a_carry_3).as<half>();
                        const Tensor<float, Position::L0C> view_213 = l0c0;
                        l0c_to_ub(
                            view_212, view_213, vm_lo_4, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        const bool cmp_52 = vm_hi_4 > 0;
                        if (cmp_52) {
                            const Tensor<half, Position::UB> view_214 = ub_cv_g.get(gu_beat_0a_carry_3).as<half>();
                            const Tensor<float, Position::L0C> view_215 = l0c0[1024];
                            l0c_to_ub(
                                view_214, view_215, vm_hi_4, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        }
                        ev_c0_valid.set();
                        const Tensor<bfloat16_t, Position::UB> view_216 = ub_cv_g.get(gu_beat_0a_carry_3)[8192];
                        ev_c1_ready.wait();
                        const Tensor<half, Position::UB> view_217 = ub_cv_g.get(gu_beat_0a_carry_3).as<half>()[8192];
                        const Tensor<float, Position::L0C> view_218 = l0c1;
                        l0c_to_ub(
                            view_217, view_218, vm_lo_4, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        if (cmp_52) {
                            const Tensor<half, Position::UB> view_219 =
                                ub_cv_g.get(gu_beat_0a_carry_3).as<half>()[8192];
                            const Tensor<float, Position::L0C> view_220 = l0c1[1024];
                            l0c_to_ub(
                                view_219, view_220, vm_hi_4, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        }
                        ev_c1_valid.set();
                        const Tensor<bfloat16_t, Position::UB> slot_145 = ub_cv_u.get(gu_beat_0a_carry_3);
                        const Tensor<bfloat16_t, Position::UB> view_221 = ub_cv_u.get(gu_beat_0a_carry_3);
                        ev_c2_ready.wait();
                        const Tensor<half, Position::UB> view_222 = ub_cv_u.get(gu_beat_0a_carry_3).as<half>();
                        const Tensor<float, Position::L0C> view_223 = l0c2;
                        l0c_to_ub(
                            view_222, view_223, vm_lo_4, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        if (cmp_52) {
                            const Tensor<half, Position::UB> view_224 = ub_cv_u.get(gu_beat_0a_carry_3).as<half>();
                            const Tensor<float, Position::L0C> view_225 = l0c2[1024];
                            l0c_to_ub(
                                view_224, view_225, vm_hi_4, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        }
                        ev_c2_valid.set();
                        const Tensor<bfloat16_t, Position::UB> view_226 = ub_cv_u.get(gu_beat_0a_carry_3)[8192];
                        ev_c3_ready.wait();
                        const Tensor<half, Position::UB> view_227 = ub_cv_u.get(gu_beat_0a_carry_3).as<half>()[8192];
                        const Tensor<float, Position::L0C> view_228 = l0c3;
                        l0c_to_ub(
                            view_227, view_228, vm_lo_4, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        if (cmp_52) {
                            const Tensor<half, Position::UB> view_229 =
                                ub_cv_u.get(gu_beat_0a_carry_3).as<half>()[8192];
                            const Tensor<float, Position::L0C> view_230 = l0c3[1024];
                            l0c_to_ub(
                                view_229, view_230, vm_hi_4, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        }
                        ev_c3_valid.set();
                        CUBE_READY<PIPE_FIX>(1);
                        gu_beat_0a_4_state = gu_beat_0a_carry_3 + 1;
                        hw2_0a_7_state = hw2_0a_6;
                    }
                    const int32_t gu_beat_0a_4 = (int32_t)(gu_beat_0a_4_state);
                    const int32_t hw2_0a_7 = (int32_t)(hw2_0a_7_state);
                    ev_x_valid.set();
                    gu_beat_0a_5_state = gu_beat_0a_4;
                    hw2_0a_8_state = hw2_0a_7;
                }
                const int32_t gu_beat_0a_5 = (int32_t)(gu_beat_0a_5_state);
                const int32_t hw2_0a_8 = (int32_t)(hw2_0a_8_state);
                gu_beat_0a_6_state = gu_beat_0a_5;
                hw2_0a_9_state = hw2_0a_8;
            }
            const int32_t gu_beat_0a_6 = (int32_t)(gu_beat_0a_6_state);
            const int32_t hw2_0a_9 = (int32_t)(hw2_0a_9_state);
            gu_beat_0a_7_state = gu_beat_0a_6;
            hw2_0a_10_state = hw2_0a_9;
        }
        PipeBarrier<PIPE_ALL>();
    }
    WAIT_VEC<PIPE_S>(6);
    DataCacheCleanAndInvalid(
        tile_sched, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);
    const int32_t total_tiles = meta_out.load(0);
    const int32_t rem_tiles = Max(0, total_tiles - gid);
    const int32_t idiv_89 = rem_tiles / G;
    const int32_t idiv_90 = rem_tiles % G;
    const bool idiv_91 = idiv_90 != 0;
    const bool idiv_92 = rem_tiles < 0;
    const bool idiv_93 = G < 0;
    const bool idiv_94 = idiv_92 == idiv_93;
    const bool idiv_95 = idiv_91 && idiv_94;
    const int32_t idiv_96 = (idiv_95) ? (1) : (0);
    const int32_t n_my_tiles = idiv_89 + idiv_96;
    const int32_t head0_tiles = meta_out.load(3);
    const bool cmp_303 = H >= 2;
    int32_t enable_online_h0_4_state = 0;
    if (cmp_303) {
        const bool cmp_304 = head0_tiles > 0;
        int32_t enable_online_h0_3_state = 0;
        if (cmp_304) {
            const bool cmp_305 = (total_tiles - head0_tiles) >= G;
            int32_t enable_online_h0_2_state = 0;
            if (cmp_305) {
                enable_online_h0_2_state = 1;
            } else {
                enable_online_h0_2_state = 0;
            }
            enable_online_h0_3_state = (int32_t)(enable_online_h0_2_state);
        } else {
            enable_online_h0_3_state = 0;
        }
        enable_online_h0_4_state = (int32_t)(enable_online_h0_3_state);
    } else {
        enable_online_h0_4_state = 0;
    }
    const int32_t enable_online_h0_4 = (int32_t)(enable_online_h0_4_state);
    const int32_t max_13 = Max(0, head0_tiles - gid);
    const int32_t idiv_97 = max_13 / G;
    const int32_t idiv_98 = max_13 % G;
    const bool idiv_99 = idiv_98 != 0;
    const bool idiv_100 = max_13 < 0;
    const bool idiv_101 = G < 0;
    const bool idiv_102 = idiv_100 == idiv_101;
    const bool idiv_103 = idiv_99 && idiv_102;
    const int32_t idiv_104 = (idiv_103) ? (1) : (0);
    const int32_t h0_my_tiles = idiv_97 + idiv_104;
    if (n_my_tiles > 0) {
        const int32_t m0_g0 = tile_sched.load((gid * 4) + 2);
        const int32_t vm_g0 = tile_sched.load((gid * 4) + 3);
        const int32_t x_row_base_w0 = (gid * 2) * 256;
        const int32_t flat_e_0 = tile_sched.load(gid * 4);
        const int32_t vm0_0 = Min(128, vm_g0);
        const int32_t vm1_0 = Max(0, vm_g0 - 128);
        WAIT_VEC<PIPE_S>(0);
        ev_x_valid.wait();
        if (vm0_0 < 128) {
            set_constant_to_l1(l1_x0, (uint8_t)((uint8_t)(0)), 1024);
            set_constant_to_l1(l1_xs0, (uint8_t)((uint8_t)(0)), 64);
            PipeBarrier<PIPE_MTE2>();
        }
        const GMTensor<uint8_t> view_482 = x_ws[(x_row_base_w0 * 256)];
        gm_to_l1_nd2nz(l1_x0, view_482, vm0_0, 256, 128, 256);
        const GMTensor<uint8_t> view_483 = x_scale_ws[(x_row_base_w0 * 16)];
        gm_to_l1_mx_scale_nd2nz(l1_xs0, view_483, vm0_0, 16, 16);
        if (vm1_0 > 0) {
            if (vm1_0 < 128) {
                set_constant_to_l1(l1_x1, (uint8_t)((uint8_t)(0)), 1024);
                set_constant_to_l1(l1_xs1, (uint8_t)((uint8_t)(0)), 64);
                PipeBarrier<PIPE_MTE2>();
            }
            const int32_t add_349 = x_row_base_w0 + 128;
            const GMTensor<uint8_t> view_484 = x_ws[(add_349 * 256)];
            gm_to_l1_nd2nz(l1_x1, view_484, vm1_0, 256, 128, 256);
            const GMTensor<uint8_t> view_485 = x_scale_ws[(add_349 * 16)];
            gm_to_l1_mx_scale_nd2nz(l1_xs1, view_485, vm1_0, 16, 16);
        }
        CUBE_READY<PIPE_MTE2>(0);
        ev_x_ready.set();
        ev_w1_g_valid.wait();
        const Tensor<uint8_t, Position::L1> slot_254 = l1_w1.slot[0];
        const GMTensor<uint8_t> view_486 = w_gate_q[(flat_e_0 * 524288)];
        gm_to_l1_nd2nz(slot_254, view_486, 128, 256, 128, 256);
        const Tensor<uint8_t, Position::L1> slot_255 = l1_w1s.slot[0];
        const GMTensor<uint8_t> view_487 = w_gate_s[(flat_e_0 * 32768)];
        gm_to_l1_mx_scale_nd2nz(slot_255, view_487, 128, 16, 16);
        ev_w1_g_ready.set();
        ev_w1_u_valid.wait();
        const Tensor<uint8_t, Position::L1> slot_256 = l1_w1.slot[1];
        const GMTensor<uint8_t> view_488 = w_up_q[(flat_e_0 * 524288)];
        gm_to_l1_nd2nz(slot_256, view_488, 128, 256, 128, 256);
        const Tensor<uint8_t, Position::L1> slot_257 = l1_w1s.slot[1];
        const GMTensor<uint8_t> view_489 = w_up_s[(flat_e_0 * 32768)];
        gm_to_l1_mx_scale_nd2nz(slot_257, view_489, 128, 16, 16);
        ev_w1_u_ready.set();
        for (int32_t tile_i = 0; tile_i < n_my_tiles; tile_i += 1) {
            const int32_t tid = gid + (tile_i * G);
            const int32_t vm_60 = tile_sched.load((tid * 4) + 3);
            const bool s0_active_b = (tile_i + 1) < n_my_tiles;
            const int32_t flat_e = tile_sched.load(tid * 4);
            const int32_t vm0 = Min(128, vm_60);
            const int32_t vm1 = Max(0, vm_60 - 128);
            const bool gmm2_active_b = tile_i >= 1;
            int32_t flat_e_p_2_state = 0;
            int32_t h_row_base_r_2_state = 0;
            int32_t m0_p_2_state = 0;
            int32_t vm0_p_2_state = 0;
            int32_t vm1_p_2_state = 0;
            if (gmm2_active_b) {
                const int32_t tid_p = gid + ((tile_i - 1) * G);
                const int32_t flat_e_p_1 = tile_sched.load(tid_p * 4);
                const int32_t m0_p_1 = tile_sched.load((tid_p * 4) + 2);
                const int32_t vm_p = tile_sched.load((tid_p * 4) + 3);
                const int32_t vm0_p_1 = Min(128, vm_p);
                const int32_t vm1_p_1 = Max(0, vm_p - 128);
                const int32_t h_row_base_r_1 = ((gid * 2) + ((tile_i - 1) & 1)) * 1024;
                flat_e_p_2_state = flat_e_p_1;
                h_row_base_r_2_state = h_row_base_r_1;
                m0_p_2_state = m0_p_1;
                vm0_p_2_state = vm0_p_1;
                vm1_p_2_state = vm1_p_1;
            } else {
                flat_e_p_2_state = 0;
                h_row_base_r_2_state = 0;
                m0_p_2_state = 0;
                vm0_p_2_state = 0;
                vm1_p_2_state = 0;
            }
            const int32_t flat_e_p_2 = (int32_t)(flat_e_p_2_state);
            const int32_t h_row_base_r_2 = (int32_t)(h_row_base_r_2_state);
            const int32_t m0_p_2 = (int32_t)(m0_p_2_state);
            const int32_t vm0_p_2 = (int32_t)(vm0_p_2_state);
            const int32_t vm1_p_2 = (int32_t)(vm1_p_2_state);
            const bool vm1_p_pos_b = vm1_p_2 > 0;
            const int64_t m0_p_64 = (int64_t)(m0_p_2);
            const int64_t m1_p_64 = (int64_t)(m0_p_2 + 128);
            int32_t flat_e_n_2_state = 0;
            int32_t vm0_n_2_state = 0;
            int32_t vm1_n_2_state = 0;
            int32_t x_row_base_rn_2_state = 0;
            if (s0_active_b) {
                const int32_t tid_n = gid + ((tile_i + 1) * G);
                const int32_t flat_e_n_1 = tile_sched.load(tid_n * 4);
                const int32_t vm_n = tile_sched.load((tid_n * 4) + 3);
                const int32_t vm0_n_1 = Min(128, vm_n);
                const int32_t vm1_n_1 = Max(0, vm_n - 128);
                const int32_t x_row_base_rn_1 = ((gid * 2) + ((tile_i + 1) & 1)) * 256;
                flat_e_n_2_state = flat_e_n_1;
                vm0_n_2_state = vm0_n_1;
                vm1_n_2_state = vm1_n_1;
                x_row_base_rn_2_state = x_row_base_rn_1;
            } else {
                flat_e_n_2_state = 0;
                vm0_n_2_state = 0;
                vm1_n_2_state = 0;
                x_row_base_rn_2_state = 0;
            }
            const int32_t flat_e_n_2 = (int32_t)(flat_e_n_2_state);
            const int32_t vm0_n_2 = (int32_t)(vm0_n_2_state);
            const int32_t vm1_n_2 = (int32_t)(vm1_n_2_state);
            const int32_t x_row_base_rn_2 = (int32_t)(x_row_base_rn_2_state);
            if (gmm2_active_b) {
                if (vm1_p_pos_b) {
                    const Tensor<uint8_t, Position::L1> slot_258 = l1_w2.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_259 = l1_w2s.slot[0];
                    ev_w2_valid.wait();
                    const GMTensor<uint8_t> view_490 = w_down_q[(flat_e_p_2 * 524288)];
                    gm_to_l1_nd2nz(slot_258, view_490, 128, 256, 128, 1024);
                    const GMTensor<uint8_t> view_491 = w_down_s[(flat_e_p_2 * 32768)];
                    gm_to_l1_mx_scale_nd2nz(slot_259, view_491, 128, 16, 64);
                    ev_w2_ready.set();
                }
                WAIT_VEC<PIPE_S>(2);
                ev_hl1_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_260 = sh_l1_a0.slot[0];
                const Tensor<uint8_t, Position::L1> slot_261 = sh_l1_as0.slot[0];
                const Tensor<uint8_t, Position::L1> slot_262 = sh_l1_a1.slot[0];
                const Tensor<uint8_t, Position::L1> slot_263 = sh_l1_as1.slot[0];
                if (vm0_p_2 < 128) {
                    set_constant_to_l1(slot_260, (uint8_t)((uint8_t)(0)), 1024);
                    set_constant_to_l1(slot_261, (uint8_t)((uint8_t)(0)), 64);
                    PipeBarrier<PIPE_MTE2>();
                }
                const GMTensor<uint8_t> view_492 = h_ws[(h_row_base_r_2 * 256)];
                gm_to_l1_nd2nz(slot_260, view_492, vm0_p_2, 256, 128, 256);
                const GMTensor<uint8_t> view_493 = h_scale_ws[(h_row_base_r_2 * 16)];
                gm_to_l1_mx_scale_nd2nz(slot_261, view_493, vm0_p_2, 16, 16);
                if (vm1_p_2 > 0) {
                    if (vm1_p_2 < 128) {
                        set_constant_to_l1(slot_262, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(slot_263, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const int32_t add_372 = h_row_base_r_2 + 128;
                    const GMTensor<uint8_t> view_494 = h_ws[(add_372 * 256)];
                    gm_to_l1_nd2nz(slot_262, view_494, vm1_p_2, 256, 128, 256);
                    const GMTensor<uint8_t> view_495 = h_scale_ws[(add_372 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_263, view_495, vm1_p_2, 16, 16);
                }
                ev_hl1_ready.set();
            }
            ev_x_ready.wait();
            ev_l0ax_valid.wait();
            l1_to_l0_mx<false>(l0a_x0_lo_fp4, l1_x0_lo, l1_xs0, 128, 512, 128, 256);
            l1_to_l0_mx<false>(l0a_x0_hi_fp4, l1_x0_hi, l1_xs0[128], 128, 512, 128, 256);
            ev_l0ax_ready.set();
            ev_w1_g_ready.wait();
            ev_l0b0_valid.wait();
            const Tensor<uint8_t, Position::L1> slot_264 = l1_w1s.slot[0];
            l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_264, 128, 512, 128, 256);
            ev_l0b0_ready.set();
            ev_l0ax_ready.wait();
            const Tensor<uint8_t, Position::L1> slot_265 = sh_l1_as0.slot[0];
            const Tensor<uint8_t, Position::L1> slot_266 = sh_l1_as1.slot[0];
            const Tensor<uint8_t, Position::L1> slot_267 = sh_l1_as0.slot[1];
            const Tensor<uint8_t, Position::L1> slot_268 = sh_l1_as1.slot[1];
            const Tensor<uint8_t, Position::L1> slot_269 = sh_l1_ws0.slot[0];
            const Tensor<uint8_t, Position::L1> slot_270 = sh_l1_ws1.slot[0];
            const Tensor<uint8_t, Position::L1> slot_271 = sh_l1_ws0.slot[1];
            const Tensor<uint8_t, Position::L1> slot_272 = sh_l1_ws1.slot[1];
            if (gmm2_active_b) {
                if (vm1_p_pos_b) {
                    const Tensor<uint8_t, Position::L1> slot_273 = l1_w2.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_274 = l1_w2s.slot[0];
                    const bool vm1_pos_b = vm1 > 0;
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_275 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_275[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_276 = l1_w1.slot[0];
                    const GMTensor<uint8_t> view_496 = w_gate_q[((flat_e * 524288) + 32768)];
                    gm_to_l1_nd2nz(slot_276, view_496, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_277 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_497 = w_gate_s[((flat_e * 32768) + 2048)];
                    gm_to_l1_mx_scale_nd2nz(slot_277, view_497, 128, 16, 16);
                    ev_w1_g_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w2_ready.wait();
                    ev_l0b1_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_274, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_278 = ub_cv_g.slot[0];
                    const Tensor<half, Position::UB> view_498 = ub_cv_g.slot[0].as<half>();
                    l0c_to_ub(view_498, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_hl1_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_0, slot_265, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_274[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_w2_valid.wait();
                    const GMTensor<uint8_t> view_499 = w_down_q[((flat_e_p_2 * 524288) + 256)];
                    gm_to_l1_nd2nz(slot_273, view_499, 128, 256, 128, 1024);
                    const GMTensor<uint8_t> view_500 = w_down_s[((flat_e_p_2 * 32768) + 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_274, view_500, 128, 16, 64);
                    ev_w2_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_279 = ub_cv_g.slot[0];
                        const Tensor<half, Position::UB> view_501 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_501, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_0, slot_266, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_280 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_280, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_c0_valid.wait();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, true);
                    ev_l0ah0_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_281 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_281[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_282 = l1_w1.slot[1];
                    const GMTensor<uint8_t> view_502 = w_up_q[((flat_e * 524288) + 32768)];
                    gm_to_l1_nd2nz(slot_282, view_502, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_283 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_503 = w_up_s[((flat_e * 32768) + 2048)];
                    gm_to_l1_mx_scale_nd2nz(slot_283, view_503, 128, 16, 16);
                    ev_w1_u_ready.set();
                    ev_c1_valid.wait();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_0, 128, 128, 256, true);
                    ev_l0b1_valid.set();
                    ev_l0ah1_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_0, slot_265[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_284 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_284, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_285 = ub_cv_u.slot[0];
                    const Tensor<half, Position::UB> view_504 = ub_cv_u.slot[0].as<half>();
                    l0c_to_ub(view_504, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_286 = ub_cv_u.slot[0];
                        const Tensor<half, Position::UB> view_505 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_505, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_0, slot_266[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    const Tensor<uint8_t, Position::L1> slot_287 = sh_l1_a0.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_288 = sh_l1_as0.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_289 = sh_l1_a1.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_290 = sh_l1_as1.slot[1];
                    const bool cmp_318 = vm0_p_2 < 128;
                    if (cmp_318) {
                        set_constant_to_l1(slot_287, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(slot_288, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const int32_t add_381 = h_row_base_r_2 + 256;
                    const GMTensor<uint8_t> view_506 = h_ws[(add_381 * 256)];
                    gm_to_l1_nd2nz(slot_287, view_506, vm0_p_2, 256, 128, 256);
                    const GMTensor<uint8_t> view_507 = h_scale_ws[(add_381 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_288, view_507, vm0_p_2, 16, 16);
                    const bool cmp_319 = vm1_p_2 > 0;
                    if (cmp_319) {
                        if (vm1_p_2 < 128) {
                            set_constant_to_l1(slot_289, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(slot_290, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const int32_t add_388 = add_381 + 128;
                        const GMTensor<uint8_t> view_508 = h_ws[(add_388 * 256)];
                        gm_to_l1_nd2nz(slot_289, view_508, vm1_p_2, 256, 128, 256);
                        const GMTensor<uint8_t> view_509 = h_scale_ws[(add_388 * 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_290, view_509, vm1_p_2, 16, 16);
                    }
                    CUBE_READY<PIPE_MTE2>(2);
                    ev_hl1_ready.set();
                    const Tensor<uint8_t, Position::L1> slot_291 = l1_w2.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_292 = l1_w2s.slot[0];
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_293 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_293[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_294 = l1_w1.slot[0];
                    const GMTensor<uint8_t> view_510 = w_gate_q[((flat_e * 524288) + 65536)];
                    gm_to_l1_nd2nz(slot_294, view_510, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_295 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_511 = w_gate_s[((flat_e * 32768) + 4096)];
                    gm_to_l1_mx_scale_nd2nz(slot_295, view_511, 128, 16, 16);
                    ev_w1_g_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w2_ready.wait();
                    ev_l0b1_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_292, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_296 = ub_cv_g.slot[1];
                    const Tensor<half, Position::UB> view_512 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_512, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_hl1_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_1, slot_267, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_292[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_w2_valid.wait();
                    const GMTensor<uint8_t> view_513 = w_down_q[((flat_e_p_2 * 524288) + 512)];
                    gm_to_l1_nd2nz(slot_291, view_513, 128, 256, 128, 1024);
                    const GMTensor<uint8_t> view_514 = w_down_s[((flat_e_p_2 * 32768) + 32)];
                    gm_to_l1_mx_scale_nd2nz(slot_292, view_514, 128, 16, 64);
                    ev_w2_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_297 = ub_cv_g.slot[1];
                        const Tensor<half, Position::UB> view_515 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_515, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_1, slot_268, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_298 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_298, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_299 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_299[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_300 = l1_w1.slot[1];
                    const GMTensor<uint8_t> view_516 = w_up_q[((flat_e * 524288) + 65536)];
                    gm_to_l1_nd2nz(slot_300, view_516, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_301 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_517 = w_up_s[((flat_e * 32768) + 4096)];
                    gm_to_l1_mx_scale_nd2nz(slot_301, view_517, 128, 16, 16);
                    ev_w1_u_ready.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0ah1_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_1, slot_267[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_302 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_302, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_303 = ub_cv_u.slot[1];
                    const Tensor<half, Position::UB> view_518 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_518, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_304 = ub_cv_u.slot[1];
                        const Tensor<half, Position::UB> view_519 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_519, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_1, slot_268[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    WAIT_VEC<PIPE_S>(2);
                    const Tensor<uint8_t, Position::L1> slot_305 = sh_l1_w0.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_306 = sh_l1_ws0.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_307 = sh_l1_w1.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_308 = sh_l1_ws1.slot[0];
                    if (cmp_318) {
                        set_constant_to_l1(slot_305, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(slot_306, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const int32_t add_397 = h_row_base_r_2 + 512;
                    const GMTensor<uint8_t> view_520 = h_ws[(add_397 * 256)];
                    gm_to_l1_nd2nz(slot_305, view_520, vm0_p_2, 256, 128, 256);
                    const GMTensor<uint8_t> view_521 = h_scale_ws[(add_397 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_306, view_521, vm0_p_2, 16, 16);
                    if (cmp_319) {
                        if (vm1_p_2 < 128) {
                            set_constant_to_l1(slot_307, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(slot_308, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const int32_t add_404 = add_397 + 128;
                        const GMTensor<uint8_t> view_522 = h_ws[(add_404 * 256)];
                        gm_to_l1_nd2nz(slot_307, view_522, vm1_p_2, 256, 128, 256);
                        const GMTensor<uint8_t> view_523 = h_scale_ws[(add_404 * 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_308, view_523, vm1_p_2, 16, 16);
                    }
                    ev_hl1_ready.set();
                    const Tensor<uint8_t, Position::L1> slot_309 = l1_w2.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_310 = l1_w2s.slot[0];
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_311 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_311[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_312 = l1_w1.slot[0];
                    const GMTensor<uint8_t> view_524 = w_gate_q[((flat_e * 524288) + 98304)];
                    gm_to_l1_nd2nz(slot_312, view_524, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_313 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_525 = w_gate_s[((flat_e * 32768) + 6144)];
                    gm_to_l1_mx_scale_nd2nz(slot_313, view_525, 128, 16, 16);
                    ev_w1_g_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w2_ready.wait();
                    ev_l0b1_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_310, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_314 = ub_cv_g.slot[0];
                    const Tensor<half, Position::UB> view_526 = ub_cv_g.slot[0].as<half>();
                    l0c_to_ub(view_526, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_hl1_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_2, slot_269, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_310[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_w2_valid.wait();
                    const GMTensor<uint8_t> view_527 = w_down_q[((flat_e_p_2 * 524288) + 768)];
                    gm_to_l1_nd2nz(slot_309, view_527, 128, 256, 128, 1024);
                    const GMTensor<uint8_t> view_528 = w_down_s[((flat_e_p_2 * 32768) + 48)];
                    gm_to_l1_mx_scale_nd2nz(slot_310, view_528, 128, 16, 64);
                    ev_w2_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_315 = ub_cv_g.slot[0];
                        const Tensor<half, Position::UB> view_529 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_529, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_2, slot_270, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_316 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_316, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_317 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_317[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_318 = l1_w1.slot[1];
                    const GMTensor<uint8_t> view_530 = w_up_q[((flat_e * 524288) + 98304)];
                    gm_to_l1_nd2nz(slot_318, view_530, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_319 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_531 = w_up_s[((flat_e * 32768) + 6144)];
                    gm_to_l1_mx_scale_nd2nz(slot_319, view_531, 128, 16, 16);
                    ev_w1_u_ready.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0ah1_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_2, slot_269[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_320 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_320, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_321 = ub_cv_u.slot[0];
                    const Tensor<half, Position::UB> view_532 = ub_cv_u.slot[0].as<half>();
                    l0c_to_ub(view_532, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_322 = ub_cv_u.slot[0];
                        const Tensor<half, Position::UB> view_533 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_533, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_2, slot_270[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    const Tensor<uint8_t, Position::L1> slot_323 = sh_l1_w0.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_324 = sh_l1_ws0.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_325 = sh_l1_w1.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_326 = sh_l1_ws1.slot[1];
                    if (cmp_318) {
                        set_constant_to_l1(slot_323, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(slot_324, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const int32_t add_413 = h_row_base_r_2 + 768;
                    const GMTensor<uint8_t> view_534 = h_ws[(add_413 * 256)];
                    gm_to_l1_nd2nz(slot_323, view_534, vm0_p_2, 256, 128, 256);
                    const GMTensor<uint8_t> view_535 = h_scale_ws[(add_413 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_324, view_535, vm0_p_2, 16, 16);
                    if (cmp_319) {
                        if (vm1_p_2 < 128) {
                            set_constant_to_l1(slot_325, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(slot_326, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const int32_t add_420 = add_413 + 128;
                        const GMTensor<uint8_t> view_536 = h_ws[(add_420 * 256)];
                        gm_to_l1_nd2nz(slot_325, view_536, vm1_p_2, 256, 128, 256);
                        const GMTensor<uint8_t> view_537 = h_scale_ws[(add_420 * 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_326, view_537, vm1_p_2, 16, 16);
                    }
                    CUBE_READY<PIPE_MTE2>(2);
                    ev_hl1_ready.set();
                    const Tensor<uint8_t, Position::L1> slot_327 = l1_w2.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_328 = l1_w2s.slot[0];
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_329 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_329[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_330 = l1_w1.slot[0];
                    const GMTensor<uint8_t> view_538 = w_gate_q[((flat_e * 524288) + 131072)];
                    gm_to_l1_nd2nz(slot_330, view_538, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_331 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_539 = w_gate_s[((flat_e * 32768) + 8192)];
                    gm_to_l1_mx_scale_nd2nz(slot_331, view_539, 128, 16, 16);
                    ev_w1_g_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w2_ready.wait();
                    ev_l0b1_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_328, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_332 = ub_cv_g.slot[1];
                    const Tensor<half, Position::UB> view_540 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_540, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_hl1_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_3, slot_271, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_328[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_w2_valid.wait();
                    const GMTensor<uint8_t> view_541 = w_down_q[((flat_e_p_2 * 524288) + 131072)];
                    gm_to_l1_nd2nz(slot_327, view_541, 128, 256, 128, 1024);
                    const GMTensor<uint8_t> view_542 = w_down_s[((flat_e_p_2 * 32768) + 8192)];
                    gm_to_l1_mx_scale_nd2nz(slot_328, view_542, 128, 16, 64);
                    ev_w2_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_333 = ub_cv_g.slot[1];
                        const Tensor<half, Position::UB> view_543 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_543, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_3, slot_272, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_334 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_334, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_335 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_335[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_336 = l1_w1.slot[1];
                    const GMTensor<uint8_t> view_544 = w_up_q[((flat_e * 524288) + 131072)];
                    gm_to_l1_nd2nz(slot_336, view_544, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_337 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_545 = w_up_s[((flat_e * 32768) + 8192)];
                    gm_to_l1_mx_scale_nd2nz(slot_337, view_545, 128, 16, 16);
                    ev_w1_u_ready.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0ah1_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_3, slot_271[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_338 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_338, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_339 = ub_cv_u.slot[1];
                    const Tensor<half, Position::UB> view_546 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_546, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_340 = ub_cv_u.slot[1];
                        const Tensor<half, Position::UB> view_547 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_547, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_3, slot_272[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_c0_ready.set();
                    ev_c0_ready.wait();
                    const GMTensor<bfloat16_t> view_548 = sorted_output[(m0_p_64 * 512)];
                    l0c_to_gm_nz2nd(view_548, l0c0, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                    ev_c0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    ev_c1_ready.set();
                    ev_c1_ready.wait();
                    const GMTensor<bfloat16_t> view_549 = sorted_output[(m1_p_64 * 512)];
                    l0c_to_gm_nz2nd(view_549, l0c1, vm1_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c1_valid.set();
                    for (int32_t sw_pass = 1; sw_pass < 3; sw_pass += 1) {
                        const int32_t sw_col = sw_pass * 128;
                        const int32_t j_base = sw_pass * 4;
                        const Tensor<uint8_t, Position::L1> slot_341 = l1_w2.slot[0];
                        const Tensor<uint8_t, Position::L1> slot_342 = l1_w2s.slot[0];
                        const int32_t mul_141 = (j_base + 1) * 128;
                        const bool vm1_pos_b_4 = vm1 > 0;
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_4) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                        }
                        ev_l0b3_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_343 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_343[128], 128, 512, 128, 256);
                        ev_w1_g_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_g_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_344 = l1_w1.slot[0];
                        const GMTensor<uint8_t> view_550 = w_gate_q[((flat_e * 524288) + (mul_141 * 256))];
                        gm_to_l1_nd2nz(slot_344, view_550, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_345 = l1_w1s.slot[0];
                        const GMTensor<uint8_t> view_551 = w_gate_s[((flat_e * 32768) + (mul_141 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_345, view_551, 128, 16, 16);
                        ev_w1_g_ready.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah0_ready.wait();
                            ev_c3_valid.wait();
                            mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                            ev_l0ah0_valid.set();
                        }
                        ev_l0b0_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_valid.wait();
                            l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                            ev_l0ah1_ready.set();
                        }
                        ev_w2_ready.wait();
                        ev_l0b1_valid.wait();
                        l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_342, 128, 512, 128, 256);
                        ev_l0b1_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_346 = ub_cv_g.slot[0];
                        const Tensor<half, Position::UB> view_552 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_552, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_0, slot_265, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0b2_valid.wait();
                        l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_342[128], 128, 512, 128, 256);
                        ev_w2_valid.set();
                        ev_l0b2_ready.set();
                        ev_w2_valid.wait();
                        const int32_t add_434 = sw_col + 128;
                        const GMTensor<uint8_t> view_553 = w_down_q[(((flat_e_p_2 * 524288) + (sw_col * 1024)) + 256)];
                        gm_to_l1_nd2nz(slot_341, view_553, 128, 256, 128, 1024);
                        const GMTensor<uint8_t> view_554 = w_down_s[(((flat_e_p_2 * 32768) + (sw_col * 64)) + 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_342, view_554, 128, 16, 64);
                        ev_w2_ready.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                            ev_c3_ready.set();
                            ev_l0ah1_valid.set();
                        }
                        ev_l0b3_valid.set();
                        if (vm1_pos_b_4) {
                            ev_c3_ready.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_347 = ub_cv_g.slot[0];
                            const Tensor<half, Position::UB> view_555 = ub_cv_g.slot[0].as<half>();
                            l0c_to_ub(view_555, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_0, slot_266, 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_w1_u_ready.wait();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_348 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_348, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_c0_valid.wait();
                        ev_l0ah0_ready.wait();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                        }
                        ev_l0b3_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_349 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_349[128], 128, 512, 128, 256);
                        ev_w1_u_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_u_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_350 = l1_w1.slot[1];
                        const GMTensor<uint8_t> view_556 = w_up_q[((flat_e * 524288) + (mul_141 * 256))];
                        gm_to_l1_nd2nz(slot_350, view_556, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_351 = l1_w1s.slot[1];
                        const GMTensor<uint8_t> view_557 = w_up_s[((flat_e * 32768) + (mul_141 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_351, view_557, 128, 16, 16);
                        ev_w1_u_ready.set();
                        ev_c1_valid.wait();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_0, 128, 128, 256, true);
                        ev_l0b1_valid.set();
                        ev_l0ah1_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_valid.wait();
                            l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                            ev_l0ah1_ready.set();
                        }
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_4) {
                            ev_l0ah0_ready.wait();
                            ev_c3_valid.wait();
                            mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                            ev_l0ah0_valid.set();
                        }
                        ev_l0b0_valid.set();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_0, slot_265[128], 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_w1_g_ready.wait();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_352 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_352, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_353 = ub_cv_u.slot[0];
                        const Tensor<half, Position::UB> view_558 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_558, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                            ev_c3_ready.set();
                            ev_l0ah1_valid.set();
                        }
                        ev_l0b3_valid.set();
                        if (vm1_pos_b_4) {
                            ev_c3_ready.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_354 = ub_cv_u.slot[0];
                            const Tensor<half, Position::UB> view_559 = ub_cv_u.slot[0].as<half>();
                            l0c_to_ub(view_559, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        CUBE_READY<PIPE_FIX>(1);
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_0, slot_266[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0b2_valid.set();
                        ev_l0ah1_valid.set();
                        const Tensor<uint8_t, Position::L1> slot_355 = l1_w2.slot[0];
                        const Tensor<uint8_t, Position::L1> slot_356 = l1_w2s.slot[0];
                        const int32_t mul_142 = (j_base + 2) * 128;
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_4) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                        }
                        ev_l0b3_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_357 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_357[128], 128, 512, 128, 256);
                        ev_w1_g_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_g_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_358 = l1_w1.slot[0];
                        const GMTensor<uint8_t> view_560 = w_gate_q[((flat_e * 524288) + (mul_142 * 256))];
                        gm_to_l1_nd2nz(slot_358, view_560, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_359 = l1_w1s.slot[0];
                        const GMTensor<uint8_t> view_561 = w_gate_s[((flat_e * 32768) + (mul_142 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_359, view_561, 128, 16, 16);
                        ev_w1_g_ready.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah0_ready.wait();
                            ev_c3_valid.wait();
                            mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                            ev_l0ah0_valid.set();
                        }
                        ev_l0b0_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_valid.wait();
                            l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                            ev_l0ah1_ready.set();
                        }
                        ev_w2_ready.wait();
                        ev_l0b1_valid.wait();
                        l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_356, 128, 512, 128, 256);
                        ev_l0b1_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_360 = ub_cv_g.slot[1];
                        const Tensor<half, Position::UB> view_562 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_562, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_1, slot_267, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0b2_valid.wait();
                        l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_356[128], 128, 512, 128, 256);
                        ev_w2_valid.set();
                        ev_l0b2_ready.set();
                        ev_w2_valid.wait();
                        const GMTensor<uint8_t> view_563 = w_down_q[(((flat_e_p_2 * 524288) + (sw_col * 1024)) + 512)];
                        gm_to_l1_nd2nz(slot_355, view_563, 128, 256, 128, 1024);
                        const GMTensor<uint8_t> view_564 = w_down_s[(((flat_e_p_2 * 32768) + (sw_col * 64)) + 32)];
                        gm_to_l1_mx_scale_nd2nz(slot_356, view_564, 128, 16, 64);
                        ev_w2_ready.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                            ev_c3_ready.set();
                            ev_l0ah1_valid.set();
                        }
                        ev_l0b3_valid.set();
                        if (vm1_pos_b_4) {
                            ev_c3_ready.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_361 = ub_cv_g.slot[1];
                            const Tensor<half, Position::UB> view_565 = ub_cv_g.slot[1].as<half>();
                            l0c_to_ub(view_565, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_1, slot_268, 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_w1_u_ready.wait();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_362 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_362, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                        }
                        ev_l0b3_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_363 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_363[128], 128, 512, 128, 256);
                        ev_w1_u_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_u_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_364 = l1_w1.slot[1];
                        const GMTensor<uint8_t> view_566 = w_up_q[((flat_e * 524288) + (mul_142 * 256))];
                        gm_to_l1_nd2nz(slot_364, view_566, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_365 = l1_w1s.slot[1];
                        const GMTensor<uint8_t> view_567 = w_up_s[((flat_e * 32768) + (mul_142 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_365, view_567, 128, 16, 16);
                        ev_w1_u_ready.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                        ev_l0b1_valid.set();
                        ev_l0ah1_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_valid.wait();
                            l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                            ev_l0ah1_ready.set();
                        }
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_4) {
                            ev_l0ah0_ready.wait();
                            ev_c3_valid.wait();
                            mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                            ev_l0ah0_valid.set();
                        }
                        ev_l0b0_valid.set();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_1, slot_267[128], 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_w1_g_ready.wait();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_366 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_366, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_367 = ub_cv_u.slot[1];
                        const Tensor<half, Position::UB> view_568 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_568, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                            ev_c3_ready.set();
                            ev_l0ah1_valid.set();
                        }
                        ev_l0b3_valid.set();
                        if (vm1_pos_b_4) {
                            ev_c3_ready.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_368 = ub_cv_u.slot[1];
                            const Tensor<half, Position::UB> view_569 = ub_cv_u.slot[1].as<half>();
                            l0c_to_ub(view_569, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        CUBE_READY<PIPE_FIX>(1);
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_1, slot_268[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0b2_valid.set();
                        ev_l0ah1_valid.set();
                        const Tensor<uint8_t, Position::L1> slot_369 = l1_w2.slot[0];
                        const Tensor<uint8_t, Position::L1> slot_370 = l1_w2s.slot[0];
                        const int32_t mul_143 = (j_base + 3) * 128;
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_4) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                        }
                        ev_l0b3_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_371 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_371[128], 128, 512, 128, 256);
                        ev_w1_g_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_g_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_372 = l1_w1.slot[0];
                        const GMTensor<uint8_t> view_570 = w_gate_q[((flat_e * 524288) + (mul_143 * 256))];
                        gm_to_l1_nd2nz(slot_372, view_570, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_373 = l1_w1s.slot[0];
                        const GMTensor<uint8_t> view_571 = w_gate_s[((flat_e * 32768) + (mul_143 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_373, view_571, 128, 16, 16);
                        ev_w1_g_ready.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah0_ready.wait();
                            ev_c3_valid.wait();
                            mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                            ev_l0ah0_valid.set();
                        }
                        ev_l0b0_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_valid.wait();
                            l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                            ev_l0ah1_ready.set();
                        }
                        ev_w2_ready.wait();
                        ev_l0b1_valid.wait();
                        l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_370, 128, 512, 128, 256);
                        ev_l0b1_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_374 = ub_cv_g.slot[0];
                        const Tensor<half, Position::UB> view_572 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_572, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_2, slot_269, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0b2_valid.wait();
                        l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_370[128], 128, 512, 128, 256);
                        ev_w2_valid.set();
                        ev_l0b2_ready.set();
                        ev_w2_valid.wait();
                        const GMTensor<uint8_t> view_573 = w_down_q[(((flat_e_p_2 * 524288) + (sw_col * 1024)) + 768)];
                        gm_to_l1_nd2nz(slot_369, view_573, 128, 256, 128, 1024);
                        const GMTensor<uint8_t> view_574 = w_down_s[(((flat_e_p_2 * 32768) + (sw_col * 64)) + 48)];
                        gm_to_l1_mx_scale_nd2nz(slot_370, view_574, 128, 16, 64);
                        ev_w2_ready.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                            ev_c3_ready.set();
                            ev_l0ah1_valid.set();
                        }
                        ev_l0b3_valid.set();
                        if (vm1_pos_b_4) {
                            ev_c3_ready.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_375 = ub_cv_g.slot[0];
                            const Tensor<half, Position::UB> view_575 = ub_cv_g.slot[0].as<half>();
                            l0c_to_ub(view_575, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_2, slot_270, 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_w1_u_ready.wait();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_376 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_376, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                        }
                        ev_l0b3_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_377 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_377[128], 128, 512, 128, 256);
                        ev_w1_u_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_u_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_378 = l1_w1.slot[1];
                        const GMTensor<uint8_t> view_576 = w_up_q[((flat_e * 524288) + (mul_143 * 256))];
                        gm_to_l1_nd2nz(slot_378, view_576, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_379 = l1_w1s.slot[1];
                        const GMTensor<uint8_t> view_577 = w_up_s[((flat_e * 32768) + (mul_143 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_379, view_577, 128, 16, 16);
                        ev_w1_u_ready.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                        ev_l0b1_valid.set();
                        ev_l0ah1_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_valid.wait();
                            l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                            ev_l0ah1_ready.set();
                        }
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_4) {
                            ev_l0ah0_ready.wait();
                            ev_c3_valid.wait();
                            mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                            ev_l0ah0_valid.set();
                        }
                        ev_l0b0_valid.set();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_2, slot_269[128], 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_w1_g_ready.wait();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_380 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_380, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_381 = ub_cv_u.slot[0];
                        const Tensor<half, Position::UB> view_578 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_578, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                            ev_c3_ready.set();
                            ev_l0ah1_valid.set();
                        }
                        ev_l0b3_valid.set();
                        if (vm1_pos_b_4) {
                            ev_c3_ready.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_382 = ub_cv_u.slot[0];
                            const Tensor<half, Position::UB> view_579 = ub_cv_u.slot[0].as<half>();
                            l0c_to_ub(view_579, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        CUBE_READY<PIPE_FIX>(1);
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_2, slot_270[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0b2_valid.set();
                        ev_l0ah1_valid.set();
                        const Tensor<uint8_t, Position::L1> slot_383 = l1_w2.slot[0];
                        const Tensor<uint8_t, Position::L1> slot_384 = l1_w2s.slot[0];
                        const int32_t mul_144 = (j_base + 4) * 128;
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_4) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                        }
                        ev_l0b3_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_385 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_385[128], 128, 512, 128, 256);
                        ev_w1_g_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_g_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_386 = l1_w1.slot[0];
                        const GMTensor<uint8_t> view_580 = w_gate_q[((flat_e * 524288) + (mul_144 * 256))];
                        gm_to_l1_nd2nz(slot_386, view_580, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_387 = l1_w1s.slot[0];
                        const GMTensor<uint8_t> view_581 = w_gate_s[((flat_e * 32768) + (mul_144 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_387, view_581, 128, 16, 16);
                        ev_w1_g_ready.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah0_ready.wait();
                            ev_c3_valid.wait();
                            mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                            ev_l0ah0_valid.set();
                        }
                        ev_l0b0_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_valid.wait();
                            l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                            ev_l0ah1_ready.set();
                        }
                        ev_w2_ready.wait();
                        ev_l0b1_valid.wait();
                        l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_384, 128, 512, 128, 256);
                        ev_l0b1_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_388 = ub_cv_g.slot[1];
                        const Tensor<half, Position::UB> view_582 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_582, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_3, slot_271, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0b2_valid.wait();
                        l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_384[128], 128, 512, 128, 256);
                        ev_w2_valid.set();
                        ev_l0b2_ready.set();
                        ev_w2_valid.wait();
                        const GMTensor<uint8_t> view_583 = w_down_q[((flat_e_p_2 * 524288) + (add_434 * 1024))];
                        gm_to_l1_nd2nz(slot_383, view_583, 128, 256, 128, 1024);
                        const GMTensor<uint8_t> view_584 = w_down_s[((flat_e_p_2 * 32768) + (add_434 * 64))];
                        gm_to_l1_mx_scale_nd2nz(slot_384, view_584, 128, 16, 64);
                        ev_w2_ready.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                            ev_c3_ready.set();
                            ev_l0ah1_valid.set();
                        }
                        ev_l0b3_valid.set();
                        if (vm1_pos_b_4) {
                            ev_c3_ready.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_389 = ub_cv_g.slot[1];
                            const Tensor<half, Position::UB> view_585 = ub_cv_g.slot[1].as<half>();
                            l0c_to_ub(view_585, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_3, slot_272, 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_w1_u_ready.wait();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_390 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_390, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                        }
                        ev_l0b3_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_391 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_391[128], 128, 512, 128, 256);
                        ev_w1_u_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_u_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_392 = l1_w1.slot[1];
                        const GMTensor<uint8_t> view_586 = w_up_q[((flat_e * 524288) + (mul_144 * 256))];
                        gm_to_l1_nd2nz(slot_392, view_586, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_393 = l1_w1s.slot[1];
                        const GMTensor<uint8_t> view_587 = w_up_s[((flat_e * 32768) + (mul_144 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_393, view_587, 128, 16, 16);
                        ev_w1_u_ready.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                        ev_l0b1_valid.set();
                        ev_l0ah1_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_valid.wait();
                            l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                            ev_l0ah1_ready.set();
                        }
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_4) {
                            ev_l0ah0_ready.wait();
                            ev_c3_valid.wait();
                            mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                            ev_l0ah0_valid.set();
                        }
                        ev_l0b0_valid.set();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_3, slot_271[128], 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_w1_g_ready.wait();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_394 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_394, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_395 = ub_cv_u.slot[1];
                        const Tensor<half, Position::UB> view_588 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_588, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        if (vm1_pos_b_4) {
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                            ev_c3_ready.set();
                            ev_l0ah1_valid.set();
                        }
                        ev_l0b3_valid.set();
                        if (vm1_pos_b_4) {
                            ev_c3_ready.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_396 = ub_cv_u.slot[1];
                            const Tensor<half, Position::UB> view_589 = ub_cv_u.slot[1].as<half>();
                            l0c_to_ub(view_589, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        CUBE_READY<PIPE_FIX>(1);
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_3, slot_272[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        ev_c0_ready.set();
                        ev_c0_ready.wait();
                        const GMTensor<bfloat16_t> view_590 = sorted_output[((m0_p_64 * 512) + sw_col)];
                        l0c_to_gm_nz2nd(view_590, l0c0, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                        ev_c0_valid.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0b2_valid.set();
                        ev_l0ah1_valid.set();
                        ev_c1_ready.set();
                        ev_c1_ready.wait();
                        const GMTensor<bfloat16_t> view_591 = sorted_output[((m1_p_64 * 512) + sw_col)];
                        l0c_to_gm_nz2nd(
                            view_591, l0c1, vm1_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c1_valid.set();
                    }
                    const Tensor<uint8_t, Position::L1> slot_397 = l1_w2.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_398 = l1_w2s.slot[0];
                    const bool vm1_pos_b_8 = vm1 > 0;
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_8) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_399 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_399[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_400 = l1_w1.slot[0];
                    const GMTensor<uint8_t> view_592 = w_gate_q[((flat_e * 524288) + 425984)];
                    gm_to_l1_nd2nz(slot_400, view_592, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_401 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_593 = w_gate_s[((flat_e * 32768) + 26624)];
                    gm_to_l1_mx_scale_nd2nz(slot_401, view_593, 128, 16, 16);
                    ev_w1_g_ready.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w2_ready.wait();
                    ev_l0b1_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_398, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_402 = ub_cv_g.slot[0];
                    const Tensor<half, Position::UB> view_594 = ub_cv_g.slot[0].as<half>();
                    l0c_to_ub(view_594, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_0, slot_265, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_398[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_w2_valid.wait();
                    const GMTensor<uint8_t> view_595 = w_down_q[(((flat_e_p_2 * 524288) + 393216) + 256)];
                    gm_to_l1_nd2nz(slot_397, view_595, 128, 256, 128, 1024);
                    const GMTensor<uint8_t> view_596 = w_down_s[(((flat_e_p_2 * 32768) + 24576) + 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_398, view_596, 128, 16, 64);
                    ev_w2_ready.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b_8) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_403 = ub_cv_g.slot[0];
                        const Tensor<half, Position::UB> view_597 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_597, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_0, slot_266, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_404 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_404, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_c0_valid.wait();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, true);
                    ev_l0ah0_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_405 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_405[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_406 = l1_w1.slot[1];
                    const GMTensor<uint8_t> view_598 = w_up_q[((flat_e * 524288) + 425984)];
                    gm_to_l1_nd2nz(slot_406, view_598, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_407 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_599 = w_up_s[((flat_e * 32768) + 26624)];
                    gm_to_l1_mx_scale_nd2nz(slot_407, view_599, 128, 16, 16);
                    ev_w1_u_ready.set();
                    ev_c1_valid.wait();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_0, 128, 128, 256, true);
                    ev_l0b1_valid.set();
                    ev_l0ah1_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_8) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_0, slot_265[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_408 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_408, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_409 = ub_cv_u.slot[0];
                    const Tensor<half, Position::UB> view_600 = ub_cv_u.slot[0].as<half>();
                    l0c_to_ub(view_600, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b_8) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_410 = ub_cv_u.slot[0];
                        const Tensor<half, Position::UB> view_601 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_601, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_0, slot_266[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    const Tensor<uint8_t, Position::L1> slot_411 = l1_w2.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_412 = l1_w2s.slot[0];
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_8) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_413 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_413[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_414 = l1_w1.slot[0];
                    const GMTensor<uint8_t> view_602 = w_gate_q[((flat_e * 524288) + 458752)];
                    gm_to_l1_nd2nz(slot_414, view_602, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_415 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_603 = w_gate_s[((flat_e * 32768) + 28672)];
                    gm_to_l1_mx_scale_nd2nz(slot_415, view_603, 128, 16, 16);
                    ev_w1_g_ready.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w2_ready.wait();
                    ev_l0b1_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_412, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_416 = ub_cv_g.slot[1];
                    const Tensor<half, Position::UB> view_604 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_604, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_1, slot_267, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_412[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_w2_valid.wait();
                    const GMTensor<uint8_t> view_605 = w_down_q[(((flat_e_p_2 * 524288) + 393216) + 512)];
                    gm_to_l1_nd2nz(slot_411, view_605, 128, 256, 128, 1024);
                    const GMTensor<uint8_t> view_606 = w_down_s[(((flat_e_p_2 * 32768) + 24576) + 32)];
                    gm_to_l1_mx_scale_nd2nz(slot_412, view_606, 128, 16, 64);
                    ev_w2_ready.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b_8) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_417 = ub_cv_g.slot[1];
                        const Tensor<half, Position::UB> view_607 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_607, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_1, slot_268, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_418 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_418, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_419 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_419[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_420 = l1_w1.slot[1];
                    const GMTensor<uint8_t> view_608 = w_up_q[((flat_e * 524288) + 458752)];
                    gm_to_l1_nd2nz(slot_420, view_608, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_421 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_609 = w_up_s[((flat_e * 32768) + 28672)];
                    gm_to_l1_mx_scale_nd2nz(slot_421, view_609, 128, 16, 16);
                    ev_w1_u_ready.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0ah1_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_8) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_1, slot_267[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_422 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_422, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_423 = ub_cv_u.slot[1];
                    const Tensor<half, Position::UB> view_610 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_610, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b_8) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_424 = ub_cv_u.slot[1];
                        const Tensor<half, Position::UB> view_611 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_611, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_1, slot_268[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    const Tensor<uint8_t, Position::L1> slot_425 = l1_w2.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_426 = l1_w2s.slot[0];
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_8) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_427 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_427[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_428 = l1_w1.slot[0];
                    const GMTensor<uint8_t> view_612 = w_gate_q[((flat_e * 524288) + 491520)];
                    gm_to_l1_nd2nz(slot_428, view_612, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_429 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_613 = w_gate_s[((flat_e * 32768) + 30720)];
                    gm_to_l1_mx_scale_nd2nz(slot_429, view_613, 128, 16, 16);
                    ev_w1_g_ready.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w2_ready.wait();
                    ev_l0b1_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_426, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_430 = ub_cv_g.slot[0];
                    const Tensor<half, Position::UB> view_614 = ub_cv_g.slot[0].as<half>();
                    l0c_to_ub(view_614, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_2, slot_269, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_426[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_w2_valid.wait();
                    const GMTensor<uint8_t> view_615 = w_down_q[(((flat_e_p_2 * 524288) + 393216) + 768)];
                    gm_to_l1_nd2nz(slot_425, view_615, 128, 256, 128, 1024);
                    const GMTensor<uint8_t> view_616 = w_down_s[(((flat_e_p_2 * 32768) + 24576) + 48)];
                    gm_to_l1_mx_scale_nd2nz(slot_426, view_616, 128, 16, 64);
                    ev_w2_ready.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b_8) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_431 = ub_cv_g.slot[0];
                        const Tensor<half, Position::UB> view_617 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_617, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_2, slot_270, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_432 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_432, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_433 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_433[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_434 = l1_w1.slot[1];
                    const GMTensor<uint8_t> view_618 = w_up_q[((flat_e * 524288) + 491520)];
                    gm_to_l1_nd2nz(slot_434, view_618, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_435 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_619 = w_up_s[((flat_e * 32768) + 30720)];
                    gm_to_l1_mx_scale_nd2nz(slot_435, view_619, 128, 16, 16);
                    ev_w1_u_ready.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0ah1_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_8) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_2, slot_269[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_436 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_436, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_437 = ub_cv_u.slot[0];
                    const Tensor<half, Position::UB> view_620 = ub_cv_u.slot[0].as<half>();
                    l0c_to_ub(view_620, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b_8) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_438 = ub_cv_u.slot[0];
                        const Tensor<half, Position::UB> view_621 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_621, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_2, slot_270[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    const Tensor<uint8_t, Position::L1> slot_440 = l1_w2s.slot[0];
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_8) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_441 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_441[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    if (s0_active_b) {
                        ev_w1_g_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_442 = l1_w1.slot[0];
                        const GMTensor<uint8_t> view_622 = w_gate_q[(flat_e_n_2 * 524288)];
                        gm_to_l1_nd2nz(slot_442, view_622, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_443 = l1_w1s.slot[0];
                        const GMTensor<uint8_t> view_623 = w_gate_s[(flat_e_n_2 * 32768)];
                        gm_to_l1_mx_scale_nd2nz(slot_443, view_623, 128, 16, 16);
                        ev_w1_g_ready.set();
                    } else {
                        ev_w1_g_valid.wait();
                        ev_w1_g_ready.set();
                    }
                    if (vm1_pos_b_8) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w2_ready.wait();
                    ev_l0b1_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_440, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_444 = ub_cv_g.slot[1];
                    const Tensor<half, Position::UB> view_624 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_624, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_3, slot_271, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_440[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b_8) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_445 = ub_cv_g.slot[1];
                        const Tensor<half, Position::UB> view_625 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_625, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_3, slot_272, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_446 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_446, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_447 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_447[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    if (s0_active_b) {
                        ev_w1_u_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_448 = l1_w1.slot[1];
                        const GMTensor<uint8_t> view_626 = w_up_q[(flat_e_n_2 * 524288)];
                        gm_to_l1_nd2nz(slot_448, view_626, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_449 = l1_w1s.slot[1];
                        const GMTensor<uint8_t> view_627 = w_up_s[(flat_e_n_2 * 32768)];
                        gm_to_l1_mx_scale_nd2nz(slot_449, view_627, 128, 16, 16);
                        ev_w1_u_ready.set();
                    } else {
                        ev_w1_u_valid.wait();
                        ev_w1_u_ready.set();
                    }
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0ah1_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_x_valid.set();
                    if (s0_active_b) {
                        WAIT_VEC<PIPE_S>(0);
                        ev_x_valid.wait();
                        if (vm0_n_2 < 128) {
                            set_constant_to_l1(l1_x0, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(l1_xs0, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const GMTensor<uint8_t> view_628 = x_ws[(x_row_base_rn_2 * 256)];
                        gm_to_l1_nd2nz(l1_x0, view_628, vm0_n_2, 256, 128, 256);
                        const GMTensor<uint8_t> view_629 = x_scale_ws[(x_row_base_rn_2 * 16)];
                        gm_to_l1_mx_scale_nd2nz(l1_xs0, view_629, vm0_n_2, 16, 16);
                        if (vm1_n_2 > 0) {
                            if (vm1_n_2 < 128) {
                                set_constant_to_l1(l1_x1, (uint8_t)((uint8_t)(0)), 1024);
                                set_constant_to_l1(l1_xs1, (uint8_t)((uint8_t)(0)), 64);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const int32_t add_466 = x_row_base_rn_2 + 128;
                            const GMTensor<uint8_t> view_630 = x_ws[(add_466 * 256)];
                            gm_to_l1_nd2nz(l1_x1, view_630, vm1_n_2, 256, 128, 256);
                            const GMTensor<uint8_t> view_631 = x_scale_ws[(add_466 * 16)];
                            gm_to_l1_mx_scale_nd2nz(l1_xs1, view_631, vm1_n_2, 16, 16);
                        }
                        CUBE_READY<PIPE_MTE2>(0);
                        ev_x_ready.set();
                    } else {
                        ev_x_valid.wait();
                        ev_x_ready.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_8) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_3, slot_271[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_450 = ub_cv_u.slot[1];
                    const Tensor<half, Position::UB> view_632 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_632, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_8) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b_8) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_451 = ub_cv_u.slot[1];
                        const Tensor<half, Position::UB> view_633 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_633, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_3, slot_272[128], 128, 512, 128, 256);
                    ev_hl1_valid.set();
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_c0_ready.set();
                    ev_c0_ready.wait();
                    const GMTensor<bfloat16_t> view_634 = sorted_output[((m0_p_64 * 512) + 384)];
                    l0c_to_gm_nz2nd(view_634, l0c0, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                    ev_c0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    ev_c1_ready.set();
                    ev_c1_ready.wait();
                    const GMTensor<bfloat16_t> view_635 = sorted_output[((m1_p_64 * 512) + 384)];
                    l0c_to_gm_nz2nd(view_635, l0c1, vm1_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c1_valid.set();
                } else {
                    ev_c0_valid.wait();
                    ev_c1_valid.wait();
                    const bool vm1_pos_b_12 = vm1 > 0;
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_12) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_452 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_452[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_453 = l1_w1.slot[0];
                    const GMTensor<uint8_t> view_636 = w_gate_q[((flat_e * 524288) + 32768)];
                    gm_to_l1_nd2nz(slot_453, view_636, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_454 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_637 = w_gate_s[((flat_e * 32768) + 2048)];
                    gm_to_l1_mx_scale_nd2nz(slot_454, view_637, 128, 16, 16);
                    ev_w1_g_ready.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_455 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_455, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_456 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_456[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_457 = l1_w1.slot[1];
                    const GMTensor<uint8_t> view_638 = w_up_q[((flat_e * 524288) + 32768)];
                    gm_to_l1_nd2nz(slot_457, view_638, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_458 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_639 = w_up_s[((flat_e * 32768) + 2048)];
                    gm_to_l1_mx_scale_nd2nz(slot_458, view_639, 128, 16, 16);
                    ev_w1_u_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_459 = ub_cv_g.slot[0];
                    const Tensor<half, Position::UB> view_640 = ub_cv_g.slot[0].as<half>();
                    l0c_to_ub(view_640, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_460 = ub_cv_g.slot[0];
                        const Tensor<half, Position::UB> view_641 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_641, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    if (vm1_pos_b_12) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_12) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_461 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_461, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_462 = ub_cv_u.slot[0];
                    const Tensor<half, Position::UB> view_642 = ub_cv_u.slot[0].as<half>();
                    l0c_to_ub(view_642, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_463 = ub_cv_u.slot[0];
                        const Tensor<half, Position::UB> view_643 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_643, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_hl1_ready.wait();
                    ev_w2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_464 = l1_w2.slot[0];
                    const GMTensor<uint8_t> view_644 = w_down_q[(flat_e_p_2 * 524288)];
                    gm_to_l1_nd2nz(slot_464, view_644, 128, 256, 128, 1024);
                    const Tensor<uint8_t, Position::L1> slot_465 = l1_w2s.slot[0];
                    const GMTensor<uint8_t> view_645 = w_down_s[(flat_e_p_2 * 32768)];
                    gm_to_l1_mx_scale_nd2nz(slot_465, view_645, 128, 16, 64);
                    const Tensor<uint8_t, Position::L1> slot_466 = l1_w2.slot[1];
                    const GMTensor<uint8_t> view_646 = w_down_q[((flat_e_p_2 * 524288) + 131072)];
                    gm_to_l1_nd2nz(slot_466, view_646, 128, 256, 128, 1024);
                    const Tensor<uint8_t, Position::L1> slot_467 = l1_w2s.slot[1];
                    const GMTensor<uint8_t> view_647 = w_down_s[((flat_e_p_2 * 32768) + 8192)];
                    gm_to_l1_mx_scale_nd2nz(slot_467, view_647, 128, 16, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_0, slot_265, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_468 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_468, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_469 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_469, 128, 512, 128, 256);
                    ev_l0b2_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, true);
                    ev_l0b1_valid.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, true);
                    ev_l0ah0_valid.set();
                    ev_l0b2_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_0, slot_265[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_470 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_470[128], 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_471 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_471[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0b2_valid.set();
                    const Tensor<uint8_t, Position::L1> slot_472 = sh_l1_a0.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_473 = sh_l1_as0.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_474 = sh_l1_a1.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_475 = sh_l1_as1.slot[1];
                    const bool cmp_330 = vm0_p_2 < 128;
                    if (cmp_330) {
                        set_constant_to_l1(slot_472, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(slot_473, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const int32_t add_474 = h_row_base_r_2 + 256;
                    const GMTensor<uint8_t> view_648 = h_ws[(add_474 * 256)];
                    gm_to_l1_nd2nz(slot_472, view_648, vm0_p_2, 256, 128, 256);
                    const GMTensor<uint8_t> view_649 = h_scale_ws[(add_474 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_473, view_649, vm0_p_2, 16, 16);
                    const bool cmp_331 = vm1_p_2 > 0;
                    if (cmp_331) {
                        if (vm1_p_2 < 128) {
                            set_constant_to_l1(slot_474, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(slot_475, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const int32_t add_481 = add_474 + 128;
                        const GMTensor<uint8_t> view_650 = h_ws[(add_481 * 256)];
                        gm_to_l1_nd2nz(slot_474, view_650, vm1_p_2, 256, 128, 256);
                        const GMTensor<uint8_t> view_651 = h_scale_ws[(add_481 * 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_475, view_651, vm1_p_2, 16, 16);
                    }
                    CUBE_READY<PIPE_MTE2>(2);
                    ev_hl1_ready.set();
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_12) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_476 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_476[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_477 = l1_w1.slot[0];
                    const GMTensor<uint8_t> view_652 = w_gate_q[((flat_e * 524288) + 65536)];
                    gm_to_l1_nd2nz(slot_477, view_652, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_478 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_653 = w_gate_s[((flat_e * 32768) + 4096)];
                    gm_to_l1_mx_scale_nd2nz(slot_478, view_653, 128, 16, 16);
                    ev_w1_g_ready.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_479 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_479, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_480 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_480[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_481 = l1_w1.slot[1];
                    const GMTensor<uint8_t> view_654 = w_up_q[((flat_e * 524288) + 65536)];
                    gm_to_l1_nd2nz(slot_481, view_654, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_482 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_655 = w_up_s[((flat_e * 32768) + 4096)];
                    gm_to_l1_mx_scale_nd2nz(slot_482, view_655, 128, 16, 16);
                    ev_w1_u_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_483 = ub_cv_g.slot[1];
                    const Tensor<half, Position::UB> view_656 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_656, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_484 = ub_cv_g.slot[1];
                        const Tensor<half, Position::UB> view_657 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_657, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    if (vm1_pos_b_12) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_12) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_485 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_485, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_486 = ub_cv_u.slot[1];
                    const Tensor<half, Position::UB> view_658 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_658, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_487 = ub_cv_u.slot[1];
                        const Tensor<half, Position::UB> view_659 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_659, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_hl1_ready.wait();
                    ev_w2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_488 = l1_w2.slot[0];
                    const GMTensor<uint8_t> view_660 = w_down_q[((flat_e_p_2 * 524288) + 256)];
                    gm_to_l1_nd2nz(slot_488, view_660, 128, 256, 128, 1024);
                    const Tensor<uint8_t, Position::L1> slot_489 = l1_w2s.slot[0];
                    const GMTensor<uint8_t> view_661 = w_down_s[((flat_e_p_2 * 32768) + 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_489, view_661, 128, 16, 64);
                    const Tensor<uint8_t, Position::L1> slot_490 = l1_w2.slot[1];
                    const GMTensor<uint8_t> view_662 = w_down_q[(((flat_e_p_2 * 524288) + 131072) + 256)];
                    gm_to_l1_nd2nz(slot_490, view_662, 128, 256, 128, 1024);
                    const Tensor<uint8_t, Position::L1> slot_491 = l1_w2s.slot[1];
                    const GMTensor<uint8_t> view_663 = w_down_s[(((flat_e_p_2 * 32768) + 8192) + 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_491, view_663, 128, 16, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_1, slot_267, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_492 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_492, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_493 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_493, 128, 512, 128, 256);
                    ev_l0b2_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0b2_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_1, slot_267[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_494 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_494[128], 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_495 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_495[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0b2_valid.set();
                    WAIT_VEC<PIPE_S>(2);
                    const Tensor<uint8_t, Position::L1> slot_496 = sh_l1_w0.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_497 = sh_l1_ws0.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_498 = sh_l1_w1.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_499 = sh_l1_ws1.slot[0];
                    if (cmp_330) {
                        set_constant_to_l1(slot_496, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(slot_497, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const int32_t add_490 = h_row_base_r_2 + 512;
                    const GMTensor<uint8_t> view_664 = h_ws[(add_490 * 256)];
                    gm_to_l1_nd2nz(slot_496, view_664, vm0_p_2, 256, 128, 256);
                    const GMTensor<uint8_t> view_665 = h_scale_ws[(add_490 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_497, view_665, vm0_p_2, 16, 16);
                    if (cmp_331) {
                        if (vm1_p_2 < 128) {
                            set_constant_to_l1(slot_498, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(slot_499, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const int32_t add_497 = add_490 + 128;
                        const GMTensor<uint8_t> view_666 = h_ws[(add_497 * 256)];
                        gm_to_l1_nd2nz(slot_498, view_666, vm1_p_2, 256, 128, 256);
                        const GMTensor<uint8_t> view_667 = h_scale_ws[(add_497 * 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_499, view_667, vm1_p_2, 16, 16);
                    }
                    ev_hl1_ready.set();
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_12) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_500 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_500[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_501 = l1_w1.slot[0];
                    const GMTensor<uint8_t> view_668 = w_gate_q[((flat_e * 524288) + 98304)];
                    gm_to_l1_nd2nz(slot_501, view_668, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_502 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_669 = w_gate_s[((flat_e * 32768) + 6144)];
                    gm_to_l1_mx_scale_nd2nz(slot_502, view_669, 128, 16, 16);
                    ev_w1_g_ready.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_503 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_503, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_504 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_504[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_505 = l1_w1.slot[1];
                    const GMTensor<uint8_t> view_670 = w_up_q[((flat_e * 524288) + 98304)];
                    gm_to_l1_nd2nz(slot_505, view_670, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_506 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_671 = w_up_s[((flat_e * 32768) + 6144)];
                    gm_to_l1_mx_scale_nd2nz(slot_506, view_671, 128, 16, 16);
                    ev_w1_u_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_507 = ub_cv_g.slot[0];
                    const Tensor<half, Position::UB> view_672 = ub_cv_g.slot[0].as<half>();
                    l0c_to_ub(view_672, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_508 = ub_cv_g.slot[0];
                        const Tensor<half, Position::UB> view_673 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_673, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    if (vm1_pos_b_12) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_12) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_509 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_509, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_510 = ub_cv_u.slot[0];
                    const Tensor<half, Position::UB> view_674 = ub_cv_u.slot[0].as<half>();
                    l0c_to_ub(view_674, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_511 = ub_cv_u.slot[0];
                        const Tensor<half, Position::UB> view_675 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_675, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_hl1_ready.wait();
                    ev_w2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_512 = l1_w2.slot[0];
                    const GMTensor<uint8_t> view_676 = w_down_q[((flat_e_p_2 * 524288) + 512)];
                    gm_to_l1_nd2nz(slot_512, view_676, 128, 256, 128, 1024);
                    const Tensor<uint8_t, Position::L1> slot_513 = l1_w2s.slot[0];
                    const GMTensor<uint8_t> view_677 = w_down_s[((flat_e_p_2 * 32768) + 32)];
                    gm_to_l1_mx_scale_nd2nz(slot_513, view_677, 128, 16, 64);
                    const Tensor<uint8_t, Position::L1> slot_514 = l1_w2.slot[1];
                    const GMTensor<uint8_t> view_678 = w_down_q[(((flat_e_p_2 * 524288) + 131072) + 512)];
                    gm_to_l1_nd2nz(slot_514, view_678, 128, 256, 128, 1024);
                    const Tensor<uint8_t, Position::L1> slot_515 = l1_w2s.slot[1];
                    const GMTensor<uint8_t> view_679 = w_down_s[(((flat_e_p_2 * 32768) + 8192) + 32)];
                    gm_to_l1_mx_scale_nd2nz(slot_515, view_679, 128, 16, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_2, slot_269, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_516 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_516, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_517 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_517, 128, 512, 128, 256);
                    ev_l0b2_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0b2_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_2, slot_269[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_518 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_518[128], 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_519 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_519[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0b2_valid.set();
                    const Tensor<uint8_t, Position::L1> slot_520 = sh_l1_w0.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_521 = sh_l1_ws0.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_522 = sh_l1_w1.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_523 = sh_l1_ws1.slot[1];
                    if (cmp_330) {
                        set_constant_to_l1(slot_520, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(slot_521, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const int32_t add_506 = h_row_base_r_2 + 768;
                    const GMTensor<uint8_t> view_680 = h_ws[(add_506 * 256)];
                    gm_to_l1_nd2nz(slot_520, view_680, vm0_p_2, 256, 128, 256);
                    const GMTensor<uint8_t> view_681 = h_scale_ws[(add_506 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_521, view_681, vm0_p_2, 16, 16);
                    if (cmp_331) {
                        if (vm1_p_2 < 128) {
                            set_constant_to_l1(slot_522, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(slot_523, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const int32_t add_513 = add_506 + 128;
                        const GMTensor<uint8_t> view_682 = h_ws[(add_513 * 256)];
                        gm_to_l1_nd2nz(slot_522, view_682, vm1_p_2, 256, 128, 256);
                        const GMTensor<uint8_t> view_683 = h_scale_ws[(add_513 * 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_523, view_683, vm1_p_2, 16, 16);
                    }
                    CUBE_READY<PIPE_MTE2>(2);
                    ev_hl1_ready.set();
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_12) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_524 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_524[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_525 = l1_w1.slot[0];
                    const GMTensor<uint8_t> view_684 = w_gate_q[((flat_e * 524288) + 131072)];
                    gm_to_l1_nd2nz(slot_525, view_684, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_526 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_685 = w_gate_s[((flat_e * 32768) + 8192)];
                    gm_to_l1_mx_scale_nd2nz(slot_526, view_685, 128, 16, 16);
                    ev_w1_g_ready.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_527 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_527, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_528 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_528[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_529 = l1_w1.slot[1];
                    const GMTensor<uint8_t> view_686 = w_up_q[((flat_e * 524288) + 131072)];
                    gm_to_l1_nd2nz(slot_529, view_686, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_530 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_687 = w_up_s[((flat_e * 32768) + 8192)];
                    gm_to_l1_mx_scale_nd2nz(slot_530, view_687, 128, 16, 16);
                    ev_w1_u_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_531 = ub_cv_g.slot[1];
                    const Tensor<half, Position::UB> view_688 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_688, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_532 = ub_cv_g.slot[1];
                        const Tensor<half, Position::UB> view_689 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_689, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    if (vm1_pos_b_12) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_12) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_533 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_533, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    if (vm1_pos_b_12) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_534 = ub_cv_u.slot[1];
                    const Tensor<half, Position::UB> view_690 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_690, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_535 = ub_cv_u.slot[1];
                        const Tensor<half, Position::UB> view_691 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_691, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_hl1_ready.wait();
                    ev_w2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_536 = l1_w2.slot[0];
                    const GMTensor<uint8_t> view_692 = w_down_q[((flat_e_p_2 * 524288) + 768)];
                    gm_to_l1_nd2nz(slot_536, view_692, 128, 256, 128, 1024);
                    const Tensor<uint8_t, Position::L1> slot_537 = l1_w2s.slot[0];
                    const GMTensor<uint8_t> view_693 = w_down_s[((flat_e_p_2 * 32768) + 48)];
                    gm_to_l1_mx_scale_nd2nz(slot_537, view_693, 128, 16, 64);
                    const Tensor<uint8_t, Position::L1> slot_538 = l1_w2.slot[1];
                    const GMTensor<uint8_t> view_694 = w_down_q[(((flat_e_p_2 * 524288) + 131072) + 768)];
                    gm_to_l1_nd2nz(slot_538, view_694, 128, 256, 128, 1024);
                    const Tensor<uint8_t, Position::L1> slot_539 = l1_w2s.slot[1];
                    const GMTensor<uint8_t> view_695 = w_down_s[(((flat_e_p_2 * 32768) + 8192) + 48)];
                    gm_to_l1_mx_scale_nd2nz(slot_539, view_695, 128, 16, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_3, slot_271, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_540 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_540, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_541 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_541, 128, 512, 128, 256);
                    ev_l0b2_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0b2_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_3, slot_271[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_542 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_542[128], 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_543 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_543[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0b2_valid.set();
                    ev_c0_ready.set();
                    ev_c1_ready.set();
                    ev_c0_ready.wait();
                    const int64_t add_522 = m0_p_64 + vm0_p_2;
                    const GMTensor<bfloat16_t> view_696 = sorted_output[(m0_p_64 * 512)];
                    l0c_to_gm_nz2nd(view_696, l0c0, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                    ev_c0_valid.set();
                    ev_c1_ready.wait();
                    const GMTensor<bfloat16_t> view_697 = sorted_output[((m0_p_64 * 512) + 128)];
                    l0c_to_gm_nz2nd(view_697, l0c1, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c1_valid.set();
                    ev_c0_valid.wait();
                    ev_c1_valid.wait();
                    for (int32_t k_slot = 0; k_slot < 2; k_slot += 1) {
                        const bool cmp_339 = k_slot == 0;
                        int32_t is_init_p1s_2_state = 0;
                        if (cmp_339) {
                            is_init_p1s_2_state = 1;
                        } else {
                            is_init_p1s_2_state = 0;
                        }
                        const int32_t is_init_p1s_2 = (int32_t)(is_init_p1s_2_state);
                        const int32_t mul_145 = (k_slot + 5) * 128;
                        const bool vm1_pos_b_16 = vm1 > 0;
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_16) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                        }
                        ev_l0b3_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_544 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_544[128], 128, 512, 128, 256);
                        ev_w1_g_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_g_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_545 = l1_w1.slot[0];
                        const GMTensor<uint8_t> view_698 = w_gate_q[((flat_e * 524288) + (mul_145 * 256))];
                        gm_to_l1_nd2nz(slot_545, view_698, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_546 = l1_w1s.slot[0];
                        const GMTensor<uint8_t> view_699 = w_gate_s[((flat_e * 32768) + (mul_145 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_546, view_699, 128, 16, 16);
                        ev_w1_g_ready.set();
                        if (vm1_pos_b_16) {
                            ev_l0ah0_ready.wait();
                            ev_c3_valid.wait();
                            mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                            ev_l0ah0_valid.set();
                        }
                        ev_l0b0_valid.set();
                        if (vm1_pos_b_16) {
                            ev_l0ah1_valid.wait();
                            l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                            ev_l0ah1_ready.set();
                        }
                        ev_w1_u_ready.wait();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_547 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_547, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        if (vm1_pos_b_16) {
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                            ev_c3_ready.set();
                            ev_l0ah1_valid.set();
                        }
                        ev_l0b3_valid.set();
                        ev_l0b3_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_548 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_548[128], 128, 512, 128, 256);
                        ev_w1_u_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_u_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_549 = l1_w1.slot[1];
                        const GMTensor<uint8_t> view_700 = w_up_q[((flat_e * 524288) + (mul_145 * 256))];
                        gm_to_l1_nd2nz(slot_549, view_700, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_550 = l1_w1s.slot[1];
                        const GMTensor<uint8_t> view_701 = w_up_s[((flat_e * 32768) + (mul_145 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_550, view_701, 128, 16, 16);
                        ev_w1_u_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_551 = ub_cv_g.slot[k_slot];
                        const Tensor<half, Position::UB> view_702 = ub_cv_g.slot[k_slot].as<half>();
                        l0c_to_ub(view_702, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        if (vm1_pos_b_16) {
                            ev_c3_ready.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_552 = ub_cv_g.slot[k_slot];
                            const Tensor<half, Position::UB> view_703 = ub_cv_g.slot[k_slot].as<half>();
                            l0c_to_ub(view_703, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        if (vm1_pos_b_16) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                            ev_l0ah1_valid.wait();
                            l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                            ev_l0ah1_ready.set();
                        }
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_16) {
                            ev_l0ah0_ready.wait();
                            ev_c3_valid.wait();
                            mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                            ev_l0ah0_valid.set();
                        }
                        ev_l0b0_valid.set();
                        ev_w1_g_ready.wait();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_553 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_553, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        if (vm1_pos_b_16) {
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                            ev_c3_ready.set();
                            ev_l0ah1_valid.set();
                        }
                        ev_l0b3_valid.set();
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_554 = ub_cv_u.slot[k_slot];
                        const Tensor<half, Position::UB> view_704 = ub_cv_u.slot[k_slot].as<half>();
                        l0c_to_ub(view_704, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        if (vm1_pos_b_16) {
                            ev_c3_ready.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_555 = ub_cv_u.slot[k_slot];
                            const Tensor<half, Position::UB> view_705 = ub_cv_u.slot[k_slot].as<half>();
                            l0c_to_ub(view_705, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        CUBE_READY<PIPE_FIX>(1);
                        const Tensor<uint8_t, Position::L1> slot_556 = sh_l1_a0.slot[k_slot];
                        const Tensor<uint8_t, Position::L1> view_706 = sh_l1_a0.slot[k_slot];
                        const Tensor<fp4x2_e2m1_t, Position::L1> view_707 = sh_l1_a0.slot[k_slot].as<fp4x2_e2m1_t>();
                        const Tensor<uint8_t, Position::L1> slot_557 = sh_l1_a0.slot[k_slot];
                        const Tensor<uint8_t, Position::L1> view_708 = sh_l1_a0.slot[k_slot][16384];
                        const Tensor<fp4x2_e2m1_t, Position::L1> view_709 =
                            sh_l1_a0.slot[k_slot].as<fp4x2_e2m1_t>()[16384];
                        const Tensor<uint8_t, Position::L1> slot_558 = sh_l1_as0.slot[k_slot];
                        const int32_t k_byte_off = k_slot * 256;
                        const int32_t ks_off = k_slot * 16;
                        ev_w2_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_559 = l1_w2.slot[0];
                        const GMTensor<uint8_t> view_710 = w_down_q[(((flat_e_p_2 * 524288) + 262144) + k_byte_off)];
                        gm_to_l1_nd2nz(slot_559, view_710, 128, 256, 128, 1024);
                        const Tensor<uint8_t, Position::L1> slot_560 = l1_w2s.slot[0];
                        const GMTensor<uint8_t> view_711 = w_down_s[(((flat_e_p_2 * 32768) + 16384) + ks_off)];
                        gm_to_l1_mx_scale_nd2nz(slot_560, view_711, 128, 16, 64);
                        const Tensor<uint8_t, Position::L1> slot_561 = l1_w2.slot[1];
                        const GMTensor<uint8_t> view_712 = w_down_q[(((flat_e_p_2 * 524288) + 393216) + k_byte_off)];
                        gm_to_l1_nd2nz(slot_561, view_712, 128, 256, 128, 1024);
                        const Tensor<uint8_t, Position::L1> slot_562 = l1_w2s.slot[1];
                        const GMTensor<uint8_t> view_713 = w_down_s[(((flat_e_p_2 * 32768) + 24576) + ks_off)];
                        gm_to_l1_mx_scale_nd2nz(slot_562, view_713, 128, 16, 64);
                        ev_w2_ready.set();
                        ev_w2_ready.wait();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, view_707, slot_558, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0b1_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_563 = l1_w2s.slot[0];
                        l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_563, 128, 512, 128, 256);
                        ev_l0b1_ready.set();
                        ev_l0b2_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_564 = l1_w2s.slot[1];
                        l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_564, 128, 512, 128, 256);
                        ev_l0b2_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b1_ready.wait();
                        const bool cmp_340 = is_init_p1s_2 != 0;
                        if (cmp_340) {
                            mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, true);
                        } else {
                            mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                        }
                        ev_l0b1_valid.set();
                        ev_l0b2_ready.wait();
                        if (cmp_340) {
                            mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, true);
                        } else {
                            mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        }
                        ev_l0ah0_valid.set();
                        ev_l0b2_valid.set();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, view_709, slot_558[128], 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0b1_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_565 = l1_w2s.slot[0];
                        l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_565[128], 128, 512, 128, 256);
                        ev_l0b1_ready.set();
                        ev_l0b2_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_566 = l1_w2s.slot[1];
                        l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_566[128], 128, 512, 128, 256);
                        ev_w2_valid.set();
                        ev_l0b2_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                        ev_l0b1_valid.set();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        ev_l0b2_valid.set();
                    }
                    for (int32_t k_slot_1 = 0; k_slot_1 < 2; k_slot_1 += 1) {
                        const int32_t mul_146 = (k_slot_1 + 7) * 128;
                        const bool vm1_pos_b_17 = vm1 > 0;
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_17) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                        }
                        ev_l0b3_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_567 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_567[128], 128, 512, 128, 256);
                        ev_w1_g_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_g_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_568 = l1_w1.slot[0];
                        const GMTensor<uint8_t> view_714 = w_gate_q[((flat_e * 524288) + (mul_146 * 256))];
                        gm_to_l1_nd2nz(slot_568, view_714, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_569 = l1_w1s.slot[0];
                        const GMTensor<uint8_t> view_715 = w_gate_s[((flat_e * 32768) + (mul_146 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_569, view_715, 128, 16, 16);
                        ev_w1_g_ready.set();
                        if (vm1_pos_b_17) {
                            ev_l0ah0_ready.wait();
                            ev_c3_valid.wait();
                            mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                            ev_l0ah0_valid.set();
                        }
                        ev_l0b0_valid.set();
                        if (vm1_pos_b_17) {
                            ev_l0ah1_valid.wait();
                            l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                            ev_l0ah1_ready.set();
                        }
                        ev_w1_u_ready.wait();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_570 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_570, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        if (vm1_pos_b_17) {
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                            ev_c3_ready.set();
                            ev_l0ah1_valid.set();
                        }
                        ev_l0b3_valid.set();
                        ev_l0b3_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_571 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_571[128], 128, 512, 128, 256);
                        ev_w1_u_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_u_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_572 = l1_w1.slot[1];
                        const GMTensor<uint8_t> view_716 = w_up_q[((flat_e * 524288) + (mul_146 * 256))];
                        gm_to_l1_nd2nz(slot_572, view_716, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_573 = l1_w1s.slot[1];
                        const GMTensor<uint8_t> view_717 = w_up_s[((flat_e * 32768) + (mul_146 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_573, view_717, 128, 16, 16);
                        ev_w1_u_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_574 = ub_cv_g.slot[k_slot_1];
                        const Tensor<half, Position::UB> view_718 = ub_cv_g.slot[k_slot_1].as<half>();
                        l0c_to_ub(view_718, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        if (vm1_pos_b_17) {
                            ev_c3_ready.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_575 = ub_cv_g.slot[k_slot_1];
                            const Tensor<half, Position::UB> view_719 = ub_cv_g.slot[k_slot_1].as<half>();
                            l0c_to_ub(view_719, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        if (vm1_pos_b_17) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                            ev_l0ah1_valid.wait();
                            l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                            ev_l0ah1_ready.set();
                        }
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_17) {
                            ev_l0ah0_ready.wait();
                            ev_c3_valid.wait();
                            mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                            ev_l0ah0_valid.set();
                        }
                        ev_l0b0_valid.set();
                        ev_w1_g_ready.wait();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_576 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_576, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        if (vm1_pos_b_17) {
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                            ev_c3_ready.set();
                            ev_l0ah1_valid.set();
                        }
                        ev_l0b3_valid.set();
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_577 = ub_cv_u.slot[k_slot_1];
                        const Tensor<half, Position::UB> view_720 = ub_cv_u.slot[k_slot_1].as<half>();
                        l0c_to_ub(view_720, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        if (vm1_pos_b_17) {
                            ev_c3_ready.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_578 = ub_cv_u.slot[k_slot_1];
                            const Tensor<half, Position::UB> view_721 = ub_cv_u.slot[k_slot_1].as<half>();
                            l0c_to_ub(view_721, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        CUBE_READY<PIPE_FIX>(1);
                        const Tensor<uint8_t, Position::L1> slot_579 = sh_l1_w0.slot[k_slot_1];
                        const Tensor<uint8_t, Position::L1> view_722 = sh_l1_w0.slot[k_slot_1];
                        const Tensor<fp4x2_e2m1_t, Position::L1> view_723 = sh_l1_w0.slot[k_slot_1].as<fp4x2_e2m1_t>();
                        const Tensor<uint8_t, Position::L1> slot_580 = sh_l1_w0.slot[k_slot_1];
                        const Tensor<uint8_t, Position::L1> view_724 = sh_l1_w0.slot[k_slot_1][16384];
                        const Tensor<fp4x2_e2m1_t, Position::L1> view_725 =
                            sh_l1_w0.slot[k_slot_1].as<fp4x2_e2m1_t>()[16384];
                        const Tensor<uint8_t, Position::L1> slot_581 = sh_l1_ws0.slot[k_slot_1];
                        const int32_t add_538 = k_slot_1 + 2;
                        const int32_t k_byte_off_1 = add_538 * 256;
                        const int32_t ks_off_1 = add_538 * 16;
                        ev_w2_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_582 = l1_w2.slot[0];
                        const GMTensor<uint8_t> view_726 = w_down_q[(((flat_e_p_2 * 524288) + 262144) + k_byte_off_1)];
                        gm_to_l1_nd2nz(slot_582, view_726, 128, 256, 128, 1024);
                        const Tensor<uint8_t, Position::L1> slot_583 = l1_w2s.slot[0];
                        const GMTensor<uint8_t> view_727 = w_down_s[(((flat_e_p_2 * 32768) + 16384) + ks_off_1)];
                        gm_to_l1_mx_scale_nd2nz(slot_583, view_727, 128, 16, 64);
                        const Tensor<uint8_t, Position::L1> slot_584 = l1_w2.slot[1];
                        const GMTensor<uint8_t> view_728 = w_down_q[(((flat_e_p_2 * 524288) + 393216) + k_byte_off_1)];
                        gm_to_l1_nd2nz(slot_584, view_728, 128, 256, 128, 1024);
                        const Tensor<uint8_t, Position::L1> slot_585 = l1_w2s.slot[1];
                        const GMTensor<uint8_t> view_729 = w_down_s[(((flat_e_p_2 * 32768) + 24576) + ks_off_1)];
                        gm_to_l1_mx_scale_nd2nz(slot_585, view_729, 128, 16, 64);
                        ev_w2_ready.set();
                        ev_w2_ready.wait();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, view_723, slot_581, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0b1_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_586 = l1_w2s.slot[0];
                        l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_586, 128, 512, 128, 256);
                        ev_l0b1_ready.set();
                        ev_l0b2_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_587 = l1_w2s.slot[1];
                        l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_587, 128, 512, 128, 256);
                        ev_l0b2_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                        ev_l0b1_valid.set();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        ev_l0b2_valid.set();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, view_725, slot_581[128], 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0b1_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_588 = l1_w2s.slot[0];
                        l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_588[128], 128, 512, 128, 256);
                        ev_l0b1_ready.set();
                        ev_l0b2_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_589 = l1_w2s.slot[1];
                        l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_589[128], 128, 512, 128, 256);
                        ev_w2_valid.set();
                        ev_l0b2_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                        ev_l0b1_valid.set();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        ev_l0b2_valid.set();
                    }
                    ev_hl1_valid.set();
                    ev_c0_ready.set();
                    ev_c1_ready.set();
                    ev_c0_ready.wait();
                    const int64_t add_543 = m0_p_64 + vm0_p_2;
                    const GMTensor<bfloat16_t> view_730 = sorted_output[((m0_p_64 * 512) + 256)];
                    l0c_to_gm_nz2nd(view_730, l0c0, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                    ev_c0_valid.set();
                    ev_c1_ready.wait();
                    const GMTensor<bfloat16_t> view_731 = sorted_output[((m0_p_64 * 512) + 384)];
                    l0c_to_gm_nz2nd(view_731, l0c1, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c1_valid.set();
                    for (int32_t j_rem = 8; j_rem < 15; j_rem += 1) {
                        const int32_t mul_147 = (j_rem + 1) * 128;
                        const int32_t and_3 = j_rem & 1;
                        const bool vm1_pos_b_18 = vm1 > 0;
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_18) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                        }
                        ev_l0b3_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_590 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_590[128], 128, 512, 128, 256);
                        ev_w1_g_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_g_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_591 = l1_w1.slot[0];
                        const GMTensor<uint8_t> view_732 = w_gate_q[((flat_e * 524288) + (mul_147 * 256))];
                        gm_to_l1_nd2nz(slot_591, view_732, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_592 = l1_w1s.slot[0];
                        const GMTensor<uint8_t> view_733 = w_gate_s[((flat_e * 32768) + (mul_147 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_592, view_733, 128, 16, 16);
                        ev_w1_g_ready.set();
                        if (vm1_pos_b_18) {
                            ev_l0ah0_ready.wait();
                            ev_c3_valid.wait();
                            mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                            ev_l0ah0_valid.set();
                        }
                        ev_l0b0_valid.set();
                        if (vm1_pos_b_18) {
                            ev_l0ah1_valid.wait();
                            l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                            ev_l0ah1_ready.set();
                        }
                        ev_w1_u_ready.wait();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_593 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_593, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        if (vm1_pos_b_18) {
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                            ev_c3_ready.set();
                            ev_l0ah1_valid.set();
                        }
                        ev_l0b3_valid.set();
                        ev_l0b3_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_594 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_594[128], 128, 512, 128, 256);
                        ev_w1_u_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_u_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_595 = l1_w1.slot[1];
                        const GMTensor<uint8_t> view_734 = w_up_q[((flat_e * 524288) + (mul_147 * 256))];
                        gm_to_l1_nd2nz(slot_595, view_734, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_596 = l1_w1s.slot[1];
                        const GMTensor<uint8_t> view_735 = w_up_s[((flat_e * 32768) + (mul_147 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_596, view_735, 128, 16, 16);
                        ev_w1_u_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_597 = ub_cv_g.slot[and_3];
                        const Tensor<half, Position::UB> view_736 = ub_cv_g.slot[and_3].as<half>();
                        l0c_to_ub(view_736, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        if (vm1_pos_b_18) {
                            ev_c3_ready.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_598 = ub_cv_g.slot[and_3];
                            const Tensor<half, Position::UB> view_737 = ub_cv_g.slot[and_3].as<half>();
                            l0c_to_ub(view_737, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        if (vm1_pos_b_18) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                            ev_l0ah1_valid.wait();
                            l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                            ev_l0ah1_ready.set();
                        }
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_18) {
                            ev_l0ah0_ready.wait();
                            ev_c3_valid.wait();
                            mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                            ev_l0ah0_valid.set();
                        }
                        ev_l0b0_valid.set();
                        ev_w1_g_ready.wait();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_599 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_599, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        if (vm1_pos_b_18) {
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                            ev_c3_ready.set();
                            ev_l0ah1_valid.set();
                        }
                        ev_l0b3_valid.set();
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_600 = ub_cv_u.slot[and_3];
                        const Tensor<half, Position::UB> view_738 = ub_cv_u.slot[and_3].as<half>();
                        l0c_to_ub(view_738, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        if (vm1_pos_b_18) {
                            ev_c3_ready.wait();
                            const Tensor<bfloat16_t, Position::UB> slot_601 = ub_cv_u.slot[and_3];
                            const Tensor<half, Position::UB> view_739 = ub_cv_u.slot[and_3].as<half>();
                            l0c_to_ub(view_739, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        CUBE_READY<PIPE_FIX>(1);
                    }
                    const bool vm1_pos_b_19 = vm1 > 0;
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_19) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_602 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_602[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    if (s0_active_b) {
                        ev_w1_g_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_603 = l1_w1.slot[0];
                        const GMTensor<uint8_t> view_740 = w_gate_q[(flat_e_n_2 * 524288)];
                        gm_to_l1_nd2nz(slot_603, view_740, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_604 = l1_w1s.slot[0];
                        const GMTensor<uint8_t> view_741 = w_gate_s[(flat_e_n_2 * 32768)];
                        gm_to_l1_mx_scale_nd2nz(slot_604, view_741, 128, 16, 16);
                        ev_w1_g_ready.set();
                    } else {
                        ev_w1_g_valid.wait();
                        ev_w1_g_ready.set();
                    }
                    if (vm1_pos_b_19) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_19) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_605 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_605, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    if (vm1_pos_b_19) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_606 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_606[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    if (s0_active_b) {
                        ev_w1_u_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_607 = l1_w1.slot[1];
                        const GMTensor<uint8_t> view_742 = w_up_q[(flat_e_n_2 * 524288)];
                        gm_to_l1_nd2nz(slot_607, view_742, 128, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_608 = l1_w1s.slot[1];
                        const GMTensor<uint8_t> view_743 = w_up_s[(flat_e_n_2 * 32768)];
                        gm_to_l1_mx_scale_nd2nz(slot_608, view_743, 128, 16, 16);
                        ev_w1_u_ready.set();
                    } else {
                        ev_w1_u_valid.wait();
                        ev_w1_u_ready.set();
                    }
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_609 = ub_cv_g.slot[1];
                    const Tensor<half, Position::UB> view_744 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_744, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_19) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_610 = ub_cv_g.slot[1];
                        const Tensor<half, Position::UB> view_745 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_745, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    if (vm1_pos_b_19) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_x_valid.set();
                    if (s0_active_b) {
                        WAIT_VEC<PIPE_S>(0);
                        ev_x_valid.wait();
                        if (vm0_n_2 < 128) {
                            set_constant_to_l1(l1_x0, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(l1_xs0, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const GMTensor<uint8_t> view_746 = x_ws[(x_row_base_rn_2 * 256)];
                        gm_to_l1_nd2nz(l1_x0, view_746, vm0_n_2, 256, 128, 256);
                        const GMTensor<uint8_t> view_747 = x_scale_ws[(x_row_base_rn_2 * 16)];
                        gm_to_l1_mx_scale_nd2nz(l1_xs0, view_747, vm0_n_2, 16, 16);
                        if (vm1_n_2 > 0) {
                            if (vm1_n_2 < 128) {
                                set_constant_to_l1(l1_x1, (uint8_t)((uint8_t)(0)), 1024);
                                set_constant_to_l1(l1_xs1, (uint8_t)((uint8_t)(0)), 64);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const int32_t add_552 = x_row_base_rn_2 + 128;
                            const GMTensor<uint8_t> view_748 = x_ws[(add_552 * 256)];
                            gm_to_l1_nd2nz(l1_x1, view_748, vm1_n_2, 256, 128, 256);
                            const GMTensor<uint8_t> view_749 = x_scale_ws[(add_552 * 16)];
                            gm_to_l1_mx_scale_nd2nz(l1_xs1, view_749, vm1_n_2, 16, 16);
                        }
                        CUBE_READY<PIPE_MTE2>(0);
                        ev_x_ready.set();
                    } else {
                        ev_x_valid.wait();
                        ev_x_ready.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_19) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    if (vm1_pos_b_19) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_611 = ub_cv_u.slot[1];
                    const Tensor<half, Position::UB> view_750 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_750, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_19) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_612 = ub_cv_u.slot[1];
                        const Tensor<half, Position::UB> view_751 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_751, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                }
            } else {
                for (int32_t j_t0 = 0; j_t0 < 15; j_t0 += 1) {
                    const int32_t mul_148 = (j_t0 + 1) * 128;
                    const int32_t and_4 = j_t0 & 1;
                    const bool vm1_pos_b_20 = vm1 > 0;
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_20) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_613 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_613[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_614 = l1_w1.slot[0];
                    const GMTensor<uint8_t> view_752 = w_gate_q[((flat_e * 524288) + (mul_148 * 256))];
                    gm_to_l1_nd2nz(slot_614, view_752, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_615 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_753 = w_gate_s[((flat_e * 32768) + (mul_148 * 16))];
                    gm_to_l1_mx_scale_nd2nz(slot_615, view_753, 128, 16, 16);
                    ev_w1_g_ready.set();
                    if (vm1_pos_b_20) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_20) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_616 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_616, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    if (vm1_pos_b_20) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_617 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_617[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_618 = l1_w1.slot[1];
                    const GMTensor<uint8_t> view_754 = w_up_q[((flat_e * 524288) + (mul_148 * 256))];
                    gm_to_l1_nd2nz(slot_618, view_754, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_619 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_755 = w_up_s[((flat_e * 32768) + (mul_148 * 16))];
                    gm_to_l1_mx_scale_nd2nz(slot_619, view_755, 128, 16, 16);
                    ev_w1_u_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_620 = ub_cv_g.slot[and_4];
                    const Tensor<half, Position::UB> view_756 = ub_cv_g.slot[and_4].as<half>();
                    l0c_to_ub(view_756, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_20) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_621 = ub_cv_g.slot[and_4];
                        const Tensor<half, Position::UB> view_757 = ub_cv_g.slot[and_4].as<half>();
                        l0c_to_ub(view_757, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    if (vm1_pos_b_20) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_20) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_622 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_622, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    if (vm1_pos_b_20) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_623 = ub_cv_u.slot[and_4];
                    const Tensor<half, Position::UB> view_758 = ub_cv_u.slot[and_4].as<half>();
                    l0c_to_ub(view_758, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_20) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_624 = ub_cv_u.slot[and_4];
                        const Tensor<half, Position::UB> view_759 = ub_cv_u.slot[and_4].as<half>();
                        l0c_to_ub(view_759, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                }
                const bool vm1_pos_b_21 = vm1 > 0;
                ev_l0b0_ready.wait();
                ev_c2_valid.wait();
                mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                if (vm1_pos_b_21) {
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                }
                ev_l0b3_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_625 = l1_w1s.slot[0];
                l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_625[128], 128, 512, 128, 256);
                ev_w1_g_valid.set();
                ev_l0b3_ready.set();
                if (s0_active_b) {
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_626 = l1_w1.slot[0];
                    const GMTensor<uint8_t> view_760 = w_gate_q[(flat_e_n_2 * 524288)];
                    gm_to_l1_nd2nz(slot_626, view_760, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_627 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_761 = w_gate_s[(flat_e_n_2 * 32768)];
                    gm_to_l1_mx_scale_nd2nz(slot_627, view_761, 128, 16, 16);
                    ev_w1_g_ready.set();
                } else {
                    ev_w1_g_valid.wait();
                    ev_w1_g_ready.set();
                }
                if (vm1_pos_b_21) {
                    ev_l0ah0_ready.wait();
                    ev_c3_valid.wait();
                    mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    ev_l0ah0_valid.set();
                }
                ev_l0b0_valid.set();
                if (vm1_pos_b_21) {
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                }
                ev_w1_u_ready.wait();
                ev_l0b0_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_628 = l1_w1s.slot[1];
                l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_628, 128, 512, 128, 256);
                ev_l0b0_ready.set();
                ev_l0b3_ready.wait();
                mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                ev_c2_ready.set();
                if (vm1_pos_b_21) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c3_ready.set();
                    ev_l0ah1_valid.set();
                }
                ev_l0b3_valid.set();
                ev_l0b3_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_629 = l1_w1s.slot[1];
                l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_629[128], 128, 512, 128, 256);
                ev_w1_u_valid.set();
                ev_l0b3_ready.set();
                if (s0_active_b) {
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_630 = l1_w1.slot[1];
                    const GMTensor<uint8_t> view_762 = w_up_q[(flat_e_n_2 * 524288)];
                    gm_to_l1_nd2nz(slot_630, view_762, 128, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_631 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_763 = w_up_s[(flat_e_n_2 * 32768)];
                    gm_to_l1_mx_scale_nd2nz(slot_631, view_763, 128, 16, 16);
                    ev_w1_u_ready.set();
                } else {
                    ev_w1_u_valid.wait();
                    ev_w1_u_ready.set();
                }
                WAIT_VEC<PIPE_S>(1);
                ev_c2_ready.wait();
                const Tensor<bfloat16_t, Position::UB> slot_632 = ub_cv_g.slot[1];
                const Tensor<half, Position::UB> view_764 = ub_cv_g.slot[1].as<half>();
                l0c_to_ub(view_764, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                ev_c2_valid.set();
                if (vm1_pos_b_21) {
                    ev_c3_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_633 = ub_cv_g.slot[1];
                    const Tensor<half, Position::UB> view_765 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_765, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    ev_c3_valid.set();
                }
                if (vm1_pos_b_21) {
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                }
                ev_x_valid.set();
                if (s0_active_b) {
                    WAIT_VEC<PIPE_S>(0);
                    ev_x_valid.wait();
                    if (vm0_n_2 < 128) {
                        set_constant_to_l1(l1_x0, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(l1_xs0, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const GMTensor<uint8_t> view_766 = x_ws[(x_row_base_rn_2 * 256)];
                    gm_to_l1_nd2nz(l1_x0, view_766, vm0_n_2, 256, 128, 256);
                    const GMTensor<uint8_t> view_767 = x_scale_ws[(x_row_base_rn_2 * 16)];
                    gm_to_l1_mx_scale_nd2nz(l1_xs0, view_767, vm0_n_2, 16, 16);
                    if (vm1_n_2 > 0) {
                        if (vm1_n_2 < 128) {
                            set_constant_to_l1(l1_x1, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(l1_xs1, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const int32_t add_565 = x_row_base_rn_2 + 128;
                        const GMTensor<uint8_t> view_768 = x_ws[(add_565 * 256)];
                        gm_to_l1_nd2nz(l1_x1, view_768, vm1_n_2, 256, 128, 256);
                        const GMTensor<uint8_t> view_769 = x_scale_ws[(add_565 * 16)];
                        gm_to_l1_mx_scale_nd2nz(l1_xs1, view_769, vm1_n_2, 16, 16);
                    }
                    CUBE_READY<PIPE_MTE2>(0);
                    ev_x_ready.set();
                } else {
                    ev_x_valid.wait();
                    ev_x_ready.set();
                }
                ev_l0b0_ready.wait();
                ev_c2_valid.wait();
                mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                if (vm1_pos_b_21) {
                    ev_l0ah0_ready.wait();
                    ev_c3_valid.wait();
                    mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    ev_l0ah0_valid.set();
                }
                ev_l0b0_valid.set();
                ev_l0b3_ready.wait();
                mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                ev_c2_ready.set();
                if (vm1_pos_b_21) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c3_ready.set();
                    ev_l0ah1_valid.set();
                }
                ev_l0b3_valid.set();
                ev_c2_ready.wait();
                const Tensor<bfloat16_t, Position::UB> slot_634 = ub_cv_u.slot[1];
                const Tensor<half, Position::UB> view_770 = ub_cv_u.slot[1].as<half>();
                l0c_to_ub(view_770, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                ev_c2_valid.set();
                if (vm1_pos_b_21) {
                    ev_c3_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_635 = ub_cv_u.slot[1];
                    const Tensor<half, Position::UB> view_771 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_771, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    ev_c3_valid.set();
                }
                CUBE_READY<PIPE_FIX>(1);
            }
            ev_l0ax_valid.set();
            if (enable_online_h0_4 != 0) {
                if (h0_my_tiles > 0) {
                    if (tile_i == h0_my_tiles) {
                        CUBE_READY<PIPE_FIX>(7);
                    }
                }
            }
            if (s0_active_b) {
                const int32_t tid_g = gid + ((tile_i + 1) * G);
                const int32_t m0_g_1 = tile_sched.load((tid_g * 4) + 2);
                const int32_t vm_g = tile_sched.load((tid_g * 4) + 3);
            }
        }
        ev_x_ready.wait();
        ev_x_valid.set();
        ev_w1_g_ready.wait();
        ev_w1_g_valid.set();
        ev_w1_u_ready.wait();
        ev_w1_u_valid.set();
        const int32_t tid_l = gid + ((n_my_tiles - 1) * G);
        const int32_t flat_e_l = tile_sched.load(tid_l * 4);
        const int32_t m0_l = tile_sched.load((tid_l * 4) + 2);
        const int32_t vm_l = tile_sched.load((tid_l * 4) + 3);
        const int32_t vm0_l = Min(128, vm_l);
        const int32_t vm1_l = Max(0, vm_l - 128);
        const int32_t h_row_base_l = ((gid * 2) + ((n_my_tiles - 1) & 1)) * 1024;
        const int64_t m0_l_64 = (int64_t)(m0_l);
        const int64_t m1_l_64 = (int64_t)(m0_l + 128);
        WAIT_VEC<PIPE_S>(2);
        ev_hl1_valid.wait();
        const Tensor<uint8_t, Position::L1> slot_664 = sh_l1_a0.slot[0];
        const Tensor<uint8_t, Position::L1> slot_665 = sh_l1_as0.slot[0];
        const Tensor<uint8_t, Position::L1> slot_666 = sh_l1_a0.slot[1];
        const Tensor<uint8_t, Position::L1> slot_667 = sh_l1_as0.slot[1];
        const Tensor<uint8_t, Position::L1> slot_668 = sh_l1_a1.slot[0];
        const Tensor<uint8_t, Position::L1> slot_669 = sh_l1_as1.slot[0];
        const Tensor<uint8_t, Position::L1> slot_670 = sh_l1_a1.slot[1];
        const Tensor<uint8_t, Position::L1> slot_671 = sh_l1_as1.slot[1];
        const bool cmp_380 = vm0_l < 128;
        if (cmp_380) {
            set_constant_to_l1(slot_664, (uint8_t)((uint8_t)(0)), 1024);
            set_constant_to_l1(slot_665, (uint8_t)((uint8_t)(0)), 64);
            set_constant_to_l1(slot_666, (uint8_t)((uint8_t)(0)), 1024);
            set_constant_to_l1(slot_667, (uint8_t)((uint8_t)(0)), 64);
            PipeBarrier<PIPE_MTE2>();
        }
        const GMTensor<uint8_t> view_881 = h_ws[(h_row_base_l * 256)];
        gm_to_l1_nd2nz(slot_664, view_881, vm0_l, 256, 128, 256);
        const GMTensor<uint8_t> view_882 = h_scale_ws[(h_row_base_l * 16)];
        gm_to_l1_mx_scale_nd2nz(slot_665, view_882, vm0_l, 16, 16);
        const int32_t add_695 = h_row_base_l + 256;
        const GMTensor<uint8_t> view_883 = h_ws[(add_695 * 256)];
        gm_to_l1_nd2nz(slot_666, view_883, vm0_l, 256, 128, 256);
        const GMTensor<uint8_t> view_884 = h_scale_ws[(add_695 * 16)];
        gm_to_l1_mx_scale_nd2nz(slot_667, view_884, vm0_l, 16, 16);
        const bool cmp_381 = vm1_l > 0;
        if (cmp_381) {
            if (vm1_l < 128) {
                set_constant_to_l1(slot_668, (uint8_t)((uint8_t)(0)), 1024);
                set_constant_to_l1(slot_669, (uint8_t)((uint8_t)(0)), 64);
                set_constant_to_l1(slot_670, (uint8_t)((uint8_t)(0)), 1024);
                set_constant_to_l1(slot_671, (uint8_t)((uint8_t)(0)), 64);
                PipeBarrier<PIPE_MTE2>();
            }
            const int32_t add_702 = h_row_base_l + 128;
            const GMTensor<uint8_t> view_885 = h_ws[(add_702 * 256)];
            gm_to_l1_nd2nz(slot_668, view_885, vm1_l, 256, 128, 256);
            const GMTensor<uint8_t> view_886 = h_scale_ws[(add_702 * 16)];
            gm_to_l1_mx_scale_nd2nz(slot_669, view_886, vm1_l, 16, 16);
            const int32_t add_712 = add_695 + 128;
            const GMTensor<uint8_t> view_887 = h_ws[(add_712 * 256)];
            gm_to_l1_nd2nz(slot_670, view_887, vm1_l, 256, 128, 256);
            const GMTensor<uint8_t> view_888 = h_scale_ws[(add_712 * 16)];
            gm_to_l1_mx_scale_nd2nz(slot_671, view_888, vm1_l, 16, 16);
        }
        CUBE_READY<PIPE_MTE2>(2);
        WAIT_VEC<PIPE_S>(2);
        const Tensor<uint8_t, Position::L1> slot_672 = sh_l1_w0.slot[0];
        const Tensor<uint8_t, Position::L1> slot_673 = sh_l1_ws0.slot[0];
        const Tensor<uint8_t, Position::L1> slot_674 = sh_l1_w0.slot[1];
        const Tensor<uint8_t, Position::L1> slot_675 = sh_l1_ws0.slot[1];
        const Tensor<uint8_t, Position::L1> slot_676 = sh_l1_w1.slot[0];
        const Tensor<uint8_t, Position::L1> slot_677 = sh_l1_ws1.slot[0];
        const Tensor<uint8_t, Position::L1> slot_678 = sh_l1_w1.slot[1];
        const Tensor<uint8_t, Position::L1> slot_679 = sh_l1_ws1.slot[1];
        if (cmp_380) {
            set_constant_to_l1(slot_672, (uint8_t)((uint8_t)(0)), 1024);
            set_constant_to_l1(slot_673, (uint8_t)((uint8_t)(0)), 64);
            set_constant_to_l1(slot_674, (uint8_t)((uint8_t)(0)), 1024);
            set_constant_to_l1(slot_675, (uint8_t)((uint8_t)(0)), 64);
            PipeBarrier<PIPE_MTE2>();
        }
        const int32_t add_721 = h_row_base_l + 512;
        const GMTensor<uint8_t> view_889 = h_ws[(add_721 * 256)];
        gm_to_l1_nd2nz(slot_672, view_889, vm0_l, 256, 128, 256);
        const GMTensor<uint8_t> view_890 = h_scale_ws[(add_721 * 16)];
        gm_to_l1_mx_scale_nd2nz(slot_673, view_890, vm0_l, 16, 16);
        const int32_t add_727 = h_row_base_l + 768;
        const GMTensor<uint8_t> view_891 = h_ws[(add_727 * 256)];
        gm_to_l1_nd2nz(slot_674, view_891, vm0_l, 256, 128, 256);
        const GMTensor<uint8_t> view_892 = h_scale_ws[(add_727 * 16)];
        gm_to_l1_mx_scale_nd2nz(slot_675, view_892, vm0_l, 16, 16);
        if (cmp_381) {
            if (vm1_l < 128) {
                set_constant_to_l1(slot_676, (uint8_t)((uint8_t)(0)), 1024);
                set_constant_to_l1(slot_677, (uint8_t)((uint8_t)(0)), 64);
                set_constant_to_l1(slot_678, (uint8_t)((uint8_t)(0)), 1024);
                set_constant_to_l1(slot_679, (uint8_t)((uint8_t)(0)), 64);
                PipeBarrier<PIPE_MTE2>();
            }
            const int32_t add_734 = add_721 + 128;
            const GMTensor<uint8_t> view_893 = h_ws[(add_734 * 256)];
            gm_to_l1_nd2nz(slot_676, view_893, vm1_l, 256, 128, 256);
            const GMTensor<uint8_t> view_894 = h_scale_ws[(add_734 * 16)];
            gm_to_l1_mx_scale_nd2nz(slot_677, view_894, vm1_l, 16, 16);
            const int32_t add_744 = add_727 + 128;
            const GMTensor<uint8_t> view_895 = h_ws[(add_744 * 256)];
            gm_to_l1_nd2nz(slot_678, view_895, vm1_l, 256, 128, 256);
            const GMTensor<uint8_t> view_896 = h_scale_ws[(add_744 * 16)];
            gm_to_l1_mx_scale_nd2nz(slot_679, view_896, vm1_l, 16, 16);
        }
        CUBE_READY<PIPE_MTE2>(2);
        ev_hl1_ready.set();
        ev_hl1_ready.wait();
        if (cmp_381) {
            set_fixpipe_spr<float, float>(true, false, 0.0f, 0, false, false);
            for (int32_t col_pass = 0; col_pass < 4; col_pass += 1) {
                const int32_t col_cur = col_pass * 128;
                const Tensor<uint8_t, Position::L1> slot_680 = l1_w2.slot[0];
                const Tensor<uint8_t, Position::L1> slot_681 = l1_w2s.slot[0];
                ev_w2_valid.wait();
                const GMTensor<uint8_t> view_897 = w_down_q[((flat_e_l * 524288) + (col_cur * 1024))];
                gm_to_l1_nd2nz(slot_680, view_897, 128, 256, 128, 1024);
                const GMTensor<uint8_t> view_898 = w_down_s[((flat_e_l * 32768) + (col_cur * 64))];
                gm_to_l1_mx_scale_nd2nz(slot_681, view_898, 128, 16, 64);
                ev_w2_ready.set();
                ev_c0_valid.wait();
                ev_c1_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_682 = sh_l1_as0.slot[0];
                const Tensor<uint8_t, Position::L1> slot_683 = sh_l1_as1.slot[0];
                const Tensor<uint8_t, Position::L1> slot_684 = l1_w2.slot[0];
                const Tensor<uint8_t, Position::L1> slot_685 = l1_w2s.slot[0];
                ev_w2_ready.wait();
                ev_l0b1_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_685, 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_685[128], 128, 512, 128, 256);
                ev_w2_valid.set();
                ev_l0b2_ready.set();
                ev_w2_valid.wait();
                const GMTensor<uint8_t> view_899 = w_down_q[(((flat_e_l * 524288) + (col_cur * 1024)) + 256)];
                gm_to_l1_nd2nz(slot_684, view_899, 128, 256, 128, 1024);
                const GMTensor<uint8_t> view_900 = w_down_s[(((flat_e_l * 32768) + (col_cur * 64)) + 16)];
                gm_to_l1_mx_scale_nd2nz(slot_685, view_900, 128, 16, 64);
                ev_w2_ready.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_0, slot_682, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b1_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, true);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_lo_0, slot_683, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, true);
                ev_l0ah0_valid.set();
                ev_l0b1_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_0, slot_682[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b2_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_hi_0, slot_683[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0b2_valid.set();
                const Tensor<uint8_t, Position::L1> slot_686 = sh_l1_as0.slot[1];
                const Tensor<uint8_t, Position::L1> slot_687 = sh_l1_as1.slot[1];
                const Tensor<uint8_t, Position::L1> slot_688 = l1_w2.slot[0];
                const Tensor<uint8_t, Position::L1> slot_689 = l1_w2s.slot[0];
                ev_w2_ready.wait();
                ev_l0b1_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_689, 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_689[128], 128, 512, 128, 256);
                ev_w2_valid.set();
                ev_l0b2_ready.set();
                ev_w2_valid.wait();
                const GMTensor<uint8_t> view_901 = w_down_q[(((flat_e_l * 524288) + (col_cur * 1024)) + 512)];
                gm_to_l1_nd2nz(slot_688, view_901, 128, 256, 128, 1024);
                const GMTensor<uint8_t> view_902 = w_down_s[(((flat_e_l * 32768) + (col_cur * 64)) + 32)];
                gm_to_l1_mx_scale_nd2nz(slot_689, view_902, 128, 16, 64);
                ev_w2_ready.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_1, slot_686, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b1_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_lo_1, slot_687, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0b1_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_1, slot_686[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b2_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_hi_1, slot_687[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0b2_valid.set();
                const Tensor<uint8_t, Position::L1> slot_690 = sh_l1_ws0.slot[0];
                const Tensor<uint8_t, Position::L1> slot_691 = sh_l1_ws1.slot[0];
                const Tensor<uint8_t, Position::L1> slot_692 = l1_w2.slot[0];
                const Tensor<uint8_t, Position::L1> slot_693 = l1_w2s.slot[0];
                ev_w2_ready.wait();
                ev_l0b1_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_693, 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_693[128], 128, 512, 128, 256);
                ev_w2_valid.set();
                ev_l0b2_ready.set();
                ev_w2_valid.wait();
                const GMTensor<uint8_t> view_903 = w_down_q[(((flat_e_l * 524288) + (col_cur * 1024)) + 768)];
                gm_to_l1_nd2nz(slot_692, view_903, 128, 256, 128, 1024);
                const GMTensor<uint8_t> view_904 = w_down_s[(((flat_e_l * 32768) + (col_cur * 64)) + 48)];
                gm_to_l1_mx_scale_nd2nz(slot_693, view_904, 128, 16, 64);
                ev_w2_ready.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_2, slot_690, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b1_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_lo_2, slot_691, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0b1_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_2, slot_690[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b2_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_hi_2, slot_691[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0b2_valid.set();
                const Tensor<uint8_t, Position::L1> slot_694 = sh_l1_ws0.slot[1];
                const Tensor<uint8_t, Position::L1> slot_695 = sh_l1_ws1.slot[1];
                const Tensor<uint8_t, Position::L1> slot_697 = l1_w2s.slot[0];
                ev_w2_ready.wait();
                ev_l0b1_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_697, 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_697[128], 128, 512, 128, 256);
                ev_w2_valid.set();
                ev_l0b2_ready.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_3, slot_694, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b1_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_lo_3, slot_695, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0b1_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_3, slot_694[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b2_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_hi_3, slot_695[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0b2_valid.set();
                ev_c0_ready.set();
                ev_c1_ready.set();
                ev_c0_ready.wait();
                const GMTensor<bfloat16_t> view_905 = sorted_output[((m0_l_64 * 512) + col_cur)];
                l0c_to_gm_nz2nd(view_905, l0c0, vm0_l, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                ev_c0_valid.set();
                ev_c1_ready.wait();
                const GMTensor<bfloat16_t> view_906 = sorted_output[((m1_l_64 * 512) + col_cur)];
                l0c_to_gm_nz2nd(view_906, l0c1, vm1_l, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                ev_c1_valid.set();
            }
            ev_hl1_valid.set();
        } else {
            set_fixpipe_spr<float, float>(true, false, 0.0f, 0, false, false);
            for (int32_t col_pair = 0; col_pair < 2; col_pair += 1) {
                const int32_t col_b = col_pair * 256;
                ev_c0_valid.wait();
                ev_c1_valid.wait();
                for (int32_t k_slot_2 = 0; k_slot_2 < 2; k_slot_2 += 1) {
                    const bool cmp_387 = k_slot_2 == 0;
                    int32_t is_init_2c_2_state = 0;
                    if (cmp_387) {
                        is_init_2c_2_state = 1;
                    } else {
                        is_init_2c_2_state = 0;
                    }
                    const int32_t is_init_2c_2 = (int32_t)(is_init_2c_2_state);
                    const Tensor<uint8_t, Position::L1> slot_698 = sh_l1_a0.slot[k_slot_2];
                    const Tensor<uint8_t, Position::L1> view_907 = sh_l1_a0.slot[k_slot_2];
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_908 = sh_l1_a0.slot[k_slot_2].as<fp4x2_e2m1_t>();
                    const Tensor<uint8_t, Position::L1> slot_699 = sh_l1_a0.slot[k_slot_2];
                    const Tensor<uint8_t, Position::L1> view_909 = sh_l1_a0.slot[k_slot_2][16384];
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_910 =
                        sh_l1_a0.slot[k_slot_2].as<fp4x2_e2m1_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_700 = sh_l1_as0.slot[k_slot_2];
                    const int32_t k_byte_off_2 = k_slot_2 * 256;
                    const int32_t ks_off_2 = k_slot_2 * 16;
                    ev_w2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_701 = l1_w2.slot[0];
                    const int32_t add_765 = col_b + 128;
                    const GMTensor<uint8_t> view_911 =
                        w_down_q[(((flat_e_l * 524288) + (col_b * 1024)) + k_byte_off_2)];
                    gm_to_l1_nd2nz(slot_701, view_911, 128, 256, 128, 1024);
                    const Tensor<uint8_t, Position::L1> slot_702 = l1_w2s.slot[0];
                    const GMTensor<uint8_t> view_912 = w_down_s[(((flat_e_l * 32768) + (col_b * 64)) + ks_off_2)];
                    gm_to_l1_mx_scale_nd2nz(slot_702, view_912, 128, 16, 64);
                    const Tensor<uint8_t, Position::L1> slot_703 = l1_w2.slot[1];
                    const GMTensor<uint8_t> view_913 =
                        w_down_q[(((flat_e_l * 524288) + (add_765 * 1024)) + k_byte_off_2)];
                    gm_to_l1_nd2nz(slot_703, view_913, 128, 256, 128, 1024);
                    const Tensor<uint8_t, Position::L1> slot_704 = l1_w2s.slot[1];
                    const GMTensor<uint8_t> view_914 = w_down_s[(((flat_e_l * 32768) + (add_765 * 64)) + ks_off_2)];
                    gm_to_l1_mx_scale_nd2nz(slot_704, view_914, 128, 16, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, view_908, slot_700, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_705 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_705, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_706 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_706, 128, 512, 128, 256);
                    ev_l0b2_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    const bool cmp_388 = is_init_2c_2 != 0;
                    if (cmp_388) {
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, true);
                    } else {
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    }
                    ev_l0b1_valid.set();
                    ev_l0b2_ready.wait();
                    if (cmp_388) {
                        mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, true);
                    } else {
                        mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    }
                    ev_l0ah0_valid.set();
                    ev_l0b2_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, view_910, slot_700[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_707 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_707[128], 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_708 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_708[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0b2_valid.set();
                }
                for (int32_t k_slot_3 = 0; k_slot_3 < 2; k_slot_3 += 1) {
                    const Tensor<uint8_t, Position::L1> slot_709 = sh_l1_w0.slot[k_slot_3];
                    const Tensor<uint8_t, Position::L1> view_915 = sh_l1_w0.slot[k_slot_3];
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_916 = sh_l1_w0.slot[k_slot_3].as<fp4x2_e2m1_t>();
                    const Tensor<uint8_t, Position::L1> slot_710 = sh_l1_w0.slot[k_slot_3];
                    const Tensor<uint8_t, Position::L1> view_917 = sh_l1_w0.slot[k_slot_3][16384];
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_918 =
                        sh_l1_w0.slot[k_slot_3].as<fp4x2_e2m1_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_711 = sh_l1_ws0.slot[k_slot_3];
                    const int32_t add_775 = k_slot_3 + 2;
                    const int32_t k_byte_off_3 = add_775 * 256;
                    const int32_t ks_off_3 = add_775 * 16;
                    ev_w2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_712 = l1_w2.slot[0];
                    const int32_t add_776 = col_b + 128;
                    const GMTensor<uint8_t> view_919 =
                        w_down_q[(((flat_e_l * 524288) + (col_b * 1024)) + k_byte_off_3)];
                    gm_to_l1_nd2nz(slot_712, view_919, 128, 256, 128, 1024);
                    const Tensor<uint8_t, Position::L1> slot_713 = l1_w2s.slot[0];
                    const GMTensor<uint8_t> view_920 = w_down_s[(((flat_e_l * 32768) + (col_b * 64)) + ks_off_3)];
                    gm_to_l1_mx_scale_nd2nz(slot_713, view_920, 128, 16, 64);
                    const Tensor<uint8_t, Position::L1> slot_714 = l1_w2.slot[1];
                    const GMTensor<uint8_t> view_921 =
                        w_down_q[(((flat_e_l * 524288) + (add_776 * 1024)) + k_byte_off_3)];
                    gm_to_l1_nd2nz(slot_714, view_921, 128, 256, 128, 1024);
                    const Tensor<uint8_t, Position::L1> slot_715 = l1_w2s.slot[1];
                    const GMTensor<uint8_t> view_922 = w_down_s[(((flat_e_l * 32768) + (add_776 * 64)) + ks_off_3)];
                    gm_to_l1_mx_scale_nd2nz(slot_715, view_922, 128, 16, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, view_916, slot_711, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_716 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_716, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_717 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_717, 128, 512, 128, 256);
                    ev_l0b2_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0b2_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, view_918, slot_711[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_718 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_718[128], 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_719 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_719[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                    ev_l0b1_valid.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0b2_valid.set();
                }
                ev_c0_ready.set();
                ev_c1_ready.set();
                ev_c0_ready.wait();
                const int64_t add_786 = m0_l_64 + vm0_l;
                const GMTensor<bfloat16_t> view_923 = sorted_output[((m0_l_64 * 512) + col_b)];
                l0c_to_gm_nz2nd(view_923, l0c0, vm0_l, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                ev_c0_valid.set();
                ev_c1_ready.wait();
                const GMTensor<bfloat16_t> view_924 = sorted_output[((m0_l_64 * 512) + (col_b + 128))];
                l0c_to_gm_nz2nd(view_924, l0c1, vm0_l, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                ev_c1_valid.set();
            }
            ev_hl1_valid.set();
        }
    }
    CUBE_READY<PIPE_FIX>(3);
    if (my_sh_tiles > 0) {
        PipeBarrier<PIPE_ALL>();
        const bool cmp_391 = has_mod != 0;
        int32_t n_fc2_halves_2_state = 0;
        int32_t sh_k_sc_2_state = 0;
        int32_t sh_n_src_a_2_state = 0;
        if (cmp_391) {
            n_fc2_halves_2_state = 2;
            sh_k_sc_2_state = 128;
            sh_n_src_a_2_state = 4096;
        } else {
            n_fc2_halves_2_state = 1;
            sh_k_sc_2_state = 64;
            sh_n_src_a_2_state = 2048;
        }
        const int32_t n_fc2_halves_2 = (int32_t)(n_fc2_halves_2_state);
        const int32_t sh_k_sc_2 = (int32_t)(sh_k_sc_2_state);
        const int32_t sh_n_src_a_2 = (int32_t)(sh_n_src_a_2_state);
        int32_t hw2_2b_9_state = 0;
        set_fixpipe_spr<float, float>(true, false, 0.0f, 0, false, false);
        for (int32_t w_sh_2 = 0; w_sh_2 < n_sh_waves; w_sh_2 += 1) {
            const int32_t hw2_2b_carry = (int32_t)(hw2_2b_9_state);
            const int32_t m0_idx_18 = w_sh_2 * 2;
            const int32_t m1_idx_14 = m0_idx_18 + 1;
            const int32_t sub_539 = (G - 1) - gid;
            const int32_t sh_tid_12 = sub_539 + (m0_idx_18 * G);
            const bool cmp_392 = sh_tid_12 < t0_sh;
            int32_t mod_id_65_state = 0;
            int32_t row_start_65_state = 0;
            int32_t vm_65_state = 0;
            if (cmp_392) {
                const int32_t row_start_61 = sh_tid_12 * 128;
                const int32_t vm_61 = Min(128, M0 - row_start_61);
                mod_id_65_state = 0;
                row_start_65_state = row_start_61;
                vm_65_state = vm_61;
            } else {
                const bool cmp_393 = sh_tid_12 < (t0_sh + t1_sh);
                int32_t mod_id_64_state = 0;
                int32_t row_start_64_state = 0;
                int32_t vm_64_state = 0;
                if (cmp_393) {
                    const int32_t local_t_24 = sh_tid_12 - t0_sh;
                    const int32_t row_start_62 = M0 + (local_t_24 * 128);
                    const int32_t vm_62 = Min(128, (M0 + M1) - row_start_62);
                    mod_id_64_state = 1;
                    row_start_64_state = row_start_62;
                    vm_64_state = vm_62;
                } else {
                    const int32_t local_t_25 = (sh_tid_12 - t0_sh) - t1_sh;
                    const int32_t add_793 = M0 + M1;
                    const int32_t row_start_63 = add_793 + (local_t_25 * 128);
                    const int32_t vm_63 = Min(128, (add_793 + M2) - row_start_63);
                    mod_id_64_state = 2;
                    row_start_64_state = row_start_63;
                    vm_64_state = vm_63;
                }
                const int32_t mod_id_64 = (int32_t)(mod_id_64_state);
                const int32_t row_start_64 = (int32_t)(row_start_64_state);
                const int32_t vm_64 = (int32_t)(vm_64_state);
                mod_id_65_state = mod_id_64;
                row_start_65_state = row_start_64;
                vm_65_state = vm_64;
            }
            const int32_t mod_id_65 = (int32_t)(mod_id_65_state);
            const int32_t row_start_65 = (int32_t)(row_start_65_state);
            const int32_t vm_65 = (int32_t)(vm_65_state);
            const bool cmp_394 = m1_idx_14 < my_sh_tiles;
            int32_t can_pair_17_state = 0;
            int32_t mod_id1_4_state = 0;
            int32_t row_start1_3_state = 0;
            int32_t vm_sh1_5_state = 0;
            if (cmp_394) {
                const int32_t sh_tid_13 = sub_539 + (m1_idx_14 * G);
                const bool cmp_395 = sh_tid_13 < t0_sh;
                int32_t mod_id_70_state = 0;
                int32_t row_start_70_state = 0;
                int32_t vm_70_state = 0;
                if (cmp_395) {
                    const int32_t row_start_66 = sh_tid_13 * 128;
                    const int32_t vm_66 = Min(128, M0 - row_start_66);
                    mod_id_70_state = 0;
                    row_start_70_state = row_start_66;
                    vm_70_state = vm_66;
                } else {
                    const bool cmp_396 = sh_tid_13 < (t0_sh + t1_sh);
                    int32_t mod_id_69_state = 0;
                    int32_t row_start_69_state = 0;
                    int32_t vm_69_state = 0;
                    if (cmp_396) {
                        const int32_t local_t_26 = sh_tid_13 - t0_sh;
                        const int32_t row_start_67 = M0 + (local_t_26 * 128);
                        const int32_t vm_67 = Min(128, (M0 + M1) - row_start_67);
                        mod_id_69_state = 1;
                        row_start_69_state = row_start_67;
                        vm_69_state = vm_67;
                    } else {
                        const int32_t local_t_27 = (sh_tid_13 - t0_sh) - t1_sh;
                        const int32_t add_798 = M0 + M1;
                        const int32_t row_start_68 = add_798 + (local_t_27 * 128);
                        const int32_t vm_68 = Min(128, (add_798 + M2) - row_start_68);
                        mod_id_69_state = 2;
                        row_start_69_state = row_start_68;
                        vm_69_state = vm_68;
                    }
                    const int32_t mod_id_69 = (int32_t)(mod_id_69_state);
                    const int32_t row_start_69 = (int32_t)(row_start_69_state);
                    const int32_t vm_69 = (int32_t)(vm_69_state);
                    mod_id_70_state = mod_id_69;
                    row_start_70_state = row_start_69;
                    vm_70_state = vm_69;
                }
                const int32_t mod_id_70 = (int32_t)(mod_id_70_state);
                const int32_t row_start_70 = (int32_t)(row_start_70_state);
                const int32_t vm_70 = (int32_t)(vm_70_state);
                const bool cmp_397 = has_mod == 0;
                int32_t can_pair_16_state = 0;
                if (cmp_397) {
                    can_pair_16_state = 1;
                } else {
                    const bool cmp_398 = mod_id_65 == mod_id_70;
                    int32_t can_pair_15_state = 0;
                    if (cmp_398) {
                        can_pair_15_state = 1;
                    } else {
                        can_pair_15_state = 0;
                    }
                    can_pair_16_state = (int32_t)(can_pair_15_state);
                }
                can_pair_17_state = (int32_t)(can_pair_16_state);
                mod_id1_4_state = mod_id_70;
                row_start1_3_state = row_start_70;
                vm_sh1_5_state = vm_70;
            } else {
                can_pair_17_state = 0;
                mod_id1_4_state = 0;
                row_start1_3_state = 0;
                vm_sh1_5_state = 0;
            }
            const int32_t can_pair_17 = (int32_t)(can_pair_17_state);
            const int32_t mod_id1_4 = (int32_t)(mod_id1_4_state);
            const int32_t row_start1_3 = (int32_t)(row_start1_3_state);
            const int32_t vm_sh1_5 = (int32_t)(vm_sh1_5_state);
            const bool cmp_399 = can_pair_17 != 0;
            int32_t hw2_2b_8_state = 0;
            if (cmp_399) {
                const int32_t mul_190 = gid * M_max;
                const int32_t m0_slot_1 = mul_190 + m0_idx_18;
                const int32_t m1_slot_1 = mul_190 + m1_idx_14;
                const int32_t h_base0_1 = m0_slot_1 * n_sh_h_chunks;
                const int32_t h_base1_1 = m1_slot_1 * n_sh_h_chunks;
                ev_x_valid.wait();
                const bool cmp_400 = vm_65 < 128;
                if (cmp_400) {
                    set_constant_to_l1(l1_x0, (uint8_t)((uint8_t)(0)), 1024);
                }
                const bool cmp_401 = vm_sh1_5 < 128;
                if (cmp_401) {
                    set_constant_to_l1(l1_x1, (uint8_t)((uint8_t)(0)), 1024);
                }
                bool choice_3_state = false;
                if (cmp_400) {
                    choice_3_state = true;
                } else {
                    choice_3_state = cmp_401;
                }
                const bool choice_3 = (bool)(choice_3_state);
                if (choice_3) {
                    PipeBarrier<PIPE_MTE2>();
                }
                const GMTensor<uint8_t> view_925 = sh_scale_ws[(m0_slot_1 * 16384)];
                gm_to_l1_mx_scale_nd2nz(l1_x0, view_925, vm_65, sh_k_sc_2, 128);
                const GMTensor<uint8_t> view_926 = sh_scale_ws[(m1_slot_1 * 16384)];
                gm_to_l1_mx_scale_nd2nz(l1_x1, view_926, vm_sh1_5, sh_k_sc_2, 128);
                ev_x_ready.set();
                ev_x_ready.wait();
                ev_w1_g_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_720 = l1_w1.slot[0];
                const Tensor<uint8_t, Position::L1> slot_721 = l1_w2.slot[1];
                const GMTensor<uint8_t> view_927 = w_sh_fc2_s;
                gm_to_l1_mx_scale_nd2nz(slot_720, view_927, 128, 64, 64);
                const GMTensor<uint8_t> view_928 = w_sh_fc2_s[8192];
                gm_to_l1_mx_scale_nd2nz(slot_721, view_928, 128, 64, 64);
                ev_w1_g_ready.set();
                ev_w1_g_ready.wait();
                ev_w1_g_valid.set();
                ev_hw2_valid.wait();
                if (cmp_400) {
                    const Tensor<uint8_t, Position::L1> slot_722 = sh_l1_a0.get(hw2_2b_carry);
                    set_constant_to_l1(slot_722, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_723 = sh_l1_a0.get(hw2_2b_carry);
                const GMTensor<uint8_t> view_929 = sh_h_ws[(h_base0_1 * 32768)];
                gm_to_l1_nd2nz(slot_723, view_929, vm_65, 256, 128, 256);
                if (cmp_401) {
                    const Tensor<uint8_t, Position::L1> slot_724 = sh_l1_a1.get(hw2_2b_carry);
                    set_constant_to_l1(slot_724, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_725 = sh_l1_a1.get(hw2_2b_carry);
                const GMTensor<uint8_t> view_930 = sh_h_ws[(h_base1_1 * 32768)];
                gm_to_l1_nd2nz(slot_725, view_930, vm_sh1_5, 256, 128, 256);
                const Tensor<uint8_t, Position::L1> slot_726 = sh_l1_w0.get(hw2_2b_carry);
                const Tensor<uint8_t, Position::L1> slot_727 = sh_l1_w1.get(hw2_2b_carry);
                const GMTensor<uint8_t> view_931 = w_sh_fc2_q;
                gm_to_l1_nd2nz(slot_726, view_931, 128, 256, 128, 1024);
                const GMTensor<uint8_t> view_932 = w_sh_fc2_q[131072];
                gm_to_l1_nd2nz(slot_727, view_932, 128, 256, 128, 1024);
                ev_hw2_ready.set();
                const Tensor<uint8_t, Position::L1> slot_728 = sh_l1_a0.get(hw2_2b_carry);
                const Tensor<uint8_t, Position::L1> slot_729 = sh_l1_w0.get(hw2_2b_carry);
                const Tensor<uint8_t, Position::L1> slot_730 = l1_w1.slot[0];
                const Tensor<uint8_t, Position::L1> slot_731 = sh_l1_w1.get(hw2_2b_carry);
                const Tensor<uint8_t, Position::L1> slot_732 = l1_w2.slot[1];
                const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_4 = l0a_x0_raw.as<fp4x2_e2m1_t>();
                const Tensor<uint8_t, Position::L0B> slot_733 = l0b_w1_raw.slot[0];
                const Tensor<fp4x2_e2m1_t, Position::L0B> l0b0_4 = l0b_w1_raw.slot[0].as<fp4x2_e2m1_t>();
                const Tensor<uint8_t, Position::L0B> slot_734 = l0b_w2_raw.slot[0];
                const Tensor<fp4x2_e2m1_t, Position::L0B> l0b1_4 = l0b_w2_raw.slot[0].as<fp4x2_e2m1_t>();
                ev_hw2_ready.wait();
                ev_l0b0_valid.wait();
                const Tensor<uint8_t, Position::L1> view_933 = sh_l1_w0.get(hw2_2b_carry);
                const Tensor<fp4x2_e2m1_t, Position::L1> view_934 = sh_l1_w0.get(hw2_2b_carry).as<fp4x2_e2m1_t>();
                l1_to_l0_mx<false>(l0b0_4, view_934, slot_730, 128, 2048, 128, 256);
                ev_l0b0_ready.set();
                ev_l0b1_valid.wait();
                const Tensor<uint8_t, Position::L1> view_935 = sh_l1_w1.get(hw2_2b_carry);
                const Tensor<fp4x2_e2m1_t, Position::L1> view_936 = sh_l1_w1.get(hw2_2b_carry).as<fp4x2_e2m1_t>();
                l1_to_l0_mx<false>(l0b1_4, view_936, slot_732, 128, 2048, 128, 256);
                ev_l0b1_ready.set();
                ev_l0ah0_valid.wait();
                const Tensor<uint8_t, Position::L1> view_937 = sh_l1_a0.get(hw2_2b_carry);
                const Tensor<fp4x2_e2m1_t, Position::L1> view_938 = sh_l1_a0.get(hw2_2b_carry).as<fp4x2_e2m1_t>();
                l1_to_l0_mx<false>(l0a0_4, view_938, l1_x0, 128, sh_n_src_a_2, 128, 256);
                ev_l0ah0_ready.set();
                const int32_t add_801 = hw2_2b_carry + 1;
                const int32_t h_slot0_1 = h_base0_1 + 1;
                const int32_t h_slot1_1 = h_base1_1 + 1;
                ev_hw2_valid.wait();
                if (cmp_400) {
                    const Tensor<uint8_t, Position::L1> slot_735 = sh_l1_a0.get(add_801);
                    set_constant_to_l1(slot_735, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_736 = sh_l1_a0.get(add_801);
                const GMTensor<uint8_t> view_939 = sh_h_ws[(h_slot0_1 * 32768)];
                gm_to_l1_nd2nz(slot_736, view_939, vm_65, 256, 128, 256);
                if (cmp_401) {
                    const Tensor<uint8_t, Position::L1> slot_737 = sh_l1_a1.get(add_801);
                    set_constant_to_l1(slot_737, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_738 = sh_l1_a1.get(add_801);
                const GMTensor<uint8_t> view_940 = sh_h_ws[(h_slot1_1 * 32768)];
                gm_to_l1_nd2nz(slot_738, view_940, vm_sh1_5, 256, 128, 256);
                const Tensor<uint8_t, Position::L1> slot_739 = sh_l1_w0.get(add_801);
                const Tensor<uint8_t, Position::L1> slot_740 = sh_l1_w1.get(add_801);
                const GMTensor<uint8_t> view_941 = w_sh_fc2_q[256];
                gm_to_l1_nd2nz(slot_739, view_941, 128, 256, 128, 1024);
                const GMTensor<uint8_t> view_942 = w_sh_fc2_q[131328];
                gm_to_l1_nd2nz(slot_740, view_942, 128, 256, 128, 1024);
                ev_hw2_ready.set();
                int32_t fc2_step_2_state = 0;
                int32_t hw2_2b_2_state = hw2_2b_carry;
                for (int32_t np_idx = 0; np_idx < 24; np_idx += 1) {
                    const int32_t fc2_step_carry = (int32_t)(fc2_step_2_state);
                    const int32_t hw2_2b_carry_1 = (int32_t)(hw2_2b_2_state);
                    const int32_t col0 = np_idx * 256;
                    const int32_t col1 = col0 + 128;
                    ev_c0_valid.wait();
                    ev_c1_valid.wait();
                    ev_c2_valid.wait();
                    ev_c3_valid.wait();
                    int32_t fc2_step_1_state = fc2_step_carry;
                    int32_t hw2_2b_1_state = hw2_2b_carry_1;
                    for (int32_t h_half = 0; h_half < n_fc2_halves_2; h_half += 1) {
                        const int32_t fc2_step_carry_1 = (int32_t)(fc2_step_1_state);
                        const int32_t hw2_2b_carry_2 = (int32_t)(hw2_2b_1_state);
                        const int32_t kp_base_2b = h_half * 4;
                        const bool cmp_408 = h_half == 0;
                        int32_t is_half0_2b_2_state = 0;
                        if (cmp_408) {
                            is_half0_2b_2_state = 1;
                        } else {
                            is_half0_2b_2_state = 0;
                        }
                        const int32_t is_half0_2b_2 = (int32_t)(is_half0_2b_2_state);
                        const bool has_mod_nxt = (h_half + 1) < n_fc2_halves_2;
                        bool has_nxt_fc2_state = false;
                        if (has_mod_nxt) {
                            has_nxt_fc2_state = has_mod_nxt;
                        } else {
                            has_nxt_fc2_state = (np_idx + 1) < 24;
                        }
                        const bool has_nxt_fc2 = (bool)(has_nxt_fc2_state);
                        const int32_t nxt_c0_2b = (np_idx + 1) * 256;
                        int32_t nxt_c0_2b_1_state = 0;
                        int32_t nxt_hh_2b_2_state = 0;
                        int32_t nxt_kp_2b_2_state = 0;
                        if (has_mod_nxt) {
                            nxt_c0_2b_1_state = col0;
                            nxt_hh_2b_2_state = 1;
                            nxt_kp_2b_2_state = 4;
                        } else {
                            nxt_c0_2b_1_state = nxt_c0_2b;
                            nxt_hh_2b_2_state = 0;
                            nxt_kp_2b_2_state = 0;
                        }
                        const int32_t nxt_c0_2b_1 = (int32_t)(nxt_c0_2b_1_state);
                        const int32_t nxt_hh_2b_2 = (int32_t)(nxt_hh_2b_2_state);
                        const int32_t nxt_kp_2b_2 = (int32_t)(nxt_kp_2b_2_state);
                        const int32_t add_805 = nxt_c0_2b_1 + 128;
                        ev_w1_g_valid.wait();
                        if (has_nxt_fc2) {
                            const Tensor<uint8_t, Position::L1> slot_741 = l1_w1.get((fc2_step_carry_1 + 1));
                            const Tensor<uint8_t, Position::L1> slot_742 = l1_w2.get((fc2_step_carry_1 + 2));
                            if (nxt_hh_2b_2 == 0) {
                                const GMTensor<uint8_t> view_943 = w_sh_fc2_s[(nxt_c0_2b_1 * 64)];
                                gm_to_l1_mx_scale_nd2nz(slot_741, view_943, 128, 64, 64);
                                const GMTensor<uint8_t> view_944 = w_sh_fc2_s[(add_805 * 64)];
                                gm_to_l1_mx_scale_nd2nz(slot_742, view_944, 128, 64, 64);
                            } else {
                                const GMTensor<uint8_t> view_945 =
                                    w_mod_fc2_s[((mod_id_65 * 393216) + (nxt_c0_2b_1 * 64))];
                                gm_to_l1_mx_scale_nd2nz(slot_741, view_945, 128, 64, 64);
                                const GMTensor<uint8_t> view_946 = w_mod_fc2_s[((mod_id_65 * 393216) + (add_805 * 64))];
                                gm_to_l1_mx_scale_nd2nz(slot_742, view_946, 128, 64, 64);
                            }
                        }
                        int32_t hw2_1_state = hw2_2b_carry_2;
                        for (int32_t kp_loc = 0; kp_loc < 4; kp_loc += 1) {
                            const int32_t hw2_carry = (int32_t)(hw2_1_state);
                            const bool cmp_411 = is_half0_2b_2 != 0;
                            int32_t is_first_2b_3_state = 0;
                            if (cmp_411) {
                                const bool cmp_412 = kp_loc == 0;
                                int32_t is_first_2b_2_state = 0;
                                if (cmp_412) {
                                    is_first_2b_2_state = 1;
                                } else {
                                    is_first_2b_2_state = 0;
                                }
                                is_first_2b_3_state = (int32_t)(is_first_2b_2_state);
                            } else {
                                is_first_2b_3_state = 0;
                            }
                            const int32_t is_first_2b_3 = (int32_t)(is_first_2b_3_state);
                            const int32_t add_812 = kp_base_2b + kp_loc;
                            const int32_t nxt_a_mx = (add_812 + 1) * 256;
                            const int32_t nxt_w_mx = (kp_loc + 1) * 256;
                            const bool cmp_413 = kp_loc == 3;
                            int32_t nxt_a_mx_4_state = 0;
                            int32_t nxt_w_mx_2_state = 0;
                            int32_t nxt_w_slot_2_state = 0;
                            if (cmp_413) {
                                int32_t nxt_a_mx_3_state = 0;
                                int32_t nxt_w_slot_1_state = 0;
                                if (has_nxt_fc2) {
                                    const int32_t nxt_w_slot = fc2_step_carry_1 + 1;
                                    nxt_a_mx_3_state = nxt_kp_2b_2 * 256;
                                    nxt_w_slot_1_state = nxt_w_slot;
                                } else {
                                    nxt_a_mx_3_state = 0;
                                    nxt_w_slot_1_state = fc2_step_carry_1;
                                }
                                const int32_t nxt_a_mx_3 = (int32_t)(nxt_a_mx_3_state);
                                const int32_t nxt_w_slot_1 = (int32_t)(nxt_w_slot_1_state);
                                nxt_a_mx_4_state = nxt_a_mx_3;
                                nxt_w_mx_2_state = 0;
                                nxt_w_slot_2_state = nxt_w_slot_1;
                            } else {
                                nxt_a_mx_4_state = nxt_a_mx;
                                nxt_w_mx_2_state = nxt_w_mx;
                                nxt_w_slot_2_state = fc2_step_carry_1;
                            }
                            const int32_t nxt_a_mx_4 = (int32_t)(nxt_a_mx_4_state);
                            const int32_t nxt_w_mx_2 = (int32_t)(nxt_w_mx_2_state);
                            const int32_t nxt_w_slot_2 = (int32_t)(nxt_w_slot_2_state);
                            const Tensor<uint8_t, Position::L1> slot_743 = sh_l1_a0.get(hw2_carry);
                            const Tensor<uint8_t, Position::L1> slot_744 = sh_l1_a1.get(hw2_carry);
                            const Tensor<uint8_t, Position::L1> slot_745 = sh_l1_w0.get(hw2_carry);
                            const Tensor<uint8_t, Position::L1> slot_746 = l1_w1.get(fc2_step_carry_1);
                            const Tensor<uint8_t, Position::L1> slot_747 = sh_l1_w1.get(hw2_carry);
                            const Tensor<uint8_t, Position::L1> slot_748 = l1_w2.get((fc2_step_carry_1 + 1));
                            const int32_t add_816 = hw2_carry + 1;
                            const Tensor<uint8_t, Position::L1> slot_749 = sh_l1_a0.get(add_816);
                            const Tensor<uint8_t, Position::L1> slot_750 = sh_l1_w0.get(add_816);
                            const Tensor<uint8_t, Position::L1> slot_751 = l1_w1.get(nxt_w_slot_2);
                            const Tensor<uint8_t, Position::L1> slot_752 = sh_l1_w1.get(add_816);
                            const Tensor<uint8_t, Position::L1> slot_753 = l1_w2.get((nxt_w_slot_2 + 1));
                            const int32_t mul_192 = add_812 * 256;
                            const int32_t mul_193 = kp_loc * 256;
                            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_5 = l0a_x0_raw.as<fp4x2_e2m1_t>();
                            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_3 = l0a_x1_raw.as<fp4x2_e2m1_t>();
                            const Tensor<uint8_t, Position::L0B> slot_754 = l0b_w1_raw.slot[0];
                            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b0_5 = l0b_w1_raw.slot[0].as<fp4x2_e2m1_t>();
                            const Tensor<uint8_t, Position::L0B> slot_755 = l0b_w2_raw.slot[0];
                            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b1_5 = l0b_w2_raw.slot[0].as<fp4x2_e2m1_t>();
                            const Tensor<uint8_t, Position::L0B> slot_756 = l0b_w2_raw.slot[1];
                            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_3 = l0b_w2_raw.slot[1].as<fp4x2_e2m1_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            const bool cmp_414 = is_first_2b_3 != 0;
                            if (cmp_414) {
                                mmad_mx(l0c0, l0a0_5, l0b0_5, 128, 128, 256, true);
                            } else {
                                mmad_mx(l0c0, l0a0_5, l0b0_5, 128, 128, 256, false);
                            }
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_947 = sh_l1_a1.get(hw2_carry);
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_948 =
                                sh_l1_a1.get(hw2_carry).as<fp4x2_e2m1_t>();
                            l1_to_l0_mx<false>(l0a1_3, view_948, l1_x1[mul_192], 128, sh_n_src_a_2, 128, 256);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            if (cmp_414) {
                                mmad_mx(l0c2, l0a1_3, l0b0_5, 128, 128, 256, true);
                            } else {
                                mmad_mx(l0c2, l0a1_3, l0b0_5, 128, 128, 256, false);
                            }
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_949 = sh_l1_w0.get(hw2_carry)[16384];
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_950 =
                                sh_l1_w0.get(hw2_carry).as<fp4x2_e2m1_t>()[16384];
                            const int32_t add_821 = mul_193 + 128;
                            l1_to_l0_mx<false>(l0b2_3, view_950, slot_746[add_821], 128, 2048, 128, 256);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            if (cmp_414) {
                                mmad_mx(l0c1, l0a0_5, l0b1_5, 128, 128, 256, true);
                            } else {
                                mmad_mx(l0c1, l0a0_5, l0b1_5, 128, 128, 256, false);
                            }
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_951 = sh_l1_w1.get(hw2_carry)[16384];
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_952 =
                                sh_l1_w1.get(hw2_carry).as<fp4x2_e2m1_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_5, view_952, slot_748[add_821], 128, 2048, 128, 256);
                            ev_l0b0_ready.set();
                            if (cmp_414) {
                                mmad_mx(l0c3, l0a1_3, l0b1_5, 128, 128, 256, true);
                            } else {
                                mmad_mx(l0c3, l0a1_3, l0b1_5, 128, 128, 256, false);
                            }
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_953 = sh_l1_a0.get(hw2_carry)[16384];
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_954 =
                                sh_l1_a0.get(hw2_carry).as<fp4x2_e2m1_t>()[16384];
                            const int32_t add_823 = mul_192 + 128;
                            l1_to_l0_mx<false>(l0a0_5, view_954, l1_x0[add_823], 128, sh_n_src_a_2, 128, 256);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_5, l0b0_5, 128, 128, 256, false);
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_955 = sh_l1_a1.get(hw2_carry)[16384];
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_956 =
                                sh_l1_a1.get(hw2_carry).as<fp4x2_e2m1_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_3, view_956, l1_x1[add_823], 128, sh_n_src_a_2, 128, 256);
                            ev_hw2_valid.set();
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a1_3, l0b0_5, 128, 128, 256, false);
                            ev_l0b0_valid.set();
                            ev_hw2_ready.wait();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_957 = sh_l1_w1.get(add_816);
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_958 =
                                sh_l1_w1.get(add_816).as<fp4x2_e2m1_t>();
                            l1_to_l0_mx<false>(l0b1_5, view_958, slot_753[nxt_w_mx_2], 128, 2048, 128, 256);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c0, l0a0_5, l0b2_3, 128, 128, 256, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_959 = sh_l1_w0.get(add_816);
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_960 =
                                sh_l1_w0.get(add_816).as<fp4x2_e2m1_t>();
                            l1_to_l0_mx<false>(l0b0_5, view_960, slot_751[nxt_w_mx_2], 128, 2048, 128, 256);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c2, l0a1_3, l0b2_3, 128, 128, 256, false);
                            ev_l0ah1_valid.set();
                            ev_l0b2_valid.set();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_961 = sh_l1_a0.get(add_816);
                            const Tensor<fp4x2_e2m1_t, Position::L1> view_962 =
                                sh_l1_a0.get(add_816).as<fp4x2_e2m1_t>();
                            l1_to_l0_mx<false>(l0a0_5, view_962, l1_x0[nxt_a_mx_4], 128, sh_n_src_a_2, 128, 256);
                            ev_l0ah0_ready.set();
                            const bool cmp_418 = kp_loc < 2;
                            bool do_load_2b_state = false;
                            if (cmp_418) {
                                do_load_2b_state = cmp_418;
                            } else {
                                do_load_2b_state = has_nxt_fc2;
                            }
                            const bool do_load_2b = (bool)(do_load_2b_state);
                            const int32_t ld_kp = add_812 + 2;
                            const bool cmp_419 = kp_loc >= 2;
                            int32_t ld_col0_state = 0;
                            int32_t ld_col1_state = 0;
                            int32_t ld_kp_2_state = 0;
                            if (cmp_419) {
                                const int32_t sub_554 = kp_loc + -2;
                                const int32_t ld_kp_1 = nxt_kp_2b_2 + sub_554;
                                ld_col0_state = nxt_c0_2b_1;
                                ld_col1_state = add_805;
                                ld_kp_2_state = ld_kp_1;
                            } else {
                                ld_col0_state = col0;
                                ld_col1_state = col1;
                                ld_kp_2_state = ld_kp;
                            }
                            const int32_t ld_col0 = (int32_t)(ld_col0_state);
                            const int32_t ld_col1 = (int32_t)(ld_col1_state);
                            const int32_t ld_kp_2 = (int32_t)(ld_kp_2_state);
                            if (do_load_2b) {
                                const int32_t add_826 = add_816 + 1;
                                const int32_t h_slot0_2 = h_base0_1 + ld_kp_2;
                                const int32_t h_slot1_2 = h_base1_1 + ld_kp_2;
                                ev_hw2_valid.wait();
                                if (vm_65 < 128) {
                                    const Tensor<uint8_t, Position::L1> slot_757 = sh_l1_a0.get(add_826);
                                    set_constant_to_l1(slot_757, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<uint8_t, Position::L1> slot_758 = sh_l1_a0.get(add_826);
                                const GMTensor<uint8_t> view_963 = sh_h_ws[(h_slot0_2 * 32768)];
                                gm_to_l1_nd2nz(slot_758, view_963, vm_65, 256, 128, 256);
                                if (vm_sh1_5 < 128) {
                                    const Tensor<uint8_t, Position::L1> slot_759 = sh_l1_a1.get(add_826);
                                    set_constant_to_l1(slot_759, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<uint8_t, Position::L1> slot_760 = sh_l1_a1.get(add_826);
                                const GMTensor<uint8_t> view_964 = sh_h_ws[(h_slot1_2 * 32768)];
                                gm_to_l1_nd2nz(slot_760, view_964, vm_sh1_5, 256, 128, 256);
                                const Tensor<uint8_t, Position::L1> slot_761 = sh_l1_w0.get(add_826);
                                const Tensor<uint8_t, Position::L1> slot_762 = sh_l1_w1.get(add_826);
                                if (ld_kp_2 < 4) {
                                    const int32_t k_boff_2 = ld_kp_2 * 256;
                                    const GMTensor<uint8_t> view_965 = w_sh_fc2_q[((ld_col0 * 1024) + k_boff_2)];
                                    gm_to_l1_nd2nz(slot_761, view_965, 128, 256, 128, 1024);
                                    const GMTensor<uint8_t> view_966 = w_sh_fc2_q[((ld_col1 * 1024) + k_boff_2)];
                                    gm_to_l1_nd2nz(slot_762, view_966, 128, 256, 128, 1024);
                                } else {
                                    const int32_t sub_559 = ld_kp_2 + -4;
                                    const int32_t k_boff_3 = sub_559 * 256;
                                    const GMTensor<uint8_t> view_967 =
                                        w_mod_fc2_q[(((mod_id_65 * 6291456) + (ld_col0 * 1024)) + k_boff_3)];
                                    gm_to_l1_nd2nz(slot_761, view_967, 128, 256, 128, 1024);
                                    const GMTensor<uint8_t> view_968 =
                                        w_mod_fc2_q[(((mod_id_65 * 6291456) + (ld_col1 * 1024)) + k_boff_3)];
                                    gm_to_l1_nd2nz(slot_762, view_968, 128, 256, 128, 1024);
                                }
                                ev_hw2_ready.set();
                            } else {
                                ev_hw2_valid.wait();
                                ev_hw2_ready.set();
                            }
                            hw2_1_state = add_816;
                        }
                        const int32_t hw2_1 = (int32_t)(hw2_1_state);
                        ev_w1_g_valid.set();
                        fc2_step_1_state = fc2_step_carry_1 + 1;
                        hw2_2b_1_state = hw2_1;
                    }
                    const int32_t fc2_step_1 = (int32_t)(fc2_step_1_state);
                    const int32_t hw2_2b_1 = (int32_t)(hw2_2b_1_state);
                    ev_c0_ready.set();
                    ev_c1_ready.set();
                    ev_c2_ready.set();
                    ev_c3_ready.set();
                    ev_c0_ready.wait();
                    const GMTensor<bfloat16_t> view_969 = out_shared[((row_start_65 * 6144) + col0)];
                    l0c_to_gm_nz2nd(view_969, l0c0, vm_65, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c0_valid.set();
                    ev_c1_ready.wait();
                    const GMTensor<bfloat16_t> view_970 = out_shared[((row_start_65 * 6144) + col1)];
                    l0c_to_gm_nz2nd(view_970, l0c1, vm_65, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c1_valid.set();
                    ev_c2_ready.wait();
                    const GMTensor<bfloat16_t> view_971 = out_shared[((row_start1_3 * 6144) + col0)];
                    l0c_to_gm_nz2nd(
                        view_971, l0c2, vm_sh1_5, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c2_valid.set();
                    ev_c3_ready.wait();
                    const GMTensor<bfloat16_t> view_972 = out_shared[((row_start1_3 * 6144) + col1)];
                    l0c_to_gm_nz2nd(
                        view_972, l0c3, vm_sh1_5, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c3_valid.set();
                    fc2_step_2_state = fc2_step_1;
                    hw2_2b_2_state = hw2_2b_1;
                }
                const int32_t hw2_2b_2 = (int32_t)(hw2_2b_2_state);
                ev_l0b1_ready.wait();
                ev_l0b1_valid.set();
                ev_l0b0_ready.wait();
                ev_l0b0_valid.set();
                ev_l0ah0_ready.wait();
                ev_l0ah0_valid.set();
                ev_hw2_ready.wait();
                ev_hw2_valid.set();
                ev_hw2_valid.set();
                ev_x_valid.set();
                hw2_2b_8_state = hw2_2b_2;
            } else {
                const int32_t m_end_2 = Min(m0_idx_18 + 2, my_sh_tiles);
                int32_t hw2_2b_7_state = hw2_2b_carry;
                for (int32_t m_idx_2 = m0_idx_18; m_idx_2 < m_end_2; m_idx_2 += 1) {
                    const int32_t hw2_2b_carry_3 = (int32_t)(hw2_2b_7_state);
                    const bool cmp_423 = m_idx_2 != m0_idx_18;
                    int32_t mod_id_71_state = 0;
                    int32_t row_start_71_state = 0;
                    int32_t vm_sh_2_state = 0;
                    if (cmp_423) {
                        mod_id_71_state = mod_id1_4;
                        row_start_71_state = row_start1_3;
                        vm_sh_2_state = vm_sh1_5;
                    } else {
                        mod_id_71_state = mod_id_65;
                        row_start_71_state = row_start_65;
                        vm_sh_2_state = vm_65;
                    }
                    const int32_t mod_id_71 = (int32_t)(mod_id_71_state);
                    const int32_t row_start_71 = (int32_t)(row_start_71_state);
                    const int32_t vm_sh_2 = (int32_t)(vm_sh_2_state);
                    const int32_t m_slot_1 = (gid * M_max) + m_idx_2;
                    const int32_t h_base_1 = m_slot_1 * n_sh_h_chunks;
                    int32_t hw2_2b_6_state = hw2_2b_carry_3;
                    for (int32_t nq_idx = 0; nq_idx < 12; nq_idx += 1) {
                        const int32_t hw2_2b_carry_4 = (int32_t)(hw2_2b_6_state);
                        const int32_t col0_1 = nq_idx * 512;
                        const int32_t col1_1 = col0_1 + 128;
                        const int32_t col2 = col0_1 + 256;
                        const int32_t col3 = col0_1 + 384;
                        ev_c0_valid.wait();
                        ev_c1_valid.wait();
                        ev_c2_valid.wait();
                        ev_c3_valid.wait();
                        int32_t hw2_2b_5_state = hw2_2b_carry_4;
                        for (int32_t h_half_1 = 0; h_half_1 < n_fc2_halves_2; h_half_1 += 1) {
                            const int32_t hw2_2b_carry_5 = (int32_t)(hw2_2b_5_state);
                            const int32_t kp_base = h_half_1 * 4;
                            ev_w1_g_valid.wait();
                            const bool cmp_424 = h_half_1 == 0;
                            if (cmp_424) {
                                const GMTensor<uint8_t> view_973 = w_sh_fc2_s[(col0_1 * 64)];
                                gm_to_l1_mx_scale_nd2nz(l1_x0, view_973, 128, 64, 64);
                                const GMTensor<uint8_t> view_974 = w_sh_fc2_s[(col1_1 * 64)];
                                gm_to_l1_mx_scale_nd2nz(l1_x1, view_974, 128, 64, 64);
                            } else {
                                const GMTensor<uint8_t> view_975 = w_mod_fc2_s[((mod_id_71 * 393216) + (col0_1 * 64))];
                                gm_to_l1_mx_scale_nd2nz(l1_x0, view_975, 128, 64, 64);
                                const GMTensor<uint8_t> view_976 = w_mod_fc2_s[((mod_id_71 * 393216) + (col1_1 * 64))];
                                gm_to_l1_mx_scale_nd2nz(l1_x1, view_976, 128, 64, 64);
                            }
                            const Tensor<uint8_t, Position::L1> slot_763 = l1_w1.slot[0];
                            const Tensor<uint8_t, Position::L1> slot_764 = l1_w1.slot[1];
                            if (cmp_424) {
                                const GMTensor<uint8_t> view_977 = w_sh_fc2_s[(col2 * 64)];
                                gm_to_l1_mx_scale_nd2nz(slot_763, view_977, 128, 64, 64);
                                const GMTensor<uint8_t> view_978 = w_sh_fc2_s[(col3 * 64)];
                                gm_to_l1_mx_scale_nd2nz(slot_764, view_978, 128, 64, 64);
                            } else {
                                const GMTensor<uint8_t> view_979 = w_mod_fc2_s[((mod_id_71 * 393216) + (col2 * 64))];
                                gm_to_l1_mx_scale_nd2nz(slot_763, view_979, 128, 64, 64);
                                const GMTensor<uint8_t> view_980 = w_mod_fc2_s[((mod_id_71 * 393216) + (col3 * 64))];
                                gm_to_l1_mx_scale_nd2nz(slot_764, view_980, 128, 64, 64);
                            }
                            ev_w1_g_ready.set();
                            ev_w1_g_ready.wait();
                            const int32_t h_slot = h_base_1 + kp_base;
                            const int32_t k4_col_12 = h_half_1 * 64;
                            ev_hw2_valid.wait();
                            if (vm_sh_2 < 128) {
                                const Tensor<uint8_t, Position::L1> slot_765 = sh_l1_a0.get(hw2_2b_carry_5);
                                set_constant_to_l1(slot_765, (uint8_t)((uint8_t)(0)), 1024);
                                const Tensor<uint8_t, Position::L1> slot_766 = sh_l1_as0.get(hw2_2b_carry_5);
                                set_constant_to_l1(slot_766, (uint8_t)((uint8_t)(0)), 64);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const Tensor<uint8_t, Position::L1> slot_767 = sh_l1_a0.get(hw2_2b_carry_5);
                            const GMTensor<uint8_t> view_981 = sh_h_ws[(h_slot * 32768)];
                            gm_to_l1_nd2nz(slot_767, view_981, vm_sh_2, 256, 128, 256);
                            const Tensor<uint8_t, Position::L1> slot_768 = sh_l1_as0.get(hw2_2b_carry_5);
                            const GMTensor<uint8_t> view_982 = sh_scale_ws[((m_slot_1 * 16384) + k4_col_12)];
                            gm_to_l1_mx_scale_nd2nz(slot_768, view_982, vm_sh_2, 16, 128);
                            const Tensor<uint8_t, Position::L1> slot_769 = sh_l1_w0.get(hw2_2b_carry_5);
                            const Tensor<uint8_t, Position::L1> slot_770 = sh_l1_w1.get(hw2_2b_carry_5);
                            const bool cmp_427 = kp_base < 4;
                            if (cmp_427) {
                                const int32_t k_boff_4 = h_half_1 * 1024;
                                const GMTensor<uint8_t> view_983 = w_sh_fc2_q[((col0_1 * 1024) + k_boff_4)];
                                gm_to_l1_nd2nz(slot_769, view_983, 128, 256, 128, 1024);
                                const GMTensor<uint8_t> view_984 = w_sh_fc2_q[((col1_1 * 1024) + k_boff_4)];
                                gm_to_l1_nd2nz(slot_770, view_984, 128, 256, 128, 1024);
                            } else {
                                const int32_t sub_585 = kp_base + -4;
                                const int32_t k_boff_5 = sub_585 * 256;
                                const GMTensor<uint8_t> view_985 =
                                    w_mod_fc2_q[(((mod_id_71 * 6291456) + (col0_1 * 1024)) + k_boff_5)];
                                gm_to_l1_nd2nz(slot_769, view_985, 128, 256, 128, 1024);
                                const GMTensor<uint8_t> view_986 =
                                    w_mod_fc2_q[(((mod_id_71 * 6291456) + (col1_1 * 1024)) + k_boff_5)];
                                gm_to_l1_nd2nz(slot_770, view_986, 128, 256, 128, 1024);
                            }
                            const Tensor<uint8_t, Position::L1> slot_771 = sh_l1_a1.get(hw2_2b_carry_5);
                            const Tensor<uint8_t, Position::L1> slot_772 = l1_w2.get(hw2_2b_carry_5);
                            if (cmp_427) {
                                const int32_t k_boff_6 = h_half_1 * 1024;
                                const GMTensor<uint8_t> view_987 = w_sh_fc2_q[((col2 * 1024) + k_boff_6)];
                                gm_to_l1_nd2nz(slot_771, view_987, 128, 256, 128, 1024);
                                const GMTensor<uint8_t> view_988 = w_sh_fc2_q[((col3 * 1024) + k_boff_6)];
                                gm_to_l1_nd2nz(slot_772, view_988, 128, 256, 128, 1024);
                            } else {
                                const int32_t sub_594 = kp_base + -4;
                                const int32_t k_boff_7 = sub_594 * 256;
                                const GMTensor<uint8_t> view_989 =
                                    w_mod_fc2_q[(((mod_id_71 * 6291456) + (col2 * 1024)) + k_boff_7)];
                                gm_to_l1_nd2nz(slot_771, view_989, 128, 256, 128, 1024);
                                const GMTensor<uint8_t> view_990 =
                                    w_mod_fc2_q[(((mod_id_71 * 6291456) + (col3 * 1024)) + k_boff_7)];
                                gm_to_l1_nd2nz(slot_772, view_990, 128, 256, 128, 1024);
                            }
                            ev_hw2_ready.set();
                            int32_t hw2_2b_4_state = hw2_2b_carry_5;
                            for (int32_t kp_loc_1 = 0; kp_loc_1 < 4; kp_loc_1 += 1) {
                                const int32_t hw2_2b_carry_6 = (int32_t)(hw2_2b_4_state);
                                if ((kp_loc_1 + 1) < 4) {
                                    const int32_t add_872 = (kp_base + kp_loc_1) + 1;
                                    const int32_t add_873 = hw2_2b_carry_6 + 1;
                                    const int32_t h_slot_1 = h_base_1 + add_872;
                                    const int32_t k4_col_13 = add_872 * 16;
                                    ev_hw2_valid.wait();
                                    if (vm_sh_2 < 128) {
                                        const Tensor<uint8_t, Position::L1> slot_773 = sh_l1_a0.get(add_873);
                                        set_constant_to_l1(slot_773, (uint8_t)((uint8_t)(0)), 1024);
                                        const Tensor<uint8_t, Position::L1> slot_774 = sh_l1_as0.get(add_873);
                                        set_constant_to_l1(slot_774, (uint8_t)((uint8_t)(0)), 64);
                                        PipeBarrier<PIPE_MTE2>();
                                    }
                                    const Tensor<uint8_t, Position::L1> slot_775 = sh_l1_a0.get(add_873);
                                    const GMTensor<uint8_t> view_991 = sh_h_ws[(h_slot_1 * 32768)];
                                    gm_to_l1_nd2nz(slot_775, view_991, vm_sh_2, 256, 128, 256);
                                    const Tensor<uint8_t, Position::L1> slot_776 = sh_l1_as0.get(add_873);
                                    const GMTensor<uint8_t> view_992 = sh_scale_ws[((m_slot_1 * 16384) + k4_col_13)];
                                    gm_to_l1_mx_scale_nd2nz(slot_776, view_992, vm_sh_2, 16, 128);
                                    const Tensor<uint8_t, Position::L1> slot_777 = sh_l1_w0.get(add_873);
                                    const Tensor<uint8_t, Position::L1> slot_778 = sh_l1_w1.get(add_873);
                                    const bool cmp_431 = add_872 < 4;
                                    if (cmp_431) {
                                        const int32_t k_boff_8 = add_872 * 256;
                                        const GMTensor<uint8_t> view_993 = w_sh_fc2_q[((col0_1 * 1024) + k_boff_8)];
                                        gm_to_l1_nd2nz(slot_777, view_993, 128, 256, 128, 1024);
                                        const GMTensor<uint8_t> view_994 = w_sh_fc2_q[((col1_1 * 1024) + k_boff_8)];
                                        gm_to_l1_nd2nz(slot_778, view_994, 128, 256, 128, 1024);
                                    } else {
                                        const int32_t k_boff_9 = (add_872 - 4) * 256;
                                        const GMTensor<uint8_t> view_995 =
                                            w_mod_fc2_q[(((mod_id_71 * 6291456) + (col0_1 * 1024)) + k_boff_9)];
                                        gm_to_l1_nd2nz(slot_777, view_995, 128, 256, 128, 1024);
                                        const GMTensor<uint8_t> view_996 =
                                            w_mod_fc2_q[(((mod_id_71 * 6291456) + (col1_1 * 1024)) + k_boff_9)];
                                        gm_to_l1_nd2nz(slot_778, view_996, 128, 256, 128, 1024);
                                    }
                                    const Tensor<uint8_t, Position::L1> slot_779 = sh_l1_a1.get(add_873);
                                    const Tensor<uint8_t, Position::L1> slot_780 = l1_w2.get(add_873);
                                    if (cmp_431) {
                                        const int32_t k_boff_10 = add_872 * 256;
                                        const GMTensor<uint8_t> view_997 = w_sh_fc2_q[((col2 * 1024) + k_boff_10)];
                                        gm_to_l1_nd2nz(slot_779, view_997, 128, 256, 128, 1024);
                                        const GMTensor<uint8_t> view_998 = w_sh_fc2_q[((col3 * 1024) + k_boff_10)];
                                        gm_to_l1_nd2nz(slot_780, view_998, 128, 256, 128, 1024);
                                    } else {
                                        const int32_t k_boff_11 = (add_872 - 4) * 256;
                                        const GMTensor<uint8_t> view_999 =
                                            w_mod_fc2_q[(((mod_id_71 * 6291456) + (col2 * 1024)) + k_boff_11)];
                                        gm_to_l1_nd2nz(slot_779, view_999, 128, 256, 128, 1024);
                                        const GMTensor<uint8_t> view_1000 =
                                            w_mod_fc2_q[(((mod_id_71 * 6291456) + (col3 * 1024)) + k_boff_11)];
                                        gm_to_l1_nd2nz(slot_780, view_1000, 128, 256, 128, 1024);
                                    }
                                    ev_hw2_ready.set();
                                } else {
                                    ev_hw2_valid.wait();
                                    ev_hw2_ready.set();
                                }
                                const bool cmp_433 = h_half_1 == 0;
                                int32_t is_first_2bs_3_state = 0;
                                if (cmp_433) {
                                    const bool cmp_434 = kp_loc_1 == 0;
                                    int32_t is_first_2bs_2_state = 0;
                                    if (cmp_434) {
                                        is_first_2bs_2_state = 1;
                                    } else {
                                        is_first_2bs_2_state = 0;
                                    }
                                    is_first_2bs_3_state = (int32_t)(is_first_2bs_2_state);
                                } else {
                                    is_first_2bs_3_state = 0;
                                }
                                const int32_t is_first_2bs_3 = (int32_t)(is_first_2bs_3_state);
                                const Tensor<uint8_t, Position::L1> slot_781 = sh_l1_a0.get(hw2_2b_carry_6);
                                const Tensor<uint8_t, Position::L1> slot_782 = sh_l1_as0.get(hw2_2b_carry_6);
                                const Tensor<uint8_t, Position::L1> slot_783 = sh_l1_w0.get(hw2_2b_carry_6);
                                const Tensor<uint8_t, Position::L1> slot_784 = sh_l1_w1.get(hw2_2b_carry_6);
                                const Tensor<uint8_t, Position::L1> slot_785 = sh_l1_a1.get(hw2_2b_carry_6);
                                const Tensor<uint8_t, Position::L1> slot_786 = l1_w1.slot[0];
                                const Tensor<uint8_t, Position::L1> slot_787 = l1_w2.get(hw2_2b_carry_6);
                                const Tensor<uint8_t, Position::L1> slot_788 = l1_w1.slot[1];
                                const int32_t mul_195 = kp_loc_1 * 256;
                                const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_6 = l0a_x0_raw.as<fp4x2_e2m1_t>();
                                const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_4 = l0a_x1_raw.as<fp4x2_e2m1_t>();
                                const Tensor<uint8_t, Position::L0B> slot_789 = l0b_w1_raw.slot[0];
                                const Tensor<fp4x2_e2m1_t, Position::L0B> l0b0_6 =
                                    l0b_w1_raw.slot[0].as<fp4x2_e2m1_t>();
                                const Tensor<uint8_t, Position::L0B> slot_790 = l0b_w2_raw.slot[0];
                                const Tensor<fp4x2_e2m1_t, Position::L0B> l0b1_6 =
                                    l0b_w2_raw.slot[0].as<fp4x2_e2m1_t>();
                                const Tensor<uint8_t, Position::L0B> slot_791 = l0b_w2_raw.slot[1];
                                const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_4 =
                                    l0b_w2_raw.slot[1].as<fp4x2_e2m1_t>();
                                ev_hw2_ready.wait();
                                ev_l0ah0_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1001 = sh_l1_a0.get(hw2_2b_carry_6);
                                const Tensor<fp4x2_e2m1_t, Position::L1> view_1002 =
                                    sh_l1_a0.get(hw2_2b_carry_6).as<fp4x2_e2m1_t>();
                                l1_to_l0_mx<false>(l0a0_6, view_1002, slot_782, 128, 512, 128, 256);
                                ev_l0ah0_ready.set();
                                ev_l0b0_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1003 = sh_l1_w0.get(hw2_2b_carry_6);
                                const Tensor<fp4x2_e2m1_t, Position::L1> view_1004 =
                                    sh_l1_w0.get(hw2_2b_carry_6).as<fp4x2_e2m1_t>();
                                l1_to_l0_mx<false>(l0b0_6, view_1004, l1_x0[mul_195], 128, 2048, 128, 256);
                                ev_l0b0_ready.set();
                                ev_l0b1_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1005 = sh_l1_w1.get(hw2_2b_carry_6);
                                const Tensor<fp4x2_e2m1_t, Position::L1> view_1006 =
                                    sh_l1_w1.get(hw2_2b_carry_6).as<fp4x2_e2m1_t>();
                                l1_to_l0_mx<false>(l0b1_6, view_1006, l1_x1[mul_195], 128, 2048, 128, 256);
                                ev_l0b1_ready.set();
                                ev_l0b2_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1007 = sh_l1_a1.get(hw2_2b_carry_6);
                                const Tensor<fp4x2_e2m1_t, Position::L1> view_1008 =
                                    sh_l1_a1.get(hw2_2b_carry_6).as<fp4x2_e2m1_t>();
                                l1_to_l0_mx<false>(l0b2_4, view_1008, slot_786[mul_195], 128, 2048, 128, 256);
                                ev_l0b2_ready.set();
                                ev_l0ah1_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1009 = sh_l1_a0.get(hw2_2b_carry_6)[16384];
                                const Tensor<fp4x2_e2m1_t, Position::L1> view_1010 =
                                    sh_l1_a0.get(hw2_2b_carry_6).as<fp4x2_e2m1_t>()[16384];
                                l1_to_l0_mx<false>(l0a1_4, view_1010, slot_782[128], 128, 512, 128, 256);
                                ev_l0ah1_ready.set();
                                ev_l0ah0_ready.wait();
                                ev_l0b0_ready.wait();
                                const bool cmp_435 = is_first_2bs_3 != 0;
                                if (cmp_435) {
                                    mmad_mx(l0c0, l0a0_6, l0b0_6, 128, 128, 256, true);
                                } else {
                                    mmad_mx(l0c0, l0a0_6, l0b0_6, 128, 128, 256, false);
                                }
                                ev_l0b0_valid.set();
                                ev_l0b0_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1011 = l1_w2.get(hw2_2b_carry_6);
                                const Tensor<fp4x2_e2m1_t, Position::L1> view_1012 =
                                    l1_w2.get(hw2_2b_carry_6).as<fp4x2_e2m1_t>();
                                l1_to_l0_mx<false>(l0b0_6, view_1012, slot_788[mul_195], 128, 2048, 128, 256);
                                ev_l0b0_ready.set();
                                ev_l0b1_ready.wait();
                                if (cmp_435) {
                                    mmad_mx(l0c1, l0a0_6, l0b1_6, 128, 128, 256, true);
                                } else {
                                    mmad_mx(l0c1, l0a0_6, l0b1_6, 128, 128, 256, false);
                                }
                                ev_l0b1_valid.set();
                                ev_l0b1_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1013 = sh_l1_w0.get(hw2_2b_carry_6)[16384];
                                const Tensor<fp4x2_e2m1_t, Position::L1> view_1014 =
                                    sh_l1_w0.get(hw2_2b_carry_6).as<fp4x2_e2m1_t>()[16384];
                                const int32_t add_891 = mul_195 + 128;
                                l1_to_l0_mx<false>(l0b1_6, view_1014, l1_x0[add_891], 128, 2048, 128, 256);
                                ev_l0b1_ready.set();
                                ev_l0b2_ready.wait();
                                if (cmp_435) {
                                    mmad_mx(l0c2, l0a0_6, l0b2_4, 128, 128, 256, true);
                                } else {
                                    mmad_mx(l0c2, l0a0_6, l0b2_4, 128, 128, 256, false);
                                }
                                ev_l0b2_valid.set();
                                ev_l0b2_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1015 = sh_l1_w1.get(hw2_2b_carry_6)[16384];
                                const Tensor<fp4x2_e2m1_t, Position::L1> view_1016 =
                                    sh_l1_w1.get(hw2_2b_carry_6).as<fp4x2_e2m1_t>()[16384];
                                l1_to_l0_mx<false>(l0b2_4, view_1016, l1_x1[add_891], 128, 2048, 128, 256);
                                ev_l0b2_ready.set();
                                ev_l0b0_ready.wait();
                                if (cmp_435) {
                                    mmad_mx(l0c3, l0a0_6, l0b0_6, 128, 128, 256, true);
                                } else {
                                    mmad_mx(l0c3, l0a0_6, l0b0_6, 128, 128, 256, false);
                                }
                                ev_l0ah0_valid.set();
                                ev_l0b0_valid.set();
                                ev_l0b0_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1017 = sh_l1_a1.get(hw2_2b_carry_6)[16384];
                                const Tensor<fp4x2_e2m1_t, Position::L1> view_1018 =
                                    sh_l1_a1.get(hw2_2b_carry_6).as<fp4x2_e2m1_t>()[16384];
                                l1_to_l0_mx<false>(l0b0_6, view_1018, slot_786[add_891], 128, 2048, 128, 256);
                                ev_l0b0_ready.set();
                                ev_l0ah1_ready.wait();
                                ev_l0b1_ready.wait();
                                mmad_mx(l0c0, l0a1_4, l0b1_6, 128, 128, 256, false);
                                ev_l0b1_valid.set();
                                ev_l0b1_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1019 = l1_w2.get(hw2_2b_carry_6)[16384];
                                const Tensor<fp4x2_e2m1_t, Position::L1> view_1020 =
                                    l1_w2.get(hw2_2b_carry_6).as<fp4x2_e2m1_t>()[16384];
                                l1_to_l0_mx<false>(l0b1_6, view_1020, slot_788[add_891], 128, 2048, 128, 256);
                                ev_hw2_valid.set();
                                ev_l0b1_ready.set();
                                ev_l0b2_ready.wait();
                                mmad_mx(l0c1, l0a1_4, l0b2_4, 128, 128, 256, false);
                                ev_l0b2_valid.set();
                                ev_l0b0_ready.wait();
                                mmad_mx(l0c2, l0a1_4, l0b0_6, 128, 128, 256, false);
                                ev_l0b0_valid.set();
                                ev_l0b1_ready.wait();
                                mmad_mx(l0c3, l0a1_4, l0b1_6, 128, 128, 256, false);
                                ev_l0ah1_valid.set();
                                ev_l0b1_valid.set();
                                hw2_2b_4_state = hw2_2b_carry_6 + 1;
                            }
                            const int32_t hw2_2b_4 = (int32_t)(hw2_2b_4_state);
                            ev_hw2_ready.wait();
                            ev_hw2_valid.set();
                            ev_w1_g_valid.set();
                            hw2_2b_5_state = hw2_2b_4;
                        }
                        const int32_t hw2_2b_5 = (int32_t)(hw2_2b_5_state);
                        ev_c0_ready.set();
                        ev_c1_ready.set();
                        ev_c2_ready.set();
                        ev_c3_ready.set();
                        ev_c0_ready.wait();
                        const GMTensor<bfloat16_t> view_1021 = out_shared[((row_start_71 * 6144) + col0_1)];
                        l0c_to_gm_nz2nd(
                            view_1021, l0c0, vm_sh_2, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c0_valid.set();
                        ev_c1_ready.wait();
                        const GMTensor<bfloat16_t> view_1022 = out_shared[((row_start_71 * 6144) + col1_1)];
                        l0c_to_gm_nz2nd(
                            view_1022, l0c1, vm_sh_2, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c1_valid.set();
                        ev_c2_ready.wait();
                        const GMTensor<bfloat16_t> view_1023 = out_shared[((row_start_71 * 6144) + col2)];
                        l0c_to_gm_nz2nd(
                            view_1023, l0c2, vm_sh_2, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c2_valid.set();
                        ev_c3_ready.wait();
                        const GMTensor<bfloat16_t> view_1024 = out_shared[((row_start_71 * 6144) + col3)];
                        l0c_to_gm_nz2nd(
                            view_1024, l0c3, vm_sh_2, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c3_valid.set();
                        hw2_2b_6_state = hw2_2b_5;
                    }
                    hw2_2b_7_state = (int32_t)(hw2_2b_6_state);
                }
                hw2_2b_8_state = (int32_t)(hw2_2b_7_state);
            }
            hw2_2b_9_state = (int32_t)(hw2_2b_8_state);
        }
    }
    WAIT_VEC<PIPE_S>(1);
    WAIT_VEC<PIPE_S>(1);
    return;
}

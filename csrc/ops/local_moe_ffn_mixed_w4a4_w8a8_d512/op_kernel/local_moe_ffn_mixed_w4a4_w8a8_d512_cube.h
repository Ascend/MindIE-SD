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

__aicore__ inline void local_moe_ffn_mixed_w4a4_w8a8_cube(GM_ADDR x_flat_, GM_ADDR topk_indices_, GM_ADDR topk_probs_,
    GM_ADDR w_gate_q_, GM_ADDR w_gate_s_, GM_ADDR w_up_q_, GM_ADDR w_up_s_, GM_ADDR w_down_q_, GM_ADDR w_down_s_,
    GM_ADDR x_shared_, GM_ADDR w_sh_fc1_q_, GM_ADDR w_sh_fc1_s_, GM_ADDR w_sh_fc2_q_, GM_ADDR w_sh_fc2_s_,
    GM_ADDR w_mod_fc1_q_, GM_ADDR w_mod_fc1_s_, GM_ADDR w_mod_fc2_q_, GM_ADDR w_mod_fc2_s_, GM_ADDR sorted_output_,
    GM_ADDR sh_h_ws_, GM_ADDR sh_scale_ws_, GM_ADDR x_shared_e4m3_, GM_ADDR x_shared_scale_, GM_ADDR sorted_token_row_,
    GM_ADDR row_to_sorted_pos_, GM_ADDR tile_sched_, GM_ADDR meta_out_, GM_ADDR out_routed_, GM_ADDR out_shared_,
    int32_t G, int32_t V, int32_t G2_tile_m, int32_t G2_hrows, int32_t H, int32_t S, int32_t E_per_h, int32_t Eh_pad,
    int32_t VH, int32_t E_pad, int32_t S_topk, int32_t S_pad_topk, int32_t N_cap, int32_t T_cap, int32_t H_dhead,
    int32_t R, int32_t E, int32_t M_sh, int32_t M_sh_buf, int32_t M0, int32_t M1, int32_t M2, int32_t M_max,
    int32_t SH_H_SLOTS, int32_t has_mod, int32_t sh_predrain_waves, GM_ADDR workspace) {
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
    GMTensor<uint8_t> x_shared_e4m3((__gm__ uint8_t *)x_shared_e4m3_);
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
    const auto l0a_x0_lo_fp4 = l0a_x0_raw.as<fp4x2_e2m1_t>();
    const auto l0a_x0_hi_fp4 = l0a_x1_raw.as<fp4x2_e2m1_t>();
    const auto slot = l0a_dyn_raw.slot[0];
    const auto l0a_d0_fp4 = l0a_dyn_raw.slot[0].as<fp4x2_e2m1_t>();
    const auto slot_1 = l0a_dyn_raw.slot[1];
    const auto l0a_d1_fp4 = l0a_dyn_raw.slot[1].as<fp4x2_e2m1_t>();
    const auto slot_2 = l0b_w1_raw.slot[0];
    const auto l0b_w1_fp4_0 = l0b_w1_raw.slot[0].as<fp4x2_e2m1_t>();
    const auto slot_3 = l0b_w1_raw.slot[1];
    const auto l0b_w1_fp4_1 = l0b_w1_raw.slot[1].as<fp4x2_e2m1_t>();
    const auto slot_4 = l0b_w2_raw.slot[0];
    const auto l0b_w2_fp4_0 = l0b_w2_raw.slot[0].as<fp4x2_e2m1_t>();
    const auto slot_5 = l0b_w2_raw.slot[1];
    const auto l0b_w2_fp4_1 = l0b_w2_raw.slot[1].as<fp4x2_e2m1_t>();
    const auto view = l1_x0;
    const auto l1_x0_lo = l1_x0.as<fp4x2_e2m1_t>();
    const auto view_1 = l1_x0[16384];
    const auto l1_x0_hi = l1_x0.as<fp4x2_e2m1_t>()[16384];
    const auto view_2 = l1_x1;
    const auto l1_x1_lo = l1_x1.as<fp4x2_e2m1_t>();
    const auto view_3 = l1_x1[16384];
    const auto l1_x1_hi = l1_x1.as<fp4x2_e2m1_t>()[16384];
    const auto slot_6 = l1_w1.slot[0];
    const auto view_4 = l1_w1.slot[0];
    const auto l1_w1_0_lo = l1_w1.slot[0].as<fp4x2_e2m1_t>();
    const auto slot_7 = l1_w1.slot[0];
    const auto view_5 = l1_w1.slot[0][16384];
    const auto l1_w1_0_hi = l1_w1.slot[0].as<fp4x2_e2m1_t>()[16384];
    const auto slot_8 = l1_w1.slot[1];
    const auto view_6 = l1_w1.slot[1];
    const auto l1_w1_1_lo = l1_w1.slot[1].as<fp4x2_e2m1_t>();
    const auto slot_9 = l1_w1.slot[1];
    const auto view_7 = l1_w1.slot[1][16384];
    const auto l1_w1_1_hi = l1_w1.slot[1].as<fp4x2_e2m1_t>()[16384];
    const auto slot_10 = l1_w2.slot[0];
    const auto view_8 = l1_w2.slot[0];
    const auto l1_w2_lo_0 = l1_w2.slot[0].as<fp4x2_e2m1_t>();
    const auto slot_11 = l1_w2.slot[0];
    const auto view_9 = l1_w2.slot[0][16384];
    const auto l1_w2_hi_0 = l1_w2.slot[0].as<fp4x2_e2m1_t>()[16384];
    const auto slot_12 = l1_w2.slot[1];
    const auto view_10 = l1_w2.slot[1];
    const auto l1_w2_lo_1 = l1_w2.slot[1].as<fp4x2_e2m1_t>();
    const auto slot_13 = l1_w2.slot[1];
    const auto view_11 = l1_w2.slot[1][16384];
    const auto l1_w2_hi_1 = l1_w2.slot[1].as<fp4x2_e2m1_t>()[16384];
    const auto slot_14 = sh_l1_a0.slot[0];
    const auto view_12 = sh_l1_a0.slot[0];
    const auto h0_lo_0 = sh_l1_a0.slot[0].as<fp4x2_e2m1_t>();
    const auto slot_15 = sh_l1_a0.slot[0];
    const auto view_13 = sh_l1_a0.slot[0][16384];
    const auto h0_hi_0 = sh_l1_a0.slot[0].as<fp4x2_e2m1_t>()[16384];
    const auto slot_16 = sh_l1_a0.slot[1];
    const auto view_14 = sh_l1_a0.slot[1];
    const auto h0_lo_1 = sh_l1_a0.slot[1].as<fp4x2_e2m1_t>();
    const auto slot_17 = sh_l1_a0.slot[1];
    const auto view_15 = sh_l1_a0.slot[1][16384];
    const auto h0_hi_1 = sh_l1_a0.slot[1].as<fp4x2_e2m1_t>()[16384];
    const auto slot_18 = sh_l1_w0.slot[0];
    const auto view_16 = sh_l1_w0.slot[0];
    const auto h0_lo_2 = sh_l1_w0.slot[0].as<fp4x2_e2m1_t>();
    const auto slot_19 = sh_l1_w0.slot[0];
    const auto view_17 = sh_l1_w0.slot[0][16384];
    const auto h0_hi_2 = sh_l1_w0.slot[0].as<fp4x2_e2m1_t>()[16384];
    const auto slot_20 = sh_l1_w0.slot[1];
    const auto view_18 = sh_l1_w0.slot[1];
    const auto h0_lo_3 = sh_l1_w0.slot[1].as<fp4x2_e2m1_t>();
    const auto slot_21 = sh_l1_w0.slot[1];
    const auto view_19 = sh_l1_w0.slot[1][16384];
    const auto h0_hi_3 = sh_l1_w0.slot[1].as<fp4x2_e2m1_t>()[16384];
    const auto slot_22 = sh_l1_a1.slot[0];
    const auto view_20 = sh_l1_a1.slot[0];
    const auto h1_lo_0 = sh_l1_a1.slot[0].as<fp4x2_e2m1_t>();
    const auto slot_23 = sh_l1_a1.slot[0];
    const auto view_21 = sh_l1_a1.slot[0][16384];
    const auto h1_hi_0 = sh_l1_a1.slot[0].as<fp4x2_e2m1_t>()[16384];
    const auto slot_24 = sh_l1_a1.slot[1];
    const auto view_22 = sh_l1_a1.slot[1];
    const auto h1_lo_1 = sh_l1_a1.slot[1].as<fp4x2_e2m1_t>();
    const auto slot_25 = sh_l1_a1.slot[1];
    const auto view_23 = sh_l1_a1.slot[1][16384];
    const auto h1_hi_1 = sh_l1_a1.slot[1].as<fp4x2_e2m1_t>()[16384];
    const auto slot_26 = sh_l1_w1.slot[0];
    const auto view_24 = sh_l1_w1.slot[0];
    const auto h1_lo_2 = sh_l1_w1.slot[0].as<fp4x2_e2m1_t>();
    const auto slot_27 = sh_l1_w1.slot[0];
    const auto view_25 = sh_l1_w1.slot[0][16384];
    const auto h1_hi_2 = sh_l1_w1.slot[0].as<fp4x2_e2m1_t>()[16384];
    const auto slot_28 = sh_l1_w1.slot[1];
    const auto view_26 = sh_l1_w1.slot[1];
    const auto h1_lo_3 = sh_l1_w1.slot[1].as<fp4x2_e2m1_t>();
    const auto slot_29 = sh_l1_w1.slot[1];
    const auto view_27 = sh_l1_w1.slot[1][16384];
    const auto h1_hi_3 = sh_l1_w1.slot[1].as<fp4x2_e2m1_t>()[16384];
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
    const int32_t add_987 = (mul_1 + mul_2) + (R * 288);
    const int32_t mul_4 = G2_hrows * 256;
    const GMTensor<uint8_t> h_ws((__gm__ uint8_t *)(workspace + (add_987)));
    const GMTensor<uint8_t> h_scale_ws((__gm__ uint8_t *)(workspace + (add_987 + mul_4)));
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
    const int32_t n_sh_h_chunks = n_sh_stripes / 2;
    if (my_sh_tiles > 0) {
        int32_t gu_beat_0a_7_state = 0;
        int32_t hw2_0a_11_state = 0;
        for (int32_t w_sh = 0; w_sh < n_sh_waves; w_sh += 1) {
            const int32_t gu_beat_0a_carry = (int32_t)(gu_beat_0a_7_state);
            const int32_t hw2_0a_carry = (int32_t)(hw2_0a_11_state);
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
                row_start1_1_state = row_start_9;
                vm_sh1_1_state = vm_9;
            } else {
                can_pair_5_state = 0;
                row_start1_1_state = 0;
                vm_sh1_1_state = 0;
            }
            const int32_t can_pair_5 = (int32_t)(can_pair_5_state);
            const int32_t row_start1_1 = (int32_t)(row_start1_1_state);
            const int32_t vm_sh1_1 = (int32_t)(vm_sh1_1_state);
            const bool cmp_11 = can_pair_5 != 0;
            int32_t gu_beat_0a_6_state = 0;
            int32_t hw2_0a_10_state = 0;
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
                const auto view_74 = x_shared_scale[(row_start_4 * 192)];
                gm_to_l1_mx_scale_nd2nz(l1_x0, view_74, vm_4, 192, 192);
                const auto view_75 = x_shared_scale[(row_start1_1 * 192)];
                gm_to_l1_mx_scale_nd2nz(l1_x1, view_75, vm_sh1_1, 192, 192);
                ev_x_ready.set();
                ev_x_ready.wait();
                ev_w1_g_valid.wait();
                const auto slot_48 = l1_w1.slot[0];
                const auto slot_49 = l1_w2.slot[0];
                const auto view_76 = w_sh_fc1_s;
                gm_to_l1_mx_scale_nd2nz(slot_48, view_76, 128, 192, 192);
                const auto view_77 = w_sh_fc1_s[393216];
                gm_to_l1_mx_scale_nd2nz(slot_49, view_77, 128, 192, 192);
                ev_w1_g_ready.set();
                ev_w1_g_ready.wait();
                ev_w1_g_valid.set();
                ev_hw2_valid.wait();
                if (cmp_12) {
                    const auto slot_50 = sh_l1_a0.get(hw2_0a_carry);
                    set_constant_to_l1(slot_50, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const auto slot_51 = sh_l1_a0.get(hw2_0a_carry);
                const auto view_78 = x_shared_e4m3[(row_start_4 * 6144)];
                gm_to_l1_nd2nz(slot_51, view_78, vm_4, 256, 128, 6144);
                if (cmp_13) {
                    const auto slot_52 = sh_l1_a1.get(hw2_0a_carry);
                    set_constant_to_l1(slot_52, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const auto slot_53 = sh_l1_a1.get(hw2_0a_carry);
                const auto view_79 = x_shared_e4m3[(row_start1_1 * 6144)];
                gm_to_l1_nd2nz(slot_53, view_79, vm_sh1_1, 256, 128, 6144);
                const auto slot_54 = sh_l1_w0.get(hw2_0a_carry);
                const auto slot_55 = sh_l1_w1.get(hw2_0a_carry);
                const auto view_80 = w_sh_fc1_q;
                gm_to_l1_nd2nz(slot_54, view_80, 128, 256, 128, 6144);
                const auto view_81 = w_sh_fc1_q[12582912];
                gm_to_l1_nd2nz(slot_55, view_81, 128, 256, 128, 6144);
                ev_hw2_ready.set();
                int32_t gu_beat_0a_2_state = gu_beat_0a_carry;
                int32_t hw2_0a_4_state = hw2_0a_carry;
                for (int32_t s_sh = 0; s_sh < n_sh_stripes; s_sh += 1) {
                    const int32_t gu_beat_0a_carry_1 = (int32_t)(gu_beat_0a_2_state);
                    const int32_t hw2_0a_carry_1 = (int32_t)(hw2_0a_4_state);
                    const auto slot_56 = sh_l1_a0.get(hw2_0a_carry_1);
                    const auto slot_57 = sh_l1_w0.get(hw2_0a_carry_1);
                    const auto slot_58 = l1_w1.get(s_sh);
                    const auto slot_59 = sh_l1_w1.get(hw2_0a_carry_1);
                    const auto slot_60 = l1_w2.get(s_sh);
                    const auto l0a0 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                    const auto slot_61 = l0b_w1_raw.slot[0];
                    const auto l0b0 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                    const auto slot_62 = l0b_w2_raw.slot[0];
                    const auto l0b1 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                    ev_hw2_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto view_82 = sh_l1_w0.get(hw2_0a_carry_1);
                    const auto view_83 = sh_l1_w0.get(hw2_0a_carry_1).as<fp8_e4m3fn_t>();
                    l1_to_l0_mx<false>(l0b0, view_83, slot_58, 128, 6144, 128, 128);
                    ev_l0b0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto view_84 = sh_l1_w1.get(hw2_0a_carry_1);
                    const auto view_85 = sh_l1_w1.get(hw2_0a_carry_1).as<fp8_e4m3fn_t>();
                    l1_to_l0_mx<false>(l0b1, view_85, slot_60, 128, 6144, 128, 128);
                    ev_l0b1_ready.set();
                    ev_l0ah0_valid.wait();
                    const auto view_86 = sh_l1_a0.get(hw2_0a_carry_1);
                    const auto view_87 = sh_l1_a0.get(hw2_0a_carry_1).as<fp8_e4m3fn_t>();
                    l1_to_l0_mx<false>(l0a0, view_87, l1_x0, 128, 6144, 128, 128);
                    ev_l0ah0_ready.set();
                    const int32_t add_15 = hw2_0a_carry_1 + 1;
                    ev_hw2_valid.wait();
                    if (vm_4 < 128) {
                        const auto slot_63 = sh_l1_a0.get(add_15);
                        set_constant_to_l1(slot_63, (uint8_t)((uint8_t)(0)), 1024);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const auto slot_64 = sh_l1_a0.get(add_15);
                    const auto view_88 = x_shared_e4m3[((row_start_4 * 6144) + 256)];
                    gm_to_l1_nd2nz(slot_64, view_88, vm_4, 256, 128, 6144);
                    if (vm_sh1_1 < 128) {
                        const auto slot_65 = sh_l1_a1.get(add_15);
                        set_constant_to_l1(slot_65, (uint8_t)((uint8_t)(0)), 1024);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const auto slot_66 = sh_l1_a1.get(add_15);
                    const auto view_89 = x_shared_e4m3[((row_start1_1 * 6144) + 256)];
                    gm_to_l1_nd2nz(slot_66, view_89, vm_sh1_1, 256, 128, 6144);
                    const auto slot_67 = sh_l1_w0.get(add_15);
                    const auto slot_68 = sh_l1_w1.get(add_15);
                    if (s_sh < 16) {
                        const int32_t g_off = s_sh * 128;
                        const int32_t u_off = g_off + 2048;
                        const auto view_90 = w_sh_fc1_q[((g_off * 6144) + 256)];
                        gm_to_l1_nd2nz(slot_67, view_90, 128, 256, 128, 6144);
                        const auto view_91 = w_sh_fc1_q[((u_off * 6144) + 256)];
                        gm_to_l1_nd2nz(slot_68, view_91, 128, 256, 128, 6144);
                    } else {
                        const int32_t sub_23 = s_sh + -16;
                        const int32_t g_off_1 = sub_23 * 128;
                        const int32_t u_off_1 = s_sh * 128;
                        const auto view_92 = w_mod_fc1_q[(((mod_id_4 * 25165824) + (g_off_1 * 6144)) + 256)];
                        gm_to_l1_nd2nz(slot_67, view_92, 128, 256, 128, 6144);
                        const auto view_93 = w_mod_fc1_q[(((mod_id_4 * 25165824) + (u_off_1 * 6144)) + 256)];
                        gm_to_l1_nd2nz(slot_68, view_93, 128, 256, 128, 6144);
                    }
                    ev_hw2_ready.set();
                    ev_w1_g_valid.wait();
                    const int32_t add_22 = s_sh + 1;
                    if (add_22 < n_sh_stripes) {
                        const auto slot_69 = l1_w1.get(add_22);
                        const auto slot_70 = l1_w2.get(add_22);
                        if (add_22 < 16) {
                            const int32_t g_off_2 = add_22 * 128;
                            const int32_t u_off_2 = 2048 + g_off_2;
                            const auto view_94 = w_sh_fc1_s[(g_off_2 * 192)];
                            gm_to_l1_mx_scale_nd2nz(slot_69, view_94, 128, 192, 192);
                            const auto view_95 = w_sh_fc1_s[(u_off_2 * 192)];
                            gm_to_l1_mx_scale_nd2nz(slot_70, view_95, 128, 192, 192);
                        } else {
                            const int32_t sub_28 = s_sh + -15;
                            const int32_t g_off_3 = sub_28 * 128;
                            const int32_t u_off_3 = 2048 + g_off_3;
                            const auto view_96 = w_mod_fc1_s[((mod_id_4 * 786432) + (g_off_3 * 192))];
                            gm_to_l1_mx_scale_nd2nz(slot_69, view_96, 128, 192, 192);
                            const auto view_97 = w_mod_fc1_s[((mod_id_4 * 786432) + (u_off_3 * 192))];
                            gm_to_l1_mx_scale_nd2nz(slot_70, view_97, 128, 192, 192);
                        }
                    }
                    ev_c0_valid.wait();
                    ev_c1_valid.wait();
                    ev_c2_valid.wait();
                    ev_c3_valid.wait();
                    int32_t hw2_0a_2_state = hw2_0a_carry_1;
                    for (int32_t kb = 0; kb < 23; kb += 1) {
                        const int32_t hw2_0a_carry_2 = (int32_t)(hw2_0a_2_state);
                        const bool cmp_23 = kb == 0;
                        int32_t is_first_0a_2_state = 0;
                        if (cmp_23) {
                            is_first_0a_2_state = 1;
                        } else {
                            is_first_0a_2_state = 0;
                        }
                        const int32_t is_first_0a_2 = (int32_t)(is_first_0a_2_state);
                        const auto slot_71 = sh_l1_a0.get(hw2_0a_carry_2);
                        const auto slot_72 = sh_l1_a1.get(hw2_0a_carry_2);
                        const auto slot_73 = sh_l1_w0.get(hw2_0a_carry_2);
                        const auto slot_74 = l1_w1.get(s_sh);
                        const auto slot_75 = sh_l1_w1.get(hw2_0a_carry_2);
                        const auto slot_76 = l1_w2.get(s_sh);
                        const int32_t add_30 = hw2_0a_carry_2 + 1;
                        const auto slot_77 = sh_l1_a0.get(add_30);
                        const auto slot_78 = sh_l1_w0.get(add_30);
                        const auto slot_79 = l1_w1.get(s_sh);
                        const auto slot_80 = sh_l1_w1.get(add_30);
                        const auto slot_81 = l1_w2.get(s_sh);
                        const int32_t mul_17 = kb * 128;
                        const int32_t mul_18 = mul_17 + 128;
                        const auto l0a0_1 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                        const auto l0a1 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                        const auto slot_82 = l0b_w1_raw.slot[0];
                        const auto l0b0_1 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                        const auto slot_83 = l0b_w2_raw.slot[0];
                        const auto l0b1_1 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                        const auto slot_84 = l0b_w2_raw.slot[1];
                        const auto l0b2 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                        ev_l0ah0_ready.wait();
                        ev_l0b0_ready.wait();
                        const bool cmp_24 = is_first_0a_2 != 0;
                        if (cmp_24) {
                            mmad_mx(l0c0, l0a0_1, l0b0_1, 128, 128, 128, true);
                        } else {
                            mmad_mx(l0c0, l0a0_1, l0b0_1, 128, 128, 128, false);
                        }
                        ev_l0ah1_valid.wait();
                        const auto view_98 = sh_l1_a1.get(hw2_0a_carry_2);
                        const auto view_99 = sh_l1_a1.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0a1, view_99, l1_x1[mul_17], 128, 6144, 128, 128);
                        ev_l0ah1_ready.set();
                        ev_l0ah1_ready.wait();
                        if (cmp_24) {
                            mmad_mx(l0c2, l0a1, l0b0_1, 128, 128, 128, true);
                        } else {
                            mmad_mx(l0c2, l0a1, l0b0_1, 128, 128, 128, false);
                        }
                        ev_l0b0_valid.set();
                        ev_l0b2_valid.wait();
                        const auto view_100 = sh_l1_w0.get(hw2_0a_carry_2)[16384];
                        const auto view_101 = sh_l1_w0.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>()[16384];
                        const int32_t add_35 = mul_17 + 64;
                        l1_to_l0_mx<false>(l0b2, view_101, slot_74[add_35], 128, 6144, 128, 128);
                        ev_l0b2_ready.set();
                        ev_l0b1_ready.wait();
                        if (cmp_24) {
                            mmad_mx(l0c1, l0a0_1, l0b1_1, 128, 128, 128, true);
                        } else {
                            mmad_mx(l0c1, l0a0_1, l0b1_1, 128, 128, 128, false);
                        }
                        ev_l0ah0_valid.set();
                        ev_l0b0_valid.wait();
                        const auto view_102 = sh_l1_w1.get(hw2_0a_carry_2)[16384];
                        const auto view_103 = sh_l1_w1.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0b0_1, view_103, slot_76[add_35], 128, 6144, 128, 128);
                        ev_l0b0_ready.set();
                        if (cmp_24) {
                            mmad_mx(l0c3, l0a1, l0b1_1, 128, 128, 128, true);
                        } else {
                            mmad_mx(l0c3, l0a1, l0b1_1, 128, 128, 128, false);
                        }
                        ev_l0ah1_valid.set();
                        ev_l0b1_valid.set();
                        ev_l0ah0_valid.wait();
                        const auto view_104 = sh_l1_a0.get(hw2_0a_carry_2)[16384];
                        const auto view_105 = sh_l1_a0.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0a0_1, view_105, l1_x0[add_35], 128, 6144, 128, 128);
                        ev_l0ah0_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b0_ready.wait();
                        mmad_mx(l0c1, l0a0_1, l0b0_1, 128, 128, 128, false);
                        ev_l0ah1_valid.wait();
                        const auto view_106 = sh_l1_a1.get(hw2_0a_carry_2)[16384];
                        const auto view_107 = sh_l1_a1.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0a1, view_107, l1_x1[add_35], 128, 6144, 128, 128);
                        ev_hw2_valid.set();
                        ev_l0ah1_ready.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a1, l0b0_1, 128, 128, 128, false);
                        ev_l0b0_valid.set();
                        ev_hw2_ready.wait();
                        ev_l0b1_valid.wait();
                        const auto view_108 = sh_l1_w1.get(add_30);
                        const auto view_109 = sh_l1_w1.get(add_30).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b1_1, view_109, slot_81[mul_18], 128, 6144, 128, 128);
                        ev_l0b1_ready.set();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c0, l0a0_1, l0b2, 128, 128, 128, false);
                        ev_l0ah0_valid.set();
                        ev_l0b0_valid.wait();
                        const auto view_110 = sh_l1_w0.get(add_30);
                        const auto view_111 = sh_l1_w0.get(add_30).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b0_1, view_111, slot_79[mul_18], 128, 6144, 128, 128);
                        ev_l0b0_ready.set();
                        mmad_mx(l0c2, l0a1, l0b2, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                        ev_l0b2_valid.set();
                        ev_l0ah0_valid.wait();
                        const auto view_112 = sh_l1_a0.get(add_30);
                        const auto view_113 = sh_l1_a0.get(add_30).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0a0_1, view_113, l1_x0[mul_18], 128, 6144, 128, 128);
                        ev_l0ah0_ready.set();
                        const int32_t nxt_kb_0a = kb + 2;
                        const bool cmp_28 = kb == 22;
                        int32_t nxt_kb_0a_2_state = 0;
                        int32_t nxt_s_0a_1_state = 0;
                        if (cmp_28) {
                            const int32_t nxt_s_0a = s_sh + 1;
                            nxt_kb_0a_2_state = 0;
                            nxt_s_0a_1_state = nxt_s_0a;
                        } else {
                            nxt_kb_0a_2_state = nxt_kb_0a;
                            nxt_s_0a_1_state = s_sh;
                        }
                        const int32_t nxt_kb_0a_2 = (int32_t)(nxt_kb_0a_2_state);
                        const int32_t nxt_s_0a_1 = (int32_t)(nxt_s_0a_1_state);
                        if (nxt_s_0a_1 < n_sh_stripes) {
                            const int32_t add_41 = add_30 + 1;
                            const int32_t k_off = nxt_kb_0a_2 * 256;
                            ev_hw2_valid.wait();
                            if (vm_4 < 128) {
                                const auto slot_85 = sh_l1_a0.get(add_41);
                                set_constant_to_l1(slot_85, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const auto slot_86 = sh_l1_a0.get(add_41);
                            const auto view_114 = x_shared_e4m3[((row_start_4 * 6144) + k_off)];
                            gm_to_l1_nd2nz(slot_86, view_114, vm_4, 256, 128, 6144);
                            if (vm_sh1_1 < 128) {
                                const auto slot_87 = sh_l1_a1.get(add_41);
                                set_constant_to_l1(slot_87, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const auto slot_88 = sh_l1_a1.get(add_41);
                            const auto view_115 = x_shared_e4m3[((row_start1_1 * 6144) + k_off)];
                            gm_to_l1_nd2nz(slot_88, view_115, vm_sh1_1, 256, 128, 6144);
                            const auto slot_89 = sh_l1_w0.get(add_41);
                            const auto slot_90 = sh_l1_w1.get(add_41);
                            if (nxt_s_0a_1 < 16) {
                                const int32_t g_off_4 = nxt_s_0a_1 * 128;
                                const int32_t u_off_4 = g_off_4 + 2048;
                                const auto view_116 = w_sh_fc1_q[((g_off_4 * 6144) + k_off)];
                                gm_to_l1_nd2nz(slot_89, view_116, 128, 256, 128, 6144);
                                const auto view_117 = w_sh_fc1_q[((u_off_4 * 6144) + k_off)];
                                gm_to_l1_nd2nz(slot_90, view_117, 128, 256, 128, 6144);
                            } else {
                                const int32_t sub_39 = nxt_s_0a_1 + -16;
                                const int32_t g_off_5 = sub_39 * 128;
                                const int32_t u_off_5 = nxt_s_0a_1 * 128;
                                const auto view_118 = w_mod_fc1_q[(((mod_id_4 * 25165824) + (g_off_5 * 6144)) + k_off)];
                                gm_to_l1_nd2nz(slot_89, view_118, 128, 256, 128, 6144);
                                const auto view_119 = w_mod_fc1_q[(((mod_id_4 * 25165824) + (u_off_5 * 6144)) + k_off)];
                                gm_to_l1_nd2nz(slot_90, view_119, 128, 256, 128, 6144);
                            }
                            ev_hw2_ready.set();
                        } else {
                            ev_hw2_valid.wait();
                            ev_hw2_ready.set();
                        }
                        hw2_0a_2_state = add_30;
                    }
                    const int32_t hw2_0a_2 = (int32_t)(hw2_0a_2_state);
                    const auto slot_91 = sh_l1_a0.get(hw2_0a_2);
                    const auto slot_92 = sh_l1_a1.get(hw2_0a_2);
                    const auto slot_93 = sh_l1_w0.get(hw2_0a_2);
                    const auto slot_94 = l1_w1.get(s_sh);
                    const auto slot_95 = sh_l1_w1.get(hw2_0a_2);
                    const auto slot_96 = l1_w2.get(s_sh);
                    const auto l0a0_2 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                    const auto l0a1_1 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                    const auto slot_102 = l0b_w1_raw.slot[0];
                    const auto l0b0_2 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                    const auto slot_103 = l0b_w2_raw.slot[0];
                    const auto l0b1_2 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                    const auto slot_104 = l0b_w2_raw.slot[1];
                    const auto l0b2_1 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                    ev_l0ah0_ready.wait();
                    ev_l0b0_ready.wait();
                    mmad_mx(l0c0, l0a0_2, l0b0_2, 128, 128, 128, false);
                    ev_l0ah1_valid.wait();
                    const auto view_120 = sh_l1_a1.get(hw2_0a_2);
                    const auto view_121 = sh_l1_a1.get(hw2_0a_2).as<fp8_e4m3fn_t>();
                    l1_to_l0_mx<false>(l0a1_1, view_121, l1_x1[2944], 128, 6144, 128, 128);
                    ev_l0ah1_ready.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c2, l0a1_1, l0b0_2, 128, 128, 128, false);
                    ev_l0b0_valid.set();
                    ev_l0b2_valid.wait();
                    const auto view_122 = sh_l1_w0.get(hw2_0a_2)[16384];
                    const auto view_123 = sh_l1_w0.get(hw2_0a_2).as<fp8_e4m3fn_t>()[16384];
                    l1_to_l0_mx<false>(l0b2_1, view_123, slot_94[3008], 128, 6144, 128, 128);
                    ev_l0b2_ready.set();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c1, l0a0_2, l0b1_2, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    ev_l0b0_valid.wait();
                    const auto view_124 = sh_l1_w1.get(hw2_0a_2)[16384];
                    const auto view_125 = sh_l1_w1.get(hw2_0a_2).as<fp8_e4m3fn_t>()[16384];
                    l1_to_l0_mx<false>(l0b0_2, view_125, slot_96[3008], 128, 6144, 128, 128);
                    ev_l0b0_ready.set();
                    mmad_mx(l0c3, l0a1_1, l0b1_2, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                    ev_l0b1_valid.set();
                    ev_l0ah0_valid.wait();
                    const auto view_126 = sh_l1_a0.get(hw2_0a_2)[16384];
                    const auto view_127 = sh_l1_a0.get(hw2_0a_2).as<fp8_e4m3fn_t>()[16384];
                    l1_to_l0_mx<false>(l0a0_2, view_127, l1_x0[3008], 128, 6144, 128, 128);
                    ev_l0ah0_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b0_ready.wait();
                    mmad_mx(l0c1, l0a0_2, l0b0_2, 128, 128, 128, false);
                    ev_l0ah1_valid.wait();
                    const auto view_128 = sh_l1_a1.get(hw2_0a_2)[16384];
                    const auto view_129 = sh_l1_a1.get(hw2_0a_2).as<fp8_e4m3fn_t>()[16384];
                    l1_to_l0_mx<false>(l0a1_1, view_129, l1_x1[3008], 128, 6144, 128, 128);
                    ev_hw2_valid.set();
                    ev_l0ah1_ready.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a1_1, l0b0_2, 128, 128, 128, false);
                    ev_l0b0_valid.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a0_2, l0b2_1, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    mmad_mx(l0c2, l0a1_1, l0b2_1, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                    ev_l0b2_valid.set();
                    ev_w1_g_valid.set();
                    const int32_t hw2_0a_3 = hw2_0a_2 + 1;
                    ev_c0_ready.set();
                    ev_c1_ready.set();
                    ev_c2_ready.set();
                    ev_c3_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    const auto slot_105 = ub_cv_g.get(gu_beat_0a_carry_1);
                    const int32_t vm_lo = Min(vm_4, 64);
                    const int32_t vm_hi = Max(vm_4 - 64, 0);
                    ev_c0_ready.wait();
                    const auto view_130 = ub_cv_g.get(gu_beat_0a_carry_1);
                    const auto view_131 = l0c0;
                    l0c_to_ub(view_130, view_131, vm_lo, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    const bool cmp_33 = vm_hi > 0;
                    if (cmp_33) {
                        const auto view_132 = ub_cv_g.get(gu_beat_0a_carry_1);
                        const auto view_133 = l0c0[1024];
                        l0c_to_ub(view_132, view_133, vm_hi, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c0_valid.set();
                    ev_c1_ready.wait();
                    const auto view_134 = ub_cv_g.get(gu_beat_0a_carry_1)[8192];
                    const auto view_135 = l0c1;
                    l0c_to_ub(view_134, view_135, vm_lo, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    if (cmp_33) {
                        const auto view_136 = ub_cv_g.get(gu_beat_0a_carry_1)[8192];
                        const auto view_137 = l0c1[1024];
                        l0c_to_ub(view_136, view_137, vm_hi, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c1_valid.set();
                    const auto slot_106 = ub_cv_u.get(gu_beat_0a_carry_1);
                    const int32_t vm_lo_1 = Min(vm_sh1_1, 64);
                    const int32_t vm_hi_1 = Max(vm_sh1_1 - 64, 0);
                    ev_c2_ready.wait();
                    const auto view_138 = ub_cv_u.get(gu_beat_0a_carry_1);
                    const auto view_139 = l0c2;
                    l0c_to_ub(view_138, view_139, vm_lo_1, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    const bool cmp_35 = vm_hi_1 > 0;
                    if (cmp_35) {
                        const auto view_140 = ub_cv_u.get(gu_beat_0a_carry_1);
                        const auto view_141 = l0c2[1024];
                        l0c_to_ub(
                            view_140, view_141, vm_hi_1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c2_valid.set();
                    ev_c3_ready.wait();
                    const auto view_142 = ub_cv_u.get(gu_beat_0a_carry_1)[8192];
                    const auto view_143 = l0c3;
                    l0c_to_ub(view_142, view_143, vm_lo_1, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    if (cmp_35) {
                        const auto view_144 = ub_cv_u.get(gu_beat_0a_carry_1)[8192];
                        const auto view_145 = l0c3[1024];
                        l0c_to_ub(
                            view_144, view_145, vm_hi_1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c3_valid.set();
                    CUBE_READY<PIPE_FIX>(1);
                    gu_beat_0a_2_state = gu_beat_0a_carry_1 + 1;
                    hw2_0a_4_state = hw2_0a_3;
                }
                const int32_t gu_beat_0a_2 = (int32_t)(gu_beat_0a_2_state);
                const int32_t hw2_0a_4 = (int32_t)(hw2_0a_4_state);
                ev_hw2_ready.wait();
                ev_hw2_valid.set();
                ev_hw2_valid.wait();
                ev_hw2_ready.set();
                ev_hw2_ready.wait();
                ev_hw2_valid.set();
                ev_x_valid.set();
                gu_beat_0a_6_state = gu_beat_0a_2;
                hw2_0a_10_state = hw2_0a_4;
            } else {
                const int32_t m_end = (m0_idx_4 + 1) + has_m1_4;
                int32_t gu_beat_0a_5_state = gu_beat_0a_carry;
                int32_t hw2_0a_9_state = hw2_0a_carry;
                for (int32_t m_idx = m0_idx_4; m_idx < m_end; m_idx += 1) {
                    const int32_t gu_beat_0a_carry_2 = (int32_t)(gu_beat_0a_5_state);
                    const int32_t hw2_0a_carry_3 = (int32_t)(hw2_0a_9_state);
                    const int32_t sh_tid_2 = ((G - 1) - gid) + (m_idx * G);
                    const bool cmp_37 = sh_tid_2 < t0_sh;
                    int32_t mod_id_14_state = 0;
                    int32_t row_start_14_state = 0;
                    int32_t vm_14_state = 0;
                    if (cmp_37) {
                        const int32_t row_start_10 = sh_tid_2 * 128;
                        const int32_t vm_10 = Min(128, M0 - row_start_10);
                        mod_id_14_state = 0;
                        row_start_14_state = row_start_10;
                        vm_14_state = vm_10;
                    } else {
                        const bool cmp_38 = sh_tid_2 < (t0_sh + t1_sh);
                        int32_t mod_id_13_state = 0;
                        int32_t row_start_13_state = 0;
                        int32_t vm_13_state = 0;
                        if (cmp_38) {
                            const int32_t local_t_4 = sh_tid_2 - t0_sh;
                            const int32_t row_start_11 = M0 + (local_t_4 * 128);
                            const int32_t vm_11 = Min(128, (M0 + M1) - row_start_11);
                            mod_id_13_state = 1;
                            row_start_13_state = row_start_11;
                            vm_13_state = vm_11;
                        } else {
                            const int32_t local_t_5 = (sh_tid_2 - t0_sh) - t1_sh;
                            const int32_t add_57 = M0 + M1;
                            const int32_t row_start_12 = add_57 + (local_t_5 * 128);
                            const int32_t vm_12 = Min(128, (add_57 + M2) - row_start_12);
                            mod_id_13_state = 2;
                            row_start_13_state = row_start_12;
                            vm_13_state = vm_12;
                        }
                        const int32_t mod_id_13 = (int32_t)(mod_id_13_state);
                        const int32_t row_start_13 = (int32_t)(row_start_13_state);
                        const int32_t vm_13 = (int32_t)(vm_13_state);
                        mod_id_14_state = mod_id_13;
                        row_start_14_state = row_start_13;
                        vm_14_state = vm_13;
                    }
                    const int32_t mod_id_14 = (int32_t)(mod_id_14_state);
                    const int32_t row_start_14 = (int32_t)(row_start_14_state);
                    const int32_t vm_14 = (int32_t)(vm_14_state);
                    ev_x_valid.wait();
                    if (vm_14 < 128) {
                        set_constant_to_l1(l1_x0, (uint8_t)((uint8_t)(0)), 1024);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const auto view_146 = x_shared_scale[(row_start_14 * 192)];
                    gm_to_l1_mx_scale_nd2nz(l1_x0, view_146, vm_14, 192, 192);
                    ev_x_ready.set();
                    ev_x_ready.wait();
                    int32_t gu_beat_0a_4_state = gu_beat_0a_carry_2;
                    int32_t hw2_0a_8_state = hw2_0a_carry_3;
                    for (int32_t p_sh = 0; p_sh < n_sh_h_chunks; p_sh += 1) {
                        const int32_t gu_beat_0a_carry_3 = (int32_t)(gu_beat_0a_4_state);
                        const int32_t hw2_0a_carry_4 = (int32_t)(hw2_0a_8_state);
                        ev_w1_g_valid.wait();
                        const auto slot_107 = l1_w1.slot[0];
                        const int32_t mul_24 = p_sh * 2;
                        const bool cmp_40 = mul_24 < 16;
                        if (cmp_40) {
                            const int32_t g_off_6 = p_sh * 256;
                            const int32_t u_off_6 = g_off_6 + 2048;
                            const auto view_147 = w_sh_fc1_s[(g_off_6 * 192)];
                            gm_to_l1_mx_scale_nd2nz(l1_x1, view_147, 128, 192, 192);
                            const auto view_148 = w_sh_fc1_s[(u_off_6 * 192)];
                            gm_to_l1_mx_scale_nd2nz(slot_107, view_148, 128, 192, 192);
                        } else {
                            const int32_t sub_55 = mul_24 + -16;
                            const int32_t g_off_7 = sub_55 * 128;
                            const int32_t u_off_7 = p_sh * 256;
                            const auto view_149 = w_mod_fc1_s[((mod_id_14 * 786432) + (g_off_7 * 192))];
                            gm_to_l1_mx_scale_nd2nz(l1_x1, view_149, 128, 192, 192);
                            const auto view_150 = w_mod_fc1_s[((mod_id_14 * 786432) + (u_off_7 * 192))];
                            gm_to_l1_mx_scale_nd2nz(slot_107, view_150, 128, 192, 192);
                        }
                        const auto slot_108 = l1_w1.slot[1];
                        const int32_t add_65 = mul_24 + 1;
                        const bool cmp_41 = add_65 < 16;
                        if (cmp_41) {
                            const int32_t g_off_8 = add_65 * 128;
                            const auto view_151 = w_sh_fc1_s[(g_off_8 * 192)];
                            gm_to_l1_mx_scale_nd2nz(slot_108, view_151, 128, 192, 192);
                        } else {
                            const int32_t sub_59 = mul_24 + -15;
                            const int32_t g_off_9 = sub_59 * 128;
                            const auto view_152 = w_mod_fc1_s[((mod_id_14 * 786432) + (g_off_9 * 192))];
                            gm_to_l1_mx_scale_nd2nz(slot_108, view_152, 128, 192, 192);
                        }
                        ev_w1_g_ready.set();
                        ev_w1_g_ready.wait();
                        ev_c0_valid.wait();
                        ev_c1_valid.wait();
                        ev_c2_valid.wait();
                        ev_c3_valid.wait();
                        ev_hw2_valid.wait();
                        if (vm_14 < 128) {
                            const auto slot_109 = sh_l1_a0.get(hw2_0a_carry_4);
                            set_constant_to_l1(slot_109, (uint8_t)((uint8_t)(0)), 1024);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const auto slot_110 = sh_l1_a0.get(hw2_0a_carry_4);
                        const auto view_153 = x_shared_e4m3[(row_start_14 * 6144)];
                        gm_to_l1_nd2nz(slot_110, view_153, vm_14, 256, 128, 6144);
                        const auto slot_111 = sh_l1_w0.get(hw2_0a_carry_4);
                        const auto slot_112 = sh_l1_w1.get(hw2_0a_carry_4);
                        if (cmp_40) {
                            const int32_t g_off_10 = p_sh * 256;
                            const int32_t u_off_8 = g_off_10 + 2048;
                            const auto view_154 = w_sh_fc1_q[(g_off_10 * 6144)];
                            gm_to_l1_nd2nz(slot_111, view_154, 128, 256, 128, 6144);
                            const auto view_155 = w_sh_fc1_q[(u_off_8 * 6144)];
                            gm_to_l1_nd2nz(slot_112, view_155, 128, 256, 128, 6144);
                        } else {
                            const int32_t sub_64 = mul_24 + -16;
                            const int32_t g_off_11 = sub_64 * 128;
                            const int32_t u_off_9 = p_sh * 256;
                            const auto view_156 = w_mod_fc1_q[((mod_id_14 * 25165824) + (g_off_11 * 6144))];
                            gm_to_l1_nd2nz(slot_111, view_156, 128, 256, 128, 6144);
                            const auto view_157 = w_mod_fc1_q[((mod_id_14 * 25165824) + (u_off_9 * 6144))];
                            gm_to_l1_nd2nz(slot_112, view_157, 128, 256, 128, 6144);
                        }
                        const auto slot_113 = sh_l1_a1.get(hw2_0a_carry_4);
                        const auto slot_114 = l1_w2.get(hw2_0a_carry_4);
                        if (cmp_41) {
                            const int32_t g_off_12 = add_65 * 128;
                            const int32_t u_off_10 = 2048 + g_off_12;
                            const auto view_158 = w_sh_fc1_q[(g_off_12 * 6144)];
                            gm_to_l1_nd2nz(slot_113, view_158, 128, 256, 128, 6144);
                            const auto view_159 = w_sh_fc1_q[(u_off_10 * 6144)];
                            gm_to_l1_nd2nz(slot_114, view_159, 128, 256, 128, 6144);
                        } else {
                            const int32_t sub_69 = mul_24 + -15;
                            const int32_t g_off_13 = sub_69 * 128;
                            const int32_t u_off_11 = 2048 + g_off_13;
                            const auto view_160 = w_mod_fc1_q[((mod_id_14 * 25165824) + (g_off_13 * 6144))];
                            gm_to_l1_nd2nz(slot_113, view_160, 128, 256, 128, 6144);
                            const auto view_161 = w_mod_fc1_q[((mod_id_14 * 25165824) + (u_off_11 * 6144))];
                            gm_to_l1_nd2nz(slot_114, view_161, 128, 256, 128, 6144);
                        }
                        const auto slot_115 = sh_l1_ws1.get(hw2_0a_carry_4);
                        if (cmp_41) {
                            const int32_t u_off_12 = 2048 + (add_65 * 128);
                            const auto view_162 = w_sh_fc1_s[(u_off_12 * 192)];
                            gm_to_l1_mx_scale_nd2nz(slot_115, view_162, 128, 8, 192);
                        } else {
                            const int32_t sub_73 = mul_24 + -15;
                            const int32_t u_off_13 = 2048 + (sub_73 * 128);
                            const auto view_163 = w_mod_fc1_s[((mod_id_14 * 786432) + (u_off_13 * 192))];
                            gm_to_l1_mx_scale_nd2nz(slot_115, view_163, 128, 8, 192);
                        }
                        ev_hw2_ready.set();
                        int32_t hw2_0a_6_state = hw2_0a_carry_4;
                        for (int32_t kb_cur = 0; kb_cur < 23; kb_cur += 1) {
                            const int32_t hw2_0a_carry_5 = (int32_t)(hw2_0a_6_state);
                            const int32_t add_79 = kb_cur + 1;
                            const int32_t add_80 = hw2_0a_carry_5 + 1;
                            const int32_t k_off_1 = add_79 * 256;
                            const int32_t s_even_1 = p_sh * 2;
                            const int32_t s_odd_1 = s_even_1 + 1;
                            ev_hw2_valid.wait();
                            if (vm_14 < 128) {
                                const auto slot_116 = sh_l1_a0.get(add_80);
                                set_constant_to_l1(slot_116, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const auto slot_117 = sh_l1_a0.get(add_80);
                            const auto view_164 = x_shared_e4m3[((row_start_14 * 6144) + k_off_1)];
                            gm_to_l1_nd2nz(slot_117, view_164, vm_14, 256, 128, 6144);
                            const auto slot_118 = sh_l1_w0.get(add_80);
                            const auto slot_119 = sh_l1_w1.get(add_80);
                            if (s_even_1 < 16) {
                                const int32_t g_off_14 = p_sh * 256;
                                const int32_t u_off_14 = g_off_14 + 2048;
                                const auto view_165 = w_sh_fc1_q[((g_off_14 * 6144) + k_off_1)];
                                gm_to_l1_nd2nz(slot_118, view_165, 128, 256, 128, 6144);
                                const auto view_166 = w_sh_fc1_q[((u_off_14 * 6144) + k_off_1)];
                                gm_to_l1_nd2nz(slot_119, view_166, 128, 256, 128, 6144);
                            } else {
                                const int32_t sub_81 = s_even_1 + -16;
                                const int32_t g_off_15 = sub_81 * 128;
                                const int32_t u_off_15 = p_sh * 256;
                                const auto view_167 =
                                    w_mod_fc1_q[(((mod_id_14 * 25165824) + (g_off_15 * 6144)) + k_off_1)];
                                gm_to_l1_nd2nz(slot_118, view_167, 128, 256, 128, 6144);
                                const auto view_168 =
                                    w_mod_fc1_q[(((mod_id_14 * 25165824) + (u_off_15 * 6144)) + k_off_1)];
                                gm_to_l1_nd2nz(slot_119, view_168, 128, 256, 128, 6144);
                            }
                            const auto slot_120 = sh_l1_a1.get(add_80);
                            const auto slot_121 = l1_w2.get(add_80);
                            const bool cmp_48 = s_odd_1 < 16;
                            if (cmp_48) {
                                const int32_t g_off_16 = s_odd_1 * 128;
                                const int32_t u_off_16 = 2048 + g_off_16;
                                const auto view_169 = w_sh_fc1_q[((g_off_16 * 6144) + k_off_1)];
                                gm_to_l1_nd2nz(slot_120, view_169, 128, 256, 128, 6144);
                                const auto view_170 = w_sh_fc1_q[((u_off_16 * 6144) + k_off_1)];
                                gm_to_l1_nd2nz(slot_121, view_170, 128, 256, 128, 6144);
                            } else {
                                const int32_t sub_90 = s_even_1 + -15;
                                const int32_t g_off_17 = sub_90 * 128;
                                const int32_t u_off_17 = 2048 + g_off_17;
                                const auto view_171 =
                                    w_mod_fc1_q[(((mod_id_14 * 25165824) + (g_off_17 * 6144)) + k_off_1)];
                                gm_to_l1_nd2nz(slot_120, view_171, 128, 256, 128, 6144);
                                const auto view_172 =
                                    w_mod_fc1_q[(((mod_id_14 * 25165824) + (u_off_17 * 6144)) + k_off_1)];
                                gm_to_l1_nd2nz(slot_121, view_172, 128, 256, 128, 6144);
                            }
                            const auto slot_122 = sh_l1_ws1.get(add_80);
                            const int32_t s_off = add_79 * 8;
                            if (cmp_48) {
                                const int32_t u_off_18 = 2048 + (s_odd_1 * 128);
                                const auto view_173 = w_sh_fc1_s[((u_off_18 * 192) + s_off)];
                                gm_to_l1_mx_scale_nd2nz(slot_122, view_173, 128, 8, 192);
                            } else {
                                const int32_t sub_97 = s_even_1 + -15;
                                const int32_t u_off_19 = 2048 + (sub_97 * 128);
                                const auto view_174 = w_mod_fc1_s[(((mod_id_14 * 786432) + (u_off_19 * 192)) + s_off)];
                                gm_to_l1_mx_scale_nd2nz(slot_122, view_174, 128, 8, 192);
                            }
                            ev_hw2_ready.set();
                            const bool cmp_50 = kb_cur == 0;
                            int32_t is_first_0as_2_state = 0;
                            if (cmp_50) {
                                is_first_0as_2_state = 1;
                            } else {
                                is_first_0as_2_state = 0;
                            }
                            const int32_t is_first_0as_2 = (int32_t)(is_first_0as_2_state);
                            const auto slot_123 = sh_l1_a0.get(hw2_0a_carry_5);
                            const auto slot_124 = sh_l1_w0.get(hw2_0a_carry_5);
                            const auto slot_125 = sh_l1_w1.get(hw2_0a_carry_5);
                            const auto slot_126 = l1_w1.slot[0];
                            const auto slot_127 = sh_l1_a1.get(hw2_0a_carry_5);
                            const auto slot_128 = l1_w1.slot[1];
                            const auto slot_129 = l1_w2.get(hw2_0a_carry_5);
                            const auto slot_130 = sh_l1_ws1.get(hw2_0a_carry_5);
                            const int32_t mul_30 = kb_cur * 128;
                            const auto l0a0_3 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const auto l0a1_2 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const auto slot_131 = l0b_w1_raw.slot[0];
                            const auto l0b0_3 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_132 = l0b_w2_raw.slot[0];
                            const auto l0b1_3 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_133 = l0b_w2_raw.slot[1];
                            const auto l0b2_2 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_hw2_ready.wait();
                            ev_l0ah0_valid.wait();
                            const auto view_175 = sh_l1_a0.get(hw2_0a_carry_5);
                            const auto view_176 = sh_l1_a0.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a0_3, view_176, l1_x0[mul_30], 128, 6144, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0b0_valid.wait();
                            const auto view_177 = sh_l1_w0.get(hw2_0a_carry_5);
                            const auto view_178 = sh_l1_w0.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_3, view_178, l1_x1[mul_30], 128, 6144, 128, 128);
                            ev_l0b0_ready.set();
                            ev_l0b1_valid.wait();
                            const auto view_179 = sh_l1_w1.get(hw2_0a_carry_5);
                            const auto view_180 = sh_l1_w1.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b1_3, view_180, slot_126[mul_30], 128, 6144, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_valid.wait();
                            const auto view_181 = sh_l1_a1.get(hw2_0a_carry_5);
                            const auto view_182 = sh_l1_a1.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b2_2, view_182, slot_128[mul_30], 128, 6144, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0ah1_valid.wait();
                            const auto view_183 = sh_l1_a0.get(hw2_0a_carry_5)[16384];
                            const auto view_184 = sh_l1_a0.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[16384];
                            const int32_t add_103 = mul_30 + 64;
                            l1_to_l0_mx<false>(l0a1_2, view_184, l1_x0[add_103], 128, 6144, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            const bool cmp_51 = is_first_0as_2 != 0;
                            if (cmp_51) {
                                mmad_mx(l0c0, l0a0_3, l0b0_3, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c0, l0a0_3, l0b0_3, 128, 128, 128, false);
                            }
                            ev_l0b0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_185 = l1_w2.get(hw2_0a_carry_5);
                            const auto view_186 = l1_w2.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_3, view_186, slot_130, 128, 256, 128, 128);
                            ev_l0b0_ready.set();
                            ev_l0b1_ready.wait();
                            if (cmp_51) {
                                mmad_mx(l0c1, l0a0_3, l0b1_3, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c1, l0a0_3, l0b1_3, 128, 128, 128, false);
                            }
                            ev_l0b1_valid.set();
                            ev_l0b1_valid.wait();
                            const auto view_187 = sh_l1_w0.get(hw2_0a_carry_5)[16384];
                            const auto view_188 = sh_l1_w0.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b1_3, view_188, l1_x1[add_103], 128, 6144, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            if (cmp_51) {
                                mmad_mx(l0c2, l0a0_3, l0b2_2, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c2, l0a0_3, l0b2_2, 128, 128, 128, false);
                            }
                            ev_l0b2_valid.set();
                            ev_l0b2_valid.wait();
                            const auto view_189 = sh_l1_w1.get(hw2_0a_carry_5)[16384];
                            const auto view_190 = sh_l1_w1.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_2, view_190, slot_126[add_103], 128, 6144, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b0_ready.wait();
                            if (cmp_51) {
                                mmad_mx(l0c3, l0a0_3, l0b0_3, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c3, l0a0_3, l0b0_3, 128, 128, 128, false);
                            }
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_191 = sh_l1_a1.get(hw2_0a_carry_5)[16384];
                            const auto view_192 = sh_l1_a1.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_3, view_192, slot_128[add_103], 128, 6144, 128, 128);
                            ev_l0b0_ready.set();
                            ev_l0ah1_ready.wait();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c0, l0a1_2, l0b1_3, 128, 128, 128, false);
                            ev_l0b1_valid.set();
                            ev_l0b1_valid.wait();
                            const auto view_193 = l1_w2.get(hw2_0a_carry_5)[16384];
                            const auto view_194 = l1_w2.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b1_3, view_194, slot_130[64], 128, 256, 128, 128);
                            ev_hw2_valid.set();
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c1, l0a1_2, l0b2_2, 128, 128, 128, false);
                            ev_l0b2_valid.set();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c2, l0a1_2, l0b0_3, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c3, l0a1_2, l0b1_3, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            hw2_0a_6_state = add_80;
                        }
                        const int32_t hw2_0a_6 = (int32_t)(hw2_0a_6_state);
                        const auto slot_134 = sh_l1_a0.get(hw2_0a_6);
                        const auto slot_135 = sh_l1_w0.get(hw2_0a_6);
                        const auto slot_136 = sh_l1_w1.get(hw2_0a_6);
                        const auto slot_137 = l1_w1.slot[0];
                        const auto slot_138 = sh_l1_a1.get(hw2_0a_6);
                        const auto slot_139 = l1_w1.slot[1];
                        const auto slot_140 = l1_w2.get(hw2_0a_6);
                        const auto slot_141 = sh_l1_ws1.get(hw2_0a_6);
                        const auto l0a0_4 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                        const auto l0a1_3 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                        const auto slot_142 = l0b_w1_raw.slot[0];
                        const auto l0b0_4 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                        const auto slot_143 = l0b_w2_raw.slot[0];
                        const auto l0b1_4 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                        const auto slot_144 = l0b_w2_raw.slot[1];
                        const auto l0b2_3 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                        ev_hw2_ready.wait();
                        ev_l0ah0_valid.wait();
                        const auto view_195 = sh_l1_a0.get(hw2_0a_6);
                        const auto view_196 = sh_l1_a0.get(hw2_0a_6).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0a0_4, view_196, l1_x0[2944], 128, 6144, 128, 128);
                        ev_l0ah0_ready.set();
                        ev_l0b0_valid.wait();
                        const auto view_197 = sh_l1_w0.get(hw2_0a_6);
                        const auto view_198 = sh_l1_w0.get(hw2_0a_6).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b0_4, view_198, l1_x1[2944], 128, 6144, 128, 128);
                        ev_l0b0_ready.set();
                        ev_l0b1_valid.wait();
                        const auto view_199 = sh_l1_w1.get(hw2_0a_6);
                        const auto view_200 = sh_l1_w1.get(hw2_0a_6).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b1_4, view_200, slot_137[2944], 128, 6144, 128, 128);
                        ev_l0b1_ready.set();
                        ev_l0b2_valid.wait();
                        const auto view_201 = sh_l1_a1.get(hw2_0a_6);
                        const auto view_202 = sh_l1_a1.get(hw2_0a_6).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b2_3, view_202, slot_139[2944], 128, 6144, 128, 128);
                        ev_l0b2_ready.set();
                        ev_l0ah1_valid.wait();
                        const auto view_203 = sh_l1_a0.get(hw2_0a_6)[16384];
                        const auto view_204 = sh_l1_a0.get(hw2_0a_6).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0a1_3, view_204, l1_x0[3008], 128, 6144, 128, 128);
                        ev_l0ah1_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b0_ready.wait();
                        mmad_mx(l0c0, l0a0_4, l0b0_4, 128, 128, 128, false);
                        ev_l0b0_valid.set();
                        ev_l0b0_valid.wait();
                        const auto view_205 = l1_w2.get(hw2_0a_6);
                        const auto view_206 = l1_w2.get(hw2_0a_6).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b0_4, view_206, slot_141, 128, 256, 128, 128);
                        ev_l0b0_ready.set();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c1, l0a0_4, l0b1_4, 128, 128, 128, false);
                        ev_l0b1_valid.set();
                        ev_l0b1_valid.wait();
                        const auto view_207 = sh_l1_w0.get(hw2_0a_6)[16384];
                        const auto view_208 = sh_l1_w0.get(hw2_0a_6).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0b1_4, view_208, l1_x1[3008], 128, 6144, 128, 128);
                        ev_l0b1_ready.set();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c2, l0a0_4, l0b2_3, 128, 128, 128, false);
                        ev_l0b2_valid.set();
                        ev_l0b2_valid.wait();
                        const auto view_209 = sh_l1_w1.get(hw2_0a_6)[16384];
                        const auto view_210 = sh_l1_w1.get(hw2_0a_6).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0b2_3, view_210, slot_137[3008], 128, 6144, 128, 128);
                        ev_l0b2_ready.set();
                        ev_l0b0_ready.wait();
                        mmad_mx(l0c3, l0a0_4, l0b0_4, 128, 128, 128, false);
                        ev_l0ah0_valid.set();
                        ev_l0b0_valid.set();
                        ev_l0b0_valid.wait();
                        const auto view_211 = sh_l1_a1.get(hw2_0a_6)[16384];
                        const auto view_212 = sh_l1_a1.get(hw2_0a_6).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0b0_4, view_212, slot_139[3008], 128, 6144, 128, 128);
                        ev_l0b0_ready.set();
                        ev_l0ah1_ready.wait();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c0, l0a1_3, l0b1_4, 128, 128, 128, false);
                        ev_l0b1_valid.set();
                        ev_l0b1_valid.wait();
                        const auto view_213 = l1_w2.get(hw2_0a_6)[16384];
                        const auto view_214 = l1_w2.get(hw2_0a_6).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0b1_4, view_214, slot_141[64], 128, 256, 128, 128);
                        ev_hw2_valid.set();
                        ev_l0b1_ready.set();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c1, l0a1_3, l0b2_3, 128, 128, 128, false);
                        ev_l0b2_valid.set();
                        ev_l0b0_ready.wait();
                        mmad_mx(l0c2, l0a1_3, l0b0_4, 128, 128, 128, false);
                        ev_l0b0_valid.set();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c3, l0a1_3, l0b1_4, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                        ev_l0b1_valid.set();
                        const int32_t hw2_0a_7 = hw2_0a_6 + 1;
                        ev_w1_g_valid.set();
                        ev_c0_ready.set();
                        ev_c1_ready.set();
                        ev_c2_ready.set();
                        ev_c3_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        const auto slot_145 = ub_cv_g.get(gu_beat_0a_carry_3);
                        const int32_t vm_lo_2 = Min(vm_14, 64);
                        const int32_t vm_hi_2 = Max(vm_14 - 64, 0);
                        ev_c0_ready.wait();
                        const auto view_215 = ub_cv_g.get(gu_beat_0a_carry_3);
                        const auto view_216 = l0c0;
                        l0c_to_ub(
                            view_215, view_216, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        const bool cmp_55 = vm_hi_2 > 0;
                        if (cmp_55) {
                            const auto view_217 = ub_cv_g.get(gu_beat_0a_carry_3);
                            const auto view_218 = l0c0[1024];
                            l0c_to_ub(
                                view_217, view_218, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        }
                        ev_c0_valid.set();
                        ev_c1_ready.wait();
                        const auto view_219 = ub_cv_g.get(gu_beat_0a_carry_3)[8192];
                        const auto view_220 = l0c1;
                        l0c_to_ub(
                            view_219, view_220, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        if (cmp_55) {
                            const auto view_221 = ub_cv_g.get(gu_beat_0a_carry_3)[8192];
                            const auto view_222 = l0c1[1024];
                            l0c_to_ub(
                                view_221, view_222, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        }
                        ev_c1_valid.set();
                        const auto slot_146 = ub_cv_u.get(gu_beat_0a_carry_3);
                        ev_c2_ready.wait();
                        const auto view_223 = ub_cv_u.get(gu_beat_0a_carry_3);
                        const auto view_224 = l0c2;
                        l0c_to_ub(
                            view_223, view_224, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        if (cmp_55) {
                            const auto view_225 = ub_cv_u.get(gu_beat_0a_carry_3);
                            const auto view_226 = l0c2[1024];
                            l0c_to_ub(
                                view_225, view_226, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        }
                        ev_c2_valid.set();
                        ev_c3_ready.wait();
                        const auto view_227 = ub_cv_u.get(gu_beat_0a_carry_3)[8192];
                        const auto view_228 = l0c3;
                        l0c_to_ub(
                            view_227, view_228, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        if (cmp_55) {
                            const auto view_229 = ub_cv_u.get(gu_beat_0a_carry_3)[8192];
                            const auto view_230 = l0c3[1024];
                            l0c_to_ub(
                                view_229, view_230, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        }
                        ev_c3_valid.set();
                        CUBE_READY<PIPE_FIX>(1);
                        gu_beat_0a_4_state = gu_beat_0a_carry_3 + 1;
                        hw2_0a_8_state = hw2_0a_7;
                    }
                    const int32_t gu_beat_0a_4 = (int32_t)(gu_beat_0a_4_state);
                    const int32_t hw2_0a_8 = (int32_t)(hw2_0a_8_state);
                    ev_x_valid.set();
                    gu_beat_0a_5_state = gu_beat_0a_4;
                    hw2_0a_9_state = hw2_0a_8;
                }
                const int32_t gu_beat_0a_5 = (int32_t)(gu_beat_0a_5_state);
                const int32_t hw2_0a_9 = (int32_t)(hw2_0a_9_state);
                gu_beat_0a_6_state = gu_beat_0a_5;
                hw2_0a_10_state = hw2_0a_9;
            }
            const int32_t gu_beat_0a_6 = (int32_t)(gu_beat_0a_6_state);
            const int32_t hw2_0a_10 = (int32_t)(hw2_0a_10_state);
            gu_beat_0a_7_state = gu_beat_0a_6;
            hw2_0a_11_state = hw2_0a_10;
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
    const bool cmp_211 = H >= 2;
    int32_t enable_online_h0_4_state = 0;
    if (cmp_211) {
        const bool cmp_212 = head0_tiles > 0;
        int32_t enable_online_h0_3_state = 0;
        if (cmp_212) {
            const bool cmp_213 = (total_tiles - head0_tiles) >= G;
            int32_t enable_online_h0_2_state = 0;
            if (cmp_213) {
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
    const int32_t max_12 = Max(0, head0_tiles - gid);
    const int32_t idiv_97 = max_12 / G;
    const int32_t idiv_98 = max_12 % G;
    const bool idiv_99 = idiv_98 != 0;
    const bool idiv_100 = max_12 < 0;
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
        const auto view_518 = x_ws[(x_row_base_w0 * 256)];
        gm_to_l1_nd2nz(l1_x0, view_518, vm0_0, 256, 128, 256);
        const auto view_519 = x_scale_ws[(x_row_base_w0 * 16)];
        gm_to_l1_mx_scale_nd2nz(l1_xs0, view_519, vm0_0, 16, 16);
        if (vm1_0 > 0) {
            if (vm1_0 < 128) {
                set_constant_to_l1(l1_x1, (uint8_t)((uint8_t)(0)), 1024);
                set_constant_to_l1(l1_xs1, (uint8_t)((uint8_t)(0)), 64);
                PipeBarrier<PIPE_MTE2>();
            }
            const int32_t add_331 = x_row_base_w0 + 128;
            const auto view_520 = x_ws[(add_331 * 256)];
            gm_to_l1_nd2nz(l1_x1, view_520, vm1_0, 256, 128, 256);
            const auto view_521 = x_scale_ws[(add_331 * 16)];
            gm_to_l1_mx_scale_nd2nz(l1_xs1, view_521, vm1_0, 16, 16);
        }
        CUBE_READY<PIPE_MTE2>(0);
        ev_x_ready.set();
        ev_w1_g_valid.wait();
        const auto slot_275 = l1_w1.slot[0];
        const auto view_522 = w_gate_q[(flat_e_0 * 524288)];
        gm_to_l1_nd2nz(slot_275, view_522, 128, 256, 128, 256);
        const auto slot_276 = l1_w1s.slot[0];
        const auto view_523 = w_gate_s[(flat_e_0 * 32768)];
        gm_to_l1_mx_scale_nd2nz(slot_276, view_523, 128, 16, 16);
        ev_w1_g_ready.set();
        ev_w1_u_valid.wait();
        const auto slot_277 = l1_w1.slot[1];
        const auto view_524 = w_up_q[(flat_e_0 * 524288)];
        gm_to_l1_nd2nz(slot_277, view_524, 128, 256, 128, 256);
        const auto slot_278 = l1_w1s.slot[1];
        const auto view_525 = w_up_s[(flat_e_0 * 32768)];
        gm_to_l1_mx_scale_nd2nz(slot_278, view_525, 128, 16, 16);
        ev_w1_u_ready.set();
        for (int32_t tile_i = 0; tile_i < n_my_tiles; tile_i += 1) {
            const int32_t tid = gid + (tile_i * G);
            const int32_t vm_65 = tile_sched.load((tid * 4) + 3);
            const bool s0_active_b = (tile_i + 1) < n_my_tiles;
            const int32_t flat_e = tile_sched.load(tid * 4);
            const int32_t vm0 = Min(128, vm_65);
            const int32_t vm1 = Max(0, vm_65 - 128);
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
                    const auto slot_279 = l1_w2.slot[0];
                    const auto slot_280 = l1_w2s.slot[0];
                    ev_w2_valid.wait();
                    const auto view_526 = w_down_q[(flat_e_p_2 * 524288)];
                    gm_to_l1_nd2nz(slot_279, view_526, 128, 256, 128, 1024);
                    const auto view_527 = w_down_s[(flat_e_p_2 * 32768)];
                    gm_to_l1_mx_scale_nd2nz(slot_280, view_527, 128, 16, 64);
                    ev_w2_ready.set();
                }
                WAIT_VEC<PIPE_S>(2);
                ev_hl1_valid.wait();
                const auto slot_281 = sh_l1_a0.slot[0];
                const auto slot_282 = sh_l1_as0.slot[0];
                const auto slot_283 = sh_l1_a1.slot[0];
                const auto slot_284 = sh_l1_as1.slot[0];
                if (vm0_p_2 < 128) {
                    set_constant_to_l1(slot_281, (uint8_t)((uint8_t)(0)), 1024);
                    set_constant_to_l1(slot_282, (uint8_t)((uint8_t)(0)), 64);
                    PipeBarrier<PIPE_MTE2>();
                }
                const auto view_528 = h_ws[(h_row_base_r_2 * 256)];
                gm_to_l1_nd2nz(slot_281, view_528, vm0_p_2, 256, 128, 256);
                const auto view_529 = h_scale_ws[(h_row_base_r_2 * 16)];
                gm_to_l1_mx_scale_nd2nz(slot_282, view_529, vm0_p_2, 16, 16);
                if (vm1_p_2 > 0) {
                    if (vm1_p_2 < 128) {
                        set_constant_to_l1(slot_283, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(slot_284, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const int32_t add_354 = h_row_base_r_2 + 128;
                    const auto view_530 = h_ws[(add_354 * 256)];
                    gm_to_l1_nd2nz(slot_283, view_530, vm1_p_2, 256, 128, 256);
                    const auto view_531 = h_scale_ws[(add_354 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_284, view_531, vm1_p_2, 16, 16);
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
            const auto slot_285 = l1_w1s.slot[0];
            l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_285, 128, 512, 128, 256);
            ev_l0b0_ready.set();
            ev_l0ax_ready.wait();
            const auto slot_286 = sh_l1_as0.slot[0];
            const auto slot_287 = sh_l1_as1.slot[0];
            const auto slot_288 = sh_l1_as0.slot[1];
            const auto slot_289 = sh_l1_as1.slot[1];
            const auto slot_290 = sh_l1_ws0.slot[0];
            const auto slot_291 = sh_l1_ws1.slot[0];
            const auto slot_292 = sh_l1_ws0.slot[1];
            const auto slot_293 = sh_l1_ws1.slot[1];
            if (gmm2_active_b) {
                if (vm1_p_pos_b) {
                    const auto slot_294 = l1_w2.slot[0];
                    const auto slot_295 = l1_w2s.slot[0];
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
                    const auto slot_296 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_296[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_297 = l1_w1.slot[0];
                    const auto view_532 = w_gate_q[((flat_e * 524288) + 32768)];
                    gm_to_l1_nd2nz(slot_297, view_532, 128, 256, 128, 256);
                    const auto slot_298 = l1_w1s.slot[0];
                    const auto view_533 = w_gate_s[((flat_e * 32768) + 2048)];
                    gm_to_l1_mx_scale_nd2nz(slot_298, view_533, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_295, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_299 = ub_cv_g.slot[0];
                    const auto view_534 = ub_cv_g.slot[0].as<half>();
                    l0c_to_ub(view_534, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_hl1_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_0, slot_286, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_295[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_w2_valid.wait();
                    const auto view_535 = w_down_q[((flat_e_p_2 * 524288) + 256)];
                    gm_to_l1_nd2nz(slot_294, view_535, 128, 256, 128, 1024);
                    const auto view_536 = w_down_s[((flat_e_p_2 * 32768) + 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_295, view_536, 128, 16, 64);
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
                        const auto slot_300 = ub_cv_g.slot[0];
                        const auto view_537 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_537, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_0, slot_287, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_301 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_301, 128, 512, 128, 256);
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
                    const auto slot_302 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_302[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_303 = l1_w1.slot[1];
                    const auto view_538 = w_up_q[((flat_e * 524288) + 32768)];
                    gm_to_l1_nd2nz(slot_303, view_538, 128, 256, 128, 256);
                    const auto slot_304 = l1_w1s.slot[1];
                    const auto view_539 = w_up_s[((flat_e * 32768) + 2048)];
                    gm_to_l1_mx_scale_nd2nz(slot_304, view_539, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_0, slot_286[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_305 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_305, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const auto slot_306 = ub_cv_u.slot[0];
                    const auto view_540 = ub_cv_u.slot[0].as<half>();
                    l0c_to_ub(view_540, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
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
                        const auto slot_307 = ub_cv_u.slot[0];
                        const auto view_541 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_541, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_0, slot_287[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    const auto slot_308 = sh_l1_a0.slot[1];
                    const auto slot_309 = sh_l1_as0.slot[1];
                    const auto slot_310 = sh_l1_a1.slot[1];
                    const auto slot_311 = sh_l1_as1.slot[1];
                    const bool cmp_226 = vm0_p_2 < 128;
                    if (cmp_226) {
                        set_constant_to_l1(slot_308, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(slot_309, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const int32_t add_363 = h_row_base_r_2 + 256;
                    const auto view_542 = h_ws[(add_363 * 256)];
                    gm_to_l1_nd2nz(slot_308, view_542, vm0_p_2, 256, 128, 256);
                    const auto view_543 = h_scale_ws[(add_363 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_309, view_543, vm0_p_2, 16, 16);
                    const bool cmp_227 = vm1_p_2 > 0;
                    if (cmp_227) {
                        if (vm1_p_2 < 128) {
                            set_constant_to_l1(slot_310, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(slot_311, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const int32_t add_370 = add_363 + 128;
                        const auto view_544 = h_ws[(add_370 * 256)];
                        gm_to_l1_nd2nz(slot_310, view_544, vm1_p_2, 256, 128, 256);
                        const auto view_545 = h_scale_ws[(add_370 * 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_311, view_545, vm1_p_2, 16, 16);
                    }
                    CUBE_READY<PIPE_MTE2>(2);
                    ev_hl1_ready.set();
                    const auto slot_312 = l1_w2.slot[0];
                    const auto slot_313 = l1_w2s.slot[0];
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const auto slot_314 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_314[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_315 = l1_w1.slot[0];
                    const auto view_546 = w_gate_q[((flat_e * 524288) + 65536)];
                    gm_to_l1_nd2nz(slot_315, view_546, 128, 256, 128, 256);
                    const auto slot_316 = l1_w1s.slot[0];
                    const auto view_547 = w_gate_s[((flat_e * 32768) + 4096)];
                    gm_to_l1_mx_scale_nd2nz(slot_316, view_547, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_313, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_317 = ub_cv_g.slot[1];
                    const auto view_548 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_548, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_hl1_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_1, slot_288, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_313[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_w2_valid.wait();
                    const auto view_549 = w_down_q[((flat_e_p_2 * 524288) + 512)];
                    gm_to_l1_nd2nz(slot_312, view_549, 128, 256, 128, 1024);
                    const auto view_550 = w_down_s[((flat_e_p_2 * 32768) + 32)];
                    gm_to_l1_mx_scale_nd2nz(slot_313, view_550, 128, 16, 64);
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
                        const auto slot_318 = ub_cv_g.slot[1];
                        const auto view_551 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_551, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_1, slot_289, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_319 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_319, 128, 512, 128, 256);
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
                    const auto slot_320 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_320[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_321 = l1_w1.slot[1];
                    const auto view_552 = w_up_q[((flat_e * 524288) + 65536)];
                    gm_to_l1_nd2nz(slot_321, view_552, 128, 256, 128, 256);
                    const auto slot_322 = l1_w1s.slot[1];
                    const auto view_553 = w_up_s[((flat_e * 32768) + 4096)];
                    gm_to_l1_mx_scale_nd2nz(slot_322, view_553, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_1, slot_288[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_323 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_323, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const auto slot_324 = ub_cv_u.slot[1];
                    const auto view_554 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_554, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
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
                        const auto slot_325 = ub_cv_u.slot[1];
                        const auto view_555 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_555, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_1, slot_289[128], 128, 512, 128, 256);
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
                    const auto slot_326 = sh_l1_w0.slot[0];
                    const auto slot_327 = sh_l1_ws0.slot[0];
                    const auto slot_328 = sh_l1_w1.slot[0];
                    const auto slot_329 = sh_l1_ws1.slot[0];
                    if (cmp_226) {
                        set_constant_to_l1(slot_326, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(slot_327, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const int32_t add_379 = h_row_base_r_2 + 512;
                    const auto view_556 = h_ws[(add_379 * 256)];
                    gm_to_l1_nd2nz(slot_326, view_556, vm0_p_2, 256, 128, 256);
                    const auto view_557 = h_scale_ws[(add_379 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_327, view_557, vm0_p_2, 16, 16);
                    if (cmp_227) {
                        if (vm1_p_2 < 128) {
                            set_constant_to_l1(slot_328, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(slot_329, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const int32_t add_386 = add_379 + 128;
                        const auto view_558 = h_ws[(add_386 * 256)];
                        gm_to_l1_nd2nz(slot_328, view_558, vm1_p_2, 256, 128, 256);
                        const auto view_559 = h_scale_ws[(add_386 * 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_329, view_559, vm1_p_2, 16, 16);
                    }
                    ev_hl1_ready.set();
                    const auto slot_330 = l1_w2.slot[0];
                    const auto slot_331 = l1_w2s.slot[0];
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const auto slot_332 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_332[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_333 = l1_w1.slot[0];
                    const auto view_560 = w_gate_q[((flat_e * 524288) + 98304)];
                    gm_to_l1_nd2nz(slot_333, view_560, 128, 256, 128, 256);
                    const auto slot_334 = l1_w1s.slot[0];
                    const auto view_561 = w_gate_s[((flat_e * 32768) + 6144)];
                    gm_to_l1_mx_scale_nd2nz(slot_334, view_561, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_331, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_335 = ub_cv_g.slot[0];
                    const auto view_562 = ub_cv_g.slot[0].as<half>();
                    l0c_to_ub(view_562, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_hl1_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_2, slot_290, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_331[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_w2_valid.wait();
                    const auto view_563 = w_down_q[((flat_e_p_2 * 524288) + 768)];
                    gm_to_l1_nd2nz(slot_330, view_563, 128, 256, 128, 1024);
                    const auto view_564 = w_down_s[((flat_e_p_2 * 32768) + 48)];
                    gm_to_l1_mx_scale_nd2nz(slot_331, view_564, 128, 16, 64);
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
                        const auto slot_336 = ub_cv_g.slot[0];
                        const auto view_565 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_565, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_2, slot_291, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_337 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_337, 128, 512, 128, 256);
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
                    const auto slot_338 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_338[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_339 = l1_w1.slot[1];
                    const auto view_566 = w_up_q[((flat_e * 524288) + 98304)];
                    gm_to_l1_nd2nz(slot_339, view_566, 128, 256, 128, 256);
                    const auto slot_340 = l1_w1s.slot[1];
                    const auto view_567 = w_up_s[((flat_e * 32768) + 6144)];
                    gm_to_l1_mx_scale_nd2nz(slot_340, view_567, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_2, slot_290[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_341 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_341, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const auto slot_342 = ub_cv_u.slot[0];
                    const auto view_568 = ub_cv_u.slot[0].as<half>();
                    l0c_to_ub(view_568, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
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
                        const auto slot_343 = ub_cv_u.slot[0];
                        const auto view_569 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_569, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_2, slot_291[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    const auto slot_344 = sh_l1_w0.slot[1];
                    const auto slot_345 = sh_l1_ws0.slot[1];
                    const auto slot_346 = sh_l1_w1.slot[1];
                    const auto slot_347 = sh_l1_ws1.slot[1];
                    if (cmp_226) {
                        set_constant_to_l1(slot_344, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(slot_345, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const int32_t add_395 = h_row_base_r_2 + 768;
                    const auto view_570 = h_ws[(add_395 * 256)];
                    gm_to_l1_nd2nz(slot_344, view_570, vm0_p_2, 256, 128, 256);
                    const auto view_571 = h_scale_ws[(add_395 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_345, view_571, vm0_p_2, 16, 16);
                    if (cmp_227) {
                        if (vm1_p_2 < 128) {
                            set_constant_to_l1(slot_346, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(slot_347, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const int32_t add_402 = add_395 + 128;
                        const auto view_572 = h_ws[(add_402 * 256)];
                        gm_to_l1_nd2nz(slot_346, view_572, vm1_p_2, 256, 128, 256);
                        const auto view_573 = h_scale_ws[(add_402 * 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_347, view_573, vm1_p_2, 16, 16);
                    }
                    CUBE_READY<PIPE_MTE2>(2);
                    ev_hl1_ready.set();
                    const auto slot_348 = l1_w2.slot[0];
                    const auto slot_349 = l1_w2s.slot[0];
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const auto slot_350 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_350[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_351 = l1_w1.slot[0];
                    const auto view_574 = w_gate_q[((flat_e * 524288) + 131072)];
                    gm_to_l1_nd2nz(slot_351, view_574, 128, 256, 128, 256);
                    const auto slot_352 = l1_w1s.slot[0];
                    const auto view_575 = w_gate_s[((flat_e * 32768) + 8192)];
                    gm_to_l1_mx_scale_nd2nz(slot_352, view_575, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_349, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_353 = ub_cv_g.slot[1];
                    const auto view_576 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_576, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_hl1_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_3, slot_292, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_349[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_w2_valid.wait();
                    const auto view_577 = w_down_q[((flat_e_p_2 * 524288) + 131072)];
                    gm_to_l1_nd2nz(slot_348, view_577, 128, 256, 128, 1024);
                    const auto view_578 = w_down_s[((flat_e_p_2 * 32768) + 8192)];
                    gm_to_l1_mx_scale_nd2nz(slot_349, view_578, 128, 16, 64);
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
                        const auto slot_354 = ub_cv_g.slot[1];
                        const auto view_579 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_579, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_3, slot_293, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_355 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_355, 128, 512, 128, 256);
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
                    const auto slot_356 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_356[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_357 = l1_w1.slot[1];
                    const auto view_580 = w_up_q[((flat_e * 524288) + 131072)];
                    gm_to_l1_nd2nz(slot_357, view_580, 128, 256, 128, 256);
                    const auto slot_358 = l1_w1s.slot[1];
                    const auto view_581 = w_up_s[((flat_e * 32768) + 8192)];
                    gm_to_l1_mx_scale_nd2nz(slot_358, view_581, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_3, slot_292[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_359 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_359, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const auto slot_360 = ub_cv_u.slot[1];
                    const auto view_582 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_582, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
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
                        const auto slot_361 = ub_cv_u.slot[1];
                        const auto view_583 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_583, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_3, slot_293[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_c0_ready.set();
                    ev_c0_ready.wait();
                    const auto view_584 = sorted_output[(m0_p_64 * 512)];
                    l0c_to_gm_nz2nd(view_584, l0c0, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                    ev_c0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    ev_c1_ready.set();
                    ev_c1_ready.wait();
                    const auto view_585 = sorted_output[(m1_p_64 * 512)];
                    l0c_to_gm_nz2nd(view_585, l0c1, vm1_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c1_valid.set();
                    for (int32_t sw_pass = 1; sw_pass < 3; sw_pass += 1) {
                        const int32_t sw_col = sw_pass * 128;
                        const int32_t j_base = sw_pass * 4;
                        const auto slot_362 = l1_w2.slot[0];
                        const auto slot_363 = l1_w2s.slot[0];
                        const int32_t mul_188 = (j_base + 1) * 128;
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
                        const auto slot_364 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_364[128], 128, 512, 128, 256);
                        ev_w1_g_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_g_valid.wait();
                        const auto slot_365 = l1_w1.slot[0];
                        const auto view_586 = w_gate_q[((flat_e * 524288) + (mul_188 * 256))];
                        gm_to_l1_nd2nz(slot_365, view_586, 128, 256, 128, 256);
                        const auto slot_366 = l1_w1s.slot[0];
                        const auto view_587 = w_gate_s[((flat_e * 32768) + (mul_188 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_366, view_587, 128, 16, 16);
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
                        l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_363, 128, 512, 128, 256);
                        ev_l0b1_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        ev_c2_ready.wait();
                        const auto slot_367 = ub_cv_g.slot[0];
                        const auto view_588 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_588, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_0, slot_286, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0b2_valid.wait();
                        l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_363[128], 128, 512, 128, 256);
                        ev_w2_valid.set();
                        ev_l0b2_ready.set();
                        ev_w2_valid.wait();
                        const int32_t add_416 = sw_col + 128;
                        const auto view_589 = w_down_q[(((flat_e_p_2 * 524288) + (sw_col * 1024)) + 256)];
                        gm_to_l1_nd2nz(slot_362, view_589, 128, 256, 128, 1024);
                        const auto view_590 = w_down_s[(((flat_e_p_2 * 32768) + (sw_col * 64)) + 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_363, view_590, 128, 16, 64);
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
                            const auto slot_368 = ub_cv_g.slot[0];
                            const auto view_591 = ub_cv_g.slot[0].as<half>();
                            l0c_to_ub(view_591, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_0, slot_287, 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_w1_u_ready.wait();
                        ev_l0b0_valid.wait();
                        const auto slot_369 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_369, 128, 512, 128, 256);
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
                        const auto slot_370 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_370[128], 128, 512, 128, 256);
                        ev_w1_u_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_u_valid.wait();
                        const auto slot_371 = l1_w1.slot[1];
                        const auto view_592 = w_up_q[((flat_e * 524288) + (mul_188 * 256))];
                        gm_to_l1_nd2nz(slot_371, view_592, 128, 256, 128, 256);
                        const auto slot_372 = l1_w1s.slot[1];
                        const auto view_593 = w_up_s[((flat_e * 32768) + (mul_188 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_372, view_593, 128, 16, 16);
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
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_0, slot_286[128], 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_w1_g_ready.wait();
                        ev_l0b0_valid.wait();
                        const auto slot_373 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_373, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        ev_c2_ready.wait();
                        const auto slot_374 = ub_cv_u.slot[0];
                        const auto view_594 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_594, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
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
                            const auto slot_375 = ub_cv_u.slot[0];
                            const auto view_595 = ub_cv_u.slot[0].as<half>();
                            l0c_to_ub(view_595, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        CUBE_READY<PIPE_FIX>(1);
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_0, slot_287[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0b2_valid.set();
                        ev_l0ah1_valid.set();
                        const auto slot_376 = l1_w2.slot[0];
                        const auto slot_377 = l1_w2s.slot[0];
                        const int32_t mul_189 = (j_base + 2) * 128;
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_4) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                        }
                        ev_l0b3_valid.wait();
                        const auto slot_378 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_378[128], 128, 512, 128, 256);
                        ev_w1_g_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_g_valid.wait();
                        const auto slot_379 = l1_w1.slot[0];
                        const auto view_596 = w_gate_q[((flat_e * 524288) + (mul_189 * 256))];
                        gm_to_l1_nd2nz(slot_379, view_596, 128, 256, 128, 256);
                        const auto slot_380 = l1_w1s.slot[0];
                        const auto view_597 = w_gate_s[((flat_e * 32768) + (mul_189 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_380, view_597, 128, 16, 16);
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
                        l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_377, 128, 512, 128, 256);
                        ev_l0b1_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        ev_c2_ready.wait();
                        const auto slot_381 = ub_cv_g.slot[1];
                        const auto view_598 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_598, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_1, slot_288, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0b2_valid.wait();
                        l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_377[128], 128, 512, 128, 256);
                        ev_w2_valid.set();
                        ev_l0b2_ready.set();
                        ev_w2_valid.wait();
                        const auto view_599 = w_down_q[(((flat_e_p_2 * 524288) + (sw_col * 1024)) + 512)];
                        gm_to_l1_nd2nz(slot_376, view_599, 128, 256, 128, 1024);
                        const auto view_600 = w_down_s[(((flat_e_p_2 * 32768) + (sw_col * 64)) + 32)];
                        gm_to_l1_mx_scale_nd2nz(slot_377, view_600, 128, 16, 64);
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
                            const auto slot_382 = ub_cv_g.slot[1];
                            const auto view_601 = ub_cv_g.slot[1].as<half>();
                            l0c_to_ub(view_601, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_1, slot_289, 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_w1_u_ready.wait();
                        ev_l0b0_valid.wait();
                        const auto slot_383 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_383, 128, 512, 128, 256);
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
                        const auto slot_384 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_384[128], 128, 512, 128, 256);
                        ev_w1_u_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_u_valid.wait();
                        const auto slot_385 = l1_w1.slot[1];
                        const auto view_602 = w_up_q[((flat_e * 524288) + (mul_189 * 256))];
                        gm_to_l1_nd2nz(slot_385, view_602, 128, 256, 128, 256);
                        const auto slot_386 = l1_w1s.slot[1];
                        const auto view_603 = w_up_s[((flat_e * 32768) + (mul_189 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_386, view_603, 128, 16, 16);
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
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_1, slot_288[128], 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_w1_g_ready.wait();
                        ev_l0b0_valid.wait();
                        const auto slot_387 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_387, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        ev_c2_ready.wait();
                        const auto slot_388 = ub_cv_u.slot[1];
                        const auto view_604 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_604, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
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
                            const auto slot_389 = ub_cv_u.slot[1];
                            const auto view_605 = ub_cv_u.slot[1].as<half>();
                            l0c_to_ub(view_605, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        CUBE_READY<PIPE_FIX>(1);
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_1, slot_289[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0b2_valid.set();
                        ev_l0ah1_valid.set();
                        const auto slot_390 = l1_w2.slot[0];
                        const auto slot_391 = l1_w2s.slot[0];
                        const int32_t mul_190 = (j_base + 3) * 128;
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_4) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                        }
                        ev_l0b3_valid.wait();
                        const auto slot_392 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_392[128], 128, 512, 128, 256);
                        ev_w1_g_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_g_valid.wait();
                        const auto slot_393 = l1_w1.slot[0];
                        const auto view_606 = w_gate_q[((flat_e * 524288) + (mul_190 * 256))];
                        gm_to_l1_nd2nz(slot_393, view_606, 128, 256, 128, 256);
                        const auto slot_394 = l1_w1s.slot[0];
                        const auto view_607 = w_gate_s[((flat_e * 32768) + (mul_190 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_394, view_607, 128, 16, 16);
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
                        l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_391, 128, 512, 128, 256);
                        ev_l0b1_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        ev_c2_ready.wait();
                        const auto slot_395 = ub_cv_g.slot[0];
                        const auto view_608 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_608, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_2, slot_290, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0b2_valid.wait();
                        l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_391[128], 128, 512, 128, 256);
                        ev_w2_valid.set();
                        ev_l0b2_ready.set();
                        ev_w2_valid.wait();
                        const auto view_609 = w_down_q[(((flat_e_p_2 * 524288) + (sw_col * 1024)) + 768)];
                        gm_to_l1_nd2nz(slot_390, view_609, 128, 256, 128, 1024);
                        const auto view_610 = w_down_s[(((flat_e_p_2 * 32768) + (sw_col * 64)) + 48)];
                        gm_to_l1_mx_scale_nd2nz(slot_391, view_610, 128, 16, 64);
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
                            const auto slot_396 = ub_cv_g.slot[0];
                            const auto view_611 = ub_cv_g.slot[0].as<half>();
                            l0c_to_ub(view_611, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_2, slot_291, 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_w1_u_ready.wait();
                        ev_l0b0_valid.wait();
                        const auto slot_397 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_397, 128, 512, 128, 256);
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
                        const auto slot_398 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_398[128], 128, 512, 128, 256);
                        ev_w1_u_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_u_valid.wait();
                        const auto slot_399 = l1_w1.slot[1];
                        const auto view_612 = w_up_q[((flat_e * 524288) + (mul_190 * 256))];
                        gm_to_l1_nd2nz(slot_399, view_612, 128, 256, 128, 256);
                        const auto slot_400 = l1_w1s.slot[1];
                        const auto view_613 = w_up_s[((flat_e * 32768) + (mul_190 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_400, view_613, 128, 16, 16);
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
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_2, slot_290[128], 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_w1_g_ready.wait();
                        ev_l0b0_valid.wait();
                        const auto slot_401 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_401, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        ev_c2_ready.wait();
                        const auto slot_402 = ub_cv_u.slot[0];
                        const auto view_614 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_614, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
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
                            const auto slot_403 = ub_cv_u.slot[0];
                            const auto view_615 = ub_cv_u.slot[0].as<half>();
                            l0c_to_ub(view_615, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        CUBE_READY<PIPE_FIX>(1);
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_2, slot_291[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0b2_valid.set();
                        ev_l0ah1_valid.set();
                        const auto slot_404 = l1_w2.slot[0];
                        const auto slot_405 = l1_w2s.slot[0];
                        const int32_t mul_191 = (j_base + 4) * 128;
                        ev_l0b0_ready.wait();
                        ev_c2_valid.wait();
                        mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        if (vm1_pos_b_4) {
                            ev_l0ah0_valid.wait();
                            l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                            ev_l0ah0_ready.set();
                        }
                        ev_l0b3_valid.wait();
                        const auto slot_406 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_406[128], 128, 512, 128, 256);
                        ev_w1_g_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_g_valid.wait();
                        const auto slot_407 = l1_w1.slot[0];
                        const auto view_616 = w_gate_q[((flat_e * 524288) + (mul_191 * 256))];
                        gm_to_l1_nd2nz(slot_407, view_616, 128, 256, 128, 256);
                        const auto slot_408 = l1_w1s.slot[0];
                        const auto view_617 = w_gate_s[((flat_e * 32768) + (mul_191 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_408, view_617, 128, 16, 16);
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
                        l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_405, 128, 512, 128, 256);
                        ev_l0b1_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        ev_c2_ready.wait();
                        const auto slot_409 = ub_cv_g.slot[1];
                        const auto view_618 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_618, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_3, slot_292, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_l0b2_valid.wait();
                        l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_405[128], 128, 512, 128, 256);
                        ev_w2_valid.set();
                        ev_l0b2_ready.set();
                        ev_w2_valid.wait();
                        const auto view_619 = w_down_q[((flat_e_p_2 * 524288) + (add_416 * 1024))];
                        gm_to_l1_nd2nz(slot_404, view_619, 128, 256, 128, 1024);
                        const auto view_620 = w_down_s[((flat_e_p_2 * 32768) + (add_416 * 64))];
                        gm_to_l1_mx_scale_nd2nz(slot_405, view_620, 128, 16, 64);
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
                            const auto slot_410 = ub_cv_g.slot[1];
                            const auto view_621 = ub_cv_g.slot[1].as<half>();
                            l0c_to_ub(view_621, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_3, slot_293, 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_w1_u_ready.wait();
                        ev_l0b0_valid.wait();
                        const auto slot_411 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_411, 128, 512, 128, 256);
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
                        const auto slot_412 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_412[128], 128, 512, 128, 256);
                        ev_w1_u_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_u_valid.wait();
                        const auto slot_413 = l1_w1.slot[1];
                        const auto view_622 = w_up_q[((flat_e * 524288) + (mul_191 * 256))];
                        gm_to_l1_nd2nz(slot_413, view_622, 128, 256, 128, 256);
                        const auto slot_414 = l1_w1s.slot[1];
                        const auto view_623 = w_up_s[((flat_e * 32768) + (mul_191 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_414, view_623, 128, 16, 16);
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
                        l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_3, slot_292[128], 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                        ev_w1_g_ready.wait();
                        ev_l0b0_valid.wait();
                        const auto slot_415 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_415, 128, 512, 128, 256);
                        ev_l0b0_ready.set();
                        ev_l0b3_ready.wait();
                        mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c2_ready.set();
                        ev_c2_ready.wait();
                        const auto slot_416 = ub_cv_u.slot[1];
                        const auto view_624 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_624, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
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
                            const auto slot_417 = ub_cv_u.slot[1];
                            const auto view_625 = ub_cv_u.slot[1].as<half>();
                            l0c_to_ub(view_625, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                        }
                        CUBE_READY<PIPE_FIX>(1);
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_3, slot_293[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0ah0_valid.set();
                        ev_c0_ready.set();
                        ev_c0_ready.wait();
                        const auto view_626 = sorted_output[((m0_p_64 * 512) + sw_col)];
                        l0c_to_gm_nz2nd(view_626, l0c0, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                        ev_c0_valid.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                        ev_l0b2_valid.set();
                        ev_l0ah1_valid.set();
                        ev_c1_ready.set();
                        ev_c1_ready.wait();
                        const auto view_627 = sorted_output[((m1_p_64 * 512) + sw_col)];
                        l0c_to_gm_nz2nd(
                            view_627, l0c1, vm1_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c1_valid.set();
                    }
                    const auto slot_418 = l1_w2.slot[0];
                    const auto slot_419 = l1_w2s.slot[0];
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
                    const auto slot_420 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_420[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_421 = l1_w1.slot[0];
                    const auto view_628 = w_gate_q[((flat_e * 524288) + 425984)];
                    gm_to_l1_nd2nz(slot_421, view_628, 128, 256, 128, 256);
                    const auto slot_422 = l1_w1s.slot[0];
                    const auto view_629 = w_gate_s[((flat_e * 32768) + 26624)];
                    gm_to_l1_mx_scale_nd2nz(slot_422, view_629, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_419, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_423 = ub_cv_g.slot[0];
                    const auto view_630 = ub_cv_g.slot[0].as<half>();
                    l0c_to_ub(view_630, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_0, slot_286, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_419[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_w2_valid.wait();
                    const auto view_631 = w_down_q[(((flat_e_p_2 * 524288) + 393216) + 256)];
                    gm_to_l1_nd2nz(slot_418, view_631, 128, 256, 128, 1024);
                    const auto view_632 = w_down_s[(((flat_e_p_2 * 32768) + 24576) + 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_419, view_632, 128, 16, 64);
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
                        const auto slot_424 = ub_cv_g.slot[0];
                        const auto view_633 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_633, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_0, slot_287, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_425 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_425, 128, 512, 128, 256);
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
                    const auto slot_426 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_426[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_427 = l1_w1.slot[1];
                    const auto view_634 = w_up_q[((flat_e * 524288) + 425984)];
                    gm_to_l1_nd2nz(slot_427, view_634, 128, 256, 128, 256);
                    const auto slot_428 = l1_w1s.slot[1];
                    const auto view_635 = w_up_s[((flat_e * 32768) + 26624)];
                    gm_to_l1_mx_scale_nd2nz(slot_428, view_635, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_0, slot_286[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_429 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_429, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const auto slot_430 = ub_cv_u.slot[0];
                    const auto view_636 = ub_cv_u.slot[0].as<half>();
                    l0c_to_ub(view_636, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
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
                        const auto slot_431 = ub_cv_u.slot[0];
                        const auto view_637 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_637, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_0, slot_287[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    const auto slot_432 = l1_w2.slot[0];
                    const auto slot_433 = l1_w2s.slot[0];
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_8) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const auto slot_434 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_434[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_435 = l1_w1.slot[0];
                    const auto view_638 = w_gate_q[((flat_e * 524288) + 458752)];
                    gm_to_l1_nd2nz(slot_435, view_638, 128, 256, 128, 256);
                    const auto slot_436 = l1_w1s.slot[0];
                    const auto view_639 = w_gate_s[((flat_e * 32768) + 28672)];
                    gm_to_l1_mx_scale_nd2nz(slot_436, view_639, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_433, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_437 = ub_cv_g.slot[1];
                    const auto view_640 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_640, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_1, slot_288, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_433[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_w2_valid.wait();
                    const auto view_641 = w_down_q[(((flat_e_p_2 * 524288) + 393216) + 512)];
                    gm_to_l1_nd2nz(slot_432, view_641, 128, 256, 128, 1024);
                    const auto view_642 = w_down_s[(((flat_e_p_2 * 32768) + 24576) + 32)];
                    gm_to_l1_mx_scale_nd2nz(slot_433, view_642, 128, 16, 64);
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
                        const auto slot_438 = ub_cv_g.slot[1];
                        const auto view_643 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_643, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_1, slot_289, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_439 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_439, 128, 512, 128, 256);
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
                    const auto slot_440 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_440[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_441 = l1_w1.slot[1];
                    const auto view_644 = w_up_q[((flat_e * 524288) + 458752)];
                    gm_to_l1_nd2nz(slot_441, view_644, 128, 256, 128, 256);
                    const auto slot_442 = l1_w1s.slot[1];
                    const auto view_645 = w_up_s[((flat_e * 32768) + 28672)];
                    gm_to_l1_mx_scale_nd2nz(slot_442, view_645, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_1, slot_288[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_443 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_443, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const auto slot_444 = ub_cv_u.slot[1];
                    const auto view_646 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_646, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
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
                        const auto slot_445 = ub_cv_u.slot[1];
                        const auto view_647 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_647, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_1, slot_289[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    const auto slot_446 = l1_w2.slot[0];
                    const auto slot_447 = l1_w2s.slot[0];
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_8) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const auto slot_448 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_448[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_449 = l1_w1.slot[0];
                    const auto view_648 = w_gate_q[((flat_e * 524288) + 491520)];
                    gm_to_l1_nd2nz(slot_449, view_648, 128, 256, 128, 256);
                    const auto slot_450 = l1_w1s.slot[0];
                    const auto view_649 = w_gate_s[((flat_e * 32768) + 30720)];
                    gm_to_l1_mx_scale_nd2nz(slot_450, view_649, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_447, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_451 = ub_cv_g.slot[0];
                    const auto view_650 = ub_cv_g.slot[0].as<half>();
                    l0c_to_ub(view_650, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_2, slot_290, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_447[128], 128, 512, 128, 256);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_w2_valid.wait();
                    const auto view_651 = w_down_q[(((flat_e_p_2 * 524288) + 393216) + 768)];
                    gm_to_l1_nd2nz(slot_446, view_651, 128, 256, 128, 1024);
                    const auto view_652 = w_down_s[(((flat_e_p_2 * 32768) + 24576) + 48)];
                    gm_to_l1_mx_scale_nd2nz(slot_447, view_652, 128, 16, 64);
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
                        const auto slot_452 = ub_cv_g.slot[0];
                        const auto view_653 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_653, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_2, slot_291, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_453 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_453, 128, 512, 128, 256);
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
                    const auto slot_454 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_454[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_455 = l1_w1.slot[1];
                    const auto view_654 = w_up_q[((flat_e * 524288) + 491520)];
                    gm_to_l1_nd2nz(slot_455, view_654, 128, 256, 128, 256);
                    const auto slot_456 = l1_w1s.slot[1];
                    const auto view_655 = w_up_s[((flat_e * 32768) + 30720)];
                    gm_to_l1_mx_scale_nd2nz(slot_456, view_655, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_2, slot_290[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_457 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_457, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const auto slot_458 = ub_cv_u.slot[0];
                    const auto view_656 = ub_cv_u.slot[0].as<half>();
                    l0c_to_ub(view_656, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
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
                        const auto slot_459 = ub_cv_u.slot[0];
                        const auto view_657 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_657, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_2, slot_291[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    const auto slot_461 = l1_w2s.slot[0];
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_8) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const auto slot_462 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_462[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    if (s0_active_b) {
                        ev_w1_g_valid.wait();
                        const auto slot_463 = l1_w1.slot[0];
                        const auto view_658 = w_gate_q[(flat_e_n_2 * 524288)];
                        gm_to_l1_nd2nz(slot_463, view_658, 128, 256, 128, 256);
                        const auto slot_464 = l1_w1s.slot[0];
                        const auto view_659 = w_gate_s[(flat_e_n_2 * 32768)];
                        gm_to_l1_mx_scale_nd2nz(slot_464, view_659, 128, 16, 16);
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
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_461, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_465 = ub_cv_g.slot[1];
                    const auto view_660 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_660, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_3, slot_292, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_461[128], 128, 512, 128, 256);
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
                        const auto slot_466 = ub_cv_g.slot[1];
                        const auto view_661 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_661, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_lo_3, slot_293, 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_467 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_467, 128, 512, 128, 256);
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
                    const auto slot_468 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_468[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    if (s0_active_b) {
                        ev_w1_u_valid.wait();
                        const auto slot_469 = l1_w1.slot[1];
                        const auto view_662 = w_up_q[(flat_e_n_2 * 524288)];
                        gm_to_l1_nd2nz(slot_469, view_662, 128, 256, 128, 256);
                        const auto slot_470 = l1_w1s.slot[1];
                        const auto view_663 = w_up_s[(flat_e_n_2 * 32768)];
                        gm_to_l1_mx_scale_nd2nz(slot_470, view_663, 128, 16, 16);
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
                        const auto view_664 = x_ws[(x_row_base_rn_2 * 256)];
                        gm_to_l1_nd2nz(l1_x0, view_664, vm0_n_2, 256, 128, 256);
                        const auto view_665 = x_scale_ws[(x_row_base_rn_2 * 16)];
                        gm_to_l1_mx_scale_nd2nz(l1_xs0, view_665, vm0_n_2, 16, 16);
                        if (vm1_n_2 > 0) {
                            if (vm1_n_2 < 128) {
                                set_constant_to_l1(l1_x1, (uint8_t)((uint8_t)(0)), 1024);
                                set_constant_to_l1(l1_xs1, (uint8_t)((uint8_t)(0)), 64);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const int32_t add_448 = x_row_base_rn_2 + 128;
                            const auto view_666 = x_ws[(add_448 * 256)];
                            gm_to_l1_nd2nz(l1_x1, view_666, vm1_n_2, 256, 128, 256);
                            const auto view_667 = x_scale_ws[(add_448 * 16)];
                            gm_to_l1_mx_scale_nd2nz(l1_xs1, view_667, vm1_n_2, 16, 16);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_3, slot_292[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const auto slot_471 = ub_cv_u.slot[1];
                    const auto view_668 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_668, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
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
                        const auto slot_472 = ub_cv_u.slot[1];
                        const auto view_669 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_669, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, h1_hi_3, slot_293[128], 128, 512, 128, 256);
                    ev_hl1_valid.set();
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0ah0_valid.set();
                    ev_c0_ready.set();
                    ev_c0_ready.wait();
                    const auto view_670 = sorted_output[((m0_p_64 * 512) + 384)];
                    l0c_to_gm_nz2nd(view_670, l0c0, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                    ev_c0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                    ev_l0b2_valid.set();
                    ev_l0ah1_valid.set();
                    ev_c1_ready.set();
                    ev_c1_ready.wait();
                    const auto view_671 = sorted_output[((m1_p_64 * 512) + 384)];
                    l0c_to_gm_nz2nd(view_671, l0c1, vm1_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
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
                    const auto slot_473 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_473[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_474 = l1_w1.slot[0];
                    const auto view_672 = w_gate_q[((flat_e * 524288) + 32768)];
                    gm_to_l1_nd2nz(slot_474, view_672, 128, 256, 128, 256);
                    const auto slot_475 = l1_w1s.slot[0];
                    const auto view_673 = w_gate_s[((flat_e * 32768) + 2048)];
                    gm_to_l1_mx_scale_nd2nz(slot_475, view_673, 128, 16, 16);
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
                    const auto slot_476 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_476, 128, 512, 128, 256);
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
                    const auto slot_477 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_477[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_478 = l1_w1.slot[1];
                    const auto view_674 = w_up_q[((flat_e * 524288) + 32768)];
                    gm_to_l1_nd2nz(slot_478, view_674, 128, 256, 128, 256);
                    const auto slot_479 = l1_w1s.slot[1];
                    const auto view_675 = w_up_s[((flat_e * 32768) + 2048)];
                    gm_to_l1_mx_scale_nd2nz(slot_479, view_675, 128, 16, 16);
                    ev_w1_u_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_480 = ub_cv_g.slot[0];
                    const auto view_676 = ub_cv_g.slot[0].as<half>();
                    l0c_to_ub(view_676, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_481 = ub_cv_g.slot[0];
                        const auto view_677 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_677, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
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
                    const auto slot_482 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_482, 128, 512, 128, 256);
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
                    const auto slot_483 = ub_cv_u.slot[0];
                    const auto view_678 = ub_cv_u.slot[0].as<half>();
                    l0c_to_ub(view_678, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_484 = ub_cv_u.slot[0];
                        const auto view_679 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_679, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_hl1_ready.wait();
                    ev_w2_valid.wait();
                    const auto slot_485 = l1_w2.slot[0];
                    const auto view_680 = w_down_q[(flat_e_p_2 * 524288)];
                    gm_to_l1_nd2nz(slot_485, view_680, 128, 256, 128, 1024);
                    const auto slot_486 = l1_w2s.slot[0];
                    const auto view_681 = w_down_s[(flat_e_p_2 * 32768)];
                    gm_to_l1_mx_scale_nd2nz(slot_486, view_681, 128, 16, 64);
                    const auto slot_487 = l1_w2.slot[1];
                    const auto view_682 = w_down_q[((flat_e_p_2 * 524288) + 131072)];
                    gm_to_l1_nd2nz(slot_487, view_682, 128, 256, 128, 1024);
                    const auto slot_488 = l1_w2s.slot[1];
                    const auto view_683 = w_down_s[((flat_e_p_2 * 32768) + 8192)];
                    gm_to_l1_mx_scale_nd2nz(slot_488, view_683, 128, 16, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_0, slot_286, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_489 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_489, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_490 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_490, 128, 512, 128, 256);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_0, slot_286[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_491 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_491[128], 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_492 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_492[128], 128, 512, 128, 256);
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
                    const auto slot_493 = sh_l1_a0.slot[1];
                    const auto slot_494 = sh_l1_as0.slot[1];
                    const auto slot_495 = sh_l1_a1.slot[1];
                    const auto slot_496 = sh_l1_as1.slot[1];
                    const bool cmp_238 = vm0_p_2 < 128;
                    if (cmp_238) {
                        set_constant_to_l1(slot_493, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(slot_494, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const int32_t add_456 = h_row_base_r_2 + 256;
                    const auto view_684 = h_ws[(add_456 * 256)];
                    gm_to_l1_nd2nz(slot_493, view_684, vm0_p_2, 256, 128, 256);
                    const auto view_685 = h_scale_ws[(add_456 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_494, view_685, vm0_p_2, 16, 16);
                    const bool cmp_239 = vm1_p_2 > 0;
                    if (cmp_239) {
                        if (vm1_p_2 < 128) {
                            set_constant_to_l1(slot_495, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(slot_496, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const int32_t add_463 = add_456 + 128;
                        const auto view_686 = h_ws[(add_463 * 256)];
                        gm_to_l1_nd2nz(slot_495, view_686, vm1_p_2, 256, 128, 256);
                        const auto view_687 = h_scale_ws[(add_463 * 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_496, view_687, vm1_p_2, 16, 16);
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
                    const auto slot_497 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_497[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_498 = l1_w1.slot[0];
                    const auto view_688 = w_gate_q[((flat_e * 524288) + 65536)];
                    gm_to_l1_nd2nz(slot_498, view_688, 128, 256, 128, 256);
                    const auto slot_499 = l1_w1s.slot[0];
                    const auto view_689 = w_gate_s[((flat_e * 32768) + 4096)];
                    gm_to_l1_mx_scale_nd2nz(slot_499, view_689, 128, 16, 16);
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
                    const auto slot_500 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_500, 128, 512, 128, 256);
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
                    const auto slot_501 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_501[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_502 = l1_w1.slot[1];
                    const auto view_690 = w_up_q[((flat_e * 524288) + 65536)];
                    gm_to_l1_nd2nz(slot_502, view_690, 128, 256, 128, 256);
                    const auto slot_503 = l1_w1s.slot[1];
                    const auto view_691 = w_up_s[((flat_e * 32768) + 4096)];
                    gm_to_l1_mx_scale_nd2nz(slot_503, view_691, 128, 16, 16);
                    ev_w1_u_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_504 = ub_cv_g.slot[1];
                    const auto view_692 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_692, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_505 = ub_cv_g.slot[1];
                        const auto view_693 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_693, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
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
                    const auto slot_506 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_506, 128, 512, 128, 256);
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
                    const auto slot_507 = ub_cv_u.slot[1];
                    const auto view_694 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_694, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_508 = ub_cv_u.slot[1];
                        const auto view_695 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_695, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_hl1_ready.wait();
                    ev_w2_valid.wait();
                    const auto slot_509 = l1_w2.slot[0];
                    const auto view_696 = w_down_q[((flat_e_p_2 * 524288) + 256)];
                    gm_to_l1_nd2nz(slot_509, view_696, 128, 256, 128, 1024);
                    const auto slot_510 = l1_w2s.slot[0];
                    const auto view_697 = w_down_s[((flat_e_p_2 * 32768) + 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_510, view_697, 128, 16, 64);
                    const auto slot_511 = l1_w2.slot[1];
                    const auto view_698 = w_down_q[(((flat_e_p_2 * 524288) + 131072) + 256)];
                    gm_to_l1_nd2nz(slot_511, view_698, 128, 256, 128, 1024);
                    const auto slot_512 = l1_w2s.slot[1];
                    const auto view_699 = w_down_s[(((flat_e_p_2 * 32768) + 8192) + 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_512, view_699, 128, 16, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_1, slot_288, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_513 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_513, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_514 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_514, 128, 512, 128, 256);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_1, slot_288[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_515 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_515[128], 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_516 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_516[128], 128, 512, 128, 256);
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
                    const auto slot_517 = sh_l1_w0.slot[0];
                    const auto slot_518 = sh_l1_ws0.slot[0];
                    const auto slot_519 = sh_l1_w1.slot[0];
                    const auto slot_520 = sh_l1_ws1.slot[0];
                    if (cmp_238) {
                        set_constant_to_l1(slot_517, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(slot_518, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const int32_t add_472 = h_row_base_r_2 + 512;
                    const auto view_700 = h_ws[(add_472 * 256)];
                    gm_to_l1_nd2nz(slot_517, view_700, vm0_p_2, 256, 128, 256);
                    const auto view_701 = h_scale_ws[(add_472 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_518, view_701, vm0_p_2, 16, 16);
                    if (cmp_239) {
                        if (vm1_p_2 < 128) {
                            set_constant_to_l1(slot_519, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(slot_520, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const int32_t add_479 = add_472 + 128;
                        const auto view_702 = h_ws[(add_479 * 256)];
                        gm_to_l1_nd2nz(slot_519, view_702, vm1_p_2, 256, 128, 256);
                        const auto view_703 = h_scale_ws[(add_479 * 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_520, view_703, vm1_p_2, 16, 16);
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
                    const auto slot_521 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_521[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_522 = l1_w1.slot[0];
                    const auto view_704 = w_gate_q[((flat_e * 524288) + 98304)];
                    gm_to_l1_nd2nz(slot_522, view_704, 128, 256, 128, 256);
                    const auto slot_523 = l1_w1s.slot[0];
                    const auto view_705 = w_gate_s[((flat_e * 32768) + 6144)];
                    gm_to_l1_mx_scale_nd2nz(slot_523, view_705, 128, 16, 16);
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
                    const auto slot_524 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_524, 128, 512, 128, 256);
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
                    const auto slot_525 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_525[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_526 = l1_w1.slot[1];
                    const auto view_706 = w_up_q[((flat_e * 524288) + 98304)];
                    gm_to_l1_nd2nz(slot_526, view_706, 128, 256, 128, 256);
                    const auto slot_527 = l1_w1s.slot[1];
                    const auto view_707 = w_up_s[((flat_e * 32768) + 6144)];
                    gm_to_l1_mx_scale_nd2nz(slot_527, view_707, 128, 16, 16);
                    ev_w1_u_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_528 = ub_cv_g.slot[0];
                    const auto view_708 = ub_cv_g.slot[0].as<half>();
                    l0c_to_ub(view_708, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_529 = ub_cv_g.slot[0];
                        const auto view_709 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_709, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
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
                    const auto slot_530 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_530, 128, 512, 128, 256);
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
                    const auto slot_531 = ub_cv_u.slot[0];
                    const auto view_710 = ub_cv_u.slot[0].as<half>();
                    l0c_to_ub(view_710, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_532 = ub_cv_u.slot[0];
                        const auto view_711 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_711, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_hl1_ready.wait();
                    ev_w2_valid.wait();
                    const auto slot_533 = l1_w2.slot[0];
                    const auto view_712 = w_down_q[((flat_e_p_2 * 524288) + 512)];
                    gm_to_l1_nd2nz(slot_533, view_712, 128, 256, 128, 1024);
                    const auto slot_534 = l1_w2s.slot[0];
                    const auto view_713 = w_down_s[((flat_e_p_2 * 32768) + 32)];
                    gm_to_l1_mx_scale_nd2nz(slot_534, view_713, 128, 16, 64);
                    const auto slot_535 = l1_w2.slot[1];
                    const auto view_714 = w_down_q[(((flat_e_p_2 * 524288) + 131072) + 512)];
                    gm_to_l1_nd2nz(slot_535, view_714, 128, 256, 128, 1024);
                    const auto slot_536 = l1_w2s.slot[1];
                    const auto view_715 = w_down_s[(((flat_e_p_2 * 32768) + 8192) + 32)];
                    gm_to_l1_mx_scale_nd2nz(slot_536, view_715, 128, 16, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_2, slot_290, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_537 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_537, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_538 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_538, 128, 512, 128, 256);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_2, slot_290[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_539 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_539[128], 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_540 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_540[128], 128, 512, 128, 256);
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
                    const auto slot_541 = sh_l1_w0.slot[1];
                    const auto slot_542 = sh_l1_ws0.slot[1];
                    const auto slot_543 = sh_l1_w1.slot[1];
                    const auto slot_544 = sh_l1_ws1.slot[1];
                    if (cmp_238) {
                        set_constant_to_l1(slot_541, (uint8_t)((uint8_t)(0)), 1024);
                        set_constant_to_l1(slot_542, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const int32_t add_488 = h_row_base_r_2 + 768;
                    const auto view_716 = h_ws[(add_488 * 256)];
                    gm_to_l1_nd2nz(slot_541, view_716, vm0_p_2, 256, 128, 256);
                    const auto view_717 = h_scale_ws[(add_488 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_542, view_717, vm0_p_2, 16, 16);
                    if (cmp_239) {
                        if (vm1_p_2 < 128) {
                            set_constant_to_l1(slot_543, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(slot_544, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const int32_t add_495 = add_488 + 128;
                        const auto view_718 = h_ws[(add_495 * 256)];
                        gm_to_l1_nd2nz(slot_543, view_718, vm1_p_2, 256, 128, 256);
                        const auto view_719 = h_scale_ws[(add_495 * 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_544, view_719, vm1_p_2, 16, 16);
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
                    const auto slot_545 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_545[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_546 = l1_w1.slot[0];
                    const auto view_720 = w_gate_q[((flat_e * 524288) + 131072)];
                    gm_to_l1_nd2nz(slot_546, view_720, 128, 256, 128, 256);
                    const auto slot_547 = l1_w1s.slot[0];
                    const auto view_721 = w_gate_s[((flat_e * 32768) + 8192)];
                    gm_to_l1_mx_scale_nd2nz(slot_547, view_721, 128, 16, 16);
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
                    const auto slot_548 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_548, 128, 512, 128, 256);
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
                    const auto slot_549 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_549[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_550 = l1_w1.slot[1];
                    const auto view_722 = w_up_q[((flat_e * 524288) + 131072)];
                    gm_to_l1_nd2nz(slot_550, view_722, 128, 256, 128, 256);
                    const auto slot_551 = l1_w1s.slot[1];
                    const auto view_723 = w_up_s[((flat_e * 32768) + 8192)];
                    gm_to_l1_mx_scale_nd2nz(slot_551, view_723, 128, 16, 16);
                    ev_w1_u_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_552 = ub_cv_g.slot[1];
                    const auto view_724 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_724, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_553 = ub_cv_g.slot[1];
                        const auto view_725 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_725, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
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
                    const auto slot_554 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_554, 128, 512, 128, 256);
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
                    const auto slot_555 = ub_cv_u.slot[1];
                    const auto view_726 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_726, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_556 = ub_cv_u.slot[1];
                        const auto view_727 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_727, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_hl1_ready.wait();
                    ev_w2_valid.wait();
                    const auto slot_557 = l1_w2.slot[0];
                    const auto view_728 = w_down_q[((flat_e_p_2 * 524288) + 768)];
                    gm_to_l1_nd2nz(slot_557, view_728, 128, 256, 128, 1024);
                    const auto slot_558 = l1_w2s.slot[0];
                    const auto view_729 = w_down_s[((flat_e_p_2 * 32768) + 48)];
                    gm_to_l1_mx_scale_nd2nz(slot_558, view_729, 128, 16, 64);
                    const auto slot_559 = l1_w2.slot[1];
                    const auto view_730 = w_down_q[(((flat_e_p_2 * 524288) + 131072) + 768)];
                    gm_to_l1_nd2nz(slot_559, view_730, 128, 256, 128, 1024);
                    const auto slot_560 = l1_w2s.slot[1];
                    const auto view_731 = w_down_s[(((flat_e_p_2 * 32768) + 8192) + 48)];
                    gm_to_l1_mx_scale_nd2nz(slot_560, view_731, 128, 16, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_3, slot_292, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_561 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_561, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_562 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_562, 128, 512, 128, 256);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_3, slot_292[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_563 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_563[128], 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_564 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_564[128], 128, 512, 128, 256);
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
                    const int64_t add_504 = m0_p_64 + vm0_p_2;
                    const auto view_732 = sorted_output[(m0_p_64 * 512)];
                    l0c_to_gm_nz2nd(view_732, l0c0, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                    ev_c0_valid.set();
                    ev_c1_ready.wait();
                    const auto view_733 = sorted_output[((m0_p_64 * 512) + 128)];
                    l0c_to_gm_nz2nd(view_733, l0c1, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c1_valid.set();
                    ev_c0_valid.wait();
                    ev_c1_valid.wait();
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_12) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const auto slot_565 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_565[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_566 = l1_w1.slot[0];
                    const auto view_734 = w_gate_q[((flat_e * 524288) + 163840)];
                    gm_to_l1_nd2nz(slot_566, view_734, 128, 256, 128, 256);
                    const auto slot_567 = l1_w1s.slot[0];
                    const auto view_735 = w_gate_s[((flat_e * 32768) + 10240)];
                    gm_to_l1_mx_scale_nd2nz(slot_567, view_735, 128, 16, 16);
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
                    const auto slot_568 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_568, 128, 512, 128, 256);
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
                    const auto slot_569 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_569[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_570 = l1_w1.slot[1];
                    const auto view_736 = w_up_q[((flat_e * 524288) + 163840)];
                    gm_to_l1_nd2nz(slot_570, view_736, 128, 256, 128, 256);
                    const auto slot_571 = l1_w1s.slot[1];
                    const auto view_737 = w_up_s[((flat_e * 32768) + 10240)];
                    gm_to_l1_mx_scale_nd2nz(slot_571, view_737, 128, 16, 16);
                    ev_w1_u_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_572 = ub_cv_g.slot[0];
                    const auto view_738 = ub_cv_g.slot[0].as<half>();
                    l0c_to_ub(view_738, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_573 = ub_cv_g.slot[0];
                        const auto view_739 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_739, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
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
                    const auto slot_574 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_574, 128, 512, 128, 256);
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
                    const auto slot_575 = ub_cv_u.slot[0];
                    const auto view_740 = ub_cv_u.slot[0].as<half>();
                    l0c_to_ub(view_740, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_576 = ub_cv_u.slot[0];
                        const auto view_741 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_741, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_w2_valid.wait();
                    const auto slot_577 = l1_w2.slot[0];
                    const auto view_742 = w_down_q[((flat_e_p_2 * 524288) + 262144)];
                    gm_to_l1_nd2nz(slot_577, view_742, 128, 256, 128, 1024);
                    const auto slot_578 = l1_w2s.slot[0];
                    const auto view_743 = w_down_s[((flat_e_p_2 * 32768) + 16384)];
                    gm_to_l1_mx_scale_nd2nz(slot_578, view_743, 128, 16, 64);
                    const auto slot_579 = l1_w2.slot[1];
                    const auto view_744 = w_down_q[((flat_e_p_2 * 524288) + 393216)];
                    gm_to_l1_nd2nz(slot_579, view_744, 128, 256, 128, 1024);
                    const auto slot_580 = l1_w2s.slot[1];
                    const auto view_745 = w_down_s[((flat_e_p_2 * 32768) + 24576)];
                    gm_to_l1_mx_scale_nd2nz(slot_580, view_745, 128, 16, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_0, slot_286, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_581 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_581, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_582 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_582, 128, 512, 128, 256);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_0, slot_286[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_583 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_583[128], 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_584 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_584[128], 128, 512, 128, 256);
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
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_12) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const auto slot_585 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_585[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_586 = l1_w1.slot[0];
                    const auto view_746 = w_gate_q[((flat_e * 524288) + 196608)];
                    gm_to_l1_nd2nz(slot_586, view_746, 128, 256, 128, 256);
                    const auto slot_587 = l1_w1s.slot[0];
                    const auto view_747 = w_gate_s[((flat_e * 32768) + 12288)];
                    gm_to_l1_mx_scale_nd2nz(slot_587, view_747, 128, 16, 16);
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
                    const auto slot_588 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_588, 128, 512, 128, 256);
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
                    const auto slot_589 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_589[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_590 = l1_w1.slot[1];
                    const auto view_748 = w_up_q[((flat_e * 524288) + 196608)];
                    gm_to_l1_nd2nz(slot_590, view_748, 128, 256, 128, 256);
                    const auto slot_591 = l1_w1s.slot[1];
                    const auto view_749 = w_up_s[((flat_e * 32768) + 12288)];
                    gm_to_l1_mx_scale_nd2nz(slot_591, view_749, 128, 16, 16);
                    ev_w1_u_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_592 = ub_cv_g.slot[1];
                    const auto view_750 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_750, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_593 = ub_cv_g.slot[1];
                        const auto view_751 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_751, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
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
                    const auto slot_594 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_594, 128, 512, 128, 256);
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
                    const auto slot_595 = ub_cv_u.slot[1];
                    const auto view_752 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_752, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_596 = ub_cv_u.slot[1];
                        const auto view_753 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_753, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_w2_valid.wait();
                    const auto slot_597 = l1_w2.slot[0];
                    const auto view_754 = w_down_q[(((flat_e_p_2 * 524288) + 262144) + 256)];
                    gm_to_l1_nd2nz(slot_597, view_754, 128, 256, 128, 1024);
                    const auto slot_598 = l1_w2s.slot[0];
                    const auto view_755 = w_down_s[(((flat_e_p_2 * 32768) + 16384) + 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_598, view_755, 128, 16, 64);
                    const auto slot_599 = l1_w2.slot[1];
                    const auto view_756 = w_down_q[(((flat_e_p_2 * 524288) + 393216) + 256)];
                    gm_to_l1_nd2nz(slot_599, view_756, 128, 256, 128, 1024);
                    const auto slot_600 = l1_w2s.slot[1];
                    const auto view_757 = w_down_s[(((flat_e_p_2 * 32768) + 24576) + 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_600, view_757, 128, 16, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_1, slot_288, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_601 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_601, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_602 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_602, 128, 512, 128, 256);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_1, slot_288[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_603 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_603[128], 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_604 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_604[128], 128, 512, 128, 256);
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
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_12) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const auto slot_605 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_605[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_606 = l1_w1.slot[0];
                    const auto view_758 = w_gate_q[((flat_e * 524288) + 229376)];
                    gm_to_l1_nd2nz(slot_606, view_758, 128, 256, 128, 256);
                    const auto slot_607 = l1_w1s.slot[0];
                    const auto view_759 = w_gate_s[((flat_e * 32768) + 14336)];
                    gm_to_l1_mx_scale_nd2nz(slot_607, view_759, 128, 16, 16);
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
                    const auto slot_608 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_608, 128, 512, 128, 256);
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
                    const auto slot_609 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_609[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_610 = l1_w1.slot[1];
                    const auto view_760 = w_up_q[((flat_e * 524288) + 229376)];
                    gm_to_l1_nd2nz(slot_610, view_760, 128, 256, 128, 256);
                    const auto slot_611 = l1_w1s.slot[1];
                    const auto view_761 = w_up_s[((flat_e * 32768) + 14336)];
                    gm_to_l1_mx_scale_nd2nz(slot_611, view_761, 128, 16, 16);
                    ev_w1_u_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_612 = ub_cv_g.slot[0];
                    const auto view_762 = ub_cv_g.slot[0].as<half>();
                    l0c_to_ub(view_762, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_613 = ub_cv_g.slot[0];
                        const auto view_763 = ub_cv_g.slot[0].as<half>();
                        l0c_to_ub(view_763, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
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
                    const auto slot_614 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_614, 128, 512, 128, 256);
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
                    const auto slot_615 = ub_cv_u.slot[0];
                    const auto view_764 = ub_cv_u.slot[0].as<half>();
                    l0c_to_ub(view_764, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_616 = ub_cv_u.slot[0];
                        const auto view_765 = ub_cv_u.slot[0].as<half>();
                        l0c_to_ub(view_765, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_w2_valid.wait();
                    const auto slot_617 = l1_w2.slot[0];
                    const auto view_766 = w_down_q[(((flat_e_p_2 * 524288) + 262144) + 512)];
                    gm_to_l1_nd2nz(slot_617, view_766, 128, 256, 128, 1024);
                    const auto slot_618 = l1_w2s.slot[0];
                    const auto view_767 = w_down_s[(((flat_e_p_2 * 32768) + 16384) + 32)];
                    gm_to_l1_mx_scale_nd2nz(slot_618, view_767, 128, 16, 64);
                    const auto slot_619 = l1_w2.slot[1];
                    const auto view_768 = w_down_q[(((flat_e_p_2 * 524288) + 393216) + 512)];
                    gm_to_l1_nd2nz(slot_619, view_768, 128, 256, 128, 1024);
                    const auto slot_620 = l1_w2s.slot[1];
                    const auto view_769 = w_down_s[(((flat_e_p_2 * 32768) + 24576) + 32)];
                    gm_to_l1_mx_scale_nd2nz(slot_620, view_769, 128, 16, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_2, slot_290, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_621 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_621, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_622 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_622, 128, 512, 128, 256);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_2, slot_290[128], 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_623 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_623[128], 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_624 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_624[128], 128, 512, 128, 256);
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
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_12) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const auto slot_625 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_625[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_626 = l1_w1.slot[0];
                    const auto view_770 = w_gate_q[((flat_e * 524288) + 262144)];
                    gm_to_l1_nd2nz(slot_626, view_770, 128, 256, 128, 256);
                    const auto slot_627 = l1_w1s.slot[0];
                    const auto view_771 = w_gate_s[((flat_e * 32768) + 16384)];
                    gm_to_l1_mx_scale_nd2nz(slot_627, view_771, 128, 16, 16);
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
                    const auto slot_628 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_628, 128, 512, 128, 256);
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
                    const auto slot_629 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_629[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_630 = l1_w1.slot[1];
                    const auto view_772 = w_up_q[((flat_e * 524288) + 262144)];
                    gm_to_l1_nd2nz(slot_630, view_772, 128, 256, 128, 256);
                    const auto slot_631 = l1_w1s.slot[1];
                    const auto view_773 = w_up_s[((flat_e * 32768) + 16384)];
                    gm_to_l1_mx_scale_nd2nz(slot_631, view_773, 128, 16, 16);
                    ev_w1_u_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_632 = ub_cv_g.slot[1];
                    const auto view_774 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_774, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_633 = ub_cv_g.slot[1];
                        const auto view_775 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_775, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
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
                    const auto slot_634 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_634, 128, 512, 128, 256);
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
                    const auto slot_635 = ub_cv_u.slot[1];
                    const auto view_776 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_776, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_12) {
                        ev_c3_ready.wait();
                        const auto slot_636 = ub_cv_u.slot[1];
                        const auto view_777 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_777, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_w2_valid.wait();
                    const auto slot_637 = l1_w2.slot[0];
                    const auto view_778 = w_down_q[(((flat_e_p_2 * 524288) + 262144) + 768)];
                    gm_to_l1_nd2nz(slot_637, view_778, 128, 256, 128, 1024);
                    const auto slot_638 = l1_w2s.slot[0];
                    const auto view_779 = w_down_s[(((flat_e_p_2 * 32768) + 16384) + 48)];
                    gm_to_l1_mx_scale_nd2nz(slot_638, view_779, 128, 16, 64);
                    const auto slot_639 = l1_w2.slot[1];
                    const auto view_780 = w_down_q[(((flat_e_p_2 * 524288) + 393216) + 768)];
                    gm_to_l1_nd2nz(slot_639, view_780, 128, 256, 128, 1024);
                    const auto slot_640 = l1_w2s.slot[1];
                    const auto view_781 = w_down_s[(((flat_e_p_2 * 32768) + 24576) + 48)];
                    gm_to_l1_mx_scale_nd2nz(slot_640, view_781, 128, 16, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_3, slot_292, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_641 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_641, 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_642 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_642, 128, 512, 128, 256);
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
                    l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_3, slot_292[128], 128, 512, 128, 256);
                    ev_hl1_valid.set();
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const auto slot_643 = l1_w2s.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_643[128], 128, 512, 128, 256);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const auto slot_644 = l1_w2s.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_644[128], 128, 512, 128, 256);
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
                    const auto view_782 = sorted_output[((m0_p_64 * 512) + 256)];
                    l0c_to_gm_nz2nd(view_782, l0c0, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                    ev_c0_valid.set();
                    ev_c1_ready.wait();
                    const auto view_783 = sorted_output[((m0_p_64 * 512) + 384)];
                    l0c_to_gm_nz2nd(view_783, l0c1, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c1_valid.set();
                    for (int32_t j_rem = 8; j_rem < 15; j_rem += 1) {
                        const int32_t mul_192 = (j_rem + 1) * 128;
                        const int32_t and_7 = j_rem & 1;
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
                        const auto slot_645 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_645[128], 128, 512, 128, 256);
                        ev_w1_g_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_g_valid.wait();
                        const auto slot_646 = l1_w1.slot[0];
                        const auto view_784 = w_gate_q[((flat_e * 524288) + (mul_192 * 256))];
                        gm_to_l1_nd2nz(slot_646, view_784, 128, 256, 128, 256);
                        const auto slot_647 = l1_w1s.slot[0];
                        const auto view_785 = w_gate_s[((flat_e * 32768) + (mul_192 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_647, view_785, 128, 16, 16);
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
                        const auto slot_648 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_648, 128, 512, 128, 256);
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
                        const auto slot_649 = l1_w1s.slot[1];
                        l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_649[128], 128, 512, 128, 256);
                        ev_w1_u_valid.set();
                        ev_l0b3_ready.set();
                        ev_w1_u_valid.wait();
                        const auto slot_650 = l1_w1.slot[1];
                        const auto view_786 = w_up_q[((flat_e * 524288) + (mul_192 * 256))];
                        gm_to_l1_nd2nz(slot_650, view_786, 128, 256, 128, 256);
                        const auto slot_651 = l1_w1s.slot[1];
                        const auto view_787 = w_up_s[((flat_e * 32768) + (mul_192 * 16))];
                        gm_to_l1_mx_scale_nd2nz(slot_651, view_787, 128, 16, 16);
                        ev_w1_u_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        ev_c2_ready.wait();
                        const auto slot_652 = ub_cv_g.slot[and_7];
                        const auto view_788 = ub_cv_g.slot[and_7].as<half>();
                        l0c_to_ub(view_788, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        if (vm1_pos_b_20) {
                            ev_c3_ready.wait();
                            const auto slot_653 = ub_cv_g.slot[and_7];
                            const auto view_789 = ub_cv_g.slot[and_7].as<half>();
                            l0c_to_ub(view_789, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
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
                        const auto slot_654 = l1_w1s.slot[0];
                        l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_654, 128, 512, 128, 256);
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
                        const auto slot_655 = ub_cv_u.slot[and_7];
                        const auto view_790 = ub_cv_u.slot[and_7].as<half>();
                        l0c_to_ub(view_790, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        if (vm1_pos_b_20) {
                            ev_c3_ready.wait();
                            const auto slot_656 = ub_cv_u.slot[and_7];
                            const auto view_791 = ub_cv_u.slot[and_7].as<half>();
                            l0c_to_ub(view_791, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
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
                    const auto slot_657 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_657[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    if (s0_active_b) {
                        ev_w1_g_valid.wait();
                        const auto slot_658 = l1_w1.slot[0];
                        const auto view_792 = w_gate_q[(flat_e_n_2 * 524288)];
                        gm_to_l1_nd2nz(slot_658, view_792, 128, 256, 128, 256);
                        const auto slot_659 = l1_w1s.slot[0];
                        const auto view_793 = w_gate_s[(flat_e_n_2 * 32768)];
                        gm_to_l1_mx_scale_nd2nz(slot_659, view_793, 128, 16, 16);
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
                    const auto slot_660 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_660, 128, 512, 128, 256);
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
                    const auto slot_661 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_661[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    if (s0_active_b) {
                        ev_w1_u_valid.wait();
                        const auto slot_662 = l1_w1.slot[1];
                        const auto view_794 = w_up_q[(flat_e_n_2 * 524288)];
                        gm_to_l1_nd2nz(slot_662, view_794, 128, 256, 128, 256);
                        const auto slot_663 = l1_w1s.slot[1];
                        const auto view_795 = w_up_s[(flat_e_n_2 * 32768)];
                        gm_to_l1_mx_scale_nd2nz(slot_663, view_795, 128, 16, 16);
                        ev_w1_u_ready.set();
                    } else {
                        ev_w1_u_valid.wait();
                        ev_w1_u_ready.set();
                    }
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_664 = ub_cv_g.slot[1];
                    const auto view_796 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_796, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_21) {
                        ev_c3_ready.wait();
                        const auto slot_665 = ub_cv_g.slot[1];
                        const auto view_797 = ub_cv_g.slot[1].as<half>();
                        l0c_to_ub(view_797, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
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
                        const auto view_798 = x_ws[(x_row_base_rn_2 * 256)];
                        gm_to_l1_nd2nz(l1_x0, view_798, vm0_n_2, 256, 128, 256);
                        const auto view_799 = x_scale_ws[(x_row_base_rn_2 * 16)];
                        gm_to_l1_mx_scale_nd2nz(l1_xs0, view_799, vm0_n_2, 16, 16);
                        if (vm1_n_2 > 0) {
                            if (vm1_n_2 < 128) {
                                set_constant_to_l1(l1_x1, (uint8_t)((uint8_t)(0)), 1024);
                                set_constant_to_l1(l1_xs1, (uint8_t)((uint8_t)(0)), 64);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const int32_t add_515 = x_row_base_rn_2 + 128;
                            const auto view_800 = x_ws[(add_515 * 256)];
                            gm_to_l1_nd2nz(l1_x1, view_800, vm1_n_2, 256, 128, 256);
                            const auto view_801 = x_scale_ws[(add_515 * 16)];
                            gm_to_l1_mx_scale_nd2nz(l1_xs1, view_801, vm1_n_2, 16, 16);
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
                    const auto slot_666 = ub_cv_u.slot[1];
                    const auto view_802 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_802, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_21) {
                        ev_c3_ready.wait();
                        const auto slot_667 = ub_cv_u.slot[1];
                        const auto view_803 = ub_cv_u.slot[1].as<half>();
                        l0c_to_ub(view_803, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                }
            } else {
                for (int32_t j_t0 = 0; j_t0 < 15; j_t0 += 1) {
                    const int32_t mul_193 = (j_t0 + 1) * 128;
                    const int32_t and_8 = j_t0 & 1;
                    const bool vm1_pos_b_22 = vm1 > 0;
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    if (vm1_pos_b_22) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const auto slot_668 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_668[128], 128, 512, 128, 256);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const auto slot_669 = l1_w1.slot[0];
                    const auto view_804 = w_gate_q[((flat_e * 524288) + (mul_193 * 256))];
                    gm_to_l1_nd2nz(slot_669, view_804, 128, 256, 128, 256);
                    const auto slot_670 = l1_w1s.slot[0];
                    const auto view_805 = w_gate_s[((flat_e * 32768) + (mul_193 * 16))];
                    gm_to_l1_mx_scale_nd2nz(slot_670, view_805, 128, 16, 16);
                    ev_w1_g_ready.set();
                    if (vm1_pos_b_22) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_22) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                        ev_l0ah1_ready.set();
                    }
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_671 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_671, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    if (vm1_pos_b_22) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    ev_l0b3_valid.wait();
                    const auto slot_672 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_672[128], 128, 512, 128, 256);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const auto slot_673 = l1_w1.slot[1];
                    const auto view_806 = w_up_q[((flat_e * 524288) + (mul_193 * 256))];
                    gm_to_l1_nd2nz(slot_673, view_806, 128, 256, 128, 256);
                    const auto slot_674 = l1_w1s.slot[1];
                    const auto view_807 = w_up_s[((flat_e * 32768) + (mul_193 * 16))];
                    gm_to_l1_mx_scale_nd2nz(slot_674, view_807, 128, 16, 16);
                    ev_w1_u_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const auto slot_675 = ub_cv_g.slot[and_8];
                    const auto view_808 = ub_cv_g.slot[and_8].as<half>();
                    l0c_to_ub(view_808, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_22) {
                        ev_c3_ready.wait();
                        const auto slot_676 = ub_cv_g.slot[and_8];
                        const auto view_809 = ub_cv_g.slot[and_8].as<half>();
                        l0c_to_ub(view_809, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    if (vm1_pos_b_22) {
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
                    if (vm1_pos_b_22) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const auto slot_677 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_0_lo, slot_677, 128, 512, 128, 256);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c2_ready.set();
                    if (vm1_pos_b_22) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                        ev_c3_ready.set();
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    ev_c2_ready.wait();
                    const auto slot_678 = ub_cv_u.slot[and_8];
                    const auto view_810 = ub_cv_u.slot[and_8].as<half>();
                    l0c_to_ub(view_810, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_22) {
                        ev_c3_ready.wait();
                        const auto slot_679 = ub_cv_u.slot[and_8];
                        const auto view_811 = ub_cv_u.slot[and_8].as<half>();
                        l0c_to_ub(view_811, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                }
                const bool vm1_pos_b_23 = vm1 > 0;
                ev_l0b0_ready.wait();
                ev_c2_valid.wait();
                mmad_mx(l0c2, l0a_x0_lo_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                if (vm1_pos_b_23) {
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_fp4, l1_x1_lo, l1_xs1, 128, 512, 128, 256);
                    ev_l0ah0_ready.set();
                }
                ev_l0b3_valid.wait();
                const auto slot_680 = l1_w1s.slot[0];
                l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_0_hi, slot_680[128], 128, 512, 128, 256);
                ev_w1_g_valid.set();
                ev_l0b3_ready.set();
                if (s0_active_b) {
                    ev_w1_g_valid.wait();
                    const auto slot_681 = l1_w1.slot[0];
                    const auto view_812 = w_gate_q[(flat_e_n_2 * 524288)];
                    gm_to_l1_nd2nz(slot_681, view_812, 128, 256, 128, 256);
                    const auto slot_682 = l1_w1s.slot[0];
                    const auto view_813 = w_gate_s[(flat_e_n_2 * 32768)];
                    gm_to_l1_mx_scale_nd2nz(slot_682, view_813, 128, 16, 16);
                    ev_w1_g_ready.set();
                } else {
                    ev_w1_g_valid.wait();
                    ev_w1_g_ready.set();
                }
                if (vm1_pos_b_23) {
                    ev_l0ah0_ready.wait();
                    ev_c3_valid.wait();
                    mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    ev_l0ah0_valid.set();
                }
                ev_l0b0_valid.set();
                if (vm1_pos_b_23) {
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_fp4, l1_x1_hi, l1_xs1[128], 128, 512, 128, 256);
                    ev_l0ah1_ready.set();
                }
                ev_w1_u_ready.wait();
                ev_l0b0_valid.wait();
                const auto slot_683 = l1_w1s.slot[1];
                l1_to_l0_mx<false>(l0b_w1_fp4_0, l1_w1_1_lo, slot_683, 128, 512, 128, 256);
                ev_l0b0_ready.set();
                ev_l0b3_ready.wait();
                mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                ev_c2_ready.set();
                if (vm1_pos_b_23) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c3_ready.set();
                    ev_l0ah1_valid.set();
                }
                ev_l0b3_valid.set();
                ev_l0b3_valid.wait();
                const auto slot_684 = l1_w1s.slot[1];
                l1_to_l0_mx<false>(l0b_w1_fp4_1, l1_w1_1_hi, slot_684[128], 128, 512, 128, 256);
                ev_w1_u_valid.set();
                ev_l0b3_ready.set();
                if (s0_active_b) {
                    ev_w1_u_valid.wait();
                    const auto slot_685 = l1_w1.slot[1];
                    const auto view_814 = w_up_q[(flat_e_n_2 * 524288)];
                    gm_to_l1_nd2nz(slot_685, view_814, 128, 256, 128, 256);
                    const auto slot_686 = l1_w1s.slot[1];
                    const auto view_815 = w_up_s[(flat_e_n_2 * 32768)];
                    gm_to_l1_mx_scale_nd2nz(slot_686, view_815, 128, 16, 16);
                    ev_w1_u_ready.set();
                } else {
                    ev_w1_u_valid.wait();
                    ev_w1_u_ready.set();
                }
                WAIT_VEC<PIPE_S>(1);
                ev_c2_ready.wait();
                const auto slot_687 = ub_cv_g.slot[1];
                const auto view_816 = ub_cv_g.slot[1].as<half>();
                l0c_to_ub(view_816, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                ev_c2_valid.set();
                if (vm1_pos_b_23) {
                    ev_c3_ready.wait();
                    const auto slot_688 = ub_cv_g.slot[1];
                    const auto view_817 = ub_cv_g.slot[1].as<half>();
                    l0c_to_ub(view_817, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    ev_c3_valid.set();
                }
                if (vm1_pos_b_23) {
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
                    const auto view_818 = x_ws[(x_row_base_rn_2 * 256)];
                    gm_to_l1_nd2nz(l1_x0, view_818, vm0_n_2, 256, 128, 256);
                    const auto view_819 = x_scale_ws[(x_row_base_rn_2 * 16)];
                    gm_to_l1_mx_scale_nd2nz(l1_xs0, view_819, vm0_n_2, 16, 16);
                    if (vm1_n_2 > 0) {
                        if (vm1_n_2 < 128) {
                            set_constant_to_l1(l1_x1, (uint8_t)((uint8_t)(0)), 1024);
                            set_constant_to_l1(l1_xs1, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const int32_t add_528 = x_row_base_rn_2 + 128;
                        const auto view_820 = x_ws[(add_528 * 256)];
                        gm_to_l1_nd2nz(l1_x1, view_820, vm1_n_2, 256, 128, 256);
                        const auto view_821 = x_scale_ws[(add_528 * 16)];
                        gm_to_l1_mx_scale_nd2nz(l1_xs1, view_821, vm1_n_2, 16, 16);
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
                if (vm1_pos_b_23) {
                    ev_l0ah0_ready.wait();
                    ev_c3_valid.wait();
                    mmad_mx(l0c3, l0a_d0_fp4, l0b_w1_fp4_0, 128, 128, 256, true);
                    ev_l0ah0_valid.set();
                }
                ev_l0b0_valid.set();
                ev_l0b3_ready.wait();
                mmad_mx(l0c2, l0a_x0_hi_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                ev_c2_ready.set();
                if (vm1_pos_b_23) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_fp4, l0b_w1_fp4_1, 128, 128, 256, false);
                    ev_c3_ready.set();
                    ev_l0ah1_valid.set();
                }
                ev_l0b3_valid.set();
                ev_c2_ready.wait();
                const auto slot_689 = ub_cv_u.slot[1];
                const auto view_822 = ub_cv_u.slot[1].as<half>();
                l0c_to_ub(view_822, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                ev_c2_valid.set();
                if (vm1_pos_b_23) {
                    ev_c3_ready.wait();
                    const auto slot_690 = ub_cv_u.slot[1];
                    const auto view_823 = ub_cv_u.slot[1].as<half>();
                    l0c_to_ub(view_823, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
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
        const auto slot_719 = sh_l1_a0.slot[0];
        const auto slot_720 = sh_l1_as0.slot[0];
        const auto slot_721 = sh_l1_a0.slot[1];
        const auto slot_722 = sh_l1_as0.slot[1];
        const auto slot_723 = sh_l1_a1.slot[0];
        const auto slot_724 = sh_l1_as1.slot[0];
        const auto slot_725 = sh_l1_a1.slot[1];
        const auto slot_726 = sh_l1_as1.slot[1];
        const bool cmp_285 = vm0_l < 128;
        if (cmp_285) {
            set_constant_to_l1(slot_719, (uint8_t)((uint8_t)(0)), 1024);
            set_constant_to_l1(slot_720, (uint8_t)((uint8_t)(0)), 64);
            set_constant_to_l1(slot_721, (uint8_t)((uint8_t)(0)), 1024);
            set_constant_to_l1(slot_722, (uint8_t)((uint8_t)(0)), 64);
            PipeBarrier<PIPE_MTE2>();
        }
        const auto view_933 = h_ws[(h_row_base_l * 256)];
        gm_to_l1_nd2nz(slot_719, view_933, vm0_l, 256, 128, 256);
        const auto view_934 = h_scale_ws[(h_row_base_l * 16)];
        gm_to_l1_mx_scale_nd2nz(slot_720, view_934, vm0_l, 16, 16);
        const int32_t add_658 = h_row_base_l + 256;
        const auto view_935 = h_ws[(add_658 * 256)];
        gm_to_l1_nd2nz(slot_721, view_935, vm0_l, 256, 128, 256);
        const auto view_936 = h_scale_ws[(add_658 * 16)];
        gm_to_l1_mx_scale_nd2nz(slot_722, view_936, vm0_l, 16, 16);
        const bool cmp_286 = vm1_l > 0;
        if (cmp_286) {
            if (vm1_l < 128) {
                set_constant_to_l1(slot_723, (uint8_t)((uint8_t)(0)), 1024);
                set_constant_to_l1(slot_724, (uint8_t)((uint8_t)(0)), 64);
                set_constant_to_l1(slot_725, (uint8_t)((uint8_t)(0)), 1024);
                set_constant_to_l1(slot_726, (uint8_t)((uint8_t)(0)), 64);
                PipeBarrier<PIPE_MTE2>();
            }
            const int32_t add_665 = h_row_base_l + 128;
            const auto view_937 = h_ws[(add_665 * 256)];
            gm_to_l1_nd2nz(slot_723, view_937, vm1_l, 256, 128, 256);
            const auto view_938 = h_scale_ws[(add_665 * 16)];
            gm_to_l1_mx_scale_nd2nz(slot_724, view_938, vm1_l, 16, 16);
            const int32_t add_675 = add_658 + 128;
            const auto view_939 = h_ws[(add_675 * 256)];
            gm_to_l1_nd2nz(slot_725, view_939, vm1_l, 256, 128, 256);
            const auto view_940 = h_scale_ws[(add_675 * 16)];
            gm_to_l1_mx_scale_nd2nz(slot_726, view_940, vm1_l, 16, 16);
        }
        CUBE_READY<PIPE_MTE2>(2);
        WAIT_VEC<PIPE_S>(2);
        const auto slot_727 = sh_l1_w0.slot[0];
        const auto slot_728 = sh_l1_ws0.slot[0];
        const auto slot_729 = sh_l1_w0.slot[1];
        const auto slot_730 = sh_l1_ws0.slot[1];
        const auto slot_731 = sh_l1_w1.slot[0];
        const auto slot_732 = sh_l1_ws1.slot[0];
        const auto slot_733 = sh_l1_w1.slot[1];
        const auto slot_734 = sh_l1_ws1.slot[1];
        if (cmp_285) {
            set_constant_to_l1(slot_727, (uint8_t)((uint8_t)(0)), 1024);
            set_constant_to_l1(slot_728, (uint8_t)((uint8_t)(0)), 64);
            set_constant_to_l1(slot_729, (uint8_t)((uint8_t)(0)), 1024);
            set_constant_to_l1(slot_730, (uint8_t)((uint8_t)(0)), 64);
            PipeBarrier<PIPE_MTE2>();
        }
        const int32_t add_684 = h_row_base_l + 512;
        const auto view_941 = h_ws[(add_684 * 256)];
        gm_to_l1_nd2nz(slot_727, view_941, vm0_l, 256, 128, 256);
        const auto view_942 = h_scale_ws[(add_684 * 16)];
        gm_to_l1_mx_scale_nd2nz(slot_728, view_942, vm0_l, 16, 16);
        const int32_t add_690 = h_row_base_l + 768;
        const auto view_943 = h_ws[(add_690 * 256)];
        gm_to_l1_nd2nz(slot_729, view_943, vm0_l, 256, 128, 256);
        const auto view_944 = h_scale_ws[(add_690 * 16)];
        gm_to_l1_mx_scale_nd2nz(slot_730, view_944, vm0_l, 16, 16);
        if (cmp_286) {
            if (vm1_l < 128) {
                set_constant_to_l1(slot_731, (uint8_t)((uint8_t)(0)), 1024);
                set_constant_to_l1(slot_732, (uint8_t)((uint8_t)(0)), 64);
                set_constant_to_l1(slot_733, (uint8_t)((uint8_t)(0)), 1024);
                set_constant_to_l1(slot_734, (uint8_t)((uint8_t)(0)), 64);
                PipeBarrier<PIPE_MTE2>();
            }
            const int32_t add_697 = add_684 + 128;
            const auto view_945 = h_ws[(add_697 * 256)];
            gm_to_l1_nd2nz(slot_731, view_945, vm1_l, 256, 128, 256);
            const auto view_946 = h_scale_ws[(add_697 * 16)];
            gm_to_l1_mx_scale_nd2nz(slot_732, view_946, vm1_l, 16, 16);
            const int32_t add_707 = add_690 + 128;
            const auto view_947 = h_ws[(add_707 * 256)];
            gm_to_l1_nd2nz(slot_733, view_947, vm1_l, 256, 128, 256);
            const auto view_948 = h_scale_ws[(add_707 * 16)];
            gm_to_l1_mx_scale_nd2nz(slot_734, view_948, vm1_l, 16, 16);
        }
        CUBE_READY<PIPE_MTE2>(2);
        ev_hl1_ready.set();
        ev_hl1_ready.wait();
        if (cmp_286) {
            set_fixpipe_spr<float, float>(true, false, 0.0f, 0, false, false);
            for (int32_t col_pass = 0; col_pass < 4; col_pass += 1) {
                const int32_t col_cur = col_pass * 128;
                const auto slot_735 = l1_w2.slot[0];
                const auto slot_736 = l1_w2s.slot[0];
                ev_w2_valid.wait();
                const auto view_949 = w_down_q[((flat_e_l * 524288) + (col_cur * 1024))];
                gm_to_l1_nd2nz(slot_735, view_949, 128, 256, 128, 1024);
                const auto view_950 = w_down_s[((flat_e_l * 32768) + (col_cur * 64))];
                gm_to_l1_mx_scale_nd2nz(slot_736, view_950, 128, 16, 64);
                ev_w2_ready.set();
                ev_c0_valid.wait();
                ev_c1_valid.wait();
                const auto slot_737 = sh_l1_as0.slot[0];
                const auto slot_738 = sh_l1_as1.slot[0];
                const auto slot_739 = l1_w2.slot[0];
                const auto slot_740 = l1_w2s.slot[0];
                ev_w2_ready.wait();
                ev_l0b1_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_740, 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_740[128], 128, 512, 128, 256);
                ev_w2_valid.set();
                ev_l0b2_ready.set();
                ev_w2_valid.wait();
                const auto view_951 = w_down_q[(((flat_e_l * 524288) + (col_cur * 1024)) + 256)];
                gm_to_l1_nd2nz(slot_739, view_951, 128, 256, 128, 1024);
                const auto view_952 = w_down_s[(((flat_e_l * 32768) + (col_cur * 64)) + 16)];
                gm_to_l1_mx_scale_nd2nz(slot_740, view_952, 128, 16, 64);
                ev_w2_ready.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_0, slot_737, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b1_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, true);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_lo_0, slot_738, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, true);
                ev_l0ah0_valid.set();
                ev_l0b1_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_0, slot_737[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b2_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_hi_0, slot_738[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0b2_valid.set();
                const auto slot_741 = sh_l1_as0.slot[1];
                const auto slot_742 = sh_l1_as1.slot[1];
                const auto slot_743 = l1_w2.slot[0];
                const auto slot_744 = l1_w2s.slot[0];
                ev_w2_ready.wait();
                ev_l0b1_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_744, 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_744[128], 128, 512, 128, 256);
                ev_w2_valid.set();
                ev_l0b2_ready.set();
                ev_w2_valid.wait();
                const auto view_953 = w_down_q[(((flat_e_l * 524288) + (col_cur * 1024)) + 512)];
                gm_to_l1_nd2nz(slot_743, view_953, 128, 256, 128, 1024);
                const auto view_954 = w_down_s[(((flat_e_l * 32768) + (col_cur * 64)) + 32)];
                gm_to_l1_mx_scale_nd2nz(slot_744, view_954, 128, 16, 64);
                ev_w2_ready.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_1, slot_741, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b1_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_lo_1, slot_742, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0b1_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_1, slot_741[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b2_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_hi_1, slot_742[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0b2_valid.set();
                const auto slot_745 = sh_l1_ws0.slot[0];
                const auto slot_746 = sh_l1_ws1.slot[0];
                const auto slot_747 = l1_w2.slot[0];
                const auto slot_748 = l1_w2s.slot[0];
                ev_w2_ready.wait();
                ev_l0b1_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_748, 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_748[128], 128, 512, 128, 256);
                ev_w2_valid.set();
                ev_l0b2_ready.set();
                ev_w2_valid.wait();
                const auto view_955 = w_down_q[(((flat_e_l * 524288) + (col_cur * 1024)) + 768)];
                gm_to_l1_nd2nz(slot_747, view_955, 128, 256, 128, 1024);
                const auto view_956 = w_down_s[(((flat_e_l * 32768) + (col_cur * 64)) + 48)];
                gm_to_l1_mx_scale_nd2nz(slot_748, view_956, 128, 16, 64);
                ev_w2_ready.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_2, slot_745, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b1_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_lo_2, slot_746, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0b1_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_2, slot_745[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b2_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_hi_2, slot_746[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0b2_valid.set();
                const auto slot_749 = sh_l1_ws0.slot[1];
                const auto slot_750 = sh_l1_ws1.slot[1];
                const auto slot_752 = l1_w2s.slot[0];
                ev_w2_ready.wait();
                ev_l0b1_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_752, 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_0, slot_752[128], 128, 512, 128, 256);
                ev_w2_valid.set();
                ev_l0b2_ready.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_3, slot_749, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b1_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_lo_3, slot_750, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_0, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0b1_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_3, slot_749[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b2_ready.wait();
                mmad_mx(l0c0, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h1_hi_3, slot_750[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0ah0_ready.wait();
                mmad_mx(l0c1, l0a_d0_fp4, l0b_w2_fp4_1, 128, 128, 256, false);
                ev_l0ah0_valid.set();
                ev_l0b2_valid.set();
                ev_c0_ready.set();
                ev_c1_ready.set();
                ev_c0_ready.wait();
                const auto view_957 = sorted_output[((m0_l_64 * 512) + col_cur)];
                l0c_to_gm_nz2nd(view_957, l0c0, vm0_l, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                ev_c0_valid.set();
                ev_c1_ready.wait();
                const auto view_958 = sorted_output[((m1_l_64 * 512) + col_cur)];
                l0c_to_gm_nz2nd(view_958, l0c1, vm1_l, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                ev_c1_valid.set();
            }
            ev_hl1_valid.set();
        } else {
            set_fixpipe_spr<float, float>(true, false, 0.0f, 0, false, false);
            for (int32_t col_pair = 0; col_pair < 2; col_pair += 1) {
                const int32_t col_b = col_pair * 256;
                ev_c0_valid.wait();
                ev_c1_valid.wait();
                const auto slot_753 = sh_l1_as0.slot[0];
                ev_w2_valid.wait();
                const auto slot_754 = l1_w2.slot[0];
                const int32_t add_728 = col_b + 128;
                const auto view_959 = w_down_q[((flat_e_l * 524288) + (col_b * 1024))];
                gm_to_l1_nd2nz(slot_754, view_959, 128, 256, 128, 1024);
                const auto slot_755 = l1_w2s.slot[0];
                const auto view_960 = w_down_s[((flat_e_l * 32768) + (col_b * 64))];
                gm_to_l1_mx_scale_nd2nz(slot_755, view_960, 128, 16, 64);
                const auto slot_756 = l1_w2.slot[1];
                const auto view_961 = w_down_q[((flat_e_l * 524288) + (add_728 * 1024))];
                gm_to_l1_nd2nz(slot_756, view_961, 128, 256, 128, 1024);
                const auto slot_757 = l1_w2s.slot[1];
                const auto view_962 = w_down_s[((flat_e_l * 32768) + (add_728 * 64))];
                gm_to_l1_mx_scale_nd2nz(slot_757, view_962, 128, 16, 64);
                ev_w2_ready.set();
                ev_w2_ready.wait();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_0, slot_753, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0b1_valid.wait();
                const auto slot_758 = l1_w2s.slot[0];
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_758, 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                const auto slot_759 = l1_w2s.slot[1];
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_759, 128, 512, 128, 256);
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
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_0, slot_753[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0b1_valid.wait();
                const auto slot_760 = l1_w2s.slot[0];
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_760[128], 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                const auto slot_761 = l1_w2s.slot[1];
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_761[128], 128, 512, 128, 256);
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
                const auto slot_762 = sh_l1_as0.slot[1];
                ev_w2_valid.wait();
                const auto slot_763 = l1_w2.slot[0];
                const auto view_963 = w_down_q[(((flat_e_l * 524288) + (col_b * 1024)) + 256)];
                gm_to_l1_nd2nz(slot_763, view_963, 128, 256, 128, 1024);
                const auto slot_764 = l1_w2s.slot[0];
                const auto view_964 = w_down_s[(((flat_e_l * 32768) + (col_b * 64)) + 16)];
                gm_to_l1_mx_scale_nd2nz(slot_764, view_964, 128, 16, 64);
                const auto slot_765 = l1_w2.slot[1];
                const auto view_965 = w_down_q[(((flat_e_l * 524288) + (add_728 * 1024)) + 256)];
                gm_to_l1_nd2nz(slot_765, view_965, 128, 256, 128, 1024);
                const auto slot_766 = l1_w2s.slot[1];
                const auto view_966 = w_down_s[(((flat_e_l * 32768) + (add_728 * 64)) + 16)];
                gm_to_l1_mx_scale_nd2nz(slot_766, view_966, 128, 16, 64);
                ev_w2_ready.set();
                ev_w2_ready.wait();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_1, slot_762, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0b1_valid.wait();
                const auto slot_767 = l1_w2s.slot[0];
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_767, 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                const auto slot_768 = l1_w2s.slot[1];
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_768, 128, 512, 128, 256);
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
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_1, slot_762[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0b1_valid.wait();
                const auto slot_769 = l1_w2s.slot[0];
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_769[128], 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                const auto slot_770 = l1_w2s.slot[1];
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_770[128], 128, 512, 128, 256);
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
                const auto slot_771 = sh_l1_ws0.slot[0];
                ev_w2_valid.wait();
                const auto slot_772 = l1_w2.slot[0];
                const auto view_967 = w_down_q[(((flat_e_l * 524288) + (col_b * 1024)) + 512)];
                gm_to_l1_nd2nz(slot_772, view_967, 128, 256, 128, 1024);
                const auto slot_773 = l1_w2s.slot[0];
                const auto view_968 = w_down_s[(((flat_e_l * 32768) + (col_b * 64)) + 32)];
                gm_to_l1_mx_scale_nd2nz(slot_773, view_968, 128, 16, 64);
                const auto slot_774 = l1_w2.slot[1];
                const auto view_969 = w_down_q[(((flat_e_l * 524288) + (add_728 * 1024)) + 512)];
                gm_to_l1_nd2nz(slot_774, view_969, 128, 256, 128, 1024);
                const auto slot_775 = l1_w2s.slot[1];
                const auto view_970 = w_down_s[(((flat_e_l * 32768) + (add_728 * 64)) + 32)];
                gm_to_l1_mx_scale_nd2nz(slot_775, view_970, 128, 16, 64);
                ev_w2_ready.set();
                ev_w2_ready.wait();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_2, slot_771, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0b1_valid.wait();
                const auto slot_776 = l1_w2s.slot[0];
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_776, 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                const auto slot_777 = l1_w2s.slot[1];
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_777, 128, 512, 128, 256);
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
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_2, slot_771[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0b1_valid.wait();
                const auto slot_778 = l1_w2s.slot[0];
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_778[128], 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                const auto slot_779 = l1_w2s.slot[1];
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_779[128], 128, 512, 128, 256);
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
                const auto slot_780 = sh_l1_ws0.slot[1];
                ev_w2_valid.wait();
                const auto slot_781 = l1_w2.slot[0];
                const auto view_971 = w_down_q[(((flat_e_l * 524288) + (col_b * 1024)) + 768)];
                gm_to_l1_nd2nz(slot_781, view_971, 128, 256, 128, 1024);
                const auto slot_782 = l1_w2s.slot[0];
                const auto view_972 = w_down_s[(((flat_e_l * 32768) + (col_b * 64)) + 48)];
                gm_to_l1_mx_scale_nd2nz(slot_782, view_972, 128, 16, 64);
                const auto slot_783 = l1_w2.slot[1];
                const auto view_973 = w_down_q[(((flat_e_l * 524288) + (add_728 * 1024)) + 768)];
                gm_to_l1_nd2nz(slot_783, view_973, 128, 256, 128, 1024);
                const auto slot_784 = l1_w2s.slot[1];
                const auto view_974 = w_down_s[(((flat_e_l * 32768) + (add_728 * 64)) + 48)];
                gm_to_l1_mx_scale_nd2nz(slot_784, view_974, 128, 16, 64);
                ev_w2_ready.set();
                ev_w2_ready.wait();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_lo_3, slot_780, 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0b1_valid.wait();
                const auto slot_785 = l1_w2s.slot[0];
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_lo_0, slot_785, 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                const auto slot_786 = l1_w2s.slot[1];
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_lo_1, slot_786, 128, 512, 128, 256);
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
                l1_to_l0_mx<false>(l0a_d0_fp4, h0_hi_3, slot_780[128], 128, 512, 128, 256);
                ev_l0ah0_ready.set();
                ev_l0b1_valid.wait();
                const auto slot_787 = l1_w2s.slot[0];
                l1_to_l0_mx<false>(l0b_w2_fp4_0, l1_w2_hi_0, slot_787[128], 128, 512, 128, 256);
                ev_l0b1_ready.set();
                ev_l0b2_valid.wait();
                const auto slot_788 = l1_w2s.slot[1];
                l1_to_l0_mx<false>(l0b_w2_fp4_1, l1_w2_hi_1, slot_788[128], 128, 512, 128, 256);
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
                const int64_t add_752 = m0_l_64 + vm0_l;
                const auto view_975 = sorted_output[((m0_l_64 * 512) + col_b)];
                l0c_to_gm_nz2nd(view_975, l0c0, vm0_l, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                ev_c0_valid.set();
                ev_c1_ready.wait();
                const auto view_976 = sorted_output[((m0_l_64 * 512) + add_728)];
                l0c_to_gm_nz2nd(view_976, l0c1, vm0_l, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                ev_c1_valid.set();
            }
            ev_hl1_valid.set();
        }
    }
    CUBE_READY<PIPE_FIX>(3);
    if (my_sh_tiles > 0) {
        PipeBarrier<PIPE_ALL>();
        const bool cmp_293 = has_mod != 0;
        int32_t n_fc2_halves_2_state = 0;
        if (cmp_293) {
            n_fc2_halves_2_state = 2;
        } else {
            n_fc2_halves_2_state = 1;
        }
        const int32_t n_fc2_halves_2 = (int32_t)(n_fc2_halves_2_state);
        int32_t hw2_2b_10_state = 0;
        set_fixpipe_spr<float, float>(true, false, 0.0f, 0, false, false);
        for (int32_t w_sh_2 = 0; w_sh_2 < n_sh_waves; w_sh_2 += 1) {
            const int32_t hw2_2b_carry = (int32_t)(hw2_2b_10_state);
            const int32_t m0_idx_18 = w_sh_2 * 2;
            const int32_t m1_idx_14 = m0_idx_18 + 1;
            const int32_t sub_518 = (G - 1) - gid;
            const int32_t sh_tid_13 = sub_518 + (m0_idx_18 * G);
            const bool cmp_294 = sh_tid_13 < t0_sh;
            int32_t mod_id_69_state = 0;
            int32_t row_start_69_state = 0;
            int32_t vm_70_state = 0;
            if (cmp_294) {
                const int32_t row_start_65 = sh_tid_13 * 128;
                const int32_t vm_66 = Min(128, M0 - row_start_65);
                mod_id_69_state = 0;
                row_start_69_state = row_start_65;
                vm_70_state = vm_66;
            } else {
                const bool cmp_295 = sh_tid_13 < (t0_sh + t1_sh);
                int32_t mod_id_68_state = 0;
                int32_t row_start_68_state = 0;
                int32_t vm_69_state = 0;
                if (cmp_295) {
                    const int32_t local_t_26 = sh_tid_13 - t0_sh;
                    const int32_t row_start_66 = M0 + (local_t_26 * 128);
                    const int32_t vm_67 = Min(128, (M0 + M1) - row_start_66);
                    mod_id_68_state = 1;
                    row_start_68_state = row_start_66;
                    vm_69_state = vm_67;
                } else {
                    const int32_t local_t_27 = (sh_tid_13 - t0_sh) - t1_sh;
                    const int32_t add_759 = M0 + M1;
                    const int32_t row_start_67 = add_759 + (local_t_27 * 128);
                    const int32_t vm_68 = Min(128, (add_759 + M2) - row_start_67);
                    mod_id_68_state = 2;
                    row_start_68_state = row_start_67;
                    vm_69_state = vm_68;
                }
                const int32_t mod_id_68 = (int32_t)(mod_id_68_state);
                const int32_t row_start_68 = (int32_t)(row_start_68_state);
                const int32_t vm_69 = (int32_t)(vm_69_state);
                mod_id_69_state = mod_id_68;
                row_start_69_state = row_start_68;
                vm_70_state = vm_69;
            }
            const int32_t mod_id_69 = (int32_t)(mod_id_69_state);
            const int32_t row_start_69 = (int32_t)(row_start_69_state);
            const int32_t vm_70 = (int32_t)(vm_70_state);
            const bool cmp_296 = m1_idx_14 < my_sh_tiles;
            int32_t can_pair_17_state = 0;
            int32_t row_start1_3_state = 0;
            int32_t vm_sh1_5_state = 0;
            if (cmp_296) {
                const int32_t sh_tid_14 = sub_518 + (m1_idx_14 * G);
                const bool cmp_297 = sh_tid_14 < t0_sh;
                int32_t mod_id_74_state = 0;
                int32_t row_start_74_state = 0;
                int32_t vm_75_state = 0;
                if (cmp_297) {
                    const int32_t row_start_70 = sh_tid_14 * 128;
                    const int32_t vm_71 = Min(128, M0 - row_start_70);
                    mod_id_74_state = 0;
                    row_start_74_state = row_start_70;
                    vm_75_state = vm_71;
                } else {
                    const bool cmp_298 = sh_tid_14 < (t0_sh + t1_sh);
                    int32_t mod_id_73_state = 0;
                    int32_t row_start_73_state = 0;
                    int32_t vm_74_state = 0;
                    if (cmp_298) {
                        const int32_t local_t_28 = sh_tid_14 - t0_sh;
                        const int32_t row_start_71 = M0 + (local_t_28 * 128);
                        const int32_t vm_72 = Min(128, (M0 + M1) - row_start_71);
                        mod_id_73_state = 1;
                        row_start_73_state = row_start_71;
                        vm_74_state = vm_72;
                    } else {
                        const int32_t local_t_29 = (sh_tid_14 - t0_sh) - t1_sh;
                        const int32_t add_764 = M0 + M1;
                        const int32_t row_start_72 = add_764 + (local_t_29 * 128);
                        const int32_t vm_73 = Min(128, (add_764 + M2) - row_start_72);
                        mod_id_73_state = 2;
                        row_start_73_state = row_start_72;
                        vm_74_state = vm_73;
                    }
                    const int32_t mod_id_73 = (int32_t)(mod_id_73_state);
                    const int32_t row_start_73 = (int32_t)(row_start_73_state);
                    const int32_t vm_74 = (int32_t)(vm_74_state);
                    mod_id_74_state = mod_id_73;
                    row_start_74_state = row_start_73;
                    vm_75_state = vm_74;
                }
                const int32_t mod_id_74 = (int32_t)(mod_id_74_state);
                const int32_t row_start_74 = (int32_t)(row_start_74_state);
                const int32_t vm_75 = (int32_t)(vm_75_state);
                const bool cmp_299 = has_mod == 0;
                int32_t can_pair_16_state = 0;
                if (cmp_299) {
                    can_pair_16_state = 1;
                } else {
                    const bool cmp_300 = mod_id_69 == mod_id_74;
                    int32_t can_pair_15_state = 0;
                    if (cmp_300) {
                        can_pair_15_state = 1;
                    } else {
                        can_pair_15_state = 0;
                    }
                    can_pair_16_state = (int32_t)(can_pair_15_state);
                }
                can_pair_17_state = (int32_t)(can_pair_16_state);
                row_start1_3_state = row_start_74;
                vm_sh1_5_state = vm_75;
            } else {
                can_pair_17_state = 0;
                row_start1_3_state = 0;
                vm_sh1_5_state = 0;
            }
            const int32_t can_pair_17 = (int32_t)(can_pair_17_state);
            const int32_t row_start1_3 = (int32_t)(row_start1_3_state);
            const int32_t vm_sh1_5 = (int32_t)(vm_sh1_5_state);
            const bool cmp_301 = can_pair_17 != 0;
            int32_t hw2_2b_9_state = 0;
            if (cmp_301) {
                const int32_t mul_235 = gid * M_max;
                const int32_t h_base0_1 = (mul_235 + m0_idx_18) * n_sh_h_chunks;
                const int32_t h_base1_1 = (mul_235 + m1_idx_14) * n_sh_h_chunks;
                ev_x_valid.wait();
                const bool cmp_302 = vm_70 < 128;
                if (cmp_302) {
                    set_constant_to_l1(l1_x0, (uint8_t)((uint8_t)(0)), 1024);
                    if (has_mod != 0) {
                        const auto slot_789 = l1_w2.slot[0];
                        set_constant_to_l1(slot_789, (uint8_t)((uint8_t)(0)), 1024);
                    }
                }
                const bool cmp_304 = vm_sh1_5 < 128;
                if (cmp_304) {
                    set_constant_to_l1(l1_x1, (uint8_t)((uint8_t)(0)), 1024);
                    if (has_mod != 0) {
                        const auto slot_790 = l1_w2.slot[1];
                        set_constant_to_l1(slot_790, (uint8_t)((uint8_t)(0)), 1024);
                    }
                }
                bool choice_3_state = false;
                if (cmp_302) {
                    choice_3_state = true;
                } else {
                    choice_3_state = cmp_304;
                }
                const bool choice_3 = (bool)(choice_3_state);
                if (choice_3) {
                    PipeBarrier<PIPE_MTE2>();
                }
                for (int32_t kp_sc = 0; kp_sc < 8; kp_sc += 1) {
                    const int32_t c_sc = kp_sc * 32;
                    const auto view_977 = l1_x0[(((c_sc / 32) * 4096) + (c_sc % 32))];
                    const auto view_978 = sh_scale_ws[((h_base0_1 + kp_sc) * 1024)];
                    gm_to_l1_mx_scale_nd2nz(view_977, view_978, vm_70, 8, 8);
                    const auto view_979 = l1_x1[(((c_sc / 32) * 4096) + (c_sc % 32))];
                    const auto view_980 = sh_scale_ws[((h_base1_1 + kp_sc) * 1024)];
                    gm_to_l1_mx_scale_nd2nz(view_979, view_980, vm_sh1_5, 8, 8);
                }
                if (has_mod != 0) {
                    for (int32_t kp_sc_1 = 0; kp_sc_1 < 8; kp_sc_1 += 1) {
                        const int32_t c_sc_1 = kp_sc_1 * 32;
                        const auto slot_791 = l1_w2.slot[0];
                        const auto view_981 = l1_w2.slot[0][(((c_sc_1 / 32) * 4096) + (c_sc_1 % 32))];
                        const auto view_982 = sh_scale_ws[(((h_base0_1 + 8) + kp_sc_1) * 1024)];
                        gm_to_l1_mx_scale_nd2nz(view_981, view_982, vm_70, 8, 8);
                        const auto slot_792 = l1_w2.slot[1];
                        const auto view_983 = l1_w2.slot[1][(((c_sc_1 / 32) * 4096) + (c_sc_1 % 32))];
                        const auto view_984 = sh_scale_ws[(((h_base1_1 + 8) + kp_sc_1) * 1024)];
                        gm_to_l1_mx_scale_nd2nz(view_983, view_984, vm_sh1_5, 8, 8);
                    }
                }
                ev_x_ready.set();
                ev_x_ready.wait();
                ev_w1_g_valid.wait();
                const auto slot_793 = l1_w1.slot[0];
                const auto view_985 = l1_w1.slot[0];
                const auto slot_794 = l1_w1.slot[0];
                const auto view_986 = l1_w1.slot[0][8192];
                const auto view_987 = w_sh_fc2_s;
                gm_to_l1_mx_scale_nd2nz(view_985, view_987, 128, 64, 64);
                const auto view_988 = w_sh_fc2_s[8192];
                gm_to_l1_mx_scale_nd2nz(view_986, view_988, 128, 64, 64);
                ev_w1_g_ready.set();
                ev_w1_g_ready.wait();
                ev_w1_g_valid.set();
                ev_hw2_valid.wait();
                const bool cmp_309 = vm_70 < 128;
                if (cmp_309) {
                    const auto slot_795 = sh_l1_a0.get(hw2_2b_carry);
                    set_constant_to_l1(slot_795, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const auto slot_796 = sh_l1_a0.get(hw2_2b_carry);
                const auto view_989 = sh_h_ws[(h_base0_1 * 32768)];
                gm_to_l1_nd2nz(slot_796, view_989, vm_70, 256, 128, 256);
                const bool cmp_310 = vm_sh1_5 < 128;
                if (cmp_310) {
                    const auto slot_797 = sh_l1_a1.get(hw2_2b_carry);
                    set_constant_to_l1(slot_797, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const auto slot_798 = sh_l1_a1.get(hw2_2b_carry);
                const auto view_990 = sh_h_ws[(h_base1_1 * 32768)];
                gm_to_l1_nd2nz(slot_798, view_990, vm_sh1_5, 256, 128, 256);
                const auto slot_799 = sh_l1_w0.get(hw2_2b_carry);
                const auto slot_800 = sh_l1_w1.get(hw2_2b_carry);
                const auto view_991 = w_sh_fc2_q;
                gm_to_l1_nd2nz(slot_799, view_991, 128, 256, 128, 2048);
                const auto view_992 = w_sh_fc2_q[262144];
                gm_to_l1_nd2nz(slot_800, view_992, 128, 256, 128, 2048);
                ev_hw2_ready.set();
                const auto slot_801 = sh_l1_a0.get(hw2_2b_carry);
                const auto slot_802 = sh_l1_w0.get(hw2_2b_carry);
                const auto slot_803 = l1_w1.slot[0];
                const auto slot_804 = sh_l1_w1.get(hw2_2b_carry);
                const auto slot_805 = l1_w1.slot[0];
                const auto l0a0_5 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                const auto slot_806 = l0b_w1_raw.slot[0];
                const auto l0b0_5 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                const auto slot_807 = l0b_w2_raw.slot[0];
                const auto l0b1_5 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                ev_hw2_ready.wait();
                ev_l0b0_valid.wait();
                const auto view_993 = sh_l1_w0.get(hw2_2b_carry);
                const auto view_994 = sh_l1_w0.get(hw2_2b_carry).as<fp8_e4m3fn_t>();
                l1_to_l0_mx<false>(l0b0_5, view_994, slot_803, 128, 2048, 128, 128);
                ev_l0b0_ready.set();
                ev_l0b1_valid.wait();
                const auto view_995 = sh_l1_w1.get(hw2_2b_carry);
                const auto view_996 = sh_l1_w1.get(hw2_2b_carry).as<fp8_e4m3fn_t>();
                l1_to_l0_mx<false>(l0b1_5, view_996, slot_805[8192], 128, 2048, 128, 128);
                ev_l0b1_ready.set();
                ev_l0ah0_valid.wait();
                const auto view_997 = sh_l1_a0.get(hw2_2b_carry);
                const auto view_998 = sh_l1_a0.get(hw2_2b_carry).as<fp8_e4m3fn_t>();
                l1_to_l0_mx<false>(l0a0_5, view_998, l1_x0, 128, 256, 128, 128);
                ev_l0ah0_ready.set();
                const int32_t add_779 = hw2_2b_carry + 1;
                const int32_t h_slot0_1 = h_base0_1 + 1;
                const int32_t h_slot1_1 = h_base1_1 + 1;
                ev_hw2_valid.wait();
                if (cmp_309) {
                    const auto slot_808 = sh_l1_a0.get(add_779);
                    set_constant_to_l1(slot_808, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const auto slot_809 = sh_l1_a0.get(add_779);
                const auto view_999 = sh_h_ws[(h_slot0_1 * 32768)];
                gm_to_l1_nd2nz(slot_809, view_999, vm_70, 256, 128, 256);
                if (cmp_310) {
                    const auto slot_810 = sh_l1_a1.get(add_779);
                    set_constant_to_l1(slot_810, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const auto slot_811 = sh_l1_a1.get(add_779);
                const auto view_1000 = sh_h_ws[(h_slot1_1 * 32768)];
                gm_to_l1_nd2nz(slot_811, view_1000, vm_sh1_5, 256, 128, 256);
                const auto slot_812 = sh_l1_w0.get(add_779);
                const auto slot_813 = sh_l1_w1.get(add_779);
                const auto view_1001 = w_sh_fc2_q[256];
                gm_to_l1_nd2nz(slot_812, view_1001, 128, 256, 128, 2048);
                const auto view_1002 = w_sh_fc2_q[262400];
                gm_to_l1_nd2nz(slot_813, view_1002, 128, 256, 128, 2048);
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
                    const bool cmp_313 = has_mod != 0;
                    int32_t fc2_step_1_state = 0;
                    int32_t hw2_2b_1_state = 0;
                    if (cmp_313) {
                        const auto slot_814 = l1_w2.slot[0];
                        ev_w1_g_valid.wait();
                        const int32_t add_780 = fc2_step_carry + 1;
                        const auto slot_815 = l1_w1.get(add_780);
                        const auto view_1003 = l1_w1.get(add_780);
                        const auto slot_816 = l1_w1.get(add_780);
                        const auto view_1004 = l1_w1.get(add_780)[8192];
                        const auto view_1005 = w_mod_fc2_s[((mod_id_69 * 393216) + (col0 * 64))];
                        gm_to_l1_mx_scale_nd2nz(view_1003, view_1005, 128, 64, 64);
                        const auto view_1006 = w_mod_fc2_s[((mod_id_69 * 393216) + (col1 * 64))];
                        gm_to_l1_mx_scale_nd2nz(view_1004, view_1006, 128, 64, 64);
                        int32_t hw2_1_state = hw2_2b_carry_1;
                        for (int32_t kp_loc = 0; kp_loc < 7; kp_loc += 1) {
                            const int32_t hw2_carry = (int32_t)(hw2_1_state);
                            const bool cmp_314 = kp_loc == 0;
                            int32_t is_first_2b_2_state = 0;
                            if (cmp_314) {
                                is_first_2b_2_state = 1;
                            } else {
                                is_first_2b_2_state = 0;
                            }
                            const int32_t is_first_2b_2 = (int32_t)(is_first_2b_2_state);
                            const auto slot_817 = sh_l1_a0.get(hw2_carry);
                            const auto slot_818 = sh_l1_a1.get(hw2_carry);
                            const auto slot_819 = sh_l1_w0.get(hw2_carry);
                            const auto slot_820 = l1_w1.get(fc2_step_carry);
                            const auto slot_821 = sh_l1_w1.get(hw2_carry);
                            const auto slot_822 = l1_w1.get(fc2_step_carry);
                            const int32_t add_784 = hw2_carry + 1;
                            const auto slot_823 = sh_l1_a0.get(add_784);
                            const auto slot_824 = sh_l1_w0.get(add_784);
                            const auto slot_825 = l1_w1.get(fc2_step_carry);
                            const auto slot_826 = sh_l1_w1.get(add_784);
                            const auto slot_827 = l1_w1.get(fc2_step_carry);
                            const int32_t mul_237 = kp_loc * 4096;
                            const int32_t mul_238 = mul_237 + 4096;
                            const int32_t mul_239 = kp_loc * 128;
                            const int32_t mul_240 = mul_239 + 128;
                            const auto l0a0_6 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const auto l0a1_4 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const auto slot_828 = l0b_w1_raw.slot[0];
                            const auto l0b0_6 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_829 = l0b_w2_raw.slot[0];
                            const auto l0b1_6 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_830 = l0b_w2_raw.slot[1];
                            const auto l0b2_4 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            const bool cmp_315 = is_first_2b_2 != 0;
                            if (cmp_315) {
                                mmad_mx(l0c0, l0a0_6, l0b0_6, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c0, l0a0_6, l0b0_6, 128, 128, 128, false);
                            }
                            ev_l0ah1_valid.wait();
                            const auto view_1007 = sh_l1_a1.get(hw2_carry);
                            const auto view_1008 = sh_l1_a1.get(hw2_carry).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a1_4, view_1008, l1_x1[mul_237], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            if (cmp_315) {
                                mmad_mx(l0c2, l0a1_4, l0b0_6, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c2, l0a1_4, l0b0_6, 128, 128, 128, false);
                            }
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const auto view_1009 = sh_l1_w0.get(hw2_carry)[16384];
                            const auto view_1010 = sh_l1_w0.get(hw2_carry).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_4, view_1010, slot_820[(mul_239 + 64)], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            if (cmp_315) {
                                mmad_mx(l0c1, l0a0_6, l0b1_6, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c1, l0a0_6, l0b1_6, 128, 128, 128, false);
                            }
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_1011 = sh_l1_w1.get(hw2_carry)[16384];
                            const auto view_1012 = sh_l1_w1.get(hw2_carry).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_6, view_1012, slot_822[(mul_239 + 8256)], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            if (cmp_315) {
                                mmad_mx(l0c3, l0a1_4, l0b1_6, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c3, l0a1_4, l0b1_6, 128, 128, 128, false);
                            }
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const auto view_1013 = sh_l1_a0.get(hw2_carry)[16384];
                            const auto view_1014 = sh_l1_a0.get(hw2_carry).as<fp8_e4m3fn_t>()[16384];
                            const int32_t add_792 = mul_237 + 64;
                            l1_to_l0_mx<false>(l0a0_6, view_1014, l1_x0[add_792], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_6, l0b0_6, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const auto view_1015 = sh_l1_a1.get(hw2_carry)[16384];
                            const auto view_1016 = sh_l1_a1.get(hw2_carry).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_4, view_1016, l1_x1[add_792], 128, 256, 128, 128);
                            ev_hw2_valid.set();
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a1_4, l0b0_6, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_hw2_ready.wait();
                            ev_l0b1_valid.wait();
                            const auto view_1017 = sh_l1_w1.get(add_784);
                            const auto view_1018 = sh_l1_w1.get(add_784).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b1_6, view_1018, slot_827[(mul_239 + 8320)], 128, 2048, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c0, l0a0_6, l0b2_4, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_1019 = sh_l1_w0.get(add_784);
                            const auto view_1020 = sh_l1_w0.get(add_784).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_6, view_1020, slot_825[mul_240], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c2, l0a1_4, l0b2_4, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b2_valid.set();
                            ev_l0ah0_valid.wait();
                            const auto view_1021 = sh_l1_a0.get(add_784);
                            const auto view_1022 = sh_l1_a0.get(add_784).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a0_6, view_1022, l1_x0[mul_238], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            const bool cmp_319 = kp_loc < 6;
                            bool do_load_2b_state = false;
                            if (cmp_319) {
                                do_load_2b_state = cmp_319;
                            } else {
                                do_load_2b_state = true;
                            }
                            const bool do_load_2b = (bool)(do_load_2b_state);
                            const int32_t ld_kp = kp_loc + 2;
                            const bool cmp_320 = kp_loc >= 6;
                            int32_t ld_kp_1_state = 0;
                            if (cmp_320) {
                                ld_kp_1_state = 8;
                            } else {
                                ld_kp_1_state = ld_kp;
                            }
                            const int32_t ld_kp_1 = (int32_t)(ld_kp_1_state);
                            if (do_load_2b) {
                                const int32_t add_796 = add_784 + 1;
                                const int32_t h_slot0_2 = h_base0_1 + ld_kp_1;
                                const int32_t h_slot1_2 = h_base1_1 + ld_kp_1;
                                ev_hw2_valid.wait();
                                if (vm_70 < 128) {
                                    const auto slot_831 = sh_l1_a0.get(add_796);
                                    set_constant_to_l1(slot_831, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const auto slot_832 = sh_l1_a0.get(add_796);
                                const auto view_1023 = sh_h_ws[(h_slot0_2 * 32768)];
                                gm_to_l1_nd2nz(slot_832, view_1023, vm_70, 256, 128, 256);
                                if (vm_sh1_5 < 128) {
                                    const auto slot_833 = sh_l1_a1.get(add_796);
                                    set_constant_to_l1(slot_833, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const auto slot_834 = sh_l1_a1.get(add_796);
                                const auto view_1024 = sh_h_ws[(h_slot1_2 * 32768)];
                                gm_to_l1_nd2nz(slot_834, view_1024, vm_sh1_5, 256, 128, 256);
                                const auto slot_835 = sh_l1_w0.get(add_796);
                                const auto slot_836 = sh_l1_w1.get(add_796);
                                if (ld_kp_1 < 8) {
                                    const int32_t k_off_2 = ld_kp_1 * 256;
                                    const auto view_1025 = w_sh_fc2_q[((col0 * 2048) + k_off_2)];
                                    gm_to_l1_nd2nz(slot_835, view_1025, 128, 256, 128, 2048);
                                    const auto view_1026 = w_sh_fc2_q[((col1 * 2048) + k_off_2)];
                                    gm_to_l1_nd2nz(slot_836, view_1026, 128, 256, 128, 2048);
                                } else {
                                    const int32_t sub_539 = ld_kp_1 + -8;
                                    const int32_t k_off_3 = sub_539 * 256;
                                    const auto view_1027 =
                                        w_mod_fc2_q[(((mod_id_69 * 12582912) + (col0 * 2048)) + k_off_3)];
                                    gm_to_l1_nd2nz(slot_835, view_1027, 128, 256, 128, 2048);
                                    const auto view_1028 =
                                        w_mod_fc2_q[(((mod_id_69 * 12582912) + (col1 * 2048)) + k_off_3)];
                                    gm_to_l1_nd2nz(slot_836, view_1028, 128, 256, 128, 2048);
                                }
                                ev_hw2_ready.set();
                            } else {
                                ev_hw2_valid.wait();
                                ev_hw2_ready.set();
                            }
                            hw2_1_state = add_784;
                        }
                        const int32_t hw2_1 = (int32_t)(hw2_1_state);
                        const auto slot_837 = sh_l1_a0.get(hw2_1);
                        const auto slot_838 = sh_l1_a1.get(hw2_1);
                        const auto slot_839 = sh_l1_w0.get(hw2_1);
                        const auto slot_840 = l1_w1.get(fc2_step_carry);
                        const auto slot_841 = sh_l1_w1.get(hw2_1);
                        const auto slot_842 = l1_w1.get(fc2_step_carry);
                        const int32_t add_805 = hw2_1 + 1;
                        const auto slot_843 = sh_l1_a0.get(add_805);
                        const auto slot_844 = sh_l1_w0.get(add_805);
                        const int32_t add_807 = fc2_step_carry + 1;
                        const auto slot_845 = l1_w1.get(add_807);
                        const auto slot_846 = sh_l1_w1.get(add_805);
                        const auto slot_847 = l1_w1.get(add_807);
                        const auto l0a0_7 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                        const auto l0a1_5 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                        const auto slot_848 = l0b_w1_raw.slot[0];
                        const auto l0b0_7 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                        const auto slot_849 = l0b_w2_raw.slot[0];
                        const auto l0b1_7 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                        const auto slot_850 = l0b_w2_raw.slot[1];
                        const auto l0b2_5 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                        ev_l0ah0_ready.wait();
                        ev_l0b0_ready.wait();
                        mmad_mx(l0c0, l0a0_7, l0b0_7, 128, 128, 128, false);
                        ev_l0ah1_valid.wait();
                        const auto view_1029 = sh_l1_a1.get(hw2_1);
                        const auto view_1030 = sh_l1_a1.get(hw2_1).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0a1_5, view_1030, l1_x1[28672], 128, 256, 128, 128);
                        ev_l0ah1_ready.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c2, l0a1_5, l0b0_7, 128, 128, 128, false);
                        ev_l0b0_valid.set();
                        ev_l0b2_valid.wait();
                        const auto view_1031 = sh_l1_w0.get(hw2_1)[16384];
                        const auto view_1032 = sh_l1_w0.get(hw2_1).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0b2_5, view_1032, slot_840[960], 128, 2048, 128, 128);
                        ev_l0b2_ready.set();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c1, l0a0_7, l0b1_7, 128, 128, 128, false);
                        ev_l0ah0_valid.set();
                        ev_l0b0_valid.wait();
                        const auto view_1033 = sh_l1_w1.get(hw2_1)[16384];
                        const auto view_1034 = sh_l1_w1.get(hw2_1).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0b0_7, view_1034, slot_842[9152], 128, 2048, 128, 128);
                        ev_l0b0_ready.set();
                        mmad_mx(l0c3, l0a1_5, l0b1_7, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                        ev_l0b1_valid.set();
                        ev_l0ah0_valid.wait();
                        const auto view_1035 = sh_l1_a0.get(hw2_1)[16384];
                        const auto view_1036 = sh_l1_a0.get(hw2_1).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0a0_7, view_1036, l1_x0[28736], 128, 256, 128, 128);
                        ev_l0ah0_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b0_ready.wait();
                        mmad_mx(l0c1, l0a0_7, l0b0_7, 128, 128, 128, false);
                        ev_l0ah1_valid.wait();
                        const auto view_1037 = sh_l1_a1.get(hw2_1)[16384];
                        const auto view_1038 = sh_l1_a1.get(hw2_1).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0a1_5, view_1038, l1_x1[28736], 128, 256, 128, 128);
                        ev_hw2_valid.set();
                        ev_l0ah1_ready.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a1_5, l0b0_7, 128, 128, 128, false);
                        ev_l0b0_valid.set();
                        ev_hw2_ready.wait();
                        ev_l0b1_valid.wait();
                        const auto view_1039 = sh_l1_w1.get(add_805);
                        const auto view_1040 = sh_l1_w1.get(add_805).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b1_7, view_1040, slot_847[8192], 128, 2048, 128, 128);
                        ev_l0b1_ready.set();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c0, l0a0_7, l0b2_5, 128, 128, 128, false);
                        ev_l0ah0_valid.set();
                        ev_l0b0_valid.wait();
                        const auto view_1041 = sh_l1_w0.get(add_805);
                        const auto view_1042 = sh_l1_w0.get(add_805).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b0_7, view_1042, slot_845, 128, 2048, 128, 128);
                        ev_l0b0_ready.set();
                        mmad_mx(l0c2, l0a1_5, l0b2_5, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                        ev_l0b2_valid.set();
                        ev_l0ah0_valid.wait();
                        const auto view_1043 = sh_l1_a0.get(add_805);
                        const auto view_1044 = sh_l1_a0.get(add_805).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0a0_7, view_1044, slot_814, 128, 256, 128, 128);
                        ev_l0ah0_ready.set();
                        ev_w1_g_valid.set();
                        const int32_t add_810 = add_805 + 1;
                        const int32_t h_slot0_3 = h_base0_1 + 9;
                        const int32_t h_slot1_3 = h_base1_1 + 9;
                        ev_hw2_valid.wait();
                        if (vm_70 < 128) {
                            const auto slot_851 = sh_l1_a0.get(add_810);
                            set_constant_to_l1(slot_851, (uint8_t)((uint8_t)(0)), 1024);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const auto slot_852 = sh_l1_a0.get(add_810);
                        const auto view_1045 = sh_h_ws[(h_slot0_3 * 32768)];
                        gm_to_l1_nd2nz(slot_852, view_1045, vm_70, 256, 128, 256);
                        if (vm_sh1_5 < 128) {
                            const auto slot_853 = sh_l1_a1.get(add_810);
                            set_constant_to_l1(slot_853, (uint8_t)((uint8_t)(0)), 1024);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const auto slot_854 = sh_l1_a1.get(add_810);
                        const auto view_1046 = sh_h_ws[(h_slot1_3 * 32768)];
                        gm_to_l1_nd2nz(slot_854, view_1046, vm_sh1_5, 256, 128, 256);
                        const auto slot_855 = sh_l1_w0.get(add_810);
                        const auto slot_856 = sh_l1_w1.get(add_810);
                        const auto view_1047 = w_mod_fc2_q[(((mod_id_69 * 12582912) + (col0 * 2048)) + 256)];
                        gm_to_l1_nd2nz(slot_855, view_1047, 128, 256, 128, 2048);
                        const auto view_1048 = w_mod_fc2_q[(((mod_id_69 * 12582912) + (col1 * 2048)) + 256)];
                        gm_to_l1_nd2nz(slot_856, view_1048, 128, 256, 128, 2048);
                        ev_hw2_ready.set();
                        const int32_t add_814 = np_idx + 1;
                        const bool has_nxt_np = add_814 < 24;
                        const int32_t nxt_c0 = add_814 * 256;
                        const auto slot_857 = l1_w2.slot[0];
                        const auto slot_858 = l1_w2.slot[1];
                        const int32_t add_816 = nxt_c0 + 128;
                        ev_w1_g_valid.wait();
                        if (has_nxt_np) {
                            const int32_t add_817 = fc2_step_carry + 2;
                            const auto slot_859 = l1_w1.get(add_817);
                            const auto view_1049 = l1_w1.get(add_817);
                            const auto slot_860 = l1_w1.get(add_817);
                            const auto view_1050 = l1_w1.get(add_817)[8192];
                            const auto view_1051 = w_sh_fc2_s[(nxt_c0 * 64)];
                            gm_to_l1_mx_scale_nd2nz(view_1049, view_1051, 128, 64, 64);
                            const auto view_1052 = w_sh_fc2_s[(add_816 * 64)];
                            gm_to_l1_mx_scale_nd2nz(view_1050, view_1052, 128, 64, 64);
                        }
                        int32_t hw2_4_state = add_805;
                        for (int32_t kp_loc_1 = 0; kp_loc_1 < 7; kp_loc_1 += 1) {
                            const int32_t hw2_carry_1 = (int32_t)(hw2_4_state);
                            const auto slot_861 = sh_l1_a0.get(hw2_carry_1);
                            const auto slot_862 = sh_l1_a1.get(hw2_carry_1);
                            const auto slot_863 = sh_l1_w0.get(hw2_carry_1);
                            const auto slot_864 = l1_w1.get(add_807);
                            const auto slot_865 = sh_l1_w1.get(hw2_carry_1);
                            const auto slot_866 = l1_w1.get(add_807);
                            const int32_t add_821 = hw2_carry_1 + 1;
                            const auto slot_867 = sh_l1_a0.get(add_821);
                            const auto slot_868 = sh_l1_w0.get(add_821);
                            const auto slot_869 = l1_w1.get(add_807);
                            const auto slot_870 = sh_l1_w1.get(add_821);
                            const auto slot_871 = l1_w1.get(add_807);
                            const int32_t mul_241 = kp_loc_1 * 4096;
                            const int32_t mul_242 = mul_241 + 4096;
                            const int32_t mul_243 = kp_loc_1 * 128;
                            const int32_t mul_244 = mul_243 + 128;
                            const auto l0a0_8 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const auto l0a1_6 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const auto slot_872 = l0b_w1_raw.slot[0];
                            const auto l0b0_8 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_873 = l0b_w2_raw.slot[0];
                            const auto l0b1_8 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_874 = l0b_w2_raw.slot[1];
                            const auto l0b2_6 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c0, l0a0_8, l0b0_8, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const auto view_1053 = sh_l1_a1.get(hw2_carry_1);
                            const auto view_1054 = sh_l1_a1.get(hw2_carry_1).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a1_6, view_1054, slot_858[mul_241], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c2, l0a1_6, l0b0_8, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const auto view_1055 = sh_l1_w0.get(hw2_carry_1)[16384];
                            const auto view_1056 = sh_l1_w0.get(hw2_carry_1).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_6, view_1056, slot_864[(mul_243 + 64)], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c1, l0a0_8, l0b1_8, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_1057 = sh_l1_w1.get(hw2_carry_1)[16384];
                            const auto view_1058 = sh_l1_w1.get(hw2_carry_1).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_8, view_1058, slot_866[(mul_243 + 8256)], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c3, l0a1_6, l0b1_8, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const auto view_1059 = sh_l1_a0.get(hw2_carry_1)[16384];
                            const auto view_1060 = sh_l1_a0.get(hw2_carry_1).as<fp8_e4m3fn_t>()[16384];
                            const int32_t add_829 = mul_241 + 64;
                            l1_to_l0_mx<false>(l0a0_8, view_1060, slot_857[add_829], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_8, l0b0_8, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const auto view_1061 = sh_l1_a1.get(hw2_carry_1)[16384];
                            const auto view_1062 = sh_l1_a1.get(hw2_carry_1).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_6, view_1062, slot_858[add_829], 128, 256, 128, 128);
                            ev_hw2_valid.set();
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a1_6, l0b0_8, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_hw2_ready.wait();
                            ev_l0b1_valid.wait();
                            const auto view_1063 = sh_l1_w1.get(add_821);
                            const auto view_1064 = sh_l1_w1.get(add_821).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b1_8, view_1064, slot_871[(mul_243 + 8320)], 128, 2048, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c0, l0a0_8, l0b2_6, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_1065 = sh_l1_w0.get(add_821);
                            const auto view_1066 = sh_l1_w0.get(add_821).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_8, view_1066, slot_869[mul_244], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c2, l0a1_6, l0b2_6, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b2_valid.set();
                            ev_l0ah0_valid.wait();
                            const auto view_1067 = sh_l1_a0.get(add_821);
                            const auto view_1068 = sh_l1_a0.get(add_821).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a0_8, view_1068, slot_857[mul_242], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            const bool cmp_330 = kp_loc_1 < 6;
                            bool do_load_2b_1_state = false;
                            if (cmp_330) {
                                do_load_2b_1_state = cmp_330;
                            } else {
                                do_load_2b_1_state = has_nxt_np;
                            }
                            const bool do_load_2b_1 = (bool)(do_load_2b_1_state);
                            const int32_t ld_kp_2 = kp_loc_1 + 10;
                            const bool cmp_331 = kp_loc_1 >= 6;
                            int32_t ld_col0_state = 0;
                            int32_t ld_col1_state = 0;
                            int32_t ld_kp_3_state = 0;
                            if (cmp_331) {
                                ld_col0_state = nxt_c0;
                                ld_col1_state = add_816;
                                ld_kp_3_state = 0;
                            } else {
                                ld_col0_state = col0;
                                ld_col1_state = col1;
                                ld_kp_3_state = ld_kp_2;
                            }
                            const int32_t ld_col0 = (int32_t)(ld_col0_state);
                            const int32_t ld_col1 = (int32_t)(ld_col1_state);
                            const int32_t ld_kp_3 = (int32_t)(ld_kp_3_state);
                            if (do_load_2b_1) {
                                const int32_t add_833 = add_821 + 1;
                                const int32_t h_slot0_4 = h_base0_1 + ld_kp_3;
                                const int32_t h_slot1_4 = h_base1_1 + ld_kp_3;
                                ev_hw2_valid.wait();
                                if (vm_70 < 128) {
                                    const auto slot_875 = sh_l1_a0.get(add_833);
                                    set_constant_to_l1(slot_875, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const auto slot_876 = sh_l1_a0.get(add_833);
                                const auto view_1069 = sh_h_ws[(h_slot0_4 * 32768)];
                                gm_to_l1_nd2nz(slot_876, view_1069, vm_70, 256, 128, 256);
                                if (vm_sh1_5 < 128) {
                                    const auto slot_877 = sh_l1_a1.get(add_833);
                                    set_constant_to_l1(slot_877, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const auto slot_878 = sh_l1_a1.get(add_833);
                                const auto view_1070 = sh_h_ws[(h_slot1_4 * 32768)];
                                gm_to_l1_nd2nz(slot_878, view_1070, vm_sh1_5, 256, 128, 256);
                                const auto slot_879 = sh_l1_w0.get(add_833);
                                const auto slot_880 = sh_l1_w1.get(add_833);
                                if (ld_kp_3 < 8) {
                                    const int32_t k_off_4 = ld_kp_3 * 256;
                                    const auto view_1071 = w_sh_fc2_q[((ld_col0 * 2048) + k_off_4)];
                                    gm_to_l1_nd2nz(slot_879, view_1071, 128, 256, 128, 2048);
                                    const auto view_1072 = w_sh_fc2_q[((ld_col1 * 2048) + k_off_4)];
                                    gm_to_l1_nd2nz(slot_880, view_1072, 128, 256, 128, 2048);
                                } else {
                                    const int32_t sub_552 = ld_kp_3 + -8;
                                    const int32_t k_off_5 = sub_552 * 256;
                                    const auto view_1073 =
                                        w_mod_fc2_q[(((mod_id_69 * 12582912) + (ld_col0 * 2048)) + k_off_5)];
                                    gm_to_l1_nd2nz(slot_879, view_1073, 128, 256, 128, 2048);
                                    const auto view_1074 =
                                        w_mod_fc2_q[(((mod_id_69 * 12582912) + (ld_col1 * 2048)) + k_off_5)];
                                    gm_to_l1_nd2nz(slot_880, view_1074, 128, 256, 128, 2048);
                                }
                                ev_hw2_ready.set();
                            } else {
                                ev_hw2_valid.wait();
                                ev_hw2_ready.set();
                            }
                            hw2_4_state = add_821;
                        }
                        const int32_t hw2_4 = (int32_t)(hw2_4_state);
                        int32_t hw2_7_state = 0;
                        if (has_nxt_np) {
                            const auto slot_881 = sh_l1_a0.get(hw2_4);
                            const auto slot_882 = sh_l1_a1.get(hw2_4);
                            const auto slot_883 = sh_l1_w0.get(hw2_4);
                            const auto slot_884 = l1_w1.get(add_807);
                            const auto slot_885 = sh_l1_w1.get(hw2_4);
                            const auto slot_886 = l1_w1.get(add_807);
                            const int32_t add_842 = hw2_4 + 1;
                            const auto slot_887 = sh_l1_a0.get(add_842);
                            const auto slot_888 = sh_l1_w0.get(add_842);
                            const int32_t add_844 = fc2_step_carry + 2;
                            const auto slot_889 = l1_w1.get(add_844);
                            const auto slot_890 = sh_l1_w1.get(add_842);
                            const auto slot_891 = l1_w1.get(add_844);
                            const auto l0a0_9 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const auto l0a1_7 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const auto slot_892 = l0b_w1_raw.slot[0];
                            const auto l0b0_9 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_893 = l0b_w2_raw.slot[0];
                            const auto l0b1_9 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_894 = l0b_w2_raw.slot[1];
                            const auto l0b2_7 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c0, l0a0_9, l0b0_9, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const auto view_1075 = sh_l1_a1.get(hw2_4);
                            const auto view_1076 = sh_l1_a1.get(hw2_4).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a1_7, view_1076, slot_858[28672], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c2, l0a1_7, l0b0_9, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const auto view_1077 = sh_l1_w0.get(hw2_4)[16384];
                            const auto view_1078 = sh_l1_w0.get(hw2_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_7, view_1078, slot_884[960], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c1, l0a0_9, l0b1_9, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_1079 = sh_l1_w1.get(hw2_4)[16384];
                            const auto view_1080 = sh_l1_w1.get(hw2_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_9, view_1080, slot_886[9152], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c3, l0a1_7, l0b1_9, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const auto view_1081 = sh_l1_a0.get(hw2_4)[16384];
                            const auto view_1082 = sh_l1_a0.get(hw2_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a0_9, view_1082, slot_857[28736], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_9, l0b0_9, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const auto view_1083 = sh_l1_a1.get(hw2_4)[16384];
                            const auto view_1084 = sh_l1_a1.get(hw2_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_7, view_1084, slot_858[28736], 128, 256, 128, 128);
                            ev_hw2_valid.set();
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a1_7, l0b0_9, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_hw2_ready.wait();
                            ev_l0b1_valid.wait();
                            const auto view_1085 = sh_l1_w1.get(add_842);
                            const auto view_1086 = sh_l1_w1.get(add_842).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b1_9, view_1086, slot_891[8192], 128, 2048, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c0, l0a0_9, l0b2_7, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_1087 = sh_l1_w0.get(add_842);
                            const auto view_1088 = sh_l1_w0.get(add_842).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_9, view_1088, slot_889, 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c2, l0a1_7, l0b2_7, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b2_valid.set();
                            ev_l0ah0_valid.wait();
                            const auto view_1089 = sh_l1_a0.get(add_842);
                            const auto view_1090 = sh_l1_a0.get(add_842).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a0_9, view_1090, l1_x0, 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_w1_g_valid.set();
                            const int32_t add_847 = add_842 + 1;
                            const int32_t h_slot0_5 = h_base0_1 + 1;
                            const int32_t h_slot1_5 = h_base1_1 + 1;
                            ev_hw2_valid.wait();
                            if (vm_70 < 128) {
                                const auto slot_895 = sh_l1_a0.get(add_847);
                                set_constant_to_l1(slot_895, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const auto slot_896 = sh_l1_a0.get(add_847);
                            const auto view_1091 = sh_h_ws[(h_slot0_5 * 32768)];
                            gm_to_l1_nd2nz(slot_896, view_1091, vm_70, 256, 128, 256);
                            if (vm_sh1_5 < 128) {
                                const auto slot_897 = sh_l1_a1.get(add_847);
                                set_constant_to_l1(slot_897, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const auto slot_898 = sh_l1_a1.get(add_847);
                            const auto view_1092 = sh_h_ws[(h_slot1_5 * 32768)];
                            gm_to_l1_nd2nz(slot_898, view_1092, vm_sh1_5, 256, 128, 256);
                            const auto slot_899 = sh_l1_w0.get(add_847);
                            const auto slot_900 = sh_l1_w1.get(add_847);
                            const auto view_1093 = w_sh_fc2_q[((nxt_c0 * 2048) + 256)];
                            gm_to_l1_nd2nz(slot_899, view_1093, 128, 256, 128, 2048);
                            const auto view_1094 = w_sh_fc2_q[((add_816 * 2048) + 256)];
                            gm_to_l1_nd2nz(slot_900, view_1094, 128, 256, 128, 2048);
                            ev_hw2_ready.set();
                            hw2_7_state = add_842;
                        } else {
                            const auto slot_901 = sh_l1_a0.get(hw2_4);
                            const auto slot_902 = sh_l1_a1.get(hw2_4);
                            const auto slot_903 = sh_l1_w0.get(hw2_4);
                            const auto slot_904 = l1_w1.get(add_807);
                            const auto slot_905 = sh_l1_w1.get(hw2_4);
                            const auto slot_906 = l1_w1.get(add_807);
                            const auto l0a0_10 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const auto l0a1_8 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const auto slot_912 = l0b_w1_raw.slot[0];
                            const auto l0b0_10 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_913 = l0b_w2_raw.slot[0];
                            const auto l0b1_10 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_914 = l0b_w2_raw.slot[1];
                            const auto l0b2_8 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c0, l0a0_10, l0b0_10, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const auto view_1095 = sh_l1_a1.get(hw2_4);
                            const auto view_1096 = sh_l1_a1.get(hw2_4).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a1_8, view_1096, slot_858[28672], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c2, l0a1_8, l0b0_10, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const auto view_1097 = sh_l1_w0.get(hw2_4)[16384];
                            const auto view_1098 = sh_l1_w0.get(hw2_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_8, view_1098, slot_904[960], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c1, l0a0_10, l0b1_10, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_1099 = sh_l1_w1.get(hw2_4)[16384];
                            const auto view_1100 = sh_l1_w1.get(hw2_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_10, view_1100, slot_906[9152], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c3, l0a1_8, l0b1_10, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const auto view_1101 = sh_l1_a0.get(hw2_4)[16384];
                            const auto view_1102 = sh_l1_a0.get(hw2_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a0_10, view_1102, slot_857[28736], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_10, l0b0_10, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const auto view_1103 = sh_l1_a1.get(hw2_4)[16384];
                            const auto view_1104 = sh_l1_a1.get(hw2_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_8, view_1104, slot_858[28736], 128, 256, 128, 128);
                            ev_hw2_valid.set();
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a1_8, l0b0_10, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c0, l0a0_10, l0b2_8, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            mmad_mx(l0c2, l0a1_8, l0b2_8, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b2_valid.set();
                            ev_w1_g_valid.set();
                            const int32_t hw2_6 = hw2_4 + 1;
                            ev_hw2_ready.wait();
                            ev_hw2_valid.wait();
                            ev_hw2_ready.set();
                            ev_l0b1_valid.wait();
                            ev_l0b1_ready.set();
                            ev_l0b0_valid.wait();
                            ev_l0b0_ready.set();
                            ev_l0ah0_valid.wait();
                            ev_l0ah0_ready.set();
                            hw2_7_state = hw2_6;
                        }
                        const int32_t hw2_7 = (int32_t)(hw2_7_state);
                        fc2_step_1_state = fc2_step_carry + 2;
                        hw2_2b_1_state = hw2_7;
                    } else {
                        const bool has_nxt_np_1 = (np_idx + 1) < 24;
                        const int32_t nxt_c0_1 = col0 + 256;
                        const int32_t add_853 = col0 + 384;
                        ev_w1_g_valid.wait();
                        if (has_nxt_np_1) {
                            const int32_t add_854 = fc2_step_carry + 1;
                            const auto slot_915 = l1_w1.get(add_854);
                            const auto view_1105 = l1_w1.get(add_854);
                            const auto slot_916 = l1_w1.get(add_854);
                            const auto view_1106 = l1_w1.get(add_854)[8192];
                            const auto view_1107 = w_sh_fc2_s[(nxt_c0_1 * 64)];
                            gm_to_l1_mx_scale_nd2nz(view_1105, view_1107, 128, 64, 64);
                            const auto view_1108 = w_sh_fc2_s[(add_853 * 64)];
                            gm_to_l1_mx_scale_nd2nz(view_1106, view_1108, 128, 64, 64);
                        }
                        int32_t hw2_9_state = hw2_2b_carry_1;
                        for (int32_t kp_loc_2 = 0; kp_loc_2 < 7; kp_loc_2 += 1) {
                            const int32_t hw2_carry_2 = (int32_t)(hw2_9_state);
                            const bool cmp_337 = kp_loc_2 == 0;
                            int32_t is_first_2b_6_state = 0;
                            if (cmp_337) {
                                is_first_2b_6_state = 1;
                            } else {
                                is_first_2b_6_state = 0;
                            }
                            const int32_t is_first_2b_6 = (int32_t)(is_first_2b_6_state);
                            const auto slot_917 = sh_l1_a0.get(hw2_carry_2);
                            const auto slot_918 = sh_l1_a1.get(hw2_carry_2);
                            const auto slot_919 = sh_l1_w0.get(hw2_carry_2);
                            const auto slot_920 = l1_w1.get(fc2_step_carry);
                            const auto slot_921 = sh_l1_w1.get(hw2_carry_2);
                            const auto slot_922 = l1_w1.get(fc2_step_carry);
                            const int32_t add_858 = hw2_carry_2 + 1;
                            const auto slot_923 = sh_l1_a0.get(add_858);
                            const auto slot_924 = sh_l1_w0.get(add_858);
                            const auto slot_925 = l1_w1.get(fc2_step_carry);
                            const auto slot_926 = sh_l1_w1.get(add_858);
                            const auto slot_927 = l1_w1.get(fc2_step_carry);
                            const int32_t mul_245 = kp_loc_2 * 4096;
                            const int32_t mul_246 = mul_245 + 4096;
                            const int32_t mul_247 = kp_loc_2 * 128;
                            const int32_t mul_248 = mul_247 + 128;
                            const auto l0a0_11 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const auto l0a1_9 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const auto slot_928 = l0b_w1_raw.slot[0];
                            const auto l0b0_11 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_929 = l0b_w2_raw.slot[0];
                            const auto l0b1_11 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_930 = l0b_w2_raw.slot[1];
                            const auto l0b2_9 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            const bool cmp_338 = is_first_2b_6 != 0;
                            if (cmp_338) {
                                mmad_mx(l0c0, l0a0_11, l0b0_11, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c0, l0a0_11, l0b0_11, 128, 128, 128, false);
                            }
                            ev_l0ah1_valid.wait();
                            const auto view_1109 = sh_l1_a1.get(hw2_carry_2);
                            const auto view_1110 = sh_l1_a1.get(hw2_carry_2).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a1_9, view_1110, l1_x1[mul_245], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            if (cmp_338) {
                                mmad_mx(l0c2, l0a1_9, l0b0_11, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c2, l0a1_9, l0b0_11, 128, 128, 128, false);
                            }
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const auto view_1111 = sh_l1_w0.get(hw2_carry_2)[16384];
                            const auto view_1112 = sh_l1_w0.get(hw2_carry_2).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_9, view_1112, slot_920[(mul_247 + 64)], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            if (cmp_338) {
                                mmad_mx(l0c1, l0a0_11, l0b1_11, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c1, l0a0_11, l0b1_11, 128, 128, 128, false);
                            }
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_1113 = sh_l1_w1.get(hw2_carry_2)[16384];
                            const auto view_1114 = sh_l1_w1.get(hw2_carry_2).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_11, view_1114, slot_922[(mul_247 + 8256)], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            if (cmp_338) {
                                mmad_mx(l0c3, l0a1_9, l0b1_11, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c3, l0a1_9, l0b1_11, 128, 128, 128, false);
                            }
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const auto view_1115 = sh_l1_a0.get(hw2_carry_2)[16384];
                            const auto view_1116 = sh_l1_a0.get(hw2_carry_2).as<fp8_e4m3fn_t>()[16384];
                            const int32_t add_866 = mul_245 + 64;
                            l1_to_l0_mx<false>(l0a0_11, view_1116, l1_x0[add_866], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_11, l0b0_11, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const auto view_1117 = sh_l1_a1.get(hw2_carry_2)[16384];
                            const auto view_1118 = sh_l1_a1.get(hw2_carry_2).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_9, view_1118, l1_x1[add_866], 128, 256, 128, 128);
                            ev_hw2_valid.set();
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a1_9, l0b0_11, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_hw2_ready.wait();
                            ev_l0b1_valid.wait();
                            const auto view_1119 = sh_l1_w1.get(add_858);
                            const auto view_1120 = sh_l1_w1.get(add_858).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b1_11, view_1120, slot_927[(mul_247 + 8320)], 128, 2048, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c0, l0a0_11, l0b2_9, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_1121 = sh_l1_w0.get(add_858);
                            const auto view_1122 = sh_l1_w0.get(add_858).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_11, view_1122, slot_925[mul_248], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c2, l0a1_9, l0b2_9, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b2_valid.set();
                            ev_l0ah0_valid.wait();
                            const auto view_1123 = sh_l1_a0.get(add_858);
                            const auto view_1124 = sh_l1_a0.get(add_858).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a0_11, view_1124, l1_x0[mul_246], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            const bool cmp_342 = kp_loc_2 < 6;
                            bool do_load_2b_2_state = false;
                            if (cmp_342) {
                                do_load_2b_2_state = cmp_342;
                            } else {
                                do_load_2b_2_state = has_nxt_np_1;
                            }
                            const bool do_load_2b_2 = (bool)(do_load_2b_2_state);
                            const int32_t ld_kp_4 = kp_loc_2 + 2;
                            const bool cmp_343 = kp_loc_2 >= 6;
                            int32_t ld_col0_1_state = 0;
                            int32_t ld_col1_1_state = 0;
                            int32_t ld_kp_5_state = 0;
                            if (cmp_343) {
                                ld_col0_1_state = nxt_c0_1;
                                ld_col1_1_state = add_853;
                                ld_kp_5_state = 0;
                            } else {
                                ld_col0_1_state = col0;
                                ld_col1_1_state = col1;
                                ld_kp_5_state = ld_kp_4;
                            }
                            const int32_t ld_col0_1 = (int32_t)(ld_col0_1_state);
                            const int32_t ld_col1_1 = (int32_t)(ld_col1_1_state);
                            const int32_t ld_kp_5 = (int32_t)(ld_kp_5_state);
                            if (do_load_2b_2) {
                                const int32_t add_870 = add_858 + 1;
                                const int32_t h_slot0_6 = h_base0_1 + ld_kp_5;
                                const int32_t h_slot1_6 = h_base1_1 + ld_kp_5;
                                ev_hw2_valid.wait();
                                if (vm_70 < 128) {
                                    const auto slot_931 = sh_l1_a0.get(add_870);
                                    set_constant_to_l1(slot_931, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const auto slot_932 = sh_l1_a0.get(add_870);
                                const auto view_1125 = sh_h_ws[(h_slot0_6 * 32768)];
                                gm_to_l1_nd2nz(slot_932, view_1125, vm_70, 256, 128, 256);
                                if (vm_sh1_5 < 128) {
                                    const auto slot_933 = sh_l1_a1.get(add_870);
                                    set_constant_to_l1(slot_933, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const auto slot_934 = sh_l1_a1.get(add_870);
                                const auto view_1126 = sh_h_ws[(h_slot1_6 * 32768)];
                                gm_to_l1_nd2nz(slot_934, view_1126, vm_sh1_5, 256, 128, 256);
                                const auto slot_935 = sh_l1_w0.get(add_870);
                                const auto slot_936 = sh_l1_w1.get(add_870);
                                if (ld_kp_5 < 8) {
                                    const int32_t k_off_6 = ld_kp_5 * 256;
                                    const auto view_1127 = w_sh_fc2_q[((ld_col0_1 * 2048) + k_off_6)];
                                    gm_to_l1_nd2nz(slot_935, view_1127, 128, 256, 128, 2048);
                                    const auto view_1128 = w_sh_fc2_q[((ld_col1_1 * 2048) + k_off_6)];
                                    gm_to_l1_nd2nz(slot_936, view_1128, 128, 256, 128, 2048);
                                } else {
                                    const int32_t sub_565 = ld_kp_5 + -8;
                                    const int32_t k_off_7 = sub_565 * 256;
                                    const auto view_1129 =
                                        w_mod_fc2_q[(((mod_id_69 * 12582912) + (ld_col0_1 * 2048)) + k_off_7)];
                                    gm_to_l1_nd2nz(slot_935, view_1129, 128, 256, 128, 2048);
                                    const auto view_1130 =
                                        w_mod_fc2_q[(((mod_id_69 * 12582912) + (ld_col1_1 * 2048)) + k_off_7)];
                                    gm_to_l1_nd2nz(slot_936, view_1130, 128, 256, 128, 2048);
                                }
                                ev_hw2_ready.set();
                            } else {
                                ev_hw2_valid.wait();
                                ev_hw2_ready.set();
                            }
                            hw2_9_state = add_858;
                        }
                        const int32_t hw2_9 = (int32_t)(hw2_9_state);
                        int32_t hw2_12_state = 0;
                        if (has_nxt_np_1) {
                            const auto slot_937 = sh_l1_a0.get(hw2_9);
                            const auto slot_938 = sh_l1_a1.get(hw2_9);
                            const auto slot_939 = sh_l1_w0.get(hw2_9);
                            const auto slot_940 = l1_w1.get(fc2_step_carry);
                            const auto slot_941 = sh_l1_w1.get(hw2_9);
                            const auto slot_942 = l1_w1.get(fc2_step_carry);
                            const int32_t add_879 = hw2_9 + 1;
                            const auto slot_943 = sh_l1_a0.get(add_879);
                            const auto slot_944 = sh_l1_w0.get(add_879);
                            const int32_t add_881 = fc2_step_carry + 1;
                            const auto slot_945 = l1_w1.get(add_881);
                            const auto slot_946 = sh_l1_w1.get(add_879);
                            const auto slot_947 = l1_w1.get(add_881);
                            const auto l0a0_12 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const auto l0a1_10 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const auto slot_948 = l0b_w1_raw.slot[0];
                            const auto l0b0_12 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_949 = l0b_w2_raw.slot[0];
                            const auto l0b1_12 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_950 = l0b_w2_raw.slot[1];
                            const auto l0b2_10 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c0, l0a0_12, l0b0_12, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const auto view_1131 = sh_l1_a1.get(hw2_9);
                            const auto view_1132 = sh_l1_a1.get(hw2_9).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a1_10, view_1132, l1_x1[28672], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c2, l0a1_10, l0b0_12, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const auto view_1133 = sh_l1_w0.get(hw2_9)[16384];
                            const auto view_1134 = sh_l1_w0.get(hw2_9).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_10, view_1134, slot_940[960], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c1, l0a0_12, l0b1_12, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_1135 = sh_l1_w1.get(hw2_9)[16384];
                            const auto view_1136 = sh_l1_w1.get(hw2_9).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_12, view_1136, slot_942[9152], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c3, l0a1_10, l0b1_12, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const auto view_1137 = sh_l1_a0.get(hw2_9)[16384];
                            const auto view_1138 = sh_l1_a0.get(hw2_9).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a0_12, view_1138, l1_x0[28736], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_12, l0b0_12, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const auto view_1139 = sh_l1_a1.get(hw2_9)[16384];
                            const auto view_1140 = sh_l1_a1.get(hw2_9).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_10, view_1140, l1_x1[28736], 128, 256, 128, 128);
                            ev_hw2_valid.set();
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a1_10, l0b0_12, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_hw2_ready.wait();
                            ev_l0b1_valid.wait();
                            const auto view_1141 = sh_l1_w1.get(add_879);
                            const auto view_1142 = sh_l1_w1.get(add_879).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b1_12, view_1142, slot_947[8192], 128, 2048, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c0, l0a0_12, l0b2_10, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_1143 = sh_l1_w0.get(add_879);
                            const auto view_1144 = sh_l1_w0.get(add_879).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_12, view_1144, slot_945, 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c2, l0a1_10, l0b2_10, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b2_valid.set();
                            ev_l0ah0_valid.wait();
                            const auto view_1145 = sh_l1_a0.get(add_879);
                            const auto view_1146 = sh_l1_a0.get(add_879).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a0_12, view_1146, l1_x0, 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_w1_g_valid.set();
                            const int32_t add_884 = add_879 + 1;
                            const int32_t h_slot0_7 = h_base0_1 + 1;
                            const int32_t h_slot1_7 = h_base1_1 + 1;
                            ev_hw2_valid.wait();
                            if (vm_70 < 128) {
                                const auto slot_951 = sh_l1_a0.get(add_884);
                                set_constant_to_l1(slot_951, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const auto slot_952 = sh_l1_a0.get(add_884);
                            const auto view_1147 = sh_h_ws[(h_slot0_7 * 32768)];
                            gm_to_l1_nd2nz(slot_952, view_1147, vm_70, 256, 128, 256);
                            if (vm_sh1_5 < 128) {
                                const auto slot_953 = sh_l1_a1.get(add_884);
                                set_constant_to_l1(slot_953, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const auto slot_954 = sh_l1_a1.get(add_884);
                            const auto view_1148 = sh_h_ws[(h_slot1_7 * 32768)];
                            gm_to_l1_nd2nz(slot_954, view_1148, vm_sh1_5, 256, 128, 256);
                            const auto slot_955 = sh_l1_w0.get(add_884);
                            const auto slot_956 = sh_l1_w1.get(add_884);
                            const auto view_1149 = w_sh_fc2_q[((nxt_c0_1 * 2048) + 256)];
                            gm_to_l1_nd2nz(slot_955, view_1149, 128, 256, 128, 2048);
                            const auto view_1150 = w_sh_fc2_q[((add_853 * 2048) + 256)];
                            gm_to_l1_nd2nz(slot_956, view_1150, 128, 256, 128, 2048);
                            ev_hw2_ready.set();
                            hw2_12_state = add_879;
                        } else {
                            const auto slot_957 = sh_l1_a0.get(hw2_9);
                            const auto slot_958 = sh_l1_a1.get(hw2_9);
                            const auto slot_959 = sh_l1_w0.get(hw2_9);
                            const auto slot_960 = l1_w1.get(fc2_step_carry);
                            const auto slot_961 = sh_l1_w1.get(hw2_9);
                            const auto slot_962 = l1_w1.get(fc2_step_carry);
                            const auto l0a0_13 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const auto l0a1_11 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const auto slot_968 = l0b_w1_raw.slot[0];
                            const auto l0b0_13 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_969 = l0b_w2_raw.slot[0];
                            const auto l0b1_13 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_970 = l0b_w2_raw.slot[1];
                            const auto l0b2_11 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c0, l0a0_13, l0b0_13, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const auto view_1151 = sh_l1_a1.get(hw2_9);
                            const auto view_1152 = sh_l1_a1.get(hw2_9).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a1_11, view_1152, l1_x1[28672], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c2, l0a1_11, l0b0_13, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const auto view_1153 = sh_l1_w0.get(hw2_9)[16384];
                            const auto view_1154 = sh_l1_w0.get(hw2_9).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_11, view_1154, slot_960[960], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c1, l0a0_13, l0b1_13, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_1155 = sh_l1_w1.get(hw2_9)[16384];
                            const auto view_1156 = sh_l1_w1.get(hw2_9).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_13, view_1156, slot_962[9152], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c3, l0a1_11, l0b1_13, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const auto view_1157 = sh_l1_a0.get(hw2_9)[16384];
                            const auto view_1158 = sh_l1_a0.get(hw2_9).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a0_13, view_1158, l1_x0[28736], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_13, l0b0_13, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const auto view_1159 = sh_l1_a1.get(hw2_9)[16384];
                            const auto view_1160 = sh_l1_a1.get(hw2_9).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_11, view_1160, l1_x1[28736], 128, 256, 128, 128);
                            ev_hw2_valid.set();
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a1_11, l0b0_13, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c0, l0a0_13, l0b2_11, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            mmad_mx(l0c2, l0a1_11, l0b2_11, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b2_valid.set();
                            ev_w1_g_valid.set();
                            const int32_t hw2_11 = hw2_9 + 1;
                            ev_hw2_ready.wait();
                            ev_hw2_valid.wait();
                            ev_hw2_ready.set();
                            ev_l0b1_valid.wait();
                            ev_l0b1_ready.set();
                            ev_l0b0_valid.wait();
                            ev_l0b0_ready.set();
                            ev_l0ah0_valid.wait();
                            ev_l0ah0_ready.set();
                            hw2_12_state = hw2_11;
                        }
                        const int32_t hw2_12 = (int32_t)(hw2_12_state);
                        fc2_step_1_state = fc2_step_carry + 1;
                        hw2_2b_1_state = hw2_12;
                    }
                    const int32_t fc2_step_1 = (int32_t)(fc2_step_1_state);
                    const int32_t hw2_2b_1 = (int32_t)(hw2_2b_1_state);
                    ev_c0_ready.set();
                    ev_c1_ready.set();
                    ev_c2_ready.set();
                    ev_c3_ready.set();
                    ev_c0_ready.wait();
                    const auto view_1161 = out_shared[((row_start_69 * 6144) + col0)];
                    l0c_to_gm_nz2nd(view_1161, l0c0, vm_70, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c0_valid.set();
                    ev_c1_ready.wait();
                    const auto view_1162 = out_shared[((row_start_69 * 6144) + col1)];
                    l0c_to_gm_nz2nd(view_1162, l0c1, vm_70, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c1_valid.set();
                    ev_c2_ready.wait();
                    const auto view_1163 = out_shared[((row_start1_3 * 6144) + col0)];
                    l0c_to_gm_nz2nd(
                        view_1163, l0c2, vm_sh1_5, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c2_valid.set();
                    ev_c3_ready.wait();
                    const auto view_1164 = out_shared[((row_start1_3 * 6144) + col1)];
                    l0c_to_gm_nz2nd(
                        view_1164, l0c3, vm_sh1_5, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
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
                hw2_2b_9_state = hw2_2b_2;
            } else {
                const int32_t m_end_2 = Min(m0_idx_18 + 2, my_sh_tiles);
                int32_t hw2_2b_8_state = hw2_2b_carry;
                for (int32_t m_idx_2 = m0_idx_18; m_idx_2 < m_end_2; m_idx_2 += 1) {
                    const int32_t hw2_2b_carry_2 = (int32_t)(hw2_2b_8_state);
                    const int32_t sh_tid_15 = ((G - 1) - gid) + (m_idx_2 * G);
                    const bool cmp_349 = sh_tid_15 < t0_sh;
                    int32_t mod_id_79_state = 0;
                    int32_t row_start_79_state = 0;
                    int32_t vm_80_state = 0;
                    if (cmp_349) {
                        const int32_t row_start_75 = sh_tid_15 * 128;
                        const int32_t vm_76 = Min(128, M0 - row_start_75);
                        mod_id_79_state = 0;
                        row_start_79_state = row_start_75;
                        vm_80_state = vm_76;
                    } else {
                        const bool cmp_350 = sh_tid_15 < (t0_sh + t1_sh);
                        int32_t mod_id_78_state = 0;
                        int32_t row_start_78_state = 0;
                        int32_t vm_79_state = 0;
                        if (cmp_350) {
                            const int32_t local_t_30 = sh_tid_15 - t0_sh;
                            const int32_t row_start_76 = M0 + (local_t_30 * 128);
                            const int32_t vm_77 = Min(128, (M0 + M1) - row_start_76);
                            mod_id_78_state = 1;
                            row_start_78_state = row_start_76;
                            vm_79_state = vm_77;
                        } else {
                            const int32_t local_t_31 = (sh_tid_15 - t0_sh) - t1_sh;
                            const int32_t add_899 = M0 + M1;
                            const int32_t row_start_77 = add_899 + (local_t_31 * 128);
                            const int32_t vm_78 = Min(128, (add_899 + M2) - row_start_77);
                            mod_id_78_state = 2;
                            row_start_78_state = row_start_77;
                            vm_79_state = vm_78;
                        }
                        const int32_t mod_id_78 = (int32_t)(mod_id_78_state);
                        const int32_t row_start_78 = (int32_t)(row_start_78_state);
                        const int32_t vm_79 = (int32_t)(vm_79_state);
                        mod_id_79_state = mod_id_78;
                        row_start_79_state = row_start_78;
                        vm_80_state = vm_79;
                    }
                    const int32_t mod_id_79 = (int32_t)(mod_id_79_state);
                    const int32_t row_start_79 = (int32_t)(row_start_79_state);
                    const int32_t vm_80 = (int32_t)(vm_80_state);
                    const int32_t h_base_1 = ((gid * M_max) + m_idx_2) * n_sh_h_chunks;
                    int32_t hw2_2b_7_state = hw2_2b_carry_2;
                    for (int32_t nq_idx = 0; nq_idx < 12; nq_idx += 1) {
                        const int32_t hw2_2b_carry_3 = (int32_t)(hw2_2b_7_state);
                        const int32_t col0_1 = nq_idx * 512;
                        const int32_t col1_1 = col0_1 + 128;
                        const int32_t col2 = col0_1 + 256;
                        const int32_t col3 = col0_1 + 384;
                        ev_c0_valid.wait();
                        ev_c1_valid.wait();
                        ev_c2_valid.wait();
                        ev_c3_valid.wait();
                        int32_t hw2_2b_6_state = hw2_2b_carry_3;
                        for (int32_t h_half = 0; h_half < n_fc2_halves_2; h_half += 1) {
                            const int32_t hw2_2b_carry_4 = (int32_t)(hw2_2b_6_state);
                            const int32_t kp_base = h_half * 8;
                            ev_w1_g_valid.wait();
                            const bool cmp_351 = h_half == 0;
                            if (cmp_351) {
                                const auto view_1165 = w_sh_fc2_s[(col0_1 * 64)];
                                gm_to_l1_mx_scale_nd2nz(l1_x0, view_1165, 128, 64, 64);
                                const auto view_1166 = w_sh_fc2_s[(col1_1 * 64)];
                                gm_to_l1_mx_scale_nd2nz(l1_x1, view_1166, 128, 64, 64);
                            } else {
                                const auto view_1167 = w_mod_fc2_s[((mod_id_79 * 393216) + (col0_1 * 64))];
                                gm_to_l1_mx_scale_nd2nz(l1_x0, view_1167, 128, 64, 64);
                                const auto view_1168 = w_mod_fc2_s[((mod_id_79 * 393216) + (col1_1 * 64))];
                                gm_to_l1_mx_scale_nd2nz(l1_x1, view_1168, 128, 64, 64);
                            }
                            const auto slot_971 = l1_w1.slot[0];
                            const auto slot_972 = l1_w1.slot[1];
                            if (cmp_351) {
                                const auto view_1169 = w_sh_fc2_s[(col2 * 64)];
                                gm_to_l1_mx_scale_nd2nz(slot_971, view_1169, 128, 64, 64);
                                const auto view_1170 = w_sh_fc2_s[(col3 * 64)];
                                gm_to_l1_mx_scale_nd2nz(slot_972, view_1170, 128, 64, 64);
                            } else {
                                const auto view_1171 = w_mod_fc2_s[((mod_id_79 * 393216) + (col2 * 64))];
                                gm_to_l1_mx_scale_nd2nz(slot_971, view_1171, 128, 64, 64);
                                const auto view_1172 = w_mod_fc2_s[((mod_id_79 * 393216) + (col3 * 64))];
                                gm_to_l1_mx_scale_nd2nz(slot_972, view_1172, 128, 64, 64);
                            }
                            ev_w1_g_ready.set();
                            ev_w1_g_ready.wait();
                            const int32_t h_slot = h_base_1 + kp_base;
                            ev_hw2_valid.wait();
                            if (vm_80 < 128) {
                                const auto slot_973 = sh_l1_a0.get(hw2_2b_carry_4);
                                set_constant_to_l1(slot_973, (uint8_t)((uint8_t)(0)), 1024);
                                const auto slot_974 = sh_l1_as0.get(hw2_2b_carry_4);
                                set_constant_to_l1(slot_974, (uint8_t)((uint8_t)(0)), 64);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const auto slot_975 = sh_l1_a0.get(hw2_2b_carry_4);
                            const auto view_1173 = sh_h_ws[(h_slot * 32768)];
                            gm_to_l1_nd2nz(slot_975, view_1173, vm_80, 256, 128, 256);
                            const auto slot_976 = sh_l1_as0.get(hw2_2b_carry_4);
                            const auto view_1174 = sh_scale_ws[(h_slot * 1024)];
                            gm_to_l1_mx_scale_nd2nz(slot_976, view_1174, vm_80, 8, 8);
                            const auto slot_977 = sh_l1_w0.get(hw2_2b_carry_4);
                            const auto slot_978 = sh_l1_w1.get(hw2_2b_carry_4);
                            const bool cmp_354 = kp_base < 8;
                            if (cmp_354) {
                                const int32_t k_off_8 = h_half * 2048;
                                const auto view_1175 = w_sh_fc2_q[((col0_1 * 2048) + k_off_8)];
                                gm_to_l1_nd2nz(slot_977, view_1175, 128, 256, 128, 2048);
                                const auto view_1176 = w_sh_fc2_q[((col1_1 * 2048) + k_off_8)];
                                gm_to_l1_nd2nz(slot_978, view_1176, 128, 256, 128, 2048);
                            } else {
                                const int32_t sub_598 = kp_base + -8;
                                const int32_t k_off_9 = sub_598 * 256;
                                const auto view_1177 =
                                    w_mod_fc2_q[(((mod_id_79 * 12582912) + (col0_1 * 2048)) + k_off_9)];
                                gm_to_l1_nd2nz(slot_977, view_1177, 128, 256, 128, 2048);
                                const auto view_1178 =
                                    w_mod_fc2_q[(((mod_id_79 * 12582912) + (col1_1 * 2048)) + k_off_9)];
                                gm_to_l1_nd2nz(slot_978, view_1178, 128, 256, 128, 2048);
                            }
                            const auto slot_979 = sh_l1_a1.get(hw2_2b_carry_4);
                            const auto slot_980 = l1_w2.get(hw2_2b_carry_4);
                            if (cmp_354) {
                                const int32_t k_off_10 = h_half * 2048;
                                const auto view_1179 = w_sh_fc2_q[((col2 * 2048) + k_off_10)];
                                gm_to_l1_nd2nz(slot_979, view_1179, 128, 256, 128, 2048);
                                const auto view_1180 = w_sh_fc2_q[((col3 * 2048) + k_off_10)];
                                gm_to_l1_nd2nz(slot_980, view_1180, 128, 256, 128, 2048);
                            } else {
                                const int32_t sub_607 = kp_base + -8;
                                const int32_t k_off_11 = sub_607 * 256;
                                const auto view_1181 =
                                    w_mod_fc2_q[(((mod_id_79 * 12582912) + (col2 * 2048)) + k_off_11)];
                                gm_to_l1_nd2nz(slot_979, view_1181, 128, 256, 128, 2048);
                                const auto view_1182 =
                                    w_mod_fc2_q[(((mod_id_79 * 12582912) + (col3 * 2048)) + k_off_11)];
                                gm_to_l1_nd2nz(slot_980, view_1182, 128, 256, 128, 2048);
                            }
                            ev_hw2_ready.set();
                            int32_t hw2_2b_4_state = hw2_2b_carry_4;
                            for (int32_t kp_loc_3 = 0; kp_loc_3 < 7; kp_loc_3 += 1) {
                                const int32_t hw2_2b_carry_5 = (int32_t)(hw2_2b_4_state);
                                const int32_t add_928 = (kp_base + kp_loc_3) + 1;
                                const int32_t add_929 = hw2_2b_carry_5 + 1;
                                const int32_t h_slot_1 = h_base_1 + add_928;
                                ev_hw2_valid.wait();
                                if (vm_80 < 128) {
                                    const auto slot_981 = sh_l1_a0.get(add_929);
                                    set_constant_to_l1(slot_981, (uint8_t)((uint8_t)(0)), 1024);
                                    const auto slot_982 = sh_l1_as0.get(add_929);
                                    set_constant_to_l1(slot_982, (uint8_t)((uint8_t)(0)), 64);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const auto slot_983 = sh_l1_a0.get(add_929);
                                const auto view_1183 = sh_h_ws[(h_slot_1 * 32768)];
                                gm_to_l1_nd2nz(slot_983, view_1183, vm_80, 256, 128, 256);
                                const auto slot_984 = sh_l1_as0.get(add_929);
                                const auto view_1184 = sh_scale_ws[(h_slot_1 * 1024)];
                                gm_to_l1_mx_scale_nd2nz(slot_984, view_1184, vm_80, 8, 8);
                                const auto slot_985 = sh_l1_w0.get(add_929);
                                const auto slot_986 = sh_l1_w1.get(add_929);
                                const bool cmp_357 = add_928 < 8;
                                if (cmp_357) {
                                    const int32_t k_off_12 = add_928 * 256;
                                    const auto view_1185 = w_sh_fc2_q[((col0_1 * 2048) + k_off_12)];
                                    gm_to_l1_nd2nz(slot_985, view_1185, 128, 256, 128, 2048);
                                    const auto view_1186 = w_sh_fc2_q[((col1_1 * 2048) + k_off_12)];
                                    gm_to_l1_nd2nz(slot_986, view_1186, 128, 256, 128, 2048);
                                } else {
                                    const int32_t k_off_13 = (add_928 - 8) * 256;
                                    const auto view_1187 =
                                        w_mod_fc2_q[(((mod_id_79 * 12582912) + (col0_1 * 2048)) + k_off_13)];
                                    gm_to_l1_nd2nz(slot_985, view_1187, 128, 256, 128, 2048);
                                    const auto view_1188 =
                                        w_mod_fc2_q[(((mod_id_79 * 12582912) + (col1_1 * 2048)) + k_off_13)];
                                    gm_to_l1_nd2nz(slot_986, view_1188, 128, 256, 128, 2048);
                                }
                                const auto slot_987 = sh_l1_a1.get(add_929);
                                const auto slot_988 = l1_w2.get(add_929);
                                if (cmp_357) {
                                    const int32_t k_off_14 = add_928 * 256;
                                    const auto view_1189 = w_sh_fc2_q[((col2 * 2048) + k_off_14)];
                                    gm_to_l1_nd2nz(slot_987, view_1189, 128, 256, 128, 2048);
                                    const auto view_1190 = w_sh_fc2_q[((col3 * 2048) + k_off_14)];
                                    gm_to_l1_nd2nz(slot_988, view_1190, 128, 256, 128, 2048);
                                } else {
                                    const int32_t k_off_15 = (add_928 - 8) * 256;
                                    const auto view_1191 =
                                        w_mod_fc2_q[(((mod_id_79 * 12582912) + (col2 * 2048)) + k_off_15)];
                                    gm_to_l1_nd2nz(slot_987, view_1191, 128, 256, 128, 2048);
                                    const auto view_1192 =
                                        w_mod_fc2_q[(((mod_id_79 * 12582912) + (col3 * 2048)) + k_off_15)];
                                    gm_to_l1_nd2nz(slot_988, view_1192, 128, 256, 128, 2048);
                                }
                                ev_hw2_ready.set();
                                const bool cmp_359 = h_half == 0;
                                int32_t is_first_2bs_3_state = 0;
                                if (cmp_359) {
                                    const bool cmp_360 = kp_loc_3 == 0;
                                    int32_t is_first_2bs_2_state = 0;
                                    if (cmp_360) {
                                        is_first_2bs_2_state = 1;
                                    } else {
                                        is_first_2bs_2_state = 0;
                                    }
                                    is_first_2bs_3_state = (int32_t)(is_first_2bs_2_state);
                                } else {
                                    is_first_2bs_3_state = 0;
                                }
                                const int32_t is_first_2bs_3 = (int32_t)(is_first_2bs_3_state);
                                const auto slot_989 = sh_l1_a0.get(hw2_2b_carry_5);
                                const auto slot_990 = sh_l1_as0.get(hw2_2b_carry_5);
                                const auto slot_991 = sh_l1_w0.get(hw2_2b_carry_5);
                                const auto slot_992 = sh_l1_w1.get(hw2_2b_carry_5);
                                const auto slot_993 = sh_l1_a1.get(hw2_2b_carry_5);
                                const auto slot_994 = l1_w1.slot[0];
                                const auto slot_995 = l1_w2.get(hw2_2b_carry_5);
                                const auto slot_996 = l1_w1.slot[1];
                                const int32_t mul_253 = kp_loc_3 * 128;
                                const auto l0a0_14 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                                const auto l0a1_12 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                                const auto slot_997 = l0b_w1_raw.slot[0];
                                const auto l0b0_14 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                                const auto slot_998 = l0b_w2_raw.slot[0];
                                const auto l0b1_14 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                                const auto slot_999 = l0b_w2_raw.slot[1];
                                const auto l0b2_12 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                                ev_hw2_ready.wait();
                                ev_l0ah0_valid.wait();
                                const auto view_1193 = sh_l1_a0.get(hw2_2b_carry_5);
                                const auto view_1194 = sh_l1_a0.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>();
                                l1_to_l0_mx<false>(l0a0_14, view_1194, slot_990, 128, 256, 128, 128);
                                ev_l0ah0_ready.set();
                                ev_l0b0_valid.wait();
                                const auto view_1195 = sh_l1_w0.get(hw2_2b_carry_5);
                                const auto view_1196 = sh_l1_w0.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>();
                                l1_to_l0_mx<false>(l0b0_14, view_1196, l1_x0[mul_253], 128, 2048, 128, 128);
                                ev_l0b0_ready.set();
                                ev_l0b1_valid.wait();
                                const auto view_1197 = sh_l1_w1.get(hw2_2b_carry_5);
                                const auto view_1198 = sh_l1_w1.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>();
                                l1_to_l0_mx<false>(l0b1_14, view_1198, l1_x1[mul_253], 128, 2048, 128, 128);
                                ev_l0b1_ready.set();
                                ev_l0b2_valid.wait();
                                const auto view_1199 = sh_l1_a1.get(hw2_2b_carry_5);
                                const auto view_1200 = sh_l1_a1.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>();
                                l1_to_l0_mx<false>(l0b2_12, view_1200, slot_994[mul_253], 128, 2048, 128, 128);
                                ev_l0b2_ready.set();
                                ev_l0ah1_valid.wait();
                                const auto view_1201 = sh_l1_a0.get(hw2_2b_carry_5)[16384];
                                const auto view_1202 = sh_l1_a0.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>()[16384];
                                l1_to_l0_mx<false>(l0a1_12, view_1202, slot_990[64], 128, 256, 128, 128);
                                ev_l0ah1_ready.set();
                                ev_l0ah0_ready.wait();
                                ev_l0b0_ready.wait();
                                const bool cmp_361 = is_first_2bs_3 != 0;
                                if (cmp_361) {
                                    mmad_mx(l0c0, l0a0_14, l0b0_14, 128, 128, 128, true);
                                } else {
                                    mmad_mx(l0c0, l0a0_14, l0b0_14, 128, 128, 128, false);
                                }
                                ev_l0b0_valid.set();
                                ev_l0b0_valid.wait();
                                const auto view_1203 = l1_w2.get(hw2_2b_carry_5);
                                const auto view_1204 = l1_w2.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>();
                                l1_to_l0_mx<false>(l0b0_14, view_1204, slot_996[mul_253], 128, 2048, 128, 128);
                                ev_l0b0_ready.set();
                                ev_l0b1_ready.wait();
                                if (cmp_361) {
                                    mmad_mx(l0c1, l0a0_14, l0b1_14, 128, 128, 128, true);
                                } else {
                                    mmad_mx(l0c1, l0a0_14, l0b1_14, 128, 128, 128, false);
                                }
                                ev_l0b1_valid.set();
                                ev_l0b1_valid.wait();
                                const auto view_1205 = sh_l1_w0.get(hw2_2b_carry_5)[16384];
                                const auto view_1206 = sh_l1_w0.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>()[16384];
                                const int32_t add_946 = mul_253 + 64;
                                l1_to_l0_mx<false>(l0b1_14, view_1206, l1_x0[add_946], 128, 2048, 128, 128);
                                ev_l0b1_ready.set();
                                ev_l0b2_ready.wait();
                                if (cmp_361) {
                                    mmad_mx(l0c2, l0a0_14, l0b2_12, 128, 128, 128, true);
                                } else {
                                    mmad_mx(l0c2, l0a0_14, l0b2_12, 128, 128, 128, false);
                                }
                                ev_l0b2_valid.set();
                                ev_l0b2_valid.wait();
                                const auto view_1207 = sh_l1_w1.get(hw2_2b_carry_5)[16384];
                                const auto view_1208 = sh_l1_w1.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>()[16384];
                                l1_to_l0_mx<false>(l0b2_12, view_1208, l1_x1[add_946], 128, 2048, 128, 128);
                                ev_l0b2_ready.set();
                                ev_l0b0_ready.wait();
                                if (cmp_361) {
                                    mmad_mx(l0c3, l0a0_14, l0b0_14, 128, 128, 128, true);
                                } else {
                                    mmad_mx(l0c3, l0a0_14, l0b0_14, 128, 128, 128, false);
                                }
                                ev_l0ah0_valid.set();
                                ev_l0b0_valid.set();
                                ev_l0b0_valid.wait();
                                const auto view_1209 = sh_l1_a1.get(hw2_2b_carry_5)[16384];
                                const auto view_1210 = sh_l1_a1.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>()[16384];
                                l1_to_l0_mx<false>(l0b0_14, view_1210, slot_994[add_946], 128, 2048, 128, 128);
                                ev_l0b0_ready.set();
                                ev_l0ah1_ready.wait();
                                ev_l0b1_ready.wait();
                                mmad_mx(l0c0, l0a1_12, l0b1_14, 128, 128, 128, false);
                                ev_l0b1_valid.set();
                                ev_l0b1_valid.wait();
                                const auto view_1211 = l1_w2.get(hw2_2b_carry_5)[16384];
                                const auto view_1212 = l1_w2.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>()[16384];
                                l1_to_l0_mx<false>(l0b1_14, view_1212, slot_996[add_946], 128, 2048, 128, 128);
                                ev_hw2_valid.set();
                                ev_l0b1_ready.set();
                                ev_l0b2_ready.wait();
                                mmad_mx(l0c1, l0a1_12, l0b2_12, 128, 128, 128, false);
                                ev_l0b2_valid.set();
                                ev_l0b0_ready.wait();
                                mmad_mx(l0c2, l0a1_12, l0b0_14, 128, 128, 128, false);
                                ev_l0b0_valid.set();
                                ev_l0b1_ready.wait();
                                mmad_mx(l0c3, l0a1_12, l0b1_14, 128, 128, 128, false);
                                ev_l0ah1_valid.set();
                                ev_l0b1_valid.set();
                                hw2_2b_4_state = add_929;
                            }
                            const int32_t hw2_2b_4 = (int32_t)(hw2_2b_4_state);
                            const auto slot_1000 = sh_l1_a0.get(hw2_2b_4);
                            const auto slot_1001 = sh_l1_as0.get(hw2_2b_4);
                            const auto slot_1002 = sh_l1_w0.get(hw2_2b_4);
                            const auto slot_1003 = sh_l1_w1.get(hw2_2b_4);
                            const auto slot_1004 = sh_l1_a1.get(hw2_2b_4);
                            const auto slot_1005 = l1_w1.slot[0];
                            const auto slot_1006 = l1_w2.get(hw2_2b_4);
                            const auto slot_1007 = l1_w1.slot[1];
                            const auto l0a0_15 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const auto l0a1_13 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const auto slot_1008 = l0b_w1_raw.slot[0];
                            const auto l0b0_15 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_1009 = l0b_w2_raw.slot[0];
                            const auto l0b1_15 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const auto slot_1010 = l0b_w2_raw.slot[1];
                            const auto l0b2_13 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_hw2_ready.wait();
                            ev_l0ah0_valid.wait();
                            const auto view_1213 = sh_l1_a0.get(hw2_2b_4);
                            const auto view_1214 = sh_l1_a0.get(hw2_2b_4).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a0_15, view_1214, slot_1001, 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0b0_valid.wait();
                            const auto view_1215 = sh_l1_w0.get(hw2_2b_4);
                            const auto view_1216 = sh_l1_w0.get(hw2_2b_4).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_15, view_1216, l1_x0[896], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            ev_l0b1_valid.wait();
                            const auto view_1217 = sh_l1_w1.get(hw2_2b_4);
                            const auto view_1218 = sh_l1_w1.get(hw2_2b_4).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b1_15, view_1218, l1_x1[896], 128, 2048, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_valid.wait();
                            const auto view_1219 = sh_l1_a1.get(hw2_2b_4);
                            const auto view_1220 = sh_l1_a1.get(hw2_2b_4).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b2_13, view_1220, slot_1005[896], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0ah1_valid.wait();
                            const auto view_1221 = sh_l1_a0.get(hw2_2b_4)[16384];
                            const auto view_1222 = sh_l1_a0.get(hw2_2b_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_13, view_1222, slot_1001[64], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c0, l0a0_15, l0b0_15, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_1223 = l1_w2.get(hw2_2b_4);
                            const auto view_1224 = l1_w2.get(hw2_2b_4).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_15, view_1224, slot_1007[896], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c1, l0a0_15, l0b1_15, 128, 128, 128, false);
                            ev_l0b1_valid.set();
                            ev_l0b1_valid.wait();
                            const auto view_1225 = sh_l1_w0.get(hw2_2b_4)[16384];
                            const auto view_1226 = sh_l1_w0.get(hw2_2b_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b1_15, view_1226, l1_x0[960], 128, 2048, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c2, l0a0_15, l0b2_13, 128, 128, 128, false);
                            ev_l0b2_valid.set();
                            ev_l0b2_valid.wait();
                            const auto view_1227 = sh_l1_w1.get(hw2_2b_4)[16384];
                            const auto view_1228 = sh_l1_w1.get(hw2_2b_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_13, view_1228, l1_x1[960], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c3, l0a0_15, l0b0_15, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.set();
                            ev_l0b0_valid.wait();
                            const auto view_1229 = sh_l1_a1.get(hw2_2b_4)[16384];
                            const auto view_1230 = sh_l1_a1.get(hw2_2b_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_15, view_1230, slot_1005[960], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            ev_l0ah1_ready.wait();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c0, l0a1_13, l0b1_15, 128, 128, 128, false);
                            ev_l0b1_valid.set();
                            ev_l0b1_valid.wait();
                            const auto view_1231 = l1_w2.get(hw2_2b_4)[16384];
                            const auto view_1232 = l1_w2.get(hw2_2b_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b1_15, view_1232, slot_1007[960], 128, 2048, 128, 128);
                            ev_hw2_valid.set();
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c1, l0a1_13, l0b2_13, 128, 128, 128, false);
                            ev_l0b2_valid.set();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c2, l0a1_13, l0b0_15, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c3, l0a1_13, l0b1_15, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_w1_g_valid.set();
                            hw2_2b_6_state = hw2_2b_4 + 1;
                        }
                        const int32_t hw2_2b_6 = (int32_t)(hw2_2b_6_state);
                        ev_c0_ready.set();
                        ev_c1_ready.set();
                        ev_c2_ready.set();
                        ev_c3_ready.set();
                        ev_c0_ready.wait();
                        const auto view_1233 = out_shared[((row_start_79 * 6144) + col0_1)];
                        l0c_to_gm_nz2nd(
                            view_1233, l0c0, vm_80, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c0_valid.set();
                        ev_c1_ready.wait();
                        const auto view_1234 = out_shared[((row_start_79 * 6144) + col1_1)];
                        l0c_to_gm_nz2nd(
                            view_1234, l0c1, vm_80, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c1_valid.set();
                        ev_c2_ready.wait();
                        const auto view_1235 = out_shared[((row_start_79 * 6144) + col2)];
                        l0c_to_gm_nz2nd(
                            view_1235, l0c2, vm_80, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c2_valid.set();
                        ev_c3_ready.wait();
                        const auto view_1236 = out_shared[((row_start_79 * 6144) + col3)];
                        l0c_to_gm_nz2nd(
                            view_1236, l0c3, vm_80, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c3_valid.set();
                        hw2_2b_7_state = hw2_2b_6;
                    }
                    hw2_2b_8_state = (int32_t)(hw2_2b_7_state);
                }
                hw2_2b_9_state = (int32_t)(hw2_2b_8_state);
            }
            hw2_2b_10_state = (int32_t)(hw2_2b_9_state);
        }
    }
    WAIT_VEC<PIPE_S>(1);
    WAIT_VEC<PIPE_S>(1);
    return;
}

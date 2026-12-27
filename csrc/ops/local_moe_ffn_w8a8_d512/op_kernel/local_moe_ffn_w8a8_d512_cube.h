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

__aicore__ inline void local_moe_ffn_w8a8_cube(GM_ADDR x_flat_, GM_ADDR topk_indices_, GM_ADDR topk_probs_,
    GM_ADDR w_gate_q_, GM_ADDR w_gate_s_, GM_ADDR w_up_q_, GM_ADDR w_up_s_, GM_ADDR w_down_q_, GM_ADDR w_down_s_,
    GM_ADDR x_shared_, GM_ADDR w_sh_fc1_q_, GM_ADDR w_sh_fc1_s_, GM_ADDR w_sh_fc2_q_, GM_ADDR w_sh_fc2_s_,
    GM_ADDR w_mod_fc1_q_, GM_ADDR w_mod_fc1_s_, GM_ADDR w_mod_fc2_q_, GM_ADDR w_mod_fc2_s_, GM_ADDR sorted_output_,
    GM_ADDR sh_h_ws_, GM_ADDR sh_scale_ws_, GM_ADDR x_shared_e4m3_, GM_ADDR x_shared_scale_, GM_ADDR x_flat_mx8_,
    GM_ADDR sorted_token_row_, GM_ADDR row_to_sorted_pos_, GM_ADDR tile_sched_, GM_ADDR meta_out_, GM_ADDR out_routed_,
    GM_ADDR out_shared_, int32_t G, int32_t V, int32_t G2_tile_m, int32_t G2_hrows, int32_t H, int32_t S,
    int32_t E_per_h, int32_t Eh_pad, int32_t VH, int32_t E_pad, int32_t S_topk, int32_t S_pad_topk, int32_t N_cap,
    int32_t T_cap, int32_t H_dhead, int32_t R, int32_t E, int32_t M_sh, int32_t M_sh_buf, int32_t M0, int32_t M1,
    int32_t M2, int32_t M_max, int32_t SH_H_SLOTS, int32_t has_mod, int32_t sh_predrain_waves, GM_ADDR workspace) {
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
    GMTensor<uint8_t> x_flat_mx8((__gm__ uint8_t *)x_flat_mx8_);
    GMTensor<int32_t> sorted_token_row((__gm__ int32_t *)sorted_token_row_);
    GMTensor<int32_t> row_to_sorted_pos((__gm__ int32_t *)row_to_sorted_pos_);
    GMTensor<int32_t> tile_sched((__gm__ int32_t *)tile_sched_);
    GMTensor<int32_t> meta_out((__gm__ int32_t *)meta_out_);
    GMTensor<bfloat16_t> out_routed((__gm__ bfloat16_t *)out_routed_);
    GMTensor<bfloat16_t> out_shared((__gm__ bfloat16_t *)out_shared_);
    const int32_t gid = GetCubeIdx();
    const Buff<uint8_t, Position::L1, 2> sh_l1_a0((uint64_t)(0), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> sh_l1_a1((uint64_t)(32768), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> sh_l1_w0((uint64_t)(65536), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> sh_l1_w1((uint64_t)(98304), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> l1_x_lo((uint64_t)(131072), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> l1_w1_wide((uint64_t)(163840), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> sh_l1_as0((uint64_t)(229376), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> sh_l1_as1((uint64_t)(233472), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> sh_l1_ws0((uint64_t)(237568), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> sh_l1_ws1((uint64_t)(241664), (uint64_t)(262144));
    const Buff<uint8_t, Position::L1, 2> l1_w1s((uint64_t)(245760), (uint64_t)(262144));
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
    const Tensor<fp8_e4m3fn_t, Position::L0A> l0a_x0_k0_e4 = l0a_x0_raw.as<fp8_e4m3fn_t>();
    const Tensor<fp8_e4m3fn_t, Position::L0A> l0a_x0_k1_e4 = l0a_x1_raw.as<fp8_e4m3fn_t>();
    const Tensor<uint8_t, Position::L0A> slot = l0a_dyn_raw.slot[0];
    const Tensor<fp8_e4m3fn_t, Position::L0A> l0a_d0_e4 = l0a_dyn_raw.slot[0].as<fp8_e4m3fn_t>();
    const Tensor<uint8_t, Position::L0A> slot_1 = l0a_dyn_raw.slot[1];
    const Tensor<fp8_e4m3fn_t, Position::L0A> l0a_d1_e4 = l0a_dyn_raw.slot[1].as<fp8_e4m3fn_t>();
    const Tensor<uint8_t, Position::L0B> slot_2 = l0b_w1_raw.slot[0];
    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b_w1_e4_0 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
    const Tensor<uint8_t, Position::L0B> slot_3 = l0b_w1_raw.slot[1];
    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b_w1_e4_1 = l0b_w1_raw.slot[1].as<fp8_e4m3fn_t>();
    const Tensor<uint8_t, Position::L0B> slot_4 = l0b_w2_raw.slot[0];
    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b_w2_e4_0 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
    const Tensor<uint8_t, Position::L0B> slot_5 = l0b_w2_raw.slot[1];
    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b_w2_e4_1 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 3> ev_x_ready;
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 5> ev_x_valid;
    SEvent<PIPE_MTE1, PIPE_MTE2, 0, 6> ev_xlo_valid;
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 2> ev_w1_g_ready;
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 2> ev_w1_g_valid;
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 4> ev_w1_u_ready;
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 3> ev_w1_u_valid;
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 5> ev_w2_ready;
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 4> ev_w2_valid;
    DEvent<PIPE_MTE2, PIPE_MTE1, 0, 0, 1> ev_hw2_ready;
    DEvent<PIPE_MTE1, PIPE_MTE2, 2, 0, 1> ev_hw2_valid;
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
    const int32_t mul_1 = G2_tile_m * 512;
    const GMTensor<uint8_t> x_ws((__gm__ uint8_t *)(workspace + (0)));
    const int32_t mul_2 = G2_tile_m * 16;
    const int32_t add_857 = mul_1 + mul_2;
    const GMTensor<uint8_t> x_scale_ws((__gm__ uint8_t *)(workspace + (mul_1)));
    const int32_t mul_3 = G2_hrows * 256;
    const GMTensor<uint8_t> h_ws((__gm__ uint8_t *)(workspace + (add_857)));
    const GMTensor<uint8_t> h_scale_ws((__gm__ uint8_t *)(workspace + (add_857 + mul_3)));
    CUBE_READY<PIPE_MTE2>(0);
    CUBE_READY<PIPE_MTE2>(0);
    // sync.mutex cv id=1: the producer side; its 2 tokens are drained before the return
    CUBE_READY<PIPE_MTE2>(2);
    CUBE_READY<PIPE_MTE2>(2);
    CUBE_READY<PIPE_MTE2>(2);
    CUBE_READY<PIPE_MTE2>(2);
    const int32_t idiv_44 = M0 / 128;
    const int32_t idiv_45 = M0 % 128;
    const bool idiv_46 = idiv_45 != 0;
    const bool idiv_47 = M0 < 0;
    const bool idiv_49 = idiv_47 == false;
    const bool idiv_50 = idiv_46 && idiv_49;
    const int32_t idiv_51 = (idiv_50) ? (1) : (0);
    const int32_t t0_sh = idiv_44 + idiv_51;
    const int32_t idiv_52 = M1 / 128;
    const int32_t idiv_53 = M1 % 128;
    const bool idiv_54 = idiv_53 != 0;
    const bool idiv_55 = M1 < 0;
    const bool idiv_57 = idiv_55 == false;
    const bool idiv_58 = idiv_54 && idiv_57;
    const int32_t idiv_59 = (idiv_58) ? (1) : (0);
    const int32_t t1_sh = idiv_52 + idiv_59;
    const int32_t idiv_60 = M2 / 128;
    const int32_t idiv_61 = M2 % 128;
    const bool idiv_62 = idiv_61 != 0;
    const bool idiv_63 = M2 < 0;
    const bool idiv_65 = idiv_63 == false;
    const bool idiv_66 = idiv_62 && idiv_65;
    const int32_t idiv_67 = (idiv_66) ? (1) : (0);
    const int32_t t2_sh = idiv_60 + idiv_67;
    const int32_t total_sh_tiles = (t0_sh + t1_sh) + t2_sh;
    const int32_t rgid = (G - 1) - gid;
    const int32_t rem_sh_tiles = Max(0, total_sh_tiles - rgid);
    const int32_t idiv_68 = rem_sh_tiles / G;
    const int32_t idiv_69 = rem_sh_tiles % G;
    const bool idiv_70 = idiv_69 != 0;
    const bool idiv_71 = rem_sh_tiles < 0;
    const bool idiv_72 = G < 0;
    const bool idiv_73 = idiv_71 == idiv_72;
    const bool idiv_74 = idiv_70 && idiv_73;
    const int32_t idiv_75 = (idiv_74) ? (1) : (0);
    const int32_t my_sh_tiles = idiv_68 + idiv_75;
    const int32_t odd_sh = my_sh_tiles & 1;
    const int32_t idiv_76 = my_sh_tiles / 2;
    const int32_t idiv_77 = my_sh_tiles % 2;
    const bool idiv_78 = idiv_77 != 0;
    const bool idiv_79 = my_sh_tiles < 0;
    const bool idiv_81 = idiv_79 == false;
    const bool idiv_82 = idiv_78 && idiv_81;
    const int32_t idiv_83 = (idiv_82) ? (1) : (0);
    const int32_t n_sh_waves = idiv_76 + idiv_83;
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
                    const Tensor<uint8_t, Position::L1> slot_23 = l1_x_lo.slot[0];
                    set_constant_to_l1(slot_23, (uint8_t)((uint8_t)(0)), 1024);
                }
                const bool cmp_13 = vm_sh1_1 < 128;
                if (cmp_13) {
                    const Tensor<uint8_t, Position::L1> slot_24 = l1_x_lo.slot[1];
                    set_constant_to_l1(slot_24, (uint8_t)((uint8_t)(0)), 1024);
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
                const Tensor<uint8_t, Position::L1> slot_25 = l1_x_lo.slot[0];
                const GMTensor<uint8_t> view_46 = x_shared_scale[(row_start_4 * 192)];
                gm_to_l1_mx_scale_nd2nz(slot_25, view_46, vm_4, 192, 192);
                const Tensor<uint8_t, Position::L1> slot_26 = l1_x_lo.slot[1];
                const GMTensor<uint8_t> view_47 = x_shared_scale[(row_start1_1 * 192)];
                gm_to_l1_mx_scale_nd2nz(slot_26, view_47, vm_sh1_1, 192, 192);
                ev_x_ready.set();
                ev_x_ready.wait();
                ev_w1_g_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_27 = l1_w1_wide.slot[0];
                const Tensor<uint8_t, Position::L1> view_48 = l1_w1_wide.slot[0];
                const Tensor<uint8_t, Position::L1> slot_28 = l1_w1_wide.slot[0];
                const Tensor<uint8_t, Position::L1> view_49 = l1_w1_wide.slot[0][32768];
                const GMTensor<uint8_t> view_50 = w_sh_fc1_s;
                gm_to_l1_mx_scale_nd2nz(view_48, view_50, 128, 192, 192);
                const GMTensor<uint8_t> view_51 = w_sh_fc1_s[393216];
                gm_to_l1_mx_scale_nd2nz(view_49, view_51, 128, 192, 192);
                ev_w1_g_ready.set();
                ev_w1_g_ready.wait();
                ev_w1_g_valid.set();
                ev_hw2_valid.wait();
                if (cmp_12) {
                    const Tensor<uint8_t, Position::L1> slot_29 = sh_l1_a0.get(hw2_0a_carry);
                    set_constant_to_l1(slot_29, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_30 = sh_l1_a0.get(hw2_0a_carry);
                const GMTensor<uint8_t> view_52 = x_shared_e4m3[(row_start_4 * 6144)];
                gm_to_l1_nd2nz(slot_30, view_52, vm_4, 256, 128, 6144);
                if (cmp_13) {
                    const Tensor<uint8_t, Position::L1> slot_31 = sh_l1_a1.get(hw2_0a_carry);
                    set_constant_to_l1(slot_31, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_32 = sh_l1_a1.get(hw2_0a_carry);
                const GMTensor<uint8_t> view_53 = x_shared_e4m3[(row_start1_1 * 6144)];
                gm_to_l1_nd2nz(slot_32, view_53, vm_sh1_1, 256, 128, 6144);
                const Tensor<uint8_t, Position::L1> slot_33 = sh_l1_w0.get(hw2_0a_carry);
                const Tensor<uint8_t, Position::L1> slot_34 = sh_l1_w1.get(hw2_0a_carry);
                const GMTensor<uint8_t> view_54 = w_sh_fc1_q;
                gm_to_l1_nd2nz(slot_33, view_54, 128, 256, 128, 6144);
                const GMTensor<uint8_t> view_55 = w_sh_fc1_q[12582912];
                gm_to_l1_nd2nz(slot_34, view_55, 128, 256, 128, 6144);
                ev_hw2_ready.set();
                int32_t gu_beat_0a_2_state = gu_beat_0a_carry;
                int32_t hw2_0a_4_state = hw2_0a_carry;
                for (int32_t s_sh = 0; s_sh < n_sh_stripes; s_sh += 1) {
                    const int32_t gu_beat_0a_carry_1 = (int32_t)(gu_beat_0a_2_state);
                    const int32_t hw2_0a_carry_1 = (int32_t)(hw2_0a_4_state);
                    const Tensor<uint8_t, Position::L1> ws_bank = l1_w1_wide.get(s_sh);
                    const Tensor<uint8_t, Position::L1> slot_35 = sh_l1_a0.get(hw2_0a_carry_1);
                    const Tensor<uint8_t, Position::L1> slot_36 = l1_x_lo.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_37 = sh_l1_w0.get(hw2_0a_carry_1);
                    const Tensor<uint8_t, Position::L1> slot_38 = sh_l1_w1.get(hw2_0a_carry_1);
                    const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L0B> slot_39 = l0b_w1_raw.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L0B> slot_40 = l0b_w2_raw.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                    ev_hw2_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_56 = sh_l1_w0.get(hw2_0a_carry_1);
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_57 = sh_l1_w0.get(hw2_0a_carry_1).as<fp8_e4m3fn_t>();
                    l1_to_l0_mx<false>(l0b0, view_57, ws_bank, 128, 6144, 128, 128);
                    ev_l0b0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_58 = sh_l1_w1.get(hw2_0a_carry_1);
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_59 = sh_l1_w1.get(hw2_0a_carry_1).as<fp8_e4m3fn_t>();
                    l1_to_l0_mx<false>(l0b1, view_59, ws_bank[32768], 128, 6144, 128, 128);
                    ev_l0b1_ready.set();
                    ev_l0ah0_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_60 = sh_l1_a0.get(hw2_0a_carry_1);
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_61 = sh_l1_a0.get(hw2_0a_carry_1).as<fp8_e4m3fn_t>();
                    l1_to_l0_mx<false>(l0a0, view_61, slot_36, 128, 6144, 128, 128);
                    ev_l0ah0_ready.set();
                    const int32_t add_15 = hw2_0a_carry_1 + 1;
                    ev_hw2_valid.wait();
                    if (vm_4 < 128) {
                        const Tensor<uint8_t, Position::L1> slot_41 = sh_l1_a0.get(add_15);
                        set_constant_to_l1(slot_41, (uint8_t)((uint8_t)(0)), 1024);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_42 = sh_l1_a0.get(add_15);
                    const GMTensor<uint8_t> view_62 = x_shared_e4m3[((row_start_4 * 6144) + 256)];
                    gm_to_l1_nd2nz(slot_42, view_62, vm_4, 256, 128, 6144);
                    if (vm_sh1_1 < 128) {
                        const Tensor<uint8_t, Position::L1> slot_43 = sh_l1_a1.get(add_15);
                        set_constant_to_l1(slot_43, (uint8_t)((uint8_t)(0)), 1024);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_44 = sh_l1_a1.get(add_15);
                    const GMTensor<uint8_t> view_63 = x_shared_e4m3[((row_start1_1 * 6144) + 256)];
                    gm_to_l1_nd2nz(slot_44, view_63, vm_sh1_1, 256, 128, 6144);
                    const Tensor<uint8_t, Position::L1> slot_45 = sh_l1_w0.get(add_15);
                    const Tensor<uint8_t, Position::L1> slot_46 = sh_l1_w1.get(add_15);
                    if (s_sh < 16) {
                        const int32_t g_off = s_sh * 128;
                        const int32_t u_off = g_off + 2048;
                        const GMTensor<uint8_t> view_64 = w_sh_fc1_q[((g_off * 6144) + 256)];
                        gm_to_l1_nd2nz(slot_45, view_64, 128, 256, 128, 6144);
                        const GMTensor<uint8_t> view_65 = w_sh_fc1_q[((u_off * 6144) + 256)];
                        gm_to_l1_nd2nz(slot_46, view_65, 128, 256, 128, 6144);
                    } else {
                        const int32_t sub_23 = s_sh + -16;
                        const int32_t g_off_1 = sub_23 * 128;
                        const int32_t u_off_1 = s_sh * 128;
                        const GMTensor<uint8_t> view_66 =
                            w_mod_fc1_q[(((mod_id_4 * 25165824) + (g_off_1 * 6144)) + 256)];
                        gm_to_l1_nd2nz(slot_45, view_66, 128, 256, 128, 6144);
                        const GMTensor<uint8_t> view_67 =
                            w_mod_fc1_q[(((mod_id_4 * 25165824) + (u_off_1 * 6144)) + 256)];
                        gm_to_l1_nd2nz(slot_46, view_67, 128, 256, 128, 6144);
                    }
                    ev_hw2_ready.set();
                    ev_w1_g_valid.wait();
                    const int32_t add_22 = s_sh + 1;
                    if (add_22 < n_sh_stripes) {
                        const Tensor<uint8_t, Position::L1> slot_47 = l1_w1_wide.get(add_22);
                        const Tensor<uint8_t, Position::L1> view_68 = l1_w1_wide.get(add_22);
                        const Tensor<uint8_t, Position::L1> slot_48 = l1_w1_wide.get(add_22);
                        const Tensor<uint8_t, Position::L1> view_69 = l1_w1_wide.get(add_22)[32768];
                        if (add_22 < 16) {
                            const int32_t g_off_2 = add_22 * 128;
                            const int32_t u_off_2 = 2048 + g_off_2;
                            const GMTensor<uint8_t> view_70 = w_sh_fc1_s[(g_off_2 * 192)];
                            gm_to_l1_mx_scale_nd2nz(view_68, view_70, 128, 192, 192);
                            const GMTensor<uint8_t> view_71 = w_sh_fc1_s[(u_off_2 * 192)];
                            gm_to_l1_mx_scale_nd2nz(view_69, view_71, 128, 192, 192);
                        } else {
                            const int32_t sub_28 = s_sh + -15;
                            const int32_t g_off_3 = sub_28 * 128;
                            const int32_t u_off_3 = 2048 + g_off_3;
                            const GMTensor<uint8_t> view_72 = w_mod_fc1_s[((mod_id_4 * 786432) + (g_off_3 * 192))];
                            gm_to_l1_mx_scale_nd2nz(view_68, view_72, 128, 192, 192);
                            const GMTensor<uint8_t> view_73 = w_mod_fc1_s[((mod_id_4 * 786432) + (u_off_3 * 192))];
                            gm_to_l1_mx_scale_nd2nz(view_69, view_73, 128, 192, 192);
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
                        const Tensor<uint8_t, Position::L1> slot_49 = sh_l1_a0.get(hw2_0a_carry_2);
                        const Tensor<uint8_t, Position::L1> slot_50 = l1_x_lo.slot[0];
                        const Tensor<uint8_t, Position::L1> slot_51 = sh_l1_a1.get(hw2_0a_carry_2);
                        const Tensor<uint8_t, Position::L1> slot_52 = l1_x_lo.slot[1];
                        const Tensor<uint8_t, Position::L1> slot_53 = sh_l1_w0.get(hw2_0a_carry_2);
                        const Tensor<uint8_t, Position::L1> slot_54 = sh_l1_w1.get(hw2_0a_carry_2);
                        const int32_t add_30 = hw2_0a_carry_2 + 1;
                        const Tensor<uint8_t, Position::L1> slot_55 = sh_l1_a0.get(add_30);
                        const Tensor<uint8_t, Position::L1> slot_56 = l1_x_lo.slot[0];
                        const Tensor<uint8_t, Position::L1> slot_57 = sh_l1_w0.get(add_30);
                        const Tensor<uint8_t, Position::L1> slot_58 = sh_l1_w1.get(add_30);
                        const int32_t mul_16 = kb * 128;
                        const int32_t mul_17 = mul_16 + 128;
                        const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_1 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                        const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                        const Tensor<uint8_t, Position::L0B> slot_59 = l0b_w1_raw.slot[0];
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_1 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                        const Tensor<uint8_t, Position::L0B> slot_60 = l0b_w2_raw.slot[0];
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_1 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                        const Tensor<uint8_t, Position::L0B> slot_61 = l0b_w2_raw.slot[1];
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                        ev_l0ah0_ready.wait();
                        ev_l0b0_ready.wait();
                        const bool cmp_24 = is_first_0a_2 != 0;
                        if (cmp_24) {
                            mmad_mx(l0c0, l0a0_1, l0b0_1, 128, 128, 128, true);
                        } else {
                            mmad_mx(l0c0, l0a0_1, l0b0_1, 128, 128, 128, false);
                        }
                        ev_l0ah1_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_74 = sh_l1_a1.get(hw2_0a_carry_2);
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_75 =
                            sh_l1_a1.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0a1, view_75, slot_52[mul_16], 128, 6144, 128, 128);
                        ev_l0ah1_ready.set();
                        ev_l0ah1_ready.wait();
                        if (cmp_24) {
                            mmad_mx(l0c2, l0a1, l0b0_1, 128, 128, 128, true);
                        } else {
                            mmad_mx(l0c2, l0a1, l0b0_1, 128, 128, 128, false);
                        }
                        ev_l0b0_valid.set();
                        ev_l0b2_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_76 = sh_l1_w0.get(hw2_0a_carry_2)[16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_77 =
                            sh_l1_w0.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>()[16384];
                        const int32_t add_35 = mul_16 + 64;
                        l1_to_l0_mx<false>(l0b2, view_77, ws_bank[add_35], 128, 6144, 128, 128);
                        ev_l0b2_ready.set();
                        ev_l0b1_ready.wait();
                        if (cmp_24) {
                            mmad_mx(l0c1, l0a0_1, l0b1_1, 128, 128, 128, true);
                        } else {
                            mmad_mx(l0c1, l0a0_1, l0b1_1, 128, 128, 128, false);
                        }
                        ev_l0ah0_valid.set();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_78 = sh_l1_w1.get(hw2_0a_carry_2)[16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_79 =
                            sh_l1_w1.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0b0_1, view_79, ws_bank[(mul_16 + 32832)], 128, 6144, 128, 128);
                        ev_l0b0_ready.set();
                        if (cmp_24) {
                            mmad_mx(l0c3, l0a1, l0b1_1, 128, 128, 128, true);
                        } else {
                            mmad_mx(l0c3, l0a1, l0b1_1, 128, 128, 128, false);
                        }
                        ev_l0ah1_valid.set();
                        ev_l0b1_valid.set();
                        ev_l0ah0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_80 = sh_l1_a0.get(hw2_0a_carry_2)[16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_81 =
                            sh_l1_a0.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0a0_1, view_81, slot_50[add_35], 128, 6144, 128, 128);
                        ev_l0ah0_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b0_ready.wait();
                        mmad_mx(l0c1, l0a0_1, l0b0_1, 128, 128, 128, false);
                        ev_l0ah1_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_82 = sh_l1_a1.get(hw2_0a_carry_2)[16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_83 =
                            sh_l1_a1.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0a1, view_83, slot_52[add_35], 128, 6144, 128, 128);
                        ev_hw2_valid.set();
                        ev_l0ah1_ready.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a1, l0b0_1, 128, 128, 128, false);
                        ev_l0b0_valid.set();
                        ev_hw2_ready.wait();
                        ev_l0b1_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_84 = sh_l1_w1.get(add_30);
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_85 = sh_l1_w1.get(add_30).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b1_1, view_85, ws_bank[(mul_16 + 32896)], 128, 6144, 128, 128);
                        ev_l0b1_ready.set();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c0, l0a0_1, l0b2, 128, 128, 128, false);
                        ev_l0ah0_valid.set();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_86 = sh_l1_w0.get(add_30);
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_87 = sh_l1_w0.get(add_30).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b0_1, view_87, ws_bank[mul_17], 128, 6144, 128, 128);
                        ev_l0b0_ready.set();
                        mmad_mx(l0c2, l0a1, l0b2, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                        ev_l0b2_valid.set();
                        ev_l0ah0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_88 = sh_l1_a0.get(add_30);
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_89 = sh_l1_a0.get(add_30).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0a0_1, view_89, slot_56[mul_17], 128, 6144, 128, 128);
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
                                const Tensor<uint8_t, Position::L1> slot_62 = sh_l1_a0.get(add_41);
                                set_constant_to_l1(slot_62, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const Tensor<uint8_t, Position::L1> slot_63 = sh_l1_a0.get(add_41);
                            const GMTensor<uint8_t> view_90 = x_shared_e4m3[((row_start_4 * 6144) + k_off)];
                            gm_to_l1_nd2nz(slot_63, view_90, vm_4, 256, 128, 6144);
                            if (vm_sh1_1 < 128) {
                                const Tensor<uint8_t, Position::L1> slot_64 = sh_l1_a1.get(add_41);
                                set_constant_to_l1(slot_64, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const Tensor<uint8_t, Position::L1> slot_65 = sh_l1_a1.get(add_41);
                            const GMTensor<uint8_t> view_91 = x_shared_e4m3[((row_start1_1 * 6144) + k_off)];
                            gm_to_l1_nd2nz(slot_65, view_91, vm_sh1_1, 256, 128, 6144);
                            const Tensor<uint8_t, Position::L1> slot_66 = sh_l1_w0.get(add_41);
                            const Tensor<uint8_t, Position::L1> slot_67 = sh_l1_w1.get(add_41);
                            if (nxt_s_0a_1 < 16) {
                                const int32_t g_off_4 = nxt_s_0a_1 * 128;
                                const int32_t u_off_4 = g_off_4 + 2048;
                                const GMTensor<uint8_t> view_92 = w_sh_fc1_q[((g_off_4 * 6144) + k_off)];
                                gm_to_l1_nd2nz(slot_66, view_92, 128, 256, 128, 6144);
                                const GMTensor<uint8_t> view_93 = w_sh_fc1_q[((u_off_4 * 6144) + k_off)];
                                gm_to_l1_nd2nz(slot_67, view_93, 128, 256, 128, 6144);
                            } else {
                                const int32_t sub_39 = nxt_s_0a_1 + -16;
                                const int32_t g_off_5 = sub_39 * 128;
                                const int32_t u_off_5 = nxt_s_0a_1 * 128;
                                const GMTensor<uint8_t> view_94 =
                                    w_mod_fc1_q[(((mod_id_4 * 25165824) + (g_off_5 * 6144)) + k_off)];
                                gm_to_l1_nd2nz(slot_66, view_94, 128, 256, 128, 6144);
                                const GMTensor<uint8_t> view_95 =
                                    w_mod_fc1_q[(((mod_id_4 * 25165824) + (u_off_5 * 6144)) + k_off)];
                                gm_to_l1_nd2nz(slot_67, view_95, 128, 256, 128, 6144);
                            }
                            ev_hw2_ready.set();
                        } else {
                            ev_hw2_valid.wait();
                            ev_hw2_ready.set();
                        }
                        hw2_0a_2_state = add_30;
                    }
                    const int32_t hw2_0a_2 = (int32_t)(hw2_0a_2_state);
                    const Tensor<uint8_t, Position::L1> slot_68 = sh_l1_a0.get(hw2_0a_2);
                    const Tensor<uint8_t, Position::L1> slot_69 = l1_x_lo.slot[0];
                    const Tensor<uint8_t, Position::L1> slot_70 = sh_l1_a1.get(hw2_0a_2);
                    const Tensor<uint8_t, Position::L1> slot_71 = l1_x_lo.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_72 = sh_l1_w0.get(hw2_0a_2);
                    const Tensor<uint8_t, Position::L1> slot_73 = sh_l1_w1.get(hw2_0a_2);
                    const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_2 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                    const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_1 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L0B> slot_78 = l0b_w1_raw.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_2 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L0B> slot_79 = l0b_w2_raw.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_2 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L0B> slot_80 = l0b_w2_raw.slot[1];
                    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_1 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                    ev_l0ah0_ready.wait();
                    ev_l0b0_ready.wait();
                    mmad_mx(l0c0, l0a0_2, l0b0_2, 128, 128, 128, false);
                    ev_l0ah1_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_96 = sh_l1_a1.get(hw2_0a_2);
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_97 = sh_l1_a1.get(hw2_0a_2).as<fp8_e4m3fn_t>();
                    l1_to_l0_mx<false>(l0a1_1, view_97, slot_71[2944], 128, 6144, 128, 128);
                    ev_l0ah1_ready.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c2, l0a1_1, l0b0_2, 128, 128, 128, false);
                    ev_l0b0_valid.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_98 = sh_l1_w0.get(hw2_0a_2)[16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_99 = sh_l1_w0.get(hw2_0a_2).as<fp8_e4m3fn_t>()[16384];
                    l1_to_l0_mx<false>(l0b2_1, view_99, ws_bank[3008], 128, 6144, 128, 128);
                    ev_l0b2_ready.set();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c1, l0a0_2, l0b1_2, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_100 = sh_l1_w1.get(hw2_0a_2)[16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_101 =
                        sh_l1_w1.get(hw2_0a_2).as<fp8_e4m3fn_t>()[16384];
                    l1_to_l0_mx<false>(l0b0_2, view_101, ws_bank[35776], 128, 6144, 128, 128);
                    ev_l0b0_ready.set();
                    mmad_mx(l0c3, l0a1_1, l0b1_2, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                    ev_l0b1_valid.set();
                    ev_l0ah0_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_102 = sh_l1_a0.get(hw2_0a_2)[16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_103 =
                        sh_l1_a0.get(hw2_0a_2).as<fp8_e4m3fn_t>()[16384];
                    l1_to_l0_mx<false>(l0a0_2, view_103, slot_69[3008], 128, 6144, 128, 128);
                    ev_l0ah0_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b0_ready.wait();
                    mmad_mx(l0c1, l0a0_2, l0b0_2, 128, 128, 128, false);
                    ev_l0ah1_valid.wait();
                    const Tensor<uint8_t, Position::L1> view_104 = sh_l1_a1.get(hw2_0a_2)[16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_105 =
                        sh_l1_a1.get(hw2_0a_2).as<fp8_e4m3fn_t>()[16384];
                    l1_to_l0_mx<false>(l0a1_1, view_105, slot_71[3008], 128, 6144, 128, 128);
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
                    const Tensor<bfloat16_t, Position::UB> slot_81 = ub_cv_g.get(gu_beat_0a_carry_1);
                    const int32_t vm_lo = Min(vm_4, 64);
                    const int32_t vm_hi = Max(vm_4 - 64, 0);
                    ev_c0_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> view_106 = ub_cv_g.get(gu_beat_0a_carry_1);
                    const Tensor<float, Position::L0C> view_107 = l0c0;
                    l0c_to_ub(view_106, view_107, vm_lo, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    const bool cmp_33 = vm_hi > 0;
                    if (cmp_33) {
                        const Tensor<bfloat16_t, Position::UB> view_108 = ub_cv_g.get(gu_beat_0a_carry_1);
                        const Tensor<float, Position::L0C> view_109 = l0c0[1024];
                        l0c_to_ub(view_108, view_109, vm_hi, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c0_valid.set();
                    ev_c1_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> view_110 = ub_cv_g.get(gu_beat_0a_carry_1)[8192];
                    const Tensor<float, Position::L0C> view_111 = l0c1;
                    l0c_to_ub(view_110, view_111, vm_lo, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    if (cmp_33) {
                        const Tensor<bfloat16_t, Position::UB> view_112 = ub_cv_g.get(gu_beat_0a_carry_1)[8192];
                        const Tensor<float, Position::L0C> view_113 = l0c1[1024];
                        l0c_to_ub(view_112, view_113, vm_hi, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c1_valid.set();
                    const Tensor<bfloat16_t, Position::UB> slot_82 = ub_cv_u.get(gu_beat_0a_carry_1);
                    const int32_t vm_lo_1 = Min(vm_sh1_1, 64);
                    const int32_t vm_hi_1 = Max(vm_sh1_1 - 64, 0);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> view_114 = ub_cv_u.get(gu_beat_0a_carry_1);
                    const Tensor<float, Position::L0C> view_115 = l0c2;
                    l0c_to_ub(view_114, view_115, vm_lo_1, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    const bool cmp_35 = vm_hi_1 > 0;
                    if (cmp_35) {
                        const Tensor<bfloat16_t, Position::UB> view_116 = ub_cv_u.get(gu_beat_0a_carry_1);
                        const Tensor<float, Position::L0C> view_117 = l0c2[1024];
                        l0c_to_ub(
                            view_116, view_117, vm_hi_1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c2_valid.set();
                    ev_c3_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> view_118 = ub_cv_u.get(gu_beat_0a_carry_1)[8192];
                    const Tensor<float, Position::L0C> view_119 = l0c3;
                    l0c_to_ub(view_118, view_119, vm_lo_1, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    if (cmp_35) {
                        const Tensor<bfloat16_t, Position::UB> view_120 = ub_cv_u.get(gu_beat_0a_carry_1)[8192];
                        const Tensor<float, Position::L0C> view_121 = l0c3[1024];
                        l0c_to_ub(
                            view_120, view_121, vm_hi_1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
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
                        const Tensor<uint8_t, Position::L1> slot_83 = l1_x_lo.slot[0];
                        set_constant_to_l1(slot_83, (uint8_t)((uint8_t)(0)), 1024);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_84 = l1_x_lo.slot[0];
                    const GMTensor<uint8_t> view_122 = x_shared_scale[(row_start_14 * 192)];
                    gm_to_l1_mx_scale_nd2nz(slot_84, view_122, vm_14, 192, 192);
                    ev_x_ready.set();
                    ev_x_ready.wait();
                    int32_t gu_beat_0a_4_state = gu_beat_0a_carry_2;
                    int32_t hw2_0a_8_state = hw2_0a_carry_3;
                    for (int32_t p_sh = 0; p_sh < n_sh_h_chunks; p_sh += 1) {
                        const int32_t gu_beat_0a_carry_3 = (int32_t)(gu_beat_0a_4_state);
                        const int32_t hw2_0a_carry_4 = (int32_t)(hw2_0a_8_state);
                        ev_w1_g_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_85 = l1_x_lo.slot[1];
                        const Tensor<uint8_t, Position::L1> slot_86 = l1_w1_wide.slot[0];
                        const Tensor<uint8_t, Position::L1> view_123 = l1_w1_wide.slot[0];
                        const int32_t mul_23 = p_sh * 2;
                        const bool cmp_40 = mul_23 < 16;
                        if (cmp_40) {
                            const int32_t g_off_6 = p_sh * 256;
                            const int32_t u_off_6 = g_off_6 + 2048;
                            const GMTensor<uint8_t> view_124 = w_sh_fc1_s[(g_off_6 * 192)];
                            gm_to_l1_mx_scale_nd2nz(slot_85, view_124, 128, 192, 192);
                            const GMTensor<uint8_t> view_125 = w_sh_fc1_s[(u_off_6 * 192)];
                            gm_to_l1_mx_scale_nd2nz(view_123, view_125, 128, 192, 192);
                        } else {
                            const int32_t sub_55 = mul_23 + -16;
                            const int32_t g_off_7 = sub_55 * 128;
                            const int32_t u_off_7 = p_sh * 256;
                            const GMTensor<uint8_t> view_126 = w_mod_fc1_s[((mod_id_14 * 786432) + (g_off_7 * 192))];
                            gm_to_l1_mx_scale_nd2nz(slot_85, view_126, 128, 192, 192);
                            const GMTensor<uint8_t> view_127 = w_mod_fc1_s[((mod_id_14 * 786432) + (u_off_7 * 192))];
                            gm_to_l1_mx_scale_nd2nz(view_123, view_127, 128, 192, 192);
                        }
                        const Tensor<uint8_t, Position::L1> slot_87 = l1_w1_wide.slot[1];
                        const Tensor<uint8_t, Position::L1> view_128 = l1_w1_wide.slot[1];
                        const int32_t add_65 = mul_23 + 1;
                        const bool cmp_41 = add_65 < 16;
                        if (cmp_41) {
                            const int32_t g_off_8 = add_65 * 128;
                            const GMTensor<uint8_t> view_129 = w_sh_fc1_s[(g_off_8 * 192)];
                            gm_to_l1_mx_scale_nd2nz(view_128, view_129, 128, 192, 192);
                        } else {
                            const int32_t sub_59 = mul_23 + -15;
                            const int32_t g_off_9 = sub_59 * 128;
                            const GMTensor<uint8_t> view_130 = w_mod_fc1_s[((mod_id_14 * 786432) + (g_off_9 * 192))];
                            gm_to_l1_mx_scale_nd2nz(view_128, view_130, 128, 192, 192);
                        }
                        ev_w1_g_ready.set();
                        ev_w1_g_ready.wait();
                        ev_c0_valid.wait();
                        ev_c1_valid.wait();
                        ev_c2_valid.wait();
                        ev_c3_valid.wait();
                        ev_hw2_valid.wait();
                        if (vm_14 < 128) {
                            const Tensor<uint8_t, Position::L1> slot_88 = sh_l1_a0.get(hw2_0a_carry_4);
                            set_constant_to_l1(slot_88, (uint8_t)((uint8_t)(0)), 1024);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<uint8_t, Position::L1> slot_89 = sh_l1_a0.get(hw2_0a_carry_4);
                        const GMTensor<uint8_t> view_131 = x_shared_e4m3[(row_start_14 * 6144)];
                        gm_to_l1_nd2nz(slot_89, view_131, vm_14, 256, 128, 6144);
                        const Tensor<uint8_t, Position::L1> slot_90 = sh_l1_w0.get(hw2_0a_carry_4);
                        const Tensor<uint8_t, Position::L1> slot_91 = sh_l1_w1.get(hw2_0a_carry_4);
                        if (cmp_40) {
                            const int32_t g_off_10 = p_sh * 256;
                            const int32_t u_off_8 = g_off_10 + 2048;
                            const GMTensor<uint8_t> view_132 = w_sh_fc1_q[(g_off_10 * 6144)];
                            gm_to_l1_nd2nz(slot_90, view_132, 128, 256, 128, 6144);
                            const GMTensor<uint8_t> view_133 = w_sh_fc1_q[(u_off_8 * 6144)];
                            gm_to_l1_nd2nz(slot_91, view_133, 128, 256, 128, 6144);
                        } else {
                            const int32_t sub_64 = mul_23 + -16;
                            const int32_t g_off_11 = sub_64 * 128;
                            const int32_t u_off_9 = p_sh * 256;
                            const GMTensor<uint8_t> view_134 =
                                w_mod_fc1_q[((mod_id_14 * 25165824) + (g_off_11 * 6144))];
                            gm_to_l1_nd2nz(slot_90, view_134, 128, 256, 128, 6144);
                            const GMTensor<uint8_t> view_135 = w_mod_fc1_q[((mod_id_14 * 25165824) + (u_off_9 * 6144))];
                            gm_to_l1_nd2nz(slot_91, view_135, 128, 256, 128, 6144);
                        }
                        const Tensor<uint8_t, Position::L1> slot_92 = sh_l1_a1.get(hw2_0a_carry_4);
                        const Tensor<uint8_t, Position::L1> slot_93 = l1_w1_wide.get(hw2_0a_carry_4);
                        const Tensor<uint8_t, Position::L1> view_136 = l1_w1_wide.get(hw2_0a_carry_4)[32768];
                        if (cmp_41) {
                            const int32_t g_off_12 = add_65 * 128;
                            const int32_t u_off_10 = 2048 + g_off_12;
                            const GMTensor<uint8_t> view_137 = w_sh_fc1_q[(g_off_12 * 6144)];
                            gm_to_l1_nd2nz(slot_92, view_137, 128, 256, 128, 6144);
                            const GMTensor<uint8_t> view_138 = w_sh_fc1_q[(u_off_10 * 6144)];
                            gm_to_l1_nd2nz(view_136, view_138, 128, 256, 128, 6144);
                        } else {
                            const int32_t sub_69 = mul_23 + -15;
                            const int32_t g_off_13 = sub_69 * 128;
                            const int32_t u_off_11 = 2048 + g_off_13;
                            const GMTensor<uint8_t> view_139 =
                                w_mod_fc1_q[((mod_id_14 * 25165824) + (g_off_13 * 6144))];
                            gm_to_l1_nd2nz(slot_92, view_139, 128, 256, 128, 6144);
                            const GMTensor<uint8_t> view_140 =
                                w_mod_fc1_q[((mod_id_14 * 25165824) + (u_off_11 * 6144))];
                            gm_to_l1_nd2nz(view_136, view_140, 128, 256, 128, 6144);
                        }
                        const Tensor<uint8_t, Position::L1> slot_94 = sh_l1_ws1.get(hw2_0a_carry_4);
                        if (cmp_41) {
                            const int32_t u_off_12 = 2048 + (add_65 * 128);
                            const GMTensor<uint8_t> view_141 = w_sh_fc1_s[(u_off_12 * 192)];
                            gm_to_l1_mx_scale_nd2nz(slot_94, view_141, 128, 8, 192);
                        } else {
                            const int32_t sub_73 = mul_23 + -15;
                            const int32_t u_off_13 = 2048 + (sub_73 * 128);
                            const GMTensor<uint8_t> view_142 = w_mod_fc1_s[((mod_id_14 * 786432) + (u_off_13 * 192))];
                            gm_to_l1_mx_scale_nd2nz(slot_94, view_142, 128, 8, 192);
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
                                const Tensor<uint8_t, Position::L1> slot_95 = sh_l1_a0.get(add_80);
                                set_constant_to_l1(slot_95, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const Tensor<uint8_t, Position::L1> slot_96 = sh_l1_a0.get(add_80);
                            const GMTensor<uint8_t> view_143 = x_shared_e4m3[((row_start_14 * 6144) + k_off_1)];
                            gm_to_l1_nd2nz(slot_96, view_143, vm_14, 256, 128, 6144);
                            const Tensor<uint8_t, Position::L1> slot_97 = sh_l1_w0.get(add_80);
                            const Tensor<uint8_t, Position::L1> slot_98 = sh_l1_w1.get(add_80);
                            if (s_even_1 < 16) {
                                const int32_t g_off_14 = p_sh * 256;
                                const int32_t u_off_14 = g_off_14 + 2048;
                                const GMTensor<uint8_t> view_144 = w_sh_fc1_q[((g_off_14 * 6144) + k_off_1)];
                                gm_to_l1_nd2nz(slot_97, view_144, 128, 256, 128, 6144);
                                const GMTensor<uint8_t> view_145 = w_sh_fc1_q[((u_off_14 * 6144) + k_off_1)];
                                gm_to_l1_nd2nz(slot_98, view_145, 128, 256, 128, 6144);
                            } else {
                                const int32_t sub_81 = s_even_1 + -16;
                                const int32_t g_off_15 = sub_81 * 128;
                                const int32_t u_off_15 = p_sh * 256;
                                const GMTensor<uint8_t> view_146 =
                                    w_mod_fc1_q[(((mod_id_14 * 25165824) + (g_off_15 * 6144)) + k_off_1)];
                                gm_to_l1_nd2nz(slot_97, view_146, 128, 256, 128, 6144);
                                const GMTensor<uint8_t> view_147 =
                                    w_mod_fc1_q[(((mod_id_14 * 25165824) + (u_off_15 * 6144)) + k_off_1)];
                                gm_to_l1_nd2nz(slot_98, view_147, 128, 256, 128, 6144);
                            }
                            const Tensor<uint8_t, Position::L1> slot_99 = sh_l1_a1.get(add_80);
                            const Tensor<uint8_t, Position::L1> slot_100 = l1_w1_wide.get(add_80);
                            const Tensor<uint8_t, Position::L1> view_148 = l1_w1_wide.get(add_80)[32768];
                            const bool cmp_48 = s_odd_1 < 16;
                            if (cmp_48) {
                                const int32_t g_off_16 = s_odd_1 * 128;
                                const int32_t u_off_16 = 2048 + g_off_16;
                                const GMTensor<uint8_t> view_149 = w_sh_fc1_q[((g_off_16 * 6144) + k_off_1)];
                                gm_to_l1_nd2nz(slot_99, view_149, 128, 256, 128, 6144);
                                const GMTensor<uint8_t> view_150 = w_sh_fc1_q[((u_off_16 * 6144) + k_off_1)];
                                gm_to_l1_nd2nz(view_148, view_150, 128, 256, 128, 6144);
                            } else {
                                const int32_t sub_90 = s_even_1 + -15;
                                const int32_t g_off_17 = sub_90 * 128;
                                const int32_t u_off_17 = 2048 + g_off_17;
                                const GMTensor<uint8_t> view_151 =
                                    w_mod_fc1_q[(((mod_id_14 * 25165824) + (g_off_17 * 6144)) + k_off_1)];
                                gm_to_l1_nd2nz(slot_99, view_151, 128, 256, 128, 6144);
                                const GMTensor<uint8_t> view_152 =
                                    w_mod_fc1_q[(((mod_id_14 * 25165824) + (u_off_17 * 6144)) + k_off_1)];
                                gm_to_l1_nd2nz(view_148, view_152, 128, 256, 128, 6144);
                            }
                            const Tensor<uint8_t, Position::L1> slot_101 = sh_l1_ws1.get(add_80);
                            const int32_t s_off = add_79 * 8;
                            if (cmp_48) {
                                const int32_t u_off_18 = 2048 + (s_odd_1 * 128);
                                const GMTensor<uint8_t> view_153 = w_sh_fc1_s[((u_off_18 * 192) + s_off)];
                                gm_to_l1_mx_scale_nd2nz(slot_101, view_153, 128, 8, 192);
                            } else {
                                const int32_t sub_97 = s_even_1 + -15;
                                const int32_t u_off_19 = 2048 + (sub_97 * 128);
                                const GMTensor<uint8_t> view_154 =
                                    w_mod_fc1_s[(((mod_id_14 * 786432) + (u_off_19 * 192)) + s_off)];
                                gm_to_l1_mx_scale_nd2nz(slot_101, view_154, 128, 8, 192);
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
                            const Tensor<uint8_t, Position::L1> slot_102 = sh_l1_a0.get(hw2_0a_carry_5);
                            const Tensor<uint8_t, Position::L1> slot_103 = l1_x_lo.slot[0];
                            const Tensor<uint8_t, Position::L1> slot_104 = sh_l1_w0.get(hw2_0a_carry_5);
                            const Tensor<uint8_t, Position::L1> slot_105 = l1_x_lo.slot[1];
                            const Tensor<uint8_t, Position::L1> slot_106 = sh_l1_w1.get(hw2_0a_carry_5);
                            const Tensor<uint8_t, Position::L1> slot_107 = l1_w1_wide.slot[0];
                            const Tensor<uint8_t, Position::L1> view_155 = l1_w1_wide.slot[0];
                            const Tensor<uint8_t, Position::L1> slot_108 = sh_l1_a1.get(hw2_0a_carry_5);
                            const Tensor<uint8_t, Position::L1> slot_109 = l1_w1_wide.slot[1];
                            const Tensor<uint8_t, Position::L1> view_156 = l1_w1_wide.slot[1];
                            const Tensor<uint8_t, Position::L1> slot_110 = l1_w1_wide.get(hw2_0a_carry_5);
                            const Tensor<uint8_t, Position::L1> view_157 = l1_w1_wide.get(hw2_0a_carry_5)[32768];
                            const Tensor<uint8_t, Position::L1> slot_111 = sh_l1_ws1.get(hw2_0a_carry_5);
                            const int32_t mul_29 = kb_cur * 128;
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_3 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_2 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_112 = l0b_w1_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_3 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_113 = l0b_w2_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_3 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_114 = l0b_w2_raw.slot[1];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_2 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_hw2_ready.wait();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_158 = sh_l1_a0.get(hw2_0a_carry_5);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_159 =
                                sh_l1_a0.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a0_3, view_159, slot_103[mul_29], 128, 6144, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_160 = sh_l1_w0.get(hw2_0a_carry_5);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_161 =
                                sh_l1_w0.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_3, view_161, slot_105[mul_29], 128, 6144, 128, 128);
                            ev_l0b0_ready.set();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_162 = sh_l1_w1.get(hw2_0a_carry_5);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_163 =
                                sh_l1_w1.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b1_3, view_163, view_155[mul_29], 128, 6144, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_164 = sh_l1_a1.get(hw2_0a_carry_5);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_165 =
                                sh_l1_a1.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b2_2, view_165, view_156[mul_29], 128, 6144, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_166 = sh_l1_a0.get(hw2_0a_carry_5)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_167 =
                                sh_l1_a0.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[16384];
                            const int32_t add_103 = mul_29 + 64;
                            l1_to_l0_mx<false>(l0a1_2, view_167, slot_103[add_103], 128, 6144, 128, 128);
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
                            const Tensor<uint8_t, Position::L1> view_168 = l1_w1_wide.get(hw2_0a_carry_5)[32768];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_169 =
                                l1_w1_wide.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[32768];
                            l1_to_l0_mx<false>(l0b0_3, view_169, slot_111, 128, 256, 128, 128);
                            ev_l0b0_ready.set();
                            ev_l0b1_ready.wait();
                            if (cmp_51) {
                                mmad_mx(l0c1, l0a0_3, l0b1_3, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c1, l0a0_3, l0b1_3, 128, 128, 128, false);
                            }
                            ev_l0b1_valid.set();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_170 = sh_l1_w0.get(hw2_0a_carry_5)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_171 =
                                sh_l1_w0.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b1_3, view_171, slot_105[add_103], 128, 6144, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            if (cmp_51) {
                                mmad_mx(l0c2, l0a0_3, l0b2_2, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c2, l0a0_3, l0b2_2, 128, 128, 128, false);
                            }
                            ev_l0b2_valid.set();
                            ev_l0b2_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_172 = sh_l1_w1.get(hw2_0a_carry_5)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_173 =
                                sh_l1_w1.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_2, view_173, view_155[add_103], 128, 6144, 128, 128);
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
                            const Tensor<uint8_t, Position::L1> view_174 = sh_l1_a1.get(hw2_0a_carry_5)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_175 =
                                sh_l1_a1.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_3, view_175, view_156[add_103], 128, 6144, 128, 128);
                            ev_l0b0_ready.set();
                            ev_l0ah1_ready.wait();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c0, l0a1_2, l0b1_3, 128, 128, 128, false);
                            ev_l0b1_valid.set();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_176 = l1_w1_wide.get(hw2_0a_carry_5)[49152];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_177 =
                                l1_w1_wide.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[49152];
                            l1_to_l0_mx<false>(l0b1_3, view_177, slot_111[64], 128, 256, 128, 128);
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
                        const Tensor<uint8_t, Position::L1> slot_115 = sh_l1_a0.get(hw2_0a_6);
                        const Tensor<uint8_t, Position::L1> slot_116 = l1_x_lo.slot[0];
                        const Tensor<uint8_t, Position::L1> slot_117 = sh_l1_w0.get(hw2_0a_6);
                        const Tensor<uint8_t, Position::L1> slot_118 = l1_x_lo.slot[1];
                        const Tensor<uint8_t, Position::L1> slot_119 = sh_l1_w1.get(hw2_0a_6);
                        const Tensor<uint8_t, Position::L1> slot_120 = l1_w1_wide.slot[0];
                        const Tensor<uint8_t, Position::L1> view_178 = l1_w1_wide.slot[0];
                        const Tensor<uint8_t, Position::L1> slot_121 = sh_l1_a1.get(hw2_0a_6);
                        const Tensor<uint8_t, Position::L1> slot_122 = l1_w1_wide.slot[1];
                        const Tensor<uint8_t, Position::L1> view_179 = l1_w1_wide.slot[1];
                        const Tensor<uint8_t, Position::L1> slot_123 = l1_w1_wide.get(hw2_0a_6);
                        const Tensor<uint8_t, Position::L1> view_180 = l1_w1_wide.get(hw2_0a_6)[32768];
                        const Tensor<uint8_t, Position::L1> slot_124 = sh_l1_ws1.get(hw2_0a_6);
                        const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_4 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                        const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_3 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                        const Tensor<uint8_t, Position::L0B> slot_125 = l0b_w1_raw.slot[0];
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_4 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                        const Tensor<uint8_t, Position::L0B> slot_126 = l0b_w2_raw.slot[0];
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_4 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                        const Tensor<uint8_t, Position::L0B> slot_127 = l0b_w2_raw.slot[1];
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_3 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                        ev_hw2_ready.wait();
                        ev_l0ah0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_181 = sh_l1_a0.get(hw2_0a_6);
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_182 = sh_l1_a0.get(hw2_0a_6).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0a0_4, view_182, slot_116[2944], 128, 6144, 128, 128);
                        ev_l0ah0_ready.set();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_183 = sh_l1_w0.get(hw2_0a_6);
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_184 = sh_l1_w0.get(hw2_0a_6).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b0_4, view_184, slot_118[2944], 128, 6144, 128, 128);
                        ev_l0b0_ready.set();
                        ev_l0b1_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_185 = sh_l1_w1.get(hw2_0a_6);
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_186 = sh_l1_w1.get(hw2_0a_6).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b1_4, view_186, view_178[2944], 128, 6144, 128, 128);
                        ev_l0b1_ready.set();
                        ev_l0b2_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_187 = sh_l1_a1.get(hw2_0a_6);
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_188 = sh_l1_a1.get(hw2_0a_6).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b2_3, view_188, view_179[2944], 128, 6144, 128, 128);
                        ev_l0b2_ready.set();
                        ev_l0ah1_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_189 = sh_l1_a0.get(hw2_0a_6)[16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_190 =
                            sh_l1_a0.get(hw2_0a_6).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0a1_3, view_190, slot_116[3008], 128, 6144, 128, 128);
                        ev_l0ah1_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b0_ready.wait();
                        mmad_mx(l0c0, l0a0_4, l0b0_4, 128, 128, 128, false);
                        ev_l0b0_valid.set();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_191 = l1_w1_wide.get(hw2_0a_6)[32768];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_192 =
                            l1_w1_wide.get(hw2_0a_6).as<fp8_e4m3fn_t>()[32768];
                        l1_to_l0_mx<false>(l0b0_4, view_192, slot_124, 128, 256, 128, 128);
                        ev_l0b0_ready.set();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c1, l0a0_4, l0b1_4, 128, 128, 128, false);
                        ev_l0b1_valid.set();
                        ev_l0b1_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_193 = sh_l1_w0.get(hw2_0a_6)[16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_194 =
                            sh_l1_w0.get(hw2_0a_6).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0b1_4, view_194, slot_118[3008], 128, 6144, 128, 128);
                        ev_l0b1_ready.set();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c2, l0a0_4, l0b2_3, 128, 128, 128, false);
                        ev_l0b2_valid.set();
                        ev_l0b2_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_195 = sh_l1_w1.get(hw2_0a_6)[16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_196 =
                            sh_l1_w1.get(hw2_0a_6).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0b2_3, view_196, view_178[3008], 128, 6144, 128, 128);
                        ev_l0b2_ready.set();
                        ev_l0b0_ready.wait();
                        mmad_mx(l0c3, l0a0_4, l0b0_4, 128, 128, 128, false);
                        ev_l0ah0_valid.set();
                        ev_l0b0_valid.set();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_197 = sh_l1_a1.get(hw2_0a_6)[16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_198 =
                            sh_l1_a1.get(hw2_0a_6).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0b0_4, view_198, view_179[3008], 128, 6144, 128, 128);
                        ev_l0b0_ready.set();
                        ev_l0ah1_ready.wait();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c0, l0a1_3, l0b1_4, 128, 128, 128, false);
                        ev_l0b1_valid.set();
                        ev_l0b1_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_199 = l1_w1_wide.get(hw2_0a_6)[49152];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_200 =
                            l1_w1_wide.get(hw2_0a_6).as<fp8_e4m3fn_t>()[49152];
                        l1_to_l0_mx<false>(l0b1_4, view_200, slot_124[64], 128, 256, 128, 128);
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
                        const Tensor<bfloat16_t, Position::UB> slot_128 = ub_cv_g.get(gu_beat_0a_carry_3);
                        const int32_t vm_lo_2 = Min(vm_14, 64);
                        const int32_t vm_hi_2 = Max(vm_14 - 64, 0);
                        ev_c0_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> view_201 = ub_cv_g.get(gu_beat_0a_carry_3);
                        const Tensor<float, Position::L0C> view_202 = l0c0;
                        l0c_to_ub(
                            view_201, view_202, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        const bool cmp_55 = vm_hi_2 > 0;
                        if (cmp_55) {
                            const Tensor<bfloat16_t, Position::UB> view_203 = ub_cv_g.get(gu_beat_0a_carry_3);
                            const Tensor<float, Position::L0C> view_204 = l0c0[1024];
                            l0c_to_ub(
                                view_203, view_204, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        }
                        ev_c0_valid.set();
                        ev_c1_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> view_205 = ub_cv_g.get(gu_beat_0a_carry_3)[8192];
                        const Tensor<float, Position::L0C> view_206 = l0c1;
                        l0c_to_ub(
                            view_205, view_206, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        if (cmp_55) {
                            const Tensor<bfloat16_t, Position::UB> view_207 = ub_cv_g.get(gu_beat_0a_carry_3)[8192];
                            const Tensor<float, Position::L0C> view_208 = l0c1[1024];
                            l0c_to_ub(
                                view_207, view_208, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        }
                        ev_c1_valid.set();
                        const Tensor<bfloat16_t, Position::UB> slot_129 = ub_cv_u.get(gu_beat_0a_carry_3);
                        ev_c2_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> view_209 = ub_cv_u.get(gu_beat_0a_carry_3);
                        const Tensor<float, Position::L0C> view_210 = l0c2;
                        l0c_to_ub(
                            view_209, view_210, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        if (cmp_55) {
                            const Tensor<bfloat16_t, Position::UB> view_211 = ub_cv_u.get(gu_beat_0a_carry_3);
                            const Tensor<float, Position::L0C> view_212 = l0c2[1024];
                            l0c_to_ub(
                                view_211, view_212, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        }
                        ev_c2_valid.set();
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> view_213 = ub_cv_u.get(gu_beat_0a_carry_3)[8192];
                        const Tensor<float, Position::L0C> view_214 = l0c3;
                        l0c_to_ub(
                            view_213, view_214, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        if (cmp_55) {
                            const Tensor<bfloat16_t, Position::UB> view_215 = ub_cv_u.get(gu_beat_0a_carry_3)[8192];
                            const Tensor<float, Position::L0C> view_216 = l0c3[1024];
                            l0c_to_ub(
                                view_215, view_216, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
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
    const int32_t idiv_84 = rem_tiles / G;
    const int32_t idiv_85 = rem_tiles % G;
    const bool idiv_86 = idiv_85 != 0;
    const bool idiv_87 = rem_tiles < 0;
    const bool idiv_88 = G < 0;
    const bool idiv_89 = idiv_87 == idiv_88;
    const bool idiv_90 = idiv_86 && idiv_89;
    const int32_t idiv_91 = (idiv_90) ? (1) : (0);
    const int32_t n_my_tiles = idiv_84 + idiv_91;
    const int32_t head0_tiles = meta_out.load(3);
    const bool cmp_212 = H >= 2;
    int32_t enable_online_h0_4_state = 0;
    if (cmp_212) {
        const bool cmp_213 = head0_tiles > 0;
        int32_t enable_online_h0_3_state = 0;
        if (cmp_213) {
            const bool cmp_214 = (total_tiles - head0_tiles) >= G;
            int32_t enable_online_h0_2_state = 0;
            if (cmp_214) {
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
    const int32_t idiv_92 = max_12 / G;
    const int32_t idiv_93 = max_12 % G;
    const bool idiv_94 = idiv_93 != 0;
    const bool idiv_95 = max_12 < 0;
    const bool idiv_96 = G < 0;
    const bool idiv_97 = idiv_95 == idiv_96;
    const bool idiv_98 = idiv_94 && idiv_97;
    const int32_t idiv_99 = (idiv_98) ? (1) : (0);
    const int32_t h0_my_tiles = idiv_92 + idiv_99;
    if (n_my_tiles > 0) {
        const int32_t m0_g0 = tile_sched.load((gid * 4) + 2);
        const int32_t vm_g0 = tile_sched.load((gid * 4) + 3);
        const int32_t x_row_base_w0 = (gid * 2) * 256;
        const int64_t flat_e_0 = (int64_t)(tile_sched.load(gid * 4));
        const int32_t vm0_0 = Min(128, vm_g0);
        const int32_t vm1_0 = Max(0, vm_g0 - 128);
        WAIT_VEC<PIPE_S>(0);
        ev_x_valid.wait();
        if (vm0_0 < 128) {
            const Tensor<uint8_t, Position::L1> slot_252 = l1_x_lo.slot[0];
            set_constant_to_l1(slot_252, (uint8_t)((uint8_t)(0)), 1024);
            const Tensor<uint8_t, Position::L1> slot_253 = sh_l1_w1.slot[0];
            set_constant_to_l1(slot_253, (uint8_t)((uint8_t)(0)), 1024);
            const Tensor<uint8_t, Position::L1> slot_254 = sh_l1_ws1.slot[0];
            set_constant_to_l1(slot_254, (uint8_t)((uint8_t)(0)), 64);
            PipeBarrier<PIPE_MTE2>();
        }
        const Tensor<uint8_t, Position::L1> slot_255 = l1_x_lo.slot[0];
        const GMTensor<uint8_t> view_459 = x_ws[(x_row_base_w0 * 512)];
        gm_to_l1_nd2nz(slot_255, view_459, vm0_0, 256, 128, 512);
        const Tensor<uint8_t, Position::L1> slot_256 = sh_l1_w1.slot[0];
        const GMTensor<uint8_t> view_460 = x_ws[((x_row_base_w0 * 512) + 256)];
        gm_to_l1_nd2nz(slot_256, view_460, vm0_0, 256, 128, 512);
        const Tensor<uint8_t, Position::L1> slot_257 = sh_l1_ws1.slot[0];
        const GMTensor<uint8_t> view_461 = x_scale_ws[(x_row_base_w0 * 16)];
        gm_to_l1_mx_scale_nd2nz(slot_257, view_461, vm0_0, 16, 16);
        if (vm1_0 > 0) {
            if (vm1_0 < 128) {
                const Tensor<uint8_t, Position::L1> slot_258 = l1_x_lo.slot[1];
                set_constant_to_l1(slot_258, (uint8_t)((uint8_t)(0)), 1024);
                const Tensor<uint8_t, Position::L1> slot_259 = sh_l1_w1.slot[1];
                set_constant_to_l1(slot_259, (uint8_t)((uint8_t)(0)), 1024);
                const Tensor<uint8_t, Position::L1> slot_260 = sh_l1_ws1.slot[1];
                set_constant_to_l1(slot_260, (uint8_t)((uint8_t)(0)), 64);
                PipeBarrier<PIPE_MTE2>();
            }
            const Tensor<uint8_t, Position::L1> slot_261 = l1_x_lo.slot[1];
            const int32_t add_306 = x_row_base_w0 + 128;
            const GMTensor<uint8_t> view_462 = x_ws[(add_306 * 512)];
            gm_to_l1_nd2nz(slot_261, view_462, vm1_0, 256, 128, 512);
            const Tensor<uint8_t, Position::L1> slot_262 = sh_l1_w1.slot[1];
            const GMTensor<uint8_t> view_463 = x_ws[((add_306 * 512) + 256)];
            gm_to_l1_nd2nz(slot_262, view_463, vm1_0, 256, 128, 512);
            const Tensor<uint8_t, Position::L1> slot_263 = sh_l1_ws1.slot[1];
            const GMTensor<uint8_t> view_464 = x_scale_ws[(add_306 * 16)];
            gm_to_l1_mx_scale_nd2nz(slot_263, view_464, vm1_0, 16, 16);
        }
        CUBE_READY<PIPE_MTE2>(0);
        ev_x_ready.set();
        ev_w1_g_valid.wait();
        const Tensor<uint8_t, Position::L1> slot_264 = l1_w1_wide.slot[0];
        const GMTensor<uint8_t> view_465 = w_gate_q[(flat_e_0 * 1048576)];
        gm_to_l1_nd2nz(slot_264, view_465, 128, 512, 128, 512);
        const Tensor<uint8_t, Position::L1> slot_265 = l1_w1s.slot[0];
        const GMTensor<uint8_t> view_466 = w_gate_s[(flat_e_0 * 32768)];
        gm_to_l1_mx_scale_nd2nz(slot_265, view_466, 128, 16, 16);
        ev_w1_g_ready.set();
        ev_w1_u_valid.wait();
        const Tensor<uint8_t, Position::L1> slot_266 = l1_w1_wide.slot[1];
        const GMTensor<uint8_t> view_467 = w_up_q[(flat_e_0 * 1048576)];
        gm_to_l1_nd2nz(slot_266, view_467, 128, 512, 128, 512);
        const Tensor<uint8_t, Position::L1> slot_267 = l1_w1s.slot[1];
        const GMTensor<uint8_t> view_468 = w_up_s[(flat_e_0 * 32768)];
        gm_to_l1_mx_scale_nd2nz(slot_267, view_468, 128, 16, 16);
        ev_w1_u_ready.set();
        ev_x_ready.wait();
        ev_l0ax_valid.wait();
        const Tensor<uint8_t, Position::L1> slot_268 = l1_x_lo.slot[0];
        const Tensor<uint8_t, Position::L1> view_469 = l1_x_lo.slot[0];
        const Tensor<fp8_e4m3fn_t, Position::L1> view_470 = l1_x_lo.slot[0].as<fp8_e4m3fn_t>();
        const Tensor<uint8_t, Position::L1> slot_269 = sh_l1_ws1.slot[0];
        l1_to_l0_mx<false>(l0a_x0_k0_e4, view_470, slot_269, 128, 512, 128, 128);
        const Tensor<uint8_t, Position::L1> slot_270 = l1_x_lo.slot[0];
        const Tensor<uint8_t, Position::L1> view_471 = l1_x_lo.slot[0][16384];
        const Tensor<fp8_e4m3fn_t, Position::L1> view_472 = l1_x_lo.slot[0].as<fp8_e4m3fn_t>()[16384];
        const Tensor<uint8_t, Position::L1> slot_271 = sh_l1_ws1.slot[0];
        l1_to_l0_mx<false>(l0a_x0_k1_e4, view_472, slot_271[64], 128, 512, 128, 128);
        ev_l0ax_ready.set();
        ev_w1_g_ready.wait();
        ev_l0b0_valid.wait();
        const Tensor<uint8_t, Position::L1> slot_272 = l1_w1_wide.slot[0];
        const Tensor<uint8_t, Position::L1> view_473 = l1_w1_wide.slot[0];
        const Tensor<fp8_e4m3fn_t, Position::L1> view_474 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>();
        const Tensor<uint8_t, Position::L1> slot_273 = l1_w1s.slot[0];
        l1_to_l0_mx<false>(l0b_w1_e4_0, view_474, slot_273, 128, 512, 128, 128);
        ev_l0b0_ready.set();
        int32_t gu_beat_p1_5_state = 0;
        for (int32_t tile_i = 0; tile_i < n_my_tiles; tile_i += 1) {
            const int32_t gu_beat_p1_carry = (int32_t)(gu_beat_p1_5_state);
            const int32_t tid = gid + (tile_i * G);
            const int32_t vm_65 = tile_sched.load((tid * 4) + 3);
            const bool s0_active_b = (tile_i + 1) < n_my_tiles;
            const int64_t flat_e = (int64_t)(tile_sched.load(tid * 4));
            const int32_t vm0 = Min(128, vm_65);
            const int32_t vm1 = Max(0, vm_65 - 128);
            const bool gmm2_active_b = tile_i >= 1;
            int64_t flat_e_p_2_state = 0LL;
            int32_t h_row_base_r_2_state = 0;
            int32_t m0_p_2_state = 0;
            int32_t vm0_p_2_state = 0;
            int32_t vm1_p_2_state = 0;
            if (gmm2_active_b) {
                const int32_t tid_p = gid + ((tile_i - 1) * G);
                const int64_t flat_e_p_1 = (int64_t)(tile_sched.load(tid_p * 4));
                const int32_t m0_p_1 = tile_sched.load((tid_p * 4) + 2);
                const int32_t vm_p = tile_sched.load((tid_p * 4) + 3);
                const int32_t vm0_p_1 = Min(128, vm_p);
                const int32_t vm1_p_1 = Max(0, vm_p - 128);
                const int32_t h_row_base_r_1 = ((gid * 2) + ((tile_i - 1) & 1)) * 2048;
                flat_e_p_2_state = flat_e_p_1;
                h_row_base_r_2_state = h_row_base_r_1;
                m0_p_2_state = m0_p_1;
                vm0_p_2_state = vm0_p_1;
                vm1_p_2_state = vm1_p_1;
            } else {
                flat_e_p_2_state = 0LL;
                h_row_base_r_2_state = 0;
                m0_p_2_state = 0;
                vm0_p_2_state = 0;
                vm1_p_2_state = 0;
            }
            const int64_t flat_e_p_2 = (int64_t)(flat_e_p_2_state);
            const int32_t h_row_base_r_2 = (int32_t)(h_row_base_r_2_state);
            const int32_t m0_p_2 = (int32_t)(m0_p_2_state);
            const int32_t vm0_p_2 = (int32_t)(vm0_p_2_state);
            const int32_t vm1_p_2 = (int32_t)(vm1_p_2_state);
            const bool vm1_p_pos_b = vm1_p_2 > 0;
            int32_t run_4pass_i_3_state = 0;
            if (gmm2_active_b) {
                int32_t run_4pass_i_2_state = 0;
                if (vm1_p_pos_b) {
                    run_4pass_i_2_state = 1;
                } else {
                    run_4pass_i_2_state = 0;
                }
                run_4pass_i_3_state = (int32_t)(run_4pass_i_2_state);
            } else {
                run_4pass_i_3_state = 0;
            }
            const int32_t run_4pass_i_3 = (int32_t)(run_4pass_i_3_state);
            const bool run_4pass_b = run_4pass_i_3 != 0;
            const int64_t m0_p_64 = (int64_t)(m0_p_2);
            const int64_t m1_p_64 = (int64_t)(m0_p_2 + 128);
            int64_t flat_e_n_2_state = 0LL;
            int32_t vm0_n_2_state = 0;
            int32_t vm1_n_2_state = 0;
            int32_t x_row_base_rn_2_state = 0;
            if (s0_active_b) {
                const int32_t tid_n = gid + ((tile_i + 1) * G);
                const int64_t flat_e_n_1 = (int64_t)(tile_sched.load(tid_n * 4));
                const int32_t vm_n = tile_sched.load((tid_n * 4) + 3);
                const int32_t vm0_n_1 = Min(128, vm_n);
                const int32_t vm1_n_1 = Max(0, vm_n - 128);
                const int32_t x_row_base_rn_1 = ((gid * 2) + ((tile_i + 1) & 1)) * 256;
                flat_e_n_2_state = flat_e_n_1;
                vm0_n_2_state = vm0_n_1;
                vm1_n_2_state = vm1_n_1;
                x_row_base_rn_2_state = x_row_base_rn_1;
            } else {
                flat_e_n_2_state = 0LL;
                vm0_n_2_state = 0;
                vm1_n_2_state = 0;
                x_row_base_rn_2_state = 0;
            }
            const int64_t flat_e_n_2 = (int64_t)(flat_e_n_2_state);
            const int32_t vm0_n_2 = (int32_t)(vm0_n_2_state);
            const int32_t vm1_n_2 = (int32_t)(vm1_n_2_state);
            const int32_t x_row_base_rn_2 = (int32_t)(x_row_base_rn_2_state);
            if (gmm2_active_b) {
                WAIT_VEC<PIPE_S>(2);
            }
            if (run_4pass_b) {
                ev_hw2_valid.wait();
                if (vm0_p_2 < 128) {
                    const Tensor<uint8_t, Position::L1> slot_274 = sh_l1_a0.slot[0];
                    set_constant_to_l1(slot_274, (uint8_t)((uint8_t)(0)), 1024);
                    const Tensor<uint8_t, Position::L1> slot_275 = sh_l1_as0.slot[0];
                    set_constant_to_l1(slot_275, (uint8_t)((uint8_t)(0)), 64);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_276 = sh_l1_a0.slot[0];
                const GMTensor<uint8_t> view_475 = h_ws[(h_row_base_r_2 * 256)];
                gm_to_l1_nd2nz(slot_276, view_475, vm0_p_2, 256, 128, 256);
                const Tensor<uint8_t, Position::L1> slot_277 = sh_l1_as0.slot[0];
                const GMTensor<uint8_t> view_476 = h_scale_ws[(h_row_base_r_2 * 8)];
                gm_to_l1_mx_scale_nd2nz(slot_277, view_476, vm0_p_2, 8, 8);
                if (vm1_p_2 > 0) {
                    if (vm1_p_2 < 128) {
                        const Tensor<uint8_t, Position::L1> slot_278 = sh_l1_a1.slot[0];
                        set_constant_to_l1(slot_278, (uint8_t)((uint8_t)(0)), 1024);
                        const Tensor<uint8_t, Position::L1> slot_279 = sh_l1_as1.slot[0];
                        set_constant_to_l1(slot_279, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_280 = sh_l1_a1.slot[0];
                    const int32_t add_332 = h_row_base_r_2 + 128;
                    const GMTensor<uint8_t> view_477 = h_ws[(add_332 * 256)];
                    gm_to_l1_nd2nz(slot_280, view_477, vm1_p_2, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_281 = sh_l1_as1.slot[0];
                    const GMTensor<uint8_t> view_478 = h_scale_ws[(add_332 * 8)];
                    gm_to_l1_mx_scale_nd2nz(slot_281, view_478, vm1_p_2, 8, 8);
                }
                const Tensor<uint8_t, Position::L1> slot_282 = sh_l1_w0.slot[0];
                const GMTensor<uint8_t> view_479 = w_down_q[(flat_e_p_2 * 1048576)];
                gm_to_l1_nd2nz(slot_282, view_479, 128, 256, 128, 2048);
                const Tensor<uint8_t, Position::L1> slot_283 = sh_l1_ws0.slot[0];
                const GMTensor<uint8_t> view_480 = w_down_s[(flat_e_p_2 * 32768)];
                gm_to_l1_mx_scale_nd2nz(slot_283, view_480, 128, 8, 64);
                ev_hw2_ready.set();
            }
            ev_l0ax_ready.wait();
            if (run_4pass_b) {
                int32_t hw2_p1_1_state = 0;
                for (int32_t j_c = 0; j_c < 15; j_c += 1) {
                    const int32_t hw2_p1_carry = (int32_t)(hw2_p1_1_state);
                    const bool vm1_pos_b = vm1 > 0;
                    const int32_t sw_pass = j_c >> 2;
                    const int32_t sw_k4 = j_c & 3;
                    const int32_t col_cur = sw_pass * 128;
                    const int32_t k8_a = sw_k4 * 2;
                    const int32_t k8_b = k8_a + 1;
                    const int32_t next_col = (j_c + 1) * 128;
                    const int32_t gu_beat = j_c & 1;
                    const Tensor<uint8_t, Position::L1> slot_284 = sh_l1_w1.slot[0];
                    const Tensor<uint8_t, Position::L1> view_481 = sh_l1_w1.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L1> x0_k2_l1 = sh_l1_w1.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_285 = sh_l1_w1.slot[0];
                    const Tensor<uint8_t, Position::L1> view_482 = sh_l1_w1.slot[0][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> x0_k3_l1 = sh_l1_w1.slot[0].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_286 = l1_x_lo.slot[1];
                    const Tensor<uint8_t, Position::L1> view_483 = l1_x_lo.slot[1];
                    const Tensor<fp8_e4m3fn_t, Position::L1> x1_k0_l1 = l1_x_lo.slot[1].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_287 = l1_x_lo.slot[1];
                    const Tensor<uint8_t, Position::L1> view_484 = l1_x_lo.slot[1][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> x1_k1_l1 = l1_x_lo.slot[1].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_288 = sh_l1_w1.slot[1];
                    const Tensor<uint8_t, Position::L1> view_485 = sh_l1_w1.slot[1];
                    const Tensor<fp8_e4m3fn_t, Position::L1> x1_k2_l1 = sh_l1_w1.slot[1].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_289 = sh_l1_w1.slot[1];
                    const Tensor<uint8_t, Position::L1> view_486 = sh_l1_w1.slot[1][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> x1_k3_l1 = sh_l1_w1.slot[1].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> xs0_l1 = sh_l1_ws1.slot[0];
                    const Tensor<uint8_t, Position::L1> xs1_l1 = sh_l1_ws1.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_290 = l1_w1_wide.slot[0];
                    const Tensor<uint8_t, Position::L1> view_487 = l1_w1_wide.slot[0][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> wg_k1_l1 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_291 = l1_w1_wide.slot[0];
                    const Tensor<uint8_t, Position::L1> view_488 = l1_w1_wide.slot[0][32768];
                    const Tensor<fp8_e4m3fn_t, Position::L1> wg_k2_l1 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>()[32768];
                    const Tensor<uint8_t, Position::L1> slot_292 = l1_w1_wide.slot[0];
                    const Tensor<uint8_t, Position::L1> view_489 = l1_w1_wide.slot[0][49152];
                    const Tensor<fp8_e4m3fn_t, Position::L1> wg_k3_l1 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>()[49152];
                    const Tensor<uint8_t, Position::L1> slot_293 = l1_w1_wide.slot[1];
                    const Tensor<uint8_t, Position::L1> view_490 = l1_w1_wide.slot[1];
                    const Tensor<fp8_e4m3fn_t, Position::L1> wu_k0_l1 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_294 = l1_w1_wide.slot[1];
                    const Tensor<uint8_t, Position::L1> view_491 = l1_w1_wide.slot[1][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> wu_k1_l1 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_295 = l1_w1_wide.slot[1];
                    const Tensor<uint8_t, Position::L1> view_492 = l1_w1_wide.slot[1][32768];
                    const Tensor<fp8_e4m3fn_t, Position::L1> wu_k2_l1 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>()[32768];
                    const Tensor<uint8_t, Position::L1> slot_296 = l1_w1_wide.slot[1];
                    const Tensor<uint8_t, Position::L1> view_493 = l1_w1_wide.slot[1][49152];
                    const Tensor<fp8_e4m3fn_t, Position::L1> wu_k3_l1 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>()[49152];
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_k0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                    if (vm1_pos_b) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_e4, x1_k0_l1, xs1_l1, 128, 512, 128, 128);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_297 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_e4_1, wg_k1_l1, slot_297[64], 128, 512, 128, 128);
                    ev_l0b3_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_e4, x1_k1_l1, xs1_l1[64], 128, 512, 128, 128);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_298 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_e4_0, wg_k2_l1, slot_298[128], 128, 512, 128, 128);
                    ev_l0b0_ready.set();
                    const int32_t add_342 = hw2_p1_carry + 1;
                    const int32_t h_row = k8_b * 256;
                    const int32_t ks_off = k8_b * 8;
                    ev_hw2_valid.wait();
                    const bool cmp_227 = vm0_p_2 < 128;
                    if (cmp_227) {
                        const Tensor<uint8_t, Position::L1> slot_299 = sh_l1_a0.get(add_342);
                        set_constant_to_l1(slot_299, (uint8_t)((uint8_t)(0)), 1024);
                        const Tensor<uint8_t, Position::L1> slot_300 = sh_l1_as0.get(add_342);
                        set_constant_to_l1(slot_300, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_301 = sh_l1_a0.get(add_342);
                    const int32_t add_343 = h_row_base_r_2 + h_row;
                    const GMTensor<uint8_t> view_494 = h_ws[(add_343 * 256)];
                    gm_to_l1_nd2nz(slot_301, view_494, vm0_p_2, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_302 = sh_l1_as0.get(add_342);
                    const GMTensor<uint8_t> view_495 = h_scale_ws[(add_343 * 8)];
                    gm_to_l1_mx_scale_nd2nz(slot_302, view_495, vm0_p_2, 8, 8);
                    const bool cmp_228 = vm1_p_2 > 0;
                    if (cmp_228) {
                        if (vm1_p_2 < 128) {
                            const Tensor<uint8_t, Position::L1> slot_303 = sh_l1_a1.get(add_342);
                            set_constant_to_l1(slot_303, (uint8_t)((uint8_t)(0)), 1024);
                            const Tensor<uint8_t, Position::L1> slot_304 = sh_l1_as1.get(add_342);
                            set_constant_to_l1(slot_304, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<uint8_t, Position::L1> slot_305 = sh_l1_a1.get(add_342);
                        const int32_t add_350 = add_343 + 128;
                        const GMTensor<uint8_t> view_496 = h_ws[(add_350 * 256)];
                        gm_to_l1_nd2nz(slot_305, view_496, vm1_p_2, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_306 = sh_l1_as1.get(add_342);
                        const GMTensor<uint8_t> view_497 = h_scale_ws[(add_350 * 8)];
                        gm_to_l1_mx_scale_nd2nz(slot_306, view_497, vm1_p_2, 8, 8);
                    }
                    const Tensor<uint8_t, Position::L1> slot_307 = sh_l1_w0.get(add_342);
                    const int32_t add_359 = col_cur + 128;
                    const GMTensor<uint8_t> view_498 = w_down_q[(((flat_e_p_2 * 1048576) + (col_cur * 2048)) + h_row)];
                    gm_to_l1_nd2nz(slot_307, view_498, 128, 256, 128, 2048);
                    const Tensor<uint8_t, Position::L1> slot_308 = sh_l1_ws0.get(add_342);
                    const GMTensor<uint8_t> view_499 = w_down_s[(((flat_e_p_2 * 32768) + (col_cur * 64)) + ks_off)];
                    gm_to_l1_mx_scale_nd2nz(slot_308, view_499, 128, 8, 64);
                    ev_hw2_ready.set();
                    if (sw_pass == 3) {
                        const bool cmp_231 = sw_k4 == 1;
                        bool choice_3_state = false;
                        if (cmp_231) {
                            choice_3_state = true;
                        } else {
                            choice_3_state = sw_k4 == 3;
                        }
                        const bool choice_3 = (bool)(choice_3_state);
                        if (choice_3) {
                            CUBE_READY<PIPE_MTE2>(2);
                        }
                    }
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_k1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_e4, x0_k2_l1, xs0_l1[128], 128, 512, 128, 128);
                    ev_l0ah0_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_e4, x1_k2_l1, xs1_l1[128], 128, 512, 128, 128);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_309 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_e4_1, wg_k3_l1, slot_309[192], 128, 512, 128, 128);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_310 = l1_w1_wide.slot[0];
                    const GMTensor<uint8_t> view_500 = w_gate_q[((flat_e * 1048576) + (next_col * 512))];
                    gm_to_l1_nd2nz(slot_310, view_500, 128, 512, 128, 512);
                    const Tensor<uint8_t, Position::L1> slot_311 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_501 = w_gate_s[((flat_e * 32768) + (next_col * 16))];
                    gm_to_l1_mx_scale_nd2nz(slot_311, view_501, 128, 16, 16);
                    ev_w1_g_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b0_ready.wait();
                    mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_e4, x0_k3_l1, xs0_l1[192], 128, 512, 128, 128);
                    ev_l0ah0_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_0, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_e4, x1_k3_l1, xs1_l1[192], 128, 512, 128, 128);
                        ev_l0ah1_ready.set();
                    }
                    ev_hw2_ready.wait();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_312 = sh_l1_w0.get(hw2_p1_carry);
                    const Tensor<uint8_t, Position::L1> view_502 = sh_l1_w0.get(hw2_p1_carry);
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_503 = sh_l1_w0.get(hw2_p1_carry).as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_313 = sh_l1_ws0.get(hw2_p1_carry);
                    l1_to_l0_mx<false>(l0b_w2_e4_0, view_503, slot_313, 128, 256, 128, 128);
                    ev_l0b1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    ev_c2_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_314 = ub_cv_g.slot[gu_beat];
                    l0c_to_ub(slot_314, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_l0ah0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_315 = sh_l1_a0.get(hw2_p1_carry);
                    const Tensor<uint8_t, Position::L1> view_504 = sh_l1_a0.get(hw2_p1_carry);
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_505 = sh_l1_a0.get(hw2_p1_carry).as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_316 = sh_l1_as0.get(hw2_p1_carry);
                    l1_to_l0_mx<false>(l0a_d0_e4, view_505, slot_316, 128, 256, 128, 128);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_317 = sh_l1_w0.get(hw2_p1_carry);
                    const Tensor<uint8_t, Position::L1> view_506 = sh_l1_w0.get(hw2_p1_carry)[16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_507 =
                        sh_l1_w0.get(hw2_p1_carry).as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_318 = sh_l1_ws0.get(hw2_p1_carry);
                    l1_to_l0_mx<false>(l0b_w2_e4_1, view_507, slot_318[64], 128, 256, 128, 128);
                    ev_l0b2_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                        ev_c3_ready.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_319 = ub_cv_g.slot[gu_beat];
                        l0c_to_ub(slot_319, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0ah1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_320 = sh_l1_a1.get(hw2_p1_carry);
                    const Tensor<uint8_t, Position::L1> view_508 = sh_l1_a1.get(hw2_p1_carry);
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_509 = sh_l1_a1.get(hw2_p1_carry).as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_321 = sh_l1_as1.get(hw2_p1_carry);
                    l1_to_l0_mx<false>(l0a_d1_e4, view_509, slot_321, 128, 256, 128, 128);
                    ev_l0ah1_ready.set();
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_322 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_e4_0, wu_k0_l1, slot_322, 128, 512, 128, 128);
                    ev_l0b0_ready.set();
                    ev_c0_valid.wait();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    const bool cmp_233 = sw_k4 == 0;
                    if (cmp_233) {
                        mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_0, 128, 128, 128, true);
                    } else {
                        mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_0, 128, 128, 128, false);
                    }
                    ev_l0ah0_valid.set();
                    ev_l0ah0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_323 = sh_l1_a0.get(hw2_p1_carry);
                    const Tensor<uint8_t, Position::L1> view_510 = sh_l1_a0.get(hw2_p1_carry)[16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_511 =
                        sh_l1_a0.get(hw2_p1_carry).as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_324 = sh_l1_as0.get(hw2_p1_carry);
                    l1_to_l0_mx<false>(l0a_d0_e4, view_511, slot_324[64], 128, 256, 128, 128);
                    ev_l0ah0_ready.set();
                    ev_c1_valid.wait();
                    ev_l0ah1_ready.wait();
                    if (cmp_233) {
                        mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_0, 128, 128, 128, true);
                    } else {
                        mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_0, 128, 128, 128, false);
                    }
                    ev_l0ah1_valid.set();
                    ev_l0b1_valid.set();
                    ev_l0ah1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_325 = sh_l1_a1.get(hw2_p1_carry);
                    const Tensor<uint8_t, Position::L1> view_512 = sh_l1_a1.get(hw2_p1_carry)[16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_513 =
                        sh_l1_a1.get(hw2_p1_carry).as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_326 = sh_l1_as1.get(hw2_p1_carry);
                    l1_to_l0_mx<false>(l0a_d1_e4, view_513, slot_326[64], 128, 256, 128, 128);
                    ev_hw2_valid.set();
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_1, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_1, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                    ev_l0b2_valid.set();
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_k0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                    if (vm1_pos_b) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_e4, x1_k0_l1, xs1_l1, 128, 512, 128, 128);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_327 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_e4_1, wu_k1_l1, slot_327[64], 128, 512, 128, 128);
                    ev_l0b3_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_e4, x1_k1_l1, xs1_l1[64], 128, 512, 128, 128);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_328 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_e4_0, wu_k2_l1, slot_328[128], 128, 512, 128, 128);
                    ev_l0b0_ready.set();
                    if (j_c == 1) {
                        WAIT_VEC<PIPE_S>(2);
                    }
                    const int32_t nxt_k8_d = k8_a + 2;
                    const bool cmp_236 = sw_k4 == 3;
                    int32_t nxt_col_d_1_state = 0;
                    int32_t nxt_k8_d_2_state = 0;
                    if (cmp_236) {
                        nxt_col_d_1_state = add_359;
                        nxt_k8_d_2_state = 0;
                    } else {
                        nxt_col_d_1_state = col_cur;
                        nxt_k8_d_2_state = nxt_k8_d;
                    }
                    const int32_t nxt_col_d_1 = (int32_t)(nxt_col_d_1_state);
                    const int32_t nxt_k8_d_2 = (int32_t)(nxt_k8_d_2_state);
                    const int32_t add_365 = hw2_p1_carry + 2;
                    const int32_t h_row_1 = nxt_k8_d_2 * 256;
                    const int32_t ks_off_1 = nxt_k8_d_2 * 8;
                    ev_hw2_valid.wait();
                    if (cmp_227) {
                        const Tensor<uint8_t, Position::L1> slot_329 = sh_l1_a0.get(add_365);
                        set_constant_to_l1(slot_329, (uint8_t)((uint8_t)(0)), 1024);
                        const Tensor<uint8_t, Position::L1> slot_330 = sh_l1_as0.get(add_365);
                        set_constant_to_l1(slot_330, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_331 = sh_l1_a0.get(add_365);
                    const int32_t add_366 = h_row_base_r_2 + h_row_1;
                    const GMTensor<uint8_t> view_514 = h_ws[(add_366 * 256)];
                    gm_to_l1_nd2nz(slot_331, view_514, vm0_p_2, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_332 = sh_l1_as0.get(add_365);
                    const GMTensor<uint8_t> view_515 = h_scale_ws[(add_366 * 8)];
                    gm_to_l1_mx_scale_nd2nz(slot_332, view_515, vm0_p_2, 8, 8);
                    if (cmp_228) {
                        if (vm1_p_2 < 128) {
                            const Tensor<uint8_t, Position::L1> slot_333 = sh_l1_a1.get(add_365);
                            set_constant_to_l1(slot_333, (uint8_t)((uint8_t)(0)), 1024);
                            const Tensor<uint8_t, Position::L1> slot_334 = sh_l1_as1.get(add_365);
                            set_constant_to_l1(slot_334, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<uint8_t, Position::L1> slot_335 = sh_l1_a1.get(add_365);
                        const int32_t add_373 = add_366 + 128;
                        const GMTensor<uint8_t> view_516 = h_ws[(add_373 * 256)];
                        gm_to_l1_nd2nz(slot_335, view_516, vm1_p_2, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_336 = sh_l1_as1.get(add_365);
                        const GMTensor<uint8_t> view_517 = h_scale_ws[(add_373 * 8)];
                        gm_to_l1_mx_scale_nd2nz(slot_336, view_517, vm1_p_2, 8, 8);
                    }
                    const Tensor<uint8_t, Position::L1> slot_337 = sh_l1_w0.get(add_365);
                    const GMTensor<uint8_t> view_518 =
                        w_down_q[(((flat_e_p_2 * 1048576) + (nxt_col_d_1 * 2048)) + h_row_1)];
                    gm_to_l1_nd2nz(slot_337, view_518, 128, 256, 128, 2048);
                    const Tensor<uint8_t, Position::L1> slot_338 = sh_l1_ws0.get(add_365);
                    const GMTensor<uint8_t> view_519 =
                        w_down_s[(((flat_e_p_2 * 32768) + (nxt_col_d_1 * 64)) + ks_off_1)];
                    gm_to_l1_mx_scale_nd2nz(slot_338, view_519, 128, 8, 64);
                    ev_hw2_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_k1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_e4, x0_k2_l1, xs0_l1[128], 128, 512, 128, 128);
                    ev_l0ah0_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_e4, x1_k2_l1, xs1_l1[128], 128, 512, 128, 128);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_339 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_e4_1, wu_k3_l1, slot_339[192], 128, 512, 128, 128);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_340 = l1_w1_wide.slot[1];
                    const GMTensor<uint8_t> view_520 = w_up_q[((flat_e * 1048576) + (next_col * 512))];
                    gm_to_l1_nd2nz(slot_340, view_520, 128, 512, 128, 512);
                    const Tensor<uint8_t, Position::L1> slot_341 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_521 = w_up_s[((flat_e * 32768) + (next_col * 16))];
                    gm_to_l1_mx_scale_nd2nz(slot_341, view_521, 128, 16, 16);
                    ev_w1_u_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b0_ready.wait();
                    mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_e4, x0_k3_l1, xs0_l1[192], 128, 512, 128, 128);
                    ev_l0ah0_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_0, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_e4, x1_k3_l1, xs1_l1[192], 128, 512, 128, 128);
                        ev_l0ah1_ready.set();
                    }
                    ev_hw2_ready.wait();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_342 = sh_l1_w0.get(add_342);
                    const Tensor<uint8_t, Position::L1> view_522 = sh_l1_w0.get(add_342);
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_523 = sh_l1_w0.get(add_342).as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_343 = sh_l1_ws0.get(add_342);
                    l1_to_l0_mx<false>(l0b_w2_e4_0, view_523, slot_343, 128, 256, 128, 128);
                    ev_l0b1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_344 = ub_cv_u.slot[gu_beat];
                    l0c_to_ub(slot_344, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    ev_l0ah0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_345 = sh_l1_a0.get(add_342);
                    const Tensor<uint8_t, Position::L1> view_524 = sh_l1_a0.get(add_342);
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_525 = sh_l1_a0.get(add_342).as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_346 = sh_l1_as0.get(add_342);
                    l1_to_l0_mx<false>(l0a_d0_e4, view_525, slot_346, 128, 256, 128, 128);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_347 = sh_l1_w0.get(add_342);
                    const Tensor<uint8_t, Position::L1> view_526 = sh_l1_w0.get(add_342)[16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_527 = sh_l1_w0.get(add_342).as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_348 = sh_l1_ws0.get(add_342);
                    l1_to_l0_mx<false>(l0b_w2_e4_1, view_527, slot_348[64], 128, 256, 128, 128);
                    ev_l0b2_ready.set();
                    if (vm1_pos_b) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                        ev_c3_ready.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_349 = ub_cv_u.slot[gu_beat];
                        l0c_to_ub(slot_349, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    ev_l0ah1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_350 = sh_l1_a1.get(add_342);
                    const Tensor<uint8_t, Position::L1> view_528 = sh_l1_a1.get(add_342);
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_529 = sh_l1_a1.get(add_342).as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_351 = sh_l1_as1.get(add_342);
                    l1_to_l0_mx<false>(l0a_d1_e4, view_529, slot_351, 128, 256, 128, 128);
                    ev_l0ah1_ready.set();
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_352 = l1_w1_wide.slot[0];
                    const Tensor<uint8_t, Position::L1> view_530 = l1_w1_wide.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_531 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_353 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_e4_0, view_531, slot_353, 128, 512, 128, 128);
                    ev_l0b0_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_0, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_354 = sh_l1_a0.get(add_342);
                    const Tensor<uint8_t, Position::L1> view_532 = sh_l1_a0.get(add_342)[16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_533 = sh_l1_a0.get(add_342).as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_355 = sh_l1_as0.get(add_342);
                    l1_to_l0_mx<false>(l0a_d0_e4, view_533, slot_355[64], 128, 256, 128, 128);
                    ev_l0ah0_ready.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_0, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                    ev_l0b1_valid.set();
                    ev_l0ah1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_356 = sh_l1_a1.get(add_342);
                    const Tensor<uint8_t, Position::L1> view_534 = sh_l1_a1.get(add_342)[16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_535 = sh_l1_a1.get(add_342).as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_357 = sh_l1_as1.get(add_342);
                    l1_to_l0_mx<false>(l0a_d1_e4, view_535, slot_357[64], 128, 256, 128, 128);
                    ev_hw2_valid.set();
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_1, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    if (cmp_236) {
                        ev_c0_ready.set();
                        ev_c0_ready.wait();
                        const GMTensor<bfloat16_t> view_536 = sorted_output[((m0_p_64 * 512) + col_cur)];
                        l0c_to_gm_nz2nd(view_536, l0c0, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                        ev_c0_valid.set();
                    } else {
                        ev_c0_valid.set();
                    }
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_1, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                    ev_l0b2_valid.set();
                    if (cmp_236) {
                        ev_c1_ready.set();
                        ev_c1_ready.wait();
                        const GMTensor<bfloat16_t> view_537 = sorted_output[((m1_p_64 * 512) + col_cur)];
                        l0c_to_gm_nz2nd(view_537, l0c1, vm1_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                        ev_c1_valid.set();
                    } else {
                        ev_c1_valid.set();
                    }
                    hw2_p1_1_state = add_365;
                }
                const bool vm1_pos_b_1 = vm1 > 0;
                const Tensor<uint8_t, Position::L1> slot_358 = sh_l1_w1.slot[0];
                const Tensor<uint8_t, Position::L1> view_538 = sh_l1_w1.slot[0];
                const Tensor<fp8_e4m3fn_t, Position::L1> x0_k2_l1_1 = sh_l1_w1.slot[0].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_359 = sh_l1_w1.slot[0];
                const Tensor<uint8_t, Position::L1> view_539 = sh_l1_w1.slot[0][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> x0_k3_l1_1 = sh_l1_w1.slot[0].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_360 = l1_x_lo.slot[1];
                const Tensor<uint8_t, Position::L1> view_540 = l1_x_lo.slot[1];
                const Tensor<fp8_e4m3fn_t, Position::L1> x1_k0_l1_1 = l1_x_lo.slot[1].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_361 = l1_x_lo.slot[1];
                const Tensor<uint8_t, Position::L1> view_541 = l1_x_lo.slot[1][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> x1_k1_l1_1 = l1_x_lo.slot[1].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_362 = sh_l1_w1.slot[1];
                const Tensor<uint8_t, Position::L1> view_542 = sh_l1_w1.slot[1];
                const Tensor<fp8_e4m3fn_t, Position::L1> x1_k2_l1_1 = sh_l1_w1.slot[1].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_363 = sh_l1_w1.slot[1];
                const Tensor<uint8_t, Position::L1> view_543 = sh_l1_w1.slot[1][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> x1_k3_l1_1 = sh_l1_w1.slot[1].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> xs0_l1_1 = sh_l1_ws1.slot[0];
                const Tensor<uint8_t, Position::L1> xs1_l1_1 = sh_l1_ws1.slot[1];
                const Tensor<uint8_t, Position::L1> slot_364 = l1_w1_wide.slot[0];
                const Tensor<uint8_t, Position::L1> view_544 = l1_w1_wide.slot[0][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> wg_k1_l1_1 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_365 = l1_w1_wide.slot[0];
                const Tensor<uint8_t, Position::L1> view_545 = l1_w1_wide.slot[0][32768];
                const Tensor<fp8_e4m3fn_t, Position::L1> wg_k2_l1_1 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>()[32768];
                const Tensor<uint8_t, Position::L1> slot_366 = l1_w1_wide.slot[0];
                const Tensor<uint8_t, Position::L1> view_546 = l1_w1_wide.slot[0][49152];
                const Tensor<fp8_e4m3fn_t, Position::L1> wg_k3_l1_1 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>()[49152];
                const Tensor<uint8_t, Position::L1> slot_367 = l1_w1_wide.slot[1];
                const Tensor<uint8_t, Position::L1> view_547 = l1_w1_wide.slot[1];
                const Tensor<fp8_e4m3fn_t, Position::L1> wu_k0_l1_1 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_368 = l1_w1_wide.slot[1];
                const Tensor<uint8_t, Position::L1> view_548 = l1_w1_wide.slot[1][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> wu_k1_l1_1 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_369 = l1_w1_wide.slot[1];
                const Tensor<uint8_t, Position::L1> view_549 = l1_w1_wide.slot[1][32768];
                const Tensor<fp8_e4m3fn_t, Position::L1> wu_k2_l1_1 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>()[32768];
                const Tensor<uint8_t, Position::L1> slot_370 = l1_w1_wide.slot[1];
                const Tensor<uint8_t, Position::L1> view_550 = l1_w1_wide.slot[1][49152];
                const Tensor<fp8_e4m3fn_t, Position::L1> wu_k3_l1_1 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>()[49152];
                ev_l0b0_ready.wait();
                ev_c2_valid.wait();
                mmad_mx(l0c2, l0a_x0_k0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                if (vm1_pos_b_1) {
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_e4, x1_k0_l1_1, xs1_l1_1, 128, 512, 128, 128);
                    ev_l0ah0_ready.set();
                }
                ev_l0b3_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_371 = l1_w1s.slot[0];
                l1_to_l0_mx<false>(l0b_w1_e4_1, wg_k1_l1_1, slot_371[64], 128, 512, 128, 128);
                ev_l0b3_ready.set();
                if (vm1_pos_b_1) {
                    ev_l0ah0_ready.wait();
                    ev_c3_valid.wait();
                    mmad_mx(l0c3, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                    ev_l0ah0_valid.set();
                }
                ev_l0b0_valid.set();
                if (vm1_pos_b_1) {
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_e4, x1_k1_l1_1, xs1_l1_1[64], 128, 512, 128, 128);
                    ev_l0ah1_ready.set();
                }
                ev_l0b0_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_372 = l1_w1s.slot[0];
                l1_to_l0_mx<false>(l0b_w1_e4_0, wg_k2_l1_1, slot_372[128], 128, 512, 128, 128);
                ev_l0b0_ready.set();
                ev_hw2_valid.wait();
                if (vm0_p_2 < 128) {
                    const Tensor<uint8_t, Position::L1> slot_373 = sh_l1_a0.slot[1];
                    set_constant_to_l1(slot_373, (uint8_t)((uint8_t)(0)), 1024);
                    const Tensor<uint8_t, Position::L1> slot_374 = sh_l1_as0.slot[1];
                    set_constant_to_l1(slot_374, (uint8_t)((uint8_t)(0)), 64);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_375 = sh_l1_a0.slot[1];
                const int32_t add_393 = h_row_base_r_2 + 1792;
                const GMTensor<uint8_t> view_551 = h_ws[(add_393 * 256)];
                gm_to_l1_nd2nz(slot_375, view_551, vm0_p_2, 256, 128, 256);
                const Tensor<uint8_t, Position::L1> slot_376 = sh_l1_as0.slot[1];
                const GMTensor<uint8_t> view_552 = h_scale_ws[(add_393 * 8)];
                gm_to_l1_mx_scale_nd2nz(slot_376, view_552, vm0_p_2, 8, 8);
                if (vm1_p_2 > 0) {
                    if (vm1_p_2 < 128) {
                        const Tensor<uint8_t, Position::L1> slot_377 = sh_l1_a1.slot[1];
                        set_constant_to_l1(slot_377, (uint8_t)((uint8_t)(0)), 1024);
                        const Tensor<uint8_t, Position::L1> slot_378 = sh_l1_as1.slot[1];
                        set_constant_to_l1(slot_378, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_379 = sh_l1_a1.slot[1];
                    const int32_t add_400 = add_393 + 128;
                    const GMTensor<uint8_t> view_553 = h_ws[(add_400 * 256)];
                    gm_to_l1_nd2nz(slot_379, view_553, vm1_p_2, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_380 = sh_l1_as1.slot[1];
                    const GMTensor<uint8_t> view_554 = h_scale_ws[(add_400 * 8)];
                    gm_to_l1_mx_scale_nd2nz(slot_380, view_554, vm1_p_2, 8, 8);
                }
                const Tensor<uint8_t, Position::L1> slot_381 = sh_l1_w0.slot[1];
                const GMTensor<uint8_t> view_555 = w_down_q[(((flat_e_p_2 * 1048576) + 786432) + 1792)];
                gm_to_l1_nd2nz(slot_381, view_555, 128, 256, 128, 2048);
                const Tensor<uint8_t, Position::L1> slot_382 = sh_l1_ws0.slot[1];
                const GMTensor<uint8_t> view_556 = w_down_s[(((flat_e_p_2 * 32768) + 24576) + 56)];
                gm_to_l1_mx_scale_nd2nz(slot_382, view_556, 128, 8, 64);
                ev_hw2_ready.set();
                CUBE_READY<PIPE_MTE2>(2);
                ev_l0b3_ready.wait();
                mmad_mx(l0c2, l0a_x0_k1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_e4, x0_k2_l1_1, xs0_l1_1[128], 128, 512, 128, 128);
                ev_l0ah0_ready.set();
                if (vm1_pos_b_1) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                }
                ev_l0b3_valid.set();
                if (vm1_pos_b_1) {
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_e4, x1_k2_l1_1, xs1_l1_1[128], 128, 512, 128, 128);
                    ev_l0ah1_ready.set();
                }
                ev_l0b3_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_383 = l1_w1s.slot[0];
                l1_to_l0_mx<false>(l0b_w1_e4_1, wg_k3_l1_1, slot_383[192], 128, 512, 128, 128);
                ev_w1_g_valid.set();
                ev_l0b3_ready.set();
                if (s0_active_b) {
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_384 = l1_w1_wide.slot[0];
                    const GMTensor<uint8_t> view_557 = w_gate_q[(flat_e_n_2 * 1048576)];
                    gm_to_l1_nd2nz(slot_384, view_557, 128, 512, 128, 512);
                    const Tensor<uint8_t, Position::L1> slot_385 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_558 = w_gate_s[(flat_e_n_2 * 32768)];
                    gm_to_l1_mx_scale_nd2nz(slot_385, view_558, 128, 16, 16);
                    ev_w1_g_ready.set();
                } else {
                    ev_w1_g_valid.wait();
                    ev_w1_g_ready.set();
                }
                ev_l0ah0_ready.wait();
                ev_l0b0_ready.wait();
                mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_e4, x0_k3_l1_1, xs0_l1_1[192], 128, 512, 128, 128);
                ev_l0ah0_ready.set();
                if (vm1_pos_b_1) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_0, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                }
                ev_l0b0_valid.set();
                if (vm1_pos_b_1) {
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_e4, x1_k3_l1_1, xs1_l1_1[192], 128, 512, 128, 128);
                    ev_l0ah1_ready.set();
                }
                ev_hw2_ready.wait();
                ev_l0b1_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_386 = sh_l1_w0.slot[0];
                const Tensor<uint8_t, Position::L1> view_559 = sh_l1_w0.slot[0];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_560 = sh_l1_w0.slot[0].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_387 = sh_l1_ws0.slot[0];
                l1_to_l0_mx<false>(l0b_w2_e4_0, view_560, slot_387, 128, 256, 128, 128);
                ev_l0b1_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b3_ready.wait();
                mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_1, 128, 128, 128, false);
                ev_l0ah0_valid.set();
                ev_c2_ready.set();
                WAIT_VEC<PIPE_S>(1);
                ev_c2_ready.wait();
                const Tensor<bfloat16_t, Position::UB> slot_388 = ub_cv_g.slot[1];
                l0c_to_ub(slot_388, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                ev_c2_valid.set();
                ev_l0ah0_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_389 = sh_l1_a0.slot[0];
                const Tensor<uint8_t, Position::L1> view_561 = sh_l1_a0.slot[0];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_562 = sh_l1_a0.slot[0].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_390 = sh_l1_as0.slot[0];
                l1_to_l0_mx<false>(l0a_d0_e4, view_562, slot_390, 128, 256, 128, 128);
                ev_l0ah0_ready.set();
                ev_l0b2_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_391 = sh_l1_w0.slot[0];
                const Tensor<uint8_t, Position::L1> view_563 = sh_l1_w0.slot[0][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_564 = sh_l1_w0.slot[0].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_392 = sh_l1_ws0.slot[0];
                l1_to_l0_mx<false>(l0b_w2_e4_1, view_564, slot_392[64], 128, 256, 128, 128);
                ev_l0b2_ready.set();
                if (vm1_pos_b_1) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                    ev_c3_ready.set();
                }
                ev_l0b3_valid.set();
                if (vm1_pos_b_1) {
                    ev_c3_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_393 = ub_cv_g.slot[1];
                    l0c_to_ub(slot_393, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    ev_c3_valid.set();
                }
                ev_l0ah1_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_394 = sh_l1_a1.slot[0];
                const Tensor<uint8_t, Position::L1> view_565 = sh_l1_a1.slot[0];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_566 = sh_l1_a1.slot[0].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_395 = sh_l1_as1.slot[0];
                l1_to_l0_mx<false>(l0a_d1_e4, view_566, slot_395, 128, 256, 128, 128);
                ev_l0ah1_ready.set();
                ev_w1_u_ready.wait();
                ev_l0b0_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_396 = l1_w1s.slot[1];
                l1_to_l0_mx<false>(l0b_w1_e4_0, wu_k0_l1_1, slot_396, 128, 512, 128, 128);
                ev_l0b0_ready.set();
                ev_c0_valid.wait();
                ev_l0ah0_ready.wait();
                ev_l0b1_ready.wait();
                mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_0, 128, 128, 128, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_397 = sh_l1_a0.slot[0];
                const Tensor<uint8_t, Position::L1> view_567 = sh_l1_a0.slot[0][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_568 = sh_l1_a0.slot[0].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_398 = sh_l1_as0.slot[0];
                l1_to_l0_mx<false>(l0a_d0_e4, view_568, slot_398[64], 128, 256, 128, 128);
                ev_l0ah0_ready.set();
                ev_c1_valid.wait();
                ev_l0ah1_ready.wait();
                mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_0, 128, 128, 128, false);
                ev_l0ah1_valid.set();
                ev_l0b1_valid.set();
                ev_l0ah1_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_399 = sh_l1_a1.slot[0];
                const Tensor<uint8_t, Position::L1> view_569 = sh_l1_a1.slot[0][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_570 = sh_l1_a1.slot[0].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_400 = sh_l1_as1.slot[0];
                l1_to_l0_mx<false>(l0a_d1_e4, view_570, slot_400[64], 128, 256, 128, 128);
                ev_hw2_valid.set();
                ev_l0ah1_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b2_ready.wait();
                mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_1, 128, 128, 128, false);
                ev_l0ah0_valid.set();
                ev_l0ah1_ready.wait();
                mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_1, 128, 128, 128, false);
                ev_l0ah1_valid.set();
                ev_l0b2_valid.set();
                ev_l0b0_ready.wait();
                ev_c2_valid.wait();
                mmad_mx(l0c2, l0a_x0_k0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                if (vm1_pos_b_1) {
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_e4, x1_k0_l1_1, xs1_l1_1, 128, 512, 128, 128);
                    ev_l0ah0_ready.set();
                }
                ev_l0b3_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_401 = l1_w1s.slot[1];
                l1_to_l0_mx<false>(l0b_w1_e4_1, wu_k1_l1_1, slot_401[64], 128, 512, 128, 128);
                ev_l0b3_ready.set();
                if (vm1_pos_b_1) {
                    ev_l0ah0_ready.wait();
                    ev_c3_valid.wait();
                    mmad_mx(l0c3, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                    ev_l0ah0_valid.set();
                }
                ev_l0b0_valid.set();
                if (vm1_pos_b_1) {
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_e4, x1_k1_l1_1, xs1_l1_1[64], 128, 512, 128, 128);
                    ev_l0ah1_ready.set();
                }
                ev_l0b0_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_402 = l1_w1s.slot[1];
                l1_to_l0_mx<false>(l0b_w1_e4_0, wu_k2_l1_1, slot_402[128], 128, 512, 128, 128);
                ev_l0b0_ready.set();
                ev_xlo_valid.set();
                if (s0_active_b) {
                    WAIT_VEC<PIPE_S>(0);
                    ev_xlo_valid.wait();
                    if (vm0_n_2 < 128) {
                        const Tensor<uint8_t, Position::L1> slot_403 = l1_x_lo.slot[0];
                        set_constant_to_l1(slot_403, (uint8_t)((uint8_t)(0)), 1024);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_404 = l1_x_lo.slot[0];
                    const GMTensor<uint8_t> view_571 = x_ws[(x_row_base_rn_2 * 512)];
                    gm_to_l1_nd2nz(slot_404, view_571, vm0_n_2, 256, 128, 512);
                    if (vm1_n_2 > 0) {
                        if (vm1_n_2 < 128) {
                            const Tensor<uint8_t, Position::L1> slot_405 = l1_x_lo.slot[1];
                            set_constant_to_l1(slot_405, (uint8_t)((uint8_t)(0)), 1024);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<uint8_t, Position::L1> slot_406 = l1_x_lo.slot[1];
                        const GMTensor<uint8_t> view_572 = x_ws[((x_row_base_rn_2 + 128) * 512)];
                        gm_to_l1_nd2nz(slot_406, view_572, vm1_n_2, 256, 128, 512);
                    }
                } else {
                    ev_xlo_valid.wait();
                }
                ev_l0b3_ready.wait();
                mmad_mx(l0c2, l0a_x0_k1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                ev_l0ax_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_e4, x0_k2_l1_1, xs0_l1_1[128], 128, 512, 128, 128);
                ev_l0ah0_ready.set();
                if (vm1_pos_b_1) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                }
                ev_l0b3_valid.set();
                if (vm1_pos_b_1) {
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_e4, x1_k2_l1_1, xs1_l1_1[128], 128, 512, 128, 128);
                    ev_l0ah1_ready.set();
                }
                ev_l0b3_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_407 = l1_w1s.slot[1];
                l1_to_l0_mx<false>(l0b_w1_e4_1, wu_k3_l1_1, slot_407[192], 128, 512, 128, 128);
                ev_w1_u_valid.set();
                ev_l0b3_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b0_ready.wait();
                mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_e4, x0_k3_l1_1, xs0_l1_1[192], 128, 512, 128, 128);
                ev_l0ah0_ready.set();
                if (vm1_pos_b_1) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_0, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                }
                ev_l0b0_valid.set();
                if (vm1_pos_b_1) {
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_e4, x1_k3_l1_1, xs1_l1_1[192], 128, 512, 128, 128);
                    ev_l0ah1_ready.set();
                }
                ev_x_valid.set();
                if (s0_active_b) {
                    ev_x_valid.wait();
                    if (vm0_n_2 < 128) {
                        const Tensor<uint8_t, Position::L1> slot_408 = sh_l1_w1.slot[0];
                        set_constant_to_l1(slot_408, (uint8_t)((uint8_t)(0)), 1024);
                        const Tensor<uint8_t, Position::L1> slot_409 = sh_l1_ws1.slot[0];
                        set_constant_to_l1(slot_409, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_410 = sh_l1_w1.slot[0];
                    const GMTensor<uint8_t> view_573 = x_ws[((x_row_base_rn_2 * 512) + 256)];
                    gm_to_l1_nd2nz(slot_410, view_573, vm0_n_2, 256, 128, 512);
                    const Tensor<uint8_t, Position::L1> slot_411 = sh_l1_ws1.slot[0];
                    const GMTensor<uint8_t> view_574 = x_scale_ws[(x_row_base_rn_2 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_411, view_574, vm0_n_2, 16, 16);
                    if (vm1_n_2 > 0) {
                        if (vm1_n_2 < 128) {
                            const Tensor<uint8_t, Position::L1> slot_412 = sh_l1_w1.slot[1];
                            set_constant_to_l1(slot_412, (uint8_t)((uint8_t)(0)), 1024);
                            const Tensor<uint8_t, Position::L1> slot_413 = sh_l1_ws1.slot[1];
                            set_constant_to_l1(slot_413, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<uint8_t, Position::L1> slot_414 = sh_l1_w1.slot[1];
                        const int32_t add_415 = x_row_base_rn_2 + 128;
                        const GMTensor<uint8_t> view_575 = x_ws[((add_415 * 512) + 256)];
                        gm_to_l1_nd2nz(slot_414, view_575, vm1_n_2, 256, 128, 512);
                        const Tensor<uint8_t, Position::L1> slot_415 = sh_l1_ws1.slot[1];
                        const GMTensor<uint8_t> view_576 = x_scale_ws[(add_415 * 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_415, view_576, vm1_n_2, 16, 16);
                    }
                    CUBE_READY<PIPE_MTE2>(0);
                    ev_x_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_416 = l1_w1_wide.slot[1];
                    const GMTensor<uint8_t> view_577 = w_up_q[(flat_e_n_2 * 1048576)];
                    gm_to_l1_nd2nz(slot_416, view_577, 128, 512, 128, 512);
                    const Tensor<uint8_t, Position::L1> slot_417 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_578 = w_up_s[(flat_e_n_2 * 32768)];
                    gm_to_l1_mx_scale_nd2nz(slot_417, view_578, 128, 16, 16);
                    ev_w1_u_ready.set();
                } else {
                    ev_x_valid.wait();
                    ev_x_ready.set();
                    ev_w1_u_valid.wait();
                    ev_w1_u_ready.set();
                }
                ev_hw2_ready.wait();
                ev_l0b1_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_418 = sh_l1_w0.slot[1];
                const Tensor<uint8_t, Position::L1> view_579 = sh_l1_w0.slot[1];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_580 = sh_l1_w0.slot[1].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_419 = sh_l1_ws0.slot[1];
                l1_to_l0_mx<false>(l0b_w2_e4_0, view_580, slot_419, 128, 256, 128, 128);
                ev_l0b1_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b3_ready.wait();
                mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_1, 128, 128, 128, false);
                ev_l0ah0_valid.set();
                ev_c2_ready.set();
                ev_c2_ready.wait();
                const Tensor<bfloat16_t, Position::UB> slot_420 = ub_cv_u.slot[1];
                l0c_to_ub(slot_420, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                ev_c2_valid.set();
                ev_l0ah0_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_421 = sh_l1_a0.slot[1];
                const Tensor<uint8_t, Position::L1> view_581 = sh_l1_a0.slot[1];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_582 = sh_l1_a0.slot[1].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_422 = sh_l1_as0.slot[1];
                l1_to_l0_mx<false>(l0a_d0_e4, view_582, slot_422, 128, 256, 128, 128);
                ev_l0ah0_ready.set();
                ev_l0b2_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_423 = sh_l1_w0.slot[1];
                const Tensor<uint8_t, Position::L1> view_583 = sh_l1_w0.slot[1][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_584 = sh_l1_w0.slot[1].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_424 = sh_l1_ws0.slot[1];
                l1_to_l0_mx<false>(l0b_w2_e4_1, view_584, slot_424[64], 128, 256, 128, 128);
                ev_l0b2_ready.set();
                if (vm1_pos_b_1) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                    ev_c3_ready.set();
                }
                ev_l0b3_valid.set();
                if (vm1_pos_b_1) {
                    ev_c3_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_425 = ub_cv_u.slot[1];
                    l0c_to_ub(slot_425, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    ev_c3_valid.set();
                }
                CUBE_READY<PIPE_FIX>(1);
                ev_l0ah1_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_426 = sh_l1_a1.slot[1];
                const Tensor<uint8_t, Position::L1> view_585 = sh_l1_a1.slot[1];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_586 = sh_l1_a1.slot[1].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_427 = sh_l1_as1.slot[1];
                l1_to_l0_mx<false>(l0a_d1_e4, view_586, slot_427, 128, 256, 128, 128);
                ev_l0ah1_ready.set();
                ev_w1_g_ready.wait();
                ev_l0b0_valid.wait();
                if (s0_active_b) {
                    const Tensor<uint8_t, Position::L1> slot_428 = l1_w1_wide.slot[0];
                    const Tensor<uint8_t, Position::L1> view_587 = l1_w1_wide.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_588 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_429 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_e4_0, view_588, slot_429, 128, 512, 128, 128);
                }
                ev_l0b0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b1_ready.wait();
                mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_0, 128, 128, 128, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_430 = sh_l1_a0.slot[1];
                const Tensor<uint8_t, Position::L1> view_589 = sh_l1_a0.slot[1][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_590 = sh_l1_a0.slot[1].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_431 = sh_l1_as0.slot[1];
                l1_to_l0_mx<false>(l0a_d0_e4, view_590, slot_431[64], 128, 256, 128, 128);
                ev_l0ah0_ready.set();
                ev_l0ah1_ready.wait();
                mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_0, 128, 128, 128, false);
                ev_l0ah1_valid.set();
                ev_l0b1_valid.set();
                ev_l0ah1_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_432 = sh_l1_a1.slot[1];
                const Tensor<uint8_t, Position::L1> view_591 = sh_l1_a1.slot[1][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_592 = sh_l1_a1.slot[1].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_433 = sh_l1_as1.slot[1];
                l1_to_l0_mx<false>(l0a_d1_e4, view_592, slot_433[64], 128, 256, 128, 128);
                ev_hw2_valid.set();
                ev_l0ah1_ready.set();
                ev_x_ready.wait();
                ev_l0ax_valid.wait();
                if (s0_active_b) {
                    const Tensor<uint8_t, Position::L1> slot_434 = l1_x_lo.slot[0];
                    const Tensor<uint8_t, Position::L1> view_593 = l1_x_lo.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_594 = l1_x_lo.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_435 = sh_l1_ws1.slot[0];
                    l1_to_l0_mx<false>(l0a_x0_k0_e4, view_594, slot_435, 128, 512, 128, 128);
                    const Tensor<uint8_t, Position::L1> slot_436 = l1_x_lo.slot[0];
                    const Tensor<uint8_t, Position::L1> view_595 = l1_x_lo.slot[0][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_596 = l1_x_lo.slot[0].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_437 = sh_l1_ws1.slot[0];
                    l1_to_l0_mx<false>(l0a_x0_k1_e4, view_596, slot_437[64], 128, 512, 128, 128);
                }
                ev_l0ax_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b2_ready.wait();
                mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_1, 128, 128, 128, false);
                ev_l0ah0_valid.set();
                ev_c0_ready.set();
                ev_c0_ready.wait();
                const GMTensor<bfloat16_t> view_597 = sorted_output[((m0_p_64 * 512) + 384)];
                l0c_to_gm_nz2nd(view_597, l0c0, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                ev_c0_valid.set();
                ev_l0ah1_ready.wait();
                mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_1, 128, 128, 128, false);
                ev_l0ah1_valid.set();
                ev_l0b2_valid.set();
                ev_c1_ready.set();
                ev_c1_ready.wait();
                const GMTensor<bfloat16_t> view_598 = sorted_output[((m1_p_64 * 512) + 384)];
                l0c_to_gm_nz2nd(view_598, l0c1, vm1_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                ev_c1_valid.set();
            } else {
                if (gmm2_active_b) {
                    ev_hw2_valid.wait();
                    ev_hw2_valid.wait();
                    ev_hw2_ready.set();
                    ev_hw2_ready.set();
                    ev_hw2_ready.wait();
                    ev_hw2_ready.wait();
                    ev_hw2_valid.set();
                    ev_hw2_valid.set();
                }
                for (int32_t j_s = 0; j_s < 15; j_s += 1) {
                    const int32_t mul_178 = (j_s + 1) * 128;
                    const int32_t and_7 = j_s & 1;
                    const bool vm1_pos_b_2 = vm1 > 0;
                    const Tensor<uint8_t, Position::L1> slot_438 = sh_l1_w1.slot[0];
                    const Tensor<uint8_t, Position::L1> view_599 = sh_l1_w1.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L1> x0_k2_l1_2 = sh_l1_w1.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_439 = sh_l1_w1.slot[0];
                    const Tensor<uint8_t, Position::L1> view_600 = sh_l1_w1.slot[0][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> x0_k3_l1_2 = sh_l1_w1.slot[0].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_440 = l1_x_lo.slot[1];
                    const Tensor<uint8_t, Position::L1> view_601 = l1_x_lo.slot[1];
                    const Tensor<fp8_e4m3fn_t, Position::L1> x1_k0_l1_2 = l1_x_lo.slot[1].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_441 = l1_x_lo.slot[1];
                    const Tensor<uint8_t, Position::L1> view_602 = l1_x_lo.slot[1][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> x1_k1_l1_2 = l1_x_lo.slot[1].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_442 = sh_l1_w1.slot[1];
                    const Tensor<uint8_t, Position::L1> view_603 = sh_l1_w1.slot[1];
                    const Tensor<fp8_e4m3fn_t, Position::L1> x1_k2_l1_2 = sh_l1_w1.slot[1].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_443 = sh_l1_w1.slot[1];
                    const Tensor<uint8_t, Position::L1> view_604 = sh_l1_w1.slot[1][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> x1_k3_l1_2 = sh_l1_w1.slot[1].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> xs0_l1_2 = sh_l1_ws1.slot[0];
                    const Tensor<uint8_t, Position::L1> xs1_l1_2 = sh_l1_ws1.slot[1];
                    const Tensor<uint8_t, Position::L1> slot_444 = l1_w1_wide.slot[0];
                    const Tensor<uint8_t, Position::L1> view_605 = l1_w1_wide.slot[0][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> wg_k1_l1_2 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_445 = l1_w1_wide.slot[0];
                    const Tensor<uint8_t, Position::L1> view_606 = l1_w1_wide.slot[0][32768];
                    const Tensor<fp8_e4m3fn_t, Position::L1> wg_k2_l1_2 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>()[32768];
                    const Tensor<uint8_t, Position::L1> slot_446 = l1_w1_wide.slot[0];
                    const Tensor<uint8_t, Position::L1> view_607 = l1_w1_wide.slot[0][49152];
                    const Tensor<fp8_e4m3fn_t, Position::L1> wg_k3_l1_2 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>()[49152];
                    const Tensor<uint8_t, Position::L1> slot_447 = l1_w1_wide.slot[1];
                    const Tensor<uint8_t, Position::L1> view_608 = l1_w1_wide.slot[1];
                    const Tensor<fp8_e4m3fn_t, Position::L1> wu_k0_l1_2 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_448 = l1_w1_wide.slot[1];
                    const Tensor<uint8_t, Position::L1> view_609 = l1_w1_wide.slot[1][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> wu_k1_l1_2 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_449 = l1_w1_wide.slot[1];
                    const Tensor<uint8_t, Position::L1> view_610 = l1_w1_wide.slot[1][32768];
                    const Tensor<fp8_e4m3fn_t, Position::L1> wu_k2_l1_2 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>()[32768];
                    const Tensor<uint8_t, Position::L1> slot_450 = l1_w1_wide.slot[1];
                    const Tensor<uint8_t, Position::L1> view_611 = l1_w1_wide.slot[1][49152];
                    const Tensor<fp8_e4m3fn_t, Position::L1> wu_k3_l1_2 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>()[49152];
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_k0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                    if (vm1_pos_b_2) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_e4, x1_k0_l1_2, xs1_l1_2, 128, 512, 128, 128);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_451 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_e4_1, wg_k1_l1_2, slot_451[64], 128, 512, 128, 128);
                    ev_l0b3_ready.set();
                    if (vm1_pos_b_2) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_2) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_e4, x1_k1_l1_2, xs1_l1_2[64], 128, 512, 128, 128);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_452 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_e4_0, wg_k2_l1_2, slot_452[128], 128, 512, 128, 128);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_k1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_e4, x0_k2_l1_2, xs0_l1_2[128], 128, 512, 128, 128);
                    ev_l0ah0_ready.set();
                    if (vm1_pos_b_2) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b_2) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_e4, x1_k2_l1_2, xs1_l1_2[128], 128, 512, 128, 128);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_453 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_e4_1, wg_k3_l1_2, slot_453[192], 128, 512, 128, 128);
                    ev_w1_g_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_454 = l1_w1_wide.slot[0];
                    const GMTensor<uint8_t> view_612 = w_gate_q[((flat_e * 1048576) + (mul_178 * 512))];
                    gm_to_l1_nd2nz(slot_454, view_612, 128, 512, 128, 512);
                    const Tensor<uint8_t, Position::L1> slot_455 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_613 = w_gate_s[((flat_e * 32768) + (mul_178 * 16))];
                    gm_to_l1_mx_scale_nd2nz(slot_455, view_613, 128, 16, 16);
                    ev_w1_g_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b0_ready.wait();
                    mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_e4, x0_k3_l1_2, xs0_l1_2[192], 128, 512, 128, 128);
                    ev_l0ah0_ready.set();
                    if (vm1_pos_b_2) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_0, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_2) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_e4, x1_k3_l1_2, xs1_l1_2[192], 128, 512, 128, 128);
                        ev_l0ah1_ready.set();
                    }
                    ev_w1_u_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_456 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_e4_0, wu_k0_l1_2, slot_456, 128, 512, 128, 128);
                    ev_l0b0_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    ev_c2_ready.set();
                    if (vm1_pos_b_2) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                        ev_c3_ready.set();
                    }
                    ev_l0b3_valid.set();
                    WAIT_VEC<PIPE_S>(1);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_457 = ub_cv_g.slot[and_7];
                    l0c_to_ub(slot_457, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_2) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_458 = ub_cv_g.slot[and_7];
                        l0c_to_ub(slot_458, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    ev_l0b0_ready.wait();
                    ev_c2_valid.wait();
                    mmad_mx(l0c2, l0a_x0_k0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                    if (vm1_pos_b_2) {
                        ev_l0ah0_valid.wait();
                        l1_to_l0_mx<false>(l0a_d0_e4, x1_k0_l1_2, xs1_l1_2, 128, 512, 128, 128);
                        ev_l0ah0_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_459 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_e4_1, wu_k1_l1_2, slot_459[64], 128, 512, 128, 128);
                    ev_l0b3_ready.set();
                    if (vm1_pos_b_2) {
                        ev_l0ah0_ready.wait();
                        ev_c3_valid.wait();
                        mmad_mx(l0c3, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                        ev_l0ah0_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_2) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_e4, x1_k1_l1_2, xs1_l1_2[64], 128, 512, 128, 128);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_460 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_e4_0, wu_k2_l1_2, slot_460[128], 128, 512, 128, 128);
                    ev_l0b0_ready.set();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_x0_k1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_e4, x0_k2_l1_2, xs0_l1_2[128], 128, 512, 128, 128);
                    ev_l0ah0_ready.set();
                    if (vm1_pos_b_2) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b3_valid.set();
                    if (vm1_pos_b_2) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_e4, x1_k2_l1_2, xs1_l1_2[128], 128, 512, 128, 128);
                        ev_l0ah1_ready.set();
                    }
                    ev_l0b3_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_461 = l1_w1s.slot[1];
                    l1_to_l0_mx<false>(l0b_w1_e4_1, wu_k3_l1_2, slot_461[192], 128, 512, 128, 128);
                    ev_w1_u_valid.set();
                    ev_l0b3_ready.set();
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_462 = l1_w1_wide.slot[1];
                    const GMTensor<uint8_t> view_614 = w_up_q[((flat_e * 1048576) + (mul_178 * 512))];
                    gm_to_l1_nd2nz(slot_462, view_614, 128, 512, 128, 512);
                    const Tensor<uint8_t, Position::L1> slot_463 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_615 = w_up_s[((flat_e * 32768) + (mul_178 * 16))];
                    gm_to_l1_mx_scale_nd2nz(slot_463, view_615, 128, 16, 16);
                    ev_w1_u_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b0_ready.wait();
                    mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_e4, x0_k3_l1_2, xs0_l1_2[192], 128, 512, 128, 128);
                    ev_l0ah0_ready.set();
                    if (vm1_pos_b_2) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_0, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                    }
                    ev_l0b0_valid.set();
                    if (vm1_pos_b_2) {
                        ev_l0ah1_valid.wait();
                        l1_to_l0_mx<false>(l0a_d1_e4, x1_k3_l1_2, xs1_l1_2[192], 128, 512, 128, 128);
                        ev_l0ah1_ready.set();
                    }
                    ev_w1_g_ready.wait();
                    ev_l0b0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_464 = l1_w1_wide.slot[0];
                    const Tensor<uint8_t, Position::L1> view_616 = l1_w1_wide.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_617 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_465 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_e4_0, view_617, slot_465, 128, 512, 128, 128);
                    ev_l0b0_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b3_ready.wait();
                    mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    ev_c2_ready.set();
                    if (vm1_pos_b_2) {
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                        ev_c3_ready.set();
                    }
                    ev_l0b3_valid.set();
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_466 = ub_cv_u.slot[and_7];
                    l0c_to_ub(slot_466, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    ev_c2_valid.set();
                    if (vm1_pos_b_2) {
                        ev_c3_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> slot_467 = ub_cv_u.slot[and_7];
                        l0c_to_ub(slot_467, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                    }
                    CUBE_READY<PIPE_FIX>(1);
                    if (gmm2_active_b) {
                        const int32_t k8_s = j_s & 7;
                        const int32_t col_s = (j_s >> 3) * 256;
                        if (j_s == 4) {
                            WAIT_VEC<PIPE_S>(2);
                        }
                        const bool cmp_252 = k8_s == 0;
                        int32_t is_init_s_2_state = 0;
                        if (cmp_252) {
                            is_init_s_2_state = 1;
                        } else {
                            is_init_s_2_state = 0;
                        }
                        const int32_t is_init_s_2 = (int32_t)(is_init_s_2_state);
                        ev_c0_valid.wait();
                        ev_c1_valid.wait();
                        const int32_t h_row_2 = k8_s * 256;
                        const int32_t ks_off_2 = k8_s * 8;
                        ev_w2_valid.wait();
                        if (vm0_p_2 < 128) {
                            const Tensor<uint8_t, Position::L1> slot_468 = sh_l1_a0.slot[0];
                            set_constant_to_l1(slot_468, (uint8_t)((uint8_t)(0)), 1024);
                            const Tensor<uint8_t, Position::L1> slot_469 = sh_l1_as0.slot[0];
                            set_constant_to_l1(slot_469, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<uint8_t, Position::L1> slot_470 = sh_l1_a0.slot[0];
                        const int32_t add_428 = h_row_base_r_2 + h_row_2;
                        const GMTensor<uint8_t> view_618 = h_ws[(add_428 * 256)];
                        gm_to_l1_nd2nz(slot_470, view_618, vm0_p_2, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_471 = sh_l1_as0.slot[0];
                        const GMTensor<uint8_t> view_619 = h_scale_ws[(add_428 * 8)];
                        gm_to_l1_mx_scale_nd2nz(slot_471, view_619, vm0_p_2, 8, 8);
                        const Tensor<uint8_t, Position::L1> slot_472 = sh_l1_w0.slot[0];
                        const int32_t add_434 = col_s + 128;
                        const GMTensor<uint8_t> view_620 =
                            w_down_q[(((flat_e_p_2 * 1048576) + (col_s * 2048)) + h_row_2)];
                        gm_to_l1_nd2nz(slot_472, view_620, 128, 256, 128, 2048);
                        const Tensor<uint8_t, Position::L1> slot_473 = sh_l1_ws0.slot[0];
                        const GMTensor<uint8_t> view_621 = w_down_s[(((flat_e_p_2 * 32768) + (col_s * 64)) + ks_off_2)];
                        gm_to_l1_mx_scale_nd2nz(slot_473, view_621, 128, 8, 64);
                        const Tensor<uint8_t, Position::L1> slot_474 = sh_l1_w0.slot[1];
                        const GMTensor<uint8_t> view_622 =
                            w_down_q[(((flat_e_p_2 * 1048576) + (add_434 * 2048)) + h_row_2)];
                        gm_to_l1_nd2nz(slot_474, view_622, 128, 256, 128, 2048);
                        const Tensor<uint8_t, Position::L1> slot_475 = sh_l1_ws0.slot[1];
                        const GMTensor<uint8_t> view_623 =
                            w_down_s[(((flat_e_p_2 * 32768) + (add_434 * 64)) + ks_off_2)];
                        gm_to_l1_mx_scale_nd2nz(slot_475, view_623, 128, 8, 64);
                        ev_w2_ready.set();
                        ev_w2_ready.wait();
                        ev_l0ah0_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_476 = sh_l1_a0.slot[0];
                        const Tensor<uint8_t, Position::L1> view_624 = sh_l1_a0.slot[0];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_625 = sh_l1_a0.slot[0].as<fp8_e4m3fn_t>();
                        const Tensor<uint8_t, Position::L1> slot_477 = sh_l1_as0.slot[0];
                        l1_to_l0_mx<false>(l0a_d0_e4, view_625, slot_477, 128, 256, 128, 128);
                        ev_l0ah0_ready.set();
                        ev_l0b1_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_478 = sh_l1_w0.slot[0];
                        const Tensor<uint8_t, Position::L1> view_626 = sh_l1_w0.slot[0];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_627 = sh_l1_w0.slot[0].as<fp8_e4m3fn_t>();
                        const Tensor<uint8_t, Position::L1> slot_479 = sh_l1_ws0.slot[0];
                        l1_to_l0_mx<false>(l0b_w2_e4_0, view_627, slot_479, 128, 256, 128, 128);
                        ev_l0b1_ready.set();
                        ev_l0b2_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_480 = sh_l1_w0.slot[1];
                        const Tensor<uint8_t, Position::L1> view_628 = sh_l1_w0.slot[1];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_629 = sh_l1_w0.slot[1].as<fp8_e4m3fn_t>();
                        const Tensor<uint8_t, Position::L1> slot_481 = sh_l1_ws0.slot[1];
                        l1_to_l0_mx<false>(l0b_w2_e4_1, view_629, slot_481, 128, 256, 128, 128);
                        ev_l0b2_ready.set();
                        ev_l0ah1_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_482 = sh_l1_a0.slot[0];
                        const Tensor<uint8_t, Position::L1> view_630 = sh_l1_a0.slot[0][16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_631 = sh_l1_a0.slot[0].as<fp8_e4m3fn_t>()[16384];
                        const Tensor<uint8_t, Position::L1> slot_483 = sh_l1_as0.slot[0];
                        l1_to_l0_mx<false>(l0a_d1_e4, view_631, slot_483[64], 128, 256, 128, 128);
                        ev_l0ah1_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b1_ready.wait();
                        const bool cmp_254 = is_init_s_2 != 0;
                        if (cmp_254) {
                            mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_0, 128, 128, 128, true);
                        } else {
                            mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_0, 128, 128, 128, false);
                        }
                        ev_l0b1_valid.set();
                        ev_l0b1_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_484 = sh_l1_w0.slot[0];
                        const Tensor<uint8_t, Position::L1> view_632 = sh_l1_w0.slot[0][16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_633 = sh_l1_w0.slot[0].as<fp8_e4m3fn_t>()[16384];
                        const Tensor<uint8_t, Position::L1> slot_485 = sh_l1_ws0.slot[0];
                        l1_to_l0_mx<false>(l0b_w2_e4_0, view_633, slot_485[64], 128, 256, 128, 128);
                        ev_l0b1_ready.set();
                        ev_l0b2_ready.wait();
                        if (cmp_254) {
                            mmad_mx(l0c1, l0a_d0_e4, l0b_w2_e4_1, 128, 128, 128, true);
                        } else {
                            mmad_mx(l0c1, l0a_d0_e4, l0b_w2_e4_1, 128, 128, 128, false);
                        }
                        ev_l0ah0_valid.set();
                        ev_l0b2_valid.set();
                        ev_l0b2_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_486 = sh_l1_w0.slot[1];
                        const Tensor<uint8_t, Position::L1> view_634 = sh_l1_w0.slot[1][16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_635 = sh_l1_w0.slot[1].as<fp8_e4m3fn_t>()[16384];
                        const Tensor<uint8_t, Position::L1> slot_487 = sh_l1_ws0.slot[1];
                        l1_to_l0_mx<false>(l0b_w2_e4_1, view_635, slot_487[64], 128, 256, 128, 128);
                        ev_w2_valid.set();
                        ev_l0b2_ready.set();
                        ev_l0ah1_ready.wait();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c0, l0a_d1_e4, l0b_w2_e4_0, 128, 128, 128, false);
                        ev_l0b1_valid.set();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_1, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                        ev_l0b2_valid.set();
                        if (j_s == 11) {
                            CUBE_READY<PIPE_MTE2>(2);
                        }
                        if (k8_s == 7) {
                            ev_c0_ready.set();
                            ev_c1_ready.set();
                            ev_c0_ready.wait();
                            const int64_t add_444 = m0_p_64 + vm0_p_2;
                            const GMTensor<bfloat16_t> view_636 = sorted_output[((m0_p_64 * 512) + col_s)];
                            l0c_to_gm_nz2nd(view_636, l0c0, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                            ev_c0_valid.set();
                            ev_c1_ready.wait();
                            const GMTensor<bfloat16_t> view_637 = sorted_output[((m0_p_64 * 512) + add_434)];
                            l0c_to_gm_nz2nd(
                                view_637, l0c1, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                            ev_c1_valid.set();
                        } else {
                            ev_c0_valid.set();
                            ev_c1_valid.set();
                        }
                    }
                }
                const bool vm1_pos_b_3 = vm1 > 0;
                const Tensor<uint8_t, Position::L1> slot_488 = sh_l1_w1.slot[0];
                const Tensor<uint8_t, Position::L1> view_638 = sh_l1_w1.slot[0];
                const Tensor<fp8_e4m3fn_t, Position::L1> x0_k2_l1_3 = sh_l1_w1.slot[0].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_489 = sh_l1_w1.slot[0];
                const Tensor<uint8_t, Position::L1> view_639 = sh_l1_w1.slot[0][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> x0_k3_l1_3 = sh_l1_w1.slot[0].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_490 = l1_x_lo.slot[1];
                const Tensor<uint8_t, Position::L1> view_640 = l1_x_lo.slot[1];
                const Tensor<fp8_e4m3fn_t, Position::L1> x1_k0_l1_3 = l1_x_lo.slot[1].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_491 = l1_x_lo.slot[1];
                const Tensor<uint8_t, Position::L1> view_641 = l1_x_lo.slot[1][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> x1_k1_l1_3 = l1_x_lo.slot[1].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_492 = sh_l1_w1.slot[1];
                const Tensor<uint8_t, Position::L1> view_642 = sh_l1_w1.slot[1];
                const Tensor<fp8_e4m3fn_t, Position::L1> x1_k2_l1_3 = sh_l1_w1.slot[1].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_493 = sh_l1_w1.slot[1];
                const Tensor<uint8_t, Position::L1> view_643 = sh_l1_w1.slot[1][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> x1_k3_l1_3 = sh_l1_w1.slot[1].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> xs0_l1_3 = sh_l1_ws1.slot[0];
                const Tensor<uint8_t, Position::L1> xs1_l1_3 = sh_l1_ws1.slot[1];
                const Tensor<uint8_t, Position::L1> slot_494 = l1_w1_wide.slot[0];
                const Tensor<uint8_t, Position::L1> view_644 = l1_w1_wide.slot[0][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> wg_k1_l1_3 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_495 = l1_w1_wide.slot[0];
                const Tensor<uint8_t, Position::L1> view_645 = l1_w1_wide.slot[0][32768];
                const Tensor<fp8_e4m3fn_t, Position::L1> wg_k2_l1_3 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>()[32768];
                const Tensor<uint8_t, Position::L1> slot_496 = l1_w1_wide.slot[0];
                const Tensor<uint8_t, Position::L1> view_646 = l1_w1_wide.slot[0][49152];
                const Tensor<fp8_e4m3fn_t, Position::L1> wg_k3_l1_3 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>()[49152];
                const Tensor<uint8_t, Position::L1> slot_497 = l1_w1_wide.slot[1];
                const Tensor<uint8_t, Position::L1> view_647 = l1_w1_wide.slot[1];
                const Tensor<fp8_e4m3fn_t, Position::L1> wu_k0_l1_3 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_498 = l1_w1_wide.slot[1];
                const Tensor<uint8_t, Position::L1> view_648 = l1_w1_wide.slot[1][16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> wu_k1_l1_3 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_499 = l1_w1_wide.slot[1];
                const Tensor<uint8_t, Position::L1> view_649 = l1_w1_wide.slot[1][32768];
                const Tensor<fp8_e4m3fn_t, Position::L1> wu_k2_l1_3 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>()[32768];
                const Tensor<uint8_t, Position::L1> slot_500 = l1_w1_wide.slot[1];
                const Tensor<uint8_t, Position::L1> view_650 = l1_w1_wide.slot[1][49152];
                const Tensor<fp8_e4m3fn_t, Position::L1> wu_k3_l1_3 = l1_w1_wide.slot[1].as<fp8_e4m3fn_t>()[49152];
                ev_l0b0_ready.wait();
                ev_c2_valid.wait();
                mmad_mx(l0c2, l0a_x0_k0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                if (vm1_pos_b_3) {
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_e4, x1_k0_l1_3, xs1_l1_3, 128, 512, 128, 128);
                    ev_l0ah0_ready.set();
                }
                ev_l0b3_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_501 = l1_w1s.slot[0];
                l1_to_l0_mx<false>(l0b_w1_e4_1, wg_k1_l1_3, slot_501[64], 128, 512, 128, 128);
                ev_l0b3_ready.set();
                if (vm1_pos_b_3) {
                    ev_l0ah0_ready.wait();
                    ev_c3_valid.wait();
                    mmad_mx(l0c3, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                    ev_l0ah0_valid.set();
                }
                ev_l0b0_valid.set();
                if (vm1_pos_b_3) {
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_e4, x1_k1_l1_3, xs1_l1_3[64], 128, 512, 128, 128);
                    ev_l0ah1_ready.set();
                }
                ev_l0b0_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_502 = l1_w1s.slot[0];
                l1_to_l0_mx<false>(l0b_w1_e4_0, wg_k2_l1_3, slot_502[128], 128, 512, 128, 128);
                ev_l0b0_ready.set();
                ev_l0b3_ready.wait();
                mmad_mx(l0c2, l0a_x0_k1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_e4, x0_k2_l1_3, xs0_l1_3[128], 128, 512, 128, 128);
                ev_l0ah0_ready.set();
                if (vm1_pos_b_3) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                }
                ev_l0b3_valid.set();
                if (vm1_pos_b_3) {
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_e4, x1_k2_l1_3, xs1_l1_3[128], 128, 512, 128, 128);
                    ev_l0ah1_ready.set();
                }
                ev_l0b3_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_503 = l1_w1s.slot[0];
                l1_to_l0_mx<false>(l0b_w1_e4_1, wg_k3_l1_3, slot_503[192], 128, 512, 128, 128);
                ev_w1_g_valid.set();
                ev_l0b3_ready.set();
                if (s0_active_b) {
                    ev_w1_g_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_504 = l1_w1_wide.slot[0];
                    const GMTensor<uint8_t> view_651 = w_gate_q[(flat_e_n_2 * 1048576)];
                    gm_to_l1_nd2nz(slot_504, view_651, 128, 512, 128, 512);
                    const Tensor<uint8_t, Position::L1> slot_505 = l1_w1s.slot[0];
                    const GMTensor<uint8_t> view_652 = w_gate_s[(flat_e_n_2 * 32768)];
                    gm_to_l1_mx_scale_nd2nz(slot_505, view_652, 128, 16, 16);
                    ev_w1_g_ready.set();
                } else {
                    ev_w1_g_valid.wait();
                    ev_w1_g_ready.set();
                }
                ev_l0ah0_ready.wait();
                ev_l0b0_ready.wait();
                mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_e4, x0_k3_l1_3, xs0_l1_3[192], 128, 512, 128, 128);
                ev_l0ah0_ready.set();
                if (vm1_pos_b_3) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_0, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                }
                ev_l0b0_valid.set();
                if (vm1_pos_b_3) {
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_e4, x1_k3_l1_3, xs1_l1_3[192], 128, 512, 128, 128);
                    ev_l0ah1_ready.set();
                }
                ev_w1_u_ready.wait();
                ev_l0b0_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_506 = l1_w1s.slot[1];
                l1_to_l0_mx<false>(l0b_w1_e4_0, wu_k0_l1_3, slot_506, 128, 512, 128, 128);
                ev_l0b0_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b3_ready.wait();
                mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_1, 128, 128, 128, false);
                ev_l0ah0_valid.set();
                ev_c2_ready.set();
                if (vm1_pos_b_3) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                    ev_c3_ready.set();
                }
                ev_l0b3_valid.set();
                WAIT_VEC<PIPE_S>(1);
                ev_c2_ready.wait();
                const Tensor<bfloat16_t, Position::UB> slot_507 = ub_cv_g.slot[1];
                l0c_to_ub(slot_507, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                ev_c2_valid.set();
                if (vm1_pos_b_3) {
                    ev_c3_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_508 = ub_cv_g.slot[1];
                    l0c_to_ub(slot_508, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    ev_c3_valid.set();
                }
                ev_l0b0_ready.wait();
                ev_c2_valid.wait();
                mmad_mx(l0c2, l0a_x0_k0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                if (vm1_pos_b_3) {
                    ev_l0ah0_valid.wait();
                    l1_to_l0_mx<false>(l0a_d0_e4, x1_k0_l1_3, xs1_l1_3, 128, 512, 128, 128);
                    ev_l0ah0_ready.set();
                }
                ev_l0b3_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_509 = l1_w1s.slot[1];
                l1_to_l0_mx<false>(l0b_w1_e4_1, wu_k1_l1_3, slot_509[64], 128, 512, 128, 128);
                ev_l0b3_ready.set();
                if (vm1_pos_b_3) {
                    ev_l0ah0_ready.wait();
                    ev_c3_valid.wait();
                    mmad_mx(l0c3, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, true);
                    ev_l0ah0_valid.set();
                }
                ev_l0b0_valid.set();
                if (vm1_pos_b_3) {
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_e4, x1_k1_l1_3, xs1_l1_3[64], 128, 512, 128, 128);
                    ev_l0ah1_ready.set();
                }
                ev_l0b0_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_510 = l1_w1s.slot[1];
                l1_to_l0_mx<false>(l0b_w1_e4_0, wu_k2_l1_3, slot_510[128], 128, 512, 128, 128);
                ev_l0b0_ready.set();
                ev_l0b3_ready.wait();
                mmad_mx(l0c2, l0a_x0_k1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                ev_l0ax_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_e4, x0_k2_l1_3, xs0_l1_3[128], 128, 512, 128, 128);
                ev_l0ah0_ready.set();
                if (vm1_pos_b_3) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                }
                ev_l0b3_valid.set();
                if (vm1_pos_b_3) {
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_e4, x1_k2_l1_3, xs1_l1_3[128], 128, 512, 128, 128);
                    ev_l0ah1_ready.set();
                }
                ev_l0b3_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_511 = l1_w1s.slot[1];
                l1_to_l0_mx<false>(l0b_w1_e4_1, wu_k3_l1_3, slot_511[192], 128, 512, 128, 128);
                ev_w1_u_valid.set();
                ev_l0b3_ready.set();
                if (s0_active_b) {
                    ev_w1_u_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_512 = l1_w1_wide.slot[1];
                    const GMTensor<uint8_t> view_653 = w_up_q[(flat_e_n_2 * 1048576)];
                    gm_to_l1_nd2nz(slot_512, view_653, 128, 512, 128, 512);
                    const Tensor<uint8_t, Position::L1> slot_513 = l1_w1s.slot[1];
                    const GMTensor<uint8_t> view_654 = w_up_s[(flat_e_n_2 * 32768)];
                    gm_to_l1_mx_scale_nd2nz(slot_513, view_654, 128, 16, 16);
                    ev_w1_u_ready.set();
                } else {
                    ev_w1_u_valid.wait();
                    ev_w1_u_ready.set();
                }
                ev_l0ah0_ready.wait();
                ev_l0b0_ready.wait();
                mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_0, 128, 128, 128, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                l1_to_l0_mx<false>(l0a_d0_e4, x0_k3_l1_3, xs0_l1_3[192], 128, 512, 128, 128);
                ev_l0ah0_ready.set();
                if (vm1_pos_b_3) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_0, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                }
                ev_l0b0_valid.set();
                if (vm1_pos_b_3) {
                    ev_l0ah1_valid.wait();
                    l1_to_l0_mx<false>(l0a_d1_e4, x1_k3_l1_3, xs1_l1_3[192], 128, 512, 128, 128);
                    ev_l0ah1_ready.set();
                }
                ev_x_valid.set();
                if (s0_active_b) {
                    WAIT_VEC<PIPE_S>(0);
                    ev_x_valid.wait();
                    if (vm0_n_2 < 128) {
                        const Tensor<uint8_t, Position::L1> slot_514 = l1_x_lo.slot[0];
                        set_constant_to_l1(slot_514, (uint8_t)((uint8_t)(0)), 1024);
                        const Tensor<uint8_t, Position::L1> slot_515 = sh_l1_w1.slot[0];
                        set_constant_to_l1(slot_515, (uint8_t)((uint8_t)(0)), 1024);
                        const Tensor<uint8_t, Position::L1> slot_516 = sh_l1_ws1.slot[0];
                        set_constant_to_l1(slot_516, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_517 = l1_x_lo.slot[0];
                    const GMTensor<uint8_t> view_655 = x_ws[(x_row_base_rn_2 * 512)];
                    gm_to_l1_nd2nz(slot_517, view_655, vm0_n_2, 256, 128, 512);
                    const Tensor<uint8_t, Position::L1> slot_518 = sh_l1_w1.slot[0];
                    const GMTensor<uint8_t> view_656 = x_ws[((x_row_base_rn_2 * 512) + 256)];
                    gm_to_l1_nd2nz(slot_518, view_656, vm0_n_2, 256, 128, 512);
                    const Tensor<uint8_t, Position::L1> slot_519 = sh_l1_ws1.slot[0];
                    const GMTensor<uint8_t> view_657 = x_scale_ws[(x_row_base_rn_2 * 16)];
                    gm_to_l1_mx_scale_nd2nz(slot_519, view_657, vm0_n_2, 16, 16);
                    if (vm1_n_2 > 0) {
                        if (vm1_n_2 < 128) {
                            const Tensor<uint8_t, Position::L1> slot_520 = l1_x_lo.slot[1];
                            set_constant_to_l1(slot_520, (uint8_t)((uint8_t)(0)), 1024);
                            const Tensor<uint8_t, Position::L1> slot_521 = sh_l1_w1.slot[1];
                            set_constant_to_l1(slot_521, (uint8_t)((uint8_t)(0)), 1024);
                            const Tensor<uint8_t, Position::L1> slot_522 = sh_l1_ws1.slot[1];
                            set_constant_to_l1(slot_522, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<uint8_t, Position::L1> slot_523 = l1_x_lo.slot[1];
                        const int32_t add_452 = x_row_base_rn_2 + 128;
                        const GMTensor<uint8_t> view_658 = x_ws[(add_452 * 512)];
                        gm_to_l1_nd2nz(slot_523, view_658, vm1_n_2, 256, 128, 512);
                        const Tensor<uint8_t, Position::L1> slot_524 = sh_l1_w1.slot[1];
                        const GMTensor<uint8_t> view_659 = x_ws[((add_452 * 512) + 256)];
                        gm_to_l1_nd2nz(slot_524, view_659, vm1_n_2, 256, 128, 512);
                        const Tensor<uint8_t, Position::L1> slot_525 = sh_l1_ws1.slot[1];
                        const GMTensor<uint8_t> view_660 = x_scale_ws[(add_452 * 16)];
                        gm_to_l1_mx_scale_nd2nz(slot_525, view_660, vm1_n_2, 16, 16);
                    }
                    CUBE_READY<PIPE_MTE2>(0);
                    ev_x_ready.set();
                } else {
                    ev_x_valid.wait();
                    ev_x_ready.set();
                }
                ev_w1_g_ready.wait();
                ev_l0b0_valid.wait();
                if (s0_active_b) {
                    const Tensor<uint8_t, Position::L1> slot_526 = l1_w1_wide.slot[0];
                    const Tensor<uint8_t, Position::L1> view_661 = l1_w1_wide.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_662 = l1_w1_wide.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_527 = l1_w1s.slot[0];
                    l1_to_l0_mx<false>(l0b_w1_e4_0, view_662, slot_527, 128, 512, 128, 128);
                }
                ev_l0b0_ready.set();
                ev_x_ready.wait();
                ev_l0ax_valid.wait();
                if (s0_active_b) {
                    const Tensor<uint8_t, Position::L1> slot_528 = l1_x_lo.slot[0];
                    const Tensor<uint8_t, Position::L1> view_663 = l1_x_lo.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_664 = l1_x_lo.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_529 = sh_l1_ws1.slot[0];
                    l1_to_l0_mx<false>(l0a_x0_k0_e4, view_664, slot_529, 128, 512, 128, 128);
                    const Tensor<uint8_t, Position::L1> slot_530 = l1_x_lo.slot[0];
                    const Tensor<uint8_t, Position::L1> view_665 = l1_x_lo.slot[0][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_666 = l1_x_lo.slot[0].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_531 = sh_l1_ws1.slot[0];
                    l1_to_l0_mx<false>(l0a_x0_k1_e4, view_666, slot_531[64], 128, 512, 128, 128);
                }
                ev_l0ax_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b3_ready.wait();
                mmad_mx(l0c2, l0a_d0_e4, l0b_w1_e4_1, 128, 128, 128, false);
                ev_l0ah0_valid.set();
                ev_c2_ready.set();
                if (vm1_pos_b_3) {
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c3, l0a_d1_e4, l0b_w1_e4_1, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                    ev_c3_ready.set();
                }
                ev_l0b3_valid.set();
                ev_c2_ready.wait();
                const Tensor<bfloat16_t, Position::UB> slot_532 = ub_cv_u.slot[1];
                l0c_to_ub(slot_532, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                ev_c2_valid.set();
                if (vm1_pos_b_3) {
                    ev_c3_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> slot_533 = ub_cv_u.slot[1];
                    l0c_to_ub(slot_533, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    ev_c3_valid.set();
                }
                CUBE_READY<PIPE_FIX>(1);
                if (gmm2_active_b) {
                    ev_c0_valid.wait();
                    ev_c1_valid.wait();
                    ev_w2_valid.wait();
                    if (vm0_p_2 < 128) {
                        const Tensor<uint8_t, Position::L1> slot_534 = sh_l1_a0.slot[0];
                        set_constant_to_l1(slot_534, (uint8_t)((uint8_t)(0)), 1024);
                        const Tensor<uint8_t, Position::L1> slot_535 = sh_l1_as0.slot[0];
                        set_constant_to_l1(slot_535, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_536 = sh_l1_a0.slot[0];
                    const int32_t add_461 = h_row_base_r_2 + 1792;
                    const GMTensor<uint8_t> view_667 = h_ws[(add_461 * 256)];
                    gm_to_l1_nd2nz(slot_536, view_667, vm0_p_2, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_537 = sh_l1_as0.slot[0];
                    const GMTensor<uint8_t> view_668 = h_scale_ws[(add_461 * 8)];
                    gm_to_l1_mx_scale_nd2nz(slot_537, view_668, vm0_p_2, 8, 8);
                    const Tensor<uint8_t, Position::L1> slot_538 = sh_l1_w0.slot[0];
                    const GMTensor<uint8_t> view_669 = w_down_q[(((flat_e_p_2 * 1048576) + 524288) + 1792)];
                    gm_to_l1_nd2nz(slot_538, view_669, 128, 256, 128, 2048);
                    const Tensor<uint8_t, Position::L1> slot_539 = sh_l1_ws0.slot[0];
                    const GMTensor<uint8_t> view_670 = w_down_s[(((flat_e_p_2 * 32768) + 16384) + 56)];
                    gm_to_l1_mx_scale_nd2nz(slot_539, view_670, 128, 8, 64);
                    const Tensor<uint8_t, Position::L1> slot_540 = sh_l1_w0.slot[1];
                    const GMTensor<uint8_t> view_671 = w_down_q[(((flat_e_p_2 * 1048576) + 786432) + 1792)];
                    gm_to_l1_nd2nz(slot_540, view_671, 128, 256, 128, 2048);
                    const Tensor<uint8_t, Position::L1> slot_541 = sh_l1_ws0.slot[1];
                    const GMTensor<uint8_t> view_672 = w_down_s[(((flat_e_p_2 * 32768) + 24576) + 56)];
                    gm_to_l1_mx_scale_nd2nz(slot_541, view_672, 128, 8, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_542 = sh_l1_a0.slot[0];
                    const Tensor<uint8_t, Position::L1> view_673 = sh_l1_a0.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_674 = sh_l1_a0.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_543 = sh_l1_as0.slot[0];
                    l1_to_l0_mx<false>(l0a_d0_e4, view_674, slot_543, 128, 256, 128, 128);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_544 = sh_l1_w0.slot[0];
                    const Tensor<uint8_t, Position::L1> view_675 = sh_l1_w0.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_676 = sh_l1_w0.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_545 = sh_l1_ws0.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_e4_0, view_676, slot_545, 128, 256, 128, 128);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_546 = sh_l1_w0.slot[1];
                    const Tensor<uint8_t, Position::L1> view_677 = sh_l1_w0.slot[1];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_678 = sh_l1_w0.slot[1].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_547 = sh_l1_ws0.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_e4_1, view_678, slot_547, 128, 256, 128, 128);
                    ev_l0b2_ready.set();
                    ev_l0ah1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_548 = sh_l1_a0.slot[0];
                    const Tensor<uint8_t, Position::L1> view_679 = sh_l1_a0.slot[0][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_680 = sh_l1_a0.slot[0].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_549 = sh_l1_as0.slot[0];
                    l1_to_l0_mx<false>(l0a_d1_e4, view_680, slot_549[64], 128, 256, 128, 128);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_0, 128, 128, 128, false);
                    ev_l0b1_valid.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_550 = sh_l1_w0.slot[0];
                    const Tensor<uint8_t, Position::L1> view_681 = sh_l1_w0.slot[0][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_682 = sh_l1_w0.slot[0].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_551 = sh_l1_ws0.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_e4_0, view_682, slot_551[64], 128, 256, 128, 128);
                    ev_l0b1_ready.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c1, l0a_d0_e4, l0b_w2_e4_1, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    ev_l0b2_valid.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_552 = sh_l1_w0.slot[1];
                    const Tensor<uint8_t, Position::L1> view_683 = sh_l1_w0.slot[1][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_684 = sh_l1_w0.slot[1].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_553 = sh_l1_ws0.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_e4_1, view_684, slot_553[64], 128, 256, 128, 128);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_l0ah1_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d1_e4, l0b_w2_e4_0, 128, 128, 128, false);
                    ev_l0b1_valid.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_1, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                    ev_l0b2_valid.set();
                    CUBE_READY<PIPE_MTE2>(2);
                    ev_c0_ready.set();
                    ev_c1_ready.set();
                    ev_c0_ready.wait();
                    const int64_t add_467 = m0_p_64 + vm0_p_2;
                    const GMTensor<bfloat16_t> view_685 = sorted_output[((m0_p_64 * 512) + 256)];
                    l0c_to_gm_nz2nd(view_685, l0c0, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4);
                    ev_c0_valid.set();
                    ev_c1_ready.wait();
                    const GMTensor<bfloat16_t> view_686 = sorted_output[((m0_p_64 * 512) + 384)];
                    l0c_to_gm_nz2nd(view_686, l0c1, vm0_p_2, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c1_valid.set();
                    ev_w2_valid.wait();
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_w2_valid.set();
                }
            }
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
            int32_t gu_beat_p1_1_state = gu_beat_p1_carry;
            for (int32_t k8_a_1 = 0; k8_a_1 < 4; k8_a_1 += 1) {
                const int32_t gu_beat_p1_carry_1 = (int32_t)(gu_beat_p1_1_state);
                const int32_t gu_b_12 = gu_beat_p1_carry_1 + 1;
                gu_beat_p1_1_state = gu_b_12 + 1;
            }
            const int32_t gu_beat_p1_1 = (int32_t)(gu_beat_p1_1_state);
            int32_t gu_beat_p1_4_state = gu_beat_p1_1;
            for (int32_t k8_b_1 = 4; k8_b_1 < 8; k8_b_1 += 1) {
                const int32_t gu_beat_p1_carry_2 = (int32_t)(gu_beat_p1_4_state);
                const int32_t gu_beat_p1_2 = gu_beat_p1_carry_2 + 1;
                gu_beat_p1_4_state = gu_beat_p1_2 + 1;
            }
            gu_beat_p1_5_state = (int32_t)(gu_beat_p1_4_state);
        }
        ev_x_valid.set();
        ev_w1_g_valid.set();
        ev_w1_u_ready.wait();
        ev_w1_u_valid.set();
        ev_l0ax_ready.wait();
        ev_l0ax_valid.set();
        ev_l0b0_ready.wait();
        ev_l0b0_valid.set();
        const int32_t tid_l = gid + ((n_my_tiles - 1) * G);
        const int64_t flat_e_l = (int64_t)(tile_sched.load(tid_l * 4));
        const int32_t m0_l = tile_sched.load((tid_l * 4) + 2);
        const int32_t vm_l = tile_sched.load((tid_l * 4) + 3);
        const int32_t vm0_l = Min(128, vm_l);
        const int32_t vm1_l = Max(0, vm_l - 128);
        const int32_t h_row_base_l = ((gid * 2) + ((n_my_tiles - 1) & 1)) * 2048;
        const int64_t m0_l_64 = (int64_t)(m0_l);
        const int64_t m1_l_64 = (int64_t)(m0_l + 128);
        WAIT_VEC<PIPE_S>(2);
        WAIT_VEC<PIPE_S>(2);
        if (vm1_l > 0) {
            int32_t hw2_ep_4_state = 0;
            set_fixpipe_spr<float, float>(true, false, 0.0f, 0, false, false);
            for (int32_t col_pass = 0; col_pass < 4; col_pass += 1) {
                const int32_t hw2_ep_carry = (int32_t)(hw2_ep_4_state);
                const int32_t col_cur_1 = col_pass * 128;
                ev_c0_valid.wait();
                ev_c1_valid.wait();
                ev_hw2_valid.wait();
                if (vm0_l < 128) {
                    const Tensor<uint8_t, Position::L1> slot_586 = sh_l1_a0.get(hw2_ep_carry);
                    set_constant_to_l1(slot_586, (uint8_t)((uint8_t)(0)), 1024);
                    const Tensor<uint8_t, Position::L1> slot_587 = sh_l1_as0.get(hw2_ep_carry);
                    set_constant_to_l1(slot_587, (uint8_t)((uint8_t)(0)), 64);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_588 = sh_l1_a0.get(hw2_ep_carry);
                const GMTensor<uint8_t> view_758 = h_ws[(h_row_base_l * 256)];
                gm_to_l1_nd2nz(slot_588, view_758, vm0_l, 256, 128, 256);
                const Tensor<uint8_t, Position::L1> slot_589 = sh_l1_as0.get(hw2_ep_carry);
                const GMTensor<uint8_t> view_759 = h_scale_ws[(h_row_base_l * 8)];
                gm_to_l1_mx_scale_nd2nz(slot_589, view_759, vm0_l, 8, 8);
                if (vm1_l > 0) {
                    if (vm1_l < 128) {
                        const Tensor<uint8_t, Position::L1> slot_590 = sh_l1_a1.get(hw2_ep_carry);
                        set_constant_to_l1(slot_590, (uint8_t)((uint8_t)(0)), 1024);
                        const Tensor<uint8_t, Position::L1> slot_591 = sh_l1_as1.get(hw2_ep_carry);
                        set_constant_to_l1(slot_591, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_592 = sh_l1_a1.get(hw2_ep_carry);
                    const int32_t add_567 = h_row_base_l + 128;
                    const GMTensor<uint8_t> view_760 = h_ws[(add_567 * 256)];
                    gm_to_l1_nd2nz(slot_592, view_760, vm1_l, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_593 = sh_l1_as1.get(hw2_ep_carry);
                    const GMTensor<uint8_t> view_761 = h_scale_ws[(add_567 * 8)];
                    gm_to_l1_mx_scale_nd2nz(slot_593, view_761, vm1_l, 8, 8);
                }
                const Tensor<uint8_t, Position::L1> slot_594 = sh_l1_w0.get(hw2_ep_carry);
                const GMTensor<uint8_t> view_762 = w_down_q[((flat_e_l * 1048576) + (col_cur_1 * 2048))];
                gm_to_l1_nd2nz(slot_594, view_762, 128, 256, 128, 2048);
                const Tensor<uint8_t, Position::L1> slot_595 = sh_l1_ws0.get(hw2_ep_carry);
                const GMTensor<uint8_t> view_763 = w_down_s[((flat_e_l * 32768) + (col_cur_1 * 64))];
                gm_to_l1_mx_scale_nd2nz(slot_595, view_763, 128, 8, 64);
                ev_hw2_ready.set();
                int32_t hw2_ep_2_state = hw2_ep_carry;
                for (int32_t k8_e = 0; k8_e < 7; k8_e += 1) {
                    const int32_t hw2_ep_carry_1 = (int32_t)(hw2_ep_2_state);
                    const int32_t add_578 = k8_e + 1;
                    const int32_t add_579 = hw2_ep_carry_1 + 1;
                    const int32_t h_row_3 = add_578 * 256;
                    const int32_t ks_off_3 = add_578 * 8;
                    ev_hw2_valid.wait();
                    if (vm0_l < 128) {
                        const Tensor<uint8_t, Position::L1> slot_596 = sh_l1_a0.get(add_579);
                        set_constant_to_l1(slot_596, (uint8_t)((uint8_t)(0)), 1024);
                        const Tensor<uint8_t, Position::L1> slot_597 = sh_l1_as0.get(add_579);
                        set_constant_to_l1(slot_597, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_598 = sh_l1_a0.get(add_579);
                    const int32_t add_580 = h_row_base_l + h_row_3;
                    const GMTensor<uint8_t> view_764 = h_ws[(add_580 * 256)];
                    gm_to_l1_nd2nz(slot_598, view_764, vm0_l, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_599 = sh_l1_as0.get(add_579);
                    const GMTensor<uint8_t> view_765 = h_scale_ws[(add_580 * 8)];
                    gm_to_l1_mx_scale_nd2nz(slot_599, view_765, vm0_l, 8, 8);
                    if (vm1_l > 0) {
                        if (vm1_l < 128) {
                            const Tensor<uint8_t, Position::L1> slot_600 = sh_l1_a1.get(add_579);
                            set_constant_to_l1(slot_600, (uint8_t)((uint8_t)(0)), 1024);
                            const Tensor<uint8_t, Position::L1> slot_601 = sh_l1_as1.get(add_579);
                            set_constant_to_l1(slot_601, (uint8_t)((uint8_t)(0)), 64);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<uint8_t, Position::L1> slot_602 = sh_l1_a1.get(add_579);
                        const int32_t add_587 = add_580 + 128;
                        const GMTensor<uint8_t> view_766 = h_ws[(add_587 * 256)];
                        gm_to_l1_nd2nz(slot_602, view_766, vm1_l, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_603 = sh_l1_as1.get(add_579);
                        const GMTensor<uint8_t> view_767 = h_scale_ws[(add_587 * 8)];
                        gm_to_l1_mx_scale_nd2nz(slot_603, view_767, vm1_l, 8, 8);
                    }
                    const Tensor<uint8_t, Position::L1> slot_604 = sh_l1_w0.get(add_579);
                    const GMTensor<uint8_t> view_768 =
                        w_down_q[(((flat_e_l * 1048576) + (col_cur_1 * 2048)) + h_row_3)];
                    gm_to_l1_nd2nz(slot_604, view_768, 128, 256, 128, 2048);
                    const Tensor<uint8_t, Position::L1> slot_605 = sh_l1_ws0.get(add_579);
                    const GMTensor<uint8_t> view_769 = w_down_s[(((flat_e_l * 32768) + (col_cur_1 * 64)) + ks_off_3)];
                    gm_to_l1_mx_scale_nd2nz(slot_605, view_769, 128, 8, 64);
                    ev_hw2_ready.set();
                    const bool cmp_308 = k8_e == 0;
                    int32_t is_init_e_2_state = 0;
                    if (cmp_308) {
                        is_init_e_2_state = 1;
                    } else {
                        is_init_e_2_state = 0;
                    }
                    const int32_t is_init_e_2 = (int32_t)(is_init_e_2_state);
                    ev_hw2_ready.wait();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_606 = sh_l1_w0.get(hw2_ep_carry_1);
                    const Tensor<uint8_t, Position::L1> view_770 = sh_l1_w0.get(hw2_ep_carry_1);
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_771 = sh_l1_w0.get(hw2_ep_carry_1).as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_607 = sh_l1_ws0.get(hw2_ep_carry_1);
                    l1_to_l0_mx<false>(l0b_w2_e4_0, view_771, slot_607, 128, 256, 128, 128);
                    ev_l0b1_ready.set();
                    ev_l0ah0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_608 = sh_l1_a0.get(hw2_ep_carry_1);
                    const Tensor<uint8_t, Position::L1> view_772 = sh_l1_a0.get(hw2_ep_carry_1);
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_773 = sh_l1_a0.get(hw2_ep_carry_1).as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_609 = sh_l1_as0.get(hw2_ep_carry_1);
                    l1_to_l0_mx<false>(l0a_d0_e4, view_773, slot_609, 128, 256, 128, 128);
                    ev_l0ah0_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_610 = sh_l1_w0.get(hw2_ep_carry_1);
                    const Tensor<uint8_t, Position::L1> view_774 = sh_l1_w0.get(hw2_ep_carry_1)[16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_775 =
                        sh_l1_w0.get(hw2_ep_carry_1).as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_611 = sh_l1_ws0.get(hw2_ep_carry_1);
                    l1_to_l0_mx<false>(l0b_w2_e4_1, view_775, slot_611[64], 128, 256, 128, 128);
                    ev_l0b2_ready.set();
                    ev_l0ah1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_612 = sh_l1_a1.get(hw2_ep_carry_1);
                    const Tensor<uint8_t, Position::L1> view_776 = sh_l1_a1.get(hw2_ep_carry_1);
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_777 = sh_l1_a1.get(hw2_ep_carry_1).as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_613 = sh_l1_as1.get(hw2_ep_carry_1);
                    l1_to_l0_mx<false>(l0a_d1_e4, view_777, slot_613, 128, 256, 128, 128);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    const bool cmp_309 = is_init_e_2 != 0;
                    if (cmp_309) {
                        mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_0, 128, 128, 128, true);
                    } else {
                        mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_0, 128, 128, 128, false);
                    }
                    ev_l0ah0_valid.set();
                    ev_l0ah0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_614 = sh_l1_a0.get(hw2_ep_carry_1);
                    const Tensor<uint8_t, Position::L1> view_778 = sh_l1_a0.get(hw2_ep_carry_1)[16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_779 =
                        sh_l1_a0.get(hw2_ep_carry_1).as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_615 = sh_l1_as0.get(hw2_ep_carry_1);
                    l1_to_l0_mx<false>(l0a_d0_e4, view_779, slot_615[64], 128, 256, 128, 128);
                    ev_l0ah0_ready.set();
                    ev_l0ah1_ready.wait();
                    if (cmp_309) {
                        mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_0, 128, 128, 128, true);
                    } else {
                        mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_0, 128, 128, 128, false);
                    }
                    ev_l0ah1_valid.set();
                    ev_l0b1_valid.set();
                    ev_l0ah1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_616 = sh_l1_a1.get(hw2_ep_carry_1);
                    const Tensor<uint8_t, Position::L1> view_780 = sh_l1_a1.get(hw2_ep_carry_1)[16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_781 =
                        sh_l1_a1.get(hw2_ep_carry_1).as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_617 = sh_l1_as1.get(hw2_ep_carry_1);
                    l1_to_l0_mx<false>(l0a_d1_e4, view_781, slot_617[64], 128, 256, 128, 128);
                    ev_hw2_valid.set();
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_1, 128, 128, 128, false);
                    ev_l0ah0_valid.set();
                    ev_l0ah1_ready.wait();
                    mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_1, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                    ev_l0b2_valid.set();
                    hw2_ep_2_state = add_579;
                }
                const int32_t hw2_ep_2 = (int32_t)(hw2_ep_2_state);
                ev_hw2_ready.wait();
                ev_l0b1_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_618 = sh_l1_w0.get(hw2_ep_2);
                const Tensor<uint8_t, Position::L1> view_782 = sh_l1_w0.get(hw2_ep_2);
                const Tensor<fp8_e4m3fn_t, Position::L1> view_783 = sh_l1_w0.get(hw2_ep_2).as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_619 = sh_l1_ws0.get(hw2_ep_2);
                l1_to_l0_mx<false>(l0b_w2_e4_0, view_783, slot_619, 128, 256, 128, 128);
                ev_l0b1_ready.set();
                ev_l0ah0_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_620 = sh_l1_a0.get(hw2_ep_2);
                const Tensor<uint8_t, Position::L1> view_784 = sh_l1_a0.get(hw2_ep_2);
                const Tensor<fp8_e4m3fn_t, Position::L1> view_785 = sh_l1_a0.get(hw2_ep_2).as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_621 = sh_l1_as0.get(hw2_ep_2);
                l1_to_l0_mx<false>(l0a_d0_e4, view_785, slot_621, 128, 256, 128, 128);
                ev_l0ah0_ready.set();
                ev_l0b2_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_622 = sh_l1_w0.get(hw2_ep_2);
                const Tensor<uint8_t, Position::L1> view_786 = sh_l1_w0.get(hw2_ep_2)[16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_787 = sh_l1_w0.get(hw2_ep_2).as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_623 = sh_l1_ws0.get(hw2_ep_2);
                l1_to_l0_mx<false>(l0b_w2_e4_1, view_787, slot_623[64], 128, 256, 128, 128);
                ev_l0b2_ready.set();
                ev_l0ah1_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_624 = sh_l1_a1.get(hw2_ep_2);
                const Tensor<uint8_t, Position::L1> view_788 = sh_l1_a1.get(hw2_ep_2);
                const Tensor<fp8_e4m3fn_t, Position::L1> view_789 = sh_l1_a1.get(hw2_ep_2).as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L1> slot_625 = sh_l1_as1.get(hw2_ep_2);
                l1_to_l0_mx<false>(l0a_d1_e4, view_789, slot_625, 128, 256, 128, 128);
                ev_l0ah1_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b1_ready.wait();
                mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_0, 128, 128, 128, false);
                ev_l0ah0_valid.set();
                ev_l0ah0_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_626 = sh_l1_a0.get(hw2_ep_2);
                const Tensor<uint8_t, Position::L1> view_790 = sh_l1_a0.get(hw2_ep_2)[16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_791 = sh_l1_a0.get(hw2_ep_2).as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_627 = sh_l1_as0.get(hw2_ep_2);
                l1_to_l0_mx<false>(l0a_d0_e4, view_791, slot_627[64], 128, 256, 128, 128);
                ev_l0ah0_ready.set();
                ev_l0ah1_ready.wait();
                mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_0, 128, 128, 128, false);
                ev_l0ah1_valid.set();
                ev_l0b1_valid.set();
                ev_l0ah1_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_628 = sh_l1_a1.get(hw2_ep_2);
                const Tensor<uint8_t, Position::L1> view_792 = sh_l1_a1.get(hw2_ep_2)[16384];
                const Tensor<fp8_e4m3fn_t, Position::L1> view_793 = sh_l1_a1.get(hw2_ep_2).as<fp8_e4m3fn_t>()[16384];
                const Tensor<uint8_t, Position::L1> slot_629 = sh_l1_as1.get(hw2_ep_2);
                l1_to_l0_mx<false>(l0a_d1_e4, view_793, slot_629[64], 128, 256, 128, 128);
                ev_hw2_valid.set();
                ev_l0ah1_ready.set();
                ev_l0ah0_ready.wait();
                ev_l0b2_ready.wait();
                mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_1, 128, 128, 128, false);
                ev_l0ah0_valid.set();
                ev_l0ah1_ready.wait();
                mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_1, 128, 128, 128, false);
                ev_l0ah1_valid.set();
                ev_l0b2_valid.set();
                const int32_t hw2_ep_3 = hw2_ep_2 + 1;
                ev_c0_ready.set();
                ev_c1_ready.set();
                ev_c0_ready.wait();
                const GMTensor<bfloat16_t> view_794 = sorted_output[((m0_l_64 * 512) + col_cur_1)];
                l0c_to_gm_nz2nd(view_794, l0c0, vm0_l, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                ev_c0_valid.set();
                ev_c1_ready.wait();
                const GMTensor<bfloat16_t> view_795 = sorted_output[((m1_l_64 * 512) + col_cur_1)];
                l0c_to_gm_nz2nd(view_795, l0c1, vm1_l, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                ev_c1_valid.set();
                hw2_ep_4_state = hw2_ep_3;
            }
        } else {
            ev_hw2_valid.wait();
            ev_hw2_valid.wait();
            ev_hw2_ready.set();
            ev_hw2_ready.set();
            ev_hw2_ready.wait();
            ev_hw2_ready.wait();
            ev_hw2_valid.set();
            ev_hw2_valid.set();
            set_fixpipe_spr<float, float>(true, false, 0.0f, 0, false, false);
            for (int32_t col_pair = 0; col_pair < 2; col_pair += 1) {
                const int32_t col_b = col_pair * 256;
                ev_c0_valid.wait();
                ev_c1_valid.wait();
                for (int32_t k8_e_1 = 0; k8_e_1 < 8; k8_e_1 += 1) {
                    const bool cmp_311 = k8_e_1 == 0;
                    int32_t is_init_e_5_state = 0;
                    if (cmp_311) {
                        is_init_e_5_state = 1;
                    } else {
                        is_init_e_5_state = 0;
                    }
                    const int32_t is_init_e_5 = (int32_t)(is_init_e_5_state);
                    const int32_t h_row_4 = k8_e_1 * 256;
                    const int32_t ks_off_4 = k8_e_1 * 8;
                    ev_w2_valid.wait();
                    if (vm0_l < 128) {
                        const Tensor<uint8_t, Position::L1> slot_630 = sh_l1_a0.slot[0];
                        set_constant_to_l1(slot_630, (uint8_t)((uint8_t)(0)), 1024);
                        const Tensor<uint8_t, Position::L1> slot_631 = sh_l1_as0.slot[0];
                        set_constant_to_l1(slot_631, (uint8_t)((uint8_t)(0)), 64);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<uint8_t, Position::L1> slot_632 = sh_l1_a0.slot[0];
                    const int32_t add_604 = h_row_base_l + h_row_4;
                    const GMTensor<uint8_t> view_796 = h_ws[(add_604 * 256)];
                    gm_to_l1_nd2nz(slot_632, view_796, vm0_l, 256, 128, 256);
                    const Tensor<uint8_t, Position::L1> slot_633 = sh_l1_as0.slot[0];
                    const GMTensor<uint8_t> view_797 = h_scale_ws[(add_604 * 8)];
                    gm_to_l1_mx_scale_nd2nz(slot_633, view_797, vm0_l, 8, 8);
                    const Tensor<uint8_t, Position::L1> slot_634 = sh_l1_w0.slot[0];
                    const int32_t add_610 = col_b + 128;
                    const GMTensor<uint8_t> view_798 = w_down_q[(((flat_e_l * 1048576) + (col_b * 2048)) + h_row_4)];
                    gm_to_l1_nd2nz(slot_634, view_798, 128, 256, 128, 2048);
                    const Tensor<uint8_t, Position::L1> slot_635 = sh_l1_ws0.slot[0];
                    const GMTensor<uint8_t> view_799 = w_down_s[(((flat_e_l * 32768) + (col_b * 64)) + ks_off_4)];
                    gm_to_l1_mx_scale_nd2nz(slot_635, view_799, 128, 8, 64);
                    const Tensor<uint8_t, Position::L1> slot_636 = sh_l1_w0.slot[1];
                    const GMTensor<uint8_t> view_800 = w_down_q[(((flat_e_l * 1048576) + (add_610 * 2048)) + h_row_4)];
                    gm_to_l1_nd2nz(slot_636, view_800, 128, 256, 128, 2048);
                    const Tensor<uint8_t, Position::L1> slot_637 = sh_l1_ws0.slot[1];
                    const GMTensor<uint8_t> view_801 = w_down_s[(((flat_e_l * 32768) + (add_610 * 64)) + ks_off_4)];
                    gm_to_l1_mx_scale_nd2nz(slot_637, view_801, 128, 8, 64);
                    ev_w2_ready.set();
                    ev_w2_ready.wait();
                    ev_l0ah0_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_638 = sh_l1_a0.slot[0];
                    const Tensor<uint8_t, Position::L1> view_802 = sh_l1_a0.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_803 = sh_l1_a0.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_639 = sh_l1_as0.slot[0];
                    l1_to_l0_mx<false>(l0a_d0_e4, view_803, slot_639, 128, 256, 128, 128);
                    ev_l0ah0_ready.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_640 = sh_l1_w0.slot[0];
                    const Tensor<uint8_t, Position::L1> view_804 = sh_l1_w0.slot[0];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_805 = sh_l1_w0.slot[0].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_641 = sh_l1_ws0.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_e4_0, view_805, slot_641, 128, 256, 128, 128);
                    ev_l0b1_ready.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_642 = sh_l1_w0.slot[1];
                    const Tensor<uint8_t, Position::L1> view_806 = sh_l1_w0.slot[1];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_807 = sh_l1_w0.slot[1].as<fp8_e4m3fn_t>();
                    const Tensor<uint8_t, Position::L1> slot_643 = sh_l1_ws0.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_e4_1, view_807, slot_643, 128, 256, 128, 128);
                    ev_l0b2_ready.set();
                    ev_l0ah1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_644 = sh_l1_a0.slot[0];
                    const Tensor<uint8_t, Position::L1> view_808 = sh_l1_a0.slot[0][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_809 = sh_l1_a0.slot[0].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_645 = sh_l1_as0.slot[0];
                    l1_to_l0_mx<false>(l0a_d1_e4, view_809, slot_645[64], 128, 256, 128, 128);
                    ev_l0ah1_ready.set();
                    ev_l0ah0_ready.wait();
                    ev_l0b1_ready.wait();
                    const bool cmp_313 = is_init_e_5 != 0;
                    if (cmp_313) {
                        mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_0, 128, 128, 128, true);
                    } else {
                        mmad_mx(l0c0, l0a_d0_e4, l0b_w2_e4_0, 128, 128, 128, false);
                    }
                    ev_l0b1_valid.set();
                    ev_l0b1_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_646 = sh_l1_w0.slot[0];
                    const Tensor<uint8_t, Position::L1> view_810 = sh_l1_w0.slot[0][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_811 = sh_l1_w0.slot[0].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_647 = sh_l1_ws0.slot[0];
                    l1_to_l0_mx<false>(l0b_w2_e4_0, view_811, slot_647[64], 128, 256, 128, 128);
                    ev_l0b1_ready.set();
                    ev_l0b2_ready.wait();
                    if (cmp_313) {
                        mmad_mx(l0c1, l0a_d0_e4, l0b_w2_e4_1, 128, 128, 128, true);
                    } else {
                        mmad_mx(l0c1, l0a_d0_e4, l0b_w2_e4_1, 128, 128, 128, false);
                    }
                    ev_l0ah0_valid.set();
                    ev_l0b2_valid.set();
                    ev_l0b2_valid.wait();
                    const Tensor<uint8_t, Position::L1> slot_648 = sh_l1_w0.slot[1];
                    const Tensor<uint8_t, Position::L1> view_812 = sh_l1_w0.slot[1][16384];
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_813 = sh_l1_w0.slot[1].as<fp8_e4m3fn_t>()[16384];
                    const Tensor<uint8_t, Position::L1> slot_649 = sh_l1_ws0.slot[1];
                    l1_to_l0_mx<false>(l0b_w2_e4_1, view_813, slot_649[64], 128, 256, 128, 128);
                    ev_w2_valid.set();
                    ev_l0b2_ready.set();
                    ev_l0ah1_ready.wait();
                    ev_l0b1_ready.wait();
                    mmad_mx(l0c0, l0a_d1_e4, l0b_w2_e4_0, 128, 128, 128, false);
                    ev_l0b1_valid.set();
                    ev_l0b2_ready.wait();
                    mmad_mx(l0c1, l0a_d1_e4, l0b_w2_e4_1, 128, 128, 128, false);
                    ev_l0ah1_valid.set();
                    ev_l0b2_valid.set();
                }
                ev_c0_ready.set();
                ev_c1_ready.set();
                ev_c0_ready.wait();
                const int64_t add_620 = m0_l_64 + vm0_l;
                const GMTensor<bfloat16_t> view_814 = sorted_output[((m0_l_64 * 512) + col_b)];
                l0c_to_gm_nz2nd(view_814, l0c0, vm0_l, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                ev_c0_valid.set();
                ev_c1_ready.wait();
                const GMTensor<bfloat16_t> view_815 = sorted_output[((m0_l_64 * 512) + (col_b + 128))];
                l0c_to_gm_nz2nd(view_815, l0c1, vm0_l, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                ev_c1_valid.set();
            }
            ev_w2_valid.wait();
            ev_w2_ready.set();
            ev_w2_ready.wait();
            ev_w2_valid.set();
        }
        CUBE_READY<PIPE_MTE2>(2);
        CUBE_READY<PIPE_MTE2>(2);
    }
    CUBE_READY<PIPE_FIX>(3);
    if (my_sh_tiles > 0) {
        PipeBarrier<PIPE_ALL>();
        const bool cmp_316 = has_mod != 0;
        int32_t n_fc2_halves_2_state = 0;
        if (cmp_316) {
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
            const int32_t sub_449 = (G - 1) - gid;
            const int32_t sh_tid_13 = sub_449 + (m0_idx_18 * G);
            const bool cmp_317 = sh_tid_13 < t0_sh;
            int32_t mod_id_69_state = 0;
            int32_t row_start_69_state = 0;
            int32_t vm_70_state = 0;
            if (cmp_317) {
                const int32_t row_start_65 = sh_tid_13 * 128;
                const int32_t vm_66 = Min(128, M0 - row_start_65);
                mod_id_69_state = 0;
                row_start_69_state = row_start_65;
                vm_70_state = vm_66;
            } else {
                const bool cmp_318 = sh_tid_13 < (t0_sh + t1_sh);
                int32_t mod_id_68_state = 0;
                int32_t row_start_68_state = 0;
                int32_t vm_69_state = 0;
                if (cmp_318) {
                    const int32_t local_t_26 = sh_tid_13 - t0_sh;
                    const int32_t row_start_66 = M0 + (local_t_26 * 128);
                    const int32_t vm_67 = Min(128, (M0 + M1) - row_start_66);
                    mod_id_68_state = 1;
                    row_start_68_state = row_start_66;
                    vm_69_state = vm_67;
                } else {
                    const int32_t local_t_27 = (sh_tid_13 - t0_sh) - t1_sh;
                    const int32_t add_627 = M0 + M1;
                    const int32_t row_start_67 = add_627 + (local_t_27 * 128);
                    const int32_t vm_68 = Min(128, (add_627 + M2) - row_start_67);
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
            const bool cmp_319 = m1_idx_14 < my_sh_tiles;
            int32_t can_pair_17_state = 0;
            int32_t row_start1_3_state = 0;
            int32_t vm_sh1_5_state = 0;
            if (cmp_319) {
                const int32_t sh_tid_14 = sub_449 + (m1_idx_14 * G);
                const bool cmp_320 = sh_tid_14 < t0_sh;
                int32_t mod_id_74_state = 0;
                int32_t row_start_74_state = 0;
                int32_t vm_75_state = 0;
                if (cmp_320) {
                    const int32_t row_start_70 = sh_tid_14 * 128;
                    const int32_t vm_71 = Min(128, M0 - row_start_70);
                    mod_id_74_state = 0;
                    row_start_74_state = row_start_70;
                    vm_75_state = vm_71;
                } else {
                    const bool cmp_321 = sh_tid_14 < (t0_sh + t1_sh);
                    int32_t mod_id_73_state = 0;
                    int32_t row_start_73_state = 0;
                    int32_t vm_74_state = 0;
                    if (cmp_321) {
                        const int32_t local_t_28 = sh_tid_14 - t0_sh;
                        const int32_t row_start_71 = M0 + (local_t_28 * 128);
                        const int32_t vm_72 = Min(128, (M0 + M1) - row_start_71);
                        mod_id_73_state = 1;
                        row_start_73_state = row_start_71;
                        vm_74_state = vm_72;
                    } else {
                        const int32_t local_t_29 = (sh_tid_14 - t0_sh) - t1_sh;
                        const int32_t add_632 = M0 + M1;
                        const int32_t row_start_72 = add_632 + (local_t_29 * 128);
                        const int32_t vm_73 = Min(128, (add_632 + M2) - row_start_72);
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
                const bool cmp_322 = has_mod == 0;
                int32_t can_pair_16_state = 0;
                if (cmp_322) {
                    can_pair_16_state = 1;
                } else {
                    const bool cmp_323 = mod_id_69 == mod_id_74;
                    int32_t can_pair_15_state = 0;
                    if (cmp_323) {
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
            const bool cmp_324 = can_pair_17 != 0;
            int32_t hw2_2b_9_state = 0;
            if (cmp_324) {
                const int32_t mul_232 = gid * M_max;
                const int32_t h_base0_1 = (mul_232 + m0_idx_18) * n_sh_h_chunks;
                const int32_t h_base1_1 = (mul_232 + m1_idx_14) * n_sh_h_chunks;
                ev_x_valid.wait();
                const bool cmp_325 = vm_70 < 128;
                if (cmp_325) {
                    const Tensor<uint8_t, Position::L1> slot_650 = l1_x_lo.slot[0];
                    set_constant_to_l1(slot_650, (uint8_t)((uint8_t)(0)), 1024);
                    if (has_mod != 0) {
                        const Tensor<uint8_t, Position::L1> slot_651 = l1_w1_wide.slot[0];
                        set_constant_to_l1(slot_651, (uint8_t)((uint8_t)(0)), 2048);
                    }
                }
                const bool cmp_327 = vm_sh1_5 < 128;
                if (cmp_327) {
                    const Tensor<uint8_t, Position::L1> slot_652 = l1_x_lo.slot[1];
                    set_constant_to_l1(slot_652, (uint8_t)((uint8_t)(0)), 1024);
                    if (has_mod != 0) {
                        const Tensor<uint8_t, Position::L1> slot_653 = l1_w1_wide.slot[1];
                        set_constant_to_l1(slot_653, (uint8_t)((uint8_t)(0)), 2048);
                    }
                }
                bool choice_4_state = false;
                if (cmp_325) {
                    choice_4_state = true;
                } else {
                    choice_4_state = cmp_327;
                }
                const bool choice_4 = (bool)(choice_4_state);
                if (choice_4) {
                    PipeBarrier<PIPE_MTE2>();
                }
                for (int32_t kp_sc = 0; kp_sc < 8; kp_sc += 1) {
                    const int32_t c_sc = kp_sc * 32;
                    const Tensor<uint8_t, Position::L1> slot_654 = l1_x_lo.slot[0];
                    const Tensor<uint8_t, Position::L1> view_816 =
                        l1_x_lo.slot[0][(((c_sc / 32) * 4096) + (c_sc % 32))];
                    const GMTensor<uint8_t> view_817 = sh_scale_ws[((h_base0_1 + kp_sc) * 1024)];
                    gm_to_l1_mx_scale_nd2nz(view_816, view_817, vm_70, 8, 8);
                    const Tensor<uint8_t, Position::L1> slot_655 = l1_x_lo.slot[1];
                    const Tensor<uint8_t, Position::L1> view_818 =
                        l1_x_lo.slot[1][(((c_sc / 32) * 4096) + (c_sc % 32))];
                    const GMTensor<uint8_t> view_819 = sh_scale_ws[((h_base1_1 + kp_sc) * 1024)];
                    gm_to_l1_mx_scale_nd2nz(view_818, view_819, vm_sh1_5, 8, 8);
                }
                if (has_mod != 0) {
                    for (int32_t kp_sc_1 = 0; kp_sc_1 < 8; kp_sc_1 += 1) {
                        const int32_t c_sc_1 = kp_sc_1 * 32;
                        const Tensor<uint8_t, Position::L1> slot_656 = l1_w1_wide.slot[0];
                        const Tensor<uint8_t, Position::L1> view_820 =
                            l1_w1_wide.slot[0][(((c_sc_1 / 32) * 4096) + (c_sc_1 % 32))];
                        const GMTensor<uint8_t> view_821 = sh_scale_ws[(((h_base0_1 + 8) + kp_sc_1) * 1024)];
                        gm_to_l1_mx_scale_nd2nz(view_820, view_821, vm_70, 8, 8);
                        const Tensor<uint8_t, Position::L1> slot_657 = l1_w1_wide.slot[1];
                        const Tensor<uint8_t, Position::L1> view_822 =
                            l1_w1_wide.slot[1][(((c_sc_1 / 32) * 4096) + (c_sc_1 % 32))];
                        const GMTensor<uint8_t> view_823 = sh_scale_ws[(((h_base1_1 + 8) + kp_sc_1) * 1024)];
                        gm_to_l1_mx_scale_nd2nz(view_822, view_823, vm_sh1_5, 8, 8);
                    }
                }
                ev_x_ready.set();
                ev_x_ready.wait();
                ev_w1_g_valid.wait();
                const Tensor<uint8_t, Position::L1> slot_658 = l1_w1_wide.slot[0];
                const Tensor<uint8_t, Position::L1> view_824 = l1_w1_wide.slot[0][32768];
                const Tensor<uint8_t, Position::L1> slot_659 = l1_w1_wide.slot[0];
                const Tensor<uint8_t, Position::L1> view_825 = l1_w1_wide.slot[0][40960];
                const GMTensor<uint8_t> view_826 = w_sh_fc2_s;
                gm_to_l1_mx_scale_nd2nz(view_824, view_826, 128, 64, 64);
                const GMTensor<uint8_t> view_827 = w_sh_fc2_s[8192];
                gm_to_l1_mx_scale_nd2nz(view_825, view_827, 128, 64, 64);
                ev_w1_g_ready.set();
                ev_w1_g_ready.wait();
                ev_w1_g_valid.set();
                ev_hw2_valid.wait();
                const bool cmp_332 = vm_70 < 128;
                if (cmp_332) {
                    const Tensor<uint8_t, Position::L1> slot_660 = sh_l1_a0.get(hw2_2b_carry);
                    set_constant_to_l1(slot_660, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_661 = sh_l1_a0.get(hw2_2b_carry);
                const GMTensor<uint8_t> view_828 = sh_h_ws[(h_base0_1 * 32768)];
                gm_to_l1_nd2nz(slot_661, view_828, vm_70, 256, 128, 256);
                const bool cmp_333 = vm_sh1_5 < 128;
                if (cmp_333) {
                    const Tensor<uint8_t, Position::L1> slot_662 = sh_l1_a1.get(hw2_2b_carry);
                    set_constant_to_l1(slot_662, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_663 = sh_l1_a1.get(hw2_2b_carry);
                const GMTensor<uint8_t> view_829 = sh_h_ws[(h_base1_1 * 32768)];
                gm_to_l1_nd2nz(slot_663, view_829, vm_sh1_5, 256, 128, 256);
                const Tensor<uint8_t, Position::L1> slot_664 = sh_l1_w0.get(hw2_2b_carry);
                const Tensor<uint8_t, Position::L1> slot_665 = sh_l1_w1.get(hw2_2b_carry);
                const GMTensor<uint8_t> view_830 = w_sh_fc2_q;
                gm_to_l1_nd2nz(slot_664, view_830, 128, 256, 128, 2048);
                const GMTensor<uint8_t> view_831 = w_sh_fc2_q[262144];
                gm_to_l1_nd2nz(slot_665, view_831, 128, 256, 128, 2048);
                ev_hw2_ready.set();
                const Tensor<uint8_t, Position::L1> slot_666 = sh_l1_a0.get(hw2_2b_carry);
                const Tensor<uint8_t, Position::L1> slot_667 = l1_x_lo.slot[0];
                const Tensor<uint8_t, Position::L1> slot_668 = sh_l1_w0.get(hw2_2b_carry);
                const Tensor<uint8_t, Position::L1> slot_669 = l1_w1_wide.slot[0];
                const Tensor<uint8_t, Position::L1> slot_670 = sh_l1_w1.get(hw2_2b_carry);
                const Tensor<uint8_t, Position::L1> slot_671 = l1_w1_wide.slot[0];
                const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_5 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L0B> slot_672 = l0b_w1_raw.slot[0];
                const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_5 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                const Tensor<uint8_t, Position::L0B> slot_673 = l0b_w2_raw.slot[0];
                const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_5 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                ev_hw2_ready.wait();
                ev_l0b0_valid.wait();
                const Tensor<uint8_t, Position::L1> view_832 = sh_l1_w0.get(hw2_2b_carry);
                const Tensor<fp8_e4m3fn_t, Position::L1> view_833 = sh_l1_w0.get(hw2_2b_carry).as<fp8_e4m3fn_t>();
                l1_to_l0_mx<false>(l0b0_5, view_833, slot_669[32768], 128, 2048, 128, 128);
                ev_l0b0_ready.set();
                ev_l0b1_valid.wait();
                const Tensor<uint8_t, Position::L1> view_834 = sh_l1_w1.get(hw2_2b_carry);
                const Tensor<fp8_e4m3fn_t, Position::L1> view_835 = sh_l1_w1.get(hw2_2b_carry).as<fp8_e4m3fn_t>();
                l1_to_l0_mx<false>(l0b1_5, view_835, slot_671[40960], 128, 2048, 128, 128);
                ev_l0b1_ready.set();
                ev_l0ah0_valid.wait();
                const Tensor<uint8_t, Position::L1> view_836 = sh_l1_a0.get(hw2_2b_carry);
                const Tensor<fp8_e4m3fn_t, Position::L1> view_837 = sh_l1_a0.get(hw2_2b_carry).as<fp8_e4m3fn_t>();
                l1_to_l0_mx<false>(l0a0_5, view_837, slot_667, 128, 256, 128, 128);
                ev_l0ah0_ready.set();
                const int32_t add_647 = hw2_2b_carry + 1;
                const int32_t h_slot0_1 = h_base0_1 + 1;
                const int32_t h_slot1_1 = h_base1_1 + 1;
                ev_hw2_valid.wait();
                if (cmp_332) {
                    const Tensor<uint8_t, Position::L1> slot_674 = sh_l1_a0.get(add_647);
                    set_constant_to_l1(slot_674, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_675 = sh_l1_a0.get(add_647);
                const GMTensor<uint8_t> view_838 = sh_h_ws[(h_slot0_1 * 32768)];
                gm_to_l1_nd2nz(slot_675, view_838, vm_70, 256, 128, 256);
                if (cmp_333) {
                    const Tensor<uint8_t, Position::L1> slot_676 = sh_l1_a1.get(add_647);
                    set_constant_to_l1(slot_676, (uint8_t)((uint8_t)(0)), 1024);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<uint8_t, Position::L1> slot_677 = sh_l1_a1.get(add_647);
                const GMTensor<uint8_t> view_839 = sh_h_ws[(h_slot1_1 * 32768)];
                gm_to_l1_nd2nz(slot_677, view_839, vm_sh1_5, 256, 128, 256);
                const Tensor<uint8_t, Position::L1> slot_678 = sh_l1_w0.get(add_647);
                const Tensor<uint8_t, Position::L1> slot_679 = sh_l1_w1.get(add_647);
                const GMTensor<uint8_t> view_840 = w_sh_fc2_q[256];
                gm_to_l1_nd2nz(slot_678, view_840, 128, 256, 128, 2048);
                const GMTensor<uint8_t> view_841 = w_sh_fc2_q[262400];
                gm_to_l1_nd2nz(slot_679, view_841, 128, 256, 128, 2048);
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
                    const bool cmp_336 = has_mod != 0;
                    int32_t fc2_step_1_state = 0;
                    int32_t hw2_2b_1_state = 0;
                    if (cmp_336) {
                        const Tensor<uint8_t, Position::L1> slot_680 = l1_x_lo.slot[0];
                        const Tensor<uint8_t, Position::L1> slot_681 = l1_x_lo.slot[1];
                        const Tensor<uint8_t, Position::L1> slot_682 = l1_w1_wide.slot[0];
                        const Tensor<uint8_t, Position::L1> ws_cur = l1_w1_wide.get(fc2_step_carry);
                        const int32_t add_648 = fc2_step_carry + 1;
                        const Tensor<uint8_t, Position::L1> ws_nxt = l1_w1_wide.get(add_648);
                        ev_w1_g_valid.wait();
                        const Tensor<uint8_t, Position::L1> slot_683 = l1_w1_wide.get(add_648);
                        const Tensor<uint8_t, Position::L1> view_842 = l1_w1_wide.get(add_648)[32768];
                        const Tensor<uint8_t, Position::L1> slot_684 = l1_w1_wide.get(add_648);
                        const Tensor<uint8_t, Position::L1> view_843 = l1_w1_wide.get(add_648)[40960];
                        const GMTensor<uint8_t> view_844 = w_mod_fc2_s[((mod_id_69 * 393216) + (col0 * 64))];
                        gm_to_l1_mx_scale_nd2nz(view_842, view_844, 128, 64, 64);
                        const GMTensor<uint8_t> view_845 = w_mod_fc2_s[((mod_id_69 * 393216) + (col1 * 64))];
                        gm_to_l1_mx_scale_nd2nz(view_843, view_845, 128, 64, 64);
                        int32_t hw2_5_state = hw2_2b_carry_1;
                        for (int32_t kp_loc = 0; kp_loc < 7; kp_loc += 1) {
                            const int32_t hw2_carry = (int32_t)(hw2_5_state);
                            const bool cmp_337 = kp_loc == 0;
                            int32_t is_first_2b_2_state = 0;
                            if (cmp_337) {
                                is_first_2b_2_state = 1;
                            } else {
                                is_first_2b_2_state = 0;
                            }
                            const int32_t is_first_2b_2 = (int32_t)(is_first_2b_2_state);
                            const Tensor<uint8_t, Position::L1> slot_685 = sh_l1_a0.get(hw2_carry);
                            const Tensor<uint8_t, Position::L1> slot_686 = sh_l1_a1.get(hw2_carry);
                            const Tensor<uint8_t, Position::L1> slot_687 = sh_l1_w0.get(hw2_carry);
                            const Tensor<uint8_t, Position::L1> slot_688 = sh_l1_w1.get(hw2_carry);
                            const int32_t add_653 = hw2_carry + 1;
                            const Tensor<uint8_t, Position::L1> slot_689 = sh_l1_a0.get(add_653);
                            const Tensor<uint8_t, Position::L1> slot_690 = sh_l1_w0.get(add_653);
                            const Tensor<uint8_t, Position::L1> slot_691 = sh_l1_w1.get(add_653);
                            const int32_t mul_234 = kp_loc * 4096;
                            const int32_t mul_235 = mul_234 + 4096;
                            const int32_t mul_236 = kp_loc * 128;
                            const int32_t add_659 = mul_236 + 32896;
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_6 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_4 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_692 = l0b_w1_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_6 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_693 = l0b_w2_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_6 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_694 = l0b_w2_raw.slot[1];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_4 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            const bool cmp_338 = is_first_2b_2 != 0;
                            if (cmp_338) {
                                mmad_mx(l0c0, l0a0_6, l0b0_6, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c0, l0a0_6, l0b0_6, 128, 128, 128, false);
                            }
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_846 = sh_l1_a1.get(hw2_carry);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_847 =
                                sh_l1_a1.get(hw2_carry).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a1_4, view_847, slot_681[mul_234], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            if (cmp_338) {
                                mmad_mx(l0c2, l0a1_4, l0b0_6, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c2, l0a1_4, l0b0_6, 128, 128, 128, false);
                            }
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_848 = sh_l1_w0.get(hw2_carry)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_849 =
                                sh_l1_w0.get(hw2_carry).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_4, view_849, ws_cur[(mul_236 + 32832)], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            if (cmp_338) {
                                mmad_mx(l0c1, l0a0_6, l0b1_6, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c1, l0a0_6, l0b1_6, 128, 128, 128, false);
                            }
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_850 = sh_l1_w1.get(hw2_carry)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_851 =
                                sh_l1_w1.get(hw2_carry).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_6, view_851, ws_cur[(mul_236 + 41024)], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            if (cmp_338) {
                                mmad_mx(l0c3, l0a1_4, l0b1_6, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c3, l0a1_4, l0b1_6, 128, 128, 128, false);
                            }
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_852 = sh_l1_a0.get(hw2_carry)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_853 =
                                sh_l1_a0.get(hw2_carry).as<fp8_e4m3fn_t>()[16384];
                            const int32_t add_663 = mul_234 + 64;
                            l1_to_l0_mx<false>(l0a0_6, view_853, slot_680[add_663], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_6, l0b0_6, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_854 = sh_l1_a1.get(hw2_carry)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_855 =
                                sh_l1_a1.get(hw2_carry).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_4, view_855, slot_681[add_663], 128, 256, 128, 128);
                            ev_hw2_valid.set();
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a1_4, l0b0_6, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_hw2_ready.wait();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_856 = sh_l1_w1.get(add_653);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_857 =
                                sh_l1_w1.get(add_653).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b1_6, view_857, ws_cur[(mul_236 + 41088)], 128, 2048, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c0, l0a0_6, l0b2_4, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_858 = sh_l1_w0.get(add_653);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_859 =
                                sh_l1_w0.get(add_653).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_6, view_859, ws_cur[add_659], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c2, l0a1_4, l0b2_4, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b2_valid.set();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_860 = sh_l1_a0.get(add_653);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_861 =
                                sh_l1_a0.get(add_653).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a0_6, view_861, slot_680[mul_235], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            const bool cmp_342 = kp_loc < 6;
                            bool do_load_2b_state = false;
                            if (cmp_342) {
                                do_load_2b_state = cmp_342;
                            } else {
                                do_load_2b_state = true;
                            }
                            const bool do_load_2b = (bool)(do_load_2b_state);
                            const int32_t ld_kp = kp_loc + 2;
                            const bool cmp_343 = kp_loc >= 6;
                            int32_t ld_kp_1_state = 0;
                            if (cmp_343) {
                                ld_kp_1_state = 8;
                            } else {
                                ld_kp_1_state = ld_kp;
                            }
                            const int32_t ld_kp_1 = (int32_t)(ld_kp_1_state);
                            if (do_load_2b) {
                                const int32_t add_667 = add_653 + 1;
                                const int32_t h_slot0_2 = h_base0_1 + ld_kp_1;
                                const int32_t h_slot1_2 = h_base1_1 + ld_kp_1;
                                ev_hw2_valid.wait();
                                if (vm_70 < 128) {
                                    const Tensor<uint8_t, Position::L1> slot_695 = sh_l1_a0.get(add_667);
                                    set_constant_to_l1(slot_695, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<uint8_t, Position::L1> slot_696 = sh_l1_a0.get(add_667);
                                const GMTensor<uint8_t> view_862 = sh_h_ws[(h_slot0_2 * 32768)];
                                gm_to_l1_nd2nz(slot_696, view_862, vm_70, 256, 128, 256);
                                if (vm_sh1_5 < 128) {
                                    const Tensor<uint8_t, Position::L1> slot_697 = sh_l1_a1.get(add_667);
                                    set_constant_to_l1(slot_697, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<uint8_t, Position::L1> slot_698 = sh_l1_a1.get(add_667);
                                const GMTensor<uint8_t> view_863 = sh_h_ws[(h_slot1_2 * 32768)];
                                gm_to_l1_nd2nz(slot_698, view_863, vm_sh1_5, 256, 128, 256);
                                const Tensor<uint8_t, Position::L1> slot_699 = sh_l1_w0.get(add_667);
                                const Tensor<uint8_t, Position::L1> slot_700 = sh_l1_w1.get(add_667);
                                if (ld_kp_1 < 8) {
                                    const int32_t k_off_7 = ld_kp_1 * 256;
                                    const GMTensor<uint8_t> view_864 = w_sh_fc2_q[((col0 * 2048) + k_off_7)];
                                    gm_to_l1_nd2nz(slot_699, view_864, 128, 256, 128, 2048);
                                    const GMTensor<uint8_t> view_865 = w_sh_fc2_q[((col1 * 2048) + k_off_7)];
                                    gm_to_l1_nd2nz(slot_700, view_865, 128, 256, 128, 2048);
                                } else {
                                    const int32_t sub_470 = ld_kp_1 + -8;
                                    const int32_t k_off_8 = sub_470 * 256;
                                    const GMTensor<uint8_t> view_866 =
                                        w_mod_fc2_q[(((mod_id_69 * 12582912) + (col0 * 2048)) + k_off_8)];
                                    gm_to_l1_nd2nz(slot_699, view_866, 128, 256, 128, 2048);
                                    const GMTensor<uint8_t> view_867 =
                                        w_mod_fc2_q[(((mod_id_69 * 12582912) + (col1 * 2048)) + k_off_8)];
                                    gm_to_l1_nd2nz(slot_700, view_867, 128, 256, 128, 2048);
                                }
                                ev_hw2_ready.set();
                            } else {
                                ev_hw2_valid.wait();
                                ev_hw2_ready.set();
                            }
                            hw2_5_state = add_653;
                        }
                        const int32_t hw2_5 = (int32_t)(hw2_5_state);
                        const Tensor<uint8_t, Position::L1> slot_701 = sh_l1_a0.get(hw2_5);
                        const Tensor<uint8_t, Position::L1> slot_702 = sh_l1_a1.get(hw2_5);
                        const Tensor<uint8_t, Position::L1> slot_703 = sh_l1_w0.get(hw2_5);
                        const Tensor<uint8_t, Position::L1> slot_704 = sh_l1_w1.get(hw2_5);
                        const int32_t add_676 = hw2_5 + 1;
                        const Tensor<uint8_t, Position::L1> slot_705 = sh_l1_a0.get(add_676);
                        const Tensor<uint8_t, Position::L1> slot_706 = sh_l1_w0.get(add_676);
                        const Tensor<uint8_t, Position::L1> slot_707 = sh_l1_w1.get(add_676);
                        const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_7 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                        const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_5 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                        const Tensor<uint8_t, Position::L0B> slot_708 = l0b_w1_raw.slot[0];
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_7 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                        const Tensor<uint8_t, Position::L0B> slot_709 = l0b_w2_raw.slot[0];
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_7 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                        const Tensor<uint8_t, Position::L0B> slot_710 = l0b_w2_raw.slot[1];
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_5 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                        ev_l0ah0_ready.wait();
                        ev_l0b0_ready.wait();
                        mmad_mx(l0c0, l0a0_7, l0b0_7, 128, 128, 128, false);
                        ev_l0ah1_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_868 = sh_l1_a1.get(hw2_5);
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_869 = sh_l1_a1.get(hw2_5).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0a1_5, view_869, slot_681[28672], 128, 256, 128, 128);
                        ev_l0ah1_ready.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c2, l0a1_5, l0b0_7, 128, 128, 128, false);
                        ev_l0b0_valid.set();
                        ev_l0b2_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_870 = sh_l1_w0.get(hw2_5)[16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_871 =
                            sh_l1_w0.get(hw2_5).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0b2_5, view_871, ws_cur[33728], 128, 2048, 128, 128);
                        ev_l0b2_ready.set();
                        ev_l0b1_ready.wait();
                        mmad_mx(l0c1, l0a0_7, l0b1_7, 128, 128, 128, false);
                        ev_l0ah0_valid.set();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_872 = sh_l1_w1.get(hw2_5)[16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_873 =
                            sh_l1_w1.get(hw2_5).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0b0_7, view_873, ws_cur[41920], 128, 2048, 128, 128);
                        ev_l0b0_ready.set();
                        mmad_mx(l0c3, l0a1_5, l0b1_7, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                        ev_l0b1_valid.set();
                        ev_l0ah0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_874 = sh_l1_a0.get(hw2_5)[16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_875 =
                            sh_l1_a0.get(hw2_5).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0a0_7, view_875, slot_680[28736], 128, 256, 128, 128);
                        ev_l0ah0_ready.set();
                        ev_l0ah0_ready.wait();
                        ev_l0b0_ready.wait();
                        mmad_mx(l0c1, l0a0_7, l0b0_7, 128, 128, 128, false);
                        ev_l0ah1_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_876 = sh_l1_a1.get(hw2_5)[16384];
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_877 =
                            sh_l1_a1.get(hw2_5).as<fp8_e4m3fn_t>()[16384];
                        l1_to_l0_mx<false>(l0a1_5, view_877, slot_681[28736], 128, 256, 128, 128);
                        ev_hw2_valid.set();
                        ev_l0ah1_ready.set();
                        ev_l0ah1_ready.wait();
                        mmad_mx(l0c3, l0a1_5, l0b0_7, 128, 128, 128, false);
                        ev_l0b0_valid.set();
                        ev_hw2_ready.wait();
                        ev_l0b1_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_878 = sh_l1_w1.get(add_676);
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_879 = sh_l1_w1.get(add_676).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b1_7, view_879, ws_nxt[40960], 128, 2048, 128, 128);
                        ev_l0b1_ready.set();
                        ev_l0b2_ready.wait();
                        mmad_mx(l0c0, l0a0_7, l0b2_5, 128, 128, 128, false);
                        ev_l0ah0_valid.set();
                        ev_l0b0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_880 = sh_l1_w0.get(add_676);
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_881 = sh_l1_w0.get(add_676).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0b0_7, view_881, ws_nxt[32768], 128, 2048, 128, 128);
                        ev_l0b0_ready.set();
                        mmad_mx(l0c2, l0a1_5, l0b2_5, 128, 128, 128, false);
                        ev_l0ah1_valid.set();
                        ev_l0b2_valid.set();
                        ev_l0ah0_valid.wait();
                        const Tensor<uint8_t, Position::L1> view_882 = sh_l1_a0.get(add_676);
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_883 = sh_l1_a0.get(add_676).as<fp8_e4m3fn_t>();
                        l1_to_l0_mx<false>(l0a0_7, view_883, slot_682, 128, 256, 128, 128);
                        ev_l0ah0_ready.set();
                        ev_w1_g_valid.set();
                        const int32_t add_679 = add_676 + 1;
                        const int32_t h_slot0_3 = h_base0_1 + 9;
                        const int32_t h_slot1_3 = h_base1_1 + 9;
                        ev_hw2_valid.wait();
                        if (vm_70 < 128) {
                            const Tensor<uint8_t, Position::L1> slot_711 = sh_l1_a0.get(add_679);
                            set_constant_to_l1(slot_711, (uint8_t)((uint8_t)(0)), 1024);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<uint8_t, Position::L1> slot_712 = sh_l1_a0.get(add_679);
                        const GMTensor<uint8_t> view_884 = sh_h_ws[(h_slot0_3 * 32768)];
                        gm_to_l1_nd2nz(slot_712, view_884, vm_70, 256, 128, 256);
                        if (vm_sh1_5 < 128) {
                            const Tensor<uint8_t, Position::L1> slot_713 = sh_l1_a1.get(add_679);
                            set_constant_to_l1(slot_713, (uint8_t)((uint8_t)(0)), 1024);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<uint8_t, Position::L1> slot_714 = sh_l1_a1.get(add_679);
                        const GMTensor<uint8_t> view_885 = sh_h_ws[(h_slot1_3 * 32768)];
                        gm_to_l1_nd2nz(slot_714, view_885, vm_sh1_5, 256, 128, 256);
                        const Tensor<uint8_t, Position::L1> slot_715 = sh_l1_w0.get(add_679);
                        const Tensor<uint8_t, Position::L1> slot_716 = sh_l1_w1.get(add_679);
                        const GMTensor<uint8_t> view_886 =
                            w_mod_fc2_q[(((mod_id_69 * 12582912) + (col0 * 2048)) + 256)];
                        gm_to_l1_nd2nz(slot_715, view_886, 128, 256, 128, 2048);
                        const GMTensor<uint8_t> view_887 =
                            w_mod_fc2_q[(((mod_id_69 * 12582912) + (col1 * 2048)) + 256)];
                        gm_to_l1_nd2nz(slot_716, view_887, 128, 256, 128, 2048);
                        ev_hw2_ready.set();
                        const int32_t add_683 = np_idx + 1;
                        const bool has_nxt_np = add_683 < 24;
                        const int32_t nxt_c0 = add_683 * 256;
                        const Tensor<uint8_t, Position::L1> slot_717 = l1_w1_wide.slot[0];
                        const Tensor<uint8_t, Position::L1> slot_718 = l1_w1_wide.slot[1];
                        const Tensor<uint8_t, Position::L1> slot_719 = l1_x_lo.slot[0];
                        const int32_t add_685 = nxt_c0 + 128;
                        const Tensor<uint8_t, Position::L1> ws_cur_1 = l1_w1_wide.get((fc2_step_carry + 1));
                        const int32_t add_686 = fc2_step_carry + 2;
                        const Tensor<uint8_t, Position::L1> ws_nxt_1 = l1_w1_wide.get(add_686);
                        ev_w1_g_valid.wait();
                        if (has_nxt_np) {
                            const Tensor<uint8_t, Position::L1> slot_720 = l1_w1_wide.get(add_686);
                            const Tensor<uint8_t, Position::L1> view_888 = l1_w1_wide.get(add_686)[32768];
                            const Tensor<uint8_t, Position::L1> slot_721 = l1_w1_wide.get(add_686);
                            const Tensor<uint8_t, Position::L1> view_889 = l1_w1_wide.get(add_686)[40960];
                            const GMTensor<uint8_t> view_890 = w_sh_fc2_s[(nxt_c0 * 64)];
                            gm_to_l1_mx_scale_nd2nz(view_888, view_890, 128, 64, 64);
                            const GMTensor<uint8_t> view_891 = w_sh_fc2_s[(add_685 * 64)];
                            gm_to_l1_mx_scale_nd2nz(view_889, view_891, 128, 64, 64);
                        }
                        int32_t hw2_8_state = add_676;
                        for (int32_t kp_loc_1 = 0; kp_loc_1 < 7; kp_loc_1 += 1) {
                            const int32_t hw2_carry_1 = (int32_t)(hw2_8_state);
                            const Tensor<uint8_t, Position::L1> slot_722 = sh_l1_a0.get(hw2_carry_1);
                            const Tensor<uint8_t, Position::L1> slot_723 = sh_l1_a1.get(hw2_carry_1);
                            const Tensor<uint8_t, Position::L1> slot_724 = sh_l1_w0.get(hw2_carry_1);
                            const Tensor<uint8_t, Position::L1> slot_725 = sh_l1_w1.get(hw2_carry_1);
                            const int32_t add_691 = hw2_carry_1 + 1;
                            const Tensor<uint8_t, Position::L1> slot_726 = sh_l1_a0.get(add_691);
                            const Tensor<uint8_t, Position::L1> slot_727 = sh_l1_w0.get(add_691);
                            const Tensor<uint8_t, Position::L1> slot_728 = sh_l1_w1.get(add_691);
                            const int32_t mul_238 = kp_loc_1 * 4096;
                            const int32_t mul_239 = mul_238 + 4096;
                            const int32_t mul_240 = kp_loc_1 * 128;
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_8 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_6 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_729 = l0b_w1_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_8 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_730 = l0b_w2_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_8 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_731 = l0b_w2_raw.slot[1];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_6 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c0, l0a0_8, l0b0_8, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_892 = sh_l1_a1.get(hw2_carry_1);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_893 =
                                sh_l1_a1.get(hw2_carry_1).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a1_6, view_893, slot_718[mul_238], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c2, l0a1_6, l0b0_8, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_894 = sh_l1_w0.get(hw2_carry_1)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_895 =
                                sh_l1_w0.get(hw2_carry_1).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_6, view_895, ws_cur_1[(mul_240 + 32832)], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c1, l0a0_8, l0b1_8, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_896 = sh_l1_w1.get(hw2_carry_1)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_897 =
                                sh_l1_w1.get(hw2_carry_1).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_8, view_897, ws_cur_1[(mul_240 + 41024)], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c3, l0a1_6, l0b1_8, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_898 = sh_l1_a0.get(hw2_carry_1)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_899 =
                                sh_l1_a0.get(hw2_carry_1).as<fp8_e4m3fn_t>()[16384];
                            const int32_t add_701 = mul_238 + 64;
                            l1_to_l0_mx<false>(l0a0_8, view_899, slot_717[add_701], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_8, l0b0_8, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_900 = sh_l1_a1.get(hw2_carry_1)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_901 =
                                sh_l1_a1.get(hw2_carry_1).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_6, view_901, slot_718[add_701], 128, 256, 128, 128);
                            ev_hw2_valid.set();
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a1_6, l0b0_8, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_hw2_ready.wait();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_902 = sh_l1_w1.get(add_691);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_903 =
                                sh_l1_w1.get(add_691).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b1_8, view_903, ws_cur_1[(mul_240 + 41088)], 128, 2048, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c0, l0a0_8, l0b2_6, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_904 = sh_l1_w0.get(add_691);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_905 =
                                sh_l1_w0.get(add_691).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_8, view_905, ws_cur_1[(mul_240 + 32896)], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c2, l0a1_6, l0b2_6, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b2_valid.set();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_906 = sh_l1_a0.get(add_691);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_907 =
                                sh_l1_a0.get(add_691).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a0_8, view_907, slot_717[mul_239], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            const bool cmp_353 = kp_loc_1 < 6;
                            bool do_load_2b_1_state = false;
                            if (cmp_353) {
                                do_load_2b_1_state = cmp_353;
                            } else {
                                do_load_2b_1_state = has_nxt_np;
                            }
                            const bool do_load_2b_1 = (bool)(do_load_2b_1_state);
                            const int32_t ld_kp_2 = kp_loc_1 + 10;
                            const bool cmp_354 = kp_loc_1 >= 6;
                            int32_t ld_col0_state = 0;
                            int32_t ld_col1_state = 0;
                            int32_t ld_kp_3_state = 0;
                            if (cmp_354) {
                                ld_col0_state = nxt_c0;
                                ld_col1_state = add_685;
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
                                const int32_t add_705 = add_691 + 1;
                                const int32_t h_slot0_4 = h_base0_1 + ld_kp_3;
                                const int32_t h_slot1_4 = h_base1_1 + ld_kp_3;
                                ev_hw2_valid.wait();
                                if (vm_70 < 128) {
                                    const Tensor<uint8_t, Position::L1> slot_732 = sh_l1_a0.get(add_705);
                                    set_constant_to_l1(slot_732, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<uint8_t, Position::L1> slot_733 = sh_l1_a0.get(add_705);
                                const GMTensor<uint8_t> view_908 = sh_h_ws[(h_slot0_4 * 32768)];
                                gm_to_l1_nd2nz(slot_733, view_908, vm_70, 256, 128, 256);
                                if (vm_sh1_5 < 128) {
                                    const Tensor<uint8_t, Position::L1> slot_734 = sh_l1_a1.get(add_705);
                                    set_constant_to_l1(slot_734, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<uint8_t, Position::L1> slot_735 = sh_l1_a1.get(add_705);
                                const GMTensor<uint8_t> view_909 = sh_h_ws[(h_slot1_4 * 32768)];
                                gm_to_l1_nd2nz(slot_735, view_909, vm_sh1_5, 256, 128, 256);
                                const Tensor<uint8_t, Position::L1> slot_736 = sh_l1_w0.get(add_705);
                                const Tensor<uint8_t, Position::L1> slot_737 = sh_l1_w1.get(add_705);
                                if (ld_kp_3 < 8) {
                                    const int32_t k_off_9 = ld_kp_3 * 256;
                                    const GMTensor<uint8_t> view_910 = w_sh_fc2_q[((ld_col0 * 2048) + k_off_9)];
                                    gm_to_l1_nd2nz(slot_736, view_910, 128, 256, 128, 2048);
                                    const GMTensor<uint8_t> view_911 = w_sh_fc2_q[((ld_col1 * 2048) + k_off_9)];
                                    gm_to_l1_nd2nz(slot_737, view_911, 128, 256, 128, 2048);
                                } else {
                                    const int32_t sub_483 = ld_kp_3 + -8;
                                    const int32_t k_off_10 = sub_483 * 256;
                                    const GMTensor<uint8_t> view_912 =
                                        w_mod_fc2_q[(((mod_id_69 * 12582912) + (ld_col0 * 2048)) + k_off_10)];
                                    gm_to_l1_nd2nz(slot_736, view_912, 128, 256, 128, 2048);
                                    const GMTensor<uint8_t> view_913 =
                                        w_mod_fc2_q[(((mod_id_69 * 12582912) + (ld_col1 * 2048)) + k_off_10)];
                                    gm_to_l1_nd2nz(slot_737, view_913, 128, 256, 128, 2048);
                                }
                                ev_hw2_ready.set();
                            } else {
                                ev_hw2_valid.wait();
                                ev_hw2_ready.set();
                            }
                            hw2_8_state = add_691;
                        }
                        const int32_t hw2_8 = (int32_t)(hw2_8_state);
                        int32_t hw2_11_state = 0;
                        if (has_nxt_np) {
                            const Tensor<uint8_t, Position::L1> slot_738 = sh_l1_a0.get(hw2_8);
                            const Tensor<uint8_t, Position::L1> slot_739 = sh_l1_a1.get(hw2_8);
                            const Tensor<uint8_t, Position::L1> slot_740 = sh_l1_w0.get(hw2_8);
                            const Tensor<uint8_t, Position::L1> slot_741 = sh_l1_w1.get(hw2_8);
                            const int32_t add_714 = hw2_8 + 1;
                            const Tensor<uint8_t, Position::L1> slot_742 = sh_l1_a0.get(add_714);
                            const Tensor<uint8_t, Position::L1> slot_743 = sh_l1_w0.get(add_714);
                            const Tensor<uint8_t, Position::L1> slot_744 = sh_l1_w1.get(add_714);
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_9 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_7 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_745 = l0b_w1_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_9 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_746 = l0b_w2_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_9 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_747 = l0b_w2_raw.slot[1];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_7 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c0, l0a0_9, l0b0_9, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_914 = sh_l1_a1.get(hw2_8);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_915 = sh_l1_a1.get(hw2_8).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a1_7, view_915, slot_718[28672], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c2, l0a1_7, l0b0_9, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_916 = sh_l1_w0.get(hw2_8)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_917 =
                                sh_l1_w0.get(hw2_8).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_7, view_917, ws_cur_1[33728], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c1, l0a0_9, l0b1_9, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_918 = sh_l1_w1.get(hw2_8)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_919 =
                                sh_l1_w1.get(hw2_8).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_9, view_919, ws_cur_1[41920], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c3, l0a1_7, l0b1_9, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_920 = sh_l1_a0.get(hw2_8)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_921 =
                                sh_l1_a0.get(hw2_8).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a0_9, view_921, slot_717[28736], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_9, l0b0_9, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_922 = sh_l1_a1.get(hw2_8)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_923 =
                                sh_l1_a1.get(hw2_8).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_7, view_923, slot_718[28736], 128, 256, 128, 128);
                            ev_hw2_valid.set();
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a1_7, l0b0_9, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_hw2_ready.wait();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_924 = sh_l1_w1.get(add_714);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_925 =
                                sh_l1_w1.get(add_714).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b1_9, view_925, ws_nxt_1[40960], 128, 2048, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c0, l0a0_9, l0b2_7, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_926 = sh_l1_w0.get(add_714);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_927 =
                                sh_l1_w0.get(add_714).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_9, view_927, ws_nxt_1[32768], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c2, l0a1_7, l0b2_7, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b2_valid.set();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_928 = sh_l1_a0.get(add_714);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_929 =
                                sh_l1_a0.get(add_714).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a0_9, view_929, slot_719, 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_w1_g_valid.set();
                            const int32_t add_717 = add_714 + 1;
                            const int32_t h_slot0_5 = h_base0_1 + 1;
                            const int32_t h_slot1_5 = h_base1_1 + 1;
                            ev_hw2_valid.wait();
                            if (vm_70 < 128) {
                                const Tensor<uint8_t, Position::L1> slot_748 = sh_l1_a0.get(add_717);
                                set_constant_to_l1(slot_748, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const Tensor<uint8_t, Position::L1> slot_749 = sh_l1_a0.get(add_717);
                            const GMTensor<uint8_t> view_930 = sh_h_ws[(h_slot0_5 * 32768)];
                            gm_to_l1_nd2nz(slot_749, view_930, vm_70, 256, 128, 256);
                            if (vm_sh1_5 < 128) {
                                const Tensor<uint8_t, Position::L1> slot_750 = sh_l1_a1.get(add_717);
                                set_constant_to_l1(slot_750, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const Tensor<uint8_t, Position::L1> slot_751 = sh_l1_a1.get(add_717);
                            const GMTensor<uint8_t> view_931 = sh_h_ws[(h_slot1_5 * 32768)];
                            gm_to_l1_nd2nz(slot_751, view_931, vm_sh1_5, 256, 128, 256);
                            const Tensor<uint8_t, Position::L1> slot_752 = sh_l1_w0.get(add_717);
                            const Tensor<uint8_t, Position::L1> slot_753 = sh_l1_w1.get(add_717);
                            const GMTensor<uint8_t> view_932 = w_sh_fc2_q[((nxt_c0 * 2048) + 256)];
                            gm_to_l1_nd2nz(slot_752, view_932, 128, 256, 128, 2048);
                            const GMTensor<uint8_t> view_933 = w_sh_fc2_q[((add_685 * 2048) + 256)];
                            gm_to_l1_nd2nz(slot_753, view_933, 128, 256, 128, 2048);
                            ev_hw2_ready.set();
                            hw2_11_state = add_714;
                        } else {
                            const Tensor<uint8_t, Position::L1> slot_754 = sh_l1_a0.get(hw2_8);
                            const Tensor<uint8_t, Position::L1> slot_755 = sh_l1_a1.get(hw2_8);
                            const Tensor<uint8_t, Position::L1> slot_756 = sh_l1_w0.get(hw2_8);
                            const Tensor<uint8_t, Position::L1> slot_757 = sh_l1_w1.get(hw2_8);
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_10 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_8 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_761 = l0b_w1_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_10 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_762 = l0b_w2_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_10 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_763 = l0b_w2_raw.slot[1];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_8 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c0, l0a0_10, l0b0_10, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_934 = sh_l1_a1.get(hw2_8);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_935 = sh_l1_a1.get(hw2_8).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a1_8, view_935, slot_718[28672], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c2, l0a1_8, l0b0_10, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_936 = sh_l1_w0.get(hw2_8)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_937 =
                                sh_l1_w0.get(hw2_8).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_8, view_937, ws_cur_1[33728], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c1, l0a0_10, l0b1_10, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_938 = sh_l1_w1.get(hw2_8)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_939 =
                                sh_l1_w1.get(hw2_8).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_10, view_939, ws_cur_1[41920], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c3, l0a1_8, l0b1_10, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_940 = sh_l1_a0.get(hw2_8)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_941 =
                                sh_l1_a0.get(hw2_8).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a0_10, view_941, slot_717[28736], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_10, l0b0_10, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_942 = sh_l1_a1.get(hw2_8)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_943 =
                                sh_l1_a1.get(hw2_8).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_8, view_943, slot_718[28736], 128, 256, 128, 128);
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
                            const int32_t hw2_10 = hw2_8 + 1;
                            ev_hw2_ready.wait();
                            ev_hw2_valid.wait();
                            ev_hw2_ready.set();
                            ev_l0b1_valid.wait();
                            ev_l0b1_ready.set();
                            ev_l0b0_valid.wait();
                            ev_l0b0_ready.set();
                            ev_l0ah0_valid.wait();
                            ev_l0ah0_ready.set();
                            hw2_11_state = hw2_10;
                        }
                        const int32_t hw2_11 = (int32_t)(hw2_11_state);
                        fc2_step_1_state = fc2_step_carry + 2;
                        hw2_2b_1_state = hw2_11;
                    } else {
                        const bool has_nxt_np_1 = (np_idx + 1) < 24;
                        const int32_t nxt_c0_1 = col0 + 256;
                        const Tensor<uint8_t, Position::L1> slot_764 = l1_x_lo.slot[0];
                        const Tensor<uint8_t, Position::L1> slot_765 = l1_x_lo.slot[1];
                        const Tensor<uint8_t, Position::L1> slot_766 = l1_x_lo.slot[0];
                        const int32_t add_723 = col0 + 384;
                        const Tensor<uint8_t, Position::L1> ws_cur_2 = l1_w1_wide.get(fc2_step_carry);
                        const int32_t add_724 = fc2_step_carry + 1;
                        const Tensor<uint8_t, Position::L1> ws_nxt_2 = l1_w1_wide.get(add_724);
                        ev_w1_g_valid.wait();
                        if (has_nxt_np_1) {
                            const Tensor<uint8_t, Position::L1> slot_767 = l1_w1_wide.get(add_724);
                            const Tensor<uint8_t, Position::L1> view_944 = l1_w1_wide.get(add_724)[32768];
                            const Tensor<uint8_t, Position::L1> slot_768 = l1_w1_wide.get(add_724);
                            const Tensor<uint8_t, Position::L1> view_945 = l1_w1_wide.get(add_724)[40960];
                            const GMTensor<uint8_t> view_946 = w_sh_fc2_s[(nxt_c0_1 * 64)];
                            gm_to_l1_mx_scale_nd2nz(view_944, view_946, 128, 64, 64);
                            const GMTensor<uint8_t> view_947 = w_sh_fc2_s[(add_723 * 64)];
                            gm_to_l1_mx_scale_nd2nz(view_945, view_947, 128, 64, 64);
                        }
                        int32_t hw2_13_state = hw2_2b_carry_1;
                        for (int32_t kp_loc_2 = 0; kp_loc_2 < 7; kp_loc_2 += 1) {
                            const int32_t hw2_carry_2 = (int32_t)(hw2_13_state);
                            const bool cmp_360 = kp_loc_2 == 0;
                            int32_t is_first_2b_6_state = 0;
                            if (cmp_360) {
                                is_first_2b_6_state = 1;
                            } else {
                                is_first_2b_6_state = 0;
                            }
                            const int32_t is_first_2b_6 = (int32_t)(is_first_2b_6_state);
                            const Tensor<uint8_t, Position::L1> slot_769 = sh_l1_a0.get(hw2_carry_2);
                            const Tensor<uint8_t, Position::L1> slot_770 = sh_l1_a1.get(hw2_carry_2);
                            const Tensor<uint8_t, Position::L1> slot_771 = sh_l1_w0.get(hw2_carry_2);
                            const Tensor<uint8_t, Position::L1> slot_772 = sh_l1_w1.get(hw2_carry_2);
                            const int32_t add_729 = hw2_carry_2 + 1;
                            const Tensor<uint8_t, Position::L1> slot_773 = sh_l1_a0.get(add_729);
                            const Tensor<uint8_t, Position::L1> slot_774 = sh_l1_w0.get(add_729);
                            const Tensor<uint8_t, Position::L1> slot_775 = sh_l1_w1.get(add_729);
                            const int32_t mul_242 = kp_loc_2 * 4096;
                            const int32_t mul_243 = mul_242 + 4096;
                            const int32_t mul_244 = kp_loc_2 * 128;
                            const int32_t add_735 = mul_244 + 32896;
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_11 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_9 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_776 = l0b_w1_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_11 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_777 = l0b_w2_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_11 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_778 = l0b_w2_raw.slot[1];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_9 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            const bool cmp_361 = is_first_2b_6 != 0;
                            if (cmp_361) {
                                mmad_mx(l0c0, l0a0_11, l0b0_11, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c0, l0a0_11, l0b0_11, 128, 128, 128, false);
                            }
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_948 = sh_l1_a1.get(hw2_carry_2);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_949 =
                                sh_l1_a1.get(hw2_carry_2).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a1_9, view_949, slot_765[mul_242], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            if (cmp_361) {
                                mmad_mx(l0c2, l0a1_9, l0b0_11, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c2, l0a1_9, l0b0_11, 128, 128, 128, false);
                            }
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_950 = sh_l1_w0.get(hw2_carry_2)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_951 =
                                sh_l1_w0.get(hw2_carry_2).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_9, view_951, ws_cur_2[(mul_244 + 32832)], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            if (cmp_361) {
                                mmad_mx(l0c1, l0a0_11, l0b1_11, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c1, l0a0_11, l0b1_11, 128, 128, 128, false);
                            }
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_952 = sh_l1_w1.get(hw2_carry_2)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_953 =
                                sh_l1_w1.get(hw2_carry_2).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_11, view_953, ws_cur_2[(mul_244 + 41024)], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            if (cmp_361) {
                                mmad_mx(l0c3, l0a1_9, l0b1_11, 128, 128, 128, true);
                            } else {
                                mmad_mx(l0c3, l0a1_9, l0b1_11, 128, 128, 128, false);
                            }
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_954 = sh_l1_a0.get(hw2_carry_2)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_955 =
                                sh_l1_a0.get(hw2_carry_2).as<fp8_e4m3fn_t>()[16384];
                            const int32_t add_739 = mul_242 + 64;
                            l1_to_l0_mx<false>(l0a0_11, view_955, slot_764[add_739], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_11, l0b0_11, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_956 = sh_l1_a1.get(hw2_carry_2)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_957 =
                                sh_l1_a1.get(hw2_carry_2).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_9, view_957, slot_765[add_739], 128, 256, 128, 128);
                            ev_hw2_valid.set();
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a1_9, l0b0_11, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_hw2_ready.wait();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_958 = sh_l1_w1.get(add_729);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_959 =
                                sh_l1_w1.get(add_729).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b1_11, view_959, ws_cur_2[(mul_244 + 41088)], 128, 2048, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c0, l0a0_11, l0b2_9, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_960 = sh_l1_w0.get(add_729);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_961 =
                                sh_l1_w0.get(add_729).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_11, view_961, ws_cur_2[add_735], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c2, l0a1_9, l0b2_9, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b2_valid.set();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_962 = sh_l1_a0.get(add_729);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_963 =
                                sh_l1_a0.get(add_729).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a0_11, view_963, slot_764[mul_243], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            const bool cmp_365 = kp_loc_2 < 6;
                            bool do_load_2b_2_state = false;
                            if (cmp_365) {
                                do_load_2b_2_state = cmp_365;
                            } else {
                                do_load_2b_2_state = has_nxt_np_1;
                            }
                            const bool do_load_2b_2 = (bool)(do_load_2b_2_state);
                            const int32_t ld_kp_4 = kp_loc_2 + 2;
                            const bool cmp_366 = kp_loc_2 >= 6;
                            int32_t ld_col0_1_state = 0;
                            int32_t ld_col1_1_state = 0;
                            int32_t ld_kp_5_state = 0;
                            if (cmp_366) {
                                ld_col0_1_state = nxt_c0_1;
                                ld_col1_1_state = add_723;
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
                                const int32_t add_743 = add_729 + 1;
                                const int32_t h_slot0_6 = h_base0_1 + ld_kp_5;
                                const int32_t h_slot1_6 = h_base1_1 + ld_kp_5;
                                ev_hw2_valid.wait();
                                if (vm_70 < 128) {
                                    const Tensor<uint8_t, Position::L1> slot_779 = sh_l1_a0.get(add_743);
                                    set_constant_to_l1(slot_779, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<uint8_t, Position::L1> slot_780 = sh_l1_a0.get(add_743);
                                const GMTensor<uint8_t> view_964 = sh_h_ws[(h_slot0_6 * 32768)];
                                gm_to_l1_nd2nz(slot_780, view_964, vm_70, 256, 128, 256);
                                if (vm_sh1_5 < 128) {
                                    const Tensor<uint8_t, Position::L1> slot_781 = sh_l1_a1.get(add_743);
                                    set_constant_to_l1(slot_781, (uint8_t)((uint8_t)(0)), 1024);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<uint8_t, Position::L1> slot_782 = sh_l1_a1.get(add_743);
                                const GMTensor<uint8_t> view_965 = sh_h_ws[(h_slot1_6 * 32768)];
                                gm_to_l1_nd2nz(slot_782, view_965, vm_sh1_5, 256, 128, 256);
                                const Tensor<uint8_t, Position::L1> slot_783 = sh_l1_w0.get(add_743);
                                const Tensor<uint8_t, Position::L1> slot_784 = sh_l1_w1.get(add_743);
                                if (ld_kp_5 < 8) {
                                    const int32_t k_off_11 = ld_kp_5 * 256;
                                    const GMTensor<uint8_t> view_966 = w_sh_fc2_q[((ld_col0_1 * 2048) + k_off_11)];
                                    gm_to_l1_nd2nz(slot_783, view_966, 128, 256, 128, 2048);
                                    const GMTensor<uint8_t> view_967 = w_sh_fc2_q[((ld_col1_1 * 2048) + k_off_11)];
                                    gm_to_l1_nd2nz(slot_784, view_967, 128, 256, 128, 2048);
                                } else {
                                    const int32_t sub_496 = ld_kp_5 + -8;
                                    const int32_t k_off_12 = sub_496 * 256;
                                    const GMTensor<uint8_t> view_968 =
                                        w_mod_fc2_q[(((mod_id_69 * 12582912) + (ld_col0_1 * 2048)) + k_off_12)];
                                    gm_to_l1_nd2nz(slot_783, view_968, 128, 256, 128, 2048);
                                    const GMTensor<uint8_t> view_969 =
                                        w_mod_fc2_q[(((mod_id_69 * 12582912) + (ld_col1_1 * 2048)) + k_off_12)];
                                    gm_to_l1_nd2nz(slot_784, view_969, 128, 256, 128, 2048);
                                }
                                ev_hw2_ready.set();
                            } else {
                                ev_hw2_valid.wait();
                                ev_hw2_ready.set();
                            }
                            hw2_13_state = add_729;
                        }
                        const int32_t hw2_13 = (int32_t)(hw2_13_state);
                        int32_t hw2_16_state = 0;
                        if (has_nxt_np_1) {
                            const Tensor<uint8_t, Position::L1> slot_785 = sh_l1_a0.get(hw2_13);
                            const Tensor<uint8_t, Position::L1> slot_786 = sh_l1_a1.get(hw2_13);
                            const Tensor<uint8_t, Position::L1> slot_787 = sh_l1_w0.get(hw2_13);
                            const Tensor<uint8_t, Position::L1> slot_788 = sh_l1_w1.get(hw2_13);
                            const int32_t add_752 = hw2_13 + 1;
                            const Tensor<uint8_t, Position::L1> slot_789 = sh_l1_a0.get(add_752);
                            const Tensor<uint8_t, Position::L1> slot_790 = sh_l1_w0.get(add_752);
                            const Tensor<uint8_t, Position::L1> slot_791 = sh_l1_w1.get(add_752);
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_12 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_10 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_792 = l0b_w1_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_12 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_793 = l0b_w2_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_12 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_794 = l0b_w2_raw.slot[1];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_10 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c0, l0a0_12, l0b0_12, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_970 = sh_l1_a1.get(hw2_13);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_971 = sh_l1_a1.get(hw2_13).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a1_10, view_971, slot_765[28672], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c2, l0a1_10, l0b0_12, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_972 = sh_l1_w0.get(hw2_13)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_973 =
                                sh_l1_w0.get(hw2_13).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_10, view_973, ws_cur_2[33728], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c1, l0a0_12, l0b1_12, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_974 = sh_l1_w1.get(hw2_13)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_975 =
                                sh_l1_w1.get(hw2_13).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_12, view_975, ws_cur_2[41920], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c3, l0a1_10, l0b1_12, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_976 = sh_l1_a0.get(hw2_13)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_977 =
                                sh_l1_a0.get(hw2_13).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a0_12, view_977, slot_764[28736], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_12, l0b0_12, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_978 = sh_l1_a1.get(hw2_13)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_979 =
                                sh_l1_a1.get(hw2_13).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_10, view_979, slot_765[28736], 128, 256, 128, 128);
                            ev_hw2_valid.set();
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c3, l0a1_10, l0b0_12, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_hw2_ready.wait();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_980 = sh_l1_w1.get(add_752);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_981 =
                                sh_l1_w1.get(add_752).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b1_12, view_981, ws_nxt_2[40960], 128, 2048, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c0, l0a0_12, l0b2_10, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_982 = sh_l1_w0.get(add_752);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_983 =
                                sh_l1_w0.get(add_752).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_12, view_983, ws_nxt_2[32768], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c2, l0a1_10, l0b2_10, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b2_valid.set();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_984 = sh_l1_a0.get(add_752);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_985 =
                                sh_l1_a0.get(add_752).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a0_12, view_985, slot_766, 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_w1_g_valid.set();
                            const int32_t add_755 = add_752 + 1;
                            const int32_t h_slot0_7 = h_base0_1 + 1;
                            const int32_t h_slot1_7 = h_base1_1 + 1;
                            ev_hw2_valid.wait();
                            if (vm_70 < 128) {
                                const Tensor<uint8_t, Position::L1> slot_795 = sh_l1_a0.get(add_755);
                                set_constant_to_l1(slot_795, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const Tensor<uint8_t, Position::L1> slot_796 = sh_l1_a0.get(add_755);
                            const GMTensor<uint8_t> view_986 = sh_h_ws[(h_slot0_7 * 32768)];
                            gm_to_l1_nd2nz(slot_796, view_986, vm_70, 256, 128, 256);
                            if (vm_sh1_5 < 128) {
                                const Tensor<uint8_t, Position::L1> slot_797 = sh_l1_a1.get(add_755);
                                set_constant_to_l1(slot_797, (uint8_t)((uint8_t)(0)), 1024);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const Tensor<uint8_t, Position::L1> slot_798 = sh_l1_a1.get(add_755);
                            const GMTensor<uint8_t> view_987 = sh_h_ws[(h_slot1_7 * 32768)];
                            gm_to_l1_nd2nz(slot_798, view_987, vm_sh1_5, 256, 128, 256);
                            const Tensor<uint8_t, Position::L1> slot_799 = sh_l1_w0.get(add_755);
                            const Tensor<uint8_t, Position::L1> slot_800 = sh_l1_w1.get(add_755);
                            const GMTensor<uint8_t> view_988 = w_sh_fc2_q[((nxt_c0_1 * 2048) + 256)];
                            gm_to_l1_nd2nz(slot_799, view_988, 128, 256, 128, 2048);
                            const GMTensor<uint8_t> view_989 = w_sh_fc2_q[((add_723 * 2048) + 256)];
                            gm_to_l1_nd2nz(slot_800, view_989, 128, 256, 128, 2048);
                            ev_hw2_ready.set();
                            hw2_16_state = add_752;
                        } else {
                            const Tensor<uint8_t, Position::L1> slot_801 = sh_l1_a0.get(hw2_13);
                            const Tensor<uint8_t, Position::L1> slot_802 = sh_l1_a1.get(hw2_13);
                            const Tensor<uint8_t, Position::L1> slot_803 = sh_l1_w0.get(hw2_13);
                            const Tensor<uint8_t, Position::L1> slot_804 = sh_l1_w1.get(hw2_13);
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_13 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_11 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_808 = l0b_w1_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_13 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_809 = l0b_w2_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_13 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_810 = l0b_w2_raw.slot[1];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_11 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c0, l0a0_13, l0b0_13, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_990 = sh_l1_a1.get(hw2_13);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_991 = sh_l1_a1.get(hw2_13).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a1_11, view_991, slot_765[28672], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah1_ready.wait();
                            mmad_mx(l0c2, l0a1_11, l0b0_13, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b2_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_992 = sh_l1_w0.get(hw2_13)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_993 =
                                sh_l1_w0.get(hw2_13).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_11, view_993, ws_cur_2[33728], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c1, l0a0_13, l0b1_13, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_994 = sh_l1_w1.get(hw2_13)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_995 =
                                sh_l1_w1.get(hw2_13).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_13, view_995, ws_cur_2[41920], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            mmad_mx(l0c3, l0a1_11, l0b1_13, 128, 128, 128, false);
                            ev_l0ah1_valid.set();
                            ev_l0b1_valid.set();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_996 = sh_l1_a0.get(hw2_13)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_997 =
                                sh_l1_a0.get(hw2_13).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a0_13, view_997, slot_764[28736], 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c1, l0a0_13, l0b0_13, 128, 128, 128, false);
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_998 = sh_l1_a1.get(hw2_13)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_999 =
                                sh_l1_a1.get(hw2_13).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_11, view_999, slot_765[28736], 128, 256, 128, 128);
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
                            const int32_t hw2_15 = hw2_13 + 1;
                            ev_hw2_ready.wait();
                            ev_hw2_valid.wait();
                            ev_hw2_ready.set();
                            ev_l0b1_valid.wait();
                            ev_l0b1_ready.set();
                            ev_l0b0_valid.wait();
                            ev_l0b0_ready.set();
                            ev_l0ah0_valid.wait();
                            ev_l0ah0_ready.set();
                            hw2_16_state = hw2_15;
                        }
                        const int32_t hw2_16 = (int32_t)(hw2_16_state);
                        fc2_step_1_state = fc2_step_carry + 1;
                        hw2_2b_1_state = hw2_16;
                    }
                    const int32_t fc2_step_1 = (int32_t)(fc2_step_1_state);
                    const int32_t hw2_2b_1 = (int32_t)(hw2_2b_1_state);
                    ev_c0_ready.set();
                    ev_c1_ready.set();
                    ev_c2_ready.set();
                    ev_c3_ready.set();
                    ev_c0_ready.wait();
                    const GMTensor<bfloat16_t> view_1000 = out_shared[((row_start_69 * 6144) + col0)];
                    l0c_to_gm_nz2nd(view_1000, l0c0, vm_70, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c0_valid.set();
                    ev_c1_ready.wait();
                    const GMTensor<bfloat16_t> view_1001 = out_shared[((row_start_69 * 6144) + col1)];
                    l0c_to_gm_nz2nd(view_1001, l0c1, vm_70, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c1_valid.set();
                    ev_c2_ready.wait();
                    const GMTensor<bfloat16_t> view_1002 = out_shared[((row_start1_3 * 6144) + col0)];
                    l0c_to_gm_nz2nd(
                        view_1002, l0c2, vm_sh1_5, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c2_valid.set();
                    ev_c3_ready.wait();
                    const GMTensor<bfloat16_t> view_1003 = out_shared[((row_start1_3 * 6144) + col1)];
                    l0c_to_gm_nz2nd(
                        view_1003, l0c3, vm_sh1_5, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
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
                    const bool cmp_372 = sh_tid_15 < t0_sh;
                    int32_t mod_id_79_state = 0;
                    int32_t row_start_79_state = 0;
                    int32_t vm_80_state = 0;
                    if (cmp_372) {
                        const int32_t row_start_75 = sh_tid_15 * 128;
                        const int32_t vm_76 = Min(128, M0 - row_start_75);
                        mod_id_79_state = 0;
                        row_start_79_state = row_start_75;
                        vm_80_state = vm_76;
                    } else {
                        const bool cmp_373 = sh_tid_15 < (t0_sh + t1_sh);
                        int32_t mod_id_78_state = 0;
                        int32_t row_start_78_state = 0;
                        int32_t vm_79_state = 0;
                        if (cmp_373) {
                            const int32_t local_t_30 = sh_tid_15 - t0_sh;
                            const int32_t row_start_76 = M0 + (local_t_30 * 128);
                            const int32_t vm_77 = Min(128, (M0 + M1) - row_start_76);
                            mod_id_78_state = 1;
                            row_start_78_state = row_start_76;
                            vm_79_state = vm_77;
                        } else {
                            const int32_t local_t_31 = (sh_tid_15 - t0_sh) - t1_sh;
                            const int32_t add_770 = M0 + M1;
                            const int32_t row_start_77 = add_770 + (local_t_31 * 128);
                            const int32_t vm_78 = Min(128, (add_770 + M2) - row_start_77);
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
                            const Tensor<uint8_t, Position::L1> slot_811 = l1_x_lo.slot[0];
                            const Tensor<uint8_t, Position::L1> slot_812 = l1_x_lo.slot[1];
                            const bool cmp_374 = h_half == 0;
                            if (cmp_374) {
                                const GMTensor<uint8_t> view_1004 = w_sh_fc2_s[(col0_1 * 64)];
                                gm_to_l1_mx_scale_nd2nz(slot_811, view_1004, 128, 64, 64);
                                const GMTensor<uint8_t> view_1005 = w_sh_fc2_s[(col1_1 * 64)];
                                gm_to_l1_mx_scale_nd2nz(slot_812, view_1005, 128, 64, 64);
                            } else {
                                const GMTensor<uint8_t> view_1006 = w_mod_fc2_s[((mod_id_79 * 393216) + (col0_1 * 64))];
                                gm_to_l1_mx_scale_nd2nz(slot_811, view_1006, 128, 64, 64);
                                const GMTensor<uint8_t> view_1007 = w_mod_fc2_s[((mod_id_79 * 393216) + (col1_1 * 64))];
                                gm_to_l1_mx_scale_nd2nz(slot_812, view_1007, 128, 64, 64);
                            }
                            const Tensor<uint8_t, Position::L1> slot_813 = l1_w1_wide.slot[0];
                            const Tensor<uint8_t, Position::L1> view_1008 = l1_w1_wide.slot[0];
                            const Tensor<uint8_t, Position::L1> slot_814 = l1_w1_wide.slot[1];
                            const Tensor<uint8_t, Position::L1> view_1009 = l1_w1_wide.slot[1];
                            if (cmp_374) {
                                const GMTensor<uint8_t> view_1010 = w_sh_fc2_s[(col2 * 64)];
                                gm_to_l1_mx_scale_nd2nz(view_1008, view_1010, 128, 64, 64);
                                const GMTensor<uint8_t> view_1011 = w_sh_fc2_s[(col3 * 64)];
                                gm_to_l1_mx_scale_nd2nz(view_1009, view_1011, 128, 64, 64);
                            } else {
                                const GMTensor<uint8_t> view_1012 = w_mod_fc2_s[((mod_id_79 * 393216) + (col2 * 64))];
                                gm_to_l1_mx_scale_nd2nz(view_1008, view_1012, 128, 64, 64);
                                const GMTensor<uint8_t> view_1013 = w_mod_fc2_s[((mod_id_79 * 393216) + (col3 * 64))];
                                gm_to_l1_mx_scale_nd2nz(view_1009, view_1013, 128, 64, 64);
                            }
                            ev_w1_g_ready.set();
                            ev_w1_g_ready.wait();
                            const int32_t h_slot = h_base_1 + kp_base;
                            ev_hw2_valid.wait();
                            if (vm_80 < 128) {
                                const Tensor<uint8_t, Position::L1> slot_815 = sh_l1_a0.get(hw2_2b_carry_4);
                                set_constant_to_l1(slot_815, (uint8_t)((uint8_t)(0)), 1024);
                                const Tensor<uint8_t, Position::L1> slot_816 = sh_l1_as0.get(hw2_2b_carry_4);
                                set_constant_to_l1(slot_816, (uint8_t)((uint8_t)(0)), 64);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const Tensor<uint8_t, Position::L1> slot_817 = sh_l1_a0.get(hw2_2b_carry_4);
                            const GMTensor<uint8_t> view_1014 = sh_h_ws[(h_slot * 32768)];
                            gm_to_l1_nd2nz(slot_817, view_1014, vm_80, 256, 128, 256);
                            const Tensor<uint8_t, Position::L1> slot_818 = sh_l1_as0.get(hw2_2b_carry_4);
                            const GMTensor<uint8_t> view_1015 = sh_scale_ws[(h_slot * 1024)];
                            gm_to_l1_mx_scale_nd2nz(slot_818, view_1015, vm_80, 8, 8);
                            const Tensor<uint8_t, Position::L1> slot_819 = sh_l1_w0.get(hw2_2b_carry_4);
                            const Tensor<uint8_t, Position::L1> slot_820 = sh_l1_w1.get(hw2_2b_carry_4);
                            const bool cmp_377 = kp_base < 8;
                            if (cmp_377) {
                                const int32_t k_off_13 = h_half * 2048;
                                const GMTensor<uint8_t> view_1016 = w_sh_fc2_q[((col0_1 * 2048) + k_off_13)];
                                gm_to_l1_nd2nz(slot_819, view_1016, 128, 256, 128, 2048);
                                const GMTensor<uint8_t> view_1017 = w_sh_fc2_q[((col1_1 * 2048) + k_off_13)];
                                gm_to_l1_nd2nz(slot_820, view_1017, 128, 256, 128, 2048);
                            } else {
                                const int32_t sub_529 = kp_base + -8;
                                const int32_t k_off_14 = sub_529 * 256;
                                const GMTensor<uint8_t> view_1018 =
                                    w_mod_fc2_q[(((mod_id_79 * 12582912) + (col0_1 * 2048)) + k_off_14)];
                                gm_to_l1_nd2nz(slot_819, view_1018, 128, 256, 128, 2048);
                                const GMTensor<uint8_t> view_1019 =
                                    w_mod_fc2_q[(((mod_id_79 * 12582912) + (col1_1 * 2048)) + k_off_14)];
                                gm_to_l1_nd2nz(slot_820, view_1019, 128, 256, 128, 2048);
                            }
                            const Tensor<uint8_t, Position::L1> slot_821 = sh_l1_a1.get(hw2_2b_carry_4);
                            const Tensor<uint8_t, Position::L1> slot_822 = l1_w1_wide.get(hw2_2b_carry_4);
                            const Tensor<uint8_t, Position::L1> view_1020 = l1_w1_wide.get(hw2_2b_carry_4)[32768];
                            if (cmp_377) {
                                const int32_t k_off_15 = h_half * 2048;
                                const GMTensor<uint8_t> view_1021 = w_sh_fc2_q[((col2 * 2048) + k_off_15)];
                                gm_to_l1_nd2nz(slot_821, view_1021, 128, 256, 128, 2048);
                                const GMTensor<uint8_t> view_1022 = w_sh_fc2_q[((col3 * 2048) + k_off_15)];
                                gm_to_l1_nd2nz(view_1020, view_1022, 128, 256, 128, 2048);
                            } else {
                                const int32_t sub_538 = kp_base + -8;
                                const int32_t k_off_16 = sub_538 * 256;
                                const GMTensor<uint8_t> view_1023 =
                                    w_mod_fc2_q[(((mod_id_79 * 12582912) + (col2 * 2048)) + k_off_16)];
                                gm_to_l1_nd2nz(slot_821, view_1023, 128, 256, 128, 2048);
                                const GMTensor<uint8_t> view_1024 =
                                    w_mod_fc2_q[(((mod_id_79 * 12582912) + (col3 * 2048)) + k_off_16)];
                                gm_to_l1_nd2nz(view_1020, view_1024, 128, 256, 128, 2048);
                            }
                            ev_hw2_ready.set();
                            int32_t hw2_2b_4_state = hw2_2b_carry_4;
                            for (int32_t kp_loc_3 = 0; kp_loc_3 < 7; kp_loc_3 += 1) {
                                const int32_t hw2_2b_carry_5 = (int32_t)(hw2_2b_4_state);
                                const int32_t add_799 = (kp_base + kp_loc_3) + 1;
                                const int32_t add_800 = hw2_2b_carry_5 + 1;
                                const int32_t h_slot_1 = h_base_1 + add_799;
                                ev_hw2_valid.wait();
                                if (vm_80 < 128) {
                                    const Tensor<uint8_t, Position::L1> slot_823 = sh_l1_a0.get(add_800);
                                    set_constant_to_l1(slot_823, (uint8_t)((uint8_t)(0)), 1024);
                                    const Tensor<uint8_t, Position::L1> slot_824 = sh_l1_as0.get(add_800);
                                    set_constant_to_l1(slot_824, (uint8_t)((uint8_t)(0)), 64);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<uint8_t, Position::L1> slot_825 = sh_l1_a0.get(add_800);
                                const GMTensor<uint8_t> view_1025 = sh_h_ws[(h_slot_1 * 32768)];
                                gm_to_l1_nd2nz(slot_825, view_1025, vm_80, 256, 128, 256);
                                const Tensor<uint8_t, Position::L1> slot_826 = sh_l1_as0.get(add_800);
                                const GMTensor<uint8_t> view_1026 = sh_scale_ws[(h_slot_1 * 1024)];
                                gm_to_l1_mx_scale_nd2nz(slot_826, view_1026, vm_80, 8, 8);
                                const Tensor<uint8_t, Position::L1> slot_827 = sh_l1_w0.get(add_800);
                                const Tensor<uint8_t, Position::L1> slot_828 = sh_l1_w1.get(add_800);
                                const bool cmp_380 = add_799 < 8;
                                if (cmp_380) {
                                    const int32_t k_off_17 = add_799 * 256;
                                    const GMTensor<uint8_t> view_1027 = w_sh_fc2_q[((col0_1 * 2048) + k_off_17)];
                                    gm_to_l1_nd2nz(slot_827, view_1027, 128, 256, 128, 2048);
                                    const GMTensor<uint8_t> view_1028 = w_sh_fc2_q[((col1_1 * 2048) + k_off_17)];
                                    gm_to_l1_nd2nz(slot_828, view_1028, 128, 256, 128, 2048);
                                } else {
                                    const int32_t k_off_18 = (add_799 - 8) * 256;
                                    const GMTensor<uint8_t> view_1029 =
                                        w_mod_fc2_q[(((mod_id_79 * 12582912) + (col0_1 * 2048)) + k_off_18)];
                                    gm_to_l1_nd2nz(slot_827, view_1029, 128, 256, 128, 2048);
                                    const GMTensor<uint8_t> view_1030 =
                                        w_mod_fc2_q[(((mod_id_79 * 12582912) + (col1_1 * 2048)) + k_off_18)];
                                    gm_to_l1_nd2nz(slot_828, view_1030, 128, 256, 128, 2048);
                                }
                                const Tensor<uint8_t, Position::L1> slot_829 = sh_l1_a1.get(add_800);
                                const Tensor<uint8_t, Position::L1> slot_830 = l1_w1_wide.get(add_800);
                                const Tensor<uint8_t, Position::L1> view_1031 = l1_w1_wide.get(add_800)[32768];
                                if (cmp_380) {
                                    const int32_t k_off_19 = add_799 * 256;
                                    const GMTensor<uint8_t> view_1032 = w_sh_fc2_q[((col2 * 2048) + k_off_19)];
                                    gm_to_l1_nd2nz(slot_829, view_1032, 128, 256, 128, 2048);
                                    const GMTensor<uint8_t> view_1033 = w_sh_fc2_q[((col3 * 2048) + k_off_19)];
                                    gm_to_l1_nd2nz(view_1031, view_1033, 128, 256, 128, 2048);
                                } else {
                                    const int32_t k_off_20 = (add_799 - 8) * 256;
                                    const GMTensor<uint8_t> view_1034 =
                                        w_mod_fc2_q[(((mod_id_79 * 12582912) + (col2 * 2048)) + k_off_20)];
                                    gm_to_l1_nd2nz(slot_829, view_1034, 128, 256, 128, 2048);
                                    const GMTensor<uint8_t> view_1035 =
                                        w_mod_fc2_q[(((mod_id_79 * 12582912) + (col3 * 2048)) + k_off_20)];
                                    gm_to_l1_nd2nz(view_1031, view_1035, 128, 256, 128, 2048);
                                }
                                ev_hw2_ready.set();
                                const bool cmp_382 = h_half == 0;
                                int32_t is_first_2bs_3_state = 0;
                                if (cmp_382) {
                                    const bool cmp_383 = kp_loc_3 == 0;
                                    int32_t is_first_2bs_2_state = 0;
                                    if (cmp_383) {
                                        is_first_2bs_2_state = 1;
                                    } else {
                                        is_first_2bs_2_state = 0;
                                    }
                                    is_first_2bs_3_state = (int32_t)(is_first_2bs_2_state);
                                } else {
                                    is_first_2bs_3_state = 0;
                                }
                                const int32_t is_first_2bs_3 = (int32_t)(is_first_2bs_3_state);
                                const Tensor<uint8_t, Position::L1> slot_831 = sh_l1_a0.get(hw2_2b_carry_5);
                                const Tensor<uint8_t, Position::L1> slot_832 = sh_l1_as0.get(hw2_2b_carry_5);
                                const Tensor<uint8_t, Position::L1> slot_833 = sh_l1_w0.get(hw2_2b_carry_5);
                                const Tensor<uint8_t, Position::L1> slot_834 = l1_x_lo.slot[0];
                                const Tensor<uint8_t, Position::L1> slot_835 = sh_l1_w1.get(hw2_2b_carry_5);
                                const Tensor<uint8_t, Position::L1> slot_836 = l1_x_lo.slot[1];
                                const Tensor<uint8_t, Position::L1> slot_837 = sh_l1_a1.get(hw2_2b_carry_5);
                                const Tensor<uint8_t, Position::L1> slot_838 = l1_w1_wide.slot[0];
                                const Tensor<uint8_t, Position::L1> view_1036 = l1_w1_wide.slot[0];
                                const Tensor<uint8_t, Position::L1> slot_839 = l1_w1_wide.get(hw2_2b_carry_5);
                                const Tensor<uint8_t, Position::L1> view_1037 = l1_w1_wide.get(hw2_2b_carry_5)[32768];
                                const Tensor<uint8_t, Position::L1> slot_840 = l1_w1_wide.slot[1];
                                const Tensor<uint8_t, Position::L1> view_1038 = l1_w1_wide.slot[1];
                                const int32_t mul_250 = kp_loc_3 * 128;
                                const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_14 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                                const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_12 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                                const Tensor<uint8_t, Position::L0B> slot_841 = l0b_w1_raw.slot[0];
                                const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_14 =
                                    l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                                const Tensor<uint8_t, Position::L0B> slot_842 = l0b_w2_raw.slot[0];
                                const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_14 =
                                    l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                                const Tensor<uint8_t, Position::L0B> slot_843 = l0b_w2_raw.slot[1];
                                const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_12 =
                                    l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                                ev_hw2_ready.wait();
                                ev_l0ah0_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1039 = sh_l1_a0.get(hw2_2b_carry_5);
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1040 =
                                    sh_l1_a0.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>();
                                l1_to_l0_mx<false>(l0a0_14, view_1040, slot_832, 128, 256, 128, 128);
                                ev_l0ah0_ready.set();
                                ev_l0b0_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1041 = sh_l1_w0.get(hw2_2b_carry_5);
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1042 =
                                    sh_l1_w0.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>();
                                l1_to_l0_mx<false>(l0b0_14, view_1042, slot_834[mul_250], 128, 2048, 128, 128);
                                ev_l0b0_ready.set();
                                ev_l0b1_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1043 = sh_l1_w1.get(hw2_2b_carry_5);
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1044 =
                                    sh_l1_w1.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>();
                                l1_to_l0_mx<false>(l0b1_14, view_1044, slot_836[mul_250], 128, 2048, 128, 128);
                                ev_l0b1_ready.set();
                                ev_l0b2_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1045 = sh_l1_a1.get(hw2_2b_carry_5);
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1046 =
                                    sh_l1_a1.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>();
                                l1_to_l0_mx<false>(l0b2_12, view_1046, view_1036[mul_250], 128, 2048, 128, 128);
                                ev_l0b2_ready.set();
                                ev_l0ah1_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1047 = sh_l1_a0.get(hw2_2b_carry_5)[16384];
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1048 =
                                    sh_l1_a0.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>()[16384];
                                l1_to_l0_mx<false>(l0a1_12, view_1048, slot_832[64], 128, 256, 128, 128);
                                ev_l0ah1_ready.set();
                                ev_l0ah0_ready.wait();
                                ev_l0b0_ready.wait();
                                const bool cmp_384 = is_first_2bs_3 != 0;
                                if (cmp_384) {
                                    mmad_mx(l0c0, l0a0_14, l0b0_14, 128, 128, 128, true);
                                } else {
                                    mmad_mx(l0c0, l0a0_14, l0b0_14, 128, 128, 128, false);
                                }
                                ev_l0b0_valid.set();
                                ev_l0b0_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1049 = l1_w1_wide.get(hw2_2b_carry_5)[32768];
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1050 =
                                    l1_w1_wide.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>()[32768];
                                l1_to_l0_mx<false>(l0b0_14, view_1050, view_1038[mul_250], 128, 2048, 128, 128);
                                ev_l0b0_ready.set();
                                ev_l0b1_ready.wait();
                                if (cmp_384) {
                                    mmad_mx(l0c1, l0a0_14, l0b1_14, 128, 128, 128, true);
                                } else {
                                    mmad_mx(l0c1, l0a0_14, l0b1_14, 128, 128, 128, false);
                                }
                                ev_l0b1_valid.set();
                                ev_l0b1_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1051 = sh_l1_w0.get(hw2_2b_carry_5)[16384];
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1052 =
                                    sh_l1_w0.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>()[16384];
                                const int32_t add_817 = mul_250 + 64;
                                l1_to_l0_mx<false>(l0b1_14, view_1052, slot_834[add_817], 128, 2048, 128, 128);
                                ev_l0b1_ready.set();
                                ev_l0b2_ready.wait();
                                if (cmp_384) {
                                    mmad_mx(l0c2, l0a0_14, l0b2_12, 128, 128, 128, true);
                                } else {
                                    mmad_mx(l0c2, l0a0_14, l0b2_12, 128, 128, 128, false);
                                }
                                ev_l0b2_valid.set();
                                ev_l0b2_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1053 = sh_l1_w1.get(hw2_2b_carry_5)[16384];
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1054 =
                                    sh_l1_w1.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>()[16384];
                                l1_to_l0_mx<false>(l0b2_12, view_1054, slot_836[add_817], 128, 2048, 128, 128);
                                ev_l0b2_ready.set();
                                ev_l0b0_ready.wait();
                                if (cmp_384) {
                                    mmad_mx(l0c3, l0a0_14, l0b0_14, 128, 128, 128, true);
                                } else {
                                    mmad_mx(l0c3, l0a0_14, l0b0_14, 128, 128, 128, false);
                                }
                                ev_l0ah0_valid.set();
                                ev_l0b0_valid.set();
                                ev_l0b0_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1055 = sh_l1_a1.get(hw2_2b_carry_5)[16384];
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1056 =
                                    sh_l1_a1.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>()[16384];
                                l1_to_l0_mx<false>(l0b0_14, view_1056, view_1036[add_817], 128, 2048, 128, 128);
                                ev_l0b0_ready.set();
                                ev_l0ah1_ready.wait();
                                ev_l0b1_ready.wait();
                                mmad_mx(l0c0, l0a1_12, l0b1_14, 128, 128, 128, false);
                                ev_l0b1_valid.set();
                                ev_l0b1_valid.wait();
                                const Tensor<uint8_t, Position::L1> view_1057 = l1_w1_wide.get(hw2_2b_carry_5)[49152];
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1058 =
                                    l1_w1_wide.get(hw2_2b_carry_5).as<fp8_e4m3fn_t>()[49152];
                                l1_to_l0_mx<false>(l0b1_14, view_1058, view_1038[add_817], 128, 2048, 128, 128);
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
                                hw2_2b_4_state = add_800;
                            }
                            const int32_t hw2_2b_4 = (int32_t)(hw2_2b_4_state);
                            const Tensor<uint8_t, Position::L1> slot_844 = sh_l1_a0.get(hw2_2b_4);
                            const Tensor<uint8_t, Position::L1> slot_845 = sh_l1_as0.get(hw2_2b_4);
                            const Tensor<uint8_t, Position::L1> slot_846 = sh_l1_w0.get(hw2_2b_4);
                            const Tensor<uint8_t, Position::L1> slot_847 = l1_x_lo.slot[0];
                            const Tensor<uint8_t, Position::L1> slot_848 = sh_l1_w1.get(hw2_2b_4);
                            const Tensor<uint8_t, Position::L1> slot_849 = l1_x_lo.slot[1];
                            const Tensor<uint8_t, Position::L1> slot_850 = sh_l1_a1.get(hw2_2b_4);
                            const Tensor<uint8_t, Position::L1> slot_851 = l1_w1_wide.slot[0];
                            const Tensor<uint8_t, Position::L1> view_1059 = l1_w1_wide.slot[0];
                            const Tensor<uint8_t, Position::L1> slot_852 = l1_w1_wide.get(hw2_2b_4);
                            const Tensor<uint8_t, Position::L1> view_1060 = l1_w1_wide.get(hw2_2b_4)[32768];
                            const Tensor<uint8_t, Position::L1> slot_853 = l1_w1_wide.slot[1];
                            const Tensor<uint8_t, Position::L1> view_1061 = l1_w1_wide.slot[1];
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_15 = l0a_x0_raw.as<fp8_e4m3fn_t>();
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_13 = l0a_x1_raw.as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_854 = l0b_w1_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_15 = l0b_w1_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_855 = l0b_w2_raw.slot[0];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_15 = l0b_w2_raw.slot[0].as<fp8_e4m3fn_t>();
                            const Tensor<uint8_t, Position::L0B> slot_856 = l0b_w2_raw.slot[1];
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_13 = l0b_w2_raw.slot[1].as<fp8_e4m3fn_t>();
                            ev_hw2_ready.wait();
                            ev_l0ah0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_1062 = sh_l1_a0.get(hw2_2b_4);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1063 =
                                sh_l1_a0.get(hw2_2b_4).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0a0_15, view_1063, slot_845, 128, 256, 128, 128);
                            ev_l0ah0_ready.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_1064 = sh_l1_w0.get(hw2_2b_4);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1065 =
                                sh_l1_w0.get(hw2_2b_4).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b0_15, view_1065, slot_847[896], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_1066 = sh_l1_w1.get(hw2_2b_4);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1067 =
                                sh_l1_w1.get(hw2_2b_4).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b1_15, view_1067, slot_849[896], 128, 2048, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_1068 = sh_l1_a1.get(hw2_2b_4);
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1069 =
                                sh_l1_a1.get(hw2_2b_4).as<fp8_e4m3fn_t>();
                            l1_to_l0_mx<false>(l0b2_13, view_1069, view_1059[896], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0ah1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_1070 = sh_l1_a0.get(hw2_2b_4)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1071 =
                                sh_l1_a0.get(hw2_2b_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0a1_13, view_1071, slot_845[64], 128, 256, 128, 128);
                            ev_l0ah1_ready.set();
                            ev_l0ah0_ready.wait();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c0, l0a0_15, l0b0_15, 128, 128, 128, false);
                            ev_l0b0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_1072 = l1_w1_wide.get(hw2_2b_4)[32768];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1073 =
                                l1_w1_wide.get(hw2_2b_4).as<fp8_e4m3fn_t>()[32768];
                            l1_to_l0_mx<false>(l0b0_15, view_1073, view_1061[896], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c1, l0a0_15, l0b1_15, 128, 128, 128, false);
                            ev_l0b1_valid.set();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_1074 = sh_l1_w0.get(hw2_2b_4)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1075 =
                                sh_l1_w0.get(hw2_2b_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b1_15, view_1075, slot_847[960], 128, 2048, 128, 128);
                            ev_l0b1_ready.set();
                            ev_l0b2_ready.wait();
                            mmad_mx(l0c2, l0a0_15, l0b2_13, 128, 128, 128, false);
                            ev_l0b2_valid.set();
                            ev_l0b2_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_1076 = sh_l1_w1.get(hw2_2b_4)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1077 =
                                sh_l1_w1.get(hw2_2b_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b2_13, view_1077, slot_849[960], 128, 2048, 128, 128);
                            ev_l0b2_ready.set();
                            ev_l0b0_ready.wait();
                            mmad_mx(l0c3, l0a0_15, l0b0_15, 128, 128, 128, false);
                            ev_l0ah0_valid.set();
                            ev_l0b0_valid.set();
                            ev_l0b0_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_1078 = sh_l1_a1.get(hw2_2b_4)[16384];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1079 =
                                sh_l1_a1.get(hw2_2b_4).as<fp8_e4m3fn_t>()[16384];
                            l1_to_l0_mx<false>(l0b0_15, view_1079, view_1059[960], 128, 2048, 128, 128);
                            ev_l0b0_ready.set();
                            ev_l0ah1_ready.wait();
                            ev_l0b1_ready.wait();
                            mmad_mx(l0c0, l0a1_13, l0b1_15, 128, 128, 128, false);
                            ev_l0b1_valid.set();
                            ev_l0b1_valid.wait();
                            const Tensor<uint8_t, Position::L1> view_1080 = l1_w1_wide.get(hw2_2b_4)[49152];
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1081 =
                                l1_w1_wide.get(hw2_2b_4).as<fp8_e4m3fn_t>()[49152];
                            l1_to_l0_mx<false>(l0b1_15, view_1081, view_1061[960], 128, 2048, 128, 128);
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
                        const GMTensor<bfloat16_t> view_1082 = out_shared[((row_start_79 * 6144) + col0_1)];
                        l0c_to_gm_nz2nd(
                            view_1082, l0c0, vm_80, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c0_valid.set();
                        ev_c1_ready.wait();
                        const GMTensor<bfloat16_t> view_1083 = out_shared[((row_start_79 * 6144) + col1_1)];
                        l0c_to_gm_nz2nd(
                            view_1083, l0c1, vm_80, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c1_valid.set();
                        ev_c2_ready.wait();
                        const GMTensor<bfloat16_t> view_1084 = out_shared[((row_start_79 * 6144) + col2)];
                        l0c_to_gm_nz2nd(
                            view_1084, l0c2, vm_80, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c2_valid.set();
                        ev_c3_ready.wait();
                        const GMTensor<bfloat16_t> view_1085 = out_shared[((row_start_79 * 6144) + col3)];
                        l0c_to_gm_nz2nd(
                            view_1085, l0c3, vm_80, 128, 6144, 128, false, 0.0f, 0, false, false, 4, 0, false);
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

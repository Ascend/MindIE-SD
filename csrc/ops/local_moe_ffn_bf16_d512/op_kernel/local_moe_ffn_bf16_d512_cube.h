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

__aicore__ inline void local_moe_ffn_bf16_d512_cube(GM_ADDR x_flat_, GM_ADDR topk_indices_, GM_ADDR topk_probs_,
    GM_ADDR w_gate_, GM_ADDR w_up_, GM_ADDR w_down_, GM_ADDR x_shared_, GM_ADDR w_sh_fc1_, GM_ADDR w_sh_fc2_,
    GM_ADDR w_mod_fc1_, GM_ADDR w_mod_fc2_, GM_ADDR sorted_output_, GM_ADDR sh_ws_, GM_ADDR sorted_token_row_,
    GM_ADDR row_to_sorted_pos_, GM_ADDR tile_sched_, GM_ADDR meta_out_, GM_ADDR out_routed_, GM_ADDR out_shared_,
    int32_t G, int32_t V, int32_t G2_tile_m, int32_t G2_hrows, int32_t H, int32_t S, int32_t E_per_h, int32_t Eh_pad,
    int32_t VH, int32_t E_pad, int32_t S_topk, int32_t S_pad_topk, int32_t N_cap, int32_t T_cap, int32_t H_dhead,
    int32_t R, int32_t E, int32_t M_sh, int32_t M_sh_buf, int32_t M0, int32_t M1, int32_t M2, int32_t M_max,
    int32_t SH_WS_SLOTS, int32_t has_mod, int32_t sh_predrain_waves, int32_t D_expert, int32_t D_hidden_sh,
    int32_t D_inter_sh, int32_t Sh_fc1_rows, GM_ADDR workspace) {
    GMTensor<bfloat16_t> x_flat((__gm__ bfloat16_t *)x_flat_);
    GMTensor<int32_t> topk_indices((__gm__ int32_t *)topk_indices_);
    GMTensor<float> topk_probs((__gm__ float *)topk_probs_);
    GMTensor<bfloat16_t> w_gate((__gm__ bfloat16_t *)w_gate_);
    GMTensor<bfloat16_t> w_up((__gm__ bfloat16_t *)w_up_);
    GMTensor<bfloat16_t> w_down((__gm__ bfloat16_t *)w_down_);
    GMTensor<bfloat16_t> x_shared((__gm__ bfloat16_t *)x_shared_);
    GMTensor<bfloat16_t> w_sh_fc1((__gm__ bfloat16_t *)w_sh_fc1_);
    GMTensor<bfloat16_t> w_sh_fc2((__gm__ bfloat16_t *)w_sh_fc2_);
    GMTensor<bfloat16_t> w_mod_fc1((__gm__ bfloat16_t *)w_mod_fc1_);
    GMTensor<bfloat16_t> w_mod_fc2((__gm__ bfloat16_t *)w_mod_fc2_);
    GMTensor<bfloat16_t> sorted_output((__gm__ bfloat16_t *)sorted_output_);
    GMTensor<bfloat16_t> sh_ws((__gm__ bfloat16_t *)sh_ws_);
    GMTensor<int32_t> sorted_token_row((__gm__ int32_t *)sorted_token_row_);
    GMTensor<int32_t> row_to_sorted_pos((__gm__ int32_t *)row_to_sorted_pos_);
    GMTensor<int32_t> tile_sched((__gm__ int32_t *)tile_sched_);
    GMTensor<int32_t> meta_out((__gm__ int32_t *)meta_out_);
    GMTensor<bfloat16_t> out_routed((__gm__ bfloat16_t *)out_routed_);
    GMTensor<bfloat16_t> out_shared((__gm__ bfloat16_t *)out_shared_);
    const int32_t gid = GetCubeIdx();
    const Buff<bfloat16_t, Position::L1, 2> l1_x((uint64_t)(0), (uint64_t)(262144));
    const Buff<bfloat16_t, Position::L1, 2> l1_w1((uint64_t)(131072), (uint64_t)(262144));
    const Buff<bfloat16_t, Position::L0A, 2> l0a((uint64_t)(0), (uint64_t)(32768));
    const Buff<bfloat16_t, Position::L0B, 2> l0b((uint64_t)(0), (uint64_t)(32768));
    const Tensor<float, Position::L0C> l0c0((uint64_t)(0));
    const Tensor<float, Position::L0C> l0c1((uint64_t)(65536));
    const Tensor<float, Position::L0C> l0c2((uint64_t)(131072));
    const Tensor<float, Position::L0C> l0c3((uint64_t)(196608));
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_g((uint64_t)(0), (uint64_t)(32768));
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_u((uint64_t)(66048), (uint64_t)(32768));
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 0> ev_w0_ready;
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 2> ev_w0_valid;
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 1> ev_w1_ready;
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 3> ev_w1_valid;
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 2> ev_x0_ready;
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 4> ev_x0_valid;
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 3> ev_x1_ready;
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 5> ev_x1_valid;
    DEvent<PIPE_MTE2, PIPE_MTE1, 0, 4, 5> ev_hw2_ready;
    DEvent<PIPE_MTE1, PIPE_MTE2, 2, 0, 1> ev_hw2_valid;
    DEvent<PIPE_MTE1, PIPE_M, 0, 0, 1> ev_l0a_ready;
    DEvent<PIPE_M, PIPE_MTE1, 2, 0, 1> ev_l0a_valid;
    DEvent<PIPE_MTE1, PIPE_M, 0, 2, 3> ev_l0b_ready;
    DEvent<PIPE_M, PIPE_MTE1, 2, 2, 3> ev_l0b_valid;
    SEvent<PIPE_M, PIPE_FIX, 0, 0> ev_c0_ready;
    SEvent<PIPE_FIX, PIPE_M, 1, 0> ev_c0_valid;
    SEvent<PIPE_M, PIPE_FIX, 0, 1> ev_c1_ready;
    SEvent<PIPE_FIX, PIPE_M, 1, 1> ev_c1_valid;
    SEvent<PIPE_M, PIPE_FIX, 0, 2> ev_c2_ready;
    SEvent<PIPE_FIX, PIPE_M, 1, 2> ev_c2_valid;
    SEvent<PIPE_M, PIPE_FIX, 0, 3> ev_c3_ready;
    SEvent<PIPE_FIX, PIPE_M, 1, 3> ev_c3_valid;
    const int32_t mul_1 = G2_tile_m * 512;
    const GMTensor<bfloat16_t> x_ws((__gm__ bfloat16_t *)(workspace + (0)));
    const GMTensor<bfloat16_t> h_ws((__gm__ bfloat16_t *)(workspace + (mul_1 * 2)));
    CUBE_READY<PIPE_MTE2>(0);
    CUBE_READY<PIPE_MTE2>(0);
    // sync.mutex cv id=1: the producer side; its 2 tokens are drained before the return
    CUBE_READY<PIPE_MTE2>(2);
    CUBE_READY<PIPE_MTE2>(2);
    const int32_t n_exp_chunks = D_expert / 128;
    const int32_t n_exp_pairs = n_exp_chunks / 2;
    const int32_t n_sh_chunks = D_inter_sh / 128;
    const int32_t sh_k_blocks = D_hidden_sh / 256;
    const int32_t sh_k_pairs = sh_k_blocks / 2;
    const int32_t idiv_41 = M0 / 128;
    const int32_t idiv_42 = M0 % 128;
    const bool idiv_43 = idiv_42 != 0;
    const bool idiv_44 = M0 < 0;
    const bool idiv_46 = idiv_44 == false;
    const bool idiv_47 = idiv_43 && idiv_46;
    const int32_t idiv_48 = (idiv_47) ? (1) : (0);
    const int32_t t0_sh = idiv_41 + idiv_48;
    const int32_t idiv_49 = M1 / 128;
    const int32_t idiv_50 = M1 % 128;
    const bool idiv_51 = idiv_50 != 0;
    const bool idiv_52 = M1 < 0;
    const bool idiv_54 = idiv_52 == false;
    const bool idiv_55 = idiv_51 && idiv_54;
    const int32_t idiv_56 = (idiv_55) ? (1) : (0);
    const int32_t t1_sh = idiv_49 + idiv_56;
    const int32_t idiv_57 = M2 / 128;
    const int32_t idiv_58 = M2 % 128;
    const bool idiv_59 = idiv_58 != 0;
    const bool idiv_60 = M2 < 0;
    const bool idiv_62 = idiv_60 == false;
    const bool idiv_63 = idiv_59 && idiv_62;
    const int32_t idiv_64 = (idiv_63) ? (1) : (0);
    const int32_t t2_sh = idiv_57 + idiv_64;
    const int32_t total_sh_tiles = (t0_sh + t1_sh) + t2_sh;
    const int32_t rgid = (G - 1) - gid;
    const int32_t rem_sh_tiles = Max(0, total_sh_tiles - rgid);
    const int32_t idiv_65 = rem_sh_tiles / G;
    const int32_t idiv_66 = rem_sh_tiles % G;
    const bool idiv_67 = idiv_66 != 0;
    const bool idiv_68 = rem_sh_tiles < 0;
    const bool idiv_69 = G < 0;
    const bool idiv_70 = idiv_68 == idiv_69;
    const bool idiv_71 = idiv_67 && idiv_70;
    const int32_t idiv_72 = (idiv_71) ? (1) : (0);
    const int32_t my_sh_tiles = idiv_65 + idiv_72;
    const int32_t idiv_73 = my_sh_tiles / 2;
    const int32_t idiv_74 = my_sh_tiles % 2;
    const bool idiv_75 = idiv_74 != 0;
    const bool idiv_76 = my_sh_tiles < 0;
    const bool idiv_78 = idiv_76 == false;
    const bool idiv_79 = idiv_75 && idiv_78;
    const int32_t idiv_80 = (idiv_79) ? (1) : (0);
    const int32_t n_sh_waves = idiv_73 + idiv_80;
    const bool cmp = has_mod != 0;
    int32_t n_sh_stripes_state = 0;
    if (cmp) {
        n_sh_stripes_state = n_sh_chunks * 2;
    } else {
        n_sh_stripes_state = n_sh_chunks;
    }
    const int32_t n_sh_stripes = (int32_t)(n_sh_stripes_state);
    if (my_sh_tiles > 0) {
        int32_t gu_beat_0a_7_state = 0;
        for (int32_t w_sh = 0; w_sh < n_sh_waves; w_sh += 1) {
            const int32_t gu_beat_0a_carry = (int32_t)(gu_beat_0a_7_state);
            const int32_t m0_idx = w_sh * 2;
            const int32_t m1_idx = m0_idx + 1;
            const int32_t rgid_1 = (G - 1) - gid;
            const int32_t sh_tid = rgid_1 + (m0_idx * G);
            const bool cmp_3 = sh_tid < t0_sh;
            int32_t mod_id_5_state = 0;
            int32_t row_start_5_state = 0;
            int32_t vm_5_state = 0;
            if (cmp_3) {
                const int32_t row_start_1 = sh_tid * 128;
                const int32_t vm_1 = Min(128, M0 - row_start_1);
                mod_id_5_state = 0;
                row_start_5_state = row_start_1;
                vm_5_state = vm_1;
            } else {
                const bool cmp_4 = sh_tid < (t0_sh + t1_sh);
                int32_t mod_id_4_state = 0;
                int32_t row_start_4_state = 0;
                int32_t vm_4_state = 0;
                if (cmp_4) {
                    const int32_t local_t = sh_tid - t0_sh;
                    const int32_t row_start_2 = M0 + (local_t * 128);
                    const int32_t vm_2 = Min(128, (M0 + M1) - row_start_2);
                    mod_id_4_state = 1;
                    row_start_4_state = row_start_2;
                    vm_4_state = vm_2;
                } else {
                    const int32_t local_t_1 = (sh_tid - t0_sh) - t1_sh;
                    const int32_t add_3 = M0 + M1;
                    const int32_t row_start_3 = add_3 + (local_t_1 * 128);
                    const int32_t vm_3 = Min(128, (add_3 + M2) - row_start_3);
                    mod_id_4_state = 2;
                    row_start_4_state = row_start_3;
                    vm_4_state = vm_3;
                }
                const int32_t mod_id_4 = (int32_t)(mod_id_4_state);
                const int32_t row_start_4 = (int32_t)(row_start_4_state);
                const int32_t vm_4 = (int32_t)(vm_4_state);
                mod_id_5_state = mod_id_4;
                row_start_5_state = row_start_4;
                vm_5_state = vm_4;
            }
            const int32_t mod_id_5 = (int32_t)(mod_id_5_state);
            const int32_t row_start_5 = (int32_t)(row_start_5_state);
            const int32_t vm_5 = (int32_t)(vm_5_state);
            const bool cmp_5 = m1_idx < my_sh_tiles;
            int32_t can_pair_5_state = 0;
            int32_t row_start1_1_state = 0;
            int32_t vm_sh1_1_state = 0;
            if (cmp_5) {
                const int32_t sh_tid_1 = rgid_1 + (m1_idx * G);
                const bool cmp_6 = sh_tid_1 < t0_sh;
                int32_t mod_id_11_state = 0;
                int32_t row_start_11_state = 0;
                int32_t vm_11_state = 0;
                if (cmp_6) {
                    const int32_t row_start_7 = sh_tid_1 * 128;
                    const int32_t vm_7 = Min(128, M0 - row_start_7);
                    mod_id_11_state = 0;
                    row_start_11_state = row_start_7;
                    vm_11_state = vm_7;
                } else {
                    const bool cmp_7 = sh_tid_1 < (t0_sh + t1_sh);
                    int32_t mod_id_10_state = 0;
                    int32_t row_start_10_state = 0;
                    int32_t vm_10_state = 0;
                    if (cmp_7) {
                        const int32_t local_t_2 = sh_tid_1 - t0_sh;
                        const int32_t row_start_8 = M0 + (local_t_2 * 128);
                        const int32_t vm_8 = Min(128, (M0 + M1) - row_start_8);
                        mod_id_10_state = 1;
                        row_start_10_state = row_start_8;
                        vm_10_state = vm_8;
                    } else {
                        const int32_t local_t_3 = (sh_tid_1 - t0_sh) - t1_sh;
                        const int32_t add_8 = M0 + M1;
                        const int32_t row_start_9 = add_8 + (local_t_3 * 128);
                        const int32_t vm_9 = Min(128, (add_8 + M2) - row_start_9);
                        mod_id_10_state = 2;
                        row_start_10_state = row_start_9;
                        vm_10_state = vm_9;
                    }
                    const int32_t mod_id_10 = (int32_t)(mod_id_10_state);
                    const int32_t row_start_10 = (int32_t)(row_start_10_state);
                    const int32_t vm_10 = (int32_t)(vm_10_state);
                    mod_id_11_state = mod_id_10;
                    row_start_11_state = row_start_10;
                    vm_11_state = vm_10;
                }
                const int32_t mod_id_11 = (int32_t)(mod_id_11_state);
                const int32_t row_start_11 = (int32_t)(row_start_11_state);
                const int32_t vm_11 = (int32_t)(vm_11_state);
                const bool cmp_8 = has_mod == 0;
                int32_t can_pair_4_state = 0;
                if (cmp_8) {
                    can_pair_4_state = 1;
                } else {
                    const bool cmp_9 = mod_id_5 == mod_id_11;
                    int32_t can_pair_3_state = 0;
                    if (cmp_9) {
                        can_pair_3_state = 1;
                    } else {
                        can_pair_3_state = 0;
                    }
                    can_pair_4_state = (int32_t)(can_pair_3_state);
                }
                can_pair_5_state = (int32_t)(can_pair_4_state);
                row_start1_1_state = row_start_11;
                vm_sh1_1_state = vm_11;
            } else {
                can_pair_5_state = 0;
                row_start1_1_state = 0;
                vm_sh1_1_state = 0;
            }
            const int32_t can_pair_5 = (int32_t)(can_pair_5_state);
            const int32_t row_start1_1 = (int32_t)(row_start1_1_state);
            const int32_t vm_sh1_1 = (int32_t)(vm_sh1_1_state);
            const bool cmp_10 = can_pair_5 != 0;
            int32_t gu_beat_0a_6_state = 0;
            if (cmp_10) {
                int32_t gu_beat_0a_2_state = gu_beat_0a_carry;
                for (int32_t s_sh = 0; s_sh < n_sh_stripes; s_sh += 1) {
                    const int32_t gu_beat_0a_carry_1 = (int32_t)(gu_beat_0a_2_state);
                    ev_c0_valid.wait();
                    ev_c1_valid.wait();
                    ev_c2_valid.wait();
                    ev_c3_valid.wait();
                    const Tensor<bfloat16_t, Position::L1> slot = l1_x.slot[0];
                    ev_w0_valid.wait();
                    if (s_sh < n_sh_chunks) {
                        const int32_t g_off = s_sh * 128;
                        const int32_t u_off = D_inter_sh + g_off;
                        const Tensor<bfloat16_t, Position::L1> view = l1_x.slot[0];
                        const GMTensor<bfloat16_t> view_1 = w_sh_fc1[(g_off * D_hidden_sh)];
                        gm_to_l1_nd2nz(view, view_1, 128, 256, 128, D_hidden_sh);
                        const Tensor<bfloat16_t, Position::L1> view_2 = l1_x.slot[0][32768];
                        const GMTensor<bfloat16_t> view_3 = w_sh_fc1[(u_off * D_hidden_sh)];
                        gm_to_l1_nd2nz(view_2, view_3, 128, 256, 128, D_hidden_sh);
                    } else {
                        const int32_t g_off_1 = (s_sh - n_sh_chunks) * 128;
                        const int32_t u_off_1 = D_inter_sh + g_off_1;
                        const Tensor<bfloat16_t, Position::L1> view_4 = l1_x.slot[0];
                        const GMTensor<bfloat16_t> view_5 =
                            w_mod_fc1[((mod_id_5 * (Sh_fc1_rows * D_hidden_sh)) + (g_off_1 * D_hidden_sh))];
                        gm_to_l1_nd2nz(view_4, view_5, 128, 256, 128, D_hidden_sh);
                        const Tensor<bfloat16_t, Position::L1> view_6 = l1_x.slot[0][32768];
                        const GMTensor<bfloat16_t> view_7 =
                            w_mod_fc1[((mod_id_5 * (Sh_fc1_rows * D_hidden_sh)) + (u_off_1 * D_hidden_sh))];
                        gm_to_l1_nd2nz(view_6, view_7, 128, 256, 128, D_hidden_sh);
                    }
                    ev_w0_ready.set();
                    const Tensor<bfloat16_t, Position::L1> slot_1 = l1_w1.slot[0];
                    const int64_t r0_64 = (int64_t)(row_start_5);
                    const int64_t r1_64 = (int64_t)(row_start1_1);
                    ev_x0_valid.wait();
                    const bool cmp_12 = vm_5 < 128;
                    bool choice_state = false;
                    if (cmp_12) {
                        choice_state = true;
                    } else {
                        choice_state = vm_sh1_1 < 128;
                    }
                    const bool choice = (bool)(choice_state);
                    if (choice) {
                        set_constant_to_l1(slot_1, (bfloat16_t)(0.0f), 4096);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<bfloat16_t, Position::L1> view_8 = l1_w1.slot[0];
                    const GMTensor<bfloat16_t> view_9 = x_shared[(r0_64 * D_hidden_sh)];
                    gm_to_l1_nd2nz(view_8, view_9, vm_5, 256, 128, D_hidden_sh);
                    const Tensor<bfloat16_t, Position::L1> view_10 = l1_w1.slot[0][32768];
                    const GMTensor<bfloat16_t> view_11 = x_shared[(r1_64 * D_hidden_sh)];
                    gm_to_l1_nd2nz(view_10, view_11, vm_sh1_1, 256, 128, D_hidden_sh);
                    ev_x0_ready.set();
                    if (sh_k_blocks == 1) {
                        const Tensor<bfloat16_t, Position::L1> slot_2 = l1_w1.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_3 = l1_x.slot[0];
                        ev_w0_ready.wait();
                        ev_x0_ready.wait();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_4 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_12 = l1_w1.slot[0];
                        l1_to_l0<false>(slot_4, view_12, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_5 = l0b.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_13 = l1_x.slot[0];
                        l1_to_l0<false>(slot_5, view_13, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_6 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_7 = l0b.slot[0];
                        mmad(l0c0, slot_6, slot_7, 128, 128, 128, true);
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_8 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_14 = l1_w1.slot[0][32768];
                        l1_to_l0<false>(slot_8, view_14, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0a_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_9 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_10 = l0b.slot[0];
                        mmad(l0c2, slot_9, slot_10, 128, 128, 128, true);
                        ev_l0b_valid.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_11 = l0b.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_15 = l1_x.slot[0][32768];
                        l1_to_l0<false>(slot_11, view_15, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_12 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_13 = l0b.slot[1];
                        mmad(l0c1, slot_12, slot_13, 128, 128, 128, true);
                        ev_l0a_valid.set();
                        const Tensor<bfloat16_t, Position::L0A> slot_14 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_15 = l0b.slot[1];
                        mmad(l0c3, slot_14, slot_15, 128, 128, 128, true);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_16 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_16 = l1_w1.slot[0][16384];
                        l1_to_l0<false>(slot_16, view_16, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_17 = l0b.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_17 = l1_x.slot[0][16384];
                        l1_to_l0<false>(slot_17, view_17, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_18 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_19 = l0b.slot[0];
                        mmad(l0c0, slot_18, slot_19, 128, 128, 128, false);
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_20 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_18 = l1_w1.slot[0][49152];
                        l1_to_l0<false>(slot_20, view_18, 128, 512, 128, 128);
                        ev_x0_valid.set();
                        ev_l0a_ready.set();
                        ev_l0a_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_21 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_22 = l0b.slot[0];
                        mmad(l0c2, slot_21, slot_22, 128, 128, 128, false);
                        ev_l0b_valid.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_23 = l0b.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_19 = l1_x.slot[0][49152];
                        l1_to_l0<false>(slot_23, view_19, 128, 512, 128, 128);
                        ev_w0_valid.set();
                        ev_l0b_ready.set();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_24 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_25 = l0b.slot[1];
                        mmad(l0c1, slot_24, slot_25, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        const Tensor<bfloat16_t, Position::L0A> slot_26 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_27 = l0b.slot[1];
                        mmad(l0c3, slot_26, slot_27, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                    } else {
                        if ((sh_k_blocks & 1) == 0) {
                            const int32_t sub_19 = sh_k_pairs + -1;
                            for (int32_t kb_pair = 0; kb_pair < sub_19; kb_pair += 1) {
                                const int32_t k1 = ((kb_pair * 2) + 1) * 256;
                                const int32_t k2 = k1 + 256;
                                const bool cmp_16 = kb_pair == 0;
                                int32_t is_first_kb_state = 0;
                                if (cmp_16) {
                                    is_first_kb_state = 1;
                                } else {
                                    is_first_kb_state = 0;
                                }
                                const int32_t is_first_kb = (int32_t)(is_first_kb_state);
                                const Tensor<bfloat16_t, Position::L1> slot_28 = l1_x.slot[1];
                                ev_w1_valid.wait();
                                const bool cmp_17 = s_sh < n_sh_chunks;
                                if (cmp_17) {
                                    const int32_t g_off_2 = s_sh * 128;
                                    const int32_t u_off_2 = D_inter_sh + g_off_2;
                                    const Tensor<bfloat16_t, Position::L1> view_20 = l1_x.slot[1];
                                    const GMTensor<bfloat16_t> view_21 = w_sh_fc1[((g_off_2 * D_hidden_sh) + k1)];
                                    gm_to_l1_nd2nz(view_20, view_21, 128, 256, 128, D_hidden_sh);
                                    const Tensor<bfloat16_t, Position::L1> view_22 = l1_x.slot[1][32768];
                                    const GMTensor<bfloat16_t> view_23 = w_sh_fc1[((u_off_2 * D_hidden_sh) + k1)];
                                    gm_to_l1_nd2nz(view_22, view_23, 128, 256, 128, D_hidden_sh);
                                } else {
                                    const int32_t g_off_3 = (s_sh - n_sh_chunks) * 128;
                                    const int32_t u_off_3 = D_inter_sh + g_off_3;
                                    const Tensor<bfloat16_t, Position::L1> view_24 = l1_x.slot[1];
                                    const GMTensor<bfloat16_t> view_25 = w_mod_fc1[(
                                        ((mod_id_5 * (Sh_fc1_rows * D_hidden_sh)) + (g_off_3 * D_hidden_sh)) + k1)];
                                    gm_to_l1_nd2nz(view_24, view_25, 128, 256, 128, D_hidden_sh);
                                    const Tensor<bfloat16_t, Position::L1> view_26 = l1_x.slot[1][32768];
                                    const GMTensor<bfloat16_t> view_27 = w_mod_fc1[(
                                        ((mod_id_5 * (Sh_fc1_rows * D_hidden_sh)) + (u_off_3 * D_hidden_sh)) + k1)];
                                    gm_to_l1_nd2nz(view_26, view_27, 128, 256, 128, D_hidden_sh);
                                }
                                ev_w1_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_29 = l1_w1.slot[1];
                                const int64_t r0_64_1 = (int64_t)(row_start_5);
                                const int64_t r1_64_1 = (int64_t)(row_start1_1);
                                ev_x1_valid.wait();
                                const bool cmp_18 = vm_5 < 128;
                                bool choice_1_state = false;
                                if (cmp_18) {
                                    choice_1_state = true;
                                } else {
                                    choice_1_state = vm_sh1_1 < 128;
                                }
                                const bool choice_1 = (bool)(choice_1_state);
                                if (choice_1) {
                                    set_constant_to_l1(slot_29, (bfloat16_t)(0.0f), 4096);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<bfloat16_t, Position::L1> view_28 = l1_w1.slot[1];
                                const int64_t add_26 = r0_64_1 + vm_5;
                                const GMTensor<bfloat16_t> view_29 = x_shared[((r0_64_1 * D_hidden_sh) + k1)];
                                gm_to_l1_nd2nz(view_28, view_29, vm_5, 256, 128, D_hidden_sh);
                                const Tensor<bfloat16_t, Position::L1> view_30 = l1_w1.slot[1][32768];
                                const int64_t add_28 = r1_64_1 + vm_sh1_1;
                                const GMTensor<bfloat16_t> view_31 = x_shared[((r1_64_1 * D_hidden_sh) + k1)];
                                gm_to_l1_nd2nz(view_30, view_31, vm_sh1_1, 256, 128, D_hidden_sh);
                                ev_x1_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_30 = l1_w1.slot[0];
                                const Tensor<bfloat16_t, Position::L1> slot_31 = l1_x.slot[0];
                                ev_w0_ready.wait();
                                ev_x0_ready.wait();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_32 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_32 = l1_w1.slot[0];
                                l1_to_l0<false>(slot_32, view_32, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_33 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_33 = l1_x.slot[0];
                                l1_to_l0<false>(slot_33, view_33, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const bool cmp_20 = is_first_kb != 0;
                                if (cmp_20) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_34 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_35 = l0b.slot[0];
                                    mmad(l0c0, slot_34, slot_35, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_36 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_37 = l0b.slot[0];
                                    mmad(l0c0, slot_36, slot_37, 128, 128, 128, false);
                                }
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_38 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_34 = l1_w1.slot[0][32768];
                                l1_to_l0<false>(slot_38, view_34, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                if (cmp_20) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_39 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_40 = l0b.slot[0];
                                    mmad(l0c2, slot_39, slot_40, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_41 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_42 = l0b.slot[0];
                                    mmad(l0c2, slot_41, slot_42, 128, 128, 128, false);
                                }
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_43 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_35 = l1_x.slot[0][32768];
                                l1_to_l0<false>(slot_43, view_35, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                if (cmp_20) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_44 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_45 = l0b.slot[1];
                                    mmad(l0c1, slot_44, slot_45, 128, 128, 128, true);
                                    ev_l0a_valid.set();
                                    const Tensor<bfloat16_t, Position::L0A> slot_46 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_47 = l0b.slot[1];
                                    mmad(l0c3, slot_46, slot_47, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_48 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_49 = l0b.slot[1];
                                    mmad(l0c1, slot_48, slot_49, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    const Tensor<bfloat16_t, Position::L0A> slot_50 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_51 = l0b.slot[1];
                                    mmad(l0c3, slot_50, slot_51, 128, 128, 128, false);
                                }
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_52 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_36 = l1_w1.slot[0][16384];
                                l1_to_l0<false>(slot_52, view_36, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_53 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_37 = l1_x.slot[0][16384];
                                l1_to_l0<false>(slot_53, view_37, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_54 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_55 = l0b.slot[0];
                                mmad(l0c0, slot_54, slot_55, 128, 128, 128, false);
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_56 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_38 = l1_w1.slot[0][49152];
                                l1_to_l0<false>(slot_56, view_38, 128, 512, 128, 128);
                                ev_x0_valid.set();
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_57 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_58 = l0b.slot[0];
                                mmad(l0c2, slot_57, slot_58, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_59 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_39 = l1_x.slot[0][49152];
                                l1_to_l0<false>(slot_59, view_39, 128, 512, 128, 128);
                                ev_w0_valid.set();
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_60 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_61 = l0b.slot[1];
                                mmad(l0c1, slot_60, slot_61, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_62 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_63 = l0b.slot[1];
                                mmad(l0c3, slot_62, slot_63, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                const Tensor<bfloat16_t, Position::L1> slot_64 = l1_x.slot[0];
                                ev_w0_valid.wait();
                                if (cmp_17) {
                                    const int32_t g_off_4 = s_sh * 128;
                                    const int32_t u_off_4 = D_inter_sh + g_off_4;
                                    const Tensor<bfloat16_t, Position::L1> view_40 = l1_x.slot[0];
                                    const GMTensor<bfloat16_t> view_41 = w_sh_fc1[((g_off_4 * D_hidden_sh) + k2)];
                                    gm_to_l1_nd2nz(view_40, view_41, 128, 256, 128, D_hidden_sh);
                                    const Tensor<bfloat16_t, Position::L1> view_42 = l1_x.slot[0][32768];
                                    const GMTensor<bfloat16_t> view_43 = w_sh_fc1[((u_off_4 * D_hidden_sh) + k2)];
                                    gm_to_l1_nd2nz(view_42, view_43, 128, 256, 128, D_hidden_sh);
                                } else {
                                    const int32_t g_off_5 = (s_sh - n_sh_chunks) * 128;
                                    const int32_t u_off_5 = D_inter_sh + g_off_5;
                                    const Tensor<bfloat16_t, Position::L1> view_44 = l1_x.slot[0];
                                    const GMTensor<bfloat16_t> view_45 = w_mod_fc1[(
                                        ((mod_id_5 * (Sh_fc1_rows * D_hidden_sh)) + (g_off_5 * D_hidden_sh)) + k2)];
                                    gm_to_l1_nd2nz(view_44, view_45, 128, 256, 128, D_hidden_sh);
                                    const Tensor<bfloat16_t, Position::L1> view_46 = l1_x.slot[0][32768];
                                    const GMTensor<bfloat16_t> view_47 = w_mod_fc1[(
                                        ((mod_id_5 * (Sh_fc1_rows * D_hidden_sh)) + (u_off_5 * D_hidden_sh)) + k2)];
                                    gm_to_l1_nd2nz(view_46, view_47, 128, 256, 128, D_hidden_sh);
                                }
                                ev_w0_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_65 = l1_w1.slot[0];
                                ev_x0_valid.wait();
                                bool choice_2_state = false;
                                if (cmp_18) {
                                    choice_2_state = true;
                                } else {
                                    choice_2_state = vm_sh1_1 < 128;
                                }
                                const bool choice_2 = (bool)(choice_2_state);
                                if (choice_2) {
                                    set_constant_to_l1(slot_65, (bfloat16_t)(0.0f), 4096);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<bfloat16_t, Position::L1> view_48 = l1_w1.slot[0];
                                const GMTensor<bfloat16_t> view_49 = x_shared[((r0_64_1 * D_hidden_sh) + k2)];
                                gm_to_l1_nd2nz(view_48, view_49, vm_5, 256, 128, D_hidden_sh);
                                const Tensor<bfloat16_t, Position::L1> view_50 = l1_w1.slot[0][32768];
                                const GMTensor<bfloat16_t> view_51 = x_shared[((r1_64_1 * D_hidden_sh) + k2)];
                                gm_to_l1_nd2nz(view_50, view_51, vm_sh1_1, 256, 128, D_hidden_sh);
                                ev_x0_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_66 = l1_w1.slot[1];
                                const Tensor<bfloat16_t, Position::L1> slot_67 = l1_x.slot[1];
                                ev_w1_ready.wait();
                                ev_x1_ready.wait();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_68 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_52 = l1_w1.slot[1];
                                l1_to_l0<false>(slot_68, view_52, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_69 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_53 = l1_x.slot[1];
                                l1_to_l0<false>(slot_69, view_53, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_70 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_71 = l0b.slot[0];
                                mmad(l0c0, slot_70, slot_71, 128, 128, 128, false);
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_72 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_54 = l1_w1.slot[1][32768];
                                l1_to_l0<false>(slot_72, view_54, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_73 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_74 = l0b.slot[0];
                                mmad(l0c2, slot_73, slot_74, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_75 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_55 = l1_x.slot[1][32768];
                                l1_to_l0<false>(slot_75, view_55, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_76 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_77 = l0b.slot[1];
                                mmad(l0c1, slot_76, slot_77, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_78 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_79 = l0b.slot[1];
                                mmad(l0c3, slot_78, slot_79, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_80 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_56 = l1_w1.slot[1][16384];
                                l1_to_l0<false>(slot_80, view_56, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_81 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_57 = l1_x.slot[1][16384];
                                l1_to_l0<false>(slot_81, view_57, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_82 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_83 = l0b.slot[0];
                                mmad(l0c0, slot_82, slot_83, 128, 128, 128, false);
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_84 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_58 = l1_w1.slot[1][49152];
                                l1_to_l0<false>(slot_84, view_58, 128, 512, 128, 128);
                                ev_x1_valid.set();
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_85 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_86 = l0b.slot[0];
                                mmad(l0c2, slot_85, slot_86, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_87 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_59 = l1_x.slot[1][49152];
                                l1_to_l0<false>(slot_87, view_59, 128, 512, 128, 128);
                                ev_w1_valid.set();
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_88 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_89 = l0b.slot[1];
                                mmad(l0c1, slot_88, slot_89, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_90 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_91 = l0b.slot[1];
                                mmad(l0c3, slot_90, slot_91, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                            }
                            const int32_t sub_46 = sh_k_pairs + -1;
                            const int32_t k1_t = ((sub_46 * 2) + 1) * 256;
                            const bool cmp_26 = sh_k_pairs == 1;
                            int32_t tail_is_first_kb_state = 0;
                            if (cmp_26) {
                                tail_is_first_kb_state = 1;
                            } else {
                                tail_is_first_kb_state = 0;
                            }
                            const int32_t tail_is_first_kb = (int32_t)(tail_is_first_kb_state);
                            const Tensor<bfloat16_t, Position::L1> slot_92 = l1_x.slot[1];
                            ev_w1_valid.wait();
                            if (s_sh < n_sh_chunks) {
                                const int32_t g_off_6 = s_sh * 128;
                                const int32_t u_off_6 = D_inter_sh + g_off_6;
                                const Tensor<bfloat16_t, Position::L1> view_60 = l1_x.slot[1];
                                const GMTensor<bfloat16_t> view_61 = w_sh_fc1[((g_off_6 * D_hidden_sh) + k1_t)];
                                gm_to_l1_nd2nz(view_60, view_61, 128, 256, 128, D_hidden_sh);
                                const Tensor<bfloat16_t, Position::L1> view_62 = l1_x.slot[1][32768];
                                const GMTensor<bfloat16_t> view_63 = w_sh_fc1[((u_off_6 * D_hidden_sh) + k1_t)];
                                gm_to_l1_nd2nz(view_62, view_63, 128, 256, 128, D_hidden_sh);
                            } else {
                                const int32_t g_off_7 = (s_sh - n_sh_chunks) * 128;
                                const int32_t u_off_7 = D_inter_sh + g_off_7;
                                const Tensor<bfloat16_t, Position::L1> view_64 = l1_x.slot[1];
                                const GMTensor<bfloat16_t> view_65 = w_mod_fc1[(
                                    ((mod_id_5 * (Sh_fc1_rows * D_hidden_sh)) + (g_off_7 * D_hidden_sh)) + k1_t)];
                                gm_to_l1_nd2nz(view_64, view_65, 128, 256, 128, D_hidden_sh);
                                const Tensor<bfloat16_t, Position::L1> view_66 = l1_x.slot[1][32768];
                                const GMTensor<bfloat16_t> view_67 = w_mod_fc1[(
                                    ((mod_id_5 * (Sh_fc1_rows * D_hidden_sh)) + (u_off_7 * D_hidden_sh)) + k1_t)];
                                gm_to_l1_nd2nz(view_66, view_67, 128, 256, 128, D_hidden_sh);
                            }
                            ev_w1_ready.set();
                            const Tensor<bfloat16_t, Position::L1> slot_93 = l1_w1.slot[1];
                            const int64_t r0_64_3 = (int64_t)(row_start_5);
                            const int64_t r1_64_3 = (int64_t)(row_start1_1);
                            ev_x1_valid.wait();
                            const bool cmp_28 = vm_5 < 128;
                            bool choice_3_state = false;
                            if (cmp_28) {
                                choice_3_state = true;
                            } else {
                                choice_3_state = vm_sh1_1 < 128;
                            }
                            const bool choice_3 = (bool)(choice_3_state);
                            if (choice_3) {
                                set_constant_to_l1(slot_93, (bfloat16_t)(0.0f), 4096);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const Tensor<bfloat16_t, Position::L1> view_68 = l1_w1.slot[1];
                            const GMTensor<bfloat16_t> view_69 = x_shared[((r0_64_3 * D_hidden_sh) + k1_t)];
                            gm_to_l1_nd2nz(view_68, view_69, vm_5, 256, 128, D_hidden_sh);
                            const Tensor<bfloat16_t, Position::L1> view_70 = l1_w1.slot[1][32768];
                            const GMTensor<bfloat16_t> view_71 = x_shared[((r1_64_3 * D_hidden_sh) + k1_t)];
                            gm_to_l1_nd2nz(view_70, view_71, vm_sh1_1, 256, 128, D_hidden_sh);
                            ev_x1_ready.set();
                            const Tensor<bfloat16_t, Position::L1> slot_94 = l1_w1.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_95 = l1_x.slot[0];
                            ev_w0_ready.wait();
                            ev_x0_ready.wait();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_96 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_72 = l1_w1.slot[0];
                            l1_to_l0<false>(slot_96, view_72, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_97 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_73 = l1_x.slot[0];
                            l1_to_l0<false>(slot_97, view_73, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const bool cmp_30 = tail_is_first_kb != 0;
                            if (cmp_30) {
                                const Tensor<bfloat16_t, Position::L0A> slot_98 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_99 = l0b.slot[0];
                                mmad(l0c0, slot_98, slot_99, 128, 128, 128, true);
                            } else {
                                const Tensor<bfloat16_t, Position::L0A> slot_100 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_101 = l0b.slot[0];
                                mmad(l0c0, slot_100, slot_101, 128, 128, 128, false);
                            }
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_102 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_74 = l1_w1.slot[0][32768];
                            l1_to_l0<false>(slot_102, view_74, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            if (cmp_30) {
                                const Tensor<bfloat16_t, Position::L0A> slot_103 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_104 = l0b.slot[0];
                                mmad(l0c2, slot_103, slot_104, 128, 128, 128, true);
                            } else {
                                const Tensor<bfloat16_t, Position::L0A> slot_105 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_106 = l0b.slot[0];
                                mmad(l0c2, slot_105, slot_106, 128, 128, 128, false);
                            }
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_107 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_75 = l1_x.slot[0][32768];
                            l1_to_l0<false>(slot_107, view_75, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            if (cmp_30) {
                                const Tensor<bfloat16_t, Position::L0A> slot_108 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_109 = l0b.slot[1];
                                mmad(l0c1, slot_108, slot_109, 128, 128, 128, true);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_110 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_111 = l0b.slot[1];
                                mmad(l0c3, slot_110, slot_111, 128, 128, 128, true);
                            } else {
                                const Tensor<bfloat16_t, Position::L0A> slot_112 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_113 = l0b.slot[1];
                                mmad(l0c1, slot_112, slot_113, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_114 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_115 = l0b.slot[1];
                                mmad(l0c3, slot_114, slot_115, 128, 128, 128, false);
                            }
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_116 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_76 = l1_w1.slot[0][16384];
                            l1_to_l0<false>(slot_116, view_76, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_117 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_77 = l1_x.slot[0][16384];
                            l1_to_l0<false>(slot_117, view_77, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_118 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_119 = l0b.slot[0];
                            mmad(l0c0, slot_118, slot_119, 128, 128, 128, false);
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_120 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_78 = l1_w1.slot[0][49152];
                            l1_to_l0<false>(slot_120, view_78, 128, 512, 128, 128);
                            ev_x0_valid.set();
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_121 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_122 = l0b.slot[0];
                            mmad(l0c2, slot_121, slot_122, 128, 128, 128, false);
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_123 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_79 = l1_x.slot[0][49152];
                            l1_to_l0<false>(slot_123, view_79, 128, 512, 128, 128);
                            ev_w0_valid.set();
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_124 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_125 = l0b.slot[1];
                            mmad(l0c1, slot_124, slot_125, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            const Tensor<bfloat16_t, Position::L0A> slot_126 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_127 = l0b.slot[1];
                            mmad(l0c3, slot_126, slot_127, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            const Tensor<bfloat16_t, Position::L1> slot_128 = l1_w1.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_129 = l1_x.slot[1];
                            ev_w1_ready.wait();
                            ev_x1_ready.wait();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_130 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_80 = l1_w1.slot[1];
                            l1_to_l0<false>(slot_130, view_80, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_131 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_81 = l1_x.slot[1];
                            l1_to_l0<false>(slot_131, view_81, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_132 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_133 = l0b.slot[0];
                            mmad(l0c0, slot_132, slot_133, 128, 128, 128, false);
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_134 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_82 = l1_w1.slot[1][32768];
                            l1_to_l0<false>(slot_134, view_82, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_135 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_136 = l0b.slot[0];
                            mmad(l0c2, slot_135, slot_136, 128, 128, 128, false);
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_137 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_83 = l1_x.slot[1][32768];
                            l1_to_l0<false>(slot_137, view_83, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_138 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_139 = l0b.slot[1];
                            mmad(l0c1, slot_138, slot_139, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            const Tensor<bfloat16_t, Position::L0A> slot_140 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_141 = l0b.slot[1];
                            mmad(l0c3, slot_140, slot_141, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_142 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_84 = l1_w1.slot[1][16384];
                            l1_to_l0<false>(slot_142, view_84, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_143 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_85 = l1_x.slot[1][16384];
                            l1_to_l0<false>(slot_143, view_85, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_144 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_145 = l0b.slot[0];
                            mmad(l0c0, slot_144, slot_145, 128, 128, 128, false);
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_146 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_86 = l1_w1.slot[1][49152];
                            l1_to_l0<false>(slot_146, view_86, 128, 512, 128, 128);
                            ev_x1_valid.set();
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_147 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_148 = l0b.slot[0];
                            mmad(l0c2, slot_147, slot_148, 128, 128, 128, false);
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_149 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_87 = l1_x.slot[1][49152];
                            l1_to_l0<false>(slot_149, view_87, 128, 512, 128, 128);
                            ev_w1_valid.set();
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_150 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_151 = l0b.slot[1];
                            mmad(l0c1, slot_150, slot_151, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            const Tensor<bfloat16_t, Position::L0A> slot_152 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_153 = l0b.slot[1];
                            mmad(l0c3, slot_152, slot_153, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                        } else {
                            for (int32_t kb_pair_1 = 0; kb_pair_1 < sh_k_pairs; kb_pair_1 += 1) {
                                const int32_t k1_1 = ((kb_pair_1 * 2) + 1) * 256;
                                const int32_t k2_1 = k1_1 + 256;
                                const bool cmp_33 = kb_pair_1 == 0;
                                int32_t is_first_kb_1_state = 0;
                                if (cmp_33) {
                                    is_first_kb_1_state = 1;
                                } else {
                                    is_first_kb_1_state = 0;
                                }
                                const int32_t is_first_kb_1 = (int32_t)(is_first_kb_1_state);
                                const Tensor<bfloat16_t, Position::L1> slot_154 = l1_x.slot[1];
                                ev_w1_valid.wait();
                                const bool cmp_34 = s_sh < n_sh_chunks;
                                if (cmp_34) {
                                    const int32_t g_off_8 = s_sh * 128;
                                    const int32_t u_off_8 = D_inter_sh + g_off_8;
                                    const Tensor<bfloat16_t, Position::L1> view_88 = l1_x.slot[1];
                                    const GMTensor<bfloat16_t> view_89 = w_sh_fc1[((g_off_8 * D_hidden_sh) + k1_1)];
                                    gm_to_l1_nd2nz(view_88, view_89, 128, 256, 128, D_hidden_sh);
                                    const Tensor<bfloat16_t, Position::L1> view_90 = l1_x.slot[1][32768];
                                    const GMTensor<bfloat16_t> view_91 = w_sh_fc1[((u_off_8 * D_hidden_sh) + k1_1)];
                                    gm_to_l1_nd2nz(view_90, view_91, 128, 256, 128, D_hidden_sh);
                                } else {
                                    const int32_t g_off_9 = (s_sh - n_sh_chunks) * 128;
                                    const int32_t u_off_9 = D_inter_sh + g_off_9;
                                    const Tensor<bfloat16_t, Position::L1> view_92 = l1_x.slot[1];
                                    const GMTensor<bfloat16_t> view_93 = w_mod_fc1[(
                                        ((mod_id_5 * (Sh_fc1_rows * D_hidden_sh)) + (g_off_9 * D_hidden_sh)) + k1_1)];
                                    gm_to_l1_nd2nz(view_92, view_93, 128, 256, 128, D_hidden_sh);
                                    const Tensor<bfloat16_t, Position::L1> view_94 = l1_x.slot[1][32768];
                                    const GMTensor<bfloat16_t> view_95 = w_mod_fc1[(
                                        ((mod_id_5 * (Sh_fc1_rows * D_hidden_sh)) + (u_off_9 * D_hidden_sh)) + k1_1)];
                                    gm_to_l1_nd2nz(view_94, view_95, 128, 256, 128, D_hidden_sh);
                                }
                                ev_w1_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_155 = l1_w1.slot[1];
                                const int64_t r0_64_4 = (int64_t)(row_start_5);
                                const int64_t r1_64_4 = (int64_t)(row_start1_1);
                                ev_x1_valid.wait();
                                const bool cmp_35 = vm_5 < 128;
                                bool choice_4_state = false;
                                if (cmp_35) {
                                    choice_4_state = true;
                                } else {
                                    choice_4_state = vm_sh1_1 < 128;
                                }
                                const bool choice_4 = (bool)(choice_4_state);
                                if (choice_4) {
                                    set_constant_to_l1(slot_155, (bfloat16_t)(0.0f), 4096);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<bfloat16_t, Position::L1> view_96 = l1_w1.slot[1];
                                const int64_t add_64 = r0_64_4 + vm_5;
                                const GMTensor<bfloat16_t> view_97 = x_shared[((r0_64_4 * D_hidden_sh) + k1_1)];
                                gm_to_l1_nd2nz(view_96, view_97, vm_5, 256, 128, D_hidden_sh);
                                const Tensor<bfloat16_t, Position::L1> view_98 = l1_w1.slot[1][32768];
                                const int64_t add_66 = r1_64_4 + vm_sh1_1;
                                const GMTensor<bfloat16_t> view_99 = x_shared[((r1_64_4 * D_hidden_sh) + k1_1)];
                                gm_to_l1_nd2nz(view_98, view_99, vm_sh1_1, 256, 128, D_hidden_sh);
                                ev_x1_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_156 = l1_w1.slot[0];
                                const Tensor<bfloat16_t, Position::L1> slot_157 = l1_x.slot[0];
                                ev_w0_ready.wait();
                                ev_x0_ready.wait();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_158 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_100 = l1_w1.slot[0];
                                l1_to_l0<false>(slot_158, view_100, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_159 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_101 = l1_x.slot[0];
                                l1_to_l0<false>(slot_159, view_101, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const bool cmp_37 = is_first_kb_1 != 0;
                                if (cmp_37) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_160 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_161 = l0b.slot[0];
                                    mmad(l0c0, slot_160, slot_161, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_162 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_163 = l0b.slot[0];
                                    mmad(l0c0, slot_162, slot_163, 128, 128, 128, false);
                                }
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_164 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_102 = l1_w1.slot[0][32768];
                                l1_to_l0<false>(slot_164, view_102, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                if (cmp_37) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_165 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_166 = l0b.slot[0];
                                    mmad(l0c2, slot_165, slot_166, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_167 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_168 = l0b.slot[0];
                                    mmad(l0c2, slot_167, slot_168, 128, 128, 128, false);
                                }
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_169 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_103 = l1_x.slot[0][32768];
                                l1_to_l0<false>(slot_169, view_103, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                if (cmp_37) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_170 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_171 = l0b.slot[1];
                                    mmad(l0c1, slot_170, slot_171, 128, 128, 128, true);
                                    ev_l0a_valid.set();
                                    const Tensor<bfloat16_t, Position::L0A> slot_172 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_173 = l0b.slot[1];
                                    mmad(l0c3, slot_172, slot_173, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_174 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_175 = l0b.slot[1];
                                    mmad(l0c1, slot_174, slot_175, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    const Tensor<bfloat16_t, Position::L0A> slot_176 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_177 = l0b.slot[1];
                                    mmad(l0c3, slot_176, slot_177, 128, 128, 128, false);
                                }
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_178 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_104 = l1_w1.slot[0][16384];
                                l1_to_l0<false>(slot_178, view_104, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_179 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_105 = l1_x.slot[0][16384];
                                l1_to_l0<false>(slot_179, view_105, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_180 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_181 = l0b.slot[0];
                                mmad(l0c0, slot_180, slot_181, 128, 128, 128, false);
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_182 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_106 = l1_w1.slot[0][49152];
                                l1_to_l0<false>(slot_182, view_106, 128, 512, 128, 128);
                                ev_x0_valid.set();
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_183 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_184 = l0b.slot[0];
                                mmad(l0c2, slot_183, slot_184, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_185 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_107 = l1_x.slot[0][49152];
                                l1_to_l0<false>(slot_185, view_107, 128, 512, 128, 128);
                                ev_w0_valid.set();
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_186 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_187 = l0b.slot[1];
                                mmad(l0c1, slot_186, slot_187, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_188 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_189 = l0b.slot[1];
                                mmad(l0c3, slot_188, slot_189, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                const Tensor<bfloat16_t, Position::L1> slot_190 = l1_x.slot[0];
                                ev_w0_valid.wait();
                                if (cmp_34) {
                                    const int32_t g_off_10 = s_sh * 128;
                                    const int32_t u_off_10 = D_inter_sh + g_off_10;
                                    const Tensor<bfloat16_t, Position::L1> view_108 = l1_x.slot[0];
                                    const GMTensor<bfloat16_t> view_109 = w_sh_fc1[((g_off_10 * D_hidden_sh) + k2_1)];
                                    gm_to_l1_nd2nz(view_108, view_109, 128, 256, 128, D_hidden_sh);
                                    const Tensor<bfloat16_t, Position::L1> view_110 = l1_x.slot[0][32768];
                                    const GMTensor<bfloat16_t> view_111 = w_sh_fc1[((u_off_10 * D_hidden_sh) + k2_1)];
                                    gm_to_l1_nd2nz(view_110, view_111, 128, 256, 128, D_hidden_sh);
                                } else {
                                    const int32_t g_off_11 = (s_sh - n_sh_chunks) * 128;
                                    const int32_t u_off_11 = D_inter_sh + g_off_11;
                                    const Tensor<bfloat16_t, Position::L1> view_112 = l1_x.slot[0];
                                    const GMTensor<bfloat16_t> view_113 = w_mod_fc1[(
                                        ((mod_id_5 * (Sh_fc1_rows * D_hidden_sh)) + (g_off_11 * D_hidden_sh)) + k2_1)];
                                    gm_to_l1_nd2nz(view_112, view_113, 128, 256, 128, D_hidden_sh);
                                    const Tensor<bfloat16_t, Position::L1> view_114 = l1_x.slot[0][32768];
                                    const GMTensor<bfloat16_t> view_115 = w_mod_fc1[(
                                        ((mod_id_5 * (Sh_fc1_rows * D_hidden_sh)) + (u_off_11 * D_hidden_sh)) + k2_1)];
                                    gm_to_l1_nd2nz(view_114, view_115, 128, 256, 128, D_hidden_sh);
                                }
                                ev_w0_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_191 = l1_w1.slot[0];
                                ev_x0_valid.wait();
                                bool choice_5_state = false;
                                if (cmp_35) {
                                    choice_5_state = true;
                                } else {
                                    choice_5_state = vm_sh1_1 < 128;
                                }
                                const bool choice_5 = (bool)(choice_5_state);
                                if (choice_5) {
                                    set_constant_to_l1(slot_191, (bfloat16_t)(0.0f), 4096);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<bfloat16_t, Position::L1> view_116 = l1_w1.slot[0];
                                const GMTensor<bfloat16_t> view_117 = x_shared[((r0_64_4 * D_hidden_sh) + k2_1)];
                                gm_to_l1_nd2nz(view_116, view_117, vm_5, 256, 128, D_hidden_sh);
                                const Tensor<bfloat16_t, Position::L1> view_118 = l1_w1.slot[0][32768];
                                const GMTensor<bfloat16_t> view_119 = x_shared[((r1_64_4 * D_hidden_sh) + k2_1)];
                                gm_to_l1_nd2nz(view_118, view_119, vm_sh1_1, 256, 128, D_hidden_sh);
                                ev_x0_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_192 = l1_w1.slot[1];
                                const Tensor<bfloat16_t, Position::L1> slot_193 = l1_x.slot[1];
                                ev_w1_ready.wait();
                                ev_x1_ready.wait();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_194 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_120 = l1_w1.slot[1];
                                l1_to_l0<false>(slot_194, view_120, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_195 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_121 = l1_x.slot[1];
                                l1_to_l0<false>(slot_195, view_121, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_196 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_197 = l0b.slot[0];
                                mmad(l0c0, slot_196, slot_197, 128, 128, 128, false);
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_198 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_122 = l1_w1.slot[1][32768];
                                l1_to_l0<false>(slot_198, view_122, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_199 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_200 = l0b.slot[0];
                                mmad(l0c2, slot_199, slot_200, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_201 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_123 = l1_x.slot[1][32768];
                                l1_to_l0<false>(slot_201, view_123, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_202 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_203 = l0b.slot[1];
                                mmad(l0c1, slot_202, slot_203, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_204 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_205 = l0b.slot[1];
                                mmad(l0c3, slot_204, slot_205, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_206 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_124 = l1_w1.slot[1][16384];
                                l1_to_l0<false>(slot_206, view_124, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_207 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_125 = l1_x.slot[1][16384];
                                l1_to_l0<false>(slot_207, view_125, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_208 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_209 = l0b.slot[0];
                                mmad(l0c0, slot_208, slot_209, 128, 128, 128, false);
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_210 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_126 = l1_w1.slot[1][49152];
                                l1_to_l0<false>(slot_210, view_126, 128, 512, 128, 128);
                                ev_x1_valid.set();
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_211 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_212 = l0b.slot[0];
                                mmad(l0c2, slot_211, slot_212, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_213 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_127 = l1_x.slot[1][49152];
                                l1_to_l0<false>(slot_213, view_127, 128, 512, 128, 128);
                                ev_w1_valid.set();
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_214 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_215 = l0b.slot[1];
                                mmad(l0c1, slot_214, slot_215, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_216 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_217 = l0b.slot[1];
                                mmad(l0c3, slot_216, slot_217, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                            }
                            const Tensor<bfloat16_t, Position::L1> slot_218 = l1_w1.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_219 = l1_x.slot[0];
                            ev_w0_ready.wait();
                            ev_x0_ready.wait();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_220 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_128 = l1_w1.slot[0];
                            l1_to_l0<false>(slot_220, view_128, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_221 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_129 = l1_x.slot[0];
                            l1_to_l0<false>(slot_221, view_129, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_222 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_223 = l0b.slot[0];
                            mmad(l0c0, slot_222, slot_223, 128, 128, 128, false);
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_224 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_130 = l1_w1.slot[0][32768];
                            l1_to_l0<false>(slot_224, view_130, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_225 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_226 = l0b.slot[0];
                            mmad(l0c2, slot_225, slot_226, 128, 128, 128, false);
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_227 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_131 = l1_x.slot[0][32768];
                            l1_to_l0<false>(slot_227, view_131, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_228 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_229 = l0b.slot[1];
                            mmad(l0c1, slot_228, slot_229, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            const Tensor<bfloat16_t, Position::L0A> slot_230 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_231 = l0b.slot[1];
                            mmad(l0c3, slot_230, slot_231, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_232 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_132 = l1_w1.slot[0][16384];
                            l1_to_l0<false>(slot_232, view_132, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_233 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_133 = l1_x.slot[0][16384];
                            l1_to_l0<false>(slot_233, view_133, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_234 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_235 = l0b.slot[0];
                            mmad(l0c0, slot_234, slot_235, 128, 128, 128, false);
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_236 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_134 = l1_w1.slot[0][49152];
                            l1_to_l0<false>(slot_236, view_134, 128, 512, 128, 128);
                            ev_x0_valid.set();
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_237 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_238 = l0b.slot[0];
                            mmad(l0c2, slot_237, slot_238, 128, 128, 128, false);
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_239 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_135 = l1_x.slot[0][49152];
                            l1_to_l0<false>(slot_239, view_135, 128, 512, 128, 128);
                            ev_w0_valid.set();
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_240 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_241 = l0b.slot[1];
                            mmad(l0c1, slot_240, slot_241, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            const Tensor<bfloat16_t, Position::L0A> slot_242 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_243 = l0b.slot[1];
                            mmad(l0c3, slot_242, slot_243, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                        }
                    }
                    ev_c0_ready.set();
                    ev_c1_ready.set();
                    ev_c2_ready.set();
                    ev_c3_ready.set();
                    WAIT_VEC<PIPE_S>(1);
                    const Tensor<bfloat16_t, Position::UB> slot_244 = ub_cv_g.get(gu_beat_0a_carry_1);
                    const int32_t vm_lo = Min(vm_5, 64);
                    const int32_t vm_hi = Max(vm_5 - 64, 0);
                    ev_c0_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> view_136 = ub_cv_g.get(gu_beat_0a_carry_1);
                    const Tensor<float, Position::L0C> view_137 = l0c0;
                    l0c_to_ub(view_136, view_137, vm_lo, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    const bool cmp_43 = vm_hi > 0;
                    if (cmp_43) {
                        const Tensor<bfloat16_t, Position::UB> view_138 = ub_cv_g.get(gu_beat_0a_carry_1);
                        const Tensor<float, Position::L0C> view_139 = l0c0[1024];
                        l0c_to_ub(view_138, view_139, vm_hi, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c0_valid.set();
                    ev_c1_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> view_140 = ub_cv_g.get(gu_beat_0a_carry_1)[8192];
                    const Tensor<float, Position::L0C> view_141 = l0c1;
                    l0c_to_ub(view_140, view_141, vm_lo, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    if (cmp_43) {
                        const Tensor<bfloat16_t, Position::UB> view_142 = ub_cv_g.get(gu_beat_0a_carry_1)[8192];
                        const Tensor<float, Position::L0C> view_143 = l0c1[1024];
                        l0c_to_ub(view_142, view_143, vm_hi, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c1_valid.set();
                    const Tensor<bfloat16_t, Position::UB> slot_245 = ub_cv_u.get(gu_beat_0a_carry_1);
                    const int32_t vm_lo_1 = Min(vm_sh1_1, 64);
                    const int32_t vm_hi_1 = Max(vm_sh1_1 - 64, 0);
                    ev_c2_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> view_144 = ub_cv_u.get(gu_beat_0a_carry_1);
                    const Tensor<float, Position::L0C> view_145 = l0c2;
                    l0c_to_ub(view_144, view_145, vm_lo_1, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    const bool cmp_45 = vm_hi_1 > 0;
                    if (cmp_45) {
                        const Tensor<bfloat16_t, Position::UB> view_146 = ub_cv_u.get(gu_beat_0a_carry_1);
                        const Tensor<float, Position::L0C> view_147 = l0c2[1024];
                        l0c_to_ub(
                            view_146, view_147, vm_hi_1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c2_valid.set();
                    ev_c3_ready.wait();
                    const Tensor<bfloat16_t, Position::UB> view_148 = ub_cv_u.get(gu_beat_0a_carry_1)[8192];
                    const Tensor<float, Position::L0C> view_149 = l0c3;
                    l0c_to_ub(view_148, view_149, vm_lo_1, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                    if (cmp_45) {
                        const Tensor<bfloat16_t, Position::UB> view_150 = ub_cv_u.get(gu_beat_0a_carry_1)[8192];
                        const Tensor<float, Position::L0C> view_151 = l0c3[1024];
                        l0c_to_ub(
                            view_150, view_151, vm_hi_1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                    }
                    ev_c3_valid.set();
                    CUBE_READY<PIPE_FIX>(1);
                    gu_beat_0a_2_state = gu_beat_0a_carry_1 + 1;
                }
                gu_beat_0a_6_state = (int32_t)(gu_beat_0a_2_state);
            } else {
                const int32_t m_end = Min(m0_idx + 2, my_sh_tiles);
                int32_t gu_beat_0a_5_state = gu_beat_0a_carry;
                for (int32_t m_idx = m0_idx; m_idx < m_end; m_idx += 1) {
                    const int32_t gu_beat_0a_carry_2 = (int32_t)(gu_beat_0a_5_state);
                    const int32_t rgid_3 = (G - 1) - gid;
                    const int32_t sh_tid_2 = rgid_3 + (m_idx * G);
                    const bool cmp_47 = sh_tid_2 < t0_sh;
                    int32_t mod_id_17_state = 0;
                    int32_t row_start_17_state = 0;
                    int32_t vm_17_state = 0;
                    if (cmp_47) {
                        const int32_t row_start_13 = sh_tid_2 * 128;
                        const int32_t vm_13 = Min(128, M0 - row_start_13);
                        mod_id_17_state = 0;
                        row_start_17_state = row_start_13;
                        vm_17_state = vm_13;
                    } else {
                        const bool cmp_48 = sh_tid_2 < (t0_sh + t1_sh);
                        int32_t mod_id_16_state = 0;
                        int32_t row_start_16_state = 0;
                        int32_t vm_16_state = 0;
                        if (cmp_48) {
                            const int32_t local_t_4 = sh_tid_2 - t0_sh;
                            const int32_t row_start_14 = M0 + (local_t_4 * 128);
                            const int32_t vm_14 = Min(128, (M0 + M1) - row_start_14);
                            mod_id_16_state = 1;
                            row_start_16_state = row_start_14;
                            vm_16_state = vm_14;
                        } else {
                            const int32_t local_t_5 = (sh_tid_2 - t0_sh) - t1_sh;
                            const int32_t add_83 = M0 + M1;
                            const int32_t row_start_15 = add_83 + (local_t_5 * 128);
                            const int32_t vm_15 = Min(128, (add_83 + M2) - row_start_15);
                            mod_id_16_state = 2;
                            row_start_16_state = row_start_15;
                            vm_16_state = vm_15;
                        }
                        const int32_t mod_id_16 = (int32_t)(mod_id_16_state);
                        const int32_t row_start_16 = (int32_t)(row_start_16_state);
                        const int32_t vm_16 = (int32_t)(vm_16_state);
                        mod_id_17_state = mod_id_16;
                        row_start_17_state = row_start_16;
                        vm_17_state = vm_16;
                    }
                    const int32_t mod_id_17 = (int32_t)(mod_id_17_state);
                    const int32_t row_start_17 = (int32_t)(row_start_17_state);
                    const int32_t vm_17 = (int32_t)(vm_17_state);
                    int32_t gu_beat_0a_4_state = gu_beat_0a_carry_2;
                    for (int32_t s_sh_1 = 0; s_sh_1 < n_sh_stripes; s_sh_1 += 1) {
                        const int32_t gu_beat_0a_carry_3 = (int32_t)(gu_beat_0a_4_state);
                        ev_c0_valid.wait();
                        ev_c1_valid.wait();
                        const Tensor<bfloat16_t, Position::L1> slot_246 = l1_x.slot[0];
                        ev_w0_valid.wait();
                        if (s_sh_1 < n_sh_chunks) {
                            const int32_t g_off_12 = s_sh_1 * 128;
                            const int32_t u_off_12 = D_inter_sh + g_off_12;
                            const Tensor<bfloat16_t, Position::L1> view_152 = l1_x.slot[0];
                            const GMTensor<bfloat16_t> view_153 = w_sh_fc1[(g_off_12 * D_hidden_sh)];
                            gm_to_l1_nd2nz(view_152, view_153, 128, 256, 128, D_hidden_sh);
                            const Tensor<bfloat16_t, Position::L1> view_154 = l1_x.slot[0][32768];
                            const GMTensor<bfloat16_t> view_155 = w_sh_fc1[(u_off_12 * D_hidden_sh)];
                            gm_to_l1_nd2nz(view_154, view_155, 128, 256, 128, D_hidden_sh);
                        } else {
                            const int32_t g_off_13 = (s_sh_1 - n_sh_chunks) * 128;
                            const int32_t u_off_13 = D_inter_sh + g_off_13;
                            const Tensor<bfloat16_t, Position::L1> view_156 = l1_x.slot[0];
                            const GMTensor<bfloat16_t> view_157 =
                                w_mod_fc1[((mod_id_17 * (Sh_fc1_rows * D_hidden_sh)) + (g_off_13 * D_hidden_sh))];
                            gm_to_l1_nd2nz(view_156, view_157, 128, 256, 128, D_hidden_sh);
                            const Tensor<bfloat16_t, Position::L1> view_158 = l1_x.slot[0][32768];
                            const GMTensor<bfloat16_t> view_159 =
                                w_mod_fc1[((mod_id_17 * (Sh_fc1_rows * D_hidden_sh)) + (u_off_13 * D_hidden_sh))];
                            gm_to_l1_nd2nz(view_158, view_159, 128, 256, 128, D_hidden_sh);
                        }
                        ev_w0_ready.set();
                        const Tensor<bfloat16_t, Position::L1> slot_247 = l1_w1.slot[0];
                        const int64_t r0_64_6 = (int64_t)(row_start_17);
                        ev_x0_valid.wait();
                        if (vm_17 < 128) {
                            set_constant_to_l1(slot_247, (bfloat16_t)(0.0f), 4096);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<bfloat16_t, Position::L1> view_160 = l1_w1.slot[0];
                        const GMTensor<bfloat16_t> view_161 = x_shared[(r0_64_6 * D_hidden_sh)];
                        gm_to_l1_nd2nz(view_160, view_161, vm_17, 256, 128, D_hidden_sh);
                        ev_x0_ready.set();
                        if (sh_k_blocks == 1) {
                            const Tensor<bfloat16_t, Position::L1> slot_248 = l1_w1.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_249 = l1_x.slot[0];
                            ev_w0_ready.wait();
                            ev_x0_ready.wait();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_250 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_162 = l1_w1.slot[0];
                            l1_to_l0<false>(slot_250, view_162, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_251 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_163 = l1_x.slot[0];
                            l1_to_l0<false>(slot_251, view_163, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_252 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_253 = l0b.slot[0];
                            mmad(l0c0, slot_252, slot_253, 128, 128, 128, true);
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_254 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_164 = l1_x.slot[0][32768];
                            l1_to_l0<false>(slot_254, view_164, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_255 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_256 = l0b.slot[1];
                            mmad(l0c1, slot_255, slot_256, 128, 128, 128, true);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_257 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_165 = l1_w1.slot[0][16384];
                            l1_to_l0<false>(slot_257, view_165, 128, 512, 128, 128);
                            ev_x0_valid.set();
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_258 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_166 = l1_x.slot[0][16384];
                            l1_to_l0<false>(slot_258, view_166, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_259 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_260 = l0b.slot[0];
                            mmad(l0c0, slot_259, slot_260, 128, 128, 128, false);
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_261 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_167 = l1_x.slot[0][49152];
                            l1_to_l0<false>(slot_261, view_167, 128, 512, 128, 128);
                            ev_w0_valid.set();
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_262 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_263 = l0b.slot[1];
                            mmad(l0c1, slot_262, slot_263, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                        } else {
                            if ((sh_k_blocks & 1) == 0) {
                                const int32_t sub_99 = sh_k_pairs + -1;
                                for (int32_t kb_pair_2 = 0; kb_pair_2 < sub_99; kb_pair_2 += 1) {
                                    const int32_t k1_2 = ((kb_pair_2 * 2) + 1) * 256;
                                    const int32_t k2_2 = k1_2 + 256;
                                    const bool cmp_53 = kb_pair_2 == 0;
                                    int32_t is_first_kb_2_state = 0;
                                    if (cmp_53) {
                                        is_first_kb_2_state = 1;
                                    } else {
                                        is_first_kb_2_state = 0;
                                    }
                                    const int32_t is_first_kb_2 = (int32_t)(is_first_kb_2_state);
                                    const Tensor<bfloat16_t, Position::L1> slot_264 = l1_x.slot[1];
                                    ev_w1_valid.wait();
                                    const bool cmp_54 = s_sh_1 < n_sh_chunks;
                                    if (cmp_54) {
                                        const int32_t g_off_14 = s_sh_1 * 128;
                                        const int32_t u_off_14 = D_inter_sh + g_off_14;
                                        const Tensor<bfloat16_t, Position::L1> view_168 = l1_x.slot[1];
                                        const GMTensor<bfloat16_t> view_169 =
                                            w_sh_fc1[((g_off_14 * D_hidden_sh) + k1_2)];
                                        gm_to_l1_nd2nz(view_168, view_169, 128, 256, 128, D_hidden_sh);
                                        const Tensor<bfloat16_t, Position::L1> view_170 = l1_x.slot[1][32768];
                                        const GMTensor<bfloat16_t> view_171 =
                                            w_sh_fc1[((u_off_14 * D_hidden_sh) + k1_2)];
                                        gm_to_l1_nd2nz(view_170, view_171, 128, 256, 128, D_hidden_sh);
                                    } else {
                                        const int32_t g_off_15 = (s_sh_1 - n_sh_chunks) * 128;
                                        const int32_t u_off_15 = D_inter_sh + g_off_15;
                                        const Tensor<bfloat16_t, Position::L1> view_172 = l1_x.slot[1];
                                        const GMTensor<bfloat16_t> view_173 = w_mod_fc1[(
                                            ((mod_id_17 * (Sh_fc1_rows * D_hidden_sh)) + (g_off_15 * D_hidden_sh)) +
                                            k1_2)];
                                        gm_to_l1_nd2nz(view_172, view_173, 128, 256, 128, D_hidden_sh);
                                        const Tensor<bfloat16_t, Position::L1> view_174 = l1_x.slot[1][32768];
                                        const GMTensor<bfloat16_t> view_175 = w_mod_fc1[(
                                            ((mod_id_17 * (Sh_fc1_rows * D_hidden_sh)) + (u_off_15 * D_hidden_sh)) +
                                            k1_2)];
                                        gm_to_l1_nd2nz(view_174, view_175, 128, 256, 128, D_hidden_sh);
                                    }
                                    ev_w1_ready.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_265 = l1_w1.slot[1];
                                    const int64_t r0_64_7 = (int64_t)(row_start_17);
                                    ev_x1_valid.wait();
                                    const bool cmp_55 = vm_17 < 128;
                                    if (cmp_55) {
                                        set_constant_to_l1(slot_265, (bfloat16_t)(0.0f), 4096);
                                        PipeBarrier<PIPE_MTE2>();
                                    }
                                    const Tensor<bfloat16_t, Position::L1> view_176 = l1_w1.slot[1];
                                    const int64_t add_100 = r0_64_7 + vm_17;
                                    const GMTensor<bfloat16_t> view_177 = x_shared[((r0_64_7 * D_hidden_sh) + k1_2)];
                                    gm_to_l1_nd2nz(view_176, view_177, vm_17, 256, 128, D_hidden_sh);
                                    ev_x1_ready.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_266 = l1_w1.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> slot_267 = l1_x.slot[0];
                                    ev_w0_ready.wait();
                                    ev_x0_ready.wait();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_268 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_178 = l1_w1.slot[0];
                                    l1_to_l0<false>(slot_268, view_178, 128, 512, 128, 128);
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_269 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_179 = l1_x.slot[0];
                                    l1_to_l0<false>(slot_269, view_179, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const bool cmp_56 = is_first_kb_2 != 0;
                                    if (cmp_56) {
                                        const Tensor<bfloat16_t, Position::L0A> slot_270 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_271 = l0b.slot[0];
                                        mmad(l0c0, slot_270, slot_271, 128, 128, 128, true);
                                    } else {
                                        const Tensor<bfloat16_t, Position::L0A> slot_272 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_273 = l0b.slot[0];
                                        mmad(l0c0, slot_272, slot_273, 128, 128, 128, false);
                                    }
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_274 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_180 = l1_x.slot[0][32768];
                                    l1_to_l0<false>(slot_274, view_180, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    if (cmp_56) {
                                        const Tensor<bfloat16_t, Position::L0A> slot_275 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_276 = l0b.slot[1];
                                        mmad(l0c1, slot_275, slot_276, 128, 128, 128, true);
                                    } else {
                                        const Tensor<bfloat16_t, Position::L0A> slot_277 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_278 = l0b.slot[1];
                                        mmad(l0c1, slot_277, slot_278, 128, 128, 128, false);
                                    }
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_279 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_181 = l1_w1.slot[0][16384];
                                    l1_to_l0<false>(slot_279, view_181, 128, 512, 128, 128);
                                    ev_x0_valid.set();
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_280 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_182 = l1_x.slot[0][16384];
                                    l1_to_l0<false>(slot_280, view_182, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_281 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_282 = l0b.slot[0];
                                    mmad(l0c0, slot_281, slot_282, 128, 128, 128, false);
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_283 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_183 = l1_x.slot[0][49152];
                                    l1_to_l0<false>(slot_283, view_183, 128, 512, 128, 128);
                                    ev_w0_valid.set();
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_284 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_285 = l0b.slot[1];
                                    mmad(l0c1, slot_284, slot_285, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_286 = l1_x.slot[0];
                                    ev_w0_valid.wait();
                                    if (cmp_54) {
                                        const int32_t g_off_16 = s_sh_1 * 128;
                                        const int32_t u_off_16 = D_inter_sh + g_off_16;
                                        const Tensor<bfloat16_t, Position::L1> view_184 = l1_x.slot[0];
                                        const GMTensor<bfloat16_t> view_185 =
                                            w_sh_fc1[((g_off_16 * D_hidden_sh) + k2_2)];
                                        gm_to_l1_nd2nz(view_184, view_185, 128, 256, 128, D_hidden_sh);
                                        const Tensor<bfloat16_t, Position::L1> view_186 = l1_x.slot[0][32768];
                                        const GMTensor<bfloat16_t> view_187 =
                                            w_sh_fc1[((u_off_16 * D_hidden_sh) + k2_2)];
                                        gm_to_l1_nd2nz(view_186, view_187, 128, 256, 128, D_hidden_sh);
                                    } else {
                                        const int32_t g_off_17 = (s_sh_1 - n_sh_chunks) * 128;
                                        const int32_t u_off_17 = D_inter_sh + g_off_17;
                                        const Tensor<bfloat16_t, Position::L1> view_188 = l1_x.slot[0];
                                        const GMTensor<bfloat16_t> view_189 = w_mod_fc1[(
                                            ((mod_id_17 * (Sh_fc1_rows * D_hidden_sh)) + (g_off_17 * D_hidden_sh)) +
                                            k2_2)];
                                        gm_to_l1_nd2nz(view_188, view_189, 128, 256, 128, D_hidden_sh);
                                        const Tensor<bfloat16_t, Position::L1> view_190 = l1_x.slot[0][32768];
                                        const GMTensor<bfloat16_t> view_191 = w_mod_fc1[(
                                            ((mod_id_17 * (Sh_fc1_rows * D_hidden_sh)) + (u_off_17 * D_hidden_sh)) +
                                            k2_2)];
                                        gm_to_l1_nd2nz(view_190, view_191, 128, 256, 128, D_hidden_sh);
                                    }
                                    ev_w0_ready.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_287 = l1_w1.slot[0];
                                    ev_x0_valid.wait();
                                    if (cmp_55) {
                                        set_constant_to_l1(slot_287, (bfloat16_t)(0.0f), 4096);
                                        PipeBarrier<PIPE_MTE2>();
                                    }
                                    const Tensor<bfloat16_t, Position::L1> view_192 = l1_w1.slot[0];
                                    const GMTensor<bfloat16_t> view_193 = x_shared[((r0_64_7 * D_hidden_sh) + k2_2)];
                                    gm_to_l1_nd2nz(view_192, view_193, vm_17, 256, 128, D_hidden_sh);
                                    ev_x0_ready.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_288 = l1_w1.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> slot_289 = l1_x.slot[1];
                                    ev_w1_ready.wait();
                                    ev_x1_ready.wait();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_290 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_194 = l1_w1.slot[1];
                                    l1_to_l0<false>(slot_290, view_194, 128, 512, 128, 128);
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_291 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_195 = l1_x.slot[1];
                                    l1_to_l0<false>(slot_291, view_195, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_292 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_293 = l0b.slot[0];
                                    mmad(l0c0, slot_292, slot_293, 128, 128, 128, false);
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_294 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_196 = l1_x.slot[1][32768];
                                    l1_to_l0<false>(slot_294, view_196, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_295 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_296 = l0b.slot[1];
                                    mmad(l0c1, slot_295, slot_296, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_297 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_197 = l1_w1.slot[1][16384];
                                    l1_to_l0<false>(slot_297, view_197, 128, 512, 128, 128);
                                    ev_x1_valid.set();
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_298 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_198 = l1_x.slot[1][16384];
                                    l1_to_l0<false>(slot_298, view_198, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_299 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_300 = l0b.slot[0];
                                    mmad(l0c0, slot_299, slot_300, 128, 128, 128, false);
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_301 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_199 = l1_x.slot[1][49152];
                                    l1_to_l0<false>(slot_301, view_199, 128, 512, 128, 128);
                                    ev_w1_valid.set();
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_302 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_303 = l0b.slot[1];
                                    mmad(l0c1, slot_302, slot_303, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                }
                                const int32_t sub_122 = sh_k_pairs + -1;
                                const int32_t k1_t_1 = ((sub_122 * 2) + 1) * 256;
                                const bool cmp_60 = sh_k_pairs == 1;
                                int32_t tail_is_first_kb_1_state = 0;
                                if (cmp_60) {
                                    tail_is_first_kb_1_state = 1;
                                } else {
                                    tail_is_first_kb_1_state = 0;
                                }
                                const int32_t tail_is_first_kb_1 = (int32_t)(tail_is_first_kb_1_state);
                                const Tensor<bfloat16_t, Position::L1> slot_304 = l1_x.slot[1];
                                ev_w1_valid.wait();
                                if (s_sh_1 < n_sh_chunks) {
                                    const int32_t g_off_18 = s_sh_1 * 128;
                                    const int32_t u_off_18 = D_inter_sh + g_off_18;
                                    const Tensor<bfloat16_t, Position::L1> view_200 = l1_x.slot[1];
                                    const GMTensor<bfloat16_t> view_201 = w_sh_fc1[((g_off_18 * D_hidden_sh) + k1_t_1)];
                                    gm_to_l1_nd2nz(view_200, view_201, 128, 256, 128, D_hidden_sh);
                                    const Tensor<bfloat16_t, Position::L1> view_202 = l1_x.slot[1][32768];
                                    const GMTensor<bfloat16_t> view_203 = w_sh_fc1[((u_off_18 * D_hidden_sh) + k1_t_1)];
                                    gm_to_l1_nd2nz(view_202, view_203, 128, 256, 128, D_hidden_sh);
                                } else {
                                    const int32_t g_off_19 = (s_sh_1 - n_sh_chunks) * 128;
                                    const int32_t u_off_19 = D_inter_sh + g_off_19;
                                    const Tensor<bfloat16_t, Position::L1> view_204 = l1_x.slot[1];
                                    const GMTensor<bfloat16_t> view_205 = w_mod_fc1[(
                                        ((mod_id_17 * (Sh_fc1_rows * D_hidden_sh)) + (g_off_19 * D_hidden_sh)) +
                                        k1_t_1)];
                                    gm_to_l1_nd2nz(view_204, view_205, 128, 256, 128, D_hidden_sh);
                                    const Tensor<bfloat16_t, Position::L1> view_206 = l1_x.slot[1][32768];
                                    const GMTensor<bfloat16_t> view_207 = w_mod_fc1[(
                                        ((mod_id_17 * (Sh_fc1_rows * D_hidden_sh)) + (u_off_19 * D_hidden_sh)) +
                                        k1_t_1)];
                                    gm_to_l1_nd2nz(view_206, view_207, 128, 256, 128, D_hidden_sh);
                                }
                                ev_w1_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_305 = l1_w1.slot[1];
                                const int64_t r0_64_9 = (int64_t)(row_start_17);
                                ev_x1_valid.wait();
                                if (vm_17 < 128) {
                                    set_constant_to_l1(slot_305, (bfloat16_t)(0.0f), 4096);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<bfloat16_t, Position::L1> view_208 = l1_w1.slot[1];
                                const GMTensor<bfloat16_t> view_209 = x_shared[((r0_64_9 * D_hidden_sh) + k1_t_1)];
                                gm_to_l1_nd2nz(view_208, view_209, vm_17, 256, 128, D_hidden_sh);
                                ev_x1_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_306 = l1_w1.slot[0];
                                const Tensor<bfloat16_t, Position::L1> slot_307 = l1_x.slot[0];
                                ev_w0_ready.wait();
                                ev_x0_ready.wait();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_308 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_210 = l1_w1.slot[0];
                                l1_to_l0<false>(slot_308, view_210, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_309 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_211 = l1_x.slot[0];
                                l1_to_l0<false>(slot_309, view_211, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const bool cmp_63 = tail_is_first_kb_1 != 0;
                                if (cmp_63) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_310 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_311 = l0b.slot[0];
                                    mmad(l0c0, slot_310, slot_311, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_312 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_313 = l0b.slot[0];
                                    mmad(l0c0, slot_312, slot_313, 128, 128, 128, false);
                                }
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_314 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_212 = l1_x.slot[0][32768];
                                l1_to_l0<false>(slot_314, view_212, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                if (cmp_63) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_315 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_316 = l0b.slot[1];
                                    mmad(l0c1, slot_315, slot_316, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_317 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_318 = l0b.slot[1];
                                    mmad(l0c1, slot_317, slot_318, 128, 128, 128, false);
                                }
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_319 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_213 = l1_w1.slot[0][16384];
                                l1_to_l0<false>(slot_319, view_213, 128, 512, 128, 128);
                                ev_x0_valid.set();
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_320 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_214 = l1_x.slot[0][16384];
                                l1_to_l0<false>(slot_320, view_214, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_321 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_322 = l0b.slot[0];
                                mmad(l0c0, slot_321, slot_322, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_323 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_215 = l1_x.slot[0][49152];
                                l1_to_l0<false>(slot_323, view_215, 128, 512, 128, 128);
                                ev_w0_valid.set();
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_324 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_325 = l0b.slot[1];
                                mmad(l0c1, slot_324, slot_325, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                const Tensor<bfloat16_t, Position::L1> slot_326 = l1_w1.slot[1];
                                const Tensor<bfloat16_t, Position::L1> slot_327 = l1_x.slot[1];
                                ev_w1_ready.wait();
                                ev_x1_ready.wait();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_328 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_216 = l1_w1.slot[1];
                                l1_to_l0<false>(slot_328, view_216, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_329 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_217 = l1_x.slot[1];
                                l1_to_l0<false>(slot_329, view_217, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_330 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_331 = l0b.slot[0];
                                mmad(l0c0, slot_330, slot_331, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_332 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_218 = l1_x.slot[1][32768];
                                l1_to_l0<false>(slot_332, view_218, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_333 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_334 = l0b.slot[1];
                                mmad(l0c1, slot_333, slot_334, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_335 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_219 = l1_w1.slot[1][16384];
                                l1_to_l0<false>(slot_335, view_219, 128, 512, 128, 128);
                                ev_x1_valid.set();
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_336 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_220 = l1_x.slot[1][16384];
                                l1_to_l0<false>(slot_336, view_220, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_337 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_338 = l0b.slot[0];
                                mmad(l0c0, slot_337, slot_338, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_339 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_221 = l1_x.slot[1][49152];
                                l1_to_l0<false>(slot_339, view_221, 128, 512, 128, 128);
                                ev_w1_valid.set();
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_340 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_341 = l0b.slot[1];
                                mmad(l0c1, slot_340, slot_341, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                            } else {
                                for (int32_t kb_pair_3 = 0; kb_pair_3 < sh_k_pairs; kb_pair_3 += 1) {
                                    const int32_t k1_3 = ((kb_pair_3 * 2) + 1) * 256;
                                    const int32_t k2_3 = k1_3 + 256;
                                    const bool cmp_65 = kb_pair_3 == 0;
                                    int32_t is_first_kb_3_state = 0;
                                    if (cmp_65) {
                                        is_first_kb_3_state = 1;
                                    } else {
                                        is_first_kb_3_state = 0;
                                    }
                                    const int32_t is_first_kb_3 = (int32_t)(is_first_kb_3_state);
                                    const Tensor<bfloat16_t, Position::L1> slot_342 = l1_x.slot[1];
                                    ev_w1_valid.wait();
                                    const bool cmp_66 = s_sh_1 < n_sh_chunks;
                                    if (cmp_66) {
                                        const int32_t g_off_20 = s_sh_1 * 128;
                                        const int32_t u_off_20 = D_inter_sh + g_off_20;
                                        const Tensor<bfloat16_t, Position::L1> view_222 = l1_x.slot[1];
                                        const GMTensor<bfloat16_t> view_223 =
                                            w_sh_fc1[((g_off_20 * D_hidden_sh) + k1_3)];
                                        gm_to_l1_nd2nz(view_222, view_223, 128, 256, 128, D_hidden_sh);
                                        const Tensor<bfloat16_t, Position::L1> view_224 = l1_x.slot[1][32768];
                                        const GMTensor<bfloat16_t> view_225 =
                                            w_sh_fc1[((u_off_20 * D_hidden_sh) + k1_3)];
                                        gm_to_l1_nd2nz(view_224, view_225, 128, 256, 128, D_hidden_sh);
                                    } else {
                                        const int32_t g_off_21 = (s_sh_1 - n_sh_chunks) * 128;
                                        const int32_t u_off_21 = D_inter_sh + g_off_21;
                                        const Tensor<bfloat16_t, Position::L1> view_226 = l1_x.slot[1];
                                        const GMTensor<bfloat16_t> view_227 = w_mod_fc1[(
                                            ((mod_id_17 * (Sh_fc1_rows * D_hidden_sh)) + (g_off_21 * D_hidden_sh)) +
                                            k1_3)];
                                        gm_to_l1_nd2nz(view_226, view_227, 128, 256, 128, D_hidden_sh);
                                        const Tensor<bfloat16_t, Position::L1> view_228 = l1_x.slot[1][32768];
                                        const GMTensor<bfloat16_t> view_229 = w_mod_fc1[(
                                            ((mod_id_17 * (Sh_fc1_rows * D_hidden_sh)) + (u_off_21 * D_hidden_sh)) +
                                            k1_3)];
                                        gm_to_l1_nd2nz(view_228, view_229, 128, 256, 128, D_hidden_sh);
                                    }
                                    ev_w1_ready.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_343 = l1_w1.slot[1];
                                    const int64_t r0_64_10 = (int64_t)(row_start_17);
                                    ev_x1_valid.wait();
                                    const bool cmp_67 = vm_17 < 128;
                                    if (cmp_67) {
                                        set_constant_to_l1(slot_343, (bfloat16_t)(0.0f), 4096);
                                        PipeBarrier<PIPE_MTE2>();
                                    }
                                    const Tensor<bfloat16_t, Position::L1> view_230 = l1_w1.slot[1];
                                    const int64_t add_132 = r0_64_10 + vm_17;
                                    const GMTensor<bfloat16_t> view_231 = x_shared[((r0_64_10 * D_hidden_sh) + k1_3)];
                                    gm_to_l1_nd2nz(view_230, view_231, vm_17, 256, 128, D_hidden_sh);
                                    ev_x1_ready.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_344 = l1_w1.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> slot_345 = l1_x.slot[0];
                                    ev_w0_ready.wait();
                                    ev_x0_ready.wait();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_346 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_232 = l1_w1.slot[0];
                                    l1_to_l0<false>(slot_346, view_232, 128, 512, 128, 128);
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_347 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_233 = l1_x.slot[0];
                                    l1_to_l0<false>(slot_347, view_233, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const bool cmp_68 = is_first_kb_3 != 0;
                                    if (cmp_68) {
                                        const Tensor<bfloat16_t, Position::L0A> slot_348 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_349 = l0b.slot[0];
                                        mmad(l0c0, slot_348, slot_349, 128, 128, 128, true);
                                    } else {
                                        const Tensor<bfloat16_t, Position::L0A> slot_350 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_351 = l0b.slot[0];
                                        mmad(l0c0, slot_350, slot_351, 128, 128, 128, false);
                                    }
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_352 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_234 = l1_x.slot[0][32768];
                                    l1_to_l0<false>(slot_352, view_234, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    if (cmp_68) {
                                        const Tensor<bfloat16_t, Position::L0A> slot_353 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_354 = l0b.slot[1];
                                        mmad(l0c1, slot_353, slot_354, 128, 128, 128, true);
                                    } else {
                                        const Tensor<bfloat16_t, Position::L0A> slot_355 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_356 = l0b.slot[1];
                                        mmad(l0c1, slot_355, slot_356, 128, 128, 128, false);
                                    }
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_357 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_235 = l1_w1.slot[0][16384];
                                    l1_to_l0<false>(slot_357, view_235, 128, 512, 128, 128);
                                    ev_x0_valid.set();
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_358 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_236 = l1_x.slot[0][16384];
                                    l1_to_l0<false>(slot_358, view_236, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_359 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_360 = l0b.slot[0];
                                    mmad(l0c0, slot_359, slot_360, 128, 128, 128, false);
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_361 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_237 = l1_x.slot[0][49152];
                                    l1_to_l0<false>(slot_361, view_237, 128, 512, 128, 128);
                                    ev_w0_valid.set();
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_362 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_363 = l0b.slot[1];
                                    mmad(l0c1, slot_362, slot_363, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_364 = l1_x.slot[0];
                                    ev_w0_valid.wait();
                                    if (cmp_66) {
                                        const int32_t g_off_22 = s_sh_1 * 128;
                                        const int32_t u_off_22 = D_inter_sh + g_off_22;
                                        const Tensor<bfloat16_t, Position::L1> view_238 = l1_x.slot[0];
                                        const GMTensor<bfloat16_t> view_239 =
                                            w_sh_fc1[((g_off_22 * D_hidden_sh) + k2_3)];
                                        gm_to_l1_nd2nz(view_238, view_239, 128, 256, 128, D_hidden_sh);
                                        const Tensor<bfloat16_t, Position::L1> view_240 = l1_x.slot[0][32768];
                                        const GMTensor<bfloat16_t> view_241 =
                                            w_sh_fc1[((u_off_22 * D_hidden_sh) + k2_3)];
                                        gm_to_l1_nd2nz(view_240, view_241, 128, 256, 128, D_hidden_sh);
                                    } else {
                                        const int32_t g_off_23 = (s_sh_1 - n_sh_chunks) * 128;
                                        const int32_t u_off_23 = D_inter_sh + g_off_23;
                                        const Tensor<bfloat16_t, Position::L1> view_242 = l1_x.slot[0];
                                        const GMTensor<bfloat16_t> view_243 = w_mod_fc1[(
                                            ((mod_id_17 * (Sh_fc1_rows * D_hidden_sh)) + (g_off_23 * D_hidden_sh)) +
                                            k2_3)];
                                        gm_to_l1_nd2nz(view_242, view_243, 128, 256, 128, D_hidden_sh);
                                        const Tensor<bfloat16_t, Position::L1> view_244 = l1_x.slot[0][32768];
                                        const GMTensor<bfloat16_t> view_245 = w_mod_fc1[(
                                            ((mod_id_17 * (Sh_fc1_rows * D_hidden_sh)) + (u_off_23 * D_hidden_sh)) +
                                            k2_3)];
                                        gm_to_l1_nd2nz(view_244, view_245, 128, 256, 128, D_hidden_sh);
                                    }
                                    ev_w0_ready.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_365 = l1_w1.slot[0];
                                    ev_x0_valid.wait();
                                    if (cmp_67) {
                                        set_constant_to_l1(slot_365, (bfloat16_t)(0.0f), 4096);
                                        PipeBarrier<PIPE_MTE2>();
                                    }
                                    const Tensor<bfloat16_t, Position::L1> view_246 = l1_w1.slot[0];
                                    const GMTensor<bfloat16_t> view_247 = x_shared[((r0_64_10 * D_hidden_sh) + k2_3)];
                                    gm_to_l1_nd2nz(view_246, view_247, vm_17, 256, 128, D_hidden_sh);
                                    ev_x0_ready.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_366 = l1_w1.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> slot_367 = l1_x.slot[1];
                                    ev_w1_ready.wait();
                                    ev_x1_ready.wait();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_368 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_248 = l1_w1.slot[1];
                                    l1_to_l0<false>(slot_368, view_248, 128, 512, 128, 128);
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_369 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_249 = l1_x.slot[1];
                                    l1_to_l0<false>(slot_369, view_249, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_370 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_371 = l0b.slot[0];
                                    mmad(l0c0, slot_370, slot_371, 128, 128, 128, false);
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_372 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_250 = l1_x.slot[1][32768];
                                    l1_to_l0<false>(slot_372, view_250, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_373 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_374 = l0b.slot[1];
                                    mmad(l0c1, slot_373, slot_374, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_375 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_251 = l1_w1.slot[1][16384];
                                    l1_to_l0<false>(slot_375, view_251, 128, 512, 128, 128);
                                    ev_x1_valid.set();
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_376 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_252 = l1_x.slot[1][16384];
                                    l1_to_l0<false>(slot_376, view_252, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_377 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_378 = l0b.slot[0];
                                    mmad(l0c0, slot_377, slot_378, 128, 128, 128, false);
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_379 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_253 = l1_x.slot[1][49152];
                                    l1_to_l0<false>(slot_379, view_253, 128, 512, 128, 128);
                                    ev_w1_valid.set();
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_380 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_381 = l0b.slot[1];
                                    mmad(l0c1, slot_380, slot_381, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                }
                                const Tensor<bfloat16_t, Position::L1> slot_382 = l1_w1.slot[0];
                                const Tensor<bfloat16_t, Position::L1> slot_383 = l1_x.slot[0];
                                ev_w0_ready.wait();
                                ev_x0_ready.wait();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_384 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_254 = l1_w1.slot[0];
                                l1_to_l0<false>(slot_384, view_254, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_385 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_255 = l1_x.slot[0];
                                l1_to_l0<false>(slot_385, view_255, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_386 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_387 = l0b.slot[0];
                                mmad(l0c0, slot_386, slot_387, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_388 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_256 = l1_x.slot[0][32768];
                                l1_to_l0<false>(slot_388, view_256, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_389 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_390 = l0b.slot[1];
                                mmad(l0c1, slot_389, slot_390, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_391 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_257 = l1_w1.slot[0][16384];
                                l1_to_l0<false>(slot_391, view_257, 128, 512, 128, 128);
                                ev_x0_valid.set();
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_392 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_258 = l1_x.slot[0][16384];
                                l1_to_l0<false>(slot_392, view_258, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_393 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_394 = l0b.slot[0];
                                mmad(l0c0, slot_393, slot_394, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_395 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_259 = l1_x.slot[0][49152];
                                l1_to_l0<false>(slot_395, view_259, 128, 512, 128, 128);
                                ev_w0_valid.set();
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_396 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_397 = l0b.slot[1];
                                mmad(l0c1, slot_396, slot_397, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                            }
                        }
                        ev_c0_ready.set();
                        ev_c1_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        const Tensor<bfloat16_t, Position::UB> slot_398 = ub_cv_g.get(gu_beat_0a_carry_3);
                        const int32_t vm_lo_2 = Min(vm_17, 64);
                        const int32_t vm_hi_2 = Max(vm_17 - 64, 0);
                        ev_c0_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> view_260 = ub_cv_g.get(gu_beat_0a_carry_3);
                        const Tensor<float, Position::L0C> view_261 = l0c0;
                        l0c_to_ub(
                            view_260, view_261, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        const bool cmp_72 = vm_hi_2 > 0;
                        if (cmp_72) {
                            const Tensor<bfloat16_t, Position::UB> view_262 = ub_cv_g.get(gu_beat_0a_carry_3);
                            const Tensor<float, Position::L0C> view_263 = l0c0[1024];
                            l0c_to_ub(
                                view_262, view_263, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        }
                        ev_c0_valid.set();
                        ev_c1_ready.wait();
                        const Tensor<bfloat16_t, Position::UB> view_264 = ub_cv_g.get(gu_beat_0a_carry_3)[8192];
                        const Tensor<float, Position::L0C> view_265 = l0c1;
                        l0c_to_ub(
                            view_264, view_265, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        if (cmp_72) {
                            const Tensor<bfloat16_t, Position::UB> view_266 = ub_cv_g.get(gu_beat_0a_carry_3)[8192];
                            const Tensor<float, Position::L0C> view_267 = l0c1[1024];
                            l0c_to_ub(
                                view_266, view_267, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        }
                        ev_c1_valid.set();
                        CUBE_READY<PIPE_FIX>(1);
                        gu_beat_0a_4_state = gu_beat_0a_carry_3 + 1;
                    }
                    gu_beat_0a_5_state = (int32_t)(gu_beat_0a_4_state);
                }
                gu_beat_0a_6_state = (int32_t)(gu_beat_0a_5_state);
            }
            gu_beat_0a_7_state = (int32_t)(gu_beat_0a_6_state);
        }
        PipeBarrier<PIPE_ALL>();
    }
    WAIT_VEC<PIPE_S>(6);
    DataCacheCleanAndInvalid(
        tile_sched, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);
    const int32_t total_tiles = meta_out.load(0);
    const int32_t rem_tiles = Max(0, total_tiles - gid);
    const int32_t idiv_81 = rem_tiles / G;
    const int32_t idiv_82 = rem_tiles % G;
    const bool idiv_83 = idiv_82 != 0;
    const bool idiv_84 = rem_tiles < 0;
    const bool idiv_85 = G < 0;
    const bool idiv_86 = idiv_84 == idiv_85;
    const bool idiv_87 = idiv_83 && idiv_86;
    const int32_t idiv_88 = (idiv_87) ? (1) : (0);
    const int32_t n_my_tiles = idiv_81 + idiv_88;
    if (n_my_tiles > 0) {
        ev_x0_valid.wait();
        ev_x0_ready.set();
        const int32_t add_206 = n_my_tiles + 2;
        int32_t gu_beat_6_state = 0;
        int32_t max_marked_head_3_state = 0;
        for (int32_t step = 0; step < add_206; step += 1) {
            const int32_t gu_beat_carry = (int32_t)(gu_beat_6_state);
            const int32_t max_marked_head_carry = (int32_t)(max_marked_head_3_state);
            if (step < n_my_tiles) {
                const int32_t tid_g = gid + (step * G);
                const int32_t m0_g = tile_sched.load((tid_g * 4) + 2);
                const int32_t vm_g = tile_sched.load((tid_g * 4) + 3);
            }
            const bool cmp_124 = step >= 3;
            int32_t max_marked_head_2_state = 0;
            if (cmp_124) {
                const int32_t tid_prev = gid + (((step - 1) - 2) * G);
                const int32_t h_prev = tile_sched.load((tid_prev * 4) + 1);
                max_marked_head_2_state = Max(max_marked_head_carry, h_prev);
            } else {
                max_marked_head_2_state = max_marked_head_carry;
            }
            const int32_t max_marked_head_2 = (int32_t)(max_marked_head_2_state);
            ev_x0_ready.wait();
            const bool cmp_126 = step >= 1;
            int32_t gu_beat_5_state = 0;
            if (cmp_126) {
                const bool cmp_127 = step < (n_my_tiles + 1);
                int32_t gu_beat_4_state = 0;
                if (cmp_127) {
                    const int32_t tid = gid + ((step - 1) * G);
                    const int32_t flat_e = tile_sched.load(tid * 4);
                    const int64_t fe64 = (int64_t)(flat_e);
                    const int32_t vm_48 = tile_sched.load((tid * 4) + 3);
                    const int32_t vm0 = Min(128, vm_48);
                    const int32_t vm1 = Max(0, vm_48 - 128);
                    const Tensor<bfloat16_t, Position::L1> slot_427 = l1_w1.slot[0];
                    ev_w0_valid.wait();
                    const Tensor<bfloat16_t, Position::L1> view_334 = l1_w1.slot[0];
                    const GMTensor<bfloat16_t> view_335 = w_gate[(fe64 * (512 * D_expert))];
                    gm_to_l1_nd2nz(view_334, view_335, 128, 128, 128, D_expert);
                    const Tensor<bfloat16_t, Position::L1> view_336 = l1_w1.slot[0][16384];
                    const GMTensor<bfloat16_t> view_337 = w_gate[((fe64 * (512 * D_expert)) + (8 * (D_expert * 16)))];
                    gm_to_l1_nd2nz(view_336, view_337, 128, 128, 128, D_expert);
                    const Tensor<bfloat16_t, Position::L1> view_338 = l1_w1.slot[0][32768];
                    const GMTensor<bfloat16_t> view_339 = w_gate[((fe64 * (512 * D_expert)) + (16 * (D_expert * 16)))];
                    gm_to_l1_nd2nz(view_338, view_339, 128, 128, 128, D_expert);
                    const Tensor<bfloat16_t, Position::L1> view_340 = l1_w1.slot[0][49152];
                    const GMTensor<bfloat16_t> view_341 = w_gate[((fe64 * (512 * D_expert)) + (24 * (D_expert * 16)))];
                    gm_to_l1_nd2nz(view_340, view_341, 128, 128, 128, D_expert);
                    ev_w0_ready.set();
                    const int32_t sub_230 = n_exp_chunks + -1;
                    int32_t gu_beat_2_state = gu_beat_carry;
                    for (int32_t j = 0; j < sub_230; j += 1) {
                        const int32_t gu_beat_carry_1 = (int32_t)(gu_beat_2_state);
                        const int32_t col_off = j * 128;
                        const Tensor<bfloat16_t, Position::L1> slot_428 = l1_w1.slot[1];
                        ev_w1_valid.wait();
                        const Tensor<bfloat16_t, Position::L1> view_342 = l1_w1.slot[1];
                        const int32_t add_245 = col_off + 128;
                        const GMTensor<bfloat16_t> view_343 = w_up[((fe64 * (512 * D_expert)) + col_off)];
                        gm_to_l1_nd2nz(view_342, view_343, 128, 128, 128, D_expert);
                        const Tensor<bfloat16_t, Position::L1> view_344 = l1_w1.slot[1][16384];
                        const GMTensor<bfloat16_t> view_345 =
                            w_up[(((fe64 * (512 * D_expert)) + (8 * (D_expert * 16))) + col_off)];
                        gm_to_l1_nd2nz(view_344, view_345, 128, 128, 128, D_expert);
                        const Tensor<bfloat16_t, Position::L1> view_346 = l1_w1.slot[1][32768];
                        const GMTensor<bfloat16_t> view_347 =
                            w_up[(((fe64 * (512 * D_expert)) + (16 * (D_expert * 16))) + col_off)];
                        gm_to_l1_nd2nz(view_346, view_347, 128, 128, 128, D_expert);
                        const Tensor<bfloat16_t, Position::L1> view_348 = l1_w1.slot[1][49152];
                        const GMTensor<bfloat16_t> view_349 =
                            w_up[(((fe64 * (512 * D_expert)) + (24 * (D_expert * 16))) + col_off)];
                        gm_to_l1_nd2nz(view_348, view_349, 128, 128, 128, D_expert);
                        ev_w1_ready.set();
                        if (vm1 > 0) {
                            const Tensor<bfloat16_t, Position::L1> slot_429 = l1_w1.slot[0];
                            const Tensor<bfloat16_t, Position::UB> slot_430 = ub_cv_g.get(gu_beat_carry_1);
                            ev_w0_ready.wait();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_431 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_432 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_350 = l1_x.slot[0];
                            l1_to_l0<false>(slot_431, view_350, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_433 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_351 = l1_w1.slot[0];
                            l1_to_l0<true>(slot_433, view_351, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            ev_c0_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_434 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_435 = l0b.slot[0];
                            mmad(l0c0, slot_434, slot_435, 128, 128, 128, true);
                            ev_l0a_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_436 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_437 = l1_x.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_352 = l1_x.slot[1];
                            l1_to_l0<false>(slot_436, view_352, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            ev_c1_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_438 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_439 = l0b.slot[0];
                            mmad(l0c1, slot_438, slot_439, 128, 128, 128, true);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_440 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_441 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_353 = l1_x.slot[0][16384];
                            l1_to_l0<false>(slot_440, view_353, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_442 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_354 = l1_w1.slot[0][16384];
                            l1_to_l0<true>(slot_442, view_354, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_443 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_444 = l0b.slot[1];
                            mmad(l0c0, slot_443, slot_444, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_445 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_446 = l1_x.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_355 = l1_x.slot[1][16384];
                            l1_to_l0<false>(slot_445, view_355, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_447 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_448 = l0b.slot[1];
                            mmad(l0c1, slot_447, slot_448, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_449 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_450 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_356 = l1_x.slot[0][32768];
                            l1_to_l0<false>(slot_449, view_356, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_451 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_357 = l1_w1.slot[0][32768];
                            l1_to_l0<true>(slot_451, view_357, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_452 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_453 = l0b.slot[0];
                            mmad(l0c0, slot_452, slot_453, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_454 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_455 = l1_x.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_358 = l1_x.slot[1][32768];
                            l1_to_l0<false>(slot_454, view_358, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_456 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_457 = l0b.slot[0];
                            mmad(l0c1, slot_456, slot_457, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_458 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_459 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_359 = l1_x.slot[0][49152];
                            l1_to_l0<false>(slot_458, view_359, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_460 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_360 = l1_w1.slot[0][49152];
                            l1_to_l0<true>(slot_460, view_360, 128, 512, 128, 128);
                            ev_w0_valid.set();
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_461 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_462 = l0b.slot[1];
                            mmad(l0c0, slot_461, slot_462, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_c0_ready.set();
                            WAIT_VEC<PIPE_S>(1);
                            ev_c0_ready.wait();
                            l0c_to_ub(slot_430, l0c0, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                            ev_c0_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_463 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_464 = l1_x.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_361 = l1_x.slot[1][49152];
                            l1_to_l0<false>(slot_463, view_361, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_465 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_466 = l0b.slot[1];
                            mmad(l0c1, slot_465, slot_466, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_c1_ready.set();
                            ev_c1_ready.wait();
                            l0c_to_ub(slot_430, l0c1, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c1_valid.set();
                            const Tensor<bfloat16_t, Position::L1> slot_467 = l1_w1.slot[0];
                            ev_w0_valid.wait();
                            const Tensor<bfloat16_t, Position::L1> view_362 = l1_w1.slot[0];
                            const GMTensor<bfloat16_t> view_363 = w_gate[((fe64 * (512 * D_expert)) + add_245)];
                            gm_to_l1_nd2nz(view_362, view_363, 128, 128, 128, D_expert);
                            const Tensor<bfloat16_t, Position::L1> view_364 = l1_w1.slot[0][16384];
                            const GMTensor<bfloat16_t> view_365 =
                                w_gate[(((fe64 * (512 * D_expert)) + (8 * (D_expert * 16))) + add_245)];
                            gm_to_l1_nd2nz(view_364, view_365, 128, 128, 128, D_expert);
                            const Tensor<bfloat16_t, Position::L1> view_366 = l1_w1.slot[0][32768];
                            const GMTensor<bfloat16_t> view_367 =
                                w_gate[(((fe64 * (512 * D_expert)) + (16 * (D_expert * 16))) + add_245)];
                            gm_to_l1_nd2nz(view_366, view_367, 128, 128, 128, D_expert);
                            const Tensor<bfloat16_t, Position::L1> view_368 = l1_w1.slot[0][49152];
                            const GMTensor<bfloat16_t> view_369 =
                                w_gate[(((fe64 * (512 * D_expert)) + (24 * (D_expert * 16))) + add_245)];
                            gm_to_l1_nd2nz(view_368, view_369, 128, 128, 128, D_expert);
                            ev_w0_ready.set();
                            const Tensor<bfloat16_t, Position::L1> slot_468 = l1_w1.slot[1];
                            const Tensor<bfloat16_t, Position::UB> slot_469 = ub_cv_u.get(gu_beat_carry_1);
                            ev_w1_ready.wait();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_470 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_471 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_370 = l1_x.slot[0];
                            l1_to_l0<false>(slot_470, view_370, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_472 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_371 = l1_w1.slot[1];
                            l1_to_l0<true>(slot_472, view_371, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            ev_c2_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_473 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_474 = l0b.slot[0];
                            mmad(l0c2, slot_473, slot_474, 128, 128, 128, true);
                            ev_l0a_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_475 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_476 = l1_x.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_372 = l1_x.slot[1];
                            l1_to_l0<false>(slot_475, view_372, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            ev_c3_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_477 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_478 = l0b.slot[0];
                            mmad(l0c3, slot_477, slot_478, 128, 128, 128, true);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_479 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_480 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_373 = l1_x.slot[0][16384];
                            l1_to_l0<false>(slot_479, view_373, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_481 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_374 = l1_w1.slot[1][16384];
                            l1_to_l0<true>(slot_481, view_374, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_482 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_483 = l0b.slot[1];
                            mmad(l0c2, slot_482, slot_483, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_484 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_485 = l1_x.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_375 = l1_x.slot[1][16384];
                            l1_to_l0<false>(slot_484, view_375, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_486 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_487 = l0b.slot[1];
                            mmad(l0c3, slot_486, slot_487, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_488 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_489 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_376 = l1_x.slot[0][32768];
                            l1_to_l0<false>(slot_488, view_376, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_490 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_377 = l1_w1.slot[1][32768];
                            l1_to_l0<true>(slot_490, view_377, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_491 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_492 = l0b.slot[0];
                            mmad(l0c2, slot_491, slot_492, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_493 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_494 = l1_x.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_378 = l1_x.slot[1][32768];
                            l1_to_l0<false>(slot_493, view_378, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_495 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_496 = l0b.slot[0];
                            mmad(l0c3, slot_495, slot_496, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_497 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_498 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_379 = l1_x.slot[0][49152];
                            l1_to_l0<false>(slot_497, view_379, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_499 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_380 = l1_w1.slot[1][49152];
                            l1_to_l0<true>(slot_499, view_380, 128, 512, 128, 128);
                            ev_w1_valid.set();
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_500 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_501 = l0b.slot[1];
                            mmad(l0c2, slot_500, slot_501, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_c2_ready.set();
                            ev_c2_ready.wait();
                            l0c_to_ub(slot_469, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                            ev_c2_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_502 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_503 = l1_x.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_381 = l1_x.slot[1][49152];
                            l1_to_l0<false>(slot_502, view_381, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_504 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_505 = l0b.slot[1];
                            mmad(l0c3, slot_504, slot_505, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_c3_ready.set();
                            ev_c3_ready.wait();
                            l0c_to_ub(slot_469, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                            ev_c3_valid.set();
                            CUBE_READY<PIPE_FIX>(1);
                        } else {
                            const Tensor<bfloat16_t, Position::L1> slot_506 = l1_w1.slot[0];
                            const Tensor<bfloat16_t, Position::UB> slot_507 = ub_cv_g.get(gu_beat_carry_1);
                            ev_w0_ready.wait();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_508 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_509 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_382 = l1_x.slot[0];
                            l1_to_l0<false>(slot_508, view_382, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_510 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_383 = l1_w1.slot[0];
                            l1_to_l0<true>(slot_510, view_383, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            ev_c0_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_511 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_512 = l0b.slot[0];
                            mmad(l0c0, slot_511, slot_512, 128, 128, 128, true);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_513 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_514 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_384 = l1_x.slot[0][16384];
                            l1_to_l0<false>(slot_513, view_384, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_515 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_385 = l1_w1.slot[0][16384];
                            l1_to_l0<true>(slot_515, view_385, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_516 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_517 = l0b.slot[1];
                            mmad(l0c0, slot_516, slot_517, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_518 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_519 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_386 = l1_x.slot[0][32768];
                            l1_to_l0<false>(slot_518, view_386, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_520 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_387 = l1_w1.slot[0][32768];
                            l1_to_l0<true>(slot_520, view_387, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_521 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_522 = l0b.slot[0];
                            mmad(l0c0, slot_521, slot_522, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_523 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_524 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_388 = l1_x.slot[0][49152];
                            l1_to_l0<false>(slot_523, view_388, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_525 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_389 = l1_w1.slot[0][49152];
                            l1_to_l0<true>(slot_525, view_389, 128, 512, 128, 128);
                            ev_w0_valid.set();
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_526 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_527 = l0b.slot[1];
                            mmad(l0c0, slot_526, slot_527, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_c0_ready.set();
                            WAIT_VEC<PIPE_S>(1);
                            ev_c0_ready.wait();
                            l0c_to_ub(slot_507, l0c0, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                            ev_c0_valid.set();
                            const Tensor<bfloat16_t, Position::L1> slot_528 = l1_w1.slot[0];
                            ev_w0_valid.wait();
                            const Tensor<bfloat16_t, Position::L1> view_390 = l1_w1.slot[0];
                            const GMTensor<bfloat16_t> view_391 = w_gate[((fe64 * (512 * D_expert)) + add_245)];
                            gm_to_l1_nd2nz(view_390, view_391, 128, 128, 128, D_expert);
                            const Tensor<bfloat16_t, Position::L1> view_392 = l1_w1.slot[0][16384];
                            const GMTensor<bfloat16_t> view_393 =
                                w_gate[(((fe64 * (512 * D_expert)) + (8 * (D_expert * 16))) + add_245)];
                            gm_to_l1_nd2nz(view_392, view_393, 128, 128, 128, D_expert);
                            const Tensor<bfloat16_t, Position::L1> view_394 = l1_w1.slot[0][32768];
                            const GMTensor<bfloat16_t> view_395 =
                                w_gate[(((fe64 * (512 * D_expert)) + (16 * (D_expert * 16))) + add_245)];
                            gm_to_l1_nd2nz(view_394, view_395, 128, 128, 128, D_expert);
                            const Tensor<bfloat16_t, Position::L1> view_396 = l1_w1.slot[0][49152];
                            const GMTensor<bfloat16_t> view_397 =
                                w_gate[(((fe64 * (512 * D_expert)) + (24 * (D_expert * 16))) + add_245)];
                            gm_to_l1_nd2nz(view_396, view_397, 128, 128, 128, D_expert);
                            ev_w0_ready.set();
                            const Tensor<bfloat16_t, Position::L1> slot_529 = l1_w1.slot[1];
                            const Tensor<bfloat16_t, Position::UB> slot_530 = ub_cv_u.get(gu_beat_carry_1);
                            ev_w1_ready.wait();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_531 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_532 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_398 = l1_x.slot[0];
                            l1_to_l0<false>(slot_531, view_398, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_533 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_399 = l1_w1.slot[1];
                            l1_to_l0<true>(slot_533, view_399, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            ev_c1_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_534 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_535 = l0b.slot[0];
                            mmad(l0c1, slot_534, slot_535, 128, 128, 128, true);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_536 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_537 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_400 = l1_x.slot[0][16384];
                            l1_to_l0<false>(slot_536, view_400, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_538 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_401 = l1_w1.slot[1][16384];
                            l1_to_l0<true>(slot_538, view_401, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_539 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_540 = l0b.slot[1];
                            mmad(l0c1, slot_539, slot_540, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_541 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_542 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_402 = l1_x.slot[0][32768];
                            l1_to_l0<false>(slot_541, view_402, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_543 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_403 = l1_w1.slot[1][32768];
                            l1_to_l0<true>(slot_543, view_403, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_544 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_545 = l0b.slot[0];
                            mmad(l0c1, slot_544, slot_545, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_546 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_547 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_404 = l1_x.slot[0][49152];
                            l1_to_l0<false>(slot_546, view_404, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_548 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_405 = l1_w1.slot[1][49152];
                            l1_to_l0<true>(slot_548, view_405, 128, 512, 128, 128);
                            ev_w1_valid.set();
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_549 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_550 = l0b.slot[1];
                            mmad(l0c1, slot_549, slot_550, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_c1_ready.set();
                            ev_c1_ready.wait();
                            l0c_to_ub(slot_530, l0c1, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                            ev_c1_valid.set();
                            CUBE_READY<PIPE_FIX>(1);
                        }
                        gu_beat_2_state = gu_beat_carry_1 + 1;
                    }
                    const int32_t gu_beat_2 = (int32_t)(gu_beat_2_state);
                    const int32_t j_last = n_exp_chunks + -1;
                    const int32_t col_off_last = j_last * 128;
                    const Tensor<bfloat16_t, Position::L1> slot_555 = l1_w1.slot[1];
                    ev_w1_valid.wait();
                    const Tensor<bfloat16_t, Position::L1> view_407 = l1_w1.slot[1];
                    const GMTensor<bfloat16_t> view_408 = w_up[((fe64 * (512 * D_expert)) + col_off_last)];
                    gm_to_l1_nd2nz(view_407, view_408, 128, 128, 128, D_expert);
                    const Tensor<bfloat16_t, Position::L1> view_409 = l1_w1.slot[1][16384];
                    const GMTensor<bfloat16_t> view_410 =
                        w_up[(((fe64 * (512 * D_expert)) + (8 * (D_expert * 16))) + col_off_last)];
                    gm_to_l1_nd2nz(view_409, view_410, 128, 128, 128, D_expert);
                    const Tensor<bfloat16_t, Position::L1> view_411 = l1_w1.slot[1][32768];
                    const GMTensor<bfloat16_t> view_412 =
                        w_up[(((fe64 * (512 * D_expert)) + (16 * (D_expert * 16))) + col_off_last)];
                    gm_to_l1_nd2nz(view_411, view_412, 128, 128, 128, D_expert);
                    const Tensor<bfloat16_t, Position::L1> view_413 = l1_w1.slot[1][49152];
                    const GMTensor<bfloat16_t> view_414 =
                        w_up[(((fe64 * (512 * D_expert)) + (24 * (D_expert * 16))) + col_off_last)];
                    gm_to_l1_nd2nz(view_413, view_414, 128, 128, 128, D_expert);
                    ev_w1_ready.set();
                    if (vm1 > 0) {
                        const Tensor<bfloat16_t, Position::L1> slot_556 = l1_w1.slot[0];
                        const Tensor<bfloat16_t, Position::UB> slot_557 = ub_cv_g.get(gu_beat_2);
                        ev_w0_ready.wait();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_558 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_559 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_415 = l1_x.slot[0];
                        l1_to_l0<false>(slot_558, view_415, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_560 = l0b.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_416 = l1_w1.slot[0];
                        l1_to_l0<true>(slot_560, view_416, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        ev_c0_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_561 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_562 = l0b.slot[0];
                        mmad(l0c0, slot_561, slot_562, 128, 128, 128, true);
                        ev_l0a_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_563 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> slot_564 = l1_x.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_417 = l1_x.slot[1];
                        l1_to_l0<false>(slot_563, view_417, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0a_ready.wait();
                        ev_c1_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_565 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_566 = l0b.slot[0];
                        mmad(l0c1, slot_565, slot_566, 128, 128, 128, true);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_567 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_568 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_418 = l1_x.slot[0][16384];
                        l1_to_l0<false>(slot_567, view_418, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_569 = l0b.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_419 = l1_w1.slot[0][16384];
                        l1_to_l0<true>(slot_569, view_419, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_570 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_571 = l0b.slot[1];
                        mmad(l0c0, slot_570, slot_571, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_572 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> slot_573 = l1_x.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_420 = l1_x.slot[1][16384];
                        l1_to_l0<false>(slot_572, view_420, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0a_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_574 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_575 = l0b.slot[1];
                        mmad(l0c1, slot_574, slot_575, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_576 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_577 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_421 = l1_x.slot[0][32768];
                        l1_to_l0<false>(slot_576, view_421, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_578 = l0b.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_422 = l1_w1.slot[0][32768];
                        l1_to_l0<true>(slot_578, view_422, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_579 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_580 = l0b.slot[0];
                        mmad(l0c0, slot_579, slot_580, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_581 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> slot_582 = l1_x.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_423 = l1_x.slot[1][32768];
                        l1_to_l0<false>(slot_581, view_423, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0a_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_583 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_584 = l0b.slot[0];
                        mmad(l0c1, slot_583, slot_584, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_585 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_586 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_424 = l1_x.slot[0][49152];
                        l1_to_l0<false>(slot_585, view_424, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_587 = l0b.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_425 = l1_w1.slot[0][49152];
                        l1_to_l0<true>(slot_587, view_425, 128, 512, 128, 128);
                        ev_w0_valid.set();
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_588 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_589 = l0b.slot[1];
                        mmad(l0c0, slot_588, slot_589, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_c0_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        ev_c0_ready.wait();
                        l0c_to_ub(slot_557, l0c0, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c0_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_590 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> slot_591 = l1_x.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_426 = l1_x.slot[1][49152];
                        l1_to_l0<false>(slot_590, view_426, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0a_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_592 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_593 = l0b.slot[1];
                        mmad(l0c1, slot_592, slot_593, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_c1_ready.set();
                        ev_c1_ready.wait();
                        l0c_to_ub(slot_557, l0c1, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c1_valid.set();
                        const Tensor<bfloat16_t, Position::L1> slot_594 = l1_w1.slot[1];
                        const Tensor<bfloat16_t, Position::UB> slot_595 = ub_cv_u.get(gu_beat_2);
                        ev_w1_ready.wait();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_596 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_597 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_427 = l1_x.slot[0];
                        l1_to_l0<false>(slot_596, view_427, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_598 = l0b.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_428 = l1_w1.slot[1];
                        l1_to_l0<true>(slot_598, view_428, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        ev_c2_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_599 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_600 = l0b.slot[0];
                        mmad(l0c2, slot_599, slot_600, 128, 128, 128, true);
                        ev_l0a_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_601 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> slot_602 = l1_x.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_429 = l1_x.slot[1];
                        l1_to_l0<false>(slot_601, view_429, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0a_ready.wait();
                        ev_c3_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_603 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_604 = l0b.slot[0];
                        mmad(l0c3, slot_603, slot_604, 128, 128, 128, true);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_605 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_606 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_430 = l1_x.slot[0][16384];
                        l1_to_l0<false>(slot_605, view_430, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_607 = l0b.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_431 = l1_w1.slot[1][16384];
                        l1_to_l0<true>(slot_607, view_431, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_608 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_609 = l0b.slot[1];
                        mmad(l0c2, slot_608, slot_609, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_610 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> slot_611 = l1_x.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_432 = l1_x.slot[1][16384];
                        l1_to_l0<false>(slot_610, view_432, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0a_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_612 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_613 = l0b.slot[1];
                        mmad(l0c3, slot_612, slot_613, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_614 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_615 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_433 = l1_x.slot[0][32768];
                        l1_to_l0<false>(slot_614, view_433, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_616 = l0b.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_434 = l1_w1.slot[1][32768];
                        l1_to_l0<true>(slot_616, view_434, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_617 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_618 = l0b.slot[0];
                        mmad(l0c2, slot_617, slot_618, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_619 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> slot_620 = l1_x.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_435 = l1_x.slot[1][32768];
                        l1_to_l0<false>(slot_619, view_435, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0a_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_621 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_622 = l0b.slot[0];
                        mmad(l0c3, slot_621, slot_622, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_623 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_624 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_436 = l1_x.slot[0][49152];
                        l1_to_l0<false>(slot_623, view_436, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_625 = l0b.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_437 = l1_w1.slot[1][49152];
                        l1_to_l0<true>(slot_625, view_437, 128, 512, 128, 128);
                        ev_w1_valid.set();
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_626 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_627 = l0b.slot[1];
                        mmad(l0c2, slot_626, slot_627, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_c2_ready.set();
                        ev_c2_ready.wait();
                        l0c_to_ub(slot_595, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c2_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_628 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> slot_629 = l1_x.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_438 = l1_x.slot[1][49152];
                        l1_to_l0<false>(slot_628, view_438, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0a_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_630 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_631 = l0b.slot[1];
                        mmad(l0c3, slot_630, slot_631, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_c3_ready.set();
                        ev_c3_ready.wait();
                        l0c_to_ub(slot_595, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false);
                        ev_c3_valid.set();
                        CUBE_READY<PIPE_FIX>(1);
                    } else {
                        const Tensor<bfloat16_t, Position::L1> slot_632 = l1_w1.slot[0];
                        const Tensor<bfloat16_t, Position::UB> slot_633 = ub_cv_g.get(gu_beat_2);
                        ev_w0_ready.wait();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_634 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_635 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_439 = l1_x.slot[0];
                        l1_to_l0<false>(slot_634, view_439, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_636 = l0b.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_440 = l1_w1.slot[0];
                        l1_to_l0<true>(slot_636, view_440, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        ev_c0_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_637 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_638 = l0b.slot[0];
                        mmad(l0c0, slot_637, slot_638, 128, 128, 128, true);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_639 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> slot_640 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_441 = l1_x.slot[0][16384];
                        l1_to_l0<false>(slot_639, view_441, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_641 = l0b.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_442 = l1_w1.slot[0][16384];
                        l1_to_l0<true>(slot_641, view_442, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_642 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_643 = l0b.slot[1];
                        mmad(l0c0, slot_642, slot_643, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_644 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_645 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_443 = l1_x.slot[0][32768];
                        l1_to_l0<false>(slot_644, view_443, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_646 = l0b.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_444 = l1_w1.slot[0][32768];
                        l1_to_l0<true>(slot_646, view_444, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_647 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_648 = l0b.slot[0];
                        mmad(l0c0, slot_647, slot_648, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_649 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> slot_650 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_445 = l1_x.slot[0][49152];
                        l1_to_l0<false>(slot_649, view_445, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_651 = l0b.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_446 = l1_w1.slot[0][49152];
                        l1_to_l0<true>(slot_651, view_446, 128, 512, 128, 128);
                        ev_w0_valid.set();
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_652 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_653 = l0b.slot[1];
                        mmad(l0c0, slot_652, slot_653, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_c0_ready.set();
                        WAIT_VEC<PIPE_S>(1);
                        ev_c0_ready.wait();
                        l0c_to_ub(slot_633, l0c0, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c0_valid.set();
                        const Tensor<bfloat16_t, Position::L1> slot_654 = l1_w1.slot[1];
                        const Tensor<bfloat16_t, Position::UB> slot_655 = ub_cv_u.get(gu_beat_2);
                        ev_w1_ready.wait();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_656 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_657 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_447 = l1_x.slot[0];
                        l1_to_l0<false>(slot_656, view_447, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_658 = l0b.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_448 = l1_w1.slot[1];
                        l1_to_l0<true>(slot_658, view_448, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        ev_c1_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_659 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_660 = l0b.slot[0];
                        mmad(l0c1, slot_659, slot_660, 128, 128, 128, true);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_661 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> slot_662 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_449 = l1_x.slot[0][16384];
                        l1_to_l0<false>(slot_661, view_449, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_663 = l0b.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_450 = l1_w1.slot[1][16384];
                        l1_to_l0<true>(slot_663, view_450, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_664 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_665 = l0b.slot[1];
                        mmad(l0c1, slot_664, slot_665, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_666 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_667 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_451 = l1_x.slot[0][32768];
                        l1_to_l0<false>(slot_666, view_451, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_668 = l0b.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_452 = l1_w1.slot[1][32768];
                        l1_to_l0<true>(slot_668, view_452, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_669 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_670 = l0b.slot[0];
                        mmad(l0c1, slot_669, slot_670, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_671 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> slot_672 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_453 = l1_x.slot[0][49152];
                        l1_to_l0<false>(slot_671, view_453, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_673 = l0b.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_454 = l1_w1.slot[1][49152];
                        l1_to_l0<true>(slot_673, view_454, 128, 512, 128, 128);
                        ev_w1_valid.set();
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_674 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_675 = l0b.slot[1];
                        mmad(l0c1, slot_674, slot_675, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_c1_ready.set();
                        ev_c1_ready.wait();
                        l0c_to_ub(slot_655, l0c1, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false);
                        ev_c1_valid.set();
                        CUBE_READY<PIPE_FIX>(1);
                    }
                    gu_beat_4_state = gu_beat_2 + 1;
                } else {
                    gu_beat_4_state = gu_beat_carry;
                }
                gu_beat_5_state = (int32_t)(gu_beat_4_state);
            } else {
                gu_beat_5_state = gu_beat_carry;
            }
            const int32_t gu_beat_5 = (int32_t)(gu_beat_5_state);
            ev_x0_valid.set();
            if (step >= 2) {
                const int32_t tid_p = gid + ((step - 2) * G);
                const int32_t flat_e_p = tile_sched.load(tid_p * 4);
                const int64_t fe64_p = (int64_t)(flat_e_p);
                const int32_t m0_p = tile_sched.load((tid_p * 4) + 2);
                const int64_t m0_p64 = (int64_t)(m0_p);
                const int32_t vm_p = tile_sched.load((tid_p * 4) + 3);
                const int32_t vm0_p = Min(128, vm_p);
                const int32_t vm1_p = Max(0, vm_p - 128);
                const int32_t h_row_base_r = ((gid * 2) + ((step - 2) & 1)) * (n_exp_chunks * 256);
                const bool cmp_145 = n_exp_pairs == 1;
                int32_t tail_is_first_j_state = 0;
                if (cmp_145) {
                    tail_is_first_j_state = 1;
                } else {
                    tail_is_first_j_state = 0;
                }
                const int32_t tail_is_first_j = (int32_t)(tail_is_first_j_state);
                WAIT_VEC<PIPE_S>(2);
                ev_w0_valid.wait();
                ev_w1_valid.wait();
                set_fixpipe_spr<float, float>(true, false, 0.0f, 0, false, false);
                for (int32_t dn = 0; dn < 2; dn += 1) {
                    const int32_t n_base = dn * 256;
                    const Tensor<bfloat16_t, Position::L1> slot_683 = l1_w1.slot[0];
                    ev_hw2_valid.wait();
                    const bool cmp_146 = vm0_p < 128;
                    bool choice_10_state = false;
                    if (cmp_146) {
                        choice_10_state = true;
                    } else {
                        choice_10_state = vm1_p < 128;
                    }
                    const bool choice_10 = (bool)(choice_10_state);
                    if (choice_10) {
                        set_constant_to_l1(slot_683, (bfloat16_t)(0.0f), 4096);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<bfloat16_t, Position::L1> view_465 = l1_w1.slot[0];
                    const GMTensor<bfloat16_t> view_466 = h_ws[(h_row_base_r * 128)];
                    gm_to_l1_nd2nz(view_465, view_466, vm0_p, 128, 128, 128);
                    if (vm1_p > 0) {
                        const Tensor<bfloat16_t, Position::L1> view_467 = l1_w1.slot[0][16384];
                        const GMTensor<bfloat16_t> view_468 = h_ws[((h_row_base_r + 128) * 128)];
                        gm_to_l1_nd2nz(view_467, view_468, vm1_p, 128, 128, 128);
                    }
                    const Tensor<bfloat16_t, Position::L1> view_469 = l1_w1.slot[0][32768];
                    const GMTensor<bfloat16_t> view_470 = w_down[((fe64_p * (D_expert * 512)) + n_base)];
                    gm_to_l1_nd2nz(view_469, view_470, 128, 256, 128, 512);
                    ev_hw2_ready.set();
                    ev_c0_valid.wait();
                    ev_c1_valid.wait();
                    ev_c2_valid.wait();
                    ev_c3_valid.wait();
                    const int32_t sub_269 = n_exp_pairs + -1;
                    for (int32_t j_pair = 0; j_pair < sub_269; j_pair += 1) {
                        const int32_t j0_ = j_pair * 2;
                        const int32_t j1_ = j0_ + 1;
                        const bool cmp_149 = j_pair == 0;
                        int32_t is_first_j_state = 0;
                        if (cmp_149) {
                            is_first_j_state = 1;
                        } else {
                            is_first_j_state = 0;
                        }
                        const int32_t is_first_j = (int32_t)(is_first_j_state);
                        const Tensor<bfloat16_t, Position::L1> slot_684 = l1_w1.slot[1];
                        const int32_t col_off_1 = j1_ * 128;
                        const int32_t h_row_2 = j1_ * 256;
                        ev_hw2_valid.wait();
                        const bool cmp_150 = vm0_p < 128;
                        bool choice_11_state = false;
                        if (cmp_150) {
                            choice_11_state = true;
                        } else {
                            choice_11_state = vm1_p < 128;
                        }
                        const bool choice_11 = (bool)(choice_11_state);
                        if (choice_11) {
                            set_constant_to_l1(slot_684, (bfloat16_t)(0.0f), 4096);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<bfloat16_t, Position::L1> view_471 = l1_w1.slot[1];
                        const int32_t add_295 = h_row_base_r + h_row_2;
                        const GMTensor<bfloat16_t> view_472 = h_ws[(add_295 * 128)];
                        gm_to_l1_nd2nz(view_471, view_472, vm0_p, 128, 128, 128);
                        const bool cmp_152 = vm1_p > 0;
                        if (cmp_152) {
                            const Tensor<bfloat16_t, Position::L1> view_473 = l1_w1.slot[1][16384];
                            const GMTensor<bfloat16_t> view_474 = h_ws[((add_295 + 128) * 128)];
                            gm_to_l1_nd2nz(view_473, view_474, vm1_p, 128, 128, 128);
                        }
                        const Tensor<bfloat16_t, Position::L1> view_475 = l1_w1.slot[1][32768];
                        const GMTensor<bfloat16_t> view_476 =
                            w_down[(((fe64_p * (D_expert * 512)) + (col_off_1 * 512)) + n_base)];
                        gm_to_l1_nd2nz(view_475, view_476, 128, 256, 128, 512);
                        ev_hw2_ready.set();
                        const Tensor<bfloat16_t, Position::L1> slot_685 = l1_w1.slot[0];
                        ev_hw2_ready.wait();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_686 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_477 = l1_w1.slot[0];
                        l1_to_l0<false>(slot_686, view_477, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_687 = l0b.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_478 = l1_w1.slot[0][32768];
                        l1_to_l0<true>(slot_687, view_478, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const bool cmp_153 = is_first_j != 0;
                        if (cmp_153) {
                            const Tensor<bfloat16_t, Position::L0A> slot_688 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_689 = l0b.slot[0];
                            mmad(l0c0, slot_688, slot_689, 128, 128, 128, true);
                        } else {
                            const Tensor<bfloat16_t, Position::L0A> slot_690 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_691 = l0b.slot[0];
                            mmad(l0c0, slot_690, slot_691, 128, 128, 128, false);
                        }
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_692 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_479 = l1_w1.slot[0][16384];
                        l1_to_l0<false>(slot_692, view_479, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0a_ready.wait();
                        if (cmp_153) {
                            const Tensor<bfloat16_t, Position::L0A> slot_693 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_694 = l0b.slot[0];
                            mmad(l0c2, slot_693, slot_694, 128, 128, 128, true);
                        } else {
                            const Tensor<bfloat16_t, Position::L0A> slot_695 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_696 = l0b.slot[0];
                            mmad(l0c2, slot_695, slot_696, 128, 128, 128, false);
                        }
                        ev_l0b_valid.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_697 = l0b.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_480 = l1_w1.slot[0][49152];
                        l1_to_l0<true>(slot_697, view_480, 128, 512, 128, 128);
                        ev_hw2_valid.set();
                        ev_l0b_ready.set();
                        ev_l0b_ready.wait();
                        if (cmp_153) {
                            const Tensor<bfloat16_t, Position::L0A> slot_698 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_699 = l0b.slot[1];
                            mmad(l0c1, slot_698, slot_699, 128, 128, 128, true);
                            ev_l0a_valid.set();
                            const Tensor<bfloat16_t, Position::L0A> slot_700 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_701 = l0b.slot[1];
                            mmad(l0c3, slot_700, slot_701, 128, 128, 128, true);
                        } else {
                            const Tensor<bfloat16_t, Position::L0A> slot_702 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_703 = l0b.slot[1];
                            mmad(l0c1, slot_702, slot_703, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            const Tensor<bfloat16_t, Position::L0A> slot_704 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_705 = l0b.slot[1];
                            mmad(l0c3, slot_704, slot_705, 128, 128, 128, false);
                        }
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        const Tensor<bfloat16_t, Position::L1> slot_706 = l1_w1.slot[0];
                        const int32_t add_305 = j0_ + 2;
                        const int32_t col_off_2 = add_305 * 128;
                        const int32_t h_row_3 = add_305 * 256;
                        ev_hw2_valid.wait();
                        bool choice_12_state = false;
                        if (cmp_150) {
                            choice_12_state = true;
                        } else {
                            choice_12_state = vm1_p < 128;
                        }
                        const bool choice_12 = (bool)(choice_12_state);
                        if (choice_12) {
                            set_constant_to_l1(slot_706, (bfloat16_t)(0.0f), 4096);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<bfloat16_t, Position::L1> view_481 = l1_w1.slot[0];
                        const int32_t add_306 = h_row_base_r + h_row_3;
                        const GMTensor<bfloat16_t> view_482 = h_ws[(add_306 * 128)];
                        gm_to_l1_nd2nz(view_481, view_482, vm0_p, 128, 128, 128);
                        if (cmp_152) {
                            const Tensor<bfloat16_t, Position::L1> view_483 = l1_w1.slot[0][16384];
                            const GMTensor<bfloat16_t> view_484 = h_ws[((add_306 + 128) * 128)];
                            gm_to_l1_nd2nz(view_483, view_484, vm1_p, 128, 128, 128);
                        }
                        const Tensor<bfloat16_t, Position::L1> view_485 = l1_w1.slot[0][32768];
                        const GMTensor<bfloat16_t> view_486 =
                            w_down[(((fe64_p * (D_expert * 512)) + (col_off_2 * 512)) + n_base)];
                        gm_to_l1_nd2nz(view_485, view_486, 128, 256, 128, 512);
                        ev_hw2_ready.set();
                        const Tensor<bfloat16_t, Position::L1> slot_707 = l1_w1.slot[1];
                        ev_hw2_ready.wait();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_708 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_487 = l1_w1.slot[1];
                        l1_to_l0<false>(slot_708, view_487, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_709 = l0b.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_488 = l1_w1.slot[1][32768];
                        l1_to_l0<true>(slot_709, view_488, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_710 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_711 = l0b.slot[0];
                        mmad(l0c0, slot_710, slot_711, 128, 128, 128, false);
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_712 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_489 = l1_w1.slot[1][16384];
                        l1_to_l0<false>(slot_712, view_489, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0a_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_713 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_714 = l0b.slot[0];
                        mmad(l0c2, slot_713, slot_714, 128, 128, 128, false);
                        ev_l0b_valid.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_715 = l0b.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_490 = l1_w1.slot[1][49152];
                        l1_to_l0<true>(slot_715, view_490, 128, 512, 128, 128);
                        ev_hw2_valid.set();
                        ev_l0b_ready.set();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_716 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_717 = l0b.slot[1];
                        mmad(l0c1, slot_716, slot_717, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        const Tensor<bfloat16_t, Position::L0A> slot_718 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_719 = l0b.slot[1];
                        mmad(l0c3, slot_718, slot_719, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                    }
                    const int32_t j_last1 = n_exp_chunks + -1;
                    const Tensor<bfloat16_t, Position::L1> slot_720 = l1_w1.slot[1];
                    const int32_t col_off_3 = j_last1 * 128;
                    const int32_t h_row_4 = j_last1 * 256;
                    ev_hw2_valid.wait();
                    const bool cmp_159 = vm0_p < 128;
                    bool choice_13_state = false;
                    if (cmp_159) {
                        choice_13_state = true;
                    } else {
                        choice_13_state = vm1_p < 128;
                    }
                    const bool choice_13 = (bool)(choice_13_state);
                    if (choice_13) {
                        set_constant_to_l1(slot_720, (bfloat16_t)(0.0f), 4096);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<bfloat16_t, Position::L1> view_491 = l1_w1.slot[1];
                    const int32_t add_316 = h_row_base_r + h_row_4;
                    const GMTensor<bfloat16_t> view_492 = h_ws[(add_316 * 128)];
                    gm_to_l1_nd2nz(view_491, view_492, vm0_p, 128, 128, 128);
                    const bool cmp_161 = vm1_p > 0;
                    if (cmp_161) {
                        const Tensor<bfloat16_t, Position::L1> view_493 = l1_w1.slot[1][16384];
                        const GMTensor<bfloat16_t> view_494 = h_ws[((add_316 + 128) * 128)];
                        gm_to_l1_nd2nz(view_493, view_494, vm1_p, 128, 128, 128);
                    }
                    const Tensor<bfloat16_t, Position::L1> view_495 = l1_w1.slot[1][32768];
                    const GMTensor<bfloat16_t> view_496 =
                        w_down[(((fe64_p * (D_expert * 512)) + (col_off_3 * 512)) + n_base)];
                    gm_to_l1_nd2nz(view_495, view_496, 128, 256, 128, 512);
                    ev_hw2_ready.set();
                    const Tensor<bfloat16_t, Position::L1> slot_721 = l1_w1.slot[0];
                    ev_hw2_ready.wait();
                    ev_l0a_valid.wait();
                    const Tensor<bfloat16_t, Position::L0A> slot_722 = l0a.slot[0];
                    const Tensor<bfloat16_t, Position::L1> view_497 = l1_w1.slot[0];
                    l1_to_l0<false>(slot_722, view_497, 128, 512, 128, 128);
                    ev_l0a_ready.set();
                    ev_l0b_valid.wait();
                    const Tensor<bfloat16_t, Position::L0B> slot_723 = l0b.slot[0];
                    const Tensor<bfloat16_t, Position::L1> view_498 = l1_w1.slot[0][32768];
                    l1_to_l0<true>(slot_723, view_498, 128, 512, 128, 128);
                    ev_l0b_ready.set();
                    ev_l0a_ready.wait();
                    ev_l0b_ready.wait();
                    const bool cmp_162 = tail_is_first_j != 0;
                    if (cmp_162) {
                        const Tensor<bfloat16_t, Position::L0A> slot_724 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_725 = l0b.slot[0];
                        mmad(l0c0, slot_724, slot_725, 128, 128, 128, true);
                    } else {
                        const Tensor<bfloat16_t, Position::L0A> slot_726 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_727 = l0b.slot[0];
                        mmad(l0c0, slot_726, slot_727, 128, 128, 128, false);
                    }
                    ev_l0a_valid.wait();
                    const Tensor<bfloat16_t, Position::L0A> slot_728 = l0a.slot[1];
                    const Tensor<bfloat16_t, Position::L1> view_499 = l1_w1.slot[0][16384];
                    l1_to_l0<false>(slot_728, view_499, 128, 512, 128, 128);
                    ev_l0a_ready.set();
                    ev_l0a_ready.wait();
                    if (cmp_162) {
                        const Tensor<bfloat16_t, Position::L0A> slot_729 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_730 = l0b.slot[0];
                        mmad(l0c2, slot_729, slot_730, 128, 128, 128, true);
                    } else {
                        const Tensor<bfloat16_t, Position::L0A> slot_731 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_732 = l0b.slot[0];
                        mmad(l0c2, slot_731, slot_732, 128, 128, 128, false);
                    }
                    ev_l0b_valid.set();
                    ev_l0b_valid.wait();
                    const Tensor<bfloat16_t, Position::L0B> slot_733 = l0b.slot[1];
                    const Tensor<bfloat16_t, Position::L1> view_500 = l1_w1.slot[0][49152];
                    l1_to_l0<true>(slot_733, view_500, 128, 512, 128, 128);
                    ev_hw2_valid.set();
                    ev_l0b_ready.set();
                    ev_l0b_ready.wait();
                    if (cmp_162) {
                        const Tensor<bfloat16_t, Position::L0A> slot_734 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_735 = l0b.slot[1];
                        mmad(l0c1, slot_734, slot_735, 128, 128, 128, true);
                        ev_l0a_valid.set();
                        const Tensor<bfloat16_t, Position::L0A> slot_736 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_737 = l0b.slot[1];
                        mmad(l0c3, slot_736, slot_737, 128, 128, 128, true);
                    } else {
                        const Tensor<bfloat16_t, Position::L0A> slot_738 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_739 = l0b.slot[1];
                        mmad(l0c1, slot_738, slot_739, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        const Tensor<bfloat16_t, Position::L0A> slot_740 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_741 = l0b.slot[1];
                        mmad(l0c3, slot_740, slot_741, 128, 128, 128, false);
                    }
                    ev_l0a_valid.set();
                    ev_l0b_valid.set();
                    const Tensor<bfloat16_t, Position::L1> slot_742 = l1_w1.slot[1];
                    ev_hw2_ready.wait();
                    ev_l0a_valid.wait();
                    const Tensor<bfloat16_t, Position::L0A> slot_743 = l0a.slot[0];
                    const Tensor<bfloat16_t, Position::L1> view_501 = l1_w1.slot[1];
                    l1_to_l0<false>(slot_743, view_501, 128, 512, 128, 128);
                    ev_l0a_ready.set();
                    ev_l0b_valid.wait();
                    const Tensor<bfloat16_t, Position::L0B> slot_744 = l0b.slot[0];
                    const Tensor<bfloat16_t, Position::L1> view_502 = l1_w1.slot[1][32768];
                    l1_to_l0<true>(slot_744, view_502, 128, 512, 128, 128);
                    ev_l0b_ready.set();
                    ev_l0a_ready.wait();
                    ev_l0b_ready.wait();
                    const Tensor<bfloat16_t, Position::L0A> slot_745 = l0a.slot[0];
                    const Tensor<bfloat16_t, Position::L0B> slot_746 = l0b.slot[0];
                    mmad(l0c0, slot_745, slot_746, 128, 128, 128, false);
                    ev_c0_ready.set();
                    ev_c0_ready.wait();
                    const int64_t add_326 = m0_p64 + vm0_p;
                    const int32_t add_327 = n_base + 128;
                    const GMTensor<bfloat16_t> view_503 = sorted_output[((m0_p64 * 512) + n_base)];
                    l0c_to_gm_nz2nd(view_503, l0c0, vm0_p, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c0_valid.set();
                    ev_l0a_valid.wait();
                    const Tensor<bfloat16_t, Position::L0A> slot_747 = l0a.slot[1];
                    const Tensor<bfloat16_t, Position::L1> view_504 = l1_w1.slot[1][16384];
                    l1_to_l0<false>(slot_747, view_504, 128, 512, 128, 128);
                    ev_l0a_ready.set();
                    ev_l0a_ready.wait();
                    const Tensor<bfloat16_t, Position::L0A> slot_748 = l0a.slot[1];
                    const Tensor<bfloat16_t, Position::L0B> slot_749 = l0b.slot[0];
                    mmad(l0c2, slot_748, slot_749, 128, 128, 128, false);
                    ev_l0b_valid.set();
                    ev_c2_ready.set();
                    ev_c2_ready.wait();
                    if (cmp_161) {
                        const int64_t add_328 = m0_p64 + 128LL;
                        const GMTensor<bfloat16_t> view_505 = sorted_output[((add_328 * 512) + n_base)];
                        l0c_to_gm_nz2nd(
                            view_505, l0c2, vm1_p, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    }
                    ev_c2_valid.set();
                    ev_l0b_valid.wait();
                    const Tensor<bfloat16_t, Position::L0B> slot_750 = l0b.slot[1];
                    const Tensor<bfloat16_t, Position::L1> view_506 = l1_w1.slot[1][49152];
                    l1_to_l0<true>(slot_750, view_506, 128, 512, 128, 128);
                    ev_hw2_valid.set();
                    ev_l0b_ready.set();
                    ev_l0b_ready.wait();
                    const Tensor<bfloat16_t, Position::L0A> slot_751 = l0a.slot[0];
                    const Tensor<bfloat16_t, Position::L0B> slot_752 = l0b.slot[1];
                    mmad(l0c1, slot_751, slot_752, 128, 128, 128, false);
                    ev_l0a_valid.set();
                    ev_c1_ready.set();
                    ev_c1_ready.wait();
                    const GMTensor<bfloat16_t> view_507 = sorted_output[((m0_p64 * 512) + add_327)];
                    l0c_to_gm_nz2nd(view_507, l0c1, vm0_p, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c1_valid.set();
                    const Tensor<bfloat16_t, Position::L0A> slot_753 = l0a.slot[1];
                    const Tensor<bfloat16_t, Position::L0B> slot_754 = l0b.slot[1];
                    mmad(l0c3, slot_753, slot_754, 128, 128, 128, false);
                    ev_l0a_valid.set();
                    ev_l0b_valid.set();
                    ev_c3_ready.set();
                    ev_c3_ready.wait();
                    if (cmp_161) {
                        const int64_t add_335 = m0_p64 + 128LL;
                        const GMTensor<bfloat16_t> view_508 = sorted_output[((add_335 * 512) + add_327)];
                        l0c_to_gm_nz2nd(
                            view_508, l0c3, vm1_p, 128, 512, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    }
                    ev_c3_valid.set();
                }
                ev_w0_valid.set();
                ev_w1_valid.set();
                CUBE_READY<PIPE_MTE2>(2);
                CUBE_READY<PIPE_FIX>(3);
            }
            ev_x0_valid.wait();
            if (step < n_my_tiles) {
                const int32_t tid_nx = gid + (step * G);
                const int32_t vm_nx = tile_sched.load((tid_nx * 4) + 3);
                const int32_t vm0_nx = Min(128, vm_nx);
                const int32_t vm1_nx = Max(0, vm_nx - 128);
                const int32_t x_row_base_nx = ((gid * 2) + (step & 1)) * 256;
                WAIT_VEC<PIPE_S>(0);
                if (vm0_nx < 128) {
                    const Tensor<bfloat16_t, Position::L1> slot_755 = l1_x.slot[0];
                    set_constant_to_l1(slot_755, (bfloat16_t)(0.0f), 4096);
                    PipeBarrier<PIPE_MTE2>();
                }
                const Tensor<bfloat16_t, Position::L1> slot_756 = l1_x.slot[0];
                const GMTensor<bfloat16_t> view_509 = x_ws[(x_row_base_nx * 512)];
                gm_to_l1_nd2nz(slot_756, view_509, vm0_nx, 512, 128, 512);
                if (vm1_nx > 0) {
                    if (vm1_nx < 128) {
                        const Tensor<bfloat16_t, Position::L1> slot_757 = l1_x.slot[1];
                        set_constant_to_l1(slot_757, (bfloat16_t)(0.0f), 4096);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<bfloat16_t, Position::L1> slot_758 = l1_x.slot[1];
                    const GMTensor<bfloat16_t> view_510 = x_ws[((x_row_base_nx + 128) * 512)];
                    gm_to_l1_nd2nz(slot_758, view_510, vm1_nx, 512, 128, 512);
                }
                CUBE_READY<PIPE_MTE2>(0);
            }
            ev_x0_ready.set();
            gu_beat_6_state = gu_beat_5;
            max_marked_head_3_state = max_marked_head_2;
        }
        ev_x0_ready.wait();
        ev_x0_valid.set();
    }
    if (my_sh_tiles > 0) {
        PipeBarrier<PIPE_ALL>();
        const int32_t n_sh_k256 = n_sh_chunks / 2;
        const bool cmp_173 = has_mod != 0;
        int32_t n_down_k256_state = 0;
        if (cmp_173) {
            n_down_k256_state = n_sh_k256 * 2;
        } else {
            n_down_k256_state = n_sh_k256;
        }
        const int32_t n_down_k256 = (int32_t)(n_down_k256_state);
        const int32_t n_down_pairs = n_down_k256 / 2;
        const bool cmp_174 = n_down_pairs == 1;
        int32_t tail_is_first_kb2_state = 0;
        if (cmp_174) {
            tail_is_first_kb2_state = 1;
        } else {
            tail_is_first_kb2_state = 0;
        }
        const int32_t tail_is_first_kb2 = (int32_t)(tail_is_first_kb2_state);
        set_fixpipe_spr<float, float>(true, false, 0.0f, 0, false, false);
        for (int32_t w_sh_2 = 0; w_sh_2 < n_sh_waves; w_sh_2 += 1) {
            const int32_t m0_idx_2 = w_sh_2 * 2;
            const int32_t m1_idx_2 = m0_idx_2 + 1;
            const int32_t rgid_9 = (G - 1) - gid;
            const int32_t sh_tid_8 = rgid_9 + (m0_idx_2 * G);
            const bool cmp_175 = sh_tid_8 < t0_sh;
            int32_t mod_id_53_state = 0;
            int32_t row_start_53_state = 0;
            int32_t vm_54_state = 0;
            if (cmp_175) {
                const int32_t row_start_49 = sh_tid_8 * 128;
                const int32_t vm_50 = Min(128, M0 - row_start_49);
                mod_id_53_state = 0;
                row_start_53_state = row_start_49;
                vm_54_state = vm_50;
            } else {
                const bool cmp_176 = sh_tid_8 < (t0_sh + t1_sh);
                int32_t mod_id_52_state = 0;
                int32_t row_start_52_state = 0;
                int32_t vm_53_state = 0;
                if (cmp_176) {
                    const int32_t local_t_16 = sh_tid_8 - t0_sh;
                    const int32_t row_start_50 = M0 + (local_t_16 * 128);
                    const int32_t vm_51 = Min(128, (M0 + M1) - row_start_50);
                    mod_id_52_state = 1;
                    row_start_52_state = row_start_50;
                    vm_53_state = vm_51;
                } else {
                    const int32_t local_t_17 = (sh_tid_8 - t0_sh) - t1_sh;
                    const int32_t add_350 = M0 + M1;
                    const int32_t row_start_51 = add_350 + (local_t_17 * 128);
                    const int32_t vm_52 = Min(128, (add_350 + M2) - row_start_51);
                    mod_id_52_state = 2;
                    row_start_52_state = row_start_51;
                    vm_53_state = vm_52;
                }
                const int32_t mod_id_52 = (int32_t)(mod_id_52_state);
                const int32_t row_start_52 = (int32_t)(row_start_52_state);
                const int32_t vm_53 = (int32_t)(vm_53_state);
                mod_id_53_state = mod_id_52;
                row_start_53_state = row_start_52;
                vm_54_state = vm_53;
            }
            const int32_t mod_id_53 = (int32_t)(mod_id_53_state);
            const int32_t row_start_53 = (int32_t)(row_start_53_state);
            const int32_t vm_54 = (int32_t)(vm_54_state);
            const bool cmp_177 = m1_idx_2 < my_sh_tiles;
            int32_t can_pair_17_state = 0;
            int32_t row_start1_3_state = 0;
            int32_t vm_sh1_5_state = 0;
            if (cmp_177) {
                const int32_t sh_tid_9 = rgid_9 + (m1_idx_2 * G);
                const bool cmp_178 = sh_tid_9 < t0_sh;
                int32_t mod_id_59_state = 0;
                int32_t row_start_59_state = 0;
                int32_t vm_60_state = 0;
                if (cmp_178) {
                    const int32_t row_start_55 = sh_tid_9 * 128;
                    const int32_t vm_56 = Min(128, M0 - row_start_55);
                    mod_id_59_state = 0;
                    row_start_59_state = row_start_55;
                    vm_60_state = vm_56;
                } else {
                    const bool cmp_179 = sh_tid_9 < (t0_sh + t1_sh);
                    int32_t mod_id_58_state = 0;
                    int32_t row_start_58_state = 0;
                    int32_t vm_59_state = 0;
                    if (cmp_179) {
                        const int32_t local_t_18 = sh_tid_9 - t0_sh;
                        const int32_t row_start_56 = M0 + (local_t_18 * 128);
                        const int32_t vm_57 = Min(128, (M0 + M1) - row_start_56);
                        mod_id_58_state = 1;
                        row_start_58_state = row_start_56;
                        vm_59_state = vm_57;
                    } else {
                        const int32_t local_t_19 = (sh_tid_9 - t0_sh) - t1_sh;
                        const int32_t add_355 = M0 + M1;
                        const int32_t row_start_57 = add_355 + (local_t_19 * 128);
                        const int32_t vm_58 = Min(128, (add_355 + M2) - row_start_57);
                        mod_id_58_state = 2;
                        row_start_58_state = row_start_57;
                        vm_59_state = vm_58;
                    }
                    const int32_t mod_id_58 = (int32_t)(mod_id_58_state);
                    const int32_t row_start_58 = (int32_t)(row_start_58_state);
                    const int32_t vm_59 = (int32_t)(vm_59_state);
                    mod_id_59_state = mod_id_58;
                    row_start_59_state = row_start_58;
                    vm_60_state = vm_59;
                }
                const int32_t mod_id_59 = (int32_t)(mod_id_59_state);
                const int32_t row_start_59 = (int32_t)(row_start_59_state);
                const int32_t vm_60 = (int32_t)(vm_60_state);
                const bool cmp_180 = has_mod == 0;
                int32_t can_pair_16_state = 0;
                if (cmp_180) {
                    can_pair_16_state = 1;
                } else {
                    const bool cmp_181 = mod_id_53 == mod_id_59;
                    int32_t can_pair_15_state = 0;
                    if (cmp_181) {
                        can_pair_15_state = 1;
                    } else {
                        can_pair_15_state = 0;
                    }
                    can_pair_16_state = (int32_t)(can_pair_15_state);
                }
                can_pair_17_state = (int32_t)(can_pair_16_state);
                row_start1_3_state = row_start_59;
                vm_sh1_5_state = vm_60;
            } else {
                can_pair_17_state = 0;
                row_start1_3_state = 0;
                vm_sh1_5_state = 0;
            }
            const int32_t can_pair_17 = (int32_t)(can_pair_17_state);
            const int32_t row_start1_3 = (int32_t)(row_start1_3_state);
            const int32_t vm_sh1_5 = (int32_t)(vm_sh1_5_state);
            if (can_pair_17 != 0) {
                const int32_t mul_106 = gid * M_max;
                const int32_t ws_base0_1 = (mul_106 + m0_idx_2) * n_sh_stripes;
                const int32_t ws_base1_1 = (mul_106 + m1_idx_2) * n_sh_stripes;
                const int64_t r0_64_12 = (int64_t)(row_start_53);
                const int64_t r1_64_6 = (int64_t)(row_start1_3);
                for (int32_t np_idx = 0; np_idx < sh_k_blocks; np_idx += 1) {
                    const int32_t col0 = np_idx * 256;
                    const int32_t col1 = col0 + 128;
                    const Tensor<bfloat16_t, Position::L1> slot_759 = l1_x.slot[0];
                    const Tensor<bfloat16_t, Position::L1> slot_760 = l1_w1.slot[0];
                    ev_x0_valid.wait();
                    const bool cmp_183 = vm_54 < 128;
                    bool choice_14_state = false;
                    if (cmp_183) {
                        choice_14_state = true;
                    } else {
                        choice_14_state = vm_sh1_5 < 128;
                    }
                    const bool choice_14 = (bool)(choice_14_state);
                    if (choice_14) {
                        set_constant_to_l1(slot_759, (bfloat16_t)(0.0f), 4096);
                        PipeBarrier<PIPE_MTE2>();
                    }
                    const Tensor<bfloat16_t, Position::L1> view_513 = l1_x.slot[0];
                    const GMTensor<bfloat16_t> view_514 = sh_ws[(ws_base0_1 * 16384)];
                    gm_to_l1_nd2nz(view_513, view_514, vm_54, 128, 128, 128);
                    const Tensor<bfloat16_t, Position::L1> view_515 = l1_x.slot[0][16384];
                    const GMTensor<bfloat16_t> view_516 = sh_ws[((ws_base0_1 + 1) * 16384)];
                    gm_to_l1_nd2nz(view_515, view_516, vm_54, 128, 128, 128);
                    const Tensor<bfloat16_t, Position::L1> view_517 = l1_x.slot[0][32768];
                    const GMTensor<bfloat16_t> view_518 = sh_ws[(ws_base1_1 * 16384)];
                    gm_to_l1_nd2nz(view_517, view_518, vm_sh1_5, 128, 128, 128);
                    const Tensor<bfloat16_t, Position::L1> view_519 = l1_x.slot[0][49152];
                    const GMTensor<bfloat16_t> view_520 = sh_ws[((ws_base1_1 + 1) * 16384)];
                    gm_to_l1_nd2nz(view_519, view_520, vm_sh1_5, 128, 128, 128);
                    ev_x0_ready.set();
                    ev_w0_valid.wait();
                    const Tensor<bfloat16_t, Position::L1> view_521 = l1_w1.slot[0];
                    const bool cmp_185 = 0 < n_sh_k256;
                    if (cmp_185) {
                        const GMTensor<bfloat16_t> view_522 = w_sh_fc2[(col0 * D_inter_sh)];
                        gm_to_l1_nd2nz(view_521, view_522, 128, 256, 128, D_inter_sh);
                    } else {
                        const int32_t k_off = n_sh_k256 * -256;
                        const GMTensor<bfloat16_t> view_523 =
                            w_mod_fc2[(((mod_id_53 * (D_hidden_sh * D_inter_sh)) + (col0 * D_inter_sh)) + k_off)];
                        gm_to_l1_nd2nz(view_521, view_523, 128, 256, 128, D_inter_sh);
                    }
                    const Tensor<bfloat16_t, Position::L1> view_524 = l1_w1.slot[0][32768];
                    if (cmp_185) {
                        const GMTensor<bfloat16_t> view_525 = w_sh_fc2[(col1 * D_inter_sh)];
                        gm_to_l1_nd2nz(view_524, view_525, 128, 256, 128, D_inter_sh);
                    } else {
                        const int32_t k_off_1 = n_sh_k256 * -256;
                        const GMTensor<bfloat16_t> view_526 =
                            w_mod_fc2[(((mod_id_53 * (D_hidden_sh * D_inter_sh)) + (col1 * D_inter_sh)) + k_off_1)];
                        gm_to_l1_nd2nz(view_524, view_526, 128, 256, 128, D_inter_sh);
                    }
                    ev_w0_ready.set();
                    ev_c0_valid.wait();
                    ev_c1_valid.wait();
                    ev_c2_valid.wait();
                    ev_c3_valid.wait();
                    if (n_down_k256 == 1) {
                        const Tensor<bfloat16_t, Position::L1> slot_761 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_762 = l1_w1.slot[0];
                        ev_w0_ready.wait();
                        ev_x0_ready.wait();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_763 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_527 = l1_x.slot[0];
                        l1_to_l0<false>(slot_763, view_527, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_764 = l0b.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_528 = l1_w1.slot[0];
                        l1_to_l0<false>(slot_764, view_528, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_765 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_766 = l0b.slot[0];
                        mmad(l0c0, slot_765, slot_766, 128, 128, 128, true);
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_767 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_529 = l1_x.slot[0][32768];
                        l1_to_l0<false>(slot_767, view_529, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0a_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_768 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_769 = l0b.slot[0];
                        mmad(l0c2, slot_768, slot_769, 128, 128, 128, true);
                        ev_l0b_valid.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_770 = l0b.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_530 = l1_w1.slot[0][32768];
                        l1_to_l0<false>(slot_770, view_530, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_771 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_772 = l0b.slot[1];
                        mmad(l0c1, slot_771, slot_772, 128, 128, 128, true);
                        ev_l0a_valid.set();
                        const Tensor<bfloat16_t, Position::L0A> slot_773 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_774 = l0b.slot[1];
                        mmad(l0c3, slot_773, slot_774, 128, 128, 128, true);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_775 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_531 = l1_x.slot[0][16384];
                        l1_to_l0<false>(slot_775, view_531, 128, 512, 128, 128);
                        ev_l0a_ready.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_776 = l0b.slot[0];
                        const Tensor<bfloat16_t, Position::L1> view_532 = l1_w1.slot[0][16384];
                        l1_to_l0<false>(slot_776, view_532, 128, 512, 128, 128);
                        ev_l0b_ready.set();
                        ev_l0a_ready.wait();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_777 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_778 = l0b.slot[0];
                        mmad(l0c0, slot_777, slot_778, 128, 128, 128, false);
                        ev_l0a_valid.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_779 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_533 = l1_x.slot[0][49152];
                        l1_to_l0<false>(slot_779, view_533, 128, 512, 128, 128);
                        ev_x0_valid.set();
                        ev_l0a_ready.set();
                        ev_l0a_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_780 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_781 = l0b.slot[0];
                        mmad(l0c2, slot_780, slot_781, 128, 128, 128, false);
                        ev_l0b_valid.set();
                        ev_l0b_valid.wait();
                        const Tensor<bfloat16_t, Position::L0B> slot_782 = l0b.slot[1];
                        const Tensor<bfloat16_t, Position::L1> view_534 = l1_w1.slot[0][49152];
                        l1_to_l0<false>(slot_782, view_534, 128, 512, 128, 128);
                        ev_w0_valid.set();
                        ev_l0b_ready.set();
                        ev_l0b_ready.wait();
                        const Tensor<bfloat16_t, Position::L0A> slot_783 = l0a.slot[0];
                        const Tensor<bfloat16_t, Position::L0B> slot_784 = l0b.slot[1];
                        mmad(l0c1, slot_783, slot_784, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        const Tensor<bfloat16_t, Position::L0A> slot_785 = l0a.slot[1];
                        const Tensor<bfloat16_t, Position::L0B> slot_786 = l0b.slot[1];
                        mmad(l0c3, slot_785, slot_786, 128, 128, 128, false);
                        ev_l0a_valid.set();
                        ev_l0b_valid.set();
                    } else {
                        if ((n_down_k256 & 1) == 0) {
                            const int32_t sub_313 = n_down_pairs + -1;
                            for (int32_t kb_pair_4 = 0; kb_pair_4 < sub_313; kb_pair_4 += 1) {
                                const int32_t mul_108 = kb_pair_4 * 2;
                                const int32_t kb1 = mul_108 + 1;
                                const int32_t kb2 = mul_108 + 2;
                                const bool cmp_189 = kb_pair_4 == 0;
                                int32_t is_first_kb_4_state = 0;
                                if (cmp_189) {
                                    is_first_kb_4_state = 1;
                                } else {
                                    is_first_kb_4_state = 0;
                                }
                                const int32_t is_first_kb_4 = (int32_t)(is_first_kb_4_state);
                                const Tensor<bfloat16_t, Position::L1> slot_787 = l1_x.slot[1];
                                const Tensor<bfloat16_t, Position::L1> slot_788 = l1_w1.slot[1];
                                const int32_t k2_4 = kb1 * 2;
                                ev_x1_valid.wait();
                                const bool cmp_190 = vm_54 < 128;
                                bool choice_15_state = false;
                                if (cmp_190) {
                                    choice_15_state = true;
                                } else {
                                    choice_15_state = vm_sh1_5 < 128;
                                }
                                const bool choice_15 = (bool)(choice_15_state);
                                if (choice_15) {
                                    set_constant_to_l1(slot_787, (bfloat16_t)(0.0f), 4096);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<bfloat16_t, Position::L1> view_535 = l1_x.slot[1];
                                const int32_t add_372 = ws_base0_1 + k2_4;
                                const GMTensor<bfloat16_t> view_536 = sh_ws[(add_372 * 16384)];
                                gm_to_l1_nd2nz(view_535, view_536, vm_54, 128, 128, 128);
                                const Tensor<bfloat16_t, Position::L1> view_537 = l1_x.slot[1][16384];
                                const GMTensor<bfloat16_t> view_538 = sh_ws[((add_372 + 1) * 16384)];
                                gm_to_l1_nd2nz(view_537, view_538, vm_54, 128, 128, 128);
                                const Tensor<bfloat16_t, Position::L1> view_539 = l1_x.slot[1][32768];
                                const int32_t add_375 = ws_base1_1 + k2_4;
                                const GMTensor<bfloat16_t> view_540 = sh_ws[(add_375 * 16384)];
                                gm_to_l1_nd2nz(view_539, view_540, vm_sh1_5, 128, 128, 128);
                                const Tensor<bfloat16_t, Position::L1> view_541 = l1_x.slot[1][49152];
                                const GMTensor<bfloat16_t> view_542 = sh_ws[((add_375 + 1) * 16384)];
                                gm_to_l1_nd2nz(view_541, view_542, vm_sh1_5, 128, 128, 128);
                                ev_x1_ready.set();
                                ev_w1_valid.wait();
                                const Tensor<bfloat16_t, Position::L1> view_543 = l1_w1.slot[1];
                                const bool cmp_192 = kb1 < n_sh_k256;
                                if (cmp_192) {
                                    const int32_t k_off_2 = kb1 * 256;
                                    const GMTensor<bfloat16_t> view_544 = w_sh_fc2[((col0 * D_inter_sh) + k_off_2)];
                                    gm_to_l1_nd2nz(view_543, view_544, 128, 256, 128, D_inter_sh);
                                } else {
                                    const int32_t k_off_3 = (kb1 - n_sh_k256) * 256;
                                    const GMTensor<bfloat16_t> view_545 = w_mod_fc2[(
                                        ((mod_id_53 * (D_hidden_sh * D_inter_sh)) + (col0 * D_inter_sh)) + k_off_3)];
                                    gm_to_l1_nd2nz(view_543, view_545, 128, 256, 128, D_inter_sh);
                                }
                                const Tensor<bfloat16_t, Position::L1> view_546 = l1_w1.slot[1][32768];
                                if (cmp_192) {
                                    const int32_t k_off_4 = kb1 * 256;
                                    const GMTensor<bfloat16_t> view_547 = w_sh_fc2[((col1 * D_inter_sh) + k_off_4)];
                                    gm_to_l1_nd2nz(view_546, view_547, 128, 256, 128, D_inter_sh);
                                } else {
                                    const int32_t k_off_5 = (kb1 - n_sh_k256) * 256;
                                    const GMTensor<bfloat16_t> view_548 = w_mod_fc2[(
                                        ((mod_id_53 * (D_hidden_sh * D_inter_sh)) + (col1 * D_inter_sh)) + k_off_5)];
                                    gm_to_l1_nd2nz(view_546, view_548, 128, 256, 128, D_inter_sh);
                                }
                                ev_w1_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_789 = l1_x.slot[0];
                                const Tensor<bfloat16_t, Position::L1> slot_790 = l1_w1.slot[0];
                                ev_w0_ready.wait();
                                ev_x0_ready.wait();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_791 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_549 = l1_x.slot[0];
                                l1_to_l0<false>(slot_791, view_549, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_792 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_550 = l1_w1.slot[0];
                                l1_to_l0<false>(slot_792, view_550, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const bool cmp_194 = is_first_kb_4 != 0;
                                if (cmp_194) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_793 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_794 = l0b.slot[0];
                                    mmad(l0c0, slot_793, slot_794, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_795 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_796 = l0b.slot[0];
                                    mmad(l0c0, slot_795, slot_796, 128, 128, 128, false);
                                }
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_797 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_551 = l1_x.slot[0][32768];
                                l1_to_l0<false>(slot_797, view_551, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                if (cmp_194) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_798 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_799 = l0b.slot[0];
                                    mmad(l0c2, slot_798, slot_799, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_800 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_801 = l0b.slot[0];
                                    mmad(l0c2, slot_800, slot_801, 128, 128, 128, false);
                                }
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_802 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_552 = l1_w1.slot[0][32768];
                                l1_to_l0<false>(slot_802, view_552, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                if (cmp_194) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_803 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_804 = l0b.slot[1];
                                    mmad(l0c1, slot_803, slot_804, 128, 128, 128, true);
                                    ev_l0a_valid.set();
                                    const Tensor<bfloat16_t, Position::L0A> slot_805 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_806 = l0b.slot[1];
                                    mmad(l0c3, slot_805, slot_806, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_807 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_808 = l0b.slot[1];
                                    mmad(l0c1, slot_807, slot_808, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    const Tensor<bfloat16_t, Position::L0A> slot_809 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_810 = l0b.slot[1];
                                    mmad(l0c3, slot_809, slot_810, 128, 128, 128, false);
                                }
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_811 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_553 = l1_x.slot[0][16384];
                                l1_to_l0<false>(slot_811, view_553, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_812 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_554 = l1_w1.slot[0][16384];
                                l1_to_l0<false>(slot_812, view_554, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_813 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_814 = l0b.slot[0];
                                mmad(l0c0, slot_813, slot_814, 128, 128, 128, false);
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_815 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_555 = l1_x.slot[0][49152];
                                l1_to_l0<false>(slot_815, view_555, 128, 512, 128, 128);
                                ev_x0_valid.set();
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_816 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_817 = l0b.slot[0];
                                mmad(l0c2, slot_816, slot_817, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_818 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_556 = l1_w1.slot[0][49152];
                                l1_to_l0<false>(slot_818, view_556, 128, 512, 128, 128);
                                ev_w0_valid.set();
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_819 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_820 = l0b.slot[1];
                                mmad(l0c1, slot_819, slot_820, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_821 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_822 = l0b.slot[1];
                                mmad(l0c3, slot_821, slot_822, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                const Tensor<bfloat16_t, Position::L1> slot_823 = l1_x.slot[0];
                                const Tensor<bfloat16_t, Position::L1> slot_824 = l1_w1.slot[0];
                                const int32_t k2_5 = kb2 * 2;
                                ev_x0_valid.wait();
                                bool choice_16_state = false;
                                if (cmp_190) {
                                    choice_16_state = true;
                                } else {
                                    choice_16_state = vm_sh1_5 < 128;
                                }
                                const bool choice_16 = (bool)(choice_16_state);
                                if (choice_16) {
                                    set_constant_to_l1(slot_823, (bfloat16_t)(0.0f), 4096);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<bfloat16_t, Position::L1> view_557 = l1_x.slot[0];
                                const int32_t add_386 = ws_base0_1 + k2_5;
                                const GMTensor<bfloat16_t> view_558 = sh_ws[(add_386 * 16384)];
                                gm_to_l1_nd2nz(view_557, view_558, vm_54, 128, 128, 128);
                                const Tensor<bfloat16_t, Position::L1> view_559 = l1_x.slot[0][16384];
                                const GMTensor<bfloat16_t> view_560 = sh_ws[((add_386 + 1) * 16384)];
                                gm_to_l1_nd2nz(view_559, view_560, vm_54, 128, 128, 128);
                                const Tensor<bfloat16_t, Position::L1> view_561 = l1_x.slot[0][32768];
                                const int32_t add_389 = ws_base1_1 + k2_5;
                                const GMTensor<bfloat16_t> view_562 = sh_ws[(add_389 * 16384)];
                                gm_to_l1_nd2nz(view_561, view_562, vm_sh1_5, 128, 128, 128);
                                const Tensor<bfloat16_t, Position::L1> view_563 = l1_x.slot[0][49152];
                                const GMTensor<bfloat16_t> view_564 = sh_ws[((add_389 + 1) * 16384)];
                                gm_to_l1_nd2nz(view_563, view_564, vm_sh1_5, 128, 128, 128);
                                ev_x0_ready.set();
                                ev_w0_valid.wait();
                                const Tensor<bfloat16_t, Position::L1> view_565 = l1_w1.slot[0];
                                const bool cmp_199 = kb2 < n_sh_k256;
                                if (cmp_199) {
                                    const int32_t k_off_6 = kb2 * 256;
                                    const GMTensor<bfloat16_t> view_566 = w_sh_fc2[((col0 * D_inter_sh) + k_off_6)];
                                    gm_to_l1_nd2nz(view_565, view_566, 128, 256, 128, D_inter_sh);
                                } else {
                                    const int32_t k_off_7 = (kb2 - n_sh_k256) * 256;
                                    const GMTensor<bfloat16_t> view_567 = w_mod_fc2[(
                                        ((mod_id_53 * (D_hidden_sh * D_inter_sh)) + (col0 * D_inter_sh)) + k_off_7)];
                                    gm_to_l1_nd2nz(view_565, view_567, 128, 256, 128, D_inter_sh);
                                }
                                const Tensor<bfloat16_t, Position::L1> view_568 = l1_w1.slot[0][32768];
                                if (cmp_199) {
                                    const int32_t k_off_8 = kb2 * 256;
                                    const GMTensor<bfloat16_t> view_569 = w_sh_fc2[((col1 * D_inter_sh) + k_off_8)];
                                    gm_to_l1_nd2nz(view_568, view_569, 128, 256, 128, D_inter_sh);
                                } else {
                                    const int32_t k_off_9 = (kb2 - n_sh_k256) * 256;
                                    const GMTensor<bfloat16_t> view_570 = w_mod_fc2[(
                                        ((mod_id_53 * (D_hidden_sh * D_inter_sh)) + (col1 * D_inter_sh)) + k_off_9)];
                                    gm_to_l1_nd2nz(view_568, view_570, 128, 256, 128, D_inter_sh);
                                }
                                ev_w0_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_825 = l1_x.slot[1];
                                const Tensor<bfloat16_t, Position::L1> slot_826 = l1_w1.slot[1];
                                ev_w1_ready.wait();
                                ev_x1_ready.wait();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_827 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_571 = l1_x.slot[1];
                                l1_to_l0<false>(slot_827, view_571, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_828 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_572 = l1_w1.slot[1];
                                l1_to_l0<false>(slot_828, view_572, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_829 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_830 = l0b.slot[0];
                                mmad(l0c0, slot_829, slot_830, 128, 128, 128, false);
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_831 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_573 = l1_x.slot[1][32768];
                                l1_to_l0<false>(slot_831, view_573, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_832 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_833 = l0b.slot[0];
                                mmad(l0c2, slot_832, slot_833, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_834 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_574 = l1_w1.slot[1][32768];
                                l1_to_l0<false>(slot_834, view_574, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_835 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_836 = l0b.slot[1];
                                mmad(l0c1, slot_835, slot_836, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_837 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_838 = l0b.slot[1];
                                mmad(l0c3, slot_837, slot_838, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_839 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_575 = l1_x.slot[1][16384];
                                l1_to_l0<false>(slot_839, view_575, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_840 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_576 = l1_w1.slot[1][16384];
                                l1_to_l0<false>(slot_840, view_576, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_841 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_842 = l0b.slot[0];
                                mmad(l0c0, slot_841, slot_842, 128, 128, 128, false);
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_843 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_577 = l1_x.slot[1][49152];
                                l1_to_l0<false>(slot_843, view_577, 128, 512, 128, 128);
                                ev_x1_valid.set();
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_844 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_845 = l0b.slot[0];
                                mmad(l0c2, slot_844, slot_845, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_846 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_578 = l1_w1.slot[1][49152];
                                l1_to_l0<false>(slot_846, view_578, 128, 512, 128, 128);
                                ev_w1_valid.set();
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_847 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_848 = l0b.slot[1];
                                mmad(l0c1, slot_847, slot_848, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_849 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_850 = l0b.slot[1];
                                mmad(l0c3, slot_849, slot_850, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                            }
                            const int32_t kb_last1 = n_down_k256 + -1;
                            const Tensor<bfloat16_t, Position::L1> slot_851 = l1_x.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_852 = l1_w1.slot[1];
                            const int32_t k2_6 = kb_last1 * 2;
                            ev_x1_valid.wait();
                            const bool cmp_201 = vm_54 < 128;
                            bool choice_17_state = false;
                            if (cmp_201) {
                                choice_17_state = true;
                            } else {
                                choice_17_state = vm_sh1_5 < 128;
                            }
                            const bool choice_17 = (bool)(choice_17_state);
                            if (choice_17) {
                                set_constant_to_l1(slot_851, (bfloat16_t)(0.0f), 4096);
                                PipeBarrier<PIPE_MTE2>();
                            }
                            const Tensor<bfloat16_t, Position::L1> view_579 = l1_x.slot[1];
                            const int32_t add_400 = ws_base0_1 + k2_6;
                            const GMTensor<bfloat16_t> view_580 = sh_ws[(add_400 * 16384)];
                            gm_to_l1_nd2nz(view_579, view_580, vm_54, 128, 128, 128);
                            const Tensor<bfloat16_t, Position::L1> view_581 = l1_x.slot[1][16384];
                            const GMTensor<bfloat16_t> view_582 = sh_ws[((add_400 + 1) * 16384)];
                            gm_to_l1_nd2nz(view_581, view_582, vm_54, 128, 128, 128);
                            const Tensor<bfloat16_t, Position::L1> view_583 = l1_x.slot[1][32768];
                            const int32_t add_403 = ws_base1_1 + k2_6;
                            const GMTensor<bfloat16_t> view_584 = sh_ws[(add_403 * 16384)];
                            gm_to_l1_nd2nz(view_583, view_584, vm_sh1_5, 128, 128, 128);
                            const Tensor<bfloat16_t, Position::L1> view_585 = l1_x.slot[1][49152];
                            const GMTensor<bfloat16_t> view_586 = sh_ws[((add_403 + 1) * 16384)];
                            gm_to_l1_nd2nz(view_585, view_586, vm_sh1_5, 128, 128, 128);
                            ev_x1_ready.set();
                            ev_w1_valid.wait();
                            const Tensor<bfloat16_t, Position::L1> view_587 = l1_w1.slot[1];
                            const bool cmp_203 = kb_last1 < n_sh_k256;
                            if (cmp_203) {
                                const int32_t k_off_10 = kb_last1 * 256;
                                const GMTensor<bfloat16_t> view_588 = w_sh_fc2[((col0 * D_inter_sh) + k_off_10)];
                                gm_to_l1_nd2nz(view_587, view_588, 128, 256, 128, D_inter_sh);
                            } else {
                                const int32_t k_off_11 = (kb_last1 - n_sh_k256) * 256;
                                const GMTensor<bfloat16_t> view_589 = w_mod_fc2[(
                                    ((mod_id_53 * (D_hidden_sh * D_inter_sh)) + (col0 * D_inter_sh)) + k_off_11)];
                                gm_to_l1_nd2nz(view_587, view_589, 128, 256, 128, D_inter_sh);
                            }
                            const Tensor<bfloat16_t, Position::L1> view_590 = l1_w1.slot[1][32768];
                            if (cmp_203) {
                                const int32_t k_off_12 = kb_last1 * 256;
                                const GMTensor<bfloat16_t> view_591 = w_sh_fc2[((col1 * D_inter_sh) + k_off_12)];
                                gm_to_l1_nd2nz(view_590, view_591, 128, 256, 128, D_inter_sh);
                            } else {
                                const int32_t k_off_13 = (kb_last1 - n_sh_k256) * 256;
                                const GMTensor<bfloat16_t> view_592 = w_mod_fc2[(
                                    ((mod_id_53 * (D_hidden_sh * D_inter_sh)) + (col1 * D_inter_sh)) + k_off_13)];
                                gm_to_l1_nd2nz(view_590, view_592, 128, 256, 128, D_inter_sh);
                            }
                            ev_w1_ready.set();
                            const Tensor<bfloat16_t, Position::L1> slot_853 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_854 = l1_w1.slot[0];
                            ev_w0_ready.wait();
                            ev_x0_ready.wait();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_855 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_593 = l1_x.slot[0];
                            l1_to_l0<false>(slot_855, view_593, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_856 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_594 = l1_w1.slot[0];
                            l1_to_l0<false>(slot_856, view_594, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const bool cmp_205 = tail_is_first_kb2 != 0;
                            if (cmp_205) {
                                const Tensor<bfloat16_t, Position::L0A> slot_857 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_858 = l0b.slot[0];
                                mmad(l0c0, slot_857, slot_858, 128, 128, 128, true);
                            } else {
                                const Tensor<bfloat16_t, Position::L0A> slot_859 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_860 = l0b.slot[0];
                                mmad(l0c0, slot_859, slot_860, 128, 128, 128, false);
                            }
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_861 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_595 = l1_x.slot[0][32768];
                            l1_to_l0<false>(slot_861, view_595, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            if (cmp_205) {
                                const Tensor<bfloat16_t, Position::L0A> slot_862 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_863 = l0b.slot[0];
                                mmad(l0c2, slot_862, slot_863, 128, 128, 128, true);
                            } else {
                                const Tensor<bfloat16_t, Position::L0A> slot_864 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_865 = l0b.slot[0];
                                mmad(l0c2, slot_864, slot_865, 128, 128, 128, false);
                            }
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_866 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_596 = l1_w1.slot[0][32768];
                            l1_to_l0<false>(slot_866, view_596, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            if (cmp_205) {
                                const Tensor<bfloat16_t, Position::L0A> slot_867 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_868 = l0b.slot[1];
                                mmad(l0c1, slot_867, slot_868, 128, 128, 128, true);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_869 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_870 = l0b.slot[1];
                                mmad(l0c3, slot_869, slot_870, 128, 128, 128, true);
                            } else {
                                const Tensor<bfloat16_t, Position::L0A> slot_871 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_872 = l0b.slot[1];
                                mmad(l0c1, slot_871, slot_872, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_873 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_874 = l0b.slot[1];
                                mmad(l0c3, slot_873, slot_874, 128, 128, 128, false);
                            }
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_875 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_597 = l1_x.slot[0][16384];
                            l1_to_l0<false>(slot_875, view_597, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_876 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_598 = l1_w1.slot[0][16384];
                            l1_to_l0<false>(slot_876, view_598, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_877 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_878 = l0b.slot[0];
                            mmad(l0c0, slot_877, slot_878, 128, 128, 128, false);
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_879 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_599 = l1_x.slot[0][49152];
                            l1_to_l0<false>(slot_879, view_599, 128, 512, 128, 128);
                            ev_x0_valid.set();
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_880 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_881 = l0b.slot[0];
                            mmad(l0c2, slot_880, slot_881, 128, 128, 128, false);
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_882 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_600 = l1_w1.slot[0][49152];
                            l1_to_l0<false>(slot_882, view_600, 128, 512, 128, 128);
                            ev_w0_valid.set();
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_883 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_884 = l0b.slot[1];
                            mmad(l0c1, slot_883, slot_884, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            const Tensor<bfloat16_t, Position::L0A> slot_885 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_886 = l0b.slot[1];
                            mmad(l0c3, slot_885, slot_886, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            const Tensor<bfloat16_t, Position::L1> slot_887 = l1_x.slot[1];
                            const Tensor<bfloat16_t, Position::L1> slot_888 = l1_w1.slot[1];
                            ev_w1_ready.wait();
                            ev_x1_ready.wait();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_889 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_601 = l1_x.slot[1];
                            l1_to_l0<false>(slot_889, view_601, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_890 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_602 = l1_w1.slot[1];
                            l1_to_l0<false>(slot_890, view_602, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_891 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_892 = l0b.slot[0];
                            mmad(l0c0, slot_891, slot_892, 128, 128, 128, false);
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_893 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_603 = l1_x.slot[1][32768];
                            l1_to_l0<false>(slot_893, view_603, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_894 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_895 = l0b.slot[0];
                            mmad(l0c2, slot_894, slot_895, 128, 128, 128, false);
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_896 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_604 = l1_w1.slot[1][32768];
                            l1_to_l0<false>(slot_896, view_604, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_897 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_898 = l0b.slot[1];
                            mmad(l0c1, slot_897, slot_898, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            const Tensor<bfloat16_t, Position::L0A> slot_899 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_900 = l0b.slot[1];
                            mmad(l0c3, slot_899, slot_900, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_901 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_605 = l1_x.slot[1][16384];
                            l1_to_l0<false>(slot_901, view_605, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_902 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_606 = l1_w1.slot[1][16384];
                            l1_to_l0<false>(slot_902, view_606, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_903 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_904 = l0b.slot[0];
                            mmad(l0c0, slot_903, slot_904, 128, 128, 128, false);
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_905 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_607 = l1_x.slot[1][49152];
                            l1_to_l0<false>(slot_905, view_607, 128, 512, 128, 128);
                            ev_x1_valid.set();
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_906 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_907 = l0b.slot[0];
                            mmad(l0c2, slot_906, slot_907, 128, 128, 128, false);
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_908 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_608 = l1_w1.slot[1][49152];
                            l1_to_l0<false>(slot_908, view_608, 128, 512, 128, 128);
                            ev_w1_valid.set();
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_909 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_910 = l0b.slot[1];
                            mmad(l0c1, slot_909, slot_910, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            const Tensor<bfloat16_t, Position::L0A> slot_911 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_912 = l0b.slot[1];
                            mmad(l0c3, slot_911, slot_912, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                        } else {
                            for (int32_t kb_pair_5 = 0; kb_pair_5 < n_down_pairs; kb_pair_5 += 1) {
                                const int32_t mul_109 = kb_pair_5 * 2;
                                const int32_t kb1_1 = mul_109 + 1;
                                const int32_t kb2_1 = mul_109 + 2;
                                const bool cmp_208 = kb_pair_5 == 0;
                                int32_t is_first_kb_5_state = 0;
                                if (cmp_208) {
                                    is_first_kb_5_state = 1;
                                } else {
                                    is_first_kb_5_state = 0;
                                }
                                const int32_t is_first_kb_5 = (int32_t)(is_first_kb_5_state);
                                const Tensor<bfloat16_t, Position::L1> slot_913 = l1_x.slot[1];
                                const Tensor<bfloat16_t, Position::L1> slot_914 = l1_w1.slot[1];
                                const int32_t k2_7 = kb1_1 * 2;
                                ev_x1_valid.wait();
                                const bool cmp_209 = vm_54 < 128;
                                bool choice_18_state = false;
                                if (cmp_209) {
                                    choice_18_state = true;
                                } else {
                                    choice_18_state = vm_sh1_5 < 128;
                                }
                                const bool choice_18 = (bool)(choice_18_state);
                                if (choice_18) {
                                    set_constant_to_l1(slot_913, (bfloat16_t)(0.0f), 4096);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<bfloat16_t, Position::L1> view_609 = l1_x.slot[1];
                                const int32_t add_414 = ws_base0_1 + k2_7;
                                const GMTensor<bfloat16_t> view_610 = sh_ws[(add_414 * 16384)];
                                gm_to_l1_nd2nz(view_609, view_610, vm_54, 128, 128, 128);
                                const Tensor<bfloat16_t, Position::L1> view_611 = l1_x.slot[1][16384];
                                const GMTensor<bfloat16_t> view_612 = sh_ws[((add_414 + 1) * 16384)];
                                gm_to_l1_nd2nz(view_611, view_612, vm_54, 128, 128, 128);
                                const Tensor<bfloat16_t, Position::L1> view_613 = l1_x.slot[1][32768];
                                const int32_t add_417 = ws_base1_1 + k2_7;
                                const GMTensor<bfloat16_t> view_614 = sh_ws[(add_417 * 16384)];
                                gm_to_l1_nd2nz(view_613, view_614, vm_sh1_5, 128, 128, 128);
                                const Tensor<bfloat16_t, Position::L1> view_615 = l1_x.slot[1][49152];
                                const GMTensor<bfloat16_t> view_616 = sh_ws[((add_417 + 1) * 16384)];
                                gm_to_l1_nd2nz(view_615, view_616, vm_sh1_5, 128, 128, 128);
                                ev_x1_ready.set();
                                ev_w1_valid.wait();
                                const Tensor<bfloat16_t, Position::L1> view_617 = l1_w1.slot[1];
                                const bool cmp_211 = kb1_1 < n_sh_k256;
                                if (cmp_211) {
                                    const int32_t k_off_14 = kb1_1 * 256;
                                    const GMTensor<bfloat16_t> view_618 = w_sh_fc2[((col0 * D_inter_sh) + k_off_14)];
                                    gm_to_l1_nd2nz(view_617, view_618, 128, 256, 128, D_inter_sh);
                                } else {
                                    const int32_t k_off_15 = (kb1_1 - n_sh_k256) * 256;
                                    const GMTensor<bfloat16_t> view_619 = w_mod_fc2[(
                                        ((mod_id_53 * (D_hidden_sh * D_inter_sh)) + (col0 * D_inter_sh)) + k_off_15)];
                                    gm_to_l1_nd2nz(view_617, view_619, 128, 256, 128, D_inter_sh);
                                }
                                const Tensor<bfloat16_t, Position::L1> view_620 = l1_w1.slot[1][32768];
                                if (cmp_211) {
                                    const int32_t k_off_16 = kb1_1 * 256;
                                    const GMTensor<bfloat16_t> view_621 = w_sh_fc2[((col1 * D_inter_sh) + k_off_16)];
                                    gm_to_l1_nd2nz(view_620, view_621, 128, 256, 128, D_inter_sh);
                                } else {
                                    const int32_t k_off_17 = (kb1_1 - n_sh_k256) * 256;
                                    const GMTensor<bfloat16_t> view_622 = w_mod_fc2[(
                                        ((mod_id_53 * (D_hidden_sh * D_inter_sh)) + (col1 * D_inter_sh)) + k_off_17)];
                                    gm_to_l1_nd2nz(view_620, view_622, 128, 256, 128, D_inter_sh);
                                }
                                ev_w1_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_915 = l1_x.slot[0];
                                const Tensor<bfloat16_t, Position::L1> slot_916 = l1_w1.slot[0];
                                ev_w0_ready.wait();
                                ev_x0_ready.wait();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_917 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_623 = l1_x.slot[0];
                                l1_to_l0<false>(slot_917, view_623, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_918 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_624 = l1_w1.slot[0];
                                l1_to_l0<false>(slot_918, view_624, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const bool cmp_213 = is_first_kb_5 != 0;
                                if (cmp_213) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_919 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_920 = l0b.slot[0];
                                    mmad(l0c0, slot_919, slot_920, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_921 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_922 = l0b.slot[0];
                                    mmad(l0c0, slot_921, slot_922, 128, 128, 128, false);
                                }
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_923 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_625 = l1_x.slot[0][32768];
                                l1_to_l0<false>(slot_923, view_625, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                if (cmp_213) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_924 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_925 = l0b.slot[0];
                                    mmad(l0c2, slot_924, slot_925, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_926 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_927 = l0b.slot[0];
                                    mmad(l0c2, slot_926, slot_927, 128, 128, 128, false);
                                }
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_928 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_626 = l1_w1.slot[0][32768];
                                l1_to_l0<false>(slot_928, view_626, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                if (cmp_213) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_929 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_930 = l0b.slot[1];
                                    mmad(l0c1, slot_929, slot_930, 128, 128, 128, true);
                                    ev_l0a_valid.set();
                                    const Tensor<bfloat16_t, Position::L0A> slot_931 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_932 = l0b.slot[1];
                                    mmad(l0c3, slot_931, slot_932, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_933 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_934 = l0b.slot[1];
                                    mmad(l0c1, slot_933, slot_934, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    const Tensor<bfloat16_t, Position::L0A> slot_935 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_936 = l0b.slot[1];
                                    mmad(l0c3, slot_935, slot_936, 128, 128, 128, false);
                                }
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_937 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_627 = l1_x.slot[0][16384];
                                l1_to_l0<false>(slot_937, view_627, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_938 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_628 = l1_w1.slot[0][16384];
                                l1_to_l0<false>(slot_938, view_628, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_939 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_940 = l0b.slot[0];
                                mmad(l0c0, slot_939, slot_940, 128, 128, 128, false);
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_941 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_629 = l1_x.slot[0][49152];
                                l1_to_l0<false>(slot_941, view_629, 128, 512, 128, 128);
                                ev_x0_valid.set();
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_942 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_943 = l0b.slot[0];
                                mmad(l0c2, slot_942, slot_943, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_944 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_630 = l1_w1.slot[0][49152];
                                l1_to_l0<false>(slot_944, view_630, 128, 512, 128, 128);
                                ev_w0_valid.set();
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_945 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_946 = l0b.slot[1];
                                mmad(l0c1, slot_945, slot_946, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_947 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_948 = l0b.slot[1];
                                mmad(l0c3, slot_947, slot_948, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                const Tensor<bfloat16_t, Position::L1> slot_949 = l1_x.slot[0];
                                const Tensor<bfloat16_t, Position::L1> slot_950 = l1_w1.slot[0];
                                const int32_t k2_8 = kb2_1 * 2;
                                ev_x0_valid.wait();
                                bool choice_19_state = false;
                                if (cmp_209) {
                                    choice_19_state = true;
                                } else {
                                    choice_19_state = vm_sh1_5 < 128;
                                }
                                const bool choice_19 = (bool)(choice_19_state);
                                if (choice_19) {
                                    set_constant_to_l1(slot_949, (bfloat16_t)(0.0f), 4096);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<bfloat16_t, Position::L1> view_631 = l1_x.slot[0];
                                const int32_t add_428 = ws_base0_1 + k2_8;
                                const GMTensor<bfloat16_t> view_632 = sh_ws[(add_428 * 16384)];
                                gm_to_l1_nd2nz(view_631, view_632, vm_54, 128, 128, 128);
                                const Tensor<bfloat16_t, Position::L1> view_633 = l1_x.slot[0][16384];
                                const GMTensor<bfloat16_t> view_634 = sh_ws[((add_428 + 1) * 16384)];
                                gm_to_l1_nd2nz(view_633, view_634, vm_54, 128, 128, 128);
                                const Tensor<bfloat16_t, Position::L1> view_635 = l1_x.slot[0][32768];
                                const int32_t add_431 = ws_base1_1 + k2_8;
                                const GMTensor<bfloat16_t> view_636 = sh_ws[(add_431 * 16384)];
                                gm_to_l1_nd2nz(view_635, view_636, vm_sh1_5, 128, 128, 128);
                                const Tensor<bfloat16_t, Position::L1> view_637 = l1_x.slot[0][49152];
                                const GMTensor<bfloat16_t> view_638 = sh_ws[((add_431 + 1) * 16384)];
                                gm_to_l1_nd2nz(view_637, view_638, vm_sh1_5, 128, 128, 128);
                                ev_x0_ready.set();
                                ev_w0_valid.wait();
                                const Tensor<bfloat16_t, Position::L1> view_639 = l1_w1.slot[0];
                                const bool cmp_218 = kb2_1 < n_sh_k256;
                                if (cmp_218) {
                                    const int32_t k_off_18 = kb2_1 * 256;
                                    const GMTensor<bfloat16_t> view_640 = w_sh_fc2[((col0 * D_inter_sh) + k_off_18)];
                                    gm_to_l1_nd2nz(view_639, view_640, 128, 256, 128, D_inter_sh);
                                } else {
                                    const int32_t k_off_19 = (kb2_1 - n_sh_k256) * 256;
                                    const GMTensor<bfloat16_t> view_641 = w_mod_fc2[(
                                        ((mod_id_53 * (D_hidden_sh * D_inter_sh)) + (col0 * D_inter_sh)) + k_off_19)];
                                    gm_to_l1_nd2nz(view_639, view_641, 128, 256, 128, D_inter_sh);
                                }
                                const Tensor<bfloat16_t, Position::L1> view_642 = l1_w1.slot[0][32768];
                                if (cmp_218) {
                                    const int32_t k_off_20 = kb2_1 * 256;
                                    const GMTensor<bfloat16_t> view_643 = w_sh_fc2[((col1 * D_inter_sh) + k_off_20)];
                                    gm_to_l1_nd2nz(view_642, view_643, 128, 256, 128, D_inter_sh);
                                } else {
                                    const int32_t k_off_21 = (kb2_1 - n_sh_k256) * 256;
                                    const GMTensor<bfloat16_t> view_644 = w_mod_fc2[(
                                        ((mod_id_53 * (D_hidden_sh * D_inter_sh)) + (col1 * D_inter_sh)) + k_off_21)];
                                    gm_to_l1_nd2nz(view_642, view_644, 128, 256, 128, D_inter_sh);
                                }
                                ev_w0_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_951 = l1_x.slot[1];
                                const Tensor<bfloat16_t, Position::L1> slot_952 = l1_w1.slot[1];
                                ev_w1_ready.wait();
                                ev_x1_ready.wait();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_953 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_645 = l1_x.slot[1];
                                l1_to_l0<false>(slot_953, view_645, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_954 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_646 = l1_w1.slot[1];
                                l1_to_l0<false>(slot_954, view_646, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_955 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_956 = l0b.slot[0];
                                mmad(l0c0, slot_955, slot_956, 128, 128, 128, false);
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_957 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_647 = l1_x.slot[1][32768];
                                l1_to_l0<false>(slot_957, view_647, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_958 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_959 = l0b.slot[0];
                                mmad(l0c2, slot_958, slot_959, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_960 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_648 = l1_w1.slot[1][32768];
                                l1_to_l0<false>(slot_960, view_648, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_961 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_962 = l0b.slot[1];
                                mmad(l0c1, slot_961, slot_962, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_963 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_964 = l0b.slot[1];
                                mmad(l0c3, slot_963, slot_964, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_965 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_649 = l1_x.slot[1][16384];
                                l1_to_l0<false>(slot_965, view_649, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_966 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_650 = l1_w1.slot[1][16384];
                                l1_to_l0<false>(slot_966, view_650, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_967 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_968 = l0b.slot[0];
                                mmad(l0c0, slot_967, slot_968, 128, 128, 128, false);
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_969 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_651 = l1_x.slot[1][49152];
                                l1_to_l0<false>(slot_969, view_651, 128, 512, 128, 128);
                                ev_x1_valid.set();
                                ev_l0a_ready.set();
                                ev_l0a_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_970 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_971 = l0b.slot[0];
                                mmad(l0c2, slot_970, slot_971, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_972 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_652 = l1_w1.slot[1][49152];
                                l1_to_l0<false>(slot_972, view_652, 128, 512, 128, 128);
                                ev_w1_valid.set();
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_973 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_974 = l0b.slot[1];
                                mmad(l0c1, slot_973, slot_974, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                const Tensor<bfloat16_t, Position::L0A> slot_975 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_976 = l0b.slot[1];
                                mmad(l0c3, slot_975, slot_976, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                            }
                            const Tensor<bfloat16_t, Position::L1> slot_977 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_978 = l1_w1.slot[0];
                            ev_w0_ready.wait();
                            ev_x0_ready.wait();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_979 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_653 = l1_x.slot[0];
                            l1_to_l0<false>(slot_979, view_653, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_980 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_654 = l1_w1.slot[0];
                            l1_to_l0<false>(slot_980, view_654, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_981 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_982 = l0b.slot[0];
                            mmad(l0c0, slot_981, slot_982, 128, 128, 128, false);
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_983 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_655 = l1_x.slot[0][32768];
                            l1_to_l0<false>(slot_983, view_655, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_984 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_985 = l0b.slot[0];
                            mmad(l0c2, slot_984, slot_985, 128, 128, 128, false);
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_986 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_656 = l1_w1.slot[0][32768];
                            l1_to_l0<false>(slot_986, view_656, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_987 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_988 = l0b.slot[1];
                            mmad(l0c1, slot_987, slot_988, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            const Tensor<bfloat16_t, Position::L0A> slot_989 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_990 = l0b.slot[1];
                            mmad(l0c3, slot_989, slot_990, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_991 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_657 = l1_x.slot[0][16384];
                            l1_to_l0<false>(slot_991, view_657, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_992 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_658 = l1_w1.slot[0][16384];
                            l1_to_l0<false>(slot_992, view_658, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_993 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_994 = l0b.slot[0];
                            mmad(l0c0, slot_993, slot_994, 128, 128, 128, false);
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_995 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_659 = l1_x.slot[0][49152];
                            l1_to_l0<false>(slot_995, view_659, 128, 512, 128, 128);
                            ev_x0_valid.set();
                            ev_l0a_ready.set();
                            ev_l0a_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_996 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_997 = l0b.slot[0];
                            mmad(l0c2, slot_996, slot_997, 128, 128, 128, false);
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_998 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_660 = l1_w1.slot[0][49152];
                            l1_to_l0<false>(slot_998, view_660, 128, 512, 128, 128);
                            ev_w0_valid.set();
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_999 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_1000 = l0b.slot[1];
                            mmad(l0c1, slot_999, slot_1000, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            const Tensor<bfloat16_t, Position::L0A> slot_1001 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_1002 = l0b.slot[1];
                            mmad(l0c3, slot_1001, slot_1002, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                        }
                    }
                    ev_c0_ready.set();
                    ev_c1_ready.set();
                    ev_c2_ready.set();
                    ev_c3_ready.set();
                    ev_c0_ready.wait();
                    const int64_t add_442 = r0_64_12 + vm_54;
                    const GMTensor<bfloat16_t> view_661 = out_shared[((r0_64_12 * D_hidden_sh) + col0)];
                    l0c_to_gm_nz2nd(
                        view_661, l0c0, vm_54, 128, D_hidden_sh, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c0_valid.set();
                    ev_c1_ready.wait();
                    const GMTensor<bfloat16_t> view_662 = out_shared[((r0_64_12 * D_hidden_sh) + col1)];
                    l0c_to_gm_nz2nd(
                        view_662, l0c1, vm_54, 128, D_hidden_sh, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c1_valid.set();
                    ev_c2_ready.wait();
                    const int64_t add_446 = r1_64_6 + vm_sh1_5;
                    const GMTensor<bfloat16_t> view_663 = out_shared[((r1_64_6 * D_hidden_sh) + col0)];
                    l0c_to_gm_nz2nd(
                        view_663, l0c2, vm_sh1_5, 128, D_hidden_sh, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c2_valid.set();
                    ev_c3_ready.wait();
                    const GMTensor<bfloat16_t> view_664 = out_shared[((r1_64_6 * D_hidden_sh) + col1)];
                    l0c_to_gm_nz2nd(
                        view_664, l0c3, vm_sh1_5, 128, D_hidden_sh, 128, false, 0.0f, 0, false, false, 4, 0, false);
                    ev_c3_valid.set();
                }
            } else {
                const int32_t m_end_2 = Min(m0_idx_2 + 2, my_sh_tiles);
                for (int32_t m_idx_2 = m0_idx_2; m_idx_2 < m_end_2; m_idx_2 += 1) {
                    const int32_t rgid_11 = (G - 1) - gid;
                    const int32_t sh_tid_10 = rgid_11 + (m_idx_2 * G);
                    const bool cmp_220 = sh_tid_10 < t0_sh;
                    int32_t mod_id_65_state = 0;
                    int32_t row_start_65_state = 0;
                    int32_t vm_66_state = 0;
                    if (cmp_220) {
                        const int32_t row_start_61 = sh_tid_10 * 128;
                        const int32_t vm_62 = Min(128, M0 - row_start_61);
                        mod_id_65_state = 0;
                        row_start_65_state = row_start_61;
                        vm_66_state = vm_62;
                    } else {
                        const bool cmp_221 = sh_tid_10 < (t0_sh + t1_sh);
                        int32_t mod_id_64_state = 0;
                        int32_t row_start_64_state = 0;
                        int32_t vm_65_state = 0;
                        if (cmp_221) {
                            const int32_t local_t_20 = sh_tid_10 - t0_sh;
                            const int32_t row_start_62 = M0 + (local_t_20 * 128);
                            const int32_t vm_63 = Min(128, (M0 + M1) - row_start_62);
                            mod_id_64_state = 1;
                            row_start_64_state = row_start_62;
                            vm_65_state = vm_63;
                        } else {
                            const int32_t local_t_21 = (sh_tid_10 - t0_sh) - t1_sh;
                            const int32_t add_453 = M0 + M1;
                            const int32_t row_start_63 = add_453 + (local_t_21 * 128);
                            const int32_t vm_64 = Min(128, (add_453 + M2) - row_start_63);
                            mod_id_64_state = 2;
                            row_start_64_state = row_start_63;
                            vm_65_state = vm_64;
                        }
                        const int32_t mod_id_64 = (int32_t)(mod_id_64_state);
                        const int32_t row_start_64 = (int32_t)(row_start_64_state);
                        const int32_t vm_65 = (int32_t)(vm_65_state);
                        mod_id_65_state = mod_id_64;
                        row_start_65_state = row_start_64;
                        vm_66_state = vm_65;
                    }
                    const int32_t mod_id_65 = (int32_t)(mod_id_65_state);
                    const int32_t row_start_65 = (int32_t)(row_start_65_state);
                    const int32_t vm_66 = (int32_t)(vm_66_state);
                    const int32_t ws_base_1 = ((gid * M_max) + m_idx_2) * n_sh_stripes;
                    const int64_t r_64 = (int64_t)(row_start_65);
                    for (int32_t np_idx_1 = 0; np_idx_1 < sh_k_blocks; np_idx_1 += 1) {
                        const int32_t col0_1 = np_idx_1 * 256;
                        const int32_t col1_1 = col0_1 + 128;
                        const Tensor<bfloat16_t, Position::L1> slot_1003 = l1_x.slot[0];
                        const Tensor<bfloat16_t, Position::L1> slot_1004 = l1_w1.slot[0];
                        ev_x0_valid.wait();
                        if (vm_66 < 128) {
                            set_constant_to_l1(slot_1003, (bfloat16_t)(0.0f), 4096);
                            PipeBarrier<PIPE_MTE2>();
                        }
                        const Tensor<bfloat16_t, Position::L1> view_665 = l1_x.slot[0];
                        const GMTensor<bfloat16_t> view_666 = sh_ws[(ws_base_1 * 16384)];
                        gm_to_l1_nd2nz(view_665, view_666, vm_66, 128, 128, 128);
                        const Tensor<bfloat16_t, Position::L1> view_667 = l1_x.slot[0][16384];
                        const GMTensor<bfloat16_t> view_668 = sh_ws[((ws_base_1 + 1) * 16384)];
                        gm_to_l1_nd2nz(view_667, view_668, vm_66, 128, 128, 128);
                        ev_x0_ready.set();
                        ev_w0_valid.wait();
                        const Tensor<bfloat16_t, Position::L1> view_669 = l1_w1.slot[0];
                        const bool cmp_223 = 0 < n_sh_k256;
                        if (cmp_223) {
                            const GMTensor<bfloat16_t> view_670 = w_sh_fc2[(col0_1 * D_inter_sh)];
                            gm_to_l1_nd2nz(view_669, view_670, 128, 256, 128, D_inter_sh);
                        } else {
                            const int32_t k_off_22 = n_sh_k256 * -256;
                            const GMTensor<bfloat16_t> view_671 = w_mod_fc2[(
                                ((mod_id_65 * (D_hidden_sh * D_inter_sh)) + (col0_1 * D_inter_sh)) + k_off_22)];
                            gm_to_l1_nd2nz(view_669, view_671, 128, 256, 128, D_inter_sh);
                        }
                        const Tensor<bfloat16_t, Position::L1> view_672 = l1_w1.slot[0][32768];
                        if (cmp_223) {
                            const GMTensor<bfloat16_t> view_673 = w_sh_fc2[(col1_1 * D_inter_sh)];
                            gm_to_l1_nd2nz(view_672, view_673, 128, 256, 128, D_inter_sh);
                        } else {
                            const int32_t k_off_23 = n_sh_k256 * -256;
                            const GMTensor<bfloat16_t> view_674 = w_mod_fc2[(
                                ((mod_id_65 * (D_hidden_sh * D_inter_sh)) + (col1_1 * D_inter_sh)) + k_off_23)];
                            gm_to_l1_nd2nz(view_672, view_674, 128, 256, 128, D_inter_sh);
                        }
                        ev_w0_ready.set();
                        ev_c0_valid.wait();
                        ev_c1_valid.wait();
                        if (n_down_k256 == 1) {
                            const Tensor<bfloat16_t, Position::L1> slot_1005 = l1_x.slot[0];
                            const Tensor<bfloat16_t, Position::L1> slot_1006 = l1_w1.slot[0];
                            ev_w0_ready.wait();
                            ev_x0_ready.wait();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_1007 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_675 = l1_x.slot[0];
                            l1_to_l0<false>(slot_1007, view_675, 128, 512, 128, 128);
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_1008 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_676 = l1_w1.slot[0];
                            l1_to_l0<false>(slot_1008, view_676, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_1009 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_1010 = l0b.slot[0];
                            mmad(l0c0, slot_1009, slot_1010, 128, 128, 128, true);
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_1011 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_677 = l1_w1.slot[0][32768];
                            l1_to_l0<false>(slot_1011, view_677, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_1012 = l0a.slot[0];
                            const Tensor<bfloat16_t, Position::L0B> slot_1013 = l0b.slot[1];
                            mmad(l0c1, slot_1012, slot_1013, 128, 128, 128, true);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                            ev_l0a_valid.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_1014 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_678 = l1_x.slot[0][16384];
                            l1_to_l0<false>(slot_1014, view_678, 128, 512, 128, 128);
                            ev_x0_valid.set();
                            ev_l0a_ready.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_1015 = l0b.slot[0];
                            const Tensor<bfloat16_t, Position::L1> view_679 = l1_w1.slot[0][16384];
                            l1_to_l0<false>(slot_1015, view_679, 128, 512, 128, 128);
                            ev_l0b_ready.set();
                            ev_l0a_ready.wait();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_1016 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_1017 = l0b.slot[0];
                            mmad(l0c0, slot_1016, slot_1017, 128, 128, 128, false);
                            ev_l0b_valid.set();
                            ev_l0b_valid.wait();
                            const Tensor<bfloat16_t, Position::L0B> slot_1018 = l0b.slot[1];
                            const Tensor<bfloat16_t, Position::L1> view_680 = l1_w1.slot[0][49152];
                            l1_to_l0<false>(slot_1018, view_680, 128, 512, 128, 128);
                            ev_w0_valid.set();
                            ev_l0b_ready.set();
                            ev_l0b_ready.wait();
                            const Tensor<bfloat16_t, Position::L0A> slot_1019 = l0a.slot[1];
                            const Tensor<bfloat16_t, Position::L0B> slot_1020 = l0b.slot[1];
                            mmad(l0c1, slot_1019, slot_1020, 128, 128, 128, false);
                            ev_l0a_valid.set();
                            ev_l0b_valid.set();
                        } else {
                            if ((n_down_k256 & 1) == 0) {
                                const int32_t sub_385 = n_down_pairs + -1;
                                for (int32_t kb_pair_6 = 0; kb_pair_6 < sub_385; kb_pair_6 += 1) {
                                    const int32_t mul_114 = kb_pair_6 * 2;
                                    const int32_t kb1_2 = mul_114 + 1;
                                    const int32_t kb2_2 = mul_114 + 2;
                                    const bool cmp_227 = kb_pair_6 == 0;
                                    int32_t is_first_kb_6_state = 0;
                                    if (cmp_227) {
                                        is_first_kb_6_state = 1;
                                    } else {
                                        is_first_kb_6_state = 0;
                                    }
                                    const int32_t is_first_kb_6 = (int32_t)(is_first_kb_6_state);
                                    const Tensor<bfloat16_t, Position::L1> slot_1021 = l1_x.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> slot_1022 = l1_w1.slot[1];
                                    const int32_t k2_9 = kb1_2 * 2;
                                    ev_x1_valid.wait();
                                    const bool cmp_228 = vm_66 < 128;
                                    if (cmp_228) {
                                        set_constant_to_l1(slot_1021, (bfloat16_t)(0.0f), 4096);
                                        PipeBarrier<PIPE_MTE2>();
                                    }
                                    const Tensor<bfloat16_t, Position::L1> view_681 = l1_x.slot[1];
                                    const int32_t add_466 = ws_base_1 + k2_9;
                                    const GMTensor<bfloat16_t> view_682 = sh_ws[(add_466 * 16384)];
                                    gm_to_l1_nd2nz(view_681, view_682, vm_66, 128, 128, 128);
                                    const Tensor<bfloat16_t, Position::L1> view_683 = l1_x.slot[1][16384];
                                    const GMTensor<bfloat16_t> view_684 = sh_ws[((add_466 + 1) * 16384)];
                                    gm_to_l1_nd2nz(view_683, view_684, vm_66, 128, 128, 128);
                                    ev_x1_ready.set();
                                    ev_w1_valid.wait();
                                    const Tensor<bfloat16_t, Position::L1> view_685 = l1_w1.slot[1];
                                    const bool cmp_229 = kb1_2 < n_sh_k256;
                                    if (cmp_229) {
                                        const int32_t k_off_24 = kb1_2 * 256;
                                        const GMTensor<bfloat16_t> view_686 =
                                            w_sh_fc2[((col0_1 * D_inter_sh) + k_off_24)];
                                        gm_to_l1_nd2nz(view_685, view_686, 128, 256, 128, D_inter_sh);
                                    } else {
                                        const int32_t k_off_25 = (kb1_2 - n_sh_k256) * 256;
                                        const GMTensor<bfloat16_t> view_687 = w_mod_fc2[(
                                            ((mod_id_65 * (D_hidden_sh * D_inter_sh)) + (col0_1 * D_inter_sh)) +
                                            k_off_25)];
                                        gm_to_l1_nd2nz(view_685, view_687, 128, 256, 128, D_inter_sh);
                                    }
                                    const Tensor<bfloat16_t, Position::L1> view_688 = l1_w1.slot[1][32768];
                                    if (cmp_229) {
                                        const int32_t k_off_26 = kb1_2 * 256;
                                        const GMTensor<bfloat16_t> view_689 =
                                            w_sh_fc2[((col1_1 * D_inter_sh) + k_off_26)];
                                        gm_to_l1_nd2nz(view_688, view_689, 128, 256, 128, D_inter_sh);
                                    } else {
                                        const int32_t k_off_27 = (kb1_2 - n_sh_k256) * 256;
                                        const GMTensor<bfloat16_t> view_690 = w_mod_fc2[(
                                            ((mod_id_65 * (D_hidden_sh * D_inter_sh)) + (col1_1 * D_inter_sh)) +
                                            k_off_27)];
                                        gm_to_l1_nd2nz(view_688, view_690, 128, 256, 128, D_inter_sh);
                                    }
                                    ev_w1_ready.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_1023 = l1_x.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> slot_1024 = l1_w1.slot[0];
                                    ev_w0_ready.wait();
                                    ev_x0_ready.wait();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1025 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_691 = l1_x.slot[0];
                                    l1_to_l0<false>(slot_1025, view_691, 128, 512, 128, 128);
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1026 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_692 = l1_w1.slot[0];
                                    l1_to_l0<false>(slot_1026, view_692, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const bool cmp_231 = is_first_kb_6 != 0;
                                    if (cmp_231) {
                                        const Tensor<bfloat16_t, Position::L0A> slot_1027 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_1028 = l0b.slot[0];
                                        mmad(l0c0, slot_1027, slot_1028, 128, 128, 128, true);
                                    } else {
                                        const Tensor<bfloat16_t, Position::L0A> slot_1029 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_1030 = l0b.slot[0];
                                        mmad(l0c0, slot_1029, slot_1030, 128, 128, 128, false);
                                    }
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1031 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_693 = l1_w1.slot[0][32768];
                                    l1_to_l0<false>(slot_1031, view_693, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    if (cmp_231) {
                                        const Tensor<bfloat16_t, Position::L0A> slot_1032 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_1033 = l0b.slot[1];
                                        mmad(l0c1, slot_1032, slot_1033, 128, 128, 128, true);
                                    } else {
                                        const Tensor<bfloat16_t, Position::L0A> slot_1034 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_1035 = l0b.slot[1];
                                        mmad(l0c1, slot_1034, slot_1035, 128, 128, 128, false);
                                    }
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1036 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_694 = l1_x.slot[0][16384];
                                    l1_to_l0<false>(slot_1036, view_694, 128, 512, 128, 128);
                                    ev_x0_valid.set();
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1037 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_695 = l1_w1.slot[0][16384];
                                    l1_to_l0<false>(slot_1037, view_695, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1038 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1039 = l0b.slot[0];
                                    mmad(l0c0, slot_1038, slot_1039, 128, 128, 128, false);
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1040 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_696 = l1_w1.slot[0][49152];
                                    l1_to_l0<false>(slot_1040, view_696, 128, 512, 128, 128);
                                    ev_w0_valid.set();
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1041 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1042 = l0b.slot[1];
                                    mmad(l0c1, slot_1041, slot_1042, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_1043 = l1_x.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> slot_1044 = l1_w1.slot[0];
                                    const int32_t k2_10 = kb2_2 * 2;
                                    ev_x0_valid.wait();
                                    if (cmp_228) {
                                        set_constant_to_l1(slot_1043, (bfloat16_t)(0.0f), 4096);
                                        PipeBarrier<PIPE_MTE2>();
                                    }
                                    const Tensor<bfloat16_t, Position::L1> view_697 = l1_x.slot[0];
                                    const int32_t add_477 = ws_base_1 + k2_10;
                                    const GMTensor<bfloat16_t> view_698 = sh_ws[(add_477 * 16384)];
                                    gm_to_l1_nd2nz(view_697, view_698, vm_66, 128, 128, 128);
                                    const Tensor<bfloat16_t, Position::L1> view_699 = l1_x.slot[0][16384];
                                    const GMTensor<bfloat16_t> view_700 = sh_ws[((add_477 + 1) * 16384)];
                                    gm_to_l1_nd2nz(view_699, view_700, vm_66, 128, 128, 128);
                                    ev_x0_ready.set();
                                    ev_w0_valid.wait();
                                    const Tensor<bfloat16_t, Position::L1> view_701 = l1_w1.slot[0];
                                    const bool cmp_234 = kb2_2 < n_sh_k256;
                                    if (cmp_234) {
                                        const int32_t k_off_28 = kb2_2 * 256;
                                        const GMTensor<bfloat16_t> view_702 =
                                            w_sh_fc2[((col0_1 * D_inter_sh) + k_off_28)];
                                        gm_to_l1_nd2nz(view_701, view_702, 128, 256, 128, D_inter_sh);
                                    } else {
                                        const int32_t k_off_29 = (kb2_2 - n_sh_k256) * 256;
                                        const GMTensor<bfloat16_t> view_703 = w_mod_fc2[(
                                            ((mod_id_65 * (D_hidden_sh * D_inter_sh)) + (col0_1 * D_inter_sh)) +
                                            k_off_29)];
                                        gm_to_l1_nd2nz(view_701, view_703, 128, 256, 128, D_inter_sh);
                                    }
                                    const Tensor<bfloat16_t, Position::L1> view_704 = l1_w1.slot[0][32768];
                                    if (cmp_234) {
                                        const int32_t k_off_30 = kb2_2 * 256;
                                        const GMTensor<bfloat16_t> view_705 =
                                            w_sh_fc2[((col1_1 * D_inter_sh) + k_off_30)];
                                        gm_to_l1_nd2nz(view_704, view_705, 128, 256, 128, D_inter_sh);
                                    } else {
                                        const int32_t k_off_31 = (kb2_2 - n_sh_k256) * 256;
                                        const GMTensor<bfloat16_t> view_706 = w_mod_fc2[(
                                            ((mod_id_65 * (D_hidden_sh * D_inter_sh)) + (col1_1 * D_inter_sh)) +
                                            k_off_31)];
                                        gm_to_l1_nd2nz(view_704, view_706, 128, 256, 128, D_inter_sh);
                                    }
                                    ev_w0_ready.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_1045 = l1_x.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> slot_1046 = l1_w1.slot[1];
                                    ev_w1_ready.wait();
                                    ev_x1_ready.wait();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1047 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_707 = l1_x.slot[1];
                                    l1_to_l0<false>(slot_1047, view_707, 128, 512, 128, 128);
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1048 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_708 = l1_w1.slot[1];
                                    l1_to_l0<false>(slot_1048, view_708, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1049 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1050 = l0b.slot[0];
                                    mmad(l0c0, slot_1049, slot_1050, 128, 128, 128, false);
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1051 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_709 = l1_w1.slot[1][32768];
                                    l1_to_l0<false>(slot_1051, view_709, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1052 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1053 = l0b.slot[1];
                                    mmad(l0c1, slot_1052, slot_1053, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1054 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_710 = l1_x.slot[1][16384];
                                    l1_to_l0<false>(slot_1054, view_710, 128, 512, 128, 128);
                                    ev_x1_valid.set();
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1055 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_711 = l1_w1.slot[1][16384];
                                    l1_to_l0<false>(slot_1055, view_711, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1056 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1057 = l0b.slot[0];
                                    mmad(l0c0, slot_1056, slot_1057, 128, 128, 128, false);
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1058 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_712 = l1_w1.slot[1][49152];
                                    l1_to_l0<false>(slot_1058, view_712, 128, 512, 128, 128);
                                    ev_w1_valid.set();
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1059 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1060 = l0b.slot[1];
                                    mmad(l0c1, slot_1059, slot_1060, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                }
                                const int32_t kb_last1_1 = n_down_k256 + -1;
                                const Tensor<bfloat16_t, Position::L1> slot_1061 = l1_x.slot[1];
                                const Tensor<bfloat16_t, Position::L1> slot_1062 = l1_w1.slot[1];
                                const int32_t k2_11 = kb_last1_1 * 2;
                                ev_x1_valid.wait();
                                if (vm_66 < 128) {
                                    set_constant_to_l1(slot_1061, (bfloat16_t)(0.0f), 4096);
                                    PipeBarrier<PIPE_MTE2>();
                                }
                                const Tensor<bfloat16_t, Position::L1> view_713 = l1_x.slot[1];
                                const int32_t add_488 = ws_base_1 + k2_11;
                                const GMTensor<bfloat16_t> view_714 = sh_ws[(add_488 * 16384)];
                                gm_to_l1_nd2nz(view_713, view_714, vm_66, 128, 128, 128);
                                const Tensor<bfloat16_t, Position::L1> view_715 = l1_x.slot[1][16384];
                                const GMTensor<bfloat16_t> view_716 = sh_ws[((add_488 + 1) * 16384)];
                                gm_to_l1_nd2nz(view_715, view_716, vm_66, 128, 128, 128);
                                ev_x1_ready.set();
                                ev_w1_valid.wait();
                                const Tensor<bfloat16_t, Position::L1> view_717 = l1_w1.slot[1];
                                const bool cmp_237 = kb_last1_1 < n_sh_k256;
                                if (cmp_237) {
                                    const int32_t k_off_32 = kb_last1_1 * 256;
                                    const GMTensor<bfloat16_t> view_718 = w_sh_fc2[((col0_1 * D_inter_sh) + k_off_32)];
                                    gm_to_l1_nd2nz(view_717, view_718, 128, 256, 128, D_inter_sh);
                                } else {
                                    const int32_t k_off_33 = (kb_last1_1 - n_sh_k256) * 256;
                                    const GMTensor<bfloat16_t> view_719 = w_mod_fc2[(
                                        ((mod_id_65 * (D_hidden_sh * D_inter_sh)) + (col0_1 * D_inter_sh)) + k_off_33)];
                                    gm_to_l1_nd2nz(view_717, view_719, 128, 256, 128, D_inter_sh);
                                }
                                const Tensor<bfloat16_t, Position::L1> view_720 = l1_w1.slot[1][32768];
                                if (cmp_237) {
                                    const int32_t k_off_34 = kb_last1_1 * 256;
                                    const GMTensor<bfloat16_t> view_721 = w_sh_fc2[((col1_1 * D_inter_sh) + k_off_34)];
                                    gm_to_l1_nd2nz(view_720, view_721, 128, 256, 128, D_inter_sh);
                                } else {
                                    const int32_t k_off_35 = (kb_last1_1 - n_sh_k256) * 256;
                                    const GMTensor<bfloat16_t> view_722 = w_mod_fc2[(
                                        ((mod_id_65 * (D_hidden_sh * D_inter_sh)) + (col1_1 * D_inter_sh)) + k_off_35)];
                                    gm_to_l1_nd2nz(view_720, view_722, 128, 256, 128, D_inter_sh);
                                }
                                ev_w1_ready.set();
                                const Tensor<bfloat16_t, Position::L1> slot_1063 = l1_x.slot[0];
                                const Tensor<bfloat16_t, Position::L1> slot_1064 = l1_w1.slot[0];
                                ev_w0_ready.wait();
                                ev_x0_ready.wait();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1065 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_723 = l1_x.slot[0];
                                l1_to_l0<false>(slot_1065, view_723, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_1066 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_724 = l1_w1.slot[0];
                                l1_to_l0<false>(slot_1066, view_724, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const bool cmp_239 = tail_is_first_kb2 != 0;
                                if (cmp_239) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_1067 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1068 = l0b.slot[0];
                                    mmad(l0c0, slot_1067, slot_1068, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_1069 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1070 = l0b.slot[0];
                                    mmad(l0c0, slot_1069, slot_1070, 128, 128, 128, false);
                                }
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_1071 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_725 = l1_w1.slot[0][32768];
                                l1_to_l0<false>(slot_1071, view_725, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                if (cmp_239) {
                                    const Tensor<bfloat16_t, Position::L0A> slot_1072 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1073 = l0b.slot[1];
                                    mmad(l0c1, slot_1072, slot_1073, 128, 128, 128, true);
                                } else {
                                    const Tensor<bfloat16_t, Position::L0A> slot_1074 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1075 = l0b.slot[1];
                                    mmad(l0c1, slot_1074, slot_1075, 128, 128, 128, false);
                                }
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1076 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_726 = l1_x.slot[0][16384];
                                l1_to_l0<false>(slot_1076, view_726, 128, 512, 128, 128);
                                ev_x0_valid.set();
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_1077 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_727 = l1_w1.slot[0][16384];
                                l1_to_l0<false>(slot_1077, view_727, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1078 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_1079 = l0b.slot[0];
                                mmad(l0c0, slot_1078, slot_1079, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_1080 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_728 = l1_w1.slot[0][49152];
                                l1_to_l0<false>(slot_1080, view_728, 128, 512, 128, 128);
                                ev_w0_valid.set();
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1081 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_1082 = l0b.slot[1];
                                mmad(l0c1, slot_1081, slot_1082, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                const Tensor<bfloat16_t, Position::L1> slot_1083 = l1_x.slot[1];
                                const Tensor<bfloat16_t, Position::L1> slot_1084 = l1_w1.slot[1];
                                ev_w1_ready.wait();
                                ev_x1_ready.wait();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1085 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_729 = l1_x.slot[1];
                                l1_to_l0<false>(slot_1085, view_729, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_1086 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_730 = l1_w1.slot[1];
                                l1_to_l0<false>(slot_1086, view_730, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1087 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_1088 = l0b.slot[0];
                                mmad(l0c0, slot_1087, slot_1088, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_1089 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_731 = l1_w1.slot[1][32768];
                                l1_to_l0<false>(slot_1089, view_731, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1090 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_1091 = l0b.slot[1];
                                mmad(l0c1, slot_1090, slot_1091, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1092 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_732 = l1_x.slot[1][16384];
                                l1_to_l0<false>(slot_1092, view_732, 128, 512, 128, 128);
                                ev_x1_valid.set();
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_1093 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_733 = l1_w1.slot[1][16384];
                                l1_to_l0<false>(slot_1093, view_733, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1094 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_1095 = l0b.slot[0];
                                mmad(l0c0, slot_1094, slot_1095, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_1096 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_734 = l1_w1.slot[1][49152];
                                l1_to_l0<false>(slot_1096, view_734, 128, 512, 128, 128);
                                ev_w1_valid.set();
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1097 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_1098 = l0b.slot[1];
                                mmad(l0c1, slot_1097, slot_1098, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                            } else {
                                for (int32_t kb_pair_7 = 0; kb_pair_7 < n_down_pairs; kb_pair_7 += 1) {
                                    const int32_t mul_115 = kb_pair_7 * 2;
                                    const int32_t kb1_3 = mul_115 + 1;
                                    const int32_t kb2_3 = mul_115 + 2;
                                    const bool cmp_241 = kb_pair_7 == 0;
                                    int32_t is_first_kb_7_state = 0;
                                    if (cmp_241) {
                                        is_first_kb_7_state = 1;
                                    } else {
                                        is_first_kb_7_state = 0;
                                    }
                                    const int32_t is_first_kb_7 = (int32_t)(is_first_kb_7_state);
                                    const Tensor<bfloat16_t, Position::L1> slot_1099 = l1_x.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> slot_1100 = l1_w1.slot[1];
                                    const int32_t k2_12 = kb1_3 * 2;
                                    ev_x1_valid.wait();
                                    const bool cmp_242 = vm_66 < 128;
                                    if (cmp_242) {
                                        set_constant_to_l1(slot_1099, (bfloat16_t)(0.0f), 4096);
                                        PipeBarrier<PIPE_MTE2>();
                                    }
                                    const Tensor<bfloat16_t, Position::L1> view_735 = l1_x.slot[1];
                                    const int32_t add_499 = ws_base_1 + k2_12;
                                    const GMTensor<bfloat16_t> view_736 = sh_ws[(add_499 * 16384)];
                                    gm_to_l1_nd2nz(view_735, view_736, vm_66, 128, 128, 128);
                                    const Tensor<bfloat16_t, Position::L1> view_737 = l1_x.slot[1][16384];
                                    const GMTensor<bfloat16_t> view_738 = sh_ws[((add_499 + 1) * 16384)];
                                    gm_to_l1_nd2nz(view_737, view_738, vm_66, 128, 128, 128);
                                    ev_x1_ready.set();
                                    ev_w1_valid.wait();
                                    const Tensor<bfloat16_t, Position::L1> view_739 = l1_w1.slot[1];
                                    const bool cmp_243 = kb1_3 < n_sh_k256;
                                    if (cmp_243) {
                                        const int32_t k_off_36 = kb1_3 * 256;
                                        const GMTensor<bfloat16_t> view_740 =
                                            w_sh_fc2[((col0_1 * D_inter_sh) + k_off_36)];
                                        gm_to_l1_nd2nz(view_739, view_740, 128, 256, 128, D_inter_sh);
                                    } else {
                                        const int32_t k_off_37 = (kb1_3 - n_sh_k256) * 256;
                                        const GMTensor<bfloat16_t> view_741 = w_mod_fc2[(
                                            ((mod_id_65 * (D_hidden_sh * D_inter_sh)) + (col0_1 * D_inter_sh)) +
                                            k_off_37)];
                                        gm_to_l1_nd2nz(view_739, view_741, 128, 256, 128, D_inter_sh);
                                    }
                                    const Tensor<bfloat16_t, Position::L1> view_742 = l1_w1.slot[1][32768];
                                    if (cmp_243) {
                                        const int32_t k_off_38 = kb1_3 * 256;
                                        const GMTensor<bfloat16_t> view_743 =
                                            w_sh_fc2[((col1_1 * D_inter_sh) + k_off_38)];
                                        gm_to_l1_nd2nz(view_742, view_743, 128, 256, 128, D_inter_sh);
                                    } else {
                                        const int32_t k_off_39 = (kb1_3 - n_sh_k256) * 256;
                                        const GMTensor<bfloat16_t> view_744 = w_mod_fc2[(
                                            ((mod_id_65 * (D_hidden_sh * D_inter_sh)) + (col1_1 * D_inter_sh)) +
                                            k_off_39)];
                                        gm_to_l1_nd2nz(view_742, view_744, 128, 256, 128, D_inter_sh);
                                    }
                                    ev_w1_ready.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_1101 = l1_x.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> slot_1102 = l1_w1.slot[0];
                                    ev_w0_ready.wait();
                                    ev_x0_ready.wait();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1103 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_745 = l1_x.slot[0];
                                    l1_to_l0<false>(slot_1103, view_745, 128, 512, 128, 128);
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1104 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_746 = l1_w1.slot[0];
                                    l1_to_l0<false>(slot_1104, view_746, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const bool cmp_245 = is_first_kb_7 != 0;
                                    if (cmp_245) {
                                        const Tensor<bfloat16_t, Position::L0A> slot_1105 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_1106 = l0b.slot[0];
                                        mmad(l0c0, slot_1105, slot_1106, 128, 128, 128, true);
                                    } else {
                                        const Tensor<bfloat16_t, Position::L0A> slot_1107 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_1108 = l0b.slot[0];
                                        mmad(l0c0, slot_1107, slot_1108, 128, 128, 128, false);
                                    }
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1109 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_747 = l1_w1.slot[0][32768];
                                    l1_to_l0<false>(slot_1109, view_747, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    if (cmp_245) {
                                        const Tensor<bfloat16_t, Position::L0A> slot_1110 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_1111 = l0b.slot[1];
                                        mmad(l0c1, slot_1110, slot_1111, 128, 128, 128, true);
                                    } else {
                                        const Tensor<bfloat16_t, Position::L0A> slot_1112 = l0a.slot[0];
                                        const Tensor<bfloat16_t, Position::L0B> slot_1113 = l0b.slot[1];
                                        mmad(l0c1, slot_1112, slot_1113, 128, 128, 128, false);
                                    }
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1114 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_748 = l1_x.slot[0][16384];
                                    l1_to_l0<false>(slot_1114, view_748, 128, 512, 128, 128);
                                    ev_x0_valid.set();
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1115 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_749 = l1_w1.slot[0][16384];
                                    l1_to_l0<false>(slot_1115, view_749, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1116 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1117 = l0b.slot[0];
                                    mmad(l0c0, slot_1116, slot_1117, 128, 128, 128, false);
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1118 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_750 = l1_w1.slot[0][49152];
                                    l1_to_l0<false>(slot_1118, view_750, 128, 512, 128, 128);
                                    ev_w0_valid.set();
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1119 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1120 = l0b.slot[1];
                                    mmad(l0c1, slot_1119, slot_1120, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_1121 = l1_x.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> slot_1122 = l1_w1.slot[0];
                                    const int32_t k2_13 = kb2_3 * 2;
                                    ev_x0_valid.wait();
                                    if (cmp_242) {
                                        set_constant_to_l1(slot_1121, (bfloat16_t)(0.0f), 4096);
                                        PipeBarrier<PIPE_MTE2>();
                                    }
                                    const Tensor<bfloat16_t, Position::L1> view_751 = l1_x.slot[0];
                                    const int32_t add_510 = ws_base_1 + k2_13;
                                    const GMTensor<bfloat16_t> view_752 = sh_ws[(add_510 * 16384)];
                                    gm_to_l1_nd2nz(view_751, view_752, vm_66, 128, 128, 128);
                                    const Tensor<bfloat16_t, Position::L1> view_753 = l1_x.slot[0][16384];
                                    const GMTensor<bfloat16_t> view_754 = sh_ws[((add_510 + 1) * 16384)];
                                    gm_to_l1_nd2nz(view_753, view_754, vm_66, 128, 128, 128);
                                    ev_x0_ready.set();
                                    ev_w0_valid.wait();
                                    const Tensor<bfloat16_t, Position::L1> view_755 = l1_w1.slot[0];
                                    const bool cmp_248 = kb2_3 < n_sh_k256;
                                    if (cmp_248) {
                                        const int32_t k_off_40 = kb2_3 * 256;
                                        const GMTensor<bfloat16_t> view_756 =
                                            w_sh_fc2[((col0_1 * D_inter_sh) + k_off_40)];
                                        gm_to_l1_nd2nz(view_755, view_756, 128, 256, 128, D_inter_sh);
                                    } else {
                                        const int32_t k_off_41 = (kb2_3 - n_sh_k256) * 256;
                                        const GMTensor<bfloat16_t> view_757 = w_mod_fc2[(
                                            ((mod_id_65 * (D_hidden_sh * D_inter_sh)) + (col0_1 * D_inter_sh)) +
                                            k_off_41)];
                                        gm_to_l1_nd2nz(view_755, view_757, 128, 256, 128, D_inter_sh);
                                    }
                                    const Tensor<bfloat16_t, Position::L1> view_758 = l1_w1.slot[0][32768];
                                    if (cmp_248) {
                                        const int32_t k_off_42 = kb2_3 * 256;
                                        const GMTensor<bfloat16_t> view_759 =
                                            w_sh_fc2[((col1_1 * D_inter_sh) + k_off_42)];
                                        gm_to_l1_nd2nz(view_758, view_759, 128, 256, 128, D_inter_sh);
                                    } else {
                                        const int32_t k_off_43 = (kb2_3 - n_sh_k256) * 256;
                                        const GMTensor<bfloat16_t> view_760 = w_mod_fc2[(
                                            ((mod_id_65 * (D_hidden_sh * D_inter_sh)) + (col1_1 * D_inter_sh)) +
                                            k_off_43)];
                                        gm_to_l1_nd2nz(view_758, view_760, 128, 256, 128, D_inter_sh);
                                    }
                                    ev_w0_ready.set();
                                    const Tensor<bfloat16_t, Position::L1> slot_1123 = l1_x.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> slot_1124 = l1_w1.slot[1];
                                    ev_w1_ready.wait();
                                    ev_x1_ready.wait();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1125 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_761 = l1_x.slot[1];
                                    l1_to_l0<false>(slot_1125, view_761, 128, 512, 128, 128);
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1126 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_762 = l1_w1.slot[1];
                                    l1_to_l0<false>(slot_1126, view_762, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1127 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1128 = l0b.slot[0];
                                    mmad(l0c0, slot_1127, slot_1128, 128, 128, 128, false);
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1129 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_763 = l1_w1.slot[1][32768];
                                    l1_to_l0<false>(slot_1129, view_763, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1130 = l0a.slot[0];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1131 = l0b.slot[1];
                                    mmad(l0c1, slot_1130, slot_1131, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                    ev_l0a_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1132 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_764 = l1_x.slot[1][16384];
                                    l1_to_l0<false>(slot_1132, view_764, 128, 512, 128, 128);
                                    ev_x1_valid.set();
                                    ev_l0a_ready.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1133 = l0b.slot[0];
                                    const Tensor<bfloat16_t, Position::L1> view_765 = l1_w1.slot[1][16384];
                                    l1_to_l0<false>(slot_1133, view_765, 128, 512, 128, 128);
                                    ev_l0b_ready.set();
                                    ev_l0a_ready.wait();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1134 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1135 = l0b.slot[0];
                                    mmad(l0c0, slot_1134, slot_1135, 128, 128, 128, false);
                                    ev_l0b_valid.set();
                                    ev_l0b_valid.wait();
                                    const Tensor<bfloat16_t, Position::L0B> slot_1136 = l0b.slot[1];
                                    const Tensor<bfloat16_t, Position::L1> view_766 = l1_w1.slot[1][49152];
                                    l1_to_l0<false>(slot_1136, view_766, 128, 512, 128, 128);
                                    ev_w1_valid.set();
                                    ev_l0b_ready.set();
                                    ev_l0b_ready.wait();
                                    const Tensor<bfloat16_t, Position::L0A> slot_1137 = l0a.slot[1];
                                    const Tensor<bfloat16_t, Position::L0B> slot_1138 = l0b.slot[1];
                                    mmad(l0c1, slot_1137, slot_1138, 128, 128, 128, false);
                                    ev_l0a_valid.set();
                                    ev_l0b_valid.set();
                                }
                                const Tensor<bfloat16_t, Position::L1> slot_1139 = l1_x.slot[0];
                                const Tensor<bfloat16_t, Position::L1> slot_1140 = l1_w1.slot[0];
                                ev_w0_ready.wait();
                                ev_x0_ready.wait();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1141 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_767 = l1_x.slot[0];
                                l1_to_l0<false>(slot_1141, view_767, 128, 512, 128, 128);
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_1142 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_768 = l1_w1.slot[0];
                                l1_to_l0<false>(slot_1142, view_768, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1143 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_1144 = l0b.slot[0];
                                mmad(l0c0, slot_1143, slot_1144, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_1145 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_769 = l1_w1.slot[0][32768];
                                l1_to_l0<false>(slot_1145, view_769, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1146 = l0a.slot[0];
                                const Tensor<bfloat16_t, Position::L0B> slot_1147 = l0b.slot[1];
                                mmad(l0c1, slot_1146, slot_1147, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                                ev_l0a_valid.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1148 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_770 = l1_x.slot[0][16384];
                                l1_to_l0<false>(slot_1148, view_770, 128, 512, 128, 128);
                                ev_x0_valid.set();
                                ev_l0a_ready.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_1149 = l0b.slot[0];
                                const Tensor<bfloat16_t, Position::L1> view_771 = l1_w1.slot[0][16384];
                                l1_to_l0<false>(slot_1149, view_771, 128, 512, 128, 128);
                                ev_l0b_ready.set();
                                ev_l0a_ready.wait();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1150 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_1151 = l0b.slot[0];
                                mmad(l0c0, slot_1150, slot_1151, 128, 128, 128, false);
                                ev_l0b_valid.set();
                                ev_l0b_valid.wait();
                                const Tensor<bfloat16_t, Position::L0B> slot_1152 = l0b.slot[1];
                                const Tensor<bfloat16_t, Position::L1> view_772 = l1_w1.slot[0][49152];
                                l1_to_l0<false>(slot_1152, view_772, 128, 512, 128, 128);
                                ev_w0_valid.set();
                                ev_l0b_ready.set();
                                ev_l0b_ready.wait();
                                const Tensor<bfloat16_t, Position::L0A> slot_1153 = l0a.slot[1];
                                const Tensor<bfloat16_t, Position::L0B> slot_1154 = l0b.slot[1];
                                mmad(l0c1, slot_1153, slot_1154, 128, 128, 128, false);
                                ev_l0a_valid.set();
                                ev_l0b_valid.set();
                            }
                        }
                        ev_c0_ready.set();
                        ev_c1_ready.set();
                        ev_c0_ready.wait();
                        const int64_t add_521 = r_64 + vm_66;
                        const GMTensor<bfloat16_t> view_773 = out_shared[((r_64 * D_hidden_sh) + col0_1)];
                        l0c_to_gm_nz2nd(
                            view_773, l0c0, vm_66, 128, D_hidden_sh, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c0_valid.set();
                        ev_c1_ready.wait();
                        const GMTensor<bfloat16_t> view_774 = out_shared[((r_64 * D_hidden_sh) + col1_1)];
                        l0c_to_gm_nz2nd(
                            view_774, l0c1, vm_66, 128, D_hidden_sh, 128, false, 0.0f, 0, false, false, 4, 0, false);
                        ev_c1_valid.set();
                    }
                }
            }
        }
    }
    WAIT_VEC<PIPE_S>(1);
    WAIT_VEC<PIPE_S>(1);
    return;
}

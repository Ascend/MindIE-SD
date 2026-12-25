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

__aicore__ inline void local_moe_ffn_bf16_cube(GM_ADDR x_flat_, GM_ADDR topk_indices_, GM_ADDR topk_probs_,
    GM_ADDR w_gate_, GM_ADDR w_up_, GM_ADDR w_down_, GM_ADDR x_shared_, GM_ADDR w_sh_fc1_, GM_ADDR w_sh_fc2_,
    GM_ADDR w_mod_fc1_, GM_ADDR w_mod_fc2_, GM_ADDR sorted_output_, GM_ADDR sh_ws_, GM_ADDR bucket_e_,
    GM_ADDR bucket_row_, GM_ADDR sorted_token_row_, GM_ADDR row_to_sorted_pos_, GM_ADDR tile_sched_, GM_ADDR meta_out_,
    GM_ADDR out_routed_, GM_ADDR out_shared_, int32_t G, int32_t V, int32_t G2_tile_m, int32_t G4_2tile_m,
    int32_t G2_hrows, int32_t H, int32_t S, int32_t E_per_h, int32_t Eh_pad, int32_t VH, int32_t E_pad, int32_t S_six,
    int32_t S_pad_six, int32_t B_cap, int32_t N_cap, int32_t T_cap, int32_t H_dhead, int32_t R, int32_t E, int32_t M_sh,
    int32_t M0, int32_t M1, int32_t M2, int32_t M_max, int32_t SH_WS_SLOTS, int32_t has_mod, GM_ADDR workspace) {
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
    GMTensor<int32_t> bucket_e((__gm__ int32_t *)bucket_e_);
    GMTensor<int32_t> bucket_row((__gm__ int32_t *)bucket_row_);
    GMTensor<int32_t> sorted_token_row((__gm__ int32_t *)sorted_token_row_);
    GMTensor<int32_t> row_to_sorted_pos((__gm__ int32_t *)row_to_sorted_pos_);
    GMTensor<int32_t> tile_sched((__gm__ int32_t *)tile_sched_);
    GMTensor<int32_t> meta_out((__gm__ int32_t *)meta_out_);
    GMTensor<bfloat16_t> out_routed((__gm__ bfloat16_t *)out_routed_);
    GMTensor<bfloat16_t> out_shared((__gm__ bfloat16_t *)out_shared_);
    const int32_t gid = GetCubeIdx(); // #1
    const Tensor<bfloat16_t, Position::L1> l1_x0((uint64_t)(0)); // #6
    const Tensor<bfloat16_t, Position::L1> l1_x1((uint64_t)(65536)); // #7
    const Buff<bfloat16_t, Position::L1, 2> l1_w1((uint64_t)(131072), (uint64_t)(65536)); // #8
    const Buff<bfloat16_t, Position::L1, 2> l1_h0((uint64_t)(262144), (uint64_t)(32768)); // #9
    const Buff<bfloat16_t, Position::L1, 2> l1_h1((uint64_t)(327680), (uint64_t)(32768)); // #10
    const Buff<bfloat16_t, Position::L1, 2> l1_w2((uint64_t)(393216), (uint64_t)(65536)); // #11
    const Tensor<bfloat16_t, Position::L1> sh_l1_wg1 = l1_w2.slot[0]; // #12
    const Tensor<bfloat16_t, Position::L1> sh_l1_wu1 = l1_w2.slot[1]; // #13
    const Tensor<bfloat16_t, Position::L1> sh_l1_wd2 = l1_w2.slot[0]; // #14
    const Tensor<bfloat16_t, Position::L1> sh_l1_wd3 = l1_w2.slot[1]; // #15
    const Buff<bfloat16_t, Position::L0A, 2> l0a((uint64_t)(0), (uint64_t)(32768)); // #16
    const Buff<bfloat16_t, Position::L0B, 2> l0b((uint64_t)(0), (uint64_t)(32768)); // #17
    const Tensor<float, Position::L0C> l0c0((uint64_t)(0)); // #18
    const Tensor<float, Position::L0C> l0c1((uint64_t)(65536)); // #19
    const Tensor<float, Position::L0C> l0c2((uint64_t)(131072)); // #20
    const Tensor<float, Position::L0C> l0c3((uint64_t)(196608)); // #21
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_g((uint64_t)(0), (uint64_t)(32768)); // #22
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_u((uint64_t)(66048), (uint64_t)(32768)); // #24
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 4> ev_x_ready; // #32
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 4> ev_x_valid; // #33
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 2> ev_w1g_ready; // #34
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 2> ev_w1g_valid; // #35
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 3> ev_w1u_ready; // #36
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 3> ev_w1u_valid; // #37
    DEvent<PIPE_MTE2, PIPE_MTE1, 0, 0, 1> ev_hw2_ready; // #38
    DEvent<PIPE_MTE1, PIPE_MTE2, 2, 0, 1> ev_hw2_valid; // #39
    DEvent<PIPE_MTE1, PIPE_M, 0, 0, 1> ev_l0a_ready; // #40
    DEvent<PIPE_M, PIPE_MTE1, 2, 0, 1> ev_l0a_valid; // #41
    DEvent<PIPE_MTE1, PIPE_M, 0, 2, 3> ev_l0b_ready; // #42
    DEvent<PIPE_M, PIPE_MTE1, 2, 2, 3> ev_l0b_valid; // #43
    SEvent<PIPE_M, PIPE_FIX, 0, 0> ev_c0_ready; // #44
    SEvent<PIPE_FIX, PIPE_M, 1, 0> ev_c0_valid; // #45
    SEvent<PIPE_M, PIPE_FIX, 0, 1> ev_c1_ready; // #46
    SEvent<PIPE_FIX, PIPE_M, 1, 1> ev_c1_valid; // #47
    SEvent<PIPE_M, PIPE_FIX, 0, 2> ev_c2_ready; // #48
    SEvent<PIPE_FIX, PIPE_M, 1, 2> ev_c2_valid; // #49
    SEvent<PIPE_M, PIPE_FIX, 0, 3> ev_c3_ready; // #50
    SEvent<PIPE_FIX, PIPE_M, 1, 3> ev_c3_valid; // #51
    const int32_t mul_1 = G2_tile_m * 256; // #69
    const GMTensor<bfloat16_t> x_ws((__gm__ bfloat16_t *)(workspace + (0))); // #70
    const GMTensor<bfloat16_t> h_ws((__gm__ bfloat16_t *)(workspace + (mul_1 * 2))); // #8066 #72 #71
    CUBE_READY<PIPE_MTE2>(0); // #84
    CUBE_READY<PIPE_MTE2>(0); // #84
    // sync.mutex cv id=1: the producer side; its 2 tokens are drained before the return  // #85
    CUBE_READY<PIPE_MTE2>(2); // #86
    CUBE_READY<PIPE_MTE2>(2); // #86
    const int32_t idiv_33 = M0 / 128; // #8329
    const int32_t idiv_34 = M0 % 128; // #8330
    const bool idiv_35 = idiv_34 != 0; // #8331
    const bool idiv_36 = M0 < 0; // #8332
    const bool idiv_38 = idiv_36 == false; // #8334
    const bool idiv_39 = idiv_35 && idiv_38; // #8335
    const int32_t idiv_40 = (idiv_39) ? (1) : (0); // #8336
    const int32_t t0_sh = idiv_33 + idiv_40; // #87
    const int32_t idiv_41 = M1 / 128; // #8337
    const int32_t idiv_42 = M1 % 128; // #8338
    const bool idiv_43 = idiv_42 != 0; // #8339
    const bool idiv_44 = M1 < 0; // #8340
    const bool idiv_46 = idiv_44 == false; // #8342
    const bool idiv_47 = idiv_43 && idiv_46; // #8343
    const int32_t idiv_48 = (idiv_47) ? (1) : (0); // #8344
    const int32_t t1_sh = idiv_41 + idiv_48; // #88
    const int32_t idiv_49 = M2 / 128; // #8345
    const int32_t idiv_50 = M2 % 128; // #8346
    const bool idiv_51 = idiv_50 != 0; // #8347
    const bool idiv_52 = M2 < 0; // #8348
    const bool idiv_54 = idiv_52 == false; // #8350
    const bool idiv_55 = idiv_51 && idiv_54; // #8351
    const int32_t idiv_56 = (idiv_55) ? (1) : (0); // #8352
    const int32_t t2_sh = idiv_49 + idiv_56; // #89
    const int32_t total_sh_tiles = (t0_sh + t1_sh) + t2_sh; // #90 #91
    const int32_t rgid = (G - 1) - gid; // #92 #93
    const int32_t rem_sh_tiles = Max(0, total_sh_tiles - rgid); // #94 #95
    const int32_t idiv_57 = rem_sh_tiles / G; // #8353
    const int32_t idiv_58 = rem_sh_tiles % G; // #8354
    const bool idiv_59 = idiv_58 != 0; // #8355
    const bool idiv_60 = rem_sh_tiles < 0; // #8356
    const bool idiv_61 = G < 0; // #8357
    const bool idiv_62 = idiv_60 == idiv_61; // #8358
    const bool idiv_63 = idiv_59 && idiv_62; // #8359
    const int32_t idiv_64 = (idiv_63) ? (1) : (0); // #8360
    const int32_t my_sh_tiles = idiv_57 + idiv_64; // #96
    const int32_t idiv_65 = my_sh_tiles / 2; // #8361
    const int32_t idiv_66 = my_sh_tiles % 2; // #8362
    const bool idiv_67 = idiv_66 != 0; // #8363
    const bool idiv_68 = my_sh_tiles < 0; // #8364
    const bool idiv_70 = idiv_68 == false; // #8366
    const bool idiv_71 = idiv_67 && idiv_70; // #8367
    const int32_t idiv_72 = (idiv_71) ? (1) : (0); // #8368
    const int32_t n_sh_waves = idiv_65 + idiv_72; // #97
    const bool cmp = has_mod != 0; // #98
    int32_t n_sh_stripes_state = 0; // #7244
    if (cmp) { // #101
        n_sh_stripes_state = 20; // #7245
    } else {
        n_sh_stripes_state = 10; // #7246
    }
    const int32_t n_sh_stripes = (int32_t)(n_sh_stripes_state); // #7247
    if (my_sh_tiles > 0) { // #108 #1514
        int32_t gu_beat_0a_7_state = 0; // #7252
        for (int32_t w_sh = 0; w_sh < n_sh_waves; w_sh += 1) { // #7376
            const int32_t gu_beat_0a_carry = (int32_t)(gu_beat_0a_7_state); // #7253
            const int32_t m0_idx = w_sh * 2; // #109
            const int32_t m1_idx = m0_idx + 1; // #110
            const int32_t rgid_1 = (G - 1) - gid; // #111 #112
            const int32_t sh_tid = rgid_1 + (m0_idx * G); // #113 #114
            const bool cmp_3 = sh_tid < t0_sh; // #118
            int32_t mod_id_5_state = 0; // #7254
            int32_t row_start_5_state = 0; // #7255
            int32_t vm_5_state = 0; // #7256
            if (cmp_3) { // #147
                const int32_t row_start_1 = sh_tid * 128; // #120
                const int32_t vm_1 = Min(128, M0 - row_start_1); // #121 #122
                mod_id_5_state = 0; // #7257
                row_start_5_state = row_start_1; // #7258
                vm_5_state = vm_1; // #7259
            } else {
                const bool cmp_4 = sh_tid < (t0_sh + t1_sh); // #123 #124
                int32_t mod_id_4_state = 0; // #7260
                int32_t row_start_4_state = 0; // #7261
                int32_t vm_4_state = 0; // #7262
                if (cmp_4) { // #144
                    const int32_t local_t = sh_tid - t0_sh; // #126
                    const int32_t row_start_2 = M0 + (local_t * 128); // #127 #128
                    const int32_t vm_2 = Min(128, (M0 + M1) - row_start_2); // #129 #130 #131
                    mod_id_4_state = 1; // #7263
                    row_start_4_state = row_start_2; // #7264
                    vm_4_state = vm_2; // #7265
                } else {
                    const int32_t local_t_1 = (sh_tid - t0_sh) - t1_sh; // #133 #134
                    const int32_t add_3 = M0 + M1; // #135
                    const int32_t row_start_3 = add_3 + (local_t_1 * 128); // #136 #137
                    const int32_t vm_3 = Min(128, (add_3 + M2) - row_start_3); // #139 #140 #141
                    mod_id_4_state = 2; // #7266
                    row_start_4_state = row_start_3; // #7267
                    vm_4_state = vm_3; // #7268
                }
                const int32_t mod_id_4 = (int32_t)(mod_id_4_state); // #7269
                const int32_t row_start_4 = (int32_t)(row_start_4_state); // #7270
                const int32_t vm_4 = (int32_t)(vm_4_state); // #7271
                mod_id_5_state = mod_id_4; // #7272
                row_start_5_state = row_start_4; // #7273
                vm_5_state = vm_4; // #7274
            }
            const int32_t mod_id_5 = (int32_t)(mod_id_5_state); // #7275
            const int32_t row_start_5 = (int32_t)(row_start_5_state); // #7276
            const int32_t vm_5 = (int32_t)(vm_5_state); // #7277
            const bool cmp_5 = m1_idx < my_sh_tiles; // #152
            int32_t can_pair_5_state = 0; // #7278
            int32_t row_start1_1_state = 0; // #7279
            int32_t vm_sh1_1_state = 0; // #7280
            if (cmp_5) { // #202
                const int32_t sh_tid_1 = rgid_1 + (m1_idx * G); // #155 #156
                const bool cmp_6 = sh_tid_1 < t0_sh; // #160
                int32_t mod_id_11_state = 0; // #7281
                int32_t row_start_11_state = 0; // #7282
                int32_t vm_11_state = 0; // #7283
                if (cmp_6) { // #189
                    const int32_t row_start_7 = sh_tid_1 * 128; // #162
                    const int32_t vm_7 = Min(128, M0 - row_start_7); // #163 #164
                    mod_id_11_state = 0; // #7284
                    row_start_11_state = row_start_7; // #7285
                    vm_11_state = vm_7; // #7286
                } else {
                    const bool cmp_7 = sh_tid_1 < (t0_sh + t1_sh); // #165 #166
                    int32_t mod_id_10_state = 0; // #7287
                    int32_t row_start_10_state = 0; // #7288
                    int32_t vm_10_state = 0; // #7289
                    if (cmp_7) { // #186
                        const int32_t local_t_2 = sh_tid_1 - t0_sh; // #168
                        const int32_t row_start_8 = M0 + (local_t_2 * 128); // #169 #170
                        const int32_t vm_8 = Min(128, (M0 + M1) - row_start_8); // #171 #172 #173
                        mod_id_10_state = 1; // #7290
                        row_start_10_state = row_start_8; // #7291
                        vm_10_state = vm_8; // #7292
                    } else {
                        const int32_t local_t_3 = (sh_tid_1 - t0_sh) - t1_sh; // #175 #176
                        const int32_t add_8 = M0 + M1; // #177
                        const int32_t row_start_9 = add_8 + (local_t_3 * 128); // #178 #179
                        const int32_t vm_9 = Min(128, (add_8 + M2) - row_start_9); // #181 #182 #183
                        mod_id_10_state = 2; // #7293
                        row_start_10_state = row_start_9; // #7294
                        vm_10_state = vm_9; // #7295
                    }
                    const int32_t mod_id_10 = (int32_t)(mod_id_10_state); // #7296
                    const int32_t row_start_10 = (int32_t)(row_start_10_state); // #7297
                    const int32_t vm_10 = (int32_t)(vm_10_state); // #7298
                    mod_id_11_state = mod_id_10; // #7299
                    row_start_11_state = row_start_10; // #7300
                    vm_11_state = vm_10; // #7301
                }
                const int32_t mod_id_11 = (int32_t)(mod_id_11_state); // #7302
                const int32_t row_start_11 = (int32_t)(row_start_11_state); // #7303
                const int32_t vm_11 = (int32_t)(vm_11_state); // #7304
                const bool cmp_8 = has_mod == 0; // #190
                int32_t can_pair_4_state = 0; // #7305
                if (cmp_8) { // #199
                    can_pair_4_state = 1; // #7306
                } else {
                    const bool cmp_9 = mod_id_5 == mod_id_11; // #192
                    int32_t can_pair_3_state = 0; // #7307
                    if (cmp_9) { // #196
                        can_pair_3_state = 1; // #7308
                    } else {
                        can_pair_3_state = 0; // #7309
                    }
                    can_pair_4_state = (int32_t)(can_pair_3_state); // #7310 #7311
                }
                can_pair_5_state = (int32_t)(can_pair_4_state); // #7312 #7313
                row_start1_1_state = row_start_11; // #7314
                vm_sh1_1_state = vm_11; // #7315
            } else {
                can_pair_5_state = 0; // #7316
                row_start1_1_state = 0; // #7317
                vm_sh1_1_state = 0; // #7318
            }
            const int32_t can_pair_5 = (int32_t)(can_pair_5_state); // #7319
            const int32_t row_start1_1 = (int32_t)(row_start1_1_state); // #7320
            const int32_t vm_sh1_1 = (int32_t)(vm_sh1_1_state); // #7321
            const bool cmp_10 = can_pair_5 != 0; // #203
            int32_t gu_beat_0a_6_state = 0; // #7322
            if (cmp_10) { // #1510
                int32_t gu_beat_0a_2_state = gu_beat_0a_carry; // #7323
                for (int32_t s_sh = 0; s_sh < n_sh_stripes; s_sh += 1) { // #7331
                    const int32_t gu_beat_0a_carry_1 = (int32_t)(gu_beat_0a_2_state); // #7324
                    ev_c0_valid.wait(); // #204
                    ev_c1_valid.wait(); // #205
                    ev_c2_valid.wait(); // #206
                    ev_c3_valid.wait(); // #207
                    ev_w1g_valid.wait(); // #208
                    const bool cmp_11 = s_sh < 10; // #209
                    if (cmp_11) { // #221
                        const int32_t n_off = s_sh * 128; // #210
                        const GMTensor<bfloat16_t> view = w_sh_fc1[(n_off * 6144)]; // #213
                        gm_to_l1_nd2nz(l1_x0, view, 128, 256, 128, 6144); // #214
                    } else {
                        const int32_t sub_13 = s_sh + -10; // #215
                        const int32_t n_off_1 = sub_13 * 128; // #216
                        const GMTensor<bfloat16_t> view_1 =
                            w_mod_fc1[((mod_id_5 * 7864320) + (n_off_1 * 6144))]; // #219
                        gm_to_l1_nd2nz(l1_x0, view_1, 128, 256, 128, 6144); // #220
                    }
                    if (cmp_11) { // #234
                        const int32_t n_off_2 = s_sh * 128; // #223
                        const GMTensor<bfloat16_t> view_2 = w_sh_fc1[((n_off_2 * 6144) + 3072)]; // #226
                        gm_to_l1_nd2nz(l1_x1, view_2, 128, 256, 128, 6144); // #227
                    } else {
                        const int32_t sub_16 = s_sh + -10; // #228
                        const int32_t n_off_3 = sub_16 * 128; // #229
                        const GMTensor<bfloat16_t> view_3 =
                            w_mod_fc1[(((mod_id_5 * 7864320) + (n_off_3 * 6144)) + 3072)]; // #232
                        gm_to_l1_nd2nz(l1_x1, view_3, 128, 256, 128, 6144); // #233
                    }
                    ev_w1g_ready.set(); // #235
                    const Tensor<bfloat16_t, Position::L1> slot = l1_h0.slot[0]; // #236
                    const Tensor<bfloat16_t, Position::L1> slot_1 = l1_h1.slot[0]; // #237
                    ev_hw2_valid.wait(); // #238
                    if (vm_5 < 128) { // #239 #242
                        set_constant_to_l1(slot, (bfloat16_t)(0.0f), 1024); // #240
                        PipeBarrier<PIPE_MTE2>(); // #241
                    }
                    const GMTensor<bfloat16_t> view_4 = x_shared[(row_start_5 * 3072)]; // #245
                    gm_to_l1_nd2nz(slot, view_4, vm_5, 128, 128, 3072); // #246
                    if (vm_sh1_1 < 128) { // #247 #250
                        set_constant_to_l1(slot_1, (bfloat16_t)(0.0f), 1024); // #248
                        PipeBarrier<PIPE_MTE2>(); // #249
                    }
                    const GMTensor<bfloat16_t> view_5 = x_shared[(row_start1_1 * 3072)]; // #253
                    gm_to_l1_nd2nz(slot_1, view_5, vm_sh1_1, 128, 128, 3072); // #254
                    ev_hw2_ready.set(); // #255
                    for (int32_t kb_pair = 0; kb_pair < 5; kb_pair += 1) { // #7329
                        const int32_t k0 = kb_pair * 512; // #257
                        const int32_t k1 = k0 + 256; // #258
                        const int32_t k2 = k0 + 512; // #259
                        const bool cmp_15 = kb_pair == 0; // #260
                        int32_t is_first_kb_state = 0; // #7325
                        if (cmp_15) { // #263
                            is_first_kb_state = 1; // #7326
                        } else {
                            is_first_kb_state = 0; // #7327
                        }
                        const int32_t is_first_kb = (int32_t)(is_first_kb_state); // #7328
                        const Tensor<bfloat16_t, Position::L1> slot_2 = l1_h0.slot[1]; // #264
                        const Tensor<bfloat16_t, Position::L1> slot_3 = l1_h1.slot[1]; // #265
                        const int32_t add_17 = k0 + 128; // #266
                        ev_hw2_valid.wait(); // #267
                        const bool cmp_16 = vm_5 < 128; // #268
                        if (cmp_16) { // #271
                            set_constant_to_l1(slot_2, (bfloat16_t)(0.0f), 1024); // #269
                            PipeBarrier<PIPE_MTE2>(); // #270
                        }
                        const GMTensor<bfloat16_t> view_6 = x_shared[((row_start_5 * 3072) + add_17)]; // #276
                        gm_to_l1_nd2nz(slot_2, view_6, vm_5, 128, 128, 3072); // #277
                        const bool cmp_17 = vm_sh1_1 < 128; // #278
                        if (cmp_17) { // #281
                            set_constant_to_l1(slot_3, (bfloat16_t)(0.0f), 1024); // #279
                            PipeBarrier<PIPE_MTE2>(); // #280
                        }
                        const GMTensor<bfloat16_t> view_7 = x_shared[((row_start1_1 * 3072) + add_17)]; // #286
                        gm_to_l1_nd2nz(slot_3, view_7, vm_sh1_1, 128, 128, 3072); // #287
                        ev_hw2_ready.set(); // #288
                        ev_w1u_valid.wait(); // #289
                        const bool cmp_18 = s_sh < 10; // #290
                        if (cmp_18) { // #306
                            const int32_t n_off_4 = s_sh * 128; // #291
                            const GMTensor<bfloat16_t> view_8 = w_sh_fc1[((n_off_4 * 6144) + k1)]; // #296
                            gm_to_l1_nd2nz(sh_l1_wg1, view_8, 128, 256, 128, 6144); // #297
                        } else {
                            const int32_t sub_26 = s_sh + -10; // #298
                            const int32_t n_off_5 = sub_26 * 128; // #299
                            const GMTensor<bfloat16_t> view_9 =
                                w_mod_fc1[(((mod_id_5 * 7864320) + (n_off_5 * 6144)) + k1)]; // #304
                            gm_to_l1_nd2nz(sh_l1_wg1, view_9, 128, 256, 128, 6144); // #305
                        }
                        const int32_t add_26 = k0 + 3328; // #307
                        if (cmp_18) { // #324
                            const int32_t n_off_6 = s_sh * 128; // #309
                            const GMTensor<bfloat16_t> view_10 = w_sh_fc1[((n_off_6 * 6144) + add_26)]; // #314
                            gm_to_l1_nd2nz(sh_l1_wu1, view_10, 128, 256, 128, 6144); // #315
                        } else {
                            const int32_t sub_31 = s_sh + -10; // #316
                            const int32_t n_off_7 = sub_31 * 128; // #317
                            const GMTensor<bfloat16_t> view_11 =
                                w_mod_fc1[(((mod_id_5 * 7864320) + (n_off_7 * 6144)) + add_26)]; // #322
                            gm_to_l1_nd2nz(sh_l1_wu1, view_11, 128, 256, 128, 6144); // #323
                        }
                        ev_w1u_ready.set(); // #325
                        const Tensor<bfloat16_t, Position::L1> slot_4 = l1_h0.slot[0]; // #326
                        const Tensor<bfloat16_t, Position::L1> slot_5 = l1_h1.slot[0]; // #327
                        ev_hw2_ready.wait(); // #328
                        ev_w1g_ready.wait(); // #329
                        ev_l0a_valid.wait(); // #330
                        const Tensor<bfloat16_t, Position::L0A> slot_6 = l0a.slot[0]; // #331
                        l1_to_l0<false>(slot_6, slot_4, 128, 128, 128, 128); // #332
                        ev_l0a_ready.set(); // #333
                        ev_l0b_valid.wait(); // #334
                        const Tensor<bfloat16_t, Position::L0B> slot_7 = l0b.slot[0]; // #335
                        const Tensor<bfloat16_t, Position::L1> view_12 = l1_x0; // #336
                        l1_to_l0<false>(slot_7, view_12, 128, 256, 128, 128); // #337
                        ev_l0b_ready.set(); // #338
                        ev_l0a_ready.wait(); // #339
                        ev_l0b_ready.wait(); // #340
                        const bool cmp_20 = is_first_kb != 0; // #341
                        if (cmp_20) { // #348
                            const Tensor<bfloat16_t, Position::L0A> slot_8 = l0a.slot[0]; // #342
                            const Tensor<bfloat16_t, Position::L0B> slot_9 = l0b.slot[0]; // #343
                            mmad(l0c0, slot_8, slot_9, 128, 128, 128, true); // #344
                        } else {
                            const Tensor<bfloat16_t, Position::L0A> slot_10 = l0a.slot[0]; // #345
                            const Tensor<bfloat16_t, Position::L0B> slot_11 = l0b.slot[0]; // #346
                            mmad(l0c0, slot_10, slot_11, 128, 128, 128, false); // #347
                        }
                        ev_l0a_valid.wait(); // #349
                        const Tensor<bfloat16_t, Position::L0A> slot_12 = l0a.slot[1]; // #350
                        l1_to_l0<false>(slot_12, slot_5, 128, 128, 128, 128); // #351
                        ev_hw2_valid.set(); // #352
                        ev_l0a_ready.set(); // #353
                        ev_l0a_ready.wait(); // #354
                        if (cmp_20) { // #362
                            const Tensor<bfloat16_t, Position::L0A> slot_13 = l0a.slot[1]; // #356
                            const Tensor<bfloat16_t, Position::L0B> slot_14 = l0b.slot[0]; // #357
                            mmad(l0c2, slot_13, slot_14, 128, 128, 128, true); // #358
                        } else {
                            const Tensor<bfloat16_t, Position::L0A> slot_15 = l0a.slot[1]; // #359
                            const Tensor<bfloat16_t, Position::L0B> slot_16 = l0b.slot[0]; // #360
                            mmad(l0c2, slot_15, slot_16, 128, 128, 128, false); // #361
                        }
                        ev_l0b_valid.set(); // #363
                        ev_l0b_valid.wait(); // #364
                        const Tensor<bfloat16_t, Position::L0B> slot_17 = l0b.slot[1]; // #365
                        const Tensor<bfloat16_t, Position::L1> view_13 = l1_x1; // #366
                        l1_to_l0<false>(slot_17, view_13, 128, 256, 128, 128); // #367
                        ev_l0b_ready.set(); // #368
                        ev_l0b_ready.wait(); // #369
                        if (cmp_20) { // #385
                            const Tensor<bfloat16_t, Position::L0A> slot_18 = l0a.slot[0]; // #371
                            const Tensor<bfloat16_t, Position::L0B> slot_19 = l0b.slot[1]; // #372
                            mmad(l0c1, slot_18, slot_19, 128, 128, 128, true); // #373
                            ev_l0a_valid.set(); // #374
                            const Tensor<bfloat16_t, Position::L0A> slot_20 = l0a.slot[1]; // #375
                            const Tensor<bfloat16_t, Position::L0B> slot_21 = l0b.slot[1]; // #376
                            mmad(l0c3, slot_20, slot_21, 128, 128, 128, true); // #377
                        } else {
                            const Tensor<bfloat16_t, Position::L0A> slot_22 = l0a.slot[0]; // #378
                            const Tensor<bfloat16_t, Position::L0B> slot_23 = l0b.slot[1]; // #379
                            mmad(l0c1, slot_22, slot_23, 128, 128, 128, false); // #380
                            ev_l0a_valid.set(); // #381
                            const Tensor<bfloat16_t, Position::L0A> slot_24 = l0a.slot[1]; // #382
                            const Tensor<bfloat16_t, Position::L0B> slot_25 = l0b.slot[1]; // #383
                            mmad(l0c3, slot_24, slot_25, 128, 128, 128, false); // #384
                        }
                        ev_l0a_valid.set(); // #386
                        ev_l0b_valid.set(); // #387
                        const Tensor<bfloat16_t, Position::L1> slot_26 = l1_h0.slot[0]; // #388
                        const Tensor<bfloat16_t, Position::L1> slot_27 = l1_h1.slot[0]; // #389
                        ev_hw2_valid.wait(); // #390
                        if (cmp_16) { // #394
                            set_constant_to_l1(slot_26, (bfloat16_t)(0.0f), 1024); // #392
                            PipeBarrier<PIPE_MTE2>(); // #393
                        }
                        const int32_t add_32 = k0 + 384; // #397
                        const GMTensor<bfloat16_t> view_14 = x_shared[((row_start_5 * 3072) + k1)]; // #399
                        gm_to_l1_nd2nz(slot_26, view_14, vm_5, 128, 128, 3072); // #400
                        if (cmp_17) { // #404
                            set_constant_to_l1(slot_27, (bfloat16_t)(0.0f), 1024); // #402
                            PipeBarrier<PIPE_MTE2>(); // #403
                        }
                        const GMTensor<bfloat16_t> view_15 = x_shared[((row_start1_1 * 3072) + k1)]; // #409
                        gm_to_l1_nd2nz(slot_27, view_15, vm_sh1_1, 128, 128, 3072); // #410
                        ev_hw2_ready.set(); // #411
                        const Tensor<bfloat16_t, Position::L1> slot_28 = l1_h0.slot[1]; // #412
                        const Tensor<bfloat16_t, Position::L1> slot_29 = l1_h1.slot[1]; // #413
                        ev_hw2_ready.wait(); // #414
                        ev_l0a_valid.wait(); // #415
                        const Tensor<bfloat16_t, Position::L0A> slot_30 = l0a.slot[0]; // #416
                        l1_to_l0<false>(slot_30, slot_28, 128, 128, 128, 128); // #417
                        ev_l0a_ready.set(); // #418
                        ev_l0b_valid.wait(); // #419
                        const Tensor<bfloat16_t, Position::L0B> slot_31 = l0b.slot[0]; // #420
                        const Tensor<bfloat16_t, Position::L1> view_16 = l1_x0[16384]; // #421
                        l1_to_l0<false>(slot_31, view_16, 128, 256, 128, 128); // #422
                        ev_l0b_ready.set(); // #423
                        ev_l0a_ready.wait(); // #424
                        ev_l0b_ready.wait(); // #425
                        const Tensor<bfloat16_t, Position::L0A> slot_32 = l0a.slot[0]; // #426
                        const Tensor<bfloat16_t, Position::L0B> slot_33 = l0b.slot[0]; // #427
                        mmad(l0c0, slot_32, slot_33, 128, 128, 128, false); // #428
                        ev_l0a_valid.wait(); // #429
                        const Tensor<bfloat16_t, Position::L0A> slot_34 = l0a.slot[1]; // #430
                        l1_to_l0<false>(slot_34, slot_29, 128, 128, 128, 128); // #431
                        ev_hw2_valid.set(); // #432
                        ev_l0a_ready.set(); // #433
                        ev_l0a_ready.wait(); // #434
                        const Tensor<bfloat16_t, Position::L0A> slot_35 = l0a.slot[1]; // #435
                        const Tensor<bfloat16_t, Position::L0B> slot_36 = l0b.slot[0]; // #436
                        mmad(l0c2, slot_35, slot_36, 128, 128, 128, false); // #437
                        ev_l0b_valid.set(); // #438
                        ev_l0b_valid.wait(); // #439
                        const Tensor<bfloat16_t, Position::L0B> slot_37 = l0b.slot[1]; // #440
                        const Tensor<bfloat16_t, Position::L1> view_17 = l1_x1[16384]; // #441
                        l1_to_l0<false>(slot_37, view_17, 128, 256, 128, 128); // #442
                        ev_w1g_valid.set(); // #443
                        ev_l0b_ready.set(); // #444
                        ev_l0b_ready.wait(); // #445
                        const Tensor<bfloat16_t, Position::L0A> slot_38 = l0a.slot[0]; // #446
                        const Tensor<bfloat16_t, Position::L0B> slot_39 = l0b.slot[1]; // #447
                        mmad(l0c1, slot_38, slot_39, 128, 128, 128, false); // #448
                        ev_l0a_valid.set(); // #449
                        const Tensor<bfloat16_t, Position::L0A> slot_40 = l0a.slot[1]; // #450
                        const Tensor<bfloat16_t, Position::L0B> slot_41 = l0b.slot[1]; // #451
                        mmad(l0c3, slot_40, slot_41, 128, 128, 128, false); // #452
                        ev_l0a_valid.set(); // #453
                        ev_l0b_valid.set(); // #454
                        const Tensor<bfloat16_t, Position::L1> slot_42 = l1_h0.slot[1]; // #455
                        const Tensor<bfloat16_t, Position::L1> slot_43 = l1_h1.slot[1]; // #456
                        ev_hw2_valid.wait(); // #458
                        if (cmp_16) { // #462
                            set_constant_to_l1(slot_42, (bfloat16_t)(0.0f), 1024); // #460
                            PipeBarrier<PIPE_MTE2>(); // #461
                        }
                        const GMTensor<bfloat16_t> view_18 = x_shared[((row_start_5 * 3072) + add_32)]; // #467
                        gm_to_l1_nd2nz(slot_42, view_18, vm_5, 128, 128, 3072); // #468
                        if (cmp_17) { // #472
                            set_constant_to_l1(slot_43, (bfloat16_t)(0.0f), 1024); // #470
                            PipeBarrier<PIPE_MTE2>(); // #471
                        }
                        const GMTensor<bfloat16_t> view_19 = x_shared[((row_start1_1 * 3072) + add_32)]; // #477
                        gm_to_l1_nd2nz(slot_43, view_19, vm_sh1_1, 128, 128, 3072); // #478
                        ev_hw2_ready.set(); // #479
                        ev_w1g_valid.wait(); // #480
                        if (cmp_18) { // #497
                            const int32_t n_off_8 = s_sh * 128; // #482
                            const GMTensor<bfloat16_t> view_20 = w_sh_fc1[((n_off_8 * 6144) + k2)]; // #487
                            gm_to_l1_nd2nz(l1_x0, view_20, 128, 256, 128, 6144); // #488
                        } else {
                            const int32_t sub_44 = s_sh + -10; // #489
                            const int32_t n_off_9 = sub_44 * 128; // #490
                            const GMTensor<bfloat16_t> view_21 =
                                w_mod_fc1[(((mod_id_5 * 7864320) + (n_off_9 * 6144)) + k2)]; // #495
                            gm_to_l1_nd2nz(l1_x0, view_21, 128, 256, 128, 6144); // #496
                        }
                        const int32_t add_44 = k0 + 3584; // #498
                        if (cmp_18) { // #515
                            const int32_t n_off_10 = s_sh * 128; // #500
                            const GMTensor<bfloat16_t> view_22 = w_sh_fc1[((n_off_10 * 6144) + add_44)]; // #505
                            gm_to_l1_nd2nz(l1_x1, view_22, 128, 256, 128, 6144); // #506
                        } else {
                            const int32_t sub_49 = s_sh + -10; // #507
                            const int32_t n_off_11 = sub_49 * 128; // #508
                            const GMTensor<bfloat16_t> view_23 =
                                w_mod_fc1[(((mod_id_5 * 7864320) + (n_off_11 * 6144)) + add_44)]; // #513
                            gm_to_l1_nd2nz(l1_x1, view_23, 128, 256, 128, 6144); // #514
                        }
                        ev_w1g_ready.set(); // #516
                        const Tensor<bfloat16_t, Position::L1> slot_44 = l1_h0.slot[0]; // #517
                        const Tensor<bfloat16_t, Position::L1> slot_45 = l1_h1.slot[0]; // #518
                        ev_hw2_ready.wait(); // #519
                        ev_w1u_ready.wait(); // #520
                        ev_l0a_valid.wait(); // #521
                        const Tensor<bfloat16_t, Position::L0A> slot_46 = l0a.slot[0]; // #522
                        l1_to_l0<false>(slot_46, slot_44, 128, 128, 128, 128); // #523
                        ev_l0a_ready.set(); // #524
                        ev_l0b_valid.wait(); // #525
                        const Tensor<bfloat16_t, Position::L0B> slot_47 = l0b.slot[0]; // #526
                        const Tensor<bfloat16_t, Position::L1> view_24 = l1_w2.slot[0]; // #527
                        l1_to_l0<false>(slot_47, view_24, 128, 256, 128, 128); // #528
                        ev_l0b_ready.set(); // #529
                        ev_l0a_ready.wait(); // #530
                        ev_l0b_ready.wait(); // #531
                        const Tensor<bfloat16_t, Position::L0A> slot_48 = l0a.slot[0]; // #532
                        const Tensor<bfloat16_t, Position::L0B> slot_49 = l0b.slot[0]; // #533
                        mmad(l0c0, slot_48, slot_49, 128, 128, 128, false); // #534
                        ev_l0a_valid.wait(); // #535
                        const Tensor<bfloat16_t, Position::L0A> slot_50 = l0a.slot[1]; // #536
                        l1_to_l0<false>(slot_50, slot_45, 128, 128, 128, 128); // #537
                        ev_hw2_valid.set(); // #538
                        ev_l0a_ready.set(); // #539
                        ev_l0a_ready.wait(); // #540
                        const Tensor<bfloat16_t, Position::L0A> slot_51 = l0a.slot[1]; // #541
                        const Tensor<bfloat16_t, Position::L0B> slot_52 = l0b.slot[0]; // #542
                        mmad(l0c2, slot_51, slot_52, 128, 128, 128, false); // #543
                        ev_l0b_valid.set(); // #544
                        ev_l0b_valid.wait(); // #545
                        const Tensor<bfloat16_t, Position::L0B> slot_53 = l0b.slot[1]; // #546
                        const Tensor<bfloat16_t, Position::L1> view_25 = l1_w2.slot[1]; // #547
                        l1_to_l0<false>(slot_53, view_25, 128, 256, 128, 128); // #548
                        ev_l0b_ready.set(); // #549
                        ev_l0b_ready.wait(); // #550
                        const Tensor<bfloat16_t, Position::L0A> slot_54 = l0a.slot[0]; // #551
                        const Tensor<bfloat16_t, Position::L0B> slot_55 = l0b.slot[1]; // #552
                        mmad(l0c1, slot_54, slot_55, 128, 128, 128, false); // #553
                        ev_l0a_valid.set(); // #554
                        const Tensor<bfloat16_t, Position::L0A> slot_56 = l0a.slot[1]; // #555
                        const Tensor<bfloat16_t, Position::L0B> slot_57 = l0b.slot[1]; // #556
                        mmad(l0c3, slot_56, slot_57, 128, 128, 128, false); // #557
                        ev_l0a_valid.set(); // #558
                        ev_l0b_valid.set(); // #559
                        const Tensor<bfloat16_t, Position::L1> slot_58 = l1_h0.slot[0]; // #560
                        const Tensor<bfloat16_t, Position::L1> slot_59 = l1_h1.slot[0]; // #561
                        ev_hw2_valid.wait(); // #562
                        if (cmp_16) { // #566
                            set_constant_to_l1(slot_58, (bfloat16_t)(0.0f), 1024); // #564
                            PipeBarrier<PIPE_MTE2>(); // #565
                        }
                        const GMTensor<bfloat16_t> view_26 = x_shared[((row_start_5 * 3072) + k2)]; // #571
                        gm_to_l1_nd2nz(slot_58, view_26, vm_5, 128, 128, 3072); // #572
                        if (cmp_17) { // #576
                            set_constant_to_l1(slot_59, (bfloat16_t)(0.0f), 1024); // #574
                            PipeBarrier<PIPE_MTE2>(); // #575
                        }
                        const GMTensor<bfloat16_t> view_27 = x_shared[((row_start1_1 * 3072) + k2)]; // #581
                        gm_to_l1_nd2nz(slot_59, view_27, vm_sh1_1, 128, 128, 3072); // #582
                        ev_hw2_ready.set(); // #583
                        const Tensor<bfloat16_t, Position::L1> slot_60 = l1_h0.slot[1]; // #584
                        const Tensor<bfloat16_t, Position::L1> slot_61 = l1_h1.slot[1]; // #585
                        ev_hw2_ready.wait(); // #586
                        ev_l0a_valid.wait(); // #587
                        const Tensor<bfloat16_t, Position::L0A> slot_62 = l0a.slot[0]; // #588
                        l1_to_l0<false>(slot_62, slot_60, 128, 128, 128, 128); // #589
                        ev_l0a_ready.set(); // #590
                        ev_l0b_valid.wait(); // #591
                        const Tensor<bfloat16_t, Position::L0B> slot_63 = l0b.slot[0]; // #592
                        const Tensor<bfloat16_t, Position::L1> view_28 = l1_w2.slot[0][16384]; // #593
                        l1_to_l0<false>(slot_63, view_28, 128, 256, 128, 128); // #594
                        ev_l0b_ready.set(); // #595
                        ev_l0a_ready.wait(); // #596
                        ev_l0b_ready.wait(); // #597
                        const Tensor<bfloat16_t, Position::L0A> slot_64 = l0a.slot[0]; // #598
                        const Tensor<bfloat16_t, Position::L0B> slot_65 = l0b.slot[0]; // #599
                        mmad(l0c0, slot_64, slot_65, 128, 128, 128, false); // #600
                        ev_l0a_valid.wait(); // #601
                        const Tensor<bfloat16_t, Position::L0A> slot_66 = l0a.slot[1]; // #602
                        l1_to_l0<false>(slot_66, slot_61, 128, 128, 128, 128); // #603
                        ev_hw2_valid.set(); // #604
                        ev_l0a_ready.set(); // #605
                        ev_l0a_ready.wait(); // #606
                        const Tensor<bfloat16_t, Position::L0A> slot_67 = l0a.slot[1]; // #607
                        const Tensor<bfloat16_t, Position::L0B> slot_68 = l0b.slot[0]; // #608
                        mmad(l0c2, slot_67, slot_68, 128, 128, 128, false); // #609
                        ev_l0b_valid.set(); // #610
                        ev_l0b_valid.wait(); // #611
                        const Tensor<bfloat16_t, Position::L0B> slot_69 = l0b.slot[1]; // #612
                        const Tensor<bfloat16_t, Position::L1> view_29 = l1_w2.slot[1][16384]; // #613
                        l1_to_l0<false>(slot_69, view_29, 128, 256, 128, 128); // #614
                        ev_w1u_valid.set(); // #615
                        ev_l0b_ready.set(); // #616
                        ev_l0b_ready.wait(); // #617
                        const Tensor<bfloat16_t, Position::L0A> slot_70 = l0a.slot[0]; // #618
                        const Tensor<bfloat16_t, Position::L0B> slot_71 = l0b.slot[1]; // #619
                        mmad(l0c1, slot_70, slot_71, 128, 128, 128, false); // #620
                        ev_l0a_valid.set(); // #621
                        const Tensor<bfloat16_t, Position::L0A> slot_72 = l0a.slot[1]; // #622
                        const Tensor<bfloat16_t, Position::L0B> slot_73 = l0b.slot[1]; // #623
                        mmad(l0c3, slot_72, slot_73, 128, 128, 128, false); // #624
                        ev_l0a_valid.set(); // #625
                        ev_l0b_valid.set(); // #626
                    }
                    const Tensor<bfloat16_t, Position::L1> slot_74 = l1_h0.slot[1]; // #629
                    const Tensor<bfloat16_t, Position::L1> slot_75 = l1_h1.slot[1]; // #630
                    ev_hw2_valid.wait(); // #631
                    const bool cmp_31 = vm_5 < 128; // #632
                    if (cmp_31) { // #635
                        set_constant_to_l1(slot_74, (bfloat16_t)(0.0f), 1024); // #633
                        PipeBarrier<PIPE_MTE2>(); // #634
                    }
                    const GMTensor<bfloat16_t> view_30 = x_shared[((row_start_5 * 3072) + 2688)]; // #638
                    gm_to_l1_nd2nz(slot_74, view_30, vm_5, 128, 128, 3072); // #639
                    const bool cmp_32 = vm_sh1_1 < 128; // #640
                    if (cmp_32) { // #643
                        set_constant_to_l1(slot_75, (bfloat16_t)(0.0f), 1024); // #641
                        PipeBarrier<PIPE_MTE2>(); // #642
                    }
                    const GMTensor<bfloat16_t> view_31 = x_shared[((row_start1_1 * 3072) + 2688)]; // #646
                    gm_to_l1_nd2nz(slot_75, view_31, vm_sh1_1, 128, 128, 3072); // #647
                    ev_hw2_ready.set(); // #648
                    ev_w1u_valid.wait(); // #649
                    const bool cmp_33 = s_sh < 10; // #650
                    if (cmp_33) { // #662
                        const int32_t n_off_12 = s_sh * 128; // #651
                        const GMTensor<bfloat16_t> view_32 = w_sh_fc1[((n_off_12 * 6144) + 2816)]; // #654
                        gm_to_l1_nd2nz(sh_l1_wg1, view_32, 128, 256, 128, 6144); // #655
                    } else {
                        const int32_t sub_59 = s_sh + -10; // #656
                        const int32_t n_off_13 = sub_59 * 128; // #657
                        const GMTensor<bfloat16_t> view_33 =
                            w_mod_fc1[(((mod_id_5 * 7864320) + (n_off_13 * 6144)) + 2816)]; // #660
                        gm_to_l1_nd2nz(sh_l1_wg1, view_33, 128, 256, 128, 6144); // #661
                    }
                    if (cmp_33) { // #675
                        const int32_t n_off_14 = s_sh * 128; // #664
                        const GMTensor<bfloat16_t> view_34 = w_sh_fc1[((n_off_14 * 6144) + 5888)]; // #667
                        gm_to_l1_nd2nz(sh_l1_wu1, view_34, 128, 256, 128, 6144); // #668
                    } else {
                        const int32_t sub_62 = s_sh + -10; // #669
                        const int32_t n_off_15 = sub_62 * 128; // #670
                        const GMTensor<bfloat16_t> view_35 =
                            w_mod_fc1[(((mod_id_5 * 7864320) + (n_off_15 * 6144)) + 5888)]; // #673
                        gm_to_l1_nd2nz(sh_l1_wu1, view_35, 128, 256, 128, 6144); // #674
                    }
                    ev_w1u_ready.set(); // #676
                    const Tensor<bfloat16_t, Position::L1> slot_76 = l1_h0.slot[0]; // #677
                    const Tensor<bfloat16_t, Position::L1> slot_77 = l1_h1.slot[0]; // #678
                    ev_hw2_ready.wait(); // #679
                    ev_w1g_ready.wait(); // #680
                    ev_l0a_valid.wait(); // #681
                    const Tensor<bfloat16_t, Position::L0A> slot_78 = l0a.slot[0]; // #682
                    l1_to_l0<false>(slot_78, slot_76, 128, 128, 128, 128); // #683
                    ev_l0a_ready.set(); // #684
                    ev_l0b_valid.wait(); // #685
                    const Tensor<bfloat16_t, Position::L0B> slot_79 = l0b.slot[0]; // #686
                    const Tensor<bfloat16_t, Position::L1> view_36 = l1_x0; // #687
                    l1_to_l0<false>(slot_79, view_36, 128, 256, 128, 128); // #688
                    ev_l0b_ready.set(); // #689
                    ev_l0a_ready.wait(); // #690
                    ev_l0b_ready.wait(); // #691
                    const Tensor<bfloat16_t, Position::L0A> slot_80 = l0a.slot[0]; // #692
                    const Tensor<bfloat16_t, Position::L0B> slot_81 = l0b.slot[0]; // #693
                    mmad(l0c0, slot_80, slot_81, 128, 128, 128, false); // #694
                    ev_l0a_valid.wait(); // #695
                    const Tensor<bfloat16_t, Position::L0A> slot_82 = l0a.slot[1]; // #696
                    l1_to_l0<false>(slot_82, slot_77, 128, 128, 128, 128); // #697
                    ev_hw2_valid.set(); // #698
                    ev_l0a_ready.set(); // #699
                    ev_l0a_ready.wait(); // #700
                    const Tensor<bfloat16_t, Position::L0A> slot_83 = l0a.slot[1]; // #701
                    const Tensor<bfloat16_t, Position::L0B> slot_84 = l0b.slot[0]; // #702
                    mmad(l0c2, slot_83, slot_84, 128, 128, 128, false); // #703
                    ev_l0b_valid.set(); // #704
                    ev_l0b_valid.wait(); // #705
                    const Tensor<bfloat16_t, Position::L0B> slot_85 = l0b.slot[1]; // #706
                    const Tensor<bfloat16_t, Position::L1> view_37 = l1_x1; // #707
                    l1_to_l0<false>(slot_85, view_37, 128, 256, 128, 128); // #708
                    ev_l0b_ready.set(); // #709
                    ev_l0b_ready.wait(); // #710
                    const Tensor<bfloat16_t, Position::L0A> slot_86 = l0a.slot[0]; // #711
                    const Tensor<bfloat16_t, Position::L0B> slot_87 = l0b.slot[1]; // #712
                    mmad(l0c1, slot_86, slot_87, 128, 128, 128, false); // #713
                    ev_l0a_valid.set(); // #714
                    const Tensor<bfloat16_t, Position::L0A> slot_88 = l0a.slot[1]; // #715
                    const Tensor<bfloat16_t, Position::L0B> slot_89 = l0b.slot[1]; // #716
                    mmad(l0c3, slot_88, slot_89, 128, 128, 128, false); // #717
                    ev_l0a_valid.set(); // #718
                    ev_l0b_valid.set(); // #719
                    const Tensor<bfloat16_t, Position::L1> slot_90 = l1_h0.slot[0]; // #720
                    const Tensor<bfloat16_t, Position::L1> slot_91 = l1_h1.slot[0]; // #721
                    ev_hw2_valid.wait(); // #722
                    if (cmp_31) { // #726
                        set_constant_to_l1(slot_90, (bfloat16_t)(0.0f), 1024); // #724
                        PipeBarrier<PIPE_MTE2>(); // #725
                    }
                    const GMTensor<bfloat16_t> view_38 = x_shared[((row_start_5 * 3072) + 2816)]; // #729
                    gm_to_l1_nd2nz(slot_90, view_38, vm_5, 128, 128, 3072); // #730
                    if (cmp_32) { // #734
                        set_constant_to_l1(slot_91, (bfloat16_t)(0.0f), 1024); // #732
                        PipeBarrier<PIPE_MTE2>(); // #733
                    }
                    const GMTensor<bfloat16_t> view_39 = x_shared[((row_start1_1 * 3072) + 2816)]; // #737
                    gm_to_l1_nd2nz(slot_91, view_39, vm_sh1_1, 128, 128, 3072); // #738
                    ev_hw2_ready.set(); // #739
                    const Tensor<bfloat16_t, Position::L1> slot_92 = l1_h0.slot[1]; // #740
                    const Tensor<bfloat16_t, Position::L1> slot_93 = l1_h1.slot[1]; // #741
                    ev_hw2_ready.wait(); // #742
                    ev_l0a_valid.wait(); // #743
                    const Tensor<bfloat16_t, Position::L0A> slot_94 = l0a.slot[0]; // #744
                    l1_to_l0<false>(slot_94, slot_92, 128, 128, 128, 128); // #745
                    ev_l0a_ready.set(); // #746
                    ev_l0b_valid.wait(); // #747
                    const Tensor<bfloat16_t, Position::L0B> slot_95 = l0b.slot[0]; // #748
                    const Tensor<bfloat16_t, Position::L1> view_40 = l1_x0[16384]; // #749
                    l1_to_l0<false>(slot_95, view_40, 128, 256, 128, 128); // #750
                    ev_l0b_ready.set(); // #751
                    ev_l0a_ready.wait(); // #752
                    ev_l0b_ready.wait(); // #753
                    const Tensor<bfloat16_t, Position::L0A> slot_96 = l0a.slot[0]; // #754
                    const Tensor<bfloat16_t, Position::L0B> slot_97 = l0b.slot[0]; // #755
                    mmad(l0c0, slot_96, slot_97, 128, 128, 128, false); // #756
                    ev_l0a_valid.wait(); // #757
                    const Tensor<bfloat16_t, Position::L0A> slot_98 = l0a.slot[1]; // #758
                    l1_to_l0<false>(slot_98, slot_93, 128, 128, 128, 128); // #759
                    ev_hw2_valid.set(); // #760
                    ev_l0a_ready.set(); // #761
                    ev_l0a_ready.wait(); // #762
                    const Tensor<bfloat16_t, Position::L0A> slot_99 = l0a.slot[1]; // #763
                    const Tensor<bfloat16_t, Position::L0B> slot_100 = l0b.slot[0]; // #764
                    mmad(l0c2, slot_99, slot_100, 128, 128, 128, false); // #765
                    ev_l0b_valid.set(); // #766
                    ev_l0b_valid.wait(); // #767
                    const Tensor<bfloat16_t, Position::L0B> slot_101 = l0b.slot[1]; // #768
                    const Tensor<bfloat16_t, Position::L1> view_41 = l1_x1[16384]; // #769
                    l1_to_l0<false>(slot_101, view_41, 128, 256, 128, 128); // #770
                    ev_w1g_valid.set(); // #771
                    ev_l0b_ready.set(); // #772
                    ev_l0b_ready.wait(); // #773
                    const Tensor<bfloat16_t, Position::L0A> slot_102 = l0a.slot[0]; // #774
                    const Tensor<bfloat16_t, Position::L0B> slot_103 = l0b.slot[1]; // #775
                    mmad(l0c1, slot_102, slot_103, 128, 128, 128, false); // #776
                    ev_l0a_valid.set(); // #777
                    const Tensor<bfloat16_t, Position::L0A> slot_104 = l0a.slot[1]; // #778
                    const Tensor<bfloat16_t, Position::L0B> slot_105 = l0b.slot[1]; // #779
                    mmad(l0c3, slot_104, slot_105, 128, 128, 128, false); // #780
                    ev_l0a_valid.set(); // #781
                    ev_l0b_valid.set(); // #782
                    const Tensor<bfloat16_t, Position::L1> slot_106 = l1_h0.slot[1]; // #783
                    const Tensor<bfloat16_t, Position::L1> slot_107 = l1_h1.slot[1]; // #784
                    ev_hw2_valid.wait(); // #785
                    if (cmp_31) { // #789
                        set_constant_to_l1(slot_106, (bfloat16_t)(0.0f), 1024); // #787
                        PipeBarrier<PIPE_MTE2>(); // #788
                    }
                    const GMTensor<bfloat16_t> view_42 = x_shared[((row_start_5 * 3072) + 2944)]; // #792
                    gm_to_l1_nd2nz(slot_106, view_42, vm_5, 128, 128, 3072); // #793
                    if (cmp_32) { // #797
                        set_constant_to_l1(slot_107, (bfloat16_t)(0.0f), 1024); // #795
                        PipeBarrier<PIPE_MTE2>(); // #796
                    }
                    const GMTensor<bfloat16_t> view_43 = x_shared[((row_start1_1 * 3072) + 2944)]; // #800
                    gm_to_l1_nd2nz(slot_107, view_43, vm_sh1_1, 128, 128, 3072); // #801
                    ev_hw2_ready.set(); // #802
                    const Tensor<bfloat16_t, Position::L1> slot_108 = l1_h0.slot[0]; // #803
                    const Tensor<bfloat16_t, Position::L1> slot_109 = l1_h1.slot[0]; // #804
                    ev_hw2_ready.wait(); // #805
                    ev_w1u_ready.wait(); // #806
                    ev_l0a_valid.wait(); // #807
                    const Tensor<bfloat16_t, Position::L0A> slot_110 = l0a.slot[0]; // #808
                    l1_to_l0<false>(slot_110, slot_108, 128, 128, 128, 128); // #809
                    ev_l0a_ready.set(); // #810
                    ev_l0b_valid.wait(); // #811
                    const Tensor<bfloat16_t, Position::L0B> slot_111 = l0b.slot[0]; // #812
                    const Tensor<bfloat16_t, Position::L1> view_44 = l1_w2.slot[0]; // #813
                    l1_to_l0<false>(slot_111, view_44, 128, 256, 128, 128); // #814
                    ev_l0b_ready.set(); // #815
                    ev_l0a_ready.wait(); // #816
                    ev_l0b_ready.wait(); // #817
                    const Tensor<bfloat16_t, Position::L0A> slot_112 = l0a.slot[0]; // #818
                    const Tensor<bfloat16_t, Position::L0B> slot_113 = l0b.slot[0]; // #819
                    mmad(l0c0, slot_112, slot_113, 128, 128, 128, false); // #820
                    ev_l0a_valid.wait(); // #821
                    const Tensor<bfloat16_t, Position::L0A> slot_114 = l0a.slot[1]; // #822
                    l1_to_l0<false>(slot_114, slot_109, 128, 128, 128, 128); // #823
                    ev_hw2_valid.set(); // #824
                    ev_l0a_ready.set(); // #825
                    ev_l0a_ready.wait(); // #826
                    const Tensor<bfloat16_t, Position::L0A> slot_115 = l0a.slot[1]; // #827
                    const Tensor<bfloat16_t, Position::L0B> slot_116 = l0b.slot[0]; // #828
                    mmad(l0c2, slot_115, slot_116, 128, 128, 128, false); // #829
                    ev_l0b_valid.set(); // #830
                    ev_l0b_valid.wait(); // #831
                    const Tensor<bfloat16_t, Position::L0B> slot_117 = l0b.slot[1]; // #832
                    const Tensor<bfloat16_t, Position::L1> view_45 = l1_w2.slot[1]; // #833
                    l1_to_l0<false>(slot_117, view_45, 128, 256, 128, 128); // #834
                    ev_l0b_ready.set(); // #835
                    ev_l0b_ready.wait(); // #836
                    const Tensor<bfloat16_t, Position::L0A> slot_118 = l0a.slot[0]; // #837
                    const Tensor<bfloat16_t, Position::L0B> slot_119 = l0b.slot[1]; // #838
                    mmad(l0c1, slot_118, slot_119, 128, 128, 128, false); // #839
                    ev_l0a_valid.set(); // #840
                    const Tensor<bfloat16_t, Position::L0A> slot_120 = l0a.slot[1]; // #841
                    const Tensor<bfloat16_t, Position::L0B> slot_121 = l0b.slot[1]; // #842
                    mmad(l0c3, slot_120, slot_121, 128, 128, 128, false); // #843
                    ev_l0a_valid.set(); // #844
                    ev_l0b_valid.set(); // #845
                    const Tensor<bfloat16_t, Position::L1> slot_122 = l1_h0.slot[1]; // #846
                    const Tensor<bfloat16_t, Position::L1> slot_123 = l1_h1.slot[1]; // #847
                    ev_hw2_ready.wait(); // #848
                    ev_l0a_valid.wait(); // #849
                    const Tensor<bfloat16_t, Position::L0A> slot_124 = l0a.slot[0]; // #850
                    l1_to_l0<false>(slot_124, slot_122, 128, 128, 128, 128); // #851
                    ev_l0a_ready.set(); // #852
                    ev_l0b_valid.wait(); // #853
                    const Tensor<bfloat16_t, Position::L0B> slot_125 = l0b.slot[0]; // #854
                    const Tensor<bfloat16_t, Position::L1> view_46 = l1_w2.slot[0][16384]; // #855
                    l1_to_l0<false>(slot_125, view_46, 128, 256, 128, 128); // #856
                    ev_l0b_ready.set(); // #857
                    ev_l0a_ready.wait(); // #858
                    ev_l0b_ready.wait(); // #859
                    const Tensor<bfloat16_t, Position::L0A> slot_126 = l0a.slot[0]; // #860
                    const Tensor<bfloat16_t, Position::L0B> slot_127 = l0b.slot[0]; // #861
                    mmad(l0c0, slot_126, slot_127, 128, 128, 128, false); // #862
                    ev_l0a_valid.wait(); // #863
                    const Tensor<bfloat16_t, Position::L0A> slot_128 = l0a.slot[1]; // #864
                    l1_to_l0<false>(slot_128, slot_123, 128, 128, 128, 128); // #865
                    ev_hw2_valid.set(); // #866
                    ev_l0a_ready.set(); // #867
                    ev_l0a_ready.wait(); // #868
                    const Tensor<bfloat16_t, Position::L0A> slot_129 = l0a.slot[1]; // #869
                    const Tensor<bfloat16_t, Position::L0B> slot_130 = l0b.slot[0]; // #870
                    mmad(l0c2, slot_129, slot_130, 128, 128, 128, false); // #871
                    ev_l0b_valid.set(); // #872
                    ev_l0b_valid.wait(); // #873
                    const Tensor<bfloat16_t, Position::L0B> slot_131 = l0b.slot[1]; // #874
                    const Tensor<bfloat16_t, Position::L1> view_47 = l1_w2.slot[1][16384]; // #875
                    l1_to_l0<false>(slot_131, view_47, 128, 256, 128, 128); // #876
                    ev_w1u_valid.set(); // #877
                    ev_l0b_ready.set(); // #878
                    ev_l0b_ready.wait(); // #879
                    const Tensor<bfloat16_t, Position::L0A> slot_132 = l0a.slot[0]; // #880
                    const Tensor<bfloat16_t, Position::L0B> slot_133 = l0b.slot[1]; // #881
                    mmad(l0c1, slot_132, slot_133, 128, 128, 128, false); // #882
                    ev_l0a_valid.set(); // #883
                    const Tensor<bfloat16_t, Position::L0A> slot_134 = l0a.slot[1]; // #884
                    const Tensor<bfloat16_t, Position::L0B> slot_135 = l0b.slot[1]; // #885
                    mmad(l0c3, slot_134, slot_135, 128, 128, 128, false); // #886
                    ev_l0a_valid.set(); // #887
                    ev_l0b_valid.set(); // #888
                    ev_c0_ready.set(); // #889
                    ev_c1_ready.set(); // #890
                    ev_c2_ready.set(); // #891
                    ev_c3_ready.set(); // #892
                    WAIT_VEC<PIPE_S>(1); // #893
                    const Tensor<bfloat16_t, Position::UB> slot_136 = ub_cv_g.get(gu_beat_0a_carry_1); // #894
                    const int32_t vm_lo = Min(vm_5, 64); // #895
                    const int32_t vm_hi = Max(vm_5 - 64, 0); // #896 #897
                    ev_c0_ready.wait(); // #898
                    const Tensor<bfloat16_t, Position::UB> view_48 = ub_cv_g.get(gu_beat_0a_carry_1); // #899
                    const Tensor<float, Position::L0C> view_49 = l0c0; // #900
                    l0c_to_ub(
                        view_48, view_49, vm_lo, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #901
                    const bool cmp_39 = vm_hi > 0; // #902
                    if (cmp_39) { // #906
                        const Tensor<bfloat16_t, Position::UB> view_50 = ub_cv_g.get(gu_beat_0a_carry_1); // #903
                        const Tensor<float, Position::L0C> view_51 = l0c0[1024]; // #904
                        l0c_to_ub(
                            view_50, view_51, vm_hi, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #905
                    }
                    ev_c0_valid.set(); // #907
                    ev_c1_ready.wait(); // #908
                    const Tensor<bfloat16_t, Position::UB> view_52 = ub_cv_g.get(gu_beat_0a_carry_1)[8192]; // #909
                    const Tensor<float, Position::L0C> view_53 = l0c1; // #910
                    l0c_to_ub(
                        view_52, view_53, vm_lo, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #911
                    if (cmp_39) { // #916
                        const Tensor<bfloat16_t, Position::UB> view_54 = ub_cv_g.get(gu_beat_0a_carry_1)[8192]; // #913
                        const Tensor<float, Position::L0C> view_55 = l0c1[1024]; // #914
                        l0c_to_ub(
                            view_54, view_55, vm_hi, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #915
                    }
                    ev_c1_valid.set(); // #917
                    const Tensor<bfloat16_t, Position::UB> slot_137 = ub_cv_u.get(gu_beat_0a_carry_1); // #918
                    const int32_t vm_lo_1 = Min(vm_sh1_1, 64); // #919
                    const int32_t vm_hi_1 = Max(vm_sh1_1 - 64, 0); // #920 #921
                    ev_c2_ready.wait(); // #922
                    const Tensor<bfloat16_t, Position::UB> view_56 = ub_cv_u.get(gu_beat_0a_carry_1); // #923
                    const Tensor<float, Position::L0C> view_57 = l0c2; // #924
                    l0c_to_ub(
                        view_56, view_57, vm_lo_1, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #925
                    const bool cmp_41 = vm_hi_1 > 0; // #926
                    if (cmp_41) { // #930
                        const Tensor<bfloat16_t, Position::UB> view_58 = ub_cv_u.get(gu_beat_0a_carry_1); // #927
                        const Tensor<float, Position::L0C> view_59 = l0c2[1024]; // #928
                        l0c_to_ub(view_58, view_59, vm_hi_1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false,
                            false); // #929
                    }
                    ev_c2_valid.set(); // #931
                    ev_c3_ready.wait(); // #932
                    const Tensor<bfloat16_t, Position::UB> view_60 = ub_cv_u.get(gu_beat_0a_carry_1)[8192]; // #933
                    const Tensor<float, Position::L0C> view_61 = l0c3; // #934
                    l0c_to_ub(
                        view_60, view_61, vm_lo_1, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #935
                    if (cmp_41) { // #940
                        const Tensor<bfloat16_t, Position::UB> view_62 = ub_cv_u.get(gu_beat_0a_carry_1)[8192]; // #937
                        const Tensor<float, Position::L0C> view_63 = l0c3[1024]; // #938
                        l0c_to_ub(view_62, view_63, vm_hi_1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false,
                            false); // #939
                    }
                    ev_c3_valid.set(); // #941
                    CUBE_READY<PIPE_FIX>(1); // #942
                    gu_beat_0a_2_state = gu_beat_0a_carry_1 + 1; // #943 #7330
                }
                gu_beat_0a_6_state = (int32_t)(gu_beat_0a_2_state); // #7332 #7333
            } else {
                const int32_t m_end = Min(m0_idx + 2, my_sh_tiles); // #946 #947
                int32_t gu_beat_0a_5_state = gu_beat_0a_carry; // #7334
                for (int32_t m_idx = m0_idx; m_idx < m_end; m_idx += 1) { // #7371
                    const int32_t gu_beat_0a_carry_2 = (int32_t)(gu_beat_0a_5_state); // #7335
                    const int32_t rgid_3 = (G - 1) - gid; // #948 #949
                    const int32_t sh_tid_2 = rgid_3 + (m_idx * G); // #950 #951
                    const bool cmp_43 = sh_tid_2 < t0_sh; // #955
                    int32_t mod_id_17_state = 0; // #7336
                    int32_t row_start_17_state = 0; // #7337
                    int32_t vm_17_state = 0; // #7338
                    if (cmp_43) { // #984
                        const int32_t row_start_13 = sh_tid_2 * 128; // #957
                        const int32_t vm_13 = Min(128, M0 - row_start_13); // #958 #959
                        mod_id_17_state = 0; // #7339
                        row_start_17_state = row_start_13; // #7340
                        vm_17_state = vm_13; // #7341
                    } else {
                        const bool cmp_44 = sh_tid_2 < (t0_sh + t1_sh); // #960 #961
                        int32_t mod_id_16_state = 0; // #7342
                        int32_t row_start_16_state = 0; // #7343
                        int32_t vm_16_state = 0; // #7344
                        if (cmp_44) { // #981
                            const int32_t local_t_4 = sh_tid_2 - t0_sh; // #963
                            const int32_t row_start_14 = M0 + (local_t_4 * 128); // #964 #965
                            const int32_t vm_14 = Min(128, (M0 + M1) - row_start_14); // #966 #967 #968
                            mod_id_16_state = 1; // #7345
                            row_start_16_state = row_start_14; // #7346
                            vm_16_state = vm_14; // #7347
                        } else {
                            const int32_t local_t_5 = (sh_tid_2 - t0_sh) - t1_sh; // #970 #971
                            const int32_t add_66 = M0 + M1; // #972
                            const int32_t row_start_15 = add_66 + (local_t_5 * 128); // #973 #974
                            const int32_t vm_15 = Min(128, (add_66 + M2) - row_start_15); // #976 #977 #978
                            mod_id_16_state = 2; // #7348
                            row_start_16_state = row_start_15; // #7349
                            vm_16_state = vm_15; // #7350
                        }
                        const int32_t mod_id_16 = (int32_t)(mod_id_16_state); // #7351
                        const int32_t row_start_16 = (int32_t)(row_start_16_state); // #7352
                        const int32_t vm_16 = (int32_t)(vm_16_state); // #7353
                        mod_id_17_state = mod_id_16; // #7354
                        row_start_17_state = row_start_16; // #7355
                        vm_17_state = vm_16; // #7356
                    }
                    const int32_t mod_id_17 = (int32_t)(mod_id_17_state); // #7357
                    const int32_t row_start_17 = (int32_t)(row_start_17_state); // #7358
                    const int32_t vm_17 = (int32_t)(vm_17_state); // #7359
                    int32_t gu_beat_0a_4_state = gu_beat_0a_carry_2; // #7360
                    for (int32_t s_sh_1 = 0; s_sh_1 < n_sh_stripes; s_sh_1 += 1) { // #7368
                        const int32_t gu_beat_0a_carry_3 = (int32_t)(gu_beat_0a_4_state); // #7361
                        ev_c0_valid.wait(); // #985
                        ev_c1_valid.wait(); // #986
                        ev_w1g_valid.wait(); // #987
                        const bool cmp_45 = s_sh_1 < 10; // #988
                        if (cmp_45) { // #1000
                            const int32_t n_off_16 = s_sh_1 * 128; // #989
                            const GMTensor<bfloat16_t> view_64 = w_sh_fc1[(n_off_16 * 6144)]; // #992
                            gm_to_l1_nd2nz(l1_x0, view_64, 128, 256, 128, 6144); // #993
                        } else {
                            const int32_t sub_76 = s_sh_1 + -10; // #994
                            const int32_t n_off_17 = sub_76 * 128; // #995
                            const GMTensor<bfloat16_t> view_65 =
                                w_mod_fc1[((mod_id_17 * 7864320) + (n_off_17 * 6144))]; // #998
                            gm_to_l1_nd2nz(l1_x0, view_65, 128, 256, 128, 6144); // #999
                        }
                        if (cmp_45) { // #1013
                            const int32_t n_off_18 = s_sh_1 * 128; // #1002
                            const GMTensor<bfloat16_t> view_66 = w_sh_fc1[((n_off_18 * 6144) + 3072)]; // #1005
                            gm_to_l1_nd2nz(l1_x1, view_66, 128, 256, 128, 6144); // #1006
                        } else {
                            const int32_t sub_79 = s_sh_1 + -10; // #1007
                            const int32_t n_off_19 = sub_79 * 128; // #1008
                            const GMTensor<bfloat16_t> view_67 =
                                w_mod_fc1[(((mod_id_17 * 7864320) + (n_off_19 * 6144)) + 3072)]; // #1011
                            gm_to_l1_nd2nz(l1_x1, view_67, 128, 256, 128, 6144); // #1012
                        }
                        ev_w1g_ready.set(); // #1014
                        const Tensor<bfloat16_t, Position::L1> slot_138 = l1_h0.slot[0]; // #1015
                        ev_hw2_valid.wait(); // #1016
                        if (vm_17 < 128) { // #1017 #1020
                            set_constant_to_l1(slot_138, (bfloat16_t)(0.0f), 1024); // #1018
                            PipeBarrier<PIPE_MTE2>(); // #1019
                        }
                        const GMTensor<bfloat16_t> view_68 = x_shared[(row_start_17 * 3072)]; // #1023
                        gm_to_l1_nd2nz(slot_138, view_68, vm_17, 128, 128, 3072); // #1024
                        ev_hw2_ready.set(); // #1025
                        for (int32_t kb_pair_1 = 0; kb_pair_1 < 5; kb_pair_1 += 1) { // #7366
                            const int32_t k0_1 = kb_pair_1 * 512; // #1027
                            const int32_t k1_1 = k0_1 + 256; // #1028
                            const int32_t k2_1 = k0_1 + 512; // #1029
                            const bool cmp_48 = kb_pair_1 == 0; // #1030
                            int32_t is_first_kb_1_state = 0; // #7362
                            if (cmp_48) { // #1033
                                is_first_kb_1_state = 1; // #7363
                            } else {
                                is_first_kb_1_state = 0; // #7364
                            }
                            const int32_t is_first_kb_1 = (int32_t)(is_first_kb_1_state); // #7365
                            const Tensor<bfloat16_t, Position::L1> slot_139 = l1_h0.slot[1]; // #1034
                            const int32_t add_74 = k0_1 + 128; // #1035
                            ev_hw2_valid.wait(); // #1036
                            const bool cmp_49 = vm_17 < 128; // #1037
                            if (cmp_49) { // #1040
                                set_constant_to_l1(slot_139, (bfloat16_t)(0.0f), 1024); // #1038
                                PipeBarrier<PIPE_MTE2>(); // #1039
                            }
                            const GMTensor<bfloat16_t> view_69 = x_shared[((row_start_17 * 3072) + add_74)]; // #1045
                            gm_to_l1_nd2nz(slot_139, view_69, vm_17, 128, 128, 3072); // #1046
                            ev_hw2_ready.set(); // #1047
                            ev_w1u_valid.wait(); // #1048
                            const bool cmp_50 = s_sh_1 < 10; // #1049
                            if (cmp_50) { // #1065
                                const int32_t n_off_20 = s_sh_1 * 128; // #1050
                                const GMTensor<bfloat16_t> view_70 = w_sh_fc1[((n_off_20 * 6144) + k1_1)]; // #1055
                                gm_to_l1_nd2nz(sh_l1_wg1, view_70, 128, 256, 128, 6144); // #1056
                            } else {
                                const int32_t sub_86 = s_sh_1 + -10; // #1057
                                const int32_t n_off_21 = sub_86 * 128; // #1058
                                const GMTensor<bfloat16_t> view_71 =
                                    w_mod_fc1[(((mod_id_17 * 7864320) + (n_off_21 * 6144)) + k1_1)]; // #1063
                                gm_to_l1_nd2nz(sh_l1_wg1, view_71, 128, 256, 128, 6144); // #1064
                            }
                            const int32_t add_81 = k0_1 + 3328; // #1066
                            if (cmp_50) { // #1083
                                const int32_t n_off_22 = s_sh_1 * 128; // #1068
                                const GMTensor<bfloat16_t> view_72 = w_sh_fc1[((n_off_22 * 6144) + add_81)]; // #1073
                                gm_to_l1_nd2nz(sh_l1_wu1, view_72, 128, 256, 128, 6144); // #1074
                            } else {
                                const int32_t sub_91 = s_sh_1 + -10; // #1075
                                const int32_t n_off_23 = sub_91 * 128; // #1076
                                const GMTensor<bfloat16_t> view_73 =
                                    w_mod_fc1[(((mod_id_17 * 7864320) + (n_off_23 * 6144)) + add_81)]; // #1081
                                gm_to_l1_nd2nz(sh_l1_wu1, view_73, 128, 256, 128, 6144); // #1082
                            }
                            ev_w1u_ready.set(); // #1084
                            const Tensor<bfloat16_t, Position::L1> slot_140 = l1_h0.slot[0]; // #1085
                            ev_hw2_ready.wait(); // #1086
                            ev_w1g_ready.wait(); // #1087
                            ev_l0a_valid.wait(); // #1088
                            const Tensor<bfloat16_t, Position::L0A> slot_141 = l0a.slot[0]; // #1089
                            l1_to_l0<false>(slot_141, slot_140, 128, 128, 128, 128); // #1090
                            ev_hw2_valid.set(); // #1091
                            ev_l0a_ready.set(); // #1092
                            ev_l0b_valid.wait(); // #1093
                            const Tensor<bfloat16_t, Position::L0B> slot_142 = l0b.slot[0]; // #1094
                            const Tensor<bfloat16_t, Position::L1> view_74 = l1_x0; // #1095
                            l1_to_l0<false>(slot_142, view_74, 128, 256, 128, 128); // #1096
                            ev_l0b_ready.set(); // #1097
                            ev_l0a_ready.wait(); // #1098
                            ev_l0b_ready.wait(); // #1099
                            const bool cmp_52 = is_first_kb_1 != 0; // #1100
                            if (cmp_52) { // #1107
                                const Tensor<bfloat16_t, Position::L0A> slot_143 = l0a.slot[0]; // #1101
                                const Tensor<bfloat16_t, Position::L0B> slot_144 = l0b.slot[0]; // #1102
                                mmad(l0c0, slot_143, slot_144, 128, 128, 128, true); // #1103
                            } else {
                                const Tensor<bfloat16_t, Position::L0A> slot_145 = l0a.slot[0]; // #1104
                                const Tensor<bfloat16_t, Position::L0B> slot_146 = l0b.slot[0]; // #1105
                                mmad(l0c0, slot_145, slot_146, 128, 128, 128, false); // #1106
                            }
                            ev_l0b_valid.set(); // #1108
                            ev_l0b_valid.wait(); // #1109
                            const Tensor<bfloat16_t, Position::L0B> slot_147 = l0b.slot[1]; // #1110
                            const Tensor<bfloat16_t, Position::L1> view_75 = l1_x1; // #1111
                            l1_to_l0<false>(slot_147, view_75, 128, 256, 128, 128); // #1112
                            ev_l0b_ready.set(); // #1113
                            ev_l0b_ready.wait(); // #1114
                            if (cmp_52) { // #1122
                                const Tensor<bfloat16_t, Position::L0A> slot_148 = l0a.slot[0]; // #1116
                                const Tensor<bfloat16_t, Position::L0B> slot_149 = l0b.slot[1]; // #1117
                                mmad(l0c1, slot_148, slot_149, 128, 128, 128, true); // #1118
                            } else {
                                const Tensor<bfloat16_t, Position::L0A> slot_150 = l0a.slot[0]; // #1119
                                const Tensor<bfloat16_t, Position::L0B> slot_151 = l0b.slot[1]; // #1120
                                mmad(l0c1, slot_150, slot_151, 128, 128, 128, false); // #1121
                            }
                            ev_l0a_valid.set(); // #1123
                            ev_l0b_valid.set(); // #1124
                            const Tensor<bfloat16_t, Position::L1> slot_152 = l1_h0.slot[0]; // #1125
                            ev_hw2_valid.wait(); // #1126
                            if (cmp_49) { // #1130
                                set_constant_to_l1(slot_152, (bfloat16_t)(0.0f), 1024); // #1128
                                PipeBarrier<PIPE_MTE2>(); // #1129
                            }
                            const int32_t add_87 = k0_1 + 384; // #1133
                            const GMTensor<bfloat16_t> view_76 = x_shared[((row_start_17 * 3072) + k1_1)]; // #1135
                            gm_to_l1_nd2nz(slot_152, view_76, vm_17, 128, 128, 3072); // #1136
                            ev_hw2_ready.set(); // #1137
                            const Tensor<bfloat16_t, Position::L1> slot_153 = l1_h0.slot[1]; // #1138
                            ev_hw2_ready.wait(); // #1139
                            ev_l0a_valid.wait(); // #1140
                            const Tensor<bfloat16_t, Position::L0A> slot_154 = l0a.slot[1]; // #1141
                            l1_to_l0<false>(slot_154, slot_153, 128, 128, 128, 128); // #1142
                            ev_hw2_valid.set(); // #1143
                            ev_l0a_ready.set(); // #1144
                            ev_l0b_valid.wait(); // #1145
                            const Tensor<bfloat16_t, Position::L0B> slot_155 = l0b.slot[0]; // #1146
                            const Tensor<bfloat16_t, Position::L1> view_77 = l1_x0[16384]; // #1147
                            l1_to_l0<false>(slot_155, view_77, 128, 256, 128, 128); // #1148
                            ev_l0b_ready.set(); // #1149
                            ev_l0a_ready.wait(); // #1150
                            ev_l0b_ready.wait(); // #1151
                            const Tensor<bfloat16_t, Position::L0A> slot_156 = l0a.slot[1]; // #1152
                            const Tensor<bfloat16_t, Position::L0B> slot_157 = l0b.slot[0]; // #1153
                            mmad(l0c0, slot_156, slot_157, 128, 128, 128, false); // #1154
                            ev_l0b_valid.set(); // #1155
                            ev_l0b_valid.wait(); // #1156
                            const Tensor<bfloat16_t, Position::L0B> slot_158 = l0b.slot[1]; // #1157
                            const Tensor<bfloat16_t, Position::L1> view_78 = l1_x1[16384]; // #1158
                            l1_to_l0<false>(slot_158, view_78, 128, 256, 128, 128); // #1159
                            ev_w1g_valid.set(); // #1160
                            ev_l0b_ready.set(); // #1161
                            ev_l0b_ready.wait(); // #1162
                            const Tensor<bfloat16_t, Position::L0A> slot_159 = l0a.slot[1]; // #1163
                            const Tensor<bfloat16_t, Position::L0B> slot_160 = l0b.slot[1]; // #1164
                            mmad(l0c1, slot_159, slot_160, 128, 128, 128, false); // #1165
                            ev_l0a_valid.set(); // #1166
                            ev_l0b_valid.set(); // #1167
                            const Tensor<bfloat16_t, Position::L1> slot_161 = l1_h0.slot[1]; // #1168
                            ev_hw2_valid.wait(); // #1170
                            if (cmp_49) { // #1174
                                set_constant_to_l1(slot_161, (bfloat16_t)(0.0f), 1024); // #1172
                                PipeBarrier<PIPE_MTE2>(); // #1173
                            }
                            const GMTensor<bfloat16_t> view_79 = x_shared[((row_start_17 * 3072) + add_87)]; // #1179
                            gm_to_l1_nd2nz(slot_161, view_79, vm_17, 128, 128, 3072); // #1180
                            ev_hw2_ready.set(); // #1181
                            ev_w1g_valid.wait(); // #1182
                            if (cmp_50) { // #1199
                                const int32_t n_off_24 = s_sh_1 * 128; // #1184
                                const GMTensor<bfloat16_t> view_80 = w_sh_fc1[((n_off_24 * 6144) + k2_1)]; // #1189
                                gm_to_l1_nd2nz(l1_x0, view_80, 128, 256, 128, 6144); // #1190
                            } else {
                                const int32_t sub_100 = s_sh_1 + -10; // #1191
                                const int32_t n_off_25 = sub_100 * 128; // #1192
                                const GMTensor<bfloat16_t> view_81 =
                                    w_mod_fc1[(((mod_id_17 * 7864320) + (n_off_25 * 6144)) + k2_1)]; // #1197
                                gm_to_l1_nd2nz(l1_x0, view_81, 128, 256, 128, 6144); // #1198
                            }
                            const int32_t add_95 = k0_1 + 3584; // #1200
                            if (cmp_50) { // #1217
                                const int32_t n_off_26 = s_sh_1 * 128; // #1202
                                const GMTensor<bfloat16_t> view_82 = w_sh_fc1[((n_off_26 * 6144) + add_95)]; // #1207
                                gm_to_l1_nd2nz(l1_x1, view_82, 128, 256, 128, 6144); // #1208
                            } else {
                                const int32_t sub_105 = s_sh_1 + -10; // #1209
                                const int32_t n_off_27 = sub_105 * 128; // #1210
                                const GMTensor<bfloat16_t> view_83 =
                                    w_mod_fc1[(((mod_id_17 * 7864320) + (n_off_27 * 6144)) + add_95)]; // #1215
                                gm_to_l1_nd2nz(l1_x1, view_83, 128, 256, 128, 6144); // #1216
                            }
                            ev_w1g_ready.set(); // #1218
                            const Tensor<bfloat16_t, Position::L1> slot_162 = l1_h0.slot[0]; // #1219
                            ev_hw2_ready.wait(); // #1220
                            ev_w1u_ready.wait(); // #1221
                            ev_l0a_valid.wait(); // #1222
                            const Tensor<bfloat16_t, Position::L0A> slot_163 = l0a.slot[0]; // #1223
                            l1_to_l0<false>(slot_163, slot_162, 128, 128, 128, 128); // #1224
                            ev_hw2_valid.set(); // #1225
                            ev_l0a_ready.set(); // #1226
                            ev_l0b_valid.wait(); // #1227
                            const Tensor<bfloat16_t, Position::L0B> slot_164 = l0b.slot[0]; // #1228
                            const Tensor<bfloat16_t, Position::L1> view_84 = l1_w2.slot[0]; // #1229
                            l1_to_l0<false>(slot_164, view_84, 128, 256, 128, 128); // #1230
                            ev_l0b_ready.set(); // #1231
                            ev_l0a_ready.wait(); // #1232
                            ev_l0b_ready.wait(); // #1233
                            const Tensor<bfloat16_t, Position::L0A> slot_165 = l0a.slot[0]; // #1234
                            const Tensor<bfloat16_t, Position::L0B> slot_166 = l0b.slot[0]; // #1235
                            mmad(l0c0, slot_165, slot_166, 128, 128, 128, false); // #1236
                            ev_l0b_valid.set(); // #1237
                            ev_l0b_valid.wait(); // #1238
                            const Tensor<bfloat16_t, Position::L0B> slot_167 = l0b.slot[1]; // #1239
                            const Tensor<bfloat16_t, Position::L1> view_85 = l1_w2.slot[1]; // #1240
                            l1_to_l0<false>(slot_167, view_85, 128, 256, 128, 128); // #1241
                            ev_l0b_ready.set(); // #1242
                            ev_l0b_ready.wait(); // #1243
                            const Tensor<bfloat16_t, Position::L0A> slot_168 = l0a.slot[0]; // #1244
                            const Tensor<bfloat16_t, Position::L0B> slot_169 = l0b.slot[1]; // #1245
                            mmad(l0c1, slot_168, slot_169, 128, 128, 128, false); // #1246
                            ev_l0a_valid.set(); // #1247
                            ev_l0b_valid.set(); // #1248
                            const Tensor<bfloat16_t, Position::L1> slot_170 = l1_h0.slot[0]; // #1249
                            ev_hw2_valid.wait(); // #1250
                            if (cmp_49) { // #1254
                                set_constant_to_l1(slot_170, (bfloat16_t)(0.0f), 1024); // #1252
                                PipeBarrier<PIPE_MTE2>(); // #1253
                            }
                            const GMTensor<bfloat16_t> view_86 = x_shared[((row_start_17 * 3072) + k2_1)]; // #1259
                            gm_to_l1_nd2nz(slot_170, view_86, vm_17, 128, 128, 3072); // #1260
                            ev_hw2_ready.set(); // #1261
                            const Tensor<bfloat16_t, Position::L1> slot_171 = l1_h0.slot[1]; // #1262
                            ev_hw2_ready.wait(); // #1263
                            ev_l0a_valid.wait(); // #1264
                            const Tensor<bfloat16_t, Position::L0A> slot_172 = l0a.slot[1]; // #1265
                            l1_to_l0<false>(slot_172, slot_171, 128, 128, 128, 128); // #1266
                            ev_hw2_valid.set(); // #1267
                            ev_l0a_ready.set(); // #1268
                            ev_l0b_valid.wait(); // #1269
                            const Tensor<bfloat16_t, Position::L0B> slot_173 = l0b.slot[0]; // #1270
                            const Tensor<bfloat16_t, Position::L1> view_87 = l1_w2.slot[0][16384]; // #1271
                            l1_to_l0<false>(slot_173, view_87, 128, 256, 128, 128); // #1272
                            ev_l0b_ready.set(); // #1273
                            ev_l0a_ready.wait(); // #1274
                            ev_l0b_ready.wait(); // #1275
                            const Tensor<bfloat16_t, Position::L0A> slot_174 = l0a.slot[1]; // #1276
                            const Tensor<bfloat16_t, Position::L0B> slot_175 = l0b.slot[0]; // #1277
                            mmad(l0c0, slot_174, slot_175, 128, 128, 128, false); // #1278
                            ev_l0b_valid.set(); // #1279
                            ev_l0b_valid.wait(); // #1280
                            const Tensor<bfloat16_t, Position::L0B> slot_176 = l0b.slot[1]; // #1281
                            const Tensor<bfloat16_t, Position::L1> view_88 = l1_w2.slot[1][16384]; // #1282
                            l1_to_l0<false>(slot_176, view_88, 128, 256, 128, 128); // #1283
                            ev_w1u_valid.set(); // #1284
                            ev_l0b_ready.set(); // #1285
                            ev_l0b_ready.wait(); // #1286
                            const Tensor<bfloat16_t, Position::L0A> slot_177 = l0a.slot[1]; // #1287
                            const Tensor<bfloat16_t, Position::L0B> slot_178 = l0b.slot[1]; // #1288
                            mmad(l0c1, slot_177, slot_178, 128, 128, 128, false); // #1289
                            ev_l0a_valid.set(); // #1290
                            ev_l0b_valid.set(); // #1291
                        }
                        const Tensor<bfloat16_t, Position::L1> slot_179 = l1_h0.slot[1]; // #1294
                        ev_hw2_valid.wait(); // #1295
                        const bool cmp_59 = vm_17 < 128; // #1296
                        if (cmp_59) { // #1299
                            set_constant_to_l1(slot_179, (bfloat16_t)(0.0f), 1024); // #1297
                            PipeBarrier<PIPE_MTE2>(); // #1298
                        }
                        const GMTensor<bfloat16_t> view_89 = x_shared[((row_start_17 * 3072) + 2688)]; // #1302
                        gm_to_l1_nd2nz(slot_179, view_89, vm_17, 128, 128, 3072); // #1303
                        ev_hw2_ready.set(); // #1304
                        ev_w1u_valid.wait(); // #1305
                        const bool cmp_60 = s_sh_1 < 10; // #1306
                        if (cmp_60) { // #1318
                            const int32_t n_off_28 = s_sh_1 * 128; // #1307
                            const GMTensor<bfloat16_t> view_90 = w_sh_fc1[((n_off_28 * 6144) + 2816)]; // #1310
                            gm_to_l1_nd2nz(sh_l1_wg1, view_90, 128, 256, 128, 6144); // #1311
                        } else {
                            const int32_t sub_112 = s_sh_1 + -10; // #1312
                            const int32_t n_off_29 = sub_112 * 128; // #1313
                            const GMTensor<bfloat16_t> view_91 =
                                w_mod_fc1[(((mod_id_17 * 7864320) + (n_off_29 * 6144)) + 2816)]; // #1316
                            gm_to_l1_nd2nz(sh_l1_wg1, view_91, 128, 256, 128, 6144); // #1317
                        }
                        if (cmp_60) { // #1331
                            const int32_t n_off_30 = s_sh_1 * 128; // #1320
                            const GMTensor<bfloat16_t> view_92 = w_sh_fc1[((n_off_30 * 6144) + 5888)]; // #1323
                            gm_to_l1_nd2nz(sh_l1_wu1, view_92, 128, 256, 128, 6144); // #1324
                        } else {
                            const int32_t sub_115 = s_sh_1 + -10; // #1325
                            const int32_t n_off_31 = sub_115 * 128; // #1326
                            const GMTensor<bfloat16_t> view_93 =
                                w_mod_fc1[(((mod_id_17 * 7864320) + (n_off_31 * 6144)) + 5888)]; // #1329
                            gm_to_l1_nd2nz(sh_l1_wu1, view_93, 128, 256, 128, 6144); // #1330
                        }
                        ev_w1u_ready.set(); // #1332
                        const Tensor<bfloat16_t, Position::L1> slot_180 = l1_h0.slot[0]; // #1333
                        ev_hw2_ready.wait(); // #1334
                        ev_w1g_ready.wait(); // #1335
                        ev_l0a_valid.wait(); // #1336
                        const Tensor<bfloat16_t, Position::L0A> slot_181 = l0a.slot[0]; // #1337
                        l1_to_l0<false>(slot_181, slot_180, 128, 128, 128, 128); // #1338
                        ev_hw2_valid.set(); // #1339
                        ev_l0a_ready.set(); // #1340
                        ev_l0b_valid.wait(); // #1341
                        const Tensor<bfloat16_t, Position::L0B> slot_182 = l0b.slot[0]; // #1342
                        const Tensor<bfloat16_t, Position::L1> view_94 = l1_x0; // #1343
                        l1_to_l0<false>(slot_182, view_94, 128, 256, 128, 128); // #1344
                        ev_l0b_ready.set(); // #1345
                        ev_l0a_ready.wait(); // #1346
                        ev_l0b_ready.wait(); // #1347
                        const Tensor<bfloat16_t, Position::L0A> slot_183 = l0a.slot[0]; // #1348
                        const Tensor<bfloat16_t, Position::L0B> slot_184 = l0b.slot[0]; // #1349
                        mmad(l0c0, slot_183, slot_184, 128, 128, 128, false); // #1350
                        ev_l0b_valid.set(); // #1351
                        ev_l0b_valid.wait(); // #1352
                        const Tensor<bfloat16_t, Position::L0B> slot_185 = l0b.slot[1]; // #1353
                        const Tensor<bfloat16_t, Position::L1> view_95 = l1_x1; // #1354
                        l1_to_l0<false>(slot_185, view_95, 128, 256, 128, 128); // #1355
                        ev_l0b_ready.set(); // #1356
                        ev_l0b_ready.wait(); // #1357
                        const Tensor<bfloat16_t, Position::L0A> slot_186 = l0a.slot[0]; // #1358
                        const Tensor<bfloat16_t, Position::L0B> slot_187 = l0b.slot[1]; // #1359
                        mmad(l0c1, slot_186, slot_187, 128, 128, 128, false); // #1360
                        ev_l0a_valid.set(); // #1361
                        ev_l0b_valid.set(); // #1362
                        const Tensor<bfloat16_t, Position::L1> slot_188 = l1_h0.slot[0]; // #1363
                        ev_hw2_valid.wait(); // #1364
                        if (cmp_59) { // #1368
                            set_constant_to_l1(slot_188, (bfloat16_t)(0.0f), 1024); // #1366
                            PipeBarrier<PIPE_MTE2>(); // #1367
                        }
                        const GMTensor<bfloat16_t> view_96 = x_shared[((row_start_17 * 3072) + 2816)]; // #1371
                        gm_to_l1_nd2nz(slot_188, view_96, vm_17, 128, 128, 3072); // #1372
                        ev_hw2_ready.set(); // #1373
                        const Tensor<bfloat16_t, Position::L1> slot_189 = l1_h0.slot[1]; // #1374
                        ev_hw2_ready.wait(); // #1375
                        ev_l0a_valid.wait(); // #1376
                        const Tensor<bfloat16_t, Position::L0A> slot_190 = l0a.slot[1]; // #1377
                        l1_to_l0<false>(slot_190, slot_189, 128, 128, 128, 128); // #1378
                        ev_hw2_valid.set(); // #1379
                        ev_l0a_ready.set(); // #1380
                        ev_l0b_valid.wait(); // #1381
                        const Tensor<bfloat16_t, Position::L0B> slot_191 = l0b.slot[0]; // #1382
                        const Tensor<bfloat16_t, Position::L1> view_97 = l1_x0[16384]; // #1383
                        l1_to_l0<false>(slot_191, view_97, 128, 256, 128, 128); // #1384
                        ev_l0b_ready.set(); // #1385
                        ev_l0a_ready.wait(); // #1386
                        ev_l0b_ready.wait(); // #1387
                        const Tensor<bfloat16_t, Position::L0A> slot_192 = l0a.slot[1]; // #1388
                        const Tensor<bfloat16_t, Position::L0B> slot_193 = l0b.slot[0]; // #1389
                        mmad(l0c0, slot_192, slot_193, 128, 128, 128, false); // #1390
                        ev_l0b_valid.set(); // #1391
                        ev_l0b_valid.wait(); // #1392
                        const Tensor<bfloat16_t, Position::L0B> slot_194 = l0b.slot[1]; // #1393
                        const Tensor<bfloat16_t, Position::L1> view_98 = l1_x1[16384]; // #1394
                        l1_to_l0<false>(slot_194, view_98, 128, 256, 128, 128); // #1395
                        ev_w1g_valid.set(); // #1396
                        ev_l0b_ready.set(); // #1397
                        ev_l0b_ready.wait(); // #1398
                        const Tensor<bfloat16_t, Position::L0A> slot_195 = l0a.slot[1]; // #1399
                        const Tensor<bfloat16_t, Position::L0B> slot_196 = l0b.slot[1]; // #1400
                        mmad(l0c1, slot_195, slot_196, 128, 128, 128, false); // #1401
                        ev_l0a_valid.set(); // #1402
                        ev_l0b_valid.set(); // #1403
                        const Tensor<bfloat16_t, Position::L1> slot_197 = l1_h0.slot[1]; // #1404
                        ev_hw2_valid.wait(); // #1405
                        if (cmp_59) { // #1409
                            set_constant_to_l1(slot_197, (bfloat16_t)(0.0f), 1024); // #1407
                            PipeBarrier<PIPE_MTE2>(); // #1408
                        }
                        const GMTensor<bfloat16_t> view_99 = x_shared[((row_start_17 * 3072) + 2944)]; // #1412
                        gm_to_l1_nd2nz(slot_197, view_99, vm_17, 128, 128, 3072); // #1413
                        ev_hw2_ready.set(); // #1414
                        const Tensor<bfloat16_t, Position::L1> slot_198 = l1_h0.slot[0]; // #1415
                        ev_hw2_ready.wait(); // #1416
                        ev_w1u_ready.wait(); // #1417
                        ev_l0a_valid.wait(); // #1418
                        const Tensor<bfloat16_t, Position::L0A> slot_199 = l0a.slot[0]; // #1419
                        l1_to_l0<false>(slot_199, slot_198, 128, 128, 128, 128); // #1420
                        ev_hw2_valid.set(); // #1421
                        ev_l0a_ready.set(); // #1422
                        ev_l0b_valid.wait(); // #1423
                        const Tensor<bfloat16_t, Position::L0B> slot_200 = l0b.slot[0]; // #1424
                        const Tensor<bfloat16_t, Position::L1> view_100 = l1_w2.slot[0]; // #1425
                        l1_to_l0<false>(slot_200, view_100, 128, 256, 128, 128); // #1426
                        ev_l0b_ready.set(); // #1427
                        ev_l0a_ready.wait(); // #1428
                        ev_l0b_ready.wait(); // #1429
                        const Tensor<bfloat16_t, Position::L0A> slot_201 = l0a.slot[0]; // #1430
                        const Tensor<bfloat16_t, Position::L0B> slot_202 = l0b.slot[0]; // #1431
                        mmad(l0c0, slot_201, slot_202, 128, 128, 128, false); // #1432
                        ev_l0b_valid.set(); // #1433
                        ev_l0b_valid.wait(); // #1434
                        const Tensor<bfloat16_t, Position::L0B> slot_203 = l0b.slot[1]; // #1435
                        const Tensor<bfloat16_t, Position::L1> view_101 = l1_w2.slot[1]; // #1436
                        l1_to_l0<false>(slot_203, view_101, 128, 256, 128, 128); // #1437
                        ev_l0b_ready.set(); // #1438
                        ev_l0b_ready.wait(); // #1439
                        const Tensor<bfloat16_t, Position::L0A> slot_204 = l0a.slot[0]; // #1440
                        const Tensor<bfloat16_t, Position::L0B> slot_205 = l0b.slot[1]; // #1441
                        mmad(l0c1, slot_204, slot_205, 128, 128, 128, false); // #1442
                        ev_l0a_valid.set(); // #1443
                        ev_l0b_valid.set(); // #1444
                        const Tensor<bfloat16_t, Position::L1> slot_206 = l1_h0.slot[1]; // #1445
                        ev_hw2_ready.wait(); // #1446
                        ev_l0a_valid.wait(); // #1447
                        const Tensor<bfloat16_t, Position::L0A> slot_207 = l0a.slot[1]; // #1448
                        l1_to_l0<false>(slot_207, slot_206, 128, 128, 128, 128); // #1449
                        ev_hw2_valid.set(); // #1450
                        ev_l0a_ready.set(); // #1451
                        ev_l0b_valid.wait(); // #1452
                        const Tensor<bfloat16_t, Position::L0B> slot_208 = l0b.slot[0]; // #1453
                        const Tensor<bfloat16_t, Position::L1> view_102 = l1_w2.slot[0][16384]; // #1454
                        l1_to_l0<false>(slot_208, view_102, 128, 256, 128, 128); // #1455
                        ev_l0b_ready.set(); // #1456
                        ev_l0a_ready.wait(); // #1457
                        ev_l0b_ready.wait(); // #1458
                        const Tensor<bfloat16_t, Position::L0A> slot_209 = l0a.slot[1]; // #1459
                        const Tensor<bfloat16_t, Position::L0B> slot_210 = l0b.slot[0]; // #1460
                        mmad(l0c0, slot_209, slot_210, 128, 128, 128, false); // #1461
                        ev_l0b_valid.set(); // #1462
                        ev_l0b_valid.wait(); // #1463
                        const Tensor<bfloat16_t, Position::L0B> slot_211 = l0b.slot[1]; // #1464
                        const Tensor<bfloat16_t, Position::L1> view_103 = l1_w2.slot[1][16384]; // #1465
                        l1_to_l0<false>(slot_211, view_103, 128, 256, 128, 128); // #1466
                        ev_w1u_valid.set(); // #1467
                        ev_l0b_ready.set(); // #1468
                        ev_l0b_ready.wait(); // #1469
                        const Tensor<bfloat16_t, Position::L0A> slot_212 = l0a.slot[1]; // #1470
                        const Tensor<bfloat16_t, Position::L0B> slot_213 = l0b.slot[1]; // #1471
                        mmad(l0c1, slot_212, slot_213, 128, 128, 128, false); // #1472
                        ev_l0a_valid.set(); // #1473
                        ev_l0b_valid.set(); // #1474
                        ev_c0_ready.set(); // #1475
                        ev_c1_ready.set(); // #1476
                        WAIT_VEC<PIPE_S>(1); // #1477
                        const Tensor<bfloat16_t, Position::UB> slot_214 = ub_cv_g.get(gu_beat_0a_carry_3); // #1478
                        const int32_t vm_lo_2 = Min(vm_17, 64); // #1479
                        const int32_t vm_hi_2 = Max(vm_17 - 64, 0); // #1480 #1481
                        ev_c0_ready.wait(); // #1482
                        const Tensor<bfloat16_t, Position::UB> view_104 = ub_cv_g.get(gu_beat_0a_carry_3); // #1483
                        const Tensor<float, Position::L0C> view_105 = l0c0; // #1484
                        l0c_to_ub(view_104, view_105, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false,
                            false); // #1485
                        const bool cmp_64 = vm_hi_2 > 0; // #1486
                        if (cmp_64) { // #1490
                            const Tensor<bfloat16_t, Position::UB> view_106 = ub_cv_g.get(gu_beat_0a_carry_3); // #1487
                            const Tensor<float, Position::L0C> view_107 = l0c0[1024]; // #1488
                            l0c_to_ub(view_106, view_107, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false,
                                false); // #1489
                        }
                        ev_c0_valid.set(); // #1491
                        ev_c1_ready.wait(); // #1492
                        const Tensor<bfloat16_t, Position::UB> view_108 =
                            ub_cv_g.get(gu_beat_0a_carry_3)[8192]; // #1493
                        const Tensor<float, Position::L0C> view_109 = l0c1; // #1494
                        l0c_to_ub(view_108, view_109, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false,
                            false); // #1495
                        if (cmp_64) { // #1500
                            const Tensor<bfloat16_t, Position::UB> view_110 =
                                ub_cv_g.get(gu_beat_0a_carry_3)[8192]; // #1497
                            const Tensor<float, Position::L0C> view_111 = l0c1[1024]; // #1498
                            l0c_to_ub(view_110, view_111, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false,
                                false); // #1499
                        }
                        ev_c1_valid.set(); // #1501
                        CUBE_READY<PIPE_FIX>(1); // #1502
                        gu_beat_0a_4_state = gu_beat_0a_carry_3 + 1; // #1503 #7367
                    }
                    gu_beat_0a_5_state = (int32_t)(gu_beat_0a_4_state); // #7369 #7370
                }
                gu_beat_0a_6_state = (int32_t)(gu_beat_0a_5_state); // #7372 #7373
            }
            gu_beat_0a_7_state = (int32_t)(gu_beat_0a_6_state); // #7374 #7375
        }
        PipeBarrier<PIPE_ALL>(); // #1513
    }
    WAIT_VEC<PIPE_S>(6); // #2186
    DataCacheCleanAndInvalid(tile_sched, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE,
        (uint64_t)AscendC::DcciDst::CACHELINE_OUT); // #2187
    const int32_t total_tiles = meta_out.load(0); // #2197
    const int32_t rem_tiles = Max(0, total_tiles - gid); // #2198 #2199
    const int32_t idiv_73 = rem_tiles / G; // #8369
    const int32_t idiv_74 = rem_tiles % G; // #8370
    const bool idiv_75 = idiv_74 != 0; // #8371
    const bool idiv_76 = rem_tiles < 0; // #8372
    const bool idiv_77 = G < 0; // #8373
    const bool idiv_78 = idiv_76 == idiv_77; // #8374
    const bool idiv_79 = idiv_75 && idiv_78; // #8375
    const int32_t idiv_80 = (idiv_79) ? (1) : (0); // #8376
    const int32_t n_my_tiles = idiv_73 + idiv_80; // #2200
    if (n_my_tiles > 0) { // #2210 #4272
        const int32_t add_152 = n_my_tiles + 2; // #2211
        int32_t gu_beat_6_state = 0; // #7556
        int32_t max_marked_head_3_state = 0; // #7560
        for (int32_t step = 0; step < add_152; step += 1) { // #7809
            const int32_t gu_beat_carry = (int32_t)(gu_beat_6_state); // #7566
            const int32_t max_marked_head_carry = (int32_t)(max_marked_head_3_state); // #7570
            if (step < n_my_tiles) { // #2212 #2339
                const int32_t tid_g = gid + (step * G); // #2213 #2214
                const int32_t m0_g = tile_sched.load((tid_g * 4) + 2); // #2216 #2217 #2218
                const int32_t vm_g = tile_sched.load((tid_g * 4) + 3); // #2220 #2221 #2222
            }
            const bool cmp_88 = step >= 3; // #2340
            int32_t max_marked_head_2_state = 0; // #7590
            if (cmp_88) { // #2363
                const int32_t tid_prev = gid + (((step - 1) - 2) * G); // #2341 #2342 #2343 #2344
                const int32_t h_prev = tile_sched.load((tid_prev * 4) + 1); // #2346 #2347 #2348
                max_marked_head_2_state = Max(max_marked_head_carry, h_prev); // #2349 #7591
            } else {
                max_marked_head_2_state = max_marked_head_carry; // #7592
            }
            const int32_t max_marked_head_2 = (int32_t)(max_marked_head_2_state); // #7593
            const bool cmp_102 = step >= 1; // #2997
            int32_t gu_beat_5_state = 0; // #7746
            if (cmp_102) { // #3642
                const bool cmp_103 = step < (n_my_tiles + 1); // #2998 #2999
                int32_t gu_beat_4_state = 0; // #7748
                if (cmp_103) { // #3639
                    const int32_t tid = gid + ((step - 1) * G); // #3000 #3001 #3002
                    const int32_t flat_e = tile_sched.load(tid * 4); // #3004 #3005
                    const int32_t vm_36 = tile_sched.load((tid * 4) + 3); // #3007 #3008 #3009
                    const int32_t vm0 = Min(128, vm_36); // #3010
                    const int32_t vm1 = Max(0, vm_36 - 128); // #3011 #3012
                    const int32_t x_row_base_r = ((gid * 2) + ((step - 1) & 1)) * 256; // #3017 #3018 #3019 #3020 #3021
                    ev_w1g_valid.wait(); // #3028
                    const Tensor<bfloat16_t, Position::L1> slot_245 = l1_w1.slot[0]; // #3029
                    const GMTensor<bfloat16_t> view_221 = w_gate[(flat_e * 327680)]; // #3030
                    gm_to_l1_nd2nz(slot_245, view_221, 256, 128, 256, 1280); // #3031
                    ev_w1g_ready.set(); // #3032
                    WAIT_VEC<PIPE_S>(0); // #3033
                    ev_x_valid.wait(); // #3034
                    if (vm0 < 128) { // #3035 #3038
                        set_constant_to_l1(l1_x0, (bfloat16_t)(0.0f), 2048); // #3036
                        PipeBarrier<PIPE_MTE2>(); // #3037
                    }
                    const GMTensor<bfloat16_t> view_222 = x_ws[(x_row_base_r * 256)]; // #3041
                    gm_to_l1_nd2nz(l1_x0, view_222, vm0, 256, 128, 256); // #3042
                    if (vm1 > 0) { // #3043 #3054
                        if (vm1 < 128) { // #3044 #3047
                            set_constant_to_l1(l1_x1, (bfloat16_t)(0.0f), 2048); // #3045
                            PipeBarrier<PIPE_MTE2>(); // #3046
                        }
                        const GMTensor<bfloat16_t> view_223 = x_ws[((x_row_base_r + 128) * 256)]; // #3048 #3052
                        gm_to_l1_nd2nz(l1_x1, view_223, vm1, 256, 128, 256); // #3053
                    }
                    CUBE_READY<PIPE_MTE2>(0); // #3055
                    ev_x_ready.set(); // #3056
                    ev_x_ready.wait(); // #3057
                    int32_t gu_beat_2_state = gu_beat_carry; // #7750
                    for (int32_t j = 0; j < 9; j += 1) { // #7765
                        const int32_t gu_beat_carry_1 = (int32_t)(gu_beat_2_state); // #7752
                        const int32_t col_off = j * 128; // #3059
                        ev_w1u_valid.wait(); // #3061
                        const Tensor<bfloat16_t, Position::L1> slot_246 = l1_w1.slot[1]; // #3062
                        const int32_t add_307 = col_off + 128; // #3063
                        const GMTensor<bfloat16_t> view_224 = w_up[((flat_e * 327680) + col_off)]; // #3065
                        gm_to_l1_nd2nz(slot_246, view_224, 256, 128, 256, 1280); // #3066
                        ev_w1u_ready.set(); // #3067
                        const bool cmp_107 = vm1 > 0; // #3068
                        if (cmp_107) { // #3182
                            const Tensor<bfloat16_t, Position::L1> slot_247 = l1_w1.slot[0]; // #3069
                            const Tensor<bfloat16_t, Position::UB> slot_248 = ub_cv_g.get(gu_beat_carry_1); // #3070
                            ev_w1g_ready.wait(); // #3071
                            ev_l0a_valid.wait(); // #3072
                            const Tensor<bfloat16_t, Position::L0A> slot_249 = l0a.slot[0]; // #3073
                            const Tensor<bfloat16_t, Position::L1> view_225 = l1_x0; // #3074
                            l1_to_l0<false>(slot_249, view_225, 128, 256, 128, 128); // #3075
                            ev_l0a_ready.set(); // #3076
                            ev_l0b_valid.wait(); // #3077
                            const Tensor<bfloat16_t, Position::L0B> slot_250 = l0b.slot[0]; // #3078
                            const Tensor<bfloat16_t, Position::L1> view_226 = l1_w1.slot[0]; // #3079
                            l1_to_l0<true>(slot_250, view_226, 256, 128, 128, 128); // #3080
                            ev_l0b_ready.set(); // #3081
                            ev_l0a_ready.wait(); // #3082
                            ev_l0b_ready.wait(); // #3083
                            ev_c0_valid.wait(); // #3084
                            const Tensor<bfloat16_t, Position::L0A> slot_251 = l0a.slot[0]; // #3085
                            const Tensor<bfloat16_t, Position::L0B> slot_252 = l0b.slot[0]; // #3086
                            mmad(l0c0, slot_251, slot_252, 128, 128, 128, true); // #3087
                            ev_l0a_valid.set(); // #3088
                            ev_l0a_valid.wait(); // #3089
                            const Tensor<bfloat16_t, Position::L0A> slot_253 = l0a.slot[1]; // #3090
                            const Tensor<bfloat16_t, Position::L1> view_227 = l1_x1; // #3091
                            l1_to_l0<false>(slot_253, view_227, 128, 256, 128, 128); // #3092
                            ev_l0a_ready.set(); // #3093
                            ev_l0a_ready.wait(); // #3094
                            ev_c1_valid.wait(); // #3095
                            const Tensor<bfloat16_t, Position::L0A> slot_254 = l0a.slot[1]; // #3096
                            const Tensor<bfloat16_t, Position::L0B> slot_255 = l0b.slot[0]; // #3097
                            mmad(l0c1, slot_254, slot_255, 128, 128, 128, true); // #3098
                            ev_l0a_valid.set(); // #3099
                            ev_l0b_valid.set(); // #3100
                            ev_l0a_valid.wait(); // #3101
                            const Tensor<bfloat16_t, Position::L0A> slot_256 = l0a.slot[0]; // #3102
                            const Tensor<bfloat16_t, Position::L1> view_228 = l1_x0[16384]; // #3103
                            l1_to_l0<false>(slot_256, view_228, 128, 256, 128, 128); // #3104
                            ev_l0a_ready.set(); // #3105
                            ev_l0b_valid.wait(); // #3106
                            const Tensor<bfloat16_t, Position::L0B> slot_257 = l0b.slot[1]; // #3107
                            const Tensor<bfloat16_t, Position::L1> view_229 = l1_w1.slot[0][2048]; // #3108
                            l1_to_l0<true>(slot_257, view_229, 256, 128, 128, 128); // #3109
                            ev_w1g_valid.set(); // #3110
                            ev_l0b_ready.set(); // #3111
                            ev_l0a_ready.wait(); // #3112
                            ev_l0b_ready.wait(); // #3113
                            const Tensor<bfloat16_t, Position::L0A> slot_258 = l0a.slot[0]; // #3114
                            const Tensor<bfloat16_t, Position::L0B> slot_259 = l0b.slot[1]; // #3115
                            mmad(l0c0, slot_258, slot_259, 128, 128, 128, false); // #3116
                            ev_l0a_valid.set(); // #3117
                            ev_c0_ready.set(); // #3118
                            WAIT_VEC<PIPE_S>(1); // #3119
                            ev_c0_ready.wait(); // #3120
                            l0c_to_ub(slot_248, l0c0, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false,
                                false); // #3121
                            ev_c0_valid.set(); // #3122
                            ev_l0a_valid.wait(); // #3123
                            const Tensor<bfloat16_t, Position::L0A> slot_260 = l0a.slot[1]; // #3124
                            const Tensor<bfloat16_t, Position::L1> view_230 = l1_x1[16384]; // #3125
                            l1_to_l0<false>(slot_260, view_230, 128, 256, 128, 128); // #3126
                            ev_l0a_ready.set(); // #3127
                            ev_l0a_ready.wait(); // #3128
                            const Tensor<bfloat16_t, Position::L0A> slot_261 = l0a.slot[1]; // #3129
                            const Tensor<bfloat16_t, Position::L0B> slot_262 = l0b.slot[1]; // #3130
                            mmad(l0c1, slot_261, slot_262, 128, 128, 128, false); // #3131
                            ev_l0a_valid.set(); // #3132
                            ev_l0b_valid.set(); // #3133
                            ev_c1_ready.set(); // #3134
                            ev_c1_ready.wait(); // #3135
                            l0c_to_ub(slot_248, l0c1, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false,
                                false); // #3136
                            ev_c1_valid.set(); // #3137
                        } else {
                            const Tensor<bfloat16_t, Position::L1> slot_263 = l1_w1.slot[0]; // #3138
                            const Tensor<bfloat16_t, Position::UB> slot_264 = ub_cv_g.get(gu_beat_carry_1); // #3139
                            ev_w1g_ready.wait(); // #3140
                            ev_l0a_valid.wait(); // #3141
                            const Tensor<bfloat16_t, Position::L0A> slot_265 = l0a.slot[0]; // #3142
                            const Tensor<bfloat16_t, Position::L1> view_231 = l1_x0; // #3143
                            l1_to_l0<false>(slot_265, view_231, 128, 256, 128, 128); // #3144
                            ev_l0a_ready.set(); // #3145
                            ev_l0b_valid.wait(); // #3146
                            const Tensor<bfloat16_t, Position::L0B> slot_266 = l0b.slot[0]; // #3147
                            const Tensor<bfloat16_t, Position::L1> view_232 = l1_w1.slot[0]; // #3148
                            l1_to_l0<true>(slot_266, view_232, 256, 128, 128, 128); // #3149
                            ev_l0b_ready.set(); // #3150
                            ev_l0a_ready.wait(); // #3151
                            ev_l0b_ready.wait(); // #3152
                            ev_c0_valid.wait(); // #3153
                            const Tensor<bfloat16_t, Position::L0A> slot_267 = l0a.slot[0]; // #3154
                            const Tensor<bfloat16_t, Position::L0B> slot_268 = l0b.slot[0]; // #3155
                            mmad(l0c0, slot_267, slot_268, 128, 128, 128, true); // #3156
                            ev_l0a_valid.set(); // #3157
                            ev_l0b_valid.set(); // #3158
                            ev_l0a_valid.wait(); // #3159
                            const Tensor<bfloat16_t, Position::L0A> slot_269 = l0a.slot[1]; // #3160
                            const Tensor<bfloat16_t, Position::L1> view_233 = l1_x0[16384]; // #3161
                            l1_to_l0<false>(slot_269, view_233, 128, 256, 128, 128); // #3162
                            ev_l0a_ready.set(); // #3163
                            ev_l0b_valid.wait(); // #3164
                            const Tensor<bfloat16_t, Position::L0B> slot_270 = l0b.slot[1]; // #3165
                            const Tensor<bfloat16_t, Position::L1> view_234 = l1_w1.slot[0][2048]; // #3166
                            l1_to_l0<true>(slot_270, view_234, 256, 128, 128, 128); // #3167
                            ev_w1g_valid.set(); // #3168
                            ev_l0b_ready.set(); // #3169
                            ev_l0a_ready.wait(); // #3170
                            ev_l0b_ready.wait(); // #3171
                            const Tensor<bfloat16_t, Position::L0A> slot_271 = l0a.slot[1]; // #3172
                            const Tensor<bfloat16_t, Position::L0B> slot_272 = l0b.slot[1]; // #3173
                            mmad(l0c0, slot_271, slot_272, 128, 128, 128, false); // #3174
                            ev_l0a_valid.set(); // #3175
                            ev_l0b_valid.set(); // #3176
                            ev_c0_ready.set(); // #3177
                            WAIT_VEC<PIPE_S>(1); // #3178
                            ev_c0_ready.wait(); // #3179
                            l0c_to_ub(slot_264, l0c0, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false,
                                false); // #3180
                            ev_c0_valid.set(); // #3181
                        }
                        ev_w1g_valid.wait(); // #3183
                        const Tensor<bfloat16_t, Position::L1> slot_273 = l1_w1.slot[0]; // #3184
                        const GMTensor<bfloat16_t> view_235 = w_gate[((flat_e * 327680) + add_307)]; // #3188
                        gm_to_l1_nd2nz(slot_273, view_235, 256, 128, 256, 1280); // #3189
                        ev_w1g_ready.set(); // #3190
                        if (cmp_107) { // #3303
                            const Tensor<bfloat16_t, Position::L1> slot_274 = l1_w1.slot[1]; // #3192
                            const Tensor<bfloat16_t, Position::UB> slot_275 = ub_cv_u.get(gu_beat_carry_1); // #3193
                            ev_w1u_ready.wait(); // #3194
                            ev_l0a_valid.wait(); // #3195
                            const Tensor<bfloat16_t, Position::L0A> slot_276 = l0a.slot[0]; // #3196
                            const Tensor<bfloat16_t, Position::L1> view_236 = l1_x0; // #3197
                            l1_to_l0<false>(slot_276, view_236, 128, 256, 128, 128); // #3198
                            ev_l0a_ready.set(); // #3199
                            ev_l0b_valid.wait(); // #3200
                            const Tensor<bfloat16_t, Position::L0B> slot_277 = l0b.slot[0]; // #3201
                            const Tensor<bfloat16_t, Position::L1> view_237 = l1_w1.slot[1]; // #3202
                            l1_to_l0<true>(slot_277, view_237, 256, 128, 128, 128); // #3203
                            ev_l0b_ready.set(); // #3204
                            ev_l0a_ready.wait(); // #3205
                            ev_l0b_ready.wait(); // #3206
                            ev_c2_valid.wait(); // #3207
                            const Tensor<bfloat16_t, Position::L0A> slot_278 = l0a.slot[0]; // #3208
                            const Tensor<bfloat16_t, Position::L0B> slot_279 = l0b.slot[0]; // #3209
                            mmad(l0c2, slot_278, slot_279, 128, 128, 128, true); // #3210
                            ev_l0a_valid.set(); // #3211
                            ev_l0a_valid.wait(); // #3212
                            const Tensor<bfloat16_t, Position::L0A> slot_280 = l0a.slot[1]; // #3213
                            const Tensor<bfloat16_t, Position::L1> view_238 = l1_x1; // #3214
                            l1_to_l0<false>(slot_280, view_238, 128, 256, 128, 128); // #3215
                            ev_l0a_ready.set(); // #3216
                            ev_l0a_ready.wait(); // #3217
                            ev_c3_valid.wait(); // #3218
                            const Tensor<bfloat16_t, Position::L0A> slot_281 = l0a.slot[1]; // #3219
                            const Tensor<bfloat16_t, Position::L0B> slot_282 = l0b.slot[0]; // #3220
                            mmad(l0c3, slot_281, slot_282, 128, 128, 128, true); // #3221
                            ev_l0a_valid.set(); // #3222
                            ev_l0b_valid.set(); // #3223
                            ev_l0a_valid.wait(); // #3224
                            const Tensor<bfloat16_t, Position::L0A> slot_283 = l0a.slot[0]; // #3225
                            const Tensor<bfloat16_t, Position::L1> view_239 = l1_x0[16384]; // #3226
                            l1_to_l0<false>(slot_283, view_239, 128, 256, 128, 128); // #3227
                            ev_l0a_ready.set(); // #3228
                            ev_l0b_valid.wait(); // #3229
                            const Tensor<bfloat16_t, Position::L0B> slot_284 = l0b.slot[1]; // #3230
                            const Tensor<bfloat16_t, Position::L1> view_240 = l1_w1.slot[1][2048]; // #3231
                            l1_to_l0<true>(slot_284, view_240, 256, 128, 128, 128); // #3232
                            ev_w1u_valid.set(); // #3233
                            ev_l0b_ready.set(); // #3234
                            ev_l0a_ready.wait(); // #3235
                            ev_l0b_ready.wait(); // #3236
                            const Tensor<bfloat16_t, Position::L0A> slot_285 = l0a.slot[0]; // #3237
                            const Tensor<bfloat16_t, Position::L0B> slot_286 = l0b.slot[1]; // #3238
                            mmad(l0c2, slot_285, slot_286, 128, 128, 128, false); // #3239
                            ev_l0a_valid.set(); // #3240
                            ev_c2_ready.set(); // #3241
                            ev_c2_ready.wait(); // #3242
                            l0c_to_ub(slot_275, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false,
                                false); // #3243
                            ev_c2_valid.set(); // #3244
                            ev_l0a_valid.wait(); // #3245
                            const Tensor<bfloat16_t, Position::L0A> slot_287 = l0a.slot[1]; // #3246
                            const Tensor<bfloat16_t, Position::L1> view_241 = l1_x1[16384]; // #3247
                            l1_to_l0<false>(slot_287, view_241, 128, 256, 128, 128); // #3248
                            ev_l0a_ready.set(); // #3249
                            ev_l0a_ready.wait(); // #3250
                            const Tensor<bfloat16_t, Position::L0A> slot_288 = l0a.slot[1]; // #3251
                            const Tensor<bfloat16_t, Position::L0B> slot_289 = l0b.slot[1]; // #3252
                            mmad(l0c3, slot_288, slot_289, 128, 128, 128, false); // #3253
                            ev_l0a_valid.set(); // #3254
                            ev_l0b_valid.set(); // #3255
                            ev_c3_ready.set(); // #3256
                            ev_c3_ready.wait(); // #3257
                            l0c_to_ub(slot_275, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false,
                                false); // #3258
                            ev_c3_valid.set(); // #3259
                        } else {
                            const Tensor<bfloat16_t, Position::L1> slot_290 = l1_w1.slot[1]; // #3260
                            const Tensor<bfloat16_t, Position::UB> slot_291 = ub_cv_u.get(gu_beat_carry_1); // #3261
                            ev_w1u_ready.wait(); // #3262
                            ev_l0a_valid.wait(); // #3263
                            const Tensor<bfloat16_t, Position::L0A> slot_292 = l0a.slot[0]; // #3264
                            const Tensor<bfloat16_t, Position::L1> view_242 = l1_x0; // #3265
                            l1_to_l0<false>(slot_292, view_242, 128, 256, 128, 128); // #3266
                            ev_l0a_ready.set(); // #3267
                            ev_l0b_valid.wait(); // #3268
                            const Tensor<bfloat16_t, Position::L0B> slot_293 = l0b.slot[0]; // #3269
                            const Tensor<bfloat16_t, Position::L1> view_243 = l1_w1.slot[1]; // #3270
                            l1_to_l0<true>(slot_293, view_243, 256, 128, 128, 128); // #3271
                            ev_l0b_ready.set(); // #3272
                            ev_l0a_ready.wait(); // #3273
                            ev_l0b_ready.wait(); // #3274
                            ev_c1_valid.wait(); // #3275
                            const Tensor<bfloat16_t, Position::L0A> slot_294 = l0a.slot[0]; // #3276
                            const Tensor<bfloat16_t, Position::L0B> slot_295 = l0b.slot[0]; // #3277
                            mmad(l0c1, slot_294, slot_295, 128, 128, 128, true); // #3278
                            ev_l0a_valid.set(); // #3279
                            ev_l0b_valid.set(); // #3280
                            ev_l0a_valid.wait(); // #3281
                            const Tensor<bfloat16_t, Position::L0A> slot_296 = l0a.slot[1]; // #3282
                            const Tensor<bfloat16_t, Position::L1> view_244 = l1_x0[16384]; // #3283
                            l1_to_l0<false>(slot_296, view_244, 128, 256, 128, 128); // #3284
                            ev_l0a_ready.set(); // #3285
                            ev_l0b_valid.wait(); // #3286
                            const Tensor<bfloat16_t, Position::L0B> slot_297 = l0b.slot[1]; // #3287
                            const Tensor<bfloat16_t, Position::L1> view_245 = l1_w1.slot[1][2048]; // #3288
                            l1_to_l0<true>(slot_297, view_245, 256, 128, 128, 128); // #3289
                            ev_w1u_valid.set(); // #3290
                            ev_l0b_ready.set(); // #3291
                            ev_l0a_ready.wait(); // #3292
                            ev_l0b_ready.wait(); // #3293
                            const Tensor<bfloat16_t, Position::L0A> slot_298 = l0a.slot[1]; // #3294
                            const Tensor<bfloat16_t, Position::L0B> slot_299 = l0b.slot[1]; // #3295
                            mmad(l0c1, slot_298, slot_299, 128, 128, 128, false); // #3296
                            ev_l0a_valid.set(); // #3297
                            ev_l0b_valid.set(); // #3298
                            ev_c1_ready.set(); // #3299
                            ev_c1_ready.wait(); // #3300
                            l0c_to_ub(slot_291, l0c1, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false,
                                false); // #3301
                            ev_c1_valid.set(); // #3302
                        }
                        CUBE_READY<PIPE_FIX>(1); // #3304
                        gu_beat_2_state = gu_beat_carry_1 + 1; // #3367 #7763
                    }
                    const int32_t gu_beat_2 = (int32_t)(gu_beat_2_state); // #7766
                    ev_w1u_valid.wait(); // #3371
                    const Tensor<bfloat16_t, Position::L1> slot_304 = l1_w1.slot[1]; // #3372
                    const GMTensor<bfloat16_t> view_247 = w_up[((flat_e * 327680) + 1152)]; // #3373
                    gm_to_l1_nd2nz(slot_304, view_247, 256, 128, 256, 1280); // #3374
                    ev_w1u_ready.set(); // #3375
                    if (vm1 > 0) { // #3376 #3601
                        const Tensor<bfloat16_t, Position::L1> slot_305 = l1_w1.slot[0]; // #3377
                        const Tensor<bfloat16_t, Position::UB> slot_306 = ub_cv_g.get(gu_beat_2); // #3378
                        ev_w1g_ready.wait(); // #3379
                        ev_l0a_valid.wait(); // #3380
                        const Tensor<bfloat16_t, Position::L0A> slot_307 = l0a.slot[0]; // #3381
                        const Tensor<bfloat16_t, Position::L1> view_248 = l1_x0; // #3382
                        l1_to_l0<false>(slot_307, view_248, 128, 256, 128, 128); // #3383
                        ev_l0a_ready.set(); // #3384
                        ev_l0b_valid.wait(); // #3385
                        const Tensor<bfloat16_t, Position::L0B> slot_308 = l0b.slot[0]; // #3386
                        const Tensor<bfloat16_t, Position::L1> view_249 = l1_w1.slot[0]; // #3387
                        l1_to_l0<true>(slot_308, view_249, 256, 128, 128, 128); // #3388
                        ev_l0b_ready.set(); // #3389
                        ev_l0a_ready.wait(); // #3390
                        ev_l0b_ready.wait(); // #3391
                        ev_c0_valid.wait(); // #3392
                        const Tensor<bfloat16_t, Position::L0A> slot_309 = l0a.slot[0]; // #3393
                        const Tensor<bfloat16_t, Position::L0B> slot_310 = l0b.slot[0]; // #3394
                        mmad(l0c0, slot_309, slot_310, 128, 128, 128, true); // #3395
                        ev_l0a_valid.set(); // #3396
                        ev_l0a_valid.wait(); // #3397
                        const Tensor<bfloat16_t, Position::L0A> slot_311 = l0a.slot[1]; // #3398
                        const Tensor<bfloat16_t, Position::L1> view_250 = l1_x1; // #3399
                        l1_to_l0<false>(slot_311, view_250, 128, 256, 128, 128); // #3400
                        ev_l0a_ready.set(); // #3401
                        ev_l0a_ready.wait(); // #3402
                        ev_c1_valid.wait(); // #3403
                        const Tensor<bfloat16_t, Position::L0A> slot_312 = l0a.slot[1]; // #3404
                        const Tensor<bfloat16_t, Position::L0B> slot_313 = l0b.slot[0]; // #3405
                        mmad(l0c1, slot_312, slot_313, 128, 128, 128, true); // #3406
                        ev_l0a_valid.set(); // #3407
                        ev_l0b_valid.set(); // #3408
                        ev_l0a_valid.wait(); // #3409
                        const Tensor<bfloat16_t, Position::L0A> slot_314 = l0a.slot[0]; // #3410
                        const Tensor<bfloat16_t, Position::L1> view_251 = l1_x0[16384]; // #3411
                        l1_to_l0<false>(slot_314, view_251, 128, 256, 128, 128); // #3412
                        ev_l0a_ready.set(); // #3413
                        ev_l0b_valid.wait(); // #3414
                        const Tensor<bfloat16_t, Position::L0B> slot_315 = l0b.slot[1]; // #3415
                        const Tensor<bfloat16_t, Position::L1> view_252 = l1_w1.slot[0][2048]; // #3416
                        l1_to_l0<true>(slot_315, view_252, 256, 128, 128, 128); // #3417
                        ev_w1g_valid.set(); // #3418
                        ev_l0b_ready.set(); // #3419
                        ev_l0a_ready.wait(); // #3420
                        ev_l0b_ready.wait(); // #3421
                        const Tensor<bfloat16_t, Position::L0A> slot_316 = l0a.slot[0]; // #3422
                        const Tensor<bfloat16_t, Position::L0B> slot_317 = l0b.slot[1]; // #3423
                        mmad(l0c0, slot_316, slot_317, 128, 128, 128, false); // #3424
                        ev_l0a_valid.set(); // #3425
                        ev_c0_ready.set(); // #3426
                        WAIT_VEC<PIPE_S>(1); // #3427
                        ev_c0_ready.wait(); // #3428
                        l0c_to_ub(
                            slot_306, l0c0, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #3429
                        ev_c0_valid.set(); // #3430
                        ev_l0a_valid.wait(); // #3431
                        const Tensor<bfloat16_t, Position::L0A> slot_318 = l0a.slot[1]; // #3432
                        const Tensor<bfloat16_t, Position::L1> view_253 = l1_x1[16384]; // #3433
                        l1_to_l0<false>(slot_318, view_253, 128, 256, 128, 128); // #3434
                        ev_l0a_ready.set(); // #3435
                        ev_l0a_ready.wait(); // #3436
                        const Tensor<bfloat16_t, Position::L0A> slot_319 = l0a.slot[1]; // #3437
                        const Tensor<bfloat16_t, Position::L0B> slot_320 = l0b.slot[1]; // #3438
                        mmad(l0c1, slot_319, slot_320, 128, 128, 128, false); // #3439
                        ev_l0a_valid.set(); // #3440
                        ev_l0b_valid.set(); // #3441
                        ev_c1_ready.set(); // #3442
                        ev_c1_ready.wait(); // #3443
                        l0c_to_ub(
                            slot_306, l0c1, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #3444
                        ev_c1_valid.set(); // #3445
                        const Tensor<bfloat16_t, Position::L1> slot_321 = l1_w1.slot[1]; // #3446
                        const Tensor<bfloat16_t, Position::UB> slot_322 = ub_cv_u.get(gu_beat_2); // #3447
                        ev_w1u_ready.wait(); // #3448
                        ev_l0a_valid.wait(); // #3449
                        const Tensor<bfloat16_t, Position::L0A> slot_323 = l0a.slot[0]; // #3450
                        const Tensor<bfloat16_t, Position::L1> view_254 = l1_x0; // #3451
                        l1_to_l0<false>(slot_323, view_254, 128, 256, 128, 128); // #3452
                        ev_l0a_ready.set(); // #3453
                        ev_l0b_valid.wait(); // #3454
                        const Tensor<bfloat16_t, Position::L0B> slot_324 = l0b.slot[0]; // #3455
                        const Tensor<bfloat16_t, Position::L1> view_255 = l1_w1.slot[1]; // #3456
                        l1_to_l0<true>(slot_324, view_255, 256, 128, 128, 128); // #3457
                        ev_l0b_ready.set(); // #3458
                        ev_l0a_ready.wait(); // #3459
                        ev_l0b_ready.wait(); // #3460
                        ev_c2_valid.wait(); // #3461
                        const Tensor<bfloat16_t, Position::L0A> slot_325 = l0a.slot[0]; // #3462
                        const Tensor<bfloat16_t, Position::L0B> slot_326 = l0b.slot[0]; // #3463
                        mmad(l0c2, slot_325, slot_326, 128, 128, 128, true); // #3464
                        ev_l0a_valid.set(); // #3465
                        ev_l0a_valid.wait(); // #3466
                        const Tensor<bfloat16_t, Position::L0A> slot_327 = l0a.slot[1]; // #3467
                        const Tensor<bfloat16_t, Position::L1> view_256 = l1_x1; // #3468
                        l1_to_l0<false>(slot_327, view_256, 128, 256, 128, 128); // #3469
                        ev_l0a_ready.set(); // #3470
                        ev_l0a_ready.wait(); // #3471
                        ev_c3_valid.wait(); // #3472
                        const Tensor<bfloat16_t, Position::L0A> slot_328 = l0a.slot[1]; // #3473
                        const Tensor<bfloat16_t, Position::L0B> slot_329 = l0b.slot[0]; // #3474
                        mmad(l0c3, slot_328, slot_329, 128, 128, 128, true); // #3475
                        ev_l0a_valid.set(); // #3476
                        ev_l0b_valid.set(); // #3477
                        ev_l0a_valid.wait(); // #3478
                        const Tensor<bfloat16_t, Position::L0A> slot_330 = l0a.slot[0]; // #3479
                        const Tensor<bfloat16_t, Position::L1> view_257 = l1_x0[16384]; // #3480
                        l1_to_l0<false>(slot_330, view_257, 128, 256, 128, 128); // #3481
                        ev_l0a_ready.set(); // #3482
                        ev_l0b_valid.wait(); // #3483
                        const Tensor<bfloat16_t, Position::L0B> slot_331 = l0b.slot[1]; // #3484
                        const Tensor<bfloat16_t, Position::L1> view_258 = l1_w1.slot[1][2048]; // #3485
                        l1_to_l0<true>(slot_331, view_258, 256, 128, 128, 128); // #3486
                        ev_w1u_valid.set(); // #3487
                        ev_l0b_ready.set(); // #3488
                        ev_l0a_ready.wait(); // #3489
                        ev_l0b_ready.wait(); // #3490
                        const Tensor<bfloat16_t, Position::L0A> slot_332 = l0a.slot[0]; // #3491
                        const Tensor<bfloat16_t, Position::L0B> slot_333 = l0b.slot[1]; // #3492
                        mmad(l0c2, slot_332, slot_333, 128, 128, 128, false); // #3493
                        ev_l0a_valid.set(); // #3494
                        ev_c2_ready.set(); // #3495
                        ev_c2_ready.wait(); // #3496
                        l0c_to_ub(
                            slot_322, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #3497
                        ev_c2_valid.set(); // #3498
                        ev_l0a_valid.wait(); // #3499
                        const Tensor<bfloat16_t, Position::L0A> slot_334 = l0a.slot[1]; // #3500
                        const Tensor<bfloat16_t, Position::L1> view_259 = l1_x1[16384]; // #3501
                        l1_to_l0<false>(slot_334, view_259, 128, 256, 128, 128); // #3502
                        ev_l0a_ready.set(); // #3503
                        ev_l0a_ready.wait(); // #3504
                        const Tensor<bfloat16_t, Position::L0A> slot_335 = l0a.slot[1]; // #3505
                        const Tensor<bfloat16_t, Position::L0B> slot_336 = l0b.slot[1]; // #3506
                        mmad(l0c3, slot_335, slot_336, 128, 128, 128, false); // #3507
                        ev_l0a_valid.set(); // #3508
                        ev_l0b_valid.set(); // #3509
                        ev_c3_ready.set(); // #3510
                        ev_c3_ready.wait(); // #3511
                        l0c_to_ub(
                            slot_322, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #3512
                        ev_c3_valid.set(); // #3513
                    } else {
                        const Tensor<bfloat16_t, Position::L1> slot_337 = l1_w1.slot[0]; // #3514
                        const Tensor<bfloat16_t, Position::UB> slot_338 = ub_cv_g.get(gu_beat_2); // #3515
                        ev_w1g_ready.wait(); // #3516
                        ev_l0a_valid.wait(); // #3517
                        const Tensor<bfloat16_t, Position::L0A> slot_339 = l0a.slot[0]; // #3518
                        const Tensor<bfloat16_t, Position::L1> view_260 = l1_x0; // #3519
                        l1_to_l0<false>(slot_339, view_260, 128, 256, 128, 128); // #3520
                        ev_l0a_ready.set(); // #3521
                        ev_l0b_valid.wait(); // #3522
                        const Tensor<bfloat16_t, Position::L0B> slot_340 = l0b.slot[0]; // #3523
                        const Tensor<bfloat16_t, Position::L1> view_261 = l1_w1.slot[0]; // #3524
                        l1_to_l0<true>(slot_340, view_261, 256, 128, 128, 128); // #3525
                        ev_l0b_ready.set(); // #3526
                        ev_l0a_ready.wait(); // #3527
                        ev_l0b_ready.wait(); // #3528
                        ev_c0_valid.wait(); // #3529
                        const Tensor<bfloat16_t, Position::L0A> slot_341 = l0a.slot[0]; // #3530
                        const Tensor<bfloat16_t, Position::L0B> slot_342 = l0b.slot[0]; // #3531
                        mmad(l0c0, slot_341, slot_342, 128, 128, 128, true); // #3532
                        ev_l0a_valid.set(); // #3533
                        ev_l0b_valid.set(); // #3534
                        ev_l0a_valid.wait(); // #3535
                        const Tensor<bfloat16_t, Position::L0A> slot_343 = l0a.slot[1]; // #3536
                        const Tensor<bfloat16_t, Position::L1> view_262 = l1_x0[16384]; // #3537
                        l1_to_l0<false>(slot_343, view_262, 128, 256, 128, 128); // #3538
                        ev_l0a_ready.set(); // #3539
                        ev_l0b_valid.wait(); // #3540
                        const Tensor<bfloat16_t, Position::L0B> slot_344 = l0b.slot[1]; // #3541
                        const Tensor<bfloat16_t, Position::L1> view_263 = l1_w1.slot[0][2048]; // #3542
                        l1_to_l0<true>(slot_344, view_263, 256, 128, 128, 128); // #3543
                        ev_w1g_valid.set(); // #3544
                        ev_l0b_ready.set(); // #3545
                        ev_l0a_ready.wait(); // #3546
                        ev_l0b_ready.wait(); // #3547
                        const Tensor<bfloat16_t, Position::L0A> slot_345 = l0a.slot[1]; // #3548
                        const Tensor<bfloat16_t, Position::L0B> slot_346 = l0b.slot[1]; // #3549
                        mmad(l0c0, slot_345, slot_346, 128, 128, 128, false); // #3550
                        ev_l0a_valid.set(); // #3551
                        ev_l0b_valid.set(); // #3552
                        ev_c0_ready.set(); // #3553
                        WAIT_VEC<PIPE_S>(1); // #3554
                        ev_c0_ready.wait(); // #3555
                        l0c_to_ub(
                            slot_338, l0c0, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #3556
                        ev_c0_valid.set(); // #3557
                        const Tensor<bfloat16_t, Position::L1> slot_347 = l1_w1.slot[1]; // #3558
                        const Tensor<bfloat16_t, Position::UB> slot_348 = ub_cv_u.get(gu_beat_2); // #3559
                        ev_w1u_ready.wait(); // #3560
                        ev_l0a_valid.wait(); // #3561
                        const Tensor<bfloat16_t, Position::L0A> slot_349 = l0a.slot[0]; // #3562
                        const Tensor<bfloat16_t, Position::L1> view_264 = l1_x0; // #3563
                        l1_to_l0<false>(slot_349, view_264, 128, 256, 128, 128); // #3564
                        ev_l0a_ready.set(); // #3565
                        ev_l0b_valid.wait(); // #3566
                        const Tensor<bfloat16_t, Position::L0B> slot_350 = l0b.slot[0]; // #3567
                        const Tensor<bfloat16_t, Position::L1> view_265 = l1_w1.slot[1]; // #3568
                        l1_to_l0<true>(slot_350, view_265, 256, 128, 128, 128); // #3569
                        ev_l0b_ready.set(); // #3570
                        ev_l0a_ready.wait(); // #3571
                        ev_l0b_ready.wait(); // #3572
                        ev_c1_valid.wait(); // #3573
                        const Tensor<bfloat16_t, Position::L0A> slot_351 = l0a.slot[0]; // #3574
                        const Tensor<bfloat16_t, Position::L0B> slot_352 = l0b.slot[0]; // #3575
                        mmad(l0c1, slot_351, slot_352, 128, 128, 128, true); // #3576
                        ev_l0a_valid.set(); // #3577
                        ev_l0b_valid.set(); // #3578
                        ev_l0a_valid.wait(); // #3579
                        const Tensor<bfloat16_t, Position::L0A> slot_353 = l0a.slot[1]; // #3580
                        const Tensor<bfloat16_t, Position::L1> view_266 = l1_x0[16384]; // #3581
                        l1_to_l0<false>(slot_353, view_266, 128, 256, 128, 128); // #3582
                        ev_l0a_ready.set(); // #3583
                        ev_l0b_valid.wait(); // #3584
                        const Tensor<bfloat16_t, Position::L0B> slot_354 = l0b.slot[1]; // #3585
                        const Tensor<bfloat16_t, Position::L1> view_267 = l1_w1.slot[1][2048]; // #3586
                        l1_to_l0<true>(slot_354, view_267, 256, 128, 128, 128); // #3587
                        ev_w1u_valid.set(); // #3588
                        ev_l0b_ready.set(); // #3589
                        ev_l0a_ready.wait(); // #3590
                        ev_l0b_ready.wait(); // #3591
                        const Tensor<bfloat16_t, Position::L0A> slot_355 = l0a.slot[1]; // #3592
                        const Tensor<bfloat16_t, Position::L0B> slot_356 = l0b.slot[1]; // #3593
                        mmad(l0c1, slot_355, slot_356, 128, 128, 128, false); // #3594
                        ev_l0a_valid.set(); // #3595
                        ev_l0b_valid.set(); // #3596
                        ev_c1_ready.set(); // #3597
                        ev_c1_ready.wait(); // #3598
                        l0c_to_ub(
                            slot_348, l0c1, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #3599
                        ev_c1_valid.set(); // #3600
                    }
                    CUBE_READY<PIPE_FIX>(1); // #3602
                    const int32_t gu_beat_3 = gu_beat_2 + 1; // #3633
                    ev_x_valid.set(); // #3635
                    gu_beat_4_state = gu_beat_3; // #7777
                } else {
                    gu_beat_4_state = gu_beat_carry; // #7779
                }
                gu_beat_5_state = (int32_t)(gu_beat_4_state); // #7781 #7783
            } else {
                gu_beat_5_state = gu_beat_carry; // #7785
            }
            const int32_t gu_beat_5 = (int32_t)(gu_beat_5_state); // #7787
            if (step >= 2) { // #3644 #4249
                const int32_t tid_p = gid + ((step - 2) * G); // #3645 #3646 #3647
                const int32_t flat_e_p = tile_sched.load(tid_p * 4); // #3649 #3650
                const int32_t m0_p = tile_sched.load((tid_p * 4) + 2); // #3652 #3653 #3654
                const int32_t vm_p = tile_sched.load((tid_p * 4) + 3); // #3656 #3657 #3658
                const int32_t vm0_p = Min(128, vm_p); // #3659
                const int32_t vm1_p = Max(0, vm_p - 128); // #3660 #3661
                const int32_t h_row_base_r = ((gid * 2) + ((step - 2) & 1)) * 2560; // #3662 #3663 #3664 #3665 #3666
                WAIT_VEC<PIPE_S>(2); // #3667
                if (vm1_p > 0) { // #3668 #4246
                    ev_c0_valid.wait(); // #3669
                    ev_c1_valid.wait(); // #3670
                    ev_c2_valid.wait(); // #3671
                    ev_c3_valid.wait(); // #3672
                    const Tensor<bfloat16_t, Position::L1> slot_361 = l1_h0.slot[0]; // #3673
                    const Tensor<bfloat16_t, Position::L1> slot_362 = l1_h1.slot[0]; // #3674
                    const Tensor<bfloat16_t, Position::L1> slot_363 = l1_w2.slot[0]; // #3675
                    ev_hw2_valid.wait(); // #3676
                    if (vm0_p < 128) { // #3677 #3680
                        set_constant_to_l1(slot_361, (bfloat16_t)(0.0f), 1024); // #3678
                        PipeBarrier<PIPE_MTE2>(); // #3679
                    }
                    const GMTensor<bfloat16_t> view_269 = h_ws[(h_row_base_r * 128)]; // #3685
                    gm_to_l1_nd2nz(slot_361, view_269, vm0_p, 128, 128, 128); // #3686
                    if (vm1_p < 128) { // #3687 #3690
                        set_constant_to_l1(slot_362, (bfloat16_t)(0.0f), 1024); // #3688
                        PipeBarrier<PIPE_MTE2>(); // #3689
                    }
                    const GMTensor<bfloat16_t> view_270 = h_ws[((h_row_base_r + 128) * 128)]; // #3692 #3697
                    gm_to_l1_nd2nz(slot_362, view_270, vm1_p, 128, 128, 128); // #3698
                    const GMTensor<bfloat16_t> view_271 = w_down[(flat_e_p * 327680)]; // #3699
                    gm_to_l1_nd2nz(slot_363, view_271, 128, 256, 128, 256); // #3700
                    ev_hw2_ready.set(); // #3701
                    for (int32_t j_pair = 0; j_pair < 4; j_pair += 1) { // #7793
                        const int32_t j0_ = j_pair * 2; // #3702
                        const int32_t j1_ = j0_ + 1; // #3703
                        const bool cmp_116 = j_pair == 0; // #3704
                        int32_t is_first_j_state = 0; // #7789
                        if (cmp_116) { // #3707
                            is_first_j_state = 1; // #7790
                        } else {
                            is_first_j_state = 0; // #7791
                        }
                        const int32_t is_first_j = (int32_t)(is_first_j_state); // #7792
                        const Tensor<bfloat16_t, Position::L1> slot_364 = l1_h0.slot[1]; // #3708
                        const Tensor<bfloat16_t, Position::L1> slot_365 = l1_h1.slot[1]; // #3709
                        const Tensor<bfloat16_t, Position::L1> slot_366 = l1_w2.slot[1]; // #3710
                        const int32_t col_off_1 = j1_ * 128; // #3711
                        const int32_t h_row_2 = j1_ * 256; // #3712
                        ev_hw2_valid.wait(); // #3713
                        const bool cmp_117 = vm0_p < 128; // #3714
                        if (cmp_117) { // #3717
                            set_constant_to_l1(slot_364, (bfloat16_t)(0.0f), 1024); // #3715
                            PipeBarrier<PIPE_MTE2>(); // #3716
                        }
                        const int32_t add_329 = h_row_base_r + h_row_2; // #3718
                        const GMTensor<bfloat16_t> view_272 = h_ws[(add_329 * 128)]; // #3722
                        gm_to_l1_nd2nz(slot_364, view_272, vm0_p, 128, 128, 128); // #3723
                        const bool cmp_118 = vm1_p < 128; // #3724
                        if (cmp_118) { // #3727
                            set_constant_to_l1(slot_365, (bfloat16_t)(0.0f), 1024); // #3725
                            PipeBarrier<PIPE_MTE2>(); // #3726
                        }
                        const GMTensor<bfloat16_t> view_273 = h_ws[((add_329 + 128) * 128)]; // #3729 #3734
                        gm_to_l1_nd2nz(slot_365, view_273, vm1_p, 128, 128, 128); // #3735
                        const GMTensor<bfloat16_t> view_274 =
                            w_down[((flat_e_p * 327680) + (col_off_1 * 256))]; // #3738
                        gm_to_l1_nd2nz(slot_366, view_274, 128, 256, 128, 256); // #3739
                        ev_hw2_ready.set(); // #3740
                        const Tensor<bfloat16_t, Position::L1> slot_367 = l1_h0.slot[0]; // #3741
                        const Tensor<bfloat16_t, Position::L1> slot_368 = l1_h1.slot[0]; // #3742
                        const Tensor<bfloat16_t, Position::L1> slot_369 = l1_w2.slot[0]; // #3743
                        ev_hw2_ready.wait(); // #3744
                        ev_l0a_valid.wait(); // #3745
                        const Tensor<bfloat16_t, Position::L0A> slot_370 = l0a.slot[0]; // #3746
                        l1_to_l0<false>(slot_370, slot_367, 128, 128, 128, 128); // #3747
                        ev_l0a_ready.set(); // #3748
                        ev_l0b_valid.wait(); // #3749
                        const Tensor<bfloat16_t, Position::L0B> slot_371 = l0b.slot[0]; // #3750
                        const Tensor<bfloat16_t, Position::L1> view_275 = l1_w2.slot[0]; // #3751
                        l1_to_l0<true>(slot_371, view_275, 128, 256, 128, 128); // #3752
                        ev_l0b_ready.set(); // #3753
                        ev_l0a_ready.wait(); // #3754
                        ev_l0b_ready.wait(); // #3755
                        const bool cmp_119 = is_first_j != 0; // #3756
                        if (cmp_119) { // #3763
                            const Tensor<bfloat16_t, Position::L0A> slot_372 = l0a.slot[0]; // #3757
                            const Tensor<bfloat16_t, Position::L0B> slot_373 = l0b.slot[0]; // #3758
                            mmad(l0c0, slot_372, slot_373, 128, 128, 128, true); // #3759
                        } else {
                            const Tensor<bfloat16_t, Position::L0A> slot_374 = l0a.slot[0]; // #3760
                            const Tensor<bfloat16_t, Position::L0B> slot_375 = l0b.slot[0]; // #3761
                            mmad(l0c0, slot_374, slot_375, 128, 128, 128, false); // #3762
                        }
                        ev_l0a_valid.wait(); // #3764
                        const Tensor<bfloat16_t, Position::L0A> slot_376 = l0a.slot[1]; // #3765
                        l1_to_l0<false>(slot_376, slot_368, 128, 128, 128, 128); // #3766
                        ev_l0a_ready.set(); // #3767
                        ev_l0a_ready.wait(); // #3768
                        if (cmp_119) { // #3776
                            const Tensor<bfloat16_t, Position::L0A> slot_377 = l0a.slot[1]; // #3770
                            const Tensor<bfloat16_t, Position::L0B> slot_378 = l0b.slot[0]; // #3771
                            mmad(l0c2, slot_377, slot_378, 128, 128, 128, true); // #3772
                        } else {
                            const Tensor<bfloat16_t, Position::L0A> slot_379 = l0a.slot[1]; // #3773
                            const Tensor<bfloat16_t, Position::L0B> slot_380 = l0b.slot[0]; // #3774
                            mmad(l0c2, slot_379, slot_380, 128, 128, 128, false); // #3775
                        }
                        ev_l0b_valid.set(); // #3777
                        ev_l0b_valid.wait(); // #3778
                        const Tensor<bfloat16_t, Position::L0B> slot_381 = l0b.slot[1]; // #3779
                        const Tensor<bfloat16_t, Position::L1> view_276 = l1_w2.slot[0][16384]; // #3780
                        l1_to_l0<true>(slot_381, view_276, 128, 256, 128, 128); // #3781
                        ev_hw2_valid.set(); // #3782
                        ev_l0b_ready.set(); // #3783
                        ev_l0b_ready.wait(); // #3784
                        if (cmp_119) { // #3800
                            const Tensor<bfloat16_t, Position::L0A> slot_382 = l0a.slot[0]; // #3786
                            const Tensor<bfloat16_t, Position::L0B> slot_383 = l0b.slot[1]; // #3787
                            mmad(l0c1, slot_382, slot_383, 128, 128, 128, true); // #3788
                            ev_l0a_valid.set(); // #3789
                            const Tensor<bfloat16_t, Position::L0A> slot_384 = l0a.slot[1]; // #3790
                            const Tensor<bfloat16_t, Position::L0B> slot_385 = l0b.slot[1]; // #3791
                            mmad(l0c3, slot_384, slot_385, 128, 128, 128, true); // #3792
                        } else {
                            const Tensor<bfloat16_t, Position::L0A> slot_386 = l0a.slot[0]; // #3793
                            const Tensor<bfloat16_t, Position::L0B> slot_387 = l0b.slot[1]; // #3794
                            mmad(l0c1, slot_386, slot_387, 128, 128, 128, false); // #3795
                            ev_l0a_valid.set(); // #3796
                            const Tensor<bfloat16_t, Position::L0A> slot_388 = l0a.slot[1]; // #3797
                            const Tensor<bfloat16_t, Position::L0B> slot_389 = l0b.slot[1]; // #3798
                            mmad(l0c3, slot_388, slot_389, 128, 128, 128, false); // #3799
                        }
                        ev_l0a_valid.set(); // #3801
                        ev_l0b_valid.set(); // #3802
                        const Tensor<bfloat16_t, Position::L1> slot_390 = l1_h0.slot[0]; // #3803
                        const Tensor<bfloat16_t, Position::L1> slot_391 = l1_h1.slot[0]; // #3804
                        const Tensor<bfloat16_t, Position::L1> slot_392 = l1_w2.slot[0]; // #3805
                        const int32_t add_338 = j0_ + 2; // #3806
                        const int32_t col_off_2 = add_338 * 128; // #3807
                        const int32_t h_row_3 = add_338 * 256; // #3808
                        ev_hw2_valid.wait(); // #3809
                        if (cmp_117) { // #3813
                            set_constant_to_l1(slot_390, (bfloat16_t)(0.0f), 1024); // #3811
                            PipeBarrier<PIPE_MTE2>(); // #3812
                        }
                        const int32_t add_339 = h_row_base_r + h_row_3; // #3814
                        const GMTensor<bfloat16_t> view_277 = h_ws[(add_339 * 128)]; // #3818
                        gm_to_l1_nd2nz(slot_390, view_277, vm0_p, 128, 128, 128); // #3819
                        if (cmp_118) { // #3823
                            set_constant_to_l1(slot_391, (bfloat16_t)(0.0f), 1024); // #3821
                            PipeBarrier<PIPE_MTE2>(); // #3822
                        }
                        const GMTensor<bfloat16_t> view_278 = h_ws[((add_339 + 128) * 128)]; // #3825 #3830
                        gm_to_l1_nd2nz(slot_391, view_278, vm1_p, 128, 128, 128); // #3831
                        const GMTensor<bfloat16_t> view_279 =
                            w_down[((flat_e_p * 327680) + (col_off_2 * 256))]; // #3834
                        gm_to_l1_nd2nz(slot_392, view_279, 128, 256, 128, 256); // #3835
                        ev_hw2_ready.set(); // #3836
                        const Tensor<bfloat16_t, Position::L1> slot_393 = l1_h0.slot[1]; // #3837
                        const Tensor<bfloat16_t, Position::L1> slot_394 = l1_h1.slot[1]; // #3838
                        const Tensor<bfloat16_t, Position::L1> slot_395 = l1_w2.slot[1]; // #3839
                        ev_hw2_ready.wait(); // #3840
                        ev_l0a_valid.wait(); // #3841
                        const Tensor<bfloat16_t, Position::L0A> slot_396 = l0a.slot[0]; // #3842
                        l1_to_l0<false>(slot_396, slot_393, 128, 128, 128, 128); // #3843
                        ev_l0a_ready.set(); // #3844
                        ev_l0b_valid.wait(); // #3845
                        const Tensor<bfloat16_t, Position::L0B> slot_397 = l0b.slot[0]; // #3846
                        const Tensor<bfloat16_t, Position::L1> view_280 = l1_w2.slot[1]; // #3847
                        l1_to_l0<true>(slot_397, view_280, 128, 256, 128, 128); // #3848
                        ev_l0b_ready.set(); // #3849
                        ev_l0a_ready.wait(); // #3850
                        ev_l0b_ready.wait(); // #3851
                        const Tensor<bfloat16_t, Position::L0A> slot_398 = l0a.slot[0]; // #3852
                        const Tensor<bfloat16_t, Position::L0B> slot_399 = l0b.slot[0]; // #3853
                        mmad(l0c0, slot_398, slot_399, 128, 128, 128, false); // #3854
                        ev_l0a_valid.wait(); // #3855
                        const Tensor<bfloat16_t, Position::L0A> slot_400 = l0a.slot[1]; // #3856
                        l1_to_l0<false>(slot_400, slot_394, 128, 128, 128, 128); // #3857
                        ev_l0a_ready.set(); // #3858
                        ev_l0a_ready.wait(); // #3859
                        const Tensor<bfloat16_t, Position::L0A> slot_401 = l0a.slot[1]; // #3860
                        const Tensor<bfloat16_t, Position::L0B> slot_402 = l0b.slot[0]; // #3861
                        mmad(l0c2, slot_401, slot_402, 128, 128, 128, false); // #3862
                        ev_l0b_valid.set(); // #3863
                        ev_l0b_valid.wait(); // #3864
                        const Tensor<bfloat16_t, Position::L0B> slot_403 = l0b.slot[1]; // #3865
                        const Tensor<bfloat16_t, Position::L1> view_281 = l1_w2.slot[1][16384]; // #3866
                        l1_to_l0<true>(slot_403, view_281, 128, 256, 128, 128); // #3867
                        ev_hw2_valid.set(); // #3868
                        ev_l0b_ready.set(); // #3869
                        ev_l0b_ready.wait(); // #3870
                        const Tensor<bfloat16_t, Position::L0A> slot_404 = l0a.slot[0]; // #3871
                        const Tensor<bfloat16_t, Position::L0B> slot_405 = l0b.slot[1]; // #3872
                        mmad(l0c1, slot_404, slot_405, 128, 128, 128, false); // #3873
                        ev_l0a_valid.set(); // #3874
                        const Tensor<bfloat16_t, Position::L0A> slot_406 = l0a.slot[1]; // #3875
                        const Tensor<bfloat16_t, Position::L0B> slot_407 = l0b.slot[1]; // #3876
                        mmad(l0c3, slot_406, slot_407, 128, 128, 128, false); // #3877
                        ev_l0a_valid.set(); // #3878
                        ev_l0b_valid.set(); // #3879
                    }
                    const Tensor<bfloat16_t, Position::L1> slot_408 = l1_h0.slot[1]; // #3882
                    const Tensor<bfloat16_t, Position::L1> slot_409 = l1_h1.slot[1]; // #3883
                    const Tensor<bfloat16_t, Position::L1> slot_410 = l1_w2.slot[1]; // #3884
                    ev_hw2_valid.wait(); // #3885
                    if (vm0_p < 128) { // #3886 #3889
                        set_constant_to_l1(slot_408, (bfloat16_t)(0.0f), 1024); // #3887
                        PipeBarrier<PIPE_MTE2>(); // #3888
                    }
                    const int32_t add_348 = h_row_base_r + 2304; // #3890
                    const GMTensor<bfloat16_t> view_282 = h_ws[(add_348 * 128)]; // #3894
                    gm_to_l1_nd2nz(slot_408, view_282, vm0_p, 128, 128, 128); // #3895
                    if (vm1_p < 128) { // #3896 #3899
                        set_constant_to_l1(slot_409, (bfloat16_t)(0.0f), 1024); // #3897
                        PipeBarrier<PIPE_MTE2>(); // #3898
                    }
                    const GMTensor<bfloat16_t> view_283 = h_ws[((add_348 + 128) * 128)]; // #3901 #3906
                    gm_to_l1_nd2nz(slot_409, view_283, vm1_p, 128, 128, 128); // #3907
                    const GMTensor<bfloat16_t> view_284 = w_down[((flat_e_p * 327680) + 294912)]; // #3908
                    gm_to_l1_nd2nz(slot_410, view_284, 128, 256, 128, 256); // #3909
                    ev_hw2_ready.set(); // #3910
                    const Tensor<bfloat16_t, Position::L1> slot_411 = l1_h0.slot[0]; // #3911
                    const Tensor<bfloat16_t, Position::L1> slot_412 = l1_h1.slot[0]; // #3912
                    const Tensor<bfloat16_t, Position::L1> slot_413 = l1_w2.slot[0]; // #3913
                    ev_hw2_ready.wait(); // #3914
                    ev_l0a_valid.wait(); // #3915
                    const Tensor<bfloat16_t, Position::L0A> slot_414 = l0a.slot[0]; // #3916
                    l1_to_l0<false>(slot_414, slot_411, 128, 128, 128, 128); // #3917
                    ev_l0a_ready.set(); // #3918
                    ev_l0b_valid.wait(); // #3919
                    const Tensor<bfloat16_t, Position::L0B> slot_415 = l0b.slot[0]; // #3920
                    const Tensor<bfloat16_t, Position::L1> view_285 = l1_w2.slot[0]; // #3921
                    l1_to_l0<true>(slot_415, view_285, 128, 256, 128, 128); // #3922
                    ev_l0b_ready.set(); // #3923
                    ev_l0a_ready.wait(); // #3924
                    ev_l0b_ready.wait(); // #3925
                    const Tensor<bfloat16_t, Position::L0A> slot_416 = l0a.slot[0]; // #3926
                    const Tensor<bfloat16_t, Position::L0B> slot_417 = l0b.slot[0]; // #3927
                    mmad(l0c0, slot_416, slot_417, 128, 128, 128, false); // #3928
                    ev_l0a_valid.wait(); // #3929
                    const Tensor<bfloat16_t, Position::L0A> slot_418 = l0a.slot[1]; // #3930
                    l1_to_l0<false>(slot_418, slot_412, 128, 128, 128, 128); // #3931
                    ev_l0a_ready.set(); // #3932
                    ev_l0a_ready.wait(); // #3933
                    const Tensor<bfloat16_t, Position::L0A> slot_419 = l0a.slot[1]; // #3934
                    const Tensor<bfloat16_t, Position::L0B> slot_420 = l0b.slot[0]; // #3935
                    mmad(l0c2, slot_419, slot_420, 128, 128, 128, false); // #3936
                    ev_l0b_valid.set(); // #3937
                    ev_l0b_valid.wait(); // #3938
                    const Tensor<bfloat16_t, Position::L0B> slot_421 = l0b.slot[1]; // #3939
                    const Tensor<bfloat16_t, Position::L1> view_286 = l1_w2.slot[0][16384]; // #3940
                    l1_to_l0<true>(slot_421, view_286, 128, 256, 128, 128); // #3941
                    ev_hw2_valid.set(); // #3942
                    ev_l0b_ready.set(); // #3943
                    ev_l0b_ready.wait(); // #3944
                    const Tensor<bfloat16_t, Position::L0A> slot_422 = l0a.slot[0]; // #3945
                    const Tensor<bfloat16_t, Position::L0B> slot_423 = l0b.slot[1]; // #3946
                    mmad(l0c1, slot_422, slot_423, 128, 128, 128, false); // #3947
                    ev_l0a_valid.set(); // #3948
                    const Tensor<bfloat16_t, Position::L0A> slot_424 = l0a.slot[1]; // #3949
                    const Tensor<bfloat16_t, Position::L0B> slot_425 = l0b.slot[1]; // #3950
                    mmad(l0c3, slot_424, slot_425, 128, 128, 128, false); // #3951
                    ev_l0a_valid.set(); // #3952
                    ev_l0b_valid.set(); // #3953
                    const Tensor<bfloat16_t, Position::L1> slot_426 = l1_h0.slot[1]; // #3954
                    const Tensor<bfloat16_t, Position::L1> slot_427 = l1_h1.slot[1]; // #3955
                    const Tensor<bfloat16_t, Position::L1> slot_428 = l1_w2.slot[1]; // #3956
                    ev_hw2_ready.wait(); // #3957
                    ev_l0a_valid.wait(); // #3958
                    const Tensor<bfloat16_t, Position::L0A> slot_429 = l0a.slot[0]; // #3959
                    l1_to_l0<false>(slot_429, slot_426, 128, 128, 128, 128); // #3960
                    ev_l0a_ready.set(); // #3961
                    ev_l0b_valid.wait(); // #3962
                    const Tensor<bfloat16_t, Position::L0B> slot_430 = l0b.slot[0]; // #3963
                    const Tensor<bfloat16_t, Position::L1> view_287 = l1_w2.slot[1]; // #3964
                    l1_to_l0<true>(slot_430, view_287, 128, 256, 128, 128); // #3965
                    ev_l0b_ready.set(); // #3966
                    ev_l0a_ready.wait(); // #3967
                    ev_l0b_ready.wait(); // #3968
                    const Tensor<bfloat16_t, Position::L0A> slot_431 = l0a.slot[0]; // #3969
                    const Tensor<bfloat16_t, Position::L0B> slot_432 = l0b.slot[0]; // #3970
                    mmad(l0c0, slot_431, slot_432, 128, 128, 128, false); // #3971
                    ev_l0a_valid.wait(); // #3972
                    const Tensor<bfloat16_t, Position::L0A> slot_433 = l0a.slot[1]; // #3973
                    l1_to_l0<false>(slot_433, slot_427, 128, 128, 128, 128); // #3974
                    ev_l0a_ready.set(); // #3975
                    ev_l0a_ready.wait(); // #3976
                    const Tensor<bfloat16_t, Position::L0A> slot_434 = l0a.slot[1]; // #3977
                    const Tensor<bfloat16_t, Position::L0B> slot_435 = l0b.slot[0]; // #3978
                    mmad(l0c2, slot_434, slot_435, 128, 128, 128, false); // #3979
                    ev_l0b_valid.set(); // #3980
                    ev_l0b_valid.wait(); // #3981
                    const Tensor<bfloat16_t, Position::L0B> slot_436 = l0b.slot[1]; // #3982
                    const Tensor<bfloat16_t, Position::L1> view_288 = l1_w2.slot[1][16384]; // #3983
                    l1_to_l0<true>(slot_436, view_288, 128, 256, 128, 128); // #3984
                    ev_hw2_valid.set(); // #3985
                    ev_l0b_ready.set(); // #3986
                    ev_l0b_ready.wait(); // #3987
                    const Tensor<bfloat16_t, Position::L0A> slot_437 = l0a.slot[0]; // #3988
                    const Tensor<bfloat16_t, Position::L0B> slot_438 = l0b.slot[1]; // #3989
                    mmad(l0c1, slot_437, slot_438, 128, 128, 128, false); // #3990
                    ev_l0a_valid.set(); // #3991
                    const Tensor<bfloat16_t, Position::L0A> slot_439 = l0a.slot[1]; // #3992
                    const Tensor<bfloat16_t, Position::L0B> slot_440 = l0b.slot[1]; // #3993
                    mmad(l0c3, slot_439, slot_440, 128, 128, 128, false); // #3994
                    ev_l0a_valid.set(); // #3995
                    ev_l0b_valid.set(); // #3996
                    ev_c0_ready.set(); // #3997
                    ev_c1_ready.set(); // #3998
                    ev_c2_ready.set(); // #3999
                    ev_c3_ready.set(); // #4000
                    ev_c0_ready.wait(); // #4001
                    const GMTensor<bfloat16_t> view_289 = sorted_output[(m0_p * 256)]; // #4004
                    l0c_to_gm_nz2nd(view_289, l0c0, vm0_p, 128, 256, 128, false, 0.0f, 0, false, false, 4); // #4005
                    ev_c0_valid.set(); // #4006
                    ev_c1_ready.wait(); // #4007
                    const GMTensor<bfloat16_t> view_290 = sorted_output[((m0_p * 256) + 128)]; // #4010
                    l0c_to_gm_nz2nd(
                        view_290, l0c1, vm0_p, 128, 256, 128, false, 0.0f, 0, false, false, 4, 0, false); // #4011
                    ev_c1_valid.set(); // #4012
                    ev_c2_ready.wait(); // #4013
                    const int32_t add_358 = m0_p + 128; // #4014
                    const GMTensor<bfloat16_t> view_291 = sorted_output[(add_358 * 256)]; // #4018
                    l0c_to_gm_nz2nd(
                        view_291, l0c2, vm1_p, 128, 256, 128, false, 0.0f, 0, false, false, 4, 0, false); // #4019
                    ev_c2_valid.set(); // #4020
                    ev_c3_ready.wait(); // #4021
                    const GMTensor<bfloat16_t> view_292 = sorted_output[((add_358 * 256) + 128)]; // #4026
                    l0c_to_gm_nz2nd(
                        view_292, l0c3, vm1_p, 128, 256, 128, false, 0.0f, 0, false, false, 4, 0, false); // #4027
                    ev_c3_valid.set(); // #4028
                } else {
                    ev_c0_valid.wait(); // #4029
                    ev_c1_valid.wait(); // #4030
                    const Tensor<bfloat16_t, Position::L1> slot_441 = l1_h0.slot[0]; // #4031
                    const Tensor<bfloat16_t, Position::L1> slot_442 = l1_w2.slot[0]; // #4032
                    ev_hw2_valid.wait(); // #4033
                    if (vm0_p < 128) { // #4034 #4037
                        set_constant_to_l1(slot_441, (bfloat16_t)(0.0f), 1024); // #4035
                        PipeBarrier<PIPE_MTE2>(); // #4036
                    }
                    const GMTensor<bfloat16_t> view_293 = h_ws[(h_row_base_r * 128)]; // #4042
                    gm_to_l1_nd2nz(slot_441, view_293, vm0_p, 128, 128, 128); // #4043
                    const GMTensor<bfloat16_t> view_294 = w_down[(flat_e_p * 327680)]; // #4044
                    gm_to_l1_nd2nz(slot_442, view_294, 128, 256, 128, 256); // #4045
                    ev_hw2_ready.set(); // #4046
                    for (int32_t j_pair_1 = 0; j_pair_1 < 4; j_pair_1 += 1) { // #7798
                        const int32_t j0_1 = j_pair_1 * 2; // #4047
                        const int32_t j1_1 = j0_1 + 1; // #4048
                        const bool cmp_127 = j_pair_1 == 0; // #4049
                        int32_t is_first_j_1_state = 0; // #7794
                        if (cmp_127) { // #4052
                            is_first_j_1_state = 1; // #7795
                        } else {
                            is_first_j_1_state = 0; // #7796
                        }
                        const int32_t is_first_j_1 = (int32_t)(is_first_j_1_state); // #7797
                        const Tensor<bfloat16_t, Position::L1> slot_443 = l1_h0.slot[1]; // #4053
                        const Tensor<bfloat16_t, Position::L1> slot_444 = l1_w2.slot[1]; // #4054
                        const int32_t col_off_3 = j1_1 * 128; // #4055
                        const int32_t h_row_4 = j1_1 * 256; // #4056
                        ev_hw2_valid.wait(); // #4057
                        const bool cmp_128 = vm0_p < 128; // #4058
                        if (cmp_128) { // #4061
                            set_constant_to_l1(slot_443, (bfloat16_t)(0.0f), 1024); // #4059
                            PipeBarrier<PIPE_MTE2>(); // #4060
                        }
                        const GMTensor<bfloat16_t> view_295 = h_ws[((h_row_base_r + h_row_4) * 128)]; // #4062 #4066
                        gm_to_l1_nd2nz(slot_443, view_295, vm0_p, 128, 128, 128); // #4067
                        const GMTensor<bfloat16_t> view_296 =
                            w_down[((flat_e_p * 327680) + (col_off_3 * 256))]; // #4070
                        gm_to_l1_nd2nz(slot_444, view_296, 128, 256, 128, 256); // #4071
                        ev_hw2_ready.set(); // #4072
                        const Tensor<bfloat16_t, Position::L1> slot_445 = l1_h0.slot[0]; // #4073
                        const Tensor<bfloat16_t, Position::L1> slot_446 = l1_w2.slot[0]; // #4074
                        const Tensor<bfloat16_t, Position::L0A> slot_447 = l0a.slot[0]; // #4075
                        ev_hw2_ready.wait(); // #4076
                        ev_l0a_valid.wait(); // #4077
                        l1_to_l0<false>(slot_447, slot_445, 128, 128, 128, 128); // #4078
                        ev_l0a_ready.set(); // #4079
                        ev_l0b_valid.wait(); // #4080
                        const Tensor<bfloat16_t, Position::L0B> slot_448 = l0b.slot[0]; // #4081
                        const Tensor<bfloat16_t, Position::L1> view_297 = l1_w2.slot[0]; // #4082
                        l1_to_l0<true>(slot_448, view_297, 128, 256, 128, 128); // #4083
                        ev_l0b_ready.set(); // #4084
                        ev_l0a_ready.wait(); // #4085
                        ev_l0b_ready.wait(); // #4086
                        const bool cmp_129 = is_first_j_1 != 0; // #4087
                        if (cmp_129) { // #4092
                            const Tensor<bfloat16_t, Position::L0B> slot_449 = l0b.slot[0]; // #4088
                            mmad(l0c0, slot_447, slot_449, 128, 128, 128, true); // #4089
                        } else {
                            const Tensor<bfloat16_t, Position::L0B> slot_450 = l0b.slot[0]; // #4090
                            mmad(l0c0, slot_447, slot_450, 128, 128, 128, false); // #4091
                        }
                        ev_l0b_valid.set(); // #4093
                        ev_l0b_valid.wait(); // #4094
                        const Tensor<bfloat16_t, Position::L0B> slot_451 = l0b.slot[1]; // #4095
                        const Tensor<bfloat16_t, Position::L1> view_298 = l1_w2.slot[0][16384]; // #4096
                        l1_to_l0<true>(slot_451, view_298, 128, 256, 128, 128); // #4097
                        ev_hw2_valid.set(); // #4098
                        ev_l0b_ready.set(); // #4099
                        ev_l0b_ready.wait(); // #4100
                        if (cmp_129) { // #4106
                            const Tensor<bfloat16_t, Position::L0B> slot_452 = l0b.slot[1]; // #4102
                            mmad(l0c1, slot_447, slot_452, 128, 128, 128, true); // #4103
                        } else {
                            const Tensor<bfloat16_t, Position::L0B> slot_453 = l0b.slot[1]; // #4104
                            mmad(l0c1, slot_447, slot_453, 128, 128, 128, false); // #4105
                        }
                        ev_l0a_valid.set(); // #4107
                        ev_l0b_valid.set(); // #4108
                        const Tensor<bfloat16_t, Position::L1> slot_454 = l1_h0.slot[0]; // #4109
                        const Tensor<bfloat16_t, Position::L1> slot_455 = l1_w2.slot[0]; // #4110
                        const int32_t add_371 = j0_1 + 2; // #4111
                        const int32_t col_off_4 = add_371 * 128; // #4112
                        const int32_t h_row_5 = add_371 * 256; // #4113
                        ev_hw2_valid.wait(); // #4114
                        if (cmp_128) { // #4118
                            set_constant_to_l1(slot_454, (bfloat16_t)(0.0f), 1024); // #4116
                            PipeBarrier<PIPE_MTE2>(); // #4117
                        }
                        const GMTensor<bfloat16_t> view_299 = h_ws[((h_row_base_r + h_row_5) * 128)]; // #4119 #4123
                        gm_to_l1_nd2nz(slot_454, view_299, vm0_p, 128, 128, 128); // #4124
                        const GMTensor<bfloat16_t> view_300 =
                            w_down[((flat_e_p * 327680) + (col_off_4 * 256))]; // #4127
                        gm_to_l1_nd2nz(slot_455, view_300, 128, 256, 128, 256); // #4128
                        ev_hw2_ready.set(); // #4129
                        const Tensor<bfloat16_t, Position::L1> slot_456 = l1_h0.slot[1]; // #4130
                        const Tensor<bfloat16_t, Position::L1> slot_457 = l1_w2.slot[1]; // #4131
                        const Tensor<bfloat16_t, Position::L0A> slot_458 = l0a.slot[1]; // #4132
                        ev_hw2_ready.wait(); // #4133
                        ev_l0a_valid.wait(); // #4134
                        l1_to_l0<false>(slot_458, slot_456, 128, 128, 128, 128); // #4135
                        ev_l0a_ready.set(); // #4136
                        ev_l0b_valid.wait(); // #4137
                        const Tensor<bfloat16_t, Position::L0B> slot_459 = l0b.slot[0]; // #4138
                        const Tensor<bfloat16_t, Position::L1> view_301 = l1_w2.slot[1]; // #4139
                        l1_to_l0<true>(slot_459, view_301, 128, 256, 128, 128); // #4140
                        ev_l0b_ready.set(); // #4141
                        ev_l0a_ready.wait(); // #4142
                        ev_l0b_ready.wait(); // #4143
                        const Tensor<bfloat16_t, Position::L0B> slot_460 = l0b.slot[0]; // #4144
                        mmad(l0c0, slot_458, slot_460, 128, 128, 128, false); // #4145
                        ev_l0b_valid.set(); // #4146
                        ev_l0b_valid.wait(); // #4147
                        const Tensor<bfloat16_t, Position::L0B> slot_461 = l0b.slot[1]; // #4148
                        const Tensor<bfloat16_t, Position::L1> view_302 = l1_w2.slot[1][16384]; // #4149
                        l1_to_l0<true>(slot_461, view_302, 128, 256, 128, 128); // #4150
                        ev_hw2_valid.set(); // #4151
                        ev_l0b_ready.set(); // #4152
                        ev_l0b_ready.wait(); // #4153
                        const Tensor<bfloat16_t, Position::L0B> slot_462 = l0b.slot[1]; // #4154
                        mmad(l0c1, slot_458, slot_462, 128, 128, 128, false); // #4155
                        ev_l0a_valid.set(); // #4156
                        ev_l0b_valid.set(); // #4157
                    }
                    const Tensor<bfloat16_t, Position::L1> slot_463 = l1_h0.slot[1]; // #4160
                    const Tensor<bfloat16_t, Position::L1> slot_464 = l1_w2.slot[1]; // #4161
                    ev_hw2_valid.wait(); // #4162
                    if (vm0_p < 128) { // #4163 #4166
                        set_constant_to_l1(slot_463, (bfloat16_t)(0.0f), 1024); // #4164
                        PipeBarrier<PIPE_MTE2>(); // #4165
                    }
                    const GMTensor<bfloat16_t> view_303 = h_ws[((h_row_base_r + 2304) * 128)]; // #4167 #4171
                    gm_to_l1_nd2nz(slot_463, view_303, vm0_p, 128, 128, 128); // #4172
                    const GMTensor<bfloat16_t> view_304 = w_down[((flat_e_p * 327680) + 294912)]; // #4173
                    gm_to_l1_nd2nz(slot_464, view_304, 128, 256, 128, 256); // #4174
                    ev_hw2_ready.set(); // #4175
                    const Tensor<bfloat16_t, Position::L1> slot_465 = l1_h0.slot[0]; // #4176
                    const Tensor<bfloat16_t, Position::L1> slot_466 = l1_w2.slot[0]; // #4177
                    const Tensor<bfloat16_t, Position::L0A> slot_467 = l0a.slot[0]; // #4178
                    ev_hw2_ready.wait(); // #4179
                    ev_l0a_valid.wait(); // #4180
                    l1_to_l0<false>(slot_467, slot_465, 128, 128, 128, 128); // #4181
                    ev_l0a_ready.set(); // #4182
                    ev_l0b_valid.wait(); // #4183
                    const Tensor<bfloat16_t, Position::L0B> slot_468 = l0b.slot[0]; // #4184
                    const Tensor<bfloat16_t, Position::L1> view_305 = l1_w2.slot[0]; // #4185
                    l1_to_l0<true>(slot_468, view_305, 128, 256, 128, 128); // #4186
                    ev_l0b_ready.set(); // #4187
                    ev_l0a_ready.wait(); // #4188
                    ev_l0b_ready.wait(); // #4189
                    const Tensor<bfloat16_t, Position::L0B> slot_469 = l0b.slot[0]; // #4190
                    mmad(l0c0, slot_467, slot_469, 128, 128, 128, false); // #4191
                    ev_l0b_valid.set(); // #4192
                    ev_l0b_valid.wait(); // #4193
                    const Tensor<bfloat16_t, Position::L0B> slot_470 = l0b.slot[1]; // #4194
                    const Tensor<bfloat16_t, Position::L1> view_306 = l1_w2.slot[0][16384]; // #4195
                    l1_to_l0<true>(slot_470, view_306, 128, 256, 128, 128); // #4196
                    ev_hw2_valid.set(); // #4197
                    ev_l0b_ready.set(); // #4198
                    ev_l0b_ready.wait(); // #4199
                    const Tensor<bfloat16_t, Position::L0B> slot_471 = l0b.slot[1]; // #4200
                    mmad(l0c1, slot_467, slot_471, 128, 128, 128, false); // #4201
                    ev_l0a_valid.set(); // #4202
                    ev_l0b_valid.set(); // #4203
                    const Tensor<bfloat16_t, Position::L1> slot_472 = l1_h0.slot[1]; // #4204
                    const Tensor<bfloat16_t, Position::L1> slot_473 = l1_w2.slot[1]; // #4205
                    const Tensor<bfloat16_t, Position::L0A> slot_474 = l0a.slot[1]; // #4206
                    ev_hw2_ready.wait(); // #4207
                    ev_l0a_valid.wait(); // #4208
                    l1_to_l0<false>(slot_474, slot_472, 128, 128, 128, 128); // #4209
                    ev_l0a_ready.set(); // #4210
                    ev_l0b_valid.wait(); // #4211
                    const Tensor<bfloat16_t, Position::L0B> slot_475 = l0b.slot[0]; // #4212
                    const Tensor<bfloat16_t, Position::L1> view_307 = l1_w2.slot[1]; // #4213
                    l1_to_l0<true>(slot_475, view_307, 128, 256, 128, 128); // #4214
                    ev_l0b_ready.set(); // #4215
                    ev_l0a_ready.wait(); // #4216
                    ev_l0b_ready.wait(); // #4217
                    const Tensor<bfloat16_t, Position::L0B> slot_476 = l0b.slot[0]; // #4218
                    mmad(l0c0, slot_474, slot_476, 128, 128, 128, false); // #4219
                    ev_l0b_valid.set(); // #4220
                    ev_l0b_valid.wait(); // #4221
                    const Tensor<bfloat16_t, Position::L0B> slot_477 = l0b.slot[1]; // #4222
                    const Tensor<bfloat16_t, Position::L1> view_308 = l1_w2.slot[1][16384]; // #4223
                    l1_to_l0<true>(slot_477, view_308, 128, 256, 128, 128); // #4224
                    ev_hw2_valid.set(); // #4225
                    ev_l0b_ready.set(); // #4226
                    ev_l0b_ready.wait(); // #4227
                    const Tensor<bfloat16_t, Position::L0B> slot_478 = l0b.slot[1]; // #4228
                    mmad(l0c1, slot_474, slot_478, 128, 128, 128, false); // #4229
                    ev_l0a_valid.set(); // #4230
                    ev_l0b_valid.set(); // #4231
                    ev_c0_ready.set(); // #4232
                    ev_c1_ready.set(); // #4233
                    ev_c0_ready.wait(); // #4234
                    const GMTensor<bfloat16_t> view_309 = sorted_output[(m0_p * 256)]; // #4237
                    l0c_to_gm_nz2nd(view_309, l0c0, vm0_p, 128, 256, 128, false, 0.0f, 0, false, false, 4); // #4238
                    ev_c0_valid.set(); // #4239
                    ev_c1_ready.wait(); // #4240
                    const GMTensor<bfloat16_t> view_310 = sorted_output[((m0_p * 256) + 128)]; // #4243
                    l0c_to_gm_nz2nd(
                        view_310, l0c1, vm0_p, 128, 256, 128, false, 0.0f, 0, false, false, 4, 0, false); // #4244
                    ev_c1_valid.set(); // #4245
                }
                CUBE_READY<PIPE_MTE2>(2); // #4247
                CUBE_READY<PIPE_FIX>(3); // #4248
            }
            gu_beat_6_state = gu_beat_5; // #7800
            max_marked_head_3_state = max_marked_head_2; // #7804
        }
    }
    if (my_sh_tiles > 0) { // #4274 #5182
        PipeBarrier<PIPE_ALL>(); // #4275
        const bool cmp_135 = has_mod != 0; // #4276
        int32_t n_down_k_pairs_state = 0; // #7826
        if (cmp_135) { // #4279
            n_down_k_pairs_state = 10; // #7827
        } else {
            n_down_k_pairs_state = 5; // #7828
        }
        const int32_t n_down_k_pairs = (int32_t)(n_down_k_pairs_state); // #7829
        set_fixpipe_spr<float, float>(true, false, 0.0f, 0, false, false);
        for (int32_t w_sh_2 = 0; w_sh_2 < n_sh_waves; w_sh_2 += 1) { // #7935
            const int32_t m0_idx_2 = w_sh_2 * 2; // #4280
            const int32_t m1_idx_2 = m0_idx_2 + 1; // #4281
            const int32_t rgid_7 = (G - 1) - gid; // #4282 #4283
            const int32_t sh_tid_6 = rgid_7 + (m0_idx_2 * G); // #4284 #4285
            const bool cmp_136 = sh_tid_6 < t0_sh; // #4289
            int32_t mod_id_41_state = 0; // #7830
            int32_t row_start_41_state = 0; // #7831
            int32_t vm_42_state = 0; // #7832
            if (cmp_136) { // #4318
                const int32_t row_start_37 = sh_tid_6 * 128; // #4291
                const int32_t vm_38 = Min(128, M0 - row_start_37); // #4292 #4293
                mod_id_41_state = 0; // #7833
                row_start_41_state = row_start_37; // #7834
                vm_42_state = vm_38; // #7835
            } else {
                const bool cmp_137 = sh_tid_6 < (t0_sh + t1_sh); // #4294 #4295
                int32_t mod_id_40_state = 0; // #7836
                int32_t row_start_40_state = 0; // #7837
                int32_t vm_41_state = 0; // #7838
                if (cmp_137) { // #4315
                    const int32_t local_t_12 = sh_tid_6 - t0_sh; // #4297
                    const int32_t row_start_38 = M0 + (local_t_12 * 128); // #4298 #4299
                    const int32_t vm_39 = Min(128, (M0 + M1) - row_start_38); // #4300 #4301 #4302
                    mod_id_40_state = 1; // #7839
                    row_start_40_state = row_start_38; // #7840
                    vm_41_state = vm_39; // #7841
                } else {
                    const int32_t local_t_13 = (sh_tid_6 - t0_sh) - t1_sh; // #4304 #4305
                    const int32_t add_385 = M0 + M1; // #4306
                    const int32_t row_start_39 = add_385 + (local_t_13 * 128); // #4307 #4308
                    const int32_t vm_40 = Min(128, (add_385 + M2) - row_start_39); // #4310 #4311 #4312
                    mod_id_40_state = 2; // #7842
                    row_start_40_state = row_start_39; // #7843
                    vm_41_state = vm_40; // #7844
                }
                const int32_t mod_id_40 = (int32_t)(mod_id_40_state); // #7845
                const int32_t row_start_40 = (int32_t)(row_start_40_state); // #7846
                const int32_t vm_41 = (int32_t)(vm_41_state); // #7847
                mod_id_41_state = mod_id_40; // #7848
                row_start_41_state = row_start_40; // #7849
                vm_42_state = vm_41; // #7850
            }
            const int32_t mod_id_41 = (int32_t)(mod_id_41_state); // #7851
            const int32_t row_start_41 = (int32_t)(row_start_41_state); // #7852
            const int32_t vm_42 = (int32_t)(vm_42_state); // #7853
            const bool cmp_138 = m1_idx_2 < my_sh_tiles; // #4323
            int32_t can_pair_17_state = 0; // #7854
            int32_t row_start1_3_state = 0; // #7855
            int32_t vm_sh1_5_state = 0; // #7856
            if (cmp_138) { // #4373
                const int32_t sh_tid_7 = rgid_7 + (m1_idx_2 * G); // #4326 #4327
                const bool cmp_139 = sh_tid_7 < t0_sh; // #4331
                int32_t mod_id_47_state = 0; // #7857
                int32_t row_start_47_state = 0; // #7858
                int32_t vm_48_state = 0; // #7859
                if (cmp_139) { // #4360
                    const int32_t row_start_43 = sh_tid_7 * 128; // #4333
                    const int32_t vm_44 = Min(128, M0 - row_start_43); // #4334 #4335
                    mod_id_47_state = 0; // #7860
                    row_start_47_state = row_start_43; // #7861
                    vm_48_state = vm_44; // #7862
                } else {
                    const bool cmp_140 = sh_tid_7 < (t0_sh + t1_sh); // #4336 #4337
                    int32_t mod_id_46_state = 0; // #7863
                    int32_t row_start_46_state = 0; // #7864
                    int32_t vm_47_state = 0; // #7865
                    if (cmp_140) { // #4357
                        const int32_t local_t_14 = sh_tid_7 - t0_sh; // #4339
                        const int32_t row_start_44 = M0 + (local_t_14 * 128); // #4340 #4341
                        const int32_t vm_45 = Min(128, (M0 + M1) - row_start_44); // #4342 #4343 #4344
                        mod_id_46_state = 1; // #7866
                        row_start_46_state = row_start_44; // #7867
                        vm_47_state = vm_45; // #7868
                    } else {
                        const int32_t local_t_15 = (sh_tid_7 - t0_sh) - t1_sh; // #4346 #4347
                        const int32_t add_390 = M0 + M1; // #4348
                        const int32_t row_start_45 = add_390 + (local_t_15 * 128); // #4349 #4350
                        const int32_t vm_46 = Min(128, (add_390 + M2) - row_start_45); // #4352 #4353 #4354
                        mod_id_46_state = 2; // #7869
                        row_start_46_state = row_start_45; // #7870
                        vm_47_state = vm_46; // #7871
                    }
                    const int32_t mod_id_46 = (int32_t)(mod_id_46_state); // #7872
                    const int32_t row_start_46 = (int32_t)(row_start_46_state); // #7873
                    const int32_t vm_47 = (int32_t)(vm_47_state); // #7874
                    mod_id_47_state = mod_id_46; // #7875
                    row_start_47_state = row_start_46; // #7876
                    vm_48_state = vm_47; // #7877
                }
                const int32_t mod_id_47 = (int32_t)(mod_id_47_state); // #7878
                const int32_t row_start_47 = (int32_t)(row_start_47_state); // #7879
                const int32_t vm_48 = (int32_t)(vm_48_state); // #7880
                const bool cmp_141 = has_mod == 0; // #4361
                int32_t can_pair_16_state = 0; // #7881
                if (cmp_141) { // #4370
                    can_pair_16_state = 1; // #7882
                } else {
                    const bool cmp_142 = mod_id_41 == mod_id_47; // #4363
                    int32_t can_pair_15_state = 0; // #7883
                    if (cmp_142) { // #4367
                        can_pair_15_state = 1; // #7884
                    } else {
                        can_pair_15_state = 0; // #7885
                    }
                    can_pair_16_state = (int32_t)(can_pair_15_state); // #7886 #7887
                }
                can_pair_17_state = (int32_t)(can_pair_16_state); // #7888 #7889
                row_start1_3_state = row_start_47; // #7890
                vm_sh1_5_state = vm_48; // #7891
            } else {
                can_pair_17_state = 0; // #7892
                row_start1_3_state = 0; // #7893
                vm_sh1_5_state = 0; // #7894
            }
            const int32_t can_pair_17 = (int32_t)(can_pair_17_state); // #7895
            const int32_t row_start1_3 = (int32_t)(row_start1_3_state); // #7896
            const int32_t vm_sh1_5 = (int32_t)(vm_sh1_5_state); // #7897
            if (can_pair_17 != 0) { // #4374 #5179
                const int32_t mul_80 = gid * M_max; // #4375
                const int32_t ws_base0_1 = (mul_80 + m0_idx_2) * n_sh_stripes; // #4376 #4377
                const int32_t ws_base1_1 = (mul_80 + m1_idx_2) * n_sh_stripes; // #4379 #4380
                for (int32_t np_idx = 0; np_idx < 12; np_idx += 1) { // #7903
                    const int32_t col0 = np_idx * 256; // #4381
                    const int32_t col1 = col0 + 128; // #4382
                    ev_c0_valid.wait(); // #4383
                    ev_c1_valid.wait(); // #4384
                    ev_c2_valid.wait(); // #4385
                    ev_c3_valid.wait(); // #4386
                    const Tensor<bfloat16_t, Position::L1> slot_479 = l1_h0.slot[0]; // #4387
                    const Tensor<bfloat16_t, Position::L1> slot_480 = l1_h1.slot[0]; // #4388
                    ev_hw2_valid.wait(); // #4389
                    if (vm_42 < 128) { // #4390 #4393
                        set_constant_to_l1(slot_479, (bfloat16_t)(0.0f), 1024); // #4391
                        PipeBarrier<PIPE_MTE2>(); // #4392
                    }
                    const GMTensor<bfloat16_t> view_313 = sh_ws[(ws_base0_1 * 16384)]; // #4394
                    gm_to_l1_nd2nz(slot_479, view_313, vm_42, 128, 128, 128); // #4395
                    if (vm_sh1_5 < 128) { // #4396 #4399
                        set_constant_to_l1(slot_480, (bfloat16_t)(0.0f), 1024); // #4397
                        PipeBarrier<PIPE_MTE2>(); // #4398
                    }
                    const GMTensor<bfloat16_t> view_314 = sh_ws[(ws_base1_1 * 16384)]; // #4400
                    gm_to_l1_nd2nz(slot_480, view_314, vm_sh1_5, 128, 128, 128); // #4401
                    const Tensor<bfloat16_t, Position::L1> view_315 = l1_x0; // #4402
                    const GMTensor<bfloat16_t> view_316 = w_sh_fc2[(col0 * 1280)]; // #4405
                    gm_to_l1_nd2nz(view_315, view_316, 128, 128, 128, 1280); // #4406
                    const Tensor<bfloat16_t, Position::L1> view_317 = l1_x1; // #4407
                    const GMTensor<bfloat16_t> view_318 = w_sh_fc2[(col1 * 1280)]; // #4410
                    gm_to_l1_nd2nz(view_317, view_318, 128, 128, 128, 1280); // #4411
                    ev_hw2_ready.set(); // #4412
                    const int32_t sub_280 = n_down_k_pairs + -1; // #4413
                    for (int32_t k_pair = 0; k_pair < sub_280; k_pair += 1) { // #7902
                        const int32_t k0_2 = k_pair * 2; // #4414
                        const int32_t k1_2 = k0_2 + 1; // #4415
                        const int32_t k2_2 = k0_2 + 2; // #4416
                        const bool cmp_146 = k_pair == 0; // #4417
                        int32_t is_first_k_state = 0; // #7898
                        if (cmp_146) { // #4420
                            is_first_k_state = 1; // #7899
                        } else {
                            is_first_k_state = 0; // #7900
                        }
                        const int32_t is_first_k = (int32_t)(is_first_k_state); // #7901
                        const Tensor<bfloat16_t, Position::L1> slot_481 = l1_h0.slot[1]; // #4421
                        const Tensor<bfloat16_t, Position::L1> slot_482 = l1_h1.slot[1]; // #4422
                        const int32_t add_397 = ws_base0_1 + k1_2; // #4423
                        const int32_t add_398 = ws_base1_1 + k1_2; // #4424
                        ev_hw2_valid.wait(); // #4425
                        const bool cmp_147 = vm_42 < 128; // #4426
                        if (cmp_147) { // #4429
                            set_constant_to_l1(slot_481, (bfloat16_t)(0.0f), 1024); // #4427
                            PipeBarrier<PIPE_MTE2>(); // #4428
                        }
                        const GMTensor<bfloat16_t> view_319 = sh_ws[(add_397 * 16384)]; // #4430
                        gm_to_l1_nd2nz(slot_481, view_319, vm_42, 128, 128, 128); // #4431
                        const bool cmp_148 = vm_sh1_5 < 128; // #4432
                        if (cmp_148) { // #4435
                            set_constant_to_l1(slot_482, (bfloat16_t)(0.0f), 1024); // #4433
                            PipeBarrier<PIPE_MTE2>(); // #4434
                        }
                        const GMTensor<bfloat16_t> view_320 = sh_ws[(add_398 * 16384)]; // #4436
                        gm_to_l1_nd2nz(slot_482, view_320, vm_sh1_5, 128, 128, 128); // #4437
                        const bool cmp_149 = k1_2 < 10; // #4438
                        if (cmp_149) { // #4456
                            const int32_t k_off = k1_2 * 128; // #4439
                            const Tensor<bfloat16_t, Position::L1> view_321 = l1_w2.slot[0]; // #4440
                            const GMTensor<bfloat16_t> view_322 = w_sh_fc2[((col0 * 1280) + k_off)]; // #4445
                            gm_to_l1_nd2nz(view_321, view_322, 128, 128, 128, 1280); // #4446
                        } else {
                            const int32_t sub_283 = k0_2 + -9; // #4447
                            const int32_t k_off_1 = sub_283 * 128; // #4448
                            const Tensor<bfloat16_t, Position::L1> view_323 = l1_w2.slot[0]; // #4449
                            const GMTensor<bfloat16_t> view_324 =
                                w_mod_fc2[(((mod_id_41 * 3932160) + (col0 * 1280)) + k_off_1)]; // #4454
                            gm_to_l1_nd2nz(view_323, view_324, 128, 128, 128, 1280); // #4455
                        }
                        if (cmp_149) { // #4475
                            const int32_t k_off_2 = k1_2 * 128; // #4458
                            const Tensor<bfloat16_t, Position::L1> view_325 = l1_w2.slot[1]; // #4459
                            const GMTensor<bfloat16_t> view_326 = w_sh_fc2[((col1 * 1280) + k_off_2)]; // #4464
                            gm_to_l1_nd2nz(view_325, view_326, 128, 128, 128, 1280); // #4465
                        } else {
                            const int32_t sub_288 = k0_2 + -9; // #4466
                            const int32_t k_off_3 = sub_288 * 128; // #4467
                            const Tensor<bfloat16_t, Position::L1> view_327 = l1_w2.slot[1]; // #4468
                            const GMTensor<bfloat16_t> view_328 =
                                w_mod_fc2[(((mod_id_41 * 3932160) + (col1 * 1280)) + k_off_3)]; // #4473
                            gm_to_l1_nd2nz(view_327, view_328, 128, 128, 128, 1280); // #4474
                        }
                        ev_hw2_ready.set(); // #4476
                        const Tensor<bfloat16_t, Position::L1> slot_483 = l1_h0.slot[0]; // #4477
                        const Tensor<bfloat16_t, Position::L1> slot_484 = l1_h1.slot[0]; // #4478
                        ev_hw2_ready.wait(); // #4479
                        ev_l0a_valid.wait(); // #4480
                        const Tensor<bfloat16_t, Position::L0A> slot_485 = l0a.slot[0]; // #4481
                        l1_to_l0<false>(slot_485, slot_483, 128, 128, 128, 128); // #4482
                        ev_l0a_ready.set(); // #4483
                        ev_l0b_valid.wait(); // #4484
                        const Tensor<bfloat16_t, Position::L0B> slot_486 = l0b.slot[0]; // #4485
                        const Tensor<bfloat16_t, Position::L1> view_329 = l1_x0; // #4486
                        l1_to_l0<false>(slot_486, view_329, 128, 256, 128, 128); // #4487
                        ev_l0b_ready.set(); // #4488
                        ev_l0a_ready.wait(); // #4489
                        ev_l0b_ready.wait(); // #4490
                        const bool cmp_151 = is_first_k != 0; // #4491
                        if (cmp_151) { // #4498
                            const Tensor<bfloat16_t, Position::L0A> slot_487 = l0a.slot[0]; // #4492
                            const Tensor<bfloat16_t, Position::L0B> slot_488 = l0b.slot[0]; // #4493
                            mmad(l0c0, slot_487, slot_488, 128, 128, 128, true); // #4494
                        } else {
                            const Tensor<bfloat16_t, Position::L0A> slot_489 = l0a.slot[0]; // #4495
                            const Tensor<bfloat16_t, Position::L0B> slot_490 = l0b.slot[0]; // #4496
                            mmad(l0c0, slot_489, slot_490, 128, 128, 128, false); // #4497
                        }
                        ev_l0a_valid.wait(); // #4499
                        const Tensor<bfloat16_t, Position::L0A> slot_491 = l0a.slot[1]; // #4500
                        l1_to_l0<false>(slot_491, slot_484, 128, 128, 128, 128); // #4501
                        ev_l0a_ready.set(); // #4502
                        ev_l0a_ready.wait(); // #4503
                        if (cmp_151) { // #4511
                            const Tensor<bfloat16_t, Position::L0A> slot_492 = l0a.slot[1]; // #4505
                            const Tensor<bfloat16_t, Position::L0B> slot_493 = l0b.slot[0]; // #4506
                            mmad(l0c2, slot_492, slot_493, 128, 128, 128, true); // #4507
                        } else {
                            const Tensor<bfloat16_t, Position::L0A> slot_494 = l0a.slot[1]; // #4508
                            const Tensor<bfloat16_t, Position::L0B> slot_495 = l0b.slot[0]; // #4509
                            mmad(l0c2, slot_494, slot_495, 128, 128, 128, false); // #4510
                        }
                        ev_l0b_valid.set(); // #4512
                        ev_l0b_valid.wait(); // #4513
                        const Tensor<bfloat16_t, Position::L0B> slot_496 = l0b.slot[1]; // #4514
                        const Tensor<bfloat16_t, Position::L1> view_330 = l1_x1; // #4515
                        l1_to_l0<false>(slot_496, view_330, 128, 256, 128, 128); // #4516
                        ev_hw2_valid.set(); // #4517
                        ev_l0b_ready.set(); // #4518
                        ev_l0b_ready.wait(); // #4519
                        if (cmp_151) { // #4535
                            const Tensor<bfloat16_t, Position::L0A> slot_497 = l0a.slot[0]; // #4521
                            const Tensor<bfloat16_t, Position::L0B> slot_498 = l0b.slot[1]; // #4522
                            mmad(l0c1, slot_497, slot_498, 128, 128, 128, true); // #4523
                            ev_l0a_valid.set(); // #4524
                            const Tensor<bfloat16_t, Position::L0A> slot_499 = l0a.slot[1]; // #4525
                            const Tensor<bfloat16_t, Position::L0B> slot_500 = l0b.slot[1]; // #4526
                            mmad(l0c3, slot_499, slot_500, 128, 128, 128, true); // #4527
                        } else {
                            const Tensor<bfloat16_t, Position::L0A> slot_501 = l0a.slot[0]; // #4528
                            const Tensor<bfloat16_t, Position::L0B> slot_502 = l0b.slot[1]; // #4529
                            mmad(l0c1, slot_501, slot_502, 128, 128, 128, false); // #4530
                            ev_l0a_valid.set(); // #4531
                            const Tensor<bfloat16_t, Position::L0A> slot_503 = l0a.slot[1]; // #4532
                            const Tensor<bfloat16_t, Position::L0B> slot_504 = l0b.slot[1]; // #4533
                            mmad(l0c3, slot_503, slot_504, 128, 128, 128, false); // #4534
                        }
                        ev_l0a_valid.set(); // #4536
                        ev_l0b_valid.set(); // #4537
                        const Tensor<bfloat16_t, Position::L1> slot_505 = l1_h0.slot[0]; // #4538
                        const Tensor<bfloat16_t, Position::L1> slot_506 = l1_h1.slot[0]; // #4539
                        const int32_t add_407 = ws_base0_1 + k2_2; // #4540
                        const int32_t add_408 = ws_base1_1 + k2_2; // #4541
                        ev_hw2_valid.wait(); // #4542
                        if (cmp_147) { // #4546
                            set_constant_to_l1(slot_505, (bfloat16_t)(0.0f), 1024); // #4544
                            PipeBarrier<PIPE_MTE2>(); // #4545
                        }
                        const GMTensor<bfloat16_t> view_331 = sh_ws[(add_407 * 16384)]; // #4547
                        gm_to_l1_nd2nz(slot_505, view_331, vm_42, 128, 128, 128); // #4548
                        if (cmp_148) { // #4552
                            set_constant_to_l1(slot_506, (bfloat16_t)(0.0f), 1024); // #4550
                            PipeBarrier<PIPE_MTE2>(); // #4551
                        }
                        const GMTensor<bfloat16_t> view_332 = sh_ws[(add_408 * 16384)]; // #4553
                        gm_to_l1_nd2nz(slot_506, view_332, vm_sh1_5, 128, 128, 128); // #4554
                        const bool cmp_156 = k2_2 < 10; // #4555
                        if (cmp_156) { // #4573
                            const int32_t k_off_4 = k2_2 * 128; // #4556
                            const Tensor<bfloat16_t, Position::L1> view_333 = l1_x0; // #4557
                            const GMTensor<bfloat16_t> view_334 = w_sh_fc2[((col0 * 1280) + k_off_4)]; // #4562
                            gm_to_l1_nd2nz(view_333, view_334, 128, 128, 128, 1280); // #4563
                        } else {
                            const int32_t sub_293 = k0_2 + -8; // #4564
                            const int32_t k_off_5 = sub_293 * 128; // #4565
                            const Tensor<bfloat16_t, Position::L1> view_335 = l1_x0; // #4566
                            const GMTensor<bfloat16_t> view_336 =
                                w_mod_fc2[(((mod_id_41 * 3932160) + (col0 * 1280)) + k_off_5)]; // #4571
                            gm_to_l1_nd2nz(view_335, view_336, 128, 128, 128, 1280); // #4572
                        }
                        if (cmp_156) { // #4592
                            const int32_t k_off_6 = k2_2 * 128; // #4575
                            const Tensor<bfloat16_t, Position::L1> view_337 = l1_x1; // #4576
                            const GMTensor<bfloat16_t> view_338 = w_sh_fc2[((col1 * 1280) + k_off_6)]; // #4581
                            gm_to_l1_nd2nz(view_337, view_338, 128, 128, 128, 1280); // #4582
                        } else {
                            const int32_t sub_298 = k0_2 + -8; // #4583
                            const int32_t k_off_7 = sub_298 * 128; // #4584
                            const Tensor<bfloat16_t, Position::L1> view_339 = l1_x1; // #4585
                            const GMTensor<bfloat16_t> view_340 =
                                w_mod_fc2[(((mod_id_41 * 3932160) + (col1 * 1280)) + k_off_7)]; // #4590
                            gm_to_l1_nd2nz(view_339, view_340, 128, 128, 128, 1280); // #4591
                        }
                        ev_hw2_ready.set(); // #4593
                        const Tensor<bfloat16_t, Position::L1> slot_507 = l1_h0.slot[1]; // #4594
                        const Tensor<bfloat16_t, Position::L1> slot_508 = l1_h1.slot[1]; // #4595
                        ev_hw2_ready.wait(); // #4596
                        ev_l0a_valid.wait(); // #4597
                        const Tensor<bfloat16_t, Position::L0A> slot_509 = l0a.slot[0]; // #4598
                        l1_to_l0<false>(slot_509, slot_507, 128, 128, 128, 128); // #4599
                        ev_l0a_ready.set(); // #4600
                        ev_l0b_valid.wait(); // #4601
                        const Tensor<bfloat16_t, Position::L0B> slot_510 = l0b.slot[0]; // #4602
                        const Tensor<bfloat16_t, Position::L1> view_341 = l1_w2.slot[0]; // #4603
                        l1_to_l0<false>(slot_510, view_341, 128, 256, 128, 128); // #4604
                        ev_l0b_ready.set(); // #4605
                        ev_l0a_ready.wait(); // #4606
                        ev_l0b_ready.wait(); // #4607
                        const Tensor<bfloat16_t, Position::L0A> slot_511 = l0a.slot[0]; // #4608
                        const Tensor<bfloat16_t, Position::L0B> slot_512 = l0b.slot[0]; // #4609
                        mmad(l0c0, slot_511, slot_512, 128, 128, 128, false); // #4610
                        ev_l0a_valid.wait(); // #4611
                        const Tensor<bfloat16_t, Position::L0A> slot_513 = l0a.slot[1]; // #4612
                        l1_to_l0<false>(slot_513, slot_508, 128, 128, 128, 128); // #4613
                        ev_l0a_ready.set(); // #4614
                        ev_l0a_ready.wait(); // #4615
                        const Tensor<bfloat16_t, Position::L0A> slot_514 = l0a.slot[1]; // #4616
                        const Tensor<bfloat16_t, Position::L0B> slot_515 = l0b.slot[0]; // #4617
                        mmad(l0c2, slot_514, slot_515, 128, 128, 128, false); // #4618
                        ev_l0b_valid.set(); // #4619
                        ev_l0b_valid.wait(); // #4620
                        const Tensor<bfloat16_t, Position::L0B> slot_516 = l0b.slot[1]; // #4621
                        const Tensor<bfloat16_t, Position::L1> view_342 = l1_w2.slot[1]; // #4622
                        l1_to_l0<false>(slot_516, view_342, 128, 256, 128, 128); // #4623
                        ev_hw2_valid.set(); // #4624
                        ev_l0b_ready.set(); // #4625
                        ev_l0b_ready.wait(); // #4626
                        const Tensor<bfloat16_t, Position::L0A> slot_517 = l0a.slot[0]; // #4627
                        const Tensor<bfloat16_t, Position::L0B> slot_518 = l0b.slot[1]; // #4628
                        mmad(l0c1, slot_517, slot_518, 128, 128, 128, false); // #4629
                        ev_l0a_valid.set(); // #4630
                        const Tensor<bfloat16_t, Position::L0A> slot_519 = l0a.slot[1]; // #4631
                        const Tensor<bfloat16_t, Position::L0B> slot_520 = l0b.slot[1]; // #4632
                        mmad(l0c3, slot_519, slot_520, 128, 128, 128, false); // #4633
                        ev_l0a_valid.set(); // #4634
                        ev_l0b_valid.set(); // #4635
                    }
                    const int32_t sub_301 = n_down_k_pairs + -1; // #4638
                    const int32_t k_last0 = sub_301 * 2; // #4639
                    const int32_t k_last1 = k_last0 + 1; // #4640
                    const Tensor<bfloat16_t, Position::L1> slot_521 = l1_h0.slot[1]; // #4641
                    const Tensor<bfloat16_t, Position::L1> slot_522 = l1_h1.slot[1]; // #4642
                    const int32_t add_417 = ws_base0_1 + k_last1; // #4643
                    const int32_t add_418 = ws_base1_1 + k_last1; // #4644
                    ev_hw2_valid.wait(); // #4645
                    if (vm_42 < 128) { // #4646 #4649
                        set_constant_to_l1(slot_521, (bfloat16_t)(0.0f), 1024); // #4647
                        PipeBarrier<PIPE_MTE2>(); // #4648
                    }
                    const GMTensor<bfloat16_t> view_343 = sh_ws[(add_417 * 16384)]; // #4650
                    gm_to_l1_nd2nz(slot_521, view_343, vm_42, 128, 128, 128); // #4651
                    if (vm_sh1_5 < 128) { // #4652 #4655
                        set_constant_to_l1(slot_522, (bfloat16_t)(0.0f), 1024); // #4653
                        PipeBarrier<PIPE_MTE2>(); // #4654
                    }
                    const GMTensor<bfloat16_t> view_344 = sh_ws[(add_418 * 16384)]; // #4656
                    gm_to_l1_nd2nz(slot_522, view_344, vm_sh1_5, 128, 128, 128); // #4657
                    const bool cmp_160 = k_last1 < 10; // #4658
                    if (cmp_160) { // #4676
                        const int32_t k_off_8 = k_last1 * 128; // #4659
                        const Tensor<bfloat16_t, Position::L1> view_345 = l1_w2.slot[0]; // #4660
                        const GMTensor<bfloat16_t> view_346 = w_sh_fc2[((col0 * 1280) + k_off_8)]; // #4665
                        gm_to_l1_nd2nz(view_345, view_346, 128, 128, 128, 1280); // #4666
                    } else {
                        const int32_t k_off_9 = (k_last1 - 10) * 128; // #4667 #4668
                        const Tensor<bfloat16_t, Position::L1> view_347 = l1_w2.slot[0]; // #4669
                        const GMTensor<bfloat16_t> view_348 =
                            w_mod_fc2[(((mod_id_41 * 3932160) + (col0 * 1280)) + k_off_9)]; // #4674
                        gm_to_l1_nd2nz(view_347, view_348, 128, 128, 128, 1280); // #4675
                    }
                    if (cmp_160) { // #4695
                        const int32_t k_off_10 = k_last1 * 128; // #4678
                        const Tensor<bfloat16_t, Position::L1> view_349 = l1_w2.slot[1]; // #4679
                        const GMTensor<bfloat16_t> view_350 = w_sh_fc2[((col1 * 1280) + k_off_10)]; // #4684
                        gm_to_l1_nd2nz(view_349, view_350, 128, 128, 128, 1280); // #4685
                    } else {
                        const int32_t k_off_11 = (k_last1 - 10) * 128; // #4686 #4687
                        const Tensor<bfloat16_t, Position::L1> view_351 = l1_w2.slot[1]; // #4688
                        const GMTensor<bfloat16_t> view_352 =
                            w_mod_fc2[(((mod_id_41 * 3932160) + (col1 * 1280)) + k_off_11)]; // #4693
                        gm_to_l1_nd2nz(view_351, view_352, 128, 128, 128, 1280); // #4694
                    }
                    ev_hw2_ready.set(); // #4696
                    const Tensor<bfloat16_t, Position::L1> slot_523 = l1_h0.slot[0]; // #4697
                    const Tensor<bfloat16_t, Position::L1> slot_524 = l1_h1.slot[0]; // #4698
                    ev_hw2_ready.wait(); // #4699
                    ev_l0a_valid.wait(); // #4700
                    const Tensor<bfloat16_t, Position::L0A> slot_525 = l0a.slot[0]; // #4701
                    l1_to_l0<false>(slot_525, slot_523, 128, 128, 128, 128); // #4702
                    ev_l0a_ready.set(); // #4703
                    ev_l0b_valid.wait(); // #4704
                    const Tensor<bfloat16_t, Position::L0B> slot_526 = l0b.slot[0]; // #4705
                    const Tensor<bfloat16_t, Position::L1> view_353 = l1_x0; // #4706
                    l1_to_l0<false>(slot_526, view_353, 128, 256, 128, 128); // #4707
                    ev_l0b_ready.set(); // #4708
                    ev_l0a_ready.wait(); // #4709
                    ev_l0b_ready.wait(); // #4710
                    const Tensor<bfloat16_t, Position::L0A> slot_527 = l0a.slot[0]; // #4711
                    const Tensor<bfloat16_t, Position::L0B> slot_528 = l0b.slot[0]; // #4712
                    mmad(l0c0, slot_527, slot_528, 128, 128, 128, false); // #4713
                    ev_l0a_valid.wait(); // #4714
                    const Tensor<bfloat16_t, Position::L0A> slot_529 = l0a.slot[1]; // #4715
                    l1_to_l0<false>(slot_529, slot_524, 128, 128, 128, 128); // #4716
                    ev_l0a_ready.set(); // #4717
                    ev_l0a_ready.wait(); // #4718
                    const Tensor<bfloat16_t, Position::L0A> slot_530 = l0a.slot[1]; // #4719
                    const Tensor<bfloat16_t, Position::L0B> slot_531 = l0b.slot[0]; // #4720
                    mmad(l0c2, slot_530, slot_531, 128, 128, 128, false); // #4721
                    ev_l0b_valid.set(); // #4722
                    ev_l0b_valid.wait(); // #4723
                    const Tensor<bfloat16_t, Position::L0B> slot_532 = l0b.slot[1]; // #4724
                    const Tensor<bfloat16_t, Position::L1> view_354 = l1_x1; // #4725
                    l1_to_l0<false>(slot_532, view_354, 128, 256, 128, 128); // #4726
                    ev_hw2_valid.set(); // #4727
                    ev_l0b_ready.set(); // #4728
                    ev_l0b_ready.wait(); // #4729
                    const Tensor<bfloat16_t, Position::L0A> slot_533 = l0a.slot[0]; // #4730
                    const Tensor<bfloat16_t, Position::L0B> slot_534 = l0b.slot[1]; // #4731
                    mmad(l0c1, slot_533, slot_534, 128, 128, 128, false); // #4732
                    ev_l0a_valid.set(); // #4733
                    const Tensor<bfloat16_t, Position::L0A> slot_535 = l0a.slot[1]; // #4734
                    const Tensor<bfloat16_t, Position::L0B> slot_536 = l0b.slot[1]; // #4735
                    mmad(l0c3, slot_535, slot_536, 128, 128, 128, false); // #4736
                    ev_l0a_valid.set(); // #4737
                    ev_l0b_valid.set(); // #4738
                    const Tensor<bfloat16_t, Position::L1> slot_537 = l1_h0.slot[1]; // #4739
                    const Tensor<bfloat16_t, Position::L1> slot_538 = l1_h1.slot[1]; // #4740
                    ev_hw2_ready.wait(); // #4741
                    ev_l0a_valid.wait(); // #4742
                    const Tensor<bfloat16_t, Position::L0A> slot_539 = l0a.slot[0]; // #4743
                    l1_to_l0<false>(slot_539, slot_537, 128, 128, 128, 128); // #4744
                    ev_l0a_ready.set(); // #4745
                    ev_l0b_valid.wait(); // #4746
                    const Tensor<bfloat16_t, Position::L0B> slot_540 = l0b.slot[0]; // #4747
                    const Tensor<bfloat16_t, Position::L1> view_355 = l1_w2.slot[0]; // #4748
                    l1_to_l0<false>(slot_540, view_355, 128, 256, 128, 128); // #4749
                    ev_l0b_ready.set(); // #4750
                    ev_l0a_ready.wait(); // #4751
                    ev_l0b_ready.wait(); // #4752
                    const Tensor<bfloat16_t, Position::L0A> slot_541 = l0a.slot[0]; // #4753
                    const Tensor<bfloat16_t, Position::L0B> slot_542 = l0b.slot[0]; // #4754
                    mmad(l0c0, slot_541, slot_542, 128, 128, 128, false); // #4755
                    ev_l0a_valid.wait(); // #4756
                    const Tensor<bfloat16_t, Position::L0A> slot_543 = l0a.slot[1]; // #4757
                    l1_to_l0<false>(slot_543, slot_538, 128, 128, 128, 128); // #4758
                    ev_l0a_ready.set(); // #4759
                    ev_l0a_ready.wait(); // #4760
                    const Tensor<bfloat16_t, Position::L0A> slot_544 = l0a.slot[1]; // #4761
                    const Tensor<bfloat16_t, Position::L0B> slot_545 = l0b.slot[0]; // #4762
                    mmad(l0c2, slot_544, slot_545, 128, 128, 128, false); // #4763
                    ev_l0b_valid.set(); // #4764
                    ev_l0b_valid.wait(); // #4765
                    const Tensor<bfloat16_t, Position::L0B> slot_546 = l0b.slot[1]; // #4766
                    const Tensor<bfloat16_t, Position::L1> view_356 = l1_w2.slot[1]; // #4767
                    l1_to_l0<false>(slot_546, view_356, 128, 256, 128, 128); // #4768
                    ev_hw2_valid.set(); // #4769
                    ev_l0b_ready.set(); // #4770
                    ev_l0b_ready.wait(); // #4771
                    const Tensor<bfloat16_t, Position::L0A> slot_547 = l0a.slot[0]; // #4772
                    const Tensor<bfloat16_t, Position::L0B> slot_548 = l0b.slot[1]; // #4773
                    mmad(l0c1, slot_547, slot_548, 128, 128, 128, false); // #4774
                    ev_l0a_valid.set(); // #4775
                    const Tensor<bfloat16_t, Position::L0A> slot_549 = l0a.slot[1]; // #4776
                    const Tensor<bfloat16_t, Position::L0B> slot_550 = l0b.slot[1]; // #4777
                    mmad(l0c3, slot_549, slot_550, 128, 128, 128, false); // #4778
                    ev_l0a_valid.set(); // #4779
                    ev_l0b_valid.set(); // #4780
                    ev_c0_ready.set(); // #4781
                    ev_c1_ready.set(); // #4782
                    ev_c2_ready.set(); // #4783
                    ev_c3_ready.set(); // #4784
                    ev_c0_ready.wait(); // #4785
                    const GMTensor<bfloat16_t> view_357 = out_shared[((row_start_41 * 3072) + col0)]; // #4790
                    l0c_to_gm_nz2nd(
                        view_357, l0c0, vm_42, 128, 3072, 128, false, 0.0f, 0, false, false, 4, 0, false); // #4791
                    ev_c0_valid.set(); // #4792
                    ev_c1_ready.wait(); // #4793
                    const GMTensor<bfloat16_t> view_358 = out_shared[((row_start_41 * 3072) + col1)]; // #4798
                    l0c_to_gm_nz2nd(
                        view_358, l0c1, vm_42, 128, 3072, 128, false, 0.0f, 0, false, false, 4, 0, false); // #4799
                    ev_c1_valid.set(); // #4800
                    ev_c2_ready.wait(); // #4801
                    const GMTensor<bfloat16_t> view_359 = out_shared[((row_start1_3 * 3072) + col0)]; // #4806
                    l0c_to_gm_nz2nd(
                        view_359, l0c2, vm_sh1_5, 128, 3072, 128, false, 0.0f, 0, false, false, 4, 0, false); // #4807
                    ev_c2_valid.set(); // #4808
                    ev_c3_ready.wait(); // #4809
                    const GMTensor<bfloat16_t> view_360 = out_shared[((row_start1_3 * 3072) + col1)]; // #4814
                    l0c_to_gm_nz2nd(
                        view_360, l0c3, vm_sh1_5, 128, 3072, 128, false, 0.0f, 0, false, false, 4, 0, false); // #4815
                    ev_c3_valid.set(); // #4816
                }
            } else {
                const int32_t m_end_2 = Min(m0_idx_2 + 2, my_sh_tiles); // #4819 #4820
                for (int32_t m_idx_2 = m0_idx_2; m_idx_2 < m_end_2; m_idx_2 += 1) { // #7934
                    const int32_t rgid_9 = (G - 1) - gid; // #4821 #4822
                    const int32_t sh_tid_8 = rgid_9 + (m_idx_2 * G); // #4823 #4824
                    const bool cmp_162 = sh_tid_8 < t0_sh; // #4828
                    int32_t mod_id_53_state = 0; // #7904
                    int32_t row_start_53_state = 0; // #7905
                    int32_t vm_54_state = 0; // #7906
                    if (cmp_162) { // #4857
                        const int32_t row_start_49 = sh_tid_8 * 128; // #4830
                        const int32_t vm_50 = Min(128, M0 - row_start_49); // #4831 #4832
                        mod_id_53_state = 0; // #7907
                        row_start_53_state = row_start_49; // #7908
                        vm_54_state = vm_50; // #7909
                    } else {
                        const bool cmp_163 = sh_tid_8 < (t0_sh + t1_sh); // #4833 #4834
                        int32_t mod_id_52_state = 0; // #7910
                        int32_t row_start_52_state = 0; // #7911
                        int32_t vm_53_state = 0; // #7912
                        if (cmp_163) { // #4854
                            const int32_t local_t_16 = sh_tid_8 - t0_sh; // #4836
                            const int32_t row_start_50 = M0 + (local_t_16 * 128); // #4837 #4838
                            const int32_t vm_51 = Min(128, (M0 + M1) - row_start_50); // #4839 #4840 #4841
                            mod_id_52_state = 1; // #7913
                            row_start_52_state = row_start_50; // #7914
                            vm_53_state = vm_51; // #7915
                        } else {
                            const int32_t local_t_17 = (sh_tid_8 - t0_sh) - t1_sh; // #4843 #4844
                            const int32_t add_438 = M0 + M1; // #4845
                            const int32_t row_start_51 = add_438 + (local_t_17 * 128); // #4846 #4847
                            const int32_t vm_52 = Min(128, (add_438 + M2) - row_start_51); // #4849 #4850 #4851
                            mod_id_52_state = 2; // #7916
                            row_start_52_state = row_start_51; // #7917
                            vm_53_state = vm_52; // #7918
                        }
                        const int32_t mod_id_52 = (int32_t)(mod_id_52_state); // #7919
                        const int32_t row_start_52 = (int32_t)(row_start_52_state); // #7920
                        const int32_t vm_53 = (int32_t)(vm_53_state); // #7921
                        mod_id_53_state = mod_id_52; // #7922
                        row_start_53_state = row_start_52; // #7923
                        vm_54_state = vm_53; // #7924
                    }
                    const int32_t mod_id_53 = (int32_t)(mod_id_53_state); // #7925
                    const int32_t row_start_53 = (int32_t)(row_start_53_state); // #7926
                    const int32_t vm_54 = (int32_t)(vm_54_state); // #7927
                    const int32_t ws_base_1 = ((gid * M_max) + m_idx_2) * n_sh_stripes; // #4858 #4859 #4860
                    for (int32_t np_idx_1 = 0; np_idx_1 < 12; np_idx_1 += 1) { // #7933
                        const int32_t col0_1 = np_idx_1 * 256; // #4861
                        const int32_t col1_1 = col0_1 + 128; // #4862
                        ev_c0_valid.wait(); // #4863
                        ev_c1_valid.wait(); // #4864
                        const Tensor<bfloat16_t, Position::L1> slot_551 = l1_h0.slot[0]; // #4865
                        ev_hw2_valid.wait(); // #4866
                        if (vm_54 < 128) { // #4867 #4870
                            set_constant_to_l1(slot_551, (bfloat16_t)(0.0f), 1024); // #4868
                            PipeBarrier<PIPE_MTE2>(); // #4869
                        }
                        const GMTensor<bfloat16_t> view_361 = sh_ws[(ws_base_1 * 16384)]; // #4871
                        gm_to_l1_nd2nz(slot_551, view_361, vm_54, 128, 128, 128); // #4872
                        const Tensor<bfloat16_t, Position::L1> view_362 = l1_x0; // #4873
                        const GMTensor<bfloat16_t> view_363 = w_sh_fc2[(col0_1 * 1280)]; // #4876
                        gm_to_l1_nd2nz(view_362, view_363, 128, 128, 128, 1280); // #4877
                        const Tensor<bfloat16_t, Position::L1> view_364 = l1_x1; // #4878
                        const GMTensor<bfloat16_t> view_365 = w_sh_fc2[(col1_1 * 1280)]; // #4881
                        gm_to_l1_nd2nz(view_364, view_365, 128, 128, 128, 1280); // #4882
                        ev_hw2_ready.set(); // #4883
                        const int32_t sub_327 = n_down_k_pairs + -1; // #4884
                        for (int32_t k_pair_1 = 0; k_pair_1 < sub_327; k_pair_1 += 1) { // #7932
                            const int32_t k0_3 = k_pair_1 * 2; // #4885
                            const int32_t k1_3 = k0_3 + 1; // #4886
                            const int32_t k2_3 = k0_3 + 2; // #4887
                            const bool cmp_165 = k_pair_1 == 0; // #4888
                            int32_t is_first_k_1_state = 0; // #7928
                            if (cmp_165) { // #4891
                                is_first_k_1_state = 1; // #7929
                            } else {
                                is_first_k_1_state = 0; // #7930
                            }
                            const int32_t is_first_k_1 = (int32_t)(is_first_k_1_state); // #7931
                            const Tensor<bfloat16_t, Position::L1> slot_552 = l1_h0.slot[1]; // #4892
                            const int32_t add_444 = ws_base_1 + k1_3; // #4893
                            ev_hw2_valid.wait(); // #4894
                            const bool cmp_166 = vm_54 < 128; // #4895
                            if (cmp_166) { // #4898
                                set_constant_to_l1(slot_552, (bfloat16_t)(0.0f), 1024); // #4896
                                PipeBarrier<PIPE_MTE2>(); // #4897
                            }
                            const GMTensor<bfloat16_t> view_366 = sh_ws[(add_444 * 16384)]; // #4899
                            gm_to_l1_nd2nz(slot_552, view_366, vm_54, 128, 128, 128); // #4900
                            const bool cmp_167 = k1_3 < 10; // #4901
                            if (cmp_167) { // #4919
                                const int32_t k_off_12 = k1_3 * 128; // #4902
                                const Tensor<bfloat16_t, Position::L1> view_367 = l1_w2.slot[0]; // #4903
                                const GMTensor<bfloat16_t> view_368 = w_sh_fc2[((col0_1 * 1280) + k_off_12)]; // #4908
                                gm_to_l1_nd2nz(view_367, view_368, 128, 128, 128, 1280); // #4909
                            } else {
                                const int32_t sub_330 = k0_3 + -9; // #4910
                                const int32_t k_off_13 = sub_330 * 128; // #4911
                                const Tensor<bfloat16_t, Position::L1> view_369 = l1_w2.slot[0]; // #4912
                                const GMTensor<bfloat16_t> view_370 =
                                    w_mod_fc2[(((mod_id_53 * 3932160) + (col0_1 * 1280)) + k_off_13)]; // #4917
                                gm_to_l1_nd2nz(view_369, view_370, 128, 128, 128, 1280); // #4918
                            }
                            if (cmp_167) { // #4938
                                const int32_t k_off_14 = k1_3 * 128; // #4921
                                const Tensor<bfloat16_t, Position::L1> view_371 = l1_w2.slot[1]; // #4922
                                const GMTensor<bfloat16_t> view_372 = w_sh_fc2[((col1_1 * 1280) + k_off_14)]; // #4927
                                gm_to_l1_nd2nz(view_371, view_372, 128, 128, 128, 1280); // #4928
                            } else {
                                const int32_t sub_335 = k0_3 + -9; // #4929
                                const int32_t k_off_15 = sub_335 * 128; // #4930
                                const Tensor<bfloat16_t, Position::L1> view_373 = l1_w2.slot[1]; // #4931
                                const GMTensor<bfloat16_t> view_374 =
                                    w_mod_fc2[(((mod_id_53 * 3932160) + (col1_1 * 1280)) + k_off_15)]; // #4936
                                gm_to_l1_nd2nz(view_373, view_374, 128, 128, 128, 1280); // #4937
                            }
                            ev_hw2_ready.set(); // #4939
                            const Tensor<bfloat16_t, Position::L1> slot_553 = l1_h0.slot[0]; // #4940
                            const Tensor<bfloat16_t, Position::L0A> slot_554 = l0a.slot[0]; // #4941
                            ev_hw2_ready.wait(); // #4942
                            ev_l0a_valid.wait(); // #4943
                            l1_to_l0<false>(slot_554, slot_553, 128, 128, 128, 128); // #4944
                            ev_l0a_ready.set(); // #4945
                            ev_l0b_valid.wait(); // #4946
                            const Tensor<bfloat16_t, Position::L0B> slot_555 = l0b.slot[0]; // #4947
                            const Tensor<bfloat16_t, Position::L1> view_375 = l1_x0; // #4948
                            l1_to_l0<false>(slot_555, view_375, 128, 256, 128, 128); // #4949
                            ev_l0b_ready.set(); // #4950
                            ev_l0a_ready.wait(); // #4951
                            ev_l0b_ready.wait(); // #4952
                            const bool cmp_169 = is_first_k_1 != 0; // #4953
                            if (cmp_169) { // #4958
                                const Tensor<bfloat16_t, Position::L0B> slot_556 = l0b.slot[0]; // #4954
                                mmad(l0c0, slot_554, slot_556, 128, 128, 128, true); // #4955
                            } else {
                                const Tensor<bfloat16_t, Position::L0B> slot_557 = l0b.slot[0]; // #4956
                                mmad(l0c0, slot_554, slot_557, 128, 128, 128, false); // #4957
                            }
                            ev_l0b_valid.set(); // #4959
                            ev_l0b_valid.wait(); // #4960
                            const Tensor<bfloat16_t, Position::L0B> slot_558 = l0b.slot[1]; // #4961
                            const Tensor<bfloat16_t, Position::L1> view_376 = l1_x1; // #4962
                            l1_to_l0<false>(slot_558, view_376, 128, 256, 128, 128); // #4963
                            ev_hw2_valid.set(); // #4964
                            ev_l0b_ready.set(); // #4965
                            ev_l0b_ready.wait(); // #4966
                            if (cmp_169) { // #4972
                                const Tensor<bfloat16_t, Position::L0B> slot_559 = l0b.slot[1]; // #4968
                                mmad(l0c1, slot_554, slot_559, 128, 128, 128, true); // #4969
                            } else {
                                const Tensor<bfloat16_t, Position::L0B> slot_560 = l0b.slot[1]; // #4970
                                mmad(l0c1, slot_554, slot_560, 128, 128, 128, false); // #4971
                            }
                            ev_l0a_valid.set(); // #4973
                            ev_l0b_valid.set(); // #4974
                            const Tensor<bfloat16_t, Position::L1> slot_561 = l1_h0.slot[0]; // #4975
                            const int32_t add_453 = ws_base_1 + k2_3; // #4976
                            ev_hw2_valid.wait(); // #4977
                            if (cmp_166) { // #4981
                                set_constant_to_l1(slot_561, (bfloat16_t)(0.0f), 1024); // #4979
                                PipeBarrier<PIPE_MTE2>(); // #4980
                            }
                            const GMTensor<bfloat16_t> view_377 = sh_ws[(add_453 * 16384)]; // #4982
                            gm_to_l1_nd2nz(slot_561, view_377, vm_54, 128, 128, 128); // #4983
                            const bool cmp_172 = k2_3 < 10; // #4984
                            if (cmp_172) { // #5002
                                const int32_t k_off_16 = k2_3 * 128; // #4985
                                const Tensor<bfloat16_t, Position::L1> view_378 = l1_x0; // #4986
                                const GMTensor<bfloat16_t> view_379 = w_sh_fc2[((col0_1 * 1280) + k_off_16)]; // #4991
                                gm_to_l1_nd2nz(view_378, view_379, 128, 128, 128, 1280); // #4992
                            } else {
                                const int32_t sub_340 = k0_3 + -8; // #4993
                                const int32_t k_off_17 = sub_340 * 128; // #4994
                                const Tensor<bfloat16_t, Position::L1> view_380 = l1_x0; // #4995
                                const GMTensor<bfloat16_t> view_381 =
                                    w_mod_fc2[(((mod_id_53 * 3932160) + (col0_1 * 1280)) + k_off_17)]; // #5000
                                gm_to_l1_nd2nz(view_380, view_381, 128, 128, 128, 1280); // #5001
                            }
                            if (cmp_172) { // #5021
                                const int32_t k_off_18 = k2_3 * 128; // #5004
                                const Tensor<bfloat16_t, Position::L1> view_382 = l1_x1; // #5005
                                const GMTensor<bfloat16_t> view_383 = w_sh_fc2[((col1_1 * 1280) + k_off_18)]; // #5010
                                gm_to_l1_nd2nz(view_382, view_383, 128, 128, 128, 1280); // #5011
                            } else {
                                const int32_t sub_345 = k0_3 + -8; // #5012
                                const int32_t k_off_19 = sub_345 * 128; // #5013
                                const Tensor<bfloat16_t, Position::L1> view_384 = l1_x1; // #5014
                                const GMTensor<bfloat16_t> view_385 =
                                    w_mod_fc2[(((mod_id_53 * 3932160) + (col1_1 * 1280)) + k_off_19)]; // #5019
                                gm_to_l1_nd2nz(view_384, view_385, 128, 128, 128, 1280); // #5020
                            }
                            ev_hw2_ready.set(); // #5022
                            const Tensor<bfloat16_t, Position::L1> slot_562 = l1_h0.slot[1]; // #5023
                            const Tensor<bfloat16_t, Position::L0A> slot_563 = l0a.slot[1]; // #5024
                            ev_hw2_ready.wait(); // #5025
                            ev_l0a_valid.wait(); // #5026
                            l1_to_l0<false>(slot_563, slot_562, 128, 128, 128, 128); // #5027
                            ev_l0a_ready.set(); // #5028
                            ev_l0b_valid.wait(); // #5029
                            const Tensor<bfloat16_t, Position::L0B> slot_564 = l0b.slot[0]; // #5030
                            const Tensor<bfloat16_t, Position::L1> view_386 = l1_w2.slot[0]; // #5031
                            l1_to_l0<false>(slot_564, view_386, 128, 256, 128, 128); // #5032
                            ev_l0b_ready.set(); // #5033
                            ev_l0a_ready.wait(); // #5034
                            ev_l0b_ready.wait(); // #5035
                            const Tensor<bfloat16_t, Position::L0B> slot_565 = l0b.slot[0]; // #5036
                            mmad(l0c0, slot_563, slot_565, 128, 128, 128, false); // #5037
                            ev_l0b_valid.set(); // #5038
                            ev_l0b_valid.wait(); // #5039
                            const Tensor<bfloat16_t, Position::L0B> slot_566 = l0b.slot[1]; // #5040
                            const Tensor<bfloat16_t, Position::L1> view_387 = l1_w2.slot[1]; // #5041
                            l1_to_l0<false>(slot_566, view_387, 128, 256, 128, 128); // #5042
                            ev_hw2_valid.set(); // #5043
                            ev_l0b_ready.set(); // #5044
                            ev_l0b_ready.wait(); // #5045
                            const Tensor<bfloat16_t, Position::L0B> slot_567 = l0b.slot[1]; // #5046
                            mmad(l0c1, slot_563, slot_567, 128, 128, 128, false); // #5047
                            ev_l0a_valid.set(); // #5048
                            ev_l0b_valid.set(); // #5049
                        }
                        const int32_t sub_348 = n_down_k_pairs + -1; // #5052
                        const int32_t k_last0_1 = sub_348 * 2; // #5053
                        const int32_t k_last1_1 = k_last0_1 + 1; // #5054
                        const Tensor<bfloat16_t, Position::L1> slot_568 = l1_h0.slot[1]; // #5055
                        const int32_t add_462 = ws_base_1 + k_last1_1; // #5056
                        ev_hw2_valid.wait(); // #5057
                        if (vm_54 < 128) { // #5058 #5061
                            set_constant_to_l1(slot_568, (bfloat16_t)(0.0f), 1024); // #5059
                            PipeBarrier<PIPE_MTE2>(); // #5060
                        }
                        const GMTensor<bfloat16_t> view_388 = sh_ws[(add_462 * 16384)]; // #5062
                        gm_to_l1_nd2nz(slot_568, view_388, vm_54, 128, 128, 128); // #5063
                        const bool cmp_175 = k_last1_1 < 10; // #5064
                        if (cmp_175) { // #5082
                            const int32_t k_off_20 = k_last1_1 * 128; // #5065
                            const Tensor<bfloat16_t, Position::L1> view_389 = l1_w2.slot[0]; // #5066
                            const GMTensor<bfloat16_t> view_390 = w_sh_fc2[((col0_1 * 1280) + k_off_20)]; // #5071
                            gm_to_l1_nd2nz(view_389, view_390, 128, 128, 128, 1280); // #5072
                        } else {
                            const int32_t k_off_21 = (k_last1_1 - 10) * 128; // #5073 #5074
                            const Tensor<bfloat16_t, Position::L1> view_391 = l1_w2.slot[0]; // #5075
                            const GMTensor<bfloat16_t> view_392 =
                                w_mod_fc2[(((mod_id_53 * 3932160) + (col0_1 * 1280)) + k_off_21)]; // #5080
                            gm_to_l1_nd2nz(view_391, view_392, 128, 128, 128, 1280); // #5081
                        }
                        if (cmp_175) { // #5101
                            const int32_t k_off_22 = k_last1_1 * 128; // #5084
                            const Tensor<bfloat16_t, Position::L1> view_393 = l1_w2.slot[1]; // #5085
                            const GMTensor<bfloat16_t> view_394 = w_sh_fc2[((col1_1 * 1280) + k_off_22)]; // #5090
                            gm_to_l1_nd2nz(view_393, view_394, 128, 128, 128, 1280); // #5091
                        } else {
                            const int32_t k_off_23 = (k_last1_1 - 10) * 128; // #5092 #5093
                            const Tensor<bfloat16_t, Position::L1> view_395 = l1_w2.slot[1]; // #5094
                            const GMTensor<bfloat16_t> view_396 =
                                w_mod_fc2[(((mod_id_53 * 3932160) + (col1_1 * 1280)) + k_off_23)]; // #5099
                            gm_to_l1_nd2nz(view_395, view_396, 128, 128, 128, 1280); // #5100
                        }
                        ev_hw2_ready.set(); // #5102
                        const Tensor<bfloat16_t, Position::L1> slot_569 = l1_h0.slot[0]; // #5103
                        const Tensor<bfloat16_t, Position::L0A> slot_570 = l0a.slot[0]; // #5104
                        ev_hw2_ready.wait(); // #5105
                        ev_l0a_valid.wait(); // #5106
                        l1_to_l0<false>(slot_570, slot_569, 128, 128, 128, 128); // #5107
                        ev_l0a_ready.set(); // #5108
                        ev_l0b_valid.wait(); // #5109
                        const Tensor<bfloat16_t, Position::L0B> slot_571 = l0b.slot[0]; // #5110
                        const Tensor<bfloat16_t, Position::L1> view_397 = l1_x0; // #5111
                        l1_to_l0<false>(slot_571, view_397, 128, 256, 128, 128); // #5112
                        ev_l0b_ready.set(); // #5113
                        ev_l0a_ready.wait(); // #5114
                        ev_l0b_ready.wait(); // #5115
                        const Tensor<bfloat16_t, Position::L0B> slot_572 = l0b.slot[0]; // #5116
                        mmad(l0c0, slot_570, slot_572, 128, 128, 128, false); // #5117
                        ev_l0b_valid.set(); // #5118
                        ev_l0b_valid.wait(); // #5119
                        const Tensor<bfloat16_t, Position::L0B> slot_573 = l0b.slot[1]; // #5120
                        const Tensor<bfloat16_t, Position::L1> view_398 = l1_x1; // #5121
                        l1_to_l0<false>(slot_573, view_398, 128, 256, 128, 128); // #5122
                        ev_hw2_valid.set(); // #5123
                        ev_l0b_ready.set(); // #5124
                        ev_l0b_ready.wait(); // #5125
                        const Tensor<bfloat16_t, Position::L0B> slot_574 = l0b.slot[1]; // #5126
                        mmad(l0c1, slot_570, slot_574, 128, 128, 128, false); // #5127
                        ev_l0a_valid.set(); // #5128
                        ev_l0b_valid.set(); // #5129
                        const Tensor<bfloat16_t, Position::L1> slot_575 = l1_h0.slot[1]; // #5130
                        const Tensor<bfloat16_t, Position::L0A> slot_576 = l0a.slot[1]; // #5131
                        ev_hw2_ready.wait(); // #5132
                        ev_l0a_valid.wait(); // #5133
                        l1_to_l0<false>(slot_576, slot_575, 128, 128, 128, 128); // #5134
                        ev_l0a_ready.set(); // #5135
                        ev_l0b_valid.wait(); // #5136
                        const Tensor<bfloat16_t, Position::L0B> slot_577 = l0b.slot[0]; // #5137
                        const Tensor<bfloat16_t, Position::L1> view_399 = l1_w2.slot[0]; // #5138
                        l1_to_l0<false>(slot_577, view_399, 128, 256, 128, 128); // #5139
                        ev_l0b_ready.set(); // #5140
                        ev_l0a_ready.wait(); // #5141
                        ev_l0b_ready.wait(); // #5142
                        const Tensor<bfloat16_t, Position::L0B> slot_578 = l0b.slot[0]; // #5143
                        mmad(l0c0, slot_576, slot_578, 128, 128, 128, false); // #5144
                        ev_l0b_valid.set(); // #5145
                        ev_l0b_valid.wait(); // #5146
                        const Tensor<bfloat16_t, Position::L0B> slot_579 = l0b.slot[1]; // #5147
                        const Tensor<bfloat16_t, Position::L1> view_400 = l1_w2.slot[1]; // #5148
                        l1_to_l0<false>(slot_579, view_400, 128, 256, 128, 128); // #5149
                        ev_hw2_valid.set(); // #5150
                        ev_l0b_ready.set(); // #5151
                        ev_l0b_ready.wait(); // #5152
                        const Tensor<bfloat16_t, Position::L0B> slot_580 = l0b.slot[1]; // #5153
                        mmad(l0c1, slot_576, slot_580, 128, 128, 128, false); // #5154
                        ev_l0a_valid.set(); // #5155
                        ev_l0b_valid.set(); // #5156
                        ev_c0_ready.set(); // #5157
                        ev_c1_ready.set(); // #5158
                        ev_c0_ready.wait(); // #5159
                        const GMTensor<bfloat16_t> view_401 = out_shared[((row_start_53 * 3072) + col0_1)]; // #5164
                        l0c_to_gm_nz2nd(
                            view_401, l0c0, vm_54, 128, 3072, 128, false, 0.0f, 0, false, false, 4, 0, false); // #5165
                        ev_c0_valid.set(); // #5166
                        ev_c1_ready.wait(); // #5167
                        const GMTensor<bfloat16_t> view_402 = out_shared[((row_start_53 * 3072) + col1_1)]; // #5172
                        l0c_to_gm_nz2nd(
                            view_402, l0c1, vm_54, 128, 3072, 128, false, 0.0f, 0, false, false, 4, 0, false); // #5173
                        ev_c1_valid.set(); // #5174
                    }
                }
            }
        }
    }
    WAIT_VEC<PIPE_S>(1); // #6616
    WAIT_VEC<PIPE_S>(1); // #6616
    return; // #6616
}

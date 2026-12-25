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
    int32_t VH, int32_t E_pad, int32_t S_six, int32_t S_pad_six, int32_t N_cap, int32_t T_cap, int32_t H_dhead,
    int32_t R, int32_t E, int32_t M_sh, int32_t M_sh_buf, int32_t M0, int32_t M1, int32_t M2, int32_t M_max,
    int32_t SH_H_SLOTS, int32_t has_mod, GM_ADDR workspace) {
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
    const int32_t gid = GetCubeIdx(); // #1
    const Buff<uint8_t, Position::L1, 2> sh_l1_a0((uint64_t)(0), (uint64_t)(262144)); // #6
    const Buff<uint8_t, Position::L1, 2> sh_l1_a1((uint64_t)(32768), (uint64_t)(262144)); // #7
    const Buff<uint8_t, Position::L1, 2> sh_l1_as0((uint64_t)(65536), (uint64_t)(262144)); // #8
    const Buff<uint8_t, Position::L1, 2> sh_l1_as1((uint64_t)(69632), (uint64_t)(262144)); // #9
    const Buff<uint8_t, Position::L1, 2> sh_l1_w0((uint64_t)(73728), (uint64_t)(262144)); // #10
    const Buff<uint8_t, Position::L1, 2> sh_l1_w1((uint64_t)(106496), (uint64_t)(262144)); // #11
    const Buff<uint8_t, Position::L1, 2> sh_l1_ws0((uint64_t)(139264), (uint64_t)(262144)); // #12
    const Buff<uint8_t, Position::L1, 2> sh_l1_ws1((uint64_t)(143360), (uint64_t)(262144)); // #13
    const Buff<uint8_t, Position::L1, 2> l1_h_c4((uint64_t)(147456), (uint64_t)(262144)); // #14
    const Buff<uint8_t, Position::L1, 2> l1_hs_c4((uint64_t)(163840), (uint64_t)(262144)); // #15
    const Buff<uint8_t, Position::L1, 2> l1_w1((uint64_t)(167936), (uint64_t)(262144)); // #16
    const Buff<uint8_t, Position::L1, 2> l1_w1s((uint64_t)(184320), (uint64_t)(262144)); // #17
    const Buff<uint8_t, Position::L1, 2> l1_w2((uint64_t)(188416), (uint64_t)(262144)); // #18
    const Buff<uint8_t, Position::L1, 2> l1_w2s((uint64_t)(221184), (uint64_t)(262144)); // #19
    const Tensor<uint8_t, Position::L1> l1_x0((uint64_t)(225280)); // #20
    const Tensor<uint8_t, Position::L1> l1_x1((uint64_t)(241664)); // #21
    const Tensor<uint8_t, Position::L1> l1_xs0((uint64_t)(258048)); // #22
    const Tensor<uint8_t, Position::L1> l1_xs1((uint64_t)(487424)); // #23
    const Tensor<uint8_t, Position::L0A> l0a_x0((uint64_t)(0)); // #24
    const Tensor<uint8_t, Position::L0A> l0a_x1((uint64_t)(16384)); // #25
    const Buff<uint8_t, Position::L0A, 2> l0a_h((uint64_t)(32768), (uint64_t)(16384)); // #26
    const Buff<uint8_t, Position::L0B, 4> l0b_raw((uint64_t)(0), (uint64_t)(16384)); // #27
    const Tensor<float, Position::L0C> l0c0((uint64_t)(0)); // #28
    const Tensor<float, Position::L0C> l0c1((uint64_t)(65536)); // #29
    const Tensor<float, Position::L0C> l0c2((uint64_t)(131072)); // #30
    const Tensor<float, Position::L0C> l0c3((uint64_t)(196608)); // #31
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_g((uint64_t)(512), (uint64_t)(32768)); // #33
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_u((uint64_t)(66048), (uint64_t)(32768)); // #34
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 2> ev_x_ready; // #49
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 6> ev_x_valid; // #50
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 4> ev_w1_g_ready; // #51
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 3> ev_w1_g_valid; // #52
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 5> ev_w1_u_ready; // #53
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 4> ev_w1_u_valid; // #54
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 6> ev_w2_ready; // #55
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 5> ev_w2_valid; // #56
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 3> ev_hl1_ready; // #57
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 0> ev_hl1_valid; // #58
    DEvent<PIPE_MTE2, PIPE_MTE1, 0, 0, 1> ev_hw2_ready; // #59
    DEvent<PIPE_MTE1, PIPE_MTE2, 2, 1, 2> ev_hw2_valid; // #60
    SEvent<PIPE_MTE1, PIPE_M, 0, 6> ev_l0ax_ready; // #61
    SEvent<PIPE_M, PIPE_MTE1, 1, 2> ev_l0ax_valid; // #62
    SEvent<PIPE_MTE1, PIPE_M, 0, 0> ev_l0ah0_ready; // #63
    SEvent<PIPE_M, PIPE_MTE1, 1, 0> ev_l0ah0_valid; // #64
    SEvent<PIPE_MTE1, PIPE_M, 0, 1> ev_l0ah1_ready; // #65
    SEvent<PIPE_M, PIPE_MTE1, 1, 1> ev_l0ah1_valid; // #66
    SEvent<PIPE_MTE1, PIPE_M, 0, 2> ev_l0b0_ready; // #67
    SEvent<PIPE_M, PIPE_MTE1, 1, 3> ev_l0b0_valid; // #68
    SEvent<PIPE_MTE1, PIPE_M, 0, 3> ev_l0b1_ready; // #69
    SEvent<PIPE_M, PIPE_MTE1, 1, 4> ev_l0b1_valid; // #70
    SEvent<PIPE_MTE1, PIPE_M, 0, 4> ev_l0b2_ready; // #71
    SEvent<PIPE_M, PIPE_MTE1, 1, 5> ev_l0b2_valid; // #72
    SEvent<PIPE_MTE1, PIPE_M, 0, 5> ev_l0b3_ready; // #73
    SEvent<PIPE_M, PIPE_MTE1, 1, 6> ev_l0b3_valid; // #74
    SEvent<PIPE_M, PIPE_FIX, 0, 0> ev_c0_ready; // #75
    SEvent<PIPE_FIX, PIPE_M, 1, 0> ev_c0_valid; // #76
    SEvent<PIPE_M, PIPE_FIX, 0, 1> ev_c1_ready; // #77
    SEvent<PIPE_FIX, PIPE_M, 1, 1> ev_c1_valid; // #78
    SEvent<PIPE_M, PIPE_FIX, 0, 2> ev_c2_ready; // #79
    SEvent<PIPE_FIX, PIPE_M, 1, 2> ev_c2_valid; // #80
    SEvent<PIPE_M, PIPE_FIX, 0, 3> ev_c3_ready; // #81
    SEvent<PIPE_FIX, PIPE_M, 1, 3> ev_c3_valid; // #82
    const int32_t mul_1 = G2_tile_m * 128; // #106
    const GMTensor<uint8_t> x_ws((__gm__ uint8_t *)(workspace + (0))); // #107
    const int32_t mul_2 = G2_tile_m * 8; // #108
    const GMTensor<uint8_t> x_scale_ws((__gm__ uint8_t *)(workspace + (mul_1))); // #109
    const int32_t add_1161 = (mul_1 + mul_2) + (R * 160); // #16500 #110 #16501
    const int32_t mul_4 = G2_hrows * 128; // #112
    const GMTensor<uint8_t> h_ws((__gm__ uint8_t *)(workspace + (add_1161))); // #113
    const GMTensor<uint8_t> h_scale_ws((__gm__ uint8_t *)(workspace + (add_1161 + mul_4))); // #16502 #115 #114
    CUBE_READY<PIPE_MTE2>(0); // #127
    CUBE_READY<PIPE_MTE2>(0); // #127
    // sync.mutex cv id=1: the producer side; its 2 tokens are drained before the return  // #128
    CUBE_READY<PIPE_MTE2>(2); // #129
    CUBE_READY<PIPE_MTE2>(2); // #129
    const int32_t idiv_42 = M0 / 128; // #16969
    const int32_t idiv_43 = M0 % 128; // #16970
    const bool idiv_44 = idiv_43 != 0; // #16971
    const bool idiv_45 = M0 < 0; // #16972
    const bool idiv_47 = idiv_45 == false; // #16974
    const bool idiv_48 = idiv_44 && idiv_47; // #16975
    const int32_t idiv_49 = (idiv_48) ? (1) : (0); // #16976
    const int32_t t0_sh = idiv_42 + idiv_49; // #132
    const int32_t idiv_50 = M1 / 128; // #16977
    const int32_t idiv_51 = M1 % 128; // #16978
    const bool idiv_52 = idiv_51 != 0; // #16979
    const bool idiv_53 = M1 < 0; // #16980
    const bool idiv_55 = idiv_53 == false; // #16982
    const bool idiv_56 = idiv_52 && idiv_55; // #16983
    const int32_t idiv_57 = (idiv_56) ? (1) : (0); // #16984
    const int32_t t1_sh = idiv_50 + idiv_57; // #133
    const int32_t idiv_58 = M2 / 128; // #16985
    const int32_t idiv_59 = M2 % 128; // #16986
    const bool idiv_60 = idiv_59 != 0; // #16987
    const bool idiv_61 = M2 < 0; // #16988
    const bool idiv_63 = idiv_61 == false; // #16990
    const bool idiv_64 = idiv_60 && idiv_63; // #16991
    const int32_t idiv_65 = (idiv_64) ? (1) : (0); // #16992
    const int32_t t2_sh = idiv_58 + idiv_65; // #134
    const int32_t total_sh_tiles = (t0_sh + t1_sh) + t2_sh; // #135 #136
    const int32_t rgid = (G - 1) - gid; // #137 #138
    const int32_t rem_sh_tiles = Max(0, total_sh_tiles - rgid); // #139 #140
    const int32_t idiv_66 = rem_sh_tiles / G; // #16993
    const int32_t idiv_67 = rem_sh_tiles % G; // #16994
    const bool idiv_68 = idiv_67 != 0; // #16995
    const bool idiv_69 = rem_sh_tiles < 0; // #16996
    const bool idiv_70 = G < 0; // #16997
    const bool idiv_71 = idiv_69 == idiv_70; // #16998
    const bool idiv_72 = idiv_68 && idiv_71; // #16999
    const int32_t idiv_73 = (idiv_72) ? (1) : (0); // #17000
    const int32_t my_sh_tiles = idiv_66 + idiv_73; // #141
    const int32_t odd_sh = my_sh_tiles & 1; // #142
    const int32_t idiv_74 = my_sh_tiles / 2; // #17001
    const int32_t idiv_75 = my_sh_tiles % 2; // #17002
    const bool idiv_76 = idiv_75 != 0; // #17003
    const bool idiv_77 = my_sh_tiles < 0; // #17004
    const bool idiv_79 = idiv_77 == false; // #17006
    const bool idiv_80 = idiv_76 && idiv_79; // #17007
    const int32_t idiv_81 = (idiv_80) ? (1) : (0); // #17008
    const int32_t n_sh_waves = idiv_74 + idiv_81; // #143
    const bool cmp = has_mod != 0; // #144
    int32_t n_sh_stripes_state = 0; // #14340
    if (cmp) { // #147
        n_sh_stripes_state = 20; // #14341
    } else {
        n_sh_stripes_state = 10; // #14342
    }
    const int32_t n_sh_stripes = (int32_t)(n_sh_stripes_state); // #14343
    const int32_t n_sh_h_chunks = n_sh_stripes / 2; // #148
    if (my_sh_tiles > 0) { // #153 #1225
        int32_t gu_beat_0a_7_state = 0; // #14344
        int32_t hw2_0a_11_state = 0; // #14345
        for (int32_t w_sh = 0; w_sh < n_sh_waves; w_sh += 1) { // #14523
            const int32_t gu_beat_0a_carry = (int32_t)(gu_beat_0a_7_state); // #14346
            const int32_t hw2_0a_carry = (int32_t)(hw2_0a_11_state); // #14347
            WAIT_VEC<PIPE_S>(8); // #154
            const bool cmp_2 = odd_sh != 0; // #155
            int32_t has_m1_4_state = 0; // #14348
            int32_t m0_idx_4_state = 0; // #14349
            int32_t m1_idx_3_state = 0; // #14350
            if (cmp_2) { // #171
                const bool cmp_3 = w_sh == 0; // #156
                int32_t has_m1_2_state = 0; // #14351
                int32_t m0_idx_2_state = 0; // #14352
                int32_t m1_idx_1_state = 0; // #14353
                if (cmp_3) { // #165
                    const int32_t m0_idx = my_sh_tiles - 1; // #157
                    has_m1_2_state = 0; // #14354
                    m0_idx_2_state = m0_idx; // #14355
                    m1_idx_1_state = my_sh_tiles; // #14356
                } else {
                    const int32_t m0_idx_1 = (w_sh - 1) * 2; // #159 #160
                    const int32_t m1_idx = m0_idx_1 + 1; // #161
                    has_m1_2_state = 1; // #14357
                    m0_idx_2_state = m0_idx_1; // #14358
                    m1_idx_1_state = m1_idx; // #14359
                }
                const int32_t has_m1_2 = (int32_t)(has_m1_2_state); // #14360
                const int32_t m0_idx_2 = (int32_t)(m0_idx_2_state); // #14361
                const int32_t m1_idx_1 = (int32_t)(m1_idx_1_state); // #14362
                has_m1_4_state = has_m1_2; // #14363
                m0_idx_4_state = m0_idx_2; // #14364
                m1_idx_3_state = m1_idx_1; // #14365
            } else {
                const int32_t m0_idx_3 = w_sh * 2; // #166
                const int32_t m1_idx_2 = m0_idx_3 + 1; // #167
                has_m1_4_state = 1; // #14366
                m0_idx_4_state = m0_idx_3; // #14367
                m1_idx_3_state = m1_idx_2; // #14368
            }
            const int32_t has_m1_4 = (int32_t)(has_m1_4_state); // #14369
            const int32_t m0_idx_4 = (int32_t)(m0_idx_4_state); // #14370
            const int32_t m1_idx_3 = (int32_t)(m1_idx_3_state); // #14371
            const int32_t sub_4 = (G - 1) - gid; // #172 #173
            const int32_t sh_tid = sub_4 + (m0_idx_4 * G); // #174 #175
            const bool cmp_4 = sh_tid < t0_sh; // #176
            int32_t mod_id_4_state = 0; // #14372
            int32_t row_start_4_state = 0; // #14373
            int32_t vm_4_state = 0; // #14374
            if (cmp_4) { // #205
                const int32_t row_start = sh_tid * 128; // #178
                const int32_t vm = Min(128, M0 - row_start); // #179 #180
                mod_id_4_state = 0; // #14375
                row_start_4_state = row_start; // #14376
                vm_4_state = vm; // #14377
            } else {
                const bool cmp_5 = sh_tid < (t0_sh + t1_sh); // #181 #182
                int32_t mod_id_3_state = 0; // #14378
                int32_t row_start_3_state = 0; // #14379
                int32_t vm_3_state = 0; // #14380
                if (cmp_5) { // #202
                    const int32_t local_t = sh_tid - t0_sh; // #184
                    const int32_t row_start_1 = M0 + (local_t * 128); // #185 #186
                    const int32_t vm_1 = Min(128, (M0 + M1) - row_start_1); // #187 #188 #189
                    mod_id_3_state = 1; // #14381
                    row_start_3_state = row_start_1; // #14382
                    vm_3_state = vm_1; // #14383
                } else {
                    const int32_t local_t_1 = (sh_tid - t0_sh) - t1_sh; // #191 #192
                    const int32_t add_3 = M0 + M1; // #193
                    const int32_t row_start_2 = add_3 + (local_t_1 * 128); // #194 #195
                    const int32_t vm_2 = Min(128, (add_3 + M2) - row_start_2); // #197 #198 #199
                    mod_id_3_state = 2; // #14384
                    row_start_3_state = row_start_2; // #14385
                    vm_3_state = vm_2; // #14386
                }
                const int32_t mod_id_3 = (int32_t)(mod_id_3_state); // #14387
                const int32_t row_start_3 = (int32_t)(row_start_3_state); // #14388
                const int32_t vm_3 = (int32_t)(vm_3_state); // #14389
                mod_id_4_state = mod_id_3; // #14390
                row_start_4_state = row_start_3; // #14391
                vm_4_state = vm_3; // #14392
            }
            const int32_t mod_id_4 = (int32_t)(mod_id_4_state); // #14393
            const int32_t row_start_4 = (int32_t)(row_start_4_state); // #14394
            const int32_t vm_4 = (int32_t)(vm_4_state); // #14395
            const bool cmp_6 = has_m1_4 != 0; // #210
            int32_t can_pair_5_state = 0; // #14396
            int32_t row_start1_1_state = 0; // #14397
            int32_t vm_sh1_1_state = 0; // #14398
            if (cmp_6) { // #257
                const int32_t sh_tid_1 = sub_4 + (m1_idx_3 * G); // #213 #214
                const bool cmp_7 = sh_tid_1 < t0_sh; // #215
                int32_t mod_id_9_state = 0; // #14399
                int32_t row_start_9_state = 0; // #14400
                int32_t vm_9_state = 0; // #14401
                if (cmp_7) { // #244
                    const int32_t row_start_5 = sh_tid_1 * 128; // #217
                    const int32_t vm_5 = Min(128, M0 - row_start_5); // #218 #219
                    mod_id_9_state = 0; // #14402
                    row_start_9_state = row_start_5; // #14403
                    vm_9_state = vm_5; // #14404
                } else {
                    const bool cmp_8 = sh_tid_1 < (t0_sh + t1_sh); // #220 #221
                    int32_t mod_id_8_state = 0; // #14405
                    int32_t row_start_8_state = 0; // #14406
                    int32_t vm_8_state = 0; // #14407
                    if (cmp_8) { // #241
                        const int32_t local_t_2 = sh_tid_1 - t0_sh; // #223
                        const int32_t row_start_6 = M0 + (local_t_2 * 128); // #224 #225
                        const int32_t vm_6 = Min(128, (M0 + M1) - row_start_6); // #226 #227 #228
                        mod_id_8_state = 1; // #14408
                        row_start_8_state = row_start_6; // #14409
                        vm_8_state = vm_6; // #14410
                    } else {
                        const int32_t local_t_3 = (sh_tid_1 - t0_sh) - t1_sh; // #230 #231
                        const int32_t add_8 = M0 + M1; // #232
                        const int32_t row_start_7 = add_8 + (local_t_3 * 128); // #233 #234
                        const int32_t vm_7 = Min(128, (add_8 + M2) - row_start_7); // #236 #237 #238
                        mod_id_8_state = 2; // #14411
                        row_start_8_state = row_start_7; // #14412
                        vm_8_state = vm_7; // #14413
                    }
                    const int32_t mod_id_8 = (int32_t)(mod_id_8_state); // #14414
                    const int32_t row_start_8 = (int32_t)(row_start_8_state); // #14415
                    const int32_t vm_8 = (int32_t)(vm_8_state); // #14416
                    mod_id_9_state = mod_id_8; // #14417
                    row_start_9_state = row_start_8; // #14418
                    vm_9_state = vm_8; // #14419
                }
                const int32_t mod_id_9 = (int32_t)(mod_id_9_state); // #14420
                const int32_t row_start_9 = (int32_t)(row_start_9_state); // #14421
                const int32_t vm_9 = (int32_t)(vm_9_state); // #14422
                const bool cmp_9 = has_mod == 0; // #245
                int32_t can_pair_4_state = 0; // #14423
                if (cmp_9) { // #254
                    can_pair_4_state = 1; // #14424
                } else {
                    const bool cmp_10 = mod_id_4 == mod_id_9; // #247
                    int32_t can_pair_3_state = 0; // #14425
                    if (cmp_10) { // #251
                        can_pair_3_state = 1; // #14426
                    } else {
                        can_pair_3_state = 0; // #14427
                    }
                    can_pair_4_state = (int32_t)(can_pair_3_state); // #14428 #14429
                }
                can_pair_5_state = (int32_t)(can_pair_4_state); // #14430 #14431
                row_start1_1_state = row_start_9; // #14432
                vm_sh1_1_state = vm_9; // #14433
            } else {
                can_pair_5_state = 0; // #14434
                row_start1_1_state = 0; // #14435
                vm_sh1_1_state = 0; // #14436
            }
            const int32_t can_pair_5 = (int32_t)(can_pair_5_state); // #14437
            const int32_t row_start1_1 = (int32_t)(row_start1_1_state); // #14438
            const int32_t vm_sh1_1 = (int32_t)(vm_sh1_1_state); // #14439
            const bool cmp_11 = can_pair_5 != 0; // #258
            int32_t gu_beat_0a_6_state = 0; // #14440
            int32_t hw2_0a_10_state = 0; // #14441
            if (cmp_11) { // #1221
                ev_x_valid.wait(); // #259
                const bool cmp_12 = vm_4 < 128; // #260
                if (cmp_12) { // #262
                    set_constant_to_l1(l1_x0, (uint8_t)((uint8_t)(0)), 512); // #261
                }
                const bool cmp_13 = vm_sh1_1 < 128; // #263
                if (cmp_13) { // #265
                    set_constant_to_l1(l1_x1, (uint8_t)((uint8_t)(0)), 512); // #264
                }
                bool choice_state = false; // #14442
                if (cmp_12) { // #270
                    choice_state = true; // #14443
                } else {
                    choice_state = cmp_13; // #14444
                }
                const bool choice = (bool)(choice_state); // #14445
                if (choice) { // #272
                    PipeBarrier<PIPE_MTE2>(); // #271
                }
                const GMTensor<uint8_t> view_1 = x_shared_scale[(row_start_4 * 96)]; // #275
                gm_to_l1_mx_scale_nd2nz(l1_x0, view_1, vm_4, 96, 96); // #276
                const GMTensor<uint8_t> view_2 = x_shared_scale[(row_start1_1 * 96)]; // #279
                gm_to_l1_mx_scale_nd2nz(l1_x1, view_2, vm_sh1_1, 96, 96); // #280
                ev_x_ready.set(); // #281
                ev_x_ready.wait(); // #282
                int32_t gu_beat_0a_2_state = gu_beat_0a_carry; // #14446
                int32_t hw2_0a_4_state = hw2_0a_carry; // #14447
                for (int32_t s_sh = 0; s_sh < n_sh_stripes; s_sh += 1) { // #14461
                    const int32_t gu_beat_0a_carry_1 = (int32_t)(gu_beat_0a_2_state); // #14448
                    const int32_t hw2_0a_carry_1 = (int32_t)(hw2_0a_4_state); // #14449
                    ev_w1_g_valid.wait(); // #283
                    const Tensor<uint8_t, Position::L1> slot = l1_h_c4.slot[1]; // #284
                    const Tensor<uint8_t, Position::L1> slot_1 = l1_w1.slot[1]; // #285
                    const bool cmp_16 = s_sh < 10; // #286
                    if (cmp_16) { // #308
                        const int32_t g_off = s_sh * 128; // #287
                        const int32_t u_off = g_off + 1280; // #288
                        const GMTensor<uint8_t> view_3 = w_sh_fc1_s[(g_off * 96)]; // #291
                        gm_to_l1_mx_scale_nd2nz(slot, view_3, 128, 96, 96); // #292
                        const GMTensor<uint8_t> view_4 = w_sh_fc1_s[(u_off * 96)]; // #295
                        gm_to_l1_mx_scale_nd2nz(slot_1, view_4, 128, 96, 96); // #296
                    } else {
                        const int32_t sub_19 = s_sh + -10; // #297
                        const int32_t g_off_1 = sub_19 * 128; // #298
                        const int32_t u_off_1 = s_sh * 128; // #299
                        const GMTensor<uint8_t> view_5 = w_mod_fc1_s[((mod_id_4 * 245760) + (g_off_1 * 96))]; // #302
                        gm_to_l1_mx_scale_nd2nz(slot, view_5, 128, 96, 96); // #303
                        const GMTensor<uint8_t> view_6 = w_mod_fc1_s[((mod_id_4 * 245760) + (u_off_1 * 96))]; // #306
                        gm_to_l1_mx_scale_nd2nz(slot_1, view_6, 128, 96, 96); // #307
                    }
                    ev_hw2_valid.wait(); // #309
                    if (vm_4 < 128) { // #310 #314
                        const Tensor<uint8_t, Position::L1> slot_2 = sh_l1_a0.get(hw2_0a_carry_1); // #311
                        set_constant_to_l1(slot_2, (uint8_t)((uint8_t)(0)), 1024); // #312
                        PipeBarrier<PIPE_MTE2>(); // #313
                    }
                    const Tensor<uint8_t, Position::L1> slot_3 = sh_l1_a0.get(hw2_0a_carry_1); // #315
                    const GMTensor<uint8_t> view_7 = x_shared_e4m3[(row_start_4 * 3072)]; // #318
                    gm_to_l1_nd2nz(slot_3, view_7, vm_4, 256, 128, 3072); // #319
                    if (vm_sh1_1 < 128) { // #320 #324
                        const Tensor<uint8_t, Position::L1> slot_4 = sh_l1_a1.get(hw2_0a_carry_1); // #321
                        set_constant_to_l1(slot_4, (uint8_t)((uint8_t)(0)), 1024); // #322
                        PipeBarrier<PIPE_MTE2>(); // #323
                    }
                    const Tensor<uint8_t, Position::L1> slot_5 = sh_l1_a1.get(hw2_0a_carry_1); // #325
                    const GMTensor<uint8_t> view_8 = x_shared_e4m3[(row_start1_1 * 3072)]; // #328
                    gm_to_l1_nd2nz(slot_5, view_8, vm_sh1_1, 256, 128, 3072); // #329
                    const Tensor<uint8_t, Position::L1> slot_6 = sh_l1_w0.get(hw2_0a_carry_1); // #330
                    const Tensor<uint8_t, Position::L1> slot_7 = sh_l1_w1.get(hw2_0a_carry_1); // #331
                    if (cmp_16) { // #354
                        const int32_t g_off_2 = s_sh * 128; // #333
                        const int32_t u_off_2 = g_off_2 + 1280; // #334
                        const GMTensor<uint8_t> view_9 = w_sh_fc1_q[(g_off_2 * 3072)]; // #337
                        gm_to_l1_nd2nz(slot_6, view_9, 128, 256, 128, 3072); // #338
                        const GMTensor<uint8_t> view_10 = w_sh_fc1_q[(u_off_2 * 3072)]; // #341
                        gm_to_l1_nd2nz(slot_7, view_10, 128, 256, 128, 3072); // #342
                    } else {
                        const int32_t sub_26 = s_sh + -10; // #343
                        const int32_t g_off_3 = sub_26 * 128; // #344
                        const int32_t u_off_3 = s_sh * 128; // #345
                        const GMTensor<uint8_t> view_11 =
                            w_mod_fc1_q[((mod_id_4 * 7864320) + (g_off_3 * 3072))]; // #348
                        gm_to_l1_nd2nz(slot_6, view_11, 128, 256, 128, 3072); // #349
                        const GMTensor<uint8_t> view_12 =
                            w_mod_fc1_q[((mod_id_4 * 7864320) + (u_off_3 * 3072))]; // #352
                        gm_to_l1_nd2nz(slot_7, view_12, 128, 256, 128, 3072); // #353
                    }
                    ev_hw2_ready.set(); // #355
                    ev_c0_valid.wait(); // #356
                    ev_c1_valid.wait(); // #357
                    ev_c2_valid.wait(); // #358
                    ev_c3_valid.wait(); // #359
                    int32_t hw2_0a_2_state = hw2_0a_carry_1; // #14450
                    for (int32_t kb = 0; kb < 11; kb += 1) { // #14457
                        const int32_t hw2_0a_carry_2 = (int32_t)(hw2_0a_2_state); // #14451
                        const int32_t add_24 = hw2_0a_carry_2 + 1; // #361
                        const int32_t k_off = (kb + 1) * 256; // #360 #362
                        ev_hw2_valid.wait(); // #363
                        if (vm_4 < 128) { // #364 #368
                            const Tensor<uint8_t, Position::L1> slot_8 = sh_l1_a0.get(add_24); // #365
                            set_constant_to_l1(slot_8, (uint8_t)((uint8_t)(0)), 1024); // #366
                            PipeBarrier<PIPE_MTE2>(); // #367
                        }
                        const Tensor<uint8_t, Position::L1> slot_9 = sh_l1_a0.get(add_24); // #369
                        const GMTensor<uint8_t> view_13 = x_shared_e4m3[((row_start_4 * 3072) + k_off)]; // #374
                        gm_to_l1_nd2nz(slot_9, view_13, vm_4, 256, 128, 3072); // #375
                        if (vm_sh1_1 < 128) { // #376 #380
                            const Tensor<uint8_t, Position::L1> slot_10 = sh_l1_a1.get(add_24); // #377
                            set_constant_to_l1(slot_10, (uint8_t)((uint8_t)(0)), 1024); // #378
                            PipeBarrier<PIPE_MTE2>(); // #379
                        }
                        const Tensor<uint8_t, Position::L1> slot_11 = sh_l1_a1.get(add_24); // #381
                        const GMTensor<uint8_t> view_14 = x_shared_e4m3[((row_start1_1 * 3072) + k_off)]; // #386
                        gm_to_l1_nd2nz(slot_11, view_14, vm_sh1_1, 256, 128, 3072); // #387
                        const Tensor<uint8_t, Position::L1> slot_12 = sh_l1_w0.get(add_24); // #388
                        const Tensor<uint8_t, Position::L1> slot_13 = sh_l1_w1.get(add_24); // #389
                        if (s_sh < 10) { // #390 #420
                            const int32_t g_off_4 = s_sh * 128; // #391
                            const int32_t u_off_4 = g_off_4 + 1280; // #392
                            const GMTensor<uint8_t> view_15 = w_sh_fc1_q[((g_off_4 * 3072) + k_off)]; // #397
                            gm_to_l1_nd2nz(slot_12, view_15, 128, 256, 128, 3072); // #398
                            const GMTensor<uint8_t> view_16 = w_sh_fc1_q[((u_off_4 * 3072) + k_off)]; // #403
                            gm_to_l1_nd2nz(slot_13, view_16, 128, 256, 128, 3072); // #404
                        } else {
                            const int32_t sub_37 = s_sh + -10; // #405
                            const int32_t g_off_5 = sub_37 * 128; // #406
                            const int32_t u_off_5 = s_sh * 128; // #407
                            const GMTensor<uint8_t> view_17 =
                                w_mod_fc1_q[(((mod_id_4 * 7864320) + (g_off_5 * 3072)) + k_off)]; // #412
                            gm_to_l1_nd2nz(slot_12, view_17, 128, 256, 128, 3072); // #413
                            const GMTensor<uint8_t> view_18 =
                                w_mod_fc1_q[(((mod_id_4 * 7864320) + (u_off_5 * 3072)) + k_off)]; // #418
                            gm_to_l1_nd2nz(slot_13, view_18, 128, 256, 128, 3072); // #419
                        }
                        ev_hw2_ready.set(); // #421
                        const bool cmp_23 = kb == 0; // #422
                        int32_t is_first_0a_2_state = 0; // #14452
                        if (cmp_23) { // #427
                            is_first_0a_2_state = 1; // #14453
                        } else {
                            is_first_0a_2_state = 0; // #14454
                        }
                        const int32_t is_first_0a_2 = (int32_t)(is_first_0a_2_state); // #14455
                        const Tensor<uint8_t, Position::L1> slot_14 = sh_l1_a0.get(hw2_0a_carry_2); // #428
                        const Tensor<uint8_t, Position::L1> slot_15 = sh_l1_a1.get(hw2_0a_carry_2); // #429
                        const Tensor<uint8_t, Position::L1> slot_16 = sh_l1_w0.get(hw2_0a_carry_2); // #430
                        const Tensor<uint8_t, Position::L1> slot_17 = l1_h_c4.slot[1]; // #431
                        const Tensor<uint8_t, Position::L1> slot_18 = sh_l1_w1.get(hw2_0a_carry_2); // #432
                        const Tensor<uint8_t, Position::L1> slot_19 = l1_w1.slot[1]; // #433
                        const int32_t mul_17 = kb * 128; // #434
                        const Tensor<uint8_t, Position::L0A> slot_20 = l0a_h.slot[0]; // #436
                        const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0 = l0a_h.slot[0].as<fp8_e4m3fn_t>(); // #437
                        const Tensor<uint8_t, Position::L0A> slot_21 = l0a_h.slot[1]; // #438
                        const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1 = l0a_h.slot[1].as<fp8_e4m3fn_t>(); // #439
                        const Tensor<uint8_t, Position::L0B> slot_22 = l0b_raw.slot[0]; // #440
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0 = l0b_raw.slot[0].as<fp8_e4m3fn_t>(); // #441
                        const Tensor<uint8_t, Position::L0B> slot_23 = l0b_raw.slot[1]; // #442
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1 = l0b_raw.slot[1].as<fp8_e4m3fn_t>(); // #443
                        const Tensor<uint8_t, Position::L0B> slot_24 = l0b_raw.slot[2]; // #444
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2 = l0b_raw.slot[2].as<fp8_e4m3fn_t>(); // #445
                        const Tensor<uint8_t, Position::L0B> slot_25 = l0b_raw.slot[3]; // #446
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b3 = l0b_raw.slot[3].as<fp8_e4m3fn_t>(); // #447
                        ev_hw2_ready.wait(); // #448
                        ev_l0b0_valid.wait(); // #449
                        const Tensor<uint8_t, Position::L1> view_19 = sh_l1_w0.get(hw2_0a_carry_2); // #450
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_20 =
                            sh_l1_w0.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>(); // #451
                        l1_to_l0_mx<false>(l0b0, view_20, slot_17[mul_17], 128, 3072, 128, 128); // #452
                        ev_l0b0_ready.set(); // #453
                        ev_l0b1_valid.wait(); // #454
                        const Tensor<uint8_t, Position::L1> view_21 = sh_l1_w1.get(hw2_0a_carry_2); // #455
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_22 =
                            sh_l1_w1.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>(); // #456
                        l1_to_l0_mx<false>(l0b1, view_22, slot_19[mul_17], 128, 3072, 128, 128); // #457
                        ev_l0b1_ready.set(); // #458
                        ev_l0ah0_valid.wait(); // #459
                        const Tensor<uint8_t, Position::L1> view_23 = sh_l1_a0.get(hw2_0a_carry_2); // #460
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_24 =
                            sh_l1_a0.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>(); // #461
                        l1_to_l0_mx<false>(l0a0, view_24, l1_x0[mul_17], 128, 3072, 128, 128); // #462
                        ev_l0ah0_ready.set(); // #463
                        ev_l0ah1_valid.wait(); // #464
                        const Tensor<uint8_t, Position::L1> view_25 = sh_l1_a1.get(hw2_0a_carry_2); // #465
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_26 =
                            sh_l1_a1.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>(); // #466
                        l1_to_l0_mx<false>(l0a1, view_26, l1_x1[mul_17], 128, 3072, 128, 128); // #467
                        ev_l0ah1_ready.set(); // #468
                        ev_l0ah0_ready.wait(); // #469
                        ev_l0b0_ready.wait(); // #470
                        ev_l0b1_ready.wait(); // #471
                        const bool cmp_24 = is_first_0a_2 != 0; // #472
                        if (cmp_24) { // #477
                            mmad_mx(l0c0, l0a0, l0b0, 128, 128, 128, true); // #473
                            mmad_mx(l0c1, l0a0, l0b1, 128, 128, 128, true); // #474
                        } else {
                            mmad_mx(l0c0, l0a0, l0b0, 128, 128, 128, false); // #475
                            mmad_mx(l0c1, l0a0, l0b1, 128, 128, 128, false); // #476
                        }
                        ev_l0ah0_valid.set(); // #478
                        ev_l0b2_valid.wait(); // #479
                        const Tensor<uint8_t, Position::L1> view_27 = sh_l1_w0.get(hw2_0a_carry_2)[16384]; // #480
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_28 =
                            sh_l1_w0.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>()[16384]; // #481
                        const int32_t add_37 = mul_17 + 64; // #482
                        l1_to_l0_mx<false>(l0b2, view_28, slot_17[add_37], 128, 3072, 128, 128); // #483
                        ev_l0b2_ready.set(); // #484
                        ev_l0b3_valid.wait(); // #485
                        const Tensor<uint8_t, Position::L1> view_29 = sh_l1_w1.get(hw2_0a_carry_2)[16384]; // #486
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_30 =
                            sh_l1_w1.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>()[16384]; // #487
                        l1_to_l0_mx<false>(l0b3, view_30, slot_19[add_37], 128, 3072, 128, 128); // #489
                        ev_l0b3_ready.set(); // #490
                        ev_l0ah0_valid.wait(); // #491
                        const Tensor<uint8_t, Position::L1> view_31 = sh_l1_a0.get(hw2_0a_carry_2)[16384]; // #492
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_32 =
                            sh_l1_a0.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>()[16384]; // #493
                        l1_to_l0_mx<false>(l0a0, view_32, l1_x0[add_37], 128, 3072, 128, 128); // #495
                        ev_l0ah0_ready.set(); // #496
                        ev_l0ah1_ready.wait(); // #497
                        if (cmp_24) { // #503
                            mmad_mx(l0c2, l0a1, l0b0, 128, 128, 128, true); // #499
                            mmad_mx(l0c3, l0a1, l0b1, 128, 128, 128, true); // #500
                        } else {
                            mmad_mx(l0c2, l0a1, l0b0, 128, 128, 128, false); // #501
                            mmad_mx(l0c3, l0a1, l0b1, 128, 128, 128, false); // #502
                        }
                        ev_l0ah1_valid.set(); // #504
                        ev_l0b0_valid.set(); // #505
                        ev_l0b1_valid.set(); // #506
                        ev_l0ah1_valid.wait(); // #507
                        const Tensor<uint8_t, Position::L1> view_33 = sh_l1_a1.get(hw2_0a_carry_2)[16384]; // #508
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_34 =
                            sh_l1_a1.get(hw2_0a_carry_2).as<fp8_e4m3fn_t>()[16384]; // #509
                        l1_to_l0_mx<false>(l0a1, view_34, l1_x1[add_37], 128, 3072, 128, 128); // #511
                        ev_hw2_valid.set(); // #512
                        ev_l0ah1_ready.set(); // #513
                        ev_l0ah0_ready.wait(); // #514
                        ev_l0b2_ready.wait(); // #515
                        ev_l0b3_ready.wait(); // #516
                        mmad_mx(l0c0, l0a0, l0b2, 128, 128, 128, false); // #517
                        mmad_mx(l0c1, l0a0, l0b3, 128, 128, 128, false); // #518
                        ev_l0ah0_valid.set(); // #519
                        ev_l0ah1_ready.wait(); // #520
                        mmad_mx(l0c2, l0a1, l0b2, 128, 128, 128, false); // #521
                        mmad_mx(l0c3, l0a1, l0b3, 128, 128, 128, false); // #522
                        ev_l0ah1_valid.set(); // #523
                        ev_l0b2_valid.set(); // #524
                        ev_l0b3_valid.set(); // #525
                        hw2_0a_2_state = add_24; // #14456
                    }
                    const int32_t hw2_0a_2 = (int32_t)(hw2_0a_2_state); // #14458
                    const Tensor<uint8_t, Position::L1> slot_26 = sh_l1_a0.get(hw2_0a_2); // #529
                    const Tensor<uint8_t, Position::L1> slot_27 = sh_l1_a1.get(hw2_0a_2); // #530
                    const Tensor<uint8_t, Position::L1> slot_28 = sh_l1_w0.get(hw2_0a_2); // #531
                    const Tensor<uint8_t, Position::L1> slot_29 = l1_h_c4.slot[1]; // #532
                    const Tensor<uint8_t, Position::L1> slot_30 = sh_l1_w1.get(hw2_0a_2); // #533
                    const Tensor<uint8_t, Position::L1> slot_31 = l1_w1.slot[1]; // #534
                    const Tensor<uint8_t, Position::L0A> slot_32 = l0a_h.slot[0]; // #535
                    const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_1 = l0a_h.slot[0].as<fp8_e4m3fn_t>(); // #536
                    const Tensor<uint8_t, Position::L0A> slot_33 = l0a_h.slot[1]; // #537
                    const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_1 = l0a_h.slot[1].as<fp8_e4m3fn_t>(); // #538
                    const Tensor<uint8_t, Position::L0B> slot_34 = l0b_raw.slot[0]; // #539
                    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_1 = l0b_raw.slot[0].as<fp8_e4m3fn_t>(); // #540
                    const Tensor<uint8_t, Position::L0B> slot_35 = l0b_raw.slot[1]; // #541
                    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_1 = l0b_raw.slot[1].as<fp8_e4m3fn_t>(); // #542
                    const Tensor<uint8_t, Position::L0B> slot_36 = l0b_raw.slot[2]; // #543
                    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_1 = l0b_raw.slot[2].as<fp8_e4m3fn_t>(); // #544
                    const Tensor<uint8_t, Position::L0B> slot_37 = l0b_raw.slot[3]; // #545
                    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b3_1 = l0b_raw.slot[3].as<fp8_e4m3fn_t>(); // #546
                    ev_hw2_ready.wait(); // #547
                    ev_l0b0_valid.wait(); // #548
                    const Tensor<uint8_t, Position::L1> view_35 = sh_l1_w0.get(hw2_0a_2); // #549
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_36 =
                        sh_l1_w0.get(hw2_0a_2).as<fp8_e4m3fn_t>(); // #550
                    l1_to_l0_mx<false>(l0b0_1, view_36, slot_29[1408], 128, 3072, 128, 128); // #551
                    ev_l0b0_ready.set(); // #552
                    ev_l0b1_valid.wait(); // #553
                    const Tensor<uint8_t, Position::L1> view_37 = sh_l1_w1.get(hw2_0a_2); // #554
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_38 =
                        sh_l1_w1.get(hw2_0a_2).as<fp8_e4m3fn_t>(); // #555
                    l1_to_l0_mx<false>(l0b1_1, view_38, slot_31[1408], 128, 3072, 128, 128); // #556
                    ev_l0b1_ready.set(); // #557
                    ev_l0ah0_valid.wait(); // #558
                    const Tensor<uint8_t, Position::L1> view_39 = sh_l1_a0.get(hw2_0a_2); // #559
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_40 =
                        sh_l1_a0.get(hw2_0a_2).as<fp8_e4m3fn_t>(); // #560
                    l1_to_l0_mx<false>(l0a0_1, view_40, l1_x0[1408], 128, 3072, 128, 128); // #561
                    ev_l0ah0_ready.set(); // #562
                    ev_l0ah1_valid.wait(); // #563
                    const Tensor<uint8_t, Position::L1> view_41 = sh_l1_a1.get(hw2_0a_2); // #564
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_42 =
                        sh_l1_a1.get(hw2_0a_2).as<fp8_e4m3fn_t>(); // #565
                    l1_to_l0_mx<false>(l0a1_1, view_42, l1_x1[1408], 128, 3072, 128, 128); // #566
                    ev_l0ah1_ready.set(); // #567
                    ev_l0ah0_ready.wait(); // #568
                    ev_l0b0_ready.wait(); // #569
                    ev_l0b1_ready.wait(); // #570
                    mmad_mx(l0c0, l0a0_1, l0b0_1, 128, 128, 128, false); // #571
                    mmad_mx(l0c1, l0a0_1, l0b1_1, 128, 128, 128, false); // #572
                    ev_l0ah0_valid.set(); // #573
                    ev_l0b2_valid.wait(); // #574
                    const Tensor<uint8_t, Position::L1> view_43 = sh_l1_w0.get(hw2_0a_2)[16384]; // #575
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_44 =
                        sh_l1_w0.get(hw2_0a_2).as<fp8_e4m3fn_t>()[16384]; // #576
                    l1_to_l0_mx<false>(l0b2_1, view_44, slot_29[1472], 128, 3072, 128, 128); // #577
                    ev_l0b2_ready.set(); // #578
                    ev_l0b3_valid.wait(); // #579
                    const Tensor<uint8_t, Position::L1> view_45 = sh_l1_w1.get(hw2_0a_2)[16384]; // #580
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_46 =
                        sh_l1_w1.get(hw2_0a_2).as<fp8_e4m3fn_t>()[16384]; // #581
                    l1_to_l0_mx<false>(l0b3_1, view_46, slot_31[1472], 128, 3072, 128, 128); // #582
                    ev_l0b3_ready.set(); // #583
                    ev_l0ah0_valid.wait(); // #584
                    const Tensor<uint8_t, Position::L1> view_47 = sh_l1_a0.get(hw2_0a_2)[16384]; // #585
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_48 =
                        sh_l1_a0.get(hw2_0a_2).as<fp8_e4m3fn_t>()[16384]; // #586
                    l1_to_l0_mx<false>(l0a0_1, view_48, l1_x0[1472], 128, 3072, 128, 128); // #587
                    ev_l0ah0_ready.set(); // #588
                    ev_l0ah1_ready.wait(); // #589
                    mmad_mx(l0c2, l0a1_1, l0b0_1, 128, 128, 128, false); // #590
                    mmad_mx(l0c3, l0a1_1, l0b1_1, 128, 128, 128, false); // #591
                    ev_l0ah1_valid.set(); // #592
                    ev_l0b0_valid.set(); // #593
                    ev_l0b1_valid.set(); // #594
                    ev_l0ah1_valid.wait(); // #595
                    const Tensor<uint8_t, Position::L1> view_49 = sh_l1_a1.get(hw2_0a_2)[16384]; // #596
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_50 =
                        sh_l1_a1.get(hw2_0a_2).as<fp8_e4m3fn_t>()[16384]; // #597
                    l1_to_l0_mx<false>(l0a1_1, view_50, l1_x1[1472], 128, 3072, 128, 128); // #598
                    ev_hw2_valid.set(); // #599
                    ev_l0ah1_ready.set(); // #600
                    ev_l0ah0_ready.wait(); // #601
                    ev_l0b2_ready.wait(); // #602
                    ev_l0b3_ready.wait(); // #603
                    mmad_mx(l0c0, l0a0_1, l0b2_1, 128, 128, 128, false); // #604
                    mmad_mx(l0c1, l0a0_1, l0b3_1, 128, 128, 128, false); // #605
                    ev_l0ah0_valid.set(); // #606
                    ev_l0ah1_ready.wait(); // #607
                    mmad_mx(l0c2, l0a1_1, l0b2_1, 128, 128, 128, false); // #608
                    mmad_mx(l0c3, l0a1_1, l0b3_1, 128, 128, 128, false); // #609
                    ev_l0ah1_valid.set(); // #610
                    ev_l0b2_valid.set(); // #611
                    ev_l0b3_valid.set(); // #612
                    ev_w1_g_valid.set(); // #613
                    const int32_t hw2_0a_3 = hw2_0a_2 + 1; // #614
                    ev_c0_ready.set(); // #615
                    ev_c1_ready.set(); // #616
                    ev_c2_ready.set(); // #617
                    ev_c3_ready.set(); // #618
                    WAIT_VEC<PIPE_S>(1); // #619
                    const Tensor<bfloat16_t, Position::UB> slot_38 = ub_cv_g.get(gu_beat_0a_carry_1); // #620
                    const int32_t vm_lo = Min(vm_4, 64); // #621
                    const int32_t vm_hi = Max(vm_4 - 64, 0); // #622 #623
                    ev_c0_ready.wait(); // #624
                    const Tensor<bfloat16_t, Position::UB> view_51 = ub_cv_g.get(gu_beat_0a_carry_1); // #625
                    const Tensor<float, Position::L0C> view_52 = l0c0; // #626
                    l0c_to_ub(
                        view_51, view_52, vm_lo, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #627
                    const bool cmp_26 = vm_hi > 0; // #628
                    if (cmp_26) { // #632
                        const Tensor<bfloat16_t, Position::UB> view_53 = ub_cv_g.get(gu_beat_0a_carry_1); // #629
                        const Tensor<float, Position::L0C> view_54 = l0c0[1024]; // #630
                        l0c_to_ub(
                            view_53, view_54, vm_hi, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #631
                    }
                    ev_c0_valid.set(); // #633
                    ev_c1_ready.wait(); // #634
                    const Tensor<bfloat16_t, Position::UB> view_55 = ub_cv_g.get(gu_beat_0a_carry_1)[8192]; // #635
                    const Tensor<float, Position::L0C> view_56 = l0c1; // #636
                    l0c_to_ub(
                        view_55, view_56, vm_lo, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #637
                    if (cmp_26) { // #642
                        const Tensor<bfloat16_t, Position::UB> view_57 = ub_cv_g.get(gu_beat_0a_carry_1)[8192]; // #639
                        const Tensor<float, Position::L0C> view_58 = l0c1[1024]; // #640
                        l0c_to_ub(
                            view_57, view_58, vm_hi, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #641
                    }
                    ev_c1_valid.set(); // #643
                    const Tensor<bfloat16_t, Position::UB> slot_39 = ub_cv_u.get(gu_beat_0a_carry_1); // #644
                    const int32_t vm_lo_1 = Min(vm_sh1_1, 64); // #645
                    const int32_t vm_hi_1 = Max(vm_sh1_1 - 64, 0); // #646 #647
                    ev_c2_ready.wait(); // #648
                    const Tensor<bfloat16_t, Position::UB> view_59 = ub_cv_u.get(gu_beat_0a_carry_1); // #649
                    const Tensor<float, Position::L0C> view_60 = l0c2; // #650
                    l0c_to_ub(
                        view_59, view_60, vm_lo_1, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #651
                    const bool cmp_28 = vm_hi_1 > 0; // #652
                    if (cmp_28) { // #656
                        const Tensor<bfloat16_t, Position::UB> view_61 = ub_cv_u.get(gu_beat_0a_carry_1); // #653
                        const Tensor<float, Position::L0C> view_62 = l0c2[1024]; // #654
                        l0c_to_ub(view_61, view_62, vm_hi_1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false,
                            false); // #655
                    }
                    ev_c2_valid.set(); // #657
                    ev_c3_ready.wait(); // #658
                    const Tensor<bfloat16_t, Position::UB> view_63 = ub_cv_u.get(gu_beat_0a_carry_1)[8192]; // #659
                    const Tensor<float, Position::L0C> view_64 = l0c3; // #660
                    l0c_to_ub(
                        view_63, view_64, vm_lo_1, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #661
                    if (cmp_28) { // #666
                        const Tensor<bfloat16_t, Position::UB> view_65 = ub_cv_u.get(gu_beat_0a_carry_1)[8192]; // #663
                        const Tensor<float, Position::L0C> view_66 = l0c3[1024]; // #664
                        l0c_to_ub(view_65, view_66, vm_hi_1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false,
                            false); // #665
                    }
                    ev_c3_valid.set(); // #667
                    CUBE_READY<PIPE_FIX>(1); // #668
                    gu_beat_0a_2_state = gu_beat_0a_carry_1 + 1; // #669 #14459
                    hw2_0a_4_state = hw2_0a_3; // #14460
                }
                const int32_t gu_beat_0a_2 = (int32_t)(gu_beat_0a_2_state); // #14462
                const int32_t hw2_0a_4 = (int32_t)(hw2_0a_4_state); // #14463
                ev_x_valid.set(); // #672
                gu_beat_0a_6_state = gu_beat_0a_2; // #14464
                hw2_0a_10_state = hw2_0a_4; // #14465
            } else {
                const int32_t m_end = (m0_idx_4 + 1) + has_m1_4; // #673 #674
                int32_t gu_beat_0a_5_state = gu_beat_0a_carry; // #14466
                int32_t hw2_0a_9_state = hw2_0a_carry; // #14467
                for (int32_t m_idx = m0_idx_4; m_idx < m_end; m_idx += 1) { // #14514
                    const int32_t gu_beat_0a_carry_2 = (int32_t)(gu_beat_0a_5_state); // #14468
                    const int32_t hw2_0a_carry_3 = (int32_t)(hw2_0a_9_state); // #14469
                    const int32_t sh_tid_2 = ((G - 1) - gid) + (m_idx * G); // #675 #676 #677 #678
                    const bool cmp_30 = sh_tid_2 < t0_sh; // #679
                    int32_t mod_id_14_state = 0; // #14470
                    int32_t row_start_14_state = 0; // #14471
                    int32_t vm_14_state = 0; // #14472
                    if (cmp_30) { // #708
                        const int32_t row_start_10 = sh_tid_2 * 128; // #681
                        const int32_t vm_10 = Min(128, M0 - row_start_10); // #682 #683
                        mod_id_14_state = 0; // #14473
                        row_start_14_state = row_start_10; // #14474
                        vm_14_state = vm_10; // #14475
                    } else {
                        const bool cmp_31 = sh_tid_2 < (t0_sh + t1_sh); // #684 #685
                        int32_t mod_id_13_state = 0; // #14476
                        int32_t row_start_13_state = 0; // #14477
                        int32_t vm_13_state = 0; // #14478
                        if (cmp_31) { // #705
                            const int32_t local_t_4 = sh_tid_2 - t0_sh; // #687
                            const int32_t row_start_11 = M0 + (local_t_4 * 128); // #688 #689
                            const int32_t vm_11 = Min(128, (M0 + M1) - row_start_11); // #690 #691 #692
                            mod_id_13_state = 1; // #14479
                            row_start_13_state = row_start_11; // #14480
                            vm_13_state = vm_11; // #14481
                        } else {
                            const int32_t local_t_5 = (sh_tid_2 - t0_sh) - t1_sh; // #694 #695
                            const int32_t add_44 = M0 + M1; // #696
                            const int32_t row_start_12 = add_44 + (local_t_5 * 128); // #697 #698
                            const int32_t vm_12 = Min(128, (add_44 + M2) - row_start_12); // #700 #701 #702
                            mod_id_13_state = 2; // #14482
                            row_start_13_state = row_start_12; // #14483
                            vm_13_state = vm_12; // #14484
                        }
                        const int32_t mod_id_13 = (int32_t)(mod_id_13_state); // #14485
                        const int32_t row_start_13 = (int32_t)(row_start_13_state); // #14486
                        const int32_t vm_13 = (int32_t)(vm_13_state); // #14487
                        mod_id_14_state = mod_id_13; // #14488
                        row_start_14_state = row_start_13; // #14489
                        vm_14_state = vm_13; // #14490
                    }
                    const int32_t mod_id_14 = (int32_t)(mod_id_14_state); // #14491
                    const int32_t row_start_14 = (int32_t)(row_start_14_state); // #14492
                    const int32_t vm_14 = (int32_t)(vm_14_state); // #14493
                    ev_x_valid.wait(); // #709
                    if (vm_14 < 128) { // #710 #713
                        set_constant_to_l1(l1_x0, (uint8_t)((uint8_t)(0)), 512); // #711
                        PipeBarrier<PIPE_MTE2>(); // #712
                    }
                    const GMTensor<uint8_t> view_67 = x_shared_scale[(row_start_14 * 96)]; // #716
                    gm_to_l1_mx_scale_nd2nz(l1_x0, view_67, vm_14, 96, 96); // #717
                    ev_x_ready.set(); // #718
                    ev_x_ready.wait(); // #719
                    int32_t gu_beat_0a_4_state = gu_beat_0a_carry_2; // #14494
                    int32_t hw2_0a_8_state = hw2_0a_carry_3; // #14495
                    for (int32_t p_sh = 0; p_sh < n_sh_h_chunks; p_sh += 1) { // #14509
                        const int32_t gu_beat_0a_carry_3 = (int32_t)(gu_beat_0a_4_state); // #14496
                        const int32_t hw2_0a_carry_4 = (int32_t)(hw2_0a_8_state); // #14497
                        ev_w1_g_valid.wait(); // #720
                        const Tensor<uint8_t, Position::L1> slot_40 = l1_h_c4.slot[0]; // #721
                        const Tensor<uint8_t, Position::L1> slot_41 = l1_h_c4.slot[1]; // #722
                        const int32_t mul_22 = p_sh * 2; // #723
                        const bool cmp_33 = mul_22 < 10; // #724
                        if (cmp_33) { // #746
                            const int32_t g_off_6 = p_sh * 256; // #725
                            const int32_t u_off_6 = g_off_6 + 1280; // #726
                            const GMTensor<uint8_t> view_68 = w_sh_fc1_s[(g_off_6 * 96)]; // #729
                            gm_to_l1_mx_scale_nd2nz(slot_40, view_68, 128, 96, 96); // #730
                            const GMTensor<uint8_t> view_69 = w_sh_fc1_s[(u_off_6 * 96)]; // #733
                            gm_to_l1_mx_scale_nd2nz(slot_41, view_69, 128, 96, 96); // #734
                        } else {
                            const int32_t sub_53 = mul_22 + -10; // #735
                            const int32_t g_off_7 = sub_53 * 128; // #736
                            const int32_t u_off_7 = p_sh * 256; // #737
                            const GMTensor<uint8_t> view_70 =
                                w_mod_fc1_s[((mod_id_14 * 245760) + (g_off_7 * 96))]; // #740
                            gm_to_l1_mx_scale_nd2nz(slot_40, view_70, 128, 96, 96); // #741
                            const GMTensor<uint8_t> view_71 =
                                w_mod_fc1_s[((mod_id_14 * 245760) + (u_off_7 * 96))]; // #744
                            gm_to_l1_mx_scale_nd2nz(slot_41, view_71, 128, 96, 96); // #745
                        }
                        const Tensor<uint8_t, Position::L1> slot_42 = l1_w1.slot[0]; // #747
                        const Tensor<uint8_t, Position::L1> slot_43 = l1_w1.slot[1]; // #748
                        const int32_t add_52 = mul_22 + 1; // #750
                        const bool cmp_34 = add_52 < 10; // #751
                        if (cmp_34) { // #773
                            const int32_t g_off_8 = add_52 * 128; // #752
                            const int32_t u_off_8 = 1280 + g_off_8; // #753
                            const GMTensor<uint8_t> view_72 = w_sh_fc1_s[(g_off_8 * 96)]; // #756
                            gm_to_l1_mx_scale_nd2nz(slot_42, view_72, 128, 96, 96); // #757
                            const GMTensor<uint8_t> view_73 = w_sh_fc1_s[(u_off_8 * 96)]; // #760
                            gm_to_l1_mx_scale_nd2nz(slot_43, view_73, 128, 96, 96); // #761
                        } else {
                            const int32_t sub_58 = mul_22 + -9; // #762
                            const int32_t g_off_9 = sub_58 * 128; // #763
                            const int32_t u_off_9 = 1280 + g_off_9; // #764
                            const GMTensor<uint8_t> view_74 =
                                w_mod_fc1_s[((mod_id_14 * 245760) + (g_off_9 * 96))]; // #767
                            gm_to_l1_mx_scale_nd2nz(slot_42, view_74, 128, 96, 96); // #768
                            const GMTensor<uint8_t> view_75 =
                                w_mod_fc1_s[((mod_id_14 * 245760) + (u_off_9 * 96))]; // #771
                            gm_to_l1_mx_scale_nd2nz(slot_43, view_75, 128, 96, 96); // #772
                        }
                        ev_hw2_valid.wait(); // #776
                        if (vm_14 < 128) { // #777 #781
                            const Tensor<uint8_t, Position::L1> slot_44 = sh_l1_a0.get(hw2_0a_carry_4); // #778
                            set_constant_to_l1(slot_44, (uint8_t)((uint8_t)(0)), 1024); // #779
                            PipeBarrier<PIPE_MTE2>(); // #780
                        }
                        const Tensor<uint8_t, Position::L1> slot_45 = sh_l1_a0.get(hw2_0a_carry_4); // #782
                        const GMTensor<uint8_t> view_76 = x_shared_e4m3[(row_start_14 * 3072)]; // #785
                        gm_to_l1_nd2nz(slot_45, view_76, vm_14, 256, 128, 3072); // #786
                        const Tensor<uint8_t, Position::L1> slot_46 = sh_l1_w0.get(hw2_0a_carry_4); // #787
                        const Tensor<uint8_t, Position::L1> slot_47 = sh_l1_w1.get(hw2_0a_carry_4); // #788
                        if (cmp_33) { // #811
                            const int32_t g_off_10 = p_sh * 256; // #790
                            const int32_t u_off_10 = g_off_10 + 1280; // #791
                            const GMTensor<uint8_t> view_77 = w_sh_fc1_q[(g_off_10 * 3072)]; // #794
                            gm_to_l1_nd2nz(slot_46, view_77, 128, 256, 128, 3072); // #795
                            const GMTensor<uint8_t> view_78 = w_sh_fc1_q[(u_off_10 * 3072)]; // #798
                            gm_to_l1_nd2nz(slot_47, view_78, 128, 256, 128, 3072); // #799
                        } else {
                            const int32_t sub_64 = mul_22 + -10; // #800
                            const int32_t g_off_11 = sub_64 * 128; // #801
                            const int32_t u_off_11 = p_sh * 256; // #802
                            const GMTensor<uint8_t> view_79 =
                                w_mod_fc1_q[((mod_id_14 * 7864320) + (g_off_11 * 3072))]; // #805
                            gm_to_l1_nd2nz(slot_46, view_79, 128, 256, 128, 3072); // #806
                            const GMTensor<uint8_t> view_80 =
                                w_mod_fc1_q[((mod_id_14 * 7864320) + (u_off_11 * 3072))]; // #809
                            gm_to_l1_nd2nz(slot_47, view_80, 128, 256, 128, 3072); // #810
                        }
                        const Tensor<uint8_t, Position::L1> slot_48 = sh_l1_a1.get(hw2_0a_carry_4); // #812
                        const Tensor<uint8_t, Position::L1> slot_49 = l1_w2.get(hw2_0a_carry_4); // #813
                        if (cmp_34) { // #836
                            const int32_t g_off_12 = add_52 * 128; // #815
                            const int32_t u_off_12 = 1280 + g_off_12; // #816
                            const GMTensor<uint8_t> view_81 = w_sh_fc1_q[(g_off_12 * 3072)]; // #819
                            gm_to_l1_nd2nz(slot_48, view_81, 128, 256, 128, 3072); // #820
                            const GMTensor<uint8_t> view_82 = w_sh_fc1_q[(u_off_12 * 3072)]; // #823
                            gm_to_l1_nd2nz(slot_49, view_82, 128, 256, 128, 3072); // #824
                        } else {
                            const int32_t sub_69 = mul_22 + -9; // #825
                            const int32_t g_off_13 = sub_69 * 128; // #826
                            const int32_t u_off_13 = 1280 + g_off_13; // #827
                            const GMTensor<uint8_t> view_83 =
                                w_mod_fc1_q[((mod_id_14 * 7864320) + (g_off_13 * 3072))]; // #830
                            gm_to_l1_nd2nz(slot_48, view_83, 128, 256, 128, 3072); // #831
                            const GMTensor<uint8_t> view_84 =
                                w_mod_fc1_q[((mod_id_14 * 7864320) + (u_off_13 * 3072))]; // #834
                            gm_to_l1_nd2nz(slot_49, view_84, 128, 256, 128, 3072); // #835
                        }
                        ev_hw2_ready.set(); // #837
                        ev_c0_valid.wait(); // #838
                        ev_c1_valid.wait(); // #839
                        ev_c2_valid.wait(); // #840
                        ev_c3_valid.wait(); // #841
                        int32_t hw2_0a_6_state = hw2_0a_carry_4; // #14498
                        for (int32_t kb_1 = 0; kb_1 < 11; kb_1 += 1) { // #14505
                            const int32_t hw2_0a_carry_5 = (int32_t)(hw2_0a_6_state); // #14499
                            const int32_t add_67 = hw2_0a_carry_5 + 1; // #843
                            const int32_t k_off_1 = (kb_1 + 1) * 256; // #842 #844
                            const int32_t s_even_1 = p_sh * 2; // #845
                            const int32_t s_odd_1 = s_even_1 + 1; // #846
                            ev_hw2_valid.wait(); // #847
                            if (vm_14 < 128) { // #848 #852
                                const Tensor<uint8_t, Position::L1> slot_50 = sh_l1_a0.get(add_67); // #849
                                set_constant_to_l1(slot_50, (uint8_t)((uint8_t)(0)), 1024); // #850
                                PipeBarrier<PIPE_MTE2>(); // #851
                            }
                            const Tensor<uint8_t, Position::L1> slot_51 = sh_l1_a0.get(add_67); // #853
                            const GMTensor<uint8_t> view_85 = x_shared_e4m3[((row_start_14 * 3072) + k_off_1)]; // #858
                            gm_to_l1_nd2nz(slot_51, view_85, vm_14, 256, 128, 3072); // #859
                            const Tensor<uint8_t, Position::L1> slot_52 = sh_l1_w0.get(add_67); // #860
                            const Tensor<uint8_t, Position::L1> slot_53 = sh_l1_w1.get(add_67); // #861
                            if (s_even_1 < 10) { // #862 #892
                                const int32_t g_off_14 = p_sh * 256; // #863
                                const int32_t u_off_14 = g_off_14 + 1280; // #864
                                const GMTensor<uint8_t> view_86 = w_sh_fc1_q[((g_off_14 * 3072) + k_off_1)]; // #869
                                gm_to_l1_nd2nz(slot_52, view_86, 128, 256, 128, 3072); // #870
                                const GMTensor<uint8_t> view_87 = w_sh_fc1_q[((u_off_14 * 3072) + k_off_1)]; // #875
                                gm_to_l1_nd2nz(slot_53, view_87, 128, 256, 128, 3072); // #876
                            } else {
                                const int32_t sub_78 = s_even_1 + -10; // #877
                                const int32_t g_off_15 = sub_78 * 128; // #878
                                const int32_t u_off_15 = p_sh * 256; // #879
                                const GMTensor<uint8_t> view_88 =
                                    w_mod_fc1_q[(((mod_id_14 * 7864320) + (g_off_15 * 3072)) + k_off_1)]; // #884
                                gm_to_l1_nd2nz(slot_52, view_88, 128, 256, 128, 3072); // #885
                                const GMTensor<uint8_t> view_89 =
                                    w_mod_fc1_q[(((mod_id_14 * 7864320) + (u_off_15 * 3072)) + k_off_1)]; // #890
                                gm_to_l1_nd2nz(slot_53, view_89, 128, 256, 128, 3072); // #891
                            }
                            const Tensor<uint8_t, Position::L1> slot_54 = sh_l1_a1.get(add_67); // #893
                            const Tensor<uint8_t, Position::L1> slot_55 = l1_w2.get(add_67); // #894
                            if (s_odd_1 < 10) { // #895 #925
                                const int32_t g_off_16 = s_odd_1 * 128; // #896
                                const int32_t u_off_16 = 1280 + g_off_16; // #897
                                const GMTensor<uint8_t> view_90 = w_sh_fc1_q[((g_off_16 * 3072) + k_off_1)]; // #902
                                gm_to_l1_nd2nz(slot_54, view_90, 128, 256, 128, 3072); // #903
                                const GMTensor<uint8_t> view_91 = w_sh_fc1_q[((u_off_16 * 3072) + k_off_1)]; // #908
                                gm_to_l1_nd2nz(slot_55, view_91, 128, 256, 128, 3072); // #909
                            } else {
                                const int32_t sub_87 = s_even_1 + -9; // #910
                                const int32_t g_off_17 = sub_87 * 128; // #911
                                const int32_t u_off_17 = 1280 + g_off_17; // #912
                                const GMTensor<uint8_t> view_92 =
                                    w_mod_fc1_q[(((mod_id_14 * 7864320) + (g_off_17 * 3072)) + k_off_1)]; // #917
                                gm_to_l1_nd2nz(slot_54, view_92, 128, 256, 128, 3072); // #918
                                const GMTensor<uint8_t> view_93 =
                                    w_mod_fc1_q[(((mod_id_14 * 7864320) + (u_off_17 * 3072)) + k_off_1)]; // #923
                                gm_to_l1_nd2nz(slot_55, view_93, 128, 256, 128, 3072); // #924
                            }
                            ev_hw2_ready.set(); // #926
                            const bool cmp_41 = kb_1 == 0; // #927
                            int32_t is_first_0as_2_state = 0; // #14500
                            if (cmp_41) { // #932
                                is_first_0as_2_state = 1; // #14501
                            } else {
                                is_first_0as_2_state = 0; // #14502
                            }
                            const int32_t is_first_0as_2 = (int32_t)(is_first_0as_2_state); // #14503
                            const Tensor<uint8_t, Position::L1> slot_56 = sh_l1_a0.get(hw2_0a_carry_5); // #933
                            const Tensor<uint8_t, Position::L1> slot_57 = sh_l1_w0.get(hw2_0a_carry_5); // #934
                            const Tensor<uint8_t, Position::L1> slot_58 = l1_h_c4.slot[0]; // #935
                            const Tensor<uint8_t, Position::L1> slot_59 = sh_l1_w1.get(hw2_0a_carry_5); // #936
                            const Tensor<uint8_t, Position::L1> slot_60 = l1_h_c4.slot[1]; // #937
                            const Tensor<uint8_t, Position::L1> slot_61 = sh_l1_a1.get(hw2_0a_carry_5); // #938
                            const Tensor<uint8_t, Position::L1> slot_62 = l1_w1.slot[0]; // #939
                            const Tensor<uint8_t, Position::L1> slot_63 = l1_w2.get(hw2_0a_carry_5); // #940
                            const Tensor<uint8_t, Position::L1> slot_64 = l1_w1.slot[1]; // #941
                            const int32_t mul_24 = kb_1 * 128; // #942
                            const Tensor<uint8_t, Position::L0A> slot_65 = l0a_h.slot[0]; // #944
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_2 = l0a_h.slot[0].as<fp8_e4m3fn_t>(); // #945
                            const Tensor<uint8_t, Position::L0A> slot_66 = l0a_h.slot[1]; // #946
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_2 = l0a_h.slot[1].as<fp8_e4m3fn_t>(); // #947
                            const Tensor<uint8_t, Position::L0B> slot_67 = l0b_raw.slot[0]; // #948
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_2 =
                                l0b_raw.slot[0].as<fp8_e4m3fn_t>(); // #949
                            const Tensor<uint8_t, Position::L0B> slot_68 = l0b_raw.slot[1]; // #950
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_2 =
                                l0b_raw.slot[1].as<fp8_e4m3fn_t>(); // #951
                            const Tensor<uint8_t, Position::L0B> slot_69 = l0b_raw.slot[2]; // #952
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_2 =
                                l0b_raw.slot[2].as<fp8_e4m3fn_t>(); // #953
                            const Tensor<uint8_t, Position::L0B> slot_70 = l0b_raw.slot[3]; // #954
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b3_2 =
                                l0b_raw.slot[3].as<fp8_e4m3fn_t>(); // #955
                            ev_hw2_ready.wait(); // #956
                            ev_l0ah0_valid.wait(); // #957
                            const Tensor<uint8_t, Position::L1> view_94 = sh_l1_a0.get(hw2_0a_carry_5); // #958
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_95 =
                                sh_l1_a0.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>(); // #959
                            l1_to_l0_mx<false>(l0a0_2, view_95, l1_x0[mul_24], 128, 3072, 128, 128); // #960
                            ev_l0ah0_ready.set(); // #961
                            ev_l0b0_valid.wait(); // #962
                            const Tensor<uint8_t, Position::L1> view_96 = sh_l1_w0.get(hw2_0a_carry_5); // #963
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_97 =
                                sh_l1_w0.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>(); // #964
                            l1_to_l0_mx<false>(l0b0_2, view_97, slot_58[mul_24], 128, 3072, 128, 128); // #965
                            ev_l0b0_ready.set(); // #966
                            ev_l0b1_valid.wait(); // #967
                            const Tensor<uint8_t, Position::L1> view_98 = sh_l1_w1.get(hw2_0a_carry_5); // #968
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_99 =
                                sh_l1_w1.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>(); // #969
                            l1_to_l0_mx<false>(l0b1_2, view_99, slot_60[mul_24], 128, 3072, 128, 128); // #970
                            ev_l0b1_ready.set(); // #971
                            ev_l0b2_valid.wait(); // #972
                            const Tensor<uint8_t, Position::L1> view_100 = sh_l1_a1.get(hw2_0a_carry_5); // #973
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_101 =
                                sh_l1_a1.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>(); // #974
                            l1_to_l0_mx<false>(l0b2_2, view_101, slot_62[mul_24], 128, 3072, 128, 128); // #975
                            ev_l0b2_ready.set(); // #976
                            ev_l0b3_valid.wait(); // #977
                            const Tensor<uint8_t, Position::L1> view_102 = l1_w2.get(hw2_0a_carry_5); // #978
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_103 =
                                l1_w2.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>(); // #979
                            l1_to_l0_mx<false>(l0b3_2, view_103, slot_64[mul_24], 128, 3072, 128, 128); // #980
                            ev_l0b3_ready.set(); // #981
                            ev_l0ah1_valid.wait(); // #982
                            const Tensor<uint8_t, Position::L1> view_104 = sh_l1_a0.get(hw2_0a_carry_5)[16384]; // #983
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_105 =
                                sh_l1_a0.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[16384]; // #984
                            const int32_t add_86 = mul_24 + 64; // #985
                            l1_to_l0_mx<false>(l0a1_2, view_105, l1_x0[add_86], 128, 3072, 128, 128); // #986
                            ev_l0ah1_ready.set(); // #987
                            ev_l0ah0_ready.wait(); // #988
                            ev_l0b0_ready.wait(); // #989
                            const bool cmp_42 = is_first_0as_2 != 0; // #990
                            if (cmp_42) { // #993
                                mmad_mx(l0c0, l0a0_2, l0b0_2, 128, 128, 128, true); // #991
                            } else {
                                mmad_mx(l0c0, l0a0_2, l0b0_2, 128, 128, 128, false); // #992
                            }
                            ev_l0b0_valid.set(); // #994
                            ev_l0b0_valid.wait(); // #995
                            const Tensor<uint8_t, Position::L1> view_106 = sh_l1_w0.get(hw2_0a_carry_5)[16384]; // #996
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_107 =
                                sh_l1_w0.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[16384]; // #997
                            l1_to_l0_mx<false>(l0b0_2, view_107, slot_58[add_86], 128, 3072, 128, 128); // #999
                            ev_l0b0_ready.set(); // #1000
                            ev_l0b1_ready.wait(); // #1001
                            if (cmp_42) { // #1005
                                mmad_mx(l0c1, l0a0_2, l0b1_2, 128, 128, 128, true); // #1003
                            } else {
                                mmad_mx(l0c1, l0a0_2, l0b1_2, 128, 128, 128, false); // #1004
                            }
                            ev_l0b1_valid.set(); // #1006
                            ev_l0b1_valid.wait(); // #1007
                            const Tensor<uint8_t, Position::L1> view_108 = sh_l1_w1.get(hw2_0a_carry_5)[16384]; // #1008
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_109 =
                                sh_l1_w1.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[16384]; // #1009
                            l1_to_l0_mx<false>(l0b1_2, view_109, slot_60[add_86], 128, 3072, 128, 128); // #1011
                            ev_l0b1_ready.set(); // #1012
                            ev_l0b2_ready.wait(); // #1013
                            if (cmp_42) { // #1017
                                mmad_mx(l0c2, l0a0_2, l0b2_2, 128, 128, 128, true); // #1015
                            } else {
                                mmad_mx(l0c2, l0a0_2, l0b2_2, 128, 128, 128, false); // #1016
                            }
                            ev_l0b2_valid.set(); // #1018
                            ev_l0b2_valid.wait(); // #1019
                            const Tensor<uint8_t, Position::L1> view_110 = sh_l1_a1.get(hw2_0a_carry_5)[16384]; // #1020
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_111 =
                                sh_l1_a1.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[16384]; // #1021
                            l1_to_l0_mx<false>(l0b2_2, view_111, slot_62[add_86], 128, 3072, 128, 128); // #1023
                            ev_l0b2_ready.set(); // #1024
                            ev_l0b3_ready.wait(); // #1025
                            if (cmp_42) { // #1029
                                mmad_mx(l0c3, l0a0_2, l0b3_2, 128, 128, 128, true); // #1027
                            } else {
                                mmad_mx(l0c3, l0a0_2, l0b3_2, 128, 128, 128, false); // #1028
                            }
                            ev_l0ah0_valid.set(); // #1030
                            ev_l0b3_valid.set(); // #1031
                            ev_l0b3_valid.wait(); // #1032
                            const Tensor<uint8_t, Position::L1> view_112 = l1_w2.get(hw2_0a_carry_5)[16384]; // #1033
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_113 =
                                l1_w2.get(hw2_0a_carry_5).as<fp8_e4m3fn_t>()[16384]; // #1034
                            l1_to_l0_mx<false>(l0b3_2, view_113, slot_64[add_86], 128, 3072, 128, 128); // #1036
                            ev_hw2_valid.set(); // #1037
                            ev_l0b3_ready.set(); // #1038
                            ev_l0ah1_ready.wait(); // #1039
                            ev_l0b0_ready.wait(); // #1040
                            mmad_mx(l0c0, l0a1_2, l0b0_2, 128, 128, 128, false); // #1041
                            ev_l0b0_valid.set(); // #1042
                            ev_l0b1_ready.wait(); // #1043
                            mmad_mx(l0c1, l0a1_2, l0b1_2, 128, 128, 128, false); // #1044
                            ev_l0b1_valid.set(); // #1045
                            ev_l0b2_ready.wait(); // #1046
                            mmad_mx(l0c2, l0a1_2, l0b2_2, 128, 128, 128, false); // #1047
                            ev_l0b2_valid.set(); // #1048
                            ev_l0b3_ready.wait(); // #1049
                            mmad_mx(l0c3, l0a1_2, l0b3_2, 128, 128, 128, false); // #1050
                            ev_l0ah1_valid.set(); // #1051
                            ev_l0b3_valid.set(); // #1052
                            hw2_0a_6_state = add_67; // #14504
                        }
                        const int32_t hw2_0a_6 = (int32_t)(hw2_0a_6_state); // #14506
                        const Tensor<uint8_t, Position::L1> slot_71 = sh_l1_a0.get(hw2_0a_6); // #1056
                        const Tensor<uint8_t, Position::L1> slot_72 = sh_l1_w0.get(hw2_0a_6); // #1057
                        const Tensor<uint8_t, Position::L1> slot_73 = l1_h_c4.slot[0]; // #1058
                        const Tensor<uint8_t, Position::L1> slot_74 = sh_l1_w1.get(hw2_0a_6); // #1059
                        const Tensor<uint8_t, Position::L1> slot_75 = l1_h_c4.slot[1]; // #1060
                        const Tensor<uint8_t, Position::L1> slot_76 = sh_l1_a1.get(hw2_0a_6); // #1061
                        const Tensor<uint8_t, Position::L1> slot_77 = l1_w1.slot[0]; // #1062
                        const Tensor<uint8_t, Position::L1> slot_78 = l1_w2.get(hw2_0a_6); // #1063
                        const Tensor<uint8_t, Position::L1> slot_79 = l1_w1.slot[1]; // #1064
                        const Tensor<uint8_t, Position::L0A> slot_80 = l0a_h.slot[0]; // #1065
                        const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_3 = l0a_h.slot[0].as<fp8_e4m3fn_t>(); // #1066
                        const Tensor<uint8_t, Position::L0A> slot_81 = l0a_h.slot[1]; // #1067
                        const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_3 = l0a_h.slot[1].as<fp8_e4m3fn_t>(); // #1068
                        const Tensor<uint8_t, Position::L0B> slot_82 = l0b_raw.slot[0]; // #1069
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_3 = l0b_raw.slot[0].as<fp8_e4m3fn_t>(); // #1070
                        const Tensor<uint8_t, Position::L0B> slot_83 = l0b_raw.slot[1]; // #1071
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_3 = l0b_raw.slot[1].as<fp8_e4m3fn_t>(); // #1072
                        const Tensor<uint8_t, Position::L0B> slot_84 = l0b_raw.slot[2]; // #1073
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_3 = l0b_raw.slot[2].as<fp8_e4m3fn_t>(); // #1074
                        const Tensor<uint8_t, Position::L0B> slot_85 = l0b_raw.slot[3]; // #1075
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b3_3 = l0b_raw.slot[3].as<fp8_e4m3fn_t>(); // #1076
                        ev_hw2_ready.wait(); // #1077
                        ev_l0ah0_valid.wait(); // #1078
                        const Tensor<uint8_t, Position::L1> view_114 = sh_l1_a0.get(hw2_0a_6); // #1079
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_115 =
                            sh_l1_a0.get(hw2_0a_6).as<fp8_e4m3fn_t>(); // #1080
                        l1_to_l0_mx<false>(l0a0_3, view_115, l1_x0[1408], 128, 3072, 128, 128); // #1081
                        ev_l0ah0_ready.set(); // #1082
                        ev_l0b0_valid.wait(); // #1083
                        const Tensor<uint8_t, Position::L1> view_116 = sh_l1_w0.get(hw2_0a_6); // #1084
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_117 =
                            sh_l1_w0.get(hw2_0a_6).as<fp8_e4m3fn_t>(); // #1085
                        l1_to_l0_mx<false>(l0b0_3, view_117, slot_73[1408], 128, 3072, 128, 128); // #1086
                        ev_l0b0_ready.set(); // #1087
                        ev_l0b1_valid.wait(); // #1088
                        const Tensor<uint8_t, Position::L1> view_118 = sh_l1_w1.get(hw2_0a_6); // #1089
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_119 =
                            sh_l1_w1.get(hw2_0a_6).as<fp8_e4m3fn_t>(); // #1090
                        l1_to_l0_mx<false>(l0b1_3, view_119, slot_75[1408], 128, 3072, 128, 128); // #1091
                        ev_l0b1_ready.set(); // #1092
                        ev_l0b2_valid.wait(); // #1093
                        const Tensor<uint8_t, Position::L1> view_120 = sh_l1_a1.get(hw2_0a_6); // #1094
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_121 =
                            sh_l1_a1.get(hw2_0a_6).as<fp8_e4m3fn_t>(); // #1095
                        l1_to_l0_mx<false>(l0b2_3, view_121, slot_77[1408], 128, 3072, 128, 128); // #1096
                        ev_l0b2_ready.set(); // #1097
                        ev_l0b3_valid.wait(); // #1098
                        const Tensor<uint8_t, Position::L1> view_122 = l1_w2.get(hw2_0a_6); // #1099
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_123 =
                            l1_w2.get(hw2_0a_6).as<fp8_e4m3fn_t>(); // #1100
                        l1_to_l0_mx<false>(l0b3_3, view_123, slot_79[1408], 128, 3072, 128, 128); // #1101
                        ev_l0b3_ready.set(); // #1102
                        ev_l0ah1_valid.wait(); // #1103
                        const Tensor<uint8_t, Position::L1> view_124 = sh_l1_a0.get(hw2_0a_6)[16384]; // #1104
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_125 =
                            sh_l1_a0.get(hw2_0a_6).as<fp8_e4m3fn_t>()[16384]; // #1105
                        l1_to_l0_mx<false>(l0a1_3, view_125, l1_x0[1472], 128, 3072, 128, 128); // #1106
                        ev_l0ah1_ready.set(); // #1107
                        ev_l0ah0_ready.wait(); // #1108
                        ev_l0b0_ready.wait(); // #1109
                        mmad_mx(l0c0, l0a0_3, l0b0_3, 128, 128, 128, false); // #1110
                        ev_l0b0_valid.set(); // #1111
                        ev_l0b0_valid.wait(); // #1112
                        const Tensor<uint8_t, Position::L1> view_126 = sh_l1_w0.get(hw2_0a_6)[16384]; // #1113
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_127 =
                            sh_l1_w0.get(hw2_0a_6).as<fp8_e4m3fn_t>()[16384]; // #1114
                        l1_to_l0_mx<false>(l0b0_3, view_127, slot_73[1472], 128, 3072, 128, 128); // #1115
                        ev_l0b0_ready.set(); // #1116
                        ev_l0b1_ready.wait(); // #1117
                        mmad_mx(l0c1, l0a0_3, l0b1_3, 128, 128, 128, false); // #1118
                        ev_l0b1_valid.set(); // #1119
                        ev_l0b1_valid.wait(); // #1120
                        const Tensor<uint8_t, Position::L1> view_128 = sh_l1_w1.get(hw2_0a_6)[16384]; // #1121
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_129 =
                            sh_l1_w1.get(hw2_0a_6).as<fp8_e4m3fn_t>()[16384]; // #1122
                        l1_to_l0_mx<false>(l0b1_3, view_129, slot_75[1472], 128, 3072, 128, 128); // #1123
                        ev_l0b1_ready.set(); // #1124
                        ev_l0b2_ready.wait(); // #1125
                        mmad_mx(l0c2, l0a0_3, l0b2_3, 128, 128, 128, false); // #1126
                        ev_l0b2_valid.set(); // #1127
                        ev_l0b2_valid.wait(); // #1128
                        const Tensor<uint8_t, Position::L1> view_130 = sh_l1_a1.get(hw2_0a_6)[16384]; // #1129
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_131 =
                            sh_l1_a1.get(hw2_0a_6).as<fp8_e4m3fn_t>()[16384]; // #1130
                        l1_to_l0_mx<false>(l0b2_3, view_131, slot_77[1472], 128, 3072, 128, 128); // #1131
                        ev_l0b2_ready.set(); // #1132
                        ev_l0b3_ready.wait(); // #1133
                        mmad_mx(l0c3, l0a0_3, l0b3_3, 128, 128, 128, false); // #1134
                        ev_l0ah0_valid.set(); // #1135
                        ev_l0b3_valid.set(); // #1136
                        ev_l0b3_valid.wait(); // #1137
                        const Tensor<uint8_t, Position::L1> view_132 = l1_w2.get(hw2_0a_6)[16384]; // #1138
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_133 =
                            l1_w2.get(hw2_0a_6).as<fp8_e4m3fn_t>()[16384]; // #1139
                        l1_to_l0_mx<false>(l0b3_3, view_133, slot_79[1472], 128, 3072, 128, 128); // #1140
                        ev_hw2_valid.set(); // #1141
                        ev_l0b3_ready.set(); // #1142
                        ev_l0ah1_ready.wait(); // #1143
                        ev_l0b0_ready.wait(); // #1144
                        mmad_mx(l0c0, l0a1_3, l0b0_3, 128, 128, 128, false); // #1145
                        ev_l0b0_valid.set(); // #1146
                        ev_l0b1_ready.wait(); // #1147
                        mmad_mx(l0c1, l0a1_3, l0b1_3, 128, 128, 128, false); // #1148
                        ev_l0b1_valid.set(); // #1149
                        ev_l0b2_ready.wait(); // #1150
                        mmad_mx(l0c2, l0a1_3, l0b2_3, 128, 128, 128, false); // #1151
                        ev_l0b2_valid.set(); // #1152
                        ev_l0b3_ready.wait(); // #1153
                        mmad_mx(l0c3, l0a1_3, l0b3_3, 128, 128, 128, false); // #1154
                        ev_l0ah1_valid.set(); // #1155
                        ev_l0b3_valid.set(); // #1156
                        ev_w1_g_valid.set(); // #1157
                        const int32_t hw2_0a_7 = hw2_0a_6 + 1; // #1158
                        ev_c0_ready.set(); // #1159
                        ev_c1_ready.set(); // #1160
                        ev_c2_ready.set(); // #1161
                        ev_c3_ready.set(); // #1162
                        WAIT_VEC<PIPE_S>(1); // #1163
                        const Tensor<bfloat16_t, Position::UB> slot_86 = ub_cv_g.get(gu_beat_0a_carry_3); // #1164
                        const int32_t vm_lo_2 = Min(vm_14, 64); // #1165
                        const int32_t vm_hi_2 = Max(vm_14 - 64, 0); // #1166 #1167
                        ev_c0_ready.wait(); // #1168
                        const Tensor<bfloat16_t, Position::UB> view_134 = ub_cv_g.get(gu_beat_0a_carry_3); // #1169
                        const Tensor<float, Position::L0C> view_135 = l0c0; // #1170
                        l0c_to_ub(view_134, view_135, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false,
                            false); // #1171
                        const bool cmp_46 = vm_hi_2 > 0; // #1172
                        if (cmp_46) { // #1176
                            const Tensor<bfloat16_t, Position::UB> view_136 = ub_cv_g.get(gu_beat_0a_carry_3); // #1173
                            const Tensor<float, Position::L0C> view_137 = l0c0[1024]; // #1174
                            l0c_to_ub(view_136, view_137, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false,
                                false); // #1175
                        }
                        ev_c0_valid.set(); // #1177
                        ev_c1_ready.wait(); // #1178
                        const Tensor<bfloat16_t, Position::UB> view_138 =
                            ub_cv_g.get(gu_beat_0a_carry_3)[8192]; // #1179
                        const Tensor<float, Position::L0C> view_139 = l0c1; // #1180
                        l0c_to_ub(view_138, view_139, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false,
                            false); // #1181
                        if (cmp_46) { // #1186
                            const Tensor<bfloat16_t, Position::UB> view_140 =
                                ub_cv_g.get(gu_beat_0a_carry_3)[8192]; // #1183
                            const Tensor<float, Position::L0C> view_141 = l0c1[1024]; // #1184
                            l0c_to_ub(view_140, view_141, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false,
                                false); // #1185
                        }
                        ev_c1_valid.set(); // #1187
                        const Tensor<bfloat16_t, Position::UB> slot_87 = ub_cv_u.get(gu_beat_0a_carry_3); // #1188
                        ev_c2_ready.wait(); // #1192
                        const Tensor<bfloat16_t, Position::UB> view_142 = ub_cv_u.get(gu_beat_0a_carry_3); // #1193
                        const Tensor<float, Position::L0C> view_143 = l0c2; // #1194
                        l0c_to_ub(view_142, view_143, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false,
                            false); // #1195
                        if (cmp_46) { // #1200
                            const Tensor<bfloat16_t, Position::UB> view_144 = ub_cv_u.get(gu_beat_0a_carry_3); // #1197
                            const Tensor<float, Position::L0C> view_145 = l0c2[1024]; // #1198
                            l0c_to_ub(view_144, view_145, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false,
                                false); // #1199
                        }
                        ev_c2_valid.set(); // #1201
                        ev_c3_ready.wait(); // #1202
                        const Tensor<bfloat16_t, Position::UB> view_146 =
                            ub_cv_u.get(gu_beat_0a_carry_3)[8192]; // #1203
                        const Tensor<float, Position::L0C> view_147 = l0c3; // #1204
                        l0c_to_ub(view_146, view_147, vm_lo_2, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false,
                            false); // #1205
                        if (cmp_46) { // #1210
                            const Tensor<bfloat16_t, Position::UB> view_148 =
                                ub_cv_u.get(gu_beat_0a_carry_3)[8192]; // #1207
                            const Tensor<float, Position::L0C> view_149 = l0c3[1024]; // #1208
                            l0c_to_ub(view_148, view_149, vm_hi_2, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false,
                                false); // #1209
                        }
                        ev_c3_valid.set(); // #1211
                        CUBE_READY<PIPE_FIX>(1); // #1212
                        gu_beat_0a_4_state = gu_beat_0a_carry_3 + 1; // #1213 #14507
                        hw2_0a_8_state = hw2_0a_7; // #14508
                    }
                    const int32_t gu_beat_0a_4 = (int32_t)(gu_beat_0a_4_state); // #14510
                    const int32_t hw2_0a_8 = (int32_t)(hw2_0a_8_state); // #14511
                    ev_x_valid.set(); // #1216
                    gu_beat_0a_5_state = gu_beat_0a_4; // #14512
                    hw2_0a_9_state = hw2_0a_8; // #14513
                }
                const int32_t gu_beat_0a_5 = (int32_t)(gu_beat_0a_5_state); // #14515
                const int32_t hw2_0a_9 = (int32_t)(hw2_0a_9_state); // #14516
                gu_beat_0a_6_state = gu_beat_0a_5; // #14517
                hw2_0a_10_state = hw2_0a_9; // #14518
            }
            const int32_t gu_beat_0a_6 = (int32_t)(gu_beat_0a_6_state); // #14519
            const int32_t hw2_0a_10 = (int32_t)(hw2_0a_10_state); // #14520
            gu_beat_0a_7_state = gu_beat_0a_6; // #14521
            hw2_0a_11_state = hw2_0a_10; // #14522
        }
        PipeBarrier<PIPE_ALL>(); // #1224
    }
    WAIT_VEC<PIPE_S>(6); // #4889
    DataCacheCleanAndInvalid(tile_sched, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE,
        (uint64_t)AscendC::DcciDst::CACHELINE_OUT); // #4890
    const int32_t total_tiles = meta_out.load(0); // #4900
    const int32_t rem_tiles = Max(0, total_tiles - gid); // #4901 #4902
    const int32_t idiv_82 = rem_tiles / G; // #17009
    const int32_t idiv_83 = rem_tiles % G; // #17010
    const bool idiv_84 = idiv_83 != 0; // #17011
    const bool idiv_85 = rem_tiles < 0; // #17012
    const bool idiv_86 = G < 0; // #17013
    const bool idiv_87 = idiv_85 == idiv_86; // #17014
    const bool idiv_88 = idiv_84 && idiv_87; // #17015
    const int32_t idiv_89 = (idiv_88) ? (1) : (0); // #17016
    const int32_t n_my_tiles = idiv_82 + idiv_89; // #4903
    if (n_my_tiles > 0) { // #4918 #9665
        const int32_t m0_g0 = tile_sched.load((gid * 4) + 2); // #4920 #4921 #4922
        const int32_t vm_g0 = tile_sched.load((gid * 4) + 3); // #4924 #4925 #4926
        int32_t comp_slot_4_state = 0; // #15633
        int32_t load_slot_5_state = 1; // #15636
        int32_t max_marked_head_3_state = 0; // #15637
        for (int32_t tile_i = 0; tile_i < n_my_tiles; tile_i += 1) { // #16162
            const int32_t comp_slot_carry = (int32_t)(comp_slot_4_state); // #15646
            const int32_t load_slot_carry = (int32_t)(load_slot_5_state); // #15649
            const int32_t max_marked_head_carry = (int32_t)(max_marked_head_3_state); // #15650
            const int32_t tid = gid + (tile_i * G); // #5091 #5092
            const int32_t vm_65 = tile_sched.load((tid * 4) + 3); // #5094 #5095 #5096
            const bool s0_active_b = (tile_i + 1) < n_my_tiles; // #5097 #5098
            const int32_t flat_e = tile_sched.load(tid * 4); // #5101 #5102
            const int32_t vm0 = Min(128, vm_65); // #5103
            const int32_t vm1 = Max(0, vm_65 - 128); // #5104 #5105
            const bool gmm2_active_b = tile_i >= 1; // #5106
            int32_t flat_e_p_2_state = 0; // #15659
            int32_t h_row_base_r_2_state = 0; // #15660
            int32_t m0_p_2_state = 0; // #15661
            int32_t vm0_p_2_state = 0; // #15662
            int32_t vm1_p_2_state = 0; // #15663
            if (gmm2_active_b) { // #5136
                const int32_t tid_p = gid + ((tile_i - 1) * G); // #5112 #5113 #5114
                const int32_t flat_e_p_1 = tile_sched.load(tid_p * 4); // #5116 #5117
                const int32_t m0_p_1 = tile_sched.load((tid_p * 4) + 2); // #5119 #5120 #5121
                const int32_t vm_p = tile_sched.load((tid_p * 4) + 3); // #5123 #5124 #5125
                const int32_t vm0_p_1 = Min(128, vm_p); // #5126
                const int32_t vm1_p_1 = Max(0, vm_p - 128); // #5127 #5128
                const int32_t h_row_base_r_1 = ((gid * 2) + ((tile_i - 1) & 1)) * 1280; // #5129 #5130 #5131 #5132 #5133
                flat_e_p_2_state = flat_e_p_1; // #15664
                h_row_base_r_2_state = h_row_base_r_1; // #15665
                m0_p_2_state = m0_p_1; // #15666
                vm0_p_2_state = vm0_p_1; // #15667
                vm1_p_2_state = vm1_p_1; // #15668
            } else {
                flat_e_p_2_state = 0; // #15669
                h_row_base_r_2_state = 0; // #15670
                m0_p_2_state = 0; // #15671
                vm0_p_2_state = 0; // #15672
                vm1_p_2_state = 0; // #15673
            }
            const int32_t flat_e_p_2 = (int32_t)(flat_e_p_2_state); // #15674
            const int32_t h_row_base_r_2 = (int32_t)(h_row_base_r_2_state); // #15675
            const int32_t m0_p_2 = (int32_t)(m0_p_2_state); // #15676
            const int32_t vm0_p_2 = (int32_t)(vm0_p_2_state); // #15677
            const int32_t vm1_p_2 = (int32_t)(vm1_p_2_state); // #15678
            const bool vm1_p_pos_b = vm1_p_2 > 0; // #5137
            const int32_t x_row_base_r = ((gid * 2) + (tile_i & 1)) * 256; // #5138 #5139 #5140 #5141
            WAIT_VEC<PIPE_S>(0); // #5142
            ev_x_valid.wait(); // #5143
            if (vm0 < 128) { // #5144 #5148
                set_constant_to_l1(l1_x0, (uint8_t)((uint8_t)(0)), 512); // #5145
                set_constant_to_l1(l1_xs0, (uint8_t)((uint8_t)(0)), 32); // #5146
                PipeBarrier<PIPE_MTE2>(); // #5147
            }
            const GMTensor<uint8_t> view_649 = x_ws[(x_row_base_r * 128)]; // #5151
            gm_to_l1_nd2nz(l1_x0, view_649, vm0, 128, 128, 128); // #5152
            const GMTensor<uint8_t> view_650 = x_scale_ws[(x_row_base_r * 8)]; // #5155
            gm_to_l1_mx_scale_nd2nz(l1_xs0, view_650, vm0, 8, 8); // #5156
            const bool cmp_189 = vm1 > 0; // #5157
            if (cmp_189) { // #5175
                if (vm1 < 128) { // #5158 #5162
                    set_constant_to_l1(l1_x1, (uint8_t)((uint8_t)(0)), 512); // #5159
                    set_constant_to_l1(l1_xs1, (uint8_t)((uint8_t)(0)), 32); // #5160
                    PipeBarrier<PIPE_MTE2>(); // #5161
                }
                const int32_t add_318 = x_row_base_r + 128; // #5163
                const GMTensor<uint8_t> view_651 = x_ws[(add_318 * 128)]; // #5167
                gm_to_l1_nd2nz(l1_x1, view_651, vm1, 128, 128, 128); // #5168
                const GMTensor<uint8_t> view_652 = x_scale_ws[(add_318 * 8)]; // #5173
                gm_to_l1_mx_scale_nd2nz(l1_xs1, view_652, vm1, 8, 8); // #5174
            }
            CUBE_READY<PIPE_MTE2>(0); // #5176
            ev_x_ready.set(); // #5177
            ev_w1_g_valid.wait(); // #5178
            const Tensor<uint8_t, Position::L1> slot_284 = l1_w1.slot[0]; // #5179
            const GMTensor<uint8_t> view_653 = w_gate_q[(flat_e * 163840)]; // #5180
            gm_to_l1_nd2nz(slot_284, view_653, 128, 128, 128, 128); // #5181
            const Tensor<uint8_t, Position::L1> slot_285 = l1_w1s.slot[0]; // #5182
            const GMTensor<uint8_t> view_654 = w_gate_s[(flat_e * 10240)]; // #5183
            gm_to_l1_mx_scale_nd2nz(slot_285, view_654, 128, 8, 8); // #5184
            ev_w1_g_ready.set(); // #5185
            ev_w1_u_valid.wait(); // #5186
            const Tensor<uint8_t, Position::L1> slot_286 = l1_w1.slot[1]; // #5187
            const GMTensor<uint8_t> view_655 = w_up_q[(flat_e * 163840)]; // #5188
            gm_to_l1_nd2nz(slot_286, view_655, 128, 128, 128, 128); // #5189
            const Tensor<uint8_t, Position::L1> slot_287 = l1_w1s.slot[1]; // #5190
            const GMTensor<uint8_t> view_656 = w_up_s[(flat_e * 10240)]; // #5191
            gm_to_l1_mx_scale_nd2nz(slot_287, view_656, 128, 8, 8); // #5192
            ev_w1_u_ready.set(); // #5193
            ev_x_ready.wait(); // #5194
            ev_l0ax_valid.wait(); // #5195
            const Tensor<fp4x2_e2m1_t, Position::L0A> view_657 = l0a_x0.as<fp4x2_e2m1_t>(); // #5196
            const Tensor<fp4x2_e2m1_t, Position::L1> view_658 = l1_x0.as<fp4x2_e2m1_t>(); // #5197
            l1_to_l0_mx<false>(view_657, view_658, l1_xs0, 128, 256, 128, 256); // #5198
            if (cmp_189) { // #5203
                const Tensor<fp4x2_e2m1_t, Position::L0A> view_659 = l0a_x1.as<fp4x2_e2m1_t>(); // #5200
                const Tensor<fp4x2_e2m1_t, Position::L1> view_660 = l1_x1.as<fp4x2_e2m1_t>(); // #5201
                l1_to_l0_mx<false>(view_659, view_660, l1_xs1, 128, 256, 128, 256); // #5202
            }
            ev_x_valid.set(); // #5204
            ev_l0ax_ready.set(); // #5205
            ev_l0ax_ready.wait(); // #5206
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x0_c = l0a_x0.as<fp4x2_e2m1_t>(); // #5207
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x1_c = l0a_x1.as<fp4x2_e2m1_t>(); // #5208
            const Tensor<uint8_t, Position::L0B> slot_288 = l0b_raw.slot[0]; // #5209
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_g = l0b_raw.slot[0].as<fp4x2_e2m1_t>(); // #5210
            const Tensor<uint8_t, Position::L0B> slot_289 = l0b_raw.slot[1]; // #5211
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_u = l0b_raw.slot[1].as<fp4x2_e2m1_t>(); // #5212
            ev_w1_g_ready.wait(); // #5214
            ev_l0b0_valid.wait(); // #5215
            const Tensor<uint8_t, Position::L1> slot_290 = l1_w1.slot[0]; // #5216
            const Tensor<fp4x2_e2m1_t, Position::L1> view_661 = l1_w1.slot[0].as<fp4x2_e2m1_t>(); // #5217
            const Tensor<uint8_t, Position::L1> slot_291 = l1_w1s.slot[0]; // #5218
            l1_to_l0_mx<false>(l0b_g, view_661, slot_291, 128, 256, 128, 256); // #5219
            ev_w1_g_valid.set(); // #5220
            ev_l0b0_ready.set(); // #5221
            ev_w1_g_valid.wait(); // #5222
            const Tensor<uint8_t, Position::L1> slot_292 = l1_w1.slot[0]; // #5223
            const GMTensor<uint8_t> view_662 = w_gate_q[((flat_e * 163840) + 16384)]; // #5224
            gm_to_l1_nd2nz(slot_292, view_662, 128, 128, 128, 128); // #5225
            const Tensor<uint8_t, Position::L1> slot_293 = l1_w1s.slot[0]; // #5226
            const GMTensor<uint8_t> view_663 = w_gate_s[((flat_e * 10240) + 1024)]; // #5227
            gm_to_l1_mx_scale_nd2nz(slot_293, view_663, 128, 8, 8); // #5228
            ev_w1_g_ready.set(); // #5229
            ev_l0b0_ready.wait(); // #5230
            ev_c2_valid.wait(); // #5231
            mmad_mx(l0c2, l0a_x0_c, l0b_g, 128, 128, 256, true); // #5232
            ev_c2_ready.set(); // #5233
            if (cmp_189) { // #5237
                ev_c3_valid.wait(); // #5234
                mmad_mx(l0c3, l0a_x1_c, l0b_g, 128, 128, 256, true); // #5235
                ev_c3_ready.set(); // #5236
            }
            ev_l0b0_valid.set(); // #5238
            ev_w1_u_ready.wait(); // #5239
            ev_l0b1_valid.wait(); // #5240
            const Tensor<uint8_t, Position::L1> slot_294 = l1_w1.slot[1]; // #5241
            const Tensor<fp4x2_e2m1_t, Position::L1> view_664 = l1_w1.slot[1].as<fp4x2_e2m1_t>(); // #5242
            const Tensor<uint8_t, Position::L1> slot_295 = l1_w1s.slot[1]; // #5243
            l1_to_l0_mx<false>(l0b_u, view_664, slot_295, 128, 256, 128, 256); // #5244
            ev_w1_u_valid.set(); // #5245
            ev_l0b1_ready.set(); // #5246
            ev_w1_u_valid.wait(); // #5247
            const Tensor<uint8_t, Position::L1> slot_296 = l1_w1.slot[1]; // #5248
            const GMTensor<uint8_t> view_665 = w_up_q[((flat_e * 163840) + 16384)]; // #5249
            gm_to_l1_nd2nz(slot_296, view_665, 128, 128, 128, 128); // #5250
            const Tensor<uint8_t, Position::L1> slot_297 = l1_w1s.slot[1]; // #5251
            const GMTensor<uint8_t> view_666 = w_up_s[((flat_e * 10240) + 1024)]; // #5252
            gm_to_l1_mx_scale_nd2nz(slot_297, view_666, 128, 8, 8); // #5253
            ev_w1_u_ready.set(); // #5254
            WAIT_VEC<PIPE_S>(1); // #5255
            ev_c2_ready.wait(); // #5256
            const Tensor<bfloat16_t, Position::UB> slot_298 = ub_cv_g.slot[0]; // #5257
            const Tensor<half, Position::UB> view_667 = ub_cv_g.slot[0].as<half>(); // #5258
            l0c_to_ub(view_667, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #5259
            ev_c2_valid.set(); // #5260
            if (cmp_189) { // #5266
                ev_c3_ready.wait(); // #5261
                const Tensor<bfloat16_t, Position::UB> slot_299 = ub_cv_g.slot[0]; // #5262
                const Tensor<half, Position::UB> view_668 = ub_cv_g.slot[0].as<half>(); // #5263
                l0c_to_ub(view_668, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #5264
                ev_c3_valid.set(); // #5265
            }
            ev_l0b1_ready.wait(); // #5267
            ev_c2_valid.wait(); // #5268
            mmad_mx(l0c2, l0a_x0_c, l0b_u, 128, 128, 256, true); // #5269
            ev_c2_ready.set(); // #5270
            if (cmp_189) { // #5274
                ev_c3_valid.wait(); // #5271
                mmad_mx(l0c3, l0a_x1_c, l0b_u, 128, 128, 256, true); // #5272
                ev_c3_ready.set(); // #5273
            }
            ev_l0b1_valid.set(); // #5275
            ev_c2_ready.wait(); // #5276
            const Tensor<bfloat16_t, Position::UB> slot_300 = ub_cv_u.slot[0]; // #5277
            const Tensor<half, Position::UB> view_669 = ub_cv_u.slot[0].as<half>(); // #5278
            l0c_to_ub(view_669, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #5279
            ev_c2_valid.set(); // #5280
            if (cmp_189) { // #5286
                ev_c3_ready.wait(); // #5281
                const Tensor<bfloat16_t, Position::UB> slot_301 = ub_cv_u.slot[0]; // #5282
                const Tensor<half, Position::UB> view_670 = ub_cv_u.slot[0].as<half>(); // #5283
                l0c_to_ub(view_670, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #5284
                ev_c3_valid.set(); // #5285
            }
            CUBE_READY<PIPE_FIX>(1); // #5287
            if (gmm2_active_b) { // #5380
                WAIT_VEC<PIPE_S>(2); // #5288
                ev_hl1_valid.wait(); // #5289
                const Tensor<uint8_t, Position::L1> slot_302 = sh_l1_a0.slot[0]; // #5290
                const Tensor<uint8_t, Position::L1> slot_303 = sh_l1_as0.slot[0]; // #5291
                const Tensor<uint8_t, Position::L1> slot_304 = sh_l1_a0.slot[1]; // #5292
                const Tensor<uint8_t, Position::L1> slot_305 = sh_l1_as0.slot[1]; // #5293
                const Tensor<uint8_t, Position::L1> slot_306 = sh_l1_a1.slot[0]; // #5294
                const Tensor<uint8_t, Position::L1> slot_307 = sh_l1_as1.slot[0]; // #5295
                const Tensor<uint8_t, Position::L1> slot_308 = sh_l1_a1.slot[1]; // #5296
                const Tensor<uint8_t, Position::L1> slot_309 = sh_l1_as1.slot[1]; // #5297
                if (vm0_p_2 < 128) { // #5298 #5304
                    set_constant_to_l1(slot_302, (uint8_t)((uint8_t)(0)), 1024); // #5299
                    set_constant_to_l1(slot_303, (uint8_t)((uint8_t)(0)), 64); // #5300
                    set_constant_to_l1(slot_304, (uint8_t)((uint8_t)(0)), 1024); // #5301
                    set_constant_to_l1(slot_305, (uint8_t)((uint8_t)(0)), 64); // #5302
                    PipeBarrier<PIPE_MTE2>(); // #5303
                }
                const GMTensor<uint8_t> view_671 = h_ws[(h_row_base_r_2 * 128)]; // #5309
                gm_to_l1_nd2nz(slot_302, view_671, vm0_p_2, 128, 128, 128); // #5310
                const GMTensor<uint8_t> view_672 = h_scale_ws[(h_row_base_r_2 * 8)]; // #5315
                gm_to_l1_mx_scale_nd2nz(slot_303, view_672, vm0_p_2, 8, 8); // #5316
                const int32_t add_330 = h_row_base_r_2 + 256; // #5317
                const GMTensor<uint8_t> view_673 = h_ws[(add_330 * 128)]; // #5321
                gm_to_l1_nd2nz(slot_304, view_673, vm0_p_2, 128, 128, 128); // #5322
                const GMTensor<uint8_t> view_674 = h_scale_ws[(add_330 * 8)]; // #5327
                gm_to_l1_mx_scale_nd2nz(slot_305, view_674, vm0_p_2, 8, 8); // #5328
                if (vm1_p_pos_b) { // #5369
                    if (vm1_p_2 < 128) { // #5330 #5336
                        set_constant_to_l1(slot_306, (uint8_t)((uint8_t)(0)), 1024); // #5331
                        set_constant_to_l1(slot_307, (uint8_t)((uint8_t)(0)), 64); // #5332
                        set_constant_to_l1(slot_308, (uint8_t)((uint8_t)(0)), 1024); // #5333
                        set_constant_to_l1(slot_309, (uint8_t)((uint8_t)(0)), 64); // #5334
                        PipeBarrier<PIPE_MTE2>(); // #5335
                    }
                    const int32_t add_337 = h_row_base_r_2 + 128; // #5338
                    const GMTensor<uint8_t> view_675 = h_ws[(add_337 * 128)]; // #5343
                    gm_to_l1_nd2nz(slot_306, view_675, vm1_p_2, 128, 128, 128); // #5344
                    const GMTensor<uint8_t> view_676 = h_scale_ws[(add_337 * 8)]; // #5351
                    gm_to_l1_mx_scale_nd2nz(slot_307, view_676, vm1_p_2, 8, 8); // #5352
                    const int32_t add_347 = add_330 + 128; // #5354
                    const GMTensor<uint8_t> view_677 = h_ws[(add_347 * 128)]; // #5359
                    gm_to_l1_nd2nz(slot_308, view_677, vm1_p_2, 128, 128, 128); // #5360
                    const GMTensor<uint8_t> view_678 = h_scale_ws[(add_347 * 8)]; // #5367
                    gm_to_l1_mx_scale_nd2nz(slot_309, view_678, vm1_p_2, 8, 8); // #5368
                }
                ev_hl1_ready.set(); // #5370
                if (vm1_p_pos_b) { // #5379
                    const Tensor<uint8_t, Position::L1> slot_310 = l1_w2.slot[0]; // #5371
                    const Tensor<uint8_t, Position::L1> slot_311 = l1_w2s.slot[0]; // #5372
                    ev_w2_valid.wait(); // #5373
                    const GMTensor<uint8_t> view_679 = w_down_q[(flat_e_p_2 * 163840)]; // #5374
                    gm_to_l1_nd2nz(slot_310, view_679, 128, 256, 128, 640); // #5375
                    const GMTensor<uint8_t> view_680 = w_down_s[(flat_e_p_2 * 10240)]; // #5376
                    gm_to_l1_mx_scale_nd2nz(slot_311, view_680, 128, 16, 40); // #5377
                    ev_w2_ready.set(); // #5378
                }
            }
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x0_c_1 = l0a_x0.as<fp4x2_e2m1_t>(); // #5381
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x1_c_1 = l0a_x1.as<fp4x2_e2m1_t>(); // #5382
            const Tensor<uint8_t, Position::L0B> slot_312 = l0b_raw.slot[0]; // #5383
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_g_1 = l0b_raw.slot[0].as<fp4x2_e2m1_t>(); // #5384
            const Tensor<uint8_t, Position::L0B> slot_313 = l0b_raw.slot[1]; // #5385
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_u_1 = l0b_raw.slot[1].as<fp4x2_e2m1_t>(); // #5386
            ev_w1_g_ready.wait(); // #5388
            ev_l0b0_valid.wait(); // #5389
            const Tensor<uint8_t, Position::L1> slot_314 = l1_w1.slot[0]; // #5390
            const Tensor<fp4x2_e2m1_t, Position::L1> view_681 = l1_w1.slot[0].as<fp4x2_e2m1_t>(); // #5391
            const Tensor<uint8_t, Position::L1> slot_315 = l1_w1s.slot[0]; // #5392
            l1_to_l0_mx<false>(l0b_g_1, view_681, slot_315, 128, 256, 128, 256); // #5393
            ev_w1_g_valid.set(); // #5394
            ev_l0b0_ready.set(); // #5395
            ev_w1_g_valid.wait(); // #5396
            const Tensor<uint8_t, Position::L1> slot_316 = l1_w1.slot[0]; // #5397
            const GMTensor<uint8_t> view_682 = w_gate_q[((flat_e * 163840) + 32768)]; // #5398
            gm_to_l1_nd2nz(slot_316, view_682, 128, 128, 128, 128); // #5399
            const Tensor<uint8_t, Position::L1> slot_317 = l1_w1s.slot[0]; // #5400
            const GMTensor<uint8_t> view_683 = w_gate_s[((flat_e * 10240) + 2048)]; // #5401
            gm_to_l1_mx_scale_nd2nz(slot_317, view_683, 128, 8, 8); // #5402
            ev_w1_g_ready.set(); // #5403
            ev_l0b0_ready.wait(); // #5404
            ev_c2_valid.wait(); // #5405
            mmad_mx(l0c2, l0a_x0_c_1, l0b_g_1, 128, 128, 256, true); // #5406
            ev_c2_ready.set(); // #5407
            if (cmp_189) { // #5411
                ev_c3_valid.wait(); // #5408
                mmad_mx(l0c3, l0a_x1_c_1, l0b_g_1, 128, 128, 256, true); // #5409
                ev_c3_ready.set(); // #5410
            }
            ev_l0b0_valid.set(); // #5412
            ev_w1_u_ready.wait(); // #5413
            ev_l0b1_valid.wait(); // #5414
            const Tensor<uint8_t, Position::L1> slot_318 = l1_w1.slot[1]; // #5415
            const Tensor<fp4x2_e2m1_t, Position::L1> view_684 = l1_w1.slot[1].as<fp4x2_e2m1_t>(); // #5416
            const Tensor<uint8_t, Position::L1> slot_319 = l1_w1s.slot[1]; // #5417
            l1_to_l0_mx<false>(l0b_u_1, view_684, slot_319, 128, 256, 128, 256); // #5418
            ev_w1_u_valid.set(); // #5419
            ev_l0b1_ready.set(); // #5420
            ev_w1_u_valid.wait(); // #5421
            const Tensor<uint8_t, Position::L1> slot_320 = l1_w1.slot[1]; // #5422
            const GMTensor<uint8_t> view_685 = w_up_q[((flat_e * 163840) + 32768)]; // #5423
            gm_to_l1_nd2nz(slot_320, view_685, 128, 128, 128, 128); // #5424
            const Tensor<uint8_t, Position::L1> slot_321 = l1_w1s.slot[1]; // #5425
            const GMTensor<uint8_t> view_686 = w_up_s[((flat_e * 10240) + 2048)]; // #5426
            gm_to_l1_mx_scale_nd2nz(slot_321, view_686, 128, 8, 8); // #5427
            ev_w1_u_ready.set(); // #5428
            WAIT_VEC<PIPE_S>(1); // #5429
            ev_c2_ready.wait(); // #5430
            const Tensor<bfloat16_t, Position::UB> slot_322 = ub_cv_g.slot[1]; // #5431
            const Tensor<half, Position::UB> view_687 = ub_cv_g.slot[1].as<half>(); // #5432
            l0c_to_ub(view_687, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #5433
            ev_c2_valid.set(); // #5434
            if (cmp_189) { // #5440
                ev_c3_ready.wait(); // #5435
                const Tensor<bfloat16_t, Position::UB> slot_323 = ub_cv_g.slot[1]; // #5436
                const Tensor<half, Position::UB> view_688 = ub_cv_g.slot[1].as<half>(); // #5437
                l0c_to_ub(view_688, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #5438
                ev_c3_valid.set(); // #5439
            }
            ev_l0b1_ready.wait(); // #5441
            ev_c2_valid.wait(); // #5442
            mmad_mx(l0c2, l0a_x0_c_1, l0b_u_1, 128, 128, 256, true); // #5443
            ev_c2_ready.set(); // #5444
            if (cmp_189) { // #5448
                ev_c3_valid.wait(); // #5445
                mmad_mx(l0c3, l0a_x1_c_1, l0b_u_1, 128, 128, 256, true); // #5446
                ev_c3_ready.set(); // #5447
            }
            ev_l0b1_valid.set(); // #5449
            ev_c2_ready.wait(); // #5450
            const Tensor<bfloat16_t, Position::UB> slot_324 = ub_cv_u.slot[1]; // #5451
            const Tensor<half, Position::UB> view_689 = ub_cv_u.slot[1].as<half>(); // #5452
            l0c_to_ub(view_689, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #5453
            ev_c2_valid.set(); // #5454
            if (cmp_189) { // #5460
                ev_c3_ready.wait(); // #5455
                const Tensor<bfloat16_t, Position::UB> slot_325 = ub_cv_u.slot[1]; // #5456
                const Tensor<half, Position::UB> view_690 = ub_cv_u.slot[1].as<half>(); // #5457
                l0c_to_ub(view_690, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #5458
                ev_c3_valid.set(); // #5459
            }
            CUBE_READY<PIPE_FIX>(1); // #5461
            if (gmm2_active_b) { // #5646
                ev_c0_valid.wait(); // #5462
                ev_c1_valid.wait(); // #5463
                ev_hl1_ready.wait(); // #5464
                if (vm1_p_pos_b) { // #5564
                    const Tensor<uint8_t, Position::L1> slot_326 = sh_l1_a0.slot[0]; // #5465
                    const Tensor<uint8_t, Position::L1> slot_327 = sh_l1_as0.slot[0]; // #5466
                    const Tensor<uint8_t, Position::L1> slot_328 = sh_l1_a1.slot[0]; // #5467
                    const Tensor<uint8_t, Position::L1> slot_329 = sh_l1_as1.slot[0]; // #5468
                    const Tensor<uint8_t, Position::L1> slot_330 = l1_w2.slot[0]; // #5469
                    const Tensor<uint8_t, Position::L1> slot_331 = l1_w2s.slot[0]; // #5470
                    const Tensor<uint8_t, Position::L0A> slot_332 = l0a_h.slot[0]; // #5471
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_4 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #5472
                    const Tensor<uint8_t, Position::L0A> slot_333 = l0a_h.slot[1]; // #5473
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_4 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #5474
                    const Tensor<uint8_t, Position::L0B> slot_334 = l0b_raw.slot[2]; // #5475
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_4 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #5476
                    const Tensor<uint8_t, Position::L0B> slot_335 = l0b_raw.slot[3]; // #5477
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b3_4 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #5478
                    ev_w2_ready.wait(); // #5479
                    ev_l0b2_valid.wait(); // #5480
                    const Tensor<uint8_t, Position::L1> view_691 = l1_w2.slot[0]; // #5481
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_692 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #5482
                    l1_to_l0_mx<false>(l0b2_4, view_692, slot_331, 128, 512, 128, 256); // #5483
                    ev_l0b2_ready.set(); // #5484
                    ev_l0b3_valid.wait(); // #5485
                    const Tensor<uint8_t, Position::L1> view_693 = l1_w2.slot[0][16384]; // #5486
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_694 =
                        l1_w2.slot[0].as<fp4x2_e2m1_t>()[16384]; // #5487
                    l1_to_l0_mx<false>(l0b3_4, view_694, slot_331[128], 128, 512, 128, 256); // #5488
                    ev_w2_valid.set(); // #5489
                    ev_l0b3_ready.set(); // #5490
                    ev_w2_valid.wait(); // #5491
                    const GMTensor<uint8_t> view_695 = w_down_q[((flat_e_p_2 * 163840) + 256)]; // #5492
                    gm_to_l1_nd2nz(slot_330, view_695, 128, 256, 128, 640); // #5493
                    const GMTensor<uint8_t> view_696 = w_down_s[((flat_e_p_2 * 10240) + 16)]; // #5494
                    gm_to_l1_mx_scale_nd2nz(slot_331, view_696, 128, 16, 40); // #5495
                    ev_w2_ready.set(); // #5496
                    ev_l0ah0_valid.wait(); // #5497
                    const Tensor<uint8_t, Position::L1> view_697 = sh_l1_a0.slot[0]; // #5498
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_698 = sh_l1_a0.slot[0].as<fp4x2_e2m1_t>(); // #5499
                    l1_to_l0_mx<false>(l0a0_4, view_698, slot_327, 128, 256, 128, 256); // #5500
                    ev_l0ah0_ready.set(); // #5501
                    ev_l0ah1_valid.wait(); // #5502
                    const Tensor<uint8_t, Position::L1> view_699 = sh_l1_a1.slot[0]; // #5503
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_700 = sh_l1_a1.slot[0].as<fp4x2_e2m1_t>(); // #5504
                    l1_to_l0_mx<false>(l0a1_4, view_700, slot_329, 128, 256, 128, 256); // #5505
                    ev_l0ah1_ready.set(); // #5506
                    ev_l0ah0_ready.wait(); // #5507
                    ev_l0b2_ready.wait(); // #5508
                    mmad_mx(l0c0, l0a0_4, l0b2_4, 128, 128, 256, true); // #5509
                    ev_l0ah0_valid.set(); // #5510
                    ev_l0ah1_ready.wait(); // #5511
                    mmad_mx(l0c1, l0a1_4, l0b2_4, 128, 128, 256, true); // #5512
                    ev_l0ah1_valid.set(); // #5513
                    ev_l0b2_valid.set(); // #5514
                } else {
                    const Tensor<uint8_t, Position::L1> slot_336 = sh_l1_a0.slot[0]; // #5515
                    const Tensor<uint8_t, Position::L1> slot_337 = sh_l1_as0.slot[0]; // #5516
                    const Tensor<uint8_t, Position::L1> slot_338 = l1_w2.slot[0]; // #5517
                    const Tensor<uint8_t, Position::L1> slot_339 = l1_w2s.slot[0]; // #5518
                    const Tensor<uint8_t, Position::L0A> slot_340 = l0a_h.slot[0]; // #5519
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_d = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #5520
                    const Tensor<uint8_t, Position::L0B> slot_341 = l0b_raw.slot[2]; // #5521
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d2 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #5522
                    const Tensor<uint8_t, Position::L0B> slot_342 = l0b_raw.slot[3]; // #5523
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d3 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #5524
                    ev_l0ah0_valid.wait(); // #5525
                    const Tensor<uint8_t, Position::L1> view_701 = sh_l1_a0.slot[0]; // #5526
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_702 = sh_l1_a0.slot[0].as<fp4x2_e2m1_t>(); // #5527
                    l1_to_l0_mx<false>(l0a_d, view_702, slot_337, 128, 256, 128, 256); // #5528
                    ev_l0ah0_ready.set(); // #5529
                    ev_w2_valid.wait(); // #5530
                    const GMTensor<uint8_t> view_703 = w_down_q[(flat_e_p_2 * 163840)]; // #5531
                    gm_to_l1_nd2nz(slot_338, view_703, 128, 128, 128, 640); // #5532
                    const GMTensor<uint8_t> view_704 = w_down_s[(flat_e_p_2 * 10240)]; // #5533
                    gm_to_l1_mx_scale_nd2nz(slot_339, view_704, 128, 8, 40); // #5534
                    ev_w2_ready.set(); // #5535
                    ev_w2_ready.wait(); // #5536
                    ev_l0b2_valid.wait(); // #5537
                    const Tensor<uint8_t, Position::L1> view_705 = l1_w2.slot[0]; // #5538
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_706 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #5539
                    l1_to_l0_mx<false>(l0b_d2, view_706, slot_339, 128, 256, 128, 256); // #5540
                    ev_w2_valid.set(); // #5541
                    ev_l0b2_ready.set(); // #5542
                    ev_w2_valid.wait(); // #5543
                    const GMTensor<uint8_t> view_707 = w_down_q[((flat_e_p_2 * 163840) + 81920)]; // #5544
                    gm_to_l1_nd2nz(slot_338, view_707, 128, 128, 128, 640); // #5545
                    const GMTensor<uint8_t> view_708 = w_down_s[((flat_e_p_2 * 10240) + 5120)]; // #5546
                    gm_to_l1_mx_scale_nd2nz(slot_339, view_708, 128, 8, 40); // #5547
                    ev_w2_ready.set(); // #5548
                    ev_l0ah0_ready.wait(); // #5549
                    ev_l0b2_ready.wait(); // #5550
                    mmad_mx(l0c0, l0a_d, l0b_d2, 128, 128, 256, true); // #5551
                    ev_l0b2_valid.set(); // #5552
                    ev_w2_ready.wait(); // #5553
                    ev_l0b3_valid.wait(); // #5554
                    const Tensor<uint8_t, Position::L1> view_709 = l1_w2.slot[0]; // #5555
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_710 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #5556
                    l1_to_l0_mx<false>(l0b_d3, view_710, slot_339, 128, 256, 128, 256); // #5557
                    ev_w2_valid.set(); // #5558
                    ev_l0b3_ready.set(); // #5559
                    ev_l0b3_ready.wait(); // #5560
                    mmad_mx(l0c1, l0a_d, l0b_d3, 128, 128, 256, true); // #5561
                    ev_l0ah0_valid.set(); // #5562
                    ev_l0b3_valid.set(); // #5563
                }
                const Tensor<uint8_t, Position::L1> slot_343 = sh_l1_w0.slot[0]; // #5565
                const Tensor<uint8_t, Position::L1> slot_344 = sh_l1_ws0.slot[0]; // #5566
                const Tensor<uint8_t, Position::L1> slot_345 = sh_l1_w0.slot[1]; // #5567
                const Tensor<uint8_t, Position::L1> slot_346 = sh_l1_ws0.slot[1]; // #5568
                const Tensor<uint8_t, Position::L1> slot_347 = sh_l1_w1.slot[0]; // #5569
                const Tensor<uint8_t, Position::L1> slot_348 = sh_l1_ws1.slot[0]; // #5570
                const Tensor<uint8_t, Position::L1> slot_349 = sh_l1_w1.slot[1]; // #5571
                const Tensor<uint8_t, Position::L1> slot_350 = sh_l1_ws1.slot[1]; // #5572
                if (vm0_p_2 < 128) { // #5573 #5579
                    set_constant_to_l1(slot_343, (uint8_t)((uint8_t)(0)), 1024); // #5574
                    set_constant_to_l1(slot_344, (uint8_t)((uint8_t)(0)), 64); // #5575
                    set_constant_to_l1(slot_345, (uint8_t)((uint8_t)(0)), 1024); // #5576
                    set_constant_to_l1(slot_346, (uint8_t)((uint8_t)(0)), 64); // #5577
                    PipeBarrier<PIPE_MTE2>(); // #5578
                }
                const int32_t add_356 = h_row_base_r_2 + 512; // #5580
                const GMTensor<uint8_t> view_711 = h_ws[(add_356 * 128)]; // #5584
                gm_to_l1_nd2nz(slot_343, view_711, vm0_p_2, 128, 128, 128); // #5585
                const GMTensor<uint8_t> view_712 = h_scale_ws[(add_356 * 8)]; // #5590
                gm_to_l1_mx_scale_nd2nz(slot_344, view_712, vm0_p_2, 8, 8); // #5591
                const int32_t add_362 = h_row_base_r_2 + 768; // #5592
                const GMTensor<uint8_t> view_713 = h_ws[(add_362 * 128)]; // #5596
                gm_to_l1_nd2nz(slot_345, view_713, vm0_p_2, 128, 128, 128); // #5597
                const GMTensor<uint8_t> view_714 = h_scale_ws[(add_362 * 8)]; // #5602
                gm_to_l1_mx_scale_nd2nz(slot_346, view_714, vm0_p_2, 8, 8); // #5603
                if (vm1_p_pos_b) { // #5644
                    if (vm1_p_2 < 128) { // #5605 #5611
                        set_constant_to_l1(slot_347, (uint8_t)((uint8_t)(0)), 1024); // #5606
                        set_constant_to_l1(slot_348, (uint8_t)((uint8_t)(0)), 64); // #5607
                        set_constant_to_l1(slot_349, (uint8_t)((uint8_t)(0)), 1024); // #5608
                        set_constant_to_l1(slot_350, (uint8_t)((uint8_t)(0)), 64); // #5609
                        PipeBarrier<PIPE_MTE2>(); // #5610
                    }
                    const int32_t add_369 = add_356 + 128; // #5613
                    const GMTensor<uint8_t> view_715 = h_ws[(add_369 * 128)]; // #5618
                    gm_to_l1_nd2nz(slot_347, view_715, vm1_p_2, 128, 128, 128); // #5619
                    const GMTensor<uint8_t> view_716 = h_scale_ws[(add_369 * 8)]; // #5626
                    gm_to_l1_mx_scale_nd2nz(slot_348, view_716, vm1_p_2, 8, 8); // #5627
                    const int32_t add_379 = add_362 + 128; // #5629
                    const GMTensor<uint8_t> view_717 = h_ws[(add_379 * 128)]; // #5634
                    gm_to_l1_nd2nz(slot_349, view_717, vm1_p_2, 128, 128, 128); // #5635
                    const GMTensor<uint8_t> view_718 = h_scale_ws[(add_379 * 8)]; // #5642
                    gm_to_l1_mx_scale_nd2nz(slot_350, view_718, vm1_p_2, 8, 8); // #5643
                }
                ev_hl1_ready.set(); // #5645
            }
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x0_c_2 = l0a_x0.as<fp4x2_e2m1_t>(); // #5647
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x1_c_2 = l0a_x1.as<fp4x2_e2m1_t>(); // #5648
            const Tensor<uint8_t, Position::L0B> slot_351 = l0b_raw.slot[0]; // #5649
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_g_2 = l0b_raw.slot[0].as<fp4x2_e2m1_t>(); // #5650
            const Tensor<uint8_t, Position::L0B> slot_352 = l0b_raw.slot[1]; // #5651
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_u_2 = l0b_raw.slot[1].as<fp4x2_e2m1_t>(); // #5652
            ev_w1_g_ready.wait(); // #5654
            ev_l0b0_valid.wait(); // #5655
            const Tensor<uint8_t, Position::L1> slot_353 = l1_w1.slot[0]; // #5656
            const Tensor<fp4x2_e2m1_t, Position::L1> view_719 = l1_w1.slot[0].as<fp4x2_e2m1_t>(); // #5657
            const Tensor<uint8_t, Position::L1> slot_354 = l1_w1s.slot[0]; // #5658
            l1_to_l0_mx<false>(l0b_g_2, view_719, slot_354, 128, 256, 128, 256); // #5659
            ev_w1_g_valid.set(); // #5660
            ev_l0b0_ready.set(); // #5661
            ev_w1_g_valid.wait(); // #5662
            const Tensor<uint8_t, Position::L1> slot_355 = l1_w1.slot[0]; // #5663
            const GMTensor<uint8_t> view_720 = w_gate_q[((flat_e * 163840) + 49152)]; // #5664
            gm_to_l1_nd2nz(slot_355, view_720, 128, 128, 128, 128); // #5665
            const Tensor<uint8_t, Position::L1> slot_356 = l1_w1s.slot[0]; // #5666
            const GMTensor<uint8_t> view_721 = w_gate_s[((flat_e * 10240) + 3072)]; // #5667
            gm_to_l1_mx_scale_nd2nz(slot_356, view_721, 128, 8, 8); // #5668
            ev_w1_g_ready.set(); // #5669
            ev_l0b0_ready.wait(); // #5670
            ev_c2_valid.wait(); // #5671
            mmad_mx(l0c2, l0a_x0_c_2, l0b_g_2, 128, 128, 256, true); // #5672
            ev_c2_ready.set(); // #5673
            if (cmp_189) { // #5677
                ev_c3_valid.wait(); // #5674
                mmad_mx(l0c3, l0a_x1_c_2, l0b_g_2, 128, 128, 256, true); // #5675
                ev_c3_ready.set(); // #5676
            }
            ev_l0b0_valid.set(); // #5678
            ev_w1_u_ready.wait(); // #5679
            ev_l0b1_valid.wait(); // #5680
            const Tensor<uint8_t, Position::L1> slot_357 = l1_w1.slot[1]; // #5681
            const Tensor<fp4x2_e2m1_t, Position::L1> view_722 = l1_w1.slot[1].as<fp4x2_e2m1_t>(); // #5682
            const Tensor<uint8_t, Position::L1> slot_358 = l1_w1s.slot[1]; // #5683
            l1_to_l0_mx<false>(l0b_u_2, view_722, slot_358, 128, 256, 128, 256); // #5684
            ev_w1_u_valid.set(); // #5685
            ev_l0b1_ready.set(); // #5686
            ev_w1_u_valid.wait(); // #5687
            const Tensor<uint8_t, Position::L1> slot_359 = l1_w1.slot[1]; // #5688
            const GMTensor<uint8_t> view_723 = w_up_q[((flat_e * 163840) + 49152)]; // #5689
            gm_to_l1_nd2nz(slot_359, view_723, 128, 128, 128, 128); // #5690
            const Tensor<uint8_t, Position::L1> slot_360 = l1_w1s.slot[1]; // #5691
            const GMTensor<uint8_t> view_724 = w_up_s[((flat_e * 10240) + 3072)]; // #5692
            gm_to_l1_mx_scale_nd2nz(slot_360, view_724, 128, 8, 8); // #5693
            ev_w1_u_ready.set(); // #5694
            WAIT_VEC<PIPE_S>(1); // #5695
            ev_c2_ready.wait(); // #5696
            const Tensor<bfloat16_t, Position::UB> slot_361 = ub_cv_g.slot[0]; // #5697
            const Tensor<half, Position::UB> view_725 = ub_cv_g.slot[0].as<half>(); // #5698
            l0c_to_ub(view_725, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #5699
            ev_c2_valid.set(); // #5700
            if (cmp_189) { // #5706
                ev_c3_ready.wait(); // #5701
                const Tensor<bfloat16_t, Position::UB> slot_362 = ub_cv_g.slot[0]; // #5702
                const Tensor<half, Position::UB> view_726 = ub_cv_g.slot[0].as<half>(); // #5703
                l0c_to_ub(view_726, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #5704
                ev_c3_valid.set(); // #5705
            }
            ev_l0b1_ready.wait(); // #5707
            ev_c2_valid.wait(); // #5708
            mmad_mx(l0c2, l0a_x0_c_2, l0b_u_2, 128, 128, 256, true); // #5709
            ev_c2_ready.set(); // #5710
            if (cmp_189) { // #5714
                ev_c3_valid.wait(); // #5711
                mmad_mx(l0c3, l0a_x1_c_2, l0b_u_2, 128, 128, 256, true); // #5712
                ev_c3_ready.set(); // #5713
            }
            ev_l0b1_valid.set(); // #5715
            ev_c2_ready.wait(); // #5716
            const Tensor<bfloat16_t, Position::UB> slot_363 = ub_cv_u.slot[0]; // #5717
            const Tensor<half, Position::UB> view_727 = ub_cv_u.slot[0].as<half>(); // #5718
            l0c_to_ub(view_727, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #5719
            ev_c2_valid.set(); // #5720
            if (cmp_189) { // #5726
                ev_c3_ready.wait(); // #5721
                const Tensor<bfloat16_t, Position::UB> slot_364 = ub_cv_u.slot[0]; // #5722
                const Tensor<half, Position::UB> view_728 = ub_cv_u.slot[0].as<half>(); // #5723
                l0c_to_ub(view_728, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #5724
                ev_c3_valid.set(); // #5725
            }
            CUBE_READY<PIPE_FIX>(1); // #5727
            if (gmm2_active_b) { // #5853
                ev_hl1_ready.wait(); // #5728
                if (vm1_p_pos_b) { // #5806
                    const Tensor<uint8_t, Position::L1> slot_365 = sh_l1_a0.slot[1]; // #5729
                    const Tensor<uint8_t, Position::L1> slot_366 = sh_l1_as0.slot[1]; // #5730
                    const Tensor<uint8_t, Position::L1> slot_367 = sh_l1_a1.slot[1]; // #5731
                    const Tensor<uint8_t, Position::L1> slot_368 = sh_l1_as1.slot[1]; // #5732
                    const Tensor<uint8_t, Position::L0A> slot_369 = l0a_h.slot[0]; // #5733
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_5 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #5734
                    const Tensor<uint8_t, Position::L0A> slot_370 = l0a_h.slot[1]; // #5735
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_5 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #5736
                    const Tensor<uint8_t, Position::L0B> slot_371 = l0b_raw.slot[3]; // #5737
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b3_5 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #5738
                    ev_l0ah0_valid.wait(); // #5739
                    const Tensor<uint8_t, Position::L1> view_729 = sh_l1_a0.slot[1]; // #5740
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_730 = sh_l1_a0.slot[1].as<fp4x2_e2m1_t>(); // #5741
                    l1_to_l0_mx<false>(l0a0_5, view_730, slot_366, 128, 256, 128, 256); // #5742
                    ev_l0ah0_ready.set(); // #5743
                    ev_l0ah1_valid.wait(); // #5744
                    const Tensor<uint8_t, Position::L1> view_731 = sh_l1_a1.slot[1]; // #5745
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_732 = sh_l1_a1.slot[1].as<fp4x2_e2m1_t>(); // #5746
                    l1_to_l0_mx<false>(l0a1_5, view_732, slot_368, 128, 256, 128, 256); // #5747
                    ev_l0ah1_ready.set(); // #5748
                    ev_l0ah0_ready.wait(); // #5749
                    ev_l0b3_ready.wait(); // #5750
                    mmad_mx(l0c0, l0a0_5, l0b3_5, 128, 128, 256, false); // #5751
                    ev_l0ah0_valid.set(); // #5752
                    ev_l0ah1_ready.wait(); // #5753
                    mmad_mx(l0c1, l0a1_5, l0b3_5, 128, 128, 256, false); // #5754
                    ev_l0ah1_valid.set(); // #5755
                    ev_l0b3_valid.set(); // #5756
                } else {
                    const Tensor<uint8_t, Position::L1> slot_372 = sh_l1_a0.slot[1]; // #5757
                    const Tensor<uint8_t, Position::L1> slot_373 = sh_l1_as0.slot[1]; // #5758
                    const Tensor<uint8_t, Position::L1> slot_374 = l1_w2.slot[0]; // #5759
                    const Tensor<uint8_t, Position::L1> slot_375 = l1_w2s.slot[0]; // #5760
                    const Tensor<uint8_t, Position::L0A> slot_376 = l0a_h.slot[1]; // #5761
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_d_1 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #5762
                    const Tensor<uint8_t, Position::L0B> slot_377 = l0b_raw.slot[2]; // #5763
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d2_1 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #5764
                    const Tensor<uint8_t, Position::L0B> slot_378 = l0b_raw.slot[3]; // #5765
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d3_1 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #5766
                    ev_l0ah1_valid.wait(); // #5767
                    const Tensor<uint8_t, Position::L1> view_733 = sh_l1_a0.slot[1]; // #5768
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_734 = sh_l1_a0.slot[1].as<fp4x2_e2m1_t>(); // #5769
                    l1_to_l0_mx<false>(l0a_d_1, view_734, slot_373, 128, 256, 128, 256); // #5770
                    ev_l0ah1_ready.set(); // #5771
                    ev_w2_valid.wait(); // #5772
                    const GMTensor<uint8_t> view_735 = w_down_q[((flat_e_p_2 * 163840) + 128)]; // #5773
                    gm_to_l1_nd2nz(slot_374, view_735, 128, 128, 128, 640); // #5774
                    const GMTensor<uint8_t> view_736 = w_down_s[((flat_e_p_2 * 10240) + 8)]; // #5775
                    gm_to_l1_mx_scale_nd2nz(slot_375, view_736, 128, 8, 40); // #5776
                    ev_w2_ready.set(); // #5777
                    ev_w2_ready.wait(); // #5778
                    ev_l0b2_valid.wait(); // #5779
                    const Tensor<uint8_t, Position::L1> view_737 = l1_w2.slot[0]; // #5780
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_738 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #5781
                    l1_to_l0_mx<false>(l0b_d2_1, view_738, slot_375, 128, 256, 128, 256); // #5782
                    ev_w2_valid.set(); // #5783
                    ev_l0b2_ready.set(); // #5784
                    ev_w2_valid.wait(); // #5785
                    const GMTensor<uint8_t> view_739 = w_down_q[(((flat_e_p_2 * 163840) + 81920) + 128)]; // #5786
                    gm_to_l1_nd2nz(slot_374, view_739, 128, 128, 128, 640); // #5787
                    const GMTensor<uint8_t> view_740 = w_down_s[(((flat_e_p_2 * 10240) + 5120) + 8)]; // #5788
                    gm_to_l1_mx_scale_nd2nz(slot_375, view_740, 128, 8, 40); // #5789
                    ev_w2_ready.set(); // #5790
                    ev_l0ah1_ready.wait(); // #5791
                    ev_l0b2_ready.wait(); // #5792
                    mmad_mx(l0c0, l0a_d_1, l0b_d2_1, 128, 128, 256, false); // #5793
                    ev_l0b2_valid.set(); // #5794
                    ev_w2_ready.wait(); // #5795
                    ev_l0b3_valid.wait(); // #5796
                    const Tensor<uint8_t, Position::L1> view_741 = l1_w2.slot[0]; // #5797
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_742 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #5798
                    l1_to_l0_mx<false>(l0b_d3_1, view_742, slot_375, 128, 256, 128, 256); // #5799
                    ev_w2_valid.set(); // #5800
                    ev_l0b3_ready.set(); // #5801
                    ev_l0b3_ready.wait(); // #5802
                    mmad_mx(l0c1, l0a_d_1, l0b_d3_1, 128, 128, 256, false); // #5803
                    ev_l0ah1_valid.set(); // #5804
                    ev_l0b3_valid.set(); // #5805
                }
                const Tensor<uint8_t, Position::L1> slot_379 = l1_h_c4.slot[0]; // #5807
                const Tensor<uint8_t, Position::L1> slot_380 = l1_hs_c4.slot[0]; // #5808
                const Tensor<uint8_t, Position::L1> slot_381 = l1_h_c4.slot[1]; // #5809
                const Tensor<uint8_t, Position::L1> slot_382 = l1_hs_c4.slot[1]; // #5810
                if (vm0_p_2 < 128) { // #5811 #5815
                    set_constant_to_l1(slot_379, (uint8_t)((uint8_t)(0)), 512); // #5812
                    set_constant_to_l1(slot_380, (uint8_t)((uint8_t)(0)), 32); // #5813
                    PipeBarrier<PIPE_MTE2>(); // #5814
                }
                const int32_t add_388 = h_row_base_r_2 + 1024; // #5816
                const GMTensor<uint8_t> view_743 = h_ws[(add_388 * 128)]; // #5820
                gm_to_l1_nd2nz(slot_379, view_743, vm0_p_2, 128, 128, 128); // #5821
                const GMTensor<uint8_t> view_744 = h_scale_ws[(add_388 * 8)]; // #5826
                gm_to_l1_mx_scale_nd2nz(slot_380, view_744, vm0_p_2, 8, 8); // #5827
                if (vm1_p_pos_b) { // #5850
                    if (vm1_p_2 < 128) { // #5829 #5833
                        set_constant_to_l1(slot_381, (uint8_t)((uint8_t)(0)), 512); // #5830
                        set_constant_to_l1(slot_382, (uint8_t)((uint8_t)(0)), 32); // #5831
                        PipeBarrier<PIPE_MTE2>(); // #5832
                    }
                    const int32_t add_395 = add_388 + 128; // #5835
                    const GMTensor<uint8_t> view_745 = h_ws[(add_395 * 128)]; // #5840
                    gm_to_l1_nd2nz(slot_381, view_745, vm1_p_2, 128, 128, 128); // #5841
                    const GMTensor<uint8_t> view_746 = h_scale_ws[(add_395 * 8)]; // #5848
                    gm_to_l1_mx_scale_nd2nz(slot_382, view_746, vm1_p_2, 8, 8); // #5849
                }
                CUBE_READY<PIPE_MTE2>(2); // #5851
                ev_hl1_ready.set(); // #5852
            }
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x0_c_3 = l0a_x0.as<fp4x2_e2m1_t>(); // #5854
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x1_c_3 = l0a_x1.as<fp4x2_e2m1_t>(); // #5855
            const Tensor<uint8_t, Position::L0B> slot_383 = l0b_raw.slot[0]; // #5856
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_g_3 = l0b_raw.slot[0].as<fp4x2_e2m1_t>(); // #5857
            const Tensor<uint8_t, Position::L0B> slot_384 = l0b_raw.slot[1]; // #5858
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_u_3 = l0b_raw.slot[1].as<fp4x2_e2m1_t>(); // #5859
            ev_w1_g_ready.wait(); // #5861
            ev_l0b0_valid.wait(); // #5862
            const Tensor<uint8_t, Position::L1> slot_385 = l1_w1.slot[0]; // #5863
            const Tensor<fp4x2_e2m1_t, Position::L1> view_747 = l1_w1.slot[0].as<fp4x2_e2m1_t>(); // #5864
            const Tensor<uint8_t, Position::L1> slot_386 = l1_w1s.slot[0]; // #5865
            l1_to_l0_mx<false>(l0b_g_3, view_747, slot_386, 128, 256, 128, 256); // #5866
            ev_w1_g_valid.set(); // #5867
            ev_l0b0_ready.set(); // #5868
            ev_w1_g_valid.wait(); // #5869
            const Tensor<uint8_t, Position::L1> slot_387 = l1_w1.slot[0]; // #5870
            const GMTensor<uint8_t> view_748 = w_gate_q[((flat_e * 163840) + 65536)]; // #5871
            gm_to_l1_nd2nz(slot_387, view_748, 128, 128, 128, 128); // #5872
            const Tensor<uint8_t, Position::L1> slot_388 = l1_w1s.slot[0]; // #5873
            const GMTensor<uint8_t> view_749 = w_gate_s[((flat_e * 10240) + 4096)]; // #5874
            gm_to_l1_mx_scale_nd2nz(slot_388, view_749, 128, 8, 8); // #5875
            ev_w1_g_ready.set(); // #5876
            ev_l0b0_ready.wait(); // #5877
            ev_c2_valid.wait(); // #5878
            mmad_mx(l0c2, l0a_x0_c_3, l0b_g_3, 128, 128, 256, true); // #5879
            ev_c2_ready.set(); // #5880
            if (cmp_189) { // #5884
                ev_c3_valid.wait(); // #5881
                mmad_mx(l0c3, l0a_x1_c_3, l0b_g_3, 128, 128, 256, true); // #5882
                ev_c3_ready.set(); // #5883
            }
            ev_l0b0_valid.set(); // #5885
            ev_w1_u_ready.wait(); // #5886
            ev_l0b1_valid.wait(); // #5887
            const Tensor<uint8_t, Position::L1> slot_389 = l1_w1.slot[1]; // #5888
            const Tensor<fp4x2_e2m1_t, Position::L1> view_750 = l1_w1.slot[1].as<fp4x2_e2m1_t>(); // #5889
            const Tensor<uint8_t, Position::L1> slot_390 = l1_w1s.slot[1]; // #5890
            l1_to_l0_mx<false>(l0b_u_3, view_750, slot_390, 128, 256, 128, 256); // #5891
            ev_w1_u_valid.set(); // #5892
            ev_l0b1_ready.set(); // #5893
            ev_w1_u_valid.wait(); // #5894
            const Tensor<uint8_t, Position::L1> slot_391 = l1_w1.slot[1]; // #5895
            const GMTensor<uint8_t> view_751 = w_up_q[((flat_e * 163840) + 65536)]; // #5896
            gm_to_l1_nd2nz(slot_391, view_751, 128, 128, 128, 128); // #5897
            const Tensor<uint8_t, Position::L1> slot_392 = l1_w1s.slot[1]; // #5898
            const GMTensor<uint8_t> view_752 = w_up_s[((flat_e * 10240) + 4096)]; // #5899
            gm_to_l1_mx_scale_nd2nz(slot_392, view_752, 128, 8, 8); // #5900
            ev_w1_u_ready.set(); // #5901
            WAIT_VEC<PIPE_S>(1); // #5902
            ev_c2_ready.wait(); // #5903
            const Tensor<bfloat16_t, Position::UB> slot_393 = ub_cv_g.slot[1]; // #5904
            const Tensor<half, Position::UB> view_753 = ub_cv_g.slot[1].as<half>(); // #5905
            l0c_to_ub(view_753, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #5906
            ev_c2_valid.set(); // #5907
            if (cmp_189) { // #5913
                ev_c3_ready.wait(); // #5908
                const Tensor<bfloat16_t, Position::UB> slot_394 = ub_cv_g.slot[1]; // #5909
                const Tensor<half, Position::UB> view_754 = ub_cv_g.slot[1].as<half>(); // #5910
                l0c_to_ub(view_754, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #5911
                ev_c3_valid.set(); // #5912
            }
            ev_l0b1_ready.wait(); // #5914
            ev_c2_valid.wait(); // #5915
            mmad_mx(l0c2, l0a_x0_c_3, l0b_u_3, 128, 128, 256, true); // #5916
            ev_c2_ready.set(); // #5917
            if (cmp_189) { // #5921
                ev_c3_valid.wait(); // #5918
                mmad_mx(l0c3, l0a_x1_c_3, l0b_u_3, 128, 128, 256, true); // #5919
                ev_c3_ready.set(); // #5920
            }
            ev_l0b1_valid.set(); // #5922
            ev_c2_ready.wait(); // #5923
            const Tensor<bfloat16_t, Position::UB> slot_395 = ub_cv_u.slot[1]; // #5924
            const Tensor<half, Position::UB> view_755 = ub_cv_u.slot[1].as<half>(); // #5925
            l0c_to_ub(view_755, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #5926
            ev_c2_valid.set(); // #5927
            if (cmp_189) { // #5933
                ev_c3_ready.wait(); // #5928
                const Tensor<bfloat16_t, Position::UB> slot_396 = ub_cv_u.slot[1]; // #5929
                const Tensor<half, Position::UB> view_756 = ub_cv_u.slot[1].as<half>(); // #5930
                l0c_to_ub(view_756, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #5931
                ev_c3_valid.set(); // #5932
            }
            CUBE_READY<PIPE_FIX>(1); // #5934
            if (gmm2_active_b) { // #6035
                if (vm1_p_pos_b) { // #6034
                    const Tensor<uint8_t, Position::L1> slot_397 = sh_l1_w0.slot[0]; // #5935
                    const Tensor<uint8_t, Position::L1> slot_398 = sh_l1_ws0.slot[0]; // #5936
                    const Tensor<uint8_t, Position::L1> slot_399 = sh_l1_w1.slot[0]; // #5937
                    const Tensor<uint8_t, Position::L1> slot_400 = sh_l1_ws1.slot[0]; // #5938
                    const Tensor<uint8_t, Position::L1> slot_401 = l1_w2.slot[0]; // #5939
                    const Tensor<uint8_t, Position::L1> slot_402 = l1_w2s.slot[0]; // #5940
                    const Tensor<uint8_t, Position::L0A> slot_403 = l0a_h.slot[0]; // #5941
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_6 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #5942
                    const Tensor<uint8_t, Position::L0A> slot_404 = l0a_h.slot[1]; // #5943
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_6 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #5944
                    const Tensor<uint8_t, Position::L0B> slot_405 = l0b_raw.slot[2]; // #5945
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_5 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #5946
                    const Tensor<uint8_t, Position::L0B> slot_406 = l0b_raw.slot[3]; // #5947
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b3_6 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #5948
                    ev_w2_ready.wait(); // #5949
                    ev_l0b2_valid.wait(); // #5950
                    const Tensor<uint8_t, Position::L1> view_757 = l1_w2.slot[0]; // #5951
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_758 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #5952
                    l1_to_l0_mx<false>(l0b2_5, view_758, slot_402, 128, 512, 128, 256); // #5953
                    ev_l0b2_ready.set(); // #5954
                    ev_l0b3_valid.wait(); // #5955
                    const Tensor<uint8_t, Position::L1> view_759 = l1_w2.slot[0][16384]; // #5956
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_760 =
                        l1_w2.slot[0].as<fp4x2_e2m1_t>()[16384]; // #5957
                    l1_to_l0_mx<false>(l0b3_6, view_760, slot_402[128], 128, 512, 128, 256); // #5958
                    ev_w2_valid.set(); // #5959
                    ev_l0b3_ready.set(); // #5960
                    ev_w2_valid.wait(); // #5961
                    const GMTensor<uint8_t> view_761 = w_down_q[((flat_e_p_2 * 163840) + 512)]; // #5962
                    gm_to_l1_nd2nz(slot_401, view_761, 128, 128, 128, 640); // #5963
                    const GMTensor<uint8_t> view_762 = w_down_s[((flat_e_p_2 * 10240) + 32)]; // #5964
                    gm_to_l1_mx_scale_nd2nz(slot_402, view_762, 128, 8, 40); // #5965
                    ev_w2_ready.set(); // #5966
                    ev_l0ah0_valid.wait(); // #5967
                    const Tensor<uint8_t, Position::L1> view_763 = sh_l1_w0.slot[0]; // #5968
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_764 = sh_l1_w0.slot[0].as<fp4x2_e2m1_t>(); // #5969
                    l1_to_l0_mx<false>(l0a0_6, view_764, slot_398, 128, 256, 128, 256); // #5970
                    ev_l0ah0_ready.set(); // #5971
                    ev_l0ah1_valid.wait(); // #5972
                    const Tensor<uint8_t, Position::L1> view_765 = sh_l1_w1.slot[0]; // #5973
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_766 = sh_l1_w1.slot[0].as<fp4x2_e2m1_t>(); // #5974
                    l1_to_l0_mx<false>(l0a1_6, view_766, slot_400, 128, 256, 128, 256); // #5975
                    ev_l0ah1_ready.set(); // #5976
                    ev_l0ah0_ready.wait(); // #5977
                    ev_l0b2_ready.wait(); // #5978
                    mmad_mx(l0c0, l0a0_6, l0b2_5, 128, 128, 256, false); // #5979
                    ev_l0ah0_valid.set(); // #5980
                    ev_l0ah1_ready.wait(); // #5981
                    mmad_mx(l0c1, l0a1_6, l0b2_5, 128, 128, 256, false); // #5982
                    ev_l0ah1_valid.set(); // #5983
                    ev_l0b2_valid.set(); // #5984
                } else {
                    const Tensor<uint8_t, Position::L1> slot_407 = sh_l1_w0.slot[0]; // #5985
                    const Tensor<uint8_t, Position::L1> slot_408 = sh_l1_ws0.slot[0]; // #5986
                    const Tensor<uint8_t, Position::L1> slot_409 = l1_w2.slot[0]; // #5987
                    const Tensor<uint8_t, Position::L1> slot_410 = l1_w2s.slot[0]; // #5988
                    const Tensor<uint8_t, Position::L0A> slot_411 = l0a_h.slot[0]; // #5989
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_d_2 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #5990
                    const Tensor<uint8_t, Position::L0B> slot_412 = l0b_raw.slot[2]; // #5991
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d2_2 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #5992
                    const Tensor<uint8_t, Position::L0B> slot_413 = l0b_raw.slot[3]; // #5993
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d3_2 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #5994
                    ev_l0ah0_valid.wait(); // #5995
                    const Tensor<uint8_t, Position::L1> view_767 = sh_l1_w0.slot[0]; // #5996
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_768 = sh_l1_w0.slot[0].as<fp4x2_e2m1_t>(); // #5997
                    l1_to_l0_mx<false>(l0a_d_2, view_768, slot_408, 128, 256, 128, 256); // #5998
                    ev_l0ah0_ready.set(); // #5999
                    ev_w2_valid.wait(); // #6000
                    const GMTensor<uint8_t> view_769 = w_down_q[((flat_e_p_2 * 163840) + 256)]; // #6001
                    gm_to_l1_nd2nz(slot_409, view_769, 128, 128, 128, 640); // #6002
                    const GMTensor<uint8_t> view_770 = w_down_s[((flat_e_p_2 * 10240) + 16)]; // #6003
                    gm_to_l1_mx_scale_nd2nz(slot_410, view_770, 128, 8, 40); // #6004
                    ev_w2_ready.set(); // #6005
                    ev_w2_ready.wait(); // #6006
                    ev_l0b2_valid.wait(); // #6007
                    const Tensor<uint8_t, Position::L1> view_771 = l1_w2.slot[0]; // #6008
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_772 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #6009
                    l1_to_l0_mx<false>(l0b_d2_2, view_772, slot_410, 128, 256, 128, 256); // #6010
                    ev_w2_valid.set(); // #6011
                    ev_l0b2_ready.set(); // #6012
                    ev_w2_valid.wait(); // #6013
                    const GMTensor<uint8_t> view_773 = w_down_q[(((flat_e_p_2 * 163840) + 81920) + 256)]; // #6014
                    gm_to_l1_nd2nz(slot_409, view_773, 128, 128, 128, 640); // #6015
                    const GMTensor<uint8_t> view_774 = w_down_s[(((flat_e_p_2 * 10240) + 5120) + 16)]; // #6016
                    gm_to_l1_mx_scale_nd2nz(slot_410, view_774, 128, 8, 40); // #6017
                    ev_w2_ready.set(); // #6018
                    ev_l0ah0_ready.wait(); // #6019
                    ev_l0b2_ready.wait(); // #6020
                    mmad_mx(l0c0, l0a_d_2, l0b_d2_2, 128, 128, 256, false); // #6021
                    ev_l0b2_valid.set(); // #6022
                    ev_w2_ready.wait(); // #6023
                    ev_l0b3_valid.wait(); // #6024
                    const Tensor<uint8_t, Position::L1> view_775 = l1_w2.slot[0]; // #6025
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_776 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #6026
                    l1_to_l0_mx<false>(l0b_d3_2, view_776, slot_410, 128, 256, 128, 256); // #6027
                    ev_w2_valid.set(); // #6028
                    ev_l0b3_ready.set(); // #6029
                    ev_l0b3_ready.wait(); // #6030
                    mmad_mx(l0c1, l0a_d_2, l0b_d3_2, 128, 128, 256, false); // #6031
                    ev_l0ah0_valid.set(); // #6032
                    ev_l0b3_valid.set(); // #6033
                }
            }
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x0_c_4 = l0a_x0.as<fp4x2_e2m1_t>(); // #6036
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x1_c_4 = l0a_x1.as<fp4x2_e2m1_t>(); // #6037
            const Tensor<uint8_t, Position::L0B> slot_414 = l0b_raw.slot[0]; // #6038
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_g_4 = l0b_raw.slot[0].as<fp4x2_e2m1_t>(); // #6039
            const Tensor<uint8_t, Position::L0B> slot_415 = l0b_raw.slot[1]; // #6040
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_u_4 = l0b_raw.slot[1].as<fp4x2_e2m1_t>(); // #6041
            ev_w1_g_ready.wait(); // #6043
            ev_l0b0_valid.wait(); // #6044
            const Tensor<uint8_t, Position::L1> slot_416 = l1_w1.slot[0]; // #6045
            const Tensor<fp4x2_e2m1_t, Position::L1> view_777 = l1_w1.slot[0].as<fp4x2_e2m1_t>(); // #6046
            const Tensor<uint8_t, Position::L1> slot_417 = l1_w1s.slot[0]; // #6047
            l1_to_l0_mx<false>(l0b_g_4, view_777, slot_417, 128, 256, 128, 256); // #6048
            ev_w1_g_valid.set(); // #6049
            ev_l0b0_ready.set(); // #6050
            ev_w1_g_valid.wait(); // #6051
            const Tensor<uint8_t, Position::L1> slot_418 = l1_w1.slot[0]; // #6052
            const GMTensor<uint8_t> view_778 = w_gate_q[((flat_e * 163840) + 81920)]; // #6053
            gm_to_l1_nd2nz(slot_418, view_778, 128, 128, 128, 128); // #6054
            const Tensor<uint8_t, Position::L1> slot_419 = l1_w1s.slot[0]; // #6055
            const GMTensor<uint8_t> view_779 = w_gate_s[((flat_e * 10240) + 5120)]; // #6056
            gm_to_l1_mx_scale_nd2nz(slot_419, view_779, 128, 8, 8); // #6057
            ev_w1_g_ready.set(); // #6058
            ev_l0b0_ready.wait(); // #6059
            ev_c2_valid.wait(); // #6060
            mmad_mx(l0c2, l0a_x0_c_4, l0b_g_4, 128, 128, 256, true); // #6061
            ev_c2_ready.set(); // #6062
            if (cmp_189) { // #6066
                ev_c3_valid.wait(); // #6063
                mmad_mx(l0c3, l0a_x1_c_4, l0b_g_4, 128, 128, 256, true); // #6064
                ev_c3_ready.set(); // #6065
            }
            ev_l0b0_valid.set(); // #6067
            ev_w1_u_ready.wait(); // #6068
            ev_l0b1_valid.wait(); // #6069
            const Tensor<uint8_t, Position::L1> slot_420 = l1_w1.slot[1]; // #6070
            const Tensor<fp4x2_e2m1_t, Position::L1> view_780 = l1_w1.slot[1].as<fp4x2_e2m1_t>(); // #6071
            const Tensor<uint8_t, Position::L1> slot_421 = l1_w1s.slot[1]; // #6072
            l1_to_l0_mx<false>(l0b_u_4, view_780, slot_421, 128, 256, 128, 256); // #6073
            ev_w1_u_valid.set(); // #6074
            ev_l0b1_ready.set(); // #6075
            ev_w1_u_valid.wait(); // #6076
            const Tensor<uint8_t, Position::L1> slot_422 = l1_w1.slot[1]; // #6077
            const GMTensor<uint8_t> view_781 = w_up_q[((flat_e * 163840) + 81920)]; // #6078
            gm_to_l1_nd2nz(slot_422, view_781, 128, 128, 128, 128); // #6079
            const Tensor<uint8_t, Position::L1> slot_423 = l1_w1s.slot[1]; // #6080
            const GMTensor<uint8_t> view_782 = w_up_s[((flat_e * 10240) + 5120)]; // #6081
            gm_to_l1_mx_scale_nd2nz(slot_423, view_782, 128, 8, 8); // #6082
            ev_w1_u_ready.set(); // #6083
            WAIT_VEC<PIPE_S>(1); // #6084
            ev_c2_ready.wait(); // #6085
            const Tensor<bfloat16_t, Position::UB> slot_424 = ub_cv_g.slot[0]; // #6086
            const Tensor<half, Position::UB> view_783 = ub_cv_g.slot[0].as<half>(); // #6087
            l0c_to_ub(view_783, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #6088
            ev_c2_valid.set(); // #6089
            if (cmp_189) { // #6095
                ev_c3_ready.wait(); // #6090
                const Tensor<bfloat16_t, Position::UB> slot_425 = ub_cv_g.slot[0]; // #6091
                const Tensor<half, Position::UB> view_784 = ub_cv_g.slot[0].as<half>(); // #6092
                l0c_to_ub(view_784, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #6093
                ev_c3_valid.set(); // #6094
            }
            ev_l0b1_ready.wait(); // #6096
            ev_c2_valid.wait(); // #6097
            mmad_mx(l0c2, l0a_x0_c_4, l0b_u_4, 128, 128, 256, true); // #6098
            ev_c2_ready.set(); // #6099
            if (cmp_189) { // #6103
                ev_c3_valid.wait(); // #6100
                mmad_mx(l0c3, l0a_x1_c_4, l0b_u_4, 128, 128, 256, true); // #6101
                ev_c3_ready.set(); // #6102
            }
            ev_l0b1_valid.set(); // #6104
            ev_c2_ready.wait(); // #6105
            const Tensor<bfloat16_t, Position::UB> slot_426 = ub_cv_u.slot[0]; // #6106
            const Tensor<half, Position::UB> view_785 = ub_cv_u.slot[0].as<half>(); // #6107
            l0c_to_ub(view_785, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #6108
            ev_c2_valid.set(); // #6109
            if (cmp_189) { // #6115
                ev_c3_ready.wait(); // #6110
                const Tensor<bfloat16_t, Position::UB> slot_427 = ub_cv_u.slot[0]; // #6111
                const Tensor<half, Position::UB> view_786 = ub_cv_u.slot[0].as<half>(); // #6112
                l0c_to_ub(view_786, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #6113
                ev_c3_valid.set(); // #6114
            }
            CUBE_READY<PIPE_FIX>(1); // #6116
            if (gmm2_active_b) { // #6195
                if (vm1_p_pos_b) { // #6194
                    const Tensor<uint8_t, Position::L1> slot_428 = sh_l1_w0.slot[1]; // #6117
                    const Tensor<uint8_t, Position::L1> slot_429 = sh_l1_ws0.slot[1]; // #6118
                    const Tensor<uint8_t, Position::L1> slot_430 = sh_l1_w1.slot[1]; // #6119
                    const Tensor<uint8_t, Position::L1> slot_431 = sh_l1_ws1.slot[1]; // #6120
                    const Tensor<uint8_t, Position::L0A> slot_432 = l0a_h.slot[0]; // #6121
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_7 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #6122
                    const Tensor<uint8_t, Position::L0A> slot_433 = l0a_h.slot[1]; // #6123
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_7 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #6124
                    const Tensor<uint8_t, Position::L0B> slot_434 = l0b_raw.slot[3]; // #6125
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b3_7 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #6126
                    ev_l0ah0_valid.wait(); // #6127
                    const Tensor<uint8_t, Position::L1> view_787 = sh_l1_w0.slot[1]; // #6128
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_788 = sh_l1_w0.slot[1].as<fp4x2_e2m1_t>(); // #6129
                    l1_to_l0_mx<false>(l0a0_7, view_788, slot_429, 128, 256, 128, 256); // #6130
                    ev_l0ah0_ready.set(); // #6131
                    ev_l0ah1_valid.wait(); // #6132
                    const Tensor<uint8_t, Position::L1> view_789 = sh_l1_w1.slot[1]; // #6133
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_790 = sh_l1_w1.slot[1].as<fp4x2_e2m1_t>(); // #6134
                    l1_to_l0_mx<false>(l0a1_7, view_790, slot_431, 128, 256, 128, 256); // #6135
                    ev_l0ah1_ready.set(); // #6136
                    ev_l0ah0_ready.wait(); // #6137
                    ev_l0b3_ready.wait(); // #6138
                    mmad_mx(l0c0, l0a0_7, l0b3_7, 128, 128, 256, false); // #6139
                    ev_l0ah0_valid.set(); // #6140
                    ev_l0ah1_ready.wait(); // #6141
                    mmad_mx(l0c1, l0a1_7, l0b3_7, 128, 128, 256, false); // #6142
                    ev_l0ah1_valid.set(); // #6143
                    ev_l0b3_valid.set(); // #6144
                } else {
                    const Tensor<uint8_t, Position::L1> slot_435 = sh_l1_w0.slot[1]; // #6145
                    const Tensor<uint8_t, Position::L1> slot_436 = sh_l1_ws0.slot[1]; // #6146
                    const Tensor<uint8_t, Position::L1> slot_437 = l1_w2.slot[0]; // #6147
                    const Tensor<uint8_t, Position::L1> slot_438 = l1_w2s.slot[0]; // #6148
                    const Tensor<uint8_t, Position::L0A> slot_439 = l0a_h.slot[1]; // #6149
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_d_3 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #6150
                    const Tensor<uint8_t, Position::L0B> slot_440 = l0b_raw.slot[2]; // #6151
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d2_3 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #6152
                    const Tensor<uint8_t, Position::L0B> slot_441 = l0b_raw.slot[3]; // #6153
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d3_3 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #6154
                    ev_l0ah1_valid.wait(); // #6155
                    const Tensor<uint8_t, Position::L1> view_791 = sh_l1_w0.slot[1]; // #6156
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_792 = sh_l1_w0.slot[1].as<fp4x2_e2m1_t>(); // #6157
                    l1_to_l0_mx<false>(l0a_d_3, view_792, slot_436, 128, 256, 128, 256); // #6158
                    ev_l0ah1_ready.set(); // #6159
                    ev_w2_valid.wait(); // #6160
                    const GMTensor<uint8_t> view_793 = w_down_q[((flat_e_p_2 * 163840) + 384)]; // #6161
                    gm_to_l1_nd2nz(slot_437, view_793, 128, 128, 128, 640); // #6162
                    const GMTensor<uint8_t> view_794 = w_down_s[((flat_e_p_2 * 10240) + 24)]; // #6163
                    gm_to_l1_mx_scale_nd2nz(slot_438, view_794, 128, 8, 40); // #6164
                    ev_w2_ready.set(); // #6165
                    ev_w2_ready.wait(); // #6166
                    ev_l0b2_valid.wait(); // #6167
                    const Tensor<uint8_t, Position::L1> view_795 = l1_w2.slot[0]; // #6168
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_796 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #6169
                    l1_to_l0_mx<false>(l0b_d2_3, view_796, slot_438, 128, 256, 128, 256); // #6170
                    ev_w2_valid.set(); // #6171
                    ev_l0b2_ready.set(); // #6172
                    ev_w2_valid.wait(); // #6173
                    const GMTensor<uint8_t> view_797 = w_down_q[(((flat_e_p_2 * 163840) + 81920) + 384)]; // #6174
                    gm_to_l1_nd2nz(slot_437, view_797, 128, 128, 128, 640); // #6175
                    const GMTensor<uint8_t> view_798 = w_down_s[(((flat_e_p_2 * 10240) + 5120) + 24)]; // #6176
                    gm_to_l1_mx_scale_nd2nz(slot_438, view_798, 128, 8, 40); // #6177
                    ev_w2_ready.set(); // #6178
                    ev_l0ah1_ready.wait(); // #6179
                    ev_l0b2_ready.wait(); // #6180
                    mmad_mx(l0c0, l0a_d_3, l0b_d2_3, 128, 128, 256, false); // #6181
                    ev_l0b2_valid.set(); // #6182
                    ev_w2_ready.wait(); // #6183
                    ev_l0b3_valid.wait(); // #6184
                    const Tensor<uint8_t, Position::L1> view_799 = l1_w2.slot[0]; // #6185
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_800 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #6186
                    l1_to_l0_mx<false>(l0b_d3_3, view_800, slot_438, 128, 256, 128, 256); // #6187
                    ev_w2_valid.set(); // #6188
                    ev_l0b3_ready.set(); // #6189
                    ev_l0b3_ready.wait(); // #6190
                    mmad_mx(l0c1, l0a_d_3, l0b_d3_3, 128, 128, 256, false); // #6191
                    ev_l0ah1_valid.set(); // #6192
                    ev_l0b3_valid.set(); // #6193
                }
            }
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x0_c_5 = l0a_x0.as<fp4x2_e2m1_t>(); // #6196
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x1_c_5 = l0a_x1.as<fp4x2_e2m1_t>(); // #6197
            const Tensor<uint8_t, Position::L0B> slot_442 = l0b_raw.slot[0]; // #6198
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_g_5 = l0b_raw.slot[0].as<fp4x2_e2m1_t>(); // #6199
            const Tensor<uint8_t, Position::L0B> slot_443 = l0b_raw.slot[1]; // #6200
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_u_5 = l0b_raw.slot[1].as<fp4x2_e2m1_t>(); // #6201
            ev_w1_g_ready.wait(); // #6203
            ev_l0b0_valid.wait(); // #6204
            const Tensor<uint8_t, Position::L1> slot_444 = l1_w1.slot[0]; // #6205
            const Tensor<fp4x2_e2m1_t, Position::L1> view_801 = l1_w1.slot[0].as<fp4x2_e2m1_t>(); // #6206
            const Tensor<uint8_t, Position::L1> slot_445 = l1_w1s.slot[0]; // #6207
            l1_to_l0_mx<false>(l0b_g_5, view_801, slot_445, 128, 256, 128, 256); // #6208
            ev_w1_g_valid.set(); // #6209
            ev_l0b0_ready.set(); // #6210
            ev_w1_g_valid.wait(); // #6211
            const Tensor<uint8_t, Position::L1> slot_446 = l1_w1.slot[0]; // #6212
            const GMTensor<uint8_t> view_802 = w_gate_q[((flat_e * 163840) + 98304)]; // #6213
            gm_to_l1_nd2nz(slot_446, view_802, 128, 128, 128, 128); // #6214
            const Tensor<uint8_t, Position::L1> slot_447 = l1_w1s.slot[0]; // #6215
            const GMTensor<uint8_t> view_803 = w_gate_s[((flat_e * 10240) + 6144)]; // #6216
            gm_to_l1_mx_scale_nd2nz(slot_447, view_803, 128, 8, 8); // #6217
            ev_w1_g_ready.set(); // #6218
            ev_l0b0_ready.wait(); // #6219
            ev_c2_valid.wait(); // #6220
            mmad_mx(l0c2, l0a_x0_c_5, l0b_g_5, 128, 128, 256, true); // #6221
            ev_c2_ready.set(); // #6222
            if (cmp_189) { // #6226
                ev_c3_valid.wait(); // #6223
                mmad_mx(l0c3, l0a_x1_c_5, l0b_g_5, 128, 128, 256, true); // #6224
                ev_c3_ready.set(); // #6225
            }
            ev_l0b0_valid.set(); // #6227
            ev_w1_u_ready.wait(); // #6228
            ev_l0b1_valid.wait(); // #6229
            const Tensor<uint8_t, Position::L1> slot_448 = l1_w1.slot[1]; // #6230
            const Tensor<fp4x2_e2m1_t, Position::L1> view_804 = l1_w1.slot[1].as<fp4x2_e2m1_t>(); // #6231
            const Tensor<uint8_t, Position::L1> slot_449 = l1_w1s.slot[1]; // #6232
            l1_to_l0_mx<false>(l0b_u_5, view_804, slot_449, 128, 256, 128, 256); // #6233
            ev_w1_u_valid.set(); // #6234
            ev_l0b1_ready.set(); // #6235
            ev_w1_u_valid.wait(); // #6236
            const Tensor<uint8_t, Position::L1> slot_450 = l1_w1.slot[1]; // #6237
            const GMTensor<uint8_t> view_805 = w_up_q[((flat_e * 163840) + 98304)]; // #6238
            gm_to_l1_nd2nz(slot_450, view_805, 128, 128, 128, 128); // #6239
            const Tensor<uint8_t, Position::L1> slot_451 = l1_w1s.slot[1]; // #6240
            const GMTensor<uint8_t> view_806 = w_up_s[((flat_e * 10240) + 6144)]; // #6241
            gm_to_l1_mx_scale_nd2nz(slot_451, view_806, 128, 8, 8); // #6242
            ev_w1_u_ready.set(); // #6243
            WAIT_VEC<PIPE_S>(1); // #6244
            ev_c2_ready.wait(); // #6245
            const Tensor<bfloat16_t, Position::UB> slot_452 = ub_cv_g.slot[1]; // #6246
            const Tensor<half, Position::UB> view_807 = ub_cv_g.slot[1].as<half>(); // #6247
            l0c_to_ub(view_807, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #6248
            ev_c2_valid.set(); // #6249
            if (cmp_189) { // #6255
                ev_c3_ready.wait(); // #6250
                const Tensor<bfloat16_t, Position::UB> slot_453 = ub_cv_g.slot[1]; // #6251
                const Tensor<half, Position::UB> view_808 = ub_cv_g.slot[1].as<half>(); // #6252
                l0c_to_ub(view_808, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #6253
                ev_c3_valid.set(); // #6254
            }
            ev_l0b1_ready.wait(); // #6256
            ev_c2_valid.wait(); // #6257
            mmad_mx(l0c2, l0a_x0_c_5, l0b_u_5, 128, 128, 256, true); // #6258
            ev_c2_ready.set(); // #6259
            if (cmp_189) { // #6263
                ev_c3_valid.wait(); // #6260
                mmad_mx(l0c3, l0a_x1_c_5, l0b_u_5, 128, 128, 256, true); // #6261
                ev_c3_ready.set(); // #6262
            }
            ev_l0b1_valid.set(); // #6264
            ev_c2_ready.wait(); // #6265
            const Tensor<bfloat16_t, Position::UB> slot_454 = ub_cv_u.slot[1]; // #6266
            const Tensor<half, Position::UB> view_809 = ub_cv_u.slot[1].as<half>(); // #6267
            l0c_to_ub(view_809, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #6268
            ev_c2_valid.set(); // #6269
            if (cmp_189) { // #6275
                ev_c3_ready.wait(); // #6270
                const Tensor<bfloat16_t, Position::UB> slot_455 = ub_cv_u.slot[1]; // #6271
                const Tensor<half, Position::UB> view_810 = ub_cv_u.slot[1].as<half>(); // #6272
                l0c_to_ub(view_810, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #6273
                ev_c3_valid.set(); // #6274
            }
            CUBE_READY<PIPE_FIX>(1); // #6276
            if (gmm2_active_b) { // #6399
                ev_hl1_ready.wait(); // #6277
                if (vm1_p_pos_b) { // #6398
                    const Tensor<uint8_t, Position::L1> slot_456 = l1_h_c4.slot[0]; // #6278
                    const Tensor<uint8_t, Position::L1> slot_457 = l1_hs_c4.slot[0]; // #6279
                    const Tensor<uint8_t, Position::L1> slot_458 = l1_h_c4.slot[1]; // #6280
                    const Tensor<uint8_t, Position::L1> slot_459 = l1_hs_c4.slot[1]; // #6281
                    const Tensor<uint8_t, Position::L1> slot_460 = l1_w2.slot[0]; // #6282
                    const Tensor<uint8_t, Position::L1> slot_461 = l1_w2s.slot[0]; // #6283
                    const Tensor<uint8_t, Position::L0A> slot_462 = l0a_h.slot[0]; // #6284
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_8 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #6285
                    const Tensor<uint8_t, Position::L0A> slot_463 = l0a_h.slot[1]; // #6286
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_8 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #6287
                    const Tensor<uint8_t, Position::L0B> slot_464 = l0b_raw.slot[2]; // #6288
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_6 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #6289
                    ev_w2_ready.wait(); // #6290
                    ev_l0b2_valid.wait(); // #6291
                    const Tensor<uint8_t, Position::L1> view_811 = l1_w2.slot[0]; // #6292
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_812 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #6293
                    l1_to_l0_mx<false>(l0b2_6, view_812, slot_461, 128, 256, 128, 256); // #6294
                    ev_w2_valid.set(); // #6295
                    ev_l0b2_ready.set(); // #6296
                    ev_w2_valid.wait(); // #6297
                    const GMTensor<uint8_t> view_813 = w_down_q[((flat_e_p_2 * 163840) + 81920)]; // #6298
                    gm_to_l1_nd2nz(slot_460, view_813, 128, 256, 128, 640); // #6299
                    const GMTensor<uint8_t> view_814 = w_down_s[((flat_e_p_2 * 10240) + 5120)]; // #6300
                    gm_to_l1_mx_scale_nd2nz(slot_461, view_814, 128, 16, 40); // #6301
                    ev_w2_ready.set(); // #6302
                    ev_l0ah0_valid.wait(); // #6303
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_815 = l1_h_c4.slot[0].as<fp4x2_e2m1_t>(); // #6304
                    l1_to_l0_mx<false>(l0a0_8, view_815, slot_457, 128, 256, 128, 256); // #6305
                    ev_l0ah0_ready.set(); // #6306
                    ev_l0ah1_valid.wait(); // #6307
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_816 = l1_h_c4.slot[1].as<fp4x2_e2m1_t>(); // #6308
                    l1_to_l0_mx<false>(l0a1_8, view_816, slot_459, 128, 256, 128, 256); // #6309
                    ev_l0ah1_ready.set(); // #6310
                    ev_l0ah0_ready.wait(); // #6311
                    ev_l0b2_ready.wait(); // #6312
                    mmad_mx(l0c0, l0a0_8, l0b2_6, 128, 128, 256, false); // #6313
                    ev_l0ah0_valid.set(); // #6314
                    ev_l0ah1_ready.wait(); // #6315
                    mmad_mx(l0c1, l0a1_8, l0b2_6, 128, 128, 256, false); // #6316
                    ev_l0ah1_valid.set(); // #6317
                    ev_l0b2_valid.set(); // #6318
                    ev_c0_ready.set(); // #6319
                    ev_c1_ready.set(); // #6320
                    ev_c0_ready.wait(); // #6321
                    const GMTensor<bfloat16_t> view_817 = sorted_output[(m0_p_2 * 256)]; // #6324
                    l0c_to_gm_nz2nd(view_817, l0c0, vm0_p_2, 128, 256, 128, false, 0.0f, 0, false, false, 4); // #6325
                    ev_c0_valid.set(); // #6326
                    ev_c1_ready.wait(); // #6327
                    const GMTensor<bfloat16_t> view_818 = sorted_output[((m0_p_2 + 128) * 256)]; // #6328 #6332
                    l0c_to_gm_nz2nd(
                        view_818, l0c1, vm1_p_2, 128, 256, 128, false, 0.0f, 0, false, false, 4, 0, false); // #6333
                    ev_c1_valid.set(); // #6334
                } else {
                    const Tensor<uint8_t, Position::L1> slot_465 = l1_h_c4.slot[0]; // #6335
                    const Tensor<uint8_t, Position::L1> slot_466 = l1_hs_c4.slot[0]; // #6336
                    const Tensor<uint8_t, Position::L1> slot_467 = l1_w2.slot[0]; // #6337
                    const Tensor<uint8_t, Position::L1> slot_468 = l1_w2s.slot[0]; // #6338
                    const Tensor<uint8_t, Position::L0A> slot_469 = l0a_h.slot[0]; // #6339
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_d_4 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #6340
                    const Tensor<uint8_t, Position::L0B> slot_470 = l0b_raw.slot[2]; // #6341
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d2_4 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #6342
                    const Tensor<uint8_t, Position::L0B> slot_471 = l0b_raw.slot[3]; // #6343
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d3_4 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #6344
                    ev_l0ah0_valid.wait(); // #6345
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_819 = l1_h_c4.slot[0].as<fp4x2_e2m1_t>(); // #6346
                    l1_to_l0_mx<false>(l0a_d_4, view_819, slot_466, 128, 256, 128, 256); // #6347
                    ev_hl1_valid.set(); // #6348
                    ev_l0ah0_ready.set(); // #6349
                    ev_w2_valid.wait(); // #6350
                    const GMTensor<uint8_t> view_820 = w_down_q[((flat_e_p_2 * 163840) + 512)]; // #6351
                    gm_to_l1_nd2nz(slot_467, view_820, 128, 128, 128, 640); // #6352
                    const GMTensor<uint8_t> view_821 = w_down_s[((flat_e_p_2 * 10240) + 32)]; // #6353
                    gm_to_l1_mx_scale_nd2nz(slot_468, view_821, 128, 8, 40); // #6354
                    ev_w2_ready.set(); // #6355
                    ev_w2_ready.wait(); // #6356
                    ev_l0b2_valid.wait(); // #6357
                    const Tensor<uint8_t, Position::L1> view_822 = l1_w2.slot[0]; // #6358
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_823 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #6359
                    l1_to_l0_mx<false>(l0b_d2_4, view_823, slot_468, 128, 256, 128, 256); // #6360
                    ev_w2_valid.set(); // #6361
                    ev_l0b2_ready.set(); // #6362
                    ev_w2_valid.wait(); // #6363
                    const GMTensor<uint8_t> view_824 = w_down_q[(((flat_e_p_2 * 163840) + 81920) + 512)]; // #6364
                    gm_to_l1_nd2nz(slot_467, view_824, 128, 128, 128, 640); // #6365
                    const GMTensor<uint8_t> view_825 = w_down_s[(((flat_e_p_2 * 10240) + 5120) + 32)]; // #6366
                    gm_to_l1_mx_scale_nd2nz(slot_468, view_825, 128, 8, 40); // #6367
                    ev_w2_ready.set(); // #6368
                    ev_l0ah0_ready.wait(); // #6369
                    ev_l0b2_ready.wait(); // #6370
                    mmad_mx(l0c0, l0a_d_4, l0b_d2_4, 128, 128, 256, false); // #6371
                    ev_l0b2_valid.set(); // #6372
                    ev_w2_ready.wait(); // #6373
                    ev_l0b3_valid.wait(); // #6374
                    const Tensor<uint8_t, Position::L1> view_826 = l1_w2.slot[0]; // #6375
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_827 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #6376
                    l1_to_l0_mx<false>(l0b_d3_4, view_827, slot_468, 128, 256, 128, 256); // #6377
                    ev_w2_valid.set(); // #6378
                    ev_l0b3_ready.set(); // #6379
                    ev_l0b3_ready.wait(); // #6380
                    mmad_mx(l0c1, l0a_d_4, l0b_d3_4, 128, 128, 256, false); // #6381
                    ev_l0ah0_valid.set(); // #6382
                    ev_l0b3_valid.set(); // #6383
                    ev_c0_ready.set(); // #6384
                    ev_c1_ready.set(); // #6385
                    ev_c0_ready.wait(); // #6386
                    const GMTensor<bfloat16_t> view_828 = sorted_output[(m0_p_2 * 256)]; // #6389
                    l0c_to_gm_nz2nd(view_828, l0c0, vm0_p_2, 128, 256, 128, false, 0.0f, 0, false, false, 4); // #6390
                    ev_c0_valid.set(); // #6391
                    ev_c1_ready.wait(); // #6392
                    const GMTensor<bfloat16_t> view_829 = sorted_output[((m0_p_2 * 256) + 128)]; // #6395
                    l0c_to_gm_nz2nd(
                        view_829, l0c1, vm0_p_2, 128, 256, 128, false, 0.0f, 0, false, false, 4, 0, false); // #6396
                    ev_c1_valid.set(); // #6397
                }
            }
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x0_c_6 = l0a_x0.as<fp4x2_e2m1_t>(); // #6400
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x1_c_6 = l0a_x1.as<fp4x2_e2m1_t>(); // #6401
            const Tensor<uint8_t, Position::L0B> slot_472 = l0b_raw.slot[0]; // #6402
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_g_6 = l0b_raw.slot[0].as<fp4x2_e2m1_t>(); // #6403
            const Tensor<uint8_t, Position::L0B> slot_473 = l0b_raw.slot[1]; // #6404
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_u_6 = l0b_raw.slot[1].as<fp4x2_e2m1_t>(); // #6405
            ev_w1_g_ready.wait(); // #6407
            ev_l0b0_valid.wait(); // #6408
            const Tensor<uint8_t, Position::L1> slot_474 = l1_w1.slot[0]; // #6409
            const Tensor<fp4x2_e2m1_t, Position::L1> view_830 = l1_w1.slot[0].as<fp4x2_e2m1_t>(); // #6410
            const Tensor<uint8_t, Position::L1> slot_475 = l1_w1s.slot[0]; // #6411
            l1_to_l0_mx<false>(l0b_g_6, view_830, slot_475, 128, 256, 128, 256); // #6412
            ev_w1_g_valid.set(); // #6413
            ev_l0b0_ready.set(); // #6414
            ev_w1_g_valid.wait(); // #6415
            const Tensor<uint8_t, Position::L1> slot_476 = l1_w1.slot[0]; // #6416
            const GMTensor<uint8_t> view_831 = w_gate_q[((flat_e * 163840) + 114688)]; // #6417
            gm_to_l1_nd2nz(slot_476, view_831, 128, 128, 128, 128); // #6418
            const Tensor<uint8_t, Position::L1> slot_477 = l1_w1s.slot[0]; // #6419
            const GMTensor<uint8_t> view_832 = w_gate_s[((flat_e * 10240) + 7168)]; // #6420
            gm_to_l1_mx_scale_nd2nz(slot_477, view_832, 128, 8, 8); // #6421
            ev_w1_g_ready.set(); // #6422
            ev_l0b0_ready.wait(); // #6423
            ev_c2_valid.wait(); // #6424
            mmad_mx(l0c2, l0a_x0_c_6, l0b_g_6, 128, 128, 256, true); // #6425
            ev_c2_ready.set(); // #6426
            if (cmp_189) { // #6430
                ev_c3_valid.wait(); // #6427
                mmad_mx(l0c3, l0a_x1_c_6, l0b_g_6, 128, 128, 256, true); // #6428
                ev_c3_ready.set(); // #6429
            }
            ev_l0b0_valid.set(); // #6431
            ev_w1_u_ready.wait(); // #6432
            ev_l0b1_valid.wait(); // #6433
            const Tensor<uint8_t, Position::L1> slot_478 = l1_w1.slot[1]; // #6434
            const Tensor<fp4x2_e2m1_t, Position::L1> view_833 = l1_w1.slot[1].as<fp4x2_e2m1_t>(); // #6435
            const Tensor<uint8_t, Position::L1> slot_479 = l1_w1s.slot[1]; // #6436
            l1_to_l0_mx<false>(l0b_u_6, view_833, slot_479, 128, 256, 128, 256); // #6437
            ev_w1_u_valid.set(); // #6438
            ev_l0b1_ready.set(); // #6439
            ev_w1_u_valid.wait(); // #6440
            const Tensor<uint8_t, Position::L1> slot_480 = l1_w1.slot[1]; // #6441
            const GMTensor<uint8_t> view_834 = w_up_q[((flat_e * 163840) + 114688)]; // #6442
            gm_to_l1_nd2nz(slot_480, view_834, 128, 128, 128, 128); // #6443
            const Tensor<uint8_t, Position::L1> slot_481 = l1_w1s.slot[1]; // #6444
            const GMTensor<uint8_t> view_835 = w_up_s[((flat_e * 10240) + 7168)]; // #6445
            gm_to_l1_mx_scale_nd2nz(slot_481, view_835, 128, 8, 8); // #6446
            ev_w1_u_ready.set(); // #6447
            WAIT_VEC<PIPE_S>(1); // #6448
            ev_c2_ready.wait(); // #6449
            const Tensor<bfloat16_t, Position::UB> slot_482 = ub_cv_g.slot[0]; // #6450
            const Tensor<half, Position::UB> view_836 = ub_cv_g.slot[0].as<half>(); // #6451
            l0c_to_ub(view_836, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #6452
            ev_c2_valid.set(); // #6453
            if (cmp_189) { // #6459
                ev_c3_ready.wait(); // #6454
                const Tensor<bfloat16_t, Position::UB> slot_483 = ub_cv_g.slot[0]; // #6455
                const Tensor<half, Position::UB> view_837 = ub_cv_g.slot[0].as<half>(); // #6456
                l0c_to_ub(view_837, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #6457
                ev_c3_valid.set(); // #6458
            }
            ev_l0b1_ready.wait(); // #6460
            ev_c2_valid.wait(); // #6461
            mmad_mx(l0c2, l0a_x0_c_6, l0b_u_6, 128, 128, 256, true); // #6462
            ev_c2_ready.set(); // #6463
            if (cmp_189) { // #6467
                ev_c3_valid.wait(); // #6464
                mmad_mx(l0c3, l0a_x1_c_6, l0b_u_6, 128, 128, 256, true); // #6465
                ev_c3_ready.set(); // #6466
            }
            ev_l0b1_valid.set(); // #6468
            ev_c2_ready.wait(); // #6469
            const Tensor<bfloat16_t, Position::UB> slot_484 = ub_cv_u.slot[0]; // #6470
            const Tensor<half, Position::UB> view_838 = ub_cv_u.slot[0].as<half>(); // #6471
            l0c_to_ub(view_838, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #6472
            ev_c2_valid.set(); // #6473
            if (cmp_189) { // #6479
                ev_c3_ready.wait(); // #6474
                const Tensor<bfloat16_t, Position::UB> slot_485 = ub_cv_u.slot[0]; // #6475
                const Tensor<half, Position::UB> view_839 = ub_cv_u.slot[0].as<half>(); // #6476
                l0c_to_ub(view_839, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #6477
                ev_c3_valid.set(); // #6478
            }
            CUBE_READY<PIPE_FIX>(1); // #6480
            if (gmm2_active_b) { // #6534
                if (vm1_p_pos_b) { // #6533
                    ev_c0_valid.wait(); // #6481
                    ev_c1_valid.wait(); // #6482
                    const Tensor<uint8_t, Position::L1> slot_486 = sh_l1_a0.slot[0]; // #6483
                    const Tensor<uint8_t, Position::L1> slot_487 = sh_l1_as0.slot[0]; // #6484
                    const Tensor<uint8_t, Position::L1> slot_488 = sh_l1_a1.slot[0]; // #6485
                    const Tensor<uint8_t, Position::L1> slot_489 = sh_l1_as1.slot[0]; // #6486
                    const Tensor<uint8_t, Position::L1> slot_490 = l1_w2.slot[0]; // #6487
                    const Tensor<uint8_t, Position::L1> slot_491 = l1_w2s.slot[0]; // #6488
                    const Tensor<uint8_t, Position::L0A> slot_492 = l0a_h.slot[0]; // #6489
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_9 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #6490
                    const Tensor<uint8_t, Position::L0A> slot_493 = l0a_h.slot[1]; // #6491
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_9 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #6492
                    const Tensor<uint8_t, Position::L0B> slot_494 = l0b_raw.slot[2]; // #6493
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_7 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #6494
                    const Tensor<uint8_t, Position::L0B> slot_495 = l0b_raw.slot[3]; // #6495
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b3_8 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #6496
                    ev_w2_ready.wait(); // #6497
                    ev_l0b2_valid.wait(); // #6498
                    const Tensor<uint8_t, Position::L1> view_840 = l1_w2.slot[0]; // #6499
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_841 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #6500
                    l1_to_l0_mx<false>(l0b2_7, view_841, slot_491, 128, 512, 128, 256); // #6501
                    ev_l0b2_ready.set(); // #6502
                    ev_l0b3_valid.wait(); // #6503
                    const Tensor<uint8_t, Position::L1> view_842 = l1_w2.slot[0][16384]; // #6504
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_843 =
                        l1_w2.slot[0].as<fp4x2_e2m1_t>()[16384]; // #6505
                    l1_to_l0_mx<false>(l0b3_8, view_843, slot_491[128], 128, 512, 128, 256); // #6506
                    ev_w2_valid.set(); // #6507
                    ev_l0b3_ready.set(); // #6508
                    ev_w2_valid.wait(); // #6509
                    const GMTensor<uint8_t> view_844 = w_down_q[(((flat_e_p_2 * 163840) + 81920) + 256)]; // #6510
                    gm_to_l1_nd2nz(slot_490, view_844, 128, 256, 128, 640); // #6511
                    const GMTensor<uint8_t> view_845 = w_down_s[(((flat_e_p_2 * 10240) + 5120) + 16)]; // #6512
                    gm_to_l1_mx_scale_nd2nz(slot_491, view_845, 128, 16, 40); // #6513
                    ev_w2_ready.set(); // #6514
                    ev_l0ah0_valid.wait(); // #6515
                    const Tensor<uint8_t, Position::L1> view_846 = sh_l1_a0.slot[0]; // #6516
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_847 = sh_l1_a0.slot[0].as<fp4x2_e2m1_t>(); // #6517
                    l1_to_l0_mx<false>(l0a0_9, view_847, slot_487, 128, 256, 128, 256); // #6518
                    ev_l0ah0_ready.set(); // #6519
                    ev_l0ah1_valid.wait(); // #6520
                    const Tensor<uint8_t, Position::L1> view_848 = sh_l1_a1.slot[0]; // #6521
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_849 = sh_l1_a1.slot[0].as<fp4x2_e2m1_t>(); // #6522
                    l1_to_l0_mx<false>(l0a1_9, view_849, slot_489, 128, 256, 128, 256); // #6523
                    ev_l0ah1_ready.set(); // #6524
                    ev_l0ah0_ready.wait(); // #6525
                    ev_l0b2_ready.wait(); // #6526
                    mmad_mx(l0c0, l0a0_9, l0b2_7, 128, 128, 256, true); // #6527
                    ev_l0ah0_valid.set(); // #6528
                    ev_l0ah1_ready.wait(); // #6529
                    mmad_mx(l0c1, l0a1_9, l0b2_7, 128, 128, 256, true); // #6530
                    ev_l0ah1_valid.set(); // #6531
                    ev_l0b2_valid.set(); // #6532
                }
            }
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x0_c_7 = l0a_x0.as<fp4x2_e2m1_t>(); // #6535
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x1_c_7 = l0a_x1.as<fp4x2_e2m1_t>(); // #6536
            const Tensor<uint8_t, Position::L0B> slot_496 = l0b_raw.slot[0]; // #6537
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_g_7 = l0b_raw.slot[0].as<fp4x2_e2m1_t>(); // #6538
            const Tensor<uint8_t, Position::L0B> slot_497 = l0b_raw.slot[1]; // #6539
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_u_7 = l0b_raw.slot[1].as<fp4x2_e2m1_t>(); // #6540
            ev_w1_g_ready.wait(); // #6542
            ev_l0b0_valid.wait(); // #6543
            const Tensor<uint8_t, Position::L1> slot_498 = l1_w1.slot[0]; // #6544
            const Tensor<fp4x2_e2m1_t, Position::L1> view_850 = l1_w1.slot[0].as<fp4x2_e2m1_t>(); // #6545
            const Tensor<uint8_t, Position::L1> slot_499 = l1_w1s.slot[0]; // #6546
            l1_to_l0_mx<false>(l0b_g_7, view_850, slot_499, 128, 256, 128, 256); // #6547
            ev_w1_g_valid.set(); // #6548
            ev_l0b0_ready.set(); // #6549
            ev_w1_g_valid.wait(); // #6550
            const Tensor<uint8_t, Position::L1> slot_500 = l1_w1.slot[0]; // #6551
            const GMTensor<uint8_t> view_851 = w_gate_q[((flat_e * 163840) + 131072)]; // #6552
            gm_to_l1_nd2nz(slot_500, view_851, 128, 128, 128, 128); // #6553
            const Tensor<uint8_t, Position::L1> slot_501 = l1_w1s.slot[0]; // #6554
            const GMTensor<uint8_t> view_852 = w_gate_s[((flat_e * 10240) + 8192)]; // #6555
            gm_to_l1_mx_scale_nd2nz(slot_501, view_852, 128, 8, 8); // #6556
            ev_w1_g_ready.set(); // #6557
            ev_l0b0_ready.wait(); // #6558
            ev_c2_valid.wait(); // #6559
            mmad_mx(l0c2, l0a_x0_c_7, l0b_g_7, 128, 128, 256, true); // #6560
            ev_c2_ready.set(); // #6561
            if (cmp_189) { // #6565
                ev_c3_valid.wait(); // #6562
                mmad_mx(l0c3, l0a_x1_c_7, l0b_g_7, 128, 128, 256, true); // #6563
                ev_c3_ready.set(); // #6564
            }
            ev_l0b0_valid.set(); // #6566
            ev_w1_u_ready.wait(); // #6567
            ev_l0b1_valid.wait(); // #6568
            const Tensor<uint8_t, Position::L1> slot_502 = l1_w1.slot[1]; // #6569
            const Tensor<fp4x2_e2m1_t, Position::L1> view_853 = l1_w1.slot[1].as<fp4x2_e2m1_t>(); // #6570
            const Tensor<uint8_t, Position::L1> slot_503 = l1_w1s.slot[1]; // #6571
            l1_to_l0_mx<false>(l0b_u_7, view_853, slot_503, 128, 256, 128, 256); // #6572
            ev_w1_u_valid.set(); // #6573
            ev_l0b1_ready.set(); // #6574
            ev_w1_u_valid.wait(); // #6575
            const Tensor<uint8_t, Position::L1> slot_504 = l1_w1.slot[1]; // #6576
            const GMTensor<uint8_t> view_854 = w_up_q[((flat_e * 163840) + 131072)]; // #6577
            gm_to_l1_nd2nz(slot_504, view_854, 128, 128, 128, 128); // #6578
            const Tensor<uint8_t, Position::L1> slot_505 = l1_w1s.slot[1]; // #6579
            const GMTensor<uint8_t> view_855 = w_up_s[((flat_e * 10240) + 8192)]; // #6580
            gm_to_l1_mx_scale_nd2nz(slot_505, view_855, 128, 8, 8); // #6581
            ev_w1_u_ready.set(); // #6582
            WAIT_VEC<PIPE_S>(1); // #6583
            ev_c2_ready.wait(); // #6584
            const Tensor<bfloat16_t, Position::UB> slot_506 = ub_cv_g.slot[1]; // #6585
            const Tensor<half, Position::UB> view_856 = ub_cv_g.slot[1].as<half>(); // #6586
            l0c_to_ub(view_856, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #6587
            ev_c2_valid.set(); // #6588
            if (cmp_189) { // #6594
                ev_c3_ready.wait(); // #6589
                const Tensor<bfloat16_t, Position::UB> slot_507 = ub_cv_g.slot[1]; // #6590
                const Tensor<half, Position::UB> view_857 = ub_cv_g.slot[1].as<half>(); // #6591
                l0c_to_ub(view_857, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #6592
                ev_c3_valid.set(); // #6593
            }
            ev_l0b1_ready.wait(); // #6595
            ev_c2_valid.wait(); // #6596
            mmad_mx(l0c2, l0a_x0_c_7, l0b_u_7, 128, 128, 256, true); // #6597
            ev_c2_ready.set(); // #6598
            if (cmp_189) { // #6602
                ev_c3_valid.wait(); // #6599
                mmad_mx(l0c3, l0a_x1_c_7, l0b_u_7, 128, 128, 256, true); // #6600
                ev_c3_ready.set(); // #6601
            }
            ev_l0b1_valid.set(); // #6603
            ev_c2_ready.wait(); // #6604
            const Tensor<bfloat16_t, Position::UB> slot_508 = ub_cv_u.slot[1]; // #6605
            const Tensor<half, Position::UB> view_858 = ub_cv_u.slot[1].as<half>(); // #6606
            l0c_to_ub(view_858, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #6607
            ev_c2_valid.set(); // #6608
            if (cmp_189) { // #6614
                ev_c3_ready.wait(); // #6609
                const Tensor<bfloat16_t, Position::UB> slot_509 = ub_cv_u.slot[1]; // #6610
                const Tensor<half, Position::UB> view_859 = ub_cv_u.slot[1].as<half>(); // #6611
                l0c_to_ub(view_859, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #6612
                ev_c3_valid.set(); // #6613
            }
            CUBE_READY<PIPE_FIX>(1); // #6615
            if (gmm2_active_b) { // #6645
                if (vm1_p_pos_b) { // #6644
                    const Tensor<uint8_t, Position::L1> slot_510 = sh_l1_a0.slot[1]; // #6616
                    const Tensor<uint8_t, Position::L1> slot_511 = sh_l1_as0.slot[1]; // #6617
                    const Tensor<uint8_t, Position::L1> slot_512 = sh_l1_a1.slot[1]; // #6618
                    const Tensor<uint8_t, Position::L1> slot_513 = sh_l1_as1.slot[1]; // #6619
                    const Tensor<uint8_t, Position::L0A> slot_514 = l0a_h.slot[0]; // #6620
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_10 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #6621
                    const Tensor<uint8_t, Position::L0A> slot_515 = l0a_h.slot[1]; // #6622
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_10 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #6623
                    const Tensor<uint8_t, Position::L0B> slot_516 = l0b_raw.slot[3]; // #6624
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b3_9 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #6625
                    ev_l0ah0_valid.wait(); // #6626
                    const Tensor<uint8_t, Position::L1> view_860 = sh_l1_a0.slot[1]; // #6627
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_861 = sh_l1_a0.slot[1].as<fp4x2_e2m1_t>(); // #6628
                    l1_to_l0_mx<false>(l0a0_10, view_861, slot_511, 128, 256, 128, 256); // #6629
                    ev_l0ah0_ready.set(); // #6630
                    ev_l0ah1_valid.wait(); // #6631
                    const Tensor<uint8_t, Position::L1> view_862 = sh_l1_a1.slot[1]; // #6632
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_863 = sh_l1_a1.slot[1].as<fp4x2_e2m1_t>(); // #6633
                    l1_to_l0_mx<false>(l0a1_10, view_863, slot_513, 128, 256, 128, 256); // #6634
                    ev_l0ah1_ready.set(); // #6635
                    ev_l0ah0_ready.wait(); // #6636
                    ev_l0b3_ready.wait(); // #6637
                    mmad_mx(l0c0, l0a0_10, l0b3_9, 128, 128, 256, false); // #6638
                    ev_l0ah0_valid.set(); // #6639
                    ev_l0ah1_ready.wait(); // #6640
                    mmad_mx(l0c1, l0a1_10, l0b3_9, 128, 128, 256, false); // #6641
                    ev_l0ah1_valid.set(); // #6642
                    ev_l0b3_valid.set(); // #6643
                }
            }
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x0_c_8 = l0a_x0.as<fp4x2_e2m1_t>(); // #6646
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x1_c_8 = l0a_x1.as<fp4x2_e2m1_t>(); // #6647
            const Tensor<uint8_t, Position::L0B> slot_517 = l0b_raw.slot[0]; // #6648
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_g_8 = l0b_raw.slot[0].as<fp4x2_e2m1_t>(); // #6649
            const Tensor<uint8_t, Position::L0B> slot_518 = l0b_raw.slot[1]; // #6650
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_u_8 = l0b_raw.slot[1].as<fp4x2_e2m1_t>(); // #6651
            ev_w1_g_ready.wait(); // #6653
            ev_l0b0_valid.wait(); // #6654
            const Tensor<uint8_t, Position::L1> slot_519 = l1_w1.slot[0]; // #6655
            const Tensor<fp4x2_e2m1_t, Position::L1> view_864 = l1_w1.slot[0].as<fp4x2_e2m1_t>(); // #6656
            const Tensor<uint8_t, Position::L1> slot_520 = l1_w1s.slot[0]; // #6657
            l1_to_l0_mx<false>(l0b_g_8, view_864, slot_520, 128, 256, 128, 256); // #6658
            ev_w1_g_valid.set(); // #6659
            ev_l0b0_ready.set(); // #6660
            ev_w1_g_valid.wait(); // #6661
            const Tensor<uint8_t, Position::L1> slot_521 = l1_w1.slot[0]; // #6662
            const GMTensor<uint8_t> view_865 = w_gate_q[((flat_e * 163840) + 147456)]; // #6663
            gm_to_l1_nd2nz(slot_521, view_865, 128, 128, 128, 128); // #6664
            const Tensor<uint8_t, Position::L1> slot_522 = l1_w1s.slot[0]; // #6665
            const GMTensor<uint8_t> view_866 = w_gate_s[((flat_e * 10240) + 9216)]; // #6666
            gm_to_l1_mx_scale_nd2nz(slot_522, view_866, 128, 8, 8); // #6667
            ev_w1_g_ready.set(); // #6668
            ev_l0b0_ready.wait(); // #6669
            ev_c2_valid.wait(); // #6670
            mmad_mx(l0c2, l0a_x0_c_8, l0b_g_8, 128, 128, 256, true); // #6671
            ev_c2_ready.set(); // #6672
            if (cmp_189) { // #6676
                ev_c3_valid.wait(); // #6673
                mmad_mx(l0c3, l0a_x1_c_8, l0b_g_8, 128, 128, 256, true); // #6674
                ev_c3_ready.set(); // #6675
            }
            ev_l0b0_valid.set(); // #6677
            ev_w1_u_ready.wait(); // #6678
            ev_l0b1_valid.wait(); // #6679
            const Tensor<uint8_t, Position::L1> slot_523 = l1_w1.slot[1]; // #6680
            const Tensor<fp4x2_e2m1_t, Position::L1> view_867 = l1_w1.slot[1].as<fp4x2_e2m1_t>(); // #6681
            const Tensor<uint8_t, Position::L1> slot_524 = l1_w1s.slot[1]; // #6682
            l1_to_l0_mx<false>(l0b_u_8, view_867, slot_524, 128, 256, 128, 256); // #6683
            ev_w1_u_valid.set(); // #6684
            ev_l0b1_ready.set(); // #6685
            ev_w1_u_valid.wait(); // #6686
            const Tensor<uint8_t, Position::L1> slot_525 = l1_w1.slot[1]; // #6687
            const GMTensor<uint8_t> view_868 = w_up_q[((flat_e * 163840) + 147456)]; // #6688
            gm_to_l1_nd2nz(slot_525, view_868, 128, 128, 128, 128); // #6689
            const Tensor<uint8_t, Position::L1> slot_526 = l1_w1s.slot[1]; // #6690
            const GMTensor<uint8_t> view_869 = w_up_s[((flat_e * 10240) + 9216)]; // #6691
            gm_to_l1_mx_scale_nd2nz(slot_526, view_869, 128, 8, 8); // #6692
            ev_w1_u_ready.set(); // #6693
            WAIT_VEC<PIPE_S>(1); // #6694
            ev_c2_ready.wait(); // #6695
            const Tensor<bfloat16_t, Position::UB> slot_527 = ub_cv_g.slot[0]; // #6696
            const Tensor<half, Position::UB> view_870 = ub_cv_g.slot[0].as<half>(); // #6697
            l0c_to_ub(view_870, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #6698
            ev_c2_valid.set(); // #6699
            if (cmp_189) { // #6705
                ev_c3_ready.wait(); // #6700
                const Tensor<bfloat16_t, Position::UB> slot_528 = ub_cv_g.slot[0]; // #6701
                const Tensor<half, Position::UB> view_871 = ub_cv_g.slot[0].as<half>(); // #6702
                l0c_to_ub(view_871, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #6703
                ev_c3_valid.set(); // #6704
            }
            ev_l0b1_ready.wait(); // #6706
            ev_c2_valid.wait(); // #6707
            mmad_mx(l0c2, l0a_x0_c_8, l0b_u_8, 128, 128, 256, true); // #6708
            ev_c2_ready.set(); // #6709
            if (cmp_189) { // #6713
                ev_c3_valid.wait(); // #6710
                mmad_mx(l0c3, l0a_x1_c_8, l0b_u_8, 128, 128, 256, true); // #6711
                ev_c3_ready.set(); // #6712
            }
            ev_l0b1_valid.set(); // #6714
            ev_c2_ready.wait(); // #6715
            const Tensor<bfloat16_t, Position::UB> slot_529 = ub_cv_u.slot[0]; // #6716
            const Tensor<half, Position::UB> view_872 = ub_cv_u.slot[0].as<half>(); // #6717
            l0c_to_ub(view_872, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #6718
            ev_c2_valid.set(); // #6719
            if (cmp_189) { // #6725
                ev_c3_ready.wait(); // #6720
                const Tensor<bfloat16_t, Position::UB> slot_530 = ub_cv_u.slot[0]; // #6721
                const Tensor<half, Position::UB> view_873 = ub_cv_u.slot[0].as<half>(); // #6722
                l0c_to_ub(view_873, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #6723
                ev_c3_valid.set(); // #6724
            }
            CUBE_READY<PIPE_FIX>(1); // #6726
            if (gmm2_active_b) { // #6778
                if (vm1_p_pos_b) { // #6777
                    const Tensor<uint8_t, Position::L1> slot_531 = sh_l1_w0.slot[0]; // #6727
                    const Tensor<uint8_t, Position::L1> slot_532 = sh_l1_ws0.slot[0]; // #6728
                    const Tensor<uint8_t, Position::L1> slot_533 = sh_l1_w1.slot[0]; // #6729
                    const Tensor<uint8_t, Position::L1> slot_534 = sh_l1_ws1.slot[0]; // #6730
                    const Tensor<uint8_t, Position::L1> slot_535 = l1_w2.slot[0]; // #6731
                    const Tensor<uint8_t, Position::L1> slot_536 = l1_w2s.slot[0]; // #6732
                    const Tensor<uint8_t, Position::L0A> slot_537 = l0a_h.slot[0]; // #6733
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_11 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #6734
                    const Tensor<uint8_t, Position::L0A> slot_538 = l0a_h.slot[1]; // #6735
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_11 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #6736
                    const Tensor<uint8_t, Position::L0B> slot_539 = l0b_raw.slot[2]; // #6737
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_8 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #6738
                    const Tensor<uint8_t, Position::L0B> slot_540 = l0b_raw.slot[3]; // #6739
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b3_10 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #6740
                    ev_w2_ready.wait(); // #6741
                    ev_l0b2_valid.wait(); // #6742
                    const Tensor<uint8_t, Position::L1> view_874 = l1_w2.slot[0]; // #6743
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_875 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #6744
                    l1_to_l0_mx<false>(l0b2_8, view_875, slot_536, 128, 512, 128, 256); // #6745
                    ev_l0b2_ready.set(); // #6746
                    ev_l0b3_valid.wait(); // #6747
                    const Tensor<uint8_t, Position::L1> view_876 = l1_w2.slot[0][16384]; // #6748
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_877 =
                        l1_w2.slot[0].as<fp4x2_e2m1_t>()[16384]; // #6749
                    l1_to_l0_mx<false>(l0b3_10, view_877, slot_536[128], 128, 512, 128, 256); // #6750
                    ev_w2_valid.set(); // #6751
                    ev_l0b3_ready.set(); // #6752
                    ev_w2_valid.wait(); // #6753
                    const GMTensor<uint8_t> view_878 = w_down_q[(((flat_e_p_2 * 163840) + 81920) + 512)]; // #6754
                    gm_to_l1_nd2nz(slot_535, view_878, 128, 128, 128, 640); // #6755
                    const GMTensor<uint8_t> view_879 = w_down_s[(((flat_e_p_2 * 10240) + 5120) + 32)]; // #6756
                    gm_to_l1_mx_scale_nd2nz(slot_536, view_879, 128, 8, 40); // #6757
                    ev_w2_ready.set(); // #6758
                    ev_l0ah0_valid.wait(); // #6759
                    const Tensor<uint8_t, Position::L1> view_880 = sh_l1_w0.slot[0]; // #6760
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_881 = sh_l1_w0.slot[0].as<fp4x2_e2m1_t>(); // #6761
                    l1_to_l0_mx<false>(l0a0_11, view_881, slot_532, 128, 256, 128, 256); // #6762
                    ev_l0ah0_ready.set(); // #6763
                    ev_l0ah1_valid.wait(); // #6764
                    const Tensor<uint8_t, Position::L1> view_882 = sh_l1_w1.slot[0]; // #6765
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_883 = sh_l1_w1.slot[0].as<fp4x2_e2m1_t>(); // #6766
                    l1_to_l0_mx<false>(l0a1_11, view_883, slot_534, 128, 256, 128, 256); // #6767
                    ev_l0ah1_ready.set(); // #6768
                    ev_l0ah0_ready.wait(); // #6769
                    ev_l0b2_ready.wait(); // #6770
                    mmad_mx(l0c0, l0a0_11, l0b2_8, 128, 128, 256, false); // #6771
                    ev_l0ah0_valid.set(); // #6772
                    ev_l0ah1_ready.wait(); // #6773
                    mmad_mx(l0c1, l0a1_11, l0b2_8, 128, 128, 256, false); // #6774
                    ev_l0ah1_valid.set(); // #6775
                    ev_l0b2_valid.set(); // #6776
                }
            }
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x0_c_9 = l0a_x0.as<fp4x2_e2m1_t>(); // #6779
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_x1_c_9 = l0a_x1.as<fp4x2_e2m1_t>(); // #6780
            const Tensor<uint8_t, Position::L0B> slot_541 = l0b_raw.slot[0]; // #6781
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_g_9 = l0b_raw.slot[0].as<fp4x2_e2m1_t>(); // #6782
            const Tensor<uint8_t, Position::L0B> slot_542 = l0b_raw.slot[1]; // #6783
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_u_9 = l0b_raw.slot[1].as<fp4x2_e2m1_t>(); // #6784
            ev_w1_g_ready.wait(); // #6786
            ev_l0b0_valid.wait(); // #6787
            const Tensor<uint8_t, Position::L1> slot_543 = l1_w1.slot[0]; // #6788
            const Tensor<fp4x2_e2m1_t, Position::L1> view_884 = l1_w1.slot[0].as<fp4x2_e2m1_t>(); // #6789
            const Tensor<uint8_t, Position::L1> slot_544 = l1_w1s.slot[0]; // #6790
            l1_to_l0_mx<false>(l0b_g_9, view_884, slot_544, 128, 256, 128, 256); // #6791
            ev_w1_g_valid.set(); // #6792
            ev_l0b0_ready.set(); // #6793
            ev_l0b0_ready.wait(); // #6794
            ev_c2_valid.wait(); // #6795
            mmad_mx(l0c2, l0a_x0_c_9, l0b_g_9, 128, 128, 256, true); // #6796
            ev_c2_ready.set(); // #6797
            if (cmp_189) { // #6801
                ev_c3_valid.wait(); // #6798
                mmad_mx(l0c3, l0a_x1_c_9, l0b_g_9, 128, 128, 256, true); // #6799
                ev_c3_ready.set(); // #6800
            }
            ev_l0b0_valid.set(); // #6802
            ev_w1_u_ready.wait(); // #6803
            ev_l0b1_valid.wait(); // #6804
            const Tensor<uint8_t, Position::L1> slot_545 = l1_w1.slot[1]; // #6805
            const Tensor<fp4x2_e2m1_t, Position::L1> view_885 = l1_w1.slot[1].as<fp4x2_e2m1_t>(); // #6806
            const Tensor<uint8_t, Position::L1> slot_546 = l1_w1s.slot[1]; // #6807
            l1_to_l0_mx<false>(l0b_u_9, view_885, slot_546, 128, 256, 128, 256); // #6808
            ev_w1_u_valid.set(); // #6809
            ev_l0b1_ready.set(); // #6810
            WAIT_VEC<PIPE_S>(1); // #6811
            ev_c2_ready.wait(); // #6812
            const Tensor<bfloat16_t, Position::UB> slot_547 = ub_cv_g.slot[1]; // #6813
            const Tensor<half, Position::UB> view_886 = ub_cv_g.slot[1].as<half>(); // #6814
            l0c_to_ub(view_886, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #6815
            ev_c2_valid.set(); // #6816
            if (cmp_189) { // #6822
                ev_c3_ready.wait(); // #6817
                const Tensor<bfloat16_t, Position::UB> slot_548 = ub_cv_g.slot[1]; // #6818
                const Tensor<half, Position::UB> view_887 = ub_cv_g.slot[1].as<half>(); // #6819
                l0c_to_ub(view_887, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #6820
                ev_c3_valid.set(); // #6821
            }
            ev_l0b1_ready.wait(); // #6823
            ev_c2_valid.wait(); // #6824
            mmad_mx(l0c2, l0a_x0_c_9, l0b_u_9, 128, 128, 256, true); // #6825
            ev_c2_ready.set(); // #6826
            if (cmp_189) { // #6830
                ev_c3_valid.wait(); // #6827
                mmad_mx(l0c3, l0a_x1_c_9, l0b_u_9, 128, 128, 256, true); // #6828
                ev_c3_ready.set(); // #6829
            }
            ev_l0b1_valid.set(); // #6831
            ev_c2_ready.wait(); // #6832
            const Tensor<bfloat16_t, Position::UB> slot_549 = ub_cv_u.slot[1]; // #6833
            const Tensor<half, Position::UB> view_888 = ub_cv_u.slot[1].as<half>(); // #6834
            l0c_to_ub(view_888, l0c2, vm0, 128, 128, 128, 0, (bool)(0), false, 0.0f, 0, false, false); // #6835
            ev_c2_valid.set(); // #6836
            if (cmp_189) { // #6842
                ev_c3_ready.wait(); // #6837
                const Tensor<bfloat16_t, Position::UB> slot_550 = ub_cv_u.slot[1]; // #6838
                const Tensor<half, Position::UB> view_889 = ub_cv_u.slot[1].as<half>(); // #6839
                l0c_to_ub(view_889, l0c3, vm1, 128, 128, 128, 0, (bool)(1), false, 0.0f, 0, false, false); // #6840
                ev_c3_valid.set(); // #6841
            }
            CUBE_READY<PIPE_FIX>(1); // #6843
            if (gmm2_active_b) { // #6925
                if (vm1_p_pos_b) { // #6924
                    const Tensor<uint8_t, Position::L1> slot_551 = sh_l1_w0.slot[1]; // #6844
                    const Tensor<uint8_t, Position::L1> slot_552 = sh_l1_ws0.slot[1]; // #6845
                    const Tensor<uint8_t, Position::L1> slot_553 = sh_l1_w1.slot[1]; // #6846
                    const Tensor<uint8_t, Position::L1> slot_554 = sh_l1_ws1.slot[1]; // #6847
                    const Tensor<uint8_t, Position::L0A> slot_555 = l0a_h.slot[0]; // #6848
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_12 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #6849
                    const Tensor<uint8_t, Position::L0A> slot_556 = l0a_h.slot[1]; // #6850
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_12 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #6851
                    const Tensor<uint8_t, Position::L0B> slot_557 = l0b_raw.slot[3]; // #6852
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b3_11 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #6853
                    ev_l0ah0_valid.wait(); // #6854
                    const Tensor<uint8_t, Position::L1> view_890 = sh_l1_w0.slot[1]; // #6855
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_891 = sh_l1_w0.slot[1].as<fp4x2_e2m1_t>(); // #6856
                    l1_to_l0_mx<false>(l0a0_12, view_891, slot_552, 128, 256, 128, 256); // #6857
                    ev_l0ah0_ready.set(); // #6858
                    ev_l0ah1_valid.wait(); // #6859
                    const Tensor<uint8_t, Position::L1> view_892 = sh_l1_w1.slot[1]; // #6860
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_893 = sh_l1_w1.slot[1].as<fp4x2_e2m1_t>(); // #6861
                    l1_to_l0_mx<false>(l0a1_12, view_893, slot_554, 128, 256, 128, 256); // #6862
                    ev_l0ah1_ready.set(); // #6863
                    ev_l0ah0_ready.wait(); // #6864
                    ev_l0b3_ready.wait(); // #6865
                    mmad_mx(l0c0, l0a0_12, l0b3_11, 128, 128, 256, false); // #6866
                    ev_l0ah0_valid.set(); // #6867
                    ev_l0ah1_ready.wait(); // #6868
                    mmad_mx(l0c1, l0a1_12, l0b3_11, 128, 128, 256, false); // #6869
                    ev_l0ah1_valid.set(); // #6870
                    ev_l0b3_valid.set(); // #6871
                    const Tensor<uint8_t, Position::L1> slot_558 = l1_h_c4.slot[0]; // #6872
                    const Tensor<uint8_t, Position::L1> slot_559 = l1_hs_c4.slot[0]; // #6873
                    const Tensor<uint8_t, Position::L1> slot_560 = l1_h_c4.slot[1]; // #6874
                    const Tensor<uint8_t, Position::L1> slot_561 = l1_hs_c4.slot[1]; // #6875
                    const Tensor<uint8_t, Position::L1> slot_562 = l1_w2.slot[0]; // #6876
                    const Tensor<uint8_t, Position::L1> slot_563 = l1_w2s.slot[0]; // #6877
                    const Tensor<uint8_t, Position::L0A> slot_564 = l0a_h.slot[0]; // #6878
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_13 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #6879
                    const Tensor<uint8_t, Position::L0A> slot_565 = l0a_h.slot[1]; // #6880
                    const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_13 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #6881
                    const Tensor<uint8_t, Position::L0B> slot_566 = l0b_raw.slot[2]; // #6882
                    const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_9 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #6883
                    ev_w2_ready.wait(); // #6884
                    ev_l0b2_valid.wait(); // #6885
                    const Tensor<uint8_t, Position::L1> view_894 = l1_w2.slot[0]; // #6886
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_895 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #6887
                    l1_to_l0_mx<false>(l0b2_9, view_895, slot_563, 128, 256, 128, 256); // #6888
                    ev_w2_valid.set(); // #6889
                    ev_l0b2_ready.set(); // #6890
                    ev_l0ah0_valid.wait(); // #6891
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_896 = l1_h_c4.slot[0].as<fp4x2_e2m1_t>(); // #6892
                    l1_to_l0_mx<false>(l0a0_13, view_896, slot_559, 128, 256, 128, 256); // #6893
                    ev_l0ah0_ready.set(); // #6894
                    ev_l0ah1_valid.wait(); // #6895
                    const Tensor<fp4x2_e2m1_t, Position::L1> view_897 = l1_h_c4.slot[1].as<fp4x2_e2m1_t>(); // #6896
                    l1_to_l0_mx<false>(l0a1_13, view_897, slot_561, 128, 256, 128, 256); // #6897
                    ev_hl1_valid.set(); // #6898
                    ev_l0ah1_ready.set(); // #6899
                    ev_l0ah0_ready.wait(); // #6900
                    ev_l0b2_ready.wait(); // #6901
                    mmad_mx(l0c0, l0a0_13, l0b2_9, 128, 128, 256, false); // #6902
                    ev_l0ah0_valid.set(); // #6903
                    ev_l0ah1_ready.wait(); // #6904
                    mmad_mx(l0c1, l0a1_13, l0b2_9, 128, 128, 256, false); // #6905
                    ev_l0ah1_valid.set(); // #6906
                    ev_l0b2_valid.set(); // #6907
                    ev_c0_ready.set(); // #6908
                    ev_c1_ready.set(); // #6909
                    ev_c0_ready.wait(); // #6910
                    const GMTensor<bfloat16_t> view_898 = sorted_output[((m0_p_2 * 256) + 128)]; // #6913
                    l0c_to_gm_nz2nd(view_898, l0c0, vm0_p_2, 128, 256, 128, false, 0.0f, 0, false, false, 4); // #6914
                    ev_c0_valid.set(); // #6915
                    ev_c1_ready.wait(); // #6916
                    const GMTensor<bfloat16_t> view_899 = sorted_output[(((m0_p_2 + 128) * 256) + 128)]; // #6917 #6921
                    l0c_to_gm_nz2nd(
                        view_899, l0c1, vm1_p_2, 128, 256, 128, false, 0.0f, 0, false, false, 4, 0, false); // #6922
                    ev_c1_valid.set(); // #6923
                }
            }
            ev_l0ax_valid.set(); // #6926
            if (gmm2_active_b) { // #6928
                CUBE_READY<PIPE_FIX>(3); // #6927
            }
            if (s0_active_b) { // #6961
                const int32_t tid_g = gid + ((tile_i + 1) * G); // #6940 #6941 #6942
                const int32_t m0_g_1 = tile_sched.load((tid_g * 4) + 2); // #6944 #6945 #6946
                const int32_t vm_g = tile_sched.load((tid_g * 4) + 3); // #6948 #6949 #6950
            }
            const bool cmp_201 = tile_i >= 2; // #6963
            int32_t max_marked_head_2_state = 0; // #15691
            if (cmp_201) { // #6985
                const int32_t tid_prev = gid + ((tile_i - 2) * G); // #6964 #6965 #6966
                const int32_t h_prev = tile_sched.load((tid_prev * 4) + 1); // #6968 #6969 #6970
                max_marked_head_2_state = Max(max_marked_head_carry, h_prev); // #6971 #15692
            } else {
                max_marked_head_2_state = max_marked_head_carry; // #15693
            }
            const int32_t max_marked_head_2 = (int32_t)(max_marked_head_2_state); // #15694
            int32_t comp_slot_3_state = comp_slot_carry; // #15838
            int32_t load_slot_4_state = load_slot_carry; // #15840
            for (int32_t k2 = 0; k2 < 5; k2 += 1) { // #16137
                const int32_t comp_slot_carry_1 = (int32_t)(comp_slot_3_state); // #15849
                const int32_t load_slot_carry_1 = (int32_t)(load_slot_4_state); // #15851
                const int32_t load_slot_1 = load_slot_carry_1 + 1; // #8360
                const int32_t comp_slot = comp_slot_carry_1 + 1; // #8536
                const bool cmp_229 = k2 == 1; // #8537
                int32_t comp_slot_2_state = 0; // #16118
                int32_t load_slot_3_state = 0; // #16119
                if (cmp_229) { // #8546
                    const int32_t load_slot_2 = load_slot_1 + 1; // #8542
                    comp_slot_2_state = comp_slot + 1; // #8543 #16120
                    load_slot_3_state = load_slot_2; // #16121
                } else {
                    comp_slot_2_state = comp_slot; // #16122
                    load_slot_3_state = load_slot_1; // #16123
                }
                const int32_t comp_slot_2 = (int32_t)(comp_slot_2_state); // #16124
                const int32_t load_slot_3 = (int32_t)(load_slot_3_state); // #16125
                comp_slot_3_state = comp_slot_2; // #16126
                load_slot_4_state = load_slot_3; // #16128
            }
            const int32_t comp_slot_3 = (int32_t)(comp_slot_3_state); // #16138
            const int32_t load_slot_4 = (int32_t)(load_slot_4_state); // #16140
            comp_slot_4_state = comp_slot_3; // #16149
            load_slot_5_state = load_slot_4; // #16152
            max_marked_head_3_state = max_marked_head_2; // #16153
        }
        const int32_t tid_l = gid + ((n_my_tiles - 1) * G); // #8587 #8588 #8589
        const int32_t flat_e_l = tile_sched.load(tid_l * 4); // #8591 #8592
        const int32_t m0_l = tile_sched.load((tid_l * 4) + 2); // #8594 #8595 #8596
        const int32_t vm_l = tile_sched.load((tid_l * 4) + 3); // #8598 #8599 #8600
        const int32_t vm0_l = Min(128, vm_l); // #8601
        const int32_t vm1_l = Max(0, vm_l - 128); // #8602 #8603
        const int32_t h_row_base_l = ((gid * 2) + ((n_my_tiles - 1) & 1)) * 1280; // #8604 #8605 #8606 #8607 #8608
        WAIT_VEC<PIPE_S>(2); // #8610
        ev_hl1_valid.wait(); // #8611
        const Tensor<uint8_t, Position::L1> slot_585 = sh_l1_a0.slot[0]; // #8612
        const Tensor<uint8_t, Position::L1> slot_586 = sh_l1_as0.slot[0]; // #8613
        const Tensor<uint8_t, Position::L1> slot_587 = sh_l1_a0.slot[1]; // #8614
        const Tensor<uint8_t, Position::L1> slot_588 = sh_l1_as0.slot[1]; // #8615
        const Tensor<uint8_t, Position::L1> slot_589 = sh_l1_a1.slot[0]; // #8616
        const Tensor<uint8_t, Position::L1> slot_590 = sh_l1_as1.slot[0]; // #8617
        const Tensor<uint8_t, Position::L1> slot_591 = sh_l1_a1.slot[1]; // #8618
        const Tensor<uint8_t, Position::L1> slot_592 = sh_l1_as1.slot[1]; // #8619
        const bool cmp_231 = vm0_l < 128; // #8620
        if (cmp_231) { // #8626
            set_constant_to_l1(slot_585, (uint8_t)((uint8_t)(0)), 1024); // #8621
            set_constant_to_l1(slot_586, (uint8_t)((uint8_t)(0)), 64); // #8622
            set_constant_to_l1(slot_587, (uint8_t)((uint8_t)(0)), 1024); // #8623
            set_constant_to_l1(slot_588, (uint8_t)((uint8_t)(0)), 64); // #8624
            PipeBarrier<PIPE_MTE2>(); // #8625
        }
        const GMTensor<uint8_t> view_1015 = h_ws[(h_row_base_l * 128)]; // #8631
        gm_to_l1_nd2nz(slot_585, view_1015, vm0_l, 128, 128, 128); // #8632
        const GMTensor<uint8_t> view_1016 = h_scale_ws[(h_row_base_l * 8)]; // #8637
        gm_to_l1_mx_scale_nd2nz(slot_586, view_1016, vm0_l, 8, 8); // #8638
        const int32_t add_602 = h_row_base_l + 256; // #8639
        const GMTensor<uint8_t> view_1017 = h_ws[(add_602 * 128)]; // #8643
        gm_to_l1_nd2nz(slot_587, view_1017, vm0_l, 128, 128, 128); // #8644
        const GMTensor<uint8_t> view_1018 = h_scale_ws[(add_602 * 8)]; // #8649
        gm_to_l1_mx_scale_nd2nz(slot_588, view_1018, vm0_l, 8, 8); // #8650
        const bool cmp_232 = vm1_l > 0; // #8651
        if (cmp_232) { // #8691
            if (vm1_l < 128) { // #8652 #8658
                set_constant_to_l1(slot_589, (uint8_t)((uint8_t)(0)), 1024); // #8653
                set_constant_to_l1(slot_590, (uint8_t)((uint8_t)(0)), 64); // #8654
                set_constant_to_l1(slot_591, (uint8_t)((uint8_t)(0)), 1024); // #8655
                set_constant_to_l1(slot_592, (uint8_t)((uint8_t)(0)), 64); // #8656
                PipeBarrier<PIPE_MTE2>(); // #8657
            }
            const int32_t add_609 = h_row_base_l + 128; // #8660
            const GMTensor<uint8_t> view_1019 = h_ws[(add_609 * 128)]; // #8665
            gm_to_l1_nd2nz(slot_589, view_1019, vm1_l, 128, 128, 128); // #8666
            const GMTensor<uint8_t> view_1020 = h_scale_ws[(add_609 * 8)]; // #8673
            gm_to_l1_mx_scale_nd2nz(slot_590, view_1020, vm1_l, 8, 8); // #8674
            const int32_t add_619 = add_602 + 128; // #8676
            const GMTensor<uint8_t> view_1021 = h_ws[(add_619 * 128)]; // #8681
            gm_to_l1_nd2nz(slot_591, view_1021, vm1_l, 128, 128, 128); // #8682
            const GMTensor<uint8_t> view_1022 = h_scale_ws[(add_619 * 8)]; // #8689
            gm_to_l1_mx_scale_nd2nz(slot_592, view_1022, vm1_l, 8, 8); // #8690
        }
        ev_hl1_ready.set(); // #8692
        if (cmp_232) { // #9624
            const Tensor<uint8_t, Position::L1> slot_593 = l1_w2.slot[0]; // #8694
            const Tensor<uint8_t, Position::L1> slot_594 = l1_w2s.slot[0]; // #8695
            ev_w2_valid.wait(); // #8696
            const GMTensor<uint8_t> view_1023 = w_down_q[(flat_e_l * 163840)]; // #8697
            gm_to_l1_nd2nz(slot_593, view_1023, 128, 256, 128, 640); // #8698
            const GMTensor<uint8_t> view_1024 = w_down_s[(flat_e_l * 10240)]; // #8699
            gm_to_l1_mx_scale_nd2nz(slot_594, view_1024, 128, 16, 40); // #8700
            ev_w2_ready.set(); // #8701
            ev_c0_valid.wait(); // #8702
            ev_c1_valid.wait(); // #8703
            ev_hl1_ready.wait(); // #8704
            const Tensor<uint8_t, Position::L1> slot_595 = sh_l1_a0.slot[0]; // #8705
            const Tensor<uint8_t, Position::L1> slot_596 = sh_l1_as0.slot[0]; // #8706
            const Tensor<uint8_t, Position::L1> slot_597 = sh_l1_a0.slot[1]; // #8707
            const Tensor<uint8_t, Position::L1> slot_598 = sh_l1_as0.slot[1]; // #8708
            const Tensor<uint8_t, Position::L1> slot_599 = sh_l1_a1.slot[0]; // #8709
            const Tensor<uint8_t, Position::L1> slot_600 = sh_l1_as1.slot[0]; // #8710
            const Tensor<uint8_t, Position::L1> slot_601 = sh_l1_a1.slot[1]; // #8711
            const Tensor<uint8_t, Position::L1> slot_602 = sh_l1_as1.slot[1]; // #8712
            const Tensor<uint8_t, Position::L1> slot_603 = l1_w2.slot[0]; // #8713
            const Tensor<uint8_t, Position::L1> slot_604 = l1_w2s.slot[0]; // #8714
            const Tensor<uint8_t, Position::L0A> slot_605 = l0a_h.slot[0]; // #8715
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_14 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #8716
            const Tensor<uint8_t, Position::L0A> slot_606 = l0a_h.slot[1]; // #8717
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_14 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #8718
            const Tensor<uint8_t, Position::L0B> slot_607 = l0b_raw.slot[2]; // #8719
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_10 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #8720
            const Tensor<uint8_t, Position::L0B> slot_608 = l0b_raw.slot[3]; // #8721
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b3_12 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #8722
            ev_w2_ready.wait(); // #8723
            ev_l0b2_valid.wait(); // #8724
            const Tensor<uint8_t, Position::L1> view_1025 = l1_w2.slot[0]; // #8725
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1026 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #8726
            l1_to_l0_mx<false>(l0b2_10, view_1026, slot_604, 128, 512, 128, 256); // #8727
            ev_l0b2_ready.set(); // #8728
            ev_l0b3_valid.wait(); // #8729
            const Tensor<uint8_t, Position::L1> view_1027 = l1_w2.slot[0][16384]; // #8730
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1028 = l1_w2.slot[0].as<fp4x2_e2m1_t>()[16384]; // #8731
            l1_to_l0_mx<false>(l0b3_12, view_1028, slot_604[128], 128, 512, 128, 256); // #8732
            ev_w2_valid.set(); // #8733
            ev_l0b3_ready.set(); // #8734
            ev_w2_valid.wait(); // #8735
            const GMTensor<uint8_t> view_1029 = w_down_q[((flat_e_l * 163840) + 256)]; // #8736
            gm_to_l1_nd2nz(slot_603, view_1029, 128, 256, 128, 640); // #8737
            const GMTensor<uint8_t> view_1030 = w_down_s[((flat_e_l * 10240) + 16)]; // #8738
            gm_to_l1_mx_scale_nd2nz(slot_604, view_1030, 128, 16, 40); // #8739
            ev_w2_ready.set(); // #8740
            ev_l0ah0_valid.wait(); // #8741
            const Tensor<uint8_t, Position::L1> view_1031 = sh_l1_a0.slot[0]; // #8742
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1032 = sh_l1_a0.slot[0].as<fp4x2_e2m1_t>(); // #8743
            l1_to_l0_mx<false>(l0a0_14, view_1032, slot_596, 128, 256, 128, 256); // #8744
            ev_l0ah0_ready.set(); // #8745
            ev_l0ah1_valid.wait(); // #8746
            const Tensor<uint8_t, Position::L1> view_1033 = sh_l1_a1.slot[0]; // #8747
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1034 = sh_l1_a1.slot[0].as<fp4x2_e2m1_t>(); // #8748
            l1_to_l0_mx<false>(l0a1_14, view_1034, slot_600, 128, 256, 128, 256); // #8749
            ev_l0ah1_ready.set(); // #8750
            ev_l0ah0_ready.wait(); // #8751
            ev_l0b2_ready.wait(); // #8752
            mmad_mx(l0c0, l0a0_14, l0b2_10, 128, 128, 256, true); // #8753
            ev_l0ah0_valid.set(); // #8754
            ev_l0ah0_valid.wait(); // #8755
            const Tensor<uint8_t, Position::L1> view_1035 = sh_l1_a0.slot[1]; // #8756
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1036 = sh_l1_a0.slot[1].as<fp4x2_e2m1_t>(); // #8757
            l1_to_l0_mx<false>(l0a0_14, view_1036, slot_598, 128, 256, 128, 256); // #8758
            ev_l0ah0_ready.set(); // #8759
            ev_l0ah1_ready.wait(); // #8760
            mmad_mx(l0c1, l0a1_14, l0b2_10, 128, 128, 256, true); // #8761
            ev_l0ah1_valid.set(); // #8762
            ev_l0b2_valid.set(); // #8763
            ev_l0ah1_valid.wait(); // #8764
            const Tensor<uint8_t, Position::L1> view_1037 = sh_l1_a1.slot[1]; // #8765
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1038 = sh_l1_a1.slot[1].as<fp4x2_e2m1_t>(); // #8766
            l1_to_l0_mx<false>(l0a1_14, view_1038, slot_602, 128, 256, 128, 256); // #8767
            ev_l0ah1_ready.set(); // #8768
            ev_l0ah0_ready.wait(); // #8769
            ev_l0b3_ready.wait(); // #8770
            mmad_mx(l0c0, l0a0_14, l0b3_12, 128, 128, 256, false); // #8771
            ev_l0ah0_valid.set(); // #8772
            ev_l0ah1_ready.wait(); // #8773
            mmad_mx(l0c1, l0a1_14, l0b3_12, 128, 128, 256, false); // #8774
            ev_l0ah1_valid.set(); // #8775
            ev_l0b3_valid.set(); // #8776
            const Tensor<uint8_t, Position::L1> slot_609 = sh_l1_w0.slot[0]; // #8777
            const Tensor<uint8_t, Position::L1> slot_610 = sh_l1_ws0.slot[0]; // #8778
            const Tensor<uint8_t, Position::L1> slot_611 = sh_l1_w0.slot[1]; // #8779
            const Tensor<uint8_t, Position::L1> slot_612 = sh_l1_ws0.slot[1]; // #8780
            const Tensor<uint8_t, Position::L1> slot_613 = sh_l1_w1.slot[0]; // #8781
            const Tensor<uint8_t, Position::L1> slot_614 = sh_l1_ws1.slot[0]; // #8782
            const Tensor<uint8_t, Position::L1> slot_615 = sh_l1_w1.slot[1]; // #8783
            const Tensor<uint8_t, Position::L1> slot_616 = sh_l1_ws1.slot[1]; // #8784
            if (cmp_231) { // #8791
                set_constant_to_l1(slot_609, (uint8_t)((uint8_t)(0)), 1024); // #8786
                set_constant_to_l1(slot_610, (uint8_t)((uint8_t)(0)), 64); // #8787
                set_constant_to_l1(slot_611, (uint8_t)((uint8_t)(0)), 1024); // #8788
                set_constant_to_l1(slot_612, (uint8_t)((uint8_t)(0)), 64); // #8789
                PipeBarrier<PIPE_MTE2>(); // #8790
            }
            const int32_t add_628 = h_row_base_l + 512; // #8792
            const GMTensor<uint8_t> view_1039 = h_ws[(add_628 * 128)]; // #8796
            gm_to_l1_nd2nz(slot_609, view_1039, vm0_l, 128, 128, 128); // #8797
            const GMTensor<uint8_t> view_1040 = h_scale_ws[(add_628 * 8)]; // #8802
            gm_to_l1_mx_scale_nd2nz(slot_610, view_1040, vm0_l, 8, 8); // #8803
            const int32_t add_634 = h_row_base_l + 768; // #8804
            const GMTensor<uint8_t> view_1041 = h_ws[(add_634 * 128)]; // #8808
            gm_to_l1_nd2nz(slot_611, view_1041, vm0_l, 128, 128, 128); // #8809
            const GMTensor<uint8_t> view_1042 = h_scale_ws[(add_634 * 8)]; // #8814
            gm_to_l1_mx_scale_nd2nz(slot_612, view_1042, vm0_l, 8, 8); // #8815
            if (cmp_232) { // #8856
                if (vm1_l < 128) { // #8817 #8823
                    set_constant_to_l1(slot_613, (uint8_t)((uint8_t)(0)), 1024); // #8818
                    set_constant_to_l1(slot_614, (uint8_t)((uint8_t)(0)), 64); // #8819
                    set_constant_to_l1(slot_615, (uint8_t)((uint8_t)(0)), 1024); // #8820
                    set_constant_to_l1(slot_616, (uint8_t)((uint8_t)(0)), 64); // #8821
                    PipeBarrier<PIPE_MTE2>(); // #8822
                }
                const int32_t add_641 = add_628 + 128; // #8825
                const GMTensor<uint8_t> view_1043 = h_ws[(add_641 * 128)]; // #8830
                gm_to_l1_nd2nz(slot_613, view_1043, vm1_l, 128, 128, 128); // #8831
                const GMTensor<uint8_t> view_1044 = h_scale_ws[(add_641 * 8)]; // #8838
                gm_to_l1_mx_scale_nd2nz(slot_614, view_1044, vm1_l, 8, 8); // #8839
                const int32_t add_651 = add_634 + 128; // #8841
                const GMTensor<uint8_t> view_1045 = h_ws[(add_651 * 128)]; // #8846
                gm_to_l1_nd2nz(slot_615, view_1045, vm1_l, 128, 128, 128); // #8847
                const GMTensor<uint8_t> view_1046 = h_scale_ws[(add_651 * 8)]; // #8854
                gm_to_l1_mx_scale_nd2nz(slot_616, view_1046, vm1_l, 8, 8); // #8855
            }
            ev_hl1_ready.set(); // #8857
            ev_hl1_ready.wait(); // #8858
            const Tensor<uint8_t, Position::L1> slot_617 = sh_l1_w0.slot[0]; // #8859
            const Tensor<uint8_t, Position::L1> slot_618 = sh_l1_ws0.slot[0]; // #8860
            const Tensor<uint8_t, Position::L1> slot_619 = sh_l1_w0.slot[1]; // #8861
            const Tensor<uint8_t, Position::L1> slot_620 = sh_l1_ws0.slot[1]; // #8862
            const Tensor<uint8_t, Position::L1> slot_621 = sh_l1_w1.slot[0]; // #8863
            const Tensor<uint8_t, Position::L1> slot_622 = sh_l1_ws1.slot[0]; // #8864
            const Tensor<uint8_t, Position::L1> slot_623 = sh_l1_w1.slot[1]; // #8865
            const Tensor<uint8_t, Position::L1> slot_624 = sh_l1_ws1.slot[1]; // #8866
            const Tensor<uint8_t, Position::L1> slot_625 = l1_w2.slot[0]; // #8867
            const Tensor<uint8_t, Position::L1> slot_626 = l1_w2s.slot[0]; // #8868
            const Tensor<uint8_t, Position::L0A> slot_627 = l0a_h.slot[0]; // #8869
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_15 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #8870
            const Tensor<uint8_t, Position::L0A> slot_628 = l0a_h.slot[1]; // #8871
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_15 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #8872
            const Tensor<uint8_t, Position::L0B> slot_629 = l0b_raw.slot[2]; // #8873
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_11 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #8874
            const Tensor<uint8_t, Position::L0B> slot_630 = l0b_raw.slot[3]; // #8875
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b3_13 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #8876
            ev_w2_ready.wait(); // #8877
            ev_l0b2_valid.wait(); // #8878
            const Tensor<uint8_t, Position::L1> view_1047 = l1_w2.slot[0]; // #8879
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1048 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #8880
            l1_to_l0_mx<false>(l0b2_11, view_1048, slot_626, 128, 512, 128, 256); // #8881
            ev_l0b2_ready.set(); // #8882
            ev_l0b3_valid.wait(); // #8883
            const Tensor<uint8_t, Position::L1> view_1049 = l1_w2.slot[0][16384]; // #8884
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1050 = l1_w2.slot[0].as<fp4x2_e2m1_t>()[16384]; // #8885
            l1_to_l0_mx<false>(l0b3_13, view_1050, slot_626[128], 128, 512, 128, 256); // #8886
            ev_w2_valid.set(); // #8887
            ev_l0b3_ready.set(); // #8888
            ev_w2_valid.wait(); // #8889
            const GMTensor<uint8_t> view_1051 = w_down_q[((flat_e_l * 163840) + 512)]; // #8890
            gm_to_l1_nd2nz(slot_625, view_1051, 128, 128, 128, 640); // #8891
            const GMTensor<uint8_t> view_1052 = w_down_s[((flat_e_l * 10240) + 32)]; // #8892
            gm_to_l1_mx_scale_nd2nz(slot_626, view_1052, 128, 8, 40); // #8893
            ev_w2_ready.set(); // #8894
            ev_l0ah0_valid.wait(); // #8895
            const Tensor<uint8_t, Position::L1> view_1053 = sh_l1_w0.slot[0]; // #8896
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1054 = sh_l1_w0.slot[0].as<fp4x2_e2m1_t>(); // #8897
            l1_to_l0_mx<false>(l0a0_15, view_1054, slot_618, 128, 256, 128, 256); // #8898
            ev_l0ah0_ready.set(); // #8899
            ev_l0ah1_valid.wait(); // #8900
            const Tensor<uint8_t, Position::L1> view_1055 = sh_l1_w1.slot[0]; // #8901
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1056 = sh_l1_w1.slot[0].as<fp4x2_e2m1_t>(); // #8902
            l1_to_l0_mx<false>(l0a1_15, view_1056, slot_622, 128, 256, 128, 256); // #8903
            ev_l0ah1_ready.set(); // #8904
            ev_l0ah0_ready.wait(); // #8905
            ev_l0b2_ready.wait(); // #8906
            mmad_mx(l0c0, l0a0_15, l0b2_11, 128, 128, 256, false); // #8907
            ev_l0ah0_valid.set(); // #8908
            ev_l0ah0_valid.wait(); // #8909
            const Tensor<uint8_t, Position::L1> view_1057 = sh_l1_w0.slot[1]; // #8910
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1058 = sh_l1_w0.slot[1].as<fp4x2_e2m1_t>(); // #8911
            l1_to_l0_mx<false>(l0a0_15, view_1058, slot_620, 128, 256, 128, 256); // #8912
            ev_l0ah0_ready.set(); // #8913
            ev_l0ah1_ready.wait(); // #8914
            mmad_mx(l0c1, l0a1_15, l0b2_11, 128, 128, 256, false); // #8915
            ev_l0ah1_valid.set(); // #8916
            ev_l0b2_valid.set(); // #8917
            ev_l0ah1_valid.wait(); // #8918
            const Tensor<uint8_t, Position::L1> view_1059 = sh_l1_w1.slot[1]; // #8919
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1060 = sh_l1_w1.slot[1].as<fp4x2_e2m1_t>(); // #8920
            l1_to_l0_mx<false>(l0a1_15, view_1060, slot_624, 128, 256, 128, 256); // #8921
            ev_l0ah1_ready.set(); // #8922
            ev_l0ah0_ready.wait(); // #8923
            ev_l0b3_ready.wait(); // #8924
            mmad_mx(l0c0, l0a0_15, l0b3_13, 128, 128, 256, false); // #8925
            ev_l0ah0_valid.set(); // #8926
            ev_l0ah1_ready.wait(); // #8927
            mmad_mx(l0c1, l0a1_15, l0b3_13, 128, 128, 256, false); // #8928
            ev_l0ah1_valid.set(); // #8929
            ev_l0b3_valid.set(); // #8930
            const Tensor<uint8_t, Position::L1> slot_631 = l1_h_c4.slot[0]; // #8931
            const Tensor<uint8_t, Position::L1> slot_632 = l1_hs_c4.slot[0]; // #8932
            const Tensor<uint8_t, Position::L1> slot_633 = l1_h_c4.slot[1]; // #8933
            const Tensor<uint8_t, Position::L1> slot_634 = l1_hs_c4.slot[1]; // #8934
            if (cmp_231) { // #8939
                set_constant_to_l1(slot_631, (uint8_t)((uint8_t)(0)), 512); // #8936
                set_constant_to_l1(slot_632, (uint8_t)((uint8_t)(0)), 32); // #8937
                PipeBarrier<PIPE_MTE2>(); // #8938
            }
            const int32_t add_660 = h_row_base_l + 1024; // #8940
            const GMTensor<uint8_t> view_1061 = h_ws[(add_660 * 128)]; // #8944
            gm_to_l1_nd2nz(slot_631, view_1061, vm0_l, 128, 128, 128); // #8945
            const GMTensor<uint8_t> view_1062 = h_scale_ws[(add_660 * 8)]; // #8950
            gm_to_l1_mx_scale_nd2nz(slot_632, view_1062, vm0_l, 8, 8); // #8951
            if (cmp_232) { // #8974
                if (vm1_l < 128) { // #8953 #8957
                    set_constant_to_l1(slot_633, (uint8_t)((uint8_t)(0)), 512); // #8954
                    set_constant_to_l1(slot_634, (uint8_t)((uint8_t)(0)), 32); // #8955
                    PipeBarrier<PIPE_MTE2>(); // #8956
                }
                const int32_t add_667 = add_660 + 128; // #8959
                const GMTensor<uint8_t> view_1063 = h_ws[(add_667 * 128)]; // #8964
                gm_to_l1_nd2nz(slot_633, view_1063, vm1_l, 128, 128, 128); // #8965
                const GMTensor<uint8_t> view_1064 = h_scale_ws[(add_667 * 8)]; // #8972
                gm_to_l1_mx_scale_nd2nz(slot_634, view_1064, vm1_l, 8, 8); // #8973
            }
            CUBE_READY<PIPE_MTE2>(2); // #8975
            ev_hl1_ready.set(); // #8976
            ev_hl1_ready.wait(); // #8977
            const Tensor<uint8_t, Position::L1> slot_635 = l1_h_c4.slot[0]; // #8978
            const Tensor<uint8_t, Position::L1> slot_636 = l1_hs_c4.slot[0]; // #8979
            const Tensor<uint8_t, Position::L1> slot_637 = l1_h_c4.slot[1]; // #8980
            const Tensor<uint8_t, Position::L1> slot_638 = l1_hs_c4.slot[1]; // #8981
            const Tensor<uint8_t, Position::L1> slot_639 = l1_w2.slot[0]; // #8982
            const Tensor<uint8_t, Position::L1> slot_640 = l1_w2s.slot[0]; // #8983
            const Tensor<uint8_t, Position::L0A> slot_641 = l0a_h.slot[0]; // #8984
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_16 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #8985
            const Tensor<uint8_t, Position::L0A> slot_642 = l0a_h.slot[1]; // #8986
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_16 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #8987
            const Tensor<uint8_t, Position::L0B> slot_643 = l0b_raw.slot[2]; // #8988
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_12 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #8989
            ev_w2_ready.wait(); // #8990
            ev_l0b2_valid.wait(); // #8991
            const Tensor<uint8_t, Position::L1> view_1065 = l1_w2.slot[0]; // #8992
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1066 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #8993
            l1_to_l0_mx<false>(l0b2_12, view_1066, slot_640, 128, 256, 128, 256); // #8994
            ev_w2_valid.set(); // #8995
            ev_l0b2_ready.set(); // #8996
            ev_w2_valid.wait(); // #8997
            const GMTensor<uint8_t> view_1067 = w_down_q[((flat_e_l * 163840) + 81920)]; // #8998
            gm_to_l1_nd2nz(slot_639, view_1067, 128, 256, 128, 640); // #8999
            const GMTensor<uint8_t> view_1068 = w_down_s[((flat_e_l * 10240) + 5120)]; // #9000
            gm_to_l1_mx_scale_nd2nz(slot_640, view_1068, 128, 16, 40); // #9001
            ev_w2_ready.set(); // #9002
            ev_l0ah0_valid.wait(); // #9003
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1069 = l1_h_c4.slot[0].as<fp4x2_e2m1_t>(); // #9004
            l1_to_l0_mx<false>(l0a0_16, view_1069, slot_636, 128, 256, 128, 256); // #9005
            ev_l0ah0_ready.set(); // #9006
            ev_l0ah1_valid.wait(); // #9007
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1070 = l1_h_c4.slot[1].as<fp4x2_e2m1_t>(); // #9008
            l1_to_l0_mx<false>(l0a1_16, view_1070, slot_638, 128, 256, 128, 256); // #9009
            ev_l0ah1_ready.set(); // #9010
            ev_l0ah0_ready.wait(); // #9011
            ev_l0b2_ready.wait(); // #9012
            mmad_mx(l0c0, l0a0_16, l0b2_12, 128, 128, 256, false); // #9013
            ev_l0ah0_valid.set(); // #9014
            ev_l0ah1_ready.wait(); // #9015
            mmad_mx(l0c1, l0a1_16, l0b2_12, 128, 128, 256, false); // #9016
            ev_l0ah1_valid.set(); // #9017
            ev_l0b2_valid.set(); // #9018
            ev_c0_ready.set(); // #9019
            ev_c1_ready.set(); // #9020
            ev_c0_ready.wait(); // #9021
            const GMTensor<bfloat16_t> view_1071 = sorted_output[(m0_l * 256)]; // #9024
            l0c_to_gm_nz2nd(view_1071, l0c0, vm0_l, 128, 256, 128, false, 0.0f, 0, false, false, 4); // #9025
            ev_c0_valid.set(); // #9026
            ev_c1_ready.wait(); // #9027
            const int32_t add_677 = m0_l + 128; // #9028
            const GMTensor<bfloat16_t> view_1072 = sorted_output[(add_677 * 256)]; // #9032
            l0c_to_gm_nz2nd(view_1072, l0c1, vm1_l, 128, 256, 128, false, 0.0f, 0, false, false, 4, 0, false); // #9033
            ev_c1_valid.set(); // #9034
            ev_c0_valid.wait(); // #9035
            ev_c1_valid.wait(); // #9036
            const Tensor<uint8_t, Position::L1> slot_644 = sh_l1_a0.slot[0]; // #9037
            const Tensor<uint8_t, Position::L1> slot_645 = sh_l1_as0.slot[0]; // #9038
            const Tensor<uint8_t, Position::L1> slot_646 = sh_l1_a0.slot[1]; // #9039
            const Tensor<uint8_t, Position::L1> slot_647 = sh_l1_as0.slot[1]; // #9040
            const Tensor<uint8_t, Position::L1> slot_648 = sh_l1_a1.slot[0]; // #9041
            const Tensor<uint8_t, Position::L1> slot_649 = sh_l1_as1.slot[0]; // #9042
            const Tensor<uint8_t, Position::L1> slot_650 = sh_l1_a1.slot[1]; // #9043
            const Tensor<uint8_t, Position::L1> slot_651 = sh_l1_as1.slot[1]; // #9044
            const Tensor<uint8_t, Position::L1> slot_652 = l1_w2.slot[0]; // #9045
            const Tensor<uint8_t, Position::L1> slot_653 = l1_w2s.slot[0]; // #9046
            const Tensor<uint8_t, Position::L0A> slot_654 = l0a_h.slot[0]; // #9047
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_17 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #9048
            const Tensor<uint8_t, Position::L0A> slot_655 = l0a_h.slot[1]; // #9049
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_17 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #9050
            const Tensor<uint8_t, Position::L0B> slot_656 = l0b_raw.slot[2]; // #9051
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_13 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #9052
            const Tensor<uint8_t, Position::L0B> slot_657 = l0b_raw.slot[3]; // #9053
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b3_14 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #9054
            ev_w2_ready.wait(); // #9055
            ev_l0b2_valid.wait(); // #9056
            const Tensor<uint8_t, Position::L1> view_1073 = l1_w2.slot[0]; // #9057
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1074 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #9058
            l1_to_l0_mx<false>(l0b2_13, view_1074, slot_653, 128, 512, 128, 256); // #9059
            ev_l0b2_ready.set(); // #9060
            ev_l0b3_valid.wait(); // #9061
            const Tensor<uint8_t, Position::L1> view_1075 = l1_w2.slot[0][16384]; // #9062
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1076 = l1_w2.slot[0].as<fp4x2_e2m1_t>()[16384]; // #9063
            l1_to_l0_mx<false>(l0b3_14, view_1076, slot_653[128], 128, 512, 128, 256); // #9064
            ev_w2_valid.set(); // #9065
            ev_l0b3_ready.set(); // #9066
            ev_w2_valid.wait(); // #9067
            const GMTensor<uint8_t> view_1077 = w_down_q[(((flat_e_l * 163840) + 81920) + 256)]; // #9068
            gm_to_l1_nd2nz(slot_652, view_1077, 128, 256, 128, 640); // #9069
            const GMTensor<uint8_t> view_1078 = w_down_s[(((flat_e_l * 10240) + 5120) + 16)]; // #9070
            gm_to_l1_mx_scale_nd2nz(slot_653, view_1078, 128, 16, 40); // #9071
            ev_w2_ready.set(); // #9072
            ev_l0ah0_valid.wait(); // #9073
            const Tensor<uint8_t, Position::L1> view_1079 = sh_l1_a0.slot[0]; // #9074
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1080 = sh_l1_a0.slot[0].as<fp4x2_e2m1_t>(); // #9075
            l1_to_l0_mx<false>(l0a0_17, view_1080, slot_645, 128, 256, 128, 256); // #9076
            ev_l0ah0_ready.set(); // #9077
            ev_l0ah1_valid.wait(); // #9078
            const Tensor<uint8_t, Position::L1> view_1081 = sh_l1_a1.slot[0]; // #9079
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1082 = sh_l1_a1.slot[0].as<fp4x2_e2m1_t>(); // #9080
            l1_to_l0_mx<false>(l0a1_17, view_1082, slot_649, 128, 256, 128, 256); // #9081
            ev_l0ah1_ready.set(); // #9082
            ev_l0ah0_ready.wait(); // #9083
            ev_l0b2_ready.wait(); // #9084
            mmad_mx(l0c0, l0a0_17, l0b2_13, 128, 128, 256, true); // #9085
            ev_l0ah0_valid.set(); // #9086
            ev_l0ah0_valid.wait(); // #9087
            const Tensor<uint8_t, Position::L1> view_1083 = sh_l1_a0.slot[1]; // #9088
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1084 = sh_l1_a0.slot[1].as<fp4x2_e2m1_t>(); // #9089
            l1_to_l0_mx<false>(l0a0_17, view_1084, slot_647, 128, 256, 128, 256); // #9090
            ev_l0ah0_ready.set(); // #9091
            ev_l0ah1_ready.wait(); // #9092
            mmad_mx(l0c1, l0a1_17, l0b2_13, 128, 128, 256, true); // #9093
            ev_l0ah1_valid.set(); // #9094
            ev_l0b2_valid.set(); // #9095
            ev_l0ah1_valid.wait(); // #9096
            const Tensor<uint8_t, Position::L1> view_1085 = sh_l1_a1.slot[1]; // #9097
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1086 = sh_l1_a1.slot[1].as<fp4x2_e2m1_t>(); // #9098
            l1_to_l0_mx<false>(l0a1_17, view_1086, slot_651, 128, 256, 128, 256); // #9099
            ev_l0ah1_ready.set(); // #9100
            ev_l0ah0_ready.wait(); // #9101
            ev_l0b3_ready.wait(); // #9102
            mmad_mx(l0c0, l0a0_17, l0b3_14, 128, 128, 256, false); // #9103
            ev_l0ah0_valid.set(); // #9104
            ev_l0ah1_ready.wait(); // #9105
            mmad_mx(l0c1, l0a1_17, l0b3_14, 128, 128, 256, false); // #9106
            ev_l0ah1_valid.set(); // #9107
            ev_l0b3_valid.set(); // #9108
            const Tensor<uint8_t, Position::L1> slot_658 = sh_l1_w0.slot[0]; // #9109
            const Tensor<uint8_t, Position::L1> slot_659 = sh_l1_ws0.slot[0]; // #9110
            const Tensor<uint8_t, Position::L1> slot_660 = sh_l1_w0.slot[1]; // #9111
            const Tensor<uint8_t, Position::L1> slot_661 = sh_l1_ws0.slot[1]; // #9112
            const Tensor<uint8_t, Position::L1> slot_662 = sh_l1_w1.slot[0]; // #9113
            const Tensor<uint8_t, Position::L1> slot_663 = sh_l1_ws1.slot[0]; // #9114
            const Tensor<uint8_t, Position::L1> slot_664 = sh_l1_w1.slot[1]; // #9115
            const Tensor<uint8_t, Position::L1> slot_665 = sh_l1_ws1.slot[1]; // #9116
            const Tensor<uint8_t, Position::L1> slot_666 = l1_w2.slot[0]; // #9117
            const Tensor<uint8_t, Position::L1> slot_667 = l1_w2s.slot[0]; // #9118
            const Tensor<uint8_t, Position::L0A> slot_668 = l0a_h.slot[0]; // #9119
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_18 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #9120
            const Tensor<uint8_t, Position::L0A> slot_669 = l0a_h.slot[1]; // #9121
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_18 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #9122
            const Tensor<uint8_t, Position::L0B> slot_670 = l0b_raw.slot[2]; // #9123
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_14 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #9124
            const Tensor<uint8_t, Position::L0B> slot_671 = l0b_raw.slot[3]; // #9125
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b3_15 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #9126
            ev_w2_ready.wait(); // #9127
            ev_l0b2_valid.wait(); // #9128
            const Tensor<uint8_t, Position::L1> view_1087 = l1_w2.slot[0]; // #9129
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1088 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #9130
            l1_to_l0_mx<false>(l0b2_14, view_1088, slot_667, 128, 512, 128, 256); // #9131
            ev_l0b2_ready.set(); // #9132
            ev_l0b3_valid.wait(); // #9133
            const Tensor<uint8_t, Position::L1> view_1089 = l1_w2.slot[0][16384]; // #9134
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1090 = l1_w2.slot[0].as<fp4x2_e2m1_t>()[16384]; // #9135
            l1_to_l0_mx<false>(l0b3_15, view_1090, slot_667[128], 128, 512, 128, 256); // #9136
            ev_w2_valid.set(); // #9137
            ev_l0b3_ready.set(); // #9138
            ev_w2_valid.wait(); // #9139
            const GMTensor<uint8_t> view_1091 = w_down_q[(((flat_e_l * 163840) + 81920) + 512)]; // #9140
            gm_to_l1_nd2nz(slot_666, view_1091, 128, 128, 128, 640); // #9141
            const GMTensor<uint8_t> view_1092 = w_down_s[(((flat_e_l * 10240) + 5120) + 32)]; // #9142
            gm_to_l1_mx_scale_nd2nz(slot_667, view_1092, 128, 8, 40); // #9143
            ev_w2_ready.set(); // #9144
            ev_l0ah0_valid.wait(); // #9145
            const Tensor<uint8_t, Position::L1> view_1093 = sh_l1_w0.slot[0]; // #9146
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1094 = sh_l1_w0.slot[0].as<fp4x2_e2m1_t>(); // #9147
            l1_to_l0_mx<false>(l0a0_18, view_1094, slot_659, 128, 256, 128, 256); // #9148
            ev_l0ah0_ready.set(); // #9149
            ev_l0ah1_valid.wait(); // #9150
            const Tensor<uint8_t, Position::L1> view_1095 = sh_l1_w1.slot[0]; // #9151
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1096 = sh_l1_w1.slot[0].as<fp4x2_e2m1_t>(); // #9152
            l1_to_l0_mx<false>(l0a1_18, view_1096, slot_663, 128, 256, 128, 256); // #9153
            ev_l0ah1_ready.set(); // #9154
            ev_l0ah0_ready.wait(); // #9155
            ev_l0b2_ready.wait(); // #9156
            mmad_mx(l0c0, l0a0_18, l0b2_14, 128, 128, 256, false); // #9157
            ev_l0ah0_valid.set(); // #9158
            ev_l0ah0_valid.wait(); // #9159
            const Tensor<uint8_t, Position::L1> view_1097 = sh_l1_w0.slot[1]; // #9160
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1098 = sh_l1_w0.slot[1].as<fp4x2_e2m1_t>(); // #9161
            l1_to_l0_mx<false>(l0a0_18, view_1098, slot_661, 128, 256, 128, 256); // #9162
            ev_l0ah0_ready.set(); // #9163
            ev_l0ah1_ready.wait(); // #9164
            mmad_mx(l0c1, l0a1_18, l0b2_14, 128, 128, 256, false); // #9165
            ev_l0ah1_valid.set(); // #9166
            ev_l0b2_valid.set(); // #9167
            ev_l0ah1_valid.wait(); // #9168
            const Tensor<uint8_t, Position::L1> view_1099 = sh_l1_w1.slot[1]; // #9169
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1100 = sh_l1_w1.slot[1].as<fp4x2_e2m1_t>(); // #9170
            l1_to_l0_mx<false>(l0a1_18, view_1100, slot_665, 128, 256, 128, 256); // #9171
            ev_l0ah1_ready.set(); // #9172
            ev_l0ah0_ready.wait(); // #9173
            ev_l0b3_ready.wait(); // #9174
            mmad_mx(l0c0, l0a0_18, l0b3_15, 128, 128, 256, false); // #9175
            ev_l0ah0_valid.set(); // #9176
            ev_l0ah1_ready.wait(); // #9177
            mmad_mx(l0c1, l0a1_18, l0b3_15, 128, 128, 256, false); // #9178
            ev_l0ah1_valid.set(); // #9179
            ev_l0b3_valid.set(); // #9180
            const Tensor<uint8_t, Position::L1> slot_672 = l1_h_c4.slot[0]; // #9181
            const Tensor<uint8_t, Position::L1> slot_673 = l1_hs_c4.slot[0]; // #9182
            const Tensor<uint8_t, Position::L1> slot_674 = l1_h_c4.slot[1]; // #9183
            const Tensor<uint8_t, Position::L1> slot_675 = l1_hs_c4.slot[1]; // #9184
            const Tensor<uint8_t, Position::L1> slot_676 = l1_w2.slot[0]; // #9185
            const Tensor<uint8_t, Position::L1> slot_677 = l1_w2s.slot[0]; // #9186
            const Tensor<uint8_t, Position::L0A> slot_678 = l0a_h.slot[0]; // #9187
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a0_19 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #9188
            const Tensor<uint8_t, Position::L0A> slot_679 = l0a_h.slot[1]; // #9189
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a1_19 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #9190
            const Tensor<uint8_t, Position::L0B> slot_680 = l0b_raw.slot[2]; // #9191
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b2_15 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #9192
            ev_w2_ready.wait(); // #9193
            ev_l0b2_valid.wait(); // #9194
            const Tensor<uint8_t, Position::L1> view_1101 = l1_w2.slot[0]; // #9195
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1102 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #9196
            l1_to_l0_mx<false>(l0b2_15, view_1102, slot_677, 128, 256, 128, 256); // #9197
            ev_w2_valid.set(); // #9198
            ev_l0b2_ready.set(); // #9199
            ev_l0ah0_valid.wait(); // #9200
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1103 = l1_h_c4.slot[0].as<fp4x2_e2m1_t>(); // #9201
            l1_to_l0_mx<false>(l0a0_19, view_1103, slot_673, 128, 256, 128, 256); // #9202
            ev_l0ah0_ready.set(); // #9203
            ev_l0ah1_valid.wait(); // #9204
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1104 = l1_h_c4.slot[1].as<fp4x2_e2m1_t>(); // #9205
            l1_to_l0_mx<false>(l0a1_19, view_1104, slot_675, 128, 256, 128, 256); // #9206
            ev_hl1_valid.set(); // #9207
            ev_l0ah1_ready.set(); // #9208
            ev_l0ah0_ready.wait(); // #9209
            ev_l0b2_ready.wait(); // #9210
            mmad_mx(l0c0, l0a0_19, l0b2_15, 128, 128, 256, false); // #9211
            ev_l0ah0_valid.set(); // #9212
            ev_l0ah1_ready.wait(); // #9213
            mmad_mx(l0c1, l0a1_19, l0b2_15, 128, 128, 256, false); // #9214
            ev_l0ah1_valid.set(); // #9215
            ev_l0b2_valid.set(); // #9216
            ev_c0_ready.set(); // #9217
            ev_c1_ready.set(); // #9218
            ev_c0_ready.wait(); // #9219
            const GMTensor<bfloat16_t> view_1105 = sorted_output[((m0_l * 256) + 128)]; // #9222
            l0c_to_gm_nz2nd(view_1105, l0c0, vm0_l, 128, 256, 128, false, 0.0f, 0, false, false, 4, 0, false); // #9223
            ev_c0_valid.set(); // #9224
            ev_c1_ready.wait(); // #9225
            const GMTensor<bfloat16_t> view_1106 = sorted_output[((add_677 * 256) + 128)]; // #9230
            l0c_to_gm_nz2nd(view_1106, l0c1, vm1_l, 128, 256, 128, false, 0.0f, 0, false, false, 4, 0, false); // #9231
            ev_c1_valid.set(); // #9232
        } else {
            ev_c0_valid.wait(); // #9233
            ev_c1_valid.wait(); // #9234
            ev_hl1_ready.wait(); // #9235
            const Tensor<uint8_t, Position::L1> slot_681 = sh_l1_a0.slot[0]; // #9236
            const Tensor<uint8_t, Position::L1> slot_682 = sh_l1_as0.slot[0]; // #9237
            const Tensor<uint8_t, Position::L1> slot_683 = l1_w2.slot[0]; // #9238
            const Tensor<uint8_t, Position::L1> slot_684 = l1_w2s.slot[0]; // #9239
            const Tensor<uint8_t, Position::L0A> slot_685 = l0a_h.slot[0]; // #9240
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_d_5 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #9241
            const Tensor<uint8_t, Position::L0B> slot_686 = l0b_raw.slot[2]; // #9242
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d2_5 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #9243
            const Tensor<uint8_t, Position::L0B> slot_687 = l0b_raw.slot[3]; // #9244
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d3_5 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #9245
            ev_l0ah0_valid.wait(); // #9246
            const Tensor<uint8_t, Position::L1> view_1107 = sh_l1_a0.slot[0]; // #9247
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1108 = sh_l1_a0.slot[0].as<fp4x2_e2m1_t>(); // #9248
            l1_to_l0_mx<false>(l0a_d_5, view_1108, slot_682, 128, 256, 128, 256); // #9249
            ev_l0ah0_ready.set(); // #9250
            ev_w2_valid.wait(); // #9251
            const GMTensor<uint8_t> view_1109 = w_down_q[(flat_e_l * 163840)]; // #9252
            gm_to_l1_nd2nz(slot_683, view_1109, 128, 128, 128, 640); // #9253
            const GMTensor<uint8_t> view_1110 = w_down_s[(flat_e_l * 10240)]; // #9254
            gm_to_l1_mx_scale_nd2nz(slot_684, view_1110, 128, 8, 40); // #9255
            ev_w2_ready.set(); // #9256
            ev_w2_ready.wait(); // #9257
            ev_l0b2_valid.wait(); // #9258
            const Tensor<uint8_t, Position::L1> view_1111 = l1_w2.slot[0]; // #9259
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1112 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #9260
            l1_to_l0_mx<false>(l0b_d2_5, view_1112, slot_684, 128, 256, 128, 256); // #9261
            ev_w2_valid.set(); // #9262
            ev_l0b2_ready.set(); // #9263
            ev_w2_valid.wait(); // #9264
            const GMTensor<uint8_t> view_1113 = w_down_q[((flat_e_l * 163840) + 81920)]; // #9265
            gm_to_l1_nd2nz(slot_683, view_1113, 128, 128, 128, 640); // #9266
            const GMTensor<uint8_t> view_1114 = w_down_s[((flat_e_l * 10240) + 5120)]; // #9267
            gm_to_l1_mx_scale_nd2nz(slot_684, view_1114, 128, 8, 40); // #9268
            ev_w2_ready.set(); // #9269
            ev_l0ah0_ready.wait(); // #9270
            ev_l0b2_ready.wait(); // #9271
            mmad_mx(l0c0, l0a_d_5, l0b_d2_5, 128, 128, 256, true); // #9272
            ev_l0b2_valid.set(); // #9273
            ev_w2_ready.wait(); // #9274
            ev_l0b3_valid.wait(); // #9275
            const Tensor<uint8_t, Position::L1> view_1115 = l1_w2.slot[0]; // #9276
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1116 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #9277
            l1_to_l0_mx<false>(l0b_d3_5, view_1116, slot_684, 128, 256, 128, 256); // #9278
            ev_w2_valid.set(); // #9279
            ev_l0b3_ready.set(); // #9280
            ev_l0b3_ready.wait(); // #9281
            mmad_mx(l0c1, l0a_d_5, l0b_d3_5, 128, 128, 256, true); // #9282
            ev_l0ah0_valid.set(); // #9283
            ev_l0b3_valid.set(); // #9284
            const Tensor<uint8_t, Position::L1> slot_688 = sh_l1_a0.slot[1]; // #9285
            const Tensor<uint8_t, Position::L1> slot_689 = sh_l1_as0.slot[1]; // #9286
            const Tensor<uint8_t, Position::L1> slot_690 = l1_w2.slot[0]; // #9287
            const Tensor<uint8_t, Position::L1> slot_691 = l1_w2s.slot[0]; // #9288
            const Tensor<uint8_t, Position::L0A> slot_692 = l0a_h.slot[1]; // #9289
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_d_6 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #9290
            const Tensor<uint8_t, Position::L0B> slot_693 = l0b_raw.slot[2]; // #9291
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d2_6 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #9292
            const Tensor<uint8_t, Position::L0B> slot_694 = l0b_raw.slot[3]; // #9293
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d3_6 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #9294
            ev_l0ah1_valid.wait(); // #9295
            const Tensor<uint8_t, Position::L1> view_1117 = sh_l1_a0.slot[1]; // #9296
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1118 = sh_l1_a0.slot[1].as<fp4x2_e2m1_t>(); // #9297
            l1_to_l0_mx<false>(l0a_d_6, view_1118, slot_689, 128, 256, 128, 256); // #9298
            ev_l0ah1_ready.set(); // #9299
            ev_w2_valid.wait(); // #9300
            const GMTensor<uint8_t> view_1119 = w_down_q[((flat_e_l * 163840) + 128)]; // #9301
            gm_to_l1_nd2nz(slot_690, view_1119, 128, 128, 128, 640); // #9302
            const GMTensor<uint8_t> view_1120 = w_down_s[((flat_e_l * 10240) + 8)]; // #9303
            gm_to_l1_mx_scale_nd2nz(slot_691, view_1120, 128, 8, 40); // #9304
            ev_w2_ready.set(); // #9305
            ev_w2_ready.wait(); // #9306
            ev_l0b2_valid.wait(); // #9307
            const Tensor<uint8_t, Position::L1> view_1121 = l1_w2.slot[0]; // #9308
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1122 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #9309
            l1_to_l0_mx<false>(l0b_d2_6, view_1122, slot_691, 128, 256, 128, 256); // #9310
            ev_w2_valid.set(); // #9311
            ev_l0b2_ready.set(); // #9312
            ev_w2_valid.wait(); // #9313
            const GMTensor<uint8_t> view_1123 = w_down_q[(((flat_e_l * 163840) + 81920) + 128)]; // #9314
            gm_to_l1_nd2nz(slot_690, view_1123, 128, 128, 128, 640); // #9315
            const GMTensor<uint8_t> view_1124 = w_down_s[(((flat_e_l * 10240) + 5120) + 8)]; // #9316
            gm_to_l1_mx_scale_nd2nz(slot_691, view_1124, 128, 8, 40); // #9317
            ev_w2_ready.set(); // #9318
            ev_l0ah1_ready.wait(); // #9319
            ev_l0b2_ready.wait(); // #9320
            mmad_mx(l0c0, l0a_d_6, l0b_d2_6, 128, 128, 256, false); // #9321
            ev_l0b2_valid.set(); // #9322
            ev_w2_ready.wait(); // #9323
            ev_l0b3_valid.wait(); // #9324
            const Tensor<uint8_t, Position::L1> view_1125 = l1_w2.slot[0]; // #9325
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1126 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #9326
            l1_to_l0_mx<false>(l0b_d3_6, view_1126, slot_691, 128, 256, 128, 256); // #9327
            ev_w2_valid.set(); // #9328
            ev_l0b3_ready.set(); // #9329
            ev_l0b3_ready.wait(); // #9330
            mmad_mx(l0c1, l0a_d_6, l0b_d3_6, 128, 128, 256, false); // #9331
            ev_l0ah1_valid.set(); // #9332
            ev_l0b3_valid.set(); // #9333
            const Tensor<uint8_t, Position::L1> slot_695 = sh_l1_w0.slot[0]; // #9334
            const Tensor<uint8_t, Position::L1> slot_696 = sh_l1_ws0.slot[0]; // #9335
            const Tensor<uint8_t, Position::L1> slot_697 = sh_l1_w0.slot[1]; // #9336
            const Tensor<uint8_t, Position::L1> slot_698 = sh_l1_ws0.slot[1]; // #9337
            const Tensor<uint8_t, Position::L1> slot_699 = sh_l1_w1.slot[0]; // #9338
            const Tensor<uint8_t, Position::L1> slot_700 = sh_l1_ws1.slot[0]; // #9339
            const Tensor<uint8_t, Position::L1> slot_701 = sh_l1_w1.slot[1]; // #9340
            const Tensor<uint8_t, Position::L1> slot_702 = sh_l1_ws1.slot[1]; // #9341
            if (cmp_231) { // #9348
                set_constant_to_l1(slot_695, (uint8_t)((uint8_t)(0)), 1024); // #9343
                set_constant_to_l1(slot_696, (uint8_t)((uint8_t)(0)), 64); // #9344
                set_constant_to_l1(slot_697, (uint8_t)((uint8_t)(0)), 1024); // #9345
                set_constant_to_l1(slot_698, (uint8_t)((uint8_t)(0)), 64); // #9346
                PipeBarrier<PIPE_MTE2>(); // #9347
            }
            const int32_t add_684 = h_row_base_l + 512; // #9349
            const GMTensor<uint8_t> view_1127 = h_ws[(add_684 * 128)]; // #9353
            gm_to_l1_nd2nz(slot_695, view_1127, vm0_l, 128, 128, 128); // #9354
            const GMTensor<uint8_t> view_1128 = h_scale_ws[(add_684 * 8)]; // #9359
            gm_to_l1_mx_scale_nd2nz(slot_696, view_1128, vm0_l, 8, 8); // #9360
            const int32_t add_690 = h_row_base_l + 768; // #9361
            const GMTensor<uint8_t> view_1129 = h_ws[(add_690 * 128)]; // #9365
            gm_to_l1_nd2nz(slot_697, view_1129, vm0_l, 128, 128, 128); // #9366
            const GMTensor<uint8_t> view_1130 = h_scale_ws[(add_690 * 8)]; // #9371
            gm_to_l1_mx_scale_nd2nz(slot_698, view_1130, vm0_l, 8, 8); // #9372
            if (cmp_232) { // #9413
                if (vm1_l < 128) { // #9374 #9380
                    set_constant_to_l1(slot_699, (uint8_t)((uint8_t)(0)), 1024); // #9375
                    set_constant_to_l1(slot_700, (uint8_t)((uint8_t)(0)), 64); // #9376
                    set_constant_to_l1(slot_701, (uint8_t)((uint8_t)(0)), 1024); // #9377
                    set_constant_to_l1(slot_702, (uint8_t)((uint8_t)(0)), 64); // #9378
                    PipeBarrier<PIPE_MTE2>(); // #9379
                }
                const int32_t add_697 = add_684 + 128; // #9382
                const GMTensor<uint8_t> view_1131 = h_ws[(add_697 * 128)]; // #9387
                gm_to_l1_nd2nz(slot_699, view_1131, vm1_l, 128, 128, 128); // #9388
                const GMTensor<uint8_t> view_1132 = h_scale_ws[(add_697 * 8)]; // #9395
                gm_to_l1_mx_scale_nd2nz(slot_700, view_1132, vm1_l, 8, 8); // #9396
                const int32_t add_707 = add_690 + 128; // #9398
                const GMTensor<uint8_t> view_1133 = h_ws[(add_707 * 128)]; // #9403
                gm_to_l1_nd2nz(slot_701, view_1133, vm1_l, 128, 128, 128); // #9404
                const GMTensor<uint8_t> view_1134 = h_scale_ws[(add_707 * 8)]; // #9411
                gm_to_l1_mx_scale_nd2nz(slot_702, view_1134, vm1_l, 8, 8); // #9412
            }
            ev_hl1_ready.set(); // #9414
            ev_hl1_ready.wait(); // #9415
            const Tensor<uint8_t, Position::L1> slot_703 = sh_l1_w0.slot[0]; // #9416
            const Tensor<uint8_t, Position::L1> slot_704 = sh_l1_ws0.slot[0]; // #9417
            const Tensor<uint8_t, Position::L1> slot_705 = l1_w2.slot[0]; // #9418
            const Tensor<uint8_t, Position::L1> slot_706 = l1_w2s.slot[0]; // #9419
            const Tensor<uint8_t, Position::L0A> slot_707 = l0a_h.slot[0]; // #9420
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_d_7 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #9421
            const Tensor<uint8_t, Position::L0B> slot_708 = l0b_raw.slot[2]; // #9422
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d2_7 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #9423
            const Tensor<uint8_t, Position::L0B> slot_709 = l0b_raw.slot[3]; // #9424
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d3_7 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #9425
            ev_l0ah0_valid.wait(); // #9426
            const Tensor<uint8_t, Position::L1> view_1135 = sh_l1_w0.slot[0]; // #9427
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1136 = sh_l1_w0.slot[0].as<fp4x2_e2m1_t>(); // #9428
            l1_to_l0_mx<false>(l0a_d_7, view_1136, slot_704, 128, 256, 128, 256); // #9429
            ev_l0ah0_ready.set(); // #9430
            ev_w2_valid.wait(); // #9431
            const GMTensor<uint8_t> view_1137 = w_down_q[((flat_e_l * 163840) + 256)]; // #9432
            gm_to_l1_nd2nz(slot_705, view_1137, 128, 128, 128, 640); // #9433
            const GMTensor<uint8_t> view_1138 = w_down_s[((flat_e_l * 10240) + 16)]; // #9434
            gm_to_l1_mx_scale_nd2nz(slot_706, view_1138, 128, 8, 40); // #9435
            ev_w2_ready.set(); // #9436
            ev_w2_ready.wait(); // #9437
            ev_l0b2_valid.wait(); // #9438
            const Tensor<uint8_t, Position::L1> view_1139 = l1_w2.slot[0]; // #9439
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1140 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #9440
            l1_to_l0_mx<false>(l0b_d2_7, view_1140, slot_706, 128, 256, 128, 256); // #9441
            ev_w2_valid.set(); // #9442
            ev_l0b2_ready.set(); // #9443
            ev_w2_valid.wait(); // #9444
            const GMTensor<uint8_t> view_1141 = w_down_q[(((flat_e_l * 163840) + 81920) + 256)]; // #9445
            gm_to_l1_nd2nz(slot_705, view_1141, 128, 128, 128, 640); // #9446
            const GMTensor<uint8_t> view_1142 = w_down_s[(((flat_e_l * 10240) + 5120) + 16)]; // #9447
            gm_to_l1_mx_scale_nd2nz(slot_706, view_1142, 128, 8, 40); // #9448
            ev_w2_ready.set(); // #9449
            ev_l0ah0_ready.wait(); // #9450
            ev_l0b2_ready.wait(); // #9451
            mmad_mx(l0c0, l0a_d_7, l0b_d2_7, 128, 128, 256, false); // #9452
            ev_l0b2_valid.set(); // #9453
            ev_w2_ready.wait(); // #9454
            ev_l0b3_valid.wait(); // #9455
            const Tensor<uint8_t, Position::L1> view_1143 = l1_w2.slot[0]; // #9456
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1144 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #9457
            l1_to_l0_mx<false>(l0b_d3_7, view_1144, slot_706, 128, 256, 128, 256); // #9458
            ev_w2_valid.set(); // #9459
            ev_l0b3_ready.set(); // #9460
            ev_l0b3_ready.wait(); // #9461
            mmad_mx(l0c1, l0a_d_7, l0b_d3_7, 128, 128, 256, false); // #9462
            ev_l0ah0_valid.set(); // #9463
            ev_l0b3_valid.set(); // #9464
            const Tensor<uint8_t, Position::L1> slot_710 = sh_l1_w0.slot[1]; // #9465
            const Tensor<uint8_t, Position::L1> slot_711 = sh_l1_ws0.slot[1]; // #9466
            const Tensor<uint8_t, Position::L1> slot_712 = l1_w2.slot[0]; // #9467
            const Tensor<uint8_t, Position::L1> slot_713 = l1_w2s.slot[0]; // #9468
            const Tensor<uint8_t, Position::L0A> slot_714 = l0a_h.slot[1]; // #9469
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_d_8 = l0a_h.slot[1].as<fp4x2_e2m1_t>(); // #9470
            const Tensor<uint8_t, Position::L0B> slot_715 = l0b_raw.slot[2]; // #9471
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d2_8 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #9472
            const Tensor<uint8_t, Position::L0B> slot_716 = l0b_raw.slot[3]; // #9473
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d3_8 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #9474
            ev_l0ah1_valid.wait(); // #9475
            const Tensor<uint8_t, Position::L1> view_1145 = sh_l1_w0.slot[1]; // #9476
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1146 = sh_l1_w0.slot[1].as<fp4x2_e2m1_t>(); // #9477
            l1_to_l0_mx<false>(l0a_d_8, view_1146, slot_711, 128, 256, 128, 256); // #9478
            ev_l0ah1_ready.set(); // #9479
            ev_w2_valid.wait(); // #9480
            const GMTensor<uint8_t> view_1147 = w_down_q[((flat_e_l * 163840) + 384)]; // #9481
            gm_to_l1_nd2nz(slot_712, view_1147, 128, 128, 128, 640); // #9482
            const GMTensor<uint8_t> view_1148 = w_down_s[((flat_e_l * 10240) + 24)]; // #9483
            gm_to_l1_mx_scale_nd2nz(slot_713, view_1148, 128, 8, 40); // #9484
            ev_w2_ready.set(); // #9485
            ev_w2_ready.wait(); // #9486
            ev_l0b2_valid.wait(); // #9487
            const Tensor<uint8_t, Position::L1> view_1149 = l1_w2.slot[0]; // #9488
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1150 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #9489
            l1_to_l0_mx<false>(l0b_d2_8, view_1150, slot_713, 128, 256, 128, 256); // #9490
            ev_w2_valid.set(); // #9491
            ev_l0b2_ready.set(); // #9492
            ev_w2_valid.wait(); // #9493
            const GMTensor<uint8_t> view_1151 = w_down_q[(((flat_e_l * 163840) + 81920) + 384)]; // #9494
            gm_to_l1_nd2nz(slot_712, view_1151, 128, 128, 128, 640); // #9495
            const GMTensor<uint8_t> view_1152 = w_down_s[(((flat_e_l * 10240) + 5120) + 24)]; // #9496
            gm_to_l1_mx_scale_nd2nz(slot_713, view_1152, 128, 8, 40); // #9497
            ev_w2_ready.set(); // #9498
            ev_l0ah1_ready.wait(); // #9499
            ev_l0b2_ready.wait(); // #9500
            mmad_mx(l0c0, l0a_d_8, l0b_d2_8, 128, 128, 256, false); // #9501
            ev_l0b2_valid.set(); // #9502
            ev_w2_ready.wait(); // #9503
            ev_l0b3_valid.wait(); // #9504
            const Tensor<uint8_t, Position::L1> view_1153 = l1_w2.slot[0]; // #9505
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1154 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #9506
            l1_to_l0_mx<false>(l0b_d3_8, view_1154, slot_713, 128, 256, 128, 256); // #9507
            ev_w2_valid.set(); // #9508
            ev_l0b3_ready.set(); // #9509
            ev_l0b3_ready.wait(); // #9510
            mmad_mx(l0c1, l0a_d_8, l0b_d3_8, 128, 128, 256, false); // #9511
            ev_l0ah1_valid.set(); // #9512
            ev_l0b3_valid.set(); // #9513
            const Tensor<uint8_t, Position::L1> slot_717 = l1_h_c4.slot[0]; // #9514
            const Tensor<uint8_t, Position::L1> slot_718 = l1_hs_c4.slot[0]; // #9515
            const Tensor<uint8_t, Position::L1> slot_719 = l1_h_c4.slot[1]; // #9516
            const Tensor<uint8_t, Position::L1> slot_720 = l1_hs_c4.slot[1]; // #9517
            if (cmp_231) { // #9522
                set_constant_to_l1(slot_717, (uint8_t)((uint8_t)(0)), 512); // #9519
                set_constant_to_l1(slot_718, (uint8_t)((uint8_t)(0)), 32); // #9520
                PipeBarrier<PIPE_MTE2>(); // #9521
            }
            const int32_t add_716 = h_row_base_l + 1024; // #9523
            const GMTensor<uint8_t> view_1155 = h_ws[(add_716 * 128)]; // #9527
            gm_to_l1_nd2nz(slot_717, view_1155, vm0_l, 128, 128, 128); // #9528
            const GMTensor<uint8_t> view_1156 = h_scale_ws[(add_716 * 8)]; // #9533
            gm_to_l1_mx_scale_nd2nz(slot_718, view_1156, vm0_l, 8, 8); // #9534
            if (cmp_232) { // #9557
                if (vm1_l < 128) { // #9536 #9540
                    set_constant_to_l1(slot_719, (uint8_t)((uint8_t)(0)), 512); // #9537
                    set_constant_to_l1(slot_720, (uint8_t)((uint8_t)(0)), 32); // #9538
                    PipeBarrier<PIPE_MTE2>(); // #9539
                }
                const int32_t add_723 = add_716 + 128; // #9542
                const GMTensor<uint8_t> view_1157 = h_ws[(add_723 * 128)]; // #9547
                gm_to_l1_nd2nz(slot_719, view_1157, vm1_l, 128, 128, 128); // #9548
                const GMTensor<uint8_t> view_1158 = h_scale_ws[(add_723 * 8)]; // #9555
                gm_to_l1_mx_scale_nd2nz(slot_720, view_1158, vm1_l, 8, 8); // #9556
            }
            CUBE_READY<PIPE_MTE2>(2); // #9558
            ev_hl1_ready.set(); // #9559
            ev_hl1_ready.wait(); // #9560
            const Tensor<uint8_t, Position::L1> slot_721 = l1_h_c4.slot[0]; // #9561
            const Tensor<uint8_t, Position::L1> slot_722 = l1_hs_c4.slot[0]; // #9562
            const Tensor<uint8_t, Position::L1> slot_723 = l1_w2.slot[0]; // #9563
            const Tensor<uint8_t, Position::L1> slot_724 = l1_w2s.slot[0]; // #9564
            const Tensor<uint8_t, Position::L0A> slot_725 = l0a_h.slot[0]; // #9565
            const Tensor<fp4x2_e2m1_t, Position::L0A> l0a_d_9 = l0a_h.slot[0].as<fp4x2_e2m1_t>(); // #9566
            const Tensor<uint8_t, Position::L0B> slot_726 = l0b_raw.slot[2]; // #9567
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d2_9 = l0b_raw.slot[2].as<fp4x2_e2m1_t>(); // #9568
            const Tensor<uint8_t, Position::L0B> slot_727 = l0b_raw.slot[3]; // #9569
            const Tensor<fp4x2_e2m1_t, Position::L0B> l0b_d3_9 = l0b_raw.slot[3].as<fp4x2_e2m1_t>(); // #9570
            ev_l0ah0_valid.wait(); // #9571
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1159 = l1_h_c4.slot[0].as<fp4x2_e2m1_t>(); // #9572
            l1_to_l0_mx<false>(l0a_d_9, view_1159, slot_722, 128, 256, 128, 256); // #9573
            ev_hl1_valid.set(); // #9574
            ev_l0ah0_ready.set(); // #9575
            ev_w2_valid.wait(); // #9576
            const GMTensor<uint8_t> view_1160 = w_down_q[((flat_e_l * 163840) + 512)]; // #9577
            gm_to_l1_nd2nz(slot_723, view_1160, 128, 128, 128, 640); // #9578
            const GMTensor<uint8_t> view_1161 = w_down_s[((flat_e_l * 10240) + 32)]; // #9579
            gm_to_l1_mx_scale_nd2nz(slot_724, view_1161, 128, 8, 40); // #9580
            ev_w2_ready.set(); // #9581
            ev_w2_ready.wait(); // #9582
            ev_l0b2_valid.wait(); // #9583
            const Tensor<uint8_t, Position::L1> view_1162 = l1_w2.slot[0]; // #9584
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1163 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #9585
            l1_to_l0_mx<false>(l0b_d2_9, view_1163, slot_724, 128, 256, 128, 256); // #9586
            ev_w2_valid.set(); // #9587
            ev_l0b2_ready.set(); // #9588
            ev_w2_valid.wait(); // #9589
            const GMTensor<uint8_t> view_1164 = w_down_q[(((flat_e_l * 163840) + 81920) + 512)]; // #9590
            gm_to_l1_nd2nz(slot_723, view_1164, 128, 128, 128, 640); // #9591
            const GMTensor<uint8_t> view_1165 = w_down_s[(((flat_e_l * 10240) + 5120) + 32)]; // #9592
            gm_to_l1_mx_scale_nd2nz(slot_724, view_1165, 128, 8, 40); // #9593
            ev_w2_ready.set(); // #9594
            ev_l0ah0_ready.wait(); // #9595
            ev_l0b2_ready.wait(); // #9596
            mmad_mx(l0c0, l0a_d_9, l0b_d2_9, 128, 128, 256, false); // #9597
            ev_l0b2_valid.set(); // #9598
            ev_w2_ready.wait(); // #9599
            ev_l0b3_valid.wait(); // #9600
            const Tensor<uint8_t, Position::L1> view_1166 = l1_w2.slot[0]; // #9601
            const Tensor<fp4x2_e2m1_t, Position::L1> view_1167 = l1_w2.slot[0].as<fp4x2_e2m1_t>(); // #9602
            l1_to_l0_mx<false>(l0b_d3_9, view_1167, slot_724, 128, 256, 128, 256); // #9603
            ev_w2_valid.set(); // #9604
            ev_l0b3_ready.set(); // #9605
            ev_l0b3_ready.wait(); // #9606
            mmad_mx(l0c1, l0a_d_9, l0b_d3_9, 128, 128, 256, false); // #9607
            ev_l0ah0_valid.set(); // #9608
            ev_l0b3_valid.set(); // #9609
            ev_c0_ready.set(); // #9610
            ev_c1_ready.set(); // #9611
            ev_c0_ready.wait(); // #9612
            const GMTensor<bfloat16_t> view_1168 = sorted_output[(m0_l * 256)]; // #9615
            l0c_to_gm_nz2nd(view_1168, l0c0, vm0_l, 128, 256, 128, false, 0.0f, 0, false, false, 4); // #9616
            ev_c0_valid.set(); // #9617
            ev_c1_ready.wait(); // #9618
            const GMTensor<bfloat16_t> view_1169 = sorted_output[((m0_l * 256) + 128)]; // #9621
            l0c_to_gm_nz2nd(view_1169, l0c1, vm0_l, 128, 256, 128, false, 0.0f, 0, false, false, 4, 0, false); // #9622
            ev_c1_valid.set(); // #9623
        }
        CUBE_READY<PIPE_FIX>(3); // #9625
    }
    if (my_sh_tiles > 0) { // #9668 #10680
        PipeBarrier<PIPE_ALL>(); // #9669
        int32_t hw2_2b_12_state = 0; // #16187
        set_fixpipe_spr<float, float>(true, false, 0.0f, 0, false, false);
        for (int32_t w_sh_2 = 0; w_sh_2 < n_sh_waves; w_sh_2 += 1) { // #16344
            const int32_t hw2_2b_carry = (int32_t)(hw2_2b_12_state); // #16188
            const int32_t m0_idx_18 = w_sh_2 * 2; // #9670
            const int32_t m1_idx_14 = m0_idx_18 + 1; // #9671
            const int32_t sub_499 = (G - 1) - gid; // #9672 #9673
            const int32_t sh_tid_13 = sub_499 + (m0_idx_18 * G); // #9674 #9675
            const bool cmp_251 = sh_tid_13 < t0_sh; // #9676
            int32_t mod_id_69_state = 0; // #16189
            int32_t row_start_69_state = 0; // #16190
            int32_t vm_70_state = 0; // #16191
            if (cmp_251) { // #9705
                const int32_t row_start_65 = sh_tid_13 * 128; // #9678
                const int32_t vm_66 = Min(128, M0 - row_start_65); // #9679 #9680
                mod_id_69_state = 0; // #16192
                row_start_69_state = row_start_65; // #16193
                vm_70_state = vm_66; // #16194
            } else {
                const bool cmp_252 = sh_tid_13 < (t0_sh + t1_sh); // #9681 #9682
                int32_t mod_id_68_state = 0; // #16195
                int32_t row_start_68_state = 0; // #16196
                int32_t vm_69_state = 0; // #16197
                if (cmp_252) { // #9702
                    const int32_t local_t_26 = sh_tid_13 - t0_sh; // #9684
                    const int32_t row_start_66 = M0 + (local_t_26 * 128); // #9685 #9686
                    const int32_t vm_67 = Min(128, (M0 + M1) - row_start_66); // #9687 #9688 #9689
                    mod_id_68_state = 1; // #16198
                    row_start_68_state = row_start_66; // #16199
                    vm_69_state = vm_67; // #16200
                } else {
                    const int32_t local_t_27 = (sh_tid_13 - t0_sh) - t1_sh; // #9691 #9692
                    const int32_t add_740 = M0 + M1; // #9693
                    const int32_t row_start_67 = add_740 + (local_t_27 * 128); // #9694 #9695
                    const int32_t vm_68 = Min(128, (add_740 + M2) - row_start_67); // #9697 #9698 #9699
                    mod_id_68_state = 2; // #16201
                    row_start_68_state = row_start_67; // #16202
                    vm_69_state = vm_68; // #16203
                }
                const int32_t mod_id_68 = (int32_t)(mod_id_68_state); // #16204
                const int32_t row_start_68 = (int32_t)(row_start_68_state); // #16205
                const int32_t vm_69 = (int32_t)(vm_69_state); // #16206
                mod_id_69_state = mod_id_68; // #16207
                row_start_69_state = row_start_68; // #16208
                vm_70_state = vm_69; // #16209
            }
            const int32_t mod_id_69 = (int32_t)(mod_id_69_state); // #16210
            const int32_t row_start_69 = (int32_t)(row_start_69_state); // #16211
            const int32_t vm_70 = (int32_t)(vm_70_state); // #16212
            const bool cmp_253 = m1_idx_14 < my_sh_tiles; // #9710
            int32_t can_pair_17_state = 0; // #16213
            int32_t row_start1_3_state = 0; // #16214
            int32_t vm_sh1_5_state = 0; // #16215
            if (cmp_253) { // #9757
                const int32_t sh_tid_14 = sub_499 + (m1_idx_14 * G); // #9713 #9714
                const bool cmp_254 = sh_tid_14 < t0_sh; // #9715
                int32_t mod_id_74_state = 0; // #16216
                int32_t row_start_74_state = 0; // #16217
                int32_t vm_75_state = 0; // #16218
                if (cmp_254) { // #9744
                    const int32_t row_start_70 = sh_tid_14 * 128; // #9717
                    const int32_t vm_71 = Min(128, M0 - row_start_70); // #9718 #9719
                    mod_id_74_state = 0; // #16219
                    row_start_74_state = row_start_70; // #16220
                    vm_75_state = vm_71; // #16221
                } else {
                    const bool cmp_255 = sh_tid_14 < (t0_sh + t1_sh); // #9720 #9721
                    int32_t mod_id_73_state = 0; // #16222
                    int32_t row_start_73_state = 0; // #16223
                    int32_t vm_74_state = 0; // #16224
                    if (cmp_255) { // #9741
                        const int32_t local_t_28 = sh_tid_14 - t0_sh; // #9723
                        const int32_t row_start_71 = M0 + (local_t_28 * 128); // #9724 #9725
                        const int32_t vm_72 = Min(128, (M0 + M1) - row_start_71); // #9726 #9727 #9728
                        mod_id_73_state = 1; // #16225
                        row_start_73_state = row_start_71; // #16226
                        vm_74_state = vm_72; // #16227
                    } else {
                        const int32_t local_t_29 = (sh_tid_14 - t0_sh) - t1_sh; // #9730 #9731
                        const int32_t add_745 = M0 + M1; // #9732
                        const int32_t row_start_72 = add_745 + (local_t_29 * 128); // #9733 #9734
                        const int32_t vm_73 = Min(128, (add_745 + M2) - row_start_72); // #9736 #9737 #9738
                        mod_id_73_state = 2; // #16228
                        row_start_73_state = row_start_72; // #16229
                        vm_74_state = vm_73; // #16230
                    }
                    const int32_t mod_id_73 = (int32_t)(mod_id_73_state); // #16231
                    const int32_t row_start_73 = (int32_t)(row_start_73_state); // #16232
                    const int32_t vm_74 = (int32_t)(vm_74_state); // #16233
                    mod_id_74_state = mod_id_73; // #16234
                    row_start_74_state = row_start_73; // #16235
                    vm_75_state = vm_74; // #16236
                }
                const int32_t mod_id_74 = (int32_t)(mod_id_74_state); // #16237
                const int32_t row_start_74 = (int32_t)(row_start_74_state); // #16238
                const int32_t vm_75 = (int32_t)(vm_75_state); // #16239
                const bool cmp_256 = has_mod == 0; // #9745
                int32_t can_pair_16_state = 0; // #16240
                if (cmp_256) { // #9754
                    can_pair_16_state = 1; // #16241
                } else {
                    const bool cmp_257 = mod_id_69 == mod_id_74; // #9747
                    int32_t can_pair_15_state = 0; // #16242
                    if (cmp_257) { // #9751
                        can_pair_15_state = 1; // #16243
                    } else {
                        can_pair_15_state = 0; // #16244
                    }
                    can_pair_16_state = (int32_t)(can_pair_15_state); // #16245 #16246
                }
                can_pair_17_state = (int32_t)(can_pair_16_state); // #16247 #16248
                row_start1_3_state = row_start_74; // #16249
                vm_sh1_5_state = vm_75; // #16250
            } else {
                can_pair_17_state = 0; // #16251
                row_start1_3_state = 0; // #16252
                vm_sh1_5_state = 0; // #16253
            }
            const int32_t can_pair_17 = (int32_t)(can_pair_17_state); // #16254
            const int32_t row_start1_3 = (int32_t)(row_start1_3_state); // #16255
            const int32_t vm_sh1_5 = (int32_t)(vm_sh1_5_state); // #16256
            const bool cmp_258 = can_pair_17 != 0; // #9758
            int32_t hw2_2b_11_state = 0; // #16257
            if (cmp_258) { // #10677
                const int32_t mul_228 = gid * M_max; // #9759
                const int32_t h_base0_1 = (mul_228 + m0_idx_18) * n_sh_h_chunks; // #9760 #9761
                const int32_t h_base1_1 = (mul_228 + m1_idx_14) * n_sh_h_chunks; // #9763 #9764
                int32_t hw2_2b_4_state = hw2_2b_carry; // #16258
                for (int32_t np_idx = 0; np_idx < 12; np_idx += 1) { // #16282
                    const int32_t hw2_2b_carry_1 = (int32_t)(hw2_2b_4_state); // #16259
                    const int32_t col0 = np_idx * 256; // #9765
                    const int32_t col1 = col0 + 128; // #9766
                    ev_w1_g_valid.wait(); // #9767
                    const Tensor<uint8_t, Position::L1> slot_728 = l1_h_c4.slot[0]; // #9768
                    const Tensor<uint8_t, Position::L1> slot_729 = l1_w1.slot[0]; // #9769
                    const GMTensor<uint8_t> view_1174 = w_sh_fc2_s[(col0 * 40)]; // #9772
                    gm_to_l1_mx_scale_nd2nz(slot_728, view_1174, 128, 40, 40); // #9773
                    const GMTensor<uint8_t> view_1175 = w_sh_fc2_s[(col1 * 40)]; // #9776
                    gm_to_l1_mx_scale_nd2nz(slot_729, view_1175, 128, 40, 40); // #9777
                    if (has_mod != 0) { // #9778 #9789
                        const Tensor<uint8_t, Position::L1> slot_730 = l1_h_c4.slot[1]; // #9779
                        const Tensor<uint8_t, Position::L1> slot_731 = l1_w1.slot[1]; // #9780
                        const GMTensor<uint8_t> view_1176 = w_mod_fc2_s[((mod_id_69 * 122880) + (col0 * 40))]; // #9783
                        gm_to_l1_mx_scale_nd2nz(slot_730, view_1176, 128, 40, 40); // #9784
                        const GMTensor<uint8_t> view_1177 = w_mod_fc2_s[((mod_id_69 * 122880) + (col1 * 40))]; // #9787
                        gm_to_l1_mx_scale_nd2nz(slot_731, view_1177, 128, 40, 40); // #9788
                    }
                    ev_hw2_valid.wait(); // #9792
                    if (vm_70 < 128) { // #9793 #9799
                        const Tensor<uint8_t, Position::L1> slot_732 = sh_l1_a0.get(hw2_2b_carry_1); // #9794
                        set_constant_to_l1(slot_732, (uint8_t)((uint8_t)(0)), 1024); // #9795
                        const Tensor<uint8_t, Position::L1> slot_733 = sh_l1_as0.get(hw2_2b_carry_1); // #9796
                        set_constant_to_l1(slot_733, (uint8_t)((uint8_t)(0)), 64); // #9797
                        PipeBarrier<PIPE_MTE2>(); // #9798
                    }
                    const Tensor<uint8_t, Position::L1> slot_734 = sh_l1_a0.get(hw2_2b_carry_1); // #9800
                    const GMTensor<uint8_t> view_1178 = sh_h_ws[(h_base0_1 * 32768)]; // #9801
                    gm_to_l1_nd2nz(slot_734, view_1178, vm_70, 256, 128, 256); // #9802
                    const Tensor<uint8_t, Position::L1> slot_735 = sh_l1_as0.get(hw2_2b_carry_1); // #9803
                    const GMTensor<uint8_t> view_1179 = sh_scale_ws[(h_base0_1 * 1024)]; // #9804
                    gm_to_l1_mx_scale_nd2nz(slot_735, view_1179, vm_70, 8, 8); // #9805
                    if (vm_sh1_5 < 128) { // #9806 #9812
                        const Tensor<uint8_t, Position::L1> slot_736 = sh_l1_a1.get(hw2_2b_carry_1); // #9807
                        set_constant_to_l1(slot_736, (uint8_t)((uint8_t)(0)), 1024); // #9808
                        const Tensor<uint8_t, Position::L1> slot_737 = sh_l1_as1.get(hw2_2b_carry_1); // #9809
                        set_constant_to_l1(slot_737, (uint8_t)((uint8_t)(0)), 64); // #9810
                        PipeBarrier<PIPE_MTE2>(); // #9811
                    }
                    const Tensor<uint8_t, Position::L1> slot_738 = sh_l1_a1.get(hw2_2b_carry_1); // #9813
                    const GMTensor<uint8_t> view_1180 = sh_h_ws[(h_base1_1 * 32768)]; // #9814
                    gm_to_l1_nd2nz(slot_738, view_1180, vm_sh1_5, 256, 128, 256); // #9815
                    const Tensor<uint8_t, Position::L1> slot_739 = sh_l1_as1.get(hw2_2b_carry_1); // #9816
                    const GMTensor<uint8_t> view_1181 = sh_scale_ws[(h_base1_1 * 1024)]; // #9817
                    gm_to_l1_mx_scale_nd2nz(slot_739, view_1181, vm_sh1_5, 8, 8); // #9818
                    const Tensor<uint8_t, Position::L1> slot_740 = sh_l1_w0.get(hw2_2b_carry_1); // #9819
                    const Tensor<uint8_t, Position::L1> slot_741 = sh_l1_w1.get(hw2_2b_carry_1); // #9820
                    const GMTensor<uint8_t> view_1182 = w_sh_fc2_q[(col0 * 1280)]; // #9823
                    gm_to_l1_nd2nz(slot_740, view_1182, 128, 256, 128, 1280); // #9824
                    const GMTensor<uint8_t> view_1183 = w_sh_fc2_q[(col1 * 1280)]; // #9827
                    gm_to_l1_nd2nz(slot_741, view_1183, 128, 256, 128, 1280); // #9828
                    ev_hw2_ready.set(); // #9829
                    ev_c0_valid.wait(); // #9830
                    ev_c1_valid.wait(); // #9831
                    ev_c2_valid.wait(); // #9832
                    ev_c3_valid.wait(); // #9833
                    const int32_t sub_516 = n_sh_h_chunks + -1; // #9834
                    int32_t hw2_2b_2_state = hw2_2b_carry_1; // #16260
                    for (int32_t kp = 0; kp < sub_516; kp += 1) { // #16275
                        const int32_t hw2_2b_carry_2 = (int32_t)(hw2_2b_2_state); // #16261
                        const int32_t add_756 = kp + 1; // #9835
                        const int32_t add_757 = hw2_2b_carry_2 + 1; // #9836
                        const int32_t h_slot0_1 = h_base0_1 + add_756; // #9837
                        const int32_t h_slot1_1 = h_base1_1 + add_756; // #9838
                        ev_hw2_valid.wait(); // #9839
                        if (vm_70 < 128) { // #9840 #9846
                            const Tensor<uint8_t, Position::L1> slot_742 = sh_l1_a0.get(add_757); // #9841
                            set_constant_to_l1(slot_742, (uint8_t)((uint8_t)(0)), 1024); // #9842
                            const Tensor<uint8_t, Position::L1> slot_743 = sh_l1_as0.get(add_757); // #9843
                            set_constant_to_l1(slot_743, (uint8_t)((uint8_t)(0)), 64); // #9844
                            PipeBarrier<PIPE_MTE2>(); // #9845
                        }
                        const Tensor<uint8_t, Position::L1> slot_744 = sh_l1_a0.get(add_757); // #9847
                        const GMTensor<uint8_t> view_1184 = sh_h_ws[(h_slot0_1 * 32768)]; // #9848
                        gm_to_l1_nd2nz(slot_744, view_1184, vm_70, 256, 128, 256); // #9849
                        const Tensor<uint8_t, Position::L1> slot_745 = sh_l1_as0.get(add_757); // #9850
                        const GMTensor<uint8_t> view_1185 = sh_scale_ws[(h_slot0_1 * 1024)]; // #9851
                        gm_to_l1_mx_scale_nd2nz(slot_745, view_1185, vm_70, 8, 8); // #9852
                        if (vm_sh1_5 < 128) { // #9853 #9859
                            const Tensor<uint8_t, Position::L1> slot_746 = sh_l1_a1.get(add_757); // #9854
                            set_constant_to_l1(slot_746, (uint8_t)((uint8_t)(0)), 1024); // #9855
                            const Tensor<uint8_t, Position::L1> slot_747 = sh_l1_as1.get(add_757); // #9856
                            set_constant_to_l1(slot_747, (uint8_t)((uint8_t)(0)), 64); // #9857
                            PipeBarrier<PIPE_MTE2>(); // #9858
                        }
                        const Tensor<uint8_t, Position::L1> slot_748 = sh_l1_a1.get(add_757); // #9860
                        const GMTensor<uint8_t> view_1186 = sh_h_ws[(h_slot1_1 * 32768)]; // #9861
                        gm_to_l1_nd2nz(slot_748, view_1186, vm_sh1_5, 256, 128, 256); // #9862
                        const Tensor<uint8_t, Position::L1> slot_749 = sh_l1_as1.get(add_757); // #9863
                        const GMTensor<uint8_t> view_1187 = sh_scale_ws[(h_slot1_1 * 1024)]; // #9864
                        gm_to_l1_mx_scale_nd2nz(slot_749, view_1187, vm_sh1_5, 8, 8); // #9865
                        const Tensor<uint8_t, Position::L1> slot_750 = sh_l1_w0.get(add_757); // #9866
                        const Tensor<uint8_t, Position::L1> slot_751 = sh_l1_w1.get(add_757); // #9867
                        if (add_756 < 5) { // #9868 #9896
                            const int32_t k_off_2 = add_756 * 256; // #9869
                            const GMTensor<uint8_t> view_1188 = w_sh_fc2_q[((col0 * 1280) + k_off_2)]; // #9874
                            gm_to_l1_nd2nz(slot_750, view_1188, 128, 256, 128, 1280); // #9875
                            const GMTensor<uint8_t> view_1189 = w_sh_fc2_q[((col1 * 1280) + k_off_2)]; // #9880
                            gm_to_l1_nd2nz(slot_751, view_1189, 128, 256, 128, 1280); // #9881
                        } else {
                            const int32_t sub_521 = kp + -4; // #9882
                            const int32_t k_off_3 = sub_521 * 256; // #9883
                            const GMTensor<uint8_t> view_1190 =
                                w_mod_fc2_q[(((mod_id_69 * 3932160) + (col0 * 1280)) + k_off_3)]; // #9888
                            gm_to_l1_nd2nz(slot_750, view_1190, 128, 256, 128, 1280); // #9889
                            const GMTensor<uint8_t> view_1191 =
                                w_mod_fc2_q[(((mod_id_69 * 3932160) + (col1 * 1280)) + k_off_3)]; // #9894
                            gm_to_l1_nd2nz(slot_751, view_1191, 128, 256, 128, 1280); // #9895
                        }
                        ev_hw2_ready.set(); // #9897
                        const bool cmp_265 = kp == 0; // #9898
                        int32_t is_first_2b_2_state = 0; // #16262
                        if (cmp_265) { // #9903
                            is_first_2b_2_state = 1; // #16263
                        } else {
                            is_first_2b_2_state = 0; // #16264
                        }
                        const int32_t is_first_2b_2 = (int32_t)(is_first_2b_2_state); // #16265
                        const bool cmp_266 = kp >= 5; // #9905
                        int32_t fc2_half_2_state = 0; // #16266
                        int32_t kp_loc_1_state = 0; // #16267
                        if (cmp_266) { // #9910
                            const int32_t kp_loc = kp + -5; // #9907
                            fc2_half_2_state = 1; // #16268
                            kp_loc_1_state = kp_loc; // #16269
                        } else {
                            fc2_half_2_state = 0; // #16270
                            kp_loc_1_state = kp; // #16271
                        }
                        const int32_t fc2_half_2 = (int32_t)(fc2_half_2_state); // #16272
                        const int32_t kp_loc_1 = (int32_t)(kp_loc_1_state); // #16273
                        const Tensor<uint8_t, Position::L1> slot_752 = sh_l1_a0.get(hw2_2b_carry_2); // #9911
                        const Tensor<uint8_t, Position::L1> slot_753 = sh_l1_as0.get(hw2_2b_carry_2); // #9912
                        const Tensor<uint8_t, Position::L1> slot_754 = sh_l1_a1.get(hw2_2b_carry_2); // #9913
                        const Tensor<uint8_t, Position::L1> slot_755 = sh_l1_as1.get(hw2_2b_carry_2); // #9914
                        const Tensor<uint8_t, Position::L1> slot_756 = sh_l1_w0.get(hw2_2b_carry_2); // #9915
                        const Tensor<uint8_t, Position::L1> slot_757 = l1_h_c4.slot[fc2_half_2]; // #9916
                        const Tensor<uint8_t, Position::L1> slot_758 = sh_l1_w1.get(hw2_2b_carry_2); // #9917
                        const Tensor<uint8_t, Position::L1> slot_759 = l1_w1.slot[fc2_half_2]; // #9918
                        const int32_t mul_230 = kp_loc_1 * 128; // #9919
                        const Tensor<uint8_t, Position::L0A> slot_760 = l0a_h.slot[0]; // #9920
                        const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_20 = l0a_h.slot[0].as<fp8_e4m3fn_t>(); // #9921
                        const Tensor<uint8_t, Position::L0A> slot_761 = l0a_h.slot[1]; // #9922
                        const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_20 = l0a_h.slot[1].as<fp8_e4m3fn_t>(); // #9923
                        const Tensor<uint8_t, Position::L0B> slot_762 = l0b_raw.slot[0]; // #9924
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_4 = l0b_raw.slot[0].as<fp8_e4m3fn_t>(); // #9925
                        const Tensor<uint8_t, Position::L0B> slot_763 = l0b_raw.slot[1]; // #9926
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_4 = l0b_raw.slot[1].as<fp8_e4m3fn_t>(); // #9927
                        const Tensor<uint8_t, Position::L0B> slot_764 = l0b_raw.slot[2]; // #9928
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_16 = l0b_raw.slot[2].as<fp8_e4m3fn_t>(); // #9929
                        const Tensor<uint8_t, Position::L0B> slot_765 = l0b_raw.slot[3]; // #9930
                        const Tensor<fp8_e4m3fn_t, Position::L0B> l0b3_16 = l0b_raw.slot[3].as<fp8_e4m3fn_t>(); // #9931
                        ev_hw2_ready.wait(); // #9932
                        ev_l0b0_valid.wait(); // #9933
                        const Tensor<uint8_t, Position::L1> view_1192 = sh_l1_w0.get(hw2_2b_carry_2); // #9934
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_1193 =
                            sh_l1_w0.get(hw2_2b_carry_2).as<fp8_e4m3fn_t>(); // #9935
                        l1_to_l0_mx<false>(l0b0_4, view_1193, slot_757[mul_230], 128, 1280, 128, 128); // #9936
                        ev_l0b0_ready.set(); // #9937
                        ev_l0b1_valid.wait(); // #9938
                        const Tensor<uint8_t, Position::L1> view_1194 = sh_l1_w1.get(hw2_2b_carry_2); // #9939
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_1195 =
                            sh_l1_w1.get(hw2_2b_carry_2).as<fp8_e4m3fn_t>(); // #9940
                        l1_to_l0_mx<false>(l0b1_4, view_1195, slot_759[mul_230], 128, 1280, 128, 128); // #9941
                        ev_l0b1_ready.set(); // #9942
                        ev_l0ah0_valid.wait(); // #9943
                        const Tensor<uint8_t, Position::L1> view_1196 = sh_l1_a0.get(hw2_2b_carry_2); // #9944
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_1197 =
                            sh_l1_a0.get(hw2_2b_carry_2).as<fp8_e4m3fn_t>(); // #9945
                        l1_to_l0_mx<false>(l0a0_20, view_1197, slot_753, 128, 256, 128, 128); // #9946
                        ev_l0ah0_ready.set(); // #9947
                        ev_l0ah1_valid.wait(); // #9948
                        const Tensor<uint8_t, Position::L1> view_1198 = sh_l1_a1.get(hw2_2b_carry_2); // #9949
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_1199 =
                            sh_l1_a1.get(hw2_2b_carry_2).as<fp8_e4m3fn_t>(); // #9950
                        l1_to_l0_mx<false>(l0a1_20, view_1199, slot_755, 128, 256, 128, 128); // #9951
                        ev_l0ah1_ready.set(); // #9952
                        ev_l0ah0_ready.wait(); // #9953
                        ev_l0b0_ready.wait(); // #9954
                        ev_l0b1_ready.wait(); // #9955
                        const bool cmp_267 = is_first_2b_2 != 0; // #9956
                        if (cmp_267) { // #9961
                            mmad_mx(l0c0, l0a0_20, l0b0_4, 128, 128, 128, true); // #9957
                            mmad_mx(l0c1, l0a0_20, l0b1_4, 128, 128, 128, true); // #9958
                        } else {
                            mmad_mx(l0c0, l0a0_20, l0b0_4, 128, 128, 128, false); // #9959
                            mmad_mx(l0c1, l0a0_20, l0b1_4, 128, 128, 128, false); // #9960
                        }
                        ev_l0ah0_valid.set(); // #9962
                        ev_l0b2_valid.wait(); // #9963
                        const Tensor<uint8_t, Position::L1> view_1200 = sh_l1_w0.get(hw2_2b_carry_2)[16384]; // #9964
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_1201 =
                            sh_l1_w0.get(hw2_2b_carry_2).as<fp8_e4m3fn_t>()[16384]; // #9965
                        const int32_t add_766 = mul_230 + 64; // #9966
                        l1_to_l0_mx<false>(l0b2_16, view_1201, slot_757[add_766], 128, 1280, 128, 128); // #9967
                        ev_l0b2_ready.set(); // #9968
                        ev_l0b3_valid.wait(); // #9969
                        const Tensor<uint8_t, Position::L1> view_1202 = sh_l1_w1.get(hw2_2b_carry_2)[16384]; // #9970
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_1203 =
                            sh_l1_w1.get(hw2_2b_carry_2).as<fp8_e4m3fn_t>()[16384]; // #9971
                        l1_to_l0_mx<false>(l0b3_16, view_1203, slot_759[add_766], 128, 1280, 128, 128); // #9973
                        ev_l0b3_ready.set(); // #9974
                        ev_l0ah0_valid.wait(); // #9975
                        const Tensor<uint8_t, Position::L1> view_1204 = sh_l1_a0.get(hw2_2b_carry_2)[16384]; // #9976
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_1205 =
                            sh_l1_a0.get(hw2_2b_carry_2).as<fp8_e4m3fn_t>()[16384]; // #9977
                        l1_to_l0_mx<false>(l0a0_20, view_1205, slot_753[64], 128, 256, 128, 128); // #9978
                        ev_l0ah0_ready.set(); // #9979
                        ev_l0ah1_ready.wait(); // #9980
                        if (cmp_267) { // #9986
                            mmad_mx(l0c2, l0a1_20, l0b0_4, 128, 128, 128, true); // #9982
                            mmad_mx(l0c3, l0a1_20, l0b1_4, 128, 128, 128, true); // #9983
                        } else {
                            mmad_mx(l0c2, l0a1_20, l0b0_4, 128, 128, 128, false); // #9984
                            mmad_mx(l0c3, l0a1_20, l0b1_4, 128, 128, 128, false); // #9985
                        }
                        ev_l0ah1_valid.set(); // #9987
                        ev_l0b0_valid.set(); // #9988
                        ev_l0b1_valid.set(); // #9989
                        ev_l0ah1_valid.wait(); // #9990
                        const Tensor<uint8_t, Position::L1> view_1206 = sh_l1_a1.get(hw2_2b_carry_2)[16384]; // #9991
                        const Tensor<fp8_e4m3fn_t, Position::L1> view_1207 =
                            sh_l1_a1.get(hw2_2b_carry_2).as<fp8_e4m3fn_t>()[16384]; // #9992
                        l1_to_l0_mx<false>(l0a1_20, view_1207, slot_755[64], 128, 256, 128, 128); // #9993
                        ev_hw2_valid.set(); // #9994
                        ev_l0ah1_ready.set(); // #9995
                        ev_l0ah0_ready.wait(); // #9996
                        ev_l0b2_ready.wait(); // #9997
                        ev_l0b3_ready.wait(); // #9998
                        mmad_mx(l0c0, l0a0_20, l0b2_16, 128, 128, 128, false); // #9999
                        mmad_mx(l0c1, l0a0_20, l0b3_16, 128, 128, 128, false); // #10000
                        ev_l0ah0_valid.set(); // #10001
                        ev_l0ah1_ready.wait(); // #10002
                        mmad_mx(l0c2, l0a1_20, l0b2_16, 128, 128, 128, false); // #10003
                        mmad_mx(l0c3, l0a1_20, l0b3_16, 128, 128, 128, false); // #10004
                        ev_l0ah1_valid.set(); // #10005
                        ev_l0b2_valid.set(); // #10006
                        ev_l0b3_valid.set(); // #10007
                        hw2_2b_2_state = add_757; // #16274
                    }
                    const int32_t hw2_2b_2 = (int32_t)(hw2_2b_2_state); // #16276
                    const bool cmp_269 = has_mod != 0; // #10012
                    int32_t fc2_half_l_2_state = 0; // #16277
                    if (cmp_269) { // #10016
                        fc2_half_l_2_state = 1; // #16278
                    } else {
                        fc2_half_l_2_state = 0; // #16279
                    }
                    const int32_t fc2_half_l_2 = (int32_t)(fc2_half_l_2_state); // #16280
                    const Tensor<uint8_t, Position::L1> slot_766 = sh_l1_a0.get(hw2_2b_2); // #10017
                    const Tensor<uint8_t, Position::L1> slot_767 = sh_l1_as0.get(hw2_2b_2); // #10018
                    const Tensor<uint8_t, Position::L1> slot_768 = sh_l1_a1.get(hw2_2b_2); // #10019
                    const Tensor<uint8_t, Position::L1> slot_769 = sh_l1_as1.get(hw2_2b_2); // #10020
                    const Tensor<uint8_t, Position::L1> slot_770 = sh_l1_w0.get(hw2_2b_2); // #10021
                    const Tensor<uint8_t, Position::L1> slot_771 = l1_h_c4.slot[fc2_half_l_2]; // #10022
                    const Tensor<uint8_t, Position::L1> slot_772 = sh_l1_w1.get(hw2_2b_2); // #10023
                    const Tensor<uint8_t, Position::L1> slot_773 = l1_w1.slot[fc2_half_l_2]; // #10024
                    const Tensor<uint8_t, Position::L0A> slot_774 = l0a_h.slot[0]; // #10025
                    const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_21 = l0a_h.slot[0].as<fp8_e4m3fn_t>(); // #10026
                    const Tensor<uint8_t, Position::L0A> slot_775 = l0a_h.slot[1]; // #10027
                    const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_21 = l0a_h.slot[1].as<fp8_e4m3fn_t>(); // #10028
                    const Tensor<uint8_t, Position::L0B> slot_776 = l0b_raw.slot[0]; // #10029
                    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_5 = l0b_raw.slot[0].as<fp8_e4m3fn_t>(); // #10030
                    const Tensor<uint8_t, Position::L0B> slot_777 = l0b_raw.slot[1]; // #10031
                    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_5 = l0b_raw.slot[1].as<fp8_e4m3fn_t>(); // #10032
                    const Tensor<uint8_t, Position::L0B> slot_778 = l0b_raw.slot[2]; // #10033
                    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_17 = l0b_raw.slot[2].as<fp8_e4m3fn_t>(); // #10034
                    const Tensor<uint8_t, Position::L0B> slot_779 = l0b_raw.slot[3]; // #10035
                    const Tensor<fp8_e4m3fn_t, Position::L0B> l0b3_17 = l0b_raw.slot[3].as<fp8_e4m3fn_t>(); // #10036
                    ev_hw2_ready.wait(); // #10037
                    ev_l0b0_valid.wait(); // #10038
                    const Tensor<uint8_t, Position::L1> view_1208 = sh_l1_w0.get(hw2_2b_2); // #10039
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_1209 =
                        sh_l1_w0.get(hw2_2b_2).as<fp8_e4m3fn_t>(); // #10040
                    l1_to_l0_mx<false>(l0b0_5, view_1209, slot_771[512], 128, 1280, 128, 128); // #10041
                    ev_l0b0_ready.set(); // #10042
                    ev_l0b1_valid.wait(); // #10043
                    const Tensor<uint8_t, Position::L1> view_1210 = sh_l1_w1.get(hw2_2b_2); // #10044
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_1211 =
                        sh_l1_w1.get(hw2_2b_2).as<fp8_e4m3fn_t>(); // #10045
                    l1_to_l0_mx<false>(l0b1_5, view_1211, slot_773[512], 128, 1280, 128, 128); // #10046
                    ev_l0b1_ready.set(); // #10047
                    ev_l0ah0_valid.wait(); // #10048
                    const Tensor<uint8_t, Position::L1> view_1212 = sh_l1_a0.get(hw2_2b_2); // #10049
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_1213 =
                        sh_l1_a0.get(hw2_2b_2).as<fp8_e4m3fn_t>(); // #10050
                    l1_to_l0_mx<false>(l0a0_21, view_1213, slot_767, 128, 256, 128, 128); // #10051
                    ev_l0ah0_ready.set(); // #10052
                    ev_l0ah1_valid.wait(); // #10053
                    const Tensor<uint8_t, Position::L1> view_1214 = sh_l1_a1.get(hw2_2b_2); // #10054
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_1215 =
                        sh_l1_a1.get(hw2_2b_2).as<fp8_e4m3fn_t>(); // #10055
                    l1_to_l0_mx<false>(l0a1_21, view_1215, slot_769, 128, 256, 128, 128); // #10056
                    ev_l0ah1_ready.set(); // #10057
                    ev_l0ah0_ready.wait(); // #10058
                    ev_l0b0_ready.wait(); // #10059
                    ev_l0b1_ready.wait(); // #10060
                    mmad_mx(l0c0, l0a0_21, l0b0_5, 128, 128, 128, false); // #10061
                    mmad_mx(l0c1, l0a0_21, l0b1_5, 128, 128, 128, false); // #10062
                    ev_l0ah0_valid.set(); // #10063
                    ev_l0b2_valid.wait(); // #10064
                    const Tensor<uint8_t, Position::L1> view_1216 = sh_l1_w0.get(hw2_2b_2)[16384]; // #10065
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_1217 =
                        sh_l1_w0.get(hw2_2b_2).as<fp8_e4m3fn_t>()[16384]; // #10066
                    l1_to_l0_mx<false>(l0b2_17, view_1217, slot_771[576], 128, 1280, 128, 128); // #10067
                    ev_l0b2_ready.set(); // #10068
                    ev_l0b3_valid.wait(); // #10069
                    const Tensor<uint8_t, Position::L1> view_1218 = sh_l1_w1.get(hw2_2b_2)[16384]; // #10070
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_1219 =
                        sh_l1_w1.get(hw2_2b_2).as<fp8_e4m3fn_t>()[16384]; // #10071
                    l1_to_l0_mx<false>(l0b3_17, view_1219, slot_773[576], 128, 1280, 128, 128); // #10072
                    ev_l0b3_ready.set(); // #10073
                    ev_l0ah0_valid.wait(); // #10074
                    const Tensor<uint8_t, Position::L1> view_1220 = sh_l1_a0.get(hw2_2b_2)[16384]; // #10075
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_1221 =
                        sh_l1_a0.get(hw2_2b_2).as<fp8_e4m3fn_t>()[16384]; // #10076
                    l1_to_l0_mx<false>(l0a0_21, view_1221, slot_767[64], 128, 256, 128, 128); // #10077
                    ev_l0ah0_ready.set(); // #10078
                    ev_l0ah1_ready.wait(); // #10079
                    mmad_mx(l0c2, l0a1_21, l0b0_5, 128, 128, 128, false); // #10080
                    mmad_mx(l0c3, l0a1_21, l0b1_5, 128, 128, 128, false); // #10081
                    ev_l0ah1_valid.set(); // #10082
                    ev_l0b0_valid.set(); // #10083
                    ev_l0b1_valid.set(); // #10084
                    ev_l0ah1_valid.wait(); // #10085
                    const Tensor<uint8_t, Position::L1> view_1222 = sh_l1_a1.get(hw2_2b_2)[16384]; // #10086
                    const Tensor<fp8_e4m3fn_t, Position::L1> view_1223 =
                        sh_l1_a1.get(hw2_2b_2).as<fp8_e4m3fn_t>()[16384]; // #10087
                    l1_to_l0_mx<false>(l0a1_21, view_1223, slot_769[64], 128, 256, 128, 128); // #10088
                    ev_hw2_valid.set(); // #10089
                    ev_l0ah1_ready.set(); // #10090
                    ev_l0ah0_ready.wait(); // #10091
                    ev_l0b2_ready.wait(); // #10092
                    ev_l0b3_ready.wait(); // #10093
                    mmad_mx(l0c0, l0a0_21, l0b2_17, 128, 128, 128, false); // #10094
                    mmad_mx(l0c1, l0a0_21, l0b3_17, 128, 128, 128, false); // #10095
                    ev_l0ah0_valid.set(); // #10096
                    ev_l0ah1_ready.wait(); // #10097
                    mmad_mx(l0c2, l0a1_21, l0b2_17, 128, 128, 128, false); // #10098
                    mmad_mx(l0c3, l0a1_21, l0b3_17, 128, 128, 128, false); // #10099
                    ev_l0ah1_valid.set(); // #10100
                    ev_l0b2_valid.set(); // #10101
                    ev_l0b3_valid.set(); // #10102
                    ev_w1_g_valid.set(); // #10103
                    const int32_t hw2_2b_3 = hw2_2b_2 + 1; // #10104
                    ev_c0_ready.set(); // #10105
                    ev_c1_ready.set(); // #10106
                    ev_c2_ready.set(); // #10107
                    ev_c3_ready.set(); // #10108
                    ev_c0_ready.wait(); // #10109
                    const GMTensor<bfloat16_t> view_1224 = out_shared[((row_start_69 * 3072) + col0)]; // #10114
                    l0c_to_gm_nz2nd(
                        view_1224, l0c0, vm_70, 128, 3072, 128, false, 0.0f, 0, false, false, 4, 0, false); // #10115
                    ev_c0_valid.set(); // #10116
                    ev_c1_ready.wait(); // #10117
                    const GMTensor<bfloat16_t> view_1225 = out_shared[((row_start_69 * 3072) + col1)]; // #10122
                    l0c_to_gm_nz2nd(
                        view_1225, l0c1, vm_70, 128, 3072, 128, false, 0.0f, 0, false, false, 4, 0, false); // #10123
                    ev_c1_valid.set(); // #10124
                    ev_c2_ready.wait(); // #10125
                    const GMTensor<bfloat16_t> view_1226 = out_shared[((row_start1_3 * 3072) + col0)]; // #10130
                    l0c_to_gm_nz2nd(
                        view_1226, l0c2, vm_sh1_5, 128, 3072, 128, false, 0.0f, 0, false, false, 4, 0, false); // #10131
                    ev_c2_valid.set(); // #10132
                    ev_c3_ready.wait(); // #10133
                    const GMTensor<bfloat16_t> view_1227 = out_shared[((row_start1_3 * 3072) + col1)]; // #10138
                    l0c_to_gm_nz2nd(
                        view_1227, l0c3, vm_sh1_5, 128, 3072, 128, false, 0.0f, 0, false, false, 4, 0, false); // #10139
                    ev_c3_valid.set(); // #10140
                    hw2_2b_4_state = hw2_2b_3; // #16281
                }
                hw2_2b_11_state = (int32_t)(hw2_2b_4_state); // #16283 #16284
            } else {
                const int32_t m_end_2 = Min(m0_idx_18 + 2, my_sh_tiles); // #10143 #10144
                const bool cmp_270 = has_mod != 0; // #10146
                int32_t n_fc2_halves_2_state = 0; // #16285
                if (cmp_270) { // #10150
                    n_fc2_halves_2_state = 2; // #16286
                } else {
                    n_fc2_halves_2_state = 1; // #16287
                }
                const int32_t n_fc2_halves_2 = (int32_t)(n_fc2_halves_2_state); // #16288
                int32_t hw2_2b_10_state = hw2_2b_carry; // #16289
                for (int32_t m_idx_2 = m0_idx_18; m_idx_2 < m_end_2; m_idx_2 += 1) { // #16339
                    const int32_t hw2_2b_carry_3 = (int32_t)(hw2_2b_10_state); // #16290
                    const int32_t sh_tid_15 = ((G - 1) - gid) + (m_idx_2 * G); // #10151 #10152 #10153 #10154
                    const bool cmp_271 = sh_tid_15 < t0_sh; // #10155
                    int32_t mod_id_79_state = 0; // #16291
                    int32_t row_start_79_state = 0; // #16292
                    int32_t vm_80_state = 0; // #16293
                    if (cmp_271) { // #10184
                        const int32_t row_start_75 = sh_tid_15 * 128; // #10157
                        const int32_t vm_76 = Min(128, M0 - row_start_75); // #10158 #10159
                        mod_id_79_state = 0; // #16294
                        row_start_79_state = row_start_75; // #16295
                        vm_80_state = vm_76; // #16296
                    } else {
                        const bool cmp_272 = sh_tid_15 < (t0_sh + t1_sh); // #10160 #10161
                        int32_t mod_id_78_state = 0; // #16297
                        int32_t row_start_78_state = 0; // #16298
                        int32_t vm_79_state = 0; // #16299
                        if (cmp_272) { // #10181
                            const int32_t local_t_30 = sh_tid_15 - t0_sh; // #10163
                            const int32_t row_start_76 = M0 + (local_t_30 * 128); // #10164 #10165
                            const int32_t vm_77 = Min(128, (M0 + M1) - row_start_76); // #10166 #10167 #10168
                            mod_id_78_state = 1; // #16300
                            row_start_78_state = row_start_76; // #16301
                            vm_79_state = vm_77; // #16302
                        } else {
                            const int32_t local_t_31 = (sh_tid_15 - t0_sh) - t1_sh; // #10170 #10171
                            const int32_t add_779 = M0 + M1; // #10172
                            const int32_t row_start_77 = add_779 + (local_t_31 * 128); // #10173 #10174
                            const int32_t vm_78 = Min(128, (add_779 + M2) - row_start_77); // #10176 #10177 #10178
                            mod_id_78_state = 2; // #16303
                            row_start_78_state = row_start_77; // #16304
                            vm_79_state = vm_78; // #16305
                        }
                        const int32_t mod_id_78 = (int32_t)(mod_id_78_state); // #16306
                        const int32_t row_start_78 = (int32_t)(row_start_78_state); // #16307
                        const int32_t vm_79 = (int32_t)(vm_79_state); // #16308
                        mod_id_79_state = mod_id_78; // #16309
                        row_start_79_state = row_start_78; // #16310
                        vm_80_state = vm_79; // #16311
                    }
                    const int32_t mod_id_79 = (int32_t)(mod_id_79_state); // #16312
                    const int32_t row_start_79 = (int32_t)(row_start_79_state); // #16313
                    const int32_t vm_80 = (int32_t)(vm_80_state); // #16314
                    const int32_t h_base_1 = ((gid * M_max) + m_idx_2) * n_sh_h_chunks; // #10185 #10186 #10187
                    int32_t hw2_2b_9_state = hw2_2b_carry_3; // #16315
                    for (int32_t nq_idx = 0; nq_idx < 6; nq_idx += 1) { // #16336
                        const int32_t hw2_2b_carry_4 = (int32_t)(hw2_2b_9_state); // #16316
                        const int32_t col0_1 = nq_idx * 512; // #10188
                        const int32_t col1_1 = col0_1 + 128; // #10189
                        const int32_t col2 = col0_1 + 256; // #10190
                        const int32_t col3 = col0_1 + 384; // #10191
                        ev_c0_valid.wait(); // #10192
                        ev_c1_valid.wait(); // #10193
                        ev_c2_valid.wait(); // #10194
                        ev_c3_valid.wait(); // #10195
                        int32_t hw2_2b_8_state = hw2_2b_carry_4; // #16317
                        for (int32_t h_half = 0; h_half < n_fc2_halves_2; h_half += 1) { // #16333
                            const int32_t hw2_2b_carry_5 = (int32_t)(hw2_2b_8_state); // #16318
                            const int32_t kp_base = h_half * 5; // #10196
                            ev_w1_g_valid.wait(); // #10197
                            const Tensor<uint8_t, Position::L1> slot_780 = l1_h_c4.slot[0]; // #10198
                            const Tensor<uint8_t, Position::L1> slot_781 = l1_h_c4.slot[1]; // #10199
                            const bool cmp_273 = h_half == 0; // #10200
                            if (cmp_273) { // #10217
                                const GMTensor<uint8_t> view_1228 = w_sh_fc2_s[(col0_1 * 40)]; // #10203
                                gm_to_l1_mx_scale_nd2nz(slot_780, view_1228, 128, 40, 40); // #10204
                                const GMTensor<uint8_t> view_1229 = w_sh_fc2_s[(col1_1 * 40)]; // #10207
                                gm_to_l1_mx_scale_nd2nz(slot_781, view_1229, 128, 40, 40); // #10208
                            } else {
                                const GMTensor<uint8_t> view_1230 =
                                    w_mod_fc2_s[((mod_id_79 * 122880) + (col0_1 * 40))]; // #10211
                                gm_to_l1_mx_scale_nd2nz(slot_780, view_1230, 128, 40, 40); // #10212
                                const GMTensor<uint8_t> view_1231 =
                                    w_mod_fc2_s[((mod_id_79 * 122880) + (col1_1 * 40))]; // #10215
                                gm_to_l1_mx_scale_nd2nz(slot_781, view_1231, 128, 40, 40); // #10216
                            }
                            const Tensor<uint8_t, Position::L1> slot_782 = l1_w1.slot[0]; // #10218
                            const Tensor<uint8_t, Position::L1> slot_783 = l1_w1.slot[1]; // #10219
                            if (cmp_273) { // #10237
                                const GMTensor<uint8_t> view_1232 = w_sh_fc2_s[(col2 * 40)]; // #10223
                                gm_to_l1_mx_scale_nd2nz(slot_782, view_1232, 128, 40, 40); // #10224
                                const GMTensor<uint8_t> view_1233 = w_sh_fc2_s[(col3 * 40)]; // #10227
                                gm_to_l1_mx_scale_nd2nz(slot_783, view_1233, 128, 40, 40); // #10228
                            } else {
                                const GMTensor<uint8_t> view_1234 =
                                    w_mod_fc2_s[((mod_id_79 * 122880) + (col2 * 40))]; // #10231
                                gm_to_l1_mx_scale_nd2nz(slot_782, view_1234, 128, 40, 40); // #10232
                                const GMTensor<uint8_t> view_1235 =
                                    w_mod_fc2_s[((mod_id_79 * 122880) + (col3 * 40))]; // #10235
                                gm_to_l1_mx_scale_nd2nz(slot_783, view_1235, 128, 40, 40); // #10236
                            }
                            const int32_t h_slot = h_base_1 + kp_base; // #10238
                            ev_hw2_valid.wait(); // #10239
                            if (vm_80 < 128) { // #10240 #10246
                                const Tensor<uint8_t, Position::L1> slot_784 = sh_l1_a0.get(hw2_2b_carry_5); // #10241
                                set_constant_to_l1(slot_784, (uint8_t)((uint8_t)(0)), 1024); // #10242
                                const Tensor<uint8_t, Position::L1> slot_785 = sh_l1_as0.get(hw2_2b_carry_5); // #10243
                                set_constant_to_l1(slot_785, (uint8_t)((uint8_t)(0)), 64); // #10244
                                PipeBarrier<PIPE_MTE2>(); // #10245
                            }
                            const Tensor<uint8_t, Position::L1> slot_786 = sh_l1_a0.get(hw2_2b_carry_5); // #10247
                            const GMTensor<uint8_t> view_1236 = sh_h_ws[(h_slot * 32768)]; // #10248
                            gm_to_l1_nd2nz(slot_786, view_1236, vm_80, 256, 128, 256); // #10249
                            const Tensor<uint8_t, Position::L1> slot_787 = sh_l1_as0.get(hw2_2b_carry_5); // #10250
                            const GMTensor<uint8_t> view_1237 = sh_scale_ws[(h_slot * 1024)]; // #10251
                            gm_to_l1_mx_scale_nd2nz(slot_787, view_1237, vm_80, 8, 8); // #10252
                            const Tensor<uint8_t, Position::L1> slot_788 = sh_l1_w0.get(hw2_2b_carry_5); // #10253
                            const Tensor<uint8_t, Position::L1> slot_789 = sh_l1_w1.get(hw2_2b_carry_5); // #10254
                            const bool cmp_276 = kp_base < 5; // #10255
                            if (cmp_276) { // #10283
                                const int32_t k_off_4 = h_half * 1280; // #10256
                                const GMTensor<uint8_t> view_1238 = w_sh_fc2_q[((col0_1 * 1280) + k_off_4)]; // #10261
                                gm_to_l1_nd2nz(slot_788, view_1238, 128, 256, 128, 1280); // #10262
                                const GMTensor<uint8_t> view_1239 = w_sh_fc2_q[((col1_1 * 1280) + k_off_4)]; // #10267
                                gm_to_l1_nd2nz(slot_789, view_1239, 128, 256, 128, 1280); // #10268
                            } else {
                                const int32_t sub_552 = kp_base + -5; // #10269
                                const int32_t k_off_5 = sub_552 * 256; // #10270
                                const GMTensor<uint8_t> view_1240 =
                                    w_mod_fc2_q[(((mod_id_79 * 3932160) + (col0_1 * 1280)) + k_off_5)]; // #10275
                                gm_to_l1_nd2nz(slot_788, view_1240, 128, 256, 128, 1280); // #10276
                                const GMTensor<uint8_t> view_1241 =
                                    w_mod_fc2_q[(((mod_id_79 * 3932160) + (col1_1 * 1280)) + k_off_5)]; // #10281
                                gm_to_l1_nd2nz(slot_789, view_1241, 128, 256, 128, 1280); // #10282
                            }
                            const Tensor<uint8_t, Position::L1> slot_790 = sh_l1_a1.get(hw2_2b_carry_5); // #10284
                            const Tensor<uint8_t, Position::L1> slot_791 = l1_w2.get(hw2_2b_carry_5); // #10285
                            if (cmp_276) { // #10314
                                const int32_t k_off_6 = h_half * 1280; // #10287
                                const GMTensor<uint8_t> view_1242 = w_sh_fc2_q[((col2 * 1280) + k_off_6)]; // #10292
                                gm_to_l1_nd2nz(slot_790, view_1242, 128, 256, 128, 1280); // #10293
                                const GMTensor<uint8_t> view_1243 = w_sh_fc2_q[((col3 * 1280) + k_off_6)]; // #10298
                                gm_to_l1_nd2nz(slot_791, view_1243, 128, 256, 128, 1280); // #10299
                            } else {
                                const int32_t sub_561 = kp_base + -5; // #10300
                                const int32_t k_off_7 = sub_561 * 256; // #10301
                                const GMTensor<uint8_t> view_1244 =
                                    w_mod_fc2_q[(((mod_id_79 * 3932160) + (col2 * 1280)) + k_off_7)]; // #10306
                                gm_to_l1_nd2nz(slot_790, view_1244, 128, 256, 128, 1280); // #10307
                                const GMTensor<uint8_t> view_1245 =
                                    w_mod_fc2_q[(((mod_id_79 * 3932160) + (col3 * 1280)) + k_off_7)]; // #10312
                                gm_to_l1_nd2nz(slot_791, view_1245, 128, 256, 128, 1280); // #10313
                            }
                            ev_hw2_ready.set(); // #10315
                            int32_t hw2_2b_6_state = hw2_2b_carry_5; // #16319
                            for (int32_t kp_loc_2 = 0; kp_loc_2 < 4; kp_loc_2 += 1) { // #16330
                                const int32_t hw2_2b_carry_6 = (int32_t)(hw2_2b_6_state); // #16320
                                const int32_t add_808 = (kp_base + kp_loc_2) + 1; // #10316 #10317
                                const int32_t add_809 = hw2_2b_carry_6 + 1; // #10318
                                const int32_t h_slot_1 = h_base_1 + add_808; // #10319
                                ev_hw2_valid.wait(); // #10320
                                if (vm_80 < 128) { // #10321 #10327
                                    const Tensor<uint8_t, Position::L1> slot_792 = sh_l1_a0.get(add_809); // #10322
                                    set_constant_to_l1(slot_792, (uint8_t)((uint8_t)(0)), 1024); // #10323
                                    const Tensor<uint8_t, Position::L1> slot_793 = sh_l1_as0.get(add_809); // #10324
                                    set_constant_to_l1(slot_793, (uint8_t)((uint8_t)(0)), 64); // #10325
                                    PipeBarrier<PIPE_MTE2>(); // #10326
                                }
                                const Tensor<uint8_t, Position::L1> slot_794 = sh_l1_a0.get(add_809); // #10328
                                const GMTensor<uint8_t> view_1246 = sh_h_ws[(h_slot_1 * 32768)]; // #10329
                                gm_to_l1_nd2nz(slot_794, view_1246, vm_80, 256, 128, 256); // #10330
                                const Tensor<uint8_t, Position::L1> slot_795 = sh_l1_as0.get(add_809); // #10331
                                const GMTensor<uint8_t> view_1247 = sh_scale_ws[(h_slot_1 * 1024)]; // #10332
                                gm_to_l1_mx_scale_nd2nz(slot_795, view_1247, vm_80, 8, 8); // #10333
                                const Tensor<uint8_t, Position::L1> slot_796 = sh_l1_w0.get(add_809); // #10334
                                const Tensor<uint8_t, Position::L1> slot_797 = sh_l1_w1.get(add_809); // #10335
                                const bool cmp_279 = add_808 < 5; // #10336
                                if (cmp_279) { // #10364
                                    const int32_t k_off_8 = add_808 * 256; // #10337
                                    const GMTensor<uint8_t> view_1248 =
                                        w_sh_fc2_q[((col0_1 * 1280) + k_off_8)]; // #10342
                                    gm_to_l1_nd2nz(slot_796, view_1248, 128, 256, 128, 1280); // #10343
                                    const GMTensor<uint8_t> view_1249 =
                                        w_sh_fc2_q[((col1_1 * 1280) + k_off_8)]; // #10348
                                    gm_to_l1_nd2nz(slot_797, view_1249, 128, 256, 128, 1280); // #10349
                                } else {
                                    const int32_t k_off_9 = (add_808 - 5) * 256; // #10350 #10351
                                    const GMTensor<uint8_t> view_1250 =
                                        w_mod_fc2_q[(((mod_id_79 * 3932160) + (col0_1 * 1280)) + k_off_9)]; // #10356
                                    gm_to_l1_nd2nz(slot_796, view_1250, 128, 256, 128, 1280); // #10357
                                    const GMTensor<uint8_t> view_1251 =
                                        w_mod_fc2_q[(((mod_id_79 * 3932160) + (col1_1 * 1280)) + k_off_9)]; // #10362
                                    gm_to_l1_nd2nz(slot_797, view_1251, 128, 256, 128, 1280); // #10363
                                }
                                const Tensor<uint8_t, Position::L1> slot_798 = sh_l1_a1.get(add_809); // #10365
                                const Tensor<uint8_t, Position::L1> slot_799 = l1_w2.get(add_809); // #10366
                                if (cmp_279) { // #10395
                                    const int32_t k_off_10 = add_808 * 256; // #10368
                                    const GMTensor<uint8_t> view_1252 =
                                        w_sh_fc2_q[((col2 * 1280) + k_off_10)]; // #10373
                                    gm_to_l1_nd2nz(slot_798, view_1252, 128, 256, 128, 1280); // #10374
                                    const GMTensor<uint8_t> view_1253 =
                                        w_sh_fc2_q[((col3 * 1280) + k_off_10)]; // #10379
                                    gm_to_l1_nd2nz(slot_799, view_1253, 128, 256, 128, 1280); // #10380
                                } else {
                                    const int32_t k_off_11 = (add_808 - 5) * 256; // #10381 #10382
                                    const GMTensor<uint8_t> view_1254 =
                                        w_mod_fc2_q[(((mod_id_79 * 3932160) + (col2 * 1280)) + k_off_11)]; // #10387
                                    gm_to_l1_nd2nz(slot_798, view_1254, 128, 256, 128, 1280); // #10388
                                    const GMTensor<uint8_t> view_1255 =
                                        w_mod_fc2_q[(((mod_id_79 * 3932160) + (col3 * 1280)) + k_off_11)]; // #10393
                                    gm_to_l1_nd2nz(slot_799, view_1255, 128, 256, 128, 1280); // #10394
                                }
                                ev_hw2_ready.set(); // #10396
                                const bool cmp_281 = h_half == 0; // #10398
                                int32_t is_first_2bs_3_state = 0; // #16321
                                if (cmp_281) { // #10406
                                    const bool cmp_282 = kp_loc_2 == 0; // #10399
                                    int32_t is_first_2bs_2_state = 0; // #16322
                                    if (cmp_282) { // #10403
                                        is_first_2bs_2_state = 1; // #16323
                                    } else {
                                        is_first_2bs_2_state = 0; // #16324
                                    }
                                    is_first_2bs_3_state = (int32_t)(is_first_2bs_2_state); // #16325 #16326
                                } else {
                                    is_first_2bs_3_state = 0; // #16327
                                }
                                const int32_t is_first_2bs_3 = (int32_t)(is_first_2bs_3_state); // #16328
                                const Tensor<uint8_t, Position::L1> slot_800 = sh_l1_a0.get(hw2_2b_carry_6); // #10407
                                const Tensor<uint8_t, Position::L1> slot_801 = sh_l1_as0.get(hw2_2b_carry_6); // #10408
                                const Tensor<uint8_t, Position::L1> slot_802 = sh_l1_w0.get(hw2_2b_carry_6); // #10409
                                const Tensor<uint8_t, Position::L1> slot_803 = l1_h_c4.slot[0]; // #10410
                                const Tensor<uint8_t, Position::L1> slot_804 = sh_l1_w1.get(hw2_2b_carry_6); // #10411
                                const Tensor<uint8_t, Position::L1> slot_805 = l1_h_c4.slot[1]; // #10412
                                const Tensor<uint8_t, Position::L1> slot_806 = sh_l1_a1.get(hw2_2b_carry_6); // #10413
                                const Tensor<uint8_t, Position::L1> slot_807 = l1_w1.slot[0]; // #10414
                                const Tensor<uint8_t, Position::L1> slot_808 = l1_w2.get(hw2_2b_carry_6); // #10415
                                const Tensor<uint8_t, Position::L1> slot_809 = l1_w1.slot[1]; // #10416
                                const int32_t mul_235 = kp_loc_2 * 128; // #10417
                                const Tensor<uint8_t, Position::L0A> slot_810 = l0a_h.slot[0]; // #10418
                                const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_22 =
                                    l0a_h.slot[0].as<fp8_e4m3fn_t>(); // #10419
                                const Tensor<uint8_t, Position::L0A> slot_811 = l0a_h.slot[1]; // #10420
                                const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_22 =
                                    l0a_h.slot[1].as<fp8_e4m3fn_t>(); // #10421
                                const Tensor<uint8_t, Position::L0B> slot_812 = l0b_raw.slot[0]; // #10422
                                const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_6 =
                                    l0b_raw.slot[0].as<fp8_e4m3fn_t>(); // #10423
                                const Tensor<uint8_t, Position::L0B> slot_813 = l0b_raw.slot[1]; // #10424
                                const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_6 =
                                    l0b_raw.slot[1].as<fp8_e4m3fn_t>(); // #10425
                                const Tensor<uint8_t, Position::L0B> slot_814 = l0b_raw.slot[2]; // #10426
                                const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_18 =
                                    l0b_raw.slot[2].as<fp8_e4m3fn_t>(); // #10427
                                const Tensor<uint8_t, Position::L0B> slot_815 = l0b_raw.slot[3]; // #10428
                                const Tensor<fp8_e4m3fn_t, Position::L0B> l0b3_18 =
                                    l0b_raw.slot[3].as<fp8_e4m3fn_t>(); // #10429
                                ev_hw2_ready.wait(); // #10430
                                ev_l0ah0_valid.wait(); // #10431
                                const Tensor<uint8_t, Position::L1> view_1256 = sh_l1_a0.get(hw2_2b_carry_6); // #10432
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1257 =
                                    sh_l1_a0.get(hw2_2b_carry_6).as<fp8_e4m3fn_t>(); // #10433
                                l1_to_l0_mx<false>(l0a0_22, view_1257, slot_801, 128, 256, 128, 128); // #10434
                                ev_l0ah0_ready.set(); // #10435
                                ev_l0b0_valid.wait(); // #10436
                                const Tensor<uint8_t, Position::L1> view_1258 = sh_l1_w0.get(hw2_2b_carry_6); // #10437
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1259 =
                                    sh_l1_w0.get(hw2_2b_carry_6).as<fp8_e4m3fn_t>(); // #10438
                                l1_to_l0_mx<false>(l0b0_6, view_1259, slot_803[mul_235], 128, 1280, 128, 128); // #10439
                                ev_l0b0_ready.set(); // #10440
                                ev_l0b1_valid.wait(); // #10441
                                const Tensor<uint8_t, Position::L1> view_1260 = sh_l1_w1.get(hw2_2b_carry_6); // #10442
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1261 =
                                    sh_l1_w1.get(hw2_2b_carry_6).as<fp8_e4m3fn_t>(); // #10443
                                l1_to_l0_mx<false>(l0b1_6, view_1261, slot_805[mul_235], 128, 1280, 128, 128); // #10444
                                ev_l0b1_ready.set(); // #10445
                                ev_l0b2_valid.wait(); // #10446
                                const Tensor<uint8_t, Position::L1> view_1262 = sh_l1_a1.get(hw2_2b_carry_6); // #10447
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1263 =
                                    sh_l1_a1.get(hw2_2b_carry_6).as<fp8_e4m3fn_t>(); // #10448
                                l1_to_l0_mx<false>(
                                    l0b2_18, view_1263, slot_807[mul_235], 128, 1280, 128, 128); // #10449
                                ev_l0b2_ready.set(); // #10450
                                ev_l0b3_valid.wait(); // #10451
                                const Tensor<uint8_t, Position::L1> view_1264 = l1_w2.get(hw2_2b_carry_6); // #10452
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1265 =
                                    l1_w2.get(hw2_2b_carry_6).as<fp8_e4m3fn_t>(); // #10453
                                l1_to_l0_mx<false>(
                                    l0b3_18, view_1265, slot_809[mul_235], 128, 1280, 128, 128); // #10454
                                ev_l0b3_ready.set(); // #10455
                                ev_l0ah1_valid.wait(); // #10456
                                const Tensor<uint8_t, Position::L1> view_1266 =
                                    sh_l1_a0.get(hw2_2b_carry_6)[16384]; // #10457
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1267 =
                                    sh_l1_a0.get(hw2_2b_carry_6).as<fp8_e4m3fn_t>()[16384]; // #10458
                                l1_to_l0_mx<false>(l0a1_22, view_1267, slot_801[64], 128, 256, 128, 128); // #10459
                                ev_l0ah1_ready.set(); // #10460
                                ev_l0ah0_ready.wait(); // #10461
                                ev_l0b0_ready.wait(); // #10462
                                const bool cmp_283 = is_first_2bs_3 != 0; // #10463
                                if (cmp_283) { // #10466
                                    mmad_mx(l0c0, l0a0_22, l0b0_6, 128, 128, 128, true); // #10464
                                } else {
                                    mmad_mx(l0c0, l0a0_22, l0b0_6, 128, 128, 128, false); // #10465
                                }
                                ev_l0b0_valid.set(); // #10467
                                ev_l0b0_valid.wait(); // #10468
                                const Tensor<uint8_t, Position::L1> view_1268 =
                                    sh_l1_w0.get(hw2_2b_carry_6)[16384]; // #10469
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1269 =
                                    sh_l1_w0.get(hw2_2b_carry_6).as<fp8_e4m3fn_t>()[16384]; // #10470
                                const int32_t add_826 = mul_235 + 64; // #10471
                                l1_to_l0_mx<false>(l0b0_6, view_1269, slot_803[add_826], 128, 1280, 128, 128); // #10472
                                ev_l0b0_ready.set(); // #10473
                                ev_l0b1_ready.wait(); // #10474
                                if (cmp_283) { // #10478
                                    mmad_mx(l0c1, l0a0_22, l0b1_6, 128, 128, 128, true); // #10476
                                } else {
                                    mmad_mx(l0c1, l0a0_22, l0b1_6, 128, 128, 128, false); // #10477
                                }
                                ev_l0b1_valid.set(); // #10479
                                ev_l0b1_valid.wait(); // #10480
                                const Tensor<uint8_t, Position::L1> view_1270 =
                                    sh_l1_w1.get(hw2_2b_carry_6)[16384]; // #10481
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1271 =
                                    sh_l1_w1.get(hw2_2b_carry_6).as<fp8_e4m3fn_t>()[16384]; // #10482
                                l1_to_l0_mx<false>(l0b1_6, view_1271, slot_805[add_826], 128, 1280, 128, 128); // #10484
                                ev_l0b1_ready.set(); // #10485
                                ev_l0b2_ready.wait(); // #10486
                                if (cmp_283) { // #10490
                                    mmad_mx(l0c2, l0a0_22, l0b2_18, 128, 128, 128, true); // #10488
                                } else {
                                    mmad_mx(l0c2, l0a0_22, l0b2_18, 128, 128, 128, false); // #10489
                                }
                                ev_l0b2_valid.set(); // #10491
                                ev_l0b2_valid.wait(); // #10492
                                const Tensor<uint8_t, Position::L1> view_1272 =
                                    sh_l1_a1.get(hw2_2b_carry_6)[16384]; // #10493
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1273 =
                                    sh_l1_a1.get(hw2_2b_carry_6).as<fp8_e4m3fn_t>()[16384]; // #10494
                                l1_to_l0_mx<false>(
                                    l0b2_18, view_1273, slot_807[add_826], 128, 1280, 128, 128); // #10496
                                ev_l0b2_ready.set(); // #10497
                                ev_l0b3_ready.wait(); // #10498
                                if (cmp_283) { // #10502
                                    mmad_mx(l0c3, l0a0_22, l0b3_18, 128, 128, 128, true); // #10500
                                } else {
                                    mmad_mx(l0c3, l0a0_22, l0b3_18, 128, 128, 128, false); // #10501
                                }
                                ev_l0ah0_valid.set(); // #10503
                                ev_l0b3_valid.set(); // #10504
                                ev_l0b3_valid.wait(); // #10505
                                const Tensor<uint8_t, Position::L1> view_1274 =
                                    l1_w2.get(hw2_2b_carry_6)[16384]; // #10506
                                const Tensor<fp8_e4m3fn_t, Position::L1> view_1275 =
                                    l1_w2.get(hw2_2b_carry_6).as<fp8_e4m3fn_t>()[16384]; // #10507
                                l1_to_l0_mx<false>(
                                    l0b3_18, view_1275, slot_809[add_826], 128, 1280, 128, 128); // #10509
                                ev_hw2_valid.set(); // #10510
                                ev_l0b3_ready.set(); // #10511
                                ev_l0ah1_ready.wait(); // #10512
                                ev_l0b0_ready.wait(); // #10513
                                mmad_mx(l0c0, l0a1_22, l0b0_6, 128, 128, 128, false); // #10514
                                ev_l0b0_valid.set(); // #10515
                                ev_l0b1_ready.wait(); // #10516
                                mmad_mx(l0c1, l0a1_22, l0b1_6, 128, 128, 128, false); // #10517
                                ev_l0b1_valid.set(); // #10518
                                ev_l0b2_ready.wait(); // #10519
                                mmad_mx(l0c2, l0a1_22, l0b2_18, 128, 128, 128, false); // #10520
                                ev_l0b2_valid.set(); // #10521
                                ev_l0b3_ready.wait(); // #10522
                                mmad_mx(l0c3, l0a1_22, l0b3_18, 128, 128, 128, false); // #10523
                                ev_l0ah1_valid.set(); // #10524
                                ev_l0b3_valid.set(); // #10525
                                hw2_2b_6_state = add_809; // #16329
                            }
                            const int32_t hw2_2b_6 = (int32_t)(hw2_2b_6_state); // #16331
                            const Tensor<uint8_t, Position::L1> slot_816 = sh_l1_a0.get(hw2_2b_6); // #10529
                            const Tensor<uint8_t, Position::L1> slot_817 = sh_l1_as0.get(hw2_2b_6); // #10530
                            const Tensor<uint8_t, Position::L1> slot_818 = sh_l1_w0.get(hw2_2b_6); // #10531
                            const Tensor<uint8_t, Position::L1> slot_819 = l1_h_c4.slot[0]; // #10532
                            const Tensor<uint8_t, Position::L1> slot_820 = sh_l1_w1.get(hw2_2b_6); // #10533
                            const Tensor<uint8_t, Position::L1> slot_821 = l1_h_c4.slot[1]; // #10534
                            const Tensor<uint8_t, Position::L1> slot_822 = sh_l1_a1.get(hw2_2b_6); // #10535
                            const Tensor<uint8_t, Position::L1> slot_823 = l1_w1.slot[0]; // #10536
                            const Tensor<uint8_t, Position::L1> slot_824 = l1_w2.get(hw2_2b_6); // #10537
                            const Tensor<uint8_t, Position::L1> slot_825 = l1_w1.slot[1]; // #10538
                            const Tensor<uint8_t, Position::L0A> slot_826 = l0a_h.slot[0]; // #10539
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a0_23 =
                                l0a_h.slot[0].as<fp8_e4m3fn_t>(); // #10540
                            const Tensor<uint8_t, Position::L0A> slot_827 = l0a_h.slot[1]; // #10541
                            const Tensor<fp8_e4m3fn_t, Position::L0A> l0a1_23 =
                                l0a_h.slot[1].as<fp8_e4m3fn_t>(); // #10542
                            const Tensor<uint8_t, Position::L0B> slot_828 = l0b_raw.slot[0]; // #10543
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b0_7 =
                                l0b_raw.slot[0].as<fp8_e4m3fn_t>(); // #10544
                            const Tensor<uint8_t, Position::L0B> slot_829 = l0b_raw.slot[1]; // #10545
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b1_7 =
                                l0b_raw.slot[1].as<fp8_e4m3fn_t>(); // #10546
                            const Tensor<uint8_t, Position::L0B> slot_830 = l0b_raw.slot[2]; // #10547
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b2_19 =
                                l0b_raw.slot[2].as<fp8_e4m3fn_t>(); // #10548
                            const Tensor<uint8_t, Position::L0B> slot_831 = l0b_raw.slot[3]; // #10549
                            const Tensor<fp8_e4m3fn_t, Position::L0B> l0b3_19 =
                                l0b_raw.slot[3].as<fp8_e4m3fn_t>(); // #10550
                            ev_hw2_ready.wait(); // #10551
                            ev_l0ah0_valid.wait(); // #10552
                            const Tensor<uint8_t, Position::L1> view_1276 = sh_l1_a0.get(hw2_2b_6); // #10553
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1277 =
                                sh_l1_a0.get(hw2_2b_6).as<fp8_e4m3fn_t>(); // #10554
                            l1_to_l0_mx<false>(l0a0_23, view_1277, slot_817, 128, 256, 128, 128); // #10555
                            ev_l0ah0_ready.set(); // #10556
                            ev_l0b0_valid.wait(); // #10557
                            const Tensor<uint8_t, Position::L1> view_1278 = sh_l1_w0.get(hw2_2b_6); // #10558
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1279 =
                                sh_l1_w0.get(hw2_2b_6).as<fp8_e4m3fn_t>(); // #10559
                            l1_to_l0_mx<false>(l0b0_7, view_1279, slot_819[512], 128, 1280, 128, 128); // #10560
                            ev_l0b0_ready.set(); // #10561
                            ev_l0b1_valid.wait(); // #10562
                            const Tensor<uint8_t, Position::L1> view_1280 = sh_l1_w1.get(hw2_2b_6); // #10563
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1281 =
                                sh_l1_w1.get(hw2_2b_6).as<fp8_e4m3fn_t>(); // #10564
                            l1_to_l0_mx<false>(l0b1_7, view_1281, slot_821[512], 128, 1280, 128, 128); // #10565
                            ev_l0b1_ready.set(); // #10566
                            ev_l0b2_valid.wait(); // #10567
                            const Tensor<uint8_t, Position::L1> view_1282 = sh_l1_a1.get(hw2_2b_6); // #10568
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1283 =
                                sh_l1_a1.get(hw2_2b_6).as<fp8_e4m3fn_t>(); // #10569
                            l1_to_l0_mx<false>(l0b2_19, view_1283, slot_823[512], 128, 1280, 128, 128); // #10570
                            ev_l0b2_ready.set(); // #10571
                            ev_l0b3_valid.wait(); // #10572
                            const Tensor<uint8_t, Position::L1> view_1284 = l1_w2.get(hw2_2b_6); // #10573
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1285 =
                                l1_w2.get(hw2_2b_6).as<fp8_e4m3fn_t>(); // #10574
                            l1_to_l0_mx<false>(l0b3_19, view_1285, slot_825[512], 128, 1280, 128, 128); // #10575
                            ev_l0b3_ready.set(); // #10576
                            ev_l0ah1_valid.wait(); // #10577
                            const Tensor<uint8_t, Position::L1> view_1286 = sh_l1_a0.get(hw2_2b_6)[16384]; // #10578
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1287 =
                                sh_l1_a0.get(hw2_2b_6).as<fp8_e4m3fn_t>()[16384]; // #10579
                            l1_to_l0_mx<false>(l0a1_23, view_1287, slot_817[64], 128, 256, 128, 128); // #10580
                            ev_l0ah1_ready.set(); // #10581
                            ev_l0ah0_ready.wait(); // #10582
                            ev_l0b0_ready.wait(); // #10583
                            mmad_mx(l0c0, l0a0_23, l0b0_7, 128, 128, 128, false); // #10584
                            ev_l0b0_valid.set(); // #10585
                            ev_l0b0_valid.wait(); // #10586
                            const Tensor<uint8_t, Position::L1> view_1288 = sh_l1_w0.get(hw2_2b_6)[16384]; // #10587
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1289 =
                                sh_l1_w0.get(hw2_2b_6).as<fp8_e4m3fn_t>()[16384]; // #10588
                            l1_to_l0_mx<false>(l0b0_7, view_1289, slot_819[576], 128, 1280, 128, 128); // #10589
                            ev_l0b0_ready.set(); // #10590
                            ev_l0b1_ready.wait(); // #10591
                            mmad_mx(l0c1, l0a0_23, l0b1_7, 128, 128, 128, false); // #10592
                            ev_l0b1_valid.set(); // #10593
                            ev_l0b1_valid.wait(); // #10594
                            const Tensor<uint8_t, Position::L1> view_1290 = sh_l1_w1.get(hw2_2b_6)[16384]; // #10595
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1291 =
                                sh_l1_w1.get(hw2_2b_6).as<fp8_e4m3fn_t>()[16384]; // #10596
                            l1_to_l0_mx<false>(l0b1_7, view_1291, slot_821[576], 128, 1280, 128, 128); // #10597
                            ev_l0b1_ready.set(); // #10598
                            ev_l0b2_ready.wait(); // #10599
                            mmad_mx(l0c2, l0a0_23, l0b2_19, 128, 128, 128, false); // #10600
                            ev_l0b2_valid.set(); // #10601
                            ev_l0b2_valid.wait(); // #10602
                            const Tensor<uint8_t, Position::L1> view_1292 = sh_l1_a1.get(hw2_2b_6)[16384]; // #10603
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1293 =
                                sh_l1_a1.get(hw2_2b_6).as<fp8_e4m3fn_t>()[16384]; // #10604
                            l1_to_l0_mx<false>(l0b2_19, view_1293, slot_823[576], 128, 1280, 128, 128); // #10605
                            ev_l0b2_ready.set(); // #10606
                            ev_l0b3_ready.wait(); // #10607
                            mmad_mx(l0c3, l0a0_23, l0b3_19, 128, 128, 128, false); // #10608
                            ev_l0ah0_valid.set(); // #10609
                            ev_l0b3_valid.set(); // #10610
                            ev_l0b3_valid.wait(); // #10611
                            const Tensor<uint8_t, Position::L1> view_1294 = l1_w2.get(hw2_2b_6)[16384]; // #10612
                            const Tensor<fp8_e4m3fn_t, Position::L1> view_1295 =
                                l1_w2.get(hw2_2b_6).as<fp8_e4m3fn_t>()[16384]; // #10613
                            l1_to_l0_mx<false>(l0b3_19, view_1295, slot_825[576], 128, 1280, 128, 128); // #10614
                            ev_hw2_valid.set(); // #10615
                            ev_l0b3_ready.set(); // #10616
                            ev_l0ah1_ready.wait(); // #10617
                            ev_l0b0_ready.wait(); // #10618
                            mmad_mx(l0c0, l0a1_23, l0b0_7, 128, 128, 128, false); // #10619
                            ev_l0b0_valid.set(); // #10620
                            ev_l0b1_ready.wait(); // #10621
                            mmad_mx(l0c1, l0a1_23, l0b1_7, 128, 128, 128, false); // #10622
                            ev_l0b1_valid.set(); // #10623
                            ev_l0b2_ready.wait(); // #10624
                            mmad_mx(l0c2, l0a1_23, l0b2_19, 128, 128, 128, false); // #10625
                            ev_l0b2_valid.set(); // #10626
                            ev_l0b3_ready.wait(); // #10627
                            mmad_mx(l0c3, l0a1_23, l0b3_19, 128, 128, 128, false); // #10628
                            ev_l0ah1_valid.set(); // #10629
                            ev_l0b3_valid.set(); // #10630
                            ev_w1_g_valid.set(); // #10631
                            hw2_2b_8_state = hw2_2b_6 + 1; // #10632 #16332
                        }
                        const int32_t hw2_2b_8 = (int32_t)(hw2_2b_8_state); // #16334
                        ev_c0_ready.set(); // #10635
                        ev_c1_ready.set(); // #10636
                        ev_c2_ready.set(); // #10637
                        ev_c3_ready.set(); // #10638
                        ev_c0_ready.wait(); // #10639
                        const GMTensor<bfloat16_t> view_1296 = out_shared[((row_start_79 * 3072) + col0_1)]; // #10644
                        l0c_to_gm_nz2nd(view_1296, l0c0, vm_80, 128, 3072, 128, false, 0.0f, 0, false, false, 4, 0,
                            false); // #10645
                        ev_c0_valid.set(); // #10646
                        ev_c1_ready.wait(); // #10647
                        const GMTensor<bfloat16_t> view_1297 = out_shared[((row_start_79 * 3072) + col1_1)]; // #10652
                        l0c_to_gm_nz2nd(view_1297, l0c1, vm_80, 128, 3072, 128, false, 0.0f, 0, false, false, 4, 0,
                            false); // #10653
                        ev_c1_valid.set(); // #10654
                        ev_c2_ready.wait(); // #10655
                        const GMTensor<bfloat16_t> view_1298 = out_shared[((row_start_79 * 3072) + col2)]; // #10660
                        l0c_to_gm_nz2nd(view_1298, l0c2, vm_80, 128, 3072, 128, false, 0.0f, 0, false, false, 4, 0,
                            false); // #10661
                        ev_c2_valid.set(); // #10662
                        ev_c3_ready.wait(); // #10663
                        const GMTensor<bfloat16_t> view_1299 = out_shared[((row_start_79 * 3072) + col3)]; // #10668
                        l0c_to_gm_nz2nd(view_1299, l0c3, vm_80, 128, 3072, 128, false, 0.0f, 0, false, false, 4, 0,
                            false); // #10669
                        ev_c3_valid.set(); // #10670
                        hw2_2b_9_state = hw2_2b_8; // #16335
                    }
                    hw2_2b_10_state = (int32_t)(hw2_2b_9_state); // #16337 #16338
                }
                hw2_2b_11_state = (int32_t)(hw2_2b_10_state); // #16340 #16341
            }
            hw2_2b_12_state = (int32_t)(hw2_2b_11_state); // #16342 #16343
        }
    }
    WAIT_VEC<PIPE_S>(1); // #12114
    WAIT_VEC<PIPE_S>(1); // #12114
    return; // #12114
}

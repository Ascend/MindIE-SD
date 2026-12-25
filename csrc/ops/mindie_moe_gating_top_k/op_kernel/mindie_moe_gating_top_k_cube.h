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

__aicore__ inline void mindie_moe_gating_top_k_cube(GM_ADDR x_heads_, GM_ADDR gate_hi_, GM_ADDR gate_lo_, int32_t G,
    int32_t S, int32_t H, int32_t D, int32_t E, int32_t K, int32_t HD, int32_t has_gate_lo) {
    GMTensor<bfloat16_t> x_heads((__gm__ bfloat16_t *)x_heads_);
    GMTensor<bfloat16_t> gate_hi((__gm__ bfloat16_t *)gate_hi_);
    GMTensor<bfloat16_t> gate_lo((__gm__ bfloat16_t *)gate_lo_);
    const Buff<bfloat16_t, Position::L1, 2> l1_x((uint64_t)(0), (uint64_t)(262144)); // #1
    const Tensor<bfloat16_t, Position::L1> l1_w_hi((uint64_t)(65536)); // #2
    const Tensor<bfloat16_t, Position::L1> l1_w_lo((uint64_t)(327680)); // #3
    const Buff<bfloat16_t, Position::L0A, 2> l0a((uint64_t)(0), (uint64_t)(32768)); // #4
    const Buff<bfloat16_t, Position::L0B, 2> l0b((uint64_t)(0), (uint64_t)(32768)); // #5
    const Buff<float, Position::L0C, 2> l0c((uint64_t)(0), (uint64_t)(131072)); // #6
    const Buff<float, Position::UB, 2> logits_ub((uint64_t)(0), (uint64_t)(65536)); // #7
    // sync.mutex cv id=0: the producer side; its 2 tokens are drained before the return  // #13
    const int32_t gid = GetCubeIdx(); // #14
    const int32_t idiv_1 = S / 128; // #3965
    const int32_t idiv_2 = S % 128; // #3966
    const bool idiv_3 = idiv_2 != 0; // #3967
    const bool idiv_7 = idiv_3 && true; // #3971
    const int32_t idiv_8 = (idiv_7) ? (1) : (0); // #3972
    const int32_t tiles_per_h = idiv_1 + idiv_8; // #15
    const int32_t t_total = H * tiles_per_h; // #16
    const int32_t idiv_9 = t_total / G; // #3973
    const int32_t idiv_10 = t_total % G; // #3974
    const bool idiv_11 = idiv_10 != 0; // #3975
    const bool idiv_12 = t_total < 0; // #3976
    const bool idiv_13 = G < 0; // #3977
    const bool idiv_14 = idiv_12 != idiv_13; // #3978
    const bool idiv_15 = idiv_11 && idiv_14; // #3979
    const int32_t idiv_16 = (idiv_15) ? (1) : (0); // #3980
    const int32_t base_tiles = idiv_9 - idiv_16; // #17
    const int32_t rem_tiles = t_total - (base_tiles * G); // #18 #19
    const bool cmp = gid < rem_tiles; // #20
    int32_t choice_state = 0; // #3479
    if (cmp) { // #23
        choice_state = 1; // #3480
    } else {
        choice_state = 0; // #3481
    }
    const int32_t choice = (int32_t)(choice_state); // #3482
    const int32_t my_tiles = base_tiles + choice; // #24
    const int32_t tile_beg = (gid * base_tiles) + Min(gid, rem_tiles); // #25 #26 #27
    const int32_t tile_end = tile_beg + my_tiles; // #28
    const int32_t idiv_17 = E / 256; // #3981
    const int32_t idiv_18 = E % 256; // #3982
    const bool idiv_19 = idiv_18 != 0; // #3983
    const bool idiv_20 = E < 0; // #3984
    const bool idiv_22 = idiv_20 == false; // #3986
    const bool idiv_23 = idiv_19 && idiv_22; // #3987
    const int32_t idiv_24 = (idiv_23) ? (1) : (0); // #3988
    const int32_t num_e_blocks = idiv_17 + idiv_24; // #29
    const int32_t idiv_25 = D / 256; // #3989
    const int32_t idiv_26 = D % 256; // #3990
    const bool idiv_27 = idiv_26 != 0; // #3991
    const bool idiv_31 = idiv_27 && true; // #3995
    const int32_t idiv_32 = (idiv_31) ? (1) : (0); // #3996
    const int32_t num_k_blocks = idiv_25 + idiv_32; // #30
    int32_t cached_eb_3_state = -1; // #3483
    int32_t cached_h_3_state = -1; // #3484
    int32_t cached_kb_3_state = -1; // #3485
    int32_t cv_beat_2_state = 0; // #3486
    int32_t l0a_beat_5_state = 0; // #3487
    int32_t l0b_beat_17_state = 0; // #3488
    int32_t x_beat_6_state = 0; // #3489
    for (int32_t t = tile_beg; t < tile_end; t += 1) { // #3626
        const int32_t cached_eb_carry = (int32_t)(cached_eb_3_state); // #3490
        const int32_t cached_h_carry = (int32_t)(cached_h_3_state); // #3491
        const int32_t cached_kb_carry = (int32_t)(cached_kb_3_state); // #3492
        const int32_t cv_beat_carry = (int32_t)(cv_beat_2_state); // #3493
        const int32_t l0a_beat_carry = (int32_t)(l0a_beat_5_state); // #3494
        const int32_t l0b_beat_carry = (int32_t)(l0b_beat_17_state); // #3495
        const int32_t x_beat_carry = (int32_t)(x_beat_6_state); // #3496
        const int32_t idiv_33 = t / tiles_per_h; // #3997
        const int32_t idiv_34 = t % tiles_per_h; // #3998
        const bool idiv_35 = idiv_34 != 0; // #3999
        const bool idiv_36 = t < 0; // #4000
        const bool idiv_38 = idiv_36 != false; // #4002
        const bool idiv_39 = idiv_35 && idiv_38; // #4003
        const int32_t idiv_40 = (idiv_39) ? (1) : (0); // #4004
        const int32_t h = idiv_33 - idiv_40; // #32
        const int32_t t_in_h = t - (h * tiles_per_h); // #33 #34
        const int32_t s0 = t_in_h * 128; // #35
        const int32_t m_len = Min(128, S - s0); // #36 #37
        const bool cmp_1 = num_k_blocks == 1; // #38
        int32_t x_beat_1_state = 0; // #3497
        if (cmp_1) { // #57
            const int32_t x_init_slot = x_beat_carry & 1; // #39
            if (m_len < 128) { // #40 #44
                const Tensor<bfloat16_t, Position::L1> slot = l1_x.slot[x_init_slot]; // #41
                get_buf(PIPE_MTE2, x_init_slot, 0); // #3728
                set_constant_to_l1(slot, (bfloat16_t)(0.0f), 2048); // #42
                rls_buf(PIPE_MTE2, x_init_slot, 0); // #3729
                PipeBarrier<PIPE_MTE2>(); // #43
            }
            const Tensor<bfloat16_t, Position::L1> slot_1 = l1_x.slot[x_init_slot]; // #45
            const GMTensor<bfloat16_t> view = x_heads[((s0 * HD) + (h * D))]; // #48 #52
            get_buf(PIPE_MTE2, x_init_slot, 0); // #3731
            gm_to_l1_nd2nz(slot_1, view, m_len, D, 128, HD, 4); // #53
            rls_buf(PIPE_MTE2, x_init_slot, 0); // #3732
            x_beat_1_state = x_beat_carry ^ 1; // #54 #3498
        } else {
            x_beat_1_state = x_beat_carry; // #3499
        }
        const int32_t x_beat_1 = (int32_t)(x_beat_1_state); // #3500
        int32_t cached_eb_2_state = cached_eb_carry; // #3501
        int32_t cached_h_2_state = cached_h_carry; // #3502
        int32_t cached_kb_2_state = cached_kb_carry; // #3503
        int32_t cv_beat_1_state = cv_beat_carry; // #3504
        int32_t l0a_beat_4_state = l0a_beat_carry; // #3505
        int32_t l0b_beat_16_state = l0b_beat_carry; // #3506
        int32_t x_beat_5_state = x_beat_1; // #3507
        for (int32_t eb = 0; eb < num_e_blocks; eb += 1) { // #3611
            const int32_t cached_eb_carry_1 = (int32_t)(cached_eb_2_state); // #3508
            const int32_t cached_h_carry_1 = (int32_t)(cached_h_2_state); // #3509
            const int32_t cached_kb_carry_1 = (int32_t)(cached_kb_2_state); // #3510
            const int32_t cv_beat_carry_1 = (int32_t)(cv_beat_1_state); // #3511
            const int32_t l0a_beat_carry_1 = (int32_t)(l0a_beat_4_state); // #3512
            const int32_t l0b_beat_carry_1 = (int32_t)(l0b_beat_16_state); // #3513
            const int32_t x_beat_carry_1 = (int32_t)(x_beat_5_state); // #3514
            const int32_t e0 = eb * 256; // #58
            const int32_t n_len = Min(256, E - e0); // #59 #60
            const bool cmp_3 = n_len <= 128; // #61
            int32_t n_drain_state = 0; // #3515
            if (cmp_3) { // #64
                n_drain_state = 128; // #3516
            } else {
                n_drain_state = 256; // #3517
            }
            const int32_t n_drain = (int32_t)(n_drain_state); // #3518
            const int32_t c_slot = cv_beat_carry_1 & 1; // #65
            const int32_t add_14 = c_slot + 8; // #3734
            const Tensor<float, Position::L0C> c_buf = l0c.slot[c_slot]; // #66
            int32_t cached_eb_1_state = cached_eb_carry_1; // #3519
            int32_t cached_h_1_state = cached_h_carry_1; // #3520
            int32_t cached_kb_1_state = cached_kb_carry_1; // #3521
            int32_t l0a_beat_3_state = l0a_beat_carry_1; // #3522
            int32_t l0b_beat_15_state = l0b_beat_carry_1; // #3523
            int32_t x_beat_4_state = x_beat_carry_1; // #3524
            for (int32_t kb = 0; kb < num_k_blocks; kb += 1) { // #3597
                const int32_t cached_eb_carry_2 = (int32_t)(cached_eb_1_state); // #3525
                const int32_t cached_h_carry_2 = (int32_t)(cached_h_1_state); // #3526
                const int32_t cached_kb_carry_2 = (int32_t)(cached_kb_1_state); // #3527
                const int32_t l0a_beat_carry_2 = (int32_t)(l0a_beat_3_state); // #3528
                const int32_t l0b_beat_carry_2 = (int32_t)(l0b_beat_15_state); // #3529
                const int32_t x_beat_carry_2 = (int32_t)(x_beat_4_state); // #3530
                const int32_t k0 = kb * 256; // #67
                const int32_t k_len = Min(256, D - k0); // #68 #69
                const bool cmp_4 = num_k_blocks > 1; // #70
                int32_t cur_x_slot_2_state = 0; // #3531
                int32_t x_beat_3_state = 0; // #3532
                if (cmp_4) { // #93
                    const int32_t cur_x_slot = x_beat_carry_2 & 1; // #71
                    if (m_len < 128) { // #72 #76
                        const Tensor<bfloat16_t, Position::L1> slot_2 = l1_x.slot[cur_x_slot]; // #73
                        get_buf(PIPE_MTE2, cur_x_slot, 0); // #3736
                        set_constant_to_l1(slot_2, (bfloat16_t)(0.0f), 2048); // #74
                        rls_buf(PIPE_MTE2, cur_x_slot, 0); // #3737
                        PipeBarrier<PIPE_MTE2>(); // #75
                    }
                    const Tensor<bfloat16_t, Position::L1> slot_3 = l1_x.slot[cur_x_slot]; // #77
                    const GMTensor<bfloat16_t> view_1 = x_heads[((s0 * HD) + ((h * D) + k0))]; // #80 #81 #86
                    get_buf(PIPE_MTE2, cur_x_slot, 0); // #3739
                    gm_to_l1_nd2nz(slot_3, view_1, m_len, k_len, 128, HD, 4); // #87
                    rls_buf(PIPE_MTE2, cur_x_slot, 0); // #3740
                    const int32_t x_beat_2 = x_beat_carry_2 ^ 1; // #88
                    cur_x_slot_2_state = cur_x_slot; // #3533
                    x_beat_3_state = x_beat_2; // #3534
                } else {
                    cur_x_slot_2_state = x_beat_carry_2 ^ 1; // #89 #90 #3535
                    x_beat_3_state = x_beat_carry_2; // #3536
                }
                const int32_t cur_x_slot_2 = (int32_t)(cur_x_slot_2_state); // #3537
                const int32_t x_beat_3 = (int32_t)(x_beat_3_state); // #3538
                const Tensor<bfloat16_t, Position::L1> x_buf = l1_x.slot[cur_x_slot_2]; // #94
                const bool cmp_6 = h != cached_h_carry_2; // #95
                bool choice_2_state = false; // #3539
                if (cmp_6) { // #103
                    choice_2_state = true; // #3540
                } else {
                    const bool cmp_7 = eb != cached_eb_carry_2; // #96
                    bool choice_1_state = false; // #3541
                    if (cmp_7) { // #100
                        choice_1_state = true; // #3542
                    } else {
                        choice_1_state = kb != cached_kb_carry_2; // #97 #3543
                    }
                    choice_2_state = (bool)(choice_1_state); // #3544 #3545
                }
                const bool choice_2 = (bool)(choice_2_state); // #3546
                int32_t cached_eb_state = 0; // #3547
                int32_t cached_h_state = 0; // #3548
                int32_t cached_kb_state = 0; // #3549
                if (choice_2) { // #136
                    const bool cmp_9 = n_len < 256; // #104
                    if (cmp_9) { // #107
                        get_buf(PIPE_MTE2, 2, 0); // #3742
                        set_constant_to_l1(l1_w_hi, (bfloat16_t)(0.0f), 4096); // #105
                        rls_buf(PIPE_MTE2, 2, 0); // #3743
                        PipeBarrier<PIPE_MTE2>(); // #106
                    }
                    const int32_t add_6 = (h * E) + e0; // #108 #109
                    const GMTensor<bfloat16_t> view_2 = gate_hi[((add_6 * D) + k0)]; // #116
                    get_buf(PIPE_MTE2, 2, 0); // #3744
                    gm_to_l1_nd2nz(l1_w_hi, view_2, n_len, k_len, 256, D); // #117
                    rls_buf(PIPE_MTE2, 2, 0); // #3745
                    if (has_gate_lo != 0) { // #118 #133
                        if (cmp_9) { // #122
                            get_buf(PIPE_MTE2, 3, 0); // #3746
                            set_constant_to_l1(l1_w_lo, (bfloat16_t)(0.0f), 4096); // #120
                            rls_buf(PIPE_MTE2, 3, 0); // #3747
                            PipeBarrier<PIPE_MTE2>(); // #121
                        }
                        const GMTensor<bfloat16_t> view_3 = gate_lo[((add_6 * D) + k0)]; // #131
                        get_buf(PIPE_MTE2, 3, 0); // #3748
                        gm_to_l1_nd2nz(l1_w_lo, view_3, n_len, k_len, 256, D); // #132
                        rls_buf(PIPE_MTE2, 3, 0); // #3749
                    }
                    cached_eb_state = eb; // #3550
                    cached_h_state = h; // #3551
                    cached_kb_state = kb; // #3552
                } else {
                    cached_eb_state = cached_eb_carry_2; // #3553
                    cached_h_state = cached_h_carry_2; // #3554
                    cached_kb_state = cached_kb_carry_2; // #3555
                }
                const int32_t cached_eb = (int32_t)(cached_eb_state); // #3556
                const int32_t cached_h = (int32_t)(cached_h_state); // #3557
                const int32_t cached_kb = (int32_t)(cached_kb_state); // #3558
                const int32_t k0_len = Min(128, k_len); // #137
                const int32_t idiv_41 = k0_len / 16; // #4005
                const int32_t idiv_42 = k0_len % 16; // #4006
                const bool idiv_43 = idiv_42 != 0; // #4007
                const bool idiv_44 = k0_len < 0; // #4008
                const bool idiv_46 = idiv_44 == false; // #4010
                const bool idiv_47 = idiv_43 && idiv_46; // #4011
                const int32_t idiv_48 = (idiv_47) ? (1) : (0); // #4012
                const int32_t idiv_49 = idiv_41 + idiv_48; // #4013
                const int32_t k0_pad = idiv_49 * 16; // #138
                const int32_t and_ = l0a_beat_carry_2 & 1; // #139
                const int32_t add_15 = and_ + 4; // #3751
                const Tensor<bfloat16_t, Position::L0A> a0 = l0a.slot[and_]; // #140
                const int32_t l0a_beat = l0a_beat_carry_2 ^ 1; // #141
                const Tensor<bfloat16_t, Position::L1> view_4 = l1_x.slot[cur_x_slot_2]; // #142
                get_buf(PIPE_MTE1, add_15, 0); // #3752
                get_buf(PIPE_MTE1, cur_x_slot_2, 0); // #3754
                l1_to_l0<false>(a0, view_4, 128, 256, 128, k0_pad); // #143
                rls_buf(PIPE_MTE1, cur_x_slot_2, 0); // #3755
                rls_buf(PIPE_MTE1, add_15, 0); // #3753
                const int32_t and_1 = l0b_beat_carry_2 & 1; // #144
                const int32_t add_16 = and_1 + 6; // #3757
                const Tensor<bfloat16_t, Position::L0B> b0 = l0b.slot[and_1]; // #145
                const int32_t l0b_beat = l0b_beat_carry_2 ^ 1; // #146
                const Tensor<bfloat16_t, Position::L1> view_5 = l1_w_hi; // #147
                get_buf(PIPE_MTE1, add_16, 0); // #3758
                get_buf(PIPE_MTE1, 2, 0); // #3760
                l1_to_l0<false>(b0, view_5, 256, 256, 128, k0_pad); // #148
                rls_buf(PIPE_MTE1, 2, 0); // #3761
                rls_buf(PIPE_MTE1, add_16, 0); // #3759
                const bool cmp_12 = kb == 0; // #149
                if (cmp_12) { // #154
                    const Tensor<float, Position::L0C> view_6 = l0c.slot[c_slot]; // #150
                    get_buf(PIPE_M, add_14, 0); // #3762
                    get_buf(PIPE_M, add_15, 0); // #3764
                    get_buf(PIPE_M, add_16, 0); // #3766
                    mmad(view_6, a0, b0, 128, 128, k0_pad, true); // #151
                    rls_buf(PIPE_M, add_16, 0); // #3767
                    rls_buf(PIPE_M, add_15, 0); // #3765
                    rls_buf(PIPE_M, add_14, 0); // #3763
                } else {
                    const Tensor<float, Position::L0C> view_7 = l0c.slot[c_slot]; // #152
                    get_buf(PIPE_M, add_14, 0); // #3768
                    get_buf(PIPE_M, add_15, 0); // #3770
                    get_buf(PIPE_M, add_16, 0); // #3772
                    mmad(view_7, a0, b0, 128, 128, k0_pad, false); // #153
                    rls_buf(PIPE_M, add_16, 0); // #3773
                    rls_buf(PIPE_M, add_15, 0); // #3771
                    rls_buf(PIPE_M, add_14, 0); // #3769
                }
                const bool cmp_13 = n_len > 128; // #155
                int32_t l0b_beat_2_state = 0; // #3559
                if (cmp_13) { // #169
                    const int32_t and_2 = l0b_beat & 1; // #156
                    const int32_t add_17 = and_2 + 6; // #3775
                    const Tensor<bfloat16_t, Position::L0B> b1 = l0b.slot[and_2]; // #157
                    const int32_t l0b_beat_1 = l0b_beat ^ 1; // #158
                    const Tensor<bfloat16_t, Position::L1> view_8 = l1_w_hi[2048]; // #159
                    get_buf(PIPE_MTE1, add_17, 0); // #3776
                    get_buf(PIPE_MTE1, 2, 0); // #3778
                    l1_to_l0<false>(b1, view_8, 256, 256, 128, k0_pad); // #160
                    rls_buf(PIPE_MTE1, 2, 0); // #3779
                    rls_buf(PIPE_MTE1, add_17, 0); // #3777
                    if (cmp_12) { // #166
                        const Tensor<float, Position::L0C> view_9 = l0c.slot[c_slot][16384]; // #162
                        get_buf(PIPE_M, add_14, 0); // #3780
                        get_buf(PIPE_M, add_15, 0); // #3782
                        get_buf(PIPE_M, add_17, 0); // #3784
                        mmad(view_9, a0, b1, 128, 128, k0_pad, true); // #163
                        rls_buf(PIPE_M, add_17, 0); // #3785
                        rls_buf(PIPE_M, add_15, 0); // #3783
                        rls_buf(PIPE_M, add_14, 0); // #3781
                    } else {
                        const Tensor<float, Position::L0C> view_10 = l0c.slot[c_slot][16384]; // #164
                        get_buf(PIPE_M, add_14, 0); // #3786
                        get_buf(PIPE_M, add_15, 0); // #3788
                        get_buf(PIPE_M, add_17, 0); // #3790
                        mmad(view_10, a0, b1, 128, 128, k0_pad, false); // #165
                        rls_buf(PIPE_M, add_17, 0); // #3791
                        rls_buf(PIPE_M, add_15, 0); // #3789
                        rls_buf(PIPE_M, add_14, 0); // #3787
                    }
                    l0b_beat_2_state = l0b_beat_1; // #3560
                } else {
                    l0b_beat_2_state = l0b_beat; // #3561
                }
                const int32_t l0b_beat_2 = (int32_t)(l0b_beat_2_state); // #3562
                const bool cmp_15 = has_gate_lo != 0; // #170
                int32_t l0b_beat_6_state = 0; // #3563
                if (cmp_15) { // #191
                    const int32_t and_3 = l0b_beat_2 & 1; // #171
                    const int32_t add_18 = and_3 + 6; // #3793
                    const Tensor<bfloat16_t, Position::L0B> b0_lo = l0b.slot[and_3]; // #172
                    const int32_t l0b_beat_3 = l0b_beat_2 ^ 1; // #173
                    const Tensor<bfloat16_t, Position::L1> view_11 = l1_w_lo; // #174
                    get_buf(PIPE_MTE1, add_18, 0); // #3794
                    get_buf(PIPE_MTE1, 3, 0); // #3796
                    l1_to_l0<false>(b0_lo, view_11, 256, 256, 128, k0_pad); // #175
                    rls_buf(PIPE_MTE1, 3, 0); // #3797
                    rls_buf(PIPE_MTE1, add_18, 0); // #3795
                    const Tensor<float, Position::L0C> view_12 = l0c.slot[c_slot]; // #176
                    get_buf(PIPE_M, add_14, 0); // #3798
                    get_buf(PIPE_M, add_15, 0); // #3800
                    get_buf(PIPE_M, add_18, 0); // #3802
                    mmad(view_12, a0, b0_lo, 128, 128, k0_pad, false); // #177
                    rls_buf(PIPE_M, add_18, 0); // #3803
                    rls_buf(PIPE_M, add_15, 0); // #3801
                    rls_buf(PIPE_M, add_14, 0); // #3799
                    int32_t l0b_beat_5_state = 0; // #3564
                    if (cmp_13) { // #188
                        const int32_t and_4 = l0b_beat_3 & 1; // #179
                        const int32_t add_19 = and_4 + 6; // #3805
                        const Tensor<bfloat16_t, Position::L0B> b1_lo = l0b.slot[and_4]; // #180
                        const int32_t l0b_beat_4 = l0b_beat_3 ^ 1; // #181
                        const Tensor<bfloat16_t, Position::L1> view_13 = l1_w_lo[2048]; // #182
                        get_buf(PIPE_MTE1, add_19, 0); // #3806
                        get_buf(PIPE_MTE1, 3, 0); // #3808
                        l1_to_l0<false>(b1_lo, view_13, 256, 256, 128, k0_pad); // #183
                        rls_buf(PIPE_MTE1, 3, 0); // #3809
                        rls_buf(PIPE_MTE1, add_19, 0); // #3807
                        const Tensor<float, Position::L0C> view_14 = l0c.slot[c_slot][16384]; // #184
                        get_buf(PIPE_M, add_14, 0); // #3810
                        get_buf(PIPE_M, add_15, 0); // #3812
                        get_buf(PIPE_M, add_19, 0); // #3814
                        mmad(view_14, a0, b1_lo, 128, 128, k0_pad, false); // #185
                        rls_buf(PIPE_M, add_19, 0); // #3815
                        rls_buf(PIPE_M, add_15, 0); // #3813
                        rls_buf(PIPE_M, add_14, 0); // #3811
                        l0b_beat_5_state = l0b_beat_4; // #3565
                    } else {
                        l0b_beat_5_state = l0b_beat_3; // #3566
                    }
                    l0b_beat_6_state = (int32_t)(l0b_beat_5_state); // #3567 #3568
                } else {
                    l0b_beat_6_state = l0b_beat_2; // #3569
                }
                const int32_t l0b_beat_6 = (int32_t)(l0b_beat_6_state); // #3570
                const bool cmp_17 = k_len > 128; // #192
                int32_t l0a_beat_2_state = 0; // #3571
                int32_t l0b_beat_14_state = 0; // #3572
                if (cmp_17) { // #242
                    const int32_t k1_len = k_len + -128; // #193
                    const int32_t idiv_50 = k1_len / 16; // #4014
                    const int32_t idiv_51 = k1_len % 16; // #4015
                    const bool idiv_52 = idiv_51 != 0; // #4016
                    const bool idiv_53 = k1_len < 0; // #4017
                    const bool idiv_55 = idiv_53 == false; // #4019
                    const bool idiv_56 = idiv_52 && idiv_55; // #4020
                    const int32_t idiv_57 = (idiv_56) ? (1) : (0); // #4021
                    const int32_t idiv_58 = idiv_50 + idiv_57; // #4022
                    const int32_t k1_pad = idiv_58 * 16; // #194
                    const int32_t and_5 = l0a_beat & 1; // #195
                    const int32_t add_20 = and_5 + 4; // #3817
                    const Tensor<bfloat16_t, Position::L0A> a1 = l0a.slot[and_5]; // #196
                    const int32_t l0a_beat_1 = l0a_beat ^ 1; // #197
                    const Tensor<bfloat16_t, Position::L1> view_15 = l1_x.slot[cur_x_slot_2][16384]; // #198
                    get_buf(PIPE_MTE1, add_20, 0); // #3818
                    get_buf(PIPE_MTE1, cur_x_slot_2, 0); // #3820
                    l1_to_l0<false>(a1, view_15, 128, 256, 128, k1_pad); // #199
                    rls_buf(PIPE_MTE1, cur_x_slot_2, 0); // #3821
                    rls_buf(PIPE_MTE1, add_20, 0); // #3819
                    const int32_t and_6 = l0b_beat_6 & 1; // #200
                    const int32_t add_21 = and_6 + 6; // #3823
                    const Tensor<bfloat16_t, Position::L0B> b0_k1 = l0b.slot[and_6]; // #201
                    const int32_t l0b_beat_7 = l0b_beat_6 ^ 1; // #202
                    const Tensor<bfloat16_t, Position::L1> view_16 = l1_w_hi[32768]; // #203
                    get_buf(PIPE_MTE1, add_21, 0); // #3824
                    get_buf(PIPE_MTE1, 2, 0); // #3826
                    l1_to_l0<false>(b0_k1, view_16, 256, 256, 128, k1_pad); // #204
                    rls_buf(PIPE_MTE1, 2, 0); // #3827
                    rls_buf(PIPE_MTE1, add_21, 0); // #3825
                    const Tensor<float, Position::L0C> view_17 = l0c.slot[c_slot]; // #205
                    get_buf(PIPE_M, add_14, 0); // #3828
                    get_buf(PIPE_M, add_20, 0); // #3830
                    get_buf(PIPE_M, add_21, 0); // #3832
                    mmad(view_17, a1, b0_k1, 128, 128, k1_pad, false); // #206
                    rls_buf(PIPE_M, add_21, 0); // #3833
                    rls_buf(PIPE_M, add_20, 0); // #3831
                    rls_buf(PIPE_M, add_14, 0); // #3829
                    int32_t l0b_beat_9_state = 0; // #3573
                    if (cmp_13) { // #217
                        const int32_t and_7 = l0b_beat_7 & 1; // #208
                        const int32_t add_22 = and_7 + 6; // #3835
                        const Tensor<bfloat16_t, Position::L0B> b1_k1 = l0b.slot[and_7]; // #209
                        const int32_t l0b_beat_8 = l0b_beat_7 ^ 1; // #210
                        const Tensor<bfloat16_t, Position::L1> view_18 = l1_w_hi[34816]; // #211
                        get_buf(PIPE_MTE1, add_22, 0); // #3836
                        get_buf(PIPE_MTE1, 2, 0); // #3838
                        l1_to_l0<false>(b1_k1, view_18, 256, 256, 128, k1_pad); // #212
                        rls_buf(PIPE_MTE1, 2, 0); // #3839
                        rls_buf(PIPE_MTE1, add_22, 0); // #3837
                        const Tensor<float, Position::L0C> view_19 = l0c.slot[c_slot][16384]; // #213
                        get_buf(PIPE_M, add_14, 0); // #3840
                        get_buf(PIPE_M, add_20, 0); // #3842
                        get_buf(PIPE_M, add_22, 0); // #3844
                        mmad(view_19, a1, b1_k1, 128, 128, k1_pad, false); // #214
                        rls_buf(PIPE_M, add_22, 0); // #3845
                        rls_buf(PIPE_M, add_20, 0); // #3843
                        rls_buf(PIPE_M, add_14, 0); // #3841
                        l0b_beat_9_state = l0b_beat_8; // #3574
                    } else {
                        l0b_beat_9_state = l0b_beat_7; // #3575
                    }
                    const int32_t l0b_beat_9 = (int32_t)(l0b_beat_9_state); // #3576
                    int32_t l0b_beat_13_state = 0; // #3577
                    if (cmp_15) { // #239
                        const int32_t and_8 = l0b_beat_9 & 1; // #219
                        const int32_t add_23 = and_8 + 6; // #3847
                        const Tensor<bfloat16_t, Position::L0B> b0_k1_lo = l0b.slot[and_8]; // #220
                        const int32_t l0b_beat_10 = l0b_beat_9 ^ 1; // #221
                        const Tensor<bfloat16_t, Position::L1> view_20 = l1_w_lo[32768]; // #222
                        get_buf(PIPE_MTE1, add_23, 0); // #3848
                        get_buf(PIPE_MTE1, 3, 0); // #3850
                        l1_to_l0<false>(b0_k1_lo, view_20, 256, 256, 128, k1_pad); // #223
                        rls_buf(PIPE_MTE1, 3, 0); // #3851
                        rls_buf(PIPE_MTE1, add_23, 0); // #3849
                        const Tensor<float, Position::L0C> view_21 = l0c.slot[c_slot]; // #224
                        get_buf(PIPE_M, add_14, 0); // #3852
                        get_buf(PIPE_M, add_20, 0); // #3854
                        get_buf(PIPE_M, add_23, 0); // #3856
                        mmad(view_21, a1, b0_k1_lo, 128, 128, k1_pad, false); // #225
                        rls_buf(PIPE_M, add_23, 0); // #3857
                        rls_buf(PIPE_M, add_20, 0); // #3855
                        rls_buf(PIPE_M, add_14, 0); // #3853
                        int32_t l0b_beat_12_state = 0; // #3578
                        if (cmp_13) { // #236
                            const int32_t and_9 = l0b_beat_10 & 1; // #227
                            const int32_t add_24 = and_9 + 6; // #3859
                            const Tensor<bfloat16_t, Position::L0B> b1_k1_lo = l0b.slot[and_9]; // #228
                            const int32_t l0b_beat_11 = l0b_beat_10 ^ 1; // #229
                            const Tensor<bfloat16_t, Position::L1> view_22 = l1_w_lo[34816]; // #230
                            get_buf(PIPE_MTE1, add_24, 0); // #3860
                            get_buf(PIPE_MTE1, 3, 0); // #3862
                            l1_to_l0<false>(b1_k1_lo, view_22, 256, 256, 128, k1_pad); // #231
                            rls_buf(PIPE_MTE1, 3, 0); // #3863
                            rls_buf(PIPE_MTE1, add_24, 0); // #3861
                            const Tensor<float, Position::L0C> view_23 = l0c.slot[c_slot][16384]; // #232
                            get_buf(PIPE_M, add_14, 0); // #3864
                            get_buf(PIPE_M, add_20, 0); // #3866
                            get_buf(PIPE_M, add_24, 0); // #3868
                            mmad(view_23, a1, b1_k1_lo, 128, 128, k1_pad, false); // #233
                            rls_buf(PIPE_M, add_24, 0); // #3869
                            rls_buf(PIPE_M, add_20, 0); // #3867
                            rls_buf(PIPE_M, add_14, 0); // #3865
                            l0b_beat_12_state = l0b_beat_11; // #3579
                        } else {
                            l0b_beat_12_state = l0b_beat_10; // #3580
                        }
                        l0b_beat_13_state = (int32_t)(l0b_beat_12_state); // #3581 #3582
                    } else {
                        l0b_beat_13_state = l0b_beat_9; // #3583
                    }
                    const int32_t l0b_beat_13 = (int32_t)(l0b_beat_13_state); // #3584
                    l0a_beat_2_state = l0a_beat_1; // #3585
                    l0b_beat_14_state = l0b_beat_13; // #3586
                } else {
                    l0a_beat_2_state = l0a_beat; // #3587
                    l0b_beat_14_state = l0b_beat_6; // #3588
                }
                const int32_t l0a_beat_2 = (int32_t)(l0a_beat_2_state); // #3589
                const int32_t l0b_beat_14 = (int32_t)(l0b_beat_14_state); // #3590
                cached_eb_1_state = cached_eb; // #3591
                cached_h_1_state = cached_h; // #3592
                cached_kb_1_state = cached_kb; // #3593
                l0a_beat_3_state = l0a_beat_2; // #3594
                l0b_beat_15_state = l0b_beat_14; // #3595
                x_beat_4_state = x_beat_3; // #3596
            }
            const int32_t cached_eb_1 = (int32_t)(cached_eb_1_state); // #3598
            const int32_t cached_h_1 = (int32_t)(cached_h_1_state); // #3599
            const int32_t cached_kb_1 = (int32_t)(cached_kb_1_state); // #3600
            const int32_t l0a_beat_3 = (int32_t)(l0a_beat_3_state); // #3601
            const int32_t l0b_beat_15 = (int32_t)(l0b_beat_15_state); // #3602
            const int32_t x_beat_4 = (int32_t)(x_beat_4_state); // #3603
            WAIT_VEC<PIPE_S>(0); // #245
            if (K <= 8) { // #246 #257
                const int32_t add_25 = c_slot + 10; // #3871
                const Tensor<float, Position::UB> slot_4 = logits_ub.slot[c_slot]; // #247
                const Tensor<float, Position::UB> view_24 = logits_ub.slot[c_slot]; // #248
                const Tensor<float, Position::L0C> view_25 = l0c.slot[c_slot]; // #249
                get_buf(PIPE_FIX, add_25, 0); // #3872
                get_buf(PIPE_FIX, add_14, 0); // #3874
                l0c_to_ub(view_24, view_25, 64, n_drain, 64, 128, 0, (bool)(0), false, 0.0f, 0, false, false, 1, 0,
                    (uint32_t)(0), 0, 2); // #250
                rls_buf(PIPE_FIX, add_14, 0); // #3875
                rls_buf(PIPE_FIX, add_25, 0); // #3873
                const Tensor<float, Position::UB> slot_5 = logits_ub.slot[c_slot]; // #251
                const Tensor<float, Position::UB> view_26 = logits_ub.slot[c_slot]; // #252
                const Tensor<float, Position::L0C> view_27 = l0c.slot[c_slot][1024]; // #253
                get_buf(PIPE_FIX, add_25, 0); // #3878
                get_buf(PIPE_FIX, add_14, 0); // #3880
                l0c_to_ub(view_26, view_27, 64, n_drain, 64, 128, 0, (bool)(1), false, 0.0f, 0, false, false, 1, 0,
                    (uint32_t)(0), 0, 2); // #254
                rls_buf(PIPE_FIX, add_14, 0); // #3881
                rls_buf(PIPE_FIX, add_25, 0); // #3879
            } else {
                const int32_t add_27 = c_slot + 10; // #3883
                const Tensor<float, Position::UB> slot_6 = logits_ub.slot[c_slot]; // #255
                get_buf(PIPE_FIX, add_27, 0); // #3884
                get_buf(PIPE_FIX, add_14, 0); // #3886
                l0c_to_ub(slot_6, c_buf, 128, n_drain, 256, 128, 1, (bool)(0), false, 0.0f, 0, false, false); // #256
                rls_buf(PIPE_FIX, add_14, 0); // #3887
                rls_buf(PIPE_FIX, add_27, 0); // #3885
            }
            CUBE_READY<PIPE_FIX>(0); // #258
            const int32_t cv_beat = cv_beat_carry_1 ^ 1; // #259
            cached_eb_2_state = cached_eb_1; // #3604
            cached_h_2_state = cached_h_1; // #3605
            cached_kb_2_state = cached_kb_1; // #3606
            cv_beat_1_state = cv_beat; // #3607
            l0a_beat_4_state = l0a_beat_3; // #3608
            l0b_beat_16_state = l0b_beat_15; // #3609
            x_beat_5_state = x_beat_4; // #3610
        }
        const int32_t cached_eb_2 = (int32_t)(cached_eb_2_state); // #3612
        const int32_t cached_h_2 = (int32_t)(cached_h_2_state); // #3613
        const int32_t cached_kb_2 = (int32_t)(cached_kb_2_state); // #3614
        const int32_t cv_beat_1 = (int32_t)(cv_beat_1_state); // #3615
        const int32_t l0a_beat_4 = (int32_t)(l0a_beat_4_state); // #3616
        const int32_t l0b_beat_16 = (int32_t)(l0b_beat_16_state); // #3617
        const int32_t x_beat_5 = (int32_t)(x_beat_5_state); // #3618
        cached_eb_3_state = cached_eb_2; // #3619
        cached_h_3_state = cached_h_2; // #3620
        cached_kb_3_state = cached_kb_2; // #3621
        cv_beat_2_state = cv_beat_1; // #3622
        l0a_beat_5_state = l0a_beat_4; // #3623
        l0b_beat_17_state = l0b_beat_16; // #3624
        x_beat_6_state = x_beat_5; // #3625
    }
    WAIT_VEC<PIPE_S>(0); // #1449
    WAIT_VEC<PIPE_S>(0); // #1449
    return; // #1449
}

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

// Generated Ascend C kernel source.
// clang-format off
#pragma once
#include "../tensorutils_cce.h"
using namespace ascrip;

__aicore__ inline void sol_attn_sequential_raw_kv_m128_kernel_cube(GM_ADDR q_, GM_ADDR k_, GM_ADDR v_, GM_ADDR out_, GM_ADDR lse_, int32_t B, int32_t T, int32_t H, int32_t NT, int32_t NT_Q, int32_t NG, int32_t NT_Q_PAD8, int32_t T_LSE, int32_t sink_start, int32_t sink_end, float scale_log2, float tau, float inv_tail_len, float inv_nt, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> q((__gm__ bfloat16_t*)q_);
    GMTensor<bfloat16_t> k((__gm__ bfloat16_t*)k_);
    GMTensor<bfloat16_t> v((__gm__ bfloat16_t*)v_);
    GMTensor<bfloat16_t> out((__gm__ bfloat16_t*)out_);
    GMTensor<float> lse((__gm__ float*)lse_);
    SetAtomicNone();
    SEvent<PIPE_M, PIPE_FIX, 0, 0> ev_m_fix_ready_1;  // guards result.1 #3206
    SEvent<PIPE_FIX, PIPE_M, 1, 0> ev_fix_m_valid_1;  // guards result.1 #3207
    SEvent<PIPE_MTE1, PIPE_M, 0, 0> ev_mte1_m_ready_1;  // guards l0_k #3212
    SEvent<PIPE_M, PIPE_MTE1, 1, 0> ev_m_mte1_valid_1;  // guards l0_k #3213
    SEvent<PIPE_MTE2, PIPE_MTE1, 0, 0> ev_mte2_mte1_ready_1;  // guards l1_k #3218
    SEvent<PIPE_MTE1, PIPE_MTE2, 1, 0> ev_mte1_mte2_valid_1;  // guards l1_k #3219
    const int32_t mul = B * H;  // #1
    const int32_t mul_1 = mul * NT;  // #2
    const int32_t q_bf16_words = mul_1 * 64;  // #3
    const int32_t k_moment_words = ((mul * NG) * 2) * 128;  // #5 #6 #7
    const int32_t prep_scratch_words = Max(3145728, k_moment_words);  // #8
    const int32_t prep_words = prep_scratch_words + q_bf16_words;  // #9
    const int32_t max_ = Max(prep_words, 8650752);  // #10
    const uint64_t dimension_factor_1 = (uint64_t)(max_);  // #3262
    const uint64_t dimension_product_bits_1 = dimension_factor_1 * 4ULL;  // #3263
    const int64_t dimension_product_1 = (int64_t)(dimension_product_bits_1);  // #3264
    const GMTensor<float> arena((__gm__ float*)(workspace + (0)));  // #11
    const int32_t mul_5 = max_ * 32;  // #12
    const int32_t idiv_1 = mul_5 / 16;  // #5047
    const int32_t idiv_2 = mul_5 % 16;  // #5048
    const bool idiv_3 = idiv_2 != 0;  // #5049
    const bool idiv_4 = mul_5 < 0;  // #5050
    const bool idiv_6 = idiv_4 != false;  // #5052
    const bool idiv_7 = idiv_3 && idiv_6;  // #5053
    const int32_t idiv_8 = (idiv_7) ? (1) : (0);  // #5054
    const int32_t div = idiv_1 - idiv_8;  // #13
    const GMTensor<bfloat16_t> view = arena.as<bfloat16_t>();  // #14
    const int32_t mul_7 = 128 * NT;  // #16
    const GMTensor<bfloat16_t> q_bar_bf16 = arena.as<bfloat16_t>()[(2 * prep_scratch_words)];  // #15 #18 #17
    const GMTensor<float> route_scores = arena;  // #22
    const GMTensor<float> score_ws = arena;  // #23
    const int32_t div_1 = idiv_1 - idiv_8;  // #25
    const GMTensor<bfloat16_t> view_1 = arena.as<bfloat16_t>();  // #26
    const GMTensor<bfloat16_t> p_ws = arena.as<bfloat16_t>()[9437184];  // #27
    const GMTensor<float> pv_ws = arena[7077888];  // #28
    const int32_t mul_14 = mul_1 * 128;  // #31
    const uint64_t dimension_factor_2 = (uint64_t)(mul_14);  // #3265
    const uint64_t dimension_product_bits_2 = dimension_factor_2 * 2ULL;  // #3266
    const int64_t dimension_product_2 = (int64_t)(dimension_product_bits_2);  // #3267
    const int64_t add_220 = dimension_product_1 + dimension_product_2;  // #3268
    const GMTensor<bfloat16_t> kc((__gm__ bfloat16_t*)(workspace + (dimension_product_1)));  // #32
    const GMTensor<bfloat16_t> vc((__gm__ bfloat16_t*)(workspace + (add_220)));  // #36
    const int32_t mul_19 = (B * NT) * H;  // #37 #38
    const int32_t idiv_17 = mul_19 / 16;  // #5063
    const int32_t idiv_18 = mul_19 % 16;  // #5064
    const bool idiv_19 = idiv_18 != 0;  // #5065
    const bool idiv_20 = mul_19 < 0;  // #5066
    const bool idiv_22 = idiv_20 == false;  // #5068
    const bool idiv_23 = idiv_19 && idiv_22;  // #5069
    const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #5070
    const int32_t ceil_div = idiv_17 + idiv_24;  // #39
    const uint64_t dimension_factor_4 = (uint64_t)(ceil_div * 16);  // #40 #3273
    const uint64_t dimension_product_bits_4 = dimension_factor_4 * 4ULL;  // #3274
    const int64_t dimension_product_4 = (int64_t)(dimension_product_bits_4);  // #3275
    const int64_t add_222 = (add_220 + dimension_product_2) + dimension_product_4;  // #3272 #3276
    const int32_t mul_23 = mul * NT_Q;  // #45
    const int32_t mul_24 = mul_23 * NG;  // #46
    const int32_t idiv_25 = mul_24 / 8;  // #5071
    const int32_t idiv_26 = mul_24 % 8;  // #5072
    const bool idiv_27 = idiv_26 != 0;  // #5073
    const bool idiv_28 = mul_24 < 0;  // #5074
    const bool idiv_30 = idiv_28 == false;  // #5076
    const bool idiv_31 = idiv_27 && idiv_30;  // #5077
    const int32_t idiv_32 = (idiv_31) ? (1) : (0);  // #5078
    const int32_t ceil_div_1 = idiv_25 + idiv_32;  // #47
    const int32_t mul_25 = ceil_div_1 * 8;  // #48
    const uint64_t dimension_factor_5 = (uint64_t)(mul_25);  // #3277
    const uint64_t dimension_product_bits_5 = dimension_factor_5 * 8ULL;  // #3278
    const int64_t dimension_product_5 = (int64_t)(dimension_product_bits_5);  // #3279
    const int64_t add_223 = add_222 + dimension_product_5;  // #3280
    const GMTensor<uint64_t> group_approx_mask((__gm__ uint64_t*)(workspace + (add_222)));  // #49
    const int32_t mul_26 = NG * NT_Q;  // #50
    const int32_t mul_27 = mul_26 * H;  // #51
    const int32_t mul_29 = mul * NT_Q_PAD8;  // #54
    const int32_t idiv_33 = mul_29 / 16;  // #5079
    const int32_t idiv_34 = mul_29 % 16;  // #5080
    const bool idiv_35 = idiv_34 != 0;  // #5081
    const bool idiv_36 = mul_29 < 0;  // #5082
    const bool idiv_38 = idiv_36 == false;  // #5084
    const bool idiv_39 = idiv_35 && idiv_38;  // #5085
    const int32_t idiv_40 = (idiv_39) ? (1) : (0);  // #5086
    const int32_t ceil_div_2 = idiv_33 + idiv_40;  // #55
    const int32_t mul_30 = ceil_div_2 * 16;  // #56
    const uint64_t dimension_factor_6 = (uint64_t)(mul_30);  // #3281
    const uint64_t dimension_product_bits_6 = dimension_factor_6 * 4ULL;  // #3282
    const int64_t dimension_product_6 = (int64_t)(dimension_product_bits_6);  // #3283
    const GMTensor<int32_t> flat_exact_cnt((__gm__ int32_t*)(workspace + (add_223)));  // #57
    const int32_t mul_31 = NT_Q_PAD8 * H;  // #58
    const int32_t index_stride = NG * 64;  // #60
    const GMTensor<uint16_t> flat_exact_idx((__gm__ uint16_t*)(workspace + (add_223 + dimension_product_6)));  // #3284 #64 #63
    {  // #313
        PipeBarrier<PIPE_ALL>();  // #3142
        CUBE_READY<PIPE_FIX>(0);  // #3136
        WAIT_VEC<PIPE_S>(0);  // #3137
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #3127
    }
    {  // #457
        PipeBarrier<PIPE_ALL>();  // #3157
        CUBE_READY<PIPE_FIX>(0);  // #3151
        WAIT_VEC<PIPE_S>(0);  // #3152
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #3128
    }
    {  // #871
        const Tensor<bfloat16_t, Position::L1> l1_q((uint64_t)(0));  // #458
        const Tensor<bfloat16_t, Position::L0A> l0_q((uint64_t)(0));  // #459
        const Buff<bfloat16_t, Position::L1, 2> l1_k((uint64_t)(8192), (uint64_t)(32768));  // #460
        const Tensor<bfloat16_t, Position::L0B> l0_k((uint64_t)(0));  // #461
        const Buff<float, Position::L0C, 2> result_1((uint64_t)(0), (uint64_t)(16384));  // #462
        SEvent<PIPE_MTE1, PIPE_MTE2, 1, 1> q_l1_free;  // #463
        SEvent<PIPE_MTE2, PIPE_MTE1, 0, 1> q_l1_ready;  // #464
        SEvent<PIPE_M, PIPE_MTE1, 1, 1> q_l0_free;  // #465
        SEvent<PIPE_MTE1, PIPE_M, 0, 1> q_l0_ready;  // #466
        const int32_t idiv_41 = NT_Q_PAD8 / 16;  // #5087
        const int32_t idiv_42 = NT_Q_PAD8 % 16;  // #5088
        const bool idiv_43 = idiv_42 != 0;  // #5089
        const bool idiv_44 = NT_Q_PAD8 < 0;  // #5090
        const bool idiv_46 = idiv_44 == false;  // #5092
        const bool idiv_47 = idiv_43 && idiv_46;  // #5093
        const int32_t idiv_48 = (idiv_47) ? (1) : (0);  // #5094
        const int32_t q_chunks = idiv_41 + idiv_48;  // #601
        const int32_t group_id = GetCubeIdx();  // #606
        const int32_t mul_47 = (B * H) * q_chunks;  // #607 #608
        const int32_t cube_count = GetCubeNum();  // #609
        const int32_t cast_5 = (int32_t)(cube_count);  // #610
        int32_t chunk_step_3_state = 0;  // #2681
        int32_t k_step_5_state = 0;  // #2682
        for (int32_t task_1 = group_id; task_1 < mul_47; task_1 += cast_5) {  // #2723
            const int32_t chunk_step_carry = (int32_t)(chunk_step_3_state);  // #2684
            const int32_t k_step_carry = (int32_t)(k_step_5_state);  // #2685
            const int32_t idiv_49 = task_1 / q_chunks;  // #5095
            const int32_t idiv_50 = task_1 % q_chunks;  // #5096
            const bool idiv_51 = idiv_50 != 0;  // #5097
            const bool idiv_52 = task_1 < 0;  // #5098
            const bool idiv_53 = q_chunks < 0;  // #5099
            const bool idiv_54 = idiv_52 != idiv_53;  // #5100
            const bool idiv_55 = idiv_51 && idiv_54;  // #5101
            const int32_t idiv_56 = (idiv_55) ? (1) : (0);  // #5102
            const int32_t bh_2 = idiv_49 - idiv_56;  // #611
            const int32_t idiv_57 = bh_2 / H;  // #5103
            const int32_t idiv_58 = bh_2 % H;  // #5104
            const bool idiv_59 = idiv_58 != 0;  // #5105
            const bool idiv_60 = bh_2 < 0;  // #5106
            const bool idiv_62 = idiv_60 != false;  // #5108
            const bool idiv_63 = idiv_59 && idiv_62;  // #5109
            const int32_t idiv_64 = (idiv_63) ? (1) : (0);  // #5110
            const int32_t b_2 = idiv_57 - idiv_64;  // #612
            const int32_t h_2 = ascrip::FloorMod<int32_t>(bh_2, H);  // #613
            const int32_t tile_base = ascrip::FloorMod<int32_t>(task_1, q_chunks) * 16;  // #614 #615
            const int32_t q_base = tile_base * 2;  // #616
            const int32_t q_rows = Min(32, NT - q_base);  // #617 #618
            q_l1_free.wait();  // #625
            if (q_rows < 32) {  // #626 #629
                set_constant_to_l1(l1_q, (bfloat16_t)(0.0f), 256);  // #627
                PipeBarrier<PIPE_MTE2>();  // #628
            }
            if (q_rows > 0) {  // #630 #635
                const GMTensor<bfloat16_t> view_162 = arena.as<bfloat16_t>()[((2 * prep_scratch_words) + (((b_2 * (mul_7 * H)) + (h_2 * mul_7)) + (q_base * 128)))];  // #633
                gm_to_l1_nd2nz(l1_q, view_162, q_rows, 128, 32, 128);  // #634
            }
            q_l1_ready.set();  // #636
            q_l0_free.wait();  // #637
            q_l1_ready.wait();  // #638
            l1_to_l0<false>(l0_q, l1_q, 32, 128, 32, 128);  // #639
            q_l1_free.set();  // #640
            q_l0_ready.set();  // #641
            q_l0_ready.wait();  // #642
            int32_t chunk_step_2_state = chunk_step_carry;  // #2688
            int32_t k_step_4_state = k_step_carry;  // #2689
            for (int32_t first_group_1 = 0; first_group_1 < NG; first_group_1 += 32) {  // #2716
                const int32_t chunk_step_carry_1 = (int32_t)(chunk_step_2_state);  // #2691
                const int32_t k_step_carry_1 = (int32_t)(k_step_4_state);  // #2692
                const int32_t groups_1 = Min(32, NG - first_group_1);  // #649 #650
                const int32_t start_2 = first_group_1 * 64;  // #651
                const int32_t end = start_2 + (groups_1 * 64);  // #652 #653
                WAIT_VEC<PIPE_S>(0);  // #654
                int32_t k_step_3_state = 0;  // #2694
                int32_t k_step_2_state = k_step_carry_1;  // #2695
                for (int32_t key = start_2; key < end; key += 128) {  // #2698
                    const int32_t k_step_carry_2 = (int32_t)(k_step_2_state);  // #2696
                    const int32_t n_keys = Min(128, end - key);  // #655 #656
                    const Tensor<bfloat16_t, Position::L1> l1_keys = l1_k.get(k_step_carry_2);  // #657
                    const int32_t valid_keys = Min(n_keys, NT - key);  // #658 #659
                    ev_mte1_mte2_valid_1.wait();  // #3220
                    if (valid_keys < n_keys) {  // #660 #663
                        set_constant_to_l1(l1_keys, (bfloat16_t)(0.0f), 1024);  // #661
                        PipeBarrier<PIPE_MTE2>();  // #662
                    }
                    const Tensor<bfloat16_t, Position::L1> view_163 = l1_k.get(k_step_carry_2);  // #664
                    const GMTensor<bfloat16_t> view_164 = kc[(((b_2 * ((H * NT) * 128)) + (h_2 * (NT * 128))) + (key * 128))];  // #667
                    gm_to_l1_nd2nz(view_163, view_164, valid_keys, 128, 128, 128);  // #668
                    const Tensor<bfloat16_t, Position::L0B> view_165 = l0_k;  // #669
                    const Tensor<bfloat16_t, Position::L1> view_166 = l1_k.get(k_step_carry_2);  // #670
                    ev_m_mte1_valid_1.wait();  // #3214
                    ev_mte2_mte1_ready_1.set();  // #3221
                    ev_mte2_mte1_ready_1.wait();  // #3222
                    l1_to_l0<false>(view_165, view_166, 128, 128, n_keys, 128);  // #671
                    const Tensor<float, Position::L0C> acc = result_1.get(k_step_carry_2);  // #672
                    const Tensor<float, Position::L0C> view_167 = result_1.get(k_step_carry_2);  // #673
                    const Tensor<bfloat16_t, Position::L0B> view_168 = l0_k;  // #674
                    ev_fix_m_valid_1.wait();  // #3208
                    ev_mte1_m_ready_1.set();  // #3215
                    ev_mte1_m_ready_1.wait();  // #3216
                    mmad(view_167, l0_q, view_168, 32, n_keys, 128, true);  // #675
                    const int32_t col = key - start_2;  // #676
                    const int32_t group_id_1 = GetCubeIdx();  // #677
                    const int32_t mod_3 = chunk_step_carry_1 & 1;  // #678
                    const GMTensor<float> view_169 = arena[(((group_id_1 * 131072) + (mod_3 * 65536)) + col)];  // #681
                    const Tensor<float, Position::L0C> view_170 = result_1.get(k_step_carry_2);  // #682
                    ev_m_fix_ready_1.set();  // #3209
                    ev_m_fix_ready_1.wait();  // #3210
                    l0c_to_gm_nz2nd(view_169, view_170, 32, n_keys, 2048, 32, false, 0.0f, 0, false, false);  // #683
                    k_step_2_state = (int32_t)(k_step_carry_2 + 1);  // #684 #685 #2697
                    ev_fix_m_valid_1.set();  // #3211
                    ev_m_mte1_valid_1.set();  // #3217
                    ev_mte1_mte2_valid_1.set();  // #3223
                }
                const int32_t k_step_2 = (int32_t)(k_step_2_state);  // #2699
                CUBE_READY<PIPE_FIX>(0);  // #688
                k_step_3_state = k_step_2;  // #2700
                const int32_t k_step_3 = (int32_t)(k_step_3_state);  // #2701
                chunk_step_2_state = (int32_t)(chunk_step_carry_1 + 1);  // #850 #851 #2713
                k_step_4_state = k_step_3;  // #2714
            }
            const int32_t chunk_step_2 = (int32_t)(chunk_step_2_state);  // #2717
            const int32_t k_step_4 = (int32_t)(k_step_4_state);  // #2718
            q_l0_free.set();  // #855
            chunk_step_3_state = chunk_step_2;  // #2720
            k_step_5_state = k_step_4;  // #2721
        }
        q_l1_free.wait();  // #3161
        q_l0_free.wait();  // #3162
        WAIT_VEC<PIPE_S>(0);  // #3163
        WAIT_VEC<PIPE_S>(0);  // #3164
        PipeBarrier<PIPE_ALL>();  // #3174
        CUBE_READY<PIPE_FIX>(1);  // #3168
        WAIT_VEC<PIPE_S>(1);  // #3169
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #3129
    }
    {  // #2637
        const GMTensor<float> score_pairs = arena;  // #873
        const GMTensor<bfloat16_t> p_pairs = arena.as<bfloat16_t>()[9437184];  // #874
        const Tensor<bfloat16_t, Position::L1> l1q((uint64_t)(0));  // #875
        const Buff<bfloat16_t, Position::L1, 2> l1k((uint64_t)(32768), (uint64_t)(32768));  // #876
        const Buff<bfloat16_t, Position::L1, 4> l1p((uint64_t)(98304), (uint64_t)(32768));  // #877
        const Buff<bfloat16_t, Position::L1, 4> l1v((uint64_t)(229376), (uint64_t)(32768));  // #878
        const Buff<float, Position::L0C, 2> l0c((uint64_t)(0), (uint64_t)(65536));  // #879
        const Buff<bfloat16_t, Position::L0A, 2> l0a((uint64_t)(0), (uint64_t)(32768));  // #880
        const Buff<bfloat16_t, Position::L0B, 2> l0b((uint64_t)(0), (uint64_t)(32768));  // #881
        CUBE_READY<PIPE_MTE2>(1);  // #902
        CUBE_READY<PIPE_MTE2>(1);  // #902
        CUBE_READY<PIPE_MTE2>(1);  // #902
        CUBE_READY<PIPE_MTE2>(1);  // #902
        SEvent<PIPE_MTE1, PIPE_MTE2, 1, 1> q_input_free;  // #904
        SEvent<PIPE_MTE2, PIPE_MTE1, 0, 4> q_input_ready;  // #905
        DEvent<PIPE_MTE2, PIPE_MTE1, 0, 0, 1> k_local_ready;  // #909
        DEvent<PIPE_MTE1, PIPE_MTE2, 2, 2, 3> k_local_free;  // #910
        DEvent<PIPE_MTE2, PIPE_MTE1, 0, 2, 3> pv_local_ready;  // #911
        DEvent<PIPE_MTE1, PIPE_MTE2, 2, 4, 5> pv_local_free;  // #912
        DEvent<PIPE_MTE1, PIPE_M, 0, 0, 1> ab_local_ready;  // #913
        DEvent<PIPE_M, PIPE_MTE1, 2, 1, 2> ab_local_free;  // #914
        DEvent<PIPE_M, PIPE_FIX, 0, 0, 1> c_local_ready;  // #915
        DEvent<PIPE_FIX, PIPE_M, 2, 1, 2> c_local_free;  // #916
        const int32_t cube_idx = GetCubeIdx();  // #938
        const int32_t cube_count_1 = GetCubeNum();  // #939
        const int32_t core_step = (int32_t)(cube_count_1);  // #940
        const int32_t bh_total_1 = B * H;  // #943
        const int32_t total_tasks = bh_total_1 * NT_Q;  // #944
        int32_t l0ab_cnt_17_state = 0;  // #2724
        int32_t l0c_cnt_12_state = 0;  // #2725
        int32_t l1k_cnt_10_state = 0;  // #2726
        int32_t l1pv_cnt_9_state = 0;  // #2727
        for (int32_t linear_id = cube_idx; linear_id < total_tasks; linear_id += core_step) {  // #3088
            const int32_t l0ab_cnt_carry = (int32_t)(l0ab_cnt_17_state);  // #2728
            const int32_t l0c_cnt_carry = (int32_t)(l0c_cnt_12_state);  // #2729
            const int32_t l1k_cnt_carry = (int32_t)(l1k_cnt_10_state);  // #2730
            const int32_t l1pv_cnt_carry = (int32_t)(l1pv_cnt_9_state);  // #2731
            const int32_t idiv_65 = linear_id / NT_Q;  // #5111
            const int32_t idiv_66 = linear_id % NT_Q;  // #5112
            const bool idiv_67 = idiv_66 != 0;  // #5113
            const bool idiv_68 = linear_id < 0;  // #5114
            const bool idiv_69 = NT_Q < 0;  // #5115
            const bool idiv_70 = idiv_68 != idiv_69;  // #5116
            const bool idiv_71 = idiv_67 && idiv_70;  // #5117
            const int32_t idiv_72 = (idiv_71) ? (1) : (0);  // #5118
            const int32_t bh_3 = idiv_65 - idiv_72;  // #949
            const int32_t q_idx = ascrip::FloorMod<int32_t>(linear_id, NT_Q);  // #950
            const int32_t idiv_73 = bh_3 / H;  // #5119
            const int32_t idiv_74 = bh_3 % H;  // #5120
            const bool idiv_75 = idiv_74 != 0;  // #5121
            const bool idiv_76 = bh_3 < 0;  // #5122
            const bool idiv_78 = idiv_76 != false;  // #5124
            const bool idiv_79 = idiv_75 && idiv_78;  // #5125
            const int32_t idiv_80 = (idiv_79) ? (1) : (0);  // #5126
            const int32_t b_3 = idiv_73 - idiv_80;  // #951
            const int32_t h_3 = ascrip::FloorMod<int32_t>(bh_3, H);  // #952
            const int32_t q_start = q_idx * 128;  // #953
            const int32_t valid_m = Min(128, T - q_start);  // #954 #955
            q_input_free.wait();  // #961
            if (valid_m < 128) {  // #962 #965
                set_constant_to_l1(l1q, (bfloat16_t)(0.0f), 1024);  // #963
                PipeBarrier<PIPE_MTE2>();  // #964
            }
            const GMTensor<bfloat16_t> view_188 = q[(((b_3 * ((T * H) * 128)) + (q_start * (H * 128))) + (h_3 * 128))];  // #968
            gm_to_l1_nd2nz(l1q, view_188, valid_m, 128, 128, H * 128);  // #3098 #969
            q_input_ready.set();  // #970
            q_input_ready.wait();  // #971
            const int32_t exact_total = flat_exact_cnt.load(((b_3 * mul_31) + (h_3 * NT_Q_PAD8)) + q_idx);  // #982 #983 #984 #985 #986
            const int32_t idiv_81 = NG / 6;  // #5127
            const int32_t idiv_82 = NG % 6;  // #5128
            const bool idiv_83 = idiv_82 != 0;  // #5129
            const bool idiv_84 = NG < 0;  // #5130
            const bool idiv_86 = idiv_84 == false;  // #5132
            const bool idiv_87 = idiv_83 && idiv_86;  // #5133
            const int32_t idiv_88 = (idiv_87) ? (1) : (0);  // #5134
            const int32_t approx_beats_1 = idiv_81 + idiv_88;  // #987
            const int32_t idiv_89 = exact_total / 6;  // #5135
            const int32_t idiv_90 = exact_total % 6;  // #5136
            const bool idiv_91 = idiv_90 != 0;  // #5137
            const bool idiv_92 = exact_total < 0;  // #5138
            const bool idiv_94 = idiv_92 == false;  // #5140
            const bool idiv_95 = idiv_91 && idiv_94;  // #5141
            const int32_t idiv_96 = (idiv_95) ? (1) : (0);  // #5142
            const int32_t ceil_div_6 = idiv_89 + idiv_96;  // #988
            const int32_t total_beats = approx_beats_1 + ceil_div_6;  // #989
            const int32_t add_35 = total_beats + 3;  // #1001
            int32_t accum_step_3_state = 0;  // #2732
            int32_t l0ab_cnt_16_state = l0ab_cnt_carry;  // #2733
            int32_t l0c_cnt_11_state = l0c_cnt_carry;  // #2734
            int32_t l1k_cnt_9_state = l1k_cnt_carry;  // #2735
            int32_t l1pv_cnt_8_state = l1pv_cnt_carry;  // #2736
            int32_t ready_lengths_2_state = 0;  // #2737
            for (int32_t beat = 0; beat < add_35; beat += 1) {  // #3078
                const int32_t accum_step_carry = (int32_t)(accum_step_3_state);  // #2738
                const int32_t l0ab_cnt_carry_1 = (int32_t)(l0ab_cnt_16_state);  // #2739
                const int32_t l0c_cnt_carry_1 = (int32_t)(l0c_cnt_11_state);  // #2740
                const int32_t l1k_cnt_carry_1 = (int32_t)(l1k_cnt_9_state);  // #2741
                const int32_t l1pv_cnt_carry_1 = (int32_t)(l1pv_cnt_8_state);  // #2742
                const int32_t ready_lengths_carry = (int32_t)(ready_lengths_2_state);  // #2743
                const bool cmp_18 = beat < total_beats;  // #1004
                int32_t b_len_p_5_state = 0;  // #2744
                int32_t l0ab_cnt_8_state = 0;  // #2745
                int32_t l0c_cnt_8_state = 0;  // #2746
                int32_t l1k_cnt_8_state = 0;  // #2747
                if (cmp_18) {  // #2161
                    const bool approx_p = beat < approx_beats_1;  // #1005
                    const int32_t approx_g_p = beat * 6;  // #1006
                    const int32_t e_base_p = Max(0, beat - approx_beats_1) * 6;  // #1015 #1016 #1017
                    const int32_t b_len_p_1 = Min(6, exact_total - e_base_p);  // #1018 #1019
                    int32_t b_len_p_4_state = 0;  // #2748
                    if (approx_p) {  // #1120
                        const bool cmp_19 = approx_g_p < NG;  // #1022
                        uint64_t mask_0_1_state = 0ULL;  // #2755
                        if (cmp_19) {  // #1033
                            mask_0_1_state = group_approx_mask.load((((b_3 * mul_27) + (h_3 * mul_26)) + (q_idx * NG)) + approx_g_p);  // #1024 #1025 #1026 #1027 #1028 #1029 #1030 #2756
                        } else {
                            mask_0_1_state = 0ULL;  // #2757
                        }
                        const uint64_t mask_0_1 = (uint64_t)(mask_0_1_state);  // #2758
                        const int32_t add_40 = approx_g_p + 1;  // #1034
                        const bool cmp_20 = add_40 < NG;  // #1036
                        uint64_t mask_1_1_state = 0ULL;  // #2759
                        if (cmp_20) {  // #1047
                            mask_1_1_state = group_approx_mask.load((((b_3 * mul_27) + (h_3 * mul_26)) + (q_idx * NG)) + add_40);  // #1038 #1039 #1040 #1041 #1042 #1043 #1044 #2760
                        } else {
                            mask_1_1_state = 0ULL;  // #2761
                        }
                        const uint64_t mask_1_1 = (uint64_t)(mask_1_1_state);  // #2762
                        const int32_t add_44 = approx_g_p + 2;  // #1048
                        const bool cmp_21 = add_44 < NG;  // #1050
                        uint64_t mask_2_1_state = 0ULL;  // #2763
                        if (cmp_21) {  // #1061
                            mask_2_1_state = group_approx_mask.load((((b_3 * mul_27) + (h_3 * mul_26)) + (q_idx * NG)) + add_44);  // #1052 #1053 #1054 #1055 #1056 #1057 #1058 #2764
                        } else {
                            mask_2_1_state = 0ULL;  // #2765
                        }
                        const uint64_t mask_2_1 = (uint64_t)(mask_2_1_state);  // #2766
                        const int32_t add_48 = approx_g_p + 3;  // #1062
                        const bool cmp_22 = add_48 < NG;  // #1064
                        uint64_t mask_3_1_state = 0ULL;  // #2767
                        if (cmp_22) {  // #1075
                            mask_3_1_state = group_approx_mask.load((((b_3 * mul_27) + (h_3 * mul_26)) + (q_idx * NG)) + add_48);  // #1066 #1067 #1068 #1069 #1070 #1071 #1072 #2768
                        } else {
                            mask_3_1_state = 0ULL;  // #2769
                        }
                        const uint64_t mask_3_1 = (uint64_t)(mask_3_1_state);  // #2770
                        const int32_t add_52 = approx_g_p + 4;  // #1076
                        const bool cmp_23 = add_52 < NG;  // #1078
                        uint64_t mask_4_1_state = 0ULL;  // #2771
                        if (cmp_23) {  // #1089
                            mask_4_1_state = group_approx_mask.load((((b_3 * mul_27) + (h_3 * mul_26)) + (q_idx * NG)) + add_52);  // #1080 #1081 #1082 #1083 #1084 #1085 #1086 #2772
                        } else {
                            mask_4_1_state = 0ULL;  // #2773
                        }
                        const uint64_t mask_4_1 = (uint64_t)(mask_4_1_state);  // #2774
                        const int32_t add_56 = approx_g_p + 5;  // #1090
                        const bool cmp_24 = add_56 < NG;  // #1092
                        uint64_t mask_5_1_state = 0ULL;  // #2775
                        if (cmp_24) {  // #1103
                            mask_5_1_state = group_approx_mask.load((((b_3 * mul_27) + (h_3 * mul_26)) + (q_idx * NG)) + add_56);  // #1094 #1095 #1096 #1097 #1098 #1099 #1100 #2776
                        } else {
                            mask_5_1_state = 0ULL;  // #2777
                        }
                        const uint64_t mask_5_1 = (uint64_t)(mask_5_1_state);  // #2778
                        const bool cmp_25 = (((((((mask_0_1 | mask_1_1) | mask_2_1) | mask_3_1) | mask_4_1) | mask_5_1) | 0ULL) | 0ULL) != 0ULL;  // #1104 #1105 #1106 #1107 #1108 #1109 #1110 #1112
                        int32_t b_len_p_3_state = 0;  // #2779
                        if (cmp_25) {  // #1117
                            b_len_p_3_state = Min(6, NG - approx_g_p);  // #1113 #1114 #2780
                        } else {
                            b_len_p_3_state = 0;  // #2781
                        }
                        b_len_p_4_state = (int32_t)(b_len_p_3_state);  // #2782 #2783
                    } else {
                        b_len_p_4_state = b_len_p_1;  // #2790
                    }
                    const int32_t b_len_p_4 = (int32_t)(b_len_p_4_state);  // #2797
                    const bool cmp_26 = b_len_p_4 > 0;  // #1121
                    int32_t l0ab_cnt_7_state = 0;  // #2804
                    int32_t l0c_cnt_7_state = 0;  // #2805
                    int32_t l1k_cnt_7_state = 0;  // #2806
                    if (cmp_26) {  // #2158
                        const int32_t slot_b_p = beat & 3;  // #1122
                        const int32_t pair_len = Min(2, b_len_p_4);  // #1124
                        const bool cmp_27 = pair_len > 0;  // #1125
                        int32_t l0ab_cnt_2_state = 0;  // #2807
                        int32_t l0c_cnt_2_state = 0;  // #2808
                        int32_t l1k_cnt_2_state = 0;  // #2809
                        if (cmp_27) {  // #1254
                            k_local_free.wait();  // #1126
                            if (approx_p) {  // #1223
                                const int32_t first = approx_g_p * 64;  // #1128
                                const Tensor<bfloat16_t, Position::L1> slot_1 = l1k.get(l1k_cnt_carry_1);  // #1129
                                const int32_t rows_3 = Min(pair_len * 64, NT - first);  // #1130 #1131 #1132
                                if (rows_3 < 128) {  // #1133 #1136
                                    set_constant_to_l1(slot_1, (bfloat16_t)(0.0f), 1024);  // #1134
                                    PipeBarrier<PIPE_MTE2>();  // #1135
                                }
                                const Tensor<bfloat16_t, Position::L1> view_189 = l1k.get(l1k_cnt_carry_1);  // #1137
                                const GMTensor<bfloat16_t> view_190 = kc[(((b_3 * ((H * NT) * 128)) + (h_3 * (NT * 128))) + (first * 128))];  // #1140
                                gm_to_l1_nd2nz(view_189, view_190, rows_3, 128, 128, 128);  // #1141
                            } else {
                                const Tensor<bfloat16_t, Position::L1> slot_2 = l1k.get(l1k_cnt_carry_1);  // #1142
                                const int32_t blk0 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + e_base_p));  // #1145 #1146 #1147 #1148 #1149 #1150 #1151 #1152 #1153 #1154 #1155
                                const bool cmp_29 = pair_len == 2;  // #1156
                                int32_t blk1_1_state = 0;  // #2810
                                if (cmp_29) {  // #1172
                                    const int32_t add_66 = e_base_p + 1;  // #1157
                                    blk1_1_state = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_66));  // #1159 #1160 #1161 #1162 #1163 #1164 #1165 #1166 #1167 #1168 #1169 #2811
                                } else {
                                    blk1_1_state = blk0;  // #2812
                                }
                                const int32_t blk1_1 = (int32_t)(blk1_1_state);  // #2813
                                const int32_t start0 = blk0 * 64;  // #1173
                                const int32_t rows0 = Min(64, T - start0);  // #1174 #1175
                                const bool cmp_30 = pair_len == 2;  // #1176
                                int32_t rows1_1_state = 0;  // #2814
                                if (cmp_30) {  // #1182
                                    rows1_1_state = Min(64, T - (blk1_1 * 64));  // #1177 #1178 #1179 #2815
                                } else {
                                    rows1_1_state = 64;  // #2816
                                }
                                const int32_t rows1_1 = (int32_t)(rows1_1_state);  // #2817
                                const bool cmp_31 = pair_len < 2;  // #1183
                                bool choice_1_state = false;  // #2818
                                if (cmp_31) {  // #1191
                                    choice_1_state = true;  // #2819
                                } else {
                                    const bool cmp_32 = rows0 < 64;  // #1184
                                    bool choice_state = false;  // #2820
                                    if (cmp_32) {  // #1188
                                        choice_state = true;  // #2821
                                    } else {
                                        choice_state = rows1_1 < 64;  // #1185 #2822
                                    }
                                    choice_1_state = (bool)(choice_state);  // #2823 #2824
                                }
                                const bool choice_1 = (bool)(choice_1_state);  // #2825
                                if (choice_1) {  // #1194
                                    set_constant_to_l1(slot_2, (bfloat16_t)(0.0f), 1024);  // #1192
                                    PipeBarrier<PIPE_MTE2>();  // #1193
                                }
                                bool choice_2_state = false;  // #2826
                                if (cmp_30) {  // #1200
                                    choice_2_state = blk1_1 == (blk0 + 1);  // #1196 #1197 #2827
                                } else {
                                    choice_2_state = false;  // #2828
                                }
                                const bool choice_2 = (bool)(choice_2_state);  // #2829
                                if (choice_2) {  // #1222
                                    const int32_t rows_4 = rows0 + rows1_1;  // #1201
                                    const Tensor<bfloat16_t, Position::L1> view_191 = l1k.get(l1k_cnt_carry_1);  // #1202
                                    const int32_t sub_60 = (start0 + rows_4) - start0;  // #1203 #1204
                                    const GMTensor<bfloat16_t> view_192 = k[(((b_3 * ((T * H) * 128)) + (start0 * (H * 128))) + (h_3 * 128))];  // #1205
                                    gm_to_l1_nd2nz(view_191, view_192, sub_60, 128, 128, H * 128);  // #3099 #1206
                                } else {
                                    const Tensor<bfloat16_t, Position::L1> view_193 = l1k.get(l1k_cnt_carry_1);  // #1207
                                    const GMTensor<bfloat16_t> view_194 = k[(((b_3 * ((T * H) * 128)) + (start0 * (H * 128))) + (h_3 * 128))];  // #1210
                                    const int32_t mul_223 = H * 128;  // #3100
                                    gm_to_l1_nd2nz(view_193, view_194, rows0, 128, 128, mul_223);  // #1211
                                    if (cmp_30) {  // #1221
                                        const int32_t start1 = blk1_1 * 64;  // #1213
                                        const Tensor<bfloat16_t, Position::L1> view_195 = l1k.get(l1k_cnt_carry_1)[1024];  // #1216
                                        const GMTensor<bfloat16_t> view_196 = k[(((b_3 * ((T * H) * 128)) + (start1 * (H * 128))) + (h_3 * 128))];  // #1219
                                        gm_to_l1_nd2nz(view_195, view_196, rows1_1, 128, 128, mul_223);  // #1220
                                    }
                                }
                            }
                            k_local_ready.set();  // #1224
                            ab_local_free.wait();  // #1225
                            k_local_ready.wait();  // #1226
                            const Tensor<bfloat16_t, Position::L0A> q_tile_l0 = l0a.get(l0ab_cnt_carry_1);  // #1227
                            l1_to_l0<false>(q_tile_l0, l1q, 128, 128, 128, 128);  // #1228
                            const Tensor<bfloat16_t, Position::L0B> slot_3 = l0b.get(l0ab_cnt_carry_1);  // #1229
                            const Tensor<bfloat16_t, Position::L1> slot_4 = l1k.get(l1k_cnt_carry_1);  // #1230
                            l1_to_l0<false>(slot_3, slot_4, 128, 128, 128, 128);  // #1231
                            k_local_free.set();  // #1232
                            ab_local_ready.set();  // #1233
                            c_local_free.wait();  // #1234
                            ab_local_ready.wait();  // #1235
                            const Tensor<float, Position::L0C> slot_5 = l0c.get(l0c_cnt_carry_1);  // #1236
                            const Tensor<bfloat16_t, Position::L0B> slot_6 = l0b.get(l0ab_cnt_carry_1);  // #1237
                            mmad(slot_5, q_tile_l0, slot_6, 128, 128, 128, true);  // #1238
                            ab_local_free.set();  // #1239
                            const int32_t l0ab_cnt_1 = (int32_t)(l0ab_cnt_carry_1 + 1);  // #1240 #1241
                            c_local_ready.set();  // #1242
                            c_local_ready.wait();  // #1243
                            const GMTensor<float> view_197 = arena[((cube_idx * 196608) + (slot_b_p * 49152))];  // #1244
                            const Tensor<float, Position::L0C> slot_7 = l0c.get(l0c_cnt_carry_1);  // #1245
                            l0c_to_gm_nz2nd(view_197, slot_7, 128, 128, 128, 128, false, 0.0f, 0, false, false);  // #1246
                            c_local_free.set();  // #1247
                            const int32_t l1k_cnt_1 = (int32_t)(l1k_cnt_carry_1 + 1);  // #1248 #1249
                            const int32_t l0c_cnt_1 = (int32_t)(l0c_cnt_carry_1 + 1);  // #1250 #1251
                            l0ab_cnt_2_state = l0ab_cnt_1;  // #2830
                            l0c_cnt_2_state = l0c_cnt_1;  // #2831
                            l1k_cnt_2_state = l1k_cnt_1;  // #2832
                        } else {
                            l0ab_cnt_2_state = l0ab_cnt_carry_1;  // #2833
                            l0c_cnt_2_state = l0c_cnt_carry_1;  // #2834
                            l1k_cnt_2_state = l1k_cnt_carry_1;  // #2835
                        }
                        const int32_t l0ab_cnt_2 = (int32_t)(l0ab_cnt_2_state);  // #2836
                        const int32_t l0c_cnt_2 = (int32_t)(l0c_cnt_2_state);  // #2837
                        const int32_t l1k_cnt_2 = (int32_t)(l1k_cnt_2_state);  // #2838
                        const int32_t pair_len_1 = Min(2, b_len_p_4 - 2);  // #1255 #1256
                        const bool cmp_37 = pair_len_1 > 0;  // #1257
                        int32_t l0ab_cnt_4_state = 0;  // #2839
                        int32_t l0c_cnt_4_state = 0;  // #2840
                        int32_t l1k_cnt_4_state = 0;  // #2841
                        if (cmp_37) {  // #1386
                            k_local_free.wait();  // #1258
                            if (approx_p) {  // #1355
                                const int32_t first_1 = (approx_g_p + 2) * 64;  // #1259 #1260
                                const Tensor<bfloat16_t, Position::L1> slot_8 = l1k.get(l1k_cnt_2);  // #1261
                                const int32_t rows_5 = Min(pair_len_1 * 64, NT - first_1);  // #1262 #1263 #1264
                                if (rows_5 < 128) {  // #1265 #1268
                                    set_constant_to_l1(slot_8, (bfloat16_t)(0.0f), 1024);  // #1266
                                    PipeBarrier<PIPE_MTE2>();  // #1267
                                }
                                const Tensor<bfloat16_t, Position::L1> view_198 = l1k.get(l1k_cnt_2);  // #1269
                                const GMTensor<bfloat16_t> view_199 = kc[(((b_3 * ((H * NT) * 128)) + (h_3 * (NT * 128))) + (first_1 * 128))];  // #1272
                                gm_to_l1_nd2nz(view_198, view_199, rows_5, 128, 128, 128);  // #1273
                            } else {
                                const Tensor<bfloat16_t, Position::L1> slot_9 = l1k.get(l1k_cnt_2);  // #1274
                                const int32_t add_80 = e_base_p + 2;  // #1275
                                const int32_t blk0_1 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_80));  // #1277 #1278 #1279 #1280 #1281 #1282 #1283 #1284 #1285 #1286 #1287
                                const bool cmp_39 = pair_len_1 == 2;  // #1288
                                int32_t blk1_3_state = 0;  // #2842
                                if (cmp_39) {  // #1304
                                    const int32_t add_84 = add_80 + 1;  // #1289
                                    blk1_3_state = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_84));  // #1291 #1292 #1293 #1294 #1295 #1296 #1297 #1298 #1299 #1300 #1301 #2843
                                } else {
                                    blk1_3_state = blk0_1;  // #2844
                                }
                                const int32_t blk1_3 = (int32_t)(blk1_3_state);  // #2845
                                const int32_t start0_1 = blk0_1 * 64;  // #1305
                                const int32_t rows0_1 = Min(64, T - start0_1);  // #1306 #1307
                                const bool cmp_40 = pair_len_1 == 2;  // #1308
                                int32_t rows1_3_state = 0;  // #2846
                                if (cmp_40) {  // #1314
                                    rows1_3_state = Min(64, T - (blk1_3 * 64));  // #1309 #1310 #1311 #2847
                                } else {
                                    rows1_3_state = 64;  // #2848
                                }
                                const int32_t rows1_3 = (int32_t)(rows1_3_state);  // #2849
                                const bool cmp_41 = pair_len_1 < 2;  // #1315
                                bool choice_4_state = false;  // #2850
                                if (cmp_41) {  // #1323
                                    choice_4_state = true;  // #2851
                                } else {
                                    const bool cmp_42 = rows0_1 < 64;  // #1316
                                    bool choice_3_state = false;  // #2852
                                    if (cmp_42) {  // #1320
                                        choice_3_state = true;  // #2853
                                    } else {
                                        choice_3_state = rows1_3 < 64;  // #1317 #2854
                                    }
                                    choice_4_state = (bool)(choice_3_state);  // #2855 #2856
                                }
                                const bool choice_4 = (bool)(choice_4_state);  // #2857
                                if (choice_4) {  // #1326
                                    set_constant_to_l1(slot_9, (bfloat16_t)(0.0f), 1024);  // #1324
                                    PipeBarrier<PIPE_MTE2>();  // #1325
                                }
                                bool choice_5_state = false;  // #2858
                                if (cmp_40) {  // #1332
                                    choice_5_state = blk1_3 == (blk0_1 + 1);  // #1328 #1329 #2859
                                } else {
                                    choice_5_state = false;  // #2860
                                }
                                const bool choice_5 = (bool)(choice_5_state);  // #2861
                                if (choice_5) {  // #1354
                                    const int32_t rows_6 = rows0_1 + rows1_3;  // #1333
                                    const Tensor<bfloat16_t, Position::L1> view_200 = l1k.get(l1k_cnt_2);  // #1334
                                    const int32_t sub_69 = (start0_1 + rows_6) - start0_1;  // #1335 #1336
                                    const GMTensor<bfloat16_t> view_201 = k[(((b_3 * ((T * H) * 128)) + (start0_1 * (H * 128))) + (h_3 * 128))];  // #1337
                                    gm_to_l1_nd2nz(view_200, view_201, sub_69, 128, 128, H * 128);  // #3102 #1338
                                } else {
                                    const Tensor<bfloat16_t, Position::L1> view_202 = l1k.get(l1k_cnt_2);  // #1339
                                    const GMTensor<bfloat16_t> view_203 = k[(((b_3 * ((T * H) * 128)) + (start0_1 * (H * 128))) + (h_3 * 128))];  // #1342
                                    const int32_t mul_226 = H * 128;  // #3103
                                    gm_to_l1_nd2nz(view_202, view_203, rows0_1, 128, 128, mul_226);  // #1343
                                    if (cmp_40) {  // #1353
                                        const int32_t start1_1 = blk1_3 * 64;  // #1345
                                        const Tensor<bfloat16_t, Position::L1> view_204 = l1k.get(l1k_cnt_2)[1024];  // #1348
                                        const GMTensor<bfloat16_t> view_205 = k[(((b_3 * ((T * H) * 128)) + (start1_1 * (H * 128))) + (h_3 * 128))];  // #1351
                                        gm_to_l1_nd2nz(view_204, view_205, rows1_3, 128, 128, mul_226);  // #1352
                                    }
                                }
                            }
                            k_local_ready.set();  // #1356
                            ab_local_free.wait();  // #1357
                            k_local_ready.wait();  // #1358
                            const Tensor<bfloat16_t, Position::L0A> q_tile_l0_1 = l0a.get(l0ab_cnt_2);  // #1359
                            l1_to_l0<false>(q_tile_l0_1, l1q, 128, 128, 128, 128);  // #1360
                            const Tensor<bfloat16_t, Position::L0B> slot_10 = l0b.get(l0ab_cnt_2);  // #1361
                            const Tensor<bfloat16_t, Position::L1> slot_11 = l1k.get(l1k_cnt_2);  // #1362
                            l1_to_l0<false>(slot_10, slot_11, 128, 128, 128, 128);  // #1363
                            k_local_free.set();  // #1364
                            ab_local_ready.set();  // #1365
                            c_local_free.wait();  // #1366
                            ab_local_ready.wait();  // #1367
                            const Tensor<float, Position::L0C> slot_12 = l0c.get(l0c_cnt_2);  // #1368
                            const Tensor<bfloat16_t, Position::L0B> slot_13 = l0b.get(l0ab_cnt_2);  // #1369
                            mmad(slot_12, q_tile_l0_1, slot_13, 128, 128, 128, true);  // #1370
                            ab_local_free.set();  // #1371
                            const int32_t l0ab_cnt_3 = (int32_t)(l0ab_cnt_2 + 1);  // #1372 #1373
                            c_local_ready.set();  // #1374
                            c_local_ready.wait();  // #1375
                            const GMTensor<float> view_206 = arena[(((cube_idx * 196608) + (slot_b_p * 49152)) + 16384)];  // #1376
                            const Tensor<float, Position::L0C> slot_14 = l0c.get(l0c_cnt_2);  // #1377
                            l0c_to_gm_nz2nd(view_206, slot_14, 128, 128, 128, 128, false, 0.0f, 0, false, false);  // #1378
                            c_local_free.set();  // #1379
                            const int32_t l1k_cnt_3 = (int32_t)(l1k_cnt_2 + 1);  // #1380 #1381
                            const int32_t l0c_cnt_3 = (int32_t)(l0c_cnt_2 + 1);  // #1382 #1383
                            l0ab_cnt_4_state = l0ab_cnt_3;  // #2862
                            l0c_cnt_4_state = l0c_cnt_3;  // #2863
                            l1k_cnt_4_state = l1k_cnt_3;  // #2864
                        } else {
                            l0ab_cnt_4_state = l0ab_cnt_2;  // #2865
                            l0c_cnt_4_state = l0c_cnt_2;  // #2866
                            l1k_cnt_4_state = l1k_cnt_2;  // #2867
                        }
                        const int32_t l0ab_cnt_4 = (int32_t)(l0ab_cnt_4_state);  // #2868
                        const int32_t l0c_cnt_4 = (int32_t)(l0c_cnt_4_state);  // #2869
                        const int32_t l1k_cnt_4 = (int32_t)(l1k_cnt_4_state);  // #2870
                        const int32_t pair_len_2 = Min(2, b_len_p_4 - 4);  // #1387 #1388
                        const bool cmp_47 = pair_len_2 > 0;  // #1389
                        int32_t l0ab_cnt_6_state = 0;  // #2871
                        int32_t l0c_cnt_6_state = 0;  // #2872
                        int32_t l1k_cnt_6_state = 0;  // #2873
                        if (cmp_47) {  // #1518
                            k_local_free.wait();  // #1390
                            if (approx_p) {  // #1487
                                const int32_t first_2 = (approx_g_p + 4) * 64;  // #1391 #1392
                                const Tensor<bfloat16_t, Position::L1> slot_15 = l1k.get(l1k_cnt_4);  // #1393
                                const int32_t rows_7 = Min(pair_len_2 * 64, NT - first_2);  // #1394 #1395 #1396
                                if (rows_7 < 128) {  // #1397 #1400
                                    set_constant_to_l1(slot_15, (bfloat16_t)(0.0f), 1024);  // #1398
                                    PipeBarrier<PIPE_MTE2>();  // #1399
                                }
                                const Tensor<bfloat16_t, Position::L1> view_207 = l1k.get(l1k_cnt_4);  // #1401
                                const GMTensor<bfloat16_t> view_208 = kc[(((b_3 * ((H * NT) * 128)) + (h_3 * (NT * 128))) + (first_2 * 128))];  // #1404
                                gm_to_l1_nd2nz(view_207, view_208, rows_7, 128, 128, 128);  // #1405
                            } else {
                                const Tensor<bfloat16_t, Position::L1> slot_16 = l1k.get(l1k_cnt_4);  // #1406
                                const int32_t add_98 = e_base_p + 4;  // #1407
                                const int32_t blk0_2 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_98));  // #1409 #1410 #1411 #1412 #1413 #1414 #1415 #1416 #1417 #1418 #1419
                                const bool cmp_49 = pair_len_2 == 2;  // #1420
                                int32_t blk1_5_state = 0;  // #2874
                                if (cmp_49) {  // #1436
                                    const int32_t add_102 = add_98 + 1;  // #1421
                                    blk1_5_state = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_102));  // #1423 #1424 #1425 #1426 #1427 #1428 #1429 #1430 #1431 #1432 #1433 #2875
                                } else {
                                    blk1_5_state = blk0_2;  // #2876
                                }
                                const int32_t blk1_5 = (int32_t)(blk1_5_state);  // #2877
                                const int32_t start0_2 = blk0_2 * 64;  // #1437
                                const int32_t rows0_2 = Min(64, T - start0_2);  // #1438 #1439
                                const bool cmp_50 = pair_len_2 == 2;  // #1440
                                int32_t rows1_5_state = 0;  // #2878
                                if (cmp_50) {  // #1446
                                    rows1_5_state = Min(64, T - (blk1_5 * 64));  // #1441 #1442 #1443 #2879
                                } else {
                                    rows1_5_state = 64;  // #2880
                                }
                                const int32_t rows1_5 = (int32_t)(rows1_5_state);  // #2881
                                const bool cmp_51 = pair_len_2 < 2;  // #1447
                                bool choice_7_state = false;  // #2882
                                if (cmp_51) {  // #1455
                                    choice_7_state = true;  // #2883
                                } else {
                                    const bool cmp_52 = rows0_2 < 64;  // #1448
                                    bool choice_6_state = false;  // #2884
                                    if (cmp_52) {  // #1452
                                        choice_6_state = true;  // #2885
                                    } else {
                                        choice_6_state = rows1_5 < 64;  // #1449 #2886
                                    }
                                    choice_7_state = (bool)(choice_6_state);  // #2887 #2888
                                }
                                const bool choice_7 = (bool)(choice_7_state);  // #2889
                                if (choice_7) {  // #1458
                                    set_constant_to_l1(slot_16, (bfloat16_t)(0.0f), 1024);  // #1456
                                    PipeBarrier<PIPE_MTE2>();  // #1457
                                }
                                bool choice_8_state = false;  // #2890
                                if (cmp_50) {  // #1464
                                    choice_8_state = blk1_5 == (blk0_2 + 1);  // #1460 #1461 #2891
                                } else {
                                    choice_8_state = false;  // #2892
                                }
                                const bool choice_8 = (bool)(choice_8_state);  // #2893
                                if (choice_8) {  // #1486
                                    const int32_t rows_8 = rows0_2 + rows1_5;  // #1465
                                    const Tensor<bfloat16_t, Position::L1> view_209 = l1k.get(l1k_cnt_4);  // #1466
                                    const int32_t sub_78 = (start0_2 + rows_8) - start0_2;  // #1467 #1468
                                    const GMTensor<bfloat16_t> view_210 = k[(((b_3 * ((T * H) * 128)) + (start0_2 * (H * 128))) + (h_3 * 128))];  // #1469
                                    gm_to_l1_nd2nz(view_209, view_210, sub_78, 128, 128, H * 128);  // #3105 #1470
                                } else {
                                    const Tensor<bfloat16_t, Position::L1> view_211 = l1k.get(l1k_cnt_4);  // #1471
                                    const GMTensor<bfloat16_t> view_212 = k[(((b_3 * ((T * H) * 128)) + (start0_2 * (H * 128))) + (h_3 * 128))];  // #1474
                                    const int32_t mul_229 = H * 128;  // #3106
                                    gm_to_l1_nd2nz(view_211, view_212, rows0_2, 128, 128, mul_229);  // #1475
                                    if (cmp_50) {  // #1485
                                        const int32_t start1_2 = blk1_5 * 64;  // #1477
                                        const Tensor<bfloat16_t, Position::L1> view_213 = l1k.get(l1k_cnt_4)[1024];  // #1480
                                        const GMTensor<bfloat16_t> view_214 = k[(((b_3 * ((T * H) * 128)) + (start1_2 * (H * 128))) + (h_3 * 128))];  // #1483
                                        gm_to_l1_nd2nz(view_213, view_214, rows1_5, 128, 128, mul_229);  // #1484
                                    }
                                }
                            }
                            k_local_ready.set();  // #1488
                            ab_local_free.wait();  // #1489
                            k_local_ready.wait();  // #1490
                            const Tensor<bfloat16_t, Position::L0A> q_tile_l0_2 = l0a.get(l0ab_cnt_4);  // #1491
                            l1_to_l0<false>(q_tile_l0_2, l1q, 128, 128, 128, 128);  // #1492
                            const Tensor<bfloat16_t, Position::L0B> slot_17 = l0b.get(l0ab_cnt_4);  // #1493
                            const Tensor<bfloat16_t, Position::L1> slot_18 = l1k.get(l1k_cnt_4);  // #1494
                            l1_to_l0<false>(slot_17, slot_18, 128, 128, 128, 128);  // #1495
                            k_local_free.set();  // #1496
                            ab_local_ready.set();  // #1497
                            c_local_free.wait();  // #1498
                            ab_local_ready.wait();  // #1499
                            const Tensor<float, Position::L0C> slot_19 = l0c.get(l0c_cnt_4);  // #1500
                            const Tensor<bfloat16_t, Position::L0B> slot_20 = l0b.get(l0ab_cnt_4);  // #1501
                            mmad(slot_19, q_tile_l0_2, slot_20, 128, 128, 128, true);  // #1502
                            ab_local_free.set();  // #1503
                            const int32_t l0ab_cnt_5 = (int32_t)(l0ab_cnt_4 + 1);  // #1504 #1505
                            c_local_ready.set();  // #1506
                            c_local_ready.wait();  // #1507
                            const GMTensor<float> view_215 = arena[(((cube_idx * 196608) + (slot_b_p * 49152)) + 32768)];  // #1508
                            const Tensor<float, Position::L0C> slot_21 = l0c.get(l0c_cnt_4);  // #1509
                            l0c_to_gm_nz2nd(view_215, slot_21, 128, 128, 128, 128, false, 0.0f, 0, false, false);  // #1510
                            c_local_free.set();  // #1511
                            const int32_t l1k_cnt_5 = (int32_t)(l1k_cnt_4 + 1);  // #1512 #1513
                            const int32_t l0c_cnt_5 = (int32_t)(l0c_cnt_4 + 1);  // #1514 #1515
                            l0ab_cnt_6_state = l0ab_cnt_5;  // #2894
                            l0c_cnt_6_state = l0c_cnt_5;  // #2895
                            l1k_cnt_6_state = l1k_cnt_5;  // #2896
                        } else {
                            l0ab_cnt_6_state = l0ab_cnt_4;  // #2897
                            l0c_cnt_6_state = l0c_cnt_4;  // #2898
                            l1k_cnt_6_state = l1k_cnt_4;  // #2899
                        }
                        const int32_t l0ab_cnt_6 = (int32_t)(l0ab_cnt_6_state);  // #2900
                        const int32_t l0c_cnt_6 = (int32_t)(l0c_cnt_6_state);  // #2901
                        const int32_t l1k_cnt_6 = (int32_t)(l1k_cnt_6_state);  // #2902
                        CUBE_READY<PIPE_FIX>(0);  // #1519
                        const int32_t pair_len_6 = Min(2, b_len_p_4);  // #1560
                        if (pair_len_6 > 0) {  // #1562 #1656
                            if (approx_p) {  // #1645
                            } else {
                                if (0 < pair_len_6) {  // #1578 #1610
                                    const uint16_t load_6 = flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + e_base_p);  // #1582 #1583 #1584 #1585 #1586 #1587 #1588 #1589 #1590 #1591
                                }
                                if (1 < pair_len_6) {  // #1612 #1644
                                    const int32_t blk_p_2 = e_base_p + 1;  // #1614
                                    const uint16_t load_7 = flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + blk_p_2);  // #1616 #1617 #1618 #1619 #1620 #1621 #1622 #1623 #1624 #1625
                                }
                            }
                        }
                        const int32_t pair_len_7 = Min(2, b_len_p_4 - 2);  // #1657 #1658
                        if (pair_len_7 > 0) {  // #1660 #1754
                            if (approx_p) {  // #1743
                            } else {
                                if (0 < pair_len_7) {  // #1676 #1708
                                    const int32_t add_125 = e_base_p + 2;  // #1677
                                    const uint16_t load_8 = flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_125);  // #1680 #1681 #1682 #1683 #1684 #1685 #1686 #1687 #1688 #1689
                                }
                                if (1 < pair_len_7) {  // #1710 #1742
                                    const int32_t blk_p_6 = (e_base_p + 2) + 1;  // #1711 #1712
                                    const uint16_t load_9 = flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + blk_p_6);  // #1714 #1715 #1716 #1717 #1718 #1719 #1720 #1721 #1722 #1723
                                }
                            }
                        }
                        const int32_t pair_len_8 = Min(2, b_len_p_4 - 4);  // #1755 #1756
                        if (pair_len_8 > 0) {  // #1758 #1852
                            if (approx_p) {  // #1841
                            } else {
                                if (0 < pair_len_8) {  // #1774 #1806
                                    const int32_t add_133 = e_base_p + 4;  // #1775
                                    const uint16_t load_10 = flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_133);  // #1778 #1779 #1780 #1781 #1782 #1783 #1784 #1785 #1786 #1787
                                }
                                if (1 < pair_len_8) {  // #1808 #1840
                                    const int32_t blk_p_10 = (e_base_p + 4) + 1;  // #1809 #1810
                                    const uint16_t load_11 = flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + blk_p_10);  // #1812 #1813 #1814 #1815 #1816 #1817 #1818 #1819 #1820 #1821
                                }
                            }
                        }
                        l0ab_cnt_7_state = l0ab_cnt_6;  // #2951
                        l0c_cnt_7_state = l0c_cnt_6;  // #2952
                        l1k_cnt_7_state = l1k_cnt_6;  // #2953
                    } else {
                        l0ab_cnt_7_state = l0ab_cnt_carry_1;  // #2954
                        l0c_cnt_7_state = l0c_cnt_carry_1;  // #2955
                        l1k_cnt_7_state = l1k_cnt_carry_1;  // #2956
                    }
                    const int32_t l0ab_cnt_7 = (int32_t)(l0ab_cnt_7_state);  // #2957
                    const int32_t l0c_cnt_7 = (int32_t)(l0c_cnt_7_state);  // #2958
                    const int32_t l1k_cnt_7 = (int32_t)(l1k_cnt_7_state);  // #2959
                    b_len_p_5_state = b_len_p_4;  // #2960
                    l0ab_cnt_8_state = l0ab_cnt_7;  // #2961
                    l0c_cnt_8_state = l0c_cnt_7;  // #2962
                    l1k_cnt_8_state = l1k_cnt_7;  // #2963
                } else {
                    b_len_p_5_state = 0;  // #2964
                    l0ab_cnt_8_state = l0ab_cnt_carry_1;  // #2965
                    l0c_cnt_8_state = l0c_cnt_carry_1;  // #2966
                    l1k_cnt_8_state = l1k_cnt_carry_1;  // #2967
                }
                const int32_t b_len_p_5 = (int32_t)(b_len_p_5_state);  // #2968
                const int32_t l0ab_cnt_8 = (int32_t)(l0ab_cnt_8_state);  // #2969
                const int32_t l0c_cnt_8 = (int32_t)(l0c_cnt_8_state);  // #2970
                const int32_t l1k_cnt_8 = (int32_t)(l1k_cnt_8_state);  // #2971
                WAIT_VEC<PIPE_S>(1);  // #2163
                const int32_t ready_lengths_1 = ((ready_lengths_carry & 4095) << 4) | b_len_p_5;  // #2164 #2165 #2166
                const int32_t b_len_c = ready_lengths_1 >> 12;  // #2167
                const bool cmp_96 = b_len_c > 0;  // #2168
                int32_t accum_step_2_state = 0;  // #2972
                int32_t l0ab_cnt_15_state = 0;  // #2973
                int32_t l0c_cnt_10_state = 0;  // #2974
                int32_t l1pv_cnt_7_state = 0;  // #2975
                if (cmp_96) {  // #2593
                    const int32_t consumed = beat + -3;  // #2169
                    const int32_t slot_22 = consumed & 3;  // #2170
                    const bool approx_c = consumed < approx_beats_1;  // #2171
                    const int32_t approx_g_c = consumed * 6;  // #2172
                    const int32_t e_base_c = Max(0, consumed - approx_beats_1) * 6;  // #2173 #2174 #2175
                    c_local_free.wait();  // #2176
                    const int32_t pair_len_12 = Min(2, b_len_c);  // #2178
                    const bool cmp_97 = pair_len_12 > 0;  // #2179
                    int32_t l0ab_cnt_10_state = 0;  // #2976
                    int32_t l1pv_cnt_2_state = 0;  // #2977
                    if (cmp_97) {  // #2304
                        pv_local_free.wait();  // #2180
                        const Tensor<bfloat16_t, Position::L1> slot_23 = l1p.get(l1pv_cnt_carry_1);  // #2181
                        const GMTensor<bfloat16_t> view_246 = arena.as<bfloat16_t>()[(9437184 + ((cube_idx * 196608) + (slot_22 * 49152)))];  // #2182
                        gm_to_l1_nd2nz(slot_23, view_246, 128, 128, 128, 128);  // #2183
                        if (approx_c) {  // #2280
                            const int32_t first_3 = approx_g_c * 64;  // #2185
                            const Tensor<bfloat16_t, Position::L1> slot_24 = l1v.get(l1pv_cnt_carry_1);  // #2186
                            const int32_t rows_9 = Min(pair_len_12 * 64, NT - first_3);  // #2187 #2188 #2189
                            if (rows_9 < 128) {  // #2190 #2193
                                set_constant_to_l1(slot_24, (bfloat16_t)(0.0f), 1024);  // #2191
                                PipeBarrier<PIPE_MTE2>();  // #2192
                            }
                            const Tensor<bfloat16_t, Position::L1> view_247 = l1v.get(l1pv_cnt_carry_1);  // #2194
                            const GMTensor<bfloat16_t> view_248 = vc[(((b_3 * ((H * NT) * 128)) + (h_3 * (NT * 128))) + (first_3 * 128))];  // #2197
                            gm_to_l1_nd2nz(view_247, view_248, rows_9, 128, 128, 128);  // #2198
                        } else {
                            const Tensor<bfloat16_t, Position::L1> slot_25 = l1v.get(l1pv_cnt_carry_1);  // #2199
                            const int32_t blk0_3 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + e_base_c));  // #2202 #2203 #2204 #2205 #2206 #2207 #2208 #2209 #2210 #2211 #2212
                            const bool cmp_99 = pair_len_12 == 2;  // #2213
                            int32_t blk1_7_state = 0;  // #2978
                            if (cmp_99) {  // #2229
                                const int32_t add_168 = e_base_c + 1;  // #2214
                                blk1_7_state = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_168));  // #2216 #2217 #2218 #2219 #2220 #2221 #2222 #2223 #2224 #2225 #2226 #2979
                            } else {
                                blk1_7_state = blk0_3;  // #2980
                            }
                            const int32_t blk1_7 = (int32_t)(blk1_7_state);  // #2981
                            const int32_t start0_3 = blk0_3 * 64;  // #2230
                            const int32_t rows0_3 = Min(64, T - start0_3);  // #2231 #2232
                            const bool cmp_100 = pair_len_12 == 2;  // #2233
                            int32_t rows1_7_state = 0;  // #2982
                            if (cmp_100) {  // #2239
                                rows1_7_state = Min(64, T - (blk1_7 * 64));  // #2234 #2235 #2236 #2983
                            } else {
                                rows1_7_state = 64;  // #2984
                            }
                            const int32_t rows1_7 = (int32_t)(rows1_7_state);  // #2985
                            const bool cmp_101 = pair_len_12 < 2;  // #2240
                            bool choice_19_state = false;  // #2986
                            if (cmp_101) {  // #2248
                                choice_19_state = true;  // #2987
                            } else {
                                const bool cmp_102 = rows0_3 < 64;  // #2241
                                bool choice_18_state = false;  // #2988
                                if (cmp_102) {  // #2245
                                    choice_18_state = true;  // #2989
                                } else {
                                    choice_18_state = rows1_7 < 64;  // #2242 #2990
                                }
                                choice_19_state = (bool)(choice_18_state);  // #2991 #2992
                            }
                            const bool choice_19 = (bool)(choice_19_state);  // #2993
                            if (choice_19) {  // #2251
                                set_constant_to_l1(slot_25, (bfloat16_t)(0.0f), 1024);  // #2249
                                PipeBarrier<PIPE_MTE2>();  // #2250
                            }
                            bool choice_20_state = false;  // #2994
                            if (cmp_100) {  // #2257
                                choice_20_state = blk1_7 == (blk0_3 + 1);  // #2253 #2254 #2995
                            } else {
                                choice_20_state = false;  // #2996
                            }
                            const bool choice_20 = (bool)(choice_20_state);  // #2997
                            if (choice_20) {  // #2279
                                const int32_t rows_10 = rows0_3 + rows1_7;  // #2258
                                const Tensor<bfloat16_t, Position::L1> view_249 = l1v.get(l1pv_cnt_carry_1);  // #2259
                                const int32_t sub_121 = (start0_3 + rows_10) - start0_3;  // #2260 #2261
                                const GMTensor<bfloat16_t> view_250 = v[(((b_3 * ((T * H) * 128)) + (start0_3 * (H * 128))) + (h_3 * 128))];  // #2262
                                gm_to_l1_nd2nz(view_249, view_250, sub_121, 128, 128, H * 128);  // #3108 #2263
                            } else {
                                const Tensor<bfloat16_t, Position::L1> view_251 = l1v.get(l1pv_cnt_carry_1);  // #2264
                                const GMTensor<bfloat16_t> view_252 = v[(((b_3 * ((T * H) * 128)) + (start0_3 * (H * 128))) + (h_3 * 128))];  // #2267
                                const int32_t mul_232 = H * 128;  // #3109
                                gm_to_l1_nd2nz(view_251, view_252, rows0_3, 128, 128, mul_232);  // #2268
                                if (cmp_100) {  // #2278
                                    const int32_t start1_3 = blk1_7 * 64;  // #2270
                                    const Tensor<bfloat16_t, Position::L1> view_253 = l1v.get(l1pv_cnt_carry_1)[1024];  // #2273
                                    const GMTensor<bfloat16_t> view_254 = v[(((b_3 * ((T * H) * 128)) + (start1_3 * (H * 128))) + (h_3 * 128))];  // #2276
                                    gm_to_l1_nd2nz(view_253, view_254, rows1_7, 128, 128, mul_232);  // #2277
                                }
                            }
                        }
                        pv_local_ready.set();  // #2281
                        ab_local_free.wait();  // #2282
                        pv_local_ready.wait();  // #2283
                        const Tensor<bfloat16_t, Position::L0A> slot_26 = l0a.get(l0ab_cnt_8);  // #2284
                        const Tensor<bfloat16_t, Position::L1> slot_27 = l1p.get(l1pv_cnt_carry_1);  // #2285
                        l1_to_l0<false>(slot_26, slot_27, 128, 128, 128, 128);  // #2286
                        const Tensor<bfloat16_t, Position::L0B> slot_28 = l0b.get(l0ab_cnt_8);  // #2287
                        const Tensor<bfloat16_t, Position::L1> slot_29 = l1v.get(l1pv_cnt_carry_1);  // #2288
                        l1_to_l0<true>(slot_28, slot_29, 128, 128, 128, 128);  // #2289
                        pv_local_free.set();  // #2290
                        ab_local_ready.set();  // #2291
                        ab_local_ready.wait();  // #2292
                        const Tensor<float, Position::L0C> slot_30 = l0c.get(l0c_cnt_8);  // #2293
                        const Tensor<bfloat16_t, Position::L0A> slot_31 = l0a.get(l0ab_cnt_8);  // #2294
                        const Tensor<bfloat16_t, Position::L0B> slot_32 = l0b.get(l0ab_cnt_8);  // #2295
                        mmad(slot_30, slot_31, slot_32, 128, 128, 128, true);  // #2296
                        ab_local_free.set();  // #2297
                        const int32_t l0ab_cnt_9 = (int32_t)(l0ab_cnt_8 + 1);  // #2298 #2299
                        const int32_t l1pv_cnt_1 = (int32_t)(l1pv_cnt_carry_1 + 1);  // #2300 #2301
                        l0ab_cnt_10_state = l0ab_cnt_9;  // #2998
                        l1pv_cnt_2_state = l1pv_cnt_1;  // #2999
                    } else {
                        l0ab_cnt_10_state = l0ab_cnt_8;  // #3000
                        l1pv_cnt_2_state = l1pv_cnt_carry_1;  // #3001
                    }
                    const int32_t l0ab_cnt_10 = (int32_t)(l0ab_cnt_10_state);  // #3002
                    const int32_t l1pv_cnt_2 = (int32_t)(l1pv_cnt_2_state);  // #3003
                    const int32_t pair_len_13 = Min(2, b_len_c - 2);  // #2305 #2306
                    const bool cmp_107 = pair_len_13 > 0;  // #2307
                    int32_t l0ab_cnt_12_state = 0;  // #3004
                    int32_t l1pv_cnt_4_state = 0;  // #3005
                    if (cmp_107) {  // #2433
                        pv_local_free.wait();  // #2308
                        const Tensor<bfloat16_t, Position::L1> slot_33 = l1p.get(l1pv_cnt_2);  // #2309
                        const GMTensor<bfloat16_t> view_255 = arena.as<bfloat16_t>()[(9437184 + (((cube_idx * 196608) + (slot_22 * 49152)) + 16384))];  // #2310
                        gm_to_l1_nd2nz(slot_33, view_255, 128, 128, 128, 128);  // #2311
                        if (approx_c) {  // #2408
                            const int32_t first_4 = (approx_g_c + 2) * 64;  // #2312 #2313
                            const Tensor<bfloat16_t, Position::L1> slot_34 = l1v.get(l1pv_cnt_2);  // #2314
                            const int32_t rows_11 = Min(pair_len_13 * 64, NT - first_4);  // #2315 #2316 #2317
                            if (rows_11 < 128) {  // #2318 #2321
                                set_constant_to_l1(slot_34, (bfloat16_t)(0.0f), 1024);  // #2319
                                PipeBarrier<PIPE_MTE2>();  // #2320
                            }
                            const Tensor<bfloat16_t, Position::L1> view_256 = l1v.get(l1pv_cnt_2);  // #2322
                            const GMTensor<bfloat16_t> view_257 = vc[(((b_3 * ((H * NT) * 128)) + (h_3 * (NT * 128))) + (first_4 * 128))];  // #2325
                            gm_to_l1_nd2nz(view_256, view_257, rows_11, 128, 128, 128);  // #2326
                        } else {
                            const Tensor<bfloat16_t, Position::L1> slot_35 = l1v.get(l1pv_cnt_2);  // #2327
                            const int32_t add_181 = e_base_c + 2;  // #2328
                            const int32_t blk0_4 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_181));  // #2330 #2331 #2332 #2333 #2334 #2335 #2336 #2337 #2338 #2339 #2340
                            const bool cmp_109 = pair_len_13 == 2;  // #2341
                            int32_t blk1_9_state = 0;  // #3006
                            if (cmp_109) {  // #2357
                                const int32_t add_185 = add_181 + 1;  // #2342
                                blk1_9_state = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_185));  // #2344 #2345 #2346 #2347 #2348 #2349 #2350 #2351 #2352 #2353 #2354 #3007
                            } else {
                                blk1_9_state = blk0_4;  // #3008
                            }
                            const int32_t blk1_9 = (int32_t)(blk1_9_state);  // #3009
                            const int32_t start0_4 = blk0_4 * 64;  // #2358
                            const int32_t rows0_4 = Min(64, T - start0_4);  // #2359 #2360
                            const bool cmp_110 = pair_len_13 == 2;  // #2361
                            int32_t rows1_9_state = 0;  // #3010
                            if (cmp_110) {  // #2367
                                rows1_9_state = Min(64, T - (blk1_9 * 64));  // #2362 #2363 #2364 #3011
                            } else {
                                rows1_9_state = 64;  // #3012
                            }
                            const int32_t rows1_9 = (int32_t)(rows1_9_state);  // #3013
                            const bool cmp_111 = pair_len_13 < 2;  // #2368
                            bool choice_22_state = false;  // #3014
                            if (cmp_111) {  // #2376
                                choice_22_state = true;  // #3015
                            } else {
                                const bool cmp_112 = rows0_4 < 64;  // #2369
                                bool choice_21_state = false;  // #3016
                                if (cmp_112) {  // #2373
                                    choice_21_state = true;  // #3017
                                } else {
                                    choice_21_state = rows1_9 < 64;  // #2370 #3018
                                }
                                choice_22_state = (bool)(choice_21_state);  // #3019 #3020
                            }
                            const bool choice_22 = (bool)(choice_22_state);  // #3021
                            if (choice_22) {  // #2379
                                set_constant_to_l1(slot_35, (bfloat16_t)(0.0f), 1024);  // #2377
                                PipeBarrier<PIPE_MTE2>();  // #2378
                            }
                            bool choice_23_state = false;  // #3022
                            if (cmp_110) {  // #2385
                                choice_23_state = blk1_9 == (blk0_4 + 1);  // #2381 #2382 #3023
                            } else {
                                choice_23_state = false;  // #3024
                            }
                            const bool choice_23 = (bool)(choice_23_state);  // #3025
                            if (choice_23) {  // #2407
                                const int32_t rows_12 = rows0_4 + rows1_9;  // #2386
                                const Tensor<bfloat16_t, Position::L1> view_258 = l1v.get(l1pv_cnt_2);  // #2387
                                const int32_t sub_130 = (start0_4 + rows_12) - start0_4;  // #2388 #2389
                                const GMTensor<bfloat16_t> view_259 = v[(((b_3 * ((T * H) * 128)) + (start0_4 * (H * 128))) + (h_3 * 128))];  // #2390
                                gm_to_l1_nd2nz(view_258, view_259, sub_130, 128, 128, H * 128);  // #3111 #2391
                            } else {
                                const Tensor<bfloat16_t, Position::L1> view_260 = l1v.get(l1pv_cnt_2);  // #2392
                                const GMTensor<bfloat16_t> view_261 = v[(((b_3 * ((T * H) * 128)) + (start0_4 * (H * 128))) + (h_3 * 128))];  // #2395
                                const int32_t mul_235 = H * 128;  // #3112
                                gm_to_l1_nd2nz(view_260, view_261, rows0_4, 128, 128, mul_235);  // #2396
                                if (cmp_110) {  // #2406
                                    const int32_t start1_4 = blk1_9 * 64;  // #2398
                                    const Tensor<bfloat16_t, Position::L1> view_262 = l1v.get(l1pv_cnt_2)[1024];  // #2401
                                    const GMTensor<bfloat16_t> view_263 = v[(((b_3 * ((T * H) * 128)) + (start1_4 * (H * 128))) + (h_3 * 128))];  // #2404
                                    gm_to_l1_nd2nz(view_262, view_263, rows1_9, 128, 128, mul_235);  // #2405
                                }
                            }
                        }
                        pv_local_ready.set();  // #2409
                        ab_local_free.wait();  // #2410
                        pv_local_ready.wait();  // #2411
                        const Tensor<bfloat16_t, Position::L0A> slot_36 = l0a.get(l0ab_cnt_10);  // #2412
                        const Tensor<bfloat16_t, Position::L1> slot_37 = l1p.get(l1pv_cnt_2);  // #2413
                        l1_to_l0<false>(slot_36, slot_37, 128, 128, 128, 128);  // #2414
                        const Tensor<bfloat16_t, Position::L0B> slot_38 = l0b.get(l0ab_cnt_10);  // #2415
                        const Tensor<bfloat16_t, Position::L1> slot_39 = l1v.get(l1pv_cnt_2);  // #2416
                        l1_to_l0<true>(slot_38, slot_39, 128, 128, 128, 128);  // #2417
                        pv_local_free.set();  // #2418
                        ab_local_ready.set();  // #2419
                        ab_local_ready.wait();  // #2420
                        PipeBarrier<PIPE_M>();  // #2421
                        const Tensor<float, Position::L0C> slot_40 = l0c.get(l0c_cnt_8);  // #2422
                        const Tensor<bfloat16_t, Position::L0A> slot_41 = l0a.get(l0ab_cnt_10);  // #2423
                        const Tensor<bfloat16_t, Position::L0B> slot_42 = l0b.get(l0ab_cnt_10);  // #2424
                        mmad(slot_40, slot_41, slot_42, 128, 128, 128, false);  // #2425
                        ab_local_free.set();  // #2426
                        const int32_t l0ab_cnt_11 = (int32_t)(l0ab_cnt_10 + 1);  // #2427 #2428
                        const int32_t l1pv_cnt_3 = (int32_t)(l1pv_cnt_2 + 1);  // #2429 #2430
                        l0ab_cnt_12_state = l0ab_cnt_11;  // #3026
                        l1pv_cnt_4_state = l1pv_cnt_3;  // #3027
                    } else {
                        l0ab_cnt_12_state = l0ab_cnt_10;  // #3028
                        l1pv_cnt_4_state = l1pv_cnt_2;  // #3029
                    }
                    const int32_t l0ab_cnt_12 = (int32_t)(l0ab_cnt_12_state);  // #3030
                    const int32_t l1pv_cnt_4 = (int32_t)(l1pv_cnt_4_state);  // #3031
                    const int32_t pair_len_14 = Min(2, b_len_c - 4);  // #2434 #2435
                    const bool cmp_117 = pair_len_14 > 0;  // #2436
                    int32_t l0ab_cnt_14_state = 0;  // #3032
                    int32_t l1pv_cnt_6_state = 0;  // #3033
                    if (cmp_117) {  // #2562
                        pv_local_free.wait();  // #2437
                        const Tensor<bfloat16_t, Position::L1> slot_43 = l1p.get(l1pv_cnt_4);  // #2438
                        const GMTensor<bfloat16_t> view_264 = arena.as<bfloat16_t>()[(9437184 + (((cube_idx * 196608) + (slot_22 * 49152)) + 32768))];  // #2439
                        gm_to_l1_nd2nz(slot_43, view_264, 128, 128, 128, 128);  // #2440
                        if (approx_c) {  // #2537
                            const int32_t first_5 = (approx_g_c + 4) * 64;  // #2441 #2442
                            const Tensor<bfloat16_t, Position::L1> slot_44 = l1v.get(l1pv_cnt_4);  // #2443
                            const int32_t rows_13 = Min(pair_len_14 * 64, NT - first_5);  // #2444 #2445 #2446
                            if (rows_13 < 128) {  // #2447 #2450
                                set_constant_to_l1(slot_44, (bfloat16_t)(0.0f), 1024);  // #2448
                                PipeBarrier<PIPE_MTE2>();  // #2449
                            }
                            const Tensor<bfloat16_t, Position::L1> view_265 = l1v.get(l1pv_cnt_4);  // #2451
                            const GMTensor<bfloat16_t> view_266 = vc[(((b_3 * ((H * NT) * 128)) + (h_3 * (NT * 128))) + (first_5 * 128))];  // #2454
                            gm_to_l1_nd2nz(view_265, view_266, rows_13, 128, 128, 128);  // #2455
                        } else {
                            const Tensor<bfloat16_t, Position::L1> slot_45 = l1v.get(l1pv_cnt_4);  // #2456
                            const int32_t add_198 = e_base_c + 4;  // #2457
                            const int32_t blk0_5 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_198));  // #2459 #2460 #2461 #2462 #2463 #2464 #2465 #2466 #2467 #2468 #2469
                            const bool cmp_119 = pair_len_14 == 2;  // #2470
                            int32_t blk1_11_state = 0;  // #3034
                            if (cmp_119) {  // #2486
                                const int32_t add_202 = add_198 + 1;  // #2471
                                blk1_11_state = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_202));  // #2473 #2474 #2475 #2476 #2477 #2478 #2479 #2480 #2481 #2482 #2483 #3035
                            } else {
                                blk1_11_state = blk0_5;  // #3036
                            }
                            const int32_t blk1_11 = (int32_t)(blk1_11_state);  // #3037
                            const int32_t start0_5 = blk0_5 * 64;  // #2487
                            const int32_t rows0_5 = Min(64, T - start0_5);  // #2488 #2489
                            const bool cmp_120 = pair_len_14 == 2;  // #2490
                            int32_t rows1_11_state = 0;  // #3038
                            if (cmp_120) {  // #2496
                                rows1_11_state = Min(64, T - (blk1_11 * 64));  // #2491 #2492 #2493 #3039
                            } else {
                                rows1_11_state = 64;  // #3040
                            }
                            const int32_t rows1_11 = (int32_t)(rows1_11_state);  // #3041
                            const bool cmp_121 = pair_len_14 < 2;  // #2497
                            bool choice_25_state = false;  // #3042
                            if (cmp_121) {  // #2505
                                choice_25_state = true;  // #3043
                            } else {
                                const bool cmp_122 = rows0_5 < 64;  // #2498
                                bool choice_24_state = false;  // #3044
                                if (cmp_122) {  // #2502
                                    choice_24_state = true;  // #3045
                                } else {
                                    choice_24_state = rows1_11 < 64;  // #2499 #3046
                                }
                                choice_25_state = (bool)(choice_24_state);  // #3047 #3048
                            }
                            const bool choice_25 = (bool)(choice_25_state);  // #3049
                            if (choice_25) {  // #2508
                                set_constant_to_l1(slot_45, (bfloat16_t)(0.0f), 1024);  // #2506
                                PipeBarrier<PIPE_MTE2>();  // #2507
                            }
                            bool choice_26_state = false;  // #3050
                            if (cmp_120) {  // #2514
                                choice_26_state = blk1_11 == (blk0_5 + 1);  // #2510 #2511 #3051
                            } else {
                                choice_26_state = false;  // #3052
                            }
                            const bool choice_26 = (bool)(choice_26_state);  // #3053
                            if (choice_26) {  // #2536
                                const int32_t rows_14 = rows0_5 + rows1_11;  // #2515
                                const Tensor<bfloat16_t, Position::L1> view_267 = l1v.get(l1pv_cnt_4);  // #2516
                                const int32_t sub_139 = (start0_5 + rows_14) - start0_5;  // #2517 #2518
                                const GMTensor<bfloat16_t> view_268 = v[(((b_3 * ((T * H) * 128)) + (start0_5 * (H * 128))) + (h_3 * 128))];  // #2519
                                gm_to_l1_nd2nz(view_267, view_268, sub_139, 128, 128, H * 128);  // #3114 #2520
                            } else {
                                const Tensor<bfloat16_t, Position::L1> view_269 = l1v.get(l1pv_cnt_4);  // #2521
                                const GMTensor<bfloat16_t> view_270 = v[(((b_3 * ((T * H) * 128)) + (start0_5 * (H * 128))) + (h_3 * 128))];  // #2524
                                const int32_t mul_238 = H * 128;  // #3115
                                gm_to_l1_nd2nz(view_269, view_270, rows0_5, 128, 128, mul_238);  // #2525
                                if (cmp_120) {  // #2535
                                    const int32_t start1_5 = blk1_11 * 64;  // #2527
                                    const Tensor<bfloat16_t, Position::L1> view_271 = l1v.get(l1pv_cnt_4)[1024];  // #2530
                                    const GMTensor<bfloat16_t> view_272 = v[(((b_3 * ((T * H) * 128)) + (start1_5 * (H * 128))) + (h_3 * 128))];  // #2533
                                    gm_to_l1_nd2nz(view_271, view_272, rows1_11, 128, 128, mul_238);  // #2534
                                }
                            }
                        }
                        pv_local_ready.set();  // #2538
                        ab_local_free.wait();  // #2539
                        pv_local_ready.wait();  // #2540
                        const Tensor<bfloat16_t, Position::L0A> slot_46 = l0a.get(l0ab_cnt_12);  // #2541
                        const Tensor<bfloat16_t, Position::L1> slot_47 = l1p.get(l1pv_cnt_4);  // #2542
                        l1_to_l0<false>(slot_46, slot_47, 128, 128, 128, 128);  // #2543
                        const Tensor<bfloat16_t, Position::L0B> slot_48 = l0b.get(l0ab_cnt_12);  // #2544
                        const Tensor<bfloat16_t, Position::L1> slot_49 = l1v.get(l1pv_cnt_4);  // #2545
                        l1_to_l0<true>(slot_48, slot_49, 128, 128, 128, 128);  // #2546
                        pv_local_free.set();  // #2547
                        ab_local_ready.set();  // #2548
                        ab_local_ready.wait();  // #2549
                        PipeBarrier<PIPE_M>();  // #2550
                        const Tensor<float, Position::L0C> slot_50 = l0c.get(l0c_cnt_8);  // #2551
                        const Tensor<bfloat16_t, Position::L0A> slot_51 = l0a.get(l0ab_cnt_12);  // #2552
                        const Tensor<bfloat16_t, Position::L0B> slot_52 = l0b.get(l0ab_cnt_12);  // #2553
                        mmad(slot_50, slot_51, slot_52, 128, 128, 128, false);  // #2554
                        ab_local_free.set();  // #2555
                        const int32_t l0ab_cnt_13 = (int32_t)(l0ab_cnt_12 + 1);  // #2556 #2557
                        const int32_t l1pv_cnt_5 = (int32_t)(l1pv_cnt_4 + 1);  // #2558 #2559
                        l0ab_cnt_14_state = l0ab_cnt_13;  // #3054
                        l1pv_cnt_6_state = l1pv_cnt_5;  // #3055
                    } else {
                        l0ab_cnt_14_state = l0ab_cnt_12;  // #3056
                        l1pv_cnt_6_state = l1pv_cnt_4;  // #3057
                    }
                    const int32_t l0ab_cnt_14 = (int32_t)(l0ab_cnt_14_state);  // #3058
                    const int32_t l1pv_cnt_6 = (int32_t)(l1pv_cnt_6_state);  // #3059
                    c_local_ready.set();  // #2563
                    c_local_ready.wait();  // #2564
                    const GMTensor<float> view_273 = arena[(7077888 + ((cube_idx * 65536) + (slot_22 * 16384)))];  // #2565
                    const Tensor<float, Position::L0C> slot_53 = l0c.get(l0c_cnt_8);  // #2566
                    l0c_to_gm_nz2nd(view_273, slot_53, 128, 128, 128, 128, false, 0.0f, 0, false, false);  // #2567
                    c_local_free.set();  // #2568
                    CUBE_READY<PIPE_FIX>(2);  // #2569
                    const int32_t accum_step_1 = (int32_t)(accum_step_carry + 1);  // #2587 #2588
                    const int32_t l0c_cnt_9 = (int32_t)(l0c_cnt_8 + 1);  // #2589 #2590
                    accum_step_2_state = accum_step_1;  // #3060
                    l0ab_cnt_15_state = l0ab_cnt_14;  // #3061
                    l0c_cnt_10_state = l0c_cnt_9;  // #3062
                    l1pv_cnt_7_state = l1pv_cnt_6;  // #3063
                } else {
                    accum_step_2_state = accum_step_carry;  // #3064
                    l0ab_cnt_15_state = l0ab_cnt_8;  // #3065
                    l0c_cnt_10_state = l0c_cnt_8;  // #3066
                    l1pv_cnt_7_state = l1pv_cnt_carry_1;  // #3067
                }
                const int32_t accum_step_2 = (int32_t)(accum_step_2_state);  // #3068
                const int32_t l0ab_cnt_15 = (int32_t)(l0ab_cnt_15_state);  // #3069
                const int32_t l0c_cnt_10 = (int32_t)(l0c_cnt_10_state);  // #3070
                const int32_t l1pv_cnt_7 = (int32_t)(l1pv_cnt_7_state);  // #3071
                CUBE_READY<PIPE_MTE2>(1);  // #2594
                accum_step_3_state = accum_step_2;  // #3072
                l0ab_cnt_16_state = l0ab_cnt_15;  // #3073
                l0c_cnt_11_state = l0c_cnt_10;  // #3074
                l1k_cnt_9_state = l1k_cnt_8;  // #3075
                l1pv_cnt_8_state = l1pv_cnt_7;  // #3076
                ready_lengths_2_state = ready_lengths_1;  // #3077
            }
            const int32_t l0ab_cnt_16 = (int32_t)(l0ab_cnt_16_state);  // #3080
            const int32_t l0c_cnt_11 = (int32_t)(l0c_cnt_11_state);  // #3081
            const int32_t l1k_cnt_9 = (int32_t)(l1k_cnt_9_state);  // #3082
            const int32_t l1pv_cnt_8 = (int32_t)(l1pv_cnt_8_state);  // #3083
            WAIT_VEC<PIPE_S>(1);  // #2597
            CUBE_READY<PIPE_MTE2>(1);  // #2598
            WAIT_VEC<PIPE_S>(1);  // #2599
            CUBE_READY<PIPE_MTE2>(1);  // #2600
            WAIT_VEC<PIPE_S>(1);  // #2601
            CUBE_READY<PIPE_MTE2>(1);  // #2602
            PipeBarrier<PIPE_ALL>();  // #2607
            q_input_free.set();  // #2608
            l0ab_cnt_17_state = l0ab_cnt_16;  // #3084
            l0c_cnt_12_state = l0c_cnt_11;  // #3085
            l1k_cnt_10_state = l1k_cnt_9;  // #3086
            l1pv_cnt_9_state = l1pv_cnt_8;  // #3087
        }
        WAIT_VEC<PIPE_S>(0);  // #3178
        WAIT_VEC<PIPE_S>(0);  // #3179
        WAIT_VEC<PIPE_S>(2);  // #3186
        WAIT_VEC<PIPE_S>(2);  // #3187
        q_input_free.wait();  // #3189
        k_local_free.wait();  // #3190
        k_local_free.wait();  // #3191
        pv_local_free.wait();  // #3192
        pv_local_free.wait();  // #3193
        ab_local_free.wait();  // #3194
        ab_local_free.wait();  // #3195
        c_local_free.wait();  // #3196
        c_local_free.wait();  // #3197
        PipeBarrier<PIPE_ALL>();  // #3200
        WAIT_VEC<PIPE_S>(3);  // #3198
        CUBE_READY<PIPE_FIX>(3);  // #3199
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #3130
    }
    return;  // #2638
}

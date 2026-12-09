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
#include "reduce_qkv.h"
#include "zero_summaries.h"
#include "reset_key_moments.h"
#include "add_key_moments.h"
#include "normalize_key_moments.h"
#include "project_diag_threshold.h"
#include "pack_score_rows.h"
#include "init_rows.h"
#include "softmax_single_block.h"
#include "softmax_partial_block.h"
#include "fill_invalid_scores.h"
#include "softmax_ascending.h"
#include "scale_masked_scores.h"
#include "softmax_ascending_1.h"
#include "softmax_descending.h"
#include "finish_stats.h"
#include "finish_single_product.h"
#include "final_merge.h"
#include "copy_product.h"
#include "accumulate.h"

__aicore__ inline void sol_attn_a5_sequential_raw_kv_m128_cube(GM_ADDR q_, GM_ADDR k_, GM_ADDR v_, GM_ADDR out_, GM_ADDR lse_, int32_t BH, int32_t T, int32_t H, int32_t NT, int32_t QT, int32_t NG, int32_t NP, int32_t QT8, int32_t TL, int32_t sink_begin, int32_t sink_end, float scale, float log2_scale, float tau, float inv_tail_len, float inv_nt, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> q((__gm__ bfloat16_t*)q_);
    GMTensor<bfloat16_t> k((__gm__ bfloat16_t*)k_);
    GMTensor<bfloat16_t> v((__gm__ bfloat16_t*)v_);
    GMTensor<bfloat16_t> out((__gm__ bfloat16_t*)out_);
    GMTensor<float> lse((__gm__ float*)lse_);
    const int32_t mul_1 = (BH * NP) * 128;  // #1 #2
    const uint64_t dimension_factor_1 = (uint64_t)(mul_1);  // #6827
    const uint64_t dimension_product_bits_1 = dimension_factor_1 * 2ULL;  // #6828
    const int64_t dimension_product_1 = (int64_t)(dimension_product_bits_1);  // #6829
    const GMTensor<bfloat16_t> kc((__gm__ bfloat16_t*)(workspace + (0)));  // #3
    const int32_t mul_3 = (BH * NP) * 128;  // #4 #5
    const uint64_t dimension_factor_2 = (uint64_t)(mul_3);  // #6830
    const uint64_t dimension_product_bits_2 = dimension_factor_2 * 2ULL;  // #6831
    const int64_t dimension_product_2 = (int64_t)(dimension_product_bits_2);  // #6832
    const int64_t add_35 = dimension_product_1 + dimension_product_2;  // #6833
    const GMTensor<bfloat16_t> vc((__gm__ bfloat16_t*)(workspace + (dimension_product_1)));  // #6
    const int32_t mul_5 = (BH * NP) * 128;  // #7 #8
    const uint64_t dimension_factor_3 = (uint64_t)(mul_5);  // #6834
    const uint64_t dimension_product_bits_3 = dimension_factor_3 * 4ULL;  // #6835
    const int64_t dimension_product_3 = (int64_t)(dimension_product_bits_3);  // #6836
    const int64_t add_36 = add_35 + dimension_product_3;  // #6837
    const GMTensor<float> kc_f32((__gm__ float*)(workspace + (add_35)));  // #9
    const int32_t mul_7 = (BH * NT) * 128;  // #10 #11
    const uint64_t dimension_factor_4 = (uint64_t)(mul_7);  // #6838
    const uint64_t dimension_product_bits_4 = dimension_factor_4 * 4ULL;  // #6839
    const int64_t dimension_product_4 = (int64_t)(dimension_product_bits_4);  // #6840
    const GMTensor<float> q_bar((__gm__ float*)(workspace + (add_36)));  // #12
    const int32_t idiv_1 = NT / 16;  // #7468
    const int32_t idiv_2 = NT % 16;  // #7469
    const bool idiv_3 = idiv_2 != 0;  // #7470
    const bool idiv_4 = NT < 0;  // #7471
    const bool idiv_6 = idiv_4 == false;  // #7473
    const bool idiv_7 = idiv_3 && idiv_6;  // #7474
    const int32_t idiv_8 = (idiv_7) ? (1) : (0);  // #7475
    const int32_t ceil_div = idiv_1 + idiv_8;  // #13
    const int32_t threshold_pitch = ceil_div * 16;  // #14
    const uint64_t dimension_factor_5 = (uint64_t)(BH * threshold_pitch);  // #15 #6842
    const uint64_t dimension_product_bits_5 = dimension_factor_5 * 4ULL;  // #6843
    const int64_t dimension_product_5 = (int64_t)(dimension_product_bits_5);  // #6844
    const int32_t mul_9 = BH * QT;  // #17
    const int32_t mul_10 = mul_9 * NG;  // #18
    const int32_t idiv_9 = mul_10 / 8;  // #7476
    const int32_t idiv_10 = mul_10 % 8;  // #7477
    const bool idiv_11 = idiv_10 != 0;  // #7478
    const bool idiv_12 = mul_10 < 0;  // #7479
    const bool idiv_14 = idiv_12 == false;  // #7481
    const bool idiv_15 = idiv_11 && idiv_14;  // #7482
    const int32_t idiv_16 = (idiv_15) ? (1) : (0);  // #7483
    const int32_t ceil_div_1 = idiv_9 + idiv_16;  // #19
    const uint64_t dimension_factor_6 = (uint64_t)(ceil_div_1 * 8);  // #20 #6846
    const uint64_t dimension_product_bits_6 = dimension_factor_6 * 8ULL;  // #6847
    const int64_t dimension_product_6 = (int64_t)(dimension_product_bits_6);  // #6848
    const int64_t add_39 = ((add_36 + dimension_product_4) + dimension_product_5) + dimension_product_6;  // #6841 #6845 #6849
    const int32_t mul_13 = BH * QT8;  // #24
    const int32_t idiv_17 = mul_13 / 16;  // #7484
    const int32_t idiv_18 = mul_13 % 16;  // #7485
    const bool idiv_19 = idiv_18 != 0;  // #7486
    const bool idiv_20 = mul_13 < 0;  // #7487
    const bool idiv_22 = idiv_20 == false;  // #7489
    const bool idiv_23 = idiv_19 && idiv_22;  // #7490
    const int32_t idiv_24 = (idiv_23) ? (1) : (0);  // #7491
    const int32_t ceil_div_2 = idiv_17 + idiv_24;  // #25
    const int32_t mul_14 = ceil_div_2 * 16;  // #26
    const uint64_t dimension_factor_7 = (uint64_t)(mul_14);  // #6850
    const uint64_t dimension_product_bits_7 = dimension_factor_7 * 4ULL;  // #6851
    const int64_t dimension_product_7 = (int64_t)(dimension_product_bits_7);  // #6852
    const GMTensor<int32_t> exact_count((__gm__ int32_t*)(workspace + (add_39)));  // #27
    const int32_t mul_16 = mul_9 * NP;  // #30
    const int32_t idiv_25 = mul_16 / 32;  // #7492
    const int32_t idiv_26 = mul_16 % 32;  // #7493
    const bool idiv_27 = idiv_26 != 0;  // #7494
    const bool idiv_28 = mul_16 < 0;  // #7495
    const bool idiv_30 = idiv_28 == false;  // #7497
    const bool idiv_31 = idiv_27 && idiv_30;  // #7498
    const int32_t idiv_32 = (idiv_31) ? (1) : (0);  // #7499
    const int32_t ceil_div_3 = idiv_25 + idiv_32;  // #31
    const GMTensor<uint16_t> exact_idx((__gm__ uint16_t*)(workspace + (add_39 + dimension_product_7)));  // #6853 #33 #32
    {  // #192
        PipeBarrier<PIPE_ALL>();  // #6776
        WAIT_VEC<PIPE_S>(0);  // #6774
        CUBE_READY<PIPE_FIX>(0);  // #6775
        ALLCUBE_READY<PIPE_FIX>(0);  // #6782
        ALLCUBE_WAIT<PIPE_S>(0);  // #6783
        CUBE_READY<PIPE_FIX>(0);  // #6784
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #6770
    }
    {  // #377
        PipeBarrier<PIPE_ALL>();  // #6790
        WAIT_VEC<PIPE_S>(0);  // #6788
        CUBE_READY<PIPE_FIX>(0);  // #6789
        ALLCUBE_READY<PIPE_FIX>(0);  // #6796
        ALLCUBE_WAIT<PIPE_S>(0);  // #6797
        CUBE_READY<PIPE_FIX>(0);  // #6798
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #6771
    }
    {  // #875
        const Buff<uint8_t, Position::L0A, 2> _l0a((uint64_t)(0), (uint64_t)(32768));  // #5890
        const Buff<uint8_t, Position::L0B, 2> _l0b((uint64_t)(0), (uint64_t)(32768));  // #5891
        int32_t _l0acnt = 0;  // #5893
        int32_t _l0bcnt = 0;  // #5894
        const Tensor<float, Position::L1> l1q((uint64_t)(0));  // #378
        const Tensor<float, Position::L1> l1k((uint64_t)(16384));  // #379
        const Tensor<float, Position::L0C> accum((uint64_t)(0));  // #380
        const Buff<float, Position::UB, 2> scores((uint64_t)(0), (uint64_t)(4096));  // #381
        const int32_t idiv_33 = NT / 32;  // #7500
        const int32_t idiv_34 = NT % 32;  // #7501
        const bool idiv_35 = idiv_34 != 0;  // #7502
        const bool idiv_36 = NT < 0;  // #7503
        const bool idiv_38 = idiv_36 == false;  // #7505
        const bool idiv_39 = idiv_35 && idiv_38;  // #7506
        const int32_t idiv_40 = (idiv_39) ? (1) : (0);  // #7507
        const int32_t q_stripes = idiv_33 + idiv_40;  // #388
        SetHF32Mode(false);  // #391
        const int32_t group_id = GetCubeIdx();  // #392
        const int32_t mul_29 = BH * q_stripes;  // #393
        const int32_t cube_count = GetCubeNum();  // #394
        int32_t score_step_3_state = 0;  // #5778
        for (int32_t stripe = group_id; stripe < mul_29; stripe += cube_count) {  // #5791
            const int32_t score_step_carry = (int32_t)(score_step_3_state);  // #5779
            const int32_t idiv_41 = stripe / q_stripes;  // #7508
            const int32_t idiv_42 = stripe % q_stripes;  // #7509
            const bool idiv_43 = idiv_42 != 0;  // #7510
            const bool idiv_44 = stripe < 0;  // #7511
            const bool idiv_45 = q_stripes < 0;  // #7512
            const bool idiv_46 = idiv_44 != idiv_45;  // #7513
            const bool idiv_47 = idiv_43 && idiv_46;  // #7514
            const int32_t idiv_48 = (idiv_47) ? (1) : (0);  // #7515
            const int32_t bh_2 = idiv_41 - idiv_48;  // #395
            const int32_t q_base = ascrip::FloorMod<int32_t>(stripe, q_stripes) * 32;  // #396 #397
            int32_t score_step_2_state = score_step_carry;  // #5780
            for (int32_t group = 0; group < NG; group += 1) {  // #5788
                const int32_t score_step_carry_1 = (int32_t)(score_step_2_state);  // #5781
                const int32_t slot_1 = score_step_carry_1 & 1;  // #7052
                const int32_t add_1 = slot_1 + 7;  // #7053
                const Tensor<float, Position::UB> score = scores.slot[slot_1];  // #412
                WAIT_VEC<PIPE_S>(0);  // #414
                const int32_t query_rows = Min(32, NT - q_base);  // #415 #416
                if (group == 0) {  // #417 #431
                    if (query_rows < 32) {  // #418 #421
                        get_buf(PIPE_MTE2, 4, 0);  // #7054
                        set_constant_to_l1(l1q, (float)(0.0f), 512);  // #419
                        rls_buf(PIPE_MTE2, 4, 0);  // #7055
                        PipeBarrier<PIPE_MTE2>();  // #420
                    }
                    const Tensor<float, Position::L1> view_17 = l1q;  // #422
                    const GMTensor<float> view_18 = q_bar[(((bh_2 * NT) + q_base) * 128)];  // #423 #424 #429
                    get_buf(PIPE_MTE2, 4, 0);  // #7056
                    gm_to_l1_nd2nz(view_17, view_18, query_rows, 128, 32, 128);  // #430
                    rls_buf(PIPE_MTE2, 4, 0);  // #7057
                }
                const int32_t col = group * 64;  // #432
                const GMTensor<float> view_19 = kc_f32[(((bh_2 * NP) + col) * 128)];  // #433 #434 #439
                get_buf(PIPE_MTE2, 5, 0);  // #7058
                gm_to_l1_nd2nz(l1k, view_19, 64, 128, 64, 128);  // #440
                rls_buf(PIPE_MTE2, 5, 0);  // #7059
                const int32_t slot_2 = _l0acnt & 1;  // #7060
                const Tensor<uint8_t, Position::L0A> l0a_slot = _l0a.slot[slot_2];  // #5896
                const Tensor<float, Position::L0A> l0a_view = _l0a.slot[slot_2].as<float>();  // #5897
                const int32_t slot_3 = _l0bcnt & 1;  // #7061
                const int32_t add_2 = slot_3 + 2;  // #7062
                const Tensor<uint8_t, Position::L0B> l0b_slot = _l0b.slot[slot_3];  // #5898
                const Tensor<float, Position::L0B> l0b_view = _l0b.slot[slot_3].as<float>();  // #5899
                get_buf(PIPE_MTE1, slot_2, 0);  // #7063
                get_buf(PIPE_MTE1, 4, 0);  // #7065
                l1_to_l0<false>(l0a_view, l1q, 32, 128, 32, 128);  // #5900
                rls_buf(PIPE_MTE1, 4, 0);  // #7066
                rls_buf(PIPE_MTE1, slot_2, 0);  // #7064
                get_buf(PIPE_MTE1, add_2, 0);  // #7067
                get_buf(PIPE_MTE1, 5, 0);  // #7069
                l1_to_l0<false>(l0b_view, l1k, 64, 128, 64, 128);  // #5901
                rls_buf(PIPE_MTE1, 5, 0);  // #7070
                rls_buf(PIPE_MTE1, add_2, 0);  // #7068
                get_buf(PIPE_M, 6, 0);  // #7071
                get_buf(PIPE_M, slot_2, 0);  // #7073
                get_buf(PIPE_M, add_2, 0);  // #7075
                mmad(accum, l0a_view, l0b_view, 32, 64, 128, true);  // #5902
                rls_buf(PIPE_M, add_2, 0);  // #7076
                rls_buf(PIPE_M, slot_2, 0);  // #7074
                rls_buf(PIPE_M, 6, 0);  // #7072
                _l0acnt = _l0acnt + 1;  // #5903 #5904
                _l0bcnt = _l0bcnt + 1;  // #5905 #5906
                get_buf(PIPE_FIX, add_1, 0);  // #7077
                get_buf(PIPE_FIX, 6, 0);  // #7079
                l0c_to_ub(score, accum, 32, 64, 64, 32, 1, (bool)(0), false, 0.0f, 0, false, false);  // #442
                rls_buf(PIPE_FIX, 6, 0);  // #7080
                rls_buf(PIPE_FIX, add_1, 0);  // #7078
                CUBE_READY<PIPE_FIX>(0);  // #443
                score_step_2_state = score_step_carry_1 + 1;  // #869 #5787
            }
            score_step_3_state = (int32_t)(score_step_2_state);  // #5789 #5790
        }
        WAIT_VEC<PIPE_S>(0);  // #6802
        WAIT_VEC<PIPE_S>(0);  // #6803
        PipeBarrier<PIPE_ALL>();  // #6807
        WAIT_VEC<PIPE_S>(1);  // #6805
        CUBE_READY<PIPE_FIX>(1);  // #6806
        ALLCUBE_READY<PIPE_FIX>(1);  // #6813
        ALLCUBE_WAIT<PIPE_S>(1);  // #6814
        CUBE_READY<PIPE_FIX>(1);  // #6815
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #6772
    }
    {  // #3538
        const Buff<uint8_t, Position::L0A, 2> _l0a_1((uint64_t)(0), (uint64_t)(32768));  // #5907
        const Buff<uint8_t, Position::L0B, 2> _l0b_1((uint64_t)(0), (uint64_t)(32768));  // #5908
        int32_t _l0acnt_1 = 0;  // #5910
        int32_t _l0bcnt_1 = 0;  // #5911
        const Buff<bfloat16_t, Position::L1, 2> l1q_1((uint64_t)(0), (uint64_t)(32768));  // #876
        const Buff<bfloat16_t, Position::L1, 2> l1k_1((uint64_t)(65536), (uint64_t)(32768));  // #877
        const Buff<bfloat16_t, Position::L1, 2> l1v((uint64_t)(131072), (uint64_t)(32768));  // #878
        const Buff<bfloat16_t, Position::L1, 4> l1p((uint64_t)(196608), (uint64_t)(32768));  // #879
        const Buff<float, Position::L0C, 2> cqk((uint64_t)(0), (uint64_t)(65536));  // #880
        const Buff<float, Position::L0C, 2> cpv((uint64_t)(131072), (uint64_t)(65536));  // #881
        const Buff<float, Position::UB, 2> score_1((uint64_t)(0), (uint64_t)(32768));  // #882
        const Buff<float, Position::UB, 2> product((uint64_t)(82176), (uint64_t)(32768));  // #886
        const int32_t cores = GetCubeNum();  // #900
        const int32_t tiles = BH * QT;  // #901
        const int32_t idiv_49 = NG / 2;  // #7516
        const int32_t idiv_50 = NG % 2;  // #7517
        const bool idiv_51 = idiv_50 != 0;  // #7518
        const bool idiv_52 = NG < 0;  // #7519
        const bool idiv_54 = idiv_52 == false;  // #7521
        const bool idiv_55 = idiv_51 && idiv_54;  // #7522
        const int32_t idiv_56 = (idiv_55) ? (1) : (0);  // #7523
        const int32_t approx_steps = idiv_49 + idiv_56;  // #902
        const bool cmp_10 = sink_end == NT;  // #903
        int32_t approx_steps_2_state = 0;  // #5792
        if (cmp_10) {  // #907
            const int32_t idiv_57 = sink_begin / 128;  // #7524
            const int32_t idiv_58 = sink_begin % 128;  // #7525
            const bool idiv_59 = idiv_58 != 0;  // #7526
            const bool idiv_60 = sink_begin < 0;  // #7527
            const bool idiv_62 = idiv_60 == false;  // #7529
            const bool idiv_63 = idiv_59 && idiv_62;  // #7530
            const int32_t idiv_64 = (idiv_63) ? (1) : (0);  // #7531
            approx_steps_2_state = idiv_57 + idiv_64;  // #904 #5793
        } else {
            approx_steps_2_state = approx_steps;  // #5794
        }
        const int32_t approx_steps_2 = (int32_t)(approx_steps_2_state);  // #5795
        const int32_t group_id_1 = GetCubeIdx();  // #908
        const int32_t mul_42 = 2 * cores;  // #909
        for (int32_t base = group_id_1; base < tiles; base += mul_42) {  // #5889
            const int32_t next_tile = Min(base + cores, tiles - 1);  // #910 #911 #912
            const int32_t idiv_65 = base / QT;  // #7532
            const int32_t idiv_66 = base % QT;  // #7533
            const bool idiv_67 = idiv_66 != 0;  // #7534
            const bool idiv_68 = base < 0;  // #7535
            const bool idiv_69 = QT < 0;  // #7536
            const bool idiv_70 = idiv_68 != idiv_69;  // #7537
            const bool idiv_71 = idiv_67 && idiv_70;  // #7538
            const int32_t idiv_72 = (idiv_71) ? (1) : (0);  // #7539
            const int32_t bh0 = idiv_65 - idiv_72;  // #913
            const int32_t idiv_73 = next_tile / QT;  // #7540
            const int32_t idiv_74 = next_tile % QT;  // #7541
            const bool idiv_75 = idiv_74 != 0;  // #7542
            const bool idiv_76 = next_tile < 0;  // #7543
            const bool idiv_78 = idiv_76 != idiv_69;  // #7545
            const bool idiv_79 = idiv_75 && idiv_78;  // #7546
            const int32_t idiv_80 = (idiv_79) ? (1) : (0);  // #7547
            const int32_t bh1 = idiv_73 - idiv_80;  // #914
            const int32_t qi0 = ascrip::FloorMod<int32_t>(base, QT);  // #915
            const int32_t qi1 = ascrip::FloorMod<int32_t>(next_tile, QT);  // #916
            const int32_t count0 = exact_count.load((bh0 * QT8) + qi0);  // #918 #919 #920
            const int32_t count1 = exact_count.load((bh1 * QT8) + qi1);  // #922 #923 #924
            const int32_t exact0 = (count0 + 1) >> 1;  // #925 #926
            const int32_t exact1 = (count1 + 1) >> 1;  // #927 #928
            const int32_t steps0 = exact0 + (approx_steps_2 * (int32_t)(count0 < NT));  // #929 #930 #931 #932
            const int32_t steps1 = exact1 + (approx_steps_2 * (int32_t)(count1 < NT));  // #933 #934 #935 #936
            const int32_t odd0 = count0 & 1;  // #937
            const int32_t odd1 = count1 & 1;  // #938
            const int32_t has_next = (int32_t)((base + cores) < tiles);  // #939 #940 #941
            const int32_t total = steps0 + (has_next * steps1);  // #942 #943
            const int32_t max_1 = Max(total, 0);  // #5970
            const int32_t add_90 = max_1 + 5;  // #5971
            CUBE_READY<PIPE_MTE1>(3);  // #5978
            CUBE_READY<PIPE_MTE1>(4);  // #5979
            CUBE_READY<PIPE_MTE1>(5);  // #5980
            CUBE_READY<PIPE_MTE1>(6);  // #5981
            for (int32_t pipeline_beat = 0; pipeline_beat < add_90; pipeline_beat += 1) {  // #6768
                const bool pipeline_cmp_1 = pipeline_beat >= 0;  // #6005
                const bool pipeline_cmp_2 = pipeline_beat < max_1;  // #6006
                const bool pipeline_and = pipeline_cmp_1 && pipeline_cmp_2;  // #6007
                const int32_t pipeline_beat_slot_2 = pipeline_beat & 1;  // #7453
                if (pipeline_and) {  // #6185
                    const bool pipeline_cmp_3 = pipeline_beat_slot_2 == 0;  // #6010
                    if (pipeline_cmp_3) {  // #6012
                        WAIT_VEC<PIPE_FIX>(1);  // #6011
                    }
                    const bool pipeline_cmp_4 = pipeline_beat_slot_2 == 1;  // #6013
                    if (pipeline_cmp_4) {  // #6015
                        WAIT_VEC<PIPE_FIX>(2);  // #6014
                    }
                    const int32_t add_3 = pipeline_beat_slot_2 + 6;  // #7082
                    const Tensor<bfloat16_t, Position::L1> pipeline_slot = l1k_1.slot[pipeline_beat_slot_2];  // #6016
                    const int32_t add_4 = pipeline_beat_slot_2 + 14;  // #7084
                    const Tensor<float, Position::L0C> pipeline_slot_1 = cqk.slot[pipeline_beat_slot_2];  // #6017
                    const int32_t add_5 = pipeline_beat_slot_2 + 18;  // #7086
                    const Tensor<float, Position::UB> pipeline_slot_2 = score_1.slot[pipeline_beat_slot_2];  // #6018
                    const bool pipeline_cmp_14 = pipeline_beat >= steps0;  // #6019
                    const int32_t pipeline_second = (int32_t)(pipeline_cmp_14);  // #6020
                    const int32_t pipeline_mul_48 = pipeline_second * steps0;  // #6021
                    const int32_t pipeline_step = pipeline_beat - pipeline_mul_48;  // #6022
                    const int32_t pipeline_sub_30 = exact1 - exact0;  // #6023
                    const int32_t pipeline_mul_49 = pipeline_second * pipeline_sub_30;  // #6024
                    const int32_t pipeline_exact_steps = exact0 + pipeline_mul_49;  // #6025
                    const int32_t pipeline_sub_31 = odd1 - odd0;  // #6026
                    const int32_t pipeline_mul_50 = pipeline_second * pipeline_sub_31;  // #6027
                    const int32_t pipeline_odd = odd0 + pipeline_mul_50;  // #6028
                    const int32_t pipeline_mul_51 = pipeline_second * cores;  // #6029
                    const int32_t pipeline_tile_1 = base + pipeline_mul_51;  // #6030
                    const int32_t pipeline_sub_32 = bh1 - bh0;  // #6031
                    const int32_t pipeline_mul_52 = pipeline_second * pipeline_sub_32;  // #6032
                    const int32_t pipeline_bh_3 = bh0 + pipeline_mul_52;  // #6033
                    const int32_t slot_7 = pipeline_second & 1;  // #7087
                    const int32_t add_6 = slot_7 + 4;  // #7088
                    const Tensor<bfloat16_t, Position::L1> pipeline_query = l1q_1.slot[slot_7];  // #6034
                    const bool pipeline_cmp_15 = pipeline_step == 0;  // #6035
                    if (pipeline_cmp_15) {  // #6055
                        const int32_t pipeline_sub_33 = qi1 - qi0;  // #6036
                        const int32_t pipeline_mul_53 = pipeline_second * pipeline_sub_33;  // #6037
                        const int32_t pipeline_add_35 = qi0 + pipeline_mul_53;  // #6038
                        const int32_t pipeline_row0 = pipeline_add_35 * 128;  // #6039
                        const int32_t idiv_81 = pipeline_bh_3 / H;  // #7548
                        const int32_t idiv_82 = pipeline_bh_3 % H;  // #7549
                        const bool idiv_83 = idiv_82 != 0;  // #7550
                        const bool idiv_84 = pipeline_bh_3 < 0;  // #7551
                        const bool idiv_85 = H < 0;  // #7552
                        const bool idiv_86 = idiv_84 != idiv_85;  // #7553
                        const bool idiv_87 = idiv_83 && idiv_86;  // #7554
                        const int32_t idiv_88 = (idiv_87) ? (1) : (0);  // #7555
                        const int32_t pipeline_div_1 = idiv_81 - idiv_88;  // #6040
                        const int32_t pipeline_mul_54 = pipeline_div_1 * T;  // #6041
                        const int32_t pipeline_mul_55 = pipeline_mul_54 * H;  // #6042
                        const int32_t pipeline_mod_2 = ascrip::FloorMod<int32_t>(pipeline_bh_3, H);  // #6043
                        const int32_t pipeline_add_36 = pipeline_mul_55 + pipeline_mod_2;  // #6044
                        const int32_t pipeline_head_offset_1 = pipeline_add_36 * 128;  // #6045
                        const int32_t pipeline_mul_56 = H * 128;  // #6046
                        const GMTensor<bfloat16_t> pipeline_q_head_1 = q[pipeline_head_offset_1];  // #6047
                        const int32_t pipeline_sub_34 = T - pipeline_row0;  // #6048
                        const int32_t pipeline_valid_1 = Min(128, pipeline_sub_34);  // #6049
                        const Tensor<bfloat16_t, Position::L1> pipeline_view_25 = l1q_1.slot[slot_7];  // #6050
                        const GMTensor<bfloat16_t> pipeline_view_26 = q[(pipeline_head_offset_1 + (pipeline_row0 * pipeline_mul_56))];  // #6053
                        get_buf(PIPE_MTE2, add_6, 0);  // #7089
                        gm_to_l1_nd2nz(pipeline_view_25, pipeline_view_26, pipeline_valid_1, 128, 128, pipeline_mul_56);  // #6054
                        rls_buf(PIPE_MTE2, add_6, 0);  // #7090
                    }
                    const bool pipeline_cmp_16 = pipeline_odd != 0;  // #6056
                    bool pipeline_choice_state = false;  // #6057
                    if (pipeline_cmp_16) {  // #6062
                        const int32_t pipeline_sub_36 = pipeline_exact_steps - 1;  // #6058
                        pipeline_choice_state = pipeline_step == pipeline_sub_36;  // #6059 #6060
                    } else {
                        pipeline_choice_state = false;  // #6061
                    }
                    const bool pipeline_choice = (bool)(pipeline_choice_state);  // #6063
                    if (pipeline_choice) {  // #6165
                        const int32_t pipeline_mul_57 = pipeline_step * 2;  // #6064
                        const int32_t pipeline_mul_58 = pipeline_tile_1 * NP;  // #6066
                        const int32_t pipeline_add_38 = pipeline_mul_58 + pipeline_mul_57;  // #6067
                        const uint16_t pipeline_load_1 = exact_idx.load(pipeline_add_38);  // #6068
                        const int32_t pipeline_block_3 = (int32_t)(pipeline_load_1);  // #6069
                        get_buf(PIPE_MTE2, add_3, 0);  // #7091
                        set_constant_to_l1(pipeline_slot, (bfloat16_t)(0.0f), 1024);  // #6070
                        rls_buf(PIPE_MTE2, add_3, 0);  // #7092
                        PipeBarrier<PIPE_MTE2>();  // #6071
                        const Tensor<bfloat16_t, Position::L1> pipeline_view_27 = l1k_1.slot[pipeline_beat_slot_2];  // #6072
                        const int32_t pipeline_token = pipeline_block_3 * 64;  // #6073
                        const int32_t pipeline_sub_37 = T - pipeline_token;  // #6074
                        const int32_t pipeline_rows_3 = Min(64, pipeline_sub_37);  // #6075
                        const int32_t idiv_89 = pipeline_bh_3 / H;  // #7556
                        const int32_t idiv_90 = pipeline_bh_3 % H;  // #7557
                        const bool idiv_91 = idiv_90 != 0;  // #7558
                        const bool idiv_92 = pipeline_bh_3 < 0;  // #7559
                        const bool idiv_93 = H < 0;  // #7560
                        const bool idiv_94 = idiv_92 != idiv_93;  // #7561
                        const bool idiv_95 = idiv_91 && idiv_94;  // #7562
                        const int32_t idiv_96 = (idiv_95) ? (1) : (0);  // #7563
                        const int32_t pipeline_div_2 = idiv_89 - idiv_96;  // #6076
                        const int32_t pipeline_mul_59 = pipeline_div_2 * T;  // #6077
                        const int32_t pipeline_mul_60 = pipeline_mul_59 * H;  // #6078
                        const int32_t pipeline_mod_3 = ascrip::FloorMod<int32_t>(pipeline_bh_3, H);  // #6079
                        const int32_t pipeline_add_39 = pipeline_mul_60 + pipeline_mod_3;  // #6080
                        const int32_t pipeline_offset_2 = pipeline_add_39 * 128;  // #6081
                        const int32_t pipeline_mul_61 = H * 128;  // #6082
                        const GMTensor<bfloat16_t> pipeline_head = k[pipeline_offset_2];  // #6083
                        const Tensor<bfloat16_t, Position::L1> pipeline_view_28 = l1k_1.slot[pipeline_beat_slot_2];  // #6084
                        const GMTensor<bfloat16_t> pipeline_view_29 = k[(pipeline_offset_2 + (pipeline_token * pipeline_mul_61))];  // #6087
                        get_buf(PIPE_MTE2, add_3, 0);  // #7093
                        gm_to_l1_nd2nz(pipeline_view_28, pipeline_view_29, pipeline_rows_3, 128, 128, pipeline_mul_61);  // #6088
                        rls_buf(PIPE_MTE2, add_3, 0);  // #7094
                    } else {
                        const bool pipeline_cmp_18 = pipeline_step < pipeline_exact_steps;  // #6089
                        if (pipeline_cmp_18) {  // #6164
                            const int32_t pipeline_pos = pipeline_step * 2;  // #6090
                            const int32_t pipeline_mul_62 = pipeline_tile_1 * NP;  // #6092
                            const int32_t pipeline_add_41 = pipeline_mul_62 + pipeline_pos;  // #6093
                            const uint16_t pipeline_load_2 = exact_idx.load(pipeline_add_41);  // #6094
                            const int32_t pipeline_first_1 = (int32_t)(pipeline_load_2);  // #6095
                            const int32_t pipeline_add_42 = pipeline_pos + 1;  // #6096
                            const int32_t pipeline_mul_63 = pipeline_tile_1 * NP;  // #6098
                            const int32_t pipeline_add_43 = pipeline_mul_63 + pipeline_add_42;  // #6099
                            const uint16_t pipeline_load_3 = exact_idx.load(pipeline_add_43);  // #6100
                            const int32_t pipeline_last = (int32_t)(pipeline_load_3);  // #6101
                            const int32_t pipeline_add_44 = pipeline_last + 1;  // #6102
                            const int32_t pipeline_mul_64 = pipeline_add_44 * 64;  // #6103
                            const bool pipeline_cmp_19 = pipeline_mul_64 > T;  // #6104
                            if (pipeline_cmp_19) {  // #6107
                                get_buf(PIPE_MTE2, add_3, 0);  // #7095
                                set_constant_to_l1(pipeline_slot, (bfloat16_t)(0.0f), 1024);  // #6105
                                rls_buf(PIPE_MTE2, add_3, 0);  // #7096
                                PipeBarrier<PIPE_MTE2>();  // #6106
                            }
                            const Tensor<bfloat16_t, Position::L1> pipeline_view_30 = l1k_1.slot[pipeline_beat_slot_2];  // #6108
                            const int32_t pipeline_token_1 = pipeline_first_1 * 64;  // #6109
                            const int32_t pipeline_sub_39 = T - pipeline_token_1;  // #6110
                            const int32_t pipeline_rows_4 = Min(64, pipeline_sub_39);  // #6111
                            const int32_t idiv_97 = pipeline_bh_3 / H;  // #7564
                            const int32_t idiv_98 = pipeline_bh_3 % H;  // #7565
                            const bool idiv_99 = idiv_98 != 0;  // #7566
                            const bool idiv_100 = pipeline_bh_3 < 0;  // #7567
                            const bool idiv_101 = H < 0;  // #7568
                            const bool idiv_102 = idiv_100 != idiv_101;  // #7569
                            const bool idiv_103 = idiv_99 && idiv_102;  // #7570
                            const int32_t idiv_104 = (idiv_103) ? (1) : (0);  // #7571
                            const int32_t pipeline_div_3 = idiv_97 - idiv_104;  // #6112
                            const int32_t pipeline_mul_65 = pipeline_div_3 * T;  // #6113
                            const int32_t pipeline_mul_66 = pipeline_mul_65 * H;  // #6114
                            const int32_t pipeline_mod_4 = ascrip::FloorMod<int32_t>(pipeline_bh_3, H);  // #6115
                            const int32_t pipeline_add_45 = pipeline_mul_66 + pipeline_mod_4;  // #6116
                            const int32_t pipeline_offset_3 = pipeline_add_45 * 128;  // #6117
                            const int32_t pipeline_mul_67 = H * 128;  // #6118
                            const GMTensor<bfloat16_t> pipeline_head_1 = k[pipeline_offset_3];  // #6119
                            const Tensor<bfloat16_t, Position::L1> pipeline_view_31 = l1k_1.slot[pipeline_beat_slot_2];  // #6120
                            const GMTensor<bfloat16_t> pipeline_view_32 = k[(pipeline_offset_3 + (pipeline_token_1 * pipeline_mul_67))];  // #6123
                            get_buf(PIPE_MTE2, add_3, 0);  // #7097
                            gm_to_l1_nd2nz(pipeline_view_31, pipeline_view_32, pipeline_rows_4, 128, 128, pipeline_mul_67);  // #6124
                            rls_buf(PIPE_MTE2, add_3, 0);  // #7098
                            const Tensor<bfloat16_t, Position::L1> pipeline_view_33 = l1k_1.slot[pipeline_beat_slot_2][1024];  // #6125
                            const int32_t pipeline_token_2 = pipeline_last * 64;  // #6126
                            const int32_t pipeline_sub_41 = T - pipeline_token_2;  // #6127
                            const int32_t pipeline_rows_5 = Min(64, pipeline_sub_41);  // #6128
                            const int32_t idiv_105 = pipeline_bh_3 / H;  // #7572
                            const int32_t idiv_106 = pipeline_bh_3 % H;  // #7573
                            const bool idiv_107 = idiv_106 != 0;  // #7574
                            const bool idiv_111 = idiv_107 && idiv_102;  // #7578
                            const int32_t idiv_112 = (idiv_111) ? (1) : (0);  // #7579
                            const int32_t pipeline_div_4 = idiv_105 - idiv_112;  // #6129
                            const int32_t pipeline_mul_68 = pipeline_div_4 * T;  // #6130
                            const int32_t pipeline_mul_69 = pipeline_mul_68 * H;  // #6131
                            const int32_t pipeline_mod_5 = ascrip::FloorMod<int32_t>(pipeline_bh_3, H);  // #6132
                            const int32_t pipeline_add_47 = pipeline_mul_69 + pipeline_mod_5;  // #6133
                            const int32_t pipeline_offset_4 = pipeline_add_47 * 128;  // #6134
                            const GMTensor<bfloat16_t> pipeline_head_2 = k[pipeline_offset_4];  // #6136
                            const Tensor<bfloat16_t, Position::L1> pipeline_view_34 = l1k_1.slot[pipeline_beat_slot_2][1024];  // #6137
                            const GMTensor<bfloat16_t> pipeline_view_35 = k[(pipeline_offset_4 + (pipeline_token_2 * pipeline_mul_67))];  // #6140
                            get_buf(PIPE_MTE2, add_3, 0);  // #7099
                            gm_to_l1_nd2nz(pipeline_view_34, pipeline_view_35, pipeline_rows_5, 128, 128, pipeline_mul_67);  // #6141
                            rls_buf(PIPE_MTE2, add_3, 0);  // #7100
                        } else {
                            const int32_t pipeline_sub_43 = pipeline_step - pipeline_exact_steps;  // #6142
                            const int32_t pipeline_group_1 = pipeline_sub_43 * 2;  // #6143
                            const int32_t pipeline_mul_71 = pipeline_bh_3 * NP;  // #6144
                            const int32_t pipeline_mul_72 = pipeline_group_1 * 64;  // #6145
                            const int32_t pipeline_row_1 = pipeline_mul_71 + pipeline_mul_72;  // #6146
                            const int32_t pipeline_add_49 = pipeline_group_1 + 1;  // #6147
                            const bool pipeline_cmp_20 = pipeline_add_49 < NG;  // #6148
                            if (pipeline_cmp_20) {  // #6163
                                const GMTensor<bfloat16_t> pipeline_view_36 = kc[(pipeline_row_1 * 128)];  // #6151
                                get_buf(PIPE_MTE2, add_3, 0);  // #7101
                                gm_to_l1_nd2nz(pipeline_slot, pipeline_view_36, 128, 128, 128, 128);  // #6152
                                rls_buf(PIPE_MTE2, add_3, 0);  // #7102
                            } else {
                                const Tensor<bfloat16_t, Position::L1> pipeline_view_37 = l1k_1.slot[pipeline_beat_slot_2];  // #6153
                                const GMTensor<bfloat16_t> pipeline_view_38 = kc[(pipeline_row_1 * 128)];  // #6156
                                get_buf(PIPE_MTE2, add_3, 0);  // #7103
                                gm_to_l1_nd2nz(pipeline_view_37, pipeline_view_38, 64, 128, 128, 128);  // #6157
                                rls_buf(PIPE_MTE2, add_3, 0);  // #7104
                                const Tensor<bfloat16_t, Position::L1> pipeline_view_39 = l1k_1.slot[pipeline_beat_slot_2][1024];  // #6158
                                const GMTensor<bfloat16_t> pipeline_view_40 = kc[(pipeline_row_1 * 128)];  // #6161
                                get_buf(PIPE_MTE2, add_3, 0);  // #7105
                                gm_to_l1_nd2nz(pipeline_view_39, pipeline_view_40, 64, 128, 128, 128);  // #6162
                                rls_buf(PIPE_MTE2, add_3, 0);  // #7106
                            }
                        }
                    }
                    const int32_t slot_8 = _l0acnt_1 & 1;  // #7107
                    const Tensor<uint8_t, Position::L0A> pipeline_l0a_1_slot = _l0a_1.slot[slot_8];  // #6166
                    const Tensor<bfloat16_t, Position::L0A> pipeline_l0a_1_view = _l0a_1.slot[slot_8].as<bfloat16_t>();  // #6167
                    const int32_t slot_9 = _l0bcnt_1 & 1;  // #7108
                    const int32_t add_7 = slot_9 + 2;  // #7109
                    const Tensor<uint8_t, Position::L0B> pipeline_l0b_1_slot = _l0b_1.slot[slot_9];  // #6168
                    const Tensor<bfloat16_t, Position::L0B> pipeline_l0b_1_view = _l0b_1.slot[slot_9].as<bfloat16_t>();  // #6169
                    get_buf(PIPE_MTE1, slot_8, 0);  // #7110
                    get_buf(PIPE_MTE1, add_3, 0);  // #7112
                    l1_to_l0<false>(pipeline_l0a_1_view, pipeline_slot, 128, 128, 128, 128);  // #6170
                    rls_buf(PIPE_MTE1, add_3, 0);  // #7113
                    rls_buf(PIPE_MTE1, slot_8, 0);  // #7111
                    get_buf(PIPE_MTE1, add_7, 0);  // #7114
                    get_buf(PIPE_MTE1, add_6, 0);  // #7116
                    l1_to_l0<false>(pipeline_l0b_1_view, pipeline_query, 128, 128, 128, 128);  // #6171
                    rls_buf(PIPE_MTE1, add_6, 0);  // #7117
                    rls_buf(PIPE_MTE1, add_7, 0);  // #7115
                    get_buf(PIPE_M, add_4, 0);  // #7118
                    get_buf(PIPE_M, slot_8, 0);  // #7120
                    get_buf(PIPE_M, add_7, 0);  // #7122
                    mmad(pipeline_slot_1, pipeline_l0a_1_view, pipeline_l0b_1_view, 128, 128, 128, true);  // #6172
                    rls_buf(PIPE_M, add_7, 0);  // #7123
                    rls_buf(PIPE_M, slot_8, 0);  // #7121
                    rls_buf(PIPE_M, add_4, 0);  // #7119
                    _l0acnt_1 = _l0acnt_1 + 1;  // #6173 #6174
                    _l0bcnt_1 = _l0bcnt_1 + 1;  // #6175 #6176
                    get_buf(PIPE_FIX, add_5, 0);  // #7124
                    get_buf(PIPE_FIX, add_4, 0);  // #7126
                    l0c_to_ub(pipeline_slot_2, pipeline_slot_1, 128, 128, 64, 128, 2, (bool)(0), false, 0.0f, 0, false, false);  // #6177
                    rls_buf(PIPE_FIX, add_4, 0);  // #7127
                    rls_buf(PIPE_FIX, add_5, 0);  // #7125
                    const int32_t mod_11 = pipeline_beat & 1;  // #6178
                    const bool pipeline_cmp_5 = mod_11 == 0;  // #6179
                    if (pipeline_cmp_5) {  // #6181
                        CUBE_READY<PIPE_FIX>(1);  // #6180
                    }
                    const bool pipeline_cmp_6 = mod_11 == 1;  // #6182
                    if (pipeline_cmp_6) {  // #6184
                        CUBE_READY<PIPE_FIX>(2);  // #6183
                    }
                }
                const int32_t sub_95 = pipeline_beat - 4;  // #6443
                const bool pipeline_cmp_48 = sub_95 >= 0;  // #6444
                const bool pipeline_cmp_49 = sub_95 < max_1;  // #6445
                const bool pipeline_and_2 = pipeline_cmp_48 && pipeline_cmp_49;  // #6446
                const int32_t sub_95_slot_4 = sub_95 & 3;  // #7454
                const int32_t sub_95_slot_2 = sub_95 & 1;  // #7455
                if (pipeline_and_2) {  // #6646
                    const bool pipeline_cmp_50 = sub_95_slot_4 == 0;  // #6449
                    if (pipeline_cmp_50) {  // #6451
                        WAIT_VEC<PIPE_MTE1>(3);  // #6450
                    }
                    const bool pipeline_cmp_51 = sub_95_slot_4 == 1;  // #6452
                    if (pipeline_cmp_51) {  // #6454
                        WAIT_VEC<PIPE_MTE1>(4);  // #6453
                    }
                    const bool pipeline_cmp_52 = sub_95_slot_4 == 2;  // #6455
                    if (pipeline_cmp_52) {  // #6457
                        WAIT_VEC<PIPE_MTE1>(5);  // #6456
                    }
                    const bool pipeline_cmp_53 = sub_95_slot_4 == 3;  // #6458
                    if (pipeline_cmp_53) {  // #6460
                        WAIT_VEC<PIPE_MTE1>(6);  // #6459
                    }
                    const bool pipeline_cmp_54 = sub_95_slot_2 == 0;  // #6462
                    if (pipeline_cmp_54) {  // #6464
                        WAIT_VEC<PIPE_FIX>(7);  // #6463
                    }
                    const bool pipeline_cmp_55 = sub_95_slot_2 == 1;  // #6465
                    if (pipeline_cmp_55) {  // #6467
                        WAIT_VEC<PIPE_FIX>(8);  // #6466
                    }
                    const int32_t add_8 = sub_95_slot_4 + 10;  // #7129
                    const Tensor<bfloat16_t, Position::L1> pipeline_slot_6 = l1p.slot[sub_95_slot_4];  // #6468
                    const int32_t add_9 = sub_95_slot_2 + 8;  // #7131
                    const Tensor<bfloat16_t, Position::L1> pipeline_slot_7 = l1v.slot[sub_95_slot_2];  // #6469
                    const int32_t add_10 = sub_95_slot_2 + 16;  // #7133
                    const Tensor<float, Position::L0C> pipeline_slot_8 = cpv.slot[sub_95_slot_2];  // #6470
                    const int32_t add_11 = sub_95_slot_2 + 20;  // #7135
                    const Tensor<float, Position::UB> pipeline_slot_9 = product.slot[sub_95_slot_2];  // #6471
                    const bool pipeline_cmp_42_1 = sub_95 >= steps0;  // #6472
                    const int32_t pipeline_second_2 = (int32_t)(pipeline_cmp_42_1);  // #6473
                    const int32_t pipeline_mul_84 = pipeline_second_2 * steps0;  // #6474
                    const int32_t pipeline_step_2 = sub_95 - pipeline_mul_84;  // #6475
                    const int32_t pipeline_sub_62 = exact1 - exact0;  // #6476
                    const int32_t pipeline_mul_85 = pipeline_second_2 * pipeline_sub_62;  // #6477
                    const int32_t pipeline_exact_steps_2 = exact0 + pipeline_mul_85;  // #6478
                    const int32_t pipeline_sub_63 = odd1 - odd0;  // #6479
                    const int32_t pipeline_mul_86 = pipeline_second_2 * pipeline_sub_63;  // #6480
                    const int32_t pipeline_odd_2 = odd0 + pipeline_mul_86;  // #6481
                    const int32_t pipeline_mul_87 = pipeline_second_2 * cores;  // #6482
                    const int32_t pipeline_tile_3 = base + pipeline_mul_87;  // #6483
                    const int32_t pipeline_sub_64 = bh1 - bh0;  // #6484
                    const int32_t pipeline_mul_88 = pipeline_second_2 * pipeline_sub_64;  // #6485
                    const int32_t pipeline_bh_4 = bh0 + pipeline_mul_88;  // #6486
                    const bool pipeline_cmp_43_1 = pipeline_odd_2 != 0;  // #6487
                    bool pipeline_choice_7_state = false;  // #6488
                    if (pipeline_cmp_43_1) {  // #6493
                        const int32_t pipeline_sub_65 = pipeline_exact_steps_2 - 1;  // #6489
                        pipeline_choice_7_state = pipeline_step_2 == pipeline_sub_65;  // #6490 #6491
                    } else {
                        pipeline_choice_7_state = false;  // #6492
                    }
                    const bool pipeline_choice_7 = (bool)(pipeline_choice_7_state);  // #6494
                    if (pipeline_choice_7) {  // #6624
                        const int32_t pipeline_pos_1 = pipeline_step_2 * 2;  // #6495
                        const int32_t pipeline_mul_89 = pipeline_tile_3 * NP;  // #6497
                        const int32_t pipeline_add_65 = pipeline_mul_89 + pipeline_pos_1;  // #6498
                        const uint16_t pipeline_load_6 = exact_idx.load(pipeline_add_65);  // #6499
                        const int32_t pipeline_first_2 = (int32_t)(pipeline_load_6);  // #6500
                        const int32_t pipeline_add_66 = pipeline_first_2 + 1;  // #6501
                        const int32_t pipeline_mul_90 = pipeline_add_66 * 64;  // #6502
                        const bool pipeline_cmp_45_1 = pipeline_mul_90 > T;  // #6503
                        if (pipeline_cmp_45_1) {  // #6506
                            get_buf(PIPE_MTE2, add_9, 0);  // #7136
                            set_constant_to_l1(pipeline_slot_7, (bfloat16_t)(0.0f), 1024);  // #6504
                            rls_buf(PIPE_MTE2, add_9, 0);  // #7137
                            PipeBarrier<PIPE_MTE2>();  // #6505
                        }
                        const Tensor<bfloat16_t, Position::L1> pipeline_view_56 = l1v.slot[sub_95_slot_2];  // #6507
                        const int32_t pipeline_token_3 = pipeline_first_2 * 64;  // #6508
                        const int32_t pipeline_sub_66 = T - pipeline_token_3;  // #6509
                        const int32_t pipeline_rows_6 = Min(64, pipeline_sub_66);  // #6510
                        const int32_t idiv_113 = pipeline_bh_4 / H;  // #7580
                        const int32_t idiv_114 = pipeline_bh_4 % H;  // #7581
                        const bool idiv_115 = idiv_114 != 0;  // #7582
                        const bool idiv_116 = pipeline_bh_4 < 0;  // #7583
                        const bool idiv_117 = H < 0;  // #7584
                        const bool idiv_118 = idiv_116 != idiv_117;  // #7585
                        const bool idiv_119 = idiv_115 && idiv_118;  // #7586
                        const int32_t idiv_120 = (idiv_119) ? (1) : (0);  // #7587
                        const int32_t pipeline_div_5 = idiv_113 - idiv_120;  // #6511
                        const int32_t pipeline_mul_91 = pipeline_div_5 * T;  // #6512
                        const int32_t pipeline_mul_92 = pipeline_mul_91 * H;  // #6513
                        const int32_t pipeline_mod_6_1 = ascrip::FloorMod<int32_t>(pipeline_bh_4, H);  // #6514
                        const int32_t pipeline_add_67 = pipeline_mul_92 + pipeline_mod_6_1;  // #6515
                        const int32_t pipeline_offset_5 = pipeline_add_67 * 128;  // #6516
                        const int32_t pipeline_mul_93 = H * 128;  // #6517
                        const GMTensor<bfloat16_t> pipeline_head_3 = v[pipeline_offset_5];  // #6518
                        const Tensor<bfloat16_t, Position::L1> pipeline_view_57 = l1v.slot[sub_95_slot_2];  // #6519
                        const GMTensor<bfloat16_t> pipeline_view_58 = v[(pipeline_offset_5 + (pipeline_token_3 * pipeline_mul_93))];  // #6522
                        get_buf(PIPE_MTE2, add_9, 0);  // #7138
                        gm_to_l1_nd2nz(pipeline_view_57, pipeline_view_58, pipeline_rows_6, 128, 128, pipeline_mul_93);  // #6523
                        rls_buf(PIPE_MTE2, add_9, 0);  // #7139
                        const Tensor<bfloat16_t, Position::L1> pipeline_view_59 = l1v.slot[sub_95_slot_2];  // #6524
                        const Tensor<bfloat16_t, Position::L1> pipeline_view_60 = l1p.slot[sub_95_slot_4];  // #6525
                        const int32_t slot_14 = _l0acnt_1 & 1;  // #7140
                        const Tensor<uint8_t, Position::L0A> pipeline_l0a_1_slot_1 = _l0a_1.slot[slot_14];  // #6526
                        const Tensor<bfloat16_t, Position::L0A> pipeline_l0a_1_view_1 = _l0a_1.slot[slot_14].as<bfloat16_t>();  // #6527
                        const int32_t slot_15 = _l0bcnt_1 & 1;  // #7141
                        const int32_t add_12 = slot_15 + 2;  // #7142
                        const Tensor<uint8_t, Position::L0B> pipeline_l0b_1_slot_1 = _l0b_1.slot[slot_15];  // #6528
                        const Tensor<bfloat16_t, Position::L0B> pipeline_l0b_1_view_1 = _l0b_1.slot[slot_15].as<bfloat16_t>();  // #6529
                        get_buf(PIPE_MTE1, slot_14, 0);  // #7143
                        get_buf(PIPE_MTE1, add_9, 0);  // #7145
                        l1_to_l0<true>(pipeline_l0a_1_view_1, pipeline_view_59, 128, 128, 64, 128);  // #6530
                        rls_buf(PIPE_MTE1, add_9, 0);  // #7146
                        rls_buf(PIPE_MTE1, slot_14, 0);  // #7144
                        get_buf(PIPE_MTE1, add_12, 0);  // #7147
                        get_buf(PIPE_MTE1, add_8, 0);  // #7149
                        l1_to_l0<true>(pipeline_l0b_1_view_1, pipeline_view_60, 128, 128, 64, 128);  // #6531
                        rls_buf(PIPE_MTE1, add_8, 0);  // #7150
                        rls_buf(PIPE_MTE1, add_12, 0);  // #7148
                        get_buf(PIPE_M, add_10, 0);  // #7151
                        get_buf(PIPE_M, slot_14, 0);  // #7153
                        get_buf(PIPE_M, add_12, 0);  // #7155
                        mmad(pipeline_slot_8, pipeline_l0a_1_view_1, pipeline_l0b_1_view_1, 128, 128, 64, true);  // #6532
                        rls_buf(PIPE_M, add_12, 0);  // #7156
                        rls_buf(PIPE_M, slot_14, 0);  // #7154
                        rls_buf(PIPE_M, add_10, 0);  // #7152
                        _l0acnt_1 = _l0acnt_1 + 1;  // #6533 #6534
                        _l0bcnt_1 = _l0bcnt_1 + 1;  // #6535 #6536
                    } else {
                        const bool pipeline_cmp_46_1 = pipeline_step_2 < pipeline_exact_steps_2;  // #6537
                        if (pipeline_cmp_46_1) {  // #6612
                            const int32_t pipeline_pos_2 = pipeline_step_2 * 2;  // #6538
                            const int32_t pipeline_mul_94 = pipeline_tile_3 * NP;  // #6540
                            const int32_t pipeline_add_69 = pipeline_mul_94 + pipeline_pos_2;  // #6541
                            const uint16_t pipeline_load_7 = exact_idx.load(pipeline_add_69);  // #6542
                            const int32_t pipeline_first_3 = (int32_t)(pipeline_load_7);  // #6543
                            const int32_t pipeline_add_70 = pipeline_pos_2 + 1;  // #6544
                            const int32_t pipeline_mul_95 = pipeline_tile_3 * NP;  // #6546
                            const int32_t pipeline_add_71 = pipeline_mul_95 + pipeline_add_70;  // #6547
                            const uint16_t pipeline_load_8 = exact_idx.load(pipeline_add_71);  // #6548
                            const int32_t pipeline_last_1 = (int32_t)(pipeline_load_8);  // #6549
                            const int32_t pipeline_add_72 = pipeline_last_1 + 1;  // #6550
                            const int32_t pipeline_mul_96 = pipeline_add_72 * 64;  // #6551
                            const bool pipeline_cmp_47_1 = pipeline_mul_96 > T;  // #6552
                            if (pipeline_cmp_47_1) {  // #6555
                                get_buf(PIPE_MTE2, add_9, 0);  // #7157
                                set_constant_to_l1(pipeline_slot_7, (bfloat16_t)(0.0f), 1024);  // #6553
                                rls_buf(PIPE_MTE2, add_9, 0);  // #7158
                                PipeBarrier<PIPE_MTE2>();  // #6554
                            }
                            const Tensor<bfloat16_t, Position::L1> pipeline_view_61 = l1v.slot[sub_95_slot_2];  // #6556
                            const int32_t pipeline_token_4 = pipeline_first_3 * 64;  // #6557
                            const int32_t pipeline_sub_68 = T - pipeline_token_4;  // #6558
                            const int32_t pipeline_rows_7 = Min(64, pipeline_sub_68);  // #6559
                            const int32_t idiv_121 = pipeline_bh_4 / H;  // #7588
                            const int32_t idiv_122 = pipeline_bh_4 % H;  // #7589
                            const bool idiv_123 = idiv_122 != 0;  // #7590
                            const bool idiv_124 = pipeline_bh_4 < 0;  // #7591
                            const bool idiv_125 = H < 0;  // #7592
                            const bool idiv_126 = idiv_124 != idiv_125;  // #7593
                            const bool idiv_127 = idiv_123 && idiv_126;  // #7594
                            const int32_t idiv_128 = (idiv_127) ? (1) : (0);  // #7595
                            const int32_t pipeline_div_6 = idiv_121 - idiv_128;  // #6560
                            const int32_t pipeline_mul_97 = pipeline_div_6 * T;  // #6561
                            const int32_t pipeline_mul_98 = pipeline_mul_97 * H;  // #6562
                            const int32_t pipeline_mod_7_1 = ascrip::FloorMod<int32_t>(pipeline_bh_4, H);  // #6563
                            const int32_t pipeline_add_73 = pipeline_mul_98 + pipeline_mod_7_1;  // #6564
                            const int32_t pipeline_offset_6 = pipeline_add_73 * 128;  // #6565
                            const int32_t pipeline_mul_99 = H * 128;  // #6566
                            const GMTensor<bfloat16_t> pipeline_head_4 = v[pipeline_offset_6];  // #6567
                            const Tensor<bfloat16_t, Position::L1> pipeline_view_62 = l1v.slot[sub_95_slot_2];  // #6568
                            const GMTensor<bfloat16_t> pipeline_view_63 = v[(pipeline_offset_6 + (pipeline_token_4 * pipeline_mul_99))];  // #6571
                            get_buf(PIPE_MTE2, add_9, 0);  // #7159
                            gm_to_l1_nd2nz(pipeline_view_62, pipeline_view_63, pipeline_rows_7, 128, 128, pipeline_mul_99);  // #6572
                            rls_buf(PIPE_MTE2, add_9, 0);  // #7160
                            const Tensor<bfloat16_t, Position::L1> pipeline_view_64 = l1v.slot[sub_95_slot_2][1024];  // #6573
                            const int32_t pipeline_token_5 = pipeline_last_1 * 64;  // #6574
                            const int32_t pipeline_sub_70 = T - pipeline_token_5;  // #6575
                            const int32_t pipeline_rows_8 = Min(64, pipeline_sub_70);  // #6576
                            const int32_t idiv_129 = pipeline_bh_4 / H;  // #7596
                            const int32_t idiv_130 = pipeline_bh_4 % H;  // #7597
                            const bool idiv_131 = idiv_130 != 0;  // #7598
                            const bool idiv_135 = idiv_131 && idiv_126;  // #7602
                            const int32_t idiv_136 = (idiv_135) ? (1) : (0);  // #7603
                            const int32_t pipeline_div_7 = idiv_129 - idiv_136;  // #6577
                            const int32_t pipeline_mul_100 = pipeline_div_7 * T;  // #6578
                            const int32_t pipeline_mul_101 = pipeline_mul_100 * H;  // #6579
                            const int32_t pipeline_mod_8 = ascrip::FloorMod<int32_t>(pipeline_bh_4, H);  // #6580
                            const int32_t pipeline_add_75 = pipeline_mul_101 + pipeline_mod_8;  // #6581
                            const int32_t pipeline_offset_7 = pipeline_add_75 * 128;  // #6582
                            const GMTensor<bfloat16_t> pipeline_head_5 = v[pipeline_offset_7];  // #6584
                            const Tensor<bfloat16_t, Position::L1> pipeline_view_65 = l1v.slot[sub_95_slot_2][1024];  // #6585
                            const GMTensor<bfloat16_t> pipeline_view_66 = v[(pipeline_offset_7 + (pipeline_token_5 * pipeline_mul_99))];  // #6588
                            get_buf(PIPE_MTE2, add_9, 0);  // #7161
                            gm_to_l1_nd2nz(pipeline_view_65, pipeline_view_66, pipeline_rows_8, 128, 128, pipeline_mul_99);  // #6589
                            rls_buf(PIPE_MTE2, add_9, 0);  // #7162
                        } else {
                            const int32_t pipeline_sub_72 = pipeline_step_2 - pipeline_exact_steps_2;  // #6590
                            const int32_t pipeline_group_2 = pipeline_sub_72 * 2;  // #6591
                            const int32_t pipeline_mul_103 = pipeline_bh_4 * NP;  // #6592
                            const int32_t pipeline_mul_104 = pipeline_group_2 * 64;  // #6593
                            const int32_t pipeline_row_2 = pipeline_mul_103 + pipeline_mul_104;  // #6594
                            const int32_t pipeline_add_77 = pipeline_group_2 + 1;  // #6595
                            const bool pipeline_cmp_48_1 = pipeline_add_77 < NG;  // #6596
                            if (pipeline_cmp_48_1) {  // #6611
                                const GMTensor<bfloat16_t> pipeline_view_67 = vc[(pipeline_row_2 * 128)];  // #6599
                                get_buf(PIPE_MTE2, add_9, 0);  // #7163
                                gm_to_l1_nd2nz(pipeline_slot_7, pipeline_view_67, 128, 128, 128, 128);  // #6600
                                rls_buf(PIPE_MTE2, add_9, 0);  // #7164
                            } else {
                                const Tensor<bfloat16_t, Position::L1> pipeline_view_68 = l1v.slot[sub_95_slot_2];  // #6601
                                const GMTensor<bfloat16_t> pipeline_view_69 = vc[(pipeline_row_2 * 128)];  // #6604
                                get_buf(PIPE_MTE2, add_9, 0);  // #7165
                                gm_to_l1_nd2nz(pipeline_view_68, pipeline_view_69, 64, 128, 128, 128);  // #6605
                                rls_buf(PIPE_MTE2, add_9, 0);  // #7166
                                const Tensor<bfloat16_t, Position::L1> pipeline_view_70 = l1v.slot[sub_95_slot_2][1024];  // #6606
                                const GMTensor<bfloat16_t> pipeline_view_71 = vc[(pipeline_row_2 * 128)];  // #6609
                                get_buf(PIPE_MTE2, add_9, 0);  // #7167
                                gm_to_l1_nd2nz(pipeline_view_70, pipeline_view_71, 64, 128, 128, 128);  // #6610
                                rls_buf(PIPE_MTE2, add_9, 0);  // #7168
                            }
                        }
                        const int32_t slot_16 = _l0acnt_1 & 1;  // #7169
                        const Tensor<uint8_t, Position::L0A> pipeline_l0a_1_slot_2 = _l0a_1.slot[slot_16];  // #6613
                        const Tensor<bfloat16_t, Position::L0A> pipeline_l0a_1_view_2 = _l0a_1.slot[slot_16].as<bfloat16_t>();  // #6614
                        const int32_t slot_17 = _l0bcnt_1 & 1;  // #7170
                        const int32_t add_13 = slot_17 + 2;  // #7171
                        const Tensor<uint8_t, Position::L0B> pipeline_l0b_1_slot_2 = _l0b_1.slot[slot_17];  // #6615
                        const Tensor<bfloat16_t, Position::L0B> pipeline_l0b_1_view_2 = _l0b_1.slot[slot_17].as<bfloat16_t>();  // #6616
                        get_buf(PIPE_MTE1, slot_16, 0);  // #7172
                        get_buf(PIPE_MTE1, add_9, 0);  // #7174
                        l1_to_l0<true>(pipeline_l0a_1_view_2, pipeline_slot_7, 128, 128, 128, 128);  // #6617
                        rls_buf(PIPE_MTE1, add_9, 0);  // #7175
                        rls_buf(PIPE_MTE1, slot_16, 0);  // #7173
                        get_buf(PIPE_MTE1, add_13, 0);  // #7176
                        get_buf(PIPE_MTE1, add_8, 0);  // #7178
                        l1_to_l0<true>(pipeline_l0b_1_view_2, pipeline_slot_6, 128, 128, 128, 128);  // #6618
                        rls_buf(PIPE_MTE1, add_8, 0);  // #7179
                        rls_buf(PIPE_MTE1, add_13, 0);  // #7177
                        get_buf(PIPE_M, add_10, 0);  // #7180
                        get_buf(PIPE_M, slot_16, 0);  // #7182
                        get_buf(PIPE_M, add_13, 0);  // #7184
                        mmad(pipeline_slot_8, pipeline_l0a_1_view_2, pipeline_l0b_1_view_2, 128, 128, 128, true);  // #6619
                        rls_buf(PIPE_M, add_13, 0);  // #7185
                        rls_buf(PIPE_M, slot_16, 0);  // #7183
                        rls_buf(PIPE_M, add_10, 0);  // #7181
                        _l0acnt_1 = _l0acnt_1 + 1;  // #6620 #6621
                        _l0bcnt_1 = _l0bcnt_1 + 1;  // #6622 #6623
                    }
                    get_buf(PIPE_FIX, add_11, 0);  // #7186
                    get_buf(PIPE_FIX, add_10, 0);  // #7188
                    l0c_to_ub(pipeline_slot_9, pipeline_slot_8, 128, 128, 64, 128, 2, (bool)(0), false, 0.0f, 0, false, false);  // #6625
                    rls_buf(PIPE_FIX, add_10, 0);  // #7189
                    rls_buf(PIPE_FIX, add_11, 0);  // #7187
                    const int32_t mod_18 = sub_95 & 3;  // #6626
                    const bool pipeline_cmp_56 = mod_18 == 0;  // #6627
                    if (pipeline_cmp_56) {  // #6629
                        CUBE_READY<PIPE_MTE1>(3);  // #6628
                    }
                    const bool pipeline_cmp_57 = mod_18 == 1;  // #6630
                    if (pipeline_cmp_57) {  // #6632
                        CUBE_READY<PIPE_MTE1>(4);  // #6631
                    }
                    const bool pipeline_cmp_58 = mod_18 == 2;  // #6633
                    if (pipeline_cmp_58) {  // #6635
                        CUBE_READY<PIPE_MTE1>(5);  // #6634
                    }
                    const bool pipeline_cmp_59 = mod_18 == 3;  // #6636
                    if (pipeline_cmp_59) {  // #6638
                        CUBE_READY<PIPE_MTE1>(6);  // #6637
                    }
                    const int32_t mod_19 = sub_95 & 1;  // #6639
                    const bool pipeline_cmp_60 = mod_19 == 0;  // #6640
                    if (pipeline_cmp_60) {  // #6642
                        CUBE_READY<PIPE_FIX>(7);  // #6641
                    }
                    const bool pipeline_cmp_61 = mod_19 == 1;  // #6643
                    if (pipeline_cmp_61) {  // #6645
                        CUBE_READY<PIPE_FIX>(8);  // #6644
                    }
                }
            }
            WAIT_VEC<PIPE_FIX>(1);  // #5975
            WAIT_VEC<PIPE_FIX>(2);  // #5976
            WAIT_VEC<PIPE_FIX>(7);  // #5991
            WAIT_VEC<PIPE_FIX>(8);  // #5992
            PipeBarrier<PIPE_ALL>();  // #5994
            CUBE_READY<PIPE_FIX>(1);  // #5995
            WAIT_VEC<PIPE_S>(1);  // #5996
        }
        PipeBarrier<PIPE_ALL>();  // #6821
        WAIT_VEC<PIPE_S>(0);  // #6819
        CUBE_READY<PIPE_FIX>(0);  // #6820
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #6773
    }
    return;  // #3539
}

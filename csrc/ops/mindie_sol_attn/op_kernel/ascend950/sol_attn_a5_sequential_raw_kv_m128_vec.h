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

__aicore__ inline void sol_attn_a5_sequential_raw_kv_m128_vec(GM_ADDR q_, GM_ADDR k_, GM_ADDR v_, GM_ADDR out_, GM_ADDR lse_, int32_t BH, int32_t T, int32_t H, int32_t NT, int32_t QT, int32_t NG, int32_t NP, int32_t QT8, int32_t TL, int32_t sink_begin, int32_t sink_end, float scale, float log2_scale, float tau, float inv_tail_len, float inv_nt, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> q((__gm__ bfloat16_t*)q_);
    GMTensor<bfloat16_t> k((__gm__ bfloat16_t*)k_);
    GMTensor<bfloat16_t> v((__gm__ bfloat16_t*)v_);
    GMTensor<bfloat16_t> out((__gm__ bfloat16_t*)out_);
    GMTensor<float> lse((__gm__ float*)lse_);
    const int32_t mul_1 = (BH * NP) * 128;  // #6858 #6859
    const uint64_t dimension_factor_1 = (uint64_t)(mul_1);  // #6860
    const uint64_t dimension_product_bits_1 = dimension_factor_1 * 2ULL;  // #6861
    const int64_t dimension_product_1 = (int64_t)(dimension_product_bits_1);  // #6862
    const GMTensor<bfloat16_t> kc((__gm__ bfloat16_t*)(workspace + (0)));  // #6863
    const int32_t mul_3 = (BH * NP) * 128;  // #6864 #6865
    const uint64_t dimension_factor_2 = (uint64_t)(mul_3);  // #6866
    const uint64_t dimension_product_bits_2 = dimension_factor_2 * 2ULL;  // #6867
    const int64_t dimension_product_2 = (int64_t)(dimension_product_bits_2);  // #6868
    const int64_t add_35 = dimension_product_1 + dimension_product_2;  // #6869
    const GMTensor<bfloat16_t> vc((__gm__ bfloat16_t*)(workspace + (dimension_product_1)));  // #6870
    const int32_t mul_5 = (BH * NP) * 128;  // #6871 #6872
    const uint64_t dimension_factor_3 = (uint64_t)(mul_5);  // #6873
    const uint64_t dimension_product_bits_3 = dimension_factor_3 * 4ULL;  // #6874
    const int64_t dimension_product_3 = (int64_t)(dimension_product_bits_3);  // #6875
    const int64_t add_36 = add_35 + dimension_product_3;  // #6876
    const GMTensor<float> kc_f32((__gm__ float*)(workspace + (add_35)));  // #6877
    const int32_t mul_7 = (BH * NT) * 128;  // #6878 #6879
    const uint64_t dimension_factor_4 = (uint64_t)(mul_7);  // #6880
    const uint64_t dimension_product_bits_4 = dimension_factor_4 * 4ULL;  // #6881
    const int64_t dimension_product_4 = (int64_t)(dimension_product_bits_4);  // #6882
    const int64_t add_37 = add_36 + dimension_product_4;  // #6883
    const GMTensor<float> q_bar((__gm__ float*)(workspace + (add_36)));  // #6884
    const int32_t idiv_137 = NT / 16;  // #7604
    const int32_t idiv_138 = NT % 16;  // #7605
    const bool idiv_139 = idiv_138 != 0;  // #7606
    const bool idiv_140 = NT < 0;  // #7607
    const bool idiv_142 = idiv_140 == false;  // #7609
    const bool idiv_143 = idiv_139 && idiv_142;  // #7610
    const int32_t idiv_144 = (idiv_143) ? (1) : (0);  // #7611
    const int32_t ceil_div = idiv_137 + idiv_144;  // #6885
    const int32_t threshold_pitch = ceil_div * 16;  // #6886
    const int32_t mul_8 = BH * threshold_pitch;  // #6887
    const uint64_t dimension_factor_5 = (uint64_t)(mul_8);  // #6888
    const uint64_t dimension_product_bits_5 = dimension_factor_5 * 4ULL;  // #6889
    const int64_t dimension_product_5 = (int64_t)(dimension_product_bits_5);  // #6890
    const int64_t add_38 = add_37 + dimension_product_5;  // #6891
    const GMTensor<float> threshold((__gm__ float*)(workspace + (add_37)));  // #6892
    const int32_t mul_9 = BH * QT;  // #6893
    const int32_t mul_10 = mul_9 * NG;  // #6894
    const int32_t idiv_145 = mul_10 / 8;  // #7612
    const int32_t idiv_146 = mul_10 % 8;  // #7613
    const bool idiv_147 = idiv_146 != 0;  // #7614
    const bool idiv_148 = mul_10 < 0;  // #7615
    const bool idiv_150 = idiv_148 == false;  // #7617
    const bool idiv_151 = idiv_147 && idiv_150;  // #7618
    const int32_t idiv_152 = (idiv_151) ? (1) : (0);  // #7619
    const int32_t ceil_div_1 = idiv_145 + idiv_152;  // #6895
    const int32_t mul_11 = ceil_div_1 * 8;  // #6896
    const uint64_t dimension_factor_6 = (uint64_t)(mul_11);  // #6897
    const uint64_t dimension_product_bits_6 = dimension_factor_6 * 8ULL;  // #6898
    const int64_t dimension_product_6 = (int64_t)(dimension_product_bits_6);  // #6899
    const int64_t add_39 = add_38 + dimension_product_6;  // #6900
    const GMTensor<uint64_t> approx_mask((__gm__ uint64_t*)(workspace + (add_38)));  // #6901
    const int32_t mul_12 = BH * QT;  // #6902
    const GMTensor<uint64_t> masks = approx_mask;  // #6903
    const int32_t mul_13 = BH * QT8;  // #6904
    const int32_t idiv_153 = mul_13 / 16;  // #7620
    const int32_t idiv_154 = mul_13 % 16;  // #7621
    const bool idiv_155 = idiv_154 != 0;  // #7622
    const bool idiv_156 = mul_13 < 0;  // #7623
    const bool idiv_158 = idiv_156 == false;  // #7625
    const bool idiv_159 = idiv_155 && idiv_158;  // #7626
    const int32_t idiv_160 = (idiv_159) ? (1) : (0);  // #7627
    const int32_t ceil_div_2 = idiv_153 + idiv_160;  // #6905
    const int32_t mul_14 = ceil_div_2 * 16;  // #6906
    const uint64_t dimension_factor_7 = (uint64_t)(mul_14);  // #6907
    const uint64_t dimension_product_bits_7 = dimension_factor_7 * 4ULL;  // #6908
    const int64_t dimension_product_7 = (int64_t)(dimension_product_bits_7);  // #6909
    const GMTensor<int32_t> exact_count((__gm__ int32_t*)(workspace + (add_39)));  // #6911
    const GMTensor<int32_t> counts = exact_count;  // #6912
    const int32_t mul_16 = mul_9 * NP;  // #6914
    const int32_t idiv_161 = mul_16 / 32;  // #7628
    const int32_t idiv_162 = mul_16 % 32;  // #7629
    const bool idiv_163 = idiv_162 != 0;  // #7630
    const bool idiv_164 = mul_16 < 0;  // #7631
    const bool idiv_166 = idiv_164 == false;  // #7633
    const bool idiv_167 = idiv_163 && idiv_166;  // #7634
    const int32_t idiv_168 = (idiv_167) ? (1) : (0);  // #7635
    const int32_t ceil_div_3 = idiv_161 + idiv_168;  // #6915
    const GMTensor<uint16_t> exact_idx((__gm__ uint16_t*)(workspace + (add_39 + dimension_product_7)));  // #6910 #6921 #6916
    const int32_t mul_18 = BH * QT;  // #6922
    const GMTensor<uint16_t> indices = exact_idx;  // #6923
    {  // #6925
        const Buff<bfloat16_t, Position::UB, 2> q_in((uint64_t)(0), (uint64_t)(16384));  // #37
        const Buff<bfloat16_t, Position::UB, 2> k_in((uint64_t)(32768), (uint64_t)(16384));  // #38
        const Buff<bfloat16_t, Position::UB, 2> v_in((uint64_t)(65536), (uint64_t)(16384));  // #39
        const Buff<float, Position::UB, 2> q_out((uint64_t)(98304), (uint64_t)(512));  // #40
        const Buff<float, Position::UB, 2> k_out((uint64_t)(99328), (uint64_t)(512));  // #41
        const Buff<bfloat16_t, Position::UB, 2> kc_out((uint64_t)(100352), (uint64_t)(256));  // #42
        const Buff<bfloat16_t, Position::UB, 2> vc_out((uint64_t)(100864), (uint64_t)(256));  // #43
        const int32_t vec_id = GetVecIdx();  // #46
        const int32_t mul_19 = BH * NP;  // #47
        const int32_t _launch_cubes = GetCubeNum();  // #3540
        const int32_t vec_count = _launch_cubes * 2;  // #48
        int32_t input_step_3_state = 0;  // #5742
        int32_t output_step_2_state = 0;  // #5743
        for (int32_t item = vec_id; item < mul_19; item += vec_count) {  // #5756
            const int32_t input_step_carry = (int32_t)(input_step_3_state);  // #5744
            const int32_t output_step_carry = (int32_t)(output_step_2_state);  // #5745
            const int32_t idiv_169 = item / NP;  // #7636
            const int32_t idiv_170 = item % NP;  // #7637
            const bool idiv_171 = idiv_170 != 0;  // #7638
            const bool idiv_172 = item < 0;  // #7639
            const bool idiv_173 = NP < 0;  // #7640
            const bool idiv_174 = idiv_172 != idiv_173;  // #7641
            const bool idiv_175 = idiv_171 && idiv_174;  // #7642
            const int32_t idiv_176 = (idiv_175) ? (1) : (0);  // #7643
            const int32_t bh = idiv_169 - idiv_176;  // #49
            const int32_t block = ascrip::FloorMod<int32_t>(item, NP);  // #50
            const int32_t slot_1 = output_step_carry & 1;  // #7190
            const int32_t add_14 = slot_1 + 6;  // #7191
            const Tensor<float, Position::UB> q_mean = q_out.slot[slot_1];  // #51
            const int32_t add_15 = slot_1 + 8;  // #7193
            const Tensor<float, Position::UB> k_mean = k_out.slot[slot_1];  // #52
            const int32_t add_16 = slot_1 + 10;  // #7195
            const Tensor<bfloat16_t, Position::UB> kc_ub = kc_out.slot[slot_1];  // #53
            const int32_t add_17 = slot_1 + 12;  // #7197
            const Tensor<bfloat16_t, Position::UB> vc_ub = vc_out.slot[slot_1];  // #54
            const bool cmp = block < NT;  // #55
            int32_t input_step_2_state = 0;  // #5746
            const int32_t input_step_carry_slot_2 = input_step_carry & 1;  // #7464
            if (cmp) {  // #165
                const Tensor<bfloat16_t, Position::UB> q_ub = q_in.slot[input_step_carry_slot_2];  // #56
                const int32_t add_18 = input_step_carry_slot_2 + 2;  // #7200
                const Tensor<bfloat16_t, Position::UB> k_ub = k_in.slot[input_step_carry_slot_2];  // #57
                const int32_t add_19 = input_step_carry_slot_2 + 4;  // #7202
                const Tensor<bfloat16_t, Position::UB> v_ub = v_in.slot[input_step_carry_slot_2];  // #58
                const int32_t tok = block * 64;  // #59
                const int32_t valid = Min(64, T - tok);  // #60 #61
                const int32_t idiv_177 = bh / H;  // #7644
                const int32_t idiv_178 = bh % H;  // #7645
                const bool idiv_179 = idiv_178 != 0;  // #7646
                const bool idiv_180 = bh < 0;  // #7647
                const bool idiv_181 = H < 0;  // #7648
                const bool idiv_182 = idiv_180 != idiv_181;  // #7649
                const bool idiv_183 = idiv_179 && idiv_182;  // #7650
                const int32_t idiv_184 = (idiv_183) ? (1) : (0);  // #7651
                const int32_t div = idiv_177 - idiv_184;  // #62
                const int32_t head_offset = (((div * T) * H) + ascrip::FloorMod<int32_t>(bh, H)) * 128;  // #63 #64 #65 #66 #67
                const int32_t mul_22 = H * 128;  // #68
                const GMTensor<bfloat16_t> q_head = q[head_offset];  // #69
                const GMTensor<bfloat16_t> k_head = k[head_offset];  // #71
                const GMTensor<bfloat16_t> v_head = v[head_offset];  // #73
                const Tensor<bfloat16_t, Position::UB> view = q_in.slot[input_step_carry_slot_2];  // #74
                const GMTensor<bfloat16_t> view_1 = q[(head_offset + (tok * mul_22))];  // #77
                const int32_t sub_85 = ((128 + (mul_22 - 128)) * 2) - 256;  // #5948 #5949 #5950 #5951
                get_buf(PIPE_MTE2, input_step_carry_slot_2, 0);  // #7203
                gm_to_ub_pad(view, view_1, valid, 256, sub_85, 0);  // #78
                rls_buf(PIPE_MTE2, input_step_carry_slot_2, 0);  // #7204
                const Tensor<bfloat16_t, Position::UB> view_2 = k_in.slot[input_step_carry_slot_2];  // #79
                const GMTensor<bfloat16_t> view_3 = k[(head_offset + (tok * mul_22))];  // #82
                get_buf(PIPE_MTE2, add_18, 0);  // #7205
                gm_to_ub_pad(view_2, view_3, valid, 256, sub_85, 0);  // #83
                rls_buf(PIPE_MTE2, add_18, 0);  // #7206
                const Tensor<bfloat16_t, Position::UB> view_4 = v_in.slot[input_step_carry_slot_2];  // #84
                const GMTensor<bfloat16_t> view_5 = v[(head_offset + (tok * mul_22))];  // #87
                get_buf(PIPE_MTE2, add_19, 0);  // #7207
                gm_to_ub_pad(view_4, view_5, valid, 256, sub_85, 0);  // #88
                rls_buf(PIPE_MTE2, add_19, 0);  // #7208
                const bool cmp_1 = block == (NT - 1);  // #89 #90
                float inv_len_state = 0.0f;  // #5747
                if (cmp_1) {  // #93
                    inv_len_state = inv_tail_len;  // #5748
                } else {
                    inv_len_state = 0.015625f;  // #5749
                }
                const float inv_len = (float)(inv_len_state);  // #5750
                get_buf(PIPE_V, input_step_carry_slot_2, 0);  // #7209
                get_buf(PIPE_V, add_18, 0);  // #7211
                get_buf(PIPE_V, add_19, 0);  // #7213
                get_buf(PIPE_V, add_14, 0);  // #7215
                get_buf(PIPE_V, add_15, 0);  // #7217
                get_buf(PIPE_V, add_16, 0);  // #7219
                get_buf(PIPE_V, add_17, 0);  // #7221
                reduce_qkv(q_ub.ptr(), k_ub.ptr(), v_ub.ptr(), q_mean.ptr(), k_mean.ptr(), kc_ub.ptr(), vc_ub.ptr(), (int32_t)(valid), (float)(inv_len));  // #153
                rls_buf(PIPE_V, add_17, 0);  // #7222
                rls_buf(PIPE_V, add_16, 0);  // #7220
                rls_buf(PIPE_V, add_15, 0);  // #7218
                rls_buf(PIPE_V, add_14, 0);  // #7216
                rls_buf(PIPE_V, add_19, 0);  // #7214
                rls_buf(PIPE_V, add_18, 0);  // #7212
                rls_buf(PIPE_V, input_step_carry_slot_2, 0);  // #7210
                input_step_2_state = input_step_carry + 1;  // #154 #5751
            } else {
                get_buf(PIPE_V, add_15, 0);  // #7223
                get_buf(PIPE_V, add_16, 0);  // #7225
                get_buf(PIPE_V, add_17, 0);  // #7227
                zero_summaries(k_mean.ptr(), kc_ub.ptr(), vc_ub.ptr());  // #162
                rls_buf(PIPE_V, add_17, 0);  // #7228
                rls_buf(PIPE_V, add_16, 0);  // #7226
                rls_buf(PIPE_V, add_15, 0);  // #7224
                input_step_2_state = input_step_carry;  // #5752
            }
            const int32_t input_step_2 = (int32_t)(input_step_2_state);  // #5753
            if (block < NT) {  // #166 #175
                const GMTensor<float> view_6 = q_bar[(((bh * NT) + block) * 128)];  // #167 #168 #173
                get_buf(PIPE_MTE3, add_14, 0);  // #7229
                ub_to_gm_pad(view_6, q_mean, 1, 512, 0, 0);  // #174
                rls_buf(PIPE_MTE3, add_14, 0);  // #7230
            }
            const GMTensor<float> view_7 = kc_f32[(item * 128)];  // #178
            get_buf(PIPE_MTE3, add_15, 0);  // #7231
            ub_to_gm_pad(view_7, k_mean, 1, 512, 0, 0);  // #179
            rls_buf(PIPE_MTE3, add_15, 0);  // #7232
            const GMTensor<bfloat16_t> view_8 = kc[(item * 128)];  // #182
            get_buf(PIPE_MTE3, add_16, 0);  // #7233
            ub_to_gm_pad(view_8, kc_ub, 1, 256, 0, 0);  // #183
            rls_buf(PIPE_MTE3, add_16, 0);  // #7234
            const GMTensor<bfloat16_t> view_9 = vc[(item * 128)];  // #186
            get_buf(PIPE_MTE3, add_17, 0);  // #7235
            ub_to_gm_pad(view_9, vc_ub, 1, 256, 0, 0);  // #187
            rls_buf(PIPE_MTE3, add_17, 0);  // #7236
            const int32_t output_step_1 = output_step_carry + 1;  // #188
            input_step_3_state = input_step_2;  // #5754
            output_step_2_state = output_step_1;  // #5755
        }
        PipeBarrier<PIPE_ALL>();  // #6780
        VEC_READY<PIPE_MTE3>(0);  // #6778
        WAIT_CUBE<PIPE_S>(0);  // #6779
        WAIT_CUBE<PIPE_S>(0);  // #6786
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #6924
    }
    {  // #6930
        const Buff<float, Position::UB, 2> centroids((uint64_t)(0), (uint64_t)(32768));  // #6926
        const Tensor<float, Position::UB> moments((uint64_t)(65536));  // #6927
        const Buff<float, Position::UB, 2> cutoffs((uint64_t)(66560), (uint64_t)(16384));  // #6928
        const int32_t vec_id_1 = GetVecIdx();  // #199
        const int32_t _launch_cubes_1 = GetCubeNum();  // #3541
        const int32_t vec_count_1 = _launch_cubes_1 * 2;  // #200
        int32_t centroid_step_5_state = 0;  // #5757
        int32_t cutoff_step_3_state = 0;  // #5758
        for (int32_t bh_1 = vec_id_1; bh_1 < BH; bh_1 += vec_count_1) {  // #5777
            const int32_t centroid_step_carry = (int32_t)(centroid_step_5_state);  // #5759
            const int32_t cutoff_step_carry = (int32_t)(cutoff_step_3_state);  // #5760
            get_buf(PIPE_V, 2, 0);  // #7237
            reset_key_moments(moments.ptr());  // #210
            rls_buf(PIPE_V, 2, 0);  // #7238
            int32_t centroid_step_2_state = centroid_step_carry;  // #5761
            for (int32_t block_1 = 0; block_1 < NT; block_1 += 64) {  // #5764
                const int32_t centroid_step_carry_1 = (int32_t)(centroid_step_2_state);  // #5762
                const int32_t slot_8 = centroid_step_carry_1 & 1;  // #7239
                const Tensor<float, Position::UB> inputs = centroids.slot[slot_8];  // #211
                const int32_t rows = Min(64, NT - block_1);  // #212 #213
                const int32_t start = (bh_1 * NP) + block_1;  // #214 #215
                const Tensor<float, Position::UB> view_10 = centroids.slot[slot_8];  // #216
                const GMTensor<float> view_11 = kc_f32[(start * 128)];  // #219
                get_buf(PIPE_MTE2, slot_8, 0);  // #7240
                gm_to_ub_pad(view_10, view_11, rows, 512, 0, 0);  // #220
                rls_buf(PIPE_MTE2, slot_8, 0);  // #7241
                get_buf(PIPE_V, slot_8, 0);  // #7242
                get_buf(PIPE_V, 2, 0);  // #7244
                add_key_moments(inputs.ptr(), moments.ptr(), (int32_t)(rows));  // #263
                rls_buf(PIPE_V, 2, 0);  // #7245
                rls_buf(PIPE_V, slot_8, 0);  // #7243
                centroid_step_2_state = centroid_step_carry_1 + 1;  // #264 #5763
            }
            const int32_t centroid_step_2 = (int32_t)(centroid_step_2_state);  // #5765
            get_buf(PIPE_V, 2, 0);  // #7246
            normalize_key_moments(moments.ptr(), (float)(inv_nt), (float)(log2_scale));  // #308
            rls_buf(PIPE_V, 2, 0);  // #7247
            int32_t centroid_step_4_state = centroid_step_2;  // #5766
            int32_t cutoff_step_2_state = cutoff_step_carry;  // #5767
            for (int32_t block_2 = 0; block_2 < NT; block_2 += 64) {  // #5772
                const int32_t centroid_step_carry_2 = (int32_t)(centroid_step_4_state);  // #5768
                const int32_t cutoff_step_carry_1 = (int32_t)(cutoff_step_2_state);  // #5769
                const int32_t slot_9 = centroid_step_carry_2 & 1;  // #7248
                const Tensor<float, Position::UB> inputs_1 = centroids.slot[slot_9];  // #309
                const int32_t slot_10 = cutoff_step_carry_1 & 1;  // #7249
                const int32_t add_41 = slot_10 + 3;  // #7250
                const Tensor<float, Position::UB> outputs = cutoffs.slot[slot_10];  // #310
                const int32_t rows_1 = Min(64, NT - block_2);  // #311 #312
                const int32_t start_1 = (bh_1 * NT) + block_2;  // #313 #314
                const Tensor<float, Position::UB> view_12 = centroids.slot[slot_9];  // #315
                const GMTensor<float> view_13 = q_bar[(start_1 * 128)];  // #318
                get_buf(PIPE_MTE2, slot_9, 0);  // #7251
                gm_to_ub_pad(view_12, view_13, rows_1, 512, 0, 0);  // #319
                rls_buf(PIPE_MTE2, slot_9, 0);  // #7252
                get_buf(PIPE_V, slot_9, 0);  // #7253
                get_buf(PIPE_V, 2, 0);  // #7255
                get_buf(PIPE_V, add_41, 0);  // #7257
                project_diag_threshold(inputs_1.ptr(), moments.ptr(), outputs.ptr(), (int32_t)(rows_1), (float)(tau));  // #365
                rls_buf(PIPE_V, add_41, 0);  // #7258
                rls_buf(PIPE_V, 2, 0);  // #7256
                rls_buf(PIPE_V, slot_9, 0);  // #7254
                const GMTensor<float> view_14 = threshold[((bh_1 * threshold_pitch) + block_2)];  // #368
                get_buf(PIPE_MTE3, add_41, 0);  // #7259
                ub_to_gm_pad(view_14, outputs, rows_1, 4, 7, 0);  // #369
                rls_buf(PIPE_MTE3, add_41, 0);  // #7260
                const int32_t centroid_step_3 = centroid_step_carry_2 + 1;  // #370
                const int32_t cutoff_step_1 = cutoff_step_carry_1 + 1;  // #371
                centroid_step_4_state = centroid_step_3;  // #5770
                cutoff_step_2_state = cutoff_step_1;  // #5771
            }
            const int32_t centroid_step_4 = (int32_t)(centroid_step_4_state);  // #5773
            const int32_t cutoff_step_2 = (int32_t)(cutoff_step_2_state);  // #5774
            centroid_step_5_state = centroid_step_4;  // #5775
            cutoff_step_3_state = cutoff_step_2;  // #5776
        }
        PipeBarrier<PIPE_ALL>();  // #6794
        VEC_READY<PIPE_MTE3>(0);  // #6792
        WAIT_CUBE<PIPE_S>(0);  // #6793
        WAIT_CUBE<PIPE_S>(0);  // #6800
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #6929
    }
    {  // #6967
        const Buff<float, Position::UB, 2> scores((uint64_t)(0), (uint64_t)(4096));  // #6940
        const Tensor<uint64_t, Position::UB> bits((uint64_t)(8192));  // #6941
        const Tensor<uint16_t, Position::UB> packed_indices((uint64_t)(8448));  // #6942
        const Tensor<float, Position::UB> packed_count((uint64_t)(10496));  // #6943
        const Tensor<float, Position::UB> cutoffs_1((uint64_t)(10752));  // #6944
        const Tensor<int32_t, Position::UB> written((uint64_t)(10816));  // #6945
        VEC_READY<PIPE_V>(0);  // #6946
        VEC_READY<PIPE_V>(0);  // #6946
        const int32_t idiv_185 = NT / 32;  // #7652
        const int32_t idiv_186 = NT % 32;  // #7653
        const bool idiv_187 = idiv_186 != 0;  // #7654
        const bool idiv_188 = NT < 0;  // #7655
        const bool idiv_190 = idiv_188 == false;  // #7657
        const bool idiv_191 = idiv_187 && idiv_190;  // #7658
        const int32_t idiv_192 = (idiv_191) ? (1) : (0);  // #7659
        const int32_t q_stripes = idiv_185 + idiv_192;  // #6947
        const int32_t group_id = GetCubeIdx();  // #6949
        const int32_t mul_29 = BH * q_stripes;  // #6950
        const int32_t cube_count = GetCubeNum();  // #6951
        int32_t score_step_3_state = 0;  // #6952
        for (int32_t stripe = group_id; stripe < mul_29; stripe += cube_count) {  // #6965
            const int32_t score_step_carry = (int32_t)(score_step_3_state);  // #6953
            const int32_t idiv_193 = stripe / q_stripes;  // #7660
            const int32_t idiv_194 = stripe % q_stripes;  // #7661
            const bool idiv_195 = idiv_194 != 0;  // #7662
            const bool idiv_196 = stripe < 0;  // #7663
            const bool idiv_197 = q_stripes < 0;  // #7664
            const bool idiv_198 = idiv_196 != idiv_197;  // #7665
            const bool idiv_199 = idiv_195 && idiv_198;  // #7666
            const int32_t idiv_200 = (idiv_199) ? (1) : (0);  // #7667
            const int32_t bh_2 = idiv_193 - idiv_200;  // #6954
            const int32_t q_base = ascrip::FloorMod<int32_t>(stripe, q_stripes) * 32;  // #6955 #6956
            const int32_t subblock_id = GetSubBlockIdx();  // #399
            const int32_t begin = q_base + (subblock_id * 16);  // #400 #401
            const int32_t live = Max(0, Min(16, NT - begin));  // #402 #403 #404
            if (live > 0) {  // #405 #411
                const Tensor<float, Position::UB> view_15 = cutoffs_1;  // #406
                const GMTensor<float> view_16 = threshold[((bh_2 * threshold_pitch) + begin)];  // #409
                get_buf(PIPE_MTE2, 5, 0);  // #7261
                gm_to_ub_pad(view_15, view_16, 1, live * 4, 0, 0);  // #5960 #410
                rls_buf(PIPE_MTE2, 5, 0);  // #7262
            }
            int32_t score_step_2_state = score_step_carry;  // #6957
            for (int32_t group = 0; group < NG; group += 1) {  // #6962
                const int32_t score_step_carry_1 = (int32_t)(score_step_2_state);  // #6958
                const int32_t slot_11 = score_step_carry_1 & 1;  // #7263
                const Tensor<float, Position::UB> score = scores.slot[slot_11];  // #6959
                WAIT_CUBE<PIPE_S>(0);  // #445
                const int32_t subblock_id_1 = GetSubBlockIdx();  // #446
                const int32_t local_base = q_base + (subblock_id_1 * 16);  // #447 #448
                const int32_t idiv_201 = local_base / 2;  // #7668
                const int32_t idiv_202 = local_base % 2;  // #7669
                const bool idiv_203 = idiv_202 != 0;  // #7670
                const bool idiv_204 = local_base < 0;  // #7671
                const bool idiv_206 = idiv_204 != false;  // #7673
                const bool idiv_207 = idiv_203 && idiv_206;  // #7674
                const int32_t idiv_208 = (idiv_207) ? (1) : (0);  // #7675
                const int32_t qi_base = idiv_201 - idiv_208;  // #449
                const int32_t rows_2 = Max(0, Min(8, QT - qi_base));  // #450 #451 #452
                if (rows_2 > 0) {  // #453 #867
                    get_buf(PIPE_V, slot_11, 0);  // #7264
                    get_buf(PIPE_V, 5, 0);  // #7266
                    get_buf(PIPE_V, 2, 0);  // #7268
                    get_buf(PIPE_V, 3, 0);  // #7270
                    get_buf(PIPE_V, 4, 0);  // #7272
                    pack_score_rows(score.ptr(), cutoffs_1.ptr(), bits.ptr(), packed_indices.ptr(), packed_count.ptr(), (int32_t)(local_base), (int32_t)(rows_2), (int32_t)(group * 64), (int32_t)(NT), (int32_t)(sink_begin), (int32_t)(sink_end), (float)(log2_scale));  // #454 #819
                    rls_buf(PIPE_V, 4, 0);  // #7273
                    rls_buf(PIPE_V, 3, 0);  // #7271
                    rls_buf(PIPE_V, 2, 0);  // #7269
                    rls_buf(PIPE_V, 5, 0);  // #7267
                    rls_buf(PIPE_V, slot_11, 0);  // #7265
                    const int32_t first = (bh_2 * QT) + qi_base;  // #820 #821
                    const GMTensor<uint64_t> view_20 = approx_mask[((first * NG) + group)];  // #826
                    get_buf(PIPE_MTE3, 2, 0);  // #7274
                    ub_to_gm_pad(view_20, bits, rows_2, 8, 0, (NG - 1) * 8);  // #827 #5946 #828
                    rls_buf(PIPE_MTE3, 2, 0);  // #7275
                    for (int32_t row = 0; row < rows_2; row += 1) {  // #5786
                        get_buf(PIPE_S, 4, 0);  // #7276
                        const float load = packed_count.load(row * 8);  // #830 #831
                        rls_buf(PIPE_S, 4, 0);  // #7277
                        const int32_t length = (int32_t)(load);  // #832
                        const bool cmp_7 = group > 0;  // #833
                        int32_t offset_1_state = 0;  // #5782
                        if (cmp_7) {  // #839
                            get_buf(PIPE_S, 6, 0);  // #7278
                            const int32_t offset = written.load(row * 8);  // #835 #836
                            rls_buf(PIPE_S, 6, 0);  // #7279
                            offset_1_state = offset;  // #5783
                        } else {
                            offset_1_state = 0;  // #5784
                        }
                        const int32_t offset_1 = (int32_t)(offset_1_state);  // #5785
                        if (length > 0) {  // #840 #851
                            const int32_t tile = first + row;  // #841
                            const GMTensor<uint16_t> view_21 = exact_idx[((tile * NP) + offset_1)];  // #846
                            const Tensor<uint16_t, Position::UB> view_22 = packed_indices[(row * 128)];  // #849
                            get_buf(PIPE_MTE3, 3, 0);  // #7280
                            ub_to_gm_pad(view_21, view_22, 1, length * 2, 0, 0);  // #5947 #850
                            rls_buf(PIPE_MTE3, 3, 0);  // #7281
                        }
                        get_buf(PIPE_S, 6, 0);  // #7282
                        written.store(row * 8, (int32_t)(offset_1 + length));  // #853 #854 #855
                        rls_buf(PIPE_S, 6, 0);  // #7283
                    }
                    if ((group + 1) == NG) {  // #858 #859 #866
                        const GMTensor<int32_t> view_23 = exact_count[((bh_2 * QT8) + qi_base)];  // #864
                        get_buf(PIPE_MTE3, 6, 0);  // #7284
                        ub_to_gm_pad(view_23, written, rows_2, 4, 0, 0);  // #865
                        rls_buf(PIPE_MTE3, 6, 0);  // #7285
                    }
                }
                VEC_READY<PIPE_V>(0);  // #868
                score_step_2_state = score_step_carry_1 + 1;  // #6960 #6961
            }
            score_step_3_state = (int32_t)(score_step_2_state);  // #6963 #6964
        }
        PipeBarrier<PIPE_ALL>();  // #6811
        VEC_READY<PIPE_MTE3>(1);  // #6809
        WAIT_CUBE<PIPE_S>(1);  // #6810
        WAIT_CUBE<PIPE_S>(1);  // #6817
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #6966
    }
    {  // #7050
        const Buff<bfloat16_t, Position::L1, 4> l1p((uint64_t)(196608), (uint64_t)(32768));  // #6977
        const Buff<float, Position::UB, 2> score_1((uint64_t)(0), (uint64_t)(32768));  // #6980
        const Tensor<bfloat16_t, Position::UB> prob((uint64_t)(65536));  // #6981
        const Tensor<bfloat16_t, Position::UB> view_24 = prob;  // #6982
        const Tensor<bfloat16_t, Position::UB> prob_half = prob;  // #6983
        const Buff<float, Position::UB, 2> product((uint64_t)(82176), (uint64_t)(32768));  // #6984
        const Tensor<float, Position::UB> acc((uint64_t)(147712));  // #6985
        const Tensor<float, Position::UB> row_max((uint64_t)(180480));  // #6986
        const Tensor<float, Position::UB> row_sum((uint64_t)(180736));  // #6987
        const Buff<float, Position::UB, 5> stats((uint64_t)(180992), (uint64_t)(768));  // #6988
        const Tensor<float, Position::UB> adjusted((uint64_t)(184832));  // #6989
        const Tensor<float, Position::UB> tail((uint64_t)(217600));  // #6990
        const Tensor<bfloat16_t, Position::UB> transposed((uint64_t)(217856));  // #6991
        const Tensor<bfloat16_t, Position::UB> out_ub((uint64_t)(234240));  // #6992
        const int32_t subblock_id_2 = GetSubBlockIdx();  // #895
        const int32_t row_begin = subblock_id_2 * 64;  // #896
        const int32_t last_len = T - ((NT - 1) * 64);  // #6993 #6994 #6995
        const int32_t cores = GetCubeNum();  // #6996
        const int32_t tiles = BH * QT;  // #6997
        const int32_t idiv_209 = NG / 2;  // #7676
        const int32_t idiv_210 = NG % 2;  // #7677
        const bool idiv_211 = idiv_210 != 0;  // #7678
        const bool idiv_212 = NG < 0;  // #7679
        const bool idiv_214 = idiv_212 == false;  // #7681
        const bool idiv_215 = idiv_211 && idiv_214;  // #7682
        const int32_t idiv_216 = (idiv_215) ? (1) : (0);  // #7683
        const int32_t approx_steps = idiv_209 + idiv_216;  // #6998
        const bool cmp_10 = sink_end == NT;  // #6999
        int32_t approx_steps_2_state = 0;  // #7000
        if (cmp_10) {  // #7004
            const int32_t idiv_217 = sink_begin / 128;  // #7684
            const int32_t idiv_218 = sink_begin % 128;  // #7685
            const bool idiv_219 = idiv_218 != 0;  // #7686
            const bool idiv_220 = sink_begin < 0;  // #7687
            const bool idiv_222 = idiv_220 == false;  // #7689
            const bool idiv_223 = idiv_219 && idiv_222;  // #7690
            const int32_t idiv_224 = (idiv_223) ? (1) : (0);  // #7691
            approx_steps_2_state = idiv_217 + idiv_224;  // #7001 #7002
        } else {
            approx_steps_2_state = approx_steps;  // #7003
        }
        const int32_t approx_steps_2 = (int32_t)(approx_steps_2_state);  // #7005
        const int32_t group_id_1 = GetCubeIdx();  // #7006
        const int32_t mul_42 = 2 * cores;  // #7007
        for (int32_t base = group_id_1; base < tiles; base += mul_42) {  // #7048
            const int32_t next_tile = Min(base + cores, tiles - 1);  // #7008 #7009 #7010
            const int32_t idiv_225 = base / QT;  // #7692
            const int32_t idiv_226 = base % QT;  // #7693
            const bool idiv_227 = idiv_226 != 0;  // #7694
            const bool idiv_228 = base < 0;  // #7695
            const bool idiv_229 = QT < 0;  // #7696
            const bool idiv_230 = idiv_228 != idiv_229;  // #7697
            const bool idiv_231 = idiv_227 && idiv_230;  // #7698
            const int32_t idiv_232 = (idiv_231) ? (1) : (0);  // #7699
            const int32_t bh0 = idiv_225 - idiv_232;  // #7011
            const int32_t idiv_233 = next_tile / QT;  // #7700
            const int32_t idiv_234 = next_tile % QT;  // #7701
            const bool idiv_235 = idiv_234 != 0;  // #7702
            const bool idiv_236 = next_tile < 0;  // #7703
            const bool idiv_238 = idiv_236 != idiv_229;  // #7705
            const bool idiv_239 = idiv_235 && idiv_238;  // #7706
            const int32_t idiv_240 = (idiv_239) ? (1) : (0);  // #7707
            const int32_t bh1 = idiv_233 - idiv_240;  // #7012
            const int32_t qi0 = ascrip::FloorMod<int32_t>(base, QT);  // #7013
            const int32_t qi1 = ascrip::FloorMod<int32_t>(next_tile, QT);  // #7014
            const int32_t count0 = exact_count.load((bh0 * QT8) + qi0);  // #7016 #7017 #7018
            const int32_t count1 = exact_count.load((bh1 * QT8) + qi1);  // #7020 #7021 #7022
            const int32_t exact0 = (count0 + 1) >> 1;  // #7023 #7024
            const int32_t exact1 = (count1 + 1) >> 1;  // #7025 #7026
            const int32_t steps0 = exact0 + (approx_steps_2 * (int32_t)(count0 < NT));  // #7027 #7028 #7029 #7030
            const int32_t steps1 = exact1 + (approx_steps_2 * (int32_t)(count1 < NT));  // #7031 #7032 #7033 #7034
            const int32_t odd0 = count0 & 1;  // #7035
            const int32_t odd1 = count1 & 1;  // #7036
            const int32_t has_next = (int32_t)((base + cores) < tiles);  // #7037 #7038 #7039
            const int32_t total = steps0 + (has_next * steps1);  // #7040 #7041
            const int32_t max_1 = Max(total, 0);  // #7042
            const int32_t add_90 = max_1 + 5;  // #7043
            VEC_READY<PIPE_V>(1);  // #5972
            VEC_READY<PIPE_V>(2);  // #5973
            VEC_READY<PIPE_V>(7);  // #5988
            VEC_READY<PIPE_V>(8);  // #5989
            for (int32_t pipeline_beat = 0; pipeline_beat < add_90; pipeline_beat += 1) {  // #7047
                const int32_t sub_94 = pipeline_beat - 1;  // #6187
                const bool pipeline_cmp_7 = sub_94 >= 0;  // #6188
                const bool pipeline_cmp_8 = sub_94 < max_1;  // #6189
                const bool pipeline_and_1 = pipeline_cmp_7 && pipeline_cmp_8;  // #6190
                const int32_t sub_94_slot_2 = sub_94 & 1;  // #7465
                const int32_t sub_94_slot_4 = sub_94 & 3;  // #7466
                if (pipeline_and_1) {  // #6441
                    const bool pipeline_cmp_9 = sub_94_slot_2 == 0;  // #6193
                    if (pipeline_cmp_9) {  // #6195
                        WAIT_CUBE<PIPE_V>(1);  // #6194
                    }
                    const bool pipeline_cmp_10 = sub_94_slot_2 == 1;  // #6196
                    if (pipeline_cmp_10) {  // #6198
                        WAIT_CUBE<PIPE_V>(2);  // #6197
                    }
                    const bool pipeline_cmp_11 = sub_94_slot_4 == 0;  // #6200
                    if (pipeline_cmp_11) {  // #6202
                        WAIT_CUBE<PIPE_MTE3>(3);  // #6201
                    }
                    const bool pipeline_cmp_12 = sub_94_slot_4 == 1;  // #6203
                    if (pipeline_cmp_12) {  // #6205
                        WAIT_CUBE<PIPE_MTE3>(4);  // #6204
                    }
                    const bool pipeline_cmp_13 = sub_94_slot_4 == 2;  // #6206
                    if (pipeline_cmp_13) {  // #6208
                        WAIT_CUBE<PIPE_MTE3>(5);  // #6207
                    }
                    const bool pipeline_cmp_21 = sub_94_slot_4 == 3;  // #6209
                    if (pipeline_cmp_21) {  // #6211
                        WAIT_CUBE<PIPE_MTE3>(6);  // #6210
                    }
                    const int32_t add_42 = sub_94_slot_2 + 4;  // #7287
                    const Tensor<float, Position::UB> pipeline_slot_3 = score_1.slot[sub_94_slot_2];  // #6212
                    const int32_t slot_13 = ascrip::FloorMod<int32_t>(sub_94, 5);  // #7288
                    const int32_t add_43 = slot_13 + 12;  // #7289
                    const Tensor<float, Position::UB> pipeline_slot_4 = stats.slot[slot_13];  // #6213
                    const Tensor<bfloat16_t, Position::L1> pipeline_slot_5 = l1p.slot[sub_94_slot_4];  // #6214
                    const bool pipeline_cmp_21_1 = sub_94 >= steps0;  // #6215
                    const int32_t pipeline_second_1 = (int32_t)(pipeline_cmp_21_1);  // #6216
                    const int32_t pipeline_mul_73 = pipeline_second_1 * steps0;  // #6217
                    const int32_t pipeline_step_1 = sub_94 - pipeline_mul_73;  // #6218
                    const int32_t pipeline_sub_47 = exact1 - exact0;  // #6219
                    const int32_t pipeline_mul_74 = pipeline_second_1 * pipeline_sub_47;  // #6220
                    const int32_t pipeline_exact_steps_1 = exact0 + pipeline_mul_74;  // #6221
                    const int32_t pipeline_sub_48 = odd1 - odd0;  // #6222
                    const int32_t pipeline_mul_75 = pipeline_second_1 * pipeline_sub_48;  // #6223
                    const int32_t pipeline_odd_1 = odd0 + pipeline_mul_75;  // #6224
                    const int32_t pipeline_mul_76 = pipeline_second_1 * cores;  // #6225
                    const int32_t pipeline_tile_2 = base + pipeline_mul_76;  // #6226
                    const bool pipeline_cmp_22 = pipeline_step_1 == 0;  // #6227
                    if (pipeline_cmp_22) {  // #6229
                        get_buf(PIPE_V, 10, 0);  // #7291
                        get_buf(PIPE_V, 11, 0);  // #7293
                        init_rows(row_max.ptr(), row_sum.ptr());  // #6228
                        rls_buf(PIPE_V, 11, 0);  // #7294
                        rls_buf(PIPE_V, 10, 0);  // #7292
                    }
                    const Tensor<float, Position::UB> pipeline_old_weight = stats.slot[slot_13];  // #6230
                    const bool pipeline_cmp_23 = pipeline_odd_1 != 0;  // #6231
                    bool pipeline_choice_1_state = false;  // #6232
                    if (pipeline_cmp_23) {  // #6237
                        const int32_t pipeline_sub_49 = pipeline_exact_steps_1 - 1;  // #6233
                        pipeline_choice_1_state = pipeline_step_1 == pipeline_sub_49;  // #6234 #6235
                    } else {
                        pipeline_choice_1_state = false;  // #6236
                    }
                    const bool pipeline_choice_1 = (bool)(pipeline_choice_1_state);  // #6238
                    if (pipeline_choice_1) {  // #6407
                        const bool pipeline_cmp_25 = last_len < 64;  // #6239
                        int32_t pipeline_valid_3_state = 0;  // #6240
                        if (pipeline_cmp_25) {  // #6256
                            const int32_t pipeline_mul_77 = pipeline_step_1 * 2;  // #6241
                            const int32_t pipeline_mul_78 = pipeline_tile_2 * NP;  // #6243
                            const int32_t pipeline_add_53 = pipeline_mul_78 + pipeline_mul_77;  // #6244
                            const uint16_t pipeline_load_4 = exact_idx.load(pipeline_add_53);  // #6245
                            const int32_t pipeline_block_4 = (int32_t)(pipeline_load_4);  // #6246
                            const int32_t pipeline_sub_50 = NT - 1;  // #6247
                            const bool pipeline_cmp_26 = pipeline_block_4 == pipeline_sub_50;  // #6248
                            int32_t pipeline_valid_2_state = 0;  // #6249
                            if (pipeline_cmp_26) {  // #6252
                                pipeline_valid_2_state = last_len;  // #6250
                            } else {
                                pipeline_valid_2_state = 64;  // #6251
                            }
                            pipeline_valid_3_state = (int32_t)(pipeline_valid_2_state);  // #6253 #6254
                        } else {
                            pipeline_valid_3_state = 64;  // #6255
                        }
                        const int32_t pipeline_valid_3 = (int32_t)(pipeline_valid_3_state);  // #6257
                        const bool pipeline_cmp_27 = pipeline_valid_3 == 64;  // #6258
                        if (pipeline_cmp_27) {  // #6264
                            const Tensor<float, Position::UB> pipeline_view_41 = score_1.slot[sub_94_slot_2];  // #6259
                            get_buf(PIPE_V, add_42, 0);  // #7295
                            get_buf(PIPE_V, 10, 0);  // #7297
                            get_buf(PIPE_V, 11, 0);  // #7299
                            get_buf(PIPE_V, add_43, 0);  // #7301
                            get_buf(PIPE_V, 6, 0);  // #7303
                            softmax_single_block(pipeline_view_41.ptr(), row_max.ptr(), row_sum.ptr(), pipeline_old_weight.ptr(), prob_half.ptr(), (float)(scale));  // #6260
                            rls_buf(PIPE_V, 6, 0);  // #7304
                            rls_buf(PIPE_V, add_43, 0);  // #7302
                            rls_buf(PIPE_V, 11, 0);  // #7300
                            rls_buf(PIPE_V, 10, 0);  // #7298
                            rls_buf(PIPE_V, add_42, 0);  // #7296
                        } else {
                            const Tensor<float, Position::UB> pipeline_view_42 = score_1.slot[sub_94_slot_2];  // #6261
                            const Tensor<float, Position::UB> pipeline_view_43 = adjusted;  // #6262
                            get_buf(PIPE_V, add_42, 0);  // #7305
                            get_buf(PIPE_V, 17, 0);  // #7307
                            get_buf(PIPE_V, 10, 0);  // #7309
                            get_buf(PIPE_V, 11, 0);  // #7311
                            get_buf(PIPE_V, add_43, 0);  // #7313
                            get_buf(PIPE_V, 6, 0);  // #7315
                            softmax_partial_block(pipeline_view_42.ptr(), pipeline_view_43.ptr(), row_max.ptr(), row_sum.ptr(), pipeline_old_weight.ptr(), prob_half.ptr(), (float)(scale), (int32_t)(pipeline_valid_3));  // #6263
                            rls_buf(PIPE_V, 6, 0);  // #7316
                            rls_buf(PIPE_V, add_43, 0);  // #7314
                            rls_buf(PIPE_V, 11, 0);  // #7312
                            rls_buf(PIPE_V, 10, 0);  // #7310
                            rls_buf(PIPE_V, 17, 0);  // #7308
                            rls_buf(PIPE_V, add_42, 0);  // #7306
                        }
                        const Tensor<bfloat16_t, Position::UB> pipeline_packed = prob;  // #6265
                        const Tensor<bfloat16_t, Position::L1> pipeline_view_44 = l1p.slot[sub_94_slot_4][(((row_begin / 16) * 2048) + (row_begin % 16))];  // #6268
                        const Tensor<bfloat16_t, Position::UB> pipeline_view_45 = prob;  // #6269
                        get_buf(PIPE_MTE3, sub_94_slot_4, 0);  // #7317
                        get_buf(PIPE_MTE3, 6, 0);  // #7319
                        ub_to_l1_nz(pipeline_view_44, pipeline_view_45, 32, 64, 128, 64, 33);  // #6270
                        rls_buf(PIPE_MTE3, 6, 0);  // #7320
                        rls_buf(PIPE_MTE3, sub_94_slot_4, 0);  // #7318
                        const Tensor<bfloat16_t, Position::L1> pipeline_view_46 = l1p.slot[sub_94_slot_4][((((row_begin / 16) * 2048) + 512) + (row_begin % 16))];  // #6273
                        const Tensor<bfloat16_t, Position::UB> pipeline_view_47 = prob[2112];  // #6274
                        get_buf(PIPE_MTE3, sub_94_slot_4, 0);  // #7321
                        get_buf(PIPE_MTE3, 6, 0);  // #7323
                        ub_to_l1_nz(pipeline_view_46, pipeline_view_47, 32, 64, 128, 64, 33);  // #6275
                        rls_buf(PIPE_MTE3, 6, 0);  // #7324
                        rls_buf(PIPE_MTE3, sub_94_slot_4, 0);  // #7322
                    } else {
                        const uint64_t pipeline_all_bits = (uint64_t)(-1);  // #6276
                        const bool pipeline_cmp_28 = pipeline_step_1 < pipeline_exact_steps_1;  // #6277
                        uint64_t pipeline_bits0_1_state = 0ULL;  // #6278
                        uint64_t pipeline_bits1_6_state = 0ULL;  // #6279
                        float pipeline_length_1_state = 0.0f;  // #6280
                        int32_t pipeline_tail_col_2_state = 0;  // #6281
                        float pipeline_tail_delta_2_state = 0.0f;  // #6282
                        if (pipeline_cmp_28) {  // #6358
                            const bool pipeline_cmp_29 = last_len < 64;  // #6283
                            bool pipeline_choice_2_state = false;  // #6284
                            if (pipeline_cmp_29) {  // #6289
                                const int32_t pipeline_sub_53 = pipeline_exact_steps_1 - 1;  // #6285
                                pipeline_choice_2_state = pipeline_step_1 == pipeline_sub_53;  // #6286 #6287
                            } else {
                                pipeline_choice_2_state = false;  // #6288
                            }
                            const bool pipeline_choice_2 = (bool)(pipeline_choice_2_state);  // #6290
                            uint64_t pipeline_bits1_2_state = 0ULL;  // #6291
                            if (pipeline_choice_2) {  // #6311
                                const int32_t pipeline_mul_79 = 2 * pipeline_step_1;  // #6292
                                const int32_t pipeline_add_56 = pipeline_mul_79 + 1;  // #6293
                                const int32_t pipeline_mul_80 = pipeline_tile_2 * NP;  // #6295
                                const int32_t pipeline_add_57 = pipeline_mul_80 + pipeline_add_56;  // #6296
                                const uint16_t pipeline_load_5 = exact_idx.load(pipeline_add_57);  // #6297
                                const int32_t pipeline_block1 = (int32_t)(pipeline_load_5);  // #6298
                                const int32_t pipeline_sub_54 = NT - 1;  // #6299
                                const bool pipeline_cmp_31 = pipeline_block1 == pipeline_sub_54;  // #6300
                                uint64_t pipeline_bits1_1_state = 0ULL;  // #6301
                                if (pipeline_cmp_31) {  // #6307
                                    const uint64_t pipeline_shl = 1ULL << last_len;  // #6303
                                    pipeline_bits1_1_state = pipeline_shl - 1ULL;  // #6304 #6305
                                } else {
                                    pipeline_bits1_1_state = pipeline_all_bits;  // #6306
                                }
                                pipeline_bits1_2_state = (uint64_t)(pipeline_bits1_1_state);  // #6308 #6309
                            } else {
                                pipeline_bits1_2_state = pipeline_all_bits;  // #6310
                            }
                            const uint64_t pipeline_bits1_2 = (uint64_t)(pipeline_bits1_2_state);  // #6312
                            pipeline_bits0_1_state = pipeline_all_bits;  // #6313
                            pipeline_bits1_6_state = pipeline_bits1_2;  // #6314
                            pipeline_length_1_state = 1.0f;  // #6315
                            pipeline_tail_col_2_state = 0;  // #6316
                            pipeline_tail_delta_2_state = 0.0f;  // #6317
                        } else {
                            const int32_t pipeline_sub_55 = pipeline_step_1 - pipeline_exact_steps_1;  // #6318
                            const int32_t pipeline_grp = pipeline_sub_55 * 2;  // #6319
                            const int32_t pipeline_mul_81 = pipeline_tile_2 * NG;  // #6321
                            const int32_t pipeline_add_58 = pipeline_mul_81 + pipeline_grp;  // #6322
                            const uint64_t pipeline_bits0 = approx_mask.load(pipeline_add_58);  // #6323
                            const int32_t pipeline_add_59 = pipeline_grp + 1;  // #6325
                            const bool pipeline_cmp_32 = pipeline_add_59 < NG;  // #6326
                            uint64_t pipeline_bits1_5_state = 0ULL;  // #6327
                            if (pipeline_cmp_32) {  // #6335
                                const int32_t pipeline_mul_82 = pipeline_tile_2 * NG;  // #6330
                                const int32_t pipeline_add_61 = pipeline_mul_82 + pipeline_add_59;  // #6331
                                pipeline_bits1_5_state = approx_mask.load(pipeline_add_61);  // #6332 #6333
                            } else {
                                pipeline_bits1_5_state = 0ULL;  // #6334
                            }
                            const uint64_t pipeline_bits1_5 = (uint64_t)(pipeline_bits1_5_state);  // #6336
                            const int32_t pipeline_add_62 = pipeline_grp + 2;  // #6337
                            const bool pipeline_cmp_33 = pipeline_add_62 >= NG;  // #6338
                            int32_t pipeline_tail_col_1_state = 0;  // #6339
                            float pipeline_tail_delta_1_state = 0.0f;  // #6340
                            if (pipeline_cmp_33) {  // #6350
                                const int32_t pipeline_sub_56 = NT - 1;  // #6341
                                const int32_t pipeline_mul_83 = pipeline_grp * 64;  // #6342
                                const int32_t pipeline_tail_col = pipeline_sub_56 - pipeline_mul_83;  // #6343
                                const int32_t pipeline_sub_57 = last_len - 64;  // #6344
                                const float pipeline_tail_delta = (float)(pipeline_sub_57);  // #6345
                                pipeline_tail_col_1_state = pipeline_tail_col;  // #6346
                                pipeline_tail_delta_1_state = pipeline_tail_delta;  // #6347
                            } else {
                                pipeline_tail_col_1_state = 0;  // #6348
                                pipeline_tail_delta_1_state = 0.0f;  // #6349
                            }
                            const int32_t pipeline_tail_col_1 = (int32_t)(pipeline_tail_col_1_state);  // #6351
                            const float pipeline_tail_delta_1 = (float)(pipeline_tail_delta_1_state);  // #6352
                            pipeline_bits0_1_state = pipeline_bits0;  // #6353
                            pipeline_bits1_6_state = pipeline_bits1_5;  // #6354
                            pipeline_length_1_state = 64.0f;  // #6355
                            pipeline_tail_col_2_state = pipeline_tail_col_1;  // #6356
                            pipeline_tail_delta_2_state = pipeline_tail_delta_1;  // #6357
                        }
                        const uint64_t pipeline_bits0_1 = (uint64_t)(pipeline_bits0_1_state);  // #6359
                        const uint64_t pipeline_bits1_6 = (uint64_t)(pipeline_bits1_6_state);  // #6360
                        const float pipeline_length_1 = (float)(pipeline_length_1_state);  // #6361
                        const int32_t pipeline_tail_col_2 = (int32_t)(pipeline_tail_col_2_state);  // #6362
                        const float pipeline_tail_delta_2 = (float)(pipeline_tail_delta_2_state);  // #6363
                        const bool pipeline_cmp_34 = pipeline_bits0_1 != pipeline_all_bits;  // #6364
                        bool pipeline_choice_4_state = false;  // #6365
                        if (pipeline_cmp_34) {  // #6375
                            pipeline_choice_4_state = true;  // #6366
                        } else {
                            const bool pipeline_cmp_35 = pipeline_bits1_6 != pipeline_all_bits;  // #6367
                            bool pipeline_choice_3_state = false;  // #6368
                            if (pipeline_cmp_35) {  // #6372
                                pipeline_choice_3_state = true;  // #6369
                            } else {
                                pipeline_choice_3_state = pipeline_tail_delta_2 != 0.0f;  // #6370 #6371
                            }
                            pipeline_choice_4_state = (bool)(pipeline_choice_3_state);  // #6373 #6374
                        }
                        const bool pipeline_choice_4 = (bool)(pipeline_choice_4_state);  // #6376
                        if (pipeline_choice_4) {  // #6395
                            const bool pipeline_cmp_37 = scale >= 1.1754943508222875e-38f;  // #6377
                            bool pipeline_choice_5_state = false;  // #6378
                            if (pipeline_cmp_37) {  // #6382
                                pipeline_choice_5_state = pipeline_tail_delta_2 == 0.0f;  // #6379 #6380
                            } else {
                                pipeline_choice_5_state = false;  // #6381
                            }
                            const bool pipeline_choice_5 = (bool)(pipeline_choice_5_state);  // #6383
                            if (pipeline_choice_5) {  // #6389
                                get_buf(PIPE_V, add_42, 0);  // #7325
                                fill_invalid_scores(pipeline_slot_3.ptr(), (uint64_t)(pipeline_bits0_1), (uint64_t)(pipeline_bits1_6));  // #6384
                                rls_buf(PIPE_V, add_42, 0);  // #7326
                                const Tensor<float, Position::UB> pipeline_view_48 = score_1.slot[sub_94_slot_2];  // #6385
                                get_buf(PIPE_V, add_42, 0);  // #7327
                                get_buf(PIPE_V, 10, 0);  // #7329
                                get_buf(PIPE_V, 11, 0);  // #7331
                                get_buf(PIPE_V, add_43, 0);  // #7333
                                get_buf(PIPE_V, 6, 0);  // #7335
                                softmax_ascending(pipeline_slot_3.ptr(), row_max.ptr(), row_sum.ptr(), pipeline_old_weight.ptr(), prob.ptr(), pipeline_view_48.ptr(), (float)(scale), (float)(pipeline_length_1));  // #6386
                                rls_buf(PIPE_V, 6, 0);  // #7336
                                rls_buf(PIPE_V, add_43, 0);  // #7334
                                rls_buf(PIPE_V, 11, 0);  // #7332
                                rls_buf(PIPE_V, 10, 0);  // #7330
                                rls_buf(PIPE_V, add_42, 0);  // #7328
                            } else {
                                get_buf(PIPE_V, add_42, 0);  // #7337
                                get_buf(PIPE_V, 17, 0);  // #7339
                                get_buf(PIPE_V, 18, 0);  // #7341
                                scale_masked_scores(pipeline_slot_3.ptr(), adjusted.ptr(), tail.ptr(), (uint64_t)(pipeline_bits0_1), (uint64_t)(pipeline_bits1_6), (float)(scale), (int32_t)(pipeline_tail_col_2));  // #6387
                                rls_buf(PIPE_V, 18, 0);  // #7342
                                rls_buf(PIPE_V, 17, 0);  // #7340
                                rls_buf(PIPE_V, add_42, 0);  // #7338
                                get_buf(PIPE_V, 17, 0);  // #7343
                                get_buf(PIPE_V, 10, 0);  // #7345
                                get_buf(PIPE_V, 11, 0);  // #7347
                                get_buf(PIPE_V, 18, 0);  // #7349
                                get_buf(PIPE_V, add_43, 0);  // #7351
                                get_buf(PIPE_V, 6, 0);  // #7353
                                softmax_ascending_1(adjusted.ptr(), row_max.ptr(), row_sum.ptr(), pipeline_old_weight.ptr(), prob.ptr(), tail.ptr(), (float)(pipeline_length_1), (float)(pipeline_tail_delta_2));  // #6388
                                rls_buf(PIPE_V, 6, 0);  // #7354
                                rls_buf(PIPE_V, add_43, 0);  // #7352
                                rls_buf(PIPE_V, 18, 0);  // #7350
                                rls_buf(PIPE_V, 11, 0);  // #7348
                                rls_buf(PIPE_V, 10, 0);  // #7346
                                rls_buf(PIPE_V, 17, 0);  // #7344
                            }
                        } else {
                            const bool pipeline_cmp_39 = scale < 0.0f;  // #6390
                            if (pipeline_cmp_39) {  // #6394
                                get_buf(PIPE_V, add_42, 0);  // #7355
                                get_buf(PIPE_V, 10, 0);  // #7357
                                get_buf(PIPE_V, 11, 0);  // #7359
                                get_buf(PIPE_V, add_43, 0);  // #7361
                                get_buf(PIPE_V, 6, 0);  // #7363
                                softmax_descending(pipeline_slot_3.ptr(), row_max.ptr(), row_sum.ptr(), pipeline_old_weight.ptr(), prob.ptr(), (float)(scale), (float)(pipeline_length_1));  // #6391
                                rls_buf(PIPE_V, 6, 0);  // #7364
                                rls_buf(PIPE_V, add_43, 0);  // #7362
                                rls_buf(PIPE_V, 11, 0);  // #7360
                                rls_buf(PIPE_V, 10, 0);  // #7358
                                rls_buf(PIPE_V, add_42, 0);  // #7356
                            } else {
                                const Tensor<float, Position::UB> pipeline_view_49 = score_1.slot[sub_94_slot_2];  // #6392
                                get_buf(PIPE_V, add_42, 0);  // #7365
                                get_buf(PIPE_V, 10, 0);  // #7367
                                get_buf(PIPE_V, 11, 0);  // #7369
                                get_buf(PIPE_V, add_43, 0);  // #7371
                                get_buf(PIPE_V, 6, 0);  // #7373
                                softmax_ascending(pipeline_slot_3.ptr(), row_max.ptr(), row_sum.ptr(), pipeline_old_weight.ptr(), prob.ptr(), pipeline_view_49.ptr(), (float)(scale), (float)(pipeline_length_1));  // #6393
                                rls_buf(PIPE_V, 6, 0);  // #7374
                                rls_buf(PIPE_V, add_43, 0);  // #7372
                                rls_buf(PIPE_V, 11, 0);  // #7370
                                rls_buf(PIPE_V, 10, 0);  // #7368
                                rls_buf(PIPE_V, add_42, 0);  // #7366
                            }
                        }
                        const Tensor<bfloat16_t, Position::UB> pipeline_packed_1 = prob;  // #6396
                        const Tensor<bfloat16_t, Position::L1> pipeline_view_50 = l1p.slot[sub_94_slot_4][(((row_begin / 16) * 2048) + (row_begin % 16))];  // #6399
                        const Tensor<bfloat16_t, Position::UB> pipeline_view_51 = prob;  // #6400
                        get_buf(PIPE_MTE3, sub_94_slot_4, 0);  // #7375
                        get_buf(PIPE_MTE3, 6, 0);  // #7377
                        ub_to_l1_nz(pipeline_view_50, pipeline_view_51, 64, 64, 128, 64, 65);  // #6401
                        rls_buf(PIPE_MTE3, 6, 0);  // #7378
                        rls_buf(PIPE_MTE3, sub_94_slot_4, 0);  // #7376
                        const Tensor<bfloat16_t, Position::L1> pipeline_view_52 = l1p.slot[sub_94_slot_4][((((row_begin / 16) * 2048) + 1024) + (row_begin % 16))];  // #6404
                        const Tensor<bfloat16_t, Position::UB> pipeline_view_53 = prob[4160];  // #6405
                        get_buf(PIPE_MTE3, sub_94_slot_4, 0);  // #7379
                        get_buf(PIPE_MTE3, 6, 0);  // #7381
                        ub_to_l1_nz(pipeline_view_52, pipeline_view_53, 64, 64, 128, 64, 65);  // #6406
                        rls_buf(PIPE_MTE3, 6, 0);  // #7382
                        rls_buf(PIPE_MTE3, sub_94_slot_4, 0);  // #7380
                    }
                    const int32_t pipeline_sub_60 = steps0 - 1;  // #6408
                    const bool pipeline_cmp_40 = sub_94 == pipeline_sub_60;  // #6409
                    bool pipeline_choice_6_state = false;  // #6410
                    if (pipeline_cmp_40) {  // #6415
                        pipeline_choice_6_state = true;  // #6411
                    } else {
                        const int32_t pipeline_sub_61 = total - 1;  // #6412
                        pipeline_choice_6_state = sub_94 == pipeline_sub_61;  // #6413 #6414
                    }
                    const bool pipeline_choice_6 = (bool)(pipeline_choice_6_state);  // #6416
                    if (pipeline_choice_6) {  // #6420
                        const Tensor<float, Position::UB> pipeline_view_54 = stats.slot[slot_13][64];  // #6417
                        const Tensor<float, Position::UB> pipeline_view_55 = stats.slot[slot_13][128];  // #6418
                        get_buf(PIPE_V, 10, 0);  // #7383
                        get_buf(PIPE_V, 11, 0);  // #7385
                        get_buf(PIPE_V, add_43, 0);  // #7387
                        finish_stats(row_max.ptr(), row_sum.ptr(), pipeline_view_54.ptr(), pipeline_view_55.ptr());  // #6419
                        rls_buf(PIPE_V, add_43, 0);  // #7388
                        rls_buf(PIPE_V, 11, 0);  // #7386
                        rls_buf(PIPE_V, 10, 0);  // #7384
                    }
                    const int32_t mod_14 = sub_94 & 1;  // #6421
                    const bool pipeline_cmp_42 = mod_14 == 0;  // #6422
                    if (pipeline_cmp_42) {  // #6424
                        VEC_READY<PIPE_V>(1);  // #6423
                    }
                    const bool pipeline_cmp_43 = mod_14 == 1;  // #6425
                    if (pipeline_cmp_43) {  // #6427
                        VEC_READY<PIPE_V>(2);  // #6426
                    }
                    const int32_t mod_15 = sub_94 & 3;  // #6428
                    const bool pipeline_cmp_44 = mod_15 == 0;  // #6429
                    if (pipeline_cmp_44) {  // #6431
                        VEC_READY<PIPE_MTE3>(3);  // #6430
                    }
                    const bool pipeline_cmp_45 = mod_15 == 1;  // #6432
                    if (pipeline_cmp_45) {  // #6434
                        VEC_READY<PIPE_MTE3>(4);  // #6433
                    }
                    const bool pipeline_cmp_46 = mod_15 == 2;  // #6435
                    if (pipeline_cmp_46) {  // #6437
                        VEC_READY<PIPE_MTE3>(5);  // #6436
                    }
                    const bool pipeline_cmp_47 = mod_15 == 3;  // #6438
                    if (pipeline_cmp_47) {  // #6440
                        VEC_READY<PIPE_MTE3>(6);  // #6439
                    }
                }
                const int32_t sub_96 = pipeline_beat - 5;  // #6648
                const bool pipeline_cmp_62 = sub_96 >= 0;  // #6649
                const bool pipeline_cmp_63 = sub_96 < max_1;  // #6650
                const bool pipeline_and_3 = pipeline_cmp_62 && pipeline_cmp_63;  // #6651
                const int32_t sub_96_slot_2 = sub_96 & 1;  // #7467
                if (pipeline_and_3) {  // #6766
                    const bool pipeline_cmp_64 = sub_96_slot_2 == 0;  // #6654
                    if (pipeline_cmp_64) {  // #6656
                        WAIT_CUBE<PIPE_V>(7);  // #6655
                    }
                    const bool pipeline_cmp_65 = sub_96_slot_2 == 1;  // #6657
                    if (pipeline_cmp_65) {  // #6659
                        WAIT_CUBE<PIPE_V>(8);  // #6658
                    }
                    const int32_t add_44 = sub_96_slot_2 + 7;  // #7390
                    const Tensor<float, Position::UB> pipeline_slot_10 = product.slot[sub_96_slot_2];  // #6660
                    const int32_t slot_16 = ascrip::FloorMod<int32_t>(sub_96, 5);  // #7391
                    const int32_t add_45 = slot_16 + 12;  // #7392
                    const Tensor<float, Position::UB> pipeline_slot_11 = stats.slot[slot_16];  // #6661
                    const Tensor<float, Position::UB> pipeline_old_weight_1 = stats.slot[slot_16];  // #6662
                    const int32_t pipeline_sub_76 = steps0 - 1;  // #6663
                    const bool pipeline_cmp_49_1 = sub_96 == pipeline_sub_76;  // #6664
                    bool pipeline_choice_8_state = false;  // #6665
                    if (pipeline_cmp_49_1) {  // #6670
                        pipeline_choice_8_state = true;  // #6666
                    } else {
                        const int32_t pipeline_sub_77 = total - 1;  // #6667
                        pipeline_choice_8_state = sub_96 == pipeline_sub_77;  // #6668 #6669
                    }
                    const bool pipeline_choice_8 = (bool)(pipeline_choice_8_state);  // #6671
                    if (pipeline_choice_8) {  // #6758
                        const bool pipeline_cmp_51_1 = sub_96 >= steps0;  // #6672
                        const int32_t pipeline_second_3 = (int32_t)(pipeline_cmp_51_1);  // #6673
                        const int32_t pipeline_sub_78 = bh1 - bh0;  // #6674
                        const int32_t pipeline_mul_105 = pipeline_second_3 * pipeline_sub_78;  // #6675
                        const int32_t pipeline_bh_5 = bh0 + pipeline_mul_105;  // #6676
                        const int32_t pipeline_sub_79 = qi1 - qi0;  // #6677
                        const int32_t pipeline_mul_106 = pipeline_second_3 * pipeline_sub_79;  // #6678
                        const int32_t pipeline_add_81 = qi0 + pipeline_mul_106;  // #6679
                        const int32_t pipeline_mul_107 = pipeline_add_81 * 128;  // #6680
                        const int32_t pipeline_row0_1 = pipeline_mul_107 + row_begin;  // #6681
                        const int32_t pipeline_sub_80 = T - pipeline_row0_1;  // #6682
                        const int32_t pipeline_live_rows = Min(64, pipeline_sub_80);  // #6683
                        const bool pipeline_cmp_52_1 = pipeline_live_rows > 0;  // #6684
                        if (pipeline_cmp_52_1) {  // #6747
                            const int32_t idiv_241 = pipeline_bh_5 / H;  // #7708
                            const int32_t idiv_242 = pipeline_bh_5 % H;  // #7709
                            const bool idiv_243 = idiv_242 != 0;  // #7710
                            const bool idiv_244 = pipeline_bh_5 < 0;  // #7711
                            const bool idiv_245 = H < 0;  // #7712
                            const bool idiv_246 = idiv_244 != idiv_245;  // #7713
                            const bool idiv_247 = idiv_243 && idiv_246;  // #7714
                            const int32_t idiv_248 = (idiv_247) ? (1) : (0);  // #7715
                            const int32_t pipeline_div_8 = idiv_241 - idiv_248;  // #6685
                            const int32_t pipeline_mul_108 = pipeline_div_8 * T;  // #6686
                            const int32_t pipeline_mul_109 = pipeline_mul_108 * H;  // #6687
                            const int32_t pipeline_mod_9_1 = ascrip::FloorMod<int32_t>(pipeline_bh_5, H);  // #6688
                            const int32_t pipeline_add_82 = pipeline_mul_109 + pipeline_mod_9_1;  // #6689
                            const int32_t pipeline_head_offset_2 = pipeline_add_82 * 128;  // #6690
                            const int32_t pipeline_mul_110 = H * 128;  // #6691
                            const GMTensor<bfloat16_t> pipeline_out_head = out[pipeline_head_offset_2];  // #6692
                            const Tensor<float, Position::UB> pipeline_inverse = stats.slot[slot_16][64];  // #6693
                            const bool pipeline_cmp_53_1 = sub_96 == 0;  // #6694
                            bool pipeline_choice_9_state = false;  // #6695
                            if (pipeline_cmp_53_1) {  // #6699
                                pipeline_choice_9_state = true;  // #6696
                            } else {
                                pipeline_choice_9_state = sub_96 == steps0;  // #6697 #6698
                            }
                            const bool pipeline_choice_9 = (bool)(pipeline_choice_9_state);  // #6700
                            if (pipeline_choice_9) {  // #6703
                                get_buf(PIPE_V, add_44, 0);  // #7393
                                get_buf(PIPE_V, add_45, 0);  // #7395
                                get_buf(PIPE_V, 19, 0);  // #7397
                                finish_single_product(pipeline_slot_10.ptr(), pipeline_inverse.ptr(), transposed.ptr());  // #6701
                                rls_buf(PIPE_V, 19, 0);  // #7398
                                rls_buf(PIPE_V, add_45, 0);  // #7396
                                rls_buf(PIPE_V, add_44, 0);  // #7394
                            } else {
                                get_buf(PIPE_V, 9, 0);  // #7399
                                get_buf(PIPE_V, add_44, 0);  // #7401
                                get_buf(PIPE_V, add_45, 0);  // #7403
                                get_buf(PIPE_V, 19, 0);  // #7405
                                final_merge(acc.ptr(), pipeline_slot_10.ptr(), pipeline_old_weight_1.ptr(), pipeline_inverse.ptr(), transposed.ptr());  // #6702
                                rls_buf(PIPE_V, 19, 0);  // #7406
                                rls_buf(PIPE_V, add_45, 0);  // #7404
                                rls_buf(PIPE_V, add_44, 0);  // #7402
                                rls_buf(PIPE_V, 9, 0);  // #7400
                            }
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_72 = out_ub;  // #6704
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_73 = transposed;  // #6705
                            get_buf(PIPE_V, 20, 0);  // #7407
                            get_buf(PIPE_V, 19, 0);  // #7409
                            transdata5hd(pipeline_view_72, pipeline_view_73, (uint8_t)(4), 64, 128, 1, 128);  // #6706
                            rls_buf(PIPE_V, 19, 0);  // #7410
                            rls_buf(PIPE_V, 20, 0);  // #7408
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_74 = out_ub[16];  // #6707
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_75 = transposed[1024];  // #6708
                            get_buf(PIPE_V, 20, 0);  // #7411
                            get_buf(PIPE_V, 19, 0);  // #7413
                            transdata5hd(pipeline_view_74, pipeline_view_75, (uint8_t)(4), 64, 128, 1, 128);  // #6709
                            rls_buf(PIPE_V, 19, 0);  // #7414
                            rls_buf(PIPE_V, 20, 0);  // #7412
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_76 = out_ub[32];  // #6710
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_77 = transposed[2048];  // #6711
                            get_buf(PIPE_V, 20, 0);  // #7415
                            get_buf(PIPE_V, 19, 0);  // #7417
                            transdata5hd(pipeline_view_76, pipeline_view_77, (uint8_t)(4), 64, 128, 1, 128);  // #6712
                            rls_buf(PIPE_V, 19, 0);  // #7418
                            rls_buf(PIPE_V, 20, 0);  // #7416
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_78 = out_ub[48];  // #6713
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_79 = transposed[3072];  // #6714
                            get_buf(PIPE_V, 20, 0);  // #7419
                            get_buf(PIPE_V, 19, 0);  // #7421
                            transdata5hd(pipeline_view_78, pipeline_view_79, (uint8_t)(4), 64, 128, 1, 128);  // #6715
                            rls_buf(PIPE_V, 19, 0);  // #7422
                            rls_buf(PIPE_V, 20, 0);  // #7420
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_80 = out_ub[64];  // #6716
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_81 = transposed[4096];  // #6717
                            get_buf(PIPE_V, 20, 0);  // #7423
                            get_buf(PIPE_V, 19, 0);  // #7425
                            transdata5hd(pipeline_view_80, pipeline_view_81, (uint8_t)(4), 64, 128, 1, 128);  // #6718
                            rls_buf(PIPE_V, 19, 0);  // #7426
                            rls_buf(PIPE_V, 20, 0);  // #7424
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_82 = out_ub[80];  // #6719
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_83 = transposed[5120];  // #6720
                            get_buf(PIPE_V, 20, 0);  // #7427
                            get_buf(PIPE_V, 19, 0);  // #7429
                            transdata5hd(pipeline_view_82, pipeline_view_83, (uint8_t)(4), 64, 128, 1, 128);  // #6721
                            rls_buf(PIPE_V, 19, 0);  // #7430
                            rls_buf(PIPE_V, 20, 0);  // #7428
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_84 = out_ub[96];  // #6722
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_85 = transposed[6144];  // #6723
                            get_buf(PIPE_V, 20, 0);  // #7431
                            get_buf(PIPE_V, 19, 0);  // #7433
                            transdata5hd(pipeline_view_84, pipeline_view_85, (uint8_t)(4), 64, 128, 1, 128);  // #6724
                            rls_buf(PIPE_V, 19, 0);  // #7434
                            rls_buf(PIPE_V, 20, 0);  // #7432
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_86 = out_ub[112];  // #6725
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_87 = transposed[7168];  // #6726
                            get_buf(PIPE_V, 20, 0);  // #7435
                            get_buf(PIPE_V, 19, 0);  // #7437
                            transdata5hd(pipeline_view_86, pipeline_view_87, (uint8_t)(4), 64, 128, 1, 128);  // #6727
                            rls_buf(PIPE_V, 19, 0);  // #7438
                            rls_buf(PIPE_V, 20, 0);  // #7436
                            const GMTensor<bfloat16_t> pipeline_view_88 = out[(pipeline_head_offset_2 + (pipeline_row0_1 * pipeline_mul_110))];  // #6730
                            const Tensor<bfloat16_t, Position::UB> pipeline_view_89 = out_ub;  // #6731
                            const int32_t pipeline_sub_91 = pipeline_mul_110 - 128;  // #6732
                            const int32_t pipeline_add_89 = 128 + pipeline_sub_91;  // #6733
                            const int32_t pipeline_mul_118 = pipeline_add_89 * 2;  // #6734
                            const int32_t pipeline_sub_92 = pipeline_mul_118 - 256;  // #6735
                            get_buf(PIPE_MTE3, 20, 0);  // #7439
                            ub_to_gm_pad(pipeline_view_88, pipeline_view_89, pipeline_live_rows, 256, 0, pipeline_sub_92);  // #6736
                            rls_buf(PIPE_MTE3, 20, 0);  // #7440
                            const GMTensor<float> pipeline_view_90 = lse[((pipeline_bh_5 * TL) + pipeline_row0_1)];  // #6739
                            const Tensor<float, Position::UB> pipeline_view_91 = stats.slot[slot_16][128];  // #6742
                            const int32_t pipeline_mul_119 = pipeline_live_rows * 4;  // #6743
                            get_buf(PIPE_MTE3, add_45, 0);  // #7441
                            ub_to_gm_pad(pipeline_view_90, pipeline_view_91, 1, pipeline_mul_119, 0, 0);  // #6746
                            rls_buf(PIPE_MTE3, add_45, 0);  // #7442
                        }
                    } else {
                        const bool pipeline_cmp_55_1 = sub_96 == 0;  // #6748
                        bool pipeline_choice_10_state = false;  // #6749
                        if (pipeline_cmp_55_1) {  // #6753
                            pipeline_choice_10_state = true;  // #6750
                        } else {
                            pipeline_choice_10_state = sub_96 == steps0;  // #6751 #6752
                        }
                        const bool pipeline_choice_10 = (bool)(pipeline_choice_10_state);  // #6754
                        if (pipeline_choice_10) {  // #6757
                            get_buf(PIPE_V, add_44, 0);  // #7443
                            get_buf(PIPE_V, 9, 0);  // #7445
                            copy_product(acc.ptr(), pipeline_slot_10.ptr());  // #6755
                            rls_buf(PIPE_V, 9, 0);  // #7446
                            rls_buf(PIPE_V, add_44, 0);  // #7444
                        } else {
                            get_buf(PIPE_V, 9, 0);  // #7447
                            get_buf(PIPE_V, add_44, 0);  // #7449
                            get_buf(PIPE_V, add_45, 0);  // #7451
                            accumulate(acc.ptr(), pipeline_slot_10.ptr(), pipeline_old_weight_1.ptr());  // #6756
                            rls_buf(PIPE_V, add_45, 0);  // #7452
                            rls_buf(PIPE_V, add_44, 0);  // #7450
                            rls_buf(PIPE_V, 9, 0);  // #7448
                        }
                    }
                    const int32_t mod_21 = sub_96 & 1;  // #6759
                    const bool pipeline_cmp_66 = mod_21 == 0;  // #6760
                    if (pipeline_cmp_66) {  // #6762
                        VEC_READY<PIPE_V>(7);  // #6761
                    }
                    const bool pipeline_cmp_67 = mod_21 == 1;  // #6763
                    if (pipeline_cmp_67) {  // #6765
                        VEC_READY<PIPE_V>(8);  // #6764
                    }
                }
            }
            WAIT_CUBE<PIPE_MTE3>(3);  // #5983
            WAIT_CUBE<PIPE_MTE3>(4);  // #5984
            WAIT_CUBE<PIPE_MTE3>(5);  // #5985
            WAIT_CUBE<PIPE_MTE3>(6);  // #5986
            PipeBarrier<PIPE_ALL>();  // #5998
            VEC_READY<PIPE_MTE3>(1);  // #5999
            WAIT_CUBE<PIPE_S>(1);  // #6000
        }
        PipeBarrier<PIPE_ALL>();  // #6825
        VEC_READY<PIPE_MTE3>(0);  // #6823
        WAIT_CUBE<PIPE_S>(0);  // #6824
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #7049
    }
    return;  // #7051
}

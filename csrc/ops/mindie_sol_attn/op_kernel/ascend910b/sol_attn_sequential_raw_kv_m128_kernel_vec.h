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

__aicore__ inline void sol_attn_sequential_raw_kv_m128_kernel_vec(GM_ADDR q_, GM_ADDR k_, GM_ADDR v_, GM_ADDR out_, GM_ADDR lse_, int32_t B, int32_t T, int32_t H, int32_t NT, int32_t NT_Q, int32_t NG, int32_t NT_Q_PAD8, int32_t T_LSE, int32_t sink_start, int32_t sink_end, float scale_log2, float tau, float inv_tail_len, float inv_nt, GM_ADDR workspace)
{
    GMTensor<bfloat16_t> q((__gm__ bfloat16_t*)q_);
    GMTensor<bfloat16_t> k((__gm__ bfloat16_t*)k_);
    GMTensor<bfloat16_t> v((__gm__ bfloat16_t*)v_);
    GMTensor<bfloat16_t> out((__gm__ bfloat16_t*)out_);
    GMTensor<float> lse((__gm__ float*)lse_);
    SetAtomicNone();
    ResetMask();
    SetMaskNorm();
    SEvent<PIPE_MTE2, PIPE_V, 0, 0> ev_mte2_v_ready_d0_1;  // guards accum_pair, scores0, scores1 #3224
    SEvent<PIPE_V, PIPE_MTE2, 1, 0> ev_v_mte2_valid_d0_1;  // guards accum_pair, scores0, scores1 #3225
    SEvent<PIPE_MTE2, PIPE_V, 0, 1> ev_mte2_v_ready_d1_1;  // guards accum_pair, scores0, scores1 #3226
    SEvent<PIPE_V, PIPE_MTE2, 1, 1> ev_v_mte2_valid_d1_1;  // guards accum_pair, scores0, scores1 #3227
    SEvent<PIPE_V, PIPE_MTE3, 0, 0> ev_v_mte3_ready_1;  // guards probability_tiles, ub_rmax_s #3250
    SEvent<PIPE_MTE3, PIPE_V, 1, 0> ev_mte3_v_valid_1;  // guards probability_tiles, ub_rmax_s #3251
    SEvent<PIPE_V, PIPE_MTE3, 0, 0> ev_v_mte3_ready_2;  // guards indices_out, masks_out #3256
    SEvent<PIPE_MTE3, PIPE_V, 1, 1> ev_mte3_v_valid_2;  // guards indices_out, masks_out #3257
    const int32_t mul = B * H;  // #3289
    const int32_t mul_1 = mul * NT;  // #3290
    const int32_t q_bf16_words = mul_1 * 64;  // #3291
    const int32_t k_moment_words = ((mul * NG) * 2) * 128;  // #3293 #3294 #3295
    const int32_t prep_scratch_words = Max(3145728, k_moment_words);  // #3296
    const int32_t prep_words = prep_scratch_words + q_bf16_words;  // #3297
    const int32_t max_ = Max(prep_words, 8650752);  // #3298
    const uint64_t dimension_factor_1 = (uint64_t)(max_);  // #3299
    const uint64_t dimension_product_bits_1 = dimension_factor_1 * 4ULL;  // #3300
    const int64_t dimension_product_1 = (int64_t)(dimension_product_bits_1);  // #3301
    const GMTensor<float> arena((__gm__ float*)(workspace + (0)));  // #3302
    const int32_t mul_5 = max_ * 32;  // #3303
    const int32_t idiv_97 = mul_5 / 16;  // #5143
    const int32_t idiv_98 = mul_5 % 16;  // #5144
    const bool idiv_99 = idiv_98 != 0;  // #5145
    const bool idiv_100 = mul_5 < 0;  // #5146
    const bool idiv_102 = idiv_100 != false;  // #5148
    const bool idiv_103 = idiv_99 && idiv_102;  // #5149
    const int32_t idiv_104 = (idiv_103) ? (1) : (0);  // #5150
    const int32_t div = idiv_97 - idiv_104;  // #3304
    const GMTensor<bfloat16_t> view = arena.as<bfloat16_t>();  // #3305
    const int32_t mul_7 = 128 * NT;  // #3307
    const GMTensor<bfloat16_t> q_bar_bf16 = arena.as<bfloat16_t>()[(2 * prep_scratch_words)];  // #3306 #3309 #3308
    const GMTensor<float> k_moments = arena;  // #3312 #3310 #3311
    const GMTensor<float> route_scores = arena;  // #3313
    const GMTensor<float> score_ws = arena;  // #3314
    const int32_t div_1 = idiv_97 - idiv_104;  // #3316
    const GMTensor<bfloat16_t> view_1 = arena.as<bfloat16_t>();  // #3317
    const GMTensor<bfloat16_t> p_ws = arena.as<bfloat16_t>()[9437184];  // #3318
    const GMTensor<float> pv_ws = arena[7077888];  // #3319
    const int32_t mul_14 = mul_1 * 128;  // #3322
    const uint64_t dimension_factor_2 = (uint64_t)(mul_14);  // #3323
    const uint64_t dimension_product_bits_2 = dimension_factor_2 * 2ULL;  // #3324
    const int64_t dimension_product_2 = (int64_t)(dimension_product_bits_2);  // #3325
    const int64_t add_220 = dimension_product_1 + dimension_product_2;  // #3326
    const GMTensor<bfloat16_t> kc((__gm__ bfloat16_t*)(workspace + (dimension_product_1)));  // #3327
    const int64_t add_221 = add_220 + dimension_product_2;  // #3334
    const GMTensor<bfloat16_t> vc((__gm__ bfloat16_t*)(workspace + (add_220)));  // #3335
    const int32_t mul_19 = (B * NT) * H;  // #3336 #3337
    const int32_t idiv_113 = mul_19 / 16;  // #5159
    const int32_t idiv_114 = mul_19 % 16;  // #5160
    const bool idiv_115 = idiv_114 != 0;  // #5161
    const bool idiv_116 = mul_19 < 0;  // #5162
    const bool idiv_118 = idiv_116 == false;  // #5164
    const bool idiv_119 = idiv_115 && idiv_118;  // #5165
    const int32_t idiv_120 = (idiv_119) ? (1) : (0);  // #5166
    const int32_t ceil_div = idiv_113 + idiv_120;  // #3338
    const int32_t mul_20 = ceil_div * 16;  // #3339
    const uint64_t dimension_factor_4 = (uint64_t)(mul_20);  // #3340
    const uint64_t dimension_product_bits_4 = dimension_factor_4 * 4ULL;  // #3341
    const int64_t dimension_product_4 = (int64_t)(dimension_product_bits_4);  // #3342
    const int64_t add_222 = add_221 + dimension_product_4;  // #3343
    const GMTensor<float> threshold((__gm__ float*)(workspace + (add_221)));  // #3344
    const int32_t mul_21 = H * NT;  // #3345
    const GMTensor<float> threshold_1 = threshold;  // #3346
    const int32_t mul_23 = mul * NT_Q;  // #3348
    const int32_t mul_24 = mul_23 * NG;  // #3349
    const int32_t idiv_121 = mul_24 / 8;  // #5167
    const int32_t idiv_122 = mul_24 % 8;  // #5168
    const bool idiv_123 = idiv_122 != 0;  // #5169
    const bool idiv_124 = mul_24 < 0;  // #5170
    const bool idiv_126 = idiv_124 == false;  // #5172
    const bool idiv_127 = idiv_123 && idiv_126;  // #5173
    const int32_t idiv_128 = (idiv_127) ? (1) : (0);  // #5174
    const int32_t ceil_div_1 = idiv_121 + idiv_128;  // #3350
    const int32_t mul_25 = ceil_div_1 * 8;  // #3351
    const uint64_t dimension_factor_5 = (uint64_t)(mul_25);  // #3352
    const uint64_t dimension_product_bits_5 = dimension_factor_5 * 8ULL;  // #3353
    const int64_t dimension_product_5 = (int64_t)(dimension_product_bits_5);  // #3354
    const int64_t add_223 = add_222 + dimension_product_5;  // #3355
    const GMTensor<uint64_t> group_approx_mask((__gm__ uint64_t*)(workspace + (add_222)));  // #3356
    const int32_t mul_26 = NG * NT_Q;  // #3357
    const int32_t mul_27 = mul_26 * H;  // #3358
    const GMTensor<uint64_t> group_approx_mask_1 = group_approx_mask;  // #3359
    const int32_t mul_29 = mul * NT_Q_PAD8;  // #3361
    const int32_t idiv_129 = mul_29 / 16;  // #5175
    const int32_t idiv_130 = mul_29 % 16;  // #5176
    const bool idiv_131 = idiv_130 != 0;  // #5177
    const bool idiv_132 = mul_29 < 0;  // #5178
    const bool idiv_134 = idiv_132 == false;  // #5180
    const bool idiv_135 = idiv_131 && idiv_134;  // #5181
    const int32_t idiv_136 = (idiv_135) ? (1) : (0);  // #5182
    const int32_t ceil_div_2 = idiv_129 + idiv_136;  // #3362
    const int32_t mul_30 = ceil_div_2 * 16;  // #3363
    const uint64_t dimension_factor_6 = (uint64_t)(mul_30);  // #3364
    const uint64_t dimension_product_bits_6 = dimension_factor_6 * 4ULL;  // #3365
    const int64_t dimension_product_6 = (int64_t)(dimension_product_bits_6);  // #3366
    const GMTensor<int32_t> flat_exact_cnt((__gm__ int32_t*)(workspace + (add_223)));  // #3368
    const int32_t mul_31 = NT_Q_PAD8 * H;  // #3369
    const GMTensor<int32_t> flat_exact_cnt_1 = flat_exact_cnt;  // #3370
    const int32_t index_stride = NG * 64;  // #3371
    const GMTensor<uint16_t> flat_exact_idx((__gm__ uint16_t*)(workspace + (add_223 + dimension_product_6)));  // #3367 #3379 #3374
    {  // #3397
        const Buff<bfloat16_t, Position::UB, 2> q_input((uint64_t)(0), (uint64_t)(16384));  // #3380
        const Buff<bfloat16_t, Position::UB, 2> k_input((uint64_t)(32768), (uint64_t)(16384));  // #3381
        const Buff<bfloat16_t, Position::UB, 2> v_input((uint64_t)(65536), (uint64_t)(16384));  // #3382
        const Tensor<float, Position::UB> sums((uint64_t)(98304));  // #3383
        const Buff<float, Position::UB, 2> q_output((uint64_t)(131072), (uint64_t)(512));  // #3384
        const Buff<bfloat16_t, Position::UB, 2> q_bf16_output((uint64_t)(132096), (uint64_t)(256));  // #3385
        const Buff<bfloat16_t, Position::UB, 2> k_output((uint64_t)(132608), (uint64_t)(256));  // #3386
        const Buff<bfloat16_t, Position::UB, 2> v_output((uint64_t)(133120), (uint64_t)(256));  // #3387
        const Tensor<bfloat16_t, Position::UB> kc_tile((uint64_t)(133632));  // #3388
        const Tensor<float, Position::UB> kc_squares((uint64_t)(150016));  // #3389
        const Tensor<float, Position::UB> moment_tile((uint64_t)(182784));  // #3390
        SEvent<PIPE_V, PIPE_MTE3, 0, 0> moment_ready;  // #76
        SEvent<PIPE_MTE3, PIPE_V, 1, 2> moment_free;  // #77
        DEvent<PIPE_V, PIPE_MTE2, 2, 2, 3> input_v_free;  // #78
        DEvent<PIPE_MTE2, PIPE_V, 0, 0, 1> input_v_ready;  // #79
        DEvent<PIPE_V, PIPE_MTE3, 0, 1, 2> output_ready;  // #80
        DEvent<PIPE_MTE3, PIPE_V, 2, 3, 5> output_free;  // #81
        SEvent<PIPE_V, PIPE_MTE2, 0, 7> tail_zero_ready;  // #82
        const int32_t bh_total = B * H;  // #3391
        const int32_t sub = H + -1;  // #3392
        const int32_t src_gap = sub * 128;  // #3393
        const int32_t vid = GetVecIdx();  // #86
        const int32_t _launch_cubes = GetCubeNum();  // #3394
        const int32_t vnum = _launch_cubes * 2;  // #3395
        const int32_t mul_35 = bh_total * NG;  // #90
        int32_t step_3_state = 0;  // #2641
        for (int32_t task = vid; task < mul_35; task += vnum) {  // #2653
            const int32_t step_carry = (int32_t)(step_3_state);  // #2642
            const int32_t idiv_137 = task / bh_total;  // #5183
            const int32_t idiv_138 = task % bh_total;  // #5184
            const bool idiv_139 = idiv_138 != 0;  // #5185
            const bool idiv_140 = task < 0;  // #5186
            const bool idiv_141 = bh_total < 0;  // #5187
            const bool idiv_142 = idiv_140 != idiv_141;  // #5188
            const bool idiv_143 = idiv_139 && idiv_142;  // #5189
            const int32_t idiv_144 = (idiv_143) ? (1) : (0);  // #5190
            const int32_t group = idiv_137 - idiv_144;  // #91
            const int32_t bh = ascrip::FloorMod<int32_t>(task, bh_total);  // #92
            const int32_t idiv_145 = bh / H;  // #5191
            const int32_t idiv_146 = bh % H;  // #5192
            const bool idiv_147 = idiv_146 != 0;  // #5193
            const bool idiv_148 = bh < 0;  // #5194
            const bool idiv_150 = idiv_148 != false;  // #5196
            const bool idiv_151 = idiv_147 && idiv_150;  // #5197
            const int32_t idiv_152 = (idiv_151) ? (1) : (0);  // #5198
            const int32_t b = idiv_145 - idiv_152;  // #93
            const int32_t h = ascrip::FloorMod<int32_t>(bh, H);  // #94
            const int32_t start = group * 64;  // #95
            const int32_t group_rows = Min(64, NT - start);  // #96 #97
            if (group_rows < 64) {  // #98 #102
                const Tensor<uint32_t, Position::UB> view_2 = kc_tile.as<uint32_t>();  // #99
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #100
                vector_dup(view_2.ptr(), (uint32_t)(0U), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)8, 0);  // #100
                PipeBarrier<PIPE_V>();  // #101
            }
            int32_t step_2_state = step_carry;  // #2643
            for (int32_t local_block = 0; local_block < group_rows; local_block += 1) {  // #2650
                const int32_t step_carry_1 = (int32_t)(step_2_state);  // #2644
                const int32_t block = start + local_block;  // #103
                const int32_t tok = block * 64;  // #104
                const int32_t rows = Min(T - tok, 64);  // #105 #106
                const bool cmp_1 = rows < 64;  // #107
                float inv_rows_state = 0.0f;  // #2645
                if (cmp_1) {  // #110
                    inv_rows_state = inv_tail_len;  // #2646
                } else {
                    inv_rows_state = 0.015625f;  // #2647
                }
                const float inv_rows = (float)(inv_rows_state);  // #2648
                const Tensor<bfloat16_t, Position::UB> q_tile = q_input.get(step_carry_1);  // #111
                const Tensor<bfloat16_t, Position::UB> k_tile = k_input.get(step_carry_1);  // #112
                const Tensor<bfloat16_t, Position::UB> v_tile = v_input.get(step_carry_1);  // #113
                const Tensor<float, Position::UB> q_mean = q_output.get(step_carry_1);  // #114
                const Tensor<bfloat16_t, Position::UB> q_mean_bf16 = q_bf16_output.get(step_carry_1);  // #115
                const Tensor<bfloat16_t, Position::UB> k_mean = k_output.get(step_carry_1);  // #116
                const Tensor<bfloat16_t, Position::UB> v_sum = v_output.get(step_carry_1);  // #117
                input_v_free.wait();  // #118
                if (rows < 64) {  // #119 #130
                    input_v_ready.set();  // #120
                    input_v_ready.wait();  // #121
                    const Tensor<uint32_t, Position::UB> view_3 = q_input.get(step_carry_1).as<uint32_t>();  // #122
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #123
                    vector_dup(view_3.ptr(), (uint32_t)(0U), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)8, 0);  // #123
                    const Tensor<uint32_t, Position::UB> view_4 = k_input.get(step_carry_1).as<uint32_t>();  // #124
                    vector_dup(view_4.ptr(), (uint32_t)(0U), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)8, 0);  // #125
                    const Tensor<uint32_t, Position::UB> view_5 = v_input.get(step_carry_1).as<uint32_t>();  // #126
                    vector_dup(view_5.ptr(), (uint32_t)(0U), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)8, 0);  // #127
                    tail_zero_ready.set();  // #128
                    tail_zero_ready.wait();  // #129
                }
                const GMTensor<bfloat16_t> view_6 = q[(((b * ((T * H) * 128)) + (tok * (H * 128))) + (h * 128))];  // #133
                const int32_t mul_212 = src_gap * 2;  // #3089
                gm_to_ub_pad(q_tile, view_6, rows, 256, mul_212, 0);  // #134
                const GMTensor<bfloat16_t> view_7 = k[(((b * ((T * H) * 128)) + (tok * (H * 128))) + (h * 128))];  // #137
                gm_to_ub_pad(k_tile, view_7, rows, 256, mul_212, 0);  // #138
                const GMTensor<bfloat16_t> view_8 = v[(((b * ((T * H) * 128)) + (tok * (H * 128))) + (h * 128))];  // #141
                gm_to_ub_pad(v_tile, view_8, rows, 256, mul_212, 0);  // #142
                input_v_ready.set();  // #143
                input_v_ready.wait();  // #144
                output_free.wait();  // #145
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #146
                vconv_bf162f32(sums.ptr(), q_tile.ptr(), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #146
                const Tensor<float, Position::UB> view_9 = sums;  // #147
                const Tensor<float, Position::UB> view_10 = sums;  // #148
                const Tensor<float, Position::UB> view_11 = sums[4096];  // #149
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #150
                vadd(view_9.ptr(), view_10.ptr(), view_11.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #150
                const Tensor<float, Position::UB> view_12 = sums;  // #151
                const Tensor<float, Position::UB> view_13 = sums;  // #152
                const Tensor<float, Position::UB> view_14 = sums[2048];  // #153
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #154
                vadd(view_12.ptr(), view_13.ptr(), view_14.ptr(), (uint8_t)(32), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #154
                const Tensor<float, Position::UB> view_15 = sums;  // #155
                const Tensor<float, Position::UB> view_16 = sums;  // #156
                const Tensor<float, Position::UB> view_17 = sums[1024];  // #157
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #158
                vadd(view_15.ptr(), view_16.ptr(), view_17.ptr(), (uint8_t)(16), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #158
                const Tensor<float, Position::UB> view_18 = sums;  // #159
                const Tensor<float, Position::UB> view_19 = sums;  // #160
                const Tensor<float, Position::UB> view_20 = sums[512];  // #161
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #162
                vadd(view_18.ptr(), view_19.ptr(), view_20.ptr(), (uint8_t)(8), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #162
                const Tensor<float, Position::UB> view_21 = sums;  // #163
                const Tensor<float, Position::UB> view_22 = sums;  // #164
                const Tensor<float, Position::UB> view_23 = sums[256];  // #165
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #166
                vadd(view_21.ptr(), view_22.ptr(), view_23.ptr(), (uint8_t)(4), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #166
                const Tensor<float, Position::UB> view_24 = sums;  // #167
                const Tensor<float, Position::UB> view_25 = sums;  // #168
                const Tensor<float, Position::UB> view_26 = sums[128];  // #169
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #170
                vadd(view_24.ptr(), view_25.ptr(), view_26.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #170
                const Tensor<float, Position::UB> view_27 = sums;  // #171
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #172
                vmuls(q_mean.ptr(), view_27.ptr(), (float)(inv_rows), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #172
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #173
                vconv_f322bf16r(q_mean_bf16.ptr(), q_mean.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #173
                vconv_bf162f32(sums.ptr(), k_tile.ptr(), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #174
                const Tensor<float, Position::UB> view_28 = sums;  // #175
                const Tensor<float, Position::UB> view_29 = sums;  // #176
                const Tensor<float, Position::UB> view_30 = sums[4096];  // #177
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #178
                vadd(view_28.ptr(), view_29.ptr(), view_30.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #178
                const Tensor<float, Position::UB> view_31 = sums;  // #179
                const Tensor<float, Position::UB> view_32 = sums;  // #180
                const Tensor<float, Position::UB> view_33 = sums[2048];  // #181
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #182
                vadd(view_31.ptr(), view_32.ptr(), view_33.ptr(), (uint8_t)(32), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #182
                const Tensor<float, Position::UB> view_34 = sums;  // #183
                const Tensor<float, Position::UB> view_35 = sums;  // #184
                const Tensor<float, Position::UB> view_36 = sums[1024];  // #185
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #186
                vadd(view_34.ptr(), view_35.ptr(), view_36.ptr(), (uint8_t)(16), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #186
                const Tensor<float, Position::UB> view_37 = sums;  // #187
                const Tensor<float, Position::UB> view_38 = sums;  // #188
                const Tensor<float, Position::UB> view_39 = sums[512];  // #189
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #190
                vadd(view_37.ptr(), view_38.ptr(), view_39.ptr(), (uint8_t)(8), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #190
                const Tensor<float, Position::UB> view_40 = sums;  // #191
                const Tensor<float, Position::UB> view_41 = sums;  // #192
                const Tensor<float, Position::UB> view_42 = sums[256];  // #193
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #194
                vadd(view_40.ptr(), view_41.ptr(), view_42.ptr(), (uint8_t)(4), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #194
                const Tensor<float, Position::UB> view_43 = sums;  // #195
                const Tensor<float, Position::UB> view_44 = sums;  // #196
                const Tensor<float, Position::UB> view_45 = sums[128];  // #197
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #198
                vadd(view_43.ptr(), view_44.ptr(), view_45.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #198
                const Tensor<float, Position::UB> view_46 = sums;  // #199
                const Tensor<float, Position::UB> view_47 = sums;  // #200
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #201
                vmuls(view_46.ptr(), view_47.ptr(), (float)(inv_rows), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #201
                const Tensor<float, Position::UB> view_48 = sums;  // #202
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #203
                vconv_f322bf16r(k_mean.ptr(), view_48.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #203
                const Tensor<bfloat16_t, Position::UB> view_49 = kc_tile[(local_block * 128)];  // #206
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #207
                ub_to_ub(view_49, k_mean, 1, 8, 0, 0);  // #207
                vconv_bf162f32(sums.ptr(), v_tile.ptr(), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #208
                const Tensor<float, Position::UB> view_50 = sums;  // #209
                const Tensor<float, Position::UB> view_51 = sums;  // #210
                const Tensor<float, Position::UB> view_52 = sums[4096];  // #211
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #212
                vadd(view_50.ptr(), view_51.ptr(), view_52.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #212
                const Tensor<float, Position::UB> view_53 = sums;  // #213
                const Tensor<float, Position::UB> view_54 = sums;  // #214
                const Tensor<float, Position::UB> view_55 = sums[2048];  // #215
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #216
                vadd(view_53.ptr(), view_54.ptr(), view_55.ptr(), (uint8_t)(32), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #216
                const Tensor<float, Position::UB> view_56 = sums;  // #217
                const Tensor<float, Position::UB> view_57 = sums;  // #218
                const Tensor<float, Position::UB> view_58 = sums[1024];  // #219
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #220
                vadd(view_56.ptr(), view_57.ptr(), view_58.ptr(), (uint8_t)(16), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #220
                const Tensor<float, Position::UB> view_59 = sums;  // #221
                const Tensor<float, Position::UB> view_60 = sums;  // #222
                const Tensor<float, Position::UB> view_61 = sums[512];  // #223
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #224
                vadd(view_59.ptr(), view_60.ptr(), view_61.ptr(), (uint8_t)(8), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #224
                const Tensor<float, Position::UB> view_62 = sums;  // #225
                const Tensor<float, Position::UB> view_63 = sums;  // #226
                const Tensor<float, Position::UB> view_64 = sums[256];  // #227
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #228
                vadd(view_62.ptr(), view_63.ptr(), view_64.ptr(), (uint8_t)(4), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #228
                const Tensor<float, Position::UB> view_65 = sums;  // #229
                const Tensor<float, Position::UB> view_66 = sums;  // #230
                const Tensor<float, Position::UB> view_67 = sums[128];  // #231
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #232
                vadd(view_65.ptr(), view_66.ptr(), view_67.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #232
                const Tensor<float, Position::UB> view_68 = sums;  // #233
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #234
                vconv_f322bf16r(v_sum.ptr(), view_68.ptr(), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #234
                input_v_free.set();  // #235
                output_ready.set();  // #236
                output_ready.wait();  // #237
                const GMTensor<bfloat16_t> view_69 = arena.as<bfloat16_t>()[((2 * prep_scratch_words) + (((b * (mul_7 * H)) + (h * mul_7)) + (block * 128)))];  // #238
                ub_to_gm_pad(view_69, q_mean_bf16, 1, 256, 0, 0);  // #239
                const GMTensor<bfloat16_t> view_70 = kc[(((b * ((H * NT) * 128)) + (h * (NT * 128))) + (block * 128))];  // #240
                ub_to_gm_pad(view_70, k_mean, 1, 256, 0, 0);  // #241
                const GMTensor<bfloat16_t> view_71 = vc[(((b * ((H * NT) * 128)) + (h * (NT * 128))) + (block * 128))];  // #242
                ub_to_gm_pad(view_71, v_sum, 1, 256, 0, 0);  // #243
                output_free.set();  // #244
                step_2_state = (int32_t)(step_carry_1 + 1);  // #245 #246 #2649
            }
            const int32_t step_2 = (int32_t)(step_2_state);  // #2651
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #249
            vconv_bf162f32(sums.ptr(), kc_tile.ptr(), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #249
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #250
            vmul(kc_squares.ptr(), sums.ptr(), sums.ptr(), (uint8_t)(128), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #250
            const Tensor<float, Position::UB> view_72 = sums;  // #251
            const Tensor<float, Position::UB> view_73 = sums;  // #252
            const Tensor<float, Position::UB> view_74 = sums[4096];  // #253
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #254
            vadd(view_72.ptr(), view_73.ptr(), view_74.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #254
            const Tensor<float, Position::UB> view_75 = sums;  // #255
            const Tensor<float, Position::UB> view_76 = sums;  // #256
            const Tensor<float, Position::UB> view_77 = sums[2048];  // #257
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #258
            vadd(view_75.ptr(), view_76.ptr(), view_77.ptr(), (uint8_t)(32), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #258
            const Tensor<float, Position::UB> view_78 = sums;  // #259
            const Tensor<float, Position::UB> view_79 = sums;  // #260
            const Tensor<float, Position::UB> view_80 = sums[1024];  // #261
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #262
            vadd(view_78.ptr(), view_79.ptr(), view_80.ptr(), (uint8_t)(16), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #262
            const Tensor<float, Position::UB> view_81 = sums;  // #263
            const Tensor<float, Position::UB> view_82 = sums;  // #264
            const Tensor<float, Position::UB> view_83 = sums[512];  // #265
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #266
            vadd(view_81.ptr(), view_82.ptr(), view_83.ptr(), (uint8_t)(8), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #266
            const Tensor<float, Position::UB> view_84 = sums;  // #267
            const Tensor<float, Position::UB> view_85 = sums;  // #268
            const Tensor<float, Position::UB> view_86 = sums[256];  // #269
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #270
            vadd(view_84.ptr(), view_85.ptr(), view_86.ptr(), (uint8_t)(4), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #270
            const Tensor<float, Position::UB> view_87 = sums;  // #271
            const Tensor<float, Position::UB> view_88 = sums;  // #272
            const Tensor<float, Position::UB> view_89 = sums[128];  // #273
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #274
            vadd(view_87.ptr(), view_88.ptr(), view_89.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #274
            const Tensor<float, Position::UB> view_90 = kc_squares;  // #275
            const Tensor<float, Position::UB> view_91 = kc_squares;  // #276
            const Tensor<float, Position::UB> view_92 = kc_squares[4096];  // #277
            vadd(view_90.ptr(), view_91.ptr(), view_92.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #278
            const Tensor<float, Position::UB> view_93 = kc_squares;  // #279
            const Tensor<float, Position::UB> view_94 = kc_squares;  // #280
            const Tensor<float, Position::UB> view_95 = kc_squares[2048];  // #281
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #282
            vadd(view_93.ptr(), view_94.ptr(), view_95.ptr(), (uint8_t)(32), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #282
            const Tensor<float, Position::UB> view_96 = kc_squares;  // #283
            const Tensor<float, Position::UB> view_97 = kc_squares;  // #284
            const Tensor<float, Position::UB> view_98 = kc_squares[1024];  // #285
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #286
            vadd(view_96.ptr(), view_97.ptr(), view_98.ptr(), (uint8_t)(16), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #286
            const Tensor<float, Position::UB> view_99 = kc_squares;  // #287
            const Tensor<float, Position::UB> view_100 = kc_squares;  // #288
            const Tensor<float, Position::UB> view_101 = kc_squares[512];  // #289
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #290
            vadd(view_99.ptr(), view_100.ptr(), view_101.ptr(), (uint8_t)(8), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #290
            const Tensor<float, Position::UB> view_102 = kc_squares;  // #291
            const Tensor<float, Position::UB> view_103 = kc_squares;  // #292
            const Tensor<float, Position::UB> view_104 = kc_squares[256];  // #293
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #294
            vadd(view_102.ptr(), view_103.ptr(), view_104.ptr(), (uint8_t)(4), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #294
            const Tensor<float, Position::UB> view_105 = kc_squares;  // #295
            const Tensor<float, Position::UB> view_106 = kc_squares;  // #296
            const Tensor<float, Position::UB> view_107 = kc_squares[128];  // #297
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #298
            vadd(view_105.ptr(), view_106.ptr(), view_107.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #298
            moment_free.wait();  // #299
            const Tensor<float, Position::UB> view_108 = moment_tile;  // #300
            const Tensor<float, Position::UB> view_109 = sums;  // #301
            ub_to_ub(view_108, view_109, 1, 16, 0, 0);  // #302
            const Tensor<float, Position::UB> view_110 = moment_tile[128];  // #303
            const Tensor<float, Position::UB> view_111 = kc_squares;  // #304
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #305
            ub_to_ub(view_110, view_111, 1, 16, 0, 0);  // #305
            moment_ready.set();  // #306
            moment_ready.wait();  // #307
            const GMTensor<float> view_112 = arena[((bh * (256 * NG)) + (group * 256))];  // #308
            ub_to_gm_pad(view_112, moment_tile, 2, 512, 0, 0);  // #309
            moment_free.set();  // #310
            step_3_state = step_2;  // #2652
        }
        moment_free.wait();  // #3131
        input_v_free.wait();  // #3132
        input_v_free.wait();  // #3133
        output_free.wait();  // #3134
        output_free.wait();  // #3135
        PipeBarrier<PIPE_ALL>();  // #3144
        WAIT_CUBE<PIPE_S>(0);  // #3138
        ALLVEC_READY<PIPE_MTE3>(1);  // #3139
        ALLVEC_WAIT<PIPE_S>(1);  // #3140
        VEC_READY<PIPE_MTE3>(0);  // #3141
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #3396
    }
    {  // #3424
        const Tensor<float, Position::UB> moment_tile_1((uint64_t)(0));  // #3398
        const GMTensor<float> moment_rows = arena;  // #3403 #3399 #3400 #3401 #3402
        const Buff<bfloat16_t, Position::UB, 2> q_input_1((uint64_t)(16384), (uint64_t)(16384));  // #3404
        const Tensor<float, Position::UB> tile((uint64_t)(49152));  // #3405
        const Tensor<float, Position::UB> squares((uint64_t)(81920));  // #3406
        const Tensor<float, Position::UB> sum_k((uint64_t)(114688));  // #3407
        const Tensor<float, Position::UB> sum_sq((uint64_t)(115200));  // #3408
        const Tensor<float, Position::UB> mean((uint64_t)(115712));  // #3409
        const Tensor<float, Position::UB> variance((uint64_t)(116224));  // #3410
        const Tensor<float, Position::UB> mean_l((uint64_t)(116736));  // #3411
        const Tensor<float, Position::UB> mean_r((uint64_t)(116992));  // #3412
        const Tensor<float, Position::UB> var_l((uint64_t)(117248));  // #3413
        const Tensor<float, Position::UB> var_r((uint64_t)(117504));  // #3414
        const Tensor<float, Position::UB> partial_l((uint64_t)(117760));  // #3415
        const Tensor<float, Position::UB> partial_r((uint64_t)(134144));  // #3416
        const Tensor<float, Position::UB> proj_mean((uint64_t)(150528));  // #3417
        const Tensor<float, Position::UB> proj_var((uint64_t)(150784));  // #3418
        const Tensor<float, Position::UB> std((uint64_t)(151040));  // #3419
        const Tensor<float, Position::UB> result((uint64_t)(151296));  // #3420
        const Buff<float, Position::UB, 2> token_packets((uint64_t)(151552), (uint64_t)(2048));  // #3421
        SEvent<PIPE_MTE2, PIPE_V, 0, 0> input_ready;  // #338
        SEvent<PIPE_V, PIPE_MTE2, 1, 2> input_free;  // #339
        DEvent<PIPE_V, PIPE_MTE2, 2, 3, 7> q_free;  // #340
        DEvent<PIPE_V, PIPE_MTE3, 0, 0, 1> output_ready_1;  // #341
        DEvent<PIPE_MTE3, PIPE_V, 2, 2, 3> output_free_1;  // #342
        const float scale_sq = scale_log2 * scale_log2;  // #3422
        const int32_t vec_id = GetVecIdx();  // #346
        const int32_t mul_40 = B * H;  // #347
        const int32_t _launch_cubes_1 = GetCubeNum();  // #2640
        const int32_t vec_count = _launch_cubes_1 * 2;  // #348
        int32_t q_step_3_state = 0;  // #2654
        for (int32_t bh_1 = vec_id; bh_1 < mul_40; bh_1 += vec_count) {  // #2664
            const int32_t q_step_carry = (int32_t)(q_step_3_state);  // #2655
            const int32_t idiv_153 = bh_1 / H;  // #5199
            const int32_t idiv_154 = bh_1 % H;  // #5200
            const bool idiv_155 = idiv_154 != 0;  // #5201
            const bool idiv_156 = bh_1 < 0;  // #5202
            const bool idiv_158 = idiv_156 != false;  // #5204
            const bool idiv_159 = idiv_155 && idiv_158;  // #5205
            const int32_t idiv_160 = (idiv_159) ? (1) : (0);  // #5206
            const int32_t b_1 = idiv_153 - idiv_160;  // #349
            const int32_t h_1 = ascrip::FloorMod<int32_t>(bh_1, H);  // #350
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #351
            vector_dup(sum_k.ptr(), (float)(0.0f), (uint8_t)(2), (uint16_t)1, 1, (uint8_t)8, 0);  // #351
            vector_dup(sum_sq.ptr(), (float)(0.0f), (uint8_t)(2), (uint16_t)1, 1, (uint8_t)8, 0);  // #352
            for (int32_t first_group = 0; first_group < NG; first_group += 16) {  // #2657
                const int32_t groups = Min(16, NG - first_group);  // #353 #354
                const int32_t start_row = 2 * first_group;  // #355
                const int32_t mul_41 = 2 * groups;  // #356
                const int32_t end_row = start_row + mul_41;  // #357
                input_free.wait();  // #358
                const Tensor<float, Position::UB> view_113 = moment_tile_1;  // #360 #359
                const int32_t sub_8 = end_row - start_row;  // #361
                const GMTensor<float> view_114 = arena[((bh_1 * ((2 * NG) * 128)) + (start_row * 128))];  // #362
                gm_to_ub_pad(view_113, view_114, sub_8, 512, 0, 0);  // #363
                input_ready.set();  // #364
                input_ready.wait();  // #365
                for (int32_t row = 0; row < mul_41; row += 2) {  // #2656
                    const Tensor<float, Position::UB> view_115 = moment_tile_1[(row * 128)];  // #369
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #370
                    vadd(sum_k.ptr(), sum_k.ptr(), view_115.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #370
                    const Tensor<float, Position::UB> view_116 = moment_tile_1[((row + 1) * 128)];  // #371 #374
                    vadd(sum_sq.ptr(), sum_sq.ptr(), view_116.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #375
                }
                input_free.set();  // #378
            }
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #381
            vmuls(mean.ptr(), sum_k.ptr(), (float)(inv_nt), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #381
            vmuls(variance.ptr(), sum_sq.ptr(), (float)(inv_nt), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #382
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #383
            vmul(sum_k.ptr(), mean.ptr(), mean.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #383
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #384
            vsub(variance.ptr(), variance.ptr(), sum_k.ptr(), (uint8_t)(2), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #384
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #385
            vmaxs(variance.ptr(), variance.ptr(), (float)(0.0f), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8, false, false);  // #385
            vmuls(mean.ptr(), mean.ptr(), (float)(scale_log2), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #386
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #387
            vmuls(variance.ptr(), variance.ptr(), (float)(scale_sq), (uint8_t)(2), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #387
            const Tensor<float, Position::UB> view_117 = mean;  // #388
            ub_to_ub(mean_l, view_117, 1, 8, 8, 0);  // #389
            const Tensor<float, Position::UB> view_118 = mean[64];  // #390
            ub_to_ub(mean_r, view_118, 1, 8, 8, 0);  // #391
            const Tensor<float, Position::UB> view_119 = variance;  // #392
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #393
            ub_to_ub(var_l, view_119, 1, 8, 8, 0);  // #393
            const Tensor<float, Position::UB> view_120 = variance[64];  // #394
            ub_to_ub(var_r, view_120, 1, 8, 8, 0);  // #395
            int32_t q_step_2_state = q_step_carry;  // #2658
            for (int32_t g = 0; g < NG; g += 1) {  // #2661
                const int32_t q_step_carry_1 = (int32_t)(q_step_2_state);  // #2659
                const int32_t start_1 = g * 64;  // #396
                const int32_t rows_1 = Min(64, NT - start_1);  // #397 #398
                const Tensor<bfloat16_t, Position::UB> summary_tile = q_input_1.get(q_step_carry_1);  // #399
                q_free.wait();  // #400
                const Tensor<bfloat16_t, Position::UB> view_121 = q_input_1.get(q_step_carry_1);  // #401
                const GMTensor<bfloat16_t> view_122 = arena.as<bfloat16_t>()[((2 * prep_scratch_words) + (((b_1 * (mul_7 * H)) + (h_1 * mul_7)) + (start_1 * 128)))];  // #404
                gm_to_ub_pad(view_121, view_122, rows_1, 256, 0, 0);  // #405
                const int32_t mod = q_step_carry_1 & 1;  // #406
                if (mod == 0) {  // #407 #412
                    SetFlag<PIPE_MTE2, PIPE_V>(6);  // #408
                    WaitFlag<PIPE_MTE2, PIPE_V>(6);  // #409
                } else {
                    SetFlag<PIPE_MTE2, PIPE_V>(7);  // #410
                    WaitFlag<PIPE_MTE2, PIPE_V>(7);  // #411
                }
                if (rows_1 < 64) {  // #413 #419
                    const Tensor<uint32_t, Position::UB> view_123 = q_input_1.get(q_step_carry_1).as<uint32_t>();  // #414
                    const Tensor<uint32_t, Position::UB> view_124 = q_input_1.get(q_step_carry_1).as<uint32_t>()[(rows_1 * 64)];  // #416 #415
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #417 #418
                    vector_dup(view_124.ptr(), (uint32_t)(0U), (uint8_t)(64 - rows_1), (uint16_t)1, 1, (uint8_t)8, 0);  // #418
                }
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #420
                vconv_bf162f32(tile.ptr(), summary_tile.ptr(), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);  // #420
                const Tensor<float, Position::UB> view_125 = tile;  // #421
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #422
                vmul(partial_l.ptr(), view_125.ptr(), mean_l.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)16, (uint8_t)0);  // #422
                const Tensor<float, Position::UB> view_126 = tile[64];  // #423
                vmul(partial_r.ptr(), view_126.ptr(), mean_r.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)16, (uint8_t)0);  // #424
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #425
                vadd(partial_l.ptr(), partial_l.ptr(), partial_r.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #425
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #426
                vcadd(proj_mean.ptr(), partial_l.ptr(), (uint8_t)(64), 1, 1, 8, 0);  // #426
                vmul(squares.ptr(), tile.ptr(), tile.ptr(), (uint8_t)(128), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #427
                const Tensor<float, Position::UB> view_127 = squares;  // #428
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #429
                vmul(partial_l.ptr(), view_127.ptr(), var_l.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)16, (uint8_t)0);  // #429
                const Tensor<float, Position::UB> view_128 = squares[64];  // #430
                vmul(partial_r.ptr(), view_128.ptr(), var_r.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)16, (uint8_t)0);  // #431
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #432
                vadd(partial_l.ptr(), partial_l.ptr(), partial_r.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)8, (uint8_t)8, (uint8_t)8);  // #432
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #433
                vcadd(proj_var.ptr(), partial_l.ptr(), (uint8_t)(64), 1, 1, 8, 0);  // #433
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #434
                vmaxs(proj_var.ptr(), proj_var.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0, false, false);  // #434
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #435
                vadds(proj_var.ptr(), proj_var.ptr(), (float)(1e-06f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #435
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #436
                vsqrt(std.ptr(), proj_var.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #436
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #437
                vmuls(std.ptr(), std.ptr(), (float)(tau), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #437
                const Tensor<float, Position::UB> token_major = token_packets.get(q_step_carry_1);  // #438
                output_free_1.wait();  // #439
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #440
                vadd(result.ptr(), proj_mean.ptr(), std.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #440
                PipeBarrier<PIPE_V>();  // c220: V-V hazard #441
                ResetMask();  // #441
                vbrcb((__ubuf__ uint32_t*)(token_major.ptr()), (__ubuf__ uint32_t*)(result.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(8));  // #441
                output_ready_1.set();  // #442
                output_ready_1.wait();  // #443
                const GMTensor<float> view_129 = threshold[(((b_1 * mul_21) + (start_1 * H)) + h_1)];  // #446
                const int32_t sub_16 = H + -1;  // #447
                ub_to_gm_pad(view_129, token_major, rows_1, 4, 0, sub_16 * 4);  // #3092 #448
                q_free.set();  // #449
                output_free_1.set();  // #450
                q_step_2_state = (int32_t)(q_step_carry_1 + 1);  // #451 #452 #2660
            }
            q_step_3_state = (int32_t)(q_step_2_state);  // #2662 #2663
        }
        input_free.wait();  // #3146
        q_free.wait();  // #3147
        q_free.wait();  // #3148
        output_free_1.wait();  // #3149
        output_free_1.wait();  // #3150
        PipeBarrier<PIPE_ALL>();  // #3159
        WAIT_CUBE<PIPE_S>(0);  // #3153
        ALLVEC_READY<PIPE_MTE3>(1);  // #3154
        ALLVEC_WAIT<PIPE_S>(1);  // #3155
        VEC_READY<PIPE_MTE3>(0);  // #3156
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #3423
    }
    {  // #3527
        VEC_READY<PIPE_MTE2>(0);  // #3430
        VEC_READY<PIPE_MTE2>(0);  // #3430
        const Tensor<float, Position::UB> scores0((uint64_t)(0));  // #3431
        const Tensor<float, Position::UB> scores1((uint64_t)(8192));  // #3432
        const Tensor<uint8_t, Position::UB> cmp0((uint64_t)(16384));  // #3433
        const Tensor<uint8_t, Position::UB> cmp1((uint64_t)(16640));  // #3434
        const Tensor<uint64_t, Position::UB> bits0 = cmp0.as<uint64_t>();  // #3435
        const Tensor<uint64_t, Position::UB> bits1 = cmp1.as<uint64_t>();  // #3436
        const Buff<uint64_t, Position::UB, 2> masks_out((uint64_t)(16896), (uint64_t)(256));  // #3437
        const Buff<uint16_t, Position::UB, 2> indices_out((uint64_t)(17408), (uint64_t)(4096));  // #3438
        DEvent<PIPE_S, PIPE_MTE3, 0, 1, 2> route_out_ready;  // #476
        DEvent<PIPE_MTE3, PIPE_S, 2, 1, 2> route_out_free;  // #477
        const Tensor<int32_t, Position::UB> counts((uint64_t)(25600));  // #3439
        const Tensor<int16_t, Position::UB> dense_ids((uint64_t)(25664));  // #3440
        const Tensor<int16_t, Position::UB> offset_ids((uint64_t)(29760));  // #3441
        const Tensor<uint64_t, Position::UB> exact_bits((uint64_t)(33856));  // #3442
        const Tensor<uint64_t, Position::UB> valid_groups((uint64_t)(34368));  // #3443
        const Tensor<uint64_t, Position::UB> approx_allowed((uint64_t)(42560));  // #3444
        const Tensor<uint16_t, Position::UB> merged_bits((uint64_t)(50752));  // #3445
        const Tensor<uint32_t, Position::UB> gather_offsets((uint64_t)(51008));  // #3446
        const Tensor<uint64_t, Position::UB> local_bits((uint64_t)(52032));  // #3447
        SEvent<PIPE_S, PIPE_V, 0, 0> mask_ready;  // #487
        const Tensor<uint32_t, Position::UB> view_130 = cmp0.as<uint32_t>();  // #489
        vector_dup(view_130.ptr(), (uint32_t)(0U), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #490
        const Tensor<uint32_t, Position::UB> view_131 = cmp1.as<uint32_t>();  // #491
        vector_dup(view_131.ptr(), (uint32_t)(0U), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #492
        for (int32_t lane = 0; lane < 128; lane += 1) {  // #2665
            dense_ids.store(lane, (int16_t)((int16_t)(lane)));  // #493 #495
        }
        for (int32_t lane_1 = 0; lane_1 < 256; lane_1 += 1) {  // #2666
            const int32_t mod_1 = lane_1 & 7;  // #500
            const int32_t source_lane = ((lane_1 / 16) * 8) + mod_1;  // #498 #499 #501
            gather_offsets.store(lane_1, (uint32_t)((uint32_t)(2 * source_lane)));  // #502 #503 #505
        }
        for (int32_t group_1 = 0; group_1 < 32; group_1 += 1) {  // #2667
            local_bits.store(group_1, (uint64_t)(0ULL));  // #511
        }
        const int32_t idiv_161 = NG / 32;  // #5207
        const int32_t idiv_162 = NG % 32;  // #5208
        const bool idiv_163 = idiv_162 != 0;  // #5209
        const bool idiv_164 = NG < 0;  // #5210
        const bool idiv_166 = idiv_164 == false;  // #5212
        const bool idiv_167 = idiv_163 && idiv_166;  // #5213
        const int32_t idiv_168 = (idiv_167) ? (1) : (0);  // #5214
        const int32_t ceil_div_3 = idiv_161 + idiv_168;  // #514
        const int32_t rounded_groups = ceil_div_3 * 32;  // #515
        for (int32_t group_2 = 0; group_2 < rounded_groups; group_2 += 1) {  // #2680
            const bool cmp_5 = group_2 < NG;  // #518
            uint64_t allowed_2_state = 0ULL;  // #2668
            uint64_t valid_2_state = 0ULL;  // #2669
            if (cmp_5) {  // #546
                const int32_t group_start = group_2 * 64;  // #519
                const uint64_t valid_1 = 18446744073709551615ULL >> (64 - Min(64, NT - group_start));  // #520 #521 #522 #523
                const int32_t lo = Max(sink_start - group_start, 0);  // #524 #525
                const int32_t hi = Min(sink_end - group_start, 64);  // #526 #527
                const bool cmp_6 = lo < hi;  // #529
                uint64_t mask_2_state = 0ULL;  // #2670
                if (cmp_6) {  // #541
                    mask_2_state = (18446744073709551615ULL >> (64 - hi)) & ~((1ULL << lo) - 1ULL);  // #531 #532 #534 #536 #537 #538 #2671
                } else {
                    mask_2_state = 0ULL;  // #2672
                }
                const uint64_t mask_2 = (uint64_t)(mask_2_state);  // #2673
                allowed_2_state = valid_1 & ~(mask_2);  // #542 #543 #2674
                valid_2_state = valid_1;  // #2675
            } else {
                allowed_2_state = 0ULL;  // #2676
                valid_2_state = 0ULL;  // #2677
            }
            const uint64_t allowed_2 = (uint64_t)(allowed_2_state);  // #2678
            const uint64_t valid_2 = (uint64_t)(valid_2_state);  // #2679
            valid_groups.store(group_2, (uint64_t)(valid_2));  // #548
            approx_allowed.store(group_2, (uint64_t)(allowed_2));  // #550
        }
        mask_ready.set();  // #553
        mask_ready.wait();  // #554
        const Tensor<int16_t, Position::UB> view_132 = dense_ids[128];  // #555
        const Tensor<int16_t, Position::UB> view_133 = dense_ids;  // #556
        vadds(view_132.ptr(), view_133.ptr(), (int16_t)((int16_t)(128)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #557
        const Tensor<int16_t, Position::UB> view_134 = dense_ids[256];  // #558
        const Tensor<int16_t, Position::UB> view_135 = dense_ids;  // #559
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #560
        vadds(view_134.ptr(), view_135.ptr(), (int16_t)((int16_t)(256)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #560
        const Tensor<int16_t, Position::UB> view_136 = dense_ids[384];  // #561
        const Tensor<int16_t, Position::UB> view_137 = dense_ids;  // #562
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #563
        vadds(view_136.ptr(), view_137.ptr(), (int16_t)((int16_t)(384)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #563
        const Tensor<int16_t, Position::UB> view_138 = dense_ids[512];  // #564
        const Tensor<int16_t, Position::UB> view_139 = dense_ids;  // #565
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #566
        vadds(view_138.ptr(), view_139.ptr(), (int16_t)((int16_t)(512)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #566
        const Tensor<int16_t, Position::UB> view_140 = dense_ids[640];  // #567
        const Tensor<int16_t, Position::UB> view_141 = dense_ids;  // #568
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #569
        vadds(view_140.ptr(), view_141.ptr(), (int16_t)((int16_t)(640)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #569
        const Tensor<int16_t, Position::UB> view_142 = dense_ids[768];  // #570
        const Tensor<int16_t, Position::UB> view_143 = dense_ids;  // #571
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #572
        vadds(view_142.ptr(), view_143.ptr(), (int16_t)((int16_t)(768)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #572
        const Tensor<int16_t, Position::UB> view_144 = dense_ids[896];  // #573
        const Tensor<int16_t, Position::UB> view_145 = dense_ids;  // #574
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #575
        vadds(view_144.ptr(), view_145.ptr(), (int16_t)((int16_t)(896)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #575
        const Tensor<int16_t, Position::UB> view_146 = dense_ids[1024];  // #576
        const Tensor<int16_t, Position::UB> view_147 = dense_ids;  // #577
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #578
        vadds(view_146.ptr(), view_147.ptr(), (int16_t)((int16_t)(1024)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #578
        const Tensor<int16_t, Position::UB> view_148 = dense_ids[1152];  // #579
        const Tensor<int16_t, Position::UB> view_149 = dense_ids;  // #580
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #581
        vadds(view_148.ptr(), view_149.ptr(), (int16_t)((int16_t)(1152)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #581
        const Tensor<int16_t, Position::UB> view_150 = dense_ids[1280];  // #582
        const Tensor<int16_t, Position::UB> view_151 = dense_ids;  // #583
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #584
        vadds(view_150.ptr(), view_151.ptr(), (int16_t)((int16_t)(1280)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #584
        const Tensor<int16_t, Position::UB> view_152 = dense_ids[1408];  // #585
        const Tensor<int16_t, Position::UB> view_153 = dense_ids;  // #586
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #587
        vadds(view_152.ptr(), view_153.ptr(), (int16_t)((int16_t)(1408)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #587
        const Tensor<int16_t, Position::UB> view_154 = dense_ids[1536];  // #588
        const Tensor<int16_t, Position::UB> view_155 = dense_ids;  // #589
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #590
        vadds(view_154.ptr(), view_155.ptr(), (int16_t)((int16_t)(1536)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #590
        const Tensor<int16_t, Position::UB> view_156 = dense_ids[1664];  // #591
        const Tensor<int16_t, Position::UB> view_157 = dense_ids;  // #592
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #593
        vadds(view_156.ptr(), view_157.ptr(), (int16_t)((int16_t)(1664)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #593
        const Tensor<int16_t, Position::UB> view_158 = dense_ids[1792];  // #594
        const Tensor<int16_t, Position::UB> view_159 = dense_ids;  // #595
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #596
        vadds(view_158.ptr(), view_159.ptr(), (int16_t)((int16_t)(1792)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #596
        const Tensor<int16_t, Position::UB> view_160 = dense_ids[1920];  // #597
        const Tensor<int16_t, Position::UB> view_161 = dense_ids;  // #598
        PipeBarrier<PIPE_V>();  // c220: V-V hazard #599
        vadds(view_160.ptr(), view_161.ptr(), (int16_t)((int16_t)(1920)), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #599
        PipeBarrier<PIPE_V>();  // #600
        const int32_t idiv_169 = NT_Q_PAD8 / 16;  // #5215
        const int32_t idiv_170 = NT_Q_PAD8 % 16;  // #5216
        const bool idiv_171 = idiv_170 != 0;  // #5217
        const bool idiv_172 = NT_Q_PAD8 < 0;  // #5218
        const bool idiv_174 = idiv_172 == false;  // #5220
        const bool idiv_175 = idiv_171 && idiv_174;  // #5221
        const int32_t idiv_176 = (idiv_175) ? (1) : (0);  // #5222
        const int32_t q_chunks = idiv_169 + idiv_176;  // #3448
        const int32_t subblock = GetSubBlockIdx();  // #602
        const int32_t group_id = GetCubeIdx();  // #3452
        const int32_t mul_47 = (B * H) * q_chunks;  // #3453 #3454
        const int32_t cube_count = GetCubeNum();  // #3455
        const int32_t cast_5 = (int32_t)(cube_count);  // #3456
        int32_t chunk_step_3_state = 0;  // #3457
        int32_t k_step_5_state = 0;  // #3458
        int32_t out_step_3_state = 0;  // #3459
        for (int32_t task_1 = group_id; task_1 < mul_47; task_1 += cast_5) {  // #3525
            const int32_t chunk_step_carry = (int32_t)(chunk_step_3_state);  // #3460
            const int32_t k_step_carry = (int32_t)(k_step_5_state);  // #3461
            const int32_t out_step_carry = (int32_t)(out_step_3_state);  // #3462
            const int32_t idiv_177 = task_1 / q_chunks;  // #5223
            const int32_t idiv_178 = task_1 % q_chunks;  // #5224
            const bool idiv_179 = idiv_178 != 0;  // #5225
            const bool idiv_180 = task_1 < 0;  // #5226
            const bool idiv_181 = q_chunks < 0;  // #5227
            const bool idiv_182 = idiv_180 != idiv_181;  // #5228
            const bool idiv_183 = idiv_179 && idiv_182;  // #5229
            const int32_t idiv_184 = (idiv_183) ? (1) : (0);  // #5230
            const int32_t bh_2 = idiv_177 - idiv_184;  // #3463
            const int32_t idiv_185 = bh_2 / H;  // #5231
            const int32_t idiv_186 = bh_2 % H;  // #5232
            const bool idiv_187 = idiv_186 != 0;  // #5233
            const bool idiv_188 = bh_2 < 0;  // #5234
            const bool idiv_190 = idiv_188 != false;  // #5236
            const bool idiv_191 = idiv_187 && idiv_190;  // #5237
            const int32_t idiv_192 = (idiv_191) ? (1) : (0);  // #5238
            const int32_t b_2 = idiv_185 - idiv_192;  // #3464
            const int32_t h_2 = ascrip::FloorMod<int32_t>(bh_2, H);  // #3465
            const int32_t tile_base = ascrip::FloorMod<int32_t>(task_1, q_chunks) * 16;  // #3466 #3467
            const int32_t q_base = tile_base * 2;  // #3468
            const int32_t store_base = tile_base + (subblock * 8);  // #619 #620
            const int32_t valid_tiles = Max(0, Min(8, NT_Q - store_base));  // #621 #622 #623
            for (int32_t qi = 0; qi < 8; qi += 1) {  // #2687
                counts.store(qi, (int32_t)(0));  // #646
            }
            int32_t chunk_step_2_state = chunk_step_carry;  // #3471
            int32_t k_step_4_state = k_step_carry;  // #3472
            int32_t out_step_2_state = out_step_carry;  // #3473
            for (int32_t first_group_1 = 0; first_group_1 < NG; first_group_1 += 32) {  // #3520
                const int32_t chunk_step_carry_1 = (int32_t)(chunk_step_2_state);  // #3474
                const int32_t k_step_carry_1 = (int32_t)(k_step_4_state);  // #3475
                const int32_t out_step_carry_1 = (int32_t)(out_step_2_state);  // #3476
                const int32_t groups_1 = Min(32, NG - first_group_1);  // #3477 #3478
                const int32_t start_2 = first_group_1 * 64;  // #3479
                const int32_t end = start_2 + (groups_1 * 64);  // #3480 #3481
                int32_t k_step_3_state = 0;  // #3482
                int32_t k_step_2_state = k_step_carry_1;  // #3483
                for (int32_t key = start_2; key < end; key += 128) {  // #3512
                    const int32_t k_step_carry_2 = (int32_t)(k_step_2_state);  // #3484
                    const int32_t n_keys = Min(128, end - key);  // #3485 #3486
                    const int32_t valid_keys = Min(n_keys, NT - key);  // #3488 #3489
                    if (valid_keys < n_keys) {  // #3490 #3492
                        PipeBarrier<PIPE_MTE2>();  // #3491
                    }
                    k_step_2_state = (int32_t)(k_step_carry_2 + 1);  // #3509 #3510 #3511
                }
                k_step_3_state = (int32_t)(k_step_2_state);  // #3513 #3514
                const int32_t k_step_3 = (int32_t)(k_step_3_state);  // #3515
                WAIT_CUBE<PIPE_S>(0);  // #691
                for (int32_t qi_1 = 0; qi_1 < valid_tiles; qi_1 += 1) {  // #2712
                    const int32_t q_tile_1 = store_base + qi_1;  // #693
                    const int32_t q0 = q_tile_1 * 2;  // #694
                    const int32_t q1 = Min((q0 + 2) - 1, NT - 1);  // #695 #696 #697 #698
                    const int32_t local_q0 = q0 - q_base;  // #699
                    const int32_t local_q1 = q1 - q_base;  // #700
                    const float threshold0 = threshold.load(((b_2 * mul_21) + (q0 * H)) + h_2);  // #702 #703 #704 #705 #706
                    const float threshold1 = threshold.load(((b_2 * mul_21) + (q1 * H)) + h_2);  // #708 #709 #710 #711 #712
                    const int32_t exact_count = counts.load(qi_1);  // #714
                    const int32_t group_id_2 = GetCubeIdx();  // #715
                    const int32_t mod_4 = chunk_step_carry_1 & 1;  // #716
                    const GMTensor<float> view_171 = arena[(((group_id_2 * 131072) + (mod_4 * 65536)) + (local_q0 * 2048))];  // #718 #717
                    ev_v_mte2_valid_d0_1.wait();  // #3228
                    gm_to_ub_pad(scores0, view_171, 1, (groups_1 * 64) * 4, 0, 0);  // #719 #3093 #720
                    ev_mte2_v_ready_d0_1.set();  // #3229
                    ev_mte2_v_ready_d0_1.wait();  // #3230
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #721
                    vmuls(scores0.ptr(), scores0.ptr(), (float)(scale_log2), (uint8_t)(groups_1), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #721
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #722
                    vcmpvs_gt((__ubuf__ uint8_t*)(cmp0.ptr()), scores0.ptr(), (float)(threshold0), (uint8_t)(groups_1), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #722
                    ev_v_mte2_valid_d0_1.set();  // #3231
                    ev_v_mte2_valid_d0_1.wait();  // #3232
                    if (q0 != q1) {  // #723 #732
                        const int32_t group_id_3 = GetCubeIdx();  // #724
                        const int32_t mod_5 = chunk_step_carry_1 & 1;  // #725
                        const GMTensor<float> view_172 = arena[(((group_id_3 * 131072) + (mod_5 * 65536)) + (local_q1 * 2048))];  // #727 #726
                        ev_v_mte2_valid_d1_1.wait();  // #3236
                        gm_to_ub_pad(scores1, view_172, 1, (groups_1 * 64) * 4, 0, 0);  // #728 #3094 #729
                        ev_mte2_v_ready_d1_1.set();  // #3237
                        ev_mte2_v_ready_d1_1.wait();  // #3238
                        vmuls(scores1.ptr(), scores1.ptr(), (float)(scale_log2), (uint8_t)(groups_1), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #730
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #731
                        vcmpvs_gt((__ubuf__ uint8_t*)(cmp1.ptr()), scores1.ptr(), (float)(threshold1), (uint8_t)(groups_1), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #731
                        ev_v_mte2_valid_d1_1.set();  // #3242
                    }
                    ev_mte2_v_ready_d0_1.set();  // #3244
                    ev_mte2_v_ready_d0_1.wait();  // #3245
                    route_out_free.wait();  // #733
                    const int32_t add_20 = out_step_carry_1 + qi_1;  // #734
                    const Tensor<uint64_t, Position::UB> masks = masks_out.get(add_20);  // #735
                    const Tensor<uint16_t, Position::UB> indices = indices_out.get(add_20);  // #737
                    const int32_t idiv_193 = start_2 / 64;  // #5239
                    const int32_t idiv_194 = start_2 % 64;  // #5240
                    const bool idiv_195 = idiv_194 != 0;  // #5241
                    const bool idiv_196 = start_2 < 0;  // #5242
                    const bool idiv_198 = idiv_196 != false;  // #5244
                    const bool idiv_199 = idiv_195 && idiv_198;  // #5245
                    const int32_t idiv_200 = (idiv_199) ? (1) : (0);  // #5246
                    const int32_t first_group_2 = idiv_193 - idiv_200;  // #738
                    const Tensor<uint64_t, Position::UB> valid_3 = valid_groups[first_group_2];  // #741
                    const Tensor<uint64_t, Position::UB> allowed_3 = approx_allowed[first_group_2];  // #744
                    const int32_t local_lo = Max(0, q0 - 1);  // #745 #746
                    const int32_t local_hi = Min(NT, q1 + 2);  // #747 #748
                    const int32_t idiv_201 = local_lo / 64;  // #5247
                    const int32_t idiv_202 = local_lo % 64;  // #5248
                    const bool idiv_203 = idiv_202 != 0;  // #5249
                    const bool idiv_204 = local_lo < 0;  // #5250
                    const bool idiv_206 = idiv_204 != false;  // #5252
                    const bool idiv_207 = idiv_203 && idiv_206;  // #5253
                    const int32_t idiv_208 = (idiv_207) ? (1) : (0);  // #5254
                    const int32_t div_3 = idiv_201 - idiv_208;  // #749
                    const int32_t group_lo = Max(first_group_2, div_3);  // #750
                    const int32_t idiv_209 = local_hi / 64;  // #5255
                    const int32_t idiv_210 = local_hi % 64;  // #5256
                    const bool idiv_211 = idiv_210 != 0;  // #5257
                    const bool idiv_212 = local_hi < 0;  // #5258
                    const bool idiv_214 = idiv_212 == false;  // #5260
                    const bool idiv_215 = idiv_211 && idiv_214;  // #5261
                    const int32_t idiv_216 = (idiv_215) ? (1) : (0);  // #5262
                    const int32_t ceil_div_4 = idiv_209 + idiv_216;  // #752
                    const int32_t group_hi = Min(first_group_2 + groups_1, ceil_div_4);  // #751 #753
                    for (int32_t group_3 = group_lo; group_3 < group_hi; group_3 += 1) {  // #2706
                        const int32_t mul_56 = group_3 * 64;  // #754
                        const int32_t lo_1 = Max(local_lo - mul_56, 0);  // #755 #756
                        const int32_t hi_1 = Min(local_hi - mul_56, 64);  // #757 #758
                        const bool cmp_11 = lo_1 < hi_1;  // #760
                        uint64_t nearby_state = 0ULL;  // #2702
                        if (cmp_11) {  // #772
                            nearby_state = (18446744073709551615ULL >> (64 - hi_1)) & ~((1ULL << lo_1) - 1ULL);  // #762 #763 #765 #767 #768 #769 #2703
                        } else {
                            nearby_state = 0ULL;  // #2704
                        }
                        const uint64_t nearby = (uint64_t)(nearby_state);  // #2705
                        local_bits.store(group_3 - first_group_2, (uint64_t)(nearby));  // #773 #775
                    }
                    mask_ready.set();  // #778
                    mask_ready.wait();  // #779
                    if (q0 != q1) {  // #780 #789
                        const Tensor<uint16_t, Position::UB> view_173 = cmp0.as<uint16_t>();  // #781
                        const Tensor<uint16_t, Position::UB> view_174 = cmp1.as<uint16_t>();  // #782
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #783
                        vor(merged_bits.ptr(), view_173.ptr(), view_174.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #783
                        const Tensor<uint16_t, Position::UB> view_175 = local_bits.as<uint16_t>();  // #784
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #785
                        vor(merged_bits.ptr(), merged_bits.ptr(), view_175.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #785
                    } else {
                        const Tensor<uint16_t, Position::UB> view_176 = cmp0.as<uint16_t>();  // #786
                        const Tensor<uint16_t, Position::UB> view_177 = local_bits.as<uint16_t>();  // #787
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #788
                        vor(merged_bits.ptr(), view_176.ptr(), view_177.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #788
                    }
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #790
                    vnot(merged_bits.ptr(), merged_bits.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #790
                    const Tensor<uint16_t, Position::UB> view_178 = masks_out.get(add_20).as<uint16_t>();  // #791
                    const Tensor<uint16_t, Position::UB> view_179 = approx_allowed.as<uint16_t>()[(first_group_2 * 4)];  // #794
                    ev_mte3_v_valid_2.wait();  // #3258
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #798
                    vand(view_178.ptr(), merged_bits.ptr(), view_179.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)8);  // #798
                    const Tensor<uint16_t, Position::UB> view_180 = masks_out.get(add_20).as<uint16_t>();  // #799
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #800
                    vnot(merged_bits.ptr(), view_180.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #800
                    const Tensor<uint16_t, Position::UB> view_181 = valid_groups.as<uint16_t>()[(first_group_2 * 4)];  // #803
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #807
                    vand(merged_bits.ptr(), merged_bits.ptr(), view_181.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)8);  // #807
                    const Tensor<uint16_t, Position::UB> view_182 = exact_bits.as<uint16_t>();  // #808
                    const int32_t idiv_217 = groups_1 / 16;  // #5263
                    const int32_t idiv_218 = groups_1 % 16;  // #5264
                    const bool idiv_219 = idiv_218 != 0;  // #5265
                    const bool idiv_220 = groups_1 < 0;  // #5266
                    const bool idiv_222 = idiv_220 == false;  // #5268
                    const bool idiv_223 = idiv_219 && idiv_222;  // #5269
                    const int32_t idiv_224 = (idiv_223) ? (1) : (0);  // #5270
                    const int32_t ceil_div_5 = idiv_217 + idiv_224;  // #809
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #810
                    ResetMask();  // #810
                    vgather((__ubuf__ uint16_t*)(view_182.ptr()), gather_offsets.ptr(), (uint32_t)((uint64_t)(merged_bits.ptr()) + (uint64_t)(0)), (uint16_t)8, (uint8_t)(ceil_div_5));  // #810
                    const int32_t idiv_225 = groups_1 / 2;  // #5271
                    const int32_t idiv_226 = groups_1 % 2;  // #5272
                    const bool idiv_227 = idiv_226 != 0;  // #5273
                    const bool idiv_228 = groups_1 < 0;  // #5274
                    const bool idiv_230 = idiv_228 == false;  // #5276
                    const bool idiv_231 = idiv_227 && idiv_230;  // #5277
                    const int32_t idiv_232 = (idiv_231) ? (1) : (0);  // #5278
                    const int32_t gather_repeats = idiv_225 + idiv_232;  // #811
                    const bool cmp_13 = start_2 == 0;  // #812
                    int32_t chunk_count_2_state = 0;  // #2707
                    if (cmp_13) {  // #821
                        const Tensor<uint16_t, Position::UB> view_183 = dense_ids.as<uint16_t>();  // #813
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #814
                        SetMaskNorm();  // #814
                        ResetMask();  // #814
                        vreducev2((__ubuf__ uint16_t*)(indices.ptr()), (__ubuf__ uint16_t*)(view_183.ptr()), (__ubuf__ uint16_t*)(exact_bits.ptr()), (uint8_t)(gather_repeats), 1, 0, 8, 1);  // #814
                        SetFlag<PIPE_V, PIPE_S>(0);  // #814
                        WaitFlag<PIPE_V, PIPE_S>(0);  // #814
                        const int32_t chunk_count = (int32_t)get_rsvd_cnt();  // #814
                        chunk_count_2_state = chunk_count;  // #2708
                    } else {
                        vadds(offset_ids.ptr(), dense_ids.ptr(), (int16_t)((int16_t)(start_2)), (uint8_t)(gather_repeats), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #815 #816
                        const Tensor<uint16_t, Position::UB> view_184 = offset_ids.as<uint16_t>();  // #817
                        PipeBarrier<PIPE_V>();  // c220: V-V hazard #818
                        SetMaskNorm();  // #818
                        ResetMask();  // #818
                        vreducev2((__ubuf__ uint16_t*)(indices.ptr()), (__ubuf__ uint16_t*)(view_184.ptr()), (__ubuf__ uint16_t*)(exact_bits.ptr()), (uint8_t)(gather_repeats), 1, 0, 8, 1);  // #818
                        SetFlag<PIPE_V, PIPE_S>(0);  // #818
                        WaitFlag<PIPE_V, PIPE_S>(0);  // #818
                        const int32_t chunk_count_1 = (int32_t)get_rsvd_cnt();  // #818
                        chunk_count_2_state = chunk_count_1;  // #2709
                    }
                    const int32_t chunk_count_2 = (int32_t)(chunk_count_2_state);  // #2710
                    for (int32_t group_4 = group_lo; group_4 < group_hi; group_4 += 1) {  // #2711
                        local_bits.store(group_4 - first_group_2, (uint64_t)(0ULL));  // #823 #825
                    }
                    route_out_ready.set();  // #828
                    route_out_ready.wait();  // #829
                    const GMTensor<uint64_t> view_185 = group_approx_mask[((((b_2 * mul_27) + (h_2 * mul_26)) + (q_tile_1 * NG)) + first_group_1)];  // #832
                    ev_v_mte3_ready_2.set();  // #3259
                    ev_v_mte3_ready_2.wait();  // #3260
                    ub_to_gm_pad(view_185, masks, 1, groups_1 * 8, 0, 0);  // #3095 #833
                    if (chunk_count_2 > 0) {  // #834 #839
                        const GMTensor<uint16_t> view_186 = flat_exact_idx[((((b_2 * ((H * NT_Q) * index_stride)) + (h_2 * (NT_Q * index_stride))) + (q_tile_1 * index_stride)) + exact_count)];  // #837
                        ub_to_gm_pad(view_186, indices, 1, chunk_count_2 * 2, 0, 0);  // #3096 #838
                    }
                    route_out_free.set();  // #840
                    counts.store(qi_1, (int32_t)(exact_count + chunk_count_2));  // #841 #843
                    ev_v_mte2_valid_d0_1.set();  // #3246
                    ev_mte3_v_valid_2.set();  // #3261
                }
                VEC_READY<PIPE_MTE2>(0);  // #847
                const int32_t out_step_1 = (int32_t)(out_step_carry_1 + valid_tiles);  // #848 #849
                chunk_step_2_state = (int32_t)(chunk_step_carry_1 + 1);  // #3516 #3517 #3518
                k_step_4_state = k_step_3;  // #3519
                out_step_2_state = out_step_1;  // #2715
            }
            const int32_t chunk_step_2 = (int32_t)(chunk_step_2_state);  // #3521
            const int32_t k_step_4 = (int32_t)(k_step_4_state);  // #3522
            const int32_t out_step_2 = (int32_t)(out_step_2_state);  // #2719
            if (store_base < NT_Q_PAD8) {  // #857 #868
                SetFlag<PIPE_S, PIPE_MTE3>(0);  // #858
                WaitFlag<PIPE_S, PIPE_MTE3>(0);  // #859
                const int32_t rows_2 = Min(8, NT_Q_PAD8 - store_base);  // #860 #861
                const GMTensor<int32_t> view_187 = flat_exact_cnt[(((b_2 * mul_31) + (h_2 * NT_Q_PAD8)) + store_base)];  // #864
                ub_to_gm_pad(view_187, counts, 1, rows_2 * 4, 0, 0);  // #3097 #865
                SetFlag<PIPE_MTE3, PIPE_S>(0);  // #866
                WaitFlag<PIPE_MTE3, PIPE_S>(0);  // #867
            }
            chunk_step_3_state = chunk_step_2;  // #3523
            k_step_5_state = k_step_4;  // #3524
            out_step_3_state = out_step_2;  // #2722
        }
        route_out_free.wait();  // #3166
        route_out_free.wait();  // #3167
        PipeBarrier<PIPE_ALL>();  // #3176
        WAIT_CUBE<PIPE_S>(1);  // #3170
        ALLVEC_READY<PIPE_MTE3>(2);  // #3171
        ALLVEC_WAIT<PIPE_S>(2);  // #3172
        VEC_READY<PIPE_MTE3>(1);  // #3173
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #3526
    }
    {  // #5045
        const float scale_natural = scale_log2 * 0.6931471805599453f;  // #3528
        const GMTensor<float> score_pairs = arena;  // #3529
        const GMTensor<bfloat16_t> p_pairs = arena.as<bfloat16_t>()[9437184];  // #3530
        const Buff<float, Position::UB, 3> score_tiles((uint64_t)(0), (uint64_t)(32768));  // #3538
        const Buff<bfloat16_t, Position::UB, 1> probability_tiles((uint64_t)(98304), (uint64_t)(16384));  // #3539
        const Buff<float, Position::UB, 2> accum_pair((uint64_t)(114688), (uint64_t)(32768));  // #3540
        const Tensor<bfloat16_t, Position::UB> ub_out = probability_tiles.slot[0];  // #3541
        const Tensor<float, Position::UB> ub_len_last((uint64_t)(180224));  // #3542
        const Tensor<float, Position::UB> ub_max_s((uint64_t)(180480));  // #3543
        const Tensor<float, Position::UB> ub_bmax_s((uint64_t)(180736));  // #3544
        const Tensor<float, Position::UB> ub_old_max_s((uint64_t)(180992));  // #3545
        const Tensor<float, Position::UB> ub_rmax_s((uint64_t)(181248));  // #3546
        const Tensor<float, Position::UB> ub_sum_s((uint64_t)(181504));  // #3547
        const Tensor<float, Position::UB> ub_bsum_s((uint64_t)(181760));  // #3548
        const Tensor<float, Position::UB> ub_rsum_s((uint64_t)(182016));  // #3549
        const Tensor<float, Position::UB> ub_zero_s((uint64_t)(182272));  // #3550
        const Buff<float, Position::UB, 4> expdiff_buf((uint64_t)(182528), (uint64_t)(256));  // #3551
        const Tensor<float, Position::UB> ub_max((uint64_t)(183552));  // #3552
        const Tensor<float, Position::UB> ub_reduce_pair((uint64_t)(185600));  // #3553
        const Tensor<float, Position::UB> ub_reduce = ub_reduce_pair;  // #3554
        const Tensor<float, Position::UB> ub_expdiff((uint64_t)(189696));  // #3555
        const Tensor<float, Position::UB> ub_rowsum((uint64_t)(191744));  // #3556
        VEC_READY<PIPE_MTE2>(0);  // #3557
        VEC_READY<PIPE_MTE2>(0);  // #3557
        VEC_READY<PIPE_MTE2>(2);  // #3559
        VEC_READY<PIPE_MTE2>(2);  // #3559
        SEvent<PIPE_MTE2, PIPE_V, 0, 2> score_ready_0;  // #906
        SEvent<PIPE_MTE2, PIPE_V, 0, 3> score_ready_1;  // #907
        SEvent<PIPE_MTE2, PIPE_V, 0, 4> score_ready_2;  // #908
        const int32_t last_block = NT - 1;  // #918
        const int32_t tail_lane = last_block & 63;  // #919
        const int32_t tail_tokens = T - (last_block * 64);  // #920 #921
        const uint64_t tail_bit = 1ULL << tail_lane;  // #923
        SetMaskCount();  // #924
        SetVectorMask(64);  // #924
        vector_dup(ub_len_last.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #924
        SetMaskNorm();  // #924
        ResetMask();  // #924
        if (tail_lane > 0) {  // #925 #931
            SetVectorMask((uint64_t)(0), (uint64_t)(tail_bit - 1ULL));  // #927 #928
            PipeBarrier<PIPE_V>();  // #929
            vector_dup(ub_len_last.ptr(), (float)(64.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #930
        }
        SetVectorMask((uint64_t)(0), (uint64_t)(tail_bit));  // #932
        PipeBarrier<PIPE_V>();  // #933
        vector_dup(ub_len_last.ptr(), (float)((float)(tail_tokens)), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #934 #935
        ResetMask();  // #936
        PipeBarrier<PIPE_V>();  // #937
        const int32_t cube_idx = GetCubeIdx();  // #3560
        const int32_t cube_count_1 = GetCubeNum();  // #3561
        const int32_t core_step = (int32_t)(cube_count_1);  // #3562
        const int32_t sb = GetSubBlockIdx();  // #941
        const int32_t sb_row = sb * 64;  // #942
        const int32_t bh_total_1 = B * H;  // #3563
        const int32_t total_tasks = bh_total_1 * NT_Q;  // #3564
        int32_t l0ab_cnt_17_state = 0;  // #3569
        int32_t l0c_cnt_12_state = 0;  // #3570
        int32_t l1k_cnt_10_state = 0;  // #3571
        int32_t l1pv_cnt_9_state = 0;  // #3572
        for (int32_t linear_id = cube_idx; linear_id < total_tasks; linear_id += core_step) {  // #5043
            const int32_t l0ab_cnt_carry = (int32_t)(l0ab_cnt_17_state);  // #3573
            const int32_t l0c_cnt_carry = (int32_t)(l0c_cnt_12_state);  // #3574
            const int32_t l1k_cnt_carry = (int32_t)(l1k_cnt_10_state);  // #3575
            const int32_t l1pv_cnt_carry = (int32_t)(l1pv_cnt_9_state);  // #3576
            const int32_t idiv_233 = linear_id / NT_Q;  // #5279
            const int32_t idiv_234 = linear_id % NT_Q;  // #5280
            const bool idiv_235 = idiv_234 != 0;  // #5281
            const bool idiv_236 = linear_id < 0;  // #5282
            const bool idiv_237 = NT_Q < 0;  // #5283
            const bool idiv_238 = idiv_236 != idiv_237;  // #5284
            const bool idiv_239 = idiv_235 && idiv_238;  // #5285
            const int32_t idiv_240 = (idiv_239) ? (1) : (0);  // #5286
            const int32_t bh_3 = idiv_233 - idiv_240;  // #3577
            const int32_t q_idx = ascrip::FloorMod<int32_t>(linear_id, NT_Q);  // #3578
            const int32_t idiv_241 = bh_3 / H;  // #5287
            const int32_t idiv_242 = bh_3 % H;  // #5288
            const bool idiv_243 = idiv_242 != 0;  // #5289
            const bool idiv_244 = bh_3 < 0;  // #5290
            const bool idiv_246 = idiv_244 != false;  // #5292
            const bool idiv_247 = idiv_243 && idiv_246;  // #5293
            const int32_t idiv_248 = (idiv_247) ? (1) : (0);  // #5294
            const int32_t b_3 = idiv_241 - idiv_248;  // #3579
            const int32_t h_3 = ascrip::FloorMod<int32_t>(bh_3, H);  // #3580
            const int32_t q_start = q_idx * 128;  // #3581
            const int32_t valid_m = Min(128, T - q_start);  // #3582 #3583
            const int32_t local_valid_m = Min(64, Max(valid_m - sb_row, 0));  // #956 #957 #958
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #972
            vector_dup(ub_zero_s.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #972
            vector_dup(ub_max_s.ptr(), (float)(-1e+30f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #973
            vector_dup(ub_sum_s.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #974
            ev_mte3_v_valid_1.wait();  // #3252
            vector_dup(ub_rmax_s.ptr(), (float)(-1e+30f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #975
            vector_dup(ub_rsum_s.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)0, 0);  // #976
            const Tensor<float, Position::UB> slot = accum_pair.slot[0];  // #3585
            ev_v_mte2_valid_d0_1.wait();  // #3233
            vector_dup(slot.ptr(), (float)(0.0f), (uint8_t)(128), (uint16_t)1, 1, (uint8_t)8, 0);  // #978
            const int32_t exact_total = flat_exact_cnt.load(((b_3 * mul_31) + (h_3 * NT_Q_PAD8)) + q_idx);  // #3588 #3589 #3590 #3591 #3592
            const int32_t idiv_249 = NG / 6;  // #5295
            const int32_t idiv_250 = NG % 6;  // #5296
            const bool idiv_251 = idiv_250 != 0;  // #5297
            const bool idiv_252 = NG < 0;  // #5298
            const bool idiv_254 = idiv_252 == false;  // #5300
            const bool idiv_255 = idiv_251 && idiv_254;  // #5301
            const int32_t idiv_256 = (idiv_255) ? (1) : (0);  // #5302
            const int32_t approx_beats_1 = idiv_249 + idiv_256;  // #3593
            const int32_t idiv_257 = exact_total / 6;  // #5303
            const int32_t idiv_258 = exact_total % 6;  // #5304
            const bool idiv_259 = idiv_258 != 0;  // #5305
            const bool idiv_260 = exact_total < 0;  // #5306
            const bool idiv_262 = idiv_260 == false;  // #5308
            const bool idiv_263 = idiv_259 && idiv_262;  // #5309
            const int32_t idiv_264 = (idiv_263) ? (1) : (0);  // #5310
            const int32_t ceil_div_6 = idiv_257 + idiv_264;  // #3594
            const int32_t total_beats = approx_beats_1 + ceil_div_6;  // #3595
            SetFlag<PIPE_V, PIPE_MTE2>(4);  // #990
            SetFlag<PIPE_V, PIPE_MTE2>(5);  // #991
            SetFlag<PIPE_V, PIPE_MTE2>(6);  // #992
            SetFlag<PIPE_MTE3, PIPE_V>(4);  // #993
            WAIT_CUBE<PIPE_S>(1);  // #994
            VEC_READY<PIPE_MTE3>(1);  // #995
            WAIT_CUBE<PIPE_S>(1);  // #996
            VEC_READY<PIPE_MTE3>(1);  // #997
            WAIT_CUBE<PIPE_S>(1);  // #998
            VEC_READY<PIPE_MTE3>(1);  // #999
            const int32_t add_35 = total_beats + 3;  // #3597
            int32_t accum_step_3_state = 0;  // #3598
            int32_t l0ab_cnt_16_state = l0ab_cnt_carry;  // #3599
            int32_t l0c_cnt_11_state = l0c_cnt_carry;  // #3600
            int32_t l1k_cnt_9_state = l1k_cnt_carry;  // #3601
            int32_t l1pv_cnt_8_state = l1pv_cnt_carry;  // #3602
            int32_t ready_lengths_2_state = 0;  // #3603
            ev_v_mte2_valid_d0_1.set();  // #3234
            ev_v_mte2_valid_d0_1.wait();  // #3235
            for (int32_t beat = 0; beat < add_35; beat += 1) {  // #5027
                const int32_t accum_step_carry = (int32_t)(accum_step_3_state);  // #3604
                const int32_t l0ab_cnt_carry_1 = (int32_t)(l0ab_cnt_16_state);  // #3605
                const int32_t l0c_cnt_carry_1 = (int32_t)(l0c_cnt_11_state);  // #3606
                const int32_t l1k_cnt_carry_1 = (int32_t)(l1k_cnt_9_state);  // #3607
                const int32_t l1pv_cnt_carry_1 = (int32_t)(l1pv_cnt_8_state);  // #3608
                const int32_t ready_lengths_carry = (int32_t)(ready_lengths_2_state);  // #3609
                WAIT_CUBE<PIPE_S>(1);  // #1002
                const bool cmp_18 = beat < total_beats;  // #3611
                int32_t b_len_p_5_state = 0;  // #3612
                int32_t l0ab_cnt_8_state = 0;  // #3613
                int32_t l0c_cnt_8_state = 0;  // #3614
                int32_t l1k_cnt_8_state = 0;  // #3615
                if (cmp_18) {  // #4586
                    const bool approx_p = beat < approx_beats_1;  // #3616
                    const int32_t approx_g_p = beat * 6;  // #3617
                    const int32_t e_base_p = Max(0, beat - approx_beats_1) * 6;  // #3626 #3627 #3628
                    const int32_t b_len_p_1 = Min(6, exact_total - e_base_p);  // #3629 #3630
                    int32_t b_len_p_4_state = 0;  // #3631
                    uint64_t mask_0_2_state = 0ULL;  // #3632
                    uint64_t mask_1_2_state = 0ULL;  // #3633
                    uint64_t mask_2_2_state = 0ULL;  // #3634
                    uint64_t mask_3_2_state = 0ULL;  // #3635
                    uint64_t mask_4_2_state = 0ULL;  // #3636
                    uint64_t mask_5_2_state = 0ULL;  // #3637
                    if (approx_p) {  // #3764
                        const bool cmp_19 = approx_g_p < NG;  // #3640
                        uint64_t mask_0_1_state = 0ULL;  // #3641
                        if (cmp_19) {  // #3652
                            mask_0_1_state = group_approx_mask.load((((b_3 * mul_27) + (h_3 * mul_26)) + (q_idx * NG)) + approx_g_p);  // #3643 #3644 #3645 #3646 #3647 #3648 #3649 #3650
                        } else {
                            mask_0_1_state = 0ULL;  // #3651
                        }
                        const uint64_t mask_0_1 = (uint64_t)(mask_0_1_state);  // #3653
                        const int32_t add_40 = approx_g_p + 1;  // #3654
                        const bool cmp_20 = add_40 < NG;  // #3656
                        uint64_t mask_1_1_state = 0ULL;  // #3657
                        if (cmp_20) {  // #3668
                            mask_1_1_state = group_approx_mask.load((((b_3 * mul_27) + (h_3 * mul_26)) + (q_idx * NG)) + add_40);  // #3659 #3660 #3661 #3662 #3663 #3664 #3665 #3666
                        } else {
                            mask_1_1_state = 0ULL;  // #3667
                        }
                        const uint64_t mask_1_1 = (uint64_t)(mask_1_1_state);  // #3669
                        const int32_t add_44 = approx_g_p + 2;  // #3670
                        const bool cmp_21 = add_44 < NG;  // #3672
                        uint64_t mask_2_1_state = 0ULL;  // #3673
                        if (cmp_21) {  // #3684
                            mask_2_1_state = group_approx_mask.load((((b_3 * mul_27) + (h_3 * mul_26)) + (q_idx * NG)) + add_44);  // #3675 #3676 #3677 #3678 #3679 #3680 #3681 #3682
                        } else {
                            mask_2_1_state = 0ULL;  // #3683
                        }
                        const uint64_t mask_2_1 = (uint64_t)(mask_2_1_state);  // #3685
                        const int32_t add_48 = approx_g_p + 3;  // #3686
                        const bool cmp_22 = add_48 < NG;  // #3688
                        uint64_t mask_3_1_state = 0ULL;  // #3689
                        if (cmp_22) {  // #3700
                            mask_3_1_state = group_approx_mask.load((((b_3 * mul_27) + (h_3 * mul_26)) + (q_idx * NG)) + add_48);  // #3691 #3692 #3693 #3694 #3695 #3696 #3697 #3698
                        } else {
                            mask_3_1_state = 0ULL;  // #3699
                        }
                        const uint64_t mask_3_1 = (uint64_t)(mask_3_1_state);  // #3701
                        const int32_t add_52 = approx_g_p + 4;  // #3702
                        const bool cmp_23 = add_52 < NG;  // #3704
                        uint64_t mask_4_1_state = 0ULL;  // #3705
                        if (cmp_23) {  // #3716
                            mask_4_1_state = group_approx_mask.load((((b_3 * mul_27) + (h_3 * mul_26)) + (q_idx * NG)) + add_52);  // #3707 #3708 #3709 #3710 #3711 #3712 #3713 #3714
                        } else {
                            mask_4_1_state = 0ULL;  // #3715
                        }
                        const uint64_t mask_4_1 = (uint64_t)(mask_4_1_state);  // #3717
                        const int32_t add_56 = approx_g_p + 5;  // #3718
                        const bool cmp_24 = add_56 < NG;  // #3720
                        uint64_t mask_5_1_state = 0ULL;  // #3721
                        if (cmp_24) {  // #3732
                            mask_5_1_state = group_approx_mask.load((((b_3 * mul_27) + (h_3 * mul_26)) + (q_idx * NG)) + add_56);  // #3723 #3724 #3725 #3726 #3727 #3728 #3729 #3730
                        } else {
                            mask_5_1_state = 0ULL;  // #3731
                        }
                        const uint64_t mask_5_1 = (uint64_t)(mask_5_1_state);  // #3733
                        const bool cmp_25 = (((((((mask_0_1 | mask_1_1) | mask_2_1) | mask_3_1) | mask_4_1) | mask_5_1) | 0ULL) | 0ULL) != 0ULL;  // #3734 #3735 #3736 #3737 #3738 #3739 #3740 #3742
                        int32_t b_len_p_3_state = 0;  // #3743
                        if (cmp_25) {  // #3748
                            b_len_p_3_state = Min(6, NG - approx_g_p);  // #3744 #3745 #3746
                        } else {
                            b_len_p_3_state = 0;  // #3747
                        }
                        b_len_p_4_state = (int32_t)(b_len_p_3_state);  // #3749 #3750
                        mask_0_2_state = mask_0_1;  // #3751
                        mask_1_2_state = mask_1_1;  // #3752
                        mask_2_2_state = mask_2_1;  // #3753
                        mask_3_2_state = mask_3_1;  // #3754
                        mask_4_2_state = mask_4_1;  // #3755
                        mask_5_2_state = mask_5_1;  // #3756
                    } else {
                        b_len_p_4_state = b_len_p_1;  // #3757
                        mask_0_2_state = 0ULL;  // #3758
                        mask_1_2_state = 0ULL;  // #3759
                        mask_2_2_state = 0ULL;  // #3760
                        mask_3_2_state = 0ULL;  // #3761
                        mask_4_2_state = 0ULL;  // #3762
                        mask_5_2_state = 0ULL;  // #3763
                    }
                    const int32_t b_len_p_4 = (int32_t)(b_len_p_4_state);  // #3765
                    const uint64_t mask_0_2 = (uint64_t)(mask_0_2_state);  // #3766
                    const uint64_t mask_1_2 = (uint64_t)(mask_1_2_state);  // #3767
                    const uint64_t mask_2_2 = (uint64_t)(mask_2_2_state);  // #3768
                    const uint64_t mask_3_2 = (uint64_t)(mask_3_2_state);  // #3769
                    const uint64_t mask_4_2 = (uint64_t)(mask_4_2_state);  // #3770
                    const uint64_t mask_5_2 = (uint64_t)(mask_5_2_state);  // #3771
                    const bool cmp_26 = b_len_p_4 > 0;  // #3772
                    int32_t l0ab_cnt_7_state = 0;  // #3773
                    int32_t l0c_cnt_7_state = 0;  // #3774
                    int32_t l1k_cnt_7_state = 0;  // #3775
                    if (cmp_26) {  // #4574
                        const int32_t slot_b_p = beat & 3;  // #3776
                        const int32_t pair_len = Min(2, b_len_p_4);  // #3778
                        const bool cmp_27 = pair_len > 0;  // #3779
                        int32_t l0ab_cnt_2_state = 0;  // #3780
                        int32_t l0c_cnt_2_state = 0;  // #3781
                        int32_t l1k_cnt_2_state = 0;  // #3782
                        if (cmp_27) {  // #3906
                            if (approx_p) {  // #3886
                                const int32_t first = approx_g_p * 64;  // #3784
                                const int32_t rows_3 = Min(pair_len * 64, NT - first);  // #3786 #3787 #3788
                                if (rows_3 < 128) {  // #3789 #3791
                                    PipeBarrier<PIPE_MTE2>();  // #3790
                                }
                            } else {
                                const int32_t blk0 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + e_base_p));  // #3799 #3800 #3801 #3802 #3803 #3804 #3805 #3806 #3807 #3808 #3809
                                const bool cmp_29 = pair_len == 2;  // #3810
                                int32_t blk1_1_state = 0;  // #3811
                                if (cmp_29) {  // #3827
                                    const int32_t add_66 = e_base_p + 1;  // #3812
                                    blk1_1_state = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_66));  // #3814 #3815 #3816 #3817 #3818 #3819 #3820 #3821 #3822 #3823 #3824 #3825
                                } else {
                                    blk1_1_state = blk0;  // #3826
                                }
                                const int32_t blk1_1 = (int32_t)(blk1_1_state);  // #3828
                                const int32_t start0 = blk0 * 64;  // #3829
                                const int32_t rows0 = Min(64, T - start0);  // #3830 #3831
                                const bool cmp_30 = pair_len == 2;  // #3832
                                int32_t rows1_1_state = 0;  // #3833
                                if (cmp_30) {  // #3839
                                    rows1_1_state = Min(64, T - (blk1_1 * 64));  // #3834 #3835 #3836 #3837
                                } else {
                                    rows1_1_state = 64;  // #3838
                                }
                                const int32_t rows1_1 = (int32_t)(rows1_1_state);  // #3840
                                const bool cmp_31 = pair_len < 2;  // #3841
                                bool choice_1_state = false;  // #3842
                                if (cmp_31) {  // #3852
                                    choice_1_state = true;  // #3843
                                } else {
                                    const bool cmp_32 = rows0 < 64;  // #3844
                                    bool choice_state = false;  // #3845
                                    if (cmp_32) {  // #3849
                                        choice_state = true;  // #3846
                                    } else {
                                        choice_state = rows1_1 < 64;  // #3847 #3848
                                    }
                                    choice_1_state = (bool)(choice_state);  // #3850 #3851
                                }
                                const bool choice_1 = (bool)(choice_1_state);  // #3853
                                if (choice_1) {  // #3855
                                    PipeBarrier<PIPE_MTE2>();  // #3854
                                }
                            }
                            const int32_t l0ab_cnt_1 = (int32_t)(l0ab_cnt_carry_1 + 1);  // #3892 #3893
                            const int32_t l1k_cnt_1 = (int32_t)(l1k_cnt_carry_1 + 1);  // #3896 #3897
                            const int32_t l0c_cnt_1 = (int32_t)(l0c_cnt_carry_1 + 1);  // #3898 #3899
                            l0ab_cnt_2_state = l0ab_cnt_1;  // #3900
                            l0c_cnt_2_state = l0c_cnt_1;  // #3901
                            l1k_cnt_2_state = l1k_cnt_1;  // #3902
                        } else {
                            l0ab_cnt_2_state = l0ab_cnt_carry_1;  // #3903
                            l0c_cnt_2_state = l0c_cnt_carry_1;  // #3904
                            l1k_cnt_2_state = l1k_cnt_carry_1;  // #3905
                        }
                        const int32_t l0ab_cnt_2 = (int32_t)(l0ab_cnt_2_state);  // #3907
                        const int32_t l0c_cnt_2 = (int32_t)(l0c_cnt_2_state);  // #3908
                        const int32_t l1k_cnt_2 = (int32_t)(l1k_cnt_2_state);  // #3909
                        const int32_t pair_len_1 = Min(2, b_len_p_4 - 2);  // #3910 #3911
                        const bool cmp_37 = pair_len_1 > 0;  // #3912
                        int32_t l0ab_cnt_4_state = 0;  // #3913
                        int32_t l0c_cnt_4_state = 0;  // #3914
                        int32_t l1k_cnt_4_state = 0;  // #3915
                        if (cmp_37) {  // #4039
                            if (approx_p) {  // #4019
                                const int32_t first_1 = (approx_g_p + 2) * 64;  // #3916 #3917
                                const int32_t rows_5 = Min(pair_len_1 * 64, NT - first_1);  // #3919 #3920 #3921
                                if (rows_5 < 128) {  // #3922 #3924
                                    PipeBarrier<PIPE_MTE2>();  // #3923
                                }
                            } else {
                                const int32_t add_80 = e_base_p + 2;  // #3930
                                const int32_t blk0_1 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_80));  // #3932 #3933 #3934 #3935 #3936 #3937 #3938 #3939 #3940 #3941 #3942
                                const bool cmp_39 = pair_len_1 == 2;  // #3943
                                int32_t blk1_3_state = 0;  // #3944
                                if (cmp_39) {  // #3960
                                    const int32_t add_84 = add_80 + 1;  // #3945
                                    blk1_3_state = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_84));  // #3947 #3948 #3949 #3950 #3951 #3952 #3953 #3954 #3955 #3956 #3957 #3958
                                } else {
                                    blk1_3_state = blk0_1;  // #3959
                                }
                                const int32_t blk1_3 = (int32_t)(blk1_3_state);  // #3961
                                const int32_t start0_1 = blk0_1 * 64;  // #3962
                                const int32_t rows0_1 = Min(64, T - start0_1);  // #3963 #3964
                                const bool cmp_40 = pair_len_1 == 2;  // #3965
                                int32_t rows1_3_state = 0;  // #3966
                                if (cmp_40) {  // #3972
                                    rows1_3_state = Min(64, T - (blk1_3 * 64));  // #3967 #3968 #3969 #3970
                                } else {
                                    rows1_3_state = 64;  // #3971
                                }
                                const int32_t rows1_3 = (int32_t)(rows1_3_state);  // #3973
                                const bool cmp_41 = pair_len_1 < 2;  // #3974
                                bool choice_4_state = false;  // #3975
                                if (cmp_41) {  // #3985
                                    choice_4_state = true;  // #3976
                                } else {
                                    const bool cmp_42 = rows0_1 < 64;  // #3977
                                    bool choice_3_state = false;  // #3978
                                    if (cmp_42) {  // #3982
                                        choice_3_state = true;  // #3979
                                    } else {
                                        choice_3_state = rows1_3 < 64;  // #3980 #3981
                                    }
                                    choice_4_state = (bool)(choice_3_state);  // #3983 #3984
                                }
                                const bool choice_4 = (bool)(choice_4_state);  // #3986
                                if (choice_4) {  // #3988
                                    PipeBarrier<PIPE_MTE2>();  // #3987
                                }
                            }
                            const int32_t l0ab_cnt_3 = (int32_t)(l0ab_cnt_2 + 1);  // #4025 #4026
                            const int32_t l1k_cnt_3 = (int32_t)(l1k_cnt_2 + 1);  // #4029 #4030
                            const int32_t l0c_cnt_3 = (int32_t)(l0c_cnt_2 + 1);  // #4031 #4032
                            l0ab_cnt_4_state = l0ab_cnt_3;  // #4033
                            l0c_cnt_4_state = l0c_cnt_3;  // #4034
                            l1k_cnt_4_state = l1k_cnt_3;  // #4035
                        } else {
                            l0ab_cnt_4_state = l0ab_cnt_2;  // #4036
                            l0c_cnt_4_state = l0c_cnt_2;  // #4037
                            l1k_cnt_4_state = l1k_cnt_2;  // #4038
                        }
                        const int32_t l0ab_cnt_4 = (int32_t)(l0ab_cnt_4_state);  // #4040
                        const int32_t l0c_cnt_4 = (int32_t)(l0c_cnt_4_state);  // #4041
                        const int32_t l1k_cnt_4 = (int32_t)(l1k_cnt_4_state);  // #4042
                        const int32_t pair_len_2 = Min(2, b_len_p_4 - 4);  // #4043 #4044
                        const bool cmp_47 = pair_len_2 > 0;  // #4045
                        int32_t l0ab_cnt_6_state = 0;  // #4046
                        int32_t l0c_cnt_6_state = 0;  // #4047
                        int32_t l1k_cnt_6_state = 0;  // #4048
                        if (cmp_47) {  // #4172
                            if (approx_p) {  // #4152
                                const int32_t first_2 = (approx_g_p + 4) * 64;  // #4049 #4050
                                const int32_t rows_7 = Min(pair_len_2 * 64, NT - first_2);  // #4052 #4053 #4054
                                if (rows_7 < 128) {  // #4055 #4057
                                    PipeBarrier<PIPE_MTE2>();  // #4056
                                }
                            } else {
                                const int32_t add_98 = e_base_p + 4;  // #4063
                                const int32_t blk0_2 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_98));  // #4065 #4066 #4067 #4068 #4069 #4070 #4071 #4072 #4073 #4074 #4075
                                const bool cmp_49 = pair_len_2 == 2;  // #4076
                                int32_t blk1_5_state = 0;  // #4077
                                if (cmp_49) {  // #4093
                                    const int32_t add_102 = add_98 + 1;  // #4078
                                    blk1_5_state = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_102));  // #4080 #4081 #4082 #4083 #4084 #4085 #4086 #4087 #4088 #4089 #4090 #4091
                                } else {
                                    blk1_5_state = blk0_2;  // #4092
                                }
                                const int32_t blk1_5 = (int32_t)(blk1_5_state);  // #4094
                                const int32_t start0_2 = blk0_2 * 64;  // #4095
                                const int32_t rows0_2 = Min(64, T - start0_2);  // #4096 #4097
                                const bool cmp_50 = pair_len_2 == 2;  // #4098
                                int32_t rows1_5_state = 0;  // #4099
                                if (cmp_50) {  // #4105
                                    rows1_5_state = Min(64, T - (blk1_5 * 64));  // #4100 #4101 #4102 #4103
                                } else {
                                    rows1_5_state = 64;  // #4104
                                }
                                const int32_t rows1_5 = (int32_t)(rows1_5_state);  // #4106
                                const bool cmp_51 = pair_len_2 < 2;  // #4107
                                bool choice_7_state = false;  // #4108
                                if (cmp_51) {  // #4118
                                    choice_7_state = true;  // #4109
                                } else {
                                    const bool cmp_52 = rows0_2 < 64;  // #4110
                                    bool choice_6_state = false;  // #4111
                                    if (cmp_52) {  // #4115
                                        choice_6_state = true;  // #4112
                                    } else {
                                        choice_6_state = rows1_5 < 64;  // #4113 #4114
                                    }
                                    choice_7_state = (bool)(choice_6_state);  // #4116 #4117
                                }
                                const bool choice_7 = (bool)(choice_7_state);  // #4119
                                if (choice_7) {  // #4121
                                    PipeBarrier<PIPE_MTE2>();  // #4120
                                }
                            }
                            const int32_t l0ab_cnt_5 = (int32_t)(l0ab_cnt_4 + 1);  // #4158 #4159
                            const int32_t l1k_cnt_5 = (int32_t)(l1k_cnt_4 + 1);  // #4162 #4163
                            const int32_t l0c_cnt_5 = (int32_t)(l0c_cnt_4 + 1);  // #4164 #4165
                            l0ab_cnt_6_state = l0ab_cnt_5;  // #4166
                            l0c_cnt_6_state = l0c_cnt_5;  // #4167
                            l1k_cnt_6_state = l1k_cnt_5;  // #4168
                        } else {
                            l0ab_cnt_6_state = l0ab_cnt_4;  // #4169
                            l0c_cnt_6_state = l0c_cnt_4;  // #4170
                            l1k_cnt_6_state = l1k_cnt_4;  // #4171
                        }
                        const int32_t l0ab_cnt_6 = (int32_t)(l0ab_cnt_6_state);  // #4173
                        const int32_t l0c_cnt_6 = (int32_t)(l0c_cnt_6_state);  // #4174
                        const int32_t l1k_cnt_6 = (int32_t)(l1k_cnt_6_state);  // #4175
                        WAIT_CUBE<PIPE_S>(0);  // #1520
                        const int32_t pair_len_3 = Min(2, b_len_p_4);  // #4177
                        WaitFlag<PIPE_V, PIPE_MTE2>(4);  // #1523
                        if (pair_len_3 > 0) {  // #4178 #4180
                            const Tensor<float, Position::UB> ub_sc = score_tiles.slot[0];  // #4179
                            const GMTensor<float> view_216 = arena[(((cube_idx * 196608) + (slot_b_p * 49152)) + (sb_row * 128))];  // #1529
                            gm_to_ub_pad(ub_sc, view_216, 64, 512, 0, 0);  // #1530
                        }
                        score_ready_0.set();  // #1532
                        const int32_t pair_len_4 = Min(2, b_len_p_4 - 2);  // #4181 #4182
                        WaitFlag<PIPE_V, PIPE_MTE2>(5);  // #1535
                        if (pair_len_4 > 0) {  // #4183 #4185
                            const int32_t pair_row_v_1 = 128 + sb_row;  // #1537
                            const Tensor<float, Position::UB> ub_sc_1 = score_tiles.slot[1];  // #4184
                            const GMTensor<float> view_217 = arena[(((cube_idx * 196608) + (slot_b_p * 49152)) + (pair_row_v_1 * 128))];  // #1541
                            gm_to_ub_pad(ub_sc_1, view_217, 64, 512, 0, 0);  // #1542
                        }
                        score_ready_1.set();  // #1544
                        const int32_t pair_len_5 = Min(2, b_len_p_4 - 4);  // #4186 #4187
                        WaitFlag<PIPE_V, PIPE_MTE2>(6);  // #1547
                        if (pair_len_5 > 0) {  // #4188 #4190
                            const int32_t pair_row_v_2 = 256 + sb_row;  // #1549
                            const Tensor<float, Position::UB> ub_sc_2 = score_tiles.slot[2];  // #4189
                            const GMTensor<float> view_218 = arena[(((cube_idx * 196608) + (slot_b_p * 49152)) + (pair_row_v_2 * 128))];  // #1553
                            gm_to_ub_pad(ub_sc_2, view_218, 64, 512, 0, 0);  // #1554
                        }
                        score_ready_2.set();  // #1556
                        PipeBarrier<PIPE_V>();  // #1557
                        SetMaskCount();  // #1558
                        SetVectorMask(64);  // #1558
                        vector_dup(ub_bmax_s.ptr(), (float)(-1e+30f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #1558
                        SetMaskNorm();  // #1558
                        ResetMask();  // #1558
                        const int32_t pair_len_6 = Min(2, b_len_p_4);  // #4192
                        score_ready_0.wait();  // #1561
                        if (pair_len_6 > 0) {  // #4193 #4258
                            const Tensor<float, Position::UB> ub_sc_3 = score_tiles.slot[0];  // #4194
                            vmuls(ub_sc_3.ptr(), ub_sc_3.ptr(), (float)(scale_natural), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1564
                            if (approx_p) {  // #4255
                                SetVectorMask((uint64_t)(0), (uint64_t)(~(mask_0_2)));  // #4195 #1566
                                PipeBarrier<PIPE_V>();  // #1567
                                const Tensor<float, Position::UB> view_219 = score_tiles.slot[0];  // #4196
                                vector_dup(view_219.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1569
                                ResetMask();  // #1570
                                SetVectorMask((uint64_t)(0), (uint64_t)(~(mask_1_2)));  // #4197 #1572
                                PipeBarrier<PIPE_V>();  // #1573
                                const Tensor<float, Position::UB> view_220 = score_tiles.slot[0][64];  // #4198
                                vector_dup(view_220.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1575
                                ResetMask();  // #1576
                            } else {
                                const Tensor<float, Position::UB> ub_cols = score_tiles.slot[0];  // #4199
                                if (0 < pair_len_6) {  // #4200 #4226
                                    const int32_t blk_p_1 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + e_base_p));  // #4204 #4205 #4206 #4207 #4208 #4209 #4210 #4211 #4212 #4213 #4214
                                    const int32_t valid_n = Min(64, T - (blk_p_1 * 64));  // #4215 #4216 #4217
                                    if (valid_n < 64) {  // #4218 #4225
                                        const uint64_t low = 1ULL << valid_n;  // #4221
                                        SetVectorMask((uint64_t)(0), (uint64_t)(18446744073709551615ULL ^ (low - 1ULL)));  // #4223 #4224 #1603
                                        PipeBarrier<PIPE_V>();  // #1604
                                        vector_dup(ub_cols.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1605
                                        ResetMask();  // #1606
                                    }
                                } else {
                                    PipeBarrier<PIPE_V>();  // #1608
                                    vector_dup(ub_cols.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1609
                                }
                                const Tensor<float, Position::UB> ub_cols_1 = score_tiles.slot[0][64];  // #4227
                                if (1 < pair_len_6) {  // #4228 #4254
                                    const int32_t blk_p_2 = e_base_p + 1;  // #4230
                                    const int32_t blk_p_3 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + blk_p_2));  // #4232 #4233 #4234 #4235 #4236 #4237 #4238 #4239 #4240 #4241 #4242
                                    const int32_t valid_n_1 = Min(64, T - (blk_p_3 * 64));  // #4243 #4244 #4245
                                    if (valid_n_1 < 64) {  // #4246 #4253
                                        const uint64_t low_1 = 1ULL << valid_n_1;  // #4249
                                        SetVectorMask((uint64_t)(0), (uint64_t)(18446744073709551615ULL ^ (low_1 - 1ULL)));  // #4251 #4252 #1637
                                        PipeBarrier<PIPE_V>();  // #1638
                                        vector_dup(ub_cols_1.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1639
                                        ResetMask();  // #1640
                                    }
                                } else {
                                    PipeBarrier<PIPE_V>();  // #1642
                                    vector_dup(ub_cols_1.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1643
                                }
                            }
                            PipeBarrier<PIPE_V>();  // #1646
                            vcgmax(ub_reduce_pair.ptr(), ub_sc_3.ptr(), (uint8_t)(128), 1, 1, 8);  // #1647
                            PipeBarrier<PIPE_V>();  // #1648
                            const Tensor<float, Position::UB> view_221 = ub_reduce_pair;  // #4256
                            const Tensor<float, Position::UB> view_222 = ub_reduce_pair[8];  // #4257
                            vmax(ub_max.ptr(), view_221.ptr(), view_222.ptr(), (uint8_t)(8), (uint8_t)1, (uint8_t)2, (uint8_t)2, (uint8_t)8, (uint8_t)16, (uint8_t)16);  // #1651
                            PipeBarrier<PIPE_V>();  // #1652
                            vcgmax(ub_max_s.ptr(), ub_max.ptr(), (uint8_t)(8), 1, 1, 8);  // #1653
                            PipeBarrier<PIPE_V>();  // #1654
                            SetMaskCount();  // #1655
                            SetVectorMask(64);  // #1655
                            vmax(ub_bmax_s.ptr(), ub_bmax_s.ptr(), ub_max_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1655
                            SetMaskNorm();  // #1655
                            ResetMask();  // #1655
                        }
                        const int32_t pair_len_7 = Min(2, b_len_p_4 - 2);  // #4259 #4260
                        score_ready_1.wait();  // #1659
                        if (pair_len_7 > 0) {  // #4261 #4326
                            const Tensor<float, Position::UB> ub_sc_4 = score_tiles.slot[1];  // #4262
                            vmuls(ub_sc_4.ptr(), ub_sc_4.ptr(), (float)(scale_natural), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1662
                            if (approx_p) {  // #4323
                                SetVectorMask((uint64_t)(0), (uint64_t)(~(mask_2_2)));  // #4263 #1664
                                PipeBarrier<PIPE_V>();  // #1665
                                const Tensor<float, Position::UB> view_223 = score_tiles.slot[1];  // #4264
                                vector_dup(view_223.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1667
                                ResetMask();  // #1668
                                SetVectorMask((uint64_t)(0), (uint64_t)(~(mask_3_2)));  // #4265 #1670
                                PipeBarrier<PIPE_V>();  // #1671
                                const Tensor<float, Position::UB> view_224 = score_tiles.slot[1][64];  // #4266
                                vector_dup(view_224.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1673
                                ResetMask();  // #1674
                            } else {
                                const Tensor<float, Position::UB> ub_cols_2 = score_tiles.slot[1];  // #4267
                                if (0 < pair_len_7) {  // #4268 #4294
                                    const int32_t add_125 = e_base_p + 2;  // #4269
                                    const int32_t blk_p_5 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_125));  // #4272 #4273 #4274 #4275 #4276 #4277 #4278 #4279 #4280 #4281 #4282
                                    const int32_t valid_n_2 = Min(64, T - (blk_p_5 * 64));  // #4283 #4284 #4285
                                    if (valid_n_2 < 64) {  // #4286 #4293
                                        const uint64_t low_2 = 1ULL << valid_n_2;  // #4289
                                        SetVectorMask((uint64_t)(0), (uint64_t)(18446744073709551615ULL ^ (low_2 - 1ULL)));  // #4291 #4292 #1701
                                        PipeBarrier<PIPE_V>();  // #1702
                                        vector_dup(ub_cols_2.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1703
                                        ResetMask();  // #1704
                                    }
                                } else {
                                    PipeBarrier<PIPE_V>();  // #1706
                                    vector_dup(ub_cols_2.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1707
                                }
                                const Tensor<float, Position::UB> ub_cols_3 = score_tiles.slot[1][64];  // #4295
                                if (1 < pair_len_7) {  // #4296 #4322
                                    const int32_t blk_p_6 = (e_base_p + 2) + 1;  // #4297 #4298
                                    const int32_t blk_p_7 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + blk_p_6));  // #4300 #4301 #4302 #4303 #4304 #4305 #4306 #4307 #4308 #4309 #4310
                                    const int32_t valid_n_3 = Min(64, T - (blk_p_7 * 64));  // #4311 #4312 #4313
                                    if (valid_n_3 < 64) {  // #4314 #4321
                                        const uint64_t low_3 = 1ULL << valid_n_3;  // #4317
                                        SetVectorMask((uint64_t)(0), (uint64_t)(18446744073709551615ULL ^ (low_3 - 1ULL)));  // #4319 #4320 #1735
                                        PipeBarrier<PIPE_V>();  // #1736
                                        vector_dup(ub_cols_3.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1737
                                        ResetMask();  // #1738
                                    }
                                } else {
                                    PipeBarrier<PIPE_V>();  // #1740
                                    vector_dup(ub_cols_3.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1741
                                }
                            }
                            PipeBarrier<PIPE_V>();  // #1744
                            vcgmax(ub_reduce_pair.ptr(), ub_sc_4.ptr(), (uint8_t)(128), 1, 1, 8);  // #1745
                            PipeBarrier<PIPE_V>();  // #1746
                            const Tensor<float, Position::UB> view_225 = ub_reduce_pair;  // #4324
                            const Tensor<float, Position::UB> view_226 = ub_reduce_pair[8];  // #4325
                            vmax(ub_max.ptr(), view_225.ptr(), view_226.ptr(), (uint8_t)(8), (uint8_t)1, (uint8_t)2, (uint8_t)2, (uint8_t)8, (uint8_t)16, (uint8_t)16);  // #1749
                            PipeBarrier<PIPE_V>();  // #1750
                            vcgmax(ub_max_s.ptr(), ub_max.ptr(), (uint8_t)(8), 1, 1, 8);  // #1751
                            PipeBarrier<PIPE_V>();  // #1752
                            SetMaskCount();  // #1753
                            SetVectorMask(64);  // #1753
                            vmax(ub_bmax_s.ptr(), ub_bmax_s.ptr(), ub_max_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1753
                            SetMaskNorm();  // #1753
                            ResetMask();  // #1753
                        }
                        const int32_t pair_len_8 = Min(2, b_len_p_4 - 4);  // #4327 #4328
                        score_ready_2.wait();  // #1757
                        if (pair_len_8 > 0) {  // #4329 #4394
                            const Tensor<float, Position::UB> ub_sc_5 = score_tiles.slot[2];  // #4330
                            vmuls(ub_sc_5.ptr(), ub_sc_5.ptr(), (float)(scale_natural), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);  // #1760
                            if (approx_p) {  // #4391
                                SetVectorMask((uint64_t)(0), (uint64_t)(~(mask_4_2)));  // #4331 #1762
                                PipeBarrier<PIPE_V>();  // #1763
                                const Tensor<float, Position::UB> view_227 = score_tiles.slot[2];  // #4332
                                vector_dup(view_227.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1765
                                ResetMask();  // #1766
                                SetVectorMask((uint64_t)(0), (uint64_t)(~(mask_5_2)));  // #4333 #1768
                                PipeBarrier<PIPE_V>();  // #1769
                                const Tensor<float, Position::UB> view_228 = score_tiles.slot[2][64];  // #4334
                                vector_dup(view_228.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1771
                                ResetMask();  // #1772
                            } else {
                                const Tensor<float, Position::UB> ub_cols_4 = score_tiles.slot[2];  // #4335
                                if (0 < pair_len_8) {  // #4336 #4362
                                    const int32_t add_133 = e_base_p + 4;  // #4337
                                    const int32_t blk_p_9 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_133));  // #4340 #4341 #4342 #4343 #4344 #4345 #4346 #4347 #4348 #4349 #4350
                                    const int32_t valid_n_4 = Min(64, T - (blk_p_9 * 64));  // #4351 #4352 #4353
                                    if (valid_n_4 < 64) {  // #4354 #4361
                                        const uint64_t low_4 = 1ULL << valid_n_4;  // #4357
                                        SetVectorMask((uint64_t)(0), (uint64_t)(18446744073709551615ULL ^ (low_4 - 1ULL)));  // #4359 #4360 #1799
                                        PipeBarrier<PIPE_V>();  // #1800
                                        vector_dup(ub_cols_4.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1801
                                        ResetMask();  // #1802
                                    }
                                } else {
                                    PipeBarrier<PIPE_V>();  // #1804
                                    vector_dup(ub_cols_4.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1805
                                }
                                const Tensor<float, Position::UB> ub_cols_5 = score_tiles.slot[2][64];  // #4363
                                if (1 < pair_len_8) {  // #4364 #4390
                                    const int32_t blk_p_10 = (e_base_p + 4) + 1;  // #4365 #4366
                                    const int32_t blk_p_11 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + blk_p_10));  // #4368 #4369 #4370 #4371 #4372 #4373 #4374 #4375 #4376 #4377 #4378
                                    const int32_t valid_n_5 = Min(64, T - (blk_p_11 * 64));  // #4379 #4380 #4381
                                    if (valid_n_5 < 64) {  // #4382 #4389
                                        const uint64_t low_5 = 1ULL << valid_n_5;  // #4385
                                        SetVectorMask((uint64_t)(0), (uint64_t)(18446744073709551615ULL ^ (low_5 - 1ULL)));  // #4387 #4388 #1833
                                        PipeBarrier<PIPE_V>();  // #1834
                                        vector_dup(ub_cols_5.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1835
                                        ResetMask();  // #1836
                                    }
                                } else {
                                    PipeBarrier<PIPE_V>();  // #1838
                                    vector_dup(ub_cols_5.ptr(), (float)(-1e+30f), (uint8_t)(64), (uint16_t)1, 1, (uint8_t)16, 0);  // #1839
                                }
                            }
                            PipeBarrier<PIPE_V>();  // #1842
                            vcgmax(ub_reduce_pair.ptr(), ub_sc_5.ptr(), (uint8_t)(128), 1, 1, 8);  // #1843
                            PipeBarrier<PIPE_V>();  // #1844
                            const Tensor<float, Position::UB> view_229 = ub_reduce_pair;  // #4392
                            const Tensor<float, Position::UB> view_230 = ub_reduce_pair[8];  // #4393
                            vmax(ub_max.ptr(), view_229.ptr(), view_230.ptr(), (uint8_t)(8), (uint8_t)1, (uint8_t)2, (uint8_t)2, (uint8_t)8, (uint8_t)16, (uint8_t)16);  // #1847
                            PipeBarrier<PIPE_V>();  // #1848
                            vcgmax(ub_max_s.ptr(), ub_max.ptr(), (uint8_t)(8), 1, 1, 8);  // #1849
                            PipeBarrier<PIPE_V>();  // #1850
                            SetMaskCount();  // #1851
                            SetVectorMask(64);  // #1851
                            vmax(ub_bmax_s.ptr(), ub_bmax_s.ptr(), ub_max_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1851
                            SetMaskNorm();  // #1851
                            ResetMask();  // #1851
                        }
                        const Tensor<float, Position::UB> row_diff = expdiff_buf.get(beat);  // #4395
                        SetMaskCount();  // #1854
                        SetVectorMask(64);  // #1854
                        vadd(ub_old_max_s.ptr(), ub_rmax_s.ptr(), ub_zero_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1854
                        SetMaskNorm();  // #1854
                        ResetMask();  // #1854
                        PipeBarrier<PIPE_V>();  // #1855
                        SetMaskCount();  // #1856
                        SetVectorMask(64);  // #1856
                        vmax(ub_rmax_s.ptr(), ub_rmax_s.ptr(), ub_bmax_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1856
                        SetMaskNorm();  // #1856
                        ResetMask();  // #1856
                        PipeBarrier<PIPE_V>();  // #1857
                        SetMaskCount();  // #1858
                        SetVectorMask(64);  // #1858
                        vsub(row_diff.ptr(), ub_old_max_s.ptr(), ub_rmax_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1858
                        SetMaskNorm();  // #1858
                        ResetMask();  // #1858
                        PipeBarrier<PIPE_V>();  // #1859
                        SetMaskCount();  // #1860
                        SetVectorMask(64);  // #1860
                        vexp(row_diff.ptr(), row_diff.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #1860
                        SetMaskNorm();  // #1860
                        ResetMask();  // #1860
                        SetMaskCount();  // #1861
                        SetVectorMask(64);  // #1861
                        vector_dup(ub_bsum_s.ptr(), (float)(0.0f), (uint8_t)(1), (uint16_t)1, 1, (uint8_t)8, 0);  // #1861
                        SetMaskNorm();  // #1861
                        ResetMask();  // #1861
                        ResetMask();  // #1862
                        vbrcb((__ubuf__ uint32_t*)(ub_max.ptr()), (__ubuf__ uint32_t*)(ub_rmax_s.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(8));  // #1862
                        PipeBarrier<PIPE_V>();  // #1863
                        const int32_t pair_len_9 = Min(2, b_len_p_4);  // #4397
                        if (pair_len_9 > 0) {  // #4398 #4452
                            const Tensor<float, Position::UB> ub_sc_6 = score_tiles.slot[0];  // #4399
                            const Tensor<bfloat16_t, Position::UB> ub_prob = probability_tiles.slot[0];  // #4400
                            const Tensor<float, Position::UB> ub_cols_6 = score_tiles.slot[0];  // #4401
                            vsub(ub_cols_6.ptr(), ub_cols_6.ptr(), ub_max.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)16, (uint8_t)16, (uint8_t)1);  // #1871
                            const Tensor<float, Position::UB> ub_cols_7 = score_tiles.slot[0][64];  // #4402
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1873
                            vsub(ub_cols_7.ptr(), ub_cols_7.ptr(), ub_max.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)16, (uint8_t)16, (uint8_t)1);  // #1873
                            PipeBarrier<PIPE_V>();  // #1874
                            vexp(ub_sc_6.ptr(), ub_sc_6.ptr(), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);  // #1875
                            PipeBarrier<PIPE_V>();  // #1876
                            WaitFlag<PIPE_MTE3, PIPE_V>(4);  // #1877
                            vconv_f322bf16a(ub_prob.ptr(), ub_sc_6.ptr(), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #1878
                            SetFlag<PIPE_V, PIPE_MTE3>(4);  // #1879
                            WaitFlag<PIPE_V, PIPE_MTE3>(4);  // #1880
                            const GMTensor<bfloat16_t> view_231 = arena.as<bfloat16_t>()[(9437184 + (((cube_idx * 196608) + (slot_b_p * 49152)) + (sb_row * 128)))];  // #1883
                            ub_to_gm_pad(view_231, ub_prob, 64, 256, 0, 0);  // #1884
                            SetFlag<PIPE_MTE3, PIPE_V>(4);  // #1885
                            vcgadd(ub_reduce_pair.ptr(), ub_sc_6.ptr(), (uint8_t)(128), 1, 1, 8);  // #1886
                            const bool cmp_76 = pair_len_9 == 2;  // #4403
                            bool full_pair_state = false;  // #4404
                            if (cmp_76) {  // #4416
                                const bool not_9 = !(approx_p);  // #4405
                                bool choice_9_state = false;  // #4406
                                if (not_9) {  // #4412
                                    choice_9_state = not_9;  // #4407
                                } else {
                                    choice_9_state = (approx_g_p + 2) < NG;  // #4409 #4410 #4411
                                }
                                full_pair_state = (bool)(choice_9_state);  // #4413 #4414
                            } else {
                                full_pair_state = cmp_76;  // #4415
                            }
                            const bool full_pair = (bool)(full_pair_state);  // #4417
                            if (full_pair) {  // #4451
                                PipeBarrier<PIPE_V>();  // #1898
                                const Tensor<float, Position::UB> view_232 = ub_reduce_pair;  // #4418
                                const Tensor<float, Position::UB> view_233 = ub_reduce_pair[8];  // #4419
                                vadd(ub_rowsum.ptr(), view_232.ptr(), view_233.ptr(), (uint8_t)(8), (uint8_t)1, (uint8_t)2, (uint8_t)2, (uint8_t)8, (uint8_t)16, (uint8_t)16);  // #1901
                                PipeBarrier<PIPE_V>();  // #1902
                                vcgadd(ub_sum_s.ptr(), ub_rowsum.ptr(), (uint8_t)(8), 1, 1, 8);  // #1903
                                if (approx_p) {  // #4420
                                    PipeBarrier<PIPE_V>();  // #1904
                                    SetMaskCount();  // #1905
                                    SetVectorMask(64);  // #1905
                                    vmuls(ub_sum_s.ptr(), ub_sum_s.ptr(), (float)(64.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1905
                                    SetMaskNorm();  // #1905
                                    ResetMask();  // #1905
                                }
                                PipeBarrier<PIPE_V>();  // #1907
                                SetMaskCount();  // #1908
                                SetVectorMask(64);  // #1908
                                vadd(ub_bsum_s.ptr(), ub_bsum_s.ptr(), ub_sum_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1908
                                SetMaskNorm();  // #1908
                                ResetMask();  // #1908
                            } else {
                                if (0 < pair_len_9) {  // #4421 #4435
                                    PipeBarrier<PIPE_V>();  // #1910
                                    bool choice_10_state = false;  // #4422
                                    if (approx_p) {  // #4429
                                        choice_10_state = approx_g_p == (NG - 1);  // #4425 #4426 #4427
                                    } else {
                                        choice_10_state = false;  // #4428
                                    }
                                    const bool choice_10 = (bool)(choice_10_state);  // #4430
                                    if (choice_10) {  // #4434
                                        const Tensor<float, Position::UB> ub_cols_8 = score_tiles.slot[0];  // #4431
                                        vmul(ub_cols_8.ptr(), ub_cols_8.ptr(), ub_len_last.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)16, (uint8_t)16, (uint8_t)0);  // #1919
                                        PipeBarrier<PIPE_V>();  // #1920
                                        vcgadd(ub_reduce.ptr(), ub_cols_8.ptr(), (uint8_t)(64), 1, 1, 16);  // #1921
                                        PipeBarrier<PIPE_V>();  // #1922
                                        vcgadd(ub_sum_s.ptr(), ub_reduce.ptr(), (uint8_t)(8), 1, 1, 8);  // #1923
                                    } else {
                                        const Tensor<float, Position::UB> view_234 = ub_reduce_pair;  // #4432
                                        vcgadd(ub_sum_s.ptr(), view_234.ptr(), (uint8_t)(8), 1, 2, 16);  // #1925
                                        if (approx_p) {  // #4433
                                            PipeBarrier<PIPE_V>();  // #1926
                                            SetMaskCount();  // #1927
                                            SetVectorMask(64);  // #1927
                                            vmuls(ub_sum_s.ptr(), ub_sum_s.ptr(), (float)(64.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1927
                                            SetMaskNorm();  // #1927
                                            ResetMask();  // #1927
                                        }
                                    }
                                    PipeBarrier<PIPE_V>();  // #1930
                                    SetMaskCount();  // #1931
                                    SetVectorMask(64);  // #1931
                                    vadd(ub_bsum_s.ptr(), ub_bsum_s.ptr(), ub_sum_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1931
                                    SetMaskNorm();  // #1931
                                    ResetMask();  // #1931
                                }
                                if (1 < pair_len_9) {  // #4436 #4450
                                    PipeBarrier<PIPE_V>();  // #1934
                                    bool choice_11_state = false;  // #4437
                                    if (approx_p) {  // #4444
                                        choice_11_state = (approx_g_p + 1) == (NG - 1);  // #4439 #4440 #4441 #4442
                                    } else {
                                        choice_11_state = false;  // #4443
                                    }
                                    const bool choice_11 = (bool)(choice_11_state);  // #4445
                                    if (choice_11) {  // #4449
                                        const Tensor<float, Position::UB> ub_cols_9 = score_tiles.slot[0][64];  // #4446
                                        vmul(ub_cols_9.ptr(), ub_cols_9.ptr(), ub_len_last.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)16, (uint8_t)16, (uint8_t)0);  // #1943
                                        PipeBarrier<PIPE_V>();  // #1944
                                        vcgadd(ub_reduce.ptr(), ub_cols_9.ptr(), (uint8_t)(64), 1, 1, 16);  // #1945
                                        PipeBarrier<PIPE_V>();  // #1946
                                        vcgadd(ub_sum_s.ptr(), ub_reduce.ptr(), (uint8_t)(8), 1, 1, 8);  // #1947
                                    } else {
                                        const Tensor<float, Position::UB> view_235 = ub_reduce_pair[8];  // #4447
                                        vcgadd(ub_sum_s.ptr(), view_235.ptr(), (uint8_t)(8), 1, 2, 16);  // #1949
                                        if (approx_p) {  // #4448
                                            PipeBarrier<PIPE_V>();  // #1950
                                            SetMaskCount();  // #1951
                                            SetVectorMask(64);  // #1951
                                            vmuls(ub_sum_s.ptr(), ub_sum_s.ptr(), (float)(64.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #1951
                                            SetMaskNorm();  // #1951
                                            ResetMask();  // #1951
                                        }
                                    }
                                    PipeBarrier<PIPE_V>();  // #1954
                                    SetMaskCount();  // #1955
                                    SetVectorMask(64);  // #1955
                                    vadd(ub_bsum_s.ptr(), ub_bsum_s.ptr(), ub_sum_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #1955
                                    SetMaskNorm();  // #1955
                                    ResetMask();  // #1955
                                }
                            }
                        }
                        SetFlag<PIPE_V, PIPE_MTE2>(4);  // #1959
                        const int32_t pair_len_10 = Min(2, b_len_p_4 - 2);  // #4453 #4454
                        if (pair_len_10 > 0) {  // #4455 #4509
                            const int32_t pair_row_v_4 = 128 + sb_row;  // #1963
                            const Tensor<float, Position::UB> ub_sc_7 = score_tiles.slot[1];  // #4456
                            const Tensor<bfloat16_t, Position::UB> ub_prob_1 = probability_tiles.slot[0];  // #4457
                            const Tensor<float, Position::UB> ub_cols_10 = score_tiles.slot[1];  // #4458
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1967
                            vsub(ub_cols_10.ptr(), ub_cols_10.ptr(), ub_max.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)16, (uint8_t)16, (uint8_t)1);  // #1967
                            const Tensor<float, Position::UB> ub_cols_11 = score_tiles.slot[1][64];  // #4459
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #1969
                            vsub(ub_cols_11.ptr(), ub_cols_11.ptr(), ub_max.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)16, (uint8_t)16, (uint8_t)1);  // #1969
                            PipeBarrier<PIPE_V>();  // #1970
                            vexp(ub_sc_7.ptr(), ub_sc_7.ptr(), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);  // #1971
                            PipeBarrier<PIPE_V>();  // #1972
                            WaitFlag<PIPE_MTE3, PIPE_V>(4);  // #1973
                            vconv_f322bf16a(ub_prob_1.ptr(), ub_sc_7.ptr(), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #1974
                            SetFlag<PIPE_V, PIPE_MTE3>(4);  // #1975
                            WaitFlag<PIPE_V, PIPE_MTE3>(4);  // #1976
                            const GMTensor<bfloat16_t> view_236 = arena.as<bfloat16_t>()[(9437184 + (((cube_idx * 196608) + (slot_b_p * 49152)) + (pair_row_v_4 * 128)))];  // #1979
                            ub_to_gm_pad(view_236, ub_prob_1, 64, 256, 0, 0);  // #1980
                            SetFlag<PIPE_MTE3, PIPE_V>(4);  // #1981
                            vcgadd(ub_reduce_pair.ptr(), ub_sc_7.ptr(), (uint8_t)(128), 1, 1, 8);  // #1982
                            const bool cmp_83 = pair_len_10 == 2;  // #4460
                            bool full_pair_1_state = false;  // #4461
                            if (cmp_83) {  // #4473
                                const bool not_10 = !(approx_p);  // #4462
                                bool choice_12_state = false;  // #4463
                                if (not_10) {  // #4469
                                    choice_12_state = not_10;  // #4464
                                } else {
                                    choice_12_state = ((approx_g_p + 2) + 2) < NG;  // #4465 #4466 #4467 #4468
                                }
                                full_pair_1_state = (bool)(choice_12_state);  // #4470 #4471
                            } else {
                                full_pair_1_state = cmp_83;  // #4472
                            }
                            const bool full_pair_1 = (bool)(full_pair_1_state);  // #4474
                            if (full_pair_1) {  // #4508
                                PipeBarrier<PIPE_V>();  // #1994
                                const Tensor<float, Position::UB> view_237 = ub_reduce_pair;  // #4475
                                const Tensor<float, Position::UB> view_238 = ub_reduce_pair[8];  // #4476
                                vadd(ub_rowsum.ptr(), view_237.ptr(), view_238.ptr(), (uint8_t)(8), (uint8_t)1, (uint8_t)2, (uint8_t)2, (uint8_t)8, (uint8_t)16, (uint8_t)16);  // #1997
                                PipeBarrier<PIPE_V>();  // #1998
                                vcgadd(ub_sum_s.ptr(), ub_rowsum.ptr(), (uint8_t)(8), 1, 1, 8);  // #1999
                                if (approx_p) {  // #4477
                                    PipeBarrier<PIPE_V>();  // #2000
                                    SetMaskCount();  // #2001
                                    SetVectorMask(64);  // #2001
                                    vmuls(ub_sum_s.ptr(), ub_sum_s.ptr(), (float)(64.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #2001
                                    SetMaskNorm();  // #2001
                                    ResetMask();  // #2001
                                }
                                PipeBarrier<PIPE_V>();  // #2003
                                SetMaskCount();  // #2004
                                SetVectorMask(64);  // #2004
                                vadd(ub_bsum_s.ptr(), ub_bsum_s.ptr(), ub_sum_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #2004
                                SetMaskNorm();  // #2004
                                ResetMask();  // #2004
                            } else {
                                if (0 < pair_len_10) {  // #4478 #4492
                                    PipeBarrier<PIPE_V>();  // #2006
                                    bool choice_13_state = false;  // #4479
                                    if (approx_p) {  // #4486
                                        choice_13_state = (approx_g_p + 2) == (NG - 1);  // #4480 #4482 #4483 #4484
                                    } else {
                                        choice_13_state = false;  // #4485
                                    }
                                    const bool choice_13 = (bool)(choice_13_state);  // #4487
                                    if (choice_13) {  // #4491
                                        const Tensor<float, Position::UB> ub_cols_12 = score_tiles.slot[1];  // #4488
                                        vmul(ub_cols_12.ptr(), ub_cols_12.ptr(), ub_len_last.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)16, (uint8_t)16, (uint8_t)0);  // #2015
                                        PipeBarrier<PIPE_V>();  // #2016
                                        vcgadd(ub_reduce.ptr(), ub_cols_12.ptr(), (uint8_t)(64), 1, 1, 16);  // #2017
                                        PipeBarrier<PIPE_V>();  // #2018
                                        vcgadd(ub_sum_s.ptr(), ub_reduce.ptr(), (uint8_t)(8), 1, 1, 8);  // #2019
                                    } else {
                                        const Tensor<float, Position::UB> view_239 = ub_reduce_pair;  // #4489
                                        vcgadd(ub_sum_s.ptr(), view_239.ptr(), (uint8_t)(8), 1, 2, 16);  // #2021
                                        if (approx_p) {  // #4490
                                            PipeBarrier<PIPE_V>();  // #2022
                                            SetMaskCount();  // #2023
                                            SetVectorMask(64);  // #2023
                                            vmuls(ub_sum_s.ptr(), ub_sum_s.ptr(), (float)(64.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #2023
                                            SetMaskNorm();  // #2023
                                            ResetMask();  // #2023
                                        }
                                    }
                                    PipeBarrier<PIPE_V>();  // #2026
                                    SetMaskCount();  // #2027
                                    SetVectorMask(64);  // #2027
                                    vadd(ub_bsum_s.ptr(), ub_bsum_s.ptr(), ub_sum_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #2027
                                    SetMaskNorm();  // #2027
                                    ResetMask();  // #2027
                                }
                                if (1 < pair_len_10) {  // #4493 #4507
                                    PipeBarrier<PIPE_V>();  // #2030
                                    bool choice_14_state = false;  // #4494
                                    if (approx_p) {  // #4501
                                        choice_14_state = ((approx_g_p + 2) + 1) == (NG - 1);  // #4495 #4496 #4497 #4498 #4499
                                    } else {
                                        choice_14_state = false;  // #4500
                                    }
                                    const bool choice_14 = (bool)(choice_14_state);  // #4502
                                    if (choice_14) {  // #4506
                                        const Tensor<float, Position::UB> ub_cols_13 = score_tiles.slot[1][64];  // #4503
                                        vmul(ub_cols_13.ptr(), ub_cols_13.ptr(), ub_len_last.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)16, (uint8_t)16, (uint8_t)0);  // #2039
                                        PipeBarrier<PIPE_V>();  // #2040
                                        vcgadd(ub_reduce.ptr(), ub_cols_13.ptr(), (uint8_t)(64), 1, 1, 16);  // #2041
                                        PipeBarrier<PIPE_V>();  // #2042
                                        vcgadd(ub_sum_s.ptr(), ub_reduce.ptr(), (uint8_t)(8), 1, 1, 8);  // #2043
                                    } else {
                                        const Tensor<float, Position::UB> view_240 = ub_reduce_pair[8];  // #4504
                                        vcgadd(ub_sum_s.ptr(), view_240.ptr(), (uint8_t)(8), 1, 2, 16);  // #2045
                                        if (approx_p) {  // #4505
                                            PipeBarrier<PIPE_V>();  // #2046
                                            SetMaskCount();  // #2047
                                            SetVectorMask(64);  // #2047
                                            vmuls(ub_sum_s.ptr(), ub_sum_s.ptr(), (float)(64.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #2047
                                            SetMaskNorm();  // #2047
                                            ResetMask();  // #2047
                                        }
                                    }
                                    PipeBarrier<PIPE_V>();  // #2050
                                    SetMaskCount();  // #2051
                                    SetVectorMask(64);  // #2051
                                    vadd(ub_bsum_s.ptr(), ub_bsum_s.ptr(), ub_sum_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #2051
                                    SetMaskNorm();  // #2051
                                    ResetMask();  // #2051
                                }
                            }
                        }
                        SetFlag<PIPE_V, PIPE_MTE2>(5);  // #2055
                        const int32_t pair_len_11 = Min(2, b_len_p_4 - 4);  // #4510 #4511
                        if (pair_len_11 > 0) {  // #4512 #4566
                            const int32_t pair_row_v_5 = 256 + sb_row;  // #2059
                            const Tensor<float, Position::UB> ub_sc_8 = score_tiles.slot[2];  // #4513
                            const Tensor<bfloat16_t, Position::UB> ub_prob_2 = probability_tiles.slot[0];  // #4514
                            const Tensor<float, Position::UB> ub_cols_14 = score_tiles.slot[2];  // #4515
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #2063
                            vsub(ub_cols_14.ptr(), ub_cols_14.ptr(), ub_max.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)16, (uint8_t)16, (uint8_t)1);  // #2063
                            const Tensor<float, Position::UB> ub_cols_15 = score_tiles.slot[2][64];  // #4516
                            PipeBarrier<PIPE_V>();  // c220: V-V hazard #2065
                            vsub(ub_cols_15.ptr(), ub_cols_15.ptr(), ub_max.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)16, (uint8_t)16, (uint8_t)1);  // #2065
                            PipeBarrier<PIPE_V>();  // #2066
                            vexp(ub_sc_8.ptr(), ub_sc_8.ptr(), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint8_t)8, (uint8_t)8);  // #2067
                            PipeBarrier<PIPE_V>();  // #2068
                            WaitFlag<PIPE_MTE3, PIPE_V>(4);  // #2069
                            vconv_f322bf16a(ub_prob_2.ptr(), ub_sc_8.ptr(), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #2070
                            SetFlag<PIPE_V, PIPE_MTE3>(4);  // #2071
                            WaitFlag<PIPE_V, PIPE_MTE3>(4);  // #2072
                            const GMTensor<bfloat16_t> view_241 = arena.as<bfloat16_t>()[(9437184 + (((cube_idx * 196608) + (slot_b_p * 49152)) + (pair_row_v_5 * 128)))];  // #2075
                            ub_to_gm_pad(view_241, ub_prob_2, 64, 256, 0, 0);  // #2076
                            SetFlag<PIPE_MTE3, PIPE_V>(4);  // #2077
                            vcgadd(ub_reduce_pair.ptr(), ub_sc_8.ptr(), (uint8_t)(128), 1, 1, 8);  // #2078
                            const bool cmp_90 = pair_len_11 == 2;  // #4517
                            bool full_pair_2_state = false;  // #4518
                            if (cmp_90) {  // #4530
                                const bool not_11 = !(approx_p);  // #4519
                                bool choice_15_state = false;  // #4520
                                if (not_11) {  // #4526
                                    choice_15_state = not_11;  // #4521
                                } else {
                                    choice_15_state = ((approx_g_p + 4) + 2) < NG;  // #4522 #4523 #4524 #4525
                                }
                                full_pair_2_state = (bool)(choice_15_state);  // #4527 #4528
                            } else {
                                full_pair_2_state = cmp_90;  // #4529
                            }
                            const bool full_pair_2 = (bool)(full_pair_2_state);  // #4531
                            if (full_pair_2) {  // #4565
                                PipeBarrier<PIPE_V>();  // #2090
                                const Tensor<float, Position::UB> view_242 = ub_reduce_pair;  // #4532
                                const Tensor<float, Position::UB> view_243 = ub_reduce_pair[8];  // #4533
                                vadd(ub_rowsum.ptr(), view_242.ptr(), view_243.ptr(), (uint8_t)(8), (uint8_t)1, (uint8_t)2, (uint8_t)2, (uint8_t)8, (uint8_t)16, (uint8_t)16);  // #2093
                                PipeBarrier<PIPE_V>();  // #2094
                                vcgadd(ub_sum_s.ptr(), ub_rowsum.ptr(), (uint8_t)(8), 1, 1, 8);  // #2095
                                if (approx_p) {  // #4534
                                    PipeBarrier<PIPE_V>();  // #2096
                                    SetMaskCount();  // #2097
                                    SetVectorMask(64);  // #2097
                                    vmuls(ub_sum_s.ptr(), ub_sum_s.ptr(), (float)(64.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #2097
                                    SetMaskNorm();  // #2097
                                    ResetMask();  // #2097
                                }
                                PipeBarrier<PIPE_V>();  // #2099
                                SetMaskCount();  // #2100
                                SetVectorMask(64);  // #2100
                                vadd(ub_bsum_s.ptr(), ub_bsum_s.ptr(), ub_sum_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #2100
                                SetMaskNorm();  // #2100
                                ResetMask();  // #2100
                            } else {
                                if (0 < pair_len_11) {  // #4535 #4549
                                    PipeBarrier<PIPE_V>();  // #2102
                                    bool choice_16_state = false;  // #4536
                                    if (approx_p) {  // #4543
                                        choice_16_state = (approx_g_p + 4) == (NG - 1);  // #4537 #4539 #4540 #4541
                                    } else {
                                        choice_16_state = false;  // #4542
                                    }
                                    const bool choice_16 = (bool)(choice_16_state);  // #4544
                                    if (choice_16) {  // #4548
                                        const Tensor<float, Position::UB> ub_cols_16 = score_tiles.slot[2];  // #4545
                                        vmul(ub_cols_16.ptr(), ub_cols_16.ptr(), ub_len_last.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)16, (uint8_t)16, (uint8_t)0);  // #2111
                                        PipeBarrier<PIPE_V>();  // #2112
                                        vcgadd(ub_reduce.ptr(), ub_cols_16.ptr(), (uint8_t)(64), 1, 1, 16);  // #2113
                                        PipeBarrier<PIPE_V>();  // #2114
                                        vcgadd(ub_sum_s.ptr(), ub_reduce.ptr(), (uint8_t)(8), 1, 1, 8);  // #2115
                                    } else {
                                        const Tensor<float, Position::UB> view_244 = ub_reduce_pair;  // #4546
                                        vcgadd(ub_sum_s.ptr(), view_244.ptr(), (uint8_t)(8), 1, 2, 16);  // #2117
                                        if (approx_p) {  // #4547
                                            PipeBarrier<PIPE_V>();  // #2118
                                            SetMaskCount();  // #2119
                                            SetVectorMask(64);  // #2119
                                            vmuls(ub_sum_s.ptr(), ub_sum_s.ptr(), (float)(64.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #2119
                                            SetMaskNorm();  // #2119
                                            ResetMask();  // #2119
                                        }
                                    }
                                    PipeBarrier<PIPE_V>();  // #2122
                                    SetMaskCount();  // #2123
                                    SetVectorMask(64);  // #2123
                                    vadd(ub_bsum_s.ptr(), ub_bsum_s.ptr(), ub_sum_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #2123
                                    SetMaskNorm();  // #2123
                                    ResetMask();  // #2123
                                }
                                if (1 < pair_len_11) {  // #4550 #4564
                                    PipeBarrier<PIPE_V>();  // #2126
                                    bool choice_17_state = false;  // #4551
                                    if (approx_p) {  // #4558
                                        choice_17_state = ((approx_g_p + 4) + 1) == (NG - 1);  // #4552 #4553 #4554 #4555 #4556
                                    } else {
                                        choice_17_state = false;  // #4557
                                    }
                                    const bool choice_17 = (bool)(choice_17_state);  // #4559
                                    if (choice_17) {  // #4563
                                        const Tensor<float, Position::UB> ub_cols_17 = score_tiles.slot[2][64];  // #4560
                                        vmul(ub_cols_17.ptr(), ub_cols_17.ptr(), ub_len_last.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)16, (uint8_t)16, (uint8_t)0);  // #2135
                                        PipeBarrier<PIPE_V>();  // #2136
                                        vcgadd(ub_reduce.ptr(), ub_cols_17.ptr(), (uint8_t)(64), 1, 1, 16);  // #2137
                                        PipeBarrier<PIPE_V>();  // #2138
                                        vcgadd(ub_sum_s.ptr(), ub_reduce.ptr(), (uint8_t)(8), 1, 1, 8);  // #2139
                                    } else {
                                        const Tensor<float, Position::UB> view_245 = ub_reduce_pair[8];  // #4561
                                        vcgadd(ub_sum_s.ptr(), view_245.ptr(), (uint8_t)(8), 1, 2, 16);  // #2141
                                        if (approx_p) {  // #4562
                                            PipeBarrier<PIPE_V>();  // #2142
                                            SetMaskCount();  // #2143
                                            SetVectorMask(64);  // #2143
                                            vmuls(ub_sum_s.ptr(), ub_sum_s.ptr(), (float)(64.0f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #2143
                                            SetMaskNorm();  // #2143
                                            ResetMask();  // #2143
                                        }
                                    }
                                    PipeBarrier<PIPE_V>();  // #2146
                                    SetMaskCount();  // #2147
                                    SetVectorMask(64);  // #2147
                                    vadd(ub_bsum_s.ptr(), ub_bsum_s.ptr(), ub_sum_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #2147
                                    SetMaskNorm();  // #2147
                                    ResetMask();  // #2147
                                }
                            }
                        }
                        SetFlag<PIPE_V, PIPE_MTE2>(6);  // #2151
                        const Tensor<float, Position::UB> row_diff_1 = expdiff_buf.get(beat);  // #4567
                        SetMaskCount();  // #2153
                        SetVectorMask(64);  // #2153
                        vmul(ub_rsum_s.ptr(), ub_rsum_s.ptr(), row_diff_1.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #2153
                        SetMaskNorm();  // #2153
                        ResetMask();  // #2153
                        PipeBarrier<PIPE_V>();  // #2154
                        SetMaskCount();  // #2155
                        SetVectorMask(64);  // #2155
                        vadd(ub_rsum_s.ptr(), ub_rsum_s.ptr(), ub_bsum_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #2155
                        SetMaskNorm();  // #2155
                        ResetMask();  // #2155
                        l0ab_cnt_7_state = l0ab_cnt_6;  // #4568
                        l0c_cnt_7_state = l0c_cnt_6;  // #4569
                        l1k_cnt_7_state = l1k_cnt_6;  // #4570
                    } else {
                        l0ab_cnt_7_state = l0ab_cnt_carry_1;  // #4571
                        l0c_cnt_7_state = l0c_cnt_carry_1;  // #4572
                        l1k_cnt_7_state = l1k_cnt_carry_1;  // #4573
                    }
                    const int32_t l0ab_cnt_7 = (int32_t)(l0ab_cnt_7_state);  // #4575
                    const int32_t l0c_cnt_7 = (int32_t)(l0c_cnt_7_state);  // #4576
                    const int32_t l1k_cnt_7 = (int32_t)(l1k_cnt_7_state);  // #4577
                    b_len_p_5_state = b_len_p_4;  // #4578
                    l0ab_cnt_8_state = l0ab_cnt_7;  // #4579
                    l0c_cnt_8_state = l0c_cnt_7;  // #4580
                    l1k_cnt_8_state = l1k_cnt_7;  // #4581
                } else {
                    b_len_p_5_state = 0;  // #4582
                    l0ab_cnt_8_state = l0ab_cnt_carry_1;  // #4583
                    l0c_cnt_8_state = l0c_cnt_carry_1;  // #4584
                    l1k_cnt_8_state = l1k_cnt_carry_1;  // #4585
                }
                const int32_t b_len_p_5 = (int32_t)(b_len_p_5_state);  // #4587
                const int32_t l0ab_cnt_8 = (int32_t)(l0ab_cnt_8_state);  // #4588
                const int32_t l0c_cnt_8 = (int32_t)(l0c_cnt_8_state);  // #4589
                const int32_t l1k_cnt_8 = (int32_t)(l1k_cnt_8_state);  // #4590
                VEC_READY<PIPE_MTE3>(1);  // #2162
                const int32_t ready_lengths_1 = ((ready_lengths_carry & 4095) << 4) | b_len_p_5;  // #4591 #4592 #4593
                const int32_t b_len_c = ready_lengths_1 >> 12;  // #4594
                const bool cmp_96 = b_len_c > 0;  // #4595
                int32_t accum_step_2_state = 0;  // #4596
                int32_t l0ab_cnt_15_state = 0;  // #4597
                int32_t l0c_cnt_10_state = 0;  // #4598
                int32_t l1pv_cnt_7_state = 0;  // #4599
                if (cmp_96) {  // #5016
                    const int32_t consumed = beat + -3;  // #4600
                    const int32_t slot_22 = consumed & 3;  // #4601
                    const bool approx_c = consumed < approx_beats_1;  // #4602
                    const int32_t approx_g_c = consumed * 6;  // #4603
                    const int32_t e_base_c = Max(0, consumed - approx_beats_1) * 6;  // #4604 #4605 #4606
                    const int32_t pair_len_12 = Min(2, b_len_c);  // #4608
                    const bool cmp_97 = pair_len_12 > 0;  // #4609
                    int32_t l0ab_cnt_10_state = 0;  // #4610
                    int32_t l1pv_cnt_2_state = 0;  // #4611
                    if (cmp_97) {  // #4733
                        if (approx_c) {  // #4717
                            const int32_t first_3 = approx_g_c * 64;  // #4615
                            const int32_t rows_9 = Min(pair_len_12 * 64, NT - first_3);  // #4617 #4618 #4619
                            if (rows_9 < 128) {  // #4620 #4622
                                PipeBarrier<PIPE_MTE2>();  // #4621
                            }
                        } else {
                            const int32_t blk0_3 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + e_base_c));  // #4630 #4631 #4632 #4633 #4634 #4635 #4636 #4637 #4638 #4639 #4640
                            const bool cmp_99 = pair_len_12 == 2;  // #4641
                            int32_t blk1_7_state = 0;  // #4642
                            if (cmp_99) {  // #4658
                                const int32_t add_168 = e_base_c + 1;  // #4643
                                blk1_7_state = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_168));  // #4645 #4646 #4647 #4648 #4649 #4650 #4651 #4652 #4653 #4654 #4655 #4656
                            } else {
                                blk1_7_state = blk0_3;  // #4657
                            }
                            const int32_t blk1_7 = (int32_t)(blk1_7_state);  // #4659
                            const int32_t start0_3 = blk0_3 * 64;  // #4660
                            const int32_t rows0_3 = Min(64, T - start0_3);  // #4661 #4662
                            const bool cmp_100 = pair_len_12 == 2;  // #4663
                            int32_t rows1_7_state = 0;  // #4664
                            if (cmp_100) {  // #4670
                                rows1_7_state = Min(64, T - (blk1_7 * 64));  // #4665 #4666 #4667 #4668
                            } else {
                                rows1_7_state = 64;  // #4669
                            }
                            const int32_t rows1_7 = (int32_t)(rows1_7_state);  // #4671
                            const bool cmp_101 = pair_len_12 < 2;  // #4672
                            bool choice_19_state = false;  // #4673
                            if (cmp_101) {  // #4683
                                choice_19_state = true;  // #4674
                            } else {
                                const bool cmp_102 = rows0_3 < 64;  // #4675
                                bool choice_18_state = false;  // #4676
                                if (cmp_102) {  // #4680
                                    choice_18_state = true;  // #4677
                                } else {
                                    choice_18_state = rows1_7 < 64;  // #4678 #4679
                                }
                                choice_19_state = (bool)(choice_18_state);  // #4681 #4682
                            }
                            const bool choice_19 = (bool)(choice_19_state);  // #4684
                            if (choice_19) {  // #4686
                                PipeBarrier<PIPE_MTE2>();  // #4685
                            }
                        }
                        const int32_t l0ab_cnt_9 = (int32_t)(l0ab_cnt_8 + 1);  // #4725 #4726
                        const int32_t l1pv_cnt_1 = (int32_t)(l1pv_cnt_carry_1 + 1);  // #4727 #4728
                        l0ab_cnt_10_state = l0ab_cnt_9;  // #4729
                        l1pv_cnt_2_state = l1pv_cnt_1;  // #4730
                    } else {
                        l0ab_cnt_10_state = l0ab_cnt_8;  // #4731
                        l1pv_cnt_2_state = l1pv_cnt_carry_1;  // #4732
                    }
                    const int32_t l0ab_cnt_10 = (int32_t)(l0ab_cnt_10_state);  // #4734
                    const int32_t l1pv_cnt_2 = (int32_t)(l1pv_cnt_2_state);  // #4735
                    const int32_t pair_len_13 = Min(2, b_len_c - 2);  // #4736 #4737
                    const bool cmp_107 = pair_len_13 > 0;  // #4738
                    int32_t l0ab_cnt_12_state = 0;  // #4739
                    int32_t l1pv_cnt_4_state = 0;  // #4740
                    if (cmp_107) {  // #4862
                        if (approx_c) {  // #4846
                            const int32_t first_4 = (approx_g_c + 2) * 64;  // #4743 #4744
                            const int32_t rows_11 = Min(pair_len_13 * 64, NT - first_4);  // #4746 #4747 #4748
                            if (rows_11 < 128) {  // #4749 #4751
                                PipeBarrier<PIPE_MTE2>();  // #4750
                            }
                        } else {
                            const int32_t add_181 = e_base_c + 2;  // #4757
                            const int32_t blk0_4 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_181));  // #4759 #4760 #4761 #4762 #4763 #4764 #4765 #4766 #4767 #4768 #4769
                            const bool cmp_109 = pair_len_13 == 2;  // #4770
                            int32_t blk1_9_state = 0;  // #4771
                            if (cmp_109) {  // #4787
                                const int32_t add_185 = add_181 + 1;  // #4772
                                blk1_9_state = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_185));  // #4774 #4775 #4776 #4777 #4778 #4779 #4780 #4781 #4782 #4783 #4784 #4785
                            } else {
                                blk1_9_state = blk0_4;  // #4786
                            }
                            const int32_t blk1_9 = (int32_t)(blk1_9_state);  // #4788
                            const int32_t start0_4 = blk0_4 * 64;  // #4789
                            const int32_t rows0_4 = Min(64, T - start0_4);  // #4790 #4791
                            const bool cmp_110 = pair_len_13 == 2;  // #4792
                            int32_t rows1_9_state = 0;  // #4793
                            if (cmp_110) {  // #4799
                                rows1_9_state = Min(64, T - (blk1_9 * 64));  // #4794 #4795 #4796 #4797
                            } else {
                                rows1_9_state = 64;  // #4798
                            }
                            const int32_t rows1_9 = (int32_t)(rows1_9_state);  // #4800
                            const bool cmp_111 = pair_len_13 < 2;  // #4801
                            bool choice_22_state = false;  // #4802
                            if (cmp_111) {  // #4812
                                choice_22_state = true;  // #4803
                            } else {
                                const bool cmp_112 = rows0_4 < 64;  // #4804
                                bool choice_21_state = false;  // #4805
                                if (cmp_112) {  // #4809
                                    choice_21_state = true;  // #4806
                                } else {
                                    choice_21_state = rows1_9 < 64;  // #4807 #4808
                                }
                                choice_22_state = (bool)(choice_21_state);  // #4810 #4811
                            }
                            const bool choice_22 = (bool)(choice_22_state);  // #4813
                            if (choice_22) {  // #4815
                                PipeBarrier<PIPE_MTE2>();  // #4814
                            }
                        }
                        const int32_t l0ab_cnt_11 = (int32_t)(l0ab_cnt_10 + 1);  // #4854 #4855
                        const int32_t l1pv_cnt_3 = (int32_t)(l1pv_cnt_2 + 1);  // #4856 #4857
                        l0ab_cnt_12_state = l0ab_cnt_11;  // #4858
                        l1pv_cnt_4_state = l1pv_cnt_3;  // #4859
                    } else {
                        l0ab_cnt_12_state = l0ab_cnt_10;  // #4860
                        l1pv_cnt_4_state = l1pv_cnt_2;  // #4861
                    }
                    const int32_t l0ab_cnt_12 = (int32_t)(l0ab_cnt_12_state);  // #4863
                    const int32_t l1pv_cnt_4 = (int32_t)(l1pv_cnt_4_state);  // #4864
                    const int32_t pair_len_14 = Min(2, b_len_c - 4);  // #4865 #4866
                    const bool cmp_117 = pair_len_14 > 0;  // #4867
                    int32_t l0ab_cnt_14_state = 0;  // #4868
                    int32_t l1pv_cnt_6_state = 0;  // #4869
                    if (cmp_117) {  // #4991
                        if (approx_c) {  // #4975
                            const int32_t first_5 = (approx_g_c + 4) * 64;  // #4872 #4873
                            const int32_t rows_13 = Min(pair_len_14 * 64, NT - first_5);  // #4875 #4876 #4877
                            if (rows_13 < 128) {  // #4878 #4880
                                PipeBarrier<PIPE_MTE2>();  // #4879
                            }
                        } else {
                            const int32_t add_198 = e_base_c + 4;  // #4886
                            const int32_t blk0_5 = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_198));  // #4888 #4889 #4890 #4891 #4892 #4893 #4894 #4895 #4896 #4897 #4898
                            const bool cmp_119 = pair_len_14 == 2;  // #4899
                            int32_t blk1_11_state = 0;  // #4900
                            if (cmp_119) {  // #4916
                                const int32_t add_202 = add_198 + 1;  // #4901
                                blk1_11_state = (int32_t)(flat_exact_idx.load((((b_3 * ((H * NT_Q) * index_stride)) + (h_3 * (NT_Q * index_stride))) + (q_idx * index_stride)) + add_202));  // #4903 #4904 #4905 #4906 #4907 #4908 #4909 #4910 #4911 #4912 #4913 #4914
                            } else {
                                blk1_11_state = blk0_5;  // #4915
                            }
                            const int32_t blk1_11 = (int32_t)(blk1_11_state);  // #4917
                            const int32_t start0_5 = blk0_5 * 64;  // #4918
                            const int32_t rows0_5 = Min(64, T - start0_5);  // #4919 #4920
                            const bool cmp_120 = pair_len_14 == 2;  // #4921
                            int32_t rows1_11_state = 0;  // #4922
                            if (cmp_120) {  // #4928
                                rows1_11_state = Min(64, T - (blk1_11 * 64));  // #4923 #4924 #4925 #4926
                            } else {
                                rows1_11_state = 64;  // #4927
                            }
                            const int32_t rows1_11 = (int32_t)(rows1_11_state);  // #4929
                            const bool cmp_121 = pair_len_14 < 2;  // #4930
                            bool choice_25_state = false;  // #4931
                            if (cmp_121) {  // #4941
                                choice_25_state = true;  // #4932
                            } else {
                                const bool cmp_122 = rows0_5 < 64;  // #4933
                                bool choice_24_state = false;  // #4934
                                if (cmp_122) {  // #4938
                                    choice_24_state = true;  // #4935
                                } else {
                                    choice_24_state = rows1_11 < 64;  // #4936 #4937
                                }
                                choice_25_state = (bool)(choice_24_state);  // #4939 #4940
                            }
                            const bool choice_25 = (bool)(choice_25_state);  // #4942
                            if (choice_25) {  // #4944
                                PipeBarrier<PIPE_MTE2>();  // #4943
                            }
                        }
                        const int32_t l0ab_cnt_13 = (int32_t)(l0ab_cnt_12 + 1);  // #4983 #4984
                        const int32_t l1pv_cnt_5 = (int32_t)(l1pv_cnt_4 + 1);  // #4985 #4986
                        l0ab_cnt_14_state = l0ab_cnt_13;  // #4987
                        l1pv_cnt_6_state = l1pv_cnt_5;  // #4988
                    } else {
                        l0ab_cnt_14_state = l0ab_cnt_12;  // #4989
                        l1pv_cnt_6_state = l1pv_cnt_4;  // #4990
                    }
                    const int32_t l0ab_cnt_14 = (int32_t)(l0ab_cnt_14_state);  // #4992
                    const int32_t l1pv_cnt_6 = (int32_t)(l1pv_cnt_6_state);  // #4993
                    WAIT_CUBE<PIPE_S>(2);  // #2570
                    const Tensor<float, Position::UB> next_accum = accum_pair.get((accum_step_carry + 1));  // #4996 #4997
                    const GMTensor<float> view_274 = arena[(7077888 + (((cube_idx * 65536) + (slot_22 * 16384)) + (sb_row * 128)))];  // #2575
                    ev_v_mte2_valid_d1_1.wait();  // #3239
                    gm_to_ub_pad(next_accum, view_274, 64, 512, 0, 0);  // #2576
                    const Tensor<float, Position::UB> slot_54 = expdiff_buf.get(consumed);  // #4998
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #2578
                    ResetMask();  // #2578
                    vbrcb((__ubuf__ uint32_t*)(ub_expdiff.ptr()), (__ubuf__ uint32_t*)(slot_54.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(8));  // #2578
                    const Tensor<float, Position::UB> previous_accum = accum_pair.get(accum_step_carry);  // #4999
                    const Tensor<float, Position::UB> view_275 = accum_pair.get((accum_step_carry + 1));  // #5000
                    const Tensor<float, Position::UB> view_276 = accum_pair.get(accum_step_carry);  // #5001
                    ev_mte2_v_ready_d1_1.set();  // #3240
                    ev_mte2_v_ready_d1_1.wait();  // #3241
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #2582
                    vmla(view_275.ptr(), view_276.ptr(), ub_expdiff.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)16, (uint8_t)16, (uint8_t)1);  // #2582
                    const Tensor<float, Position::UB> view_277 = accum_pair.get((accum_step_carry + 1))[64];  // #5002
                    const Tensor<float, Position::UB> view_278 = accum_pair.get(accum_step_carry)[64];  // #5003
                    PipeBarrier<PIPE_V>();  // c220: V-V hazard #2585
                    vmla(view_277.ptr(), view_278.ptr(), ub_expdiff.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)16, (uint8_t)16, (uint8_t)1);  // #2585
                    const int32_t accum_step_1 = (int32_t)(accum_step_carry + 1);  // #5004 #5005
                    const int32_t l0c_cnt_9 = (int32_t)(l0c_cnt_8 + 1);  // #5006 #5007
                    accum_step_2_state = accum_step_1;  // #5008
                    l0ab_cnt_15_state = l0ab_cnt_14;  // #5009
                    l0c_cnt_10_state = l0c_cnt_9;  // #5010
                    l1pv_cnt_7_state = l1pv_cnt_6;  // #5011
                    ev_v_mte2_valid_d1_1.set();  // #3243
                } else {
                    accum_step_2_state = accum_step_carry;  // #5012
                    l0ab_cnt_15_state = l0ab_cnt_8;  // #5013
                    l0c_cnt_10_state = l0c_cnt_8;  // #5014
                    l1pv_cnt_7_state = l1pv_cnt_carry_1;  // #5015
                }
                const int32_t accum_step_2 = (int32_t)(accum_step_2_state);  // #5017
                const int32_t l0ab_cnt_15 = (int32_t)(l0ab_cnt_15_state);  // #5018
                const int32_t l0c_cnt_10 = (int32_t)(l0c_cnt_10_state);  // #5019
                const int32_t l1pv_cnt_7 = (int32_t)(l1pv_cnt_7_state);  // #5020
                accum_step_3_state = accum_step_2;  // #5021
                l0ab_cnt_16_state = l0ab_cnt_15;  // #5022
                l0c_cnt_11_state = l0c_cnt_10;  // #5023
                l1k_cnt_9_state = l1k_cnt_8;  // #5024
                l1pv_cnt_8_state = l1pv_cnt_7;  // #5025
                ready_lengths_2_state = ready_lengths_1;  // #5026
            }
            ev_mte2_v_ready_d0_1.set();  // #3247
            ev_mte2_v_ready_d0_1.wait();  // #3248
            const int32_t accum_step_3 = (int32_t)(accum_step_3_state);  // #5028
            const int32_t l0ab_cnt_16 = (int32_t)(l0ab_cnt_16_state);  // #5029
            const int32_t l0c_cnt_11 = (int32_t)(l0c_cnt_11_state);  // #5030
            const int32_t l1k_cnt_9 = (int32_t)(l1k_cnt_9_state);  // #5031
            const int32_t l1pv_cnt_8 = (int32_t)(l1pv_cnt_8_state);  // #5032
            WaitFlag<PIPE_V, PIPE_MTE2>(4);  // #2603
            WaitFlag<PIPE_V, PIPE_MTE2>(5);  // #2604
            WaitFlag<PIPE_V, PIPE_MTE2>(6);  // #2605
            WaitFlag<PIPE_MTE3, PIPE_V>(4);  // #2606
            PipeBarrier<PIPE_ALL>();  // #5033
            const Tensor<float, Position::UB> accum_ub = accum_pair.get(accum_step_3);  // #5034
            ResetMask();  // #2610
            vbrcb((__ubuf__ uint32_t*)(ub_rowsum.ptr()), (__ubuf__ uint32_t*)(ub_rsum_s.ptr()), (uint16_t)1, (uint16_t)8, (uint8_t)(8));  // #2610
            const Tensor<float, Position::UB> view_279 = accum_pair.get(accum_step_3);  // #5035
            const Tensor<float, Position::UB> view_280 = accum_pair.get(accum_step_3);  // #5036
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #2613
            vdiv(view_279.ptr(), view_280.ptr(), ub_rowsum.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)16, (uint8_t)16, (uint8_t)1);  // #2613
            const Tensor<float, Position::UB> view_281 = accum_pair.get(accum_step_3)[64];  // #5037
            const Tensor<float, Position::UB> view_282 = accum_pair.get(accum_step_3)[64];  // #5038
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #2616
            vdiv(view_281.ptr(), view_282.ptr(), ub_rowsum.ptr(), (uint8_t)(64), (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)16, (uint8_t)16, (uint8_t)1);  // #2616
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #2617
            vconv_f322bf16a(ub_out.ptr(), accum_ub.ptr(), (uint8_t)(128), (uint16_t)1, (uint16_t)1, (uint16_t)4, (uint16_t)8);  // #2617
            vln(ub_sum_s.ptr(), ub_rsum_s.ptr(), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint8_t)0, (uint8_t)0);  // #2618
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #2619
            vadd(ub_rmax_s.ptr(), ub_rmax_s.ptr(), ub_sum_s.ptr(), (uint8_t)(1), (uint8_t)1, (uint8_t)1, (uint8_t)1, (uint8_t)0, (uint8_t)0, (uint8_t)0);  // #2619
            PipeBarrier<PIPE_V>();  // c220: V-V hazard #2620
            vmuls(ub_rmax_s.ptr(), ub_rmax_s.ptr(), (float)(1.4426950408889634f), (uint8_t)(1), (uint16_t)1, (uint16_t)1, (uint16_t)0, (uint16_t)0);  // #2620
            ev_v_mte3_ready_1.set();  // #3253
            ev_v_mte3_ready_1.wait();  // #3254
            if (local_valid_m > 0) {  // #2621 #2633
                const int32_t out_row = q_start + sb_row;  // #2622
                const GMTensor<bfloat16_t> view_283 = out[(((b_3 * ((T * H) * 128)) + (out_row * (H * 128))) + (h_3 * 128))];  // #2625
                const Tensor<bfloat16_t, Position::UB> view_284 = probability_tiles.slot[0];  // #2626
                ub_to_gm_pad(view_283, view_284, local_valid_m, 256, 0, ((128 + ((H * 128) - 128)) * 2) - 256);  // #3117 #3118 #3119 #3120 #3121 #2627
                const GMTensor<float> view_285 = lse[(((b_3 * (H * T_LSE)) + (h_3 * T_LSE)) + out_row)];  // #2630
                const Tensor<float, Position::UB> view_286 = ub_rmax_s;  // #2631
                const int32_t sub_149 = 64 - local_valid_m;  // #3125
                const int32_t idiv_265 = sub_149 / 8;  // #5311
                const int32_t idiv_266 = sub_149 % 8;  // #5312
                const bool idiv_267 = idiv_266 != 0;  // #5313
                const bool idiv_268 = sub_149 < 0;  // #5314
                const bool idiv_270 = idiv_268 != false;  // #5316
                const bool idiv_271 = idiv_267 && idiv_270;  // #5317
                const int32_t idiv_272 = (idiv_271) ? (1) : (0);  // #5318
                const int32_t div_6 = idiv_265 - idiv_272;  // #3126
                ub_to_gm_pad(view_285, view_286, 1, local_valid_m * 4, div_6, 0);  // #3122 #2632
            }
            l0ab_cnt_17_state = l0ab_cnt_16;  // #5039
            l0c_cnt_12_state = l0c_cnt_11;  // #5040
            l1k_cnt_10_state = l1k_cnt_9;  // #5041
            l1pv_cnt_9_state = l1pv_cnt_8;  // #5042
            ev_v_mte2_valid_d0_1.set();  // #3249
            ev_mte3_v_valid_1.set();  // #3255
        }
        WAIT_CUBE<PIPE_S>(1);  // #3181
        WAIT_CUBE<PIPE_S>(1);  // #3182
        WAIT_CUBE<PIPE_S>(1);  // #3183
        WAIT_CUBE<PIPE_S>(1);  // #3184
        PipeBarrier<PIPE_ALL>();  // #3204
        VEC_READY<PIPE_MTE3>(3);  // #3202
        WAIT_CUBE<PIPE_S>(3);  // #3203
        DataCacheCleanAndInvalid(q, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT);  // #5044
    }
    return;  // #5046
}

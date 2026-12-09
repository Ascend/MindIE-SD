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

__aicore__ inline void softmax_single_block(__ubuf__ float* score, __ubuf__ float* row_max, __ubuf__ float* row_sum, __ubuf__ float* old_weight, __ubuf__ bfloat16_t* prob, float scale)
{
    __VEC_SCOPE__
    {
        __ubuf__ float* view = (__ubuf__ float*)score;  // #1142
        __ubuf__ float* view_1 = (__ubuf__ float*)score;  // #1143
        vector_f32 peak_seed;  // #4156
        vlds(peak_seed, (__ubuf__ float*)view_1, 0, NORM);  // #4157
        vector_f32 peak_seed_1;  // #4158
        vmuls(peak_seed_1, peak_seed, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4159
        vector_f32 maxima_5_0_state;  // #5503
        vmov(maxima_5_0_state, peak_seed_1);  // #5504
        vector_f32 maxima_5_1_state;  // #5505
        vmov(maxima_5_1_state, peak_seed_1);  // #5506
        vector_f32 maxima_5_2_state;  // #5507
        vmov(maxima_5_2_state, peak_seed_1);  // #5508
        vector_f32 maxima_5_3_state;  // #5509
        vmov(maxima_5_3_state, peak_seed_1);  // #5510
        for (uint16_t block = 0; block < 16; block += 1) {  // #5515
            vector_f32& maxima_carry_0 = (vector_f32&)maxima_5_0_state;  // #5511
            vector_f32& maxima_carry_1 = (vector_f32&)maxima_5_1_state;  // #5512
            vector_f32& maxima_carry_2 = (vector_f32&)maxima_5_2_state;  // #5513
            vector_f32& maxima_carry_3 = (vector_f32&)maxima_5_3_state;  // #5514
            const int32_t mul = block * 4;  // #1148
            __ubuf__ float* view_2 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((mul * 256)));  // #1152
            vector_f32 value;  // #4160
            vlds(value, (__ubuf__ float*)view_2, 0, NORM);  // #4161
            vector_f32 value_1;  // #4162
            vmuls(value_1, value, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4163
            vmax(maxima_5_0_state, maxima_carry_0, value_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #4165
            __ubuf__ float* view_3 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul + 1) * 256)));  // #1150 #1163
            vector_f32 value_2;  // #4166
            vlds(value_2, (__ubuf__ float*)view_3, 0, NORM);  // #4167
            vector_f32 value_3;  // #4168
            vmuls(value_3, value_2, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4169
            vmax(maxima_5_1_state, maxima_carry_1, value_3, pset_b8(PAT_ALL), MODE_ZEROING);  // #4171
            __ubuf__ float* view_4 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul + 2) * 256)));  // #1161 #1174
            vector_f32 value_4;  // #4172
            vlds(value_4, (__ubuf__ float*)view_4, 0, NORM);  // #4173
            vector_f32 value_5;  // #4174
            vmuls(value_5, value_4, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4175
            vmax(maxima_5_2_state, maxima_carry_2, value_5, pset_b8(PAT_ALL), MODE_ZEROING);  // #4177
            __ubuf__ float* view_5 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul + 3) * 256)));  // #1172 #1185
            vector_f32 value_6;  // #4178
            vlds(value_6, (__ubuf__ float*)view_5, 0, NORM);  // #4179
            vector_f32 value_7;  // #4180
            vmuls(value_7, value_6, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4181
            vmax(maxima_5_3_state, maxima_carry_3, value_7, pset_b8(PAT_ALL), MODE_ZEROING);  // #4183
        }
        vector_f32 max_4;  // #4184
        vmax(max_4, maxima_5_0_state, maxima_5_1_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4185
        vector_f32 max_5;  // #4186
        vmax(max_5, maxima_5_2_state, maxima_5_3_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4187
        vector_f32 block_max;  // #4188
        vmax(block_max, max_4, max_5, pset_b8(PAT_ALL), MODE_ZEROING);  // #4189
        vector_f32 prev_max;  // #4190
        vlds(prev_max, (__ubuf__ float*)row_max, 0, NORM);  // #4191
        vector_f32 new_max;  // #4192
        vmax(new_max, prev_max, block_max, pset_b8(PAT_ALL), MODE_ZEROING);  // #4193
        vector_f32 rescale;  // #4194
        vexpdif(rescale, prev_max, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4195
        vector_f32 broadcast_5;  // #4196
        vbr(broadcast_5, (float)(0.0f));  // #4197
        vector_f32 broadcast_6;  // #4198
        vbr(broadcast_6, (float)(0.0f));  // #4199
        vector_f32 broadcast_7;  // #4200
        vbr(broadcast_7, (float)(0.0f));  // #4201
        vector_f32 broadcast_8;  // #4202
        vbr(broadcast_8, (float)(0.0f));  // #4203
        vector_f32 sums_5_0_state;  // #5516
        vmov(sums_5_0_state, broadcast_5);  // #5517
        vector_f32 sums_5_1_state;  // #5518
        vmov(sums_5_1_state, broadcast_6);  // #5519
        vector_f32 sums_5_2_state;  // #5520
        vmov(sums_5_2_state, broadcast_7);  // #5521
        vector_f32 sums_5_3_state;  // #5522
        vmov(sums_5_3_state, broadcast_8);  // #5523
        for (uint16_t block_1 = 0; block_1 < 8; block_1 += 1) {  // #5528
            vector_f32& sums_carry_0 = (vector_f32&)sums_5_0_state;  // #5524
            vector_f32& sums_carry_1 = (vector_f32&)sums_5_1_state;  // #5525
            vector_f32& sums_carry_2 = (vector_f32&)sums_5_2_state;  // #5526
            vector_f32& sums_carry_3 = (vector_f32&)sums_5_3_state;  // #5527
            const int32_t mul_4 = block_1 * 4;  // #1209
            __ubuf__ float* view_6 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((mul_4 * 256)));  // #1213
            vector_f32 load;  // #4204
            vlds(load, (__ubuf__ float*)view_6, 0, NORM);  // #4205
            vector_f32 s0;  // #4206
            vmuls(s0, load, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4207
            __ubuf__ float* view_7 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 32) * 256)));  // #1217 #1221
            vector_f32 load_1;  // #4208
            vlds(load_1, (__ubuf__ float*)view_7, 0, NORM);  // #4209
            vector_f32 s1;  // #4210
            vmuls(s1, load_1, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4211
            vector_f32 lo;  // #4212
            vexpdif(lo, s0, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4213
            vector_f32 hi;  // #4214
            vexpdif(hi, s1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4215
            vector_f32 add_8;  // #4216
            vadd(add_8, lo, hi, pset_b8(PAT_ALL), MODE_ZEROING);  // #4217
            vadd(sums_5_0_state, sums_carry_0, add_8, pset_b8(PAT_ALL), MODE_ZEROING);  // #4219
            vector_bf16 lo_bf16;  // #4220
            vcvt(lo_bf16, lo, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4221
            vector_bf16 hi_bf16;  // #4222
            vcvt(hi_bf16, hi, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4223
            vector_bf16 deinterleave;  // #4224
            vector_bf16 deinterleave_1;  // #4225
            vdintlv((vector_u16&)deinterleave, (vector_u16&)deinterleave_1, (vector_u16&)lo_bf16, (vector_u16&)hi_bf16);  // #4226
            const int32_t mul_5 = block_1 * 64;  // #1234
            vsstb(deinterleave, (__ubuf__ bfloat16_t*)(prob + (mul_5)), (int32_t)((33) << 16), pset_b8(PAT_ALL));  // #4227
            __ubuf__ float* view_8 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 1) * 256)));  // #1211 #1240
            vector_f32 load_2;  // #4228
            vlds(load_2, (__ubuf__ float*)view_8, 0, NORM);  // #4229
            vector_f32 s0_1;  // #4230
            vmuls(s0_1, load_2, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4231
            __ubuf__ float* view_9 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 33) * 256)));  // #1219 #1248
            vector_f32 load_3;  // #4232
            vlds(load_3, (__ubuf__ float*)view_9, 0, NORM);  // #4233
            vector_f32 s1_1;  // #4234
            vmuls(s1_1, load_3, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4235
            vector_f32 lo_1;  // #4236
            vexpdif(lo_1, s0_1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4237
            vector_f32 hi_1;  // #4238
            vexpdif(hi_1, s1_1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4239
            vector_f32 add_14;  // #4240
            vadd(add_14, lo_1, hi_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #4241
            vadd(sums_5_1_state, sums_carry_1, add_14, pset_b8(PAT_ALL), MODE_ZEROING);  // #4243
            vector_bf16 lo_bf16_1;  // #4244
            vcvt(lo_bf16_1, lo_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4245
            vector_bf16 hi_bf16_1;  // #4246
            vcvt(hi_bf16_1, hi_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4247
            vector_bf16 deinterleave_2;  // #4248
            vector_bf16 deinterleave_3;  // #4249
            vdintlv((vector_u16&)deinterleave_2, (vector_u16&)deinterleave_3, (vector_u16&)lo_bf16_1, (vector_u16&)hi_bf16_1);  // #4250
            const int32_t mul_7 = mul_5 + 16;  // #1261
            vsstb(deinterleave_2, (__ubuf__ bfloat16_t*)(prob + (mul_7)), (int32_t)((33) << 16), pset_b8(PAT_ALL));  // #4251
            __ubuf__ float* view_10 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 2) * 256)));  // #1238 #1267
            vector_f32 load_4;  // #4252
            vlds(load_4, (__ubuf__ float*)view_10, 0, NORM);  // #4253
            vector_f32 s0_2;  // #4254
            vmuls(s0_2, load_4, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4255
            __ubuf__ float* view_11 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 34) * 256)));  // #1246 #1275
            vector_f32 load_5;  // #4256
            vlds(load_5, (__ubuf__ float*)view_11, 0, NORM);  // #4257
            vector_f32 s1_2;  // #4258
            vmuls(s1_2, load_5, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4259
            vector_f32 lo_2;  // #4260
            vexpdif(lo_2, s0_2, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4261
            vector_f32 hi_2;  // #4262
            vexpdif(hi_2, s1_2, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4263
            vector_f32 add_20;  // #4264
            vadd(add_20, lo_2, hi_2, pset_b8(PAT_ALL), MODE_ZEROING);  // #4265
            vadd(sums_5_2_state, sums_carry_2, add_20, pset_b8(PAT_ALL), MODE_ZEROING);  // #4267
            vector_bf16 lo_bf16_2;  // #4268
            vcvt(lo_bf16_2, lo_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4269
            vector_bf16 hi_bf16_2;  // #4270
            vcvt(hi_bf16_2, hi_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4271
            vector_bf16 deinterleave_4;  // #4272
            vector_bf16 deinterleave_5;  // #4273
            vdintlv((vector_u16&)deinterleave_4, (vector_u16&)deinterleave_5, (vector_u16&)lo_bf16_2, (vector_u16&)hi_bf16_2);  // #4274
            const int32_t mul_9 = mul_5 + 32;  // #1288
            vsstb(deinterleave_4, (__ubuf__ bfloat16_t*)(prob + (mul_9)), (int32_t)((33) << 16), pset_b8(PAT_ALL));  // #4275
            __ubuf__ float* view_12 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 3) * 256)));  // #1265 #1294
            vector_f32 load_6;  // #4276
            vlds(load_6, (__ubuf__ float*)view_12, 0, NORM);  // #4277
            vector_f32 s0_3;  // #4278
            vmuls(s0_3, load_6, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4279
            __ubuf__ float* view_13 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 35) * 256)));  // #1273 #1302
            vector_f32 load_7;  // #4280
            vlds(load_7, (__ubuf__ float*)view_13, 0, NORM);  // #4281
            vector_f32 s1_3;  // #4282
            vmuls(s1_3, load_7, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4283
            vector_f32 lo_3;  // #4284
            vexpdif(lo_3, s0_3, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4285
            vector_f32 hi_3;  // #4286
            vexpdif(hi_3, s1_3, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4287
            vector_f32 add_26;  // #4288
            vadd(add_26, lo_3, hi_3, pset_b8(PAT_ALL), MODE_ZEROING);  // #4289
            vadd(sums_5_3_state, sums_carry_3, add_26, pset_b8(PAT_ALL), MODE_ZEROING);  // #4291
            vector_bf16 lo_bf16_3;  // #4292
            vcvt(lo_bf16_3, lo_3, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4293
            vector_bf16 hi_bf16_3;  // #4294
            vcvt(hi_bf16_3, hi_3, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4295
            vector_bf16 deinterleave_6;  // #4296
            vector_bf16 deinterleave_7;  // #4297
            vdintlv((vector_u16&)deinterleave_6, (vector_u16&)deinterleave_7, (vector_u16&)lo_bf16_3, (vector_u16&)hi_bf16_3);  // #4298
            const int32_t mul_11 = mul_5 + 48;  // #1315
            vsstb(deinterleave_6, (__ubuf__ bfloat16_t*)(prob + (mul_11)), (int32_t)((33) << 16), pset_b8(PAT_ALL));  // #4299
        }
        vsts((vector_u32&)new_max, (__ubuf__ uint32_t*)row_max, 0, NORM_B32, pset_b8(PAT_ALL));  // #4300
        vector_f32 load_8;  // #4301
        vlds(load_8, (__ubuf__ float*)view, 0, NORM);  // #4302
        vector_f32 mul_12;  // #4303
        vmuls(mul_12, load_8, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4304
        vector_f32 tail_prob;  // #4305
        vexpdif(tail_prob, mul_12, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4306
        vector_f32 add_28;  // #4307
        vadd(add_28, sums_5_0_state, sums_5_1_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4308
        vector_f32 add_29;  // #4309
        vadd(add_29, sums_5_2_state, sums_5_3_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4310
        vector_f32 add_30;  // #4311
        vadd(add_30, add_28, add_29, pset_b8(PAT_ALL), MODE_ZEROING);  // #4312
        vector_f32 mul_13;  // #4313
        vmuls(mul_13, add_30, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4314
        vector_f32 mul_14;  // #4315
        vmuls(mul_14, tail_prob, (float)(0.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4316
        vector_f32 block_sum;  // #4317
        vadd(block_sum, mul_13, mul_14, pset_b8(PAT_ALL), MODE_ZEROING);  // #4318
        vector_f32 load_9;  // #4319
        vlds(load_9, (__ubuf__ float*)row_sum, 0, NORM);  // #4320
        vector_f32 mul_15;  // #4321
        vmul(mul_15, load_9, rescale, pset_b8(PAT_ALL), MODE_ZEROING);  // #4322
        vector_f32 add_31;  // #4323
        vadd(add_31, mul_15, block_sum, pset_b8(PAT_ALL), MODE_ZEROING);  // #4324
        vsts((vector_u32&)add_31, (__ubuf__ uint32_t*)row_sum, 0, NORM_B32, pset_b8(PAT_ALL));  // #4325
        vsts((vector_u32&)rescale, (__ubuf__ uint32_t*)old_weight, 0, NORM_B32, pset_b8(PAT_ALL));  // #4326
        mem_bar(VST_VLD);  // #4327
    }
}

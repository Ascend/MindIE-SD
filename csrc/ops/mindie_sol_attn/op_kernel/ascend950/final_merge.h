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

__aicore__ inline void final_merge(__ubuf__ float* acc, __ubuf__ float* pv, __ubuf__ float* old_weight, __ubuf__ float* inverse, __ubuf__ bfloat16_t* out)
{
    __VEC_SCOPE__
    {
        vector_f32 inv;  // #5206
        vlds(inv, (__ubuf__ float*)inverse, 0, NORM);  // #5207
        vector_f32 weight;  // #5208
        vlds(weight, (__ubuf__ float*)old_weight, 0, NORM);  // #5209
        for (uint16_t block = 0; block < 16; block += 1) {  // #5739
            const int32_t mul = block * 8;  // #3147
            const int32_t add = mul + 1;  // #3149
            __ubuf__ float* view = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((mul * 256)));  // #3151
            vector_f32 value;  // #5210
            vlds(value, (__ubuf__ float*)view, 0, NORM);  // #5211
            __ubuf__ float* view_1 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((mul * 256)));  // #3155
            vector_f32 previous;  // #5212
            vlds(previous, (__ubuf__ float*)view_1, 0, NORM);  // #5213
            vmadd(previous, weight, value, pset_b8(PAT_ALL), MODE_ZEROING);  // #5214
            __ubuf__ bfloat16_t* view_2 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((mul * 128)));  // #3160
            vector_f32 mul_1;  // #5215
            vmul(mul_1, previous, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5216
            vector_bf16 mul_1_narrowed;  // #5217
            vcvt(mul_1_narrowed, mul_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5218
            vsts((vector_u16&)mul_1_narrowed, (__ubuf__ uint16_t*)view_2, 0, PK_B32, pset_b8(PAT_ALL));  // #5219
            const int32_t add_3 = mul + 2;  // #3165
            __ubuf__ float* view_3 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add * 256)));  // #3167
            vector_f32 value_2;  // #5220
            vlds(value_2, (__ubuf__ float*)view_3, 0, NORM);  // #5221
            __ubuf__ float* view_4 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add * 256)));  // #3171
            vector_f32 previous_1;  // #5222
            vlds(previous_1, (__ubuf__ float*)view_4, 0, NORM);  // #5223
            vmadd(previous_1, weight, value_2, pset_b8(PAT_ALL), MODE_ZEROING);  // #5224
            __ubuf__ bfloat16_t* view_5 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((add * 128)));  // #3176
            vector_f32 mul_3;  // #5225
            vmul(mul_3, previous_1, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5226
            vector_bf16 mul_3_narrowed;  // #5227
            vcvt(mul_3_narrowed, mul_3, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5228
            vsts((vector_u16&)mul_3_narrowed, (__ubuf__ uint16_t*)view_5, 0, PK_B32, pset_b8(PAT_ALL));  // #5229
            const int32_t add_6 = mul + 3;  // #3181
            __ubuf__ float* view_6 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_3 * 256)));  // #3183
            vector_f32 value_4;  // #5230
            vlds(value_4, (__ubuf__ float*)view_6, 0, NORM);  // #5231
            __ubuf__ float* view_7 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_3 * 256)));  // #3187
            vector_f32 previous_2;  // #5232
            vlds(previous_2, (__ubuf__ float*)view_7, 0, NORM);  // #5233
            vmadd(previous_2, weight, value_4, pset_b8(PAT_ALL), MODE_ZEROING);  // #5234
            __ubuf__ bfloat16_t* view_8 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((add_3 * 128)));  // #3192
            vector_f32 mul_5;  // #5235
            vmul(mul_5, previous_2, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5236
            vector_bf16 mul_5_narrowed;  // #5237
            vcvt(mul_5_narrowed, mul_5, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5238
            vsts((vector_u16&)mul_5_narrowed, (__ubuf__ uint16_t*)view_8, 0, PK_B32, pset_b8(PAT_ALL));  // #5239
            const int32_t add_9 = mul + 4;  // #3197
            __ubuf__ float* view_9 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_6 * 256)));  // #3199
            vector_f32 value_6;  // #5240
            vlds(value_6, (__ubuf__ float*)view_9, 0, NORM);  // #5241
            __ubuf__ float* view_10 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_6 * 256)));  // #3203
            vector_f32 previous_3;  // #5242
            vlds(previous_3, (__ubuf__ float*)view_10, 0, NORM);  // #5243
            vmadd(previous_3, weight, value_6, pset_b8(PAT_ALL), MODE_ZEROING);  // #5244
            __ubuf__ bfloat16_t* view_11 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((add_6 * 128)));  // #3208
            vector_f32 mul_7;  // #5245
            vmul(mul_7, previous_3, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5246
            vector_bf16 mul_7_narrowed;  // #5247
            vcvt(mul_7_narrowed, mul_7, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5248
            vsts((vector_u16&)mul_7_narrowed, (__ubuf__ uint16_t*)view_11, 0, PK_B32, pset_b8(PAT_ALL));  // #5249
            const int32_t add_12 = mul + 5;  // #3213
            __ubuf__ float* view_12 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_9 * 256)));  // #3215
            vector_f32 value_8;  // #5250
            vlds(value_8, (__ubuf__ float*)view_12, 0, NORM);  // #5251
            __ubuf__ float* view_13 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_9 * 256)));  // #3219
            vector_f32 previous_4;  // #5252
            vlds(previous_4, (__ubuf__ float*)view_13, 0, NORM);  // #5253
            vmadd(previous_4, weight, value_8, pset_b8(PAT_ALL), MODE_ZEROING);  // #5254
            __ubuf__ bfloat16_t* view_14 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((add_9 * 128)));  // #3224
            vector_f32 mul_9;  // #5255
            vmul(mul_9, previous_4, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5256
            vector_bf16 mul_9_narrowed;  // #5257
            vcvt(mul_9_narrowed, mul_9, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5258
            vsts((vector_u16&)mul_9_narrowed, (__ubuf__ uint16_t*)view_14, 0, PK_B32, pset_b8(PAT_ALL));  // #5259
            const int32_t add_15 = mul + 6;  // #3229
            __ubuf__ float* view_15 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_12 * 256)));  // #3231
            vector_f32 value_10;  // #5260
            vlds(value_10, (__ubuf__ float*)view_15, 0, NORM);  // #5261
            __ubuf__ float* view_16 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_12 * 256)));  // #3235
            vector_f32 previous_5;  // #5262
            vlds(previous_5, (__ubuf__ float*)view_16, 0, NORM);  // #5263
            vmadd(previous_5, weight, value_10, pset_b8(PAT_ALL), MODE_ZEROING);  // #5264
            __ubuf__ bfloat16_t* view_17 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((add_12 * 128)));  // #3240
            vector_f32 mul_11;  // #5265
            vmul(mul_11, previous_5, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5266
            vector_bf16 mul_11_narrowed;  // #5267
            vcvt(mul_11_narrowed, mul_11, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5268
            vsts((vector_u16&)mul_11_narrowed, (__ubuf__ uint16_t*)view_17, 0, PK_B32, pset_b8(PAT_ALL));  // #5269
            const int32_t add_18 = mul + 7;  // #3245
            __ubuf__ float* view_18 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_15 * 256)));  // #3247
            vector_f32 value_12;  // #5270
            vlds(value_12, (__ubuf__ float*)view_18, 0, NORM);  // #5271
            __ubuf__ float* view_19 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_15 * 256)));  // #3251
            vector_f32 previous_6;  // #5272
            vlds(previous_6, (__ubuf__ float*)view_19, 0, NORM);  // #5273
            vmadd(previous_6, weight, value_12, pset_b8(PAT_ALL), MODE_ZEROING);  // #5274
            __ubuf__ bfloat16_t* view_20 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((add_15 * 128)));  // #3256
            vector_f32 mul_13;  // #5275
            vmul(mul_13, previous_6, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5276
            vector_bf16 mul_13_narrowed;  // #5277
            vcvt(mul_13_narrowed, mul_13, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5278
            vsts((vector_u16&)mul_13_narrowed, (__ubuf__ uint16_t*)view_20, 0, PK_B32, pset_b8(PAT_ALL));  // #5279
            __ubuf__ float* view_21 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_18 * 256)));  // #3263
            vector_f32 value_14;  // #5280
            vlds(value_14, (__ubuf__ float*)view_21, 0, NORM);  // #5281
            __ubuf__ float* view_22 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_18 * 256)));  // #3267
            vector_f32 previous_7;  // #5282
            vlds(previous_7, (__ubuf__ float*)view_22, 0, NORM);  // #5283
            vmadd(previous_7, weight, value_14, pset_b8(PAT_ALL), MODE_ZEROING);  // #5284
            __ubuf__ bfloat16_t* view_23 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((add_18 * 128)));  // #3272
            vector_f32 mul_15;  // #5285
            vmul(mul_15, previous_7, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5286
            vector_bf16 mul_15_narrowed;  // #5287
            vcvt(mul_15_narrowed, mul_15, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5288
            vsts((vector_u16&)mul_15_narrowed, (__ubuf__ uint16_t*)view_23, 0, PK_B32, pset_b8(PAT_ALL));  // #5289
        }
    }
}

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

__aicore__ inline void finish_single_product(__ubuf__ float* product, __ubuf__ float* inverse, __ubuf__ bfloat16_t* out)
{
    __VEC_SCOPE__
    {
        vector_f32 inv;  // #5148
        vlds(inv, (__ubuf__ float*)inverse, 0, NORM);  // #5149
        for (uint16_t block = 0; block < 16; block += 1) {  // #5738
            const int32_t mul = block * 8;  // #3054
            const int32_t add = mul + 1;  // #3056
            __ubuf__ float* view = (__ubuf__ float*)((__ubuf__ uint8_t*)product + ((mul * 256)));  // #3058
            vector_f32 value;  // #5150
            vlds(value, (__ubuf__ float*)view, 0, NORM);  // #5151
            __ubuf__ bfloat16_t* view_1 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((mul * 128)));  // #3062
            vector_f32 mul_1;  // #5152
            vmul(mul_1, value, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5153
            vector_bf16 mul_1_narrowed;  // #5154
            vcvt(mul_1_narrowed, mul_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5155
            vsts((vector_u16&)mul_1_narrowed, (__ubuf__ uint16_t*)view_1, 0, PK_B32, pset_b8(PAT_ALL));  // #5156
            const int32_t add_2 = mul + 2;  // #3067
            __ubuf__ float* view_2 = (__ubuf__ float*)((__ubuf__ uint8_t*)product + ((add * 256)));  // #3069
            vector_f32 value_1;  // #5157
            vlds(value_1, (__ubuf__ float*)view_2, 0, NORM);  // #5158
            __ubuf__ bfloat16_t* view_3 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((add * 128)));  // #3073
            vector_f32 mul_3;  // #5159
            vmul(mul_3, value_1, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5160
            vector_bf16 mul_3_narrowed;  // #5161
            vcvt(mul_3_narrowed, mul_3, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5162
            vsts((vector_u16&)mul_3_narrowed, (__ubuf__ uint16_t*)view_3, 0, PK_B32, pset_b8(PAT_ALL));  // #5163
            const int32_t add_4 = mul + 3;  // #3078
            __ubuf__ float* view_4 = (__ubuf__ float*)((__ubuf__ uint8_t*)product + ((add_2 * 256)));  // #3080
            vector_f32 value_2;  // #5164
            vlds(value_2, (__ubuf__ float*)view_4, 0, NORM);  // #5165
            __ubuf__ bfloat16_t* view_5 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((add_2 * 128)));  // #3084
            vector_f32 mul_5;  // #5166
            vmul(mul_5, value_2, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5167
            vector_bf16 mul_5_narrowed;  // #5168
            vcvt(mul_5_narrowed, mul_5, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5169
            vsts((vector_u16&)mul_5_narrowed, (__ubuf__ uint16_t*)view_5, 0, PK_B32, pset_b8(PAT_ALL));  // #5170
            const int32_t add_6 = mul + 4;  // #3089
            __ubuf__ float* view_6 = (__ubuf__ float*)((__ubuf__ uint8_t*)product + ((add_4 * 256)));  // #3091
            vector_f32 value_3;  // #5171
            vlds(value_3, (__ubuf__ float*)view_6, 0, NORM);  // #5172
            __ubuf__ bfloat16_t* view_7 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((add_4 * 128)));  // #3095
            vector_f32 mul_7;  // #5173
            vmul(mul_7, value_3, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5174
            vector_bf16 mul_7_narrowed;  // #5175
            vcvt(mul_7_narrowed, mul_7, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5176
            vsts((vector_u16&)mul_7_narrowed, (__ubuf__ uint16_t*)view_7, 0, PK_B32, pset_b8(PAT_ALL));  // #5177
            const int32_t add_8 = mul + 5;  // #3100
            __ubuf__ float* view_8 = (__ubuf__ float*)((__ubuf__ uint8_t*)product + ((add_6 * 256)));  // #3102
            vector_f32 value_4;  // #5178
            vlds(value_4, (__ubuf__ float*)view_8, 0, NORM);  // #5179
            __ubuf__ bfloat16_t* view_9 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((add_6 * 128)));  // #3106
            vector_f32 mul_9;  // #5180
            vmul(mul_9, value_4, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5181
            vector_bf16 mul_9_narrowed;  // #5182
            vcvt(mul_9_narrowed, mul_9, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5183
            vsts((vector_u16&)mul_9_narrowed, (__ubuf__ uint16_t*)view_9, 0, PK_B32, pset_b8(PAT_ALL));  // #5184
            const int32_t add_10 = mul + 6;  // #3111
            __ubuf__ float* view_10 = (__ubuf__ float*)((__ubuf__ uint8_t*)product + ((add_8 * 256)));  // #3113
            vector_f32 value_5;  // #5185
            vlds(value_5, (__ubuf__ float*)view_10, 0, NORM);  // #5186
            __ubuf__ bfloat16_t* view_11 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((add_8 * 128)));  // #3117
            vector_f32 mul_11;  // #5187
            vmul(mul_11, value_5, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5188
            vector_bf16 mul_11_narrowed;  // #5189
            vcvt(mul_11_narrowed, mul_11, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5190
            vsts((vector_u16&)mul_11_narrowed, (__ubuf__ uint16_t*)view_11, 0, PK_B32, pset_b8(PAT_ALL));  // #5191
            const int32_t add_12 = mul + 7;  // #3122
            __ubuf__ float* view_12 = (__ubuf__ float*)((__ubuf__ uint8_t*)product + ((add_10 * 256)));  // #3124
            vector_f32 value_6;  // #5192
            vlds(value_6, (__ubuf__ float*)view_12, 0, NORM);  // #5193
            __ubuf__ bfloat16_t* view_13 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((add_10 * 128)));  // #3128
            vector_f32 mul_13;  // #5194
            vmul(mul_13, value_6, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5195
            vector_bf16 mul_13_narrowed;  // #5196
            vcvt(mul_13_narrowed, mul_13, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5197
            vsts((vector_u16&)mul_13_narrowed, (__ubuf__ uint16_t*)view_13, 0, PK_B32, pset_b8(PAT_ALL));  // #5198
            __ubuf__ float* view_14 = (__ubuf__ float*)((__ubuf__ uint8_t*)product + ((add_12 * 256)));  // #3135
            vector_f32 value_7;  // #5199
            vlds(value_7, (__ubuf__ float*)view_14, 0, NORM);  // #5200
            __ubuf__ bfloat16_t* view_15 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)out + ((add_12 * 128)));  // #3139
            vector_f32 mul_15;  // #5201
            vmul(mul_15, value_7, inv, pset_b8(PAT_ALL), MODE_ZEROING);  // #5202
            vector_bf16 mul_15_narrowed;  // #5203
            vcvt(mul_15_narrowed, mul_15, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5204
            vsts((vector_u16&)mul_15_narrowed, (__ubuf__ uint16_t*)view_15, 0, PK_B32, pset_b8(PAT_ALL));  // #5205
        }
    }
}

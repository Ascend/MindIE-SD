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

__aicore__ inline void add_key_moments(__ubuf__ float* keys, __ubuf__ float* moments, int32_t rows)
{
    __VEC_SCOPE__
    {
        __ubuf__ float* view = (__ubuf__ float*)moments;  // #221
        vector_f32 total;  // #3626
        vlds(total, (__ubuf__ float*)view, 0, NORM);  // #3627
        __ubuf__ float* view_1 = (__ubuf__ float*)((__ubuf__ uint8_t*)moments + (512));  // #223
        vector_f32 squared;  // #3628
        vlds(squared, (__ubuf__ float*)view_1, 0, NORM);  // #3629
        for (uint16_t row = 0; row < 64; row += 1) {  // #5412
            vector_f32& squared_carry = (vector_f32&)squared;  // #5408
            vector_f32& total_carry = (vector_f32&)total;  // #5409
            if (row < rows) {  // #225 #235
                __ubuf__ float* view_2 = (__ubuf__ float*)((__ubuf__ uint8_t*)keys + ((row * 512)));  // #228
                vector_f32 key;  // #3630
                vlds(key, (__ubuf__ float*)view_2, 0, NORM);  // #3631
                vadd(total, total_carry, key, pset_b8(PAT_ALL), MODE_ZEROING);  // #3633
                vector_f32 mul;  // #3634
                vmul(mul, key, key, pset_b8(PAT_ALL), MODE_ZEROING);  // #3635
                vadd(squared, squared_carry, mul, pset_b8(PAT_ALL), MODE_ZEROING);  // #3637
            }
        }
        vector_f32 squared_3;  // #5413
        vmov(squared_3, squared);  // #5414
        vector_f32 total_3;  // #5415
        vmov(total_3, total);  // #5416
        __ubuf__ float* view_3 = (__ubuf__ float*)moments;  // #238
        vsts((vector_u32&)total_3, (__ubuf__ uint32_t*)view_3, 0, NORM_B32, pset_b8(PAT_ALL));  // #3638
        __ubuf__ float* view_4 = (__ubuf__ float*)((__ubuf__ uint8_t*)moments + (512));  // #240
        vsts((vector_u32&)squared_3, (__ubuf__ uint32_t*)view_4, 0, NORM_B32, pset_b8(PAT_ALL));  // #3639
        __ubuf__ float* view_5 = (__ubuf__ float*)moments;  // #242
        vector_f32 total_4;  // #3640
        vlds(total_4, (__ubuf__ float*)(view_5 + (64)), 0, NORM);  // #3641
        __ubuf__ float* view_6 = (__ubuf__ float*)((__ubuf__ uint8_t*)moments + (512));  // #244
        vector_f32 squared_4;  // #3642
        vlds(squared_4, (__ubuf__ float*)(view_6 + (64)), 0, NORM);  // #3643
        for (uint16_t row_1 = 0; row_1 < 64; row_1 += 1) {  // #5425
            vector_f32& squared_carry_1 = (vector_f32&)squared_4;  // #5421
            vector_f32& total_carry_1 = (vector_f32&)total_4;  // #5422
            if (row_1 < rows) {  // #246 #256
                __ubuf__ float* view_7 = (__ubuf__ float*)((__ubuf__ uint8_t*)keys + ((row_1 * 512)));  // #249
                vector_f32 key_1;  // #3644
                vlds(key_1, (__ubuf__ float*)(view_7 + (64)), 0, NORM);  // #3645
                vadd(total_4, total_carry_1, key_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #3647
                vector_f32 mul_1;  // #3648
                vmul(mul_1, key_1, key_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #3649
                vadd(squared_4, squared_carry_1, mul_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #3651
            }
        }
        vector_f32 squared_7;  // #5426
        vmov(squared_7, squared_4);  // #5427
        vector_f32 total_7;  // #5428
        vmov(total_7, total_4);  // #5429
        __ubuf__ float* view_8 = (__ubuf__ float*)moments;  // #259
        vsts((vector_u32&)total_7, (__ubuf__ uint32_t*)(view_8 + (64)), 0, NORM_B32, pset_b8(PAT_ALL));  // #3652
        __ubuf__ float* view_9 = (__ubuf__ float*)((__ubuf__ uint8_t*)moments + (512));  // #261
        vsts((vector_u32&)squared_7, (__ubuf__ uint32_t*)(view_9 + (64)), 0, NORM_B32, pset_b8(PAT_ALL));  // #3653
    }
}

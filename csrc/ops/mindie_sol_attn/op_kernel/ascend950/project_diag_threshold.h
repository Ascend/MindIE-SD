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

__aicore__ inline void project_diag_threshold(__ubuf__ float* query, __ubuf__ float* moments, __ubuf__ float* thresholds, int32_t rows, float tau)
{
    __VEC_SCOPE__
    {
        __ubuf__ float* view = (__ubuf__ float*)moments;  // #320
        vector_f32 mean0;  // #3694
        vlds(mean0, (__ubuf__ float*)view, 0, NORM);  // #3695
        __ubuf__ float* view_1 = (__ubuf__ float*)moments;  // #322
        vector_f32 mean1;  // #3696
        vlds(mean1, (__ubuf__ float*)(view_1 + (64)), 0, NORM);  // #3697
        __ubuf__ float* view_2 = (__ubuf__ float*)((__ubuf__ uint8_t*)moments + (512));  // #324
        vector_f32 var0;  // #3698
        vlds(var0, (__ubuf__ float*)view_2, 0, NORM);  // #3699
        __ubuf__ float* view_3 = (__ubuf__ float*)((__ubuf__ uint8_t*)moments + (512));  // #326
        vector_f32 var1;  // #3700
        vlds(var1, (__ubuf__ float*)(view_3 + (64)), 0, NORM);  // #3701
        for (uint16_t row = 0; row < 64; row += 1) {  // #5430
            if (row < rows) {  // #328 #362
                __ubuf__ float* view_4 = (__ubuf__ float*)((__ubuf__ uint8_t*)query + ((row * 512)));  // #331
                vector_f32 q0;  // #3702
                vlds(q0, (__ubuf__ float*)view_4, 0, NORM);  // #3703
                __ubuf__ float* view_5 = (__ubuf__ float*)((__ubuf__ uint8_t*)query + ((row * 512)));  // #335
                vector_f32 q1;  // #3704
                vlds(q1, (__ubuf__ float*)(view_5 + (64)), 0, NORM);  // #3705
                vector_f32 mul;  // #3706
                vmul(mul, q0, mean0, pset_b8(PAT_ALL), MODE_ZEROING);  // #3707
                vector_f32 mul_1;  // #3708
                vmul(mul_1, q1, mean1, pset_b8(PAT_ALL), MODE_ZEROING);  // #3709
                vector_f32 add_2;  // #3710
                vadd(add_2, mul, mul_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #3711
                vector_f32 cadd;  // #3712
                vcadd(cadd, add_2, pset_b8(PAT_ALL), MODE_ZEROING);  // #3713
                vector_f32 mean;  // #3714
                vdup(mean, cadd, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);  // #3715
                vector_f32 mul_2;  // #3716
                vmul(mul_2, q0, q0, pset_b8(PAT_ALL), MODE_ZEROING);  // #3717
                vector_f32 mul_3;  // #3718
                vmul(mul_3, mul_2, var0, pset_b8(PAT_ALL), MODE_ZEROING);  // #3719
                vector_f32 mul_4;  // #3720
                vmul(mul_4, q1, q1, pset_b8(PAT_ALL), MODE_ZEROING);  // #3721
                vector_f32 mul_5;  // #3722
                vmul(mul_5, mul_4, var1, pset_b8(PAT_ALL), MODE_ZEROING);  // #3723
                vector_f32 add_3;  // #3724
                vadd(add_3, mul_3, mul_5, pset_b8(PAT_ALL), MODE_ZEROING);  // #3725
                vector_f32 cadd_1;  // #3726
                vcadd(cadd_1, add_3, pset_b8(PAT_ALL), MODE_ZEROING);  // #3727
                vector_f32 variance;  // #3728
                vdup(variance, cadd_1, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING);  // #3729
                vector_f32 max_;  // #3730
                vmaxs(max_, variance, (float)(0.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #3731
                vector_f32 add_4;  // #3732
                vadds(add_4, max_, (float)(9.999999974752427e-07f), pset_b8(PAT_ALL), MODE_ZEROING);  // #3733
                vector_f32 sqrt_;  // #3734
                vsqrt(sqrt_, add_4, pset_b8(PAT_ALL), MODE_ZEROING);  // #3735
                vector_f32 mul_6;  // #3736
                vmuls(mul_6, sqrt_, (float)(tau), pset_b8(PAT_ALL), MODE_ZEROING);  // #3737
                vector_f32 cutoff;  // #3738
                vadd(cutoff, mean, mul_6, pset_b8(PAT_ALL), MODE_ZEROING);  // #3739
                __ubuf__ float* view_6 = (__ubuf__ float*)((__ubuf__ uint8_t*)thresholds + ((row * 256)));  // #359
                vector_bool prefix_mask = pset_b32(PAT_VL1);  // #3740
                vsts((vector_u32&)cutoff, (__ubuf__ uint32_t*)view_6, 0, NORM_B32, prefix_mask);  // #3741
            }
        }
    }
}

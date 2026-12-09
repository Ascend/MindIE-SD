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

__aicore__ inline void normalize_key_moments(__ubuf__ float* moments, float inv_nt, float log2_scale)
{
    __VEC_SCOPE__
    {
        __ubuf__ float* view = (__ubuf__ float*)moments;  // #268
        vector_f32 load;  // #3654
        vlds(load, (__ubuf__ float*)view, 0, NORM);  // #3655
        vector_f32 mean;  // #3656
        vmuls(mean, load, (float)(inv_nt), pset_b8(PAT_ALL), MODE_ZEROING);  // #3657
        __ubuf__ float* view_1 = (__ubuf__ float*)((__ubuf__ uint8_t*)moments + (512));  // #272
        vector_f32 load_1;  // #3658
        vlds(load_1, (__ubuf__ float*)view_1, 0, NORM);  // #3659
        vector_f32 mul;  // #3660
        vmuls(mul, load_1, (float)(inv_nt), pset_b8(PAT_ALL), MODE_ZEROING);  // #3661
        vector_f32 mul_1;  // #3662
        vmul(mul_1, mean, mean, pset_b8(PAT_ALL), MODE_ZEROING);  // #3663
        vector_f32 sub;  // #3664
        vsub(sub, mul, mul_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #3665
        vector_f32 variance;  // #3666
        vmaxs(variance, sub, (float)(0.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #3667
        __ubuf__ float* view_2 = (__ubuf__ float*)moments;  // #279
        vector_f32 mul_2;  // #3668
        vmuls(mul_2, mean, (float)(log2_scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #3669
        vsts((vector_u32&)mul_2, (__ubuf__ uint32_t*)view_2, 0, NORM_B32, pset_b8(PAT_ALL));  // #3670
        __ubuf__ float* view_3 = (__ubuf__ float*)((__ubuf__ uint8_t*)moments + (512));  // #283
        vector_f32 mul_4;  // #3671
        vmuls(mul_4, variance, (float)(log2_scale * log2_scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #284 #3672
        vsts((vector_u32&)mul_4, (__ubuf__ uint32_t*)view_3, 0, NORM_B32, pset_b8(PAT_ALL));  // #3673
        __ubuf__ float* view_4 = (__ubuf__ float*)moments;  // #288
        vector_f32 load_2;  // #3674
        vlds(load_2, (__ubuf__ float*)(view_4 + (64)), 0, NORM);  // #3675
        vector_f32 mean_1;  // #3676
        vmuls(mean_1, load_2, (float)(inv_nt), pset_b8(PAT_ALL), MODE_ZEROING);  // #3677
        __ubuf__ float* view_5 = (__ubuf__ float*)((__ubuf__ uint8_t*)moments + (512));  // #292
        vector_f32 load_3;  // #3678
        vlds(load_3, (__ubuf__ float*)(view_5 + (64)), 0, NORM);  // #3679
        vector_f32 mul_5;  // #3680
        vmuls(mul_5, load_3, (float)(inv_nt), pset_b8(PAT_ALL), MODE_ZEROING);  // #3681
        vector_f32 mul_6;  // #3682
        vmul(mul_6, mean_1, mean_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #3683
        vector_f32 sub_1;  // #3684
        vsub(sub_1, mul_5, mul_6, pset_b8(PAT_ALL), MODE_ZEROING);  // #3685
        vector_f32 variance_1;  // #3686
        vmaxs(variance_1, sub_1, (float)(0.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #3687
        __ubuf__ float* view_6 = (__ubuf__ float*)moments;  // #299
        vector_f32 mul_7;  // #3688
        vmuls(mul_7, mean_1, (float)(log2_scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #3689
        vsts((vector_u32&)mul_7, (__ubuf__ uint32_t*)(view_6 + (64)), 0, NORM_B32, pset_b8(PAT_ALL));  // #3690
        __ubuf__ float* view_7 = (__ubuf__ float*)((__ubuf__ uint8_t*)moments + (512));  // #303
        vector_f32 mul_9;  // #3691
        vmuls(mul_9, variance_1, (float)(log2_scale * log2_scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #304 #3692
        vsts((vector_u32&)mul_9, (__ubuf__ uint32_t*)(view_7 + (64)), 0, NORM_B32, pset_b8(PAT_ALL));  // #3693
    }
}

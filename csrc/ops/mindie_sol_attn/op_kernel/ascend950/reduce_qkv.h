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

__aicore__ inline void reduce_qkv(__ubuf__ bfloat16_t* q, __ubuf__ bfloat16_t* k, __ubuf__ bfloat16_t* v, __ubuf__ float* q_bar, __ubuf__ float* kc_f32, __ubuf__ bfloat16_t* kc, __ubuf__ bfloat16_t* vc, int32_t rows, float inv_len)
{
    __VEC_SCOPE__
    {
        vector_f32 zero;  // #3542
        vbr(zero, (float)(0.0f));  // #3543
        vector_f32 k_sum_2_state;  // #5366
        vmov(k_sum_2_state, zero);  // #5367
        vector_f32 q_sum_2_state;  // #5368
        vmov(q_sum_2_state, zero);  // #5369
        vector_f32 v_sum_2_state;  // #5370
        vmov(v_sum_2_state, zero);  // #5371
        for (uint16_t row = 0; row < 64; row += 1) {  // #5378
            vector_f32& k_sum_carry = (vector_f32&)k_sum_2_state;  // #5372
            vector_f32& q_sum_carry = (vector_f32&)q_sum_2_state;  // #5373
            vector_f32& v_sum_carry = (vector_f32&)v_sum_2_state;  // #5374
            if (row < rows) {  // #95 #113
                __ubuf__ bfloat16_t* view = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)q + ((row * 256)));  // #98
                vector_f32 load_cast;  // #3544
                vector_bf16 load_cast_unpacked;  // #3545
                vlds(load_cast_unpacked, (__ubuf__ bfloat16_t*)view, 0, UNPK_B16);  // #3546
                vcvt(load_cast, load_cast_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);  // #3547
                vadd(q_sum_2_state, q_sum_carry, load_cast, pset_b8(PAT_ALL), MODE_ZEROING);  // #3549
                __ubuf__ bfloat16_t* view_1 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)k + ((row * 256)));  // #103
                vector_f32 load_cast_1;  // #3550
                vector_bf16 load_cast_1_unpacked;  // #3551
                vlds(load_cast_1_unpacked, (__ubuf__ bfloat16_t*)view_1, 0, UNPK_B16);  // #3552
                vcvt(load_cast_1, load_cast_1_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);  // #3553
                vadd(k_sum_2_state, k_sum_carry, load_cast_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #3555
                __ubuf__ bfloat16_t* view_2 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)v + ((row * 256)));  // #108
                vector_f32 load_cast_2;  // #3556
                vector_bf16 load_cast_2_unpacked;  // #3557
                vlds(load_cast_2_unpacked, (__ubuf__ bfloat16_t*)view_2, 0, UNPK_B16);  // #3558
                vcvt(load_cast_2, load_cast_2_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);  // #3559
                vadd(v_sum_2_state, v_sum_carry, load_cast_2, pset_b8(PAT_ALL), MODE_ZEROING);  // #3561
            }
        }
        vector_f32 k_sum_2;  // #5379
        vmov(k_sum_2, k_sum_2_state);  // #5380
        vector_f32 q_sum_2;  // #5381
        vmov(q_sum_2, q_sum_2_state);  // #5382
        vector_f32 v_sum_2;  // #5383
        vmov(v_sum_2, v_sum_2_state);  // #5384
        vector_f32 k_mean;  // #3562
        vmuls(k_mean, k_sum_2, (float)(inv_len), pset_b8(PAT_ALL), MODE_ZEROING);  // #3563
        vector_f32 mul;  // #3564
        vmuls(mul, q_sum_2, (float)(inv_len), pset_b8(PAT_ALL), MODE_ZEROING);  // #3565
        vsts((vector_u32&)mul, (__ubuf__ uint32_t*)q_bar, 0, NORM_B32, pset_b8(PAT_ALL));  // #3566
        vsts((vector_u32&)k_mean, (__ubuf__ uint32_t*)kc_f32, 0, NORM_B32, pset_b8(PAT_ALL));  // #3567
        vector_bf16 k_mean_narrowed;  // #3568
        vcvt(k_mean_narrowed, k_mean, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #3569
        vsts((vector_u16&)k_mean_narrowed, (__ubuf__ uint16_t*)kc, 0, PK_B32, pset_b8(PAT_ALL));  // #3570
        vector_bf16 v_sum_2_narrowed;  // #3571
        vcvt(v_sum_2_narrowed, v_sum_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #3572
        vsts((vector_u16&)v_sum_2_narrowed, (__ubuf__ uint16_t*)vc, 0, PK_B32, pset_b8(PAT_ALL));  // #3573
        vector_f32 k_sum_5_state;  // #5385
        vmov(k_sum_5_state, zero);  // #5386
        vector_f32 q_sum_5_state;  // #5387
        vmov(q_sum_5_state, zero);  // #5388
        vector_f32 v_sum_5_state;  // #5389
        vmov(v_sum_5_state, zero);  // #5390
        for (uint16_t row_1 = 0; row_1 < 64; row_1 += 1) {  // #5397
            vector_f32& k_sum_carry_1 = (vector_f32&)k_sum_5_state;  // #5391
            vector_f32& q_sum_carry_1 = (vector_f32&)q_sum_5_state;  // #5392
            vector_f32& v_sum_carry_1 = (vector_f32&)v_sum_5_state;  // #5393
            if (row_1 < rows) {  // #124 #142
                __ubuf__ bfloat16_t* view_3 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)q + ((row_1 * 256)));  // #127
                vector_f32 load_cast_3;  // #3574
                vector_bf16 load_cast_3_unpacked;  // #3575
                vlds(load_cast_3_unpacked, (__ubuf__ bfloat16_t*)(view_3 + (64)), 0, UNPK_B16);  // #3576
                vcvt(load_cast_3, load_cast_3_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);  // #3577
                vadd(q_sum_5_state, q_sum_carry_1, load_cast_3, pset_b8(PAT_ALL), MODE_ZEROING);  // #3579
                __ubuf__ bfloat16_t* view_4 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)k + ((row_1 * 256)));  // #132
                vector_f32 load_cast_4;  // #3580
                vector_bf16 load_cast_4_unpacked;  // #3581
                vlds(load_cast_4_unpacked, (__ubuf__ bfloat16_t*)(view_4 + (64)), 0, UNPK_B16);  // #3582
                vcvt(load_cast_4, load_cast_4_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);  // #3583
                vadd(k_sum_5_state, k_sum_carry_1, load_cast_4, pset_b8(PAT_ALL), MODE_ZEROING);  // #3585
                __ubuf__ bfloat16_t* view_5 = (__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*)v + ((row_1 * 256)));  // #137
                vector_f32 load_cast_5;  // #3586
                vector_bf16 load_cast_5_unpacked;  // #3587
                vlds(load_cast_5_unpacked, (__ubuf__ bfloat16_t*)(view_5 + (64)), 0, UNPK_B16);  // #3588
                vcvt(load_cast_5, load_cast_5_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING);  // #3589
                vadd(v_sum_5_state, v_sum_carry_1, load_cast_5, pset_b8(PAT_ALL), MODE_ZEROING);  // #3591
            }
        }
        vector_f32 k_sum_5;  // #5398
        vmov(k_sum_5, k_sum_5_state);  // #5399
        vector_f32 q_sum_5;  // #5400
        vmov(q_sum_5, q_sum_5_state);  // #5401
        vector_f32 v_sum_5;  // #5402
        vmov(v_sum_5, v_sum_5_state);  // #5403
        vector_f32 k_mean_1;  // #3592
        vmuls(k_mean_1, k_sum_5, (float)(inv_len), pset_b8(PAT_ALL), MODE_ZEROING);  // #3593
        vector_f32 mul_1;  // #3594
        vmuls(mul_1, q_sum_5, (float)(inv_len), pset_b8(PAT_ALL), MODE_ZEROING);  // #3595
        vsts((vector_u32&)mul_1, (__ubuf__ uint32_t*)(q_bar + (64)), 0, NORM_B32, pset_b8(PAT_ALL));  // #3596
        vsts((vector_u32&)k_mean_1, (__ubuf__ uint32_t*)(kc_f32 + (64)), 0, NORM_B32, pset_b8(PAT_ALL));  // #3597
        vector_bf16 k_mean_1_narrowed;  // #3598
        vcvt(k_mean_1_narrowed, k_mean_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #3599
        vsts((vector_u16&)k_mean_1_narrowed, (__ubuf__ uint16_t*)kc, 64, PK_B32, pset_b8(PAT_ALL));  // #3600
        vector_bf16 v_sum_5_narrowed;  // #3601
        vcvt(v_sum_5_narrowed, v_sum_5, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #3602
        vsts((vector_u16&)v_sum_5_narrowed, (__ubuf__ uint16_t*)vc, 64, PK_B32, pset_b8(PAT_ALL));  // #3603
    }
}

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

__aicore__ inline void zero_summaries(__ubuf__ float* kc_f32, __ubuf__ bfloat16_t* kc, __ubuf__ bfloat16_t* vc)
{
    __VEC_SCOPE__
    {
        vector_f32 zero;  // #3604
        vbr(zero, (float)(0.0f));  // #3605
        vsts((vector_u32&)zero, (__ubuf__ uint32_t*)kc_f32, 0, NORM_B32, pset_b8(PAT_ALL));  // #3606
        vector_bf16 zero_narrowed;  // #3607
        vcvt(zero_narrowed, zero, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #3608
        vsts((vector_u16&)zero_narrowed, (__ubuf__ uint16_t*)kc, 0, PK_B32, pset_b8(PAT_ALL));  // #3609
        vector_bf16 zero_narrowed_1;  // #3610
        vcvt(zero_narrowed_1, zero, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #3611
        vsts((vector_u16&)zero_narrowed_1, (__ubuf__ uint16_t*)vc, 0, PK_B32, pset_b8(PAT_ALL));  // #3612
        vsts((vector_u32&)zero, (__ubuf__ uint32_t*)(kc_f32 + (64)), 0, NORM_B32, pset_b8(PAT_ALL));  // #3613
        vector_bf16 zero_narrowed_2;  // #3614
        vcvt(zero_narrowed_2, zero, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #3615
        vsts((vector_u16&)zero_narrowed_2, (__ubuf__ uint16_t*)kc, 64, PK_B32, pset_b8(PAT_ALL));  // #3616
        vector_bf16 zero_narrowed_3;  // #3617
        vcvt(zero_narrowed_3, zero, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #3618
        vsts((vector_u16&)zero_narrowed_3, (__ubuf__ uint16_t*)vc, 64, PK_B32, pset_b8(PAT_ALL));  // #3619
    }
}

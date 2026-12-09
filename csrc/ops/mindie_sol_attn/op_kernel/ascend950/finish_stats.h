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

__aicore__ inline void finish_stats(__ubuf__ float* row_max, __ubuf__ float* row_sum, __ubuf__ float* inverse, __ubuf__ float* lse)
{
    __VEC_SCOPE__
    {
        vector_f32 denom;  // #5132
        vlds(denom, (__ubuf__ float*)row_sum, 0, NORM);  // #5133
        vector_f32 load;  // #5134
        vlds(load, (__ubuf__ float*)row_max, 0, NORM);  // #5135
        vector_f32 mul;  // #5136
        vmuls(mul, load, (float)(1.4426950216293335f), pset_b8(PAT_ALL), MODE_ZEROING);  // #5137
        vector_f32 log2_;  // #5138
        vln(log2_, denom, pset_b8(PAT_ALL), MODE_ZEROING);  // #5139
        vmuls(log2_, log2_, (float)(1.4426950408889634f), pset_b8(PAT_ALL), MODE_ZEROING);  // #5139
        vector_f32 add;  // #5140
        vadd(add, mul, log2_, pset_b8(PAT_ALL), MODE_ZEROING);  // #5141
        vsts((vector_u32&)add, (__ubuf__ uint32_t*)lse, 0, NORM_B32, pset_b8(PAT_ALL));  // #5142
        vector_f32 broadcast_1;  // #5143
        vbr(broadcast_1, (float)(1.0f));  // #5144
        vector_f32 div;  // #5145
        vdiv(div, broadcast_1, denom, pset_b8(PAT_ALL), MODE_ZEROING);  // #5146
        vsts((vector_u32&)div, (__ubuf__ uint32_t*)inverse, 0, NORM_B32, pset_b8(PAT_ALL));  // #5147
    }
}

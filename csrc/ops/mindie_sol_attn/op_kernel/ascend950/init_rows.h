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

__aicore__ inline void init_rows(__ubuf__ float* row_max, __ubuf__ float* row_sum)
{
    __VEC_SCOPE__
    {
        vector_f32 broadcast;  // #4150
        vbr(broadcast, (float)(-1.0000000150474662e+30f));  // #4151
        vsts((vector_u32&)broadcast, (__ubuf__ uint32_t*)row_max, 0, NORM_B32, pset_b8(PAT_ALL));  // #4152
        vector_f32 broadcast_1;  // #4153
        vbr(broadcast_1, (float)(0.0f));  // #4154
        vsts((vector_u32&)broadcast_1, (__ubuf__ uint32_t*)row_sum, 0, NORM_B32, pset_b8(PAT_ALL));  // #4155
    }
}

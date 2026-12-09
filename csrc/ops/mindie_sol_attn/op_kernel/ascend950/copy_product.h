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

__aicore__ inline void copy_product(__ubuf__ float* acc, __ubuf__ float* pv)
{
    __VEC_SCOPE__
    {
        for (uint16_t block = 0; block < 16; block += 1) {  // #5740
            const int32_t mul = block * 8;  // #3321
            const int32_t add = mul + 1;  // #3323
            __ubuf__ float* view = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((mul * 256)));  // #3325
            __ubuf__ float* view_1 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((mul * 256)));  // #3328
            vector_f32 load;  // #5290
            vlds(load, (__ubuf__ float*)view_1, 0, NORM);  // #5291
            vsts((vector_u32&)load, (__ubuf__ uint32_t*)view, 0, NORM_B32, pset_b8(PAT_ALL));  // #5292
            const int32_t add_2 = mul + 2;  // #3333
            __ubuf__ float* view_2 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add * 256)));  // #3335
            __ubuf__ float* view_3 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add * 256)));  // #3338
            vector_f32 load_1;  // #5293
            vlds(load_1, (__ubuf__ float*)view_3, 0, NORM);  // #5294
            vsts((vector_u32&)load_1, (__ubuf__ uint32_t*)view_2, 0, NORM_B32, pset_b8(PAT_ALL));  // #5295
            const int32_t add_4 = mul + 3;  // #3343
            __ubuf__ float* view_4 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_2 * 256)));  // #3345
            __ubuf__ float* view_5 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_2 * 256)));  // #3348
            vector_f32 load_2;  // #5296
            vlds(load_2, (__ubuf__ float*)view_5, 0, NORM);  // #5297
            vsts((vector_u32&)load_2, (__ubuf__ uint32_t*)view_4, 0, NORM_B32, pset_b8(PAT_ALL));  // #5298
            const int32_t add_6 = mul + 4;  // #3353
            __ubuf__ float* view_6 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_4 * 256)));  // #3355
            __ubuf__ float* view_7 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_4 * 256)));  // #3358
            vector_f32 load_3;  // #5299
            vlds(load_3, (__ubuf__ float*)view_7, 0, NORM);  // #5300
            vsts((vector_u32&)load_3, (__ubuf__ uint32_t*)view_6, 0, NORM_B32, pset_b8(PAT_ALL));  // #5301
            const int32_t add_8 = mul + 5;  // #3363
            __ubuf__ float* view_8 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_6 * 256)));  // #3365
            __ubuf__ float* view_9 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_6 * 256)));  // #3368
            vector_f32 load_4;  // #5302
            vlds(load_4, (__ubuf__ float*)view_9, 0, NORM);  // #5303
            vsts((vector_u32&)load_4, (__ubuf__ uint32_t*)view_8, 0, NORM_B32, pset_b8(PAT_ALL));  // #5304
            const int32_t add_10 = mul + 6;  // #3373
            __ubuf__ float* view_10 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_8 * 256)));  // #3375
            __ubuf__ float* view_11 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_8 * 256)));  // #3378
            vector_f32 load_5;  // #5305
            vlds(load_5, (__ubuf__ float*)view_11, 0, NORM);  // #5306
            vsts((vector_u32&)load_5, (__ubuf__ uint32_t*)view_10, 0, NORM_B32, pset_b8(PAT_ALL));  // #5307
            const int32_t add_12 = mul + 7;  // #3383
            __ubuf__ float* view_12 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_10 * 256)));  // #3385
            __ubuf__ float* view_13 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_10 * 256)));  // #3388
            vector_f32 load_6;  // #5308
            vlds(load_6, (__ubuf__ float*)view_13, 0, NORM);  // #5309
            vsts((vector_u32&)load_6, (__ubuf__ uint32_t*)view_12, 0, NORM_B32, pset_b8(PAT_ALL));  // #5310
            __ubuf__ float* view_14 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_12 * 256)));  // #3395
            __ubuf__ float* view_15 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_12 * 256)));  // #3398
            vector_f32 load_7;  // #5311
            vlds(load_7, (__ubuf__ float*)view_15, 0, NORM);  // #5312
            vsts((vector_u32&)load_7, (__ubuf__ uint32_t*)view_14, 0, NORM_B32, pset_b8(PAT_ALL));  // #5313
        }
        mem_bar(VST_VLD);  // #5314
    }
}

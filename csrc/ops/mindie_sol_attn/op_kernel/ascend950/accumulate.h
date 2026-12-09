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

__aicore__ inline void accumulate(__ubuf__ float* acc, __ubuf__ float* pv, __ubuf__ float* old_weight)
{
    __VEC_SCOPE__
    {
        vector_f32 weight;  // #5315
        vlds(weight, (__ubuf__ float*)old_weight, 0, NORM);  // #5316
        for (uint16_t block = 0; block < 16; block += 1) {  // #5741
            const int32_t mul = block * 8;  // #3406
            const int32_t add = mul + 1;  // #3408
            __ubuf__ float* view = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((mul * 256)));  // #3410
            vector_f32 value;  // #5317
            vlds(value, (__ubuf__ float*)view, 0, NORM);  // #5318
            __ubuf__ float* view_1 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((mul * 256)));  // #3414
            vector_f32 previous;  // #5319
            vlds(previous, (__ubuf__ float*)view_1, 0, NORM);  // #5320
            __ubuf__ float* view_2 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((mul * 256)));  // #3418
            vmadd(previous, weight, value, pset_b8(PAT_ALL), MODE_ZEROING);  // #5321
            vsts((vector_u32&)previous, (__ubuf__ uint32_t*)view_2, 0, NORM_B32, pset_b8(PAT_ALL));  // #5322
            const int32_t add_3 = mul + 2;  // #3423
            __ubuf__ float* view_3 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add * 256)));  // #3425
            vector_f32 value_1;  // #5323
            vlds(value_1, (__ubuf__ float*)view_3, 0, NORM);  // #5324
            __ubuf__ float* view_4 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add * 256)));  // #3429
            vector_f32 previous_1;  // #5325
            vlds(previous_1, (__ubuf__ float*)view_4, 0, NORM);  // #5326
            __ubuf__ float* view_5 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add * 256)));  // #3433
            vmadd(previous_1, weight, value_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #5327
            vsts((vector_u32&)previous_1, (__ubuf__ uint32_t*)view_5, 0, NORM_B32, pset_b8(PAT_ALL));  // #5328
            const int32_t add_6 = mul + 3;  // #3438
            __ubuf__ float* view_6 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_3 * 256)));  // #3440
            vector_f32 value_2;  // #5329
            vlds(value_2, (__ubuf__ float*)view_6, 0, NORM);  // #5330
            __ubuf__ float* view_7 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_3 * 256)));  // #3444
            vector_f32 previous_2;  // #5331
            vlds(previous_2, (__ubuf__ float*)view_7, 0, NORM);  // #5332
            __ubuf__ float* view_8 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_3 * 256)));  // #3448
            vmadd(previous_2, weight, value_2, pset_b8(PAT_ALL), MODE_ZEROING);  // #5333
            vsts((vector_u32&)previous_2, (__ubuf__ uint32_t*)view_8, 0, NORM_B32, pset_b8(PAT_ALL));  // #5334
            const int32_t add_9 = mul + 4;  // #3453
            __ubuf__ float* view_9 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_6 * 256)));  // #3455
            vector_f32 value_3;  // #5335
            vlds(value_3, (__ubuf__ float*)view_9, 0, NORM);  // #5336
            __ubuf__ float* view_10 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_6 * 256)));  // #3459
            vector_f32 previous_3;  // #5337
            vlds(previous_3, (__ubuf__ float*)view_10, 0, NORM);  // #5338
            __ubuf__ float* view_11 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_6 * 256)));  // #3463
            vmadd(previous_3, weight, value_3, pset_b8(PAT_ALL), MODE_ZEROING);  // #5339
            vsts((vector_u32&)previous_3, (__ubuf__ uint32_t*)view_11, 0, NORM_B32, pset_b8(PAT_ALL));  // #5340
            const int32_t add_12 = mul + 5;  // #3468
            __ubuf__ float* view_12 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_9 * 256)));  // #3470
            vector_f32 value_4;  // #5341
            vlds(value_4, (__ubuf__ float*)view_12, 0, NORM);  // #5342
            __ubuf__ float* view_13 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_9 * 256)));  // #3474
            vector_f32 previous_4;  // #5343
            vlds(previous_4, (__ubuf__ float*)view_13, 0, NORM);  // #5344
            __ubuf__ float* view_14 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_9 * 256)));  // #3478
            vmadd(previous_4, weight, value_4, pset_b8(PAT_ALL), MODE_ZEROING);  // #5345
            vsts((vector_u32&)previous_4, (__ubuf__ uint32_t*)view_14, 0, NORM_B32, pset_b8(PAT_ALL));  // #5346
            const int32_t add_15 = mul + 6;  // #3483
            __ubuf__ float* view_15 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_12 * 256)));  // #3485
            vector_f32 value_5;  // #5347
            vlds(value_5, (__ubuf__ float*)view_15, 0, NORM);  // #5348
            __ubuf__ float* view_16 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_12 * 256)));  // #3489
            vector_f32 previous_5;  // #5349
            vlds(previous_5, (__ubuf__ float*)view_16, 0, NORM);  // #5350
            __ubuf__ float* view_17 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_12 * 256)));  // #3493
            vmadd(previous_5, weight, value_5, pset_b8(PAT_ALL), MODE_ZEROING);  // #5351
            vsts((vector_u32&)previous_5, (__ubuf__ uint32_t*)view_17, 0, NORM_B32, pset_b8(PAT_ALL));  // #5352
            const int32_t add_18 = mul + 7;  // #3498
            __ubuf__ float* view_18 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_15 * 256)));  // #3500
            vector_f32 value_6;  // #5353
            vlds(value_6, (__ubuf__ float*)view_18, 0, NORM);  // #5354
            __ubuf__ float* view_19 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_15 * 256)));  // #3504
            vector_f32 previous_6;  // #5355
            vlds(previous_6, (__ubuf__ float*)view_19, 0, NORM);  // #5356
            __ubuf__ float* view_20 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_15 * 256)));  // #3508
            vmadd(previous_6, weight, value_6, pset_b8(PAT_ALL), MODE_ZEROING);  // #5357
            vsts((vector_u32&)previous_6, (__ubuf__ uint32_t*)view_20, 0, NORM_B32, pset_b8(PAT_ALL));  // #5358
            __ubuf__ float* view_21 = (__ubuf__ float*)((__ubuf__ uint8_t*)pv + ((add_18 * 256)));  // #3515
            vector_f32 value_7;  // #5359
            vlds(value_7, (__ubuf__ float*)view_21, 0, NORM);  // #5360
            __ubuf__ float* view_22 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_18 * 256)));  // #3519
            vector_f32 previous_7;  // #5361
            vlds(previous_7, (__ubuf__ float*)view_22, 0, NORM);  // #5362
            __ubuf__ float* view_23 = (__ubuf__ float*)((__ubuf__ uint8_t*)acc + ((add_18 * 256)));  // #3523
            vmadd(previous_7, weight, value_7, pset_b8(PAT_ALL), MODE_ZEROING);  // #5363
            vsts((vector_u32&)previous_7, (__ubuf__ uint32_t*)view_23, 0, NORM_B32, pset_b8(PAT_ALL));  // #5364
        }
        mem_bar(VST_VLD);  // #5365
    }
}

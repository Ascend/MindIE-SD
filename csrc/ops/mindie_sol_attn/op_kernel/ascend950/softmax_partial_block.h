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

__aicore__ inline void softmax_partial_block(__ubuf__ float* score, __ubuf__ float* adjusted, __ubuf__ float* row_max, __ubuf__ float* row_sum, __ubuf__ float* old_weight, __ubuf__ bfloat16_t* prob, float scale, int32_t valid)
{
    __VEC_SCOPE__
    {
        vector_f32 neg;  // #4328
        vbr(neg, (float)(-1.0000000150474662e+30f));  // #4329
        for (uint16_t block = 0; block < 16; block += 1) {  // #5549
            const int32_t mul = block * 4;  // #1346
            vector_f32 value_1_state;  // #5529
            if (mul < valid) {  // #1348 #1357
                __ubuf__ float* view = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((mul * 256)));  // #1351
                vector_f32 load;  // #4330
                vlds(load, (__ubuf__ float*)view, 0, NORM);  // #4331
                vector_f32 value;  // #4332
                vmuls(value, load, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4333
                vmov(value_1_state, value);  // #5530
            } else {
                vmov(value_1_state, neg);  // #5531
            }
            vector_f32 value_1;  // #5532
            vmov(value_1, value_1_state);  // #5533
            const int32_t add_1 = mul + 1;  // #1358
            __ubuf__ float* view_1 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((mul * 256)));  // #1360
            vsts((vector_u32&)value_1, (__ubuf__ uint32_t*)view_1, 0, NORM_B32, pset_b8(PAT_ALL));  // #4334
            vector_f32 value_3_state;  // #5534
            if (add_1 < valid) {  // #1364 #1373
                __ubuf__ float* view_2 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((add_1 * 256)));  // #1367
                vector_f32 load_1;  // #4335
                vlds(load_1, (__ubuf__ float*)view_2, 0, NORM);  // #4336
                vector_f32 value_2;  // #4337
                vmuls(value_2, load_1, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4338
                vmov(value_3_state, value_2);  // #5535
            } else {
                vmov(value_3_state, neg);  // #5536
            }
            vector_f32 value_3;  // #5537
            vmov(value_3, value_3_state);  // #5538
            const int32_t add_3 = mul + 2;  // #1374
            __ubuf__ float* view_3 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((add_1 * 256)));  // #1376
            vsts((vector_u32&)value_3, (__ubuf__ uint32_t*)view_3, 0, NORM_B32, pset_b8(PAT_ALL));  // #4339
            vector_f32 value_5_state;  // #5539
            if (add_3 < valid) {  // #1380 #1389
                __ubuf__ float* view_4 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((add_3 * 256)));  // #1383
                vector_f32 load_2;  // #4340
                vlds(load_2, (__ubuf__ float*)view_4, 0, NORM);  // #4341
                vector_f32 value_4;  // #4342
                vmuls(value_4, load_2, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4343
                vmov(value_5_state, value_4);  // #5540
            } else {
                vmov(value_5_state, neg);  // #5541
            }
            vector_f32 value_5;  // #5542
            vmov(value_5, value_5_state);  // #5543
            const int32_t add_5 = mul + 3;  // #1390
            __ubuf__ float* view_5 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((add_3 * 256)));  // #1392
            vsts((vector_u32&)value_5, (__ubuf__ uint32_t*)view_5, 0, NORM_B32, pset_b8(PAT_ALL));  // #4344
            vector_f32 value_7_state;  // #5544
            if (add_5 < valid) {  // #1396 #1405
                __ubuf__ float* view_6 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((add_5 * 256)));  // #1399
                vector_f32 load_3;  // #4345
                vlds(load_3, (__ubuf__ float*)view_6, 0, NORM);  // #4346
                vector_f32 value_6;  // #4347
                vmuls(value_6, load_3, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4348
                vmov(value_7_state, value_6);  // #5545
            } else {
                vmov(value_7_state, neg);  // #5546
            }
            vector_f32 value_7;  // #5547
            vmov(value_7, value_7_state);  // #5548
            __ubuf__ float* view_7 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((add_5 * 256)));  // #1408
            vsts((vector_u32&)value_7, (__ubuf__ uint32_t*)view_7, 0, NORM_B32, pset_b8(PAT_ALL));  // #4349
        }
        mem_bar(VST_VLD);  // #4350
        __ubuf__ float* view_8 = (__ubuf__ float*)adjusted;  // #1413
        __ubuf__ float* view_9 = (__ubuf__ float*)adjusted;  // #1414
        vector_f32 peak_seed;  // #4351
        vlds(peak_seed, (__ubuf__ float*)view_9, 0, NORM);  // #4352
        vector_f32 maxima_5_0_state;  // #5550
        vmov(maxima_5_0_state, peak_seed);  // #5551
        vector_f32 maxima_5_1_state;  // #5552
        vmov(maxima_5_1_state, peak_seed);  // #5553
        vector_f32 maxima_5_2_state;  // #5554
        vmov(maxima_5_2_state, peak_seed);  // #5555
        for (uint16_t block_1 = 0; block_1 < 16; block_1 += 1) {  // #5562
            vector_f32& maxima_carry_0 = (vector_f32&)maxima_5_0_state;  // #5558
            vector_f32& maxima_carry_1 = (vector_f32&)maxima_5_1_state;  // #5559
            vector_f32& maxima_carry_2 = (vector_f32&)maxima_5_2_state;  // #5560
            vector_f32& maxima_carry_3 = (vector_f32&)peak_seed;  // #5561
            const int32_t mul_4 = block_1 * 4;  // #1417
            __ubuf__ float* view_10 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((mul_4 * 256)));  // #1421
            vector_f32 value_8;  // #4353
            vlds(value_8, (__ubuf__ float*)view_10, 0, NORM);  // #4354
            vmax(maxima_5_0_state, maxima_carry_0, value_8, pset_b8(PAT_ALL), MODE_ZEROING);  // #4356
            __ubuf__ float* view_11 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + (((mul_4 + 1) * 256)));  // #1419 #1430
            vector_f32 value_9;  // #4357
            vlds(value_9, (__ubuf__ float*)view_11, 0, NORM);  // #4358
            vmax(maxima_5_1_state, maxima_carry_1, value_9, pset_b8(PAT_ALL), MODE_ZEROING);  // #4360
            __ubuf__ float* view_12 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + (((mul_4 + 2) * 256)));  // #1428 #1439
            vector_f32 value_10;  // #4361
            vlds(value_10, (__ubuf__ float*)view_12, 0, NORM);  // #4362
            vmax(maxima_5_2_state, maxima_carry_2, value_10, pset_b8(PAT_ALL), MODE_ZEROING);  // #4364
            __ubuf__ float* view_13 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + (((mul_4 + 3) * 256)));  // #1437 #1448
            vector_f32 value_11;  // #4365
            vlds(value_11, (__ubuf__ float*)view_13, 0, NORM);  // #4366
            vmax(peak_seed, maxima_carry_3, value_11, pset_b8(PAT_ALL), MODE_ZEROING);  // #4368
        }
        vector_f32 max_4;  // #4369
        vmax(max_4, maxima_5_0_state, maxima_5_1_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4370
        vector_f32 max_5;  // #4371
        vmax(max_5, maxima_5_2_state, peak_seed, pset_b8(PAT_ALL), MODE_ZEROING);  // #4372
        vector_f32 block_max;  // #4373
        vmax(block_max, max_4, max_5, pset_b8(PAT_ALL), MODE_ZEROING);  // #4374
        vector_f32 block_max_1;  // #4375
        vmuls(block_max_1, block_max, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4376
        vector_f32 prev_max;  // #4377
        vlds(prev_max, (__ubuf__ float*)row_max, 0, NORM);  // #4378
        vector_f32 new_max;  // #4379
        vmax(new_max, prev_max, block_max_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #4380
        vector_f32 rescale;  // #4381
        vexpdif(rescale, prev_max, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4382
        vector_f32 broadcast_5;  // #4383
        vbr(broadcast_5, (float)(0.0f));  // #4384
        vector_f32 broadcast_6;  // #4385
        vbr(broadcast_6, (float)(0.0f));  // #4386
        vector_f32 broadcast_7;  // #4387
        vbr(broadcast_7, (float)(0.0f));  // #4388
        vector_f32 broadcast_8;  // #4389
        vbr(broadcast_8, (float)(0.0f));  // #4390
        vector_f32 sums_5_0_state;  // #5563
        vmov(sums_5_0_state, broadcast_5);  // #5564
        vector_f32 sums_5_1_state;  // #5565
        vmov(sums_5_1_state, broadcast_6);  // #5566
        vector_f32 sums_5_2_state;  // #5567
        vmov(sums_5_2_state, broadcast_7);  // #5568
        vector_f32 sums_5_3_state;  // #5569
        vmov(sums_5_3_state, broadcast_8);  // #5570
        for (uint16_t block_2 = 0; block_2 < 8; block_2 += 1) {  // #5575
            vector_f32& sums_carry_0 = (vector_f32&)sums_5_0_state;  // #5571
            vector_f32& sums_carry_1 = (vector_f32&)sums_5_1_state;  // #5572
            vector_f32& sums_carry_2 = (vector_f32&)sums_5_2_state;  // #5573
            vector_f32& sums_carry_3 = (vector_f32&)sums_5_3_state;  // #5574
            const int32_t mul_8 = block_2 * 4;  // #1472
            __ubuf__ float* view_14 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((mul_8 * 256)));  // #1476
            vector_f32 load_4;  // #4391
            vlds(load_4, (__ubuf__ float*)view_14, 0, NORM);  // #4392
            vector_f32 s0;  // #4393
            vmuls(s0, load_4, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4394
            __ubuf__ float* view_15 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + (((mul_8 + 32) * 256)));  // #1480 #1484
            vector_f32 load_5;  // #4395
            vlds(load_5, (__ubuf__ float*)view_15, 0, NORM);  // #4396
            vector_f32 s1;  // #4397
            vmuls(s1, load_5, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4398
            vector_f32 lo;  // #4399
            vexpdif(lo, s0, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4400
            vector_f32 hi;  // #4401
            vexpdif(hi, s1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4402
            vector_f32 add_16;  // #4403
            vadd(add_16, lo, hi, pset_b8(PAT_ALL), MODE_ZEROING);  // #4404
            vadd(sums_5_0_state, sums_carry_0, add_16, pset_b8(PAT_ALL), MODE_ZEROING);  // #4406
            vector_bf16 lo_bf16;  // #4407
            vcvt(lo_bf16, lo, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4408
            vector_bf16 hi_bf16;  // #4409
            vcvt(hi_bf16, hi, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4410
            vector_bf16 deinterleave;  // #4411
            vector_bf16 deinterleave_1;  // #4412
            vdintlv((vector_u16&)deinterleave, (vector_u16&)deinterleave_1, (vector_u16&)lo_bf16, (vector_u16&)hi_bf16);  // #4413
            const int32_t mul_9 = block_2 * 64;  // #1497
            vsstb(deinterleave, (__ubuf__ bfloat16_t*)(prob + (mul_9)), (int32_t)((33) << 16), pset_b8(PAT_ALL));  // #4414
            __ubuf__ float* view_16 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + (((mul_8 + 1) * 256)));  // #1474 #1503
            vector_f32 load_6;  // #4415
            vlds(load_6, (__ubuf__ float*)view_16, 0, NORM);  // #4416
            vector_f32 s0_1;  // #4417
            vmuls(s0_1, load_6, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4418
            __ubuf__ float* view_17 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + (((mul_8 + 33) * 256)));  // #1482 #1511
            vector_f32 load_7;  // #4419
            vlds(load_7, (__ubuf__ float*)view_17, 0, NORM);  // #4420
            vector_f32 s1_1;  // #4421
            vmuls(s1_1, load_7, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4422
            vector_f32 lo_1;  // #4423
            vexpdif(lo_1, s0_1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4424
            vector_f32 hi_1;  // #4425
            vexpdif(hi_1, s1_1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4426
            vector_f32 add_22;  // #4427
            vadd(add_22, lo_1, hi_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #4428
            vadd(sums_5_1_state, sums_carry_1, add_22, pset_b8(PAT_ALL), MODE_ZEROING);  // #4430
            vector_bf16 lo_bf16_1;  // #4431
            vcvt(lo_bf16_1, lo_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4432
            vector_bf16 hi_bf16_1;  // #4433
            vcvt(hi_bf16_1, hi_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4434
            vector_bf16 deinterleave_2;  // #4435
            vector_bf16 deinterleave_3;  // #4436
            vdintlv((vector_u16&)deinterleave_2, (vector_u16&)deinterleave_3, (vector_u16&)lo_bf16_1, (vector_u16&)hi_bf16_1);  // #4437
            const int32_t mul_11 = mul_9 + 16;  // #1524
            vsstb(deinterleave_2, (__ubuf__ bfloat16_t*)(prob + (mul_11)), (int32_t)((33) << 16), pset_b8(PAT_ALL));  // #4438
            __ubuf__ float* view_18 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + (((mul_8 + 2) * 256)));  // #1501 #1530
            vector_f32 load_8;  // #4439
            vlds(load_8, (__ubuf__ float*)view_18, 0, NORM);  // #4440
            vector_f32 s0_2;  // #4441
            vmuls(s0_2, load_8, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4442
            __ubuf__ float* view_19 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + (((mul_8 + 34) * 256)));  // #1509 #1538
            vector_f32 load_9;  // #4443
            vlds(load_9, (__ubuf__ float*)view_19, 0, NORM);  // #4444
            vector_f32 s1_2;  // #4445
            vmuls(s1_2, load_9, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4446
            vector_f32 lo_2;  // #4447
            vexpdif(lo_2, s0_2, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4448
            vector_f32 hi_2;  // #4449
            vexpdif(hi_2, s1_2, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4450
            vector_f32 add_28;  // #4451
            vadd(add_28, lo_2, hi_2, pset_b8(PAT_ALL), MODE_ZEROING);  // #4452
            vadd(sums_5_2_state, sums_carry_2, add_28, pset_b8(PAT_ALL), MODE_ZEROING);  // #4454
            vector_bf16 lo_bf16_2;  // #4455
            vcvt(lo_bf16_2, lo_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4456
            vector_bf16 hi_bf16_2;  // #4457
            vcvt(hi_bf16_2, hi_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4458
            vector_bf16 deinterleave_4;  // #4459
            vector_bf16 deinterleave_5;  // #4460
            vdintlv((vector_u16&)deinterleave_4, (vector_u16&)deinterleave_5, (vector_u16&)lo_bf16_2, (vector_u16&)hi_bf16_2);  // #4461
            const int32_t mul_13 = mul_9 + 32;  // #1551
            vsstb(deinterleave_4, (__ubuf__ bfloat16_t*)(prob + (mul_13)), (int32_t)((33) << 16), pset_b8(PAT_ALL));  // #4462
            __ubuf__ float* view_20 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + (((mul_8 + 3) * 256)));  // #1528 #1557
            vector_f32 load_10;  // #4463
            vlds(load_10, (__ubuf__ float*)view_20, 0, NORM);  // #4464
            vector_f32 s0_3;  // #4465
            vmuls(s0_3, load_10, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4466
            __ubuf__ float* view_21 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + (((mul_8 + 35) * 256)));  // #1536 #1565
            vector_f32 load_11;  // #4467
            vlds(load_11, (__ubuf__ float*)view_21, 0, NORM);  // #4468
            vector_f32 s1_3;  // #4469
            vmuls(s1_3, load_11, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4470
            vector_f32 lo_3;  // #4471
            vexpdif(lo_3, s0_3, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4472
            vector_f32 hi_3;  // #4473
            vexpdif(hi_3, s1_3, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4474
            vector_f32 add_34;  // #4475
            vadd(add_34, lo_3, hi_3, pset_b8(PAT_ALL), MODE_ZEROING);  // #4476
            vadd(sums_5_3_state, sums_carry_3, add_34, pset_b8(PAT_ALL), MODE_ZEROING);  // #4478
            vector_bf16 lo_bf16_3;  // #4479
            vcvt(lo_bf16_3, lo_3, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4480
            vector_bf16 hi_bf16_3;  // #4481
            vcvt(hi_bf16_3, hi_3, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4482
            vector_bf16 deinterleave_6;  // #4483
            vector_bf16 deinterleave_7;  // #4484
            vdintlv((vector_u16&)deinterleave_6, (vector_u16&)deinterleave_7, (vector_u16&)lo_bf16_3, (vector_u16&)hi_bf16_3);  // #4485
            const int32_t mul_15 = mul_9 + 48;  // #1578
            vsstb(deinterleave_6, (__ubuf__ bfloat16_t*)(prob + (mul_15)), (int32_t)((33) << 16), pset_b8(PAT_ALL));  // #4486
        }
        vsts((vector_u32&)new_max, (__ubuf__ uint32_t*)row_max, 0, NORM_B32, pset_b8(PAT_ALL));  // #4487
        vector_f32 load_12;  // #4488
        vlds(load_12, (__ubuf__ float*)view_8, 0, NORM);  // #4489
        vector_f32 mul_16;  // #4490
        vmuls(mul_16, load_12, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4491
        vector_f32 tail_prob;  // #4492
        vexpdif(tail_prob, mul_16, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4493
        vector_f32 add_36;  // #4494
        vadd(add_36, sums_5_0_state, sums_5_1_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4495
        vector_f32 add_37;  // #4496
        vadd(add_37, sums_5_2_state, sums_5_3_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4497
        vector_f32 add_38;  // #4498
        vadd(add_38, add_36, add_37, pset_b8(PAT_ALL), MODE_ZEROING);  // #4499
        vector_f32 mul_17;  // #4500
        vmuls(mul_17, add_38, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4501
        vector_f32 mul_18;  // #4502
        vmuls(mul_18, tail_prob, (float)(0.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4503
        vector_f32 block_sum;  // #4504
        vadd(block_sum, mul_17, mul_18, pset_b8(PAT_ALL), MODE_ZEROING);  // #4505
        vector_f32 load_13;  // #4506
        vlds(load_13, (__ubuf__ float*)row_sum, 0, NORM);  // #4507
        vector_f32 mul_19;  // #4508
        vmul(mul_19, load_13, rescale, pset_b8(PAT_ALL), MODE_ZEROING);  // #4509
        vector_f32 add_39;  // #4510
        vadd(add_39, mul_19, block_sum, pset_b8(PAT_ALL), MODE_ZEROING);  // #4511
        vsts((vector_u32&)add_39, (__ubuf__ uint32_t*)row_sum, 0, NORM_B32, pset_b8(PAT_ALL));  // #4512
        vsts((vector_u32&)rescale, (__ubuf__ uint32_t*)old_weight, 0, NORM_B32, pset_b8(PAT_ALL));  // #4513
        mem_bar(VST_VLD);  // #4514
    }
}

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

__aicore__ inline void softmax_ascending(__ubuf__ float* score, __ubuf__ float* row_max, __ubuf__ float* row_sum, __ubuf__ float* old_weight, __ubuf__ bfloat16_t* prob, __ubuf__ float* tail_score, float scale, float length)
{
    __VEC_SCOPE__
    {
        __ubuf__ float* view = (__ubuf__ float*)score;  // #1871
        vector_f32 peak_seed;  // #4533
        vlds(peak_seed, (__ubuf__ float*)view, 0, NORM);  // #4534
        vector_f32 maxima_5_0_state;  // #5578
        vmov(maxima_5_0_state, peak_seed);  // #5579
        vector_f32 maxima_5_1_state;  // #5580
        vmov(maxima_5_1_state, peak_seed);  // #5581
        vector_f32 maxima_5_2_state;  // #5582
        vmov(maxima_5_2_state, peak_seed);  // #5583
        for (uint16_t block = 0; block < 32; block += 1) {  // #5590
            vector_f32& maxima_carry_0 = (vector_f32&)maxima_5_0_state;  // #5586
            vector_f32& maxima_carry_1 = (vector_f32&)maxima_5_1_state;  // #5587
            vector_f32& maxima_carry_2 = (vector_f32&)maxima_5_2_state;  // #5588
            vector_f32& maxima_carry_3 = (vector_f32&)peak_seed;  // #5589
            const int32_t mul = block * 4;  // #1874
            __ubuf__ float* view_1 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((mul * 256)));  // #1878
            vector_f32 value;  // #4535
            vlds(value, (__ubuf__ float*)view_1, 0, NORM);  // #4536
            vmax(maxima_5_0_state, maxima_carry_0, value, pset_b8(PAT_ALL), MODE_ZEROING);  // #4538
            __ubuf__ float* view_2 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul + 1) * 256)));  // #1876 #1887
            vector_f32 value_1;  // #4539
            vlds(value_1, (__ubuf__ float*)view_2, 0, NORM);  // #4540
            vmax(maxima_5_1_state, maxima_carry_1, value_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #4542
            __ubuf__ float* view_3 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul + 2) * 256)));  // #1885 #1896
            vector_f32 value_2;  // #4543
            vlds(value_2, (__ubuf__ float*)view_3, 0, NORM);  // #4544
            vmax(maxima_5_2_state, maxima_carry_2, value_2, pset_b8(PAT_ALL), MODE_ZEROING);  // #4546
            __ubuf__ float* view_4 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul + 3) * 256)));  // #1894 #1905
            vector_f32 value_3;  // #4547
            vlds(value_3, (__ubuf__ float*)view_4, 0, NORM);  // #4548
            vmax(peak_seed, maxima_carry_3, value_3, pset_b8(PAT_ALL), MODE_ZEROING);  // #4550
        }
        vector_f32 max_4;  // #4551
        vmax(max_4, maxima_5_0_state, maxima_5_1_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4552
        vector_f32 max_5;  // #4553
        vmax(max_5, maxima_5_2_state, peak_seed, pset_b8(PAT_ALL), MODE_ZEROING);  // #4554
        vector_f32 block_max;  // #4555
        vmax(block_max, max_4, max_5, pset_b8(PAT_ALL), MODE_ZEROING);  // #4556
        vector_f32 block_max_1;  // #4557
        vmuls(block_max_1, block_max, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4558
        vector_f32 prev_max;  // #4559
        vlds(prev_max, (__ubuf__ float*)row_max, 0, NORM);  // #4560
        vector_f32 new_max;  // #4561
        vmax(new_max, prev_max, block_max_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #4562
        vector_f32 rescale;  // #4563
        vexpdif(rescale, prev_max, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4564
        vector_f32 broadcast_1;  // #4565
        vbr(broadcast_1, (float)(0.0f));  // #4566
        vector_f32 broadcast_2;  // #4567
        vbr(broadcast_2, (float)(0.0f));  // #4568
        vector_f32 broadcast_3;  // #4569
        vbr(broadcast_3, (float)(0.0f));  // #4570
        vector_f32 broadcast_4;  // #4571
        vbr(broadcast_4, (float)(0.0f));  // #4572
        vector_f32 sums_5_0_state;  // #5591
        vmov(sums_5_0_state, broadcast_1);  // #5592
        vector_f32 sums_5_1_state;  // #5593
        vmov(sums_5_1_state, broadcast_2);  // #5594
        vector_f32 sums_5_2_state;  // #5595
        vmov(sums_5_2_state, broadcast_3);  // #5596
        vector_f32 sums_5_3_state;  // #5597
        vmov(sums_5_3_state, broadcast_4);  // #5598
        for (uint16_t block_1 = 0; block_1 < 16; block_1 += 1) {  // #5603
            vector_f32& sums_carry_0 = (vector_f32&)sums_5_0_state;  // #5599
            vector_f32& sums_carry_1 = (vector_f32&)sums_5_1_state;  // #5600
            vector_f32& sums_carry_2 = (vector_f32&)sums_5_2_state;  // #5601
            vector_f32& sums_carry_3 = (vector_f32&)sums_5_3_state;  // #5602
            const int32_t mul_4 = block_1 * 4;  // #1929
            __ubuf__ float* view_5 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((mul_4 * 256)));  // #1933
            vector_f32 load;  // #4573
            vlds(load, (__ubuf__ float*)view_5, 0, NORM);  // #4574
            vector_f32 s0;  // #4575
            vmuls(s0, load, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4576
            __ubuf__ float* view_6 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 64) * 256)));  // #1937 #1941
            vector_f32 load_1;  // #4577
            vlds(load_1, (__ubuf__ float*)view_6, 0, NORM);  // #4578
            vector_f32 s1;  // #4579
            vmuls(s1, load_1, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4580
            vector_f32 lo;  // #4581
            vexpdif(lo, s0, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4582
            vector_f32 hi;  // #4583
            vexpdif(hi, s1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4584
            vector_f32 add_8;  // #4585
            vadd(add_8, lo, hi, pset_b8(PAT_ALL), MODE_ZEROING);  // #4586
            vadd(sums_5_0_state, sums_carry_0, add_8, pset_b8(PAT_ALL), MODE_ZEROING);  // #4588
            vector_bf16 lo_bf16;  // #4589
            vcvt(lo_bf16, lo, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4590
            vector_bf16 hi_bf16;  // #4591
            vcvt(hi_bf16, hi, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4592
            vector_bf16 deinterleave;  // #4593
            vector_bf16 deinterleave_1;  // #4594
            vdintlv((vector_u16&)deinterleave, (vector_u16&)deinterleave_1, (vector_u16&)lo_bf16, (vector_u16&)hi_bf16);  // #4595
            const int32_t mul_5 = block_1 * 64;  // #1954
            vsstb(deinterleave, (__ubuf__ bfloat16_t*)(prob + (mul_5)), (int32_t)((65) << 16), pset_b8(PAT_ALL));  // #4596
            __ubuf__ float* view_7 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 1) * 256)));  // #1931 #1960
            vector_f32 load_2;  // #4597
            vlds(load_2, (__ubuf__ float*)view_7, 0, NORM);  // #4598
            vector_f32 s0_1;  // #4599
            vmuls(s0_1, load_2, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4600
            __ubuf__ float* view_8 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 65) * 256)));  // #1939 #1968
            vector_f32 load_3;  // #4601
            vlds(load_3, (__ubuf__ float*)view_8, 0, NORM);  // #4602
            vector_f32 s1_1;  // #4603
            vmuls(s1_1, load_3, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4604
            vector_f32 lo_1;  // #4605
            vexpdif(lo_1, s0_1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4606
            vector_f32 hi_1;  // #4607
            vexpdif(hi_1, s1_1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4608
            vector_f32 add_14;  // #4609
            vadd(add_14, lo_1, hi_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #4610
            vadd(sums_5_1_state, sums_carry_1, add_14, pset_b8(PAT_ALL), MODE_ZEROING);  // #4612
            vector_bf16 lo_bf16_1;  // #4613
            vcvt(lo_bf16_1, lo_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4614
            vector_bf16 hi_bf16_1;  // #4615
            vcvt(hi_bf16_1, hi_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4616
            vector_bf16 deinterleave_2;  // #4617
            vector_bf16 deinterleave_3;  // #4618
            vdintlv((vector_u16&)deinterleave_2, (vector_u16&)deinterleave_3, (vector_u16&)lo_bf16_1, (vector_u16&)hi_bf16_1);  // #4619
            const int32_t mul_7 = mul_5 + 16;  // #1981
            vsstb(deinterleave_2, (__ubuf__ bfloat16_t*)(prob + (mul_7)), (int32_t)((65) << 16), pset_b8(PAT_ALL));  // #4620
            __ubuf__ float* view_9 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 2) * 256)));  // #1958 #1987
            vector_f32 load_4;  // #4621
            vlds(load_4, (__ubuf__ float*)view_9, 0, NORM);  // #4622
            vector_f32 s0_2;  // #4623
            vmuls(s0_2, load_4, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4624
            __ubuf__ float* view_10 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 66) * 256)));  // #1966 #1995
            vector_f32 load_5;  // #4625
            vlds(load_5, (__ubuf__ float*)view_10, 0, NORM);  // #4626
            vector_f32 s1_2;  // #4627
            vmuls(s1_2, load_5, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4628
            vector_f32 lo_2;  // #4629
            vexpdif(lo_2, s0_2, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4630
            vector_f32 hi_2;  // #4631
            vexpdif(hi_2, s1_2, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4632
            vector_f32 add_20;  // #4633
            vadd(add_20, lo_2, hi_2, pset_b8(PAT_ALL), MODE_ZEROING);  // #4634
            vadd(sums_5_2_state, sums_carry_2, add_20, pset_b8(PAT_ALL), MODE_ZEROING);  // #4636
            vector_bf16 lo_bf16_2;  // #4637
            vcvt(lo_bf16_2, lo_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4638
            vector_bf16 hi_bf16_2;  // #4639
            vcvt(hi_bf16_2, hi_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4640
            vector_bf16 deinterleave_4;  // #4641
            vector_bf16 deinterleave_5;  // #4642
            vdintlv((vector_u16&)deinterleave_4, (vector_u16&)deinterleave_5, (vector_u16&)lo_bf16_2, (vector_u16&)hi_bf16_2);  // #4643
            const int32_t mul_9 = mul_5 + 32;  // #2008
            vsstb(deinterleave_4, (__ubuf__ bfloat16_t*)(prob + (mul_9)), (int32_t)((65) << 16), pset_b8(PAT_ALL));  // #4644
            __ubuf__ float* view_11 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 3) * 256)));  // #1985 #2014
            vector_f32 load_6;  // #4645
            vlds(load_6, (__ubuf__ float*)view_11, 0, NORM);  // #4646
            vector_f32 s0_3;  // #4647
            vmuls(s0_3, load_6, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4648
            __ubuf__ float* view_12 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 67) * 256)));  // #1993 #2022
            vector_f32 load_7;  // #4649
            vlds(load_7, (__ubuf__ float*)view_12, 0, NORM);  // #4650
            vector_f32 s1_3;  // #4651
            vmuls(s1_3, load_7, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4652
            vector_f32 lo_3;  // #4653
            vexpdif(lo_3, s0_3, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4654
            vector_f32 hi_3;  // #4655
            vexpdif(hi_3, s1_3, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4656
            vector_f32 add_26;  // #4657
            vadd(add_26, lo_3, hi_3, pset_b8(PAT_ALL), MODE_ZEROING);  // #4658
            vadd(sums_5_3_state, sums_carry_3, add_26, pset_b8(PAT_ALL), MODE_ZEROING);  // #4660
            vector_bf16 lo_bf16_3;  // #4661
            vcvt(lo_bf16_3, lo_3, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4662
            vector_bf16 hi_bf16_3;  // #4663
            vcvt(hi_bf16_3, hi_3, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4664
            vector_bf16 deinterleave_6;  // #4665
            vector_bf16 deinterleave_7;  // #4666
            vdintlv((vector_u16&)deinterleave_6, (vector_u16&)deinterleave_7, (vector_u16&)lo_bf16_3, (vector_u16&)hi_bf16_3);  // #4667
            const int32_t mul_11 = mul_5 + 48;  // #2035
            vsstb(deinterleave_6, (__ubuf__ bfloat16_t*)(prob + (mul_11)), (int32_t)((65) << 16), pset_b8(PAT_ALL));  // #4668
        }
        vsts((vector_u32&)new_max, (__ubuf__ uint32_t*)row_max, 0, NORM_B32, pset_b8(PAT_ALL));  // #4669
        vector_f32 load_8;  // #4670
        vlds(load_8, (__ubuf__ float*)tail_score, 0, NORM);  // #4671
        vector_f32 mul_12;  // #4672
        vmuls(mul_12, load_8, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4673
        vector_f32 tail_prob;  // #4674
        vexpdif(tail_prob, mul_12, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4675
        vector_f32 add_28;  // #4676
        vadd(add_28, sums_5_0_state, sums_5_1_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4677
        vector_f32 add_29;  // #4678
        vadd(add_29, sums_5_2_state, sums_5_3_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4679
        vector_f32 add_30;  // #4680
        vadd(add_30, add_28, add_29, pset_b8(PAT_ALL), MODE_ZEROING);  // #4681
        vector_f32 mul_13;  // #4682
        vmuls(mul_13, add_30, (float)(length), pset_b8(PAT_ALL), MODE_ZEROING);  // #4683
        vector_f32 mul_14;  // #4684
        vmuls(mul_14, tail_prob, (float)(0.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4685
        vector_f32 block_sum;  // #4686
        vadd(block_sum, mul_13, mul_14, pset_b8(PAT_ALL), MODE_ZEROING);  // #4687
        vector_f32 load_9;  // #4688
        vlds(load_9, (__ubuf__ float*)row_sum, 0, NORM);  // #4689
        vector_f32 mul_15;  // #4690
        vmul(mul_15, load_9, rescale, pset_b8(PAT_ALL), MODE_ZEROING);  // #4691
        vector_f32 add_31;  // #4692
        vadd(add_31, mul_15, block_sum, pset_b8(PAT_ALL), MODE_ZEROING);  // #4693
        vsts((vector_u32&)add_31, (__ubuf__ uint32_t*)row_sum, 0, NORM_B32, pset_b8(PAT_ALL));  // #4694
        vsts((vector_u32&)rescale, (__ubuf__ uint32_t*)old_weight, 0, NORM_B32, pset_b8(PAT_ALL));  // #4695
        mem_bar(VST_VLD);  // #4696
    }
}

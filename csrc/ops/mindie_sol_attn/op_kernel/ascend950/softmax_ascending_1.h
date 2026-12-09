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

__aicore__ inline void softmax_ascending_1(__ubuf__ float* score, __ubuf__ float* row_max, __ubuf__ float* row_sum, __ubuf__ float* old_weight, __ubuf__ bfloat16_t* prob, __ubuf__ float* tail_score, float length, float tail_delta)
{
    __VEC_SCOPE__
    {
        __ubuf__ float* view = (__ubuf__ float*)score;  // #2446
        vector_f32 peak_seed;  // #4796
        vlds(peak_seed, (__ubuf__ float*)view, 0, NORM);  // #4797
        vector_f32 maxima_5_0_state;  // #5686
        vmov(maxima_5_0_state, peak_seed);  // #5687
        vector_f32 maxima_5_1_state;  // #5688
        vmov(maxima_5_1_state, peak_seed);  // #5689
        vector_f32 maxima_5_2_state;  // #5690
        vmov(maxima_5_2_state, peak_seed);  // #5691
        for (uint16_t block = 0; block < 32; block += 1) {  // #5698
            vector_f32& maxima_carry_0 = (vector_f32&)maxima_5_0_state;  // #5694
            vector_f32& maxima_carry_1 = (vector_f32&)maxima_5_1_state;  // #5695
            vector_f32& maxima_carry_2 = (vector_f32&)maxima_5_2_state;  // #5696
            vector_f32& maxima_carry_3 = (vector_f32&)peak_seed;  // #5697
            const int32_t mul = block * 4;  // #2449
            __ubuf__ float* view_1 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((mul * 256)));  // #2453
            vector_f32 value;  // #4798
            vlds(value, (__ubuf__ float*)view_1, 0, NORM);  // #4799
            vmax(maxima_5_0_state, maxima_carry_0, value, pset_b8(PAT_ALL), MODE_ZEROING);  // #4801
            __ubuf__ float* view_2 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul + 1) * 256)));  // #2451 #2462
            vector_f32 value_1;  // #4802
            vlds(value_1, (__ubuf__ float*)view_2, 0, NORM);  // #4803
            vmax(maxima_5_1_state, maxima_carry_1, value_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #4805
            __ubuf__ float* view_3 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul + 2) * 256)));  // #2460 #2471
            vector_f32 value_2;  // #4806
            vlds(value_2, (__ubuf__ float*)view_3, 0, NORM);  // #4807
            vmax(maxima_5_2_state, maxima_carry_2, value_2, pset_b8(PAT_ALL), MODE_ZEROING);  // #4809
            __ubuf__ float* view_4 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul + 3) * 256)));  // #2469 #2480
            vector_f32 value_3;  // #4810
            vlds(value_3, (__ubuf__ float*)view_4, 0, NORM);  // #4811
            vmax(peak_seed, maxima_carry_3, value_3, pset_b8(PAT_ALL), MODE_ZEROING);  // #4813
        }
        vector_f32 max_4;  // #4814
        vmax(max_4, maxima_5_0_state, maxima_5_1_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4815
        vector_f32 max_5;  // #4816
        vmax(max_5, maxima_5_2_state, peak_seed, pset_b8(PAT_ALL), MODE_ZEROING);  // #4817
        vector_f32 block_max;  // #4818
        vmax(block_max, max_4, max_5, pset_b8(PAT_ALL), MODE_ZEROING);  // #4819
        vector_f32 block_max_1;  // #4820
        vmuls(block_max_1, block_max, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4821
        vector_f32 prev_max;  // #4822
        vlds(prev_max, (__ubuf__ float*)row_max, 0, NORM);  // #4823
        vector_f32 new_max;  // #4824
        vmax(new_max, prev_max, block_max_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #4825
        vector_f32 rescale;  // #4826
        vexpdif(rescale, prev_max, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4827
        vector_f32 broadcast_1;  // #4828
        vbr(broadcast_1, (float)(0.0f));  // #4829
        vector_f32 broadcast_2;  // #4830
        vbr(broadcast_2, (float)(0.0f));  // #4831
        vector_f32 broadcast_3;  // #4832
        vbr(broadcast_3, (float)(0.0f));  // #4833
        vector_f32 broadcast_4;  // #4834
        vbr(broadcast_4, (float)(0.0f));  // #4835
        vector_f32 sums_5_0_state;  // #5699
        vmov(sums_5_0_state, broadcast_1);  // #5700
        vector_f32 sums_5_1_state;  // #5701
        vmov(sums_5_1_state, broadcast_2);  // #5702
        vector_f32 sums_5_2_state;  // #5703
        vmov(sums_5_2_state, broadcast_3);  // #5704
        vector_f32 sums_5_3_state;  // #5705
        vmov(sums_5_3_state, broadcast_4);  // #5706
        for (uint16_t block_1 = 0; block_1 < 16; block_1 += 1) {  // #5711
            vector_f32& sums_carry_0 = (vector_f32&)sums_5_0_state;  // #5707
            vector_f32& sums_carry_1 = (vector_f32&)sums_5_1_state;  // #5708
            vector_f32& sums_carry_2 = (vector_f32&)sums_5_2_state;  // #5709
            vector_f32& sums_carry_3 = (vector_f32&)sums_5_3_state;  // #5710
            const int32_t mul_4 = block_1 * 4;  // #2504
            __ubuf__ float* view_5 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((mul_4 * 256)));  // #2508
            vector_f32 load;  // #4836
            vlds(load, (__ubuf__ float*)view_5, 0, NORM);  // #4837
            vector_f32 s0;  // #4838
            vmuls(s0, load, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4839
            __ubuf__ float* view_6 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 64) * 256)));  // #2512 #2516
            vector_f32 load_1;  // #4840
            vlds(load_1, (__ubuf__ float*)view_6, 0, NORM);  // #4841
            vector_f32 s1;  // #4842
            vmuls(s1, load_1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4843
            vector_f32 lo;  // #4844
            vexpdif(lo, s0, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4845
            vector_f32 hi;  // #4846
            vexpdif(hi, s1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4847
            vector_f32 add_8;  // #4848
            vadd(add_8, lo, hi, pset_b8(PAT_ALL), MODE_ZEROING);  // #4849
            vadd(sums_5_0_state, sums_carry_0, add_8, pset_b8(PAT_ALL), MODE_ZEROING);  // #4851
            vector_bf16 lo_bf16;  // #4852
            vcvt(lo_bf16, lo, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4853
            vector_bf16 hi_bf16;  // #4854
            vcvt(hi_bf16, hi, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4855
            vector_bf16 deinterleave;  // #4856
            vector_bf16 deinterleave_1;  // #4857
            vdintlv((vector_u16&)deinterleave, (vector_u16&)deinterleave_1, (vector_u16&)lo_bf16, (vector_u16&)hi_bf16);  // #4858
            const int32_t mul_5 = block_1 * 64;  // #2529
            vsstb(deinterleave, (__ubuf__ bfloat16_t*)(prob + (mul_5)), (int32_t)((65) << 16), pset_b8(PAT_ALL));  // #4859
            __ubuf__ float* view_7 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 1) * 256)));  // #2506 #2535
            vector_f32 load_2;  // #4860
            vlds(load_2, (__ubuf__ float*)view_7, 0, NORM);  // #4861
            vector_f32 s0_1;  // #4862
            vmuls(s0_1, load_2, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4863
            __ubuf__ float* view_8 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 65) * 256)));  // #2514 #2543
            vector_f32 load_3;  // #4864
            vlds(load_3, (__ubuf__ float*)view_8, 0, NORM);  // #4865
            vector_f32 s1_1;  // #4866
            vmuls(s1_1, load_3, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4867
            vector_f32 lo_1;  // #4868
            vexpdif(lo_1, s0_1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4869
            vector_f32 hi_1;  // #4870
            vexpdif(hi_1, s1_1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4871
            vector_f32 add_14;  // #4872
            vadd(add_14, lo_1, hi_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #4873
            vadd(sums_5_1_state, sums_carry_1, add_14, pset_b8(PAT_ALL), MODE_ZEROING);  // #4875
            vector_bf16 lo_bf16_1;  // #4876
            vcvt(lo_bf16_1, lo_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4877
            vector_bf16 hi_bf16_1;  // #4878
            vcvt(hi_bf16_1, hi_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4879
            vector_bf16 deinterleave_2;  // #4880
            vector_bf16 deinterleave_3;  // #4881
            vdintlv((vector_u16&)deinterleave_2, (vector_u16&)deinterleave_3, (vector_u16&)lo_bf16_1, (vector_u16&)hi_bf16_1);  // #4882
            const int32_t mul_7 = mul_5 + 16;  // #2556
            vsstb(deinterleave_2, (__ubuf__ bfloat16_t*)(prob + (mul_7)), (int32_t)((65) << 16), pset_b8(PAT_ALL));  // #4883
            __ubuf__ float* view_9 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 2) * 256)));  // #2533 #2562
            vector_f32 load_4;  // #4884
            vlds(load_4, (__ubuf__ float*)view_9, 0, NORM);  // #4885
            vector_f32 s0_2;  // #4886
            vmuls(s0_2, load_4, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4887
            __ubuf__ float* view_10 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 66) * 256)));  // #2541 #2570
            vector_f32 load_5;  // #4888
            vlds(load_5, (__ubuf__ float*)view_10, 0, NORM);  // #4889
            vector_f32 s1_2;  // #4890
            vmuls(s1_2, load_5, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4891
            vector_f32 lo_2;  // #4892
            vexpdif(lo_2, s0_2, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4893
            vector_f32 hi_2;  // #4894
            vexpdif(hi_2, s1_2, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4895
            vector_f32 add_20;  // #4896
            vadd(add_20, lo_2, hi_2, pset_b8(PAT_ALL), MODE_ZEROING);  // #4897
            vadd(sums_5_2_state, sums_carry_2, add_20, pset_b8(PAT_ALL), MODE_ZEROING);  // #4899
            vector_bf16 lo_bf16_2;  // #4900
            vcvt(lo_bf16_2, lo_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4901
            vector_bf16 hi_bf16_2;  // #4902
            vcvt(hi_bf16_2, hi_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4903
            vector_bf16 deinterleave_4;  // #4904
            vector_bf16 deinterleave_5;  // #4905
            vdintlv((vector_u16&)deinterleave_4, (vector_u16&)deinterleave_5, (vector_u16&)lo_bf16_2, (vector_u16&)hi_bf16_2);  // #4906
            const int32_t mul_9 = mul_5 + 32;  // #2583
            vsstb(deinterleave_4, (__ubuf__ bfloat16_t*)(prob + (mul_9)), (int32_t)((65) << 16), pset_b8(PAT_ALL));  // #4907
            __ubuf__ float* view_11 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 3) * 256)));  // #2560 #2589
            vector_f32 load_6;  // #4908
            vlds(load_6, (__ubuf__ float*)view_11, 0, NORM);  // #4909
            vector_f32 s0_3;  // #4910
            vmuls(s0_3, load_6, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4911
            __ubuf__ float* view_12 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 67) * 256)));  // #2568 #2597
            vector_f32 load_7;  // #4912
            vlds(load_7, (__ubuf__ float*)view_12, 0, NORM);  // #4913
            vector_f32 s1_3;  // #4914
            vmuls(s1_3, load_7, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4915
            vector_f32 lo_3;  // #4916
            vexpdif(lo_3, s0_3, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4917
            vector_f32 hi_3;  // #4918
            vexpdif(hi_3, s1_3, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4919
            vector_f32 add_26;  // #4920
            vadd(add_26, lo_3, hi_3, pset_b8(PAT_ALL), MODE_ZEROING);  // #4921
            vadd(sums_5_3_state, sums_carry_3, add_26, pset_b8(PAT_ALL), MODE_ZEROING);  // #4923
            vector_bf16 lo_bf16_3;  // #4924
            vcvt(lo_bf16_3, lo_3, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4925
            vector_bf16 hi_bf16_3;  // #4926
            vcvt(hi_bf16_3, hi_3, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #4927
            vector_bf16 deinterleave_6;  // #4928
            vector_bf16 deinterleave_7;  // #4929
            vdintlv((vector_u16&)deinterleave_6, (vector_u16&)deinterleave_7, (vector_u16&)lo_bf16_3, (vector_u16&)hi_bf16_3);  // #4930
            const int32_t mul_11 = mul_5 + 48;  // #2610
            vsstb(deinterleave_6, (__ubuf__ bfloat16_t*)(prob + (mul_11)), (int32_t)((65) << 16), pset_b8(PAT_ALL));  // #4931
        }
        vsts((vector_u32&)new_max, (__ubuf__ uint32_t*)row_max, 0, NORM_B32, pset_b8(PAT_ALL));  // #4932
        vector_f32 load_8;  // #4933
        vlds(load_8, (__ubuf__ float*)tail_score, 0, NORM);  // #4934
        vector_f32 mul_12;  // #4935
        vmuls(mul_12, load_8, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #4936
        vector_f32 tail_prob;  // #4937
        vexpdif(tail_prob, mul_12, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4938
        vector_f32 add_28;  // #4939
        vadd(add_28, sums_5_0_state, sums_5_1_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4940
        vector_f32 add_29;  // #4941
        vadd(add_29, sums_5_2_state, sums_5_3_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4942
        vector_f32 add_30;  // #4943
        vadd(add_30, add_28, add_29, pset_b8(PAT_ALL), MODE_ZEROING);  // #4944
        vector_f32 mul_13;  // #4945
        vmuls(mul_13, add_30, (float)(length), pset_b8(PAT_ALL), MODE_ZEROING);  // #4946
        vector_f32 mul_14;  // #4947
        vmuls(mul_14, tail_prob, (float)(tail_delta), pset_b8(PAT_ALL), MODE_ZEROING);  // #4948
        vector_f32 block_sum;  // #4949
        vadd(block_sum, mul_13, mul_14, pset_b8(PAT_ALL), MODE_ZEROING);  // #4950
        vector_f32 load_9;  // #4951
        vlds(load_9, (__ubuf__ float*)row_sum, 0, NORM);  // #4952
        vector_f32 mul_15;  // #4953
        vmul(mul_15, load_9, rescale, pset_b8(PAT_ALL), MODE_ZEROING);  // #4954
        vector_f32 add_31;  // #4955
        vadd(add_31, mul_15, block_sum, pset_b8(PAT_ALL), MODE_ZEROING);  // #4956
        vsts((vector_u32&)add_31, (__ubuf__ uint32_t*)row_sum, 0, NORM_B32, pset_b8(PAT_ALL));  // #4957
        vsts((vector_u32&)rescale, (__ubuf__ uint32_t*)old_weight, 0, NORM_B32, pset_b8(PAT_ALL));  // #4958
        mem_bar(VST_VLD);  // #4959
    }
}

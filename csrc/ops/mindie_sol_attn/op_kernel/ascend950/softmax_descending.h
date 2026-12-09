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

__aicore__ inline void softmax_descending(__ubuf__ float* score, __ubuf__ float* row_max, __ubuf__ float* row_sum, __ubuf__ float* old_weight, __ubuf__ bfloat16_t* prob, float scale, float length)
{
    __VEC_SCOPE__
    {
        __ubuf__ float* view = (__ubuf__ float*)score;  // #2640
        __ubuf__ float* view_1 = (__ubuf__ float*)score;  // #2641
        vector_f32 peak_seed;  // #4960
        vlds(peak_seed, (__ubuf__ float*)view_1, 0, NORM);  // #4961
        vector_f32 peak_seed_1;  // #4962
        vmuls(peak_seed_1, peak_seed, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4963
        vector_f32 maxima_5_0_state;  // #5712
        vmov(maxima_5_0_state, peak_seed_1);  // #5713
        vector_f32 maxima_5_1_state;  // #5714
        vmov(maxima_5_1_state, peak_seed_1);  // #5715
        vector_f32 maxima_5_2_state;  // #5716
        vmov(maxima_5_2_state, peak_seed_1);  // #5717
        vector_f32 maxima_5_3_state;  // #5718
        vmov(maxima_5_3_state, peak_seed_1);  // #5719
        for (uint16_t block = 0; block < 32; block += 1) {  // #5724
            vector_f32& maxima_carry_0 = (vector_f32&)maxima_5_0_state;  // #5720
            vector_f32& maxima_carry_1 = (vector_f32&)maxima_5_1_state;  // #5721
            vector_f32& maxima_carry_2 = (vector_f32&)maxima_5_2_state;  // #5722
            vector_f32& maxima_carry_3 = (vector_f32&)maxima_5_3_state;  // #5723
            const int32_t mul = block * 4;  // #2646
            __ubuf__ float* view_2 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((mul * 256)));  // #2650
            vector_f32 value;  // #4964
            vlds(value, (__ubuf__ float*)view_2, 0, NORM);  // #4965
            vector_f32 value_1;  // #4966
            vmuls(value_1, value, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4967
            vmax(maxima_5_0_state, maxima_carry_0, value_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #4969
            __ubuf__ float* view_3 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul + 1) * 256)));  // #2648 #2661
            vector_f32 value_2;  // #4970
            vlds(value_2, (__ubuf__ float*)view_3, 0, NORM);  // #4971
            vector_f32 value_3;  // #4972
            vmuls(value_3, value_2, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4973
            vmax(maxima_5_1_state, maxima_carry_1, value_3, pset_b8(PAT_ALL), MODE_ZEROING);  // #4975
            __ubuf__ float* view_4 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul + 2) * 256)));  // #2659 #2672
            vector_f32 value_4;  // #4976
            vlds(value_4, (__ubuf__ float*)view_4, 0, NORM);  // #4977
            vector_f32 value_5;  // #4978
            vmuls(value_5, value_4, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4979
            vmax(maxima_5_2_state, maxima_carry_2, value_5, pset_b8(PAT_ALL), MODE_ZEROING);  // #4981
            __ubuf__ float* view_5 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul + 3) * 256)));  // #2670 #2683
            vector_f32 value_6;  // #4982
            vlds(value_6, (__ubuf__ float*)view_5, 0, NORM);  // #4983
            vector_f32 value_7;  // #4984
            vmuls(value_7, value_6, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4985
            vmax(maxima_5_3_state, maxima_carry_3, value_7, pset_b8(PAT_ALL), MODE_ZEROING);  // #4987
        }
        vector_f32 max_4;  // #4988
        vmax(max_4, maxima_5_0_state, maxima_5_1_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4989
        vector_f32 max_5;  // #4990
        vmax(max_5, maxima_5_2_state, maxima_5_3_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #4991
        vector_f32 block_max;  // #4992
        vmax(block_max, max_4, max_5, pset_b8(PAT_ALL), MODE_ZEROING);  // #4993
        vector_f32 prev_max;  // #4994
        vlds(prev_max, (__ubuf__ float*)row_max, 0, NORM);  // #4995
        vector_f32 new_max;  // #4996
        vmax(new_max, prev_max, block_max, pset_b8(PAT_ALL), MODE_ZEROING);  // #4997
        vector_f32 rescale;  // #4998
        vexpdif(rescale, prev_max, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #4999
        vector_f32 broadcast_5;  // #5000
        vbr(broadcast_5, (float)(0.0f));  // #5001
        vector_f32 broadcast_6;  // #5002
        vbr(broadcast_6, (float)(0.0f));  // #5003
        vector_f32 broadcast_7;  // #5004
        vbr(broadcast_7, (float)(0.0f));  // #5005
        vector_f32 broadcast_8;  // #5006
        vbr(broadcast_8, (float)(0.0f));  // #5007
        vector_f32 sums_5_0_state;  // #5725
        vmov(sums_5_0_state, broadcast_5);  // #5726
        vector_f32 sums_5_1_state;  // #5727
        vmov(sums_5_1_state, broadcast_6);  // #5728
        vector_f32 sums_5_2_state;  // #5729
        vmov(sums_5_2_state, broadcast_7);  // #5730
        vector_f32 sums_5_3_state;  // #5731
        vmov(sums_5_3_state, broadcast_8);  // #5732
        for (uint16_t block_1 = 0; block_1 < 16; block_1 += 1) {  // #5737
            vector_f32& sums_carry_0 = (vector_f32&)sums_5_0_state;  // #5733
            vector_f32& sums_carry_1 = (vector_f32&)sums_5_1_state;  // #5734
            vector_f32& sums_carry_2 = (vector_f32&)sums_5_2_state;  // #5735
            vector_f32& sums_carry_3 = (vector_f32&)sums_5_3_state;  // #5736
            const int32_t mul_4 = block_1 * 4;  // #2707
            __ubuf__ float* view_6 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((mul_4 * 256)));  // #2711
            vector_f32 load;  // #5008
            vlds(load, (__ubuf__ float*)view_6, 0, NORM);  // #5009
            vector_f32 s0;  // #5010
            vmuls(s0, load, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #5011
            __ubuf__ float* view_7 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 64) * 256)));  // #2715 #2719
            vector_f32 load_1;  // #5012
            vlds(load_1, (__ubuf__ float*)view_7, 0, NORM);  // #5013
            vector_f32 s1;  // #5014
            vmuls(s1, load_1, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #5015
            vector_f32 lo;  // #5016
            vexpdif(lo, s0, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #5017
            vector_f32 hi;  // #5018
            vexpdif(hi, s1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #5019
            vector_f32 add_8;  // #5020
            vadd(add_8, lo, hi, pset_b8(PAT_ALL), MODE_ZEROING);  // #5021
            vadd(sums_5_0_state, sums_carry_0, add_8, pset_b8(PAT_ALL), MODE_ZEROING);  // #5023
            vector_bf16 lo_bf16;  // #5024
            vcvt(lo_bf16, lo, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5025
            vector_bf16 hi_bf16;  // #5026
            vcvt(hi_bf16, hi, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5027
            vector_bf16 deinterleave;  // #5028
            vector_bf16 deinterleave_1;  // #5029
            vdintlv((vector_u16&)deinterleave, (vector_u16&)deinterleave_1, (vector_u16&)lo_bf16, (vector_u16&)hi_bf16);  // #5030
            const int32_t mul_5 = block_1 * 64;  // #2732
            vsstb(deinterleave, (__ubuf__ bfloat16_t*)(prob + (mul_5)), (int32_t)((65) << 16), pset_b8(PAT_ALL));  // #5031
            __ubuf__ float* view_8 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 1) * 256)));  // #2709 #2738
            vector_f32 load_2;  // #5032
            vlds(load_2, (__ubuf__ float*)view_8, 0, NORM);  // #5033
            vector_f32 s0_1;  // #5034
            vmuls(s0_1, load_2, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #5035
            __ubuf__ float* view_9 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 65) * 256)));  // #2717 #2746
            vector_f32 load_3;  // #5036
            vlds(load_3, (__ubuf__ float*)view_9, 0, NORM);  // #5037
            vector_f32 s1_1;  // #5038
            vmuls(s1_1, load_3, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #5039
            vector_f32 lo_1;  // #5040
            vexpdif(lo_1, s0_1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #5041
            vector_f32 hi_1;  // #5042
            vexpdif(hi_1, s1_1, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #5043
            vector_f32 add_14;  // #5044
            vadd(add_14, lo_1, hi_1, pset_b8(PAT_ALL), MODE_ZEROING);  // #5045
            vadd(sums_5_1_state, sums_carry_1, add_14, pset_b8(PAT_ALL), MODE_ZEROING);  // #5047
            vector_bf16 lo_bf16_1;  // #5048
            vcvt(lo_bf16_1, lo_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5049
            vector_bf16 hi_bf16_1;  // #5050
            vcvt(hi_bf16_1, hi_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5051
            vector_bf16 deinterleave_2;  // #5052
            vector_bf16 deinterleave_3;  // #5053
            vdintlv((vector_u16&)deinterleave_2, (vector_u16&)deinterleave_3, (vector_u16&)lo_bf16_1, (vector_u16&)hi_bf16_1);  // #5054
            const int32_t mul_7 = mul_5 + 16;  // #2759
            vsstb(deinterleave_2, (__ubuf__ bfloat16_t*)(prob + (mul_7)), (int32_t)((65) << 16), pset_b8(PAT_ALL));  // #5055
            __ubuf__ float* view_10 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 2) * 256)));  // #2736 #2765
            vector_f32 load_4;  // #5056
            vlds(load_4, (__ubuf__ float*)view_10, 0, NORM);  // #5057
            vector_f32 s0_2;  // #5058
            vmuls(s0_2, load_4, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #5059
            __ubuf__ float* view_11 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 66) * 256)));  // #2744 #2773
            vector_f32 load_5;  // #5060
            vlds(load_5, (__ubuf__ float*)view_11, 0, NORM);  // #5061
            vector_f32 s1_2;  // #5062
            vmuls(s1_2, load_5, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #5063
            vector_f32 lo_2;  // #5064
            vexpdif(lo_2, s0_2, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #5065
            vector_f32 hi_2;  // #5066
            vexpdif(hi_2, s1_2, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #5067
            vector_f32 add_20;  // #5068
            vadd(add_20, lo_2, hi_2, pset_b8(PAT_ALL), MODE_ZEROING);  // #5069
            vadd(sums_5_2_state, sums_carry_2, add_20, pset_b8(PAT_ALL), MODE_ZEROING);  // #5071
            vector_bf16 lo_bf16_2;  // #5072
            vcvt(lo_bf16_2, lo_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5073
            vector_bf16 hi_bf16_2;  // #5074
            vcvt(hi_bf16_2, hi_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5075
            vector_bf16 deinterleave_4;  // #5076
            vector_bf16 deinterleave_5;  // #5077
            vdintlv((vector_u16&)deinterleave_4, (vector_u16&)deinterleave_5, (vector_u16&)lo_bf16_2, (vector_u16&)hi_bf16_2);  // #5078
            const int32_t mul_9 = mul_5 + 32;  // #2786
            vsstb(deinterleave_4, (__ubuf__ bfloat16_t*)(prob + (mul_9)), (int32_t)((65) << 16), pset_b8(PAT_ALL));  // #5079
            __ubuf__ float* view_12 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 3) * 256)));  // #2763 #2792
            vector_f32 load_6;  // #5080
            vlds(load_6, (__ubuf__ float*)view_12, 0, NORM);  // #5081
            vector_f32 s0_3;  // #5082
            vmuls(s0_3, load_6, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #5083
            __ubuf__ float* view_13 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul_4 + 67) * 256)));  // #2771 #2800
            vector_f32 load_7;  // #5084
            vlds(load_7, (__ubuf__ float*)view_13, 0, NORM);  // #5085
            vector_f32 s1_3;  // #5086
            vmuls(s1_3, load_7, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #5087
            vector_f32 lo_3;  // #5088
            vexpdif(lo_3, s0_3, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #5089
            vector_f32 hi_3;  // #5090
            vexpdif(hi_3, s1_3, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #5091
            vector_f32 add_26;  // #5092
            vadd(add_26, lo_3, hi_3, pset_b8(PAT_ALL), MODE_ZEROING);  // #5093
            vadd(sums_5_3_state, sums_carry_3, add_26, pset_b8(PAT_ALL), MODE_ZEROING);  // #5095
            vector_bf16 lo_bf16_3;  // #5096
            vcvt(lo_bf16_3, lo_3, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5097
            vector_bf16 hi_bf16_3;  // #5098
            vcvt(hi_bf16_3, hi_3, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);  // #5099
            vector_bf16 deinterleave_6;  // #5100
            vector_bf16 deinterleave_7;  // #5101
            vdintlv((vector_u16&)deinterleave_6, (vector_u16&)deinterleave_7, (vector_u16&)lo_bf16_3, (vector_u16&)hi_bf16_3);  // #5102
            const int32_t mul_11 = mul_5 + 48;  // #2813
            vsstb(deinterleave_6, (__ubuf__ bfloat16_t*)(prob + (mul_11)), (int32_t)((65) << 16), pset_b8(PAT_ALL));  // #5103
        }
        vsts((vector_u32&)new_max, (__ubuf__ uint32_t*)row_max, 0, NORM_B32, pset_b8(PAT_ALL));  // #5104
        vector_f32 load_8;  // #5105
        vlds(load_8, (__ubuf__ float*)view, 0, NORM);  // #5106
        vector_f32 mul_12;  // #5107
        vmuls(mul_12, load_8, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #5108
        vector_f32 tail_prob;  // #5109
        vexpdif(tail_prob, mul_12, new_max, pset_b8(PAT_ALL), PART_EVEN);  // #5110
        vector_f32 add_28;  // #5111
        vadd(add_28, sums_5_0_state, sums_5_1_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #5112
        vector_f32 add_29;  // #5113
        vadd(add_29, sums_5_2_state, sums_5_3_state, pset_b8(PAT_ALL), MODE_ZEROING);  // #5114
        vector_f32 add_30;  // #5115
        vadd(add_30, add_28, add_29, pset_b8(PAT_ALL), MODE_ZEROING);  // #5116
        vector_f32 mul_13;  // #5117
        vmuls(mul_13, add_30, (float)(length), pset_b8(PAT_ALL), MODE_ZEROING);  // #5118
        vector_f32 mul_14;  // #5119
        vmuls(mul_14, tail_prob, (float)(0.0f), pset_b8(PAT_ALL), MODE_ZEROING);  // #5120
        vector_f32 block_sum;  // #5121
        vadd(block_sum, mul_13, mul_14, pset_b8(PAT_ALL), MODE_ZEROING);  // #5122
        vector_f32 load_9;  // #5123
        vlds(load_9, (__ubuf__ float*)row_sum, 0, NORM);  // #5124
        vector_f32 mul_15;  // #5125
        vmul(mul_15, load_9, rescale, pset_b8(PAT_ALL), MODE_ZEROING);  // #5126
        vector_f32 add_31;  // #5127
        vadd(add_31, mul_15, block_sum, pset_b8(PAT_ALL), MODE_ZEROING);  // #5128
        vsts((vector_u32&)add_31, (__ubuf__ uint32_t*)row_sum, 0, NORM_B32, pset_b8(PAT_ALL));  // #5129
        vsts((vector_u32&)rescale, (__ubuf__ uint32_t*)old_weight, 0, NORM_B32, pset_b8(PAT_ALL));  // #5130
        mem_bar(VST_VLD);  // #5131
    }
}

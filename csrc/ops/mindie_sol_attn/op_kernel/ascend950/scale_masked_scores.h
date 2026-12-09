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

__aicore__ inline void scale_masked_scores(__ubuf__ float* score, __ubuf__ float* adjusted, __ubuf__ float* tail, uint64_t bits0, uint64_t bits1, float scale, int32_t tail_col)
{
    __VEC_SCOPE__
    {
        vector_f32 neg;  // #4697
        vbr(neg, (float)(-1.0000000150474662e+30f));  // #4698
        const uint32_t mask0 = (uint32_t)(bits0 >> 0ULL);  // #2064 #2065
        const uint32_t mask1 = (uint32_t)(bits1 >> 0ULL);  // #2066 #2067
        for (uint16_t block = 0; block < 8; block += 1) {  // #5644
            const int32_t mul = block * 4;  // #2068
            vector_f32 lo_1_state;  // #5604
            if (((mask0 >> mul) & 1U) != 0U) {  // #2071 #2072 #2073 #2082
                __ubuf__ float* view = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((mul * 256)));  // #2076
                vector_f32 load;  // #4699
                vlds(load, (__ubuf__ float*)view, 0, NORM);  // #4700
                vector_f32 lo;  // #4701
                vmuls(lo, load, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4702
                vmov(lo_1_state, lo);  // #5605
            } else {
                vmov(lo_1_state, neg);  // #5606
            }
            vector_f32 lo_1;  // #5607
            vmov(lo_1, lo_1_state);  // #5608
            vector_f32 hi_1_state;  // #5609
            if (((mask1 >> mul) & 1U) != 0U) {  // #2083 #2084 #2085 #2096
                __ubuf__ float* view_1 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((mul + 64) * 256)));  // #2086 #2090
                vector_f32 load_1;  // #4703
                vlds(load_1, (__ubuf__ float*)view_1, 0, NORM);  // #4704
                vector_f32 hi;  // #4705
                vmuls(hi, load_1, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4706
                vmov(hi_1_state, hi);  // #5610
            } else {
                vmov(hi_1_state, neg);  // #5611
            }
            vector_f32 hi_1;  // #5612
            vmov(hi_1, hi_1_state);  // #5613
            __ubuf__ float* view_2 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((mul * 256)));  // #2099
            vsts((vector_u32&)lo_1, (__ubuf__ uint32_t*)view_2, 0, NORM_B32, pset_b8(PAT_ALL));  // #4707
            const int32_t add_5 = mul + 64;  // #2101
            __ubuf__ float* view_3 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((add_5 * 256)));  // #2105
            vsts((vector_u32&)hi_1, (__ubuf__ uint32_t*)view_3, 0, NORM_B32, pset_b8(PAT_ALL));  // #4708
            if (mul == tail_col) {  // #2107 #2109
                vsts((vector_u32&)lo_1, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4709
            }
            if (add_5 == tail_col) {  // #2111 #2113
                vsts((vector_u32&)hi_1, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4710
            }
            const int32_t bit_1 = (block * 4) + 1;  // #2114 #2115
            vector_f32 lo_3_state;  // #5614
            if (((mask0 >> bit_1) & 1U) != 0U) {  // #2117 #2118 #2119 #2128
                __ubuf__ float* view_4 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((bit_1 * 256)));  // #2122
                vector_f32 load_2;  // #4711
                vlds(load_2, (__ubuf__ float*)view_4, 0, NORM);  // #4712
                vector_f32 lo_2;  // #4713
                vmuls(lo_2, load_2, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4714
                vmov(lo_3_state, lo_2);  // #5615
            } else {
                vmov(lo_3_state, neg);  // #5616
            }
            vector_f32 lo_3;  // #5617
            vmov(lo_3, lo_3_state);  // #5618
            vector_f32 hi_3_state;  // #5619
            if (((mask1 >> bit_1) & 1U) != 0U) {  // #2129 #2130 #2131 #2142
                __ubuf__ float* view_5 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((bit_1 + 64) * 256)));  // #2132 #2136
                vector_f32 load_3;  // #4715
                vlds(load_3, (__ubuf__ float*)view_5, 0, NORM);  // #4716
                vector_f32 hi_2;  // #4717
                vmuls(hi_2, load_3, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4718
                vmov(hi_3_state, hi_2);  // #5620
            } else {
                vmov(hi_3_state, neg);  // #5621
            }
            vector_f32 hi_3;  // #5622
            vmov(hi_3, hi_3_state);  // #5623
            __ubuf__ float* view_6 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((bit_1 * 256)));  // #2145
            vsts((vector_u32&)lo_3, (__ubuf__ uint32_t*)view_6, 0, NORM_B32, pset_b8(PAT_ALL));  // #4719
            const int32_t add_14 = bit_1 + 64;  // #2147
            __ubuf__ float* view_7 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((add_14 * 256)));  // #2151
            vsts((vector_u32&)hi_3, (__ubuf__ uint32_t*)view_7, 0, NORM_B32, pset_b8(PAT_ALL));  // #4720
            if (bit_1 == tail_col) {  // #2153 #2155
                vsts((vector_u32&)lo_3, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4721
            }
            if (add_14 == tail_col) {  // #2157 #2159
                vsts((vector_u32&)hi_3, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4722
            }
            const int32_t bit_2 = (block * 4) + 2;  // #2160 #2161
            vector_f32 lo_5_state;  // #5624
            if (((mask0 >> bit_2) & 1U) != 0U) {  // #2163 #2164 #2165 #2174
                __ubuf__ float* view_8 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((bit_2 * 256)));  // #2168
                vector_f32 load_4;  // #4723
                vlds(load_4, (__ubuf__ float*)view_8, 0, NORM);  // #4724
                vector_f32 lo_4;  // #4725
                vmuls(lo_4, load_4, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4726
                vmov(lo_5_state, lo_4);  // #5625
            } else {
                vmov(lo_5_state, neg);  // #5626
            }
            vector_f32 lo_5;  // #5627
            vmov(lo_5, lo_5_state);  // #5628
            vector_f32 hi_5_state;  // #5629
            if (((mask1 >> bit_2) & 1U) != 0U) {  // #2175 #2176 #2177 #2188
                __ubuf__ float* view_9 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((bit_2 + 64) * 256)));  // #2178 #2182
                vector_f32 load_5;  // #4727
                vlds(load_5, (__ubuf__ float*)view_9, 0, NORM);  // #4728
                vector_f32 hi_4;  // #4729
                vmuls(hi_4, load_5, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4730
                vmov(hi_5_state, hi_4);  // #5630
            } else {
                vmov(hi_5_state, neg);  // #5631
            }
            vector_f32 hi_5;  // #5632
            vmov(hi_5, hi_5_state);  // #5633
            __ubuf__ float* view_10 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((bit_2 * 256)));  // #2191
            vsts((vector_u32&)lo_5, (__ubuf__ uint32_t*)view_10, 0, NORM_B32, pset_b8(PAT_ALL));  // #4731
            const int32_t add_23 = bit_2 + 64;  // #2193
            __ubuf__ float* view_11 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((add_23 * 256)));  // #2197
            vsts((vector_u32&)hi_5, (__ubuf__ uint32_t*)view_11, 0, NORM_B32, pset_b8(PAT_ALL));  // #4732
            if (bit_2 == tail_col) {  // #2199 #2201
                vsts((vector_u32&)lo_5, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4733
            }
            if (add_23 == tail_col) {  // #2203 #2205
                vsts((vector_u32&)hi_5, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4734
            }
            const int32_t bit_3 = (block * 4) + 3;  // #2206 #2207
            vector_f32 lo_7_state;  // #5634
            if (((mask0 >> bit_3) & 1U) != 0U) {  // #2209 #2210 #2211 #2220
                __ubuf__ float* view_12 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((bit_3 * 256)));  // #2214
                vector_f32 load_6;  // #4735
                vlds(load_6, (__ubuf__ float*)view_12, 0, NORM);  // #4736
                vector_f32 lo_6;  // #4737
                vmuls(lo_6, load_6, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4738
                vmov(lo_7_state, lo_6);  // #5635
            } else {
                vmov(lo_7_state, neg);  // #5636
            }
            vector_f32 lo_7;  // #5637
            vmov(lo_7, lo_7_state);  // #5638
            vector_f32 hi_7_state;  // #5639
            if (((mask1 >> bit_3) & 1U) != 0U) {  // #2221 #2222 #2223 #2234
                __ubuf__ float* view_13 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((bit_3 + 64) * 256)));  // #2224 #2228
                vector_f32 load_7;  // #4739
                vlds(load_7, (__ubuf__ float*)view_13, 0, NORM);  // #4740
                vector_f32 hi_6;  // #4741
                vmuls(hi_6, load_7, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4742
                vmov(hi_7_state, hi_6);  // #5640
            } else {
                vmov(hi_7_state, neg);  // #5641
            }
            vector_f32 hi_7;  // #5642
            vmov(hi_7, hi_7_state);  // #5643
            __ubuf__ float* view_14 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((bit_3 * 256)));  // #2237
            vsts((vector_u32&)lo_7, (__ubuf__ uint32_t*)view_14, 0, NORM_B32, pset_b8(PAT_ALL));  // #4743
            const int32_t add_32 = bit_3 + 64;  // #2239
            __ubuf__ float* view_15 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((add_32 * 256)));  // #2243
            vsts((vector_u32&)hi_7, (__ubuf__ uint32_t*)view_15, 0, NORM_B32, pset_b8(PAT_ALL));  // #4744
            if (bit_3 == tail_col) {  // #2245 #2247
                vsts((vector_u32&)lo_7, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4745
            }
            if (add_32 == tail_col) {  // #2249 #2251
                vsts((vector_u32&)hi_7, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4746
            }
        }
        const uint32_t mask0_1 = (uint32_t)(bits0 >> 32ULL);  // #2254 #2255
        const uint32_t mask1_1 = (uint32_t)(bits1 >> 32ULL);  // #2256 #2257
        for (uint16_t block_1 = 0; block_1 < 8; block_1 += 1) {  // #5685
            const int32_t mul_4 = block_1 * 4;  // #2258
            const int32_t col_4 = mul_4 + 32;  // #2260
            vector_f32 lo_9_state;  // #5645
            if (((mask0_1 >> mul_4) & 1U) != 0U) {  // #2261 #2262 #2263 #2272
                __ubuf__ float* view_16 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((col_4 * 256)));  // #2266
                vector_f32 load_8;  // #4747
                vlds(load_8, (__ubuf__ float*)view_16, 0, NORM);  // #4748
                vector_f32 lo_8;  // #4749
                vmuls(lo_8, load_8, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4750
                vmov(lo_9_state, lo_8);  // #5646
            } else {
                vmov(lo_9_state, neg);  // #5647
            }
            vector_f32 lo_9;  // #5648
            vmov(lo_9, lo_9_state);  // #5649
            vector_f32 hi_9_state;  // #5650
            if (((mask1_1 >> mul_4) & 1U) != 0U) {  // #2273 #2274 #2275 #2286
                __ubuf__ float* view_17 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((col_4 + 64) * 256)));  // #2276 #2280
                vector_f32 load_9;  // #4751
                vlds(load_9, (__ubuf__ float*)view_17, 0, NORM);  // #4752
                vector_f32 hi_8;  // #4753
                vmuls(hi_8, load_9, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4754
                vmov(hi_9_state, hi_8);  // #5651
            } else {
                vmov(hi_9_state, neg);  // #5652
            }
            vector_f32 hi_9;  // #5653
            vmov(hi_9, hi_9_state);  // #5654
            __ubuf__ float* view_18 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((col_4 * 256)));  // #2289
            vsts((vector_u32&)lo_9, (__ubuf__ uint32_t*)view_18, 0, NORM_B32, pset_b8(PAT_ALL));  // #4755
            const int32_t add_41 = col_4 + 64;  // #2291
            __ubuf__ float* view_19 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((add_41 * 256)));  // #2295
            vsts((vector_u32&)hi_9, (__ubuf__ uint32_t*)view_19, 0, NORM_B32, pset_b8(PAT_ALL));  // #4756
            if (col_4 == tail_col) {  // #2297 #2299
                vsts((vector_u32&)lo_9, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4757
            }
            if (add_41 == tail_col) {  // #2301 #2303
                vsts((vector_u32&)hi_9, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4758
            }
            const int32_t mul_5 = block_1 * 4;  // #2304
            const int32_t bit_5 = mul_5 + 1;  // #2305
            const int32_t col_5 = mul_5 + 33;  // #2306
            vector_f32 lo_11_state;  // #5655
            if (((mask0_1 >> bit_5) & 1U) != 0U) {  // #2307 #2308 #2309 #2318
                __ubuf__ float* view_20 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((col_5 * 256)));  // #2312
                vector_f32 load_10;  // #4759
                vlds(load_10, (__ubuf__ float*)view_20, 0, NORM);  // #4760
                vector_f32 lo_10;  // #4761
                vmuls(lo_10, load_10, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4762
                vmov(lo_11_state, lo_10);  // #5656
            } else {
                vmov(lo_11_state, neg);  // #5657
            }
            vector_f32 lo_11;  // #5658
            vmov(lo_11, lo_11_state);  // #5659
            vector_f32 hi_11_state;  // #5660
            if (((mask1_1 >> bit_5) & 1U) != 0U) {  // #2319 #2320 #2321 #2332
                __ubuf__ float* view_21 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((col_5 + 64) * 256)));  // #2322 #2326
                vector_f32 load_11;  // #4763
                vlds(load_11, (__ubuf__ float*)view_21, 0, NORM);  // #4764
                vector_f32 hi_10;  // #4765
                vmuls(hi_10, load_11, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4766
                vmov(hi_11_state, hi_10);  // #5661
            } else {
                vmov(hi_11_state, neg);  // #5662
            }
            vector_f32 hi_11;  // #5663
            vmov(hi_11, hi_11_state);  // #5664
            __ubuf__ float* view_22 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((col_5 * 256)));  // #2335
            vsts((vector_u32&)lo_11, (__ubuf__ uint32_t*)view_22, 0, NORM_B32, pset_b8(PAT_ALL));  // #4767
            const int32_t add_50 = col_5 + 64;  // #2337
            __ubuf__ float* view_23 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((add_50 * 256)));  // #2341
            vsts((vector_u32&)hi_11, (__ubuf__ uint32_t*)view_23, 0, NORM_B32, pset_b8(PAT_ALL));  // #4768
            if (col_5 == tail_col) {  // #2343 #2345
                vsts((vector_u32&)lo_11, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4769
            }
            if (add_50 == tail_col) {  // #2347 #2349
                vsts((vector_u32&)hi_11, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4770
            }
            const int32_t mul_6 = block_1 * 4;  // #2350
            const int32_t bit_6 = mul_6 + 2;  // #2351
            const int32_t col_6 = mul_6 + 34;  // #2352
            vector_f32 lo_13_state;  // #5665
            if (((mask0_1 >> bit_6) & 1U) != 0U) {  // #2353 #2354 #2355 #2364
                __ubuf__ float* view_24 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((col_6 * 256)));  // #2358
                vector_f32 load_12;  // #4771
                vlds(load_12, (__ubuf__ float*)view_24, 0, NORM);  // #4772
                vector_f32 lo_12;  // #4773
                vmuls(lo_12, load_12, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4774
                vmov(lo_13_state, lo_12);  // #5666
            } else {
                vmov(lo_13_state, neg);  // #5667
            }
            vector_f32 lo_13;  // #5668
            vmov(lo_13, lo_13_state);  // #5669
            vector_f32 hi_13_state;  // #5670
            if (((mask1_1 >> bit_6) & 1U) != 0U) {  // #2365 #2366 #2367 #2378
                __ubuf__ float* view_25 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((col_6 + 64) * 256)));  // #2368 #2372
                vector_f32 load_13;  // #4775
                vlds(load_13, (__ubuf__ float*)view_25, 0, NORM);  // #4776
                vector_f32 hi_12;  // #4777
                vmuls(hi_12, load_13, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4778
                vmov(hi_13_state, hi_12);  // #5671
            } else {
                vmov(hi_13_state, neg);  // #5672
            }
            vector_f32 hi_13;  // #5673
            vmov(hi_13, hi_13_state);  // #5674
            __ubuf__ float* view_26 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((col_6 * 256)));  // #2381
            vsts((vector_u32&)lo_13, (__ubuf__ uint32_t*)view_26, 0, NORM_B32, pset_b8(PAT_ALL));  // #4779
            const int32_t add_59 = col_6 + 64;  // #2383
            __ubuf__ float* view_27 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((add_59 * 256)));  // #2387
            vsts((vector_u32&)hi_13, (__ubuf__ uint32_t*)view_27, 0, NORM_B32, pset_b8(PAT_ALL));  // #4780
            if (col_6 == tail_col) {  // #2389 #2391
                vsts((vector_u32&)lo_13, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4781
            }
            if (add_59 == tail_col) {  // #2393 #2395
                vsts((vector_u32&)hi_13, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4782
            }
            const int32_t mul_7 = block_1 * 4;  // #2396
            const int32_t bit_7 = mul_7 + 3;  // #2397
            const int32_t col_7 = mul_7 + 35;  // #2398
            vector_f32 lo_15_state;  // #5675
            if (((mask0_1 >> bit_7) & 1U) != 0U) {  // #2399 #2400 #2401 #2410
                __ubuf__ float* view_28 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + ((col_7 * 256)));  // #2404
                vector_f32 load_14;  // #4783
                vlds(load_14, (__ubuf__ float*)view_28, 0, NORM);  // #4784
                vector_f32 lo_14;  // #4785
                vmuls(lo_14, load_14, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4786
                vmov(lo_15_state, lo_14);  // #5676
            } else {
                vmov(lo_15_state, neg);  // #5677
            }
            vector_f32 lo_15;  // #5678
            vmov(lo_15, lo_15_state);  // #5679
            vector_f32 hi_15_state;  // #5680
            if (((mask1_1 >> bit_7) & 1U) != 0U) {  // #2411 #2412 #2413 #2424
                __ubuf__ float* view_29 = (__ubuf__ float*)((__ubuf__ uint8_t*)score + (((col_7 + 64) * 256)));  // #2414 #2418
                vector_f32 load_15;  // #4787
                vlds(load_15, (__ubuf__ float*)view_29, 0, NORM);  // #4788
                vector_f32 hi_14;  // #4789
                vmuls(hi_14, load_15, (float)(scale), pset_b8(PAT_ALL), MODE_ZEROING);  // #4790
                vmov(hi_15_state, hi_14);  // #5681
            } else {
                vmov(hi_15_state, neg);  // #5682
            }
            vector_f32 hi_15;  // #5683
            vmov(hi_15, hi_15_state);  // #5684
            __ubuf__ float* view_30 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((col_7 * 256)));  // #2427
            vsts((vector_u32&)lo_15, (__ubuf__ uint32_t*)view_30, 0, NORM_B32, pset_b8(PAT_ALL));  // #4791
            const int32_t add_68 = col_7 + 64;  // #2429
            __ubuf__ float* view_31 = (__ubuf__ float*)((__ubuf__ uint8_t*)adjusted + ((add_68 * 256)));  // #2433
            vsts((vector_u32&)hi_15, (__ubuf__ uint32_t*)view_31, 0, NORM_B32, pset_b8(PAT_ALL));  // #4792
            if (col_7 == tail_col) {  // #2435 #2437
                vsts((vector_u32&)lo_15, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4793
            }
            if (add_68 == tail_col) {  // #2439 #2441
                vsts((vector_u32&)hi_15, (__ubuf__ uint32_t*)tail, 0, NORM_B32, pset_b8(PAT_ALL));  // #4794
            }
        }
        mem_bar(VST_VLD);  // #4795
    }
}

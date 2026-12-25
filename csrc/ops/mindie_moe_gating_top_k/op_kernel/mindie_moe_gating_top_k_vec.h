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

#pragma once
#include "tensorutils_cce.h"
using namespace ascrip;

namespace mindie_moe_gating_top_k_detail {

__aicore__ inline void vf_sigmoid_topk_transposed(__ubuf__ float *logits_t_ub, __ubuf__ float *bias_ub,
    __ubuf__ float *run_sel_ub, __ubuf__ int32_t *run_idx_ub, __ubuf__ float *out_probs_ub,
    __ubuf__ int32_t *out_idx_ub, int32_t e0_val, int32_t n_len, int32_t k_val, int32_t has_bias, int32_t is_first,
    int32_t is_last, int32_t route_norm, float route_scale, float norm_eps) {
    __VEC_SCOPE__ {
        const int32_t n_e = Min(Max(n_len, 1), 256); // #326 #327
        vector_f32 zero_f; // #1450
        vbr(zero_f, (float)(0.0f)); // #1451
        vector_f32 one_f; // #1452
        vbr(one_f, (float)(1.0f)); // #1453
        vector_s32 mask_ff00; // #1454
        vbr(mask_ff00, (int32_t)(-256)); // #1455
        vector_s32 mask_7f00; // #1456
        vbr(mask_7f00, (int32_t)(2147483392)); // #1457
        vector_s32 k_sentinel; // #1458
        vbr(k_sentinel, (int32_t)(-2147483000)); // #1459
        vector_s32 k0_13_state; // #2892
        vector_s32 k1_12_state; // #2893
        vector_s32 k2_12_state; // #2894
        vector_s32 k3_12_state; // #2895
        vector_s32 k4_12_state; // #2896
        vector_s32 k5_12_state; // #2897
        vector_s32 k6_12_state; // #2898
        vector_s32 k7_12_state; // #2899
        vector_s32 k8_12_state; // #2900
        vector_s32 k9_12_state; // #2901
        if (has_bias != 0) { // #335 #600
            vector_s32 k0_7_state; // #2902
            vector_s32 k1_7_state; // #2903
            vector_s32 k2_7_state; // #2904
            vector_s32 k3_7_state; // #2905
            vector_s32 k4_7_state; // #2906
            vector_s32 k5_7_state; // #2907
            vector_s32 k6_7_state; // #2908
            vector_s32 k7_7_state; // #2909
            vector_s32 k8_7_state; // #2910
            vector_s32 k9_7_state; // #2911
            if (n_e < 3) { // #336 #532
                vector_s32 k0_1_state; // #2912
                vmov(k0_1_state, k_sentinel); // #2913
                vector_s32 k1_1_state; // #2914
                vmov(k1_1_state, k_sentinel); // #2915
                vector_s32 k2_1_state; // #2916
                vmov(k2_1_state, k_sentinel); // #2917
                vector_s32 k3_1_state; // #2918
                vmov(k3_1_state, k_sentinel); // #2919
                vector_s32 k4_1_state; // #2920
                vmov(k4_1_state, k_sentinel); // #2921
                vector_s32 k5_1_state; // #2922
                vmov(k5_1_state, k_sentinel); // #2923
                vector_s32 k6_1_state; // #2924
                vmov(k6_1_state, k_sentinel); // #2925
                vector_s32 k7_1_state; // #2926
                vmov(k7_1_state, k_sentinel); // #2927
                vector_s32 k8_1_state; // #2928
                vmov(k8_1_state, k_sentinel); // #2929
                vector_s32 k9_1_state; // #2930
                vmov(k9_1_state, k_sentinel); // #2931
                for (uint16_t e = 0; e < n_e; e += 1) { // #2942
                    vector_s32 &k0_carry = (vector_s32 &)k0_1_state; // #2932
                    vector_s32 &k1_carry = (vector_s32 &)k1_1_state; // #2933
                    vector_s32 &k2_carry = (vector_s32 &)k2_1_state; // #2934
                    vector_s32 &k3_carry = (vector_s32 &)k3_1_state; // #2935
                    vector_s32 &k4_carry = (vector_s32 &)k4_1_state; // #2936
                    vector_s32 &k5_carry = (vector_s32 &)k5_1_state; // #2937
                    vector_s32 &k6_carry = (vector_s32 &)k6_1_state; // #2938
                    vector_s32 &k7_carry = (vector_s32 &)k7_1_state; // #2939
                    vector_s32 &k8_carry = (vector_s32 &)k8_1_state; // #2940
                    vector_s32 &k9_carry = (vector_s32 &)k9_1_state; // #2941
                    vector_f32 z_e; // #1460
                    vlds(z_e, (__ubuf__ float *)logits_t_ub, e * 64, NORM); // #337 #1461
                    vector_f32 max_2; // #1462
                    vmaxs(max_2, z_e, (float)(-88.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #1463
                    vector_f32 ep_e; // #1464
                    vexpdif(ep_e, zero_f, max_2, pset_b8(PAT_ALL), PART_EVEN); // #1465
                    vector_f32 add; // #1466
                    vadds(add, ep_e, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #1467
                    vector_f32 div; // #1468
                    vdiv(div, one_f, add, pset_b8(PAT_ALL), MODE_ZEROING); // #1469
                    vector_f32 load; // #1470
                    vlds(load, (__ubuf__ float *)bias_ub, e, BRC_B32); // #1471
                    vector_f32 s_e; // #1472
                    vadd(s_e, div, load, pset_b8(PAT_ALL), MODE_ZEROING); // #1473
                    vector_s32 &be_i = (vector_s32 &)s_e; // #3955
                    vector_s32 bitwise_and; // #1477
                    vand(bitwise_and, be_i, mask_ff00, pset_b8(PAT_ALL), MODE_ZEROING); // #1478
                    vector_s32 shift_right; // #1479
                    vshrs(shift_right, be_i, 31, pset_b8(PAT_ALL), MODE_ZEROING); // #1480
                    vector_s32 bitwise_and_1; // #1481
                    vand(bitwise_and_1, shift_right, mask_7f00, pset_b8(PAT_ALL), MODE_ZEROING); // #1482
                    vector_s32 bitwise_xor; // #1483
                    vxor(bitwise_xor, bitwise_and, bitwise_and_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1484
                    vector_s32 ka; // #1485
                    vadds(ka, bitwise_xor, (int32_t)(255 - e), pset_b8(PAT_ALL), MODE_ZEROING); // #353 #1486
                    vector_s32 t9; // #1487
                    vmax(t9, ka, k9_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1488
                    vector_s32 t8; // #1489
                    vmax(t8, ka, k8_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1490
                    vector_s32 t7; // #1491
                    vmax(t7, ka, k7_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1492
                    vector_s32 t6; // #1493
                    vmax(t6, ka, k6_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1494
                    vmin(k9_1_state, t9, k8_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1496
                    vmin(k8_1_state, t8, k7_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1498
                    vmin(k7_1_state, t7, k6_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1500
                    vmin(k6_1_state, t6, k5_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1502
                    vector_s32 t5; // #1503
                    vmax(t5, ka, k5_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1504
                    vector_s32 t4; // #1505
                    vmax(t4, ka, k4_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1506
                    vector_s32 t3; // #1507
                    vmax(t3, ka, k3_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1508
                    vmin(k5_1_state, t5, k4_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1510
                    vmin(k4_1_state, t4, k3_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1512
                    vmin(k3_1_state, t3, k2_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1514
                    vector_s32 t2; // #1515
                    vmax(t2, ka, k2_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1516
                    vector_s32 t1; // #1517
                    vmax(t1, ka, k1_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1518
                    vmin(k2_1_state, t2, k1_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1520
                    vmin(k1_1_state, t1, k0_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1522
                    vmax(k0_1_state, ka, k0_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #1524
                }
                vector_s32 k0_1; // #2943
                vmov(k0_1, k0_1_state); // #2944
                vector_s32 k1_1; // #2945
                vmov(k1_1, k1_1_state); // #2946
                vector_s32 k2_1; // #2947
                vmov(k2_1, k2_1_state); // #2948
                vector_s32 k3_1; // #2949
                vmov(k3_1, k3_1_state); // #2950
                vector_s32 k4_1; // #2951
                vmov(k4_1, k4_1_state); // #2952
                vector_s32 k5_1; // #2953
                vmov(k5_1, k5_1_state); // #2954
                vector_s32 k6_1; // #2955
                vmov(k6_1, k6_1_state); // #2956
                vector_s32 k7_1; // #2957
                vmov(k7_1, k7_1_state); // #2958
                vector_s32 k8_1; // #2959
                vmov(k8_1, k8_1_state); // #2960
                vector_s32 k9_1; // #2961
                vmov(k9_1, k9_1_state); // #2962
                vmov(k0_7_state, k0_1); // #2963
                vmov(k1_7_state, k1_1); // #2964
                vmov(k2_7_state, k2_1); // #2965
                vmov(k3_7_state, k3_1); // #2966
                vmov(k4_7_state, k4_1); // #2967
                vmov(k5_7_state, k5_1); // #2968
                vmov(k6_7_state, k6_1); // #2969
                vmov(k7_7_state, k7_1); // #2970
                vmov(k8_7_state, k8_1); // #2971
                vmov(k9_7_state, k9_1); // #2972
            } else {
                vector_f32 z0; // #1525
                vlds(z0, (__ubuf__ float *)logits_t_ub, 0, NORM); // #1526
                vector_f32 z1; // #1527
                vlds(z1, (__ubuf__ float *)logits_t_ub, 64, NORM); // #1528
                vector_f32 z2; // #1529
                vlds(z2, (__ubuf__ float *)logits_t_ub, 128, NORM); // #1530
                vector_f32 b0_v; // #1531
                vlds(b0_v, (__ubuf__ float *)bias_ub, 0, BRC_B32); // #1532
                vector_f32 max_3; // #1533
                vmaxs(max_3, z0, (float)(-88.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #1534
                vector_f32 ep0; // #1535
                vexpdif(ep0, zero_f, max_3, pset_b8(PAT_ALL), PART_EVEN); // #1536
                vector_f32 max_4; // #1537
                vmaxs(max_4, z1, (float)(-88.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #1538
                vector_f32 ep1; // #1539
                vexpdif(ep1, zero_f, max_4, pset_b8(PAT_ALL), PART_EVEN); // #1540
                vector_f32 max_5; // #1541
                vmaxs(max_5, z2, (float)(-88.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #1542
                vector_f32 ep_prev; // #1543
                vexpdif(ep_prev, zero_f, max_5, pset_b8(PAT_ALL), PART_EVEN); // #1544
                vector_f32 add_1; // #1545
                vadds(add_1, ep0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #1546
                vector_f32 p0; // #1547
                vdiv(p0, one_f, add_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1548
                vector_f32 add_2; // #1549
                vadds(add_2, ep1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #1550
                vector_f32 p_prev; // #1551
                vdiv(p_prev, one_f, add_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1552
                vector_f32 s0; // #1553
                vadd(s0, p0, b0_v, pset_b8(PAT_ALL), MODE_ZEROING); // #1554
                vector_s32 &b0_i = (vector_s32 &)s0; // #3956
                vector_s32 bitwise_and_2; // #1558
                vand(bitwise_and_2, b0_i, mask_ff00, pset_b8(PAT_ALL), MODE_ZEROING); // #1559
                vector_s32 shift_right_1; // #1560
                vshrs(shift_right_1, b0_i, 31, pset_b8(PAT_ALL), MODE_ZEROING); // #1561
                vector_s32 bitwise_and_3; // #1562
                vand(bitwise_and_3, shift_right_1, mask_7f00, pset_b8(PAT_ALL), MODE_ZEROING); // #1563
                vector_s32 bitwise_xor_1; // #1564
                vxor(bitwise_xor_1, bitwise_and_2, bitwise_and_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1565
                vector_s32 ka_cur; // #1566
                vadds(ka_cur, bitwise_xor_1, (int32_t)(255), pset_b8(PAT_ALL), MODE_ZEROING); // #1567
                vector_f32 ep_prev_2_state; // #2973
                vmov(ep_prev_2_state, ep_prev); // #2974
                vector_s32 k0_3_state; // #2975
                vmov(k0_3_state, k_sentinel); // #2976
                vector_s32 k1_3_state; // #2977
                vmov(k1_3_state, k_sentinel); // #2978
                vector_s32 k2_3_state; // #2979
                vmov(k2_3_state, k_sentinel); // #2980
                vector_s32 k3_3_state; // #2981
                vmov(k3_3_state, k_sentinel); // #2982
                vector_s32 k4_3_state; // #2983
                vmov(k4_3_state, k_sentinel); // #2984
                vector_s32 k5_3_state; // #2985
                vmov(k5_3_state, k_sentinel); // #2986
                vector_s32 k6_3_state; // #2987
                vmov(k6_3_state, k_sentinel); // #2988
                vector_s32 k7_3_state; // #2989
                vmov(k7_3_state, k_sentinel); // #2990
                vector_s32 k8_3_state; // #2991
                vmov(k8_3_state, k_sentinel); // #2992
                vector_s32 k9_3_state; // #2993
                vmov(k9_3_state, k_sentinel); // #2994
                vector_s32 ka_cur_2_state; // #2995
                vmov(ka_cur_2_state, ka_cur); // #2996
                vector_f32 p_prev_2_state; // #2997
                vmov(p_prev_2_state, p_prev); // #2998
                for (uint16_t e_1 = 3; e_1 < n_e; e_1 += 1) { // #3013
                    vector_f32 &ep_prev_carry = (vector_f32 &)ep_prev_2_state; // #2999
                    vector_s32 &k0_carry_1 = (vector_s32 &)k0_3_state; // #3000
                    vector_s32 &k1_carry_1 = (vector_s32 &)k1_3_state; // #3001
                    vector_s32 &k2_carry_1 = (vector_s32 &)k2_3_state; // #3002
                    vector_s32 &k3_carry_1 = (vector_s32 &)k3_3_state; // #3003
                    vector_s32 &k4_carry_1 = (vector_s32 &)k4_3_state; // #3004
                    vector_s32 &k5_carry_1 = (vector_s32 &)k5_3_state; // #3005
                    vector_s32 &k6_carry_1 = (vector_s32 &)k6_3_state; // #3006
                    vector_s32 &k7_carry_1 = (vector_s32 &)k7_3_state; // #3007
                    vector_s32 &k8_carry_1 = (vector_s32 &)k8_3_state; // #3008
                    vector_s32 &k9_carry_1 = (vector_s32 &)k9_3_state; // #3009
                    vector_s32 &ka_cur_carry = (vector_s32 &)ka_cur_2_state; // #3010
                    vector_f32 &p_prev_carry = (vector_f32 &)p_prev_2_state; // #3011
                    vector_f32 z_e_1; // #1568
                    vlds(z_e_1, (__ubuf__ float *)logits_t_ub, e_1 * 64, NORM); // #405 #1569
                    const int32_t sub_1 = e_1 + -2; // #407
                    vector_f32 b_prev; // #1570
                    vlds(b_prev, (__ubuf__ float *)bias_ub, sub_1, BRC_B32); // #1571
                    vector_f32 denom; // #1572
                    vadds(denom, ep_prev_carry, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #1573
                    vector_s32 t9_1; // #1574
                    vmax(t9_1, ka_cur_carry, k9_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1575
                    vector_s32 t8_1; // #1576
                    vmax(t8_1, ka_cur_carry, k8_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1577
                    vector_s32 t7_1; // #1578
                    vmax(t7_1, ka_cur_carry, k7_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1579
                    vector_s32 t6_1; // #1580
                    vmax(t6_1, ka_cur_carry, k6_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1581
                    vector_f32 zc_e; // #1582
                    vmaxs(zc_e, z_e_1, (float)(-88.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #1583
                    vector_f32 s_prev; // #1584
                    vadd(s_prev, p_prev_carry, b_prev, pset_b8(PAT_ALL), MODE_ZEROING); // #1585
                    vdiv(p_prev_2_state, one_f, denom, pset_b8(PAT_ALL), MODE_ZEROING); // #1587
                    vmin(k9_3_state, t9_1, k8_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1589
                    vmin(k8_3_state, t8_1, k7_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1591
                    vmin(k7_3_state, t7_1, k6_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1593
                    vmin(k6_3_state, t6_1, k5_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1595
                    vector_f32 ep_prev_1; // #1596
                    vexpdif(ep_prev_1, zero_f, zc_e, pset_b8(PAT_ALL), PART_EVEN); // #1597
                    vector_s32 &bp_i = (vector_s32 &)s_prev; // #3959
                    vector_s32 hi_p; // #1601
                    vand(hi_p, bp_i, mask_ff00, pset_b8(PAT_ALL), MODE_ZEROING); // #1602
                    vector_s32 sg_p; // #1603
                    vshrs(sg_p, bp_i, 31, pset_b8(PAT_ALL), MODE_ZEROING); // #1604
                    vector_s32 t5_1; // #1605
                    vmax(t5_1, ka_cur_carry, k5_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1606
                    vector_s32 t4_1; // #1607
                    vmax(t4_1, ka_cur_carry, k4_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1608
                    vector_s32 t3_1; // #1609
                    vmax(t3_1, ka_cur_carry, k3_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1610
                    vector_s32 t2_1; // #1611
                    vmax(t2_1, ka_cur_carry, k2_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1612
                    vector_s32 sg_m; // #1613
                    vand(sg_m, sg_p, mask_7f00, pset_b8(PAT_ALL), MODE_ZEROING); // #1614
                    vmin(k5_3_state, t5_1, k4_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1616
                    vector_s32 t1_1; // #1617
                    vmax(t1_1, ka_cur_carry, k1_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1618
                    vmin(k4_3_state, t4_1, k3_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1620
                    vmin(k3_3_state, t3_1, k2_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1622
                    vector_s32 bx_p; // #1623
                    vxor(bx_p, hi_p, sg_m, pset_b8(PAT_ALL), MODE_ZEROING); // #1624
                    vmin(k2_3_state, t2_1, k1_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1626
                    vmin(k1_3_state, t1_1, k0_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1628
                    vmax(k0_3_state, ka_cur_carry, k0_carry_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1630
                    vadds(ka_cur_2_state, bx_p, (int32_t)(257 - e_1), pset_b8(PAT_ALL), MODE_ZEROING); // #441 #1632
                    vmov(ep_prev_2_state, ep_prev_1); // #3012
                }
                vector_f32 ep_prev_2; // #3014
                vmov(ep_prev_2, ep_prev_2_state); // #3015
                vector_s32 k0_3; // #3016
                vmov(k0_3, k0_3_state); // #3017
                vector_s32 k1_3; // #3018
                vmov(k1_3, k1_3_state); // #3019
                vector_s32 k2_3; // #3020
                vmov(k2_3, k2_3_state); // #3021
                vector_s32 k3_3; // #3022
                vmov(k3_3, k3_3_state); // #3023
                vector_s32 k4_3; // #3024
                vmov(k4_3, k4_3_state); // #3025
                vector_s32 k5_3; // #3026
                vmov(k5_3, k5_3_state); // #3027
                vector_s32 k6_3; // #3028
                vmov(k6_3, k6_3_state); // #3029
                vector_s32 k7_3; // #3030
                vmov(k7_3, k7_3_state); // #3031
                vector_s32 k8_3; // #3032
                vmov(k8_3, k8_3_state); // #3033
                vector_s32 k9_3; // #3034
                vmov(k9_3, k9_3_state); // #3035
                vector_s32 ka_cur_2; // #3036
                vmov(ka_cur_2, ka_cur_2_state); // #3037
                vector_f32 p_prev_2; // #3038
                vmov(p_prev_2, p_prev_2_state); // #3039
                const int32_t sub_3 = n_e + -2; // #446
                vector_f32 b_m2; // #1633
                vlds(b_m2, (__ubuf__ float *)(bias_ub + (sub_3)), 0, BRC_B32); // #1634
                const int32_t sub_4 = n_e + -1; // #448
                vector_f32 b_m1; // #1635
                vlds(b_m1, (__ubuf__ float *)bias_ub, sub_4, BRC_B32); // #1636
                vector_f32 denom_last; // #1637
                vadds(denom_last, ep_prev_2, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #1638
                vector_s32 t9_2; // #1639
                vmax(t9_2, ka_cur_2, k9_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1640
                vector_s32 t8_2; // #1641
                vmax(t8_2, ka_cur_2, k8_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1642
                vector_s32 t7_2; // #1643
                vmax(t7_2, ka_cur_2, k7_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1644
                vector_s32 t6_2; // #1645
                vmax(t6_2, ka_cur_2, k6_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1646
                vector_f32 s_m2; // #1647
                vadd(s_m2, p_prev_2, b_m2, pset_b8(PAT_ALL), MODE_ZEROING); // #1648
                vector_f32 p_last; // #1649
                vdiv(p_last, one_f, denom_last, pset_b8(PAT_ALL), MODE_ZEROING); // #1650
                vector_s32 k9_4; // #1651
                vmin(k9_4, t9_2, k8_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1652
                vector_s32 k8_4; // #1653
                vmin(k8_4, t8_2, k7_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1654
                vector_s32 k7_4; // #1655
                vmin(k7_4, t7_2, k6_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1656
                vector_s32 k6_4; // #1657
                vmin(k6_4, t6_2, k5_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1658
                vector_s32 &bm2_i = (vector_s32 &)s_m2; // #3957
                vector_s32 hi_m2; // #1662
                vand(hi_m2, bm2_i, mask_ff00, pset_b8(PAT_ALL), MODE_ZEROING); // #1663
                vector_s32 sg_m2; // #1664
                vshrs(sg_m2, bm2_i, 31, pset_b8(PAT_ALL), MODE_ZEROING); // #1665
                vector_s32 t5_2; // #1666
                vmax(t5_2, ka_cur_2, k5_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1667
                vector_s32 t4_2; // #1668
                vmax(t4_2, ka_cur_2, k4_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1669
                vector_s32 t3_2; // #1670
                vmax(t3_2, ka_cur_2, k3_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1671
                vector_s32 t2_2; // #1672
                vmax(t2_2, ka_cur_2, k2_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1673
                vector_s32 sgm_m2; // #1674
                vand(sgm_m2, sg_m2, mask_7f00, pset_b8(PAT_ALL), MODE_ZEROING); // #1675
                vector_s32 k5_4; // #1676
                vmin(k5_4, t5_2, k4_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1677
                vector_s32 t1_2; // #1678
                vmax(t1_2, ka_cur_2, k1_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1679
                vector_s32 k4_4; // #1680
                vmin(k4_4, t4_2, k3_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1681
                vector_s32 k3_4; // #1682
                vmin(k3_4, t3_2, k2_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1683
                vector_s32 bx_m2; // #1684
                vxor(bx_m2, hi_m2, sgm_m2, pset_b8(PAT_ALL), MODE_ZEROING); // #1685
                vector_s32 k2_4; // #1686
                vmin(k2_4, t2_2, k1_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1687
                vector_s32 k1_4; // #1688
                vmin(k1_4, t1_2, k0_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1689
                vector_s32 k0_4; // #1690
                vmax(k0_4, ka_cur_2, k0_3, pset_b8(PAT_ALL), MODE_ZEROING); // #1691
                vector_s32 ka_m2; // #1692
                vadds(ka_m2, bx_m2, (int32_t)(257 - n_e), pset_b8(PAT_ALL), MODE_ZEROING); // #479 #1693
                vector_s32 t9_3; // #1694
                vmax(t9_3, ka_m2, k9_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1695
                vector_s32 t8_3; // #1696
                vmax(t8_3, ka_m2, k8_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1697
                vector_s32 t7_3; // #1698
                vmax(t7_3, ka_m2, k7_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1699
                vector_s32 t6_3; // #1700
                vmax(t6_3, ka_m2, k6_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1701
                vector_f32 s_m1; // #1702
                vadd(s_m1, p_last, b_m1, pset_b8(PAT_ALL), MODE_ZEROING); // #1703
                vector_s32 k9_5; // #1704
                vmin(k9_5, t9_3, k8_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1705
                vector_s32 k8_5; // #1706
                vmin(k8_5, t8_3, k7_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1707
                vector_s32 k7_5; // #1708
                vmin(k7_5, t7_3, k6_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1709
                vector_s32 k6_5; // #1710
                vmin(k6_5, t6_3, k5_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1711
                vector_s32 &bm1_i = (vector_s32 &)s_m1; // #3958
                vector_s32 hi_m1; // #1715
                vand(hi_m1, bm1_i, mask_ff00, pset_b8(PAT_ALL), MODE_ZEROING); // #1716
                vector_s32 sg_m1; // #1717
                vshrs(sg_m1, bm1_i, 31, pset_b8(PAT_ALL), MODE_ZEROING); // #1718
                vector_s32 t5_3; // #1719
                vmax(t5_3, ka_m2, k5_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1720
                vector_s32 t4_3; // #1721
                vmax(t4_3, ka_m2, k4_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1722
                vector_s32 t3_3; // #1723
                vmax(t3_3, ka_m2, k3_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1724
                vector_s32 t2_3; // #1725
                vmax(t2_3, ka_m2, k2_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1726
                vector_s32 sgm_m1; // #1727
                vand(sgm_m1, sg_m1, mask_7f00, pset_b8(PAT_ALL), MODE_ZEROING); // #1728
                vector_s32 k5_5; // #1729
                vmin(k5_5, t5_3, k4_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1730
                vector_s32 t1_3; // #1731
                vmax(t1_3, ka_m2, k1_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1732
                vector_s32 k4_5; // #1733
                vmin(k4_5, t4_3, k3_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1734
                vector_s32 k3_5; // #1735
                vmin(k3_5, t3_3, k2_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1736
                vector_s32 bx_m1; // #1737
                vxor(bx_m1, hi_m1, sgm_m1, pset_b8(PAT_ALL), MODE_ZEROING); // #1738
                vector_s32 k2_5; // #1739
                vmin(k2_5, t2_3, k1_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1740
                vector_s32 k1_5; // #1741
                vmin(k1_5, t1_3, k0_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1742
                vector_s32 k0_5; // #1743
                vmax(k0_5, ka_m2, k0_4, pset_b8(PAT_ALL), MODE_ZEROING); // #1744
                vector_s32 ka_m1; // #1745
                vadds(ka_m1, bx_m1, (int32_t)(256 - n_e), pset_b8(PAT_ALL), MODE_ZEROING); // #508 #1746
                vector_s32 t9_4; // #1747
                vmax(t9_4, ka_m1, k9_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1748
                vector_s32 t8_4; // #1749
                vmax(t8_4, ka_m1, k8_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1750
                vector_s32 t7_4; // #1751
                vmax(t7_4, ka_m1, k7_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1752
                vector_s32 t6_4; // #1753
                vmax(t6_4, ka_m1, k6_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1754
                vector_s32 k9_6; // #1755
                vmin(k9_6, t9_4, k8_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1756
                vector_s32 k8_6; // #1757
                vmin(k8_6, t8_4, k7_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1758
                vector_s32 k7_6; // #1759
                vmin(k7_6, t7_4, k6_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1760
                vector_s32 k6_6; // #1761
                vmin(k6_6, t6_4, k5_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1762
                vector_s32 t5_4; // #1763
                vmax(t5_4, ka_m1, k5_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1764
                vector_s32 t4_4; // #1765
                vmax(t4_4, ka_m1, k4_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1766
                vector_s32 t3_4; // #1767
                vmax(t3_4, ka_m1, k3_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1768
                vector_s32 k5_6; // #1769
                vmin(k5_6, t5_4, k4_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1770
                vector_s32 k4_6; // #1771
                vmin(k4_6, t4_4, k3_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1772
                vector_s32 k3_6; // #1773
                vmin(k3_6, t3_4, k2_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1774
                vector_s32 t2_4; // #1775
                vmax(t2_4, ka_m1, k2_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1776
                vector_s32 t1_4; // #1777
                vmax(t1_4, ka_m1, k1_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1778
                vector_s32 k2_6; // #1779
                vmin(k2_6, t2_4, k1_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1780
                vector_s32 k1_6; // #1781
                vmin(k1_6, t1_4, k0_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1782
                vector_s32 k0_6; // #1783
                vmax(k0_6, ka_m1, k0_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1784
                vmov(k0_7_state, k0_6); // #3040
                vmov(k1_7_state, k1_6); // #3041
                vmov(k2_7_state, k2_6); // #3042
                vmov(k3_7_state, k3_6); // #3043
                vmov(k4_7_state, k4_6); // #3044
                vmov(k5_7_state, k5_6); // #3045
                vmov(k6_7_state, k6_6); // #3046
                vmov(k7_7_state, k7_6); // #3047
                vmov(k8_7_state, k8_6); // #3048
                vmov(k9_7_state, k9_6); // #3049
            }
            vector_s32 k0_7; // #3050
            vmov(k0_7, k0_7_state); // #3051
            vector_s32 k1_7; // #3052
            vmov(k1_7, k1_7_state); // #3053
            vector_s32 k2_7; // #3054
            vmov(k2_7, k2_7_state); // #3055
            vector_s32 k3_7; // #3056
            vmov(k3_7, k3_7_state); // #3057
            vector_s32 k4_7; // #3058
            vmov(k4_7, k4_7_state); // #3059
            vector_s32 k5_7; // #3060
            vmov(k5_7, k5_7_state); // #3061
            vector_s32 k6_7; // #3062
            vmov(k6_7, k6_7_state); // #3063
            vector_s32 k7_7; // #3064
            vmov(k7_7, k7_7_state); // #3065
            vector_s32 k8_7; // #3066
            vmov(k8_7, k8_7_state); // #3067
            vector_s32 k9_7; // #3068
            vmov(k9_7, k9_7_state); // #3069
            vmov(k0_13_state, k0_7); // #3070
            vmov(k1_12_state, k1_7); // #3071
            vmov(k2_12_state, k2_7); // #3072
            vmov(k3_12_state, k3_7); // #3073
            vmov(k4_12_state, k4_7); // #3074
            vmov(k5_12_state, k5_7); // #3075
            vmov(k6_12_state, k6_7); // #3076
            vmov(k7_12_state, k7_7); // #3077
            vmov(k8_12_state, k8_7); // #3078
            vmov(k9_12_state, k9_7); // #3079
        } else {
            vector_f32 z0_1; // #1785
            vlds(z0_1, (__ubuf__ float *)logits_t_ub, 0, NORM); // #1786
            vector_s32 &b0_i_1 = (vector_s32 &)z0_1; // #3960
            vector_s32 bitwise_and_4; // #1790
            vand(bitwise_and_4, b0_i_1, mask_ff00, pset_b8(PAT_ALL), MODE_ZEROING); // #1791
            vector_s32 shift_right_2; // #1792
            vshrs(shift_right_2, b0_i_1, 31, pset_b8(PAT_ALL), MODE_ZEROING); // #1793
            vector_s32 bitwise_and_5; // #1794
            vand(bitwise_and_5, shift_right_2, mask_7f00, pset_b8(PAT_ALL), MODE_ZEROING); // #1795
            vector_s32 bitwise_xor_2; // #1796
            vxor(bitwise_xor_2, bitwise_and_4, bitwise_and_5, pset_b8(PAT_ALL), MODE_ZEROING); // #1797
            vector_s32 ka_cur_3; // #1798
            vadds(ka_cur_3, bitwise_xor_2, (int32_t)(255), pset_b8(PAT_ALL), MODE_ZEROING); // #1799
            vector_s32 k0_12_state; // #3080
            vector_s32 k1_11_state; // #3081
            vector_s32 k2_11_state; // #3082
            vector_s32 k3_11_state; // #3083
            vector_s32 k4_11_state; // #3084
            vector_s32 k5_11_state; // #3085
            vector_s32 k6_11_state; // #3086
            vector_s32 k7_11_state; // #3087
            vector_s32 k8_11_state; // #3088
            vector_s32 k9_11_state; // #3089
            if (n_e == 1) { // #542 #597
                vector_s32 k0_8; // #1800
                vmaxs(k0_8, ka_cur_3, (int32_t)(-2147483000), pset_b8(PAT_ALL), MODE_ZEROING); // #1801
                vmov(k0_12_state, k0_8); // #3090
                vmov(k1_11_state, k_sentinel); // #3091
                vmov(k2_11_state, k_sentinel); // #3092
                vmov(k3_11_state, k_sentinel); // #3093
                vmov(k4_11_state, k_sentinel); // #3094
                vmov(k5_11_state, k_sentinel); // #3095
                vmov(k6_11_state, k_sentinel); // #3096
                vmov(k7_11_state, k_sentinel); // #3097
                vmov(k8_11_state, k_sentinel); // #3098
                vmov(k9_11_state, k_sentinel); // #3099
            } else {
                vector_s32 k0_10_state; // #3100
                vmov(k0_10_state, k_sentinel); // #3101
                vector_s32 k1_9_state; // #3102
                vmov(k1_9_state, k_sentinel); // #3103
                vector_s32 k2_9_state; // #3104
                vmov(k2_9_state, k_sentinel); // #3105
                vector_s32 k3_9_state; // #3106
                vmov(k3_9_state, k_sentinel); // #3107
                vector_s32 k4_9_state; // #3108
                vmov(k4_9_state, k_sentinel); // #3109
                vector_s32 k5_9_state; // #3110
                vmov(k5_9_state, k_sentinel); // #3111
                vector_s32 k6_9_state; // #3112
                vmov(k6_9_state, k_sentinel); // #3113
                vector_s32 k7_9_state; // #3114
                vmov(k7_9_state, k_sentinel); // #3115
                vector_s32 k8_9_state; // #3116
                vmov(k8_9_state, k_sentinel); // #3117
                vector_s32 k9_9_state; // #3118
                vmov(k9_9_state, k_sentinel); // #3119
                vector_s32 ka_cur_5_state; // #3120
                vmov(ka_cur_5_state, ka_cur_3); // #3121
                for (uint16_t e_2 = 1; e_2 < n_e; e_2 += 1) { // #3133
                    vector_s32 &k0_carry_2 = (vector_s32 &)k0_10_state; // #3122
                    vector_s32 &k1_carry_2 = (vector_s32 &)k1_9_state; // #3123
                    vector_s32 &k2_carry_2 = (vector_s32 &)k2_9_state; // #3124
                    vector_s32 &k3_carry_2 = (vector_s32 &)k3_9_state; // #3125
                    vector_s32 &k4_carry_2 = (vector_s32 &)k4_9_state; // #3126
                    vector_s32 &k5_carry_2 = (vector_s32 &)k5_9_state; // #3127
                    vector_s32 &k6_carry_2 = (vector_s32 &)k6_9_state; // #3128
                    vector_s32 &k7_carry_2 = (vector_s32 &)k7_9_state; // #3129
                    vector_s32 &k8_carry_2 = (vector_s32 &)k8_9_state; // #3130
                    vector_s32 &k9_carry_2 = (vector_s32 &)k9_9_state; // #3131
                    vector_s32 &ka_cur_carry_1 = (vector_s32 &)ka_cur_5_state; // #3132
                    vector_f32 z_e_2; // #1802
                    vlds(z_e_2, (__ubuf__ float *)logits_t_ub, e_2 * 64, NORM); // #544 #1803
                    vector_s32 t9_5; // #1804
                    vmax(t9_5, ka_cur_carry_1, k9_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1805
                    vector_s32 t8_5; // #1806
                    vmax(t8_5, ka_cur_carry_1, k8_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1807
                    vector_s32 t7_5; // #1808
                    vmax(t7_5, ka_cur_carry_1, k7_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1809
                    vector_s32 t6_5; // #1810
                    vmax(t6_5, ka_cur_carry_1, k6_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1811
                    vector_s32 &be_i_1 = (vector_s32 &)z_e_2; // #3961
                    vector_s32 hi_e; // #1815
                    vand(hi_e, be_i_1, mask_ff00, pset_b8(PAT_ALL), MODE_ZEROING); // #1816
                    vector_s32 sg_e; // #1817
                    vshrs(sg_e, be_i_1, 31, pset_b8(PAT_ALL), MODE_ZEROING); // #1818
                    vmin(k9_9_state, t9_5, k8_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1820
                    vmin(k8_9_state, t8_5, k7_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1822
                    vmin(k7_9_state, t7_5, k6_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1824
                    vmin(k6_9_state, t6_5, k5_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1826
                    vector_s32 sg_m_1; // #1827
                    vand(sg_m_1, sg_e, mask_7f00, pset_b8(PAT_ALL), MODE_ZEROING); // #1828
                    vector_s32 t5_5; // #1829
                    vmax(t5_5, ka_cur_carry_1, k5_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1830
                    vector_s32 t4_5; // #1831
                    vmax(t4_5, ka_cur_carry_1, k4_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1832
                    vector_s32 t3_5; // #1833
                    vmax(t3_5, ka_cur_carry_1, k3_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1834
                    vector_s32 t2_5; // #1835
                    vmax(t2_5, ka_cur_carry_1, k2_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1836
                    vector_s32 bx_e; // #1837
                    vxor(bx_e, hi_e, sg_m_1, pset_b8(PAT_ALL), MODE_ZEROING); // #1838
                    vmin(k5_9_state, t5_5, k4_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1840
                    vector_s32 t1_5; // #1841
                    vmax(t1_5, ka_cur_carry_1, k1_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1842
                    vmin(k4_9_state, t4_5, k3_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1844
                    vmin(k3_9_state, t3_5, k2_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1846
                    vmin(k2_9_state, t2_5, k1_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1848
                    vmin(k1_9_state, t1_5, k0_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1850
                    vmax(k0_10_state, ka_cur_carry_1, k0_carry_2, pset_b8(PAT_ALL), MODE_ZEROING); // #1852
                    vadds(ka_cur_5_state, bx_e, (int32_t)(255 - e_2), pset_b8(PAT_ALL), MODE_ZEROING); // #571 #1854
                }
                vector_s32 k0_10; // #3134
                vmov(k0_10, k0_10_state); // #3135
                vector_s32 k1_9; // #3136
                vmov(k1_9, k1_9_state); // #3137
                vector_s32 k2_9; // #3138
                vmov(k2_9, k2_9_state); // #3139
                vector_s32 k3_9; // #3140
                vmov(k3_9, k3_9_state); // #3141
                vector_s32 k4_9; // #3142
                vmov(k4_9, k4_9_state); // #3143
                vector_s32 k5_9; // #3144
                vmov(k5_9, k5_9_state); // #3145
                vector_s32 k6_9; // #3146
                vmov(k6_9, k6_9_state); // #3147
                vector_s32 k7_9; // #3148
                vmov(k7_9, k7_9_state); // #3149
                vector_s32 k8_9; // #3150
                vmov(k8_9, k8_9_state); // #3151
                vector_s32 k9_9; // #3152
                vmov(k9_9, k9_9_state); // #3153
                vector_s32 ka_cur_5; // #3154
                vmov(ka_cur_5, ka_cur_5_state); // #3155
                vector_s32 t9_6; // #1855
                vmax(t9_6, ka_cur_5, k9_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1856
                vector_s32 t8_6; // #1857
                vmax(t8_6, ka_cur_5, k8_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1858
                vector_s32 t7_6; // #1859
                vmax(t7_6, ka_cur_5, k7_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1860
                vector_s32 t6_6; // #1861
                vmax(t6_6, ka_cur_5, k6_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1862
                vector_s32 k9_10; // #1863
                vmin(k9_10, t9_6, k8_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1864
                vector_s32 k8_10; // #1865
                vmin(k8_10, t8_6, k7_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1866
                vector_s32 k7_10; // #1867
                vmin(k7_10, t7_6, k6_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1868
                vector_s32 k6_10; // #1869
                vmin(k6_10, t6_6, k5_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1870
                vector_s32 t5_6; // #1871
                vmax(t5_6, ka_cur_5, k5_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1872
                vector_s32 t4_6; // #1873
                vmax(t4_6, ka_cur_5, k4_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1874
                vector_s32 t3_6; // #1875
                vmax(t3_6, ka_cur_5, k3_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1876
                vector_s32 k5_10; // #1877
                vmin(k5_10, t5_6, k4_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1878
                vector_s32 k4_10; // #1879
                vmin(k4_10, t4_6, k3_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1880
                vector_s32 k3_10; // #1881
                vmin(k3_10, t3_6, k2_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1882
                vector_s32 t2_6; // #1883
                vmax(t2_6, ka_cur_5, k2_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1884
                vector_s32 t1_6; // #1885
                vmax(t1_6, ka_cur_5, k1_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1886
                vector_s32 k2_10; // #1887
                vmin(k2_10, t2_6, k1_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1888
                vector_s32 k1_10; // #1889
                vmin(k1_10, t1_6, k0_10, pset_b8(PAT_ALL), MODE_ZEROING); // #1890
                vector_s32 k0_11; // #1891
                vmax(k0_11, ka_cur_5, k0_10, pset_b8(PAT_ALL), MODE_ZEROING); // #1892
                vmov(k0_12_state, k0_11); // #3156
                vmov(k1_11_state, k1_10); // #3157
                vmov(k2_11_state, k2_10); // #3158
                vmov(k3_11_state, k3_10); // #3159
                vmov(k4_11_state, k4_10); // #3160
                vmov(k5_11_state, k5_10); // #3161
                vmov(k6_11_state, k6_10); // #3162
                vmov(k7_11_state, k7_10); // #3163
                vmov(k8_11_state, k8_10); // #3164
                vmov(k9_11_state, k9_10); // #3165
            }
            vector_s32 k0_12; // #3166
            vmov(k0_12, k0_12_state); // #3167
            vector_s32 k1_11; // #3168
            vmov(k1_11, k1_11_state); // #3169
            vector_s32 k2_11; // #3170
            vmov(k2_11, k2_11_state); // #3171
            vector_s32 k3_11; // #3172
            vmov(k3_11, k3_11_state); // #3173
            vector_s32 k4_11; // #3174
            vmov(k4_11, k4_11_state); // #3175
            vector_s32 k5_11; // #3176
            vmov(k5_11, k5_11_state); // #3177
            vector_s32 k6_11; // #3178
            vmov(k6_11, k6_11_state); // #3179
            vector_s32 k7_11; // #3180
            vmov(k7_11, k7_11_state); // #3181
            vector_s32 k8_11; // #3182
            vmov(k8_11, k8_11_state); // #3183
            vector_s32 k9_11; // #3184
            vmov(k9_11, k9_11_state); // #3185
            vmov(k0_13_state, k0_12); // #3186
            vmov(k1_12_state, k1_11); // #3187
            vmov(k2_12_state, k2_11); // #3188
            vmov(k3_12_state, k3_11); // #3189
            vmov(k4_12_state, k4_11); // #3190
            vmov(k5_12_state, k5_11); // #3191
            vmov(k6_12_state, k6_11); // #3192
            vmov(k7_12_state, k7_11); // #3193
            vmov(k8_12_state, k8_11); // #3194
            vmov(k9_12_state, k9_11); // #3195
        }
        vector_s32 k0_13; // #3196
        vmov(k0_13, k0_13_state); // #3197
        vector_s32 k1_12; // #3198
        vmov(k1_12, k1_12_state); // #3199
        vector_s32 k2_12; // #3200
        vmov(k2_12, k2_12_state); // #3201
        vector_s32 k3_12; // #3202
        vmov(k3_12, k3_12_state); // #3203
        vector_s32 k4_12; // #3204
        vmov(k4_12, k4_12_state); // #3205
        vector_s32 k5_12; // #3206
        vmov(k5_12, k5_12_state); // #3207
        vector_s32 k6_12; // #3208
        vmov(k6_12, k6_12_state); // #3209
        vector_s32 k7_12; // #3210
        vmov(k7_12, k7_12_state); // #3211
        vector_s32 k8_12; // #3212
        vmov(k8_12, k8_12_state); // #3213
        vector_s32 k9_12; // #3214
        vmov(k9_12, k9_12_state); // #3215
        vector_u32 mask_ff; // #1893
        vbr(mask_ff, (uint32_t)(255U)); // #1894
        vector_u32 u255; // #1895
        vbr(u255, (uint32_t)(255U)); // #1896
        vector_s32 neg1_i; // #1897
        vbr(neg1_i, (int32_t)(-1)); // #1898
        vector_bool compare = pset_b32(PAT_ALL); // #1899
        vcmps_ne(compare, k0_13, (int32_t)(-2147483000), pset_b8(PAT_ALL)); // #1900
        vector_u32 &reinterpret = (vector_u32 &)k0_13; // #3945
        vector_u32 bitwise_and_6; // #1904
        vand(bitwise_and_6, reinterpret, mask_ff, pset_b8(PAT_ALL), MODE_ZEROING); // #1905
        vector_u32 sub_8; // #1906
        vsub(sub_8, u255, bitwise_and_6, pset_b8(PAT_ALL), MODE_ZEROING); // #1907
        vector_s32 &reinterpret_1 = (vector_s32 &)sub_8; // #1908
        vector_s32 select; // #1909
        vsel(select, reinterpret_1, neg1_i, compare); // #1910
        vsts((vector_u32 &)select, (__ubuf__ uint32_t *)(run_idx_ub + (1024)), 0, NORM_B32, pset_b8(PAT_ALL)); // #1911
        vector_bool compare_1 = pset_b32(PAT_ALL); // #1912
        vcmps_ne(compare_1, k1_12, (int32_t)(-2147483000), pset_b8(PAT_ALL)); // #1913
        vector_u32 &reinterpret_2 = (vector_u32 &)k1_12; // #3946
        vector_u32 bitwise_and_7; // #1917
        vand(bitwise_and_7, reinterpret_2, mask_ff, pset_b8(PAT_ALL), MODE_ZEROING); // #1918
        vector_u32 sub_9; // #1919
        vsub(sub_9, u255, bitwise_and_7, pset_b8(PAT_ALL), MODE_ZEROING); // #1920
        vector_s32 &reinterpret_3 = (vector_s32 &)sub_9; // #1921
        vector_s32 select_1; // #1922
        vsel(select_1, reinterpret_3, neg1_i, compare_1); // #1923
        vsts(
            (vector_u32 &)select_1, (__ubuf__ uint32_t *)(run_idx_ub + (1088)), 0, NORM_B32, pset_b8(PAT_ALL)); // #1924
        vector_bool compare_2 = pset_b32(PAT_ALL); // #1925
        vcmps_ne(compare_2, k2_12, (int32_t)(-2147483000), pset_b8(PAT_ALL)); // #1926
        vector_u32 &reinterpret_4 = (vector_u32 &)k2_12; // #3947
        vector_u32 bitwise_and_8; // #1930
        vand(bitwise_and_8, reinterpret_4, mask_ff, pset_b8(PAT_ALL), MODE_ZEROING); // #1931
        vector_u32 sub_10; // #1932
        vsub(sub_10, u255, bitwise_and_8, pset_b8(PAT_ALL), MODE_ZEROING); // #1933
        vector_s32 &reinterpret_5 = (vector_s32 &)sub_10; // #1934
        vector_s32 select_2; // #1935
        vsel(select_2, reinterpret_5, neg1_i, compare_2); // #1936
        vsts(
            (vector_u32 &)select_2, (__ubuf__ uint32_t *)(run_idx_ub + (1152)), 0, NORM_B32, pset_b8(PAT_ALL)); // #1937
        vector_bool compare_3 = pset_b32(PAT_ALL); // #1938
        vcmps_ne(compare_3, k3_12, (int32_t)(-2147483000), pset_b8(PAT_ALL)); // #1939
        vector_u32 &reinterpret_6 = (vector_u32 &)k3_12; // #3948
        vector_u32 bitwise_and_9; // #1943
        vand(bitwise_and_9, reinterpret_6, mask_ff, pset_b8(PAT_ALL), MODE_ZEROING); // #1944
        vector_u32 sub_11; // #1945
        vsub(sub_11, u255, bitwise_and_9, pset_b8(PAT_ALL), MODE_ZEROING); // #1946
        vector_s32 &reinterpret_7 = (vector_s32 &)sub_11; // #1947
        vector_s32 select_3; // #1948
        vsel(select_3, reinterpret_7, neg1_i, compare_3); // #1949
        vsts(
            (vector_u32 &)select_3, (__ubuf__ uint32_t *)(run_idx_ub + (1216)), 0, NORM_B32, pset_b8(PAT_ALL)); // #1950
        vector_bool compare_4 = pset_b32(PAT_ALL); // #1951
        vcmps_ne(compare_4, k4_12, (int32_t)(-2147483000), pset_b8(PAT_ALL)); // #1952
        vector_u32 &reinterpret_8 = (vector_u32 &)k4_12; // #3949
        vector_u32 bitwise_and_10; // #1956
        vand(bitwise_and_10, reinterpret_8, mask_ff, pset_b8(PAT_ALL), MODE_ZEROING); // #1957
        vector_u32 sub_12; // #1958
        vsub(sub_12, u255, bitwise_and_10, pset_b8(PAT_ALL), MODE_ZEROING); // #1959
        vector_s32 &reinterpret_9 = (vector_s32 &)sub_12; // #1960
        vector_s32 select_4; // #1961
        vsel(select_4, reinterpret_9, neg1_i, compare_4); // #1962
        vsts(
            (vector_u32 &)select_4, (__ubuf__ uint32_t *)(run_idx_ub + (1280)), 0, NORM_B32, pset_b8(PAT_ALL)); // #1963
        vector_bool compare_5 = pset_b32(PAT_ALL); // #1964
        vcmps_ne(compare_5, k5_12, (int32_t)(-2147483000), pset_b8(PAT_ALL)); // #1965
        vector_u32 &reinterpret_10 = (vector_u32 &)k5_12; // #3950
        vector_u32 bitwise_and_11; // #1969
        vand(bitwise_and_11, reinterpret_10, mask_ff, pset_b8(PAT_ALL), MODE_ZEROING); // #1970
        vector_u32 sub_13; // #1971
        vsub(sub_13, u255, bitwise_and_11, pset_b8(PAT_ALL), MODE_ZEROING); // #1972
        vector_s32 &reinterpret_11 = (vector_s32 &)sub_13; // #1973
        vector_s32 select_5; // #1974
        vsel(select_5, reinterpret_11, neg1_i, compare_5); // #1975
        vsts(
            (vector_u32 &)select_5, (__ubuf__ uint32_t *)(run_idx_ub + (1344)), 0, NORM_B32, pset_b8(PAT_ALL)); // #1976
        vector_bool compare_6 = pset_b32(PAT_ALL); // #1977
        vcmps_ne(compare_6, k6_12, (int32_t)(-2147483000), pset_b8(PAT_ALL)); // #1978
        vector_u32 &reinterpret_12 = (vector_u32 &)k6_12; // #3951
        vector_u32 bitwise_and_12; // #1982
        vand(bitwise_and_12, reinterpret_12, mask_ff, pset_b8(PAT_ALL), MODE_ZEROING); // #1983
        vector_u32 sub_14; // #1984
        vsub(sub_14, u255, bitwise_and_12, pset_b8(PAT_ALL), MODE_ZEROING); // #1985
        vector_s32 &reinterpret_13 = (vector_s32 &)sub_14; // #1986
        vector_s32 select_6; // #1987
        vsel(select_6, reinterpret_13, neg1_i, compare_6); // #1988
        vsts(
            (vector_u32 &)select_6, (__ubuf__ uint32_t *)(run_idx_ub + (1408)), 0, NORM_B32, pset_b8(PAT_ALL)); // #1989
        vector_bool compare_7 = pset_b32(PAT_ALL); // #1990
        vcmps_ne(compare_7, k7_12, (int32_t)(-2147483000), pset_b8(PAT_ALL)); // #1991
        vector_u32 &reinterpret_14 = (vector_u32 &)k7_12; // #3952
        vector_u32 bitwise_and_13; // #1995
        vand(bitwise_and_13, reinterpret_14, mask_ff, pset_b8(PAT_ALL), MODE_ZEROING); // #1996
        vector_u32 sub_15; // #1997
        vsub(sub_15, u255, bitwise_and_13, pset_b8(PAT_ALL), MODE_ZEROING); // #1998
        vector_s32 &reinterpret_15 = (vector_s32 &)sub_15; // #1999
        vector_s32 select_7; // #2000
        vsel(select_7, reinterpret_15, neg1_i, compare_7); // #2001
        vsts(
            (vector_u32 &)select_7, (__ubuf__ uint32_t *)(run_idx_ub + (1472)), 0, NORM_B32, pset_b8(PAT_ALL)); // #2002
        vector_bool compare_8 = pset_b32(PAT_ALL); // #2003
        vcmps_ne(compare_8, k8_12, (int32_t)(-2147483000), pset_b8(PAT_ALL)); // #2004
        vector_u32 &reinterpret_16 = (vector_u32 &)k8_12; // #3953
        vector_u32 bitwise_and_14; // #2008
        vand(bitwise_and_14, reinterpret_16, mask_ff, pset_b8(PAT_ALL), MODE_ZEROING); // #2009
        vector_u32 sub_16; // #2010
        vsub(sub_16, u255, bitwise_and_14, pset_b8(PAT_ALL), MODE_ZEROING); // #2011
        vector_s32 &reinterpret_17 = (vector_s32 &)sub_16; // #2012
        vector_s32 select_8; // #2013
        vsel(select_8, reinterpret_17, neg1_i, compare_8); // #2014
        vsts(
            (vector_u32 &)select_8, (__ubuf__ uint32_t *)(run_idx_ub + (1536)), 0, NORM_B32, pset_b8(PAT_ALL)); // #2015
        vector_bool compare_9 = pset_b32(PAT_ALL); // #2016
        vcmps_ne(compare_9, k9_12, (int32_t)(-2147483000), pset_b8(PAT_ALL)); // #2017
        vector_u32 &reinterpret_18 = (vector_u32 &)k9_12; // #3954
        vector_u32 bitwise_and_15; // #2021
        vand(bitwise_and_15, reinterpret_18, mask_ff, pset_b8(PAT_ALL), MODE_ZEROING); // #2022
        vector_u32 sub_17; // #2023
        vsub(sub_17, u255, bitwise_and_15, pset_b8(PAT_ALL), MODE_ZEROING); // #2024
        vector_s32 &reinterpret_19 = (vector_s32 &)sub_17; // #2025
        vector_s32 select_9; // #2026
        vsel(select_9, reinterpret_19, neg1_i, compare_9); // #2027
        vsts(
            (vector_u32 &)select_9, (__ubuf__ uint32_t *)(run_idx_ub + (1600)), 0, NORM_B32, pset_b8(PAT_ALL)); // #2028
        mem_bar(VST_VLD); // #2029
        vector_u32 lane_u; // #2030
        vci((vector_s32 &)lane_u, (int32_t)(0), INC_ORDER); // #2031
        vector_u32 zero_u; // #2032
        vbr(zero_u, (uint32_t)(0U)); // #2033
        vector_f32 neg_inf; // #2034
        vbr(neg_inf, (float)((-__builtin_inff()))); // #2035
        for (uint16_t pair_idx = 0; pair_idx < 5; pair_idx += 1) { // #3236
            const int32_t r0 = pair_idx * 2; // #679
            vector_s32 ci0; // #2036
            vlds((vector_u32 &)ci0, (__ubuf__ uint32_t *)run_idx_ub, (r0 + 16) * 64, NORM); // #681 #682 #2037
            vector_s32 ci1; // #2038
            vlds((vector_u32 &)ci1, (__ubuf__ uint32_t *)run_idx_ub, (r0 + 17) * 64, NORM); // #684 #685 #2039
            vector_bool vld0 = pset_b32(PAT_ALL); // #2040
            vcmps_ge(vld0, ci0, (int32_t)(0), pset_b8(PAT_ALL)); // #2041
            vector_bool vld1 = pset_b32(PAT_ALL); // #2042
            vcmps_ge(vld1, ci1, (int32_t)(0), pset_b8(PAT_ALL)); // #2043
            vector_u32 &reinterpret_20 = (vector_u32 &)ci0; // #2044
            vector_u32 sid0; // #2045
            vsel(sid0, reinterpret_20, zero_u, vld0); // #2046
            vector_u32 &reinterpret_21 = (vector_u32 &)ci1; // #2047
            vector_u32 sid1; // #2048
            vsel(sid1, reinterpret_21, zero_u, vld1); // #2049
            vector_u32 shift_left; // #2050
            vshls(shift_left, sid0, 6, pset_b8(PAT_ALL), MODE_ZEROING); // #2051
            vector_u32 add_5; // #2052
            vadd(add_5, shift_left, lane_u, pset_b8(PAT_ALL), MODE_ZEROING); // #2053
            vector_f32 gz0; // #2054
            // Native input precondition: active element indices are in [0, 16383].  // #2055
            vgather2_bc(gz0, (__ubuf__ float *)logits_t_ub, add_5, pset_b32(PAT_ALL)); // #2055
            vector_u32 shift_left_1; // #2056
            vshls(shift_left_1, sid1, 6, pset_b8(PAT_ALL), MODE_ZEROING); // #2057
            vector_u32 add_6; // #2058
            vadd(add_6, shift_left_1, lane_u, pset_b8(PAT_ALL), MODE_ZEROING); // #2059
            vector_f32 gz1; // #2060
            // Native input precondition: active element indices are in [0, 16383].  // #2061
            vgather2_bc(gz1, (__ubuf__ float *)logits_t_ub, add_6, pset_b32(PAT_ALL)); // #2061
            vector_f32 zc0; // #2062
            vmaxs(zc0, gz0, (float)(-88.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #2063
            vector_f32 zc1; // #2064
            vmaxs(zc1, gz1, (float)(-88.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #2065
            vector_f32 ep_g0; // #2066
            vexpdif(ep_g0, zero_f, zc0, pset_b8(PAT_ALL), PART_EVEN); // #2067
            vector_f32 ep_g1; // #2068
            vexpdif(ep_g1, zero_f, zc1, pset_b8(PAT_ALL), PART_EVEN); // #2069
            const bool cmp_3 = has_bias != 0; // #707
            vector_f32 gb0_1_state; // #3216
            vector_f32 gb1_1_state; // #3217
            if (cmp_3) { // #712
                vector_f32 gb0; // #2070
                // Native input precondition: active element indices are in [0, 255].  // #2071
                vgather2_bc(gb0, (__ubuf__ float *)bias_ub, sid0, pset_b32(PAT_ALL)); // #2071
                vector_f32 gb1; // #2072
                // Native input precondition: active element indices are in [0, 255].  // #2073
                vgather2_bc(gb1, (__ubuf__ float *)bias_ub, sid1, pset_b32(PAT_ALL)); // #2073
                vmov(gb0_1_state, gb0); // #3218
                vmov(gb1_1_state, gb1); // #3219
            } else {
                vmov(gb0_1_state, zero_f); // #3220
                vmov(gb1_1_state, zero_f); // #3221
            }
            vector_f32 gb0_1; // #3222
            vmov(gb0_1, gb0_1_state); // #3223
            vector_f32 gb1_1; // #3224
            vmov(gb1_1, gb1_1_state); // #3225
            vector_f32 d0; // #2074
            vadds(d0, ep_g0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #2075
            vector_f32 d1; // #2076
            vadds(d1, ep_g1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #2077
            vector_f32 p0_raw; // #2078
            vdiv(p0_raw, one_f, d0, pset_b8(PAT_ALL), MODE_ZEROING); // #2079
            vector_f32 p1_raw; // #2080
            vdiv(p1_raw, one_f, d1, pset_b8(PAT_ALL), MODE_ZEROING); // #2081
            vector_bool lt0 = pset_b32(PAT_ALL); // #2082
            vcmps_lt(lt0, gz0, (float)(-88.0f), pset_b8(PAT_ALL)); // #2083
            vector_bool lt1 = pset_b32(PAT_ALL); // #2084
            vcmps_lt(lt1, gz1, (float)(-88.0f), pset_b8(PAT_ALL)); // #2085
            vector_f32 gp0; // #2086
            vsel(gp0, zero_f, p0_raw, lt0); // #2087
            vector_f32 gp1; // #2088
            vsel(gp1, zero_f, p1_raw, lt1); // #2089
            vector_f32 gs0_1_state; // #3226
            vector_f32 gs1_1_state; // #3227
            if (cmp_3) { // #730
                vector_f32 gs0; // #2090
                vadd(gs0, gp0, gb0_1, pset_b8(PAT_ALL), MODE_ZEROING); // #2091
                vector_f32 gs1; // #2092
                vadd(gs1, gp1, gb1_1, pset_b8(PAT_ALL), MODE_ZEROING); // #2093
                vmov(gs0_1_state, gs0); // #3228
                vmov(gs1_1_state, gs1); // #3229
            } else {
                vmov(gs0_1_state, gp0); // #3230
                vmov(gs1_1_state, gp1); // #3231
            }
            vector_f32 gs0_1; // #3232
            vmov(gs0_1, gs0_1_state); // #3233
            vector_f32 gs1_1; // #3234
            vmov(gs1_1, gs1_1_state); // #3235
            vector_f32 select_10; // #2094
            vsel(select_10, gs0_1, neg_inf, vld0); // #2095
            vsts((vector_u32 &)select_10, (__ubuf__ uint32_t *)(run_sel_ub + ((r0 + 32) * 64)), 0, NORM_B32,
                pset_b8(PAT_ALL)); // #732 #733 #2096
            vector_f32 select_11; // #2097
            vsel(select_11, gs1_1, neg_inf, vld1); // #2098
            vsts((vector_u32 &)select_11, (__ubuf__ uint32_t *)(run_sel_ub + ((r0 + 33) * 64)), 0, NORM_B32,
                pset_b8(PAT_ALL)); // #736 #737 #2099
            vector_f32 select_12; // #2100
            vsel(select_12, gp0, zero_f, vld0); // #2101
            vsts((vector_u32 &)select_12, (__ubuf__ uint32_t *)(run_sel_ub + ((r0 + 42) * 64)), 0, NORM_B32,
                pset_b8(PAT_ALL)); // #740 #741 #2102
            vector_f32 select_13; // #2103
            vsel(select_13, gp1, zero_f, vld1); // #2104
            vsts((vector_u32 &)select_13, (__ubuf__ uint32_t *)(run_sel_ub + ((r0 + 43) * 64)), 0, NORM_B32,
                pset_b8(PAT_ALL)); // #744 #745 #2105
        }
        mem_bar(VST_VLD); // #2106
        vector_u32 u32_inf; // #2107
        vbr(u32_inf, (uint32_t)(65535U)); // #2108
        vector_u32 pk0_1_state; // #3237
        vmov(pk0_1_state, u32_inf); // #3238
        vector_u32 pk1_1_state; // #3239
        vmov(pk1_1_state, u32_inf); // #3240
        vector_u32 pk2_1_state; // #3241
        vmov(pk2_1_state, u32_inf); // #3242
        vector_u32 pk3_1_state; // #3243
        vmov(pk3_1_state, u32_inf); // #3244
        vector_u32 pk4_1_state; // #3245
        vmov(pk4_1_state, u32_inf); // #3246
        vector_u32 pk5_1_state; // #3247
        vmov(pk5_1_state, u32_inf); // #3248
        vector_u32 pk6_1_state; // #3249
        vmov(pk6_1_state, u32_inf); // #3250
        vector_u32 pk7_1_state; // #3251
        vmov(pk7_1_state, u32_inf); // #3252
        vector_f32 v0_1_state; // #3253
        vmov(v0_1_state, neg_inf); // #3254
        vector_f32 v1_1_state; // #3255
        vmov(v1_1_state, neg_inf); // #3256
        vector_f32 v2_1_state; // #3257
        vmov(v2_1_state, neg_inf); // #3258
        vector_f32 v3_1_state; // #3259
        vmov(v3_1_state, neg_inf); // #3260
        vector_f32 v4_1_state; // #3261
        vmov(v4_1_state, neg_inf); // #3262
        vector_f32 v5_1_state; // #3263
        vmov(v5_1_state, neg_inf); // #3264
        vector_f32 v6_1_state; // #3265
        vmov(v6_1_state, neg_inf); // #3266
        vector_f32 v7_1_state; // #3267
        vmov(v7_1_state, neg_inf); // #3268
        for (uint16_t r = 0; r < 10; r += 1) { // #3285
            vector_u32 &pk0_carry = (vector_u32 &)pk0_1_state; // #3269
            vector_u32 &pk1_carry = (vector_u32 &)pk1_1_state; // #3270
            vector_u32 &pk2_carry = (vector_u32 &)pk2_1_state; // #3271
            vector_u32 &pk3_carry = (vector_u32 &)pk3_1_state; // #3272
            vector_u32 &pk4_carry = (vector_u32 &)pk4_1_state; // #3273
            vector_u32 &pk5_carry = (vector_u32 &)pk5_1_state; // #3274
            vector_u32 &pk6_carry = (vector_u32 &)pk6_1_state; // #3275
            vector_u32 &pk7_carry = (vector_u32 &)pk7_1_state; // #3276
            vector_f32 &v0_carry = (vector_f32 &)v0_1_state; // #3277
            vector_f32 &v1_carry = (vector_f32 &)v1_1_state; // #3278
            vector_f32 &v2_carry = (vector_f32 &)v2_1_state; // #3279
            vector_f32 &v3_carry = (vector_f32 &)v3_1_state; // #3280
            vector_f32 &v4_carry = (vector_f32 &)v4_1_state; // #3281
            vector_f32 &v5_carry = (vector_f32 &)v5_1_state; // #3282
            vector_f32 &v6_carry = (vector_f32 &)v6_1_state; // #3283
            vector_f32 &v7_carry = (vector_f32 &)v7_1_state; // #3284
            vector_f32 gs; // #2109
            vlds(gs, (__ubuf__ float *)run_sel_ub, (r + 32) * 64, NORM); // #751 #752 #2110
            vector_s32 ci_raw; // #2111
            vlds((vector_u32 &)ci_raw, (__ubuf__ uint32_t *)run_idx_ub, (r + 16) * 64, NORM); // #754 #755 #2112
            vector_bool vld_ = pset_b32(PAT_ALL); // #2113
            vcmps_ge(vld_, ci_raw, (int32_t)(0), pset_b8(PAT_ALL)); // #2114
            vector_u32 &reinterpret_22 = (vector_u32 &)ci_raw; // #2115
            vector_u32 shift_left_2; // #2116
            vshls(shift_left_2, reinterpret_22, 4, pset_b8(PAT_ALL), MODE_ZEROING); // #2117
            vector_u32 add_13; // #2118
            vadds(add_13, shift_left_2, (uint32_t)((uint32_t)(r)), pset_b8(PAT_ALL), MODE_ZEROING); // #761 #2119
            vector_u32 pk_r; // #2120
            vsel(pk_r, add_13, u32_inf, vld_); // #2121
            vector_bool compare_10 = pset_b32(PAT_ALL); // #2122
            vcmp_gt(compare_10, gs, v7_carry, pset_b8(PAT_ALL)); // #2123
            vector_bool compare_11 = pset_b32(PAT_ALL); // #2124
            vcmp_eq(compare_11, gs, v7_carry, pset_b8(PAT_ALL)); // #2125
            vector_bool compare_12 = pset_b32(PAT_ALL); // #2126
            vcmp_lt(compare_12, pk_r, pk7_carry, pset_b8(PAT_ALL)); // #2127
            vector_bool mask_and = pset_b32(PAT_ALL); // #2128
            pand(mask_and, compare_11, compare_12, pset_b8(PAT_ALL)); // #2129
            vector_bool m7 = pset_b32(PAT_ALL); // #2130
            por(m7, compare_10, mask_and, pset_b8(PAT_ALL)); // #2131
            vector_bool compare_13 = pset_b32(PAT_ALL); // #2132
            vcmp_gt(compare_13, gs, v6_carry, pset_b8(PAT_ALL)); // #2133
            vector_bool compare_14 = pset_b32(PAT_ALL); // #2134
            vcmp_eq(compare_14, gs, v6_carry, pset_b8(PAT_ALL)); // #2135
            vector_bool compare_15 = pset_b32(PAT_ALL); // #2136
            vcmp_lt(compare_15, pk_r, pk6_carry, pset_b8(PAT_ALL)); // #2137
            vector_bool mask_and_1 = pset_b32(PAT_ALL); // #2138
            pand(mask_and_1, compare_14, compare_15, pset_b8(PAT_ALL)); // #2139
            vector_bool m6 = pset_b32(PAT_ALL); // #2140
            por(m6, compare_13, mask_and_1, pset_b8(PAT_ALL)); // #2141
            vector_f32 max_6; // #2142
            vmax(max_6, gs, v7_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2143
            vmin(v7_1_state, max_6, v6_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2145
            vector_u32 select_14; // #2146
            vsel(select_14, pk_r, pk7_carry, m7); // #2147
            vsel(pk7_1_state, pk6_carry, select_14, m6); // #2149
            vector_bool compare_16 = pset_b32(PAT_ALL); // #2150
            vcmp_gt(compare_16, gs, v5_carry, pset_b8(PAT_ALL)); // #2151
            vector_bool compare_17 = pset_b32(PAT_ALL); // #2152
            vcmp_eq(compare_17, gs, v5_carry, pset_b8(PAT_ALL)); // #2153
            vector_bool compare_18 = pset_b32(PAT_ALL); // #2154
            vcmp_lt(compare_18, pk_r, pk5_carry, pset_b8(PAT_ALL)); // #2155
            vector_bool mask_and_2 = pset_b32(PAT_ALL); // #2156
            pand(mask_and_2, compare_17, compare_18, pset_b8(PAT_ALL)); // #2157
            vector_bool m5 = pset_b32(PAT_ALL); // #2158
            por(m5, compare_16, mask_and_2, pset_b8(PAT_ALL)); // #2159
            vector_f32 max_7; // #2160
            vmax(max_7, gs, v6_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2161
            vmin(v6_1_state, max_7, v5_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2163
            vector_u32 select_15; // #2164
            vsel(select_15, pk_r, pk6_carry, m6); // #2165
            vsel(pk6_1_state, pk5_carry, select_15, m5); // #2167
            vector_bool compare_19 = pset_b32(PAT_ALL); // #2168
            vcmp_gt(compare_19, gs, v4_carry, pset_b8(PAT_ALL)); // #2169
            vector_bool compare_20 = pset_b32(PAT_ALL); // #2170
            vcmp_eq(compare_20, gs, v4_carry, pset_b8(PAT_ALL)); // #2171
            vector_bool compare_21 = pset_b32(PAT_ALL); // #2172
            vcmp_lt(compare_21, pk_r, pk4_carry, pset_b8(PAT_ALL)); // #2173
            vector_bool mask_and_3 = pset_b32(PAT_ALL); // #2174
            pand(mask_and_3, compare_20, compare_21, pset_b8(PAT_ALL)); // #2175
            vector_bool m4 = pset_b32(PAT_ALL); // #2176
            por(m4, compare_19, mask_and_3, pset_b8(PAT_ALL)); // #2177
            vector_f32 max_8; // #2178
            vmax(max_8, gs, v5_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2179
            vmin(v5_1_state, max_8, v4_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2181
            vector_u32 select_16; // #2182
            vsel(select_16, pk_r, pk5_carry, m5); // #2183
            vsel(pk5_1_state, pk4_carry, select_16, m4); // #2185
            vector_bool compare_22 = pset_b32(PAT_ALL); // #2186
            vcmp_gt(compare_22, gs, v3_carry, pset_b8(PAT_ALL)); // #2187
            vector_bool compare_23 = pset_b32(PAT_ALL); // #2188
            vcmp_eq(compare_23, gs, v3_carry, pset_b8(PAT_ALL)); // #2189
            vector_bool compare_24 = pset_b32(PAT_ALL); // #2190
            vcmp_lt(compare_24, pk_r, pk3_carry, pset_b8(PAT_ALL)); // #2191
            vector_bool mask_and_4 = pset_b32(PAT_ALL); // #2192
            pand(mask_and_4, compare_23, compare_24, pset_b8(PAT_ALL)); // #2193
            vector_bool m3 = pset_b32(PAT_ALL); // #2194
            por(m3, compare_22, mask_and_4, pset_b8(PAT_ALL)); // #2195
            vector_f32 max_9; // #2196
            vmax(max_9, gs, v4_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2197
            vmin(v4_1_state, max_9, v3_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2199
            vector_u32 select_17; // #2200
            vsel(select_17, pk_r, pk4_carry, m4); // #2201
            vsel(pk4_1_state, pk3_carry, select_17, m3); // #2203
            vector_bool compare_25 = pset_b32(PAT_ALL); // #2204
            vcmp_gt(compare_25, gs, v2_carry, pset_b8(PAT_ALL)); // #2205
            vector_bool compare_26 = pset_b32(PAT_ALL); // #2206
            vcmp_eq(compare_26, gs, v2_carry, pset_b8(PAT_ALL)); // #2207
            vector_bool compare_27 = pset_b32(PAT_ALL); // #2208
            vcmp_lt(compare_27, pk_r, pk2_carry, pset_b8(PAT_ALL)); // #2209
            vector_bool mask_and_5 = pset_b32(PAT_ALL); // #2210
            pand(mask_and_5, compare_26, compare_27, pset_b8(PAT_ALL)); // #2211
            vector_bool m2 = pset_b32(PAT_ALL); // #2212
            por(m2, compare_25, mask_and_5, pset_b8(PAT_ALL)); // #2213
            vector_f32 max_10; // #2214
            vmax(max_10, gs, v3_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2215
            vmin(v3_1_state, max_10, v2_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2217
            vector_u32 select_18; // #2218
            vsel(select_18, pk_r, pk3_carry, m3); // #2219
            vsel(pk3_1_state, pk2_carry, select_18, m2); // #2221
            vector_bool compare_28 = pset_b32(PAT_ALL); // #2222
            vcmp_gt(compare_28, gs, v1_carry, pset_b8(PAT_ALL)); // #2223
            vector_bool compare_29 = pset_b32(PAT_ALL); // #2224
            vcmp_eq(compare_29, gs, v1_carry, pset_b8(PAT_ALL)); // #2225
            vector_bool compare_30 = pset_b32(PAT_ALL); // #2226
            vcmp_lt(compare_30, pk_r, pk1_carry, pset_b8(PAT_ALL)); // #2227
            vector_bool mask_and_6 = pset_b32(PAT_ALL); // #2228
            pand(mask_and_6, compare_29, compare_30, pset_b8(PAT_ALL)); // #2229
            vector_bool m1 = pset_b32(PAT_ALL); // #2230
            por(m1, compare_28, mask_and_6, pset_b8(PAT_ALL)); // #2231
            vector_f32 max_11; // #2232
            vmax(max_11, gs, v2_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2233
            vmin(v2_1_state, max_11, v1_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2235
            vector_u32 select_19; // #2236
            vsel(select_19, pk_r, pk2_carry, m2); // #2237
            vsel(pk2_1_state, pk1_carry, select_19, m1); // #2239
            vector_bool compare_31 = pset_b32(PAT_ALL); // #2240
            vcmp_gt(compare_31, gs, v0_carry, pset_b8(PAT_ALL)); // #2241
            vector_bool compare_32 = pset_b32(PAT_ALL); // #2242
            vcmp_eq(compare_32, gs, v0_carry, pset_b8(PAT_ALL)); // #2243
            vector_bool compare_33 = pset_b32(PAT_ALL); // #2244
            vcmp_lt(compare_33, pk_r, pk0_carry, pset_b8(PAT_ALL)); // #2245
            vector_bool mask_and_7 = pset_b32(PAT_ALL); // #2246
            pand(mask_and_7, compare_32, compare_33, pset_b8(PAT_ALL)); // #2247
            vector_bool m0 = pset_b32(PAT_ALL); // #2248
            por(m0, compare_31, mask_and_7, pset_b8(PAT_ALL)); // #2249
            vector_f32 max_12; // #2250
            vmax(max_12, gs, v1_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2251
            vmin(v1_1_state, max_12, v0_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2253
            vector_u32 select_20; // #2254
            vsel(select_20, pk_r, pk1_carry, m1); // #2255
            vsel(pk1_1_state, pk0_carry, select_20, m0); // #2257
            vmax(v0_1_state, gs, v0_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2259
            vsel(pk0_1_state, pk_r, pk0_carry, m0); // #2261
        }
        vector_f32 v0_1; // #3286
        vmov(v0_1, v0_1_state); // #3287
        vector_f32 v1_1; // #3288
        vmov(v1_1, v1_1_state); // #3289
        vector_f32 v2_1; // #3290
        vmov(v2_1, v2_1_state); // #3291
        vector_f32 v3_1; // #3292
        vmov(v3_1, v3_1_state); // #3293
        vector_f32 v4_1; // #3294
        vmov(v4_1, v4_1_state); // #3295
        vector_f32 v5_1; // #3296
        vmov(v5_1, v5_1_state); // #3297
        vector_f32 v6_1; // #3298
        vmov(v6_1, v6_1_state); // #3299
        vector_f32 v7_1; // #3300
        vmov(v7_1, v7_1_state); // #3301
        const uint32_t e0_u = (uint32_t)(e0_val); // #837
        vector_u32 e0_v; // #2262
        vbr(e0_v, (uint32_t)(e0_u)); // #2263
        vector_u32 mask_15; // #2264
        vbr(mask_15, (uint32_t)(15U)); // #2265
        const bool cmp_5 = is_first == 0; // #840
        bool choice_state = false; // #3302
        if (cmp_5) { // #844
            choice_state = true; // #3303
        } else {
            choice_state = is_last == 0; // #841 #3304
        }
        const bool choice = (bool)(choice_state); // #3305
        if (choice) { // #853
            vsts(
                (vector_u32 &)v0_1, (__ubuf__ uint32_t *)(run_sel_ub + (1024)), 0, NORM_B32, pset_b8(PAT_ALL)); // #2266
            vsts(
                (vector_u32 &)v1_1, (__ubuf__ uint32_t *)(run_sel_ub + (1088)), 0, NORM_B32, pset_b8(PAT_ALL)); // #2267
            vsts(
                (vector_u32 &)v2_1, (__ubuf__ uint32_t *)(run_sel_ub + (1152)), 0, NORM_B32, pset_b8(PAT_ALL)); // #2268
            vsts(
                (vector_u32 &)v3_1, (__ubuf__ uint32_t *)(run_sel_ub + (1216)), 0, NORM_B32, pset_b8(PAT_ALL)); // #2269
            vsts(
                (vector_u32 &)v4_1, (__ubuf__ uint32_t *)(run_sel_ub + (1280)), 0, NORM_B32, pset_b8(PAT_ALL)); // #2270
            vsts(
                (vector_u32 &)v5_1, (__ubuf__ uint32_t *)(run_sel_ub + (1344)), 0, NORM_B32, pset_b8(PAT_ALL)); // #2271
            vsts(
                (vector_u32 &)v6_1, (__ubuf__ uint32_t *)(run_sel_ub + (1408)), 0, NORM_B32, pset_b8(PAT_ALL)); // #2272
            vsts(
                (vector_u32 &)v7_1, (__ubuf__ uint32_t *)(run_sel_ub + (1472)), 0, NORM_B32, pset_b8(PAT_ALL)); // #2273
        }
        vector_bool compare_34 = pset_b32(PAT_ALL); // #2274
        vcmp_lt(compare_34, pk0_1_state, u32_inf, pset_b8(PAT_ALL)); // #2275
        vector_u32 shift_right_3; // #2276
        vshrs(shift_right_3, pk0_1_state, 4, pset_b8(PAT_ALL), MODE_ZEROING); // #2277
        vector_u32 add_14; // #2278
        vadds(add_14, shift_right_3, (uint32_t)(e0_u), pset_b8(PAT_ALL), MODE_ZEROING); // #2279
        vector_u32 select_21; // #2280
        vsel(select_21, add_14, e0_v, compare_34); // #2281
        vector_s32 &reinterpret_23 = (vector_s32 &)select_21; // #2282
        vsts((vector_u32 &)reinterpret_23, (__ubuf__ uint32_t *)(run_idx_ub + (512)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2283
        vector_bool compare_35 = pset_b32(PAT_ALL); // #2284
        vcmp_lt(compare_35, pk1_1_state, u32_inf, pset_b8(PAT_ALL)); // #2285
        vector_u32 shift_right_4; // #2286
        vshrs(shift_right_4, pk1_1_state, 4, pset_b8(PAT_ALL), MODE_ZEROING); // #2287
        vector_u32 add_15; // #2288
        vadds(add_15, shift_right_4, (uint32_t)(e0_u), pset_b8(PAT_ALL), MODE_ZEROING); // #2289
        vector_u32 select_22; // #2290
        vsel(select_22, add_15, e0_v, compare_35); // #2291
        vector_s32 &reinterpret_24 = (vector_s32 &)select_22; // #2292
        vsts((vector_u32 &)reinterpret_24, (__ubuf__ uint32_t *)(run_idx_ub + (576)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2293
        vector_bool compare_36 = pset_b32(PAT_ALL); // #2294
        vcmp_lt(compare_36, pk2_1_state, u32_inf, pset_b8(PAT_ALL)); // #2295
        vector_u32 shift_right_5; // #2296
        vshrs(shift_right_5, pk2_1_state, 4, pset_b8(PAT_ALL), MODE_ZEROING); // #2297
        vector_u32 add_16; // #2298
        vadds(add_16, shift_right_5, (uint32_t)(e0_u), pset_b8(PAT_ALL), MODE_ZEROING); // #2299
        vector_u32 select_23; // #2300
        vsel(select_23, add_16, e0_v, compare_36); // #2301
        vector_s32 &reinterpret_25 = (vector_s32 &)select_23; // #2302
        vsts((vector_u32 &)reinterpret_25, (__ubuf__ uint32_t *)(run_idx_ub + (640)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2303
        vector_bool compare_37 = pset_b32(PAT_ALL); // #2304
        vcmp_lt(compare_37, pk3_1_state, u32_inf, pset_b8(PAT_ALL)); // #2305
        vector_u32 shift_right_6; // #2306
        vshrs(shift_right_6, pk3_1_state, 4, pset_b8(PAT_ALL), MODE_ZEROING); // #2307
        vector_u32 add_17; // #2308
        vadds(add_17, shift_right_6, (uint32_t)(e0_u), pset_b8(PAT_ALL), MODE_ZEROING); // #2309
        vector_u32 select_24; // #2310
        vsel(select_24, add_17, e0_v, compare_37); // #2311
        vector_s32 &reinterpret_26 = (vector_s32 &)select_24; // #2312
        vsts((vector_u32 &)reinterpret_26, (__ubuf__ uint32_t *)(run_idx_ub + (704)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2313
        vector_bool compare_38 = pset_b32(PAT_ALL); // #2314
        vcmp_lt(compare_38, pk4_1_state, u32_inf, pset_b8(PAT_ALL)); // #2315
        vector_u32 shift_right_7; // #2316
        vshrs(shift_right_7, pk4_1_state, 4, pset_b8(PAT_ALL), MODE_ZEROING); // #2317
        vector_u32 add_18; // #2318
        vadds(add_18, shift_right_7, (uint32_t)(e0_u), pset_b8(PAT_ALL), MODE_ZEROING); // #2319
        vector_u32 select_25; // #2320
        vsel(select_25, add_18, e0_v, compare_38); // #2321
        vector_s32 &reinterpret_27 = (vector_s32 &)select_25; // #2322
        vsts((vector_u32 &)reinterpret_27, (__ubuf__ uint32_t *)(run_idx_ub + (768)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2323
        vector_bool compare_39 = pset_b32(PAT_ALL); // #2324
        vcmp_lt(compare_39, pk5_1_state, u32_inf, pset_b8(PAT_ALL)); // #2325
        vector_u32 shift_right_8; // #2326
        vshrs(shift_right_8, pk5_1_state, 4, pset_b8(PAT_ALL), MODE_ZEROING); // #2327
        vector_u32 add_19; // #2328
        vadds(add_19, shift_right_8, (uint32_t)(e0_u), pset_b8(PAT_ALL), MODE_ZEROING); // #2329
        vector_u32 select_26; // #2330
        vsel(select_26, add_19, e0_v, compare_39); // #2331
        vector_s32 &reinterpret_28 = (vector_s32 &)select_26; // #2332
        vsts((vector_u32 &)reinterpret_28, (__ubuf__ uint32_t *)(run_idx_ub + (832)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2333
        vector_bool compare_40 = pset_b32(PAT_ALL); // #2334
        vcmp_lt(compare_40, pk6_1_state, u32_inf, pset_b8(PAT_ALL)); // #2335
        vector_u32 shift_right_9; // #2336
        vshrs(shift_right_9, pk6_1_state, 4, pset_b8(PAT_ALL), MODE_ZEROING); // #2337
        vector_u32 add_20; // #2338
        vadds(add_20, shift_right_9, (uint32_t)(e0_u), pset_b8(PAT_ALL), MODE_ZEROING); // #2339
        vector_u32 select_27; // #2340
        vsel(select_27, add_20, e0_v, compare_40); // #2341
        vector_s32 &reinterpret_29 = (vector_s32 &)select_27; // #2342
        vsts((vector_u32 &)reinterpret_29, (__ubuf__ uint32_t *)(run_idx_ub + (896)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2343
        vector_bool compare_41 = pset_b32(PAT_ALL); // #2344
        vcmp_lt(compare_41, pk7_1_state, u32_inf, pset_b8(PAT_ALL)); // #2345
        vector_u32 shift_right_10; // #2346
        vshrs(shift_right_10, pk7_1_state, 4, pset_b8(PAT_ALL), MODE_ZEROING); // #2347
        vector_u32 add_21; // #2348
        vadds(add_21, shift_right_10, (uint32_t)(e0_u), pset_b8(PAT_ALL), MODE_ZEROING); // #2349
        vector_u32 select_28; // #2350
        vsel(select_28, add_21, e0_v, compare_41); // #2351
        vector_s32 &reinterpret_30 = (vector_s32 &)select_28; // #2352
        vsts((vector_u32 &)reinterpret_30, (__ubuf__ uint32_t *)(run_idx_ub + (960)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2353
        vector_bool compare_42 = pset_b32(PAT_ALL); // #2354
        vcmp_lt(compare_42, pk0_1_state, u32_inf, pset_b8(PAT_ALL)); // #2355
        vector_u32 bitwise_and_16; // #2356
        vand(bitwise_and_16, pk0_1_state, mask_15, pset_b8(PAT_ALL), MODE_ZEROING); // #2357
        vector_u32 sl0; // #2358
        vsel(sl0, bitwise_and_16, zero_u, compare_42); // #2359
        vector_bool compare_43 = pset_b32(PAT_ALL); // #2360
        vcmp_lt(compare_43, pk1_1_state, u32_inf, pset_b8(PAT_ALL)); // #2361
        vector_u32 bitwise_and_17; // #2362
        vand(bitwise_and_17, pk1_1_state, mask_15, pset_b8(PAT_ALL), MODE_ZEROING); // #2363
        vector_u32 sl1; // #2364
        vsel(sl1, bitwise_and_17, zero_u, compare_43); // #2365
        vector_bool compare_44 = pset_b32(PAT_ALL); // #2366
        vcmp_lt(compare_44, pk2_1_state, u32_inf, pset_b8(PAT_ALL)); // #2367
        vector_u32 bitwise_and_18; // #2368
        vand(bitwise_and_18, pk2_1_state, mask_15, pset_b8(PAT_ALL), MODE_ZEROING); // #2369
        vector_u32 sl2; // #2370
        vsel(sl2, bitwise_and_18, zero_u, compare_44); // #2371
        vector_bool compare_45 = pset_b32(PAT_ALL); // #2372
        vcmp_lt(compare_45, pk3_1_state, u32_inf, pset_b8(PAT_ALL)); // #2373
        vector_u32 bitwise_and_19; // #2374
        vand(bitwise_and_19, pk3_1_state, mask_15, pset_b8(PAT_ALL), MODE_ZEROING); // #2375
        vector_u32 sl3; // #2376
        vsel(sl3, bitwise_and_19, zero_u, compare_45); // #2377
        vector_bool compare_46 = pset_b32(PAT_ALL); // #2378
        vcmp_lt(compare_46, pk4_1_state, u32_inf, pset_b8(PAT_ALL)); // #2379
        vector_u32 bitwise_and_20; // #2380
        vand(bitwise_and_20, pk4_1_state, mask_15, pset_b8(PAT_ALL), MODE_ZEROING); // #2381
        vector_u32 sl4; // #2382
        vsel(sl4, bitwise_and_20, zero_u, compare_46); // #2383
        vector_bool compare_47 = pset_b32(PAT_ALL); // #2384
        vcmp_lt(compare_47, pk5_1_state, u32_inf, pset_b8(PAT_ALL)); // #2385
        vector_u32 bitwise_and_21; // #2386
        vand(bitwise_and_21, pk5_1_state, mask_15, pset_b8(PAT_ALL), MODE_ZEROING); // #2387
        vector_u32 sl5; // #2388
        vsel(sl5, bitwise_and_21, zero_u, compare_47); // #2389
        vector_bool compare_48 = pset_b32(PAT_ALL); // #2390
        vcmp_lt(compare_48, pk6_1_state, u32_inf, pset_b8(PAT_ALL)); // #2391
        vector_u32 bitwise_and_22; // #2392
        vand(bitwise_and_22, pk6_1_state, mask_15, pset_b8(PAT_ALL), MODE_ZEROING); // #2393
        vector_u32 sl6; // #2394
        vsel(sl6, bitwise_and_22, zero_u, compare_48); // #2395
        vector_bool compare_49 = pset_b32(PAT_ALL); // #2396
        vcmp_lt(compare_49, pk7_1_state, u32_inf, pset_b8(PAT_ALL)); // #2397
        vector_u32 bitwise_and_23; // #2398
        vand(bitwise_and_23, pk7_1_state, mask_15, pset_b8(PAT_ALL), MODE_ZEROING); // #2399
        vector_u32 sl7; // #2400
        vsel(sl7, bitwise_and_23, zero_u, compare_49); // #2401
        vector_u32 shift_left_3; // #2402
        vshls(shift_left_3, sl0, 6, pset_b8(PAT_ALL), MODE_ZEROING); // #2403
        vector_u32 add_22; // #2404
        vadd(add_22, shift_left_3, lane_u, pset_b8(PAT_ALL), MODE_ZEROING); // #2405
        vector_f32 load_gather_bc; // #2406
        // Native input precondition: active element indices are in [0, 639].  // #2407
        vgather2_bc(load_gather_bc, (__ubuf__ float *)(run_sel_ub + (2688)), add_22, pset_b32(PAT_ALL)); // #2407
        vsts((vector_u32 &)load_gather_bc, (__ubuf__ uint32_t *)(run_sel_ub + (1536)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2408
        vector_u32 shift_left_4; // #2409
        vshls(shift_left_4, sl1, 6, pset_b8(PAT_ALL), MODE_ZEROING); // #2410
        vector_u32 add_23; // #2411
        vadd(add_23, shift_left_4, lane_u, pset_b8(PAT_ALL), MODE_ZEROING); // #2412
        vector_f32 load_gather_bc_1; // #2413
        // Native input precondition: active element indices are in [0, 639].  // #2414
        vgather2_bc(load_gather_bc_1, (__ubuf__ float *)(run_sel_ub + (2688)), add_23, pset_b32(PAT_ALL)); // #2414
        vsts((vector_u32 &)load_gather_bc_1, (__ubuf__ uint32_t *)(run_sel_ub + (1600)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2415
        vector_u32 shift_left_5; // #2416
        vshls(shift_left_5, sl2, 6, pset_b8(PAT_ALL), MODE_ZEROING); // #2417
        vector_u32 add_24; // #2418
        vadd(add_24, shift_left_5, lane_u, pset_b8(PAT_ALL), MODE_ZEROING); // #2419
        vector_f32 load_gather_bc_2; // #2420
        // Native input precondition: active element indices are in [0, 639].  // #2421
        vgather2_bc(load_gather_bc_2, (__ubuf__ float *)(run_sel_ub + (2688)), add_24, pset_b32(PAT_ALL)); // #2421
        vsts((vector_u32 &)load_gather_bc_2, (__ubuf__ uint32_t *)(run_sel_ub + (1664)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2422
        vector_u32 shift_left_6; // #2423
        vshls(shift_left_6, sl3, 6, pset_b8(PAT_ALL), MODE_ZEROING); // #2424
        vector_u32 add_25; // #2425
        vadd(add_25, shift_left_6, lane_u, pset_b8(PAT_ALL), MODE_ZEROING); // #2426
        vector_f32 load_gather_bc_3; // #2427
        // Native input precondition: active element indices are in [0, 639].  // #2428
        vgather2_bc(load_gather_bc_3, (__ubuf__ float *)(run_sel_ub + (2688)), add_25, pset_b32(PAT_ALL)); // #2428
        vsts((vector_u32 &)load_gather_bc_3, (__ubuf__ uint32_t *)(run_sel_ub + (1728)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2429
        vector_u32 shift_left_7; // #2430
        vshls(shift_left_7, sl4, 6, pset_b8(PAT_ALL), MODE_ZEROING); // #2431
        vector_u32 add_26; // #2432
        vadd(add_26, shift_left_7, lane_u, pset_b8(PAT_ALL), MODE_ZEROING); // #2433
        vector_f32 load_gather_bc_4; // #2434
        // Native input precondition: active element indices are in [0, 639].  // #2435
        vgather2_bc(load_gather_bc_4, (__ubuf__ float *)(run_sel_ub + (2688)), add_26, pset_b32(PAT_ALL)); // #2435
        vsts((vector_u32 &)load_gather_bc_4, (__ubuf__ uint32_t *)(run_sel_ub + (1792)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2436
        vector_u32 shift_left_8; // #2437
        vshls(shift_left_8, sl5, 6, pset_b8(PAT_ALL), MODE_ZEROING); // #2438
        vector_u32 add_27; // #2439
        vadd(add_27, shift_left_8, lane_u, pset_b8(PAT_ALL), MODE_ZEROING); // #2440
        vector_f32 load_gather_bc_5; // #2441
        // Native input precondition: active element indices are in [0, 639].  // #2442
        vgather2_bc(load_gather_bc_5, (__ubuf__ float *)(run_sel_ub + (2688)), add_27, pset_b32(PAT_ALL)); // #2442
        vsts((vector_u32 &)load_gather_bc_5, (__ubuf__ uint32_t *)(run_sel_ub + (1856)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2443
        vector_u32 shift_left_9; // #2444
        vshls(shift_left_9, sl6, 6, pset_b8(PAT_ALL), MODE_ZEROING); // #2445
        vector_u32 add_28; // #2446
        vadd(add_28, shift_left_9, lane_u, pset_b8(PAT_ALL), MODE_ZEROING); // #2447
        vector_f32 load_gather_bc_6; // #2448
        // Native input precondition: active element indices are in [0, 639].  // #2449
        vgather2_bc(load_gather_bc_6, (__ubuf__ float *)(run_sel_ub + (2688)), add_28, pset_b32(PAT_ALL)); // #2449
        vsts((vector_u32 &)load_gather_bc_6, (__ubuf__ uint32_t *)(run_sel_ub + (1920)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2450
        vector_u32 shift_left_10; // #2451
        vshls(shift_left_10, sl7, 6, pset_b8(PAT_ALL), MODE_ZEROING); // #2452
        vector_u32 add_29; // #2453
        vadd(add_29, shift_left_10, lane_u, pset_b8(PAT_ALL), MODE_ZEROING); // #2454
        vector_f32 load_gather_bc_7; // #2455
        // Native input precondition: active element indices are in [0, 639].  // #2456
        vgather2_bc(load_gather_bc_7, (__ubuf__ float *)(run_sel_ub + (2688)), add_29, pset_b32(PAT_ALL)); // #2456
        vsts((vector_u32 &)load_gather_bc_7, (__ubuf__ uint32_t *)(run_sel_ub + (1984)), 0, NORM_B32,
            pset_b8(PAT_ALL)); // #2457
        mem_bar(VST_VLD); // #2458
        if (is_first != 0) { // #983 #1126
            if (is_last == 0) { // #984 #1037
                for (uint16_t r_1 = 0; r_1 < k_val; r_1 += 1) { // #3306
                    vector_f32 load_1; // #2459
                    vlds(load_1, (__ubuf__ float *)run_sel_ub, (r_1 + 16) * 64, NORM); // #985 #986 #2460
                    const int32_t mul_12 = r_1 * 64; // #988
                    vsts((vector_u32 &)load_1, (__ubuf__ uint32_t *)(run_sel_ub + (mul_12)), 0, NORM_B32,
                        pset_b8(PAT_ALL)); // #2461
                    const int32_t mul_13 = mul_12 + 1536; // #991
                    vector_f32 load_2; // #2462
                    vlds(load_2, (__ubuf__ float *)run_sel_ub, mul_13, NORM); // #2463
                    const int32_t mul_14 = mul_12 + 512; // #994
                    vsts((vector_u32 &)load_2, (__ubuf__ uint32_t *)(run_sel_ub + (mul_14)), 0, NORM_B32,
                        pset_b8(PAT_ALL)); // #2464
                    vector_s32 load_3; // #2465
                    vlds((vector_u32 &)load_3, (__ubuf__ uint32_t *)run_idx_ub, mul_14, NORM); // #2466
                    vsts((vector_u32 &)load_3, (__ubuf__ uint32_t *)(run_idx_ub + (mul_12)), 0, NORM_B32,
                        pset_b8(PAT_ALL)); // #2467
                }
            } else {
                vector_f32 scale_v_2_state; // #3307
                if (route_norm != 0) { // #1003 #1017
                    vector_f32 l1_sum_1_state; // #3308
                    vmov(l1_sum_1_state, zero_f); // #3309
                    for (uint16_t r_2 = 0; r_2 < k_val; r_2 += 1) { // #3311
                        vector_f32 &l1_sum_carry = (vector_f32 &)l1_sum_1_state; // #3310
                        vector_f32 load_4; // #2468
                        vlds(load_4, (__ubuf__ float *)run_sel_ub, (r_2 + 24) * 64, NORM); // #1004 #1005 #2469
                        vadd(l1_sum_1_state, l1_sum_carry, load_4, pset_b8(PAT_ALL), MODE_ZEROING); // #2471
                    }
                    vector_f32 l1_sum_1; // #3312
                    vmov(l1_sum_1, l1_sum_1_state); // #3313
                    vector_f32 broadcast_58; // #2472
                    vbr(broadcast_58, (float)(route_scale)); // #2473
                    vector_f32 max_13; // #2474
                    vmaxs(max_13, l1_sum_1, (float)(norm_eps), pset_b8(PAT_ALL), MODE_ZEROING); // #2475
                    vector_f32 scale_v; // #2476
                    vdiv(scale_v, broadcast_58, max_13, pset_b8(PAT_ALL), MODE_ZEROING); // #2477
                    vmov(scale_v_2_state, scale_v); // #3314
                } else {
                    vector_f32 scale_v_1; // #2478
                    vbr(scale_v_1, (float)(route_scale)); // #2479
                    vmov(scale_v_2_state, scale_v_1); // #3315
                }
                vector_f32 scale_v_2; // #3316
                vmov(scale_v_2, scale_v_2_state); // #3317
                vector_u32 base_out; // #2480
                vmuls(base_out, lane_u, (uint32_t)((uint32_t)(k_val)), pset_b8(PAT_ALL), MODE_ZEROING); // #1018 #2481
                for (uint16_t r_3 = 0; r_3 < k_val; r_3 += 1) { // #3318
                    vector_f32 load_5; // #2482
                    vlds(load_5, (__ubuf__ float *)run_sel_ub, (r_3 + 24) * 64, NORM); // #1021 #1022 #2483
                    vector_f32 pr; // #2484
                    vmul(pr, load_5, scale_v_2, pset_b8(PAT_ALL), MODE_ZEROING); // #2485
                    vector_s32 ir; // #2486
                    vlds((vector_u32 &)ir, (__ubuf__ uint32_t *)run_idx_ub, (r_3 + 8) * 64, NORM); // #1025 #1026 #2487
                    const uint32_t r_u = (uint32_t)(r_3); // #1028
                    vector_u32 add_37; // #2488
                    vadds(add_37, base_out, (uint32_t)(r_u), pset_b8(PAT_ALL), MODE_ZEROING); // #2489
                    // Native input precondition: active element indices are in [0, 511].  // #2490
                    vscatter((vector_u32 &)pr, (__ubuf__ uint32_t *)out_probs_ub, add_37, pset_b8(PAT_ALL)); // #2490
                    vector_u32 add_38; // #2491
                    vadds(add_38, base_out, (uint32_t)(r_u), pset_b8(PAT_ALL), MODE_ZEROING); // #2492
                    // Native input precondition: active element indices are in [0, 511].  // #2493
                    vscatter((vector_u32 &)ir, (__ubuf__ uint32_t *)out_idx_ub, add_38, pset_b8(PAT_ALL)); // #2493
                }
            }
        } else {
            vector_u32 pa_1_state; // #3319
            vmov(pa_1_state, zero_u); // #3320
            vector_u32 pb_1_state; // #3321
            vmov(pb_1_state, zero_u); // #3322
            for (uint16_t r_4 = 0; r_4 < k_val; r_4 += 1) { // #3325
                vector_u32 &pa_carry = (vector_u32 &)pa_1_state; // #3323
                vector_u32 &pb_carry = (vector_u32 &)pb_1_state; // #3324
                vector_u32 shift_left_11; // #2494
                vshls(shift_left_11, pa_carry, 6, pset_b8(PAT_ALL), MODE_ZEROING); // #2495
                vector_u32 idx_a; // #2496
                vadd(idx_a, shift_left_11, lane_u, pset_b8(PAT_ALL), MODE_ZEROING); // #2497
                vector_u32 shift_left_12; // #2498
                vshls(shift_left_12, pb_carry, 6, pset_b8(PAT_ALL), MODE_ZEROING); // #2499
                vector_u32 idx_b; // #2500
                vadd(idx_b, shift_left_12, lane_u, pset_b8(PAT_ALL), MODE_ZEROING); // #2501
                vector_f32 va; // #2502
                // Native input precondition: active element indices are in [0, 511].  // #2503
                vgather2_bc(va, (__ubuf__ float *)run_sel_ub, idx_a, pset_b32(PAT_ALL)); // #2503
                vector_f32 vb; // #2504
                // Native input precondition: active element indices are in [0, 511].  // #2505
                vgather2_bc(vb, (__ubuf__ float *)(run_sel_ub + (1024)), idx_b, pset_b32(PAT_ALL)); // #2505
                vector_bool take_b = pset_b32(PAT_ALL); // #2506
                vcmp_gt(take_b, vb, va, pset_b8(PAT_ALL)); // #2507
                vector_f32 vo; // #2508
                vsel(vo, vb, va, take_b); // #2509
                vector_f32 pa_val; // #2510
                // Native input precondition: active element indices are in [0, 511].  // #2511
                vgather2_bc(pa_val, (__ubuf__ float *)(run_sel_ub + (512)), idx_a, pset_b32(PAT_ALL)); // #2511
                vector_f32 pb_val; // #2512
                // Native input precondition: active element indices are in [0, 511].  // #2513
                vgather2_bc(pb_val, (__ubuf__ float *)(run_sel_ub + (1536)), idx_b, pset_b32(PAT_ALL)); // #2513
                vector_f32 po; // #2514
                vsel(po, pb_val, pa_val, take_b); // #2515
                vector_s32 ia; // #2516
                // Native input precondition: active element indices are in [0, 511].  // #2517
                vgather2_bc(ia, (__ubuf__ int32_t *)run_idx_ub, idx_a, pset_b32(PAT_ALL)); // #2517
                vector_s32 ib; // #2518
                // Native input precondition: active element indices are in [0, 511].  // #2519
                vgather2_bc(ib, (__ubuf__ int32_t *)(run_idx_ub + (512)), idx_b, pset_b32(PAT_ALL)); // #2519
                vector_s32 io; // #2520
                vsel(io, ib, ia, take_b); // #2521
                vsts((vector_u32 &)vo, (__ubuf__ uint32_t *)(run_sel_ub + ((r_4 + 32) * 64)), 0, NORM_B32,
                    pset_b8(PAT_ALL)); // #1054 #1055 #2522
                vsts((vector_u32 &)po, (__ubuf__ uint32_t *)(run_sel_ub + ((r_4 + 40) * 64)), 0, NORM_B32,
                    pset_b8(PAT_ALL)); // #1057 #1058 #2523
                vsts((vector_u32 &)io, (__ubuf__ uint32_t *)(run_idx_ub + ((r_4 + 16) * 64)), 0, NORM_B32,
                    pset_b8(PAT_ALL)); // #1060 #1061 #2524
                vector_u32 add_42; // #2525
                vadds(add_42, pa_carry, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #2526
                vsel(pa_1_state, pa_carry, add_42, take_b); // #2528
                vector_u32 add_43; // #2529
                vadds(add_43, pb_carry, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #2530
                vsel(pb_1_state, add_43, pb_carry, take_b); // #2532
            }
            mem_bar(VST_VLD); // #2533
            if (is_last == 0) { // #1072 #1125
                for (uint16_t r_5 = 0; r_5 < k_val; r_5 += 1) { // #3326
                    vector_f32 load_6; // #2534
                    vlds(load_6, (__ubuf__ float *)run_sel_ub, (r_5 + 32) * 64, NORM); // #1073 #1074 #2535
                    const int32_t mul_24 = r_5 * 64; // #1076
                    vsts((vector_u32 &)load_6, (__ubuf__ uint32_t *)(run_sel_ub + (mul_24)), 0, NORM_B32,
                        pset_b8(PAT_ALL)); // #2536
                    const int32_t mul_25 = mul_24 + 2560; // #1079
                    vector_f32 load_7; // #2537
                    vlds(load_7, (__ubuf__ float *)run_sel_ub, mul_25, NORM); // #2538
                    const int32_t mul_26 = mul_24 + 512; // #1082
                    vsts((vector_u32 &)load_7, (__ubuf__ uint32_t *)(run_sel_ub + (mul_26)), 0, NORM_B32,
                        pset_b8(PAT_ALL)); // #2539
                    const int32_t mul_27 = mul_24 + 1024; // #1085
                    vector_s32 load_8; // #2540
                    vlds((vector_u32 &)load_8, (__ubuf__ uint32_t *)run_idx_ub, mul_27, NORM); // #2541
                    vsts((vector_u32 &)load_8, (__ubuf__ uint32_t *)(run_idx_ub + (mul_24)), 0, NORM_B32,
                        pset_b8(PAT_ALL)); // #2542
                }
            } else {
                vector_f32 scale_v_5_state; // #3327
                if (route_norm != 0) { // #1091 #1105
                    vector_f32 l1_sum_3_state; // #3328
                    vmov(l1_sum_3_state, zero_f); // #3329
                    for (uint16_t r_6 = 0; r_6 < k_val; r_6 += 1) { // #3331
                        vector_f32 &l1_sum_carry_1 = (vector_f32 &)l1_sum_3_state; // #3330
                        vector_f32 load_9; // #2543
                        vlds(load_9, (__ubuf__ float *)run_sel_ub, (r_6 + 40) * 64, NORM); // #1092 #1093 #2544
                        vadd(l1_sum_3_state, l1_sum_carry_1, load_9, pset_b8(PAT_ALL), MODE_ZEROING); // #2546
                    }
                    vector_f32 l1_sum_3; // #3332
                    vmov(l1_sum_3, l1_sum_3_state); // #3333
                    vector_f32 broadcast_67; // #2547
                    vbr(broadcast_67, (float)(route_scale)); // #2548
                    vector_f32 max_14; // #2549
                    vmaxs(max_14, l1_sum_3, (float)(norm_eps), pset_b8(PAT_ALL), MODE_ZEROING); // #2550
                    vector_f32 scale_v_3; // #2551
                    vdiv(scale_v_3, broadcast_67, max_14, pset_b8(PAT_ALL), MODE_ZEROING); // #2552
                    vmov(scale_v_5_state, scale_v_3); // #3334
                } else {
                    vector_f32 scale_v_4; // #2553
                    vbr(scale_v_4, (float)(route_scale)); // #2554
                    vmov(scale_v_5_state, scale_v_4); // #3335
                }
                vector_f32 scale_v_5; // #3336
                vmov(scale_v_5, scale_v_5_state); // #3337
                vector_u32 base_out_1; // #2555
                vmuls(base_out_1, lane_u, (uint32_t)((uint32_t)(k_val)), pset_b8(PAT_ALL), MODE_ZEROING); // #1106 #2556
                for (uint16_t r_7 = 0; r_7 < k_val; r_7 += 1) { // #3338
                    vector_f32 load_10; // #2557
                    vlds(load_10, (__ubuf__ float *)run_sel_ub, (r_7 + 40) * 64, NORM); // #1109 #1110 #2558
                    vector_f32 pr_1; // #2559
                    vmul(pr_1, load_10, scale_v_5, pset_b8(PAT_ALL), MODE_ZEROING); // #2560
                    vector_s32 ir_1; // #2561
                    vlds((vector_u32 &)ir_1, (__ubuf__ uint32_t *)run_idx_ub, (r_7 + 16) * 64,
                        NORM); // #1113 #1114 #2562
                    const uint32_t r_u_1 = (uint32_t)(r_7); // #1116
                    vector_u32 add_51; // #2563
                    vadds(add_51, base_out_1, (uint32_t)(r_u_1), pset_b8(PAT_ALL), MODE_ZEROING); // #2564
                    // Native input precondition: active element indices are in [0, 511].  // #2565
                    vscatter((vector_u32 &)pr_1, (__ubuf__ uint32_t *)out_probs_ub, add_51, pset_b8(PAT_ALL)); // #2565
                    vector_u32 add_52; // #2566
                    vadds(add_52, base_out_1, (uint32_t)(r_u_1), pset_b8(PAT_ALL), MODE_ZEROING); // #2567
                    // Native input precondition: active element indices are in [0, 511].  // #2568
                    vscatter((vector_u32 &)ir_1, (__ubuf__ uint32_t *)out_idx_ub, add_52, pset_b8(PAT_ALL)); // #2568
                }
            }
        }
    }
}

__aicore__ inline void vf_sigmoid_topk_rowmajor(__ubuf__ float *logits_ub, __ubuf__ float *bias_ub,
    __ubuf__ float *run_sel_ub, __ubuf__ float *out_probs_ub, __ubuf__ int32_t *out_idx_ub, int32_t m_valid, int32_t e0,
    int32_t n_len, int32_t k_val, int32_t has_bias, int32_t is_first, int32_t is_last, int32_t route_norm,
    float route_scale, float norm_eps) {
    __VEC_SCOPE__ {
        const int32_t n_rows = Min(m_valid, 64); // #1132
        const int32_t k_cnt = Min(k_val, 64); // #1134
        const uint32_t e0_u = (uint32_t)(e0); // #1135
        const int32_t c0_len = Min(Max(n_len, 0), 64); // #1136 #1137
        const int32_t c1_len = Min(Max(n_len - 64, 0), 64); // #1138 #1139 #1140
        const int32_t c2_len = Min(Max(n_len - 128, 0), 64); // #1141 #1142 #1143
        const int32_t c3_len = Min(Max(n_len - 192, 0), 64); // #1144 #1145 #1146
        vector_bool m_c0 = pset_b32(PAT_ALL); // #2569
        uint32_t m_c0_count = c0_len; // #2570
        m_c0 = plt_b32((uint32_t &)m_c0_count, POST_UPDATE); // #2571
        vector_bool m_c1 = pset_b32(PAT_ALL); // #2572
        uint32_t m_c1_count = c1_len; // #2573
        m_c1 = plt_b32((uint32_t &)m_c1_count, POST_UPDATE); // #2574
        vector_bool m_c2 = pset_b32(PAT_ALL); // #2575
        uint32_t m_c2_count = c2_len; // #2576
        m_c2 = plt_b32((uint32_t &)m_c2_count, POST_UPDATE); // #2577
        vector_bool m_c3 = pset_b32(PAT_ALL); // #2578
        uint32_t m_c3_count = c3_len; // #2579
        m_c3 = plt_b32((uint32_t &)m_c3_count, POST_UPDATE); // #2580
        vector_bool k_mask = pset_b32(PAT_ALL); // #2581
        uint32_t k_mask_count = k_cnt; // #2582
        k_mask = plt_b32((uint32_t &)k_mask_count, POST_UPDATE); // #2583
        vector_u32 lane_u; // #2584
        vci((vector_s32 &)lane_u, (int32_t)(0), INC_ORDER); // #2585
        vector_f32 zero_f; // #2586
        vbr(zero_f, (float)(0.0f)); // #2587
        vector_f32 one_f; // #2588
        vbr(one_f, (float)(1.0f)); // #2589
        vector_f32 neg_inf; // #2590
        vbr(neg_inf, (float)((-__builtin_inff()))); // #2591
        vector_f32 pos_inf; // #2592
        vbr(pos_inf, (float)(__builtin_inff())); // #2593
        vector_u32 zero_u; // #2594
        vbr(zero_u, (uint32_t)(0U)); // #2595
        const bool cmp = has_bias != 0; // #1158
        vector_f32 b0_state; // #3339
        if (cmp) { // #1163
            vector_f32 load; // #2596
            vlds(load, (__ubuf__ float *)bias_ub, 0, NORM); // #2597
            vector_f32 select; // #2598
            vsel(select, load, zero_f, m_c0); // #2599
            vmov(b0_state, select); // #3340
        } else {
            vmov(b0_state, zero_f); // #3341
        }
        vector_f32 b0; // #3342
        vmov(b0, b0_state); // #3343
        bool choice_state = false; // #3344
        if (cmp) { // #1168
            choice_state = n_len > 64; // #1165 #3345
        } else {
            choice_state = false; // #3346
        }
        const bool choice = (bool)(choice_state); // #3347
        vector_f32 b1_state; // #3348
        if (choice) { // #1173
            vector_f32 load_1; // #2600
            vlds(load_1, (__ubuf__ float *)(bias_ub + (64)), 0, NORM); // #2601
            vector_f32 select_1; // #2602
            vsel(select_1, load_1, zero_f, m_c1); // #2603
            vmov(b1_state, select_1); // #3349
        } else {
            vmov(b1_state, zero_f); // #3350
        }
        vector_f32 b1; // #3351
        vmov(b1, b1_state); // #3352
        bool choice_1_state = false; // #3353
        if (cmp) { // #1178
            choice_1_state = n_len > 128; // #1175 #3354
        } else {
            choice_1_state = false; // #3355
        }
        const bool choice_1 = (bool)(choice_1_state); // #3356
        vector_f32 b2_state; // #3357
        if (choice_1) { // #1183
            vector_f32 load_2; // #2604
            vlds(load_2, (__ubuf__ float *)(bias_ub + (128)), 0, NORM); // #2605
            vector_f32 select_2; // #2606
            vsel(select_2, load_2, zero_f, m_c2); // #2607
            vmov(b2_state, select_2); // #3358
        } else {
            vmov(b2_state, zero_f); // #3359
        }
        vector_f32 b2; // #3360
        vmov(b2, b2_state); // #3361
        bool choice_2_state = false; // #3362
        if (cmp) { // #1188
            choice_2_state = n_len > 192; // #1185 #3363
        } else {
            choice_2_state = false; // #3364
        }
        const bool choice_2 = (bool)(choice_2_state); // #3365
        vector_f32 b3_state; // #3366
        if (choice_2) { // #1193
            vector_f32 load_3; // #2608
            vlds(load_3, (__ubuf__ float *)(bias_ub + (192)), 0, NORM); // #2609
            vector_f32 select_3; // #2610
            vsel(select_3, load_3, zero_f, m_c3); // #2611
            vmov(b3_state, select_3); // #3367
        } else {
            vmov(b3_state, zero_f); // #3368
        }
        vector_f32 b3; // #3369
        vmov(b3, b3_state); // #3370
        for (uint16_t row = 0; row < n_rows; row += 1) { // #3478
            const int32_t row_in = row * 256; // #1194
            const int32_t row_out = row * 64; // #1195
            vector_u32 i_run_1_state; // #3371
            vector_f32 p_run_1_state; // #3372
            vector_f32 s_run_1_state; // #3373
            if (is_first == 0) { // #1196 #1203
                vector_f32 s_run; // #2612
                vlds(s_run, (__ubuf__ float *)(run_sel_ub + (row_out)), 0, NORM); // #2613
                vector_f32 p_run; // #2614
                vlds(p_run, (__ubuf__ float *)(out_probs_ub + (row_out)), 0, NORM); // #2615
                vector_s32 load_4; // #2616
                vlds((vector_u32 &)load_4, (__ubuf__ uint32_t *)(out_idx_ub + (row_out)), 0, NORM); // #2617
                vector_u32 &i_run = (vector_u32 &)load_4; // #3962
                vmov(i_run_1_state, i_run); // #3374
                vmov(p_run_1_state, p_run); // #3375
                vmov(s_run_1_state, s_run); // #3376
            } else {
                vmov(i_run_1_state, zero_u); // #3377
                vmov(p_run_1_state, zero_f); // #3378
                vmov(s_run_1_state, neg_inf); // #3379
            }
            vector_u32 i_run_1; // #3380
            vmov(i_run_1, i_run_1_state); // #3381
            vector_f32 p_run_1; // #3382
            vmov(p_run_1, p_run_1_state); // #3383
            vector_f32 s_run_1; // #3384
            vmov(s_run_1, s_run_1_state); // #3385
            vector_f32 z0; // #2621
            vlds(z0, (__ubuf__ float *)(logits_ub + (row_in)), 0, NORM); // #2622
            vector_bool compare = pset_b32(PAT_ALL); // #2623
            vcmps_lt(compare, z0, (float)(-88.0f), pset_b8(PAT_ALL)); // #2624
            vector_f32 max_6; // #2625
            vmaxs(max_6, z0, (float)(-88.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #2626
            vector_f32 expsub; // #2627
            vexpdif(expsub, zero_f, max_6, pset_b8(PAT_ALL), PART_EVEN); // #2628
            vector_f32 add; // #2629
            vadds(add, expsub, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #2630
            vector_f32 div; // #2631
            vdiv(div, one_f, add, pset_b8(PAT_ALL), MODE_ZEROING); // #2632
            vector_f32 p0; // #2633
            vsel(p0, zero_f, div, compare); // #2634
            vector_f32 s0; // #2635
            vadd(s0, p0, b0, pset_b8(PAT_ALL), MODE_ZEROING); // #2636
            vector_bool compare_1 = pset_b32(PAT_ALL); // #2637
            vcmp_ne(compare_1, s0, s0, pset_b8(PAT_ALL)); // #2638
            vector_f32 max_7; // #2639
            vmaxs(max_7, s0, (float)(-3.4028234663852886e+38f), pset_b8(PAT_ALL), MODE_ZEROING); // #2640
            vector_f32 min_; // #2641
            vmins(min_, max_7, (float)(3.4028234663852886e+38f), pset_b8(PAT_ALL), MODE_ZEROING); // #2642
            vector_f32 s0_1; // #2643
            vsel(s0_1, pos_inf, min_, compare_1); // #2644
            vector_f32 s0_2; // #2645
            vsel(s0_2, s0_1, neg_inf, m_c0); // #2646
            vector_f32 p1_1_state; // #3386
            vector_f32 s1_3_state; // #3387
            if (n_len > 64) { // #1222 #1244
                vector_f32 z1; // #2647
                vlds(z1, (__ubuf__ float *)(logits_ub + (row_in + 64)), 0, NORM); // #1223 #2648
                vector_bool compare_2 = pset_b32(PAT_ALL); // #2649
                vcmps_lt(compare_2, z1, (float)(-88.0f), pset_b8(PAT_ALL)); // #2650
                vector_f32 max_8; // #2651
                vmaxs(max_8, z1, (float)(-88.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #2652
                vector_f32 expsub_1; // #2653
                vexpdif(expsub_1, zero_f, max_8, pset_b8(PAT_ALL), PART_EVEN); // #2654
                vector_f32 add_2; // #2655
                vadds(add_2, expsub_1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #2656
                vector_f32 div_1; // #2657
                vdiv(div_1, one_f, add_2, pset_b8(PAT_ALL), MODE_ZEROING); // #2658
                vector_f32 p1; // #2659
                vsel(p1, zero_f, div_1, compare_2); // #2660
                vector_f32 s1; // #2661
                vadd(s1, p1, b1, pset_b8(PAT_ALL), MODE_ZEROING); // #2662
                vector_bool compare_3 = pset_b32(PAT_ALL); // #2663
                vcmp_ne(compare_3, s1, s1, pset_b8(PAT_ALL)); // #2664
                vector_f32 max_9; // #2665
                vmaxs(max_9, s1, (float)(-3.4028234663852886e+38f), pset_b8(PAT_ALL), MODE_ZEROING); // #2666
                vector_f32 min_1; // #2667
                vmins(min_1, max_9, (float)(3.4028234663852886e+38f), pset_b8(PAT_ALL), MODE_ZEROING); // #2668
                vector_f32 s1_1; // #2669
                vsel(s1_1, pos_inf, min_1, compare_3); // #2670
                vector_f32 s1_2; // #2671
                vsel(s1_2, s1_1, neg_inf, m_c1); // #2672
                vmov(p1_1_state, p1); // #3388
                vmov(s1_3_state, s1_2); // #3389
            } else {
                vmov(p1_1_state, zero_f); // #3390
                vmov(s1_3_state, neg_inf); // #3391
            }
            vector_f32 p1_1; // #3392
            vmov(p1_1, p1_1_state); // #3393
            vector_f32 s1_3; // #3394
            vmov(s1_3, s1_3_state); // #3395
            vector_f32 p2_1_state; // #3396
            vector_f32 p3_1_state; // #3397
            vector_f32 s2_3_state; // #3398
            vector_f32 s3_3_state; // #3399
            if (n_len > 128) { // #1245 #1286
                vector_f32 z2; // #2673
                vlds(z2, (__ubuf__ float *)(logits_ub + (row_in + 128)), 0, NORM); // #1246 #2674
                vector_bool compare_4 = pset_b32(PAT_ALL); // #2675
                vcmps_lt(compare_4, z2, (float)(-88.0f), pset_b8(PAT_ALL)); // #2676
                vector_f32 max_10; // #2677
                vmaxs(max_10, z2, (float)(-88.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #2678
                vector_f32 expsub_2; // #2679
                vexpdif(expsub_2, zero_f, max_10, pset_b8(PAT_ALL), PART_EVEN); // #2680
                vector_f32 add_4; // #2681
                vadds(add_4, expsub_2, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #2682
                vector_f32 div_2; // #2683
                vdiv(div_2, one_f, add_4, pset_b8(PAT_ALL), MODE_ZEROING); // #2684
                vector_f32 p2; // #2685
                vsel(p2, zero_f, div_2, compare_4); // #2686
                vector_f32 s2; // #2687
                vadd(s2, p2, b2, pset_b8(PAT_ALL), MODE_ZEROING); // #2688
                vector_bool compare_5 = pset_b32(PAT_ALL); // #2689
                vcmp_ne(compare_5, s2, s2, pset_b8(PAT_ALL)); // #2690
                vector_f32 max_11; // #2691
                vmaxs(max_11, s2, (float)(-3.4028234663852886e+38f), pset_b8(PAT_ALL), MODE_ZEROING); // #2692
                vector_f32 min_2; // #2693
                vmins(min_2, max_11, (float)(3.4028234663852886e+38f), pset_b8(PAT_ALL), MODE_ZEROING); // #2694
                vector_f32 s2_1; // #2695
                vsel(s2_1, pos_inf, min_2, compare_5); // #2696
                vector_f32 s2_2; // #2697
                vsel(s2_2, s2_1, neg_inf, m_c2); // #2698
                vector_f32 z3; // #2699
                vlds(z3, (__ubuf__ float *)(logits_ub + (row_in + 192)), 0, NORM); // #1265 #2700
                vector_bool compare_6 = pset_b32(PAT_ALL); // #2701
                vcmps_lt(compare_6, z3, (float)(-88.0f), pset_b8(PAT_ALL)); // #2702
                vector_f32 max_12; // #2703
                vmaxs(max_12, z3, (float)(-88.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #2704
                vector_f32 expsub_3; // #2705
                vexpdif(expsub_3, zero_f, max_12, pset_b8(PAT_ALL), PART_EVEN); // #2706
                vector_f32 add_6; // #2707
                vadds(add_6, expsub_3, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #2708
                vector_f32 div_3; // #2709
                vdiv(div_3, one_f, add_6, pset_b8(PAT_ALL), MODE_ZEROING); // #2710
                vector_f32 p3; // #2711
                vsel(p3, zero_f, div_3, compare_6); // #2712
                vector_f32 s3; // #2713
                vadd(s3, p3, b3, pset_b8(PAT_ALL), MODE_ZEROING); // #2714
                vector_bool compare_7 = pset_b32(PAT_ALL); // #2715
                vcmp_ne(compare_7, s3, s3, pset_b8(PAT_ALL)); // #2716
                vector_f32 max_13; // #2717
                vmaxs(max_13, s3, (float)(-3.4028234663852886e+38f), pset_b8(PAT_ALL), MODE_ZEROING); // #2718
                vector_f32 min_3; // #2719
                vmins(min_3, max_13, (float)(3.4028234663852886e+38f), pset_b8(PAT_ALL), MODE_ZEROING); // #2720
                vector_f32 s3_1; // #2721
                vsel(s3_1, pos_inf, min_3, compare_7); // #2722
                vector_f32 s3_2; // #2723
                vsel(s3_2, s3_1, neg_inf, m_c3); // #2724
                vmov(p2_1_state, p2); // #3400
                vmov(p3_1_state, p3); // #3401
                vmov(s2_3_state, s2_2); // #3402
                vmov(s3_3_state, s3_2); // #3403
            } else {
                vmov(p2_1_state, zero_f); // #3404
                vmov(p3_1_state, zero_f); // #3405
                vmov(s2_3_state, neg_inf); // #3406
                vmov(s3_3_state, neg_inf); // #3407
            }
            vector_f32 p2_1; // #3408
            vmov(p2_1, p2_1_state); // #3409
            vector_f32 p3_1; // #3410
            vmov(p3_1, p3_1_state); // #3411
            vector_f32 s2_3; // #3412
            vmov(s2_3, s2_3_state); // #3413
            vector_f32 s3_3; // #3414
            vmov(s3_3, s3_3_state); // #3415
            vector_u32 new_i_1_state; // #3416
            vmov(new_i_1_state, zero_u); // #3417
            vector_f32 new_p_1_state; // #3418
            vmov(new_p_1_state, zero_f); // #3419
            vector_f32 new_s_1_state; // #3420
            vmov(new_s_1_state, neg_inf); // #3421
            vector_u32 run_pos_2_state; // #3422
            vmov(run_pos_2_state, zero_u); // #3423
            vector_f32 s0_4_state; // #3424
            vmov(s0_4_state, s0_2); // #3425
            vector_f32 s1_5_state; // #3426
            vmov(s1_5_state, s1_3); // #3427
            vector_f32 s2_5_state; // #3428
            vmov(s2_5_state, s2_3); // #3429
            vector_f32 s3_5_state; // #3430
            vmov(s3_5_state, s3_3); // #3431
            for (uint16_t r = 0; r < k_cnt; r += 1) { // #3466
                vector_u32 &new_i_carry = (vector_u32 &)new_i_1_state; // #3432
                vector_f32 &new_p_carry = (vector_f32 &)new_p_1_state; // #3433
                vector_f32 &new_s_carry = (vector_f32 &)new_s_1_state; // #3434
                vector_u32 &run_pos_carry = (vector_u32 &)run_pos_2_state; // #3435
                vector_f32 &s0_carry = (vector_f32 &)s0_4_state; // #3436
                vector_f32 &s1_carry = (vector_f32 &)s1_5_state; // #3437
                vector_f32 &s2_carry = (vector_f32 &)s2_5_state; // #3438
                vector_f32 &s3_carry = (vector_f32 &)s3_5_state; // #3439
                const uint32_t r_u = (uint32_t)(r); // #1287
                vector_f32 mx0; // #2725
                vcmax(mx0, s0_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2726
                vector_f32 v0; // #2727
                vdup(v0, mx0, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING); // #2728
                vector_u32 i0; // #2729
                vector_u32 &i0_bits = (vector_u32 &)mx0; // #2730
                vector_u32 i0_lane; // #2731
                vbr(i0_lane, (uint32_t)(1U)); // #2732
                vselr((vector_u32 &)i0, (vector_u32 &)i0_bits, (vector_u32 &)i0_lane); // #2733
                vector_f32 mx1; // #2734
                vcmax(mx1, s1_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2735
                vector_f32 v1; // #2736
                vdup(v1, mx1, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING); // #2737
                vector_u32 reduction_index; // #2738
                vector_u32 &reduction_index_bits = (vector_u32 &)mx1; // #2739
                vector_u32 reduction_index_lane; // #2740
                vbr(reduction_index_lane, (uint32_t)(1U)); // #2741
                vselr((vector_u32 &)reduction_index, (vector_u32 &)reduction_index_bits,
                    (vector_u32 &)reduction_index_lane); // #2742
                vector_u32 i1; // #2743
                vadds(i1, reduction_index, (uint32_t)(64U), pset_b8(PAT_ALL), MODE_ZEROING); // #2744
                vector_f32 mx2; // #2745
                vcmax(mx2, s2_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2746
                vector_f32 v2; // #2747
                vdup(v2, mx2, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING); // #2748
                vector_u32 reduction_index_1; // #2749
                vector_u32 &reduction_index_1_bits = (vector_u32 &)mx2; // #2750
                vector_u32 reduction_index_1_lane; // #2751
                vbr(reduction_index_1_lane, (uint32_t)(1U)); // #2752
                vselr((vector_u32 &)reduction_index_1, (vector_u32 &)reduction_index_1_bits,
                    (vector_u32 &)reduction_index_1_lane); // #2753
                vector_u32 i2; // #2754
                vadds(i2, reduction_index_1, (uint32_t)(128U), pset_b8(PAT_ALL), MODE_ZEROING); // #2755
                vector_f32 mx3; // #2756
                vcmax(mx3, s3_carry, pset_b8(PAT_ALL), MODE_ZEROING); // #2757
                vector_f32 v3; // #2758
                vdup(v3, mx3, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING); // #2759
                vector_u32 reduction_index_2; // #2760
                vector_u32 &reduction_index_2_bits = (vector_u32 &)mx3; // #2761
                vector_u32 reduction_index_2_lane; // #2762
                vbr(reduction_index_2_lane, (uint32_t)(1U)); // #2763
                vselr((vector_u32 &)reduction_index_2, (vector_u32 &)reduction_index_2_bits,
                    (vector_u32 &)reduction_index_2_lane); // #2764
                vector_u32 i3; // #2765
                vadds(i3, reduction_index_2, (uint32_t)(192U), pset_b8(PAT_ALL), MODE_ZEROING); // #2766
                vector_bool t01 = pset_b32(PAT_ALL); // #2767
                vcmp_gt(t01, v1, v0, pset_b8(PAT_ALL)); // #2768
                vector_f32 v01; // #2769
                vsel(v01, v1, v0, t01); // #2770
                vector_u32 i01; // #2771
                vsel(i01, i1, i0, t01); // #2772
                vector_bool t23 = pset_b32(PAT_ALL); // #2773
                vcmp_gt(t23, v3, v2, pset_b8(PAT_ALL)); // #2774
                vector_f32 v23; // #2775
                vsel(v23, v3, v2, t23); // #2776
                vector_u32 i23; // #2777
                vsel(i23, i3, i2, t23); // #2778
                vector_bool t_hi = pset_b32(PAT_ALL); // #2779
                vcmp_gt(t_hi, v23, v01, pset_b8(PAT_ALL)); // #2780
                vector_f32 chunk_v; // #2781
                vsel(chunk_v, v23, v01, t_hi); // #2782
                vector_u32 chunk_i_local; // #2783
                vsel(chunk_i_local, i23, i01, t_hi); // #2784
                vector_u32 broadcast_23; // #2785
                vbr(broadcast_23, (uint32_t)(63U)); // #2786
                vector_u32 local_idx; // #2787
                vand(local_idx, chunk_i_local, broadcast_23, pset_b8(PAT_ALL), MODE_ZEROING); // #2788
                vector_f32 p01; // #2789
                vsel(p01, p1_1, p0, t01); // #2790
                vector_f32 p23; // #2791
                vsel(p23, p3_1, p2_1, t23); // #2792
                vector_f32 p_win; // #2793
                vsel(p_win, p23, p01, t_hi); // #2794
                vector_f32 chunk_p; // #2795
                vselr((vector_u32 &)chunk_p, (vector_u32 &)p_win, (vector_u32 &)local_idx); // #2796
                vector_u32 chunk_i; // #2797
                vadds(chunk_i, chunk_i_local, (uint32_t)(e0_u), pset_b8(PAT_ALL), MODE_ZEROING); // #2798
                vector_u32 best_i_1_state; // #3440
                vector_f32 best_p_1_state; // #3441
                vector_f32 best_v_1_state; // #3442
                vector_bool eq_lane_2_state = pset_b32(PAT_ALL); // #3443
                vector_u32 run_pos_1_state; // #3444
                if (is_first != 0) { // #1323 #1341
                    vector_bool eq_lane = pset_b32(PAT_ALL); // #2799
                    vcmp_eq(eq_lane, lane_u, local_idx, pset_b8(PAT_ALL)); // #2800
                    vmov(best_i_1_state, chunk_i); // #3445
                    vmov(best_p_1_state, chunk_p); // #3446
                    vmov(best_v_1_state, chunk_v); // #3447
                    pmov(eq_lane_2_state, eq_lane); // #3448
                    vmov(run_pos_1_state, run_pos_carry); // #3449
                } else {
                    vector_u32 broadcast_25; // #2801
                    vbr(broadcast_25, (uint32_t)(63U)); // #2802
                    vector_u32 safe_pos; // #2803
                    vand(safe_pos, run_pos_carry, broadcast_25, pset_b8(PAT_ALL), MODE_ZEROING); // #2804
                    vector_f32 vr; // #2805
                    vselr((vector_u32 &)vr, (vector_u32 &)s_run_1, (vector_u32 &)safe_pos); // #2806
                    vector_f32 pr; // #2807
                    vselr((vector_u32 &)pr, (vector_u32 &)p_run_1, (vector_u32 &)safe_pos); // #2808
                    vector_u32 ir; // #2809
                    vselr((vector_u32 &)ir, (vector_u32 &)i_run_1, (vector_u32 &)safe_pos); // #2810
                    vector_bool take_chunk = pset_b32(PAT_ALL); // #2811
                    vcmp_gt(take_chunk, chunk_v, vr, pset_b8(PAT_ALL)); // #2812
                    vector_f32 best_v; // #2813
                    vsel(best_v, chunk_v, vr, take_chunk); // #2814
                    vector_f32 best_p; // #2815
                    vsel(best_p, chunk_p, pr, take_chunk); // #2816
                    vector_u32 best_i; // #2817
                    vsel(best_i, chunk_i, ir, take_chunk); // #2818
                    vector_u32 add_7; // #2819
                    vadds(add_7, run_pos_carry, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #2820
                    vector_u32 run_pos; // #2821
                    vsel(run_pos, run_pos_carry, add_7, take_chunk); // #2822
                    vector_bool compare_8 = pset_b32(PAT_ALL); // #2823
                    vcmp_eq(compare_8, lane_u, local_idx, pset_b8(PAT_ALL)); // #2824
                    vector_bool eq_lane_1 = pset_b32(PAT_ALL); // #2825
                    pand(eq_lane_1, compare_8, take_chunk, pset_b8(PAT_ALL)); // #2826
                    vmov(best_i_1_state, best_i); // #3450
                    vmov(best_p_1_state, best_p); // #3451
                    vmov(best_v_1_state, best_v); // #3452
                    pmov(eq_lane_2_state, eq_lane_1); // #3453
                    vmov(run_pos_1_state, run_pos); // #3454
                }
                vector_u32 best_i_1; // #3455
                vmov(best_i_1, best_i_1_state); // #3456
                vector_f32 best_p_1; // #3457
                vmov(best_p_1, best_p_1_state); // #3458
                vector_f32 best_v_1; // #3459
                vmov(best_v_1, best_v_1_state); // #3460
                vector_bool eq_lane_2 = pset_b32(PAT_ALL); // #3461
                pmov(eq_lane_2, eq_lane_2_state); // #3462
                vector_u32 run_pos_1; // #3463
                vmov(run_pos_1, run_pos_1_state); // #3464
                vector_bool lo_m = pset_b32(PAT_ALL); // #2827
                pnot(lo_m, t_hi, pset_b8(PAT_ALL)); // #2828
                vector_bool mask_not = pset_b32(PAT_ALL); // #2829
                pnot(mask_not, t01, pset_b8(PAT_ALL)); // #2830
                vector_bool mask_and = pset_b32(PAT_ALL); // #2831
                pand(mask_and, lo_m, mask_not, pset_b8(PAT_ALL)); // #2832
                vector_bool mask_and_1 = pset_b32(PAT_ALL); // #2833
                pand(mask_and_1, mask_and, eq_lane_2, pset_b8(PAT_ALL)); // #2834
                vsel(s0_4_state, neg_inf, s0_carry, mask_and_1); // #2836
                vector_bool mask_and_2 = pset_b32(PAT_ALL); // #2837
                pand(mask_and_2, lo_m, t01, pset_b8(PAT_ALL)); // #2838
                vector_bool mask_and_3 = pset_b32(PAT_ALL); // #2839
                pand(mask_and_3, mask_and_2, eq_lane_2, pset_b8(PAT_ALL)); // #2840
                vsel(s1_5_state, neg_inf, s1_carry, mask_and_3); // #2842
                vector_bool mask_not_1 = pset_b32(PAT_ALL); // #2843
                pnot(mask_not_1, t23, pset_b8(PAT_ALL)); // #2844
                vector_bool mask_and_4 = pset_b32(PAT_ALL); // #2845
                pand(mask_and_4, t_hi, mask_not_1, pset_b8(PAT_ALL)); // #2846
                vector_bool mask_and_5 = pset_b32(PAT_ALL); // #2847
                pand(mask_and_5, mask_and_4, eq_lane_2, pset_b8(PAT_ALL)); // #2848
                vsel(s2_5_state, neg_inf, s2_carry, mask_and_5); // #2850
                vector_bool mask_and_6 = pset_b32(PAT_ALL); // #2851
                pand(mask_and_6, t_hi, t23, pset_b8(PAT_ALL)); // #2852
                vector_bool mask_and_7 = pset_b32(PAT_ALL); // #2853
                pand(mask_and_7, mask_and_6, eq_lane_2, pset_b8(PAT_ALL)); // #2854
                vsel(s3_5_state, neg_inf, s3_carry, mask_and_7); // #2856
                vector_u32 broadcast_27; // #2857
                vbr(broadcast_27, (uint32_t)(r_u)); // #2858
                vector_bool slot_m = pset_b32(PAT_ALL); // #2859
                vcmp_eq(slot_m, lane_u, broadcast_27, pset_b8(PAT_ALL)); // #2860
                vsel(new_s_1_state, best_v_1, new_s_carry, slot_m); // #2862
                vsel(new_p_1_state, best_p_1, new_p_carry, slot_m); // #2864
                vsel(new_i_1_state, best_i_1, new_i_carry, slot_m); // #2866
                vmov(run_pos_2_state, run_pos_1); // #3465
            }
            vector_u32 new_i_1; // #3467
            vmov(new_i_1, new_i_1_state); // #3468
            vector_f32 new_p_1; // #3469
            vmov(new_p_1, new_p_1_state); // #3470
            vector_f32 new_s_1; // #3471
            vmov(new_s_1, new_s_1_state); // #3472
            if (is_last != 0) { // #1364 #1386
                vector_f32 new_p_4_state; // #3473
                if (route_norm != 0) { // #1365 #1378
                    vector_f32 abs_; // #2867
                    vabs(abs_, new_p_1, pset_b8(PAT_ALL), MODE_ZEROING); // #2868
                    vector_f32 cadd; // #2869
                    vcadd(cadd, abs_, k_mask, MODE_ZEROING); // #2870
                    vector_f32 l1_sum; // #2871
                    vdup(l1_sum, cadd, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING); // #2872
                    vector_f32 denom; // #2873
                    vmaxs(denom, l1_sum, (float)(norm_eps), pset_b8(PAT_ALL), MODE_ZEROING); // #2874
                    vector_f32 div_4; // #2875
                    vdiv(div_4, new_p_1, denom, pset_b8(PAT_ALL), MODE_ZEROING); // #2876
                    vector_f32 new_p_2; // #2877
                    vmuls(new_p_2, div_4, (float)(route_scale), pset_b8(PAT_ALL), MODE_ZEROING); // #2878
                    vmov(new_p_4_state, new_p_2); // #3474
                } else {
                    vector_f32 new_p_3; // #2879
                    vmuls(new_p_3, new_p_1, (float)(route_scale), pset_b8(PAT_ALL), MODE_ZEROING); // #2880
                    vmov(new_p_4_state, new_p_3); // #3475
                }
                vector_f32 new_p_4; // #3476
                vmov(new_p_4, new_p_4_state); // #3477
                vsts((vector_u32 &)new_p_4, (__ubuf__ uint32_t *)(out_probs_ub + (row_out)), 0, NORM_B32,
                    pset_b8(PAT_ALL)); // #2881
                vector_s32 &reinterpret = (vector_s32 &)new_i_1; // #3963
                vsts((vector_u32 &)reinterpret, (__ubuf__ uint32_t *)(out_idx_ub + (row_out)), 0, NORM_B32,
                    pset_b8(PAT_ALL)); // #2885
            } else {
                vsts((vector_u32 &)new_s_1, (__ubuf__ uint32_t *)(run_sel_ub + (row_out)), 0, NORM_B32,
                    pset_b8(PAT_ALL)); // #2886
                vsts((vector_u32 &)new_p_1, (__ubuf__ uint32_t *)(out_probs_ub + (row_out)), 0, NORM_B32,
                    pset_b8(PAT_ALL)); // #2887
                vector_s32 &reinterpret_1 = (vector_s32 &)new_i_1; // #3964
                vsts((vector_u32 &)reinterpret_1, (__ubuf__ uint32_t *)(out_idx_ub + (row_out)), 0, NORM_B32,
                    pset_b8(PAT_ALL)); // #2891
            }
        }
    }
}

} // namespace mindie_moe_gating_top_k_detail

__aicore__ inline void mindie_moe_gating_top_k_vec(GM_ADDR expert_bias_, GM_ADDR topk_probs_, GM_ADDR topk_indices_,
    int32_t G, int32_t S, int32_t H, int32_t E, int32_t K, int32_t has_bias, int32_t route_norm, float route_scale,
    float norm_eps) {
    GMTensor<float> expert_bias((__gm__ float *)expert_bias_);
    GMTensor<float> topk_probs((__gm__ float *)topk_probs_);
    GMTensor<int32_t> topk_indices((__gm__ int32_t *)topk_indices_);
    const Buff<float, Position::UB, 2> logits_ub((uint64_t)(0), (uint64_t)(65536)); // #3700
    const Buff<float, Position::UB, 2> out_probs_ub((uint64_t)(131072), (uint64_t)(16384)); // #3701
    const Buff<int32_t, Position::UB, 2> out_idx_ub((uint64_t)(163840), (uint64_t)(16384)); // #3702
    const Tensor<float, Position::UB> run_sel_ub((uint64_t)(196608)); // #3703
    const Tensor<int32_t, Position::UB> run_idx_ub((uint64_t)(212992)); // #3704
    const Tensor<float, Position::UB> bias_ub((uint64_t)(219648)); // #3705
    VEC_READY<PIPE_V>(0); // #3706
    VEC_READY<PIPE_V>(0); // #3706
    const int32_t gid = GetCubeIdx(); // #3707
    const int32_t idiv_59 = S / 128; // #4023
    const int32_t idiv_60 = S % 128; // #4024
    const bool idiv_61 = idiv_60 != 0; // #4025
    const bool idiv_65 = idiv_61 && true; // #4029
    const int32_t idiv_66 = (idiv_65) ? (1) : (0); // #4030
    const int32_t tiles_per_h = idiv_59 + idiv_66; // #3708
    const int32_t t_total = H * tiles_per_h; // #3709
    const int32_t idiv_67 = t_total / G; // #4031
    const int32_t idiv_68 = t_total % G; // #4032
    const bool idiv_69 = idiv_68 != 0; // #4033
    const bool idiv_70 = t_total < 0; // #4034
    const bool idiv_71 = G < 0; // #4035
    const bool idiv_72 = idiv_70 != idiv_71; // #4036
    const bool idiv_73 = idiv_69 && idiv_72; // #4037
    const int32_t idiv_74 = (idiv_73) ? (1) : (0); // #4038
    const int32_t base_tiles = idiv_67 - idiv_74; // #3710
    const int32_t rem_tiles = t_total - (base_tiles * G); // #3711 #3712
    const bool cmp = gid < rem_tiles; // #3713
    int32_t choice_state = 0; // #3714
    if (cmp) { // #3717
        choice_state = 1; // #3715
    } else {
        choice_state = 0; // #3716
    }
    const int32_t choice = (int32_t)(choice_state); // #3718
    const int32_t my_tiles = base_tiles + choice; // #3719
    const int32_t tile_beg = (gid * base_tiles) + Min(gid, rem_tiles); // #3720 #3721 #3722
    const int32_t tile_end = tile_beg + my_tiles; // #3723
    const int32_t idiv_75 = E / 256; // #4039
    const int32_t idiv_76 = E % 256; // #4040
    const bool idiv_77 = idiv_76 != 0; // #4041
    const bool idiv_78 = E < 0; // #4042
    const bool idiv_80 = idiv_78 == false; // #4044
    const bool idiv_81 = idiv_77 && idiv_80; // #4045
    const int32_t idiv_82 = (idiv_81) ? (1) : (0); // #4046
    const int32_t num_e_blocks = idiv_75 + idiv_82; // #3724
    const int32_t sb = GetSubBlockIdx(); // #266
    const int32_t idiv_83 = K / 8; // #4047
    const int32_t idiv_84 = K % 8; // #4048
    const bool idiv_85 = idiv_84 != 0; // #4049
    const bool idiv_89 = idiv_85 && true; // #4053
    const int32_t idiv_90 = (idiv_89) ? (1) : (0); // #4054
    const int32_t ceil_div = idiv_83 + idiv_90; // #267
    const int32_t src_gap_blk = 8 - ceil_div; // #268
    int32_t cached_eb_v_2_state = -1; // #3627
    int32_t cached_h_v_2_state = -1; // #3628
    int32_t cv_beat_v_2_state = 0; // #3629
    int32_t out_slot_3_state = 0; // #3630
    for (int32_t t_1 = tile_beg; t_1 < tile_end; t_1 += 1) { // #3688
        const int32_t cached_eb_v_carry = (int32_t)(cached_eb_v_2_state); // #3631
        const int32_t cached_h_v_carry = (int32_t)(cached_h_v_2_state); // #3632
        const int32_t cv_beat_v_carry = (int32_t)(cv_beat_v_2_state); // #3633
        const int32_t out_slot_carry = (int32_t)(out_slot_3_state); // #3634
        const int32_t idiv_91 = t_1 / tiles_per_h; // #4055
        const int32_t idiv_92 = t_1 % tiles_per_h; // #4056
        const bool idiv_93 = idiv_92 != 0; // #4057
        const bool idiv_94 = t_1 < 0; // #4058
        const bool idiv_96 = idiv_94 != false; // #4060
        const bool idiv_97 = idiv_93 && idiv_96; // #4061
        const int32_t idiv_98 = (idiv_97) ? (1) : (0); // #4062
        const int32_t h_1 = idiv_91 - idiv_98; // #273
        const int32_t t_in_h_1 = t_1 - (h_1 * tiles_per_h); // #274 #275
        const int32_t s_sub = (t_in_h_1 * 128) + (sb * 64); // #276 #277 #278
        const int32_t m_valid = Min(64, Max(0, S - s_sub)); // #279 #280 #281
        int32_t cached_eb_v_1_state = cached_eb_v_carry; // #3635
        int32_t cached_h_v_1_state = cached_h_v_carry; // #3636
        int32_t cv_beat_v_1_state = cv_beat_v_carry; // #3637
        int32_t out_slot_2_state = out_slot_carry; // #3638
        for (int32_t eb_1 = 0; eb_1 < num_e_blocks; eb_1 += 1) { // #3679
            const int32_t cached_eb_v_carry_1 = (int32_t)(cached_eb_v_1_state); // #3639
            const int32_t cached_h_v_carry_1 = (int32_t)(cached_h_v_1_state); // #3640
            const int32_t cv_beat_v_carry_1 = (int32_t)(cv_beat_v_1_state); // #3641
            const int32_t out_slot_carry_1 = (int32_t)(out_slot_2_state); // #3642
            const int32_t e0_1 = eb_1 * 256; // #282
            const int32_t n_len_1 = Min(256, E - e0_1); // #283 #284
            const int32_t c_slot_v = cv_beat_v_carry_1 & 1; // #285
            const bool cmp_22 = eb_1 == 0; // #286
            int32_t is_first_state = 0; // #3643
            if (cmp_22) { // #289
                is_first_state = 1; // #3644
            } else {
                is_first_state = 0; // #3645
            }
            const int32_t is_first = (int32_t)(is_first_state); // #3646
            const bool cmp_23 = (eb_1 + 1) == num_e_blocks; // #290 #291
            int32_t is_last_state = 0; // #3647
            if (cmp_23) { // #294
                is_last_state = 1; // #3648
            } else {
                is_last_state = 0; // #3649
            }
            const int32_t is_last = (int32_t)(is_last_state); // #3650
            const bool cmp_24 = has_bias != 0; // #295
            bool choice_4_state = false; // #3651
            if (cmp_24) { // #303
                const bool cmp_25 = h_1 != cached_h_v_carry_1; // #296
                bool choice_3_state = false; // #3652
                if (cmp_25) { // #300
                    choice_3_state = true; // #3653
                } else {
                    choice_3_state = eb_1 != cached_eb_v_carry_1; // #297 #3654
                }
                choice_4_state = (bool)(choice_3_state); // #3655 #3656
            } else {
                choice_4_state = false; // #3657
            }
            const bool choice_4 = (bool)(choice_4_state); // #3658
            int32_t cached_eb_v_state = 0; // #3659
            int32_t cached_h_v_state = 0; // #3660
            if (choice_4) { // #314
                const GMTensor<float> view_28 = expert_bias[((h_1 * E) + e0_1)]; // #304 #305 #310
                get_buf(PIPE_MTE2, 8, 0); // #3888
                gm_to_ub_pad(bias_ub, view_28, 1, n_len_1 * 4, 0, 0, true, 0x0ULL); // #3689 #311
                rls_buf(PIPE_MTE2, 8, 0); // #3889
                cached_eb_v_state = eb_1; // #3661
                cached_h_v_state = h_1; // #3662
            } else {
                cached_eb_v_state = cached_eb_v_carry_1; // #3663
                cached_h_v_state = cached_h_v_carry_1; // #3664
            }
            const int32_t cached_eb_v = (int32_t)(cached_eb_v_state); // #3665
            const int32_t cached_h_v = (int32_t)(cached_h_v_state); // #3666
            WAIT_CUBE<PIPE_S>(0); // #315
            const bool cmp_27 = m_valid > 0; // #316
            if (cmp_27) { // #1391
                if (K <= 8) { // #317 #1390
                    const Tensor<float, Position::UB> slot_7 = logits_ub.slot[c_slot_v]; // #318
                    const Tensor<float, Position::UB> logits_t = logits_ub.slot[c_slot_v]; // #319
                    const int32_t n_len_c = Min(Max(n_len_1, 1), 256); // #320 #321
                    const int32_t k_c8 = Min(Max(K, 1), 8); // #322 #323
                    const int32_t add_1 = out_slot_carry_1 + 2; // #3892
                    const Tensor<float, Position::UB> slot_8 = out_probs_ub.slot[out_slot_carry_1]; // #324
                    const int32_t add_2 = out_slot_carry_1 + 4; // #3894
                    const Tensor<int32_t, Position::UB> slot_9 = out_idx_ub.slot[out_slot_carry_1]; // #325
                    get_buf(PIPE_V, c_slot_v, 0); // #3895
                    get_buf(PIPE_V, 8, 0); // #3897
                    get_buf(PIPE_V, 6, 0); // #3899
                    get_buf(PIPE_V, 7, 0); // #3901
                    get_buf(PIPE_V, add_1, 0); // #3903
                    get_buf(PIPE_V, add_2, 0); // #3905
                    mindie_moe_gating_top_k_detail::vf_sigmoid_topk_transposed(logits_t.ptr(), bias_ub.ptr(),
                        run_sel_ub.ptr(), run_idx_ub.ptr(), slot_8.ptr(), slot_9.ptr(), (int32_t)(e0_1),
                        (int32_t)(n_len_c), (int32_t)(k_c8), (int32_t)(has_bias), (int32_t)(is_first),
                        (int32_t)(is_last), (int32_t)(route_norm), (float)(route_scale), (float)(norm_eps)); // #1127
                    rls_buf(PIPE_V, add_2, 0); // #3906
                    rls_buf(PIPE_V, add_1, 0); // #3904
                    rls_buf(PIPE_V, 7, 0); // #3902
                    rls_buf(PIPE_V, 6, 0); // #3900
                    rls_buf(PIPE_V, 8, 0); // #3898
                    rls_buf(PIPE_V, c_slot_v, 0); // #3896
                } else {
                    const Tensor<float, Position::UB> slot_10 = logits_ub.slot[c_slot_v]; // #1128
                    const int32_t add_3 = out_slot_carry_1 + 2; // #3909
                    const Tensor<float, Position::UB> slot_11 = out_probs_ub.slot[out_slot_carry_1]; // #1129
                    const int32_t add_4 = out_slot_carry_1 + 4; // #3911
                    const Tensor<int32_t, Position::UB> slot_12 = out_idx_ub.slot[out_slot_carry_1]; // #1130
                    get_buf(PIPE_V, c_slot_v, 0); // #3912
                    get_buf(PIPE_V, 8, 0); // #3914
                    get_buf(PIPE_V, 6, 0); // #3916
                    get_buf(PIPE_V, add_3, 0); // #3918
                    get_buf(PIPE_V, add_4, 0); // #3920
                    mindie_moe_gating_top_k_detail::vf_sigmoid_topk_rowmajor(slot_10.ptr(), bias_ub.ptr(),
                        run_sel_ub.ptr(), slot_11.ptr(), slot_12.ptr(), (int32_t)(m_valid), (int32_t)(e0_1),
                        (int32_t)(n_len_1), (int32_t)(K), (int32_t)(has_bias), (int32_t)(is_first), (int32_t)(is_last),
                        (int32_t)(route_norm), (float)(route_scale), (float)(norm_eps)); // #1389
                    rls_buf(PIPE_V, add_4, 0); // #3921
                    rls_buf(PIPE_V, add_3, 0); // #3919
                    rls_buf(PIPE_V, 6, 0); // #3917
                    rls_buf(PIPE_V, 8, 0); // #3915
                    rls_buf(PIPE_V, c_slot_v, 0); // #3913
                }
            }
            VEC_READY<PIPE_V>(0); // #1392
            const int32_t cv_beat_v = cv_beat_v_carry_1 ^ 1; // #1393
            bool choice_5_state = false; // #3667
            if (cmp_23) { // #1399
                choice_5_state = cmp_27; // #3668
            } else {
                choice_5_state = false; // #3669
            }
            const bool choice_5 = (bool)(choice_5_state); // #3670
            int32_t out_slot_1_state = 0; // #3671
            if (choice_5) { // #1443
                if (K <= 8) { // #1400 #1439
                    const int32_t out_off = ((h_1 * S) + s_sub) * K; // #1401 #1402 #1403
                    const int32_t out_elems = m_valid * K; // #1404
                    const GMTensor<float> view_29 = topk_probs[out_off]; // #1407
                    const int32_t add_5 = out_slot_carry_1 + 2; // #3923
                    const Tensor<float, Position::UB> slot_13 = out_probs_ub.slot[out_slot_carry_1]; // #1408
                    const Tensor<float, Position::UB> view_30 = out_probs_ub.slot[out_slot_carry_1]; // #1409
                    const Tensor<float, Position::UB> view_31 = out_probs_ub.slot[out_slot_carry_1]; // #1410
                    const int32_t mul_24 = out_elems * 4; // #3690
                    get_buf(PIPE_MTE3, add_5, 0); // #3924
                    ub_to_gm_pad(view_29, view_31, 1, mul_24, 0, 0); // #1411
                    rls_buf(PIPE_MTE3, add_5, 0); // #3925
                    const GMTensor<int32_t> view_32 = topk_indices[out_off]; // #1414
                    const int32_t add_6 = out_slot_carry_1 + 4; // #3927
                    const Tensor<int32_t, Position::UB> slot_14 = out_idx_ub.slot[out_slot_carry_1]; // #1415
                    const Tensor<int32_t, Position::UB> view_33 = out_idx_ub.slot[out_slot_carry_1]; // #1416
                    const Tensor<int32_t, Position::UB> view_34 = out_idx_ub.slot[out_slot_carry_1]; // #1417
                    get_buf(PIPE_MTE3, add_6, 0); // #3928
                    ub_to_gm_pad(view_32, view_34, 1, mul_24, 0, 0); // #1418
                    rls_buf(PIPE_MTE3, add_6, 0); // #3929
                } else {
                    const int32_t add_22 = (h_1 * S) + s_sub; // #1419 #1420
                    const GMTensor<float> view_35 = topk_probs[(add_22 * K)]; // #1425
                    const int32_t add_7 = out_slot_carry_1 + 2; // #3931
                    const Tensor<float, Position::UB> slot_15 = out_probs_ub.slot[out_slot_carry_1]; // #1426
                    const Tensor<float, Position::UB> view_36 = out_probs_ub.slot[out_slot_carry_1]; // #1427
                    const int32_t mul_26 = K * 4; // #3692
                    get_buf(PIPE_MTE3, add_7, 0); // #3932
                    ub_to_gm_pad(view_35, view_36, m_valid, mul_26, src_gap_blk, 0); // #1428
                    rls_buf(PIPE_MTE3, add_7, 0); // #3933
                    const GMTensor<int32_t> view_37 = topk_indices[(add_22 * K)]; // #1435
                    const int32_t add_8 = out_slot_carry_1 + 4; // #3935
                    const Tensor<int32_t, Position::UB> slot_16 = out_idx_ub.slot[out_slot_carry_1]; // #1436
                    const Tensor<int32_t, Position::UB> view_38 = out_idx_ub.slot[out_slot_carry_1]; // #1437
                    get_buf(PIPE_MTE3, add_8, 0); // #3936
                    ub_to_gm_pad(view_37, view_38, m_valid, mul_26, src_gap_blk, 0); // #1438
                    rls_buf(PIPE_MTE3, add_8, 0); // #3937
                }
                out_slot_1_state = 1 - out_slot_carry_1; // #1440 #3672
            } else {
                out_slot_1_state = out_slot_carry_1; // #3673
            }
            const int32_t out_slot_1 = (int32_t)(out_slot_1_state); // #3674
            cached_eb_v_1_state = cached_eb_v; // #3675
            cached_h_v_1_state = cached_h_v; // #3676
            cv_beat_v_1_state = cv_beat_v; // #3677
            out_slot_2_state = out_slot_1; // #3678
        }
        const int32_t cached_eb_v_1 = (int32_t)(cached_eb_v_1_state); // #3680
        const int32_t cached_h_v_1 = (int32_t)(cached_h_v_1_state); // #3681
        const int32_t cv_beat_v_1 = (int32_t)(cv_beat_v_1_state); // #3682
        const int32_t out_slot_2 = (int32_t)(out_slot_2_state); // #3683
        cached_eb_v_2_state = cached_eb_v_1; // #3684
        cached_h_v_2_state = cached_h_v_1; // #3685
        cv_beat_v_2_state = cv_beat_v_1; // #3686
        out_slot_3_state = out_slot_2; // #3687
    }
    return; // #3726
}

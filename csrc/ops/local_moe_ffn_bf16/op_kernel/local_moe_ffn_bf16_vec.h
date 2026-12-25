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

namespace local_moe_ffn_bf16_detail {

__simt_vf__ __launch_bounds__(256) inline void simt_bf16_route_hist(__gm__ int32_t *topk_indices,
    __gm__ int32_t *local_hist, __ubuf__ int32_t *hist_ub, int32_t vid, int32_t V, int32_t H, int32_t E_per_h,
    int32_t Eh_pad, int32_t S_six, int32_t r_s_lo, int32_t n_elems, int32_t VH) {
    const int32_t t = (int32_t)simt::thread_id(); // #1545
    for (int32_t h = 0; h < H; h += 1) { // #7222
        for (int32_t e = t; e < E_per_h; e += 256) { // #7219
            hist_ub[e] = (int32_t)(0); // #1547
        }
        simt::barrier(); // #1550
        const int32_t src_base = (h * S_six) + (r_s_lo * 6); // #1551 #1552 #1553
        for (int32_t i = t; i < n_elems; i += 256) { // #7220
            const int32_t e_id = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                topk_indices + (src_base + i)); // #1554 #1555
            const int32_t atomic = simt::atomic_add(hist_ub + (e_id), (int32_t)(1)); // #1557
        }
        simt::barrier(); // #1560
        const int32_t dst_base = ((h * V) + vid) * Eh_pad; // #1561 #1562 #1563
        for (int32_t e_1 = t; e_1 < E_per_h; e_1 += 256) { // #7221
            const int32_t val = hist_ub[e_1]; // #1564
            __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                local_hist + (dst_base + e_1), (int32_t)(val)); // #1565 #1566
        }
        simt::barrier(); // #1569
    }
    simt::threadfence(); // #1572
}

__simt_vf__ __launch_bounds__(64) inline void simt_bf16_route_scan1(__gm__ int32_t *local_hist,
    __gm__ int32_t *core_base, __gm__ int32_t *expert_counts, int32_t vid, int32_t V, int32_t H, int32_t E_per_h,
    int32_t Eh_pad, int32_t VH) {
    const int32_t t = (int32_t)simt::thread_id(); // #1576
    const int32_t lane = t & 15; // #1577
    const int32_t grp = t >> 4; // #1578
    const int32_t idiv_1 = Eh_pad / 16; // #8297
    const int32_t idiv_2 = Eh_pad % 16; // #8298
    const bool idiv_3 = idiv_2 != 0; // #8299
    const bool idiv_4 = Eh_pad < 0; // #8300
    const bool idiv_6 = idiv_4 != false; // #8302
    const bool idiv_7 = idiv_3 && idiv_6; // #8303
    const int32_t idiv_8 = (idiv_7) ? (1) : (0); // #8304
    const int32_t n_ec = idiv_1 - idiv_8; // #1579
    const int32_t total_ck = H * n_ec; // #1580
    const int32_t ck_stride = 4 * V; // #1581
    const int32_t add = vid + (grp * V); // #1582 #1583
    for (int32_t ck = add; ((ck_stride) > 0 ? ck < total_ck : ck > total_ck); ck += ck_stride) { // #7228
        const int32_t idiv_9 = ck / n_ec; // #8305
        const int32_t idiv_10 = ck % n_ec; // #8306
        const bool idiv_11 = idiv_10 != 0; // #8307
        const bool idiv_12 = ck < 0; // #8308
        const bool idiv_13 = n_ec < 0; // #8309
        const bool idiv_14 = idiv_12 != idiv_13; // #8310
        const bool idiv_15 = idiv_11 && idiv_14; // #8311
        const int32_t idiv_16 = (idiv_15) ? (1) : (0); // #8312
        const int32_t h = idiv_9 - idiv_16; // #1584
        const int32_t e_blk = (ck - (h * n_ec)) * 16; // #1585 #1586 #1587
        const int32_t e = e_blk + lane; // #1588
        if (e < E_per_h) { // #1589 #1604
            const int32_t h_base = ((h * V) * Eh_pad) + e; // #1591 #1592 #1593
            int32_t acc_2_state = 0; // #7223
            for (int32_t v = 0; v < V; v += 1) { // #7226
                const int32_t acc_carry = (int32_t)(acc_2_state); // #7224
                const int32_t idx = h_base + (v * Eh_pad); // #1594 #1595
                const int32_t cnt = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    local_hist + (idx)); // #1596
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    core_base + (idx), (int32_t)(acc_carry)); // #1597
                acc_2_state = acc_carry + cnt; // #1598 #7225
            }
            const int32_t acc_2 = (int32_t)(acc_2_state); // #7227
            __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                expert_counts + ((h * Eh_pad) + e), (int32_t)(acc_2)); // #1601 #1602 #1603
        }
    }
    simt::threadfence(); // #1607
}

__simt_vf__ __launch_bounds__(256) inline void simt_bf16_route_scatter(__gm__ int32_t *topk_indices,
    __gm__ int32_t *core_base, __gm__ int32_t *expert_counts, __gm__ int32_t *expert_offsets,
    __gm__ int32_t *tile_base_ws, __gm__ int32_t *tile_sched, __gm__ int32_t *row_to_sorted_pos,
    __gm__ int32_t *sorted_token_row, __ubuf__ int32_t *cur_ub, int32_t vid, int32_t V, int32_t H, int32_t E_per_h,
    int32_t Eh_pad, int32_t S_six, int32_t S_pad_six, int32_t r_s_lo, int32_t n_elems, int32_t VH, int32_t T_cap,
    int32_t N_cap) {
    const int32_t t = (int32_t)simt::thread_id(); // #2104
    const int32_t total_fe = H * E_per_h; // #2105
    for (int32_t fe = vid; ((V) > 0 ? fe < total_fe : fe > total_fe); fe += V) { // #7235
        const int32_t idiv_17 = fe / E_per_h; // #8313
        const int32_t idiv_18 = fe % E_per_h; // #8314
        const bool idiv_19 = idiv_18 != 0; // #8315
        const bool idiv_20 = fe < 0; // #8316
        const bool idiv_21 = E_per_h < 0; // #8317
        const bool idiv_22 = idiv_20 != idiv_21; // #8318
        const bool idiv_23 = idiv_19 && idiv_22; // #8319
        const int32_t idiv_24 = (idiv_23) ? (1) : (0); // #8320
        const int32_t h_fe = idiv_17 - idiv_24; // #2106
        const int32_t e_fe = fe - (h_fe * E_per_h); // #2107 #2108
        const int32_t idx_fe = (h_fe * Eh_pad) + e_fe; // #2109 #2110
        const int32_t cnt_fe = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
            expert_counts + (idx_fe)); // #2111
        if (cnt_fe > 0) { // #2112 #2138
            const int32_t base_fe = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                expert_offsets + (idx_fe)); // #2113
            const int32_t tbase_fe = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                tile_base_ws + (idx_fe)); // #2114
            const int32_t sub = (cnt_fe + 256) - 1; // #2115 #2116
            const int32_t idiv_25 = sub / 256; // #8321
            const int32_t idiv_26 = sub % 256; // #8322
            const bool idiv_27 = idiv_26 != 0; // #8323
            const bool idiv_28 = sub < 0; // #8324
            const bool idiv_30 = idiv_28 != false; // #8326
            const bool idiv_31 = idiv_27 && idiv_30; // #8327
            const int32_t idiv_32 = (idiv_31) ? (1) : (0); // #8328
            const int32_t n_t_fe = idiv_25 - idiv_32; // #2117
            for (int32_t t_step = t; t_step < n_t_fe; t_step += 256) { // #7234
                const int32_t m_off = t_step * 256; // #2118
                const int32_t rem_m = cnt_fe - m_off; // #2119
                const bool cmp_1 = rem_m < 256; // #2121
                int32_t vm_1_state = 0; // #7230
                if (cmp_1) { // #2124
                    vm_1_state = rem_m; // #7231
                } else {
                    vm_1_state = 256; // #7232
                }
                const int32_t vm_1 = (int32_t)(vm_1_state); // #7233
                const int32_t ts4 = (tbase_fe + t_step) * 4; // #2125 #2126
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    tile_sched + (ts4), (int32_t)(fe)); // #2128
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    tile_sched + (ts4 + 1), (int32_t)(h_fe)); // #2129 #2130
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    tile_sched + (ts4 + 2), (int32_t)(base_fe + m_off)); // #2131 #2132 #2133
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    tile_sched + (ts4 + 3), (int32_t)(vm_1)); // #2134 #2135
            }
        }
    }
    if (n_elems > 0) { // #2141 #2177
        for (int32_t h = 0; h < H; h += 1) { // #7238
            const int32_t cb_base = ((h * V) + vid) * Eh_pad; // #2142 #2143 #2144
            const int32_t eo_base = h * Eh_pad; // #2145
            for (int32_t e = t; e < E_per_h; e += 256) { // #7236
                const int32_t c_val = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    core_base + (cb_base + e)); // #2146 #2147
                const int32_t o_val = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    expert_offsets + (eo_base + e)); // #2148 #2149
                cur_ub[e] = (int32_t)(c_val + o_val); // #2150 #2151
            }
            simt::barrier(); // #2154
            const int32_t mul_4 = r_s_lo * 6; // #2156
            const int32_t src_base = (h * S_six) + mul_4; // #2155 #2157
            const int32_t r2s_base = (h * S_pad_six) + mul_4; // #2158 #2160
            for (int32_t i = t; i < n_elems; i += 256) { // #7237
                const int32_t e_id = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    topk_indices + (src_base + i)); // #2161 #2162
                const int32_t pos = simt::atomic_add(cur_ub + (e_id), (int32_t)(1)); // #2164
                const int32_t row_id = ((r_s_lo + (i / 6)) * H) + h; // #2165 #2166 #2167 #2168
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    row_to_sorted_pos + (r2s_base + i), (int32_t)(pos)); // #2169 #2170
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    sorted_token_row + (pos), (int32_t)(row_id)); // #2171
            }
            simt::barrier(); // #2174
        }
    }
    simt::threadfence(); // #2178
}

__aicore__ inline void vf_fill_ones_f32_1(__ubuf__ float *dst) {
    __VEC_SCOPE__ {
        vector_f32 ones; // #6617
        vbr(ones, (float)(1.0f)); // #6618
        vsts((vector_u32 &)ones, (__ubuf__ uint32_t *)dst, 0, NORM_B32, pset_b8(PAT_ALL)); // #6619
    }
}

__aicore__ inline void vf_zero_i32_1(__ubuf__ int32_t *dst) {
    __VEC_SCOPE__ {
        vector_s32 z; // #6620
        vbr(z, (int32_t)(0)); // #6621
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)dst, 0, NORM_B32, pset_b8(PAT_ALL)); // #6622
    }
}

__aicore__ inline void vf_zero_i32_4(__ubuf__ int32_t *dst) {
    __VEC_SCOPE__ {
        vector_s32 z; // #6623
        vbr(z, (int32_t)(0)); // #6624
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)dst, 0, NORM_B32, pset_b8(PAT_ALL)); // #6625
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)(dst + (64)), 0, NORM_B32, pset_b8(PAT_ALL)); // #6626
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)(dst + (128)), 0, NORM_B32, pset_b8(PAT_ALL)); // #6627
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)(dst + (192)), 0, NORM_B32, pset_b8(PAT_ALL)); // #6628
    }
}

__aicore__ inline void vf_swiglu7(
    __ubuf__ bfloat16_t *g_bf16, __ubuf__ bfloat16_t *u_bf16, __ubuf__ bfloat16_t *h_bf16, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t n_pkts = Min(n_rows, 64) * 2; // #1852 #1853
        for (uint16_t p = 0; p < n_pkts; p += 1) { // #7229
            const int32_t off = p * 64; // #1854
            vector_f32 g; // #6629
            vector_bf16 g_unpacked; // #6630
            vlds(g_unpacked, (__ubuf__ bfloat16_t *)g_bf16, off, UNPK_B16); // #6631
            vcvt(g, g_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6632
            vector_f32 u; // #6633
            vector_bf16 u_unpacked; // #6634
            vlds(u_unpacked, (__ubuf__ bfloat16_t *)u_bf16, off, UNPK_B16); // #6635
            vcvt(u, u_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6636
            vector_f32 g_1; // #6637
            vmins(g_1, g, (float)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #6638
            vector_f32 u_1; // #6639
            vmins(u_1, u, (float)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #6640
            vector_f32 u_2; // #6641
            vmaxs(u_2, u_1, (float)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #6642
            vector_f32 t; // #6643
            vmuls(t, g_1, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING); // #6644
            vector_f32 u1; // #6645
            vadds(u1, u_2, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #6646
            vector_f32 t_1; // #6647
            vmins(t_1, t, (float)(80.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #6648
            vector_f32 num; // #6649
            vmul(num, g_1, u1, pset_b8(PAT_ALL), MODE_ZEROING); // #6650
            vector_f32 exp_; // #6651
            vexp(exp_, t_1, pset_b8(PAT_ALL), MODE_ZEROING); // #6652
            vector_f32 den; // #6653
            vadds(den, exp_, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #6654
            vector_f32 res; // #6655
            vdiv(res, num, den, pset_b8(PAT_ALL), MODE_ZEROING); // #6656
            vector_bf16 res_narrowed; // #6657
            vcvt(res_narrowed, res, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #6658
            vsts((vector_u16 &)res_narrowed, (__ubuf__ uint16_t *)h_bf16, off, PK_B32, pset_b8(PAT_ALL)); // #6659
        }
    }
}

__aicore__ inline void vf_unpermute_8x6_batch(
    __ubuf__ bfloat16_t *y_in0, __ubuf__ bfloat16_t *y_in1, __ubuf__ float *prob_chunk, __ubuf__ bfloat16_t *out_buf) {
    __VEC_SCOPE__ {
        for (uint16_t ti = 0; ti < 8; ti += 1) { // #7239
            const int32_t mb = ti * 6; // #2652
            const int32_t r0 = ti * 256; // #2653
            const int32_t r1 = r0 + 128; // #2654
            vector_f32 p0; // #6660
            vlds(p0, (__ubuf__ float *)prob_chunk, mb, BRC_B32); // #6661
            vector_bf16 va0; // #6662
            vlds(va0, (__ubuf__ bfloat16_t *)y_in0, r0, NORM); // #6663
            vector_bf16 vb0; // #6664
            vlds(vb0, (__ubuf__ bfloat16_t *)y_in0, r1, NORM); // #6665
            vector_f32 cast; // #6666
            vcvt(cast, va0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6667
            vector_f32 ae0; // #6668
            vmul(ae0, cast, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #6669
            vector_f32 cast_1; // #6670
            vcvt(cast_1, va0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6671
            vector_f32 ao0; // #6672
            vmul(ao0, cast_1, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #6673
            vector_f32 cast_2; // #6674
            vcvt(cast_2, vb0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6675
            vector_f32 be0; // #6676
            vmul(be0, cast_2, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #6677
            vector_f32 cast_3; // #6678
            vcvt(cast_3, vb0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6679
            vector_f32 bo0; // #6680
            vmul(bo0, cast_3, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #6681
            vector_f32 p1; // #6682
            vlds(p1, (__ubuf__ float *)prob_chunk, mb + 1, BRC_B32); // #2669 #6683
            const int32_t add_4 = r0 + 2048; // #2671
            vector_bf16 va1; // #6684
            vlds(va1, (__ubuf__ bfloat16_t *)y_in0, add_4, NORM); // #6685
            const int32_t add_5 = r0 + 2176; // #2673
            vector_bf16 vb1; // #6686
            vlds(vb1, (__ubuf__ bfloat16_t *)y_in0, add_5, NORM); // #6687
            vector_f32 cast_4; // #6688
            vcvt(cast_4, va1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6689
            vmula(ae0, cast_4, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #6690
            vector_f32 cast_5; // #6691
            vcvt(cast_5, va1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6692
            vmula(ao0, cast_5, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #6693
            vector_f32 cast_6; // #6694
            vcvt(cast_6, vb1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6695
            vmula(be0, cast_6, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #6696
            vector_f32 cast_7; // #6697
            vcvt(cast_7, vb1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6698
            vmula(bo0, cast_7, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #6699
            vector_f32 p2; // #6700
            vlds(p2, (__ubuf__ float *)prob_chunk, mb + 2, BRC_B32); // #2683 #6701
            const int32_t add_7 = r0 + 4096; // #2685
            vector_bf16 va2; // #6702
            vlds(va2, (__ubuf__ bfloat16_t *)y_in0, add_7, NORM); // #6703
            const int32_t add_8 = r0 + 4224; // #2687
            vector_bf16 vb2; // #6704
            vlds(vb2, (__ubuf__ bfloat16_t *)y_in0, add_8, NORM); // #6705
            vector_f32 cast_8; // #6706
            vcvt(cast_8, va2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6707
            vmula(ae0, cast_8, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #6708
            vector_f32 cast_9; // #6709
            vcvt(cast_9, va2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6710
            vmula(ao0, cast_9, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #6711
            vector_f32 cast_10; // #6712
            vcvt(cast_10, vb2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6713
            vmula(be0, cast_10, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #6714
            vector_f32 cast_11; // #6715
            vcvt(cast_11, vb2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6716
            vmula(bo0, cast_11, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #6717
            vector_f32 p3; // #6718
            vlds(p3, (__ubuf__ float *)prob_chunk, mb + 3, BRC_B32); // #2697 #6719
            vector_bf16 va3; // #6720
            vlds(va3, (__ubuf__ bfloat16_t *)y_in1, r0, NORM); // #6721
            vector_bf16 vb3; // #6722
            vlds(vb3, (__ubuf__ bfloat16_t *)y_in1, r1, NORM); // #6723
            vector_f32 cast_12; // #6724
            vcvt(cast_12, va3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6725
            vmula(ae0, cast_12, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #6726
            vector_f32 cast_13; // #6727
            vcvt(cast_13, va3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6728
            vmula(ao0, cast_13, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #6729
            vector_f32 cast_14; // #6730
            vcvt(cast_14, vb3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6731
            vmula(be0, cast_14, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #6732
            vector_f32 cast_15; // #6733
            vcvt(cast_15, vb3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6734
            vmula(bo0, cast_15, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #6735
            vector_f32 p4; // #6736
            vlds(p4, (__ubuf__ float *)prob_chunk, mb + 4, BRC_B32); // #2711 #6737
            vector_bf16 va4; // #6738
            vlds(va4, (__ubuf__ bfloat16_t *)y_in1, add_4, NORM); // #6739
            vector_bf16 vb4; // #6740
            vlds(vb4, (__ubuf__ bfloat16_t *)y_in1, add_5, NORM); // #6741
            vector_f32 cast_16; // #6742
            vcvt(cast_16, va4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6743
            vmula(ae0, cast_16, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #6744
            vector_f32 cast_17; // #6745
            vcvt(cast_17, va4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6746
            vmula(ao0, cast_17, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #6747
            vector_f32 cast_18; // #6748
            vcvt(cast_18, vb4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6749
            vmula(be0, cast_18, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #6750
            vector_f32 cast_19; // #6751
            vcvt(cast_19, vb4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6752
            vmula(bo0, cast_19, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #6753
            vector_f32 p5; // #6754
            vlds(p5, (__ubuf__ float *)prob_chunk, mb + 5, BRC_B32); // #2725 #6755
            vector_bf16 va5; // #6756
            vlds(va5, (__ubuf__ bfloat16_t *)y_in1, add_7, NORM); // #6757
            vector_bf16 vb5; // #6758
            vlds(vb5, (__ubuf__ bfloat16_t *)y_in1, add_8, NORM); // #6759
            vector_f32 cast_20; // #6760
            vcvt(cast_20, va5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6761
            vmula(ae0, cast_20, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #6762
            vector_f32 cast_21; // #6763
            vcvt(cast_21, va5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6764
            vmula(ao0, cast_21, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #6765
            vector_f32 cast_22; // #6766
            vcvt(cast_22, vb5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6767
            vmula(be0, cast_22, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #6768
            vector_f32 cast_23; // #6769
            vcvt(cast_23, vb5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6770
            vmula(bo0, cast_23, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #6771
            vector_bf16 ce0; // #6772
            vcvt(ce0, ae0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #6773
            vector_bf16 co0; // #6774
            vcvt(co0, ao0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #6775
            vector_u16 &reinterpret = (vector_u16 &)ce0; // #6776
            vector_u16 &reinterpret_1 = (vector_u16 &)co0; // #6777
            vector_u16 h0_u16; // #6778
            vor(h0_u16, reinterpret, reinterpret_1, pset_b8(PAT_ALL), MODE_ZEROING); // #6779
            vector_bf16 &reinterpret_2 = (vector_bf16 &)h0_u16; // #6780
            vsts((vector_u16 &)reinterpret_2, (__ubuf__ uint16_t *)(out_buf + (r0)), 0, NORM_B16,
                pset_b8(PAT_ALL)); // #6781
            vector_bf16 ce1; // #6782
            vcvt(ce1, be0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #6783
            vector_bf16 co1; // #6784
            vcvt(co1, bo0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #6785
            vector_u16 &reinterpret_3 = (vector_u16 &)ce1; // #6786
            vector_u16 &reinterpret_4 = (vector_u16 &)co1; // #6787
            vector_u16 h1_u16; // #6788
            vor(h1_u16, reinterpret_3, reinterpret_4, pset_b8(PAT_ALL), MODE_ZEROING); // #6789
            vector_bf16 &reinterpret_5 = (vector_bf16 &)h1_u16; // #6790
            vsts((vector_u16 &)reinterpret_5, (__ubuf__ uint16_t *)(out_buf + (r1)), 0, NORM_B16,
                pset_b8(PAT_ALL)); // #6791
        }
    }
}

__aicore__ inline void vf_unpermute_tail_batch(
    __ubuf__ bfloat16_t *y_tail_in, __ubuf__ float *prob_chunk, __ubuf__ bfloat16_t *out_buf, int32_t n_rows) {
    __VEC_SCOPE__ {
        if (n_rows > 0) { // #2847 #2961
            const int32_t rows = Min(Max(n_rows, 1), 7); // #2848 #2849
            for (uint16_t ti = 0; ti < rows; ti += 1) { // #7240
                const int32_t mb = ti * 6; // #2850
                const int32_t base_r = ti * 1536; // #2852
                const int32_t r0 = ti * 256; // #2853
                const int32_t r1 = r0 + 128; // #2854
                vector_f32 p0; // #6792
                vlds(p0, (__ubuf__ float *)prob_chunk, mb, BRC_B32); // #6793
                vector_bf16 va0; // #6794
                vlds(va0, (__ubuf__ bfloat16_t *)y_tail_in, base_r, NORM); // #6795
                vector_bf16 vb0; // #6796
                vlds(vb0, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 128, NORM); // #2860 #6797
                vector_f32 cast; // #6798
                vcvt(cast, va0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6799
                vector_f32 ae0; // #6800
                vmul(ae0, cast, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #6801
                vector_f32 cast_1; // #6802
                vcvt(cast_1, va0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6803
                vector_f32 ao0; // #6804
                vmul(ao0, cast_1, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #6805
                vector_f32 cast_2; // #6806
                vcvt(cast_2, vb0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6807
                vector_f32 be0; // #6808
                vmul(be0, cast_2, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #6809
                vector_f32 cast_3; // #6810
                vcvt(cast_3, vb0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6811
                vector_f32 bo0; // #6812
                vmul(bo0, cast_3, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #6813
                vector_f32 p1; // #6814
                vlds(p1, (__ubuf__ float *)prob_chunk, mb + 1, BRC_B32); // #2870 #6815
                vector_bf16 va1; // #6816
                vlds(va1, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 256, NORM); // #2872 #6817
                vector_bf16 vb1; // #6818
                vlds(vb1, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 384, NORM); // #2875 #6819
                vector_f32 cast_4; // #6820
                vcvt(cast_4, va1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6821
                vmula(ae0, cast_4, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #6822
                vector_f32 cast_5; // #6823
                vcvt(cast_5, va1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6824
                vmula(ao0, cast_5, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #6825
                vector_f32 cast_6; // #6826
                vcvt(cast_6, vb1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6827
                vmula(be0, cast_6, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #6828
                vector_f32 cast_7; // #6829
                vcvt(cast_7, vb1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6830
                vmula(bo0, cast_7, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #6831
                vector_f32 p2; // #6832
                vlds(p2, (__ubuf__ float *)prob_chunk, mb + 2, BRC_B32); // #2885 #6833
                vector_bf16 va2; // #6834
                vlds(va2, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 512, NORM); // #2887 #6835
                vector_bf16 vb2; // #6836
                vlds(vb2, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 640, NORM); // #2890 #6837
                vector_f32 cast_8; // #6838
                vcvt(cast_8, va2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6839
                vmula(ae0, cast_8, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #6840
                vector_f32 cast_9; // #6841
                vcvt(cast_9, va2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6842
                vmula(ao0, cast_9, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #6843
                vector_f32 cast_10; // #6844
                vcvt(cast_10, vb2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6845
                vmula(be0, cast_10, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #6846
                vector_f32 cast_11; // #6847
                vcvt(cast_11, vb2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6848
                vmula(bo0, cast_11, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #6849
                vector_f32 p3; // #6850
                vlds(p3, (__ubuf__ float *)prob_chunk, mb + 3, BRC_B32); // #2900 #6851
                vector_bf16 va3; // #6852
                vlds(va3, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 768, NORM); // #2902 #6853
                vector_bf16 vb3; // #6854
                vlds(vb3, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 896, NORM); // #2905 #6855
                vector_f32 cast_12; // #6856
                vcvt(cast_12, va3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6857
                vmula(ae0, cast_12, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #6858
                vector_f32 cast_13; // #6859
                vcvt(cast_13, va3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6860
                vmula(ao0, cast_13, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #6861
                vector_f32 cast_14; // #6862
                vcvt(cast_14, vb3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6863
                vmula(be0, cast_14, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #6864
                vector_f32 cast_15; // #6865
                vcvt(cast_15, vb3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6866
                vmula(bo0, cast_15, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #6867
                vector_f32 p4; // #6868
                vlds(p4, (__ubuf__ float *)prob_chunk, mb + 4, BRC_B32); // #2915 #6869
                vector_bf16 va4; // #6870
                vlds(va4, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1024, NORM); // #2917 #6871
                vector_bf16 vb4; // #6872
                vlds(vb4, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1152, NORM); // #2920 #6873
                vector_f32 cast_16; // #6874
                vcvt(cast_16, va4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6875
                vmula(ae0, cast_16, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #6876
                vector_f32 cast_17; // #6877
                vcvt(cast_17, va4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6878
                vmula(ao0, cast_17, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #6879
                vector_f32 cast_18; // #6880
                vcvt(cast_18, vb4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6881
                vmula(be0, cast_18, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #6882
                vector_f32 cast_19; // #6883
                vcvt(cast_19, vb4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6884
                vmula(bo0, cast_19, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #6885
                vector_f32 p5; // #6886
                vlds(p5, (__ubuf__ float *)prob_chunk, mb + 5, BRC_B32); // #2930 #6887
                vector_bf16 va5; // #6888
                vlds(va5, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1280, NORM); // #2932 #6889
                vector_bf16 vb5; // #6890
                vlds(vb5, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1408, NORM); // #2935 #6891
                vector_f32 cast_20; // #6892
                vcvt(cast_20, va5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6893
                vmula(ae0, cast_20, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #6894
                vector_f32 cast_21; // #6895
                vcvt(cast_21, va5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6896
                vmula(ao0, cast_21, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #6897
                vector_f32 cast_22; // #6898
                vcvt(cast_22, vb5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6899
                vmula(be0, cast_22, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #6900
                vector_f32 cast_23; // #6901
                vcvt(cast_23, vb5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6902
                vmula(bo0, cast_23, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #6903
                vector_bf16 ce0; // #6904
                vcvt(ce0, ae0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #6905
                vector_bf16 co0; // #6906
                vcvt(co0, ao0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #6907
                vector_u16 &reinterpret = (vector_u16 &)ce0; // #6908
                vector_u16 &reinterpret_1 = (vector_u16 &)co0; // #6909
                vector_u16 h0_u16; // #6910
                vor(h0_u16, reinterpret, reinterpret_1, pset_b8(PAT_ALL), MODE_ZEROING); // #6911
                vector_bf16 &reinterpret_2 = (vector_bf16 &)h0_u16; // #6912
                vsts((vector_u16 &)reinterpret_2, (__ubuf__ uint16_t *)(out_buf + (r0)), 0, NORM_B16,
                    pset_b8(PAT_ALL)); // #6913
                vector_bf16 ce1; // #6914
                vcvt(ce1, be0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #6915
                vector_bf16 co1; // #6916
                vcvt(co1, bo0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #6917
                vector_u16 &reinterpret_3 = (vector_u16 &)ce1; // #6918
                vector_u16 &reinterpret_4 = (vector_u16 &)co1; // #6919
                vector_u16 h1_u16; // #6920
                vor(h1_u16, reinterpret_3, reinterpret_4, pset_b8(PAT_ALL), MODE_ZEROING); // #6921
                vector_bf16 &reinterpret_5 = (vector_bf16 &)h1_u16; // #6922
                vsts((vector_u16 &)reinterpret_5, (__ubuf__ uint16_t *)(out_buf + (r1)), 0, NORM_B16,
                    pset_b8(PAT_ALL)); // #6923
            }
        }
    }
}

__aicore__ inline void vf_swiglu7_slice(__ubuf__ bfloat16_t *g_bf16, __ubuf__ bfloat16_t *u_bf16,
    __ubuf__ bfloat16_t *h_bf16, int32_t row_off, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t r0 = Min(row_off, 96); // #3315
        const int32_t base_off = r0 * 128; // #3316
        const int32_t n_pkts = Max(n_rows, 0) * 2; // #3317 #3319
        for (uint16_t p = 0; p < n_pkts; p += 1) { // #7241
            const int32_t off = p * 64; // #3320
            const int32_t add = base_off + off; // #3321
            vector_f32 g; // #6924
            vector_bf16 g_unpacked; // #6925
            vlds(g_unpacked, (__ubuf__ bfloat16_t *)g_bf16, add, UNPK_B16); // #6926
            vcvt(g, g_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6927
            vector_f32 u; // #6928
            vector_bf16 u_unpacked; // #6929
            vlds(u_unpacked, (__ubuf__ bfloat16_t *)u_bf16, add, UNPK_B16); // #6930
            vcvt(u, u_unpacked, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6931
            vector_f32 g_1; // #6932
            vmins(g_1, g, (float)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #6933
            vector_f32 u_1; // #6934
            vmins(u_1, u, (float)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #6935
            vector_f32 u_2; // #6936
            vmaxs(u_2, u_1, (float)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #6937
            vector_f32 t; // #6938
            vmuls(t, g_1, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING); // #6939
            vector_f32 u1; // #6940
            vadds(u1, u_2, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #6941
            vector_f32 t_1; // #6942
            vmins(t_1, t, (float)(80.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #6943
            vector_f32 num; // #6944
            vmul(num, g_1, u1, pset_b8(PAT_ALL), MODE_ZEROING); // #6945
            vector_f32 exp_; // #6946
            vexp(exp_, t_1, pset_b8(PAT_ALL), MODE_ZEROING); // #6947
            vector_f32 den; // #6948
            vadds(den, exp_, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #6949
            vector_f32 res; // #6950
            vdiv(res, num, den, pset_b8(PAT_ALL), MODE_ZEROING); // #6951
            vector_bf16 res_narrowed; // #6952
            vcvt(res_narrowed, res, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #6953
            vsts((vector_u16 &)res_narrowed, (__ubuf__ uint16_t *)h_bf16, off, PK_B32, pset_b8(PAT_ALL)); // #6954
        }
    }
}

__aicore__ inline void vf_unpermute_8x6_batch_1(
    __ubuf__ bfloat16_t *y_in0, __ubuf__ bfloat16_t *y_in1, __ubuf__ float *prob_chunk, __ubuf__ bfloat16_t *out_buf) {
    __VEC_SCOPE__ {
        for (uint16_t ti = 0; ti < 8; ti += 1) { // #7242
            const int32_t mb = ti * 6; // #5631
            const int32_t r0 = ti * 256; // #5632
            const int32_t r1 = r0 + 128; // #5633
            vector_f32 p0; // #6955
            vlds(p0, (__ubuf__ float *)prob_chunk, mb, BRC_B32); // #6956
            vector_bf16 va0; // #6957
            vlds(va0, (__ubuf__ bfloat16_t *)y_in0, r0, NORM); // #6958
            vector_bf16 vb0; // #6959
            vlds(vb0, (__ubuf__ bfloat16_t *)y_in0, r1, NORM); // #6960
            vector_f32 cast; // #6961
            vcvt(cast, va0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6962
            vector_f32 ae0; // #6963
            vmul(ae0, cast, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #6964
            vector_f32 cast_1; // #6965
            vcvt(cast_1, va0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6966
            vector_f32 ao0; // #6967
            vmul(ao0, cast_1, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #6968
            vector_f32 cast_2; // #6969
            vcvt(cast_2, vb0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6970
            vector_f32 be0; // #6971
            vmul(be0, cast_2, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #6972
            vector_f32 cast_3; // #6973
            vcvt(cast_3, vb0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6974
            vector_f32 bo0; // #6975
            vmul(bo0, cast_3, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #6976
            vector_f32 p1; // #6977
            vlds(p1, (__ubuf__ float *)prob_chunk, mb + 1, BRC_B32); // #5648 #6978
            const int32_t add_4 = r0 + 2048; // #5650
            vector_bf16 va1; // #6979
            vlds(va1, (__ubuf__ bfloat16_t *)y_in0, add_4, NORM); // #6980
            const int32_t add_5 = r0 + 2176; // #5652
            vector_bf16 vb1; // #6981
            vlds(vb1, (__ubuf__ bfloat16_t *)y_in0, add_5, NORM); // #6982
            vector_f32 cast_4; // #6983
            vcvt(cast_4, va1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6984
            vmula(ae0, cast_4, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #6985
            vector_f32 cast_5; // #6986
            vcvt(cast_5, va1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6987
            vmula(ao0, cast_5, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #6988
            vector_f32 cast_6; // #6989
            vcvt(cast_6, vb1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #6990
            vmula(be0, cast_6, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #6991
            vector_f32 cast_7; // #6992
            vcvt(cast_7, vb1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #6993
            vmula(bo0, cast_7, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #6994
            vector_f32 p2; // #6995
            vlds(p2, (__ubuf__ float *)prob_chunk, mb + 2, BRC_B32); // #5662 #6996
            const int32_t add_7 = r0 + 4096; // #5664
            vector_bf16 va2; // #6997
            vlds(va2, (__ubuf__ bfloat16_t *)y_in0, add_7, NORM); // #6998
            const int32_t add_8 = r0 + 4224; // #5666
            vector_bf16 vb2; // #6999
            vlds(vb2, (__ubuf__ bfloat16_t *)y_in0, add_8, NORM); // #7000
            vector_f32 cast_8; // #7001
            vcvt(cast_8, va2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7002
            vmula(ae0, cast_8, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #7003
            vector_f32 cast_9; // #7004
            vcvt(cast_9, va2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7005
            vmula(ao0, cast_9, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #7006
            vector_f32 cast_10; // #7007
            vcvt(cast_10, vb2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7008
            vmula(be0, cast_10, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #7009
            vector_f32 cast_11; // #7010
            vcvt(cast_11, vb2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7011
            vmula(bo0, cast_11, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #7012
            vector_f32 p3; // #7013
            vlds(p3, (__ubuf__ float *)prob_chunk, mb + 3, BRC_B32); // #5676 #7014
            vector_bf16 va3; // #7015
            vlds(va3, (__ubuf__ bfloat16_t *)y_in1, r0, NORM); // #7016
            vector_bf16 vb3; // #7017
            vlds(vb3, (__ubuf__ bfloat16_t *)y_in1, r1, NORM); // #7018
            vector_f32 cast_12; // #7019
            vcvt(cast_12, va3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7020
            vmula(ae0, cast_12, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #7021
            vector_f32 cast_13; // #7022
            vcvt(cast_13, va3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7023
            vmula(ao0, cast_13, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #7024
            vector_f32 cast_14; // #7025
            vcvt(cast_14, vb3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7026
            vmula(be0, cast_14, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #7027
            vector_f32 cast_15; // #7028
            vcvt(cast_15, vb3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7029
            vmula(bo0, cast_15, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #7030
            vector_f32 p4; // #7031
            vlds(p4, (__ubuf__ float *)prob_chunk, mb + 4, BRC_B32); // #5690 #7032
            vector_bf16 va4; // #7033
            vlds(va4, (__ubuf__ bfloat16_t *)y_in1, add_4, NORM); // #7034
            vector_bf16 vb4; // #7035
            vlds(vb4, (__ubuf__ bfloat16_t *)y_in1, add_5, NORM); // #7036
            vector_f32 cast_16; // #7037
            vcvt(cast_16, va4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7038
            vmula(ae0, cast_16, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #7039
            vector_f32 cast_17; // #7040
            vcvt(cast_17, va4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7041
            vmula(ao0, cast_17, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #7042
            vector_f32 cast_18; // #7043
            vcvt(cast_18, vb4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7044
            vmula(be0, cast_18, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #7045
            vector_f32 cast_19; // #7046
            vcvt(cast_19, vb4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7047
            vmula(bo0, cast_19, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #7048
            vector_f32 p5; // #7049
            vlds(p5, (__ubuf__ float *)prob_chunk, mb + 5, BRC_B32); // #5704 #7050
            vector_bf16 va5; // #7051
            vlds(va5, (__ubuf__ bfloat16_t *)y_in1, add_7, NORM); // #7052
            vector_bf16 vb5; // #7053
            vlds(vb5, (__ubuf__ bfloat16_t *)y_in1, add_8, NORM); // #7054
            vector_f32 cast_20; // #7055
            vcvt(cast_20, va5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7056
            vmula(ae0, cast_20, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #7057
            vector_f32 cast_21; // #7058
            vcvt(cast_21, va5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7059
            vmula(ao0, cast_21, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #7060
            vector_f32 cast_22; // #7061
            vcvt(cast_22, vb5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7062
            vmula(be0, cast_22, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #7063
            vector_f32 cast_23; // #7064
            vcvt(cast_23, vb5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7065
            vmula(bo0, cast_23, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #7066
            vector_bf16 ce0; // #7067
            vcvt(ce0, ae0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #7068
            vector_bf16 co0; // #7069
            vcvt(co0, ao0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #7070
            vector_u16 &reinterpret = (vector_u16 &)ce0; // #7071
            vector_u16 &reinterpret_1 = (vector_u16 &)co0; // #7072
            vector_u16 h0_u16; // #7073
            vor(h0_u16, reinterpret, reinterpret_1, pset_b8(PAT_ALL), MODE_ZEROING); // #7074
            vector_bf16 &reinterpret_2 = (vector_bf16 &)h0_u16; // #7075
            vsts((vector_u16 &)reinterpret_2, (__ubuf__ uint16_t *)(out_buf + (r0)), 0, NORM_B16,
                pset_b8(PAT_ALL)); // #7076
            vector_bf16 ce1; // #7077
            vcvt(ce1, be0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #7078
            vector_bf16 co1; // #7079
            vcvt(co1, bo0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #7080
            vector_u16 &reinterpret_3 = (vector_u16 &)ce1; // #7081
            vector_u16 &reinterpret_4 = (vector_u16 &)co1; // #7082
            vector_u16 h1_u16; // #7083
            vor(h1_u16, reinterpret_3, reinterpret_4, pset_b8(PAT_ALL), MODE_ZEROING); // #7084
            vector_bf16 &reinterpret_5 = (vector_bf16 &)h1_u16; // #7085
            vsts((vector_u16 &)reinterpret_5, (__ubuf__ uint16_t *)(out_buf + (r1)), 0, NORM_B16,
                pset_b8(PAT_ALL)); // #7086
        }
    }
}

__aicore__ inline void vf_unpermute_tail_batch_1(
    __ubuf__ bfloat16_t *y_tail_in, __ubuf__ float *prob_chunk, __ubuf__ bfloat16_t *out_buf, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 7); // #5869
        for (uint16_t ti = 0; ti < rows; ti += 1) { // #7243
            const int32_t mb = ti * 6; // #5870
            const int32_t base_r = ti * 1536; // #5872
            const int32_t r0 = ti * 256; // #5873
            const int32_t r1 = r0 + 128; // #5874
            vector_f32 p0; // #7087
            vlds(p0, (__ubuf__ float *)prob_chunk, mb, BRC_B32); // #7088
            vector_bf16 va0; // #7089
            vlds(va0, (__ubuf__ bfloat16_t *)y_tail_in, base_r, NORM); // #7090
            vector_bf16 vb0; // #7091
            vlds(vb0, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 128, NORM); // #5880 #7092
            vector_f32 cast; // #7093
            vcvt(cast, va0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7094
            vector_f32 ae0; // #7095
            vmul(ae0, cast, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #7096
            vector_f32 cast_1; // #7097
            vcvt(cast_1, va0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7098
            vector_f32 ao0; // #7099
            vmul(ao0, cast_1, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #7100
            vector_f32 cast_2; // #7101
            vcvt(cast_2, vb0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7102
            vector_f32 be0; // #7103
            vmul(be0, cast_2, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #7104
            vector_f32 cast_3; // #7105
            vcvt(cast_3, vb0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7106
            vector_f32 bo0; // #7107
            vmul(bo0, cast_3, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #7108
            vector_f32 p1; // #7109
            vlds(p1, (__ubuf__ float *)prob_chunk, mb + 1, BRC_B32); // #5890 #7110
            vector_bf16 va1; // #7111
            vlds(va1, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 256, NORM); // #5892 #7112
            vector_bf16 vb1; // #7113
            vlds(vb1, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 384, NORM); // #5895 #7114
            vector_f32 cast_4; // #7115
            vcvt(cast_4, va1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7116
            vmula(ae0, cast_4, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #7117
            vector_f32 cast_5; // #7118
            vcvt(cast_5, va1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7119
            vmula(ao0, cast_5, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #7120
            vector_f32 cast_6; // #7121
            vcvt(cast_6, vb1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7122
            vmula(be0, cast_6, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #7123
            vector_f32 cast_7; // #7124
            vcvt(cast_7, vb1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7125
            vmula(bo0, cast_7, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #7126
            vector_f32 p2; // #7127
            vlds(p2, (__ubuf__ float *)prob_chunk, mb + 2, BRC_B32); // #5905 #7128
            vector_bf16 va2; // #7129
            vlds(va2, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 512, NORM); // #5907 #7130
            vector_bf16 vb2; // #7131
            vlds(vb2, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 640, NORM); // #5910 #7132
            vector_f32 cast_8; // #7133
            vcvt(cast_8, va2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7134
            vmula(ae0, cast_8, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #7135
            vector_f32 cast_9; // #7136
            vcvt(cast_9, va2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7137
            vmula(ao0, cast_9, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #7138
            vector_f32 cast_10; // #7139
            vcvt(cast_10, vb2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7140
            vmula(be0, cast_10, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #7141
            vector_f32 cast_11; // #7142
            vcvt(cast_11, vb2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7143
            vmula(bo0, cast_11, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #7144
            vector_f32 p3; // #7145
            vlds(p3, (__ubuf__ float *)prob_chunk, mb + 3, BRC_B32); // #5920 #7146
            vector_bf16 va3; // #7147
            vlds(va3, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 768, NORM); // #5922 #7148
            vector_bf16 vb3; // #7149
            vlds(vb3, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 896, NORM); // #5925 #7150
            vector_f32 cast_12; // #7151
            vcvt(cast_12, va3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7152
            vmula(ae0, cast_12, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #7153
            vector_f32 cast_13; // #7154
            vcvt(cast_13, va3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7155
            vmula(ao0, cast_13, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #7156
            vector_f32 cast_14; // #7157
            vcvt(cast_14, vb3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7158
            vmula(be0, cast_14, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #7159
            vector_f32 cast_15; // #7160
            vcvt(cast_15, vb3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7161
            vmula(bo0, cast_15, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #7162
            vector_f32 p4; // #7163
            vlds(p4, (__ubuf__ float *)prob_chunk, mb + 4, BRC_B32); // #5935 #7164
            vector_bf16 va4; // #7165
            vlds(va4, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1024, NORM); // #5937 #7166
            vector_bf16 vb4; // #7167
            vlds(vb4, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1152, NORM); // #5940 #7168
            vector_f32 cast_16; // #7169
            vcvt(cast_16, va4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7170
            vmula(ae0, cast_16, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #7171
            vector_f32 cast_17; // #7172
            vcvt(cast_17, va4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7173
            vmula(ao0, cast_17, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #7174
            vector_f32 cast_18; // #7175
            vcvt(cast_18, vb4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7176
            vmula(be0, cast_18, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #7177
            vector_f32 cast_19; // #7178
            vcvt(cast_19, vb4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7179
            vmula(bo0, cast_19, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #7180
            vector_f32 p5; // #7181
            vlds(p5, (__ubuf__ float *)prob_chunk, mb + 5, BRC_B32); // #5950 #7182
            vector_bf16 va5; // #7183
            vlds(va5, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1280, NORM); // #5952 #7184
            vector_bf16 vb5; // #7185
            vlds(vb5, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1408, NORM); // #5955 #7186
            vector_f32 cast_20; // #7187
            vcvt(cast_20, va5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7188
            vmula(ae0, cast_20, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #7189
            vector_f32 cast_21; // #7190
            vcvt(cast_21, va5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7191
            vmula(ao0, cast_21, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #7192
            vector_f32 cast_22; // #7193
            vcvt(cast_22, vb5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #7194
            vmula(be0, cast_22, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #7195
            vector_f32 cast_23; // #7196
            vcvt(cast_23, vb5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #7197
            vmula(bo0, cast_23, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #7198
            vector_bf16 ce0; // #7199
            vcvt(ce0, ae0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #7200
            vector_bf16 co0; // #7201
            vcvt(co0, ao0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #7202
            vector_u16 &reinterpret = (vector_u16 &)ce0; // #7203
            vector_u16 &reinterpret_1 = (vector_u16 &)co0; // #7204
            vector_u16 h0_u16; // #7205
            vor(h0_u16, reinterpret, reinterpret_1, pset_b8(PAT_ALL), MODE_ZEROING); // #7206
            vector_bf16 &reinterpret_2 = (vector_bf16 &)h0_u16; // #7207
            vsts((vector_u16 &)reinterpret_2, (__ubuf__ uint16_t *)(out_buf + (r0)), 0, NORM_B16,
                pset_b8(PAT_ALL)); // #7208
            vector_bf16 ce1; // #7209
            vcvt(ce1, be0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #7210
            vector_bf16 co1; // #7211
            vcvt(co1, bo0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #7212
            vector_u16 &reinterpret_3 = (vector_u16 &)ce1; // #7213
            vector_u16 &reinterpret_4 = (vector_u16 &)co1; // #7214
            vector_u16 h1_u16; // #7215
            vor(h1_u16, reinterpret_3, reinterpret_4, pset_b8(PAT_ALL), MODE_ZEROING); // #7216
            vector_bf16 &reinterpret_5 = (vector_bf16 &)h1_u16; // #7217
            vsts((vector_u16 &)reinterpret_5, (__ubuf__ uint16_t *)(out_buf + (r1)), 0, NORM_B16,
                pset_b8(PAT_ALL)); // #7218
        }
    }
}

} // namespace local_moe_ffn_bf16_detail

__aicore__ inline void local_moe_ffn_bf16_vec(GM_ADDR x_flat_, GM_ADDR topk_indices_, GM_ADDR topk_probs_,
    GM_ADDR w_gate_, GM_ADDR w_up_, GM_ADDR w_down_, GM_ADDR x_shared_, GM_ADDR w_sh_fc1_, GM_ADDR w_sh_fc2_,
    GM_ADDR w_mod_fc1_, GM_ADDR w_mod_fc2_, GM_ADDR sorted_output_, GM_ADDR sh_ws_, GM_ADDR bucket_e_,
    GM_ADDR bucket_row_, GM_ADDR sorted_token_row_, GM_ADDR row_to_sorted_pos_, GM_ADDR tile_sched_, GM_ADDR meta_out_,
    GM_ADDR out_routed_, GM_ADDR out_shared_, int32_t G, int32_t V, int32_t G2_tile_m, int32_t G4_2tile_m,
    int32_t G2_hrows, int32_t H, int32_t S, int32_t E_per_h, int32_t Eh_pad, int32_t VH, int32_t E_pad, int32_t S_six,
    int32_t S_pad_six, int32_t B_cap, int32_t N_cap, int32_t T_cap, int32_t H_dhead, int32_t R, int32_t E, int32_t M_sh,
    int32_t M0, int32_t M1, int32_t M2, int32_t M_max, int32_t SH_WS_SLOTS, int32_t has_mod, GM_ADDR workspace) {
    GMTensor<bfloat16_t> x_flat((__gm__ bfloat16_t *)x_flat_);
    GMTensor<int32_t> topk_indices((__gm__ int32_t *)topk_indices_);
    GMTensor<float> topk_probs((__gm__ float *)topk_probs_);
    GMTensor<bfloat16_t> w_gate((__gm__ bfloat16_t *)w_gate_);
    GMTensor<bfloat16_t> w_up((__gm__ bfloat16_t *)w_up_);
    GMTensor<bfloat16_t> w_down((__gm__ bfloat16_t *)w_down_);
    GMTensor<bfloat16_t> x_shared((__gm__ bfloat16_t *)x_shared_);
    GMTensor<bfloat16_t> w_sh_fc1((__gm__ bfloat16_t *)w_sh_fc1_);
    GMTensor<bfloat16_t> w_sh_fc2((__gm__ bfloat16_t *)w_sh_fc2_);
    GMTensor<bfloat16_t> w_mod_fc1((__gm__ bfloat16_t *)w_mod_fc1_);
    GMTensor<bfloat16_t> w_mod_fc2((__gm__ bfloat16_t *)w_mod_fc2_);
    GMTensor<bfloat16_t> sorted_output((__gm__ bfloat16_t *)sorted_output_);
    GMTensor<bfloat16_t> sh_ws((__gm__ bfloat16_t *)sh_ws_);
    GMTensor<int32_t> bucket_e((__gm__ int32_t *)bucket_e_);
    GMTensor<int32_t> bucket_row((__gm__ int32_t *)bucket_row_);
    GMTensor<int32_t> sorted_token_row((__gm__ int32_t *)sorted_token_row_);
    GMTensor<int32_t> row_to_sorted_pos((__gm__ int32_t *)row_to_sorted_pos_);
    GMTensor<int32_t> tile_sched((__gm__ int32_t *)tile_sched_);
    GMTensor<int32_t> meta_out((__gm__ int32_t *)meta_out_);
    GMTensor<bfloat16_t> out_routed((__gm__ bfloat16_t *)out_routed_);
    GMTensor<bfloat16_t> out_shared((__gm__ bfloat16_t *)out_shared_);
    const int32_t gid = GetCubeIdx(); // #8080
    const int32_t sb = GetSubBlockIdx(); // #2
    const int32_t vid = (gid * 2) + sb; // #8081 #4
    const int32_t sb_row = sb * 128; // #5
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_g((uint64_t)(0), (uint64_t)(32768)); // #8098
    const Tensor<int32_t, Position::UB> ub_idx((uint64_t)(65536)); // #8099
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_u((uint64_t)(66048), (uint64_t)(32768)); // #8100
    const Buff<bfloat16_t, Position::UB, 2> ub_work((uint64_t)(131584), (uint64_t)(24576)); // #8101
    const Buff<bfloat16_t, Position::UB, 2> ub_h_bf16((uint64_t)(180736), (uint64_t)(8192)); // #8102
    const Tensor<int32_t, Position::UB> r2s_win_ub((uint64_t)(197120)); // #8103
    const Tensor<float, Position::UB> prob_win_ub((uint64_t)(200192)); // #8104
    const Tensor<float, Position::UB> prob_win_chunks = prob_win_ub; // #8105
    const Tensor<float, Position::UB> ones_f32_ub((uint64_t)(203264)); // #8106
    const Tensor<float, Position::UB> poll_f32_ub((uint64_t)(203520)); // #8107
    SEvent<PIPE_MTE2, PIPE_S, 0, 0> ev_idx_ready; // #8108
    SEvent<PIPE_S, PIPE_MTE2, 0, 0> ev_idx_s2m2; // #8109
    SEvent<PIPE_V, PIPE_S, 0, 0> ev_r_v2s; // #54
    SEvent<PIPE_S, PIPE_V, 0, 0> ev_r_s2v; // #55
    SEvent<PIPE_V, PIPE_MTE2, 0, 2> ev_r_v2m2; // #56
    SEvent<PIPE_V, PIPE_MTE3, 0, 0> ev_r_v2m3; // #57
    SEvent<PIPE_MTE3, PIPE_V, 0, 2> ev_r_m32v; // #58
    SEvent<PIPE_S, PIPE_MTE3, 0, 0> ev_r_s2m3; // #59
    SEvent<PIPE_MTE3, PIPE_S, 0, 0> ev_r_off_m32s; // #60
    DEvent<PIPE_MTE2, PIPE_MTE3, 0, 0, 1> ev_g_ready; // #61
    DEvent<PIPE_MTE3, PIPE_MTE2, 2, 0, 1> ev_g_valid; // #62
    SEvent<PIPE_MTE3, PIPE_MTE2, 0, 2> ev_work_m32m2; // #63
    SEvent<PIPE_V, PIPE_MTE2, 0, 2> ev_work_v2m2; // #64
    DEvent<PIPE_MTE2, PIPE_V, 0, 0, 1> ev_gu_ready; // #65
    DEvent<PIPE_V, PIPE_MTE2, 2, 0, 1> ev_gu_valid; // #66
    DEvent<PIPE_V, PIPE_MTE3, 0, 0, 1> ev_h_ready; // #67
    DEvent<PIPE_MTE3, PIPE_V, 2, 0, 1> ev_h_valid; // #68
    const int32_t mul_1 = G2_tile_m * 256; // #8110
    const int32_t mul_150 = mul_1 * 2; // #8111
    const GMTensor<bfloat16_t> x_ws((__gm__ bfloat16_t *)(workspace + (0))); // #8112
    const int32_t mul_2 = G2_hrows * 128; // #8113
    const int32_t add_835 = mul_150 + (mul_2 * 2); // #8114 #8115
    const GMTensor<bfloat16_t> h_ws((__gm__ bfloat16_t *)(workspace + (mul_150))); // #8116
    const int32_t add_836 = add_835 + 1024; // #8117
    const GMTensor<float> head_done((__gm__ float *)(workspace + (add_835))); // #8118
    const int32_t mul_3 = VH * Eh_pad; // #8119
    const int32_t mul_152 = mul_3 * 4; // #8120
    const int32_t add_837 = add_836 + mul_152; // #8121
    const GMTensor<int32_t> local_hist((__gm__ int32_t *)(workspace + (add_836))); // #8122
    const int32_t add_838 = add_837 + mul_152; // #8125
    const GMTensor<int32_t> core_base((__gm__ int32_t *)(workspace + (add_837))); // #8126
    const int32_t mul_5 = H * Eh_pad; // #8127
    const int32_t mul_154 = mul_5 * 4; // #8128
    const int32_t add_839 = add_838 + mul_154; // #8129
    const GMTensor<int32_t> expert_counts((__gm__ int32_t *)(workspace + (add_838))); // #8130
    const GMTensor<int32_t> expert_offsets((__gm__ int32_t *)(workspace + (add_839))); // #8134
    const GMTensor<int32_t> tile_base_ws((__gm__ int32_t *)(workspace + (add_839 + mul_154))); // #8133 #8138
    // sync.mutex vc id=0: the producer side; its 2 tokens are drained before the return  // #8139
    VEC_READY<PIPE_V>(1); // #8140
    VEC_READY<PIPE_V>(1); // #8140
    // sync.mutex vc id=2: the producer side; its 2 tokens are drained before the return  // #8141
    const int32_t idiv_81 = M0 / 128; // #8377
    const int32_t idiv_82 = M0 % 128; // #8378
    const bool idiv_83 = idiv_82 != 0; // #8379
    const bool idiv_84 = M0 < 0; // #8380
    const bool idiv_86 = idiv_84 == false; // #8382
    const bool idiv_87 = idiv_83 && idiv_86; // #8383
    const int32_t idiv_88 = (idiv_87) ? (1) : (0); // #8384
    const int32_t t0_sh = idiv_81 + idiv_88; // #8142
    const int32_t idiv_89 = M1 / 128; // #8385
    const int32_t idiv_90 = M1 % 128; // #8386
    const bool idiv_91 = idiv_90 != 0; // #8387
    const bool idiv_92 = M1 < 0; // #8388
    const bool idiv_94 = idiv_92 == false; // #8390
    const bool idiv_95 = idiv_91 && idiv_94; // #8391
    const int32_t idiv_96 = (idiv_95) ? (1) : (0); // #8392
    const int32_t t1_sh = idiv_89 + idiv_96; // #8143
    const int32_t idiv_97 = M2 / 128; // #8393
    const int32_t idiv_98 = M2 % 128; // #8394
    const bool idiv_99 = idiv_98 != 0; // #8395
    const bool idiv_100 = M2 < 0; // #8396
    const bool idiv_102 = idiv_100 == false; // #8398
    const bool idiv_103 = idiv_99 && idiv_102; // #8399
    const int32_t idiv_104 = (idiv_103) ? (1) : (0); // #8400
    const int32_t t2_sh = idiv_97 + idiv_104; // #8144
    const int32_t total_sh_tiles = (t0_sh + t1_sh) + t2_sh; // #8145 #8146
    const int32_t rgid = (G - 1) - gid; // #8147 #8148
    const int32_t rem_sh_tiles = Max(0, total_sh_tiles - rgid); // #8149 #8150
    const int32_t idiv_105 = rem_sh_tiles / G; // #8401
    const int32_t idiv_106 = rem_sh_tiles % G; // #8402
    const bool idiv_107 = idiv_106 != 0; // #8403
    const bool idiv_108 = rem_sh_tiles < 0; // #8404
    const bool idiv_109 = G < 0; // #8405
    const bool idiv_110 = idiv_108 == idiv_109; // #8406
    const bool idiv_111 = idiv_107 && idiv_110; // #8407
    const int32_t idiv_112 = (idiv_111) ? (1) : (0); // #8408
    const int32_t my_sh_tiles = idiv_105 + idiv_112; // #8151
    const int32_t idiv_113 = my_sh_tiles / 2; // #8409
    const int32_t idiv_114 = my_sh_tiles % 2; // #8410
    const bool idiv_115 = idiv_114 != 0; // #8411
    const bool idiv_116 = my_sh_tiles < 0; // #8412
    const bool idiv_118 = idiv_116 == false; // #8414
    const bool idiv_119 = idiv_115 && idiv_118; // #8415
    const int32_t idiv_120 = (idiv_119) ? (1) : (0); // #8416
    const int32_t n_sh_waves = idiv_113 + idiv_120; // #8152
    const bool cmp = has_mod != 0; // #8153
    int32_t n_sh_stripes_state = 0; // #8154
    if (cmp) { // #8157
        n_sh_stripes_state = 20; // #8155
    } else {
        n_sh_stripes_state = 10; // #8156
    }
    const int32_t n_sh_stripes = (int32_t)(n_sh_stripes_state); // #8158
    int32_t n_sh_pairs_state = 0; // #8160
    if (cmp) { // #8163
        n_sh_pairs_state = 10; // #8161
    } else {
        n_sh_pairs_state = 5; // #8162
    }
    const int32_t n_sh_pairs = (int32_t)(n_sh_pairs_state); // #8164
    local_moe_ffn_bf16_detail::vf_fill_ones_f32_1(ones_f32_ub.ptr()); // #1518
    const int32_t idiv_121 = S / 16; // #8417
    const int32_t idiv_122 = S % 16; // #8418
    const bool idiv_123 = idiv_122 != 0; // #8419
    const bool idiv_127 = idiv_123 && true; // #8423
    const int32_t idiv_128 = (idiv_127) ? (1) : (0); // #8424
    const int32_t s_blocks = idiv_121 + idiv_128; // #1519
    const int32_t idiv_129 = s_blocks / V; // #8425
    const int32_t idiv_130 = s_blocks % V; // #8426
    const bool idiv_131 = idiv_130 != 0; // #8427
    const bool idiv_133 = V < 0; // #8429
    const bool idiv_134 = false != idiv_133; // #8430
    const bool idiv_135 = idiv_131 && idiv_134; // #8431
    const int32_t idiv_136 = (idiv_135) ? (1) : (0); // #8432
    const int32_t q_blk = idiv_129 - idiv_136; // #1520
    const int32_t rm_blk = s_blocks - (q_blk * V); // #1521 #1522
    const int32_t b_lo = (vid * q_blk) + Min(vid, rm_blk); // #1523 #1524 #1525
    const bool cmp_66 = vid < rm_blk; // #1527
    int32_t extra_b_2_state = 0; // #7377
    if (cmp_66) { // #1531
        extra_b_2_state = 1; // #7378
    } else {
        extra_b_2_state = 0; // #7379
    }
    const int32_t extra_b_2 = (int32_t)(extra_b_2_state); // #7380
    const int32_t b_hi = (b_lo + q_blk) + extra_b_2; // #1532 #1533
    const int32_t r_s_lo = Min(b_lo * 16, S); // #1534 #1535
    const int32_t r_s_hi = Min(b_hi * 16, S); // #1536 #1537
    const int32_t n_route_elems = Max(0, r_s_hi - r_s_lo) * 6; // #1538 #1539 #1540
    const Tensor<bfloat16_t, Position::UB> slot_215 = ub_work.slot[0]; // #1541
    const Tensor<bfloat16_t, Position::UB> view_112 = ub_work.slot[0]; // #1542
    const Tensor<int32_t, Position::UB> view_113 = ub_work.slot[0].as<int32_t>(); // #1543
    const Tensor<int32_t, Position::UB> route_ub = ub_work.slot[0].as<int32_t>(); // #1544
    simt::launch<local_moe_ffn_bf16_detail::simt_bf16_route_hist>(256, topk_indices.ptr(), local_hist.ptr(),
        route_ub.ptr(), (int32_t)(vid), (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
        (int32_t)(S_six), (int32_t)(r_s_lo), (int32_t)(n_route_elems), (int32_t)(VH)); // #1573
    ALLVEC_READY<PIPE_V>(4); // #1574
    ALLVEC_WAIT<PIPE_S>(4); // #1575
    simt::launch<local_moe_ffn_bf16_detail::simt_bf16_route_scan1>(64, local_hist.ptr(), core_base.ptr(),
        expert_counts.ptr(), (int32_t)(vid), (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
        (int32_t)(VH)); // #1608
    ALLVEC_READY<PIPE_V>(5); // #1609
    ALLVEC_WAIT<PIPE_S>(5); // #1610
    if (vid == 0) { // #1611 #1722
        const Tensor<bfloat16_t, Position::UB> slot_216 = ub_work.slot[0]; // #1612
        const Tensor<bfloat16_t, Position::UB> view_114 = ub_work.slot[0]; // #1613
        const Tensor<int32_t, Position::UB> view_115 = ub_work.slot[0].as<int32_t>(); // #1614
        const Tensor<int32_t, Position::UB> ec_ub = ub_work.slot[0].as<int32_t>(); // #1615
        const Tensor<bfloat16_t, Position::UB> slot_217 = ub_work.slot[0]; // #1616
        const Tensor<bfloat16_t, Position::UB> view_116 = ub_work.slot[0][512]; // #1617
        const Tensor<int32_t, Position::UB> view_117 = ub_work.slot[0].as<int32_t>()[256]; // #1618
        const Tensor<int32_t, Position::UB> eo_ub = ub_work.slot[0].as<int32_t>()[256]; // #1619
        const Tensor<bfloat16_t, Position::UB> slot_218 = ub_work.slot[1]; // #1620
        const Tensor<bfloat16_t, Position::UB> view_118 = ub_work.slot[1]; // #1621
        const Tensor<int32_t, Position::UB> view_119 = ub_work.slot[1].as<int32_t>(); // #1622
        const Tensor<int32_t, Position::UB> tb_ub = ub_work.slot[1].as<int32_t>(); // #1623
        const Tensor<bfloat16_t, Position::UB> slot_219 = ub_work.slot[1]; // #1624
        const Tensor<bfloat16_t, Position::UB> view_120 = ub_work.slot[1][512]; // #1625
        const Tensor<int32_t, Position::UB> view_121 = ub_work.slot[1].as<int32_t>()[256]; // #1626
        const Tensor<int32_t, Position::UB> zero_hd_i32 = ub_work.slot[1].as<int32_t>()[256]; // #1627
        const Tensor<bfloat16_t, Position::UB> slot_220 = ub_work.slot[1]; // #1628
        const Tensor<bfloat16_t, Position::UB> view_122 = ub_work.slot[1][512]; // #1629
        const Tensor<float, Position::UB> view_123 = ub_work.slot[1].as<float>()[256]; // #1630
        const Tensor<float, Position::UB> zero_hd_f32 = ub_work.slot[1].as<float>()[256]; // #1631
        const Tensor<int32_t, Position::UB> meta_ub = ub_idx; // #1632
        ev_r_v2m2.set(); // #1633
        ev_r_v2m2.wait(); // #1634
        local_moe_ffn_bf16_detail::vf_zero_i32_1(ub_idx.ptr()); // #1637
        local_moe_ffn_bf16_detail::vf_zero_i32_4(zero_hd_i32.ptr()); // #1643
        ev_r_v2m3.set(); // #1644
        ev_r_v2m3.wait(); // #1645
        ub_to_gm_pad(head_done, zero_hd_f32, 1, 1024, 0, 0); // #1646
        ev_r_v2s.set(); // #1647
        ev_r_v2s.wait(); // #1648
        int32_t global_pos_4_state = 0; // #7381
        int32_t total_tiles_s_4_state = 0; // #7382
        for (int32_t h = 0; h < H; h += 1) { // #7405
            const int32_t global_pos_carry = (int32_t)(global_pos_4_state); // #7383
            const int32_t total_tiles_s_carry = (int32_t)(total_tiles_s_4_state); // #7384
            const Tensor<int32_t, Position::UB> view_124 = ub_work.slot[0].as<int32_t>(); // #1651
            const GMTensor<int32_t> view_125 = expert_counts[(h * Eh_pad)]; // #1654
            gm_to_ub_pad(view_124, view_125, 1, Eh_pad * 4, 0, 0); // #8037 #1655
            ev_idx_ready.set(); // #1656
            ev_idx_ready.wait(); // #1657
            int32_t global_pos_3_state = global_pos_carry; // #7385
            int32_t total_tiles_s_3_state = total_tiles_s_carry; // #7386
            for (int32_t e_l = 0; e_l < E_per_h; e_l += 1) { // #7399
                const int32_t global_pos_carry_1 = (int32_t)(global_pos_3_state); // #7387
                const int32_t total_tiles_s_carry_1 = (int32_t)(total_tiles_s_3_state); // #7388
                const Tensor<int32_t, Position::UB> point = ub_work.slot[0].as<int32_t>()[e_l]; // #1658
                const int32_t cnt_e = point.load(0); // #1659
                const Tensor<int32_t, Position::UB> point_1 = ub_work.slot[0].as<int32_t>()[(256 + e_l)]; // #1660
                point_1.store(0, (int32_t)(global_pos_carry_1)); // #1661
                const Tensor<int32_t, Position::UB> point_2 = ub_work.slot[1].as<int32_t>()[e_l]; // #1662
                point_2.store(0, (int32_t)(total_tiles_s_carry_1)); // #1663
                const bool cmp_68 = cnt_e > 0; // #1664
                int32_t global_pos_2_state = 0; // #7389
                int32_t total_tiles_s_2_state = 0; // #7390
                if (cmp_68) { // #1671
                    const int32_t idiv_137 = cnt_e / 16; // #8433
                    const int32_t idiv_138 = cnt_e % 16; // #8434
                    const bool idiv_139 = idiv_138 != 0; // #8435
                    const bool idiv_140 = cnt_e < 0; // #8436
                    const bool idiv_142 = idiv_140 == false; // #8438
                    const bool idiv_143 = idiv_139 && idiv_142; // #8439
                    const int32_t idiv_144 = (idiv_143) ? (1) : (0); // #8440
                    const int32_t idiv_145 = idiv_137 + idiv_144; // #8441
                    const int32_t align = idiv_145 * 16; // #1665
                    const int32_t global_pos_1 = global_pos_carry_1 + align; // #1666
                    const int32_t idiv_146 = cnt_e / 256; // #8442
                    const int32_t idiv_147 = cnt_e % 256; // #8443
                    const bool idiv_148 = idiv_147 != 0; // #8444
                    const bool idiv_152 = idiv_148 && idiv_142; // #8448
                    const int32_t idiv_153 = (idiv_152) ? (1) : (0); // #8449
                    const int32_t ceil_div = idiv_146 + idiv_153; // #1667
                    const int32_t total_tiles_s_1 = total_tiles_s_carry_1 + ceil_div; // #1668
                    global_pos_2_state = global_pos_1; // #7391
                    total_tiles_s_2_state = total_tiles_s_1; // #7392
                } else {
                    global_pos_2_state = global_pos_carry_1; // #7393
                    total_tiles_s_2_state = total_tiles_s_carry_1; // #7394
                }
                const int32_t global_pos_2 = (int32_t)(global_pos_2_state); // #7395
                const int32_t total_tiles_s_2 = (int32_t)(total_tiles_s_2_state); // #7396
                global_pos_3_state = global_pos_2; // #7397
                total_tiles_s_3_state = total_tiles_s_2; // #7398
            }
            const int32_t global_pos_3 = (int32_t)(global_pos_3_state); // #7400
            const int32_t total_tiles_s_3 = (int32_t)(total_tiles_s_3_state); // #7401
            const int32_t sub_122 = Eh_pad - E_per_h; // #1674
            for (int32_t e_p = 0; e_p < sub_122; e_p += 1) { // #7402
                const int32_t add_111 = E_per_h + e_p; // #1675
                const Tensor<int32_t, Position::UB> point_3 = ub_work.slot[0].as<int32_t>()[(256 + add_111)]; // #1676
                point_3.store(0, (int32_t)(0)); // #1678
                const Tensor<int32_t, Position::UB> point_4 = ub_work.slot[1].as<int32_t>()[add_111]; // #1680
                point_4.store(0, (int32_t)(0)); // #1682
            }
            ev_r_s2m3.set(); // #1685
            ev_r_s2m3.wait(); // #1686
            const GMTensor<int32_t> view_126 = expert_offsets[(h * Eh_pad)]; // #1689
            const Tensor<int32_t, Position::UB> view_127 = ub_work.slot[0].as<int32_t>()[256]; // #1690
            const int32_t mul_122 = Eh_pad * 4; // #8038
            ub_to_gm_pad(view_126, view_127, 1, mul_122, 0, 0); // #1691
            const GMTensor<int32_t> view_128 = tile_base_ws[(h * Eh_pad)]; // #1694
            const Tensor<int32_t, Position::UB> view_129 = ub_work.slot[1].as<int32_t>(); // #1695
            ub_to_gm_pad(view_128, view_129, 1, mul_122, 0, 0); // #1696
            ev_r_off_m32s.set(); // #1697
            ev_r_off_m32s.wait(); // #1698
            ev_idx_s2m2.set(); // #1699
            ev_idx_s2m2.wait(); // #1700
            if (h < 13) { // #1701 #1706
                ub_idx.store(3 + h, (int32_t)(total_tiles_s_3 - total_tiles_s_carry)); // #1703 #1702 #1705
            }
            global_pos_4_state = global_pos_3; // #7403
            total_tiles_s_4_state = total_tiles_s_3; // #7404
        }
        const int32_t global_pos_4 = (int32_t)(global_pos_4_state); // #7406
        const int32_t total_tiles_s_4 = (int32_t)(total_tiles_s_4_state); // #7407
        ub_idx.store(0, (int32_t)(total_tiles_s_4)); // #1710
        ub_idx.store(1, (int32_t)(global_pos_4)); // #1712
        ub_idx.store(2, (int32_t)(0)); // #1715
        ev_r_s2m3.set(); // #1716
        ev_r_s2m3.wait(); // #1717
        const GMTensor<int32_t> view_130 = meta_out; // #1718
        ub_to_gm_pad(view_130, meta_ub, 1, 64, 0, 0); // #1719
        ev_r_m32v.set(); // #1720
        ev_r_m32v.wait(); // #1721
    }
    ALLVEC_READY<PIPE_MTE3>(4); // #1723
    ALLVEC_WAIT<PIPE_S>(4); // #1724
    ev_r_s2v.set(); // #1725
    ev_r_s2v.wait(); // #1726
    if (my_sh_tiles > 0) { // #1727 #2103
        PipeBarrier<PIPE_ALL>(); // #1728
        const int32_t sb_sh_row = sb * 64; // #1729
        const Tensor<bfloat16_t, Position::UB> slot_221 = ub_work.slot[0]; // #1730
        const Tensor<bfloat16_t, Position::UB> view_131 = ub_work.slot[0]; // #1731
        const Tensor<bfloat16_t, Position::UB> sh_h_ub0 = ub_work.slot[0]; // #1732
        const Tensor<bfloat16_t, Position::UB> slot_222 = ub_work.slot[1]; // #1733
        const Tensor<bfloat16_t, Position::UB> view_132 = ub_work.slot[1]; // #1734
        const Tensor<bfloat16_t, Position::UB> sh_h_ub1 = ub_work.slot[1]; // #1735
        int32_t gu_beat_0a_v_16_state = 0; // #7408
        for (int32_t w_sh_1 = 0; w_sh_1 < n_sh_waves; w_sh_1 += 1) { // #7550
            const int32_t gu_beat_0a_v_carry = (int32_t)(gu_beat_0a_v_16_state); // #7409
            const int32_t m0_idx_1 = w_sh_1 * 2; // #1737
            const int32_t m1_idx_1 = m0_idx_1 + 1; // #1738
            const int32_t rgid_4 = (G - 1) - gid; // #1739 #1740
            const int32_t sh_tid_3 = rgid_4 + (m0_idx_1 * G); // #1741 #1742
            const bool cmp_71 = sh_tid_3 < t0_sh; // #1746
            int32_t mod_id_23_state = 0; // #7410
            int32_t vm_23_state = 0; // #7412
            if (cmp_71) { // #1775
                const int32_t row_start_19 = sh_tid_3 * 128; // #1748
                const int32_t vm_19 = Min(128, M0 - row_start_19); // #1749 #1750
                mod_id_23_state = 0; // #7413
                vm_23_state = vm_19; // #7415
            } else {
                const bool cmp_72 = sh_tid_3 < (t0_sh + t1_sh); // #1751 #1752
                int32_t mod_id_22_state = 0; // #7416
                int32_t vm_22_state = 0; // #7418
                if (cmp_72) { // #1772
                    const int32_t local_t_6 = sh_tid_3 - t0_sh; // #1754
                    const int32_t row_start_20 = M0 + (local_t_6 * 128); // #1755 #1756
                    const int32_t vm_20 = Min(128, (M0 + M1) - row_start_20); // #1757 #1758 #1759
                    mod_id_22_state = 1; // #7419
                    vm_22_state = vm_20; // #7421
                } else {
                    const int32_t local_t_7 = (sh_tid_3 - t0_sh) - t1_sh; // #1761 #1762
                    const int32_t add_118 = M0 + M1; // #1763
                    const int32_t row_start_21 = add_118 + (local_t_7 * 128); // #1764 #1765
                    const int32_t vm_21 = Min(128, (add_118 + M2) - row_start_21); // #1767 #1768 #1769
                    mod_id_22_state = 2; // #7422
                    vm_22_state = vm_21; // #7424
                }
                const int32_t mod_id_22 = (int32_t)(mod_id_22_state); // #7425
                const int32_t vm_22 = (int32_t)(vm_22_state); // #7427
                mod_id_23_state = mod_id_22; // #7428
                vm_23_state = vm_22; // #7430
            }
            const int32_t mod_id_23 = (int32_t)(mod_id_23_state); // #7431
            const int32_t vm_23 = (int32_t)(vm_23_state); // #7432
            const bool cmp_73 = m1_idx_1 < my_sh_tiles; // #1779
            int32_t can_pair_11_state = 0; // #7433
            int32_t vm_sh1_3_state = 0; // #7434
            if (cmp_73) { // #1829
                const int32_t sh_tid_4 = rgid_4 + (m1_idx_1 * G); // #1782 #1783
                const bool cmp_74 = sh_tid_4 < t0_sh; // #1787
                int32_t mod_id_29_state = 0; // #7435
                int32_t vm_29_state = 0; // #7437
                if (cmp_74) { // #1816
                    const int32_t row_start_25 = sh_tid_4 * 128; // #1789
                    const int32_t vm_25 = Min(128, M0 - row_start_25); // #1790 #1791
                    mod_id_29_state = 0; // #7438
                    vm_29_state = vm_25; // #7440
                } else {
                    const bool cmp_75 = sh_tid_4 < (t0_sh + t1_sh); // #1792 #1793
                    int32_t mod_id_28_state = 0; // #7441
                    int32_t vm_28_state = 0; // #7443
                    if (cmp_75) { // #1813
                        const int32_t local_t_8 = sh_tid_4 - t0_sh; // #1795
                        const int32_t row_start_26 = M0 + (local_t_8 * 128); // #1796 #1797
                        const int32_t vm_26 = Min(128, (M0 + M1) - row_start_26); // #1798 #1799 #1800
                        mod_id_28_state = 1; // #7444
                        vm_28_state = vm_26; // #7446
                    } else {
                        const int32_t local_t_9 = (sh_tid_4 - t0_sh) - t1_sh; // #1802 #1803
                        const int32_t add_123 = M0 + M1; // #1804
                        const int32_t row_start_27 = add_123 + (local_t_9 * 128); // #1805 #1806
                        const int32_t vm_27 = Min(128, (add_123 + M2) - row_start_27); // #1808 #1809 #1810
                        mod_id_28_state = 2; // #7447
                        vm_28_state = vm_27; // #7449
                    }
                    const int32_t mod_id_28 = (int32_t)(mod_id_28_state); // #7450
                    const int32_t vm_28 = (int32_t)(vm_28_state); // #7452
                    mod_id_29_state = mod_id_28; // #7453
                    vm_29_state = vm_28; // #7455
                }
                const int32_t mod_id_29 = (int32_t)(mod_id_29_state); // #7456
                const int32_t vm_29 = (int32_t)(vm_29_state); // #7457
                const bool cmp_76 = has_mod == 0; // #1817
                int32_t can_pair_10_state = 0; // #7458
                if (cmp_76) { // #1826
                    can_pair_10_state = 1; // #7459
                } else {
                    const bool cmp_77 = mod_id_23 == mod_id_29; // #1819
                    int32_t can_pair_9_state = 0; // #7460
                    if (cmp_77) { // #1823
                        can_pair_9_state = 1; // #7461
                    } else {
                        can_pair_9_state = 0; // #7462
                    }
                    can_pair_10_state = (int32_t)(can_pair_9_state); // #7463 #7464
                }
                can_pair_11_state = (int32_t)(can_pair_10_state); // #7465 #7466
                vm_sh1_3_state = vm_29; // #7467
            } else {
                can_pair_11_state = 0; // #7468
                vm_sh1_3_state = 0; // #7469
            }
            const int32_t can_pair_11 = (int32_t)(can_pair_11_state); // #7470
            const int32_t vm_sh1_3 = (int32_t)(vm_sh1_3_state); // #7471
            const bool cmp_78 = can_pair_11 != 0; // #1830
            int32_t gu_beat_0a_v_15_state = 0; // #7472
            if (cmp_78) { // #2099
                const int32_t local_vm0 = Min(64, Max(vm_23 - sb_sh_row, 0)); // #1831 #1832 #1833
                const int32_t local_vm1 = Min(64, Max(vm_sh1_3 - sb_sh_row, 0)); // #1834 #1835 #1836
                const int32_t mul_29 = gid * M_max; // #1837
                const int32_t ws_base0 = (mul_29 + m0_idx_1) * n_sh_stripes; // #1838 #1839
                const int32_t ws_base1 = (mul_29 + m1_idx_1) * n_sh_stripes; // #1841 #1842
                const bool cmp_79 = local_vm0 > 0; // #1843
                int32_t gu_beat_0a_v_9_state = 0; // #7473
                if (cmp_79) { // #2000
                    const bool cmp_80 = local_vm1 > 0; // #1844
                    int32_t gu_beat_0a_v_4_state = 0; // #7474
                    if (cmp_80) { // #1948
                        int32_t gu_beat_0a_v_2_state = gu_beat_0a_v_carry; // #7475
                        for (int32_t s_sh_2 = 0; s_sh_2 < n_sh_stripes; s_sh_2 += 1) { // #7478
                            const int32_t gu_beat_0a_v_carry_1 = (int32_t)(gu_beat_0a_v_2_state); // #7476
                            WAIT_CUBE<PIPE_S>(1); // #1845
                            ev_h_valid.wait(); // #1846
                            const Tensor<bfloat16_t, Position::UB> slot_223 =
                                ub_cv_g.get(gu_beat_0a_v_carry_1); // #1847
                            const Tensor<bfloat16_t, Position::UB> view_133 =
                                ub_cv_g.get(gu_beat_0a_v_carry_1); // #1848
                            const Tensor<bfloat16_t, Position::UB> slot_224 =
                                ub_cv_g.get(gu_beat_0a_v_carry_1); // #1849
                            const Tensor<bfloat16_t, Position::UB> view_134 =
                                ub_cv_g.get(gu_beat_0a_v_carry_1)[8192]; // #1850
                            local_moe_ffn_bf16_detail::vf_swiglu7(
                                view_133.ptr(), view_134.ptr(), sh_h_ub0.ptr(), (int32_t)(local_vm0)); // #1877
                            ev_h_ready.set(); // #1878
                            ev_h_valid.wait(); // #1879
                            const Tensor<bfloat16_t, Position::UB> slot_225 =
                                ub_cv_u.get(gu_beat_0a_v_carry_1); // #1880
                            const Tensor<bfloat16_t, Position::UB> view_135 =
                                ub_cv_u.get(gu_beat_0a_v_carry_1); // #1881
                            const Tensor<bfloat16_t, Position::UB> slot_226 =
                                ub_cv_u.get(gu_beat_0a_v_carry_1); // #1882
                            const Tensor<bfloat16_t, Position::UB> view_136 =
                                ub_cv_u.get(gu_beat_0a_v_carry_1)[8192]; // #1883
                            local_moe_ffn_bf16_detail::vf_swiglu7(
                                view_135.ptr(), view_136.ptr(), sh_h_ub1.ptr(), (int32_t)(local_vm1)); // #1884
                            ev_h_ready.set(); // #1885
                            VEC_READY<PIPE_V>(1); // #1886
                            const int32_t gu_beat_0a_v_1 = gu_beat_0a_v_carry_1 + 1; // #1887
                            ev_h_ready.wait(); // #1888
                            const GMTensor<bfloat16_t> view_137 =
                                sh_ws[(((ws_base0 + s_sh_2) * 16384) + (sb_sh_row * 128))]; // #1889 #1892
                            ub_to_gm_pad(view_137, sh_h_ub0, 1, (local_vm0 * 128) * 2, 0, 0, 4); // #1893 #8040 #1894
                            ev_h_valid.set(); // #1895
                            ev_h_ready.wait(); // #1896
                            const GMTensor<bfloat16_t> view_138 =
                                sh_ws[(((ws_base1 + s_sh_2) * 16384) + (sb_sh_row * 128))]; // #1897 #1900
                            ub_to_gm_pad(view_138, sh_h_ub1, 1, (local_vm1 * 128) * 2, 0, 0, 4); // #1901 #8041 #1902
                            ev_h_valid.set(); // #1903
                            gu_beat_0a_v_2_state = gu_beat_0a_v_1; // #7477
                        }
                        gu_beat_0a_v_4_state = (int32_t)(gu_beat_0a_v_2_state); // #7479 #7480
                    } else {
                        int32_t gu_beat_0a_v_3_state = gu_beat_0a_v_carry; // #7481
                        for (int32_t s_pair = 0; s_pair < n_sh_pairs; s_pair += 1) { // #7484
                            const int32_t gb_carry = (int32_t)(gu_beat_0a_v_3_state); // #7482
                            const int32_t s0 = s_pair * 2; // #1906
                            const int32_t s1 = s0 + 1; // #1907
                            WAIT_CUBE<PIPE_S>(1); // #1908
                            ev_h_valid.wait(); // #1909
                            const Tensor<bfloat16_t, Position::UB> slot_227 = ub_cv_g.get(gb_carry); // #1910
                            const Tensor<bfloat16_t, Position::UB> view_139 = ub_cv_g.get(gb_carry); // #1911
                            const Tensor<bfloat16_t, Position::UB> slot_228 = ub_cv_g.get(gb_carry); // #1912
                            const Tensor<bfloat16_t, Position::UB> view_140 = ub_cv_g.get(gb_carry)[8192]; // #1913
                            local_moe_ffn_bf16_detail::vf_swiglu7(
                                view_139.ptr(), view_140.ptr(), sh_h_ub0.ptr(), (int32_t)(local_vm0)); // #1914
                            ev_h_ready.set(); // #1915
                            VEC_READY<PIPE_V>(1); // #1916
                            const int32_t gb = gb_carry + 1; // #1917
                            ev_h_ready.wait(); // #1918
                            const GMTensor<bfloat16_t> view_141 =
                                sh_ws[(((ws_base0 + s0) * 16384) + (sb_sh_row * 128))]; // #1919 #1922
                            const int32_t mul_126 = (local_vm0 * 128) * 2; // #1923 #8042
                            ub_to_gm_pad(view_141, sh_h_ub0, 1, mul_126, 0, 0, 4); // #1924
                            ev_h_valid.set(); // #1925
                            WAIT_CUBE<PIPE_S>(1); // #1926
                            ev_h_valid.wait(); // #1927
                            const Tensor<bfloat16_t, Position::UB> slot_229 = ub_cv_g.get(gb); // #1928
                            const Tensor<bfloat16_t, Position::UB> view_142 = ub_cv_g.get(gb); // #1929
                            const Tensor<bfloat16_t, Position::UB> slot_230 = ub_cv_g.get(gb); // #1930
                            const Tensor<bfloat16_t, Position::UB> view_143 = ub_cv_g.get(gb)[8192]; // #1931
                            local_moe_ffn_bf16_detail::vf_swiglu7(
                                view_142.ptr(), view_143.ptr(), sh_h_ub1.ptr(), (int32_t)(local_vm0)); // #1932
                            ev_h_ready.set(); // #1933
                            VEC_READY<PIPE_V>(1); // #1934
                            const int32_t gb_1 = gb + 1; // #1935
                            ev_h_ready.wait(); // #1936
                            const GMTensor<bfloat16_t> view_144 =
                                sh_ws[(((ws_base0 + s1) * 16384) + (sb_sh_row * 128))]; // #1937 #1940
                            ub_to_gm_pad(view_144, sh_h_ub1, 1, mul_126, 0, 0, 4); // #1942
                            ev_h_valid.set(); // #1943
                            gu_beat_0a_v_3_state = gb_1; // #7483
                        }
                        gu_beat_0a_v_4_state = (int32_t)(gu_beat_0a_v_3_state); // #7485 #7486
                    }
                    gu_beat_0a_v_9_state = (int32_t)(gu_beat_0a_v_4_state); // #7487 #7488
                } else {
                    const bool cmp_81 = local_vm1 > 0; // #1949
                    int32_t gu_beat_0a_v_8_state = 0; // #7489
                    if (cmp_81) { // #1997
                        int32_t gu_beat_0a_v_5_state = gu_beat_0a_v_carry; // #7490
                        for (int32_t s_pair_1 = 0; s_pair_1 < n_sh_pairs; s_pair_1 += 1) { // #7493
                            const int32_t gb_carry_1 = (int32_t)(gu_beat_0a_v_5_state); // #7491
                            const int32_t s0_1 = s_pair_1 * 2; // #1950
                            const int32_t s1_1 = s0_1 + 1; // #1951
                            WAIT_CUBE<PIPE_S>(1); // #1952
                            ev_h_valid.wait(); // #1953
                            const Tensor<bfloat16_t, Position::UB> slot_231 = ub_cv_u.get(gb_carry_1); // #1954
                            const Tensor<bfloat16_t, Position::UB> view_145 = ub_cv_u.get(gb_carry_1); // #1955
                            const Tensor<bfloat16_t, Position::UB> slot_232 = ub_cv_u.get(gb_carry_1); // #1956
                            const Tensor<bfloat16_t, Position::UB> view_146 = ub_cv_u.get(gb_carry_1)[8192]; // #1957
                            local_moe_ffn_bf16_detail::vf_swiglu7(
                                view_145.ptr(), view_146.ptr(), sh_h_ub0.ptr(), (int32_t)(local_vm1)); // #1958
                            ev_h_ready.set(); // #1959
                            VEC_READY<PIPE_V>(1); // #1960
                            const int32_t gb_2 = gb_carry_1 + 1; // #1961
                            ev_h_ready.wait(); // #1962
                            const GMTensor<bfloat16_t> view_147 =
                                sh_ws[(((ws_base1 + s0_1) * 16384) + (sb_sh_row * 128))]; // #1963 #1966
                            const int32_t mul_128 = (local_vm1 * 128) * 2; // #1967 #8044
                            ub_to_gm_pad(view_147, sh_h_ub0, 1, mul_128, 0, 0, 4); // #1968
                            ev_h_valid.set(); // #1969
                            WAIT_CUBE<PIPE_S>(1); // #1970
                            ev_h_valid.wait(); // #1971
                            const Tensor<bfloat16_t, Position::UB> slot_233 = ub_cv_u.get(gb_2); // #1972
                            const Tensor<bfloat16_t, Position::UB> view_148 = ub_cv_u.get(gb_2); // #1973
                            const Tensor<bfloat16_t, Position::UB> slot_234 = ub_cv_u.get(gb_2); // #1974
                            const Tensor<bfloat16_t, Position::UB> view_149 = ub_cv_u.get(gb_2)[8192]; // #1975
                            local_moe_ffn_bf16_detail::vf_swiglu7(
                                view_148.ptr(), view_149.ptr(), sh_h_ub1.ptr(), (int32_t)(local_vm1)); // #1976
                            ev_h_ready.set(); // #1977
                            VEC_READY<PIPE_V>(1); // #1978
                            const int32_t gb_3 = gb_2 + 1; // #1979
                            ev_h_ready.wait(); // #1980
                            const GMTensor<bfloat16_t> view_150 =
                                sh_ws[(((ws_base1 + s1_1) * 16384) + (sb_sh_row * 128))]; // #1981 #1984
                            ub_to_gm_pad(view_150, sh_h_ub1, 1, mul_128, 0, 0, 4); // #1986
                            ev_h_valid.set(); // #1987
                            gu_beat_0a_v_5_state = gb_3; // #7492
                        }
                        gu_beat_0a_v_8_state = (int32_t)(gu_beat_0a_v_5_state); // #7494 #7495
                    } else {
                        int32_t gu_beat_0a_v_7_state = gu_beat_0a_v_carry; // #7496
                        for (int32_t _s_sh = 0; _s_sh < n_sh_stripes; _s_sh += 1) { // #7499
                            const int32_t gu_beat_0a_v_carry_2 = (int32_t)(gu_beat_0a_v_7_state); // #7497
                            WAIT_CUBE<PIPE_S>(1); // #1990
                            VEC_READY<PIPE_V>(1); // #1991
                            gu_beat_0a_v_7_state = gu_beat_0a_v_carry_2 + 1; // #1992 #7498
                        }
                        gu_beat_0a_v_8_state = (int32_t)(gu_beat_0a_v_7_state); // #7500 #7501
                    }
                    gu_beat_0a_v_9_state = (int32_t)(gu_beat_0a_v_8_state); // #7502 #7503
                }
                gu_beat_0a_v_15_state = (int32_t)(gu_beat_0a_v_9_state); // #7504 #7505
            } else {
                const int32_t m_end_1 = Min(m0_idx_1 + 2, my_sh_tiles); // #2001 #2002
                int32_t gu_beat_0a_v_14_state = gu_beat_0a_v_carry; // #7506
                for (int32_t m_idx_1 = m0_idx_1; m_idx_1 < m_end_1; m_idx_1 += 1) { // #7545
                    const int32_t gu_beat_0a_v_carry_3 = (int32_t)(gu_beat_0a_v_14_state); // #7507
                    const int32_t rgid_6 = (G - 1) - gid; // #2003 #2004
                    const int32_t sh_tid_5 = rgid_6 + (m_idx_1 * G); // #2005 #2006
                    const bool cmp_82 = sh_tid_5 < t0_sh; // #2010
                    int32_t vm_35_state = 0; // #7510
                    if (cmp_82) { // #2039
                        const int32_t row_start_31 = sh_tid_5 * 128; // #2012
                        vm_35_state = Min(128, M0 - row_start_31); // #2013 #2014 #7513
                    } else {
                        const bool cmp_83 = sh_tid_5 < (t0_sh + t1_sh); // #2015 #2016
                        int32_t vm_34_state = 0; // #7516
                        if (cmp_83) { // #2036
                            const int32_t local_t_10 = sh_tid_5 - t0_sh; // #2018
                            const int32_t row_start_32 = M0 + (local_t_10 * 128); // #2019 #2020
                            vm_34_state = Min(128, (M0 + M1) - row_start_32); // #2021 #2022 #2023 #7519
                        } else {
                            const int32_t local_t_11 = (sh_tid_5 - t0_sh) - t1_sh; // #2025 #2026
                            const int32_t add_143 = M0 + M1; // #2027
                            const int32_t row_start_33 = add_143 + (local_t_11 * 128); // #2028 #2029
                            vm_34_state = Min(128, (add_143 + M2) - row_start_33); // #2031 #2032 #2033 #7522
                        }
                        vm_35_state = (int32_t)(vm_34_state); // #7525 #7528
                    }
                    const int32_t vm_35 = (int32_t)(vm_35_state); // #7529
                    const int32_t local_vm = Min(64, Max(vm_35 - sb_sh_row, 0)); // #2040 #2041 #2042
                    const int32_t ws_base = ((gid * M_max) + m_idx_1) * n_sh_stripes; // #2043 #2044 #2045
                    const bool cmp_84 = local_vm > 0; // #2046
                    int32_t gu_beat_0a_v_13_state = 0; // #7530
                    if (cmp_84) { // #2094
                        int32_t gu_beat_0a_v_10_state = gu_beat_0a_v_carry_3; // #7531
                        for (int32_t s_pair_2 = 0; s_pair_2 < n_sh_pairs; s_pair_2 += 1) { // #7534
                            const int32_t gb_carry_2 = (int32_t)(gu_beat_0a_v_10_state); // #7532
                            const int32_t s0_2 = s_pair_2 * 2; // #2047
                            const int32_t s1_2 = s0_2 + 1; // #2048
                            WAIT_CUBE<PIPE_S>(1); // #2049
                            ev_h_valid.wait(); // #2050
                            const Tensor<bfloat16_t, Position::UB> slot_235 = ub_cv_g.get(gb_carry_2); // #2051
                            const Tensor<bfloat16_t, Position::UB> view_151 = ub_cv_g.get(gb_carry_2); // #2052
                            const Tensor<bfloat16_t, Position::UB> slot_236 = ub_cv_g.get(gb_carry_2); // #2053
                            const Tensor<bfloat16_t, Position::UB> view_152 = ub_cv_g.get(gb_carry_2)[8192]; // #2054
                            local_moe_ffn_bf16_detail::vf_swiglu7(
                                view_151.ptr(), view_152.ptr(), sh_h_ub0.ptr(), (int32_t)(local_vm)); // #2055
                            ev_h_ready.set(); // #2056
                            VEC_READY<PIPE_V>(1); // #2057
                            const int32_t gb_4 = gb_carry_2 + 1; // #2058
                            ev_h_ready.wait(); // #2059
                            const GMTensor<bfloat16_t> view_153 =
                                sh_ws[(((ws_base + s0_2) * 16384) + (sb_sh_row * 128))]; // #2060 #2063
                            const int32_t mul_130 = (local_vm * 128) * 2; // #2064 #8046
                            ub_to_gm_pad(view_153, sh_h_ub0, 1, mul_130, 0, 0, 4); // #2065
                            ev_h_valid.set(); // #2066
                            WAIT_CUBE<PIPE_S>(1); // #2067
                            ev_h_valid.wait(); // #2068
                            const Tensor<bfloat16_t, Position::UB> slot_237 = ub_cv_g.get(gb_4); // #2069
                            const Tensor<bfloat16_t, Position::UB> view_154 = ub_cv_g.get(gb_4); // #2070
                            const Tensor<bfloat16_t, Position::UB> slot_238 = ub_cv_g.get(gb_4); // #2071
                            const Tensor<bfloat16_t, Position::UB> view_155 = ub_cv_g.get(gb_4)[8192]; // #2072
                            local_moe_ffn_bf16_detail::vf_swiglu7(
                                view_154.ptr(), view_155.ptr(), sh_h_ub1.ptr(), (int32_t)(local_vm)); // #2073
                            ev_h_ready.set(); // #2074
                            VEC_READY<PIPE_V>(1); // #2075
                            const int32_t gb_5 = gb_4 + 1; // #2076
                            ev_h_ready.wait(); // #2077
                            const GMTensor<bfloat16_t> view_156 =
                                sh_ws[(((ws_base + s1_2) * 16384) + (sb_sh_row * 128))]; // #2078 #2081
                            ub_to_gm_pad(view_156, sh_h_ub1, 1, mul_130, 0, 0, 4); // #2083
                            ev_h_valid.set(); // #2084
                            gu_beat_0a_v_10_state = gb_5; // #7533
                        }
                        gu_beat_0a_v_13_state = (int32_t)(gu_beat_0a_v_10_state); // #7535 #7536
                    } else {
                        int32_t gu_beat_0a_v_12_state = gu_beat_0a_v_carry_3; // #7537
                        for (int32_t _s_sh_1 = 0; _s_sh_1 < n_sh_stripes; _s_sh_1 += 1) { // #7540
                            const int32_t gu_beat_0a_v_carry_4 = (int32_t)(gu_beat_0a_v_12_state); // #7538
                            WAIT_CUBE<PIPE_S>(1); // #2087
                            VEC_READY<PIPE_V>(1); // #2088
                            gu_beat_0a_v_12_state = gu_beat_0a_v_carry_4 + 1; // #2089 #7539
                        }
                        gu_beat_0a_v_13_state = (int32_t)(gu_beat_0a_v_12_state); // #7541 #7542
                    }
                    gu_beat_0a_v_14_state = (int32_t)(gu_beat_0a_v_13_state); // #7543 #7544
                }
                gu_beat_0a_v_15_state = (int32_t)(gu_beat_0a_v_14_state); // #7546 #7547
            }
            gu_beat_0a_v_16_state = (int32_t)(gu_beat_0a_v_15_state); // #7548 #7549
        }
        PipeBarrier<PIPE_ALL>(); // #2102
    }
    simt::launch<local_moe_ffn_bf16_detail::simt_bf16_route_scatter>(256, topk_indices.ptr(), core_base.ptr(),
        expert_counts.ptr(), expert_offsets.ptr(), tile_base_ws.ptr(), tile_sched.ptr(), row_to_sorted_pos.ptr(),
        sorted_token_row.ptr(), route_ub.ptr(), (int32_t)(vid), (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h),
        (int32_t)(Eh_pad), (int32_t)(S_six), (int32_t)(S_pad_six), (int32_t)(r_s_lo), (int32_t)(n_route_elems),
        (int32_t)(VH), (int32_t)(T_cap), (int32_t)(N_cap)); // #2179
    PipeBarrier<PIPE_ALL>(); // #2180
    ALLVEC_READY<PIPE_MTE3>(5); // #2181
    ALLVEC_WAIT<PIPE_S>(5); // #2182
    DataCacheCleanAndInvalid(tile_sched, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE,
        (uint64_t)AscendC::DcciDst::CACHELINE_OUT); // #2183
    VEC_READY<PIPE_MTE3>(6); // #2184
    const int32_t idiv_154 = S / V; // #8450
    const int32_t idiv_155 = S % V; // #8451
    const bool idiv_156 = idiv_155 != 0; // #8452
    const bool idiv_158 = V < 0; // #8454
    const bool idiv_159 = false == idiv_158; // #8455
    const bool idiv_160 = idiv_156 && idiv_159; // #8456
    const int32_t idiv_161 = (idiv_160) ? (1) : (0); // #8457
    const int32_t tokens_per_core = idiv_154 + idiv_161; // #8165
    const int32_t s_lo = Min(vid * tokens_per_core, S); // #2189 #2190
    const int32_t s_hi = Min((vid + 1) * tokens_per_core, S); // #2191 #2192 #2193
    const int32_t my_tokens = Max(0, s_hi - s_lo); // #2194 #2195
    const int32_t total_tiles = meta_out.load(0); // #8167
    const int32_t rem_tiles = Max(0, total_tiles - gid); // #8168 #8169
    const int32_t idiv_162 = rem_tiles / G; // #8458
    const int32_t idiv_163 = rem_tiles % G; // #8459
    const bool idiv_164 = idiv_163 != 0; // #8460
    const bool idiv_165 = rem_tiles < 0; // #8461
    const bool idiv_166 = G < 0; // #8462
    const bool idiv_167 = idiv_165 == idiv_166; // #8463
    const bool idiv_168 = idiv_164 && idiv_167; // #8464
    const int32_t idiv_169 = (idiv_168) ? (1) : (0); // #8465
    const int32_t n_my_tiles = idiv_162 + idiv_169; // #8170
    const bool cmp_85 = n_my_tiles > 0; // #8180
    int32_t gu_ub_slot_6_state = 0; // #8181
    int32_t h_ub_slot_15_state = 0; // #8182
    int32_t u_head_8_state = 0; // #8183
    int32_t u_s_7_state = 0; // #8184
    if (cmp_85) { // #8295
        const int32_t add_152 = n_my_tiles + 2; // #8185
        int32_t g_slot_5_state = 0; // #8186
        int32_t gu_beat_6_state = 0; // #8187
        int32_t gu_ub_slot_5_state = 0; // #8188
        int32_t h_ub_slot_14_state = 0; // #8189
        int32_t head_ready_upto_9_state = 0; // #8190
        int32_t max_marked_head_3_state = 0; // #8191
        int32_t u_head_7_state = 0; // #8192
        int32_t u_s_6_state = s_lo; // #7562
        int32_t win_head_6_state = -1; // #8193
        int32_t win_s0_6_state = 0; // #8194
        for (int32_t step = 0; step < add_152; step += 1) { // #8294
            const int32_t g_slot_carry = (int32_t)(g_slot_5_state); // #8195
            const int32_t gu_beat_carry = (int32_t)(gu_beat_6_state); // #8196
            const int32_t gu_ub_slot_carry = (int32_t)(gu_ub_slot_5_state); // #8197
            const int32_t h_ub_slot_carry = (int32_t)(h_ub_slot_14_state); // #8198
            const int32_t head_ready_upto_carry = (int32_t)(head_ready_upto_9_state); // #8199
            const int32_t max_marked_head_carry = (int32_t)(max_marked_head_3_state); // #8200
            const int32_t u_head_carry = (int32_t)(u_head_7_state); // #8201
            const int32_t u_s_carry = (int32_t)(u_s_6_state); // #7572
            const int32_t win_head_carry = (int32_t)(win_head_6_state); // #8202
            const int32_t win_s0_carry = (int32_t)(win_s0_6_state); // #8203
            const bool cmp_86 = step < n_my_tiles; // #8204
            int32_t g_slot_4_state = 0; // #8205
            if (cmp_86) { // #8221
                const int32_t tid_g = gid + (step * G); // #8206 #8207
                const int32_t m0_g = tile_sched.load((tid_g * 4) + 2); // #8209 #8210 #8211
                const int32_t vm_g = tile_sched.load((tid_g * 4) + 3); // #8213 #8214 #8215
                const int32_t local_vm_g = Min(128, Max(vm_g - sb_row, 0)); // #2223 #2224 #2225
                const int32_t x_row_base_w = ((gid * 2) + (step & 1)) * 256; // #8216 #8217 #8218 #8219
                WAIT_CUBE<PIPE_S>(0); // #2230
                const bool cmp_87 = local_vm_g > 0; // #2231
                int32_t g_slot_3_state = 0; // #8220
                if (cmp_87) { // #2335
                    const GMTensor<int32_t> view_157 = sorted_token_row[(m0_g + sb_row)]; // #2232 #2236
                    gm_to_ub_pad(ub_idx, view_157, 1, local_vm_g * 4, 0, 0); // #8048 #2237
                    ev_idx_ready.set(); // #2238
                    ev_idx_ready.wait(); // #2239
                    ev_work_v2m2.set(); // #2240
                    ev_work_v2m2.wait(); // #2241
                    const int32_t idiv_170 = local_vm_g / 32; // #8466
                    const int32_t idiv_171 = local_vm_g % 32; // #8467
                    const bool idiv_172 = idiv_171 != 0; // #8468
                    const bool idiv_173 = local_vm_g < 0; // #8469
                    const bool idiv_175 = idiv_173 == false; // #8471
                    const bool idiv_176 = idiv_172 && idiv_175; // #8472
                    const int32_t idiv_177 = (idiv_176) ? (1) : (0); // #8473
                    const int32_t n_rc_g = idiv_170 + idiv_177; // #2242
                    int32_t g_slot_2_state = g_slot_carry; // #7577
                    for (int32_t r_c = 0; r_c < n_rc_g; r_c += 1) { // #7582
                        const int32_t g_slot_carry_1 = (int32_t)(g_slot_2_state); // #7578
                        const int32_t rc_lo = r_c * 32; // #2243
                        const int32_t rc_n = Min(32, local_vm_g - rc_lo); // #2244 #2245
                        const int32_t idiv_178 = rc_n / 4; // #8474
                        const int32_t idiv_179 = rc_n % 4; // #8475
                        const bool idiv_180 = idiv_179 != 0; // #8476
                        const bool idiv_181 = rc_n < 0; // #8477
                        const bool idiv_183 = idiv_181 != false; // #8479
                        const bool idiv_184 = idiv_180 && idiv_183; // #8480
                        const int32_t idiv_185 = (idiv_184) ? (1) : (0); // #8481
                        const int32_t n_q = idiv_178 - idiv_185; // #2246
                        const Tensor<bfloat16_t, Position::UB> slot_239 = ub_work.get(g_slot_carry_1); // #2247
                        const Tensor<bfloat16_t, Position::UB> g_win = ub_work.get(g_slot_carry_1); // #2248
                        ev_g_valid.wait(); // #2249
                        for (int32_t q_i = 0; q_i < n_q; q_i += 1) { // #7579
                            const int32_t r0 = q_i * 4; // #2250
                            const int32_t t0 = ub_idx.load(rc_lo + r0); // #2251 #2253
                            const int32_t t1 = ub_idx.load((rc_lo + r0) + 1); // #2254 #2255 #2257
                            const int32_t t2 = ub_idx.load((rc_lo + r0) + 2); // #2258 #2259 #2261
                            const int32_t t3 = ub_idx.load((rc_lo + r0) + 3); // #2262 #2263 #2265
                            const Tensor<bfloat16_t, Position::UB> view_158 =
                                ub_work.get(g_slot_carry_1)[(r0 * 256)]; // #2268
                            const GMTensor<bfloat16_t> view_159 = x_flat[(t0 * 256)]; // #2271
                            gm_to_ub_pad(view_158, view_159, 1, 512, 0, 0); // #2272
                            const Tensor<bfloat16_t, Position::UB> view_160 =
                                ub_work.get(g_slot_carry_1)[((r0 + 1) * 256)]; // #2266 #2276
                            const GMTensor<bfloat16_t> view_161 = x_flat[(t1 * 256)]; // #2279
                            gm_to_ub_pad(view_160, view_161, 1, 512, 0, 0); // #2280
                            const Tensor<bfloat16_t, Position::UB> view_162 =
                                ub_work.get(g_slot_carry_1)[((r0 + 2) * 256)]; // #2274 #2284
                            const GMTensor<bfloat16_t> view_163 = x_flat[(t2 * 256)]; // #2287
                            gm_to_ub_pad(view_162, view_163, 1, 512, 0, 0); // #2288
                            const Tensor<bfloat16_t, Position::UB> view_164 =
                                ub_work.get(g_slot_carry_1)[((r0 + 3) * 256)]; // #2282 #2292
                            const GMTensor<bfloat16_t> view_165 = x_flat[(t3 * 256)]; // #2295
                            gm_to_ub_pad(view_164, view_165, 1, 512, 0, 0); // #2296
                        }
                        const int32_t q_base = n_q * 4; // #2299
                        const int32_t rem_r = rc_n & 3; // #2300
                        for (int32_t r_rem = 0; r_rem < rem_r; r_rem += 1) { // #7580
                            const int32_t r_i = q_base + r_rem; // #2301
                            const int32_t tok_row = ub_idx.load(rc_lo + r_i); // #2302 #2304
                            const Tensor<bfloat16_t, Position::UB> view_166 =
                                ub_work.get(g_slot_carry_1)[(r_i * 256)]; // #2307
                            const GMTensor<bfloat16_t> view_167 = x_flat[(tok_row * 256)]; // #2310
                            gm_to_ub_pad(view_166, view_167, 1, 512, 0, 0); // #2311
                        }
                        ev_g_ready.set(); // #2314
                        ev_g_ready.wait(); // #2315
                        const GMTensor<bfloat16_t> view_168 =
                            x_ws[(((x_row_base_w + sb_row) + rc_lo) * 256)]; // #2316 #2317 #2322
                        ub_to_gm_pad(view_168, g_win, 1, (rc_n * 256) * 2, 0, 0); // #2323 #8049 #2324
                        ev_g_valid.set(); // #2325
                        g_slot_2_state = g_slot_carry_1 + 1; // #2326 #7581
                    }
                    const int32_t g_slot_2 = (int32_t)(g_slot_2_state); // #7583
                    ev_work_m32m2.set(); // #2329
                    ev_work_m32m2.wait(); // #2330
                    ev_idx_s2m2.set(); // #2331
                    ev_idx_s2m2.wait(); // #2332
                    g_slot_3_state = g_slot_2; // #7584
                } else {
                    g_slot_3_state = g_slot_carry; // #7585
                }
                const int32_t g_slot_3 = (int32_t)(g_slot_3_state); // #7586
                VEC_READY<PIPE_MTE3>(0); // #2336
                g_slot_4_state = g_slot_3; // #7587
            } else {
                g_slot_4_state = g_slot_carry; // #7588
            }
            const int32_t g_slot_4 = (int32_t)(g_slot_4_state); // #7589
            const bool cmp_88 = step >= 3; // #8222
            int32_t max_marked_head_2_state = 0; // #8223
            if (cmp_88) { // #8235
                const int32_t tid_prev = gid + (((step - 1) - 2) * G); // #8224 #8225 #8226 #8227
                const int32_t h_prev = tile_sched.load((tid_prev * 4) + 1); // #8229 #8230 #8231
                const int32_t max_marked_head_1 = Max(max_marked_head_carry, h_prev); // #8232
                WAIT_CUBE<PIPE_S>(3); // #2351
                if (sb == 0) { // #2352 #2360
                    SetAtomicOpAdd(); // #2353
                    const GMTensor<float> view_169 = head_done[(h_prev * 16)]; // #2356
                    const Tensor<float, Position::UB> view_170 = ones_f32_ub; // #2357
                    SetAtomicType<float>(); // #2358
                    ub_to_gm_pad(view_169, view_170, 1, 4, 0, 0); // #2358
                    SetAtomicNone(); // #2359
                }
                max_marked_head_2_state = max_marked_head_1; // #8233
            } else {
                max_marked_head_2_state = max_marked_head_carry; // #8234
            }
            const int32_t max_marked_head_2 = (int32_t)(max_marked_head_2_state); // #8236
            const bool cmp_90 = my_tokens > 0; // #2364
            int32_t gu_ub_slot_4_state = 0; // #8237
            int32_t h_ub_slot_4_state = 0; // #8238
            int32_t head_ready_upto_8_state = 0; // #8239
            int32_t u_head_6_state = 0; // #8240
            int32_t u_s_5_state = 0; // #8241
            int32_t win_head_5_state = 0; // #8242
            int32_t win_s0_5_state = 0; // #8243
            if (cmp_90) { // #2996
                const bool cmp_91 = u_head_carry < H; // #2365
                int32_t gu_ub_slot_3_state = 0; // #7601
                int32_t h_ub_slot_3_state = 0; // #7602
                int32_t head_ready_upto_7_state = 0; // #7603
                int32_t u_head_5_state = 0; // #7604
                int32_t u_s_4_state = 0; // #7605
                int32_t win_head_4_state = 0; // #7606
                int32_t win_s0_4_state = 0; // #7607
                if (cmp_91) { // #2993
                    const bool cmp_92 = u_head_carry >= head_ready_upto_carry; // #2366
                    int32_t head_ready_upto_6_state = 0; // #7608
                    if (cmp_92) { // #2397
                        const int32_t expected_h_tiles = meta_out.load(3 + u_head_carry); // #2367 #2369
                        const bool cmp_93 = expected_h_tiles == 0; // #2370
                        int32_t head_ready_upto_5_state = 0; // #7609
                        if (cmp_93) { // #2394
                            head_ready_upto_5_state = u_head_carry + 1; // #2371 #7610
                        } else {
                            const bool cmp_94 = max_marked_head_2 > u_head_carry; // #2372
                            int32_t head_ready_upto_4_state = 0; // #7611
                            if (cmp_94) { // #2391
                                const GMTensor<float> view_171 = head_done[(u_head_carry * 16)]; // #2375
                                gm_to_ub_pad(poll_f32_ub, view_171, 1, 32, 0, 0); // #2376
                                ev_idx_ready.set(); // #2377
                                ev_idx_ready.wait(); // #2378
                                const float done_h_tiles = poll_f32_ub.load(0); // #2380
                                ev_idx_s2m2.set(); // #2381
                                ev_idx_s2m2.wait(); // #2382
                                const bool cmp_95 = done_h_tiles == (float)(expected_h_tiles); // #2383 #2384
                                int32_t head_ready_upto_3_state = 0; // #7612
                                if (cmp_95) { // #2388
                                    head_ready_upto_3_state = u_head_carry + 1; // #2385 #7613
                                } else {
                                    head_ready_upto_3_state = head_ready_upto_carry; // #7614
                                }
                                head_ready_upto_4_state = (int32_t)(head_ready_upto_3_state); // #7615 #7616
                            } else {
                                head_ready_upto_4_state = head_ready_upto_carry; // #7617
                            }
                            head_ready_upto_5_state = (int32_t)(head_ready_upto_4_state); // #7618 #7619
                        }
                        head_ready_upto_6_state = (int32_t)(head_ready_upto_5_state); // #7620 #7621
                    } else {
                        head_ready_upto_6_state = head_ready_upto_carry; // #7622
                    }
                    const int32_t head_ready_upto_6 = (int32_t)(head_ready_upto_6_state); // #7623
                    int32_t gu_ub_slot_2_state = gu_ub_slot_carry; // #7624
                    int32_t h_ub_slot_2_state = h_ub_slot_carry; // #7625
                    int32_t u_head_4_state = u_head_carry; // #7626
                    int32_t u_s_3_state = u_s_carry; // #7627
                    int32_t win_head_3_state = win_head_carry; // #7628
                    int32_t win_s0_3_state = win_s0_carry; // #7629
                    for (int32_t _q = 0; _q < 2; _q += 1) { // #7697
                        const int32_t gu_ub_slot_carry_1 = (int32_t)(gu_ub_slot_2_state); // #7630
                        const int32_t h_ub_slot_carry_1 = (int32_t)(h_ub_slot_2_state); // #7631
                        const int32_t u_head_carry_1 = (int32_t)(u_head_4_state); // #7632
                        const int32_t u_s_carry_1 = (int32_t)(u_s_3_state); // #7633
                        const int32_t win_head_carry_1 = (int32_t)(win_head_3_state); // #7634
                        const int32_t win_s0_carry_1 = (int32_t)(win_s0_3_state); // #7635
                        const bool cmp_96 = u_head_carry_1 < head_ready_upto_6; // #2398
                        int32_t gu_ub_slot_1_state = 0; // #7636
                        int32_t h_ub_slot_1_state = 0; // #7637
                        int32_t u_head_3_state = 0; // #7638
                        int32_t u_s_2_state = 0; // #7639
                        int32_t win_head_2_state = 0; // #7640
                        int32_t win_s0_2_state = 0; // #7641
                        if (cmp_96) { // #2988
                            const bool cmp_97 = win_head_carry_1 != u_head_carry_1; // #2399
                            bool choice_state = false; // #7642
                            if (cmp_97) { // #2404
                                choice_state = true; // #7643
                            } else {
                                choice_state = u_s_carry_1 >= (win_s0_carry_1 + 128); // #2400 #2401 #7644
                            }
                            const bool choice = (bool)(choice_state); // #7645
                            int32_t win_head_1_state = 0; // #7646
                            int32_t win_s0_1_state = 0; // #7647
                            if (choice) { // #2430
                                if (win_head_carry_1 >= 0) { // #2405 #2410
                                    ev_idx_s2m2.set(); // #2406
                                    ev_idx_s2m2.wait(); // #2407
                                    ev_work_v2m2.set(); // #2408
                                    ev_work_v2m2.wait(); // #2409
                                }
                                const int32_t b_tok = Min(128, s_hi - u_s_carry_1); // #2411 #2412
                                const int32_t b_meta = b_tok * 6; // #2413
                                const int32_t mul_52 = u_s_carry_1 * 6; // #2414
                                const int32_t add_190 = mul_52 + b_meta; // #2416
                                const GMTensor<int32_t> view_172 =
                                    row_to_sorted_pos[((u_head_carry_1 * S_pad_six) + mul_52)]; // #2418 #2417
                                const int32_t mul_134 = b_meta * 4; // #8050
                                gm_to_ub_pad(r2s_win_ub, view_172, 1, mul_134, 0, 0); // #2419
                                const GMTensor<float> view_173 =
                                    topk_probs[((u_head_carry_1 * S_six) + mul_52)]; // #2424 #2423
                                gm_to_ub_pad(prob_win_ub, view_173, 1, mul_134, 0, 0); // #2425
                                ev_idx_ready.set(); // #2426
                                ev_idx_ready.wait(); // #2427
                                win_head_1_state = u_head_carry_1; // #7648
                                win_s0_1_state = u_s_carry_1; // #7649
                            } else {
                                win_head_1_state = win_head_carry_1; // #7650
                                win_s0_1_state = win_s0_carry_1; // #7651
                            }
                            const int32_t win_head_1 = (int32_t)(win_head_1_state); // #7652
                            const int32_t win_s0_1 = (int32_t)(win_s0_1_state); // #7653
                            const int32_t chunk = Min(8, s_hi - u_s_carry_1); // #2431 #2432
                            const int32_t sub_176 = u_s_carry_1 - win_s0_1; // #2433
                            const int32_t idiv_186 = sub_176 / 8; // #8482
                            const int32_t idiv_187 = sub_176 % 8; // #8483
                            const bool idiv_188 = idiv_187 != 0; // #8484
                            const bool idiv_189 = sub_176 < 0; // #8485
                            const bool idiv_191 = idiv_189 != false; // #8487
                            const bool idiv_192 = idiv_188 && idiv_191; // #8488
                            const int32_t idiv_193 = (idiv_192) ? (1) : (0); // #8489
                            const int32_t div = idiv_186 - idiv_193; // #2434
                            const int32_t c_win = div & 15; // #2435
                            const int32_t m_base = sub_176 * 6; // #2437
                            const int32_t h_col_off = u_head_carry_1 * 256; // #2438
                            const Tensor<float, Position::UB> view_174 = prob_win_ub[(c_win * 48)]; // #2439
                            const bool cmp_100 = chunk == 8; // #2440
                            int32_t gu_s_2_state = 0; // #7654
                            int32_t h_s_2_state = 0; // #7655
                            if (cmp_100) { // #2979
                                const Tensor<bfloat16_t, Position::UB> slot_240 =
                                    ub_work.get(gu_ub_slot_carry_1); // #2441
                                ev_gu_valid.wait(); // #2442
                                const Tensor<bfloat16_t, Position::UB> y_in0 = ub_work.get(gu_ub_slot_carry_1); // #2443
                                for (int32_t k_lo = 0; k_lo < 3; k_lo += 1) { // #7656
                                    const int32_t r_off = k_lo * 8; // #2444
                                    const int32_t pos0 = r2s_win_ub.load(m_base + k_lo); // #2446 #2448
                                    const int32_t pos1 = r2s_win_ub.load((m_base + 6) + k_lo); // #2449 #2450 #2452
                                    const int32_t pos2 = r2s_win_ub.load((m_base + 12) + k_lo); // #2453 #2454 #2456
                                    const int32_t pos3 = r2s_win_ub.load((m_base + 18) + k_lo); // #2457 #2458 #2460
                                    const int32_t pos4 = r2s_win_ub.load((m_base + 24) + k_lo); // #2461 #2462 #2464
                                    const int32_t pos5 = r2s_win_ub.load((m_base + 30) + k_lo); // #2465 #2466 #2468
                                    const int32_t pos6 = r2s_win_ub.load((m_base + 36) + k_lo); // #2469 #2470 #2472
                                    const int32_t pos7 = r2s_win_ub.load((m_base + 42) + k_lo); // #2473 #2474 #2476
                                    const Tensor<bfloat16_t, Position::UB> view_175 =
                                        ub_work.get(gu_ub_slot_carry_1)[(r_off * 256)]; // #2480
                                    const GMTensor<bfloat16_t> view_176 = sorted_output[(pos0 * 256)]; // #2483
                                    gm_to_ub_pad(view_175, view_176, 1, 512, 0, 0, false, 0, 4); // #2484
                                    const Tensor<bfloat16_t, Position::UB> view_177 =
                                        ub_work.get(gu_ub_slot_carry_1)[((r_off + 1) * 256)]; // #2478 #2488
                                    const GMTensor<bfloat16_t> view_178 = sorted_output[(pos1 * 256)]; // #2491
                                    gm_to_ub_pad(view_177, view_178, 1, 512, 0, 0, false, 0, 4); // #2492
                                    const Tensor<bfloat16_t, Position::UB> view_179 =
                                        ub_work.get(gu_ub_slot_carry_1)[((r_off + 2) * 256)]; // #2486 #2496
                                    const GMTensor<bfloat16_t> view_180 = sorted_output[(pos2 * 256)]; // #2499
                                    gm_to_ub_pad(view_179, view_180, 1, 512, 0, 0, false, 0, 4); // #2500
                                    const Tensor<bfloat16_t, Position::UB> view_181 =
                                        ub_work.get(gu_ub_slot_carry_1)[((r_off + 3) * 256)]; // #2494 #2504
                                    const GMTensor<bfloat16_t> view_182 = sorted_output[(pos3 * 256)]; // #2507
                                    gm_to_ub_pad(view_181, view_182, 1, 512, 0, 0, false, 0, 4); // #2508
                                    const Tensor<bfloat16_t, Position::UB> view_183 =
                                        ub_work.get(gu_ub_slot_carry_1)[((r_off + 4) * 256)]; // #2502 #2512
                                    const GMTensor<bfloat16_t> view_184 = sorted_output[(pos4 * 256)]; // #2515
                                    gm_to_ub_pad(view_183, view_184, 1, 512, 0, 0, false, 0, 4); // #2516
                                    const Tensor<bfloat16_t, Position::UB> view_185 =
                                        ub_work.get(gu_ub_slot_carry_1)[((r_off + 5) * 256)]; // #2510 #2520
                                    const GMTensor<bfloat16_t> view_186 = sorted_output[(pos5 * 256)]; // #2523
                                    gm_to_ub_pad(view_185, view_186, 1, 512, 0, 0, false, 0, 4); // #2524
                                    const Tensor<bfloat16_t, Position::UB> view_187 =
                                        ub_work.get(gu_ub_slot_carry_1)[((r_off + 6) * 256)]; // #2518 #2528
                                    const GMTensor<bfloat16_t> view_188 = sorted_output[(pos6 * 256)]; // #2531
                                    gm_to_ub_pad(view_187, view_188, 1, 512, 0, 0, false, 0, 4); // #2532
                                    const Tensor<bfloat16_t, Position::UB> view_189 =
                                        ub_work.get(gu_ub_slot_carry_1)[((r_off + 7) * 256)]; // #2526 #2536
                                    const GMTensor<bfloat16_t> view_190 = sorted_output[(pos7 * 256)]; // #2539
                                    gm_to_ub_pad(view_189, view_190, 1, 512, 0, 0, false, 0, 4); // #2540
                                }
                                const Tensor<bfloat16_t, Position::UB> y_in1 =
                                    ub_work.get(gu_ub_slot_carry_1)[6144]; // #2543
                                for (int32_t k_hi_idx = 0; k_hi_idx < 3; k_hi_idx += 1) { // #7657
                                    const int32_t k_hi = k_hi_idx + 3; // #2544
                                    const int32_t r_off_1 = k_hi_idx * 8; // #2545
                                    const int32_t pos0_1 = r2s_win_ub.load(m_base + k_hi); // #2547 #2549
                                    const int32_t pos1_1 = r2s_win_ub.load((m_base + 6) + k_hi); // #2550 #2551 #2553
                                    const int32_t pos2_1 = r2s_win_ub.load((m_base + 12) + k_hi); // #2554 #2555 #2557
                                    const int32_t pos3_1 = r2s_win_ub.load((m_base + 18) + k_hi); // #2558 #2559 #2561
                                    const int32_t pos4_1 = r2s_win_ub.load((m_base + 24) + k_hi); // #2562 #2563 #2565
                                    const int32_t pos5_1 = r2s_win_ub.load((m_base + 30) + k_hi); // #2566 #2567 #2569
                                    const int32_t pos6_1 = r2s_win_ub.load((m_base + 36) + k_hi); // #2570 #2571 #2573
                                    const int32_t pos7_1 = r2s_win_ub.load((m_base + 42) + k_hi); // #2574 #2575 #2577
                                    const Tensor<bfloat16_t, Position::UB> view_191 =
                                        ub_work.get(gu_ub_slot_carry_1)[((24 + r_off_1) * 256)]; // #2581
                                    const GMTensor<bfloat16_t> view_192 = sorted_output[(pos0_1 * 256)]; // #2584
                                    gm_to_ub_pad(view_191, view_192, 1, 512, 0, 0, false, 0, 4); // #2585
                                    const Tensor<bfloat16_t, Position::UB> view_193 =
                                        ub_work.get(gu_ub_slot_carry_1)[((24 + (r_off_1 + 1)) * 256)]; // #2579 #2589
                                    const GMTensor<bfloat16_t> view_194 = sorted_output[(pos1_1 * 256)]; // #2592
                                    gm_to_ub_pad(view_193, view_194, 1, 512, 0, 0, false, 0, 4); // #2593
                                    const Tensor<bfloat16_t, Position::UB> view_195 =
                                        ub_work.get(gu_ub_slot_carry_1)[((24 + (r_off_1 + 2)) * 256)]; // #2587 #2597
                                    const GMTensor<bfloat16_t> view_196 = sorted_output[(pos2_1 * 256)]; // #2600
                                    gm_to_ub_pad(view_195, view_196, 1, 512, 0, 0, false, 0, 4); // #2601
                                    const Tensor<bfloat16_t, Position::UB> view_197 =
                                        ub_work.get(gu_ub_slot_carry_1)[((24 + (r_off_1 + 3)) * 256)]; // #2595 #2605
                                    const GMTensor<bfloat16_t> view_198 = sorted_output[(pos3_1 * 256)]; // #2608
                                    gm_to_ub_pad(view_197, view_198, 1, 512, 0, 0, false, 0, 4); // #2609
                                    const Tensor<bfloat16_t, Position::UB> view_199 =
                                        ub_work.get(gu_ub_slot_carry_1)[((24 + (r_off_1 + 4)) * 256)]; // #2603 #2613
                                    const GMTensor<bfloat16_t> view_200 = sorted_output[(pos4_1 * 256)]; // #2616
                                    gm_to_ub_pad(view_199, view_200, 1, 512, 0, 0, false, 0, 4); // #2617
                                    const Tensor<bfloat16_t, Position::UB> view_201 =
                                        ub_work.get(gu_ub_slot_carry_1)[((24 + (r_off_1 + 5)) * 256)]; // #2611 #2621
                                    const GMTensor<bfloat16_t> view_202 = sorted_output[(pos5_1 * 256)]; // #2624
                                    gm_to_ub_pad(view_201, view_202, 1, 512, 0, 0, false, 0, 4); // #2625
                                    const Tensor<bfloat16_t, Position::UB> view_203 =
                                        ub_work.get(gu_ub_slot_carry_1)[((24 + (r_off_1 + 6)) * 256)]; // #2619 #2629
                                    const GMTensor<bfloat16_t> view_204 = sorted_output[(pos6_1 * 256)]; // #2632
                                    gm_to_ub_pad(view_203, view_204, 1, 512, 0, 0, false, 0, 4); // #2633
                                    const Tensor<bfloat16_t, Position::UB> view_205 =
                                        ub_work.get(gu_ub_slot_carry_1)[((24 + (r_off_1 + 7)) * 256)]; // #2627 #2637
                                    const GMTensor<bfloat16_t> view_206 = sorted_output[(pos7_1 * 256)]; // #2640
                                    gm_to_ub_pad(view_205, view_206, 1, 512, 0, 0, false, 0, 4); // #2641
                                }
                                ev_gu_ready.set(); // #2644
                                const Tensor<bfloat16_t, Position::UB> slot_241 =
                                    ub_work.get(gu_ub_slot_carry_1); // #2645
                                const Tensor<bfloat16_t, Position::UB> y_in0_1 =
                                    ub_work.get(gu_ub_slot_carry_1); // #2646
                                const Tensor<bfloat16_t, Position::UB> y_in1_1 =
                                    ub_work.get(gu_ub_slot_carry_1)[6144]; // #2647
                                const Tensor<bfloat16_t, Position::UB> slot_242 =
                                    ub_h_bf16.get(h_ub_slot_carry_1); // #2648
                                const Tensor<bfloat16_t, Position::UB> out_slot =
                                    ub_h_bf16.get(h_ub_slot_carry_1); // #2649
                                ev_gu_ready.wait(); // #2650
                                ev_h_valid.wait(); // #2651
                                local_moe_ffn_bf16_detail::vf_unpermute_8x6_batch(
                                    y_in0_1.ptr(), y_in1_1.ptr(), view_174.ptr(), out_slot.ptr()); // #2755
                                ev_gu_valid.set(); // #2756
                                ev_h_ready.set(); // #2757
                                ev_h_ready.wait(); // #2758
                                const GMTensor<bfloat16_t> view_207 =
                                    out_routed[((u_s_carry_1 * H_dhead) + h_col_off)]; // #2763
                                const int32_t sub_212 = H + -1; // #2764
                                ub_to_gm_pad(
                                    view_207, out_slot, 8, 512, 0, (sub_212 * 256) * 2, 4); // #2765 #8052 #2766
                                ev_h_valid.set(); // #2767
                                const int32_t h_s = h_ub_slot_carry_1 + 1; // #2768
                                gu_s_2_state = gu_ub_slot_carry_1 + 1; // #2769 #7658
                                h_s_2_state = h_s; // #7659
                            } else {
                                const Tensor<bfloat16_t, Position::UB> slot_243 =
                                    ub_work.get(gu_ub_slot_carry_1); // #2770
                                const Tensor<bfloat16_t, Position::UB> slot_244 =
                                    ub_h_bf16.get(h_ub_slot_carry_1); // #2771
                                const Tensor<bfloat16_t, Position::UB> out_slot_1 =
                                    ub_h_bf16.get(h_ub_slot_carry_1); // #2772
                                ev_gu_valid.wait(); // #2773
                                for (int32_t t_i = 0; t_i < chunk; t_i += 1) { // #7660
                                    const int32_t mul_57 = t_i * 6; // #2774
                                    const int32_t mb = m_base + mul_57; // #2775
                                    const int32_t pos0_2 = r2s_win_ub.load(mb); // #2778
                                    const int32_t pos1_2 = r2s_win_ub.load(mb + 1); // #2779 #2781
                                    const int32_t pos2_2 = r2s_win_ub.load(mb + 2); // #2782 #2784
                                    const int32_t pos3_2 = r2s_win_ub.load(mb + 3); // #2785 #2787
                                    const int32_t pos4_2 = r2s_win_ub.load(mb + 4); // #2788 #2790
                                    const int32_t pos5_2 = r2s_win_ub.load(mb + 5); // #2791 #2793
                                    const Tensor<bfloat16_t, Position::UB> view_208 =
                                        ub_work.get(gu_ub_slot_carry_1)[(mul_57 * 256)]; // #2797
                                    const GMTensor<bfloat16_t> view_209 = sorted_output[(pos0_2 * 256)]; // #2800
                                    gm_to_ub_pad(view_208, view_209, 1, 512, 0, 0, false, 0, 4); // #2801
                                    const Tensor<bfloat16_t, Position::UB> view_210 =
                                        ub_work.get(gu_ub_slot_carry_1)[((mul_57 + 1) * 256)]; // #2795 #2805
                                    const GMTensor<bfloat16_t> view_211 = sorted_output[(pos1_2 * 256)]; // #2808
                                    gm_to_ub_pad(view_210, view_211, 1, 512, 0, 0, false, 0, 4); // #2809
                                    const Tensor<bfloat16_t, Position::UB> view_212 =
                                        ub_work.get(gu_ub_slot_carry_1)[((mul_57 + 2) * 256)]; // #2803 #2813
                                    const GMTensor<bfloat16_t> view_213 = sorted_output[(pos2_2 * 256)]; // #2816
                                    gm_to_ub_pad(view_212, view_213, 1, 512, 0, 0, false, 0, 4); // #2817
                                    const Tensor<bfloat16_t, Position::UB> view_214 =
                                        ub_work.get(gu_ub_slot_carry_1)[((mul_57 + 3) * 256)]; // #2811 #2821
                                    const GMTensor<bfloat16_t> view_215 = sorted_output[(pos3_2 * 256)]; // #2824
                                    gm_to_ub_pad(view_214, view_215, 1, 512, 0, 0, false, 0, 4); // #2825
                                    const Tensor<bfloat16_t, Position::UB> view_216 =
                                        ub_work.get(gu_ub_slot_carry_1)[((mul_57 + 4) * 256)]; // #2819 #2829
                                    const GMTensor<bfloat16_t> view_217 = sorted_output[(pos4_2 * 256)]; // #2832
                                    gm_to_ub_pad(view_216, view_217, 1, 512, 0, 0, false, 0, 4); // #2833
                                    const Tensor<bfloat16_t, Position::UB> view_218 =
                                        ub_work.get(gu_ub_slot_carry_1)[((mul_57 + 5) * 256)]; // #2827 #2837
                                    const GMTensor<bfloat16_t> view_219 = sorted_output[(pos5_2 * 256)]; // #2840
                                    gm_to_ub_pad(view_218, view_219, 1, 512, 0, 0, false, 0, 4); // #2841
                                }
                                ev_gu_ready.set(); // #2844
                                ev_gu_ready.wait(); // #2845
                                ev_h_valid.wait(); // #2846
                                local_moe_ffn_bf16_detail::vf_unpermute_tail_batch(
                                    slot_243.ptr(), view_174.ptr(), out_slot_1.ptr(), (int32_t)(chunk)); // #2962
                                ev_gu_valid.set(); // #2963
                                ev_h_ready.set(); // #2964
                                ev_h_ready.wait(); // #2965
                                const GMTensor<bfloat16_t> view_220 =
                                    out_routed[((u_s_carry_1 * H_dhead) + h_col_off)]; // #2970
                                const int32_t sub_227 = H + -1; // #2971
                                ub_to_gm_pad(
                                    view_220, out_slot_1, chunk, 512, 0, (sub_227 * 256) * 2, 4); // #2972 #8053 #2973
                                ev_h_valid.set(); // #2974
                                const int32_t h_s_1 = h_ub_slot_carry_1 + 1; // #2975
                                gu_s_2_state = gu_ub_slot_carry_1 + 1; // #2976 #7661
                                h_s_2_state = h_s_1; // #7662
                            }
                            const int32_t gu_s_2 = (int32_t)(gu_s_2_state); // #7663
                            const int32_t h_s_2 = (int32_t)(h_s_2_state); // #7664
                            const int32_t u_s = u_s_carry_1 + chunk; // #2980
                            const bool cmp_101 = u_s >= s_hi; // #2981
                            int32_t u_head_2_state = 0; // #7665
                            int32_t u_s_1_state = 0; // #7666
                            if (cmp_101) { // #2985
                                u_head_2_state = u_head_carry_1 + 1; // #2982 #7667
                                u_s_1_state = s_lo; // #7668
                            } else {
                                u_head_2_state = u_head_carry_1; // #7669
                                u_s_1_state = u_s; // #7670
                            }
                            const int32_t u_head_2 = (int32_t)(u_head_2_state); // #7671
                            const int32_t u_s_1 = (int32_t)(u_s_1_state); // #7672
                            gu_ub_slot_1_state = gu_s_2; // #7673
                            h_ub_slot_1_state = h_s_2; // #7674
                            u_head_3_state = u_head_2; // #7675
                            u_s_2_state = u_s_1; // #7676
                            win_head_2_state = win_head_1; // #7677
                            win_s0_2_state = win_s0_1; // #7678
                        } else {
                            gu_ub_slot_1_state = gu_ub_slot_carry_1; // #7679
                            h_ub_slot_1_state = h_ub_slot_carry_1; // #7680
                            u_head_3_state = u_head_carry_1; // #7681
                            u_s_2_state = u_s_carry_1; // #7682
                            win_head_2_state = win_head_carry_1; // #7683
                            win_s0_2_state = win_s0_carry_1; // #7684
                        }
                        const int32_t gu_ub_slot_1 = (int32_t)(gu_ub_slot_1_state); // #7685
                        const int32_t h_ub_slot_1 = (int32_t)(h_ub_slot_1_state); // #7686
                        const int32_t u_head_3 = (int32_t)(u_head_3_state); // #7687
                        const int32_t u_s_2 = (int32_t)(u_s_2_state); // #7688
                        const int32_t win_head_2 = (int32_t)(win_head_2_state); // #7689
                        const int32_t win_s0_2 = (int32_t)(win_s0_2_state); // #7690
                        gu_ub_slot_2_state = gu_ub_slot_1; // #7691
                        h_ub_slot_2_state = h_ub_slot_1; // #7692
                        u_head_4_state = u_head_3; // #7693
                        u_s_3_state = u_s_2; // #7694
                        win_head_3_state = win_head_2; // #7695
                        win_s0_3_state = win_s0_2; // #7696
                    }
                    const int32_t gu_ub_slot_2 = (int32_t)(gu_ub_slot_2_state); // #7698
                    const int32_t h_ub_slot_2 = (int32_t)(h_ub_slot_2_state); // #7699
                    const int32_t u_head_4 = (int32_t)(u_head_4_state); // #7700
                    const int32_t u_s_3 = (int32_t)(u_s_3_state); // #7701
                    const int32_t win_head_3 = (int32_t)(win_head_3_state); // #7702
                    const int32_t win_s0_3 = (int32_t)(win_s0_3_state); // #7703
                    gu_ub_slot_3_state = gu_ub_slot_2; // #7704
                    h_ub_slot_3_state = h_ub_slot_2; // #7705
                    head_ready_upto_7_state = head_ready_upto_6; // #7706
                    u_head_5_state = u_head_4; // #7707
                    u_s_4_state = u_s_3; // #7708
                    win_head_4_state = win_head_3; // #7709
                    win_s0_4_state = win_s0_3; // #7710
                } else {
                    gu_ub_slot_3_state = gu_ub_slot_carry; // #7711
                    h_ub_slot_3_state = h_ub_slot_carry; // #7712
                    head_ready_upto_7_state = head_ready_upto_carry; // #7713
                    u_head_5_state = u_head_carry; // #7714
                    u_s_4_state = u_s_carry; // #7715
                    win_head_4_state = win_head_carry; // #7716
                    win_s0_4_state = win_s0_carry; // #7717
                }
                const int32_t gu_ub_slot_3 = (int32_t)(gu_ub_slot_3_state); // #7718
                const int32_t h_ub_slot_3 = (int32_t)(h_ub_slot_3_state); // #7719
                const int32_t head_ready_upto_7 = (int32_t)(head_ready_upto_7_state); // #7720
                const int32_t u_head_5 = (int32_t)(u_head_5_state); // #7721
                const int32_t u_s_4 = (int32_t)(u_s_4_state); // #7722
                const int32_t win_head_4 = (int32_t)(win_head_4_state); // #7723
                const int32_t win_s0_4 = (int32_t)(win_s0_4_state); // #7724
                gu_ub_slot_4_state = gu_ub_slot_3; // #7725
                h_ub_slot_4_state = h_ub_slot_3; // #7726
                head_ready_upto_8_state = head_ready_upto_7; // #7727
                u_head_6_state = u_head_5; // #7728
                u_s_5_state = u_s_4; // #7729
                win_head_5_state = win_head_4; // #7730
                win_s0_5_state = win_s0_4; // #7731
            } else {
                gu_ub_slot_4_state = gu_ub_slot_carry; // #7732
                h_ub_slot_4_state = h_ub_slot_carry; // #7733
                head_ready_upto_8_state = head_ready_upto_carry; // #7734
                u_head_6_state = u_head_carry; // #7735
                u_s_5_state = u_s_carry; // #7736
                win_head_5_state = win_head_carry; // #7737
                win_s0_5_state = win_s0_carry; // #7738
            }
            const int32_t gu_ub_slot_4 = (int32_t)(gu_ub_slot_4_state); // #7739
            const int32_t h_ub_slot_4 = (int32_t)(h_ub_slot_4_state); // #7740
            const int32_t head_ready_upto_8 = (int32_t)(head_ready_upto_8_state); // #7741
            const int32_t u_head_6 = (int32_t)(u_head_6_state); // #7742
            const int32_t u_s_5 = (int32_t)(u_s_5_state); // #7743
            const int32_t win_head_5 = (int32_t)(win_head_5_state); // #7744
            const int32_t win_s0_5 = (int32_t)(win_s0_5_state); // #7745
            const bool cmp_102 = step >= 1; // #8244
            int32_t gu_beat_5_state = 0; // #8245
            int32_t h_ub_slot_13_state = 0; // #8246
            if (cmp_102) { // #8290
                const bool cmp_103 = step < (n_my_tiles + 1); // #8247 #8248
                int32_t gu_beat_4_state = 0; // #8249
                int32_t h_ub_slot_12_state = 0; // #8250
                if (cmp_103) { // #8286
                    const int32_t tid = gid + ((step - 1) * G); // #8251 #8252 #8253
                    const int32_t flat_e = tile_sched.load(tid * 4); // #8255 #8256
                    const int32_t vm_36 = tile_sched.load((tid * 4) + 3); // #8258 #8259 #8260
                    const int32_t local_vm_1 = Min(128, Max(vm_36 - sb_row, 0)); // #3013 #3014 #3015
                    const int32_t idiv_194 = local_vm_1 / 32; // #8490
                    const int32_t idiv_195 = local_vm_1 % 32; // #8491
                    const bool idiv_196 = idiv_195 != 0; // #8492
                    const bool idiv_197 = local_vm_1 < 0; // #8493
                    const bool idiv_199 = idiv_197 == false; // #8495
                    const bool idiv_200 = idiv_196 && idiv_199; // #8496
                    const int32_t idiv_201 = (idiv_200) ? (1) : (0); // #8497
                    const int32_t n_rc_cur = idiv_194 + idiv_201; // #3016
                    const int32_t h_row_base_w = ((gid * 2) + ((step - 1) & 1)) * 2560; // #8269 #8270 #8271 #8272 #8273
                    WAIT_CUBE<PIPE_S>(2); // #3058
                    int32_t gu_beat_2_state = gu_beat_carry; // #8274
                    int32_t h_ub_slot_8_state = h_ub_slot_4; // #7751
                    for (int32_t j = 0; j < 9; j += 1) { // #8280
                        const int32_t gu_beat_carry_1 = (int32_t)(gu_beat_2_state); // #8275
                        const int32_t h_ub_slot_carry_2 = (int32_t)(h_ub_slot_8_state); // #7753
                        WAIT_CUBE<PIPE_S>(1); // #3305
                        const bool cmp_109 = local_vm_1 > 0; // #3306
                        int32_t h_ub_slot_7_state = 0; // #8277
                        if (cmp_109) { // #3365
                            int32_t h_ub_slot_6_state = h_ub_slot_carry_2; // #7755
                            for (int32_t r_c_1 = 0; r_c_1 < n_rc_cur; r_c_1 += 1) { // #7758
                                const int32_t h_ub_slot_carry_3 = (int32_t)(h_ub_slot_6_state); // #7756
                                const int32_t rc_lo_1 = r_c_1 * 32; // #3307
                                const int32_t rc_n_1 = Min(32, local_vm_1 - rc_lo_1); // #3308 #3309
                                ev_h_valid.wait(); // #3310
                                const Tensor<bfloat16_t, Position::UB> slot_300 = ub_cv_g.get(gu_beat_carry_1); // #3311
                                const Tensor<bfloat16_t, Position::UB> slot_301 = ub_cv_u.get(gu_beat_carry_1); // #3312
                                const Tensor<bfloat16_t, Position::UB> slot_302 =
                                    ub_h_bf16.get(h_ub_slot_carry_3); // #3313
                                local_moe_ffn_bf16_detail::vf_swiglu7_slice(slot_300.ptr(), slot_301.ptr(),
                                    slot_302.ptr(), (int32_t)(rc_lo_1), (int32_t)(rc_n_1)); // #3345
                                ev_h_ready.set(); // #3346
                                ev_h_ready.wait(); // #3347
                                const int32_t h_row = ((j * 256) + sb_row) + rc_lo_1; // #3348 #3349 #3350
                                const GMTensor<bfloat16_t> view_246 =
                                    h_ws[((h_row_base_w + h_row) * 128)]; // #3351 #3355
                                const Tensor<bfloat16_t, Position::UB> slot_303 =
                                    ub_h_bf16.get(h_ub_slot_carry_3); // #3356
                                ub_to_gm_pad(view_246, slot_303, 1, (rc_n_1 * 128) * 2, 0, 0); // #3357 #8054 #3358
                                ev_h_valid.set(); // #3359
                                h_ub_slot_6_state = h_ub_slot_carry_3 + 1; // #3360 #7757
                            }
                            h_ub_slot_7_state = (int32_t)(h_ub_slot_6_state); // #7759 #7760
                        } else {
                            h_ub_slot_7_state = h_ub_slot_carry_2; // #7761
                        }
                        const int32_t h_ub_slot_7 = (int32_t)(h_ub_slot_7_state); // #7762
                        VEC_READY<PIPE_V>(1); // #3366
                        gu_beat_2_state = gu_beat_carry_1 + 1; // #8278 #8279
                        h_ub_slot_8_state = h_ub_slot_7; // #7764
                    }
                    const int32_t gu_beat_2 = (int32_t)(gu_beat_2_state); // #8281
                    const int32_t h_ub_slot_8 = (int32_t)(h_ub_slot_8_state); // #7767
                    WAIT_CUBE<PIPE_S>(1); // #3603
                    const bool cmp_111 = local_vm_1 > 0; // #3604
                    int32_t h_ub_slot_11_state = 0; // #8282
                    if (cmp_111) { // #3631
                        int32_t h_ub_slot_10_state = h_ub_slot_8; // #7769
                        for (int32_t r_c_2 = 0; r_c_2 < n_rc_cur; r_c_2 += 1) { // #7772
                            const int32_t h_ub_slot_carry_4 = (int32_t)(h_ub_slot_10_state); // #7770
                            const int32_t rc_lo_2 = r_c_2 * 32; // #3605
                            const int32_t rc_n_2 = Min(32, local_vm_1 - rc_lo_2); // #3606 #3607
                            ev_h_valid.wait(); // #3608
                            const Tensor<bfloat16_t, Position::UB> slot_357 = ub_cv_g.get(gu_beat_2); // #3609
                            const Tensor<bfloat16_t, Position::UB> slot_358 = ub_cv_u.get(gu_beat_2); // #3610
                            const Tensor<bfloat16_t, Position::UB> slot_359 = ub_h_bf16.get(h_ub_slot_carry_4); // #3611
                            local_moe_ffn_bf16_detail::vf_swiglu7_slice(slot_357.ptr(), slot_358.ptr(), slot_359.ptr(),
                                (int32_t)(rc_lo_2), (int32_t)(rc_n_2)); // #3612
                            ev_h_ready.set(); // #3613
                            ev_h_ready.wait(); // #3614
                            const int32_t h_row_1 = (2304 + sb_row) + rc_lo_2; // #3615 #3616
                            const GMTensor<bfloat16_t> view_268 = h_ws[((h_row_base_w + h_row_1) * 128)]; // #3617 #3621
                            const Tensor<bfloat16_t, Position::UB> slot_360 = ub_h_bf16.get(h_ub_slot_carry_4); // #3622
                            ub_to_gm_pad(view_268, slot_360, 1, (rc_n_2 * 128) * 2, 0, 0); // #3623 #8055 #3624
                            ev_h_valid.set(); // #3625
                            h_ub_slot_10_state = h_ub_slot_carry_4 + 1; // #3626 #7771
                        }
                        h_ub_slot_11_state = (int32_t)(h_ub_slot_10_state); // #7773 #7774
                    } else {
                        h_ub_slot_11_state = h_ub_slot_8; // #7775
                    }
                    const int32_t h_ub_slot_11 = (int32_t)(h_ub_slot_11_state); // #7776
                    VEC_READY<PIPE_V>(1); // #3632
                    const int32_t gu_beat_3 = gu_beat_2 + 1; // #8283
                    VEC_READY<PIPE_MTE3>(2); // #3636
                    gu_beat_4_state = gu_beat_3; // #8284
                    h_ub_slot_12_state = h_ub_slot_11; // #7778
                } else {
                    gu_beat_4_state = gu_beat_carry; // #8285
                    h_ub_slot_12_state = h_ub_slot_4; // #7780
                }
                const int32_t gu_beat_4 = (int32_t)(gu_beat_4_state); // #8287
                const int32_t h_ub_slot_12 = (int32_t)(h_ub_slot_12_state); // #7782
                gu_beat_5_state = gu_beat_4; // #8288
                h_ub_slot_13_state = h_ub_slot_12; // #7784
            } else {
                gu_beat_5_state = gu_beat_carry; // #8289
                h_ub_slot_13_state = h_ub_slot_4; // #7786
            }
            const int32_t gu_beat_5 = (int32_t)(gu_beat_5_state); // #8291
            const int32_t h_ub_slot_13 = (int32_t)(h_ub_slot_13_state); // #7788
            g_slot_5_state = g_slot_4; // #7799
            gu_beat_6_state = gu_beat_5; // #8292
            gu_ub_slot_5_state = gu_ub_slot_4; // #7801
            h_ub_slot_14_state = h_ub_slot_13; // #7802
            head_ready_upto_9_state = head_ready_upto_8; // #7803
            max_marked_head_3_state = max_marked_head_2; // #8293
            u_head_7_state = u_head_6; // #7805
            u_s_6_state = u_s_5; // #7806
            win_head_6_state = win_head_5; // #7807
            win_s0_6_state = win_s0_5; // #7808
        }
        const int32_t gu_ub_slot_5 = (int32_t)(gu_ub_slot_5_state); // #7810
        const int32_t h_ub_slot_14 = (int32_t)(h_ub_slot_14_state); // #7811
        const int32_t u_head_7 = (int32_t)(u_head_7_state); // #7812
        const int32_t u_s_6 = (int32_t)(u_s_6_state); // #7813
        const int32_t tid_last = gid + ((n_my_tiles - 1) * G); // #4253 #4254 #4255
        WAIT_CUBE<PIPE_S>(3); // #4256
        const int32_t h_last = tile_sched.load((tid_last * 4) + 1); // #4258 #4259 #4260
        if (sb == 0) { // #4261 #4269
            SetAtomicOpAdd(); // #4262
            const GMTensor<float> view_311 = head_done[(h_last * 16)]; // #4265
            const Tensor<float, Position::UB> view_312 = ones_f32_ub; // #4266
            SetAtomicType<float>(); // #4267
            ub_to_gm_pad(view_311, view_312, 1, 4, 0, 0); // #4267
            SetAtomicNone(); // #4268
        }
        gu_ub_slot_6_state = gu_ub_slot_5; // #7814
        h_ub_slot_15_state = h_ub_slot_14; // #7815
        u_head_8_state = u_head_7; // #7816
        u_s_7_state = u_s_6; // #7817
    } else {
        gu_ub_slot_6_state = 0; // #7818
        h_ub_slot_15_state = 0; // #7819
        u_head_8_state = 0; // #7820
        u_s_7_state = s_lo; // #7821
    }
    const int32_t gu_ub_slot_6 = (int32_t)(gu_ub_slot_6_state); // #7822
    const int32_t h_ub_slot_15 = (int32_t)(h_ub_slot_15_state); // #7823
    const int32_t u_head_8 = (int32_t)(u_head_8_state); // #7824
    const int32_t u_s_7 = (int32_t)(u_s_7_state); // #7825
    ALLVEC_READY<PIPE_MTE3>(4); // #5184
    ALLVEC_WAIT<PIPE_S>(4); // #5185
    PipeBarrier<PIPE_ALL>(); // #5186
    if (my_tokens > 0) { // #5187 #6615
        if (u_head_8 < H) { // #5188 #6614
            const Tensor<bfloat16_t, Position::UB> slot_581 = ub_cv_g.slot[0]; // #5189
            const Tensor<bfloat16_t, Position::UB> view_403 = ub_cv_g.slot[0]; // #5190
            const Tensor<int32_t, Position::UB> view_404 = ub_cv_g.slot[0].as<int32_t>(); // #5191
            const Tensor<int32_t, Position::UB> r2s_ep_ub = ub_cv_g.slot[0].as<int32_t>(); // #5192
            const Tensor<bfloat16_t, Position::UB> slot_582 = ub_cv_u.slot[0]; // #5193
            const Tensor<bfloat16_t, Position::UB> view_405 = ub_cv_u.slot[0]; // #5194
            const Tensor<float, Position::UB> view_406 = ub_cv_u.slot[0].as<float>(); // #5195
            const Tensor<float, Position::UB> prob_ep_ub = ub_cv_u.slot[0].as<float>(); // #5196
            const Tensor<float, Position::UB> prob_ep_chunks = ub_cv_u.slot[0].as<float>(); // #5197
            const bool cmp_179 = u_s_7 > s_lo; // #5198
            int32_t gu_ub_slot_7_state = 0; // #7936
            int32_t h_ub_slot_16_state = 0; // #7937
            int32_t u_head_10_state = 0; // #7938
            if (cmp_179) { // #6009
                const int32_t h_col_off_1 = u_head_8 * 256; // #5199
                const int32_t rem_tok = s_hi - u_s_7; // #5200
                const int32_t idiv_202 = rem_tok / 1024; // #8498
                const int32_t idiv_203 = rem_tok % 1024; // #8499
                const bool idiv_204 = idiv_203 != 0; // #8500
                const bool idiv_205 = rem_tok < 0; // #8501
                const bool idiv_207 = idiv_205 == false; // #8503
                const bool idiv_208 = idiv_204 && idiv_207; // #8504
                const int32_t idiv_209 = (idiv_208) ? (1) : (0); // #8505
                const int32_t n_ep_wins = idiv_202 + idiv_209; // #5201
                int32_t gu_s_9_state = gu_ub_slot_6; // #7939
                int32_t h_s_9_state = h_ub_slot_15; // #7940
                for (int32_t w_ep = 0; w_ep < n_ep_wins; w_ep += 1) { // #7975
                    const int32_t gu_s_carry = (int32_t)(gu_s_9_state); // #7941
                    const int32_t h_s_carry = (int32_t)(h_s_9_state); // #7942
                    const int32_t w_s0 = u_s_7 + (w_ep * 1024); // #5202 #5203
                    const int32_t w_tok = Min(1024, s_hi - w_s0); // #5204 #5205
                    const int32_t w_meta = w_tok * 6; // #5206
                    const int32_t mul_87 = w_s0 * 6; // #5207
                    const int32_t add_475 = mul_87 + w_meta; // #5209
                    const GMTensor<int32_t> view_407 =
                        row_to_sorted_pos[((u_head_8 * S_pad_six) + mul_87)]; // #5211 #5210
                    const int32_t mul_140 = w_meta * 4; // #8056
                    gm_to_ub_pad(r2s_ep_ub, view_407, 1, mul_140, 0, 0); // #5212
                    const GMTensor<float> view_408 = topk_probs[((u_head_8 * S_six) + mul_87)]; // #5217 #5216
                    gm_to_ub_pad(prob_ep_ub, view_408, 1, mul_140, 0, 0); // #5218
                    ev_idx_ready.set(); // #5219
                    ev_idx_ready.wait(); // #5220
                    const int32_t idiv_210 = w_tok / 8; // #8506
                    const int32_t idiv_211 = w_tok % 8; // #8507
                    const bool idiv_212 = idiv_211 != 0; // #8508
                    const bool idiv_213 = w_tok < 0; // #8509
                    const bool idiv_215 = idiv_213 != false; // #8511
                    const bool idiv_216 = idiv_212 && idiv_215; // #8512
                    const int32_t idiv_217 = (idiv_216) ? (1) : (0); // #8513
                    const int32_t n_full_w = idiv_210 - idiv_217; // #5221
                    const bool cmp_180 = n_full_w > 0; // #5222
                    int32_t gu_s_6_state = 0; // #7943
                    int32_t h_s_6_state = 0; // #7944
                    if (cmp_180) { // #5780
                        const Tensor<bfloat16_t, Position::UB> slot_583 = ub_work.get(gu_s_carry); // #5223
                        ev_gu_valid.wait(); // #5224
                        const Tensor<bfloat16_t, Position::UB> y_in0_2 = ub_work.get(gu_s_carry); // #5225
                        for (int32_t k_lo_1 = 0; k_lo_1 < 3; k_lo_1 += 1) { // #7945
                            const int32_t r_off_2 = k_lo_1 * 8; // #5226
                            const Tensor<int32_t, Position::UB> point_48 =
                                ub_cv_g.slot[0].as<int32_t>()[k_lo_1]; // #5228
                            const int32_t pos0_3 = point_48.load(0); // #5229
                            const int32_t add_478 = k_lo_1 + 6; // #5230
                            const Tensor<int32_t, Position::UB> point_49 =
                                ub_cv_g.slot[0].as<int32_t>()[add_478]; // #5231
                            const int32_t pos1_3 = point_49.load(0); // #5232
                            const int32_t add_479 = k_lo_1 + 12; // #5233
                            const Tensor<int32_t, Position::UB> point_50 =
                                ub_cv_g.slot[0].as<int32_t>()[add_479]; // #5234
                            const int32_t pos2_3 = point_50.load(0); // #5235
                            const int32_t add_480 = k_lo_1 + 18; // #5236
                            const Tensor<int32_t, Position::UB> point_51 =
                                ub_cv_g.slot[0].as<int32_t>()[add_480]; // #5237
                            const int32_t pos3_3 = point_51.load(0); // #5238
                            const int32_t add_481 = k_lo_1 + 24; // #5239
                            const Tensor<int32_t, Position::UB> point_52 =
                                ub_cv_g.slot[0].as<int32_t>()[add_481]; // #5240
                            const int32_t pos4_3 = point_52.load(0); // #5241
                            const int32_t add_482 = k_lo_1 + 30; // #5242
                            const Tensor<int32_t, Position::UB> point_53 =
                                ub_cv_g.slot[0].as<int32_t>()[add_482]; // #5243
                            const int32_t pos5_3 = point_53.load(0); // #5244
                            const int32_t add_483 = k_lo_1 + 36; // #5245
                            const Tensor<int32_t, Position::UB> point_54 =
                                ub_cv_g.slot[0].as<int32_t>()[add_483]; // #5246
                            const int32_t pos6_2 = point_54.load(0); // #5247
                            const int32_t add_484 = k_lo_1 + 42; // #5248
                            const Tensor<int32_t, Position::UB> point_55 =
                                ub_cv_g.slot[0].as<int32_t>()[add_484]; // #5249
                            const int32_t pos7_2 = point_55.load(0); // #5250
                            const Tensor<bfloat16_t, Position::UB> view_409 =
                                ub_work.get(gu_s_carry)[(r_off_2 * 256)]; // #5254
                            const GMTensor<bfloat16_t> view_410 = sorted_output[(pos0_3 * 256)]; // #5257
                            gm_to_ub_pad(view_409, view_410, 1, 512, 0, 0, false, 0, 4); // #5258
                            const Tensor<bfloat16_t, Position::UB> view_411 =
                                ub_work.get(gu_s_carry)[((r_off_2 + 1) * 256)]; // #5252 #5262
                            const GMTensor<bfloat16_t> view_412 = sorted_output[(pos1_3 * 256)]; // #5265
                            gm_to_ub_pad(view_411, view_412, 1, 512, 0, 0, false, 0, 4); // #5266
                            const Tensor<bfloat16_t, Position::UB> view_413 =
                                ub_work.get(gu_s_carry)[((r_off_2 + 2) * 256)]; // #5260 #5270
                            const GMTensor<bfloat16_t> view_414 = sorted_output[(pos2_3 * 256)]; // #5273
                            gm_to_ub_pad(view_413, view_414, 1, 512, 0, 0, false, 0, 4); // #5274
                            const Tensor<bfloat16_t, Position::UB> view_415 =
                                ub_work.get(gu_s_carry)[((r_off_2 + 3) * 256)]; // #5268 #5278
                            const GMTensor<bfloat16_t> view_416 = sorted_output[(pos3_3 * 256)]; // #5281
                            gm_to_ub_pad(view_415, view_416, 1, 512, 0, 0, false, 0, 4); // #5282
                            const Tensor<bfloat16_t, Position::UB> view_417 =
                                ub_work.get(gu_s_carry)[((r_off_2 + 4) * 256)]; // #5276 #5286
                            const GMTensor<bfloat16_t> view_418 = sorted_output[(pos4_3 * 256)]; // #5289
                            gm_to_ub_pad(view_417, view_418, 1, 512, 0, 0, false, 0, 4); // #5290
                            const Tensor<bfloat16_t, Position::UB> view_419 =
                                ub_work.get(gu_s_carry)[((r_off_2 + 5) * 256)]; // #5284 #5294
                            const GMTensor<bfloat16_t> view_420 = sorted_output[(pos5_3 * 256)]; // #5297
                            gm_to_ub_pad(view_419, view_420, 1, 512, 0, 0, false, 0, 4); // #5298
                            const Tensor<bfloat16_t, Position::UB> view_421 =
                                ub_work.get(gu_s_carry)[((r_off_2 + 6) * 256)]; // #5292 #5302
                            const GMTensor<bfloat16_t> view_422 = sorted_output[(pos6_2 * 256)]; // #5305
                            gm_to_ub_pad(view_421, view_422, 1, 512, 0, 0, false, 0, 4); // #5306
                            const Tensor<bfloat16_t, Position::UB> view_423 =
                                ub_work.get(gu_s_carry)[((r_off_2 + 7) * 256)]; // #5300 #5310
                            const GMTensor<bfloat16_t> view_424 = sorted_output[(pos7_2 * 256)]; // #5313
                            gm_to_ub_pad(view_423, view_424, 1, 512, 0, 0, false, 0, 4); // #5314
                        }
                        const Tensor<bfloat16_t, Position::UB> y_in1_2 = ub_work.get(gu_s_carry)[6144]; // #5317
                        for (int32_t k_hi_idx_1 = 0; k_hi_idx_1 < 3; k_hi_idx_1 += 1) { // #7946
                            const int32_t k_hi_1 = k_hi_idx_1 + 3; // #5318
                            const int32_t r_off_3 = k_hi_idx_1 * 8; // #5319
                            const Tensor<int32_t, Position::UB> point_56 =
                                ub_cv_g.slot[0].as<int32_t>()[k_hi_1]; // #5321
                            const int32_t pos0_4 = point_56.load(0); // #5322
                            const int32_t add_510 = k_hi_idx_1 + 9; // #5323
                            const Tensor<int32_t, Position::UB> point_57 =
                                ub_cv_g.slot[0].as<int32_t>()[add_510]; // #5324
                            const int32_t pos1_4 = point_57.load(0); // #5325
                            const int32_t add_511 = k_hi_idx_1 + 15; // #5326
                            const Tensor<int32_t, Position::UB> point_58 =
                                ub_cv_g.slot[0].as<int32_t>()[add_511]; // #5327
                            const int32_t pos2_4 = point_58.load(0); // #5328
                            const int32_t add_512 = k_hi_idx_1 + 21; // #5329
                            const Tensor<int32_t, Position::UB> point_59 =
                                ub_cv_g.slot[0].as<int32_t>()[add_512]; // #5330
                            const int32_t pos3_4 = point_59.load(0); // #5331
                            const int32_t add_513 = k_hi_idx_1 + 27; // #5332
                            const Tensor<int32_t, Position::UB> point_60 =
                                ub_cv_g.slot[0].as<int32_t>()[add_513]; // #5333
                            const int32_t pos4_4 = point_60.load(0); // #5334
                            const int32_t add_514 = k_hi_idx_1 + 33; // #5335
                            const Tensor<int32_t, Position::UB> point_61 =
                                ub_cv_g.slot[0].as<int32_t>()[add_514]; // #5336
                            const int32_t pos5_4 = point_61.load(0); // #5337
                            const int32_t add_515 = k_hi_idx_1 + 39; // #5338
                            const Tensor<int32_t, Position::UB> point_62 =
                                ub_cv_g.slot[0].as<int32_t>()[add_515]; // #5339
                            const int32_t pos6_3 = point_62.load(0); // #5340
                            const int32_t add_516 = k_hi_idx_1 + 45; // #5341
                            const Tensor<int32_t, Position::UB> point_63 =
                                ub_cv_g.slot[0].as<int32_t>()[add_516]; // #5342
                            const int32_t pos7_3 = point_63.load(0); // #5343
                            const Tensor<bfloat16_t, Position::UB> view_425 =
                                ub_work.get(gu_s_carry)[((24 + r_off_3) * 256)]; // #5347
                            const GMTensor<bfloat16_t> view_426 = sorted_output[(pos0_4 * 256)]; // #5350
                            gm_to_ub_pad(view_425, view_426, 1, 512, 0, 0, false, 0, 4); // #5351
                            const Tensor<bfloat16_t, Position::UB> view_427 =
                                ub_work.get(gu_s_carry)[((24 + (r_off_3 + 1)) * 256)]; // #5345 #5355
                            const GMTensor<bfloat16_t> view_428 = sorted_output[(pos1_4 * 256)]; // #5358
                            gm_to_ub_pad(view_427, view_428, 1, 512, 0, 0, false, 0, 4); // #5359
                            const Tensor<bfloat16_t, Position::UB> view_429 =
                                ub_work.get(gu_s_carry)[((24 + (r_off_3 + 2)) * 256)]; // #5353 #5363
                            const GMTensor<bfloat16_t> view_430 = sorted_output[(pos2_4 * 256)]; // #5366
                            gm_to_ub_pad(view_429, view_430, 1, 512, 0, 0, false, 0, 4); // #5367
                            const Tensor<bfloat16_t, Position::UB> view_431 =
                                ub_work.get(gu_s_carry)[((24 + (r_off_3 + 3)) * 256)]; // #5361 #5371
                            const GMTensor<bfloat16_t> view_432 = sorted_output[(pos3_4 * 256)]; // #5374
                            gm_to_ub_pad(view_431, view_432, 1, 512, 0, 0, false, 0, 4); // #5375
                            const Tensor<bfloat16_t, Position::UB> view_433 =
                                ub_work.get(gu_s_carry)[((24 + (r_off_3 + 4)) * 256)]; // #5369 #5379
                            const GMTensor<bfloat16_t> view_434 = sorted_output[(pos4_4 * 256)]; // #5382
                            gm_to_ub_pad(view_433, view_434, 1, 512, 0, 0, false, 0, 4); // #5383
                            const Tensor<bfloat16_t, Position::UB> view_435 =
                                ub_work.get(gu_s_carry)[((24 + (r_off_3 + 5)) * 256)]; // #5377 #5387
                            const GMTensor<bfloat16_t> view_436 = sorted_output[(pos5_4 * 256)]; // #5390
                            gm_to_ub_pad(view_435, view_436, 1, 512, 0, 0, false, 0, 4); // #5391
                            const Tensor<bfloat16_t, Position::UB> view_437 =
                                ub_work.get(gu_s_carry)[((24 + (r_off_3 + 6)) * 256)]; // #5385 #5395
                            const GMTensor<bfloat16_t> view_438 = sorted_output[(pos6_3 * 256)]; // #5398
                            gm_to_ub_pad(view_437, view_438, 1, 512, 0, 0, false, 0, 4); // #5399
                            const Tensor<bfloat16_t, Position::UB> view_439 =
                                ub_work.get(gu_s_carry)[((24 + (r_off_3 + 7)) * 256)]; // #5393 #5403
                            const GMTensor<bfloat16_t> view_440 = sorted_output[(pos7_3 * 256)]; // #5406
                            gm_to_ub_pad(view_439, view_440, 1, 512, 0, 0, false, 0, 4); // #5407
                        }
                        ev_gu_ready.set(); // #5410
                        const int32_t sub_398 = n_full_w - 1; // #5411
                        int32_t gu_s_4_state = gu_s_carry; // #7947
                        int32_t h_s_4_state = h_s_carry; // #7948
                        for (int32_t c_i = 0; c_i < sub_398; c_i += 1) { // #7955
                            const int32_t gu_s_carry_1 = (int32_t)(gu_s_4_state); // #7949
                            const int32_t h_s_carry_1 = (int32_t)(h_s_4_state); // #7950
                            const Tensor<bfloat16_t, Position::UB> slot_584 =
                                ub_work.get((gu_s_carry_1 + 1)); // #5412 #5413
                            const int32_t mul_92 = ((c_i + 1) * 8) * 6; // #5414 #5415 #5416
                            ev_gu_valid.wait(); // #5417
                            const Tensor<bfloat16_t, Position::UB> y_in0_3 = ub_work.get((gu_s_carry_1 + 1)); // #5418
                            for (int32_t k_lo_2 = 0; k_lo_2 < 3; k_lo_2 += 1) { // #7951
                                const int32_t r_off_4 = k_lo_2 * 8; // #5419
                                const int32_t add_544 = mul_92 + k_lo_2; // #5421
                                const Tensor<int32_t, Position::UB> point_64 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_544]; // #5422
                                const int32_t pos0_5 = point_64.load(0); // #5423
                                const int32_t add_546 = (mul_92 + 6) + k_lo_2; // #5424 #5425
                                const Tensor<int32_t, Position::UB> point_65 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_546]; // #5426
                                const int32_t pos1_5 = point_65.load(0); // #5427
                                const int32_t add_548 = (mul_92 + 12) + k_lo_2; // #5428 #5429
                                const Tensor<int32_t, Position::UB> point_66 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_548]; // #5430
                                const int32_t pos2_5 = point_66.load(0); // #5431
                                const int32_t add_550 = (mul_92 + 18) + k_lo_2; // #5432 #5433
                                const Tensor<int32_t, Position::UB> point_67 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_550]; // #5434
                                const int32_t pos3_5 = point_67.load(0); // #5435
                                const int32_t add_552 = (mul_92 + 24) + k_lo_2; // #5436 #5437
                                const Tensor<int32_t, Position::UB> point_68 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_552]; // #5438
                                const int32_t pos4_5 = point_68.load(0); // #5439
                                const int32_t add_554 = (mul_92 + 30) + k_lo_2; // #5440 #5441
                                const Tensor<int32_t, Position::UB> point_69 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_554]; // #5442
                                const int32_t pos5_5 = point_69.load(0); // #5443
                                const int32_t add_556 = (mul_92 + 36) + k_lo_2; // #5444 #5445
                                const Tensor<int32_t, Position::UB> point_70 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_556]; // #5446
                                const int32_t pos6_4 = point_70.load(0); // #5447
                                const int32_t add_558 = (mul_92 + 42) + k_lo_2; // #5448 #5449
                                const Tensor<int32_t, Position::UB> point_71 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_558]; // #5450
                                const int32_t pos7_4 = point_71.load(0); // #5451
                                const Tensor<bfloat16_t, Position::UB> view_441 =
                                    ub_work.get((gu_s_carry_1 + 1))[(r_off_4 * 256)]; // #5455
                                const GMTensor<bfloat16_t> view_442 = sorted_output[(pos0_5 * 256)]; // #5458
                                gm_to_ub_pad(view_441, view_442, 1, 512, 0, 0, false, 0, 4); // #5459
                                const Tensor<bfloat16_t, Position::UB> view_443 =
                                    ub_work.get((gu_s_carry_1 + 1))[((r_off_4 + 1) * 256)]; // #5453 #5463
                                const GMTensor<bfloat16_t> view_444 = sorted_output[(pos1_5 * 256)]; // #5466
                                gm_to_ub_pad(view_443, view_444, 1, 512, 0, 0, false, 0, 4); // #5467
                                const Tensor<bfloat16_t, Position::UB> view_445 =
                                    ub_work.get((gu_s_carry_1 + 1))[((r_off_4 + 2) * 256)]; // #5461 #5471
                                const GMTensor<bfloat16_t> view_446 = sorted_output[(pos2_5 * 256)]; // #5474
                                gm_to_ub_pad(view_445, view_446, 1, 512, 0, 0, false, 0, 4); // #5475
                                const Tensor<bfloat16_t, Position::UB> view_447 =
                                    ub_work.get((gu_s_carry_1 + 1))[((r_off_4 + 3) * 256)]; // #5469 #5479
                                const GMTensor<bfloat16_t> view_448 = sorted_output[(pos3_5 * 256)]; // #5482
                                gm_to_ub_pad(view_447, view_448, 1, 512, 0, 0, false, 0, 4); // #5483
                                const Tensor<bfloat16_t, Position::UB> view_449 =
                                    ub_work.get((gu_s_carry_1 + 1))[((r_off_4 + 4) * 256)]; // #5477 #5487
                                const GMTensor<bfloat16_t> view_450 = sorted_output[(pos4_5 * 256)]; // #5490
                                gm_to_ub_pad(view_449, view_450, 1, 512, 0, 0, false, 0, 4); // #5491
                                const Tensor<bfloat16_t, Position::UB> view_451 =
                                    ub_work.get((gu_s_carry_1 + 1))[((r_off_4 + 5) * 256)]; // #5485 #5495
                                const GMTensor<bfloat16_t> view_452 = sorted_output[(pos5_5 * 256)]; // #5498
                                gm_to_ub_pad(view_451, view_452, 1, 512, 0, 0, false, 0, 4); // #5499
                                const Tensor<bfloat16_t, Position::UB> view_453 =
                                    ub_work.get((gu_s_carry_1 + 1))[((r_off_4 + 6) * 256)]; // #5493 #5503
                                const GMTensor<bfloat16_t> view_454 = sorted_output[(pos6_4 * 256)]; // #5506
                                gm_to_ub_pad(view_453, view_454, 1, 512, 0, 0, false, 0, 4); // #5507
                                const Tensor<bfloat16_t, Position::UB> view_455 =
                                    ub_work.get((gu_s_carry_1 + 1))[((r_off_4 + 7) * 256)]; // #5501 #5511
                                const GMTensor<bfloat16_t> view_456 = sorted_output[(pos7_4 * 256)]; // #5514
                                gm_to_ub_pad(view_455, view_456, 1, 512, 0, 0, false, 0, 4); // #5515
                            }
                            const Tensor<bfloat16_t, Position::UB> y_in1_3 =
                                ub_work.get((gu_s_carry_1 + 1))[6144]; // #5518
                            for (int32_t k_hi_idx_2 = 0; k_hi_idx_2 < 3; k_hi_idx_2 += 1) { // #7952
                                const int32_t k_hi_2 = k_hi_idx_2 + 3; // #5519
                                const int32_t r_off_5 = k_hi_idx_2 * 8; // #5520
                                const int32_t add_584 = mul_92 + k_hi_2; // #5522
                                const Tensor<int32_t, Position::UB> point_72 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_584]; // #5523
                                const int32_t pos0_6 = point_72.load(0); // #5524
                                const int32_t add_586 = (mul_92 + 6) + k_hi_2; // #5525 #5526
                                const Tensor<int32_t, Position::UB> point_73 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_586]; // #5527
                                const int32_t pos1_6 = point_73.load(0); // #5528
                                const int32_t add_588 = (mul_92 + 12) + k_hi_2; // #5529 #5530
                                const Tensor<int32_t, Position::UB> point_74 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_588]; // #5531
                                const int32_t pos2_6 = point_74.load(0); // #5532
                                const int32_t add_590 = (mul_92 + 18) + k_hi_2; // #5533 #5534
                                const Tensor<int32_t, Position::UB> point_75 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_590]; // #5535
                                const int32_t pos3_6 = point_75.load(0); // #5536
                                const int32_t add_592 = (mul_92 + 24) + k_hi_2; // #5537 #5538
                                const Tensor<int32_t, Position::UB> point_76 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_592]; // #5539
                                const int32_t pos4_6 = point_76.load(0); // #5540
                                const int32_t add_594 = (mul_92 + 30) + k_hi_2; // #5541 #5542
                                const Tensor<int32_t, Position::UB> point_77 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_594]; // #5543
                                const int32_t pos5_6 = point_77.load(0); // #5544
                                const int32_t add_596 = (mul_92 + 36) + k_hi_2; // #5545 #5546
                                const Tensor<int32_t, Position::UB> point_78 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_596]; // #5547
                                const int32_t pos6_5 = point_78.load(0); // #5548
                                const int32_t add_598 = (mul_92 + 42) + k_hi_2; // #5549 #5550
                                const Tensor<int32_t, Position::UB> point_79 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_598]; // #5551
                                const int32_t pos7_5 = point_79.load(0); // #5552
                                const Tensor<bfloat16_t, Position::UB> view_457 =
                                    ub_work.get((gu_s_carry_1 + 1))[((24 + r_off_5) * 256)]; // #5556
                                const GMTensor<bfloat16_t> view_458 = sorted_output[(pos0_6 * 256)]; // #5559
                                gm_to_ub_pad(view_457, view_458, 1, 512, 0, 0, false, 0, 4); // #5560
                                const Tensor<bfloat16_t, Position::UB> view_459 =
                                    ub_work.get((gu_s_carry_1 + 1))[((24 + (r_off_5 + 1)) * 256)]; // #5554 #5564
                                const GMTensor<bfloat16_t> view_460 = sorted_output[(pos1_6 * 256)]; // #5567
                                gm_to_ub_pad(view_459, view_460, 1, 512, 0, 0, false, 0, 4); // #5568
                                const Tensor<bfloat16_t, Position::UB> view_461 =
                                    ub_work.get((gu_s_carry_1 + 1))[((24 + (r_off_5 + 2)) * 256)]; // #5562 #5572
                                const GMTensor<bfloat16_t> view_462 = sorted_output[(pos2_6 * 256)]; // #5575
                                gm_to_ub_pad(view_461, view_462, 1, 512, 0, 0, false, 0, 4); // #5576
                                const Tensor<bfloat16_t, Position::UB> view_463 =
                                    ub_work.get((gu_s_carry_1 + 1))[((24 + (r_off_5 + 3)) * 256)]; // #5570 #5580
                                const GMTensor<bfloat16_t> view_464 = sorted_output[(pos3_6 * 256)]; // #5583
                                gm_to_ub_pad(view_463, view_464, 1, 512, 0, 0, false, 0, 4); // #5584
                                const Tensor<bfloat16_t, Position::UB> view_465 =
                                    ub_work.get((gu_s_carry_1 + 1))[((24 + (r_off_5 + 4)) * 256)]; // #5578 #5588
                                const GMTensor<bfloat16_t> view_466 = sorted_output[(pos4_6 * 256)]; // #5591
                                gm_to_ub_pad(view_465, view_466, 1, 512, 0, 0, false, 0, 4); // #5592
                                const Tensor<bfloat16_t, Position::UB> view_467 =
                                    ub_work.get((gu_s_carry_1 + 1))[((24 + (r_off_5 + 5)) * 256)]; // #5586 #5596
                                const GMTensor<bfloat16_t> view_468 = sorted_output[(pos5_6 * 256)]; // #5599
                                gm_to_ub_pad(view_467, view_468, 1, 512, 0, 0, false, 0, 4); // #5600
                                const Tensor<bfloat16_t, Position::UB> view_469 =
                                    ub_work.get((gu_s_carry_1 + 1))[((24 + (r_off_5 + 6)) * 256)]; // #5594 #5604
                                const GMTensor<bfloat16_t> view_470 = sorted_output[(pos6_5 * 256)]; // #5607
                                gm_to_ub_pad(view_469, view_470, 1, 512, 0, 0, false, 0, 4); // #5608
                                const Tensor<bfloat16_t, Position::UB> view_471 =
                                    ub_work.get((gu_s_carry_1 + 1))[((24 + (r_off_5 + 7)) * 256)]; // #5602 #5612
                                const GMTensor<bfloat16_t> view_472 = sorted_output[(pos7_5 * 256)]; // #5615
                                gm_to_ub_pad(view_471, view_472, 1, 512, 0, 0, false, 0, 4); // #5616
                            }
                            ev_gu_ready.set(); // #5619
                            const int32_t c_cl = c_i & 127; // #5620
                            const Tensor<bfloat16_t, Position::UB> slot_585 = ub_work.get(gu_s_carry_1); // #5621
                            const Tensor<float, Position::UB> view_473 =
                                ub_cv_u.slot[0].as<float>()[(c_cl * 48)]; // #5622
                            const int32_t add_623 = w_s0 + (c_i * 8); // #5623 #5624
                            const Tensor<bfloat16_t, Position::UB> y_in0_4 = ub_work.get(gu_s_carry_1); // #5625
                            const Tensor<bfloat16_t, Position::UB> y_in1_4 = ub_work.get(gu_s_carry_1)[6144]; // #5626
                            const Tensor<bfloat16_t, Position::UB> slot_586 = ub_h_bf16.get(h_s_carry_1); // #5627
                            const Tensor<bfloat16_t, Position::UB> out_slot_2 = ub_h_bf16.get(h_s_carry_1); // #5628
                            ev_gu_ready.wait(); // #5629
                            ev_h_valid.wait(); // #5630
                            local_moe_ffn_bf16_detail::vf_unpermute_8x6_batch_1(
                                y_in0_4.ptr(), y_in1_4.ptr(), view_473.ptr(), out_slot_2.ptr()); // #5734
                            ev_gu_valid.set(); // #5735
                            ev_h_ready.set(); // #5736
                            ev_h_ready.wait(); // #5737
                            const GMTensor<bfloat16_t> view_474 =
                                out_routed[((add_623 * H_dhead) + h_col_off_1)]; // #5742
                            const int32_t sub_433 = H + -1; // #5743
                            ub_to_gm_pad(view_474, out_slot_2, 8, 512, 0, (sub_433 * 256) * 2, 4); // #5744 #8058 #5745
                            ev_h_valid.set(); // #5746
                            const int32_t h_s_3 = h_s_carry_1 + 1; // #5747
                            gu_s_4_state = gu_s_carry_1 + 1; // #5748 #7953
                            h_s_4_state = h_s_3; // #7954
                        }
                        const int32_t gu_s_4 = (int32_t)(gu_s_4_state); // #7956
                        const int32_t h_s_4 = (int32_t)(h_s_4_state); // #7957
                        const int32_t last_c = n_full_w - 1; // #5751
                        const int32_t last_cl = last_c & 127; // #5752
                        const Tensor<bfloat16_t, Position::UB> slot_587 = ub_work.get(gu_s_4); // #5753
                        const Tensor<float, Position::UB> view_475 =
                            ub_cv_u.slot[0].as<float>()[(last_cl * 48)]; // #5754
                        const int32_t add_626 = w_s0 + (last_c * 8); // #5755 #5756
                        const Tensor<bfloat16_t, Position::UB> y_in0_5 = ub_work.get(gu_s_4); // #5757
                        const Tensor<bfloat16_t, Position::UB> y_in1_5 = ub_work.get(gu_s_4)[6144]; // #5758
                        const Tensor<bfloat16_t, Position::UB> slot_588 = ub_h_bf16.get(h_s_4); // #5759
                        const Tensor<bfloat16_t, Position::UB> out_slot_3 = ub_h_bf16.get(h_s_4); // #5760
                        ev_gu_ready.wait(); // #5761
                        ev_h_valid.wait(); // #5762
                        local_moe_ffn_bf16_detail::vf_unpermute_8x6_batch_1(
                            y_in0_5.ptr(), y_in1_5.ptr(), view_475.ptr(), out_slot_3.ptr()); // #5763
                        ev_gu_valid.set(); // #5764
                        ev_h_ready.set(); // #5765
                        ev_h_ready.wait(); // #5766
                        const GMTensor<bfloat16_t> view_476 = out_routed[((add_626 * H_dhead) + h_col_off_1)]; // #5771
                        const int32_t sub_436 = H + -1; // #5772
                        ub_to_gm_pad(view_476, out_slot_3, 8, 512, 0, (sub_436 * 256) * 2, 4); // #5773 #8059 #5774
                        ev_h_valid.set(); // #5775
                        const int32_t h_s_5 = h_s_4 + 1; // #5776
                        gu_s_6_state = gu_s_4 + 1; // #5777 #7958
                        h_s_6_state = h_s_5; // #7959
                    } else {
                        gu_s_6_state = gu_s_carry; // #7960
                        h_s_6_state = h_s_carry; // #7961
                    }
                    const int32_t gu_s_6 = (int32_t)(gu_s_6_state); // #7962
                    const int32_t h_s_6 = (int32_t)(h_s_6_state); // #7963
                    const int32_t mul_97 = n_full_w * 8; // #5781
                    const int32_t rem_w = w_tok & 7; // #5782
                    const bool cmp_181 = rem_w > 0; // #5783
                    int32_t gu_s_8_state = 0; // #7964
                    int32_t h_s_8_state = 0; // #7965
                    if (cmp_181) { // #5999
                        const int32_t tail_cl = n_full_w & 127; // #5784
                        const Tensor<bfloat16_t, Position::UB> slot_589 = ub_work.get(gu_s_6); // #5785
                        const Tensor<float, Position::UB> view_477 =
                            ub_cv_u.slot[0].as<float>()[(tail_cl * 48)]; // #5786
                        const int32_t add_629 = w_s0 + mul_97; // #5788
                        const int32_t mul_100 = mul_97 * 6; // #5790
                        const Tensor<bfloat16_t, Position::UB> slot_590 = ub_h_bf16.get(h_s_6); // #5791
                        const Tensor<bfloat16_t, Position::UB> out_slot_4 = ub_h_bf16.get(h_s_6); // #5792
                        ev_gu_valid.wait(); // #5793
                        for (int32_t t_i_1 = 0; t_i_1 < rem_w; t_i_1 += 1) { // #7966
                            const int32_t mul_101 = t_i_1 * 6; // #5794
                            const int32_t mb_1 = mul_100 + mul_101; // #5795
                            const Tensor<int32_t, Position::UB> point_80 = ub_cv_g.slot[0].as<int32_t>()[mb_1]; // #5797
                            const int32_t pos0_7 = point_80.load(0); // #5798
                            const int32_t add_630 = mb_1 + 1; // #5799
                            const Tensor<int32_t, Position::UB> point_81 =
                                ub_cv_g.slot[0].as<int32_t>()[add_630]; // #5800
                            const int32_t pos1_7 = point_81.load(0); // #5801
                            const int32_t add_631 = mb_1 + 2; // #5802
                            const Tensor<int32_t, Position::UB> point_82 =
                                ub_cv_g.slot[0].as<int32_t>()[add_631]; // #5803
                            const int32_t pos2_7 = point_82.load(0); // #5804
                            const int32_t add_632 = mb_1 + 3; // #5805
                            const Tensor<int32_t, Position::UB> point_83 =
                                ub_cv_g.slot[0].as<int32_t>()[add_632]; // #5806
                            const int32_t pos3_7 = point_83.load(0); // #5807
                            const int32_t add_633 = mb_1 + 4; // #5808
                            const Tensor<int32_t, Position::UB> point_84 =
                                ub_cv_g.slot[0].as<int32_t>()[add_633]; // #5809
                            const int32_t pos4_7 = point_84.load(0); // #5810
                            const int32_t add_634 = mb_1 + 5; // #5811
                            const Tensor<int32_t, Position::UB> point_85 =
                                ub_cv_g.slot[0].as<int32_t>()[add_634]; // #5812
                            const int32_t pos5_7 = point_85.load(0); // #5813
                            const Tensor<bfloat16_t, Position::UB> view_478 =
                                ub_work.get(gu_s_6)[(mul_101 * 256)]; // #5817
                            const GMTensor<bfloat16_t> view_479 = sorted_output[(pos0_7 * 256)]; // #5820
                            gm_to_ub_pad(view_478, view_479, 1, 512, 0, 0, false, 0, 4); // #5821
                            const Tensor<bfloat16_t, Position::UB> view_480 =
                                ub_work.get(gu_s_6)[((mul_101 + 1) * 256)]; // #5815 #5825
                            const GMTensor<bfloat16_t> view_481 = sorted_output[(pos1_7 * 256)]; // #5828
                            gm_to_ub_pad(view_480, view_481, 1, 512, 0, 0, false, 0, 4); // #5829
                            const Tensor<bfloat16_t, Position::UB> view_482 =
                                ub_work.get(gu_s_6)[((mul_101 + 2) * 256)]; // #5823 #5833
                            const GMTensor<bfloat16_t> view_483 = sorted_output[(pos2_7 * 256)]; // #5836
                            gm_to_ub_pad(view_482, view_483, 1, 512, 0, 0, false, 0, 4); // #5837
                            const Tensor<bfloat16_t, Position::UB> view_484 =
                                ub_work.get(gu_s_6)[((mul_101 + 3) * 256)]; // #5831 #5841
                            const GMTensor<bfloat16_t> view_485 = sorted_output[(pos3_7 * 256)]; // #5844
                            gm_to_ub_pad(view_484, view_485, 1, 512, 0, 0, false, 0, 4); // #5845
                            const Tensor<bfloat16_t, Position::UB> view_486 =
                                ub_work.get(gu_s_6)[((mul_101 + 4) * 256)]; // #5839 #5849
                            const GMTensor<bfloat16_t> view_487 = sorted_output[(pos4_7 * 256)]; // #5852
                            gm_to_ub_pad(view_486, view_487, 1, 512, 0, 0, false, 0, 4); // #5853
                            const Tensor<bfloat16_t, Position::UB> view_488 =
                                ub_work.get(gu_s_6)[((mul_101 + 5) * 256)]; // #5847 #5857
                            const GMTensor<bfloat16_t> view_489 = sorted_output[(pos5_7 * 256)]; // #5860
                            gm_to_ub_pad(view_488, view_489, 1, 512, 0, 0, false, 0, 4); // #5861
                        }
                        ev_gu_ready.set(); // #5864
                        ev_gu_ready.wait(); // #5865
                        ev_h_valid.wait(); // #5866
                        local_moe_ffn_bf16_detail::vf_unpermute_tail_batch_1(
                            slot_589.ptr(), view_477.ptr(), out_slot_4.ptr(), (int32_t)(rem_w)); // #5982
                        ev_gu_valid.set(); // #5983
                        ev_h_ready.set(); // #5984
                        ev_h_ready.wait(); // #5985
                        const GMTensor<bfloat16_t> view_490 = out_routed[((add_629 * H_dhead) + h_col_off_1)]; // #5990
                        const int32_t sub_451 = H + -1; // #5991
                        ub_to_gm_pad(view_490, out_slot_4, rem_w, 512, 0, (sub_451 * 256) * 2, 4); // #5992 #8060 #5993
                        ev_h_valid.set(); // #5994
                        const int32_t h_s_7 = h_s_6 + 1; // #5995
                        gu_s_8_state = gu_s_6 + 1; // #5996 #7967
                        h_s_8_state = h_s_7; // #7968
                    } else {
                        gu_s_8_state = gu_s_6; // #7969
                        h_s_8_state = h_s_6; // #7970
                    }
                    const int32_t gu_s_8 = (int32_t)(gu_s_8_state); // #7971
                    const int32_t h_s_8 = (int32_t)(h_s_8_state); // #7972
                    ev_idx_s2m2.set(); // #6000
                    ev_idx_s2m2.wait(); // #6001
                    ev_work_v2m2.set(); // #6002
                    ev_work_v2m2.wait(); // #6003
                    gu_s_9_state = gu_s_8; // #7973
                    h_s_9_state = h_s_8; // #7974
                }
                const int32_t gu_s_9 = (int32_t)(gu_s_9_state); // #7976
                const int32_t h_s_9 = (int32_t)(h_s_9_state); // #7977
                const int32_t u_head_9 = u_head_8 + 1; // #6006
                gu_ub_slot_7_state = gu_s_9; // #7978
                h_ub_slot_16_state = h_s_9; // #7979
                u_head_10_state = u_head_9; // #7980
            } else {
                gu_ub_slot_7_state = gu_ub_slot_6; // #7981
                h_ub_slot_16_state = h_ub_slot_15; // #7982
                u_head_10_state = u_head_8; // #7983
            }
            const int32_t gu_ub_slot_7 = (int32_t)(gu_ub_slot_7_state); // #7984
            const int32_t h_ub_slot_16 = (int32_t)(h_ub_slot_16_state); // #7985
            const int32_t u_head_10 = (int32_t)(u_head_10_state); // #7986
            const int32_t rem_h = H - u_head_10; // #6010
            if (rem_h > 0) { // #6011 #6613
                const int32_t idiv_218 = vid / rem_h; // #8514
                const int32_t idiv_219 = vid % rem_h; // #8515
                const bool idiv_220 = idiv_219 != 0; // #8516
                const bool idiv_221 = vid < 0; // #8517
                const bool idiv_222 = rem_h < 0; // #8518
                const bool idiv_223 = idiv_221 != idiv_222; // #8519
                const bool idiv_224 = idiv_220 && idiv_223; // #8520
                const int32_t idiv_225 = (idiv_224) ? (1) : (0); // #8521
                const int32_t div_1 = idiv_218 - idiv_225; // #6012
                const int32_t h_ep_start = vid - (div_1 * rem_h); // #6013 #6014
                int32_t gu_ub_slot_8_state = gu_ub_slot_7; // #7987
                int32_t h_ub_slot_17_state = h_ub_slot_16; // #7988
                for (int32_t h_i = 0; h_i < rem_h; h_i += 1) { // #8036
                    const int32_t gu_ub_slot_carry_2 = (int32_t)(gu_ub_slot_8_state); // #7989
                    const int32_t h_ub_slot_carry_5 = (int32_t)(h_ub_slot_17_state); // #7990
                    const int32_t h_off = h_i + h_ep_start; // #6015
                    const bool cmp_183 = h_off >= rem_h; // #6016
                    int32_t h_off_2_state = 0; // #7991
                    if (cmp_183) { // #6020
                        h_off_2_state = h_off - rem_h; // #6017 #7992
                    } else {
                        h_off_2_state = h_off; // #7993
                    }
                    const int32_t h_off_2 = (int32_t)(h_off_2_state); // #7994
                    const int32_t h_ep = u_head_10 + h_off_2; // #6021
                    const int32_t h_col_off_2 = h_ep * 256; // #6022
                    const int32_t rem_tok_1 = s_hi - s_lo; // #6023
                    const int32_t idiv_226 = rem_tok_1 / 1024; // #8522
                    const int32_t idiv_227 = rem_tok_1 % 1024; // #8523
                    const bool idiv_228 = idiv_227 != 0; // #8524
                    const bool idiv_229 = rem_tok_1 < 0; // #8525
                    const bool idiv_231 = idiv_229 == false; // #8527
                    const bool idiv_232 = idiv_228 && idiv_231; // #8528
                    const int32_t idiv_233 = (idiv_232) ? (1) : (0); // #8529
                    const int32_t n_ep_wins_1 = idiv_226 + idiv_233; // #6024
                    int32_t gu_s_16_state = gu_ub_slot_carry_2; // #7995
                    int32_t h_s_16_state = h_ub_slot_carry_5; // #7996
                    for (int32_t w_ep_1 = 0; w_ep_1 < n_ep_wins_1; w_ep_1 += 1) { // #8031
                        const int32_t gu_s_carry_2 = (int32_t)(gu_s_16_state); // #7997
                        const int32_t h_s_carry_2 = (int32_t)(h_s_16_state); // #7998
                        const int32_t w_s0_1 = s_lo + (w_ep_1 * 1024); // #6025 #6026
                        const int32_t w_tok_1 = Min(1024, s_hi - w_s0_1); // #6027 #6028
                        const int32_t w_meta_1 = w_tok_1 * 6; // #6029
                        const int32_t mul_105 = w_s0_1 * 6; // #6030
                        const int32_t add_655 = mul_105 + w_meta_1; // #6032
                        const GMTensor<int32_t> view_491 =
                            row_to_sorted_pos[((h_ep * S_pad_six) + mul_105)]; // #6034 #6033
                        const int32_t mul_145 = w_meta_1 * 4; // #8061
                        gm_to_ub_pad(r2s_ep_ub, view_491, 1, mul_145, 0, 0); // #6035
                        const GMTensor<float> view_492 = topk_probs[((h_ep * S_six) + mul_105)]; // #6040 #6039
                        gm_to_ub_pad(prob_ep_ub, view_492, 1, mul_145, 0, 0); // #6041
                        ev_idx_ready.set(); // #6042
                        ev_idx_ready.wait(); // #6043
                        const int32_t idiv_234 = w_tok_1 / 8; // #8530
                        const int32_t idiv_235 = w_tok_1 % 8; // #8531
                        const bool idiv_236 = idiv_235 != 0; // #8532
                        const bool idiv_237 = w_tok_1 < 0; // #8533
                        const bool idiv_239 = idiv_237 != false; // #8535
                        const bool idiv_240 = idiv_236 && idiv_239; // #8536
                        const int32_t idiv_241 = (idiv_240) ? (1) : (0); // #8537
                        const int32_t n_full_w_1 = idiv_234 - idiv_241; // #6044
                        const bool cmp_184 = n_full_w_1 > 0; // #6045
                        int32_t gu_s_13_state = 0; // #7999
                        int32_t h_s_13_state = 0; // #8000
                        if (cmp_184) { // #6500
                            const Tensor<bfloat16_t, Position::UB> slot_591 = ub_work.get(gu_s_carry_2); // #6046
                            ev_gu_valid.wait(); // #6047
                            const Tensor<bfloat16_t, Position::UB> y_in0_6 = ub_work.get(gu_s_carry_2); // #6048
                            for (int32_t k_lo_3 = 0; k_lo_3 < 3; k_lo_3 += 1) { // #8001
                                const int32_t r_off_6 = k_lo_3 * 8; // #6049
                                const Tensor<int32_t, Position::UB> point_86 =
                                    ub_cv_g.slot[0].as<int32_t>()[k_lo_3]; // #6051
                                const int32_t pos0_8 = point_86.load(0); // #6052
                                const int32_t add_658 = k_lo_3 + 6; // #6053
                                const Tensor<int32_t, Position::UB> point_87 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_658]; // #6054
                                const int32_t pos1_8 = point_87.load(0); // #6055
                                const int32_t add_659 = k_lo_3 + 12; // #6056
                                const Tensor<int32_t, Position::UB> point_88 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_659]; // #6057
                                const int32_t pos2_8 = point_88.load(0); // #6058
                                const int32_t add_660 = k_lo_3 + 18; // #6059
                                const Tensor<int32_t, Position::UB> point_89 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_660]; // #6060
                                const int32_t pos3_8 = point_89.load(0); // #6061
                                const int32_t add_661 = k_lo_3 + 24; // #6062
                                const Tensor<int32_t, Position::UB> point_90 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_661]; // #6063
                                const int32_t pos4_8 = point_90.load(0); // #6064
                                const int32_t add_662 = k_lo_3 + 30; // #6065
                                const Tensor<int32_t, Position::UB> point_91 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_662]; // #6066
                                const int32_t pos5_8 = point_91.load(0); // #6067
                                const int32_t add_663 = k_lo_3 + 36; // #6068
                                const Tensor<int32_t, Position::UB> point_92 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_663]; // #6069
                                const int32_t pos6_6 = point_92.load(0); // #6070
                                const int32_t add_664 = k_lo_3 + 42; // #6071
                                const Tensor<int32_t, Position::UB> point_93 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_664]; // #6072
                                const int32_t pos7_6 = point_93.load(0); // #6073
                                const Tensor<bfloat16_t, Position::UB> view_493 =
                                    ub_work.get(gu_s_carry_2)[(r_off_6 * 256)]; // #6077
                                const GMTensor<bfloat16_t> view_494 = sorted_output[(pos0_8 * 256)]; // #6080
                                gm_to_ub_pad(view_493, view_494, 1, 512, 0, 0, false, 0, 4); // #6081
                                const Tensor<bfloat16_t, Position::UB> view_495 =
                                    ub_work.get(gu_s_carry_2)[((r_off_6 + 1) * 256)]; // #6075 #6085
                                const GMTensor<bfloat16_t> view_496 = sorted_output[(pos1_8 * 256)]; // #6088
                                gm_to_ub_pad(view_495, view_496, 1, 512, 0, 0, false, 0, 4); // #6089
                                const Tensor<bfloat16_t, Position::UB> view_497 =
                                    ub_work.get(gu_s_carry_2)[((r_off_6 + 2) * 256)]; // #6083 #6093
                                const GMTensor<bfloat16_t> view_498 = sorted_output[(pos2_8 * 256)]; // #6096
                                gm_to_ub_pad(view_497, view_498, 1, 512, 0, 0, false, 0, 4); // #6097
                                const Tensor<bfloat16_t, Position::UB> view_499 =
                                    ub_work.get(gu_s_carry_2)[((r_off_6 + 3) * 256)]; // #6091 #6101
                                const GMTensor<bfloat16_t> view_500 = sorted_output[(pos3_8 * 256)]; // #6104
                                gm_to_ub_pad(view_499, view_500, 1, 512, 0, 0, false, 0, 4); // #6105
                                const Tensor<bfloat16_t, Position::UB> view_501 =
                                    ub_work.get(gu_s_carry_2)[((r_off_6 + 4) * 256)]; // #6099 #6109
                                const GMTensor<bfloat16_t> view_502 = sorted_output[(pos4_8 * 256)]; // #6112
                                gm_to_ub_pad(view_501, view_502, 1, 512, 0, 0, false, 0, 4); // #6113
                                const Tensor<bfloat16_t, Position::UB> view_503 =
                                    ub_work.get(gu_s_carry_2)[((r_off_6 + 5) * 256)]; // #6107 #6117
                                const GMTensor<bfloat16_t> view_504 = sorted_output[(pos5_8 * 256)]; // #6120
                                gm_to_ub_pad(view_503, view_504, 1, 512, 0, 0, false, 0, 4); // #6121
                                const Tensor<bfloat16_t, Position::UB> view_505 =
                                    ub_work.get(gu_s_carry_2)[((r_off_6 + 6) * 256)]; // #6115 #6125
                                const GMTensor<bfloat16_t> view_506 = sorted_output[(pos6_6 * 256)]; // #6128
                                gm_to_ub_pad(view_505, view_506, 1, 512, 0, 0, false, 0, 4); // #6129
                                const Tensor<bfloat16_t, Position::UB> view_507 =
                                    ub_work.get(gu_s_carry_2)[((r_off_6 + 7) * 256)]; // #6123 #6133
                                const GMTensor<bfloat16_t> view_508 = sorted_output[(pos7_6 * 256)]; // #6136
                                gm_to_ub_pad(view_507, view_508, 1, 512, 0, 0, false, 0, 4); // #6137
                            }
                            const Tensor<bfloat16_t, Position::UB> y_in1_6 = ub_work.get(gu_s_carry_2)[6144]; // #6140
                            for (int32_t k_hi_idx_3 = 0; k_hi_idx_3 < 3; k_hi_idx_3 += 1) { // #8002
                                const int32_t k_hi_3 = k_hi_idx_3 + 3; // #6141
                                const int32_t r_off_7 = k_hi_idx_3 * 8; // #6142
                                const Tensor<int32_t, Position::UB> point_94 =
                                    ub_cv_g.slot[0].as<int32_t>()[k_hi_3]; // #6144
                                const int32_t pos0_9 = point_94.load(0); // #6145
                                const int32_t add_690 = k_hi_idx_3 + 9; // #6146
                                const Tensor<int32_t, Position::UB> point_95 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_690]; // #6147
                                const int32_t pos1_9 = point_95.load(0); // #6148
                                const int32_t add_691 = k_hi_idx_3 + 15; // #6149
                                const Tensor<int32_t, Position::UB> point_96 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_691]; // #6150
                                const int32_t pos2_9 = point_96.load(0); // #6151
                                const int32_t add_692 = k_hi_idx_3 + 21; // #6152
                                const Tensor<int32_t, Position::UB> point_97 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_692]; // #6153
                                const int32_t pos3_9 = point_97.load(0); // #6154
                                const int32_t add_693 = k_hi_idx_3 + 27; // #6155
                                const Tensor<int32_t, Position::UB> point_98 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_693]; // #6156
                                const int32_t pos4_9 = point_98.load(0); // #6157
                                const int32_t add_694 = k_hi_idx_3 + 33; // #6158
                                const Tensor<int32_t, Position::UB> point_99 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_694]; // #6159
                                const int32_t pos5_9 = point_99.load(0); // #6160
                                const int32_t add_695 = k_hi_idx_3 + 39; // #6161
                                const Tensor<int32_t, Position::UB> point_100 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_695]; // #6162
                                const int32_t pos6_7 = point_100.load(0); // #6163
                                const int32_t add_696 = k_hi_idx_3 + 45; // #6164
                                const Tensor<int32_t, Position::UB> point_101 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_696]; // #6165
                                const int32_t pos7_7 = point_101.load(0); // #6166
                                const Tensor<bfloat16_t, Position::UB> view_509 =
                                    ub_work.get(gu_s_carry_2)[((24 + r_off_7) * 256)]; // #6170
                                const GMTensor<bfloat16_t> view_510 = sorted_output[(pos0_9 * 256)]; // #6173
                                gm_to_ub_pad(view_509, view_510, 1, 512, 0, 0, false, 0, 4); // #6174
                                const Tensor<bfloat16_t, Position::UB> view_511 =
                                    ub_work.get(gu_s_carry_2)[((24 + (r_off_7 + 1)) * 256)]; // #6168 #6178
                                const GMTensor<bfloat16_t> view_512 = sorted_output[(pos1_9 * 256)]; // #6181
                                gm_to_ub_pad(view_511, view_512, 1, 512, 0, 0, false, 0, 4); // #6182
                                const Tensor<bfloat16_t, Position::UB> view_513 =
                                    ub_work.get(gu_s_carry_2)[((24 + (r_off_7 + 2)) * 256)]; // #6176 #6186
                                const GMTensor<bfloat16_t> view_514 = sorted_output[(pos2_9 * 256)]; // #6189
                                gm_to_ub_pad(view_513, view_514, 1, 512, 0, 0, false, 0, 4); // #6190
                                const Tensor<bfloat16_t, Position::UB> view_515 =
                                    ub_work.get(gu_s_carry_2)[((24 + (r_off_7 + 3)) * 256)]; // #6184 #6194
                                const GMTensor<bfloat16_t> view_516 = sorted_output[(pos3_9 * 256)]; // #6197
                                gm_to_ub_pad(view_515, view_516, 1, 512, 0, 0, false, 0, 4); // #6198
                                const Tensor<bfloat16_t, Position::UB> view_517 =
                                    ub_work.get(gu_s_carry_2)[((24 + (r_off_7 + 4)) * 256)]; // #6192 #6202
                                const GMTensor<bfloat16_t> view_518 = sorted_output[(pos4_9 * 256)]; // #6205
                                gm_to_ub_pad(view_517, view_518, 1, 512, 0, 0, false, 0, 4); // #6206
                                const Tensor<bfloat16_t, Position::UB> view_519 =
                                    ub_work.get(gu_s_carry_2)[((24 + (r_off_7 + 5)) * 256)]; // #6200 #6210
                                const GMTensor<bfloat16_t> view_520 = sorted_output[(pos5_9 * 256)]; // #6213
                                gm_to_ub_pad(view_519, view_520, 1, 512, 0, 0, false, 0, 4); // #6214
                                const Tensor<bfloat16_t, Position::UB> view_521 =
                                    ub_work.get(gu_s_carry_2)[((24 + (r_off_7 + 6)) * 256)]; // #6208 #6218
                                const GMTensor<bfloat16_t> view_522 = sorted_output[(pos6_7 * 256)]; // #6221
                                gm_to_ub_pad(view_521, view_522, 1, 512, 0, 0, false, 0, 4); // #6222
                                const Tensor<bfloat16_t, Position::UB> view_523 =
                                    ub_work.get(gu_s_carry_2)[((24 + (r_off_7 + 7)) * 256)]; // #6216 #6226
                                const GMTensor<bfloat16_t> view_524 = sorted_output[(pos7_7 * 256)]; // #6229
                                gm_to_ub_pad(view_523, view_524, 1, 512, 0, 0, false, 0, 4); // #6230
                            }
                            ev_gu_ready.set(); // #6233
                            const int32_t sub_487 = n_full_w_1 - 1; // #6234
                            int32_t gu_s_11_state = gu_s_carry_2; // #8003
                            int32_t h_s_11_state = h_s_carry_2; // #8004
                            for (int32_t c_i_1 = 0; c_i_1 < sub_487; c_i_1 += 1) { // #8011
                                const int32_t gu_s_carry_3 = (int32_t)(gu_s_11_state); // #8005
                                const int32_t h_s_carry_3 = (int32_t)(h_s_11_state); // #8006
                                const Tensor<bfloat16_t, Position::UB> slot_592 =
                                    ub_work.get((gu_s_carry_3 + 1)); // #6235 #6236
                                const int32_t mul_110 = ((c_i_1 + 1) * 8) * 6; // #6237 #6238 #6239
                                ev_gu_valid.wait(); // #6240
                                const Tensor<bfloat16_t, Position::UB> y_in0_7 =
                                    ub_work.get((gu_s_carry_3 + 1)); // #6241
                                for (int32_t k_lo_4 = 0; k_lo_4 < 3; k_lo_4 += 1) { // #8007
                                    const int32_t r_off_8 = k_lo_4 * 8; // #6242
                                    const int32_t add_724 = mul_110 + k_lo_4; // #6244
                                    const Tensor<int32_t, Position::UB> point_102 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_724]; // #6245
                                    const int32_t pos0_10 = point_102.load(0); // #6246
                                    const int32_t add_726 = (mul_110 + 6) + k_lo_4; // #6247 #6248
                                    const Tensor<int32_t, Position::UB> point_103 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_726]; // #6249
                                    const int32_t pos1_10 = point_103.load(0); // #6250
                                    const int32_t add_728 = (mul_110 + 12) + k_lo_4; // #6251 #6252
                                    const Tensor<int32_t, Position::UB> point_104 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_728]; // #6253
                                    const int32_t pos2_10 = point_104.load(0); // #6254
                                    const int32_t add_730 = (mul_110 + 18) + k_lo_4; // #6255 #6256
                                    const Tensor<int32_t, Position::UB> point_105 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_730]; // #6257
                                    const int32_t pos3_10 = point_105.load(0); // #6258
                                    const int32_t add_732 = (mul_110 + 24) + k_lo_4; // #6259 #6260
                                    const Tensor<int32_t, Position::UB> point_106 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_732]; // #6261
                                    const int32_t pos4_10 = point_106.load(0); // #6262
                                    const int32_t add_734 = (mul_110 + 30) + k_lo_4; // #6263 #6264
                                    const Tensor<int32_t, Position::UB> point_107 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_734]; // #6265
                                    const int32_t pos5_10 = point_107.load(0); // #6266
                                    const int32_t add_736 = (mul_110 + 36) + k_lo_4; // #6267 #6268
                                    const Tensor<int32_t, Position::UB> point_108 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_736]; // #6269
                                    const int32_t pos6_8 = point_108.load(0); // #6270
                                    const int32_t add_738 = (mul_110 + 42) + k_lo_4; // #6271 #6272
                                    const Tensor<int32_t, Position::UB> point_109 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_738]; // #6273
                                    const int32_t pos7_8 = point_109.load(0); // #6274
                                    const Tensor<bfloat16_t, Position::UB> view_525 =
                                        ub_work.get((gu_s_carry_3 + 1))[(r_off_8 * 256)]; // #6278
                                    const GMTensor<bfloat16_t> view_526 = sorted_output[(pos0_10 * 256)]; // #6281
                                    gm_to_ub_pad(view_525, view_526, 1, 512, 0, 0, false, 0, 4); // #6282
                                    const Tensor<bfloat16_t, Position::UB> view_527 =
                                        ub_work.get((gu_s_carry_3 + 1))[((r_off_8 + 1) * 256)]; // #6276 #6286
                                    const GMTensor<bfloat16_t> view_528 = sorted_output[(pos1_10 * 256)]; // #6289
                                    gm_to_ub_pad(view_527, view_528, 1, 512, 0, 0, false, 0, 4); // #6290
                                    const Tensor<bfloat16_t, Position::UB> view_529 =
                                        ub_work.get((gu_s_carry_3 + 1))[((r_off_8 + 2) * 256)]; // #6284 #6294
                                    const GMTensor<bfloat16_t> view_530 = sorted_output[(pos2_10 * 256)]; // #6297
                                    gm_to_ub_pad(view_529, view_530, 1, 512, 0, 0, false, 0, 4); // #6298
                                    const Tensor<bfloat16_t, Position::UB> view_531 =
                                        ub_work.get((gu_s_carry_3 + 1))[((r_off_8 + 3) * 256)]; // #6292 #6302
                                    const GMTensor<bfloat16_t> view_532 = sorted_output[(pos3_10 * 256)]; // #6305
                                    gm_to_ub_pad(view_531, view_532, 1, 512, 0, 0, false, 0, 4); // #6306
                                    const Tensor<bfloat16_t, Position::UB> view_533 =
                                        ub_work.get((gu_s_carry_3 + 1))[((r_off_8 + 4) * 256)]; // #6300 #6310
                                    const GMTensor<bfloat16_t> view_534 = sorted_output[(pos4_10 * 256)]; // #6313
                                    gm_to_ub_pad(view_533, view_534, 1, 512, 0, 0, false, 0, 4); // #6314
                                    const Tensor<bfloat16_t, Position::UB> view_535 =
                                        ub_work.get((gu_s_carry_3 + 1))[((r_off_8 + 5) * 256)]; // #6308 #6318
                                    const GMTensor<bfloat16_t> view_536 = sorted_output[(pos5_10 * 256)]; // #6321
                                    gm_to_ub_pad(view_535, view_536, 1, 512, 0, 0, false, 0, 4); // #6322
                                    const Tensor<bfloat16_t, Position::UB> view_537 =
                                        ub_work.get((gu_s_carry_3 + 1))[((r_off_8 + 6) * 256)]; // #6316 #6326
                                    const GMTensor<bfloat16_t> view_538 = sorted_output[(pos6_8 * 256)]; // #6329
                                    gm_to_ub_pad(view_537, view_538, 1, 512, 0, 0, false, 0, 4); // #6330
                                    const Tensor<bfloat16_t, Position::UB> view_539 =
                                        ub_work.get((gu_s_carry_3 + 1))[((r_off_8 + 7) * 256)]; // #6324 #6334
                                    const GMTensor<bfloat16_t> view_540 = sorted_output[(pos7_8 * 256)]; // #6337
                                    gm_to_ub_pad(view_539, view_540, 1, 512, 0, 0, false, 0, 4); // #6338
                                }
                                const Tensor<bfloat16_t, Position::UB> y_in1_7 =
                                    ub_work.get((gu_s_carry_3 + 1))[6144]; // #6341
                                for (int32_t k_hi_idx_4 = 0; k_hi_idx_4 < 3; k_hi_idx_4 += 1) { // #8008
                                    const int32_t k_hi_4 = k_hi_idx_4 + 3; // #6342
                                    const int32_t r_off_9 = k_hi_idx_4 * 8; // #6343
                                    const int32_t add_764 = mul_110 + k_hi_4; // #6345
                                    const Tensor<int32_t, Position::UB> point_110 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_764]; // #6346
                                    const int32_t pos0_11 = point_110.load(0); // #6347
                                    const int32_t add_766 = (mul_110 + 6) + k_hi_4; // #6348 #6349
                                    const Tensor<int32_t, Position::UB> point_111 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_766]; // #6350
                                    const int32_t pos1_11 = point_111.load(0); // #6351
                                    const int32_t add_768 = (mul_110 + 12) + k_hi_4; // #6352 #6353
                                    const Tensor<int32_t, Position::UB> point_112 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_768]; // #6354
                                    const int32_t pos2_11 = point_112.load(0); // #6355
                                    const int32_t add_770 = (mul_110 + 18) + k_hi_4; // #6356 #6357
                                    const Tensor<int32_t, Position::UB> point_113 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_770]; // #6358
                                    const int32_t pos3_11 = point_113.load(0); // #6359
                                    const int32_t add_772 = (mul_110 + 24) + k_hi_4; // #6360 #6361
                                    const Tensor<int32_t, Position::UB> point_114 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_772]; // #6362
                                    const int32_t pos4_11 = point_114.load(0); // #6363
                                    const int32_t add_774 = (mul_110 + 30) + k_hi_4; // #6364 #6365
                                    const Tensor<int32_t, Position::UB> point_115 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_774]; // #6366
                                    const int32_t pos5_11 = point_115.load(0); // #6367
                                    const int32_t add_776 = (mul_110 + 36) + k_hi_4; // #6368 #6369
                                    const Tensor<int32_t, Position::UB> point_116 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_776]; // #6370
                                    const int32_t pos6_9 = point_116.load(0); // #6371
                                    const int32_t add_778 = (mul_110 + 42) + k_hi_4; // #6372 #6373
                                    const Tensor<int32_t, Position::UB> point_117 =
                                        ub_cv_g.slot[0].as<int32_t>()[add_778]; // #6374
                                    const int32_t pos7_9 = point_117.load(0); // #6375
                                    const Tensor<bfloat16_t, Position::UB> view_541 =
                                        ub_work.get((gu_s_carry_3 + 1))[((24 + r_off_9) * 256)]; // #6379
                                    const GMTensor<bfloat16_t> view_542 = sorted_output[(pos0_11 * 256)]; // #6382
                                    gm_to_ub_pad(view_541, view_542, 1, 512, 0, 0, false, 0, 4); // #6383
                                    const Tensor<bfloat16_t, Position::UB> view_543 =
                                        ub_work.get((gu_s_carry_3 + 1))[((24 + (r_off_9 + 1)) * 256)]; // #6377 #6387
                                    const GMTensor<bfloat16_t> view_544 = sorted_output[(pos1_11 * 256)]; // #6390
                                    gm_to_ub_pad(view_543, view_544, 1, 512, 0, 0, false, 0, 4); // #6391
                                    const Tensor<bfloat16_t, Position::UB> view_545 =
                                        ub_work.get((gu_s_carry_3 + 1))[((24 + (r_off_9 + 2)) * 256)]; // #6385 #6395
                                    const GMTensor<bfloat16_t> view_546 = sorted_output[(pos2_11 * 256)]; // #6398
                                    gm_to_ub_pad(view_545, view_546, 1, 512, 0, 0, false, 0, 4); // #6399
                                    const Tensor<bfloat16_t, Position::UB> view_547 =
                                        ub_work.get((gu_s_carry_3 + 1))[((24 + (r_off_9 + 3)) * 256)]; // #6393 #6403
                                    const GMTensor<bfloat16_t> view_548 = sorted_output[(pos3_11 * 256)]; // #6406
                                    gm_to_ub_pad(view_547, view_548, 1, 512, 0, 0, false, 0, 4); // #6407
                                    const Tensor<bfloat16_t, Position::UB> view_549 =
                                        ub_work.get((gu_s_carry_3 + 1))[((24 + (r_off_9 + 4)) * 256)]; // #6401 #6411
                                    const GMTensor<bfloat16_t> view_550 = sorted_output[(pos4_11 * 256)]; // #6414
                                    gm_to_ub_pad(view_549, view_550, 1, 512, 0, 0, false, 0, 4); // #6415
                                    const Tensor<bfloat16_t, Position::UB> view_551 =
                                        ub_work.get((gu_s_carry_3 + 1))[((24 + (r_off_9 + 5)) * 256)]; // #6409 #6419
                                    const GMTensor<bfloat16_t> view_552 = sorted_output[(pos5_11 * 256)]; // #6422
                                    gm_to_ub_pad(view_551, view_552, 1, 512, 0, 0, false, 0, 4); // #6423
                                    const Tensor<bfloat16_t, Position::UB> view_553 =
                                        ub_work.get((gu_s_carry_3 + 1))[((24 + (r_off_9 + 6)) * 256)]; // #6417 #6427
                                    const GMTensor<bfloat16_t> view_554 = sorted_output[(pos6_9 * 256)]; // #6430
                                    gm_to_ub_pad(view_553, view_554, 1, 512, 0, 0, false, 0, 4); // #6431
                                    const Tensor<bfloat16_t, Position::UB> view_555 =
                                        ub_work.get((gu_s_carry_3 + 1))[((24 + (r_off_9 + 7)) * 256)]; // #6425 #6435
                                    const GMTensor<bfloat16_t> view_556 = sorted_output[(pos7_9 * 256)]; // #6438
                                    gm_to_ub_pad(view_555, view_556, 1, 512, 0, 0, false, 0, 4); // #6439
                                }
                                ev_gu_ready.set(); // #6442
                                const int32_t c_cl_1 = c_i_1 & 127; // #6443
                                const Tensor<bfloat16_t, Position::UB> slot_593 = ub_work.get(gu_s_carry_3); // #6444
                                const Tensor<float, Position::UB> view_557 =
                                    ub_cv_u.slot[0].as<float>()[(c_cl_1 * 48)]; // #6445
                                const int32_t add_803 = w_s0_1 + (c_i_1 * 8); // #6446 #6447
                                const Tensor<bfloat16_t, Position::UB> y_in0_8 = ub_work.get(gu_s_carry_3); // #6448
                                const Tensor<bfloat16_t, Position::UB> y_in1_8 =
                                    ub_work.get(gu_s_carry_3)[6144]; // #6449
                                const Tensor<bfloat16_t, Position::UB> slot_594 = ub_h_bf16.get(h_s_carry_3); // #6450
                                const Tensor<bfloat16_t, Position::UB> out_slot_5 = ub_h_bf16.get(h_s_carry_3); // #6451
                                ev_gu_ready.wait(); // #6452
                                ev_h_valid.wait(); // #6453
                                local_moe_ffn_bf16_detail::vf_unpermute_8x6_batch_1(
                                    y_in0_8.ptr(), y_in1_8.ptr(), view_557.ptr(), out_slot_5.ptr()); // #6454
                                ev_gu_valid.set(); // #6455
                                ev_h_ready.set(); // #6456
                                ev_h_ready.wait(); // #6457
                                const GMTensor<bfloat16_t> view_558 =
                                    out_routed[((add_803 * H_dhead) + h_col_off_2)]; // #6462
                                const int32_t sub_522 = H + -1; // #6463
                                ub_to_gm_pad(
                                    view_558, out_slot_5, 8, 512, 0, (sub_522 * 256) * 2, 4); // #6464 #8063 #6465
                                ev_h_valid.set(); // #6466
                                const int32_t h_s_10 = h_s_carry_3 + 1; // #6467
                                gu_s_11_state = gu_s_carry_3 + 1; // #6468 #8009
                                h_s_11_state = h_s_10; // #8010
                            }
                            const int32_t gu_s_11 = (int32_t)(gu_s_11_state); // #8012
                            const int32_t h_s_11 = (int32_t)(h_s_11_state); // #8013
                            const int32_t last_c_1 = n_full_w_1 - 1; // #6471
                            const int32_t last_cl_1 = last_c_1 & 127; // #6472
                            const Tensor<bfloat16_t, Position::UB> slot_595 = ub_work.get(gu_s_11); // #6473
                            const Tensor<float, Position::UB> view_559 =
                                ub_cv_u.slot[0].as<float>()[(last_cl_1 * 48)]; // #6474
                            const int32_t add_806 = w_s0_1 + (last_c_1 * 8); // #6475 #6476
                            const Tensor<bfloat16_t, Position::UB> y_in0_9 = ub_work.get(gu_s_11); // #6477
                            const Tensor<bfloat16_t, Position::UB> y_in1_9 = ub_work.get(gu_s_11)[6144]; // #6478
                            const Tensor<bfloat16_t, Position::UB> slot_596 = ub_h_bf16.get(h_s_11); // #6479
                            const Tensor<bfloat16_t, Position::UB> out_slot_6 = ub_h_bf16.get(h_s_11); // #6480
                            ev_gu_ready.wait(); // #6481
                            ev_h_valid.wait(); // #6482
                            local_moe_ffn_bf16_detail::vf_unpermute_8x6_batch_1(
                                y_in0_9.ptr(), y_in1_9.ptr(), view_559.ptr(), out_slot_6.ptr()); // #6483
                            ev_gu_valid.set(); // #6484
                            ev_h_ready.set(); // #6485
                            ev_h_ready.wait(); // #6486
                            const GMTensor<bfloat16_t> view_560 =
                                out_routed[((add_806 * H_dhead) + h_col_off_2)]; // #6491
                            const int32_t sub_525 = H + -1; // #6492
                            ub_to_gm_pad(view_560, out_slot_6, 8, 512, 0, (sub_525 * 256) * 2, 4); // #6493 #8064 #6494
                            ev_h_valid.set(); // #6495
                            const int32_t h_s_12 = h_s_11 + 1; // #6496
                            gu_s_13_state = gu_s_11 + 1; // #6497 #8014
                            h_s_13_state = h_s_12; // #8015
                        } else {
                            gu_s_13_state = gu_s_carry_2; // #8016
                            h_s_13_state = h_s_carry_2; // #8017
                        }
                        const int32_t gu_s_13 = (int32_t)(gu_s_13_state); // #8018
                        const int32_t h_s_13 = (int32_t)(h_s_13_state); // #8019
                        const int32_t mul_115 = n_full_w_1 * 8; // #6501
                        const int32_t rem_w_1 = w_tok_1 & 7; // #6502
                        const bool cmp_185 = rem_w_1 > 0; // #6503
                        int32_t gu_s_15_state = 0; // #8020
                        int32_t h_s_15_state = 0; // #8021
                        if (cmp_185) { // #6604
                            const int32_t tail_cl_1 = n_full_w_1 & 127; // #6504
                            const Tensor<bfloat16_t, Position::UB> slot_597 = ub_work.get(gu_s_13); // #6505
                            const Tensor<float, Position::UB> view_561 =
                                ub_cv_u.slot[0].as<float>()[(tail_cl_1 * 48)]; // #6506
                            const int32_t add_809 = w_s0_1 + mul_115; // #6508
                            const int32_t mul_118 = mul_115 * 6; // #6510
                            const Tensor<bfloat16_t, Position::UB> slot_598 = ub_h_bf16.get(h_s_13); // #6511
                            const Tensor<bfloat16_t, Position::UB> out_slot_7 = ub_h_bf16.get(h_s_13); // #6512
                            ev_gu_valid.wait(); // #6513
                            for (int32_t t_i_2 = 0; t_i_2 < rem_w_1; t_i_2 += 1) { // #8022
                                const int32_t mul_119 = t_i_2 * 6; // #6514
                                const int32_t mb_2 = mul_118 + mul_119; // #6515
                                const Tensor<int32_t, Position::UB> point_118 =
                                    ub_cv_g.slot[0].as<int32_t>()[mb_2]; // #6517
                                const int32_t pos0_12 = point_118.load(0); // #6518
                                const int32_t add_810 = mb_2 + 1; // #6519
                                const Tensor<int32_t, Position::UB> point_119 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_810]; // #6520
                                const int32_t pos1_12 = point_119.load(0); // #6521
                                const int32_t add_811 = mb_2 + 2; // #6522
                                const Tensor<int32_t, Position::UB> point_120 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_811]; // #6523
                                const int32_t pos2_12 = point_120.load(0); // #6524
                                const int32_t add_812 = mb_2 + 3; // #6525
                                const Tensor<int32_t, Position::UB> point_121 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_812]; // #6526
                                const int32_t pos3_12 = point_121.load(0); // #6527
                                const int32_t add_813 = mb_2 + 4; // #6528
                                const Tensor<int32_t, Position::UB> point_122 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_813]; // #6529
                                const int32_t pos4_12 = point_122.load(0); // #6530
                                const int32_t add_814 = mb_2 + 5; // #6531
                                const Tensor<int32_t, Position::UB> point_123 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_814]; // #6532
                                const int32_t pos5_12 = point_123.load(0); // #6533
                                const Tensor<bfloat16_t, Position::UB> view_562 =
                                    ub_work.get(gu_s_13)[(mul_119 * 256)]; // #6537
                                const GMTensor<bfloat16_t> view_563 = sorted_output[(pos0_12 * 256)]; // #6540
                                gm_to_ub_pad(view_562, view_563, 1, 512, 0, 0, false, 0, 4); // #6541
                                const Tensor<bfloat16_t, Position::UB> view_564 =
                                    ub_work.get(gu_s_13)[((mul_119 + 1) * 256)]; // #6535 #6545
                                const GMTensor<bfloat16_t> view_565 = sorted_output[(pos1_12 * 256)]; // #6548
                                gm_to_ub_pad(view_564, view_565, 1, 512, 0, 0, false, 0, 4); // #6549
                                const Tensor<bfloat16_t, Position::UB> view_566 =
                                    ub_work.get(gu_s_13)[((mul_119 + 2) * 256)]; // #6543 #6553
                                const GMTensor<bfloat16_t> view_567 = sorted_output[(pos2_12 * 256)]; // #6556
                                gm_to_ub_pad(view_566, view_567, 1, 512, 0, 0, false, 0, 4); // #6557
                                const Tensor<bfloat16_t, Position::UB> view_568 =
                                    ub_work.get(gu_s_13)[((mul_119 + 3) * 256)]; // #6551 #6561
                                const GMTensor<bfloat16_t> view_569 = sorted_output[(pos3_12 * 256)]; // #6564
                                gm_to_ub_pad(view_568, view_569, 1, 512, 0, 0, false, 0, 4); // #6565
                                const Tensor<bfloat16_t, Position::UB> view_570 =
                                    ub_work.get(gu_s_13)[((mul_119 + 4) * 256)]; // #6559 #6569
                                const GMTensor<bfloat16_t> view_571 = sorted_output[(pos4_12 * 256)]; // #6572
                                gm_to_ub_pad(view_570, view_571, 1, 512, 0, 0, false, 0, 4); // #6573
                                const Tensor<bfloat16_t, Position::UB> view_572 =
                                    ub_work.get(gu_s_13)[((mul_119 + 5) * 256)]; // #6567 #6577
                                const GMTensor<bfloat16_t> view_573 = sorted_output[(pos5_12 * 256)]; // #6580
                                gm_to_ub_pad(view_572, view_573, 1, 512, 0, 0, false, 0, 4); // #6581
                            }
                            ev_gu_ready.set(); // #6584
                            ev_gu_ready.wait(); // #6585
                            ev_h_valid.wait(); // #6586
                            local_moe_ffn_bf16_detail::vf_unpermute_tail_batch_1(
                                slot_597.ptr(), view_561.ptr(), out_slot_7.ptr(), (int32_t)(rem_w_1)); // #6587
                            ev_gu_valid.set(); // #6588
                            ev_h_ready.set(); // #6589
                            ev_h_ready.wait(); // #6590
                            const GMTensor<bfloat16_t> view_574 =
                                out_routed[((add_809 * H_dhead) + h_col_off_2)]; // #6595
                            const int32_t sub_540 = H + -1; // #6596
                            ub_to_gm_pad(
                                view_574, out_slot_7, rem_w_1, 512, 0, (sub_540 * 256) * 2, 4); // #6597 #8065 #6598
                            ev_h_valid.set(); // #6599
                            const int32_t h_s_14 = h_s_13 + 1; // #6600
                            gu_s_15_state = gu_s_13 + 1; // #6601 #8023
                            h_s_15_state = h_s_14; // #8024
                        } else {
                            gu_s_15_state = gu_s_13; // #8025
                            h_s_15_state = h_s_13; // #8026
                        }
                        const int32_t gu_s_15 = (int32_t)(gu_s_15_state); // #8027
                        const int32_t h_s_15 = (int32_t)(h_s_15_state); // #8028
                        ev_idx_s2m2.set(); // #6605
                        ev_idx_s2m2.wait(); // #6606
                        ev_work_v2m2.set(); // #6607
                        ev_work_v2m2.wait(); // #6608
                        gu_s_16_state = gu_s_15; // #8029
                        h_s_16_state = h_s_15; // #8030
                    }
                    const int32_t gu_s_16 = (int32_t)(gu_s_16_state); // #8032
                    const int32_t h_s_16 = (int32_t)(h_s_16_state); // #8033
                    gu_ub_slot_8_state = gu_s_16; // #8034
                    h_ub_slot_17_state = h_s_16; // #8035
                }
            }
        }
    }
    WAIT_CUBE<PIPE_S>(0); // #8296
    WAIT_CUBE<PIPE_S>(0); // #8296
    WAIT_CUBE<PIPE_S>(2); // #8296
    WAIT_CUBE<PIPE_S>(2); // #8296
    return; // #8296
}

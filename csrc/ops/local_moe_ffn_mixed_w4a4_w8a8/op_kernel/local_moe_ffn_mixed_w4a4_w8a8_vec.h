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

namespace local_moe_ffn_mixed_w4a4_w8a8_detail {

__simt_vf__ __launch_bounds__(256) inline void simt_mx_route_hist_head(__gm__ int32_t *topk_indices,
    __gm__ int32_t *local_hist, __ubuf__ int32_t *hist_ub, int32_t vid, int32_t V, int32_t h_cur, int32_t E_per_h,
    int32_t Eh_pad, int32_t S_six, int32_t r_s_lo, int32_t n_elems, int32_t H, int32_t VH) {
    const int32_t t = (int32_t)simt::thread_id(); // #1775
    for (int32_t e = t; e < E_per_h; e += 256) { // #14305
        hist_ub[e] = (int32_t)(0); // #1777
    }
    simt::barrier(); // #1780
    const int32_t src_base = (h_cur * S_six) + (r_s_lo * 6); // #1781 #1782 #1783
    for (int32_t i = t; i < n_elems; i += 256) { // #14306
        const int32_t e_id = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
            topk_indices + (src_base + i)); // #1784 #1785
        const int32_t atomic = simt::atomic_add(hist_ub + (e_id), (int32_t)(1)); // #1787
    }
    simt::barrier(); // #1790
    const int32_t dst_base = ((h_cur * V) + vid) * Eh_pad; // #1791 #1792 #1793
    for (int32_t e_1 = t; e_1 < E_per_h; e_1 += 256) { // #14307
        const int32_t val = hist_ub[e_1]; // #1794
        __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
            local_hist + (dst_base + e_1), (int32_t)(val)); // #1795 #1796
    }
    simt::barrier(); // #1799
    simt::threadfence(); // #1800
}

__simt_vf__ __launch_bounds__(64) inline void simt_mx_route_scan1(__gm__ int32_t *local_hist, __gm__ int32_t *core_base,
    __gm__ int32_t *expert_counts, int32_t vid, int32_t V, int32_t H, int32_t E_per_h, int32_t Eh_pad, int32_t VH) {
    const int32_t t = (int32_t)simt::thread_id(); // #3044
    const int32_t lane = t & 15; // #3045
    const int32_t grp = t >> 4; // #3046
    const int32_t idiv_3 = Eh_pad / 16; // #16930
    const int32_t idiv_4 = Eh_pad % 16; // #16931
    const bool idiv_5 = idiv_4 != 0; // #16932
    const bool idiv_6 = Eh_pad < 0; // #16933
    const bool idiv_8 = idiv_6 != false; // #16935
    const bool idiv_9 = idiv_5 && idiv_8; // #16936
    const int32_t idiv_10 = (idiv_9) ? (1) : (0); // #16937
    const int32_t n_ec = idiv_3 - idiv_10; // #3047
    const int32_t total_ck = H * n_ec; // #3048
    const int32_t ck_stride = 4 * V; // #3049
    const int32_t add = vid + (grp * V); // #3050 #3051
    for (int32_t ck = add; ((ck_stride) > 0 ? ck < total_ck : ck > total_ck); ck += ck_stride) { // #14319
        const int32_t idiv_11 = ck / n_ec; // #16938
        const int32_t idiv_12 = ck % n_ec; // #16939
        const bool idiv_13 = idiv_12 != 0; // #16940
        const bool idiv_14 = ck < 0; // #16941
        const bool idiv_15 = n_ec < 0; // #16942
        const bool idiv_16 = idiv_14 != idiv_15; // #16943
        const bool idiv_17 = idiv_13 && idiv_16; // #16944
        const int32_t idiv_18 = (idiv_17) ? (1) : (0); // #16945
        const int32_t h = idiv_11 - idiv_18; // #3052
        const int32_t e_blk = (ck - (h * n_ec)) * 16; // #3053 #3054 #3055
        const int32_t e = e_blk + lane; // #3056
        if (e < E_per_h) { // #3057 #3072
            const int32_t h_base = ((h * V) * Eh_pad) + e; // #3059 #3060 #3061
            int32_t acc_2_state = 0; // #14314
            for (int32_t v = 0; v < V; v += 1) { // #14317
                const int32_t acc_carry = (int32_t)(acc_2_state); // #14315
                const int32_t idx = h_base + (v * Eh_pad); // #3062 #3063
                const int32_t cnt = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    local_hist + (idx)); // #3064
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    core_base + (idx), (int32_t)(acc_carry)); // #3065
                acc_2_state = acc_carry + cnt; // #3066 #14316
            }
            const int32_t acc_2 = (int32_t)(acc_2_state); // #14318
            __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                expert_counts + ((h * Eh_pad) + e), (int32_t)(acc_2)); // #3069 #3070 #3071
        }
    }
    simt::threadfence(); // #3075
}

__simt_vf__ __launch_bounds__(256) inline void simt_mx_route_sched(__gm__ int32_t *expert_counts,
    __gm__ int32_t *expert_offsets, __gm__ int32_t *tile_base_ws, __gm__ int32_t *tile_sched, int32_t vid, int32_t V,
    int32_t H, int32_t E_per_h, int32_t Eh_pad, int32_t T_cap) {
    const int32_t t = (int32_t)simt::thread_id(); // #4077
    const int32_t total_fe = H * E_per_h; // #4078
    for (int32_t fe = vid; ((V) > 0 ? fe < total_fe : fe > total_fe); fe += V) { // #14325
        const int32_t idiv_19 = fe / E_per_h; // #16946
        const int32_t idiv_20 = fe % E_per_h; // #16947
        const bool idiv_21 = idiv_20 != 0; // #16948
        const bool idiv_22 = fe < 0; // #16949
        const bool idiv_23 = E_per_h < 0; // #16950
        const bool idiv_24 = idiv_22 != idiv_23; // #16951
        const bool idiv_25 = idiv_21 && idiv_24; // #16952
        const int32_t idiv_26 = (idiv_25) ? (1) : (0); // #16953
        const int32_t h_fe = idiv_19 - idiv_26; // #4079
        const int32_t e_fe = fe - (h_fe * E_per_h); // #4080 #4081
        const int32_t idx_fe = (h_fe * Eh_pad) + e_fe; // #4082 #4083
        const int32_t cnt_fe = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
            expert_counts + (idx_fe)); // #4084
        if (cnt_fe > 0) { // #4085 #4111
            const int32_t base_fe = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                expert_offsets + (idx_fe)); // #4086
            const int32_t tbase_fe = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                tile_base_ws + (idx_fe)); // #4087
            const int32_t sub = (cnt_fe + 256) - 1; // #4088 #4089
            const int32_t idiv_27 = sub / 256; // #16954
            const int32_t idiv_28 = sub % 256; // #16955
            const bool idiv_29 = idiv_28 != 0; // #16956
            const bool idiv_30 = sub < 0; // #16957
            const bool idiv_32 = idiv_30 != false; // #16959
            const bool idiv_33 = idiv_29 && idiv_32; // #16960
            const int32_t idiv_34 = (idiv_33) ? (1) : (0); // #16961
            const int32_t n_t_fe = idiv_27 - idiv_34; // #4090
            for (int32_t t_step = t; t_step < n_t_fe; t_step += 256) { // #14324
                const int32_t m_off = t_step * 256; // #4091
                const int32_t rem_m = cnt_fe - m_off; // #4092
                const bool cmp_1 = rem_m < 256; // #4094
                int32_t vm_1_state = 0; // #14320
                if (cmp_1) { // #4097
                    vm_1_state = rem_m; // #14321
                } else {
                    vm_1_state = 256; // #14322
                }
                const int32_t vm_1 = (int32_t)(vm_1_state); // #14323
                const int32_t ts4 = (tbase_fe + t_step) * 4; // #4098 #4099
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    tile_sched + (ts4), (int32_t)(fe)); // #4101
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    tile_sched + (ts4 + 1), (int32_t)(h_fe)); // #4102 #4103
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    tile_sched + (ts4 + 2), (int32_t)(base_fe + m_off)); // #4104 #4105 #4106
                __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                    tile_sched + (ts4 + 3), (int32_t)(vm_1)); // #4107 #4108
            }
        }
    }
    simt::threadfence(); // #4114
}

__simt_vf__ __launch_bounds__(256) inline void simt_mx_route_scatter_head(__gm__ int32_t *topk_indices,
    __gm__ int32_t *core_base, __gm__ int32_t *expert_offsets, __gm__ int32_t *row_to_sorted_pos,
    __gm__ int32_t *sorted_token_row, __ubuf__ int32_t *cur_ub, int32_t vid, int32_t V, int32_t h_scat, int32_t H,
    int32_t E_per_h, int32_t Eh_pad, int32_t S_six, int32_t S_pad_six, int32_t r_s_lo, int32_t n_elems, int32_t VH,
    int32_t N_cap) {
    const int32_t t = (int32_t)simt::thread_id(); // #4119
    if (n_elems > 0) { // #4120 #4154
        const int32_t cb_base = ((h_scat * V) + vid) * Eh_pad; // #4121 #4122 #4123
        const int32_t eo_base = h_scat * Eh_pad; // #4124
        for (int32_t e = t; e < E_per_h; e += 256) { // #14326
            const int32_t c_val = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                core_base + (cb_base + e)); // #4125 #4126
            const int32_t o_val = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                expert_offsets + (eo_base + e)); // #4127 #4128
            cur_ub[e] = (int32_t)(c_val + o_val); // #4129 #4130
        }
        simt::barrier(); // #4133
        const int32_t mul_2 = r_s_lo * 6; // #4135
        const int32_t src_base = (h_scat * S_six) + mul_2; // #4134 #4136
        const int32_t r2s_base = (h_scat * S_pad_six) + mul_2; // #4137 #4139
        for (int32_t i = t; i < n_elems; i += 256) { // #14327
            const int32_t e_id = simt::ldg<LD_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                topk_indices + (src_base + i)); // #4140 #4141
            const int32_t pos = simt::atomic_add(cur_ub + (e_id), (int32_t)(1)); // #4143
            const int32_t row_id = ((r_s_lo + (i / 6)) * H) + h_scat; // #4144 #4145 #4146 #4147
            __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                row_to_sorted_pos + (r2s_base + i), (int32_t)(pos)); // #4148 #4149
            __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(
                sorted_token_row + (pos), (int32_t)(row_id)); // #4150
        }
        simt::barrier(); // #4153
    }
    simt::threadfence(); // #4155
}

__aicore__ inline void vf_mx_quant_bf16_to_mxfp8_256(
    __ubuf__ bfloat16_t *src_bf16, __ubuf__ uint16_t *dst_q_u16, __ubuf__ uint8_t *dst_s, int32_t n_rows) {
    __VEC_SCOPE__ {
        if (n_rows > 0) { // #1371 #1470
            const int32_t rows = Min(Max(n_rows, 1), 48); // #1372 #1373
            vector_u16 c_7fff; // #12115
            vbr(c_7fff, (uint16_t)((uint16_t)(32767))); // #12116
            vector_u32 c_254; // #12117
            vbr(c_254, (uint32_t)(254U)); // #12118
            vector_bool m_vl8_bf = pset_b16(PAT_ALL); // #12119
            uint32_t m_vl8_bf_count = 8U; // #12120
            m_vl8_bf = plt_b16((uint32_t &)m_vl8_bf_count, POST_UPDATE); // #12121
            vector_bool m_lo1 = pset_b32(PAT_VL1); // #12122
            vector_u32 arange; // #12123
            vci((vector_s32 &)arange, (int32_t)(0), INC_ORDER); // #12124
            vector_u32 idx_div16; // #12125
            vshrs(idx_div16, arange, 4, pset_b8(PAT_ALL), MODE_ZEROING); // #12126
            vector_align s_state; // #12127
            __ubuf__ uint8_t *s_cur = dst_s; // #12128
            for (uint16_t r = 0; r < rows; r += 1) { // #14304
                const int32_t in_off = r * 256; // #1383
                const int32_t out_off = r * 128; // #1384
                vector_bf16 x0; // #12129
                vlds(x0, (__ubuf__ bfloat16_t *)(src_bf16 + (in_off)), 0, NORM); // #12130
                vector_u16 &reinterpret = (vector_u16 &)x0; // #12131
                vector_u16 bitwise_and; // #12132
                vand(bitwise_and, reinterpret, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING); // #12133
                vector_u16 cgmax; // #12134
                vcgmax(cgmax, bitwise_and, pset_b8(PAT_ALL), MODE_ZEROING); // #12135
                vector_bf16 &cg0 = (vector_bf16 &)cgmax; // #16874
                vector_f32 cast; // #12139
                vcvt(cast, cg0, m_vl8_bf, PART_EVEN, MODE_ZEROING); // #12140
                vector_f32 cast_1; // #12141
                vcvt(cast_1, cg0, m_vl8_bf, PART_ODD, MODE_ZEROING); // #12142
                vector_f32 vm0; // #12143
                vmax(vm0, cast, cast_1, pset_b8(PAT_ALL), MODE_ZEROING); // #12144
                vector_f32 mul; // #12145
                vmuls(mul, vm0, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING); // #12146
                vector_u32 &reinterpret_1 = (vector_u32 &)mul; // #12147
                vector_u32 add; // #12148
                vadds(add, reinterpret_1, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #12149
                vector_u32 shift_right; // #12150
                vshrs(shift_right, add, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12151
                vector_u32 max_1; // #12152
                vmaxs(max_1, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #12153
                vector_u32 e0; // #12154
                vmins(e0, max_1, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #12155
                vector_u32 sub; // #12156
                vsub(sub, c_254, e0, pset_b8(PAT_ALL), MODE_ZEROING); // #12157
                vector_u32 shift_left; // #12158
                vshls(shift_left, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12159
                vector_f32 &reinterpret_2 = (vector_f32 &)shift_left; // #12160
                vector_f32 inv0; // #12161
                vselr((vector_u32 &)inv0, (vector_u32 &)reinterpret_2, (vector_u32 &)idx_div16); // #12162
                vector_f32 cast_2; // #12163
                vcvt(cast_2, x0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #12164
                vector_f32 mul_1; // #12165
                vmul(mul_1, cast_2, inv0, pset_b8(PAT_ALL), MODE_ZEROING); // #12166
                vector_f8e4m3 cast_3; // #12167
                vcvt(cast_3, mul_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING); // #12168
                vector_u8 &qe0 = (vector_u8 &)cast_3; // #16875
                vector_f32 cast_4; // #12172
                vcvt(cast_4, x0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #12173
                vector_f32 mul_2; // #12174
                vmul(mul_2, cast_4, inv0, pset_b8(PAT_ALL), MODE_ZEROING); // #12175
                vector_f8e4m3 cast_5; // #12176
                vcvt(cast_5, mul_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING); // #12177
                vector_u8 &qo0 = (vector_u8 &)cast_5; // #16876
                vector_u8 bitwise_or; // #12181
                vor(bitwise_or, qe0, qo0, pset_b8(PAT_ALL), MODE_ZEROING); // #12182
                vector_u16 &reinterpret_3 = (vector_u16 &)bitwise_or; // #12183
                vsts((vector_u16 &)reinterpret_3, (__ubuf__ uint16_t *)dst_q_u16, out_off, PK_B32,
                    pset_b8(PAT_ALL)); // #12184
                vector_bf16 x1; // #12185
                vlds(x1, (__ubuf__ bfloat16_t *)(src_bf16 + (in_off + 128)), 0, NORM); // #1420 #12186
                vector_u16 &reinterpret_4 = (vector_u16 &)x1; // #12187
                vector_u16 bitwise_and_1; // #12188
                vand(bitwise_and_1, reinterpret_4, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING); // #12189
                vector_u16 cgmax_1; // #12190
                vcgmax(cgmax_1, bitwise_and_1, pset_b8(PAT_ALL), MODE_ZEROING); // #12191
                vector_bf16 &cg1 = (vector_bf16 &)cgmax_1; // #16877
                vector_f32 cast_6; // #12195
                vcvt(cast_6, cg1, m_vl8_bf, PART_EVEN, MODE_ZEROING); // #12196
                vector_f32 cast_7; // #12197
                vcvt(cast_7, cg1, m_vl8_bf, PART_ODD, MODE_ZEROING); // #12198
                vector_f32 vm1; // #12199
                vmax(vm1, cast_6, cast_7, pset_b8(PAT_ALL), MODE_ZEROING); // #12200
                vector_f32 mul_3; // #12201
                vmuls(mul_3, vm1, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING); // #12202
                vector_u32 &reinterpret_5 = (vector_u32 &)mul_3; // #12203
                vector_u32 add_2; // #12204
                vadds(add_2, reinterpret_5, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #12205
                vector_u32 shift_right_1; // #12206
                vshrs(shift_right_1, add_2, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12207
                vector_u32 max_2; // #12208
                vmaxs(max_2, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #12209
                vector_u32 e1; // #12210
                vmins(e1, max_2, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #12211
                vector_u32 sub_1; // #12212
                vsub(sub_1, c_254, e1, pset_b8(PAT_ALL), MODE_ZEROING); // #12213
                vector_u32 shift_left_1; // #12214
                vshls(shift_left_1, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12215
                vector_f32 &reinterpret_6 = (vector_f32 &)shift_left_1; // #12216
                vector_f32 inv1; // #12217
                vselr((vector_u32 &)inv1, (vector_u32 &)reinterpret_6, (vector_u32 &)idx_div16); // #12218
                vector_f32 cast_8; // #12219
                vcvt(cast_8, x1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #12220
                vector_f32 mul_4; // #12221
                vmul(mul_4, cast_8, inv1, pset_b8(PAT_ALL), MODE_ZEROING); // #12222
                vector_f8e4m3 cast_9; // #12223
                vcvt(cast_9, mul_4, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING); // #12224
                vector_u8 &qe1 = (vector_u8 &)cast_9; // #16878
                vector_f32 cast_10; // #12228
                vcvt(cast_10, x1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #12229
                vector_f32 mul_5; // #12230
                vmul(mul_5, cast_10, inv1, pset_b8(PAT_ALL), MODE_ZEROING); // #12231
                vector_f8e4m3 cast_11; // #12232
                vcvt(cast_11, mul_5, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING); // #12233
                vector_u8 &qo1 = (vector_u8 &)cast_11; // #16879
                vector_u8 bitwise_or_1; // #12237
                vor(bitwise_or_1, qe1, qo1, pset_b8(PAT_ALL), MODE_ZEROING); // #12238
                vector_u16 &reinterpret_7 = (vector_u16 &)bitwise_or_1; // #12239
                vsts((vector_u16 &)reinterpret_7, (__ubuf__ uint16_t *)dst_q_u16, out_off + 64, PK_B32,
                    pset_b8(PAT_ALL)); // #1455 #12240
                vector_u16 pack; // #12241
                vpack(pack, e0, LOWER); // #12242
                vector_u8 e0_u8; // #12243
                vpack(e0_u8, pack, LOWER); // #12244
                vector_u16 pack_1; // #12245
                vpack(pack_1, e1, LOWER); // #12246
                vector_u8 e1_u8; // #12247
                vpack(e1_u8, pack_1, LOWER); // #12248
                vector_u32 &reinterpret_8 = (vector_u32 &)e0_u8; // #12249
                vector_u32 &reinterpret_9 = (vector_u32 &)e1_u8;
                vector_u32 broadcast_13; // #12253
                vdup(broadcast_13, reinterpret_9, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING); // #12254
                vector_u32 e8_u32; // #12255
                vsel(e8_u32, reinterpret_8, broadcast_13, m_lo1); // #12256
                vector_u8 &reinterpret_10 = (vector_u8 &)e8_u32; // #12257
                vstus(s_state, (uint32_t)(8), (vector_u8 &)reinterpret_10, (__ubuf__ uint8_t *&)s_cur,
                    POST_UPDATE); // #12258
            }
            vstas(s_state, (__ubuf__ uint8_t *&)s_cur, (int32_t)(0), POST_UPDATE); // #12259
        }
    }
}

__aicore__ inline void vf_mx_swiglu7_mxfp8_64_pair_half(__ubuf__ bfloat16_t *g_bf16, __ubuf__ bfloat16_t *u_bf16,
    __ubuf__ float *g_f32, __ubuf__ float *u_f32, __ubuf__ float *cg_buf, __ubuf__ float *inv_buf,
    __ubuf__ uint16_t *dst_q_u16, __ubuf__ uint8_t *dst_s, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 64); // #1822
        vector_bool m_vl8_f32 = pset_b32(PAT_VL8); // #12260
        const int32_t idiv_1 = rows + 1; // #16928
        const int32_t ceil_div = idiv_1 / 2; // #1824
        for (uint16_t p = 0; p < ceil_div; p += 1) { // #14308
            const int32_t off_b0 = p * 256; // #1827
            const int32_t off_b1 = off_b0 + 128; // #1828
            const int32_t off_f0 = p * 128; // #1829
            const int32_t off_f1 = off_f0 + 64; // #1830
            vector_bf16 load; // #12261
            vlds(load, (__ubuf__ bfloat16_t *)(g_bf16 + (off_b0)), 0, NORM); // #12262
            vector_bf16 min_; // #12263
            vmins(min_, load, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12264
            vector_bf16 g0; // #12265
            vmaxs(g0, min_, (bfloat16_t)(-47.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12266
            vector_bf16 load_1; // #12267
            vlds(load_1, (__ubuf__ bfloat16_t *)(u_bf16 + (off_b0)), 0, NORM); // #12268
            vector_bf16 min_1; // #12269
            vmins(min_1, load_1, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12270
            vector_bf16 u0; // #12271
            vmaxs(u0, min_1, (bfloat16_t)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12272
            vector_bf16 load_2; // #12273
            vlds(load_2, (__ubuf__ bfloat16_t *)(g_bf16 + (off_b1)), 0, NORM); // #12274
            vector_bf16 min_2; // #12275
            vmins(min_2, load_2, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12276
            vector_bf16 g1; // #12277
            vmaxs(g1, min_2, (bfloat16_t)(-47.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12278
            vector_bf16 load_3; // #12279
            vlds(load_3, (__ubuf__ bfloat16_t *)(u_bf16 + (off_b1)), 0, NORM); // #12280
            vector_bf16 min_3; // #12281
            vmins(min_3, load_3, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12282
            vector_bf16 u1; // #12283
            vmaxs(u1, min_3, (bfloat16_t)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12284
            vector_f32 ge0; // #12285
            vcvt(ge0, g0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #12286
            vector_f32 go0; // #12287
            vcvt(go0, g0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #12288
            vector_f32 ue0; // #12289
            vcvt(ue0, u0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #12290
            vector_f32 uo0; // #12291
            vcvt(uo0, u0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #12292
            vector_f32 ge1; // #12293
            vcvt(ge1, g1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #12294
            vector_f32 go1; // #12295
            vcvt(go1, g1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #12296
            vector_f32 ue1; // #12297
            vcvt(ue1, u1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #12298
            vector_f32 uo1; // #12299
            vcvt(uo1, u1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #12300
            vmadd(ue0, ge0, ge0, pset_b8(PAT_ALL), MODE_ZEROING); // #12301
            vmadd(uo0, go0, go0, pset_b8(PAT_ALL), MODE_ZEROING); // #12302
            vmadd(ue1, ge1, ge1, pset_b8(PAT_ALL), MODE_ZEROING); // #12303
            vmadd(uo1, go1, go1, pset_b8(PAT_ALL), MODE_ZEROING); // #12304
            vector_f32 mul; // #12305
            vmuls(mul, ge0, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING); // #12306
            vector_f32 ee0; // #12307
            vexp(ee0, mul, pset_b8(PAT_ALL), MODE_ZEROING); // #12308
            vector_f32 mul_1; // #12309
            vmuls(mul_1, go0, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING); // #12310
            vector_f32 eo0; // #12311
            vexp(eo0, mul_1, pset_b8(PAT_ALL), MODE_ZEROING); // #12312
            vector_f32 mul_2; // #12313
            vmuls(mul_2, ge1, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING); // #12314
            vector_f32 ee1; // #12315
            vexp(ee1, mul_2, pset_b8(PAT_ALL), MODE_ZEROING); // #12316
            vector_f32 mul_3; // #12317
            vmuls(mul_3, go1, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING); // #12318
            vector_f32 eo1; // #12319
            vexp(eo1, mul_3, pset_b8(PAT_ALL), MODE_ZEROING); // #12320
            vector_f32 add; // #12321
            vadds(add, ee0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12322
            vector_f32 re0; // #12323
            vdiv(re0, ue0, add, pset_b8(PAT_ALL), MODE_ZEROING); // #12324
            vector_f32 add_1; // #12325
            vadds(add_1, eo0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12326
            vector_f32 ro0; // #12327
            vdiv(ro0, uo0, add_1, pset_b8(PAT_ALL), MODE_ZEROING); // #12328
            vector_f32 add_2; // #12329
            vadds(add_2, ee1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12330
            vector_f32 re1; // #12331
            vdiv(re1, ue1, add_2, pset_b8(PAT_ALL), MODE_ZEROING); // #12332
            vector_f32 add_3; // #12333
            vadds(add_3, eo1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12334
            vector_f32 ro1; // #12335
            vdiv(ro1, uo1, add_3, pset_b8(PAT_ALL), MODE_ZEROING); // #12336
            vsts((vector_u32 &)re0, (__ubuf__ uint32_t *)(g_f32 + (off_f0)), 0, NORM_B32, pset_b8(PAT_ALL)); // #12337
            vsts((vector_u32 &)ro0, (__ubuf__ uint32_t *)(u_f32 + (off_f0)), 0, NORM_B32, pset_b8(PAT_ALL)); // #12338
            vsts((vector_u32 &)re1, (__ubuf__ uint32_t *)(g_f32 + (off_f1)), 0, NORM_B32, pset_b8(PAT_ALL)); // #12339
            vsts((vector_u32 &)ro1, (__ubuf__ uint32_t *)(u_f32 + (off_f1)), 0, NORM_B32, pset_b8(PAT_ALL)); // #12340
            vector_f32 abs_; // #12341
            vabs(abs_, re0, pset_b8(PAT_ALL), MODE_ZEROING); // #12342
            vector_f32 abs_1; // #12343
            vabs(abs_1, ro0, pset_b8(PAT_ALL), MODE_ZEROING); // #12344
            vector_f32 max_2; // #12345
            vmax(max_2, abs_, abs_1, pset_b8(PAT_ALL), MODE_ZEROING); // #12346
            vector_f32 cg0; // #12347
            vcgmax(cg0, max_2, pset_b8(PAT_ALL), MODE_ZEROING); // #12348
            vector_f32 abs_2; // #12349
            vabs(abs_2, re1, pset_b8(PAT_ALL), MODE_ZEROING); // #12350
            vector_f32 abs_3; // #12351
            vabs(abs_3, ro1, pset_b8(PAT_ALL), MODE_ZEROING); // #12352
            vector_f32 max_3; // #12353
            vmax(max_3, abs_2, abs_3, pset_b8(PAT_ALL), MODE_ZEROING); // #12354
            vector_f32 cg1; // #12355
            vcgmax(cg1, max_3, pset_b8(PAT_ALL), MODE_ZEROING); // #12356
            const int32_t mul_4 = p * 16; // #1899
            vsts((vector_u32 &)cg0, (__ubuf__ uint32_t *)(cg_buf + (mul_4)), 0, NORM_B32, m_vl8_f32); // #12357
            vsts(
                (vector_u32 &)cg1, (__ubuf__ uint32_t *)(cg_buf + (mul_4 + 8)), 0, NORM_B32, m_vl8_f32); // #1902 #12358
        }
        mem_bar(VST_VLD); // #12359
        vector_u32 c_254; // #12360
        vbr(c_254, (uint32_t)(254U)); // #12361
        vector_f32 l0; // #12362
        vlds(l0, (__ubuf__ float *)cg_buf, 0, NORM); // #12363
        vector_f32 l1; // #12364
        vlds(l1, (__ubuf__ float *)(cg_buf + (64)), 0, NORM); // #12365
        vector_u32 &reinterpret = (vector_u32 &)l0; // #12366
        vector_u32 &reinterpret_1 = (vector_u32 &)l1; // #12367
        vector_u32 deinterleave; // #12368
        vector_u32 deinterleave_1; // #12369
        vdintlv((vector_u32 &)deinterleave, (vector_u32 &)deinterleave_1, (vector_u32 &)reinterpret,
            (vector_u32 &)reinterpret_1); // #12370
        vector_f32 l2; // #12371
        vlds(l2, (__ubuf__ float *)(cg_buf + (128)), 0, NORM); // #12372
        vector_f32 l3; // #12373
        vlds(l3, (__ubuf__ float *)(cg_buf + (192)), 0, NORM); // #12374
        vector_u32 &reinterpret_2 = (vector_u32 &)l2; // #12375
        vector_u32 &reinterpret_3 = (vector_u32 &)l3; // #12376
        vector_u32 deinterleave_2; // #12377
        vector_u32 deinterleave_3; // #12378
        vdintlv((vector_u32 &)deinterleave_2, (vector_u32 &)deinterleave_3, (vector_u32 &)reinterpret_2,
            (vector_u32 &)reinterpret_3); // #12379
        vector_f32 l4; // #12380
        vlds(l4, (__ubuf__ float *)(cg_buf + (256)), 0, NORM); // #12381
        vector_f32 l5; // #12382
        vlds(l5, (__ubuf__ float *)(cg_buf + (320)), 0, NORM); // #12383
        vector_u32 &reinterpret_4 = (vector_u32 &)l4; // #12384
        vector_u32 &reinterpret_5 = (vector_u32 &)l5; // #12385
        vector_u32 deinterleave_4; // #12386
        vector_u32 deinterleave_5; // #12387
        vdintlv((vector_u32 &)deinterleave_4, (vector_u32 &)deinterleave_5, (vector_u32 &)reinterpret_4,
            (vector_u32 &)reinterpret_5); // #12388
        vector_f32 l6; // #12389
        vlds(l6, (__ubuf__ float *)(cg_buf + (384)), 0, NORM); // #12390
        vector_f32 l7; // #12391
        vlds(l7, (__ubuf__ float *)(cg_buf + (448)), 0, NORM); // #12392
        vector_u32 &reinterpret_6 = (vector_u32 &)l6; // #12393
        vector_u32 &reinterpret_7 = (vector_u32 &)l7; // #12394
        vector_u32 deinterleave_6; // #12395
        vector_u32 deinterleave_7; // #12396
        vdintlv((vector_u32 &)deinterleave_6, (vector_u32 &)deinterleave_7, (vector_u32 &)reinterpret_6,
            (vector_u32 &)reinterpret_7); // #12397
        vector_f32 &reinterpret_8 = (vector_f32 &)deinterleave; // #12398
        vector_f32 &reinterpret_9 = (vector_f32 &)deinterleave_1; // #12399
        vector_f32 max_4; // #12400
        vmax(max_4, reinterpret_8, reinterpret_9, pset_b8(PAT_ALL), MODE_ZEROING); // #12401
        vector_f32 vm0; // #12402
        vmuls(vm0, max_4, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING); // #12403
        vector_f32 &reinterpret_10 = (vector_f32 &)deinterleave_2; // #12404
        vector_f32 &reinterpret_11 = (vector_f32 &)deinterleave_3; // #12405
        vector_f32 max_5; // #12406
        vmax(max_5, reinterpret_10, reinterpret_11, pset_b8(PAT_ALL), MODE_ZEROING); // #12407
        vector_f32 vm1; // #12408
        vmuls(vm1, max_5, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING); // #12409
        vector_f32 &reinterpret_12 = (vector_f32 &)deinterleave_4; // #12410
        vector_f32 &reinterpret_13 = (vector_f32 &)deinterleave_5; // #12411
        vector_f32 max_6; // #12412
        vmax(max_6, reinterpret_12, reinterpret_13, pset_b8(PAT_ALL), MODE_ZEROING); // #12413
        vector_f32 vm2; // #12414
        vmuls(vm2, max_6, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING); // #12415
        vector_f32 &reinterpret_14 = (vector_f32 &)deinterleave_6; // #12416
        vector_f32 &reinterpret_15 = (vector_f32 &)deinterleave_7; // #12417
        vector_f32 max_7; // #12418
        vmax(max_7, reinterpret_14, reinterpret_15, pset_b8(PAT_ALL), MODE_ZEROING); // #12419
        vector_f32 vm3; // #12420
        vmuls(vm3, max_7, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING); // #12421
        vector_u32 &reinterpret_16 = (vector_u32 &)vm0; // #12422
        vector_u32 add_5; // #12423
        vadds(add_5, reinterpret_16, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #12424
        vector_u32 shift_right; // #12425
        vshrs(shift_right, add_5, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12426
        vector_u32 max_8; // #12427
        vmaxs(max_8, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #12428
        vector_u32 e0; // #12429
        vmins(e0, max_8, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #12430
        vector_u32 &reinterpret_17 = (vector_u32 &)vm1; // #12431
        vector_u32 add_6; // #12432
        vadds(add_6, reinterpret_17, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #12433
        vector_u32 shift_right_1; // #12434
        vshrs(shift_right_1, add_6, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12435
        vector_u32 max_9; // #12436
        vmaxs(max_9, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #12437
        vector_u32 e1; // #12438
        vmins(e1, max_9, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #12439
        vector_u32 &reinterpret_18 = (vector_u32 &)vm2; // #12440
        vector_u32 add_7; // #12441
        vadds(add_7, reinterpret_18, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #12442
        vector_u32 shift_right_2; // #12443
        vshrs(shift_right_2, add_7, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12444
        vector_u32 max_10; // #12445
        vmaxs(max_10, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #12446
        vector_u32 e2; // #12447
        vmins(e2, max_10, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #12448
        vector_u32 &reinterpret_19 = (vector_u32 &)vm3; // #12449
        vector_u32 add_8; // #12450
        vadds(add_8, reinterpret_19, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #12451
        vector_u32 shift_right_3; // #12452
        vshrs(shift_right_3, add_8, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12453
        vector_u32 max_11; // #12454
        vmaxs(max_11, shift_right_3, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #12455
        vector_u32 e3; // #12456
        vmins(e3, max_11, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #12457
        vector_u32 sub; // #12458
        vsub(sub, c_254, e0, pset_b8(PAT_ALL), MODE_ZEROING); // #12459
        vector_u32 iv0; // #12460
        vshls(iv0, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12461
        vector_u32 sub_1; // #12462
        vsub(sub_1, c_254, e1, pset_b8(PAT_ALL), MODE_ZEROING); // #12463
        vector_u32 iv1; // #12464
        vshls(iv1, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12465
        vector_u32 sub_2; // #12466
        vsub(sub_2, c_254, e2, pset_b8(PAT_ALL), MODE_ZEROING); // #12467
        vector_u32 iv2; // #12468
        vshls(iv2, sub_2, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12469
        vector_u32 sub_3; // #12470
        vsub(sub_3, c_254, e3, pset_b8(PAT_ALL), MODE_ZEROING); // #12471
        vector_u32 iv3; // #12472
        vshls(iv3, sub_3, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12473
        vector_u8 &reinterpret_20 = (vector_u8 &)e0; // #12474
        vsts((vector_u8 &)reinterpret_20, (__ubuf__ uint8_t *)dst_s, 0, PK4_B32, pset_b8(PAT_ALL)); // #12475
        vector_u8 &reinterpret_21 = (vector_u8 &)e1; // #12476
        vsts((vector_u8 &)reinterpret_21, (__ubuf__ uint8_t *)dst_s, 64, PK4_B32, pset_b8(PAT_ALL)); // #12477
        vector_u8 &reinterpret_22 = (vector_u8 &)e2; // #12478
        vsts((vector_u8 &)reinterpret_22, (__ubuf__ uint8_t *)dst_s, 128, PK4_B32, pset_b8(PAT_ALL)); // #12479
        vector_u8 &reinterpret_23 = (vector_u8 &)e3; // #12480
        vsts((vector_u8 &)reinterpret_23, (__ubuf__ uint8_t *)dst_s, 192, PK4_B32, pset_b8(PAT_ALL)); // #12481
        vector_f32 &iv0_f = (vector_f32 &)iv0; // #12482
        vector_f32 &iv1_f = (vector_f32 &)iv1; // #16880
        vector_f32 &iv2_f = (vector_f32 &)iv2; // #16881
        vector_f32 &iv3_f = (vector_f32 &)iv3; // #16882
        vsts((vector_u32 &)iv0_f, (vector_u32 &)iv0_f, (__ubuf__ uint32_t *)inv_buf, 0, INTLV_B32,
            pset_b8(PAT_ALL)); // #12492
        vsts((vector_u32 &)iv1_f, (vector_u32 &)iv1_f, (__ubuf__ uint32_t *)inv_buf, 128, INTLV_B32,
            pset_b8(PAT_ALL)); // #12493
        vsts((vector_u32 &)iv2_f, (vector_u32 &)iv2_f, (__ubuf__ uint32_t *)inv_buf, 256, INTLV_B32,
            pset_b8(PAT_ALL)); // #12494
        vsts((vector_u32 &)iv3_f, (vector_u32 &)iv3_f, (__ubuf__ uint32_t *)inv_buf, 384, INTLV_B32,
            pset_b8(PAT_ALL)); // #12495
        mem_bar(VST_VLD); // #12496
        for (uint16_t p_1 = 0; p_1 < ceil_div; p_1 += 1) { // #14309
            const int32_t mul_6 = p_1 * 16; // #2015
            vector_f32 inv0; // #12497
            vlds(inv0, (__ubuf__ float *)(inv_buf + (mul_6)), 0, E2B_B32); // #12498
            const int32_t mul_7 = mul_6 + 8; // #2017
            vector_f32 inv1; // #12499
            vlds(inv1, (__ubuf__ float *)(inv_buf + (mul_7)), 0, E2B_B32); // #12500
            const int32_t mul_8 = p_1 * 128; // #2019
            vector_f32 load_4; // #12501
            vlds(load_4, (__ubuf__ float *)(g_f32 + (mul_8)), 0, NORM); // #12502
            vector_f32 ve0; // #12503
            vmul(ve0, load_4, inv0, pset_b8(PAT_ALL), MODE_ZEROING); // #12504
            vector_f32 load_5; // #12505
            vlds(load_5, (__ubuf__ float *)(u_f32 + (mul_8)), 0, NORM); // #12506
            vector_f32 vo0; // #12507
            vmul(vo0, load_5, inv0, pset_b8(PAT_ALL), MODE_ZEROING); // #12508
            const int32_t mul_10 = mul_8 + 64; // #2025
            vector_f32 load_6; // #12509
            vlds(load_6, (__ubuf__ float *)(g_f32 + (mul_10)), 0, NORM); // #12510
            vector_f32 ve1; // #12511
            vmul(ve1, load_6, inv1, pset_b8(PAT_ALL), MODE_ZEROING); // #12512
            vector_f32 load_7; // #12513
            vlds(load_7, (__ubuf__ float *)(u_f32 + (mul_10)), 0, NORM); // #12514
            vector_f32 vo1; // #12515
            vmul(vo1, load_7, inv1, pset_b8(PAT_ALL), MODE_ZEROING); // #12516
            vector_f8e4m3 ce0; // #12517
            vcvt(ce0, ve0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING); // #12518
            vector_f8e4m3 co0; // #12519
            vcvt(co0, vo0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING); // #12520
            vector_u8 &reinterpret_24 = (vector_u8 &)ce0; // #16883
            vector_u8 &reinterpret_25 = (vector_u8 &)co0; // #16884
            vector_u8 q0_u8; // #12527
            vor(q0_u8, reinterpret_24, reinterpret_25, pset_b8(PAT_ALL), MODE_ZEROING); // #12528
            vector_u16 &reinterpret_26 = (vector_u16 &)q0_u8; // #16885
            const int32_t mul_12 = p_1 * 256; // #2037
            vsts((vector_u16 &)reinterpret_26, (__ubuf__ uint16_t *)dst_q_u16, mul_12, PK_B32,
                pset_b8(PAT_ALL)); // #12532
            vector_f8e4m3 ce1; // #12533
            vcvt(ce1, ve1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING); // #12534
            vector_f8e4m3 co1; // #12535
            vcvt(co1, vo1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING); // #12536
            vector_u8 &reinterpret_27 = (vector_u8 &)ce1; // #16886
            vector_u8 &reinterpret_28 = (vector_u8 &)co1; // #16887
            vector_u8 q1_u8; // #12543
            vor(q1_u8, reinterpret_27, reinterpret_28, pset_b8(PAT_ALL), MODE_ZEROING); // #12544
            vector_u16 &reinterpret_29 = (vector_u16 &)q1_u8; // #16888
            const int32_t mul_13 = mul_12 + 128; // #2046
            vsts((vector_u16 &)reinterpret_29, (__ubuf__ uint16_t *)dst_q_u16, mul_13, PK_B32,
                pset_b8(PAT_ALL)); // #12548
        }
    }
}

__aicore__ inline void vf_mx_swiglu7_mxfp8_64_pair_half_1(__ubuf__ bfloat16_t *g_bf16, __ubuf__ bfloat16_t *u_bf16,
    __ubuf__ float *g_f32, __ubuf__ float *u_f32, __ubuf__ float *cg_buf, __ubuf__ float *inv_buf,
    __ubuf__ uint16_t *dst_q_u16, __ubuf__ uint8_t *dst_s, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 64); // #2086
        vector_bool m_vl8_f32 = pset_b32(PAT_VL8); // #12549
        const int32_t idiv_2 = rows + 1; // #16929
        const int32_t ceil_div = idiv_2 / 2; // #2088
        for (uint16_t p = 0; p < ceil_div; p += 1) { // #14310
            const int32_t off_b0 = p * 256; // #2091
            const int32_t off_b1 = off_b0 + 128; // #2092
            const int32_t off_f0 = p * 128; // #2093
            const int32_t off_f1 = off_f0 + 64; // #2094
            vector_bf16 load; // #12550
            vlds(load, (__ubuf__ bfloat16_t *)(g_bf16 + (off_b0)), 0, NORM); // #12551
            vector_bf16 min_; // #12552
            vmins(min_, load, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12553
            vector_bf16 g0; // #12554
            vmaxs(g0, min_, (bfloat16_t)(-47.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12555
            vector_bf16 load_1; // #12556
            vlds(load_1, (__ubuf__ bfloat16_t *)(u_bf16 + (off_b0)), 0, NORM); // #12557
            vector_bf16 min_1; // #12558
            vmins(min_1, load_1, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12559
            vector_bf16 u0; // #12560
            vmaxs(u0, min_1, (bfloat16_t)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12561
            vector_bf16 load_2; // #12562
            vlds(load_2, (__ubuf__ bfloat16_t *)(g_bf16 + (off_b1)), 0, NORM); // #12563
            vector_bf16 min_2; // #12564
            vmins(min_2, load_2, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12565
            vector_bf16 g1; // #12566
            vmaxs(g1, min_2, (bfloat16_t)(-47.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12567
            vector_bf16 load_3; // #12568
            vlds(load_3, (__ubuf__ bfloat16_t *)(u_bf16 + (off_b1)), 0, NORM); // #12569
            vector_bf16 min_3; // #12570
            vmins(min_3, load_3, (bfloat16_t)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12571
            vector_bf16 u1; // #12572
            vmaxs(u1, min_3, (bfloat16_t)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12573
            vector_f32 ge0; // #12574
            vcvt(ge0, g0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #12575
            vector_f32 go0; // #12576
            vcvt(go0, g0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #12577
            vector_f32 ue0; // #12578
            vcvt(ue0, u0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #12579
            vector_f32 uo0; // #12580
            vcvt(uo0, u0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #12581
            vector_f32 ge1; // #12582
            vcvt(ge1, g1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #12583
            vector_f32 go1; // #12584
            vcvt(go1, g1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #12585
            vector_f32 ue1; // #12586
            vcvt(ue1, u1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #12587
            vector_f32 uo1; // #12588
            vcvt(uo1, u1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #12589
            vmadd(ue0, ge0, ge0, pset_b8(PAT_ALL), MODE_ZEROING); // #12590
            vmadd(uo0, go0, go0, pset_b8(PAT_ALL), MODE_ZEROING); // #12591
            vmadd(ue1, ge1, ge1, pset_b8(PAT_ALL), MODE_ZEROING); // #12592
            vmadd(uo1, go1, go1, pset_b8(PAT_ALL), MODE_ZEROING); // #12593
            vector_f32 mul; // #12594
            vmuls(mul, ge0, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING); // #12595
            vector_f32 ee0; // #12596
            vexp(ee0, mul, pset_b8(PAT_ALL), MODE_ZEROING); // #12597
            vector_f32 mul_1; // #12598
            vmuls(mul_1, go0, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING); // #12599
            vector_f32 eo0; // #12600
            vexp(eo0, mul_1, pset_b8(PAT_ALL), MODE_ZEROING); // #12601
            vector_f32 mul_2; // #12602
            vmuls(mul_2, ge1, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING); // #12603
            vector_f32 ee1; // #12604
            vexp(ee1, mul_2, pset_b8(PAT_ALL), MODE_ZEROING); // #12605
            vector_f32 mul_3; // #12606
            vmuls(mul_3, go1, (float)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING); // #12607
            vector_f32 eo1; // #12608
            vexp(eo1, mul_3, pset_b8(PAT_ALL), MODE_ZEROING); // #12609
            vector_f32 add; // #12610
            vadds(add, ee0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12611
            vector_f32 re0; // #12612
            vdiv(re0, ue0, add, pset_b8(PAT_ALL), MODE_ZEROING); // #12613
            vector_f32 add_1; // #12614
            vadds(add_1, eo0, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12615
            vector_f32 ro0; // #12616
            vdiv(ro0, uo0, add_1, pset_b8(PAT_ALL), MODE_ZEROING); // #12617
            vector_f32 add_2; // #12618
            vadds(add_2, ee1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12619
            vector_f32 re1; // #12620
            vdiv(re1, ue1, add_2, pset_b8(PAT_ALL), MODE_ZEROING); // #12621
            vector_f32 add_3; // #12622
            vadds(add_3, eo1, (float)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #12623
            vector_f32 ro1; // #12624
            vdiv(ro1, uo1, add_3, pset_b8(PAT_ALL), MODE_ZEROING); // #12625
            vsts((vector_u32 &)re0, (__ubuf__ uint32_t *)(g_f32 + (off_f0)), 0, NORM_B32, pset_b8(PAT_ALL)); // #12626
            vsts((vector_u32 &)ro0, (__ubuf__ uint32_t *)(u_f32 + (off_f0)), 0, NORM_B32, pset_b8(PAT_ALL)); // #12627
            vsts((vector_u32 &)re1, (__ubuf__ uint32_t *)(g_f32 + (off_f1)), 0, NORM_B32, pset_b8(PAT_ALL)); // #12628
            vsts((vector_u32 &)ro1, (__ubuf__ uint32_t *)(u_f32 + (off_f1)), 0, NORM_B32, pset_b8(PAT_ALL)); // #12629
            vector_f32 abs_; // #12630
            vabs(abs_, re0, pset_b8(PAT_ALL), MODE_ZEROING); // #12631
            vector_f32 abs_1; // #12632
            vabs(abs_1, ro0, pset_b8(PAT_ALL), MODE_ZEROING); // #12633
            vector_f32 max_2; // #12634
            vmax(max_2, abs_, abs_1, pset_b8(PAT_ALL), MODE_ZEROING); // #12635
            vector_f32 cg0; // #12636
            vcgmax(cg0, max_2, pset_b8(PAT_ALL), MODE_ZEROING); // #12637
            vector_f32 abs_2; // #12638
            vabs(abs_2, re1, pset_b8(PAT_ALL), MODE_ZEROING); // #12639
            vector_f32 abs_3; // #12640
            vabs(abs_3, ro1, pset_b8(PAT_ALL), MODE_ZEROING); // #12641
            vector_f32 max_3; // #12642
            vmax(max_3, abs_2, abs_3, pset_b8(PAT_ALL), MODE_ZEROING); // #12643
            vector_f32 cg1; // #12644
            vcgmax(cg1, max_3, pset_b8(PAT_ALL), MODE_ZEROING); // #12645
            const int32_t mul_4 = p * 16; // #2163
            vsts((vector_u32 &)cg0, (__ubuf__ uint32_t *)(cg_buf + (mul_4)), 0, NORM_B32, m_vl8_f32); // #12646
            vsts(
                (vector_u32 &)cg1, (__ubuf__ uint32_t *)(cg_buf + (mul_4 + 8)), 0, NORM_B32, m_vl8_f32); // #2166 #12647
        }
        mem_bar(VST_VLD); // #12648
        vector_u32 c_254; // #12649
        vbr(c_254, (uint32_t)(254U)); // #12650
        vector_f32 l0; // #12651
        vlds(l0, (__ubuf__ float *)cg_buf, 0, NORM); // #12652
        vector_f32 l1; // #12653
        vlds(l1, (__ubuf__ float *)(cg_buf + (64)), 0, NORM); // #12654
        vector_u32 &reinterpret = (vector_u32 &)l0; // #12655
        vector_u32 &reinterpret_1 = (vector_u32 &)l1; // #12656
        vector_u32 deinterleave; // #12657
        vector_u32 deinterleave_1; // #12658
        vdintlv((vector_u32 &)deinterleave, (vector_u32 &)deinterleave_1, (vector_u32 &)reinterpret,
            (vector_u32 &)reinterpret_1); // #12659
        vector_f32 l2; // #12660
        vlds(l2, (__ubuf__ float *)(cg_buf + (128)), 0, NORM); // #12661
        vector_f32 l3; // #12662
        vlds(l3, (__ubuf__ float *)(cg_buf + (192)), 0, NORM); // #12663
        vector_u32 &reinterpret_2 = (vector_u32 &)l2; // #12664
        vector_u32 &reinterpret_3 = (vector_u32 &)l3; // #12665
        vector_u32 deinterleave_2; // #12666
        vector_u32 deinterleave_3; // #12667
        vdintlv((vector_u32 &)deinterleave_2, (vector_u32 &)deinterleave_3, (vector_u32 &)reinterpret_2,
            (vector_u32 &)reinterpret_3); // #12668
        vector_f32 l4; // #12669
        vlds(l4, (__ubuf__ float *)(cg_buf + (256)), 0, NORM); // #12670
        vector_f32 l5; // #12671
        vlds(l5, (__ubuf__ float *)(cg_buf + (320)), 0, NORM); // #12672
        vector_u32 &reinterpret_4 = (vector_u32 &)l4; // #12673
        vector_u32 &reinterpret_5 = (vector_u32 &)l5; // #12674
        vector_u32 deinterleave_4; // #12675
        vector_u32 deinterleave_5; // #12676
        vdintlv((vector_u32 &)deinterleave_4, (vector_u32 &)deinterleave_5, (vector_u32 &)reinterpret_4,
            (vector_u32 &)reinterpret_5); // #12677
        vector_f32 l6; // #12678
        vlds(l6, (__ubuf__ float *)(cg_buf + (384)), 0, NORM); // #12679
        vector_f32 l7; // #12680
        vlds(l7, (__ubuf__ float *)(cg_buf + (448)), 0, NORM); // #12681
        vector_u32 &reinterpret_6 = (vector_u32 &)l6; // #12682
        vector_u32 &reinterpret_7 = (vector_u32 &)l7; // #12683
        vector_u32 deinterleave_6; // #12684
        vector_u32 deinterleave_7; // #12685
        vdintlv((vector_u32 &)deinterleave_6, (vector_u32 &)deinterleave_7, (vector_u32 &)reinterpret_6,
            (vector_u32 &)reinterpret_7); // #12686
        vector_f32 &reinterpret_8 = (vector_f32 &)deinterleave; // #12687
        vector_f32 &reinterpret_9 = (vector_f32 &)deinterleave_1; // #12688
        vector_f32 max_4; // #12689
        vmax(max_4, reinterpret_8, reinterpret_9, pset_b8(PAT_ALL), MODE_ZEROING); // #12690
        vector_f32 vm0; // #12691
        vmuls(vm0, max_4, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING); // #12692
        vector_f32 &reinterpret_10 = (vector_f32 &)deinterleave_2; // #12693
        vector_f32 &reinterpret_11 = (vector_f32 &)deinterleave_3; // #12694
        vector_f32 max_5; // #12695
        vmax(max_5, reinterpret_10, reinterpret_11, pset_b8(PAT_ALL), MODE_ZEROING); // #12696
        vector_f32 vm1; // #12697
        vmuls(vm1, max_5, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING); // #12698
        vector_f32 &reinterpret_12 = (vector_f32 &)deinterleave_4; // #12699
        vector_f32 &reinterpret_13 = (vector_f32 &)deinterleave_5; // #12700
        vector_f32 max_6; // #12701
        vmax(max_6, reinterpret_12, reinterpret_13, pset_b8(PAT_ALL), MODE_ZEROING); // #12702
        vector_f32 vm2; // #12703
        vmuls(vm2, max_6, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING); // #12704
        vector_f32 &reinterpret_14 = (vector_f32 &)deinterleave_6; // #12705
        vector_f32 &reinterpret_15 = (vector_f32 &)deinterleave_7; // #12706
        vector_f32 max_7; // #12707
        vmax(max_7, reinterpret_14, reinterpret_15, pset_b8(PAT_ALL), MODE_ZEROING); // #12708
        vector_f32 vm3; // #12709
        vmuls(vm3, max_7, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING); // #12710
        vector_u32 &reinterpret_16 = (vector_u32 &)vm0; // #12711
        vector_u32 add_5; // #12712
        vadds(add_5, reinterpret_16, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #12713
        vector_u32 shift_right; // #12714
        vshrs(shift_right, add_5, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12715
        vector_u32 max_8; // #12716
        vmaxs(max_8, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #12717
        vector_u32 e0; // #12718
        vmins(e0, max_8, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #12719
        vector_u32 &reinterpret_17 = (vector_u32 &)vm1; // #12720
        vector_u32 add_6; // #12721
        vadds(add_6, reinterpret_17, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #12722
        vector_u32 shift_right_1; // #12723
        vshrs(shift_right_1, add_6, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12724
        vector_u32 max_9; // #12725
        vmaxs(max_9, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #12726
        vector_u32 e1; // #12727
        vmins(e1, max_9, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #12728
        vector_u32 &reinterpret_18 = (vector_u32 &)vm2; // #12729
        vector_u32 add_7; // #12730
        vadds(add_7, reinterpret_18, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #12731
        vector_u32 shift_right_2; // #12732
        vshrs(shift_right_2, add_7, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12733
        vector_u32 max_10; // #12734
        vmaxs(max_10, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #12735
        vector_u32 e2; // #12736
        vmins(e2, max_10, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #12737
        vector_u32 &reinterpret_19 = (vector_u32 &)vm3; // #12738
        vector_u32 add_8; // #12739
        vadds(add_8, reinterpret_19, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #12740
        vector_u32 shift_right_3; // #12741
        vshrs(shift_right_3, add_8, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12742
        vector_u32 max_11; // #12743
        vmaxs(max_11, shift_right_3, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #12744
        vector_u32 e3; // #12745
        vmins(e3, max_11, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #12746
        vector_u32 sub; // #12747
        vsub(sub, c_254, e0, pset_b8(PAT_ALL), MODE_ZEROING); // #12748
        vector_u32 iv0; // #12749
        vshls(iv0, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12750
        vector_u32 sub_1; // #12751
        vsub(sub_1, c_254, e1, pset_b8(PAT_ALL), MODE_ZEROING); // #12752
        vector_u32 iv1; // #12753
        vshls(iv1, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12754
        vector_u32 sub_2; // #12755
        vsub(sub_2, c_254, e2, pset_b8(PAT_ALL), MODE_ZEROING); // #12756
        vector_u32 iv2; // #12757
        vshls(iv2, sub_2, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12758
        vector_u32 sub_3; // #12759
        vsub(sub_3, c_254, e3, pset_b8(PAT_ALL), MODE_ZEROING); // #12760
        vector_u32 iv3; // #12761
        vshls(iv3, sub_3, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12762
        vector_u8 &reinterpret_20 = (vector_u8 &)e0; // #12763
        vsts((vector_u8 &)reinterpret_20, (__ubuf__ uint8_t *)dst_s, 0, PK4_B32, pset_b8(PAT_ALL)); // #12764
        vector_u8 &reinterpret_21 = (vector_u8 &)e1; // #12765
        vsts((vector_u8 &)reinterpret_21, (__ubuf__ uint8_t *)dst_s, 64, PK4_B32, pset_b8(PAT_ALL)); // #12766
        vector_u8 &reinterpret_22 = (vector_u8 &)e2; // #12767
        vsts((vector_u8 &)reinterpret_22, (__ubuf__ uint8_t *)dst_s, 128, PK4_B32, pset_b8(PAT_ALL)); // #12768
        vector_u8 &reinterpret_23 = (vector_u8 &)e3; // #12769
        vsts((vector_u8 &)reinterpret_23, (__ubuf__ uint8_t *)dst_s, 192, PK4_B32, pset_b8(PAT_ALL)); // #12770
        vector_f32 &iv0_f = (vector_f32 &)iv0; // #12771
        vector_f32 &iv1_f = (vector_f32 &)iv1; // #16889
        vector_f32 &iv2_f = (vector_f32 &)iv2; // #16890
        vector_f32 &iv3_f = (vector_f32 &)iv3; // #16891
        vsts((vector_u32 &)iv0_f, (vector_u32 &)iv0_f, (__ubuf__ uint32_t *)inv_buf, 0, INTLV_B32,
            pset_b8(PAT_ALL)); // #12781
        vsts((vector_u32 &)iv1_f, (vector_u32 &)iv1_f, (__ubuf__ uint32_t *)inv_buf, 128, INTLV_B32,
            pset_b8(PAT_ALL)); // #12782
        vsts((vector_u32 &)iv2_f, (vector_u32 &)iv2_f, (__ubuf__ uint32_t *)inv_buf, 256, INTLV_B32,
            pset_b8(PAT_ALL)); // #12783
        vsts((vector_u32 &)iv3_f, (vector_u32 &)iv3_f, (__ubuf__ uint32_t *)inv_buf, 384, INTLV_B32,
            pset_b8(PAT_ALL)); // #12784
        mem_bar(VST_VLD); // #12785
        for (uint16_t p_1 = 0; p_1 < ceil_div; p_1 += 1) { // #14311
            const int32_t mul_6 = p_1 * 16; // #2279
            vector_f32 inv0; // #12786
            vlds(inv0, (__ubuf__ float *)(inv_buf + (mul_6)), 0, E2B_B32); // #12787
            const int32_t mul_7 = mul_6 + 8; // #2281
            vector_f32 inv1; // #12788
            vlds(inv1, (__ubuf__ float *)(inv_buf + (mul_7)), 0, E2B_B32); // #12789
            const int32_t mul_8 = p_1 * 128; // #2283
            vector_f32 load_4; // #12790
            vlds(load_4, (__ubuf__ float *)(g_f32 + (mul_8)), 0, NORM); // #12791
            vector_f32 ve0; // #12792
            vmul(ve0, load_4, inv0, pset_b8(PAT_ALL), MODE_ZEROING); // #12793
            vector_f32 load_5; // #12794
            vlds(load_5, (__ubuf__ float *)(u_f32 + (mul_8)), 0, NORM); // #12795
            vector_f32 vo0; // #12796
            vmul(vo0, load_5, inv0, pset_b8(PAT_ALL), MODE_ZEROING); // #12797
            const int32_t mul_10 = mul_8 + 64; // #2289
            vector_f32 load_6; // #12798
            vlds(load_6, (__ubuf__ float *)(g_f32 + (mul_10)), 0, NORM); // #12799
            vector_f32 ve1; // #12800
            vmul(ve1, load_6, inv1, pset_b8(PAT_ALL), MODE_ZEROING); // #12801
            vector_f32 load_7; // #12802
            vlds(load_7, (__ubuf__ float *)(u_f32 + (mul_10)), 0, NORM); // #12803
            vector_f32 vo1; // #12804
            vmul(vo1, load_7, inv1, pset_b8(PAT_ALL), MODE_ZEROING); // #12805
            vector_f8e4m3 ce0; // #12806
            vcvt(ce0, ve0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING); // #12807
            vector_f8e4m3 co0; // #12808
            vcvt(co0, vo0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING); // #12809
            vector_u8 &reinterpret_24 = (vector_u8 &)ce0; // #16892
            vector_u8 &reinterpret_25 = (vector_u8 &)co0; // #16893
            vector_u8 q0_u8; // #12816
            vor(q0_u8, reinterpret_24, reinterpret_25, pset_b8(PAT_ALL), MODE_ZEROING); // #12817
            vector_u16 &reinterpret_26 = (vector_u16 &)q0_u8; // #16894
            const int32_t mul_12 = p_1 * 256; // #2301
            vsts((vector_u16 &)reinterpret_26, (__ubuf__ uint16_t *)dst_q_u16, mul_12 + 64, PK_B32,
                pset_b8(PAT_ALL)); // #2302 #12821
            vector_f8e4m3 ce1; // #12822
            vcvt(ce1, ve1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING); // #12823
            vector_f8e4m3 co1; // #12824
            vcvt(co1, vo1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING); // #12825
            vector_u8 &reinterpret_27 = (vector_u8 &)ce1; // #16895
            vector_u8 &reinterpret_28 = (vector_u8 &)co1; // #16896
            vector_u8 q1_u8; // #12832
            vor(q1_u8, reinterpret_27, reinterpret_28, pset_b8(PAT_ALL), MODE_ZEROING); // #12833
            vector_u16 &reinterpret_29 = (vector_u16 &)q1_u8; // #16897
            vsts((vector_u16 &)reinterpret_29, (__ubuf__ uint16_t *)dst_q_u16, mul_12 + 192, PK_B32,
                pset_b8(PAT_ALL)); // #2311 #12837
        }
    }
}

__aicore__ inline void vf_mx_zip_s4_to_s8(
    __ubuf__ uint32_t *s0_u32, __ubuf__ uint32_t *s1_u32, __ubuf__ uint32_t *dst_u32, int32_t n_rows) {
    __VEC_SCOPE__ {
        vector_u32 a0; // #12838
        vlds((vector_u32 &)a0, (__ubuf__ uint32_t *)s0_u32, 0, NORM); // #12839
        vector_u32 b0; // #12840
        vlds((vector_u32 &)b0, (__ubuf__ uint32_t *)s1_u32, 0, NORM); // #12841
        vsts(
            (vector_u32 &)a0, (vector_u32 &)b0, (__ubuf__ uint32_t *)dst_u32, 0, INTLV_B32, pset_b8(PAT_ALL)); // #12842
        if (n_rows > 64) { // #2327 #2331
            vector_u32 a1; // #12843
            vlds((vector_u32 &)a1, (__ubuf__ uint32_t *)s0_u32, 64, NORM); // #12844
            vector_u32 b1; // #12845
            vlds((vector_u32 &)b1, (__ubuf__ uint32_t *)s1_u32, 64, NORM); // #12846
            vsts((vector_u32 &)a1, (vector_u32 &)b1, (__ubuf__ uint32_t *)dst_u32, 128, INTLV_B32,
                pset_b8(PAT_ALL)); // #12847
        }
    }
}

__aicore__ inline void vf_mx_quant_bf16_to_mxfp8_256_1(
    __ubuf__ bfloat16_t *src_bf16, __ubuf__ uint16_t *dst_q_u16, __ubuf__ uint8_t *dst_s, int32_t n_rows) {
    __VEC_SCOPE__ {
        if (n_rows > 0) { // #2699 #2798
            const int32_t rows = Min(Max(n_rows, 1), 48); // #2700 #2701
            vector_u16 c_7fff; // #12848
            vbr(c_7fff, (uint16_t)((uint16_t)(32767))); // #12849
            vector_u32 c_254; // #12850
            vbr(c_254, (uint32_t)(254U)); // #12851
            vector_bool m_vl8_bf = pset_b16(PAT_ALL); // #12852
            uint32_t m_vl8_bf_count = 8U; // #12853
            m_vl8_bf = plt_b16((uint32_t &)m_vl8_bf_count, POST_UPDATE); // #12854
            vector_bool m_lo1 = pset_b32(PAT_VL1); // #12855
            vector_u32 arange; // #12856
            vci((vector_s32 &)arange, (int32_t)(0), INC_ORDER); // #12857
            vector_u32 idx_div16; // #12858
            vshrs(idx_div16, arange, 4, pset_b8(PAT_ALL), MODE_ZEROING); // #12859
            vector_align s_state; // #12860
            __ubuf__ uint8_t *s_cur = dst_s; // #12861
            for (uint16_t r = 0; r < rows; r += 1) { // #14312
                const int32_t in_off = r * 256; // #2711
                const int32_t out_off = r * 128; // #2712
                vector_bf16 x0; // #12862
                vlds(x0, (__ubuf__ bfloat16_t *)(src_bf16 + (in_off)), 0, NORM); // #12863
                vector_u16 &reinterpret = (vector_u16 &)x0; // #12864
                vector_u16 bitwise_and; // #12865
                vand(bitwise_and, reinterpret, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING); // #12866
                vector_u16 cgmax; // #12867
                vcgmax(cgmax, bitwise_and, pset_b8(PAT_ALL), MODE_ZEROING); // #12868
                vector_bf16 &cg0 = (vector_bf16 &)cgmax; // #16898
                vector_f32 cast; // #12872
                vcvt(cast, cg0, m_vl8_bf, PART_EVEN, MODE_ZEROING); // #12873
                vector_f32 cast_1; // #12874
                vcvt(cast_1, cg0, m_vl8_bf, PART_ODD, MODE_ZEROING); // #12875
                vector_f32 vm0; // #12876
                vmax(vm0, cast, cast_1, pset_b8(PAT_ALL), MODE_ZEROING); // #12877
                vector_f32 mul; // #12878
                vmuls(mul, vm0, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING); // #12879
                vector_u32 &reinterpret_1 = (vector_u32 &)mul; // #12880
                vector_u32 add; // #12881
                vadds(add, reinterpret_1, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #12882
                vector_u32 shift_right; // #12883
                vshrs(shift_right, add, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12884
                vector_u32 max_1; // #12885
                vmaxs(max_1, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #12886
                vector_u32 e0; // #12887
                vmins(e0, max_1, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #12888
                vector_u32 sub; // #12889
                vsub(sub, c_254, e0, pset_b8(PAT_ALL), MODE_ZEROING); // #12890
                vector_u32 shift_left; // #12891
                vshls(shift_left, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12892
                vector_f32 &reinterpret_2 = (vector_f32 &)shift_left; // #12893
                vector_f32 inv0; // #12894
                vselr((vector_u32 &)inv0, (vector_u32 &)reinterpret_2, (vector_u32 &)idx_div16); // #12895
                vector_f32 cast_2; // #12896
                vcvt(cast_2, x0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #12897
                vector_f32 mul_1; // #12898
                vmul(mul_1, cast_2, inv0, pset_b8(PAT_ALL), MODE_ZEROING); // #12899
                vector_f8e4m3 cast_3; // #12900
                vcvt(cast_3, mul_1, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING); // #12901
                vector_u8 &qe0 = (vector_u8 &)cast_3; // #16899
                vector_f32 cast_4; // #12905
                vcvt(cast_4, x0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #12906
                vector_f32 mul_2; // #12907
                vmul(mul_2, cast_4, inv0, pset_b8(PAT_ALL), MODE_ZEROING); // #12908
                vector_f8e4m3 cast_5; // #12909
                vcvt(cast_5, mul_2, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING); // #12910
                vector_u8 &qo0 = (vector_u8 &)cast_5; // #16900
                vector_u8 bitwise_or; // #12914
                vor(bitwise_or, qe0, qo0, pset_b8(PAT_ALL), MODE_ZEROING); // #12915
                vector_u16 &reinterpret_3 = (vector_u16 &)bitwise_or; // #12916
                vsts((vector_u16 &)reinterpret_3, (__ubuf__ uint16_t *)dst_q_u16, out_off, PK_B32,
                    pset_b8(PAT_ALL)); // #12917
                vector_bf16 x1; // #12918
                vlds(x1, (__ubuf__ bfloat16_t *)(src_bf16 + (in_off + 128)), 0, NORM); // #2748 #12919
                vector_u16 &reinterpret_4 = (vector_u16 &)x1; // #12920
                vector_u16 bitwise_and_1; // #12921
                vand(bitwise_and_1, reinterpret_4, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING); // #12922
                vector_u16 cgmax_1; // #12923
                vcgmax(cgmax_1, bitwise_and_1, pset_b8(PAT_ALL), MODE_ZEROING); // #12924
                vector_bf16 &cg1 = (vector_bf16 &)cgmax_1; // #16901
                vector_f32 cast_6; // #12928
                vcvt(cast_6, cg1, m_vl8_bf, PART_EVEN, MODE_ZEROING); // #12929
                vector_f32 cast_7; // #12930
                vcvt(cast_7, cg1, m_vl8_bf, PART_ODD, MODE_ZEROING); // #12931
                vector_f32 vm1; // #12932
                vmax(vm1, cast_6, cast_7, pset_b8(PAT_ALL), MODE_ZEROING); // #12933
                vector_f32 mul_3; // #12934
                vmuls(mul_3, vm1, (float)(0.0022321429569274187f), pset_b8(PAT_ALL), MODE_ZEROING); // #12935
                vector_u32 &reinterpret_5 = (vector_u32 &)mul_3; // #12936
                vector_u32 add_2; // #12937
                vadds(add_2, reinterpret_5, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #12938
                vector_u32 shift_right_1; // #12939
                vshrs(shift_right_1, add_2, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12940
                vector_u32 max_2; // #12941
                vmaxs(max_2, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #12942
                vector_u32 e1; // #12943
                vmins(e1, max_2, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #12944
                vector_u32 sub_1; // #12945
                vsub(sub_1, c_254, e1, pset_b8(PAT_ALL), MODE_ZEROING); // #12946
                vector_u32 shift_left_1; // #12947
                vshls(shift_left_1, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #12948
                vector_f32 &reinterpret_6 = (vector_f32 &)shift_left_1; // #12949
                vector_f32 inv1; // #12950
                vselr((vector_u32 &)inv1, (vector_u32 &)reinterpret_6, (vector_u32 &)idx_div16); // #12951
                vector_f32 cast_8; // #12952
                vcvt(cast_8, x1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #12953
                vector_f32 mul_4; // #12954
                vmul(mul_4, cast_8, inv1, pset_b8(PAT_ALL), MODE_ZEROING); // #12955
                vector_f8e4m3 cast_9; // #12956
                vcvt(cast_9, mul_4, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P0, MODE_ZEROING); // #12957
                vector_u8 &qe1 = (vector_u8 &)cast_9; // #16902
                vector_f32 cast_10; // #12961
                vcvt(cast_10, x1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #12962
                vector_f32 mul_5; // #12963
                vmul(mul_5, cast_10, inv1, pset_b8(PAT_ALL), MODE_ZEROING); // #12964
                vector_f8e4m3 cast_11; // #12965
                vcvt(cast_11, mul_5, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_P1, MODE_ZEROING); // #12966
                vector_u8 &qo1 = (vector_u8 &)cast_11; // #16903
                vector_u8 bitwise_or_1; // #12970
                vor(bitwise_or_1, qe1, qo1, pset_b8(PAT_ALL), MODE_ZEROING); // #12971
                vector_u16 &reinterpret_7 = (vector_u16 &)bitwise_or_1; // #12972
                vsts((vector_u16 &)reinterpret_7, (__ubuf__ uint16_t *)dst_q_u16, out_off + 64, PK_B32,
                    pset_b8(PAT_ALL)); // #2783 #12973
                vector_u16 pack; // #12974
                vpack(pack, e0, LOWER); // #12975
                vector_u8 e0_u8; // #12976
                vpack(e0_u8, pack, LOWER); // #12977
                vector_u16 pack_1; // #12978
                vpack(pack_1, e1, LOWER); // #12979
                vector_u8 e1_u8; // #12980
                vpack(e1_u8, pack_1, LOWER); // #12981
                vector_u32 &reinterpret_8 = (vector_u32 &)e0_u8; // #12982
                vector_u32 &reinterpret_9 = (vector_u32 &)e1_u8;
                vector_u32 broadcast_13; // #12986
                vdup(broadcast_13, reinterpret_9, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING); // #12987
                vector_u32 e8_u32; // #12988
                vsel(e8_u32, reinterpret_8, broadcast_13, m_lo1); // #12989
                vector_u8 &reinterpret_10 = (vector_u8 &)e8_u32; // #12990
                vstus(s_state, (uint32_t)(8), (vector_u8 &)reinterpret_10, (__ubuf__ uint8_t *&)s_cur,
                    POST_UPDATE); // #12991
            }
            vstas(s_state, (__ubuf__ uint8_t *&)s_cur, (int32_t)(0), POST_UPDATE); // #12992
        }
    }
}

__aicore__ inline void vf_mx_quant_bf16_to_mx4_160(
    __ubuf__ bfloat16_t *src_bf16, __ubuf__ uint8_t *dst_mx_u8, int32_t n_rows) {
    __VEC_SCOPE__ {
        if (n_rows > 0) { // #2903 #2993
            const int32_t rows = Min(Max(n_rows, 1), 32); // #2904 #2905
            vector_u16 c_7fff; // #12993
            vbr(c_7fff, (uint16_t)((uint16_t)(32767))); // #12994
            vector_u32 c_254; // #12995
            vbr(c_254, (uint32_t)(254U)); // #12996
            vector_bool m_vl8_bf = pset_b16(PAT_ALL); // #12997
            uint32_t m_vl8_bf_count = 8U; // #12998
            m_vl8_bf = plt_b16((uint32_t &)m_vl8_bf_count, POST_UPDATE); // #12999
            vector_bool m_lo1 = pset_b32(PAT_VL1); // #13000
            vector_bool m_32_u8 = pset_b8(PAT_ALL); // #13001
            uint32_t m_32_u8_count = 32U; // #13002
            m_32_u8 = plt_b8((uint32_t &)m_32_u8_count, POST_UPDATE); // #13003
            vector_u32 arange; // #13004
            vci((vector_s32 &)arange, (int32_t)(0), INC_ORDER); // #13005
            vector_u32 idx_div16; // #13006
            vshrs(idx_div16, arange, 4, pset_b8(PAT_ALL), MODE_ZEROING); // #13007
            for (uint16_t r = 0; r < rows; r += 1) { // #14313
                const int32_t row_in = r * 256; // #2914
                const int32_t row_out = r * 160; // #2915
                vector_bf16 x0; // #13008
                vlds(x0, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in)), 0, NORM); // #13009
                vector_u16 &reinterpret = (vector_u16 &)x0; // #13010
                vector_u16 bitwise_and; // #13011
                vand(bitwise_and, reinterpret, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING); // #13012
                vector_u16 cgmax; // #13013
                vcgmax(cgmax, bitwise_and, pset_b8(PAT_ALL), MODE_ZEROING); // #13014
                vector_bf16 &cg0_bf = (vector_bf16 &)cgmax; // #16904
                vector_f32 cast; // #13018
                vcvt(cast, cg0_bf, m_vl8_bf, PART_EVEN, MODE_ZEROING); // #13019
                vector_f32 cast_1; // #13020
                vcvt(cast_1, cg0_bf, m_vl8_bf, PART_ODD, MODE_ZEROING); // #13021
                vector_f32 vm0; // #13022
                vmax(vm0, cast, cast_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13023
                vector_f32 mul; // #13024
                vmuls(mul, vm0, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING); // #13025
                vector_u32 &b0 = (vector_u32 &)mul; // #13026
                vector_u32 add; // #13027
                vadds(add, b0, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #13028
                vector_u32 shift_right; // #13029
                vshrs(shift_right, add, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13030
                vector_u32 max_1; // #13031
                vmaxs(max_1, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #13032
                vector_u32 e0; // #13033
                vmins(e0, max_1, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #13034
                vector_u32 sub; // #13035
                vsub(sub, c_254, e0, pset_b8(PAT_ALL), MODE_ZEROING); // #13036
                vector_u32 inv0_u32; // #13037
                vshls(inv0_u32, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13038
                vector_u32 shift_right_1; // #13039
                vshrs(shift_right_1, inv0_u32, 16, pset_b8(PAT_ALL), MODE_ZEROING); // #13040
                vector_u32 inv0_pair; // #13041
                vor(inv0_pair, inv0_u32, shift_right_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13042
                vector_u32 gather; // #13043
                vselr((vector_u32 &)gather, (vector_u32 &)inv0_pair, (vector_u32 &)idx_div16); // #13044
                vector_bf16 &inv0_bf = (vector_bf16 &)gather; // #13045
                vector_bf16 mul_1; // #13046
                vmul(mul_1, x0, inv0_bf, pset_b8(PAT_ALL), MODE_ZEROING); // #13047
                vector_f4e2m1x2 q0_fp4; // #13048
                vcvt(q0_fp4, mul_1, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING); // #13049
                vector_u8 &reinterpret_1 = (vector_u8 &)q0_fp4; // #16905
                vsts((vector_u8 &)reinterpret_1, (__ubuf__ uint8_t *)dst_mx_u8, row_out, PK4_B32,
                    pset_b8(PAT_ALL)); // #13053
                vector_bf16 x1; // #13054
                vlds(x1, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in + 128)), 0, NORM); // #2947 #13055
                vector_u16 &reinterpret_2 = (vector_u16 &)x1; // #13056
                vector_u16 bitwise_and_1; // #13057
                vand(bitwise_and_1, reinterpret_2, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING); // #13058
                vector_u16 cgmax_1; // #13059
                vcgmax(cgmax_1, bitwise_and_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13060
                vector_bf16 &cg1_bf = (vector_bf16 &)cgmax_1; // #16906
                vector_f32 cast_2; // #13064
                vcvt(cast_2, cg1_bf, m_vl8_bf, PART_EVEN, MODE_ZEROING); // #13065
                vector_f32 cast_3; // #13066
                vcvt(cast_3, cg1_bf, m_vl8_bf, PART_ODD, MODE_ZEROING); // #13067
                vector_f32 vm1; // #13068
                vmax(vm1, cast_2, cast_3, pset_b8(PAT_ALL), MODE_ZEROING); // #13069
                vector_f32 mul_2; // #13070
                vmuls(mul_2, vm1, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING); // #13071
                vector_u32 &b1 = (vector_u32 &)mul_2; // #13072
                vector_u32 add_2; // #13073
                vadds(add_2, b1, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #13074
                vector_u32 shift_right_2; // #13075
                vshrs(shift_right_2, add_2, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13076
                vector_u32 max_2; // #13077
                vmaxs(max_2, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #13078
                vector_u32 e1; // #13079
                vmins(e1, max_2, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #13080
                vector_u32 sub_1; // #13081
                vsub(sub_1, c_254, e1, pset_b8(PAT_ALL), MODE_ZEROING); // #13082
                vector_u32 inv1_u32; // #13083
                vshls(inv1_u32, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13084
                vector_u32 shift_right_3; // #13085
                vshrs(shift_right_3, inv1_u32, 16, pset_b8(PAT_ALL), MODE_ZEROING); // #13086
                vector_u32 inv1_pair; // #13087
                vor(inv1_pair, inv1_u32, shift_right_3, pset_b8(PAT_ALL), MODE_ZEROING); // #13088
                vector_u32 gather_1; // #13089
                vselr((vector_u32 &)gather_1, (vector_u32 &)inv1_pair, (vector_u32 &)idx_div16); // #13090
                vector_bf16 &inv1_bf = (vector_bf16 &)gather_1; // #13091
                vector_bf16 mul_3; // #13092
                vmul(mul_3, x1, inv1_bf, pset_b8(PAT_ALL), MODE_ZEROING); // #13093
                vector_f4e2m1x2 q1_fp4; // #13094
                vcvt(q1_fp4, mul_3, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING); // #13095
                vector_u8 &reinterpret_3 = (vector_u8 &)q1_fp4; // #16907
                vsts((vector_u8 &)reinterpret_3, (__ubuf__ uint8_t *)dst_mx_u8, row_out + 64, PK4_B32,
                    pset_b8(PAT_ALL)); // #2978 #13099
                vector_u16 pack; // #13100
                vpack(pack, e0, LOWER); // #13101
                vector_u8 e0_u8; // #13102
                vpack(e0_u8, pack, LOWER); // #13103
                vector_u16 pack_1; // #13104
                vpack(pack_1, e1, LOWER); // #13105
                vector_u8 e1_u8; // #13106
                vpack(e1_u8, pack_1, LOWER); // #13107
                vector_u32 &reinterpret_4 = (vector_u32 &)e0_u8; // #13108
                vector_u32 &reinterpret_5 = (vector_u32 &)e1_u8;
                vector_u32 broadcast_15; // #13112
                vdup(broadcast_15, reinterpret_5, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING); // #13113
                vector_u32 e8_u32; // #13114
                vsel(e8_u32, reinterpret_4, broadcast_15, m_lo1); // #13115
                vector_u8 &reinterpret_6 = (vector_u8 &)e8_u32; // #13116
                vsts((vector_u8 &)reinterpret_6, (__ubuf__ uint8_t *)(dst_mx_u8 + (row_out + 128)), 0, NORM_B8,
                    m_32_u8); // #2989 #13117
            }
        }
    }
}

__aicore__ inline void vf_mx_zero_i32_1(__ubuf__ int32_t *dst) {
    __VEC_SCOPE__ {
        vector_s32 z; // #13118
        vbr(z, (int32_t)(0)); // #13119
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)dst, 0, NORM_B32, pset_b8(PAT_ALL)); // #13120
    }
}

__aicore__ inline void vf_mx_zero_i32_4(__ubuf__ int32_t *dst) {
    __VEC_SCOPE__ {
        vector_s32 z; // #13121
        vbr(z, (int32_t)(0)); // #13122
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)dst, 0, NORM_B32, pset_b8(PAT_ALL)); // #13123
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)(dst + (64)), 0, NORM_B32, pset_b8(PAT_ALL)); // #13124
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)(dst + (128)), 0, NORM_B32, pset_b8(PAT_ALL)); // #13125
        vsts((vector_u32 &)z, (__ubuf__ uint32_t *)(dst + (192)), 0, NORM_B32, pset_b8(PAT_ALL)); // #13126
    }
}

__aicore__ inline void vf_mx_quant_bf16_to_mx4_160_1(
    __ubuf__ bfloat16_t *src_bf16, __ubuf__ uint8_t *dst_mx_u8, int32_t n_rows) {
    __VEC_SCOPE__ {
        if (n_rows > 0) { // #4717 #4807
            const int32_t rows = Min(Max(n_rows, 1), 32); // #4718 #4719
            vector_u16 c_7fff; // #13127
            vbr(c_7fff, (uint16_t)((uint16_t)(32767))); // #13128
            vector_u32 c_254; // #13129
            vbr(c_254, (uint32_t)(254U)); // #13130
            vector_bool m_vl8_bf = pset_b16(PAT_ALL); // #13131
            uint32_t m_vl8_bf_count = 8U; // #13132
            m_vl8_bf = plt_b16((uint32_t &)m_vl8_bf_count, POST_UPDATE); // #13133
            vector_bool m_lo1 = pset_b32(PAT_VL1); // #13134
            vector_bool m_32_u8 = pset_b8(PAT_ALL); // #13135
            uint32_t m_32_u8_count = 32U; // #13136
            m_32_u8 = plt_b8((uint32_t &)m_32_u8_count, POST_UPDATE); // #13137
            vector_u32 arange; // #13138
            vci((vector_s32 &)arange, (int32_t)(0), INC_ORDER); // #13139
            vector_u32 idx_div16; // #13140
            vshrs(idx_div16, arange, 4, pset_b8(PAT_ALL), MODE_ZEROING); // #13141
            for (uint16_t r = 0; r < rows; r += 1) { // #14328
                const int32_t row_in = r * 256; // #4728
                const int32_t row_out = r * 160; // #4729
                vector_bf16 x0; // #13142
                vlds(x0, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in)), 0, NORM); // #13143
                vector_u16 &reinterpret = (vector_u16 &)x0; // #13144
                vector_u16 bitwise_and; // #13145
                vand(bitwise_and, reinterpret, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING); // #13146
                vector_u16 cgmax; // #13147
                vcgmax(cgmax, bitwise_and, pset_b8(PAT_ALL), MODE_ZEROING); // #13148
                vector_bf16 &cg0_bf = (vector_bf16 &)cgmax; // #16908
                vector_f32 cast; // #13152
                vcvt(cast, cg0_bf, m_vl8_bf, PART_EVEN, MODE_ZEROING); // #13153
                vector_f32 cast_1; // #13154
                vcvt(cast_1, cg0_bf, m_vl8_bf, PART_ODD, MODE_ZEROING); // #13155
                vector_f32 vm0; // #13156
                vmax(vm0, cast, cast_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13157
                vector_f32 mul; // #13158
                vmuls(mul, vm0, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING); // #13159
                vector_u32 &b0 = (vector_u32 &)mul; // #13160
                vector_u32 add; // #13161
                vadds(add, b0, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #13162
                vector_u32 shift_right; // #13163
                vshrs(shift_right, add, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13164
                vector_u32 max_1; // #13165
                vmaxs(max_1, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #13166
                vector_u32 e0; // #13167
                vmins(e0, max_1, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #13168
                vector_u32 sub; // #13169
                vsub(sub, c_254, e0, pset_b8(PAT_ALL), MODE_ZEROING); // #13170
                vector_u32 inv0_u32; // #13171
                vshls(inv0_u32, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13172
                vector_u32 shift_right_1; // #13173
                vshrs(shift_right_1, inv0_u32, 16, pset_b8(PAT_ALL), MODE_ZEROING); // #13174
                vector_u32 inv0_pair; // #13175
                vor(inv0_pair, inv0_u32, shift_right_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13176
                vector_u32 gather; // #13177
                vselr((vector_u32 &)gather, (vector_u32 &)inv0_pair, (vector_u32 &)idx_div16); // #13178
                vector_bf16 &inv0_bf = (vector_bf16 &)gather; // #13179
                vector_bf16 mul_1; // #13180
                vmul(mul_1, x0, inv0_bf, pset_b8(PAT_ALL), MODE_ZEROING); // #13181
                vector_f4e2m1x2 q0_fp4; // #13182
                vcvt(q0_fp4, mul_1, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING); // #13183
                vector_u8 &reinterpret_1 = (vector_u8 &)q0_fp4; // #16909
                vsts((vector_u8 &)reinterpret_1, (__ubuf__ uint8_t *)dst_mx_u8, row_out, PK4_B32,
                    pset_b8(PAT_ALL)); // #13187
                vector_bf16 x1; // #13188
                vlds(x1, (__ubuf__ bfloat16_t *)(src_bf16 + (row_in + 128)), 0, NORM); // #4761 #13189
                vector_u16 &reinterpret_2 = (vector_u16 &)x1; // #13190
                vector_u16 bitwise_and_1; // #13191
                vand(bitwise_and_1, reinterpret_2, c_7fff, pset_b8(PAT_ALL), MODE_ZEROING); // #13192
                vector_u16 cgmax_1; // #13193
                vcgmax(cgmax_1, bitwise_and_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13194
                vector_bf16 &cg1_bf = (vector_bf16 &)cgmax_1; // #16910
                vector_f32 cast_2; // #13198
                vcvt(cast_2, cg1_bf, m_vl8_bf, PART_EVEN, MODE_ZEROING); // #13199
                vector_f32 cast_3; // #13200
                vcvt(cast_3, cg1_bf, m_vl8_bf, PART_ODD, MODE_ZEROING); // #13201
                vector_f32 vm1; // #13202
                vmax(vm1, cast_2, cast_3, pset_b8(PAT_ALL), MODE_ZEROING); // #13203
                vector_f32 mul_2; // #13204
                vmuls(mul_2, vm1, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING); // #13205
                vector_u32 &b1 = (vector_u32 &)mul_2; // #13206
                vector_u32 add_2; // #13207
                vadds(add_2, b1, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #13208
                vector_u32 shift_right_2; // #13209
                vshrs(shift_right_2, add_2, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13210
                vector_u32 max_2; // #13211
                vmaxs(max_2, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #13212
                vector_u32 e1; // #13213
                vmins(e1, max_2, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #13214
                vector_u32 sub_1; // #13215
                vsub(sub_1, c_254, e1, pset_b8(PAT_ALL), MODE_ZEROING); // #13216
                vector_u32 inv1_u32; // #13217
                vshls(inv1_u32, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13218
                vector_u32 shift_right_3; // #13219
                vshrs(shift_right_3, inv1_u32, 16, pset_b8(PAT_ALL), MODE_ZEROING); // #13220
                vector_u32 inv1_pair; // #13221
                vor(inv1_pair, inv1_u32, shift_right_3, pset_b8(PAT_ALL), MODE_ZEROING); // #13222
                vector_u32 gather_1; // #13223
                vselr((vector_u32 &)gather_1, (vector_u32 &)inv1_pair, (vector_u32 &)idx_div16); // #13224
                vector_bf16 &inv1_bf = (vector_bf16 &)gather_1; // #13225
                vector_bf16 mul_3; // #13226
                vmul(mul_3, x1, inv1_bf, pset_b8(PAT_ALL), MODE_ZEROING); // #13227
                vector_f4e2m1x2 q1_fp4; // #13228
                vcvt(q1_fp4, mul_3, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING); // #13229
                vector_u8 &reinterpret_3 = (vector_u8 &)q1_fp4; // #16911
                vsts((vector_u8 &)reinterpret_3, (__ubuf__ uint8_t *)dst_mx_u8, row_out + 64, PK4_B32,
                    pset_b8(PAT_ALL)); // #4792 #13233
                vector_u16 pack; // #13234
                vpack(pack, e0, LOWER); // #13235
                vector_u8 e0_u8; // #13236
                vpack(e0_u8, pack, LOWER); // #13237
                vector_u16 pack_1; // #13238
                vpack(pack_1, e1, LOWER); // #13239
                vector_u8 e1_u8; // #13240
                vpack(e1_u8, pack_1, LOWER); // #13241
                vector_u32 &reinterpret_4 = (vector_u32 &)e0_u8; // #13242
                vector_u32 &reinterpret_5 = (vector_u32 &)e1_u8;
                vector_u32 broadcast_15; // #13246
                vdup(broadcast_15, reinterpret_5, pset_b8(PAT_ALL), POS_LOWEST, MODE_ZEROING); // #13247
                vector_u32 e8_u32; // #13248
                vsel(e8_u32, reinterpret_4, broadcast_15, m_lo1); // #13249
                vector_u8 &reinterpret_6 = (vector_u8 &)e8_u32; // #13250
                vsts((vector_u8 &)reinterpret_6, (__ubuf__ uint8_t *)(dst_mx_u8 + (row_out + 128)), 0, NORM_B8,
                    m_32_u8); // #4803 #13251
            }
        }
    }
}

__aicore__ inline void vf_mx_split_mx4_160(
    __ubuf__ uint8_t *src_mx_u8, __ubuf__ uint8_t *dst_q_u8, __ubuf__ uint8_t *dst_s_u8, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 128); // #5022
        const int32_t idiv_35 = rows + 1; // #16962
        const int32_t ceil_div = idiv_35 / 2; // #5023
        vector_u32 ar; // #13252
        vci((vector_s32 &)ar, (int32_t)(0), INC_ORDER); // #13253
        vector_u32 broadcast; // #13254
        vbr(broadcast, (uint32_t)(3U)); // #13255
        vector_u32 bitwise_and; // #13256
        vand(bitwise_and, ar, broadcast, pset_b8(PAT_ALL), MODE_ZEROING); // #13257
        vector_u32 shift_right; // #13258
        vshrs(shift_right, ar, 2, pset_b8(PAT_ALL), MODE_ZEROING); // #13259
        vector_u32 mul; // #13260
        vmuls(mul, shift_right, (uint32_t)(5U), pset_b8(PAT_ALL), MODE_ZEROING); // #13261
        vector_u32 add; // #13262
        vadd(add, bitwise_and, mul, pset_b8(PAT_ALL), MODE_ZEROING); // #13263
        vector_u32 q_blk_off; // #13264
        vmuls(q_blk_off, add, (uint32_t)(32U), pset_b8(PAT_ALL), MODE_ZEROING); // #13265
        vector_bool m_32_u8 = pset_b8(PAT_ALL); // #13266
        uint32_t m_32_u8_count = 32U; // #13267
        m_32_u8 = plt_b8((uint32_t &)m_32_u8_count, POST_UPDATE); // #13268
        vector_align s_state; // #13269
        __ubuf__ uint8_t *s_cur = dst_s_u8; // #13270
        for (uint16_t p = 0; p < ceil_div; p += 1) { // #14329
            const int32_t mul_1 = p * 320; // #5039
            const uint32_t row_base = (uint32_t)(mul_1); // #5040
            vector_u32 add_1; // #13271
            vadds(add_1, q_blk_off, (uint32_t)(row_base), pset_b8(PAT_ALL), MODE_ZEROING); // #13272
            vector_u8 v_q; // #13273
            // Native input precondition: active byte indices are in [0, 20448].  // #13274
            // Active byte indices are multiples of 32.  // #13274
            vgatherb((vector_s8 &)v_q, (__ubuf__ int8_t *)src_mx_u8, add_1, pset_b8(PAT_ALL)); // #13274
            vsts((vector_u8 &)v_q, (__ubuf__ uint8_t *)(dst_q_u8 + (p * 256)), 0, NORM_B8,
                pset_b8(PAT_ALL)); // #5044 #13275
            vector_u8 s0; // #13276
            vlds((vector_u8 &)s0, (__ubuf__ uint8_t *)src_mx_u8, mul_1 + 128, NORM); // #5047 #13277
            vand((vector_u8 &)s0, (vector_u8 &)s0, (vector_u8 &)s0, m_32_u8, MODE_ZEROING); // #13277
            vector_u8 s1; // #13278
            vlds((vector_u8 &)s1, (__ubuf__ uint8_t *)src_mx_u8, mul_1 + 288, NORM); // #5050 #13279
            vand((vector_u8 &)s1, (vector_u8 &)s1, (vector_u8 &)s1, m_32_u8, MODE_ZEROING); // #13279
            vstus(s_state, (uint32_t)(8), (vector_u8 &)s0, (__ubuf__ uint8_t *&)s_cur, POST_UPDATE); // #13280
            vstus(s_state, (uint32_t)(8), (vector_u8 &)s1, (__ubuf__ uint8_t *&)s_cur, POST_UPDATE); // #13281
        }
        vstas(s_state, (__ubuf__ uint8_t *&)s_cur, (int32_t)(0), POST_UPDATE); // #13282
    }
}

__aicore__ inline void vf_mx_unpermute_8x6_win(__ubuf__ bfloat16_t *y_in0, __ubuf__ bfloat16_t *y_in1,
    __ubuf__ float *prob_win_raw, __ubuf__ bfloat16_t *out_buf, int32_t prob_cidx) {
    __VEC_SCOPE__ {
        const int32_t p_base = Min(Max(prob_cidx, 0), 8) * 48; // #7042 #7043 #7044
        for (uint16_t ti = 0; ti < 8; ti += 1) { // #14330
            const int32_t mb = p_base + (ti * 6); // #7045 #7046
            const int32_t r0 = ti * 256; // #7047
            const int32_t r1 = r0 + 128; // #7048
            vector_f32 p0; // #13283
            vlds(p0, (__ubuf__ float *)prob_win_raw, mb, BRC_B32); // #13284
            vector_bf16 va0; // #13285
            vlds(va0, (__ubuf__ bfloat16_t *)y_in0, r0, NORM); // #13286
            vector_bf16 vb0; // #13287
            vlds(vb0, (__ubuf__ bfloat16_t *)y_in0, r1, NORM); // #13288
            vector_f32 cast; // #13289
            vcvt(cast, va0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13290
            vector_f32 ae0; // #13291
            vmul(ae0, cast, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #13292
            vector_f32 cast_1; // #13293
            vcvt(cast_1, va0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13294
            vector_f32 ao0; // #13295
            vmul(ao0, cast_1, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #13296
            vector_f32 cast_2; // #13297
            vcvt(cast_2, vb0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13298
            vector_f32 be0; // #13299
            vmul(be0, cast_2, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #13300
            vector_f32 cast_3; // #13301
            vcvt(cast_3, vb0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13302
            vector_f32 bo0; // #13303
            vmul(bo0, cast_3, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #13304
            vector_f32 p1; // #13305
            vlds(p1, (__ubuf__ float *)prob_win_raw, mb + 1, BRC_B32); // #7063 #13306
            const int32_t add_4 = r0 + 2048; // #7065
            vector_bf16 va1; // #13307
            vlds(va1, (__ubuf__ bfloat16_t *)y_in0, add_4, NORM); // #13308
            const int32_t add_5 = r0 + 2176; // #7067
            vector_bf16 vb1; // #13309
            vlds(vb1, (__ubuf__ bfloat16_t *)y_in0, add_5, NORM); // #13310
            vector_f32 cast_4; // #13311
            vcvt(cast_4, va1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13312
            vmula(ae0, cast_4, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #13313
            vector_f32 cast_5; // #13314
            vcvt(cast_5, va1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13315
            vmula(ao0, cast_5, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #13316
            vector_f32 cast_6; // #13317
            vcvt(cast_6, vb1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13318
            vmula(be0, cast_6, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #13319
            vector_f32 cast_7; // #13320
            vcvt(cast_7, vb1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13321
            vmula(bo0, cast_7, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #13322
            vector_f32 p2; // #13323
            vlds(p2, (__ubuf__ float *)prob_win_raw, mb + 2, BRC_B32); // #7077 #13324
            const int32_t add_7 = r0 + 4096; // #7079
            vector_bf16 va2; // #13325
            vlds(va2, (__ubuf__ bfloat16_t *)y_in0, add_7, NORM); // #13326
            const int32_t add_8 = r0 + 4224; // #7081
            vector_bf16 vb2; // #13327
            vlds(vb2, (__ubuf__ bfloat16_t *)y_in0, add_8, NORM); // #13328
            vector_f32 cast_8; // #13329
            vcvt(cast_8, va2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13330
            vmula(ae0, cast_8, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #13331
            vector_f32 cast_9; // #13332
            vcvt(cast_9, va2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13333
            vmula(ao0, cast_9, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #13334
            vector_f32 cast_10; // #13335
            vcvt(cast_10, vb2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13336
            vmula(be0, cast_10, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #13337
            vector_f32 cast_11; // #13338
            vcvt(cast_11, vb2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13339
            vmula(bo0, cast_11, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #13340
            vector_f32 p3; // #13341
            vlds(p3, (__ubuf__ float *)prob_win_raw, mb + 3, BRC_B32); // #7091 #13342
            vector_bf16 va3; // #13343
            vlds(va3, (__ubuf__ bfloat16_t *)y_in1, r0, NORM); // #13344
            vector_bf16 vb3; // #13345
            vlds(vb3, (__ubuf__ bfloat16_t *)y_in1, r1, NORM); // #13346
            vector_f32 cast_12; // #13347
            vcvt(cast_12, va3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13348
            vmula(ae0, cast_12, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #13349
            vector_f32 cast_13; // #13350
            vcvt(cast_13, va3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13351
            vmula(ao0, cast_13, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #13352
            vector_f32 cast_14; // #13353
            vcvt(cast_14, vb3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13354
            vmula(be0, cast_14, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #13355
            vector_f32 cast_15; // #13356
            vcvt(cast_15, vb3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13357
            vmula(bo0, cast_15, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #13358
            vector_f32 p4; // #13359
            vlds(p4, (__ubuf__ float *)prob_win_raw, mb + 4, BRC_B32); // #7105 #13360
            vector_bf16 va4; // #13361
            vlds(va4, (__ubuf__ bfloat16_t *)y_in1, add_4, NORM); // #13362
            vector_bf16 vb4; // #13363
            vlds(vb4, (__ubuf__ bfloat16_t *)y_in1, add_5, NORM); // #13364
            vector_f32 cast_16; // #13365
            vcvt(cast_16, va4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13366
            vmula(ae0, cast_16, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #13367
            vector_f32 cast_17; // #13368
            vcvt(cast_17, va4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13369
            vmula(ao0, cast_17, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #13370
            vector_f32 cast_18; // #13371
            vcvt(cast_18, vb4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13372
            vmula(be0, cast_18, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #13373
            vector_f32 cast_19; // #13374
            vcvt(cast_19, vb4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13375
            vmula(bo0, cast_19, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #13376
            vector_f32 p5; // #13377
            vlds(p5, (__ubuf__ float *)prob_win_raw, mb + 5, BRC_B32); // #7119 #13378
            vector_bf16 va5; // #13379
            vlds(va5, (__ubuf__ bfloat16_t *)y_in1, add_7, NORM); // #13380
            vector_bf16 vb5; // #13381
            vlds(vb5, (__ubuf__ bfloat16_t *)y_in1, add_8, NORM); // #13382
            vector_f32 cast_20; // #13383
            vcvt(cast_20, va5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13384
            vmula(ae0, cast_20, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #13385
            vector_f32 cast_21; // #13386
            vcvt(cast_21, va5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13387
            vmula(ao0, cast_21, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #13388
            vector_f32 cast_22; // #13389
            vcvt(cast_22, vb5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13390
            vmula(be0, cast_22, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #13391
            vector_f32 cast_23; // #13392
            vcvt(cast_23, vb5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13393
            vmula(bo0, cast_23, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #13394
            vector_bf16 ce0; // #13395
            vcvt(ce0, ae0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #13396
            vector_bf16 co0; // #13397
            vcvt(co0, ao0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #13398
            vector_u16 &reinterpret = (vector_u16 &)ce0; // #13399
            vector_u16 &reinterpret_1 = (vector_u16 &)co0; // #13400
            vector_u16 h0_u16; // #13401
            vor(h0_u16, reinterpret, reinterpret_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13402
            vector_bf16 &reinterpret_2 = (vector_bf16 &)h0_u16; // #13403
            vsts((vector_u16 &)reinterpret_2, (__ubuf__ uint16_t *)(out_buf + (r0)), 0, NORM_B16,
                pset_b8(PAT_ALL)); // #13404
            vector_bf16 ce1; // #13405
            vcvt(ce1, be0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #13406
            vector_bf16 co1; // #13407
            vcvt(co1, bo0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #13408
            vector_u16 &reinterpret_3 = (vector_u16 &)ce1; // #13409
            vector_u16 &reinterpret_4 = (vector_u16 &)co1; // #13410
            vector_u16 h1_u16; // #13411
            vor(h1_u16, reinterpret_3, reinterpret_4, pset_b8(PAT_ALL), MODE_ZEROING); // #13412
            vector_bf16 &reinterpret_5 = (vector_bf16 &)h1_u16; // #13413
            vsts((vector_u16 &)reinterpret_5, (__ubuf__ uint16_t *)(out_buf + (r1)), 0, NORM_B16,
                pset_b8(PAT_ALL)); // #13414
        }
    }
}

__aicore__ inline void vf_mx_unpermute_tail_batch(
    __ubuf__ bfloat16_t *y_tail_in, __ubuf__ float *prob_chunk, __ubuf__ bfloat16_t *out_buf, int32_t n_rows) {
    __VEC_SCOPE__ {
        if (n_rows > 0) { // #7286 #7400
            const int32_t rows = Min(Max(n_rows, 1), 7); // #7287 #7288
            for (uint16_t ti = 0; ti < rows; ti += 1) { // #14331
                const int32_t mb = ti * 6; // #7289
                const int32_t base_r = ti * 1536; // #7291
                const int32_t r0 = ti * 256; // #7292
                const int32_t r1 = r0 + 128; // #7293
                vector_f32 p0; // #13415
                vlds(p0, (__ubuf__ float *)prob_chunk, mb, BRC_B32); // #13416
                vector_bf16 va0; // #13417
                vlds(va0, (__ubuf__ bfloat16_t *)y_tail_in, base_r, NORM); // #13418
                vector_bf16 vb0; // #13419
                vlds(vb0, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 128, NORM); // #7299 #13420
                vector_f32 cast; // #13421
                vcvt(cast, va0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13422
                vector_f32 ae0; // #13423
                vmul(ae0, cast, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #13424
                vector_f32 cast_1; // #13425
                vcvt(cast_1, va0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13426
                vector_f32 ao0; // #13427
                vmul(ao0, cast_1, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #13428
                vector_f32 cast_2; // #13429
                vcvt(cast_2, vb0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13430
                vector_f32 be0; // #13431
                vmul(be0, cast_2, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #13432
                vector_f32 cast_3; // #13433
                vcvt(cast_3, vb0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13434
                vector_f32 bo0; // #13435
                vmul(bo0, cast_3, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #13436
                vector_f32 p1; // #13437
                vlds(p1, (__ubuf__ float *)prob_chunk, mb + 1, BRC_B32); // #7309 #13438
                vector_bf16 va1; // #13439
                vlds(va1, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 256, NORM); // #7311 #13440
                vector_bf16 vb1; // #13441
                vlds(vb1, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 384, NORM); // #7314 #13442
                vector_f32 cast_4; // #13443
                vcvt(cast_4, va1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13444
                vmula(ae0, cast_4, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #13445
                vector_f32 cast_5; // #13446
                vcvt(cast_5, va1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13447
                vmula(ao0, cast_5, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #13448
                vector_f32 cast_6; // #13449
                vcvt(cast_6, vb1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13450
                vmula(be0, cast_6, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #13451
                vector_f32 cast_7; // #13452
                vcvt(cast_7, vb1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13453
                vmula(bo0, cast_7, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #13454
                vector_f32 p2; // #13455
                vlds(p2, (__ubuf__ float *)prob_chunk, mb + 2, BRC_B32); // #7324 #13456
                vector_bf16 va2; // #13457
                vlds(va2, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 512, NORM); // #7326 #13458
                vector_bf16 vb2; // #13459
                vlds(vb2, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 640, NORM); // #7329 #13460
                vector_f32 cast_8; // #13461
                vcvt(cast_8, va2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13462
                vmula(ae0, cast_8, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #13463
                vector_f32 cast_9; // #13464
                vcvt(cast_9, va2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13465
                vmula(ao0, cast_9, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #13466
                vector_f32 cast_10; // #13467
                vcvt(cast_10, vb2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13468
                vmula(be0, cast_10, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #13469
                vector_f32 cast_11; // #13470
                vcvt(cast_11, vb2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13471
                vmula(bo0, cast_11, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #13472
                vector_f32 p3; // #13473
                vlds(p3, (__ubuf__ float *)prob_chunk, mb + 3, BRC_B32); // #7339 #13474
                vector_bf16 va3; // #13475
                vlds(va3, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 768, NORM); // #7341 #13476
                vector_bf16 vb3; // #13477
                vlds(vb3, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 896, NORM); // #7344 #13478
                vector_f32 cast_12; // #13479
                vcvt(cast_12, va3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13480
                vmula(ae0, cast_12, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #13481
                vector_f32 cast_13; // #13482
                vcvt(cast_13, va3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13483
                vmula(ao0, cast_13, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #13484
                vector_f32 cast_14; // #13485
                vcvt(cast_14, vb3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13486
                vmula(be0, cast_14, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #13487
                vector_f32 cast_15; // #13488
                vcvt(cast_15, vb3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13489
                vmula(bo0, cast_15, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #13490
                vector_f32 p4; // #13491
                vlds(p4, (__ubuf__ float *)prob_chunk, mb + 4, BRC_B32); // #7354 #13492
                vector_bf16 va4; // #13493
                vlds(va4, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1024, NORM); // #7356 #13494
                vector_bf16 vb4; // #13495
                vlds(vb4, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1152, NORM); // #7359 #13496
                vector_f32 cast_16; // #13497
                vcvt(cast_16, va4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13498
                vmula(ae0, cast_16, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #13499
                vector_f32 cast_17; // #13500
                vcvt(cast_17, va4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13501
                vmula(ao0, cast_17, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #13502
                vector_f32 cast_18; // #13503
                vcvt(cast_18, vb4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13504
                vmula(be0, cast_18, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #13505
                vector_f32 cast_19; // #13506
                vcvt(cast_19, vb4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13507
                vmula(bo0, cast_19, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #13508
                vector_f32 p5; // #13509
                vlds(p5, (__ubuf__ float *)prob_chunk, mb + 5, BRC_B32); // #7369 #13510
                vector_bf16 va5; // #13511
                vlds(va5, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1280, NORM); // #7371 #13512
                vector_bf16 vb5; // #13513
                vlds(vb5, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1408, NORM); // #7374 #13514
                vector_f32 cast_20; // #13515
                vcvt(cast_20, va5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13516
                vmula(ae0, cast_20, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #13517
                vector_f32 cast_21; // #13518
                vcvt(cast_21, va5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13519
                vmula(ao0, cast_21, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #13520
                vector_f32 cast_22; // #13521
                vcvt(cast_22, vb5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13522
                vmula(be0, cast_22, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #13523
                vector_f32 cast_23; // #13524
                vcvt(cast_23, vb5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13525
                vmula(bo0, cast_23, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #13526
                vector_bf16 ce0; // #13527
                vcvt(ce0, ae0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #13528
                vector_bf16 co0; // #13529
                vcvt(co0, ao0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #13530
                vector_u16 &reinterpret = (vector_u16 &)ce0; // #13531
                vector_u16 &reinterpret_1 = (vector_u16 &)co0; // #13532
                vector_u16 h0_u16; // #13533
                vor(h0_u16, reinterpret, reinterpret_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13534
                vector_bf16 &reinterpret_2 = (vector_bf16 &)h0_u16; // #13535
                vsts((vector_u16 &)reinterpret_2, (__ubuf__ uint16_t *)(out_buf + (r0)), 0, NORM_B16,
                    pset_b8(PAT_ALL)); // #13536
                vector_bf16 ce1; // #13537
                vcvt(ce1, be0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #13538
                vector_bf16 co1; // #13539
                vcvt(co1, bo0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #13540
                vector_u16 &reinterpret_3 = (vector_u16 &)ce1; // #13541
                vector_u16 &reinterpret_4 = (vector_u16 &)co1; // #13542
                vector_u16 h1_u16; // #13543
                vor(h1_u16, reinterpret_3, reinterpret_4, pset_b8(PAT_ALL), MODE_ZEROING); // #13544
                vector_bf16 &reinterpret_5 = (vector_bf16 &)h1_u16; // #13545
                vsts((vector_u16 &)reinterpret_5, (__ubuf__ uint16_t *)(out_buf + (r1)), 0, NORM_B16,
                    pset_b8(PAT_ALL)); // #13546
            }
        }
    }
}

__aicore__ inline void vf_mx_swiglu7_mxfp4_128_f16_2r(__ubuf__ half *g_f16, __ubuf__ half *u_f16,
    __ubuf__ bfloat16_t *h_bf16, __ubuf__ half *cg_buf_f16, __ubuf__ uint32_t *inv_buf, __ubuf__ uint8_t *dst_q_half,
    __ubuf__ uint8_t *dst_s, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 128); // #7524
        vector_align st_state; // #13547
        __ubuf__ half *cg_cur = cg_buf_f16; // #13548
        const int32_t idiv_36 = rows + 1; // #16963
        const int32_t ceil_div = idiv_36 / 2; // #7527
        for (uint16_t p = 0; p < ceil_div; p += 1) { // #14332
            const int32_t o0 = p * 256; // #7530
            const int32_t o1 = o0 + 128; // #7531
            vector_f16 load; // #13549
            vlds(load, (__ubuf__ half *)(g_f16 + (o0)), 0, NORM); // #13550
            vector_f16 min_; // #13551
            vmins(min_, load, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13552
            vector_f16 g0; // #13553
            vmaxs(g0, min_, (half)(-6.25f), pset_b8(PAT_ALL), MODE_ZEROING); // #13554
            vector_f16 load_1; // #13555
            vlds(load_1, (__ubuf__ half *)(u_f16 + (o0)), 0, NORM); // #13556
            vector_f16 min_1; // #13557
            vmins(min_1, load_1, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13558
            vector_f16 u0; // #13559
            vmaxs(u0, min_1, (half)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13560
            vector_f16 load_2; // #13561
            vlds(load_2, (__ubuf__ half *)(g_f16 + (o1)), 0, NORM); // #13562
            vector_f16 min_2; // #13563
            vmins(min_2, load_2, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13564
            vector_f16 g1; // #13565
            vmaxs(g1, min_2, (half)(-6.25f), pset_b8(PAT_ALL), MODE_ZEROING); // #13566
            vector_f16 load_3; // #13567
            vlds(load_3, (__ubuf__ half *)(u_f16 + (o1)), 0, NORM); // #13568
            vector_f16 min_3; // #13569
            vmins(min_3, load_3, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13570
            vector_f16 u1; // #13571
            vmaxs(u1, min_3, (half)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13572
            vmadd(u0, g0, g0, pset_b8(PAT_ALL), MODE_ZEROING); // #13573
            vmadd(u1, g1, g1, pset_b8(PAT_ALL), MODE_ZEROING); // #13574
            vector_f16 mul; // #13575
            vmuls(mul, g0, (half)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING); // #13576
            vector_f16 e0; // #13577
            vexp(e0, mul, pset_b8(PAT_ALL), MODE_ZEROING); // #13578
            vector_f16 mul_1; // #13579
            vmuls(mul_1, g1, (half)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING); // #13580
            vector_f16 e1; // #13581
            vexp(e1, mul_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13582
            vector_f16 add; // #13583
            vadds(add, e0, (half)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13584
            vector_f16 r0; // #13585
            vdiv(r0, u0, add, pset_b8(PAT_ALL), MODE_ZEROING); // #13586
            vector_f16 add_1; // #13587
            vadds(add_1, e1, (half)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13588
            vector_f16 r1; // #13589
            vdiv(r1, u1, add_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13590
            vector_bf16 cast; // #13591
            vcvt(cast, r0, pset_b8(PAT_ALL), ROUND_R, MODE_ZEROING); // #13592
            vsts((vector_u16 &)cast, (__ubuf__ uint16_t *)(h_bf16 + (o0)), 0, NORM_B16, pset_b8(PAT_ALL)); // #13593
            vector_bf16 cast_1; // #13594
            vcvt(cast_1, r1, pset_b8(PAT_ALL), ROUND_R, MODE_ZEROING); // #13595
            vsts((vector_u16 &)cast_1, (__ubuf__ uint16_t *)(h_bf16 + (o1)), 0, NORM_B16, pset_b8(PAT_ALL)); // #13596
            vector_f16 abs_; // #13597
            vabs(abs_, r0, pset_b8(PAT_ALL), MODE_ZEROING); // #13598
            vector_f16 c0; // #13599
            vcgmax(c0, abs_, pset_b8(PAT_ALL), MODE_ZEROING); // #13600
            vector_f16 abs_1; // #13601
            vabs(abs_1, r1, pset_b8(PAT_ALL), MODE_ZEROING); // #13602
            vector_f16 c1; // #13603
            vcgmax(c1, abs_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13604
            vstus(st_state, (uint32_t)(8), (vector_u16 &)c0, (__ubuf__ uint16_t *&)cg_cur, POST_UPDATE); // #13605
            vstus(st_state, (uint32_t)(8), (vector_u16 &)c1, (__ubuf__ uint16_t *&)cg_cur, POST_UPDATE); // #13606
        }
        vstas(st_state, (__ubuf__ uint16_t *&)cg_cur, (int32_t)(0), POST_UPDATE); // #13607
        mem_bar(VST_VLD); // #13608
        vector_u32 c_254; // #13609
        vbr(c_254, (uint32_t)(254U)); // #13610
        const int32_t idiv_37 = rows + 63; // #16964
        const int32_t ceil_div_1 = idiv_37 / 64; // #7581
        for (uint16_t h2 = 0; h2 < ceil_div_1; h2 += 1) { // #14333
            const int32_t co = h2 * 512; // #7584
            const int32_t so0 = h2 * 256; // #7585
            const int32_t so1 = so0 + 64; // #7586
            const int32_t so2 = so0 + 128; // #7587
            const int32_t so3 = so0 + 192; // #7588
            vector_f16 l0; // #13611
            vlds(l0, (__ubuf__ half *)(cg_buf_f16 + (co)), 0, NORM); // #13612
            const int32_t add_3 = co + 128; // #7591
            vector_f16 l1; // #13613
            vlds(l1, (__ubuf__ half *)(cg_buf_f16 + (add_3)), 0, NORM); // #13614
            const int32_t add_4 = co + 256; // #7593
            vector_f16 l2; // #13615
            vlds(l2, (__ubuf__ half *)(cg_buf_f16 + (add_4)), 0, NORM); // #13616
            const int32_t add_5 = co + 384; // #7595
            vector_f16 l3; // #13617
            vlds(l3, (__ubuf__ half *)(cg_buf_f16 + (add_5)), 0, NORM); // #13618
            vector_f32 cast_2; // #13619
            vcvt(cast_2, l0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13620
            vector_f32 cast_3; // #13621
            vcvt(cast_3, l0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13622
            vector_f32 max_3; // #13623
            vmax(max_3, cast_2, cast_3, pset_b8(PAT_ALL), MODE_ZEROING); // #13624
            vector_f32 vm0; // #13625
            vmuls(vm0, max_3, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING); // #13626
            vector_f32 cast_4; // #13627
            vcvt(cast_4, l1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13628
            vector_f32 cast_5; // #13629
            vcvt(cast_5, l1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13630
            vector_f32 max_4; // #13631
            vmax(max_4, cast_4, cast_5, pset_b8(PAT_ALL), MODE_ZEROING); // #13632
            vector_f32 vm1; // #13633
            vmuls(vm1, max_4, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING); // #13634
            vector_f32 cast_6; // #13635
            vcvt(cast_6, l2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13636
            vector_f32 cast_7; // #13637
            vcvt(cast_7, l2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13638
            vector_f32 max_5; // #13639
            vmax(max_5, cast_6, cast_7, pset_b8(PAT_ALL), MODE_ZEROING); // #13640
            vector_f32 vm2; // #13641
            vmuls(vm2, max_5, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING); // #13642
            vector_f32 cast_8; // #13643
            vcvt(cast_8, l3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13644
            vector_f32 cast_9; // #13645
            vcvt(cast_9, l3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13646
            vector_f32 max_6; // #13647
            vmax(max_6, cast_8, cast_9, pset_b8(PAT_ALL), MODE_ZEROING); // #13648
            vector_f32 vm3; // #13649
            vmuls(vm3, max_6, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING); // #13650
            vector_u32 &reinterpret = (vector_u32 &)vm0; // #13651
            vector_u32 add_6; // #13652
            vadds(add_6, reinterpret, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #13653
            vector_u32 shift_right; // #13654
            vshrs(shift_right, add_6, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13655
            vector_u32 max_7; // #13656
            vmaxs(max_7, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #13657
            vector_u32 e0_1; // #13658
            vmins(e0_1, max_7, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #13659
            vector_u32 &reinterpret_1 = (vector_u32 &)vm1; // #13660
            vector_u32 add_7; // #13661
            vadds(add_7, reinterpret_1, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #13662
            vector_u32 shift_right_1; // #13663
            vshrs(shift_right_1, add_7, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13664
            vector_u32 max_8; // #13665
            vmaxs(max_8, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #13666
            vector_u32 e1_1; // #13667
            vmins(e1_1, max_8, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #13668
            vector_u32 &reinterpret_2 = (vector_u32 &)vm2; // #13669
            vector_u32 add_8; // #13670
            vadds(add_8, reinterpret_2, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #13671
            vector_u32 shift_right_2; // #13672
            vshrs(shift_right_2, add_8, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13673
            vector_u32 max_9; // #13674
            vmaxs(max_9, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #13675
            vector_u32 e2; // #13676
            vmins(e2, max_9, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #13677
            vector_u32 &reinterpret_3 = (vector_u32 &)vm3; // #13678
            vector_u32 add_9; // #13679
            vadds(add_9, reinterpret_3, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #13680
            vector_u32 shift_right_3; // #13681
            vshrs(shift_right_3, add_9, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13682
            vector_u32 max_10; // #13683
            vmaxs(max_10, shift_right_3, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #13684
            vector_u32 e3; // #13685
            vmins(e3, max_10, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #13686
            vector_u32 sub; // #13687
            vsub(sub, c_254, e0_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13688
            vector_u32 iv0; // #13689
            vshls(iv0, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13690
            vector_u32 sub_1; // #13691
            vsub(sub_1, c_254, e1_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13692
            vector_u32 iv1; // #13693
            vshls(iv1, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13694
            vector_u32 sub_2; // #13695
            vsub(sub_2, c_254, e2, pset_b8(PAT_ALL), MODE_ZEROING); // #13696
            vector_u32 iv2; // #13697
            vshls(iv2, sub_2, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13698
            vector_u32 sub_3; // #13699
            vsub(sub_3, c_254, e3, pset_b8(PAT_ALL), MODE_ZEROING); // #13700
            vector_u32 iv3; // #13701
            vshls(iv3, sub_3, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13702
            vector_u8 &reinterpret_4 = (vector_u8 &)e0_1; // #13703
            vsts((vector_u8 &)reinterpret_4, (__ubuf__ uint8_t *)dst_s, so0, PK4_B32, pset_b8(PAT_ALL)); // #13704
            vector_u8 &reinterpret_5 = (vector_u8 &)e1_1; // #13705
            vsts((vector_u8 &)reinterpret_5, (__ubuf__ uint8_t *)dst_s, so1, PK4_B32, pset_b8(PAT_ALL)); // #13706
            vector_u8 &reinterpret_6 = (vector_u8 &)e2; // #13707
            vsts((vector_u8 &)reinterpret_6, (__ubuf__ uint8_t *)dst_s, so2, PK4_B32, pset_b8(PAT_ALL)); // #13708
            vector_u8 &reinterpret_7 = (vector_u8 &)e3; // #13709
            vsts((vector_u8 &)reinterpret_7, (__ubuf__ uint8_t *)dst_s, so3, PK4_B32, pset_b8(PAT_ALL)); // #13710
            vector_u32 shift_right_4; // #13711
            vshrs(shift_right_4, iv0, 16, pset_b8(PAT_ALL), MODE_ZEROING); // #13712
            vector_u32 iv0_p; // #13713
            vor(iv0_p, iv0, shift_right_4, pset_b8(PAT_ALL), MODE_ZEROING); // #13714
            vector_u32 shift_right_5; // #13715
            vshrs(shift_right_5, iv1, 16, pset_b8(PAT_ALL), MODE_ZEROING); // #13716
            vector_u32 iv1_p; // #13717
            vor(iv1_p, iv1, shift_right_5, pset_b8(PAT_ALL), MODE_ZEROING); // #13718
            vector_u32 shift_right_6; // #13719
            vshrs(shift_right_6, iv2, 16, pset_b8(PAT_ALL), MODE_ZEROING); // #13720
            vector_u32 iv2_p; // #13721
            vor(iv2_p, iv2, shift_right_6, pset_b8(PAT_ALL), MODE_ZEROING); // #13722
            vector_u32 shift_right_7; // #13723
            vshrs(shift_right_7, iv3, 16, pset_b8(PAT_ALL), MODE_ZEROING); // #13724
            vector_u32 iv3_p; // #13725
            vor(iv3_p, iv3, shift_right_7, pset_b8(PAT_ALL), MODE_ZEROING); // #13726
            vsts((vector_u32 &)iv0_p, (vector_u32 &)iv0_p, (__ubuf__ uint32_t *)inv_buf, co, INTLV_B32,
                pset_b8(PAT_ALL)); // #13727
            vsts((vector_u32 &)iv1_p, (vector_u32 &)iv1_p, (__ubuf__ uint32_t *)inv_buf, add_3, INTLV_B32,
                pset_b8(PAT_ALL)); // #13728
            vsts((vector_u32 &)iv2_p, (vector_u32 &)iv2_p, (__ubuf__ uint32_t *)inv_buf, add_4, INTLV_B32,
                pset_b8(PAT_ALL)); // #13729
            vsts((vector_u32 &)iv3_p, (vector_u32 &)iv3_p, (__ubuf__ uint32_t *)inv_buf, add_5, INTLV_B32,
                pset_b8(PAT_ALL)); // #13730
        }
        mem_bar(VST_VLD); // #13731
        const int32_t idiv_38 = rows + 3; // #16965
        const int32_t ceil_div_2 = idiv_38 / 4; // #7696
        for (uint16_t q = 0; q < ceil_div_2; q += 1) { // #14334
            const int32_t mul_6 = q * 512; // #7701
            vector_bf16 y0_; // #13732
            vlds(y0_, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_6)), 0, NORM); // #13733
            const int32_t mul_7 = q * 32; // #7704
            vector_u32 s0; // #13734
            vlds((vector_u32 &)s0, (__ubuf__ uint32_t *)(inv_buf + (mul_7)), 0, E2B_B32); // #13735
            const int32_t mul_8 = mul_6 + 128; // #7707
            vector_bf16 y1_; // #13736
            vlds(y1_, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_8)), 0, NORM); // #13737
            const int32_t mul_9 = mul_7 + 8; // #7710
            vector_u32 s1; // #13738
            vlds((vector_u32 &)s1, (__ubuf__ uint32_t *)(inv_buf + (mul_9)), 0, E2B_B32); // #13739
            const int32_t mul_10 = mul_6 + 256; // #7713
            vector_bf16 y2; // #13740
            vlds(y2, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_10)), 0, NORM); // #13741
            const int32_t mul_11 = mul_7 + 16; // #7716
            vector_u32 s2; // #13742
            vlds((vector_u32 &)s2, (__ubuf__ uint32_t *)(inv_buf + (mul_11)), 0, E2B_B32); // #13743
            const int32_t mul_12 = mul_6 + 384; // #7719
            vector_bf16 y3; // #13744
            vlds(y3, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_12)), 0, NORM); // #13745
            const int32_t mul_13 = mul_7 + 24; // #7722
            vector_u32 s3; // #13746
            vlds((vector_u32 &)s3, (__ubuf__ uint32_t *)(inv_buf + (mul_13)), 0, E2B_B32); // #13747
            vector_bf16 &reinterpret_8 = (vector_bf16 &)s0; // #16912
            vector_bf16 x0; // #13751
            vmul(x0, y0_, reinterpret_8, pset_b8(PAT_ALL), MODE_ZEROING); // #13752
            vector_bf16 &reinterpret_9 = (vector_bf16 &)s1; // #16913
            vector_bf16 x1; // #13756
            vmul(x1, y1_, reinterpret_9, pset_b8(PAT_ALL), MODE_ZEROING); // #13757
            vector_bf16 &reinterpret_10 = (vector_bf16 &)s2; // #16914
            vector_bf16 x2; // #13761
            vmul(x2, y2, reinterpret_10, pset_b8(PAT_ALL), MODE_ZEROING); // #13762
            vector_bf16 &reinterpret_11 = (vector_bf16 &)s3; // #16915
            vector_bf16 x3; // #13766
            vmul(x3, y3, reinterpret_11, pset_b8(PAT_ALL), MODE_ZEROING); // #13767
            vector_f4e2m1x2 fp0; // #13768
            vcvt(fp0, x0, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING); // #13769
            vector_f4e2m1x2 fp1; // #13770
            vcvt(fp1, x1, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING); // #13771
            vector_f4e2m1x2 fp2; // #13772
            vcvt(fp2, x2, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING); // #13773
            vector_f4e2m1x2 fp3; // #13774
            vcvt(fp3, x3, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING); // #13775
            vector_u8 &reinterpret_12 = (vector_u8 &)fp0; // #16916
            vsts((vector_u8 &)reinterpret_12, (__ubuf__ uint8_t *)dst_q_half, mul_6, PK4_B32,
                pset_b8(PAT_ALL)); // #13779
            vector_u8 &reinterpret_13 = (vector_u8 &)fp1; // #16917
            vsts((vector_u8 &)reinterpret_13, (__ubuf__ uint8_t *)dst_q_half, mul_8, PK4_B32,
                pset_b8(PAT_ALL)); // #13783
            vector_u8 &reinterpret_14 = (vector_u8 &)fp2; // #16918
            vsts((vector_u8 &)reinterpret_14, (__ubuf__ uint8_t *)dst_q_half, mul_10, PK4_B32,
                pset_b8(PAT_ALL)); // #13787
            vector_u8 &reinterpret_15 = (vector_u8 &)fp3; // #16919
            vsts((vector_u8 &)reinterpret_15, (__ubuf__ uint8_t *)dst_q_half, mul_12, PK4_B32,
                pset_b8(PAT_ALL)); // #13791
        }
    }
}

__aicore__ inline void vf_mx_save_prob_chunk_64(__ubuf__ float *prob_win_raw, int32_t src_cidx) {
    __VEC_SCOPE__ {
        const int32_t c = Min(Max(src_cidx, 0), 7); // #7854 #7855
        vector_f32 v; // #13792
        vlds(v, (__ubuf__ float *)prob_win_raw, c * 48, NORM); // #7856 #13793
        vsts((vector_u32 &)v, (__ubuf__ uint32_t *)(prob_win_raw + (384)), 0, NORM_B32, pset_b8(PAT_ALL)); // #13794
    }
}

__aicore__ inline void vf_mx_swiglu7_mxfp4_128_f16_2r_1(__ubuf__ half *g_f16, __ubuf__ half *u_f16,
    __ubuf__ bfloat16_t *h_bf16, __ubuf__ half *cg_buf_f16, __ubuf__ uint32_t *inv_buf, __ubuf__ uint8_t *dst_q_half,
    __ubuf__ uint8_t *dst_s, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 128); // #8029
        vector_align st_state; // #13795
        __ubuf__ half *cg_cur = cg_buf_f16; // #13796
        const int32_t idiv_39 = rows + 1; // #16966
        const int32_t ceil_div = idiv_39 / 2; // #8032
        for (uint16_t p = 0; p < ceil_div; p += 1) { // #14335
            const int32_t o0 = p * 256; // #8035
            const int32_t o1 = o0 + 128; // #8036
            vector_f16 load; // #13797
            vlds(load, (__ubuf__ half *)(g_f16 + (o0)), 0, NORM); // #13798
            vector_f16 min_; // #13799
            vmins(min_, load, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13800
            vector_f16 g0; // #13801
            vmaxs(g0, min_, (half)(-6.25f), pset_b8(PAT_ALL), MODE_ZEROING); // #13802
            vector_f16 load_1; // #13803
            vlds(load_1, (__ubuf__ half *)(u_f16 + (o0)), 0, NORM); // #13804
            vector_f16 min_1; // #13805
            vmins(min_1, load_1, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13806
            vector_f16 u0; // #13807
            vmaxs(u0, min_1, (half)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13808
            vector_f16 load_2; // #13809
            vlds(load_2, (__ubuf__ half *)(g_f16 + (o1)), 0, NORM); // #13810
            vector_f16 min_2; // #13811
            vmins(min_2, load_2, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13812
            vector_f16 g1; // #13813
            vmaxs(g1, min_2, (half)(-6.25f), pset_b8(PAT_ALL), MODE_ZEROING); // #13814
            vector_f16 load_3; // #13815
            vlds(load_3, (__ubuf__ half *)(u_f16 + (o1)), 0, NORM); // #13816
            vector_f16 min_3; // #13817
            vmins(min_3, load_3, (half)(7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13818
            vector_f16 u1; // #13819
            vmaxs(u1, min_3, (half)(-7.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13820
            vmadd(u0, g0, g0, pset_b8(PAT_ALL), MODE_ZEROING); // #13821
            vmadd(u1, g1, g1, pset_b8(PAT_ALL), MODE_ZEROING); // #13822
            vector_f16 mul; // #13823
            vmuls(mul, g0, (half)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING); // #13824
            vector_f16 e0; // #13825
            vexp(e0, mul, pset_b8(PAT_ALL), MODE_ZEROING); // #13826
            vector_f16 mul_1; // #13827
            vmuls(mul_1, g1, (half)(-1.7020000219345093f), pset_b8(PAT_ALL), MODE_ZEROING); // #13828
            vector_f16 e1; // #13829
            vexp(e1, mul_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13830
            vector_f16 add; // #13831
            vadds(add, e0, (half)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13832
            vector_f16 r0; // #13833
            vdiv(r0, u0, add, pset_b8(PAT_ALL), MODE_ZEROING); // #13834
            vector_f16 add_1; // #13835
            vadds(add_1, e1, (half)(1.0f), pset_b8(PAT_ALL), MODE_ZEROING); // #13836
            vector_f16 r1; // #13837
            vdiv(r1, u1, add_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13838
            vector_bf16 cast; // #13839
            vcvt(cast, r0, pset_b8(PAT_ALL), ROUND_R, MODE_ZEROING); // #13840
            vsts((vector_u16 &)cast, (__ubuf__ uint16_t *)(h_bf16 + (o0)), 0, NORM_B16, pset_b8(PAT_ALL)); // #13841
            vector_bf16 cast_1; // #13842
            vcvt(cast_1, r1, pset_b8(PAT_ALL), ROUND_R, MODE_ZEROING); // #13843
            vsts((vector_u16 &)cast_1, (__ubuf__ uint16_t *)(h_bf16 + (o1)), 0, NORM_B16, pset_b8(PAT_ALL)); // #13844
            vector_f16 abs_; // #13845
            vabs(abs_, r0, pset_b8(PAT_ALL), MODE_ZEROING); // #13846
            vector_f16 c0; // #13847
            vcgmax(c0, abs_, pset_b8(PAT_ALL), MODE_ZEROING); // #13848
            vector_f16 abs_1; // #13849
            vabs(abs_1, r1, pset_b8(PAT_ALL), MODE_ZEROING); // #13850
            vector_f16 c1; // #13851
            vcgmax(c1, abs_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13852
            vstus(st_state, (uint32_t)(8), (vector_u16 &)c0, (__ubuf__ uint16_t *&)cg_cur, POST_UPDATE); // #13853
            vstus(st_state, (uint32_t)(8), (vector_u16 &)c1, (__ubuf__ uint16_t *&)cg_cur, POST_UPDATE); // #13854
        }
        vstas(st_state, (__ubuf__ uint16_t *&)cg_cur, (int32_t)(0), POST_UPDATE); // #13855
        mem_bar(VST_VLD); // #13856
        vector_u32 c_254; // #13857
        vbr(c_254, (uint32_t)(254U)); // #13858
        const int32_t idiv_40 = rows + 63; // #16967
        const int32_t ceil_div_1 = idiv_40 / 64; // #8086
        for (uint16_t h2 = 0; h2 < ceil_div_1; h2 += 1) { // #14336
            const int32_t co = h2 * 512; // #8089
            const int32_t so0 = h2 * 256; // #8090
            const int32_t so1 = so0 + 64; // #8091
            const int32_t so2 = so0 + 128; // #8092
            const int32_t so3 = so0 + 192; // #8093
            vector_f16 l0; // #13859
            vlds(l0, (__ubuf__ half *)(cg_buf_f16 + (co)), 0, NORM); // #13860
            const int32_t add_3 = co + 128; // #8096
            vector_f16 l1; // #13861
            vlds(l1, (__ubuf__ half *)(cg_buf_f16 + (add_3)), 0, NORM); // #13862
            const int32_t add_4 = co + 256; // #8098
            vector_f16 l2; // #13863
            vlds(l2, (__ubuf__ half *)(cg_buf_f16 + (add_4)), 0, NORM); // #13864
            const int32_t add_5 = co + 384; // #8100
            vector_f16 l3; // #13865
            vlds(l3, (__ubuf__ half *)(cg_buf_f16 + (add_5)), 0, NORM); // #13866
            vector_f32 cast_2; // #13867
            vcvt(cast_2, l0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13868
            vector_f32 cast_3; // #13869
            vcvt(cast_3, l0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13870
            vector_f32 max_3; // #13871
            vmax(max_3, cast_2, cast_3, pset_b8(PAT_ALL), MODE_ZEROING); // #13872
            vector_f32 vm0; // #13873
            vmuls(vm0, max_3, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING); // #13874
            vector_f32 cast_4; // #13875
            vcvt(cast_4, l1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13876
            vector_f32 cast_5; // #13877
            vcvt(cast_5, l1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13878
            vector_f32 max_4; // #13879
            vmax(max_4, cast_4, cast_5, pset_b8(PAT_ALL), MODE_ZEROING); // #13880
            vector_f32 vm1; // #13881
            vmuls(vm1, max_4, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING); // #13882
            vector_f32 cast_6; // #13883
            vcvt(cast_6, l2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13884
            vector_f32 cast_7; // #13885
            vcvt(cast_7, l2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13886
            vector_f32 max_5; // #13887
            vmax(max_5, cast_6, cast_7, pset_b8(PAT_ALL), MODE_ZEROING); // #13888
            vector_f32 vm2; // #13889
            vmuls(vm2, max_5, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING); // #13890
            vector_f32 cast_8; // #13891
            vcvt(cast_8, l3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #13892
            vector_f32 cast_9; // #13893
            vcvt(cast_9, l3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #13894
            vector_f32 max_6; // #13895
            vmax(max_6, cast_8, cast_9, pset_b8(PAT_ALL), MODE_ZEROING); // #13896
            vector_f32 vm3; // #13897
            vmuls(vm3, max_6, (float)(0.13793103396892548f), pset_b8(PAT_ALL), MODE_ZEROING); // #13898
            vector_u32 &reinterpret = (vector_u32 &)vm0; // #13899
            vector_u32 add_6; // #13900
            vadds(add_6, reinterpret, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #13901
            vector_u32 shift_right; // #13902
            vshrs(shift_right, add_6, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13903
            vector_u32 max_7; // #13904
            vmaxs(max_7, shift_right, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #13905
            vector_u32 e0_1; // #13906
            vmins(e0_1, max_7, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #13907
            vector_u32 &reinterpret_1 = (vector_u32 &)vm1; // #13908
            vector_u32 add_7; // #13909
            vadds(add_7, reinterpret_1, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #13910
            vector_u32 shift_right_1; // #13911
            vshrs(shift_right_1, add_7, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13912
            vector_u32 max_8; // #13913
            vmaxs(max_8, shift_right_1, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #13914
            vector_u32 e1_1; // #13915
            vmins(e1_1, max_8, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #13916
            vector_u32 &reinterpret_2 = (vector_u32 &)vm2; // #13917
            vector_u32 add_8; // #13918
            vadds(add_8, reinterpret_2, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #13919
            vector_u32 shift_right_2; // #13920
            vshrs(shift_right_2, add_8, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13921
            vector_u32 max_9; // #13922
            vmaxs(max_9, shift_right_2, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #13923
            vector_u32 e2; // #13924
            vmins(e2, max_9, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #13925
            vector_u32 &reinterpret_3 = (vector_u32 &)vm3; // #13926
            vector_u32 add_9; // #13927
            vadds(add_9, reinterpret_3, (uint32_t)(8388607U), pset_b8(PAT_ALL), MODE_ZEROING); // #13928
            vector_u32 shift_right_3; // #13929
            vshrs(shift_right_3, add_9, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13930
            vector_u32 max_10; // #13931
            vmaxs(max_10, shift_right_3, (uint32_t)(1U), pset_b8(PAT_ALL), MODE_ZEROING); // #13932
            vector_u32 e3; // #13933
            vmins(e3, max_10, (uint32_t)(253U), pset_b8(PAT_ALL), MODE_ZEROING); // #13934
            vector_u32 sub; // #13935
            vsub(sub, c_254, e0_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13936
            vector_u32 iv0; // #13937
            vshls(iv0, sub, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13938
            vector_u32 sub_1; // #13939
            vsub(sub_1, c_254, e1_1, pset_b8(PAT_ALL), MODE_ZEROING); // #13940
            vector_u32 iv1; // #13941
            vshls(iv1, sub_1, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13942
            vector_u32 sub_2; // #13943
            vsub(sub_2, c_254, e2, pset_b8(PAT_ALL), MODE_ZEROING); // #13944
            vector_u32 iv2; // #13945
            vshls(iv2, sub_2, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13946
            vector_u32 sub_3; // #13947
            vsub(sub_3, c_254, e3, pset_b8(PAT_ALL), MODE_ZEROING); // #13948
            vector_u32 iv3; // #13949
            vshls(iv3, sub_3, 23, pset_b8(PAT_ALL), MODE_ZEROING); // #13950
            vector_u8 &reinterpret_4 = (vector_u8 &)e0_1; // #13951
            vsts((vector_u8 &)reinterpret_4, (__ubuf__ uint8_t *)dst_s, so0, PK4_B32, pset_b8(PAT_ALL)); // #13952
            vector_u8 &reinterpret_5 = (vector_u8 &)e1_1; // #13953
            vsts((vector_u8 &)reinterpret_5, (__ubuf__ uint8_t *)dst_s, so1, PK4_B32, pset_b8(PAT_ALL)); // #13954
            vector_u8 &reinterpret_6 = (vector_u8 &)e2; // #13955
            vsts((vector_u8 &)reinterpret_6, (__ubuf__ uint8_t *)dst_s, so2, PK4_B32, pset_b8(PAT_ALL)); // #13956
            vector_u8 &reinterpret_7 = (vector_u8 &)e3; // #13957
            vsts((vector_u8 &)reinterpret_7, (__ubuf__ uint8_t *)dst_s, so3, PK4_B32, pset_b8(PAT_ALL)); // #13958
            vector_u32 shift_right_4; // #13959
            vshrs(shift_right_4, iv0, 16, pset_b8(PAT_ALL), MODE_ZEROING); // #13960
            vector_u32 iv0_p; // #13961
            vor(iv0_p, iv0, shift_right_4, pset_b8(PAT_ALL), MODE_ZEROING); // #13962
            vector_u32 shift_right_5; // #13963
            vshrs(shift_right_5, iv1, 16, pset_b8(PAT_ALL), MODE_ZEROING); // #13964
            vector_u32 iv1_p; // #13965
            vor(iv1_p, iv1, shift_right_5, pset_b8(PAT_ALL), MODE_ZEROING); // #13966
            vector_u32 shift_right_6; // #13967
            vshrs(shift_right_6, iv2, 16, pset_b8(PAT_ALL), MODE_ZEROING); // #13968
            vector_u32 iv2_p; // #13969
            vor(iv2_p, iv2, shift_right_6, pset_b8(PAT_ALL), MODE_ZEROING); // #13970
            vector_u32 shift_right_7; // #13971
            vshrs(shift_right_7, iv3, 16, pset_b8(PAT_ALL), MODE_ZEROING); // #13972
            vector_u32 iv3_p; // #13973
            vor(iv3_p, iv3, shift_right_7, pset_b8(PAT_ALL), MODE_ZEROING); // #13974
            vsts((vector_u32 &)iv0_p, (vector_u32 &)iv0_p, (__ubuf__ uint32_t *)inv_buf, co, INTLV_B32,
                pset_b8(PAT_ALL)); // #13975
            vsts((vector_u32 &)iv1_p, (vector_u32 &)iv1_p, (__ubuf__ uint32_t *)inv_buf, add_3, INTLV_B32,
                pset_b8(PAT_ALL)); // #13976
            vsts((vector_u32 &)iv2_p, (vector_u32 &)iv2_p, (__ubuf__ uint32_t *)inv_buf, add_4, INTLV_B32,
                pset_b8(PAT_ALL)); // #13977
            vsts((vector_u32 &)iv3_p, (vector_u32 &)iv3_p, (__ubuf__ uint32_t *)inv_buf, add_5, INTLV_B32,
                pset_b8(PAT_ALL)); // #13978
        }
        mem_bar(VST_VLD); // #13979
        const int32_t idiv_41 = rows + 3; // #16968
        const int32_t ceil_div_2 = idiv_41 / 4; // #8201
        for (uint16_t q = 0; q < ceil_div_2; q += 1) { // #14337
            const int32_t mul_6 = q * 512; // #8206
            vector_bf16 y0_; // #13980
            vlds(y0_, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_6)), 0, NORM); // #13981
            const int32_t mul_7 = q * 32; // #8209
            vector_u32 s0; // #13982
            vlds((vector_u32 &)s0, (__ubuf__ uint32_t *)(inv_buf + (mul_7)), 0, E2B_B32); // #13983
            const int32_t mul_8 = mul_6 + 128; // #8212
            vector_bf16 y1_; // #13984
            vlds(y1_, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_8)), 0, NORM); // #13985
            const int32_t mul_9 = mul_7 + 8; // #8215
            vector_u32 s1; // #13986
            vlds((vector_u32 &)s1, (__ubuf__ uint32_t *)(inv_buf + (mul_9)), 0, E2B_B32); // #13987
            const int32_t mul_10 = mul_6 + 256; // #8218
            vector_bf16 y2; // #13988
            vlds(y2, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_10)), 0, NORM); // #13989
            const int32_t mul_11 = mul_7 + 16; // #8221
            vector_u32 s2; // #13990
            vlds((vector_u32 &)s2, (__ubuf__ uint32_t *)(inv_buf + (mul_11)), 0, E2B_B32); // #13991
            const int32_t mul_12 = mul_6 + 384; // #8224
            vector_bf16 y3; // #13992
            vlds(y3, (__ubuf__ bfloat16_t *)(h_bf16 + (mul_12)), 0, NORM); // #13993
            const int32_t mul_13 = mul_7 + 24; // #8227
            vector_u32 s3; // #13994
            vlds((vector_u32 &)s3, (__ubuf__ uint32_t *)(inv_buf + (mul_13)), 0, E2B_B32); // #13995
            vector_bf16 &reinterpret_8 = (vector_bf16 &)s0; // #16920
            vector_bf16 x0; // #13999
            vmul(x0, y0_, reinterpret_8, pset_b8(PAT_ALL), MODE_ZEROING); // #14000
            vector_bf16 &reinterpret_9 = (vector_bf16 &)s1; // #16921
            vector_bf16 x1; // #14004
            vmul(x1, y1_, reinterpret_9, pset_b8(PAT_ALL), MODE_ZEROING); // #14005
            vector_bf16 &reinterpret_10 = (vector_bf16 &)s2; // #16922
            vector_bf16 x2; // #14009
            vmul(x2, y2, reinterpret_10, pset_b8(PAT_ALL), MODE_ZEROING); // #14010
            vector_bf16 &reinterpret_11 = (vector_bf16 &)s3; // #16923
            vector_bf16 x3; // #14014
            vmul(x3, y3, reinterpret_11, pset_b8(PAT_ALL), MODE_ZEROING); // #14015
            vector_f4e2m1x2 fp0; // #14016
            vcvt(fp0, x0, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING); // #14017
            vector_f4e2m1x2 fp1; // #14018
            vcvt(fp1, x1, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING); // #14019
            vector_f4e2m1x2 fp2; // #14020
            vcvt(fp2, x2, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING); // #14021
            vector_f4e2m1x2 fp3; // #14022
            vcvt(fp3, x3, pset_b8(PAT_ALL), ROUND_R, PART_P0, MODE_ZEROING); // #14023
            vector_u8 &reinterpret_12 = (vector_u8 &)fp0; // #16924
            vsts((vector_u8 &)reinterpret_12, (__ubuf__ uint8_t *)dst_q_half, mul_6, PK4_B32,
                pset_b8(PAT_ALL)); // #14027
            vector_u8 &reinterpret_13 = (vector_u8 &)fp1; // #16925
            vsts((vector_u8 &)reinterpret_13, (__ubuf__ uint8_t *)dst_q_half, mul_8, PK4_B32,
                pset_b8(PAT_ALL)); // #14031
            vector_u8 &reinterpret_14 = (vector_u8 &)fp2; // #16926
            vsts((vector_u8 &)reinterpret_14, (__ubuf__ uint8_t *)dst_q_half, mul_10, PK4_B32,
                pset_b8(PAT_ALL)); // #14035
            vector_u8 &reinterpret_15 = (vector_u8 &)fp3; // #16927
            vsts((vector_u8 &)reinterpret_15, (__ubuf__ uint8_t *)dst_q_half, mul_12, PK4_B32,
                pset_b8(PAT_ALL)); // #14039
        }
    }
}

__aicore__ inline void vf_mx_unpermute_8x6_batch(
    __ubuf__ bfloat16_t *y_in0, __ubuf__ bfloat16_t *y_in1, __ubuf__ float *prob_chunk, __ubuf__ bfloat16_t *out_buf) {
    __VEC_SCOPE__ {
        for (uint16_t ti = 0; ti < 8; ti += 1) { // #14338
            const int32_t mb = ti * 6; // #11120
            const int32_t r0 = ti * 256; // #11121
            const int32_t r1 = r0 + 128; // #11122
            vector_f32 p0; // #14040
            vlds(p0, (__ubuf__ float *)prob_chunk, mb, BRC_B32); // #14041
            vector_bf16 va0; // #14042
            vlds(va0, (__ubuf__ bfloat16_t *)y_in0, r0, NORM); // #14043
            vector_bf16 vb0; // #14044
            vlds(vb0, (__ubuf__ bfloat16_t *)y_in0, r1, NORM); // #14045
            vector_f32 cast; // #14046
            vcvt(cast, va0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14047
            vector_f32 ae0; // #14048
            vmul(ae0, cast, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #14049
            vector_f32 cast_1; // #14050
            vcvt(cast_1, va0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14051
            vector_f32 ao0; // #14052
            vmul(ao0, cast_1, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #14053
            vector_f32 cast_2; // #14054
            vcvt(cast_2, vb0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14055
            vector_f32 be0; // #14056
            vmul(be0, cast_2, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #14057
            vector_f32 cast_3; // #14058
            vcvt(cast_3, vb0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14059
            vector_f32 bo0; // #14060
            vmul(bo0, cast_3, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #14061
            vector_f32 p1; // #14062
            vlds(p1, (__ubuf__ float *)prob_chunk, mb + 1, BRC_B32); // #11137 #14063
            const int32_t add_4 = r0 + 2048; // #11139
            vector_bf16 va1; // #14064
            vlds(va1, (__ubuf__ bfloat16_t *)y_in0, add_4, NORM); // #14065
            const int32_t add_5 = r0 + 2176; // #11141
            vector_bf16 vb1; // #14066
            vlds(vb1, (__ubuf__ bfloat16_t *)y_in0, add_5, NORM); // #14067
            vector_f32 cast_4; // #14068
            vcvt(cast_4, va1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14069
            vmula(ae0, cast_4, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #14070
            vector_f32 cast_5; // #14071
            vcvt(cast_5, va1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14072
            vmula(ao0, cast_5, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #14073
            vector_f32 cast_6; // #14074
            vcvt(cast_6, vb1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14075
            vmula(be0, cast_6, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #14076
            vector_f32 cast_7; // #14077
            vcvt(cast_7, vb1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14078
            vmula(bo0, cast_7, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #14079
            vector_f32 p2; // #14080
            vlds(p2, (__ubuf__ float *)prob_chunk, mb + 2, BRC_B32); // #11151 #14081
            const int32_t add_7 = r0 + 4096; // #11153
            vector_bf16 va2; // #14082
            vlds(va2, (__ubuf__ bfloat16_t *)y_in0, add_7, NORM); // #14083
            const int32_t add_8 = r0 + 4224; // #11155
            vector_bf16 vb2; // #14084
            vlds(vb2, (__ubuf__ bfloat16_t *)y_in0, add_8, NORM); // #14085
            vector_f32 cast_8; // #14086
            vcvt(cast_8, va2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14087
            vmula(ae0, cast_8, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #14088
            vector_f32 cast_9; // #14089
            vcvt(cast_9, va2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14090
            vmula(ao0, cast_9, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #14091
            vector_f32 cast_10; // #14092
            vcvt(cast_10, vb2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14093
            vmula(be0, cast_10, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #14094
            vector_f32 cast_11; // #14095
            vcvt(cast_11, vb2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14096
            vmula(bo0, cast_11, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #14097
            vector_f32 p3; // #14098
            vlds(p3, (__ubuf__ float *)prob_chunk, mb + 3, BRC_B32); // #11165 #14099
            vector_bf16 va3; // #14100
            vlds(va3, (__ubuf__ bfloat16_t *)y_in1, r0, NORM); // #14101
            vector_bf16 vb3; // #14102
            vlds(vb3, (__ubuf__ bfloat16_t *)y_in1, r1, NORM); // #14103
            vector_f32 cast_12; // #14104
            vcvt(cast_12, va3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14105
            vmula(ae0, cast_12, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #14106
            vector_f32 cast_13; // #14107
            vcvt(cast_13, va3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14108
            vmula(ao0, cast_13, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #14109
            vector_f32 cast_14; // #14110
            vcvt(cast_14, vb3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14111
            vmula(be0, cast_14, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #14112
            vector_f32 cast_15; // #14113
            vcvt(cast_15, vb3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14114
            vmula(bo0, cast_15, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #14115
            vector_f32 p4; // #14116
            vlds(p4, (__ubuf__ float *)prob_chunk, mb + 4, BRC_B32); // #11179 #14117
            vector_bf16 va4; // #14118
            vlds(va4, (__ubuf__ bfloat16_t *)y_in1, add_4, NORM); // #14119
            vector_bf16 vb4; // #14120
            vlds(vb4, (__ubuf__ bfloat16_t *)y_in1, add_5, NORM); // #14121
            vector_f32 cast_16; // #14122
            vcvt(cast_16, va4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14123
            vmula(ae0, cast_16, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #14124
            vector_f32 cast_17; // #14125
            vcvt(cast_17, va4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14126
            vmula(ao0, cast_17, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #14127
            vector_f32 cast_18; // #14128
            vcvt(cast_18, vb4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14129
            vmula(be0, cast_18, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #14130
            vector_f32 cast_19; // #14131
            vcvt(cast_19, vb4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14132
            vmula(bo0, cast_19, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #14133
            vector_f32 p5; // #14134
            vlds(p5, (__ubuf__ float *)prob_chunk, mb + 5, BRC_B32); // #11193 #14135
            vector_bf16 va5; // #14136
            vlds(va5, (__ubuf__ bfloat16_t *)y_in1, add_7, NORM); // #14137
            vector_bf16 vb5; // #14138
            vlds(vb5, (__ubuf__ bfloat16_t *)y_in1, add_8, NORM); // #14139
            vector_f32 cast_20; // #14140
            vcvt(cast_20, va5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14141
            vmula(ae0, cast_20, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #14142
            vector_f32 cast_21; // #14143
            vcvt(cast_21, va5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14144
            vmula(ao0, cast_21, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #14145
            vector_f32 cast_22; // #14146
            vcvt(cast_22, vb5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14147
            vmula(be0, cast_22, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #14148
            vector_f32 cast_23; // #14149
            vcvt(cast_23, vb5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14150
            vmula(bo0, cast_23, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #14151
            vector_bf16 ce0; // #14152
            vcvt(ce0, ae0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #14153
            vector_bf16 co0; // #14154
            vcvt(co0, ao0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #14155
            vector_u16 &reinterpret = (vector_u16 &)ce0; // #14156
            vector_u16 &reinterpret_1 = (vector_u16 &)co0; // #14157
            vector_u16 h0_u16; // #14158
            vor(h0_u16, reinterpret, reinterpret_1, pset_b8(PAT_ALL), MODE_ZEROING); // #14159
            vector_bf16 &reinterpret_2 = (vector_bf16 &)h0_u16; // #14160
            vsts((vector_u16 &)reinterpret_2, (__ubuf__ uint16_t *)(out_buf + (r0)), 0, NORM_B16,
                pset_b8(PAT_ALL)); // #14161
            vector_bf16 ce1; // #14162
            vcvt(ce1, be0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #14163
            vector_bf16 co1; // #14164
            vcvt(co1, bo0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #14165
            vector_u16 &reinterpret_3 = (vector_u16 &)ce1; // #14166
            vector_u16 &reinterpret_4 = (vector_u16 &)co1; // #14167
            vector_u16 h1_u16; // #14168
            vor(h1_u16, reinterpret_3, reinterpret_4, pset_b8(PAT_ALL), MODE_ZEROING); // #14169
            vector_bf16 &reinterpret_5 = (vector_bf16 &)h1_u16; // #14170
            vsts((vector_u16 &)reinterpret_5, (__ubuf__ uint16_t *)(out_buf + (r1)), 0, NORM_B16,
                pset_b8(PAT_ALL)); // #14171
        }
    }
}

__aicore__ inline void vf_mx_unpermute_tail_batch_1(
    __ubuf__ bfloat16_t *y_tail_in, __ubuf__ float *prob_chunk, __ubuf__ bfloat16_t *out_buf, int32_t n_rows) {
    __VEC_SCOPE__ {
        const int32_t rows = Min(n_rows, 7); // #11366
        for (uint16_t ti = 0; ti < rows; ti += 1) { // #14339
            const int32_t mb = ti * 6; // #11367
            const int32_t base_r = ti * 1536; // #11369
            const int32_t r0 = ti * 256; // #11370
            const int32_t r1 = r0 + 128; // #11371
            vector_f32 p0; // #14172
            vlds(p0, (__ubuf__ float *)prob_chunk, mb, BRC_B32); // #14173
            vector_bf16 va0; // #14174
            vlds(va0, (__ubuf__ bfloat16_t *)y_tail_in, base_r, NORM); // #14175
            vector_bf16 vb0; // #14176
            vlds(vb0, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 128, NORM); // #11377 #14177
            vector_f32 cast; // #14178
            vcvt(cast, va0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14179
            vector_f32 ae0; // #14180
            vmul(ae0, cast, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #14181
            vector_f32 cast_1; // #14182
            vcvt(cast_1, va0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14183
            vector_f32 ao0; // #14184
            vmul(ao0, cast_1, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #14185
            vector_f32 cast_2; // #14186
            vcvt(cast_2, vb0, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14187
            vector_f32 be0; // #14188
            vmul(be0, cast_2, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #14189
            vector_f32 cast_3; // #14190
            vcvt(cast_3, vb0, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14191
            vector_f32 bo0; // #14192
            vmul(bo0, cast_3, p0, pset_b8(PAT_ALL), MODE_ZEROING); // #14193
            vector_f32 p1; // #14194
            vlds(p1, (__ubuf__ float *)prob_chunk, mb + 1, BRC_B32); // #11387 #14195
            vector_bf16 va1; // #14196
            vlds(va1, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 256, NORM); // #11389 #14197
            vector_bf16 vb1; // #14198
            vlds(vb1, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 384, NORM); // #11392 #14199
            vector_f32 cast_4; // #14200
            vcvt(cast_4, va1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14201
            vmula(ae0, cast_4, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #14202
            vector_f32 cast_5; // #14203
            vcvt(cast_5, va1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14204
            vmula(ao0, cast_5, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #14205
            vector_f32 cast_6; // #14206
            vcvt(cast_6, vb1, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14207
            vmula(be0, cast_6, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #14208
            vector_f32 cast_7; // #14209
            vcvt(cast_7, vb1, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14210
            vmula(bo0, cast_7, p1, pset_b8(PAT_ALL), MODE_ZEROING); // #14211
            vector_f32 p2; // #14212
            vlds(p2, (__ubuf__ float *)prob_chunk, mb + 2, BRC_B32); // #11402 #14213
            vector_bf16 va2; // #14214
            vlds(va2, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 512, NORM); // #11404 #14215
            vector_bf16 vb2; // #14216
            vlds(vb2, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 640, NORM); // #11407 #14217
            vector_f32 cast_8; // #14218
            vcvt(cast_8, va2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14219
            vmula(ae0, cast_8, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #14220
            vector_f32 cast_9; // #14221
            vcvt(cast_9, va2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14222
            vmula(ao0, cast_9, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #14223
            vector_f32 cast_10; // #14224
            vcvt(cast_10, vb2, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14225
            vmula(be0, cast_10, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #14226
            vector_f32 cast_11; // #14227
            vcvt(cast_11, vb2, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14228
            vmula(bo0, cast_11, p2, pset_b8(PAT_ALL), MODE_ZEROING); // #14229
            vector_f32 p3; // #14230
            vlds(p3, (__ubuf__ float *)prob_chunk, mb + 3, BRC_B32); // #11417 #14231
            vector_bf16 va3; // #14232
            vlds(va3, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 768, NORM); // #11419 #14233
            vector_bf16 vb3; // #14234
            vlds(vb3, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 896, NORM); // #11422 #14235
            vector_f32 cast_12; // #14236
            vcvt(cast_12, va3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14237
            vmula(ae0, cast_12, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #14238
            vector_f32 cast_13; // #14239
            vcvt(cast_13, va3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14240
            vmula(ao0, cast_13, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #14241
            vector_f32 cast_14; // #14242
            vcvt(cast_14, vb3, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14243
            vmula(be0, cast_14, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #14244
            vector_f32 cast_15; // #14245
            vcvt(cast_15, vb3, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14246
            vmula(bo0, cast_15, p3, pset_b8(PAT_ALL), MODE_ZEROING); // #14247
            vector_f32 p4; // #14248
            vlds(p4, (__ubuf__ float *)prob_chunk, mb + 4, BRC_B32); // #11432 #14249
            vector_bf16 va4; // #14250
            vlds(va4, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1024, NORM); // #11434 #14251
            vector_bf16 vb4; // #14252
            vlds(vb4, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1152, NORM); // #11437 #14253
            vector_f32 cast_16; // #14254
            vcvt(cast_16, va4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14255
            vmula(ae0, cast_16, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #14256
            vector_f32 cast_17; // #14257
            vcvt(cast_17, va4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14258
            vmula(ao0, cast_17, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #14259
            vector_f32 cast_18; // #14260
            vcvt(cast_18, vb4, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14261
            vmula(be0, cast_18, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #14262
            vector_f32 cast_19; // #14263
            vcvt(cast_19, vb4, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14264
            vmula(bo0, cast_19, p4, pset_b8(PAT_ALL), MODE_ZEROING); // #14265
            vector_f32 p5; // #14266
            vlds(p5, (__ubuf__ float *)prob_chunk, mb + 5, BRC_B32); // #11447 #14267
            vector_bf16 va5; // #14268
            vlds(va5, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1280, NORM); // #11449 #14269
            vector_bf16 vb5; // #14270
            vlds(vb5, (__ubuf__ bfloat16_t *)y_tail_in, base_r + 1408, NORM); // #11452 #14271
            vector_f32 cast_20; // #14272
            vcvt(cast_20, va5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14273
            vmula(ae0, cast_20, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #14274
            vector_f32 cast_21; // #14275
            vcvt(cast_21, va5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14276
            vmula(ao0, cast_21, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #14277
            vector_f32 cast_22; // #14278
            vcvt(cast_22, vb5, pset_b8(PAT_ALL), PART_EVEN, MODE_ZEROING); // #14279
            vmula(be0, cast_22, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #14280
            vector_f32 cast_23; // #14281
            vcvt(cast_23, vb5, pset_b8(PAT_ALL), PART_ODD, MODE_ZEROING); // #14282
            vmula(bo0, cast_23, p5, pset_b8(PAT_ALL), MODE_ZEROING); // #14283
            vector_bf16 ce0; // #14284
            vcvt(ce0, ae0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #14285
            vector_bf16 co0; // #14286
            vcvt(co0, ao0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #14287
            vector_u16 &reinterpret = (vector_u16 &)ce0; // #14288
            vector_u16 &reinterpret_1 = (vector_u16 &)co0; // #14289
            vector_u16 h0_u16; // #14290
            vor(h0_u16, reinterpret, reinterpret_1, pset_b8(PAT_ALL), MODE_ZEROING); // #14291
            vector_bf16 &reinterpret_2 = (vector_bf16 &)h0_u16; // #14292
            vsts((vector_u16 &)reinterpret_2, (__ubuf__ uint16_t *)(out_buf + (r0)), 0, NORM_B16,
                pset_b8(PAT_ALL)); // #14293
            vector_bf16 ce1; // #14294
            vcvt(ce1, be0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); // #14295
            vector_bf16 co1; // #14296
            vcvt(co1, bo0, pset_b8(PAT_ALL), ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); // #14297
            vector_u16 &reinterpret_3 = (vector_u16 &)ce1; // #14298
            vector_u16 &reinterpret_4 = (vector_u16 &)co1; // #14299
            vector_u16 h1_u16; // #14300
            vor(h1_u16, reinterpret_3, reinterpret_4, pset_b8(PAT_ALL), MODE_ZEROING); // #14301
            vector_bf16 &reinterpret_5 = (vector_bf16 &)h1_u16; // #14302
            vsts((vector_u16 &)reinterpret_5, (__ubuf__ uint16_t *)(out_buf + (r1)), 0, NORM_B16,
                pset_b8(PAT_ALL)); // #14303
        }
    }
}

} // namespace local_moe_ffn_mixed_w4a4_w8a8_detail

__aicore__ inline void local_moe_ffn_mixed_w4a4_w8a8_vec(GM_ADDR x_flat_, GM_ADDR topk_indices_, GM_ADDR topk_probs_,
    GM_ADDR w_gate_q_, GM_ADDR w_gate_s_, GM_ADDR w_up_q_, GM_ADDR w_up_s_, GM_ADDR w_down_q_, GM_ADDR w_down_s_,
    GM_ADDR x_shared_, GM_ADDR w_sh_fc1_q_, GM_ADDR w_sh_fc1_s_, GM_ADDR w_sh_fc2_q_, GM_ADDR w_sh_fc2_s_,
    GM_ADDR w_mod_fc1_q_, GM_ADDR w_mod_fc1_s_, GM_ADDR w_mod_fc2_q_, GM_ADDR w_mod_fc2_s_, GM_ADDR sorted_output_,
    GM_ADDR sh_h_ws_, GM_ADDR sh_scale_ws_, GM_ADDR x_shared_e4m3_, GM_ADDR x_shared_scale_, GM_ADDR sorted_token_row_,
    GM_ADDR row_to_sorted_pos_, GM_ADDR tile_sched_, GM_ADDR meta_out_, GM_ADDR out_routed_, GM_ADDR out_shared_,
    int32_t G, int32_t V, int32_t G2_tile_m, int32_t G2_hrows, int32_t H, int32_t S, int32_t E_per_h, int32_t Eh_pad,
    int32_t VH, int32_t E_pad, int32_t S_six, int32_t S_pad_six, int32_t N_cap, int32_t T_cap, int32_t H_dhead,
    int32_t R, int32_t E, int32_t M_sh, int32_t M_sh_buf, int32_t M0, int32_t M1, int32_t M2, int32_t M_max,
    int32_t SH_H_SLOTS, int32_t has_mod, GM_ADDR workspace) {
    GMTensor<bfloat16_t> x_flat((__gm__ bfloat16_t *)x_flat_);
    GMTensor<int32_t> topk_indices((__gm__ int32_t *)topk_indices_);
    GMTensor<float> topk_probs((__gm__ float *)topk_probs_);
    GMTensor<uint8_t> w_gate_q((__gm__ uint8_t *)w_gate_q_);
    GMTensor<uint8_t> w_gate_s((__gm__ uint8_t *)w_gate_s_);
    GMTensor<uint8_t> w_up_q((__gm__ uint8_t *)w_up_q_);
    GMTensor<uint8_t> w_up_s((__gm__ uint8_t *)w_up_s_);
    GMTensor<uint8_t> w_down_q((__gm__ uint8_t *)w_down_q_);
    GMTensor<uint8_t> w_down_s((__gm__ uint8_t *)w_down_s_);
    GMTensor<bfloat16_t> x_shared((__gm__ bfloat16_t *)x_shared_);
    GMTensor<uint8_t> w_sh_fc1_q((__gm__ uint8_t *)w_sh_fc1_q_);
    GMTensor<uint8_t> w_sh_fc1_s((__gm__ uint8_t *)w_sh_fc1_s_);
    GMTensor<uint8_t> w_sh_fc2_q((__gm__ uint8_t *)w_sh_fc2_q_);
    GMTensor<uint8_t> w_sh_fc2_s((__gm__ uint8_t *)w_sh_fc2_s_);
    GMTensor<uint8_t> w_mod_fc1_q((__gm__ uint8_t *)w_mod_fc1_q_);
    GMTensor<uint8_t> w_mod_fc1_s((__gm__ uint8_t *)w_mod_fc1_s_);
    GMTensor<uint8_t> w_mod_fc2_q((__gm__ uint8_t *)w_mod_fc2_q_);
    GMTensor<uint8_t> w_mod_fc2_s((__gm__ uint8_t *)w_mod_fc2_s_);
    GMTensor<bfloat16_t> sorted_output((__gm__ bfloat16_t *)sorted_output_);
    GMTensor<uint8_t> sh_h_ws((__gm__ uint8_t *)sh_h_ws_);
    GMTensor<uint8_t> sh_scale_ws((__gm__ uint8_t *)sh_scale_ws_);
    GMTensor<uint8_t> x_shared_e4m3((__gm__ uint8_t *)x_shared_e4m3_);
    GMTensor<uint8_t> x_shared_scale((__gm__ uint8_t *)x_shared_scale_);
    GMTensor<int32_t> sorted_token_row((__gm__ int32_t *)sorted_token_row_);
    GMTensor<int32_t> row_to_sorted_pos((__gm__ int32_t *)row_to_sorted_pos_);
    GMTensor<int32_t> tile_sched((__gm__ int32_t *)tile_sched_);
    GMTensor<int32_t> meta_out((__gm__ int32_t *)meta_out_);
    GMTensor<bfloat16_t> out_routed((__gm__ bfloat16_t *)out_routed_);
    GMTensor<bfloat16_t> out_shared((__gm__ bfloat16_t *)out_shared_);
    const int32_t gid = GetCubeIdx(); // #16515
    const int32_t sb = GetSubBlockIdx(); // #2
    const int32_t vid = (gid * 2) + sb; // #16516 #4
    const int32_t sb_row = sb * 128; // #5
    const Tensor<int32_t, Position::UB> ub_idx((uint64_t)(0)); // #16543
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_g((uint64_t)(512), (uint64_t)(32768)); // #16544
    const Buff<bfloat16_t, Position::UB, 2> ub_cv_u((uint64_t)(66048), (uint64_t)(32768)); // #16545
    const Buff<bfloat16_t, Position::UB, 2> ub_work((uint64_t)(131584), (uint64_t)(24576)); // #16546
    const Tensor<uint8_t, Position::UB> ub_h_s0((uint64_t)(180736)); // #16547
    const Tensor<uint8_t, Position::UB> ub_h_s1((uint64_t)(181248)); // #16548
    const Tensor<uint8_t, Position::UB> ub_h_s2((uint64_t)(181760)); // #16549
    const Buff<uint8_t, Position::UB, 2> ub_h_q((uint64_t)(182272), (uint64_t)(16384)); // #16550
    const Tensor<uint8_t, Position::UB> ub_h_s3((uint64_t)(215040)); // #16551
    const Buff<uint8_t, Position::UB, 2> ub_h_sp((uint64_t)(215552), (uint64_t)(1024)); // #16552
    const Tensor<int32_t, Position::UB> r2s_win_ub((uint64_t)(217600)); // #16553
    const Tensor<float, Position::UB> prob_win_raw((uint64_t)(219136)); // #16554
    const Tensor<float, Position::UB> prob_win_ub = prob_win_raw; // #16555
    const Tensor<float, Position::UB> view = prob_win_raw; // #16556
    const Tensor<float, Position::UB> prob_win_chunks = prob_win_raw; // #16557
    const Tensor<float, Position::UB> ones_f32_ub((uint64_t)(220928)); // #16558
    const Tensor<float, Position::UB> poll_f32_ub((uint64_t)(220960)); // #16559
    SEvent<PIPE_MTE2, PIPE_S, 0, 0> ev_idx_ready; // #16560
    SEvent<PIPE_S, PIPE_MTE2, 0, 0> ev_idx_s2m2; // #16561
    SEvent<PIPE_S, PIPE_MTE2, 0, 2> ev_s0_idx_s2m2; // #16562
    SEvent<PIPE_S, PIPE_MTE2, 0, 1> ev_poll_s2m2; // #16563
    SEvent<PIPE_V, PIPE_MTE2, 0, 5> ev_pwin_v2m2; // #87
    SEvent<PIPE_V, PIPE_MTE2, 0, 6> ev_tail_v2m2; // #88
    SEvent<PIPE_V, PIPE_MTE2, 0, 4> ev_post_v2m2; // #89
    SEvent<PIPE_V, PIPE_S, 0, 0> ev_r_v2s; // #90
    SEvent<PIPE_S, PIPE_V, 0, 0> ev_r_s2v; // #91
    SEvent<PIPE_V, PIPE_MTE2, 0, 4> ev_r_v2m2; // #92
    SEvent<PIPE_MTE3, PIPE_V, 0, 3> ev_r_m32v; // #93
    SEvent<PIPE_S, PIPE_MTE3, 0, 0> ev_r_s2m3; // #94
    SEvent<PIPE_MTE3, PIPE_S, 0, 0> ev_r_off_m32s; // #95
    DEvent<PIPE_MTE2, PIPE_V, 0, 0, 1> ev_gu_ready; // #96
    DEvent<PIPE_V, PIPE_MTE2, 2, 0, 1> ev_gu_valid; // #97
    SEvent<PIPE_MTE2, PIPE_V, 0, 2> ev_s0_ready; // #98
    SEvent<PIPE_V, PIPE_MTE2, 1, 2> ev_s0_valid; // #99
    SEvent<PIPE_MTE2, PIPE_V, 0, 3> ev_u0_ready; // #100
    SEvent<PIPE_V, PIPE_MTE2, 1, 3> ev_u0_valid; // #101
    DEvent<PIPE_V, PIPE_MTE3, 0, 0, 1> ev_h_ready; // #102
    DEvent<PIPE_MTE3, PIPE_V, 2, 0, 1> ev_h_valid; // #103
    SEvent<PIPE_V, PIPE_MTE3, 0, 2> ev_hs_ready; // #104
    SEvent<PIPE_MTE3, PIPE_V, 1, 2> ev_hs_valid; // #105
    const int32_t mul_1 = G2_tile_m * 128; // #16564
    const GMTensor<uint8_t> x_ws((__gm__ uint8_t *)(workspace + (0))); // #16565
    const int32_t mul_2 = G2_tile_m * 8; // #16566
    const int32_t add_1160 = mul_1 + mul_2; // #16567
    const GMTensor<uint8_t> x_scale_ws((__gm__ uint8_t *)(workspace + (mul_1))); // #16568
    const int32_t mul_3 = R * 160; // #16569
    const int32_t add_1161 = add_1160 + mul_3; // #16570
    const GMTensor<uint8_t> x_flat_mx4((__gm__ uint8_t *)(workspace + (add_1160))); // #16571
    const int32_t mul_4 = G2_hrows * 128; // #16572
    const int32_t add_1162 = add_1161 + mul_4; // #16573
    const GMTensor<uint8_t> h_ws((__gm__ uint8_t *)(workspace + (add_1161))); // #16574
    const int32_t mul_5 = G2_hrows * 8; // #16575
    const int32_t add_1163 = add_1162 + mul_5; // #16576
    const GMTensor<uint8_t> h_scale_ws((__gm__ uint8_t *)(workspace + (add_1162))); // #16577
    const int32_t add_1164 = add_1163 + 1024; // #16578
    const GMTensor<float> head_done((__gm__ float *)(workspace + (add_1163))); // #16579
    const int32_t mul_6 = H * Eh_pad; // #16580
    const int32_t mul_313 = mul_6 * 4; // #16581
    const int32_t add_1165 = add_1164 + mul_313; // #16582
    const GMTensor<int32_t> tile_base_ws((__gm__ int32_t *)(workspace + (add_1164))); // #16583
    const int32_t mul_7 = VH * Eh_pad; // #16584
    const int32_t mul_314 = mul_7 * 4; // #16585
    const int32_t add_1166 = add_1165 + mul_314; // #16586
    const GMTensor<int32_t> local_hist((__gm__ int32_t *)(workspace + (add_1165))); // #16587
    const int32_t add_1167 = add_1166 + mul_314; // #16590
    const GMTensor<int32_t> core_base((__gm__ int32_t *)(workspace + (add_1166))); // #16591
    const GMTensor<int32_t> expert_counts((__gm__ int32_t *)(workspace + (add_1167))); // #16595
    const GMTensor<int32_t> expert_offsets((__gm__ int32_t *)(workspace + (add_1167 + mul_313))); // #16594 #16599
    // sync.mutex vc id=0: the producer side; its 2 tokens are drained before the return  // #16600
    VEC_READY<PIPE_V>(1); // #16601
    VEC_READY<PIPE_V>(1); // #16601
    // sync.mutex vc id=2: the producer side; its 2 tokens are drained before the return  // #16602
    const int32_t idiv_90 = M0 / 128; // #17017
    const int32_t idiv_91 = M0 % 128; // #17018
    const bool idiv_92 = idiv_91 != 0; // #17019
    const bool idiv_93 = M0 < 0; // #17020
    const bool idiv_95 = idiv_93 == false; // #17022
    const bool idiv_96 = idiv_92 && idiv_95; // #17023
    const int32_t idiv_97 = (idiv_96) ? (1) : (0); // #17024
    const int32_t t0_sh = idiv_90 + idiv_97; // #16605
    const int32_t idiv_98 = M1 / 128; // #17025
    const int32_t idiv_99 = M1 % 128; // #17026
    const bool idiv_100 = idiv_99 != 0; // #17027
    const bool idiv_101 = M1 < 0; // #17028
    const bool idiv_103 = idiv_101 == false; // #17030
    const bool idiv_104 = idiv_100 && idiv_103; // #17031
    const int32_t idiv_105 = (idiv_104) ? (1) : (0); // #17032
    const int32_t t1_sh = idiv_98 + idiv_105; // #16606
    const int32_t idiv_106 = M2 / 128; // #17033
    const int32_t idiv_107 = M2 % 128; // #17034
    const bool idiv_108 = idiv_107 != 0; // #17035
    const bool idiv_109 = M2 < 0; // #17036
    const bool idiv_111 = idiv_109 == false; // #17038
    const bool idiv_112 = idiv_108 && idiv_111; // #17039
    const int32_t idiv_113 = (idiv_112) ? (1) : (0); // #17040
    const int32_t t2_sh = idiv_106 + idiv_113; // #16607
    const int32_t total_sh_tiles = (t0_sh + t1_sh) + t2_sh; // #16608 #16609
    const int32_t rgid = (G - 1) - gid; // #16610 #16611
    const int32_t rem_sh_tiles = Max(0, total_sh_tiles - rgid); // #16612 #16613
    const int32_t idiv_114 = rem_sh_tiles / G; // #17041
    const int32_t idiv_115 = rem_sh_tiles % G; // #17042
    const bool idiv_116 = idiv_115 != 0; // #17043
    const bool idiv_117 = rem_sh_tiles < 0; // #17044
    const bool idiv_118 = G < 0; // #17045
    const bool idiv_119 = idiv_117 == idiv_118; // #17046
    const bool idiv_120 = idiv_116 && idiv_119; // #17047
    const int32_t idiv_121 = (idiv_120) ? (1) : (0); // #17048
    const int32_t my_sh_tiles = idiv_114 + idiv_121; // #16614
    const int32_t odd_sh = my_sh_tiles & 1; // #16615
    const int32_t idiv_122 = my_sh_tiles / 2; // #17049
    const int32_t idiv_123 = my_sh_tiles % 2; // #17050
    const bool idiv_124 = idiv_123 != 0; // #17051
    const bool idiv_125 = my_sh_tiles < 0; // #17052
    const bool idiv_127 = idiv_125 == false; // #17054
    const bool idiv_128 = idiv_124 && idiv_127; // #17055
    const int32_t idiv_129 = (idiv_128) ? (1) : (0); // #17056
    const int32_t n_sh_waves = idiv_122 + idiv_129; // #16616
    const bool cmp = has_mod != 0; // #16617
    int32_t n_sh_stripes_state = 0; // #16618
    if (cmp) { // #16621
        n_sh_stripes_state = 20; // #16619
    } else {
        n_sh_stripes_state = 10; // #16620
    }
    const int32_t n_sh_stripes = (int32_t)(n_sh_stripes_state); // #16622
    const int32_t n_sh_h_chunks = n_sh_stripes / 2; // #16623
    const int32_t sb_sh_row = sb * 64; // #1227
    const int32_t idiv_130 = R / V; // #17057
    const int32_t idiv_131 = R % V; // #17058
    const bool idiv_132 = idiv_131 != 0; // #17059
    const bool idiv_134 = V < 0; // #17061
    const bool idiv_135 = false == idiv_134; // #17062
    const bool idiv_136 = idiv_132 && idiv_135; // #17063
    const int32_t idiv_137 = (idiv_136) ? (1) : (0); // #17064
    const int32_t xf_r_per = idiv_130 + idiv_137; // #1231
    const int32_t xf_r_lo = Min(vid * xf_r_per, R); // #1232 #1233
    const int32_t xf_r_hi = Min((vid + 1) * xf_r_per, R); // #1234 #1235 #1236
    const int32_t max_ = Max(0, xf_r_hi - xf_r_lo); // #1237 #1238
    const int32_t idiv_138 = max_ / 32; // #17065
    const int32_t idiv_139 = max_ % 32; // #17066
    const bool idiv_140 = idiv_139 != 0; // #17067
    const bool idiv_141 = max_ < 0; // #17068
    const bool idiv_143 = idiv_141 == false; // #17070
    const bool idiv_144 = idiv_140 && idiv_143; // #17071
    const int32_t idiv_145 = (idiv_144) ? (1) : (0); // #17072
    const int32_t n_xf_b = idiv_138 + idiv_145; // #1239
    const Tensor<bfloat16_t, Position::UB> slot_88 = ub_work.slot[0]; // #1242
    const Tensor<bfloat16_t, Position::UB> view_150 = ub_work.slot[0]; // #1243
    const Tensor<float, Position::UB> view_151 = ub_work.slot[0].as<float>(); // #1244
    const Tensor<float, Position::UB> sh_cg_ub = ub_work.slot[0].as<float>(); // #1245
    const Tensor<bfloat16_t, Position::UB> slot_89 = ub_work.slot[0]; // #1246
    const Tensor<bfloat16_t, Position::UB> view_152 = ub_work.slot[0][1280]; // #1247
    const Tensor<float, Position::UB> view_153 = ub_work.slot[0].as<float>()[640]; // #1248
    const Tensor<float, Position::UB> sh_inv_ub = ub_work.slot[0].as<float>()[640]; // #1249
    const Tensor<bfloat16_t, Position::UB> slot_90 = ub_work.slot[0]; // #1250
    const Tensor<bfloat16_t, Position::UB> view_154 = ub_work.slot[0]; // #1251
    const Tensor<int32_t, Position::UB> view_155 = ub_work.slot[0].as<int32_t>(); // #1252
    const Tensor<int32_t, Position::UB> route_ub = ub_work.slot[0].as<int32_t>(); // #1253
    const int32_t idiv_146 = S / 16; // #17073
    const int32_t idiv_147 = S % 16; // #17074
    const bool idiv_148 = idiv_147 != 0; // #17075
    const bool idiv_152 = idiv_148 && true; // #17079
    const int32_t idiv_153 = (idiv_152) ? (1) : (0); // #17080
    const int32_t s_blocks = idiv_146 + idiv_153; // #1254
    const int32_t idiv_154 = s_blocks / V; // #17081
    const int32_t idiv_155 = s_blocks % V; // #17082
    const bool idiv_156 = idiv_155 != 0; // #17083
    const bool idiv_159 = false != idiv_134; // #17086
    const bool idiv_160 = idiv_156 && idiv_159; // #17087
    const int32_t idiv_161 = (idiv_160) ? (1) : (0); // #17088
    const int32_t q_blk = idiv_154 - idiv_161; // #1255
    const int32_t rm_blk = s_blocks - (q_blk * V); // #1256 #1257
    const int32_t b_lo = (vid * q_blk) + Min(vid, rm_blk); // #1258 #1259 #1260
    const bool cmp_50 = vid < rm_blk; // #1262
    int32_t extra_b_2_state = 0; // #14524
    if (cmp_50) { // #1266
        extra_b_2_state = 1; // #14525
    } else {
        extra_b_2_state = 0; // #14526
    }
    const int32_t extra_b_2 = (int32_t)(extra_b_2_state); // #14527
    const int32_t b_hi = (b_lo + q_blk) + extra_b_2; // #1267 #1268
    const int32_t r_s_lo = Min(b_lo * 16, S); // #1269 #1270
    const int32_t r_s_hi = Min(b_hi * 16, S); // #1271 #1272
    const int32_t n_route_elems = Max(0, r_s_hi - r_s_lo) * 6; // #1273 #1274 #1275
    const bool cmp_51 = my_sh_tiles > 0; // #1279
    int32_t gu_slot_v_8_state = 0; // #14528
    int32_t h_slot_v_8_state = 0; // #14529
    int32_t has_m1_w0_1_state = 0; // #14530
    int32_t m0_w0_1_state = 0; // #14531
    int32_t m1_w0_1_state = 0; // #14532
    if (cmp_51) { // #1563
        const bool cmp_52 = odd_sh != 0; // #1280
        int32_t has_m1_7_state = 0; // #14533
        int32_t m0_idx_6_state = 0; // #14534
        int32_t m1_idx_4_state = 0; // #14535
        if (cmp_52) { // #1286
            const int32_t m0_idx_5 = my_sh_tiles - 1; // #1281
            has_m1_7_state = 0; // #14536
            m0_idx_6_state = m0_idx_5; // #14537
            m1_idx_4_state = my_sh_tiles; // #14538
        } else {
            has_m1_7_state = 1; // #14539
            m0_idx_6_state = 0; // #14540
            m1_idx_4_state = 1; // #14541
        }
        const int32_t has_m1_7 = (int32_t)(has_m1_7_state); // #14542
        const int32_t m0_idx_6 = (int32_t)(m0_idx_6_state); // #14543
        const int32_t m1_idx_4 = (int32_t)(m1_idx_4_state); // #14544
        const int32_t add_94 = (m0_idx_6 + 1) + has_m1_7; // #1287 #1288
        int32_t gu_slot_v_5_state = 0; // #14545
        int32_t h_slot_v_5_state = 0; // #14546
        for (int32_t m_cur_q = m0_idx_6; m_cur_q < add_94; m_cur_q += 1) { // #14591
            const int32_t gu_slot_v_carry = (int32_t)(gu_slot_v_5_state); // #14547
            const int32_t h_slot_v_carry = (int32_t)(h_slot_v_5_state); // #14548
            const int32_t sh_tid_3 = ((G - 1) - gid) + (m_cur_q * G); // #1289 #1290 #1291 #1292
            const bool cmp_53 = sh_tid_3 < t0_sh; // #1293
            int32_t row_start_19_state = 0; // #14550
            int32_t vm_19_state = 0; // #14551
            if (cmp_53) { // #1322
                const int32_t row_start_15 = sh_tid_3 * 128; // #1295
                const int32_t vm_15 = Min(128, M0 - row_start_15); // #1296 #1297
                row_start_19_state = row_start_15; // #14553
                vm_19_state = vm_15; // #14554
            } else {
                const bool cmp_54 = sh_tid_3 < (t0_sh + t1_sh); // #1298 #1299
                int32_t row_start_18_state = 0; // #14556
                int32_t vm_18_state = 0; // #14557
                if (cmp_54) { // #1319
                    const int32_t local_t_6 = sh_tid_3 - t0_sh; // #1301
                    const int32_t row_start_16 = M0 + (local_t_6 * 128); // #1302 #1303
                    const int32_t vm_16 = Min(128, (M0 + M1) - row_start_16); // #1304 #1305 #1306
                    row_start_18_state = row_start_16; // #14559
                    vm_18_state = vm_16; // #14560
                } else {
                    const int32_t local_t_7 = (sh_tid_3 - t0_sh) - t1_sh; // #1308 #1309
                    const int32_t add_97 = M0 + M1; // #1310
                    const int32_t row_start_17 = add_97 + (local_t_7 * 128); // #1311 #1312
                    const int32_t vm_17 = Min(128, (add_97 + M2) - row_start_17); // #1314 #1315 #1316
                    row_start_18_state = row_start_17; // #14562
                    vm_18_state = vm_17; // #14563
                }
                const int32_t row_start_18 = (int32_t)(row_start_18_state); // #14565
                const int32_t vm_18 = (int32_t)(vm_18_state); // #14566
                row_start_19_state = row_start_18; // #14568
                vm_19_state = vm_18; // #14569
            }
            const int32_t row_start_19 = (int32_t)(row_start_19_state); // #14570
            const int32_t vm_19 = (int32_t)(vm_19_state); // #14571
            const int32_t local_q_rows = Min(64, Max(vm_19 - sb_sh_row, 0)); // #1323 #1324 #1325
            const int32_t sh_r_lo = row_start_19 + sb_sh_row; // #1326
            const int32_t sh_r_hi = sh_r_lo + local_q_rows; // #1327
            const int32_t idiv_162 = local_q_rows / 4; // #17089
            const int32_t idiv_163 = local_q_rows % 4; // #17090
            const bool idiv_164 = idiv_163 != 0; // #17091
            const bool idiv_165 = local_q_rows < 0; // #17092
            const bool idiv_167 = idiv_165 == false; // #17094
            const bool idiv_168 = idiv_164 && idiv_167; // #17095
            const int32_t idiv_169 = (idiv_168) ? (1) : (0); // #17096
            const int32_t n_sh_q_b = idiv_162 + idiv_169; // #1328
            const bool cmp_55 = n_sh_q_b > 0; // #1329
            int32_t gu_slot_v_4_state = 0; // #14572
            int32_t h_slot_v_4_state = 0; // #14573
            if (cmp_55) { // #1536
                const int32_t rn_p0 = Min(4, local_q_rows); // #1331
                ev_gu_valid.wait(); // #1332
                const Tensor<bfloat16_t, Position::UB> slot_91 = ub_work.get(gu_slot_v_carry); // #1333
                const Tensor<bfloat16_t, Position::UB> view_156 = ub_work.get(gu_slot_v_carry); // #1334
                const GMTensor<bfloat16_t> view_157 = x_shared[(sh_r_lo * 3072)]; // #1337
                gm_to_ub_pad(view_156, view_157, 1, (rn_p0 * 3072) * 2, 0, 0, false, 0, 4); // #1338 #16458 #1339
                ev_gu_ready.set(); // #1340
                const int32_t sub_105 = n_sh_q_b - 1; // #1341
                int32_t gu_slot_v_2_state = gu_slot_v_carry; // #14574
                int32_t h_slot_v_2_state = h_slot_v_carry; // #14575
                for (int32_t qb = 0; qb < sub_105; qb += 1) { // #14580
                    const int32_t gu_slot_v_carry_1 = (int32_t)(gu_slot_v_2_state); // #14576
                    const int32_t h_slot_v_carry_1 = (int32_t)(h_slot_v_2_state); // #14577
                    const int32_t r_nxt = sh_r_lo + ((qb + 1) * 4); // #1342 #1343 #1344
                    const int32_t rn_nxt = Min(4, sh_r_hi - r_nxt); // #1345 #1346
                    ev_gu_valid.wait(); // #1347
                    const int32_t add_102 = gu_slot_v_carry_1 + 1; // #1348
                    const Tensor<bfloat16_t, Position::UB> slot_92 = ub_work.get(add_102); // #1349
                    const Tensor<bfloat16_t, Position::UB> view_158 = ub_work.get(add_102); // #1350
                    const GMTensor<bfloat16_t> view_159 = x_shared[(r_nxt * 3072)]; // #1353
                    gm_to_ub_pad(view_158, view_159, 1, (rn_nxt * 3072) * 2, 0, 0, false, 0, 4); // #1354 #16459 #1355
                    ev_gu_ready.set(); // #1356
                    const int32_t r0 = sh_r_lo + (qb * 4); // #1357 #1358
                    const int32_t rn = Min(4, sh_r_hi - r0); // #1359 #1360
                    ev_gu_ready.wait(); // #1361
                    ev_h_valid.wait(); // #1362
                    const Tensor<bfloat16_t, Position::UB> slot_93 = ub_work.get(gu_slot_v_carry_1); // #1363
                    const Tensor<uint8_t, Position::UB> slot_94 = ub_h_q.get(h_slot_v_carry_1); // #1364
                    const Tensor<uint8_t, Position::UB> view_160 = ub_h_q.get(h_slot_v_carry_1); // #1365
                    const Tensor<uint16_t, Position::UB> view_161 =
                        ub_h_q.get(h_slot_v_carry_1).as<uint16_t>(); // #1366
                    const Tensor<uint16_t, Position::UB> view_162 =
                        ub_h_q.get(h_slot_v_carry_1).as<uint16_t>(); // #1367
                    const Tensor<uint8_t, Position::UB> slot_95 = ub_h_sp.get(h_slot_v_carry_1); // #1368
                    const Tensor<uint8_t, Position::UB> view_163 = ub_h_sp.get(h_slot_v_carry_1); // #1369
                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mxfp8_256(
                        slot_93.ptr(), view_162.ptr(), view_163.ptr(), (int32_t)(rn * 12)); // #1370 #1471
                    ev_gu_valid.set(); // #1472
                    ev_h_ready.set(); // #1473
                    ev_h_ready.wait(); // #1475
                    const GMTensor<uint8_t> view_164 = x_shared_e4m3[(r0 * 3072)]; // #1478
                    const Tensor<uint8_t, Position::UB> slot_96 = ub_h_q.get(h_slot_v_carry_1); // #1479
                    const Tensor<uint8_t, Position::UB> view_165 = ub_h_q.get(h_slot_v_carry_1); // #1480
                    const Tensor<uint8_t, Position::UB> view_166 = ub_h_q.get(h_slot_v_carry_1); // #1481
                    ub_to_gm_pad(view_164, view_166, 1, rn * 3072, 0, 0); // #1482 #1483
                    const GMTensor<uint8_t> view_167 = x_shared_scale[(r0 * 96)]; // #1486
                    const Tensor<uint8_t, Position::UB> slot_97 = ub_h_sp.get(h_slot_v_carry_1); // #1487
                    const Tensor<uint8_t, Position::UB> view_168 = ub_h_sp.get(h_slot_v_carry_1); // #1488
                    const Tensor<uint8_t, Position::UB> view_169 = ub_h_sp.get(h_slot_v_carry_1); // #1489
                    ub_to_gm_pad(view_167, view_169, 1, rn * 96, 0, 0); // #1490 #1491
                    ev_h_valid.set(); // #1492
                    const int32_t h_slot_v_1 = h_slot_v_carry_1 + 1; // #1493
                    gu_slot_v_2_state = add_102; // #14578
                    h_slot_v_2_state = h_slot_v_1; // #14579
                }
                const int32_t gu_slot_v_2 = (int32_t)(gu_slot_v_2_state); // #14581
                const int32_t h_slot_v_2 = (int32_t)(h_slot_v_2_state); // #14582
                const int32_t r_lst = sh_r_lo + ((n_sh_q_b - 1) * 4); // #1496 #1497 #1498
                const int32_t rn_lst = Min(4, sh_r_hi - r_lst); // #1499 #1500
                ev_gu_ready.wait(); // #1501
                ev_h_valid.wait(); // #1502
                const Tensor<bfloat16_t, Position::UB> slot_98 = ub_work.get(gu_slot_v_2); // #1503
                const Tensor<uint8_t, Position::UB> slot_99 = ub_h_q.get(h_slot_v_2); // #1504
                const Tensor<uint8_t, Position::UB> view_170 = ub_h_q.get(h_slot_v_2); // #1505
                const Tensor<uint16_t, Position::UB> view_171 = ub_h_q.get(h_slot_v_2).as<uint16_t>(); // #1506
                const Tensor<uint16_t, Position::UB> view_172 = ub_h_q.get(h_slot_v_2).as<uint16_t>(); // #1507
                const Tensor<uint8_t, Position::UB> slot_100 = ub_h_sp.get(h_slot_v_2); // #1508
                const Tensor<uint8_t, Position::UB> view_173 = ub_h_sp.get(h_slot_v_2); // #1509
                local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mxfp8_256(
                    slot_98.ptr(), view_172.ptr(), view_173.ptr(), (int32_t)(rn_lst * 12)); // #1510 #1511
                ev_gu_valid.set(); // #1512
                ev_h_ready.set(); // #1513
                const int32_t gu_slot_v_3 = gu_slot_v_2 + 1; // #1514
                ev_h_ready.wait(); // #1515
                const GMTensor<uint8_t> view_174 = x_shared_e4m3[(r_lst * 3072)]; // #1518
                const Tensor<uint8_t, Position::UB> slot_101 = ub_h_q.get(h_slot_v_2); // #1519
                const Tensor<uint8_t, Position::UB> view_175 = ub_h_q.get(h_slot_v_2); // #1520
                const Tensor<uint8_t, Position::UB> view_176 = ub_h_q.get(h_slot_v_2); // #1521
                ub_to_gm_pad(view_174, view_176, 1, rn_lst * 3072, 0, 0); // #1522 #1523
                const GMTensor<uint8_t> view_177 = x_shared_scale[(r_lst * 96)]; // #1526
                const Tensor<uint8_t, Position::UB> slot_102 = ub_h_sp.get(h_slot_v_2); // #1527
                const Tensor<uint8_t, Position::UB> view_178 = ub_h_sp.get(h_slot_v_2); // #1528
                const Tensor<uint8_t, Position::UB> view_179 = ub_h_sp.get(h_slot_v_2); // #1529
                ub_to_gm_pad(view_177, view_179, 1, rn_lst * 96, 0, 0); // #1530 #1531
                ev_h_valid.set(); // #1532
                const int32_t h_slot_v_3 = h_slot_v_2 + 1; // #1533
                gu_slot_v_4_state = gu_slot_v_3; // #14583
                h_slot_v_4_state = h_slot_v_3; // #14584
            } else {
                gu_slot_v_4_state = gu_slot_v_carry; // #14585
                h_slot_v_4_state = h_slot_v_carry; // #14586
            }
            const int32_t gu_slot_v_4 = (int32_t)(gu_slot_v_4_state); // #14587
            const int32_t h_slot_v_4 = (int32_t)(h_slot_v_4_state); // #14588
            gu_slot_v_5_state = gu_slot_v_4; // #14589
            h_slot_v_5_state = h_slot_v_4; // #14590
        }
        const int32_t gu_slot_v_5 = (int32_t)(gu_slot_v_5_state); // #14592
        const int32_t h_slot_v_5 = (int32_t)(h_slot_v_5_state); // #14593
        const bool cmp_56 = (gu_slot_v_5 & 1) != 0; // #1539 #1540
        int32_t gu_slot_v_7_state = 0; // #14594
        if (cmp_56) { // #1548
            ev_gu_valid.wait(); // #1541
            ev_gu_ready.set(); // #1542
            ev_gu_ready.wait(); // #1543
            ev_gu_valid.set(); // #1544
            gu_slot_v_7_state = gu_slot_v_5 + 1; // #1545 #14595
        } else {
            gu_slot_v_7_state = gu_slot_v_5; // #14596
        }
        const int32_t gu_slot_v_7 = (int32_t)(gu_slot_v_7_state); // #14597
        const bool cmp_57 = (h_slot_v_5 & 1) != 0; // #1549 #1550
        int32_t h_slot_v_7_state = 0; // #14598
        if (cmp_57) { // #1558
            ev_h_valid.wait(); // #1551
            ev_h_ready.set(); // #1552
            ev_h_ready.wait(); // #1553
            ev_h_valid.set(); // #1554
            h_slot_v_7_state = h_slot_v_5 + 1; // #1555 #14599
        } else {
            h_slot_v_7_state = h_slot_v_5; // #14600
        }
        const int32_t h_slot_v_7 = (int32_t)(h_slot_v_7_state); // #14601
        PipeBarrier<PIPE_ALL>(); // #1559
        VEC_READY<PIPE_MTE3>(8); // #1560
        gu_slot_v_8_state = gu_slot_v_7; // #14602
        h_slot_v_8_state = h_slot_v_7; // #14603
        has_m1_w0_1_state = has_m1_7; // #14604
        m0_w0_1_state = m0_idx_6; // #14605
        m1_w0_1_state = m1_idx_4; // #14606
    } else {
        gu_slot_v_8_state = 0; // #14607
        h_slot_v_8_state = 0; // #14608
        has_m1_w0_1_state = 0; // #14609
        m0_w0_1_state = 0; // #14610
        m1_w0_1_state = 0; // #14611
    }
    const int32_t gu_slot_v_8 = (int32_t)(gu_slot_v_8_state); // #14612
    const int32_t h_slot_v_8 = (int32_t)(h_slot_v_8_state); // #14613
    const int32_t has_m1_w0_1 = (int32_t)(has_m1_w0_1_state); // #14614
    const int32_t m0_w0_1 = (int32_t)(m0_w0_1_state); // #14615
    const int32_t m1_w0_1 = (int32_t)(m1_w0_1_state); // #14616
    const bool cmp_58 = my_sh_tiles > 0; // #1578
    int32_t can_pair_w0_6_state = 0; // #14617
    int32_t h_base0_w0_2_state = 0; // #14618
    int32_t h_base1_w0_2_state = 0; // #14619
    int32_t local_a1_4_state = 0; // #14620
    int32_t local_b1_5_state = 0; // #14621
    int32_t local_vm0_w0_2_state = 0; // #14622
    int32_t local_vm1_w0_2_state = 0; // #14623
    int32_t nb_a1_4_state = 0; // #14624
    int32_t nb_tot1_4_state = 0; // #14625
    int32_t r_lo_a1_4_state = 0; // #14626
    int32_t r_lo_b1_5_state = 0; // #14627
    if (cmp_58) { // #1774
        const int32_t sub_116 = (G - 1) - gid; // #1579 #1580
        const int32_t sh_tid_4 = sub_116 + (m0_w0_1 * G); // #1581 #1582
        const bool cmp_59 = sh_tid_4 < t0_sh; // #1583
        int32_t mod_id_24_state = 0; // #14628
        int32_t vm_24_state = 0; // #14630
        if (cmp_59) { // #1612
            const int32_t row_start_20 = sh_tid_4 * 128; // #1585
            const int32_t vm_20 = Min(128, M0 - row_start_20); // #1586 #1587
            mod_id_24_state = 0; // #14631
            vm_24_state = vm_20; // #14633
        } else {
            const bool cmp_60 = sh_tid_4 < (t0_sh + t1_sh); // #1588 #1589
            int32_t mod_id_23_state = 0; // #14634
            int32_t vm_23_state = 0; // #14636
            if (cmp_60) { // #1609
                const int32_t local_t_8 = sh_tid_4 - t0_sh; // #1591
                const int32_t row_start_21 = M0 + (local_t_8 * 128); // #1592 #1593
                const int32_t vm_21 = Min(128, (M0 + M1) - row_start_21); // #1594 #1595 #1596
                mod_id_23_state = 1; // #14637
                vm_23_state = vm_21; // #14639
            } else {
                const int32_t local_t_9 = (sh_tid_4 - t0_sh) - t1_sh; // #1598 #1599
                const int32_t add_110 = M0 + M1; // #1600
                const int32_t row_start_22 = add_110 + (local_t_9 * 128); // #1601 #1602
                const int32_t vm_22 = Min(128, (add_110 + M2) - row_start_22); // #1604 #1605 #1606
                mod_id_23_state = 2; // #14640
                vm_23_state = vm_22; // #14642
            }
            const int32_t mod_id_23 = (int32_t)(mod_id_23_state); // #14643
            const int32_t vm_23 = (int32_t)(vm_23_state); // #14645
            mod_id_24_state = mod_id_23; // #14646
            vm_24_state = vm_23; // #14648
        }
        const int32_t mod_id_24 = (int32_t)(mod_id_24_state); // #14649
        const int32_t vm_24 = (int32_t)(vm_24_state); // #14650
        const bool cmp_61 = has_m1_w0_1 != 0; // #1614
        int32_t can_pair_w0_5_state = 0; // #14651
        int32_t vm_sh1_w0_1_state = 0; // #14652
        if (cmp_61) { // #1661
            const int32_t sh_tid_5 = sub_116 + (m1_w0_1 * G); // #1617 #1618
            const bool cmp_62 = sh_tid_5 < t0_sh; // #1619
            int32_t mod_id_29_state = 0; // #14653
            int32_t vm_29_state = 0; // #14655
            if (cmp_62) { // #1648
                const int32_t row_start_25 = sh_tid_5 * 128; // #1621
                const int32_t vm_25 = Min(128, M0 - row_start_25); // #1622 #1623
                mod_id_29_state = 0; // #14656
                vm_29_state = vm_25; // #14658
            } else {
                const bool cmp_63 = sh_tid_5 < (t0_sh + t1_sh); // #1624 #1625
                int32_t mod_id_28_state = 0; // #14659
                int32_t vm_28_state = 0; // #14661
                if (cmp_63) { // #1645
                    const int32_t local_t_10 = sh_tid_5 - t0_sh; // #1627
                    const int32_t row_start_26 = M0 + (local_t_10 * 128); // #1628 #1629
                    const int32_t vm_26 = Min(128, (M0 + M1) - row_start_26); // #1630 #1631 #1632
                    mod_id_28_state = 1; // #14662
                    vm_28_state = vm_26; // #14664
                } else {
                    const int32_t local_t_11 = (sh_tid_5 - t0_sh) - t1_sh; // #1634 #1635
                    const int32_t add_115 = M0 + M1; // #1636
                    const int32_t row_start_27 = add_115 + (local_t_11 * 128); // #1637 #1638
                    const int32_t vm_27 = Min(128, (add_115 + M2) - row_start_27); // #1640 #1641 #1642
                    mod_id_28_state = 2; // #14665
                    vm_28_state = vm_27; // #14667
                }
                const int32_t mod_id_28 = (int32_t)(mod_id_28_state); // #14668
                const int32_t vm_28 = (int32_t)(vm_28_state); // #14670
                mod_id_29_state = mod_id_28; // #14671
                vm_29_state = vm_28; // #14673
            }
            const int32_t mod_id_29 = (int32_t)(mod_id_29_state); // #14674
            const int32_t vm_29 = (int32_t)(vm_29_state); // #14675
            const bool cmp_64 = has_mod == 0; // #1649
            int32_t can_pair_w0_4_state = 0; // #14676
            if (cmp_64) { // #1658
                can_pair_w0_4_state = 1; // #14677
            } else {
                const bool cmp_65 = mod_id_24 == mod_id_29; // #1651
                int32_t can_pair_w0_3_state = 0; // #14678
                if (cmp_65) { // #1655
                    can_pair_w0_3_state = 1; // #14679
                } else {
                    can_pair_w0_3_state = 0; // #14680
                }
                can_pair_w0_4_state = (int32_t)(can_pair_w0_3_state); // #14681 #14682
            }
            can_pair_w0_5_state = (int32_t)(can_pair_w0_4_state); // #14683 #14684
            vm_sh1_w0_1_state = vm_29; // #14685
        } else {
            can_pair_w0_5_state = 0; // #14686
            vm_sh1_w0_1_state = 0; // #14687
        }
        const int32_t can_pair_w0_5 = (int32_t)(can_pair_w0_5_state); // #14688
        const int32_t vm_sh1_w0_1 = (int32_t)(vm_sh1_w0_1_state); // #14689
        const int32_t local_vm0_w0_1 = Min(64, Max(vm_24 - sb_sh_row, 0)); // #1662 #1663 #1664
        const int32_t local_vm1_w0_1 = Min(64, Max(vm_sh1_w0_1 - sb_sh_row, 0)); // #1665 #1666 #1667
        const int32_t mul_52 = gid * M_max; // #1668
        const int32_t h_base0_w0_1 = (mul_52 + m0_w0_1) * n_sh_h_chunks; // #1669 #1670
        const int32_t h_base1_w0_1 = (mul_52 + m1_w0_1) * n_sh_h_chunks; // #1672 #1673
        const bool cmp_66 = odd_sh != 0; // #1674
        int32_t local_a1_3_state = 0; // #14690
        int32_t local_b1_4_state = 0; // #14691
        int32_t nb_a1_3_state = 0; // #14692
        int32_t nb_tot1_3_state = 0; // #14693
        int32_t r_lo_a1_3_state = 0; // #14694
        int32_t r_lo_b1_4_state = 0; // #14695
        if (cmp_66) { // #1771
            const bool cmp_67 = n_sh_waves > 1; // #1675
            int32_t local_a1_2_state = 0; // #14696
            int32_t local_b1_3_state = 0; // #14697
            int32_t nb_a1_2_state = 0; // #14698
            int32_t nb_tot1_2_state = 0; // #14699
            int32_t r_lo_a1_2_state = 0; // #14700
            int32_t r_lo_b1_3_state = 0; // #14701
            if (cmp_67) { // #1768
                int32_t has_m1_10_state = 0; // #14702
                int32_t m0_idx_7_state = 0; // #14703
                int32_t m1_idx_5_state = 0; // #14704
                if (cmp_66) { // #1681
                    has_m1_10_state = 1; // #14705
                    m0_idx_7_state = 0; // #14706
                    m1_idx_5_state = 1; // #14707
                } else {
                    has_m1_10_state = 1; // #14708
                    m0_idx_7_state = 2; // #14709
                    m1_idx_5_state = 3; // #14710
                }
                const int32_t m0_idx_7 = (int32_t)(m0_idx_7_state); // #14712
                const int32_t m1_idx_5 = (int32_t)(m1_idx_5_state); // #14713
                const int32_t sh_tid_6 = sub_116 + (m0_idx_7 * G); // #1684 #1685
                const bool cmp_69 = sh_tid_6 < t0_sh; // #1686
                int32_t row_start_34_state = 0; // #14715
                int32_t vm_34_state = 0; // #14716
                if (cmp_69) { // #1715
                    const int32_t row_start_30 = sh_tid_6 * 128; // #1688
                    const int32_t vm_30 = Min(128, M0 - row_start_30); // #1689 #1690
                    row_start_34_state = row_start_30; // #14718
                    vm_34_state = vm_30; // #14719
                } else {
                    const bool cmp_70 = sh_tid_6 < (t0_sh + t1_sh); // #1691 #1692
                    int32_t row_start_33_state = 0; // #14721
                    int32_t vm_33_state = 0; // #14722
                    if (cmp_70) { // #1712
                        const int32_t local_t_12 = sh_tid_6 - t0_sh; // #1694
                        const int32_t row_start_31 = M0 + (local_t_12 * 128); // #1695 #1696
                        const int32_t vm_31 = Min(128, (M0 + M1) - row_start_31); // #1697 #1698 #1699
                        row_start_33_state = row_start_31; // #14724
                        vm_33_state = vm_31; // #14725
                    } else {
                        const int32_t local_t_13 = (sh_tid_6 - t0_sh) - t1_sh; // #1701 #1702
                        const int32_t add_122 = M0 + M1; // #1703
                        const int32_t row_start_32 = add_122 + (local_t_13 * 128); // #1704 #1705
                        const int32_t vm_32 = Min(128, (add_122 + M2) - row_start_32); // #1707 #1708 #1709
                        row_start_33_state = row_start_32; // #14727
                        vm_33_state = vm_32; // #14728
                    }
                    const int32_t row_start_33 = (int32_t)(row_start_33_state); // #14730
                    const int32_t vm_33 = (int32_t)(vm_33_state); // #14731
                    row_start_34_state = row_start_33; // #14733
                    vm_34_state = vm_33; // #14734
                }
                const int32_t row_start_34 = (int32_t)(row_start_34_state); // #14735
                const int32_t vm_34 = (int32_t)(vm_34_state); // #14736
                const int32_t r_lo_a1_1 = row_start_34 + sb_sh_row; // #1716
                const int32_t local_a1_1 = Min(64, Max(vm_34 - sb_sh_row, 0)); // #1717 #1718 #1719
                const int32_t idiv_170 = local_a1_1 / 4; // #17097
                const int32_t idiv_171 = local_a1_1 % 4; // #17098
                const bool idiv_172 = idiv_171 != 0; // #17099
                const bool idiv_173 = local_a1_1 < 0; // #17100
                const bool idiv_175 = idiv_173 == false; // #17102
                const bool idiv_176 = idiv_172 && idiv_175; // #17103
                const int32_t idiv_177 = (idiv_176) ? (1) : (0); // #17104
                const int32_t nb_a1_1 = idiv_170 + idiv_177; // #1720
                int32_t local_b1_2_state = 0; // #14737
                int32_t nb_b1_2_state = 0; // #14738
                int32_t r_lo_b1_2_state = 0; // #14739
                const int32_t sh_tid_7 = sub_116 + (m1_idx_5 * G); // #1725 #1726
                const bool cmp_72 = sh_tid_7 < t0_sh; // #1727
                int32_t row_start_39_state = 0; // #14741
                int32_t vm_39_state = 0; // #14742
                if (cmp_72) { // #1756
                    const int32_t row_start_35 = sh_tid_7 * 128; // #1729
                    const int32_t vm_35 = Min(128, M0 - row_start_35); // #1730 #1731
                    row_start_39_state = row_start_35; // #14744
                    vm_39_state = vm_35; // #14745
                } else {
                    const bool cmp_73 = sh_tid_7 < (t0_sh + t1_sh); // #1732 #1733
                    int32_t row_start_38_state = 0; // #14747
                    int32_t vm_38_state = 0; // #14748
                    if (cmp_73) { // #1753
                        const int32_t local_t_14 = sh_tid_7 - t0_sh; // #1735
                        const int32_t row_start_36 = M0 + (local_t_14 * 128); // #1736 #1737
                        const int32_t vm_36 = Min(128, (M0 + M1) - row_start_36); // #1738 #1739 #1740
                        row_start_38_state = row_start_36; // #14750
                        vm_38_state = vm_36; // #14751
                    } else {
                        const int32_t local_t_15 = (sh_tid_7 - t0_sh) - t1_sh; // #1742 #1743
                        const int32_t add_127 = M0 + M1; // #1744
                        const int32_t row_start_37 = add_127 + (local_t_15 * 128); // #1745 #1746
                        const int32_t vm_37 = Min(128, (add_127 + M2) - row_start_37); // #1748 #1749 #1750
                        row_start_38_state = row_start_37; // #14753
                        vm_38_state = vm_37; // #14754
                    }
                    const int32_t row_start_38 = (int32_t)(row_start_38_state); // #14756
                    const int32_t vm_38 = (int32_t)(vm_38_state); // #14757
                    row_start_39_state = row_start_38; // #14759
                    vm_39_state = vm_38; // #14760
                }
                const int32_t row_start_39 = (int32_t)(row_start_39_state); // #14761
                const int32_t vm_39 = (int32_t)(vm_39_state); // #14762
                const int32_t r_lo_b1_1 = row_start_39 + sb_sh_row; // #1757
                const int32_t local_b1_1 = Min(64, Max(vm_39 - sb_sh_row, 0)); // #1758 #1759 #1760
                const int32_t idiv_178 = local_b1_1 / 4; // #17105
                const int32_t idiv_179 = local_b1_1 % 4; // #17106
                const bool idiv_180 = idiv_179 != 0; // #17107
                const bool idiv_181 = local_b1_1 < 0; // #17108
                const bool idiv_183 = idiv_181 == false; // #17110
                const bool idiv_184 = idiv_180 && idiv_183; // #17111
                const int32_t idiv_185 = (idiv_184) ? (1) : (0); // #17112
                const int32_t nb_b1_1 = idiv_178 + idiv_185; // #1761
                local_b1_2_state = local_b1_1; // #14763
                nb_b1_2_state = nb_b1_1; // #14764
                r_lo_b1_2_state = r_lo_b1_1; // #14765
                const int32_t local_b1_2 = (int32_t)(local_b1_2_state); // #14769
                const int32_t nb_b1_2 = (int32_t)(nb_b1_2_state); // #14770
                const int32_t r_lo_b1_2 = (int32_t)(r_lo_b1_2_state); // #14771
                const int32_t nb_tot1_1 = nb_a1_1 + nb_b1_2; // #1765
                local_a1_2_state = local_a1_1; // #14772
                local_b1_3_state = local_b1_2; // #14773
                nb_a1_2_state = nb_a1_1; // #14774
                nb_tot1_2_state = nb_tot1_1; // #14775
                r_lo_a1_2_state = r_lo_a1_1; // #14776
                r_lo_b1_3_state = r_lo_b1_2; // #14777
            } else {
                local_a1_2_state = 0; // #14778
                local_b1_3_state = 0; // #14779
                nb_a1_2_state = 0; // #14780
                nb_tot1_2_state = 0; // #14781
                r_lo_a1_2_state = 0; // #14782
                r_lo_b1_3_state = 0; // #14783
            }
            const int32_t local_a1_2 = (int32_t)(local_a1_2_state); // #14784
            const int32_t local_b1_3 = (int32_t)(local_b1_3_state); // #14785
            const int32_t nb_a1_2 = (int32_t)(nb_a1_2_state); // #14786
            const int32_t nb_tot1_2 = (int32_t)(nb_tot1_2_state); // #14787
            const int32_t r_lo_a1_2 = (int32_t)(r_lo_a1_2_state); // #14788
            const int32_t r_lo_b1_3 = (int32_t)(r_lo_b1_3_state); // #14789
            local_a1_3_state = local_a1_2; // #14790
            local_b1_4_state = local_b1_3; // #14791
            nb_a1_3_state = nb_a1_2; // #14792
            nb_tot1_3_state = nb_tot1_2; // #14793
            r_lo_a1_3_state = r_lo_a1_2; // #14794
            r_lo_b1_4_state = r_lo_b1_3; // #14795
        } else {
            local_a1_3_state = 0; // #14796
            local_b1_4_state = 0; // #14797
            nb_a1_3_state = 0; // #14798
            nb_tot1_3_state = 0; // #14799
            r_lo_a1_3_state = 0; // #14800
            r_lo_b1_4_state = 0; // #14801
        }
        const int32_t local_a1_3 = (int32_t)(local_a1_3_state); // #14802
        const int32_t local_b1_4 = (int32_t)(local_b1_4_state); // #14803
        const int32_t nb_a1_3 = (int32_t)(nb_a1_3_state); // #14804
        const int32_t nb_tot1_3 = (int32_t)(nb_tot1_3_state); // #14805
        const int32_t r_lo_a1_3 = (int32_t)(r_lo_a1_3_state); // #14806
        const int32_t r_lo_b1_4 = (int32_t)(r_lo_b1_4_state); // #14807
        can_pair_w0_6_state = can_pair_w0_5; // #14808
        h_base0_w0_2_state = h_base0_w0_1; // #14809
        h_base1_w0_2_state = h_base1_w0_1; // #14810
        local_a1_4_state = local_a1_3; // #14811
        local_b1_5_state = local_b1_4; // #14812
        local_vm0_w0_2_state = local_vm0_w0_1; // #14813
        local_vm1_w0_2_state = local_vm1_w0_1; // #14814
        nb_a1_4_state = nb_a1_3; // #14815
        nb_tot1_4_state = nb_tot1_3; // #14816
        r_lo_a1_4_state = r_lo_a1_3; // #14817
        r_lo_b1_5_state = r_lo_b1_4; // #14818
    } else {
        can_pair_w0_6_state = 0; // #14819
        h_base0_w0_2_state = 0; // #14820
        h_base1_w0_2_state = 0; // #14821
        local_a1_4_state = 0; // #14822
        local_b1_5_state = 0; // #14823
        local_vm0_w0_2_state = 0; // #14824
        local_vm1_w0_2_state = 0; // #14825
        nb_a1_4_state = 0; // #14826
        nb_tot1_4_state = 0; // #14827
        r_lo_a1_4_state = 0; // #14828
        r_lo_b1_5_state = 0; // #14829
    }
    const int32_t can_pair_w0_6 = (int32_t)(can_pair_w0_6_state); // #14830
    const int32_t h_base0_w0_2 = (int32_t)(h_base0_w0_2_state); // #14831
    const int32_t h_base1_w0_2 = (int32_t)(h_base1_w0_2_state); // #14832
    const int32_t local_a1_4 = (int32_t)(local_a1_4_state); // #14833
    const int32_t local_b1_5 = (int32_t)(local_b1_5_state); // #14834
    const int32_t local_vm0_w0_2 = (int32_t)(local_vm0_w0_2_state); // #14835
    const int32_t local_vm1_w0_2 = (int32_t)(local_vm1_w0_2_state); // #14836
    const int32_t nb_a1_4 = (int32_t)(nb_a1_4_state); // #14837
    const int32_t nb_tot1_4 = (int32_t)(nb_tot1_4_state); // #14838
    const int32_t r_lo_a1_4 = (int32_t)(r_lo_a1_4_state); // #14839
    const int32_t r_lo_b1_5 = (int32_t)(r_lo_b1_5_state); // #14840
    int32_t gu_beat_v_4_state = 0; // #14841
    int32_t h_slot_v_12_state = h_slot_v_8; // #14842
    int32_t p0_done_5_state = 0; // #14843
    for (int32_t h_hist = 0; h_hist < H; h_hist += 1) { // #14894
        const int32_t gu_beat_v_carry = (int32_t)(gu_beat_v_4_state); // #14844
        const int32_t h_slot_v_carry_2 = (int32_t)(h_slot_v_12_state); // #14845
        const int32_t p0_done_carry = (int32_t)(p0_done_5_state); // #14846
        simt::launch<local_moe_ffn_mixed_w4a4_w8a8_detail::simt_mx_route_hist_head>(256, topk_indices.ptr(),
            local_hist.ptr(), route_ub.ptr(), (int32_t)(vid), (int32_t)(V), (int32_t)(h_hist), (int32_t)(E_per_h),
            (int32_t)(Eh_pad), (int32_t)(S_six), (int32_t)(r_s_lo), (int32_t)(n_route_elems), (int32_t)(H),
            (int32_t)(VH)); // #1801
        const bool cmp_74 = my_sh_tiles > 0; // #1802
        int32_t gu_beat_v_3_state = 0; // #14847
        int32_t h_slot_v_11_state = 0; // #14848
        int32_t p0_done_4_state = 0; // #14849
        if (cmp_74) { // #2472
            const bool cmp_75 = p0_done_carry < n_sh_h_chunks; // #1803
            int32_t gu_beat_v_2_state = 0; // #14850
            int32_t h_slot_v_10_state = 0; // #14851
            int32_t p0_done_3_state = 0; // #14852
            if (cmp_75) { // #2469
                const bool cmp_76 = (h_hist + 1) < H; // #1804 #1805
                int32_t gu_beat_v_1_state = 0; // #14853
                int32_t h_slot_v_9_state = 0; // #14854
                int32_t p0_done_2_state = 0; // #14855
                if (cmp_76) { // #2466
                    const bool cmp_77 = can_pair_w0_6 != 0; // #1806
                    int32_t gu_b_3_state = 0; // #14856
                    int32_t h_s_2_state = 0; // #14857
                    if (cmp_77) { // #2462
                        WAIT_CUBE<PIPE_S>(1); // #1807
                        ev_h_valid.wait(); // #1808
                        const bool cmp_78 = local_vm0_w0_2 > 0; // #1809
                        if (cmp_78) { // #2053
                            const Tensor<bfloat16_t, Position::UB> slot_103 = ub_cv_g.get(gu_beat_v_carry); // #1810
                            const Tensor<uint8_t, Position::UB> slot_104 = ub_h_q.get(h_slot_v_carry_2); // #1811
                            const Tensor<bfloat16_t, Position::UB> sh_g = ub_cv_g.get(gu_beat_v_carry); // #1812
                            const Tensor<bfloat16_t, Position::UB> sh_u = ub_cv_g.get(gu_beat_v_carry)[8192]; // #1813
                            const Tensor<float, Position::UB> view_180 =
                                ub_cv_g.get(gu_beat_v_carry).as<float>(); // #1814
                            const Tensor<float, Position::UB> sh_g_f32 =
                                ub_cv_g.get(gu_beat_v_carry).as<float>(); // #1815
                            const Tensor<float, Position::UB> view_181 =
                                ub_cv_g.get(gu_beat_v_carry).as<float>()[4096]; // #1816
                            const Tensor<float, Position::UB> sh_u_f32 =
                                ub_cv_g.get(gu_beat_v_carry).as<float>()[4096]; // #1817
                            const Tensor<uint16_t, Position::UB> view_182 =
                                ub_h_q.get(h_slot_v_carry_2).as<uint16_t>(); // #1818
                            const Tensor<uint16_t, Position::UB> out_q_u16 =
                                ub_h_q.get(h_slot_v_carry_2).as<uint16_t>(); // #1819
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g.ptr(),
                                sh_u.ptr(), sh_g_f32.ptr(), sh_u_f32.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16.ptr(), ub_h_s0.ptr(), (int32_t)(local_vm0_w0_2)); // #2052
                        }
                        ev_h_valid.wait(); // #2054
                        const bool cmp_79 = local_vm1_w0_2 > 0; // #2055
                        if (cmp_79) { // #2068
                            const Tensor<bfloat16_t, Position::UB> slot_105 = ub_cv_u.get(gu_beat_v_carry); // #2056
                            const Tensor<uint8_t, Position::UB> slot_106 =
                                ub_h_q.get((h_slot_v_carry_2 + 1)); // #2057 #2058
                            const Tensor<bfloat16_t, Position::UB> sh_g_1 = ub_cv_u.get(gu_beat_v_carry); // #2059
                            const Tensor<bfloat16_t, Position::UB> sh_u_1 = ub_cv_u.get(gu_beat_v_carry)[8192]; // #2060
                            const Tensor<float, Position::UB> view_183 =
                                ub_cv_u.get(gu_beat_v_carry).as<float>(); // #2061
                            const Tensor<float, Position::UB> sh_g_f32_1 =
                                ub_cv_u.get(gu_beat_v_carry).as<float>(); // #2062
                            const Tensor<float, Position::UB> view_184 =
                                ub_cv_u.get(gu_beat_v_carry).as<float>()[4096]; // #2063
                            const Tensor<float, Position::UB> sh_u_f32_1 =
                                ub_cv_u.get(gu_beat_v_carry).as<float>()[4096]; // #2064
                            const Tensor<uint16_t, Position::UB> view_185 =
                                ub_h_q.get((h_slot_v_carry_2 + 1)).as<uint16_t>(); // #2065
                            const Tensor<uint16_t, Position::UB> out_q_u16_1 =
                                ub_h_q.get((h_slot_v_carry_2 + 1)).as<uint16_t>(); // #2066
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_1.ptr(),
                                sh_u_1.ptr(), sh_g_f32_1.ptr(), sh_u_f32_1.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_1.ptr(), ub_h_s2.ptr(), (int32_t)(local_vm1_w0_2)); // #2067
                        }
                        VEC_READY<PIPE_V>(1); // #2069
                        const int32_t gu_b = gu_beat_v_carry + 1; // #2070
                        WAIT_CUBE<PIPE_S>(1); // #2071
                        if (cmp_78) { // #2334
                            const Tensor<bfloat16_t, Position::UB> slot_107 = ub_cv_g.get(gu_b); // #2073
                            const Tensor<uint8_t, Position::UB> slot_108 = ub_h_q.get(h_slot_v_carry_2); // #2074
                            const Tensor<uint8_t, Position::UB> slot_109 = ub_h_sp.get(h_slot_v_carry_2); // #2075
                            const Tensor<bfloat16_t, Position::UB> sh_g_2 = ub_cv_g.get(gu_b); // #2076
                            const Tensor<bfloat16_t, Position::UB> sh_u_2 = ub_cv_g.get(gu_b)[8192]; // #2077
                            const Tensor<float, Position::UB> view_186 = ub_cv_g.get(gu_b).as<float>(); // #2078
                            const Tensor<float, Position::UB> sh_g_f32_2 = ub_cv_g.get(gu_b).as<float>(); // #2079
                            const Tensor<float, Position::UB> view_187 = ub_cv_g.get(gu_b).as<float>()[4096]; // #2080
                            const Tensor<float, Position::UB> sh_u_f32_2 = ub_cv_g.get(gu_b).as<float>()[4096]; // #2081
                            const Tensor<uint16_t, Position::UB> view_188 =
                                ub_h_q.get(h_slot_v_carry_2).as<uint16_t>(); // #2082
                            const Tensor<uint16_t, Position::UB> out_q_u16_2 =
                                ub_h_q.get(h_slot_v_carry_2).as<uint16_t>(); // #2083
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_2.ptr(),
                                sh_u_2.ptr(), sh_g_f32_2.ptr(), sh_u_f32_2.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_2.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm0_w0_2)); // #2316
                            const Tensor<uint32_t, Position::UB> view_189 = ub_h_s0.as<uint32_t>(); // #2317
                            const Tensor<uint32_t, Position::UB> view_190 = ub_h_s0.as<uint32_t>(); // #2318
                            const Tensor<uint32_t, Position::UB> view_191 = ub_h_s1.as<uint32_t>(); // #2319
                            const Tensor<uint32_t, Position::UB> view_192 = ub_h_s1.as<uint32_t>(); // #2320
                            const Tensor<uint32_t, Position::UB> view_193 =
                                ub_h_sp.get(h_slot_v_carry_2).as<uint32_t>(); // #2321
                            const Tensor<uint32_t, Position::UB> view_194 =
                                ub_h_sp.get(h_slot_v_carry_2).as<uint32_t>(); // #2322
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zip_s4_to_s8(
                                view_190.ptr(), view_192.ptr(), view_194.ptr(), (int32_t)(local_vm0_w0_2)); // #2333
                        }
                        ev_h_ready.set(); // #2335
                        if (cmp_79) { // #2358
                            const Tensor<bfloat16_t, Position::UB> slot_110 = ub_cv_u.get(gu_b); // #2337
                            const int32_t add_132 = h_slot_v_carry_2 + 1; // #2338
                            const Tensor<uint8_t, Position::UB> slot_111 = ub_h_q.get(add_132); // #2339
                            const Tensor<uint8_t, Position::UB> slot_112 = ub_h_sp.get(add_132); // #2341
                            const Tensor<bfloat16_t, Position::UB> sh_g_3 = ub_cv_u.get(gu_b); // #2342
                            const Tensor<bfloat16_t, Position::UB> sh_u_3 = ub_cv_u.get(gu_b)[8192]; // #2343
                            const Tensor<float, Position::UB> view_195 = ub_cv_u.get(gu_b).as<float>(); // #2344
                            const Tensor<float, Position::UB> sh_g_f32_3 = ub_cv_u.get(gu_b).as<float>(); // #2345
                            const Tensor<float, Position::UB> view_196 = ub_cv_u.get(gu_b).as<float>()[4096]; // #2346
                            const Tensor<float, Position::UB> sh_u_f32_3 = ub_cv_u.get(gu_b).as<float>()[4096]; // #2347
                            const Tensor<uint16_t, Position::UB> view_197 = ub_h_q.get(add_132).as<uint16_t>(); // #2348
                            const Tensor<uint16_t, Position::UB> out_q_u16_3 =
                                ub_h_q.get(add_132).as<uint16_t>(); // #2349
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_3.ptr(),
                                sh_u_3.ptr(), sh_g_f32_3.ptr(), sh_u_f32_3.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_3.ptr(), ub_h_s3.ptr(), (int32_t)(local_vm1_w0_2)); // #2350
                            const Tensor<uint32_t, Position::UB> view_198 = ub_h_s2.as<uint32_t>(); // #2351
                            const Tensor<uint32_t, Position::UB> view_199 = ub_h_s2.as<uint32_t>(); // #2352
                            const Tensor<uint32_t, Position::UB> view_200 = ub_h_s3.as<uint32_t>(); // #2353
                            const Tensor<uint32_t, Position::UB> view_201 = ub_h_s3.as<uint32_t>(); // #2354
                            const Tensor<uint32_t, Position::UB> view_202 =
                                ub_h_sp.get(add_132).as<uint32_t>(); // #2355
                            const Tensor<uint32_t, Position::UB> view_203 =
                                ub_h_sp.get(add_132).as<uint32_t>(); // #2356
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zip_s4_to_s8(
                                view_199.ptr(), view_201.ptr(), view_203.ptr(), (int32_t)(local_vm1_w0_2)); // #2357
                        }
                        ev_h_ready.set(); // #2359
                        VEC_READY<PIPE_V>(1); // #2360
                        const int32_t gu_b_1 = gu_b + 1; // #2361
                        ev_h_ready.wait(); // #2362
                        if (cmp_78) { // #2379
                            const Tensor<uint8_t, Position::UB> slot_113 = ub_h_q.get(h_slot_v_carry_2); // #2364
                            const Tensor<uint8_t, Position::UB> slot_114 = ub_h_sp.get(h_slot_v_carry_2); // #2365
                            const int32_t add_134 = h_base0_w0_2 + p0_done_carry; // #2366
                            const GMTensor<uint8_t> view_204 =
                                sh_h_ws[((add_134 * 32768) + (sb_sh_row * 256))]; // #2369
                            const Tensor<uint8_t, Position::UB> view_205 = ub_h_q.get(h_slot_v_carry_2); // #2370
                            ub_to_gm_pad(view_204, view_205, 1, local_vm0_w0_2 * 256, 0, 0, 4); // #2371 #2372
                            const GMTensor<uint8_t> view_206 =
                                sh_scale_ws[((add_134 * 1024) + (sb_sh_row * 8))]; // #2375
                            const Tensor<uint8_t, Position::UB> view_207 = ub_h_sp.get(h_slot_v_carry_2); // #2376
                            ub_to_gm_pad(view_206, view_207, 1, local_vm0_w0_2 * 8, 0, 0, 4); // #2377 #2378
                        }
                        ev_h_valid.set(); // #2380
                        ev_h_ready.wait(); // #2381
                        if (cmp_79) { // #2400
                            const int32_t add_137 = h_slot_v_carry_2 + 1; // #2383
                            const Tensor<uint8_t, Position::UB> slot_115 = ub_h_q.get(add_137); // #2384
                            const Tensor<uint8_t, Position::UB> slot_116 = ub_h_sp.get(add_137); // #2386
                            const int32_t add_139 = h_base1_w0_2 + p0_done_carry; // #2387
                            const GMTensor<uint8_t> view_208 =
                                sh_h_ws[((add_139 * 32768) + (sb_sh_row * 256))]; // #2390
                            const Tensor<uint8_t, Position::UB> view_209 = ub_h_q.get(add_137); // #2391
                            ub_to_gm_pad(view_208, view_209, 1, local_vm1_w0_2 * 256, 0, 0, 4); // #2392 #2393
                            const GMTensor<uint8_t> view_210 =
                                sh_scale_ws[((add_139 * 1024) + (sb_sh_row * 8))]; // #2396
                            const Tensor<uint8_t, Position::UB> view_211 = ub_h_sp.get(add_137); // #2397
                            ub_to_gm_pad(view_210, view_211, 1, local_vm1_w0_2 * 8, 0, 0, 4); // #2398 #2399
                        }
                        ev_h_valid.set(); // #2401
                        const int32_t h_s = h_slot_v_carry_2 + 2; // #2402
                        gu_b_3_state = gu_b_1; // #14858
                        h_s_2_state = h_s; // #14859
                    } else {
                        WAIT_CUBE<PIPE_S>(1); // #2403
                        ev_h_valid.wait(); // #2404
                        const bool cmp_84 = local_vm0_w0_2 > 0; // #2405
                        if (cmp_84) { // #2436
                            const Tensor<bfloat16_t, Position::UB> slot_117 = ub_cv_g.get(gu_beat_v_carry); // #2406
                            const Tensor<uint8_t, Position::UB> slot_118 = ub_h_q.get(h_slot_v_carry_2); // #2407
                            const Tensor<bfloat16_t, Position::UB> sh_g_4 = ub_cv_g.get(gu_beat_v_carry); // #2408
                            const Tensor<bfloat16_t, Position::UB> sh_u_4 = ub_cv_g.get(gu_beat_v_carry)[8192]; // #2409
                            const Tensor<float, Position::UB> view_212 =
                                ub_cv_g.get(gu_beat_v_carry).as<float>(); // #2410
                            const Tensor<float, Position::UB> sh_g_f32_4 =
                                ub_cv_g.get(gu_beat_v_carry).as<float>(); // #2411
                            const Tensor<float, Position::UB> view_213 =
                                ub_cv_g.get(gu_beat_v_carry).as<float>()[4096]; // #2412
                            const Tensor<float, Position::UB> sh_u_f32_4 =
                                ub_cv_g.get(gu_beat_v_carry).as<float>()[4096]; // #2413
                            const Tensor<uint16_t, Position::UB> view_214 =
                                ub_h_q.get(h_slot_v_carry_2).as<uint16_t>(); // #2414
                            const Tensor<uint16_t, Position::UB> out_q_u16_4 =
                                ub_h_q.get(h_slot_v_carry_2).as<uint16_t>(); // #2415
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_4.ptr(),
                                sh_u_4.ptr(), sh_g_f32_4.ptr(), sh_u_f32_4.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_4.ptr(), ub_h_s0.ptr(), (int32_t)(local_vm0_w0_2)); // #2416
                            const Tensor<bfloat16_t, Position::UB> slot_119 = ub_cv_u.get(gu_beat_v_carry); // #2417
                            const Tensor<uint8_t, Position::UB> slot_120 = ub_h_q.get(h_slot_v_carry_2); // #2418
                            const Tensor<uint8_t, Position::UB> slot_121 = ub_h_sp.get(h_slot_v_carry_2); // #2419
                            const Tensor<bfloat16_t, Position::UB> sh_g_5 = ub_cv_u.get(gu_beat_v_carry); // #2420
                            const Tensor<bfloat16_t, Position::UB> sh_u_5 = ub_cv_u.get(gu_beat_v_carry)[8192]; // #2421
                            const Tensor<float, Position::UB> view_215 =
                                ub_cv_u.get(gu_beat_v_carry).as<float>(); // #2422
                            const Tensor<float, Position::UB> sh_g_f32_5 =
                                ub_cv_u.get(gu_beat_v_carry).as<float>(); // #2423
                            const Tensor<float, Position::UB> view_216 =
                                ub_cv_u.get(gu_beat_v_carry).as<float>()[4096]; // #2424
                            const Tensor<float, Position::UB> sh_u_f32_5 =
                                ub_cv_u.get(gu_beat_v_carry).as<float>()[4096]; // #2425
                            const Tensor<uint16_t, Position::UB> view_217 =
                                ub_h_q.get(h_slot_v_carry_2).as<uint16_t>(); // #2426
                            const Tensor<uint16_t, Position::UB> out_q_u16_5 =
                                ub_h_q.get(h_slot_v_carry_2).as<uint16_t>(); // #2427
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_5.ptr(),
                                sh_u_5.ptr(), sh_g_f32_5.ptr(), sh_u_f32_5.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_5.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm0_w0_2)); // #2428
                            const Tensor<uint32_t, Position::UB> view_218 = ub_h_s0.as<uint32_t>(); // #2429
                            const Tensor<uint32_t, Position::UB> view_219 = ub_h_s0.as<uint32_t>(); // #2430
                            const Tensor<uint32_t, Position::UB> view_220 = ub_h_s1.as<uint32_t>(); // #2431
                            const Tensor<uint32_t, Position::UB> view_221 = ub_h_s1.as<uint32_t>(); // #2432
                            const Tensor<uint32_t, Position::UB> view_222 =
                                ub_h_sp.get(h_slot_v_carry_2).as<uint32_t>(); // #2433
                            const Tensor<uint32_t, Position::UB> view_223 =
                                ub_h_sp.get(h_slot_v_carry_2).as<uint32_t>(); // #2434
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zip_s4_to_s8(
                                view_219.ptr(), view_221.ptr(), view_223.ptr(), (int32_t)(local_vm0_w0_2)); // #2435
                        }
                        ev_h_ready.set(); // #2437
                        VEC_READY<PIPE_V>(1); // #2438
                        const int32_t gu_b_2 = gu_beat_v_carry + 1; // #2439
                        ev_h_ready.wait(); // #2440
                        if (cmp_84) { // #2457
                            const Tensor<uint8_t, Position::UB> slot_122 = ub_h_q.get(h_slot_v_carry_2); // #2442
                            const Tensor<uint8_t, Position::UB> slot_123 = ub_h_sp.get(h_slot_v_carry_2); // #2443
                            const int32_t add_142 = h_base0_w0_2 + p0_done_carry; // #2444
                            const GMTensor<uint8_t> view_224 =
                                sh_h_ws[((add_142 * 32768) + (sb_sh_row * 256))]; // #2447
                            const Tensor<uint8_t, Position::UB> view_225 = ub_h_q.get(h_slot_v_carry_2); // #2448
                            ub_to_gm_pad(view_224, view_225, 1, local_vm0_w0_2 * 256, 0, 0, 4); // #2449 #2450
                            const GMTensor<uint8_t> view_226 =
                                sh_scale_ws[((add_142 * 1024) + (sb_sh_row * 8))]; // #2453
                            const Tensor<uint8_t, Position::UB> view_227 = ub_h_sp.get(h_slot_v_carry_2); // #2454
                            ub_to_gm_pad(view_226, view_227, 1, local_vm0_w0_2 * 8, 0, 0, 4); // #2455 #2456
                        }
                        ev_h_valid.set(); // #2458
                        const int32_t h_s_1 = h_slot_v_carry_2 + 1; // #2459
                        gu_b_3_state = gu_b_2; // #14860
                        h_s_2_state = h_s_1; // #14861
                    }
                    const int32_t gu_b_3 = (int32_t)(gu_b_3_state); // #14862
                    const int32_t h_s_2 = (int32_t)(h_s_2_state); // #14863
                    const int32_t p0_done_1 = p0_done_carry + 1; // #2463
                    gu_beat_v_1_state = gu_b_3; // #14864
                    h_slot_v_9_state = h_s_2; // #14865
                    p0_done_2_state = p0_done_1; // #14866
                } else {
                    gu_beat_v_1_state = gu_beat_v_carry; // #14867
                    h_slot_v_9_state = h_slot_v_carry_2; // #14868
                    p0_done_2_state = p0_done_carry; // #14869
                }
                const int32_t gu_beat_v_1 = (int32_t)(gu_beat_v_1_state); // #14870
                const int32_t h_slot_v_9 = (int32_t)(h_slot_v_9_state); // #14871
                const int32_t p0_done_2 = (int32_t)(p0_done_2_state); // #14872
                gu_beat_v_2_state = gu_beat_v_1; // #14873
                h_slot_v_10_state = h_slot_v_9; // #14874
                p0_done_3_state = p0_done_2; // #14875
            } else {
                gu_beat_v_2_state = gu_beat_v_carry; // #14876
                h_slot_v_10_state = h_slot_v_carry_2; // #14877
                p0_done_3_state = p0_done_carry; // #14878
            }
            const int32_t gu_beat_v_2 = (int32_t)(gu_beat_v_2_state); // #14879
            const int32_t h_slot_v_10 = (int32_t)(h_slot_v_10_state); // #14880
            const int32_t p0_done_3 = (int32_t)(p0_done_3_state); // #14881
            gu_beat_v_3_state = gu_beat_v_2; // #14882
            h_slot_v_11_state = h_slot_v_10; // #14883
            p0_done_4_state = p0_done_3; // #14884
        } else {
            gu_beat_v_3_state = gu_beat_v_carry; // #14885
            h_slot_v_11_state = h_slot_v_carry_2; // #14886
            p0_done_4_state = p0_done_carry; // #14887
        }
        const int32_t gu_beat_v_3 = (int32_t)(gu_beat_v_3_state); // #14888
        const int32_t h_slot_v_11 = (int32_t)(h_slot_v_11_state); // #14889
        const int32_t p0_done_4 = (int32_t)(p0_done_4_state); // #14890
        gu_beat_v_4_state = gu_beat_v_3; // #14891
        h_slot_v_12_state = h_slot_v_11; // #14892
        p0_done_5_state = p0_done_4; // #14893
    }
    const int32_t gu_beat_v_4 = (int32_t)(gu_beat_v_4_state); // #14895
    const int32_t h_slot_v_12 = (int32_t)(h_slot_v_12_state); // #14896
    const int32_t p0_done_5 = (int32_t)(p0_done_5_state); // #14897
    ALLVEC_READY<PIPE_V>(4); // #2475
    const bool cmp_86 = my_sh_tiles > 0; // #2476
    int32_t gu_beat_v_8_state = 0; // #14898
    int32_t h_slot_v_16_state = 0; // #14899
    int32_t p0_done_10_state = 0; // #14900
    int32_t q_w1_done_5_state = 0; // #14901
    int32_t scat_step_3_state = 0; // #14902
    int32_t w1_sent_7_state = 0; // #14903
    int32_t xf_done_8_state = 0; // #14904
    if (cmp_86) { // #3040
        const bool cmp_87 = odd_sh != 0; // #2477
        int32_t gu_beat_v_7_state = 0; // #14905
        int32_t h_slot_v_15_state = 0; // #14906
        int32_t p0_done_9_state = 0; // #14907
        int32_t q_w1_done_4_state = 0; // #14908
        int32_t scat_step_2_state = 0; // #14909
        int32_t w1_sent_6_state = 0; // #14910
        int32_t xf_done_7_state = 0; // #14911
        if (cmp_87) { // #3037
            int32_t gu_beat_v_6_state = gu_beat_v_4; // #14912
            int32_t h_slot_v_14_state = h_slot_v_12; // #14913
            int32_t p0_done_8_state = p0_done_5; // #14914
            int32_t q_w1_done_3_state = 0; // #14915
            int32_t scat_step_1_state = 0; // #14916
            int32_t w1_sent_5_state = 0; // #14917
            int32_t xf_done_6_state = 0; // #14918
            for (int32_t _pre = 0; _pre < 4; _pre += 1) { // #14995
                const int32_t gu_beat_v_carry_1 = (int32_t)(gu_beat_v_6_state); // #14919
                const int32_t h_slot_v_carry_3 = (int32_t)(h_slot_v_14_state); // #14920
                const int32_t p0_done_carry_1 = (int32_t)(p0_done_8_state); // #14921
                const int32_t q_w1_done_carry = (int32_t)(q_w1_done_3_state); // #14922
                const int32_t w1_sent_carry = (int32_t)(w1_sent_5_state); // #14924
                const int32_t xf_done_carry = (int32_t)(xf_done_6_state); // #14925
                const bool cmp_88 = p0_done_carry_1 < n_sh_h_chunks; // #2478
                int32_t gu_beat_v_5_state = 0; // #14926
                int32_t h_slot_v_13_state = 0; // #14927
                int32_t p0_done_7_state = 0; // #14928
                if (cmp_88) { // #2665
                    const bool cmp_89 = can_pair_w0_6 != 0; // #2479
                    int32_t gu_b_7_state = 0; // #14929
                    int32_t h_s_5_state = 0; // #14930
                    if (cmp_89) { // #2661
                        WAIT_CUBE<PIPE_S>(1); // #2480
                        ev_h_valid.wait(); // #2481
                        const bool cmp_90 = local_vm0_w0_2 > 0; // #2482
                        if (cmp_90) { // #2494
                            const Tensor<bfloat16_t, Position::UB> slot_124 = ub_cv_g.get(gu_beat_v_carry_1); // #2483
                            const Tensor<uint8_t, Position::UB> slot_125 = ub_h_q.get(h_slot_v_carry_3); // #2484
                            const Tensor<bfloat16_t, Position::UB> sh_g_6 = ub_cv_g.get(gu_beat_v_carry_1); // #2485
                            const Tensor<bfloat16_t, Position::UB> sh_u_6 =
                                ub_cv_g.get(gu_beat_v_carry_1)[8192]; // #2486
                            const Tensor<float, Position::UB> view_228 =
                                ub_cv_g.get(gu_beat_v_carry_1).as<float>(); // #2487
                            const Tensor<float, Position::UB> sh_g_f32_6 =
                                ub_cv_g.get(gu_beat_v_carry_1).as<float>(); // #2488
                            const Tensor<float, Position::UB> view_229 =
                                ub_cv_g.get(gu_beat_v_carry_1).as<float>()[4096]; // #2489
                            const Tensor<float, Position::UB> sh_u_f32_6 =
                                ub_cv_g.get(gu_beat_v_carry_1).as<float>()[4096]; // #2490
                            const Tensor<uint16_t, Position::UB> view_230 =
                                ub_h_q.get(h_slot_v_carry_3).as<uint16_t>(); // #2491
                            const Tensor<uint16_t, Position::UB> out_q_u16_6 =
                                ub_h_q.get(h_slot_v_carry_3).as<uint16_t>(); // #2492
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_6.ptr(),
                                sh_u_6.ptr(), sh_g_f32_6.ptr(), sh_u_f32_6.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_6.ptr(), ub_h_s0.ptr(), (int32_t)(local_vm0_w0_2)); // #2493
                        }
                        ev_h_valid.wait(); // #2495
                        const bool cmp_91 = local_vm1_w0_2 > 0; // #2496
                        if (cmp_91) { // #2509
                            const Tensor<bfloat16_t, Position::UB> slot_126 = ub_cv_u.get(gu_beat_v_carry_1); // #2497
                            const Tensor<uint8_t, Position::UB> slot_127 =
                                ub_h_q.get((h_slot_v_carry_3 + 1)); // #2498 #2499
                            const Tensor<bfloat16_t, Position::UB> sh_g_7 = ub_cv_u.get(gu_beat_v_carry_1); // #2500
                            const Tensor<bfloat16_t, Position::UB> sh_u_7 =
                                ub_cv_u.get(gu_beat_v_carry_1)[8192]; // #2501
                            const Tensor<float, Position::UB> view_231 =
                                ub_cv_u.get(gu_beat_v_carry_1).as<float>(); // #2502
                            const Tensor<float, Position::UB> sh_g_f32_7 =
                                ub_cv_u.get(gu_beat_v_carry_1).as<float>(); // #2503
                            const Tensor<float, Position::UB> view_232 =
                                ub_cv_u.get(gu_beat_v_carry_1).as<float>()[4096]; // #2504
                            const Tensor<float, Position::UB> sh_u_f32_7 =
                                ub_cv_u.get(gu_beat_v_carry_1).as<float>()[4096]; // #2505
                            const Tensor<uint16_t, Position::UB> view_233 =
                                ub_h_q.get((h_slot_v_carry_3 + 1)).as<uint16_t>(); // #2506
                            const Tensor<uint16_t, Position::UB> out_q_u16_7 =
                                ub_h_q.get((h_slot_v_carry_3 + 1)).as<uint16_t>(); // #2507
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_7.ptr(),
                                sh_u_7.ptr(), sh_g_f32_7.ptr(), sh_u_f32_7.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_7.ptr(), ub_h_s2.ptr(), (int32_t)(local_vm1_w0_2)); // #2508
                        }
                        VEC_READY<PIPE_V>(1); // #2510
                        const int32_t gu_b_4 = gu_beat_v_carry_1 + 1; // #2511
                        WAIT_CUBE<PIPE_S>(1); // #2512
                        if (cmp_90) { // #2533
                            const Tensor<bfloat16_t, Position::UB> slot_128 = ub_cv_g.get(gu_b_4); // #2514
                            const Tensor<uint8_t, Position::UB> slot_129 = ub_h_q.get(h_slot_v_carry_3); // #2515
                            const Tensor<uint8_t, Position::UB> slot_130 = ub_h_sp.get(h_slot_v_carry_3); // #2516
                            const Tensor<bfloat16_t, Position::UB> sh_g_8 = ub_cv_g.get(gu_b_4); // #2517
                            const Tensor<bfloat16_t, Position::UB> sh_u_8 = ub_cv_g.get(gu_b_4)[8192]; // #2518
                            const Tensor<float, Position::UB> view_234 = ub_cv_g.get(gu_b_4).as<float>(); // #2519
                            const Tensor<float, Position::UB> sh_g_f32_8 = ub_cv_g.get(gu_b_4).as<float>(); // #2520
                            const Tensor<float, Position::UB> view_235 = ub_cv_g.get(gu_b_4).as<float>()[4096]; // #2521
                            const Tensor<float, Position::UB> sh_u_f32_8 =
                                ub_cv_g.get(gu_b_4).as<float>()[4096]; // #2522
                            const Tensor<uint16_t, Position::UB> view_236 =
                                ub_h_q.get(h_slot_v_carry_3).as<uint16_t>(); // #2523
                            const Tensor<uint16_t, Position::UB> out_q_u16_8 =
                                ub_h_q.get(h_slot_v_carry_3).as<uint16_t>(); // #2524
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_8.ptr(),
                                sh_u_8.ptr(), sh_g_f32_8.ptr(), sh_u_f32_8.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_8.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm0_w0_2)); // #2525
                            const Tensor<uint32_t, Position::UB> view_237 = ub_h_s0.as<uint32_t>(); // #2526
                            const Tensor<uint32_t, Position::UB> view_238 = ub_h_s0.as<uint32_t>(); // #2527
                            const Tensor<uint32_t, Position::UB> view_239 = ub_h_s1.as<uint32_t>(); // #2528
                            const Tensor<uint32_t, Position::UB> view_240 = ub_h_s1.as<uint32_t>(); // #2529
                            const Tensor<uint32_t, Position::UB> view_241 =
                                ub_h_sp.get(h_slot_v_carry_3).as<uint32_t>(); // #2530
                            const Tensor<uint32_t, Position::UB> view_242 =
                                ub_h_sp.get(h_slot_v_carry_3).as<uint32_t>(); // #2531
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zip_s4_to_s8(
                                view_238.ptr(), view_240.ptr(), view_242.ptr(), (int32_t)(local_vm0_w0_2)); // #2532
                        }
                        ev_h_ready.set(); // #2534
                        if (cmp_91) { // #2557
                            const Tensor<bfloat16_t, Position::UB> slot_131 = ub_cv_u.get(gu_b_4); // #2536
                            const int32_t add_146 = h_slot_v_carry_3 + 1; // #2537
                            const Tensor<uint8_t, Position::UB> slot_132 = ub_h_q.get(add_146); // #2538
                            const Tensor<uint8_t, Position::UB> slot_133 = ub_h_sp.get(add_146); // #2540
                            const Tensor<bfloat16_t, Position::UB> sh_g_9 = ub_cv_u.get(gu_b_4); // #2541
                            const Tensor<bfloat16_t, Position::UB> sh_u_9 = ub_cv_u.get(gu_b_4)[8192]; // #2542
                            const Tensor<float, Position::UB> view_243 = ub_cv_u.get(gu_b_4).as<float>(); // #2543
                            const Tensor<float, Position::UB> sh_g_f32_9 = ub_cv_u.get(gu_b_4).as<float>(); // #2544
                            const Tensor<float, Position::UB> view_244 = ub_cv_u.get(gu_b_4).as<float>()[4096]; // #2545
                            const Tensor<float, Position::UB> sh_u_f32_9 =
                                ub_cv_u.get(gu_b_4).as<float>()[4096]; // #2546
                            const Tensor<uint16_t, Position::UB> view_245 = ub_h_q.get(add_146).as<uint16_t>(); // #2547
                            const Tensor<uint16_t, Position::UB> out_q_u16_9 =
                                ub_h_q.get(add_146).as<uint16_t>(); // #2548
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_9.ptr(),
                                sh_u_9.ptr(), sh_g_f32_9.ptr(), sh_u_f32_9.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_9.ptr(), ub_h_s3.ptr(), (int32_t)(local_vm1_w0_2)); // #2549
                            const Tensor<uint32_t, Position::UB> view_246 = ub_h_s2.as<uint32_t>(); // #2550
                            const Tensor<uint32_t, Position::UB> view_247 = ub_h_s2.as<uint32_t>(); // #2551
                            const Tensor<uint32_t, Position::UB> view_248 = ub_h_s3.as<uint32_t>(); // #2552
                            const Tensor<uint32_t, Position::UB> view_249 = ub_h_s3.as<uint32_t>(); // #2553
                            const Tensor<uint32_t, Position::UB> view_250 =
                                ub_h_sp.get(add_146).as<uint32_t>(); // #2554
                            const Tensor<uint32_t, Position::UB> view_251 =
                                ub_h_sp.get(add_146).as<uint32_t>(); // #2555
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zip_s4_to_s8(
                                view_247.ptr(), view_249.ptr(), view_251.ptr(), (int32_t)(local_vm1_w0_2)); // #2556
                        }
                        ev_h_ready.set(); // #2558
                        VEC_READY<PIPE_V>(1); // #2559
                        const int32_t gu_b_5 = gu_b_4 + 1; // #2560
                        ev_h_ready.wait(); // #2561
                        if (cmp_90) { // #2578
                            const Tensor<uint8_t, Position::UB> slot_134 = ub_h_q.get(h_slot_v_carry_3); // #2563
                            const Tensor<uint8_t, Position::UB> slot_135 = ub_h_sp.get(h_slot_v_carry_3); // #2564
                            const int32_t add_148 = h_base0_w0_2 + p0_done_carry_1; // #2565
                            const GMTensor<uint8_t> view_252 =
                                sh_h_ws[((add_148 * 32768) + (sb_sh_row * 256))]; // #2568
                            const Tensor<uint8_t, Position::UB> view_253 = ub_h_q.get(h_slot_v_carry_3); // #2569
                            ub_to_gm_pad(view_252, view_253, 1, local_vm0_w0_2 * 256, 0, 0, 4); // #2570 #2571
                            const GMTensor<uint8_t> view_254 =
                                sh_scale_ws[((add_148 * 1024) + (sb_sh_row * 8))]; // #2574
                            const Tensor<uint8_t, Position::UB> view_255 = ub_h_sp.get(h_slot_v_carry_3); // #2575
                            ub_to_gm_pad(view_254, view_255, 1, local_vm0_w0_2 * 8, 0, 0, 4); // #2576 #2577
                        }
                        ev_h_valid.set(); // #2579
                        ev_h_ready.wait(); // #2580
                        if (cmp_91) { // #2599
                            const int32_t add_151 = h_slot_v_carry_3 + 1; // #2582
                            const Tensor<uint8_t, Position::UB> slot_136 = ub_h_q.get(add_151); // #2583
                            const Tensor<uint8_t, Position::UB> slot_137 = ub_h_sp.get(add_151); // #2585
                            const int32_t add_153 = h_base1_w0_2 + p0_done_carry_1; // #2586
                            const GMTensor<uint8_t> view_256 =
                                sh_h_ws[((add_153 * 32768) + (sb_sh_row * 256))]; // #2589
                            const Tensor<uint8_t, Position::UB> view_257 = ub_h_q.get(add_151); // #2590
                            ub_to_gm_pad(view_256, view_257, 1, local_vm1_w0_2 * 256, 0, 0, 4); // #2591 #2592
                            const GMTensor<uint8_t> view_258 =
                                sh_scale_ws[((add_153 * 1024) + (sb_sh_row * 8))]; // #2595
                            const Tensor<uint8_t, Position::UB> view_259 = ub_h_sp.get(add_151); // #2596
                            ub_to_gm_pad(view_258, view_259, 1, local_vm1_w0_2 * 8, 0, 0, 4); // #2597 #2598
                        }
                        ev_h_valid.set(); // #2600
                        const int32_t h_s_3 = h_slot_v_carry_3 + 2; // #2601
                        gu_b_7_state = gu_b_5; // #14931
                        h_s_5_state = h_s_3; // #14932
                    } else {
                        WAIT_CUBE<PIPE_S>(1); // #2602
                        ev_h_valid.wait(); // #2603
                        const bool cmp_96 = local_vm0_w0_2 > 0; // #2604
                        if (cmp_96) { // #2635
                            const Tensor<bfloat16_t, Position::UB> slot_138 = ub_cv_g.get(gu_beat_v_carry_1); // #2605
                            const Tensor<uint8_t, Position::UB> slot_139 = ub_h_q.get(h_slot_v_carry_3); // #2606
                            const Tensor<bfloat16_t, Position::UB> sh_g_10 = ub_cv_g.get(gu_beat_v_carry_1); // #2607
                            const Tensor<bfloat16_t, Position::UB> sh_u_10 =
                                ub_cv_g.get(gu_beat_v_carry_1)[8192]; // #2608
                            const Tensor<float, Position::UB> view_260 =
                                ub_cv_g.get(gu_beat_v_carry_1).as<float>(); // #2609
                            const Tensor<float, Position::UB> sh_g_f32_10 =
                                ub_cv_g.get(gu_beat_v_carry_1).as<float>(); // #2610
                            const Tensor<float, Position::UB> view_261 =
                                ub_cv_g.get(gu_beat_v_carry_1).as<float>()[4096]; // #2611
                            const Tensor<float, Position::UB> sh_u_f32_10 =
                                ub_cv_g.get(gu_beat_v_carry_1).as<float>()[4096]; // #2612
                            const Tensor<uint16_t, Position::UB> view_262 =
                                ub_h_q.get(h_slot_v_carry_3).as<uint16_t>(); // #2613
                            const Tensor<uint16_t, Position::UB> out_q_u16_10 =
                                ub_h_q.get(h_slot_v_carry_3).as<uint16_t>(); // #2614
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_10.ptr(),
                                sh_u_10.ptr(), sh_g_f32_10.ptr(), sh_u_f32_10.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_10.ptr(), ub_h_s0.ptr(), (int32_t)(local_vm0_w0_2)); // #2615
                            const Tensor<bfloat16_t, Position::UB> slot_140 = ub_cv_u.get(gu_beat_v_carry_1); // #2616
                            const Tensor<uint8_t, Position::UB> slot_141 = ub_h_q.get(h_slot_v_carry_3); // #2617
                            const Tensor<uint8_t, Position::UB> slot_142 = ub_h_sp.get(h_slot_v_carry_3); // #2618
                            const Tensor<bfloat16_t, Position::UB> sh_g_11 = ub_cv_u.get(gu_beat_v_carry_1); // #2619
                            const Tensor<bfloat16_t, Position::UB> sh_u_11 =
                                ub_cv_u.get(gu_beat_v_carry_1)[8192]; // #2620
                            const Tensor<float, Position::UB> view_263 =
                                ub_cv_u.get(gu_beat_v_carry_1).as<float>(); // #2621
                            const Tensor<float, Position::UB> sh_g_f32_11 =
                                ub_cv_u.get(gu_beat_v_carry_1).as<float>(); // #2622
                            const Tensor<float, Position::UB> view_264 =
                                ub_cv_u.get(gu_beat_v_carry_1).as<float>()[4096]; // #2623
                            const Tensor<float, Position::UB> sh_u_f32_11 =
                                ub_cv_u.get(gu_beat_v_carry_1).as<float>()[4096]; // #2624
                            const Tensor<uint16_t, Position::UB> view_265 =
                                ub_h_q.get(h_slot_v_carry_3).as<uint16_t>(); // #2625
                            const Tensor<uint16_t, Position::UB> out_q_u16_11 =
                                ub_h_q.get(h_slot_v_carry_3).as<uint16_t>(); // #2626
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_11.ptr(),
                                sh_u_11.ptr(), sh_g_f32_11.ptr(), sh_u_f32_11.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_11.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm0_w0_2)); // #2627
                            const Tensor<uint32_t, Position::UB> view_266 = ub_h_s0.as<uint32_t>(); // #2628
                            const Tensor<uint32_t, Position::UB> view_267 = ub_h_s0.as<uint32_t>(); // #2629
                            const Tensor<uint32_t, Position::UB> view_268 = ub_h_s1.as<uint32_t>(); // #2630
                            const Tensor<uint32_t, Position::UB> view_269 = ub_h_s1.as<uint32_t>(); // #2631
                            const Tensor<uint32_t, Position::UB> view_270 =
                                ub_h_sp.get(h_slot_v_carry_3).as<uint32_t>(); // #2632
                            const Tensor<uint32_t, Position::UB> view_271 =
                                ub_h_sp.get(h_slot_v_carry_3).as<uint32_t>(); // #2633
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zip_s4_to_s8(
                                view_267.ptr(), view_269.ptr(), view_271.ptr(), (int32_t)(local_vm0_w0_2)); // #2634
                        }
                        ev_h_ready.set(); // #2636
                        VEC_READY<PIPE_V>(1); // #2637
                        const int32_t gu_b_6 = gu_beat_v_carry_1 + 1; // #2638
                        ev_h_ready.wait(); // #2639
                        if (cmp_96) { // #2656
                            const Tensor<uint8_t, Position::UB> slot_143 = ub_h_q.get(h_slot_v_carry_3); // #2641
                            const Tensor<uint8_t, Position::UB> slot_144 = ub_h_sp.get(h_slot_v_carry_3); // #2642
                            const int32_t add_156 = h_base0_w0_2 + p0_done_carry_1; // #2643
                            const GMTensor<uint8_t> view_272 =
                                sh_h_ws[((add_156 * 32768) + (sb_sh_row * 256))]; // #2646
                            const Tensor<uint8_t, Position::UB> view_273 = ub_h_q.get(h_slot_v_carry_3); // #2647
                            ub_to_gm_pad(view_272, view_273, 1, local_vm0_w0_2 * 256, 0, 0, 4); // #2648 #2649
                            const GMTensor<uint8_t> view_274 =
                                sh_scale_ws[((add_156 * 1024) + (sb_sh_row * 8))]; // #2652
                            const Tensor<uint8_t, Position::UB> view_275 = ub_h_sp.get(h_slot_v_carry_3); // #2653
                            ub_to_gm_pad(view_274, view_275, 1, local_vm0_w0_2 * 8, 0, 0, 4); // #2654 #2655
                        }
                        ev_h_valid.set(); // #2657
                        const int32_t h_s_4 = h_slot_v_carry_3 + 1; // #2658
                        gu_b_7_state = gu_b_6; // #14933
                        h_s_5_state = h_s_4; // #14934
                    }
                    const int32_t gu_b_7 = (int32_t)(gu_b_7_state); // #14935
                    const int32_t h_s_5 = (int32_t)(h_s_5_state); // #14936
                    const int32_t p0_done_6 = p0_done_carry_1 + 1; // #2662
                    gu_beat_v_5_state = gu_b_7; // #14937
                    h_slot_v_13_state = h_s_5; // #14938
                    p0_done_7_state = p0_done_6; // #14939
                } else {
                    gu_beat_v_5_state = gu_beat_v_carry_1; // #14940
                    h_slot_v_13_state = h_slot_v_carry_3; // #14941
                    p0_done_7_state = p0_done_carry_1; // #14942
                }
                const int32_t gu_beat_v_5 = (int32_t)(gu_beat_v_5_state); // #14943
                const int32_t h_slot_v_13 = (int32_t)(h_slot_v_13_state); // #14944
                const int32_t p0_done_7 = (int32_t)(p0_done_7_state); // #14945
                const bool cmp_98 = n_sh_waves > 1; // #2666
                int32_t q_w1_done_2_state = 0; // #14946
                int32_t w1_sent_4_state = 0; // #14947
                int32_t xf_done_5_state = 0; // #14948
                if (cmp_98) { // #3032
                    const bool cmp_99 = q_w1_done_carry < nb_tot1_4; // #2667
                    int32_t q_w1_done_1_state = 0; // #14949
                    int32_t xf_done_4_state = 0; // #14950
                    if (cmp_99) { // #3019
                        int32_t q_done_1_state = 0; // #14951
                        int32_t xf_done_3_state = 0; // #14952
                        if (cmp_99) { // #3016
                            const int32_t n_step = Min(12, nb_tot1_4 - q_w1_done_carry); // #2669 #2670
                            for (int32_t bi_step = 0; bi_step < n_step; bi_step += 1) { // #14953
                                const int32_t bi = q_w1_done_carry + bi_step; // #2671
                                if (bi < nb_a1_4) { // #2672 #2874
                                    const int32_t r_off = bi * 4; // #2673
                                    const int32_t rn_1 = Min(4, local_a1_4 - r_off); // #2674 #2675
                                    const int32_t add_159 = r_lo_a1_4 + r_off; // #2676
                                    ev_s0_valid.wait(); // #2677
                                    const Tensor<bfloat16_t, Position::UB> slot_145 = ub_work.slot[1]; // #2678
                                    const Tensor<bfloat16_t, Position::UB> view_276 = ub_work.slot[1]; // #2679
                                    const GMTensor<bfloat16_t> view_277 = x_shared[(add_159 * 3072)]; // #2682
                                    const int32_t mul_72 = rn_1 * 3072; // #2683
                                    gm_to_ub_pad(view_276, view_277, 1, mul_72 * 2, 0, 0, false, 0, 4); // #16460 #2684
                                    ev_s0_ready.set(); // #2685
                                    ev_s0_ready.wait(); // #2686
                                    ev_hs_valid.wait(); // #2687
                                    const Tensor<bfloat16_t, Position::UB> slot_146 = ub_work.slot[1]; // #2688
                                    const Tensor<bfloat16_t, Position::UB> slot_147 = ub_work.slot[0]; // #2689
                                    const Tensor<bfloat16_t, Position::UB> view_278 = ub_work.slot[0][3072]; // #2690
                                    const Tensor<uint16_t, Position::UB> view_279 =
                                        ub_work.slot[0].as<uint16_t>()[3072]; // #2691
                                    const Tensor<uint16_t, Position::UB> view_280 =
                                        ub_work.slot[0].as<uint16_t>()[3072]; // #2692
                                    const Tensor<bfloat16_t, Position::UB> slot_148 = ub_work.slot[0]; // #2693
                                    const Tensor<bfloat16_t, Position::UB> view_281 = ub_work.slot[0][9216]; // #2694
                                    const Tensor<uint8_t, Position::UB> view_282 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #2695
                                    const Tensor<uint8_t, Position::UB> view_283 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #2696
                                    const Tensor<uint8_t, Position::UB> view_284 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #2697
                                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mxfp8_256_1(
                                        slot_146.ptr(), view_280.ptr(), view_284.ptr(),
                                        (int32_t)(rn_1 * 12)); // #2698 #2799
                                    ev_s0_valid.set(); // #2800
                                    ev_hs_ready.set(); // #2801
                                    ev_hs_ready.wait(); // #2802
                                    const GMTensor<uint8_t> view_285 = x_shared_e4m3[(add_159 * 3072)]; // #2805
                                    const Tensor<bfloat16_t, Position::UB> slot_149 = ub_work.slot[0]; // #2806
                                    const Tensor<bfloat16_t, Position::UB> view_286 = ub_work.slot[0][3072]; // #2807
                                    const Tensor<uint8_t, Position::UB> view_287 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #2808
                                    const Tensor<uint8_t, Position::UB> view_288 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #2809
                                    ub_to_gm_pad(view_285, view_288, 1, mul_72, 0, 0); // #2811
                                    const GMTensor<uint8_t> view_289 = x_shared_scale[(add_159 * 96)]; // #2814
                                    const Tensor<bfloat16_t, Position::UB> slot_150 = ub_work.slot[0]; // #2815
                                    const Tensor<bfloat16_t, Position::UB> view_290 = ub_work.slot[0][9216]; // #2816
                                    const Tensor<uint8_t, Position::UB> view_291 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #2817
                                    const Tensor<uint8_t, Position::UB> view_292 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #2818
                                    const Tensor<uint8_t, Position::UB> view_293 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #2819
                                    ub_to_gm_pad(view_289, view_293, 1, rn_1 * 96, 0, 0); // #2820 #2821
                                    ev_hs_valid.set(); // #2822
                                } else {
                                    const int32_t r_off_1 = (bi - nb_a1_4) * 4; // #2823 #2824
                                    const int32_t rn_2 = Min(4, local_b1_5 - r_off_1); // #2825 #2826
                                    const int32_t add_163 = r_lo_b1_5 + r_off_1; // #2827
                                    ev_s0_valid.wait(); // #2828
                                    const Tensor<bfloat16_t, Position::UB> slot_151 = ub_work.slot[1]; // #2829
                                    const Tensor<bfloat16_t, Position::UB> view_294 = ub_work.slot[1]; // #2830
                                    const GMTensor<bfloat16_t> view_295 = x_shared[(add_163 * 3072)]; // #2833
                                    const int32_t mul_76 = rn_2 * 3072; // #2834
                                    gm_to_ub_pad(view_294, view_295, 1, mul_76 * 2, 0, 0, false, 0, 4); // #16461 #2835
                                    ev_s0_ready.set(); // #2836
                                    ev_s0_ready.wait(); // #2837
                                    ev_hs_valid.wait(); // #2838
                                    const Tensor<bfloat16_t, Position::UB> slot_152 = ub_work.slot[1]; // #2839
                                    const Tensor<bfloat16_t, Position::UB> slot_153 = ub_work.slot[0]; // #2840
                                    const Tensor<bfloat16_t, Position::UB> view_296 = ub_work.slot[0][3072]; // #2841
                                    const Tensor<uint16_t, Position::UB> view_297 =
                                        ub_work.slot[0].as<uint16_t>()[3072]; // #2842
                                    const Tensor<uint16_t, Position::UB> view_298 =
                                        ub_work.slot[0].as<uint16_t>()[3072]; // #2843
                                    const Tensor<bfloat16_t, Position::UB> slot_154 = ub_work.slot[0]; // #2844
                                    const Tensor<bfloat16_t, Position::UB> view_299 = ub_work.slot[0][9216]; // #2845
                                    const Tensor<uint8_t, Position::UB> view_300 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #2846
                                    const Tensor<uint8_t, Position::UB> view_301 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #2847
                                    const Tensor<uint8_t, Position::UB> view_302 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #2848
                                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mxfp8_256_1(
                                        slot_152.ptr(), view_298.ptr(), view_302.ptr(),
                                        (int32_t)(rn_2 * 12)); // #2849 #2850
                                    ev_s0_valid.set(); // #2851
                                    ev_hs_ready.set(); // #2852
                                    ev_hs_ready.wait(); // #2853
                                    const GMTensor<uint8_t> view_303 = x_shared_e4m3[(add_163 * 3072)]; // #2856
                                    const Tensor<bfloat16_t, Position::UB> slot_155 = ub_work.slot[0]; // #2857
                                    const Tensor<bfloat16_t, Position::UB> view_304 = ub_work.slot[0][3072]; // #2858
                                    const Tensor<uint8_t, Position::UB> view_305 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #2859
                                    const Tensor<uint8_t, Position::UB> view_306 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #2860
                                    ub_to_gm_pad(view_303, view_306, 1, mul_76, 0, 0); // #2862
                                    const GMTensor<uint8_t> view_307 = x_shared_scale[(add_163 * 96)]; // #2865
                                    const Tensor<bfloat16_t, Position::UB> slot_156 = ub_work.slot[0]; // #2866
                                    const Tensor<bfloat16_t, Position::UB> view_308 = ub_work.slot[0][9216]; // #2867
                                    const Tensor<uint8_t, Position::UB> view_309 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #2868
                                    const Tensor<uint8_t, Position::UB> view_310 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #2869
                                    const Tensor<uint8_t, Position::UB> view_311 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #2870
                                    ub_to_gm_pad(view_307, view_311, 1, rn_2 * 96, 0, 0); // #2871 #2872
                                    ev_hs_valid.set(); // #2873
                                }
                            }
                            q_done_1_state = q_w1_done_carry + n_step; // #2877 #14954
                            xf_done_3_state = xf_done_carry; // #14955
                        } else {
                            const bool cmp_102 = xf_done_carry < n_xf_b; // #2878
                            int32_t xf_done_2_state = 0; // #14956
                            if (cmp_102) { // #3013
                                const int32_t n_xstep = Min(0, n_xf_b - xf_done_carry); // #2879 #2880
                                for (int32_t xi_step = 0; xi_step < n_xstep; xi_step += 1) { // #14957
                                    const int32_t xi = xf_done_carry + xi_step; // #2881
                                    const int32_t r0_1 = xf_r_lo + (xi * 32); // #2882 #2883
                                    const int32_t rn_3 = Min(32, xf_r_hi - r0_1); // #2884 #2885
                                    ev_s0_valid.wait(); // #2886
                                    const Tensor<bfloat16_t, Position::UB> slot_157 = ub_work.slot[1]; // #2887
                                    const Tensor<bfloat16_t, Position::UB> view_312 = ub_work.slot[1]; // #2888
                                    const GMTensor<bfloat16_t> view_313 = x_flat[(r0_1 * 256)]; // #2891
                                    gm_to_ub_pad(view_312, view_313, 1, (rn_3 * 256) * 2, 0, 0, false, 0,
                                        4); // #2892 #16462 #2893
                                    ev_s0_ready.set(); // #2894
                                    ev_s0_ready.wait(); // #2895
                                    ev_hs_valid.wait(); // #2896
                                    const Tensor<bfloat16_t, Position::UB> slot_158 = ub_work.slot[1]; // #2897
                                    const Tensor<bfloat16_t, Position::UB> view_314 = ub_work.slot[1]; // #2898
                                    const Tensor<bfloat16_t, Position::UB> slot_159 = ub_work.slot[0]; // #2899
                                    const Tensor<bfloat16_t, Position::UB> view_315 = ub_work.slot[0][3072]; // #2900
                                    const Tensor<uint8_t, Position::UB> view_316 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #2901
                                    const Tensor<uint8_t, Position::UB> view_317 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #2902
                                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mx4_160(
                                        view_314.ptr(), view_317.ptr(), (int32_t)(rn_3)); // #2994
                                    ev_s0_valid.set(); // #2995
                                    ev_hs_ready.set(); // #2996
                                    ev_hs_ready.wait(); // #2997
                                    const GMTensor<uint8_t> view_318 = x_flat_mx4[(r0_1 * 160)]; // #3000
                                    const Tensor<bfloat16_t, Position::UB> slot_160 = ub_work.slot[0]; // #3001
                                    const Tensor<bfloat16_t, Position::UB> view_319 = ub_work.slot[0][3072]; // #3002
                                    const Tensor<uint8_t, Position::UB> view_320 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #3003
                                    const Tensor<uint8_t, Position::UB> view_321 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #3004
                                    ub_to_gm_pad(view_318, view_321, 1, rn_3 * 160, 0, 0); // #3005 #3006
                                    ev_hs_valid.set(); // #3007
                                }
                                xf_done_2_state = xf_done_carry + n_xstep; // #3010 #14958
                            } else {
                                xf_done_2_state = xf_done_carry; // #14959
                            }
                            const int32_t xf_done_2 = (int32_t)(xf_done_2_state); // #14960
                            q_done_1_state = q_w1_done_carry; // #14961
                            xf_done_3_state = xf_done_2; // #14962
                        }
                        const int32_t q_done_1 = (int32_t)(q_done_1_state); // #14963
                        const int32_t xf_done_3 = (int32_t)(xf_done_3_state); // #14964
                        q_w1_done_1_state = q_done_1; // #14965
                        xf_done_4_state = xf_done_3; // #14966
                    } else {
                        q_w1_done_1_state = q_w1_done_carry; // #14967
                        xf_done_4_state = xf_done_carry; // #14968
                    }
                    const int32_t q_w1_done_1 = (int32_t)(q_w1_done_1_state); // #14969
                    const int32_t xf_done_4 = (int32_t)(xf_done_4_state); // #14970
                    const bool cmp_103 = w1_sent_carry == 0; // #3020
                    int32_t w1_sent_3_state = 0; // #14971
                    if (cmp_103) { // #3029
                        const bool cmp_104 = q_w1_done_1 >= nb_tot1_4; // #3021
                        int32_t w1_sent_2_state = 0; // #14972
                        if (cmp_104) { // #3026
                            VEC_READY<PIPE_MTE3>(8); // #3022
                            w1_sent_2_state = 1; // #14973
                        } else {
                            w1_sent_2_state = w1_sent_carry; // #14974
                        }
                        w1_sent_3_state = (int32_t)(w1_sent_2_state); // #14975 #14976
                    } else {
                        w1_sent_3_state = w1_sent_carry; // #14977
                    }
                    const int32_t w1_sent_3 = (int32_t)(w1_sent_3_state); // #14978
                    q_w1_done_2_state = q_w1_done_1; // #14979
                    w1_sent_4_state = w1_sent_3; // #14980
                    xf_done_5_state = xf_done_4; // #14981
                } else {
                    q_w1_done_2_state = q_w1_done_carry; // #14982
                    w1_sent_4_state = w1_sent_carry; // #14983
                    xf_done_5_state = xf_done_carry; // #14984
                }
                const int32_t q_w1_done_2 = (int32_t)(q_w1_done_2_state); // #14985
                const int32_t w1_sent_4 = (int32_t)(w1_sent_4_state); // #14986
                const int32_t xf_done_5 = (int32_t)(xf_done_5_state); // #14987
                gu_beat_v_6_state = gu_beat_v_5; // #14988
                h_slot_v_14_state = h_slot_v_13; // #14989
                p0_done_8_state = p0_done_7; // #14990
                q_w1_done_3_state = q_w1_done_2; // #14991
                scat_step_1_state = 0; // #14992
                w1_sent_5_state = w1_sent_4; // #14993
                xf_done_6_state = xf_done_5; // #14994
            }
            const int32_t gu_beat_v_6 = (int32_t)(gu_beat_v_6_state); // #14996
            const int32_t h_slot_v_14 = (int32_t)(h_slot_v_14_state); // #14997
            const int32_t p0_done_8 = (int32_t)(p0_done_8_state); // #14998
            const int32_t q_w1_done_3 = (int32_t)(q_w1_done_3_state); // #14999
            const int32_t w1_sent_5 = (int32_t)(w1_sent_5_state); // #15001
            const int32_t xf_done_6 = (int32_t)(xf_done_6_state); // #15002
            gu_beat_v_7_state = gu_beat_v_6; // #15003
            h_slot_v_15_state = h_slot_v_14; // #15004
            p0_done_9_state = p0_done_8; // #15005
            q_w1_done_4_state = q_w1_done_3; // #15006
            scat_step_2_state = 0; // #15007
            w1_sent_6_state = w1_sent_5; // #15008
            xf_done_7_state = xf_done_6; // #15009
        } else {
            gu_beat_v_7_state = gu_beat_v_4; // #15010
            h_slot_v_15_state = h_slot_v_12; // #15011
            p0_done_9_state = p0_done_5; // #15012
            q_w1_done_4_state = 0; // #15013
            scat_step_2_state = 0; // #15014
            w1_sent_6_state = 0; // #15015
            xf_done_7_state = 0; // #15016
        }
        const int32_t gu_beat_v_7 = (int32_t)(gu_beat_v_7_state); // #15017
        const int32_t h_slot_v_15 = (int32_t)(h_slot_v_15_state); // #15018
        const int32_t p0_done_9 = (int32_t)(p0_done_9_state); // #15019
        const int32_t q_w1_done_4 = (int32_t)(q_w1_done_4_state); // #15020
        const int32_t w1_sent_6 = (int32_t)(w1_sent_6_state); // #15022
        const int32_t xf_done_7 = (int32_t)(xf_done_7_state); // #15023
        gu_beat_v_8_state = gu_beat_v_7; // #15024
        h_slot_v_16_state = h_slot_v_15; // #15025
        p0_done_10_state = p0_done_9; // #15026
        q_w1_done_5_state = q_w1_done_4; // #15027
        scat_step_3_state = 0; // #15028
        w1_sent_7_state = w1_sent_6; // #15029
        xf_done_8_state = xf_done_7; // #15030
    } else {
        gu_beat_v_8_state = gu_beat_v_4; // #15031
        h_slot_v_16_state = h_slot_v_12; // #15032
        p0_done_10_state = p0_done_5; // #15033
        q_w1_done_5_state = 0; // #15034
        scat_step_3_state = 0; // #15035
        w1_sent_7_state = 0; // #15036
        xf_done_8_state = 0; // #15037
    }
    const int32_t gu_beat_v_8 = (int32_t)(gu_beat_v_8_state); // #15038
    const int32_t h_slot_v_16 = (int32_t)(h_slot_v_16_state); // #15039
    const int32_t p0_done_10 = (int32_t)(p0_done_10_state); // #15040
    const int32_t q_w1_done_5 = (int32_t)(q_w1_done_5_state); // #15041
    const int32_t w1_sent_7 = (int32_t)(w1_sent_7_state); // #15043
    const int32_t xf_done_8 = (int32_t)(xf_done_8_state); // #15044
    ALLVEC_WAIT<PIPE_S>(4); // #3041
    ev_r_s2v.set(); // #3042
    ev_r_s2v.wait(); // #3043
    simt::launch<local_moe_ffn_mixed_w4a4_w8a8_detail::simt_mx_route_scan1>(64, local_hist.ptr(), core_base.ptr(),
        expert_counts.ptr(), (int32_t)(vid), (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
        (int32_t)(VH)); // #3076
    ALLVEC_READY<PIPE_V>(5); // #3077
    ALLVEC_WAIT<PIPE_S>(5); // #3078
    const bool cmp_105 = my_sh_tiles > 0; // #3079
    int32_t gu_beat_v_10_state = 0; // #15045
    int32_t h_slot_v_18_state = 0; // #15046
    int32_t p0_done_13_state = 0; // #15047
    if (cmp_105) { // #3270
        const bool cmp_106 = p0_done_10 < n_sh_h_chunks; // #3080
        int32_t gu_beat_v_9_state = 0; // #15048
        int32_t h_slot_v_17_state = 0; // #15049
        int32_t p0_done_12_state = 0; // #15050
        if (cmp_106) { // #3267
            const bool cmp_107 = can_pair_w0_6 != 0; // #3081
            int32_t gu_b_11_state = 0; // #15051
            int32_t h_s_8_state = 0; // #15052
            if (cmp_107) { // #3263
                WAIT_CUBE<PIPE_S>(1); // #3082
                ev_h_valid.wait(); // #3083
                const bool cmp_108 = local_vm0_w0_2 > 0; // #3084
                if (cmp_108) { // #3096
                    const Tensor<bfloat16_t, Position::UB> slot_161 = ub_cv_g.get(gu_beat_v_8); // #3085
                    const Tensor<uint8_t, Position::UB> slot_162 = ub_h_q.get(h_slot_v_16); // #3086
                    const Tensor<bfloat16_t, Position::UB> sh_g_12 = ub_cv_g.get(gu_beat_v_8); // #3087
                    const Tensor<bfloat16_t, Position::UB> sh_u_12 = ub_cv_g.get(gu_beat_v_8)[8192]; // #3088
                    const Tensor<float, Position::UB> view_322 = ub_cv_g.get(gu_beat_v_8).as<float>(); // #3089
                    const Tensor<float, Position::UB> sh_g_f32_12 = ub_cv_g.get(gu_beat_v_8).as<float>(); // #3090
                    const Tensor<float, Position::UB> view_323 = ub_cv_g.get(gu_beat_v_8).as<float>()[4096]; // #3091
                    const Tensor<float, Position::UB> sh_u_f32_12 = ub_cv_g.get(gu_beat_v_8).as<float>()[4096]; // #3092
                    const Tensor<uint16_t, Position::UB> view_324 = ub_h_q.get(h_slot_v_16).as<uint16_t>(); // #3093
                    const Tensor<uint16_t, Position::UB> out_q_u16_12 = ub_h_q.get(h_slot_v_16).as<uint16_t>(); // #3094
                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_12.ptr(), sh_u_12.ptr(),
                        sh_g_f32_12.ptr(), sh_u_f32_12.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_12.ptr(),
                        ub_h_s0.ptr(), (int32_t)(local_vm0_w0_2)); // #3095
                }
                ev_h_valid.wait(); // #3097
                const bool cmp_109 = local_vm1_w0_2 > 0; // #3098
                if (cmp_109) { // #3111
                    const Tensor<bfloat16_t, Position::UB> slot_163 = ub_cv_u.get(gu_beat_v_8); // #3099
                    const Tensor<uint8_t, Position::UB> slot_164 = ub_h_q.get((h_slot_v_16 + 1)); // #3100 #3101
                    const Tensor<bfloat16_t, Position::UB> sh_g_13 = ub_cv_u.get(gu_beat_v_8); // #3102
                    const Tensor<bfloat16_t, Position::UB> sh_u_13 = ub_cv_u.get(gu_beat_v_8)[8192]; // #3103
                    const Tensor<float, Position::UB> view_325 = ub_cv_u.get(gu_beat_v_8).as<float>(); // #3104
                    const Tensor<float, Position::UB> sh_g_f32_13 = ub_cv_u.get(gu_beat_v_8).as<float>(); // #3105
                    const Tensor<float, Position::UB> view_326 = ub_cv_u.get(gu_beat_v_8).as<float>()[4096]; // #3106
                    const Tensor<float, Position::UB> sh_u_f32_13 = ub_cv_u.get(gu_beat_v_8).as<float>()[4096]; // #3107
                    const Tensor<uint16_t, Position::UB> view_327 =
                        ub_h_q.get((h_slot_v_16 + 1)).as<uint16_t>(); // #3108
                    const Tensor<uint16_t, Position::UB> out_q_u16_13 =
                        ub_h_q.get((h_slot_v_16 + 1)).as<uint16_t>(); // #3109
                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_13.ptr(), sh_u_13.ptr(),
                        sh_g_f32_13.ptr(), sh_u_f32_13.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_13.ptr(),
                        ub_h_s2.ptr(), (int32_t)(local_vm1_w0_2)); // #3110
                }
                VEC_READY<PIPE_V>(1); // #3112
                const int32_t gu_b_8 = gu_beat_v_8 + 1; // #3113
                WAIT_CUBE<PIPE_S>(1); // #3114
                if (cmp_108) { // #3135
                    const Tensor<bfloat16_t, Position::UB> slot_165 = ub_cv_g.get(gu_b_8); // #3116
                    const Tensor<uint8_t, Position::UB> slot_166 = ub_h_q.get(h_slot_v_16); // #3117
                    const Tensor<uint8_t, Position::UB> slot_167 = ub_h_sp.get(h_slot_v_16); // #3118
                    const Tensor<bfloat16_t, Position::UB> sh_g_14 = ub_cv_g.get(gu_b_8); // #3119
                    const Tensor<bfloat16_t, Position::UB> sh_u_14 = ub_cv_g.get(gu_b_8)[8192]; // #3120
                    const Tensor<float, Position::UB> view_328 = ub_cv_g.get(gu_b_8).as<float>(); // #3121
                    const Tensor<float, Position::UB> sh_g_f32_14 = ub_cv_g.get(gu_b_8).as<float>(); // #3122
                    const Tensor<float, Position::UB> view_329 = ub_cv_g.get(gu_b_8).as<float>()[4096]; // #3123
                    const Tensor<float, Position::UB> sh_u_f32_14 = ub_cv_g.get(gu_b_8).as<float>()[4096]; // #3124
                    const Tensor<uint16_t, Position::UB> view_330 = ub_h_q.get(h_slot_v_16).as<uint16_t>(); // #3125
                    const Tensor<uint16_t, Position::UB> out_q_u16_14 = ub_h_q.get(h_slot_v_16).as<uint16_t>(); // #3126
                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_14.ptr(),
                        sh_u_14.ptr(), sh_g_f32_14.ptr(), sh_u_f32_14.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                        out_q_u16_14.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm0_w0_2)); // #3127
                    const Tensor<uint32_t, Position::UB> view_331 = ub_h_s0.as<uint32_t>(); // #3128
                    const Tensor<uint32_t, Position::UB> view_332 = ub_h_s0.as<uint32_t>(); // #3129
                    const Tensor<uint32_t, Position::UB> view_333 = ub_h_s1.as<uint32_t>(); // #3130
                    const Tensor<uint32_t, Position::UB> view_334 = ub_h_s1.as<uint32_t>(); // #3131
                    const Tensor<uint32_t, Position::UB> view_335 = ub_h_sp.get(h_slot_v_16).as<uint32_t>(); // #3132
                    const Tensor<uint32_t, Position::UB> view_336 = ub_h_sp.get(h_slot_v_16).as<uint32_t>(); // #3133
                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zip_s4_to_s8(
                        view_332.ptr(), view_334.ptr(), view_336.ptr(), (int32_t)(local_vm0_w0_2)); // #3134
                }
                ev_h_ready.set(); // #3136
                if (cmp_109) { // #3159
                    const Tensor<bfloat16_t, Position::UB> slot_168 = ub_cv_u.get(gu_b_8); // #3138
                    const int32_t add_170 = h_slot_v_16 + 1; // #3139
                    const Tensor<uint8_t, Position::UB> slot_169 = ub_h_q.get(add_170); // #3140
                    const Tensor<uint8_t, Position::UB> slot_170 = ub_h_sp.get(add_170); // #3142
                    const Tensor<bfloat16_t, Position::UB> sh_g_15 = ub_cv_u.get(gu_b_8); // #3143
                    const Tensor<bfloat16_t, Position::UB> sh_u_15 = ub_cv_u.get(gu_b_8)[8192]; // #3144
                    const Tensor<float, Position::UB> view_337 = ub_cv_u.get(gu_b_8).as<float>(); // #3145
                    const Tensor<float, Position::UB> sh_g_f32_15 = ub_cv_u.get(gu_b_8).as<float>(); // #3146
                    const Tensor<float, Position::UB> view_338 = ub_cv_u.get(gu_b_8).as<float>()[4096]; // #3147
                    const Tensor<float, Position::UB> sh_u_f32_15 = ub_cv_u.get(gu_b_8).as<float>()[4096]; // #3148
                    const Tensor<uint16_t, Position::UB> view_339 = ub_h_q.get(add_170).as<uint16_t>(); // #3149
                    const Tensor<uint16_t, Position::UB> out_q_u16_15 = ub_h_q.get(add_170).as<uint16_t>(); // #3150
                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_15.ptr(),
                        sh_u_15.ptr(), sh_g_f32_15.ptr(), sh_u_f32_15.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                        out_q_u16_15.ptr(), ub_h_s3.ptr(), (int32_t)(local_vm1_w0_2)); // #3151
                    const Tensor<uint32_t, Position::UB> view_340 = ub_h_s2.as<uint32_t>(); // #3152
                    const Tensor<uint32_t, Position::UB> view_341 = ub_h_s2.as<uint32_t>(); // #3153
                    const Tensor<uint32_t, Position::UB> view_342 = ub_h_s3.as<uint32_t>(); // #3154
                    const Tensor<uint32_t, Position::UB> view_343 = ub_h_s3.as<uint32_t>(); // #3155
                    const Tensor<uint32_t, Position::UB> view_344 = ub_h_sp.get(add_170).as<uint32_t>(); // #3156
                    const Tensor<uint32_t, Position::UB> view_345 = ub_h_sp.get(add_170).as<uint32_t>(); // #3157
                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zip_s4_to_s8(
                        view_341.ptr(), view_343.ptr(), view_345.ptr(), (int32_t)(local_vm1_w0_2)); // #3158
                }
                ev_h_ready.set(); // #3160
                VEC_READY<PIPE_V>(1); // #3161
                const int32_t gu_b_9 = gu_b_8 + 1; // #3162
                ev_h_ready.wait(); // #3163
                if (cmp_108) { // #3180
                    const Tensor<uint8_t, Position::UB> slot_171 = ub_h_q.get(h_slot_v_16); // #3165
                    const Tensor<uint8_t, Position::UB> slot_172 = ub_h_sp.get(h_slot_v_16); // #3166
                    const int32_t add_172 = h_base0_w0_2 + p0_done_10; // #3167
                    const GMTensor<uint8_t> view_346 = sh_h_ws[((add_172 * 32768) + (sb_sh_row * 256))]; // #3170
                    const Tensor<uint8_t, Position::UB> view_347 = ub_h_q.get(h_slot_v_16); // #3171
                    ub_to_gm_pad(view_346, view_347, 1, local_vm0_w0_2 * 256, 0, 0, 4); // #3172 #3173
                    const GMTensor<uint8_t> view_348 = sh_scale_ws[((add_172 * 1024) + (sb_sh_row * 8))]; // #3176
                    const Tensor<uint8_t, Position::UB> view_349 = ub_h_sp.get(h_slot_v_16); // #3177
                    ub_to_gm_pad(view_348, view_349, 1, local_vm0_w0_2 * 8, 0, 0, 4); // #3178 #3179
                }
                ev_h_valid.set(); // #3181
                ev_h_ready.wait(); // #3182
                if (cmp_109) { // #3201
                    const int32_t add_175 = h_slot_v_16 + 1; // #3184
                    const Tensor<uint8_t, Position::UB> slot_173 = ub_h_q.get(add_175); // #3185
                    const Tensor<uint8_t, Position::UB> slot_174 = ub_h_sp.get(add_175); // #3187
                    const int32_t add_177 = h_base1_w0_2 + p0_done_10; // #3188
                    const GMTensor<uint8_t> view_350 = sh_h_ws[((add_177 * 32768) + (sb_sh_row * 256))]; // #3191
                    const Tensor<uint8_t, Position::UB> view_351 = ub_h_q.get(add_175); // #3192
                    ub_to_gm_pad(view_350, view_351, 1, local_vm1_w0_2 * 256, 0, 0, 4); // #3193 #3194
                    const GMTensor<uint8_t> view_352 = sh_scale_ws[((add_177 * 1024) + (sb_sh_row * 8))]; // #3197
                    const Tensor<uint8_t, Position::UB> view_353 = ub_h_sp.get(add_175); // #3198
                    ub_to_gm_pad(view_352, view_353, 1, local_vm1_w0_2 * 8, 0, 0, 4); // #3199 #3200
                }
                ev_h_valid.set(); // #3202
                const int32_t h_s_6 = h_slot_v_16 + 2; // #3203
                gu_b_11_state = gu_b_9; // #15053
                h_s_8_state = h_s_6; // #15054
            } else {
                WAIT_CUBE<PIPE_S>(1); // #3204
                ev_h_valid.wait(); // #3205
                const bool cmp_114 = local_vm0_w0_2 > 0; // #3206
                if (cmp_114) { // #3237
                    const Tensor<bfloat16_t, Position::UB> slot_175 = ub_cv_g.get(gu_beat_v_8); // #3207
                    const Tensor<uint8_t, Position::UB> slot_176 = ub_h_q.get(h_slot_v_16); // #3208
                    const Tensor<bfloat16_t, Position::UB> sh_g_16 = ub_cv_g.get(gu_beat_v_8); // #3209
                    const Tensor<bfloat16_t, Position::UB> sh_u_16 = ub_cv_g.get(gu_beat_v_8)[8192]; // #3210
                    const Tensor<float, Position::UB> view_354 = ub_cv_g.get(gu_beat_v_8).as<float>(); // #3211
                    const Tensor<float, Position::UB> sh_g_f32_16 = ub_cv_g.get(gu_beat_v_8).as<float>(); // #3212
                    const Tensor<float, Position::UB> view_355 = ub_cv_g.get(gu_beat_v_8).as<float>()[4096]; // #3213
                    const Tensor<float, Position::UB> sh_u_f32_16 = ub_cv_g.get(gu_beat_v_8).as<float>()[4096]; // #3214
                    const Tensor<uint16_t, Position::UB> view_356 = ub_h_q.get(h_slot_v_16).as<uint16_t>(); // #3215
                    const Tensor<uint16_t, Position::UB> out_q_u16_16 = ub_h_q.get(h_slot_v_16).as<uint16_t>(); // #3216
                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_16.ptr(), sh_u_16.ptr(),
                        sh_g_f32_16.ptr(), sh_u_f32_16.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(), out_q_u16_16.ptr(),
                        ub_h_s0.ptr(), (int32_t)(local_vm0_w0_2)); // #3217
                    const Tensor<bfloat16_t, Position::UB> slot_177 = ub_cv_u.get(gu_beat_v_8); // #3218
                    const Tensor<uint8_t, Position::UB> slot_178 = ub_h_q.get(h_slot_v_16); // #3219
                    const Tensor<uint8_t, Position::UB> slot_179 = ub_h_sp.get(h_slot_v_16); // #3220
                    const Tensor<bfloat16_t, Position::UB> sh_g_17 = ub_cv_u.get(gu_beat_v_8); // #3221
                    const Tensor<bfloat16_t, Position::UB> sh_u_17 = ub_cv_u.get(gu_beat_v_8)[8192]; // #3222
                    const Tensor<float, Position::UB> view_357 = ub_cv_u.get(gu_beat_v_8).as<float>(); // #3223
                    const Tensor<float, Position::UB> sh_g_f32_17 = ub_cv_u.get(gu_beat_v_8).as<float>(); // #3224
                    const Tensor<float, Position::UB> view_358 = ub_cv_u.get(gu_beat_v_8).as<float>()[4096]; // #3225
                    const Tensor<float, Position::UB> sh_u_f32_17 = ub_cv_u.get(gu_beat_v_8).as<float>()[4096]; // #3226
                    const Tensor<uint16_t, Position::UB> view_359 = ub_h_q.get(h_slot_v_16).as<uint16_t>(); // #3227
                    const Tensor<uint16_t, Position::UB> out_q_u16_17 = ub_h_q.get(h_slot_v_16).as<uint16_t>(); // #3228
                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_17.ptr(),
                        sh_u_17.ptr(), sh_g_f32_17.ptr(), sh_u_f32_17.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                        out_q_u16_17.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm0_w0_2)); // #3229
                    const Tensor<uint32_t, Position::UB> view_360 = ub_h_s0.as<uint32_t>(); // #3230
                    const Tensor<uint32_t, Position::UB> view_361 = ub_h_s0.as<uint32_t>(); // #3231
                    const Tensor<uint32_t, Position::UB> view_362 = ub_h_s1.as<uint32_t>(); // #3232
                    const Tensor<uint32_t, Position::UB> view_363 = ub_h_s1.as<uint32_t>(); // #3233
                    const Tensor<uint32_t, Position::UB> view_364 = ub_h_sp.get(h_slot_v_16).as<uint32_t>(); // #3234
                    const Tensor<uint32_t, Position::UB> view_365 = ub_h_sp.get(h_slot_v_16).as<uint32_t>(); // #3235
                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zip_s4_to_s8(
                        view_361.ptr(), view_363.ptr(), view_365.ptr(), (int32_t)(local_vm0_w0_2)); // #3236
                }
                ev_h_ready.set(); // #3238
                VEC_READY<PIPE_V>(1); // #3239
                const int32_t gu_b_10 = gu_beat_v_8 + 1; // #3240
                ev_h_ready.wait(); // #3241
                if (cmp_114) { // #3258
                    const Tensor<uint8_t, Position::UB> slot_180 = ub_h_q.get(h_slot_v_16); // #3243
                    const Tensor<uint8_t, Position::UB> slot_181 = ub_h_sp.get(h_slot_v_16); // #3244
                    const int32_t add_180 = h_base0_w0_2 + p0_done_10; // #3245
                    const GMTensor<uint8_t> view_366 = sh_h_ws[((add_180 * 32768) + (sb_sh_row * 256))]; // #3248
                    const Tensor<uint8_t, Position::UB> view_367 = ub_h_q.get(h_slot_v_16); // #3249
                    ub_to_gm_pad(view_366, view_367, 1, local_vm0_w0_2 * 256, 0, 0, 4); // #3250 #3251
                    const GMTensor<uint8_t> view_368 = sh_scale_ws[((add_180 * 1024) + (sb_sh_row * 8))]; // #3254
                    const Tensor<uint8_t, Position::UB> view_369 = ub_h_sp.get(h_slot_v_16); // #3255
                    ub_to_gm_pad(view_368, view_369, 1, local_vm0_w0_2 * 8, 0, 0, 4); // #3256 #3257
                }
                ev_h_valid.set(); // #3259
                const int32_t h_s_7 = h_slot_v_16 + 1; // #3260
                gu_b_11_state = gu_b_10; // #15055
                h_s_8_state = h_s_7; // #15056
            }
            const int32_t gu_b_11 = (int32_t)(gu_b_11_state); // #15057
            const int32_t h_s_8 = (int32_t)(h_s_8_state); // #15058
            const int32_t p0_done_11 = p0_done_10 + 1; // #3264
            gu_beat_v_9_state = gu_b_11; // #15059
            h_slot_v_17_state = h_s_8; // #15060
            p0_done_12_state = p0_done_11; // #15061
        } else {
            gu_beat_v_9_state = gu_beat_v_8; // #15062
            h_slot_v_17_state = h_slot_v_16; // #15063
            p0_done_12_state = p0_done_10; // #15064
        }
        const int32_t gu_beat_v_9 = (int32_t)(gu_beat_v_9_state); // #15065
        const int32_t h_slot_v_17 = (int32_t)(h_slot_v_17_state); // #15066
        const int32_t p0_done_12 = (int32_t)(p0_done_12_state); // #15067
        gu_beat_v_10_state = gu_beat_v_9; // #15068
        h_slot_v_18_state = h_slot_v_17; // #15069
        p0_done_13_state = p0_done_12; // #15070
    } else {
        gu_beat_v_10_state = gu_beat_v_8; // #15071
        h_slot_v_18_state = h_slot_v_16; // #15072
        p0_done_13_state = p0_done_10; // #15073
    }
    const int32_t gu_beat_v_10 = (int32_t)(gu_beat_v_10_state); // #15074
    const int32_t h_slot_v_18 = (int32_t)(h_slot_v_18_state); // #15075
    const int32_t p0_done_13 = (int32_t)(p0_done_13_state); // #15076
    if (vid == 0) { // #3271 #3381
        const Tensor<bfloat16_t, Position::UB> slot_182 = ub_work.slot[0]; // #3272
        const Tensor<bfloat16_t, Position::UB> view_370 = ub_work.slot[0]; // #3273
        const Tensor<int32_t, Position::UB> view_371 = ub_work.slot[0].as<int32_t>(); // #3274
        const Tensor<int32_t, Position::UB> ec_ub = ub_work.slot[0].as<int32_t>(); // #3275
        const Tensor<bfloat16_t, Position::UB> slot_183 = ub_work.slot[0]; // #3276
        const Tensor<bfloat16_t, Position::UB> view_372 = ub_work.slot[0][512]; // #3277
        const Tensor<int32_t, Position::UB> view_373 = ub_work.slot[0].as<int32_t>()[256]; // #3278
        const Tensor<int32_t, Position::UB> eo_ub = ub_work.slot[0].as<int32_t>()[256]; // #3279
        const Tensor<bfloat16_t, Position::UB> slot_184 = ub_work.slot[1]; // #3280
        const Tensor<bfloat16_t, Position::UB> view_374 = ub_work.slot[1]; // #3281
        const Tensor<int32_t, Position::UB> view_375 = ub_work.slot[1].as<int32_t>(); // #3282
        const Tensor<int32_t, Position::UB> tb_ub = ub_work.slot[1].as<int32_t>(); // #3283
        const Tensor<int32_t, Position::UB> meta_ub = ub_idx; // #3284
        ev_r_v2m2.set(); // #3285
        ev_r_v2m2.wait(); // #3286
        local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zero_i32_1(ub_idx.ptr()); // #3289
        ev_r_v2s.set(); // #3290
        ev_r_v2s.wait(); // #3291
        int32_t global_pos_4_state = 0; // #15077
        int32_t total_tiles_s_4_state = 0; // #15078
        for (int32_t h = 0; h < H; h += 1) { // #15101
            const int32_t global_pos_carry = (int32_t)(global_pos_4_state); // #15079
            const int32_t total_tiles_s_carry = (int32_t)(total_tiles_s_4_state); // #15080
            const Tensor<int32_t, Position::UB> view_376 = ub_work.slot[0].as<int32_t>(); // #3294
            const GMTensor<int32_t> view_377 = expert_counts[(h * Eh_pad)]; // #3297
            gm_to_ub_pad(view_376, view_377, 1, Eh_pad * 4, 0, 0); // #16463 #3298
            ev_idx_ready.set(); // #3299
            ev_idx_ready.wait(); // #3300
            int32_t global_pos_3_state = global_pos_carry; // #15081
            int32_t total_tiles_s_3_state = total_tiles_s_carry; // #15082
            for (int32_t e_l = 0; e_l < E_per_h; e_l += 1) { // #15095
                const int32_t global_pos_carry_1 = (int32_t)(global_pos_3_state); // #15083
                const int32_t total_tiles_s_carry_1 = (int32_t)(total_tiles_s_3_state); // #15084
                const Tensor<int32_t, Position::UB> point = ub_work.slot[0].as<int32_t>()[e_l]; // #3301
                const int32_t cnt_e = point.load(0); // #3302
                const Tensor<int32_t, Position::UB> point_1 = ub_work.slot[0].as<int32_t>()[(256 + e_l)]; // #3303
                point_1.store(0, (int32_t)(global_pos_carry_1)); // #3304
                const Tensor<int32_t, Position::UB> point_2 = ub_work.slot[1].as<int32_t>()[e_l]; // #3305
                point_2.store(0, (int32_t)(total_tiles_s_carry_1)); // #3306
                const bool cmp_117 = cnt_e > 0; // #3307
                int32_t global_pos_2_state = 0; // #15085
                int32_t total_tiles_s_2_state = 0; // #15086
                if (cmp_117) { // #3314
                    const int32_t idiv_186 = cnt_e / 16; // #17113
                    const int32_t idiv_187 = cnt_e % 16; // #17114
                    const bool idiv_188 = idiv_187 != 0; // #17115
                    const bool idiv_189 = cnt_e < 0; // #17116
                    const bool idiv_191 = idiv_189 == false; // #17118
                    const bool idiv_192 = idiv_188 && idiv_191; // #17119
                    const int32_t idiv_193 = (idiv_192) ? (1) : (0); // #17120
                    const int32_t idiv_194 = idiv_186 + idiv_193; // #17121
                    const int32_t align = idiv_194 * 16; // #3308
                    const int32_t global_pos_1 = global_pos_carry_1 + align; // #3309
                    const int32_t idiv_195 = cnt_e / 256; // #17122
                    const int32_t idiv_196 = cnt_e % 256; // #17123
                    const bool idiv_197 = idiv_196 != 0; // #17124
                    const bool idiv_201 = idiv_197 && idiv_191; // #17128
                    const int32_t idiv_202 = (idiv_201) ? (1) : (0); // #17129
                    const int32_t ceil_div = idiv_195 + idiv_202; // #3310
                    const int32_t total_tiles_s_1 = total_tiles_s_carry_1 + ceil_div; // #3311
                    global_pos_2_state = global_pos_1; // #15087
                    total_tiles_s_2_state = total_tiles_s_1; // #15088
                } else {
                    global_pos_2_state = global_pos_carry_1; // #15089
                    total_tiles_s_2_state = total_tiles_s_carry_1; // #15090
                }
                const int32_t global_pos_2 = (int32_t)(global_pos_2_state); // #15091
                const int32_t total_tiles_s_2 = (int32_t)(total_tiles_s_2_state); // #15092
                global_pos_3_state = global_pos_2; // #15093
                total_tiles_s_3_state = total_tiles_s_2; // #15094
            }
            const int32_t global_pos_3 = (int32_t)(global_pos_3_state); // #15096
            const int32_t total_tiles_s_3 = (int32_t)(total_tiles_s_3_state); // #15097
            const int32_t sub_176 = Eh_pad - E_per_h; // #3317
            for (int32_t e_p = 0; e_p < sub_176; e_p += 1) { // #15098
                const int32_t add_184 = E_per_h + e_p; // #3318
                const Tensor<int32_t, Position::UB> point_3 = ub_work.slot[0].as<int32_t>()[(256 + add_184)]; // #3319
                point_3.store(0, (int32_t)(0)); // #3321
                const Tensor<int32_t, Position::UB> point_4 = ub_work.slot[1].as<int32_t>()[add_184]; // #3323
                point_4.store(0, (int32_t)(0)); // #3325
            }
            ev_r_s2m3.set(); // #3328
            ev_r_s2m3.wait(); // #3329
            const GMTensor<int32_t> view_378 = expert_offsets[(h * Eh_pad)]; // #3332
            const Tensor<int32_t, Position::UB> view_379 = ub_work.slot[0].as<int32_t>()[256]; // #3333
            const int32_t mul_277 = Eh_pad * 4; // #16464
            ub_to_gm_pad(view_378, view_379, 1, mul_277, 0, 0); // #3334
            const GMTensor<int32_t> view_380 = tile_base_ws[(h * Eh_pad)]; // #3337
            const Tensor<int32_t, Position::UB> view_381 = ub_work.slot[1].as<int32_t>(); // #3338
            ub_to_gm_pad(view_380, view_381, 1, mul_277, 0, 0); // #3339
            ev_r_off_m32s.set(); // #3340
            ev_r_off_m32s.wait(); // #3341
            ev_idx_s2m2.set(); // #3342
            ev_idx_s2m2.wait(); // #3343
            if (h < 13) { // #3344 #3349
                ub_idx.store(3 + h, (int32_t)(total_tiles_s_3 - total_tiles_s_carry)); // #3346 #3345 #3348
            }
            global_pos_4_state = global_pos_3; // #15099
            total_tiles_s_4_state = total_tiles_s_3; // #15100
        }
        const int32_t global_pos_4 = (int32_t)(global_pos_4_state); // #15102
        const int32_t total_tiles_s_4 = (int32_t)(total_tiles_s_4_state); // #15103
        ub_idx.store(0, (int32_t)(total_tiles_s_4)); // #3353
        ub_idx.store(1, (int32_t)(global_pos_4)); // #3355
        ub_idx.store(2, (int32_t)(0)); // #3358
        ev_r_s2m3.set(); // #3359
        ev_r_s2m3.wait(); // #3360
        const GMTensor<int32_t> view_382 = meta_out; // #3361
        ub_to_gm_pad(view_382, meta_ub, 1, 64, 0, 0); // #3362
        ev_r_m32v.set(); // #3363
        ev_r_m32v.wait(); // #3364
        const Tensor<bfloat16_t, Position::UB> slot_185 = ub_work.slot[1]; // #3365
        const Tensor<bfloat16_t, Position::UB> view_383 = ub_work.slot[1]; // #3366
        const Tensor<int32_t, Position::UB> view_384 = ub_work.slot[1].as<int32_t>(); // #3367
        const Tensor<int32_t, Position::UB> zero_hd_ub = ub_work.slot[1].as<int32_t>(); // #3368
        ev_hs_valid.wait(); // #3369
        local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zero_i32_4(zero_hd_ub.ptr()); // #3375
        ev_hs_ready.set(); // #3376
        ev_hs_ready.wait(); // #3377
        const Tensor<float, Position::UB> view_385 = ub_work.slot[1].as<float>(); // #3378
        ub_to_gm_pad(head_done, view_385, 1, 1024, 0, 0); // #3379
        ev_hs_valid.set(); // #3380
    }
    ALLVEC_READY<PIPE_MTE3>(4); // #3382
    ALLVEC_WAIT<PIPE_S>(4); // #3383
    ev_r_s2v.set(); // #3384
    ev_r_s2v.wait(); // #3385
    ev_idx_s2m2.set(); // #3386
    ev_idx_s2m2.wait(); // #3387
    const bool cmp_119 = my_sh_tiles > 0; // #3388
    int32_t h_slot_v_28_state = 0; // #15104
    int32_t scat_step_22_state = 0; // #15105
    int32_t xf_done_28_state = 0; // #15106
    if (cmp_119) { // #4673
        int32_t gu_beat_v_18_state = gu_beat_v_10; // #15107
        int32_t h_slot_v_25_state = h_slot_v_18; // #15108
        int32_t scat_step_21_state = 0; // #15109
        int32_t xf_done_27_state = xf_done_8; // #15110
        for (int32_t w_sh_1 = 0; w_sh_1 < n_sh_waves; w_sh_1 += 1) { // #15591
            const int32_t gu_beat_v_carry_2 = (int32_t)(gu_beat_v_18_state); // #15111
            const int32_t h_slot_v_carry_4 = (int32_t)(h_slot_v_25_state); // #15112
            const int32_t scat_step_carry_1 = (int32_t)(scat_step_21_state); // #15113
            const int32_t xf_done_carry_1 = (int32_t)(xf_done_27_state); // #15114
            const bool cmp_120 = odd_sh != 0; // #3389
            int32_t has_m1_15_state = 0; // #15115
            int32_t m0_idx_12_state = 0; // #15116
            int32_t m1_idx_9_state = 0; // #15117
            if (cmp_120) { // #3405
                const bool cmp_121 = w_sh_1 == 0; // #3390
                int32_t has_m1_13_state = 0; // #15118
                int32_t m0_idx_10_state = 0; // #15119
                int32_t m1_idx_7_state = 0; // #15120
                if (cmp_121) { // #3399
                    const int32_t m0_idx_8 = my_sh_tiles - 1; // #3391
                    has_m1_13_state = 0; // #15121
                    m0_idx_10_state = m0_idx_8; // #15122
                    m1_idx_7_state = my_sh_tiles; // #15123
                } else {
                    const int32_t m0_idx_9 = (w_sh_1 - 1) * 2; // #3393 #3394
                    const int32_t m1_idx_6 = m0_idx_9 + 1; // #3395
                    has_m1_13_state = 1; // #15124
                    m0_idx_10_state = m0_idx_9; // #15125
                    m1_idx_7_state = m1_idx_6; // #15126
                }
                const int32_t has_m1_13 = (int32_t)(has_m1_13_state); // #15127
                const int32_t m0_idx_10 = (int32_t)(m0_idx_10_state); // #15128
                const int32_t m1_idx_7 = (int32_t)(m1_idx_7_state); // #15129
                has_m1_15_state = has_m1_13; // #15130
                m0_idx_12_state = m0_idx_10; // #15131
                m1_idx_9_state = m1_idx_7; // #15132
            } else {
                const int32_t m0_idx_11 = w_sh_1 * 2; // #3400
                const int32_t m1_idx_8 = m0_idx_11 + 1; // #3401
                has_m1_15_state = 1; // #15133
                m0_idx_12_state = m0_idx_11; // #15134
                m1_idx_9_state = m1_idx_8; // #15135
            }
            const int32_t has_m1_15 = (int32_t)(has_m1_15_state); // #15136
            const int32_t m0_idx_12 = (int32_t)(m0_idx_12_state); // #15137
            const int32_t m1_idx_9 = (int32_t)(m1_idx_9_state); // #15138
            const int32_t sub_182 = (G - 1) - gid; // #3406 #3407
            const int32_t sh_tid_8 = sub_182 + (m0_idx_12 * G); // #3408 #3409
            const bool cmp_122 = sh_tid_8 < t0_sh; // #3410
            int32_t mod_id_44_state = 0; // #15139
            int32_t vm_44_state = 0; // #15141
            if (cmp_122) { // #3439
                const int32_t row_start_40 = sh_tid_8 * 128; // #3412
                const int32_t vm_40 = Min(128, M0 - row_start_40); // #3413 #3414
                mod_id_44_state = 0; // #15142
                vm_44_state = vm_40; // #15144
            } else {
                const bool cmp_123 = sh_tid_8 < (t0_sh + t1_sh); // #3415 #3416
                int32_t mod_id_43_state = 0; // #15145
                int32_t vm_43_state = 0; // #15147
                if (cmp_123) { // #3436
                    const int32_t local_t_16 = sh_tid_8 - t0_sh; // #3418
                    const int32_t row_start_41 = M0 + (local_t_16 * 128); // #3419 #3420
                    const int32_t vm_41 = Min(128, (M0 + M1) - row_start_41); // #3421 #3422 #3423
                    mod_id_43_state = 1; // #15148
                    vm_43_state = vm_41; // #15150
                } else {
                    const int32_t local_t_17 = (sh_tid_8 - t0_sh) - t1_sh; // #3425 #3426
                    const int32_t add_191 = M0 + M1; // #3427
                    const int32_t row_start_42 = add_191 + (local_t_17 * 128); // #3428 #3429
                    const int32_t vm_42 = Min(128, (add_191 + M2) - row_start_42); // #3431 #3432 #3433
                    mod_id_43_state = 2; // #15151
                    vm_43_state = vm_42; // #15153
                }
                const int32_t mod_id_43 = (int32_t)(mod_id_43_state); // #15154
                const int32_t vm_43 = (int32_t)(vm_43_state); // #15156
                mod_id_44_state = mod_id_43; // #15157
                vm_44_state = vm_43; // #15159
            }
            const int32_t mod_id_44 = (int32_t)(mod_id_44_state); // #15160
            const int32_t vm_44 = (int32_t)(vm_44_state); // #15161
            const bool cmp_124 = has_m1_15 != 0; // #3443
            int32_t can_pair_11_state = 0; // #15162
            int32_t vm_sh1_3_state = 0; // #15163
            if (cmp_124) { // #3490
                const int32_t sh_tid_9 = sub_182 + (m1_idx_9 * G); // #3446 #3447
                const bool cmp_125 = sh_tid_9 < t0_sh; // #3448
                int32_t mod_id_49_state = 0; // #15164
                int32_t vm_49_state = 0; // #15166
                if (cmp_125) { // #3477
                    const int32_t row_start_45 = sh_tid_9 * 128; // #3450
                    const int32_t vm_45 = Min(128, M0 - row_start_45); // #3451 #3452
                    mod_id_49_state = 0; // #15167
                    vm_49_state = vm_45; // #15169
                } else {
                    const bool cmp_126 = sh_tid_9 < (t0_sh + t1_sh); // #3453 #3454
                    int32_t mod_id_48_state = 0; // #15170
                    int32_t vm_48_state = 0; // #15172
                    if (cmp_126) { // #3474
                        const int32_t local_t_18 = sh_tid_9 - t0_sh; // #3456
                        const int32_t row_start_46 = M0 + (local_t_18 * 128); // #3457 #3458
                        const int32_t vm_46 = Min(128, (M0 + M1) - row_start_46); // #3459 #3460 #3461
                        mod_id_48_state = 1; // #15173
                        vm_48_state = vm_46; // #15175
                    } else {
                        const int32_t local_t_19 = (sh_tid_9 - t0_sh) - t1_sh; // #3463 #3464
                        const int32_t add_196 = M0 + M1; // #3465
                        const int32_t row_start_47 = add_196 + (local_t_19 * 128); // #3466 #3467
                        const int32_t vm_47 = Min(128, (add_196 + M2) - row_start_47); // #3469 #3470 #3471
                        mod_id_48_state = 2; // #15176
                        vm_48_state = vm_47; // #15178
                    }
                    const int32_t mod_id_48 = (int32_t)(mod_id_48_state); // #15179
                    const int32_t vm_48 = (int32_t)(vm_48_state); // #15181
                    mod_id_49_state = mod_id_48; // #15182
                    vm_49_state = vm_48; // #15184
                }
                const int32_t mod_id_49 = (int32_t)(mod_id_49_state); // #15185
                const int32_t vm_49 = (int32_t)(vm_49_state); // #15186
                const bool cmp_127 = has_mod == 0; // #3478
                int32_t can_pair_10_state = 0; // #15187
                if (cmp_127) { // #3487
                    can_pair_10_state = 1; // #15188
                } else {
                    const bool cmp_128 = mod_id_44 == mod_id_49; // #3480
                    int32_t can_pair_9_state = 0; // #15189
                    if (cmp_128) { // #3484
                        can_pair_9_state = 1; // #15190
                    } else {
                        can_pair_9_state = 0; // #15191
                    }
                    can_pair_10_state = (int32_t)(can_pair_9_state); // #15192 #15193
                }
                can_pair_11_state = (int32_t)(can_pair_10_state); // #15194 #15195
                vm_sh1_3_state = vm_49; // #15196
            } else {
                can_pair_11_state = 0; // #15197
                vm_sh1_3_state = 0; // #15198
            }
            const int32_t can_pair_11 = (int32_t)(can_pair_11_state); // #15199
            const int32_t vm_sh1_3 = (int32_t)(vm_sh1_3_state); // #15200
            const int32_t add_199 = w_sh_1 + 1; // #3498
            const bool cmp_129 = add_199 < n_sh_waves; // #3499
            int32_t has_next_w_2_state = 0; // #15201
            int32_t local_a_2_state = 0; // #15202
            int32_t local_b_3_state = 0; // #15203
            int32_t nb_a_2_state = 0; // #15204
            int32_t nb_tot_2_state = 0; // #15205
            int32_t r_lo_a_2_state = 0; // #15206
            int32_t r_lo_b_3_state = 0; // #15207
            if (cmp_129) { // #3605
                int32_t has_m1_20_state = 0; // #15208
                int32_t m0_idx_17_state = 0; // #15209
                int32_t m1_idx_13_state = 0; // #15210
                if (cmp_120) { // #3518
                    const bool cmp_131 = add_199 == 0; // #3503
                    int32_t has_m1_18_state = 0; // #15211
                    int32_t m0_idx_15_state = 0; // #15212
                    int32_t m1_idx_11_state = 0; // #15213
                    if (cmp_131) { // #3512
                        const int32_t m0_idx_13 = my_sh_tiles - 1; // #3504
                        has_m1_18_state = 0; // #15214
                        m0_idx_15_state = m0_idx_13; // #15215
                        m1_idx_11_state = my_sh_tiles; // #15216
                    } else {
                        const int32_t m0_idx_14 = w_sh_1 * 2; // #3507
                        const int32_t m1_idx_10 = m0_idx_14 + 1; // #3508
                        has_m1_18_state = 1; // #15217
                        m0_idx_15_state = m0_idx_14; // #15218
                        m1_idx_11_state = m1_idx_10; // #15219
                    }
                    const int32_t has_m1_18 = (int32_t)(has_m1_18_state); // #15220
                    const int32_t m0_idx_15 = (int32_t)(m0_idx_15_state); // #15221
                    const int32_t m1_idx_11 = (int32_t)(m1_idx_11_state); // #15222
                    has_m1_20_state = has_m1_18; // #15223
                    m0_idx_17_state = m0_idx_15; // #15224
                    m1_idx_13_state = m1_idx_11; // #15225
                } else {
                    const int32_t m0_idx_16 = add_199 * 2; // #3513
                    const int32_t m1_idx_12 = m0_idx_16 + 1; // #3514
                    has_m1_20_state = 1; // #15226
                    m0_idx_17_state = m0_idx_16; // #15227
                    m1_idx_13_state = m1_idx_12; // #15228
                }
                const int32_t has_m1_20 = (int32_t)(has_m1_20_state); // #15229
                const int32_t m0_idx_17 = (int32_t)(m0_idx_17_state); // #15230
                const int32_t m1_idx_13 = (int32_t)(m1_idx_13_state); // #15231
                const int32_t sh_tid_10 = sub_182 + (m0_idx_17 * G); // #3521 #3522
                const bool cmp_132 = sh_tid_10 < t0_sh; // #3523
                int32_t row_start_54_state = 0; // #15233
                int32_t vm_54_state = 0; // #15234
                if (cmp_132) { // #3552
                    const int32_t row_start_50 = sh_tid_10 * 128; // #3525
                    const int32_t vm_50 = Min(128, M0 - row_start_50); // #3526 #3527
                    row_start_54_state = row_start_50; // #15236
                    vm_54_state = vm_50; // #15237
                } else {
                    const bool cmp_133 = sh_tid_10 < (t0_sh + t1_sh); // #3528 #3529
                    int32_t row_start_53_state = 0; // #15239
                    int32_t vm_53_state = 0; // #15240
                    if (cmp_133) { // #3549
                        const int32_t local_t_20 = sh_tid_10 - t0_sh; // #3531
                        const int32_t row_start_51 = M0 + (local_t_20 * 128); // #3532 #3533
                        const int32_t vm_51 = Min(128, (M0 + M1) - row_start_51); // #3534 #3535 #3536
                        row_start_53_state = row_start_51; // #15242
                        vm_53_state = vm_51; // #15243
                    } else {
                        const int32_t local_t_21 = (sh_tid_10 - t0_sh) - t1_sh; // #3538 #3539
                        const int32_t add_203 = M0 + M1; // #3540
                        const int32_t row_start_52 = add_203 + (local_t_21 * 128); // #3541 #3542
                        const int32_t vm_52 = Min(128, (add_203 + M2) - row_start_52); // #3544 #3545 #3546
                        row_start_53_state = row_start_52; // #15245
                        vm_53_state = vm_52; // #15246
                    }
                    const int32_t row_start_53 = (int32_t)(row_start_53_state); // #15248
                    const int32_t vm_53 = (int32_t)(vm_53_state); // #15249
                    row_start_54_state = row_start_53; // #15251
                    vm_54_state = vm_53; // #15252
                }
                const int32_t row_start_54 = (int32_t)(row_start_54_state); // #15253
                const int32_t vm_54 = (int32_t)(vm_54_state); // #15254
                const int32_t r_lo_a_1 = row_start_54 + sb_sh_row; // #3553
                const int32_t local_a_1 = Min(64, Max(vm_54 - sb_sh_row, 0)); // #3554 #3555 #3556
                const int32_t idiv_203 = local_a_1 / 4; // #17130
                const int32_t idiv_204 = local_a_1 % 4; // #17131
                const bool idiv_205 = idiv_204 != 0; // #17132
                const bool idiv_206 = local_a_1 < 0; // #17133
                const bool idiv_208 = idiv_206 == false; // #17135
                const bool idiv_209 = idiv_205 && idiv_208; // #17136
                const int32_t idiv_210 = (idiv_209) ? (1) : (0); // #17137
                const int32_t nb_a_1 = idiv_203 + idiv_210; // #3557
                const bool cmp_134 = has_m1_20 != 0; // #3559
                int32_t local_b_2_state = 0; // #15255
                int32_t nb_b_2_state = 0; // #15256
                int32_t r_lo_b_2_state = 0; // #15257
                if (cmp_134) { // #3601
                    const int32_t sh_tid_11 = sub_182 + (m1_idx_13 * G); // #3562 #3563
                    const bool cmp_135 = sh_tid_11 < t0_sh; // #3564
                    int32_t row_start_59_state = 0; // #15259
                    int32_t vm_59_state = 0; // #15260
                    if (cmp_135) { // #3593
                        const int32_t row_start_55 = sh_tid_11 * 128; // #3566
                        const int32_t vm_55 = Min(128, M0 - row_start_55); // #3567 #3568
                        row_start_59_state = row_start_55; // #15262
                        vm_59_state = vm_55; // #15263
                    } else {
                        const bool cmp_136 = sh_tid_11 < (t0_sh + t1_sh); // #3569 #3570
                        int32_t row_start_58_state = 0; // #15265
                        int32_t vm_58_state = 0; // #15266
                        if (cmp_136) { // #3590
                            const int32_t local_t_22 = sh_tid_11 - t0_sh; // #3572
                            const int32_t row_start_56 = M0 + (local_t_22 * 128); // #3573 #3574
                            const int32_t vm_56 = Min(128, (M0 + M1) - row_start_56); // #3575 #3576 #3577
                            row_start_58_state = row_start_56; // #15268
                            vm_58_state = vm_56; // #15269
                        } else {
                            const int32_t local_t_23 = (sh_tid_11 - t0_sh) - t1_sh; // #3579 #3580
                            const int32_t add_208 = M0 + M1; // #3581
                            const int32_t row_start_57 = add_208 + (local_t_23 * 128); // #3582 #3583
                            const int32_t vm_57 = Min(128, (add_208 + M2) - row_start_57); // #3585 #3586 #3587
                            row_start_58_state = row_start_57; // #15271
                            vm_58_state = vm_57; // #15272
                        }
                        const int32_t row_start_58 = (int32_t)(row_start_58_state); // #15274
                        const int32_t vm_58 = (int32_t)(vm_58_state); // #15275
                        row_start_59_state = row_start_58; // #15277
                        vm_59_state = vm_58; // #15278
                    }
                    const int32_t row_start_59 = (int32_t)(row_start_59_state); // #15279
                    const int32_t vm_59 = (int32_t)(vm_59_state); // #15280
                    const int32_t r_lo_b_1 = row_start_59 + sb_sh_row; // #3594
                    const int32_t local_b_1 = Min(64, Max(vm_59 - sb_sh_row, 0)); // #3595 #3596 #3597
                    const int32_t idiv_211 = local_b_1 / 4; // #17138
                    const int32_t idiv_212 = local_b_1 % 4; // #17139
                    const bool idiv_213 = idiv_212 != 0; // #17140
                    const bool idiv_214 = local_b_1 < 0; // #17141
                    const bool idiv_216 = idiv_214 == false; // #17143
                    const bool idiv_217 = idiv_213 && idiv_216; // #17144
                    const int32_t idiv_218 = (idiv_217) ? (1) : (0); // #17145
                    const int32_t nb_b_1 = idiv_211 + idiv_218; // #3598
                    local_b_2_state = local_b_1; // #15281
                    nb_b_2_state = nb_b_1; // #15282
                    r_lo_b_2_state = r_lo_b_1; // #15283
                } else {
                    local_b_2_state = 0; // #15284
                    nb_b_2_state = 0; // #15285
                    r_lo_b_2_state = 0; // #15286
                }
                const int32_t local_b_2 = (int32_t)(local_b_2_state); // #15287
                const int32_t nb_b_2 = (int32_t)(nb_b_2_state); // #15288
                const int32_t r_lo_b_2 = (int32_t)(r_lo_b_2_state); // #15289
                const int32_t nb_tot_1 = nb_a_1 + nb_b_2; // #3602
                has_next_w_2_state = 1; // #15290
                local_a_2_state = local_a_1; // #15291
                local_b_3_state = local_b_2; // #15292
                nb_a_2_state = nb_a_1; // #15293
                nb_tot_2_state = nb_tot_1; // #15294
                r_lo_a_2_state = r_lo_a_1; // #15295
                r_lo_b_3_state = r_lo_b_2; // #15296
            } else {
                has_next_w_2_state = 0; // #15297
                local_a_2_state = 0; // #15298
                local_b_3_state = 0; // #15299
                nb_a_2_state = 0; // #15300
                nb_tot_2_state = 0; // #15301
                r_lo_a_2_state = 0; // #15302
                r_lo_b_3_state = 0; // #15303
            }
            const int32_t has_next_w_2 = (int32_t)(has_next_w_2_state); // #15304
            const int32_t local_a_2 = (int32_t)(local_a_2_state); // #15305
            const int32_t local_b_3 = (int32_t)(local_b_3_state); // #15306
            const int32_t nb_a_2 = (int32_t)(nb_a_2_state); // #15307
            const int32_t nb_tot_2 = (int32_t)(nb_tot_2_state); // #15308
            const int32_t r_lo_a_2 = (int32_t)(r_lo_a_2_state); // #15309
            const int32_t r_lo_b_3 = (int32_t)(r_lo_b_3_state); // #15310
            const bool cmp_137 = w_sh_1 == 0; // #3608
            int32_t q_done_3_state = 0; // #15311
            int32_t wave_next_sent_1_state = 0; // #15312
            if (cmp_137) { // #3611
                q_done_3_state = q_w1_done_5; // #15313
                wave_next_sent_1_state = w1_sent_7; // #15314
            } else {
                q_done_3_state = 0; // #15315
                wave_next_sent_1_state = 0; // #15316
            }
            const int32_t q_done_3 = (int32_t)(q_done_3_state); // #15317
            const int32_t wave_next_sent_1 = (int32_t)(wave_next_sent_1_state); // #15318
            const bool cmp_138 = can_pair_11 != 0; // #3612
            int32_t gu_beat_v_17_state = 0; // #15319
            int32_t h_slot_v_24_state = 0; // #15320
            int32_t q_done_13_state = 0; // #15321
            int32_t scat_step_20_state = 0; // #15322
            int32_t wave_next_sent_17_state = 0; // #15323
            int32_t xf_done_21_state = 0; // #15324
            if (cmp_138) { // #4490
                const int32_t local_vm0 = Min(64, Max(vm_44 - sb_sh_row, 0)); // #3613 #3614 #3615
                const int32_t local_vm1 = Min(64, Max(vm_sh1_3 - sb_sh_row, 0)); // #3616 #3617 #3618
                const int32_t mul_101 = gid * M_max; // #3619
                const int32_t h_base0 = (mul_101 + m0_idx_12) * n_sh_h_chunks; // #3620 #3621
                const int32_t h_base1 = (mul_101 + m1_idx_9) * n_sh_h_chunks; // #3623 #3624
                int32_t p_start_1_state = 0; // #15325
                if (cmp_137) { // #3629
                    p_start_1_state = p0_done_13; // #15326
                } else {
                    p_start_1_state = 0; // #15327
                }
                const int32_t p_start_1 = (int32_t)(p_start_1_state); // #15328
                int32_t gu_beat_v_13_state = gu_beat_v_carry_2; // #15329
                int32_t h_slot_v_20_state = h_slot_v_carry_4; // #15330
                int32_t q_done_8_state = q_done_3; // #15331
                int32_t scat_step_10_state = scat_step_carry_1; // #15332
                int32_t wave_next_sent_10_state = wave_next_sent_1; // #15333
                int32_t xf_done_15_state = xf_done_carry_1; // #15334
                for (int32_t p_sh_1 = p_start_1; p_sh_1 < n_sh_h_chunks; p_sh_1 += 1) { // #15415
                    const int32_t gu_beat_v_carry_3 = (int32_t)(gu_beat_v_13_state); // #15335
                    const int32_t h_slot_v_carry_5 = (int32_t)(h_slot_v_20_state); // #15336
                    const int32_t q_done_carry = (int32_t)(q_done_8_state); // #15337
                    const int32_t scat_step_carry_2 = (int32_t)(scat_step_10_state); // #15338
                    const int32_t wave_next_sent_carry = (int32_t)(wave_next_sent_10_state); // #15339
                    const int32_t xf_done_carry_2 = (int32_t)(xf_done_15_state); // #15340
                    WAIT_CUBE<PIPE_S>(1); // #3630
                    ev_h_valid.wait(); // #3631
                    if (local_vm0 > 0) { // #3632 #3644
                        const Tensor<bfloat16_t, Position::UB> slot_186 = ub_cv_g.get(gu_beat_v_carry_3); // #3633
                        const Tensor<uint8_t, Position::UB> slot_187 = ub_h_q.get(h_slot_v_carry_5); // #3634
                        const Tensor<bfloat16_t, Position::UB> sh_g_18 = ub_cv_g.get(gu_beat_v_carry_3); // #3635
                        const Tensor<bfloat16_t, Position::UB> sh_u_18 = ub_cv_g.get(gu_beat_v_carry_3)[8192]; // #3636
                        const Tensor<float, Position::UB> view_386 =
                            ub_cv_g.get(gu_beat_v_carry_3).as<float>(); // #3637
                        const Tensor<float, Position::UB> sh_g_f32_18 =
                            ub_cv_g.get(gu_beat_v_carry_3).as<float>(); // #3638
                        const Tensor<float, Position::UB> view_387 =
                            ub_cv_g.get(gu_beat_v_carry_3).as<float>()[4096]; // #3639
                        const Tensor<float, Position::UB> sh_u_f32_18 =
                            ub_cv_g.get(gu_beat_v_carry_3).as<float>()[4096]; // #3640
                        const Tensor<uint16_t, Position::UB> view_388 =
                            ub_h_q.get(h_slot_v_carry_5).as<uint16_t>(); // #3641
                        const Tensor<uint16_t, Position::UB> out_q_u16_18 =
                            ub_h_q.get(h_slot_v_carry_5).as<uint16_t>(); // #3642
                        local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_18.ptr(),
                            sh_u_18.ptr(), sh_g_f32_18.ptr(), sh_u_f32_18.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                            out_q_u16_18.ptr(), ub_h_s0.ptr(), (int32_t)(local_vm0)); // #3643
                    }
                    ev_h_valid.wait(); // #3645
                    if (local_vm1 > 0) { // #3646 #3659
                        const Tensor<bfloat16_t, Position::UB> slot_188 = ub_cv_u.get(gu_beat_v_carry_3); // #3647
                        const Tensor<uint8_t, Position::UB> slot_189 =
                            ub_h_q.get((h_slot_v_carry_5 + 1)); // #3648 #3649
                        const Tensor<bfloat16_t, Position::UB> sh_g_19 = ub_cv_u.get(gu_beat_v_carry_3); // #3650
                        const Tensor<bfloat16_t, Position::UB> sh_u_19 = ub_cv_u.get(gu_beat_v_carry_3)[8192]; // #3651
                        const Tensor<float, Position::UB> view_389 =
                            ub_cv_u.get(gu_beat_v_carry_3).as<float>(); // #3652
                        const Tensor<float, Position::UB> sh_g_f32_19 =
                            ub_cv_u.get(gu_beat_v_carry_3).as<float>(); // #3653
                        const Tensor<float, Position::UB> view_390 =
                            ub_cv_u.get(gu_beat_v_carry_3).as<float>()[4096]; // #3654
                        const Tensor<float, Position::UB> sh_u_f32_19 =
                            ub_cv_u.get(gu_beat_v_carry_3).as<float>()[4096]; // #3655
                        const Tensor<uint16_t, Position::UB> view_391 =
                            ub_h_q.get((h_slot_v_carry_5 + 1)).as<uint16_t>(); // #3656
                        const Tensor<uint16_t, Position::UB> out_q_u16_19 =
                            ub_h_q.get((h_slot_v_carry_5 + 1)).as<uint16_t>(); // #3657
                        local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_19.ptr(),
                            sh_u_19.ptr(), sh_g_f32_19.ptr(), sh_u_f32_19.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                            out_q_u16_19.ptr(), ub_h_s2.ptr(), (int32_t)(local_vm1)); // #3658
                    }
                    VEC_READY<PIPE_V>(1); // #3660
                    const int32_t gu_beat_v_11 = gu_beat_v_carry_3 + 1; // #3661
                    const bool cmp_142 = q_done_carry < nb_tot_2; // #3662
                    int32_t q_done_5_state = 0; // #15341
                    int32_t xf_done_11_state = 0; // #15342
                    if (cmp_142) { // #3819
                        const int32_t n_step_1 = Min(8, nb_tot_2 - q_done_carry); // #3663 #3664
                        for (int32_t bi_step_1 = 0; bi_step_1 < n_step_1; bi_step_1 += 1) { // #15343
                            const int32_t bi_1 = q_done_carry + bi_step_1; // #3665
                            if (bi_1 < nb_a_2) { // #3666 #3768
                                const int32_t r_off_2 = bi_1 * 4; // #3667
                                const int32_t rn_4 = Min(4, local_a_2 - r_off_2); // #3668 #3669
                                const int32_t add_214 = r_lo_a_2 + r_off_2; // #3670
                                ev_s0_valid.wait(); // #3671
                                const Tensor<bfloat16_t, Position::UB> slot_190 = ub_work.slot[1]; // #3672
                                const Tensor<bfloat16_t, Position::UB> view_392 = ub_work.slot[1]; // #3673
                                const GMTensor<bfloat16_t> view_393 = x_shared[(add_214 * 3072)]; // #3676
                                const int32_t mul_103 = rn_4 * 3072; // #3677
                                gm_to_ub_pad(view_392, view_393, 1, mul_103 * 2, 0, 0, false, 0, 4); // #16466 #3678
                                ev_s0_ready.set(); // #3679
                                ev_s0_ready.wait(); // #3680
                                ev_hs_valid.wait(); // #3681
                                const Tensor<bfloat16_t, Position::UB> slot_191 = ub_work.slot[1]; // #3682
                                const Tensor<bfloat16_t, Position::UB> slot_192 = ub_work.slot[0]; // #3683
                                const Tensor<bfloat16_t, Position::UB> view_394 = ub_work.slot[0][3072]; // #3684
                                const Tensor<uint16_t, Position::UB> view_395 =
                                    ub_work.slot[0].as<uint16_t>()[3072]; // #3685
                                const Tensor<uint16_t, Position::UB> view_396 =
                                    ub_work.slot[0].as<uint16_t>()[3072]; // #3686
                                const Tensor<bfloat16_t, Position::UB> slot_193 = ub_work.slot[0]; // #3687
                                const Tensor<bfloat16_t, Position::UB> view_397 = ub_work.slot[0][9216]; // #3688
                                const Tensor<uint8_t, Position::UB> view_398 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3689
                                const Tensor<uint8_t, Position::UB> view_399 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3690
                                const Tensor<uint8_t, Position::UB> view_400 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3691
                                local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mxfp8_256_1(slot_191.ptr(),
                                    view_396.ptr(), view_400.ptr(), (int32_t)(rn_4 * 12)); // #3692 #3693
                                ev_s0_valid.set(); // #3694
                                ev_hs_ready.set(); // #3695
                                ev_hs_ready.wait(); // #3696
                                const GMTensor<uint8_t> view_401 = x_shared_e4m3[(add_214 * 3072)]; // #3699
                                const Tensor<bfloat16_t, Position::UB> slot_194 = ub_work.slot[0]; // #3700
                                const Tensor<bfloat16_t, Position::UB> view_402 = ub_work.slot[0][3072]; // #3701
                                const Tensor<uint8_t, Position::UB> view_403 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #3702
                                const Tensor<uint8_t, Position::UB> view_404 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #3703
                                ub_to_gm_pad(view_401, view_404, 1, mul_103, 0, 0); // #3705
                                const GMTensor<uint8_t> view_405 = x_shared_scale[(add_214 * 96)]; // #3708
                                const Tensor<bfloat16_t, Position::UB> slot_195 = ub_work.slot[0]; // #3709
                                const Tensor<bfloat16_t, Position::UB> view_406 = ub_work.slot[0][9216]; // #3710
                                const Tensor<uint8_t, Position::UB> view_407 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3711
                                const Tensor<uint8_t, Position::UB> view_408 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3712
                                const Tensor<uint8_t, Position::UB> view_409 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3713
                                ub_to_gm_pad(view_405, view_409, 1, rn_4 * 96, 0, 0); // #3714 #3715
                                ev_hs_valid.set(); // #3716
                            } else {
                                const int32_t r_off_3 = (bi_1 - nb_a_2) * 4; // #3717 #3718
                                const int32_t rn_5 = Min(4, local_b_3 - r_off_3); // #3719 #3720
                                const int32_t add_218 = r_lo_b_3 + r_off_3; // #3721
                                ev_s0_valid.wait(); // #3722
                                const Tensor<bfloat16_t, Position::UB> slot_196 = ub_work.slot[1]; // #3723
                                const Tensor<bfloat16_t, Position::UB> view_410 = ub_work.slot[1]; // #3724
                                const GMTensor<bfloat16_t> view_411 = x_shared[(add_218 * 3072)]; // #3727
                                const int32_t mul_107 = rn_5 * 3072; // #3728
                                gm_to_ub_pad(view_410, view_411, 1, mul_107 * 2, 0, 0, false, 0, 4); // #16467 #3729
                                ev_s0_ready.set(); // #3730
                                ev_s0_ready.wait(); // #3731
                                ev_hs_valid.wait(); // #3732
                                const Tensor<bfloat16_t, Position::UB> slot_197 = ub_work.slot[1]; // #3733
                                const Tensor<bfloat16_t, Position::UB> slot_198 = ub_work.slot[0]; // #3734
                                const Tensor<bfloat16_t, Position::UB> view_412 = ub_work.slot[0][3072]; // #3735
                                const Tensor<uint16_t, Position::UB> view_413 =
                                    ub_work.slot[0].as<uint16_t>()[3072]; // #3736
                                const Tensor<uint16_t, Position::UB> view_414 =
                                    ub_work.slot[0].as<uint16_t>()[3072]; // #3737
                                const Tensor<bfloat16_t, Position::UB> slot_199 = ub_work.slot[0]; // #3738
                                const Tensor<bfloat16_t, Position::UB> view_415 = ub_work.slot[0][9216]; // #3739
                                const Tensor<uint8_t, Position::UB> view_416 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3740
                                const Tensor<uint8_t, Position::UB> view_417 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3741
                                const Tensor<uint8_t, Position::UB> view_418 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3742
                                local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mxfp8_256_1(slot_197.ptr(),
                                    view_414.ptr(), view_418.ptr(), (int32_t)(rn_5 * 12)); // #3743 #3744
                                ev_s0_valid.set(); // #3745
                                ev_hs_ready.set(); // #3746
                                ev_hs_ready.wait(); // #3747
                                const GMTensor<uint8_t> view_419 = x_shared_e4m3[(add_218 * 3072)]; // #3750
                                const Tensor<bfloat16_t, Position::UB> slot_200 = ub_work.slot[0]; // #3751
                                const Tensor<bfloat16_t, Position::UB> view_420 = ub_work.slot[0][3072]; // #3752
                                const Tensor<uint8_t, Position::UB> view_421 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #3753
                                const Tensor<uint8_t, Position::UB> view_422 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #3754
                                ub_to_gm_pad(view_419, view_422, 1, mul_107, 0, 0); // #3756
                                const GMTensor<uint8_t> view_423 = x_shared_scale[(add_218 * 96)]; // #3759
                                const Tensor<bfloat16_t, Position::UB> slot_201 = ub_work.slot[0]; // #3760
                                const Tensor<bfloat16_t, Position::UB> view_424 = ub_work.slot[0][9216]; // #3761
                                const Tensor<uint8_t, Position::UB> view_425 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3762
                                const Tensor<uint8_t, Position::UB> view_426 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3763
                                const Tensor<uint8_t, Position::UB> view_427 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3764
                                ub_to_gm_pad(view_423, view_427, 1, rn_5 * 96, 0, 0); // #3765 #3766
                                ev_hs_valid.set(); // #3767
                            }
                        }
                        q_done_5_state = q_done_carry + n_step_1; // #3771 #15344
                        xf_done_11_state = xf_done_carry_2; // #15345
                    } else {
                        const bool cmp_144 = xf_done_carry_2 < n_xf_b; // #3772
                        int32_t xf_done_10_state = 0; // #15346
                        if (cmp_144) { // #3816
                            const int32_t n_xstep_1 = Min(8, n_xf_b - xf_done_carry_2); // #3773 #3774
                            for (int32_t xi_step_1 = 0; xi_step_1 < n_xstep_1; xi_step_1 += 1) { // #15347
                                const int32_t xi_1 = xf_done_carry_2 + xi_step_1; // #3775
                                const int32_t r0_2 = xf_r_lo + (xi_1 * 32); // #3776 #3777
                                const int32_t rn_6 = Min(32, xf_r_hi - r0_2); // #3778 #3779
                                ev_s0_valid.wait(); // #3780
                                const Tensor<bfloat16_t, Position::UB> slot_202 = ub_work.slot[1]; // #3781
                                const Tensor<bfloat16_t, Position::UB> view_428 = ub_work.slot[1]; // #3782
                                const GMTensor<bfloat16_t> view_429 = x_flat[(r0_2 * 256)]; // #3785
                                gm_to_ub_pad(
                                    view_428, view_429, 1, (rn_6 * 256) * 2, 0, 0, false, 0, 4); // #3786 #16468 #3787
                                ev_s0_ready.set(); // #3788
                                ev_s0_ready.wait(); // #3789
                                ev_hs_valid.wait(); // #3790
                                const Tensor<bfloat16_t, Position::UB> slot_203 = ub_work.slot[1]; // #3791
                                const Tensor<bfloat16_t, Position::UB> view_430 = ub_work.slot[1]; // #3792
                                const Tensor<bfloat16_t, Position::UB> slot_204 = ub_work.slot[0]; // #3793
                                const Tensor<bfloat16_t, Position::UB> view_431 = ub_work.slot[0][3072]; // #3794
                                const Tensor<uint8_t, Position::UB> view_432 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #3795
                                const Tensor<uint8_t, Position::UB> view_433 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #3796
                                local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mx4_160(
                                    view_430.ptr(), view_433.ptr(), (int32_t)(rn_6)); // #3797
                                ev_s0_valid.set(); // #3798
                                ev_hs_ready.set(); // #3799
                                ev_hs_ready.wait(); // #3800
                                const GMTensor<uint8_t> view_434 = x_flat_mx4[(r0_2 * 160)]; // #3803
                                const Tensor<bfloat16_t, Position::UB> slot_205 = ub_work.slot[0]; // #3804
                                const Tensor<bfloat16_t, Position::UB> view_435 = ub_work.slot[0][3072]; // #3805
                                const Tensor<uint8_t, Position::UB> view_436 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #3806
                                const Tensor<uint8_t, Position::UB> view_437 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #3807
                                ub_to_gm_pad(view_434, view_437, 1, rn_6 * 160, 0, 0); // #3808 #3809
                                ev_hs_valid.set(); // #3810
                            }
                            xf_done_10_state = xf_done_carry_2 + n_xstep_1; // #3813 #15348
                        } else {
                            xf_done_10_state = xf_done_carry_2; // #15349
                        }
                        const int32_t xf_done_10 = (int32_t)(xf_done_10_state); // #15350
                        q_done_5_state = q_done_carry; // #15351
                        xf_done_11_state = xf_done_10; // #15352
                    }
                    const int32_t q_done_5 = (int32_t)(q_done_5_state); // #15353
                    const int32_t xf_done_11 = (int32_t)(xf_done_11_state); // #15354
                    const bool cmp_145 = has_next_w_2 != 0; // #3820
                    int32_t wave_next_sent_5_state = 0; // #15355
                    if (cmp_145) { // #3833
                        const bool cmp_146 = wave_next_sent_carry == 0; // #3821
                        int32_t wave_next_sent_4_state = 0; // #15356
                        if (cmp_146) { // #3830
                            const bool cmp_147 = q_done_5 >= nb_tot_2; // #3822
                            int32_t wave_next_sent_3_state = 0; // #15357
                            if (cmp_147) { // #3827
                                VEC_READY<PIPE_MTE3>(8); // #3823
                                wave_next_sent_3_state = 1; // #15358
                            } else {
                                wave_next_sent_3_state = wave_next_sent_carry; // #15359
                            }
                            wave_next_sent_4_state = (int32_t)(wave_next_sent_3_state); // #15360 #15361
                        } else {
                            wave_next_sent_4_state = wave_next_sent_carry; // #15362
                        }
                        wave_next_sent_5_state = (int32_t)(wave_next_sent_4_state); // #15363 #15364
                    } else {
                        wave_next_sent_5_state = wave_next_sent_carry; // #15365
                    }
                    const int32_t wave_next_sent_5 = (int32_t)(wave_next_sent_5_state); // #15366
                    WAIT_CUBE<PIPE_S>(1); // #3834
                    const bool cmp_148 = local_vm0 > 0; // #3835
                    if (cmp_148) { // #3855
                        const Tensor<bfloat16_t, Position::UB> slot_206 = ub_cv_g.get(gu_beat_v_11); // #3836
                        const Tensor<uint8_t, Position::UB> slot_207 = ub_h_q.get(h_slot_v_carry_5); // #3837
                        const Tensor<uint8_t, Position::UB> slot_208 = ub_h_sp.get(h_slot_v_carry_5); // #3838
                        const Tensor<bfloat16_t, Position::UB> sh_g_20 = ub_cv_g.get(gu_beat_v_11); // #3839
                        const Tensor<bfloat16_t, Position::UB> sh_u_20 = ub_cv_g.get(gu_beat_v_11)[8192]; // #3840
                        const Tensor<float, Position::UB> view_438 = ub_cv_g.get(gu_beat_v_11).as<float>(); // #3841
                        const Tensor<float, Position::UB> sh_g_f32_20 = ub_cv_g.get(gu_beat_v_11).as<float>(); // #3842
                        const Tensor<float, Position::UB> view_439 =
                            ub_cv_g.get(gu_beat_v_11).as<float>()[4096]; // #3843
                        const Tensor<float, Position::UB> sh_u_f32_20 =
                            ub_cv_g.get(gu_beat_v_11).as<float>()[4096]; // #3844
                        const Tensor<uint16_t, Position::UB> view_440 =
                            ub_h_q.get(h_slot_v_carry_5).as<uint16_t>(); // #3845
                        const Tensor<uint16_t, Position::UB> out_q_u16_20 =
                            ub_h_q.get(h_slot_v_carry_5).as<uint16_t>(); // #3846
                        local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_20.ptr(),
                            sh_u_20.ptr(), sh_g_f32_20.ptr(), sh_u_f32_20.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                            out_q_u16_20.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm0)); // #3847
                        const Tensor<uint32_t, Position::UB> view_441 = ub_h_s0.as<uint32_t>(); // #3848
                        const Tensor<uint32_t, Position::UB> view_442 = ub_h_s0.as<uint32_t>(); // #3849
                        const Tensor<uint32_t, Position::UB> view_443 = ub_h_s1.as<uint32_t>(); // #3850
                        const Tensor<uint32_t, Position::UB> view_444 = ub_h_s1.as<uint32_t>(); // #3851
                        const Tensor<uint32_t, Position::UB> view_445 =
                            ub_h_sp.get(h_slot_v_carry_5).as<uint32_t>(); // #3852
                        const Tensor<uint32_t, Position::UB> view_446 =
                            ub_h_sp.get(h_slot_v_carry_5).as<uint32_t>(); // #3853
                        local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zip_s4_to_s8(
                            view_442.ptr(), view_444.ptr(), view_446.ptr(), (int32_t)(local_vm0)); // #3854
                    }
                    ev_h_ready.set(); // #3856
                    const bool cmp_149 = local_vm1 > 0; // #3857
                    if (cmp_149) { // #3879
                        const Tensor<bfloat16_t, Position::UB> slot_209 = ub_cv_u.get(gu_beat_v_11); // #3858
                        const int32_t add_224 = h_slot_v_carry_5 + 1; // #3859
                        const Tensor<uint8_t, Position::UB> slot_210 = ub_h_q.get(add_224); // #3860
                        const Tensor<uint8_t, Position::UB> slot_211 = ub_h_sp.get(add_224); // #3862
                        const Tensor<bfloat16_t, Position::UB> sh_g_21 = ub_cv_u.get(gu_beat_v_11); // #3863
                        const Tensor<bfloat16_t, Position::UB> sh_u_21 = ub_cv_u.get(gu_beat_v_11)[8192]; // #3864
                        const Tensor<float, Position::UB> view_447 = ub_cv_u.get(gu_beat_v_11).as<float>(); // #3865
                        const Tensor<float, Position::UB> sh_g_f32_21 = ub_cv_u.get(gu_beat_v_11).as<float>(); // #3866
                        const Tensor<float, Position::UB> view_448 =
                            ub_cv_u.get(gu_beat_v_11).as<float>()[4096]; // #3867
                        const Tensor<float, Position::UB> sh_u_f32_21 =
                            ub_cv_u.get(gu_beat_v_11).as<float>()[4096]; // #3868
                        const Tensor<uint16_t, Position::UB> view_449 = ub_h_q.get(add_224).as<uint16_t>(); // #3869
                        const Tensor<uint16_t, Position::UB> out_q_u16_21 = ub_h_q.get(add_224).as<uint16_t>(); // #3870
                        local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_21.ptr(),
                            sh_u_21.ptr(), sh_g_f32_21.ptr(), sh_u_f32_21.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                            out_q_u16_21.ptr(), ub_h_s3.ptr(), (int32_t)(local_vm1)); // #3871
                        const Tensor<uint32_t, Position::UB> view_450 = ub_h_s2.as<uint32_t>(); // #3872
                        const Tensor<uint32_t, Position::UB> view_451 = ub_h_s2.as<uint32_t>(); // #3873
                        const Tensor<uint32_t, Position::UB> view_452 = ub_h_s3.as<uint32_t>(); // #3874
                        const Tensor<uint32_t, Position::UB> view_453 = ub_h_s3.as<uint32_t>(); // #3875
                        const Tensor<uint32_t, Position::UB> view_454 = ub_h_sp.get(add_224).as<uint32_t>(); // #3876
                        const Tensor<uint32_t, Position::UB> view_455 = ub_h_sp.get(add_224).as<uint32_t>(); // #3877
                        local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zip_s4_to_s8(
                            view_451.ptr(), view_453.ptr(), view_455.ptr(), (int32_t)(local_vm1)); // #3878
                    }
                    ev_h_ready.set(); // #3880
                    VEC_READY<PIPE_V>(1); // #3881
                    const int32_t gu_beat_v_12 = gu_beat_v_11 + 1; // #3882
                    ev_h_ready.wait(); // #3883
                    if (cmp_148) { // #3900
                        const Tensor<uint8_t, Position::UB> slot_212 = ub_h_q.get(h_slot_v_carry_5); // #3885
                        const Tensor<uint8_t, Position::UB> slot_213 = ub_h_sp.get(h_slot_v_carry_5); // #3886
                        const int32_t add_226 = h_base0 + p_sh_1; // #3887
                        const GMTensor<uint8_t> view_456 = sh_h_ws[((add_226 * 32768) + (sb_sh_row * 256))]; // #3890
                        const Tensor<uint8_t, Position::UB> view_457 = ub_h_q.get(h_slot_v_carry_5); // #3891
                        ub_to_gm_pad(view_456, view_457, 1, local_vm0 * 256, 0, 0, 4); // #3892 #3893
                        const GMTensor<uint8_t> view_458 = sh_scale_ws[((add_226 * 1024) + (sb_sh_row * 8))]; // #3896
                        const Tensor<uint8_t, Position::UB> view_459 = ub_h_sp.get(h_slot_v_carry_5); // #3897
                        ub_to_gm_pad(view_458, view_459, 1, local_vm0 * 8, 0, 0, 4); // #3898 #3899
                    }
                    ev_h_valid.set(); // #3901
                    ev_h_ready.wait(); // #3902
                    if (cmp_149) { // #3921
                        const int32_t add_229 = h_slot_v_carry_5 + 1; // #3904
                        const Tensor<uint8_t, Position::UB> slot_214 = ub_h_q.get(add_229); // #3905
                        const Tensor<uint8_t, Position::UB> slot_215 = ub_h_sp.get(add_229); // #3907
                        const int32_t add_231 = h_base1 + p_sh_1; // #3908
                        const GMTensor<uint8_t> view_460 = sh_h_ws[((add_231 * 32768) + (sb_sh_row * 256))]; // #3911
                        const Tensor<uint8_t, Position::UB> view_461 = ub_h_q.get(add_229); // #3912
                        ub_to_gm_pad(view_460, view_461, 1, local_vm1 * 256, 0, 0, 4); // #3913 #3914
                        const GMTensor<uint8_t> view_462 = sh_scale_ws[((add_231 * 1024) + (sb_sh_row * 8))]; // #3917
                        const Tensor<uint8_t, Position::UB> view_463 = ub_h_sp.get(add_229); // #3918
                        ub_to_gm_pad(view_462, view_463, 1, local_vm1 * 8, 0, 0, 4); // #3919 #3920
                    }
                    ev_h_valid.set(); // #3922
                    const int32_t h_slot_v_19 = h_slot_v_carry_5 + 2; // #3923
                    const bool cmp_152 = q_done_5 < nb_tot_2; // #3924
                    int32_t q_done_7_state = 0; // #15367
                    int32_t scat_step_9_state = 0; // #15368
                    int32_t xf_done_14_state = 0; // #15369
                    if (cmp_152) { // #4169
                        const int32_t n_step_2 = Min(8, nb_tot_2 - q_done_5); // #3925 #3926
                        for (int32_t bi_step_2 = 0; bi_step_2 < n_step_2; bi_step_2 += 1) { // #15370
                            const int32_t bi_2 = q_done_5 + bi_step_2; // #3927
                            if (bi_2 < nb_a_2) { // #3928 #4030
                                const int32_t r_off_4 = bi_2 * 4; // #3929
                                const int32_t rn_7 = Min(4, local_a_2 - r_off_4); // #3930 #3931
                                const int32_t add_234 = r_lo_a_2 + r_off_4; // #3932
                                ev_s0_valid.wait(); // #3933
                                const Tensor<bfloat16_t, Position::UB> slot_216 = ub_work.slot[1]; // #3934
                                const Tensor<bfloat16_t, Position::UB> view_464 = ub_work.slot[1]; // #3935
                                const GMTensor<bfloat16_t> view_465 = x_shared[(add_234 * 3072)]; // #3938
                                const int32_t mul_118 = rn_7 * 3072; // #3939
                                gm_to_ub_pad(view_464, view_465, 1, mul_118 * 2, 0, 0, false, 0, 4); // #16469 #3940
                                ev_s0_ready.set(); // #3941
                                ev_s0_ready.wait(); // #3942
                                ev_hs_valid.wait(); // #3943
                                const Tensor<bfloat16_t, Position::UB> slot_217 = ub_work.slot[1]; // #3944
                                const Tensor<bfloat16_t, Position::UB> slot_218 = ub_work.slot[0]; // #3945
                                const Tensor<bfloat16_t, Position::UB> view_466 = ub_work.slot[0][3072]; // #3946
                                const Tensor<uint16_t, Position::UB> view_467 =
                                    ub_work.slot[0].as<uint16_t>()[3072]; // #3947
                                const Tensor<uint16_t, Position::UB> view_468 =
                                    ub_work.slot[0].as<uint16_t>()[3072]; // #3948
                                const Tensor<bfloat16_t, Position::UB> slot_219 = ub_work.slot[0]; // #3949
                                const Tensor<bfloat16_t, Position::UB> view_469 = ub_work.slot[0][9216]; // #3950
                                const Tensor<uint8_t, Position::UB> view_470 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3951
                                const Tensor<uint8_t, Position::UB> view_471 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3952
                                const Tensor<uint8_t, Position::UB> view_472 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3953
                                local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mxfp8_256_1(slot_217.ptr(),
                                    view_468.ptr(), view_472.ptr(), (int32_t)(rn_7 * 12)); // #3954 #3955
                                ev_s0_valid.set(); // #3956
                                ev_hs_ready.set(); // #3957
                                ev_hs_ready.wait(); // #3958
                                const GMTensor<uint8_t> view_473 = x_shared_e4m3[(add_234 * 3072)]; // #3961
                                const Tensor<bfloat16_t, Position::UB> slot_220 = ub_work.slot[0]; // #3962
                                const Tensor<bfloat16_t, Position::UB> view_474 = ub_work.slot[0][3072]; // #3963
                                const Tensor<uint8_t, Position::UB> view_475 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #3964
                                const Tensor<uint8_t, Position::UB> view_476 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #3965
                                ub_to_gm_pad(view_473, view_476, 1, mul_118, 0, 0); // #3967
                                const GMTensor<uint8_t> view_477 = x_shared_scale[(add_234 * 96)]; // #3970
                                const Tensor<bfloat16_t, Position::UB> slot_221 = ub_work.slot[0]; // #3971
                                const Tensor<bfloat16_t, Position::UB> view_478 = ub_work.slot[0][9216]; // #3972
                                const Tensor<uint8_t, Position::UB> view_479 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3973
                                const Tensor<uint8_t, Position::UB> view_480 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3974
                                const Tensor<uint8_t, Position::UB> view_481 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #3975
                                ub_to_gm_pad(view_477, view_481, 1, rn_7 * 96, 0, 0); // #3976 #3977
                                ev_hs_valid.set(); // #3978
                            } else {
                                const int32_t r_off_5 = (bi_2 - nb_a_2) * 4; // #3979 #3980
                                const int32_t rn_8 = Min(4, local_b_3 - r_off_5); // #3981 #3982
                                const int32_t add_238 = r_lo_b_3 + r_off_5; // #3983
                                ev_s0_valid.wait(); // #3984
                                const Tensor<bfloat16_t, Position::UB> slot_222 = ub_work.slot[1]; // #3985
                                const Tensor<bfloat16_t, Position::UB> view_482 = ub_work.slot[1]; // #3986
                                const GMTensor<bfloat16_t> view_483 = x_shared[(add_238 * 3072)]; // #3989
                                const int32_t mul_122 = rn_8 * 3072; // #3990
                                gm_to_ub_pad(view_482, view_483, 1, mul_122 * 2, 0, 0, false, 0, 4); // #16470 #3991
                                ev_s0_ready.set(); // #3992
                                ev_s0_ready.wait(); // #3993
                                ev_hs_valid.wait(); // #3994
                                const Tensor<bfloat16_t, Position::UB> slot_223 = ub_work.slot[1]; // #3995
                                const Tensor<bfloat16_t, Position::UB> slot_224 = ub_work.slot[0]; // #3996
                                const Tensor<bfloat16_t, Position::UB> view_484 = ub_work.slot[0][3072]; // #3997
                                const Tensor<uint16_t, Position::UB> view_485 =
                                    ub_work.slot[0].as<uint16_t>()[3072]; // #3998
                                const Tensor<uint16_t, Position::UB> view_486 =
                                    ub_work.slot[0].as<uint16_t>()[3072]; // #3999
                                const Tensor<bfloat16_t, Position::UB> slot_225 = ub_work.slot[0]; // #4000
                                const Tensor<bfloat16_t, Position::UB> view_487 = ub_work.slot[0][9216]; // #4001
                                const Tensor<uint8_t, Position::UB> view_488 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4002
                                const Tensor<uint8_t, Position::UB> view_489 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4003
                                const Tensor<uint8_t, Position::UB> view_490 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4004
                                local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mxfp8_256_1(slot_223.ptr(),
                                    view_486.ptr(), view_490.ptr(), (int32_t)(rn_8 * 12)); // #4005 #4006
                                ev_s0_valid.set(); // #4007
                                ev_hs_ready.set(); // #4008
                                ev_hs_ready.wait(); // #4009
                                const GMTensor<uint8_t> view_491 = x_shared_e4m3[(add_238 * 3072)]; // #4012
                                const Tensor<bfloat16_t, Position::UB> slot_226 = ub_work.slot[0]; // #4013
                                const Tensor<bfloat16_t, Position::UB> view_492 = ub_work.slot[0][3072]; // #4014
                                const Tensor<uint8_t, Position::UB> view_493 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #4015
                                const Tensor<uint8_t, Position::UB> view_494 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #4016
                                ub_to_gm_pad(view_491, view_494, 1, mul_122, 0, 0); // #4018
                                const GMTensor<uint8_t> view_495 = x_shared_scale[(add_238 * 96)]; // #4021
                                const Tensor<bfloat16_t, Position::UB> slot_227 = ub_work.slot[0]; // #4022
                                const Tensor<bfloat16_t, Position::UB> view_496 = ub_work.slot[0][9216]; // #4023
                                const Tensor<uint8_t, Position::UB> view_497 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4024
                                const Tensor<uint8_t, Position::UB> view_498 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4025
                                const Tensor<uint8_t, Position::UB> view_499 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4026
                                ub_to_gm_pad(view_495, view_499, 1, rn_8 * 96, 0, 0); // #4027 #4028
                                ev_hs_valid.set(); // #4029
                            }
                        }
                        q_done_7_state = q_done_5 + n_step_2; // #4033 #15371
                        scat_step_9_state = scat_step_carry_2; // #15372
                        xf_done_14_state = xf_done_11; // #15373
                    } else {
                        const bool cmp_154 = xf_done_11 < n_xf_b; // #4034
                        int32_t scat_step_8_state = 0; // #15374
                        int32_t xf_done_13_state = 0; // #15375
                        if (cmp_154) { // #4166
                            const int32_t n_xstep_2 = Min(8, n_xf_b - xf_done_11); // #4035 #4036
                            for (int32_t xi_step_2 = 0; xi_step_2 < n_xstep_2; xi_step_2 += 1) { // #15376
                                const int32_t xi_2 = xf_done_11 + xi_step_2; // #4037
                                const int32_t r0_3 = xf_r_lo + (xi_2 * 32); // #4038 #4039
                                const int32_t rn_9 = Min(32, xf_r_hi - r0_3); // #4040 #4041
                                ev_s0_valid.wait(); // #4042
                                const Tensor<bfloat16_t, Position::UB> slot_228 = ub_work.slot[1]; // #4043
                                const Tensor<bfloat16_t, Position::UB> view_500 = ub_work.slot[1]; // #4044
                                const GMTensor<bfloat16_t> view_501 = x_flat[(r0_3 * 256)]; // #4047
                                gm_to_ub_pad(
                                    view_500, view_501, 1, (rn_9 * 256) * 2, 0, 0, false, 0, 4); // #4048 #16471 #4049
                                ev_s0_ready.set(); // #4050
                                ev_s0_ready.wait(); // #4051
                                ev_hs_valid.wait(); // #4052
                                const Tensor<bfloat16_t, Position::UB> slot_229 = ub_work.slot[1]; // #4053
                                const Tensor<bfloat16_t, Position::UB> view_502 = ub_work.slot[1]; // #4054
                                const Tensor<bfloat16_t, Position::UB> slot_230 = ub_work.slot[0]; // #4055
                                const Tensor<bfloat16_t, Position::UB> view_503 = ub_work.slot[0][3072]; // #4056
                                const Tensor<uint8_t, Position::UB> view_504 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #4057
                                const Tensor<uint8_t, Position::UB> view_505 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #4058
                                local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mx4_160(
                                    view_502.ptr(), view_505.ptr(), (int32_t)(rn_9)); // #4059
                                ev_s0_valid.set(); // #4060
                                ev_hs_ready.set(); // #4061
                                ev_hs_ready.wait(); // #4062
                                const GMTensor<uint8_t> view_506 = x_flat_mx4[(r0_3 * 160)]; // #4065
                                const Tensor<bfloat16_t, Position::UB> slot_231 = ub_work.slot[0]; // #4066
                                const Tensor<bfloat16_t, Position::UB> view_507 = ub_work.slot[0][3072]; // #4067
                                const Tensor<uint8_t, Position::UB> view_508 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #4068
                                const Tensor<uint8_t, Position::UB> view_509 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #4069
                                ub_to_gm_pad(view_506, view_509, 1, rn_9 * 160, 0, 0); // #4070 #4071
                                ev_hs_valid.set(); // #4072
                            }
                            const int32_t xf_done_12 = xf_done_11 + n_xstep_2; // #4075
                            scat_step_8_state = scat_step_carry_2; // #15377
                            xf_done_13_state = xf_done_12; // #15378
                        } else {
                            const bool cmp_155 = scat_step_carry_2 == 0; // #4076
                            int32_t scat_step_7_state = 0; // #15379
                            if (cmp_155) { // #4163
                                simt::launch<local_moe_ffn_mixed_w4a4_w8a8_detail::simt_mx_route_sched>(256,
                                    expert_counts.ptr(), expert_offsets.ptr(), tile_base_ws.ptr(), tile_sched.ptr(),
                                    (int32_t)(vid), (int32_t)(V), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
                                    (int32_t)(T_cap)); // #4115
                                scat_step_7_state = 1; // #15380
                            } else {
                                const bool cmp_156 = scat_step_carry_2 <= H; // #4117
                                int32_t scat_step_6_state = 0; // #15381
                                if (cmp_156) { // #4160
                                    simt::launch<local_moe_ffn_mixed_w4a4_w8a8_detail::simt_mx_route_scatter_head>(256,
                                        topk_indices.ptr(), core_base.ptr(), expert_offsets.ptr(),
                                        row_to_sorted_pos.ptr(), sorted_token_row.ptr(), route_ub.ptr(), (int32_t)(vid),
                                        (int32_t)(V), (int32_t)(scat_step_carry_2 - 1), (int32_t)(H),
                                        (int32_t)(E_per_h), (int32_t)(Eh_pad), (int32_t)(S_six), (int32_t)(S_pad_six),
                                        (int32_t)(r_s_lo), (int32_t)(n_route_elems), (int32_t)(VH),
                                        (int32_t)(N_cap)); // #4118 #4156
                                    scat_step_6_state = scat_step_carry_2 + 1; // #4157 #15382
                                } else {
                                    scat_step_6_state = scat_step_carry_2; // #15383
                                }
                                scat_step_7_state = (int32_t)(scat_step_6_state); // #15384 #15385
                            }
                            scat_step_8_state = (int32_t)(scat_step_7_state); // #15386 #15387
                            xf_done_13_state = xf_done_11; // #15388
                        }
                        const int32_t scat_step_8 = (int32_t)(scat_step_8_state); // #15389
                        const int32_t xf_done_13 = (int32_t)(xf_done_13_state); // #15390
                        q_done_7_state = q_done_5; // #15391
                        scat_step_9_state = scat_step_8; // #15392
                        xf_done_14_state = xf_done_13; // #15393
                    }
                    const int32_t q_done_7 = (int32_t)(q_done_7_state); // #15394
                    const int32_t scat_step_9 = (int32_t)(scat_step_9_state); // #15395
                    const int32_t xf_done_14 = (int32_t)(xf_done_14_state); // #15396
                    const bool cmp_157 = has_next_w_2 != 0; // #4170
                    int32_t wave_next_sent_9_state = 0; // #15397
                    if (cmp_157) { // #4183
                        const bool cmp_158 = wave_next_sent_5 == 0; // #4171
                        int32_t wave_next_sent_8_state = 0; // #15398
                        if (cmp_158) { // #4180
                            const bool cmp_159 = q_done_7 >= nb_tot_2; // #4172
                            int32_t wave_next_sent_7_state = 0; // #15399
                            if (cmp_159) { // #4177
                                VEC_READY<PIPE_MTE3>(8); // #4173
                                wave_next_sent_7_state = 1; // #15400
                            } else {
                                wave_next_sent_7_state = wave_next_sent_5; // #15401
                            }
                            wave_next_sent_8_state = (int32_t)(wave_next_sent_7_state); // #15402 #15403
                        } else {
                            wave_next_sent_8_state = wave_next_sent_5; // #15404
                        }
                        wave_next_sent_9_state = (int32_t)(wave_next_sent_8_state); // #15405 #15406
                    } else {
                        wave_next_sent_9_state = wave_next_sent_5; // #15407
                    }
                    const int32_t wave_next_sent_9 = (int32_t)(wave_next_sent_9_state); // #15408
                    gu_beat_v_13_state = gu_beat_v_12; // #15409
                    h_slot_v_20_state = h_slot_v_19; // #15410
                    q_done_8_state = q_done_7; // #15411
                    scat_step_10_state = scat_step_9; // #15412
                    wave_next_sent_10_state = wave_next_sent_9; // #15413
                    xf_done_15_state = xf_done_14; // #15414
                }
                const int32_t gu_beat_v_13 = (int32_t)(gu_beat_v_13_state); // #15416
                const int32_t h_slot_v_20 = (int32_t)(h_slot_v_20_state); // #15417
                const int32_t q_done_8 = (int32_t)(q_done_8_state); // #15418
                const int32_t scat_step_10 = (int32_t)(scat_step_10_state); // #15419
                const int32_t wave_next_sent_10 = (int32_t)(wave_next_sent_10_state); // #15420
                const int32_t xf_done_15 = (int32_t)(xf_done_15_state); // #15421
                gu_beat_v_17_state = gu_beat_v_13; // #15422
                h_slot_v_24_state = h_slot_v_20; // #15423
                q_done_13_state = q_done_8; // #15424
                scat_step_20_state = scat_step_10; // #15425
                wave_next_sent_17_state = wave_next_sent_10; // #15426
                xf_done_21_state = xf_done_15; // #15427
            } else {
                const int32_t m_end_1 = (m0_idx_12 + 1) + has_m1_15; // #4186 #4187
                int32_t gu_beat_v_16_state = gu_beat_v_carry_2; // #15428
                int32_t h_slot_v_23_state = h_slot_v_carry_4; // #15429
                int32_t q_done_12_state = q_done_3; // #15430
                int32_t scat_step_19_state = scat_step_carry_1; // #15431
                int32_t wave_next_sent_16_state = wave_next_sent_1; // #15432
                int32_t xf_done_20_state = xf_done_carry_1; // #15433
                for (int32_t m_idx_1 = m0_idx_12; m_idx_1 < m_end_1; m_idx_1 += 1) { // #15547
                    const int32_t gu_beat_v_carry_4 = (int32_t)(gu_beat_v_16_state); // #15434
                    const int32_t h_slot_v_carry_6 = (int32_t)(h_slot_v_23_state); // #15435
                    const int32_t q_done_carry_1 = (int32_t)(q_done_12_state); // #15436
                    const int32_t scat_step_carry_3 = (int32_t)(scat_step_19_state); // #15437
                    const int32_t wave_next_sent_carry_1 = (int32_t)(wave_next_sent_16_state); // #15438
                    const int32_t xf_done_carry_3 = (int32_t)(xf_done_20_state); // #15439
                    const int32_t sh_tid_12 = ((G - 1) - gid) + (m_idx_1 * G); // #4188 #4189 #4190 #4191
                    const bool cmp_160 = sh_tid_12 < t0_sh; // #4192
                    int32_t vm_64_state = 0; // #15442
                    if (cmp_160) { // #4221
                        const int32_t row_start_60 = sh_tid_12 * 128; // #4194
                        vm_64_state = Min(128, M0 - row_start_60); // #4195 #4196 #15445
                    } else {
                        const bool cmp_161 = sh_tid_12 < (t0_sh + t1_sh); // #4197 #4198
                        int32_t vm_63_state = 0; // #15448
                        if (cmp_161) { // #4218
                            const int32_t local_t_24 = sh_tid_12 - t0_sh; // #4200
                            const int32_t row_start_61 = M0 + (local_t_24 * 128); // #4201 #4202
                            vm_63_state = Min(128, (M0 + M1) - row_start_61); // #4203 #4204 #4205 #15451
                        } else {
                            const int32_t local_t_25 = (sh_tid_12 - t0_sh) - t1_sh; // #4207 #4208
                            const int32_t add_247 = M0 + M1; // #4209
                            const int32_t row_start_62 = add_247 + (local_t_25 * 128); // #4210 #4211
                            vm_63_state = Min(128, (add_247 + M2) - row_start_62); // #4213 #4214 #4215 #15454
                        }
                        vm_64_state = (int32_t)(vm_63_state); // #15457 #15460
                    }
                    const int32_t vm_64 = (int32_t)(vm_64_state); // #15461
                    const int32_t local_vm_sh = Min(64, Max(vm_64 - sb_sh_row, 0)); // #4222 #4223 #4224
                    const int32_t h_base = ((gid * M_max) + m_idx_1) * n_sh_h_chunks; // #4225 #4226 #4227
                    const bool cmp_162 = w_sh_1 == 0; // #4229
                    int32_t p_start_s_2_state = 0; // #15462
                    if (cmp_162) { // #4236
                        const bool cmp_163 = m_idx_1 == m0_idx_12; // #4230
                        int32_t p_start_s_1_state = 0; // #15463
                        if (cmp_163) { // #4233
                            p_start_s_1_state = p0_done_13; // #15464
                        } else {
                            p_start_s_1_state = 0; // #15465
                        }
                        p_start_s_2_state = (int32_t)(p_start_s_1_state); // #15466 #15467
                    } else {
                        p_start_s_2_state = 0; // #15468
                    }
                    const int32_t p_start_s_2 = (int32_t)(p_start_s_2_state); // #15469
                    int32_t gu_beat_v_15_state = gu_beat_v_carry_4; // #15470
                    int32_t h_slot_v_22_state = h_slot_v_carry_6; // #15471
                    int32_t q_done_11_state = q_done_carry_1; // #15472
                    int32_t scat_step_18_state = scat_step_carry_3; // #15473
                    int32_t wave_next_sent_15_state = wave_next_sent_carry_1; // #15474
                    int32_t xf_done_19_state = xf_done_carry_3; // #15475
                    for (int32_t p_sh_2 = p_start_s_2; p_sh_2 < n_sh_h_chunks; p_sh_2 += 1) { // #15534
                        const int32_t gu_beat_v_carry_5 = (int32_t)(gu_beat_v_15_state); // #15476
                        const int32_t h_slot_v_carry_7 = (int32_t)(h_slot_v_22_state); // #15477
                        const int32_t q_done_carry_2 = (int32_t)(q_done_11_state); // #15478
                        const int32_t scat_step_carry_4 = (int32_t)(scat_step_18_state); // #15479
                        const int32_t wave_next_sent_carry_2 = (int32_t)(wave_next_sent_15_state); // #15480
                        const int32_t xf_done_carry_4 = (int32_t)(xf_done_19_state); // #15481
                        WAIT_CUBE<PIPE_S>(1); // #4237
                        ev_h_valid.wait(); // #4238
                        const bool cmp_164 = local_vm_sh > 0; // #4239
                        if (cmp_164) { // #4270
                            const Tensor<bfloat16_t, Position::UB> slot_232 = ub_cv_g.get(gu_beat_v_carry_5); // #4240
                            const Tensor<uint8_t, Position::UB> slot_233 = ub_h_q.get(h_slot_v_carry_7); // #4241
                            const Tensor<bfloat16_t, Position::UB> sh_g_22 = ub_cv_g.get(gu_beat_v_carry_5); // #4242
                            const Tensor<bfloat16_t, Position::UB> sh_u_22 =
                                ub_cv_g.get(gu_beat_v_carry_5)[8192]; // #4243
                            const Tensor<float, Position::UB> view_510 =
                                ub_cv_g.get(gu_beat_v_carry_5).as<float>(); // #4244
                            const Tensor<float, Position::UB> sh_g_f32_22 =
                                ub_cv_g.get(gu_beat_v_carry_5).as<float>(); // #4245
                            const Tensor<float, Position::UB> view_511 =
                                ub_cv_g.get(gu_beat_v_carry_5).as<float>()[4096]; // #4246
                            const Tensor<float, Position::UB> sh_u_f32_22 =
                                ub_cv_g.get(gu_beat_v_carry_5).as<float>()[4096]; // #4247
                            const Tensor<uint16_t, Position::UB> view_512 =
                                ub_h_q.get(h_slot_v_carry_7).as<uint16_t>(); // #4248
                            const Tensor<uint16_t, Position::UB> out_q_u16_22 =
                                ub_h_q.get(h_slot_v_carry_7).as<uint16_t>(); // #4249
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half(sh_g_22.ptr(),
                                sh_u_22.ptr(), sh_g_f32_22.ptr(), sh_u_f32_22.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_22.ptr(), ub_h_s0.ptr(), (int32_t)(local_vm_sh)); // #4250
                            const Tensor<bfloat16_t, Position::UB> slot_234 = ub_cv_u.get(gu_beat_v_carry_5); // #4251
                            const Tensor<uint8_t, Position::UB> slot_235 = ub_h_q.get(h_slot_v_carry_7); // #4252
                            const Tensor<uint8_t, Position::UB> slot_236 = ub_h_sp.get(h_slot_v_carry_7); // #4253
                            const Tensor<bfloat16_t, Position::UB> sh_g_23 = ub_cv_u.get(gu_beat_v_carry_5); // #4254
                            const Tensor<bfloat16_t, Position::UB> sh_u_23 =
                                ub_cv_u.get(gu_beat_v_carry_5)[8192]; // #4255
                            const Tensor<float, Position::UB> view_513 =
                                ub_cv_u.get(gu_beat_v_carry_5).as<float>(); // #4256
                            const Tensor<float, Position::UB> sh_g_f32_23 =
                                ub_cv_u.get(gu_beat_v_carry_5).as<float>(); // #4257
                            const Tensor<float, Position::UB> view_514 =
                                ub_cv_u.get(gu_beat_v_carry_5).as<float>()[4096]; // #4258
                            const Tensor<float, Position::UB> sh_u_f32_23 =
                                ub_cv_u.get(gu_beat_v_carry_5).as<float>()[4096]; // #4259
                            const Tensor<uint16_t, Position::UB> view_515 =
                                ub_h_q.get(h_slot_v_carry_7).as<uint16_t>(); // #4260
                            const Tensor<uint16_t, Position::UB> out_q_u16_23 =
                                ub_h_q.get(h_slot_v_carry_7).as<uint16_t>(); // #4261
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp8_64_pair_half_1(sh_g_23.ptr(),
                                sh_u_23.ptr(), sh_g_f32_23.ptr(), sh_u_f32_23.ptr(), sh_cg_ub.ptr(), sh_inv_ub.ptr(),
                                out_q_u16_23.ptr(), ub_h_s1.ptr(), (int32_t)(local_vm_sh)); // #4262
                            const Tensor<uint32_t, Position::UB> view_516 = ub_h_s0.as<uint32_t>(); // #4263
                            const Tensor<uint32_t, Position::UB> view_517 = ub_h_s0.as<uint32_t>(); // #4264
                            const Tensor<uint32_t, Position::UB> view_518 = ub_h_s1.as<uint32_t>(); // #4265
                            const Tensor<uint32_t, Position::UB> view_519 = ub_h_s1.as<uint32_t>(); // #4266
                            const Tensor<uint32_t, Position::UB> view_520 =
                                ub_h_sp.get(h_slot_v_carry_7).as<uint32_t>(); // #4267
                            const Tensor<uint32_t, Position::UB> view_521 =
                                ub_h_sp.get(h_slot_v_carry_7).as<uint32_t>(); // #4268
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zip_s4_to_s8(
                                view_517.ptr(), view_519.ptr(), view_521.ptr(), (int32_t)(local_vm_sh)); // #4269
                        }
                        ev_h_ready.set(); // #4271
                        VEC_READY<PIPE_V>(1); // #4272
                        const int32_t gu_beat_v_14 = gu_beat_v_carry_5 + 1; // #4273
                        ev_h_ready.wait(); // #4274
                        if (cmp_164) { // #4291
                            const Tensor<uint8_t, Position::UB> slot_237 = ub_h_q.get(h_slot_v_carry_7); // #4276
                            const Tensor<uint8_t, Position::UB> slot_238 = ub_h_sp.get(h_slot_v_carry_7); // #4277
                            const int32_t add_251 = h_base + p_sh_2; // #4278
                            const GMTensor<uint8_t> view_522 =
                                sh_h_ws[((add_251 * 32768) + (sb_sh_row * 256))]; // #4281
                            const Tensor<uint8_t, Position::UB> view_523 = ub_h_q.get(h_slot_v_carry_7); // #4282
                            ub_to_gm_pad(view_522, view_523, 1, local_vm_sh * 256, 0, 0, 4); // #4283 #4284
                            const GMTensor<uint8_t> view_524 =
                                sh_scale_ws[((add_251 * 1024) + (sb_sh_row * 8))]; // #4287
                            const Tensor<uint8_t, Position::UB> view_525 = ub_h_sp.get(h_slot_v_carry_7); // #4288
                            ub_to_gm_pad(view_524, view_525, 1, local_vm_sh * 8, 0, 0, 4); // #4289 #4290
                        }
                        ev_h_valid.set(); // #4292
                        const int32_t h_slot_v_21 = h_slot_v_carry_7 + 1; // #4293
                        const int32_t and_2 = p_sh_2 & 1; // #4294
                        const bool cmp_166 = q_done_carry_2 < nb_tot_2; // #4295
                        int32_t q_done_10_state = 0; // #15482
                        int32_t scat_step_17_state = 0; // #15483
                        int32_t xf_done_18_state = 0; // #15484
                        if (cmp_166) { // #4469
                            const int32_t n_step_3 = Min(8, nb_tot_2 - q_done_carry_2); // #4296 #4297
                            for (int32_t bi_step_3 = 0; bi_step_3 < n_step_3; bi_step_3 += 1) { // #15485
                                const int32_t bi_3 = q_done_carry_2 + bi_step_3; // #4298
                                if (bi_3 < nb_a_2) { // #4299 #4401
                                    const int32_t r_off_6 = bi_3 * 4; // #4300
                                    const int32_t rn_10 = Min(4, local_a_2 - r_off_6); // #4301 #4302
                                    const int32_t add_254 = r_lo_a_2 + r_off_6; // #4303
                                    ev_s0_valid.wait(); // #4304
                                    const Tensor<bfloat16_t, Position::UB> slot_239 = ub_work.slot[1]; // #4305
                                    const Tensor<bfloat16_t, Position::UB> view_526 = ub_work.slot[1]; // #4306
                                    const GMTensor<bfloat16_t> view_527 = x_shared[(add_254 * 3072)]; // #4309
                                    const int32_t mul_135 = rn_10 * 3072; // #4310
                                    gm_to_ub_pad(view_526, view_527, 1, mul_135 * 2, 0, 0, false, 0, 4); // #16472 #4311
                                    ev_s0_ready.set(); // #4312
                                    ev_s0_ready.wait(); // #4313
                                    ev_hs_valid.wait(); // #4314
                                    const Tensor<bfloat16_t, Position::UB> slot_240 = ub_work.slot[1]; // #4315
                                    const Tensor<bfloat16_t, Position::UB> slot_241 = ub_work.slot[0]; // #4316
                                    const Tensor<bfloat16_t, Position::UB> view_528 = ub_work.slot[0][3072]; // #4317
                                    const Tensor<uint16_t, Position::UB> view_529 =
                                        ub_work.slot[0].as<uint16_t>()[3072]; // #4318
                                    const Tensor<uint16_t, Position::UB> view_530 =
                                        ub_work.slot[0].as<uint16_t>()[3072]; // #4319
                                    const Tensor<bfloat16_t, Position::UB> slot_242 = ub_work.slot[0]; // #4320
                                    const Tensor<bfloat16_t, Position::UB> view_531 = ub_work.slot[0][9216]; // #4321
                                    const Tensor<uint8_t, Position::UB> view_532 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #4322
                                    const Tensor<uint8_t, Position::UB> view_533 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #4323
                                    const Tensor<uint8_t, Position::UB> view_534 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #4324
                                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mxfp8_256_1(
                                        slot_240.ptr(), view_530.ptr(), view_534.ptr(),
                                        (int32_t)(rn_10 * 12)); // #4325 #4326
                                    ev_s0_valid.set(); // #4327
                                    ev_hs_ready.set(); // #4328
                                    ev_hs_ready.wait(); // #4329
                                    const GMTensor<uint8_t> view_535 = x_shared_e4m3[(add_254 * 3072)]; // #4332
                                    const Tensor<bfloat16_t, Position::UB> slot_243 = ub_work.slot[0]; // #4333
                                    const Tensor<bfloat16_t, Position::UB> view_536 = ub_work.slot[0][3072]; // #4334
                                    const Tensor<uint8_t, Position::UB> view_537 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #4335
                                    const Tensor<uint8_t, Position::UB> view_538 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #4336
                                    ub_to_gm_pad(view_535, view_538, 1, mul_135, 0, 0); // #4338
                                    const GMTensor<uint8_t> view_539 = x_shared_scale[(add_254 * 96)]; // #4341
                                    const Tensor<bfloat16_t, Position::UB> slot_244 = ub_work.slot[0]; // #4342
                                    const Tensor<bfloat16_t, Position::UB> view_540 = ub_work.slot[0][9216]; // #4343
                                    const Tensor<uint8_t, Position::UB> view_541 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #4344
                                    const Tensor<uint8_t, Position::UB> view_542 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #4345
                                    const Tensor<uint8_t, Position::UB> view_543 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #4346
                                    ub_to_gm_pad(view_539, view_543, 1, rn_10 * 96, 0, 0); // #4347 #4348
                                    ev_hs_valid.set(); // #4349
                                } else {
                                    const int32_t r_off_7 = (bi_3 - nb_a_2) * 4; // #4350 #4351
                                    const int32_t rn_11 = Min(4, local_b_3 - r_off_7); // #4352 #4353
                                    const int32_t add_258 = r_lo_b_3 + r_off_7; // #4354
                                    ev_s0_valid.wait(); // #4355
                                    const Tensor<bfloat16_t, Position::UB> slot_245 = ub_work.slot[1]; // #4356
                                    const Tensor<bfloat16_t, Position::UB> view_544 = ub_work.slot[1]; // #4357
                                    const GMTensor<bfloat16_t> view_545 = x_shared[(add_258 * 3072)]; // #4360
                                    const int32_t mul_139 = rn_11 * 3072; // #4361
                                    gm_to_ub_pad(view_544, view_545, 1, mul_139 * 2, 0, 0, false, 0, 4); // #16473 #4362
                                    ev_s0_ready.set(); // #4363
                                    ev_s0_ready.wait(); // #4364
                                    ev_hs_valid.wait(); // #4365
                                    const Tensor<bfloat16_t, Position::UB> slot_246 = ub_work.slot[1]; // #4366
                                    const Tensor<bfloat16_t, Position::UB> slot_247 = ub_work.slot[0]; // #4367
                                    const Tensor<bfloat16_t, Position::UB> view_546 = ub_work.slot[0][3072]; // #4368
                                    const Tensor<uint16_t, Position::UB> view_547 =
                                        ub_work.slot[0].as<uint16_t>()[3072]; // #4369
                                    const Tensor<uint16_t, Position::UB> view_548 =
                                        ub_work.slot[0].as<uint16_t>()[3072]; // #4370
                                    const Tensor<bfloat16_t, Position::UB> slot_248 = ub_work.slot[0]; // #4371
                                    const Tensor<bfloat16_t, Position::UB> view_549 = ub_work.slot[0][9216]; // #4372
                                    const Tensor<uint8_t, Position::UB> view_550 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #4373
                                    const Tensor<uint8_t, Position::UB> view_551 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #4374
                                    const Tensor<uint8_t, Position::UB> view_552 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #4375
                                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mxfp8_256_1(
                                        slot_246.ptr(), view_548.ptr(), view_552.ptr(),
                                        (int32_t)(rn_11 * 12)); // #4376 #4377
                                    ev_s0_valid.set(); // #4378
                                    ev_hs_ready.set(); // #4379
                                    ev_hs_ready.wait(); // #4380
                                    const GMTensor<uint8_t> view_553 = x_shared_e4m3[(add_258 * 3072)]; // #4383
                                    const Tensor<bfloat16_t, Position::UB> slot_249 = ub_work.slot[0]; // #4384
                                    const Tensor<bfloat16_t, Position::UB> view_554 = ub_work.slot[0][3072]; // #4385
                                    const Tensor<uint8_t, Position::UB> view_555 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #4386
                                    const Tensor<uint8_t, Position::UB> view_556 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #4387
                                    ub_to_gm_pad(view_553, view_556, 1, mul_139, 0, 0); // #4389
                                    const GMTensor<uint8_t> view_557 = x_shared_scale[(add_258 * 96)]; // #4392
                                    const Tensor<bfloat16_t, Position::UB> slot_250 = ub_work.slot[0]; // #4393
                                    const Tensor<bfloat16_t, Position::UB> view_558 = ub_work.slot[0][9216]; // #4394
                                    const Tensor<uint8_t, Position::UB> view_559 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #4395
                                    const Tensor<uint8_t, Position::UB> view_560 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #4396
                                    const Tensor<uint8_t, Position::UB> view_561 =
                                        ub_work.slot[0].as<uint8_t>()[18432]; // #4397
                                    ub_to_gm_pad(view_557, view_561, 1, rn_11 * 96, 0, 0); // #4398 #4399
                                    ev_hs_valid.set(); // #4400
                                }
                            }
                            q_done_10_state = q_done_carry_2 + n_step_3; // #4404 #15486
                            scat_step_17_state = scat_step_carry_4; // #15487
                            xf_done_18_state = xf_done_carry_4; // #15488
                        } else {
                            const bool cmp_168 = xf_done_carry_4 < n_xf_b; // #4405
                            int32_t scat_step_16_state = 0; // #15489
                            int32_t xf_done_17_state = 0; // #15490
                            if (cmp_168) { // #4466
                                const int32_t n_xstep_3 = Min(8, n_xf_b - xf_done_carry_4); // #4406 #4407
                                for (int32_t xi_step_3 = 0; xi_step_3 < n_xstep_3; xi_step_3 += 1) { // #15491
                                    const int32_t xi_3 = xf_done_carry_4 + xi_step_3; // #4408
                                    const int32_t r0_4 = xf_r_lo + (xi_3 * 32); // #4409 #4410
                                    const int32_t rn_12 = Min(32, xf_r_hi - r0_4); // #4411 #4412
                                    ev_s0_valid.wait(); // #4413
                                    const Tensor<bfloat16_t, Position::UB> slot_251 = ub_work.slot[1]; // #4414
                                    const Tensor<bfloat16_t, Position::UB> view_562 = ub_work.slot[1]; // #4415
                                    const GMTensor<bfloat16_t> view_563 = x_flat[(r0_4 * 256)]; // #4418
                                    gm_to_ub_pad(view_562, view_563, 1, (rn_12 * 256) * 2, 0, 0, false, 0,
                                        4); // #4419 #16474 #4420
                                    ev_s0_ready.set(); // #4421
                                    ev_s0_ready.wait(); // #4422
                                    ev_hs_valid.wait(); // #4423
                                    const Tensor<bfloat16_t, Position::UB> slot_252 = ub_work.slot[1]; // #4424
                                    const Tensor<bfloat16_t, Position::UB> view_564 = ub_work.slot[1]; // #4425
                                    const Tensor<bfloat16_t, Position::UB> slot_253 = ub_work.slot[0]; // #4426
                                    const Tensor<bfloat16_t, Position::UB> view_565 = ub_work.slot[0][3072]; // #4427
                                    const Tensor<uint8_t, Position::UB> view_566 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #4428
                                    const Tensor<uint8_t, Position::UB> view_567 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #4429
                                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mx4_160(
                                        view_564.ptr(), view_567.ptr(), (int32_t)(rn_12)); // #4430
                                    ev_s0_valid.set(); // #4431
                                    ev_hs_ready.set(); // #4432
                                    ev_hs_ready.wait(); // #4433
                                    const GMTensor<uint8_t> view_568 = x_flat_mx4[(r0_4 * 160)]; // #4436
                                    const Tensor<bfloat16_t, Position::UB> slot_254 = ub_work.slot[0]; // #4437
                                    const Tensor<bfloat16_t, Position::UB> view_569 = ub_work.slot[0][3072]; // #4438
                                    const Tensor<uint8_t, Position::UB> view_570 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #4439
                                    const Tensor<uint8_t, Position::UB> view_571 =
                                        ub_work.slot[0].as<uint8_t>()[6144]; // #4440
                                    ub_to_gm_pad(view_568, view_571, 1, rn_12 * 160, 0, 0); // #4441 #4442
                                    ev_hs_valid.set(); // #4443
                                }
                                const int32_t xf_done_16 = xf_done_carry_4 + n_xstep_3; // #4446
                                scat_step_16_state = scat_step_carry_4; // #15492
                                xf_done_17_state = xf_done_16; // #15493
                            } else {
                                const bool cmp_169 = and_2 != 0; // #4447
                                int32_t scat_step_15_state = 0; // #15494
                                if (cmp_169) { // #4463
                                    const bool cmp_170 = scat_step_carry_4 == 0; // #4448
                                    int32_t scat_step_14_state = 0; // #15495
                                    if (cmp_170) { // #4460
                                        simt::launch<local_moe_ffn_mixed_w4a4_w8a8_detail::simt_mx_route_sched>(256,
                                            expert_counts.ptr(), expert_offsets.ptr(), tile_base_ws.ptr(),
                                            tile_sched.ptr(), (int32_t)(vid), (int32_t)(V), (int32_t)(H),
                                            (int32_t)(E_per_h), (int32_t)(Eh_pad), (int32_t)(T_cap)); // #4449
                                        scat_step_14_state = 1; // #15496
                                    } else {
                                        const bool cmp_171 = scat_step_carry_4 <= H; // #4451
                                        int32_t scat_step_13_state = 0; // #15497
                                        if (cmp_171) { // #4457
                                            simt::launch<
                                                local_moe_ffn_mixed_w4a4_w8a8_detail::simt_mx_route_scatter_head>(256,
                                                topk_indices.ptr(), core_base.ptr(), expert_offsets.ptr(),
                                                row_to_sorted_pos.ptr(), sorted_token_row.ptr(), route_ub.ptr(),
                                                (int32_t)(vid), (int32_t)(V), (int32_t)(scat_step_carry_4 - 1),
                                                (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad), (int32_t)(S_six),
                                                (int32_t)(S_pad_six), (int32_t)(r_s_lo), (int32_t)(n_route_elems),
                                                (int32_t)(VH), (int32_t)(N_cap)); // #4452 #4453
                                            scat_step_13_state = scat_step_carry_4 + 1; // #4454 #15498
                                        } else {
                                            scat_step_13_state = scat_step_carry_4; // #15499
                                        }
                                        scat_step_14_state = (int32_t)(scat_step_13_state); // #15500 #15501
                                    }
                                    scat_step_15_state = (int32_t)(scat_step_14_state); // #15502 #15503
                                } else {
                                    scat_step_15_state = scat_step_carry_4; // #15504
                                }
                                scat_step_16_state = (int32_t)(scat_step_15_state); // #15505 #15506
                                xf_done_17_state = xf_done_carry_4; // #15507
                            }
                            const int32_t scat_step_16 = (int32_t)(scat_step_16_state); // #15508
                            const int32_t xf_done_17 = (int32_t)(xf_done_17_state); // #15509
                            q_done_10_state = q_done_carry_2; // #15510
                            scat_step_17_state = scat_step_16; // #15511
                            xf_done_18_state = xf_done_17; // #15512
                        }
                        const int32_t q_done_10 = (int32_t)(q_done_10_state); // #15513
                        const int32_t scat_step_17 = (int32_t)(scat_step_17_state); // #15514
                        const int32_t xf_done_18 = (int32_t)(xf_done_18_state); // #15515
                        const bool cmp_172 = has_next_w_2 != 0; // #4470
                        int32_t wave_next_sent_14_state = 0; // #15516
                        if (cmp_172) { // #4483
                            const bool cmp_173 = wave_next_sent_carry_2 == 0; // #4471
                            int32_t wave_next_sent_13_state = 0; // #15517
                            if (cmp_173) { // #4480
                                const bool cmp_174 = q_done_10 >= nb_tot_2; // #4472
                                int32_t wave_next_sent_12_state = 0; // #15518
                                if (cmp_174) { // #4477
                                    VEC_READY<PIPE_MTE3>(8); // #4473
                                    wave_next_sent_12_state = 1; // #15519
                                } else {
                                    wave_next_sent_12_state = wave_next_sent_carry_2; // #15520
                                }
                                wave_next_sent_13_state = (int32_t)(wave_next_sent_12_state); // #15521 #15522
                            } else {
                                wave_next_sent_13_state = wave_next_sent_carry_2; // #15523
                            }
                            wave_next_sent_14_state = (int32_t)(wave_next_sent_13_state); // #15524 #15525
                        } else {
                            wave_next_sent_14_state = wave_next_sent_carry_2; // #15526
                        }
                        const int32_t wave_next_sent_14 = (int32_t)(wave_next_sent_14_state); // #15527
                        gu_beat_v_15_state = gu_beat_v_14; // #15528
                        h_slot_v_22_state = h_slot_v_21; // #15529
                        q_done_11_state = q_done_10; // #15530
                        scat_step_18_state = scat_step_17; // #15531
                        wave_next_sent_15_state = wave_next_sent_14; // #15532
                        xf_done_19_state = xf_done_18; // #15533
                    }
                    const int32_t gu_beat_v_15 = (int32_t)(gu_beat_v_15_state); // #15535
                    const int32_t h_slot_v_22 = (int32_t)(h_slot_v_22_state); // #15536
                    const int32_t q_done_11 = (int32_t)(q_done_11_state); // #15537
                    const int32_t scat_step_18 = (int32_t)(scat_step_18_state); // #15538
                    const int32_t wave_next_sent_15 = (int32_t)(wave_next_sent_15_state); // #15539
                    const int32_t xf_done_19 = (int32_t)(xf_done_19_state); // #15540
                    gu_beat_v_16_state = gu_beat_v_15; // #15541
                    h_slot_v_23_state = h_slot_v_22; // #15542
                    q_done_12_state = q_done_11; // #15543
                    scat_step_19_state = scat_step_18; // #15544
                    wave_next_sent_16_state = wave_next_sent_15; // #15545
                    xf_done_20_state = xf_done_19; // #15546
                }
                const int32_t gu_beat_v_16 = (int32_t)(gu_beat_v_16_state); // #15548
                const int32_t h_slot_v_23 = (int32_t)(h_slot_v_23_state); // #15549
                const int32_t q_done_12 = (int32_t)(q_done_12_state); // #15550
                const int32_t scat_step_19 = (int32_t)(scat_step_19_state); // #15551
                const int32_t wave_next_sent_16 = (int32_t)(wave_next_sent_16_state); // #15552
                const int32_t xf_done_20 = (int32_t)(xf_done_20_state); // #15553
                gu_beat_v_17_state = gu_beat_v_16; // #15554
                h_slot_v_24_state = h_slot_v_23; // #15555
                q_done_13_state = q_done_12; // #15556
                scat_step_20_state = scat_step_19; // #15557
                wave_next_sent_17_state = wave_next_sent_16; // #15558
                xf_done_21_state = xf_done_20; // #15559
            }
            const int32_t gu_beat_v_17 = (int32_t)(gu_beat_v_17_state); // #15560
            const int32_t h_slot_v_24 = (int32_t)(h_slot_v_24_state); // #15561
            const int32_t q_done_13 = (int32_t)(q_done_13_state); // #15562
            const int32_t scat_step_20 = (int32_t)(scat_step_20_state); // #15563
            const int32_t wave_next_sent_17 = (int32_t)(wave_next_sent_17_state); // #15564
            const int32_t xf_done_21 = (int32_t)(xf_done_21_state); // #15565
            const bool cmp_175 = has_next_w_2 != 0; // #4491
            int32_t xf_done_26_state = 0; // #15566
            if (cmp_175) { // #4657
                const bool cmp_176 = wave_next_sent_17 == 0; // #4492
                int32_t xf_done_25_state = 0; // #15567
                if (cmp_176) { // #4654
                    const bool cmp_177 = q_done_13 < nb_tot_2; // #4493
                    int32_t xf_done_24_state = 0; // #15569
                    if (cmp_177) { // #4650
                        const int32_t n_step_4 = Min(32, nb_tot_2 - q_done_13); // #4494 #4495
                        for (int32_t bi_step_4 = 0; bi_step_4 < n_step_4; bi_step_4 += 1) { // #15570
                            const int32_t bi_4 = q_done_13 + bi_step_4; // #4496
                            if (bi_4 < nb_a_2) { // #4497 #4599
                                const int32_t r_off_8 = bi_4 * 4; // #4498
                                const int32_t rn_13 = Min(4, local_a_2 - r_off_8); // #4499 #4500
                                const int32_t add_264 = r_lo_a_2 + r_off_8; // #4501
                                ev_s0_valid.wait(); // #4502
                                const Tensor<bfloat16_t, Position::UB> slot_255 = ub_work.slot[1]; // #4503
                                const Tensor<bfloat16_t, Position::UB> view_572 = ub_work.slot[1]; // #4504
                                const GMTensor<bfloat16_t> view_573 = x_shared[(add_264 * 3072)]; // #4507
                                const int32_t mul_146 = rn_13 * 3072; // #4508
                                gm_to_ub_pad(view_572, view_573, 1, mul_146 * 2, 0, 0, false, 0, 4); // #16475 #4509
                                ev_s0_ready.set(); // #4510
                                ev_s0_ready.wait(); // #4511
                                ev_hs_valid.wait(); // #4512
                                const Tensor<bfloat16_t, Position::UB> slot_256 = ub_work.slot[1]; // #4513
                                const Tensor<bfloat16_t, Position::UB> slot_257 = ub_work.slot[0]; // #4514
                                const Tensor<bfloat16_t, Position::UB> view_574 = ub_work.slot[0][3072]; // #4515
                                const Tensor<uint16_t, Position::UB> view_575 =
                                    ub_work.slot[0].as<uint16_t>()[3072]; // #4516
                                const Tensor<uint16_t, Position::UB> view_576 =
                                    ub_work.slot[0].as<uint16_t>()[3072]; // #4517
                                const Tensor<bfloat16_t, Position::UB> slot_258 = ub_work.slot[0]; // #4518
                                const Tensor<bfloat16_t, Position::UB> view_577 = ub_work.slot[0][9216]; // #4519
                                const Tensor<uint8_t, Position::UB> view_578 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4520
                                const Tensor<uint8_t, Position::UB> view_579 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4521
                                const Tensor<uint8_t, Position::UB> view_580 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4522
                                local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mxfp8_256_1(slot_256.ptr(),
                                    view_576.ptr(), view_580.ptr(), (int32_t)(rn_13 * 12)); // #4523 #4524
                                ev_s0_valid.set(); // #4525
                                ev_hs_ready.set(); // #4526
                                ev_hs_ready.wait(); // #4527
                                const GMTensor<uint8_t> view_581 = x_shared_e4m3[(add_264 * 3072)]; // #4530
                                const Tensor<bfloat16_t, Position::UB> slot_259 = ub_work.slot[0]; // #4531
                                const Tensor<bfloat16_t, Position::UB> view_582 = ub_work.slot[0][3072]; // #4532
                                const Tensor<uint8_t, Position::UB> view_583 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #4533
                                const Tensor<uint8_t, Position::UB> view_584 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #4534
                                ub_to_gm_pad(view_581, view_584, 1, mul_146, 0, 0); // #4536
                                const GMTensor<uint8_t> view_585 = x_shared_scale[(add_264 * 96)]; // #4539
                                const Tensor<bfloat16_t, Position::UB> slot_260 = ub_work.slot[0]; // #4540
                                const Tensor<bfloat16_t, Position::UB> view_586 = ub_work.slot[0][9216]; // #4541
                                const Tensor<uint8_t, Position::UB> view_587 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4542
                                const Tensor<uint8_t, Position::UB> view_588 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4543
                                const Tensor<uint8_t, Position::UB> view_589 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4544
                                ub_to_gm_pad(view_585, view_589, 1, rn_13 * 96, 0, 0); // #4545 #4546
                                ev_hs_valid.set(); // #4547
                            } else {
                                const int32_t r_off_9 = (bi_4 - nb_a_2) * 4; // #4548 #4549
                                const int32_t rn_14 = Min(4, local_b_3 - r_off_9); // #4550 #4551
                                const int32_t add_268 = r_lo_b_3 + r_off_9; // #4552
                                ev_s0_valid.wait(); // #4553
                                const Tensor<bfloat16_t, Position::UB> slot_261 = ub_work.slot[1]; // #4554
                                const Tensor<bfloat16_t, Position::UB> view_590 = ub_work.slot[1]; // #4555
                                const GMTensor<bfloat16_t> view_591 = x_shared[(add_268 * 3072)]; // #4558
                                const int32_t mul_150 = rn_14 * 3072; // #4559
                                gm_to_ub_pad(view_590, view_591, 1, mul_150 * 2, 0, 0, false, 0, 4); // #16476 #4560
                                ev_s0_ready.set(); // #4561
                                ev_s0_ready.wait(); // #4562
                                ev_hs_valid.wait(); // #4563
                                const Tensor<bfloat16_t, Position::UB> slot_262 = ub_work.slot[1]; // #4564
                                const Tensor<bfloat16_t, Position::UB> slot_263 = ub_work.slot[0]; // #4565
                                const Tensor<bfloat16_t, Position::UB> view_592 = ub_work.slot[0][3072]; // #4566
                                const Tensor<uint16_t, Position::UB> view_593 =
                                    ub_work.slot[0].as<uint16_t>()[3072]; // #4567
                                const Tensor<uint16_t, Position::UB> view_594 =
                                    ub_work.slot[0].as<uint16_t>()[3072]; // #4568
                                const Tensor<bfloat16_t, Position::UB> slot_264 = ub_work.slot[0]; // #4569
                                const Tensor<bfloat16_t, Position::UB> view_595 = ub_work.slot[0][9216]; // #4570
                                const Tensor<uint8_t, Position::UB> view_596 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4571
                                const Tensor<uint8_t, Position::UB> view_597 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4572
                                const Tensor<uint8_t, Position::UB> view_598 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4573
                                local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mxfp8_256_1(slot_262.ptr(),
                                    view_594.ptr(), view_598.ptr(), (int32_t)(rn_14 * 12)); // #4574 #4575
                                ev_s0_valid.set(); // #4576
                                ev_hs_ready.set(); // #4577
                                ev_hs_ready.wait(); // #4578
                                const GMTensor<uint8_t> view_599 = x_shared_e4m3[(add_268 * 3072)]; // #4581
                                const Tensor<bfloat16_t, Position::UB> slot_265 = ub_work.slot[0]; // #4582
                                const Tensor<bfloat16_t, Position::UB> view_600 = ub_work.slot[0][3072]; // #4583
                                const Tensor<uint8_t, Position::UB> view_601 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #4584
                                const Tensor<uint8_t, Position::UB> view_602 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #4585
                                ub_to_gm_pad(view_599, view_602, 1, mul_150, 0, 0); // #4587
                                const GMTensor<uint8_t> view_603 = x_shared_scale[(add_268 * 96)]; // #4590
                                const Tensor<bfloat16_t, Position::UB> slot_266 = ub_work.slot[0]; // #4591
                                const Tensor<bfloat16_t, Position::UB> view_604 = ub_work.slot[0][9216]; // #4592
                                const Tensor<uint8_t, Position::UB> view_605 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4593
                                const Tensor<uint8_t, Position::UB> view_606 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4594
                                const Tensor<uint8_t, Position::UB> view_607 =
                                    ub_work.slot[0].as<uint8_t>()[18432]; // #4595
                                ub_to_gm_pad(view_603, view_607, 1, rn_14 * 96, 0, 0); // #4596 #4597
                                ev_hs_valid.set(); // #4598
                            }
                        }
                        xf_done_24_state = xf_done_21; // #15572
                    } else {
                        const bool cmp_179 = xf_done_21 < n_xf_b; // #4603
                        int32_t xf_done_23_state = 0; // #15573
                        if (cmp_179) { // #4647
                            const int32_t n_xstep_4 = Min(0, n_xf_b - xf_done_21); // #4604 #4605
                            for (int32_t xi_step_4 = 0; xi_step_4 < n_xstep_4; xi_step_4 += 1) { // #15574
                                const int32_t xi_4 = xf_done_21 + xi_step_4; // #4606
                                const int32_t r0_5 = xf_r_lo + (xi_4 * 32); // #4607 #4608
                                const int32_t rn_15 = Min(32, xf_r_hi - r0_5); // #4609 #4610
                                ev_s0_valid.wait(); // #4611
                                const Tensor<bfloat16_t, Position::UB> slot_267 = ub_work.slot[1]; // #4612
                                const Tensor<bfloat16_t, Position::UB> view_608 = ub_work.slot[1]; // #4613
                                const GMTensor<bfloat16_t> view_609 = x_flat[(r0_5 * 256)]; // #4616
                                gm_to_ub_pad(
                                    view_608, view_609, 1, (rn_15 * 256) * 2, 0, 0, false, 0, 4); // #4617 #16477 #4618
                                ev_s0_ready.set(); // #4619
                                ev_s0_ready.wait(); // #4620
                                ev_hs_valid.wait(); // #4621
                                const Tensor<bfloat16_t, Position::UB> slot_268 = ub_work.slot[1]; // #4622
                                const Tensor<bfloat16_t, Position::UB> view_610 = ub_work.slot[1]; // #4623
                                const Tensor<bfloat16_t, Position::UB> slot_269 = ub_work.slot[0]; // #4624
                                const Tensor<bfloat16_t, Position::UB> view_611 = ub_work.slot[0][3072]; // #4625
                                const Tensor<uint8_t, Position::UB> view_612 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #4626
                                const Tensor<uint8_t, Position::UB> view_613 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #4627
                                local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mx4_160(
                                    view_610.ptr(), view_613.ptr(), (int32_t)(rn_15)); // #4628
                                ev_s0_valid.set(); // #4629
                                ev_hs_ready.set(); // #4630
                                ev_hs_ready.wait(); // #4631
                                const GMTensor<uint8_t> view_614 = x_flat_mx4[(r0_5 * 160)]; // #4634
                                const Tensor<bfloat16_t, Position::UB> slot_270 = ub_work.slot[0]; // #4635
                                const Tensor<bfloat16_t, Position::UB> view_615 = ub_work.slot[0][3072]; // #4636
                                const Tensor<uint8_t, Position::UB> view_616 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #4637
                                const Tensor<uint8_t, Position::UB> view_617 =
                                    ub_work.slot[0].as<uint8_t>()[6144]; // #4638
                                ub_to_gm_pad(view_614, view_617, 1, rn_15 * 160, 0, 0); // #4639 #4640
                                ev_hs_valid.set(); // #4641
                            }
                            xf_done_23_state = xf_done_21 + n_xstep_4; // #4644 #15575
                        } else {
                            xf_done_23_state = xf_done_21; // #15576
                        }
                        xf_done_24_state = (int32_t)(xf_done_23_state); // #15577 #15579
                    }
                    const int32_t xf_done_24 = (int32_t)(xf_done_24_state); // #15580
                    VEC_READY<PIPE_MTE3>(8); // #4651
                    xf_done_25_state = xf_done_24; // #15581
                } else {
                    xf_done_25_state = xf_done_21; // #15582
                }
                xf_done_26_state = (int32_t)(xf_done_25_state); // #15583 #15584
            } else {
                xf_done_26_state = xf_done_21; // #15585
            }
            const int32_t xf_done_26 = (int32_t)(xf_done_26_state); // #15586
            gu_beat_v_18_state = gu_beat_v_17; // #15587
            h_slot_v_25_state = h_slot_v_24; // #15588
            scat_step_21_state = scat_step_20; // #15589
            xf_done_27_state = xf_done_26; // #15590
        }
        const int32_t h_slot_v_25 = (int32_t)(h_slot_v_25_state); // #15592
        const int32_t scat_step_21 = (int32_t)(scat_step_21_state); // #15593
        const int32_t xf_done_27 = (int32_t)(xf_done_27_state); // #15594
        const bool cmp_180 = (h_slot_v_25 & 1) != 0; // #4660 #4661
        int32_t h_slot_v_27_state = 0; // #15595
        if (cmp_180) { // #4669
            ev_h_valid.wait(); // #4662
            ev_h_ready.set(); // #4663
            ev_h_ready.wait(); // #4664
            ev_h_valid.set(); // #4665
            h_slot_v_27_state = h_slot_v_25 + 1; // #4666 #15596
        } else {
            h_slot_v_27_state = h_slot_v_25; // #15597
        }
        const int32_t h_slot_v_27 = (int32_t)(h_slot_v_27_state); // #15598
        PipeBarrier<PIPE_ALL>(); // #4670
        h_slot_v_28_state = h_slot_v_27; // #15599
        scat_step_22_state = scat_step_21; // #15600
        xf_done_28_state = xf_done_27; // #15601
    } else {
        h_slot_v_28_state = h_slot_v_18; // #15602
        scat_step_22_state = 0; // #15603
        xf_done_28_state = xf_done_8; // #15604
    }
    const int32_t h_slot_v_28 = (int32_t)(h_slot_v_28_state); // #15605
    const int32_t scat_step_22 = (int32_t)(scat_step_22_state); // #15606
    const int32_t xf_done_28 = (int32_t)(xf_done_28_state); // #15607
    const int32_t rem_xf_b = n_xf_b - xf_done_28; // #4674
    if (rem_xf_b > 0) { // #4675 #4868
        const int32_t r_x0 = xf_r_lo + (xf_done_28 * 32); // #4676 #4677
        const int32_t rn_x0 = Min(32, xf_r_hi - r_x0); // #4678 #4679
        ev_gu_valid.wait(); // #4680
        const Tensor<bfloat16_t, Position::UB> slot_271 = ub_work.get(gu_slot_v_8); // #4681
        const Tensor<bfloat16_t, Position::UB> view_618 = ub_work.get(gu_slot_v_8); // #4682
        const GMTensor<bfloat16_t> view_619 = x_flat[(r_x0 * 256)]; // #4685
        gm_to_ub_pad(view_618, view_619, 1, (rn_x0 * 256) * 2, 0, 0, false, 0, 4); // #4686 #16478 #4687
        ev_gu_ready.set(); // #4688
        const int32_t sub_283 = rem_xf_b - 1; // #4689
        int32_t gu_slot_v_10_state = gu_slot_v_8; // #15608
        int32_t h_slot_v_30_state = h_slot_v_28; // #15609
        for (int32_t xb_rel = 0; xb_rel < sub_283; xb_rel += 1) { // #15614
            const int32_t gu_slot_v_carry_2 = (int32_t)(gu_slot_v_10_state); // #15610
            const int32_t h_slot_v_carry_8 = (int32_t)(h_slot_v_30_state); // #15611
            const int32_t xb = xf_done_28 + xb_rel; // #4690
            const int32_t r_nxt_1 = xf_r_lo + ((xb + 1) * 32); // #4691 #4692 #4693
            const int32_t rn_nxt_1 = Min(32, xf_r_hi - r_nxt_1); // #4694 #4695
            ev_gu_valid.wait(); // #4696
            const int32_t add_276 = gu_slot_v_carry_2 + 1; // #4697
            const Tensor<bfloat16_t, Position::UB> slot_272 = ub_work.get(add_276); // #4698
            const Tensor<bfloat16_t, Position::UB> view_620 = ub_work.get(add_276); // #4699
            const GMTensor<bfloat16_t> view_621 = x_flat[(r_nxt_1 * 256)]; // #4702
            gm_to_ub_pad(view_620, view_621, 1, (rn_nxt_1 * 256) * 2, 0, 0, false, 0, 4); // #4703 #16479 #4704
            ev_gu_ready.set(); // #4705
            const int32_t r0_6 = xf_r_lo + (xb * 32); // #4706 #4707
            const int32_t rn_16 = Min(32, xf_r_hi - r0_6); // #4708 #4709
            ev_gu_ready.wait(); // #4710
            ev_h_valid.wait(); // #4711
            const Tensor<bfloat16_t, Position::UB> slot_273 = ub_work.get(gu_slot_v_carry_2); // #4712
            const Tensor<bfloat16_t, Position::UB> view_622 = ub_work.get(gu_slot_v_carry_2); // #4713
            const Tensor<uint8_t, Position::UB> slot_274 = ub_h_q.get(h_slot_v_carry_8); // #4714
            const Tensor<uint8_t, Position::UB> view_623 = ub_h_q.get(h_slot_v_carry_8); // #4715
            const Tensor<uint8_t, Position::UB> view_624 = ub_h_q.get(h_slot_v_carry_8); // #4716
            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mx4_160_1(
                view_622.ptr(), view_624.ptr(), (int32_t)(rn_16)); // #4808
            ev_gu_valid.set(); // #4809
            ev_h_ready.set(); // #4810
            ev_h_ready.wait(); // #4812
            const GMTensor<uint8_t> view_625 = x_flat_mx4[(r0_6 * 160)]; // #4815
            const Tensor<uint8_t, Position::UB> slot_275 = ub_h_q.get(h_slot_v_carry_8); // #4816
            const Tensor<uint8_t, Position::UB> view_626 = ub_h_q.get(h_slot_v_carry_8); // #4817
            const Tensor<uint8_t, Position::UB> view_627 = ub_h_q.get(h_slot_v_carry_8); // #4818
            ub_to_gm_pad(view_625, view_627, 1, rn_16 * 160, 0, 0); // #4819 #4820
            ev_h_valid.set(); // #4821
            const int32_t h_slot_v_29 = h_slot_v_carry_8 + 1; // #4822
            gu_slot_v_10_state = add_276; // #15612
            h_slot_v_30_state = h_slot_v_29; // #15613
        }
        const int32_t gu_slot_v_10 = (int32_t)(gu_slot_v_10_state); // #15615
        const int32_t h_slot_v_30 = (int32_t)(h_slot_v_30_state); // #15616
        const int32_t r_lst_1 = xf_r_lo + ((n_xf_b - 1) * 32); // #4826 #4827 #4828
        const int32_t rn_lst_1 = Min(32, xf_r_hi - r_lst_1); // #4829 #4830
        ev_gu_ready.wait(); // #4831
        ev_h_valid.wait(); // #4832
        const Tensor<bfloat16_t, Position::UB> slot_276 = ub_work.get(gu_slot_v_10); // #4833
        const Tensor<bfloat16_t, Position::UB> view_628 = ub_work.get(gu_slot_v_10); // #4834
        const Tensor<uint8_t, Position::UB> slot_277 = ub_h_q.get(h_slot_v_30); // #4835
        const Tensor<uint8_t, Position::UB> view_629 = ub_h_q.get(h_slot_v_30); // #4836
        const Tensor<uint8_t, Position::UB> view_630 = ub_h_q.get(h_slot_v_30); // #4837
        local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_quant_bf16_to_mx4_160_1(
            view_628.ptr(), view_630.ptr(), (int32_t)(rn_lst_1)); // #4838
        ev_gu_valid.set(); // #4839
        ev_h_ready.set(); // #4840
        const int32_t gu_slot_v_11 = gu_slot_v_10 + 1; // #4841
        ev_h_ready.wait(); // #4842
        const GMTensor<uint8_t> view_631 = x_flat_mx4[(r_lst_1 * 160)]; // #4845
        const Tensor<uint8_t, Position::UB> slot_278 = ub_h_q.get(h_slot_v_30); // #4846
        const Tensor<uint8_t, Position::UB> view_632 = ub_h_q.get(h_slot_v_30); // #4847
        const Tensor<uint8_t, Position::UB> view_633 = ub_h_q.get(h_slot_v_30); // #4848
        ub_to_gm_pad(view_631, view_633, 1, rn_lst_1 * 160, 0, 0); // #4849 #4850
        ev_h_valid.set(); // #4851
        const int32_t h_slot_v_31 = h_slot_v_30 + 1; // #4852
        if ((gu_slot_v_11 & 1) != 0) { // #4853 #4854 #4859
            ev_gu_valid.wait(); // #4855
            ev_gu_ready.set(); // #4856
            ev_gu_ready.wait(); // #4857
            ev_gu_valid.set(); // #4858
        }
        if ((h_slot_v_31 & 1) != 0) { // #4860 #4861 #4866
            ev_h_valid.wait(); // #4862
            ev_h_ready.set(); // #4863
            ev_h_ready.wait(); // #4864
            ev_h_valid.set(); // #4865
        }
        PipeBarrier<PIPE_ALL>(); // #4867
    }
    const bool cmp_184 = scat_step_22 == 0; // #4869
    int32_t scat_step_24_state = 0; // #15617
    if (cmp_184) { // #4874
        simt::launch<local_moe_ffn_mixed_w4a4_w8a8_detail::simt_mx_route_sched>(256, expert_counts.ptr(),
            expert_offsets.ptr(), tile_base_ws.ptr(), tile_sched.ptr(), (int32_t)(vid), (int32_t)(V), (int32_t)(H),
            (int32_t)(E_per_h), (int32_t)(Eh_pad), (int32_t)(T_cap)); // #4870
        scat_step_24_state = 1; // #15618
    } else {
        scat_step_24_state = scat_step_22; // #15619
    }
    const int32_t scat_step_24 = (int32_t)(scat_step_24_state); // #15620
    const int32_t sub_291 = scat_step_24 - 1; // #4875
    for (int32_t h_rem = sub_291; h_rem < H; h_rem += 1) { // #15621
        simt::launch<local_moe_ffn_mixed_w4a4_w8a8_detail::simt_mx_route_scatter_head>(256, topk_indices.ptr(),
            core_base.ptr(), expert_offsets.ptr(), row_to_sorted_pos.ptr(), sorted_token_row.ptr(), route_ub.ptr(),
            (int32_t)(vid), (int32_t)(V), (int32_t)(h_rem), (int32_t)(H), (int32_t)(E_per_h), (int32_t)(Eh_pad),
            (int32_t)(S_six), (int32_t)(S_pad_six), (int32_t)(r_s_lo), (int32_t)(n_route_elems), (int32_t)(VH),
            (int32_t)(N_cap)); // #4876
    }
    ones_f32_ub.store(0, (float)((float)(1.0f))); // #4879 #4881
    PipeBarrier<PIPE_ALL>(); // #4882
    ALLVEC_READY<PIPE_MTE3>(5); // #4883
    ALLVEC_WAIT<PIPE_S>(5); // #4884
    DataCacheCleanAndInvalid(
        meta_out, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE, (uint64_t)AscendC::DcciDst::CACHELINE_OUT); // #4885
    DataCacheCleanAndInvalid(tile_sched, (uint64_t)AscendC::CacheLine::ENTIRE_DATA_CACHE,
        (uint64_t)AscendC::DcciDst::CACHELINE_OUT); // #4886
    VEC_READY<PIPE_MTE3>(6); // #4887
    const int32_t idiv_219 = S / V; // #17146
    const int32_t idiv_220 = S % V; // #17147
    const bool idiv_221 = idiv_220 != 0; // #17148
    const bool idiv_223 = V < 0; // #17150
    const bool idiv_224 = false == idiv_223; // #17151
    const bool idiv_225 = idiv_221 && idiv_224; // #17152
    const int32_t idiv_226 = (idiv_225) ? (1) : (0); // #17153
    const int32_t tokens_per_core = idiv_219 + idiv_226; // #16625
    const int32_t s_lo = Min(vid * tokens_per_core, S); // #4892 #4893
    const int32_t s_hi = Min((vid + 1) * tokens_per_core, S); // #4894 #4895 #4896
    const int32_t my_tokens = Max(0, s_hi - s_lo); // #4897 #4898
    const int32_t total_tiles = meta_out.load(0); // #16627
    const int32_t rem_tiles = Max(0, total_tiles - gid); // #16628 #16629
    const int32_t idiv_227 = rem_tiles / G; // #17154
    const int32_t idiv_228 = rem_tiles % G; // #17155
    const bool idiv_229 = idiv_228 != 0; // #17156
    const bool idiv_230 = rem_tiles < 0; // #17157
    const bool idiv_231 = G < 0; // #17158
    const bool idiv_232 = idiv_230 == idiv_231; // #17159
    const bool idiv_233 = idiv_229 && idiv_232; // #17160
    const int32_t idiv_234 = (idiv_233) ? (1) : (0); // #17161
    const int32_t n_my_tiles = idiv_227 + idiv_234; // #16630
    const Tensor<bfloat16_t, Position::UB> slot_279 = ub_work.slot[1]; // #16631
    const Tensor<bfloat16_t, Position::UB> view_634 = ub_work.slot[1]; // #16632
    const Tensor<uint8_t, Position::UB> view_635 = ub_work.slot[1].as<uint8_t>(); // #16633
    const Tensor<uint8_t, Position::UB> s0_ub = ub_work.slot[1].as<uint8_t>(); // #16634
    const bool has_tok_b = my_tokens > 0; // #4908
    const int32_t sub_294 = H + -1; // #16635
    const int32_t online_head_cap = Min(Max(sub_294, 0), 12); // #16636 #16637
    const bool cmp_185 = n_my_tiles > 0; // #16644
    int32_t gu_ub_slot_2_state = 0; // #16645
    int32_t h_ub_slot_16_state = 0; // #16646
    int32_t u_head_15_state = 0; // #16647
    int32_t u_s_13_state = 0; // #16648
    if (cmp_185) { // #16871
        const int32_t m0_g0 = tile_sched.load((gid * 4) + 2); // #16650 #16651 #16652
        const int32_t vm_g0 = tile_sched.load((gid * 4) + 3); // #16654 #16655 #16656
        const int32_t local_vm_g0 = Min(128, Max(vm_g0 - sb_row, 0)); // #4927 #4928 #4929
        const int32_t x_row_base_w0 = (gid * 2) * 256; // #16657 #16658
        WAIT_CUBE<PIPE_S>(0); // #4932
        const bool cmp_186 = local_vm_g0 > 0; // #4933
        int32_t h_ub_slot_2_state = 0; // #16659
        if (cmp_186) { // #5082
            const GMTensor<int32_t> view_636 = sorted_token_row[(m0_g0 + sb_row)]; // #4934 #4938
            gm_to_ub_pad(ub_idx, view_636, 1, local_vm_g0 * 4, 0, 0); // #16480 #4939
            ev_idx_ready.set(); // #4940
            ev_idx_ready.wait(); // #4941
            ev_s0_valid.wait(); // #4942
            for (int32_t c_g = 0; c_g < 4; c_g += 1) { // #15629
                const int32_t rc_lo = c_g * 32; // #4943
                const int32_t rc_n = Min(32, Max(local_vm_g0 - rc_lo, 0)); // #4944 #4945 #4946
                if (rc_n > 0) { // #4947 #5010
                    const int32_t n_q = rc_n >> 2; // #4948
                    for (int32_t q_i = 0; q_i < n_q; q_i += 1) { // #15627
                        const int32_t r0_7 = rc_lo + (q_i * 4); // #4949 #4950
                        const int32_t t0 = ub_idx.load(r0_7); // #4952
                        const int32_t t1 = ub_idx.load(r0_7 + 1); // #4953 #4955
                        const int32_t t2 = ub_idx.load(r0_7 + 2); // #4956 #4958
                        const int32_t t3 = ub_idx.load(r0_7 + 3); // #4959 #4961
                        const Tensor<uint8_t, Position::UB> view_637 =
                            ub_work.slot[1].as<uint8_t>()[(r0_7 * 160)]; // #4964
                        const GMTensor<uint8_t> view_638 = x_flat_mx4[(t0 * 160)]; // #4967
                        gm_to_ub_pad(view_637, view_638, 1, 160, 0, 0); // #4968
                        const Tensor<uint8_t, Position::UB> view_639 =
                            ub_work.slot[1].as<uint8_t>()[((r0_7 + 1) * 160)]; // #4962 #4972
                        const GMTensor<uint8_t> view_640 = x_flat_mx4[(t1 * 160)]; // #4975
                        gm_to_ub_pad(view_639, view_640, 1, 160, 0, 0); // #4976
                        const Tensor<uint8_t, Position::UB> view_641 =
                            ub_work.slot[1].as<uint8_t>()[((r0_7 + 2) * 160)]; // #4970 #4980
                        const GMTensor<uint8_t> view_642 = x_flat_mx4[(t2 * 160)]; // #4983
                        gm_to_ub_pad(view_641, view_642, 1, 160, 0, 0); // #4984
                        const Tensor<uint8_t, Position::UB> view_643 =
                            ub_work.slot[1].as<uint8_t>()[((r0_7 + 3) * 160)]; // #4978 #4988
                        const GMTensor<uint8_t> view_644 = x_flat_mx4[(t3 * 160)]; // #4991
                        gm_to_ub_pad(view_643, view_644, 1, 160, 0, 0); // #4992
                    }
                    const int32_t q_base = n_q * 4; // #4995
                    const int32_t rem_r = rc_n - q_base; // #4996
                    for (int32_t r_rem = 0; r_rem < rem_r; r_rem += 1) { // #15628
                        const int32_t r_i = (rc_lo + q_base) + r_rem; // #4997 #4998
                        const int32_t tok_row = ub_idx.load(r_i); // #5000
                        const Tensor<uint8_t, Position::UB> view_645 =
                            ub_work.slot[1].as<uint8_t>()[(r_i * 160)]; // #5003
                        const GMTensor<uint8_t> view_646 = x_flat_mx4[(tok_row * 160)]; // #5006
                        gm_to_ub_pad(view_645, view_646, 1, 160, 0, 0); // #5007
                    }
                }
            }
            ev_s0_ready.set(); // #5013
            ev_idx_s2m2.set(); // #5014
            ev_idx_s2m2.wait(); // #5015
            ev_s0_ready.wait(); // #5016
            ev_h_valid.wait(); // #5017
            const Tensor<uint8_t, Position::UB> slot_280 = ub_h_q.slot[0]; // #5018
            const Tensor<uint8_t, Position::UB> slot_281 = ub_h_sp.slot[0]; // #5019
            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_split_mx4_160(
                s0_ub.ptr(), slot_280.ptr(), slot_281.ptr(), (int32_t)(local_vm_g0)); // #5058
            ev_s0_valid.set(); // #5059
            ev_h_ready.set(); // #5060
            ev_h_ready.wait(); // #5061
            const int32_t add_304 = x_row_base_w0 + sb_row; // #5062
            const GMTensor<uint8_t> view_647 = x_ws[(add_304 * 128)]; // #5066
            const Tensor<uint8_t, Position::UB> slot_282 = ub_h_q.slot[0]; // #5067
            ub_to_gm_pad(view_647, slot_282, 1, local_vm_g0 * 128, 0, 0); // #5068 #5069
            const GMTensor<uint8_t> view_648 = x_scale_ws[(add_304 * 8)]; // #5074
            const Tensor<uint8_t, Position::UB> slot_283 = ub_h_sp.slot[0]; // #5075
            ub_to_gm_pad(view_648, slot_283, 1, local_vm_g0 * 8, 0, 0); // #5076 #5077
            ev_h_valid.set(); // #5078
            h_ub_slot_2_state = 1; // #15630
        } else {
            h_ub_slot_2_state = 0; // #15631
        }
        const int32_t h_ub_slot_2 = (int32_t)(h_ub_slot_2_state); // #15632
        VEC_READY<PIPE_MTE3>(0); // #5083
        ev_gu_valid.wait(); // #5084
        ev_gu_ready.set(); // #5085
        int32_t comp_slot_4_state = 0; // #16665
        int32_t h_ub_slot_13_state = h_ub_slot_2; // #15634
        int32_t head_ready_upto_9_state = 0; // #16666
        int32_t load_slot_5_state = 1; // #16667
        int32_t max_marked_head_3_state = 0; // #16668
        int32_t pend_cidx_4_state = 0; // #16669
        int32_t pend_hcol_2_state = 0; // #16670
        int32_t pend_ok_2_state = 0; // #16671
        int32_t pend_s_2_state = 0; // #16672
        int32_t u_head_14_state = 0; // #16673
        int32_t u_s_12_state = s_lo; // #15643
        int32_t win_head_13_state = -1; // #16674
        int32_t win_s0_13_state = 0; // #16675
        for (int32_t tile_i = 0; tile_i < n_my_tiles; tile_i += 1) { // #16843
            const int32_t comp_slot_carry = (int32_t)(comp_slot_4_state); // #16676
            const int32_t h_ub_slot_carry = (int32_t)(h_ub_slot_13_state); // #15647
            const int32_t head_ready_upto_carry = (int32_t)(head_ready_upto_9_state); // #16677
            const int32_t load_slot_carry = (int32_t)(load_slot_5_state); // #16678
            const int32_t max_marked_head_carry = (int32_t)(max_marked_head_3_state); // #16679
            const int32_t pend_cidx_carry = (int32_t)(pend_cidx_4_state); // #16680
            const int32_t pend_hcol_carry = (int32_t)(pend_hcol_2_state); // #16681
            const int32_t pend_ok_carry = (int32_t)(pend_ok_2_state); // #16682
            const int32_t pend_s_carry = (int32_t)(pend_s_2_state); // #16683
            const int32_t u_head_carry = (int32_t)(u_head_14_state); // #16684
            const int32_t u_s_carry = (int32_t)(u_s_12_state); // #15656
            const int32_t win_head_carry = (int32_t)(win_head_13_state); // #16685
            const int32_t win_s0_carry = (int32_t)(win_s0_13_state); // #16686
            const int32_t tid = gid + (tile_i * G); // #16687 #16688
            const int32_t vm_65 = tile_sched.load((tid * 4) + 3); // #16690 #16691 #16692
            const int32_t add_311 = tile_i + 1; // #16693
            const bool s0_active_b = add_311 < n_my_tiles; // #16694
            const int32_t local_vm = Min(128, Max(vm_65 - sb_row, 0)); // #6929 #6930 #6931
            const bool local_vm_b = local_vm > 0; // #6932
            const int32_t h_row_base_w = ((gid * 2) + (tile_i & 1)) * 1280; // #16695 #16696 #16697 #16698
            int32_t local_vm_g_2_state = 0; // #16702
            int32_t m0_g_2_state = 0; // #16703
            int32_t x_row_base_w_2_state = 0; // #16704
            if (s0_active_b) { // #16725
                const int32_t tid_g = gid + (add_311 * G); // #16706 #16707
                const int32_t m0_g_1 = tile_sched.load((tid_g * 4) + 2); // #16709 #16710 #16711
                const int32_t vm_g = tile_sched.load((tid_g * 4) + 3); // #16713 #16714 #16715
                const int32_t local_vm_g_1 = Min(128, Max(vm_g - sb_row, 0)); // #6951 #6952 #6953
                const int32_t x_row_base_w_1 =
                    ((gid * 2) + ((tile_i + 1) & 1)) * 256; // #16716 #16717 #16718 #16719 #16720
                local_vm_g_2_state = local_vm_g_1; // #15682
                m0_g_2_state = m0_g_1; // #16721
                x_row_base_w_2_state = x_row_base_w_1; // #16722
            } else {
                local_vm_g_2_state = 0; // #15685
                m0_g_2_state = 0; // #16723
                x_row_base_w_2_state = 0; // #16724
            }
            const int32_t local_vm_g_2 = (int32_t)(local_vm_g_2_state); // #15688
            const int32_t m0_g_2 = (int32_t)(m0_g_2_state); // #16726
            const int32_t x_row_base_w_2 = (int32_t)(x_row_base_w_2_state); // #16727
            const bool s0_rows_b = local_vm_g_2 > 0; // #6962
            const bool cmp_201 = tile_i >= 2; // #16728
            int32_t max_marked_head_2_state = 0; // #16729
            if (cmp_201) { // #16740
                const int32_t tid_prev = gid + ((tile_i - 2) * G); // #16730 #16731 #16732
                const int32_t h_prev = tile_sched.load((tid_prev * 4) + 1); // #16734 #16735 #16736
                const int32_t max_marked_head_1 = Max(max_marked_head_carry, h_prev); // #16737
                WAIT_CUBE<PIPE_S>(3); // #6973
                if (sb == 0) { // #6974 #6982
                    SetAtomicOpAdd(); // #6975
                    const GMTensor<float> view_900 = head_done[(h_prev * 16)]; // #6978
                    const Tensor<float, Position::UB> view_901 = ones_f32_ub; // #6979
                    SetAtomicType<float>(); // #6980
                    ub_to_gm_pad(view_900, view_901, 1, 4, 0, 0); // #6980
                    SetAtomicNone(); // #6981
                }
                max_marked_head_2_state = max_marked_head_1; // #16738
            } else {
                max_marked_head_2_state = max_marked_head_carry; // #16739
            }
            const int32_t max_marked_head_2 = (int32_t)(max_marked_head_2_state); // #16741
            int32_t head_ready_upto_8_state = 0; // #16742
            if (has_tok_b) { // #7024
                const bool cmp_203 = u_head_carry < online_head_cap; // #6986
                int32_t head_ready_upto_7_state = 0; // #15696
                if (cmp_203) { // #7021
                    const bool cmp_204 = u_head_carry >= head_ready_upto_carry; // #6987
                    int32_t head_ready_upto_6_state = 0; // #15697
                    if (cmp_204) { // #7018
                        const int32_t expected_h_tiles = meta_out.load(3 + u_head_carry); // #6988 #6990
                        const bool cmp_205 = expected_h_tiles == 0; // #6991
                        int32_t head_ready_upto_5_state = 0; // #15698
                        if (cmp_205) { // #7015
                            head_ready_upto_5_state = u_head_carry + 1; // #6992 #15699
                        } else {
                            const bool cmp_206 = max_marked_head_2 > u_head_carry; // #6993
                            int32_t head_ready_upto_4_state = 0; // #15700
                            if (cmp_206) { // #7012
                                const GMTensor<float> view_902 = head_done[(u_head_carry * 16)]; // #6996
                                gm_to_ub_pad(poll_f32_ub, view_902, 1, 32, 0, 0); // #6997
                                ev_idx_ready.set(); // #6998
                                ev_idx_ready.wait(); // #6999
                                const float done_h_tiles = poll_f32_ub.load(0); // #7001
                                ev_poll_s2m2.set(); // #7002
                                ev_poll_s2m2.wait(); // #7003
                                const bool cmp_207 = done_h_tiles >= (float)(expected_h_tiles); // #7004 #7005
                                int32_t head_ready_upto_3_state = 0; // #15701
                                if (cmp_207) { // #7009
                                    head_ready_upto_3_state = u_head_carry + 1; // #7006 #15702
                                } else {
                                    head_ready_upto_3_state = head_ready_upto_carry; // #15703
                                }
                                head_ready_upto_4_state = (int32_t)(head_ready_upto_3_state); // #15704 #15705
                            } else {
                                head_ready_upto_4_state = head_ready_upto_carry; // #15706
                            }
                            head_ready_upto_5_state = (int32_t)(head_ready_upto_4_state); // #15707 #15708
                        }
                        head_ready_upto_6_state = (int32_t)(head_ready_upto_5_state); // #15709 #15710
                    } else {
                        head_ready_upto_6_state = head_ready_upto_carry; // #15711
                    }
                    head_ready_upto_7_state = (int32_t)(head_ready_upto_6_state); // #15712 #15713
                } else {
                    head_ready_upto_7_state = head_ready_upto_carry; // #15714
                }
                head_ready_upto_8_state = (int32_t)(head_ready_upto_7_state); // #15715 #15716
            } else {
                head_ready_upto_8_state = head_ready_upto_carry; // #15717
            }
            const int32_t head_ready_upto_8 = (int32_t)(head_ready_upto_8_state); // #15718
            const Tensor<bfloat16_t, Position::UB> slot_567 = ub_work.slot[0]; // #16743
            int32_t h_s_15_state = 0; // #16744
            int32_t pend_ok_out_5_state = 0; // #16745
            int32_t u_head_5_state = 0; // #16746
            int32_t u_s_3_state = 0; // #16747
            int32_t win_head_5_state = 0; // #16748
            int32_t win_s0_5_state = 0; // #16749
            if (has_tok_b) { // #7427
                const bool cmp_208 = u_head_carry < head_ready_upto_8; // #7026
                int32_t h_s_14_state = 0; // #15725
                int32_t pend_ok_out_4_state = 0; // #15726
                int32_t u_head_4_state = 0; // #15727
                int32_t u_s_2_state = 0; // #15728
                int32_t win_head_4_state = 0; // #15729
                int32_t win_s0_4_state = 0; // #15730
                if (cmp_208) { // #7424
                    const bool cmp_209 = u_s_carry < s_hi; // #7027
                    int32_t h_s_13_state = 0; // #15731
                    int32_t pend_ok_out_3_state = 0; // #15732
                    int32_t u_head_3_state = 0; // #15733
                    int32_t u_s_1_state = 0; // #15734
                    int32_t win_head_3_state = 0; // #15735
                    int32_t win_s0_3_state = 0; // #15736
                    if (cmp_209) { // #7421
                        const bool cmp_210 = (u_s_carry + 8) > s_hi; // #7028 #7029
                        int32_t h_s_12_state = 0; // #15737
                        int32_t pend_ok_out_2_state = 0; // #15738
                        int32_t u_head_2_state = 0; // #15739
                        int32_t u_s_state = 0; // #15740
                        int32_t win_head_2_state = 0; // #15741
                        int32_t win_s0_2_state = 0; // #15742
                        if (cmp_210) { // #7418
                            const bool cmp_211 = pend_ok_carry != 0; // #7030
                            int32_t h_s_10_state = 0; // #15743
                            int32_t pend_ok_out_1_state = 0; // #15744
                            if (cmp_211) { // #7166
                                ev_u0_valid.wait(); // #7031
                                ev_u0_ready.set(); // #7032
                                ev_u0_ready.wait(); // #7033
                                const Tensor<bfloat16_t, Position::UB> y_in0 = ub_work.slot[0]; // #7034
                                const Tensor<bfloat16_t, Position::UB> y_in1 = ub_work.slot[0][6144]; // #7035
                                const Tensor<uint8_t, Position::UB> slot_568 =
                                    ub_h_q.slot[(h_ub_slot_carry & 1)]; // #7036 #7037
                                const Tensor<uint8_t, Position::UB> view_903 =
                                    ub_h_q.slot[(h_ub_slot_carry & 1)]; // #7038
                                const Tensor<bfloat16_t, Position::UB> view_904 =
                                    ub_h_q.slot[(h_ub_slot_carry & 1)].as<bfloat16_t>(); // #7039
                                const Tensor<bfloat16_t, Position::UB> out_slot =
                                    ub_h_q.slot[(h_ub_slot_carry & 1)].as<bfloat16_t>(); // #7040
                                ev_h_valid.wait(); // #7041
                                local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_unpermute_8x6_win(y_in0.ptr(), y_in1.ptr(),
                                    prob_win_raw.ptr(), out_slot.ptr(), (int32_t)(pend_cidx_carry)); // #7149
                                ev_h_ready.set(); // #7150
                                ev_h_ready.wait(); // #7151
                                const GMTensor<bfloat16_t> view_905 =
                                    out_routed[((pend_s_carry * H_dhead) + pend_hcol_carry)]; // #7156
                                const int32_t sub_351 = H + -1; // #7157
                                ub_to_gm_pad(
                                    view_905, out_slot, 8, 512, 0, (sub_351 * 256) * 2, 4); // #7158 #16481 #7159
                                ev_h_valid.set(); // #7160
                                const int32_t h_s_9 = h_ub_slot_carry + 1; // #7161
                                ev_u0_valid.set(); // #7162
                                h_s_10_state = h_s_9; // #15745
                                pend_ok_out_1_state = 0; // #15746
                            } else {
                                h_s_10_state = h_ub_slot_carry; // #15747
                                pend_ok_out_1_state = pend_ok_carry; // #15748
                            }
                            const int32_t h_s_10 = (int32_t)(h_s_10_state); // #15749
                            const int32_t pend_ok_out_1 = (int32_t)(pend_ok_out_1_state); // #15750
                            const bool cmp_212 = win_head_carry != u_head_carry; // #7167
                            bool choice_1_state = false; // #15751
                            if (cmp_212) { // #7172
                                choice_1_state = true; // #15752
                            } else {
                                choice_1_state = u_s_carry >= (win_s0_carry + 64); // #7168 #7169 #15753
                            }
                            const bool choice_1 = (bool)(choice_1_state); // #15754
                            int32_t win_head_1_state = 0; // #15755
                            int32_t win_s0_1_state = 0; // #15756
                            if (choice_1) { // #7196
                                ev_idx_s2m2.set(); // #7173
                                ev_idx_s2m2.wait(); // #7174
                                ev_pwin_v2m2.set(); // #7175
                                ev_pwin_v2m2.wait(); // #7176
                                const int32_t b_tok = Min(64, s_hi - u_s_carry); // #7177 #7178
                                const int32_t b_meta = b_tok * 6; // #7179
                                const int32_t mul_190 = u_s_carry * 6; // #7180
                                const int32_t add_428 = mul_190 + b_meta; // #7182
                                const GMTensor<int32_t> view_906 =
                                    row_to_sorted_pos[((u_head_carry * S_pad_six) + mul_190)]; // #7184 #7183
                                const int32_t mul_295 = b_meta * 4; // #16482
                                gm_to_ub_pad(r2s_win_ub, view_906, 1, mul_295, 0, 0); // #7185
                                const GMTensor<float> view_907 =
                                    topk_probs[((u_head_carry * S_six) + mul_190)]; // #7190 #7189
                                gm_to_ub_pad(prob_win_ub, view_907, 1, mul_295, 0, 0); // #7191
                                ev_idx_ready.set(); // #7192
                                ev_idx_ready.wait(); // #7193
                                win_head_1_state = u_head_carry; // #15757
                                win_s0_1_state = u_s_carry; // #15758
                            } else {
                                win_head_1_state = win_head_carry; // #15759
                                win_s0_1_state = win_s0_carry; // #15760
                            }
                            const int32_t win_head_1 = (int32_t)(win_head_1_state); // #15761
                            const int32_t win_s0_1 = (int32_t)(win_s0_1_state); // #15762
                            const int32_t rem_t = s_hi - u_s_carry; // #7197
                            const int32_t tail_cidx = ((u_s_carry - win_s0_1) >> 3) & 7; // #7198 #7199 #7200
                            ev_tail_v2m2.set(); // #7201
                            ev_tail_v2m2.wait(); // #7202
                            const Tensor<float, Position::UB> view_908 = prob_win_raw[(tail_cidx * 48)]; // #7203
                            const int32_t mul_194 = (u_s_carry - win_s0_1) * 6; // #7204 #7205
                            const int32_t mul_195 = u_head_carry * 256; // #7206
                            const Tensor<uint8_t, Position::UB> slot_569 = ub_h_q.slot[(h_s_10 & 1)]; // #7207 #7208
                            const Tensor<uint8_t, Position::UB> view_909 = ub_h_q.slot[(h_s_10 & 1)]; // #7209
                            const Tensor<bfloat16_t, Position::UB> view_910 =
                                ub_h_q.slot[(h_s_10 & 1)].as<bfloat16_t>(); // #7210
                            const Tensor<bfloat16_t, Position::UB> out_slot_1 =
                                ub_h_q.slot[(h_s_10 & 1)].as<bfloat16_t>(); // #7211
                            ev_u0_valid.wait(); // #7212
                            for (int32_t t_i = 0; t_i < rem_t; t_i += 1) { // #15763
                                const int32_t mul_196 = t_i * 6; // #7213
                                const int32_t mb = mul_194 + mul_196; // #7214
                                const int32_t pos0 = r2s_win_ub.load(mb); // #7217
                                const int32_t pos1 = r2s_win_ub.load(mb + 1); // #7218 #7220
                                const int32_t pos2 = r2s_win_ub.load(mb + 2); // #7221 #7223
                                const int32_t pos3 = r2s_win_ub.load(mb + 3); // #7224 #7226
                                const int32_t pos4 = r2s_win_ub.load(mb + 4); // #7227 #7229
                                const int32_t pos5 = r2s_win_ub.load(mb + 5); // #7230 #7232
                                const Tensor<bfloat16_t, Position::UB> view_911 =
                                    ub_work.slot[0][(mul_196 * 256)]; // #7236
                                const GMTensor<bfloat16_t> view_912 = sorted_output[(pos0 * 256)]; // #7239
                                gm_to_ub_pad(view_911, view_912, 1, 512, 0, 0, false, 0, 4); // #7240
                                const Tensor<bfloat16_t, Position::UB> view_913 =
                                    ub_work.slot[0][((mul_196 + 1) * 256)]; // #7234 #7244
                                const GMTensor<bfloat16_t> view_914 = sorted_output[(pos1 * 256)]; // #7247
                                gm_to_ub_pad(view_913, view_914, 1, 512, 0, 0, false, 0, 4); // #7248
                                const Tensor<bfloat16_t, Position::UB> view_915 =
                                    ub_work.slot[0][((mul_196 + 2) * 256)]; // #7242 #7252
                                const GMTensor<bfloat16_t> view_916 = sorted_output[(pos2 * 256)]; // #7255
                                gm_to_ub_pad(view_915, view_916, 1, 512, 0, 0, false, 0, 4); // #7256
                                const Tensor<bfloat16_t, Position::UB> view_917 =
                                    ub_work.slot[0][((mul_196 + 3) * 256)]; // #7250 #7260
                                const GMTensor<bfloat16_t> view_918 = sorted_output[(pos3 * 256)]; // #7263
                                gm_to_ub_pad(view_917, view_918, 1, 512, 0, 0, false, 0, 4); // #7264
                                const Tensor<bfloat16_t, Position::UB> view_919 =
                                    ub_work.slot[0][((mul_196 + 4) * 256)]; // #7258 #7268
                                const GMTensor<bfloat16_t> view_920 = sorted_output[(pos4 * 256)]; // #7271
                                gm_to_ub_pad(view_919, view_920, 1, 512, 0, 0, false, 0, 4); // #7272
                                const Tensor<bfloat16_t, Position::UB> view_921 =
                                    ub_work.slot[0][((mul_196 + 5) * 256)]; // #7266 #7276
                                const GMTensor<bfloat16_t> view_922 = sorted_output[(pos5 * 256)]; // #7279
                                gm_to_ub_pad(view_921, view_922, 1, 512, 0, 0, false, 0, 4); // #7280
                            }
                            ev_u0_ready.set(); // #7283
                            ev_u0_ready.wait(); // #7284
                            ev_h_valid.wait(); // #7285
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_unpermute_tail_batch(
                                slot_567.ptr(), view_908.ptr(), out_slot_1.ptr(), (int32_t)(rem_t)); // #7401
                            ev_u0_valid.set(); // #7402
                            ev_h_ready.set(); // #7403
                            ev_h_ready.wait(); // #7404
                            const GMTensor<bfloat16_t> view_923 =
                                out_routed[((u_s_carry * H_dhead) + mul_195)]; // #7409 #7406
                            const int32_t sub_371 = H + -1; // #7410
                            ub_to_gm_pad(
                                view_923, out_slot_1, rem_t, 512, 0, (sub_371 * 256) * 2, 4); // #7411 #16484 #7412
                            ev_h_valid.set(); // #7413
                            const int32_t h_s_11 = h_s_10 + 1; // #7414
                            const int32_t u_head_1 = u_head_carry + 1; // #7415
                            h_s_12_state = h_s_11; // #15764
                            pend_ok_out_2_state = pend_ok_out_1; // #15765
                            u_head_2_state = u_head_1; // #15766
                            u_s_state = s_lo; // #15767
                            win_head_2_state = win_head_1; // #15768
                            win_s0_2_state = win_s0_1; // #15769
                        } else {
                            h_s_12_state = h_ub_slot_carry; // #15770
                            pend_ok_out_2_state = pend_ok_carry; // #15771
                            u_head_2_state = u_head_carry; // #15772
                            u_s_state = u_s_carry; // #15773
                            win_head_2_state = win_head_carry; // #15774
                            win_s0_2_state = win_s0_carry; // #15775
                        }
                        const int32_t h_s_12 = (int32_t)(h_s_12_state); // #15776
                        const int32_t pend_ok_out_2 = (int32_t)(pend_ok_out_2_state); // #15777
                        const int32_t u_head_2 = (int32_t)(u_head_2_state); // #15778
                        const int32_t u_s = (int32_t)(u_s_state); // #15779
                        const int32_t win_head_2 = (int32_t)(win_head_2_state); // #15780
                        const int32_t win_s0_2 = (int32_t)(win_s0_2_state); // #15781
                        h_s_13_state = h_s_12; // #15782
                        pend_ok_out_3_state = pend_ok_out_2; // #15783
                        u_head_3_state = u_head_2; // #15784
                        u_s_1_state = u_s; // #15785
                        win_head_3_state = win_head_2; // #15786
                        win_s0_3_state = win_s0_2; // #15787
                    } else {
                        h_s_13_state = h_ub_slot_carry; // #15788
                        pend_ok_out_3_state = pend_ok_carry; // #15789
                        u_head_3_state = u_head_carry; // #15790
                        u_s_1_state = u_s_carry; // #15791
                        win_head_3_state = win_head_carry; // #15792
                        win_s0_3_state = win_s0_carry; // #15793
                    }
                    const int32_t h_s_13 = (int32_t)(h_s_13_state); // #15794
                    const int32_t pend_ok_out_3 = (int32_t)(pend_ok_out_3_state); // #15795
                    const int32_t u_head_3 = (int32_t)(u_head_3_state); // #15796
                    const int32_t u_s_1 = (int32_t)(u_s_1_state); // #15797
                    const int32_t win_head_3 = (int32_t)(win_head_3_state); // #15798
                    const int32_t win_s0_3 = (int32_t)(win_s0_3_state); // #15799
                    h_s_14_state = h_s_13; // #15800
                    pend_ok_out_4_state = pend_ok_out_3; // #15801
                    u_head_4_state = u_head_3; // #15802
                    u_s_2_state = u_s_1; // #15803
                    win_head_4_state = win_head_3; // #15804
                    win_s0_4_state = win_s0_3; // #15805
                } else {
                    h_s_14_state = h_ub_slot_carry; // #15806
                    pend_ok_out_4_state = pend_ok_carry; // #15807
                    u_head_4_state = u_head_carry; // #15808
                    u_s_2_state = u_s_carry; // #15809
                    win_head_4_state = win_head_carry; // #15810
                    win_s0_4_state = win_s0_carry; // #15811
                }
                const int32_t h_s_14 = (int32_t)(h_s_14_state); // #15812
                const int32_t pend_ok_out_4 = (int32_t)(pend_ok_out_4_state); // #15813
                const int32_t u_head_4 = (int32_t)(u_head_4_state); // #15814
                const int32_t u_s_2 = (int32_t)(u_s_2_state); // #15815
                const int32_t win_head_4 = (int32_t)(win_head_4_state); // #15816
                const int32_t win_s0_4 = (int32_t)(win_s0_4_state); // #15817
                h_s_15_state = h_s_14; // #15818
                pend_ok_out_5_state = pend_ok_out_4; // #15819
                u_head_5_state = u_head_4; // #15820
                u_s_3_state = u_s_2; // #15821
                win_head_5_state = win_head_4; // #15822
                win_s0_5_state = win_s0_4; // #15823
            } else {
                h_s_15_state = h_ub_slot_carry; // #15824
                pend_ok_out_5_state = pend_ok_carry; // #15825
                u_head_5_state = u_head_carry; // #15826
                u_s_3_state = u_s_carry; // #15827
                win_head_5_state = win_head_carry; // #15828
                win_s0_5_state = win_s0_carry; // #15829
            }
            const int32_t h_s_15 = (int32_t)(h_s_15_state); // #15830
            const int32_t pend_ok_out_5 = (int32_t)(pend_ok_out_5_state); // #15831
            const int32_t u_head_5 = (int32_t)(u_head_5_state); // #15832
            const int32_t u_s_3 = (int32_t)(u_s_3_state); // #15833
            const int32_t win_head_5 = (int32_t)(win_head_5_state); // #15834
            const int32_t win_s0_5 = (int32_t)(win_s0_5_state); // #15835
            WAIT_CUBE<PIPE_S>(2); // #7428
            if (s0_active_b) { // #16750
                if (s0_rows_b) { // #7505
                    const GMTensor<int32_t> view_924 = sorted_token_row[(m0_g_2 + sb_row)]; // #7429 #7433
                    gm_to_ub_pad(ub_idx, view_924, 1, local_vm_g_2 * 4, 0, 0); // #16485 #7434
                    ev_idx_ready.set(); // #7435
                    ev_idx_ready.wait(); // #7436
                    ev_s0_valid.wait(); // #7437
                    const int32_t rc_n_1 = Min(32, Max(local_vm_g_2, 0)); // #7439 #7440
                    if (rc_n_1 > 0) { // #7441 #7504
                        const int32_t n_q_1 = rc_n_1 >> 2; // #7442
                        for (int32_t q_i_1 = 0; q_i_1 < n_q_1; q_i_1 += 1) { // #15836
                            const int32_t mul_198 = q_i_1 * 4; // #7443
                            const int32_t t0_1 = ub_idx.load(mul_198); // #7446
                            const int32_t t1_1 = ub_idx.load(mul_198 + 1); // #7447 #7449
                            const int32_t t2_1 = ub_idx.load(mul_198 + 2); // #7450 #7452
                            const int32_t t3_1 = ub_idx.load(mul_198 + 3); // #7453 #7455
                            const Tensor<uint8_t, Position::UB> view_925 =
                                ub_work.slot[1].as<uint8_t>()[(mul_198 * 160)]; // #7458
                            const GMTensor<uint8_t> view_926 = x_flat_mx4[(t0_1 * 160)]; // #7461
                            gm_to_ub_pad(view_925, view_926, 1, 160, 0, 0); // #7462
                            const Tensor<uint8_t, Position::UB> view_927 =
                                ub_work.slot[1].as<uint8_t>()[((mul_198 + 1) * 160)]; // #7456 #7466
                            const GMTensor<uint8_t> view_928 = x_flat_mx4[(t1_1 * 160)]; // #7469
                            gm_to_ub_pad(view_927, view_928, 1, 160, 0, 0); // #7470
                            const Tensor<uint8_t, Position::UB> view_929 =
                                ub_work.slot[1].as<uint8_t>()[((mul_198 + 2) * 160)]; // #7464 #7474
                            const GMTensor<uint8_t> view_930 = x_flat_mx4[(t2_1 * 160)]; // #7477
                            gm_to_ub_pad(view_929, view_930, 1, 160, 0, 0); // #7478
                            const Tensor<uint8_t, Position::UB> view_931 =
                                ub_work.slot[1].as<uint8_t>()[((mul_198 + 3) * 160)]; // #7472 #7482
                            const GMTensor<uint8_t> view_932 = x_flat_mx4[(t3_1 * 160)]; // #7485
                            gm_to_ub_pad(view_931, view_932, 1, 160, 0, 0); // #7486
                        }
                        const int32_t q_base_1 = n_q_1 * 4; // #7489
                        const int32_t rem_r_1 = rc_n_1 - q_base_1; // #7490
                        for (int32_t r_rem_1 = 0; r_rem_1 < rem_r_1; r_rem_1 += 1) { // #15837
                            const int32_t r_i_1 = q_base_1 + r_rem_1; // #7492
                            const int32_t tok_row_1 = ub_idx.load(r_i_1); // #7494
                            const Tensor<uint8_t, Position::UB> view_933 =
                                ub_work.slot[1].as<uint8_t>()[(r_i_1 * 160)]; // #7497
                            const GMTensor<uint8_t> view_934 = x_flat_mx4[(tok_row_1 * 160)]; // #7500
                            gm_to_ub_pad(view_933, view_934, 1, 160, 0, 0); // #7501
                        }
                    }
                }
            }
            int32_t comp_slot_3_state = comp_slot_carry; // #16751
            int32_t h_ub_slot_12_state = h_s_15; // #15839
            int32_t load_slot_4_state = load_slot_carry; // #16752
            int32_t pend_cidx_3_state = pend_cidx_carry; // #16753
            int32_t pend_hcol_1_state = pend_hcol_carry; // #16754
            int32_t pend_ok_1_state = pend_ok_out_5; // #15843
            int32_t pend_s_1_state = pend_s_carry; // #16755
            int32_t u_head_13_state = u_head_5; // #15845
            int32_t u_s_11_state = u_s_3; // #15846
            int32_t win_head_12_state = win_head_5; // #15847
            int32_t win_s0_12_state = win_s0_5; // #15848
            for (int32_t k2 = 0; k2 < 5; k2 += 1) { // #16836
                const int32_t comp_slot_carry_1 = (int32_t)(comp_slot_3_state); // #16756
                const int32_t h_ub_slot_carry_1 = (int32_t)(h_ub_slot_12_state); // #15850
                const int32_t load_slot_carry_1 = (int32_t)(load_slot_4_state); // #16757
                const int32_t pend_cidx_carry_1 = (int32_t)(pend_cidx_3_state); // #16758
                const int32_t pend_hcol_carry_1 = (int32_t)(pend_hcol_1_state); // #16759
                const int32_t pend_ok_carry_1 = (int32_t)(pend_ok_1_state); // #15854
                const int32_t pend_s_carry_1 = (int32_t)(pend_s_1_state); // #16760
                const int32_t u_head_carry_1 = (int32_t)(u_head_13_state); // #15856
                const int32_t u_s_carry_1 = (int32_t)(u_s_11_state); // #15857
                const int32_t win_head_carry_1 = (int32_t)(win_head_12_state); // #15858
                const int32_t win_s0_carry_1 = (int32_t)(win_s0_12_state); // #15859
                WAIT_CUBE<PIPE_S>(1); // #7507
                if (local_vm_b) { // #7756
                    const Tensor<bfloat16_t, Position::UB> g_cv0 = ub_cv_g.slot[0]; // #7508
                    const Tensor<bfloat16_t, Position::UB> u_cv0 = ub_cv_u.slot[0]; // #7509
                    const Tensor<half, Position::UB> g_f16_0 = ub_cv_g.slot[0].as<half>(); // #7510
                    const Tensor<half, Position::UB> u_f16_0 = ub_cv_u.slot[0].as<half>(); // #7511
                    const Tensor<bfloat16_t, Position::UB> view_935 = ub_cv_u.slot[0]; // #7512
                    const Tensor<half, Position::UB> view_936 = ub_cv_u.slot[0].as<half>(); // #7513
                    const Tensor<half, Position::UB> cg_cv0 = ub_cv_u.slot[0].as<half>(); // #7514
                    const Tensor<bfloat16_t, Position::UB> view_937 = ub_cv_u.slot[0][2048]; // #7515
                    const Tensor<uint32_t, Position::UB> view_938 = ub_cv_u.slot[0].as<uint32_t>()[1024]; // #7516
                    const Tensor<uint32_t, Position::UB> inv_cv0 = ub_cv_u.slot[0].as<uint32_t>()[1024]; // #7517
                    const Tensor<uint8_t, Position::UB> slot_570 = ub_h_q.get(h_ub_slot_carry_1); // #7518
                    const Tensor<uint8_t, Position::UB> h_q_64_0 = ub_h_q.get(h_ub_slot_carry_1); // #7519
                    ev_h_valid.wait(); // #7520
                    const Tensor<uint8_t, Position::UB> view_939 = ub_h_q.get(h_ub_slot_carry_1); // #7521
                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp4_128_f16_2r(g_f16_0.ptr(), u_f16_0.ptr(),
                        g_cv0.ptr(), cg_cv0.ptr(), inv_cv0.ptr(), view_939.ptr(), ub_h_s0.ptr(),
                        (int32_t)(local_vm)); // #7755
                }
                VEC_READY<PIPE_V>(1); // #7757
                if (k2 < 2) { // #16761 #16763
                    if (s0_active_b) { // #16762
                        if (s0_rows_b) { // #7829
                            const int32_t rc_lo_1 = ((k2 * 2) + 1) * 32; // #7759 #7760 #7761
                            const int32_t rc_n_2 = Min(32, Max(local_vm_g_2 - rc_lo_1, 0)); // #7762 #7763 #7764
                            if (rc_n_2 > 0) { // #7765 #7828
                                const int32_t n_q_2 = rc_n_2 >> 2; // #7766
                                for (int32_t q_i_2 = 0; q_i_2 < n_q_2; q_i_2 += 1) { // #15860
                                    const int32_t r0_9 = rc_lo_1 + (q_i_2 * 4); // #7767 #7768
                                    const int32_t t0_2 = ub_idx.load(r0_9); // #7770
                                    const int32_t t1_2 = ub_idx.load(r0_9 + 1); // #7771 #7773
                                    const int32_t t2_2 = ub_idx.load(r0_9 + 2); // #7774 #7776
                                    const int32_t t3_2 = ub_idx.load(r0_9 + 3); // #7777 #7779
                                    const Tensor<uint8_t, Position::UB> view_940 =
                                        ub_work.slot[1].as<uint8_t>()[(r0_9 * 160)]; // #7782
                                    const GMTensor<uint8_t> view_941 = x_flat_mx4[(t0_2 * 160)]; // #7785
                                    gm_to_ub_pad(view_940, view_941, 1, 160, 0, 0); // #7786
                                    const Tensor<uint8_t, Position::UB> view_942 =
                                        ub_work.slot[1].as<uint8_t>()[((r0_9 + 1) * 160)]; // #7780 #7790
                                    const GMTensor<uint8_t> view_943 = x_flat_mx4[(t1_2 * 160)]; // #7793
                                    gm_to_ub_pad(view_942, view_943, 1, 160, 0, 0); // #7794
                                    const Tensor<uint8_t, Position::UB> view_944 =
                                        ub_work.slot[1].as<uint8_t>()[((r0_9 + 2) * 160)]; // #7788 #7798
                                    const GMTensor<uint8_t> view_945 = x_flat_mx4[(t2_2 * 160)]; // #7801
                                    gm_to_ub_pad(view_944, view_945, 1, 160, 0, 0); // #7802
                                    const Tensor<uint8_t, Position::UB> view_946 =
                                        ub_work.slot[1].as<uint8_t>()[((r0_9 + 3) * 160)]; // #7796 #7806
                                    const GMTensor<uint8_t> view_947 = x_flat_mx4[(t3_2 * 160)]; // #7809
                                    gm_to_ub_pad(view_946, view_947, 1, 160, 0, 0); // #7810
                                }
                                const int32_t q_base_2 = n_q_2 * 4; // #7813
                                const int32_t rem_r_2 = rc_n_2 - q_base_2; // #7814
                                for (int32_t r_rem_2 = 0; r_rem_2 < rem_r_2; r_rem_2 += 1) { // #15861
                                    const int32_t r_i_2 = (rc_lo_1 + q_base_2) + r_rem_2; // #7815 #7816
                                    const int32_t tok_row_2 = ub_idx.load(r_i_2); // #7818
                                    const Tensor<uint8_t, Position::UB> view_948 =
                                        ub_work.slot[1].as<uint8_t>()[(r_i_2 * 160)]; // #7821
                                    const GMTensor<uint8_t> view_949 = x_flat_mx4[(tok_row_2 * 160)]; // #7824
                                    gm_to_ub_pad(view_948, view_949, 1, 160, 0, 0); // #7825
                                }
                            }
                        }
                    }
                }
                const bool cmp_217 = k2 >= 2; // #16769
                int32_t pend_cidx_2_state = 0; // #16770
                int32_t u_cidx_c_2_state = 0; // #16771
                int32_t u_hcol_c_2_state = 0; // #16772
                int32_t u_head_12_state = 0; // #16773
                int32_t u_mb_c_2_state = 0; // #16774
                int32_t u_ok_7_state = 0; // #16775
                int32_t u_s_10_state = 0; // #16776
                int32_t u_s_c_2_state = 0; // #16777
                int32_t win_head_11_state = 0; // #16778
                int32_t win_s0_11_state = 0; // #16779
                if (cmp_217) { // #16807
                    const bool cmp_218 = k2 < 5; // #16780
                    int32_t pend_cidx_1_state = 0; // #16781
                    int32_t u_cidx_c_1_state = 0; // #16782
                    int32_t u_hcol_c_1_state = 0; // #16783
                    int32_t u_head_11_state = 0; // #16784
                    int32_t u_mb_c_1_state = 0; // #16785
                    int32_t u_ok_6_state = 0; // #16786
                    int32_t u_s_9_state = 0; // #16787
                    int32_t u_s_c_1_state = 0; // #16788
                    int32_t win_head_10_state = 0; // #16789
                    int32_t win_s0_10_state = 0; // #16790
                    if (cmp_218) { // #16806
                        int32_t pend_cidx_out_5_state = 0; // #16796
                        int32_t u_cidx_out_4_state = 0; // #16797
                        int32_t u_hcol_out_4_state = 0; // #16798
                        int32_t u_head_10_state = 0; // #16799
                        int32_t u_mb_out_4_state = 0; // #16800
                        int32_t u_ok_5_state = 0; // #16801
                        int32_t u_s_8_state = 0; // #16802
                        int32_t u_s_out_3_state = 0; // #16803
                        int32_t win_head_9_state = 0; // #16804
                        int32_t win_s0_9_state = 0; // #16805
                        if (has_tok_b) { // #7909
                            const bool cmp_219 = u_head_carry_1 < head_ready_upto_8; // #7844
                            int32_t pend_cidx_out_4_state = 0; // #15892
                            int32_t u_cidx_out_3_state = 0; // #15893
                            int32_t u_hcol_out_3_state = 0; // #15894
                            int32_t u_head_9_state = 0; // #15895
                            int32_t u_mb_out_3_state = 0; // #15896
                            int32_t u_ok_4_state = 0; // #15897
                            int32_t u_s_7_state = 0; // #15898
                            int32_t u_s_out_2_state = 0; // #15899
                            int32_t win_head_8_state = 0; // #15900
                            int32_t win_s0_8_state = 0; // #15901
                            if (cmp_219) { // #7906
                                const bool cmp_220 = (u_s_carry_1 + 8) <= s_hi; // #7845 #7846
                                int32_t pend_cidx_out_3_state = 0; // #15902
                                int32_t u_cidx_out_2_state = 0; // #15903
                                int32_t u_hcol_out_2_state = 0; // #15904
                                int32_t u_head_8_state = 0; // #15905
                                int32_t u_mb_out_2_state = 0; // #15906
                                int32_t u_ok_3_state = 0; // #15907
                                int32_t u_s_6_state = 0; // #15908
                                int32_t u_s_out_1_state = 0; // #15909
                                int32_t win_head_7_state = 0; // #15910
                                int32_t win_s0_7_state = 0; // #15911
                                if (cmp_220) { // #7903
                                    const bool cmp_221 = win_head_carry_1 != u_head_carry_1; // #7847
                                    bool choice_2_state = false; // #15912
                                    if (cmp_221) { // #7852
                                        choice_2_state = true; // #15913
                                    } else {
                                        choice_2_state = u_s_carry_1 >= (win_s0_carry_1 + 64); // #7848 #7849 #15914
                                    }
                                    const bool choice_2 = (bool)(choice_2_state); // #15915
                                    int32_t pend_cidx_out_2_state = 0; // #15916
                                    int32_t win_head_6_state = 0; // #15917
                                    int32_t win_s0_6_state = 0; // #15918
                                    if (choice_2) { // #7887
                                        const bool cmp_223 = pend_ok_carry_1 != 0; // #7853
                                        int32_t pend_cidx_out_1_state = 0; // #15919
                                        if (cmp_223) { // #7863
                                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_save_prob_chunk_64(
                                                prob_win_raw.ptr(), (int32_t)(pend_cidx_carry_1)); // #7859
                                            pend_cidx_out_1_state = 8; // #15920
                                        } else {
                                            pend_cidx_out_1_state = pend_cidx_carry_1; // #15921
                                        }
                                        const int32_t pend_cidx_out_1 = (int32_t)(pend_cidx_out_1_state); // #15922
                                        ev_idx_s2m2.set(); // #7864
                                        ev_idx_s2m2.wait(); // #7865
                                        ev_pwin_v2m2.set(); // #7866
                                        ev_pwin_v2m2.wait(); // #7867
                                        const int32_t b_tok_1 = Min(64, s_hi - u_s_carry_1); // #7868 #7869
                                        const int32_t b_meta_1 = b_tok_1 * 6; // #7870
                                        const int32_t mul_201 = u_s_carry_1 * 6; // #7871
                                        const int32_t add_495 = mul_201 + b_meta_1; // #7873
                                        const GMTensor<int32_t> view_950 =
                                            row_to_sorted_pos[((u_head_carry_1 * S_pad_six) + mul_201)]; // #7875 #7874
                                        const int32_t mul_299 = b_meta_1 * 4; // #16486
                                        gm_to_ub_pad(r2s_win_ub, view_950, 1, mul_299, 0, 0); // #7876
                                        const GMTensor<float> view_951 =
                                            topk_probs[((u_head_carry_1 * S_six) + mul_201)]; // #7881 #7880
                                        gm_to_ub_pad(prob_win_ub, view_951, 1, mul_299, 0, 0); // #7882
                                        ev_idx_ready.set(); // #7883
                                        ev_idx_ready.wait(); // #7884
                                        pend_cidx_out_2_state = pend_cidx_out_1; // #15923
                                        win_head_6_state = u_head_carry_1; // #15924
                                        win_s0_6_state = u_s_carry_1; // #15925
                                    } else {
                                        pend_cidx_out_2_state = pend_cidx_carry_1; // #15926
                                        win_head_6_state = win_head_carry_1; // #15927
                                        win_s0_6_state = win_s0_carry_1; // #15928
                                    }
                                    const int32_t pend_cidx_out_2 = (int32_t)(pend_cidx_out_2_state); // #15929
                                    const int32_t win_head_6 = (int32_t)(win_head_6_state); // #15930
                                    const int32_t win_s0_6 = (int32_t)(win_s0_6_state); // #15931
                                    const int32_t u_cidx_out_1 =
                                        ((u_s_carry_1 - win_s0_6) >> 3) & 7; // #7889 #7890 #7891
                                    const int32_t u_mb_out_1 = (u_s_carry_1 - win_s0_6) * 6; // #7892 #7893
                                    const int32_t u_hcol_out_1 = u_head_carry_1 * 256; // #7894
                                    const int32_t u_s_4 = u_s_carry_1 + 8; // #7895
                                    const bool cmp_224 = u_s_4 >= s_hi; // #7896
                                    int32_t u_head_7_state = 0; // #15932
                                    int32_t u_s_5_state = 0; // #15933
                                    if (cmp_224) { // #7900
                                        u_head_7_state = u_head_carry_1 + 1; // #7897 #15934
                                        u_s_5_state = s_lo; // #15935
                                    } else {
                                        u_head_7_state = u_head_carry_1; // #15936
                                        u_s_5_state = u_s_4; // #15937
                                    }
                                    const int32_t u_head_7 = (int32_t)(u_head_7_state); // #15938
                                    const int32_t u_s_5 = (int32_t)(u_s_5_state); // #15939
                                    pend_cidx_out_3_state = pend_cidx_out_2; // #15940
                                    u_cidx_out_2_state = u_cidx_out_1; // #15941
                                    u_hcol_out_2_state = u_hcol_out_1; // #15942
                                    u_head_8_state = u_head_7; // #15943
                                    u_mb_out_2_state = u_mb_out_1; // #15944
                                    u_ok_3_state = 1; // #15945
                                    u_s_6_state = u_s_5; // #15946
                                    u_s_out_1_state = u_s_carry_1; // #15947
                                    win_head_7_state = win_head_6; // #15948
                                    win_s0_7_state = win_s0_6; // #15949
                                } else {
                                    pend_cidx_out_3_state = pend_cidx_carry_1; // #15950
                                    u_cidx_out_2_state = 0; // #15951
                                    u_hcol_out_2_state = 0; // #15952
                                    u_head_8_state = u_head_carry_1; // #15953
                                    u_mb_out_2_state = 0; // #15954
                                    u_ok_3_state = 0; // #15955
                                    u_s_6_state = u_s_carry_1; // #15956
                                    u_s_out_1_state = 0; // #15957
                                    win_head_7_state = win_head_carry_1; // #15958
                                    win_s0_7_state = win_s0_carry_1; // #15959
                                }
                                const int32_t pend_cidx_out_3 = (int32_t)(pend_cidx_out_3_state); // #15960
                                const int32_t u_cidx_out_2 = (int32_t)(u_cidx_out_2_state); // #15961
                                const int32_t u_hcol_out_2 = (int32_t)(u_hcol_out_2_state); // #15962
                                const int32_t u_head_8 = (int32_t)(u_head_8_state); // #15963
                                const int32_t u_mb_out_2 = (int32_t)(u_mb_out_2_state); // #15964
                                const int32_t u_ok_3 = (int32_t)(u_ok_3_state); // #15965
                                const int32_t u_s_6 = (int32_t)(u_s_6_state); // #15966
                                const int32_t u_s_out_1 = (int32_t)(u_s_out_1_state); // #15967
                                const int32_t win_head_7 = (int32_t)(win_head_7_state); // #15968
                                const int32_t win_s0_7 = (int32_t)(win_s0_7_state); // #15969
                                pend_cidx_out_4_state = pend_cidx_out_3; // #15970
                                u_cidx_out_3_state = u_cidx_out_2; // #15971
                                u_hcol_out_3_state = u_hcol_out_2; // #15972
                                u_head_9_state = u_head_8; // #15973
                                u_mb_out_3_state = u_mb_out_2; // #15974
                                u_ok_4_state = u_ok_3; // #15975
                                u_s_7_state = u_s_6; // #15976
                                u_s_out_2_state = u_s_out_1; // #15977
                                win_head_8_state = win_head_7; // #15978
                                win_s0_8_state = win_s0_7; // #15979
                            } else {
                                pend_cidx_out_4_state = pend_cidx_carry_1; // #15980
                                u_cidx_out_3_state = 0; // #15981
                                u_hcol_out_3_state = 0; // #15982
                                u_head_9_state = u_head_carry_1; // #15983
                                u_mb_out_3_state = 0; // #15984
                                u_ok_4_state = 0; // #15985
                                u_s_7_state = u_s_carry_1; // #15986
                                u_s_out_2_state = 0; // #15987
                                win_head_8_state = win_head_carry_1; // #15988
                                win_s0_8_state = win_s0_carry_1; // #15989
                            }
                            const int32_t pend_cidx_out_4 = (int32_t)(pend_cidx_out_4_state); // #15990
                            const int32_t u_cidx_out_3 = (int32_t)(u_cidx_out_3_state); // #15991
                            const int32_t u_hcol_out_3 = (int32_t)(u_hcol_out_3_state); // #15992
                            const int32_t u_head_9 = (int32_t)(u_head_9_state); // #15993
                            const int32_t u_mb_out_3 = (int32_t)(u_mb_out_3_state); // #15994
                            const int32_t u_ok_4 = (int32_t)(u_ok_4_state); // #15995
                            const int32_t u_s_7 = (int32_t)(u_s_7_state); // #15996
                            const int32_t u_s_out_2 = (int32_t)(u_s_out_2_state); // #15997
                            const int32_t win_head_8 = (int32_t)(win_head_8_state); // #15998
                            const int32_t win_s0_8 = (int32_t)(win_s0_8_state); // #15999
                            pend_cidx_out_5_state = pend_cidx_out_4; // #16000
                            u_cidx_out_4_state = u_cidx_out_3; // #16001
                            u_hcol_out_4_state = u_hcol_out_3; // #16002
                            u_head_10_state = u_head_9; // #16003
                            u_mb_out_4_state = u_mb_out_3; // #16004
                            u_ok_5_state = u_ok_4; // #16005
                            u_s_8_state = u_s_7; // #16006
                            u_s_out_3_state = u_s_out_2; // #16007
                            win_head_9_state = win_head_8; // #16008
                            win_s0_9_state = win_s0_8; // #16009
                        } else {
                            pend_cidx_out_5_state = pend_cidx_carry_1; // #16010
                            u_cidx_out_4_state = 0; // #16011
                            u_hcol_out_4_state = 0; // #16012
                            u_head_10_state = u_head_carry_1; // #16013
                            u_mb_out_4_state = 0; // #16014
                            u_ok_5_state = 0; // #16015
                            u_s_8_state = u_s_carry_1; // #16016
                            u_s_out_3_state = 0; // #16017
                            win_head_9_state = win_head_carry_1; // #16018
                            win_s0_9_state = win_s0_carry_1; // #16019
                        }
                        const int32_t pend_cidx_out_5 = (int32_t)(pend_cidx_out_5_state); // #16020
                        const int32_t u_cidx_out_4 = (int32_t)(u_cidx_out_4_state); // #16021
                        const int32_t u_hcol_out_4 = (int32_t)(u_hcol_out_4_state); // #16022
                        const int32_t u_head_10 = (int32_t)(u_head_10_state); // #16023
                        const int32_t u_mb_out_4 = (int32_t)(u_mb_out_4_state); // #16024
                        const int32_t u_ok_5 = (int32_t)(u_ok_5_state); // #16025
                        const int32_t u_s_8 = (int32_t)(u_s_8_state); // #16026
                        const int32_t u_s_out_3 = (int32_t)(u_s_out_3_state); // #16027
                        const int32_t win_head_9 = (int32_t)(win_head_9_state); // #16028
                        const int32_t win_s0_9 = (int32_t)(win_s0_9_state); // #16029
                        pend_cidx_1_state = pend_cidx_out_5; // #16030
                        u_cidx_c_1_state = u_cidx_out_4; // #16031
                        u_hcol_c_1_state = u_hcol_out_4; // #16032
                        u_head_11_state = u_head_10; // #16033
                        u_mb_c_1_state = u_mb_out_4; // #16034
                        u_ok_6_state = u_ok_5; // #16035
                        u_s_9_state = u_s_8; // #16036
                        u_s_c_1_state = u_s_out_3; // #16037
                        win_head_10_state = win_head_9; // #16038
                        win_s0_10_state = win_s0_9; // #16039
                    } else {
                        pend_cidx_1_state = pend_cidx_carry_1; // #16040
                        u_cidx_c_1_state = 0; // #16041
                        u_hcol_c_1_state = 0; // #16042
                        u_head_11_state = u_head_carry_1; // #16043
                        u_mb_c_1_state = 0; // #16044
                        u_ok_6_state = 0; // #16045
                        u_s_9_state = u_s_carry_1; // #16046
                        u_s_c_1_state = 0; // #16047
                        win_head_10_state = win_head_carry_1; // #16048
                        win_s0_10_state = win_s0_carry_1; // #16049
                    }
                    const int32_t pend_cidx_1 = (int32_t)(pend_cidx_1_state); // #16050
                    const int32_t u_cidx_c_1 = (int32_t)(u_cidx_c_1_state); // #16051
                    const int32_t u_hcol_c_1 = (int32_t)(u_hcol_c_1_state); // #16052
                    const int32_t u_head_11 = (int32_t)(u_head_11_state); // #16053
                    const int32_t u_mb_c_1 = (int32_t)(u_mb_c_1_state); // #16054
                    const int32_t u_ok_6 = (int32_t)(u_ok_6_state); // #16055
                    const int32_t u_s_9 = (int32_t)(u_s_9_state); // #16056
                    const int32_t u_s_c_1 = (int32_t)(u_s_c_1_state); // #16057
                    const int32_t win_head_10 = (int32_t)(win_head_10_state); // #16058
                    const int32_t win_s0_10 = (int32_t)(win_s0_10_state); // #16059
                    pend_cidx_2_state = pend_cidx_1; // #16060
                    u_cidx_c_2_state = u_cidx_c_1; // #16061
                    u_hcol_c_2_state = u_hcol_c_1; // #16062
                    u_head_12_state = u_head_11; // #16063
                    u_mb_c_2_state = u_mb_c_1; // #16064
                    u_ok_7_state = u_ok_6; // #16065
                    u_s_10_state = u_s_9; // #16066
                    u_s_c_2_state = u_s_c_1; // #16067
                    win_head_11_state = win_head_10; // #16068
                    win_s0_11_state = win_s0_10; // #16069
                } else {
                    pend_cidx_2_state = pend_cidx_carry_1; // #16070
                    u_cidx_c_2_state = 0; // #16071
                    u_hcol_c_2_state = 0; // #16072
                    u_head_12_state = u_head_carry_1; // #16073
                    u_mb_c_2_state = 0; // #16074
                    u_ok_7_state = 0; // #16075
                    u_s_10_state = u_s_carry_1; // #16076
                    u_s_c_2_state = 0; // #16077
                    win_head_11_state = win_head_carry_1; // #16078
                    win_s0_11_state = win_s0_carry_1; // #16079
                }
                const int32_t pend_cidx_2 = (int32_t)(pend_cidx_2_state); // #16080
                const int32_t u_cidx_c_2 = (int32_t)(u_cidx_c_2_state); // #16081
                const int32_t u_hcol_c_2 = (int32_t)(u_hcol_c_2_state); // #16082
                const int32_t u_head_12 = (int32_t)(u_head_12_state); // #16083
                const int32_t u_mb_c_2 = (int32_t)(u_mb_c_2_state); // #16084
                const int32_t u_ok_7 = (int32_t)(u_ok_7_state); // #16085
                const int32_t u_s_10 = (int32_t)(u_s_10_state); // #16086
                const int32_t u_s_c_2 = (int32_t)(u_s_c_2_state); // #16087
                const int32_t win_head_11 = (int32_t)(win_head_11_state); // #16088
                const int32_t win_s0_11 = (int32_t)(win_s0_11_state); // #16089
                const bool u_ok_b = u_ok_7 != 0; // #7916
                ev_gu_valid.wait(); // #7917
                if (u_ok_b) { // #8012
                    const Tensor<bfloat16_t, Position::UB> slot_571 =
                        ub_work.slot[(load_slot_carry_1 & 1)]; // #7918 #7919
                    const Tensor<bfloat16_t, Position::UB> y_in0_1 = ub_work.slot[(load_slot_carry_1 & 1)]; // #7920
                    for (int32_t k_lo = 0; k_lo < 3; k_lo += 1) { // #16090
                        const int32_t r_off_10 = k_lo * 8; // #7921
                        const int32_t bk = u_mb_c_2 + k_lo; // #7922
                        const int32_t pos0_1 = r2s_win_ub.load(bk); // #7924
                        const int32_t pos1_1 = r2s_win_ub.load(bk + 6); // #7925 #7927
                        const int32_t pos2_1 = r2s_win_ub.load(bk + 12); // #7928 #7930
                        const int32_t pos3_1 = r2s_win_ub.load(bk + 18); // #7931 #7933
                        const int32_t pos4_1 = r2s_win_ub.load(bk + 24); // #7934 #7936
                        const int32_t pos5_1 = r2s_win_ub.load(bk + 30); // #7937 #7939
                        const int32_t pos6 = r2s_win_ub.load(bk + 36); // #7940 #7942
                        const int32_t pos7 = r2s_win_ub.load(bk + 42); // #7943 #7945
                        const Tensor<bfloat16_t, Position::UB> view_952 =
                            ub_work.slot[(load_slot_carry_1 & 1)][(r_off_10 * 256)]; // #7949
                        const GMTensor<bfloat16_t> view_953 = sorted_output[(pos0_1 * 256)]; // #7952
                        gm_to_ub_pad(view_952, view_953, 1, 512, 0, 0, false, 0, 4); // #7953
                        const Tensor<bfloat16_t, Position::UB> view_954 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((r_off_10 + 1) * 256)]; // #7947 #7957
                        const GMTensor<bfloat16_t> view_955 = sorted_output[(pos1_1 * 256)]; // #7960
                        gm_to_ub_pad(view_954, view_955, 1, 512, 0, 0, false, 0, 4); // #7961
                        const Tensor<bfloat16_t, Position::UB> view_956 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((r_off_10 + 2) * 256)]; // #7955 #7965
                        const GMTensor<bfloat16_t> view_957 = sorted_output[(pos2_1 * 256)]; // #7968
                        gm_to_ub_pad(view_956, view_957, 1, 512, 0, 0, false, 0, 4); // #7969
                        const Tensor<bfloat16_t, Position::UB> view_958 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((r_off_10 + 3) * 256)]; // #7963 #7973
                        const GMTensor<bfloat16_t> view_959 = sorted_output[(pos3_1 * 256)]; // #7976
                        gm_to_ub_pad(view_958, view_959, 1, 512, 0, 0, false, 0, 4); // #7977
                        const Tensor<bfloat16_t, Position::UB> view_960 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((r_off_10 + 4) * 256)]; // #7971 #7981
                        const GMTensor<bfloat16_t> view_961 = sorted_output[(pos4_1 * 256)]; // #7984
                        gm_to_ub_pad(view_960, view_961, 1, 512, 0, 0, false, 0, 4); // #7985
                        const Tensor<bfloat16_t, Position::UB> view_962 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((r_off_10 + 5) * 256)]; // #7979 #7989
                        const GMTensor<bfloat16_t> view_963 = sorted_output[(pos5_1 * 256)]; // #7992
                        gm_to_ub_pad(view_962, view_963, 1, 512, 0, 0, false, 0, 4); // #7993
                        const Tensor<bfloat16_t, Position::UB> view_964 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((r_off_10 + 6) * 256)]; // #7987 #7997
                        const GMTensor<bfloat16_t> view_965 = sorted_output[(pos6 * 256)]; // #8000
                        gm_to_ub_pad(view_964, view_965, 1, 512, 0, 0, false, 0, 4); // #8001
                        const Tensor<bfloat16_t, Position::UB> view_966 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((r_off_10 + 7) * 256)]; // #7995 #8005
                        const GMTensor<bfloat16_t> view_967 = sorted_output[(pos7 * 256)]; // #8008
                        gm_to_ub_pad(view_966, view_967, 1, 512, 0, 0, false, 0, 4); // #8009
                    }
                }
                WAIT_CUBE<PIPE_S>(1); // #8013
                if (local_vm_b) { // #8261
                    const Tensor<bfloat16_t, Position::UB> g_cv1 = ub_cv_g.slot[1]; // #8014
                    const Tensor<bfloat16_t, Position::UB> u_cv1 = ub_cv_u.slot[1]; // #8015
                    const Tensor<half, Position::UB> g_f16_1 = ub_cv_g.slot[1].as<half>(); // #8016
                    const Tensor<half, Position::UB> u_f16_1 = ub_cv_u.slot[1].as<half>(); // #8017
                    const Tensor<bfloat16_t, Position::UB> view_968 = ub_cv_u.slot[1]; // #8018
                    const Tensor<half, Position::UB> view_969 = ub_cv_u.slot[1].as<half>(); // #8019
                    const Tensor<half, Position::UB> cg_cv1 = ub_cv_u.slot[1].as<half>(); // #8020
                    const Tensor<bfloat16_t, Position::UB> view_970 = ub_cv_u.slot[1][2048]; // #8021
                    const Tensor<uint32_t, Position::UB> view_971 = ub_cv_u.slot[1].as<uint32_t>()[1024]; // #8022
                    const Tensor<uint32_t, Position::UB> inv_cv1 = ub_cv_u.slot[1].as<uint32_t>()[1024]; // #8023
                    const Tensor<uint8_t, Position::UB> slot_572 = ub_h_q.get(h_ub_slot_carry_1); // #8024
                    const Tensor<uint8_t, Position::UB> h_q_64_1 = ub_h_q.get(h_ub_slot_carry_1); // #8025
                    const Tensor<uint8_t, Position::UB> view_972 = ub_h_q.get(h_ub_slot_carry_1)[64]; // #8026
                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_swiglu7_mxfp4_128_f16_2r_1(g_f16_1.ptr(), u_f16_1.ptr(),
                        g_cv1.ptr(), cg_cv1.ptr(), inv_cv1.ptr(), view_972.ptr(), ub_h_s1.ptr(),
                        (int32_t)(local_vm)); // #8260
                }
                VEC_READY<PIPE_V>(1); // #8262
                if (u_ok_b) { // #8358
                    const Tensor<bfloat16_t, Position::UB> slot_573 =
                        ub_work.slot[(load_slot_carry_1 & 1)]; // #8263 #8264
                    const Tensor<bfloat16_t, Position::UB> y_in1_1 =
                        ub_work.slot[(load_slot_carry_1 & 1)][6144]; // #8265
                    for (int32_t k_hi_idx = 0; k_hi_idx < 3; k_hi_idx += 1) { // #16091
                        const int32_t r_off_11 = k_hi_idx * 8; // #8266
                        const int32_t bk_1 = (u_mb_c_2 + 3) + k_hi_idx; // #8267 #8268
                        const int32_t pos0_2 = r2s_win_ub.load(bk_1); // #8270
                        const int32_t pos1_2 = r2s_win_ub.load(bk_1 + 6); // #8271 #8273
                        const int32_t pos2_2 = r2s_win_ub.load(bk_1 + 12); // #8274 #8276
                        const int32_t pos3_2 = r2s_win_ub.load(bk_1 + 18); // #8277 #8279
                        const int32_t pos4_2 = r2s_win_ub.load(bk_1 + 24); // #8280 #8282
                        const int32_t pos5_2 = r2s_win_ub.load(bk_1 + 30); // #8283 #8285
                        const int32_t pos6_1 = r2s_win_ub.load(bk_1 + 36); // #8286 #8288
                        const int32_t pos7_1 = r2s_win_ub.load(bk_1 + 42); // #8289 #8291
                        const Tensor<bfloat16_t, Position::UB> view_973 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((24 + r_off_11) * 256)]; // #8295
                        const GMTensor<bfloat16_t> view_974 = sorted_output[(pos0_2 * 256)]; // #8298
                        gm_to_ub_pad(view_973, view_974, 1, 512, 0, 0, false, 0, 4); // #8299
                        const Tensor<bfloat16_t, Position::UB> view_975 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((24 + (r_off_11 + 1)) * 256)]; // #8293 #8303
                        const GMTensor<bfloat16_t> view_976 = sorted_output[(pos1_2 * 256)]; // #8306
                        gm_to_ub_pad(view_975, view_976, 1, 512, 0, 0, false, 0, 4); // #8307
                        const Tensor<bfloat16_t, Position::UB> view_977 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((24 + (r_off_11 + 2)) * 256)]; // #8301 #8311
                        const GMTensor<bfloat16_t> view_978 = sorted_output[(pos2_2 * 256)]; // #8314
                        gm_to_ub_pad(view_977, view_978, 1, 512, 0, 0, false, 0, 4); // #8315
                        const Tensor<bfloat16_t, Position::UB> view_979 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((24 + (r_off_11 + 3)) * 256)]; // #8309 #8319
                        const GMTensor<bfloat16_t> view_980 = sorted_output[(pos3_2 * 256)]; // #8322
                        gm_to_ub_pad(view_979, view_980, 1, 512, 0, 0, false, 0, 4); // #8323
                        const Tensor<bfloat16_t, Position::UB> view_981 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((24 + (r_off_11 + 4)) * 256)]; // #8317 #8327
                        const GMTensor<bfloat16_t> view_982 = sorted_output[(pos4_2 * 256)]; // #8330
                        gm_to_ub_pad(view_981, view_982, 1, 512, 0, 0, false, 0, 4); // #8331
                        const Tensor<bfloat16_t, Position::UB> view_983 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((24 + (r_off_11 + 5)) * 256)]; // #8325 #8335
                        const GMTensor<bfloat16_t> view_984 = sorted_output[(pos5_2 * 256)]; // #8338
                        gm_to_ub_pad(view_983, view_984, 1, 512, 0, 0, false, 0, 4); // #8339
                        const Tensor<bfloat16_t, Position::UB> view_985 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((24 + (r_off_11 + 6)) * 256)]; // #8333 #8343
                        const GMTensor<bfloat16_t> view_986 = sorted_output[(pos6_1 * 256)]; // #8346
                        gm_to_ub_pad(view_985, view_986, 1, 512, 0, 0, false, 0, 4); // #8347
                        const Tensor<bfloat16_t, Position::UB> view_987 =
                            ub_work.slot[(load_slot_carry_1 & 1)][((24 + (r_off_11 + 7)) * 256)]; // #8341 #8351
                        const GMTensor<bfloat16_t> view_988 = sorted_output[(pos7_1 * 256)]; // #8354
                        gm_to_ub_pad(view_987, view_988, 1, 512, 0, 0, false, 0, 4); // #8355
                    }
                }
                ev_gu_ready.set(); // #8359
                const int32_t load_slot_1 = load_slot_carry_1 + 1; // #16808
                int32_t h_ub_slot_4_state = 0; // #16809
                if (local_vm_b) { // #8393
                    const Tensor<uint32_t, Position::UB> view_989 = ub_h_s0.as<uint32_t>(); // #8361
                    const Tensor<uint32_t, Position::UB> view_990 = ub_h_s0.as<uint32_t>(); // #8362
                    const Tensor<uint32_t, Position::UB> view_991 = ub_h_s1.as<uint32_t>(); // #8363
                    const Tensor<uint32_t, Position::UB> view_992 = ub_h_s1.as<uint32_t>(); // #8364
                    const Tensor<uint8_t, Position::UB> slot_574 = ub_h_sp.get(h_ub_slot_carry_1); // #8365
                    const Tensor<uint32_t, Position::UB> view_993 =
                        ub_h_sp.get(h_ub_slot_carry_1).as<uint32_t>(); // #8366
                    const Tensor<uint32_t, Position::UB> view_994 =
                        ub_h_sp.get(h_ub_slot_carry_1).as<uint32_t>(); // #8367
                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_zip_s4_to_s8(
                        view_990.ptr(), view_992.ptr(), view_994.ptr(), (int32_t)(local_vm)); // #8368
                    ev_h_ready.set(); // #8369
                    ev_h_ready.wait(); // #8370
                    const int32_t h_row = (k2 * 256) + sb_row; // #8371 #8372
                    const int32_t add_560 = h_row_base_w + h_row; // #8373
                    const GMTensor<uint8_t> view_995 = h_ws[(add_560 * 128)]; // #8377
                    const Tensor<uint8_t, Position::UB> slot_575 = ub_h_q.get(h_ub_slot_carry_1); // #8378
                    ub_to_gm_pad(view_995, slot_575, 1, local_vm * 128, 0, 0); // #8379 #8380
                    const GMTensor<uint8_t> view_996 = h_scale_ws[(add_560 * 8)]; // #8385
                    const Tensor<uint8_t, Position::UB> slot_576 = ub_h_sp.get(h_ub_slot_carry_1); // #8386
                    ub_to_gm_pad(view_996, slot_576, 1, local_vm * 8, 0, 0); // #8387 #8388
                    ev_h_valid.set(); // #8389
                    h_ub_slot_4_state = h_ub_slot_carry_1 + 1; // #8390 #16093
                } else {
                    h_ub_slot_4_state = h_ub_slot_carry_1; // #16094
                }
                const int32_t h_ub_slot_4 = (int32_t)(h_ub_slot_4_state); // #16095
                const bool cmp_225 = k2 == 0; // #16810
                int32_t h_ub_slot_9_state = 0; // #16811
                if (cmp_225) { // #16819
                    if (s0_active_b) { // #16812
                        if (s0_rows_b) { // #8462
                            const int32_t rc_n_3 = Min(32, Max(local_vm_g_2 - 64, 0)); // #8395 #8396 #8397
                            if (rc_n_3 > 0) { // #8398 #8461
                                const int32_t n_q_3 = rc_n_3 >> 2; // #8399
                                for (int32_t q_i_3 = 0; q_i_3 < n_q_3; q_i_3 += 1) { // #16097
                                    const int32_t r0_10 = 64 + (q_i_3 * 4); // #8400 #8401
                                    const int32_t t0_3 = ub_idx.load(r0_10); // #8403
                                    const int32_t t1_3 = ub_idx.load(r0_10 + 1); // #8404 #8406
                                    const int32_t t2_3 = ub_idx.load(r0_10 + 2); // #8407 #8409
                                    const int32_t t3_3 = ub_idx.load(r0_10 + 3); // #8410 #8412
                                    const Tensor<uint8_t, Position::UB> view_997 =
                                        ub_work.slot[1].as<uint8_t>()[(r0_10 * 160)]; // #8415
                                    const GMTensor<uint8_t> view_998 = x_flat_mx4[(t0_3 * 160)]; // #8418
                                    gm_to_ub_pad(view_997, view_998, 1, 160, 0, 0); // #8419
                                    const Tensor<uint8_t, Position::UB> view_999 =
                                        ub_work.slot[1].as<uint8_t>()[((r0_10 + 1) * 160)]; // #8413 #8423
                                    const GMTensor<uint8_t> view_1000 = x_flat_mx4[(t1_3 * 160)]; // #8426
                                    gm_to_ub_pad(view_999, view_1000, 1, 160, 0, 0); // #8427
                                    const Tensor<uint8_t, Position::UB> view_1001 =
                                        ub_work.slot[1].as<uint8_t>()[((r0_10 + 2) * 160)]; // #8421 #8431
                                    const GMTensor<uint8_t> view_1002 = x_flat_mx4[(t2_3 * 160)]; // #8434
                                    gm_to_ub_pad(view_1001, view_1002, 1, 160, 0, 0); // #8435
                                    const Tensor<uint8_t, Position::UB> view_1003 =
                                        ub_work.slot[1].as<uint8_t>()[((r0_10 + 3) * 160)]; // #8429 #8439
                                    const GMTensor<uint8_t> view_1004 = x_flat_mx4[(t3_3 * 160)]; // #8442
                                    gm_to_ub_pad(view_1003, view_1004, 1, 160, 0, 0); // #8443
                                }
                                const int32_t q_base_3 = n_q_3 * 4; // #8446
                                const int32_t rem_r_3 = rc_n_3 - q_base_3; // #8447
                                for (int32_t r_rem_3 = 0; r_rem_3 < rem_r_3; r_rem_3 += 1) { // #16098
                                    const int32_t r_i_3 = (64 + q_base_3) + r_rem_3; // #8448 #8449
                                    const int32_t tok_row_3 = ub_idx.load(r_i_3); // #8451
                                    const Tensor<uint8_t, Position::UB> view_1005 =
                                        ub_work.slot[1].as<uint8_t>()[(r_i_3 * 160)]; // #8454
                                    const GMTensor<uint8_t> view_1006 = x_flat_mx4[(tok_row_3 * 160)]; // #8457
                                    gm_to_ub_pad(view_1005, view_1006, 1, 160, 0, 0); // #8458
                                }
                            }
                        }
                    }
                    h_ub_slot_9_state = h_ub_slot_4; // #16099
                } else {
                    const bool cmp_227 = k2 == 1; // #16813
                    int32_t h_ub_slot_8_state = 0; // #16814
                    if (cmp_227) { // #16818
                        int32_t h_ub_slot_7_state = 0; // #16815
                        if (s0_active_b) { // #16817
                            WAIT_CUBE<PIPE_S>(0); // #8465
                            int32_t h_ub_slot_6_state = 0; // #16816
                            if (s0_rows_b) { // #8496
                                ev_s0_ready.set(); // #8466
                                ev_s0_idx_s2m2.set(); // #8467
                                ev_s0_idx_s2m2.wait(); // #8468
                                ev_s0_ready.wait(); // #8469
                                ev_h_valid.wait(); // #8470
                                const Tensor<uint8_t, Position::UB> slot_577 = ub_h_q.get(h_ub_slot_4); // #8471
                                const Tensor<uint8_t, Position::UB> slot_578 = ub_h_sp.get(h_ub_slot_4); // #8472
                                local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_split_mx4_160(
                                    s0_ub.ptr(), slot_577.ptr(), slot_578.ptr(), (int32_t)(local_vm_g_2)); // #8473
                                ev_h_ready.set(); // #8474
                                ev_h_ready.wait(); // #8475
                                const int32_t add_583 = x_row_base_w_2 + sb_row; // #8476
                                const GMTensor<uint8_t> view_1007 = x_ws[(add_583 * 128)]; // #8480
                                const Tensor<uint8_t, Position::UB> slot_579 = ub_h_q.get(h_ub_slot_4); // #8481
                                ub_to_gm_pad(view_1007, slot_579, 1, local_vm_g_2 * 128, 0, 0); // #8482 #8483
                                const GMTensor<uint8_t> view_1008 = x_scale_ws[(add_583 * 8)]; // #8488
                                const Tensor<uint8_t, Position::UB> slot_580 = ub_h_sp.get(h_ub_slot_4); // #8489
                                ub_to_gm_pad(view_1008, slot_580, 1, local_vm_g_2 * 8, 0, 0); // #8490 #8491
                                ev_h_valid.set(); // #8492
                                h_ub_slot_6_state = h_ub_slot_4 + 1; // #8493 #16103
                            } else {
                                h_ub_slot_6_state = h_ub_slot_4; // #16104
                            }
                            const int32_t h_ub_slot_6 = (int32_t)(h_ub_slot_6_state); // #16105
                            VEC_READY<PIPE_MTE3>(0); // #8497
                            h_ub_slot_7_state = h_ub_slot_6; // #16106
                        } else {
                            h_ub_slot_7_state = h_ub_slot_4; // #16107
                        }
                        h_ub_slot_8_state = (int32_t)(h_ub_slot_7_state); // #16108 #16109
                    } else {
                        h_ub_slot_8_state = h_ub_slot_4; // #16110
                    }
                    h_ub_slot_9_state = (int32_t)(h_ub_slot_8_state); // #16111 #16112
                }
                const int32_t h_ub_slot_9 = (int32_t)(h_ub_slot_9_state); // #16113
                ev_gu_ready.wait(); // #8507
                const bool cmp_228 = pend_ok_carry_1 != 0; // #8508
                int32_t h_ub_slot_11_state = 0; // #16820
                if (cmp_228) { // #8534
                    const Tensor<bfloat16_t, Position::UB> slot_581 =
                        ub_work.slot[(comp_slot_carry_1 & 1)]; // #8509 #8510
                    const Tensor<bfloat16_t, Position::UB> y_in0_2 = ub_work.slot[(comp_slot_carry_1 & 1)]; // #8511
                    const Tensor<bfloat16_t, Position::UB> y_in1_2 =
                        ub_work.slot[(comp_slot_carry_1 & 1)][6144]; // #8512
                    const Tensor<uint8_t, Position::UB> slot_582 = ub_h_q.slot[(h_ub_slot_9 & 1)]; // #8513 #8514
                    const Tensor<uint8_t, Position::UB> view_1009 = ub_h_q.slot[(h_ub_slot_9 & 1)]; // #8515
                    const Tensor<bfloat16_t, Position::UB> view_1010 =
                        ub_h_q.slot[(h_ub_slot_9 & 1)].as<bfloat16_t>(); // #8516
                    const Tensor<bfloat16_t, Position::UB> out_slot_2 =
                        ub_h_q.slot[(h_ub_slot_9 & 1)].as<bfloat16_t>(); // #8517
                    ev_h_valid.wait(); // #8518
                    local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_unpermute_8x6_win(y_in0_2.ptr(), y_in1_2.ptr(),
                        prob_win_raw.ptr(), out_slot_2.ptr(), (int32_t)(pend_cidx_2)); // #8519
                    ev_h_ready.set(); // #8520
                    ev_h_ready.wait(); // #8521
                    const GMTensor<bfloat16_t> view_1011 =
                        out_routed[((pend_s_carry_1 * H_dhead) + pend_hcol_carry_1)]; // #8526
                    const int32_t sub_449 = H + -1; // #8527
                    ub_to_gm_pad(view_1011, out_slot_2, 8, 512, 0, (sub_449 * 256) * 2, 4); // #8528 #16488 #8529
                    ev_h_valid.set(); // #8530
                    h_ub_slot_11_state = h_ub_slot_9 + 1; // #8531 #16115
                } else {
                    h_ub_slot_11_state = h_ub_slot_9; // #16116
                }
                const int32_t h_ub_slot_11 = (int32_t)(h_ub_slot_11_state); // #16117
                ev_gu_valid.set(); // #8535
                const int32_t comp_slot = comp_slot_carry_1 + 1; // #16821
                const bool cmp_229 = k2 == 1; // #16822
                int32_t comp_slot_2_state = 0; // #16823
                int32_t load_slot_3_state = 0; // #16824
                if (cmp_229) { // #16831
                    ev_gu_valid.wait(); // #8538
                    ev_gu_ready.set(); // #8539
                    ev_gu_ready.wait(); // #8540
                    ev_gu_valid.set(); // #8541
                    const int32_t load_slot_2 = load_slot_1 + 1; // #16825
                    comp_slot_2_state = comp_slot + 1; // #16826 #16827
                    load_slot_3_state = load_slot_2; // #16828
                } else {
                    comp_slot_2_state = comp_slot; // #16829
                    load_slot_3_state = load_slot_1; // #16830
                }
                const int32_t comp_slot_2 = (int32_t)(comp_slot_2_state); // #16832
                const int32_t load_slot_3 = (int32_t)(load_slot_3_state); // #16833
                comp_slot_3_state = comp_slot_2; // #16834
                h_ub_slot_12_state = h_ub_slot_11; // #16127
                load_slot_4_state = load_slot_3; // #16835
                pend_cidx_3_state = u_cidx_c_2; // #16129
                pend_hcol_1_state = u_hcol_c_2; // #16130
                pend_ok_1_state = u_ok_7; // #16131
                pend_s_1_state = u_s_c_2; // #16132
                u_head_13_state = u_head_12; // #16133
                u_s_11_state = u_s_10; // #16134
                win_head_12_state = win_head_11; // #16135
                win_s0_12_state = win_s0_11; // #16136
            }
            const int32_t comp_slot_3 = (int32_t)(comp_slot_3_state); // #16837
            const int32_t h_ub_slot_12 = (int32_t)(h_ub_slot_12_state); // #16139
            const int32_t load_slot_4 = (int32_t)(load_slot_4_state); // #16838
            const int32_t pend_cidx_3 = (int32_t)(pend_cidx_3_state); // #16141
            const int32_t pend_hcol_1 = (int32_t)(pend_hcol_1_state); // #16142
            const int32_t pend_ok_1 = (int32_t)(pend_ok_1_state); // #16143
            const int32_t pend_s_1 = (int32_t)(pend_s_1_state); // #16144
            const int32_t u_head_13 = (int32_t)(u_head_13_state); // #16145
            const int32_t u_s_11 = (int32_t)(u_s_11_state); // #16146
            const int32_t win_head_12 = (int32_t)(win_head_12_state); // #16147
            const int32_t win_s0_12 = (int32_t)(win_s0_12_state); // #16148
            VEC_READY<PIPE_MTE3>(2); // #8549
            if (s0_active_b) { // #16839
                if (s0_rows_b) { // #8553
                    ev_s0_valid.set(); // #8550
                } else {
                    ev_post_v2m2.set(); // #8551
                    ev_post_v2m2.wait(); // #8552
                }
            }
            comp_slot_4_state = comp_slot_3; // #16840
            h_ub_slot_13_state = h_ub_slot_12; // #16150
            head_ready_upto_9_state = head_ready_upto_8; // #16151
            load_slot_5_state = load_slot_4; // #16841
            max_marked_head_3_state = max_marked_head_2; // #16842
            pend_cidx_4_state = pend_cidx_3; // #16154
            pend_hcol_2_state = pend_hcol_1; // #16155
            pend_ok_2_state = pend_ok_1; // #16156
            pend_s_2_state = pend_s_1; // #16157
            u_head_14_state = u_head_13; // #16158
            u_s_12_state = u_s_11; // #16159
            win_head_13_state = win_head_12; // #16160
            win_s0_13_state = win_s0_12; // #16161
        }
        const int32_t comp_slot_4 = (int32_t)(comp_slot_4_state); // #16844
        const int32_t h_ub_slot_13 = (int32_t)(h_ub_slot_13_state); // #16164
        const int32_t pend_cidx_4 = (int32_t)(pend_cidx_4_state); // #16165
        const int32_t pend_hcol_2 = (int32_t)(pend_hcol_2_state); // #16166
        const int32_t pend_ok_2 = (int32_t)(pend_ok_2_state); // #16167
        const int32_t pend_s_2 = (int32_t)(pend_s_2_state); // #16168
        const int32_t u_head_14 = (int32_t)(u_head_14_state); // #16169
        const int32_t u_s_12 = (int32_t)(u_s_12_state); // #16170
        ev_gu_ready.wait(); // #8557
        const bool cmp_230 = pend_ok_2 != 0; // #8558
        int32_t h_ub_slot_15_state = 0; // #16845
        if (cmp_230) { // #8584
            const Tensor<bfloat16_t, Position::UB> slot_583 = ub_work.slot[(comp_slot_4 & 1)]; // #8559 #8560
            const Tensor<bfloat16_t, Position::UB> y_in0_3 = ub_work.slot[(comp_slot_4 & 1)]; // #8561
            const Tensor<bfloat16_t, Position::UB> y_in1_3 = ub_work.slot[(comp_slot_4 & 1)][6144]; // #8562
            const Tensor<uint8_t, Position::UB> slot_584 = ub_h_q.slot[(h_ub_slot_13 & 1)]; // #8563 #8564
            const Tensor<uint8_t, Position::UB> view_1012 = ub_h_q.slot[(h_ub_slot_13 & 1)]; // #8565
            const Tensor<bfloat16_t, Position::UB> view_1013 =
                ub_h_q.slot[(h_ub_slot_13 & 1)].as<bfloat16_t>(); // #8566
            const Tensor<bfloat16_t, Position::UB> out_slot_3 =
                ub_h_q.slot[(h_ub_slot_13 & 1)].as<bfloat16_t>(); // #8567
            ev_h_valid.wait(); // #8568
            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_unpermute_8x6_win(
                y_in0_3.ptr(), y_in1_3.ptr(), prob_win_raw.ptr(), out_slot_3.ptr(), (int32_t)(pend_cidx_4)); // #8569
            ev_h_ready.set(); // #8570
            ev_h_ready.wait(); // #8571
            const GMTensor<bfloat16_t> view_1014 = out_routed[((pend_s_2 * H_dhead) + pend_hcol_2)]; // #8576
            const int32_t sub_452 = H + -1; // #8577
            ub_to_gm_pad(view_1014, out_slot_3, 8, 512, 0, (sub_452 * 256) * 2, 4); // #8578 #16489 #8579
            ev_h_valid.set(); // #8580
            h_ub_slot_15_state = h_ub_slot_13 + 1; // #8581 #16172
        } else {
            h_ub_slot_15_state = h_ub_slot_13; // #16173
        }
        const int32_t h_ub_slot_15 = (int32_t)(h_ub_slot_15_state); // #16174
        ev_gu_valid.set(); // #8585
        const int32_t gu_ub_slot_1 = comp_slot_4 + 1; // #16846
        const int32_t tid_l = gid + ((n_my_tiles - 1) * G); // #16847 #16848 #16849
        const int32_t flat_e_l = tile_sched.load(tid_l * 4); // #16851 #16852
        const int32_t m0_l = tile_sched.load((tid_l * 4) + 2); // #16854 #16855 #16856
        const int32_t vm_l = tile_sched.load((tid_l * 4) + 3); // #16858 #16859 #16860
        if (n_my_tiles >= 2) { // #9627 #9645
            const int32_t tid_prev2 = gid + ((n_my_tiles - 2) * G); // #9628 #9629 #9630
            const int32_t h_prev2 = tile_sched.load((tid_prev2 * 4) + 1); // #9632 #9633 #9634
            WAIT_CUBE<PIPE_S>(3); // #9635
            if (sb == 0) { // #9636 #9644
                SetAtomicOpAdd(); // #9637
                const GMTensor<float> view_1170 = head_done[(h_prev2 * 16)]; // #9640
                const Tensor<float, Position::UB> view_1171 = ones_f32_ub; // #9641
                SetAtomicType<float>(); // #9642
                ub_to_gm_pad(view_1170, view_1171, 1, 4, 0, 0); // #9642
                SetAtomicNone(); // #9643
            }
        }
        const int32_t tid_last = gid + ((n_my_tiles - 1) * G); // #9646 #9647 #9648
        const int32_t h_last = tile_sched.load((tid_last * 4) + 1); // #9650 #9651 #9652
        WAIT_CUBE<PIPE_S>(3); // #9653
        if (sb == 0) { // #9654 #9662
            SetAtomicOpAdd(); // #9655
            const GMTensor<float> view_1172 = head_done[(h_last * 16)]; // #9658
            const Tensor<float, Position::UB> view_1173 = ones_f32_ub; // #9659
            SetAtomicType<float>(); // #9660
            ub_to_gm_pad(view_1172, view_1173, 1, 4, 0, 0); // #9660
            SetAtomicNone(); // #9661
        }
        gu_ub_slot_2_state = gu_ub_slot_1; // #16869
        h_ub_slot_16_state = h_ub_slot_15; // #16176
        u_head_15_state = u_head_14; // #16177
        u_s_13_state = u_s_12; // #16178
    } else {
        gu_ub_slot_2_state = 0; // #16870
        h_ub_slot_16_state = 0; // #16180
        u_head_15_state = 0; // #16181
        u_s_13_state = s_lo; // #16182
    }
    const int32_t gu_ub_slot_2 = (int32_t)(gu_ub_slot_2_state); // #16872
    const int32_t h_ub_slot_16 = (int32_t)(h_ub_slot_16_state); // #16184
    const int32_t u_head_15 = (int32_t)(u_head_15_state); // #16185
    const int32_t u_s_13 = (int32_t)(u_s_13_state); // #16186
    PipeBarrier<PIPE_ALL>(); // #10682
    ALLVEC_READY<PIPE_MTE3>(4); // #10683
    ALLVEC_WAIT<PIPE_S>(4); // #10684
    PipeBarrier<PIPE_ALL>(); // #10685
    if (my_tokens > 0) { // #10686 #12113
        const Tensor<bfloat16_t, Position::UB> slot_832 = ub_cv_g.slot[0]; // #10687
        const Tensor<bfloat16_t, Position::UB> view_1300 = ub_cv_g.slot[0]; // #10688
        const Tensor<int32_t, Position::UB> view_1301 = ub_cv_g.slot[0].as<int32_t>(); // #10689
        const Tensor<int32_t, Position::UB> r2s_ep_ub = ub_cv_g.slot[0].as<int32_t>(); // #10690
        const Tensor<bfloat16_t, Position::UB> slot_833 = ub_cv_u.slot[0]; // #10691
        const Tensor<bfloat16_t, Position::UB> view_1302 = ub_cv_u.slot[0]; // #10692
        const Tensor<float, Position::UB> view_1303 = ub_cv_u.slot[0].as<float>(); // #10693
        const Tensor<float, Position::UB> prob_ep_ub = ub_cv_u.slot[0].as<float>(); // #10694
        const Tensor<float, Position::UB> prob_ep_chunks = ub_cv_u.slot[0].as<float>(); // #10695
        const bool cmp_288 = u_head_15 < H; // #10696
        int32_t gu_ub_slot_4_state = 0; // #16345
        int32_t h_ub_slot_18_state = 0; // #16346
        int32_t u_head_18_state = 0; // #16347
        if (cmp_288) { // #11509
            const bool cmp_289 = u_s_13 > s_lo; // #10697
            int32_t gu_ub_slot_3_state = 0; // #16348
            int32_t h_ub_slot_17_state = 0; // #16349
            int32_t u_head_17_state = 0; // #16350
            if (cmp_289) { // #11506
                const int32_t h_col_off = u_head_15 * 256; // #10698
                const int32_t max_20 = Max(0, s_hi - u_s_13); // #10699 #10700
                const int32_t idiv_235 = max_20 / 1024; // #17162
                const int32_t idiv_236 = max_20 % 1024; // #17163
                const bool idiv_237 = idiv_236 != 0; // #17164
                const bool idiv_238 = max_20 < 0; // #17165
                const bool idiv_240 = idiv_238 == false; // #17167
                const bool idiv_241 = idiv_237 && idiv_240; // #17168
                const int32_t idiv_242 = (idiv_241) ? (1) : (0); // #17169
                const int32_t n_ep_wins = idiv_235 + idiv_242; // #10701
                int32_t gu_s_6_state = gu_ub_slot_2; // #16351
                int32_t h_s_22_state = h_ub_slot_16; // #16352
                for (int32_t w_ep = 0; w_ep < n_ep_wins; w_ep += 1) { // #16387
                    const int32_t gu_s_carry = (int32_t)(gu_s_6_state); // #16353
                    const int32_t h_s_carry = (int32_t)(h_s_22_state); // #16354
                    const int32_t w_s0 = u_s_13 + (w_ep * 1024); // #10702 #10703
                    const int32_t w_tok = Min(1024, s_hi - w_s0); // #10704 #10705
                    const int32_t w_meta = w_tok * 6; // #10706
                    const int32_t mul_237 = w_s0 * 6; // #10707
                    const int32_t add_838 = mul_237 + w_meta; // #10709
                    const GMTensor<int32_t> view_1304 =
                        row_to_sorted_pos[((u_head_15 * S_pad_six) + mul_237)]; // #10711 #10710
                    const int32_t mul_303 = w_meta * 4; // #16490
                    gm_to_ub_pad(r2s_ep_ub, view_1304, 1, mul_303, 0, 0); // #10712
                    const GMTensor<float> view_1305 = topk_probs[((u_head_15 * S_six) + mul_237)]; // #10717 #10716
                    gm_to_ub_pad(prob_ep_ub, view_1305, 1, mul_303, 0, 0); // #10718
                    ev_idx_ready.set(); // #10719
                    ev_idx_ready.wait(); // #10720
                    const int32_t idiv_243 = w_tok / 8; // #17170
                    const int32_t idiv_244 = w_tok % 8; // #17171
                    const bool idiv_245 = idiv_244 != 0; // #17172
                    const bool idiv_246 = w_tok < 0; // #17173
                    const bool idiv_248 = idiv_246 != false; // #17175
                    const bool idiv_249 = idiv_245 && idiv_248; // #17176
                    const int32_t idiv_250 = (idiv_249) ? (1) : (0); // #17177
                    const int32_t n_full_w = idiv_243 - idiv_250; // #10721
                    const bool cmp_290 = n_full_w > 0; // #10722
                    int32_t gu_s_3_state = 0; // #16355
                    int32_t h_s_19_state = 0; // #16356
                    if (cmp_290) { // #11273
                        const Tensor<bfloat16_t, Position::UB> slot_834 =
                            ub_work.slot[(gu_s_carry & 1)]; // #10723 #10724
                        ev_gu_valid.wait(); // #10725
                        const Tensor<bfloat16_t, Position::UB> y_in0_4 = ub_work.slot[(gu_s_carry & 1)]; // #10726
                        for (int32_t k_lo_1 = 0; k_lo_1 < 3; k_lo_1 += 1) { // #16357
                            const int32_t r_off_12 = k_lo_1 * 8; // #10727
                            const Tensor<int32_t, Position::UB> point_70 =
                                ub_cv_g.slot[0].as<int32_t>()[k_lo_1]; // #10729
                            const int32_t pos0_3 = point_70.load(0); // #10730
                            const int32_t add_840 = k_lo_1 + 6; // #10731
                            const Tensor<int32_t, Position::UB> point_71 =
                                ub_cv_g.slot[0].as<int32_t>()[add_840]; // #10732
                            const int32_t pos1_3 = point_71.load(0); // #10733
                            const int32_t add_841 = k_lo_1 + 12; // #10734
                            const Tensor<int32_t, Position::UB> point_72 =
                                ub_cv_g.slot[0].as<int32_t>()[add_841]; // #10735
                            const int32_t pos2_3 = point_72.load(0); // #10736
                            const int32_t add_842 = k_lo_1 + 18; // #10737
                            const Tensor<int32_t, Position::UB> point_73 =
                                ub_cv_g.slot[0].as<int32_t>()[add_842]; // #10738
                            const int32_t pos3_3 = point_73.load(0); // #10739
                            const int32_t add_843 = k_lo_1 + 24; // #10740
                            const Tensor<int32_t, Position::UB> point_74 =
                                ub_cv_g.slot[0].as<int32_t>()[add_843]; // #10741
                            const int32_t pos4_3 = point_74.load(0); // #10742
                            const int32_t add_844 = k_lo_1 + 30; // #10743
                            const Tensor<int32_t, Position::UB> point_75 =
                                ub_cv_g.slot[0].as<int32_t>()[add_844]; // #10744
                            const int32_t pos5_3 = point_75.load(0); // #10745
                            const int32_t add_845 = k_lo_1 + 36; // #10746
                            const Tensor<int32_t, Position::UB> point_76 =
                                ub_cv_g.slot[0].as<int32_t>()[add_845]; // #10747
                            const int32_t pos6_2 = point_76.load(0); // #10748
                            const int32_t add_846 = k_lo_1 + 42; // #10749
                            const Tensor<int32_t, Position::UB> point_77 =
                                ub_cv_g.slot[0].as<int32_t>()[add_846]; // #10750
                            const int32_t pos7_2 = point_77.load(0); // #10751
                            const Tensor<bfloat16_t, Position::UB> view_1306 =
                                ub_work.slot[(gu_s_carry & 1)][(r_off_12 * 256)]; // #10755
                            const GMTensor<bfloat16_t> view_1307 = sorted_output[(pos0_3 * 256)]; // #10758
                            gm_to_ub_pad(view_1306, view_1307, 1, 512, 0, 0, false, 0, 4); // #10759
                            const Tensor<bfloat16_t, Position::UB> view_1308 =
                                ub_work.slot[(gu_s_carry & 1)][((r_off_12 + 1) * 256)]; // #10753 #10763
                            const GMTensor<bfloat16_t> view_1309 = sorted_output[(pos1_3 * 256)]; // #10766
                            gm_to_ub_pad(view_1308, view_1309, 1, 512, 0, 0, false, 0, 4); // #10767
                            const Tensor<bfloat16_t, Position::UB> view_1310 =
                                ub_work.slot[(gu_s_carry & 1)][((r_off_12 + 2) * 256)]; // #10761 #10771
                            const GMTensor<bfloat16_t> view_1311 = sorted_output[(pos2_3 * 256)]; // #10774
                            gm_to_ub_pad(view_1310, view_1311, 1, 512, 0, 0, false, 0, 4); // #10775
                            const Tensor<bfloat16_t, Position::UB> view_1312 =
                                ub_work.slot[(gu_s_carry & 1)][((r_off_12 + 3) * 256)]; // #10769 #10779
                            const GMTensor<bfloat16_t> view_1313 = sorted_output[(pos3_3 * 256)]; // #10782
                            gm_to_ub_pad(view_1312, view_1313, 1, 512, 0, 0, false, 0, 4); // #10783
                            const Tensor<bfloat16_t, Position::UB> view_1314 =
                                ub_work.slot[(gu_s_carry & 1)][((r_off_12 + 4) * 256)]; // #10777 #10787
                            const GMTensor<bfloat16_t> view_1315 = sorted_output[(pos4_3 * 256)]; // #10790
                            gm_to_ub_pad(view_1314, view_1315, 1, 512, 0, 0, false, 0, 4); // #10791
                            const Tensor<bfloat16_t, Position::UB> view_1316 =
                                ub_work.slot[(gu_s_carry & 1)][((r_off_12 + 5) * 256)]; // #10785 #10795
                            const GMTensor<bfloat16_t> view_1317 = sorted_output[(pos5_3 * 256)]; // #10798
                            gm_to_ub_pad(view_1316, view_1317, 1, 512, 0, 0, false, 0, 4); // #10799
                            const Tensor<bfloat16_t, Position::UB> view_1318 =
                                ub_work.slot[(gu_s_carry & 1)][((r_off_12 + 6) * 256)]; // #10793 #10803
                            const GMTensor<bfloat16_t> view_1319 = sorted_output[(pos6_2 * 256)]; // #10806
                            gm_to_ub_pad(view_1318, view_1319, 1, 512, 0, 0, false, 0, 4); // #10807
                            const Tensor<bfloat16_t, Position::UB> view_1320 =
                                ub_work.slot[(gu_s_carry & 1)][((r_off_12 + 7) * 256)]; // #10801 #10811
                            const GMTensor<bfloat16_t> view_1321 = sorted_output[(pos7_2 * 256)]; // #10814
                            gm_to_ub_pad(view_1320, view_1321, 1, 512, 0, 0, false, 0, 4); // #10815
                        }
                        const Tensor<bfloat16_t, Position::UB> y_in1_4 = ub_work.slot[(gu_s_carry & 1)][6144]; // #10818
                        for (int32_t k_hi_idx_1 = 0; k_hi_idx_1 < 3; k_hi_idx_1 += 1) { // #16358
                            const int32_t r_off_13 = k_hi_idx_1 * 8; // #10819
                            const int32_t bk_3 = k_hi_idx_1 + 3; // #10820
                            const Tensor<int32_t, Position::UB> point_78 =
                                ub_cv_g.slot[0].as<int32_t>()[bk_3]; // #10821
                            const int32_t pos0_4 = point_78.load(0); // #10822
                            const int32_t add_871 = k_hi_idx_1 + 9; // #10823
                            const Tensor<int32_t, Position::UB> point_79 =
                                ub_cv_g.slot[0].as<int32_t>()[add_871]; // #10824
                            const int32_t pos1_4 = point_79.load(0); // #10825
                            const int32_t add_872 = k_hi_idx_1 + 15; // #10826
                            const Tensor<int32_t, Position::UB> point_80 =
                                ub_cv_g.slot[0].as<int32_t>()[add_872]; // #10827
                            const int32_t pos2_4 = point_80.load(0); // #10828
                            const int32_t add_873 = k_hi_idx_1 + 21; // #10829
                            const Tensor<int32_t, Position::UB> point_81 =
                                ub_cv_g.slot[0].as<int32_t>()[add_873]; // #10830
                            const int32_t pos3_4 = point_81.load(0); // #10831
                            const int32_t add_874 = k_hi_idx_1 + 27; // #10832
                            const Tensor<int32_t, Position::UB> point_82 =
                                ub_cv_g.slot[0].as<int32_t>()[add_874]; // #10833
                            const int32_t pos4_4 = point_82.load(0); // #10834
                            const int32_t add_875 = k_hi_idx_1 + 33; // #10835
                            const Tensor<int32_t, Position::UB> point_83 =
                                ub_cv_g.slot[0].as<int32_t>()[add_875]; // #10836
                            const int32_t pos5_4 = point_83.load(0); // #10837
                            const int32_t add_876 = k_hi_idx_1 + 39; // #10838
                            const Tensor<int32_t, Position::UB> point_84 =
                                ub_cv_g.slot[0].as<int32_t>()[add_876]; // #10839
                            const int32_t pos6_3 = point_84.load(0); // #10840
                            const int32_t add_877 = k_hi_idx_1 + 45; // #10841
                            const Tensor<int32_t, Position::UB> point_85 =
                                ub_cv_g.slot[0].as<int32_t>()[add_877]; // #10842
                            const int32_t pos7_3 = point_85.load(0); // #10843
                            const Tensor<bfloat16_t, Position::UB> view_1322 =
                                ub_work.slot[(gu_s_carry & 1)][((24 + r_off_13) * 256)]; // #10847
                            const GMTensor<bfloat16_t> view_1323 = sorted_output[(pos0_4 * 256)]; // #10850
                            gm_to_ub_pad(view_1322, view_1323, 1, 512, 0, 0, false, 0, 4); // #10851
                            const Tensor<bfloat16_t, Position::UB> view_1324 =
                                ub_work.slot[(gu_s_carry & 1)][((24 + (r_off_13 + 1)) * 256)]; // #10845 #10855
                            const GMTensor<bfloat16_t> view_1325 = sorted_output[(pos1_4 * 256)]; // #10858
                            gm_to_ub_pad(view_1324, view_1325, 1, 512, 0, 0, false, 0, 4); // #10859
                            const Tensor<bfloat16_t, Position::UB> view_1326 =
                                ub_work.slot[(gu_s_carry & 1)][((24 + (r_off_13 + 2)) * 256)]; // #10853 #10863
                            const GMTensor<bfloat16_t> view_1327 = sorted_output[(pos2_4 * 256)]; // #10866
                            gm_to_ub_pad(view_1326, view_1327, 1, 512, 0, 0, false, 0, 4); // #10867
                            const Tensor<bfloat16_t, Position::UB> view_1328 =
                                ub_work.slot[(gu_s_carry & 1)][((24 + (r_off_13 + 3)) * 256)]; // #10861 #10871
                            const GMTensor<bfloat16_t> view_1329 = sorted_output[(pos3_4 * 256)]; // #10874
                            gm_to_ub_pad(view_1328, view_1329, 1, 512, 0, 0, false, 0, 4); // #10875
                            const Tensor<bfloat16_t, Position::UB> view_1330 =
                                ub_work.slot[(gu_s_carry & 1)][((24 + (r_off_13 + 4)) * 256)]; // #10869 #10879
                            const GMTensor<bfloat16_t> view_1331 = sorted_output[(pos4_4 * 256)]; // #10882
                            gm_to_ub_pad(view_1330, view_1331, 1, 512, 0, 0, false, 0, 4); // #10883
                            const Tensor<bfloat16_t, Position::UB> view_1332 =
                                ub_work.slot[(gu_s_carry & 1)][((24 + (r_off_13 + 5)) * 256)]; // #10877 #10887
                            const GMTensor<bfloat16_t> view_1333 = sorted_output[(pos5_4 * 256)]; // #10890
                            gm_to_ub_pad(view_1332, view_1333, 1, 512, 0, 0, false, 0, 4); // #10891
                            const Tensor<bfloat16_t, Position::UB> view_1334 =
                                ub_work.slot[(gu_s_carry & 1)][((24 + (r_off_13 + 6)) * 256)]; // #10885 #10895
                            const GMTensor<bfloat16_t> view_1335 = sorted_output[(pos6_3 * 256)]; // #10898
                            gm_to_ub_pad(view_1334, view_1335, 1, 512, 0, 0, false, 0, 4); // #10899
                            const Tensor<bfloat16_t, Position::UB> view_1336 =
                                ub_work.slot[(gu_s_carry & 1)][((24 + (r_off_13 + 7)) * 256)]; // #10893 #10903
                            const GMTensor<bfloat16_t> view_1337 = sorted_output[(pos7_3 * 256)]; // #10906
                            gm_to_ub_pad(view_1336, view_1337, 1, 512, 0, 0, false, 0, 4); // #10907
                        }
                        ev_gu_ready.set(); // #10910
                        const int32_t sub_628 = n_full_w - 1; // #10911
                        int32_t gu_s_1_state = gu_s_carry; // #16359
                        int32_t h_s_17_state = h_s_carry; // #16360
                        for (int32_t c_i = 0; c_i < sub_628; c_i += 1) { // #16367
                            const int32_t gu_s_carry_1 = (int32_t)(gu_s_1_state); // #16361
                            const int32_t h_s_carry_1 = (int32_t)(h_s_17_state); // #16362
                            const Tensor<bfloat16_t, Position::UB> slot_835 =
                                ub_work.slot[((gu_s_carry_1 + 1) & 1)]; // #10912 #10913 #10914
                            const int32_t mul_242 = ((c_i + 1) * 8) * 6; // #10915 #10916 #10917
                            ev_gu_valid.wait(); // #10918
                            const Tensor<bfloat16_t, Position::UB> y_in0_5 =
                                ub_work.slot[((gu_s_carry_1 + 1) & 1)]; // #10919
                            for (int32_t k_lo_2 = 0; k_lo_2 < 3; k_lo_2 += 1) { // #16363
                                const int32_t r_off_14 = k_lo_2 * 8; // #10920
                                const int32_t bk_4 = mul_242 + k_lo_2; // #10921
                                const Tensor<int32_t, Position::UB> point_86 =
                                    ub_cv_g.slot[0].as<int32_t>()[bk_4]; // #10922
                                const int32_t pos0_5 = point_86.load(0); // #10923
                                const int32_t add_904 = bk_4 + 6; // #10924
                                const Tensor<int32_t, Position::UB> point_87 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_904]; // #10925
                                const int32_t pos1_5 = point_87.load(0); // #10926
                                const int32_t add_905 = bk_4 + 12; // #10927
                                const Tensor<int32_t, Position::UB> point_88 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_905]; // #10928
                                const int32_t pos2_5 = point_88.load(0); // #10929
                                const int32_t add_906 = bk_4 + 18; // #10930
                                const Tensor<int32_t, Position::UB> point_89 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_906]; // #10931
                                const int32_t pos3_5 = point_89.load(0); // #10932
                                const int32_t add_907 = bk_4 + 24; // #10933
                                const Tensor<int32_t, Position::UB> point_90 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_907]; // #10934
                                const int32_t pos4_5 = point_90.load(0); // #10935
                                const int32_t add_908 = bk_4 + 30; // #10936
                                const Tensor<int32_t, Position::UB> point_91 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_908]; // #10937
                                const int32_t pos5_5 = point_91.load(0); // #10938
                                const int32_t add_909 = bk_4 + 36; // #10939
                                const Tensor<int32_t, Position::UB> point_92 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_909]; // #10940
                                const int32_t pos6_4 = point_92.load(0); // #10941
                                const int32_t add_910 = bk_4 + 42; // #10942
                                const Tensor<int32_t, Position::UB> point_93 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_910]; // #10943
                                const int32_t pos7_4 = point_93.load(0); // #10944
                                const Tensor<bfloat16_t, Position::UB> view_1338 =
                                    ub_work.slot[((gu_s_carry_1 + 1) & 1)][(r_off_14 * 256)]; // #10948
                                const GMTensor<bfloat16_t> view_1339 = sorted_output[(pos0_5 * 256)]; // #10951
                                gm_to_ub_pad(view_1338, view_1339, 1, 512, 0, 0, false, 0, 4); // #10952
                                const Tensor<bfloat16_t, Position::UB> view_1340 =
                                    ub_work.slot[((gu_s_carry_1 + 1) & 1)][((r_off_14 + 1) * 256)]; // #10946 #10956
                                const GMTensor<bfloat16_t> view_1341 = sorted_output[(pos1_5 * 256)]; // #10959
                                gm_to_ub_pad(view_1340, view_1341, 1, 512, 0, 0, false, 0, 4); // #10960
                                const Tensor<bfloat16_t, Position::UB> view_1342 =
                                    ub_work.slot[((gu_s_carry_1 + 1) & 1)][((r_off_14 + 2) * 256)]; // #10954 #10964
                                const GMTensor<bfloat16_t> view_1343 = sorted_output[(pos2_5 * 256)]; // #10967
                                gm_to_ub_pad(view_1342, view_1343, 1, 512, 0, 0, false, 0, 4); // #10968
                                const Tensor<bfloat16_t, Position::UB> view_1344 =
                                    ub_work.slot[((gu_s_carry_1 + 1) & 1)][((r_off_14 + 3) * 256)]; // #10962 #10972
                                const GMTensor<bfloat16_t> view_1345 = sorted_output[(pos3_5 * 256)]; // #10975
                                gm_to_ub_pad(view_1344, view_1345, 1, 512, 0, 0, false, 0, 4); // #10976
                                const Tensor<bfloat16_t, Position::UB> view_1346 =
                                    ub_work.slot[((gu_s_carry_1 + 1) & 1)][((r_off_14 + 4) * 256)]; // #10970 #10980
                                const GMTensor<bfloat16_t> view_1347 = sorted_output[(pos4_5 * 256)]; // #10983
                                gm_to_ub_pad(view_1346, view_1347, 1, 512, 0, 0, false, 0, 4); // #10984
                                const Tensor<bfloat16_t, Position::UB> view_1348 =
                                    ub_work.slot[((gu_s_carry_1 + 1) & 1)][((r_off_14 + 5) * 256)]; // #10978 #10988
                                const GMTensor<bfloat16_t> view_1349 = sorted_output[(pos5_5 * 256)]; // #10991
                                gm_to_ub_pad(view_1348, view_1349, 1, 512, 0, 0, false, 0, 4); // #10992
                                const Tensor<bfloat16_t, Position::UB> view_1350 =
                                    ub_work.slot[((gu_s_carry_1 + 1) & 1)][((r_off_14 + 6) * 256)]; // #10986 #10996
                                const GMTensor<bfloat16_t> view_1351 = sorted_output[(pos6_4 * 256)]; // #10999
                                gm_to_ub_pad(view_1350, view_1351, 1, 512, 0, 0, false, 0, 4); // #11000
                                const Tensor<bfloat16_t, Position::UB> view_1352 =
                                    ub_work.slot[((gu_s_carry_1 + 1) & 1)][((r_off_14 + 7) * 256)]; // #10994 #11004
                                const GMTensor<bfloat16_t> view_1353 = sorted_output[(pos7_4 * 256)]; // #11007
                                gm_to_ub_pad(view_1352, view_1353, 1, 512, 0, 0, false, 0, 4); // #11008
                            }
                            const Tensor<bfloat16_t, Position::UB> y_in1_5 =
                                ub_work.slot[((gu_s_carry_1 + 1) & 1)][6144]; // #11011
                            for (int32_t k_hi_idx_2 = 0; k_hi_idx_2 < 3; k_hi_idx_2 += 1) { // #16364
                                const int32_t r_off_15 = k_hi_idx_2 * 8; // #11012
                                const int32_t bk_5 = (mul_242 + 3) + k_hi_idx_2; // #11013 #11014
                                const Tensor<int32_t, Position::UB> point_94 =
                                    ub_cv_g.slot[0].as<int32_t>()[bk_5]; // #11015
                                const int32_t pos0_6 = point_94.load(0); // #11016
                                const int32_t add_936 = bk_5 + 6; // #11017
                                const Tensor<int32_t, Position::UB> point_95 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_936]; // #11018
                                const int32_t pos1_6 = point_95.load(0); // #11019
                                const int32_t add_937 = bk_5 + 12; // #11020
                                const Tensor<int32_t, Position::UB> point_96 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_937]; // #11021
                                const int32_t pos2_6 = point_96.load(0); // #11022
                                const int32_t add_938 = bk_5 + 18; // #11023
                                const Tensor<int32_t, Position::UB> point_97 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_938]; // #11024
                                const int32_t pos3_6 = point_97.load(0); // #11025
                                const int32_t add_939 = bk_5 + 24; // #11026
                                const Tensor<int32_t, Position::UB> point_98 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_939]; // #11027
                                const int32_t pos4_6 = point_98.load(0); // #11028
                                const int32_t add_940 = bk_5 + 30; // #11029
                                const Tensor<int32_t, Position::UB> point_99 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_940]; // #11030
                                const int32_t pos5_6 = point_99.load(0); // #11031
                                const int32_t add_941 = bk_5 + 36; // #11032
                                const Tensor<int32_t, Position::UB> point_100 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_941]; // #11033
                                const int32_t pos6_5 = point_100.load(0); // #11034
                                const int32_t add_942 = bk_5 + 42; // #11035
                                const Tensor<int32_t, Position::UB> point_101 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_942]; // #11036
                                const int32_t pos7_5 = point_101.load(0); // #11037
                                const Tensor<bfloat16_t, Position::UB> view_1354 =
                                    ub_work.slot[((gu_s_carry_1 + 1) & 1)][((24 + r_off_15) * 256)]; // #11041
                                const GMTensor<bfloat16_t> view_1355 = sorted_output[(pos0_6 * 256)]; // #11044
                                gm_to_ub_pad(view_1354, view_1355, 1, 512, 0, 0, false, 0, 4); // #11045
                                const Tensor<bfloat16_t, Position::UB> view_1356 =
                                    ub_work
                                        .slot[((gu_s_carry_1 + 1) & 1)][((24 + (r_off_15 + 1)) * 256)]; // #11039 #11049
                                const GMTensor<bfloat16_t> view_1357 = sorted_output[(pos1_6 * 256)]; // #11052
                                gm_to_ub_pad(view_1356, view_1357, 1, 512, 0, 0, false, 0, 4); // #11053
                                const Tensor<bfloat16_t, Position::UB> view_1358 =
                                    ub_work
                                        .slot[((gu_s_carry_1 + 1) & 1)][((24 + (r_off_15 + 2)) * 256)]; // #11047 #11057
                                const GMTensor<bfloat16_t> view_1359 = sorted_output[(pos2_6 * 256)]; // #11060
                                gm_to_ub_pad(view_1358, view_1359, 1, 512, 0, 0, false, 0, 4); // #11061
                                const Tensor<bfloat16_t, Position::UB> view_1360 =
                                    ub_work
                                        .slot[((gu_s_carry_1 + 1) & 1)][((24 + (r_off_15 + 3)) * 256)]; // #11055 #11065
                                const GMTensor<bfloat16_t> view_1361 = sorted_output[(pos3_6 * 256)]; // #11068
                                gm_to_ub_pad(view_1360, view_1361, 1, 512, 0, 0, false, 0, 4); // #11069
                                const Tensor<bfloat16_t, Position::UB> view_1362 =
                                    ub_work
                                        .slot[((gu_s_carry_1 + 1) & 1)][((24 + (r_off_15 + 4)) * 256)]; // #11063 #11073
                                const GMTensor<bfloat16_t> view_1363 = sorted_output[(pos4_6 * 256)]; // #11076
                                gm_to_ub_pad(view_1362, view_1363, 1, 512, 0, 0, false, 0, 4); // #11077
                                const Tensor<bfloat16_t, Position::UB> view_1364 =
                                    ub_work
                                        .slot[((gu_s_carry_1 + 1) & 1)][((24 + (r_off_15 + 5)) * 256)]; // #11071 #11081
                                const GMTensor<bfloat16_t> view_1365 = sorted_output[(pos5_6 * 256)]; // #11084
                                gm_to_ub_pad(view_1364, view_1365, 1, 512, 0, 0, false, 0, 4); // #11085
                                const Tensor<bfloat16_t, Position::UB> view_1366 =
                                    ub_work
                                        .slot[((gu_s_carry_1 + 1) & 1)][((24 + (r_off_15 + 6)) * 256)]; // #11079 #11089
                                const GMTensor<bfloat16_t> view_1367 = sorted_output[(pos6_5 * 256)]; // #11092
                                gm_to_ub_pad(view_1366, view_1367, 1, 512, 0, 0, false, 0, 4); // #11093
                                const Tensor<bfloat16_t, Position::UB> view_1368 =
                                    ub_work
                                        .slot[((gu_s_carry_1 + 1) & 1)][((24 + (r_off_15 + 7)) * 256)]; // #11087 #11097
                                const GMTensor<bfloat16_t> view_1369 = sorted_output[(pos7_5 * 256)]; // #11100
                                gm_to_ub_pad(view_1368, view_1369, 1, 512, 0, 0, false, 0, 4); // #11101
                            }
                            ev_gu_ready.set(); // #11104
                            const int32_t c_cl = c_i & 127; // #11105
                            const Tensor<bfloat16_t, Position::UB> slot_836 =
                                ub_work.slot[(gu_s_carry_1 & 1)]; // #11106 #11107
                            const Tensor<float, Position::UB> view_1370 =
                                ub_cv_u.slot[0].as<float>()[(c_cl * 48)]; // #11108
                            const int32_t add_967 = w_s0 + (c_i * 8); // #11109 #11110
                            const Tensor<bfloat16_t, Position::UB> y_in0_6 = ub_work.slot[(gu_s_carry_1 & 1)]; // #11111
                            const Tensor<bfloat16_t, Position::UB> y_in1_6 =
                                ub_work.slot[(gu_s_carry_1 & 1)][6144]; // #11112
                            const Tensor<uint8_t, Position::UB> slot_837 =
                                ub_h_q.slot[(h_s_carry_1 & 1)]; // #11113 #11114
                            const Tensor<uint8_t, Position::UB> view_1371 = ub_h_q.slot[(h_s_carry_1 & 1)]; // #11115
                            const Tensor<bfloat16_t, Position::UB> view_1372 =
                                ub_h_q.slot[(h_s_carry_1 & 1)].as<bfloat16_t>(); // #11116
                            const Tensor<bfloat16_t, Position::UB> out_slot_4 =
                                ub_h_q.slot[(h_s_carry_1 & 1)].as<bfloat16_t>(); // #11117
                            ev_gu_ready.wait(); // #11118
                            ev_h_valid.wait(); // #11119
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_unpermute_8x6_batch(
                                y_in0_6.ptr(), y_in1_6.ptr(), view_1370.ptr(), out_slot_4.ptr()); // #11223
                            ev_gu_valid.set(); // #11224
                            ev_h_ready.set(); // #11225
                            ev_h_ready.wait(); // #11226
                            const GMTensor<bfloat16_t> view_1373 =
                                out_routed[((add_967 * H_dhead) + h_col_off)]; // #11231
                            const int32_t sub_663 = H + -1; // #11232
                            ub_to_gm_pad(
                                view_1373, out_slot_4, 8, 512, 0, (sub_663 * 256) * 2, 4); // #11233 #16492 #11234
                            ev_h_valid.set(); // #11235
                            const int32_t h_s_16 = h_s_carry_1 + 1; // #11236
                            gu_s_1_state = gu_s_carry_1 + 1; // #11237 #16365
                            h_s_17_state = h_s_16; // #16366
                        }
                        const int32_t gu_s_1 = (int32_t)(gu_s_1_state); // #16368
                        const int32_t h_s_17 = (int32_t)(h_s_17_state); // #16369
                        const int32_t last_c = n_full_w - 1; // #11240
                        const int32_t last_cl = last_c & 127; // #11241
                        const Tensor<bfloat16_t, Position::UB> slot_838 = ub_work.slot[(gu_s_1 & 1)]; // #11242 #11243
                        const Tensor<float, Position::UB> view_1374 =
                            ub_cv_u.slot[0].as<float>()[(last_cl * 48)]; // #11244
                        const int32_t add_970 = w_s0 + (last_c * 8); // #11245 #11246
                        const Tensor<bfloat16_t, Position::UB> y_in0_7 = ub_work.slot[(gu_s_1 & 1)]; // #11247
                        const Tensor<bfloat16_t, Position::UB> y_in1_7 = ub_work.slot[(gu_s_1 & 1)][6144]; // #11248
                        const Tensor<uint8_t, Position::UB> slot_839 = ub_h_q.slot[(h_s_17 & 1)]; // #11249 #11250
                        const Tensor<uint8_t, Position::UB> view_1375 = ub_h_q.slot[(h_s_17 & 1)]; // #11251
                        const Tensor<bfloat16_t, Position::UB> view_1376 =
                            ub_h_q.slot[(h_s_17 & 1)].as<bfloat16_t>(); // #11252
                        const Tensor<bfloat16_t, Position::UB> out_slot_5 =
                            ub_h_q.slot[(h_s_17 & 1)].as<bfloat16_t>(); // #11253
                        ev_gu_ready.wait(); // #11254
                        ev_h_valid.wait(); // #11255
                        local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_unpermute_8x6_batch(
                            y_in0_7.ptr(), y_in1_7.ptr(), view_1374.ptr(), out_slot_5.ptr()); // #11256
                        ev_gu_valid.set(); // #11257
                        ev_h_ready.set(); // #11258
                        ev_h_ready.wait(); // #11259
                        const GMTensor<bfloat16_t> view_1377 = out_routed[((add_970 * H_dhead) + h_col_off)]; // #11264
                        const int32_t sub_666 = H + -1; // #11265
                        ub_to_gm_pad(view_1377, out_slot_5, 8, 512, 0, (sub_666 * 256) * 2, 4); // #11266 #16493 #11267
                        ev_h_valid.set(); // #11268
                        const int32_t h_s_18 = h_s_17 + 1; // #11269
                        gu_s_3_state = gu_s_1 + 1; // #11270 #16370
                        h_s_19_state = h_s_18; // #16371
                    } else {
                        gu_s_3_state = gu_s_carry; // #16372
                        h_s_19_state = h_s_carry; // #16373
                    }
                    const int32_t gu_s_3 = (int32_t)(gu_s_3_state); // #16374
                    const int32_t h_s_19 = (int32_t)(h_s_19_state); // #16375
                    const int32_t mul_247 = n_full_w * 8; // #11274
                    const int32_t rem_w = w_tok & 7; // #11275
                    const bool cmp_291 = rem_w > 0; // #11276
                    int32_t gu_s_5_state = 0; // #16376
                    int32_t h_s_21_state = 0; // #16377
                    if (cmp_291) { // #11496
                        const int32_t tail_cl = n_full_w & 127; // #11277
                        const Tensor<bfloat16_t, Position::UB> slot_840 = ub_work.slot[(gu_s_3 & 1)]; // #11278 #11279
                        const Tensor<float, Position::UB> view_1378 =
                            ub_cv_u.slot[0].as<float>()[(tail_cl * 48)]; // #11280
                        const int32_t add_973 = w_s0 + mul_247; // #11282
                        const int32_t mul_250 = mul_247 * 6; // #11284
                        const Tensor<uint8_t, Position::UB> slot_841 = ub_h_q.slot[(h_s_19 & 1)]; // #11285 #11286
                        const Tensor<uint8_t, Position::UB> view_1379 = ub_h_q.slot[(h_s_19 & 1)]; // #11287
                        const Tensor<bfloat16_t, Position::UB> view_1380 =
                            ub_h_q.slot[(h_s_19 & 1)].as<bfloat16_t>(); // #11288
                        const Tensor<bfloat16_t, Position::UB> out_slot_6 =
                            ub_h_q.slot[(h_s_19 & 1)].as<bfloat16_t>(); // #11289
                        ev_gu_valid.wait(); // #11290
                        for (int32_t t_i_1 = 0; t_i_1 < rem_w; t_i_1 += 1) { // #16378
                            const int32_t mul_251 = t_i_1 * 6; // #11291
                            const int32_t mb_1 = mul_250 + mul_251; // #11292
                            const Tensor<int32_t, Position::UB> point_102 =
                                ub_cv_g.slot[0].as<int32_t>()[mb_1]; // #11294
                            const int32_t pos0_7 = point_102.load(0); // #11295
                            const int32_t add_974 = mb_1 + 1; // #11296
                            const Tensor<int32_t, Position::UB> point_103 =
                                ub_cv_g.slot[0].as<int32_t>()[add_974]; // #11297
                            const int32_t pos1_7 = point_103.load(0); // #11298
                            const int32_t add_975 = mb_1 + 2; // #11299
                            const Tensor<int32_t, Position::UB> point_104 =
                                ub_cv_g.slot[0].as<int32_t>()[add_975]; // #11300
                            const int32_t pos2_7 = point_104.load(0); // #11301
                            const int32_t add_976 = mb_1 + 3; // #11302
                            const Tensor<int32_t, Position::UB> point_105 =
                                ub_cv_g.slot[0].as<int32_t>()[add_976]; // #11303
                            const int32_t pos3_7 = point_105.load(0); // #11304
                            const int32_t add_977 = mb_1 + 4; // #11305
                            const Tensor<int32_t, Position::UB> point_106 =
                                ub_cv_g.slot[0].as<int32_t>()[add_977]; // #11306
                            const int32_t pos4_7 = point_106.load(0); // #11307
                            const int32_t add_978 = mb_1 + 5; // #11308
                            const Tensor<int32_t, Position::UB> point_107 =
                                ub_cv_g.slot[0].as<int32_t>()[add_978]; // #11309
                            const int32_t pos5_7 = point_107.load(0); // #11310
                            const Tensor<bfloat16_t, Position::UB> view_1381 =
                                ub_work.slot[(gu_s_3 & 1)][(mul_251 * 256)]; // #11314
                            const GMTensor<bfloat16_t> view_1382 = sorted_output[(pos0_7 * 256)]; // #11317
                            gm_to_ub_pad(view_1381, view_1382, 1, 512, 0, 0, false, 0, 4); // #11318
                            const Tensor<bfloat16_t, Position::UB> view_1383 =
                                ub_work.slot[(gu_s_3 & 1)][((mul_251 + 1) * 256)]; // #11312 #11322
                            const GMTensor<bfloat16_t> view_1384 = sorted_output[(pos1_7 * 256)]; // #11325
                            gm_to_ub_pad(view_1383, view_1384, 1, 512, 0, 0, false, 0, 4); // #11326
                            const Tensor<bfloat16_t, Position::UB> view_1385 =
                                ub_work.slot[(gu_s_3 & 1)][((mul_251 + 2) * 256)]; // #11320 #11330
                            const GMTensor<bfloat16_t> view_1386 = sorted_output[(pos2_7 * 256)]; // #11333
                            gm_to_ub_pad(view_1385, view_1386, 1, 512, 0, 0, false, 0, 4); // #11334
                            const Tensor<bfloat16_t, Position::UB> view_1387 =
                                ub_work.slot[(gu_s_3 & 1)][((mul_251 + 3) * 256)]; // #11328 #11338
                            const GMTensor<bfloat16_t> view_1388 = sorted_output[(pos3_7 * 256)]; // #11341
                            gm_to_ub_pad(view_1387, view_1388, 1, 512, 0, 0, false, 0, 4); // #11342
                            const Tensor<bfloat16_t, Position::UB> view_1389 =
                                ub_work.slot[(gu_s_3 & 1)][((mul_251 + 4) * 256)]; // #11336 #11346
                            const GMTensor<bfloat16_t> view_1390 = sorted_output[(pos4_7 * 256)]; // #11349
                            gm_to_ub_pad(view_1389, view_1390, 1, 512, 0, 0, false, 0, 4); // #11350
                            const Tensor<bfloat16_t, Position::UB> view_1391 =
                                ub_work.slot[(gu_s_3 & 1)][((mul_251 + 5) * 256)]; // #11344 #11354
                            const GMTensor<bfloat16_t> view_1392 = sorted_output[(pos5_7 * 256)]; // #11357
                            gm_to_ub_pad(view_1391, view_1392, 1, 512, 0, 0, false, 0, 4); // #11358
                        }
                        ev_gu_ready.set(); // #11361
                        ev_gu_ready.wait(); // #11362
                        ev_h_valid.wait(); // #11363
                        local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_unpermute_tail_batch_1(
                            slot_840.ptr(), view_1378.ptr(), out_slot_6.ptr(), (int32_t)(rem_w)); // #11479
                        ev_gu_valid.set(); // #11480
                        ev_h_ready.set(); // #11481
                        ev_h_ready.wait(); // #11482
                        const GMTensor<bfloat16_t> view_1393 = out_routed[((add_973 * H_dhead) + h_col_off)]; // #11487
                        const int32_t sub_681 = H + -1; // #11488
                        ub_to_gm_pad(
                            view_1393, out_slot_6, rem_w, 512, 0, (sub_681 * 256) * 2, 4); // #11489 #16494 #11490
                        ev_h_valid.set(); // #11491
                        const int32_t h_s_20 = h_s_19 + 1; // #11492
                        gu_s_5_state = gu_s_3 + 1; // #11493 #16379
                        h_s_21_state = h_s_20; // #16380
                    } else {
                        gu_s_5_state = gu_s_3; // #16381
                        h_s_21_state = h_s_19; // #16382
                    }
                    const int32_t gu_s_5 = (int32_t)(gu_s_5_state); // #16383
                    const int32_t h_s_21 = (int32_t)(h_s_21_state); // #16384
                    ev_idx_s2m2.set(); // #11497
                    ev_idx_s2m2.wait(); // #11498
                    ev_pwin_v2m2.set(); // #11499
                    ev_pwin_v2m2.wait(); // #11500
                    gu_s_6_state = gu_s_5; // #16385
                    h_s_22_state = h_s_21; // #16386
                }
                const int32_t gu_s_6 = (int32_t)(gu_s_6_state); // #16388
                const int32_t h_s_22 = (int32_t)(h_s_22_state); // #16389
                const int32_t u_head_16 = u_head_15 + 1; // #11503
                gu_ub_slot_3_state = gu_s_6; // #16390
                h_ub_slot_17_state = h_s_22; // #16391
                u_head_17_state = u_head_16; // #16392
            } else {
                gu_ub_slot_3_state = gu_ub_slot_2; // #16393
                h_ub_slot_17_state = h_ub_slot_16; // #16394
                u_head_17_state = u_head_15; // #16395
            }
            const int32_t gu_ub_slot_3 = (int32_t)(gu_ub_slot_3_state); // #16396
            const int32_t h_ub_slot_17 = (int32_t)(h_ub_slot_17_state); // #16397
            const int32_t u_head_17 = (int32_t)(u_head_17_state); // #16398
            gu_ub_slot_4_state = gu_ub_slot_3; // #16399
            h_ub_slot_18_state = h_ub_slot_17; // #16400
            u_head_18_state = u_head_17; // #16401
        } else {
            gu_ub_slot_4_state = gu_ub_slot_2; // #16402
            h_ub_slot_18_state = h_ub_slot_16; // #16403
            u_head_18_state = u_head_15; // #16404
        }
        const int32_t gu_ub_slot_4 = (int32_t)(gu_ub_slot_4_state); // #16405
        const int32_t h_ub_slot_18 = (int32_t)(h_ub_slot_18_state); // #16406
        const int32_t u_head_18 = (int32_t)(u_head_18_state); // #16407
        const int32_t rem_heads = Max(0, H - u_head_18); // #11510 #11511
        if (rem_heads > 0) { // #11512 #12112
            const int32_t idiv_251 = vid / rem_heads; // #17178
            const int32_t idiv_252 = vid % rem_heads; // #17179
            const bool idiv_253 = idiv_252 != 0; // #17180
            const bool idiv_254 = vid < 0; // #17181
            const bool idiv_255 = rem_heads < 0; // #17182
            const bool idiv_256 = idiv_254 != idiv_255; // #17183
            const bool idiv_257 = idiv_253 && idiv_256; // #17184
            const int32_t idiv_258 = (idiv_257) ? (1) : (0); // #17185
            const int32_t div = idiv_251 - idiv_258; // #11513
            const int32_t h_ep_start = vid - (div * rem_heads); // #11514 #11515
            int32_t gu_ub_slot_5_state = gu_ub_slot_4; // #16408
            int32_t h_ub_slot_19_state = h_ub_slot_18; // #16409
            for (int32_t h_i = 0; h_i < rem_heads; h_i += 1) { // #16457
                const int32_t gu_ub_slot_carry = (int32_t)(gu_ub_slot_5_state); // #16410
                const int32_t h_ub_slot_carry_2 = (int32_t)(h_ub_slot_19_state); // #16411
                const int32_t h_off_raw = h_i + h_ep_start; // #11516
                const bool cmp_293 = h_off_raw >= rem_heads; // #11517
                int32_t h_off_1_state = 0; // #16412
                if (cmp_293) { // #11521
                    h_off_1_state = h_off_raw - rem_heads; // #11518 #16413
                } else {
                    h_off_1_state = h_off_raw; // #16414
                }
                const int32_t h_off_1 = (int32_t)(h_off_1_state); // #16415
                const int32_t h_ep = u_head_18 + h_off_1; // #11522
                const int32_t h_col_off_1 = h_ep * 256; // #11523
                const int32_t max_21 = Max(0, s_hi - s_lo); // #11524 #11525
                const int32_t idiv_259 = max_21 / 1024; // #17186
                const int32_t idiv_260 = max_21 % 1024; // #17187
                const bool idiv_261 = idiv_260 != 0; // #17188
                const bool idiv_262 = max_21 < 0; // #17189
                const bool idiv_264 = idiv_262 == false; // #17191
                const bool idiv_265 = idiv_261 && idiv_264; // #17192
                const int32_t idiv_266 = (idiv_265) ? (1) : (0); // #17193
                const int32_t n_ep_wins_1 = idiv_259 + idiv_266; // #11526
                int32_t gu_s_13_state = gu_ub_slot_carry; // #16416
                int32_t h_s_29_state = h_ub_slot_carry_2; // #16417
                for (int32_t w_ep_1 = 0; w_ep_1 < n_ep_wins_1; w_ep_1 += 1) { // #16452
                    const int32_t gu_s_carry_2 = (int32_t)(gu_s_13_state); // #16418
                    const int32_t h_s_carry_2 = (int32_t)(h_s_29_state); // #16419
                    const int32_t w_s0_1 = s_lo + (w_ep_1 * 1024); // #11527 #11528
                    const int32_t w_tok_1 = Min(1024, s_hi - w_s0_1); // #11529 #11530
                    const int32_t w_meta_1 = w_tok_1 * 6; // #11531
                    const int32_t mul_255 = w_s0_1 * 6; // #11532
                    const int32_t add_999 = mul_255 + w_meta_1; // #11534
                    const GMTensor<int32_t> view_1394 =
                        row_to_sorted_pos[((h_ep * S_pad_six) + mul_255)]; // #11536 #11535
                    const int32_t mul_308 = w_meta_1 * 4; // #16495
                    gm_to_ub_pad(r2s_ep_ub, view_1394, 1, mul_308, 0, 0); // #11537
                    const GMTensor<float> view_1395 = topk_probs[((h_ep * S_six) + mul_255)]; // #11542 #11541
                    gm_to_ub_pad(prob_ep_ub, view_1395, 1, mul_308, 0, 0); // #11543
                    ev_idx_ready.set(); // #11544
                    ev_idx_ready.wait(); // #11545
                    const int32_t idiv_267 = w_tok_1 / 8; // #17194
                    const int32_t idiv_268 = w_tok_1 % 8; // #17195
                    const bool idiv_269 = idiv_268 != 0; // #17196
                    const bool idiv_270 = w_tok_1 < 0; // #17197
                    const bool idiv_272 = idiv_270 != false; // #17199
                    const bool idiv_273 = idiv_269 && idiv_272; // #17200
                    const int32_t idiv_274 = (idiv_273) ? (1) : (0); // #17201
                    const int32_t n_full_w_1 = idiv_267 - idiv_274; // #11546
                    const bool cmp_294 = n_full_w_1 > 0; // #11547
                    int32_t gu_s_10_state = 0; // #16420
                    int32_t h_s_26_state = 0; // #16421
                    if (cmp_294) { // #11995
                        const Tensor<bfloat16_t, Position::UB> slot_842 =
                            ub_work.slot[(gu_s_carry_2 & 1)]; // #11548 #11549
                        ev_gu_valid.wait(); // #11550
                        const Tensor<bfloat16_t, Position::UB> y_in0_8 = ub_work.slot[(gu_s_carry_2 & 1)]; // #11551
                        for (int32_t k_lo_3 = 0; k_lo_3 < 3; k_lo_3 += 1) { // #16422
                            const int32_t r_off_16 = k_lo_3 * 8; // #11552
                            const Tensor<int32_t, Position::UB> point_108 =
                                ub_cv_g.slot[0].as<int32_t>()[k_lo_3]; // #11554
                            const int32_t pos0_8 = point_108.load(0); // #11555
                            const int32_t add_1001 = k_lo_3 + 6; // #11556
                            const Tensor<int32_t, Position::UB> point_109 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1001]; // #11557
                            const int32_t pos1_8 = point_109.load(0); // #11558
                            const int32_t add_1002 = k_lo_3 + 12; // #11559
                            const Tensor<int32_t, Position::UB> point_110 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1002]; // #11560
                            const int32_t pos2_8 = point_110.load(0); // #11561
                            const int32_t add_1003 = k_lo_3 + 18; // #11562
                            const Tensor<int32_t, Position::UB> point_111 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1003]; // #11563
                            const int32_t pos3_8 = point_111.load(0); // #11564
                            const int32_t add_1004 = k_lo_3 + 24; // #11565
                            const Tensor<int32_t, Position::UB> point_112 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1004]; // #11566
                            const int32_t pos4_8 = point_112.load(0); // #11567
                            const int32_t add_1005 = k_lo_3 + 30; // #11568
                            const Tensor<int32_t, Position::UB> point_113 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1005]; // #11569
                            const int32_t pos5_8 = point_113.load(0); // #11570
                            const int32_t add_1006 = k_lo_3 + 36; // #11571
                            const Tensor<int32_t, Position::UB> point_114 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1006]; // #11572
                            const int32_t pos6_6 = point_114.load(0); // #11573
                            const int32_t add_1007 = k_lo_3 + 42; // #11574
                            const Tensor<int32_t, Position::UB> point_115 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1007]; // #11575
                            const int32_t pos7_6 = point_115.load(0); // #11576
                            const Tensor<bfloat16_t, Position::UB> view_1396 =
                                ub_work.slot[(gu_s_carry_2 & 1)][(r_off_16 * 256)]; // #11580
                            const GMTensor<bfloat16_t> view_1397 = sorted_output[(pos0_8 * 256)]; // #11583
                            gm_to_ub_pad(view_1396, view_1397, 1, 512, 0, 0, false, 0, 4); // #11584
                            const Tensor<bfloat16_t, Position::UB> view_1398 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((r_off_16 + 1) * 256)]; // #11578 #11588
                            const GMTensor<bfloat16_t> view_1399 = sorted_output[(pos1_8 * 256)]; // #11591
                            gm_to_ub_pad(view_1398, view_1399, 1, 512, 0, 0, false, 0, 4); // #11592
                            const Tensor<bfloat16_t, Position::UB> view_1400 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((r_off_16 + 2) * 256)]; // #11586 #11596
                            const GMTensor<bfloat16_t> view_1401 = sorted_output[(pos2_8 * 256)]; // #11599
                            gm_to_ub_pad(view_1400, view_1401, 1, 512, 0, 0, false, 0, 4); // #11600
                            const Tensor<bfloat16_t, Position::UB> view_1402 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((r_off_16 + 3) * 256)]; // #11594 #11604
                            const GMTensor<bfloat16_t> view_1403 = sorted_output[(pos3_8 * 256)]; // #11607
                            gm_to_ub_pad(view_1402, view_1403, 1, 512, 0, 0, false, 0, 4); // #11608
                            const Tensor<bfloat16_t, Position::UB> view_1404 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((r_off_16 + 4) * 256)]; // #11602 #11612
                            const GMTensor<bfloat16_t> view_1405 = sorted_output[(pos4_8 * 256)]; // #11615
                            gm_to_ub_pad(view_1404, view_1405, 1, 512, 0, 0, false, 0, 4); // #11616
                            const Tensor<bfloat16_t, Position::UB> view_1406 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((r_off_16 + 5) * 256)]; // #11610 #11620
                            const GMTensor<bfloat16_t> view_1407 = sorted_output[(pos5_8 * 256)]; // #11623
                            gm_to_ub_pad(view_1406, view_1407, 1, 512, 0, 0, false, 0, 4); // #11624
                            const Tensor<bfloat16_t, Position::UB> view_1408 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((r_off_16 + 6) * 256)]; // #11618 #11628
                            const GMTensor<bfloat16_t> view_1409 = sorted_output[(pos6_6 * 256)]; // #11631
                            gm_to_ub_pad(view_1408, view_1409, 1, 512, 0, 0, false, 0, 4); // #11632
                            const Tensor<bfloat16_t, Position::UB> view_1410 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((r_off_16 + 7) * 256)]; // #11626 #11636
                            const GMTensor<bfloat16_t> view_1411 = sorted_output[(pos7_6 * 256)]; // #11639
                            gm_to_ub_pad(view_1410, view_1411, 1, 512, 0, 0, false, 0, 4); // #11640
                        }
                        const Tensor<bfloat16_t, Position::UB> y_in1_8 =
                            ub_work.slot[(gu_s_carry_2 & 1)][6144]; // #11643
                        for (int32_t k_hi_idx_3 = 0; k_hi_idx_3 < 3; k_hi_idx_3 += 1) { // #16423
                            const int32_t r_off_17 = k_hi_idx_3 * 8; // #11644
                            const int32_t bk_7 = k_hi_idx_3 + 3; // #11645
                            const Tensor<int32_t, Position::UB> point_116 =
                                ub_cv_g.slot[0].as<int32_t>()[bk_7]; // #11646
                            const int32_t pos0_9 = point_116.load(0); // #11647
                            const int32_t add_1032 = k_hi_idx_3 + 9; // #11648
                            const Tensor<int32_t, Position::UB> point_117 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1032]; // #11649
                            const int32_t pos1_9 = point_117.load(0); // #11650
                            const int32_t add_1033 = k_hi_idx_3 + 15; // #11651
                            const Tensor<int32_t, Position::UB> point_118 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1033]; // #11652
                            const int32_t pos2_9 = point_118.load(0); // #11653
                            const int32_t add_1034 = k_hi_idx_3 + 21; // #11654
                            const Tensor<int32_t, Position::UB> point_119 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1034]; // #11655
                            const int32_t pos3_9 = point_119.load(0); // #11656
                            const int32_t add_1035 = k_hi_idx_3 + 27; // #11657
                            const Tensor<int32_t, Position::UB> point_120 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1035]; // #11658
                            const int32_t pos4_9 = point_120.load(0); // #11659
                            const int32_t add_1036 = k_hi_idx_3 + 33; // #11660
                            const Tensor<int32_t, Position::UB> point_121 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1036]; // #11661
                            const int32_t pos5_9 = point_121.load(0); // #11662
                            const int32_t add_1037 = k_hi_idx_3 + 39; // #11663
                            const Tensor<int32_t, Position::UB> point_122 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1037]; // #11664
                            const int32_t pos6_7 = point_122.load(0); // #11665
                            const int32_t add_1038 = k_hi_idx_3 + 45; // #11666
                            const Tensor<int32_t, Position::UB> point_123 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1038]; // #11667
                            const int32_t pos7_7 = point_123.load(0); // #11668
                            const Tensor<bfloat16_t, Position::UB> view_1412 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((24 + r_off_17) * 256)]; // #11672
                            const GMTensor<bfloat16_t> view_1413 = sorted_output[(pos0_9 * 256)]; // #11675
                            gm_to_ub_pad(view_1412, view_1413, 1, 512, 0, 0, false, 0, 4); // #11676
                            const Tensor<bfloat16_t, Position::UB> view_1414 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((24 + (r_off_17 + 1)) * 256)]; // #11670 #11680
                            const GMTensor<bfloat16_t> view_1415 = sorted_output[(pos1_9 * 256)]; // #11683
                            gm_to_ub_pad(view_1414, view_1415, 1, 512, 0, 0, false, 0, 4); // #11684
                            const Tensor<bfloat16_t, Position::UB> view_1416 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((24 + (r_off_17 + 2)) * 256)]; // #11678 #11688
                            const GMTensor<bfloat16_t> view_1417 = sorted_output[(pos2_9 * 256)]; // #11691
                            gm_to_ub_pad(view_1416, view_1417, 1, 512, 0, 0, false, 0, 4); // #11692
                            const Tensor<bfloat16_t, Position::UB> view_1418 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((24 + (r_off_17 + 3)) * 256)]; // #11686 #11696
                            const GMTensor<bfloat16_t> view_1419 = sorted_output[(pos3_9 * 256)]; // #11699
                            gm_to_ub_pad(view_1418, view_1419, 1, 512, 0, 0, false, 0, 4); // #11700
                            const Tensor<bfloat16_t, Position::UB> view_1420 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((24 + (r_off_17 + 4)) * 256)]; // #11694 #11704
                            const GMTensor<bfloat16_t> view_1421 = sorted_output[(pos4_9 * 256)]; // #11707
                            gm_to_ub_pad(view_1420, view_1421, 1, 512, 0, 0, false, 0, 4); // #11708
                            const Tensor<bfloat16_t, Position::UB> view_1422 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((24 + (r_off_17 + 5)) * 256)]; // #11702 #11712
                            const GMTensor<bfloat16_t> view_1423 = sorted_output[(pos5_9 * 256)]; // #11715
                            gm_to_ub_pad(view_1422, view_1423, 1, 512, 0, 0, false, 0, 4); // #11716
                            const Tensor<bfloat16_t, Position::UB> view_1424 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((24 + (r_off_17 + 6)) * 256)]; // #11710 #11720
                            const GMTensor<bfloat16_t> view_1425 = sorted_output[(pos6_7 * 256)]; // #11723
                            gm_to_ub_pad(view_1424, view_1425, 1, 512, 0, 0, false, 0, 4); // #11724
                            const Tensor<bfloat16_t, Position::UB> view_1426 =
                                ub_work.slot[(gu_s_carry_2 & 1)][((24 + (r_off_17 + 7)) * 256)]; // #11718 #11728
                            const GMTensor<bfloat16_t> view_1427 = sorted_output[(pos7_7 * 256)]; // #11731
                            gm_to_ub_pad(view_1426, view_1427, 1, 512, 0, 0, false, 0, 4); // #11732
                        }
                        ev_gu_ready.set(); // #11735
                        const int32_t sub_719 = n_full_w_1 - 1; // #11736
                        int32_t gu_s_8_state = gu_s_carry_2; // #16424
                        int32_t h_s_24_state = h_s_carry_2; // #16425
                        for (int32_t c_i_1 = 0; c_i_1 < sub_719; c_i_1 += 1) { // #16432
                            const int32_t gu_s_carry_3 = (int32_t)(gu_s_8_state); // #16426
                            const int32_t h_s_carry_3 = (int32_t)(h_s_24_state); // #16427
                            const Tensor<bfloat16_t, Position::UB> slot_843 =
                                ub_work.slot[((gu_s_carry_3 + 1) & 1)]; // #11737 #11738 #11739
                            const int32_t mul_260 = ((c_i_1 + 1) * 8) * 6; // #11740 #11741 #11742
                            ev_gu_valid.wait(); // #11743
                            const Tensor<bfloat16_t, Position::UB> y_in0_9 =
                                ub_work.slot[((gu_s_carry_3 + 1) & 1)]; // #11744
                            for (int32_t k_lo_4 = 0; k_lo_4 < 3; k_lo_4 += 1) { // #16428
                                const int32_t r_off_18 = k_lo_4 * 8; // #11745
                                const int32_t bk_8 = mul_260 + k_lo_4; // #11746
                                const Tensor<int32_t, Position::UB> point_124 =
                                    ub_cv_g.slot[0].as<int32_t>()[bk_8]; // #11747
                                const int32_t pos0_10 = point_124.load(0); // #11748
                                const int32_t add_1065 = bk_8 + 6; // #11749
                                const Tensor<int32_t, Position::UB> point_125 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_1065]; // #11750
                                const int32_t pos1_10 = point_125.load(0); // #11751
                                const int32_t add_1066 = bk_8 + 12; // #11752
                                const Tensor<int32_t, Position::UB> point_126 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_1066]; // #11753
                                const int32_t pos2_10 = point_126.load(0); // #11754
                                const int32_t add_1067 = bk_8 + 18; // #11755
                                const Tensor<int32_t, Position::UB> point_127 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_1067]; // #11756
                                const int32_t pos3_10 = point_127.load(0); // #11757
                                const int32_t add_1068 = bk_8 + 24; // #11758
                                const Tensor<int32_t, Position::UB> point_128 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_1068]; // #11759
                                const int32_t pos4_10 = point_128.load(0); // #11760
                                const int32_t add_1069 = bk_8 + 30; // #11761
                                const Tensor<int32_t, Position::UB> point_129 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_1069]; // #11762
                                const int32_t pos5_10 = point_129.load(0); // #11763
                                const int32_t add_1070 = bk_8 + 36; // #11764
                                const Tensor<int32_t, Position::UB> point_130 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_1070]; // #11765
                                const int32_t pos6_8 = point_130.load(0); // #11766
                                const int32_t add_1071 = bk_8 + 42; // #11767
                                const Tensor<int32_t, Position::UB> point_131 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_1071]; // #11768
                                const int32_t pos7_8 = point_131.load(0); // #11769
                                const Tensor<bfloat16_t, Position::UB> view_1428 =
                                    ub_work.slot[((gu_s_carry_3 + 1) & 1)][(r_off_18 * 256)]; // #11773
                                const GMTensor<bfloat16_t> view_1429 = sorted_output[(pos0_10 * 256)]; // #11776
                                gm_to_ub_pad(view_1428, view_1429, 1, 512, 0, 0, false, 0, 4); // #11777
                                const Tensor<bfloat16_t, Position::UB> view_1430 =
                                    ub_work.slot[((gu_s_carry_3 + 1) & 1)][((r_off_18 + 1) * 256)]; // #11771 #11781
                                const GMTensor<bfloat16_t> view_1431 = sorted_output[(pos1_10 * 256)]; // #11784
                                gm_to_ub_pad(view_1430, view_1431, 1, 512, 0, 0, false, 0, 4); // #11785
                                const Tensor<bfloat16_t, Position::UB> view_1432 =
                                    ub_work.slot[((gu_s_carry_3 + 1) & 1)][((r_off_18 + 2) * 256)]; // #11779 #11789
                                const GMTensor<bfloat16_t> view_1433 = sorted_output[(pos2_10 * 256)]; // #11792
                                gm_to_ub_pad(view_1432, view_1433, 1, 512, 0, 0, false, 0, 4); // #11793
                                const Tensor<bfloat16_t, Position::UB> view_1434 =
                                    ub_work.slot[((gu_s_carry_3 + 1) & 1)][((r_off_18 + 3) * 256)]; // #11787 #11797
                                const GMTensor<bfloat16_t> view_1435 = sorted_output[(pos3_10 * 256)]; // #11800
                                gm_to_ub_pad(view_1434, view_1435, 1, 512, 0, 0, false, 0, 4); // #11801
                                const Tensor<bfloat16_t, Position::UB> view_1436 =
                                    ub_work.slot[((gu_s_carry_3 + 1) & 1)][((r_off_18 + 4) * 256)]; // #11795 #11805
                                const GMTensor<bfloat16_t> view_1437 = sorted_output[(pos4_10 * 256)]; // #11808
                                gm_to_ub_pad(view_1436, view_1437, 1, 512, 0, 0, false, 0, 4); // #11809
                                const Tensor<bfloat16_t, Position::UB> view_1438 =
                                    ub_work.slot[((gu_s_carry_3 + 1) & 1)][((r_off_18 + 5) * 256)]; // #11803 #11813
                                const GMTensor<bfloat16_t> view_1439 = sorted_output[(pos5_10 * 256)]; // #11816
                                gm_to_ub_pad(view_1438, view_1439, 1, 512, 0, 0, false, 0, 4); // #11817
                                const Tensor<bfloat16_t, Position::UB> view_1440 =
                                    ub_work.slot[((gu_s_carry_3 + 1) & 1)][((r_off_18 + 6) * 256)]; // #11811 #11821
                                const GMTensor<bfloat16_t> view_1441 = sorted_output[(pos6_8 * 256)]; // #11824
                                gm_to_ub_pad(view_1440, view_1441, 1, 512, 0, 0, false, 0, 4); // #11825
                                const Tensor<bfloat16_t, Position::UB> view_1442 =
                                    ub_work.slot[((gu_s_carry_3 + 1) & 1)][((r_off_18 + 7) * 256)]; // #11819 #11829
                                const GMTensor<bfloat16_t> view_1443 = sorted_output[(pos7_8 * 256)]; // #11832
                                gm_to_ub_pad(view_1442, view_1443, 1, 512, 0, 0, false, 0, 4); // #11833
                            }
                            const Tensor<bfloat16_t, Position::UB> y_in1_9 =
                                ub_work.slot[((gu_s_carry_3 + 1) & 1)][6144]; // #11836
                            for (int32_t k_hi_idx_4 = 0; k_hi_idx_4 < 3; k_hi_idx_4 += 1) { // #16429
                                const int32_t r_off_19 = k_hi_idx_4 * 8; // #11837
                                const int32_t bk_9 = (mul_260 + 3) + k_hi_idx_4; // #11838 #11839
                                const Tensor<int32_t, Position::UB> point_132 =
                                    ub_cv_g.slot[0].as<int32_t>()[bk_9]; // #11840
                                const int32_t pos0_11 = point_132.load(0); // #11841
                                const int32_t add_1097 = bk_9 + 6; // #11842
                                const Tensor<int32_t, Position::UB> point_133 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_1097]; // #11843
                                const int32_t pos1_11 = point_133.load(0); // #11844
                                const int32_t add_1098 = bk_9 + 12; // #11845
                                const Tensor<int32_t, Position::UB> point_134 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_1098]; // #11846
                                const int32_t pos2_11 = point_134.load(0); // #11847
                                const int32_t add_1099 = bk_9 + 18; // #11848
                                const Tensor<int32_t, Position::UB> point_135 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_1099]; // #11849
                                const int32_t pos3_11 = point_135.load(0); // #11850
                                const int32_t add_1100 = bk_9 + 24; // #11851
                                const Tensor<int32_t, Position::UB> point_136 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_1100]; // #11852
                                const int32_t pos4_11 = point_136.load(0); // #11853
                                const int32_t add_1101 = bk_9 + 30; // #11854
                                const Tensor<int32_t, Position::UB> point_137 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_1101]; // #11855
                                const int32_t pos5_11 = point_137.load(0); // #11856
                                const int32_t add_1102 = bk_9 + 36; // #11857
                                const Tensor<int32_t, Position::UB> point_138 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_1102]; // #11858
                                const int32_t pos6_9 = point_138.load(0); // #11859
                                const int32_t add_1103 = bk_9 + 42; // #11860
                                const Tensor<int32_t, Position::UB> point_139 =
                                    ub_cv_g.slot[0].as<int32_t>()[add_1103]; // #11861
                                const int32_t pos7_9 = point_139.load(0); // #11862
                                const Tensor<bfloat16_t, Position::UB> view_1444 =
                                    ub_work.slot[((gu_s_carry_3 + 1) & 1)][((24 + r_off_19) * 256)]; // #11866
                                const GMTensor<bfloat16_t> view_1445 = sorted_output[(pos0_11 * 256)]; // #11869
                                gm_to_ub_pad(view_1444, view_1445, 1, 512, 0, 0, false, 0, 4); // #11870
                                const Tensor<bfloat16_t, Position::UB> view_1446 =
                                    ub_work
                                        .slot[((gu_s_carry_3 + 1) & 1)][((24 + (r_off_19 + 1)) * 256)]; // #11864 #11874
                                const GMTensor<bfloat16_t> view_1447 = sorted_output[(pos1_11 * 256)]; // #11877
                                gm_to_ub_pad(view_1446, view_1447, 1, 512, 0, 0, false, 0, 4); // #11878
                                const Tensor<bfloat16_t, Position::UB> view_1448 =
                                    ub_work
                                        .slot[((gu_s_carry_3 + 1) & 1)][((24 + (r_off_19 + 2)) * 256)]; // #11872 #11882
                                const GMTensor<bfloat16_t> view_1449 = sorted_output[(pos2_11 * 256)]; // #11885
                                gm_to_ub_pad(view_1448, view_1449, 1, 512, 0, 0, false, 0, 4); // #11886
                                const Tensor<bfloat16_t, Position::UB> view_1450 =
                                    ub_work
                                        .slot[((gu_s_carry_3 + 1) & 1)][((24 + (r_off_19 + 3)) * 256)]; // #11880 #11890
                                const GMTensor<bfloat16_t> view_1451 = sorted_output[(pos3_11 * 256)]; // #11893
                                gm_to_ub_pad(view_1450, view_1451, 1, 512, 0, 0, false, 0, 4); // #11894
                                const Tensor<bfloat16_t, Position::UB> view_1452 =
                                    ub_work
                                        .slot[((gu_s_carry_3 + 1) & 1)][((24 + (r_off_19 + 4)) * 256)]; // #11888 #11898
                                const GMTensor<bfloat16_t> view_1453 = sorted_output[(pos4_11 * 256)]; // #11901
                                gm_to_ub_pad(view_1452, view_1453, 1, 512, 0, 0, false, 0, 4); // #11902
                                const Tensor<bfloat16_t, Position::UB> view_1454 =
                                    ub_work
                                        .slot[((gu_s_carry_3 + 1) & 1)][((24 + (r_off_19 + 5)) * 256)]; // #11896 #11906
                                const GMTensor<bfloat16_t> view_1455 = sorted_output[(pos5_11 * 256)]; // #11909
                                gm_to_ub_pad(view_1454, view_1455, 1, 512, 0, 0, false, 0, 4); // #11910
                                const Tensor<bfloat16_t, Position::UB> view_1456 =
                                    ub_work
                                        .slot[((gu_s_carry_3 + 1) & 1)][((24 + (r_off_19 + 6)) * 256)]; // #11904 #11914
                                const GMTensor<bfloat16_t> view_1457 = sorted_output[(pos6_9 * 256)]; // #11917
                                gm_to_ub_pad(view_1456, view_1457, 1, 512, 0, 0, false, 0, 4); // #11918
                                const Tensor<bfloat16_t, Position::UB> view_1458 =
                                    ub_work
                                        .slot[((gu_s_carry_3 + 1) & 1)][((24 + (r_off_19 + 7)) * 256)]; // #11912 #11922
                                const GMTensor<bfloat16_t> view_1459 = sorted_output[(pos7_9 * 256)]; // #11925
                                gm_to_ub_pad(view_1458, view_1459, 1, 512, 0, 0, false, 0, 4); // #11926
                            }
                            ev_gu_ready.set(); // #11929
                            const int32_t c_cl_1 = c_i_1 & 127; // #11930
                            const Tensor<bfloat16_t, Position::UB> slot_844 =
                                ub_work.slot[(gu_s_carry_3 & 1)]; // #11931 #11932
                            const Tensor<float, Position::UB> view_1460 =
                                ub_cv_u.slot[0].as<float>()[(c_cl_1 * 48)]; // #11933
                            const int32_t add_1128 = w_s0_1 + (c_i_1 * 8); // #11934 #11935
                            const Tensor<bfloat16_t, Position::UB> y_in0_10 =
                                ub_work.slot[(gu_s_carry_3 & 1)]; // #11936
                            const Tensor<bfloat16_t, Position::UB> y_in1_10 =
                                ub_work.slot[(gu_s_carry_3 & 1)][6144]; // #11937
                            const Tensor<uint8_t, Position::UB> slot_845 =
                                ub_h_q.slot[(h_s_carry_3 & 1)]; // #11938 #11939
                            const Tensor<uint8_t, Position::UB> view_1461 = ub_h_q.slot[(h_s_carry_3 & 1)]; // #11940
                            const Tensor<bfloat16_t, Position::UB> view_1462 =
                                ub_h_q.slot[(h_s_carry_3 & 1)].as<bfloat16_t>(); // #11941
                            const Tensor<bfloat16_t, Position::UB> out_slot_7 =
                                ub_h_q.slot[(h_s_carry_3 & 1)].as<bfloat16_t>(); // #11942
                            ev_gu_ready.wait(); // #11943
                            ev_h_valid.wait(); // #11944
                            local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_unpermute_8x6_batch(
                                y_in0_10.ptr(), y_in1_10.ptr(), view_1460.ptr(), out_slot_7.ptr()); // #11945
                            ev_gu_valid.set(); // #11946
                            ev_h_ready.set(); // #11947
                            ev_h_ready.wait(); // #11948
                            const GMTensor<bfloat16_t> view_1463 =
                                out_routed[((add_1128 * H_dhead) + h_col_off_1)]; // #11953
                            const int32_t sub_754 = H + -1; // #11954
                            ub_to_gm_pad(
                                view_1463, out_slot_7, 8, 512, 0, (sub_754 * 256) * 2, 4); // #11955 #16497 #11956
                            ev_h_valid.set(); // #11957
                            const int32_t h_s_23 = h_s_carry_3 + 1; // #11958
                            gu_s_8_state = gu_s_carry_3 + 1; // #11959 #16430
                            h_s_24_state = h_s_23; // #16431
                        }
                        const int32_t gu_s_8 = (int32_t)(gu_s_8_state); // #16433
                        const int32_t h_s_24 = (int32_t)(h_s_24_state); // #16434
                        const int32_t last_c_1 = n_full_w_1 - 1; // #11962
                        const int32_t last_cl_1 = last_c_1 & 127; // #11963
                        const Tensor<bfloat16_t, Position::UB> slot_846 = ub_work.slot[(gu_s_8 & 1)]; // #11964 #11965
                        const Tensor<float, Position::UB> view_1464 =
                            ub_cv_u.slot[0].as<float>()[(last_cl_1 * 48)]; // #11966
                        const int32_t add_1131 = w_s0_1 + (last_c_1 * 8); // #11967 #11968
                        const Tensor<bfloat16_t, Position::UB> y_in0_11 = ub_work.slot[(gu_s_8 & 1)]; // #11969
                        const Tensor<bfloat16_t, Position::UB> y_in1_11 = ub_work.slot[(gu_s_8 & 1)][6144]; // #11970
                        const Tensor<uint8_t, Position::UB> slot_847 = ub_h_q.slot[(h_s_24 & 1)]; // #11971 #11972
                        const Tensor<uint8_t, Position::UB> view_1465 = ub_h_q.slot[(h_s_24 & 1)]; // #11973
                        const Tensor<bfloat16_t, Position::UB> view_1466 =
                            ub_h_q.slot[(h_s_24 & 1)].as<bfloat16_t>(); // #11974
                        const Tensor<bfloat16_t, Position::UB> out_slot_8 =
                            ub_h_q.slot[(h_s_24 & 1)].as<bfloat16_t>(); // #11975
                        ev_gu_ready.wait(); // #11976
                        ev_h_valid.wait(); // #11977
                        local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_unpermute_8x6_batch(
                            y_in0_11.ptr(), y_in1_11.ptr(), view_1464.ptr(), out_slot_8.ptr()); // #11978
                        ev_gu_valid.set(); // #11979
                        ev_h_ready.set(); // #11980
                        ev_h_ready.wait(); // #11981
                        const GMTensor<bfloat16_t> view_1467 =
                            out_routed[((add_1131 * H_dhead) + h_col_off_1)]; // #11986
                        const int32_t sub_757 = H + -1; // #11987
                        ub_to_gm_pad(view_1467, out_slot_8, 8, 512, 0, (sub_757 * 256) * 2, 4); // #11988 #16498 #11989
                        ev_h_valid.set(); // #11990
                        const int32_t h_s_25 = h_s_24 + 1; // #11991
                        gu_s_10_state = gu_s_8 + 1; // #11992 #16435
                        h_s_26_state = h_s_25; // #16436
                    } else {
                        gu_s_10_state = gu_s_carry_2; // #16437
                        h_s_26_state = h_s_carry_2; // #16438
                    }
                    const int32_t gu_s_10 = (int32_t)(gu_s_10_state); // #16439
                    const int32_t h_s_26 = (int32_t)(h_s_26_state); // #16440
                    const int32_t mul_265 = n_full_w_1 * 8; // #11996
                    const int32_t rem_w_1 = w_tok_1 & 7; // #11997
                    const bool cmp_295 = rem_w_1 > 0; // #11998
                    int32_t gu_s_12_state = 0; // #16441
                    int32_t h_s_28_state = 0; // #16442
                    if (cmp_295) { // #12103
                        const int32_t tail_cl_1 = n_full_w_1 & 127; // #11999
                        const Tensor<bfloat16_t, Position::UB> slot_848 = ub_work.slot[(gu_s_10 & 1)]; // #12000 #12001
                        const Tensor<float, Position::UB> view_1468 =
                            ub_cv_u.slot[0].as<float>()[(tail_cl_1 * 48)]; // #12002
                        const int32_t add_1134 = w_s0_1 + mul_265; // #12004
                        const int32_t mul_268 = mul_265 * 6; // #12006
                        const Tensor<uint8_t, Position::UB> slot_849 = ub_h_q.slot[(h_s_26 & 1)]; // #12007 #12008
                        const Tensor<uint8_t, Position::UB> view_1469 = ub_h_q.slot[(h_s_26 & 1)]; // #12009
                        const Tensor<bfloat16_t, Position::UB> view_1470 =
                            ub_h_q.slot[(h_s_26 & 1)].as<bfloat16_t>(); // #12010
                        const Tensor<bfloat16_t, Position::UB> out_slot_9 =
                            ub_h_q.slot[(h_s_26 & 1)].as<bfloat16_t>(); // #12011
                        ev_gu_valid.wait(); // #12012
                        for (int32_t t_i_2 = 0; t_i_2 < rem_w_1; t_i_2 += 1) { // #16443
                            const int32_t mul_269 = t_i_2 * 6; // #12013
                            const int32_t mb_2 = mul_268 + mul_269; // #12014
                            const Tensor<int32_t, Position::UB> point_140 =
                                ub_cv_g.slot[0].as<int32_t>()[mb_2]; // #12016
                            const int32_t pos0_12 = point_140.load(0); // #12017
                            const int32_t add_1135 = mb_2 + 1; // #12018
                            const Tensor<int32_t, Position::UB> point_141 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1135]; // #12019
                            const int32_t pos1_12 = point_141.load(0); // #12020
                            const int32_t add_1136 = mb_2 + 2; // #12021
                            const Tensor<int32_t, Position::UB> point_142 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1136]; // #12022
                            const int32_t pos2_12 = point_142.load(0); // #12023
                            const int32_t add_1137 = mb_2 + 3; // #12024
                            const Tensor<int32_t, Position::UB> point_143 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1137]; // #12025
                            const int32_t pos3_12 = point_143.load(0); // #12026
                            const int32_t add_1138 = mb_2 + 4; // #12027
                            const Tensor<int32_t, Position::UB> point_144 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1138]; // #12028
                            const int32_t pos4_12 = point_144.load(0); // #12029
                            const int32_t add_1139 = mb_2 + 5; // #12030
                            const Tensor<int32_t, Position::UB> point_145 =
                                ub_cv_g.slot[0].as<int32_t>()[add_1139]; // #12031
                            const int32_t pos5_12 = point_145.load(0); // #12032
                            const Tensor<bfloat16_t, Position::UB> view_1471 =
                                ub_work.slot[(gu_s_10 & 1)][(mul_269 * 256)]; // #12036
                            const GMTensor<bfloat16_t> view_1472 = sorted_output[(pos0_12 * 256)]; // #12039
                            gm_to_ub_pad(view_1471, view_1472, 1, 512, 0, 0, false, 0, 4); // #12040
                            const Tensor<bfloat16_t, Position::UB> view_1473 =
                                ub_work.slot[(gu_s_10 & 1)][((mul_269 + 1) * 256)]; // #12034 #12044
                            const GMTensor<bfloat16_t> view_1474 = sorted_output[(pos1_12 * 256)]; // #12047
                            gm_to_ub_pad(view_1473, view_1474, 1, 512, 0, 0, false, 0, 4); // #12048
                            const Tensor<bfloat16_t, Position::UB> view_1475 =
                                ub_work.slot[(gu_s_10 & 1)][((mul_269 + 2) * 256)]; // #12042 #12052
                            const GMTensor<bfloat16_t> view_1476 = sorted_output[(pos2_12 * 256)]; // #12055
                            gm_to_ub_pad(view_1475, view_1476, 1, 512, 0, 0, false, 0, 4); // #12056
                            const Tensor<bfloat16_t, Position::UB> view_1477 =
                                ub_work.slot[(gu_s_10 & 1)][((mul_269 + 3) * 256)]; // #12050 #12060
                            const GMTensor<bfloat16_t> view_1478 = sorted_output[(pos3_12 * 256)]; // #12063
                            gm_to_ub_pad(view_1477, view_1478, 1, 512, 0, 0, false, 0, 4); // #12064
                            const Tensor<bfloat16_t, Position::UB> view_1479 =
                                ub_work.slot[(gu_s_10 & 1)][((mul_269 + 4) * 256)]; // #12058 #12068
                            const GMTensor<bfloat16_t> view_1480 = sorted_output[(pos4_12 * 256)]; // #12071
                            gm_to_ub_pad(view_1479, view_1480, 1, 512, 0, 0, false, 0, 4); // #12072
                            const Tensor<bfloat16_t, Position::UB> view_1481 =
                                ub_work.slot[(gu_s_10 & 1)][((mul_269 + 5) * 256)]; // #12066 #12076
                            const GMTensor<bfloat16_t> view_1482 = sorted_output[(pos5_12 * 256)]; // #12079
                            gm_to_ub_pad(view_1481, view_1482, 1, 512, 0, 0, false, 0, 4); // #12080
                        }
                        ev_gu_ready.set(); // #12083
                        ev_gu_ready.wait(); // #12084
                        ev_h_valid.wait(); // #12085
                        local_moe_ffn_mixed_w4a4_w8a8_detail::vf_mx_unpermute_tail_batch_1(
                            slot_848.ptr(), view_1468.ptr(), out_slot_9.ptr(), (int32_t)(rem_w_1)); // #12086
                        ev_gu_valid.set(); // #12087
                        ev_h_ready.set(); // #12088
                        ev_h_ready.wait(); // #12089
                        const GMTensor<bfloat16_t> view_1483 =
                            out_routed[((add_1134 * H_dhead) + h_col_off_1)]; // #12094
                        const int32_t sub_772 = H + -1; // #12095
                        ub_to_gm_pad(
                            view_1483, out_slot_9, rem_w_1, 512, 0, (sub_772 * 256) * 2, 4); // #12096 #16499 #12097
                        ev_h_valid.set(); // #12098
                        const int32_t h_s_27 = h_s_26 + 1; // #12099
                        gu_s_12_state = gu_s_10 + 1; // #12100 #16444
                        h_s_28_state = h_s_27; // #16445
                    } else {
                        gu_s_12_state = gu_s_10; // #16446
                        h_s_28_state = h_s_26; // #16447
                    }
                    const int32_t gu_s_12 = (int32_t)(gu_s_12_state); // #16448
                    const int32_t h_s_28 = (int32_t)(h_s_28_state); // #16449
                    ev_idx_s2m2.set(); // #12104
                    ev_idx_s2m2.wait(); // #12105
                    ev_pwin_v2m2.set(); // #12106
                    ev_pwin_v2m2.wait(); // #12107
                    gu_s_13_state = gu_s_12; // #16450
                    h_s_29_state = h_s_28; // #16451
                }
                const int32_t gu_s_13 = (int32_t)(gu_s_13_state); // #16453
                const int32_t h_s_29 = (int32_t)(h_s_29_state); // #16454
                gu_ub_slot_5_state = gu_s_13; // #16455
                h_ub_slot_19_state = h_s_29; // #16456
            }
        }
    }
    WAIT_CUBE<PIPE_S>(0); // #16873
    WAIT_CUBE<PIPE_S>(0); // #16873
    WAIT_CUBE<PIPE_S>(2); // #16873
    WAIT_CUBE<PIPE_S>(2); // #16873
    return; // #16873
}
